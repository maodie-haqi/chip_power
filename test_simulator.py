"""Run with python -m unittest -v."""
import csv
import io
import math
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import deepseek_v3_cost
import power_timeline
import unittest
from dataclasses import replace

from deepseek_v3_cost import Hardware, Simulator, UNITS, schedule_groups
from input.model_config import Run
from power_timeline import rolling_max


class SchedulingTests(unittest.TestCase):
    def test_tpe_array_waves_and_device_peak(self):
        hw = Hardware(devices=1, tpe_count=4, arrays_per_tpe=1, array_rows=128, array_cols=128,
                      tpe_fp8_flops=756e12, tpe_bf16_flops=450e12)
        self.assertEqual(hw.tpe_peak('fp8'), 756e12)
        self.assertEqual(hw.tpe_peak('bf16'), 450e12)
        self.assertEqual(hw.tile_factor([(128, 4*128)]), 1)
        self.assertEqual(hw.tile_factor([(128, 5*128)]), 8/5)

    def test_service_times(self):
        hw = Hardware(devices=1, launch_us=1, util_limit=0.9)
        work = (0, hw.vpu_ops*0.9, 0, hw.hbm_bandwidth*1.8, 0, 0, 0, 0)
        op = hw.schedule('F', 'test', work)
        for mode, seconds in [('serial', 3), ('parallel', 2), ('grouped', 3)]:
            segments = list(op.slices(hw, schedule_groups(mode)))
            self.assertAlmostEqual(sum(x.seconds for x in segments), seconds+1e-6)
            self.assertEqual(segments[0].bottleneck, '启动')
            self.assertTrue(all(max(x.util(hw)) <= 90+1e-8 for x in segments))
            self.assertEqual(sum(x.work[1] for x in segments), work[1])
            if mode == 'parallel':
                self.assertGreater(segments[1].work[1], 0)
                self.assertEqual(segments[-1].work[1], 0)
                self.assertGreater(segments[-1].work[3], 0)

    def test_modes_preserve_work(self):
        hw = Hardware()
        run = replace(Run(), global_batch=2*hw.devices)
        sims = [Simulator(run, hw, mode=m).simulate_step() for m in ('parallel','grouped','serial')]
        steps = [s.stages()['全步'] for s in sims]
        self.assertLessEqual(sims[0].relaxed_seconds, steps[0].seconds)
        self.assertLessEqual(steps[0].seconds, steps[1].seconds)
        self.assertLessEqual(steps[1].seconds, steps[2].seconds)
        for sim,step in zip(sims, steps):
            self.assertTrue(math.isclose(math.fsum(e.seconds for _,e in sim.events()),step.seconds))
            self.assertTrue(all(math.isclose(x,y) for x,y in zip(step.work, steps[0].work)))
            self.assertEqual(step.work[5], 0)
            self.assertGreater(step.work[6], 0)
            self.assertTrue(math.isclose(step.work[7],step.work[3]))
            self.assertTrue(all('MoE ' in e.name for e in sim.template if e.work[6]))
        for _,e in sims[-1].events():
            self.assertLessEqual(sum(x>0 for x in e.work),1)

    def test_variants(self):
        hw = Hardware(noc_bandwidth=1e10)
        run = replace(Run(), global_batch=hw.devices, ep_size=1, precision='bf16', checkpoint=False, mtp=False)
        s = Simulator(run,hw).simulate_step()
        self.assertEqual(s.stages()['全步'].fp8, 0)
        self.assertEqual(s.service[6], 0)
        self.assertEqual(UNITS[s.service.index(max(s.service))], 'NoC')
        with self.assertRaises(ValueError):
            schedule_groups('grouped','VPU+HBM|VPU')


class OutputTests(unittest.TestCase):
    def test_default_comparison_and_single_mode(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            args = ['cost', '--quick', '--global-batch', str(Hardware().devices),
                    '--summary-csv', str(root/'stages.csv')]
            with patch('sys.argv',args):
                deepseek_v3_cost.main()
            with (root/'schedule_comparison.csv').open(encoding='utf-8-sig') as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r['调度'] for r in rows], ['serial','grouped','parallel'])
            for row,sub in zip(rows,['serial','grouped','']):
                with (root/sub/'stages.csv').open(encoding='utf-8-sig') as f:
                    step = list(csv.DictReader(f))[-1]
                self.assertEqual(row['整步_s'],step['耗时_s'])
                self.assertAlmostEqual(float(row['相对串行加速比']),
                                       float(rows[0]['整步_s'])/float(step['耗时_s']))
            with patch('sys.argv',args[:-1]+[str(root/'single.csv'),'--mode','serial']):
                deepseek_v3_cost.main()
            self.assertEqual((root/'single.csv').read_bytes(),(root/'serial/stages.csv').read_bytes())

    def test_power_default_outputs(self):
        run = replace(Run(),global_batch=Hardware().devices)
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            with patch('sys.argv',['power','--no-plot','--out',tmp]), \
                 patch.object(power_timeline,'Simulator',lambda mode: Simulator(run,mode=mode)):
                power_timeline.main()
            root = Path(tmp)/'csv'
            with (root/'comparison.csv').open(encoding='utf-8-sig') as f:
                totals = [r for r in csv.DictReader(f) if r['模块']=='合计']
            self.assertEqual([r['调度'] for r in totals],['serial','grouped','parallel'])
            self.assertTrue((root/'schedule_comparison.csv').is_file())
            for sub in ('serial','grouped',''):
                self.assertTrue((root/sub/'power_summary.csv').is_file())
                self.assertTrue((root/sub/'stages.csv').is_file())
                self.assertFalse((root/sub/'timeline.csv').exists())


class PowerTests(unittest.TestCase):
    def test_sweep_matches_full_trace(self):
        from device_sweep import measure
        hw = Hardware()
        sim = Simulator(replace(Run(),global_batch=hw.devices*5), hw).simulate_step()
        result = measure(sim)
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            total = power_timeline.analyze(power_timeline.from_simulator(sim),Path(tmp),draw=False)[-1]
        for key,value in [('单设备平均_W',total.mean),('单设备事件峰值_W',total.peak),
                          ('单设备最大1s平均_W',total.maximum_1s),('单设备能耗_J',total.energy)]:
            self.assertTrue(math.isclose(result[key],value,rel_tol=1e-8),key)

    def test_fractional_window(self):
        # 每个模块的最大值发生在不同时间。总功耗单独滑窗。
        trace = [(0,.35,(0,4,4)),(.35,1.35,(8,0,8)),(1.35,2.5,(0,6,6))]
        for (watts,start),(want,t) in zip(rolling_max(trace), [(8,.35),(6,1.35),(8,.35)]):
            self.assertAlmostEqual(watts,want)
            self.assertAlmostEqual(start,t)

    def test_right_edge_and_short_trace(self):
        trace = [(0,.6,(2,)),(.6,1.2,(8,)),(1.2,2.,(0,))]
        w,t = rolling_max(trace)[0]
        self.assertAlmostEqual(t,.2)
        self.assertAlmostEqual(w,5.6)
        self.assertIsNone(rolling_max(trace[:1]))
        self.assertEqual(rolling_max([(0,1,(6,))]), [(6.,0.)])


if __name__ == '__main__':
    unittest.main()
