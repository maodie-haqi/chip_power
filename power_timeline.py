"""单设备功耗与能耗。默认直接使用模拟器的时间线，也可读取已导出的事件 CSV。

python power_timeline.py                         # 快速生成整步与局部功耗图、汇总
python power_timeline.py --events                # 覆盖 output/csv 和 output/png 中本程序的完整输出
python power_timeline.py --input timeline.csv --events --no-plot

每个模块的功耗为 idle + (full-idle)*利用率百分数/100。利用率按理论峰值定义，
90% 调度上限仍对应 90% 的功耗区间。时间精度为事件均值。总功耗仅含下列模块。
"""
import argparse
import csv
from contextlib import ExitStack
from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path

from input.power_config import POWER_WATTS
from output_paths import OUTPUT, input_csv

from deepseek_v3_cost import UNITS as NAMES, MODES, Simulator
from input.hardware_config import INCLUDE_GROUPED


def power(watts, percent):
    idle,full = watts
    if not (0 <= percent <= 100 and 0 <= idle <= full and math.isfinite(full)):
        raise ValueError(f'请检查利用率 {percent} 或空闲、满载功耗 {watts}')
    return idle+(full-idle)*percent/100


def from_simulator(sim=None):
    if sim is None:
        sim = Simulator().simulate_step()
    # 每个重复事件的利用率只求一次，仍按实际时间顺序逐个输出。
    cache = {}
    t = 0.
    for micro,event in sim.events():
        if id(event) not in cache:
            cache[id(event)] = event.util(sim.hw)
        yield micro,event.phase,event.name,t,t+event.seconds,cache[id(event)]
        t += event.seconds


def from_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        reader = csv.DictReader(f)
        missing = [n for n in NAMES if n+'_%' not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f'时间线缺少 {missing} 利用率列，请重新运行 python power_timeline.py --events')
        for row in reader:
            yield (int(row['微批轮次_0为更新']),row['阶段'],row['算子'],float(row['开始_s']),
                   float(row['结束_s']),tuple(float(row[n+'_%']) for n in NAMES))


@dataclass
class Stats:
    duration: float = 0.
    energy: float = 0.
    peak: float = 0.
    maximum_1s: float = None
    start_1s: float = None

    def add(self,dt,w):
        self.duration += dt
        self.energy += dt*w
        self.peak = max(self.peak,w)

    @property
    def mean(self):
        return self.energy/self.duration


def rolling_max(trace, window=1.):
    """连续时间滑窗，trace 的每项为 (开始,结束,功耗元组)。不足整窗时返回 None。
    两端都在常功耗区间时，窗口能量的斜率是右端功耗减左端功耗。
    只需遍历任一端碰到边界的时刻，时间复杂度 O(分段数 × 模块数)。
    """
    if window<=0:
        raise ValueError('窗口必须大于零')
    if not trace or trace[-1][1]<window:
        return None
    size = len(trace[0][2])
    energy = [0.]*size
    right = 0
    for a,b,values in trace:
        if a>=window:
            break
        for i,w in enumerate(values):
            energy[i] += w*(min(b,window)-a)
        if b<=window:
            right += 1
    best = energy.copy()
    when = [0.]*size
    left = 0
    start = 0.
    while right<len(trace):
        _,a,low = trace[left]
        _,b,high = trace[right]
        stop = min(a,b-window)
        dt = stop-start
        for i in range(size):
            energy[i] += (high[i]-low[i])*dt
            if energy[i]>best[i]+1e-10:
                best[i],when[i] = energy[i],stop
        start = stop
        if a<=stop:
            left += 1
        if b-window<=stop:
            right += 1
    return [(e/window,t) for e,t in zip(best,when)]


def analyze(source, out, details=False, draw=True, mode='parallel'):
    folder = '' if mode=='parallel' else mode
    caption = MODES.get(mode,'导入时间线')
    if set(POWER_WATTS)!=set(NAMES):
        raise ValueError('未知功耗模块，请检查 POWER_WATTS 的拼写')
    watts = tuple(POWER_WATTS[n] for n in NAMES)
    pairs = watts+(tuple(map(sum,zip(*watts))),)
    for pair in watts:
        power(pair,0)
    labels = NAMES+('合计',)
    @lru_cache(maxsize=8192)
    def calculate(util):
        values = tuple(power(pair,u) for pair,u in zip(watts,util))
        return values+(sum(values),)
    stats = {}
    trace = []
    csv_dir, png_dir = out/'csv'/folder, out/'png'/folder
    csv_dir.mkdir(parents=True,exist_ok=True)
    if draw:
        png_dir.mkdir(parents=True,exist_ok=True)
    last = 0.
    count = 0
    with ExitStack() as files:
        def writer(filename):
            return csv.writer(files.enter_context((csv_dir/filename).open('w',encoding='utf-8-sig',newline='')))
        if details:
            events = writer('power_timeline.csv')
            events.writerow(['轮次','阶段','算子','开始_s','结束_s',*(n+'_W' for n in labels),'总能耗_J'])
        for micro,phase,name,a,b,util in source:
            if not (math.isfinite(b) and b>a and math.isclose(a,last,abs_tol=1e-10,rel_tol=1e-12)):
                raise ValueError(f'时间线断开或事件无效，位置 {a} s')
            dt=b-a
            values=calculate(util)
            for key in (phase,'全步'):
                if key not in stats:
                    stats[key]=[Stats() for _ in labels]
                for item,w in zip(stats[key],values):
                    item.add(dt,w)
            if trace and trace[-1][2]==values:
                trace[-1]=(trace[-1][0],b,values)
            else:
                trace.append((a,b,values))
            if details:
                events.writerow([micro,phase,name,a,b,*values,values[-1]*dt])
            count+=1
            last=b
        if not count:
            raise ValueError('输入中没有训练事件')
        maxima = rolling_max(trace)
        if maxima:
            for item,(w,t) in zip(stats['全步'],maxima):
                item.maximum_1s,item.start_1s = w,t
        summary=writer('power_summary.csv')
        summary.writerow(['阶段','模块','时长_s','平均_W','峰值_W','能耗_J','空闲_W','满载_W','功耗输入','最大1s平均_W','窗口开始_s','窗口结束_s'])
        for key in [k for k in stats if k!='全步']+['全步']:
            for i,(label,st) in enumerate(zip(labels,stats[key])):
                summary.writerow([key,label,st.duration,st.mean,st.peak,st.energy,*pairs[i],'input/power_config.py',
                                 st.maximum_1s,st.start_1s,None if st.start_1s is None else st.start_1s+1])
    totals=stats['全步']
    if not math.isclose(sum(x.energy for x in totals[:-1]),totals[-1].energy,rel_tol=1e-9,abs_tol=1e-9):
        raise ArithmeticError('模块能耗合计与整步能耗不一致')
    print('跨片 MoE 使用 ICI，NoC 流量按 HBM 读写量估计，NoC 默认带宽为暂定值。')
    print(f'{caption}  |  单设备  |  {count:,} 个事件  |  {last:.6f} s')
    print('模块       空闲 W     满载 W     平均 W   模拟峰值 W      能耗 J    最大1s均值 W    起止时间 s')
    for n,st,(idle,full) in zip(labels,totals,pairs):
        tag = n.ljust(6 if n!='合计' else 4)
        window = (f'{st.maximum_1s:12.3f}    {st.start_1s:.6f} – {st.start_1s+1:.6f}'
                  if st.maximum_1s is not None else '    不足 1 秒')
        print(f'{tag} {idle:10.3f} {full:10.3f} {st.mean:10.3f} {st.peak:12.3f} {st.energy:12.3f} {window}')
    if draw:
        from quick_view import Bins,plot
        # 局部图定位第一轮微批的前 60 ms，整步图覆盖所有微批及参数更新。
        short=min(last,.06)
        full=Bins(0,last,len(labels))
        detail=Bins(0,short,len(labels))
        for a,b,values in trace:
            full.add(a,b,values)
            detail.add(a,b,values)
        for row,st in zip(full.series,totals):
            if not math.isclose(math.fsum(row)*full.dx,st.energy,rel_tol=1e-8,abs_tol=1e-8):
                raise ArithmeticError('绘图积分与事件积分不一致')
        means=[st.mean for st in totals]
        peaks=[pair[1] for pair in watts]
        peaks.append(sum(peaks))
        source_label=caption
        for bins,title,filename in [(full,'完整训练步','power_timeline.png'),(detail,'起始时段放大','power_detail.png')]:
            plot(png_dir/filename,'单设备功耗  /  '+title,
                 f'{source_label}    ·    {count:,} 个事件    ·    时间窗口 {(bins.end-bins.start)*1000/bins.width:.4f} ms / 像素',
                 labels,bins,means,peaks,'W',
                 f'整步平均 {means[-1]:.2f} W     ·     事件峰值 {totals[-1].peak:.2f} W     ·     单步能耗 {totals[-1].energy/3600:.4f} Wh',
                 '曲线按时间加权，各行量程独立。合计覆盖图中所有模块。NoC 带宽为暂定值。TPE 与 LPU 均按单设备同类单元合计。')
    return totals


def run_case(args,mode):
    from_csv_file = args.input is not None
    sim = None if from_csv_file else Simulator(mode=mode).simulate_step()
    source = from_csv(input_csv(args.input)) if from_csv_file else from_simulator(sim)
    folder = '' if mode=='parallel' else mode
    print('\n正在计算',MODES.get(mode,'导入时间线'),flush=True)
    if args.events and not args.no_plot:
        source = list(source)
    totals=analyze(source,args.out,args.events,not args.no_plot,mode)
    if args.events and sim is not None:
        csv_dir=args.out/'csv'/folder
        sim.export(csv_dir/'timeline.csv')
        sim.summary(csv_dir/'stages.csv',display=False)
    if args.events and not args.no_plot:
        from step_images import generate
        generate(source,args.out,folder,MODES.get(mode,'导入时间线'))
    if sim:
        return sim,totals


def compare(cases,out,draw):
    path=out/'csv'/'comparison.csv'
    base=cases[0][0].stages()['全步']
    rows=[]
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['调度','模块','整步_s','相对串行加速比','平均利用率_%','平均_W','峰值_W','能耗_J',
                         '最大1s平均_W','窗口开始_s','窗口结束_s','忽略依赖下界_s','模块服务_s'])
        for sim,totals in cases:
            step=sim.stages()['全步']
            if not all(math.isclose(x,y,rel_tol=1e-9) for x,y in zip(base.work,step.work)):
                raise ArithmeticError('不同调度的总工作量不一致')
            ratio=base.seconds/step.seconds
            for i,(name,st,util) in enumerate(zip(NAMES+('合计',),totals,(*step.util(sim.hw),None))):
                writer.writerow([sim.mode,name,step.seconds,ratio,util,st.mean,st.peak,st.energy,
                                 st.maximum_1s,st.start_1s,None if st.start_1s is None else st.start_1s+1,
                                 sim.relaxed_seconds,sim.service[i] if i<len(NAMES) else None])
            rows.append((MODES[sim.mode],step.seconds,ratio,totals[-1]))
            print(f'{MODES[sim.mode]} {step.seconds:.6f} s，串行耗时 / 本模式耗时 = {ratio:.3f} 倍')
    print(f'忽略所有依赖，保留启动开销的整步理论下界 {sim.relaxed_seconds:.6f} s')
    if draw:
        from quick_view import comparison_plot
        comparison_plot(out/'png'/'comparison.png',rows,sim.relaxed_seconds)


def main():
    parser=argparse.ArgumentParser(description='同时计算全串行和算子内极限并行的模块功耗、1 秒滑窗峰值及能耗')
    parser.add_argument('--input',type=Path,help='仅分析已有时间线，写入 imported 子目录')
    parser.add_argument('--out',type=Path,default=OUTPUT,help='输出根目录，按 png 和 csv 分类')
    parser.add_argument('--events',action='store_true',help='覆盖逐事件 CSV 并输出完整训练步分图')
    parser.add_argument('--grouped',action='store_true',help='额外计算硬件配置里的自定义分组')
    parser.add_argument('--no-plot',action='store_true',help='只输出数字和 CSV，无需 Pillow')
    args=parser.parse_args()
    try:
        if args.input:
            if args.grouped:
                raise ValueError('已导出的时间线不能重新分组')
            if input_csv(args.input).resolve() in {(args.out/'csv'/'imported'/p).resolve()
                    for p in ('power_timeline.csv','power_summary.csv','index.csv')}:
                raise ValueError('请指定独立的输出目录以避免覆盖输入')
            run_case(args,'imported')
        else:
            modes=['serial','parallel']
            if args.grouped or INCLUDE_GROUPED:
                modes.append('grouped')
            compare([run_case(args,m) for m in modes],args.out,not args.no_plot)
        print('输出目录',args.out.resolve())
    except (OSError,ValueError,KeyError,MemoryError,ArithmeticError) as exc:
        parser.error(str(exc))


if __name__=='__main__':
    main()
