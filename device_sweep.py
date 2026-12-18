"""固定训练与硬件配置，逐一改变设备数并比较三种调度。"""
import argparse
import csv
import math
from pathlib import Path

from deepseek_v3_cost import Hardware, MODES, Simulator, UNITS, G, U
from output_paths import OUTPUT
from power_timeline import POWER_WATTS, power, rolling_max


COUNTS = (64, 128, 256, 512, 1024, 1920, 3840, 7680, 15360)


def measure(sim):
    stages = sim.stages()
    step = stages['全步']
    pairs = [POWER_WATTS[name] for name in UNITS]

    def watts(event):
        return sum(power(pair, u) for pair, u in zip(pairs, event.util(sim.hw)))

    # 功耗是利用率的线性函数，整步平均值可直接由全步利用率计算。
    mean = watts(step)
    # 训练步为 A + (A + G) × (轮数 - 1) + U。连续相同的周期只需
    # 保留覆盖完整 1 秒窗口所需的周期，再多留一个周期覆盖所有起点。
    period = math.fsum(e.seconds for e in sim.template + sim.accum)
    repeats = min(sim.rounds-1, math.ceil(1/period)+1)
    blocks = [sim.template] + [sim.template + sim.accum]*repeats + [sim.optimizer]
    trace = []
    t = 0.
    for block in blocks:
        for e in block:
            trace.append((t, t+e.seconds, (watts(e),)))
            t += e.seconds
    peak = max(item[2][0] for item in trace)
    window = rolling_max(trace)
    n = sim.hw.devices
    return {'设备数': n, '调度': sim.mode, '微批轮数': sim.rounds, '整步_s': step.seconds,
            '单设备平均_W': mean, '单设备事件峰值_W': peak,
            '单设备最大1s平均_W': window[0][0] if window else None,
            '单设备能耗_J': mean*step.seconds, '集群平均_kW': mean*n/1000,
            '集群单步能耗_kWh': mean*n*step.seconds/3.6e6,
            '梯度累积_s': stages[G].seconds if G in stages else 0., '更新_s': stages[U].seconds,
            **{name+'_%': util for name,util in zip(UNITS,step.util(sim.hw))}}


def plot_sweep(rows, path):
    from quick_view import pillow, _cached_font
    Image, ImageDraw, ImageFont = pillow()
    image = Image.new('RGB', (1340, 610), 'white')
    draw = ImageDraw.Draw(image)
    ink, muted = '#17374b', '#50687b'

    def text(x,y,value,size=18,color=ink,bold=False,anchor='lm'):
        draw.text((x,y),value,font=_cached_font(ImageFont,size,bold),fill=color,anchor=anchor)

    counts = sorted({row['设备数'] for row in rows})
    colors = dict(zip(MODES, ('#506f90','#087c69','#8553ab')))
    text(40,43,'设备数量与平均功耗',31,bold=True)
    for i,mode in enumerate(MODES):
        x = 750+i*178
        draw.line((x,44,x+30,44),fill=colors[mode],width=5)
        text(x+40,43,MODES[mode],18)
    text(40,89,'每个点对应一种设备数量。横轴按设备数的对数排列，右图纵轴也采用对数刻度。',19,muted)
    for left,key,title,log in [(100,'单设备平均_W','单设备平均功耗（W）',False),
                               (770,'集群平均_kW','集群平均功耗（kW）',True)]:
        text(left,147,title,22,bold=True)
        values = [row[key] for row in rows]
        if log:
            if min(values) <= 0:
                raise ValueError('绘制对数图需要正功耗')
            low = math.floor(math.log10(min(values)))
            high = max(low+1, math.ceil(math.log10(max(values))))
            ticks = [10**i for i in range(low,high+1)]
        else:
            low,high = 0,max(5,math.ceil(max(values)/50)*50)
            ticks = [i*high/5 for i in range(6)]

        def x(n):
            return left+490*math.log(n/counts[0])/(math.log(counts[-1]/counts[0]) or 1)

        def y(v):
            return 490-295*((math.log10(v) if log else v)-low)/(high-low)

        for tick in ticks:
            draw.line((left,y(tick),left+490,y(tick)),fill='#dce4eb',width=2)
            text(left-12,y(tick),f'{tick:g}',16,muted,anchor='rm')
        last = -100
        for n in counts:
            if x(n)-last >= 54:
                text(x(n),518,str(n),16,muted,anchor='mm')
                last = x(n)
        for mode,color in colors.items():
            points = sorted((x(r['设备数']),y(r[key])) for r in rows if r['调度']==mode)
            if len(points)>1:
                draw.line(points,fill=color,width=4)
            for a,b in points:
                draw.ellipse((a-5,b-5,a+5,b+5),fill=color)
    text(40,572,'横轴为设备数（台）。集群功耗按单设备均值乘设备数计算，仅包括模型中的八个模块。',18,muted)
    image.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--devices', nargs='+', type=int, default=COUNTS)
    parser.add_argument('--out', type=Path, default=OUTPUT/'csv'/'device_sweep.csv')
    parser.add_argument('--plot', action='store_true', help='在 CSV 同目录生成同名 PNG')
    args = parser.parse_args()
    if args.out.suffix.lower() != '.csv':
        parser.error('--out 须为 CSV 文件')
    rows = []
    for n in args.devices:
        for mode in MODES:
            sim = Simulator(hw=Hardware(devices=n), mode=mode).simulate_step()
            row = measure(sim)
            rows.append(row)
            print(f"{n:5} 台  {mode:8}  单设备 {row['单设备平均_W']:7.3f} W  集群 {row['集群平均_kW']:9.3f} kW  每步 {row['集群单步能耗_kWh']:.4f} kWh")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('已写入', args.out.resolve())
    if args.plot:
        plot_sweep(rows,args.out.with_suffix('.png'))


if __name__ == '__main__':
    main()
