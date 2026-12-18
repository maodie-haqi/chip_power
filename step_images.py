"""一次生成完整训练步的利用率、功耗配对图片。

python step_images.py
python step_images.py --input timeline.csv --out output
每轮微批（含该轮的梯度累积）一组，末尾的 AdamW 更新单独一组。
所有图均保留训练步起点为 0 的绝对时间。00 为总览，index.csv 列出连续分段。
"""
import argparse
import csv
import math
from functools import lru_cache
from itertools import groupby
from pathlib import Path

from power_timeline import POWER_WATTS, NAMES, from_csv, from_simulator, power
from output_paths import OUTPUT, input_csv, mode_folder
from deepseek_v3_cost import MODES, Simulator, write_schedule_comparison
import re
import shutil
from quick_view import Bins, plot

COLORS = {'前向':'#237eb0','重算':'#db8a23','反向':'#168475','梯度累积':'#8251a8','更新':'#b54568'}
ADAM = {'一阶矩':'#315d92','二阶矩':'#217873','偏差校正与权重更新':'#ab5169'}


def phase_band(events, update):
    palette = ADAM if update else COLORS
    def label(event):
        return event[2].split('/')[-1] if update else event[1]
    spans = []
    for key, group in groupby(events,key=label):
        first = last = next(group)
        for last in group:
            pass
        spans.append((first[3],last[4],key))
    present = {name for _,_,name in spans}
    colors = {name:tuple(bytes.fromhex(code[1:])) for name,code in palette.items() if name in present}
    if present-set(colors):
        raise ValueError(f'未知阶段 {present-set(colors)}')
    bands = Bins(events[0][3],events[-1][4],3)
    for a,b,key in spans:
        bands.add(a,b,colors[key])
    pixels = [tuple(round(x) for x in col) for col in zip(*bands.series)]
    return list(colors.items()),pixels


def generate(source,out,folder='',caption='算子内极限并行'):
    if set(POWER_WATTS)!=set(NAMES):
        raise ValueError('请检查 POWER_WATTS 中的模块名')
    watts = tuple(POWER_WATTS[n] for n in NAMES)
    source_note = '单设备配置功耗'
    full_power = [pair[1] for pair in watts]
    full_power.append(sum(full_power))
    @lru_cache(maxsize=8192)
    def values(util):
        p = tuple(power(pair,u) for pair,u in zip(watts,util))
        return util+p+(sum(p),)

    events = source if isinstance(source,list) else list(source)
    if not events:
        raise ValueError('时间线为空')
    last = 0.
    for _,_,_,a,b,_ in events:
        if not (math.isclose(a,last,abs_tol=1e-10,rel_tol=1e-12) and math.isfinite(b) and b>a):
            raise ValueError(f'时间线不连续，位置 {a} s')
        last=b
    groups = [(i,list(group)) for i,group in groupby(events,key=lambda e:e[0])]
    rounds = len(groups)-1
    if rounds<1 or [i for i,_ in groups] != list(range(1,rounds+1))+[0]:
        raise ValueError('需要完整的微批序列及最后的更新阶段')
    png_dir,csv_dir = out/'png'/folder,out/'csv'/folder
    png_dir.mkdir(exist_ok=True,parents=True)
    csv_dir.mkdir(exist_ok=True,parents=True)
    index = csv_dir/'index.csv'
    previous = set()
    if index.is_file():
        with index.open(encoding='utf-8-sig',newline='') as f:
            for entry in csv.DictReader(f):
                for col in ('利用率图','功耗图'):
                    name = entry.get(col,'')
                    if name and re.fullmatch(r'[0-9]+_(micro|update)_(power|util)\.png',name):
                        previous.add(name)
    digits = max(2,len(str(rounds+1)))
    n = len(NAMES)
    def pair(group,number,slug,title):
        a,b=group[0][3],group[-1][4]
        duration=b-a
        bins=Bins(a,b,2*n+1)
        peak_w=0.
        for _,_,_,start,end,util in group:
            point=values(util)
            bins.add(start,end,point)
            peak_w=max(peak_w,point[-1])
        means=[math.fsum(row)/bins.width for row in bins.series]
        bands=phase_band(group,slug=='update')
        mean_label='全步平均' if not number else '本段平均'
        stem=f'{number:0{digits}d}_{slug}' if number else '00_step'
        subtitle=f'{caption}   ·   {a:.6f} – {b:.6f} s   ·   时长 {duration:.6f} s   ·   {len(group):,} 个事件'
        util_name,power_name=stem+'_util.png',stem+'_power.png'
        series=bins.series
        bins.series=series[:n]
        plot(png_dir/util_name,'硬件利用率  /  '+title,subtitle,NAMES,bins,means[:n],[100]*n,'%',
             f'计算与访存均按各自理论峰值折算     ·     每像素 {bins.dx*1000:.4f} ms',
             '横轴为从训练步起点开始的时间。色带显示训练阶段，曲线按每个事件在时间窗口内的持续时间加权。',
             bands=bands,mean_label=mean_label)
        bins.series=series[n:]
        plot(png_dir/power_name,'单设备功耗  /  '+title,subtitle+'   ·   '+source_note,
             NAMES+('合计',),bins,means[n:],full_power,'W',
             f'{mean_label} {means[-1]:.3f} W     ·     事件峰值 {peak_w:.3f} W     ·     能耗 {means[-1]*duration:.3f} J',
             '横轴为从训练步起点开始的时间。各行功耗量程独立，各模块功耗按时间加权，NoC 默认带宽为暂定值。',
             bands=bands,mean_label=mean_label)
        return [number,title,a,b,duration,len(group),means[-1],peak_w,means[-1]*duration,util_name,power_name]

    overview=pair(events,0,'step',f'完整训练步 · {rounds} 轮微批')
    rows=[]
    for i,group in groups:
        if i:
            rows.append(pair(group,i,'micro',f'微批 {i:02d} / {rounds}'))
        else:
            rows.append(pair(group,rounds+1,'update','AdamW 参数更新'))
    if not math.isclose(math.fsum(x[8] for x in rows),overview[8],rel_tol=1e-9,abs_tol=1e-8):
        raise ArithmeticError('分段能耗之和与整步不一致')
    # 只移除旧索引中记录且本次已没有对应轮次的程序生成图。
    current = {name for row in rows for name in row[-2:]}
    for name in previous-current:
        stale = png_dir/name
        if stale.is_file() and not stale.is_symlink() and stale.resolve().parent==png_dir.resolve():
            stale.unlink()
    shutil.copyfile(png_dir/overview[-2],png_dir/'overview.png')
    with index.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['序号','分段','开始_s','结束_s','持续_s','事件数','单设备平均_W','单设备峰值_W','单设备能耗_J','利用率图','功耗图'])
        writer.writerows(rows)
    print(f'{len(events):,} 个事件，完整训练步 {last:.6f} s，单设备能耗 {overview[8]:.3f} J')
    print(f'已生成 {2*(len(rows)+1)} 张图片，含整步总览、{rounds} 轮微批和更新。输出目录 {out.resolve()}')


def main():
    parser=argparse.ArgumentParser(description='按微批生成完整一步的功耗和利用率图')
    parser.add_argument('--out',type=Path,default=OUTPUT,help='图片目录')
    parser.add_argument('--input',type=Path,help='已有的 timeline.csv，省略则按当前配置模拟')
    args=parser.parse_args()
    try:
        if args.input and args.input.resolve()==(args.out/'csv'/'index.csv').resolve():
            raise ValueError('索引不能覆盖输入文件')
        if args.input:
            generate(from_csv(input_csv(args.input)),args.out,caption='导入时间线')
        else:
            sims = [Simulator(mode=mode).simulate_step() for mode in MODES]
            write_schedule_comparison(sims,args.out/'csv'/'schedule_comparison.csv')
            for sim in sims:
                generate(from_simulator(sim),args.out,mode_folder(sim.mode),MODES[sim.mode])
    except (ValueError,KeyError,OSError,MemoryError,ArithmeticError) as exc:
        parser.error(str(exc))


if __name__=='__main__':
    main()
