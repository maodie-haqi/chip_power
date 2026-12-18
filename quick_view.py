"""终端和 PNG 快览。PNG 使用 Pillow，图像按等时窗口加权，不需要导出 HTML。"""
from pathlib import Path
import sys
import math
from functools import lru_cache


def terminal(sim, units):
    stages = sim.stages()
    step = stages['全步']
    print(f'{sim.mode} | 全步 {step.seconds:.4f} s  |  {sim.hw.devices} 台设备  |  {sim.rounds} 轮微批')
    for name, value in zip(units, step.util(sim.hw)):
        n = round(value*.4)
        print(f'{name:<5} [{"#"*n}{"."*(40-n)}] {value:7.3f}%')
    print('  '.join(f'{k} {e.seconds:.4f}s' for k,e in stages.items() if k!='全步'))


class Bins:
    """把 [start,end) 内分段恒定的值按重叠时长积分到等宽像素。"""
    def __init__(self, start, end, count, width=1080):
        self.start, self.end = start, end
        self.dx = (end-start)/width
        self.width = width
        self.series = [[0.0]*width for _ in range(count)]

    def add(self, a, b, values):
        if b<=self.start or a>=self.end:
            return
        lo = max(0., (a-self.start)/self.dx)
        hi = min(self.width, (b-self.start)/self.dx)
        for j in range(int(lo),math.ceil(hi)):
            weight = min(j+1,hi)-max(j,lo)
            for row,v in zip(self.series,values):
                row[j] += v*weight


def render(sim, units, path):
    stages = sim.stages()
    step = stages['全步']
    bins = Bins(0,step.seconds,len(units))
    t = 0.
    cache = {}
    for _,e in sim.events():
        if id(e) not in cache:
            cache[id(e)] = e.util(sim.hw)
        bins.add(t,t+e.seconds,cache[id(e)])
        t += e.seconds
    summary = '   ·   '.join(f'{k} {e.seconds:.3f} s' for k,e in stages.items() if k!='全步')
    plot(path,'训练负载  /  完整训练步',f'{sim.mode}    ·    全步 {step.seconds:.3f} s    ·    {sim.rounds} 轮微批    ·    {sim.hw.devices} 台设备',
         units,bins,step.util(sim.hw),[100]*len(units),'%',summary,
         '覆盖前向、重算、反向、梯度累积与参数更新。运行 python step_images.py 可按微批查看利用率和功耗。')


def pillow():
    local = Path(__file__).resolve().parent/'.viz_deps'
    if local.is_dir() and str(local) not in sys.path:
        sys.path.insert(0,str(local))
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError as exc:
        raise ValueError('生成 PNG 需要 Pillow，请运行 python -m pip install pillow') from exc
    return Image,ImageDraw,ImageFont


def plot(path,title,subtitle,names,bins,means,peaks,unit,foot,note,*,bands=None,mean_label='全步平均'):
    Image,ImageDraw,ImageFont=pillow()
    def font(size,bold=False):
        return _cached_font(ImageFont,size,bold)
    w, h = 1450, 300+94*len(names)
    img = Image.new('RGB',(w,h),'#ffffff')
    pen = ImageDraw.Draw(img)
    ink, muted = '#122f45','#4b6275'
    def text(x,y,s,size=18,color=ink,bold=False,anchor='lm'):
        pen.text((x,y),s,font=font(size,bold),fill=color,anchor=anchor)
    text(44,45,title,32,bold=True)
    text(44,94,subtitle,20,muted)
    text(1404,45,'DEEPSEEK-V3   /   SIMULATION',17,'#166b72',True,'rm')
    text(1404,128,mean_label,17,muted,False,'rm')
    text(44,128,'模块 / 量程',16,muted)
    x0=165
    if bands:
        # 时间带与每行数据共用横坐标。一个像素内多个阶段按各自持续时间混色。
        legend_x = 165
        for name,color in bands[0]:
            pen.rectangle((legend_x,117,legend_x+13,130),fill=color)
            text(legend_x+21,124,name,15,muted)
            legend_x += 40+16*len(name)
        for i,color in enumerate(bands[1]):
            pen.line((x0+i,139,x0+i,148),fill=color)
    palette=['#2366ad','#387969','#8a63be','#b85916','#1d8399','#a34273','#0a768a','#a26b15','#17384e']
    for k,(name,row,avg,peak) in enumerate(zip(names,bins.series,means,peaks)):
        y=154+k*94
        text(44,y+21,name,22,bold=True)
        text(44,y+52,f'0–{peak:g} {unit}',15,muted)
        text(1404,y+34,f'{avg:.2f} {unit}',22,ink,True,'rm')
        pen.rectangle((x0,y,x0+bins.width-1,y+70),fill='#f0f4f7')
        color=palette[k%len(palette)]
        fill=tuple(round(c*.25+255*.75) for c in bytes.fromhex(color[1:]))
        pts=[]
        for i,v in enumerate(row):
            top=y+70-min(70,round(v*70/(peak or 1)))
            if top<y+70:
                pen.line((x0+i,top,x0+i,y+70),fill=fill)
            pts.append((x0+i,top))
        pen.line(pts,fill=color,width=2)
    for j in range(7):
        t=bins.start+(bins.end-bins.start)*j/6
        text(x0+bins.width*j//6,h-124,f'{t:.{5 if bins.end-bins.start < .1 else 3}f} s',16,muted,False,'mm')
    pen.line((44,h-96,w-44,h-96),fill='#ced9e0')
    text(44,h-65,foot,19,bold=True)
    text(44,h-28,note,17,muted)
    img.save(path,format='PNG',compress_level=2)


@lru_cache(None)
def _cached_font(image_font,size,bold):
    for family in ('msyhbd.ttc' if bold else 'msyh.ttc','NotoSansCJK-Regular.ttc','PingFang.ttc','DejaVuSans.ttf'):
        try:
            return image_font.truetype(family,size)
        except OSError:
            pass
    return image_font.load_default()


def comparison_plot(path,rows,bound):
    Image,ImageDraw,ImageFont=pillow()
    height=242+len(rows)*86
    image=Image.new('RGB',(1260,height),'white')
    pen=ImageDraw.Draw(image)
    def text(x,y,value,size=19,bold=False,anchor='lm',color='#17374b'):
        pen.text((x,y),value,font=_cached_font(ImageFont,size,bold),fill=color,anchor=anchor)
    text(42,46,'训练步耗时与单设备功耗',30,True)
    text(42,94,'相同的算子顺序和工作量，横条表示整步耗时。最大 1 秒均值按连续滑动窗口计算。',color='#526779')
    text(42,148,'调度方式')
    text(234,148,'耗时（秒）')
    for x,title in [(750,'加速比'),(905,'平均功耗'),(1078,'最大 1 秒均值'),(1210,'能耗')]:
        text(x,148,title,18,anchor='rm')
    for i,(name,seconds,ratio,st) in enumerate(rows):
        y=206+i*86
        text(42,y,name,21,True)
        width=330*seconds/rows[0][1]
        pen.rectangle((234,y-13,234+width,y+13),fill=['#57768b','#117966','#7558a2'][i])
        text(248+width,y,f'{seconds:.3f}',20,True)
        maximum='不足 1 秒' if st.maximum_1s is None else f'{st.maximum_1s:.2f} W'
        for x,value in [(750,f'{ratio:.2f}×'),(905,f'{st.mean:.2f} W'),(1078,maximum),(1210,f'{st.energy/1000:.2f} kJ')]:
            text(x,y,value,20,anchor='rm')
    text(42,height-40,f'忽略全部算子依赖并保留启动开销时，理论下界为 {bound:.3f} 秒。该下界仅供参考。',color='#526779')
    image.save(path,compress_level=2)
