# -*- coding: utf-8 -*-
"""DeepSeek-V3-Base 预训练计算量与数据搬运量估算。Python 3.9+，只用标准库。

运行示例
    python deepseek_v3_cost.py
    python deepseek_v3_cost.py --quick --png
    python deepseek_v3_cost.py --timeline-csv timeline.csv --html timeline.html
    python deepseek_v3_cost.py --tpe-fp8-flops 8e14 --tpe-bf16-flops 4e14 --vpu-ops 6e13 --lpu-tiles-per-second 1e7 --util-limit .9
    python deepseek_v3_cost.py --details --csv costs.csv
    python deepseek_v3_cost.py --micro-batch 2 --seq-len 8192 --tokens 1e12
    python deepseek_v3_cost.py --no-mtp --no-checkpoint --attention stored

来源
    https://arxiv.org/html/2412.19437v2  第 2、3.2、3.3、4.2 节
    https://huggingface.co/deepseek-ai/DeepSeek-V3-Base/raw/main/config.json
    https://github.com/deepseek-ai/DeepSeek-V3/blob/main/README_WEIGHTS.md
    https://arxiv.org/abs/2307.08691  FlashAttention-2 反向重算

所有行以一个原始输入 token 为分母，跨全模型合计。按满长、无 padding 的因果序列
取均值。MTP 也按满长近似，忽略边界标签。矩阵用数学 FLOP，1 MAC = 2 FLOP。
向量用标量等价操作数，含逐元素、归约、比较，exp、除法、rsqrt 各计 1 OP。
不同 OP 的硬件开销不同。忽略量化/反量化、FP8 分块缩放与提升累加、Top-K 选择、
辅助损失、梯度裁剪等实现细节。AdamW 单独按一次全局更新给出，不混入 token 总计。

逻辑读写按算子接口对输入、输出各计一次，不是 HBM 实测流量或显存容量。只计
主要张量，忽略缓存、分块重读、额外格式转换、梯度跨微批累加、临时缓冲和通信打包。
专家收发量单独计，不能与算子读写直接相加；不含 DP、PP、协议头和路由元数据。
"""
import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass, fields
from decimal import Decimal, InvalidOperation
from pathlib import Path

from input.hardware_config import HardwareConfig, MODULE_GROUPS, SERIAL_ORDER
from input.model_config import Model, Run
from output_paths import mode_folder, output_file


@dataclass(frozen=True)
class Row:
    name: str
    phase: str
    matrix: float = 0        # FLOP/token
    vector: float = 0        # OP/token
    activation: float = 0    # B/token，激活及其梯度
    weight: float = 0        # B/token，参数及其梯度
    dispatch: float = 0      # B/token，按路由分支计，含本地
    combine: float = 0       # B/token，同上
    layout: float = 0        # LPU 实际重排元素数/token
    layout_bytes: float = 0  # VMEM 重排读写 B/token

    tpe_dtype: str = ''      # 仅有矩阵计算的算子使用 fp8 或 bf16

    outputs: tuple = ()      # 每个线性层 GEMM 的输出 (M,N)，反向分别为 dX 与 dW

    @property
    def io(self):
        return self.activation + self.weight

    @property
    def moe(self):
        return self.dispatch + self.combine


F, B, R = '前向', '反向', '重算'


def estimate(run=Run(), m=Model()):
    """返回逐算子逐阶段的每 token 开销，可在其他 Python 程序中直接调用。"""
    if min(run.seq_len, run.micro_batch, run.global_batch, run.tokens, run.ep_size) < 1:
        raise ValueError('长度、批大小、token 数、EP 数均须为正整数')
    if not 0 <= m.dense_layers <= m.layers or not 1 <= m.top_k <= m.experts:
        raise ValueError('请检查 input/model_config.py 中的稠密层数与每 token 路由专家数')
    if m.experts % run.ep_size:
        raise ValueError(f'EP 数必须能整除 {m.experts} 个路由专家')
    if run.attention not in ('flash', 'stored') or run.precision not in ('mixed', 'bf16'):
        raise ValueError('注意力或精度模式无效')
    rows = []
    d, h, q, c = m.hidden, m.heads, m.q_rank, m.kv_rank
    r, a, v = m.rope, m.nope + m.rope, m.value
    k, e = m.top_k, m.experts
    local = run.seq_len * run.micro_batch
    low = 1 if run.precision == 'mixed' else 2
    high, grad = 2, 4  # BF16 激活和 FP32 权重梯度。特殊缓存格式近似为 BF16。

    def linear(name, n, x, y, *, routed=False, sensitive=False, replay=False):
        # n 为层数乘以每 token 调用次数。X[T,x] @ W[x,y] → Y[T,y]。
        # 专家均衡路由，每个专家平均处理 local * EP * top_k / experts 个 token。
        # W 在同一微批同一 GEMM 内摊销，极小批时只算非空专家，每个至少一次调用。
        t = max(1, local * run.ep_size * k / e) if routed else local
        size = high if sensitive else low
        dtype = 'fp8' if size == 1 else 'bf16'
        params = n * x * y / t
        flops = 2 * n * x * y
        # F 读 X,W 写 Y。B 分 dX=dY W^T 与 dW=X^T dY，dY 读两次。
        f_act = n * (size * x + high * y)
        b_act = n * (size * (x + 2*y) + high * x)
        rows.append(Row(name, F, flops, activation=f_act, weight=params * size, tpe_dtype=dtype, outputs=((t,y),)))
        rows.append(Row(name, B, 2*flops, activation=b_act, weight=params * (size + grad), tpe_dtype=dtype, outputs=((t,x),(x,y))))
        if replay and run.checkpoint:
            rows.append(Row(name, R, flops, activation=f_act, weight=params * size, tpe_dtype=dtype, outputs=((t,y),)))

    def vec(name, phase, ops, elements=0):
        rows.append(Row(name, phase, vector=ops, activation=elements*high))

    def layout(name, phase, elements, size=2):
        # 显式重排以单设备 VMEM 内分块读写估算，视图变化及 GEMM 内转置不另计。
        rows.append(Row(name,phase,layout=elements,layout_bytes=2*size*elements))

    def norm(name, n, width):
        # RMSNorm 近似每元素前向 4 OP，反向 10 OP（含缩放参数梯度）。
        # gamma 每微批读一次，d_gamma 写一次，忽略每行的几个标量。
        z = n * width
        for phase in ([F, B, R] if run.checkpoint else [F, B]):
            back = phase == B
            rows.append(Row(name, phase, vector=z*(10 if back else 4),
                            activation=z*high*(3 if back else 2),
                            weight=z*(high + grad*back)/local))

    def attention(prefix, n):
        linear(prefix+'Q 降维', n, d, q)
        linear(prefix+'Q 升维', n, q, h*a, replay=True)
        linear(prefix+'KV 降维及共享 K_R', n, d, c+r)
        linear(prefix+'KV 升维', n, c, h*(m.nope+v), replay=True)
        linear(prefix+'输出投影', n, h*v, d)
        norm(prefix+'Q/KV 压缩归一化', n, q+c)
        # RoPE 每二元组 4 乘 2 加。K_R 只旋转一次，反向各头的梯度求和。
        # 以显式 Q/K/V 头布局转置和输出逆转置为例。重算仅重新布局升维的输出。
        for phase in (F,B):
            layout(prefix+'transpose QKV',phase,n*h*(2*a+v))
            layout(prefix+'transpose O',phase,n*h*v)
        if run.checkpoint:
            layout(prefix+'transpose QKV',R,n*h*(a+m.nope+v))
        rot = n * (h+1) * r
        vec(prefix+'RoPE', F, 3*rot, 2*rot)
        vec(prefix+'RoPE', B, 3*rot + n*(h-1)*r, 2*rot)
        # S(S+1)/2 个有效位置对，除以 S 得每 token 均值。按展开的 K 计读写。
        pairs = n * h * (run.seq_len+1) / 2
        qk, pv = 2*pairs*a, 2*pairs*v
        flash = run.attention == 'flash'
        # 融合模式 F 读 Q,K,V 写 O 与 LSE。B 读 Q,K,V,O,dO,LSE 写 dQ,dK,dV。
        # stored 模式按压紧的下三角估算，另计 S,P,dP,dS 的算子接口。
        f_io = n*h*(2*a+2*v)*high + (4*n*h if flash else 2*pairs*high)
        b_io = n*h*(4*a+(4 if flash else 3)*v)*high + (4*n*h if flash else 5*pairs*high)
        rows.append(Row(prefix+'QK^T 与 PV', F, qk+pv, activation=f_io, tpe_dtype='bf16'))
        rows.append(Row(prefix+'QK^T 与 PV', B, 2*(qk+pv), activation=b_io, tpe_dtype='bf16'))
        # F 缩放、max、减、exp、sum、归一化。B 采用行点积及 softmax 导数。
        vec(prefix+'缩放与 Softmax', F, 6*pairs, 0 if flash else 2*pairs)
        if flash:
            rows.append(Row(prefix+'QK^T', R, qk, tpe_dtype='bf16'))  # 访问已计入融合反向接口
            vec(prefix+'从 LSE 恢复概率', R, 3*pairs)
            vec(prefix+'缩放与 Softmax', B, 3*pairs + 2*n*h*v)
        else:
            vec(prefix+'缩放与 Softmax', B, 5*pairs, 3*pairs)

    def ffn(name, n, width, routed=False, moe=False):
        linear(name+' gate/up', n, d, 2*width, routed=routed)
        linear(name+' down', n, width, d, routed=routed)
        w = n*width
        # sigmoid 约 4 OP，SiLU 和门乘再 2 OP。导数按已知 sigmoid 约 8 OP。
        vec(name+' SwiGLU', F, 6*w, 3*w)
        vec(name+' SwiGLU', B, 8*w, 5*w)
        if moe and run.checkpoint:
            vec(name+' SwiGLU', R, 6*w, 3*w)

    def block(prefix, layers, dense):
        attention(prefix+'MLA ', layers)
        norm(prefix+'子层 RMSNorm', 2*layers, d)
        z = 2*layers*d  # 每层两次残差，反向各一次分支梯度相加
        for phase in (F, B):
            vec(prefix+'残差', phase, z, 3*z)
        if dense:
            ffn(prefix+'稠密 FFN', dense, m.dense_ffn)
        n = layers - dense
        if not n:
            return
        linear(prefix+'路由投影', n, d, e, sensitive=True)
        # sigmoid、偏置与选中权重的归一化。忽略分组排序和离散索引开销。
        vec(prefix+'路由权重', F, n*(5*e+3*k), n*(e+k))
        vec(prefix+'路由权重', B, n*8*k, n*(e+2*k))
        ffn(prefix+'共享专家', n*m.shared, m.expert_ffn, moe=True)
        ffn(prefix+'路由专家', n*k, m.expert_ffn, routed=True, moe=True)
        # 前向加权求和，反向包含权重梯度点积、输出梯度分发、输入梯度合并。
        vec(prefix+'专家加权与合并', F, n*2*k*d, n*((k+2)*d+k))
        vec(prefix+'专家加权与合并', B, n*4*k*d, n*((3*k+3)*d+2*k))
        for phase in (F, B):
            layout(prefix+'permute dispatch',phase,n*k*d,low)
            layout(prefix+'permute combine',phase,n*k*d,high)
            rows.append(Row(prefix+'MoE 通信', phase, dispatch=n*k*d*low, combine=n*k*d*high))

    def heads(prefix):
        # embedding 是查表。反向 scatter-add 读梯度、读写 FP32 累加缓冲。
        rows.append(Row(prefix+'词嵌入', F, activation=high*d, weight=high*d))
        rows.append(Row(prefix+'词嵌入', B, vector=d, activation=high*d, weight=2*grad*d))
        norm(prefix+'最终 RMSNorm', 1, d)
        linear(prefix+'词表投影', 1, d, m.vocab, sensitive=True)
        vec(prefix+'交叉熵', F, 5*m.vocab, 2*m.vocab)
        vec(prefix+'交叉熵', B, 2*m.vocab, 2*m.vocab)

    block('主干/', m.layers, m.dense_layers)
    heads('主干/')
    if run.mtp:
        norm('MTP/输入 RMSNorm', 2, d)
        linear('MTP/拼接投影', 1, 2*d, d)
        block('MTP/', 1, 0)
        heads('MTP/')  # 共享权重，仍需再做一次词表投影
    return rows


def parameters(m=Model()):
    """主干总量、主干激活量（含两张词表）、MTP 新增量。忽略非训练偏置和量化元数据。"""
    d, h, q, c = m.hidden, m.heads, m.q_rank, m.kv_rank
    common = (d*q + q*h*(m.nope+m.rope) + d*(c+m.rope) + c*h*(m.nope+m.value)
              + h*m.value*d + 2*d + q+c)
    tables = 2*d*m.vocab + d
    dense = 3*d*m.dense_ffn
    expert = 3*d*m.expert_ffn
    def moe(count):
        return d*m.experts + (m.shared+count)*expert
    def backbone(count):
        return (tables + m.layers*common + m.dense_layers*dense
                + (m.layers-m.dense_layers)*moe(count))
    return backbone(m.experts), backbone(m.top_k), common + moe(m.experts) + 2*d*d + 3*d


def total(rows):
    return Row('合计', '全部', *(sum(getattr(row, field) for row in rows)
               for field in ('matrix', 'vector', 'activation', 'weight', 'dispatch', 'combine', 'layout', 'layout_bytes')))


def report(rows, run, details=False):
    main, active, mtp = parameters()
    p = main + mtp*run.mtp
    print('DeepSeek-V3-Base | 预训练理论估算 | 全模型合计')
    print(f'主干 {main/1e9:.3f}B 参数，激活 {active/1e9:.3f}B，MTP 新增 {mtp*run.mtp/1e9:.3f}B')
    print(f'序列长 {run.seq_len:,}，本地微批 {run.micro_batch} 条，EP {run.ep_size}，'
          f'参考全局批 {run.global_batch:,} 条，训练 {run.tokens:,} token')
    print(f'精度 {run.precision}，注意力 {run.attention}，选择性重算 {run.checkpoint}，MTP {run.mtp}')
    t = total(rows)
    print('\n每 token 分解              矩阵 FLOP        向量 OP        算子读写 B       MoE 载荷 B')
    def show(label, row):
        pad = 25 - sum(2 if ord(ch) > 127 else 1 for ch in label)
        print(label + ' '*max(1,pad) + f'{row.matrix:13.6e}  {row.vector:13.6e}  {row.io:15.6e}  {row.moe:15.6e}')
    for phase in (F,B,R):
        show(phase, total([x for x in rows if x.phase == phase]))
    show('合计', t)
    if run.mtp:
        show('其中 MTP', total([x for x in rows if x.name.startswith('MTP/')]))
    print(f'读写拆分为激活及梯度 {t.activation/1e6:.3f} MB，权重及梯度 {t.weight/1e6:.3f} MB')
    print(f'LPU 每 token 重排 {t.layout:,.0f} 个元素，额外 VMEM 读写 {t.layout_bytes/1e6:.3f} MB')
    print(f'MoE 分发 {t.dispatch/1e6:.3f} MB，合并 {t.combine/1e6:.3f} MB，含本地分支')
    if details:
        print('\n按算子汇总，每 token，列顺序同上')
        for name in dict.fromkeys(x.name for x in rows):
            show(name, total([x for x in rows if x.name == name]))
    print('\n范围                     矩阵 FLOP        向量 OP        算子读写 B       MoE 载荷 B')
    for name, n in [('一条序列', run.seq_len), ('全局一步', run.step_tokens), ('全部训练 token', run.tokens)]:
        show(name, Row('', '', t.matrix*n, t.vector*n, activation=t.io*n, dispatch=t.moe*n))
    # m 更新 3，v 更新 4，偏差校正 2，sqrt/加 eps/除法 3，衰减和更新 3。
    # 读 FP32 梯度，读写 FP32 主权重和两份 BF16 矩，共 20 B/参数。
    print(f'另计一次 AdamW 更新约 {15*p:.6e} OP、{20*p:.6e} B，未计计算权重副本刷新。')
    print('向量按标量等价 OP 估计，未计量化、Top-K 选择等。1 MAC = 2 FLOP，1 MB = 10^6 B。')
    print('算子读写为逻辑张量流量。MoE 按分支计载荷，未按节点合并。两者均非实测，不相加。')


def export_csv(path, rows, run):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['算子','阶段','范围','token数','矩阵_FLOP','向量_OP','激活及梯度_B',
                         '权重及梯度_B','算子读写_B','MoE分发_B','MoE合并_B','MoE载荷_B','LPU重排元素','LPU读写_B','TPE精度'])
        for scope, n in [('每token',1), ('全局一步',run.step_tokens), ('训练总量',run.tokens)]:
            for x in rows:
                writer.writerow([x.name, x.phase, scope, n] + [v*n for v in (
                    x.matrix, x.vector, x.activation, x.weight, x.io, x.dispatch, x.combine, x.moe, x.layout, x.layout_bytes)] + [x.tpe_dtype.upper()])


def token_count(s):
    try:
        n = Decimal(s)
        if n.is_finite() and n > 0 and n == n.to_integral_value():
            return int(n)
    except InvalidOperation:
        pass
    raise argparse.ArgumentTypeError('请给出正整数，如 14800000000000 或 14.8e12')


def main():
    parser = argparse.ArgumentParser(description='DeepSeek-V3 预训练计算和逻辑流量估算',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--seq-len', type=int, default=Run.seq_len, help='序列长度')
    parser.add_argument('--micro-batch', type=int, default=Run.micro_batch, help='本地微批序列数，用于权重摊销')
    parser.add_argument('--global-batch', type=int, default=Run.global_batch, help='一次参数更新的全局序列数')
    parser.add_argument('--tokens', type=token_count, default=Run.tokens, help='总训练 token 数')
    parser.add_argument('--ep-size', type=int, default=Run.ep_size, help='专家并行度，用于专家权重摊销')
    parser.add_argument('--precision', choices=['mixed','bf16'], default=Run.precision, help='主要线性层及分发精度')
    parser.add_argument('--attention', choices=['flash','stored'], default=Run.attention, help='融合重算或保存因果概率矩阵')
    parser.add_argument('--mtp', action=argparse.BooleanOptionalAction, default=Run.mtp, help='多 token 预测模块')
    parser.add_argument('--checkpoint', action=argparse.BooleanOptionalAction, default=Run.checkpoint, help='选择性重算，Flash 内部重算独立')
    parser.add_argument('--details', action='store_true', help='显示各算子的每 token 明细')
    parser.add_argument('--csv', type=Path, help='将各范围逐算子逐阶段的数据写入指定 CSV')
    for key, text in {
        'tpe_count':'TPE 数量', 'arrays_per_tpe':'每个 TPE 阵列数',
        'array_rows':'阵列行数', 'array_cols':'阵列列数',
        'tpe_fp8_flops':'FP8 矩阵峰值 FLOP/s', 'tpe_bf16_flops':'BF16 矩阵峰值 FLOP/s',
        'vpu_ops':'向量峰值 OP/s', 'lpu_count':'转置单元数', 'lpu_rows':'转置块行数',
        'lpu_cols':'转置块列数', 'lpu_tiles_per_second':'每个 LPU 的转置吞吐量，块/s',
        'hbm_bandwidth':'HBM 带宽 B/s', 'vmem_bandwidth':'VMEM 带宽 B/s', 'pcie_bandwidth':'主机链路 B/s',
        'ici_bandwidth':'片间单向带宽 B/s', 'noc_bandwidth':'片上网络总带宽 B/s（默认值为假设）',
        'hbm_capacity':'HBM 容量 B', 'vmem_capacity':'VMEM 容量 B', 'tile_bytes':'每块缓冲 B，需双缓冲',
        'util_limit':'全部模块峰值上限比例 (0,1]', 'launch_us':'每事件启动开销 us',
        'devices':'理想均分的设备数', 'saved_bytes':'手动指定每设备保存的激活总 B，0 表示自动估算',
    }.items():
        flags = ['--'+key.replace('_','-')]
        legacy = {'tpe_fp8_flops':'--mxu-fp8-flops','tpe_bf16_flops':'--mxu-bf16-flops',
                  'ici_bandwidth':'--link-bandwidth'}
        if key in legacy:
            flags.append(legacy[key])
        parser.add_argument(*flags, type=HardwareConfig.__annotations__[key],
                            default=getattr(HardwareConfig,key), help=text if key=='devices' else '单设备 '+text)
    parser.add_argument('--tpe-flops','--mxu-flops', type=float, help='同时指定两种精度的 TPE 峰值')
    parser.add_argument('--mode',choices=['all',*MODES],default='all',help='默认比较三种调度，也可指定单一模式')
    parser.add_argument('--quick', action='store_true', help='仅显示终端利用率条形图和训练阶段耗时')
    parser.add_argument('--png', nargs='?', const=Path('overview.png'), type=Path, help='导出静态概览，默认 overview.png')
    parser.add_argument('--timeline-csv', type=Path, help='按时间顺序导出一次全局更新的所有事件')
    parser.add_argument('--html', type=Path, help='生成可离线查看的硬件时间线')
    parser.add_argument('--summary-csv', type=Path, help='导出分阶段的计算、搬运、时间与利用率')
    parser.add_argument('--cost-only', action='store_true', help='只估算理论量，跳过硬件调度')
    args = parser.parse_args()
    if args.tpe_flops is not None:
        if any(opt.split('=')[0] in ('--tpe-fp8-flops','--tpe-bf16-flops','--mxu-fp8-flops','--mxu-bf16-flops') for opt in sys.argv[1:]):
            parser.error('--tpe-flops 不能与分精度峰值同时指定')
        args.tpe_fp8_flops = args.tpe_bf16_flops = args.tpe_flops
    try:
        if args.cost_only and (args.timeline_csv or args.summary_csv or args.html or args.png or args.quick):
            raise ValueError('--cost-only 与时间线输出不兼容')
        modes = tuple(MODES) if args.mode == 'all' else (args.mode,)
        if args.cost_only:
            modes = ()
        if args.csv:
            args.csv = output_file(args.csv,'csv')
        comparison = None
        if len(modes) > 1:
            args.summary_csv = args.summary_csv or Path('stages.csv')
            comparison = output_file(args.summary_csv,'csv').with_name('schedule_comparison.csv')
        outputs = {}
        paths = [p for p in (args.csv, comparison) if p]
        for mode in modes:
            files = {}
            for field,folder in [('summary_csv','csv'),('timeline_csv','csv'),('png','png'),('html','html')]:
                path = getattr(args,field)
                if path:
                    path = output_file(path,folder)
                    if comparison:
                        path = path.parent/mode_folder(mode)/path.name
                        path.parent.mkdir(parents=True,exist_ok=True)
                    files[field] = path
                    paths.append(path)
            outputs[mode] = files
        paths = [p.resolve() for p in paths]
        base = Path(__file__).resolve().parent
        sources = set(base.glob('*.py')) | set((base/'input').glob('*.py'))
        if len(set(paths)) != len(paths) or sources.intersection(paths):
            raise ValueError('各输出路径须互不相同且不能覆盖脚本')
        run = Run(**{k:getattr(args,k) for k in Run.__annotations__})
        rows = estimate(run)
        if not args.quick:
            report(rows,run,args.details)
        if args.csv:
            export_csv(args.csv,rows,run)
        if args.cost_only:
            if args.csv:
                print('已写入',args.csv)
            return
        hw = Hardware(**{f.name: getattr(args, f.name) for f in fields(HardwareConfig)})
        sims = [Simulator(run,hw,mode=mode).simulate_step() for mode in modes]
        for sim in sims:
            files = outputs[sim.mode]
            if args.quick:
                from quick_view import terminal
                terminal(sim,UNITS)
            sim.summary(files.get('summary_csv'),display=not args.quick)
            if args.png:
                from quick_view import render
                render(sim,UNITS,files['png'])
            if args.timeline_csv:
                sim.export(files['timeline_csv'])
            if args.html:
                sim.html(files['html'])
        for path in paths:
            if not comparison or path != comparison.resolve():
                print('已写入',path)
        if comparison:
            write_schedule_comparison(sims,comparison)
    except (ArithmeticError,ValueError,OSError,MemoryError) as exc:
        parser.error(str(exc))


# --------------------- 一步训练的硬件时间线 ---------------------
# 模型为理想均衡的设备池。所有事件的工作量按全池记录，硬件输入按单设备记录。
# 对同一算子假设分块流水，算术、访存可重叠。相邻算子按依赖次序串行。
# 不仿真 DualPipe、DP 同步、网络拓扑和算子内部的逐周期脉冲。
U, G = '更新', '梯度累积'
UNITS = ('TPE','VPU','LPU','HBM','VMEM','PCIe','ICI','NoC')
COLUMNS = ('TPE_FLOP','VPU_OP','LPU_元素数','HBM_B','VMEM_B','PCIe_B','ICI_B','NoC_B')


MODES = {'serial':'全串行', 'grouped':'自定义分组', 'parallel':'算子内极限并行'}


def write_schedule_comparison(sims, path):
    stages = {sim.mode: sim.stages() for sim in sims}
    base = stages['serial']['全步']
    phases = [name for name in stages['serial'] if name != '全步']
    rows = []
    for sim in sims:
        case = stages[sim.mode]
        step = case['全步']
        if not all(math.isclose(x,y,rel_tol=1e-9) for x,y in zip(base.work,step.work)):
            raise ArithmeticError('不同调度的总工作量不一致')
        groups = '|'.join('+'.join(UNITS[i] for i in group) for group in sim.groups)
        rows.append([sim.mode, MODES[sim.mode], step.seconds, base.seconds/step.seconds,
                     *(case[p].seconds for p in phases), *step.util(sim.hw), groups])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['调度','名称','整步_s','相对串行加速比',*(p+'_s' for p in phases),
                         *(unit+'_%' for unit in UNITS),'模块排布'])
        writer.writerows(rows)
    for _,name,seconds,ratio,*_ in rows:
        print(f'{name}  {seconds:.6f} s，串行耗时 / 本模式耗时 = {ratio:.3f} 倍')
    print('调度对比',path.resolve())


def schedule_groups(mode, groups=MODULE_GROUPS):
    if mode not in MODES:
        raise ValueError('未知调度方式 '+str(mode))
    text = {'parallel':'+'.join(UNITS),'serial':SERIAL_ORDER,'grouped':groups}[mode]
    parts = [[name.strip() for name in g.split('+')] for g in text.split('|')]
    if sorted(name for group in parts for name in group) != sorted(UNITS):
        raise ValueError('调度分组必须恰好包含一次 '+', '.join(UNITS))
    if mode=='serial' and len(parts)!=len(UNITS):
        raise ValueError('SERIAL_ORDER 仅允许串行，模块间用 | 分隔')
    return tuple(tuple(UNITS.index(name) for name in group) for group in parts)


@dataclass(frozen=True)
class Hardware(HardwareConfig):
    """硬件参数由input/hardware_config.py 提供。"""

    def __post_init__(self):
        for key, value in vars(self).items():
            if not math.isfinite(value) or value < 0 or (value == 0 and key not in ('saved_bytes','launch_us')):
                raise ValueError(f'{key} 取值无效')
        if not all(isinstance(n,int) for n in (self.tpe_count,self.arrays_per_tpe,self.array_rows,self.array_cols,
                                               self.lpu_count,self.lpu_rows,self.lpu_cols)):
            raise ValueError('TPE 和 LPU 数量及阵列尺寸必须是正整数')
        if self.util_limit > 1 or not isinstance(self.devices,int):
            raise ValueError('util-limit 须在 (0,1] 内且 devices 须为整数')
        if 2*self.tile_bytes > self.vmem_capacity:
            raise MemoryError(f'VMEM 双缓冲需要 {2*self.tile_bytes/1e6:g} MB，超过容量，请减小 --tile-bytes')

    def tpe_peak(self, dtype):
        if dtype not in ('fp8', 'bf16'):
            raise ValueError(f'未知 TPE 精度 {dtype!r}')
        return self.devices * (self.tpe_fp8_flops if dtype == 'fp8' else self.tpe_bf16_flops)

    @property
    def lpu_elements_per_second(self):
        return self.lpu_count*self.lpu_rows*self.lpu_cols*self.lpu_tiles_per_second

    @property
    def other_peaks(self):
        return tuple(self.devices*x for x in (self.vpu_ops,self.lpu_elements_per_second,self.hbm_bandwidth,
                                               self.vmem_bandwidth,self.pcie_bandwidth,
                                               self.ici_bandwidth,self.noc_bandwidth))

    def _time(self, amount, peak):
        if not math.isfinite(amount) or amount < 0:
            raise ValueError('硬件工作量必须有限且非负')
        return amount / (peak*self.util_limit)

    # 直接调用 Hardware(devices=1).TPE(1e12) 返回服务该工作量需要的秒数。
    def TPE(self, flop, dtype='fp8'):
        return self._time(flop, self.tpe_peak(dtype))

    def VPU(self, ops):
        return self._time(ops, self.other_peaks[0])

    def LPU(self, elements):
        # 估算各设备把重排元素连续装块，不满一轮时按一轮计时。
        if not math.isfinite(elements) or elements < 0:
            raise ValueError('LPU 元素数必须有限且非负')
        batch = self.devices*self.lpu_count*self.lpu_rows*self.lpu_cols
        return self._time(math.ceil(elements/batch)*batch, self.other_peaks[1])

    def HBM(self, byte_count):
        return self._time(byte_count, self.other_peaks[2])

    def VMEM(self, byte_count):
        return self._time(byte_count, self.other_peaks[3])

    def PCIE(self, byte_count):
        return self._time(byte_count, self.other_peaks[4])

    def ICI(self, byte_count):
        # byte_count 为所有发送端合计。全双工、收发均衡，400 GB/s 为单向峰值。
        return self._time(byte_count, self.other_peaks[5])

    def NOC(self, byte_count):
        return self._time(byte_count, self.other_peaks[6])

    # 兼容之前的硬件调用。TPE 的峰值按每设备合计配置。
    MXU = TPE
    LINK = ICI

    def tile_factor(self, outputs):
        """线性 GEMM 按输出分块，末尾不足一轮也占一轮。只影响耗时，不增加有用 FLOP。
        反向的 dX 和 dW 有效计算量相同。融合注意力沿用有效因果 FLOP 估计。
        """
        if not outputs:
            return 1.0
        arrays = self.tpe_count*self.arrays_per_tpe
        area = self.array_rows*self.array_cols
        factors = []
        for m,n in outputs:
            tiles = math.ceil(m/self.array_rows)*math.ceil(n/self.array_cols)
            waves = math.ceil(tiles/arrays)
            factors.append(waves*arrays*area/(m*n))
        return sum(factors)/len(factors)

    def schedule(self, phase, name, work, dtype='', outputs=()):
        tpe_time = self.TPE(work[0]*self.tile_factor(outputs), dtype) if work[0] else 0.0
        others = (self.VPU, self.LPU, self.HBM, self.VMEM, self.PCIE, self.ICI, self.NOC)
        times = (tpe_time, *(fn(x) for fn,x in zip(others,work[1:])))
        duration = max(times) + self.launch_us*1e-6
        if len(work)!=len(UNITS) or not math.isfinite(duration) or duration<=0:
            raise ValueError('无效事件 '+name)
        event = Event(phase,name,duration,work,UNITS[times.index(max(times))],
                      work[0] if dtype=='fp8' else 0, work[0] if dtype=='bf16' else 0, times)
        if max(event.util(self)) > self.util_limit*100 + 1e-9:
            raise ArithmeticError('事件超出设定峰值 '+name)
        return event


@dataclass(frozen=True)
class Event:
    phase: str
    name: str
    seconds: float
    work: tuple
    bottleneck: str

    fp8: float = 0
    bf16: float = 0
    service: tuple = ()  # 每个模块扣除启动后的独占服务时间（含分块取整和利用率上限）

    def slices(self, hw, groups):
        """一次启动，组间串行，组内按各模块完成时间切段。每一段内占用恒定。"""
        if hw.launch_us:
            yield Event(self.phase,self.name,hw.launch_us*1e-6,(0.,)*len(UNITS),'启动')
        for group in groups:
            active = [i for i in group if self.service[i]>0]
            if not active:
                continue
            last = max(active,key=self.service.__getitem__)
            start = 0.
            for end in sorted({self.service[i] for i in active}):
                dt = end-start
                work = [0.]*len(UNITS)
                for i in active:
                    if self.service[i]>=end:
                        work[i] = self.work[i]*(dt/self.service[i])
                part = Event(self.phase,self.name,dt,tuple(work),UNITS[last],
                             work[0] if self.fp8 else 0.,work[0] if self.bf16 else 0.)
                if max(part.util(hw))>hw.util_limit*100+1e-8:
                    raise ArithmeticError('分段超过硬件上限 '+self.name)
                yield part
                start = end

    @property
    def dtype(self):
        if self.fp8 and self.bf16:
            return 'MIXED'
        return 'FP8' if self.fp8 else 'BF16' if self.bf16 else ''

    def util(self, hw):
        # 两种精度共用同一组 TPE。先分别折算满载秒数再相加，等价于按时间加权。
        busy = self.fp8/hw.tpe_peak('fp8') + self.bf16/hw.tpe_peak('bf16')
        values = (100*busy/self.seconds, *(100*x/(peak*self.seconds)
                  for x,peak in zip(self.work[1:],hw.other_peaks)))
        # 消除浮点运算把满载算成 100.00000000000001% 的舍入误差。
        return tuple(100. if 100 < x <= 100+1e-10 else x for x in values)


def saved_activations(run,m):
    """每设备一微批保存的激活估值。按 BF16 主张量和 FP32 LSE，梯度工作区另预留。
    训练框架若使用不同的激活压缩/释放策略，可以用 --saved-bytes 覆盖此估计。
    """
    n = m.layers + int(run.mtp)
    d, h, s = m.hidden,m.heads,run.seq_len
    common = 2*d + m.q_rank + m.kv_rank + m.rope + h*m.value
    if not run.checkpoint:
        common += 2*d + m.q_rank + m.kv_rank + h*(2*m.nope + m.rope + m.value)
    scores = 4*h if run.attention=='flash' else h*(s+1)
    dense = m.dense_layers*3*m.dense_ffn
    moe = (n-m.dense_layers)*((2 if run.checkpoint else 3)*(m.top_k+m.shared)*m.expert_ffn
                             + m.top_k*d + m.experts)
    return s*run.micro_batch*(n*(2*common+scores)+2*(dense+moe+(1+int(run.mtp))*m.vocab))


class Simulator:
    def __init__(self, run=Run(), hw=Hardware(), model=Model(), *, mode='parallel', groups=MODULE_GROUPS):
        self.mode = mode
        self.groups = schedule_groups(mode,groups)
        self.run, self.hw, self.m = run,hw,model
        rows = estimate(run,model)
        self.rows = {(x.phase,x.name):x for x in rows}
        self.batch = hw.devices*run.micro_batch
        self.rounds, rem = divmod(run.global_batch,self.batch)
        if rem:
            raise ValueError('全局批须为 devices × micro-batch 的整数倍，或用 --cost-only 只算理论量')
        if hw.devices % run.ep_size:
            raise ValueError('devices 须为 ep-size 的整数倍')
        self.tokens = self.batch*run.seq_len
        main,_,mtp = parameters(model)
        self.params = main + mtp*run.mtp
        # 每参数 2B 计算权重、4B 主权重、4B 梯度、2+2B 动量。累积额外预留 4B。
        self.state = (14 + 4*(self.rounds>1))*self.params/hw.devices
        self.saved = hw.saved_bytes or saved_activations(run,model)
        self.hbm_used = self.state + self.saved + 2*hw.tile_bytes
        if self.hbm_used > hw.hbm_capacity:
            raise MemoryError(f'HBM 每设备估计需要 {self.hbm_used/1e9:.3f} GB，容量 {hw.hbm_capacity/1e9:g} GB。'
                              '请调整容量、批大小或保存激活的估计')
        self.template, self.accum, self.optimizer = [],[],[]

    def emit(self, phase, op, divisor=1, label=None, fraction=1, branch=None):
        """按层还原 estimate() 的聚合工作量。算子接口经 HBM 往返，VMEM 再计一次计算侧访问。"""
        row = self.rows.get((phase,self.prefix+op))
        if row is None:
            if phase==R:
                return
            raise KeyError((phase,self.prefix+op))
        scale = self.tokens*fraction/divisor
        payload = (getattr(row,branch) if branch else row.moe)*scale
        ici = payload*(1-1/self.run.ep_size)  # 均匀路由，剔除本地分支，单计发送
        hbm = row.io*scale + 2*ici  # ICI 发送端读、接收端写，各一次
        # 一次 HBM 访问对应一次 NoC 传输，是否重叠由调度分组决定。
        noc = hbm
        vmem = (2*row.io+row.layout_bytes)*scale
        work = (row.matrix*scale,row.vector*scale,row.layout*scale,hbm,vmem,0,ici,noc)
        if any(work):
            self.template.append(self.hw.schedule(phase,self.layer+'/'+(label or op),work,row.tpe_dtype,row.outputs))

    def recompute(self, op, count=1, **kw):
        # 只有 estimate 生成过的 R 项会发生。FlashAttention 内部重算不受 checkpoint 开关影响。
        self.emit(R,op,count,**kw)

    def _head(self, phase):
        ops = ['最终 RMSNorm','词表投影','交叉熵']
        for op in (ops if phase==F else reversed(ops)):
            if phase==B and op=='词表投影':
                self.recompute('最终 RMSNorm')
            self.emit(phase,op)

    def _attention(self, phase, n):
        def att(p,name):
            self.emit(p,'MLA '+name,n)
        def replay(name):
            self.recompute('MLA '+name,n)
        down = ['Q 降维','KV 降维及共享 K_R']
        up = ['Q 升维','KV 升维']
        norm = 'Q/KV 压缩归一化'
        if phase==F:
            for op in down+[norm]+up+['RoPE']:
                att(F,op)
            att(F,'transpose QKV')
        else:
            att(B,'输出投影')
            att(B,'transpose O')
            replay(norm)
            for op in up:
                replay(op)
            replay('transpose QKV')
            replay('QK^T')
            replay('从 LSE 恢复概率')
        # 按 QK / PV 维度拆开两次乘法，融合接口字节也按比例归属。反向顺序相反。
        qdim = self.m.nope+self.m.rope
        ratio = qdim/(qdim+self.m.value)
        for i in ([0,1] if phase==F else [1,0]):
            self.emit(phase,'MLA QK^T 与 PV',n,label=['MLA QKᵀ','MLA PV'][i],fraction=[ratio,1-ratio][i])
            if i==(0 if phase==F else 1):
                att(phase,'缩放与 Softmax')
        if phase==F:
            att(F,'transpose O')
            att(F,'输出投影')
        else:
            att(B,'transpose QKV')
            for op in ['RoPE']+up+[norm]+down:
                att(B,op)

    def _ffn(self, phase, name, count):
        if phase==B:
            self.recompute(name+' SwiGLU',count)
        seq = [' gate/up',' SwiGLU',' down']
        for op in (seq if phase==F else reversed(seq)):
            self.emit(phase,name+op,count)

    def _experts(self, phase, n):
        def transfer(branch):
            self.emit(phase,'MoE 通信',n,branch=branch,label='MoE '+branch)
        if phase==F:
            self.emit(F,'路由投影',n)
            self.emit(F,'路由权重',n)
        else:
            self.emit(B,'专家加权与合并',n,fraction=.75,label='路由权重梯度与输出梯度分发')
        self._ffn(phase,'共享专家',n)
        self.emit(phase,'permute dispatch',n)
        transfer('dispatch')
        self._ffn(phase,'路由专家',n)
        transfer('combine')
        self.emit(phase,'permute combine',n)
        if phase==F:
            self.emit(F,'专家加权与合并',n)
        else:
            self.emit(B,'路由权重',n)
            self.emit(B,'路由投影',n)
            self.emit(B,'专家加权与合并',n,fraction=.25,label='合并输入梯度')

    def _block(self, phase, index, mtp=False):
        n = 1 if mtp else self.m.layers
        dense = not mtp and index<=self.m.dense_layers
        self.layer = 'MTP' if mtp else f'L{index:02d}'
        for sub in (['注意力','FFN'] if phase==F else ['FFN','注意力']):
            norm = dict(label=sub+' 前 RMSNorm')
            if phase==F:
                self.emit(F,'子层 RMSNorm',2*n,**norm)
            else:
                self.recompute('子层 RMSNorm',2*n,**norm)
            if sub=='注意力':
                self._attention(phase,n)
            elif dense:
                self._ffn(phase,'稠密 FFN',self.m.dense_layers)
            else:
                self._experts(phase,1 if mtp else n-self.m.dense_layers)
            if phase==B:
                self.emit(B,'子层 RMSNorm',2*n,**norm)
            self.emit(phase,'残差',2*n,label=sub+' 残差')

    def forward(self):
        self.prefix,self.layer = '主干/','输入'
        self.emit(F,'词嵌入')
        for i in range(1,self.m.layers+1):
            self._block(F,i)
        self.layer = '主输出'
        self._head(F)
        if self.run.mtp:
            self.prefix,self.layer = 'MTP/','MTP'
            self.emit(F,'词嵌入')
            self.emit(F,'输入 RMSNorm')
            self.emit(F,'拼接投影')
            self._block(F,1,True)
            self._head(F)

    def backward(self):
        if self.run.mtp:
            self.prefix,self.layer = 'MTP/','MTP'
            self._head(B)
            self._block(B,1,True)
            self.recompute('输入 RMSNorm')
            self.emit(B,'拼接投影')
            self.emit(B,'输入 RMSNorm')
            self.emit(B,'词嵌入')
        self.prefix,self.layer = '主干/','主输出'
        self._head(B)
        for i in range(self.m.layers,0,-1):
            self._block(B,i)
        self.layer = '输入'
        self.emit(B,'词嵌入')

    def accumulate(self):
        # 第一微批已直接写入梯度，之后读取两个 FP32 梯度并写回一份。
        p = self.params
        self.accum.append(self.hw.schedule(G,'全模型/梯度相加',(0,p,0,12*p,24*p,0,0,12*p)))

    def update(self):
        # 流式 AdamW。对每参数读取 4B 梯度，读写两个 BF16 矩与 FP32 主权重。
        # 融合内核的 20B 接口量按状态分配，内部传递不再次出入 HBM。
        for name,v,io in [('一阶矩',3,8),('二阶矩',4,4),('偏差校正与权重更新',8,8)]:
            p = self.params
            self.optimizer.append(self.hw.schedule(U,'AdamW/'+name,(0,v*p,0,io*p,2*io*p,0,0,io*p)))

    def simulate_step(self):
        self.template.clear()
        self.accum.clear()
        self.optimizer.clear()
        self.forward()
        self.backward()
        if self.rounds>1:
            self.accumulate()
        self.update()
        # 保留原始算子用于不考虑数据依赖的资源下界估算。只展开一次微批模板。
        blocks = [(self.template,self.rounds),(self.accum,self.rounds-1),(self.optimizer,1)]
        self.service = tuple(math.fsum(e.service[i]*n for block,n in blocks for e in block)
                             for i in range(len(UNITS)))
        self.launch_seconds = sum(len(block)*n for block,n in blocks)*self.hw.launch_us*1e-6
        self.relaxed_seconds = self.launch_seconds+max(self.service)
        for block,_ in blocks:
            block[:] = [part for event in block for part in event.slices(self.hw,self.groups)]
        step = self.stages()['全步']
        if self.mode=='serial' and not math.isclose(step.seconds,self.launch_seconds+sum(self.service)):
            raise ArithmeticError('串行时长与模块服务时间总和不符')
        if not self.relaxed_seconds-1e-9 <= step.seconds <= self.launch_seconds+sum(self.service)+1e-9:
            raise ArithmeticError('调度时间超出理论范围')
        # 每个微批的工作量必须与静态公式一致。可发现丢失的重算或被重复调度的子层。
        for phase in (F,R,B):
            target = total([r for r in self.rows.values() if r.phase==phase])
            got = self.aggregate([e for e in self.template if e.phase==phase])
            ici = target.moe*(1-1/self.run.ep_size)
            hbm = target.io + 2*ici
            ref = (target.matrix,target.vector,target.layout,hbm,2*target.io+target.layout_bytes,0,ici,hbm)
            observed = got.work
            if not all(math.isclose(a,b*self.tokens,rel_tol=1e-10) for a,b in zip(observed,ref)):
                raise ArithmeticError(phase+'时间线与算子合计不一致')
        return self

    def events(self):
        for micro in range(1,self.rounds+1):
            for event in self.template:
                yield micro,event
            if micro>1:
                for event in self.accum:
                    yield micro,event
        for event in self.optimizer:
            yield 0,event

    @staticmethod
    def aggregate(events):
        work = tuple(math.fsum(e.work[i] for e in events) for i in range(len(UNITS)))
        return Event('','',math.fsum(e.seconds for e in events),work,'',
                     math.fsum(e.fp8 for e in events),math.fsum(e.bf16 for e in events))

    def stages(self):
        result = {}
        for phase,events,repeats in [(p,[e for e in self.template if e.phase==p],self.rounds) for p in (F,R,B)]+[
                (G,self.accum,self.rounds-1),(U,self.optimizer,1)]:
            if events:
                e = self.aggregate(events)
                result[phase] = Event(phase,'',e.seconds*repeats,tuple(x*repeats for x in e.work),'',
                                      e.fp8*repeats,e.bf16*repeats)
        result['全步'] = self.aggregate(list(result.values()))
        return result

    def summary(self,path=None,display=True):
        stages = self.stages()
        if display:
            print(f'\n{MODES[self.mode]} | 一次更新 | 假设 {self.hw.devices} 台设备理想均分，每步 {self.rounds} 轮微批')
            print(f'每设备 HBM 估计 {self.hbm_used/1e9:.2f}/{self.hw.hbm_capacity/1e9:g} GB，'
                  f'VMEM 双缓冲 {2*self.hw.tile_bytes/1e6:g}/{self.hw.vmem_capacity/1e6:g} MB')
            print(f'单设备 {self.hw.tpe_count} 个 TPE，每个 {self.hw.arrays_per_tpe} 个 {self.hw.array_rows}×{self.hw.array_cols} 阵列，PCIe {self.hw.pcie_bandwidth/1e9:g} GB/s')
            print(f'ICI 单向 {self.hw.ici_bandwidth/1e9:g} GB/s，NoC {self.hw.noc_bandwidth/1e12:g} TB/s（默认带宽暂定，按 HBM 读写量估计）')
            print(f'LPU {self.hw.lpu_count} 个 {self.hw.lpu_rows}×{self.hw.lpu_cols} 转置单元，每设备 {self.hw.lpu_elements_per_second/1e9:g} G元素/s')
            print(f'每设备 TPE 峰值 FP8 {self.hw.tpe_fp8_flops/1e12:g}、BF16 {self.hw.tpe_bf16_flops/1e12:g} TFLOP/s')
            step = stages['全步']
            print(f'全步矩阵计算量 FP8 {step.fp8:.6e} FLOP，BF16 {step.bf16:.6e} FLOP')
            print('阶段            秒       '+' '.join(f'{x:>8}' for x in UNITS)+'   (% 理论峰值)')
            for phase,event in stages.items():
                print(phase.ljust(9-len(phase))+f'{event.seconds:10.5f}  '+''.join(f'{x:9.3f}' for x in event.util(self.hw)))
            print(f'{MODES[self.mode]}，算子间串行。去掉全部依赖且保留启动开销的理论下界 {self.relaxed_seconds:.6f} s。')
        if path:
            with path.open('w',encoding='utf-8-sig',newline='') as f:
                out = csv.writer(f)
                out.writerow(['阶段','耗时_s',*COLUMNS,*(x+'_%' for x in UNITS),'FP8_FLOP','BF16_FLOP'])
                for phase,e in stages.items():
                    out.writerow([phase,e.seconds,*e.work,*e.util(self.hw),e.fp8,e.bf16])

    def export(self,path):
        with path.open('w',encoding='utf-8-sig',newline='') as f:
            out = csv.writer(f)
            out.writerow(['微批轮次_0为更新','阶段','算子','开始_s','结束_s','持续_s','限制资源','TPE精度',*COLUMNS,
                          *(x+'_%' for x in UNITS)])
            t = 0.0
            for i,e in self.events():
                out.writerow([i,e.phase,e.name,t,t+e.seconds,e.seconds,e.bottleneck,e.dtype,*e.work,*e.util(self.hw)])
                t += e.seconds

    def html(self,path):
        def pack(events):
            return [[e.phase,e.name,e.seconds*1e3,e.bottleneck,*e.util(self.hw),e.dtype] for e in events]
        data = dict(mode=MODES[self.mode],units=UNITS,rounds=self.rounds,hw=vars(self.hw),run=vars(self.run),
                    template=pack(self.template),accum=pack(self.accum),update=pack(self.optimizer),
                    stages=[[k,e.seconds*1e3,*e.util(self.hw)] for k,e in self.stages().items()])
        path.write_text(PAGE.replace('@@DATA@@',json.dumps(data,ensure_ascii=False)),encoding='utf-8')


# 独立离线报告。重复微批只保存一个模板，显示时按需展开。每像素按事件重叠时长加权。
PAGE = r'''<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DeepSeek-V3 · 训练时间线</title>
<style>
*{box-sizing:border-box}body{margin:auto;padding:3vw;max-width:1380px;color:#162f3e;background:#f5f7f8;font:14px/1.65 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
h1{font-size:clamp(22px,3vw,32px);letter-spacing:-.5px;margin:4px 0}h2{font-size:17px;margin:0 0 12px}small,.note{color:#536a78}section{background:white;border:1px solid #dde5ea;border-radius:14px;margin:18px 0;padding:clamp(10px,2vw,24px)}
.row{display:flex;gap:10px;flex-wrap:wrap;align-items:center}button,select{background:#fff;border:1px solid #b7c6ce;border-radius:7px;font:inherit;padding:5px 11px;color:inherit;cursor:pointer}button:hover{background:#eaf6f5}button:disabled{opacity:.45}input{accent-color:#127871;flex:1;min-width:75px}canvas{display:block;width:100%;height:340px;touch-action:pan-y;cursor:crosshair}#info{padding:10px;background:#f3f7f8;border-radius:8px;min-height:73px}table{width:100%;border-collapse:collapse;white-space:nowrap}td,th{text-align:right;padding:8px;border-bottom:1px solid #e1e9ed}td:first-child,th:first-child{text-align:left}th{font-weight:500;color:#536a78}tr:last-child{font-weight:650}.scroll{overflow-x:auto}summary{cursor:pointer}#legend span{margin-right:16px;white-space:nowrap}i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px}#legend{margin-top:10px}.tag{color:#166c65;font-weight:600;letter-spacing:1px}#stats{margin-left:auto}#config{white-space:pre-wrap}
</style>
<main><div class="tag">DEEPSEEK-V3 · 理论模拟</div><h1>一次参数更新的硬件利用率</h1><div id="subtitle"></div>
<section><div class="row"><button id="all">全步</button><select id="jump" aria-label="微批定位"></select><button id="back">上一事件</button><button id="next">下一事件</button><button id="detail">放大所选事件</button><span id="stats"></span></div>
<div id="legend"></div><canvas id="chart" aria-label="每行显示一个模块随时间变化的峰值利用率，纵向范围为零到百分之一百。"></canvas>
<div class="row"><label for="zoom">放大</label><input id="zoom" type="range" min="0" max="24" value="0" step=".05"><label for="pan">平移</label><input id="pan" type="range" min="0" max="10000000" value="0"></div>
<p class="note">点选时间线查看算子。曲线按显示区间加权，右侧数值为当前窗口均值。每行从 0 到 100%。</p><div id="info" aria-live="polite"></div></section>
<section><h2>各阶段平均负载</h2><div class="scroll"><table id="stages"></table></div></section>
<section><details open><summary>硬件设置与估算范围</summary><p id="config"></p><div class="note">TPE 按两种精度分别折算满载时间。线性层按阵列分块计时，注意力采用有效因果计算量。LPU 负责转置和排列，VPU 负责向量算术与特殊函数。ICI 按均衡路由的跨芯片发送量计，PCIe 未计主机传输。NoC 流量按 HBM 读写量估计，默认带宽为假设。硬件峰值按单设备输入，工作量在设备间理想均分。模块按所选模式调度，算子间串行。HBM 按算子接口及通信读写估计，VMEM 按双缓冲搬入与计算端两次访问估计。图中为事件内平均负载，未模拟逐周期调度、DP 同步、流水气泡与网络拓扑。</div></details></section></main>
<script>
const D=@@DATA@@, $=id=>document.getElementById(id), hw=D.hw;
const colors={'前向':'#237eb0','反向':'#237c70','重算':'#d4801a','梯度累积':'#8755ae','更新':'#bd4863'};
const rows=[],starts=[],jumps=[];let T=0;
function add(arr,mb){for(const r of arr){starts.push(T);rows.push({r,mb});T+=r[2]}}
for(let i=1;i<=D.rounds;i++){let a=T;add(D.template,i);if(i>1)add(D.accum,i);jumps.push([a,T,`微批 ${i}`])}
jumps.push([T,T+D.update.reduce((s,r)=>s+r[2],0),'参数更新']);add(D.update,0);starts.push(T);
const fmt=t=>t>=1000?(t/1000).toFixed(4)+' s':t>=1?t.toFixed(4)+' ms':(t*1000).toFixed(3)+' μs';
$('subtitle').textContent=`${D.mode} · ${hw.devices} 台设备 · 序列长度 ${D.run.seq_len} · ${D.rounds} 轮微批 · ${rows.length.toLocaleString()} 个事件 · 每步 ${fmt(T)} · 利用率上限 ${hw.util_limit*100}%`;
$('config').textContent=`单设备 ${hw.tpe_count} 个 TPE，每个 ${hw.arrays_per_tpe} 个 ${hw.array_rows}×${hw.array_cols} 阵列。合计 FP8 ${hw.tpe_fp8_flops/1e12} TFLOP/s，BF16 ${hw.tpe_bf16_flops/1e12} TFLOP/s，VPU ${hw.vpu_ops/1e12} TOP/s，LPU ${hw.lpu_count} 个 ${hw.lpu_rows}×${hw.lpu_cols} 转置单元，每单元 ${hw.lpu_tiles_per_second/1e6} 百万块/s，PCIe ${hw.pcie_bandwidth/1e9} GB/s，ICI 单向 ${hw.ici_bandwidth/1e9} GB/s，NoC ${hw.noc_bandwidth/1e12} TB/s。\nHBM ${hw.hbm_capacity/1e9} GB，${hw.hbm_bandwidth/1e12} TB/s。VMEM ${hw.vmem_capacity/1e6} MB，${hw.vmem_bandwidth/1e12} TB/s。每块 ${hw.tile_bytes/1e6} MB，事件启动 ${hw.launch_us} μs。\n精度 ${D.run.precision}，注意力 ${D.run.attention}，MTP ${D.run.mtp?'开启':'关闭'}，选择性重算 ${D.run.checkpoint?'开启':'关闭'}。`;
$('legend').innerHTML=D.stages.slice(0,-1).map(([p])=>`<span><i style="background:${colors[p]}"></i>${p}</span>`).join('');
$('jump').innerHTML='<option value="">定位微批</option>'+jumps.map((j,i)=>`<option value="${i}">${j[2]}</option>`).join('');
$('stages').innerHTML='<thead><tr><th>阶段</th><th>耗时</th>'+D.units.map(u=>`<th>${u}</th>`).join('')+'</tr></thead><tbody>'+D.stages.map(([p,t,...u])=>`<tr><td>${p}</td><td>${fmt(t)}</td>${u.map(v=>`<td>${v.toFixed(3)}%</td>`).join('')}</tr>`).join('')+'</tbody>';
let left=0,span=T,sel=0;const canvas=$('chart'),ctx=canvas.getContext('2d');
function find(t){let l=0,r=rows.length;while(l+1<r){let m=(l+r)>>1;if(starts[m]<=t)l=m;else r=m}return l}
function draw(){const W=canvas.clientWidth,H=76+44*D.units.length,dpr=window.devicePixelRatio||1;canvas.style.height=H+'px';canvas.width=W*dpr;canvas.height=H*dpr;ctx.scale(dpr,dpr);const x=48,w=Math.max(1,Math.floor(W-110)),delta=span/w;
let j=find(left),sum=Array(D.units.length).fill(0);ctx.font='12px system-ui';
for(let k=0;k<D.units.length;k++){let y=40+k*44;ctx.fillStyle='#edf2f5';ctx.fillRect(x,y,w,36);ctx.fillStyle='#162f3e';ctx.fillText(D.units[k],0,y+22)}
for(let col=0;col<w;col++){
 let a=left+col*delta,b=a+delta,values=Array(D.units.length).fill(0),big=-1,c='';
 while(j<rows.length && starts[j]<b){const r=rows[j].r,dt=Math.max(0,Math.min(b,starts[j+1])-Math.max(a,starts[j]));if(dt>big){big=dt;c=colors[r[0]]}
 for(let k=0;k<D.units.length;k++)values[k]+=r[k+4]*dt;
 if(starts[j+1]>=b)break;j++}
 ctx.fillStyle=c;ctx.fillRect(x+col,14,1,14);
 for(let k=0;k<D.units.length;k++){sum[k]+=values[k];let h=values[k]/delta*.36;ctx.fillRect(x+col,76+k*44-h,1,h)}
}
ctx.fillStyle='#162f3e';for(let k=0;k<D.units.length;k++)ctx.fillText((sum[k]/span).toFixed(2)+'%',x+w+5,62+k*44);
ctx.font='11px system-ui';let ticks=Math.max(1,Math.floor(w/105));for(let i=0;i<=ticks;i++){ctx.textAlign=i===0?'left':i===ticks?'right':'center';ctx.fillText(((left+span*i/ticks)).toFixed(span<1?5:2),x+w*i/ticks,H-16)}ctx.textAlign='left';ctx.fillText('ms',x+w+6,H-16);
let center=starts[sel]+rows[sel].r[2]/2;if(center>=left && center<=left+span)ctx.fillRect(x+w*(center-left)/span,10,1,H-49);
let {r,mb}=rows[sel];$('info').innerHTML=`<b>${mb?'微批 '+mb+' · ':''}${r[0]} · ${r[1]}${r[4+D.units.length]?' · '+r[4+D.units.length]:''}</b>　${starts[sel].toFixed(6)} ms 起　耗时 ${fmt(r[2])}　限制资源 ${r[3]}<br>`+D.units.map((s,k)=>`${s} ${r[4+k].toFixed(3)}%`).join('　');
$('stats').textContent='窗口 '+fmt(span);$('zoom').value=Math.log2(T/span);$('pan').value=span>=T?0:1e7*left/(T-span);$('back').disabled=sel===0;$('next').disabled=sel===rows.length-1;
}
function focusRange(a,s){span=Math.max(T/2**24,Math.min(T,s));left=Math.max(0,Math.min(a,T-span));draw()}
function centerOn(i){sel=i;const c=starts[i]+rows[i].r[2]/2;if(c<left||c>left+span)focusRange(c-span/2,span);else draw()}
$('jump').onchange=e=>{if(e.target.value==='')return;let [a,b]=jumps[+e.target.value];sel=find(a);focusRange(a,b-a);e.target.value=''};
$('all').onclick=()=>focusRange(0,T);$('back').onclick=()=>centerOn(sel-1);$('next').onclick=()=>centerOn(sel+1);
$('detail').onclick=()=>{let a=starts[sel],d=rows[sel].r[2];focusRange(a-2*d,5*d)};
$('zoom').oninput=e=>{let s=T/2**(+e.target.value),c=starts[sel]+rows[sel].r[2]/2;focusRange((c>=left&&c<=left+span?c:left+span/2)-s/2,s)};
$('pan').oninput=e=>{left=(T-span)*e.target.value/1e7;sel=find(left+span/2);draw()};
canvas.onclick=e=>centerOn(find(left+span*Math.max(0,Math.min(1,(e.offsetX-48)/Math.max(1,canvas.clientWidth-110)))));
window.addEventListener('resize',draw);draw();
</script></html>'''


if __name__ == '__main__':
    main()
