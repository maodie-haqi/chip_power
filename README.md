# chip_power

用 Python 估算 DeepSeek-V3 预训练中一次参数更新的计算量、数据搬运量、硬件利用率和功耗。输入模型尺寸与硬件参数后，程序会用同一份工作量分别模拟**全串行**和**算子内极限并行**，并找出每个模块功耗最高的连续 1 秒。

计算只用模型结构和参数，无需下载模型权重、训练数据或使用 GPU。所有时间和功耗均为模型估算值。默认配置中的部分硬件参数是示例值，适合用来比较调度方案。

## 快速开始

需要 Python 3.9 或更高版本。绘制 PNG 需要 Pillow。在 VS Code 终端中运行以下命令。

```bash
git clone https://github.com/maodie-haqi/chip_power.git
cd chip_power
python -m pip install -r requirements.txt
python power_timeline.py --events
```

已经打开项目文件夹时，只需执行最后两行。完成后先看 `output/png/comparison.png`，再打开 `output/csv/comparison.csv` 查看各模块的功耗、能耗、利用率和峰值窗口。完整导出的文件较大，64 台设备的配置每种模式会生成约 458 万个时间段。只想快速查看汇总时，可以跳过逐事件导出和绘图。

```bash
python power_timeline.py --no-plot
```

### 运行示例

仓库默认使用 **64 台设备**，每步有 240 轮微批。用 `python deepseek_v3_cost.py --quick --mode serial` 和 `python deepseek_v3_cost.py --quick --mode parallel` 可以快速核对耗时，分别约为 1459.989 s 和 801.697 s。

下表是 **512 台设备** 的完整功耗示例。要复现该表，在 `input/hardware_config.py` 中设置 `devices: int = 512`，再运行 `python power_timeline.py --events`。其余参数保持不变，序列长度 4096，全局批量 15360，每台设备每轮处理 1 条序列，共 30 轮微批。表中功耗和能耗均按单设备计算，时间指一次完整参数更新。

| 调度方式 | 整步耗时 | 相对串行加速比 | 平均功耗 | 最大 1 秒平均功耗 | 单步能耗 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 全串行 | 173.054 s | 1.00× | 129.197 W | 143.126 W | 22.358 kJ |
| 算子内极限并行 | 94.879 s | 1.82× | 214.250 W | 226.569 W | 20.328 kJ |

并行时更多模块同时工作，平均功耗上升。两次仿真执行的总工作量相同，按线性功耗公式计算的动态能耗也相同。并行缩短了整步时间，因此减少了空闲基线对应的能耗。

## 修改输入

三个配置文件可以独立修改。保存后重新运行 `python power_timeline.py --events` 即可覆盖同名结果。

| 文件 | 主要设置 |
| --- | --- |
| [input/model_config.py](input/model_config.py) | `Run` 设置序列长度、全局批量、微批、专家并行度、混合精度、重算、MTP。`Model` 设置层数、隐藏维度、注意力头和专家数量 |
| [input/hardware_config.py](input/hardware_config.py) | 单设备算力、带宽、容量、阵列、利用率上限、算子启动开销、调度分组及设备总数 |
| [input/power_config.py](input/power_config.py) | `POWER_WATTS` 中每个模块的 `(空闲功耗, 满载功耗)`，单位 W，同类单元按每台设备合计 |

容量和带宽使用十进制单位，`1 TB = 10¹² B`，`1 GB = 10⁹ B`，`1 MB = 10⁶ B`。硬件默认值见下表。

| 模块 | 单设备参数 | 空闲 W | 满载 W |
| --- | --- | ---: | ---: |
| TPE | 2 个 TPE，暂按每个含 4 个 128 × 128 阵列。合计 FP8 756 TFLOP/s，BF16 450 TFLOP/s | 8.4 | 320 |
| VPU | 60 TOP/s，向量、归约和特殊函数 | 7.65 | 82.86 |
| LPU | 2 个 128 × 128 转置单元，每个 1000 万块/s，支持 transpose 和 permute | 1 | 13.818 |
| HBM | 6 TB，0.7 TB/s | 3.61 | 21.748 |
| VMEM | 128 MB，20 TB/s | 2 | 2 |
| PCIe | 100 GB/s，当前训练步未计主机传输 | 0.9 | 6.19 |
| ICI | 片间单向 400 GB/s | 0.35 | 44.744 |
| NoC | 片上网络暂按 1 TB/s | 2.06 | 29.29 |

**需要校准的参数**包括 BF16 峰值、VPU 算力、LPU 每秒块数、VMEM 带宽和 NoC 带宽。VMEM 的空闲与满载输入相同，所以功耗曲线恒为 2 W。PCIe 在本模型中只计空闲功耗。

全局批量必须能被 `devices × micro_batch` 整除。设备数和路由专家数都须能被 `ep_size` 整除。程序会检查 HBM 估算容量和 VMEM 双缓冲大小。

## 训练顺序与调度

[deepseek_v3_cost.py](deepseek_v3_cost.py) 中的 `estimate()` 先计算每个原始输入 token 的算子工作量。`Simulator` 按层还原微批事件，`Hardware` 把工作量换算为各模块需要的服务时间，`Event.slices()` 根据启动和完成时刻把算子切为多个恒定负载区间。

1. 每轮先执行前向，包括词嵌入、逐层注意力和 FFN、输出头及可选 MTP。
2. 反向按层逆序执行，按需在对应算子前重算激活。Flash Attention 内部重算和选择性重算分别控制。
3. 从第二轮微批开始累加梯度。所有微批结束后执行一次 AdamW 更新。

以注意力前向为例，数据依次通过 RMSNorm（VPU）、Q/KV 投影及归一化（TPE/VPU）、RoPE（VPU）、转置（LPU）、QKᵀ（TPE）、Softmax（VPU）、PV（TPE）、输出转置与投影、残差相加。MoE 还会经过路由、重排、ICI 分发、专家计算和结果合并。

### 极限并行如何排布

设 `t[i]` 为某个算子的第 `i` 个模块的服务时间。工作量按全设备合计，峰值按单设备输入，`util_limit` 默认为 0.90。TPE 按 FP8 或 BF16 选取峰值，并对线性层的阵列分块取整。LPU 按转置块轮数取整。一个乘加计 2 FLOP。

```text
t[i] = 计时工作量[i] / (设备数 × 单设备峰值[i] × util_limit)
全串行耗时       = 启动开销 + sum(t[i])
算子内极限并行耗时 = 启动开销 + max(t[i])
分组耗时         = 启动开销 + 各组内部最大服务时间之和
```

每个算子只付一次启动开销，默认 1 μs。全串行按 `SERIAL_ORDER` 依次安排各模块。极限并行让有工作的模块同时开始，模块完成后立即回到空闲功耗，最后一个模块完成后再启动下一算子。例如 HBM 需要 4 μs、VPU 需要 1 μs，其他模块无工作，串行共 6 μs，并行共 5 μs。并行时 VPU 只工作 1 μs。

这里保留了原有算子顺序。算子内假设理想分块重叠，忽略流水启动和排空。串行把同一模块的读写合到一起，描述资源耗时相加的边界。两者都没有逐周期模拟真实读写先后。

另一个参考值是 `所有启动开销之和 + max(各模块整步累计服务时间)`。在 512 台设备示例中约为 **55.807 s**，由 HBM 限制。该值假设所有启动开销不可隐藏，并放开跨算子与微批依赖，不能直接当作可执行的训练时间。

### 自定义分组

在 `input/hardware_config.py` 里修改以下设置。`+` 连接同时工作的模块，`|` 表示前一组全部结束后再开始下一组。每个模块名恰好出现一次，无工作量的模块会跳过。

```python
MODULE_GROUPS = 'HBM+NoC+VMEM+ICI+PCIe|TPE+VPU+LPU'
```

```bash
python power_timeline.py --events --grouped
```

此命令会保留串行和并行两组结果，并额外生成自定义组。设置 `INCLUDE_GROUPED = True` 后，默认也会计算第三组。仅调整串行模块的顺序会改变瞬时功耗的时间分布。改变分组才可能改变整步耗时。

### 如何读利用率和功耗

- 平均利用率按有用工作量除以理论峰值和持续时间计算。TPE 两种精度分别折算满载秒数后相加。阵列补齐会增加耗时，补齐部分不计有用 FLOP。
- `模块服务_s` 是模块实际安排工作的时长。将它除以 `整步_s` 得到时间占比。512 台设备示例中，并行模式下 VPU 工作约 0.606 s，占 0.639%，按峰值折算的平均利用率约 0.575%。缩短其他模块耗时可以提高这一比例，VPU 总工作量保持不变。
- 每段功耗 `P = P_idle + (P_full - P_idle) × 利用率`，这里利用率取 0 到 1。每段能耗等于功耗乘以秒数，整步能耗为各段之和。单设备合计只含表中八个模块。
- **最大 1 秒平均功耗**在完整训练步内连续滑动 1 秒窗口。程序按窗口与每段相交的时间加权，在左右端点经过任一分段边界时检查候选值，允许跨越微批和阶段。总功耗先逐时刻相加，再独立滑窗。若整步不足 1 秒，窗口列留空。`峰值_W` 记录单个时间段的最大功耗。

## 输出文件

`output/csv/` 和 `output/png/` 根目录保留算子内极限并行结果。两个目录下的 `serial/` 存放串行结果，`grouped/` 存放可选分组结果。

| 文件 | 内容 |
| --- | --- |
| `csv/comparison.csv`、`png/comparison.png` | 多种调度对比。CSV 每个模块一行，另有合计行 |
| `csv/power_summary.csv` | 阶段和整步的功耗、能耗、空闲与满载值。在“全步”行读取最大 1 秒均值及窗口起止时间 |
| `csv/timeline.csv`、`csv/power_timeline.csv` | `--events` 导出的分段工作量、利用率和功耗。同一算子可有多行，启动区间各模块利用率为零 |
| `csv/stages.csv`、`csv/index.csv` | 各阶段工作量与耗时、微批及更新的时间区间与图片索引 |
| `png/00_step_util.png`、`png/00_step_power.png` | 完整训练步的利用率和功耗 |
| `png/*_micro_*.png`、`png/*_update_*.png` | 逐微批及 AdamW 更新的局部图，横轴为训练步内的绝对时间 |
| `png/power_detail.png` | 起始 60 ms 功耗放大图 |

PNG 按像素覆盖时间进行加权平均，短尖峰可能被平滑。精确的峰值和时间窗口以 CSV 为准。默认覆盖本次命令生成的同名文件，`--no-plot` 不刷新图片。需要保留旧实验时使用 `--out output/experiment_02`。

## 其他命令

```bash
# 只比较一个模式的各阶段耗时和利用率
python deepseek_v3_cost.py --quick --mode parallel
python deepseek_v3_cost.py --quick --mode serial

# 导出每 token、每步及训练总量的静态算子估算
python deepseek_v3_cost.py --cost-only --csv costs.csv

# 修改功耗配置后复用已有的利用率时间线，结果写入 imported 子目录
python power_timeline.py --input timeline.csv --events

# 运行单元测试
python -m unittest -v
```

## 估算范围

- 设备间按理想均衡分工。ICI 按 MoE 分发和合并的载荷乘以 `1 - 1/ep_size`，仅计发送量，假定均衡全双工。HBM 另计发送读和接收写。NoC 暂按每个 HBM 读写字节经过一次片上网络估算。
- 逻辑张量读写量依赖所用算子和精度。模型未展开缓存命中、网络多跳、协议开销、完整的量化与缩放流程、数据并行同步、跨微批流水或 DualPipe。向量运算按标量等价次数计数，特殊函数的实际延迟可能不同。
- 全程静态估算与一次参数更新的时间线口径不同。静态表按原始输入 token 汇总，时间线还计入梯度累积、AdamW、通信对应的 HBM 读写与调度开销。

## 模型资料

- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)
- [DeepSeek-V3-Base 模型配置](https://huggingface.co/deepseek-ai/DeepSeek-V3-Base/blob/main/config.json)
- [FlashAttention-2](https://arxiv.org/abs/2307.08691)
