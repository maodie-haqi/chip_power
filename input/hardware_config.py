"""DeepSeek-V3 训练模拟器的硬件默认值。修改后保存，再运行 deepseek_v3_cost.py。
命令行同名参数仅覆盖当前运行。除设备数外，均按单台设备填写。
采用十进制单位，1 TB = 1e12 B，1 GB = 1e9 B，1 MB = 1e6 B。
"""
from dataclasses import dataclass

# power_timeline.py 默认同时运行串行和算子内极限并行。改为 True 还会输出自定义分组。
INCLUDE_GROUPED = False
# 自定义调度按 | 从左到右依次执行，同一组的模块用 + 连接，同时启动。
# 每个模块须恰好出现一次。每个算子只使用有工作量的模块，空组不耗时。
MODULE_GROUPS = 'HBM+NoC+VMEM+ICI+PCIe|TPE+VPU+LPU'
# 串行是资源耗时相加的保守边界。按模块计总读写，未拆分算子内部读写方向。
SERIAL_ORDER = 'HBM|NoC|VMEM|PCIe|ICI|LPU|TPE|VPU'


@dataclass(frozen=True)
class HardwareConfig:
    # 设备数须为专家并行度的整数倍，全局批量须能被设备数与本地微批大小的乘积整除。
    devices: int = 16

    # 每设备 TPE 结构。暂按每个 TPE 内有 4 个阵列配置。
    tpe_count: int = 2
    arrays_per_tpe: int = 4
    array_rows: int = 128
    array_cols: int = 128

    # 每设备所有 TPE 的合计峰值，不再乘 TPE 或阵列数量。
    tpe_fp8_flops: float = 756e12
    tpe_bf16_flops: float = 450e12  # 暂用示例值，待替换为硬件实参
    vpu_ops: float = 60e12         # 向量算术，OP/ss

    # 两个并行 LPU，支持 transpose 和 permute。吞吐率按每个单元每秒处理的块数设置。
    lpu_count: int = 2
    lpu_rows: int = 128
    lpu_cols: int = 128
    lpu_tiles_per_second: float = 10e6  # 单元每秒块数，示例值，替换为实测值

    # 存储与通信带宽，单位 B/s
    hbm_bandwidth: float = 0.7e12
    vmem_bandwidth: float = 20e12
    pcie_bandwidth: float = 100e9  # 主机链路，当前训练步未计主机传输
    ici_bandwidth: float = 400e9   # 片间通信单向 B/s，均衡收发时按发送侧计一次
    noc_bandwidth: float = 1e12    # 暂定片上网络总带宽 B/s，需替换为实际值
    # NoC 流量按每个 HBM 读写字节穿过一次片上网络估计，含 ICI 收发的 HBM 访问。
    # 不含 VMEM 本地访问、额外跳数和协议开销。

    # 存储容量和缓冲区大小，单位 B
    hbm_capacity: float = 6e12
    vmem_capacity: float = 128e6
    tile_bytes: float = 8e6        # 单块大小，双缓冲需要两块 VMEM 空间

    # 调度限制
    util_limit: float = 0.90       # 算力及带宽的峰值使用上限，取值 (0, 1]
    launch_us: float = 1.0         # 每个事件的启动开销，单位 μs
    saved_bytes: float = 0         # 保存的激活总量，0 表示由模型自动估算
