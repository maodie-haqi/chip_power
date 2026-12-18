"""训练与模型输入。保存后运行 deepseek_v3_cost.py，命令行可临时覆盖 Run 中的参数。
设备数量和各精度峰值在同目录 hardware_config.py 中设置。
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Run:
    # 输入规模。每次更新的微批轮数 = global_batch / (devices * micro_batch)，须为整数。
    seq_len: int = 4096                 # 每条序列的 token 数
    micro_batch: int = 1                # 每台设备每轮的序列数
    global_batch: int = 15360           # 全集群每次更新的序列数
    tokens: int = 14_800_000_000_000    # 预训练总 token 数，用于全程工作量估算
    ep_size: int = 64                   # 专家并行度，须整除设备数与路由专家数

    # mixed 下普通线性层用 FP8，路由、词表投影和注意力 QK/PV 用 BF16。
    # bf16 下所有矩阵乘法用 BF16。两种模式均单独估算向量和特殊函数开销。
    precision: str = 'mixed'            # 'mixed' 或 'bf16'
    attention: str = 'flash'            # 'flash' 反向重算 QK，'stored' 保存注意力概率
    mtp: bool = True                    # 启用多 token 预测训练模块
    checkpoint: bool = True             # 选择性重算，与 Flash 内部重算独立

    @property
    def step_tokens(self):
        return self.seq_len * self.global_batch


@dataclass(frozen=True)
class Model:
    # DeepSeek-V3 主干与词表
    hidden: int = 7168
    layers: int = 61
    dense_layers: int = 3              # 开头使用稠密 FFN 的层数
    vocab: int = 129280

    # MLA 注意力
    heads: int = 128
    q_rank: int = 1536
    kv_rank: int = 512
    nope: int = 128                    # 每头不使用旋转位置编码的维度
    rope: int = 64                     # 每头旋转位置编码维度
    value: int = 128                   # 每头 V 维度

    # 前馈网络与专家路由
    dense_ffn: int = 18432
    expert_ffn: int = 2048
    experts: int = 256                 # 路由专家总数
    top_k: int = 8                     # 每个 token 激活的路由专家数
    shared: int = 1                    # 共享专家数
