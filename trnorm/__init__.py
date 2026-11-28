"""轨迹训练按特征归一化协调器。

提供统一的按（统计组、特征）归一化前向、反向与运行统计更新，支持：

* 按工作进程分片的同一步输入，训练统计以本步全部有效观测为准；
* 输入为 float16，所有累加使用 float64，支撑长轨迹与大偏置后的小方差；
* 掩码元素（即便其中存有 NaN）既不参与统计也不产生梯度；
* 分片按版本替换，旧前向令牌与旧伴随失效，接受前推理端始终读旧运行统计；
* 分块（分屏式）流式处理，受活动工作区与可变外存预算约束，不常驻整步输入；
* 重新分桶、贡献次序变化、重接重交不改变最终输出与梯度。
"""
from .errors import (
    BlockedCommit,
    InvalidInput,
    StaleToken,
    TrNormError,
)
from .inference import InferenceStore
from .step import Adjoint, ForwardClaim, GroupIndex, Shard, TrainingStep
from .workspace import MemoryLedger, Spool

__all__ = [
    "Adjoint",
    "BlockedCommit",
    "ForwardClaim",
    "GroupIndex",
    "InferenceStore",
    "InvalidInput",
    "MemoryLedger",
    "Shard",
    "Spool",
    "StaleToken",
    "TrainingStep",
    "TrNormError",
]
