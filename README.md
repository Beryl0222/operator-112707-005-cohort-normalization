# 轨迹训练按特征统计与步交换

资料是本地合成数据。交换记录见 `samples/request.json`。同名张量存为独立的 NumPy 文件，
允许在有限工作区内按需内存映射读取。坐标、版本和操作用语见 [交换约定](exchange.md)。

使用 Python 3.11。安装固定版本依赖后，可以列出资料以及执行输入一致性检查。

```sh
python3 -m pip install -r requirements.txt
python3 inspect_materials.py
python3 -m unittest discover -s tests -v
```

资料清单会显示张量形状、类型和字节数。检查只读取合成资料，不会修改交换文件。

## 实现：`trnorm`

`trnorm/` 提供从 Python 调用的统一按（统计组、特征）归一化前向、反向与运行统计更新，
把同一步中多个工作进程的分片当作一个整体处理：

| 模块 | 职责 |
| --- | --- |
| `trnorm/kernel.py` | 流式数学内核：并行 Welford 归约、前向、伴随求和、输入梯度；输入 float16，累加全部 float64 |
| `trnorm/step.py` | `TrainingStep` 协调器：分片/版本/令牌/伴随/整步接受，`Shard`、`GroupIndex`、`ForwardClaim`、`Adjoint` |
| `trnorm/inference.py` | `InferenceStore`：只暴露已接受运行统计，按（步骤、版本）幂等发布 |
| `trnorm/workspace.py` | `MemoryLedger`（活动工作区预算）与 `Spool`（受限可变外存） |
| `trnorm/replay.py` | 按 `request.json` 回放小资料事件流，并在受限工作区运行长资料流程 |
| `run_exchange.py` | 入口脚本：回放事件流、跑长资料、核对重分桶/次序不变性 |

### 关键语义（与 `exchange.md` 对应）

* **统一统计口径**：训练前向与反传都以当前版本完整步的全部有效观测求中心和尺度，
  总体方差，`y = gamma × (x − mean) / sqrt(var + epsilon) + beta`；
  反向含输入、gamma、beta 三类梯度，且把所有工作进程对同一统计量的影响合并。
* **精度**：输入半精度，所有归约在 float64 完成（长轨迹偏置约 1000，fp16 直接求和会
  溢出为 inf），输出与梯度至少 float32；与 64 位稠密参考的误差远小于
  绝对 5e-5 + 相对 8e-5。
* **掩码**：掩码为 0 的位置不读取数值、不参与统计、不产生梯度，输出为零并带
  `valid=0` 标识；因此掩码位中的 NaN 不会污染有效行。未屏蔽的 NaN/无穷值报错。
  完全无样本的 (组, 特征) 保留原运行统计，输出零并标记无效；单样本组正常归一化。
  真实零结果（如 x 恰等于均值）与无观测都可能是数值零，靠 `valid` 区分。
* **版本与令牌**：工作进程以新版本替换分片后，旧前向令牌与旧伴随立即失效
  （`stale_claims()` 可查）；旧令牌提交伴随抛 `StaleToken`，异常携带重新领取提示。
  旧伴随不能与新统计拼成一步更新。可在同一步重新物化前向；接受前推理端始终读
  上一次承认的运行统计。
* **伴随是显式份额**：确无梯度时交 `zero=True` 的零份额；未提交绝不按零处理，
  此时 `commit()` 抛 `BlockedCommit` 并逐条给出原因，运行统计不变。
* **整步接受**：运行统计与参数梯度归属同一版有效分片；运行均值/方差按
  `old_weight×old + (1−old_weight)×step` 更新，空分组保留旧值；
  同一版本重复接受幂等，不会二次衰减。
* **受限工作区**：分屏式按行块流式读取 memmap 分片，协调器不常驻也不永久复制整步
  输入；活动内存受 `workspace_bytes` 约束，可变中间外存受 `spool_bytes` 约束。
  已冻结输入与已发出结果由调用者持有（传 `output_dir`）；不传时小数组走 spool。
* **不变性**：重新分桶、伴随贡献次序改变、断线后同版本幂等重交，最终输出与梯度
  在约定误差内相符（见 `run_exchange.py` 的自动核对与 `tests/test_exchange.py`）。

### 一次典型调用

```python
from trnorm import TrainingStep, InferenceStore, Shard
from trnorm.step import GroupIndex

groups = GroupIndex.row_modulo(0, x.shape[0], n_groups)      # 全局行号取余
shard = Shard(worker=0, x=x, mask=mask, groups=groups)
store = InferenceStore(initial_running_mean, initial_running_var)
with TrainingStep(step_id="trial-a/8", shards=[shard], n_groups=n_groups,
                  gamma=gamma, beta=beta, epsilon=0.002, old_weight=0.9,
                  inference=store, workspace_bytes=786432, spool_bytes=4194304,
                  output_dir="./out") as step:
    claim = step.claim_forward(worker=0)      # claim.y / claim.valid
    step.submit_adjoint(claim, dy=dy)         # 或 zero=True 显式零份额
    result = step.commit()                    # 缺伴随会抛 BlockedCommit
    result.dx[0], result.dgamma, result.dbeta
store.snapshot()                              # 推理端只读已接受统计
```

### 运行端到端演练

```sh
python3 -I run_exchange.py            # 产物默认在 ./.run_outputs
```

输出包含小资料事件轨迹（令牌失效、阻止交割、重新领取、接受）、长资料前向/梯度 memmap
文件，以及工作区峰值、空分组和重分桶一致性汇总。
