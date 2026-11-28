"""按（组、特征）归一化的流式数学内核。

输入为 float16，所有归约（计数、一阶矩、二阶矩、伴随求和）一律在 float64
中进行，采用并行 Welford 合并分块统计量，避免对约 1000 的大偏置直接平方
求和导致 float16 溢出，并保证小方差的数值稳定性。

掩码为 0 的元素：
* 不读取其数值参与任何统计（NaN 也因此不会污染有效行）；
* 输出以零交付并带无效标识；
* 不产生输入/gamma/beta 梯度。

未屏蔽位置出现 NaN 或无穷值属于错误输入，抛出 :class:`InvalidInput`。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .errors import InvalidInput

VALID_DTYPES = (np.float16, np.float32, np.float64)


@dataclass
class GroupStats:
    """一组 (group, feature) 聚合量。"""

    count: np.ndarray  # int64, shape (G, F)
    mean: np.ndarray  # float64
    m2: np.ndarray  # float64，平方偏差之和；总体方差 var = m2 / count


def check_valid(tile, mask):
    """确认本块所有未屏蔽元素均为有限值。"""
    valid = mask.astype(bool)
    if not np.isfinite(tile[valid]).all():
        raise InvalidInput("未屏蔽的观测中存在 NaN 或无穷值")


def welford_combine(count_a, mean_a, m2_a, count_b, mean_b, m2_b):
    """并行 Welford 合并两组统计量（numpy 逐元素，空组自动安全）。"""
    count = count_a + count_b
    delta = mean_b - mean_a
    safe_count = np.maximum(count, 1)
    mean = mean_a + delta * (count_b / safe_count)
    m2 = m2_a + m2_b + delta * delta * count_a * count_b / safe_count
    return count, mean, m2


class TileSource:
    """对单个分片的分屏式只读视图。

    包装调用者持有的数组（通常是只读 memmap），每次只物化一个行块，
    协调器不常驻也不复制整步输入。
    """

    def __init__(self, x, mask, row_groups, name=""):
        x = np.asanyarray(x)
        mask = np.asanyarray(mask)
        if x.shape != mask.shape:
            raise InvalidInput(f"{name}: x 与 mask 形状不一致 {x.shape} vs {mask.shape}")
        if x.dtype not in VALID_DTYPES:
            raise InvalidInput(
                f"{name}: 仅支持 float16/float32/float64 输入，收到 {x.dtype}"
            )
        if mask.dtype not in (np.uint8, np.bool_):
            raise InvalidInput(f"{name}: mask 必须是 uint8 或 bool")
        if row_groups.shape[0] != x.shape[0]:
            raise InvalidInput(f"{name}: 组索引行数 {row_groups.shape[0]} 与 x 不符")
        self.x = x
        self.mask = mask
        self.row_groups = np.asarray(row_groups, dtype=np.int64)
        self.name = name

    @property
    def rows(self):
        return self.x.shape[0]

    @property
    def features(self):
        return self.x.shape[1]

    def tile(self, start, stop):
        """返回 (x64 块, 布尔掩码块, 组索引块)，只物化请求的行区间。"""
        return (
            self.x[start:stop].astype(np.float64),
            self.mask[start:stop].astype(bool),
            self.row_groups[start:stop],
        )


def choose_tile_rows(ledger, features, concurrent_arrays, current_used=0):
    """根据活动工作区预算反推单个分块允许的最大行数。

    ``concurrent_arrays`` 是单遍同时存活的 ``(R, F)`` float64 数组数量；
    另留 12.5% 余量给布尔掩码、组索引与 numpy 表达式临时量。
    """
    per_row = features * 8 * concurrent_arrays
    headroom = int(ledger.limit_bytes * 0.875) - (
        ledger.current_bytes + current_used
    )
    return max(1, int(headroom // max(per_row, 1)))


def streaming_stats(sources, n_groups, ledger, tile_rows):
    """对全部分片流式求每个 (group, feature) 的计数、均值、M2。

    统计口径：本步所有工作进程的全部有效观测，总体方差。
    与分片边界、遍历次序无关（加法结合顺序仅产生舍入级差异）。
    """
    features = sources[0].features
    count = ledger.tile((n_groups, features), np.int64)
    mean = ledger.tile((n_groups, features), np.float64)
    m2 = ledger.tile((n_groups, features), np.float64)
    group_arange = np.arange(n_groups)
    try:
        for source in sources:
            for start in range(0, source.rows, tile_rows):
                stop = min(start + tile_rows, source.rows)
                x64, valid, groups = source.tile(start, stop)
                check_valid(x64, valid)
                # g_index 形状 (行 R, 组 G)；输出统一保持 (G, F)。
                g_index = groups[:, None] == group_arange[None, :]
                membership = valid[:, None, :] & g_index[:, :, None]
                block_count = membership.sum(axis=0)
                x_safe = np.where(valid, x64, 0.0)
                block_sum = (x_safe[:, None, :] * g_index[:, :, None]).sum(axis=0)
                block_mean = np.divide(
                    block_sum,
                    block_count,
                    out=np.zeros_like(block_sum),
                    where=block_count > 0,
                )
                # 块内 M2 = sum x^2 - n*mean^2（块规模受预算约束，数值可控）。
                block_sumsq = (
                    (x_safe * x_safe)[:, None, :] * g_index[:, :, None]
                ).sum(axis=0)
                block_m2 = block_sumsq - block_mean * block_mean * block_count
                count, mean, m2 = welford_combine(
                    count, mean, m2, block_count, block_mean, block_m2
                )
        return GroupStats(count=count, mean=mean, m2=m2)
    except BaseException:
        # 异常路径归还已申请的归约张量，避免泄漏活动工作区。
        ledger.free(count)
        ledger.free(mean)
        ledger.free(m2)
        raise


def inv_std(stats, epsilon):
    """由 M2 求总体方差与 1/sqrt(var + epsilon)；空组位置 inv 为 0。"""
    with np.errstate(invalid="ignore", divide="ignore"):
        var = np.divide(
            stats.m2,
            stats.count,
            out=np.zeros_like(stats.m2),
            where=stats.count > 0,
        )
        inv = np.where(
            stats.count > 0,
            1.0 / np.sqrt(var + epsilon),
            0.0,
        )
    return var, inv


def forward_tile(x64, valid, groups, stats_mean, inv, gamma, beta, out_dtype):
    """计算一个分块的归一化输出、无效标识与 xhat（float64，供反向复用）。

    y = gamma * (x - mean) / sqrt(var + eps) + beta；
    屏蔽位置输出 0 且 valid_flag=0，与真实的零结果相区分。
    输出至少以 32 位（float32）交付。
    """
    feature_arange = np.arange(stats_mean.shape[1])
    g = groups[:, None]
    mean_g = stats_mean[g, feature_arange[None, :]]
    inv_g = inv[g, feature_arange[None, :]]
    xhat = (x64 - mean_g) * inv_g
    y64 = gamma[None, :] * xhat + beta[None, :]
    y = np.where(valid, y64, 0.0).astype(out_dtype)
    return y, valid.copy(), xhat


def adjoint_sums_tile(dy64, xhat64, valid, groups, n_groups):
    """单分块内按 (group, feature) 求 sum(dy) 与 sum(dy*xhat)。"""
    g_index = groups[:, None] == np.arange(n_groups)[None, :]
    dy_safe = np.where(valid, dy64, 0.0)
    xh_safe = np.where(valid, xhat64, 0.0)
    s_dy = (dy_safe[:, None, :] * g_index[:, :, None]).sum(axis=0)
    s_dy_xh = (
        (dy_safe * xh_safe)[:, None, :] * g_index[:, :, None]
    ).sum(axis=0)
    return s_dy, s_dy_xh


def dx_tile(dy64, xhat64, valid, groups, counts_gf, s_dy_gf, s_dy_xh_gf,
            inv_gf, gamma, out_dtype):
    """单分块输入梯度：

    dx = gamma*inv/N * (N*dy - sum(dy) - xhat*sum(dy*xhat))，N=0 处为零。
    屏蔽位置强制为零。
    """
    feature_arange = np.arange(inv_gf.shape[1])
    g = groups[:, None]
    n_g = counts_gf[g, feature_arange[None, :]].astype(np.float64)
    s1 = s_dy_gf[g, feature_arange[None, :]]
    s2 = s_dy_xh_gf[g, feature_arange[None, :]]
    inv = inv_gf[g, feature_arange[None, :]]
    with np.errstate(invalid="ignore", divide="ignore"):
        dx64 = (
            gamma[None, :]
            * inv
            / np.where(n_g > 0, n_g, 1.0)
            * (n_g * dy64 - s1 - xhat64 * s2)
        )
    return np.where(valid, dx64, 0.0).astype(out_dtype)
