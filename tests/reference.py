"""64 位稠密数学参考实现，用于核对流式协调器的数值正确性。

参考实现一次性把所有分片按全局行拼成稠密数组，全程 float64，按
交换约定的公式直接计算；与分块、分桶、次序无关。
"""
import numpy as np


def dense_reference(x_list, mask_list, group_list, dy_list,
                    gamma, beta, epsilon, zero_workers=()):
    """返回与协调器可比的全套前向/反向/统计结果（全部 float64）。

    输入列表按工作进程给出，函数内部按全局行拼接后统一按 (组, 特征) 计算。
    ``zero_workers`` 中的工作进程视为显式零份额（dy 贡献为 0）。
    """
    x = np.concatenate([np.asarray(a, np.float64) for a in x_list], axis=0)
    mask = np.concatenate([np.asarray(a) for a in mask_list], axis=0).astype(bool)
    groups = np.concatenate([np.asarray(a, np.int64) for a in group_list], axis=0)
    dy = np.concatenate([np.asarray(a, np.float64) for a in dy_list], axis=0)
    for w in zero_workers:
        lo = sum(a.shape[0] for a in x_list[:w])
        hi = lo + x_list[w].shape[0]
        dy[lo:hi] = 0.0

    n_groups = int(groups.max()) + 1
    n_features = x.shape[1]
    count = np.zeros((n_groups, n_features), np.int64)
    mean = np.zeros((n_groups, n_features), np.float64)
    var = np.zeros((n_groups, n_features), np.float64)
    for g in range(n_groups):
        rows = groups == g
        for f in range(n_features):
            valid = rows & mask[:, f]
            count[g, f] = valid.sum()
            if count[g, f] > 0:
                values = x[valid, f]
                mean[g, f] = values.mean()
                var[g, f] = values.var()  # 总体方差

    inv = np.zeros_like(var)
    occupied = count > 0
    inv[occupied] = 1.0 / np.sqrt(var[occupied] + epsilon)

    y = np.zeros_like(x)
    valid_out = np.zeros_like(mask)
    xhat = np.zeros_like(x)
    dx = np.zeros_like(x)
    dgamma = np.zeros(n_features)
    dbeta = np.zeros(n_features)
    for g in range(n_groups):
        rows = np.where(groups == g)[0]
        for f in range(n_features):
            v = mask[rows, f]
            if not v.any():
                continue
            xr = x[rows, f]
            dr = dy[rows, f]
            xh = (xr - mean[g, f]) * inv[g, f]
            xhat[rows, f] = np.where(v, xh, 0.0)
            y[rows, f] = np.where(
                v, gamma[f] * xh + beta[f], 0.0
            )
            valid_out[rows, f] = v
            n = count[g, f]
            dx[rows, f] = np.where(
                v,
                gamma[f]
                * inv[g, f]
                / n
                * (n * dr - dr[v].sum() - xh * (dr * np.where(v, xh, 0.0))[v].sum()),
                0.0,
            )
            dgamma[f] += (dr * np.where(v, xh, 0.0))[v].sum()
            dbeta[f] += dr[v].sum()

    return {
        "y": y,
        "valid": valid_out,
        "xhat": xhat,
        "dx": dx,
        "dgamma": dgamma,
        "dbeta": dbeta,
        "count": count,
        "mean": mean,
        "var": var,
        "occupied": occupied,
        "inv": inv,
    }


def running_update(old_mean, old_var, step_mean, step_var, occupied, old_weight):
    new_mean = np.where(
        occupied,
        old_weight * old_mean + (1 - old_weight) * step_mean,
        old_mean,
    )
    new_var = np.where(
        occupied,
        old_weight * old_var + (1 - old_weight) * step_var,
        old_var,
    )
    return new_mean, new_var


def tolerance_bound(reference, atol=5e-5, rtol=8e-5):
    return atol + rtol * np.max(np.abs(reference))
