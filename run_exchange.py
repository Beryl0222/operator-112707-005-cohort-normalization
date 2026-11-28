"""执行交换资料：回放慢事件流并运行长资料受限工作区流程。

用法：
    python3 run_exchange.py [--samples samples] [--workdir <目录>]

产物（默认位于 ./.run_outputs 下，调用者持有的已发出结果目录）：
    small_trace.json   小资料事件回放轨迹（含阻止交割与令牌失效记录）
    long/              长资料前向输出、有效标识与输入梯度（memmap .npy）
    long_summary.json  长资料统计、运行状态、工作区峰值与一致性核对
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:  # 兼容 python -I（隔离模式不自动加入脚本目录）
    sys.path.insert(0, str(ROOT))

import numpy as np

from trnorm.replay import replay_small, run_long


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", default=str(ROOT / "samples"))
    parser.add_argument("--workdir", default=str(ROOT / ".run_outputs"))
    args = parser.parse_args()
    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((Path(args.samples) / "request.json").read_text("utf-8"))

    # 小资料事件回放。
    small_dir = workdir / "small"
    trace, store = replay_small(
        metadata, args.samples, small_dir, workdir / "small_spool"
    )
    (workdir / "small_trace.json").write_text(
        json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[small] 事件轨迹 {len(trace)} 条 -> {workdir / 'small_trace.json'}")
    for entry in trace:
        if entry["op"] in ("commit",):
            print("  commit:", entry.get("status"), entry.get("reasons", ""))
        if entry["op"] == "replace":
            print(
                "  replace: 失效令牌",
                [t["token"][:8] for t in entry["invalidated_tokens"]],
            )

    # 长资料：原始分桶。
    long_dir = workdir / "long"
    result, snap, peak, spans = run_long(
        metadata, args.samples, long_dir, workdir / "long_spool"
    )
    print(f"[long] 分片跨度 {spans}，活动工作区峰值 {peak} 字节"
          f"（预算 {metadata['long_profile']['workspace']}）")
    assert peak <= metadata["long_profile"]["workspace"]

    # 重新分桶 + 改变贡献次序，核对结果在约定误差内相符。
    long_dir2 = workdir / "long_rebucket"
    result2, snap2, peak2, spans2 = run_long(
        metadata,
        args.samples,
        long_dir2,
        workdir / "long_spool2",
        alternate_buckets=True,
        adjoint_order=[2, 0, 1],
    )
    print(f"[long] 重新分桶 {spans2}，活动工作区峰值 {peak2} 字节")
    tol_abs, tol_rel = 5e-5, 8e-5
    # 全局行对齐后比对前向输出与 dx（分桶不同，按全局行号拼接）。
    def collect(base, kind, spans_used, shape):
        full = np.zeros(shape, np.float32)
        valid_full = np.zeros(shape, np.uint8)
        for worker, (lo, hi) in enumerate(spans_used):
            y = np.load(base / f"{kind}_v0_w{worker}.npy", mmap_mode="r")
            full[lo:hi] = y
            v = np.load(base / f"forward_valid_v0_w{worker}.npy", mmap_mode="r")
            valid_full[lo:hi] = v
        return full, valid_full

    y1, v1 = collect(long_dir, "forward_y", spans, (40000, 24))
    y2, v2 = collect(long_dir2, "forward_y", spans2, (40000, 24))
    assert np.array_equal(v1, v2)
    fwd_diff = np.abs(y1 - y2).max()
    fwd_bound = tol_abs + tol_rel * np.abs(y1).max()
    print(f"[long] 前向最大差 {fwd_diff:.3e}，容差界 {fwd_bound:.3e}")
    assert fwd_diff <= fwd_bound

    dx1, _ = collect(long_dir, "grad_dx", spans, (40000, 24))
    dx2, _ = collect(long_dir2, "grad_dx", spans2, (40000, 24))
    dx_diff = np.abs(dx1 - dx2).max()
    dx_bound = tol_abs + tol_rel * np.abs(dx1).max()
    print(f"[long] 输入梯度最大差 {dx_diff:.3e}，容差界 {dx_bound:.3e}")
    assert dx_diff <= dx_bound
    assert np.allclose(result.dgamma, result2.dgamma, atol=tol_abs, rtol=tol_rel)
    assert np.allclose(result.dbeta, result2.dbeta, atol=tol_abs, rtol=tol_rel)
    assert np.allclose(snap["running_mean"], snap2["running_mean"])
    assert np.allclose(snap["running_var"], snap2["running_var"])

    summary = {
        "workspace_peak_bytes": peak,
        "workspace_budget_bytes": metadata["long_profile"]["workspace"],
        "spool_budget_bytes": metadata["long_profile"]["spool"],
        "counts_min": int(result.counts[result.occupied].min()),
        "empty_group_features": np.argwhere(~result.occupied).tolist(),
        "forward_max_abs": float(np.abs(y1).max()),
        "forward_max_diff_rebucket": float(fwd_diff),
        "dx_max_diff_rebucket": float(dx_diff),
        "dgamma_head": result.dgamma[:3].tolist(),
        "dbeta_head": result.dbeta[:3].tolist(),
        "running_mean_head": snap["running_mean"][0, :3].tolist(),
        "running_var_head": snap["running_var"][0, :3].tolist(),
        "inference_accepted": {"step": snap["step"], "version": snap["version"]},
    }
    (workdir / "long_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[long] 汇总 ->", workdir / "long_summary.json")


if __name__ == "__main__":
    main()
