"""按 ``request.json`` 的事件记录驱动训练步交换。

小资料事件流（``events``）演练版本替换、令牌失效、阻止交割、显式零份额与
幂等接受；长资料（``long_profile``）在受限工作区/外存下对 40000 行不均匀
分片做完整前向、反向与运行统计更新。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .errors import BlockedCommit, StaleToken
from .inference import InferenceStore
from .step import GroupIndex, Shard, TrainingStep


def _load(samples_dir, name, mmap=True):
    path = Path(samples_dir) / f"{name}.npy"
    return np.load(path, mmap_mode="r" if mmap else None, allow_pickle=False)


def replay_small(metadata, samples_dir, output_dir, spool_dir):
    """回放小资料的完整事件序列。"""
    samples_dir = Path(samples_dir)
    x = _load(samples_dir, "x")
    mask = _load(samples_dir, "mask")
    dy = _load(samples_dir, "dy")
    revised = _load(samples_dir, "revised")
    mask_revised = _load(samples_dir, "mask_revised")
    gamma = _load(samples_dir, "gamma", mmap=False)
    beta = _load(samples_dir, "beta", mmap=False)
    running_mean = _load(samples_dir, "running_mean", mmap=False)
    running_var = _load(samples_dir, "running_var", mmap=False)
    groups_per_worker = GroupIndex.per_worker(metadata["group_ids"])
    n_groups = int(np.max(metadata["group_ids"])) + 1

    shards = [
        Shard(worker=w, x=x[w], mask=mask[w], groups=groups_per_worker[w])
        for w in range(x.shape[0])
    ]
    store = InferenceStore(running_mean, running_var)
    trace = []
    with TrainingStep(
        step_id=metadata["step"],
        shards=shards,
        n_groups=n_groups,
        gamma=gamma,
        beta=beta,
        epsilon=metadata["epsilon"],
        old_weight=metadata["old_weight"],
        inference=store,
        workspace_bytes=metadata["workspace"],
        spool_bytes=4 * 1024 * 1024,
        output_dir=output_dir,
        spool_root=spool_dir,
    ) as step:
        tokens = {}
        for event in metadata["events"]:
            op = event["op"]
            if op == "submit":
                trace.append(
                    {"op": "submit", "worker": event["worker"], "rev": event["rev"]}
                )
            elif op == "forward":
                for worker in event["workers"]:
                    claim = step.claim_forward(worker)
                    tokens[worker] = claim
                    trace.append(
                        {
                            "op": "forward",
                            "worker": worker,
                            "token": claim.token_id,
                            "version": claim.version_label,
                            "y_zero_observations": int(
                                np.count_nonzero(claim.valid == 0)
                            ),
                        }
                    )
            elif op == "adjoint":
                worker = event["worker"]
                claim = tokens.get(worker)
                entry = {
                    "op": "adjoint",
                    "worker": worker,
                    "version": event["version"],
                    "zero": bool(event.get("zero", False)),
                }
                try:
                    if event.get("zero", False):
                        step.submit_adjoint(claim, zero=True)
                    else:
                        step.submit_adjoint(claim, dy=dy[worker])
                    entry["status"] = "accepted"
                except StaleToken as exc:
                    entry["status"] = "stale_token"
                    entry["reclaim"] = exc.reclamation_hint()
                trace.append(entry)
            elif op == "replace":
                worker = event["worker"]
                step.replace_shard(
                    worker=worker,
                    data_revision=event["rev"],
                    x=revised,
                    mask=mask_revised,
                    groups=groups_per_worker[worker],
                    label=event["data"],
                )
                invalid = [
                    {
                        "token": claim.token_id,
                        "worker": claim.worker,
                        "version": claim.version_label,
                    }
                    for claim in step.stale_claims()
                ]
                trace.append(
                    {
                        "op": "replace",
                        "worker": worker,
                        "rev": event["rev"],
                        "current_version": step.current_label,
                        "invalidated_tokens": invalid,
                    }
                )
            elif op == "commit":
                entry = {"op": "commit"}
                try:
                    result = step.commit()
                    entry.update(
                        {
                            "status": "accepted",
                            "version": result.version_label,
                            "repeated": result.repeated,
                            "empty_group_features": np.argwhere(
                                ~result.occupied
                            ).tolist(),
                        }
                    )
                except BlockedCommit as exc:
                    entry["status"] = "blocked"
                    entry["reasons"] = exc.reasons
                trace.append(entry)
            elif op == "infer":
                snap = step.infer()
                trace.append(
                    {
                        "op": "infer",
                        "step": snap["step"],
                        "version": snap["version"],
                        "mean": snap["running_mean"].tolist(),
                        "var": snap["running_var"].tolist(),
                    }
                )
            else:
                raise ValueError(f"未知事件 {op}")
    return trace, store


def synthesize_long_mask(rows, features, masked_feature, mask_row_modulus):
    """按交换约定生成长资料掩码：整列屏蔽 + 指定行额外屏蔽第一列。"""
    mask = np.ones((rows, features), dtype=np.uint8)
    mask[:, masked_feature] = 0
    rows_hit = np.arange(rows) % mask_row_modulus == 0
    mask[rows_hit, 0] = 0
    return mask


def run_long(metadata, samples_dir, output_dir, spool_dir,
             alternate_buckets=False, adjoint_order=None):
    """长资料受限工作区下的完整前向/反向/接受流程。

    ``alternate_buckets`` 使用不同的分片跨度但保持全局行集合不变，用于验证
    重新分桶后的结果一致性；``adjoint_order`` 改变伴随贡献次序。
    """
    profile = metadata["long_profile"]
    x = _load(samples_dir, "long_x")
    dy = _load(samples_dir, "long_dy")
    rows, features = x.shape
    mask = synthesize_long_mask(
        rows, features, profile["masked_feature"], profile["mask_row_modulus"]
    )
    if alternate_buckets:
        # 不同的（仍不均匀的）分桶：按 2:1:1 比例重新切分同一全局行集。
        a = rows // 2
        b = a + rows // 4
        spans = [[0, a], [a, b], [b, rows]]
    else:
        spans = profile["worker_spans"]
    shards = []
    for worker, (lo, hi) in enumerate(spans):
        groups = GroupIndex.row_modulo(lo, hi - lo, profile["groups"])
        shards.append(
            Shard(worker=worker, x=x[lo:hi], mask=mask[lo:hi], groups=groups)
        )
    gamma = np.ones(features, dtype=np.float32)
    beta = np.zeros(features, dtype=np.float32)
    store = InferenceStore(
        np.full((profile["groups"], features), 998.0, np.float32),
        np.ones((profile["groups"], features), np.float32),
    )
    with TrainingStep(
        step_id=f"{metadata['step']}/long",
        shards=shards,
        n_groups=profile["groups"],
        gamma=gamma,
        beta=beta,
        epsilon=metadata["epsilon"],
        old_weight=metadata["old_weight"],
        inference=store,
        workspace_bytes=profile["workspace"],
        spool_bytes=profile["spool"],
        output_dir=output_dir,
        spool_root=spool_dir,
    ) as step:
        claims = {}
        for worker in range(len(spans)):
            claims[worker] = step.claim_forward(worker)
        order = adjoint_order if adjoint_order is not None else list(
            range(len(spans))
        )
        for worker in order:
            lo, hi = spans[worker]
            step.submit_adjoint(claims[worker], dy=dy[lo:hi])
        result = step.commit()
        snap = step.infer()
        return result, snap, step.ledger.peak_bytes, spans
