"""单步训练的分片协调器。

协调器负责把同一训练步中多个工作进程的分片当作一个整体处理：

* 前向统计以**当前版本的完整步**为准，所有工作进程的有效观测一起归约；
* 工作进程的新版本分片替换旧版本时，旧前向令牌与旧伴随立即失效；
* 伴随是显式完成份额（允许显式零份额），未提交不等于零；
* 整步接受要求正确版本的前向与伴随全部就绪，否则阻止交割且不触碰
  推理端运行统计；空分组保留原运行统计；重复接受不二次衰减；
* 全程分块流式，受活动工作区与可变外存预算约束，不常驻整步输入。
"""
from __future__ import annotations

import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .errors import BlockedCommit, InvalidInput, StaleToken
from .inference import InferenceStore
from .kernel import (
    GroupStats,
    TileSource,
    adjoint_sums_tile,
    check_valid,
    choose_tile_rows,
    dx_tile,
    forward_tile,
    inv_std,
    streaming_stats,
)
from .workspace import MemoryLedger, Spool


class GroupIndex:
    """构造每行所属统计组 ID 的便捷方式。"""

    @staticmethod
    def per_worker(group_ids):
        """把 (工作进程, 时间) 的组数组拆成每进程的一维组 ID。"""
        group_ids = np.asarray(group_ids)
        if group_ids.ndim != 2:
            raise InvalidInput("per_worker 需要二维 (工作进程, 行) 组数组")
        return [group_ids[w].astype(np.int64) for w in range(group_ids.shape[0])]

    @staticmethod
    def row_modulo(row_offset, n_rows, n_groups):
        """以行的全局零基下标对组数取余：group = global_row % n_groups。"""
        return (np.arange(row_offset, row_offset + n_rows) % n_groups).astype(
            np.int64
        )


@dataclass
class Shard:
    """一个工作进程在某版本下的分片（数组由调用者持有，常为只读 memmap）。"""

    worker: int
    x: np.ndarray
    mask: np.ndarray
    groups: np.ndarray  # 每行一个组 ID，形状 (行数,)
    data_revision: int = 0

    def source(self):
        return TileSource(self.x, self.mask, self.groups, name=f"worker{self.worker}")


@dataclass
class ForwardClaim:
    """一次前向领取令牌。

    分片版本被替换后，旧令牌 ``stale`` 置真；工作进程需重新领取。
    ``y`` 在掩码位置为零，``valid`` 为 0，二者配合区分真实零结果与无观测。
    """

    token_id: str
    worker: int
    step_id: str
    version: int
    version_label: str
    y: np.ndarray
    valid: np.ndarray
    stale: bool = False

    def reclamation_hint(self):
        return {
            "token": self.token_id,
            "step": self.step_id,
            "worker": self.worker,
            "version": self.version,
            "version_label": self.version_label,
        }


@dataclass
class Adjoint:
    """工作进程显式提交的完成份额。

    ``zero=True`` 表示该进程确无梯度贡献的显式零份额；否则 ``dy`` 必须
    与分片同形。``dx`` 在整步接受时由协调器统一物化。
    """

    worker: int
    version: int
    version_label: str
    claim: ForwardClaim
    zero: bool
    dy: np.ndarray | None
    dx: np.ndarray | None = None
    partials: tuple[np.ndarray, np.ndarray] | None = None  # (s_dy, s_dy_xh)


@dataclass
class CommitResult:
    accepted: bool
    step_id: str
    version: int
    version_label: str
    dx: dict
    dgamma: np.ndarray
    dbeta: np.ndarray
    step_mean: np.ndarray
    step_var: np.ndarray
    counts: np.ndarray
    occupied: np.ndarray
    running_mean: np.ndarray
    running_var: np.ndarray
    repeated: bool = False


@dataclass
class _VersionState:
    version: int
    label: str
    shards: dict
    stats: GroupStats | None = None
    inv: np.ndarray | None = None
    var: np.ndarray | None = None
    claims: list = field(default_factory=list)
    adjoints: dict = field(default_factory=dict)
    result: CommitResult | None = None
    # 该版本在 ledger 中常驻的归约张量，版本作废或接受后释放
    resident: list = field(default_factory=list)
    partials: dict = field(default_factory=dict)
    # 该版本在 spool 中占用的名字（输出目录模式下为空）
    spool_names: list = field(default_factory=list)


class TrainingStep:
    """一次训练步的协调器（请配合 :class:`InferenceStore` 使用）。"""

    def __init__(
        self,
        step_id,
        shards,
        n_groups,
        gamma,
        beta,
        epsilon,
        old_weight,
        inference,
        workspace_bytes,
        spool_bytes,
        output_dir=None,
        spool_root=None,
        out_dtype=np.float32,
    ):
        self.step_id = str(step_id)
        self.n_groups = int(n_groups)
        self.gamma = np.asarray(gamma, dtype=np.float64)
        self.beta = np.asarray(beta, dtype=np.float64)
        self.epsilon = float(epsilon)
        self.old_weight = float(old_weight)
        self.inference = inference
        self.ledger = MemoryLedger(workspace_bytes)
        self._out_dtype = np.dtype(out_dtype)
        if self._out_dtype.itemsize < 4:
            raise InvalidInput("输出与梯度至少需要 32 位浮点")
        self.output_dir = Path(output_dir) if output_dir is not None else None
        if self.output_dir is not None:
            self.output_dir.mkdir(parents=True, exist_ok=True)
        spool_dir = (
            Path(spool_root)
            if spool_root is not None
            else Path(tempfile.mkdtemp(prefix=f"trnorm_{self.step_id.replace('/', '_')}_"))
        )
        self.spool = Spool(spool_dir, spool_bytes)
        if not shards:
            raise InvalidInput("训练步至少需要一个分片")
        features = shards[0].x.shape[1]
        for shard in shards:
            if shard.x.shape[1] != features:
                raise InvalidInput("所有分片的特征维度必须一致")
            if shard.groups.shape != (shard.x.shape[0],):
                raise InvalidInput(f"worker{shard.worker} 组 ID 必须是长度等于行数的一维数组")
        self.features = features
        self._version_counter = 0
        self._labels = {0: "initial"}
        initial = _VersionState(
            version=0, label="initial", shards={s.worker: s for s in shards}
        )
        self._versions = {0: initial}
        self._current_version = 0
        self._closed = False

    # ------------------------------------------------------------------ 基础
    @property
    def current_version(self):
        return self._current_version

    @property
    def current_label(self):
        return self._labels[self._current_version]

    def workers(self):
        return sorted(self._versions[self._current_version].shards)

    def stale_claims(self):
        """返回所有已失效的前向令牌（版本被替换后用于通知工作进程）。"""
        return [
            claim
            for state in self._versions.values()
            for claim in state.claims
            if claim.stale
        ]

    def close(self):
        """释放全部活动归约张量与可变外存。"""
        if self._closed:
            return
        for state in self._versions.values():
            for array in state.resident:
                self.ledger.free(array)
            state.resident.clear()
        self.spool.cleanup()
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # -------------------------------------------------------------- 版本管理
    def replace_shard(self, worker, data_revision, x, mask, groups, label):
        """用工作进程的新版本分片替换旧分片。

        旧版本下尚未接受的领取令牌与已收伴随全部失效，且不能与新统计拼成
        一步更新。本步可在新版本上重新物化前向；接受前推理端状态不变。
        """
        if self._closed:
            raise InvalidInput("训练步已关闭")
        current = self._versions[self._current_version]
        if worker not in current.shards:
            raise InvalidInput(f"未知工作进程 {worker}")
        new_shard = Shard(
            worker=worker,
            x=np.asanyarray(x),
            mask=np.asanyarray(mask),
            groups=np.asarray(groups, dtype=np.int64),
            data_revision=int(data_revision),
        )
        if new_shard.x.shape != current.shards[worker].x.shape:
            raise InvalidInput("替换分片与原分片形状不一致")
        new_version = self._version_counter + 1
        self._version_counter = new_version
        self._labels[new_version] = str(label)
        # 复制当前分片表并替换目标工作进程。
        new_shards = dict(current.shards)
        new_shards[worker] = new_shard
        state = _VersionState(version=new_version, label=str(label), shards=new_shards)
        self._versions[new_version] = state
        self._current_version = new_version
        # 旧版本一切未接受成果作废。
        for old in self._versions.values():
            if old.version == new_version:
                continue
            for claim in old.claims:
                claim.stale = True
            old.adjoints.clear()
            for array in old.resident:
                self.ledger.free(array)
            old.resident.clear()
            old.stats = None
            self._release_state_spool(old)
        return new_version

    def _sink(self, kind, worker, version, shape, dtype, state):
        """结果落盘：调用者给目录则由调用者持有（不计工作区），否则走外存。"""
        name = f"{kind}_v{version}_w{worker}"
        if self.output_dir is not None:
            path = self.output_dir / f"{name}.npy"
            return np.lib.format.open_memmap(
                path, mode="w+", dtype=dtype, shape=shape
            )
        array = self.spool.allocate(name, shape, dtype)
        state.spool_names.append(name)
        return array

    def _release_state_spool(self, state):
        for name in state.spool_names:
            self.spool.release(name)
        state.spool_names.clear()

    def _ensure_stats(self, state):
        """按当前版本的完整步流式计算（或复用缓存的）全局统计。"""
        if state.stats is not None:
            return state.stats
        sources = [state.shards[w].source() for w in sorted(state.shards)]
        tile_rows = choose_tile_rows(self.ledger, self.features, concurrent_arrays=4)
        try:
            stats = streaming_stats(
                sources, self.n_groups, self.ledger, tile_rows
            )
        except BaseException:
            # streaming_stats 内部已 ledger.tile 的归约张量需在异常路径归还。
            for array in list(state.resident):
                self.ledger.free(array)
            state.resident.clear()
            raise
        var, inv = inv_std(stats, self.epsilon)
        state.stats = stats
        state.var = var
        state.inv = inv
        state.resident.extend([stats.count, stats.mean, stats.m2, var, inv])
        return stats

    # ------------------------------------------------------------------ 前向
    def claim_forward(self, worker):
        """工作进程领取当前完整步版本下的前向结果。

        每次领取都基于当前版本的全局统计重新物化该分片输出；旧版本令牌
        已被标记失效，工作进程应据 :meth:`stale_claims` 或提交时报错重新领取。
        """
        if self._closed:
            raise InvalidInput("训练步已关闭")
        state = self._versions[self._current_version]
        if worker not in state.shards:
            raise InvalidInput(f"未知工作进程 {worker}")
        self._ensure_stats(state)
        shard = state.shards[worker]
        source = shard.source()
        y_sink = self._sink(
            "forward_y", worker, state.version, shard.x.shape,
            self._out_dtype, state,
        )
        valid_sink = self._sink(
            "forward_valid", worker, state.version, shard.x.shape, np.uint8, state,
        )
        tile_rows = choose_tile_rows(self.ledger, self.features, concurrent_arrays=4)
        for start in range(0, source.rows, tile_rows):
            stop = min(start + tile_rows, source.rows)
            x64, valid, groups = source.tile(start, stop)
            y, valid_flag, _ = forward_tile(
                x64,
                valid,
                groups,
                state.stats.mean,
                state.inv,
                self.gamma,
                self.beta,
                self._out_dtype,
            )
            y_sink[start:stop] = y
            valid_sink[start:stop] = valid_flag.astype(np.uint8)
        claim = ForwardClaim(
            token_id=uuid.uuid4().hex,
            worker=worker,
            step_id=self.step_id,
            version=state.version,
            version_label=state.label,
            y=y_sink,
            valid=valid_sink,
        )
        state.claims.append(claim)
        return claim

    # ------------------------------------------------------------------ 伴随
    def submit_adjoint(self, claim, dy=None, zero=False):
        """提交一个显式完成份额。

        令牌失效（引用旧版本）时抛 :class:`StaleToken`，提示工作进程重新
        领取前向。``zero=True`` 是显式零份额；未调用本方法绝不能视为零。
        同一当前版本重复提交为幂等重接，旧份额被替换而不是累加。
        """
        if self._closed:
            raise InvalidInput("训练步已关闭")
        state = self._versions[self._current_version]
        if not isinstance(claim, ForwardClaim):
            raise InvalidInput("伴随必须引用前向领取令牌")
        if claim.stale or claim.version != state.version or claim.worker not in state.shards:
            stale = StaleToken(
                f"worker{claim.worker} 的前向令牌引用版本 {claim.version} "
                f"({claim.version_label})，当前版本为 {state.version} "
                f"({state.label})，请重新领取前向",
                step=self.step_id,
                worker=claim.worker,
                current_revision=state.version,
            )
            raise stale
        worker = claim.worker
        shard = state.shards[worker]
        if zero:
            dy_arr = None
        else:
            if dy is None:
                raise InvalidInput("非零份额必须提供 dy，或显式 zero=True")
            dy_arr = np.asanyarray(dy)
            if dy_arr.shape != shard.x.shape:
                raise InvalidInput(
                    f"worker{worker} dy 形状 {dy_arr.shape} 与分片 {shard.x.shape} 不符"
                )
            if dy_arr.dtype not in (np.float16, np.float32, np.float64):
                raise InvalidInput("dy 必须是 float16/float32/float64")
        # 流式求该进程的份额部分和（xhat 用当前全局统计重算，无需缓存）。
        s_dy = self.ledger.tile((self.n_groups, self.features), np.float64)
        s_dy_xh = self.ledger.tile((self.n_groups, self.features), np.float64)
        tile_rows = choose_tile_rows(
            self.ledger, self.features, concurrent_arrays=6
        )
        x_source = shard.source()
        try:
            if not zero:
                dy_source = TileSource(
                    dy_arr, shard.mask, shard.groups, name=f"dy_worker{worker}"
                )
                for start in range(0, x_source.rows, tile_rows):
                    stop = min(start + tile_rows, x_source.rows)
                    x64, valid, groups = x_source.tile(start, stop)
                    dy64, dy_valid, _ = dy_source.tile(start, stop)
                    if not np.array_equal(valid, dy_valid):
                        raise InvalidInput(
                            f"worker{worker} dy 与 x 的有效掩码不一致"
                        )
                    check_valid(dy64, dy_valid)  # 未屏蔽 NaN/无穷是错误输入
                    _, _, xhat = forward_tile(
                        x64,
                        valid,
                        groups,
                        state.stats.mean,
                        state.inv,
                        self.gamma,
                        self.beta,
                        np.float64,
                    )
                    p1, p2 = adjoint_sums_tile(
                        dy64, xhat, valid, groups, self.n_groups
                    )
                    s_dy += p1
                    s_dy_xh += p2
        except InvalidInput:
            # 异常路径归还工作区，避免泄漏预算。
            self._free_pair(s_dy, s_dy_xh)
            raise
        # 幂等重接：释放该进程旧份额与旧 dx 落盘，而不是累加。
        old = state.partials.pop(worker, None)
        if old is not None:
            self._free_pair(*old)
            state.resident = [
                a for a in state.resident if not (a is old[0] or a is old[1])
            ]
        old_adjoint = state.adjoints.get(worker)
        if old_adjoint is not None and self.output_dir is None:
            old_name = f"grad_dx_v{state.version}_w{worker}"
            self.spool.release(old_name)
            state.spool_names.remove(old_name)
        state.partials[worker] = (s_dy, s_dy_xh)
        state.resident.extend([s_dy, s_dy_xh])
        dx_sink = self._sink(
            "grad_dx", worker, state.version, shard.x.shape,
            self._out_dtype, state,
        )
        adjoint = Adjoint(
            worker=worker,
            version=state.version,
            version_label=state.label,
            claim=claim,
            zero=bool(zero),
            dy=dy_arr,
            dx=dx_sink,
            partials=(s_dy, s_dy_xh),
        )
        state.adjoints[worker] = adjoint
        return adjoint

    def _free_pair(self, a, b):
        self.ledger.free(a)
        self.ledger.free(b)

    # ------------------------------------------------------------------ 接受
    def commit(self):
        """尝试整步接受。

        阻止条件（抛 :class:`BlockedCommit`，运行统计与梯度均不变）：
        存在工作进程未领取当前版本前向，或未提交当前版本伴随。
        接受后：运行统计与参数梯度归属同一版有效分片；空分组保留原运行
        统计；同一版本重复接受直接返回首次结果，不再次衰减。
        """
        if self._closed:
            raise InvalidInput("训练步已关闭")
        state = self._versions[self._current_version]
        if state.result is not None:
            result = state.result
            return CommitResult(**{**result.__dict__, "repeated": True})

        reasons = []
        workers = sorted(state.shards)
        claimed_workers = {c.worker for c in state.claims if not c.stale
                           and c.version == state.version}
        for worker in workers:
            if worker not in claimed_workers:
                reasons.append(
                    f"worker{worker} 尚未领取当前版本 {state.label} 的前向"
                )
        for worker in workers:
            adjoint = state.adjoints.get(worker)
            if adjoint is None:
                reasons.append(
                    f"worker{worker} 尚未提交当前版本 {state.label} 的伴随"
                    "（未提交不能按零份额处理）"
                )
        if reasons:
            raise BlockedCommit(reasons)

        stats = self._ensure_stats(state)
        # 合并所有工作进程对同一统计量的影响（显式零份额贡献为零）。
        total_s_dy = self.ledger.tile((self.n_groups, self.features), np.float64)
        total_s_xh = self.ledger.tile((self.n_groups, self.features), np.float64)
        for worker in workers:
            p1, p2 = state.partials[worker]
            total_s_dy += p1
            total_s_xh += p2

        dgamma = np.zeros(self.features, dtype=np.float64)
        dbeta = np.zeros(self.features, dtype=np.float64)
        tile_rows = choose_tile_rows(self.ledger, self.features, concurrent_arrays=6)
        dx_outputs = {}
        for worker in workers:
            shard = state.shards[worker]
            adjoint = state.adjoints[worker]
            x_source = shard.source()
            for start in range(0, x_source.rows, tile_rows):
                stop = min(start + tile_rows, x_source.rows)
                x64, valid, groups = x_source.tile(start, stop)
                _, _, xhat = forward_tile(
                    x64,
                    valid,
                    groups,
                    stats.mean,
                    state.inv,
                    self.gamma,
                    self.beta,
                    np.float64,
                )
                # 显式零份额等价于该进程 dy 处处为 0：局部项消失，
                # 但全局耦合项仍对 dx 有贡献，不能直接写零。
                dy64 = (
                    np.zeros_like(x64)
                    if adjoint.zero
                    else adjoint.dy[start:stop].astype(np.float64)
                )
                dx = dx_tile(
                    dy64,
                    xhat,
                    valid,
                    groups,
                    stats.count,
                    total_s_dy,
                    total_s_xh,
                    state.inv,
                    self.gamma,
                    self._out_dtype,
                )
                adjoint.dx[start:stop] = dx
                if not adjoint.zero:
                    dgamma += (np.where(valid, dy64 * xhat, 0.0)).sum(axis=0)
                    dbeta += (np.where(valid, dy64, 0.0)).sum(axis=0)
            dx_outputs[worker] = adjoint.dx

        occupied = stats.count > 0
        # 运行统计：old_weight*old + (1-old_weight)*step；空组保留。
        snap = self.inference.snapshot()
        step_mean = np.where(occupied, stats.mean, 0.0)
        step_var = np.where(occupied, state.var, 0.0)
        new_mean = (
            self.old_weight * snap["running_mean"].astype(np.float64)
            + (1.0 - self.old_weight) * step_mean
        )
        new_var = (
            self.old_weight * snap["running_var"].astype(np.float64)
            + (1.0 - self.old_weight) * step_var
        )
        new_mean = np.where(occupied, new_mean, snap["running_mean"].astype(np.float64))
        new_var = np.where(occupied, new_var, snap["running_var"].astype(np.float64))
        # 发布按 (步骤, 版本) 去重，重复接受不会二次衰减。
        self.inference.publish(
            self.step_id, state.label, new_mean, new_var, occupied
        )
        result = CommitResult(
            accepted=True,
            step_id=self.step_id,
            version=state.version,
            version_label=state.label,
            dx=dx_outputs,
            dgamma=dgamma.astype(np.float32),
            dbeta=dbeta.astype(np.float32),
            step_mean=step_mean.astype(np.float64),
            step_var=step_var.astype(np.float64),
            counts=stats.count.copy(),
            occupied=occupied,
            running_mean=new_mean.astype(np.float32),
            running_var=new_var.astype(np.float32),
        )
        state.result = result
        self.ledger.free(total_s_dy)
        self.ledger.free(total_s_xh)
        return result

    # ------------------------------------------------------------------ 推理
    def infer(self):
        """推理端读取最后一次**已接受**的运行统计（未接受步骤不可见）。"""
        return self.inference.snapshot()
