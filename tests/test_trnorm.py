"""协调器核心语义与数值正确性测试。"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.reference import dense_reference, running_update, tolerance_bound
from trnorm import (
    BlockedCommit,
    ForwardClaim,
    InferenceStore,
    InvalidInput,
    MemoryLedger,
    Shard,
    Spool,
    StaleToken,
    TrainingStep,
)
from trnorm.step import GroupIndex

ATOL, RTOL = 5e-5, 8e-5


def make_step(tmpdir, shards, n_groups, gamma, beta, epsilon=0.002,
              old_weight=0.9, store=None, workspace=2560, spool=4 << 20,
              output_dir=True, out_dtype=np.float32):
    store = store or InferenceStore(
        np.full((n_groups, gamma.size), 998.0, np.float32),
        np.ones((n_groups, gamma.size), np.float32),
    )
    out = Path(tmpdir) / "out" if output_dir else None
    return TrainingStep(
        step_id="trial/1",
        shards=shards,
        n_groups=n_groups,
        gamma=gamma,
        beta=beta,
        epsilon=epsilon,
        old_weight=old_weight,
        inference=store,
        workspace_bytes=workspace,
        spool_bytes=spool,
        output_dir=out,
        spool_root=Path(tmpdir) / "spool",
        out_dtype=out_dtype,
    ), store


def shards_from(x, mask, groups, workers=3):
    """把全局数组均匀（允许不均）切成若干工作进程分片。"""
    bounds = np.linspace(0, x.shape[0], workers + 1, dtype=int)
    result = []
    for w in range(workers):
        lo, hi = bounds[w], bounds[w + 1]
        if hi > lo:
            result.append(
                Shard(w, x[lo:hi], mask[lo:hi], groups[lo:hi])
            )
    return result, bounds


class NumericCorrectnessTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.rows, self.feats, self.groups_n = 137, 5, 3
        # 大偏置 + 小方差，且包含一个完全无观测的 (组, 特征)。
        x64 = rng.normal(loc=1000.0, scale=1.3, size=(self.rows, self.feats))
        self.x = x64.astype(np.float16)
        self.mask = np.ones((self.rows, self.feats), np.uint8)
        self.groups = (np.arange(self.rows) % self.groups_n).astype(np.int64)
        # 屏蔽若干行，并让组 2 的特征 4 完全无观测。
        self.mask[rng.random((self.rows, self.feats)) < 0.12] = 0
        self.mask[self.groups == 2, 4] = 0
        # 掩码位置写入 NaN，验证不会污染有效行。
        self.x = np.where(self.mask.astype(bool), self.x, np.nan).astype(np.float16)
        self.gamma = np.array([1.0, 1.3, 0.8, 1.1, 0.6], np.float32)
        self.beta = np.array([0.0, 0.2, -0.1, 0.0, 0.5], np.float32)
        self.dy = rng.normal(scale=0.7, size=(self.rows, self.feats)).astype(
            np.float32
        )

    def _run(self, tmpdir, zero_workers=(), **kwargs):
        shards, bounds = shards_from(self.x, self.mask, self.groups, workers=4)
        step, store = make_step(
            tmpdir, shards, self.groups_n, self.gamma, self.beta, **kwargs
        )
        claims = {w: step.claim_forward(w) for w in range(len(shards))}
        y_pieces, v_pieces, dx_pieces = [], [], []
        for w, shard in enumerate(shards):
            lo, hi = bounds[w], bounds[w + 1]
            if w in zero_workers:
                step.submit_adjoint(claims[w], zero=True)
            else:
                step.submit_adjoint(claims[w], dy=self.dy[lo:hi])
        result = step.commit()
        for w, shard in enumerate(shards):
            lo, hi = bounds[w], bounds[w + 1]
            y_pieces.append(claims[w].y)
            v_pieces.append(claims[w].valid)
            dx_pieces.append(result.dx[w])
        y = np.concatenate(y_pieces)
        valid = np.concatenate(v_pieces)
        dx = np.concatenate(dx_pieces)
        return step, store, result, y, valid, dx, bounds

    def test_matches_dense_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            step, store, result, y, valid, dx, bounds = self._run(tmp)
            x_list = [self.x[bounds[w]:bounds[w + 1]] for w in range(4)]
            m_list = [self.mask[bounds[w]:bounds[w + 1]] for w in range(4)]
            g_list = [self.groups[bounds[w]:bounds[w + 1]] for w in range(4)]
            d_list = [self.dy[bounds[w]:bounds[w + 1]] for w in range(4)]
            ref = dense_reference(
                x_list, m_list, g_list, d_list,
                self.gamma.astype(np.float64), self.beta.astype(np.float64),
                0.002,
            )
            self.assertTrue(np.array_equal(valid, ref["valid"]))
            self.assertTrue(
                np.allclose(y[valid.astype(bool)],
                            ref["y"][valid.astype(bool)], atol=ATOL, rtol=RTOL)
            )
            self.assertTrue(
                np.allclose(dx[valid.astype(bool)],
                            ref["dx"][valid.astype(bool)], atol=ATOL, rtol=RTOL)
            )
            self.assertTrue(np.allclose(result.dgamma, ref["dgamma"],
                                        atol=ATOL, rtol=RTOL))
            self.assertTrue(np.allclose(result.dbeta, ref["dbeta"],
                                        atol=ATOL, rtol=RTOL))
            self.assertTrue(np.array_equal(result.counts, ref["count"]))
            self.assertTrue(np.allclose(result.step_mean[ref["occupied"]],
                                        ref["mean"][ref["occupied"]],
                                        atol=ATOL, rtol=RTOL))
            self.assertTrue(np.allclose(result.step_var[ref["occupied"]],
                                        ref["var"][ref["occupied"]],
                                        atol=ATOL, rtol=RTOL))
            # 空 (组,特征)：输出零且无效，运行统计保留旧值。
            self.assertFalse(valid[self.groups == 2, 4].any())
            self.assertTrue((y[self.groups == 2, 4] == 0).all())
            snap = store.snapshot()
            self.assertEqual(snap["running_mean"][2, 4], 998.0)
            self.assertEqual(snap["running_var"][2, 4], 1.0)
            step.close()

    def test_zero_share_worker_equals_zero_dy(self):
        with tempfile.TemporaryDirectory() as tmp:
            step, store, result, y, valid, dx, bounds = self._run(
                tmp, zero_workers=(2,)
            )
            x_list = [self.x[bounds[w]:bounds[w + 1]] for w in range(4)]
            m_list = [self.mask[bounds[w]:bounds[w + 1]] for w in range(4)]
            g_list = [self.groups[bounds[w]:bounds[w + 1]] for w in range(4)]
            d_list = [self.dy[bounds[w]:bounds[w + 1]] for w in range(4)]
            ref = dense_reference(
                x_list, m_list, g_list, d_list,
                self.gamma.astype(np.float64), self.beta.astype(np.float64),
                0.002, zero_workers=(2,),
            )
            self.assertTrue(np.allclose(dx[valid.astype(bool)],
                                        ref["dx"][valid.astype(bool)],
                                        atol=ATOL, rtol=RTOL))
            self.assertTrue(np.allclose(result.dgamma, ref["dgamma"],
                                        atol=ATOL, rtol=RTOL))
            # 零份额：参数梯度等于其余工作进程贡献之和；dx 仍含全局耦合项。
            nonzero_dgamma = sum(
                (self.dy[bounds[w]:bounds[w + 1]]
                 * np.where(self.mask[bounds[w]:bounds[w + 1]].astype(bool),
                            ref["xhat"][bounds[w]:bounds[w + 1]], 0.0)
                 ).sum(axis=0)
                for w in range(4) if w != 2
            )
            self.assertTrue(np.allclose(result.dgamma, nonzero_dgamma,
                                        atol=ATOL, rtol=RTOL))
            # 零份额 worker 的局部项为零：其 dx 只由全局耦合项构成，一般非零。
            self.assertTrue(np.count_nonzero(result.dx[2]) > 0)
            step.close()

    def test_running_stats_update_and_idempotent_recommit(self):
        with tempfile.TemporaryDirectory() as tmp:
            step, store, result, *_ = self._run(tmp)
            old = InferenceStore(
                np.full((self.groups_n, self.feats), 998.0),
                np.ones((self.groups_n, self.feats)),
            ).snapshot()
            exp_mean, exp_var = running_update(
                old["running_mean"].astype(np.float64),
                old["running_var"].astype(np.float64),
                result.step_mean, result.step_var, result.occupied, 0.9,
            )
            snap = store.snapshot()
            self.assertTrue(np.allclose(snap["running_mean"], exp_mean,
                                        atol=1e-6, rtol=1e-6))
            self.assertTrue(np.allclose(snap["running_var"], exp_var,
                                        atol=1e-6, rtol=1e-6))
            before = (snap["running_mean"].copy(), snap["running_var"].copy())
            again = step.commit()
            self.assertTrue(again.repeated)
            after = store.snapshot()
            self.assertTrue(np.array_equal(before[0], after["running_mean"]))
            self.assertTrue(np.array_equal(before[1], after["running_var"]))
            step.close()

    def test_rebucket_order_and_reconnect_invariant(self):
        with tempfile.TemporaryDirectory() as tmp:
            def run(workers, order, resubmit=False):
                bounds = np.linspace(0, self.rows, workers + 1, dtype=int)
                shards = [
                    Shard(w, self.x[bounds[w]:bounds[w + 1]],
                          self.mask[bounds[w]:bounds[w + 1]],
                          self.groups[bounds[w]:bounds[w + 1]])
                    for w in range(workers)
                ]
                step, store = make_step(Path(tmp) / f"r{workers}", shards,
                                        self.groups_n, self.gamma, self.beta)
                claims = {w: step.claim_forward(w) for w in order}
                for w in order:
                    lo, hi = bounds[w], bounds[w + 1]
                    step.submit_adjoint(claims[w], dy=self.dy[lo:hi])
                    if resubmit:  # 模拟断线重连：同版本幂等重交
                        step.submit_adjoint(claims[w], dy=self.dy[lo:hi])
                result = step.commit()
                y = np.concatenate([claims[w].y for w in range(workers)])
                dx = np.concatenate([result.dx[w] for w in range(workers)])
                v = np.concatenate([claims[w].valid for w in range(workers)])
                step.close()
                return y, dx, v, result
            y1, dx1, v1, r1 = run(4, [0, 1, 2, 3])
            y2, dx2, v2, r2 = run(3, [2, 0, 1], resubmit=True)
            self.assertTrue(np.array_equal(v1, v2))
            self.assertTrue(np.allclose(y1, y2, atol=ATOL, rtol=RTOL))
            self.assertTrue(np.allclose(dx1, dx2, atol=ATOL, rtol=RTOL))
            self.assertTrue(np.allclose(r1.dgamma, r2.dgamma,
                                        atol=ATOL, rtol=RTOL))
            self.assertTrue(np.allclose(r1.dbeta, r2.dbeta,
                                        atol=ATOL, rtol=RTOL))


class MaskAndInputTests(unittest.TestCase):
    def test_masked_nan_does_not_pollute(self):
        rng = np.random.default_rng(7)
        rows, feats, g = 61, 4, 2
        x = rng.normal(1000, 1.1, (rows, feats)).astype(np.float16)
        mask = np.ones((rows, feats), np.uint8)
        mask[::3, 0] = 0
        mask[:, 3] = 0
        x = np.where(mask.astype(bool), x, np.nan).astype(np.float16)
        groups = np.arange(rows) % g
        gamma = np.ones(feats, np.float32)
        beta = np.zeros(feats, np.float32)
        dy = rng.normal(size=(rows, feats)).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            shards = [Shard(0, x, mask, groups)]
            step, _ = make_step(tmp, shards, g, gamma, beta)
            claim = step.claim_forward(0)
            self.assertFalse(np.isnan(claim.y).any())
            step.submit_adjoint(claim, dy=dy)
            result = step.commit()
            self.assertFalse(np.isnan(result.dx[0]).any())
            # 与手工屏蔽 NaN 的稠密结果一致。
            ref = dense_reference([x], [mask], [groups], [dy],
                                  gamma.astype(np.float64),
                                  beta.astype(np.float64), 0.002)
            self.assertTrue(np.allclose(claim.y[mask.astype(bool)],
                                        ref["y"][mask.astype(bool)],
                                        atol=ATOL, rtol=RTOL))
            step.close()

    def test_unmasked_nonfinite_rejected(self):
        x = np.ones((8, 3), np.float16)
        x[2, 1] = np.nan
        mask = np.ones((8, 3), np.uint8)
        groups = np.zeros(8, np.int64)
        with tempfile.TemporaryDirectory() as tmp:
            step, _ = make_step(tmp, [Shard(0, x, mask, groups)], 1,
                                np.ones(3, np.float32), np.zeros(3, np.float32))
            with self.assertRaises(InvalidInput):
                step.claim_forward(0)
            # 异常路径不得泄漏活动工作区。
            self.assertEqual(step.ledger.current_bytes, 0)
            step.close()

    def test_bad_adjoint_releases_workspace(self):
        rng = np.random.default_rng(8)
        x = rng.normal(1000, 1, (10, 3)).astype(np.float16)
        mask = np.ones((10, 3), np.uint8)
        groups = np.zeros(10, np.int64)
        dy = rng.normal(size=(10, 3)).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            step, _ = make_step(tmp, [Shard(0, x, mask, groups)], 1,
                                np.ones(3, np.float32), np.zeros(3, np.float32))
            claim = step.claim_forward(0)
            resident_after_forward = step.ledger.current_bytes
            bad_dy = dy.copy()
            bad_dy[4, 2] = np.inf  # 未屏蔽的无穷值
            with self.assertRaises(InvalidInput):
                step.submit_adjoint(claim, dy=bad_dy)
            # 伴随失败不得在统计张量之外泄漏活动工作区。
            self.assertEqual(step.ledger.current_bytes, resident_after_forward)
            # 修正后仍可正常提交与接受。
            step.submit_adjoint(claim, dy=dy)
            result = step.commit()
            self.assertTrue(result.accepted)
            step.close()

    def test_single_sample_group_normalizes(self):
        x = np.array([[5.0], [9.0]], np.float16)
        mask = np.ones((2, 1), np.uint8)
        groups = np.array([0, 1], np.int64)
        with tempfile.TemporaryDirectory() as tmp:
            step, _ = make_step(tmp, [Shard(0, x, mask, groups)], 2,
                                np.ones(1, np.float32),
                                np.zeros(1, np.float32), epsilon=0.002)
            claim = step.claim_forward(0)
            # 单样本：mean=x, var=0，y = 0 + beta = 0
            self.assertTrue(np.allclose(claim.y, 0.0, atol=1e-7))
            step.close()


class TokenAndCommitTests(unittest.TestCase):
    def _build(self, tmp):
        rng = np.random.default_rng(1)
        x = rng.normal(1000, 1, (12, 3)).astype(np.float16)
        mask = np.ones((12, 3), np.uint8)
        groups = np.array([0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1], np.int64)
        gamma, beta = np.ones(3, np.float32), np.zeros(3, np.float32)
        dy = rng.normal(size=(12, 3)).astype(np.float32)
        shards = [
            Shard(0, x[:6], mask[:6], groups[:6]),
            Shard(1, x[6:], mask[6:], groups[6:]),
        ]
        (step, store) = make_step(Path(tmp) / "s", shards, 2, gamma, beta)
        return step, store, x, mask, groups, dy, gamma, beta

    def test_stale_token_blocks_old_adjoint_and_reclaim(self):
        with tempfile.TemporaryDirectory() as tmp:
            step, store, x, mask, groups, dy, gamma, beta = self._build(tmp)
            c0 = step.claim_forward(0)
            c1 = step.claim_forward(1)
            step.submit_adjoint(c0, dy=dy[:6])
            # worker1 换新版本。
            revised_x = (x[6:] + 0.5).astype(np.float16)
            step.replace_shard(1, 1, revised_x, mask[6:], groups[6:], "revised")
            self.assertTrue(c0.stale and c1.stale)
            # 旧伴随不能与新统计拼接。
            with self.assertRaises(StaleToken) as ctx:
                step.submit_adjoint(c1, dy=dy[6:])
            hint = ctx.exception.reclamation_hint()
            self.assertEqual(hint["worker"], 1)
            self.assertEqual(hint["current_revision"], 1)
            # 接受前推理端仍读初始统计。
            snap = store.snapshot()
            self.assertIsNone(snap["step"])
            self.assertTrue((snap["running_mean"] == 998.0).all())
            # 重新领取并提交当前版本。
            n0 = step.claim_forward(0)
            n1 = step.claim_forward(1)
            self.assertFalse(n0.stale or n1.stale)
            step.submit_adjoint(n0, dy=dy[:6])
            step.submit_adjoint(n1, dy=dy[6:])
            result = step.commit()
            self.assertEqual(result.version_label, "revised")
            self.assertEqual(store.snapshot()["version"], "revised")
            step.close()

    def test_commit_blocked_until_all_adjoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            step, store, x, mask, groups, dy, *_ = self._build(tmp)
            c0 = step.claim_forward(0)
            c1 = step.claim_forward(1)
            step.submit_adjoint(c0, dy=dy[:6])
            with self.assertRaises(BlockedCommit) as ctx:
                step.commit()
            self.assertTrue(any("worker1" in r for r in ctx.exception.reasons))
            # 阻止交割后推理统计不变。
            self.assertIsNone(store.snapshot()["step"])
            step.submit_adjoint(c1, dy=dy[6:])
            result = step.commit()
            self.assertTrue(result.accepted)
            step.close()

    def test_unsubmitted_is_not_zero_share(self):
        with tempfile.TemporaryDirectory() as tmp:
            step, _, _, _, _, dy, *_ = self._build(tmp)
            c0 = step.claim_forward(0)
            c1 = step.claim_forward(1)
            step.submit_adjoint(c0, zero=True)
            with self.assertRaises(BlockedCommit):
                step.commit()
            step.submit_adjoint(c1, zero=True)
            result = step.commit()
            self.assertTrue((result.dx[0] == 0).all())
            self.assertTrue((result.dx[1] == 0).all())
            self.assertTrue((result.dgamma == 0).all())
            self.assertTrue((result.dbeta == 0).all())
            step.close()

    def test_forward_claim_required_before_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            step, _, _, _, _, dy, *_ = self._build(tmp)
            c0 = step.claim_forward(0)
            step.submit_adjoint(c0, dy=dy[:6])
            with self.assertRaises(BlockedCommit) as ctx:
                step.commit()
            self.assertTrue(any("前向" in r for r in ctx.exception.reasons))
            step.close()

    def test_zero_output_distinguishable_from_no_observation(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 构造真实归一化结果恰为零的样本（x 恰等于组均值）。
            x = np.array([[2.0, 7.0], [2.0, 8.0]], np.float16)
            mask = np.ones((2, 2), np.uint8)
            mask[1, 1] = 0
            x = np.where(mask.astype(bool), x, np.nan).astype(np.float16)
            groups = np.zeros(2, np.int64)
            step, _ = make_step(tmp, [Shard(0, x, mask, groups)], 1,
                                np.ones(2, np.float32), np.zeros(2, np.float32))
            claim = step.claim_forward(0)
            # 特征 0 两个观测相等 => 真实零结果，但有效标识为 1。
            self.assertTrue(np.allclose(claim.y[:, 0], 0.0))
            self.assertTrue((claim.valid[:, 0] == 1).all())
            # 无观测位置：数值也是零，但标识为 0。
            self.assertEqual(claim.y[1, 1], 0.0)
            self.assertEqual(claim.valid[1, 1], 0)
            step.close()


class WorkspaceTests(unittest.TestCase):
    def test_ledger_rejects_oversize_tile(self):
        ledger = MemoryLedger(1024)
        ledger.tile((10, 10), np.float64)  # 800 字节
        with self.assertRaises(MemoryError):
            ledger.tile((10, 10), np.float64)  # 再 800 超限
        self.assertEqual(ledger.peak_bytes, 800)

    def test_spool_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            spool = Spool(Path(tmp) / "sp", 1000)
            spool.allocate("a", (10, 10), np.float32)  # 400
            with self.assertRaises(MemoryError):
                spool.allocate("b", (10, 20), np.float32)  # 800 超限
            spool.cleanup()
            self.assertFalse((Path(tmp) / "sp").exists())

    def test_small_workspace_budget_respected(self):
        rng = np.random.default_rng(3)
        x = rng.normal(1000, 1, (36, 4)).astype(np.float16)
        mask = np.ones((36, 4), np.uint8)
        mask[:, 3] = 0
        groups = np.arange(36) % 2
        dy = rng.normal(size=(36, 4)).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            # 与 request.json 的小资料工作区一致：2560 字节。
            step, _ = make_step(tmp, [Shard(0, x, mask, groups)], 2,
                                np.ones(4, np.float32), np.zeros(4, np.float32),
                                workspace=2560)
            claim = step.claim_forward(0)
            step.submit_adjoint(claim, dy=dy)
            step.commit()
            self.assertLessEqual(step.ledger.peak_bytes, 2560)
            step.close()

    def test_spool_fallback_when_no_output_dir(self):
        rng = np.random.default_rng(11)
        x = rng.normal(1000, 1, (24, 3)).astype(np.float16)
        mask = np.ones((24, 3), np.uint8)
        groups = np.arange(24) % 2
        dy = rng.normal(size=(24, 3)).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            # 调用者不提供结果目录：结果走受限外存，且 close 后清空。
            step, _ = make_step(tmp, [Shard(0, x, mask, groups)], 2,
                                np.ones(3, np.float32), np.zeros(3, np.float32),
                                output_dir=False, spool=4 << 20)
            claim = step.claim_forward(0)
            step.submit_adjoint(claim, dy=dy)
            result = step.commit()
            self.assertTrue(step.spool.total_bytes > 0)
            self.assertEqual(claim.y.dtype, np.float32)
            self.assertTrue(result.dx[0].shape == x.shape)
            spool_path = step.spool.root
            self.assertTrue(spool_path.exists())
            step.close()
            self.assertFalse(spool_path.exists())

    def test_reclaimed_claim_renders_current_version(self):
        rng = np.random.default_rng(5)
        x = rng.normal(1000, 1, (10, 2)).astype(np.float16)
        mask = np.ones((10, 2), np.uint8)
        groups = np.zeros(10, np.int64)
        dy = rng.normal(size=(10, 2)).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            step, _ = make_step(tmp, [Shard(0, x, mask, groups)], 1,
                                np.ones(2, np.float32), np.zeros(2, np.float32))
            old = step.claim_forward(0)
            step.replace_shard(0, 1, (x + 2.0).astype(np.float16), mask,
                               groups, "revised")
            self.assertTrue(old.stale)
            with self.assertRaises(StaleToken):
                step.submit_adjoint(old, dy=dy)
            new = step.claim_forward(0)
            self.assertFalse(new.stale)
            step.submit_adjoint(new, dy=dy)
            result = step.commit()
            self.assertEqual(result.version_label, "revised")
            step.close()

    def test_tiny_uneven_shards_stay_in_budget(self):
        rng = np.random.default_rng(9)
        # 极不均分片：一个大分片 + 两个单行列，特征较多，预算很紧。
        x = rng.normal(1000, 1, (50, 6)).astype(np.float16)
        mask = np.ones((50, 6), np.uint8)
        groups = np.arange(50) % 2
        dy = rng.normal(size=(50, 6)).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            shards = [
                Shard(0, x[:48], mask[:48], groups[:48]),
                Shard(1, x[48:49], mask[48:49], groups[48:49]),
                Shard(2, x[49:], mask[49:], groups[49:]),
            ]
            step, _ = make_step(tmp, shards, 2,
                                np.ones(6, np.float32), np.zeros(6, np.float32),
                                workspace=2048)
            claims = {w: step.claim_forward(w) for w in range(3)}
            bounds = [(0, 48), (48, 49), (49, 50)]
            for w, shard in enumerate(shards):
                lo, hi = bounds[w]
                step.submit_adjoint(claims[w], dy=dy[lo:hi])
            result = step.commit()
            self.assertLessEqual(step.ledger.peak_bytes, 2048)
            self.assertTrue(all(result.dx[w].shape[0] == shards[w].x.shape[0]
                                for w in range(3)))
            step.close()

    def test_spool_reclaimed_on_resubmit_and_replace(self):
        rng = np.random.default_rng(13)
        x = rng.normal(1000, 1, (16, 3)).astype(np.float16)
        mask = np.ones((16, 3), np.uint8)
        groups = np.zeros(16, np.int64)
        dy = rng.normal(size=(16, 3)).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            # 预算故意收紧：若旧落盘不回收，重交/替换会超预算。
            step, _ = make_step(tmp, [Shard(0, x, mask, groups)], 1,
                                np.ones(3, np.float32), np.zeros(3, np.float32),
                                output_dir=False, spool=4096)
            claim = step.claim_forward(0)
            used_after_claim = step.spool.total_bytes
            step.submit_adjoint(claim, dy=dy)
            step.submit_adjoint(claim, dy=dy)  # 幂等重接
            # 重交后外存占用不应翻倍。
            self.assertLessEqual(step.spool.total_bytes,
                                 used_after_claim + x.nbytes + dy.nbytes)
            step.replace_shard(0, 1, (x + 1).astype(np.float16), mask,
                               groups, "revised")
            # 旧版本 spool 已回收，新版本仍可重新物化。
            new_claim = step.claim_forward(0)
            self.assertFalse(new_claim.stale)
            step.close()
            self.assertEqual(step.spool.total_bytes, 0)

    def test_outputs_at_least_32bit(self):
        x = np.ones((4, 2), np.float16)
        mask = np.ones((4, 2), np.uint8)
        groups = np.zeros(4, np.int64)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(InvalidInput):
                make_step(tmp, [Shard(0, x, mask, groups)], 1,
                          np.ones(2, np.float32), np.zeros(2, np.float32),
                          out_dtype=np.float16)


if __name__ == "__main__":
    unittest.main()
