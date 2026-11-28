"""长资料受限工作区流程与交换记录端到端测试。"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.reference import dense_reference, running_update
from trnorm.replay import (
    replay_small,
    run_long,
    synthesize_long_mask,
)

SAMPLES = ROOT / "samples"
METADATA = None


def metadata():
    global METADATA
    if METADATA is None:
        import json
        METADATA = json.loads((SAMPLES / "request.json").read_text("utf-8"))
    return METADATA


class LongProfileTests(unittest.TestCase):
    def test_long_matches_dense_reference_within_tolerance(self):
        md = metadata()
        profile = md["long_profile"]
        x = np.load(SAMPLES / "long_x.npy", mmap_mode="r")
        dy = np.load(SAMPLES / "long_dy.npy", mmap_mode="r")
        rows, feats = x.shape
        mask = synthesize_long_mask(
            rows, feats, profile["masked_feature"], profile["mask_row_modulus"]
        )
        with tempfile.TemporaryDirectory() as tmp:
            result, snap, peak, spans = run_long(
                md, SAMPLES, Path(tmp) / "out", Path(tmp) / "spool"
            )
            # 预算硬约束。
            self.assertLessEqual(peak, profile["workspace"])
            # 分块拼接的前向输出与稠密参考逐元素比对。
            groups_global = (np.arange(rows) % profile["groups"]).astype(np.int64)
            gamma = np.ones(feats, np.float64)
            beta = np.zeros(feats, np.float64)
            x_list, m_list, g_list, d_list = [], [], [], []
            for w, (lo, hi) in enumerate(spans):
                x_list.append(x[lo:hi])
                m_list.append(mask[lo:hi])
                g_list.append(groups_global[lo:hi])
                d_list.append(dy[lo:hi])
            ref = dense_reference(x_list, m_list, g_list, d_list,
                                  gamma, beta, md["epsilon"])
            y_full = np.zeros((rows, feats), np.float32)
            dx_full = np.zeros((rows, feats), np.float32)
            valid_full = np.zeros((rows, feats), np.uint8)
            for w, (lo, hi) in enumerate(spans):
                base = Path(tmp) / "out"
                y_full[lo:hi] = np.load(
                    base / f"forward_y_v0_w{w}.npy", mmap_mode="r"
                )
                dx_full[lo:hi] = np.load(
                    base / f"grad_dx_v0_w{w}.npy", mmap_mode="r"
                )
                valid_full[lo:hi] = np.load(
                    base / f"forward_valid_v0_w{w}.npy", mmap_mode="r"
                )
            self.assertTrue(np.array_equal(valid_full, ref["valid"]))
            atol, rtol = 5e-5, 8e-5
            self.assertTrue(
                np.allclose(y_full[ref["valid"]], ref["y"][ref["valid"]],
                            atol=atol, rtol=rtol)
            )
            self.assertTrue(
                np.allclose(dx_full[ref["valid"]], ref["dx"][ref["valid"]],
                            atol=atol, rtol=rtol)
            )
            self.assertTrue(np.allclose(result.dgamma, ref["dgamma"],
                                        atol=atol, rtol=rtol))
            self.assertTrue(np.allclose(result.dbeta, ref["dbeta"],
                                        atol=atol, rtol=rtol))
            # 被整列屏蔽的特征 23：所有组均为空，运行统计保留 998/1。
            self.assertTrue((~result.occupied[:, 23]).all())
            self.assertTrue((snap["running_mean"][:, 23] == 998.0).all())
            self.assertTrue((snap["running_var"][:, 23] == 1.0).all())
            # 运行统计更新公式核对。
            exp_mean, exp_var = running_update(
                np.full_like(snap["running_mean"], 998.0, dtype=np.float64),
                np.ones_like(snap["running_var"], dtype=np.float64),
                result.step_mean, result.step_var, result.occupied,
                md["old_weight"],
            )
            self.assertTrue(np.allclose(snap["running_mean"], exp_mean,
                                        atol=1e-6, rtol=1e-6))
            self.assertTrue(np.allclose(snap["running_var"], exp_var,
                                        atol=1e-6, rtol=1e-6))
            # fp16 输入未被常驻复制：协调器峰值远小于输入字节数。
            self.assertLess(peak, x.nbytes)

    def test_rebucket_and_order_invariant(self):
        md = metadata()
        with tempfile.TemporaryDirectory() as tmp:
            r1, s1, _, spans1 = run_long(
                md, SAMPLES, Path(tmp) / "a", Path(tmp) / "sp1"
            )
            r2, s2, _, spans2 = run_long(
                md, SAMPLES, Path(tmp) / "b", Path(tmp) / "sp2",
                alternate_buckets=True, adjoint_order=[2, 0, 1],
            )
            self.assertNotEqual(spans1, spans2)
            atol, rtol = 5e-5, 8e-5
            self.assertTrue(np.allclose(r1.dgamma, r2.dgamma,
                                        atol=atol, rtol=rtol))
            self.assertTrue(np.allclose(r1.dbeta, r2.dbeta,
                                        atol=atol, rtol=rtol))
            self.assertTrue(np.allclose(s1["running_mean"], s2["running_mean"]))
            self.assertTrue(np.allclose(s1["running_var"], s2["running_var"]))

            def collect(base, kind, spans, shape):
                full = np.zeros(shape, np.float32)
                for w, (lo, hi) in enumerate(spans):
                    full[lo:hi] = np.load(
                        base / f"{kind}_v0_w{w}.npy", mmap_mode="r"
                    )
                return full
            shape = (40000, 24)
            y1 = collect(Path(tmp) / "a", "forward_y", spans1, shape)
            y2 = collect(Path(tmp) / "b", "forward_y", spans2, shape)
            dx1 = collect(Path(tmp) / "a", "grad_dx", spans1, shape)
            dx2 = collect(Path(tmp) / "b", "grad_dx", spans2, shape)
            self.assertTrue(np.allclose(y1, y2, atol=atol, rtol=rtol))
            self.assertTrue(np.allclose(dx1, dx2, atol=atol, rtol=rtol))


class SmallReplayTests(unittest.TestCase):
    def test_event_trace_semantics(self):
        md = metadata()
        with tempfile.TemporaryDirectory() as tmp:
            trace, store = replay_small(
                md, SAMPLES, Path(tmp) / "out", Path(tmp) / "spool"
            )
            commits = [e for e in trace if e["op"] == "commit"]
            self.assertEqual(commits[0]["status"], "blocked")
            self.assertTrue(any("worker1" in r for r in commits[0]["reasons"]))
            self.assertEqual(commits[1]["status"], "accepted")
            self.assertEqual(commits[1]["version"], "revised")
            # 替换事件使两张初始前向令牌失效。
            replace = next(e for e in trace if e["op"] == "replace")
            self.assertEqual(len(replace["invalidated_tokens"]), 2)
            # 旧版本伴随被拒并带重新领取提示。
            stale = next(e for e in trace
                         if e["op"] == "adjoint" and e.get("status") == "stale_token")
            self.assertEqual(stale["reclaim"]["action"], "claim_forward")
            # 接受前的推理快照仍是初始统计。
            first_infer = next(e for e in trace if e["op"] == "infer")
            self.assertIsNone(first_infer["step"])
            # 接受后推理端可见 revised，且空组特征 3 保留初始统计。
            last_infer = [e for e in trace if e["op"] == "infer"][-1]
            self.assertEqual(last_infer["version"], "revised")
            self.assertTrue(all(row[3] == 998.0 for row in last_infer["mean"]))
            self.assertTrue(all(row[3] == 1.0 for row in last_infer["var"]))

    def test_small_numerics_match_reference(self):
        md = metadata()
        x = np.load(SAMPLES / "x.npy")
        mask = np.load(SAMPLES / "mask.npy")
        dy = np.load(SAMPLES / "dy.npy")
        revised = np.load(SAMPLES / "revised.npy")
        mask_revised = np.load(SAMPLES / "mask_revised.npy")
        gamma = np.load(SAMPLES / "gamma.npy")
        beta = np.load(SAMPLES / "beta.npy")
        groups = np.asarray(md["group_ids"])
        with tempfile.TemporaryDirectory() as tmp:
            trace, _ = replay_small(
                md, SAMPLES, Path(tmp) / "out", Path(tmp) / "spool"
            )
            # 接受版本下 worker2 使用 revised；构造同版本稠密参考。
            x_pieces = [x[0], x[1], revised]
            m_pieces = [mask[0], mask[1], mask_revised]
            g_pieces = [groups[0], groups[1], groups[2]]
            d_pieces = [dy[0], dy[1], np.zeros_like(dy[2])]  # worker2 零份额
            ref = dense_reference(
                x_pieces, m_pieces, g_pieces, d_pieces,
                gamma.astype(np.float64), beta.astype(np.float64),
                md["epsilon"], zero_workers=(2,),
            )
            out = Path(tmp) / "out"
            y_full = np.concatenate([
                np.load(out / f"forward_y_v1_w{w}.npy") for w in range(3)
            ])
            dx_full = np.concatenate([
                np.load(out / f"grad_dx_v1_w{w}.npy") for w in range(3)
            ])
            valid_full = np.concatenate([
                np.load(out / f"forward_valid_v1_w{w}.npy") for w in range(3)
            ])
            self.assertTrue(np.array_equal(valid_full, ref["valid"]))
            self.assertTrue(np.allclose(y_full[ref["valid"]],
                                        ref["y"][ref["valid"]],
                                        atol=5e-5, rtol=8e-5))
            self.assertTrue(np.allclose(dx_full[ref["valid"]],
                                        ref["dx"][ref["valid"]],
                                        atol=5e-5, rtol=8e-5))


if __name__ == "__main__":
    unittest.main()
