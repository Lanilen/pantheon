"""End-to-end synthetic training, calibration, and fast recalibration pipeline tests."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from pantheon import PantheonKit, PantheonMoE
from pantheon.boundaries import find_all_strict_contradictions, infer_rewind_depth
from pantheon.training import harvest_traces, recalibrate_bundle, train_pantheon_bundle
from pantheon.training.harvest import _has_repetition_stall, compute_adaptive_cap
from test_engine import _ScriptedBackend


def _make_synthetic_traces(domain_idx: int, n_traces: int, d_model: int, gdn_dim: int) -> list[dict]:
    g = torch.Generator().manual_seed(100 + domain_idx)
    traces = []
    anchor_base = torch.zeros(d_model)
    anchor_base[domain_idx * 4 : (domain_idx + 1) * 4] = 3.0

    for i in range(n_traces):
        L = 40
        bt_idx = 22
        h_t = torch.randn((L, d_model), generator=g) * 0.2
        h_t0 = torch.zeros((L, d_model))
        # Inject clear pre-backtrack and onset signal in hidden state
        h_t[bt_idx - 6 : bt_idx + 4, 0] += 3.0
        # Inject convergence signal right before think_close_idx=34
        h_t[26:34, 1] += 3.0

        sf = torch.randn((L, gdn_dim), generator=g) * 0.2 if gdn_dim > 0 else torch.empty((L, 0))
        sc = torch.randn((L, 6), generator=g) * 0.2
        label_onset = torch.zeros(L)
        label_onset[bt_idx - 1 : bt_idx + 4] = 1.0
        label_done = torch.zeros(L)
        label_done[26:34] = 1.0

        traces.append({
            "id": f"d{domain_idx}_{i}",
            "domain": f"dom_{domain_idx}",
            "think_closed": True,
            "think_close_idx": 34,
            "prompt_anchor": anchor_base + torch.randn(d_model, generator=g) * 0.1,
            "h_t": h_t,
            "h_t0": h_t0,
            "state_feat": sf,
            "scalar_feat": sc,
            "label_onset": label_onset,
            "label_done": label_done,
            "bt_tok_indices": [bt_idx],
        })
    return traces


class TestTrainingPipelines(unittest.TestCase):
    def test_train_and_recalibrate_pure_kv_and_hybrid(self):
        for gdn_dim in (0, 8):
            dom_traces = {
                "apollo": _make_synthetic_traces(0, 8, d_model=16, gdn_dim=gdn_dim),
                "artemis": _make_synthetic_traces(1, 8, d_model=16, gdn_dim=gdn_dim),
            }
            with tempfile.TemporaryDirectory() as td:
                summary = train_pantheon_bundle(
                    dom_traces,
                    td,
                    epochs_olympus=4,
                    epochs_spec=3,
                    epochs_done=4,
                    auto_calibrate=True,
                    device="cpu",
                )
                self.assertGreater(summary["targets"]["strict_pre"]["pantheon_all"]["auroc"], 0.85)
                self.assertGreater(summary["targets"]["onset"]["pantheon_all"]["auroc"], 0.85)
                self.assertGreater(summary["convergence"]["auroc"], 0.85)
                self.assertTrue((Path(td) / "strict_pre" / "bundle.json").exists())
                self.assertTrue((Path(td) / "convergence.safetensors").exists())

                pan = PantheonMoE.load_bundle(Path(td) / "strict_pre", device="cpu")
                stats = recalibrate_bundle(pan, dom_traces, target="label_strict_pre", epochs=2, device="cpu")
                self.assertLess(stats["adapted_params"], stats["total_params"])

    def test_harvest_traces_on_custom_backend(self):
        backend = _ScriptedBackend(d_model=32)
        items = [{"id": "ex0", "domain": "math", "prompt": "Solve 1+1"}]
        trs = harvest_traces(backend, items, max_new=64, min_tokens=8)
        self.assertEqual(len(trs), 1)
        tr = trs[0]
        self.assertTrue(tr["think_closed"])
        self.assertGreaterEqual(len(tr["bt_tok_indices"]), 1)
        self.assertEqual(tr["h_t"].shape[-1], 32)
        self.assertEqual(tr["state_feat"].shape[-1], 0)
        self.assertEqual(tr["scalar_feat"].shape[-1], 6)

    def test_adaptive_cap_stall_and_depth_supervision(self):
        # Adaptive cap derives from empirical p90 * multiplier, clamped to [min_cap, max_cap]
        self.assertEqual(compute_adaptive_cap([300, 400], min_cap=1024, max_cap=4096), 4096)
        self.assertEqual(compute_adaptive_cap([200, 300, 400, 500], min_cap=1024, max_cap=4096), 1024)
        self.assertEqual(compute_adaptive_cap([600, 900, 1200, 1500], min_cap=1024, max_cap=4096), 2820)

        # Exact repetition stall detector triggers on 32-token loop repeated 3+ times
        loop_unit = list(range(100, 132))
        self.assertFalse(_has_repetition_stall(list(range(200)), ngram=32, repeats=3))
        self.assertTrue(_has_repetition_stall(loop_unit * 4, ngram=32, repeats=3))

        # Strict contradiction ignores benign re-check and infers rewind depth back to contradicted unit
        txt = (
            "Step 1: Alice holds red ball 42.\n\n"
            "Step 2: Bob holds blue ball 99.\n\n"
            "Step 3: Let me double-check.\n\n"
            "Step 4: Wait, no, Alice holds red ball 42, not green!"
        )
        strict = find_all_strict_contradictions(txt)
        self.assertEqual(len(strict), 1)
        pieces = list(txt)
        starts = list(range(len(pieces)))
        c1 = txt.index("Step 2:")
        c2 = txt.index("Step 3:")
        c3 = txt.index("Step 4:")
        m = strict[0]
        depth = infer_rewind_depth(
            txt,
            m,
            m.char_start,
            starts,
            [(0, "prompt_end"), (c1, "paragraph"), (c2, "paragraph"), (c3, "paragraph")],
            min_rewind_tokens=8,
        )
        self.assertEqual(depth, 2)

        # End-to-end training with depth labels + unclosed negatives + quantile round-trip in PantheonKit
        dom_traces = {
            "apollo": _make_synthetic_traces(0, 8, d_model=16, gdn_dim=0),
            "hera": _make_synthetic_traces(1, 8, d_model=16, gdn_dim=0),
        }
        for name, dom_d, think_len in (("apollo", 2, 320), ("hera", 0, 180)):
            for i, tr in enumerate(dom_traces[name]):
                L = tr["h_t"].shape[0]
                tr["min_unit_tokens"] = 16
                tr["strict_bt_tok_indices"] = list(tr["bt_tok_indices"])
                yd = torch.full((L,), -100, dtype=torch.long)
                yd[16:22] = dom_d
                tr["label_depth"] = yd
                tr["h_t"][16:22, 2 + dom_d] += 3.0
                if i in (0, 7):
                    # Unclosed negative traces in both val (i=0) and train (i=7) for AthenaDone
                    tr["think_closed"] = False
                    tr["think_close_idx"] = None
                    tr["label_done"] = torch.zeros(L)
                    tr["h_t"] = torch.cat([tr["h_t"], tr["h_t"]], dim=0)
                    tr["h_t0"] = torch.cat([tr["h_t0"], tr["h_t0"]], dim=0)
                    tr["state_feat"] = torch.cat([tr["state_feat"], tr["state_feat"]], dim=0)
                    tr["scalar_feat"] = torch.cat([tr["scalar_feat"], tr["scalar_feat"]], dim=0)
                    tr["label_onset"] = torch.cat([tr["label_onset"], torch.zeros(L)], dim=0)
                    tr["label_done"] = torch.zeros(2 * L)
                    tr["label_depth"] = torch.cat([tr["label_depth"], torch.full((L,), -100, dtype=torch.long)], dim=0)
                else:
                    tr["think_close_idx"] = think_len

        with tempfile.TemporaryDirectory() as td:
            summary = train_pantheon_bundle(
                dom_traces,
                td,
                epochs_olympus=6,
                epochs_spec=3,
                epochs_done=4,
                device="cpu",
            )
            self.assertTrue(summary["targets"]["strict_pre"]["has_trained_depth"])
            self.assertGreater(summary["targets"]["strict_pre"]["pantheon_all"]["depth_acc"], 0.8)
            self.assertGreater(summary["convergence"]["train_unclosed_neg"], 0)
            kit = PantheonKit.load(td, device="cpu")
            self.assertTrue(kit.has_trained_depth)
            self.assertEqual(kit.min_unit_tokens, 16)
            floors = kit.domain_min_think_for_effort("medium")
            self.assertGreater(floors["apollo"], floors["hera"])


if __name__ == "__main__":
    unittest.main()
