"""End-to-end synthetic training, calibration, and fast recalibration pipeline tests."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from pantheon import PantheonMoE
from pantheon.training import harvest_traces, recalibrate_bundle, train_pantheon_bundle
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


if __name__ == "__main__":
    unittest.main()
