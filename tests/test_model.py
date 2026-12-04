"""Unit tests for Expert (pure-KV and hybrid GDN), PantheonMoE, bundle I/O, and PantheonSupervisor."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from pantheon import Expert, ExpertConfig, PantheonMoE, PantheonSupervisor, StepTelemetry


class TestModel(unittest.TestCase):
    def test_expert_pure_kv_and_hybrid(self):
        for gdn_dim in (0, 72):
            cfg = ExpertConfig(d_model=64, gdn_dim=gdn_dim, bottleneck=16, hidden=24, use_gru=True)
            exp = Expert(cfg).eval()
            h_t = torch.randn(2, 10, 64)
            h_t0 = torch.randn(2, 10, 64)
            st = torch.randn(2, 10, gdn_dim) if gdn_dim > 0 else None
            sc = torch.randn(2, 10, 6)
            pl, dl, ns = exp(h_t, h_t0, st, sc)
            self.assertEqual(tuple(pl.shape), (2, 10))
            self.assertEqual(tuple(dl.shape), (2, 10, 3))
            self.assertEqual(tuple(ns.shape), (1, 2, 24))

            # Single-step (B, d) call
            pl1, dl1, _ = exp(h_t[:, -1], h_t0[:, -1], st[:, -1] if st is not None else None, sc[:, -1])
            self.assertEqual(tuple(pl1.shape), (2,))
            self.assertEqual(tuple(dl1.shape), (2, 3))

    def test_pantheon_moe_bundle_roundtrip(self):
        olympus = Expert(ExpertConfig(d_model=32, gdn_dim=8, bottleneck=8, hidden=12))
        specs = {
            g: Expert(ExpertConfig(d_model=32, gdn_dim=8, bottleneck=4, hidden=8))
            for g in ("apollo", "artemis", "athena")
        }
        pan = PantheonMoE(specs, top_k=2, shared_expert=olympus, residual_scale=0.15).eval()

        h = torch.randn(1, 5, 32)
        h0 = torch.randn(1, 5, 32)
        st = torch.randn(1, 5, 8)
        sc = torch.randn(1, 5, 6)
        anc = torch.randn(1, 32)

        with torch.no_grad():
            pl1, dl1, _, w1 = pan(h, h0, st, sc, prompt_anchor=anc)
            self.assertEqual(int((w1[0] > 0).sum().item()), 2)
            self.assertAlmostEqual(float(w1[0].sum().item()), 1.0, places=5)

        with tempfile.TemporaryDirectory() as td:
            bdir = Path(td) / "strict_pre"
            pan.save_bundle(bdir, tag="strict_pre", extra_meta={"router_top1": 0.9})
            pan2 = PantheonMoE.load_bundle(bdir, device="cpu")
            with torch.no_grad():
                pl2, dl2, _, w2 = pan2(h, h0, st, sc, prompt_anchor=anc)
            self.assertTrue(torch.allclose(pl1, pl2, atol=1e-5))
            self.assertTrue(torch.allclose(dl1, dl2, atol=1e-5))
            self.assertTrue(torch.allclose(w1, w2, atol=1e-5))

    def test_supervisor_streak_and_reset(self):
        exp = Expert(ExpertConfig(d_model=16, gdn_dim=0, bottleneck=8, hidden=8))
        # Force high pull logit
        with torch.no_grad():
            exp.head_pull.weight.zero_()
            exp.head_pull.bias.fill_(5.0)
        sup = PantheonSupervisor(exp, threshold=0.9, min_consecutive=2, device="cpu")
        sup.reset(prompt_anchor=torch.randn(16))

        telem = StepTelemetry(anchor=torch.randn(1, 16), hidden=torch.randn(1, 16))
        empty = torch.empty(0)
        trig1, p1, _, _ = sup.step(text_so_far="a", new_piece="a", telem=telem, state_feat=empty, h_t0=None, tokens_since_t0=1)
        self.assertFalse(trig1)
        self.assertGreater(p1, 0.95)
        trig2, _, _, reason = sup.step(text_so_far="ab", new_piece="b", telem=telem, state_feat=empty, h_t0=None, tokens_since_t0=2)
        self.assertTrue(trig2)
        self.assertIn("pantheon:", reason)

        sup.on_rewind()
        trig3, _, _, _ = sup.step(text_so_far="a", new_piece="a", telem=telem, state_feat=empty, h_t0=None, tokens_since_t0=1)
        self.assertFalse(trig3)


if __name__ == "__main__":
    unittest.main()
