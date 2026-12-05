"""Unit tests for pure-KV and hybrid KV+GDN cache snapshot, exact rewind, carryover, and GDNHeadGates."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from pantheon.cache import (
    apply_gdn_carryover,
    cache_seq_len,
    gdn_state_features,
    restore_cache,
    snapshot_cache,
)
from pantheon.gdn_gates import GDNHeadGates


class _DummyKVLayer:
    def __init__(self, seq_len: int):
        self.is_initialized = True
        self.keys = torch.randn(1, 2, seq_len, 8)
        self.values = torch.randn(1, 2, seq_len, 8)


class _DummyLinearLayer:
    def __init__(self, n_heads: int = 4, d: int = 8):
        self.number_of_states = 1
        self.conv_states = {0: torch.randn(1, 16, 4)}
        self.recurrent_states = {0: torch.randn(1, n_heads, d, d)}
        self.is_conv_states_initialized = {0: True}
        self.is_recurrent_states_initialized = {0: True}
        self.has_previous_state = {0: True}


class _DummyCache:
    def __init__(self, layers):
        self.layers = layers


class TestCacheAndGates(unittest.TestCase):
    def test_pure_kv_snapshot_restore_and_features(self):
        cache = _DummyCache([_DummyKVLayer(10), _DummyKVLayer(10)])
        self.assertEqual(cache_seq_len(cache), 10)
        snap = snapshot_cache(cache)
        self.assertEqual(snap.seq_len, 10)
        self.assertEqual(snap.n_bytes(), 0)

        # Simulate advancing KV to length 16
        for l in cache.layers:
            l.keys = torch.cat([l.keys, torch.randn(1, 2, 6, 8)], dim=-2)
            l.values = torch.cat([l.values, torch.randn(1, 2, 6, 8)], dim=-2)
        self.assertEqual(cache_seq_len(cache), 16)

        restore_cache(cache, snap)
        self.assertEqual(cache_seq_len(cache), 10)

        feat, prev = gdn_state_features(cache, ref_t0=snap)
        self.assertEqual(feat.numel(), 0)
        self.assertEqual(prev, {})

    def test_hybrid_gdn_carryover_and_per_head_gates(self):
        cache = _DummyCache([_DummyLinearLayer(4, 8), _DummyKVLayer(10), _DummyLinearLayer(4, 8)])
        snap_t0 = snapshot_cache(cache, store_device="cpu")
        s0_orig = cache.layers[0].recurrent_states[0].clone()

        # Advance KV and mutate recurrent states
        cache.layers[1].keys = torch.cat([cache.layers[1].keys, torch.randn(1, 2, 5, 8)], dim=-2)
        cache.layers[1].values = torch.cat([cache.layers[1].values, torch.randn(1, 2, 5, 8)], dim=-2)
        cache.layers[0].recurrent_states[0].add_(2.0)
        cache.layers[2].recurrent_states[0].sub_(1.5)
        snap_t2 = snapshot_cache(cache, store_device="cpu")

        feat, prev = gdn_state_features(cache, ref_t0=snap_t0)
        self.assertEqual(tuple(feat.shape), (8,))  # 2 linear layers * 4 scalars
        self.assertEqual(len(prev), 2)

        gates = GDNHeadGates([0, 2], n_heads=4, init_alpha=0.5)
        stats = apply_gdn_carryover(
            cache, snap_t0, snap_t2, mode="blend", per_head_alpha=gates.as_layer_dict(), norm_preserve=True
        )
        self.assertEqual(cache_seq_len(cache), 10)
        self.assertEqual(stats["layers_modified"], 2.0)
        # Norm preservation holds per head
        orig_norms = s0_orig.flatten(-2).norm(dim=-1)
        new_norms = cache.layers[0].recurrent_states[0].flatten(-2).norm(dim=-1)
        self.assertTrue(torch.allclose(orig_norms, new_norms, atol=1e-4))

        with tempfile.TemporaryDirectory() as td:
            # Verify Path with dots in parent directory round-trips cleanly
            p = Path(td) / "v0.1.test" / "gates.safetensors"
            gates.save(p)
            gates2 = GDNHeadGates.load(p, device="cpu")
            self.assertTrue(torch.allclose(gates.alphas(), gates2.alphas(), atol=1e-6))


if __name__ == "__main__":
    unittest.main()
