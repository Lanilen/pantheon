"""Unit tests for Thanatos tail doomloop detection, calibration, and GGUF baking."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from pantheon.export_gguf import export_pantheon_gguf
from pantheon.model import Expert, ExpertConfig, PantheonMoE
from pantheon.thanatos import (
    DEFAULT_THANATOS_PHRASES,
    ThanatosConfig,
    detect_tail_doomloop,
    extract_think_text,
    recommend_calibration,
    scan_trace_tokens,
    sweep_thanatos_thresholds,
)


class TestThanatosDetectorAndCalibration(unittest.TestCase):
    def test_clean_non_repeating_sequence_does_not_trigger(self) -> None:
        ids = list(range(1, 2000))
        m = detect_tail_doomloop(ids)
        self.assertFalse(m.detected)
        self.assertEqual(m.reason, "")

    def test_periodic_tail_cycle_detected(self) -> None:
        prefix = list(range(1, 100))
        cycle = list(range(500, 520))  # period=20, 3*20=60 >= min_span=48
        ids = prefix + cycle * 4
        m = detect_tail_doomloop(ids)
        self.assertTrue(m.detected)
        self.assertEqual(m.reason, "periodic")
        self.assertEqual(m.period, 20)
        self.assertEqual(m.repeats, 4)
        self.assertEqual(m.loop_start_idx, len(prefix))

    def test_floor_idx_masks_older_loop_prefix(self) -> None:
        cycle = list(range(500, 520))
        ids = cycle * 4
        # With floor near the end, fewer than min_span tokens remain
        m = detect_tail_doomloop(ids, floor_idx=len(ids) - 20)
        self.assertFalse(m.detected)

    def test_kmer_repeat_detected_with_interleaved_noise(self) -> None:
        # Repeat a 16-token k-mer 12 times with varying filler between copies (defeats exact periodic check)
        kmer = list(range(9000, 9016))
        ids: list[int] = list(range(1, 120))
        first_pos = len(ids)
        for i in range(12):
            ids.extend(kmer)
            ids.extend([10000 + i * 31 + j for j in range(11 + (i % 5))])
        m = detect_tail_doomloop(ids, kmer_len=16, window=4096, min_kmer_repeats=12, sat_ratio=0.30)
        self.assertTrue(m.detected)
        self.assertEqual(m.reason, "kmer_repeat")
        self.assertEqual(m.repeats, 12)
        self.assertEqual(m.loop_start_idx, first_pos)

    def test_kmer_saturation_catches_drifting_low_diversity_tail(self) -> None:
        # Alternate between 2 distinct 16-mers in a non-periodic schedule over 280 tokens
        # so exact periodic check fails and each k-mer repeats < 12 times, yet unique_ratio < 0.30.
        a = list(range(2000, 2016))
        b = list(range(3000, 3016))
        pattern = [a, b, a, a, b, b, a, b, a, a, b, a, b, b, a, a, b, a]
        ids: list[int] = list(range(1, 200))
        for blk in pattern:
            ids.extend(blk)
        m = detect_tail_doomloop(ids, kmer_len=16, window=4096, min_kmer_repeats=15, sat_ratio=0.30)
        self.assertTrue(m.detected)
        self.assertEqual(m.reason, "kmer_saturation")
        self.assertLess(m.unique_ratio, 0.30)

    def test_extract_think_text_and_online_scan_replay(self) -> None:
        body, closed = extract_think_text("step 1\nstep 2</think>\nfinal answer")
        self.assertTrue(closed)
        self.assertEqual(body, "step 1\nstep 2")

        body2, closed2 = extract_think_text("still thinking forever...")
        self.assertFalse(closed2)
        self.assertEqual(body2, "still thinking forever...")

        cycle = list(range(700, 720))
        ids = list(range(1, 60)) + cycle * 4 + list(range(800, 900))
        res = scan_trace_tokens(ids, ThanatosConfig(), closed=False)
        self.assertTrue(res.triggered)
        self.assertIsNotNone(res.match)
        self.assertLess(res.trigger_tok, len(ids))

    def test_calibration_sweep_and_recommendation(self) -> None:
        clean_closed = [(list(range(1, 600)), True) for _ in range(20)]
        loop_unclosed = [(list(range(1, 80)) + list(range(400, 420)) * 5, False) for _ in range(5)]
        pts = sweep_thanatos_thresholds(clean_closed + loop_unclosed)
        self.assertGreater(len(pts), 0)
        rec = recommend_calibration(pts, max_closed_trigger_pct=3.0)
        self.assertIsNotNone(rec)
        assert rec is not None
        self.assertEqual(rec.closed_hits, 0)
        self.assertEqual(rec.unclosed_hits, 5)
        self.assertAlmostEqual(rec.unclosed_capture_pct, 100.0)

    def test_export_gguf_bakes_default_and_custom_thanatos_phrases(self) -> None:
        cfg = ExpertConfig(d_model=16, gdn_dim=0, scalar_dim=6, bottleneck=8, hidden=8)
        pre = PantheonMoE(
            experts={"apollo": Expert(cfg), "artemis": Expert(cfg)},
            top_k=1,
            shared_expert=Expert(cfg),
        )

        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "bundle"
            pre.save_bundle(bundle / "strict_pre")

            out_default = Path(tmp) / "default.gguf"
            info_default = export_pantheon_gguf(bundle, out_default, base_name="TestModel")
            self.assertEqual(tuple(info_default["thanatos_phrases"]), DEFAULT_THANATOS_PHRASES)
            raw_default = out_default.read_bytes()
            self.assertIn(b"pantheon.thanatos.phrases", raw_default)
            self.assertIn(b"going in circles", raw_default)

            custom = ("phrase one", "phrase two", "phrase three")
            out_custom = Path(tmp) / "custom.gguf"
            info_custom = export_pantheon_gguf(
                bundle, out_custom, base_name="TestModel", thanatos_phrases=custom
            )
            self.assertEqual(tuple(info_custom["thanatos_phrases"]), custom)
            raw_custom = out_custom.read_bytes()
            self.assertIn(b"pantheon.thanatos.phrases", raw_custom)
            self.assertIn(b"phrase three", raw_custom)

            from pantheon.export_gguf import DEFAULT_INFERENCE_DEFAULTS
            out_baked = Path(tmp) / "baked.gguf"
            export_pantheon_gguf(
                bundle,
                out_baked,
                base_name="TestModel",
                inference_defaults=DEFAULT_INFERENCE_DEFAULTS,
            )
            raw_baked = out_baked.read_bytes()
            self.assertIn(b"pantheon.default.effort", raw_baked)
            self.assertIn(b"pantheon.default.rw_temp_mode", raw_baked)
            self.assertIn(b"pantheon.default.code_splice_only", raw_baked)
            self.assertIn(b"pantheon.default.thanatos", raw_baked)


if __name__ == "__main__":
    unittest.main()
