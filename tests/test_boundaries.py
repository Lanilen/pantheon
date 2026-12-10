"""Unit tests for structural BoundaryStack, CodeBlockTracker, and GGUF sidecar export."""
from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

from pantheon import BoundaryStack, CodeBlockTracker, Expert, ExpertConfig, PantheonMoE
from pantheon.boundaries import detect_strict_contradiction
from pantheon.export_gguf import export_pantheon_gguf


class TestCodeBlockTracker(unittest.TestCase):
    def test_fenced_python_block_transitions(self) -> None:
        tr = CodeBlockTracker()
        tr.feed_piece("Let me write a helper:\n")
        self.assertFalse(tr.in_code)
        tr.feed_piece("```python\n")
        self.assertTrue(tr.in_code)
        self.assertTrue(tr.entered_code_on_piece)
        tr.feed_piece("def foo(x):\n")
        self.assertTrue(tr.in_code)
        self.assertTrue(tr.top_level_decl_on_piece)
        tr.feed_piece("    return x + 1\n")
        self.assertTrue(tr.in_code)
        tr.feed_piece("```\n")
        self.assertFalse(tr.in_code)
        self.assertTrue(tr.exited_code_on_piece)

    def test_unfenced_inline_python_and_prose_exit(self) -> None:
        tr = CodeBlockTracker()
        pieces = [
            "Wait, let's draft the function:\n",
            "def solve(nums):\n",
            "    total = 0\n",
            "    for n in nums:\n",
            "        total += n\n",
            "    return total\n",
            "\n",
            "Okay, let's check edge cases.\n",
        ]
        tr.feed_piece(pieces[0])
        self.assertFalse(tr.in_code)
        tr.feed_piece(pieces[1])
        self.assertTrue(tr.in_code)
        self.assertTrue(tr.entered_code_on_piece)
        for p in pieces[2:6]:
            tr.feed_piece(p)
            self.assertTrue(tr.in_code)
        tr.feed_piece(pieces[6])
        self.assertFalse(tr.in_code)
        self.assertTrue(tr.exited_code_on_piece)

        # Verify rebuild() matches incremental state
        tr2 = CodeBlockTracker()
        tr2.rebuild(pieces)
        self.assertEqual(tr.in_code, tr2.in_code)
        self.assertEqual(tr.brace_depth, tr2.brace_depth)

    def test_bug_word_does_not_trigger_strict_contradiction(self) -> None:
        self.assertIsNone(detect_strict_contradiction("The function separate_paren_groups has a subtle bug. Let me find and fix it."))
        self.assertIsNone(detect_strict_contradiction("Let's verify that the original bug is now resolved."))
        self.assertIsNotNone(detect_strict_contradiction("Wait, no, that's wrong — the loop skips index 0."))

    def test_braced_c_family_block_tracks_brace_depth(self) -> None:
        tr = CodeBlockTracker()
        tr.feed_piece("int add(int a, int b) {\n")
        self.assertTrue(tr.in_code)
        self.assertEqual(tr.brace_depth, 1)
        tr.feed_piece("    // brace inside string '{' should be ignored\n")
        self.assertEqual(tr.brace_depth, 1)
        tr.feed_piece("    return a + b;\n")
        self.assertEqual(tr.brace_depth, 1)
        tr.feed_piece("}\n")
        self.assertEqual(tr.brace_depth, 0)
        tr.feed_piece("Now let's test it.\n")
        self.assertFalse(tr.in_code)

    def test_boundary_stack_push_and_rewind(self) -> None:
        st = BoundaryStack(max_checkpoints=4, min_unit_tokens=4)
        st.push(gen_idx=0, abs_seq_len=10, snapshot="s0", boundary_reason="start", force=True)
        st.push(gen_idx=6, abs_seq_len=16, snapshot="s1", boundary_reason="newline")
        st.push(gen_idx=12, abs_seq_len=22, snapshot="s2", boundary_reason="newline")
        target = st.select_rewind_target(current_gen_idx=30, min_rewind_tokens=10, max_rewinds_per_unit=2)
        self.assertIsNotNone(target)
        self.assertEqual(target.gen_idx, 12)
        st.truncate_after(target.gen_idx)
        self.assertEqual(st.latest.gen_idx, 12)


class TestGGUFExport(unittest.TestCase):
    def test_export_gguf_header_and_tensors(self) -> None:
        cfg = ExpertConfig(d_model=16, gdn_dim=8, bottleneck=8, hidden=12, max_depth_classes=3)
        pre = PantheonMoE(
            experts={"apollo": Expert(cfg), "artemis": Expert(cfg)},
            top_k=2,
            shared_expert=Expert(cfg),
            residual_scale=0.5,
        )
        onset = PantheonMoE(
            experts={"apollo": Expert(cfg), "artemis": Expert(cfg)},
            top_k=1,
            shared_expert=Expert(cfg),
            residual_scale=0.15,
        )
        delphi = Expert(cfg)
        with tempfile.TemporaryDirectory() as td:
            bdir = Path(td) / "bundle"
            pre.save_bundle(bdir / "strict_pre")
            onset.save_bundle(bdir / "onset")
            delphi.save(bdir / "delphi.safetensors")
            out_gguf = Path(td) / "test_pantheon.gguf"
            stats = export_pantheon_gguf(bdir, out_gguf, anchor_layer=2, monitor_layer=4, base_name="TestModel")
            self.assertTrue(out_gguf.exists())
            self.assertGreater(stats["n_tensors"], 20)
            with out_gguf.open("rb") as f:
                magic, version = struct.unpack("<4sI", f.read(8))
            self.assertEqual(magic, b"GGUF")
            self.assertEqual(version, 3)


if __name__ == "__main__":
    unittest.main()
