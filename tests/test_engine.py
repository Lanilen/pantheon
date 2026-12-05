"""End-to-end closed-loop engine tests on a zero-dependency `DummyBackend`."""
from __future__ import annotations

import unittest

import torch

from pantheon import (
    BackendSession,
    CarryOverSpec,
    Expert,
    ExpertConfig,
    GenerationConfig,
    LexicalSupervisor,
    ModelBackend,
    PantheonKit,
    PantheonMoE,
    PantheonSupervisor,
    StepTelemetry,
    generate,
)
from pantheon.engine import _sample_one
from pantheon.backends.base import logit_uncertainty
from pantheon.backends.looper import loopcd


class _DummyTokenizer:
    def __init__(self, tokens: list[str]):
        self._id2tok = tokens
        self._tok2id = {t: i for i, t in enumerate(tokens)}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text == "\n\n":
            return [self._tok2id["\n\n"]]
        if text == "\n":
            return [self._tok2id["\n"]]
        return [self._tok2id["Prompt:"]]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(self._id2tok[i] for i in ids)


class _ScriptedBackend(ModelBackend):
    """Deterministic scripted backend that emits a wrong branch once, then corrects after rewind."""

    TOKENS = [
        "<eos>", "</think>", "\n", "\n\n", "Prompt:",
        "First ", "plan ", "step ", "one ", "here",
        "Wrong ", "path ", "calc ", "1+1=3 ", "bad ",
        "Wait, ", "no, ", "that's ", "wrong: ", "1+1=2 ", "not ", "3.",
        "Clean ", "answer ", "is ", "2.",
    ]

    def __init__(self, d_model: int = 32):
        self._d = d_model
        self._tok = _DummyTokenizer(self.TOKENS)
        self._t2i = self._tok._tok2id
        self.restore_calls = 0

    @property
    def d_model(self) -> int:
        return self._d

    @property
    def device(self) -> str:
        return "cpu"

    @property
    def tokenizer(self):
        return self._tok

    @property
    def stop_token_id(self) -> int:
        return 0

    @property
    def think_end_token_id(self) -> int:
        return 1

    def new_session(self, **kwargs) -> BackendSession:
        t = self._t2i
        # Script 1 (before rewind): plan -> newline -> wrong path (20+ toks) -> Wait, no, that's wrong: 1+1=2 not 3.\n -> ...
        plan = [t["First "], t["plan "], t["step "], t["one "], t["here"], t["\n"]]
        wrong = [t["Wrong "], t["path "], t["calc "], t["1+1=3 "], t["bad "]] * 4
        real = [t["Wait, "], t["no, "], t["that's "], t["wrong: "], t["1+1=2 "], t["not "], t["3."], t["\n"]]
        tail = [t["Clean "], t["answer "], t["is "], t["2."], t["\n"], t["</think>"], t["\n\n"], t["2."], t["<eos>"]]
        return BackendSession(
            seq_len=0,
            cur_pos=-1,
            state={
                "script_before": plan + wrong + real + tail,
                "script_after": [t["Clean "], t["answer "], t["is "], t["2."], t["\n"], t["</think>"], t["\n\n"], t["2."], t["<eos>"]],
                "rewound": False,
                "cursor": 0,
            },
        )

    def step(self, session: BackendSession, token_ids: torch.Tensor, *, is_prefill: bool = False, in_think: bool = True):
        if not is_prefill:
            session.state.setdefault("in_think_trace", []).append(bool(in_think))
        L = int(token_ids.shape[1])
        session.seq_len += L
        session.cur_pos += L
        st = session.state
        script = st["script_after"] if st["rewound"] else st["script_before"]
        nxt = script[min(st["cursor"], len(script) - 1)]
        if not is_prefill:
            st["cursor"] += 1

        logits = torch.full((1, len(self.TOKENS)), -5.0)
        logits[0, nxt] = 5.0
        h = torch.ones((1, self._d)) * (0.1 * session.seq_len)
        ent, t1, margin = logit_uncertainty(logits)
        return logits, StepTelemetry(anchor=h, hidden=h, entropy=ent, top1_prob=t1, margin=margin)

    def snapshot(self, session: BackendSession, store_device: str | None = "cpu"):
        return {"seq_len": session.seq_len, "cur_pos": session.cur_pos}

    def restore(self, session: BackendSession, snap_t0, *, snap_t2=None, snap_t1=None, carry=None, nav_vec=None):
        self.restore_calls += 1
        session.seq_len = snap_t0["seq_len"]
        session.cur_pos = snap_t0["cur_pos"]
        session.state["rewound"] = True
        session.state["cursor"] = 0
        return {"rewound": 1.0}


class TestEngine(unittest.TestCase):
    def test_baseline_and_2stage_rewind(self):
        b = _ScriptedBackend()
        res_base = generate(b, "q", GenerationConfig(max_new=80))
        self.assertEqual(res_base.finish, "stop")
        self.assertIn("Wrong path", res_base.final_text)
        self.assertEqual(len(res_base.rewinds), 0)

        b2 = _ScriptedBackend()
        cfg = GenerationConfig(
            max_new=80,
            min_unit_tokens=4,
            min_rewind_tokens=8,
            min_crystal_tokens=4,
            max_crystal_tokens=16,
            require_confirm=True,
            require_substantive=True,
            pin_entropy_thr=None,
        )
        res_rw = generate(
            b2,
            "q",
            cfg,
            carry=CarryOverSpec(kind="hard", timing="t2"),
            supervisor=LexicalSupervisor(),
        )
        self.assertEqual(res_rw.finish, "stop")
        self.assertEqual(len(res_rw.rewinds), 1)
        self.assertEqual(b2.restore_calls, 1)
        # Dead-end detour pruned cleanly out of final text & KV!
        self.assertNotIn("Wrong path", res_rw.final_text)
        self.assertLess(res_rw.final_kv_len, res_base.final_kv_len)

    def test_convergence_head_thinking_effort_knob(self):
        b = _ScriptedBackend()
        done_exp = Expert(ExpertConfig(d_model=32, gdn_dim=0, bottleneck=8, hidden=8))
        with torch.no_grad():
            done_exp.head_pull.weight.zero_()
            done_exp.head_pull.bias.fill_(5.0)
        done_sup = PantheonSupervisor(done_exp, threshold=0.8, min_consecutive=2, device="cpu", label="done")
        cfg = GenerationConfig(max_new=80, min_think_tokens=4, pin_entropy_thr=None)
        res = generate(b, "q", cfg, close_think_supervisor=done_sup)
        self.assertTrue(res.closed_by_supervisor)
        self.assertIn("</think>", res.final_text)

    def test_pantheon_kit_high_level(self):
        b = _ScriptedBackend()
        oly = Expert(ExpertConfig(d_model=32, gdn_dim=0, bottleneck=8, hidden=8))
        specs = {"apollo": Expert(ExpertConfig(d_model=32, gdn_dim=0, bottleneck=4, hidden=6))}
        pan = PantheonMoE(specs, top_k=1, shared_expert=oly, residual_scale=0.1)
        done = Expert(ExpertConfig(d_model=32, gdn_dim=0, bottleneck=8, hidden=8))
        kit = PantheonKit(pre_model=pan, onset_model=pan, done_model=done, device="cpu")
        for effort in ("off", "low", "medium", "high"):
            res = kit.generate(b, "q", effort=effort, max_new=80)
            self.assertEqual(res.finish, "stop")

    def test_loopcd_rms_preservation(self):
        m0 = torch.randn(1, 4, 32)
        m1 = m0 + 0.5 * torch.randn(1, 4, 32)
        out0 = loopcd(m1, m0, 0.0)
        self.assertTrue(torch.equal(out0, m1))
        out15 = loopcd(m1, m0, 0.15)
        rms_in = torch.sqrt(m1.pow(2).mean(dim=-1))
        rms_out = torch.sqrt(out15.pow(2).mean(dim=-1))
        self.assertTrue(torch.allclose(rms_in, rms_out, atol=1e-4))
        self.assertFalse(torch.allclose(out15, m1))

    def test_domain_rewind_guardrails(self):
        b = _ScriptedBackend()
        oly = Expert(ExpertConfig(d_model=32, gdn_dim=0, bottleneck=8, hidden=8))
        with torch.no_grad():
            oly.head_pull.weight.zero_()
            oly.head_pull.bias.fill_(5.0)
        specs = {
            "apollo": Expert(ExpertConfig(d_model=32, gdn_dim=0, bottleneck=4, hidden=6)),
            "artemis": Expert(ExpertConfig(d_model=32, gdn_dim=0, bottleneck=4, hidden=6)),
        }
        pan = PantheonMoE(specs, top_k=1, shared_expert=oly, residual_scale=0.0)
        # Force router to pick artemis (index 1)
        with torch.no_grad():
            pan.router.weight.zero_()
            pan.router.bias.copy_(torch.tensor([-5.0, 5.0]))
        sup = PantheonSupervisor(pan, threshold=0.72, min_consecutive=1, device="cpu")
        cfg = GenerationConfig(
            max_new=80,
            min_unit_tokens=4,
            min_rewind_tokens=8,
            min_crystal_tokens=4,
            max_crystal_tokens=16,
            require_confirm=False,
            require_substantive=False,
            pin_entropy_thr=None,
            domain_pre_thresholds={"artemis": 0.9999},
            domain_max_rewinds={"artemis": 0},
        )
        res = generate(b, "q", cfg, carry=CarryOverSpec(kind="hard", timing="t2"), supervisor=sup)
        self.assertEqual(len(res.rewinds), 0)
        # Supervisor threshold restored cleanly after generate() returns
        self.assertAlmostEqual(sup.threshold, 0.72, places=6)

    def test_presence_penalty_sampling(self):
        gen = torch.Generator().manual_seed(0)
        logits = torch.tensor([[2.0, 1.5, 0.0]])
        self.assertEqual(_sample_one(logits, 0.0, 0.95, 20, gen, presence_penalty=0.0, seen_ids={0}), 0)
        # Penalizing token 0 by 1.5 drops it below token 1 (0.5 < 1.5)
        self.assertEqual(_sample_one(logits, 0.0, 0.95, 20, gen, presence_penalty=1.5, seen_ids={0}), 1)

    def test_looper_backend_hidden_size_and_backbone_layer_types(self):
        from types import SimpleNamespace
        from pantheon.backends.looper import LooperBackend

        class _MockTok:
            eos_token_id = 0
            def convert_tokens_to_ids(self, s):
                return 1 if s == "</think>" else -1

        class _MockLM:
            def __init__(self):
                self.backbone = SimpleNamespace(
                    hidden_size=128,
                    layer_types=["linear_attention", "linear_attention", "full_attention"],
                )
                self.base = SimpleNamespace(config=SimpleNamespace(hidden_size=128))
                self.skip = None
            def eval(self):
                return self

        be = LooperBackend(_MockLM(), _MockTok(), T=4, halt_thr=0.92, omega=0.0, device="cpu")
        self.assertEqual(be.d_model, 128)
        self.assertEqual(be.state_feature_dim, 8)  # 2 linear layers * 4 features

    def test_hf_backend_kwargs_and_linear_layer_detection(self):
        from types import SimpleNamespace
        from pantheon.backends.hf import HFBackend

        class _DummyBlock(torch.nn.Module):
            def __init__(self, linear: bool):
                super().__init__()
                self.fc = torch.nn.Linear(16, 16)
                if linear:
                    self.linear_attn = torch.nn.Identity()
            def forward(self, x):
                return self.fc(x)

        class _DummyHF(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(hidden_size=16)
                self.model = SimpleNamespace(
                    layers=torch.nn.ModuleList([_DummyBlock(True), _DummyBlock(False), _DummyBlock(True)])
                )
                self.seen_kwargs = None
            def forward(self, input_ids, attention_mask=None, position_ids=None, cache=None, use_cache=True, logits_to_keep=0, return_dict=True):
                self.seen_kwargs = {"cache": cache, "logits_to_keep": logits_to_keep}
                h = torch.zeros((1, input_ids.shape[1], 16))
                for layer in self.model.layers:
                    h = layer(h)
                return SimpleNamespace(logits=torch.zeros((1, 1, 8)), past_key_values=cache)

        class _MockTok:
            eos_token_id = 0
            def convert_tokens_to_ids(self, s):
                return -1

        m = _DummyHF()
        be = HFBackend(m, _MockTok(), device="cpu")
        self.assertEqual(be.d_model, 16)
        self.assertEqual(be.state_feature_dim, 8)
        sess = BackendSession(seq_len=0, cur_pos=-1, state={"cache": SimpleNamespace()})
        logits, telem = be.step(sess, torch.tensor([[1, 2, 3]]), is_prefill=True)
        self.assertEqual(tuple(logits.shape), (1, 8))
        self.assertEqual(tuple(telem.anchor.shape), (1, 16))
        self.assertEqual(m.seen_kwargs["logits_to_keep"], 1)

    def test_shared_gdn_single_committed_state_helpers(self):
        from pantheon.backends.looper import commit_gdn_b1, restore_gdn_states, snapshot_gdn_states, sync_kv_only
        from test_cache import _DummyCache, _DummyKVLayer, _DummyLinearLayer

        c0 = _DummyCache([_DummyLinearLayer(2, 4), _DummyKVLayer(3)])
        c1 = _DummyCache([_DummyLinearLayer(2, 4), _DummyKVLayer(2)])
        c2 = _DummyCache([_DummyLinearLayer(2, 4), _DummyKVLayer(2)])

        # Snapshot committed S_{t-1} from c0, mutate c0 during Pass 0, restore S_{t-1} into c1
        s_prev = c0.layers[0].recurrent_states[0].clone()
        snap = snapshot_gdn_states(c0, 0, 2)
        c0.layers[0].recurrent_states[0].fill_(9.0)
        restore_gdn_states(c1, snap, 0, 2)
        self.assertTrue(torch.allclose(c1.layers[0].recurrent_states[0], s_prev))

        # Pass 1 updates c1 and wins -> commit c1 into c0, sync KV only to c2 (leaving c2 GDN untouched)
        c1.layers[0].recurrent_states[0].fill_(4.2)
        c1.layers[1].keys = torch.cat([c1.layers[1].keys, torch.ones(1, 2, 1, 8)], dim=-2)
        c1.layers[1].values = torch.cat([c1.layers[1].values, torch.ones(1, 2, 1, 8)], dim=-2)
        c2_gdn_before = c2.layers[0].recurrent_states[0].clone()
        commit_gdn_b1([c0, c1, c2], picked_p=1, core_start=0, core_end=2)
        sync_kv_only([c0, c1, c2], src_idx=1, dst_start=2, core_start=0, core_end=2)
        self.assertTrue(torch.allclose(c0.layers[0].recurrent_states[0], torch.full_like(s_prev, 4.2)))
        self.assertEqual(c2.layers[1].keys.shape[-2], 3)
        self.assertTrue(torch.allclose(c2.layers[0].recurrent_states[0], c2_gdn_before))


if __name__ == "__main__":
    unittest.main()
