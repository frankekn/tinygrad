"""Offline unit tests for R9700 Qwen3.8 Gate A: Quark MXFP4 repack, sampling, thinking_token_budget, and message normalization."""
from __future__ import annotations
import json, pathlib, struct, tempfile, unittest
import numpy as np
from tinygrad import Tensor, dtypes
from tinygrad.llm.gguf import ggml_data_to_tensor
from tinygrad.llm.model import Transformer, _repack_quark_mxfp4_to_ggml, sample_token
from tinygrad.llm.serve import normalize_messages, StreamRouter, parse_tool_call

FP4_VALUES = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)

def _ref_quark_dequant(w:np.ndarray, s:np.ndarray) -> np.ndarray:
  lo, hi = w & 0xF, w >> 4
  code = np.stack([lo, hi], axis=-1).reshape(w.shape[0], -1)
  v = FP4_VALUES[code & 7] * np.where((code & 8) > 0, -1.0, 1.0)
  e = s.astype(np.float32) - 127.0
  # subnormal e=0 has value 2^-127, matching OCP E8M0 / GGML MXFP4
  return (v.reshape(v.shape[0], -1, 32) * np.exp2(e)[..., None]).reshape(v.shape[0], -1)

class TestQwen38GateA(unittest.TestCase):
  def test_repack_quark_mxfp4_exact(self):
    rng = np.random.default_rng(42)
    O, I = 16, 256
    w = rng.integers(0, 256, size=(O, I // 2), dtype=np.uint8)
    s = rng.integers(100, 150, size=(O, I // 32), dtype=np.uint8)
    # Explicitly test edge scales e=0, 1, 2, 127, 200 and all 16 E2M1 codes in row 0
    s[0, :5] = np.array([0, 1, 2, 127, 200], dtype=np.uint8)
    all16 = np.arange(16, dtype=np.uint8)
    w[0, :8] = all16[0::2] | (all16[1::2] << 4)
    w[0, 8:16] = all16[1::2] | (all16[0::2] << 4)
    packed = _repack_quark_mxfp4_to_ggml(w, s)
    self.assertEqual(packed.shape, (O * (I // 32) * 17,))
    decoded = ggml_data_to_tensor(Tensor(packed, dtype=dtypes.uint8), O * I, 39).reshape(O, I).numpy()
    ref = _ref_quark_dequant(w, s)
    max_err = float(np.max(np.abs(decoded - ref)))
    self.assertEqual(max_err, 0.0, f"MXFP4 repack mismatch: max_err={max_err}")

  def test_sample_token_modes(self):
    logits = np.array([-5.0, 0.0, 2.0, 5.0, 4.9, 1.0, -2.0], dtype=np.float32)
    # Greedy
    self.assertEqual(sample_token(logits, temperature=0.0), 3)
    # Presence penalty pushes token 3 below token 4
    self.assertEqual(sample_token(logits, temperature=0.0, presence_penalty=0.5, seen_tokens={3}), 4)
    # Seed determinism
    t1 = sample_token(logits, temperature=1.0, top_k=3, top_p=0.95, rng=np.random.default_rng(123))
    t2 = sample_token(logits, temperature=1.0, top_k=3, top_p=0.95, rng=np.random.default_rng(123))
    self.assertEqual(t1, t2)
    # top_k=2 only ever selects from {3, 4}
    rng = np.random.default_rng(7)
    picks = {sample_token(logits, temperature=1.0, top_k=2, rng=rng) for _ in range(50)}
    self.assertTrue(picks.issubset({3, 4}), f"top_k=2 leaked {picks}")
    # top_p=0.01 forces top-1 token
    self.assertEqual(sample_token(logits, temperature=1.0, top_p=0.01, rng=np.random.default_rng(9)), 3)
    # min_p=0.99 forces top-1 token (exp(4.9-5.0)=0.905 < 0.99)
    self.assertEqual(sample_token(logits, temperature=1.0, min_p=0.99, rng=np.random.default_rng(9)), 3)

  def test_thinking_token_budget_enforcement(self):
    # Minimal fake model exercising Transformer.generate's CPU sampler & thinking budget state machine
    class FakeModel(Transformer):
      def __init__(self):
        self.max_context = 64
        self.has_recurrent_block = True
        self.blk = []
        self._pos_buf = None
        self._cached_tokens = []
        self.prefill_chunk = None
        self.config = type("Cfg", (), {"ple": None, "num_experts": 0})()
        self.token_embd = type("Emb", (), {"weight": Tensor.zeros(16, 4)})()
        self.step = 0
        self.fed = []
      def call_logits(self, tokens:Tensor, start_pos):
        self.fed.append(tokens.numpy().tolist())
        self.step += 1
        # Always prefers token 7 unless forced
        arr = np.full((1, 16), -10.0, dtype=np.float32)
        arr[0, 7] = 10.0
        return Tensor(arr)

    # Budget=3 inside thinking -> 3 thinking tokens (7,7,7), then forced </think> (9), then normal (7,7)
    m = FakeModel()
    out = list(zip(range(6), m.generate([1, 2], temperature=0.0, thinking_token_budget=3,
                                        think_start_id=8, think_end_id=9, in_thinking=True)))
    toks = [t for _, t in out]
    self.assertEqual(toks, [7, 7, 7, 9, 7, 7])
    # chunk_size=1 on CPU with recurrent block: fed[0]=[1], fed[1]=[2]->7, fed[2]=[7]->7, fed[3]=[7]->7, fed[4]=[7]->forced 9, fed[5]=[9]->7
    self.assertEqual(m.fed[5], [[9]])

    # Unlimited (budget=-1) never forces </think>
    m2 = FakeModel()
    toks2 = [t for _, t in zip(range(5), m2.generate([1, 2], temperature=0.0, thinking_token_budget=-1,
                                                     think_start_id=8, think_end_id=9, in_thinking=True))]
    self.assertEqual(toks2, [7, 7, 7, 7, 7])

    # in_thinking=False does not count until think_start_id
    m3 = FakeModel()
    toks3 = [t for _, t in zip(range(5), m3.generate([1, 2], temperature=0.0, thinking_token_budget=2,
                                                     think_start_id=8, think_end_id=9, in_thinking=False))]
    self.assertEqual(toks3, [7, 7, 7, 7, 7])

  def test_normalize_messages_and_router(self):
    msgs = [
      {"role": "developer", "content": "Be concise."},
      {"role": "user", "content": [{"type": "text", "text": "hi"}]},
      {"role": "assistant", "content": None, "reasoning": "step 1",
       "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "add", "arguments": '{"a": 17, "b": 23}'}}]},
    ]
    normalize_messages(msgs, is_inkling=False)
    self.assertEqual(msgs[0]["role"], "system")
    self.assertEqual(msgs[1]["content"], "hi")
    self.assertEqual(msgs[2]["content"], "")
    self.assertEqual(msgs[2]["reasoning_content"], "step 1")
    self.assertEqual(msgs[2]["tool_calls"][0]["function"]["arguments"], {"a": 17, "b": 23})

    # StreamRouter with Qwen3 XML tool call after forced </think>
    sr = StreamRouter({"<tool_call>": 248058, "<think>": 248068, "</think>": 248069}, reasoning=True)
    events = list(sr.route("thought</think>\n\n<tool_call>\n<function=add>\n<parameter=a>\n17\n</parameter>\n<parameter=b>\n23\n</parameter>\n</function>\n</tool_call>", final=True))
    self.assertEqual([e for e in events if e[0] == "reasoning_content"], [("reasoning_content", "thought")])
    parsed = parse_tool_call("<function=add>\n<parameter=a>\n17\n</parameter>\n<parameter=b>\n23\n</parameter>\n</function>")
    self.assertEqual(parsed, ("add", {"a": 17, "b": 23}))

  def test_gdn_repeat_interleave_mapping(self):
    # Verify HF hk = hv // 3 (repeat_interleave) vs GGUF hk = hv % 16 (repeat)
    q = Tensor(np.arange(16, dtype=np.float32).reshape(1, 1, 16, 1))
    hf_q = q.repeat_interleave(3, dim=2).numpy().reshape(48)
    gguf_q = q.repeat(1, 1, 3, 1).numpy().reshape(48)
    expected_hf = np.array([hv // 3 for hv in range(48)], dtype=np.float32)
    expected_gguf = np.array([hv % 16 for hv in range(48)], dtype=np.float32)
    np.testing.assert_array_equal(hf_q, expected_hf)
    np.testing.assert_array_equal(gguf_q, expected_gguf)
    self.assertFalse(np.array_equal(hf_q, gguf_q))

if __name__ == "__main__":
  unittest.main()
