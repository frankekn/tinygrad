from __future__ import annotations
import ctypes, gc, json, math, os, pathlib, struct, time
from dataclasses import dataclass
from tinygrad import Tensor, TinyJit, Device, dtypes, nn
from tinygrad.helpers import getenv
from tinygrad.llm.cuda_kernels import (
  quantize_bf16_to_fp8_rowwise, unpack_bf16x_to_bf16, cuda_dense_fp8_gemv, cuda_dense_fp8_gemm_tc, cuda_rmsnorm,
  cuda_dflash2_conv, cuda_dflash2_swiglu, cuda_dflash2_block_qkv, cuda_dflash2_ctx_kv,
  cuda_dflash2_ctx_kv_batch, cuda_dflash2_attn, cuda_dflash2_top16_select, cuda_write_i32_buf,
  cuda_read_i32_buf, cuda_read_f32_buf, GenericCUDAGraph,
)
from tinygrad.llm.lookup import PromptLookupManager

MASK_TOKEN_ID = 200056
DFLASH_BLOCK = 8
DFLASH_DEPTH = 7
DFLASH_WIN = 2048
DFLASH_CKPT_TOK = 1024


def _f32_to_i32(x:float) -> int:
  return struct.unpack("<i", struct.pack("<f", float(x)))[0]


def _i32_to_f32(x:int) -> float:
  return struct.unpack("<f", struct.pack("<i", int(x)))[0]


def _bv_mix64(x:int) -> int:
  z = (int(x) + 0x9E3779B97F4A7C15) & 0xffffffffffffffff
  z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xffffffffffffffff
  z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xffffffffffffffff
  return (z ^ (z >> 31)) & 0xffffffffffffffff


def _bv_u01(seed:int, idx:int) -> float:
  h = _bv_mix64(int(seed) ^ ((int(idx) + 1) * 0xD1B54A32D192ED03))
  return ((h >> 11) + 0.5) * (1.0 / 9007199254740992.0)


def block_verify_slot(walk:list[int], bv_rows, cand_ids, cand_probs, t_ver:int, host_seed:int,
                      eos_ids:set[int]|None=None, max_emit:int=8) -> list[int]:
  """Exact Full-Vocab Block Verification (Sun et al., ICLR 2025 Alg. 2) with 17-outcome compressed
  target rows (16 candidates + 1 GPU-sampled outside token) and target-law continuation draws."""
  g = int(t_ver) - 1
  if int(bv_rows[1]) == 1:
    # Greedy T == 0: exact deterministic argmax match
    acc = 0
    while acc < g and int(bv_rows[acc * 20]) == int(walk[acc + 1]):
      if eos_ids is not None and int(walk[acc + 1]) in eos_ids: break
      if acc + 1 >= max_emit: break
      acc += 1
    bonus = int(bv_rows[acc * 20])
    return [int(walk[1 + k]) for k in range(acc)] + [bonus]

  # Parse each draft row 0..g-1 into exact float64 (active_ids, p_c, p_out, active_q, out_tok)
  rows: list[tuple[list[int], list[float], float, list[float], int]] = []
  for i in range(g):
    r_off = i * 20
    c_off = i * 16
    out_tok = int(bv_rows[r_off])
    m_out = _i32_to_f32(int(bv_rows[r_off + 2]))
    s_out = _i32_to_f32(int(bv_rows[r_off + 3]))
    a_ids: list[int] = []
    a_q: list[float] = []
    a_v: list[float] = []
    seen: set[int] = set()
    for c in range(16):
      cid = int(cand_ids[c_off + c])
      q = float(cand_probs[c_off + c])
      if cid >= 0 and q > 0.0 and cid not in seen:
        seen.add(cid)
        a_ids.append(cid)
        a_q.append(q)
        a_v.append(_i32_to_f32(int(bv_rows[r_off + 4 + c])))
    sq = sum(a_q)
    if sq > 0.0:
      inv_sq = 1.0 / sq
      a_q = [q * inv_sq for q in a_q]
    m_tot = m_out
    for v in a_v:
      if v > m_tot: m_tot = v
    z_out = (s_out * math.exp(m_out - m_tot)) if s_out > 0.0 else 0.0
    w_c = [math.exp(v - m_tot) for v in a_v]
    z_tot = z_out + sum(w_c)
    inv_z = (1.0 / z_tot) if z_tot > 0.0 else 0.0
    p_c = [w * inv_z for w in w_c]
    p_out = z_out * inv_z
    rows.append((a_ids, p_c, p_out, a_q, out_tok))

  # Forward acceptance ratios: p_0 = 1, p_{i+1} = min(p_i * P_i(X_i) / Q_i(X_i), 1)
  p_acc = [0.0] * (g + 1)
  p_acc[0] = 1.0
  for i in range(g):
    a_ids, p_c, _, a_q, _ = rows[i]
    xi = int(walk[i + 1])
    pi_val = 0.0
    qi_val = 0.0
    for cid, pc, qc in zip(a_ids, p_c, a_q):
      if cid == xi:
        pi_val, qi_val = pc, qc
        break
    if qi_val > 0.0 and p_acc[i] > 0.0:
      ratio = p_acc[i] * pi_val / qi_val
      p_acc[i + 1] = 1.0 if ratio >= 1.0 else ratio
    else:
      p_acc[i + 1] = 0.0

  # Backward coupling: pick largest tau in 0..g
  tau = 0
  if _bv_u01(host_seed, g) < p_acc[g]:
    tau = g
  else:
    for i in range(g - 1, -1, -1):
      if i == 0:
        tau = 0
        break
      _, p_c, p_out, a_q, _ = rows[i]
      pi = p_acc[i]
      r_sum = pi * p_out
      for pc, qc in zip(p_c, a_q):
        d = pi * pc - qc
        if d > 0.0: r_sum += d
      denom = r_sum + (1.0 - pi)
      hi = (r_sum / denom) if denom > 0.0 else 0.0
      if _bv_u01(host_seed, i) < hi:
        tau = i
        break

  emitted: list[int] = []
  for k in range(tau):
    tok = int(walk[1 + k])
    emitted.append(tok)
    if (eos_ids is not None and tok in eos_ids) or len(emitted) >= max_emit:
      return emitted

  if tau == g:
    emitted.append(int(bv_rows[g * 20]))
    return emitted

  # Sample residual Y ~ norm(max(p_tau * P_tau - Q_tau, 0))
  a_ids, p_c, p_out, a_q, out_tok = rows[tau]
  pi = p_acc[tau]
  r_c: list[float] = []
  r_sum = pi * p_out
  for pc, qc in zip(p_c, a_q):
    d = pi * pc - qc
    if d > 0.0:
      r_c.append(d)
      r_sum += d
    else:
      r_c.append(0.0)
  u_res = _bv_u01(host_seed, 16)
  y_tok = out_tok
  if r_sum > 0.0:
    thresh = u_res * r_sum
    acc_r = 0.0
    for cid, rc in zip(a_ids, r_c):
      if rc > 0.0:
        acc_r += rc
        if thresh < acc_r:
          y_tok = cid
          break
  else:
    # Degenerate float-rounding fallback: draw directly from exact P_tau
    acc_p = 0.0
    for cid, pc in zip(a_ids, p_c):
      acc_p += pc
      if u_res < acc_p:
        y_tok = cid
        break
  emitted.append(y_tok)

  # Target-law continuation draws whenever Y matches the next already-verified draft token
  cur = tau + 1
  while cur <= g and len(emitted) < max_emit:
    if eos_ids is not None and emitted[-1] in eos_ids:
      break
    if emitted[-1] != int(walk[cur]):
      break
    if cur == g:
      nxt = int(bv_rows[g * 20])
    else:
      ca_ids, cp_c, _, _, cout_tok = rows[cur]
      u_c = _bv_u01(host_seed, 32 + cur)
      acc_p = 0.0
      nxt = cout_tok
      for cid, pc in zip(ca_ids, cp_c):
        acc_p += pc
        if u_c < acc_p:
          nxt = cid
          break
    emitted.append(nxt)
    cur += 1
  return emitted


def _u64_to_i32_pair(v:int) -> tuple[int, int]:
  u = int(v) & 0xffffffffffffffff
  lo = u & 0xffffffff
  hi = (u >> 32) & 0xffffffff
  return (lo if lo < 0x80000000 else lo - 0x100000000,
          hi if hi < 0x80000000 else hi - 0x100000000)


@dataclass
class _DFlash2Layer:
  qkv_fp8: Tensor
  qkv_scale: Tensor
  kv_fp8: Tensor
  kv_scale: Tensor
  o_fp8: Tensor
  o_scale: Tensor
  gu_fp8: Tensor
  gu_scale: Tensor
  down_fp8: Tensor
  down_scale: Tensor
  a_proj_fp8: Tensor
  a_proj_scale: Tensor
  m_proj_fp8: Tensor
  m_proj_scale: Tensor
  in_norm: Tensor
  post_norm: Tensor
  q_norm: Tensor
  k_norm: Tensor
  a_base: Tensor
  m_base: Tensor


class DFlash2Drafter:
  """Lossless DFlash 2 block-diffusion drafter for Inkling-2-Mini on CUDA."""
  def __init__(self, target, model_dir:str|pathlib.Path):
    self.target = target
    assert target._pos_buf is not None, "target must have CUDA fast path enabled"
    self.device: str = target._pos_buf.device
    self.max_batch: int = max(int(target.max_batch), 1)
    self.vocab_size: int = int(target.config.vocab_size)
    self.v_pad: int = int(target.config.padded_vocab_size or target.config.vocab_size)
    self.hidden_size: int = int(target.config.dim)

    mdir = pathlib.Path(model_dir)
    cfg = json.loads((mdir / "config.json").read_text(encoding="utf-8"))
    dcfg = cfg["dflash_config"]
    assert cfg["num_hidden_layers"] == 5
    assert cfg["hidden_size"] == 2304 == self.hidden_size
    assert cfg["num_attention_heads"] == 32
    assert cfg["num_key_value_heads"] == 8
    assert cfg["head_dim"] == 128
    assert cfg["intermediate_size"] == 6912
    assert cfg["sliding_window"] == DFLASH_WIN
    assert dcfg["block_size"] == DFLASH_BLOCK
    assert dcfg["mask_token_id"] == MASK_TOKEN_ID
    assert dcfg["target_layer_ids"] == [5, 23, 41, 48]
    self.eps: float = float(cfg.get("rms_norm_eps", 1e-6))
    self.theta: float = float(cfg.get("rope_parameters", {}).get("rope_theta", 10000.0))
    self.cap: float = float(dcfg.get("final_logit_softcapping", 30.0))
    self.inter_size: int = int(cfg["intermediate_size"])
    self.rank: int = int(dcfg.get("selector_rank", 256))

    st = nn.state.safe_load(mdir / "model.safetensors")
    dev = self.device

    def _to_fp8(*ts:Tensor) -> tuple[Tensor, Tensor]:
      if len(ts) == 1:
        w_bf = ts[0].to(dev).cast(dtypes.bfloat16).contiguous().realize()
      else:
        parts = [x.to(dev).cast(dtypes.bfloat16).contiguous().realize() for x in ts]
        w_bf = parts[0].cat(*parts[1:], dim=0).contiguous().realize()
        del parts
      rows, I = int(w_bf.shape[0]), int(w_bf.shape[1])
      w_fp8, w_sc = quantize_bf16_to_fp8_rowwise(w_bf, dtypes.bfloat16, rows, I)
      Tensor.realize(w_fp8, w_sc)
      del w_bf
      return w_fp8, w_sc

    def _to_f32(t:Tensor) -> Tensor:
      return t.to(dev).float().contiguous().realize()

    self.layers: list[_DFlash2Layer] = []
    for i in range(5):
      pfx = f"layers.{i}."
      q_w = st[pfx + "self_attn.q_proj.weight"]
      k_w = st[pfx + "self_attn.k_proj.weight"]
      v_w = st[pfx + "self_attn.v_proj.weight"]
      qkv_fp8, qkv_scale = _to_fp8(q_w, k_w, v_w)
      kv_fp8 = qkv_fp8[4096:6144].contiguous().realize()
      kv_scale = qkv_scale[4096:6144].contiguous().realize()
      o_fp8, o_scale = _to_fp8(st[pfx + "self_attn.o_proj.weight"])
      gu_fp8, gu_scale = _to_fp8(st[pfx + "mlp.gate_proj.weight"], st[pfx + "mlp.up_proj.weight"])
      down_fp8, down_scale = _to_fp8(st[pfx + "mlp.down_proj.weight"])
      a_proj_fp8, a_proj_scale = _to_fp8(st[pfx + "attention_conv.kernel_projection.weight"])
      m_proj_fp8, m_proj_scale = _to_fp8(st[pfx + "mlp_conv.kernel_projection.weight"])
      self.layers.append(_DFlash2Layer(
        qkv_fp8=qkv_fp8, qkv_scale=qkv_scale,
        kv_fp8=kv_fp8, kv_scale=kv_scale,
        o_fp8=o_fp8, o_scale=o_scale,
        gu_fp8=gu_fp8, gu_scale=gu_scale,
        down_fp8=down_fp8, down_scale=down_scale,
        a_proj_fp8=a_proj_fp8, a_proj_scale=a_proj_scale,
        m_proj_fp8=m_proj_fp8, m_proj_scale=m_proj_scale,
        in_norm=_to_f32(st[pfx + "input_layernorm.weight"]),
        post_norm=_to_f32(st[pfx + "post_attention_layernorm.weight"]),
        q_norm=_to_f32(st[pfx + "self_attn.q_norm.weight"]),
        k_norm=_to_f32(st[pfx + "self_attn.k_norm.weight"]),
        a_base=_to_f32(st[pfx + "attention_conv.base_kernel"]),
        m_base=_to_f32(st[pfx + "mlp_conv.base_kernel"]),
      ))

    self.fc_fp8, self.fc_scale = _to_fp8(st["fc.weight"])
    self.hproj_fp8, self.hproj_scale = _to_fp8(st["candidate_selector.hidden_projection.weight"])
    self.hnorm = _to_f32(st["hidden_norm.weight"])
    self.norm = _to_f32(st["norm.weight"])
    self.pred_bf16 = st["candidate_selector.predecessor_codebook"].to(dev)[:self.vocab_size].cast(dtypes.bfloat16).contiguous().realize()
    self.succ_bf16 = st["candidate_selector.successor_codebook"].to(dev)[:self.vocab_size].cast(dtypes.bfloat16).contiguous().realize()
    del st

    # Compact draft LM head: explicit DFLASH_SHORT_VOCAB=<path.npy> or built-in Inkling-2-Mini 64K hot vocab (DFLASH_HOTVOCAB=1)
    self._short_to_full: Tensor | None = None
    self._short_out_fp8_w: Tensor | None = None
    self._short_out_fp8_s: Tensor | None = None
    self._full_out_fp8_w: Tensor | None = None
    self._full_out_fp8_s: Tensor | None = None
    self._short_v: int = 0
    self._short_v_pad: int = 0
    sv_env = os.environ.get("DFLASH_SHORT_VOCAB", "").strip()
    if target.output.fp8_weight is not None and target.output.fp8_scale is not None:
      sv_np = None
      if sv_env and sv_env != "0":
        import numpy as np
        sv_np = np.load(sv_env).astype(np.int32)
      elif bool(getenv("DFLASH_HOTVOCAB", 1)) and self.vocab_size == 200058:
        from tinygrad.llm.dflash2_hotvocab import load_inkling2_hotvocab_64k
        sv_np = load_inkling2_hotvocab_64k()
      if sv_np is not None:
        import numpy as np
        assert sv_np.ndim == 1 and len(sv_np) > 0 and int(sv_np.max()) < self.vocab_size
        V_s = int(len(sv_np))
        V_sp = ((V_s + 127) // 128) * 128
        w_full = target.output.fp8_weight.numpy()
        s_full = target.output.fp8_scale.numpy()
        w_sub = np.zeros((V_sp, self.hidden_size), dtype=w_full.dtype)
        s_sub = np.zeros((V_sp,), dtype=s_full.dtype)
        w_sub[:V_s] = w_full[sv_np]
        s_sub[:V_s] = s_full[sv_np]
        self._short_out_fp8_w = Tensor(w_sub, device=dev).realize()
        self._short_out_fp8_s = Tensor(s_sub, device=dev).realize()
        self._short_to_full = Tensor(sv_np, dtype=dtypes.int32, device=dev).realize()
        self._short_v = V_s
        self._short_v_pad = V_sp
    elif target.output.bf16x is not None:
      sv_np = None
      if sv_env and sv_env != "0":
        import numpy as np
        sv_np = np.load(sv_env).astype(np.int32)
      elif bool(getenv("DFLASH_HOTVOCAB", 1)) and self.vocab_size == 200058:
        from tinygrad.llm.dflash2_hotvocab import load_inkling2_hotvocab_64k
        sv_np = load_inkling2_hotvocab_64k()
      w_bf16 = unpack_bf16x_to_bf16(*target.output.bf16x).realize()
      if sv_np is not None:
        assert sv_np.ndim == 1 and len(sv_np) > 0 and int(sv_np.max()) < self.vocab_size
        V_s = int(len(sv_np))
        V_sp = ((V_s + 127) // 128) * 128
        idx_t = Tensor(sv_np, dtype=dtypes.int32, device=dev).realize()
        w_sub_bf16 = w_bf16[idx_t]
        if V_sp > V_s: w_sub_bf16 = w_sub_bf16.pad(((0, V_sp - V_s), (0, 0)))
        w_sub_bf16 = w_sub_bf16.contiguous().realize()
        w_fp8, s_fp8 = quantize_bf16_to_fp8_rowwise(w_sub_bf16, dtypes.bfloat16, V_sp, self.hidden_size)
        Tensor.realize(w_fp8, s_fp8)
        self._short_out_fp8_w, self._short_out_fp8_s = w_fp8, s_fp8
        self._short_to_full = idx_t
        self._short_v, self._short_v_pad = V_s, V_sp
        del w_sub_bf16
      else:
        w_pad = w_bf16.pad(((0, self.v_pad - int(w_bf16.shape[0])), (0, 0))).contiguous().realize() if int(w_bf16.shape[0]) < self.v_pad else w_bf16
        w_fp8, s_fp8 = quantize_bf16_to_fp8_rowwise(w_pad, dtypes.bfloat16, self.v_pad, self.hidden_size)
        Tensor.realize(w_fp8, s_fp8)
        self._full_out_fp8_w, self._full_out_fp8_s = w_fp8, s_fp8
        del w_pad
      del w_bf16
      gc.collect()
      Device[dev].allocator.free_cache()

    # Per-slot context KV ring: (max_batch, 5, 2, 2048, 8, 128) bf16 = 41.94 MB/slot
    self.ring_bf16 = Tensor.zeros(self.max_batch, 5, 2, DFLASH_WIN, 8, 128, dtype=dtypes.bfloat16, device=dev).realize()
    self.ring_from: list[int] = [0] * self.max_batch
    self.ring_end: list[int] = [0] * self.max_batch

    # Ingest state for verify (N <= 8, CUDAGraph captured)
    self._ingest8_taps = Tensor.zeros(DFLASH_BLOCK, 4, self.hidden_size, dtype=dtypes.bfloat16, device=dev).realize()
    self._ingest8_meta = Tensor.zeros(4, dtype=dtypes.int32, device=dev).realize()
    self._ingest8_h_meta = (ctypes.c_int32 * 4)()
    @TinyJit
    def _jit_ingest8():
      x = self._ingest8_taps.reshape(DFLASH_BLOCK, 4 * self.hidden_size).float()
      ctx = cuda_rmsnorm(self._fp8_mm(self.fc_fp8, self.fc_scale, x, DFLASH_BLOCK, self.hidden_size, 4 * self.hidden_size), self.hnorm, self.eps)
      ring = self.ring_bf16
      for li, layer in enumerate(self.layers):
        kv = self._fp8_mm(layer.kv_fp8, layer.kv_scale, ctx, DFLASH_BLOCK, 2048, self.hidden_size)
        ring = cuda_dflash2_ctx_kv(kv, layer.k_norm, ring, self._ingest8_meta, li, eps=self.eps, theta=self.theta)
      ring.realize()
    self._ingest8_graph = GenericCUDAGraph(dev, _jit_ingest8)

    # Per-S batched ingest states for B > 1 verify (S * 8 rows in ONE pass, CUDAGraph captured)
    self._ingest_b_states: dict[int, tuple] = {}

    # Ingest state for prefill chunks (N_buf in {64, 256, 1024}, TinyJit cached)
    self._ingest_pf_meta = Tensor.zeros(4, dtype=dtypes.int32, device=dev).realize()
    self._ingest_pf_pb = Tensor.zeros(4, dtype=dtypes.int32, device=dev).realize()
    self._ingest_pf_jits: dict[int, TinyJit] = {}

    # Block draft states per batch size S in 1..max_batch
    self._draft_states: dict[int, tuple] = {}
    self.use_rejection_sampling: bool = bool(getenv("DFLASH2_REJECT", 1))
    self.use_bv: bool = bool(getenv("DFLASH2_BV", 0)) and self.use_rejection_sampling
    self._bv_nonce: int = 0
    self._last_cand_bufs: tuple[Tensor, Tensor] | None = None
    self._last_host_cands: tuple[ctypes.Array, ctypes.Array] | None = None
    self.use_lookup: bool = bool(getenv("SPEC_LOOKUP", 0))
    self.lookup_min_n: int = max(2, int(getenv("SPEC_LOOKUP_MIN_N", 4)))
    self._lookup = PromptLookupManager(self.max_batch, min_n=self.lookup_min_n)
    self._lookup_h_cids = (ctypes.c_int32 * (self.max_batch * DFLASH_DEPTH * 16))()
    self._lookup_h_cprobs = (ctypes.c_float * (self.max_batch * DFLASH_DEPTH * 16))()
    self.lookup_hits: int = 0
    self.lookup_queries: int = 0
    adapt_en = bool(getenv("DFLASH2_ADAPTIVE", 1))
    self.adaptive_b1: bool = adapt_en
    self._last_chances_b1: list[float] | None = None
    self.adaptive_b4: bool = adapt_en
    self._last_chances_b: list[list[float]] | None = None
    self.t_ver_counts: dict[int, int] = {2: 0, 4: 0, DFLASH_BLOCK: 0}
    self._step_ms_by_b: dict[int, dict[int, float]] = {
      1: {2: 32.9, 4: 42.1, 8: 54.6},
      2: {2: 47.5, 4: 60.2, 8: 77.5},
      3: {2: 55.3, 4: 74.9, 8: 91.1},
      4: {2: 62.4, 4: 81.1, 8: 104.2},
    }

  def _fp8_mm(self, w_fp8:Tensor, w_scale:Tensor, x:Tensor, M:int, O:int, I:int, pos_buf:Tensor|None=None) -> Tensor:
    if 1 <= M <= 4 and pos_buf is None:
      return cuda_dense_fp8_gemv(w_fp8, w_scale, x, M, O, I)
    return cuda_dense_fp8_gemm_tc(w_fp8, w_scale, x, M, O, I, pos_buf=pos_buf)

  def reset_slot(self, slot_id:int) -> None:
    self.ring_from[slot_id] = 0
    self.ring_end[slot_id] = 0
    self._lookup.reset_slot(slot_id)

  def make_prefill_on_taps(self, slot_id:int, prompt_ids:list[int], cut_points:list[int]|None=None):
    if self.use_lookup:
      self._lookup.set_slot_tokens(slot_id, prompt_ids)
    return lambda tb, sp, nt, _s=slot_id: self.ingest_taps(_s, tb, sp, nt, src_batch_idx=0)

  @property
  def ckpt_ring_bytes(self) -> int:
    return 5 * 2 * DFLASH_CKPT_TOK * 8 * 128 * 2

  def alloc_ring_ckpt(self) -> Tensor:
    return Tensor.zeros(self.ckpt_ring_bytes, dtype=dtypes.uint8, device=self.device).realize()

  def _copy_ring_ckpt(self, slot_id:int, ckpt_buf:Tensor, save_from:int, end_p:int, to_ckpt:bool) -> None:
    n_save = end_p - save_from
    if n_save <= 0: return
    assert n_save <= DFLASH_CKPT_TOK
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check
    dev = Device[self.device]
    dev.synchronize()
    stream = dev.streams[0]
    check(cuda.cuCtxSetCurrent(dev.context))
    def _ptr(t:Tensor) -> int:
      p = t.uop.buffer._buf
      return int(p.value) if hasattr(p, 'value') else int(p)
    ring_ptr = _ptr(self.ring_bf16)
    ckpt_ptr = _ptr(ckpt_buf)
    tok_bytes = 8 * 128 * 2
    slice_stride = DFLASH_WIN * tok_bytes
    slot_stride = 10 * slice_stride
    ckpt_slice_bytes = DFLASH_CKPT_TOK * tok_bytes
    r0 = save_from % DFLASH_WIN
    seg1 = min(n_save, DFLASH_WIN - r0)
    seg2 = n_save - seg1
    for sl in range(10):
      r_sl = ring_ptr + slot_id * slot_stride + sl * slice_stride
      c_sl = ckpt_ptr + sl * ckpt_slice_bytes
      if to_ckpt:
        check(cuda.cuMemcpyDtoDAsync_v2(c_sl, r_sl + r0 * tok_bytes, seg1 * tok_bytes, stream))
        if seg2 > 0: check(cuda.cuMemcpyDtoDAsync_v2(c_sl + seg1 * tok_bytes, r_sl, seg2 * tok_bytes, stream))
      else:
        check(cuda.cuMemcpyDtoDAsync_v2(r_sl + r0 * tok_bytes, c_sl, seg1 * tok_bytes, stream))
        if seg2 > 0: check(cuda.cuMemcpyDtoDAsync_v2(r_sl, c_sl + seg1 * tok_bytes, seg2 * tok_bytes, stream))
    check(cuda.cuStreamSynchronize(stream))

  def save_ring_ckpt(self, slot_id:int, dst_buf:Tensor) -> tuple[int, int]:
    end_p = self.ring_end[slot_id]
    from_p = self.ring_from[slot_id]
    n_save = min(max(0, end_p - from_p), DFLASH_CKPT_TOK)
    if n_save <= 0: return (0, 0)
    save_from = end_p - n_save
    self._copy_ring_ckpt(slot_id, dst_buf, save_from, end_p, to_ckpt=True)
    return (save_from, end_p)

  def restore_ring_ckpt(self, slot_id:int, src_buf:Tensor, save_from:int, end_p:int) -> None:
    if end_p <= save_from:
      self.reset_slot(slot_id)
      return
    self._copy_ring_ckpt(slot_id, src_buf, save_from, end_p, to_ckpt=False)
    self.ring_from[slot_id] = save_from
    self.ring_end[slot_id] = end_p

  def _get_ingest_pf_jit(self, n_buf:int) -> TinyJit:
    jf = self._ingest_pf_jits.get(n_buf)
    if jf is None:
      @TinyJit
      def _jit_pf(taps_bf16:Tensor):
        x = taps_bf16.reshape(n_buf, 4 * self.hidden_size).float()
        c1 = self._fp8_mm(self.fc_fp8, self.fc_scale, x, n_buf, self.hidden_size, 4 * self.hidden_size, pos_buf=self._ingest_pf_pb)
        ctx = cuda_rmsnorm(c1, self.hnorm, self.eps, pos_buf=self._ingest_pf_pb)
        ring = self.ring_bf16
        for li, layer in enumerate(self.layers):
          kv = self._fp8_mm(layer.kv_fp8, layer.kv_scale, ctx, n_buf, 2048, self.hidden_size, pos_buf=self._ingest_pf_pb)
          ring = cuda_dflash2_ctx_kv(kv, layer.k_norm, ring, self._ingest_pf_meta, li, eps=self.eps, theta=self.theta)
        ring.realize()
      jf = self._ingest_pf_jits[n_buf] = _jit_pf
    return jf

  def ingest_taps(self, slot_id:int, taps_bf16:Tensor, pos0:int, n_valid:int, src_batch_idx:int=0) -> None:
    if n_valid <= 0: return
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check
    if pos0 == 0 or pos0 > self.ring_end[slot_id] or self.ring_end[slot_id] == 0:
      self.ring_from[slot_id] = pos0
    row_bytes = 4 * self.hidden_size * 2
    if n_valid <= DFLASH_BLOCK:
      dev = Device[self.device]
      stream = dev.streams[0]
      check(cuda.cuCtxSetCurrent(dev.context))
      src_base = taps_bf16.uop.buffer._buf
      src_ptr = (int(src_base.value) if hasattr(src_base, 'value') else int(src_base)) + src_batch_idx * int(taps_bf16.shape[1]) * row_bytes
      dst_base = self._ingest8_taps.uop.buffer._buf
      dst_ptr = int(dst_base.value) if hasattr(dst_base, 'value') else int(dst_base)
      check(cuda.cuMemcpyDtoDAsync_v2(dst_ptr, src_ptr, n_valid * row_bytes, stream))
      self._ingest8_h_meta[0] = int(slot_id)
      self._ingest8_h_meta[1] = int(pos0)
      self._ingest8_h_meta[2] = int(n_valid)
      self._ingest8_h_meta[3] = 0
      check(cuda.cuMemcpyHtoDAsync_v2(self._ingest8_meta.uop.buffer._buf, ctypes.addressof(self._ingest8_h_meta), 16, stream))
      self._ingest8_graph.run()
    else:
      assert src_batch_idx == 0 and int(taps_bf16.shape[0]) == 1
      n_buf = int(taps_bf16.shape[1])
      assert n_valid <= n_buf
      cuda_write_i32_buf(self._ingest_pf_pb, (0, int(n_valid), 0, 0))
      cuda_write_i32_buf(self._ingest_pf_meta, (int(slot_id), int(pos0), int(n_valid), 0))
      self._get_ingest_pf_jit(n_buf)(taps_bf16)
    self.ring_end[slot_id] = pos0 + n_valid

  def _ensure_ingest_b_state(self, S:int):
    st = self._ingest_b_states.get(S)
    if st is None:
      dev = self.device
      M_b = S * DFLASH_BLOCK
      taps_buf = Tensor.zeros(M_b, 4, self.hidden_size, dtype=dtypes.bfloat16, device=dev).realize()
      meta_buf = Tensor.zeros(S * 3, dtype=dtypes.int32, device=dev).realize()
      h_meta = (ctypes.c_int32 * (S * 3))()
      @TinyJit
      def _jit_ingest_b():
        x = taps_buf.reshape(M_b, 4 * self.hidden_size).float()
        ctx = cuda_rmsnorm(self._fp8_mm(self.fc_fp8, self.fc_scale, x, M_b, self.hidden_size, 4 * self.hidden_size), self.hnorm, self.eps)
        ring = self.ring_bf16
        for li, layer in enumerate(self.layers):
          kv = self._fp8_mm(layer.kv_fp8, layer.kv_scale, ctx, M_b, 2048, self.hidden_size)
          ring = cuda_dflash2_ctx_kv_batch(kv, layer.k_norm, ring, meta_buf, li, eps=self.eps, theta=self.theta)
        ring.realize()
      graph = GenericCUDAGraph(dev, _jit_ingest_b)
      st = (graph, taps_buf, meta_buf, h_meta)
      self._ingest_b_states[S] = st
    return st

  def ingest_taps_batch(self, slot_ids:list[int], taps_bf16:Tensor, anchors:list[int], n_keeps:list[int]) -> None:
    S_src = int(taps_bf16.shape[0])
    t_ver_src = int(taps_bf16.shape[1])
    assert S_src >= 2 and 1 <= t_ver_src <= DFLASH_BLOCK
    graph, taps_buf, meta_buf, h_meta = self._ensure_ingest_b_state(S_src)
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check
    dev = Device[self.device]
    stream = dev.streams[0]
    check(cuda.cuCtxSetCurrent(dev.context))
    row_bytes = 4 * self.hidden_size * 2
    src_base = taps_bf16.uop.buffer._buf
    src_ptr = int(src_base.value) if hasattr(src_base, 'value') else int(src_base)
    dst_base = taps_buf.uop.buffer._buf
    dst_ptr = int(dst_base.value) if hasattr(dst_base, 'value') else int(dst_base)
    if t_ver_src == DFLASH_BLOCK:
      check(cuda.cuMemcpyDtoDAsync_v2(dst_ptr, src_ptr, S_src * DFLASH_BLOCK * row_bytes, stream))
    else:
      for s in range(S_src):
        check(cuda.cuMemcpyDtoDAsync_v2(
          dst_ptr + s * DFLASH_BLOCK * row_bytes, src_ptr + s * t_ver_src * row_bytes, t_ver_src * row_bytes, stream))
    for s in range(S_src):
      h_meta[s * 3 + 0] = s
      h_meta[s * 3 + 1] = 0
      h_meta[s * 3 + 2] = 0
    packed = (S_src == len(slot_ids))
    for idx, (slot, pos0, nv) in enumerate(zip(slot_ids, anchors, n_keeps)):
      if nv <= 0: continue
      if pos0 == 0 or pos0 > self.ring_end[slot] or self.ring_end[slot] == 0:
        self.ring_from[slot] = pos0
      si = idx if packed else slot
      h_meta[si * 3 + 0] = int(slot)
      h_meta[si * 3 + 1] = int(pos0)
      h_meta[si * 3 + 2] = int(nv)
      self.ring_end[slot] = pos0 + nv
    check(cuda.cuMemcpyHtoDAsync_v2(meta_buf.uop.buffer._buf, ctypes.addressof(h_meta), S_src * 12, stream))
    graph.run()

  def _ensure_draft_state(self, S:int):
    st = self._draft_states.get(S)
    if st is None:
      dev = self.device
      M = S * DFLASH_BLOCK
      M_draft = S * DFLASH_DEPTH
      ids_buf = Tensor.zeros(M, dtype=dtypes.int32, device=dev).realize()
      bpos_buf = Tensor.zeros(M, dtype=dtypes.int32, device=dev).realize()
      slot_meta_buf = Tensor.zeros(S, 3, dtype=dtypes.int32, device=dev).realize()
      anchors_buf = Tensor.zeros(S, dtype=dtypes.int32, device=dev).realize()
      keys_buf = Tensor.zeros(S, 4, dtype=dtypes.int32, device=dev).realize()
      walks_buf = Tensor.zeros(S, DFLASH_BLOCK, dtype=dtypes.int32, device=dev).realize()
      chances_buf = Tensor.zeros(S, DFLASH_BLOCK, dtype=dtypes.float32, device=dev).realize()
      cand_ids_buf = Tensor.zeros(S, DFLASH_DEPTH, 16, dtype=dtypes.int32, device=dev).realize()
      cand_probs_buf = Tensor.zeros(S, DFLASH_DEPTH, 16, dtype=dtypes.float32, device=dev).realize()

      h_ids = (ctypes.c_int32 * M)()
      h_bpos = (ctypes.c_int32 * M)()
      h_smeta = (ctypes.c_int32 * (S * 3))()
      h_anc = (ctypes.c_int32 * S)()
      h_keys = (ctypes.c_int32 * (S * 4))()
      h_walks = (ctypes.c_int32 * M)()
      h_chances = (ctypes.c_float * M)()
      h_cids = (ctypes.c_int32 * (S * DFLASH_DEPTH * 16))()
      h_cprobs = (ctypes.c_float * (S * DFLASH_DEPTH * 16))()

      target = self.target
      enw = target._token_embd_norm_w_f32
      if self._short_to_full is not None and self._short_out_fp8_w is not None and self._short_out_fp8_s is not None:
        out_fp8_w, out_fp8_s = self._short_out_fp8_w, self._short_out_fp8_s
        head_v_pad, head_v_real, head_s2f = self._short_v_pad, self._short_v, self._short_to_full
      else:
        out_fp8_w = target.output.fp8_weight if target.output.fp8_weight is not None else self._full_out_fp8_w
        out_fp8_s = target.output.fp8_scale if target.output.fp8_scale is not None else self._full_out_fp8_s
        head_v_pad, head_v_real, head_s2f = self.v_pad, self.vocab_size, None

      @TinyJit
      def _jit_draft():
        x = target.token_embd(ids_buf).float()
        x = cuda_rmsnorm(x, enw, target.config.norm_eps)
        for li, layer in enumerate(self.layers):
          y = cuda_rmsnorm(x, layer.in_norm, self.eps)
          dyn = self._fp8_mm(layer.a_proj_fp8, layer.a_proj_scale, y, M, 576, self.hidden_size)
          y2 = cuda_dflash2_conv(y, dyn, layer.a_base, which=0)
          qkv = self._fp8_mm(layer.qkv_fp8, layer.qkv_scale, y2, M, 6144, self.hidden_size)
          q, kb, vb = cuda_dflash2_block_qkv(qkv, layer.q_norm, layer.k_norm, bpos_buf, eps=self.eps, theta=self.theta)
          att = cuda_dflash2_attn(q, kb, vb, self.ring_bf16, slot_meta_buf, li)
          a = self._fp8_mm(layer.o_fp8, layer.o_scale, att, M, self.hidden_size, 4096)
          x = cuda_dflash2_conv(a, dyn, layer.a_base, which=1, res=x)

          y = cuda_rmsnorm(x, layer.post_norm, self.eps)
          dyn = self._fp8_mm(layer.m_proj_fp8, layer.m_proj_scale, y, M, 576, self.hidden_size)
          y2 = cuda_dflash2_conv(y, dyn, layer.m_base, which=0)
          gu = self._fp8_mm(layer.gu_fp8, layer.gu_scale, y2, M, 2 * self.inter_size, self.hidden_size)
          act = cuda_dflash2_swiglu(gu)
          a = self._fp8_mm(layer.down_fp8, layer.down_scale, act, M, self.hidden_size, self.inter_size)
          x = cuda_dflash2_conv(a, dyn, layer.m_base, which=1, res=x)

        y = cuda_rmsnorm(x, self.norm, self.eps)
        y_draft = y.reshape(S, DFLASH_BLOCK, self.hidden_size)[:, 1:, :].contiguous().reshape(M_draft, self.hidden_size)
        if out_fp8_w is not None and out_fp8_s is not None:
          logits = self._fp8_mm(out_fp8_w, out_fp8_s, y_draft, M_draft, head_v_pad, self.hidden_size)
        else:
          logits = target.output(y_draft).float()
        g = self._fp8_mm(self.hproj_fp8, self.hproj_scale, y_draft, M_draft, self.rank, self.hidden_size)
        walks, chances, c_ids, c_probs = cuda_dflash2_top16_select(
          logits, g, anchors_buf, self.pred_bf16, self.succ_bf16, keys_buf,
          vocab_size=head_v_real, cap=self.cap, walks_buf=walks_buf, chances_buf=chances_buf,
          cand_ids_buf=cand_ids_buf, cand_probs_buf=cand_probs_buf, short_to_full=head_s2f,
          bv_ctx_chances=self.use_bv)
        Tensor.realize(walks, chances, c_ids, c_probs)

      dgraph = GenericCUDAGraph(dev, _jit_draft)
      st = (dgraph, ids_buf, bpos_buf, slot_meta_buf, anchors_buf, keys_buf, walks_buf, chances_buf,
            cand_ids_buf, cand_probs_buf, h_ids, h_bpos, h_smeta, h_anc, h_keys, h_walks, h_chances,
            h_cids, h_cprobs)
      self._draft_states[S] = st
    return st

  def draft_blocks(self, slot_ids:list[int], pending_toks:list[int], anchors:list[int],
                   temps:list[float], seeds:list[int]) -> list[list[int]]:
    assert 1 <= len(slot_ids) <= self.max_batch
    S = len(slot_ids)
    (dgraph, ids_buf, bpos_buf, slot_meta_buf, anchors_buf, keys_buf, walks_buf, chances_buf,
     cand_ids_buf, cand_probs_buf, h_ids, h_bpos, h_smeta, h_anc, h_keys, h_walks, h_chances,
     h_cids, h_cprobs) = self._ensure_draft_state(S)

    for si, (slot, pend, anc, tp, sd) in enumerate(zip(slot_ids, pending_toks, anchors, temps, seeds)):
      assert self.ring_end[slot] == anc, f"DFlash2 context gap on slot {slot}: ring_end={self.ring_end[slot]} != anchor={anc}"
      base_r = si * DFLASH_BLOCK
      h_ids[base_r] = int(pend)
      h_bpos[base_r] = int(anc)
      for t in range(1, DFLASH_BLOCK):
        h_ids[base_r + t] = MASK_TOKEN_ID
        h_bpos[base_r + t] = int(anc + t)
      h_smeta[si * 3 + 0] = int(slot)
      h_smeta[si * 3 + 1] = int(anc)
      h_smeta[si * 3 + 2] = int(self.ring_from[slot])
      h_anc[si] = int(pend)
      inv_t = (1.0 / float(tp)) if float(tp) > 1e-6 else 0.0
      lo, hi = _u64_to_i32_pair(sd)
      h_keys[si * 4 + 0] = lo
      h_keys[si * 4 + 1] = hi
      h_keys[si * 4 + 2] = _f32_to_i32(inv_t)
      h_keys[si * 4 + 3] = int(anc + 1)

    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check
    dev = Device[self.device]
    stream = dev.streams[0]
    check(cuda.cuCtxSetCurrent(dev.context))
    M = S * DFLASH_BLOCK
    check(cuda.cuMemcpyHtoDAsync_v2(ids_buf.uop.buffer._buf, ctypes.addressof(h_ids), M * 4, stream))
    check(cuda.cuMemcpyHtoDAsync_v2(bpos_buf.uop.buffer._buf, ctypes.addressof(h_bpos), M * 4, stream))
    check(cuda.cuMemcpyHtoDAsync_v2(slot_meta_buf.uop.buffer._buf, ctypes.addressof(h_smeta), S * 12, stream))
    check(cuda.cuMemcpyHtoDAsync_v2(anchors_buf.uop.buffer._buf, ctypes.addressof(h_anc), S * 4, stream))
    check(cuda.cuMemcpyHtoDAsync_v2(keys_buf.uop.buffer._buf, ctypes.addressof(h_keys), S * 16, stream))
    dgraph.run()
    want_chances = self.adaptive_b1 if S == 1 else self.adaptive_b4
    check(cuda.cuMemcpyDtoHAsync_v2(ctypes.addressof(h_walks), walks_buf.uop.buffer._buf, M * 4, stream))
    if want_chances:
      check(cuda.cuMemcpyDtoHAsync_v2(ctypes.addressof(h_chances), chances_buf.uop.buffer._buf, M * 4, stream))
    if self.use_bv:
      c_bytes = S * DFLASH_DEPTH * 16 * 4
      check(cuda.cuMemcpyDtoHAsync_v2(ctypes.addressof(h_cids), cand_ids_buf.uop.buffer._buf, c_bytes, stream))
      check(cuda.cuMemcpyDtoHAsync_v2(ctypes.addressof(h_cprobs), cand_probs_buf.uop.buffer._buf, c_bytes, stream))
    check(cuda.cuStreamSynchronize(stream))

    self._last_cand_bufs = (cand_ids_buf, cand_probs_buf)
    self._last_host_cands = (h_cids, h_cprobs) if self.use_bv else None
    if S == 1:
      self._last_chances_b1 = [float(h_chances[t]) for t in range(DFLASH_BLOCK)] if want_chances else None
      self._last_chances_b = None
      return [[int(h_walks[t]) for t in range(DFLASH_BLOCK)]]
    self._last_chances_b1 = None
    if want_chances:
      self._last_chances_b = [[float(h_chances[si * DFLASH_BLOCK + t]) for t in range(DFLASH_BLOCK)] for si in range(S)]
    else:
      self._last_chances_b = None
    return [[int(h_walks[si * DFLASH_BLOCK + t]) for t in range(DFLASH_BLOCK)] for si in range(S)]

  def _write_lookup_onehot(self, S:int, slot_hits:list[tuple[int, list[int]]]) -> tuple[Tensor, Tensor]:
    st = self._ensure_draft_state(S)
    cand_ids_buf, cand_probs_buf = st[8], st[9]
    h_cids_st, h_cprobs_st = st[17], st[18]
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check
    dev = Device[self.device]
    stream = dev.streams[0]
    check(cuda.cuCtxSetCurrent(dev.context))
    def _ptr(t:Tensor) -> int:
      p = t.uop.buffer._buf
      return int(p.value) if hasattr(p, 'value') else int(p)
    ids_base = _ptr(cand_ids_buf)
    pr_base = _ptr(cand_probs_buf)
    slot_elems = DFLASH_DEPTH * 16
    slot_bytes = slot_elems * 4
    h_ids, h_pr = self._lookup_h_cids, self._lookup_h_cprobs
    for si, hit in slot_hits:
      base = si * slot_elems
      for d in range(DFLASH_DEPTH):
        off = base + d * 16
        h_ids[off] = int(hit[d])
        h_pr[off] = 1.0
        h_cids_st[off] = int(hit[d])
        h_cprobs_st[off] = 1.0
        for c in range(1, 16):
          h_ids[off + c] = 0
          h_pr[off + c] = 0.0
          h_cids_st[off + c] = 0
          h_cprobs_st[off + c] = 0.0
      check(cuda.cuMemcpyHtoDAsync_v2(ids_base + si * slot_bytes, ctypes.addressof(h_ids) + si * slot_bytes, slot_bytes, stream))
      check(cuda.cuMemcpyHtoDAsync_v2(pr_base + si * slot_bytes, ctypes.addressof(h_pr) + si * slot_bytes, slot_bytes, stream))
    if self.use_bv:
      self._last_host_cands = (h_cids_st, h_cprobs_st)
    return cand_ids_buf, cand_probs_buf

  def speculative_step_slots(self, slot_ids:list[int], pending_toks:list[int], anchors:list[int],
                             temps:list[float], seeds:list[int],
                             profile:bool=False,
                             eos_ids:set[int]|None=None,
                             max_emits:list[int]|None=None) -> tuple[list[list[int]], list[int], list[int], list[int], dict[str, float]|None]:
    dev = Device[self.device]
    B_cur = len(slot_ids)
    is_b1 = (B_cur == 1)
    want_adapt = (self.adaptive_b1 if is_b1 else self.adaptive_b4)
    t_s0 = time.perf_counter() if (profile or want_adapt) else 0.0
    t0 = t_s0
    hits: list[list[int]|None] | None = None
    all_hit = False
    if self.use_lookup:
      hits = [self._lookup.query(slot, pend, draft_len=DFLASH_DEPTH) for slot, pend in zip(slot_ids, pending_toks)]
      self.lookup_queries += B_cur
      n_hit = sum(1 for h in hits if h is not None)
      self.lookup_hits += n_hit
      all_hit = (n_hit == B_cur)
    use_bv = bool(self.use_bv and self.use_rejection_sampling)
    if use_bv:
      self._bv_nonce += 1
      nc = self._bv_nonce
      draft_seeds = [_bv_mix64(sd ^ 0xD4F1A542B10C73E1 ^ ((nc << 16) ^ anc)) for sd, anc in zip(seeds, anchors)]
      verify_seeds = [_bv_mix64(sd ^ 0x9E3779B97F4A7C15 ^ ((nc << 16) ^ anc)) for sd, anc in zip(seeds, anchors)]
      host_bv_seeds = [_bv_mix64(sd ^ 0xC6BC279692B5C323 ^ ((nc << 16) ^ anc)) for sd, anc in zip(seeds, anchors)]
    else:
      draft_seeds = seeds
      verify_seeds = seeds
      host_bv_seeds = seeds
    if all_hit and hits is not None:
      walks = [[int(pend)] + h for pend, h in zip(pending_toks, hits) if h is not None]
      if self.use_rejection_sampling:
        self._last_cand_bufs = self._write_lookup_onehot(B_cur, [(si, h) for si, h in enumerate(hits) if h is not None])
      self._last_chances_b1 = [1.0] * DFLASH_BLOCK if is_b1 else None
      self._last_chances_b = [[1.0] * DFLASH_BLOCK for _ in range(B_cur)] if not is_b1 else None
    else:
      walks = self.draft_blocks(slot_ids, pending_toks, anchors, temps, draft_seeds)
      if hits is not None:
        slot_hits = [(si, h) for si, h in enumerate(hits) if h is not None]
        if slot_hits:
          for si, h in slot_hits:
            walks[si] = [int(pending_toks[si])] + h
            if self._last_chances_b is not None:
              self._last_chances_b[si] = [1.0] * DFLASH_BLOCK
          if self.use_rejection_sampling:
            self._last_cand_bufs = self._write_lookup_onehot(B_cur, slot_hits)
    t1 = time.perf_counter() if profile else 0.0
    t_ver = DFLASH_BLOCK
    kv_ms = max(anchors) * (0.00012 * B_cur)
    step_ms_map = self._step_ms_by_b.setdefault(B_cur, {2: 48.0, 4: 66.0, 8: 88.0})
    if is_b1 and self.adaptive_b1 and self._last_chances_b1 is not None:
      ch = self._last_chances_b1
      p_cum = 1.0
      ek = 1.0
      e_keep: dict[int, float] = {}
      for j in range(1, DFLASH_BLOCK):
        p_cum *= ch[j]
        ek += p_cum
        if j + 1 in (2, 4, DFLASH_BLOCK):
          e_keep[j + 1] = ek
      t_ver = max((2, 4, DFLASH_BLOCK), key=lambda k: e_keep[k] / max(step_ms_map[k] + kv_ms, 1.0))
    elif not is_b1 and self.adaptive_b4 and self._last_chances_b is not None:
      total_ek = {2: 0.0, 4: 0.0, DFLASH_BLOCK: 0.0}
      for ch in self._last_chances_b:
        p_cum = 1.0
        ek = 1.0
        for j in range(1, DFLASH_BLOCK):
          p_cum *= ch[j]
          ek += p_cum
          if j + 1 in total_ek:
            total_ek[j + 1] += ek
      t_ver = max((2, 4, DFLASH_BLOCK), key=lambda k: total_ek[k] / max(step_ms_map[k] + kv_ms, 1.0))
    self.t_ver_counts[t_ver] = self.t_ver_counts.get(t_ver, 0) + 1
    walks_use = [w[:t_ver] for w in walks] if t_ver < DFLASH_BLOCK else walks
    if self.use_rejection_sampling and self._last_cand_bufs is not None:
      ci_src, cp_src = self._last_cand_bufs
    else:
      ci_src, cp_src = None, None
    bv_active = bool(use_bv and ci_src is not None and cp_src is not None and self._last_host_cands is not None)
    target_outs, taps_buf = self.target.verify_step_slots(
      slot_ids, walks_use, anchors, temps, seeds=verify_seeds, t_ver=t_ver,
      cand_ids_src=ci_src, cand_probs_src=cp_src, bv=bv_active)
    t2 = time.perf_counter() if profile else 0.0

    emitted: list[list[int]] = []
    new_pendings: list[int] = []
    new_positions: list[int] = []
    n_keeps: list[int] = []
    max_acc = t_ver - 1
    if bv_active and self._last_host_cands is not None:
      h_cids, h_cprobs = self._last_host_cands
      slot_cand_stride = DFLASH_DEPTH * 16
      for i in range(B_cur):
        c_off = i * slot_cand_stride
        me = max_emits[i] if max_emits is not None else t_ver
        em_i = block_verify_slot(
          walk=walks_use[i], bv_rows=target_outs[i],
          cand_ids=h_cids[c_off:c_off + max_acc * 16],
          cand_probs=h_cprobs[c_off:c_off + max_acc * 16],
          t_ver=t_ver, host_seed=host_bv_seeds[i],
          eos_ids=eos_ids, max_emit=me)
        nk = len(em_i)
        bonus = em_i[-1]
        emitted.append(em_i)
        new_pendings.append(bonus)
        new_positions.append(anchors[i] + nk)
        n_keeps.append(nk)
        if self.use_lookup:
          self._lookup.append_slot_tokens(slot_ids[i], [pending_toks[i]] + em_i[:-1])
    else:
      for i in range(B_cur):
        w = walks_use[i]
        tout = target_outs[i]
        acc = 0
        while acc < max_acc and tout[acc] == w[acc + 1]:
          if eos_ids is not None and w[acc + 1] in eos_ids:
            break
          if max_emits is not None and acc + 1 >= max_emits[i]:
            break
          acc += 1
        nk = acc + 1
        bonus = tout[acc]
        emitted.append(w[1:1 + acc] + [bonus])
        new_pendings.append(bonus)
        new_positions.append(anchors[i] + nk)
        n_keeps.append(nk)
        if self.use_lookup:
          self._lookup.append_slot_tokens(slot_ids[i], [pending_toks[i]] + emitted[-1][:-1])

    self.target.rewind_conv_states(slot_ids, n_keeps, t_ver=t_ver)
    if profile: dev.synchronize()
    t3 = time.perf_counter() if profile else 0.0
    if is_b1:
      self.ingest_taps(slot_ids[0], taps_buf, anchors[0], n_keeps[0], src_batch_idx=0)
    else:
      self.ingest_taps_batch(slot_ids, taps_buf, anchors, n_keeps)
    if profile: dev.synchronize()
    t4 = time.perf_counter() if (profile or want_adapt) else 0.0
    if want_adapt and not all_hit and max(anchors) < 4096:
      dt_base = (t4 - t_s0) * 1e3 - kv_ms
      if 10.0 <= dt_base <= 500.0:
        step_ms_map[t_ver] = 0.85 * step_ms_map[t_ver] + 0.15 * dt_base
    prof = None
    if profile:
      prof = {
        "draft_ms": (t1 - t0) * 1e3,
        "verify_ms": (t2 - t1) * 1e3,
        "rewind_ms": (t3 - t2) * 1e3,
        "ingest_ms": (t4 - t3) * 1e3,
        "total_ms": (t4 - t0) * 1e3,
        "t_ver": float(t_ver),
      }
    return emitted, new_pendings, new_positions, n_keeps, prof

  def warmup_dflash2(self) -> None:
    dummy_taps = Tensor.zeros(1, DFLASH_BLOCK, 4, self.hidden_size, dtype=dtypes.bfloat16, device=self.device).realize()
    for _ in range(3):
      self.reset_slot(0)
      self.ingest_taps(0, dummy_taps, 0, 1, src_batch_idx=0)
    # Warm prefill tap-capture JITs + prefill ingest JITs (cs_tiny=64, cs_small=256, cs=1024/2048)
    cs = getenv("CUDA_PREFILL_CHUNK", 1024)
    cs_small = getenv("CUDA_PREFILL_CHUNK_SMALL", 256)
    cs_tiny = getenv("CUDA_PREFILL_CHUNK_TINY", 64)
    def _on_taps_warm(tb:Tensor, sp:int, nt:int): self.ingest_taps(0, tb, sp, nt, src_batch_idx=0)
    if 0 < cs_tiny < cs_small and cs_tiny < cs and self.target.max_context > 32:
      tiny_len = min(16, cs_tiny)
      for _ in range(3):
        self.reset_slot(0)
        _ = self.target.prefill_slot([0] * tiny_len, 0, 0, temperature=0.0, chunk_size=cs, on_taps=_on_taps_warm)
    if 0 < cs_small < cs and self.target.max_context > (cs_tiny + 32):
      small_len = min((cs_tiny + 16) if (0 < cs_tiny < cs_small) else 32, cs_small)
      for _ in range(3):
        self.reset_slot(0)
        _ = self.target.prefill_slot([0] * small_len, 0, 0, temperature=0.0, chunk_size=cs, on_taps=_on_taps_warm)
    large_len = min((cs_small + 32) if (0 < cs_small < cs) else 32, max(self.target.max_context - 8, 16))
    for _ in range(3):
      self.reset_slot(0)
      _ = self.target.prefill_slot([0] * large_len, 0, 0, temperature=0.0, chunk_size=cs, on_taps=_on_taps_warm)
    for _ in range(3):
      self.target.rewind_conv_states([0], [3], t_ver=DFLASH_BLOCK)
    dev = Device[self.device]
    for b_sz in range(1, self.max_batch + 1):
      bs = list(range(b_sz))
      for _ in range(3):
        for s in bs: self.ring_from[s], self.ring_end[s] = 0, 1
        _ = self.draft_blocks(bs, [100 + s for s in bs], [1] * b_sz, [1.0] * b_sz, [0] * b_sz)
      dr_samples: list[float] = []
      for rep in range(3):
        dev.synchronize()
        t_dr0 = time.perf_counter()
        for s in bs: self.ring_from[s], self.ring_end[s] = 0, 1
        _ = self.draft_blocks(bs, [100 + s + rep for s in bs], [1] * b_sz, [1.0] * b_sz, [0] * b_sz)
        dev.synchronize()
        dr_samples.append((time.perf_counter() - t_dr0) * 1e3)
      dr_samples.sort()
      dr_ms = dr_samples[1]
      ci_src, cp_src = (self._last_cand_bufs if self.use_rejection_sampling else (None, None))
      cal_map: dict[int, float] = {}
      for t_v in (2, 4, DFLASH_BLOCK):
        for _ in range(3):
          blks = [[100 + s * 31 + t * 7 for t in range(t_v)] for s in bs]
          _, taps_b = self.target.verify_step_slots(
            bs, blks, [1] * b_sz, [1.0] * b_sz, seeds=[0] * b_sz, t_ver=t_v,
            cand_ids_src=ci_src, cand_probs_src=cp_src, bv=self.use_bv)
          if b_sz >= 2:
            self.ingest_taps_batch(bs, taps_b, [1] * b_sz, [1] * b_sz)
        v_samples: list[float] = []
        for rep in range(3):
          blks = [[100 + s * 31 + t * 7 + rep * 3 for t in range(t_v)] for s in bs]
          dev.synchronize()
          t_v0 = time.perf_counter()
          _, taps_b = self.target.verify_step_slots(
            bs, blks, [1] * b_sz, [1.0] * b_sz, seeds=[0] * b_sz, t_ver=t_v,
            cand_ids_src=ci_src, cand_probs_src=cp_src, bv=self.use_bv)
          self.target.rewind_conv_states(bs, [1] * b_sz, t_ver=t_v)
          if b_sz == 1: self.ingest_taps(0, taps_b, 1, 1, src_batch_idx=0)
          else: self.ingest_taps_batch(bs, taps_b, [1] * b_sz, [1] * b_sz)
          dev.synchronize()
          v_samples.append((time.perf_counter() - t_v0) * 1e3)
        v_samples.sort()
        tot_ms = dr_ms + v_samples[1]
        if 10.0 <= tot_ms <= 500.0: cal_map[t_v] = round(tot_ms, 1)
      if len(cal_map) == 3:
        self._step_ms_by_b[b_sz] = cal_map
    for s in range(self.max_batch):
      self.reset_slot(s)
    dev.synchronize()
