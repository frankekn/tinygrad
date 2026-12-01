from __future__ import annotations
import ctypes, gc, json, pathlib, struct, time
import numpy as np
from tinygrad import Tensor, TinyJit, Device, dtypes, nn
from tinygrad.helpers import getenv
from tinygrad.llm.cuda_kernels import (
  quantize_bf16_to_fp8_rowwise, unpack_bf16x_to_bf16, cuda_dense_fp8_gemv, cuda_dense_fp8_gemm_tc, cuda_rmsnorm,
  cuda_dflash2_swiglu, cuda_eagle_eh_fuse, cuda_eagle_kv_ingest, cuda_eagle_rope_kv_attn,
  cuda_eagle_top16_sample, GenericCUDAGraph,
)

EAGLE_WIN = 2048
EAGLE_CKPT_TOK = 1024
EAGLE_DEFAULT_VOCAB = 32768


def _f32_to_i32(x:float) -> int:
  return struct.unpack("<i", struct.pack("<f", float(x)))[0]


def _u64_to_i32_pair(v:int) -> tuple[int, int]:
  u = int(v) & 0xffffffffffffffff
  lo = u & 0xffffffff
  hi = (u >> 32) & 0xffffffff
  return (lo if lo < 0x80000000 else lo - 0x100000000,
          hi if hi < 0x80000000 else hi - 0x100000000)


class TinyEagleDrafter:
  """TinyGrad-native 1-layer EAGLE-3 autoregressive drafter with compact 32k FP8 head & lossless rejection sampling."""
  end_of_prompt_ring_lag: int = 1
  def __init__(self, target, weights:dict[str, Tensor], cfg:dict):
    self.target = target
    assert target._pos_buf is not None, "target must have CUDA fast path enabled"
    self.device: str = target._pos_buf.device
    self.max_batch: int = max(int(target.max_batch), 1)
    self.hidden_size: int = int(cfg.get("hidden_size", target.config.dim))
    self.inter_size: int = int(cfg.get("intermediate_size", 4608))
    self.draft_vocab: int = int(cfg.get("vocab_size", EAGLE_DEFAULT_VOCAB))
    self.eps: float = float(cfg.get("rms_norm_eps", 1e-6))
    self.theta: float = float(cfg.get("rope_theta", 1000000.0))
    self.cap: float = float(cfg.get("logit_softcap", target.config.logit_softcap))
    self.default_t_ver: int = int(getenv("EAGLE_TVER", int(cfg.get("default_t_ver", 12))))
    self.adaptive: bool = bool(getenv("EAGLE_ADAPTIVE", 1))
    self._step_ms_by_b: dict[int, dict[int, float]] = {}
    self._p_acc_ema: list[float] = [0.72] * self.max_batch
    assert self.hidden_size == int(target.config.dim) == 2304
    assert self.draft_vocab % 2048 == 0 and self.draft_vocab // 2048 <= 16
    dev = self.device

    def _to_fp8(t:Tensor) -> tuple[Tensor, Tensor]:
      w_bf = t.to(dev).cast(dtypes.bfloat16).contiguous().realize()
      rows, I = int(w_bf.shape[0]), int(w_bf.shape[1])
      w_fp8, w_sc = quantize_bf16_to_fp8_rowwise(w_bf, dtypes.bfloat16, rows, I)
      Tensor.realize(w_fp8, w_sc)
      del w_bf
      return w_fp8, w_sc

    def _to_f32(t:Tensor) -> Tensor:
      return t.to(dev).float().contiguous().realize()

    self.fc_fp8, self.fc_scale = _to_fp8(weights["fc.weight"])
    self.eh_fp8, self.eh_scale = _to_fp8(weights["eh_proj.weight"])
    self.qkv_fp8, self.qkv_scale = _to_fp8(weights["layer.qkv.weight"])
    self.kv_fp8 = self.qkv_fp8[3072:5120].contiguous().realize()
    self.kv_scale = self.qkv_scale[3072:5120].contiguous().realize()
    self.o_fp8, self.o_scale = _to_fp8(weights["layer.o.weight"])
    self.gu_fp8, self.gu_scale = _to_fp8(weights["layer.gu.weight"])
    self.down_fp8, self.down_scale = _to_fp8(weights["layer.down.weight"])

    self.hnorm = _to_f32(weights["hnorm.weight"])
    self.enorm = _to_f32(weights["enorm.weight"])
    self.in_norm = _to_f32(weights["layer.in_norm.weight"])
    self.post_norm = _to_f32(weights["layer.post_norm.weight"])
    self.q_norm = _to_f32(weights["layer.q_norm.weight"])
    self.k_norm = _to_f32(weights["layer.k_norm.weight"])
    self.norm = _to_f32(weights["norm.weight"])

    self.short_to_full = weights["short_to_full"].to(dev).cast(dtypes.int32).contiguous().realize()
    assert int(self.short_to_full.shape[0]) == self.draft_vocab

    # Compact 32k LM head sliced directly from target.output weights (zero extra disk storage!)
    if target.output.fp8_weight is not None and target.output.fp8_scale is not None:
      idx_np = self.short_to_full.numpy().astype(np.int64)
      w_all = target.output.fp8_weight.numpy()
      s_all = target.output.fp8_scale.numpy()
      self.head_fp8 = Tensor(np.ascontiguousarray(w_all[idx_np]), device=dev).realize()
      self.head_scale = Tensor(np.ascontiguousarray(s_all[idx_np]), device=dev).realize()
      del w_all, s_all
    elif target.output.bf16x is not None:
      w_bf16 = unpack_bf16x_to_bf16(*target.output.bf16x).realize()
      w_sub = w_bf16[self.short_to_full].contiguous().realize()
      self.head_fp8, self.head_scale = quantize_bf16_to_fp8_rowwise(w_sub, dtypes.bfloat16, self.draft_vocab, self.hidden_size)
      Tensor.realize(self.head_fp8, self.head_scale)
      del w_sub, w_bf16
      gc.collect()
      Device[dev].allocator.free_cache()
    else:
      raise AssertionError("EAGLE drafter requires target.output.fp8_weight or target.output.bf16x")

    # 1-layer causal KV ring: (max_batch, 2, 2048, 8, 128) bf16 = 8.39 MB/slot!
    self.ring_bf16 = Tensor.zeros(self.max_batch, 2, EAGLE_WIN, 8, 128, dtype=dtypes.bfloat16, device=dev).realize()
    self.last_h = Tensor.zeros(self.max_batch, self.hidden_size, dtype=dtypes.float32, device=dev).realize()
    self.ring_from: list[int] = [0] * self.max_batch
    self.ring_end: list[int] = [0] * self.max_batch

    # Cached CUDA Graphs per (S, T_ver) for draft, and per (S, max_t) for ingest
    self._draft_states: dict[tuple[int, int], tuple] = {}
    self._ingest_pf_jits: dict[int, TinyJit] = {}
    self._ingest_pf_meta = Tensor.zeros(4, dtype=dtypes.int32, device=dev).realize()
    self._ingest_pf_h_meta = (ctypes.c_int32 * 4)()
    self._ingest_one_state = None
    self._ingest_b_states: dict[tuple[int, int], tuple] = {}
    self.use_rejection_sampling: bool = True
    self._last_cand_bufs: tuple[Tensor, Tensor] | None = None

  @classmethod
  def from_dir(cls, target, model_dir:str|pathlib.Path) -> TinyEagleDrafter:
    mdir = pathlib.Path(model_dir)
    cfg = json.loads((mdir / "config.json").read_text(encoding="utf-8"))
    st = nn.state.safe_load(mdir / "model.safetensors")
    return cls(target, st, cfg)

  @classmethod
  def from_random(cls, target, seed:int=42, draft_vocab:int=EAGLE_DEFAULT_VOCAB, default_t_ver:int=12) -> TinyEagleDrafter:
    rng = np.random.default_rng(seed)
    D, I = 2304, 4608
    def rmat(*sh): return Tensor(rng.normal(0.0, 0.02, size=sh).astype(np.float32)).cast(dtypes.bfloat16)
    def rone(*sh): return Tensor(np.ones(sh, dtype=np.float32))
    st = {
      "fc.weight": rmat(D, 4 * D),
      "eh_proj.weight": rmat(D, 2 * D),
      "layer.qkv.weight": rmat(5120, D),
      "layer.o.weight": rmat(D, 3072),
      "layer.gu.weight": rmat(2 * I, D),
      "layer.down.weight": rmat(D, I),
      "hnorm.weight": rone(D),
      "enorm.weight": rone(D),
      "layer.in_norm.weight": rone(D),
      "layer.post_norm.weight": rone(D),
      "layer.q_norm.weight": rone(128),
      "layer.k_norm.weight": rone(128),
      "norm.weight": rone(D),
      "short_to_full": Tensor(np.arange(draft_vocab, dtype=np.int32)),
    }
    cfg = {"hidden_size": D, "intermediate_size": I, "vocab_size": draft_vocab, "default_t_ver": default_t_ver}
    return cls(target, st, cfg)

  def _fp8_mm(self, w_fp8:Tensor, w_scale:Tensor, x:Tensor, M:int, O:int, I:int) -> Tensor:
    if 1 <= M <= 4:
      return cuda_dense_fp8_gemv(w_fp8, w_scale, x, M, O, I)
    return cuda_dense_fp8_gemm_tc(w_fp8, w_scale, x, M, O, I)

  def reset_slot(self, slot_id:int) -> None:
    self.ring_from[slot_id] = 0
    self.ring_end[slot_id] = 0
    self._p_acc_ema[slot_id] = 0.72

  def make_prefill_on_taps(self, slot_id:int, prompt_ids:list[int], cut_points:list[int]|None=None):
    L = len(prompt_ids)
    cut_set = set(cut_points or ())
    def _cb(tb:Tensor, sp:int, nt:int):
      end_p = sp + nt
      is_boundary = (end_p >= L) or (end_p in cut_set)
      if is_boundary:
        self.ingest_taps(slot_id, tb, sp, nt, tokens_next=prompt_ids[sp + 1:end_p], src_batch_idx=0, include_last_in_ring=False)
      else:
        self.ingest_taps(slot_id, tb, sp, nt, tokens_next=prompt_ids[sp + 1:end_p + 1], src_batch_idx=0, include_last_in_ring=True)
    return _cb

  def _ensure_ingest_one_state(self):
    if self._ingest_one_state is None:
      dev = self.device
      D = self.hidden_size
      h_in = Tensor.zeros(1, D, dtype=dtypes.float32, device=dev).realize()
      tok_in = Tensor.zeros(1, dtype=dtypes.int32, device=dev).realize()
      meta_in = Tensor.zeros(4, dtype=dtypes.int32, device=dev).realize()
      h_tok = (ctypes.c_int32 * 1)()
      h_meta = (ctypes.c_int32 * 4)()
      @TinyJit
      def _jit_ing1():
        emb = self.target.token_embd(tok_in).float()
        eh = cuda_eagle_eh_fuse(emb, h_in, self.enorm, self.hnorm, self.eps)
        x = self._fp8_mm(self.eh_fp8, self.eh_scale, eh, 1, D, 2 * D)
        y = cuda_rmsnorm(x, self.in_norm, self.eps)
        kv = self._fp8_mm(self.kv_fp8, self.kv_scale, y, 1, 2048, D)
        ring = cuda_eagle_kv_ingest(kv, self.k_norm, self.ring_bf16, meta_in, max_t=1, n_slots=1, batched=False, eps=self.eps, theta=self.theta)
        Tensor.realize(ring)
      g1 = GenericCUDAGraph(dev, _jit_ing1)
      self._ingest_one_state = (g1, h_in, tok_in, meta_in, h_tok, h_meta)
    return self._ingest_one_state

  def ingest_pending_last_h(self, slot_id:int, pos:int, next_tok:int) -> None:
    """Pair saved last_h[slot_id] (at ring position pos) with next_tok to advance ring_end from pos to pos+1."""
    assert self.ring_end[slot_id] == pos, f"TinyEagle ring_end={self.ring_end[slot_id]} != pos={pos}"
    g1, h_in, tok_in, meta_in, h_tok, h_meta = self._ensure_ingest_one_state()
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check
    dev = Device[self.device]
    stream = dev.streams[0]
    def _ptr(t:Tensor) -> int:
      p = t.uop.buffer._buf
      return int(p.value) if hasattr(p, 'value') else int(p)
    D_bytes = self.hidden_size * 4
    h_tok[0] = int(next_tok)
    h_meta[0], h_meta[1], h_meta[2], h_meta[3] = int(slot_id), int(pos), 1, 0
    check(cuda.cuCtxSetCurrent(dev.context))
    check(cuda.cuMemcpyDtoDAsync_v2(_ptr(h_in), _ptr(self.last_h) + slot_id * D_bytes, D_bytes, stream))
    check(cuda.cuMemcpyHtoDAsync_v2(_ptr(tok_in), ctypes.addressof(h_tok), 4, stream))
    check(cuda.cuMemcpyHtoDAsync_v2(_ptr(meta_in), ctypes.addressof(h_meta), 16, stream))
    g1.run()
    self.ring_end[slot_id] = pos + 1
    if self.ring_end[slot_id] - self.ring_from[slot_id] > EAGLE_WIN:
      self.ring_from[slot_id] = self.ring_end[slot_id] - EAGLE_WIN

  @property
  def ckpt_ring_bytes(self) -> int:
    return 2 * EAGLE_CKPT_TOK * 8 * 128 * 2 + self.hidden_size * 4

  def alloc_ring_ckpt(self) -> Tensor:
    return Tensor.zeros(self.ckpt_ring_bytes, dtype=dtypes.uint8, device=self.device).realize()

  def _copy_ring_ckpt(self, slot_id:int, ckpt_buf:Tensor, save_from:int, end_p:int, to_ckpt:bool) -> None:
    n_save = end_p - save_from
    if n_save <= 0: return
    assert n_save <= EAGLE_CKPT_TOK
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check
    dev = Device[self.device]
    dev.synchronize()
    stream = dev.streams[0]
    check(cuda.cuCtxSetCurrent(dev.context))
    def _ptr(t:Tensor) -> int:
      p = t.uop.buffer._buf
      return int(p.value) if hasattr(p, 'value') else int(p)
    ring_ptr, ckpt_ptr = _ptr(self.ring_bf16), _ptr(ckpt_buf)
    lh_ptr = _ptr(self.last_h)
    tok_bytes = 8 * 128 * 2
    slice_stride = EAGLE_WIN * tok_bytes
    slot_stride = 2 * slice_stride
    ckpt_slice_bytes = EAGLE_CKPT_TOK * tok_bytes
    r0 = save_from % EAGLE_WIN
    seg1 = min(n_save, EAGLE_WIN - r0)
    seg2 = n_save - seg1
    for sl in range(2):
      r_sl = ring_ptr + slot_id * slot_stride + sl * slice_stride
      c_sl = ckpt_ptr + sl * ckpt_slice_bytes
      if to_ckpt:
        check(cuda.cuMemcpyDtoDAsync_v2(c_sl, r_sl + r0 * tok_bytes, seg1 * tok_bytes, stream))
        if seg2 > 0: check(cuda.cuMemcpyDtoDAsync_v2(c_sl + seg1 * tok_bytes, r_sl, seg2 * tok_bytes, stream))
      else:
        check(cuda.cuMemcpyDtoDAsync_v2(r_sl + r0 * tok_bytes, c_sl, seg1 * tok_bytes, stream))
        if seg2 > 0: check(cuda.cuMemcpyDtoDAsync_v2(r_sl, c_sl + seg1 * tok_bytes, seg2 * tok_bytes, stream))
    lh_bytes = self.hidden_size * 4
    lh_ckpt_off = 2 * ckpt_slice_bytes
    if to_ckpt:
      check(cuda.cuMemcpyDtoDAsync_v2(ckpt_ptr + lh_ckpt_off, lh_ptr + slot_id * lh_bytes, lh_bytes, stream))
    else:
      check(cuda.cuMemcpyDtoDAsync_v2(lh_ptr + slot_id * lh_bytes, ckpt_ptr + lh_ckpt_off, lh_bytes, stream))
    check(cuda.cuStreamSynchronize(stream))

  def save_ring_ckpt(self, slot_id:int, dst_buf:Tensor) -> tuple[int, int]:
    end_p = self.ring_end[slot_id]
    from_p = self.ring_from[slot_id]
    n_save = min(max(0, end_p - from_p), EAGLE_CKPT_TOK)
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
      D = self.hidden_size
      @TinyJit
      def _jit_pf(taps_2d:Tensor, tok_1d:Tensor, meta:Tensor) -> tuple[Tensor, Tensor]:
        h_all = self._fp8_mm(self.fc_fp8, self.fc_scale, taps_2d.float(), n_buf, D, 4 * D)
        emb = self.target.token_embd(tok_1d).float()
        eh = cuda_eagle_eh_fuse(emb, h_all, self.enorm, self.hnorm, self.eps)
        x = self._fp8_mm(self.eh_fp8, self.eh_scale, eh, n_buf, D, 2 * D)
        y = cuda_rmsnorm(x, self.in_norm, self.eps)
        kv = self._fp8_mm(self.kv_fp8, self.kv_scale, y, n_buf, 2048, D)
        ring = cuda_eagle_kv_ingest(kv, self.k_norm, self.ring_bf16, meta, max_t=n_buf, n_slots=1, batched=False, eps=self.eps, theta=self.theta)
        Tensor.realize(ring, h_all)
        return ring, h_all
      self._ingest_pf_jits[n_buf] = jf = _jit_pf
    return jf

  def ingest_taps(self, slot_id:int, taps_buf:Tensor, start_pos:int, n_tok:int,
                  tokens_next:list[int]|None=None, src_batch_idx:int=0,
                  include_last_in_ring:bool=False) -> None:
    """Ingest target taps [start_pos .. start_pos+n_tok-1] into slot's Eagle KV ring and update last_h.
    Causal EAGLE-3 convention: ring pos p stores (h_p = fc(taps[p]), x_{p+1}).
    For non-final prefill chunks pass include_last_in_ring=True; for final chunk pass False so
    the last position (h_{L-1}) is saved only in last_h and paired with first_tok=x_L at step_k=0."""
    if n_tok <= 0: return
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check
    dev = Device[self.device]
    stream = dev.streams[0]
    n_buf = int(taps_buf.shape[1])
    assert n_tok <= n_buf
    n_ring = n_tok if include_last_in_ring else max(n_tok - 1, 0)
    taps_2d = taps_buf[src_batch_idx].reshape(n_buf, 4 * self.hidden_size)
    if tokens_next is not None:
      toks_pad = [int(t) for t in tokens_next[:n_ring]] + [0] * (n_buf - n_ring)
    else:
      toks_pad = [0] * n_buf
    tok_t = Tensor(toks_pad, dtype=dtypes.int32, device=self.device).realize()
    self._ingest_pf_h_meta[0] = int(slot_id)
    self._ingest_pf_h_meta[1] = int(start_pos)
    self._ingest_pf_h_meta[2] = int(n_ring)
    self._ingest_pf_h_meta[3] = 0
    check(cuda.cuCtxSetCurrent(dev.context))
    check(cuda.cuMemcpyHtoDAsync_v2(self._ingest_pf_meta.uop.buffer._buf, ctypes.addressof(self._ingest_pf_h_meta), 16, stream))
    _, h_all = self._get_ingest_pf_jit(n_buf)(taps_2d, tok_t, self._ingest_pf_meta)
    # Copy h_all[n_tok - 1] -> last_h[slot_id]
    def _ptr(t:Tensor) -> int:
      p = t.uop.buffer._buf
      return int(p.value) if hasattr(p, 'value') else int(p)
    D_bytes = self.hidden_size * 4
    check(cuda.cuMemcpyDtoDAsync_v2(_ptr(self.last_h) + slot_id * D_bytes, _ptr(h_all) + (n_tok - 1) * D_bytes, D_bytes, stream))
    if self.ring_end[slot_id] == 0 and start_pos > 0:
      self.ring_from[slot_id] = start_pos
    self.ring_end[slot_id] = start_pos + n_ring
    if self.ring_end[slot_id] - self.ring_from[slot_id] > EAGLE_WIN:
      self.ring_from[slot_id] = self.ring_end[slot_id] - EAGLE_WIN

  def _ensure_ingest_batch_state(self, S:int, max_t:int):
    key = (S, max_t)
    st = self._ingest_b_states.get(key)
    if st is None:
      dev = self.device
      D = self.hidden_size
      M = S * max_t
      taps_in = Tensor.zeros(S, max_t, 4, D, dtype=dtypes.bfloat16, device=dev).realize()
      toks_in = Tensor.zeros(M, dtype=dtypes.int32, device=dev).realize()
      meta_in = Tensor.zeros(S * 3, dtype=dtypes.int32, device=dev).realize()
      h_all_out = Tensor.zeros(M, D, dtype=dtypes.float32, device=dev).realize()
      h_toks = (ctypes.c_int32 * M)()
      h_meta = (ctypes.c_int32 * (S * 3))()
      @TinyJit
      def _jit_ing():
        h_all = self._fp8_mm(self.fc_fp8, self.fc_scale, taps_in.reshape(M, 4 * D).float(), M, D, 4 * D)
        emb = self.target.token_embd(toks_in).float()
        eh = cuda_eagle_eh_fuse(emb, h_all, self.enorm, self.hnorm, self.eps)
        x = self._fp8_mm(self.eh_fp8, self.eh_scale, eh, M, D, 2 * D)
        y = cuda_rmsnorm(x, self.in_norm, self.eps)
        kv = self._fp8_mm(self.kv_fp8, self.kv_scale, y, M, 2048, D)
        ring = cuda_eagle_kv_ingest(kv, self.k_norm, self.ring_bf16, meta_in, max_t=max_t, n_slots=S, batched=True, eps=self.eps, theta=self.theta)
        Tensor.realize(ring, h_all_out.assign(h_all))
      igraph = GenericCUDAGraph(dev, _jit_ing)
      st = (igraph, taps_in, toks_in, meta_in, h_all_out, h_toks, h_meta)
      self._ingest_b_states[key] = st
    return st

  def ingest_taps_batch(self, slot_ids:list[int], taps_buf:Tensor, start_positions:list[int],
                        n_toks:list[int], emitted_toks:list[list[int]]|None=None) -> None:
    S = len(slot_ids)
    max_t = int(taps_buf.shape[1])
    igraph, taps_in, toks_in, meta_in, h_all_out, h_toks, h_meta = self._ensure_ingest_batch_state(S, max_t)
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check
    dev = Device[self.device]
    stream = dev.streams[0]
    def _ptr(t:Tensor) -> int:
      p = t.uop.buffer._buf
      return int(p.value) if hasattr(p, 'value') else int(p)
    check(cuda.cuCtxSetCurrent(dev.context))
    check(cuda.cuMemcpyDtoDAsync_v2(_ptr(taps_in), _ptr(taps_buf), S * max_t * 4 * self.hidden_size * 2, stream))
    for si, (slot, sp, nt) in enumerate(zip(slot_ids, start_positions, n_toks)):
      n_ring = max(int(nt) - 1, 0)
      h_meta[si * 3 + 0] = int(slot)
      h_meta[si * 3 + 1] = int(sp)
      h_meta[si * 3 + 2] = n_ring
      em = emitted_toks[si] if emitted_toks is not None else []
      for ti in range(max_t):
        h_toks[si * max_t + ti] = int(em[ti]) if ti < len(em) else 0
    check(cuda.cuMemcpyHtoDAsync_v2(_ptr(toks_in), ctypes.addressof(h_toks), S * max_t * 4, stream))
    check(cuda.cuMemcpyHtoDAsync_v2(_ptr(meta_in), ctypes.addressof(h_meta), S * 12, stream))
    igraph.run()
    D_bytes = self.hidden_size * 4
    lh_ptr, ha_ptr = _ptr(self.last_h), _ptr(h_all_out)
    for si, (slot, sp, nt) in enumerate(zip(slot_ids, start_positions, n_toks)):
      if nt > 0:
        check(cuda.cuMemcpyDtoDAsync_v2(lh_ptr + slot * D_bytes, ha_ptr + (si * max_t + nt - 1) * D_bytes, D_bytes, stream))
        if self.ring_end[slot] == 0 and sp > 0: self.ring_from[slot] = max(sp - 1, 0)
        self.ring_end[slot] = sp + nt - 1
        if self.ring_end[slot] - self.ring_from[slot] > EAGLE_WIN:
          self.ring_from[slot] = self.ring_end[slot] - EAGLE_WIN

  def _ensure_draft_state(self, S:int, t_ver:int):
    key = (S, t_ver)
    st = self._draft_states.get(key)
    if st is None:
      dev = self.device
      D, I = self.hidden_size, self.inter_size
      K = t_ver - 1
      cand_depth = 7 if t_ver <= 8 else K
      cur_tok_buf = Tensor.zeros(S, dtype=dtypes.int32, device=dev).realize()
      h_init_buf = Tensor.zeros(S, D, dtype=dtypes.float32, device=dev).realize()
      slot_meta_buf = Tensor.zeros(S * 3, dtype=dtypes.int32, device=dev).realize()
      keys_buf = Tensor.zeros(S * 4, dtype=dtypes.int32, device=dev).realize()
      walks_buf = Tensor.zeros(S, t_ver, dtype=dtypes.int32, device=dev).realize()
      cand_ids_buf = Tensor.zeros(S, cand_depth, 16, dtype=dtypes.int32, device=dev).realize()
      cand_probs_buf = Tensor.zeros(S, cand_depth, 16, dtype=dtypes.float32, device=dev).realize()
      h_cur = (ctypes.c_int32 * S)()
      h_smeta = (ctypes.c_int32 * (S * 3))()
      h_keys = (ctypes.c_int32 * (S * 4))()
      h_walks = (ctypes.c_int32 * (S * t_ver))()

      @TinyJit
      def _jit_draft():
        tok_k = cur_tok_buf
        h_k = h_init_buf
        ring = self.ring_bf16
        w_b, ci_b, cp_b = walks_buf, cand_ids_buf, cand_probs_buf
        for step_k in range(K):
          emb = self.target.token_embd(tok_k).float()
          eh = cuda_eagle_eh_fuse(emb, h_k, self.enorm, self.hnorm, self.eps)
          x = self._fp8_mm(self.eh_fp8, self.eh_scale, eh, S, D, 2 * D)
          y = cuda_rmsnorm(x, self.in_norm, self.eps)
          qkv = self._fp8_mm(self.qkv_fp8, self.qkv_scale, y, S, 5120, D)
          att, ring = cuda_eagle_rope_kv_attn(qkv, self.q_norm, self.k_norm, ring, slot_meta_buf, step_k, eps=self.eps, theta=self.theta)
          x = x + self._fp8_mm(self.o_fp8, self.o_scale, att, S, D, 3072)
          y = cuda_rmsnorm(x, self.post_norm, self.eps)
          gu = self._fp8_mm(self.gu_fp8, self.gu_scale, y, S, 2 * I, D)
          act = cuda_dflash2_swiglu(gu)
          x = x + self._fp8_mm(self.down_fp8, self.down_scale, act, S, D, I)
          h_k = cuda_rmsnorm(x, self.norm, self.eps)
          logits = self._fp8_mm(self.head_fp8, self.head_scale, h_k, S, self.draft_vocab, D)
          tok_k, w_b, ci_b, cp_b = cuda_eagle_top16_sample(
            logits, self.short_to_full, tok_k, keys_buf, w_b, ci_b, cp_b,
            step_k=step_k, cand_depth=cand_depth, t_ver=t_ver, cap=self.cap)
        Tensor.realize(tok_k, w_b, ci_b, cp_b, ring)

      dgraph = GenericCUDAGraph(dev, _jit_draft)
      st = (dgraph, cur_tok_buf, h_init_buf, slot_meta_buf, keys_buf, walks_buf, cand_ids_buf, cand_probs_buf,
            h_cur, h_smeta, h_keys, h_walks)
      self._draft_states[key] = st
    return st

  def draft_blocks(self, slot_ids:list[int], pending_toks:list[int], anchors:list[int],
                   temps:list[float], seeds:list[int], t_ver:int|None=None) -> list[list[int]]:
    S = len(slot_ids)
    tv = int(t_ver or self.default_t_ver)
    assert 1 <= S <= self.max_batch and tv in (2, 4, 8, 12, 16)
    (dgraph, cur_tok_buf, h_init_buf, slot_meta_buf, keys_buf, walks_buf, cand_ids_buf, cand_probs_buf,
     h_cur, h_smeta, h_keys, h_walks) = self._ensure_draft_state(S, tv)
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check
    dev = Device[self.device]
    stream = dev.streams[0]
    def _ptr(t:Tensor) -> int:
      p = t.uop.buffer._buf
      return int(p.value) if hasattr(p, 'value') else int(p)
    D_bytes = self.hidden_size * 4
    lh_ptr, hi_ptr = _ptr(self.last_h), _ptr(h_init_buf)
    check(cuda.cuCtxSetCurrent(dev.context))
    for si, (slot, pend, anc, tp, sd) in enumerate(zip(slot_ids, pending_toks, anchors, temps, seeds)):
      h_cur[si] = int(pend)
      h_smeta[si * 3 + 0] = int(slot)
      h_smeta[si * 3 + 1] = max(int(anc) - 1, 0)
      h_smeta[si * 3 + 2] = int(self.ring_from[slot])
      inv_t = (1.0 / float(tp)) if float(tp) > 1e-6 else 0.0
      lo, hi = _u64_to_i32_pair(sd)
      h_keys[si * 4 + 0] = lo
      h_keys[si * 4 + 1] = hi
      h_keys[si * 4 + 2] = _f32_to_i32(inv_t)
      h_keys[si * 4 + 3] = int(anc + 1)
      check(cuda.cuMemcpyDtoDAsync_v2(hi_ptr + si * D_bytes, lh_ptr + slot * D_bytes, D_bytes, stream))
    check(cuda.cuMemcpyHtoDAsync_v2(_ptr(cur_tok_buf), ctypes.addressof(h_cur), S * 4, stream))
    check(cuda.cuMemcpyHtoDAsync_v2(_ptr(slot_meta_buf), ctypes.addressof(h_smeta), S * 12, stream))
    check(cuda.cuMemcpyHtoDAsync_v2(_ptr(keys_buf), ctypes.addressof(h_keys), S * 16, stream))
    dgraph.run()
    check(cuda.cuMemcpyDtoHAsync_v2(ctypes.addressof(h_walks), _ptr(walks_buf), S * tv * 4, stream))
    check(cuda.cuStreamSynchronize(stream))
    self._last_cand_bufs = (cand_ids_buf, cand_probs_buf)
    return [[int(h_walks[si * tv + t]) for t in range(tv)] for si in range(S)]

  def speculative_step_slots(self, slot_ids:list[int], pending_toks:list[int], anchors:list[int],
                             temps:list[float], seeds:list[int], t_ver:int|None=None,
                             profile:bool=False, eos_ids:set[int]|None=None,
                             max_emits:list[int]|None=None) -> tuple[list[list[int]], list[int], list[int], list[int], dict[str, float]|None]:
    dev = Device[self.device]
    B_cur = len(slot_ids)
    if t_ver is not None:
      tv = int(t_ver)
    elif self.adaptive and B_cur in self._step_ms_by_b:
      step_ms_map = self._step_ms_by_b[B_cur]
      cands = tuple(k for k in (4, 8, 12, 16) if k <= self.default_t_ver and k in step_ms_map)
      if cands:
        kv_ms = max(anchors) * (0.00012 * B_cur)
        ps = [self._p_acc_ema[s] for s in slot_ids]
        tv = max(cands, key=lambda k: sum((1.0 - (p ** k)) / max(1.0 - p, 1e-4) for p in ps) / max(step_ms_map[k] + kv_ms, 1.0))
      else:
        tv = self.default_t_ver
    else:
      tv = self.default_t_ver
    t0 = time.perf_counter() if profile else 0.0
    walks = self.draft_blocks(slot_ids, pending_toks, anchors, temps, seeds, t_ver=tv)
    t1 = time.perf_counter() if profile else 0.0
    ci_src, cp_src = (self._last_cand_bufs if (self.use_rejection_sampling and self._last_cand_bufs is not None) else (None, None))
    target_outs, taps_buf = self.target.verify_step_slots(
      slot_ids, walks, anchors, temps, seeds=seeds, t_ver=tv,
      cand_ids_src=ci_src, cand_probs_src=cp_src)
    t2 = time.perf_counter() if profile else 0.0

    emitted: list[list[int]] = []
    new_pendings: list[int] = []
    new_positions: list[int] = []
    n_keeps: list[int] = []
    max_acc = tv - 1
    for i in range(B_cur):
      w = walks[i]
      tout = target_outs[i]
      acc = 0
      hit_stop = False
      while acc < max_acc and tout[acc] == w[acc + 1]:
        if eos_ids is not None and w[acc + 1] in eos_ids:
          hit_stop = True
          break
        if max_emits is not None and acc + 1 >= max_emits[i]:
          hit_stop = True
          break
        acc += 1
      nk = acc + 1
      bonus = tout[acc]
      emitted.append(w[1:1 + acc] + [bonus])
      new_pendings.append(bonus)
      new_positions.append(anchors[i] + nk)
      n_keeps.append(nk)
      if not hit_stop:
        p_step = (acc / (acc + 1.0)) if acc < max_acc else min(0.95, (acc + 0.5) / (acc + 1.0))
        s_i = slot_ids[i]
        self._p_acc_ema[s_i] = 0.7 * self._p_acc_ema[s_i] + 0.3 * p_step

    self.target.rewind_conv_states(slot_ids, n_keeps, t_ver=tv)
    if profile: dev.synchronize()
    t3 = time.perf_counter() if profile else 0.0
    self.ingest_taps_batch(slot_ids, taps_buf, anchors, n_keeps, emitted_toks=emitted)
    if profile: dev.synchronize()
    t4 = time.perf_counter() if profile else 0.0
    prof = None
    if profile:
      prof = {
        "draft_ms": (t1 - t0) * 1e3,
        "verify_ms": (t2 - t1) * 1e3,
        "rewind_ms": (t3 - t2) * 1e3,
        "ingest_ms": (t4 - t3) * 1e3,
        "total_ms": (t4 - t0) * 1e3,
        "t_ver": float(tv),
      }
    return emitted, new_pendings, new_positions, n_keeps, prof

  def warmup(self, t_vers:tuple[int, ...]=(4, 8, 12, 16)) -> None:
    dev = Device[self.device]
    # Warm 1-token pending-last_h ingest CUDA Graph
    for _ in range(3):
      self.ring_from[0], self.ring_end[0] = 0, 0
      self.ingest_pending_last_h(0, 0, 100)
    self.reset_slot(0)
    # Warm prefill tap-capture JITs + prefill ingest JITs
    cs = getenv("CUDA_PREFILL_CHUNK", 1024)
    cs_small = getenv("CUDA_PREFILL_CHUNK_SMALL", 256)
    cs_tiny = getenv("CUDA_PREFILL_CHUNK_TINY", 64)
    for pf_len in (
      min(16, cs_tiny) if (0 < cs_tiny < cs_small and cs_tiny < cs and self.target.max_context > 32) else 0,
      min((cs_tiny + 16) if (0 < cs_tiny < cs_small) else 32, cs_small) if (0 < cs_small < cs and self.target.max_context > cs_tiny + 32) else 0,
      min((cs_small + 32) if (0 < cs_small < cs) else 32, max(self.target.max_context - 8, 16)),
    ):
      if pf_len <= 0: continue
      pids = [0] * pf_len
      for _ in range(3):
        self.reset_slot(0)
        _ = self.target.prefill_slot(pids, 0, 0, temperature=0.0, chunk_size=cs, on_taps=self.make_prefill_on_taps(0, pids))
    for b_sz in range(1, self.max_batch + 1):
      bs = list(range(b_sz))
      cal_map: dict[int, float] = {}
      for tv in t_vers:
        for _ in range(3):
          for s in bs: self.ring_from[s], self.ring_end[s] = 0, 1
          _ = self.draft_blocks(bs, [100 + s for s in bs], [1] * b_sz, [1.0] * b_sz, [0] * b_sz, t_ver=tv)
        ci_src, cp_src = self._last_cand_bufs if self._last_cand_bufs is not None else (None, None)
        for _ in range(3):
          blks = [[100 + s * 31 + t * 7 for t in range(tv)] for s in bs]
          _, taps_b = self.target.verify_step_slots(
            bs, blks, [1] * b_sz, [1.0] * b_sz, seeds=[0] * b_sz, t_ver=tv,
            cand_ids_src=ci_src, cand_probs_src=cp_src)
          self.target.rewind_conv_states(bs, [1] * b_sz, t_ver=tv)
          self.ingest_taps_batch(bs, taps_b, [1] * b_sz, [1] * b_sz, emitted_toks=[[100 + s] for s in bs])
        # Measure warmed CUDA-Graph step latency with diverse tokens (realistic MoE fanout, median of 3 reps)
        samples: list[float] = []
        for rep in range(3):
          blks = [[100 + s * 31 + t * 7 + rep * 3 for t in range(tv)] for s in bs]
          dev.synchronize()
          t0 = time.perf_counter()
          for s in bs: self.ring_from[s], self.ring_end[s] = 0, 1
          _ = self.draft_blocks(bs, [100 + s + rep for s in bs], [1] * b_sz, [1.0] * b_sz, [0] * b_sz, t_ver=tv)
          _, taps_b = self.target.verify_step_slots(
            bs, blks, [1] * b_sz, [1.0] * b_sz, seeds=[0] * b_sz, t_ver=tv,
            cand_ids_src=ci_src, cand_probs_src=cp_src)
          self.target.rewind_conv_states(bs, [1] * b_sz, t_ver=tv)
          self.ingest_taps_batch(bs, taps_b, [1] * b_sz, [1] * b_sz, emitted_toks=[[100 + s] for s in bs])
          dev.synchronize()
          samples.append((time.perf_counter() - t0) * 1e3)
        samples.sort()
        cal_map[tv] = round(samples[1], 1)
      self._step_ms_by_b[b_sz] = cal_map
    for s in range(self.max_batch): self.reset_slot(s)
    dev.synchronize()
