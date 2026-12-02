import math, time, unittest
import numpy as np
from tinygrad import Tensor, UOp, TinyJit, dtypes, Device
from tinygrad.device import Buffer, BufferSpec
from tinygrad.llm.model import _run_kernel, _repack_quark_mxfp4_to_ggml, Linear

def _np_silu(x:np.ndarray) -> np.ndarray:
  return x / (1.0 + np.exp(-x))

def _np_gdn_ref(q:np.ndarray, k:np.ndarray, v:np.ndarray, beta:np.ndarray, alpha:np.ndarray,
                state_init:np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  # q,k: (B, H, T, K), v: (B, H, T, V), beta: (B, H, T), alpha: (B, H, T, 1), state_init: (B, H, V, K)
  B, H, T, V = v.shape
  state = state_init.astype(np.float32).copy()
  out = np.zeros((B, H, T, V), dtype=np.float32)
  for t in range(T):
    s1 = state * alpha[:, :, t, :, None] if alpha.shape[-1] > 1 else state * alpha[:, :, t, 0][:, :, None, None]
    sk = np.einsum("bhvk,bhk->bhv", s1, k[:, :, t])
    delta = (v[:, :, t] - sk) * beta[:, :, t][:, :, None]
    state = s1 + delta[:, :, :, None] * k[:, :, t][:, :, None, :]
    out[:, :, t] = np.einsum("bhvk,bhk->bhv", state, q[:, :, t])
  return out, state

def _np_sdpa_causal(q:np.ndarray, k:np.ndarray, v:np.ndarray, q_start:int) -> np.ndarray:
  # q: (H, M, D), k,v: (H_KV, N, D)
  H, M, D = q.shape
  H_KV, N, _ = k.shape
  rep = H // H_KV
  k_rep = np.repeat(k, rep, axis=0)
  v_rep = np.repeat(v, rep, axis=0)
  scores = np.einsum("hmd,hnd->hmn", q.astype(np.float32), k_rep.astype(np.float32)) / math.sqrt(D)
  q_pos = q_start + np.arange(M)[:, None]
  k_pos = np.arange(N)[None, :]
  mask = k_pos <= q_pos
  scores = np.where(mask[None, :, :], scores, -1e30)
  scores = scores - scores.max(axis=-1, keepdims=True)
  p = np.exp(scores)
  p = p / p.sum(axis=-1, keepdims=True)
  return np.einsum("hmn,hnd->hmd", p, v_rep.astype(np.float32))

def _fp8_e4m3_to_f32(u8:np.ndarray) -> np.ndarray:
  s = (u8 >> 7) & 1
  e = (u8 >> 3) & 0xF
  m = u8 & 0x7
  val = np.where(e == 0, (m / 8.0) * (2.0 ** -6), (1.0 + m / 8.0) * (2.0 ** (e.astype(np.int32) - 7)))
  return np.where(s == 1, -val, val).astype(np.float32)

class TestQwen38GateB(unittest.TestCase):
  def test_1_sdot4_mxfp4_b2_b3(self):
    """Verify cond_sdot4 B=1,2,3,4 MXFP4 accuracy vs FP32 ref and B=2 < 1.35x B=1 latency."""
    dev = Device.DEFAULT
    rng = np.random.default_rng(42)
    in_f, out_f = 5120, 17408
    # Build random Quark MXFP4 weight + E8M0 scale
    w_u8 = rng.integers(0, 256, size=(out_f, in_f // 2), dtype=np.uint8)
    s_u8 = rng.integers(120, 130, size=(out_f, in_f // 32), dtype=np.uint8)
    packed_np = _repack_quark_mxfp4_to_ggml(w_u8, s_u8)
    # Reference FP32 dequant for verification
    fp4_lut = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)
    wg = w_u8.reshape(out_f, -1, 16)
    nibs = np.empty((out_f, in_f // 32, 32), dtype=np.uint8)
    nibs[..., 0::2] = wg & 0x0F
    nibs[..., 1::2] = wg >> 4
    sc_f32 = np.ldexp(np.ones_like(s_u8, dtype=np.float32), s_u8.astype(np.int32) - 127)
    w_ref = (fp4_lut[nibs] * sc_f32[..., None]).reshape(out_f, in_f)

    packed_t = Tensor(packed_np, dtype=dtypes.uint8).to(dev).realize()
    lin = Linear(in_f, out_f, bias=False)
    lin.weight = Tensor.empty(out_f, in_f, dtype=dtypes.float32, device=dev)
    lin.packed = packed_t
    lin.ggml_type = 39

    timings = {}
    for B in (1, 2, 3, 4):
      x_np = rng.standard_normal((B, 1, in_f)).astype(np.float32) * 0.1
      x_t = Tensor(x_np, device=dev).realize()
      @TinyJit
      def run_lin(x): return lin(x).realize()
      for _ in range(3):
        y = run_lin(x_t)
      Device[dev].synchronize()
      t0 = time.perf_counter()
      iters = 20
      for _ in range(iters):
        y = run_lin(x_t)
      Device[dev].synchronize()
      dt_ms = (time.perf_counter() - t0) * 1000 / iters
      timings[B] = dt_ms
      y_np = y.numpy().reshape(B, out_f)
      y_ref = x_np.reshape(B, in_f) @ w_ref.T
      err = float(np.max(np.abs(y_np - y_ref)))
      rel = err / max(float(np.max(np.abs(y_ref))), 1e-6)
      print(f"[Test1] MXFP4 GEMV B={B}: {dt_ms:.3f} ms, max_err={err:.4f}, rel={rel:.4f}")
      self.assertLess(rel, 0.03, f"B={B} MXFP4 GEMV rel err too high: {rel}")
    ratio_b2 = timings[2] / timings[1]
    print(f"[Test1] B=2/B=1 latency ratio = {ratio_b2:.2f}x (target < 1.35x)")
    self.assertLess(ratio_b2, 1.35, f"B=2 reread regression: ratio={ratio_b2:.2f}x")

  def test_2_fp8_kv_write_and_decode_slots(self):
    """Verify amd_kv_write_fp8_slots + amd_flash_decode_fp8_slots asymmetric slots & clamping."""
    dev = Device.DEFAULT
    rng = np.random.default_rng(123)
    max_b, H, H_KV, max_n, D = 2, 24, 4, 256, 256
    cache_kv = Tensor.zeros(2, max_b, H_KV, max_n, D, dtype=dtypes.uint8, device=dev).realize()

    # Fill slot 0 (len=97) and slot 1 (len=13) independently with different data
    k0 = (rng.standard_normal((1, H_KV, 97, D)) * 0.5).astype(np.float32)
    v0 = (rng.standard_normal((1, H_KV, 97, D)) * 0.5).astype(np.float32)
    k1 = (rng.standard_normal((1, H_KV, 13, D)) * 0.5).astype(np.float32)
    v1 = (rng.standard_normal((1, H_KV, 13, D)) * 0.5).astype(np.float32)
    # Put extreme +/-1000 values in slot 1 token 0 to verify clamping & zero NaN
    k1[0, 0, 0, 0], k1[0, 0, 0, 1] = 1000.0, -1000.0
    v1[0, 0, 0, 0], v1[0, 0, 0, 1] = 1000.0, -1000.0

    for sid, k_arr, v_arr in ((0, k0, v0), (1, k1, v1)):
      T = k_arr.shape[2]
      d = _run_kernel("amd_kv_write_fp8_slots", (1,), dev, cache_kv,
                      Tensor(k_arr, device=dev).realize(), Tensor(v_arr, device=dev).realize(),
                      Tensor([sid], dtype=dtypes.int32, device=dev).realize(),
                      Tensor([0], dtype=dtypes.int32, device=dev).realize(), UOp.const(T),
                      B=1, max_b=max_b, H_KV=H_KV, n_blks=max_n // 32, d_blks=D // 64, T=T)
      d.realize()

    # Decode both slots together with reversed slot order [1, 0] and asymmetric lengths [13, 97]
    q_np = (rng.standard_normal((2, H, 1, D)) * 0.5).astype(np.float16)
    q_t = Tensor(q_np, device=dev).realize()
    slot_ids = Tensor([1, 0], dtype=dtypes.int32, device=dev).realize()
    kv_lens = Tensor([13, 97], dtype=dtypes.int32, device=dev).realize()
    mk = UOp.variable("mk", 1, max_n).bind(97)
    out = _run_kernel("amd_flash_decode_fp8_slots", (2, H, 1, D), dev,
                      q_t, cache_kv, slot_ids, kv_lens, mk,
                      B=2, max_b=max_b, H_KV=H_KV, G=H // H_KV, d_blks=D // 64, C=16, n_blks=max_n // 64).realize().numpy()
    self.assertTrue(np.all(np.isfinite(out)), "NaN/Inf in FP8 decode output")

    # Compare slot 0 (row 1) against FP32 reference (no extreme clamp)
    ref0 = _np_sdpa_causal(q_np[1, :, 0, :].reshape(H, 1, D), k0[0], v0[0], q_start=96)[:, 0, :]
    err0 = float(np.max(np.abs(out[1, :, 0, :] - ref0)))
    # Compare slot 1 (row 0) with clamped k1/v1
    ref1 = _np_sdpa_causal(q_np[0, :, 0, :].reshape(H, 1, D), np.clip(k1[0], -448, 448), np.clip(v1[0], -448, 448), q_start=12)[:, 0, :]
    err1 = float(np.max(np.abs(out[0, :, 0, :] - ref1)))
    rel1 = err1 / max(float(np.max(np.abs(ref1))), 1.0)
    print(f"[Test2] FP8 decode slots err0(len=97)={err0:.4f}, err1(len=13,clamped)={err1:.4f} (rel={rel1:.5f})")
    self.assertLess(err0, 0.05)
    self.assertLess(rel1, 0.01)

    # Also test extreme asymmetry: slot 0 len=250, slot 1 len=1
    k0_ext = (rng.standard_normal((1, H_KV, 153, D)) * 0.5).astype(np.float32)
    v0_ext = (rng.standard_normal((1, H_KV, 153, D)) * 0.5).astype(np.float32)
    _run_kernel("amd_kv_write_fp8_slots", (1,), dev, cache_kv,
                Tensor(k0_ext, device=dev).realize(), Tensor(v0_ext, device=dev).realize(),
                Tensor([0], dtype=dtypes.int32, device=dev).realize(),
                Tensor([97], dtype=dtypes.int32, device=dev).realize(), UOp.const(153),
                B=1, max_b=max_b, H_KV=H_KV, n_blks=max_n // 32, d_blks=D // 64, T=153).realize()
    k0_full = np.concatenate([k0[0], k0_ext[0]], axis=1)
    v0_full = np.concatenate([v0[0], v0_ext[0]], axis=1)
    out2 = _run_kernel("amd_flash_decode_fp8_slots", (2, H, 1, D), dev,
                       q_t, cache_kv,
                       Tensor([0, 1], dtype=dtypes.int32, device=dev).realize(),
                       Tensor([250, 1], dtype=dtypes.int32, device=dev).realize(),
                       UOp.variable("mk2", 1, max_n).bind(250),
                       B=2, max_b=max_b, H_KV=H_KV, G=H // H_KV, d_blks=D // 64, C=16, n_blks=max_n // 64).realize().numpy()
    self.assertTrue(np.all(np.isfinite(out2)), "NaN/Inf in extreme asymmetric FP8 decode")
    ref0_250 = _np_sdpa_causal(q_np[0, :, 0, :].reshape(H, 1, D), k0_full, v0_full, q_start=249)[:, 0, :]
    err250 = float(np.max(np.abs(out2[0, :, 0, :] - ref0_250)))
    print(f"[Test2] FP8 decode extreme asym err(len=250 vs 1)={err250:.4f}")
    self.assertLess(err250, 0.05)

  def test_3_rdna4_flash_attn_fp8_slot_prefill(self):
    """Verify rdna4_flash_attn_fp8_slot prefill on D=256 (ds2=True) & D=128 (ds2=False), slots 0 & 1, incl. padded continuation."""
    dev = Device.DEFAULT
    rng = np.random.default_rng(456)
    max_b, max_n = 2, 256

    for D, H, H_KV in ((256, 24, 4), (128, 16, 4)):
      cache_kv = Tensor.zeros(2, max_b, H_KV, max_n, D, dtype=dtypes.uint8, device=dev).realize()
      for sid in (0, 1):
        # Chunk 1: start_pos=0, T=64
        q1 = (rng.standard_normal((1, H, 64, D)) * 0.5).astype(np.float16)
        k1 = (rng.standard_normal((1, H_KV, 64, D)) * 0.5).astype(np.float32)
        v1 = (rng.standard_normal((1, H_KV, 64, D)) * 0.5).astype(np.float32)
        _run_kernel("amd_kv_write_fp8_slots", (1,), dev, cache_kv,
                    Tensor(k1, device=dev).realize(), Tensor(v1, device=dev).realize(),
                    Tensor([sid], dtype=dtypes.int32, device=dev).realize(),
                    Tensor([0], dtype=dtypes.int32, device=dev).realize(), UOp.const(64),
                    B=1, max_b=max_b, H_KV=H_KV, n_blks=max_n // 32, d_blks=D // 64, T=64).realize()
        o1 = _run_kernel("rdna4_flash_attn_fp8_slot", (1, H, 64, D), dev,
                         Tensor(q1, device=dev).realize(), cache_kv,
                         UOp.variable("sp1", 0, max_n - 1).bind(0),
                         UOp.variable("ql1", 1, 64).bind(64),
                         UOp.variable("sid1", 0, max_b - 1).bind(sid),
                         max_b=max_b, H=H, H_KV=H_KV, d_blks=D // 64, n_blks=max_n // 32, m_blks=2).realize().numpy()
        self.assertTrue(np.all(np.isfinite(o1)), f"Non-finite output in D={D} slot={sid} chunk1")
        c_u8 = cache_kv.numpy()
        k1_q, v1_q = _fp8_e4m3_to_f32(c_u8[0, sid, :, :64, :]), _fp8_e4m3_to_f32(c_u8[1, sid, :, :64, :])
        ref1 = _np_sdpa_causal(q1[0], k1[0], v1[0], q_start=0)
        ref1_q = _np_sdpa_causal(q1[0], k1_q, v1_q, q_start=0)
        err1 = float(np.max(np.abs(o1[0] - ref1)))
        err1_q = float(np.max(np.abs(o1[0] - ref1_q)))
        print(f"[Test3] D={D} slot={sid} prefill 0..64 err_fp32={err1:.4f} err_fp8ref={err1_q:.5f}")
        self.assertLess(err1_q, 0.005)
        self.assertLess(err1, 0.08)

        # Chunk 2: start_pos=64, T_valid=45 padded to 64
        q2 = (rng.standard_normal((1, H, 64, D)) * 0.5).astype(np.float16)
        k2 = (rng.standard_normal((1, H_KV, 64, D)) * 0.5).astype(np.float32)
        v2 = (rng.standard_normal((1, H_KV, 64, D)) * 0.5).astype(np.float32)
        _run_kernel("amd_kv_write_fp8_slots", (1,), dev, cache_kv,
                    Tensor(k2, device=dev).realize(), Tensor(v2, device=dev).realize(),
                    Tensor([sid], dtype=dtypes.int32, device=dev).realize(),
                    Tensor([64], dtype=dtypes.int32, device=dev).realize(), UOp.const(45),
                    B=1, max_b=max_b, H_KV=H_KV, n_blks=max_n // 32, d_blks=D // 64, T=64).realize()
        o2 = _run_kernel("rdna4_flash_attn_fp8_slot", (1, H, 64, D), dev,
                         Tensor(q2, device=dev).realize(), cache_kv,
                         UOp.variable("sp2", 0, max_n - 1).bind(64),
                         UOp.variable("ql2", 1, 64).bind(45),
                         UOp.variable("sid2", 0, max_b - 1).bind(sid),
                         max_b=max_b, H=H, H_KV=H_KV, d_blks=D // 64, n_blks=max_n // 32, m_blks=2).realize().numpy()
        self.assertTrue(np.all(np.isfinite(o2[:, :, :45, :])), f"Non-finite output in D={D} slot={sid} chunk2")
        c_u8 = cache_kv.numpy()
        k_all_q, v_all_q = _fp8_e4m3_to_f32(c_u8[0, sid, :, :109, :]), _fp8_e4m3_to_f32(c_u8[1, sid, :, :109, :])
        k_all = np.concatenate([k1[0], k2[0, :, :45, :]], axis=1)
        v_all = np.concatenate([v1[0], v2[0, :, :45, :]], axis=1)
        ref2 = _np_sdpa_causal(q2[0, :, :45, :], k_all, v_all, q_start=64)
        ref2_q = _np_sdpa_causal(q2[0, :, :45, :], k_all_q, v_all_q, q_start=64)
        err2 = float(np.max(np.abs(o2[0, :, :45, :] - ref2)))
        err2_q = float(np.max(np.abs(o2[0, :, :45, :] - ref2_q)))
        print(f"[Test3] D={D} slot={sid} prefill 64..109 (padded 64) err_fp32={err2:.4f} err_fp8ref={err2_q:.5f}")
        self.assertLess(err2_q, 0.005)
        self.assertLess(err2, 0.05)

  def test_4_short_conv_and_gdn_slots(self):
    """Verify amd_short_conv_slots and amd_gated_delta_slots multi-slot independence & padding."""
    dev = Device.DEFAULT
    rng = np.random.default_rng(789)
    max_b, C = 2, 1024
    conv_state = Tensor.zeros(max_b, 3, C, dtype=dtypes.float32, device=dev).realize()
    w = (rng.standard_normal((C, 4)) * 0.2).astype(np.float32)
    w_t = Tensor(w, device=dev).realize()

    # Prefill slot 1 with T_valid=37 padded to T=64 (put garbage in padded tail 37..63)
    x1 = (rng.standard_normal((1, 64, C)) * 0.5).astype(np.float32)
    x1[:, 37:, :] = 999.0
    out1 = _run_kernel("amd_short_conv_slots", (1, 64, C), dev,
                       conv_state, Tensor(x1, device=dev).realize(), w_t,
                       Tensor([1], dtype=dtypes.int32, device=dev).realize(),
                       Tensor([0], dtype=dtypes.int32, device=dev).realize(), UOp.const(37),
                       batch=1, max_b=max_b, tokens=64, channels=C).realize().numpy()
    # Reference conv1d + silu for slot 1
    win = np.concatenate([np.zeros((3, C), dtype=np.float32), x1[0, :37]], axis=0)
    y_ref = sum(win[i:i+37] * w[:, i][None, :] for i in range(4))
    ref1 = _np_silu(y_ref)
    err_c1 = float(np.max(np.abs(out1[0, :37] - ref1)))
    self.assertLess(err_c1, 1e-4)
    self.assertEqual(float(np.max(np.abs(out1[0, 37:]))), 0.0, "padded conv output must be 0")
    st_np = conv_state.numpy()
    self.assertLess(float(np.max(np.abs(st_np[1] - x1[0, 34:37]))), 1e-6, "conv_state[1] corrupted by padding")
    self.assertEqual(float(np.max(np.abs(st_np[0]))), 0.0, "conv_state[0] bled from slot 1")

    # Decode B=2 with slot_ids=[1, 0], positions=[37, 0] (slot 1 continues, slot 0 resets)
    x_dec = (rng.standard_normal((2, 1, C)) * 0.5).astype(np.float32)
    out_dec = _run_kernel("amd_short_conv_slots", (2, 1, C), dev,
                          conv_state, Tensor(x_dec, device=dev).realize(), w_t,
                          Tensor([1, 0], dtype=dtypes.int32, device=dev).realize(),
                          Tensor([37, 0], dtype=dtypes.int32, device=dev).realize(), UOp.const(1),
                          batch=2, max_b=max_b, tokens=1, channels=C).realize().numpy()
    y_s1 = x1[0, 34]*w[:, 0] + x1[0, 35]*w[:, 1] + x1[0, 36]*w[:, 2] + x_dec[0, 0]*w[:, 3]
    y_s0 = x_dec[1, 0]*w[:, 3]
    self.assertLess(float(np.max(np.abs(out_dec[0, 0] - _np_silu(y_s1)))), 1e-4)
    self.assertLess(float(np.max(np.abs(out_dec[1, 0] - _np_silu(y_s0)))), 1e-4)
    print(f"[Test4] short_conv_slots prefill err={err_c1:.2e}, decode PASS")

    # Now test amd_gated_delta_slots (WMMA prefill T=64 on slot 1 + scalar decode B=2 on [1, 0])
    H, V, K = 8, 128, 128
    rec = Tensor.zeros(max_b, H, V, K, dtype=dtypes.float32, device=dev).realize()
    q = (rng.standard_normal((1, H, 64, K)) * 0.08).astype(np.float32)
    k = (rng.standard_normal((1, H, 64, K)) * 0.08).astype(np.float32)
    v = (rng.standard_normal((1, H, 64, V)) * 0.2).astype(np.float32)
    beta = rng.uniform(0.05, 0.5, size=(1, H, 64)).astype(np.float32)
    alpha = rng.uniform(0.7, 0.99, size=(1, H, 64, 1)).astype(np.float32)
    # Padded steps 37..63 are exact no-ops (beta=0, alpha=1)
    beta[:, :, 37:] = 0.0
    alpha[:, :, 37:, :] = 1.0
    core_pf = _run_kernel("amd_gated_delta_slots", (1, H, 64, V), dev,
                          Tensor(q, device=dev).realize(), Tensor(k, device=dev).realize(),
                          Tensor(v, device=dev).realize(), Tensor(beta, device=dev).realize(),
                          Tensor(alpha, device=dev).realize(), rec,
                          Tensor([1], dtype=dtypes.int32, device=dev).realize(),
                          Tensor([0], dtype=dtypes.int32, device=dev).realize(),
                          batch=1, max_b=max_b, heads=H, tokens=64, v_tiles=V // 4, k_blks=K // 32, alpha_k=1, arch=12).realize().numpy()
    ref_pf, st_ref1 = _np_gdn_ref(q[:, :, :37], k[:, :, :37], v[:, :, :37], beta[:, :, :37], alpha[:, :, :37], np.zeros((1, H, V, K), np.float32))
    err_gpf = float(np.max(np.abs(core_pf[:, :, :37] - ref_pf)))
    rec_np = rec.numpy()
    err_st1 = float(np.max(np.abs(rec_np[1] - st_ref1[0])))
    self.assertEqual(float(np.max(np.abs(rec_np[0]))), 0.0, "recurrent_state[0] bled from slot 1")
    self.assertLess(err_gpf, 1e-3)
    self.assertLess(err_st1, 1e-3)

    # Decode B=2: row 0 -> slot 1 (pos=37), row 1 -> slot 0 (pos=0)
    qd = (rng.standard_normal((2, H, 1, K)) * 0.08).astype(np.float32)
    kd = (rng.standard_normal((2, H, 1, K)) * 0.08).astype(np.float32)
    vd = (rng.standard_normal((2, H, 1, V)) * 0.2).astype(np.float32)
    bd = rng.uniform(0.05, 0.5, size=(2, H, 1)).astype(np.float32)
    ad = rng.uniform(0.7, 0.99, size=(2, H, 1, 1)).astype(np.float32)
    core_dec = _run_kernel("amd_gated_delta_slots", (2, H, 1, V), dev,
                           Tensor(qd, device=dev).realize(), Tensor(kd, device=dev).realize(),
                           Tensor(vd, device=dev).realize(), Tensor(bd, device=dev).realize(),
                           Tensor(ad, device=dev).realize(), rec,
                           Tensor([1, 0], dtype=dtypes.int32, device=dev).realize(),
                           Tensor([37, 0], dtype=dtypes.int32, device=dev).realize(),
                           batch=2, max_b=max_b, heads=H, tokens=1, v_tiles=V // 4, k_blks=K // 32, alpha_k=1, arch=12).realize().numpy()
    ref_d1, _ = _np_gdn_ref(qd[0:1], kd[0:1], vd[0:1], bd[0:1], ad[0:1], st_ref1)
    ref_d0, _ = _np_gdn_ref(qd[1:2], kd[1:2], vd[1:2], bd[1:2], ad[1:2], np.zeros((1, H, V, K), np.float32))
    err_gd = max(float(np.max(np.abs(core_dec[0:1] - ref_d1))), float(np.max(np.abs(core_dec[1:2] - ref_d0))))
    print(f"[Test4] gated_delta_slots prefill err={err_gpf:.2e}, state err={err_st1:.2e}, decode err={err_gd:.2e}")
    self.assertLess(err_gd, 1e-3)

  def test_5_staging_host_ram_checkpoint_bitexact(self):
    """Verify 32 MiB VRAM+host=True staging checkpoint save/clobber/restore is bit-exact and fast."""
    dev = Device.DEFAULT
    rng = np.random.default_rng(999)
    max_b, H_KV, max_n, D = 2, 4, 2048, 256
    n_layers = 16
    stage_bytes = 32 * 1024 * 1024
    stage_u32s = stage_bytes // 4
    kv_stage = Tensor.zeros(stage_u32s, dtype=dtypes.uint32, device=dev).realize()
    hb = Buffer(dev, stage_bytes, options=BufferSpec(host=True)).ensure_allocated()
    hmv = hb.as_memoryview(allow_zero_copy=True)
    self.assertFalse(hmv.readonly, "host=True memoryview should be writable")

    # 16 FP8 KV caches + 10 GDN recurrent/conv states (1 group = 31.17 MiB)
    kvs = []
    orig_kv_slot0 = []
    for _ in range(n_layers):
      arr = rng.integers(0, 256, size=(2, max_b, H_KV, max_n, D), dtype=np.uint8)
      orig_kv_slot0.append(arr[:, 0, :, 128:1152, :].copy())
      kvs.append(Tensor(arr, dtype=dtypes.uint8, device=dev).realize())

    @TinyJit
    def pack_kv(v_sid, v_ts, v_tl):
      ds = [_run_kernel("amd_kv_block_stage_copy", (1,), dev, kv_stage, kv, v_sid, v_ts, v_tl,
                        max_b=max_b, H_KV=H_KV, n_blks=max_n // 32, d_blks=D // 64,
                        stage_u32s=stage_u32s, layer_idx=li, max_tok_len=1024, to_stage=1)
            for li, kv in enumerate(kvs)]
      Tensor.realize(*ds)
      return ds[-1]

    @TinyJit
    def unpack_kv(v_sid, v_ts, v_tl):
      ds = [_run_kernel("amd_kv_block_stage_copy", (1,), dev, kv_stage, kv, v_sid, v_ts, v_tl,
                        max_b=max_b, H_KV=H_KV, n_blks=max_n // 32, d_blks=D // 64,
                        stage_u32s=stage_u32s, layer_idx=li, max_tok_len=1024, to_stage=0)
            for li, kv in enumerate(kvs)]
      Tensor.realize(*ds)
      return ds[-1]

    v_sid = UOp.variable("s", 0, 1)
    v_ts = UOp.variable("ts", 0, max_n - 1)
    v_tl = UOp.variable("tl", 1, 1024)
    host_blk = bytearray(stage_bytes)
    blk_mv = memoryview(host_blk)

    # Warmup (capture + replay)
    for _ in range(2):
      pack_kv(v_sid.bind(0), v_ts.bind(128), v_tl.bind(1024))
      hb.copy_from(kv_stage.uop.buffer)
      Device[dev].synchronize()
      blk_mv[:] = hmv[:]
      hmv[:] = blk_mv[:]
      kv_stage.uop.buffer.copy_from(hb)
      unpack_kv(v_sid.bind(1), v_ts.bind(128), v_tl.bind(1024))
    Device[dev].synchronize()

    # Timed save from slot 0 -> host_blk -> restore into slot 1
    t0 = time.perf_counter()
    pack_kv(v_sid.bind(0), v_ts.bind(128), v_tl.bind(1024))
    hb.copy_from(kv_stage.uop.buffer)
    Device[dev].synchronize()
    blk_mv[:] = hmv[:]
    t_save = (time.perf_counter() - t0) * 1000

    t1 = time.perf_counter()
    hmv[:] = blk_mv[:]
    kv_stage.uop.buffer.copy_from(hb)
    unpack_kv(v_sid.bind(1), v_ts.bind(128), v_tl.bind(1024))
    Device[dev].synchronize()
    t_rest = (time.perf_counter() - t1) * 1000

    for li, kv in enumerate(kvs):
      got = kv.numpy()[:, 1, :, 128:1152, :]
      diffs = int(np.count_nonzero(got != orig_kv_slot0[li]))
      self.assertEqual(diffs, 0, f"layer {li} KV block restore had {diffs} differing bytes")
    print(f"[Test5] 32 MiB KV block save={t_save:.2f} ms ({32/t_save:.2f} GiB/s), restore={t_rest:.2f} ms ({32/t_rest:.2f} GiB/s) BIT-EXACT!")

    # Test 4D/3D GDN slice stage copy bit-exactness (slot 0 -> host -> slot 1)
    rec = Tensor(rng.standard_normal((max_b, 48, 128, 128)).astype(np.float32), device=dev).realize()
    conv = Tensor(rng.standard_normal((max_b, 3, 10240)).astype(np.float32), device=dev).realize()
    rec0_orig = rec.numpy()[0].copy()
    conv0_orig = conv.numpy()[0].copy()
    n_rec_u32 = 48 * 128 * 128
    n_conv_u32 = 3 * 10240
    tot_b = (n_rec_u32 + n_conv_u32) * 4
    d1 = _run_kernel("amd_slot_slice_4d_stage_copy", (1,), dev, kv_stage, rec, v_sid.bind(0),
                     max_b=max_b, d1=48, d2=128, d3=128, stage_u32s=stage_u32s, stage_off=0, to_stage=1)
    d2 = _run_kernel("amd_slot_slice_3d_stage_copy", (1,), dev, kv_stage, conv, v_sid.bind(0),
                     max_b=max_b, d1=3, d2=10240, stage_u32s=stage_u32s, stage_off=n_rec_u32, to_stage=1)
    Tensor.realize(d1, d2)
    hb.copy_from(kv_stage.uop.buffer)
    Device[dev].synchronize()
    swa_ba = bytearray(tot_b)
    swa_ba[:] = hmv[:tot_b]
    hmv[:tot_b] = swa_ba
    kv_stage.uop.buffer.copy_from(hb)
    d3 = _run_kernel("amd_slot_slice_4d_stage_copy", (1,), dev, kv_stage, rec, v_sid.bind(1),
                     max_b=max_b, d1=48, d2=128, d3=128, stage_u32s=stage_u32s, stage_off=0, to_stage=0)
    d4 = _run_kernel("amd_slot_slice_3d_stage_copy", (1,), dev, kv_stage, conv, v_sid.bind(1),
                     max_b=max_b, d1=3, d2=10240, stage_u32s=stage_u32s, stage_off=n_rec_u32, to_stage=0)
    Tensor.realize(d3, d4)
    Device[dev].synchronize()
    self.assertEqual(int(np.count_nonzero(rec.numpy()[1] != rec0_orig)), 0, "GDN rec restore mismatch")
    self.assertEqual(int(np.count_nonzero(conv.numpy()[1] != conv0_orig)), 0, "GDN conv restore mismatch")
    print("[Test5] GDN 4D+3D slice stage save/restore BIT-EXACT!")

if __name__ == "__main__":
  unittest.main(verbosity=2)
