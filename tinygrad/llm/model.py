from __future__ import annotations
import copy, enum, functools, gc, itertools, json, math, mmap, pathlib, re, struct
from dataclasses import dataclass, replace
from typing import Callable
import numpy as np
from tinygrad import Tensor, nn, UOp, TinyJit, getenv, function, dtypes, Device, Context
from tinygrad.dtype import DType, least_upper_dtype
from tinygrad.device import Buffer, BufferSpec
from tinygrad.llm.gguf import gguf_parse, gguf_shard, GGUFPackedTable, _GGML_QUANT, find_packed, ggml_data_to_tensor
from tinygrad.llm.cuda_kernels import (cuda_custom_kernels_supported, raw_native_weight, _as_contig, _supports_hw_fp4,
                                       cuda_moe_nvfp4_gemv, cuda_moe_bf16_gemv, cuda_dense_bf16_gemv,
                                       quantize_bf16_to_fp8_rowwise, cuda_dense_fp8_gemv, cuda_dense_fp8_qkvgr_gemv,
                                       cuda_moe_fp8_gemv, cuda_moe_nvfp4_grouped, cuda_moe_fp8_grouped,
                                       cuda_moe_nvfp4_grouped_tc, cuda_moe_fp8_grouped_tc,
                                       repack_nvfp4_to_soa, cuda_moe_nvfp4_gemv_soa,
                                       cuda_moe_nvfp4_grouped_soa, cuda_moe_nvfp4_grouped_tc_soa,
                                       cuda_dense_fp8_gemm_tc, cuda_dense_half_gemm_tc,
                                       pack_bf16_to_bf16x, unpack_bf16x_to_bf16, cuda_dense_bf16x_gemm,
                                       cuda_moe_group_sort, cuda_moe_router_topk, cuda_moe_router_topk_group_sort, cuda_situ_act, cuda_short_conv_step,
                                       cuda_moe_weighted_sum_conv, cuda_attn_res_mix, cuda_rmsnorm,
                                       cuda_loop_ctrl_down, cuda_loop_ctrl_gate, cuda_rel_kv_prep,
                                       cuda_rel_flash_attn, cuda_sample_logits, cuda_verify_reject_sample, cuda_verify_bv_full_rows, cuda_write_i32_buf,
                                       cuda_write_f32_buf, cuda_write_u64_buf, cuda_read_i32_buf,
                                       CUDAGraphRunner, GenericCUDAGraph, cuda_conv_rewind_batch, cuda_pack_taps_bf16)
from tinygrad.llm.hf import hf_load
from tinygrad.renderer.cstyle import HIPRenderer
from tinygrad.uop.ops import Ops, resolve, smax, ssimplify
from tinygrad.helpers import SLOP, unwrap, round_up, ceildiv, get_child, prod

StartPos = tuple[int|UOp, ...]
Sublayer = Callable[[Tensor], tuple[Tensor, Tensor|None]]

# ***** optional custom AMD UIR kernel speedups (falls back to pure tinygrad when disabled/unsupported) *****

_QUANT_TYPES = frozenset((8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 39, 40))

@functools.cache
def _amd_target_cached(device:str|tuple[str, ...]|None) -> tuple[int, ...]|None:
  dev = device[0] if isinstance(device, tuple) else device
  if dev is None or dev.split(":")[0] != "AMD": return None
  with Context(ALLOW_DEVICE_USAGE=1):
    t = getattr(Device[dev], "target", None)
    return tuple(int(x) for x in t) if t is not None and t[0] in (9, 11, 12) and isinstance(Device[dev].renderer, HIPRenderer) else None

def _amd_target(device:str|tuple[str, ...]|None) -> tuple[int, ...]|None: return _amd_target_cached(device) if SLOP else None
def amd_custom_kernels_supported(device:str|tuple[str, ...]|None) -> bool: return _amd_target(device) is not None

def _shard_shape(shape:tuple[int, ...], axis:int|None, ndev:int) -> tuple[int, ...]:
  return tuple(s // ndev if i == axis else s for i, s in enumerate(shape))

@functools.cache
def _load_kernel(name:str) -> UOp|None:
  try:
    from slopkernels import get
    return get(name)
  except ImportError:
    if not (p := pathlib.Path(__file__).resolve().parent / "kernels" / f"{name}.uir").is_file(): return None
    from tinygrad.uop.uir import parse_uir
    with Context(SPEC=0): return parse_uir(p.read_text(encoding="utf-8"))

@functools.cache
def _get_kernel(name:str, **params:int|float) -> UOp|None:
  return None if (u := _load_kernel(name)) is None else u.specialize(**params)

def _run_kernel(name:str, out_shape:tuple[int, ...], device:str|tuple[str, ...]|None,
                *args:Tensor|UOp, axis:int|None=None, **params:int|float) -> Tensor|None:
  if (kern := _get_kernel(name, **params)) is None: return None
  if kern.op is Ops.SINK and kern.arg is None:
    kern = kern.substitute({b: b.replace(src=b.src[:1] + UOp.device_range_src(device), arg=replace(b.arg, device=device))
                            for b in kern.toposort() if b.op is Ops.ALLOC and b.arg.device is None})
  out, used = UOp.alloc(out_shape, dtypes.float32, device=device, axis=axis), {p.arg.slot for p in kern.toposort() if p.op is Ops.PARAM}
  return Tensor(out.after(kern.call(out, *(UOp.const(0) if i not in used else a.uop if isinstance(a, Tensor) else a for i, a in enumerate(args, 1)))))

@functools.cache
def _iq_lut(t:int, dev:str|tuple[str, ...]) -> UOp:
  if t not in (16, 17, 18, 19, 21, 22): return UOp(Ops.STACK, (UOp.const(0, dtypes.uint32),)).cast(dtypes.uint32).copy_to_device(dev)
  from tinygrad.runtime.autogen import ggml_common as g
  grid, nw = {16:(g.iq2xxs_grid,2), 17:(g.iq2xs_grid,2), 19:(g.iq1s_grid,2), 22:(g.iq2s_grid,2), 18:(g.iq3xxs_grid,1), 21:(g.iq3s_grid,1)}[t]
  words = tuple((v >> (32*i)) & 0xffffffff for v in grid for i in range(nw))
  return UOp(Ops.STACK, tuple(UOp.const(w, dtypes.uint32) for w in words)).cast(dtypes.uint32).copy_to_device(dev)

# ***** linear & MoE layers (pure tinygrad math + optional custom kernel speedup) *****

def fp8_matmul(x:Tensor, weight:Tensor, scale:Tensor, block_size:tuple[int, int]) -> Tensor:
  block_n, block_k = block_size
  n, k = weight.shape[-2:]
  x_blocks = x.float().pad((0, -k % block_k)).unflatten(-1, (-1, block_k)).rearrange("... t g k -> ... g t k")
  w_blocks = weight.pad((0, -k % block_k)).unflatten(-1, (-1, block_k)).rearrange("... n g k -> ... g k n")
  limit = 224.0 if weight.dtype == dtypes.fp8e4m3fnuz else 448.0
  x_scale = x_blocks.abs().max(-1, keepdim=True).clamp(min_=1e-10) / limit
  partials = ((x_blocks / x_scale).clamp(-limit, limit).cast(weight.dtype).contiguous().float() @ w_blocks.float()).contiguous()
  return (partials * x_scale * scale.transpose(-1, -2).repeat_interleave(block_n, -1)[..., None, :n]).sum(-3).cast(x.dtype)

def _unview_float(t:Tensor) -> Tensor:
  # Widening half/bfloat16 to float32 is exact; preserve casts that round or change values.
  uop = t.uop
  while uop.op is Ops.CAST and uop.dtype == dtypes.float32 and uop.src[0].dtype in (dtypes.half, dtypes.bfloat16): uop = uop.src[0]
  return Tensor(uop).reshape(t.shape)

class Linear(nn.Linear):
  ggml_type:int|None = None
  packed:Tensor|None = None
  use_custom_quant = True
  shard_axis:int|None = None
  scale:Tensor|None = None
  weight_scale_inv:Tensor|None = None
  weight_block_size:tuple[int, int] = (128, 128)
  fp8_weight:Tensor|None = None
  fp8_scale:Tensor|None = None
  bf16x:tuple[Tensor, Tensor, Tensor, Tensor, int, int]|None = None
  def __init__(self, in_features:int, out_features:int, bias=True, groups:int=1):
    super().__init__(in_features, out_features, bias)
    self.in_features, self.out_features, self.groups = in_features, out_features, groups
  def set_quantized(self, decoded:Tensor):
    self.weight = decoded
    if (found:=find_packed(decoded, self.in_features)) is None: return
    self.ggml_type, self.packed, self.shard_axis = found[0], found[1], decoded.uop.axis
  def _custom_quant(self, x:Tensor, target:tuple[int, ...]) -> Tensor|None:
    assert self.ggml_type is not None and self.packed is not None
    xp = x if isinstance(x.numel(), int) else x.pad_to(x.max_shape)
    dev, x_shape, x_shard = self.packed.device, tuple(int(d) for d in xp.shape), tuple(int(d) for d in xp.uop.max_shard_shape)
    x_axis, w_axis, ndev = xp.uop.axis, self.shard_axis, len(dev) if isinstance(dev, tuple) else 1
    rows, tokens = int(prod(x_shape[:-2])), int(prod(x_shape)) // self.in_features
    out_f, in_f = self.out_features // self.groups, x_shard[-1]
    splits = self.in_features // in_f
    local_out = out_f // (ndev if ndev > 1 and w_axis == 0 and self.groups == 1 else 1)
    if (w_axis == 1) != (splits > 1) or (self.groups > 1 and (w_axis, x_axis) not in ((None, None), (0, len(x_shape) - 2))): return None
    x_in = xp.reshape(rows, self.groups, -1).permute(1, 0, 2).reshape(self.groups * rows, self.in_features) if self.groups > 1 else xp
    out_axis = 0 if self.groups > 1 and x_axis is not None else None if w_axis is None else 1 - w_axis
    raw_bytes = int(prod(int(d) for d in self.packed.uop.max_shard_shape))
    if self.groups == 1 and tokens % 16 == 0 and local_out % 16 == 0:
      arch = "cdna" if target[0] == 9 else "rdna4" if target[0] == 12 else "rdna3"
      out_shape = _shard_shape((splits * tokens, out_f), out_axis, ndev)
      x_f16 = x_in.half().contiguous().reshape(out_shape[0], in_f) if x_axis is None else x_in.half().contiguous()
      mt = 8 if out_shape[0] % 128 == 0 and out_shape[0] >= 256 else 4 if out_shape[0] % 64 == 0 else 2 if out_shape[0] % 32 == 0 else 1
      out = _run_kernel(f"{arch}_gemm_f16", out_shape, dev, self.packed, x_f16, _iq_lut(self.ggml_type, dev),
                        axis=out_axis, qtype=self.ggml_type, m_blks=out_shape[0] // (mt * 16), m_tiles=mt, out_features=local_out, in_features=in_f,
                        raw_bytes=raw_bytes)
    else:
      x_tokens = int(prod(x_shard[:-1]))
      x_flat = x_in.float().contiguous().reshape(x_tokens, in_f) if x_in.uop.axis is None else x_in.float().contiguous()
      out = _run_kernel("amd_gemv_quant_f32", _shard_shape((splits * tokens, out_f), out_axis, ndev), dev, self.packed, x_flat,
                        (lut := _iq_lut(self.ggml_type, dev)).bitcast(dtypes.int32), lut, axis=out_axis, qtype=self.ggml_type,
                        tokens=x_tokens, x_rows=x_tokens, out_features=local_out, in_features=in_f, raw_bytes=raw_bytes,
                        group_rows=rows if self.groups > 1 else 0, use_sel=0, x_share=1, ndev=1,
                        arch=target[0] if isinstance(x.numel(), int) else 0, num_experts=0)
    if out is None: return None
    if splits > 1: out = out.reshape(splits, tokens, out_f).sum(0)
    if self.groups > 1: out = out.reshape(self.groups, rows, out_f).permute(1, 0, 2)
    out = out.reshape(*x_shape[:-1], out_f)
    if not isinstance(x.numel(), int): out = out.shrink(tuple((0, s) for s in (*x.shape[:-1], out_f)))
    return out if self.bias is None else out + (self.bias.reshape(self.groups, -1) if self.groups > 1 else self.bias)

  def _custom_dense(self, x:Tensor) -> Tensor|None:
    if self.groups != 1 or not isinstance(x.numel(), int) or self.in_features % 32 != 0: return None
    if (w := _unview_float(self.weight)).uop.op is Ops.CAST or w.uop.contiguous_view() is None: return None
    w, xi = w.contiguous(), _unview_float(x).contiguous()
    ok, tokens = (dtypes.float16, dtypes.bfloat16, dtypes.float32), int(prod(x.shape[:-1]))
    if w.uop.axis is not None or xi.uop.axis is not None or w.dtype not in ok or xi.dtype not in ok or tokens >= 16: return None
    if self.bias is not None and (self.bias.uop.axis is not None or self.bias.dtype not in ok): return None
    out_dt = least_upper_dtype(w.dtype, x.dtype)
    vc = 4 if self.in_features % 128 == 0 else 1
    out = _run_kernel(f"amd_gemv_{w.dtype.name}_f32", (tokens, self.out_features),
                      w.device, w, xi.float().contiguous().reshape(tokens, self.in_features),
                      tokens=tokens, out_features=self.out_features, in_blks=self.in_features // (32 * vc), val_chunk=vc)
    if out is None: return None
    return (out if self.bias is None else out + _unview_float(self.bias).float()).cast(out_dt).reshape(*x.shape[:-1], self.out_features)

  def __call__(self, x:Tensor, x_stride_mul:int=1, x_slot:int=0, out_dtype:DType|None=None) -> Tensor:
    out = self._forward(x, x_stride_mul=x_stride_mul, x_slot=x_slot, out_dtype=out_dtype)
    return out if self.scale is None else out * self.scale

  def _forward(self, x:Tensor, x_stride_mul:int=1, x_slot:int=0, out_dtype:DType|None=None) -> Tensor:
    if self.weight_scale_inv is not None:
      out = fp8_matmul(x, self.weight, self.weight_scale_inv, self.weight_block_size)
      return out + self.bias if self.bias is not None else out
    if self.use_custom_quant and (target := _amd_target((self.packed if self.packed is not None else self.weight).device)) is not None:
      if self.ggml_type is None: self.set_quantized(self.weight)
      custom = self._custom_quant(x, target) if self.ggml_type in _QUANT_TYPES and self.packed is not None else self._custom_dense(x)
      if custom is not None: return custom
    if self.use_custom_quant and self.groups == 1 and self.weight.uop.axis is None \
        and cuda_custom_kernels_supported(self.weight.device):
      is_sym = not isinstance(x.numel(), int)
      xp = x if not is_sym else x.pad_to(x.max_shape)
      out_batch = xp.shape[:-2] if x_stride_mul > 1 else xp.shape[:-1]
      tokens = int(prod(int(d) for d in out_batch))
      use_pb = getattr(self, '_pos_buf', None) if (len(out_batch) >= 2 and int(out_batch[0]) == 1 and int(out_batch[1]) > 1) else None
      out: Tensor|None = None
      if x_stride_mul == 1 and self.bf16x is not None and self.in_features % 32 == 0:
        sm_b, exp_b, hdr_b, raw_b, O_b, I_b = self.bf16x
        in_dt = xp.dtype if xp.dtype in (dtypes.float32, dtypes.half, dtypes.bfloat16) else dtypes.float32
        x_in = _as_contig(xp, in_dt).reshape(tokens, self.in_features)
        out = cuda_dense_bf16x_gemm(sm_b, exp_b, hdr_b, raw_b, x_in, tokens, O_b, I_b,
                                    pos_buf=use_pb, out_dtype=out_dtype or dtypes.float32)
      else:
        use_fp8_tc_small = (x_stride_mul == 1 and self.fp8_weight is not None and self.fp8_scale is not None
                            and self.in_features % 64 == 0 and self.out_features >= 32 and tokens > 4)
        use_small_gemv = (not use_fp8_tc_small and (
          1 <= tokens <= 8 or (use_pb is None and self.fp8_weight is None and tokens <= 64 and self.out_features <= 256)))
        if use_small_gemv:
          x_in = _as_contig(xp, dtypes.float32).reshape(tokens * x_stride_mul, self.in_features)
          if x_stride_mul == 1 and self.fp8_weight is not None and self.fp8_scale is not None and self.in_features % 16 == 0:
            out = cuda_dense_fp8_gemv(self.fp8_weight, self.fp8_scale, x_in, tokens, self.out_features, self.in_features)
          elif self.in_features % 8 == 0 and (raw := raw_native_weight(self.weight)) is not None:
            w_buf, native_dt = raw
            out = cuda_dense_bf16_gemv(w_buf, native_dt, x_in, tokens, self.out_features, self.in_features,
                                       x_stride_mul=x_stride_mul, x_slot=x_slot)
        elif tokens > 4:
          in_dt = dtypes.half if xp.dtype == dtypes.half else dtypes.float32
          x_in = _as_contig(xp, in_dt).reshape(tokens * x_stride_mul, self.in_features)
          if x_stride_mul == 1 and self.fp8_weight is not None and self.fp8_scale is not None and self.in_features % 32 == 0:
            out = cuda_dense_fp8_gemm_tc(self.fp8_weight, self.fp8_scale, x_in, tokens, self.out_features, self.in_features,
                                         pos_buf=use_pb, out_dtype=out_dtype or dtypes.float32)
          elif self.in_features % 32 == 0 and (raw := raw_native_weight(self.weight)) is not None:
            w_buf, native_dt = raw
            out = cuda_dense_half_gemm_tc(w_buf, native_dt, x_in, tokens, self.out_features, self.in_features,
                                          pos_buf=use_pb, x_stride_mul=x_stride_mul, x_slot=x_slot)
      if out is not None:
        out = out.reshape(*out_batch, self.out_features)
        if is_sym:
          orig_batch = x.shape[:-2] if x_stride_mul > 1 else x.shape[:-1]
          out = out.shrink(tuple((0, s) for s in (*orig_batch, self.out_features)))
        if self.bias is not None: out = out + self.bias.float()
        if out_dtype == dtypes.bfloat16 and out.dtype == dtypes.bfloat16 and self.bias is None and self.scale is None:
          return out
        out_dt = dtypes.float32 if (x.dtype == dtypes.half and out.dtype == dtypes.float32) else least_upper_dtype(self.weight.dtype, x.dtype)
        return out.cast(out_dt)
    if x_stride_mul > 1: x = x[..., x_slot, :]
    if self.groups > 1:
      out = (x.unsqueeze(-2) @ self.weight.reshape(self.groups, -1, self.in_features).transpose(-1, -2)).squeeze(-2)
      return out if self.bias is None else out + self.bias.reshape(self.groups, -1)
    return super().__call__(x)

class ExpertWeights:
  """Like Linear but with num_experts dimension. Weight shape: (num_experts, out_features, in_features)."""
  ggml_type:int|None = None
  _quant_checked = False
  use_custom_quant = True
  scale:Tensor|None = None
  weight_scale_inv:Tensor|None = None
  weight_block_size:tuple[int, int] = (128, 128)
  fp8_weight:Tensor|None = None
  fp8_scale:Tensor|None = None
  def __init__(self, num_experts:int, in_features:int, out_features:int, bias:bool=False):
    self.in_features, self.weight = in_features, Tensor.zeros(num_experts, out_features, in_features)
    if bias: self.bias = Tensor.zeros(num_experts, out_features)
  def set_quantized(self):
    self._quant_checked = True
    if (found:=find_packed(self.weight, self.in_features)) is not None: self.ggml_type, self.packed = found
  def _packed_moe(self, sel:Tensor, x:Tensor) -> Tensor|None:
    if self.ggml_type is None or self.weight.uop.axis is not None: return None
    E, O, I = (int(d) for d in self.weight.shape)
    if int(self.packed.numel()) % E != 0: return None
    expert_bytes = int(self.packed.numel()) // E
    T = sel.shape[1]
    sel_p, x_p = (sel, x) if isinstance(T, int) else (sel.pad_to(sel.max_shape, value=0), x.pad_to(x.max_shape))
    sel_packed = self.packed.reshape(E, expert_bytes)[sel_p].contiguous()
    n_elems = int(prod(int(d) for d in sel_p.shape)) * O * I
    w_sel = ggml_data_to_tensor(sel_packed.flatten(), n_elems, self.ggml_type).cast(self.weight.dtype).reshape(*sel_p.shape, O, I)
    ret = (x_p.unsqueeze(-2) @ w_sel.transpose(-1, -2)).contiguous().squeeze(-2)
    return ret if isinstance(T, int) else ret[:, :T]
  def _custom_moe(self, sel:Tensor, x:Tensor, target:tuple[int, ...]) -> Tensor|None:
    assert self.ggml_type is not None
    T = sel.shape[1]
    sel_p, x_p = (sel, x) if isinstance(T, int) else (sel.pad_to(sel.max_shape, value=-1), x.pad_to(x.max_shape))
    (B, Tm, slots), dev, w_axis = (int(s) for s in sel_p.shape[-3:]), self.packed.device, self.weight.uop.axis
    local_in, x_slots = int(x_p.uop.max_shard_shape[-1]), int(x_p.shape[-2])
    local_out, global_out = int(self.weight.uop.max_shard_shape[1]), int(self.weight.shape[1])
    ndev, splits = int(self.weight.shape[0]) // int(self.weight.uop.shard_shape[0]), self.in_features // local_in
    if (w_axis == 2) != (splits > 1) or x_slots not in (1, slots): return None
    x_rows, raw_bytes = B * Tm * x_slots, int(prod(int(d) for d in self.packed.uop.max_shard_shape))
    x_flat = x_p.float().contiguous().reshape(x_rows, local_in) if x_p.uop.axis is None else x_p.float().contiguous()
    out_axis = 0 if w_axis == 2 else w_axis
    out_shape = _shard_shape((splits * ndev * B * Tm * slots, global_out), out_axis,
                             ndev if w_axis == 0 else splits if w_axis == 2 else (global_out // local_out))
    out = _run_kernel("amd_gemv_quant_f32", out_shape, dev, self.packed, x_flat, sel_p.cast(dtypes.int32).flatten(),
                      _iq_lut(self.ggml_type, dev), axis=out_axis, qtype=self.ggml_type, tokens=B * Tm * slots, x_rows=x_rows,
                      out_features=local_out, in_features=local_in, raw_bytes=raw_bytes, group_rows=0, use_sel=1, x_share=slots // x_slots,
                      ndev=ndev, arch=target[0], num_experts=int(self.weight.shape[0]))
    if out is None: return None
    out = (out.reshape(splits, B, Tm, slots, global_out).sum(0) if splits > 1 else
           out.reshape((ndev, B, Tm, slots, global_out) if ndev > 1 else (B, Tm, slots, global_out)))
    return out if isinstance(T, int) else out[..., :T, :, :]
  def __call__(self, sel:Tensor, x:Tensor, fused_situ:tuple[float, float]|None=None,
               out_dtype:DType|None=None, probs:Tensor|None=None,
               pre_sorted:tuple[Tensor, Tensor, Tensor, int, int]|None=None,
               nvfp4_out:bool=False, x_nvfp4:tuple[Tensor, Tensor]|None=None,
               rank_order:bool=False,
               mxfp8_out:bool=False, x_mxfp8:tuple[Tensor, Tensor]|None=None):
    if self.weight_scale_inv is not None:
      ret = fp8_matmul(x.unsqueeze(-2), self.weight[sel], self.weight_scale_inv[sel], self.weight_block_size).squeeze(-2)
    else:
      target = _amd_target(self.weight.device) if self.use_custom_quant else None
      if not self._quant_checked:
        self.set_quantized()
      out = (self._custom_moe(sel, x, target) if target is not None and self.ggml_type in _QUANT_TYPES
             and not (self.weight.uop.axis == 0 and hasattr(self, 'bias')) else None)
      if out is None and self.use_custom_quant and self.weight.uop.axis is None and cuda_custom_kernels_supported(self.weight.device):
        T = sel.shape[1]
        sel_p = sel if isinstance(T, int) else sel.pad_to(sel.max_shape, value=0)
        x_quant = x_nvfp4 if x_nvfp4 is not None else x_mxfp8
        x_p = x if (x_quant is not None or isinstance(T, int)) else x.pad_to(x.max_shape)
        E, O, I = (int(d) for d in self.weight.shape)
        B, Tm, slots = (int(d) for d in sel_p.shape)
        x_slots = slots if x_quant is not None else int(x_p.shape[-2])
        if x_slots in (1, slots):
          M = B * Tm
          if x_quant is not None:
            x_rows, x_share = int(x_quant[0].shape[0]), 1
            assert x_rows == M * slots
          else:
            x_rows, x_share = M * x_slots, slots // x_slots
          is_slot_decode = (B > 1 and getattr(self, '_pos_buf', None) is not None)
          slot_stride = Tm * slots
          use_pb = getattr(self, '_pos_buf', None) if ((B == 1 and Tm > 1) or is_slot_decode) else None
          sel_flat = _as_contig(sel_p, dtypes.int32).flatten()
          fs = fused_situ if (fused_situ is not None and not hasattr(self, 'bias')) else None
          O_out = (O // 2) if fs is not None else O
          can_fuse_probs = (fs is None and probs is not None and not hasattr(self, 'bias'))
          probs_flat = _as_contig(probs if isinstance(T, int) else probs.pad_to(probs.max_shape), dtypes.float32).flatten() if can_fuse_probs and probs is not None else None
          tc_out_dt = out_dtype if ((fs is not None and out_dtype == dtypes.half) or (fs is None and probs is None and out_dtype == dtypes.bfloat16)) else dtypes.float32
          if self.ggml_type == 40 and I % 64 == 0:
            sc_f32 = getattr(self, '_scale_f32', None)
            if sc_f32 is None and self.scale is not None: sc_f32 = self.scale.float().contiguous()
            wq, wsc = getattr(self, '_nvfp4_q', None), getattr(self, '_nvfp4_sc', None)
            if wq is not None and wsc is not None and getattr(self, '_nvfp4_paired', False) == (fs is not None):
              if M == 1 or E > 128:
                x_flat = _as_contig(x_p, dtypes.float32).reshape(x_rows, I)
                raw_out = cuda_moe_nvfp4_gemv_soa(wq, wsc, x_flat, sel_flat, E, O, I, x_share, scale=sc_f32, fused_situ=fs)
                used_fused_probs, keep_f16 = False, False
              elif M < 16:
                x_flat = _as_contig(x_p, dtypes.float32).reshape(x_rows, I)
                raw_out = cuda_moe_nvfp4_grouped_soa(wq, wsc, x_flat, sel_flat, E, O, I, x_share, scale=sc_f32, pos_buf=use_pb, k_per_tok=slots,
                                                     fused_situ=fs, slot_mask=is_slot_decode, slot_stride=slot_stride, pre_sorted=pre_sorted)
                used_fused_probs, keep_f16 = False, False
              else:
                x_flat = x_nvfp4[0] if x_nvfp4 is not None else _as_contig(x_p, dtypes.half if x_p.dtype == dtypes.half else dtypes.float32).reshape(x_rows, I)
                raw_out = cuda_moe_nvfp4_grouped_tc_soa(wq, wsc, x_flat, sel_flat, E, O, I, x_share, scale=sc_f32, pos_buf=use_pb, k_per_tok=slots, fused_situ=fs,
                                                        out_dtype=tc_out_dt, probs=probs_flat, slot_mask=is_slot_decode, slot_stride=slot_stride, pre_sorted=pre_sorted,
                                                        nvfp4_out=nvfp4_out, x_nvfp4=x_nvfp4, rank_order=rank_order)
                if nvfp4_out and isinstance(raw_out, tuple): return raw_out
                used_fused_probs, keep_f16 = (probs_flat is not None), (tc_out_dt in (dtypes.half, dtypes.bfloat16))
            else:
              x_flat = _as_contig(x_p, dtypes.float32).reshape(x_rows, I)
              used_fused_probs, keep_f16 = False, False
              if M == 1 or E > 128:
                raw_out = cuda_moe_nvfp4_gemv(self.packed, x_flat, sel_flat, E, O, I, x_share, scale=sc_f32, fused_situ=fs)
              elif M < 16:
                raw_out = cuda_moe_nvfp4_grouped(self.packed, x_flat, sel_flat, E, O, I, x_share, scale=sc_f32, pos_buf=use_pb, k_per_tok=slots, fused_situ=fs)
              else:
                raw_out = cuda_moe_nvfp4_grouped_tc(self.packed, x_flat, sel_flat, E, O, I, x_share, scale=sc_f32, pos_buf=use_pb, k_per_tok=slots, fused_situ=fs)
            if used_fused_probs:
              out = raw_out.reshape(B, Tm, O_out).cast(least_upper_dtype(self.weight.dtype, probs.dtype if probs is not None else dtypes.float32))
              return out if isinstance(T, int) else out[:, :T]
            if keep_f16:
              out = raw_out.reshape(B, Tm, slots, O_out)
              return out if isinstance(T, int) else out[:, :T]
            out = raw_out.reshape(B, Tm, slots, O_out).cast(dtypes.float32 if out_dtype == dtypes.float32 else least_upper_dtype(self.weight.dtype, x.dtype))
            if not isinstance(T, int): out = out[:, :T]
            return out if not hasattr(self, 'bias') else out + self.bias[sel]
          elif self.fp8_weight is not None and self.fp8_scale is not None and I % 16 == 0:
            if M == 1 or E > 128:
              x_flat = _as_contig(x_p, dtypes.float32).reshape(x_rows, I)
              raw_out = cuda_moe_fp8_gemv(self.fp8_weight, self.fp8_scale, x_flat, sel_flat, E, O, I, x_share, fused_situ=fs)
              used_fused_probs, keep_f16 = False, False
            elif M < 16 or I % 64 != 0:
              x_flat = _as_contig(x_p, dtypes.float32).reshape(x_rows, I)
              raw_out = cuda_moe_fp8_grouped(self.fp8_weight, self.fp8_scale, x_flat, sel_flat, E, O, I, x_share, pos_buf=use_pb, k_per_tok=slots,
                                             fused_situ=fs, slot_mask=is_slot_decode, slot_stride=slot_stride, pre_sorted=pre_sorted)
              used_fused_probs, keep_f16 = False, False
            else:
              x_flat = x_mxfp8[0] if x_mxfp8 is not None else _as_contig(x_p, dtypes.half if x_p.dtype == dtypes.half else dtypes.float32).reshape(x_rows, I)
              raw_out = cuda_moe_fp8_grouped_tc(self.fp8_weight, self.fp8_scale, x_flat, sel_flat, E, O, I, x_share, pos_buf=use_pb, k_per_tok=slots, fused_situ=fs,
                                                out_dtype=tc_out_dt, probs=probs_flat, slot_mask=is_slot_decode, slot_stride=slot_stride, pre_sorted=pre_sorted,
                                                mxfp8_out=mxfp8_out, x_mxfp8=x_mxfp8, rank_order=rank_order)
              if mxfp8_out and isinstance(raw_out, tuple): return raw_out
              used_fused_probs, keep_f16 = (probs_flat is not None), (tc_out_dt in (dtypes.half, dtypes.bfloat16))
            if used_fused_probs:
              out = raw_out.reshape(B, Tm, O_out).cast(least_upper_dtype(self.weight.dtype, probs.dtype if probs is not None else dtypes.float32))
              return out if isinstance(T, int) else out[:, :T]
            if keep_f16:
              out = raw_out.reshape(B, Tm, slots, O_out)
              return out if isinstance(T, int) else out[:, :T]
            out = raw_out.reshape(B, Tm, slots, O_out).cast(dtypes.float32 if out_dtype == dtypes.float32 else least_upper_dtype(self.weight.dtype, x.dtype))
            if not isinstance(T, int): out = out[:, :T]
            return out if (fs is not None or not hasattr(self, 'bias')) else out + self.bias[sel]
          elif self.ggml_type is None and I % 8 == 0 and (raw := raw_native_weight(self.weight)) is not None:
            x_flat = _as_contig(x_p, dtypes.float32).reshape(x_rows, I)
            w_buf, native_dt = raw
            raw_out = cuda_moe_bf16_gemv(w_buf, native_dt, x_flat, sel_flat, E, O, I, x_share, pos_buf=use_pb, k_per_tok=slots)
            if fs is not None:
              out = cuda_situ_act(raw_out.reshape(B, Tm, slots, O), fs[0], fs[1])
            else:
              out = raw_out.reshape(B, Tm, slots, O).cast(least_upper_dtype(self.weight.dtype, x.dtype))
          if out is not None and not isinstance(T, int): out = out[:, :T]
      if out is None and self.ggml_type is not None: out = self._packed_moe(sel, x)
      ret = out if out is not None else (x.unsqueeze(-2) @ self.weight[sel].transpose(-1, -2)).contiguous().squeeze(-2)
      if fused_situ is not None and out is None:
        if self.scale is not None: ret = ret * self.scale[sel].unsqueeze(-1)
        if hasattr(self, 'bias'): ret = ret + self.bias[sel]
        g, u = ret.chunk(2, -1)
        return (g / fused_situ[0]).tanh() * fused_situ[0] * g.sigmoid() * (u / fused_situ[1]).tanh() * fused_situ[1]
    if self.scale is not None: ret = ret * self.scale[sel].unsqueeze(-1)
    return ret if not hasattr(self, 'bias') else ret + self.bias[sel]

class ExpertGating(enum.IntEnum):
  SOFTMAX = 1
  SIGMOID = 2
  SOFTMAX_WEIGHT = 3  # softmax over the top-k selected logits
  SQRT_SOFTPLUS = 4

@dataclass(frozen=True)
class YaRNConfig:
  factor: float
  orig_ctx_len: int
  beta_fast: float
  beta_slow: float
  mscale: float|None = None

@functools.cache
def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0, device:str|tuple[str, ...]|None=None, yarn:YaRNConfig|None=None) -> Tensor:
  freqs = 1.0 / (theta ** (Tensor.arange(0, dim, 2) / dim))
  concentration = 1.0
  if yarn is not None and yarn.factor > 1.0:
    concentration = 0.1 * math.log(yarn.factor) + 1.0 if yarn.mscale is None else 1.0
    d_half = dim // 2
    low = max(0, math.floor(d_half * math.log(yarn.orig_ctx_len / (yarn.beta_fast * 2 * math.pi)) / math.log(theta)))
    high = min(dim-1, math.ceil(d_half * math.log(yarn.orig_ctx_len / (yarn.beta_slow * 2 * math.pi)) / math.log(theta)))
    interp = 1 - ((Tensor.arange(d_half).float() - low) / max(0.001, high-low)).clamp(0, 1)
    freqs = freqs * interp + (freqs / yarn.factor) * (1 - interp)
  freqs = Tensor.arange(end).unsqueeze(dim=1) * freqs.unsqueeze(dim=0)
  return (freqs.cos() * concentration).cat(freqs.sin() * concentration, dim=-1).clone(device)

def gated_activation(gate:Tensor, up:Tensor, config:TransformerConfig) -> Tensor:
  alpha, limit, up_bias, situ = config.swiglu_alpha, config.swiglu_limit, config.swiglu_up_bias, config.situ
  if situ is not None: return (gate / situ[0]).tanh() * situ[0] * gate.sigmoid() * (up / situ[1]).tanh() * situ[1]
  if limit is not None and limit > 0: gate, up = gate.clamp(max_=limit), up.clamp(-limit, limit)
  # TODO: remove the need for this contiguous
  return gate * (gate * alpha).sigmoid().contiguous() * (up + up_bias)

def apply_rope(x:Tensor, freqs_cis:Tensor, interleaved:bool=False, last:bool=False) -> Tensor:
  # rotates freqs_cis.shape[-1] dims of x: the leading dims by default, the trailing dims if last=True
  if (n:=freqs_cis.shape[-1]) < x.shape[-1]:
    if last: return x[..., :-n].cat(apply_rope(x[..., -n:], freqs_cis, interleaved), dim=-1)
    return apply_rope(x[..., :n], freqs_cis, interleaved).cat(x[..., n:], dim=-1)
  assert x.shape[-1] % 2 == 0
  if interleaved: x = x.rearrange("b h t (d two) -> b h t (two d)", two=2)
  cos, sin = freqs_cis.unsqueeze(-3).chunk(2, dim=-1)
  x1, x2 = x.chunk(2, dim=-1)
  x = (x1 * cos - x2 * sin).cat(x2 * cos + x1 * sin, dim=-1)
  return x.rearrange("b h t (two d) -> b h t (d two)", two=2) if interleaved else x

def _update_cache(cache:Tensor, value:Tensor, start_pos:StartPos, dim:int) -> Tensor:
  def store(c:Tensor, v:Tensor, pos:int|UOp) -> UOp:
    return c.shrink(tuple((pos, pos+v.shape[dim]) if i == dim else None for i in range(c.ndim))).uop.store(v.cast(c.dtype).uop)
  stores = ([store(cache, value, start_pos[0])] if len(start_pos) == 1 else [store(cache[b:b+1], value[b:b+1], p) for b, p in enumerate(start_pos)])
  return Tensor(cache.uop.after(*stores))

def _cache_prefix(cache:Tensor, start_pos:StartPos, n_tokens:int|UOp, dim:int) -> Tensor:
  end = ssimplify(smax(start_pos) + n_tokens)
  cache = cache.shrink(tuple((0, end) if i == dim else None for i in range(cache.ndim)))
  if len(start_pos) > 1:
    keys = Tensor.arange(end).reshape(tuple(end if i == dim else 1 for i in range(cache.ndim)))
    ends = (Tensor.stack(*(Tensor(p) for p in start_pos)) + Tensor(n_tokens)).reshape(len(start_pos), *((1,) * (cache.ndim-1)))
    cache = (keys < ends).where(cache, 0)  # future entries can be uninitialized, including NaNs
  return cache

def sink_attention(q:Tensor, k:Tensor, v:Tensor, mask:Tensor|None, sink:Tensor|None) -> Tensor:
  if sink is not None:
    (B, H, T), S = q.shape[:3], k.shape[-2]
    k, v = (z.cat(z[..., :1, :].const_like(0), dim=-2) for z in (k, v))
    mask = (Tensor.zeros(1, 1, T, S, dtype=q.dtype, buffer=False) if mask is None else mask).expand(B, H, T, S).cat(sink.expand(B, H, T, 1), dim=-1)
  return q.scaled_dot_product_attention(k, v, attn_mask=mask, enable_gqa=True)

def _causal_mask(x:Tensor, start_pos:StartPos, window:int=0) -> Tensor|None:
  T = x.shape[1]
  if len(start_pos) == 1 and not resolve(T != 1) and not window: return None
  q_pos = Tensor.stack(*(Tensor(p) for p in start_pos)).reshape(-1, 1, 1, 1) + Tensor.arange(T).reshape(1, 1, T, 1)
  k_pos = Tensor.arange(ssimplify(smax(start_pos) + T)).reshape(1, 1, 1, -1)
  valid = k_pos <= q_pos
  if window: valid = valid & (k_pos > q_pos-window)
  return valid.where(0.0, -math.inf).cast(x.dtype)

def clip_norm(x:Tensor, limit:float) -> Tensor: return x * (limit / x.square().sum(-1, keepdim=True).sqrt().maximum(limit))

def permute_rope(w:Tensor, n_heads:int, rope_dim:int) -> Tensor:
  x = w.reshape(n_heads, w.shape[0]//n_heads, -1)
  prefix = x.shape[1]-rope_dim
  return x[:, :prefix].cat(x[:, prefix:].rearrange("n (h two) d -> n (two h) d", two=2), dim=1).reshape(w.shape)

def topk_mask(x:Tensor, k:int) -> Tensor: return x.zeros_like(dtype=dtypes.bool).scatter(-1, x.topk(k)[1], True)

def pairwise_topk(x: Tensor, k: int) -> tuple[Tensor, Tensor]:
  n = x.shape[-1]
  vals = Tensor.arange(n).reshape(1,1,n).cast(x.dtype).expand(x.shape)
  cmp = (x.unsqueeze(-1) > x.unsqueeze(-2)) | ((x.unsqueeze(-1) == x.unsqueeze(-2)) & \
    (Tensor.arange(n).reshape(1,1,n,1) < Tensor.arange(n).reshape(1,1,1,n)))
  sel = x.const_like(0).scatter(-1, cmp.sum(axis=-1).cast('int32'), vals)[:,:,n-k:].cast('int32')
  return x.gather(-1, sel), sel

def rolling_window(state:Tensor, x:Tensor, initial:Tensor) -> tuple[Tensor, UOp]:
  # assemble the window in a static-size buffer: [state | x rows | zero-pad], state is zeroed when initial
  T, T_pad = x.shape[1], x.max_shape[1]
  window = initial.where(0, state).cat(x.cast(state.dtype), dim=1).pad_to((x.shape[0], state.shape[1] + T_pad, *x.shape[2:])).contiguous()
  # the last state.shape[1] rows before the padding become the next state
  return window, state.uop.store(window[:, T:T+state.shape[1]].uop)

def short_conv(state:Tensor, x:Tensor, weight:Tensor, initial:Tensor, dilation:int=1, silu:bool=True) -> tuple[Tensor, UOp]:
  assert state.shape[1] == (weight.shape[-1]-1)*dilation, f"state has {state.shape[1]} rows, expected {(weight.shape[-1]-1)*dilation}"
  (window, store), T_pad = rolling_window(state, x, initial), x.max_shape[1]
  out = functools.reduce(lambda a,b: a+b, (window[:, i*dilation:i*dilation+T_pad] * weight[..., i] for i in range(weight.shape[-1])))
  return out.silu() if silu else out, store

@dataclass(frozen=True)
class SSMConfig:
  conv_kernel: int
  state_size: int
  group_count: int
  time_step_rank: int
  inner_size: int
  kda: bool = False
  gate_lower_bound: float|None = None  # kda: bounded decay gate
  full_rank: tuple[bool, bool] = (False, False)  # kda: the output (g) and decay (f) gates are full rank or low rank
  silu_gate: bool = False

@dataclass(frozen=True)
class HCConfig:  # manifold-constrained hyper-connections: count residual streams, mixed by a doubly stochastic matrix
  count: int
  sinkhorn_iters: int
  eps: float
  low_rank: int = 0
  head: bool = False
  pre_delayed: bool = False

@dataclass(frozen=True)
class PLEConfig:
  layers: tuple[int, ...]
  head_dim: int
  multipliers: tuple[int, ...]
  vocab_sizes: tuple[int, ...]
  pad: int
  conv_kernel: int
  token_map: tuple[int, ...] = ()
  offset: int = 0
  cut_at_pad: bool = True

  def layer(self, i:int) -> PLEConfig|None:
    if i not in self.layers: return None
    j, n, v = self.layers.index(i), len(self.layers), self.vocab_sizes
    mults, heads = len(self.multipliers) // n, len(v) // n
    return replace(self, multipliers=self.multipliers[j*mults:][:mults], vocab_sizes=v[j*heads:][:heads], offset=sum(v[:j*heads]))

@dataclass(frozen=True)
class IndexerCandsConfig:  # later indexers search only the top blocks of source_layer
  source_layer: int
  top_k_blocks: int
  block_size: int

@dataclass(frozen=True)
class IndexerConfig:  # select top_k tokens by scoring individual keys or pools of kpool keys
  n_heads: int
  head_dim: int
  top_k: int
  kpool: int = 1
  norm_eps: float = 1e-6
  rope_dim: int = 0
  rope_interleave: bool = True
  msa: bool = False
  qsa: bool = False
  candidates: IndexerCandsConfig|None = None

@dataclass(frozen=True)
class RelAttnConfig:  # relative position attention
  length: int
  extent: int
  qk_clip: float
  rel_clip: float
  log_scale_floor: int
  log_scale_alpha: float
  conv_kernel: int

@dataclass(frozen=True)
class LoopConfig:  # run blocks [start, end) count times
  start: int
  end: int
  count: int
  gate_rank: int

@dataclass(frozen=True)
class TransformerConfig:
  num_blocks: int
  dim: int
  hidden_dim: int
  n_heads: int
  n_kv_heads: int
  norm_eps: float
  vocab_size: int
  head_dim: int
  rope_theta: float
  rope_dim: int
  v_head_dim: int
  yarn: YaRNConfig|None = None
  max_context: int = 0
  qk_norm: int = 0
  num_experts: int = 0
  num_experts_per_tok: int = 0
  norm_topk_prob: bool = False
  expert_gating_func: ExpertGating = ExpertGating.SOFTMAX
  expert_group_count: int = 0
  expert_group_used: int = 0
  q_lora_rank: int = 0
  kv_lora_rank: int = 0
  shared_expert_dim: int = 0
  ssm_layers: tuple[bool, ...] = ()
  attn_output_gate: bool = False
  attn_output_bias: bool = False
  attn_sinks: bool = False
  ssm: SSMConfig|None = None
  shared_expert_gate: bool = True
  leading_dense_blocks: int = 0
  dense_hidden_dim: int = 0
  routed_scaling_factor: float = 1.0
  qkv_bias: bool = False
  expert_bias: bool = False
  expert_proj_bias: bool = False
  swiglu_alpha: float = 1.0
  swiglu_limit: float|None = None
  swiglu_up_bias: float = 0.0
  sliding_window: int = 0
  sliding_window_layers: tuple[bool, ...] = ()
  hc: HCConfig|None = None
  indexer: IndexerConfig|None = None
  ple: PLEConfig|None = None
  indexer_shared: tuple[bool, ...] = ()
  rope_interleave: bool = False
  expert_latent_dim: int = 0
  situ: tuple[float, float]|None = None
  attn_res_block_size: int = 0
  attn_res_new_block: bool = False
  attn_res_normed: bool = False
  attn_head_gate: bool = False
  mla_nope: bool = False  # NoPE (No Positional Embeddings)
  compress_ratios: tuple[int, ...] = ()
  kv_source_layers: tuple[int, ...] = ()
  indexer_candidates: IndexerCandsConfig|None = None
  compress_rope_theta: float = 0.0
  o_groups: int = 0
  o_lora_rank: int = 0
  hash_layers: int = 0
  expert_hash: bool = False
  expert_gate_up: bool = False
  token_embd_norm: bool = False
  padded_vocab_size: int = 0
  logit_softcap: float = 0.0
  rel_attn: RelAttnConfig|None = None
  loop: LoopConfig|None = None

class AttentionResidual:
  def __init__(self, config:TransformerConfig, new_block:bool=False, queries:int|None=None):
    self.weight = Tensor.zeros(config.dim) if queries is None else Tensor.zeros(queries, config.dim)
    self.norm_eps, self.new_block, self.normed = config.norm_eps, new_block, config.attn_res_normed

  def mix(self, xs:Tensor|tuple[Tensor, ...], post_norm_w:Tensor|None=None, pos_buf:Tensor|None=None,
          last_tok_pos_buf:Tensor|None=None, out_dtype:DType=dtypes.float32) -> Tensor:
    dev = xs[0].device if isinstance(xs, tuple) else xs.device
    n_blk = len(xs) if isinstance(xs, tuple) else int(xs.shape[2])
    if (w_f32 := getattr(self, '_weight_f32', None)) is not None and cuda_custom_kernels_supported(dev) and n_blk <= 16:
      if isinstance(xs, tuple):
        T = xs[0].shape[1]
        xs_p: Tensor|tuple[Tensor, ...] = xs if isinstance(T, int) else tuple(t.pad_to(t.max_shape) for t in xs)
      else:
        T = xs.shape[1]
        xs_p = xs if isinstance(T, int) else xs.pad_to(xs.max_shape)
      out = cuda_attn_res_mix(xs_p, w_f32, self.norm_eps, self.normed, post_norm_w=post_norm_w,
                              pos_buf=pos_buf, last_tok_pos_buf=last_tok_pos_buf, out_dtype=out_dtype)
      return out if (isinstance(T, int) or last_tok_pos_buf is not None) else out[:, :T]
    if isinstance(xs, tuple): xs = Tensor.stack(*xs, dim=2)
    if last_tok_pos_buf is not None: xs = xs[:, -1:]
    xn = xs.rmsnorm(eps=self.norm_eps)
    scores = (xn.unsqueeze(-2) * self.weight.reshape(-1, xs.shape[-1])).sum(-1) * (int(xs.shape[-1])**-0.5 if self.normed else 1.0)
    out = (scores.softmax(2).unsqueeze(-1) * (xn if self.normed else xs).unsqueeze(3)).sum(2)
    out = out if self.weight.ndim > 1 else out.squeeze(2)
    if post_norm_w is not None:
      out = out.rmsnorm(eps=self.norm_eps) * post_norm_w
    return out

  def __call__(self, xs:Tensor, sublayer:Sublayer, pre:Tensor|None=None) -> tuple[Tensor, Tensor|None, Tensor|None]:
    out, aux = sublayer(self.mix(xs))
    # (B, T, N+1, D) if new_block else (B, T, N, D)
    return (xs.cat(out.unsqueeze(2), dim=2) if self.new_block else xs[:, :, :-1].cat(xs[:, :, -1:] + out.unsqueeze(2), dim=2)), aux, pre

def weighted_sum(xs:Tensor, w:Tensor) -> Tensor: return (xs * w.unsqueeze(-1)).sum(2)

class HyperConnection:
  def __init__(self, config:TransformerConfig, head:bool=False):
    self.count, self.eps, self.iters, self.norm_eps = (hc:=unwrap(config.hc)).count, hc.eps, hc.sinkhorn_iters, config.norm_eps
    self.pre_delayed = hc.pre_delayed
    self.fn = Linear(self.count * config.dim, (n:=self.count * (1 if head else 2 + self.count)), bias=False)
    self.base, self.scale = {"weight": Tensor.zeros(n)}, {"weight": Tensor.zeros(1 if head else 3)}

  def pre(self, xs:Tensor) -> tuple[Tensor, Tensor]:
    base, scale, mix = self.base["weight"], self.scale["weight"], self.fn(xs.flatten(2).rmsnorm(eps=self.norm_eps))
    return (mix[..., :self.count] * scale[0] + base[:self.count]).sigmoid() + self.eps, mix

  def mix(self, xs:Tensor) -> tuple[Tensor, Tensor]:
    pre, mix = self.pre(xs)
    return weighted_sum(xs, pre), mix

  def __call__(self, xs:Tensor, sublayer:Sublayer, pre:Tensor|None=None) -> tuple[Tensor, Tensor|None, Tensor|None]:
    """mHC: the sublayer sees a pre-weighted sum of the (B, T, hc, D) streams, its output is added back by post onto the streams mixed by comb"""
    if self.pre_delayed and pre is None: pre = Tensor([1.0] + [0.0] * (self.count - 1), device=xs.device)
    flat = xs.flatten(2)
    if _amd_target(xs.device) is not None and xs.dtype == dtypes.float32 and xs.uop.axis is None and self.count == 4:
      flat_pad = flat.pad_to(flat.max_shape).reshape(-1, flat.shape[-1])
      tokens, features = int(flat_pad.shape[0]), int(flat_pad.shape[-1])
      mix, base, scale = self.fn(flat_pad), self.base["weight"], self.scale["weight"]
      coeffs = (_run_kernel("amd_hc_coeffs", (tokens, 24), xs.device,
                            mix.float().contiguous(), flat_pad.float().contiguous(), base.float().contiguous(), scale.float().contiguous(),
                            tokens=tokens, features=features, iters=self.iters, eps=float(self.eps), norm_eps=float(self.norm_eps))
                if features % 32 == 0 else None)
      if coeffs is not None:
        coeffs = coeffs.reshape(*flat.max_shape[:-1], -1).shrink_to(*flat.shape[:-1], None)
        c = self.count
        own, post, comb = coeffs[..., :c], coeffs[..., c:2*c], coeffs[..., 2*c:].reshape(*flat.shape[:-1], c, c)
        out, aux = sublayer(weighted_sum(xs, own if pre is None else pre))
        return out.unsqueeze(2) * post.unsqueeze(-1) + (comb.transpose(-1, -2) @ xs), aux, None if pre is None else own
    (own, mix), base, scale = self.pre(xs), self.base["weight"], self.scale["weight"]
    post = (mix[..., self.count:2*self.count] * scale[1] + base[self.count:2*self.count]).sigmoid() * 2
    comb = (mix[..., 2*self.count:] * scale[2] + base[2*self.count:]).reshape(*mix.shape[:-1], self.count, self.count).softmax(-1) + self.eps
    # sinkhorn: normalize the columns then the rows, alternating, to make comb doubly stochastic
    for i in range(2 * self.iters - 1): comb = comb / (comb.sum(-1 if i % 2 else -2, keepdim=True) + self.eps)
    out, aux = sublayer(weighted_sum(xs, own if pre is None else pre))
    return out.unsqueeze(2) * post.unsqueeze(-1) + (comb.transpose(-1, -2) @ xs), aux, None if pre is None else own

class GroupedRMSNorm:  # x: (B, T, count, dim), w: (count*dim,)
  def __init__(self, count:int, dim:int, eps:float): self.weight, self.eps = Tensor.zeros(count*dim), eps
  def __call__(self, x:Tensor) -> Tensor: return x.rmsnorm(eps=self.eps) * self.weight.reshape(x.shape[-2:])

class GatedResidual(HyperConnection):
  def __init__(self, config:TransformerConfig, inject:bool=True):
    self.count, self.dim, low_rank = (hc:=unwrap(config.hc)).count, config.dim, hc.low_rank
    self.norm = GroupedRMSNorm(self.count, self.dim, config.norm_eps)
    self.down, self.up = Linear(self.count*self.dim, low_rank, bias=False), Linear(low_rank, self.count*self.dim, bias=False)
    if inject: self.inject = Linear(self.count*self.dim, self.count, bias=False)

  def mix(self, xs:Tensor) -> tuple[Tensor, Tensor]:
    xn = self.norm(xs).flatten(2)
    return (self.up((self.down(xn) / self.count).silu()).sigmoid() * xn).reshape(xs.shape).mean(2), xn

  def __call__(self, xs:Tensor, sublayer:Sublayer, pre:Tensor|None=None) -> tuple[Tensor, Tensor|None, Tensor|None]:
    mixed, xn = self.mix(xs)
    out, aux = sublayer(mixed)
    return xs + out.unsqueeze(2) * (self.inject(xn) / self.count).sigmoid().unsqueeze(-1) * 2, aux, pre

class LoopCtrl:
  def __init__(self, config:TransformerConfig):
    D, R, self.msg_query = config.dim, unwrap(config.loop).gate_rank, AttentionResidual(config, queries=4)
    self.down, self.gain, self.forget = ({n: Linear(i, o, bias=False) for n in ("q", "k", "v", "ffn")} for i, o in ((2*D, R), (R, D), (R, D)))
  def __call__(self, prev_pass:Tensor, h:Tensor, n:str) -> Tensor:
    i = ("q", "k", "v", "ffn").index(n)
    m, h = self.msg_query.mix(prev_pass)[:, :, i], h if h.ndim == 3 else h[:, :, i]  # h: (B, T, D), or (B, T, 3, D) for q, k and v
    z = self.down[n](h.rmsnorm(eps=1e-6).cat(m.rmsnorm(eps=1e-6), dim=-1))
    return h * (1 - self.forget[n](z).tanh()) + m * self.gain[n](z).tanh()

def _fuse_mxfp4_linears(linears:list[Linear], dev:str) -> Linear|None:
  if not linears: return None
  in_f = linears[0].in_features
  for l in linears:
    if l.ggml_type is None: l.set_quantized(l.weight)
    if (l.packed is None or l.ggml_type != 39 or l.bias is not None or l.scale is not None
        or l.weight_scale_inv is not None or l.groups != 1 or l.shard_axis is not None
        or l.in_features != in_f or l.packed.device != dev):
      return None
  sum_out = sum(l.out_features for l in linears)
  fused = Linear(in_f, sum_out, bias=False)
  fused.ggml_type = 39
  fused.shard_axis = None
  fused.packed = Tensor.cat(*(l.packed.flatten() for l in linears), dim=0).contiguous().realize()
  fused.weight = ggml_data_to_tensor(fused.packed, sum_out * in_f, 39).reshape(sum_out, in_f)
  for l in linears:
    l.packed = None
    l.weight = Tensor.empty(0, device=dev)
  return fused

class FFNBlock:
  def __init__(self, config:TransformerConfig):
    self.config = config

    # --- RMSNorms --------------------------------------------------------
    self.attn_norm: Callable[[Tensor], Tensor] = nn.RMSNorm(config.dim, config.norm_eps)
    self.ffn_norm:  Callable[[Tensor], Tensor] = nn.RMSNorm(config.dim, config.norm_eps)
    if config.hc is not None:
      hc = GatedResidual if config.hc.low_rank else HyperConnection
      self.hc_attn, self.hc_ffn = hc(config), hc(config)
      if config.hc.low_rank: self.attn_norm = self.ffn_norm = lambda x: x
    if config.ple is not None: self.ple = PLELayer(config)
    if config.attn_res_block_size:
      self.attn_res_score, self.ffn_res_score = AttentionResidual(config, config.attn_res_new_block), AttentionResidual(config)
    if config.loop: self.loop_ctrl = LoopCtrl(config)

    # --- feed-forward (MoE or dense) -------------------------------------
    if config.num_experts > 0:
      self.ffn_gate_inp = Linear(config.dim, config.num_experts, bias=config.expert_proj_bias)  # router
      if config.expert_bias: self.exp_probs_b = {"bias": Tensor.zeros(config.num_experts)}
      if config.expert_hash: self.ffn_gate_tid2eid = {"weight": Tensor.zeros(config.vocab_size, config.num_experts_per_tok, dtype=dtypes.int32)}
      expert_dim = config.expert_latent_dim or config.dim
      if config.expert_gate_up: self.ffn_gate_up_exps = ExpertWeights(config.num_experts, expert_dim, 2*config.hidden_dim)
      else:
        self.ffn_gate_exps = ExpertWeights(config.num_experts, expert_dim, config.hidden_dim, bias=config.expert_proj_bias)
        self.ffn_up_exps = ExpertWeights(config.num_experts, expert_dim, config.hidden_dim, bias=config.expert_proj_bias)
      self.ffn_down_exps = ExpertWeights(config.num_experts, config.hidden_dim, expert_dim, bias=config.expert_proj_bias)
      if config.shared_expert_dim > 0:
        self.ffn_gate_shexp = Linear(config.dim, config.shared_expert_dim, bias=False)
        self.ffn_up_shexp = Linear(config.dim, config.shared_expert_dim, bias=False)
        self.ffn_down_shexp = Linear(config.shared_expert_dim, config.dim, bias=False)
        if config.shared_expert_gate: self.ffn_gate_inp_shexp = {"weight": Tensor.zeros(config.dim)}
      if config.expert_latent_dim:
        self.ffn_routed_down, self.ffn_routed_up = Linear(config.dim, expert_dim, bias=False), Linear(expert_dim, config.dim, bias=False)
        self.ffn_routed_norm = nn.RMSNorm(expert_dim, config.norm_eps)
    else:
      self.ffn_gate    = Linear(config.dim, config.hidden_dim, bias=False)
      self.ffn_up      = Linear(config.dim, config.hidden_dim, bias=False)
      self.ffn_down    = Linear(config.hidden_dim, config.dim, bias=False)

  def _moe_route_and_down(self, x:Tensor, tokens:Tensor|None=None, fuse_weighted_sum:bool=False) -> tuple[Tensor, Tensor]:
    h = (self.ffn_routed_down(x) if self.config.expert_latent_dim else x).unsqueeze(2)  # (B, T, 1, D)
    logits = self.ffn_gate_inp(x)
    bias = self.exp_probs_b["bias"] if hasattr(self, 'exp_probs_b') else None
    gating, normalize_topk = self.config.expert_gating_func, self.config.norm_topk_prob
    T = x.shape[1]
    use_cuda_moe = (cuda_custom_kernels_supported(x.device) and x.uop.axis is None and self.config.expert_group_count <= 1
                    and not hasattr(self, 'ffn_gate_tid2eid') and self.config.num_experts <= 128)
    B_m, Tm_m = int(x.shape[0]), int(T if isinstance(T, int) else x.max_shape[1])
    M_max = B_m * Tm_m
    pre_sorted = None
    gu_tm: int|None = None
    dn_tm: int|None = None
    if self.config.expert_gate_up and self.config.situ is not None and use_cuda_moe and M_max >= 2 and self.config.num_experts <= 128:
      gu, dn = self.ffn_gate_up_exps, self.ffn_down_exps
      def _grp_tm(e:ExpertWeights, want_paired:bool) -> int|None:
        if not e.use_custom_quant or e.weight.uop.axis is not None or e.weight_scale_inv is not None: return None
        if getattr(e, '_nvfp4_q', None) is not None and getattr(e, '_nvfp4_sc', None) is not None and getattr(e, '_nvfp4_paired', False) == want_paired:
          if M_max >= 512 and e.in_features % 64 == 0 and _supports_hw_fp4(e.weight.device): return 128
          if M_max >= 16: return 16 if M_max <= 64 else 64
          return 4 if (M_max <= 8 and e.in_features % 128 == 0 and e.in_features <= 4608) else 8
        if e.fp8_weight is not None and e.fp8_scale is not None and e.in_features % 16 == 0:
          if M_max >= 512 and e.in_features % 64 == 0 and _supports_hw_fp4(e.weight.device): return 128
          if M_max >= 16 and e.in_features % 64 == 0: return 16 if (M_max <= 16 and getenv("MOE_FP8_TM16", 1)) else 64
          return 4 if M_max <= 4 else 8
        return None
      gu_tm, dn_tm = _grp_tm(gu, not hasattr(gu, 'bias')), _grp_tm(dn, False)
    if use_cuda_moe and gating == ExpertGating.SIGMOID and normalize_topk:
      lg_p = logits if isinstance(T, int) else logits.pad_to(logits.max_shape)
      b_f32 = getattr(self, '_exp_bias_f32', None)
      if b_f32 is None and bias is not None: b_f32 = bias.float().contiguous()
      if self.config.expert_gate_up and self.config.situ is not None and 2 <= M_max <= 64 and gu_tm is not None and gu_tm == dn_tm and getenv("FUSE_ROUTER_GS", 0):
        is_sd = (B_m > 1 and getattr(self, '_pos_buf', None) is not None)
        gs_pb = getattr(self, '_pos_buf', None) if ((B_m == 1 and Tm_m > 1) or is_sd) else None
        sel_p, probs_p, ss, tm, tc, mt = cuda_moe_router_topk_group_sort(
          lg_p, b_f32, self.config.num_experts_per_tok, self.config.routed_scaling_factor, gu_tm, pos_buf=gs_pb, slot_mask=is_sd)
        sel, probs = (sel_p, probs_p) if isinstance(T, int) else (sel_p[:, :T], probs_p[:, :T])
        pre_sorted = (ss, tm, tc, mt, gu_tm)
      else:
        rk_pb = getattr(self, '_pos_buf', None) if (int(lg_p.shape[0]) == 1 and int(lg_p.shape[1]) > 1) else None
        sel_p, probs_p = cuda_moe_router_topk(lg_p, b_f32, self.config.num_experts_per_tok, self.config.routed_scaling_factor, pos_buf=rk_pb)
        sel, probs = (sel_p, probs_p) if isinstance(T, int) else (sel_p[:, :T], probs_p[:, :T])
    else:
      # fast path: without selection bias, normalized SOFTMAX is equivalent to SOFTMAX_WEIGHT
      if gating == ExpertGating.SOFTMAX and bias is None and normalize_topk:
        gating, normalize_topk = ExpertGating.SOFTMAX_WEIGHT, False
      if   gating == ExpertGating.SOFTMAX_WEIGHT: scores = logits
      elif gating == ExpertGating.SOFTMAX:        scores = logits.softmax(-1)
      elif gating == ExpertGating.SIGMOID:        scores = logits.sigmoid()
      elif gating == ExpertGating.SQRT_SOFTPLUS:  scores = logits.softplus().sqrt()
      route_scores = scores if bias is None else scores + bias
      if self.config.expert_group_count > 1:
        groups = route_scores.unflatten(-1, (self.config.expert_group_count, -1))
        gscore = groups.topk(1 if bias is None else 2)[0].sum(-1)
        keep = topk_mask(gscore, self.config.expert_group_used)
        route_scores = keep.unsqueeze(-1).where(groups, -math.inf).flatten(-2)
      _, sel = pairwise_topk(route_scores, self.config.num_experts_per_tok)
      if hasattr(self, 'ffn_gate_tid2eid'): sel = self.ffn_gate_tid2eid["weight"][unwrap(tokens)]
      probs = scores.gather(-1, sel)
      if gating == ExpertGating.SOFTMAX_WEIGHT: probs = probs.softmax(-1)
      if normalize_topk: probs = probs / probs.sum(axis=-1, keepdim=True)
      probs = probs * self.config.routed_scaling_factor
    if self.config.expert_gate_up and self.config.situ is not None and use_cuda_moe:
      if pre_sorted is None and gu_tm is not None and gu_tm == dn_tm:
        is_sd = (B_m > 1 and getattr(self, '_pos_buf', None) is not None)
        gs_pb = getattr(self, '_pos_buf', None) if ((B_m == 1 and Tm_m > 1) or is_sd) else None
        sel_p = sel if isinstance(T, int) else sel.pad_to(sel.max_shape, value=0)
        k_tok = self.config.num_experts_per_tok
        ss, tm, tc, mt = cuda_moe_group_sort(_as_contig(sel_p, dtypes.int32).flatten(), self.config.num_experts, gu_tm,
                                             pos_buf=gs_pb, k_per_tok=k_tok, slot_mask=is_sd, slot_stride=Tm_m * k_tok)
        pre_sorted = (ss, tm, tc, mt, gu_tm)
      use_tc_path = (gu_tm in (16, 64, 128) and dn_tm in (16, 64, 128)) or (gu_tm is None and M_max >= 16)
      act_dt = dtypes.half if use_tc_path else None
      fuse_pr = probs if (fuse_weighted_sum and use_tc_path and M_max >= 128) else None
      gu, dn = self.ffn_gate_up_exps, self.ffn_down_exps
      use_nvfp4_pipe = (gu_tm in (64, 128) and dn_tm in (64, 128) and M_max >= 128
                        and getattr(gu, '_nvfp4_q', None) is not None and getattr(dn, '_nvfp4_q', None) is not None
                        and not hasattr(gu, 'bias') and not hasattr(dn, 'bias')
                        and gu.in_features % 64 == 0 and dn.in_features % 64 == 0 and (int(gu.weight.shape[1]) // 2) % 64 == 0
                        and _supports_hw_fp4(gu.weight.device))
      use_fp8_mxfp8_pipe = (gu_tm == 128 and dn_tm == 128 and M_max >= 512
                            and gu.fp8_weight is not None and dn.fp8_weight is not None
                            and not hasattr(gu, 'bias') and not hasattr(dn, 'bias')
                            and gu.in_features % 64 == 0 and dn.in_features % 64 == 0 and (int(gu.weight.shape[1]) // 2) % 64 == 0
                            and _supports_hw_fp4(gu.weight.device))
      if use_nvfp4_pipe:
        act_fp4 = gu(sel, h, fused_situ=self.config.situ, nvfp4_out=True, pre_sorted=pre_sorted, rank_order=True)
        x_down = dn(sel, h, probs=None, out_dtype=dtypes.bfloat16, pre_sorted=pre_sorted, x_nvfp4=act_fp4, rank_order=True)
      elif use_fp8_mxfp8_pipe:
        act_fp8 = gu(sel, h, fused_situ=self.config.situ, mxfp8_out=True, pre_sorted=pre_sorted, rank_order=True)
        x_down = dn(sel, h, probs=None, out_dtype=dtypes.bfloat16, pre_sorted=pre_sorted, x_mxfp8=act_fp8, rank_order=True)
      else:
        act = gu(sel, h, fused_situ=self.config.situ, out_dtype=act_dt, pre_sorted=pre_sorted)
        x_down = dn(sel, act, probs=fuse_pr, out_dtype=(dtypes.float32 if (fuse_pr is None and B_m > 1) else None), pre_sorted=pre_sorted)
    else:
      gate, up = self.ffn_gate_up_exps(sel, h).chunk(2, -1) if self.config.expert_gate_up else (self.ffn_gate_exps(sel, h), self.ffn_up_exps(sel, h))
      x_down = self.ffn_down_exps(sel, gated_activation(gate, up, self.config).contiguous())
    return x_down, probs

  def _feed_forward(self, x:Tensor, tokens:Tensor|None=None) -> Tensor:
    if hasattr(self, 'ffn_down_exps'):
      x_down, probs = self._moe_route_and_down(x, tokens)
      out = x_down if x_down.ndim == 3 else (x_down * probs.unsqueeze(-1)).sum(axis=-2)  # ([ndev,] B, T, D)
      if out.ndim == x.ndim + 1: out = out.sum(0)
      if self.config.expert_latent_dim: out = self.ffn_routed_up(self.ffn_routed_norm(out))
      if hasattr(self, 'ffn_gate_shexp'):
        shexp = self.ffn_down_shexp(gated_activation(self.ffn_gate_shexp(x), self.ffn_up_shexp(x), self.config).contiguous())
        if hasattr(self, 'ffn_gate_inp_shexp'): shexp = shexp * (x * self.ffn_gate_inp_shexp["weight"]).sum(axis=-1, keepdim=True).sigmoid()
        out = out + shexp
      return out
    return self.ffn_down(gated_activation(self.ffn_gate(x), self.ffn_up(x), self.config))

  # given the token-prefix match, return how much cached state this block can still reuse
  def _reusable_prefix_len(self, prefix_len:int, cached_len:int) -> int: return prefix_len
  def _init_state(self, x:Tensor): raise NotImplementedError
  def _attention(self, x:Tensor, start_pos:StartPos, idx_mask:Tensor|None=None) -> Tensor: raise NotImplementedError
  def _indexer_mask(self, x:Tensor, start_pos:StartPos, idx_mask:Tensor|None) -> Tensor|None:
    # a full indexer layer selects the top-k tokens for itself and the shared layers after it (MLATransformerBlock)
    return idx_mask
  def _attend(self, x:Tensor, start_pos:StartPos, idx_mask:Tensor|None) -> tuple[Tensor, Tensor|None]:
    mask = self._indexer_mask(x, start_pos, idx_mask)
    return self._attention(x, start_pos, mask), mask

  def __call__(self, x:Tensor|tuple[Tensor, ...], start_pos:StartPos, idx_mask:Tensor|None=None, tokens:Tensor|None=None, pre:Tensor|None=None,
               prev_pass:Tensor|tuple[Tensor, ...]|None=None):
    x0 = x[0] if isinstance(x, tuple) else x
    self._init_state(x0)
    if hasattr(self, 'ple'): self.ple._init_state(x0)
    if isinstance(x, tuple):
      n_res = len(x)
      pp_tup = prev_pass if isinstance(prev_pass, tuple) else (() if prev_pass is None else (prev_pass,))
      n_prev = len(pp_tup)
      @function(precompile=True, allow_implicit=True)
      def _run_tup(start_pos:StartPos, idx_mask:Tensor|None, tokens:Tensor|None, pre:Tensor|None, *dyn:Tensor):
        xs = dyn[:n_res]
        pp = dyn[n_res:n_res+n_prev] if n_prev else None
        assert isinstance(self, RelAttentionBlock) and getattr(self, '_pos_buf', None) is not None
        window = self.config.sliding_window
        attn_pn_w = getattr(self, '_attn_norm_w_f32', None) if window else getattr(self, '_qkv_inp_norm_w_f32', None)
        ffn_pn_w = getattr(self, '_ffn_norm_w_f32', None)
        use_pb = self._pos_buf if (int(xs[0].shape[0]) == 1 and int(xs[0].max_shape[1]) > 1) else None
        out_dt = dtypes.half if (int(xs[0].shape[0]) == 1 and int(xs[0].max_shape[1]) >= 64) else dtypes.float32
        if pp is None:
          h_attn = self.attn_res_score.mix(xs, post_norm_w=attn_pn_w, pos_buf=use_pb, out_dtype=out_dt) if attn_pn_w is not None else self.attn_norm(self.attn_res_score.mix(xs, pos_buf=use_pb))
          xs = self._attention(h_attn, start_pos, idx_mask, pre_normed=(attn_pn_w is not None),
                               res_blocks=xs, res_new_block=self.attn_res_score.new_block)
          h_ffn = self.ffn_res_score.mix(xs, post_norm_w=ffn_pn_w, pos_buf=use_pb, out_dtype=out_dt) if ffn_pn_w is not None else self.ffn_norm(self.ffn_res_score.mix(xs, pos_buf=use_pb))
          out_xs = self._feed_forward(h_ffn, tokens, res_blocks=xs)
          return (out_xs[-1], *(t for t in (idx_mask, pre) if t is not None))
        T, T_pad, D = xs[0].shape[1], int(xs[0].max_shape[1]), self.config.dim
        lc_dt = dtypes.bfloat16 if (int(xs[0].shape[0]) == 1 and T_pad >= 64) else dtypes.float32
        pp_p = pp if isinstance(T, int) else tuple(t.pad_to((int(t.shape[0]), T_pad, D)) for t in pp)
        msgs = self.loop_ctrl.msg_query.mix(pp_p, pos_buf=use_pb, out_dtype=lc_dt)
        lc = self.loop_ctrl
        h_raw = self.attn_res_score.mix(xs, pos_buf=use_pb, out_dtype=lc_dt)
        h_p = h_raw if isinstance(T, int) else h_raw.pad_to((int(h_raw.shape[0]), T_pad, *h_raw.shape[2:]))
        h_bcast = (h_p.ndim == 3)
        z_qkv = cuda_loop_ctrl_down(h_p, msgs, lc._down_qkv, lc._native_dt, 3, lc._gate_rank, D, 0, h_bcast, 1e-6, pos_buf=use_pb)
        y_qkv_dt = lc_dt if attn_pn_w is not None else dtypes.float32
        y_qkv = cuda_loop_ctrl_gate(h_p, msgs, z_qkv, lc._fg_qkv, lc._native_dt, 3, lc._gate_rank, D, 0, h_bcast, pos_buf=use_pb, out_dtype=y_qkv_dt)
        h_attn = cuda_rmsnorm(y_qkv, attn_pn_w, self.config.norm_eps, pos_buf=use_pb, out_dtype=out_dt) if attn_pn_w is not None else self.attn_norm(y_qkv)
        if not isinstance(T, int): h_attn = h_attn[:, :T]
        xs = self._attention(h_attn, start_pos, idx_mask, pre_normed=(attn_pn_w is not None),
                             res_blocks=xs, res_new_block=self.attn_res_score.new_block)
        h_f = self.ffn_res_score.mix(xs, pos_buf=use_pb, out_dtype=lc_dt)
        hf_p = h_f if isinstance(T, int) else h_f.pad_to((int(h_f.shape[0]), T_pad, D))
        z_f = cuda_loop_ctrl_down(hf_p, msgs, lc._down_ffn, lc._native_dt, 1, lc._gate_rank, D, 3, True, 1e-6, pos_buf=use_pb)
        y_f_dt = lc_dt if ffn_pn_w is not None else dtypes.float32
        y_f = cuda_loop_ctrl_gate(hf_p, msgs, z_f, lc._fg_ffn, lc._native_dt, 1, lc._gate_rank, D, 3, True, pos_buf=use_pb, out_dtype=y_f_dt)
        h_ffn = cuda_rmsnorm(y_f, ffn_pn_w, self.config.norm_eps, pos_buf=use_pb, out_dtype=out_dt) if ffn_pn_w is not None else self.ffn_norm(y_f)
        if not isinstance(T, int): h_ffn = h_ffn[:, :T]
        out_xs = self._feed_forward(h_ffn, tokens, res_blocks=xs)
        return (out_xs[-1], *(t for t in (idx_mask, pre) if t is not None))
      ret = _run_tup(start_pos, idx_mask, tokens, pre, *x, *pp_tup)
      new_partial, *rest = ret
      out_tup = (*x, new_partial) if self.attn_res_score.new_block else (*x[:-1], new_partial)
      return out_tup, rest[0] if rest else None, pre
    # we pass in the weights implicitly so we unpack the GGUF on the fly
    @function(precompile=True, allow_implicit=True)
    def _run(x:Tensor, start_pos:StartPos, idx_mask:Tensor|None, tokens:Tensor|None, pre:Tensor|None, prev_pass:Tensor|None):
      if hasattr(self, 'ple'): x = x + self.ple(x, start_pos)  # (B, T, hc, D)
      if (isinstance(self, RelAttentionBlock) and getattr(self, '_pos_buf', None) is not None and self.config.attn_res_block_size
          and self.config.hc is None and cuda_custom_kernels_supported(x.device)):
        window = self.config.sliding_window
        attn_pn_w = getattr(self, '_attn_norm_w_f32', None) if window else getattr(self, '_qkv_inp_norm_w_f32', None)
        ffn_pn_w = getattr(self, '_ffn_norm_w_f32', None)
        use_pb = self._pos_buf if (int(x.shape[0]) == 1 and int(x.max_shape[1]) > 1) else None
        if prev_pass is None:
          h_attn = self.attn_res_score.mix(x, post_norm_w=attn_pn_w, pos_buf=use_pb) if attn_pn_w is not None else self.attn_norm(self.attn_res_score.mix(x, pos_buf=use_pb))
          x = self._attention(h_attn, start_pos, idx_mask, pre_normed=(attn_pn_w is not None),
                              res_xs=x, res_new_block=self.attn_res_score.new_block)
          h_ffn = self.ffn_res_score.mix(x, post_norm_w=ffn_pn_w, pos_buf=use_pb) if ffn_pn_w is not None else self.ffn_norm(self.ffn_res_score.mix(x, pos_buf=use_pb))
          out = self._feed_forward(h_ffn, tokens, res_xs=x)
          return (out, *(t for t in (idx_mask, pre) if t is not None))
        if getattr(self.loop_ctrl, '_down_qkv', None) is not None:
          T, T_pad, D = x.shape[1], int(x.max_shape[1]), self.config.dim
          pp = prev_pass if isinstance(T, int) else prev_pass.pad_to((int(prev_pass.shape[0]), T_pad, int(prev_pass.shape[2]), D))
          msgs = self.loop_ctrl.msg_query.mix(pp, pos_buf=use_pb)
          lc = self.loop_ctrl
          h_raw = self.attn_res_score.mix(x, pos_buf=use_pb)
          h_p = h_raw if isinstance(T, int) else h_raw.pad_to((int(h_raw.shape[0]), T_pad, *h_raw.shape[2:]))
          h_bcast = (h_p.ndim == 3)
          z_qkv = cuda_loop_ctrl_down(h_p, msgs, lc._down_qkv, lc._native_dt, 3, lc._gate_rank, D, 0, h_bcast, 1e-6, pos_buf=use_pb)
          y_qkv = cuda_loop_ctrl_gate(h_p, msgs, z_qkv, lc._fg_qkv, lc._native_dt, 3, lc._gate_rank, D, 0, h_bcast, pos_buf=use_pb)
          h_attn = cuda_rmsnorm(y_qkv, attn_pn_w, self.config.norm_eps, pos_buf=use_pb) if attn_pn_w is not None else self.attn_norm(y_qkv)
          if not isinstance(T, int): h_attn = h_attn[:, :T]
          x = self._attention(h_attn, start_pos, idx_mask, pre_normed=(attn_pn_w is not None),
                              res_xs=x, res_new_block=self.attn_res_score.new_block)
          h_f = self.ffn_res_score.mix(x, pos_buf=use_pb)
          hf_p = h_f if isinstance(T, int) else h_f.pad_to((int(h_f.shape[0]), T_pad, D))
          z_f = cuda_loop_ctrl_down(hf_p, msgs, lc._down_ffn, lc._native_dt, 1, lc._gate_rank, D, 3, True, 1e-6, pos_buf=use_pb)
          y_f = cuda_loop_ctrl_gate(hf_p, msgs, z_f, lc._fg_ffn, lc._native_dt, 1, lc._gate_rank, D, 3, True, pos_buf=use_pb)
          h_ffn = cuda_rmsnorm(y_f, ffn_pn_w, self.config.norm_eps, pos_buf=use_pb) if ffn_pn_w is not None else self.ffn_norm(y_f)
          if not isinstance(T, int): h_ffn = h_ffn[:, :T]
          out = self._feed_forward(h_ffn, tokens, res_xs=x)
          return (out, *(t for t in (idx_mask, pre) if t is not None))
      def attn_in(h): return h if prev_pass is None else Tensor.stack(*(self.loop_ctrl(prev_pass, h, n) for n in "qkv"), dim=2)
      def ffn_in(h): return h if prev_pass is None else self.loop_ctrl(prev_pass, h, "ffn")
      res_attn = res_ffn = lambda xs, sublayer, pre: (xs + (ret:=sublayer(xs))[0], ret[1], pre)
      if self.config.hc is not None: res_attn, res_ffn = self.hc_attn, self.hc_ffn
      elif self.config.attn_res_block_size: res_attn, res_ffn = self.attn_res_score, self.ffn_res_score
      x, idx_mask, pre = res_attn(x, lambda h: self._attend(self.attn_norm(attn_in(h)), start_pos, idx_mask), pre)
      out, _, pre = res_ffn(x, lambda h: (self._feed_forward(self.ffn_norm(ffn_in(h)), tokens), None), pre)
      return (out.contiguous(), *(t for t in (idx_mask, pre) if t is not None))
    out, *rest = _run(x, start_pos, idx_mask, tokens, pre, prev_pass)
    if (hc:=self.config.hc) is not None and hc.pre_delayed: pre = rest.pop()
    return out, rest[0] if rest else None, pre

  def _feed_forward_amd(self, x:Tensor) -> Tensor:
    fused = getattr(self, "_amd_ffn_gate_up", None)
    if fused is not None:
      g, u = fused(x).chunk(2, dim=-1)
      c = self.config
      if c.situ is None and (c.swiglu_limit is None or c.swiglu_limit <= 0) and c.swiglu_alpha == 1.0 and c.swiglu_up_bias == 0.0:
        return self.ffn_down(g.silu() * u)
      return self.ffn_down(gated_activation(g, u, c))
    return self._feed_forward(x, None)

  def forward_amd_slots(self, x:Tensor, slot_ids:Tensor, positions:Tensor, kv_lens:Tensor|None,
                        start_pos:int|UOp, T_valid:int|UOp, max_kv_len:UOp|None, slot_id_uop:UOp|None,
                        t_valid_t:Tensor|None) -> Tensor:
    self._init_state(x)
    @function(precompile=True, allow_implicit=True)
    def _run_amd(x:Tensor, slot_ids:Tensor, positions:Tensor, kv_lens:Tensor|None,
                 start_pos:int|UOp, T_valid:int|UOp, max_kv_len:UOp|None, slot_id_uop:UOp|None,
                 t_valid_t:Tensor|None) -> Tensor:
      x = x + self._attention_amd_slots(self.attn_norm(x), slot_ids, positions, kv_lens,
                                        start_pos, T_valid, max_kv_len, slot_id_uop, t_valid_t)
      return (x + self._feed_forward_amd(self.ffn_norm(x))).contiguous()
    return _run_amd(x, slot_ids, positions, kv_lens, start_pos, T_valid, max_kv_len, slot_id_uop, t_valid_t)

class TransformerBlock(FFNBlock):
  def __init__(self, config:TransformerConfig):
    super().__init__(config)
    assert config.v_head_dim == config.head_dim, "TransformerBlock requires v_head_dim == head_dim"

    # --- attention projections (all linear, bias-free) ------------------
    q_proj_out       = config.head_dim * config.n_heads * (2 if config.attn_output_gate else 1)
    kv_proj_out      = config.head_dim * config.n_kv_heads
    self.attn_q      = Linear(config.dim, q_proj_out,  bias=config.qkv_bias)
    self.attn_k      = Linear(config.dim, kv_proj_out, bias=config.qkv_bias)
    self.attn_v      = Linear(config.dim, kv_proj_out, bias=config.qkv_bias)
    self.attn_output = Linear(config.head_dim * config.n_heads, config.dim, bias=config.attn_output_bias)
    if config.qk_norm: self.attn_q_norm, self.attn_k_norm = nn.RMSNorm(config.qk_norm, config.norm_eps), nn.RMSNorm(config.qk_norm, config.norm_eps)
    if config.attn_sinks: self.attn_sinks = {"weight": Tensor.zeros(config.n_heads)}
    self.indexer = Indexer(config) if config.indexer else None

  def _attention(self, x:Tensor, start_pos:StartPos, idx_mask:Tensor|None=None) -> Tensor:
    q, k, v = self.attn_q(x), self.attn_k(x), self.attn_v(x)
    if self.config.qk_norm and self.config.qk_norm != self.config.head_dim: q, k = self.attn_q_norm(q), self.attn_k_norm(k)

    B, T, _ = x.shape
    if self.config.attn_output_gate:
      qg = q.reshape(B, T, self.config.n_heads, 2, self.config.head_dim)
      q, gate = qg[:, :, :, 0, :], qg[:, :, :, 1, :].reshape(B, T, self.config.n_heads * self.config.head_dim)
    q = q.reshape(B, T, self.config.n_heads,    self.config.head_dim).transpose(1, 2)  # (B,H,T,Hd)
    k = k.reshape(B, T, self.config.n_kv_heads, self.config.head_dim).transpose(1, 2)  # (B,KvH,T,Hd)
    v = v.reshape(B, T, self.config.n_kv_heads, self.config.head_dim).transpose(1, 2)  # (B,KvH,T,Hd)
    if self.config.qk_norm == self.config.head_dim: q, k = self.attn_q_norm(q), self.attn_k_norm(k)

    freqs = Tensor.stack(*(self.freqs_cis[p:p+T] for p in start_pos))
    q = apply_rope(q[..., :self.config.rope_dim], freqs, self.config.rope_interleave).cat(q[..., self.config.rope_dim:], dim=-1)
    k = apply_rope(k[..., :self.config.rope_dim], freqs, self.config.rope_interleave).cat(k[..., self.config.rope_dim:], dim=-1)

    # NOTE: we don't want to change self.cache_kv, the function API doesn't support this well
    assigned_kv = _update_cache(self.cache_kv.transpose(0, 1), Tensor.stack(k, v).transpose(0, 1), start_pos, 3)
    # optional custom flash attention speedup on the KV cache
    if idx_mask is None and not self.config.sliding_window and not hasattr(self, 'attn_sinks') and len(start_pos) == 1 \
        and (target := _amd_target(x.device)) is not None:
      kv, T_real, sp = assigned_kv.transpose(0, 1), q.shape[2], start_pos[0]
      q_in = (q if not isinstance(T_real, UOp) else q.pad_to((*q.shape[:2], q.max_shape[2], q.shape[3]))).half()
      q_shard = tuple(int(d) for d in q_in.uop.max_shard_shape)
      sh_b, sh_h, sh_m, D = q_shard
      _, _, sh_hkv, N_phys, _ = (int(d) for d in kv.uop.max_shard_shape)
      q_axis, valid_kv = q_in.uop.axis, sp if isinstance(sp, UOp) else UOp.const(int(sp))
      valid_kv_offset, attn = T_real if isinstance(T_real, int) else 0, None
      if resolve(T_real == 1, False) and sh_m == 1 and D % 64 == 0 and 1 <= D <= 512 \
          and 1 <= (group := sh_h // sh_hkv) <= 8 and N_phys % 64 == 0:
        attn = _run_kernel("amd_flash_decode", q_shard, q_in.device, q_in, kv, valid_kv, axis=q_axis, B=sh_b, H_KV=sh_hkv, G=group,
                           d_blks=D // 64, n_blks=N_phys // 64, C=min(max(8, 64 // (sh_b * sh_hkv)), 64, ceildiv(N_phys, 64)),
                           valid_kv_offset=valid_kv_offset)
      elif target[0] != 9 and D % 64 == 0 and 1 <= D <= 512 and N_phys % 32 == 0 and (q_t := int(q_in.shape[2])) % 32 == 0:
        attn = _run_kernel(f"{'rdna4' if target[0] == 12 else 'rdna3'}_flash_attn", q_shard, q_in.device, q_in, kv, valid_kv,
                           T_real if isinstance(T_real, UOp) else UOp.const(q_t), axis=q_axis, B=sh_b, H=sh_h, H_KV=sh_hkv, m_blks=q_t // 32,
                           d_blks=D // 64, n_blks=N_phys // 32, valid_kv_offset=valid_kv_offset, q_start_from_end=0 if isinstance(T_real, UOp) else 1)
      if attn is not None:
        attn = (attn if not isinstance(T_real, UOp) else attn[:, :, :T_real]).transpose(1, 2).reshape(B, T, -1)
        return self.attn_output(attn if not self.config.attn_output_gate else (attn * gate.sigmoid()))
    assigned_kv = _cache_prefix(assigned_kv, start_pos, T, 3).transpose(0, 1)
    k, v = assigned_kv[0], assigned_kv[1]
    mask = (idx_mask.repeat_interleave(self.config.n_heads // int(idx_mask.shape[1]), dim=1) if idx_mask is not None else
            _causal_mask(x, start_pos, self.config.sliding_window))
    attn = sink_attention(q, k, v, mask, self.attn_sinks["weight"].reshape(1, -1, 1, 1) if hasattr(self, 'attn_sinks') else None)  # (B,H,T,Hd)
    attn = attn.transpose(1, 2).reshape(B, T, -1)                                    # back to (B,T,D)
    return self.attn_output(attn if not self.config.attn_output_gate else (attn * gate.sigmoid()))

  def _indexer_mask(self, x:Tensor, start_pos:StartPos, idx_mask:Tensor|None) -> Tensor|None:
    if self.indexer is None or self.config.max_context <= self.indexer.idx.top_k: return idx_mask
    return self.indexer(x, x, start_pos, self.freqs_cis)

  def _attention_amd_slots(self, x:Tensor, slot_ids:Tensor, positions:Tensor, kv_lens:Tensor|None,
                           start_pos:int|UOp, T_valid:int|UOp, max_kv_len:UOp|None, slot_id_uop:UOp|None,
                           t_valid_t:Tensor|None) -> Tensor:
    if (qkv_lin := getattr(self, "_amd_attn_qkv", None)) is not None:
      q, k, v = qkv_lin(x).split(list(self._amd_attn_qkv_dims), dim=-1)
    else:
      q, k, v = self.attn_q(x), self.attn_k(x), self.attn_v(x)
    if self.config.qk_norm and self.config.qk_norm != self.config.head_dim: q, k = self.attn_q_norm(q), self.attn_k_norm(k)
    B, T, _ = (int(x.shape[0]), int(x.shape[1]), int(x.shape[2]))
    if self.config.attn_output_gate:
      qg = q.reshape(B, T, self.config.n_heads, 2, self.config.head_dim)
      q, gate = qg[:, :, :, 0, :], qg[:, :, :, 1, :].reshape(B, T, self.config.n_heads * self.config.head_dim)
    q = q.reshape(B, T, self.config.n_heads,    self.config.head_dim).transpose(1, 2)
    k = k.reshape(B, T, self.config.n_kv_heads, self.config.head_dim).transpose(1, 2)
    v = v.reshape(B, T, self.config.n_kv_heads, self.config.head_dim).transpose(1, 2)
    if self.config.qk_norm == self.config.head_dim: q, k = self.attn_q_norm(q), self.attn_k_norm(k)

    if T == 1:
      freqs = self.freqs_cis[positions].unsqueeze(1)
    else:
      freqs = self.freqs_cis[start_pos : start_pos + T].unsqueeze(0)
    q = apply_rope(q[..., :self.config.rope_dim], freqs, self.config.rope_interleave).cat(q[..., self.config.rope_dim:], dim=-1)
    k = apply_rope(k[..., :self.config.rope_dim], freqs, self.config.rope_interleave).cat(k[..., self.config.rope_dim:], dim=-1)

    _, max_b, sh_hkv, N_phys, D = (int(d) for d in self.cache_kv.shape)
    tv_uop = T_valid if isinstance(T_valid, UOp) else UOp.const(int(T_valid))
    assert getattr(self, "_kv_cache", "fp16") == "fp8", "AMD multi-slot attention currently requires --kv_cache fp8"
    w_dummy = _run_kernel("amd_kv_write_fp8_slots", (1,), x.device,
                          self.cache_kv, k.float().contiguous(), v.float().contiguous(), slot_ids, positions, tv_uop,
                          B=B, max_b=max_b, H_KV=sh_hkv, n_blks=N_phys // 32, d_blks=D // 64, T=T)
    assert w_dummy is not None
    kv_dep = Tensor(self.cache_kv.uop.after(w_dummy.uop))
    if T == 1:
      assert kv_lens is not None and max_kv_len is not None
      C = min(max(32, 128 // (B * sh_hkv)), 64, ceildiv(N_phys, 64))
      attn = _run_kernel("amd_flash_decode_fp8_slots", (B, self.config.n_heads, 1, D), x.device,
                         q.half().contiguous(), kv_dep, slot_ids, kv_lens, max_kv_len,
                         B=B, max_b=max_b, H_KV=sh_hkv, G=self.config.n_heads // sh_hkv, d_blks=D // 64, C=C, n_blks=N_phys // 64)
    else:
      assert B == 1 and T % 32 == 0 and slot_id_uop is not None
      sp_uop = start_pos if isinstance(start_pos, UOp) else UOp.const(int(start_pos))
      attn = _run_kernel("rdna4_flash_attn_fp8_slot", (1, self.config.n_heads, T, D), x.device,
                         q.half().contiguous(), kv_dep, sp_uop, tv_uop, slot_id_uop,
                         max_b=max_b, H=self.config.n_heads, H_KV=sh_hkv, d_blks=D // 64, n_blks=N_phys // 32, m_blks=T // 32)
    assert attn is not None
    attn = attn.transpose(1, 2).reshape(B, T, -1)
    return self.attn_output(attn if not self.config.attn_output_gate else (attn * gate.sigmoid()))

  def _init_state(self, x:Tensor):
    if not hasattr(self, "cache_kv"):
      b_alloc = int(getattr(self, "_max_batch", x.shape[0]))
      kv_dt = dtypes.uint8 if getattr(self, "_kv_cache", "fp16") == "fp8" else dtypes.half
      # zeroed so the flash kernels can safely read whole tiles past the valid region (masked lanes multiply by 0)
      self.cache_kv = Tensor.zeros(2, b_alloc, self.config.n_kv_heads, self.config.max_context, self.config.head_dim,
                                   dtype=kv_dt, device=x.device if isinstance(x.device, str) else None)
      if isinstance(x.device, tuple): self.cache_kv = self.cache_kv.shard(x.device, 2).realize()
      # start_pos and T have independent symbolic bounds, the slice can overrun the context by all but one of T
      extra_t = max(int(x.max_shape[1]), 1024)
      self.freqs_cis = precompute_freqs_cis(self.config.rope_dim, self.config.max_context + extra_t, self.config.rope_theta,
                                            device=x.device, yarn=self.config.yarn)
    if self.indexer: self.indexer._init_state(x)

class RelAttentionBlock(TransformerBlock):
  def __init__(self, config:TransformerConfig):
    super().__init__(config)
    ra, H, Hkv, hd, D = unwrap(config.rel_attn), config.n_heads, config.n_kv_heads, config.head_dim, config.dim
    self.attn_gate, self.attn_rel, self.attn_sink_proj = (Linear(D, n, bias=False) for n in (H*hd, H*ra.length, H))
    self.attn_q_clip, self.attn_rel_clip = {"weight": Tensor.zeros(H, hd)}, {"weight": Tensor.zeros(H, ra.length)}
    self.attn_rel_bias = {"weight": Tensor.zeros(config.sliding_window or ra.extent, ra.length)}
    self.attn_k_conv, self.attn_v_conv = ({"weight": Tensor.zeros(Hkv*hd, ra.conv_kernel)} for _ in range(2))
    self.attn_post_conv, self.ffn_post_conv = ({"weight": Tensor.zeros(D, ra.conv_kernel)} for _ in range(2))
    if not config.sliding_window:
      self.attn_q_inp_norm, self.attn_k_inp_norm, self.attn_v_inp_norm, self.attn_norm = *(nn.RMSNorm(D, config.norm_eps) for _ in "qkv"), lambda x: x
      self.attn_k_conv_proj, self.attn_v_conv_proj = (Linear(D, Hkv*ra.conv_kernel, bias=False) for _ in range(2))
      if config.attn_res_block_size: self.attn_res_score = AttentionResidual(config, config.attn_res_new_block, 3)

  def _reusable_prefix_len(self, prefix_len:int, cached_len:int) -> int: return prefix_len if prefix_len == cached_len else 0

  def _conv(self, conv:dict[str, Tensor], x:Tensor, taps:Tensor|None=None) -> Tensor:
    (B, T, C), T_pad, H, w = x.shape, x.max_shape[1], self.config.n_kv_heads, conv["weight"]
    if taps is not None: w = w + taps.pad_to((B, T_pad, taps.shape[-1])).reshape(B, T_pad, H, -1).flip(-1).repeat_interleave(int(C)//H, dim=2)
    out, store = short_conv(self.conv_states[conv["weight"]], x, w, self.initial, silu=False)
    return Tensor(((x + out[:, :T]) / math.sqrt((1 if taps is None else 2) * w.shape[-1] + 1)).contiguous().uop.after(store))

  def _attention(self, x:Tensor, start_pos:StartPos, idx_mask:Tensor|None=None,
                 pre_normed:bool=False, res_xs:Tensor|None=None, res_new_block:bool=False,
                 res_blocks:tuple[Tensor, ...]|None=None) -> Tensor|tuple[Tensor, ...]:
    assert len(start_pos) == 1, "independent positions are not supported for relative attention"
    (B, T), cfg, ra, H, window = x.shape[:2], self.config, unwrap(self.config.rel_attn), self.config.n_heads, self.config.sliding_window
    if (pos_buf := getattr(self, '_pos_buf', None)) is not None and cuda_custom_kernels_supported(x.device) and cfg.head_dim == 128 and ra.length == 16:
      T_pad, D, Hkv = int(x.max_shape[1]), cfg.dim, cfg.n_kv_heads
      kv_len = int(self.cache_kv.shape[3])
      xq, xk, xv = (x, x, x) if x.ndim == 3 else (x[:, :, 0], x[:, :, 1], x[:, :, 2])
      if not window and not pre_normed: xq, xk, xv = self.attn_q_inp_norm(xq), self.attn_k_inp_norm(xk), self.attn_v_inp_norm(xv)
      if not isinstance(T, int):
        xq_p, xk_p, xv_p = xq.pad_to((B, T_pad, D)), xk.pad_to((B, T_pad, D)), xv.pad_to((B, T_pad, D))
      else:
        xq_p, xk_p, xv_p = xq, xk, xv
      BT = int(B) * T_pad
      sink_folded = getattr(self, '_sink_folded', False)
      use_pb = pos_buf if (int(B) == 1 and T_pad > 1) else None
      fuse_sink_merge = (not sink_folded and T_pad <= 16 and self.attn_sink_proj.in_features % 8 == 0
                         and (sink_raw_w := raw_native_weight(self.attn_sink_proj.weight)) is not None)
      sink_w = sink_dt = sink_x = None
      sink_x_stride = 1
      if (qkvgr_x := getattr(self, '_qkvgr_bf16x', None)) is not None:
        sm_b, exp_b, hdr_b, raw_b, qkvgr_n, qkvgr_i = qkvgr_x
        qkvgr_out_dt = dtypes.bfloat16 if (int(B) == 1 and T_pad >= 512 and not sink_folded) else dtypes.float32
        if x.ndim == 4:
          x4_p = x if isinstance(T, int) else x.pad_to((int(B), T_pad, 3, D))
          x4_dt = x4_p.dtype if x4_p.dtype in (dtypes.float32, dtypes.half, dtypes.bfloat16) else dtypes.float32
          x4_flat = _as_contig(x4_p, x4_dt).reshape(BT, 3, D)
          qkvgr = cuda_dense_bf16x_gemm(sm_b, exp_b, hdr_b, raw_b, x4_flat, BT, qkvgr_n, qkvgr_i,
                                        pos_buf=use_pb, qkv_mode=True, out_dtype=qkvgr_out_dt).reshape(B, T_pad, qkvgr_n)
          if fuse_sink_merge:
            sink_raw, s_s, s_o = None, H, 0
            sink_w, sink_dt, sink_x, sink_x_stride = sink_raw_w[0], sink_raw_w[1], _as_contig(x4_p, dtypes.float32).reshape(BT, 3, D), 3
          else:
            sink_raw, s_s, s_o = self.attn_sink_proj(x4_p, x_stride_mul=3, x_slot=0), H, 0
          k_taps, v_taps = (None, None) if window > 0 else (self.attn_k_conv_proj(x4_p, x_stride_mul=3, x_slot=1),
                                                            self.attn_v_conv_proj(x4_p, x_stride_mul=3, x_slot=2))
        else:
          xq_dt = xq_p.dtype if xq_p.dtype in (dtypes.float32, dtypes.half, dtypes.bfloat16) else dtypes.float32
          xq_flat = _as_contig(xq_p, xq_dt).reshape(BT, D)
          qkvgr = cuda_dense_bf16x_gemm(sm_b, exp_b, hdr_b, raw_b, xq_flat, BT, qkvgr_n, qkvgr_i,
                                        pos_buf=use_pb, qkv_mode=False, out_dtype=qkvgr_out_dt).reshape(B, T_pad, qkvgr_n)
          if fuse_sink_merge:
            sink_raw, s_s, s_o = None, H, 0
            sink_w, sink_dt, sink_x, sink_x_stride = sink_raw_w[0], sink_raw_w[1], _as_contig(xq_p, dtypes.float32).reshape(BT, D), 1
          else:
            sink_raw, s_s, s_o = self.attn_sink_proj(xq_p), H, 0
          k_taps, v_taps = (None, None) if window > 0 else (self.attn_k_conv_proj(xk_p), self.attn_v_conv_proj(xv_p))
        q_in, k_in, v_in, g_in, r_in = qkvgr, qkvgr, qkvgr, qkvgr, qkvgr
        q_s, q_o, k_s, k_o, v_s, v_o, g_s, g_o, r_s, r_o = qkvgr_n, 0, qkvgr_n, 3072, qkvgr_n, 4096, qkvgr_n, 5120, qkvgr_n, 8192
      elif (qkvgr_w := getattr(self, '_qkvgr_fp8', None)) is not None:
        qkvgr_n = int(qkvgr_w.shape[0])
        qkvgr_out_dt = dtypes.bfloat16 if (int(B) == 1 and T_pad >= 512 and not sink_folded) else dtypes.float32
        if x.ndim == 4:
          x4_p = x if isinstance(T, int) else x.pad_to((int(B), T_pad, 3, D))
          x4_dt = dtypes.half if (BT >= 64 and x4_p.dtype == dtypes.half) else dtypes.float32
          x4_flat = _as_contig(x4_p, x4_dt).reshape(BT, 3, D)
          if 1 <= BT <= 4:
            qkvgr = cuda_dense_fp8_qkvgr_gemv(qkvgr_w, self._qkvgr_scale, x4_flat, BT, qkvgr_n, D).reshape(B, T_pad, qkvgr_n)
          else:
            qkvgr = cuda_dense_fp8_gemm_tc(qkvgr_w, self._qkvgr_scale, x4_flat, BT, qkvgr_n, D,
                                           pos_buf=use_pb, qkv_mode=True, out_dtype=qkvgr_out_dt).reshape(B, T_pad, qkvgr_n)
          if fuse_sink_merge:
            sink_raw, s_s, s_o = None, H, 0
            sink_w, sink_dt, sink_x, sink_x_stride = sink_raw_w[0], sink_raw_w[1], x4_flat, 3
          elif sink_folded:
            sink_raw, s_s, s_o = qkvgr, qkvgr_n, 8576
          else:
            sink_raw, s_s, s_o = self.attn_sink_proj(x4_p, x_stride_mul=3, x_slot=0), H, 0
          k_taps, v_taps = (None, None) if window > 0 else (self.attn_k_conv_proj(x4_p, x_stride_mul=3, x_slot=1),
                                                            self.attn_v_conv_proj(x4_p, x_stride_mul=3, x_slot=2))
        else:
          xq_dt = dtypes.half if (BT >= 64 and xq_p.dtype == dtypes.half) else dtypes.float32
          xq_flat = _as_contig(xq_p, xq_dt).reshape(BT, D)
          if 1 <= BT <= 4:
            qkvgr = cuda_dense_fp8_gemv(qkvgr_w, self._qkvgr_scale, xq_flat, BT, qkvgr_n, D).reshape(B, T_pad, qkvgr_n)
          else:
            qkvgr = cuda_dense_fp8_gemm_tc(qkvgr_w, self._qkvgr_scale, xq_flat, BT, qkvgr_n, D,
                                           pos_buf=use_pb, qkv_mode=False, out_dtype=qkvgr_out_dt).reshape(B, T_pad, qkvgr_n)
          if fuse_sink_merge:
            sink_raw, s_s, s_o = None, H, 0
            sink_w, sink_dt, sink_x, sink_x_stride = sink_raw_w[0], sink_raw_w[1], xq_flat, 1
          else:
            sink_raw, s_s, s_o = (qkvgr, qkvgr_n, 8576) if sink_folded else (self.attn_sink_proj(xq_p), H, 0)
          k_taps, v_taps = (None, None) if window > 0 else (self.attn_k_conv_proj(xk_p), self.attn_v_conv_proj(xv_p))
        q_in, k_in, v_in, g_in, r_in = qkvgr, qkvgr, qkvgr, qkvgr, qkvgr
        q_s, q_o, k_s, k_o, v_s, v_o, g_s, g_o, r_s, r_o = qkvgr_n, 0, qkvgr_n, 3072, qkvgr_n, 4096, qkvgr_n, 5120, qkvgr_n, 8192
      elif window == 0 and (qgr_w := getattr(self, '_qgr_fp8', None)) is not None:
        qgr_n = int(qgr_w.shape[0])
        xq_flat = _as_contig(xq_p, dtypes.float32).reshape(BT, D)
        if 1 <= BT <= 4:
          qgr = cuda_dense_fp8_gemv(qgr_w, self._qgr_scale, xq_flat, BT, qgr_n, D).reshape(B, T_pad, qgr_n)
        else:
          qgr = cuda_dense_fp8_gemm_tc(qgr_w, self._qgr_scale, xq_flat, BT, qgr_n, D, pos_buf=use_pb, qkv_mode=False).reshape(B, T_pad, qgr_n)
        q_in, g_in, r_in = qgr, qgr, qgr
        q_s, q_o, g_s, g_o, r_s, r_o = qgr_n, 0, qgr_n, 3072, qgr_n, 6144
        if fuse_sink_merge:
          sink_raw, s_s, s_o = None, H, 0
          sink_w, sink_dt, sink_x, sink_x_stride = sink_raw_w[0], sink_raw_w[1], xq_flat, 1
        else:
          sink_raw, s_s, s_o = (qgr, qgr_n, 6528) if sink_folded else (self.attn_sink_proj(xq_p), H, 0)
        k_in, v_in = self.attn_k(xk_p), self.attn_v(xv_p)
        k_s, k_o, v_s, v_o = Hkv * 128, 0, Hkv * 128, 0
        k_taps, v_taps = self.attn_k_conv_proj(xk_p), self.attn_v_conv_proj(xv_p)
      else:
        if fuse_sink_merge:
          sink_raw, s_s, s_o = None, H, 0
          sink_w, sink_dt, sink_x, sink_x_stride = sink_raw_w[0], sink_raw_w[1], _as_contig(xq_p, dtypes.float32).reshape(BT, D), 1
        else:
          sink_raw, s_s, s_o = self.attn_sink_proj(xq_p), H, 0
        q_in, k_in, v_in = self.attn_q(xq_p), self.attn_k(xk_p), self.attn_v(xv_p)
        g_in, r_in = self.attn_gate(xq_p), self.attn_rel(xq_p)
        q_s, q_o, k_s, k_o, v_s, v_o = H * 128, 0, Hkv * 128, 0, Hkv * 128, 0
        g_s, g_o, r_s, r_o = H * 128, 0, H * 16, 0
        k_taps, v_taps = (None, None) if window else (self.attn_k_conv_proj(xk_p), self.attn_v_conv_proj(xv_p))
      q_clip = getattr(self, '_q_clip_f32', None)
      if q_clip is None: q_clip = self.attn_q_clip["weight"].float().contiguous()
      k_cw = getattr(self, '_k_conv_w_f32', None)
      if k_cw is None: k_cw = self.attn_k_conv["weight"].float().contiguous()
      v_cw = getattr(self, '_v_conv_w_f32', None)
      if v_cw is None: v_cw = self.attn_v_conv["weight"].float().contiguous()
      rel_clip = getattr(self, '_rel_clip_f32', None)
      if rel_clip is None: rel_clip = self.attn_rel_clip["weight"].float().contiguous()
      rel_bias = getattr(self, '_rel_bias_f32', None)
      if rel_bias is None: rel_bias = self.attn_rel_bias["weight"].float().contiguous()
      ap_cw = getattr(self, '_attn_post_conv_w_f32', None)
      if ap_cw is None: ap_cw = self.attn_post_conv["weight"].float().contiguous()
      hists = getattr(self, '_conv_hists', None)
      kh = hists[self.attn_k_conv["weight"]] if hists is not None else None
      vh = hists[self.attn_v_conv["weight"]] if hists is not None else None
      aph = hists[self.attn_post_conv["weight"]] if hists is not None else None
      kv_sc = getattr(self, 'cache_kv_scale', None)
      q_prep_out_dt = dtypes.half if (int(B) == 1 and T_pad >= 128) else dtypes.float32
      q_prepped, kv_after = cuda_rel_kv_prep(
        q_in, k_in, v_in, q_clip, k_cw, v_cw,
        self.conv_states[self.attn_k_conv["weight"]], self.conv_states[self.attn_v_conv["weight"]],
        self.cache_kv, pos_buf, int(B), T_pad, H, Hkv, kv_len, window,
        ra.qk_clip, cfg.norm_eps, ra.log_scale_alpha, float(ra.log_scale_floor),
        q_s, q_o, k_s, k_o, v_s, v_o, k_taps, v_taps, k_hist=kh, v_hist=vh, kv_scale=kv_sc,
        q_out_dtype=q_prep_out_dt)
      _has_fast_oproj = (self.attn_output.fp8_weight is not None or self.attn_output.bf16x is not None)
      flash_out_dt = dtypes.half if (int(B) == 1 and T_pad > 16 and _has_fast_oproj) else dtypes.float32
      attn_gated = cuda_rel_flash_attn(
        q_prepped, kv_after, r_in, rel_clip, rel_bias, sink_raw, g_in, pos_buf,
        int(B), T_pad, H, Hkv, kv_len, window, int(rel_bias.shape[0]),
        ra.rel_clip, ra.log_scale_alpha, float(ra.log_scale_floor),
        r_s, r_o, g_s, g_o, s_stride=s_s, s_off=s_o,
        sink_w=sink_w, sink_dt=sink_dt, sink_x=sink_x, sink_x_stride=sink_x_stride, sink_I=D,
        out_dtype=flash_out_dt, kv_scale=kv_sc)
      o_proj_out_dt = dtypes.bfloat16 if (int(B) == 1 and T_pad >= 512 and res_blocks is not None
                                          and _has_fast_oproj
                                          and self.attn_output.bias is None and self.attn_output.scale is None) else None
      o_proj = self.attn_output(attn_gated, out_dtype=o_proj_out_dt)
      if res_blocks is not None:
        res_out_dt = dtypes.bfloat16 if res_blocks[0].dtype == dtypes.bfloat16 else dtypes.float32
        if res_new_block:
          out_p = cuda_short_conv_step(self.conv_states[self.attn_post_conv["weight"]], o_proj, ap_cw, pos_buf,
                                       conv_hist=aph, out_dtype=res_out_dt)
          return (*res_blocks, out_p if isinstance(T, int) else out_p[:, :T])
        rl_p = res_blocks[-1] if isinstance(T, int) else res_blocks[-1].pad_to((int(B), T_pad, D))
        out_p = cuda_short_conv_step(self.conv_states[self.attn_post_conv["weight"]], o_proj, ap_cw, pos_buf,
                                     res_last=rl_p, conv_hist=aph, out_dtype=res_out_dt)
        return (*res_blocks[:-1], out_p if isinstance(T, int) else out_p[:, :T])
      if res_xs is not None:
        rxs_p = res_xs if isinstance(T, int) else res_xs.pad_to((int(res_xs.shape[0]), T_pad, int(res_xs.shape[2]), D))
        out_p = cuda_short_conv_step(self.conv_states[self.attn_post_conv["weight"]], o_proj, ap_cw, pos_buf,
                                     res_xs=rxs_p, new_block=res_new_block, conv_hist=aph)
      else:
        out_p = cuda_short_conv_step(self.conv_states[self.attn_post_conv["weight"]], o_proj, ap_cw, pos_buf, conv_hist=aph)
      return out_p if isinstance(T, int) else out_p[:, :T]

    self.initial, pos = Tensor(start_pos[0]).eq(0), Tensor(start_pos[0]) + Tensor.arange(T)
    log_scale = 1 if window else (1 + ra.log_scale_alpha * ((pos + 1).float() / ra.log_scale_floor).maximum(1).log()).reshape(1, T, 1, 1)
    xq, xk, xv = (x, x, x) if x.ndim == 3 else (x[:, :, 0], x[:, :, 1], x[:, :, 2])
    if not window: xq, xk, xv = self.attn_q_inp_norm(xq), self.attn_k_inp_norm(xk), self.attn_v_inp_norm(xv)
    q = self.attn_q(xq).reshape(B, T, H, -1).float() * self.attn_q_clip["weight"]
    k = self._conv(self.attn_k_conv, self.attn_k(xk), None if window else self.attn_k_conv_proj(xk)).reshape(B, T, cfg.n_kv_heads, -1)
    v = self._conv(self.attn_v_conv, self.attn_v(xv), None if window else self.attn_v_conv_proj(xv)).reshape(B, T, cfg.n_kv_heads, -1)
    q, k, v = clip_norm(q, ra.qk_clip) * log_scale, clip_norm(k, ra.qk_clip), v.rmsnorm(eps=cfg.norm_eps)
    kv = _cache_prefix(_update_cache(self.cache_kv.transpose(0, 1), Tensor.stack(k, v, dim=1).transpose(2, 3), start_pos, 3), start_pos, T, 3)
    rel_q = clip_norm(self.attn_rel(xq).reshape(B, T, H, -1).float() * self.attn_rel_clip["weight"], ra.rel_clip) * log_scale
    rel = (rel_q @ self.attn_rel_bias["weight"].T).transpose(1, 2)  # (B, H, T, E)
    dist = (pos.reshape(T, 1) - Tensor.arange(kv.shape[3])).clamp(0, rel.shape[-1])
    bias = rel.pad((0, 1)).contiguous().gather(-1, dist.expand(B, H, T, -1).cast(dtypes.int32))
    if (mask:=_causal_mask(x, start_pos, window)) is not None: bias = bias + mask
    sink = self.attn_sink_proj(xq).transpose(1, 2).unsqueeze(-1).float().contiguous()
    attn = sink_attention(q.transpose(1, 2), kv[:, 0], kv[:, 1], bias, sink).transpose(1, 2).reshape(B, T, -1)
    return self._conv(self.attn_post_conv, self.attn_output(attn * self.attn_gate(xq).sigmoid()))

  def _feed_forward(self, x:Tensor, tokens:Tensor|None=None, res_xs:Tensor|None=None,
                    res_blocks:tuple[Tensor, ...]|None=None) -> Tensor|tuple[Tensor, ...]:
    if (pos_buf := getattr(self, '_pos_buf', None)) is not None and cuda_custom_kernels_supported(x.device) \
        and hasattr(self, 'ffn_down_exps') and not hasattr(self, 'ffn_gate_shexp') and not self.config.expert_latent_dim:
      T = x.shape[1]
      x_down, probs = self._moe_route_and_down(x, tokens, fuse_weighted_sum=True)
      xd_p = x_down if isinstance(T, int) else x_down.pad_to(x_down.max_shape)
      fp_cw = getattr(self, '_ffn_post_conv_w_f32', None)
      if fp_cw is None: fp_cw = self.ffn_post_conv["weight"].float().contiguous()
      hists = getattr(self, '_conv_hists', None)
      fph = hists[self.ffn_post_conv["weight"]] if hists is not None else None
      if res_blocks is not None:
        rl_p = res_blocks[-1] if isinstance(T, int) else res_blocks[-1].pad_to((int(x.shape[0]), int(x.max_shape[1]), int(res_blocks[-1].shape[-1])))
        res_out_dt = dtypes.bfloat16 if rl_p.dtype == dtypes.bfloat16 else dtypes.float32
        if xd_p.ndim == 3:
          out_p = cuda_short_conv_step(self.conv_states[self.ffn_post_conv["weight"]], xd_p, fp_cw, pos_buf,
                                       res_last=rl_p, conv_hist=fph, out_dtype=res_out_dt)
        else:
          pr_p = probs if isinstance(T, int) else probs.pad_to(probs.max_shape)
          out_p = cuda_moe_weighted_sum_conv(xd_p, pr_p, self.conv_states[self.ffn_post_conv["weight"]], fp_cw, pos_buf,
                                             res_last=rl_p, conv_hist=fph, out_dtype=res_out_dt)
        return (*res_blocks[:-1], out_p if isinstance(T, int) else out_p[:, :T])
      if xd_p.ndim == 3:
        if res_xs is not None:
          rxs_p = res_xs if isinstance(T, int) else res_xs.pad_to((int(res_xs.shape[0]), int(x.max_shape[1]), int(res_xs.shape[2]), int(res_xs.shape[3])))
          out_p = cuda_short_conv_step(self.conv_states[self.ffn_post_conv["weight"]], xd_p, fp_cw, pos_buf,
                                       res_xs=rxs_p, new_block=False, conv_hist=fph)
        else:
          out_p = cuda_short_conv_step(self.conv_states[self.ffn_post_conv["weight"]], xd_p, fp_cw, pos_buf, conv_hist=fph)
      else:
        pr_p = probs if isinstance(T, int) else probs.pad_to(probs.max_shape)
        if res_xs is not None:
          rxs_p = res_xs if isinstance(T, int) else res_xs.pad_to((int(res_xs.shape[0]), int(x.max_shape[1]), int(res_xs.shape[2]), int(res_xs.shape[3])))
          out_p = cuda_moe_weighted_sum_conv(xd_p, pr_p, self.conv_states[self.ffn_post_conv["weight"]], fp_cw, pos_buf,
                                             res_xs=rxs_p, new_block=False, conv_hist=fph)
        else:
          out_p = cuda_moe_weighted_sum_conv(xd_p, pr_p, self.conv_states[self.ffn_post_conv["weight"]], fp_cw, pos_buf, conv_hist=fph)
      return out_p if isinstance(T, int) else out_p[:, :T]
    return self._conv(self.ffn_post_conv, super()._feed_forward(x, tokens))

  def _init_state(self, x:Tensor):
    use_fused = getattr(self, '_pos_buf', None) is not None and cuda_custom_kernels_supported(x.device)
    b_alloc = max(int(x.shape[0]), getattr(self, '_max_batch', 1)) if use_fused else int(x.shape[0])
    if not hasattr(self, "conv_states"):
      self.conv_states = {w: (Tensor.zeros(b_alloc, w.shape[1]-1, w.shape[0], device=x.device).realize() if use_fused
                              else Tensor.zeros(b_alloc, w.shape[1]-1, w.shape[0], device=x.device).clone())
                          for w in (c["weight"] for c in (self.attn_k_conv, self.attn_v_conv, self.attn_post_conv, self.ffn_post_conv))}
    if use_fused and not hasattr(self, "cache_kv"):
      if self.config.sliding_window > 0:
        _min_kv = self.config.sliding_window + max(16, getenv("CUDA_PREFILL_CHUNK", 1024))
        kv_len = 1 << (_min_kv - 1).bit_length()
      else:
        kv_len = self.config.max_context
      if self.config.sliding_window == 0 and getattr(self, '_kv_cache', 'fp16') == 'fp8':
        self.cache_kv = Tensor.zeros(2, b_alloc, self.config.n_kv_heads, kv_len, self.config.head_dim,
                                     dtype=dtypes.uint8, device=x.device).realize()
        self.cache_kv_scale = Tensor.ones(2, b_alloc, self.config.n_kv_heads, kv_len,
                                          dtype=dtypes.float32, device=x.device).realize()
      else:
        self.cache_kv = Tensor.zeros(2, b_alloc, self.config.n_kv_heads, kv_len, self.config.head_dim,
                                     dtype=dtypes.half, device=x.device).realize()
      if self.indexer: self.indexer._init_state(x)
      return
    super()._init_state(x)

class PLELayer:
  def __init__(self, config:TransformerConfig):
    self.table: GGUFPackedTable
    self.ple, self.count, self.dim = unwrap(config.ple), unwrap(config.hc).count, config.dim
    self.max_context, self.hist, width = config.max_context, (self.ple.conv_kernel - 1) * len(self.ple.multipliers), self.count * config.dim
    rows = len(self.ple.vocab_sizes) * self.ple.head_dim
    if self.ple.conv_kernel:
      self.key, self.value = (Linear(rows, out, bias=False) for out in (width, config.dim))
      self.norm_key, self.norm_query, self.norm_conv = (GroupedRMSNorm(self.count, self.dim, config.norm_eps) for _ in range(3))
      self.conv1d = {"weight": Tensor.zeros(width, self.ple.conv_kernel)}
    else: self.kv, self.gate, self.eps = Linear(rows, width + config.dim, bias=False), {"weight": Tensor.zeros(self.count, self.dim)}, config.norm_eps

  def _init_state(self, x:Tensor):
    if self.ple.conv_kernel and not hasattr(self, "conv_state"):
      self.conv_state = Tensor.zeros(x.shape[0], self.hist, self.count*self.dim, device=x.device).clone()

  def write_rows(self, tokens:list[int], start_pos:int, n_toks:int, chunk_size:int):
    # hash the n-grams ending at each token (t0*m0 ^ t1*m1 ^ ..., pad before the start or a pad)
    ple, n, ids, offsets = self.ple, len(self.ple.multipliers), [], list(itertools.accumulate(self.ple.vocab_sizes, initial=self.ple.offset))
    for p in range(start_pos, start_pos+n_toks):
      ctx = [ple.pad if p < i or ple.cut_at_pad and ple.pad in tokens[p-i:p] else tokens[p-i] for i in range(n)]
      if ple.token_map: ctx = [ple.token_map[c] for c in ctx]
      hashes = list(itertools.accumulate((c*m for c,m in zip(ctx, ple.multipliers)), lambda a,b: a^b))[1:]
      ids.append([hashes[j*(n-1)//len(ple.vocab_sizes)] % v + o for j,(v,o) in enumerate(zip(ple.vocab_sizes, offsets))])
    self.table.write(start_pos, ids, self.max_context+chunk_size)

  def __call__(self, x:Tensor, start_pos:StartPos) -> Tensor:
    assert len(start_pos) == 1, "independent positions are not supported for per-layer embeddings"
    pos = start_pos[0]
    (B, T), T_pad, n = x.shape[:2], x.max_shape[1], len(self.ple.multipliers)
    emb = self.table.read(pos, T_pad, x.device).reshape(B, T_pad, -1)[:, :T].float()
    k, v = (self.key(emb), self.value(emb)) if self.ple.conv_kernel else self.kv(emb).split([self.count*self.dim, self.dim], dim=-1)
    k = k.reshape(x.shape)
    kq = self.norm_key(k) * self.norm_query(x) if self.ple.conv_kernel else k.rmsnorm(eps=self.eps) * self.gate["weight"] * x.rmsnorm(eps=self.eps)
    s = kq.sum(-1, keepdim=True) * self.dim**-0.5
    gated = v.unsqueeze(2) * (s.sign() * s.abs().clamp(min_=1e-6).sqrt()).sigmoid()
    if not self.ple.conv_kernel: return gated
    conv, store = short_conv(self.conv_state, self.norm_conv(gated).flatten(2), self.conv1d["weight"], Tensor(pos).eq(0), n)
    return Tensor((gated + conv[:, :T].reshape(gated.shape)).contiguous().uop.after(store))

class Indexer:
  def __init__(self, config:TransformerConfig, compressor:Compressor|None=None):
    self.idx, self.max_context = (idx:=unwrap(config.indexer)), config.max_context
    self.attn_q_b = Linear(config.q_lora_rank or config.dim, idx.n_heads * idx.head_dim, bias=False)
    if compressor is not None: self.compressor = compressor
    elif not config.compress_ratios:
      self.attn_k = Linear(config.dim, idx.head_dim, bias=False)
      self.k_norm = (nn.RMSNorm if idx.msa or idx.qsa else nn.LayerNorm)(idx.head_dim, eps=idx.norm_eps)
    if idx.msa or idx.qsa: self.q_norm = nn.RMSNorm(idx.head_dim, eps=idx.norm_eps)
    else: self.proj = Linear(config.dim, idx.n_heads, bias=False)
    if idx.kpool > 1 and not (idx.msa or idx.qsa or config.compress_ratios):
      self.compressor_gate, self.compressor_ape = Linear(config.dim, idx.head_dim, bias=False), {"weight": Tensor.zeros(idx.kpool, idx.head_dim)}

  def _init_state(self, x:Tensor):
    if hasattr(self, "compressor"): self.compressor._init_state(x)
    elif hasattr(self, "attn_k") and not hasattr(self, "cache_kg"):
      self.cache_kg = Tensor.zeros(x.shape[0], round_up(self.max_context, self.idx.kpool),
                                  *((2, self.idx.head_dim) if hasattr(self, "compressor_gate") else (self.idx.head_dim,)),
                                  dtype=dtypes.half, device=x.device)

  def __call__(self, x:Tensor, q:Tensor, start_pos:StartPos, freqs:Tensor|None=None, index_k:Tensor|None=None, idx_mask:Tensor|None=None) -> Tensor:
    (B, T, _), idx, S = x.shape, self.idx, ssimplify(smax(start_pos) + x.shape[1])
    if index_k is None and hasattr(self, "compressor"): index_k = self.compressor(x, start_pos, unwrap(freqs))  # pooled, roped and cached
    k = index_k.float() if index_k is not None else self.attn_k(x) if idx.qsa else self.k_norm(self.attn_k(x))
    iq = self.attn_q_b(q).reshape(B, T, idx.n_heads, idx.head_dim)
    if idx.msa or idx.qsa: iq = self.q_norm(iq)
    if idx.rope_dim:
      rot = Tensor.stack(*(unwrap(freqs)[p:p+T] for p in start_pos))
      if not (idx.qsa or index_k is not None):
        k = apply_rope(k[..., :idx.rope_dim].unsqueeze(1), rot, idx.rope_interleave).squeeze(1).cat(k[..., idx.rope_dim:], dim=-1)
      iq = apply_rope(iq.transpose(1, 2), rot, idx.rope_interleave, index_k is not None).transpose(1, 2)
    if hasattr(self, "compressor_gate"):
      # cache an indexer key and a pooling gate per token, a pool's key is the gate softmax weighted sum of its keys
      kg = k.stack(self.compressor_gate(x), dim=2)  # (B, T, kpool, 2, D)
      kg = _update_cache(self.cache_kg, kg, start_pos, 1).float().reshape(B, -1, idx.kpool, 2, idx.head_dim)
      k = ((kg[..., 1, :] + self.compressor_ape["weight"]).softmax(2) * kg[..., 0, :]).sum(2)  # (B, S, D)
    elif index_k is None:
      k = _update_cache(self.cache_kg, k, start_pos, 1).float()  # (B, S, D)
    if idx.qsa:
      k, rot = self.k_norm(k.reshape(B, -1, idx.kpool, idx.head_dim).mean(2)), unwrap(freqs)[:self.max_context:idx.kpool]
      k = apply_rope(k[..., :idx.rope_dim].unsqueeze(1), rot, idx.rope_interleave).squeeze(1).cat(k[..., idx.rope_dim:], dim=-1)
    scores = iq @ k.transpose(-1, -2).unsqueeze(1)
    if idx.msa:   scores = scores.reshape(B, T, idx.n_heads, scores.shape[-1] // idx.kpool, idx.kpool).max(-1).transpose(1, 2)
    elif idx.qsa: scores = (scores.relu() * idx.head_dim**-0.5).sum(2).unsqueeze(1)
    else:         scores = (scores.relu() * (self.proj(x) * (idx.n_heads * idx.head_dim)**-0.5).unsqueeze(-1)).sum(2).unsqueeze(1)
    # the query sees the top_k/kpool best complete pools and the tokens of its own pool while incomplete (the tail)
    q_pos = Tensor.stack(*(Tensor(p) for p in start_pos)).reshape(-1, 1, 1, 1) + Tensor.arange(T).reshape(1, 1, T, 1)
    k_pos = Tensor.arange(S)
    scores = ((Tensor.arange(scores.shape[-1]) + 1) * idx.kpool <= q_pos + 1).where(scores, -math.inf)
    if index_k is not None:
      cand = idx_mask[:, 1:] if idx_mask is not None and idx_mask.shape[1] == 2 else None
      if cand is not None: scores = cand.where(scores, -math.inf)
      picked = topk_mask(scores, idx.top_k // idx.kpool) & (scores > -math.inf)
      if cand is not None: return picked.cat(cand, dim=1)
      if idx.candidates is None: return picked
      top_k_blocks, block_size, n = idx.candidates.top_k_blocks, idx.candidates.block_size, scores.shape[-1]
      blocks = scores.pad((0, -n % block_size), value=-math.inf).reshape(*scores.shape[:-1], -1, block_size).max(-1)
      blocks = (Tensor.arange(blocks.shape[-1]) == ((q_pos + 1) // idx.kpool - 1) // block_size).where(math.inf, blocks)
      return picked.cat(topk_mask(blocks, min(top_k_blocks, int(blocks.shape[-1]))).repeat_interleave(block_size, dim=-1)[..., :n], dim=1)
    if idx.msa: scores = (Tensor.arange(scores.shape[-1]) == q_pos // idx.kpool).where(math.inf, scores)
    # selected incomplete pools add only tail/future tokens, handled by the final tail and causal mask
    picked = topk_mask(scores, idx.top_k // idx.kpool).repeat_interleave(idx.kpool, dim=-1)[..., :S]
    return ((picked | (k_pos >= (q_pos + 1) // idx.kpool * idx.kpool)) & (k_pos <= q_pos)).where(0.0, -math.inf).cast(x.dtype)

class Compressor:
  def __init__(self, config:TransformerConfig, ratio:int, dim:int, stride:int|None=None):
    self.ratio, self.span, self.dim, self.max_context, self.stride = ratio, 1 + (ratio == 4), dim, config.max_context, stride or ratio
    self.kv, self.norm = Linear(config.dim, dim * self.span, bias=False), nn.RMSNorm(dim, config.norm_eps)
    if ratio > 1: self.gate = Linear(config.dim, dim * self.span, bias=False)
    if not config.kv_source_layers: self.ape = {"weight": Tensor.zeros(ratio, dim * self.span)}

  def _init_state(self, x:Tensor):
    if not hasattr(self, "cache_pools"):
      self.cache_kg = Tensor.empty(x.shape[0], self.ratio * self.span, 2, self.dim * self.span, device=x.device)
      # zeroed: a NaN in the masked incomplete pools would still poison the attention
      self.cache_pools = Tensor.zeros(x.shape[0], ceildiv(self.max_context + x.max_shape[1], self.stride) + 2, self.dim,
                                      dtype=dtypes.half, device=x.device).clone()

  def pool(self, x:Tensor, start_pos:StartPos) -> Tensor:
    B, d, r, pos = x.shape[0], self.dim, self.ratio, start_pos[0]
    kv, n_pools = self.kv(x), ceildiv(x.max_shape[1] + r - 1, r)
    kg, store = rolling_window(self.cache_kg, kv.stack(self.gate(x) if r > 1 else kv.zeros_like(), dim=2), Tensor(pos).eq(0))
    kg = Tensor(kg.uop.after(store)).pad_to((B, self.cache_kg.shape[1] + n_pools*r, *kg.shape[2:])) # (B, r*span + n_pools*r, 2, d*span)
    groups = kg[:, r-pos%r:r-pos%r+(n_pools+self.span-1)*r].reshape(B, -1, r, 2, kg.shape[-1])
    ape = self.ape["weight"] if hasattr(self, "ape") else Tensor.zeros(1, dtype=kg.dtype, device=kg.device)
    if self.span > 1:
      empty = Tensor([0.0, -math.inf], device=kg.device).reshape(2, 1)
      prev = ((Tensor.arange(n_pools) == 0) & (Tensor(pos) < r)).reshape(1, n_pools, 1, 1, 1).where(empty, groups[:, :-1, ..., :d])
      groups, ape = prev.cat(groups[:, 1:, ..., d:], dim=2), ape[:, :d].cat(ape[:, d:])
    return self.norm(((groups[..., 1, :] + ape).softmax(2) * groups[..., 0, :]).sum(2))

  def __call__(self, x:Tensor, start_pos:StartPos, freqs:Tensor, pools:Tensor|None=None) -> Tensor:
    first_pool, pools = start_pos[0] // self.ratio, self.pool(x, start_pos) if pools is None else pools
    rot = freqs[::self.ratio][first_pool:first_pool+pools.shape[1]]
    return _update_cache(self.cache_pools, apply_rope(pools.unsqueeze(1), rot, True, True).squeeze(1), (first_pool,), 1)

class MLATransformerBlock(FFNBlock):
  kv_b_block_size:tuple[int, int] = (128, 128)
  def __init__(self, config:TransformerConfig):
    super().__init__(config)
    qk_nope_head_dim = config.head_dim - config.rope_dim
    if config.q_lora_rank > 0:
      self.attn_q_a = Linear(config.dim, config.q_lora_rank, bias=False)
      self.attn_q_a_norm = nn.RMSNorm(config.q_lora_rank, config.norm_eps)
      self.attn_q_b = Linear(config.q_lora_rank, config.n_heads * config.head_dim, bias=False)
    else:
      self.attn_q = Linear(config.dim, config.n_heads * config.head_dim, bias=False)
    self.attn_kv_a_mqa = Linear(config.dim, config.kv_lora_rank + config.rope_dim, bias=False)
    self.attn_kv_a_norm = nn.RMSNorm(config.kv_lora_rank, config.norm_eps)
    self.attn_k_b = {"weight": Tensor.zeros(config.n_heads, config.kv_lora_rank, qk_nope_head_dim)}
    self.attn_v_b = {"weight": Tensor.zeros(config.n_heads, config.v_head_dim, config.kv_lora_rank)}
    self.attn_output = Linear(config.n_heads * config.v_head_dim, config.dim, bias=False)
    self.indexer = Indexer(config) if config.indexer else None
    if config.attn_output_gate: self.attn_gate = Linear(config.dim, config.n_heads * config.v_head_dim, bias=False)
    if config.attn_head_gate: self.attn_gate = Linear(config.dim, config.n_heads, bias=False)

  def _attention(self, x:Tensor, start_pos:StartPos, idx_mask:Tensor|None=None) -> Tensor:
    B, T, _ = x.shape
    q_nope_head_dim = self.config.head_dim - self.config.rope_dim
    q_proj = self.attn_q_b(self.attn_q_a_norm(self.attn_q_a(x))) if self.config.q_lora_rank > 0 else self.attn_q(x)
    q = q_proj.reshape(B, T, self.config.n_heads, self.config.head_dim).transpose(1, 2)
    q_nope, q_rope = q[..., :q_nope_head_dim], q[..., q_nope_head_dim:]
    freqs = Tensor.stack(*(self.freqs_cis[p:p+T] for p in start_pos)) if not self.config.mla_nope else None
    if freqs is not None: q_rope = apply_rope(q_rope, freqs, self.config.rope_interleave)
    if 'weight_scale_inv' in self.attn_k_b:
      q_nope = fp8_matmul(q_nope, self.attn_k_b['weight'], self.attn_k_b['weight_scale_inv'], self.kv_b_block_size[::-1])
    else: q_nope = q_nope @ self.attn_k_b['weight'].transpose(-1, -2)
    q = q_nope.cat(q_rope, dim=-1)

    kv_a = self.attn_kv_a_mqa(x)
    c_kv = self.attn_kv_a_norm(kv_a[..., :self.config.kv_lora_rank])
    k_rope = kv_a[..., self.config.kv_lora_rank:].reshape(B, T, 1, self.config.rope_dim).transpose(1, 2)
    if freqs is not None: k_rope = apply_rope(k_rope, freqs, self.config.rope_interleave)

    k_store = c_kv.reshape(B, 1, T, self.config.kv_lora_rank).cat(k_rope.reshape(B, 1, T, self.config.rope_dim), dim=-1)
    k = _cache_prefix(_update_cache(self.cache_k, k_store, start_pos, 2), start_pos, T, 2)
    v = k[..., :self.config.kv_lora_rank]

    attn = q @ k.transpose(-1, -2) * ((self.config.yarn and self.config.yarn.mscale or 1.0) ** 2 / self.config.head_dim ** 0.5)
    mask = idx_mask if idx_mask is not None else _causal_mask(x, start_pos)
    if mask is not None: attn = attn + mask
    attn = attn.softmax(-1)
    attn = attn @ v
    if 'weight_scale_inv' in self.attn_v_b:
      attn = fp8_matmul(attn, self.attn_v_b['weight'], self.attn_v_b['weight_scale_inv'], self.kv_b_block_size)
    else: attn = attn @ self.attn_v_b['weight'].transpose(-1, -2)
    attn = attn.transpose(1, 2).reshape(B, T, -1)
    if self.config.attn_head_gate: return self.attn_output(attn * self.attn_gate(x).sigmoid().repeat_interleave(self.config.v_head_dim, -1))
    return self.attn_output(attn * self.attn_gate(x).sigmoid() if self.config.attn_output_gate else attn)

  def _indexer_mask(self, x:Tensor, start_pos:StartPos, idx_mask:Tensor|None) -> Tensor|None:
    # a full indexer layer selects the top-k tokens for itself and the shared layers after it
    if self.indexer is not None and self.config.max_context > self.indexer.idx.top_k:
      return self.indexer(x, self.attn_q_a_norm(self.attn_q_a(x)), start_pos, self.freqs_cis)
    return idx_mask

  def _init_state(self, x:Tensor):
    if not hasattr(self, "cache_k"):
      self.cache_k = Tensor.empty(x.shape[0], 1, self.config.max_context, self.config.kv_lora_rank + self.config.rope_dim, device=x.device)
      self.freqs_cis = precompute_freqs_cis(self.config.rope_dim, self.config.max_context, self.config.rope_theta,
                                            device=x.device, yarn=self.config.yarn)
    if self.indexer: self.indexer._init_state(x)

class CompressedAttentionBlock(FFNBlock):
  __slots__ = ("kv_source",)
  def __init__(self, config:TransformerConfig, ratio:int, kv_source:CompressedAttentionBlock|None=None):
    super().__init__(config)
    self.ratio, self.attn_sinks, self.kv_source = ratio, {"weight": Tensor.zeros(config.n_heads)}, kv_source
    self.attn_q_a, self.attn_q_a_norm = Linear(config.dim, config.q_lora_rank, bias=False), nn.RMSNorm(config.q_lora_rank, config.norm_eps)
    self.attn_q_b = Linear(config.q_lora_rank, config.n_heads * config.head_dim, bias=False)
    self.attn_kv, self.attn_kv_a_norm = Linear(config.dim, config.head_dim, bias=False), nn.RMSNorm(config.head_dim, config.norm_eps)
    self.attn_output_a = Linear(config.n_heads*config.head_dim//config.o_groups, config.o_groups*config.o_lora_rank, False, groups=config.o_groups)
    self.attn_output_b = Linear(config.o_groups * config.o_lora_rank, config.dim, bias=False)
    # v4.0: CSA (ratio 4) or HCA (ratio 128); v4.1: CSA (ratio 1 or 2), only kv sources own a compressor
    if ratio and kv_source is None: self.attn_compressor = Compressor(config, ratio, config.head_dim)
    self.indexer = None
    if (idx:=config.indexer) is not None:
      cfg, r = (replace(config, dim=config.head_dim), 1) if config.kv_source_layers else (config, ratio)
      compressor = Compressor(cfg, r, idx.head_dim, ratio) if kv_source is None else None
      self.indexer = Indexer(replace(config, indexer=replace(idx, kpool=ratio, top_k=idx.top_k * ratio)), compressor)

  def _reusable_prefix_len(self, prefix_len:int, cached_len:int) -> int: return prefix_len if prefix_len == cached_len else 0

  def _pools(self, x:Tensor, start_pos:StartPos) -> tuple[Tensor|None, Tensor|None]:  # the pools of the attention and of the indexer
    if not self.ratio: return None, None
    if self.kv_source is not None:  # v4.1 non-source: read the caches of the source
      return self.kv_source.attn_compressor.cache_pools, unwrap(self.kv_source.indexer).compressor.cache_pools if self.indexer is not None else None
    # v4.0: the indexer compresses x on its own
    if self.indexer is None or not self.config.kv_source_layers: return self.attn_compressor(x, start_pos, self.freqs_cis), None
    new_pools = self.attn_compressor.pool(x, start_pos)  # v4.1 source: the index keys come from the new pools
    index_k = self.indexer.compressor(new_pools, (start_pos[0] // self.ratio,), self.freqs_cis[::self.ratio])
    return self.attn_compressor(x, start_pos, self.freqs_cis, new_pools), index_k

  def _attend(self, x:Tensor, start_pos:StartPos, idx_mask:Tensor|None) -> tuple[Tensor, Tensor|None]:
    assert len(start_pos) == 1, "independent positions are not supported for compressed attention"
    (pools, index_k), mask = self._pools(x, start_pos), None if self.kv_source is None else idx_mask
    if (ix:=self.indexer) is not None and self.config.max_context > ix.idx.top_k:
      mask = ix(x, self.attn_q_a_norm(self.attn_q_a(x)), start_pos, self.freqs_cis, index_k, idx_mask)
    return self._attention(x, start_pos, None if mask is None else mask[:, :1], pools), mask

  def _attention(self, x:Tensor, start_pos:StartPos, idx_mask:Tensor|None=None, pools:Tensor|None=None) -> Tensor:
    (B, T, _), cfg, pos, S = x.shape, self.config, start_pos[0], self.config.sliding_window
    freqs = Tensor.stack(*(self.freqs_cis[p:p+T] for p in start_pos))
    q = self.attn_q_b(self.attn_q_a_norm(self.attn_q_a(x))).reshape(B, T, cfg.n_heads, -1).transpose(1, 2)
    if not cfg.kv_source_layers: q = q.rmsnorm(eps=cfg.norm_eps)
    q, kv = apply_rope(q, freqs, True, True), apply_rope(self.attn_kv_a_norm(self.attn_kv(x)).unsqueeze(1), freqs, True, True)
    window, store = rolling_window(self.cache_kv, kv.squeeze(1), Tensor(pos).eq(0))
    k = Tensor(window.uop.after(store))[:, :S+T].unsqueeze(1)
    if self.ratio:
      k = k.cat(pools:=unwrap(pools).unsqueeze(1), dim=2)  # (B, 1, S+T+P, Hd): window tokens then all pools
      if idx_mask is None: idx_mask = (Tensor.arange(pools.shape[-2]) + 1) * self.ratio <= Tensor.arange(T).reshape(T, 1) + Tensor(pos) + 1
    mask = (unwrap(_causal_mask(x, (S,), S)) + Tensor.full((1, 1, 1, S+T), -math.inf, buffer=False).tril(S-pos-1)).expand(B, 1, T, -1)
    if self.ratio: mask = mask.cat(unwrap(idx_mask).where(0.0, -math.inf).expand(B, 1, T, -1), dim=-1)
    cos, sin = freqs.chunk(2, dim=-1)
    o = apply_rope(sink_attention(q, k, k, mask, self.attn_sinks["weight"].reshape(1, -1, 1, 1)), cos.cat(-sin, dim=-1), True, True).transpose(1, 2)
    return self.attn_output_b(self.attn_output_a(o.reshape(B, T, cfg.o_groups, -1)).reshape(B, T, -1))

  def _init_state(self, x:Tensor):
    if not hasattr(self, "cache_kv"):
      R, (theta, yarn) = max((cfg:=self.config).compress_ratios), (cfg.compress_rope_theta, cfg.yarn) if self.ratio else (cfg.rope_theta, None)
      self.cache_kv = Tensor.empty(x.shape[0], cfg.sliding_window, cfg.head_dim, dtype=dtypes.half, device=x.device)
      self.freqs_cis = precompute_freqs_cis(cfg.rope_dim, round_up(cfg.max_context + x.max_shape[1], R) + 2*R, theta, device=x.device, yarn=yarn)
    if hasattr(self, "attn_compressor"): self.attn_compressor._init_state(x)
    if self.indexer: self.indexer._init_state(x)

class GatedDeltaNetBlock(FFNBlock):
  def __init__(self, config:TransformerConfig, ssm:SSMConfig):
    super().__init__(config)
    self.head_k_dim, self.num_k_heads, self.num_v_heads = ssm.state_size, ssm.group_count, ssm.time_step_rank
    assert self.num_v_heads % self.num_k_heads == 0
    self.head_v_dim, self.ssm_conv_kernel = ssm.inner_size // ssm.time_step_rank, ssm.conv_kernel
    self.conv_channels, self.q_dim = ssm.inner_size + 2*ssm.group_count*ssm.state_size, ssm.state_size*ssm.group_count
    if ssm.kda:
      self.qkv_dims = (self.q_dim, self.q_dim, ssm.inner_size)
      self.attn_q, self.attn_k, self.attn_v = (Linear(config.dim, d, bias=False) for d in self.qkv_dims)
      self.ssm_conv1d_q, self.ssm_conv1d_k, self.ssm_conv1d_v = ({"weight": Tensor.zeros(d, 1, ssm.conv_kernel)} for d in self.qkv_dims)
      if ssm.full_rank[0]: self.ssm_g = Linear(config.dim, ssm.inner_size, bias=False)
      else: self.ssm_g_a, self.ssm_g_b = Linear(config.dim, self.head_v_dim, bias=False), Linear(self.head_v_dim, ssm.inner_size, bias=False)
      if ssm.full_rank[1]: self.ssm_f = Linear(config.dim, ssm.inner_size, bias=False)
      else: self.ssm_f_a, self.ssm_f_b = Linear(config.dim, self.head_k_dim, bias=False), Linear(self.head_k_dim, ssm.inner_size, bias=False)
    else:
      self.attn_qkv = Linear(config.dim, self.conv_channels, bias=False)
      self.ssm_conv1d = {"weight": Tensor.zeros(self.conv_channels, self.ssm_conv_kernel)}
      self.attn_gate = Linear(config.dim, ssm.inner_size, bias=False)
      self.ssm_alpha = Linear(config.dim, self.num_v_heads, bias=False)
    self.ssm_beta = Linear(config.dim, self.num_v_heads, bias=False)
    self.ssm_dt = {"bias": Tensor.zeros(ssm.inner_size if ssm.kda else self.num_v_heads)}
    self.ssm_a = Tensor.zeros(self.num_v_heads, 1) if ssm.kda else Tensor.zeros(self.num_v_heads)
    self.ssm_norm, self.ssm_out = nn.RMSNorm(self.head_v_dim, config.norm_eps), Linear(ssm.inner_size, config.dim, bias=False)

  def _attention(self, x:Tensor, start_pos:StartPos, idx_mask:Tensor|None=None) -> Tensor:
    B, T, _ = x.shape
    assert len(start_pos) == 1, "independent positions are not supported for recurrent blocks"
    # bind ints to a variable so the reset flag stays a runtime value (it toggles when generation restarts at position 0)
    pos = start_pos[0]
    pos = pos if isinstance(pos, UOp) else UOp.variable("start_pos", 0, self.config.max_context-1).bind(pos)
    initial = Tensor(pos).eq(0)
    is_kda = unwrap(self.config.ssm).kda
    symbolic = isinstance(T, UOp)
    T_pad = x.max_shape[1]  # symbolic chunks are padded to their max size: one graph serves every size

    # input processing
    out_gate = (self.ssm_g(x) if hasattr(self, "ssm_g") else self.ssm_g_b(self.ssm_g_a(x))) if is_kda else self.attn_gate(x)
    out_gate = out_gate.reshape(B, T, self.num_v_heads, self.head_v_dim)
    beta = self.ssm_beta(x).sigmoid().reshape(B, T, self.num_v_heads)
    alpha = (self.ssm_f(x) if hasattr(self, "ssm_f") else self.ssm_f_b(self.ssm_f_a(x))) if is_kda else self.ssm_alpha(x)
    g, a = (alpha.float() + self.ssm_dt["bias"]).reshape(B, T, self.num_v_heads, -1), self.ssm_a.reshape(self.num_v_heads, -1)
    # the decay: log_alpha = softplus(g) * A, or bounded by gate_lower_bound: sigmoid(g * |A|) * lb
    log_alpha = g.softplus() * a if (lb:=unwrap(self.config.ssm).gate_lower_bound) is None else (g * a.abs()).sigmoid() * lb

    # qkv conv, conv_state is reset when starting from position 0
    projs = (self.attn_q, self.attn_k, self.attn_v) if is_kda else (self.attn_qkv,)
    convs = (self.ssm_conv1d_q, self.ssm_conv1d_k, self.ssm_conv1d_v) if is_kda else (self.ssm_conv1d,)
    states = self.conv_states if is_kda else [self.conv_state]
    conv_outs, conv_state_stores = zip(*(short_conv(s, proj(x), w["weight"].flatten(1), initial) for s, proj, w in zip(states, projs, convs)))
    # padded steps are exact no-ops: beta=0 (delta rule off), log_alpha=0 (decay 1 after exp)
    if symbolic:
      out_gate = out_gate.pad_to((B, T_pad, self.num_v_heads, self.head_v_dim))
      beta, log_alpha = beta.pad_to((B, T_pad, self.num_v_heads)), log_alpha.pad_to((B, T_pad, *log_alpha.shape[2:]))
    q, k, v = conv_outs if is_kda else conv_outs[0].split([self.q_dim, self.q_dim, self.conv_channels - 2*self.q_dim], dim=-1)
    q, k = (z.reshape(B, T_pad, self.num_k_heads, self.head_k_dim) for z in (q, k))
    # l2 norm x/sqrt(sum(x²)+1e-6) as in the FLA kernels, then the v heads share the k heads
    rep = self.num_v_heads // self.num_k_heads
    if getattr(self, "gdn_repeat_interleave", False):
      q, k = ((z.rmsnorm(eps=1e-6/self.head_k_dim) / self.head_k_dim**0.5).repeat_interleave(rep, dim=2) for z in (q, k))
    else:
      q, k = ((z.rmsnorm(eps=1e-6/self.head_k_dim) / self.head_k_dim**0.5).repeat(1, 1, rep, 1) for z in (q, k))
    v = v.reshape(B, T_pad, self.num_v_heads, self.head_v_dim)
    # layout the per-step operands to broadcast against the (B, H, V, K) state
    q, k, v, beta = (z.transpose(1, 2).float() for z in (q, k, v, beta))
    q = q * self.head_k_dim**-0.5
    alpha = log_alpha.transpose(1, 2).exp()  # per-channel decay for kda, per-head otherwise (B, H, T, K|1)

    # recurrent: scan over the (padded) tokens, updating the recurrent state. collect the per-step outputs
    state_dep = Tensor(self.recurrent_state.uop.after(*conv_state_stores))
    core_out: Tensor|None = None
    if q.uop.axis is None and state_dep.uop.axis is None and (target := _amd_target(q.device)) is not None \
        and self.head_k_dim % 32 == 0 and 32 <= self.head_k_dim <= 256 and self.head_v_dim % 4 == 0:
      alpha_k = self.head_k_dim if (alpha.ndim == 4 and int(alpha.shape[-1]) == self.head_k_dim) else 1
      alpha_in = alpha.contiguous().reshape(int(B), self.num_v_heads, T_pad, alpha_k)
      core_out = _run_kernel("amd_gated_delta", (int(B), self.num_v_heads, T_pad, self.head_v_dim), q.device,
                             q.contiguous(), k.contiguous(), v.contiguous(), beta.contiguous(), alpha_in, state_dep,
                             pos if isinstance(pos, UOp) else UOp.const(int(pos)), batch=int(B), heads=self.num_v_heads,
                             tokens=T_pad, v_tiles=self.head_v_dim // 4, k_blks=self.head_k_dim // 32, alpha_k=alpha_k, arch=target[0])
    if core_out is not None:
      core = core_out.transpose(1, 2)
    else:
      q, k, v, beta, alpha = q.unsqueeze(-2), k.unsqueeze(-2), v.unsqueeze(-1), beta.unsqueeze(-1).unsqueeze(-1), alpha.unsqueeze(-2)
      state = initial.where(0, self.recurrent_state.float())
      outs = []
      for t in range(T_pad):
        s1 = state * alpha[:, :, t]  # decay the state
        delta = (v[:, :, t] - (s1*k[:, :, t]).sum(-1, keepdim=True)) * beta[:, :, t]  # the delta rule update
        state = s1 + delta * k[:, :, t]
        outs.append((state * q[:, :, t]).sum(-1))

      # store the updated recurrent state in place, then read the stacked outputs after the state and conv writes
      state_store = self.recurrent_state.uop.after(self.recurrent_state.uop.store(state.cast(self.recurrent_state.dtype).uop))
      conv_writes = [c.uop.after(st) for c, st in zip(states, conv_state_stores)]
      core = Tensor(outs[0].stack(*outs[1:], dim=1).contiguous().uop.after(state_store, *conv_writes))

    # output; undo the padding before the output projection
    z = (self.ssm_norm(core) * (out_gate.silu() if unwrap(self.config.ssm).silu_gate else out_gate.sigmoid())).cast(x.dtype).contiguous()
    if symbolic: z = z[:, :T]
    return self.ssm_out(z.reshape(B, T, -1))

  def _attention_amd_slots(self, x:Tensor, slot_ids:Tensor, positions:Tensor, kv_lens:Tensor|None,
                           start_pos:int|UOp, T_valid:int|UOp, max_kv_len:UOp|None, slot_id_uop:UOp|None,
                           t_valid_t:Tensor|None) -> Tensor:
    B, T, _ = (int(x.shape[0]), int(x.shape[1]), int(x.shape[2]))
    assert not unwrap(self.config.ssm).kda, "AMD multi-slot GDN currently supports non-KDA GatedDeltaNet"
    if (qg_lin := getattr(self, "_amd_gdn_qkv_gate", None)) is not None:
      qg = qg_lin(x)
      qkv_in = qg[..., :self._amd_gdn_qkv_dim]
      out_gate = qg[..., self._amd_gdn_qkv_dim:].reshape(B, T, self.num_v_heads, self.head_v_dim)
    else:
      qkv_in = self.attn_qkv(x)
      out_gate = self.attn_gate(x).reshape(B, T, self.num_v_heads, self.head_v_dim)
    if (ba_lin := getattr(self, "_amd_gdn_ba", None)) is not None:
      ba = ba_lin(x)
      nb = self._amd_gdn_beta_dim
      beta = ba[..., :nb].sigmoid().reshape(B, T, self.num_v_heads)
      alpha_p = ba[..., nb:]
    else:
      beta = self.ssm_beta(x).sigmoid().reshape(B, T, self.num_v_heads)
      alpha_p = self.ssm_alpha(x)
    g, a = (alpha_p.float() + self.ssm_dt["bias"]).reshape(B, T, self.num_v_heads, -1), self.ssm_a.reshape(self.num_v_heads, -1)
    log_alpha = g.softplus() * a if (lb:=unwrap(self.config.ssm).gate_lower_bound) is None else (g * a.abs()).sigmoid() * lb

    max_b = int(self.conv_state.shape[0])
    tv_uop = T_valid if isinstance(T_valid, UOp) else UOp.const(int(T_valid))
    conv_out = _run_kernel("amd_short_conv_slots", (B, T, self.conv_channels), x.device,
                           self.conv_state, qkv_in.float().contiguous(),
                           self.ssm_conv1d["weight"].flatten(1).float().contiguous(), slot_ids, positions, tv_uop,
                           batch=B, max_b=max_b, tokens=T, channels=self.conv_channels)
    assert conv_out is not None
    if T > 1 and t_valid_t is not None:
      t_mask = Tensor.arange(T).reshape(1, T, 1) < t_valid_t.reshape(1, 1, 1)
      beta = t_mask.where(beta, 0.0)
      log_alpha = t_mask.unsqueeze(-1).where(log_alpha, 0.0)
    q, k, v = conv_out.split([self.q_dim, self.q_dim, self.conv_channels - 2*self.q_dim], dim=-1)
    q, k = (z.reshape(B, T, self.num_k_heads, self.head_k_dim) for z in (q, k))
    rep = self.num_v_heads // self.num_k_heads
    if getattr(self, "gdn_repeat_interleave", False):
      q, k = ((z.rmsnorm(eps=1e-6/self.head_k_dim) / self.head_k_dim**0.5).repeat_interleave(rep, dim=2) for z in (q, k))
    else:
      q, k = ((z.rmsnorm(eps=1e-6/self.head_k_dim) / self.head_k_dim**0.5).repeat(1, 1, rep, 1) for z in (q, k))
    v = v.reshape(B, T, self.num_v_heads, self.head_v_dim)
    q, k, v, beta = (z.transpose(1, 2).float() for z in (q, k, v, beta))
    q = q * self.head_k_dim**-0.5
    alpha = log_alpha.transpose(1, 2).exp().contiguous().reshape(B, self.num_v_heads, T, 1)

    state_dep = Tensor(self.recurrent_state.uop.after(conv_out.uop))
    target = _amd_target(q.device)
    assert target is not None
    core_out = _run_kernel("amd_gated_delta_slots", (B, self.num_v_heads, T, self.head_v_dim), q.device,
                           q.contiguous(), k.contiguous(), v.contiguous(), beta.contiguous(), alpha, state_dep,
                           slot_ids, positions,
                           batch=B, max_b=max_b, heads=self.num_v_heads, tokens=T, v_tiles=self.head_v_dim // 4,
                           k_blks=self.head_k_dim // 32, alpha_k=1, arch=target[0])
    assert core_out is not None
    core = core_out.transpose(1, 2)
    z = (self.ssm_norm(core) * (out_gate.silu() if unwrap(self.config.ssm).silu_gate else out_gate.sigmoid())).cast(x.dtype)
    return self.ssm_out(z.reshape(B, T, -1))

  def _init_state(self, x):
    if not hasattr(self, "recurrent_state"):
      b_alloc = int(getattr(self, "_max_batch", x.shape[0]))
      if kda:=unwrap(self.config.ssm).kda:
        self.conv_states = [Tensor.zeros(b_alloc, self.ssm_conv_kernel-1, d, device=x.device, axis=-1).clone() for d in (self.q_dim, self.q_dim, self.conv_channels-2*self.q_dim)]
      else: self.conv_state = Tensor.zeros(b_alloc, self.ssm_conv_kernel-1, self.conv_channels, device=x.device).clone()
      self.recurrent_state = Tensor.zeros(b_alloc, self.num_v_heads, self.head_v_dim, self.head_k_dim, device=x.device,
                                          axis=1 if kda else None).clone()

class Transformer:
  def __init__(self, config:TransformerConfig, max_batch:int=1, kv_cache:str="fp16"):
    dense_config = replace(config, num_experts=0, num_experts_per_tok=0, shared_expert_dim=0, hidden_dim=config.dense_hidden_dim or config.hidden_dim)
    if config.ssm: config = replace(config, qk_norm=config.head_dim)
    self.config, self.max_batch, self.kv_cache = config, max_batch, kv_cache
    block_cls = RelAttentionBlock if config.rel_attn else MLATransformerBlock if config.kv_lora_rank > 0 else TransformerBlock
    self.blk:list[FFNBlock] = []
    last_kv_source:CompressedAttentionBlock|None = None
    for i in range(config.num_blocks):
      c = dense_config if i < config.leading_dense_blocks else config
      if config.loop and not config.loop.start <= i < config.loop.end: c = replace(c, loop=None)
      if config.sliding_window_layers and not config.sliding_window_layers[i]: c = replace(c, sliding_window=0)
      if config.indexer_shared and config.indexer_shared[i]: c = replace(c, indexer=None)
      if config.attn_res_block_size and i % config.attn_res_block_size == 0: c = replace(c, attn_res_new_block=True)
      if config.ple: c = replace(c, ple=config.ple.layer(i))
      if (cand:=config.indexer_candidates) is not None and i == cand.source_layer: c = replace(c, indexer=replace(unwrap(c.indexer), candidates=cand))
      if i < config.hash_layers: c = replace(c, expert_hash=True, expert_bias=False)
      if config.compress_ratios:
        self.blk.append(blk:=CompressedAttentionBlock(c, config.compress_ratios[i], None if i in config.kv_source_layers else last_kv_source))
        if i in config.kv_source_layers: last_kv_source = blk
      else: self.blk.append(GatedDeltaNetBlock(c, config.ssm) if config.ssm and config.ssm_layers[i] else block_cls(c))
    self.token_embd  = nn.Embedding(config.padded_vocab_size or config.vocab_size, config.dim)
    if config.token_embd_norm: self.token_embd_norm = nn.RMSNorm(config.dim, config.norm_eps)
    self.output_norm: Callable[[Tensor], Tensor] = nn.RMSNorm(config.dim, config.norm_eps)
    if config.hc and config.hc.head: self.output_hc = HyperConnection(config, head=True)
    if config.hc and config.hc.low_rank: self.output_hc, self.output_norm = GatedResidual(config, inject=False), lambda x: x
    if config.attn_res_block_size: self.output_res_score = AttentionResidual(config)
    self.output = Linear(config.dim, config.padded_vocab_size or config.vocab_size, bias=False)
    self.max_context = config.max_context
    self.has_recurrent_block = any(isinstance(b, GatedDeltaNetBlock) for b in self.blk)
    self._cached_tokens: list[int] = []
    self._position_count: int|None = None
    # we specialize the JIT for prefill and rollout
    self.prefill_jit = TinyJit(self.forward)
    self.rollout_jit = TinyJit(self.forward)
    self.prefill_logits_jit = TinyJit(self.forward_logits)
    self.rollout_logits_jit = TinyJit(self.forward_logits)
    self.prefill_chunk: int|None = None
    self._is_qwen35: bool = False
    self._rollout_graph_jits: dict[int, TinyJit] = {}
    self._rollout_graph_jit = self._rollout_graph_jits.setdefault(1, TinyJit(self._forward_graph))
    self._pos_buf: Tensor|None = None
    self._seed_buf: Tensor|None = None
    self._slot_seeds: list[int] = [0] * max(max_batch, 1)
    self._seeds_synced: bool = False
    self._h_seeds = None
    self._cuda_graphs: dict[int, CUDAGraphRunner] = {}
    self._rng_step: int = 0
    self._pf_states: dict[int, tuple] = {}
    self._pf_taps_states: dict[int, tuple] = {}
    self._verify_states: dict[tuple[int, int, bool], tuple] = {}
    self._spec_enabled: bool = False
    self._rewind_graph: GenericCUDAGraph|None = None
    self._rewind_nkeep_buf: Tensor|None = None
    self._h_rewind_nkeep = None
    self._snap_desc: list[tuple[int, int, int, int, int]] | None = None
    self._snap_bytes: int = 0
    self._swa_ckpt_kv: list[tuple[int, int, int, int, int, int, int, int, int]] | None = None
    self._swa_ckpt_conv: list[tuple[int, int, int, int, int]] | None = None
    self._swa_ckpt_bytes: int = 0
    self._full_kv_desc: list[tuple[int, int, int, int, int, int]] | None = None
    self._full_kv_tok_bytes: int = 0
    self.kv_block_toks: int = 1024
    for b in self.blk:
      b._max_batch = max_batch
      b._kv_cache = kv_cache
    self._amd_batched: bool = False
    self._amd_device: str | None = None
    self._amd_decode_states: dict[int, tuple] = {}
    self._amd_prefill_states: dict[int, tuple] = {}
    self._amd_lm_head_jit: TinyJit | None = None
    self._amd_gdn_groups: list[tuple[int, int, list[tuple[Tensor, int, bool]]]] | None = None
    self._amd_full_blocks: list[TransformerBlock] | None = None
    self._amd_stage_bytes: int = 0
    self._amd_kv_stage: Tensor | None = None
    self._amd_host_stage: Buffer | None = None
    self._amd_host_stage_mv: memoryview | None = None
    self._amd_kv_pack_jit: TinyJit | None = None
    self._amd_kv_unpack_jit: TinyJit | None = None
    self._amd_gdn_pack_jits: list[TinyJit] | None = None
    self._amd_gdn_unpack_jits: list[TinyJit] | None = None

  def _forward_body(self, tokens:Tensor, start_pos:StartPos, capture_taps:bool=False, all_logits:bool=False,
                    taps_out_buf:Tensor|None=None) -> Tensor|tuple[Tensor, Tensor]:
    use_cuda_pad = (self._pos_buf is not None and self.config.attn_res_block_size > 0
                    and cuda_custom_kernels_supported(self.token_embd.weight.device))
    if use_cuda_pad and not isinstance(tokens.shape[1], int):
      T_pad = int(tokens.max_shape[1])
      t = tokens.pad_to((int(tokens.shape[0]), T_pad)).to(self.token_embd.weight.device)
    else:
      t = tokens.to(self.token_embd.weight.device)
      T_pad = int(t.max_shape[1]) if not isinstance(t.shape[1], int) else int(t.shape[1])
    x = self.token_embd(t).float()  # (B, T, D)
    if hasattr(self, 'token_embd_norm'):
      if (enw := getattr(self, '_token_embd_norm_w_f32', None)) is not None and cuda_custom_kernels_supported(x.device):
        T_e = x.shape[1]
        x_p = x if isinstance(T_e, int) else x.pad_to(x.max_shape)
        en_pb = self._pos_buf if (use_cuda_pad and int(x_p.shape[0]) == 1 and int(x_p.shape[1]) > 1 and not all_logits) else None
        use_pf_bf16_res = (use_cuda_pad and int(x_p.shape[0]) == 1 and T_pad >= 128 and not all_logits and bool(getenv("PREFILL_BF16_RES", 1)))
        x = cuda_rmsnorm(x_p, enw, self.config.norm_eps, pos_buf=en_pb,
                         out_dtype=(dtypes.bfloat16 if use_pf_bf16_res else dtypes.float32))
        if not isinstance(T_e, int): x = x[:, :T_e]
      else:
        x = self.token_embd_norm(x)
    if (hc:=self.config.hc) is not None: x = x.unsqueeze(2).expand(*x.shape[:2], hc.count, x.shape[-1]).contiguous()
    elif self.config.attn_res_block_size: x = (x,) if use_cuda_pad else x.unsqueeze(2)
    idx_mask, pre = None, None
    taps_captured: list[Tensor] = []
    if capture_taps and self.config.loop is not None:
      _ = self.looped_blk
      loop = unwrap(self.config.loop)
      passes = self._loop_passes
      for bi, block in enumerate(self.blk[:loop.start]):
        if bi == 5: taps_captured.append(x[-1] if isinstance(x, tuple) else x[:, :, -1])
        x, idx_mask, pre = block(x, start_pos, idx_mask, t, pre)
      prelude, h, prev_pass = x, x, None
      v_cur = loop.start
      for pi, pblocks in enumerate(passes):
        if pi > 0:
          if isinstance(prelude, tuple): prev_pass, h = h[len(prelude):], prelude
          else: prev_pass, h = h[:, :, prelude.shape[2]:].contiguous(), prelude
        for block in pblocks:
          if v_cur in (23, 41): taps_captured.append(h[-1] if isinstance(h, tuple) else h[:, :, -1])
          h, idx_mask, pre = block(h, start_pos, idx_mask, t, pre, prev_pass)
          v_cur += 1
      x = h
      for block in self.blk[loop.end:]:
        x, idx_mask, pre = block(x, start_pos, idx_mask, t, pre)
    else:
      for block in (self.looped_blk if self.config.loop else self.blk): x, idx_mask, pre = block(x, start_pos, idx_mask, t, pre)
    if pre is not None: x = weighted_sum(x, pre)
    elif hc is not None: x = self.output_hc.mix(x)[0] if hasattr(self, 'output_hc') else x.mean(2)
    elif self.config.attn_res_block_size:
      onw = getattr(self, '_output_norm_w_f32', None)
      dev_x = x[0].device if isinstance(x, tuple) else x.device
      if onw is not None and cuda_custom_kernels_supported(dev_x):
        if capture_taps:
          mix_pb = self._pos_buf if (use_cuda_pad and int(t.shape[0]) == 1 and T_pad > 1 and not all_logits) else None
          xf_all = self.output_res_score.mix(x, post_norm_w=onw, pos_buf=mix_pb)
          assert len(taps_captured) == 3, f"expected 3 intermediate taps, got {len(taps_captured)}"
          taps_bf16 = cuda_pack_taps_bf16(taps_captured[0], taps_captured[1], taps_captured[2], xf_all, out_buf=taps_out_buf)
          if all_logits:
            return self.output(xf_all), taps_bf16
          if use_cuda_pad and T_pad > 1:
            return self.output(self.output_res_score.mix(x, post_norm_w=onw, last_tok_pos_buf=self._pos_buf))[:, -1], taps_bf16
          return self.output(xf_all[:, -1:])[:, -1], taps_bf16
        if all_logits:
          return self.output(self.output_res_score.mix(x, post_norm_w=onw))
        if use_cuda_pad and T_pad > 1:
          return self.output(self.output_res_score.mix(x, post_norm_w=onw, last_tok_pos_buf=self._pos_buf))[:, -1]
        if isinstance(x, tuple):
          x_last = x if (isinstance(x[0].shape[1], int) and x[0].shape[1] == 1) else tuple(b[:, -1:] for b in x)
          return self.output(self.output_res_score.mix(x_last, post_norm_w=onw))[:, -1]
        return self.output(self.output_res_score.mix(x if (isinstance(x.shape[1], int) and x.shape[1] == 1) else x[:, -1:], post_norm_w=onw))[:, -1]
      x = self.output_res_score.mix(x)
    # only run the output projection on the last token
    if (onw := getattr(self, '_output_norm_w_f32', None)) is not None and cuda_custom_kernels_supported(x.device):
      return self.output(cuda_rmsnorm(x[:, -1:], onw, self.config.norm_eps))[:, -1]
    return self.output(self.output_norm(x[:, -1:]))[:, -1]

  def _forward_graph(self, tokens:Tensor, temperature:Tensor, pos_buf:Tensor, out_buf:Tensor) -> Tensor:
    logits = self._forward_body(tokens, (0,))
    assert isinstance(logits, Tensor)
    ulp = int(tokens.shape[1]) > 1
    return cuda_sample_logits(logits, temperature, pos_buf, self.config.vocab_size, self.config.logit_softcap,
                              out_buf=out_buf, seed_buf=self._seed_buf, use_last_pos=ulp).realize()

  def _forward_prefill_taps_graph(self, tokens:Tensor, temperature:Tensor, pos_buf:Tensor, out_buf:Tensor, taps_buf:Tensor) -> None:
    res = self._forward_body(tokens, (0,), capture_taps=True, all_logits=False, taps_out_buf=taps_buf)
    assert isinstance(res, tuple)
    logits, taps = res
    sampled = cuda_sample_logits(logits, temperature, pos_buf, self.config.vocab_size, self.config.logit_softcap,
                                 out_buf=out_buf, seed_buf=self._seed_buf, use_last_pos=True)
    Tensor.realize(sampled, taps)

  def forward_logits(self, tokens:Tensor, *start_pos:int|UOp) -> Tensor:
    logits = self._forward_body(tokens, start_pos)
    assert isinstance(logits, Tensor)
    if (cap:=self.config.logit_softcap): logits = (logits / cap).tanh() * cap
    if logits.shape[-1] != self.config.vocab_size: logits = logits[:, :self.config.vocab_size]
    return logits.float().to("CPU").contiguous()

  def forward(self, tokens:Tensor, temperature:Tensor, *start_pos:int|UOp) -> Tensor:
    logits = self._forward_body(tokens, start_pos)
    if self._pos_buf is not None and cuda_custom_kernels_supported(logits.device):
      return cuda_sample_logits(logits, temperature.to(logits.device), self._pos_buf, self.config.vocab_size, self.config.logit_softcap).to(tokens.device)
    logits = logits.to(tokens.device)
    if (cap:=self.config.logit_softcap): logits = (logits / cap).tanh() * cap
    # mask instead of slicing so argmax keeps a splittable width
    if (pad:=logits.shape[-1] - self.config.vocab_size): logits = logits[:, :self.config.vocab_size].pad((None, (0, pad)), value=float("-inf"))
    # Gumbel-max trick: argmax(logits/temp - log(-log(uniform))) is equivalent to sampling from softmax(logits/temp)
    return (logits / temperature.maximum(1e-12) - (Tensor.rand_like(logits).maximum(1e-12).log().neg()).log()).argmax(-1, keepdim=True)

  # built on first use: the copies keep their caches and stay out of the state_dict at load
  @functools.cached_property
  def looped_blk(self) -> list[Callable]:
    loop = unwrap(self.config.loop)
    passes = [[copy.copy(b) for b in self.blk[loop.start:loop.end]] for _ in range(loop.count)]
    self._loop_passes = passes
    self._exec_blocks = [*self.blk[:loop.start], *(b for p in passes for b in p), *self.blk[loop.end:]]
    def run_loop(prelude:Tensor, start_pos:StartPos, idx_mask:Tensor|None, tokens:Tensor|None, pre:Tensor|None):
      h, prev_pass = prelude, None
      for i, blocks in enumerate(passes):
        if i > 0:
          if isinstance(prelude, tuple): prev_pass, h = h[len(prelude):], prelude
          else: prev_pass, h = h[:, :, prelude.shape[2]:].contiguous(), prelude
        for block in blocks: h, idx_mask, pre = block(h, start_pos, idx_mask, tokens, pre, prev_pass)
      return h, idx_mask, pre
    return [*self.blk[:loop.start], run_loop, *self.blk[loop.end:]]

  def _all_exec_blocks(self) -> list:
    if self.config.loop and not hasattr(self, '_exec_blocks'): _ = self.looped_blk
    return getattr(self, '_exec_blocks', list(self.blk))

  def _ensure_snap_desc(self) -> None:
    if self._snap_desc is not None: return
    if getattr(self, "_amd_batched", False):
      assert self._amd_device is not None
      full_blocks: list[TransformerBlock] = []
      gdn_slices: list[tuple[Tensor, int, bool]] = []
      ckpt_off = 0
      full_tok_bytes = 0
      for blk in self._all_exec_blocks():
        if isinstance(blk, GatedDeltaNetBlock):
          if hasattr(blk, "recurrent_state"):
            st = blk.recurrent_state
            nbytes = int(prod(st.shape[1:])) * st.dtype.itemsize
            gdn_slices.append((st, nbytes, True))
            ckpt_off += nbytes
          if hasattr(blk, "conv_state"):
            st = blk.conv_state
            nbytes = int(prod(st.shape[1:])) * st.dtype.itemsize
            gdn_slices.append((st, nbytes, False))
            ckpt_off += nbytes
        elif isinstance(blk, TransformerBlock) and hasattr(blk, "cache_kv") and blk.config.sliding_window == 0:
          kv = blk.cache_kv
          full_blocks.append(blk)
          full_tok_bytes += 2 * int(kv.shape[2]) * int(kv.shape[4]) * kv.dtype.itemsize
      self._snap_desc = []
      self._snap_bytes = ckpt_off
      self._swa_ckpt_kv = []
      self._swa_ckpt_conv = []
      self._swa_ckpt_bytes = ckpt_off
      self._full_kv_desc = []
      self._full_kv_tok_bytes = full_tok_bytes
      self._amd_full_blocks = full_blocks
      stage_bytes = max(full_tok_bytes * self.kv_block_toks, 32 * 1024 * 1024)
      self._amd_stage_bytes = stage_bytes
      groups: list[tuple[int, int, list[tuple[Tensor, int, bool]]]] = []
      cur_off, cur_bytes, cur_list = 0, 0, []
      for sl in gdn_slices:
        if cur_list and cur_bytes + sl[1] > stage_bytes:
          groups.append((cur_off, cur_bytes, cur_list))
          cur_off += cur_bytes
          cur_bytes, cur_list = 0, []
        assert sl[1] <= stage_bytes, f"GDN slice {sl[1]} exceeds stage_bytes {stage_bytes}"
        cur_list.append(sl)
        cur_bytes += sl[1]
      if cur_list: groups.append((cur_off, cur_bytes, cur_list))
      self._amd_gdn_groups = groups
      return
    desc: list[tuple[int, int, int, int, int]] = []
    swa_ckpt_kv: list[tuple[int, int, int, int, int, int, int, int, int]] = []
    swa_ckpt_conv: list[tuple[int, int, int, int, int]] = []
    full_desc: list[tuple[int, int, int, int, int, int]] = []
    off, ckpt_off, full_tok_bytes = 0, 0, 0
    def _ptr(t:Tensor) -> int:
      p = t.uop.buffer._buf
      return int(p.value) if hasattr(p, 'value') else int(p)
    for blk in self._all_exec_blocks():
      if isinstance(blk, RelAttentionBlock):
        if hasattr(blk, 'cache_kv'):
          kv = blk.cache_kv
          b_alloc = int(kv.shape[1])
          n_kv_heads = int(kv.shape[2])
          kv_len = int(kv.shape[3])
          tok_bytes = int(kv.shape[4]) * kv.dtype.itemsize
          head_stride = kv_len * tok_bytes
          slot_stride = n_kv_heads * head_stride
          kv_stride = b_alloc * slot_stride
          bp = _ptr(kv)
          if blk.config.sliding_window > 0:
            desc.append((bp, 0, slot_stride, slot_stride, off)); off += slot_stride
            desc.append((bp, kv_stride, slot_stride, slot_stride, off)); off += slot_stride
            win = min(int(blk.config.sliding_window), kv_len)
            swa_ckpt_kv.append((bp, kv_stride, slot_stride, head_stride, n_kv_heads, kv_len, win, tok_bytes, ckpt_off))
            ckpt_off += 2 * n_kv_heads * win * tok_bytes
          else:
            full_desc.append((bp, kv_stride, slot_stride, head_stride, n_kv_heads, tok_bytes))
            full_tok_bytes += 2 * n_kv_heads * tok_bytes
            if hasattr(blk, 'cache_kv_scale'):
              sc = blk.cache_kv_scale
              sc_kv_len = int(sc.shape[3])
              full_desc.append((_ptr(sc), b_alloc * n_kv_heads * sc_kv_len * 4, n_kv_heads * sc_kv_len * 4, sc_kv_len * 4, n_kv_heads, 4))
              full_tok_bytes += 2 * n_kv_heads * 4
        if hasattr(blk, 'conv_states'):
          for st in blk.conv_states.values():
            slot_bytes = int(st.shape[1]) * int(st.shape[2]) * st.dtype.itemsize
            stp = _ptr(st)
            desc.append((stp, 0, slot_bytes, slot_bytes, off)); off += slot_bytes
            swa_ckpt_conv.append((stp, 0, slot_bytes, slot_bytes, ckpt_off)); ckpt_off += slot_bytes
    self._snap_desc, self._snap_bytes = desc, off
    self._swa_ckpt_kv, self._swa_ckpt_conv, self._swa_ckpt_bytes = swa_ckpt_kv, swa_ckpt_conv, ckpt_off
    self._full_kv_desc, self._full_kv_tok_bytes = full_desc, full_tok_bytes

  @property
  def swa_snap_bytes(self) -> int:
    self._ensure_snap_desc()
    return self._snap_bytes

  @property
  def swa_ckpt_bytes(self) -> int:
    self._ensure_snap_desc()
    return self._swa_ckpt_bytes

  @property
  def full_kv_block_bytes(self) -> int:
    self._ensure_snap_desc()
    return self._full_kv_tok_bytes * self.kv_block_toks

  def alloc_slot_snapshot(self):
    self._ensure_snap_desc()
    if getattr(self, "_amd_batched", False): return bytearray(max(self._snap_bytes, 1))
    assert self._pos_buf is not None
    return Tensor.zeros(max(self._snap_bytes, 1), dtype=dtypes.uint8, device=self._pos_buf.device).realize()

  def alloc_swa_checkpoint(self):
    self._ensure_snap_desc()
    if getattr(self, "_amd_batched", False): return bytearray(max(self._swa_ckpt_bytes, 1))
    assert self._pos_buf is not None
    return Tensor.zeros(max(self._swa_ckpt_bytes, 1), dtype=dtypes.uint8, device=self._pos_buf.device).realize()

  def alloc_full_kv_block(self):
    self._ensure_snap_desc()
    if getattr(self, "_amd_batched", False): return bytearray(max(self._full_kv_tok_bytes * self.kv_block_toks, 1))
    assert self._pos_buf is not None
    return Tensor.zeros(max(self._full_kv_tok_bytes * self.kv_block_toks, 1), dtype=dtypes.uint8, device=self._pos_buf.device).realize()

  def _ensure_amd_stage(self) -> None:
    if self._amd_kv_stage is not None: return
    self._ensure_snap_desc()
    assert self._amd_device is not None and self._amd_full_blocks is not None and self._amd_gdn_groups is not None
    dev = self._amd_device
    stage_bytes = self._amd_stage_bytes
    stage_u32s = stage_bytes // 4
    self._amd_kv_stage = Tensor.zeros(stage_u32s, dtype=dtypes.uint32, device=dev).realize()
    try:
      hb = Buffer(dev, stage_bytes, options=BufferSpec(host=True)).ensure_allocated()
      hmv = hb.as_memoryview(allow_zero_copy=True)
      if hmv.readonly: raise RuntimeError("host stage memoryview is readonly")
      self._amd_host_stage, self._amd_host_stage_mv = hb, hmv
    except Exception:
      ba = bytearray(stage_bytes)
      hmv = memoryview(ba)
      self._amd_host_stage_ba = ba
      self._amd_host_stage = Buffer("NPY", stage_bytes, opaque=hmv).ensure_allocated()
      self._amd_host_stage_mv = hmv

    kv_stage = self._amd_kv_stage
    full_blocks = self._amd_full_blocks
    max_tok_len = self.kv_block_toks

    def _make_kv_jit(to_stage:int) -> TinyJit:
      @TinyJit
      def _fn(slot_uop:UOp, ts_uop:UOp, tl_uop:UOp) -> Tensor:
        dummies: list[Tensor] = []
        for li, blk in enumerate(full_blocks):
          kv = blk.cache_kv
          _, max_b, H_KV, N_phys, D = (int(d) for d in kv.shape)
          d = _run_kernel("amd_kv_block_stage_copy", (1,), dev, kv_stage, kv, slot_uop, ts_uop, tl_uop,
                          max_b=max_b, H_KV=H_KV, n_blks=N_phys // 32, d_blks=D // 64,
                          stage_u32s=stage_u32s, layer_idx=li, max_tok_len=max_tok_len, to_stage=to_stage)
          assert d is not None
          dummies.append(d)
        Tensor.realize(*dummies)
        return dummies[-1]
      return _fn

    def _make_gdn_jit(slices:list[tuple[Tensor, int, bool]], to_stage:int) -> TinyJit:
      @TinyJit
      def _fn(slot_uop:UOp) -> Tensor:
        dummies: list[Tensor] = []
        u32_off = 0
        for st, nbytes, is_4d in slices:
          if is_4d:
            mb, d1, d2, d3 = (int(x) for x in st.shape)
            d = _run_kernel("amd_slot_slice_4d_stage_copy", (1,), dev, kv_stage, st, slot_uop,
                            max_b=mb, d1=d1, d2=d2, d3=d3, stage_u32s=stage_u32s, stage_off=u32_off, to_stage=to_stage)
          else:
            mb, d1, d2 = (int(x) for x in st.shape)
            d = _run_kernel("amd_slot_slice_3d_stage_copy", (1,), dev, kv_stage, st, slot_uop,
                            max_b=mb, d1=d1, d2=d2, stage_u32s=stage_u32s, stage_off=u32_off, to_stage=to_stage)
          assert d is not None
          dummies.append(d)
          u32_off += nbytes // 4
        Tensor.realize(*dummies)
        return dummies[-1]
      return _fn

    self._amd_kv_pack_jit = _make_kv_jit(1) if full_blocks else None
    self._amd_kv_unpack_jit = _make_kv_jit(0) if full_blocks else None
    self._amd_gdn_pack_jits = [_make_gdn_jit(grp[2], 1) for grp in self._amd_gdn_groups]
    self._amd_gdn_unpack_jits = [_make_gdn_jit(grp[2], 0) for grp in self._amd_gdn_groups]

  def _amd_copy_checkpoint(self, slot_id:int, swa_buf:bytearray, kv_blocks:list[tuple[int, int, bytearray]],
                           to_ckpt:bool, skip_full_toks:int=0) -> None:
    self._ensure_amd_stage()
    assert (self._amd_device is not None and self._amd_kv_stage is not None and self._amd_host_stage is not None
            and self._amd_host_stage_mv is not None and self._amd_gdn_groups is not None
            and self._amd_gdn_pack_jits is not None and self._amd_gdn_unpack_jits is not None)
    dev = Device[self._amd_device]
    dev.synchronize()
    v_slot = UOp.variable("ckpt_slot_id", 0, max(self.max_batch - 1, 1)).bind(int(slot_id))
    kv_stage_buf = self._amd_kv_stage.uop.buffer
    host_stage = self._amd_host_stage
    host_mv = self._amd_host_stage_mv
    swa_mv = memoryview(swa_buf)
    for gi, (g_off, g_bytes, _) in enumerate(self._amd_gdn_groups):
      if to_ckpt:
        self._amd_gdn_pack_jits[gi](v_slot)
        host_stage.copy_from(kv_stage_buf)
        dev.synchronize()
        swa_mv[g_off : g_off + g_bytes] = host_mv[:g_bytes]
      else:
        host_mv[:g_bytes] = swa_mv[g_off : g_off + g_bytes]
        kv_stage_buf.copy_from(host_stage)
        self._amd_gdn_unpack_jits[gi](v_slot)
        dev.synchronize()
    if kv_blocks and self._amd_kv_pack_jit is not None and self._amd_kv_unpack_jit is not None:
      v_ts = UOp.variable("ckpt_tok_start", 0, self.max_context - 1)
      v_tl = UOp.variable("ckpt_tok_len", 1, self.kv_block_toks)
      for tok_start, tok_len, blk_buf in kv_blocks:
        if not to_ckpt and tok_start + tok_len <= skip_full_toks: continue
        assert 0 < tok_len <= self.kv_block_toks
        nbytes = tok_len * self._full_kv_tok_bytes
        blk_mv = memoryview(blk_buf)
        ts_b, tl_b = v_ts.bind(int(tok_start)), v_tl.bind(int(tok_len))
        if to_ckpt:
          self._amd_kv_pack_jit(v_slot, ts_b, tl_b)
          host_stage.copy_from(kv_stage_buf)
          dev.synchronize()
          blk_mv[:nbytes] = host_mv[:nbytes]
        else:
          host_mv[:nbytes] = blk_mv[:nbytes]
          kv_stage_buf.copy_from(host_stage)
          self._amd_kv_unpack_jit(v_slot, ts_b, tl_b)
          dev.synchronize()
    dev.synchronize()

  def _copy_checkpoint(self, slot_id:int, swa_buf:Tensor, kv_blocks:list[tuple[int, int, Tensor]],
                       to_ckpt:bool, skip_full_toks:int=0, swa_pos:int|None=None) -> None:
    if getattr(self, "_amd_batched", False):
      self._amd_copy_checkpoint(slot_id, swa_buf, kv_blocks, to_ckpt, skip_full_toks=skip_full_toks)  # type: ignore[arg-type]
      return
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check
    assert self._pos_buf is not None
    self._ensure_snap_desc()
    assert self._snap_desc is not None and self._full_kv_desc is not None
    dev = Device[self._pos_buf.device]
    dev.synchronize()
    stream = dev.streams[0]
    check(cuda.cuCtxSetCurrent(dev.context))
    def _ptr(t:Tensor) -> int:
      p = t.uop.buffer._buf
      return int(p.value) if hasattr(p, 'value') else int(p)
    snap_ptr = _ptr(swa_buf)
    if swa_pos is not None:
      assert self._swa_ckpt_kv is not None and self._swa_ckpt_conv is not None
      for base_ptr, kv_stride, slot_stride, head_stride, n_kv_heads, kv_len, win, tok_bytes, ckpt_off in self._swa_ckpt_kv:
        p_lo = max(0, swa_pos - win)
        n_live = swa_pos - p_lo
        if n_live <= 0: continue
        s0 = p_lo % kv_len
        len1 = min(n_live, kv_len - s0)
        len2 = n_live - len1
        b1, b2 = len1 * tok_bytes, len2 * tok_bytes
        s0_bytes = s0 * tok_bytes
        win_bytes = win * tok_bytes
        for kv_i in (0, 1):
          kv_base = base_ptr + kv_i * kv_stride + slot_id * slot_stride
          for h in range(n_kv_heads):
            head_ptr = kv_base + h * head_stride
            dst_off = ckpt_off + (kv_i * n_kv_heads + h) * win_bytes
            if to_ckpt:
              check(cuda.cuMemcpyDtoDAsync_v2(snap_ptr + dst_off, head_ptr + s0_bytes, b1, stream))
              if b2 > 0: check(cuda.cuMemcpyDtoDAsync_v2(snap_ptr + dst_off + b1, head_ptr, b2, stream))
            else:
              check(cuda.cuMemcpyDtoDAsync_v2(head_ptr + s0_bytes, snap_ptr + dst_off, b1, stream))
              if b2 > 0: check(cuda.cuMemcpyDtoDAsync_v2(head_ptr, snap_ptr + dst_off + b1, b2, stream))
      for base_ptr, base_off, slot_stride, nbytes, c_off in self._swa_ckpt_conv:
        slot_ptr = base_ptr + base_off + slot_id * slot_stride
        if to_ckpt: check(cuda.cuMemcpyDtoDAsync_v2(snap_ptr + c_off, slot_ptr, nbytes, stream))
        else: check(cuda.cuMemcpyDtoDAsync_v2(slot_ptr, snap_ptr + c_off, nbytes, stream))
    else:
      for base_ptr, base_off, slot_stride, nbytes, snap_off in self._snap_desc:
        slot_ptr = base_ptr + base_off + slot_id * slot_stride
        if to_ckpt: check(cuda.cuMemcpyDtoDAsync_v2(snap_ptr + snap_off, slot_ptr, nbytes, stream))
        else: check(cuda.cuMemcpyDtoDAsync_v2(slot_ptr, snap_ptr + snap_off, nbytes, stream))
    for tok_start, tok_len, blk_buf in kv_blocks:
      if not to_ckpt and tok_start + tok_len <= skip_full_toks: continue
      assert 0 < tok_len <= self.kv_block_toks
      blk_ptr = _ptr(blk_buf)
      blk_off = 0
      for base_ptr, kv_stride, slot_stride, head_stride, n_kv_heads, tok_bytes in self._full_kv_desc:
        copy_bytes = tok_len * tok_bytes
        tok_byte_off = tok_start * tok_bytes
        for kv_i in (0, 1):
          kv_base = base_ptr + kv_i * kv_stride + slot_id * slot_stride + tok_byte_off
          for h in range(n_kv_heads):
            slot_ptr = kv_base + h * head_stride
            if to_ckpt: check(cuda.cuMemcpyDtoDAsync_v2(blk_ptr + blk_off, slot_ptr, copy_bytes, stream))
            else: check(cuda.cuMemcpyDtoDAsync_v2(slot_ptr, blk_ptr + blk_off, copy_bytes, stream))
            blk_off += copy_bytes
    check(cuda.cuStreamSynchronize(stream))

  def save_checkpoint(self, slot_id:int, swa_buf:Tensor, kv_blocks:list[tuple[int, int, Tensor]], swa_pos:int|None=None) -> None:
    self._copy_checkpoint(slot_id, swa_buf, kv_blocks, True, swa_pos=swa_pos)

  def restore_checkpoint(self, slot_id:int, swa_buf:Tensor, kv_blocks:list[tuple[int, int, Tensor]], skip_full_toks:int=0, swa_pos:int|None=None) -> None:
    self._copy_checkpoint(slot_id, swa_buf, kv_blocks, False, skip_full_toks=skip_full_toks, swa_pos=swa_pos)

  def snapshot_slot(self, slot_id:int, snap_buf:Tensor) -> None:
    self._copy_checkpoint(slot_id, snap_buf, [], True)

  def restore_slot(self, slot_id:int, snap_buf:Tensor) -> None:
    self._copy_checkpoint(slot_id, snap_buf, [], False)

  def _ensure_pf_bufs(self, chunk_size:int):
    import ctypes
    assert self._pos_buf is not None
    st = self._pf_states.get(chunk_size)
    if st is None:
      dev = self._pos_buf.device
      tok_buf = Tensor.zeros(1, chunk_size, dtype=dtypes.int32, device=dev).realize()
      temp_buf = Tensor.zeros(1, dtype=dtypes.float32, device=dev).realize()
      out_buf = Tensor.zeros(1, 1, dtype=dtypes.int32, device=dev).realize()
      h_tok = (ctypes.c_int32 * chunk_size)()
      h_pos = (ctypes.c_int32 * 4)()
      h_temp = (ctypes.c_float * 1)()
      h_out = (ctypes.c_int32 * 1)()
      pf_jit = TinyJit(self._forward_graph)
      st = (pf_jit, tok_buf, temp_buf, out_buf, h_tok, h_pos, h_temp, h_out)
      self._pf_states[chunk_size] = st
    return st

  def _write_seeds(self, slot_ids:list[int], seeds:list[int]|None) -> None:
    if seeds is None or self._seed_buf is None: return
    changed = False
    for s, sd in zip(slot_ids, seeds):
      v = int(sd) & 0xffffffffffffffff
      if self._slot_seeds[s] != v:
        self._slot_seeds[s] = v
        changed = True
    if not changed and self._seeds_synced: return
    import ctypes
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check
    if self._h_seeds is None:
      self._h_seeds = (ctypes.c_int32 * (len(self._slot_seeds) * 2))()
    for i, sd in enumerate(self._slot_seeds):
      lo = sd & 0xffffffff
      hi = (sd >> 32) & 0xffffffff
      self._h_seeds[i * 2 + 0] = lo if lo < 0x80000000 else lo - 0x100000000
      self._h_seeds[i * 2 + 1] = hi if hi < 0x80000000 else hi - 0x100000000
    dev = Device[self._seed_buf.device]
    check(cuda.cuCtxSetCurrent(dev.context))
    check(cuda.cuMemcpyHtoDAsync_v2(self._seed_buf.uop.buffer._buf, ctypes.addressof(self._h_seeds), len(self._slot_seeds) * 8, dev.streams[0]))
    self._seeds_synced = True

  def enable_speculative(self, max_t_ver:int=16) -> None:
    if self._spec_enabled: return
    assert self._pos_buf is not None
    dev = self._pos_buf.device
    hist_len = max(11, int(max_t_ver) + 3)
    self._conv_hist_len = hist_len
    def _ptr(t:Tensor) -> int:
      p = t.uop.buffer._buf
      return int(p.value) if hasattr(p, 'value') else int(p)
    state_ptrs: list[int] = []
    hist_ptrs: list[int] = []
    site_cs: list[int] = []
    for blk in self._all_exec_blocks():
      if isinstance(blk, RelAttentionBlock):
        assert hasattr(blk, 'conv_states'), "call warmup_batched() before enable_speculative()"
        b_alloc = int(next(iter(blk.conv_states.values())).shape[0])
        hists: dict[Tensor, Tensor] = {}
        for w, st in blk.conv_states.items():
          C = int(st.shape[2])
          hb = Tensor.zeros(b_alloc, hist_len, C, dtype=dtypes.float32, device=dev).realize()
          hists[w] = hb
          state_ptrs.append(_ptr(st))
          hist_ptrs.append(_ptr(hb))
          site_cs.append(C)
        blk._conv_hists = hists
    n_sites = len(state_ptrs)
    assert n_sites > 0
    self._rewind_state_ptrs = Tensor.zeros(n_sites, dtype=dtypes.uint64, device=dev).realize()
    self._rewind_hist_ptrs = Tensor.zeros(n_sites, dtype=dtypes.uint64, device=dev).realize()
    self._rewind_site_c = Tensor.zeros(n_sites, dtype=dtypes.int32, device=dev).realize()
    cuda_write_u64_buf(self._rewind_state_ptrs, tuple(state_ptrs))
    cuda_write_u64_buf(self._rewind_hist_ptrs, tuple(hist_ptrs))
    cuda_write_i32_buf(self._rewind_site_c, tuple(site_cs))
    mb = max(self.max_batch, 1)
    import ctypes
    self._rewind_nkeep_buf = Tensor.zeros(mb, dtype=dtypes.int32, device=dev).realize()
    self._h_rewind_nkeep = (ctypes.c_int32 * mb)()
    self._rewind_dummy = Tensor.zeros(1, dtype=dtypes.int32, device=dev).realize()
    @TinyJit
    def _jit_rewind():
      cuda_conv_rewind_batch(self._rewind_state_ptrs, self._rewind_hist_ptrs, self._rewind_site_c,
                             self._rewind_nkeep_buf, n_sites, mb, dummy_buf=self._rewind_dummy, hist_len=hist_len).realize()
    self._rewind_graph = GenericCUDAGraph(dev, _jit_rewind)
    self._spec_enabled = True

  def rewind_conv_states(self, slot_ids:list[int], n_keeps:list[int], t_ver:int=8) -> None:
    assert self._spec_enabled and self._rewind_nkeep_buf is not None and self._rewind_graph is not None and self._h_rewind_nkeep is not None
    mb = max(self.max_batch, 1)
    for i in range(mb): self._h_rewind_nkeep[i] = 0
    need = False
    for s, nk in zip(slot_ids, n_keeps):
      if 1 <= nk < t_ver:
        self._h_rewind_nkeep[s] = int(nk)
        need = True
    if not need: return
    import ctypes
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check
    dev = Device[self._rewind_nkeep_buf.device]
    check(cuda.cuCtxSetCurrent(dev.context))
    check(cuda.cuMemcpyHtoDAsync_v2(self._rewind_nkeep_buf.uop.buffer._buf, ctypes.addressof(self._h_rewind_nkeep), mb * 4, dev.streams[0]))
    self._rewind_graph.run()

  def _ensure_pf_taps_bufs(self, chunk_size:int):
    import ctypes
    assert self._pos_buf is not None
    st = self._pf_taps_states.get(chunk_size)
    if st is None:
      dev = self._pos_buf.device
      tok_buf = Tensor.zeros(1, chunk_size, dtype=dtypes.int32, device=dev).realize()
      temp_buf = Tensor.zeros(1, dtype=dtypes.float32, device=dev).realize()
      out_buf = Tensor.zeros(1, 1, dtype=dtypes.int32, device=dev).realize()
      taps_buf = Tensor.zeros(1, chunk_size, 4, self.config.dim, dtype=dtypes.bfloat16, device=dev).realize()
      h_tok = (ctypes.c_int32 * chunk_size)()
      h_pos = (ctypes.c_int32 * 4)()
      h_temp = (ctypes.c_float * 1)()
      h_out = (ctypes.c_int32 * 1)()
      pf_jit = TinyJit(self._forward_prefill_taps_graph)
      st = (pf_jit, tok_buf, temp_buf, out_buf, taps_buf, h_tok, h_pos, h_temp, h_out)
      self._pf_taps_states[chunk_size] = st
    return st

  def _ensure_verify_state(self, B_use:int, T_ver:int=8, reject:bool=False, bv:bool=False):
    import ctypes
    assert self._pos_buf is not None and self._spec_enabled
    mode = 2 if bv else (1 if reject else 0)
    key = (B_use, T_ver, mode)
    st = self._verify_states.get(key)
    if st is None:
      dev = self._pos_buf.device
      tok_buf = Tensor.zeros(B_use, T_ver, dtype=dtypes.int32, device=dev).realize()
      temp_buf = Tensor.zeros(B_use, dtype=dtypes.float32, device=dev).realize()
      out_elems = (B_use * T_ver * 20) if bv else (B_use * T_ver)
      out_buf = Tensor.zeros((out_elems,) if bv else (B_use, T_ver), dtype=dtypes.int32, device=dev).realize()
      taps_buf = Tensor.zeros(B_use, T_ver, 4, self.config.dim, dtype=dtypes.bfloat16, device=dev).realize()
      cand_depth = 7 if T_ver <= 8 else (T_ver - 1)
      need_cand = bool(reject or bv)
      cand_ids_buf = Tensor.zeros(B_use, cand_depth, 16, dtype=dtypes.int32, device=dev).realize() if need_cand else None
      cand_probs_buf = Tensor.zeros(B_use, cand_depth, 16, dtype=dtypes.float32, device=dev).realize() if need_cand else None
      h_tok = (ctypes.c_int32 * (B_use * T_ver))()
      h_pos = (ctypes.c_int32 * max(16, 4 + 2 * B_use))()
      h_temp = (ctypes.c_float * B_use)()
      h_out = (ctypes.c_int32 * out_elems)()
      @TinyJit
      def _jit_ver():
        res = self._forward_body(tok_buf, (0,), capture_taps=True, all_logits=True, taps_out_buf=taps_buf)
        assert isinstance(res, tuple)
        logits, taps = res
        if bv:
          assert cand_ids_buf is not None and cand_probs_buf is not None
          sampled = cuda_verify_bv_full_rows(
            logits, cand_ids_buf, cand_probs_buf, temp_buf, self._pos_buf,
            self.config.vocab_size, self.config.logit_softcap,
            out_buf=out_buf, seed_buf=self._seed_buf, cand_depth=cand_depth)
        elif reject:
          assert cand_ids_buf is not None and cand_probs_buf is not None
          sampled = cuda_verify_reject_sample(
            logits, tok_buf, cand_ids_buf, cand_probs_buf, temp_buf, self._pos_buf,
            self.config.vocab_size, self.config.logit_softcap,
            out_buf=out_buf, seed_buf=self._seed_buf, cand_depth=cand_depth)
        else:
          sampled = cuda_sample_logits(
            logits, temp_buf, self._pos_buf, self.config.vocab_size, self.config.logit_softcap,
            out_buf=out_buf, seed_buf=self._seed_buf, use_last_pos=False)
        Tensor.realize(sampled, taps)
      vgraph = GenericCUDAGraph(dev, _jit_ver)
      st = (vgraph, tok_buf, temp_buf, out_buf, taps_buf, cand_ids_buf, cand_probs_buf, h_tok, h_pos, h_temp, h_out)
      self._verify_states[key] = st
    return st

  def prepare_amd_batched(self, device:str) -> None:
    assert self.kv_cache == "fp8", f"AMD batched serving requires --kv_cache fp8, got {self.kv_cache!r}"
    self._amd_batched = True
    self._amd_device = device
    self._amd_lm_head_jit = None
    fused_any = False
    for b in self.blk:
      if hasattr(b, "ffn_gate") and hasattr(b, "ffn_up") and not hasattr(b, "ffn_down_exps"):
        if (f := _fuse_mxfp4_linears([b.ffn_gate, b.ffn_up], device)) is not None:
          b._amd_ffn_gate_up = f
          fused_any = True
      if type(b) is TransformerBlock and hasattr(b, "attn_q") and hasattr(b, "attn_k") and hasattr(b, "attn_v"):
        dims = (b.attn_q.out_features, b.attn_k.out_features, b.attn_v.out_features)
        if (f := _fuse_mxfp4_linears([b.attn_q, b.attn_k, b.attn_v], device)) is not None:
          b._amd_attn_qkv_dims = dims
          b._amd_attn_qkv = f
          fused_any = True
      if type(b) is GatedDeltaNetBlock and hasattr(b, "attn_qkv") and hasattr(b, "attn_gate"):
        qkv_dim = b.attn_qkv.out_features
        if (f := _fuse_mxfp4_linears([b.attn_qkv, b.attn_gate], device)) is not None:
          b._amd_gdn_qkv_dim = qkv_dim
          b._amd_gdn_qkv_gate = f
          fused_any = True
      if type(b) is GatedDeltaNetBlock and hasattr(b, "ssm_beta") and hasattr(b, "ssm_alpha"):
        beta_dim = b.ssm_beta.out_features
        if (f := _fuse_mxfp4_linears([b.ssm_beta, b.ssm_alpha], device)) is not None:
          b._amd_gdn_beta_dim = beta_dim
          b._amd_gdn_ba = f
          fused_any = True
    if fused_any:
      Device[device].synchronize()
      Device[device].allocator.free_cache()
    for b in self.blk:
      b._max_batch = self.max_batch
      b._kv_cache = self.kv_cache
    dummy = Tensor.zeros(1, 1, self.config.dim, dtype=dtypes.float32, device=device)
    to_realize: list[Tensor] = []
    for b in self.blk:
      b._init_state(dummy)
      if hasattr(b, "cache_kv"): to_realize.append(b.cache_kv)
      if hasattr(b, "freqs_cis"): to_realize.append(b.freqs_cis)
      if hasattr(b, "conv_state"): to_realize.append(b.conv_state)
      if hasattr(b, "recurrent_state"): to_realize.append(b.recurrent_state)
    if to_realize: Tensor.realize(*to_realize)
    self._snap_desc = None
    self._ensure_snap_desc()

  def _forward_amd_decode_logits(self, tok_cpu:Tensor, slot_cpu:Tensor, pos_cpu:Tensor, kvlen_cpu:Tensor, max_kv_len:UOp) -> Tensor:
    dev = self._amd_device
    assert dev is not None
    tok = tok_cpu.to(dev)
    slot_ids = slot_cpu.to(dev)
    positions = pos_cpu.to(dev)
    kv_lens = kvlen_cpu.to(dev)
    x = self.token_embd(tok)
    if hasattr(self, "token_embd_norm"): x = self.token_embd_norm(x)
    for blk in self.blk:
      x = blk.forward_amd_slots(x, slot_ids, positions, kv_lens, 0, 1, max_kv_len, None, None)
    return self.output(self.output_norm(x))[:, -1].float().to("CPU").contiguous()

  def _forward_amd_prefill_hidden(self, tok_cpu:Tensor, slot_cpu:Tensor, pos_cpu:Tensor, nt_cpu:Tensor,
                                  sp_uop:UOp, tv_uop:UOp, sid_uop:UOp) -> Tensor:
    dev = self._amd_device
    assert dev is not None
    tok = tok_cpu.to(dev)
    slot_ids = slot_cpu.to(dev)
    positions = pos_cpu.to(dev)
    t_valid_t = nt_cpu.to(dev)
    x = self.token_embd(tok)
    if hasattr(self, "token_embd_norm"): x = self.token_embd_norm(x)
    for blk in self.blk:
      x = blk.forward_amd_slots(x, slot_ids, positions, None, sp_uop, tv_uop, None, sid_uop, t_valid_t)
    t_last = (t_valid_t - 1).reshape(1)
    return x[:, t_last].float().contiguous()

  def _forward_amd_lm_head(self, x_last:Tensor) -> Tensor:
    return self.output(self.output_norm(x_last))[:, -1].float().to("CPU").contiguous()

  def _ensure_amd_decode_state(self, B:int):
    st = self._amd_decode_states.get(B)
    if st is None:
      tok_cpu = Tensor.zeros(B, 1, dtype=dtypes.int32, device="CPU").realize()
      slot_cpu = Tensor.zeros(B, dtype=dtypes.int32, device="CPU").realize()
      pos_cpu = Tensor.zeros(B, dtype=dtypes.int32, device="CPU").realize()
      kvlen_cpu = Tensor.zeros(B, dtype=dtypes.int32, device="CPU").realize()
      views = tuple(np.frombuffer(t.uop.buffer.as_memoryview(allow_zero_copy=True), dtype=np.int32)
                    for t in (tok_cpu, slot_cpu, pos_cpu, kvlen_cpu))
      jit_fn = TinyJit(self._forward_amd_decode_logits)
      st = (jit_fn, tok_cpu, slot_cpu, pos_cpu, kvlen_cpu, *views)
      self._amd_decode_states[B] = st
    return st

  def _ensure_amd_prefill_state(self, chunk_size:int):
    st = self._amd_prefill_states.get(chunk_size)
    if st is None:
      tok_cpu = Tensor.zeros(1, chunk_size, dtype=dtypes.int32, device="CPU").realize()
      slot_cpu = Tensor.zeros(1, dtype=dtypes.int32, device="CPU").realize()
      pos_cpu = Tensor.zeros(1, dtype=dtypes.int32, device="CPU").realize()
      nt_cpu = Tensor.zeros(1, dtype=dtypes.int32, device="CPU").realize()
      views = tuple(np.frombuffer(t.uop.buffer.as_memoryview(allow_zero_copy=True), dtype=np.int32)
                    for t in (tok_cpu, slot_cpu, pos_cpu, nt_cpu))
      jit_fn = TinyJit(self._forward_amd_prefill_hidden)
      st = (jit_fn, tok_cpu, slot_cpu, pos_cpu, nt_cpu, *views)
      self._amd_prefill_states[chunk_size] = st
    return st

  def _sample_from_logits_row(self, logits_row:np.ndarray, temperature:float, seed:int|None=None,
                              sampler:dict|None=None) -> int:
    if sampler is not None:
      return sample_token(logits_row, temperature=float(sampler.get("temperature", temperature)),
                          top_k=int(sampler.get("top_k", 0)), top_p=float(sampler.get("top_p", 1.0)),
                          min_p=float(sampler.get("min_p", 0.0)),
                          presence_penalty=float(sampler.get("presence_penalty", 0.0)),
                          seen_tokens=sampler.get("seen_tokens"), rng=sampler.get("rng"))
    rng = np.random.default_rng(seed) if seed is not None else None
    return sample_token(logits_row, temperature=float(temperature), rng=rng)

  def _amd_prefill_slot(self, tokens:list[int], start_pos:int, slot_id:int, temperature:float=1.0,
                        chunk_size:int|None=None, cut_points:list[int]|None=None,
                        on_cut:Callable[[int], None]|None=None, seed:int|None=None,
                        end_pos:int|None=None, sampler:dict|None=None) -> int:
    stop_pos = len(tokens) if end_pos is None else min(int(end_pos), len(tokens))
    assert 0 <= start_pos < stop_pos <= len(tokens)
    cs = min(int(chunk_size or self.prefill_chunk or getenv("AMD_PREFILL_CHUNK", 512)), self.max_context)
    cs = max(32, (cs // 32) * 32)
    cs_small = 64 if cs > 64 else 0
    cs_tiny = 32 if cs > 32 else 0
    cuts = sorted(c for c in set(cut_points or ()) if start_pos < c <= stop_pos)
    cut_idx = 0
    sp = start_pos
    last_x: Tensor | None = None
    v_sp = UOp.variable("amd_pf_sp", 0, self.max_context - 1)
    v_sid = UOp.variable("amd_pf_sid", 0, max(self.max_batch - 1, 1))
    while sp < stop_pos:
      next_stop = cuts[cut_idx] if cut_idx < len(cuts) else stop_pos
      rem = next_stop - sp
      if rem == 1 and next_stop == len(tokens):
        return self.decode_step_slots([slot_id], [tokens[sp]], [sp], [temperature],
                                      seeds=[seed] if seed is not None else None,
                                      samplers=[sampler] if sampler is not None else None)[0]
      if rem == 1:
        _ = self.decode_step_slots([slot_id], [tokens[sp]], [sp], [0.0])
        sp += 1
      else:
        if cs_tiny > 0 and rem <= cs_tiny: cs_use = cs_tiny
        elif cs_small > 0 and rem <= cs_small: cs_use = cs_small
        else: cs_use = cs
        nt = min(cs_use, rem)
        jit_fn, tok_cpu, slot_cpu, pos_cpu, nt_cpu, v_tok, v_slot, v_pos, v_nt = self._ensure_amd_prefill_state(cs_use)
        v_tok[:nt] = tokens[sp : sp + nt]
        if nt < cs_use: v_tok[nt:] = 0
        v_slot[0] = int(slot_id)
        v_pos[0] = int(sp)
        v_nt[0] = int(nt)
        v_tv = UOp.variable(f"amd_pf_nt_{cs_use}", 1, cs_use).bind(nt)
        last_x = jit_fn(tok_cpu, slot_cpu, pos_cpu, nt_cpu, v_sp.bind(sp), v_tv, v_sid.bind(slot_id)).realize()
        assert self._amd_device is not None
        Device[self._amd_device].synchronize()
        sp += nt
      if cut_idx < len(cuts) and sp == cuts[cut_idx]:
        if on_cut is not None and sp < len(tokens): on_cut(sp)
        cut_idx += 1
    if stop_pos < len(tokens): return -1
    assert last_x is not None
    if self._amd_lm_head_jit is None: self._amd_lm_head_jit = TinyJit(self._forward_amd_lm_head)
    last_logits_t = self._amd_lm_head_jit(last_x).realize()
    assert self._amd_device is not None
    Device[self._amd_device].synchronize()
    logits_np = np.frombuffer(last_logits_t.uop.buffer.as_memoryview(allow_zero_copy=True), dtype=np.float32)
    return self._sample_from_logits_row(logits_np, temperature, seed=seed, sampler=sampler)

  def _amd_decode_step_slots(self, slot_ids:list[int], tok_vals:list[int], positions:list[int], temps:list[float],
                             seeds:list[int]|None=None, samplers:list[dict]|None=None) -> list[int]:
    B_use = len(slot_ids)
    assert 1 <= B_use <= self.max_batch
    jit_fn, tok_cpu, slot_cpu, pos_cpu, kvlen_cpu, v_tok, v_slot, v_pos, v_kvl = self._ensure_amd_decode_state(B_use)
    for bi in range(B_use):
      v_tok[bi] = int(tok_vals[bi])
      v_slot[bi] = int(slot_ids[bi])
      v_pos[bi] = int(positions[bi])
      v_kvl[bi] = int(positions[bi]) + 1
    max_kv = max(int(p) for p in positions) + 1
    v_mkvl = UOp.variable("amd_dec_max_kv", 1, self.max_context).bind(max_kv)
    logits_t = jit_fn(tok_cpu, slot_cpu, pos_cpu, kvlen_cpu, v_mkvl).realize()
    assert self._amd_device is not None
    Device[self._amd_device].synchronize()
    logits_np = np.frombuffer(logits_t.uop.buffer.as_memoryview(allow_zero_copy=True), dtype=np.float32).reshape(B_use, -1)
    out: list[int] = []
    for bi in range(B_use):
      sd = seeds[bi] if (seeds is not None and bi < len(seeds)) else None
      smp = samplers[bi] if (samplers is not None and bi < len(samplers)) else None
      out.append(self._sample_from_logits_row(logits_np[bi], float(temps[bi]), seed=sd, sampler=smp))
    return out

  def prefill_slot(self, tokens:list[int], start_pos:int, slot_id:int, temperature:float=1.0, chunk_size:int|None=None,
                   cut_points:list[int]|None=None, on_cut:Callable[[int], None]|None=None,
                   on_taps:Callable[[Tensor, int, int], None]|None=None, seed:int|None=None,
                   end_pos:int|None=None, sampler:dict|None=None) -> int:
    if getattr(self, "_amd_batched", False):
      return self._amd_prefill_slot(tokens, start_pos, slot_id, temperature=temperature, chunk_size=chunk_size,
                                    cut_points=cut_points, on_cut=on_cut, seed=seed, end_pos=end_pos, sampler=sampler)
    import ctypes
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check
    stop_pos = len(tokens) if end_pos is None else min(int(end_pos), len(tokens))
    assert self._pos_buf is not None and 0 <= start_pos < stop_pos <= len(tokens)
    self._write_seeds([slot_id], [seed] if seed is not None else None)
    cs = chunk_size or getenv("CUDA_PREFILL_CHUNK", 1024)
    cs_small = getenv("CUDA_PREFILL_CHUNK_SMALL", 256)
    cs_tiny = getenv("CUDA_PREFILL_CHUNK_TINY", 64)
    cuts = sorted(c for c in set(cut_points or ()) if start_pos < c <= stop_pos)
    cut_idx = 0
    tap_start_pos = max(0, len(tokens) - 2048)
    dev = Device[self._pos_buf.device]
    stream = dev.streams[0]
    sp = start_pos
    last_out_buf, last_h_out = None, None
    while sp < stop_pos:
      next_stop = cuts[cut_idx] if cut_idx < len(cuts) else stop_pos
      rem = next_stop - sp
      want_taps_rem1 = (on_taps is not None and sp >= tap_start_pos)
      if rem == 1 and not want_taps_rem1 and next_stop == len(tokens):
        return self.decode_step_slots([slot_id], [tokens[sp]], [sp], [temperature])[0]
      if rem == 1 and not want_taps_rem1:
        _ = self.decode_step_slots([slot_id], [tokens[sp]], [sp], [0.0])
        sp += 1
      else:
        if 0 < cs_tiny < cs_small and cs_tiny < cs and rem <= cs_tiny: cs_use = cs_tiny
        elif 0 < cs_small < cs and rem <= cs_small: cs_use = cs_small
        else: cs_use = cs
        nt = min(cs_use, rem)
        want_taps = (on_taps is not None and (sp + nt) > tap_start_pos)
        if want_taps:
          pf_jit, tok_buf, temp_buf, out_buf, taps_buf, h_tok, h_pos, h_temp, h_out = self._ensure_pf_taps_bufs(cs_use)
        else:
          pf_jit, tok_buf, temp_buf, out_buf, h_tok, h_pos, h_temp, h_out = self._ensure_pf_bufs(cs_use)
          taps_buf = None
        check(cuda.cuCtxSetCurrent(dev.context))
        for i in range(nt): h_tok[i] = int(tokens[sp + i])
        if nt < cs_use: ctypes.memset(ctypes.addressof(h_tok) + nt * 4, 0, (cs_use - nt) * 4)
        h_pos[0], h_pos[1], h_pos[2], h_pos[3] = int(sp), int(nt), self._rng_step, int(slot_id)
        self._rng_step = (self._rng_step + 1) & 0x7fffffff
        h_temp[0] = float(temperature)
        check(cuda.cuMemcpyHtoDAsync_v2(tok_buf.uop.buffer._buf, ctypes.addressof(h_tok), cs_use * 4, stream))
        check(cuda.cuMemcpyHtoDAsync_v2(self._pos_buf.uop.buffer._buf, ctypes.addressof(h_pos), 16, stream))
        check(cuda.cuMemcpyHtoDAsync_v2(temp_buf.uop.buffer._buf, ctypes.addressof(h_temp), 4, stream))
        if want_taps:
          assert taps_buf is not None and on_taps is not None
          pf_jit(tok_buf, temp_buf, self._pos_buf, out_buf, taps_buf)
          on_taps(taps_buf, sp, nt)
        else:
          pf_jit(tok_buf, temp_buf, self._pos_buf, out_buf)
        last_out_buf, last_h_out = out_buf, h_out
        sp += nt
      if cut_idx < len(cuts) and sp == cuts[cut_idx]:
        if on_cut is not None and sp < len(tokens): on_cut(sp)
        cut_idx += 1
    if stop_pos < len(tokens):
      check(cuda.cuCtxSetCurrent(dev.context))
      check(cuda.cuStreamSynchronize(stream))
      return -1
    assert last_out_buf is not None and last_h_out is not None
    check(cuda.cuCtxSetCurrent(dev.context))
    check(cuda.cuMemcpyDtoHAsync_v2(ctypes.addressof(last_h_out), last_out_buf.uop.buffer._buf, 4, stream))
    check(cuda.cuStreamSynchronize(stream))
    return int(last_h_out[0])

  def decode_step_slots(self, slot_ids:list[int], tok_vals:list[int], positions:list[int], temps:list[float],
                        seeds:list[int]|None=None, samplers:list[dict]|None=None) -> list[int]:
    if getattr(self, "_amd_batched", False):
      return self._amd_decode_step_slots(slot_ids, tok_vals, positions, temps, seeds=seeds, samplers=samplers)
    assert self._pos_buf is not None and 1 <= len(slot_ids) <= self.max_batch
    self._write_seeds(slot_ids, seeds)
    B_use = len(slot_ids)
    runner = self._cuda_graphs.get(B_use)
    if runner is None: runner = self._cuda_graphs[B_use] = CUDAGraphRunner(self._pos_buf.device, B_use, pos_buf=self._pos_buf)
    jit_fn = self._rollout_graph_jits.setdefault(B_use, TinyJit(self._forward_graph))
    if B_use == 1:
      return runner.run(jit_fn, [int(tok_vals[0])], int(positions[0]), float(temps[0]), slot_id=int(slot_ids[0]))
    return runner.run(jit_fn, [int(v) for v in tok_vals], [int(p) for p in positions], [float(t) for t in temps],
                      slot_ids=[int(s) for s in slot_ids])

  def verify_step_slots(self, slot_ids:list[int], tok_blocks:list[list[int]], positions:list[int], temps:list[float],
                        seeds:list[int]|None=None, t_ver:int=8,
                        cand_ids_src:Tensor|None=None, cand_probs_src:Tensor|None=None,
                        bv:bool=False) -> tuple[list[list[int]], Tensor]:
    import ctypes
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check
    assert self._pos_buf is not None and self._spec_enabled and 1 <= len(slot_ids) <= self.max_batch
    self._write_seeds(slot_ids, seeds)
    B_use = len(slot_ids)
    T_ver = int(t_ver)
    assert T_ver in (2, 4, 8, 12, 16)
    has_cand = (cand_ids_src is not None and cand_probs_src is not None)
    use_bv = bool(bv and has_cand)
    use_reject = bool((not use_bv) and has_cand)
    cand_depth = 7 if T_ver <= 8 else (T_ver - 1)
    vgraph, tok_buf, temp_buf, out_buf, taps_buf, cand_ids_buf, cand_probs_buf, h_tok, h_pos, h_temp, h_out = self._ensure_verify_state(
      B_use, T_ver, reject=use_reject, bv=use_bv)
    dev = Device[self._pos_buf.device]
    stream = dev.streams[0]
    check(cuda.cuCtxSetCurrent(dev.context))
    if B_use == 1:
      blk = tok_blocks[0]
      assert len(blk) == T_ver
      for t_i in range(T_ver): h_tok[t_i] = int(blk[t_i])
      h_pos[0], h_pos[1], h_pos[2], h_pos[3] = int(positions[0]), T_ver, self._rng_step, int(slot_ids[0])
      h_temp[0] = float(temps[0])
      pos_nbytes = 16
    else:
      h_pos[0], h_pos[1], h_pos[2], h_pos[3] = 0, T_ver, self._rng_step, 2
      for bi, (s, blk, p, tp) in enumerate(zip(slot_ids, tok_blocks, positions, temps)):
        assert len(blk) == T_ver
        for t_i in range(T_ver): h_tok[bi * T_ver + t_i] = int(blk[t_i])
        h_pos[4 + bi] = int(p)
        h_pos[4 + B_use + bi] = int(s)
        h_temp[bi] = float(tp)
      pos_nbytes = (4 + 2 * B_use) * 4
    self._rng_step = (self._rng_step + 1) & 0x7fffffff
    check(cuda.cuMemcpyHtoDAsync_v2(tok_buf.uop.buffer._buf, ctypes.addressof(h_tok), B_use * T_ver * 4, stream))
    check(cuda.cuMemcpyHtoDAsync_v2(self._pos_buf.uop.buffer._buf, ctypes.addressof(h_pos), pos_nbytes, stream))
    check(cuda.cuMemcpyHtoDAsync_v2(temp_buf.uop.buffer._buf, ctypes.addressof(h_temp), B_use * 4, stream))
    if use_reject or use_bv:
      assert cand_ids_buf is not None and cand_probs_buf is not None and cand_ids_src is not None and cand_probs_src is not None
      nbytes_c = B_use * cand_depth * 16 * 4
      check(cuda.cuMemcpyDtoDAsync_v2(cand_ids_buf.uop.buffer._buf, cand_ids_src.uop.buffer._buf, nbytes_c, stream))
      check(cuda.cuMemcpyDtoDAsync_v2(cand_probs_buf.uop.buffer._buf, cand_probs_src.uop.buffer._buf, nbytes_c, stream))
    vgraph.run()
    stride_out = (T_ver * 20) if use_bv else T_ver
    check(cuda.cuMemcpyDtoHAsync_v2(ctypes.addressof(h_out), out_buf.uop.buffer._buf, B_use * stride_out * 4, stream))
    check(cuda.cuStreamSynchronize(stream))
    return [[int(h_out[bi * stride_out + k]) for k in range(stride_out)] for bi in range(B_use)], taps_buf

  def warmup_batched(self, chunk_size:int|None=None):
    if getattr(self, "_amd_batched", False):
      cs = min(int(chunk_size or self.prefill_chunk or getenv("AMD_PREFILL_CHUNK", 512)), self.max_context)
      cs = max(32, (cs // 32) * 32)
      for n_len in sorted({l for l in (min(cs, 65), 33, 2) if l <= cs}, reverse=True):
        for _ in range(2): self.prefill_slot([0] * n_len, 0, 0, temperature=0.0, chunk_size=cs)
      for b_sz in range(1, self.max_batch + 1):
        bs = list(range(b_sz))
        for _ in range(2): self.decode_step_slots(bs, [0] * b_sz, [0] * b_sz, [0.0] * b_sz)
      swa = self.alloc_swa_checkpoint()
      kv = self.alloc_full_kv_block() if self.full_kv_block_bytes > 0 else None
      for _ in range(2):
        self.save_checkpoint(0, swa, [(0, 1, kv)] if kv is not None else [], swa_pos=1)
        self.restore_checkpoint(0, swa, [(0, 1, kv)] if kv is not None else [], swa_pos=1)
      return
    cs = chunk_size or getenv("CUDA_PREFILL_CHUNK", 1024)
    cs_small = getenv("CUDA_PREFILL_CHUNK_SMALL", 256)
    cs_tiny = getenv("CUDA_PREFILL_CHUNK_TINY", 64)
    # 3 large-chunk prefill calls capture cs JIT and allocate max_batch KV/conv states
    large_len = (cs_small + 2) if (0 < cs_small < cs) else 2
    for _ in range(3): self.prefill_slot([0] * large_len, 0, 0, temperature=0.0, chunk_size=cs)
    # 3 small-chunk prefill calls capture cs_small JIT for medium turns & tails
    if 0 < cs_small < cs:
      small_len = (cs_tiny + 2) if (0 < cs_tiny < cs_small) else 2
      for _ in range(3): self.prefill_slot([0] * small_len, 0, 0, temperature=0.0, chunk_size=cs)
    # 3 tiny-chunk prefill calls capture cs_tiny JIT for fast tool responses (<=64 tok)
    if 0 < cs_tiny < cs_small and cs_tiny < cs:
      for _ in range(3): self.prefill_slot([0, 0], 0, 0, temperature=0.0, chunk_size=cs)
    # 3 B=1 decode calls capture B=1 CUDA Graph
    for _ in range(3): self.decode_step_slots([0], [0], [0], [0.0])
    # 3 decode calls per B in 2..max_batch capture native B=2,3,4 CUDA Graphs
    for b_sz in range(2, self.max_batch + 1):
      bs = list(range(b_sz))
      for _ in range(3): self.decode_step_slots(bs, [0] * b_sz, [0] * b_sz, [1.0] * b_sz)

  def __call__(self, tokens:Tensor, start_pos:StartPos, temperature:Tensor) -> Tensor:
    assert len(start_pos) in (1, tokens.shape[0]), "expected one shared position or one position per batch row"
    if self._position_count is None: self._position_count = len(start_pos)
    assert len(start_pos) == self._position_count, "position count is fixed for this model"
    if self._pos_buf is not None and len(start_pos) == 1:
      pos_int = start_pos[0] if isinstance(start_pos[0], int) else int(start_pos[0].arg.val)
      is_decode = isinstance(tokens.shape[1], int) and tokens.shape[1] == 1
      if is_decode and getenv("CUDA_GRAPH", 1):
        B = int(tokens.shape[0])
        runner = self._cuda_graphs.get(B)
        if runner is None:
          runner = self._cuda_graphs[B] = CUDAGraphRunner(self._pos_buf.device, B, pos_buf=self._pos_buf)
        tok_vals = getattr(tokens, "_host_toks", None)
        if tok_vals is None: tok_vals = [int(v) for v in tokens.flatten().tolist()]
        temp_val = getattr(temperature, "_host_val", None)
        if temp_val is None:
          temp_val = float(temperature.item())
          temperature._host_val = temp_val
        jit_fn = self._rollout_graph_jits.setdefault(B, TinyJit(self._forward_graph))
        next_toks = runner.run(jit_fn, tok_vals, pos_int, temp_val)
        runner.out_buf._host_toks = next_toks
        return runner.out_buf
      n_tok_int = int(tokens.shape[1]) if isinstance(tokens.shape[1], int) else int(tokens.shape[1].arg.val)
      cuda_write_i32_buf(self._pos_buf, (pos_int, n_tok_int, self._rng_step, 0))
      self._rng_step = (self._rng_step + 1) & 0x7fffffff
    positions = tuple(UOp.variable(f"start_pos_{b}", 0, self.max_context-1).bind(p) if isinstance(p, int) else p for b, p in enumerate(start_pos))
    return (self.prefill_jit if resolve(tokens.shape[1] != 1) else self.rollout_jit)(tokens.contiguous(), temperature, *positions)

  def call_logits(self, tokens:Tensor, start_pos:StartPos) -> Tensor:
    assert len(start_pos) in (1, tokens.shape[0]), "expected one shared position or one position per batch row"
    if self._position_count is None: self._position_count = len(start_pos)
    assert len(start_pos) == self._position_count, "position count is fixed for this model"
    positions = tuple(UOp.variable(f"start_pos_{b}", 0, self.max_context-1).bind(p) if isinstance(p, int) else p for b, p in enumerate(start_pos))
    return (self.prefill_logits_jit if resolve(tokens.shape[1] != 1) else self.rollout_logits_jit)(tokens.contiguous(), *positions)

  @staticmethod
  def from_gguf(gguf:Tensor|str|pathlib.Path, max_context:int|None=None,
                realize=bool(getenv("REALIZE", 0)), shard:int=1, max_batch:int=1, kv_cache:str="fp16",
                lora:str|pathlib.Path|None=None) -> tuple[Transformer, dict]:
    # TODO: remove the need for copy to default device
    kv, entries = gguf_parse(gguf.to(None).realize() if isinstance(gguf, Tensor) else gguf)
    arch = kv['general.architecture']
    # kimi-k31 is kimi-k3 plus dsa indexers
    if arch == 'kimi-k31': arch, kv = 'kimi-k3', {k.replace('kimi-k31.', 'kimi-k3.', 1): v for k, v in kv.items()}
    kda, mla_nope = arch in ('kimi-linear', 'glm5-next', 'kimi-k3', 'bailingmoe3'), arch in ('kimi-linear', 'glm5-next', 'kimi-k3')
    ple_entry = entries.pop('per_layer_token_embd.weight', None)
    if arch == 'bailingmoe3': entries = {k.replace('ssm_f_a', 'ssm_f').replace('ssm_g_a', 'ssm_g'):v for k,v in entries.items()}
    n_heads, n_kv_heads = kv[f'{arch}.attention.head_count'], kv[f'{arch}.attention.head_count_kv']
    assert shard >= 1, f"shard must be at least 1, got {shard}"
    if shard > 1 and f'{arch}.attention.relative_length' in kv: raise NotImplementedError("tensor parallel is not supported for relative attention")
    shard_map, repeats = {}, {}
    if shard > 1:
      if not kv.get(f'{arch}.attention.kv_lora_rank') and n_kv_heads < shard and shard % n_kv_heads == 0:
        # too few KV heads to split: repeat each one so every device holds one
        repeats = {k: shard // n_kv_heads for k in entries if k.split('.', 2)[-1] in ('attn_k.weight', 'attn_v.weight', 'attn_k.bias', 'attn_v.bias')}
        n_kv_heads = shard
      heads = n_heads if kv.get(f'{arch}.attention.kv_lora_rank') else n_kv_heads
      assert heads % shard == 0, f"tensor parallel needs the attention heads to split over {shard} devices"
      # shard MLA heads and routed experts while replicating latent projections, KV cache and shared experts
      rules = {**{w: 0 for w in ('token_embd.weight', 'output.weight', 'attn_q.weight', 'attn_k.weight', 'attn_v.weight', 'ffn_gate.weight',
        'ffn_up.weight', 'attn_q_b.weight', 'attn_k_b.weight', 'attn_v_b.weight', 'attn_output_a.weight')}, 'ffn_down_exps.weight':2,
        **{w: 1 for w in ('attn_output.weight', 'ffn_down.weight', 'ffn_gate_exps.weight', 'ffn_up_exps.weight', 'attn_output_b.weight')}}
      if kda: rules.update({w: 0 for w in ('ssm_conv1d_q.weight', 'ssm_conv1d_k.weight', 'ssm_f.weight',
        'ssm_conv1d_v.weight', 'ssm_dt.bias', 'ssm_a', 'ssm_beta.weight', 'ssm_f_b.weight', 'ssm_g.weight', 'ssm_g_b.weight', 'attn_gate.weight')})
      shard_map = {name: rules[k] for name in entries if (k:=re.sub(r"^blk\.\d+\.", "", name)) in rules}
    devices = tuple(Device.canonicalize(f'{Device.DEFAULT}:{i}') for i in range(shard))
    ep = any(shape[-1] % (shard*_GGML_QUANT.get(typ, (1,))[0]) for k,(_,shape,typ) in entries.items() if k.endswith('ffn_down_exps.weight'))
    ep_axis = 0 if _amd_target(devices) is not None else None
    state_dict = gguf_shard(entries, devices, {k: v for k, v in ((k, ep_axis if ep and '_exps.' in k else v) for k, v in shard_map.items())
                                               if v is not None}, repeats)

    # all float state items should be float16, not float32
    state_dict = {k:v.cast('float16') if getenv("HALF", 1) and dtypes.is_float(v.dtype) and not k.endswith('.scale') else v
                  for k,v in state_dict.items()}

    # some models like Llama 3.2 don't have an output.weight, they just tie to the token_embd.weight
    if 'output.weight' not in state_dict: state_dict['output.weight'] = state_dict['token_embd.weight']

    hc = HCConfig(kv[f'{arch}.hyper_connection.count'], kv.get(f'{arch}.hyper_connection.sinkhorn_iterations', 0),
                  kv.get(f'{arch}.hyper_connection.epsilon', 0.0),
                  kv.get(f'{arch}.hyper_connection.low_rank', 0),
                  'output_hc_fn.weight' in state_dict, arch == 'deepseek41') if f'{arch}.hyper_connection.count' in kv else None
    if hc is not None: state_dict = {re.sub(r'(hc_attn|hc_ffn|output_hc|\.ple)_', r'\1.', k):v for k,v in state_dict.items()}
    state_dict = {k.replace('.engram_', '.ple.'):v for k,v in state_dict.items()}

    kpool = kv.get(f'{arch}.attention.indexer.block_size' if arch == 'minimax-m3' else f'{arch}.attention.indexer.kpool',
                   1 if f'{arch}.attention.indexer.top_k' in kv else None)
    if arch == 'qwen4exp': kpool = max(kv[f'{arch}.attention.compress_ratios'])
    indexer = IndexerConfig(kv[f'{arch}.attention.indexer.head_count'], kv[f'{arch}.attention.indexer.key_length'],
                            kv[f'{arch}.attention.indexer.top_k'], kpool,
                            kv.get(f'{arch}.attention.layer_norm_epsilon') or kv[f'{arch}.attention.layer_norm_rms_epsilon']) if kpool else None
    if indexer is not None: state_dict = {k.replace('.indexer_compressor_', '.indexer.compressor_'):v for k,v in state_dict.items()}
    if arch.startswith('deepseek4'):
      state_dict = {k.replace('compressor_', 'compressor.').replace('.indexer.attn_k.', '.indexer.compressor.kv.')
                     .replace('.indexer.k_norm.', '.indexer.compressor.norm.'):v for k,v in state_dict.items()}
    if arch == 'glm-dsa': indexer = replace(unwrap(indexer), rope_dim=kv[f'{arch}.rope.dimension_count'], norm_eps=1e-6)
    if arch.startswith('deepseek4'): indexer = replace(unwrap(indexer), rope_dim=kv[f'{arch}.rope.dimension_count'])
    if arch in ('minimax-m3', 'qwen4exp'):
      indexer = replace(unwrap(indexer), rope_dim=kv[f'{arch}.rope.dimension_count'], rope_interleave=False, msa=arch == 'minimax-m3',
                        qsa=arch == 'qwen4exp', top_k=kv[f'{arch}.attention.indexer.top_k'] * kv.get(f'{arch}.attention.indexer.block_size', 1))
      state_dict = {k.replace('.indexer.q_proj', '.indexer.attn_q_b').replace('.indexer.k_proj', '.indexer.attn_k'):v for k,v in state_dict.items()}

    max_context = min(max_context, kv[f'{arch}.context_length']) if max_context is not None else kv[f'{arch}.context_length']

    num_blocks = kv[f'{arch}.block_count'] - kv.get(f'{arch}.nextn_predict_layers', 0)
    ssm, candidates = None, None
    ssm_layers: tuple[bool, ...] = ()
    if f'{arch}.attention.indexer.candidate_source_layer' in kv:
      candidates = IndexerCandsConfig(**{k: kv[f'{arch}.attention.indexer.candidate_{k}'] for k in ('source_layer', 'top_k_blocks', 'block_size')})
    if arch in ('qwen35', 'qwen35moe', 'qwen4exp'):
      ssm = SSMConfig(**{k: kv[f'{arch}.ssm.{k}'] for k in ('conv_kernel','state_size','group_count','time_step_rank','inner_size')},
                      silu_gate=arch != 'qwen4exp')
      ssm_layers = tuple((i+1) % kv[f'{arch}.full_attention_interval'] != 0 for i in range(num_blocks))
    elif kda:
      ssm_layers = tuple(x == 0 for x in n_kv_heads)[:num_blocks]
      n_kv_heads = max(n_kv_heads)
      ssm = SSMConfig(kv[f'{arch}.ssm.conv_kernel'], kv[f'{arch}.kda.head_dim'], n_heads, n_heads, n_heads*kv[f'{arch}.kda.head_dim'], kda=True,
                      gate_lower_bound=kv.get(f'{arch}.kda.gate_lower_bound'), full_rank=(arch in ('kimi-k3', 'bailingmoe3'), arch == 'bailingmoe3'))
      for i, is_ssm in enumerate(ssm_layers):
        if not is_ssm: continue
        state_dict[f"blk.{i}.ssm_a"] = state_dict[f"blk.{i}.ssm_a"].reshape(n_heads, 1)
        state_dict[f"blk.{i}.ssm_out.weight"] = state_dict.pop(f"blk.{i}.attn_output.weight")
    if arch in ('qwen35', 'qwen35moe', 'glm4moe', 'gpt-oss'):
      state_dict = {k.replace('post_attention_norm', 'ffn_norm'):v for k,v in state_dict.items()}
    if arch == 'inkling2_loop':
      assert len(set(n_heads)) == len(set(n_kv_heads)) == 1, "head counts that change per layer are not supported"
      n_heads, n_kv_heads = n_heads[0], n_kv_heads[0]
      state_dict = {re.sub(r'loop_(q|k|v|ffn)_ctrl_(\w+)', r'loop_ctrl.\2.\1', k).replace('loop_msg_query', 'loop_ctrl.msg_query')
                    .replace('_res_query', '_res_score'):v for k,v in state_dict.items()}
      # unused: blk.0's attention mixes one stream, the model has no weight for it
      state_dict['blk.0.attn_res_score.weight'] = Tensor.zeros(kv[f'{arch}.embedding_length'])

    swa = kv.get(f'{arch}.attention.sliding_window_pattern', 2 if arch == 'gpt-oss' else 0)
    swa_layers = tuple(swa) if isinstance(swa, list) else tuple((i+1) % swa != 0 for i in range(num_blocks)) if swa else ()
    kv_lora_rank = kv.get(f'{arch}.attention.kv_lora_rank', 0)
    head_dim = kv.get(f'{arch}.attention.key_length_mla', kv.get(f'{arch}.attention.key_length', kv[f'{arch}.embedding_length'] // n_heads))
    rope_dim, log_mul = kv.get(f'{arch}.rope.dimension_count', head_dim), kv.get(f'{arch}.rope.scaling.yarn_log_multiplier', 0.0)
    mscale = log_mul * math.log(kv.get(f'{arch}.rope.scaling.factor', 1.0)) + 1.0 if kv_lora_rank or arch.startswith('deepseek') else None
    yarn = YaRNConfig(factor=kv[f'{arch}.rope.scaling.factor'],
                      orig_ctx_len=kv.get(f'{arch}.rope.scaling.original_context_length', kv[f'{arch}.context_length']),
                      beta_fast=kv.get(f'{arch}.rope.scaling.yarn_beta_fast', 32.0), mscale=mscale,
                      beta_slow=kv.get(f'{arch}.rope.scaling.yarn_beta_slow', 1.0)) if kv.get(f'{arch}.rope.scaling.type') == 'yarn' else None

    # Keep packed GGUF Q/K weights intact with interleaved RoPE when no norm/bias precedes RoPE; otherwise permute weights.
    rope_interleave = arch == 'bailingmoe3' or (not kda and 'blk.0.attn_q.bias' not in state_dict and 'blk.0.attn_q_norm.weight' not in state_dict
                                                and ((arch == 'llama' and rope_dim == head_dim) or kv_lora_rank > 0))
    for name in (() if rope_interleave else state_dict):
      if kda or '.indexer.' in name: continue
      if ('attn_q.weight' in name or 'attn_q_b.weight' in name) and (arch == 'llama' or kv_lora_rank):
        state_dict[name] = permute_rope(state_dict[name], n_heads, rope_dim)
      elif arch == 'llama' and 'attn_k.weight' in name:
        state_dict[name] = permute_rope(state_dict[name], n_kv_heads, state_dict[name].shape[0]//n_kv_heads)
      elif kv_lora_rank and 'attn_kv_a_mqa.weight' in name:
        state_dict[name] = permute_rope(state_dict[name], 1, state_dict[name].shape[0]-kv_lora_rank)
    swiglu_oai = arch in ('gpt-oss', 'minimax-m3')
    config = TransformerConfig(
      num_blocks=num_blocks, dim=kv[f'{arch}.embedding_length'],
      hidden_dim=kv.get(f'{arch}.expert_feed_forward_length', kv.get(f'{arch}.feed_forward_length', 0)),
      n_heads=n_heads, n_kv_heads=n_kv_heads, norm_eps=kv[f'{arch}.attention.layer_norm_rms_epsilon'],
      vocab_size=len(kv['tokenizer.ggml.tokens']),
      head_dim=head_dim,
      rope_theta=kv.get(f'{arch}.rope.freq_base', 10000.0), rope_dim=rope_dim, yarn=yarn,
      v_head_dim=kv.get(f'{arch}.attention.value_length_mla', kv.get(f'{arch}.attention.value_length', head_dim)),
      max_context=max_context,
      qk_norm=int(state_dict['blk.0.attn_q_norm.weight'].shape[0]) if 'blk.0.attn_q_norm.weight' in state_dict else 0,
      num_experts=kv.get(f'{arch}.expert_count', 0), num_experts_per_tok=kv.get(f'{arch}.expert_used_count', 0),
      norm_topk_prob=kv.get(f'{arch}.expert_weights_norm', arch in ('qwen3moe', 'qwen35moe', 'kimi-linear', 'qwen4exp', 'inkling2_loop')),
      expert_gating_func=ExpertGating(kv.get(f'{arch}.expert_gating_func',
        ExpertGating.SOFTMAX_WEIGHT if arch == 'gpt-oss' else ExpertGating.SIGMOID if arch == 'inkling2_loop' else ExpertGating.SOFTMAX)),
      expert_group_count=kv.get(f'{arch}.expert_group_count', 0), expert_group_used=kv.get(f'{arch}.expert_group_used_count', 0),
      kv_lora_rank=kv_lora_rank, q_lora_rank=kv.get(f'{arch}.attention.q_lora_rank', 0),
      leading_dense_blocks=kv.get(f'{arch}.leading_dense_block_count', 0),
      shared_expert_dim=kv.get(
        f'{arch}.expert_shared_feed_forward_length',
        kv.get(f'{arch}.expert_shared_count', 0) * kv.get(f'{arch}.expert_feed_forward_length', 0)),
      shared_expert_gate=f"blk.{kv.get(f'{arch}.leading_dense_block_count', 0)}.ffn_gate_inp_shexp.weight" in state_dict,
      dense_hidden_dim=kv.get(f'{arch}.feed_forward_length', 0) if kv.get(f'{arch}.leading_dense_block_count', 0) else 0,
      routed_scaling_factor=kv.get(f'{arch}.expert_weights_scale', 1.0), attn_output_gate=arch in ('qwen35', 'qwen35moe', 'kimi-k3', 'qwen4exp'),
      ssm=ssm, ssm_layers=ssm_layers, attn_head_gate=arch == 'bailingmoe3', rope_interleave=rope_interleave, mla_nope=mla_nope,
      qkv_bias='blk.0.attn_q.bias' in state_dict,
      expert_bias=f"blk.{kv.get(f'{arch}.leading_dense_block_count', 0) + kv.get(f'{arch}.hash_layer_count', 0)}.exp_probs_b.bias" in state_dict,
      expert_proj_bias='blk.0.ffn_gate_exps.bias' in state_dict, attn_output_bias='blk.0.attn_output.bias' in state_dict,
      swiglu_alpha=1.702 if swiglu_oai else 1.0, swiglu_limit=7.0 if swiglu_oai else kv.get(f'{arch}.swiglu_clamp_exp', [None])[0],
      swiglu_up_bias=1.0 if swiglu_oai else 0.0, attn_sinks='blk.0.attn_sinks.weight' in state_dict,
      sliding_window=kv.get(f'{arch}.attention.sliding_window', 0), sliding_window_layers=swa_layers, hc=hc, indexer=indexer,
      # without indexer.types, GLM-5.2+ (1M context) runs the indexer on blocks 0-2 and every 4th after (6, 10, ..), GLM-5/5.1 on all
      indexer_shared=tuple(not full for full in kv[f'{arch}.attention.indexer.types']) if f'{arch}.attention.indexer.types' in kv else
        tuple(i > 2 and i % 4 != 2 for i in range(num_blocks)) if arch == 'glm-dsa' and kv[f'{arch}.context_length'] >= 1048576 else
        tuple(f'blk.{i}.indexer.attn_q_b.weight' not in state_dict for i in range(num_blocks)) if arch.startswith('deepseek4') else (),
      ple=PLEConfig(tuple(kv[f'{arch}.ple.layers']), ple_entry[1][1], tuple(kv[f'{arch}.ple.layer_multipliers']),
                    tuple(kv[f'{arch}.ple.head_vocab_sizes']), kv.get(f'{arch}.ple.eos_token_id', kv.get(f'{arch}.engram.pad_token_id', 0)),
                    kv.get(f'{arch}.ple.conv_kernel', 0), tuple(kv.get(f'{arch}.engram.token_map', ())),
                    cut_at_pad=f'{arch}.ple.eos_token_id' in kv) if ple_entry else None,
      expert_latent_dim=kv.get(f'{arch}.expert_latent_length', 0), attn_res_block_size=kv.get(f'{arch}.attn_res.block_size', 0),
      situ=(kv[f'{arch}.activation.situ_beta'], kv[f'{arch}.activation.situ_linear_beta']) if f'{arch}.activation.situ_beta' in kv else None,
      compress_ratios=tuple(kv[f'{arch}.attention.compress_ratios'][:num_blocks]) if arch.startswith('deepseek4') else (),
      kv_source_layers=tuple(kv.get(f'{arch}.attention.kv_source_layers', ())), indexer_candidates=candidates,
      compress_rope_theta=kv.get(f'{arch}.attention.compress_rope_freq_base', 0.0), o_groups=kv.get(f'{arch}.attention.output_group_count', 0),
      o_lora_rank=kv.get(f'{arch}.attention.output_lora_rank', 0), hash_layers=kv.get(f'{arch}.hash_layer_count', 0),
      expert_gate_up=f"blk.{kv.get(f'{arch}.leading_dense_block_count', 0)}.ffn_gate_up_exps.weight" in state_dict,
      token_embd_norm='token_embd_norm.weight' in state_dict, padded_vocab_size=int(state_dict['token_embd.weight'].shape[0]),
      logit_softcap=kv.get(f'{arch}.final_logit_softcapping', 0.0),
      rel_attn=RelAttnConfig(*(kv[f'{arch}.{k}'] for k in ('attention.relative_length', 'attention.relative_extent', 'attention.qk_clip',
        'attention.relative_clip', 'attention.log_scale_floor', 'attention.log_scale_alpha', 'shortconv.l_cache')))
        if f'{arch}.attention.relative_length' in kv else None, attn_res_normed=arch == 'inkling2_loop',
      loop=LoopConfig(*(kv[f'{arch}.loop.{k}'] for k in ('start', 'end', 'count', 'gate_rank'))) if f'{arch}.loop.count' in kv else None)
    model = Transformer(config, max_batch=max_batch, kv_cache=kv_cache)
    for p in (nn.state.get_parameters(model) if shard > 1 else []): p.to_(devices)
    scales = {k.removesuffix('.scale'): state_dict.pop(k) for k in list(state_dict) if k.endswith('.scale')}
    nn.state.load_state_dict(model, state_dict, verbose=False, consume=True, realize=False)  # NOTE: rope_freqs.weight (32,) is unused
    for k, v in scales.items(): get_child(model, k).scale = v
    # NOTE: without this contiguous, it unpacks the weights from the model every time. we shouldn't need this, but for now it's faster
    if realize:
      for s in (params:=nn.state.get_parameters(model)): s.replace(s.contiguous())
      Tensor.realize(*params)
    for i in config.ple.layers if config.ple else (): model.blk[i].ple.table = GGUFPackedTable(unwrap(ple_entry))
    if lora is not None:
      assert shard == 1, "--lora is currently only supported with shard=1"
      model.apply_lora(lora, devices[0])
    if shard == 1 and cuda_custom_kernels_supported(devices[0]):
      if getenv("CUDA_FP8_WEIGHTS", 1): model.quantize_cuda_fp8_weights(devices[0])
      model.prepare_cuda_fast_path(devices[0])
    elif shard == 1 and amd_custom_kernels_supported(devices[0]) and (max_batch > 1 or kv_cache == "fp8"):
      model.prepare_amd_batched(devices[0])
    return model, kv

  def apply_lora(self, lora_path:str|pathlib.Path, device:str):
    p = pathlib.Path(lora_path)
    if p.is_dir():
      cfg_path, st_path = p / "adapter_config.json", p / "adapter_model.safetensors"
      if not st_path.exists() and (p / "vllm" / "adapter_model.safetensors").exists():
        cfg_path, st_path = p / "vllm" / "adapter_config.json", p / "vllm" / "adapter_model.safetensors"
    else:
      st_path, cfg_path = p, p.parent / "adapter_config.json"
    assert st_path.exists() and cfg_path.exists(), f"LoRA files not found at {lora_path}"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    r, alpha = float(cfg["r"]), float(cfg["lora_alpha"])
    scale = (alpha / math.sqrt(r)) if cfg.get("use_rslora") else (alpha / r)
    st = nn.state.safe_load(st_path)
    proj_map = {"q_proj": "attn_q", "wq_du": "attn_q", "k_proj": "attn_k", "wk_dv": "attn_k",
                "v_proj": "attn_v", "wv_dv": "attn_v", "o_proj": "attn_output", "wo_ud": "attn_output"}
    pat = re.compile(r"layers\.(\d+)\.(?:self_attn|attn)\.(q_proj|k_proj|v_proj|o_proj|wq_du|wk_dv|wv_dv|wo_ud)(?:\.linear)?\.lora_(A|B)\.weight$")
    pairs: dict[tuple[int, str], dict[str, Tensor]] = {}
    for k, v in st.items():
      m_re = pat.search(k)
      assert m_re is not None, f"unrecognized LoRA tensor key: {k}"
      pairs.setdefault((int(m_re.group(1)), proj_map[m_re.group(2)]), {})[m_re.group(3)] = v
    assert pairs, f"no LoRA pairs found in {st_path}"
    for (layer_idx, attr), ab in sorted(pairs.items()):
      assert "A" in ab and "B" in ab, f"incomplete LoRA pair for blk.{layer_idx}.{attr}: {list(ab)}"
      m = getattr(self.blk[layer_idx], attr)
      orig_dt = m.weight.dtype
      raw = raw_native_weight(m.weight)
      if raw is not None: w_base, store_dt = raw[0].bitcast(raw[1]).reshape(m.weight.shape), raw[1]
      else: w_base, store_dt = m.weight, orig_dt
      a, b = ab["A"], ab["B"]
      assert b.shape[0] == m.weight.shape[0] and a.shape[1] == m.weight.shape[1] and b.shape[1] == a.shape[0], \
        f"LoRA shape mismatch on blk.{layer_idx}.{attr}: W={m.weight.shape}, B={b.shape}, A={a.shape}"
      w_merged = (w_base.float() + (b.to(device).float() @ a.to(device).float()) * scale).cast(store_dt).contiguous()
      Tensor.realize(w_merged)
      m.weight = w_merged.cast(orig_dt) if store_dt != orig_dt else w_merged
      if raw is not None: assert raw_native_weight(m.weight) is not None, f"merged blk.{layer_idx}.{attr} lost native buffer"
    n_merged = len(pairs)
    del st, pairs
    gc.collect()
    Device[device].allocator.free_cache()
    print(f"merged LoRA \"{lora_path}\" (r={int(r)}, alpha={alpha:g}, scale={scale:g}, {n_merged} projections)")

  def prepare_cuda_fast_path(self, device:str):
    use_rel = self.config.rel_attn is not None and getenv("CUDA_FUSED_REL_ATTN", 1)
    if use_rel:
      self._pos_buf = Tensor.zeros(max(16, 4 + 2 * max(self.max_batch, 1)), dtype=dtypes.int32, device=device).realize()
      self._seed_buf = Tensor.zeros(max(self.max_batch, 1) * 2, dtype=dtypes.int32, device=device).realize()
    for blk in self.blk:
      blk._max_batch = self.max_batch
      blk._kv_cache = self.kv_cache
    to_realize: list[Tensor] = []
    def prep_res(ar):
      if ar is not None and isinstance(ar, AttentionResidual):
        ar._weight_f32 = ar.weight.float().contiguous()
        to_realize.append(ar._weight_f32)
    if hasattr(self, 'output_res_score'): prep_res(self.output_res_score)
    if hasattr(self, 'token_embd_norm') and isinstance(self.token_embd_norm, nn.RMSNorm):
      self._token_embd_norm_w_f32 = self.token_embd_norm.weight.float().contiguous()
      to_realize.append(self._token_embd_norm_w_f32)
    if isinstance(self.output_norm, nn.RMSNorm):
      self._output_norm_w_f32 = self.output_norm.weight.float().contiguous()
      to_realize.append(self._output_norm_w_f32)
    fold_sink = bool(getenv("CUDA_FP8_SINK", 0))
    use_soa = bool(getenv("CUDA_NVFP4_SOA", 1))
    for blk in self.blk:
      if hasattr(blk, 'exp_probs_b'):
        blk._exp_bias_f32 = blk.exp_probs_b["bias"].float().contiguous()
        to_realize.append(blk._exp_bias_f32)
      repacked_any = False
      for attr_name, attr in vars(blk).items():
        if isinstance(attr, ExpertWeights):
          if use_rel: attr._pos_buf = self._pos_buf
          if not attr._quant_checked: attr.set_quantized()
          if attr.scale is not None:
            attr._scale_f32 = attr.scale.float().clone()
            to_realize.append(attr._scale_f32)
          if use_soa and attr.ggml_type == 40 and getattr(attr, 'packed', None) is not None and attr.in_features % 64 == 0:
            E_, O_, I_ = (int(d) for d in attr.weight.shape)
            is_paired = (attr_name == "ffn_gate_up_exps" and O_ % 32 == 0)
            if O_ % (32 if is_paired else 16) == 0:
              wq, wsc = repack_nvfp4_to_soa(attr.packed, E_, O_, I_, paired=is_paired)
              Tensor.realize(wq, wsc)
              attr._nvfp4_q, attr._nvfp4_sc, attr._nvfp4_paired = wq, wsc, is_paired
              attr.weight = Tensor.zeros(1, dtype=attr.weight.dtype, device=device).expand(E_, O_, I_)
              attr.packed = None
              repacked_any = True
        elif isinstance(attr, Linear):
          if use_rel: attr._pos_buf = self._pos_buf
          if attr.fp8_weight is None and attr.bf16x is None and attr.ggml_type is None and attr.in_features % 8 == 0:
            if raw_native_weight(attr.weight) is None and attr.weight.dtype in (dtypes.bfloat16, dtypes.float16):
              attr.weight = attr.weight.contiguous()
              to_realize.append(attr.weight)
      if repacked_any:
        gc.collect()
        Device[device].allocator.free_cache()
      if isinstance(blk.attn_norm, nn.RMSNorm):
        blk._attn_norm_w_f32 = blk.attn_norm.weight.float().contiguous()
        to_realize.append(blk._attn_norm_w_f32)
      if hasattr(blk, 'attn_q_inp_norm') and isinstance(blk.attn_q_inp_norm, nn.RMSNorm):
        blk._qkv_inp_norm_w_f32 = Tensor.stack(
          blk.attn_q_inp_norm.weight.float(), blk.attn_k_inp_norm.weight.float(), blk.attn_v_inp_norm.weight.float(), dim=0).contiguous()
        to_realize.append(blk._qkv_inp_norm_w_f32)
      if isinstance(blk.ffn_norm, nn.RMSNorm):
        blk._ffn_norm_w_f32 = blk.ffn_norm.weight.float().contiguous()
        to_realize.append(blk._ffn_norm_w_f32)
      if hasattr(blk, 'attn_res_score'): prep_res(blk.attn_res_score)
      if hasattr(blk, 'ffn_res_score'): prep_res(blk.ffn_res_score)
      if hasattr(blk, 'loop_ctrl'):
        lc = blk.loop_ctrl
        prep_res(lc.msg_query)
        R = int(lc.down["q"].out_features)
        D = int(lc.forget["q"].out_features)
        if R == 64 and D % 8 == 0:
          def _lc_half(w:Tensor, dt_fb:DType) -> tuple[Tensor, DType]:
            if (rn := raw_native_weight(w)) is not None: return rn[0].reshape(*w.shape), rn[1]
            return w.cast(dt_fb), dt_fb
          dt_fb = lc.down["q"].weight.dtype if lc.down["q"].weight.dtype in (dtypes.bfloat16, dtypes.float16) else dtypes.bfloat16
          ds = [_lc_half(lc.down[n].weight, dt_fb) for n in ("q", "k", "v", "ffn")]
          fs = [_lc_half(lc.forget[n].weight, dt_fb) for n in ("q", "k", "v", "ffn")]
          gs = [_lc_half(lc.gain[n].weight, dt_fb) for n in ("q", "k", "v", "ffn")]
          dts = {x[1] for x in (*ds, *fs, *gs)}
          dt = next(iter(dts)) if len(dts) == 1 else dt_fb
          d_tensors = [x[0].cast(dt).reshape(R, 2 * D) for x in ds]
          f_tensors = [x[0].cast(dt).reshape(D, R) for x in fs]
          g_tensors = [x[0].cast(dt).reshape(D, R) for x in gs]
          lc._down_qkv = Tensor.stack(*d_tensors[:3], dim=0).contiguous()
          lc._down_ffn = d_tensors[3].unsqueeze(0).contiguous()
          lc._fg_qkv = Tensor.stack(*(Tensor.stack(f_tensors[i], g_tensors[i], dim=1) for i in range(3)), dim=0).contiguous()
          lc._fg_ffn = Tensor.stack(f_tensors[3], g_tensors[3], dim=1).unsqueeze(0).contiguous()
          lc._native_dt, lc._gate_rank = dt, R
          Tensor.realize(lc._down_qkv, lc._down_ffn, lc._fg_qkv, lc._fg_ffn)
          for i, n in enumerate(("q", "k", "v")):
            out_dt = lc.down[n].weight.dtype
            lc.down[n].weight = lc._down_qkv[i].cast(out_dt)
            lc.forget[n].weight = lc._fg_qkv[i, :, 0, :].cast(out_dt)
            lc.gain[n].weight = lc._fg_qkv[i, :, 1, :].cast(out_dt)
          out_dt = lc.down["ffn"].weight.dtype
          lc.down["ffn"].weight = lc._down_ffn[0].cast(out_dt)
          lc.forget["ffn"].weight = lc._fg_ffn[0, :, 0, :].cast(out_dt)
          lc.gain["ffn"].weight = lc._fg_ffn[0, :, 1, :].cast(out_dt)
      if use_rel and isinstance(blk, RelAttentionBlock):
        blk._pos_buf = self._pos_buf
        blk._q_clip_f32 = blk.attn_q_clip["weight"].float().contiguous()
        blk._rel_clip_f32 = blk.attn_rel_clip["weight"].float().contiguous()
        blk._rel_bias_f32 = blk.attn_rel_bias["weight"].float().contiguous()
        blk._k_conv_w_f32 = blk.attn_k_conv["weight"].float().contiguous()
        blk._v_conv_w_f32 = blk.attn_v_conv["weight"].float().contiguous()
        blk._attn_post_conv_w_f32 = blk.attn_post_conv["weight"].float().contiguous()
        blk._ffn_post_conv_w_f32 = blk.ffn_post_conv["weight"].float().contiguous()
        to_realize += [blk._q_clip_f32, blk._rel_clip_f32, blk._rel_bias_f32,
                       blk._k_conv_w_f32, blk._v_conv_w_f32, blk._attn_post_conv_w_f32, blk._ffn_post_conv_w_f32]
        # Fuse SWA/Full q+k+v+gate+rel (8576x2304) into lossless 12-bit bf16x when enabled
        _qkvgr_mods = (blk.attn_q, blk.attn_k, blk.attn_v, blk.attn_gate, blk.attn_rel)
        if (getenv("CUDA_FP8_WEIGHTS", 1) and getenv("CUDA_FP8_DENSE", 1) and getenv("CUDA_BF16X_DENSE", 1)
            and all(getattr(m, 'fp8_weight', None) is None and getattr(m, 'bf16x', None) is None
                    and m.in_features % 32 == 0 and (raw := raw_native_weight(m.weight)) is not None
                    and raw[1] == dtypes.bfloat16 for m in _qkvgr_mods)):
          w_bf16s = []
          for m in _qkvgr_mods:
            r = raw_native_weight(m.weight)
            assert r is not None
            w_bf16s.append(r[0].bitcast(dtypes.bfloat16).reshape(m.out_features, m.in_features))
          w_cat = Tensor.cat(*w_bf16s, dim=0).contiguous()
          Tensor.realize(w_cat)
          blk._qkvgr_bf16x = pack_bf16_to_bf16x(w_cat, int(w_cat.shape[0]), int(w_cat.shape[1]))
          del w_cat, w_bf16s
          for m in _qkvgr_mods:
            m.weight = Tensor.zeros(1, dtype=dtypes.bfloat16, device=device).expand(m.out_features, m.in_features)
          gc.collect()
          Device[device].allocator.free_cache()
        else:
          sink_fp8: tuple[Tensor, Tensor]|None = None
          if fold_sink and (s_raw := raw_native_weight(blk.attn_sink_proj.weight)) is not None and blk.attn_sink_proj.in_features % 16 == 0:
            sink_fp8 = quantize_bf16_to_fp8_rowwise(s_raw[0], s_raw[1], blk.attn_sink_proj.out_features, blk.attn_sink_proj.in_features)
            Tensor.realize(*sink_fp8)
          # Fuse SWA/Full q+k+v+gate+rel(+sink) (8576/8600x2304) FP8 weights into one GEMV/TC GEMM
          if all(getattr(m, 'fp8_weight', None) is not None for m in _qkvgr_mods):
            mods = (blk.attn_q, blk.attn_k, blk.attn_v, blk.attn_gate, blk.attn_rel)
            ws = [m.fp8_weight for m in mods]
            scs = [m.fp8_scale for m in mods]
            if sink_fp8 is not None:
              ws.append(sink_fp8[0]); scs.append(sink_fp8[1]); blk._sink_folded = True
            blk._qkvgr_fp8 = Tensor.cat(*ws, dim=0).contiguous()
            blk._qkvgr_scale = Tensor.cat(*scs, dim=0).contiguous()
            Tensor.realize(blk._qkvgr_fp8, blk._qkvgr_scale)
            off = 0
            for m in (*mods, *((blk.attn_sink_proj,) if sink_fp8 is not None else ())):
              n = m.out_features
              m.fp8_weight = m.fp8_scale = None
              m.weight = (blk._qkvgr_fp8[off:off+n].bitcast(dtypes.fp8e4m3).cast(dtypes.float16) * blk._qkvgr_scale[off:off+n].unsqueeze(-1).cast(dtypes.float16))
              off += n
          elif blk.config.sliding_window == 0 and all(getattr(m, 'fp8_weight', None) is not None for m in (blk.attn_q, blk.attn_gate, blk.attn_rel)):
            mods = (blk.attn_q, blk.attn_gate, blk.attn_rel)
            ws = [m.fp8_weight for m in mods]
            scs = [m.fp8_scale for m in mods]
            if sink_fp8 is not None:
              ws.append(sink_fp8[0]); scs.append(sink_fp8[1]); blk._sink_folded = True
            blk._qgr_fp8 = Tensor.cat(*ws, dim=0).contiguous()
            blk._qgr_scale = Tensor.cat(*scs, dim=0).contiguous()
            Tensor.realize(blk._qgr_fp8, blk._qgr_scale)
            off = 0
            for m in (*mods, *((blk.attn_sink_proj,) if sink_fp8 is not None else ())):
              n = m.out_features
              m.fp8_weight = m.fp8_scale = None
              m.weight = (blk._qgr_fp8[off:off+n].bitcast(dtypes.fp8e4m3).cast(dtypes.float16) * blk._qgr_scale[off:off+n].unsqueeze(-1).cast(dtypes.float16))
              off += n
    if to_realize: Tensor.realize(*to_realize)
    gc.collect()
    Device[device].allocator.free_cache()

  def quantize_cuda_fp8_weights(self, device:str):
    do_dense, do_moe, do_head = getenv("CUDA_FP8_DENSE", 1), getenv("CUDA_FP8_MOE", 1), getenv("CUDA_FP8_HEAD", 1)
    do_bf16x_dense, do_bf16x_head = bool(getenv("CUDA_BF16X_DENSE", 1)), bool(getenv("CUDA_BF16X_HEAD", 1))
    def pack_bf16x_linear(m:Linear) -> bool:
      if m.groups != 1 or m.in_features % 32 != 0 or m.out_features * m.in_features < 384 * 2304: return False
      if (raw := raw_native_weight(m.weight)) is None or raw[1] != dtypes.bfloat16: return False
      m.bf16x = pack_bf16_to_bf16x(raw[0], m.out_features, m.in_features)
      m.weight = Tensor.zeros(1, dtype=dtypes.bfloat16, device=device).expand(m.out_features, m.in_features)
      return True
    def quant_linear(m:Linear):
      if m.groups != 1 or m.in_features % 16 != 0 or m.out_features * m.in_features < 384 * 2304: return
      if (raw := raw_native_weight(m.weight)) is None: return
      w_fp8, sc = quantize_bf16_to_fp8_rowwise(raw[0], raw[1], m.out_features, m.in_features)
      Tensor.realize(w_fp8, sc)
      m.fp8_weight, m.fp8_scale = w_fp8, sc
      m.weight = (w_fp8.bitcast(dtypes.fp8e4m3).cast(dtypes.float16) * sc.unsqueeze(-1).cast(dtypes.float16))
    def quant_moe(m:ExpertWeights):
      if not m._quant_checked: m.set_quantized()
      if m.ggml_type is not None or m.in_features % 16 != 0: return
      if (raw := raw_native_weight(m.weight)) is None: return
      E, O, I = (int(d) for d in m.weight.shape)
      w_fp8, sc = quantize_bf16_to_fp8_rowwise(raw[0], raw[1], E * O, I)
      w_fp8, sc = w_fp8.reshape(E, O, I), sc.reshape(E, O)
      Tensor.realize(w_fp8, sc)
      m.fp8_weight, m.fp8_scale = w_fp8, sc
      m.weight = (w_fp8.bitcast(dtypes.fp8e4m3).cast(dtypes.float16) * sc.unsqueeze(-1).cast(dtypes.float16))
    _qkvgr_names = frozenset(("attn_q", "attn_k", "attn_v", "attn_gate", "attn_rel"))
    for blk in self.blk:
      for attr_name, attr in vars(blk).items():
        if do_dense and isinstance(attr, Linear):
          if do_bf16x_dense and isinstance(blk, RelAttentionBlock):
            if attr_name in _qkvgr_names:
              # Leave BF16 for fused _qkvgr_bf16x packing in prepare_cuda_fast_path
              continue
            if attr_name == "attn_output" and pack_bf16x_linear(attr):
              continue
          quant_linear(attr)
        elif do_moe and isinstance(attr, ExpertWeights): quant_moe(attr)
      gc.collect()
      Device[device].allocator.free_cache()
    if do_head and isinstance(self.output, Linear):
      if not (do_bf16x_head and pack_bf16x_linear(self.output)):
        quant_linear(self.output)
      gc.collect()
      Device[device].allocator.free_cache()

  @staticmethod
  def from_hf(path:str|pathlib.Path, max_context:int|None=None,
              realize=bool(getenv("REALIZE", 0)), shard:int=1, max_batch:int=1, kv_cache:str="fp16") -> tuple[Transformer, dict]:
    path = pathlib.Path(path)
    cfg = json.loads((path/'config.json').read_text())
    arch = cfg['architectures'][0]
    if arch in ('Qwen3_5ForConditionalGeneration', 'Qwen3_5ForCausalLM'):
      return Transformer._from_hf_qwen35(path, cfg, max_context=max_context, shard=shard, max_batch=max_batch, kv_cache=kv_cache)
    assert arch == 'GlmMoeDsaForCausalLM', f"from_hf does not support architecture {arch}"
    assert shard >= 1 and cfg['num_attention_heads'] % shard == 0, "tensor parallel must divide the attention heads"
    devices = tuple(Device.canonicalize(f'{Device.DEFAULT}:{i}') for i in range(shard))
    hf_names = {'token_embd.weight': 'model.embed_tokens.weight', 'output_norm.weight': 'model.norm.weight', 'output.weight': 'lm_head.weight',
                'attn_norm.weight': 'input_layernorm.weight', 'ffn_norm.weight': 'post_attention_layernorm.weight',
                'attn_q_a.weight': 'self_attn.q_a_proj.weight', 'attn_q_a_norm.weight': 'self_attn.q_a_layernorm.weight',
                'attn_q_b.weight': 'self_attn.q_b_proj.weight', 'attn_kv_a_mqa.weight': 'self_attn.kv_a_proj_with_mqa.weight',
                'attn_kv_a_norm.weight': 'self_attn.kv_a_layernorm.weight', 'attn_k_b.weight': 'self_attn.kv_b_proj.weight',
                'attn_output.weight': 'self_attn.o_proj.weight', 'indexer.attn_q_b.weight': 'self_attn.indexer.wq_b.weight',
                'indexer.attn_k.weight': 'self_attn.indexer.wk.weight', 'indexer.proj.weight': 'self_attn.indexer.weights_proj.weight',
                'indexer.k_norm.weight': 'self_attn.indexer.k_norm.weight', 'indexer.k_norm.bias': 'self_attn.indexer.k_norm.bias',
                'ffn_gate_inp.weight': 'mlp.gate.weight', 'exp_probs_b.bias': 'mlp.gate.e_score_correction_bias',
                **{f'ffn_{p}.weight': f'mlp.{p}_proj.weight' for p in ('gate', 'up', 'down')},
                **{f'ffn_{p}_shexp.weight': f'mlp.shared_experts.{p}_proj.weight' for p in ('gate', 'up', 'down')},
                **{f'ffn_{p}_exps.weight': f'mlp.experts.{{}}.{p}_proj.weight' for p in ('gate', 'up', 'down')}}
    shard_axes = {**{w: 0 for w in ('token_embd.weight', 'output.weight', 'attn_q_b.weight', 'attn_k_b.weight', 'ffn_gate.weight', 'ffn_up.weight')},
                  **{w: 1 for w in ('attn_output.weight', 'ffn_down.weight', 'ffn_gate_exps.weight', 'ffn_up_exps.weight')},
                  **{w: 2 for w in ('ffn_down_exps.weight',)}}

    global_names = ('token_embd.weight', 'output_norm.weight', 'output.weight')
    sources:dict[str, str|list[str]] = {k: hf_names[k] for k in global_names}
    for layer in range(cfg['num_hidden_layers']):
      for key, source in hf_names.items():
        if key in global_names or (key.startswith('indexer.') and cfg['indexer_types'][layer] != 'full'): continue
        source = f'model.layers.{layer}.' + source
        sources[f'blk.{layer}.{key}'] = [source.format(i) for i in range(cfg['n_routed_experts'])] if '{}' in source else source
    shard_map = {name: shard_axes[key] for name in sources if (key:=re.sub(r'^blk\.\d+\.', '', name)) in shard_axes}
    state_dict = hf_load(path, devices, sources, shard_map)
    block_size = tuple(cfg['quantization_config']['weight_block_size'])
    nope, value = cfg['qk_nope_head_dim'], cfg['v_head_dim']
    step = math.gcd(block_size[0], nope, value)

    config = TransformerConfig(
      num_blocks=cfg['num_hidden_layers'], dim=cfg['hidden_size'], hidden_dim=cfg['moe_intermediate_size'],
      n_heads=cfg['num_attention_heads'], n_kv_heads=1, norm_eps=cfg['rms_norm_eps'], vocab_size=cfg['vocab_size'],
      head_dim=cfg['qk_nope_head_dim'] + cfg['qk_rope_head_dim'], v_head_dim=cfg['v_head_dim'],
      rope_theta=cfg['rope_parameters']['rope_theta'], rope_dim=cfg['qk_rope_head_dim'],
      max_context=min(max_context, cfg['max_position_embeddings']) if max_context is not None else cfg['max_position_embeddings'],
      num_experts=cfg['n_routed_experts'], num_experts_per_tok=cfg['num_experts_per_tok'], norm_topk_prob=cfg['norm_topk_prob'],
      expert_gating_func=ExpertGating.SIGMOID if cfg['scoring_func'] == 'sigmoid' else ExpertGating.SOFTMAX,
      kv_lora_rank=cfg['kv_lora_rank'], q_lora_rank=cfg['q_lora_rank'], leading_dense_blocks=cfg['first_k_dense_replace'],
      shared_expert_dim=cfg['n_shared_experts'] * cfg['moe_intermediate_size'], shared_expert_gate=False, expert_bias=True,
      dense_hidden_dim=cfg['intermediate_size'], routed_scaling_factor=cfg['routed_scaling_factor'],
      indexer=IndexerConfig(cfg['index_n_heads'], cfg['index_head_dim'], cfg['index_topk'], rope_dim=cfg['qk_rope_head_dim'],
                            rope_interleave=cfg['indexer_rope_interleave']),
      indexer_shared=tuple(t != 'full' for t in cfg['indexer_types']), rope_interleave=cfg['rope_interleave'])
    model = Transformer(config, max_batch=max_batch)
    for p in (nn.state.get_parameters(model) if shard > 1 else []): p.to_(devices)
    for i, block in enumerate(model.blk):
      assert isinstance(block, MLATransformerBlock)
      prefix = f'blk.{i}.'
      w = state_dict[prefix+'attn_k_b.weight']
      kv = w.reshape(config.n_heads, nope + value, config.kv_lora_rank)
      state_dict[prefix+'attn_k_b.weight'] = kv[:, :nope].transpose(1, 2)
      state_dict[prefix+'attn_v_b.weight'] = kv[:, nope:]
      if (scale:=state_dict.get(prefix+'attn_k_b.weight_scale_inv')) is not None:
        # Repeat scales to align their blocks with each head's K/V slices.
        scales = scale.repeat_interleave(block_size[0] // step, -2)[:w.shape[0] // step].reshape(config.n_heads, -1, scale.shape[-1])
        state_dict[prefix+'attn_k_b.weight_scale_inv'] = scales[:, :nope // step].transpose(-1, -2)
        state_dict[prefix+'attn_v_b.weight_scale_inv'] = scales[:, nope // step:]
        block.kv_b_block_size = (step, block_size[1])
    for name, scale in state_dict.items():
      if not name.endswith('.weight_scale_inv'): continue
      projection = get_child(model, name.removesuffix('.weight_scale_inv'))
      if isinstance(projection, dict): projection['weight_scale_inv'] = scale
      else: projection.weight_scale_inv, projection.weight_block_size = scale, block_size
    nn.state.load_state_dict(model, state_dict, verbose=False, consume=True, realize=False)
    if realize:
      params = nn.state.get_parameters(model)
      packed = [s.bitcast(dtypes.uint8).contiguous() for s in params]
      Tensor.realize(*packed)
      for s, data in zip(params, packed): s.replace(data.bitcast(s.dtype))
    return model, cfg

  @staticmethod
  def _from_hf_qwen35(path:pathlib.Path, cfg:dict, max_context:int|None=None,
                      shard:int=1, max_batch:int=1, kv_cache:str="fp16") -> tuple[Transformer, dict]:
    assert shard == 1, "Qwen3.5 HF MXFP4 loader currently supports shard=1"
    tc = cfg.get("text_config", cfg)
    dev = Device.canonicalize(f"{Device.DEFAULT}:0")
    head_dim = int(tc["head_dim"])
    rope_dim = int(round(head_dim * float(tc.get("partial_rotary_factor", 1.0))))
    rope_theta = float(tc.get("rope_parameters", {}).get("rope_theta", tc.get("rope_theta", 10000000.0)))
    v_heads = int(tc["linear_num_value_heads"])
    v_dim = int(tc["linear_value_head_dim"])
    ssm = SSMConfig(conv_kernel=int(tc["linear_conv_kernel_dim"]), state_size=int(tc["linear_key_head_dim"]),
                    group_count=int(tc["linear_num_key_heads"]), time_step_rank=v_heads, inner_size=v_heads * v_dim, silu_gate=True)
    layer_types = tc.get("layer_types")
    if layer_types is not None:
      ssm_layers = tuple(t == "linear_attention" for t in layer_types)
    else:
      interval = int(tc.get("full_attention_interval", 4))
      ssm_layers = tuple((i + 1) % interval != 0 for i in range(int(tc["num_hidden_layers"])))
    max_pos = int(tc["max_position_embeddings"])
    config = TransformerConfig(
      num_blocks=int(tc["num_hidden_layers"]), dim=int(tc["hidden_size"]), hidden_dim=int(tc["intermediate_size"]),
      n_heads=int(tc["num_attention_heads"]), n_kv_heads=int(tc["num_key_value_heads"]), norm_eps=float(tc["rms_norm_eps"]),
      vocab_size=int(tc["vocab_size"]), head_dim=head_dim, v_head_dim=head_dim, rope_theta=rope_theta, rope_dim=rope_dim,
      max_context=min(max_context, max_pos) if max_context is not None else max_pos,
      qk_norm=head_dim, attn_output_gate=bool(tc.get("attn_output_gate", True)), ssm=ssm, ssm_layers=ssm_layers,
      rope_interleave=False, padded_vocab_size=int(tc["vocab_size"]))
    model = Transformer(config, max_batch=max_batch, kv_cache=kv_cache)
    model._is_qwen35 = True

    index = path / "model.safetensors.index.json"
    if index.exists():
      weight_map = json.loads(index.read_text())["weight_map"]
      st_files = sorted(set(weight_map.values()))
    else:
      st_files = ["model.safetensors"]
      weight_map = None

    # Open safetensors files via mmap so we stream per-tensor onto GPU without duplicating the full 19.8 GB file in host RAM.
    opened: list[tuple] = []
    tensor_loc: dict[str, tuple[mmap.mmap, int, dict]] = {}
    try:
      for fname in st_files:
        f = open(path / fname, "rb")
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        opened.append((f, mm))
        hdr_len = struct.unpack("<Q", mm[:8])[0]
        hdr = json.loads(mm[8:8 + hdr_len])
        base = 8 + hdr_len
        for k, meta in hdr.items():
          if k == "__metadata__" or k.startswith("model.visual.") or k.startswith("mtp."): continue
          tensor_loc[k] = (mm, base, meta)

      prefix = "model.language_model." if "model.language_model.embed_tokens.weight" in tensor_loc else "model."

      def read_np(key:str) -> tuple[np.ndarray, str]:
        mm, base, meta = tensor_loc[key]
        s, e = meta["data_offsets"]
        dt = meta["dtype"]
        shape = tuple(meta["shape"])
        np_dt = {"U8": np.uint8, "BF16": np.uint16, "F16": np.float16, "F32": np.float32}[dt]
        return np.frombuffer(mm, dtype=np_dt, count=(e - s) // np.dtype(np_dt).itemsize, offset=base + s).reshape(shape), dt

      def read_f32(key:str) -> np.ndarray:
        arr, dt = read_np(key)
        if dt == "BF16": return (arr.astype(np.uint32) << 16).view(np.float32)
        return arr.astype(np.float32, copy=True)

      def to_gpu_bf16(key:str) -> Tensor:
        arr, dt = read_np(key)
        if dt == "BF16": return Tensor(np.ascontiguousarray(arr), dtype=dtypes.uint16).bitcast(dtypes.bfloat16).to(dev).realize()
        return Tensor(arr.astype(np.float32, copy=True), dtype=dtypes.float32).cast(dtypes.bfloat16).to(dev).realize()

      def to_gpu_f32(arr:np.ndarray) -> Tensor:
        return Tensor(np.ascontiguousarray(arr, dtype=np.float32), dtype=dtypes.float32).to(dev).realize()

      def load_linear(lin:Linear, hf_base:str) -> None:
        wk, sk = f"{hf_base}.weight", f"{hf_base}.weight_scale"
        if sk in tensor_loc:
          w_u8, _ = read_np(wk)
          s_u8, _ = read_np(sk)
          packed_np = _repack_quark_mxfp4_to_ggml(w_u8, s_u8)
          packed = Tensor(packed_np, dtype=dtypes.uint8).to(dev).realize()
          del packed_np
          lin.ggml_type = 39  # GGML MXFP4
          lin.packed = packed
          lin.shard_axis = None
          lin.weight = ggml_data_to_tensor(packed, lin.out_features * lin.in_features, 39).reshape(lin.out_features, lin.in_features)
        else:
          lin.weight = to_gpu_bf16(wk)

      # Global tensors
      model.token_embd.weight = to_gpu_bf16(f"{prefix}embed_tokens.weight")
      model.output_norm.weight = to_gpu_f32(1.0 + read_f32(f"{prefix}norm.weight"))
      lm_key = "lm_head.weight" if "lm_head.weight" in tensor_loc else f"{prefix}embed_tokens.weight"
      model.output.weight = to_gpu_bf16(lm_key)

      # Per-layer weights
      for i, blk in enumerate(model.blk):
        lp = f"{prefix}layers.{i}."
        blk.attn_norm.weight = to_gpu_f32(1.0 + read_f32(f"{lp}input_layernorm.weight"))
        blk.ffn_norm.weight = to_gpu_f32(1.0 + read_f32(f"{lp}post_attention_layernorm.weight"))
        load_linear(blk.ffn_gate, f"{lp}mlp.gate_proj")
        load_linear(blk.ffn_up, f"{lp}mlp.up_proj")
        load_linear(blk.ffn_down, f"{lp}mlp.down_proj")
        if isinstance(blk, GatedDeltaNetBlock):
          blk.gdn_repeat_interleave = True
          load_linear(blk.attn_qkv, f"{lp}linear_attn.in_proj_qkv")
          load_linear(blk.attn_gate, f"{lp}linear_attn.in_proj_z")
          load_linear(blk.ssm_alpha, f"{lp}linear_attn.in_proj_a")
          load_linear(blk.ssm_beta, f"{lp}linear_attn.in_proj_b")
          load_linear(blk.ssm_out, f"{lp}linear_attn.out_proj")
          conv_w = read_f32(f"{lp}linear_attn.conv1d.weight")
          if conv_w.ndim == 3 and conv_w.shape[1] == 1: conv_w = conv_w[:, 0, :]
          blk.ssm_conv1d["weight"] = to_gpu_f32(conv_w)
          blk.ssm_dt["bias"] = to_gpu_f32(read_f32(f"{lp}linear_attn.dt_bias"))
          blk.ssm_a = to_gpu_f32(-np.exp(read_f32(f"{lp}linear_attn.A_log")))
          # Qwen3_5RMSNormGated uses direct weight (NOT 1 + weight)
          blk.ssm_norm.weight = to_gpu_f32(read_f32(f"{lp}linear_attn.norm.weight"))
        else:
          assert isinstance(blk, TransformerBlock)
          load_linear(blk.attn_q, f"{lp}self_attn.q_proj")
          load_linear(blk.attn_k, f"{lp}self_attn.k_proj")
          load_linear(blk.attn_v, f"{lp}self_attn.v_proj")
          load_linear(blk.attn_output, f"{lp}self_attn.o_proj")
          blk.attn_q_norm.weight = to_gpu_f32(1.0 + read_f32(f"{lp}self_attn.q_norm.weight"))
          blk.attn_k_norm.weight = to_gpu_f32(1.0 + read_f32(f"{lp}self_attn.k_norm.weight"))
    finally:
      for f, mm in opened:
        mm.close()
        f.close()

    if shard == 1 and amd_custom_kernels_supported(dev) and (max_batch > 1 or kv_cache == "fp8"):
      model.prepare_amd_batched(dev)
    gen_cfg_path = path / "generation_config.json"
    if gen_cfg_path.exists(): cfg["_generation_config"] = json.loads(gen_cfg_path.read_text())
    return model, cfg

  def warmup(self):
    if self._pos_buf is None and amd_custom_kernels_supported(self.token_embd.weight.device):
      # Warm both prefill_logits_jit (n_toks=2) and rollout_logits_jit (n_toks=1) through capture + replay
      for _ in range(2): list(zip(range(3), self.generate([0, 0])))
      return
    for _ in range(2): list(zip(range(2), self.generate([0])))

  def get_start_pos(self, tokens:list[int]) -> int:
    # recurrent state can't be partially reused after divergence: reuse it only when tokens extend the cached prefix
    if self.has_recurrent_block:
      return len(self._cached_tokens) if self._cached_tokens and len(self._cached_tokens) < len(tokens) \
        and tokens[:len(self._cached_tokens)] == self._cached_tokens else 0
    prefix_len = sum(1 for _ in itertools.takewhile(lambda ab: ab[0] == ab[1], zip(tokens[:-1], self._cached_tokens)))
    return min(block._reusable_prefix_len(prefix_len, len(self._cached_tokens)) for block in self.blk)

  def generate(self, tokens:list[int], chunk_size:int|None=None, temperature:float=0.0,
               top_k:int=0, top_p:float=1.0, min_p:float=0.0, presence_penalty:float=0.0,
               seed:int|None=None, thinking_token_budget:int|None=None,
               think_start_id:int|None=None, think_end_id:int|None=None, in_thinking:bool=False):
    if getattr(self, "_amd_batched", False):
      rng = np.random.default_rng(seed) if seed is not None else None
      seen_tokens: set[int] = set()
      thinking = bool(in_thinking)
      think_count = 0
      budget = int(thinking_token_budget) if (thinking_token_budget is not None and int(thinking_token_budget) >= 0) else None
      smp = {"temperature": temperature, "top_k": top_k, "top_p": top_p, "min_p": min_p,
             "presence_penalty": presence_penalty, "seen_tokens": seen_tokens, "rng": rng}
      start_pos = self.get_start_pos(tokens)
      next_tok = self.prefill_slot(tokens, start_pos, 0, temperature=temperature, chunk_size=chunk_size, sampler=smp)
      while len(tokens) < self.max_context:
        if thinking and budget is not None and think_count >= budget and think_end_id is not None:
          next_tok = int(think_end_id)
          thinking = False
        else:
          if think_start_id is not None and next_tok == think_start_id: thinking = True
          elif think_end_id is not None and next_tok == think_end_id: thinking = False
          elif thinking: think_count += 1
        seen_tokens.add(next_tok)
        tokens.append(next_tok)
        self._cached_tokens = tokens[:-1]
        yield next_tok
        if len(tokens) >= self.max_context: break
        next_tok = self.decode_step_slots([0], [next_tok], [len(tokens) - 1], [temperature], samplers=[smp])[0]
      return
    amd_ok = amd_custom_kernels_supported(self.token_embd.weight.device)
    if chunk_size is None:
      if self._pos_buf is not None and self.config.num_experts >= 64: chunk_size = getenv("CUDA_PREFILL_CHUNK", 1024)
      elif self.has_recurrent_block and amd_ok: chunk_size = int(self.prefill_chunk or getenv("AMD_PREFILL_CHUNK", 512))
      else: chunk_size = 32
    if self.has_recurrent_block and not amd_ok: chunk_size = 1
    use_cpu_sampler = (self._pos_buf is None) and (
      amd_ok or top_k > 0 or top_p < 1.0 or min_p > 0.0 or presence_penalty != 0.0
      or seed is not None or thinking_token_budget is not None)
    v_start_pos = UOp.variable("start_pos", 0, self.max_context-1)
    v_toks = UOp.variable("toks", 1, chunk_size)
    # assign all input tokens once, then slice from start_pos for the model call
    t = Tensor(tokens + [0] * (self.max_context - len(tokens)), dtype="int32").reshape(1, self.max_context)
    # recompute start_pos from what's currently valid in the caches
    start_pos = self.get_start_pos(tokens)
    prompt_len = len(tokens)
    if use_cpu_sampler:
      rng = np.random.default_rng(seed) if seed is not None else None
      seen_tokens: set[int] = set()
      thinking = bool(in_thinking)
      think_count = 0
      budget = int(thinking_token_budget) if (thinking_token_budget is not None and int(thinking_token_budget) > 0) else None
      last_tok: int | None = None
      tok_in = getattr(self, "_tok_in_buf", None)
      if tok_in is None:
        tok_in = Tensor([[0]], dtype="int32", device="CPU").realize()
        self._tok_in_buf = tok_in
      tok_in_view = np.frombuffer(tok_in.uop.buffer.as_memoryview(allow_zero_copy=True), dtype=np.int32)
      while len(tokens) < self.max_context:
        n_toks = min(chunk_size, len(tokens) - start_pos)
        for i in self.config.ple.layers if self.config.ple else (): self.blk[i].ple.write_rows(tokens, start_pos, n_toks, chunk_size)
        sp = v_start_pos.bind(start_pos)
        if start_pos < prompt_len:
          if n_toks == 1:
            tok_in_view[0] = tokens[start_pos]
            inp = tok_in
          else:
            inp = t[:, sp:sp+v_toks.bind(n_toks)]
        else:
          assert last_tok is not None
          tok_in_view[0] = last_tok
          inp = tok_in
        logits_t = self.call_logits(inp, (sp,)).realize()
        start_pos += n_toks
        # chunked prefill: keep processing until all prompt tokens are consumed
        if start_pos < len(tokens): continue
        if thinking and budget is not None and think_count >= budget and think_end_id is not None:
          next_tok = int(think_end_id)
          thinking = False
        else:
          buf = getattr(logits_t.uop, "buffer", None)
          if buf is not None and isinstance(buf.device, str) and buf.device.startswith("CPU"):
            logits_np = np.frombuffer(buf.as_memoryview(allow_zero_copy=True), dtype=np.float32)
          else:
            logits_np = logits_t[0].numpy()
          next_tok = sample_token(logits_np, temperature=temperature, top_k=top_k, top_p=top_p, min_p=min_p,
                                  presence_penalty=presence_penalty, seen_tokens=seen_tokens, rng=rng)
          if think_start_id is not None and next_tok == think_start_id: thinking = True
          elif think_end_id is not None and next_tok == think_end_id: thinking = False
          elif thinking: think_count += 1
        seen_tokens.add(next_tok)
        last_tok = next_tok
        tokens.append(next_tok)
        self._cached_tokens = tokens[:-1]
        yield next_tok
      return
    # TODO: use UOp.variable for temperature once float variables are supported
    temp = Tensor([temperature])
    out = None
    while len(tokens) < self.max_context:
      n_toks = min(chunk_size, len(tokens) - start_pos)
      for i in self.config.ple.layers if self.config.ple else (): self.blk[i].ple.write_rows(tokens, start_pos, n_toks, chunk_size)
      sp, nt = v_start_pos.bind(start_pos), v_toks.bind(n_toks)
      out = self(t[:, sp:sp+nt] if start_pos < prompt_len or out is None else out, (sp,), temp)
      if not hasattr(out, "_host_toks"): out = out.realize()
      start_pos += n_toks
      # chunked prefill: keep processing until all prompt tokens are consumed
      if start_pos < len(tokens): continue
      tokens.append(out._host_toks[0] if hasattr(out, "_host_toks") else int(out.item()))
      self._cached_tokens = tokens[:-1]
      yield tokens[-1]

def _repack_quark_mxfp4_to_ggml(w:np.ndarray, s:np.ndarray) -> np.ndarray:
  """Losslessly repack Quark MXFP4 (weight [O, I//2] interleaved nibbles, scale [O, I//32] E8M0) to GGML MXFP4 (type 39)."""
  assert w.dtype == np.uint8 and s.dtype == np.uint8
  wg = w.reshape(w.shape[0], -1, 16)
  assert s.shape == (wg.shape[0], wg.shape[1]), f"scale shape {s.shape} != {(wg.shape[0], wg.shape[1])}"
  nibs = np.empty((wg.shape[0], wg.shape[1], 32), dtype=np.uint8)
  nibs[..., 0::2] = wg & 0x0F
  nibs[..., 1::2] = wg >> 4
  qs = nibs[..., :16] | (nibs[..., 16:] << 4)
  out = np.empty((wg.shape[0], wg.shape[1], 17), dtype=np.uint8)
  out[..., 0] = s
  out[..., 1:] = qs
  return out.reshape(-1)

def sample_token(logits:np.ndarray, temperature:float=0.0, top_k:int=0, top_p:float=1.0, min_p:float=0.0,
                 presence_penalty:float=0.0, seen_tokens:set[int]|None=None, rng:np.random.Generator|None=None) -> int:
  """Exact numpy token sampler supporting temperature, top_k, top_p, min_p, presence_penalty, and optional RNG seed."""
  x = logits
  if presence_penalty != 0.0 and seen_tokens:
    x = x.astype(np.float32, copy=True)
    idx_seen = [t for t in seen_tokens if 0 <= t < x.shape[0]]
    if idx_seen: x[idx_seen] -= float(presence_penalty)
  if temperature <= 0.0: return int(np.argmax(x))
  idx: np.ndarray | None = None
  if top_k > 0 and top_k < x.shape[0]:
    idx = np.argpartition(x, -top_k)[-top_k:]
    sub = x[idx].astype(np.float64)
  else:
    sub = x.astype(np.float64)
  sub = sub / float(temperature)
  sub -= np.max(sub)
  probs = np.exp(sub)
  total = float(probs.sum())
  if not math.isfinite(total) or total <= 0.0: return int(np.argmax(x))
  probs /= total
  if min_p > 0.0:
    thresh = float(min_p) * float(probs.max())
    mask = probs >= thresh
    if np.any(mask):
      probs = probs[mask]
      idx = idx[mask] if idx is not None else np.flatnonzero(mask)
      probs /= probs.sum()
  if 0.0 < top_p < 1.0 and probs.shape[0] > 1:
    order = np.argsort(probs)[::-1]
    sp = probs[order]
    csum = np.cumsum(sp)
    cutoff = int(np.searchsorted(csum, float(top_p), side="left")) + 1
    cutoff = max(1, min(cutoff, sp.shape[0]))
    keep = order[:cutoff]
    probs = probs[keep]
    idx = idx[keep] if idx is not None else keep
    probs /= probs.sum()
  choice = int((rng if rng is not None else np.random.default_rng()).choice(probs.shape[0], p=probs))
  return int(idx[choice]) if idx is not None else choice
