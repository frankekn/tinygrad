from __future__ import annotations
import ctypes, functools, math, struct
from tinygrad import Tensor, UOp, Device, dtypes, Context
from tinygrad.dtype import DType
from tinygrad.helpers import SLOP, ceildiv, prod, getenv
from tinygrad.renderer import Estimates
from tinygrad.renderer.cstyle import CUDARenderer
from tinygrad.uop.ops import Ops, KernelInfo

@functools.cache
def _cuda_target_cached(device:str|tuple[str, ...]|None) -> str|None:
  if not isinstance(device, str) or device.split(":")[0] != "CUDA": return None
  with Context(ALLOW_DEVICE_USAGE=1):
    dev = Device[device]
    return dev.arch if isinstance(dev.renderer, CUDARenderer) else None

def cuda_custom_kernels_supported(device:str|tuple[str, ...]|None) -> bool:
  return _cuda_target_cached(device) is not None if SLOP else False

def raw_native_weight(t:Tensor) -> tuple[Tensor, DType]|None:
  """Return (backing_buffer_tensor, native_dtype) for a contiguous offset-0 bf16/f16 weight without copy."""
  if t.uop.axis is not None: return None
  u = t.uop
  while True:
    if u.op is Ops.RESHAPE: u = u.src[0]
    elif u.op is Ops.CAST and u.src[0].dtype in (dtypes.bfloat16, dtypes.float16): u = u.src[0]
    else: break
  if u.dtype not in (dtypes.bfloat16, dtypes.float16) or u.axis is not None: return None
  native_dt = u.dtype
  expected_bytes = int(prod(int(d) for d in t.shape)) * native_dt.itemsize
  if u.op is Ops.BITCAST:
    u = u.src[0]
    if u.axis is not None: return None
  if u.contiguous_view_offset() != 0: return None
  if int(prod(int(d) for d in u.shape)) * u.dtype.itemsize != expected_bytes: return None
  buf = u.buf_uop
  if buf.op is not Ops.BUFFER or int(buf.numel()) * buf.dtype.itemsize != expected_bytes: return None
  return Tensor(buf), native_dt

def _as_contig(x:Tensor, dt:DType|None=None) -> Tensor:
  """Zero-copy contiguous view for already-contiguous BUFFER/AFTER/PARAM/ALLOC tensors (avoids redundant copy kernels inside @function)."""
  if dt is not None and x.dtype != dt: x = x.cast(dt)
  u = x.uop
  while u.op is Ops.RESHAPE: u = u.src[0]
  if u.op in (Ops.BUFFER, Ops.AFTER, Ops.PARAM, Ops.ALLOC):
    if all(isinstance(d, int) for d in u.shape) and all(isinstance(d, int) for d in x.shape):
      if int(prod(u.shape)) == int(prod(x.shape)): return x
  return x.contiguous()

@functools.cache
def _compile_cuda(device:str, name:str, src:str) -> bytes:
  with Context(ALLOW_DEVICE_USAGE=1):
    return Device[device].renderer.compiler.compile_cached(src)

def _supports_hw_fp4(device:str) -> bool:
  t = _cuda_target_cached(device)
  return t is not None and t.startswith(("sm_100", "sm_120", "sm_121"))

@functools.cache
def _cuda_arch_a_compiler(device:str):
  with Context(ALLOW_DEVICE_USAGE=1):
    dev = Device[device]
    return type(dev.renderer.compiler)(f"{dev.arch}a")

@functools.cache
def _compile_cuda_fp4(device:str, name:str, src:str) -> bytes:
  if _supports_hw_fp4(device):
    with Context(ALLOW_DEVICE_USAGE=1):
      return _cuda_arch_a_compiler(device).compile_cached(src)
  return _compile_cuda(device, name, src)

_HW_FP4_HELPER = """
#include <cuda_fp16.h>
__device__ __forceinline__ float2 hw_fp4x2_to_f2(unsigned int byte_val) {
  unsigned int h2_bits;
  asm("{ .reg .b8 b0, b1; mov.b16 {b0, b1}, %1; cvt.rn.f16x2.e2m1x2 %0, b0; }"
      : "=r"(h2_bits) : "h"((unsigned short)byte_val));
  return __half22float2(*reinterpret_cast<__half2*>(&h2_bits));
}
"""

_DECODE_E4M3_HELPER = """
__device__ __forceinline__ float decode_e4m3(unsigned int e) {
  if (e == 0x7Fu) return 0.0f;
  if ((e & 0x78u) == 0u) return float(e & 7u) * (1.0f / 1024.0f);
  unsigned int bits = ((((e >> 3) & 0xFu) + 119u) << 23) | ((e & 7u) << 20);
  return __uint_as_float(bits);
}
"""

_HW_FP4_H2_HELPER = """
#include <cuda_fp16.h>
__device__ __forceinline__ __half2 fp4x2_to_h2(unsigned int byte_val) {
  unsigned int h2_bits;
  asm("{ .reg .b8 b0, b1; mov.b16 {b0, b1}, %1; cvt.rn.f16x2.e2m1x2 %0, b0; }"
      : "=r"(h2_bits) : "h"((unsigned short)byte_val));
  return *reinterpret_cast<__half2*>(&h2_bits);
}
__device__ __forceinline__ float2 fp4x2_to_f2(unsigned int byte_val) {
  return __half22float2(fp4x2_to_h2(byte_val));
}
""" + _DECODE_E4M3_HELPER

_SW_FP4_H2_HELPER = """
#include <cuda_fp16.h>
__device__ __forceinline__ float sw_decode_fp4(unsigned int nib) {
  unsigned int m = nib & 7u;
  int mag = (m < 4u) ? int(m) : int((4u + ((m & 1u) << 1)) << ((m >> 1) - 2u));
  return (nib & 8u) ? -float(mag) : float(mag);
}
__device__ __forceinline__ float2 fp4x2_to_f2(unsigned int byte_val) {
  return make_float2(sw_decode_fp4(byte_val & 15u), sw_decode_fp4((byte_val >> 4) & 15u));
}
__device__ __forceinline__ __half2 fp4x2_to_h2(unsigned int byte_val) {
  return __floats2half2_rn(sw_decode_fp4(byte_val & 15u), sw_decode_fp4((byte_val >> 4) & 15u));
}
""" + _DECODE_E4M3_HELPER

_FP16_TC_MMA_HELPER = """
#include <cuda_fp16.h>
__device__ __forceinline__ float clamp_f16(float v) {
  return fmaxf(-65504.0f, fminf(65504.0f, v));
}
__device__ __forceinline__ void ldmatrix_x4(unsigned int &r0, unsigned int &r1, unsigned int &r2, unsigned int &r3, const void* smem_ptr) {
  unsigned int addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_x2(unsigned int &r0, unsigned int &r1, const void* smem_ptr) {
  unsigned int addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\\n"
               : "=r"(r0), "=r"(r1) : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_x2_trans(unsigned int &r0, unsigned int &r1, const void* smem_ptr) {
  unsigned int addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\\n"
               : "=r"(r0), "=r"(r1) : "r"(addr));
}
__device__ __forceinline__ void tc_mma_m16n8k16_f16(float (&d)[4], unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
                                                    unsigned int b0, unsigned int b1) {
  asm volatile(
    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
"""

_CAST_F32_F16_BODY = """
#include <cuda_fp16.h>
__device__ __forceinline__ float _cf16(float v) {{ return fmaxf(-65504.0f, fminf(65504.0f, v)); }}
extern "C" __global__ void __launch_bounds__(256) {name}(
    uint2* __restrict__ out_u2,
    const float4* __restrict__ in_f4{pb_param}) {{
  constexpr int M_ROWS = {m_rows};
  constexpr int I4 = {i4};
  constexpr int ROWS_PER_TOK = {rows_per_tok};
  int row = blockIdx.x;
  int m_eff = {m_eff_expr};
  if (row >= m_eff) return;
  int k4 = blockIdx.y * 256 + threadIdx.x;
  if (k4 >= I4) return;
  unsigned long long idx = (unsigned long long)row * I4 + k4;
  float4 v = in_f4[idx];
  __half2 h0 = __floats2half2_rn(_cf16(v.x), _cf16(v.y));
  __half2 h1 = __floats2half2_rn(_cf16(v.z), _cf16(v.w));
  uint2 res;
  res.x = *reinterpret_cast<const unsigned int*>(&h0);
  res.y = *reinterpret_cast<const unsigned int*>(&h1);
  out_u2[idx] = res;
}}
"""

def cuda_cast_f32_to_f16(x:Tensor, pos_buf:Tensor|None=None, rows_per_tok:int=1) -> Tensor:
  if x.dtype == dtypes.half: return x
  I = int(x.shape[-1])
  assert I % 4 == 0
  m_rows = int(x.numel()) // I
  m_tok = m_rows // rows_per_tok
  i4 = I // 4
  dev = x.device
  assert isinstance(dev, str)
  has_pb = pos_buf is not None
  name = f"cuda_cast_f32_f16_{m_rows}_{I}_{rows_per_tok}_{int(has_pb)}"
  pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
  m_eff_expr = f"min({m_tok}, pos_buf[1]) * ROWS_PER_TOK" if has_pb else "M_ROWS"
  src = _CAST_F32_F16_BODY.format(name=name, m_rows=m_rows, i4=i4, rows_per_tok=rows_per_tok, pb_param=pb_param, m_eff_expr=m_eff_expr)
  lib = _compile_cuda(dev, name, src)
  g0 = ceildiv(i4, 256)
  est = Estimates(ops=m_rows * I, mem=m_rows * I * 6)
  x_c = _as_contig(x, dtypes.float32)
  out = Tensor.empty(x.shape, dtype=dtypes.half, device=dev)
  extra: list[Tensor] = [pos_buf] if has_pb and pos_buf is not None else []

  def fxn(*uops:UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(m_rows, "gidx0")
    gidx1 = UOp.special(g0, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(x_c, *extra, fxn=fxn)[0]

_MXFP8_TC_MMA_HELPER = """
#include <cuda_fp16.h>
#include <cuda_fp8.h>
__device__ __forceinline__ float mxfp8_clamp_f16(float v) {
  return fmaxf(-65504.0f, fminf(65504.0f, v));
}
__device__ __forceinline__ void mxfp8_ldmatrix_x4(unsigned int &r0, unsigned int &r1, unsigned int &r2, unsigned int &r3, const void* smem_ptr) {
  unsigned int addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void mxfp8_ldmatrix_x2(unsigned int &r0, unsigned int &r1, const void* smem_ptr) {
  unsigned int addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\\n"
               : "=r"(r0), "=r"(r1) : "r"(addr));
}
__device__ __forceinline__ void tc_mma_m16n8k32_mxfp8(
    float d[4],
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    unsigned int sfa, unsigned int sfb) {
  asm volatile(
    "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}
__device__ __forceinline__ void cp_async_cg_16(void* smem, const void* gmem, bool pred) {
  unsigned int addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem));
  int src_sz = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\\n" :: "r"(addr), "l"(gmem), "r"(src_sz));
}
__device__ __forceinline__ void cp_async_ca_4(void* smem, const void* gmem, bool pred) {
  unsigned int addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem));
  int src_sz = pred ? 4 : 0;
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\\n" :: "r"(addr), "l"(gmem), "r"(src_sz));
}
__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\\n" ::: "memory");
}
template <int N> __device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\\n" :: "n"(N) : "memory");
}
"""

_NVFP4_TC_MMA_HELPER = """
__device__ __forceinline__ unsigned int f2_to_fp4x2(float lo, float hi) {
  unsigned short res;
  asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %1, %2; mov.b16 %0, {q, q}; }"
      : "=h"(res) : "f"(hi), "f"(lo));
  return static_cast<unsigned int>(res & 0xFFu);
}
__device__ __forceinline__ void tc_mma_m16n8k64_nvfp4(
    float d[4],
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    unsigned int sfa, unsigned int sfb) {
  asm volatile(
    "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}
"""

_QUANT_MXFP8_BODY = """
#include <cuda_fp16.h>
#include <cuda_fp8.h>
extern "C" __global__ void __launch_bounds__(256) {name}(
    unsigned int* __restrict__ out_q4,
    unsigned char* __restrict__ out_sc,
    const {in_ct}* __restrict__ x{pb_param}) {{
  constexpr int M_ROWS = {m_rows};
  constexpr int I = {I};
  constexpr int N_BLK32 = I / 32;
  constexpr int I4 = I / 4;
  constexpr int ROWS_PER_TOK = {rows_per_tok};
  int row = blockIdx.x;
  int m_eff = {m_eff_expr};
  if (row >= m_eff) return;
  int tid = threadIdx.x;
  int blk32 = blockIdx.y * 32 + (tid >> 3);
  if (blk32 >= N_BLK32) return;
  int lane8 = tid & 7;
  unsigned long long off4 = (unsigned long long)row * I4 + blk32 * 8 + lane8;
  float v0, v1, v2, v3;
  {load4_stmt}
  float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
  float s_req = amax * (1.0f / 448.0f);
  unsigned int ue;
  if (s_req <= 0.0f) {{
    ue = 127u;
  }} else {{
    unsigned int u = __float_as_uint(s_req);
    ue = ((u >> 23) & 0xFFu) + (((u & 0x7FFFFFu) != 0u) ? 1u : 0u);
    if (ue < 1u) ue = 1u;
    if (ue > 253u) ue = 253u;
  }}
  float inv = __uint_as_float((254u - ue) << 23);
  unsigned int q0 = static_cast<unsigned int>(__nv_cvt_float_to_fp8(v0 * inv, __NV_SATFINITE, __NV_E4M3));
  unsigned int q1 = static_cast<unsigned int>(__nv_cvt_float_to_fp8(v1 * inv, __NV_SATFINITE, __NV_E4M3));
  unsigned int q2 = static_cast<unsigned int>(__nv_cvt_float_to_fp8(v2 * inv, __NV_SATFINITE, __NV_E4M3));
  unsigned int q3 = static_cast<unsigned int>(__nv_cvt_float_to_fp8(v3 * inv, __NV_SATFINITE, __NV_E4M3));
  out_q4[off4] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
  if (lane8 == 0) out_sc[(unsigned long long)row * N_BLK32 + blk32] = static_cast<unsigned char>(ue);
}}
"""

def cuda_quant_mxfp8(x:Tensor, pos_buf:Tensor|None=None, rows_per_tok:int=1) -> tuple[Tensor, Tensor]:
  I = int(x.shape[-1])
  assert I % 64 == 0
  m_rows = int(x.numel()) // I
  m_tok = m_rows // rows_per_tok
  dev = x.device
  assert isinstance(dev, str)
  is_f16 = (x.dtype == dtypes.half)
  x_c = _as_contig(x, dtypes.half if is_f16 else dtypes.float32)
  has_pb = pos_buf is not None
  name = f"cuda_quant_mxfp8_v4_{'f16' if is_f16 else 'f32'}_{m_rows}_{I}_{rows_per_tok}_{int(has_pb)}"
  pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
  m_eff_expr = f"min({m_tok}, pos_buf[1]) * ROWS_PER_TOK" if has_pb else "M_ROWS"
  if is_f16:
    in_ct = "uint2"
    load4_stmt = (
      "uint2 _h4 = x[off4];\n"
      "  const __half2* _hp = reinterpret_cast<const __half2*>(&_h4);\n"
      "  float2 _a = __half22float2(_hp[0]); float2 _b = __half22float2(_hp[1]);\n"
      "  v0 = _a.x; v1 = _a.y; v2 = _b.x; v3 = _b.y;"
    )
  else:
    in_ct = "float4"
    load4_stmt = "float4 _f4 = x[off4]; v0 = _f4.x; v1 = _f4.y; v2 = _f4.z; v3 = _f4.w;"
  src = _QUANT_MXFP8_BODY.format(
    name=name, in_ct=in_ct, m_rows=m_rows, I=I, rows_per_tok=rows_per_tok,
    pb_param=pb_param, m_eff_expr=m_eff_expr, load4_stmt=load4_stmt)
  lib = _compile_cuda(dev, name, src)
  g0 = ceildiv(I // 32, 32)
  est = Estimates(ops=m_rows * I * 4, mem=m_rows * I * (3 if is_f16 else 5) + m_rows * (I // 32))
  out_q = Tensor.empty((m_rows, I), dtype=dtypes.uint8, device=dev)
  out_sc = Tensor.empty((m_rows, I // 32), dtype=dtypes.uint8, device=dev)
  extra: list[Tensor] = [pos_buf] if has_pb and pos_buf is not None else []

  def fxn(*uops:UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(m_rows, "gidx0")
    gidx1 = UOp.special(g0, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  res = out_q.custom_kernel(out_sc, x_c, *extra, fxn=fxn)
  return res[0], res[1]

_QUANT_NVFP4_BODY = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    uint2* __restrict__ out_q8,
    unsigned char* __restrict__ out_sc,
    const {in_ct}* __restrict__ x{pb_param}) {{
  constexpr int M_ROWS = {m_rows};
  constexpr int I = {I};
  constexpr int KB = I / 16;
  constexpr int ROWS_PER_TOK = {rows_per_tok};
  int row = blockIdx.x;
  int m_eff = {m_eff_expr};
  if (row >= m_eff) return;
  int blk = blockIdx.y * 256 + threadIdx.x;
  if (blk >= KB) return;
  float f[16];
  {load16_stmt}
  float amax = 0.0f;
  #pragma unroll
  for (int i = 0; i < 16; i++) amax = fmaxf(amax, fabsf(f[i]));
  float s_raw = fminf(amax * (1.0f / 6.0f), 448.0f);
  unsigned char sc_b = 0u;
  float inv = 0.0f;
  if (s_raw > 0.0f) {{
    sc_b = static_cast<unsigned char>(__nv_cvt_float_to_fp8(s_raw, __NV_SATFINITE, __NV_E4M3));
    if ((sc_b & 0x7Fu) == 0x7Fu) sc_b = 0x7Eu;
    float sc_val = decode_e4m3(sc_b) * 2.0f;
    if (sc_val > 0.0f) inv = 1.0f / sc_val;
  }}
  unsigned int b0 = f2_to_fp4x2(f[0] * inv, f[1] * inv);
  unsigned int b1 = f2_to_fp4x2(f[2] * inv, f[3] * inv);
  unsigned int b2 = f2_to_fp4x2(f[4] * inv, f[5] * inv);
  unsigned int b3 = f2_to_fp4x2(f[6] * inv, f[7] * inv);
  unsigned int b4 = f2_to_fp4x2(f[8] * inv, f[9] * inv);
  unsigned int b5 = f2_to_fp4x2(f[10] * inv, f[11] * inv);
  unsigned int b6 = f2_to_fp4x2(f[12] * inv, f[13] * inv);
  unsigned int b7 = f2_to_fp4x2(f[14] * inv, f[15] * inv);
  unsigned int w0 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
  unsigned int w1 = b4 | (b5 << 8) | (b6 << 16) | (b7 << 24);
  out_q8[(unsigned long long)row * KB + blk] = make_uint2(w0, w1);
  out_sc[(unsigned long long)row * KB + blk] = sc_b;
}}
"""

def cuda_quant_nvfp4(x:Tensor, pos_buf:Tensor|None=None, rows_per_tok:int=1) -> tuple[Tensor, Tensor]:
  I = int(x.shape[-1])
  assert I % 64 == 0
  m_rows = int(x.numel()) // I
  m_tok = m_rows // rows_per_tok
  dev = x.device
  assert isinstance(dev, str)
  is_f16 = (x.dtype == dtypes.half)
  x_c = _as_contig(x, dtypes.half if is_f16 else dtypes.float32)
  has_pb = pos_buf is not None
  name = f"cuda_quant_nvfp4_{'f16' if is_f16 else 'f32'}_{m_rows}_{I}_{rows_per_tok}_{int(has_pb)}"
  pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
  m_eff_expr = f"min({m_tok}, pos_buf[1]) * ROWS_PER_TOK" if has_pb else "M_ROWS"
  if is_f16:
    in_ct = "uint4"
    load16_stmt = (
      "unsigned long long _o = ((unsigned long long)row * KB + blk) * 2;\n"
      "  uint4 _v0 = x[_o]; uint4 _v1 = x[_o + 1];\n"
      "  const __half2* _p0 = reinterpret_cast<const __half2*>(&_v0);\n"
      "  const __half2* _p1 = reinterpret_cast<const __half2*>(&_v1);\n"
      "  #pragma unroll\n"
      "  for (int i = 0; i < 4; i++) {\n"
      "    float2 _a = __half22float2(_p0[i]); float2 _b = __half22float2(_p1[i]);\n"
      "    f[2 * i] = _a.x; f[2 * i + 1] = _a.y; f[8 + 2 * i] = _b.x; f[8 + 2 * i + 1] = _b.y;\n"
      "  }"
    )
  else:
    in_ct = "float4"
    load16_stmt = (
      "unsigned long long _o = ((unsigned long long)row * KB + blk) * 4;\n"
      "  float4 _a0 = x[_o]; float4 _a1 = x[_o + 1]; float4 _a2 = x[_o + 2]; float4 _a3 = x[_o + 3];\n"
      "  f[0]=_a0.x; f[1]=_a0.y; f[2]=_a0.z; f[3]=_a0.w;\n"
      "  f[4]=_a1.x; f[5]=_a1.y; f[6]=_a1.z; f[7]=_a1.w;\n"
      "  f[8]=_a2.x; f[9]=_a2.y; f[10]=_a2.z; f[11]=_a2.w;\n"
      "  f[12]=_a3.x; f[13]=_a3.y; f[14]=_a3.z; f[15]=_a3.w;"
    )
  src = "#include <cuda_fp16.h>\n#include <cuda_fp8.h>\n" + _DECODE_E4M3_HELPER + _NVFP4_TC_MMA_HELPER + _QUANT_NVFP4_BODY.format(
    name=name, in_ct=in_ct, m_rows=m_rows, I=I, rows_per_tok=rows_per_tok,
    pb_param=pb_param, m_eff_expr=m_eff_expr, load16_stmt=load16_stmt)
  lib = _compile_cuda_fp4(dev, name, src)
  g0 = ceildiv(I // 16, 256)
  est = Estimates(ops=m_rows * I * 4, mem=m_rows * I * (2 if is_f16 else 4) + m_rows * (I // 2 + I // 16))
  out_q = Tensor.empty((m_rows, I // 2), dtype=dtypes.uint8, device=dev)
  out_sc = Tensor.empty((m_rows, I // 16), dtype=dtypes.uint8, device=dev)
  extra: list[Tensor] = [pos_buf] if has_pb and pos_buf is not None else []

  def fxn(*uops:UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(m_rows, "gidx0")
    gidx1 = UOp.special(g0, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  res = out_q.custom_kernel(out_sc, x_c, *extra, fxn=fxn)
  return res[0], res[1]

_TC_MMA_HELPER = """
#include <cuda_bf16.h>
__device__ __forceinline__ unsigned int tc_pack_bf16x2(float a, float b) {
  __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const unsigned int*>(&v);
}
__device__ __forceinline__ void ldmatrix_x4(unsigned int &r0, unsigned int &r1, unsigned int &r2, unsigned int &r3, const void* smem_ptr) {
  unsigned int addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_x2(unsigned int &r0, unsigned int &r1, const void* smem_ptr) {
  unsigned int addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\\n"
               : "=r"(r0), "=r"(r1) : "r"(addr));
}
__device__ __forceinline__ void tc_mma_m16n8k16(float (&d)[4], unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
                                                unsigned int b0, unsigned int b1) {
  asm volatile(
    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
"""

_NVFP4_SW_DOT = """
__device__ __forceinline__ float decode_fp4(unsigned int nib) {
  unsigned int m = nib & 7u;
  int mag = (m < 4u) ? int(m) : int((4u + ((m & 1u) << 1)) << ((m >> 1) - 2u));
  return (nib & 8u) ? -float(mag) : float(mag);
}
__device__ __forceinline__ float dot_nvfp4_sub(unsigned int q0, unsigned int q1,
                                               float4 xa, float4 xb, float4 xc, float4 xd) {
  float s = 0.0f;
  s = fmaf(decode_fp4(q0 & 15u), xa.x, s);
  s = fmaf(decode_fp4((q0 >> 8) & 15u), xa.y, s);
  s = fmaf(decode_fp4((q0 >> 16) & 15u), xa.z, s);
  s = fmaf(decode_fp4((q0 >> 24) & 15u), xa.w, s);
  s = fmaf(decode_fp4(q1 & 15u), xb.x, s);
  s = fmaf(decode_fp4((q1 >> 8) & 15u), xb.y, s);
  s = fmaf(decode_fp4((q1 >> 16) & 15u), xb.z, s);
  s = fmaf(decode_fp4((q1 >> 24) & 15u), xb.w, s);
  s = fmaf(decode_fp4((q0 >> 4) & 15u), xc.x, s);
  s = fmaf(decode_fp4((q0 >> 12) & 15u), xc.y, s);
  s = fmaf(decode_fp4((q0 >> 20) & 15u), xc.z, s);
  s = fmaf(decode_fp4((q0 >> 28) & 15u), xc.w, s);
  s = fmaf(decode_fp4((q1 >> 4) & 15u), xd.x, s);
  s = fmaf(decode_fp4((q1 >> 12) & 15u), xd.y, s);
  s = fmaf(decode_fp4((q1 >> 20) & 15u), xd.z, s);
  s = fmaf(decode_fp4((q1 >> 28) & 15u), xd.w, s);
  return s;
}
"""

_NVFP4_HW_DOT = _HW_FP4_HELPER + """
__device__ __forceinline__ float dot_nvfp4_sub(unsigned int q0, unsigned int q1,
                                               float4 xa, float4 xb, float4 xc, float4 xd) {
  float2 f0 = hw_fp4x2_to_f2(q0 & 0xFFu);
  float2 f1 = hw_fp4x2_to_f2((q0 >> 8) & 0xFFu);
  float2 f2 = hw_fp4x2_to_f2((q0 >> 16) & 0xFFu);
  float2 f3 = hw_fp4x2_to_f2((q0 >> 24) & 0xFFu);
  float2 f4 = hw_fp4x2_to_f2(q1 & 0xFFu);
  float2 f5 = hw_fp4x2_to_f2((q1 >> 8) & 0xFFu);
  float2 f6 = hw_fp4x2_to_f2((q1 >> 16) & 0xFFu);
  float2 f7 = hw_fp4x2_to_f2((q1 >> 24) & 0xFFu);
  float s = f0.x * xa.x;
  s = fmaf(f0.y, xc.x, s); s = fmaf(f1.x, xa.y, s); s = fmaf(f1.y, xc.y, s);
  s = fmaf(f2.x, xa.z, s); s = fmaf(f2.y, xc.z, s); s = fmaf(f3.x, xa.w, s); s = fmaf(f3.y, xc.w, s);
  s = fmaf(f4.x, xb.x, s); s = fmaf(f4.y, xd.x, s); s = fmaf(f5.x, xb.y, s); s = fmaf(f5.y, xd.y, s);
  s = fmaf(f6.x, xb.z, s); s = fmaf(f6.y, xd.z, s); s = fmaf(f7.x, xb.w, s); s = fmaf(f7.y, xd.w, s);
  return s;
}
"""

_NVFP4_SRC_TMPL = """
__device__ __forceinline__ float decode_e4m3(unsigned int e) {{
  if (e == 0x7Fu) return 0.0f;
  if ((e & 0x78u) == 0u) return float(e & 7u) * (1.0f / 1024.0f);
  unsigned int bits = ((((e >> 3) & 0xFu) + 119u) << 23) | ((e & 7u) << 20);
  return __uint_as_float(bits);
}}

extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out,
    const unsigned int* __restrict__ w_u32,
    const float* __restrict__ x,
    const int* __restrict__ sel{scale_param}) {{
  constexpr int O = {O};
  constexpr int H_OUT = {h_out};
  constexpr int I = {I};
  constexpr int NUM_SUBS = I / 16;
  constexpr int NIT = (NUM_SUBS + 31) / 32;
  constexpr int ROW_U32 = (I / 64) * 9;
  constexpr int X_SHARE = {x_share};
  constexpr float D_MUL = {d_mul}f;
  constexpr int FUSED_SITU = {fused_situ};

  int r = blockIdx.y;
  int eid = sel[r];
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int o0 = FUSED_SITU ? (blockIdx.x * 4 + warp_id) : ((blockIdx.x * 4 + warp_id) * 2);
  int o1 = FUSED_SITU ? (o0 + H_OUT) : (o0 + 1);
  if (FUSED_SITU ? (o0 >= H_OUT) : (o0 >= O)) return;
  bool has1 = FUSED_SITU ? true : (o1 < O);

  const float4* xr4 = reinterpret_cast<const float4*>(x + (unsigned long long)(r / X_SHARE) * I);
  unsigned long long exp_off = (unsigned long long)eid * (unsigned long long)O * ROW_U32;
  const unsigned int* row0 = w_u32 + exp_off + (unsigned long long)o0 * ROW_U32;
  const unsigned int* row1 = has1 ? (w_u32 + exp_off + (unsigned long long)o1 * ROW_U32) : row0;

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (int it = 0; it < NIT; it++) {{
    int sub = lane + it * 32;
    bool valid = (sub < NUM_SUBS);
    float4 xa = valid ? xr4[sub * 4 + 0] : make_float4(0.f, 0.f, 0.f, 0.f);
    float4 xb = valid ? xr4[sub * 4 + 1] : make_float4(0.f, 0.f, 0.f, 0.f);
    float4 xc = valid ? xr4[sub * 4 + 2] : make_float4(0.f, 0.f, 0.f, 0.f);
    float4 xd = valid ? xr4[sub * 4 + 3] : make_float4(0.f, 0.f, 0.f, 0.f);
    int blk_i = sub >> 2;
    int sb = sub & 3;
    int base = blk_i * 9;
    int qoff = base + 1 + sb * 2;

    unsigned int sc0 = (valid && (lane & 3) == 0) ? row0[base] : 0u;
    sc0 = __shfl_sync(0xffffffffu, sc0, lane & ~3);
    unsigned int sc1 = (valid && has1 && (lane & 3) == 0) ? row1[base] : 0u;
    sc1 = __shfl_sync(0xffffffffu, sc1, lane & ~3);

    if (valid) {{
      float d0 = decode_e4m3((sc0 >> (sb * 8)) & 0xFFu) * D_MUL;
      acc0 = fmaf(dot_nvfp4_sub(row0[qoff], row0[qoff + 1], xa, xb, xc, xd), d0, acc0);
      if (has1) {{
        float d1 = decode_e4m3((sc1 >> (sb * 8)) & 0xFFu) * D_MUL;
        acc1 = fmaf(dot_nvfp4_sub(row1[qoff], row1[qoff + 1], xa, xb, xc, xd), d1, acc1);
      }}
    }}
  }}

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {{
    acc0 += __shfl_down_sync(0xffffffffu, acc0, off);
    acc1 += __shfl_down_sync(0xffffffffu, acc1, off);
  }}
  if (lane == 0) {{
    {epilogue}
  }}
}}
"""

def cuda_moe_nvfp4_gemv(w_packed:Tensor, x:Tensor, sel:Tensor, E:int, O:int, I:int, x_share:int,
                        scale:Tensor|None=None, fused_situ:tuple[float, float]|None=None) -> Tensor:
  assert I % 64 == 0 and w_packed.uop.contiguous_view_offset() == 0
  if fused_situ is not None: assert O % 2 == 0
  R = int(sel.numel())
  x_rows = int(x.shape[0])
  dev = w_packed.device
  assert isinstance(dev, str)
  use_hw = _supports_hw_fp4(dev)
  has_scale = scale is not None
  h_out = (O // 2) if fused_situ is not None else O
  name = f"cuda_moe_nvfp4_gemv_{O}_{I}_{x_share}_{int(has_scale)}_{int(use_hw)}_{int(fused_situ is not None)}"
  scale_param = ",\n    const float* __restrict__ exp_scale" if has_scale else ""
  if fused_situ is not None:
    bg, bu = float(fused_situ[0]), float(fused_situ[1])
    sc_line = "float sc = exp_scale[eid]; float g = acc0 * sc, u = acc1 * sc;" if has_scale else "float g = acc0, u = acc1;"
    epilogue = (f"{sc_line}\n"
                f"    float sig = 1.0f / (1.0f + expf(-g));\n"
                f"    out[(unsigned long long)r * H_OUT + o0] = tanhf(g * {repr(1.0/bg)}f) * {repr(bg)}f * sig * tanhf(u * {repr(1.0/bu)}f) * {repr(bu)}f;")
  else:
    sc_line = "float sc = exp_scale[eid]; acc0 *= sc; acc1 *= sc;" if has_scale else ""
    epilogue = f"{sc_line}\n    out[(unsigned long long)r * O + o0] = acc0;\n    if (has1) out[(unsigned long long)r * O + o1] = acc1;"
  src = (_NVFP4_HW_DOT if use_hw else _NVFP4_SW_DOT) + _NVFP4_SRC_TMPL.format(
    name=name, O=O, h_out=h_out, I=I, x_share=x_share, d_mul=2.0 if use_hw else 1.0,
    fused_situ=int(fused_situ is not None), scale_param=scale_param, epilogue=epilogue)
  lib = _compile_cuda_fp4(dev, name, src)
  g0 = ceildiv(h_out, 4) if fused_situ is not None else ceildiv(O, 8)
  est = Estimates(ops=R * O * I * 2, mem=R * O * (I // 64 * 36) + x_rows * I * 4 + R * h_out * 4)

  if has_scale:
    assert scale is not None
    def fxn(out_u:UOp, w_u:UOp, x_u:UOp, sel_u:UOp, sc_u:UOp) -> UOp:
      lidx = UOp.special(128, "lidx0")
      gidx0 = UOp.special(g0, "gidx0")
      gidx1 = UOp.special(R, "gidx1")
      sink = UOp.sink(out_u.base, w_u.base, x_u.base, sel_u.base, sc_u.base, lidx, gidx0, gidx1,
                      arg=KernelInfo(name=name, estimates=est))
      return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))
    out = Tensor.empty((R, h_out), dtype=dtypes.float32, device=dev)
    return out.custom_kernel(w_packed, x, sel, scale, fxn=fxn)[0]

  def fxn_ns(out_u:UOp, w_u:UOp, x_u:UOp, sel_u:UOp) -> UOp:
    lidx = UOp.special(128, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(R, "gidx1")
    sink = UOp.sink(out_u.base, w_u.base, x_u.base, sel_u.base, lidx, gidx0, gidx1,
                    arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  out = Tensor.empty((R, h_out), dtype=dtypes.float32, device=dev)
  return out.custom_kernel(w_packed, x, sel, fxn=fxn_ns)[0]

_MOE_HALF_SRC_TMPL = """
{header}
__device__ __forceinline__ float dot8_{tag}(uint4 w4, float4 xa, float4 xb) {{
  const {vec2}* v = reinterpret_cast<const {vec2}*>(&w4);
  float2 f0 = {to_f2}(v[0]);
  float2 f1 = {to_f2}(v[1]);
  float2 f2 = {to_f2}(v[2]);
  float2 f3 = {to_f2}(v[3]);
  float s = f0.x * xa.x;
  s = fmaf(f0.y, xa.y, s);
  s = fmaf(f1.x, xa.z, s);
  s = fmaf(f1.y, xa.w, s);
  s = fmaf(f2.x, xb.x, s);
  s = fmaf(f2.y, xb.y, s);
  s = fmaf(f3.x, xb.z, s);
  s = fmaf(f3.y, xb.w, s);
  return s;
}}

extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out,
    const uint4* __restrict__ w_u4,
    const float* __restrict__ x,
    const int* __restrict__ sel{pb_param}) {{
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int ROW_U4 = I / 8;
  constexpr int X_SHARE = {x_share};

  int r = blockIdx.x;
  {pb_guard}
  int eid = sel[r];
  if ((unsigned int)eid >= {E}u) return;
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int o0 = (blockIdx.y * 4 + warp_id) * 2;
  int o1 = o0 + 1;
  if (o0 >= O) return;
  bool has1 = (o1 < O);

  const float4* xr4 = reinterpret_cast<const float4*>(x + (unsigned long long)(r / X_SHARE) * I);
  unsigned long long exp_off = (unsigned long long)eid * (unsigned long long)O * ROW_U4;
  const uint4* row0 = w_u4 + exp_off + (unsigned long long)o0 * ROW_U4;
  const uint4* row1 = has1 ? (row0 + ROW_U4) : row0;

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (int j = lane; j < ROW_U4; j += 32) {{
    float4 xa = xr4[j * 2 + 0];
    float4 xb = xr4[j * 2 + 1];
    acc0 += dot8_{tag}(row0[j], xa, xb);
    if (has1) acc1 += dot8_{tag}(row1[j], xa, xb);
  }}

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {{
    acc0 += __shfl_down_sync(0xffffffffu, acc0, off);
    acc1 += __shfl_down_sync(0xffffffffu, acc1, off);
  }}
  if (lane == 0) {{
    out[(unsigned long long)r * O + o0] = acc0;
    if (has1) out[(unsigned long long)r * O + o1] = acc1;
  }}
}}
"""

def _half_traits(dt:DType) -> tuple[str, str, str, str]:
  if dt == dtypes.bfloat16: return "#include <cuda_bf16.h>", "bf16", "__nv_bfloat162", "__bfloat1622float2"
  return "#include <cuda_fp16.h>", "f16", "__half2", "__half22float2"

def cuda_moe_bf16_gemv(w_buf:Tensor, native_dt:DType, x:Tensor, sel:Tensor, E:int, O:int, I:int, x_share:int,
                       pos_buf:Tensor|None=None, k_per_tok:int=8) -> Tensor:
  assert I % 8 == 0 and native_dt in (dtypes.bfloat16, dtypes.float16)
  R = int(sel.numel())
  x_rows = int(x.shape[0])
  dev = w_buf.device
  assert isinstance(dev, str)
  header, tag, vec2, to_f2 = _half_traits(native_dt)
  has_pb = pos_buf is not None
  pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
  pb_guard = f"if (r >= pos_buf[1] * {k_per_tok}) return;" if has_pb else ""
  name = f"cuda_moe_{tag}_gemv_{E}_{O}_{I}_{x_share}_{int(has_pb)}_{k_per_tok}"
  src = _MOE_HALF_SRC_TMPL.format(header=header, tag=tag, vec2=vec2, to_f2=to_f2, name=name, E=E, O=O, I=I, x_share=x_share,
                                  pb_param=pb_param, pb_guard=pb_guard)
  lib = _compile_cuda(dev, name, src)
  g0 = ceildiv(O, 8)
  est = Estimates(ops=R * O * I * 2, mem=R * O * I * 2 + x_rows * I * 4 + R * O * 4)
  extra: list[Tensor] = [pos_buf] if has_pb and pos_buf is not None else []

  def fxn(*uops:UOp) -> UOp:
    lidx = UOp.special(128, "lidx0")
    gidx0 = UOp.special(R, "gidx0")
    gidx1 = UOp.special(g0, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1,
                    arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  out = Tensor.empty((R, O), dtype=dtypes.float32, device=dev)
  return out.custom_kernel(w_buf, x, sel, *extra, fxn=fxn)[0]

_DENSE_HALF_SRC_TMPL = """
{header}
__device__ __forceinline__ float dot8_{tag}(uint4 w4, float4 xa, float4 xb) {{
  const {vec2}* v = reinterpret_cast<const {vec2}*>(&w4);
  float2 f0 = {to_f2}(v[0]);
  float2 f1 = {to_f2}(v[1]);
  float2 f2 = {to_f2}(v[2]);
  float2 f3 = {to_f2}(v[3]);
  float s = f0.x * xa.x;
  s = fmaf(f0.y, xa.y, s);
  s = fmaf(f1.x, xa.z, s);
  s = fmaf(f1.y, xa.w, s);
  s = fmaf(f2.x, xb.x, s);
  s = fmaf(f2.y, xb.y, s);
  s = fmaf(f3.x, xb.z, s);
  s = fmaf(f3.y, xb.w, s);
  return s;
}}

extern "C" __global__ void __launch_bounds__({threads}) {name}(
    float* __restrict__ out,
    const uint4* __restrict__ w_u4,
    const float* __restrict__ x) {{
  constexpr int TOKENS = {tokens};
  constexpr int M_BLK = {m_blk};
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int ROW_U4 = I / 8;
  constexpr int WARPS = {warps};
  constexpr int ROWS_PER_WARP = {rpw};
  constexpr int X_STRIDE_MUL = {x_stride_mul};
  constexpr int X_SLOT = {x_slot};

  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int o_base = (blockIdx.x * WARPS + warp_id) * ROWS_PER_WARP;
  if (o_base >= O) return;
  int t_base = blockIdx.y * M_BLK;
  if (t_base >= TOKENS) return;

  const float4* x4 = reinterpret_cast<const float4*>(x);
  float acc[ROWS_PER_WARP][M_BLK];
  #pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; r++) {{
    #pragma unroll
    for (int t = 0; t < M_BLK; t++) acc[r][t] = 0.0f;
  }}

  for (int j = lane; j < ROW_U4; j += 32) {{
    if constexpr (TOKENS == 1) {{
      const float4* xt = x4 + (unsigned long long)X_SLOT * (ROW_U4 * 2);
      float4 xa = xt[j * 2 + 0];
      float4 xb = xt[j * 2 + 1];
      #pragma unroll
      for (int r = 0; r < ROWS_PER_WARP; r++) {{
        int o = o_base + r;
        if (o < O) acc[r][0] += dot8_{tag}(w_u4[(unsigned long long)o * ROW_U4 + j], xa, xb);
      }}
    }} else {{
      #pragma unroll
      for (int r = 0; r < ROWS_PER_WARP; r++) {{
        int o = o_base + r;
        if (o < O) {{
          uint4 w4 = w_u4[(unsigned long long)o * ROW_U4 + j];
          const {vec2}* v = reinterpret_cast<const {vec2}*>(&w4);
          float2 f0 = {to_f2}(v[0]);
          float2 f1 = {to_f2}(v[1]);
          float2 f2 = {to_f2}(v[2]);
          float2 f3 = {to_f2}(v[3]);
          #pragma unroll
          for (int t = 0; t < M_BLK; t++) {{
            int tm = t_base + t;
            if (tm < TOKENS) {{
              const float4* xt = x4 + ((unsigned long long)tm * X_STRIDE_MUL + X_SLOT) * (ROW_U4 * 2);
              float4 xa = xt[j * 2 + 0], xb = xt[j * 2 + 1];
              float s = f0.x * xa.x;
              s = fmaf(f0.y, xa.y, s); s = fmaf(f1.x, xa.z, s); s = fmaf(f1.y, xa.w, s);
              s = fmaf(f2.x, xb.x, s); s = fmaf(f2.y, xb.y, s); s = fmaf(f3.x, xb.z, s); s = fmaf(f3.y, xb.w, s);
              acc[r][t] += s;
            }}
          }}
        }}
      }}
    }}
  }}

  #pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; r++) {{
    int o = o_base + r;
    if (o < O) {{
      #pragma unroll
      for (int t = 0; t < M_BLK; t++) {{
        int tm = t_base + t;
        if (tm < TOKENS) {{
          float v = acc[r][t];
          #pragma unroll
          for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
          if (lane == 0) out[(unsigned long long)tm * O + o] = v;
        }}
      }}
    }}
  }}
}}
"""

def cuda_dense_bf16_gemv(w_buf:Tensor, native_dt:DType, x:Tensor, tokens:int, O:int, I:int,
                         x_stride_mul:int=1, x_slot:int=0) -> Tensor:
  assert I % 8 == 0 and 1 <= tokens <= 64 and native_dt in (dtypes.bfloat16, dtypes.float16)
  assert 0 <= x_slot < x_stride_mul
  dev = w_buf.device
  assert isinstance(dev, str)
  header, tag, vec2, to_f2 = _half_traits(native_dt)
  m_blk = min(tokens, 8)
  warps = 2 if O <= 128 else 4
  rpw = 1 if (O <= 256 or m_blk > 2) else 2
  threads = warps * 32
  name = f"cuda_dense_{tag}_gemv_t{tokens}_mb{m_blk}_{O}_{I}" + (f"_s{x_stride_mul}_{x_slot}" if x_stride_mul > 1 else "")
  src = _DENSE_HALF_SRC_TMPL.format(header=header, tag=tag, vec2=vec2, to_f2=to_f2, name=name,
                                    tokens=tokens, m_blk=m_blk, O=O, I=I, warps=warps, rpw=rpw, threads=threads,
                                    x_stride_mul=x_stride_mul, x_slot=x_slot)
  lib = _compile_cuda(dev, name, src)
  g0 = ceildiv(O, warps * rpw)
  g1 = ceildiv(tokens, m_blk)
  est = Estimates(ops=tokens * O * I * 2, mem=O * I * 2 + tokens * I * 4 + tokens * O * 4)

  def fxn(out_u:UOp, w_u:UOp, x_u:UOp) -> UOp:
    lidx = UOp.special(threads, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(g1, "gidx1")
    sink = UOp.sink(out_u.base, w_u.base, x_u.base, lidx, gidx0, gidx1,
                    arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  out = Tensor.empty((tokens, O), dtype=dtypes.float32, device=dev)
  return out.custom_kernel(w_buf, x, fxn=fxn)[0]

_QUANT_FP8_SRC_TMPL = """
{header}
#include <cuda_fp8.h>
extern "C" __global__ void __launch_bounds__(128) {name}(
    uint2* __restrict__ out_fp8,
    float* __restrict__ out_scale,
    const uint4* __restrict__ w_u4) {{
  constexpr int ROWS = {rows};
  constexpr int I = {I};
  constexpr int ROW_U4 = I / 8;

  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * 4 + warp_id;
  if (row >= ROWS) return;

  const uint4* src = w_u4 + (unsigned long long)row * ROW_U4;
  float max_abs = 0.0f;
  for (int j = lane; j < ROW_U4; j += 32) {{
    uint4 w4 = src[j];
    const {vec2}* v = reinterpret_cast<const {vec2}*>(&w4);
    float2 f0 = {to_f2}(v[0]);
    float2 f1 = {to_f2}(v[1]);
    float2 f2 = {to_f2}(v[2]);
    float2 f3 = {to_f2}(v[3]);
    max_abs = fmaxf(max_abs, fmaxf(fabsf(f0.x), fabsf(f0.y)));
    max_abs = fmaxf(max_abs, fmaxf(fabsf(f1.x), fabsf(f1.y)));
    max_abs = fmaxf(max_abs, fmaxf(fabsf(f2.x), fabsf(f2.y)));
    max_abs = fmaxf(max_abs, fmaxf(fabsf(f3.x), fabsf(f3.y)));
  }}
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {{
    max_abs = fmaxf(max_abs, __shfl_xor_sync(0xffffffffu, max_abs, off));
  }}
  float scale = fmaxf(max_abs * (1.0f / 448.0f), 1e-12f);
  float inv_scale = 1.0f / scale;
  if (lane == 0) out_scale[row] = scale;

  uint2* dst = out_fp8 + (unsigned long long)row * ROW_U4;
  for (int j = lane; j < ROW_U4; j += 32) {{
    uint4 w4 = src[j];
    const {vec2}* v = reinterpret_cast<const {vec2}*>(&w4);
    float2 f0 = {to_f2}(v[0]);
    float2 f1 = {to_f2}(v[1]);
    float2 f2 = {to_f2}(v[2]);
    float2 f3 = {to_f2}(v[3]);
    unsigned int b0 = __nv_fp8_e4m3(f0.x * inv_scale).__x;
    unsigned int b1 = __nv_fp8_e4m3(f0.y * inv_scale).__x;
    unsigned int b2 = __nv_fp8_e4m3(f1.x * inv_scale).__x;
    unsigned int b3 = __nv_fp8_e4m3(f1.y * inv_scale).__x;
    unsigned int b4 = __nv_fp8_e4m3(f2.x * inv_scale).__x;
    unsigned int b5 = __nv_fp8_e4m3(f2.y * inv_scale).__x;
    unsigned int b6 = __nv_fp8_e4m3(f3.x * inv_scale).__x;
    unsigned int b7 = __nv_fp8_e4m3(f3.y * inv_scale).__x;
    uint2 packed;
    packed.x = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    packed.y = b4 | (b5 << 8) | (b6 << 16) | (b7 << 24);
    dst[j] = packed;
  }}
}}
"""

def quantize_bf16_to_fp8_rowwise(w_buf:Tensor, native_dt:DType, rows:int, I:int) -> tuple[Tensor, Tensor]:
  assert I % 16 == 0 and native_dt in (dtypes.bfloat16, dtypes.float16)
  dev = w_buf.device
  assert isinstance(dev, str)
  header, tag, vec2, to_f2 = _half_traits(native_dt)
  name = f"cuda_quant_{tag}_to_fp8_{rows}_{I}"
  src = _QUANT_FP8_SRC_TMPL.format(header=header, vec2=vec2, to_f2=to_f2, name=name, rows=rows, I=I)
  lib = _compile_cuda(dev, name, src)
  g0 = ceildiv(rows, 4)
  est = Estimates(ops=rows * I * 4, mem=rows * I * 3 + rows * 4)

  def fxn(out_fp8_u:UOp, out_sc_u:UOp, w_u:UOp) -> UOp:
    lidx = UOp.special(128, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    sink = UOp.sink(out_fp8_u.base, out_sc_u.base, w_u.base, lidx, gidx0,
                    arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  out_fp8 = Tensor.empty((rows, I), dtype=dtypes.uint8, device=dev)
  out_scale = Tensor.empty((rows,), dtype=dtypes.float32, device=dev)
  res = out_fp8.custom_kernel(out_scale, w_buf, fxn=fxn)
  return res[0], res[1]

_FP8_DOT16_HELPER = """
#include <cuda_fp8.h>
__device__ __forceinline__ float dot16_fp8(uint4 w4, float4 xa, float4 xb, float4 xc, float4 xd) {
  const __nv_fp8x2_e4m3* p = reinterpret_cast<const __nv_fp8x2_e4m3*>(&w4);
  float2 f0 = static_cast<float2>(p[0]);
  float2 f1 = static_cast<float2>(p[1]);
  float2 f2 = static_cast<float2>(p[2]);
  float2 f3 = static_cast<float2>(p[3]);
  float2 f4 = static_cast<float2>(p[4]);
  float2 f5 = static_cast<float2>(p[5]);
  float2 f6 = static_cast<float2>(p[6]);
  float2 f7 = static_cast<float2>(p[7]);
  float s = f0.x * xa.x;
  s = fmaf(f0.y, xa.y, s);
  s = fmaf(f1.x, xa.z, s);
  s = fmaf(f1.y, xa.w, s);
  s = fmaf(f2.x, xb.x, s);
  s = fmaf(f2.y, xb.y, s);
  s = fmaf(f3.x, xb.z, s);
  s = fmaf(f3.y, xb.w, s);
  s = fmaf(f4.x, xc.x, s);
  s = fmaf(f4.y, xc.y, s);
  s = fmaf(f5.x, xc.z, s);
  s = fmaf(f5.y, xc.w, s);
  s = fmaf(f6.x, xd.x, s);
  s = fmaf(f6.y, xd.y, s);
  s = fmaf(f7.x, xd.z, s);
  s = fmaf(f7.y, xd.w, s);
  return s;
}
"""

_DENSE_FP8_BODY = """
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out,
    const uint4* __restrict__ w_u4,
    const float* __restrict__ row_scale,
    const float* __restrict__ x) {{
  constexpr int TOKENS = {tokens};
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int ROW_U4 = I / 16;
  constexpr int ROWS_PER_WARP = {rpw};

  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int o_base = (blockIdx.x * 4 + warp_id) * ROWS_PER_WARP;
  if (o_base >= O) return;

  const float4* x4 = reinterpret_cast<const float4*>(x);
  float acc[ROWS_PER_WARP][TOKENS];
  #pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; r++) {{
    #pragma unroll
    for (int t = 0; t < TOKENS; t++) acc[r][t] = 0.0f;
  }}

  for (int j = lane; j < ROW_U4; j += 32) {{
    if (TOKENS == 1) {{
      float4 xa = x4[j * 4 + 0];
      float4 xb = x4[j * 4 + 1];
      float4 xc = x4[j * 4 + 2];
      float4 xd = x4[j * 4 + 3];
      #pragma unroll
      for (int r = 0; r < ROWS_PER_WARP; r++) {{
        int o = o_base + r;
        if (o < O) acc[r][0] += dot16_fp8(w_u4[(unsigned long long)o * ROW_U4 + j], xa, xb, xc, xd);
      }}
    }} else {{
      #pragma unroll
      for (int r = 0; r < ROWS_PER_WARP; r++) {{
        int o = o_base + r;
        if (o < O) {{
          uint4 w4 = w_u4[(unsigned long long)o * ROW_U4 + j];
          const __nv_fp8x2_e4m3* p = reinterpret_cast<const __nv_fp8x2_e4m3*>(&w4);
          float2 f0 = static_cast<float2>(p[0]);
          float2 f1 = static_cast<float2>(p[1]);
          float2 f2 = static_cast<float2>(p[2]);
          float2 f3 = static_cast<float2>(p[3]);
          float2 f4 = static_cast<float2>(p[4]);
          float2 f5 = static_cast<float2>(p[5]);
          float2 f6 = static_cast<float2>(p[6]);
          float2 f7 = static_cast<float2>(p[7]);
          #pragma unroll
          for (int t = 0; t < TOKENS; t++) {{
            const float4* xt = x4 + (unsigned long long)t * (ROW_U4 * 4);
            float4 xa = xt[j * 4 + 0], xb = xt[j * 4 + 1], xc = xt[j * 4 + 2], xd = xt[j * 4 + 3];
            float s = f0.x * xa.x;
            s = fmaf(f0.y, xa.y, s); s = fmaf(f1.x, xa.z, s); s = fmaf(f1.y, xa.w, s);
            s = fmaf(f2.x, xb.x, s); s = fmaf(f2.y, xb.y, s); s = fmaf(f3.x, xb.z, s); s = fmaf(f3.y, xb.w, s);
            s = fmaf(f4.x, xc.x, s); s = fmaf(f4.y, xc.y, s); s = fmaf(f5.x, xc.z, s); s = fmaf(f5.y, xc.w, s);
            s = fmaf(f6.x, xd.x, s); s = fmaf(f6.y, xd.y, s); s = fmaf(f7.x, xd.z, s); s = fmaf(f7.y, xd.w, s);
            acc[r][t] += s;
          }}
        }}
      }}
    }}
  }}

  #pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; r++) {{
    int o = o_base + r;
    if (o < O) {{
      float sc = row_scale[o];
      #pragma unroll
      for (int t = 0; t < TOKENS; t++) {{
        float v = acc[r][t];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) out[(unsigned long long)t * O + o] = v * sc;
      }}
    }}
  }}
}}
"""

def cuda_dense_fp8_gemv(w_fp8:Tensor, row_scale:Tensor, x:Tensor, tokens:int, O:int, I:int) -> Tensor:
  assert I % 16 == 0 and 1 <= tokens <= 8
  dev = w_fp8.device
  assert isinstance(dev, str)
  rpw = 2 if tokens <= 2 else 1
  name = f"cuda_dense_fp8_gemv_t{tokens}_{O}_{I}"
  src = _FP8_DOT16_HELPER + _DENSE_FP8_BODY.format(name=name, tokens=tokens, O=O, I=I, rpw=rpw)
  lib = _compile_cuda(dev, name, src)
  g0 = ceildiv(O, 4 * rpw)
  est = Estimates(ops=tokens * O * I * 2, mem=O * I + O * 4 + tokens * I * 4 + tokens * O * 4)

  def fxn(out_u:UOp, w_u:UOp, sc_u:UOp, x_u:UOp) -> UOp:
    lidx = UOp.special(128, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    sink = UOp.sink(out_u.base, w_u.base, sc_u.base, x_u.base, lidx, gidx0,
                    arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  out = Tensor.empty((tokens, O), dtype=dtypes.float32, device=dev)
  return out.custom_kernel(w_fp8, row_scale, x, fxn=fxn)[0]

_DENSE_FP8_QKVGR_BODY = """
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out,
    const uint4* __restrict__ w_u4,
    const float* __restrict__ row_scale,
    const float* __restrict__ x_qkv) {{
  constexpr int TOKENS = {tokens};
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int ROW_U4 = I / 16;
  constexpr int ROWS_PER_WARP = {rpw};
  constexpr int K_OFF = {k_off};
  constexpr int V_OFF = {v_off};
  constexpr int G_OFF = {g_off};

  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int o_base = (blockIdx.x * 4 + warp_id) * ROWS_PER_WARP;
  if (o_base >= O) return;

  const float4* x4 = reinterpret_cast<const float4*>(x_qkv);
  float acc[ROWS_PER_WARP][TOKENS];
  #pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; r++) {{
    #pragma unroll
    for (int t = 0; t < TOKENS; t++) acc[r][t] = 0.0f;
  }}

  for (int j = lane; j < ROW_U4; j += 32) {{
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; r++) {{
      int o = o_base + r;
      if (o < O) {{
        int src_idx = (o >= K_OFF && o < V_OFF) ? 1 : ((o >= V_OFF && o < G_OFF) ? 2 : 0);
        uint4 w4 = w_u4[(unsigned long long)o * ROW_U4 + j];
        if (TOKENS == 1) {{
          const float4* xt = x4 + (unsigned long long)src_idx * (ROW_U4 * 4);
          acc[r][0] += dot16_fp8(w4, xt[j * 4 + 0], xt[j * 4 + 1], xt[j * 4 + 2], xt[j * 4 + 3]);
        }} else {{
          const __nv_fp8x2_e4m3* p = reinterpret_cast<const __nv_fp8x2_e4m3*>(&w4);
          float2 f0 = static_cast<float2>(p[0]);
          float2 f1 = static_cast<float2>(p[1]);
          float2 f2 = static_cast<float2>(p[2]);
          float2 f3 = static_cast<float2>(p[3]);
          float2 f4 = static_cast<float2>(p[4]);
          float2 f5 = static_cast<float2>(p[5]);
          float2 f6 = static_cast<float2>(p[6]);
          float2 f7 = static_cast<float2>(p[7]);
          #pragma unroll
          for (int t = 0; t < TOKENS; t++) {{
            const float4* xt = x4 + ((unsigned long long)t * 3 + src_idx) * (ROW_U4 * 4);
            float4 xa = xt[j * 4 + 0], xb = xt[j * 4 + 1], xc = xt[j * 4 + 2], xd = xt[j * 4 + 3];
            float s = f0.x * xa.x;
            s = fmaf(f0.y, xa.y, s); s = fmaf(f1.x, xa.z, s); s = fmaf(f1.y, xa.w, s);
            s = fmaf(f2.x, xb.x, s); s = fmaf(f2.y, xb.y, s); s = fmaf(f3.x, xb.z, s); s = fmaf(f3.y, xb.w, s);
            s = fmaf(f4.x, xc.x, s); s = fmaf(f4.y, xc.y, s); s = fmaf(f5.x, xc.z, s); s = fmaf(f5.y, xc.w, s);
            s = fmaf(f6.x, xd.x, s); s = fmaf(f6.y, xd.y, s); s = fmaf(f7.x, xd.z, s); s = fmaf(f7.y, xd.w, s);
            acc[r][t] += s;
          }}
        }}
      }}
    }}
  }}

  #pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; r++) {{
    int o = o_base + r;
    if (o < O) {{
      float sc = row_scale[o];
      #pragma unroll
      for (int t = 0; t < TOKENS; t++) {{
        float v = acc[r][t];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) out[(unsigned long long)t * O + o] = v * sc;
      }}
    }}
  }}
}}
"""

def cuda_dense_fp8_qkvgr_gemv(w_fp8:Tensor, row_scale:Tensor, x_qkv:Tensor, tokens:int, O:int, I:int,
                              k_off:int=3072, v_off:int=4096, g_off:int=5120) -> Tensor:
  assert I % 16 == 0 and 1 <= tokens <= 8
  dev = w_fp8.device
  assert isinstance(dev, str)
  rpw = 2 if tokens <= 2 else 1
  name = f"cuda_dense_fp8_qkvgr_t{tokens}_{O}_{I}_{k_off}_{v_off}_{g_off}"
  src = _FP8_DOT16_HELPER + _DENSE_FP8_QKVGR_BODY.format(
    name=name, tokens=tokens, O=O, I=I, rpw=rpw, k_off=k_off, v_off=v_off, g_off=g_off)
  lib = _compile_cuda(dev, name, src)
  g0 = ceildiv(O, 4 * rpw)
  est = Estimates(ops=tokens * O * I * 2, mem=O * I + O * 4 + tokens * 3 * I * 4 + tokens * O * 4)

  def fxn(out_u:UOp, w_u:UOp, sc_u:UOp, x_u:UOp) -> UOp:
    lidx = UOp.special(128, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    sink = UOp.sink(out_u.base, w_u.base, sc_u.base, x_u.base, lidx, gidx0,
                    arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  out = Tensor.empty((tokens, O), dtype=dtypes.float32, device=dev)
  return out.custom_kernel(w_fp8, row_scale, x_qkv, fxn=fxn)[0]

_MOE_FP8_BODY = """
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out,
    const uint4* __restrict__ w_u4,
    const float* __restrict__ row_scale,
    const float* __restrict__ x,
    const int* __restrict__ sel) {{
  constexpr int O = {O};
  constexpr int H_OUT = {h_out};
  constexpr int I = {I};
  constexpr int ROW_U4 = I / 16;
  constexpr int X_SHARE = {x_share};
  constexpr int FUSED_SITU = {fused_situ};

  int r = blockIdx.y;
  int eid = sel[r];
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int o0 = FUSED_SITU ? (blockIdx.x * 4 + warp_id) : ((blockIdx.x * 4 + warp_id) * 2);
  int o1 = FUSED_SITU ? (o0 + H_OUT) : (o0 + 1);
  if (FUSED_SITU ? (o0 >= H_OUT) : (o0 >= O)) return;
  bool has1 = FUSED_SITU ? true : (o1 < O);

  const float4* xr4 = reinterpret_cast<const float4*>(x + (unsigned long long)(r / X_SHARE) * I);
  unsigned long long exp_off = (unsigned long long)eid * (unsigned long long)O * ROW_U4;
  const uint4* row0 = w_u4 + exp_off + (unsigned long long)o0 * ROW_U4;
  const uint4* row1 = has1 ? (w_u4 + exp_off + (unsigned long long)o1 * ROW_U4) : row0;

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (int j = lane; j < ROW_U4; j += 32) {{
    float4 xa = xr4[j * 4 + 0];
    float4 xb = xr4[j * 4 + 1];
    float4 xc = xr4[j * 4 + 2];
    float4 xd = xr4[j * 4 + 3];
    acc0 += dot16_fp8(row0[j], xa, xb, xc, xd);
    if (has1) acc1 += dot16_fp8(row1[j], xa, xb, xc, xd);
  }}

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {{
    acc0 += __shfl_down_sync(0xffffffffu, acc0, off);
    acc1 += __shfl_down_sync(0xffffffffu, acc1, off);
  }}
  if (lane == 0) {{
    unsigned long long sc_off = (unsigned long long)eid * O;
    {epilogue}
  }}
}}
"""

def cuda_moe_fp8_gemv(w_fp8:Tensor, row_scale:Tensor, x:Tensor, sel:Tensor, E:int, O:int, I:int, x_share:int,
                      fused_situ:tuple[float, float]|None=None) -> Tensor:
  assert I % 16 == 0
  if fused_situ is not None: assert O % 2 == 0
  R = int(sel.numel())
  x_rows = int(x.shape[0])
  dev = w_fp8.device
  assert isinstance(dev, str)
  h_out = (O // 2) if fused_situ is not None else O
  name = f"cuda_moe_fp8_gemv_{O}_{I}_{x_share}_{int(fused_situ is not None)}"
  if fused_situ is not None:
    bg, bu = float(fused_situ[0]), float(fused_situ[1])
    epilogue = (f"float g = acc0 * row_scale[sc_off + o0], u = acc1 * row_scale[sc_off + o1];\n"
                f"    float sig = 1.0f / (1.0f + expf(-g));\n"
                f"    out[(unsigned long long)r * H_OUT + o0] = tanhf(g * {repr(1.0/bg)}f) * {repr(bg)}f * sig * tanhf(u * {repr(1.0/bu)}f) * {repr(bu)}f;")
  else:
    epilogue = "out[(unsigned long long)r * O + o0] = acc0 * row_scale[sc_off + o0];\n    if (has1) out[(unsigned long long)r * O + o1] = acc1 * row_scale[sc_off + o1];"
  src = _FP8_DOT16_HELPER + _MOE_FP8_BODY.format(
    name=name, O=O, h_out=h_out, I=I, x_share=x_share, fused_situ=int(fused_situ is not None), epilogue=epilogue)
  lib = _compile_cuda(dev, name, src)
  g0 = ceildiv(h_out, 4) if fused_situ is not None else ceildiv(O, 8)
  est = Estimates(ops=R * O * I * 2, mem=R * O * I + R * O * 4 + x_rows * I * 4 + R * h_out * 4)

  def fxn(out_u:UOp, w_u:UOp, sc_u:UOp, x_u:UOp, sel_u:UOp) -> UOp:
    lidx = UOp.special(128, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(R, "gidx1")
    sink = UOp.sink(out_u.base, w_u.base, sc_u.base, x_u.base, sel_u.base, lidx, gidx0, gidx1,
                    arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  out = Tensor.empty((R, h_out), dtype=dtypes.float32, device=dev)
  return out.custom_kernel(w_fp8, row_scale, x, sel, fxn=fxn)[0]


# ***************** Stage 2B: Fused MoE, Residual, ShortConv, RelAttention & CUDA Graph *****************

_ROUTER_TOPK_SRC_TMPL = """
extern "C" __global__ void __launch_bounds__(128) {name}(
    int* __restrict__ out_sel,
    float* __restrict__ out_probs,
    const float* __restrict__ logits{bias_param}{pb_param}) {{
  constexpr int E = {E};
  constexpr int K = {K};
  constexpr float ROUTED_SCALE = {routed_scale}f;
  int r = blockIdx.x;
  {pb_guard}
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  bool active = (tid < E);
  float my_s = 0.0f, my_rs = -1e38f;
  if (active) {{
    float x = logits[(unsigned long long)r * E + tid];
    my_s = 1.0f / (1.0f + expf(-x));
    my_rs = {rs_expr};
  }}
  __shared__ float sh_wv[4];
  __shared__ int sh_wi[4];
  __shared__ int sh_pick;
  __shared__ float sh_pick_s;
  int picked[K];
  float picked_s[K];
  float sum_s = 0.0f;
  #pragma unroll
  for (int j = 0; j < K; j++) {{
    float v = active ? my_rs : -1e38f;
    int idx = active ? tid : E;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {{
      float ov = __shfl_down_sync(0xffffffffu, v, off);
      int oi = __shfl_down_sync(0xffffffffu, idx, off);
      if (ov > v || (ov == v && oi < idx)) {{ v = ov; idx = oi; }}
    }}
    if (lane == 0) {{ sh_wv[warp] = v; sh_wi[warp] = idx; }}
    __syncthreads();
    if (tid == 0) {{
      float bv = sh_wv[0];
      int bi = sh_wi[0];
      #pragma unroll
      for (int w = 1; w < 4; w++) {{
        if (sh_wv[w] > bv || (sh_wv[w] == bv && sh_wi[w] < bi)) {{ bv = sh_wv[w]; bi = sh_wi[w]; }}
      }}
      sh_pick = bi;
    }}
    __syncthreads();
    int bi = sh_pick;
    if (tid == bi) {{ sh_pick_s = my_s; active = false; }}
    __syncthreads();
    if (tid == 0) {{
      picked[j] = bi;
      picked_s[j] = sh_pick_s;
      sum_s += sh_pick_s;
    }}
  }}
  if (tid == 0) {{
    float inv_sum = ROUTED_SCALE / sum_s;
    // Match pairwise_topk ascending order: rank (E-K) first, largest last
    #pragma unroll
    for (int j = 0; j < K; j++) {{
      int dst = K - 1 - j;
      out_sel[(unsigned long long)r * K + dst] = picked[j];
      out_probs[(unsigned long long)r * K + dst] = picked_s[j] * inv_sum;
    }}
  }}
}}
"""

def cuda_moe_router_topk(logits:Tensor, bias:Tensor|None, k:int, routed_scale:float,
                         pos_buf:Tensor|None=None) -> tuple[Tensor, Tensor]:
  E = int(logits.shape[-1])
  assert E <= 128 and k <= 16
  B, T = int(logits.shape[0]), int(logits.shape[1])
  R = B * T
  dev = logits.device
  assert isinstance(dev, str)
  has_bias = bias is not None
  has_pb = pos_buf is not None
  name = f"cuda_moe_router_topk_{E}_{k}_{int(has_bias)}_{int(has_pb)}"
  bias_param = ",\n    const float* __restrict__ bias" if has_bias else ""
  pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
  pb_guard = "if (r >= pos_buf[1]) return;" if has_pb else ""
  rs_expr = "my_s + bias[tid]" if has_bias else "my_s"
  src = _ROUTER_TOPK_SRC_TMPL.format(name=name, E=E, K=k, routed_scale=repr(float(routed_scale)),
                                     bias_param=bias_param, pb_param=pb_param, pb_guard=pb_guard, rs_expr=rs_expr)
  lib = _compile_cuda(dev, name, src)
  est = Estimates(ops=R * E * (k + 4), mem=R * (E * 4 + k * 8))
  logits_c = _as_contig(logits, dtypes.float32).reshape(R, E)
  out_sel = Tensor.empty((R, k), dtype=dtypes.int32, device=dev)
  out_probs = Tensor.empty((R, k), dtype=dtypes.float32, device=dev)
  extra: list[Tensor] = []
  if has_bias and bias is not None: extra.append(bias)
  if has_pb and pos_buf is not None: extra.append(pos_buf)

  def fxn(*uops:UOp) -> UOp:
    lidx = UOp.special(128, "lidx0")
    gidx0 = UOp.special(R, "gidx0")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  res = out_sel.custom_kernel(out_probs, logits_c, *extra, fxn=fxn)
  return res[0].reshape(B, T, k), res[1].reshape(B, T, k)

_SITU_SRC_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,
    const float* __restrict__ inp) {{
  constexpr int H = {H};
  constexpr int TOTAL = {total};
  constexpr float BG = {bg}f;
  constexpr float INV_BG = {inv_bg}f;
  constexpr float BU = {bu}f;
  constexpr float INV_BU = {inv_bu}f;
  int idx = blockIdx.x * 256 + threadIdx.x;
  if (idx >= TOTAL) return;
  int r = idx / H;
  int c = idx - r * H;
  float g = inp[(unsigned long long)r * (2 * H) + c];
  float u = inp[(unsigned long long)r * (2 * H) + H + c];
  float sig = 1.0f / (1.0f + expf(-g));
  out[idx] = tanhf(g * INV_BG) * BG * sig * tanhf(u * INV_BU) * BU;
}}
"""

def cuda_situ_act(gate_up:Tensor, beta_gate:float, beta_up:float) -> Tensor:
  H2 = int(gate_up.shape[-1])
  assert H2 % 2 == 0
  H = H2 // 2
  R = int(prod(int(d) for d in gate_up.shape[:-1]))
  total = R * H
  dev = gate_up.device
  assert isinstance(dev, str)
  name = f"cuda_situ_act_{R}_{H}"
  src = _SITU_SRC_TMPL.format(name=name, H=H, total=total, bg=repr(float(beta_gate)), inv_bg=repr(1.0 / float(beta_gate)),
                              bu=repr(float(beta_up)), inv_bu=repr(1.0 / float(beta_up)))
  lib = _compile_cuda(dev, name, src)
  g0 = ceildiv(total, 256)
  est = Estimates(ops=total * 8, mem=total * 12)
  inp_c = _as_contig(gate_up, dtypes.float32).reshape(R, H2)

  def fxn(out_u:UOp, inp_u:UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    sink = UOp.sink(out_u.base, inp_u.base, lidx, gidx0, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  out = Tensor.empty((*gate_up.shape[:-1], H), dtype=dtypes.float32, device=dev)
  return out.custom_kernel(inp_c, fxn=fxn)[0]

_SHORT_CONV_SRC_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,
    float* __restrict__ state,
    const float* __restrict__ x,
    const float* __restrict__ w,
    const int* __restrict__ pos_buf{taps_param}{res_param}{hist_param}) {{
  constexpr int B_SZ = {B};
  constexpr int T_MAX = {T_max};
  constexpr int C = {C};
  constexpr int H_KV = {H_kv};
  constexpr int HD = C / H_KV;
  constexpr float INV_SQRT = {inv_sqrt}f;
  constexpr int HAS_RES = {has_res};
  constexpr int N_IN = {n_in};
  constexpr int N_OUT = {n_out};
  constexpr int N_COPY = {n_copy};
  constexpr int NEW_BLK = {new_blk};

  int c = blockIdx.x * 256 + threadIdx.x;
  if (c >= C) return;
  int b = blockIdx.y;
  int kv_b = (B_SZ == 1) ? pos_buf[3] : ((pos_buf[3] == 2) ? pos_buf[4 + B_SZ + b] : b);
  int pos = (B_SZ > 1 && pos_buf[3] != 0) ? pos_buf[4 + b] : pos_buf[0];
  int n_tok = pos_buf[1];
  if (n_tok > T_MAX) n_tok = T_MAX;
  if (pos < 0) {{
    for (int t = 0; t < n_tok; t++) {{
      unsigned long long bt = (unsigned long long)b * T_MAX + t;
      if (HAS_RES) {{ for (int n = 0; n < N_OUT; n++) out[(bt * N_OUT + n) * C + c] = 0.0f; }}
      else out[bt * C + c] = 0.0f;
    }}
    return;
  }}

  float w0 = w[c * 4 + 0];
  float w1 = w[c * 4 + 1];
  float w2 = w[c * 4 + 2];
  float w3 = w[c * 4 + 3];

  unsigned long long sb = (unsigned long long)kv_b * 3 * C + c;
  float s0 = (pos == 0) ? 0.0f : state[sb + 0 * C];
  float s1 = (pos == 0) ? 0.0f : state[sb + 1 * C];
  float s2 = (pos == 0) ? 0.0f : state[sb + 2 * C];
  int hkv = c / HD;
  {hist_init}

  for (int t = 0; t < n_tok; t++) {{
    unsigned long long bt = (unsigned long long)b * T_MAX + t;
    unsigned long long xidx = bt * C + c;
    float xv = x[xidx];
    {hist_step}
    {taps_load}
    float cv = (w0 + t0) * s0 + (w1 + t1) * s1 + (w2 + t2) * s2 + (w3 + t3) * xv;
    float out_val = (xv + cv) * INV_SQRT;
    {out_store}
    s0 = s1; s1 = s2; s2 = xv;
  }}
  state[sb + 0 * C] = s0;
  state[sb + 1 * C] = s1;
  state[sb + 2 * C] = s2;
}}
"""

_SHORT_CONV_PAR_SRC_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,
    const float* __restrict__ state,
    const float* __restrict__ x,
    const float* __restrict__ w,
    const int* __restrict__ pos_buf{taps_param}{res_param}) {{
  constexpr int B_SZ = {B};
  constexpr int T_MAX = {T_max};
  constexpr int TILE_T = {tile_t};
  constexpr int C = {C};
  constexpr int H_KV = {H_kv};
  constexpr int HD = C / H_KV;
  constexpr float INV_SQRT = {inv_sqrt}f;
  constexpr int HAS_RES = {has_res};
  constexpr int N_IN = {n_in};
  constexpr int N_OUT = {n_out};
  constexpr int N_COPY = {n_copy};
  constexpr int NEW_BLK = {new_blk};

  int c = blockIdx.x * 256 + threadIdx.x;
  if (c >= C) return;
  int t0_tile = blockIdx.y * TILE_T;
  int b = blockIdx.z;
  int kv_b = (B_SZ == 1) ? pos_buf[3] : ((pos_buf[3] == 2) ? pos_buf[4 + B_SZ + b] : b);
  int pos = (B_SZ > 1 && pos_buf[3] != 0) ? pos_buf[4 + b] : pos_buf[0];
  int n_tok = pos_buf[1];
  if (n_tok > T_MAX) n_tok = T_MAX;
  if (pos < 0 || t0_tile >= n_tok) return;
  int t_end = t0_tile + TILE_T;
  if (t_end > n_tok) t_end = n_tok;

  float w0 = w[c * 4 + 0];
  float w1 = w[c * 4 + 1];
  float w2 = w[c * 4 + 2];
  float w3 = w[c * 4 + 3];
  int hkv = c / HD;

  unsigned long long sb = (unsigned long long)kv_b * 3 * C + c;
  unsigned long long xb = (unsigned long long)b * T_MAX;
  auto get_x = [&](int idx) -> float {{
    if (idx >= 0) return x[(xb + idx) * C + c];
    if (pos == 0) return 0.0f;
    return state[sb + (unsigned long long)(idx + 3) * C];
  }};
  float s0 = get_x(t0_tile - 3);
  float s1 = get_x(t0_tile - 2);
  float s2 = get_x(t0_tile - 1);

  for (int t = t0_tile; t < t_end; t++) {{
    unsigned long long bt = xb + t;
    unsigned long long xidx = bt * C + c;
    float xv = x[xidx];
    {taps_load}
    float cv = (w0 + t0) * s0 + (w1 + t1) * s1 + (w2 + t2) * s2 + (w3 + t3) * xv;
    float out_val = (xv + cv) * INV_SQRT;
    {out_store}
    s0 = s1; s1 = s2; s2 = xv;
  }}
}}
"""

_SHORT_CONV_PAR_V4_SRC_TMPL = """
{hdr}extern "C" __global__ void __launch_bounds__(256) {name}(
    {out_ct4}* __restrict__ out4,
    const float4* __restrict__ state4,
    const {x_ct4}* __restrict__ x4,
    const float4* __restrict__ w4,
    const int* __restrict__ pos_buf{res_param}) {{
  constexpr int B_SZ = {B};
  constexpr int T_MAX = {T_max};
  constexpr int TILE_T = {tile_t};
  constexpr int C4 = {C4};
  constexpr float INV_SQRT = {inv_sqrt}f;
  constexpr int N_IN = {n_in};
  constexpr int N_OUT = {n_out};
  constexpr int N_COPY = {n_copy};
  constexpr int NEW_BLK = {new_blk};

  int c4 = blockIdx.x * 256 + threadIdx.x;
  if (c4 >= C4) return;
  int t0_tile = blockIdx.y * TILE_T;
  int b = blockIdx.z;
  int kv_b = (B_SZ == 1) ? pos_buf[3] : ((pos_buf[3] == 2) ? pos_buf[4 + B_SZ + b] : b);
  int pos = (B_SZ > 1 && pos_buf[3] != 0) ? pos_buf[4 + b] : pos_buf[0];
  int n_tok = pos_buf[1];
  if (n_tok > T_MAX) n_tok = T_MAX;
  if (pos < 0 || t0_tile >= n_tok) return;
  int t_end = t0_tile + TILE_T;
  if (t_end > n_tok) t_end = n_tok;

  int c0 = c4 * 4;
  float4 wa = w4[c0 + 0], wb = w4[c0 + 1], wc = w4[c0 + 2], wd = w4[c0 + 3];
  float4 w0 = make_float4(wa.x, wb.x, wc.x, wd.x);
  float4 w1 = make_float4(wa.y, wb.y, wc.y, wd.y);
  float4 w2 = make_float4(wa.z, wb.z, wc.z, wd.z);
  float4 w3 = make_float4(wa.w, wb.w, wc.w, wd.w);

  unsigned long long sb = (unsigned long long)kv_b * 3 * C4 + c4;
  unsigned long long xb = (unsigned long long)b * T_MAX;
  auto get_x = [&](int idx) -> float4 {{
    if (idx >= 0) return {x_load_idx};
    if (pos == 0) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    return state4[sb + (unsigned long long)(idx + 3) * C4];
  }};
  float4 s0 = get_x(t0_tile - 3);
  float4 s1 = get_x(t0_tile - 2);
  float4 s2 = get_x(t0_tile - 1);

  for (int t = t0_tile; t < t_end; t++) {{
    unsigned long long bt = xb + t;
    unsigned long long xidx = bt * C4 + c4;
    float4 xv = {x_load_cur};
    float4 ov = make_float4(
      (xv.x + (w0.x * s0.x + w1.x * s1.x + w2.x * s2.x + w3.x * xv.x)) * INV_SQRT,
      (xv.y + (w0.y * s0.y + w1.y * s1.y + w2.y * s2.y + w3.y * xv.y)) * INV_SQRT,
      (xv.z + (w0.z * s0.z + w1.z * s1.z + w2.z * s2.z + w3.z * xv.z)) * INV_SQRT,
      (xv.w + (w0.w * s0.w + w1.w * s1.w + w2.w * s2.w + w3.w * xv.w)) * INV_SQRT);
    {out_store}
    s0 = s1; s1 = s2; s2 = xv;
  }}
}}
"""

_SHORT_CONV_STATE_UPD_TMPL = """
{x_hdr}extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ state,
    const void* __restrict__ dep_out,
    const {x_ct}* __restrict__ x,
    const int* __restrict__ pos_buf{hist_param}) {{
  constexpr int B_SZ = {B};
  constexpr int T_MAX = {T_max};
  constexpr int C = {C};
  (void)dep_out;
  int c = blockIdx.x * 256 + threadIdx.x;
  if (c >= C) return;
  int b = blockIdx.y;
  int kv_b = (B_SZ == 1) ? pos_buf[3] : ((pos_buf[3] == 2) ? pos_buf[4 + B_SZ + b] : b);
  int pos = (B_SZ > 1 && pos_buf[3] != 0) ? pos_buf[4 + b] : pos_buf[0];
  int n_tok = pos_buf[1];
  if (n_tok > T_MAX) n_tok = T_MAX;
  if (pos < 0 || n_tok <= 0) return;

  unsigned long long sb = (unsigned long long)kv_b * 3 * C + c;
  unsigned long long xb = (unsigned long long)b * T_MAX;
  float os0 = (pos == 0) ? 0.0f : state[sb + 0 * C];
  float os1 = (pos == 0) ? 0.0f : state[sb + 1 * C];
  float os2 = (pos == 0) ? 0.0f : state[sb + 2 * C];
  auto get_x = [&](int idx) -> float {{
    if (idx >= 0) return {x_load_st};
    if (idx == -1) return os2;
    if (idx == -2) return os1;
    return os0;
  }};
  {hist_store}
  state[sb + 0 * C] = get_x(n_tok - 3);
  state[sb + 1 * C] = get_x(n_tok - 2);
  state[sb + 2 * C] = get_x(n_tok - 1);
}}
"""

def cuda_short_conv_step(state:Tensor, x:Tensor, weight_f32:Tensor, pos_buf:Tensor,
                         taps:Tensor|None=None, n_kv_heads:int=8,
                         res_xs:Tensor|None=None, new_block:bool=False,
                         res_last:Tensor|None=None, conv_hist:Tensor|None=None,
                         out_dtype:DType=dtypes.float32) -> Tensor:
  B, T_max, C = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
  dev = x.device
  assert isinstance(dev, str)
  assert not (res_xs is not None and res_last is not None)
  has_taps = taps is not None
  has_res = res_xs is not None
  has_rl = res_last is not None
  n_in = int(res_xs.shape[2]) if res_xs is not None else 1
  n_out = (n_in + 1) if (has_res and new_block) else n_in
  n_copy = n_in if new_block else (n_in - 1)
  inv_sqrt = 1.0 / 3.0 if has_taps else (1.0 / math.sqrt(5.0))
  taps_param = ",\n    const float* __restrict__ taps" if has_taps else ""
  if has_res: res_param = ",\n    const float* __restrict__ res_xs"
  elif has_rl: res_param = ",\n    const float* __restrict__ res_last"
  else: res_param = ""
  if has_taps:
    taps_load = ("unsigned long long tidx = (((unsigned long long)b * T_MAX + t) * H_KV + hkv) * 4;\n"
                 "    float t0 = taps[tidx + 3], t1 = taps[tidx + 2], t2 = taps[tidx + 1], t3 = taps[tidx + 0];")
  else:
    taps_load = "float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;"
  if has_res:
    out_store = ("for (int n = 0; n < N_COPY; n++) out[(bt * N_OUT + n) * C + c] = res_xs[(bt * N_IN + n) * C + c];\n"
                 "    out[(bt * N_OUT + (N_OUT - 1)) * C + c] = NEW_BLK ? out_val : (res_xs[(bt * N_IN + (N_IN - 1)) * C + c] + out_val);")
  elif has_rl:
    out_store = "out[xidx] = res_last[xidx] + out_val;"
  else:
    out_store = "out[xidx] = out_val;"
  g0 = ceildiv(C, 256)
  use_par = T_max > (16 if getenv("FUSE_SHORT_CONV", 1) else 1)
  use_v4 = use_par and (not has_taps) and (C % 4 == 0)
  x_bf16 = int(use_v4 and x.dtype == dtypes.bfloat16)
  rl_bf16 = int(use_v4 and has_rl and res_last is not None and res_last.dtype == dtypes.bfloat16)
  out_bf16 = int(use_v4 and (not has_res) and out_dtype == dtypes.bfloat16)
  est = Estimates(ops=B * T_max * C * 10,
                  mem=B * (T_max * ((n_in + n_out) * 4 + (2 if x_bf16 else 4) if has_res else
                                    ((2 if x_bf16 else 4) + ((2 if rl_bf16 else 4) if has_rl else 0) + (2 if out_bf16 else 4))) + 6 * 4) * C)
  x_c = _as_contig(x, dtypes.bfloat16 if x_bf16 else dtypes.float32)
  out_shape = (B, T_max, n_out, C) if has_res else (B, T_max, C)
  out = Tensor.empty(out_shape, dtype=(dtypes.bfloat16 if out_bf16 else dtypes.float32), device=dev)
  extra: list[Tensor] = []
  if has_taps:
    assert taps is not None
    extra.append(_as_contig(taps, dtypes.float32))
  if has_res:
    assert res_xs is not None
    extra.append(_as_contig(res_xs, dtypes.float32))
  elif has_rl:
    assert res_last is not None
    extra.append(_as_contig(res_last, dtypes.bfloat16 if rl_bf16 else dtypes.float32))

  b_sfx = f"_b{B}" if B > 1 else ""
  if use_par:
    if use_v4:
      tile_t = 64
      C4 = C // 4
      g0_v4 = ceildiv(C4, 256)
      g1 = ceildiv(T_max, tile_t)
      hdr_v4 = (_BF4_TO_F4_HELPER if (x_bf16 or rl_bf16) else "") + (_F4_TO_BF4_HELPER if out_bf16 else "")
      out_ct4 = "uint2" if out_bf16 else "float4"
      x_ct4 = "uint2" if x_bf16 else "float4"
      x_load_idx = "_bf4_to_f4(x4[(xb + idx) * C4 + c4])" if x_bf16 else "x4[(xb + idx) * C4 + c4]"
      x_load_cur = "_bf4_to_f4(x4[xidx])" if x_bf16 else "x4[xidx]"
      if has_res:
        rp_v4 = ",\n    const float4* __restrict__ res_xs4"
        os_v4 = ("for (int n = 0; n < N_COPY; n++) out4[(bt * N_OUT + n) * C4 + c4] = res_xs4[(bt * N_IN + n) * C4 + c4];\n"
                 "    if (NEW_BLK) out4[(bt * N_OUT + (N_OUT - 1)) * C4 + c4] = ov;\n"
                 "    else { float4 rl = res_xs4[(bt * N_IN + (N_IN - 1)) * C4 + c4]; out4[(bt * N_OUT + (N_OUT - 1)) * C4 + c4] = make_float4(rl.x + ov.x, rl.y + ov.y, rl.z + ov.z, rl.w + ov.w); }")
      elif has_rl:
        rp_v4 = ",\n    const uint2* __restrict__ res_last4" if rl_bf16 else ",\n    const float4* __restrict__ res_last4"
        rl_load = "_bf4_to_f4(res_last4[xidx])" if rl_bf16 else "res_last4[xidx]"
        if out_bf16:
          os_v4 = f"float4 rl = {rl_load}; out4[xidx] = _f4_to_bf4(rl.x + ov.x, rl.y + ov.y, rl.z + ov.z, rl.w + ov.w);"
        else:
          os_v4 = f"float4 rl = {rl_load}; out4[xidx] = make_float4(rl.x + ov.x, rl.y + ov.y, rl.z + ov.z, rl.w + ov.w);"
      else:
        rp_v4 = ""
        os_v4 = "out4[xidx] = _f4_to_bf4(ov.x, ov.y, ov.z, ov.w);" if out_bf16 else "out4[xidx] = ov;"
      bf_sfx = ("_xbf16" if x_bf16 else "") + ("_rlbf16" if rl_bf16 else "") + ("_obf16" if out_bf16 else "")
      name_a = f"cuda_short_conv_par_v4_{T_max}_{C}_{int(has_res)}_{int(has_rl)}_{n_in}_{int(new_block)}{b_sfx}{bf_sfx}"
      src_a = _SHORT_CONV_PAR_V4_SRC_TMPL.format(
        hdr=hdr_v4, out_ct4=out_ct4, x_ct4=x_ct4, x_load_idx=x_load_idx, x_load_cur=x_load_cur,
        name=name_a, B=B, T_max=T_max, tile_t=tile_t, C4=C4, inv_sqrt=repr(inv_sqrt),
        res_param=rp_v4, out_store=os_v4, n_in=n_in, n_out=n_out, n_copy=n_copy, new_blk=int(new_block))
      lib_a = _compile_cuda(dev, name_a, src_a)
      def fxn_a(*uops:UOp) -> UOp:
        lidx = UOp.special(256, "lidx0")
        gidx0 = UOp.special(g0_v4, "gidx0")
        gidx1 = UOp.special(g1, "gidx1")
        gidx2 = UOp.special(B, "gidx2")
        sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, gidx2, arg=KernelInfo(name=name_a, estimates=est))
        return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src_a), UOp(Ops.BINARY, arg=lib_a)))
    else:
      tile_t = 16
      g1 = ceildiv(T_max, tile_t)
      name_a = f"cuda_short_conv_par_{T_max}_{C}_{int(has_taps)}_{int(has_res)}_{int(has_rl)}_{n_in}_{int(new_block)}{b_sfx}"
      src_a = _SHORT_CONV_PAR_SRC_TMPL.format(
        name=name_a, B=B, T_max=T_max, tile_t=tile_t, C=C, H_kv=n_kv_heads, inv_sqrt=repr(inv_sqrt),
        taps_param=taps_param, res_param=res_param, taps_load=taps_load, out_store=out_store,
        has_res=int(has_res), n_in=n_in, n_out=n_out, n_copy=n_copy, new_blk=int(new_block))
      lib_a = _compile_cuda(dev, name_a, src_a)
      def fxn_a(*uops:UOp) -> UOp:
        lidx = UOp.special(256, "lidx0")
        gidx0 = UOp.special(g0, "gidx0")
        gidx1 = UOp.special(g1, "gidx1")
        gidx2 = UOp.special(B, "gidx2")
        sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, gidx2, arg=KernelInfo(name=name_a, estimates=est))
        return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src_a), UOp(Ops.BINARY, arg=lib_a)))
    res_a = out.custom_kernel(state, x_c, weight_f32, pos_buf, *extra, fxn=fxn_a)

    has_hist = conv_hist is not None and T_max <= 16
    hist_len = int(conv_hist.shape[1]) if (has_hist and conv_hist is not None) else 11
    hist_param = ",\n    float* __restrict__ conv_hist" if has_hist else ""
    x_hdr_st = "#include <cuda_bf16.h>\n" if x_bf16 else ""
    x_ct_st = "__nv_bfloat16" if x_bf16 else "float"
    x_load_st = "__bfloat162float(x[(xb + idx) * C + c])" if x_bf16 else "x[(xb + idx) * C + c]"
    hist_x_expr = "__bfloat162float(x[(xb + t) * C + c])" if x_bf16 else "x[(xb + t) * C + c]"
    hist_store = (f"unsigned long long hb = (unsigned long long)kv_b * {hist_len} * C + c;\n"
                  "  conv_hist[hb + 0 * C] = os0; conv_hist[hb + 1 * C] = os1; conv_hist[hb + 2 * C] = os2;\n"
                  f"  for (int t = 0; t < n_tok; t++) conv_hist[hb + (3 + t) * C] = {hist_x_expr};") if has_hist else ""
    name_b = f"cuda_short_conv_st_{T_max}_{C}{b_sfx}" + ("_xbf16" if x_bf16 else "") + (f"_h{hist_len}" if has_hist else "")
    src_b = _SHORT_CONV_STATE_UPD_TMPL.format(
      x_hdr=x_hdr_st, x_ct=x_ct_st, x_load_st=x_load_st,
      name=name_b, B=B, T_max=T_max, C=C, hist_param=hist_param, hist_store=hist_store)
    lib_b = _compile_cuda(dev, name_b, src_b)
    est_b = Estimates(ops=B * C * 4, mem=B * (17 if has_hist else 6) * C * 4)
    def fxn_b(*uops:UOp) -> UOp:
      lidx = UOp.special(256, "lidx0")
      gidx0 = UOp.special(g0, "gidx0")
      gidx1 = UOp.special(B, "gidx1")
      sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name_b, estimates=est_b))
      return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src_b), UOp(Ops.BINARY, arg=lib_b)))
    hist_extra = [conv_hist] if has_hist and conv_hist is not None else []
    res_b = res_a[1].custom_kernel(res_a[0], x_c, pos_buf, *hist_extra, fxn=fxn_b)
    return res_b[1]

  has_hist = conv_hist is not None and 1 < T_max <= 16
  hist_len = int(conv_hist.shape[1]) if (has_hist and conv_hist is not None) else 11
  hist_param = ",\n    float* __restrict__ conv_hist" if has_hist else ""
  hist_init = (f"unsigned long long hb = (unsigned long long)kv_b * {hist_len} * C + c;\n"
               "  conv_hist[hb + 0 * C] = s0; conv_hist[hb + 1 * C] = s1; conv_hist[hb + 2 * C] = s2;") if has_hist else ""
  hist_step = "conv_hist[hb + (3 + t) * C] = xv;" if has_hist else ""
  name = f"cuda_short_conv_{T_max}_{C}_{int(has_taps)}_{int(has_res)}_{int(has_rl)}_{n_in}_{int(new_block)}{b_sfx}" + (f"_h{hist_len}" if has_hist else "")
  src = _SHORT_CONV_SRC_TMPL.format(
    name=name, B=B, T_max=T_max, C=C, H_kv=n_kv_heads, inv_sqrt=repr(inv_sqrt),
    taps_param=taps_param, res_param=res_param, hist_param=hist_param, hist_init=hist_init, hist_step=hist_step,
    taps_load=taps_load, out_store=out_store,
    has_res=int(has_res), n_in=n_in, n_out=n_out, n_copy=n_copy, new_blk=int(new_block))
  lib = _compile_cuda(dev, name, src)

  def fxn(*uops:UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(B, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  hist_extra = [conv_hist] if has_hist and conv_hist is not None else []
  return out.custom_kernel(state, x_c, weight_f32, pos_buf, *extra, *hist_extra, fxn=fxn)[0]

_MOE_SUM_CONV_SRC_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,
    float* __restrict__ state,
    const float* __restrict__ x_down,
    const float* __restrict__ probs,
    const float* __restrict__ w,
    const int* __restrict__ pos_buf{res_param}{hist_param}) {{
  constexpr int B_SZ = {B};
  constexpr int T_MAX = {T_max};
  constexpr int K = {K};
  constexpr int C = {C};
  constexpr float INV_SQRT = {inv_sqrt}f;
  constexpr int HAS_RES = {has_res};
  constexpr int N_IN = {n_in};
  constexpr int N_OUT = {n_out};
  constexpr int N_COPY = {n_copy};
  constexpr int NEW_BLK = {new_blk};

  int c = blockIdx.x * 256 + threadIdx.x;
  if (c >= C) return;
  int b = blockIdx.y;
  int kv_b = (B_SZ == 1) ? pos_buf[3] : ((pos_buf[3] == 2) ? pos_buf[4 + B_SZ + b] : b);
  int pos = (B_SZ > 1 && pos_buf[3] != 0) ? pos_buf[4 + b] : pos_buf[0];
  int n_tok = pos_buf[1];
  if (n_tok > T_MAX) n_tok = T_MAX;
  if (pos < 0) {{
    for (int t = 0; t < n_tok; t++) {{
      unsigned long long bt = (unsigned long long)b * T_MAX + t;
      if (HAS_RES) {{ for (int n = 0; n < N_OUT; n++) out[(bt * N_OUT + n) * C + c] = 0.0f; }}
      else out[bt * C + c] = 0.0f;
    }}
    return;
  }}

  float w0 = w[c * 4 + 0];
  float w1 = w[c * 4 + 1];
  float w2 = w[c * 4 + 2];
  float w3 = w[c * 4 + 3];

  unsigned long long sb = (unsigned long long)kv_b * 3 * C + c;
  float s0 = (pos == 0) ? 0.0f : state[sb + 0 * C];
  float s1 = (pos == 0) ? 0.0f : state[sb + 1 * C];
  float s2 = (pos == 0) ? 0.0f : state[sb + 2 * C];
  {hist_init}

  for (int t = 0; t < n_tok; t++) {{
    unsigned long long bt = (unsigned long long)b * T_MAX + t;
    float xv = 0.0f;
    #pragma unroll
    for (int k = 0; k < K; k++) {{
      xv = fmaf(x_down[(bt * K + k) * C + c], probs[bt * K + k], xv);
    }}
    {hist_step}
    float cv = w0 * s0 + w1 * s1 + w2 * s2 + w3 * xv;
    float out_val = (xv + cv) * INV_SQRT;
    {out_store}
    s0 = s1; s1 = s2; s2 = xv;
  }}
  state[sb + 0 * C] = s0;
  state[sb + 1 * C] = s1;
  state[sb + 2 * C] = s2;
}}
"""

_MOE_SUM_CONV_PAR_SRC_TMPL = """
{xd_hdr}extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,
    const float* __restrict__ state,
    const {xd_ct}* __restrict__ x_down,
    const float* __restrict__ probs,
    const float* __restrict__ w,
    const int* __restrict__ pos_buf{res_param}) {{
  constexpr int B_SZ = {B};
  constexpr int T_MAX = {T_max};
  constexpr int TILE_T = {tile_t};
  constexpr int K = {K};
  constexpr int C = {C};
  constexpr float INV_SQRT = {inv_sqrt}f;
  constexpr int N_IN = {n_in};
  constexpr int N_OUT = {n_out};
  constexpr int N_COPY = {n_copy};
  constexpr int NEW_BLK = {new_blk};

  int c = blockIdx.x * 256 + threadIdx.x;
  if (c >= C) return;
  int t0_tile = blockIdx.y * TILE_T;
  int b = blockIdx.z;
  int kv_b = (B_SZ == 1) ? pos_buf[3] : ((pos_buf[3] == 2) ? pos_buf[4 + B_SZ + b] : b);
  int pos = (B_SZ > 1 && pos_buf[3] != 0) ? pos_buf[4 + b] : pos_buf[0];
  int n_tok = pos_buf[1];
  if (n_tok > T_MAX) n_tok = T_MAX;
  if (pos < 0 || t0_tile >= n_tok) return;
  int t_end = t0_tile + TILE_T;
  if (t_end > n_tok) t_end = n_tok;

  float w0 = w[c * 4 + 0];
  float w1 = w[c * 4 + 1];
  float w2 = w[c * 4 + 2];
  float w3 = w[c * 4 + 3];

  unsigned long long sb = (unsigned long long)kv_b * 3 * C + c;
  unsigned long long xb = (unsigned long long)b * T_MAX;
  auto get_xv = [&](int idx) -> float {{
    if (idx >= 0) {{
      unsigned long long bt = xb + idx;
      float v = 0.0f;
      #pragma unroll
      for (int k = 0; k < K; k++) v = fmaf({xd_load}, probs[bt * K + k], v);
      return v;
    }}
    if (pos == 0) return 0.0f;
    return state[sb + (unsigned long long)(idx + 3) * C];
  }};
  float s0 = get_xv(t0_tile - 3);
  float s1 = get_xv(t0_tile - 2);
  float s2 = get_xv(t0_tile - 1);

  for (int t = t0_tile; t < t_end; t++) {{
    unsigned long long bt = xb + t;
    float xv = 0.0f;
    #pragma unroll
    for (int k = 0; k < K; k++) xv = fmaf({xd_load}, probs[bt * K + k], xv);
    float cv = w0 * s0 + w1 * s1 + w2 * s2 + w3 * xv;
    float out_val = (xv + cv) * INV_SQRT;
    {out_store}
    s0 = s1; s1 = s2; s2 = xv;
  }}
}}
"""

_MOE_SUM_CONV_PAR_V4_SRC_TMPL = """
{xd_hdr}extern "C" __global__ void __launch_bounds__(256) {name}(
    {out_ct4}* __restrict__ out4,
    const float4* __restrict__ state4,
    const {xd_ct4}* __restrict__ x_down4,
    const float* __restrict__ probs,
    const float4* __restrict__ w4,
    const int* __restrict__ pos_buf{res_param}) {{
  constexpr int B_SZ = {B};
  constexpr int T_MAX = {T_max};
  constexpr int TILE_T = {tile_t};
  constexpr int K = {K};
  constexpr int C4 = {C4};
  constexpr float INV_SQRT = {inv_sqrt}f;
  constexpr int N_IN = {n_in};
  constexpr int N_OUT = {n_out};
  constexpr int N_COPY = {n_copy};
  constexpr int NEW_BLK = {new_blk};

  int c4 = blockIdx.x * 256 + threadIdx.x;
  if (c4 >= C4) return;
  int t0_tile = blockIdx.y * TILE_T;
  int b = blockIdx.z;
  int kv_b = (B_SZ == 1) ? pos_buf[3] : ((pos_buf[3] == 2) ? pos_buf[4 + B_SZ + b] : b);
  int pos = (B_SZ > 1 && pos_buf[3] != 0) ? pos_buf[4 + b] : pos_buf[0];
  int n_tok = pos_buf[1];
  if (n_tok > T_MAX) n_tok = T_MAX;
  if (pos < 0 || t0_tile >= n_tok) return;
  int t_end = t0_tile + TILE_T;
  if (t_end > n_tok) t_end = n_tok;

  int c0 = c4 * 4;
  float4 wa = w4[c0 + 0], wb = w4[c0 + 1], wc = w4[c0 + 2], wd = w4[c0 + 3];
  float4 w0 = make_float4(wa.x, wb.x, wc.x, wd.x);
  float4 w1 = make_float4(wa.y, wb.y, wc.y, wd.y);
  float4 w2 = make_float4(wa.z, wb.z, wc.z, wd.z);
  float4 w3 = make_float4(wa.w, wb.w, wc.w, wd.w);

  unsigned long long sb = (unsigned long long)kv_b * 3 * C4 + c4;
  unsigned long long xb = (unsigned long long)b * T_MAX;
  auto sum_k = [&](unsigned long long bt) -> float4 {{
    float vx = 0.0f, vy = 0.0f, vz = 0.0f, vw = 0.0f;
    #pragma unroll
    for (int k = 0; k < K; k++) {{
      float p = probs[bt * K + k];
      {xd_load4}
      vx = fmaf(d0, p, vx); vy = fmaf(d1, p, vy); vz = fmaf(d2, p, vz); vw = fmaf(d3, p, vw);
    }}
    return make_float4(vx, vy, vz, vw);
  }};
  auto get_xv = [&](int idx) -> float4 {{
    if (idx >= 0) return sum_k(xb + idx);
    if (pos == 0) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    return state4[sb + (unsigned long long)(idx + 3) * C4];
  }};
  float4 s0 = get_xv(t0_tile - 3);
  float4 s1 = get_xv(t0_tile - 2);
  float4 s2 = get_xv(t0_tile - 1);

  for (int t = t0_tile; t < t_end; t++) {{
    unsigned long long bt = xb + t;
    float4 xv = sum_k(bt);
    float4 ov = make_float4(
      (xv.x + (w0.x * s0.x + w1.x * s1.x + w2.x * s2.x + w3.x * xv.x)) * INV_SQRT,
      (xv.y + (w0.y * s0.y + w1.y * s1.y + w2.y * s2.y + w3.y * xv.y)) * INV_SQRT,
      (xv.z + (w0.z * s0.z + w1.z * s1.z + w2.z * s2.z + w3.z * xv.z)) * INV_SQRT,
      (xv.w + (w0.w * s0.w + w1.w * s1.w + w2.w * s2.w + w3.w * xv.w)) * INV_SQRT);
    {out_store}
    s0 = s1; s1 = s2; s2 = xv;
  }}
}}
"""

_MOE_SUM_CONV_STATE_UPD_TMPL = """
{xd_hdr}extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ state,
    const void* __restrict__ dep_out,
    const {xd_ct}* __restrict__ x_down,
    const float* __restrict__ probs,
    const int* __restrict__ pos_buf{hist_param}) {{
  constexpr int B_SZ = {B};
  constexpr int T_MAX = {T_max};
  constexpr int K = {K};
  constexpr int C = {C};
  (void)dep_out;
  int c = blockIdx.x * 256 + threadIdx.x;
  if (c >= C) return;
  int b = blockIdx.y;
  int kv_b = (B_SZ == 1) ? pos_buf[3] : ((pos_buf[3] == 2) ? pos_buf[4 + B_SZ + b] : b);
  int pos = (B_SZ > 1 && pos_buf[3] != 0) ? pos_buf[4 + b] : pos_buf[0];
  int n_tok = pos_buf[1];
  if (n_tok > T_MAX) n_tok = T_MAX;
  if (pos < 0 || n_tok <= 0) return;

  unsigned long long sb = (unsigned long long)kv_b * 3 * C + c;
  unsigned long long xb = (unsigned long long)b * T_MAX;
  float os0 = (pos == 0) ? 0.0f : state[sb + 0 * C];
  float os1 = (pos == 0) ? 0.0f : state[sb + 1 * C];
  float os2 = (pos == 0) ? 0.0f : state[sb + 2 * C];
  auto get_xv = [&](int idx) -> float {{
    if (idx >= 0) {{
      unsigned long long bt = xb + idx;
      float v = 0.0f;
      #pragma unroll
      for (int k = 0; k < K; k++) v = fmaf({xd_load}, probs[bt * K + k], v);
      return v;
    }}
    if (idx == -1) return os2;
    if (idx == -2) return os1;
    return os0;
  }};
  {hist_and_state_store}
}}
"""

def cuda_moe_weighted_sum_conv(x_down:Tensor, probs:Tensor, state:Tensor, weight_f32:Tensor, pos_buf:Tensor,
                               res_xs:Tensor|None=None, new_block:bool=False,
                               res_last:Tensor|None=None, conv_hist:Tensor|None=None,
                               out_dtype:DType=dtypes.float32) -> Tensor:
  B, T_max, K, C = int(x_down.shape[0]), int(x_down.shape[1]), int(x_down.shape[2]), int(x_down.shape[3])
  dev = x_down.device
  assert isinstance(dev, str)
  assert not (res_xs is not None and res_last is not None)
  has_res = res_xs is not None
  has_rl = res_last is not None
  n_in = int(res_xs.shape[2]) if res_xs is not None else 1
  n_out = (n_in + 1) if (has_res and new_block) else n_in
  n_copy = n_in if new_block else (n_in - 1)
  if has_res: res_param = ",\n    const float* __restrict__ res_xs"
  elif has_rl: res_param = ",\n    const float* __restrict__ res_last"
  else: res_param = ""
  if has_res:
    out_store = ("for (int n = 0; n < N_COPY; n++) out[(bt * N_OUT + n) * C + c] = res_xs[(bt * N_IN + n) * C + c];\n"
                 "    out[(bt * N_OUT + (N_OUT - 1)) * C + c] = NEW_BLK ? out_val : (res_xs[(bt * N_IN + (N_IN - 1)) * C + c] + out_val);")
  elif has_rl:
    out_store = "out[bt * C + c] = res_last[bt * C + c] + out_val;"
  else:
    out_store = "out[bt * C + c] = out_val;"
  g0 = ceildiv(C, 256)
  use_par = T_max > (16 if getenv("FUSE_MOE_SUM_CONV", 1) else 1)
  use_v4 = use_par and (C % 4 == 0)
  xd_bf16 = (x_down.dtype == dtypes.bfloat16) and use_par
  rl_bf16 = int(use_v4 and has_rl and res_last is not None and res_last.dtype == dtypes.bfloat16)
  out_bf16 = int(use_v4 and (not has_res) and out_dtype == dtypes.bfloat16)
  xd_hdr = "#include <cuda_bf16.h>\n" if xd_bf16 else ""
  xd_ct = "__nv_bfloat16" if xd_bf16 else "float"
  xd_load = "__bfloat162float(x_down[(bt * K + k) * C + c])" if xd_bf16 else "x_down[(bt * K + k) * C + c]"
  bf16_sfx = "_bf16" if xd_bf16 else ""
  est = Estimates(ops=B * T_max * C * (K * 2 + 10),
                  mem=B * T_max * (K * (2 if xd_bf16 else 4) +
                                   ((n_in + n_out) * 4 if has_res else
                                    (((2 if rl_bf16 else 4) if has_rl else 0) + (2 if out_bf16 else 4)))) * C + B * 6 * C * 4)
  xd_c = _as_contig(x_down, dtypes.bfloat16) if xd_bf16 else _as_contig(x_down, dtypes.float32)
  pr_c = _as_contig(probs, dtypes.float32)
  out_shape = (B, T_max, n_out, C) if has_res else (B, T_max, C)
  out = Tensor.empty(out_shape, dtype=(dtypes.bfloat16 if out_bf16 else dtypes.float32), device=dev)
  extra: list[Tensor] = []
  if has_res and res_xs is not None: extra.append(_as_contig(res_xs, dtypes.float32))
  elif has_rl and res_last is not None: extra.append(_as_contig(res_last, dtypes.bfloat16 if rl_bf16 else dtypes.float32))

  b_sfx = f"_b{B}" if B > 1 else ""
  if use_par:
    if use_v4:
      tile_t = 64
      C4 = C // 4
      g0_v4 = ceildiv(C4, 256)
      g1 = ceildiv(T_max, tile_t)
      hdr_v4 = (_BF4_TO_F4_HELPER if (xd_bf16 or rl_bf16) else "") + (_F4_TO_BF4_HELPER if out_bf16 else "")
      out_ct4 = "uint2" if out_bf16 else "float4"
      if has_res:
        rp_v4 = ",\n    const float4* __restrict__ res_xs4"
        os_v4 = ("for (int n = 0; n < N_COPY; n++) out4[(bt * N_OUT + n) * C4 + c4] = res_xs4[(bt * N_IN + n) * C4 + c4];\n"
                 "    if (NEW_BLK) out4[(bt * N_OUT + (N_OUT - 1)) * C4 + c4] = ov;\n"
                 "    else { float4 rl = res_xs4[(bt * N_IN + (N_IN - 1)) * C4 + c4]; out4[(bt * N_OUT + (N_OUT - 1)) * C4 + c4] = make_float4(rl.x + ov.x, rl.y + ov.y, rl.z + ov.z, rl.w + ov.w); }")
      elif has_rl:
        rp_v4 = ",\n    const uint2* __restrict__ res_last4" if rl_bf16 else ",\n    const float4* __restrict__ res_last4"
        rl_load = "_bf4_to_f4(res_last4[bt * C4 + c4])" if rl_bf16 else "res_last4[bt * C4 + c4]"
        if out_bf16:
          os_v4 = f"float4 rl = {rl_load}; out4[bt * C4 + c4] = _f4_to_bf4(rl.x + ov.x, rl.y + ov.y, rl.z + ov.z, rl.w + ov.w);"
        else:
          os_v4 = f"float4 rl = {rl_load}; out4[bt * C4 + c4] = make_float4(rl.x + ov.x, rl.y + ov.y, rl.z + ov.z, rl.w + ov.w);"
      else:
        rp_v4 = ""
        os_v4 = "out4[bt * C4 + c4] = _f4_to_bf4(ov.x, ov.y, ov.z, ov.w);" if out_bf16 else "out4[bt * C4 + c4] = ov;"
      if xd_bf16:
        xd_ct4 = "uint2"
        xd_load4 = "float4 _d4 = _bf4_to_f4(x_down4[(bt * K + k) * C4 + c4]); float d0 = _d4.x, d1 = _d4.y, d2 = _d4.z, d3 = _d4.w;"
      else:
        xd_ct4 = "float4"
        xd_load4 = "float4 _d4 = x_down4[(bt * K + k) * C4 + c4]; float d0 = _d4.x, d1 = _d4.y, d2 = _d4.z, d3 = _d4.w;"
      v4_sfx = bf16_sfx + ("_rlbf16" if rl_bf16 else "") + ("_obf16" if out_bf16 else "")
      name_a = f"cuda_moe_sum_conv_par_v4_{T_max}_{K}_{C}_{int(has_res)}_{int(has_rl)}_{n_in}_{int(new_block)}{b_sfx}{v4_sfx}"
      src_a = _MOE_SUM_CONV_PAR_V4_SRC_TMPL.format(
        name=name_a, B=B, T_max=T_max, tile_t=tile_t, K=K, C4=C4, inv_sqrt=repr(1.0 / math.sqrt(5.0)),
        res_param=rp_v4, out_store=os_v4, n_in=n_in, n_out=n_out, n_copy=n_copy, new_blk=int(new_block),
        xd_hdr=hdr_v4, out_ct4=out_ct4, xd_ct4=xd_ct4, xd_load4=xd_load4)
      lib_a = _compile_cuda(dev, name_a, src_a)
      def fxn_a(*uops:UOp) -> UOp:
        lidx = UOp.special(256, "lidx0")
        gidx0 = UOp.special(g0_v4, "gidx0")
        gidx1 = UOp.special(g1, "gidx1")
        gidx2 = UOp.special(B, "gidx2")
        sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, gidx2, arg=KernelInfo(name=name_a, estimates=est))
        return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src_a), UOp(Ops.BINARY, arg=lib_a)))
    else:
      tile_t = 16
      g1 = ceildiv(T_max, tile_t)
      name_a = f"cuda_moe_sum_conv_par_{T_max}_{K}_{C}_{int(has_res)}_{int(has_rl)}_{n_in}_{int(new_block)}{b_sfx}{bf16_sfx}"
      src_a = _MOE_SUM_CONV_PAR_SRC_TMPL.format(
        name=name_a, B=B, T_max=T_max, tile_t=tile_t, K=K, C=C, inv_sqrt=repr(1.0 / math.sqrt(5.0)),
        res_param=res_param, out_store=out_store, n_in=n_in, n_out=n_out, n_copy=n_copy, new_blk=int(new_block),
        xd_hdr=xd_hdr, xd_ct=xd_ct, xd_load=xd_load)
      lib_a = _compile_cuda(dev, name_a, src_a)
      def fxn_a(*uops:UOp) -> UOp:
        lidx = UOp.special(256, "lidx0")
        gidx0 = UOp.special(g0, "gidx0")
        gidx1 = UOp.special(g1, "gidx1")
        gidx2 = UOp.special(B, "gidx2")
        sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, gidx2, arg=KernelInfo(name=name_a, estimates=est))
        return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src_a), UOp(Ops.BINARY, arg=lib_a)))
    res_a = out.custom_kernel(state, xd_c, pr_c, weight_f32, pos_buf, *extra, fxn=fxn_a)

    has_hist = conv_hist is not None and T_max <= 16
    hist_len = int(conv_hist.shape[1]) if (has_hist and conv_hist is not None) else 11
    hist_param = ",\n    float* __restrict__ conv_hist" if has_hist else ""
    if has_hist:
      hist_and_state_store = (
        f"unsigned long long hb = (unsigned long long)kv_b * {hist_len} * C + c;\n"
        "  conv_hist[hb + 0 * C] = os0; conv_hist[hb + 1 * C] = os1; conv_hist[hb + 2 * C] = os2;\n"
        "  for (int t = 0; t < n_tok; t++) conv_hist[hb + (3 + t) * C] = get_xv(t);\n"
        "  state[sb + 0 * C] = conv_hist[hb + n_tok * C];\n"
        "  state[sb + 1 * C] = conv_hist[hb + (n_tok + 1) * C];\n"
        "  state[sb + 2 * C] = conv_hist[hb + (n_tok + 2) * C];"
      )
    else:
      hist_and_state_store = (
        "state[sb + 0 * C] = get_xv(n_tok - 3);\n"
        "  state[sb + 1 * C] = get_xv(n_tok - 2);\n"
        "  state[sb + 2 * C] = get_xv(n_tok - 1);"
      )
    name_b = f"cuda_moe_sum_conv_st_{T_max}_{K}_{C}{b_sfx}{bf16_sfx}" + (f"_h{hist_len}" if has_hist else "")
    src_b = _MOE_SUM_CONV_STATE_UPD_TMPL.format(
      name=name_b, B=B, T_max=T_max, K=K, C=C, hist_param=hist_param, hist_and_state_store=hist_and_state_store,
      xd_hdr=xd_hdr, xd_ct=xd_ct, xd_load=xd_load)
    lib_b = _compile_cuda(dev, name_b, src_b)
    est_b = Estimates(ops=B * (T_max if has_hist else 3) * C * K * 2, mem=B * (T_max if has_hist else 3) * (K + 2) * C * 4)
    def fxn_b(*uops:UOp) -> UOp:
      lidx = UOp.special(256, "lidx0")
      gidx0 = UOp.special(g0, "gidx0")
      gidx1 = UOp.special(B, "gidx1")
      sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name_b, estimates=est_b))
      return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src_b), UOp(Ops.BINARY, arg=lib_b)))
    hist_extra = [conv_hist] if has_hist and conv_hist is not None else []
    res_b = res_a[1].custom_kernel(res_a[0], xd_c, pr_c, pos_buf, *hist_extra, fxn=fxn_b)
    return res_b[1]

  has_hist = conv_hist is not None and 1 < T_max <= 16
  hist_len = int(conv_hist.shape[1]) if (has_hist and conv_hist is not None) else 11
  hist_param = ",\n    float* __restrict__ conv_hist" if has_hist else ""
  hist_init = (f"unsigned long long hb = (unsigned long long)kv_b * {hist_len} * C + c;\n"
               "  conv_hist[hb + 0 * C] = s0; conv_hist[hb + 1 * C] = s1; conv_hist[hb + 2 * C] = s2;") if has_hist else ""
  hist_step = "conv_hist[hb + (3 + t) * C] = xv;" if has_hist else ""
  name = f"cuda_moe_sum_conv_{T_max}_{K}_{C}_{int(has_res)}_{int(has_rl)}_{n_in}_{int(new_block)}{b_sfx}" + (f"_h{hist_len}" if has_hist else "")
  src = _MOE_SUM_CONV_SRC_TMPL.format(
    name=name, B=B, T_max=T_max, K=K, C=C, inv_sqrt=repr(1.0 / math.sqrt(5.0)),
    res_param=res_param, hist_param=hist_param, hist_init=hist_init, hist_step=hist_step,
    out_store=out_store, has_res=int(has_res), n_in=n_in, n_out=n_out, n_copy=n_copy, new_blk=int(new_block))
  lib = _compile_cuda(dev, name, src)

  def fxn(*uops:UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(B, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  hist_extra = [conv_hist] if has_hist and conv_hist is not None else []
  return out.custom_kernel(state, xd_c, pr_c, weight_f32, pos_buf, *extra, *hist_extra, fxn=fxn)[0]

_F4_TO_H4_HELPER = """
#include <cuda_fp16.h>
__device__ __forceinline__ float _r4_cf16(float v) { return fmaxf(-65504.0f, fminf(65504.0f, v)); }
__device__ __forceinline__ uint2 _f4_to_h4(float a, float b, float c, float d) {
  __half2 h0 = __floats2half2_rn(_r4_cf16(a), _r4_cf16(b));
  __half2 h1 = __floats2half2_rn(_r4_cf16(c), _r4_cf16(d));
  uint2 r;
  r.x = *reinterpret_cast<const unsigned int*>(&h0);
  r.y = *reinterpret_cast<const unsigned int*>(&h1);
  return r;
}
"""

_F4_TO_BF4_HELPER = """
#include <cuda_bf16.h>
__device__ __forceinline__ uint2 _f4_to_bf4(float a, float b, float c, float d) {
  uint2 r;
  __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&r);
  p[0] = __floats2bfloat162_rn(a, b);
  p[1] = __floats2bfloat162_rn(c, d);
  return r;
}
"""

_BF4_TO_F4_HELPER = """
#include <cuda_bf16.h>
__device__ __forceinline__ float4 _bf4_to_f4(uint2 u) {
  const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
  float2 f0 = __bfloat1622float2(p[0]);
  float2 f1 = __bfloat1622float2(p[1]);
  return make_float4(f0.x, f0.y, f1.x, f1.y);
}
"""

_ATTN_RES_MIX_SRC_TMPL = """
{hdr}extern "C" __global__ void __launch_bounds__(256) {name}(
    {out_ct}* __restrict__ out,
    {xs_params},
    const float* __restrict__ w{pn_param}{pb_param}) {{
  constexpr int N = {N};
  constexpr int Q = {Q};
  constexpr int D = {D};
  constexpr int D4 = D / 4;
  constexpr int ITERS4 = {iters4};
  constexpr int T_MAX = {T_max};
  constexpr int POST_NORM_Q = {pn_q};
  constexpr float EPS = {eps}f;
  constexpr float SCORE_SCALE = {score_scale}f;
  constexpr int NORMED = {normed};

  {bt_setup}
  int tid = threadIdx.x;
  int lane = tid & 31;
  int warp = tid >> 5;
  {x_bt_setup}
  const float4* w4 = reinterpret_cast<const float4*>(w);

  __shared__ float sh_red[5][8];
  __shared__ float sh_inv_rms[16];
  __shared__ float sh_scores[4][16];

  auto score_block = [&](int n, const {xvec_ct}* xn4) {{
    float ss = 0.0f;
    float dots[Q];
    #pragma unroll
    for (int q = 0; q < Q; q++) dots[q] = 0.0f;
    for (int i = tid; i < D4; i += 256) {{
      float4 xv = {xv_load};
      ss = fmaf(xv.x, xv.x, ss); ss = fmaf(xv.y, xv.y, ss); ss = fmaf(xv.z, xv.z, ss); ss = fmaf(xv.w, xv.w, ss);
      #pragma unroll
      for (int q = 0; q < Q; q++) {{
        float4 wv = w4[(unsigned long long)q * D4 + i];
        dots[q] = fmaf(xv.x, wv.x, dots[q]); dots[q] = fmaf(xv.y, wv.y, dots[q]);
        dots[q] = fmaf(xv.z, wv.z, dots[q]); dots[q] = fmaf(xv.w, wv.w, dots[q]);
      }}
    }}
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {{
      ss += __shfl_down_sync(0xffffffffu, ss, off);
      #pragma unroll
      for (int q = 0; q < Q; q++) dots[q] += __shfl_down_sync(0xffffffffu, dots[q], off);
    }}
    if (lane == 0) {{
      sh_red[0][warp] = ss;
      #pragma unroll
      for (int q = 0; q < Q; q++) sh_red[1 + q][warp] = dots[q];
    }}
    __syncthreads();
    if (tid == 0) {{
      float tot_ss = 0.0f;
      #pragma unroll
      for (int i = 0; i < 8; i++) tot_ss += sh_red[0][i];
      float inv_r = rsqrtf(tot_ss * (1.0f / D) + EPS);
      sh_inv_rms[n] = inv_r;
      #pragma unroll
      for (int q = 0; q < Q; q++) {{
        float tot_d = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; i++) tot_d += sh_red[1 + q][i];
        sh_scores[q][n] = tot_d * inv_r * SCORE_SCALE;
      }}
    }}
    __syncthreads();
  }};

  {score_calls}

  if (tid < Q) {{
    float mx = -1e38f;
    for (int n = 0; n < N; n++) mx = fmaxf(mx, sh_scores[tid][n]);
    float sm = 0.0f;
    for (int n = 0; n < N; n++) {{ sh_scores[tid][n] = expf(sh_scores[tid][n] - mx); sm += sh_scores[tid][n]; }}
    float inv_sm = 1.0f / sm;
    for (int n = 0; n < N; n++) sh_scores[tid][n] *= inv_sm;
  }}
  __syncthreads();

  {out_ptr_decl}
  {out_body}
}}
"""

def cuda_attn_res_mix(xs:Tensor|tuple[Tensor, ...], weight_f32:Tensor, norm_eps:float, normed:bool,
                      post_norm_w:Tensor|None=None, pos_buf:Tensor|None=None,
                      last_tok_pos_buf:Tensor|None=None, out_dtype:DType=dtypes.float32) -> Tensor:
  is_tuple = isinstance(xs, tuple)
  if is_tuple:
    N = len(xs)
    B, T, D = int(xs[0].shape[0]), int(xs[0].shape[1]), int(xs[0].shape[2])
    dev = xs[0].device
  else:
    B, T, N, D = int(xs.shape[0]), int(xs.shape[1]), int(xs.shape[2]), int(xs.shape[3])
    dev = xs.device
  Q = 1 if weight_f32.ndim == 1 else int(weight_f32.shape[0])
  assert 1 <= N <= 16 and Q <= 4 and D % 4 == 0
  BT = B * T
  assert isinstance(dev, str)
  has_pn = post_norm_w is not None
  pn_q = (1 if post_norm_w.ndim == 1 else int(post_norm_w.shape[0])) if post_norm_w is not None else 0
  iters4 = ceildiv(D // 4, 256)
  score_scale = (D ** -0.5) if normed else 1.0
  is_last = last_tok_pos_buf is not None
  pb = last_tok_pos_buf if is_last else pos_buf
  has_pb = pb is not None
  in_bf16 = int(all(t.dtype == dtypes.bfloat16 for t in xs) if is_tuple else (xs.dtype == dtypes.bfloat16))
  out_f16 = int(out_dtype == dtypes.half)
  out_bf16 = int(out_dtype == dtypes.bfloat16)
  out_mode = 1 if out_f16 else (2 if out_bf16 else 0)
  name = (f"cuda_attn_res_mix_{N}_{Q}_{D}_{int(normed)}_{pn_q}_{int(has_pb)}_{int(is_last)}_{T if is_last else 0}"
          f"_{int(is_tuple)}_{out_mode}" + ("_ibf16" if in_bf16 else ""))
  hdr = (_F4_TO_H4_HELPER if out_f16 else (_F4_TO_BF4_HELPER if out_bf16 else "")) + (_BF4_TO_F4_HELPER if in_bf16 else "")
  xs_ct = "__nv_bfloat16" if in_bf16 else "float"
  xvec_ct = "uint2" if in_bf16 else "float4"
  xv_load = "_bf4_to_f4(xn4[i])" if in_bf16 else "xn4[i]"
  out_ct = "__half" if out_f16 else ("__nv_bfloat16" if out_bf16 else "float")
  out_ptr_decl = ("uint2* o_bt2 = reinterpret_cast<uint2*>(out + (unsigned long long)out_bt * Q * D);" if (out_f16 or out_bf16)
                  else "float4* o_bt4 = reinterpret_cast<float4*>(out + (unsigned long long)out_bt * Q * D);")
  pn_param = ",\n    const float* __restrict__ post_norm_w" if has_pn else ""
  pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
  if is_tuple:
    xs_params = ",\n    ".join(f"const {xs_ct}* __restrict__ xs_{n}" for n in range(N))
    x_bt_setup = ""
    score_calls = "\n  ".join(f"score_block({n}, reinterpret_cast<const {xvec_ct}*>(xs_{n} + (unsigned long long)in_bt * D));" for n in range(N))
    def _xv_expr(n_expr:str) -> str:
      raw = f"reinterpret_cast<const {xvec_ct}*>(xs_{n_expr} + (unsigned long long)in_bt * D)[i]"
      return f"_bf4_to_f4({raw})" if in_bf16 else raw
    acc_loop = "\n        ".join(
      f"{{ float4 xv = {_xv_expr(str(n))}; "
      f"float sc = NORMED ? (sh_scores[q][{n}] * sh_inv_rms[{n}]) : sh_scores[q][{n}]; "
      f"acc.x = fmaf(sc, xv.x, acc.x); acc.y = fmaf(sc, xv.y, acc.y); acc.z = fmaf(sc, xv.z, acc.z); acc.w = fmaf(sc, xv.w, acc.w); }}"
      for n in range(N))
    acc_loop_mq = "\n      ".join(
      f"{{ float4 xv = {_xv_expr(str(n))};\n"
      f"        #pragma unroll\n"
      f"        for (int q = 0; q < Q; q++) {{ float sc = NORMED ? (sh_scores[q][{n}] * sh_inv_rms[{n}]) : sh_scores[q][{n}]; "
      f"acc[q].x = fmaf(sc, xv.x, acc[q].x); acc[q].y = fmaf(sc, xv.y, acc[q].y); acc[q].z = fmaf(sc, xv.z, acc[q].z); acc[q].w = fmaf(sc, xv.w, acc[q].w); }} }}"
      for n in range(N))
  else:
    xs_params = f"const {xs_ct}* __restrict__ xs"
    x_bt_setup = f"const {xvec_ct}* x_bt4 = reinterpret_cast<const {xvec_ct}*>(xs + (unsigned long long)in_bt * N * D);"
    score_calls = "for (int n = 0; n < N; n++) score_block(n, x_bt4 + (unsigned long long)n * D4);"
    xv_nt = "_bf4_to_f4(x_bt4[(unsigned long long)n * D4 + i])" if in_bf16 else "x_bt4[(unsigned long long)n * D4 + i]"
    acc_loop = (
      "for (int n = 0; n < N; n++) {\n"
      f"          float4 xv = {xv_nt};\n"
      "          float sc = NORMED ? (sh_scores[q][n] * sh_inv_rms[n]) : sh_scores[q][n];\n"
      "          acc.x = fmaf(sc, xv.x, acc.x); acc.y = fmaf(sc, xv.y, acc.y);\n"
      "          acc.z = fmaf(sc, xv.z, acc.z); acc.w = fmaf(sc, xv.w, acc.w);\n"
      "        }")
    acc_loop_mq = (
      "for (int n = 0; n < N; n++) {\n"
      f"        float4 xv = {xv_nt};\n"
      "        #pragma unroll\n"
      "        for (int q = 0; q < Q; q++) {\n"
      "          float sc = NORMED ? (sh_scores[q][n] * sh_inv_rms[n]) : sh_scores[q][n];\n"
      "          acc[q].x = fmaf(sc, xv.x, acc[q].x); acc[q].y = fmaf(sc, xv.y, acc[q].y);\n"
      "          acc[q].z = fmaf(sc, xv.z, acc[q].z); acc[q].w = fmaf(sc, xv.w, acc[q].w);\n"
      "        }\n"
      "      }")
  if is_last:
    bt_setup = ("int out_bt = blockIdx.x;\n"
                "  int t_last = min(T_MAX, pos_buf[1]) - 1;\n"
                "  if (t_last < 0) t_last = 0;\n"
                "  int in_bt = out_bt * T_MAX + t_last;")
    grid_n = B
    out_t = 1
  elif has_pb:
    bt_setup = "int in_bt = blockIdx.x; int out_bt = in_bt;\n  if (in_bt >= pos_buf[1]) return;"
    grid_n = BT
    out_t = T
  else:
    bt_setup = "int in_bt = blockIdx.x; int out_bt = in_bt;"
    grid_n = BT
    out_t = T
  if has_pn:
    store_pn = ("o_bt2[(unsigned long long)q * D4 + i] = _f4_to_h4(a.x * inv_o * pw.x, a.y * inv_o * pw.y, a.z * inv_o * pw.z, a.w * inv_o * pw.w);"
                if out_f16 else (
                "o_bt2[(unsigned long long)q * D4 + i] = _f4_to_bf4(a.x * inv_o * pw.x, a.y * inv_o * pw.y, a.z * inv_o * pw.z, a.w * inv_o * pw.w);"
                if out_bf16 else
                "o_bt4[(unsigned long long)q * D4 + i] = make_float4(a.x * inv_o * pw.x, a.y * inv_o * pw.y, a.z * inv_o * pw.z, a.w * inv_o * pw.w);"))
    out_body = f"""for (int q = 0; q < Q; q++) {{
    float4 r_acc[ITERS4];
    float ss_o = 0.0f;
    #pragma unroll
    for (int k = 0; k < ITERS4; k++) {{
      int i = tid + k * 256;
      if (i < D4) {{
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        {acc_loop}
        r_acc[k] = acc;
        ss_o = fmaf(acc.x, acc.x, ss_o); ss_o = fmaf(acc.y, acc.y, ss_o);
        ss_o = fmaf(acc.z, acc.z, ss_o); ss_o = fmaf(acc.w, acc.w, ss_o);
      }}
    }}
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss_o += __shfl_down_sync(0xffffffffu, ss_o, off);
    if (lane == 0) sh_red[0][warp] = ss_o;
    __syncthreads();
    if (tid == 0) {{
      float tot = 0.0f;
      for (int i = 0; i < 8; i++) tot += sh_red[0][i];
      sh_red[0][0] = rsqrtf(tot * (1.0f / D) + EPS);
    }}
    __syncthreads();
    float inv_o = sh_red[0][0];
    const float4* pw4 = reinterpret_cast<const float4*>(post_norm_w + ((POST_NORM_Q > 1) ? q : 0) * D);
    #pragma unroll
    for (int k = 0; k < ITERS4; k++) {{
      int i = tid + k * 256;
      if (i < D4) {{
        float4 a = r_acc[k], pw = pw4[i];
        {store_pn}
      }}
    }}
    __syncthreads();
  }}"""
  elif Q > 1:
    store_mq = ("o_bt2[(unsigned long long)q * D4 + i] = _f4_to_h4(acc[q].x, acc[q].y, acc[q].z, acc[q].w);"
                if out_f16 else (
                "o_bt2[(unsigned long long)q * D4 + i] = _f4_to_bf4(acc[q].x, acc[q].y, acc[q].z, acc[q].w);"
                if out_bf16 else
                "o_bt4[(unsigned long long)q * D4 + i] = acc[q];"))
    out_body = f"""for (int i = tid; i < D4; i += 256) {{
    float4 acc[Q];
    #pragma unroll
    for (int q = 0; q < Q; q++) acc[q] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    {acc_loop_mq}
    #pragma unroll
    for (int q = 0; q < Q; q++) {{
      {store_mq}
    }}
  }}"""
  else:
    store_plain = ("o_bt2[(unsigned long long)q * D4 + i] = _f4_to_h4(acc.x, acc.y, acc.z, acc.w);"
                   if out_f16 else (
                   "o_bt2[(unsigned long long)q * D4 + i] = _f4_to_bf4(acc.x, acc.y, acc.z, acc.w);"
                   if out_bf16 else
                   "o_bt4[(unsigned long long)q * D4 + i] = acc;"))
    out_body = f"""for (int q = 0; q < Q; q++) {{
    for (int i = tid; i < D4; i += 256) {{
      float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      {acc_loop}
      {store_plain}
    }}
  }}"""
  src = _ATTN_RES_MIX_SRC_TMPL.format(
    hdr=hdr, out_ct=out_ct, xs_params=xs_params, x_bt_setup=x_bt_setup, xvec_ct=xvec_ct, xv_load=xv_load,
    score_calls=score_calls, out_ptr_decl=out_ptr_decl,
    name=name, N=N, Q=Q, D=D, iters4=iters4, T_max=T, pn_q=pn_q, pn_param=pn_param, pb_param=pb_param,
    bt_setup=bt_setup, out_body=out_body, eps=repr(float(norm_eps)), score_scale=repr(float(score_scale)), normed=int(normed))
  lib = _compile_cuda(dev, name, src)
  est = Estimates(ops=grid_n * N * D * (Q * 4 + 3),
                  mem=(grid_n * N * (2 if in_bf16 else 4) + grid_n * Q * (2 if (out_f16 or out_bf16) else 4) + (Q + pn_q) * 4) * D)
  in_dt_t = dtypes.bfloat16 if in_bf16 else dtypes.float32
  xs_args: list[Tensor] = ([_as_contig(t, in_dt_t).reshape(BT, D) for t in xs] if is_tuple
                           else [_as_contig(xs, in_dt_t).reshape(BT, N, D)])
  out_shape = (B, out_t, Q, D) if weight_f32.ndim > 1 else (B, out_t, D)
  out_dt_t = dtypes.half if out_f16 else (dtypes.bfloat16 if out_bf16 else dtypes.float32)
  out = Tensor.empty((grid_n, Q, D), dtype=out_dt_t, device=dev)
  extra: list[Tensor] = []
  if has_pn and post_norm_w is not None: extra.append(post_norm_w)
  if has_pb and pb is not None: extra.append(pb)

  def fxn(*uops:UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(grid_n, "gidx0")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(*xs_args, weight_f32, *extra, fxn=fxn)[0].reshape(out_shape)

# ***************** Stage 2C: Fused RMSNorm & LoopCtrl (Exact BF16/FP16) *****************

_RMSNORM_SRC_TMPL = """
{hdr}extern "C" __global__ void __launch_bounds__(256) {name}(
    {out_ct}* __restrict__ out,
    const {in_ct}* __restrict__ x,
    const float* __restrict__ w{pb_param}) {{
  constexpr int D = {D};
  constexpr int D4 = D / 4;
  constexpr int ITERS4 = {iters4};
  constexpr int G = {G};
  constexpr int ROW_MUL = {row_mul};
  constexpr float EPS = {eps}f;

  int r = blockIdx.x;
  {pb_guard}
  int tid = threadIdx.x;
  int lane = tid & 31;
  int warp = tid >> 5;
  {in_ptr_decl}
  {out_ptr_decl}
  int gw = (G > 1) ? (r % G) : 0;
  const float4* w4 = reinterpret_cast<const float4*>(w + (unsigned long long)gw * D);

  float4 rv[ITERS4];
  float ss = 0.0f;
  #pragma unroll
  for (int k = 0; k < ITERS4; k++) {{
    int idx = tid + k * 256;
    if (idx < D4) {{
      {in_load}
      rv[k] = v;
      ss = fmaf(v.x, v.x, ss);
      ss = fmaf(v.y, v.y, ss);
      ss = fmaf(v.z, v.z, ss);
      ss = fmaf(v.w, v.w, ss);
    }}
  }}
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
  __shared__ float sh_red[8];
  if (lane == 0) sh_red[warp] = ss;
  __syncthreads();
  if (tid == 0) {{
    float tot = 0.0f;
    for (int i = 0; i < 8; i++) tot += sh_red[i];
    sh_red[0] = rsqrtf(tot * (1.0f / D) + EPS);
  }}
  __syncthreads();
  float inv = sh_red[0];
  #pragma unroll
  for (int k = 0; k < ITERS4; k++) {{
    int idx = tid + k * 256;
    if (idx < D4) {{
      float4 v = rv[k];
      float4 ww = w4[idx];
      {out_store}
    }}
  }}
}}
"""

def cuda_rmsnorm(x:Tensor, weight_f32:Tensor, eps:float=1e-6, pos_buf:Tensor|None=None,
                 out_dtype:DType=dtypes.float32) -> Tensor:
  D = int(x.shape[-1])
  assert D % 4 == 0 and D <= 4096
  G = int(weight_f32.shape[0]) if weight_f32.ndim == 2 else 1
  if G > 1: assert x.ndim >= 2 and int(x.shape[-2]) == G
  rows = int(prod(int(d) for d in x.shape[:-1]))
  row_mul = int(x.shape[-2]) if x.ndim == 4 else 1
  dev = x.device
  assert isinstance(dev, str)
  d4 = D // 4
  iters4 = ceildiv(d4, 256)
  has_pb = pos_buf is not None
  out_f16 = int(out_dtype == dtypes.half)
  out_bf16 = int(out_dtype == dtypes.bfloat16)
  out_mode = 1 if out_f16 else (2 if out_bf16 else 0)
  in_bf16 = int(x.dtype == dtypes.bfloat16)
  name = f"cuda_rmsnorm_{D}_{G}_{row_mul}_{int(has_pb)}_{out_mode}_{in_bf16}"
  hdr = (_F4_TO_H4_HELPER if out_f16 else (_F4_TO_BF4_HELPER if out_bf16 else "")) + ("#include <cuda_bf16.h>\n" if (in_bf16 and not out_bf16) else "")
  in_ct = "__nv_bfloat16" if in_bf16 else "float"
  in_ptr_decl = ("const uint2* x2 = reinterpret_cast<const uint2*>(x + (unsigned long long)r * D);" if in_bf16
                 else "const float4* x4 = reinterpret_cast<const float4*>(x + (unsigned long long)r * D);")
  in_load = ("uint2 _raw = x2[idx]; const __nv_bfloat162* _xp = reinterpret_cast<const __nv_bfloat162*>(&_raw); "
             "float2 _f0 = __bfloat1622float2(_xp[0]), _f1 = __bfloat1622float2(_xp[1]); "
             "float4 v = make_float4(_f0.x, _f0.y, _f1.x, _f1.y);" if in_bf16
             else "float4 v = x4[idx];")
  out_ct = "__half" if out_f16 else ("__nv_bfloat16" if out_bf16 else "float")
  out_ptr_decl = ("uint2* o2 = reinterpret_cast<uint2*>(out + (unsigned long long)r * D);" if (out_f16 or out_bf16)
                  else "float4* o4 = reinterpret_cast<float4*>(out + (unsigned long long)r * D);")
  out_store = ("o2[idx] = _f4_to_h4(v.x * inv * ww.x, v.y * inv * ww.y, v.z * inv * ww.z, v.w * inv * ww.w);" if out_f16
               else ("o2[idx] = _f4_to_bf4(v.x * inv * ww.x, v.y * inv * ww.y, v.z * inv * ww.z, v.w * inv * ww.w);" if out_bf16
               else "o4[idx] = make_float4(v.x * inv * ww.x, v.y * inv * ww.y, v.z * inv * ww.z, v.w * inv * ww.w);"))
  pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
  pb_guard = "if (r >= pos_buf[1] * ROW_MUL) return;" if has_pb else ""
  src = _RMSNORM_SRC_TMPL.format(hdr=hdr, in_ct=in_ct, in_ptr_decl=in_ptr_decl, in_load=in_load,
                                 out_ct=out_ct, out_ptr_decl=out_ptr_decl, out_store=out_store,
                                 name=name, D=D, iters4=iters4, G=G, row_mul=row_mul, eps=repr(float(eps)),
                                 pb_param=pb_param, pb_guard=pb_guard)
  lib = _compile_cuda(dev, name, src)
  est = Estimates(ops=rows * D * 4, mem=(rows * ((2 if in_bf16 else 4) + (2 if (out_f16 or out_bf16) else 4)) + G * 4) * D)
  x_c = _as_contig(x, dtypes.bfloat16 if in_bf16 else dtypes.float32).reshape(rows, D)
  out_dt_t = dtypes.half if out_f16 else (dtypes.bfloat16 if out_bf16 else dtypes.float32)
  out = Tensor.empty((rows, D), dtype=out_dt_t, device=dev)
  extra: list[Tensor] = [pos_buf] if has_pb and pos_buf is not None else []

  def fxn(*uops:UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(rows, "gidx0")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(x_c, weight_f32, *extra, fxn=fxn)[0].reshape(*x.shape)

_LOOP_CTRL_DOWN_SRC_TMPL = """
{header}
__device__ __forceinline__ float ldot8_{tag}(uint4 w4, float4 xa, float4 xb) {{
  const {vec2}* v = reinterpret_cast<const {vec2}*>(&w4);
  float2 f0 = {to_f2}(v[0]);
  float2 f1 = {to_f2}(v[1]);
  float2 f2 = {to_f2}(v[2]);
  float2 f3 = {to_f2}(v[3]);
  float s = f0.x * xa.x;
  s = fmaf(f0.y, xa.y, s); s = fmaf(f1.x, xa.z, s); s = fmaf(f1.y, xa.w, s);
  s = fmaf(f2.x, xb.x, s); s = fmaf(f2.y, xb.y, s); s = fmaf(f3.x, xb.z, s); s = fmaf(f3.y, xb.w, s);
  return s;
}}

extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out_z,
    const float* __restrict__ h,
    const float* __restrict__ msgs,
    const uint4* __restrict__ w_down) {{
  constexpr int G = {G};
  constexpr int R = {R};
  constexpr int D = {D};
  constexpr int D4 = D / 4;
  constexpr int HALF_U4 = D / 8;
  constexpr int ROW_U4 = D / 4;
  constexpr int M_OFF = {m_off};
  constexpr int H_BCAST = {h_bcast};
  constexpr int H_STRIDE = H_BCAST ? 1 : G;
  constexpr float EPS = {eps}f;

  int r = blockIdx.x * 4 + (threadIdx.x >> 5);
  int g = blockIdx.y;
  int bt = blockIdx.z;
  int tid = threadIdx.x;
  int lane = tid & 31;
  int warp = tid >> 5;

  const float4* h4 = reinterpret_cast<const float4*>(h + ((unsigned long long)bt * H_STRIDE + (H_BCAST ? 0 : g)) * D);
  const float4* m4 = reinterpret_cast<const float4*>(msgs + ((unsigned long long)bt * 4 + (M_OFF + g)) * D);

  float ssh = 0.0f, ssm = 0.0f;
  for (int i = tid; i < D4; i += 128) {{
    float4 hv = h4[i], mv = m4[i];
    ssh = fmaf(hv.x, hv.x, ssh); ssh = fmaf(hv.y, hv.y, ssh); ssh = fmaf(hv.z, hv.z, ssh); ssh = fmaf(hv.w, hv.w, ssh);
    ssm = fmaf(mv.x, mv.x, ssm); ssm = fmaf(mv.y, mv.y, ssm); ssm = fmaf(mv.z, mv.z, ssm); ssm = fmaf(mv.w, mv.w, ssm);
  }}
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {{
    ssh += __shfl_down_sync(0xffffffffu, ssh, off);
    ssm += __shfl_down_sync(0xffffffffu, ssm, off);
  }}
  __shared__ float sh_h[4], sh_m[4];
  if (lane == 0) {{ sh_h[warp] = ssh; sh_m[warp] = ssm; }}
  __syncthreads();
  float inv_h = rsqrtf((sh_h[0] + sh_h[1] + sh_h[2] + sh_h[3]) * (1.0f / D) + EPS);
  float inv_m = rsqrtf((sh_m[0] + sh_m[1] + sh_m[2] + sh_m[3]) * (1.0f / D) + EPS);

  if (r >= R) return;
  const uint4* wrow = w_down + ((unsigned long long)g * R + r) * ROW_U4;
  float acc_h = 0.0f, acc_m = 0.0f;
  for (int j = lane; j < HALF_U4; j += 32) {{
    acc_h += ldot8_{tag}(wrow[j], h4[j * 2 + 0], h4[j * 2 + 1]);
    acc_m += ldot8_{tag}(wrow[HALF_U4 + j], m4[j * 2 + 0], m4[j * 2 + 1]);
  }}
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {{
    acc_h += __shfl_down_sync(0xffffffffu, acc_h, off);
    acc_m += __shfl_down_sync(0xffffffffu, acc_m, off);
  }}
  if (lane == 0) out_z[((unsigned long long)bt * G + g) * R + r] = acc_h * inv_h + acc_m * inv_m;
}}
"""

_LOOP_CTRL_DOWN_1W_SRC_TMPL = """
{header}
__device__ __forceinline__ float ldot8_{tag}(uint4 w4, float4 xa, float4 xb) {{
  const {vec2}* v = reinterpret_cast<const {vec2}*>(&w4);
  float2 f0 = {to_f2}(v[0]);
  float2 f1 = {to_f2}(v[1]);
  float2 f2 = {to_f2}(v[2]);
  float2 f3 = {to_f2}(v[3]);
  float s = f0.x * xa.x;
  s = fmaf(f0.y, xa.y, s); s = fmaf(f1.x, xa.z, s); s = fmaf(f1.y, xa.w, s);
  s = fmaf(f2.x, xb.x, s); s = fmaf(f2.y, xb.y, s); s = fmaf(f3.x, xb.z, s); s = fmaf(f3.y, xb.w, s);
  return s;
}}

extern "C" __global__ void __launch_bounds__(32) {name}(
    float* __restrict__ out_z,
    const float* __restrict__ h,
    const float* __restrict__ msgs,
    const uint4* __restrict__ w_down) {{
  constexpr int G = {G};
  constexpr int R = {R};
  constexpr int D = {D};
  constexpr int D4 = D / 4;
  constexpr int HALF_U4 = D / 8;
  constexpr int ROW_U4 = D / 4;
  constexpr int M_OFF = {m_off};
  constexpr int H_BCAST = {h_bcast};
  constexpr int H_STRIDE = H_BCAST ? 1 : G;
  constexpr float EPS = {eps}f;

  int r = blockIdx.x;
  int g = blockIdx.y;
  int bt = blockIdx.z;
  int lane = threadIdx.x;
  if (r >= R) return;

  const float4* h4 = reinterpret_cast<const float4*>(h + ((unsigned long long)bt * H_STRIDE + (H_BCAST ? 0 : g)) * D);
  const float4* m4 = reinterpret_cast<const float4*>(msgs + ((unsigned long long)bt * 4 + (M_OFF + g)) * D);
  const uint4* wrow = w_down + ((unsigned long long)g * R + r) * ROW_U4;

  float ssh = 0.0f, ssm = 0.0f, acc_h = 0.0f, acc_m = 0.0f;
  for (int j = lane; j < HALF_U4; j += 32) {{
    float4 ha = h4[j * 2 + 0], hb = h4[j * 2 + 1];
    float4 ma = m4[j * 2 + 0], mb = m4[j * 2 + 1];
    ssh = fmaf(ha.x, ha.x, ssh); ssh = fmaf(ha.y, ha.y, ssh); ssh = fmaf(ha.z, ha.z, ssh); ssh = fmaf(ha.w, ha.w, ssh);
    ssh = fmaf(hb.x, hb.x, ssh); ssh = fmaf(hb.y, hb.y, ssh); ssh = fmaf(hb.z, hb.z, ssh); ssh = fmaf(hb.w, hb.w, ssh);
    ssm = fmaf(ma.x, ma.x, ssm); ssm = fmaf(ma.y, ma.y, ssm); ssm = fmaf(ma.z, ma.z, ssm); ssm = fmaf(ma.w, ma.w, ssm);
    ssm = fmaf(mb.x, mb.x, ssm); ssm = fmaf(mb.y, mb.y, ssm); ssm = fmaf(mb.z, mb.z, ssm); ssm = fmaf(mb.w, mb.w, ssm);
    acc_h += ldot8_{tag}(wrow[j], ha, hb);
    acc_m += ldot8_{tag}(wrow[HALF_U4 + j], ma, mb);
  }}
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {{
    ssh += __shfl_down_sync(0xffffffffu, ssh, off);
    ssm += __shfl_down_sync(0xffffffffu, ssm, off);
    acc_h += __shfl_down_sync(0xffffffffu, acc_h, off);
    acc_m += __shfl_down_sync(0xffffffffu, acc_m, off);
  }}
  if (lane == 0) {{
    float inv_h = rsqrtf(ssh * (1.0f / D) + EPS);
    float inv_m = rsqrtf(ssm * (1.0f / D) + EPS);
    out_z[((unsigned long long)bt * G + g) * R + r] = acc_h * inv_h + acc_m * inv_m;
  }}
}}
"""

_LOOP_CTRL_DOWN_TC_BODY = """
{extra_header}
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out_z,
    const float* __restrict__ h,
    const float* __restrict__ msgs,
    const uint4* __restrict__ w_down{pb_param}) {{
  constexpr int BT = {BT};
  constexpr int TILE_M = {tile_m};
  constexpr int M_REPS = TILE_M / 32;
  constexpr int TILE_K = {tile_k};
  constexpr int KS_ITERS = TILE_K / 16;
  constexpr int G = {G};
  constexpr int R = {R};
  constexpr int D = {D};
  constexpr int D4 = D / 4;
  constexpr int HALF_U4 = D / 8;
  constexpr int ROW_U4 = D / 4;
  constexpr int M_OFF = {m_off};
  constexpr int H_BCAST = {h_bcast};
  constexpr int H_STRIDE = H_BCAST ? 1 : G;
  constexpr float EPS = {eps}f;

  int n0 = blockIdx.x * 64;
  int g = blockIdx.y;
  int m0 = blockIdx.z * TILE_M;
  int m_eff = {m_eff_expr};
  if (m0 >= m_eff) return;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int wm = warp >> 1;  // 0..1 (M_REPS*16 M rows per warp)
  int wn = warp & 1;   // 0..1 (32 N cols = 4x8)
  int gq = lane >> 2;
  int lt = lane & 3;

  __shared__ float sh_inv_h[TILE_M];
  __shared__ float sh_inv_m[TILE_M];
  __shared__ __align__(16) {sh_dt} sh_x[TILE_M][TILE_K + 8];
  __shared__ __align__(16) {sh_dt} sh_w[64][TILE_K + 8];

  constexpr int ROWS_PER_WARP = TILE_M / 4;
  for (int i = 0; i < ROWS_PER_WARP; i++) {{
    int mr = warp * ROWS_PER_WARP + i;
    int gm = m0 + mr;
    if (gm < m_eff) {{
      const float4* h4 = reinterpret_cast<const float4*>(h + ((unsigned long long)gm * H_STRIDE + (H_BCAST ? 0 : g)) * D);
      const float4* m4 = reinterpret_cast<const float4*>(msgs + ((unsigned long long)gm * 4 + (M_OFF + g)) * D);
      float ssh = 0.0f, ssm = 0.0f;
      for (int j = lane; j < D4; j += 32) {{
        float4 hv = h4[j], mv = m4[j];
        ssh = fmaf(hv.x, hv.x, ssh); ssh = fmaf(hv.y, hv.y, ssh); ssh = fmaf(hv.z, hv.z, ssh); ssh = fmaf(hv.w, hv.w, ssh);
        ssm = fmaf(mv.x, mv.x, ssm); ssm = fmaf(mv.y, mv.y, ssm); ssm = fmaf(mv.z, mv.z, ssm); ssm = fmaf(mv.w, mv.w, ssm);
      }}
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {{
        ssh += __shfl_down_sync(0xffffffffu, ssh, off);
        ssm += __shfl_down_sync(0xffffffffu, ssm, off);
      }}
      if (lane == 0) {{
        sh_inv_h[mr] = rsqrtf(ssh * (1.0f / D) + EPS);
        sh_inv_m[mr] = rsqrtf(ssm * (1.0f / D) + EPS);
      }}
    }} else if (lane == 0) {{
      sh_inv_h[mr] = 0.0f;
      sh_inv_m[mr] = 0.0f;
    }}
  }}
  __syncthreads();

  float d[M_REPS][4][4];
  #pragma unroll
  for (int mi = 0; mi < M_REPS; mi++)
    #pragma unroll
    for (int ni = 0; ni < 4; ni++)
      d[mi][ni][0] = d[mi][ni][1] = d[mi][ni][2] = d[mi][ni][3] = 0.0f;

  constexpr int X_F4_ROW = TILE_K / 4;
  constexpr int X_LOADS = TILE_M * X_F4_ROW;
  constexpr int W_U4_ROW = TILE_K / 8;
  constexpr int W_LOADS = 64 * W_U4_ROW;

  for (int half_p = 0; half_p < 2; half_p++) {{
    int w_k_off = half_p * HALF_U4;
    for (int k0 = 0; k0 < D; k0 += TILE_K) {{
      #pragma unroll
      for (int idx = tid; idx < X_LOADS; idx += 128) {{
        int mr = idx / X_F4_ROW;
        int kc = (idx % X_F4_ROW) * 4;
        int gm = m0 + mr;
        float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
        if (gm < m_eff) {{
          float sc = (half_p == 0) ? sh_inv_h[mr] : sh_inv_m[mr];
          const float* xp = (half_p == 0)
            ? (h + ((unsigned long long)gm * H_STRIDE + (H_BCAST ? 0 : g)) * D + k0 + kc)
            : (msgs + ((unsigned long long)gm * 4 + (M_OFF + g)) * D + k0 + kc);
          float4 raw = *reinterpret_cast<const float4*>(xp);
          xv = make_float4(raw.x * sc, raw.y * sc, raw.z * sc, raw.w * sc);
        }}
        {x_store}
      }}
      #pragma unroll
      for (int idx = tid; idx < W_LOADS; idx += 128) {{
        int nr = idx / W_U4_ROW;
        int kc = (idx % W_U4_ROW) * 8;
        int gn = n0 + nr;
        if (gn < R) {{
          uint4 w4 = w_down[((unsigned long long)g * R + gn) * ROW_U4 + w_k_off + ((k0 + kc) >> 3)];
          *reinterpret_cast<uint4*>(&sh_w[nr][kc]) = w4;
        }} else {{
          *reinterpret_cast<uint4*>(&sh_w[nr][kc]) = make_uint4(0, 0, 0, 0);
        }}
      }}
      __syncthreads();

      #pragma unroll
      for (int ks = 0; ks < KS_ITERS; ks++) {{
        #pragma unroll
        for (int mi = 0; mi < M_REPS; mi++) {{
          int mr_base = wm * (M_REPS * 16) + mi * 16;
          unsigned int a0, a1, a2, a3;
          {load_a}
          #pragma unroll
          for (int ni = 0; ni < 4; ni++) {{
            unsigned int b0, b1;
            {load_b}
            {mma_call}(d[mi][ni], a0, a1, a2, a3, b0, b1);
          }}
        }}
      }}
      __syncthreads();
    }}
  }}

  #pragma unroll
  for (int mi = 0; mi < M_REPS; mi++) {{
    int gm0 = m0 + wm * (M_REPS * 16) + mi * 16 + gq;
    int gm1 = gm0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) {{
      int col = n0 + wn * 32 + ni * 8 + 2 * lt;
      if (gm0 < m_eff) {{
        if (col < R) out_z[((unsigned long long)gm0 * G + g) * R + col] = d[mi][ni][0];
        if (col + 1 < R) out_z[((unsigned long long)gm0 * G + g) * R + col + 1] = d[mi][ni][1];
      }}
      if (gm1 < m_eff) {{
        if (col < R) out_z[((unsigned long long)gm1 * G + g) * R + col] = d[mi][ni][2];
        if (col + 1 < R) out_z[((unsigned long long)gm1 * G + g) * R + col + 1] = d[mi][ni][3];
      }}
    }}
  }}
}}
"""

_LOOP_CTRL_DOWN_TC_1PASS_BODY = """
{extra_header}extern "C" __global__ void __launch_bounds__(256, 2) {name}(
    float* __restrict__ out_z,
    const {in_ct}* __restrict__ h_in,
    const {in_ct}* __restrict__ m_in,
    const uint4* __restrict__ w_down{pb_param}) {{
  constexpr int BT = {BT};
  constexpr int TILE_M = 64;
  constexpr int TILE_K = 64;
  constexpr int KS_ITERS = 4;
  constexpr int G = {G};
  constexpr int R = {R};
  constexpr int D = {D};
  constexpr int HALF_U4 = D / 8;
  constexpr int ROW_U4 = D / 4;
  constexpr int M_OFF = {m_off};
  constexpr int H_BCAST = {h_bcast};
  constexpr int H_STRIDE = H_BCAST ? 1 : G;
  constexpr float EPS = {eps}f;

  int n0 = blockIdx.x * 64;
  int g = blockIdx.y;
  int m0 = blockIdx.z * TILE_M;
  int m_eff = {m_eff_expr};
  if (m0 >= m_eff) return;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int wm = warp >> 1;  // 0..3 (16 rows/warp -> 64 rows/CTA)
  int wn = warp & 1;   // 0..1 (32 cols/warp -> 64 cols/CTA)
  int gq = lane >> 2;
  int lt = lane & 3;

  __shared__ float sh_ss_h[TILE_M];
  __shared__ float sh_ss_m[TILE_M];
  __shared__ __align__(16) __nv_bfloat16 sh_x[TILE_M][TILE_K + 8];
  __shared__ __align__(16) __nv_bfloat16 sh_w[64][TILE_K + 8];
  if (tid < TILE_M) {{ sh_ss_h[tid] = 0.0f; sh_ss_m[tid] = 0.0f; }}
  __syncthreads();

  float d_h[4][4], d_m[4][4];
  #pragma unroll
  for (int ni = 0; ni < 4; ni++) {{
    d_h[ni][0] = d_h[ni][1] = d_h[ni][2] = d_h[ni][3] = 0.0f;
    d_m[ni][0] = d_m[ni][1] = d_m[ni][2] = d_m[ni][3] = 0.0f;
  }}

  int mr0 = tid >> 3;  // 0..31
  int mr1 = mr0 + 32;  // 32..63
  int kc8 = tid & 7;   // 0..7 (8 threads/row -> warp-shuffle row sum of squares)
  int gm0 = m0 + mr0;
  int gm1 = m0 + mr1;
  int h_g = H_BCAST ? 0 : g;

  for (int half_p = 0; half_p < 2; half_p++) {{
    int w_k_off = half_p * HALF_U4;
    float ss0 = 0.0f, ss1 = 0.0f;
    for (int k0 = 0; k0 < D; k0 += TILE_K) {{
      int ku4 = (k0 >> 3) + kc8;
      {x_load_and_ss}
      int gn0 = n0 + mr0, gn1 = n0 + mr1;
      {w_load}
      __syncthreads();

      #pragma unroll
      for (int ks = 0; ks < KS_ITERS; ks++) {{
        unsigned int a0, a1, a2, a3;
        ldmatrix_x4(a0, a1, a2, a3, &sh_x[wm * 16 + (lane & 15)][ks * 16 + ((lane >> 4) * 8)]);
        #pragma unroll
        for (int ni = 0; ni < 4; ni++) {{
          unsigned int b0, b1;
          ldmatrix_x2(b0, b1, &sh_w[wn * 32 + ni * 8 + (lane & 7)][ks * 16 + (((lane >> 3) & 1) * 8)]);
          if (half_p == 0) tc_mma_m16n8k16(d_h[ni], a0, a1, a2, a3, b0, b1);
          else             tc_mma_m16n8k16(d_m[ni], a0, a1, a2, a3, b0, b1);
        }}
      }}
      __syncthreads();
    }}
    ss0 += __shfl_xor_sync(0xffffffffu, ss0, 4);
    ss0 += __shfl_xor_sync(0xffffffffu, ss0, 2);
    ss0 += __shfl_xor_sync(0xffffffffu, ss0, 1);
    ss1 += __shfl_xor_sync(0xffffffffu, ss1, 4);
    ss1 += __shfl_xor_sync(0xffffffffu, ss1, 2);
    ss1 += __shfl_xor_sync(0xffffffffu, ss1, 1);
    if (kc8 == 0) {{
      if (half_p == 0) {{
        sh_ss_h[mr0] = (gm0 < m_eff) ? rsqrtf(ss0 * (1.0f / D) + EPS) : 0.0f;
        sh_ss_h[mr1] = (gm1 < m_eff) ? rsqrtf(ss1 * (1.0f / D) + EPS) : 0.0f;
      }} else {{
        sh_ss_m[mr0] = (gm0 < m_eff) ? rsqrtf(ss0 * (1.0f / D) + EPS) : 0.0f;
        sh_ss_m[mr1] = (gm1 < m_eff) ? rsqrtf(ss1 * (1.0f / D) + EPS) : 0.0f;
      }}
    }}
  }}
  __syncthreads();

  int r0 = wm * 16 + gq, r1 = r0 + 8;
  float ih0 = sh_ss_h[r0], im0 = sh_ss_m[r0];
  float ih1 = sh_ss_h[r1], im1 = sh_ss_m[r1];
  int g0m = m0 + r0, g1m = m0 + r1;
  #pragma unroll
  for (int ni = 0; ni < 4; ni++) {{
    int col = n0 + wn * 32 + ni * 8 + 2 * lt;
    if (g0m < m_eff) {{
      if (col < R)     out_z[((unsigned long long)g0m * G + g) * R + col]     = fmaf(d_h[ni][0], ih0, d_m[ni][0] * im0);
      if (col + 1 < R) out_z[((unsigned long long)g0m * G + g) * R + col + 1] = fmaf(d_h[ni][1], ih0, d_m[ni][1] * im0);
    }}
    if (g1m < m_eff) {{
      if (col < R)     out_z[((unsigned long long)g1m * G + g) * R + col]     = fmaf(d_h[ni][2], ih1, d_m[ni][2] * im1);
      if (col + 1 < R) out_z[((unsigned long long)g1m * G + g) * R + col + 1] = fmaf(d_h[ni][3], ih1, d_m[ni][3] * im1);
    }}
  }}
}}
"""

def cuda_loop_ctrl_down(h:Tensor, msgs:Tensor, w_down:Tensor, native_dt:DType,
                        G:int, R:int, D:int, m_off:int, h_broadcast:bool, eps:float=1e-6,
                        pos_buf:Tensor|None=None) -> Tensor:
  assert D % 8 == 0 and native_dt in (dtypes.bfloat16, dtypes.float16)
  B, T = int(msgs.shape[0]), int(msgs.shape[1])
  BT = B * T
  dev = h.device
  assert isinstance(dev, str)
  header, tag, vec2, to_f2 = _half_traits(native_dt)
  out = Tensor.empty((BT, G, R), dtype=dtypes.float32, device=dev)

  if BT >= 128 and D % 64 == 0 and native_dt in (dtypes.bfloat16, dtypes.float16):
    has_pb = pos_buf is not None
    in_bf16 = int(h.dtype == dtypes.bfloat16 and msgs.dtype == dtypes.bfloat16)
    h_c = _as_contig(h, dtypes.bfloat16 if in_bf16 else dtypes.float32).reshape(BT, 1 if h_broadcast else G, D)
    m_c = _as_contig(msgs, dtypes.bfloat16 if in_bf16 else dtypes.float32).reshape(BT, 4, D)
    pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
    m_eff_expr = "min(BT, pos_buf[1])" if has_pb else "BT"
    if native_dt == dtypes.bfloat16:
      extra_header = ""
      w_load = (
        "*reinterpret_cast<uint4*>(&sh_w[mr0][kc8 * 8]) = (gn0 < R) ? w_down[((unsigned long long)g * R + gn0) * ROW_U4 + w_k_off + ku4] : make_uint4(0u, 0u, 0u, 0u);\n"
        "      *reinterpret_cast<uint4*>(&sh_w[mr1][kc8 * 8]) = (gn1 < R) ? w_down[((unsigned long long)g * R + gn1) * ROW_U4 + w_k_off + ku4] : make_uint4(0u, 0u, 0u, 0u);")
    else:
      extra_header = "#include <cuda_fp16.h>\n"
      w_load = (
        "uint4 w0 = (gn0 < R) ? w_down[((unsigned long long)g * R + gn0) * ROW_U4 + w_k_off + ku4] : make_uint4(0u, 0u, 0u, 0u);\n"
        "      uint4 w1 = (gn1 < R) ? w_down[((unsigned long long)g * R + gn1) * ROW_U4 + w_k_off + ku4] : make_uint4(0u, 0u, 0u, 0u);\n"
        "      const __half2* hw0 = reinterpret_cast<const __half2*>(&w0);\n"
        "      const __half2* hw1 = reinterpret_cast<const __half2*>(&w1);\n"
        "      __nv_bfloat162* sw0 = reinterpret_cast<__nv_bfloat162*>(&sh_w[mr0][kc8 * 8]);\n"
        "      __nv_bfloat162* sw1 = reinterpret_cast<__nv_bfloat162*>(&sh_w[mr1][kc8 * 8]);\n"
        "      #pragma unroll\n"
        "      for (int e = 0; e < 4; e++) {\n"
        "        float2 f0 = __half22float2(hw0[e]); float2 f1 = __half22float2(hw1[e]);\n"
        "        sw0[e] = __floats2bfloat162_rn(f0.x, f0.y);\n"
        "        sw1[e] = __floats2bfloat162_rn(f1.x, f1.y);\n"
        "      }")
    if in_bf16:
      in_ct = "uint4"
      x_load_and_ss = (
        "uint4 x0 = (gm0 < m_eff) ? ((half_p == 0) ? h_in[((unsigned long long)gm0 * H_STRIDE + h_g) * HALF_U4 + ku4] : m_in[((unsigned long long)gm0 * 4 + (M_OFF + g)) * HALF_U4 + ku4]) : make_uint4(0u, 0u, 0u, 0u);\n"
        "      uint4 x1 = (gm1 < m_eff) ? ((half_p == 0) ? h_in[((unsigned long long)gm1 * H_STRIDE + h_g) * HALF_U4 + ku4] : m_in[((unsigned long long)gm1 * 4 + (M_OFF + g)) * HALF_U4 + ku4]) : make_uint4(0u, 0u, 0u, 0u);\n"
        "      *reinterpret_cast<uint4*>(&sh_x[mr0][kc8 * 8]) = x0;\n"
        "      *reinterpret_cast<uint4*>(&sh_x[mr1][kc8 * 8]) = x1;\n"
        "      const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&x0);\n"
        "      const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&x1);\n"
        "      #pragma unroll\n"
        "      for (int e = 0; e < 4; e++) {\n"
        "        float2 f0 = __bfloat1622float2(p0[e]); float2 f1 = __bfloat1622float2(p1[e]);\n"
        "        ss0 = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, ss0));\n"
        "        ss1 = fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, ss1));\n"
        "      }")
    else:
      in_ct = "float4"
      x_load_and_ss = (
        "unsigned long long row0 = (half_p == 0) ? ((unsigned long long)gm0 * H_STRIDE + h_g) : ((unsigned long long)gm0 * 4 + (M_OFF + g));\n"
        "      unsigned long long row1 = (half_p == 0) ? ((unsigned long long)gm1 * H_STRIDE + h_g) : ((unsigned long long)gm1 * 4 + (M_OFF + g));\n"
        "      const float4* src_p = (half_p == 0) ? h_in : m_in;\n"
        "      float4 a0 = (gm0 < m_eff) ? src_p[row0 * (D / 4) + ku4 * 2 + 0] : make_float4(0.f, 0.f, 0.f, 0.f);\n"
        "      float4 b0 = (gm0 < m_eff) ? src_p[row0 * (D / 4) + ku4 * 2 + 1] : make_float4(0.f, 0.f, 0.f, 0.f);\n"
        "      float4 a1 = (gm1 < m_eff) ? src_p[row1 * (D / 4) + ku4 * 2 + 0] : make_float4(0.f, 0.f, 0.f, 0.f);\n"
        "      float4 b1 = (gm1 < m_eff) ? src_p[row1 * (D / 4) + ku4 * 2 + 1] : make_float4(0.f, 0.f, 0.f, 0.f);\n"
        "      ss0 = fmaf(a0.x, a0.x, fmaf(a0.y, a0.y, fmaf(a0.z, a0.z, fmaf(a0.w, a0.w, fmaf(b0.x, b0.x, fmaf(b0.y, b0.y, fmaf(b0.z, b0.z, fmaf(b0.w, b0.w, ss0))))))));\n"
        "      ss1 = fmaf(a1.x, a1.x, fmaf(a1.y, a1.y, fmaf(a1.z, a1.z, fmaf(a1.w, a1.w, fmaf(b1.x, b1.x, fmaf(b1.y, b1.y, fmaf(b1.z, b1.z, fmaf(b1.w, b1.w, ss1))))))));\n"
        "      __nv_bfloat162* d0 = reinterpret_cast<__nv_bfloat162*>(&sh_x[mr0][kc8 * 8]);\n"
        "      __nv_bfloat162* d1 = reinterpret_cast<__nv_bfloat162*>(&sh_x[mr1][kc8 * 8]);\n"
        "      d0[0] = __floats2bfloat162_rn(a0.x, a0.y); d0[1] = __floats2bfloat162_rn(a0.z, a0.w);\n"
        "      d0[2] = __floats2bfloat162_rn(b0.x, b0.y); d0[3] = __floats2bfloat162_rn(b0.z, b0.w);\n"
        "      d1[0] = __floats2bfloat162_rn(a1.x, a1.y); d1[1] = __floats2bfloat162_rn(a1.z, a1.w);\n"
        "      d1[2] = __floats2bfloat162_rn(b1.x, b1.y); d1[3] = __floats2bfloat162_rn(b1.z, b1.w);")
    name = f"cuda_loop_down_1p_{tag}_{BT}_{G}_{R}_{D}_{m_off}_{int(h_broadcast)}_{int(has_pb)}_{in_bf16}"
    src = _TC_MMA_HELPER + _LOOP_CTRL_DOWN_TC_1PASS_BODY.format(
      extra_header=extra_header, name=name, in_ct=in_ct, BT=BT, G=G, R=R, D=D, m_off=m_off, h_bcast=int(h_broadcast),
      eps=repr(float(eps)), pb_param=pb_param, m_eff_expr=m_eff_expr, x_load_and_ss=x_load_and_ss, w_load=w_load)
    lib = _compile_cuda(dev, name, src)
    g0, g2 = ceildiv(R, 64), ceildiv(BT, 64)
    est = Estimates(ops=BT * G * R * D * 4, mem=G * R * 2 * D * 2 * g2 + BT * G * D * (4 if in_bf16 else 8))
    extra_1p: list[Tensor] = [pos_buf] if has_pb and pos_buf is not None else []
    def fxn_1p(*uops:UOp) -> UOp:
      lidx = UOp.special(256, "lidx0")
      gidx0 = UOp.special(g0, "gidx0")
      gidx1 = UOp.special(G, "gidx1")
      gidx2 = UOp.special(g2, "gidx2")
      sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, gidx2, arg=KernelInfo(name=name, estimates=est))
      return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))
    return out.custom_kernel(h_c, m_c, w_down, *extra_1p, fxn=fxn_1p)[0]

  h_c = _as_contig(h, dtypes.float32).reshape(BT, 1 if h_broadcast else G, D)
  m_c = _as_contig(msgs, dtypes.float32).reshape(BT, 4, D)

  if BT >= 128 and D % 32 == 0:
    has_pb = pos_buf is not None
    tile_m = 32
    use_f16 = (native_dt == dtypes.float16)
    tile_k = 64 if (D % 64 == 0) else 32
    if use_f16:
      tc_hdr = _FP16_TC_MMA_HELPER
      extra_header, sh_dt, mma_call = "", "__half", "tc_mma_m16n8k16_f16"
      x_store = ("__half2* dst = reinterpret_cast<__half2*>(&sh_x[mr][kc]);\n"
                 "        dst[0] = __floats2half2_rn(clamp_f16(xv.x), clamp_f16(xv.y));\n"
                 "        dst[1] = __floats2half2_rn(clamp_f16(xv.z), clamp_f16(xv.w));")
      load_a = "ldmatrix_x4(a0, a1, a2, a3, &sh_x[mr_base + (lane & 15)][ks * 16 + ((lane >> 4) * 8)]);"
      load_b = "ldmatrix_x2(b0, b1, &sh_w[wn * 32 + ni * 8 + (lane & 7)][ks * 16 + (((lane >> 3) & 1) * 8)]);"
    else:
      tc_hdr = _TC_MMA_HELPER
      extra_header, sh_dt, mma_call = "", "__nv_bfloat16", "tc_mma_m16n8k16"
      x_store = ("__nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(&sh_x[mr][kc]);\n"
                 "        dst[0] = __floats2bfloat162_rn(xv.x, xv.y);\n"
                 "        dst[1] = __floats2bfloat162_rn(xv.z, xv.w);")
      load_a = "ldmatrix_x4(a0, a1, a2, a3, &sh_x[mr_base + (lane & 15)][ks * 16 + ((lane >> 4) * 8)]);"
      load_b = "ldmatrix_x2(b0, b1, &sh_w[wn * 32 + ni * 8 + (lane & 7)][ks * 16 + (((lane >> 3) & 1) * 8)]);"
    name = f"cuda_loop_down_tc_{tag}_{BT}_{G}_{R}_{D}_{tile_m}_{tile_k}_{m_off}_{int(h_broadcast)}_{int(has_pb)}"
    pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
    m_eff_expr = "min(BT, pos_buf[1])" if has_pb else "BT"
    src = tc_hdr + _LOOP_CTRL_DOWN_TC_BODY.format(
      extra_header=extra_header, name=name, BT=BT, tile_m=tile_m, tile_k=tile_k, G=G, R=R, D=D,
      m_off=m_off, h_bcast=int(h_broadcast), eps=repr(float(eps)), pb_param=pb_param, m_eff_expr=m_eff_expr,
      sh_dt=sh_dt, x_store=x_store, load_a=load_a, load_b=load_b, mma_call=mma_call)
    lib = _compile_cuda(dev, name, src)
    g0, g2 = ceildiv(R, 64), ceildiv(BT, tile_m)
    est = Estimates(ops=BT * G * R * D * 4, mem=G * R * 2 * D * 2 * g2 + BT * G * D * 8)
    extra: list[Tensor] = [pos_buf] if has_pb and pos_buf is not None else []
    def fxn_tc(*uops:UOp) -> UOp:
      lidx = UOp.special(128, "lidx0")
      gidx0 = UOp.special(g0, "gidx0")
      gidx1 = UOp.special(G, "gidx1")
      gidx2 = UOp.special(g2, "gidx2")
      sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, gidx2, arg=KernelInfo(name=name, estimates=est))
      return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))
    return out.custom_kernel(h_c, m_c, w_down, *extra, fxn=fxn_tc)[0]

  if BT <= 8 and G == 1:
    name = f"cuda_loop_down_1w_{tag}_{G}_{R}_{D}_{m_off}_{int(h_broadcast)}"
    src = _LOOP_CTRL_DOWN_1W_SRC_TMPL.format(
      header=header, tag=tag, vec2=vec2, to_f2=to_f2, name=name,
      G=G, R=R, D=D, m_off=m_off, h_bcast=int(h_broadcast), eps=repr(float(eps)))
    lib = _compile_cuda(dev, name, src)
    est = Estimates(ops=BT * G * R * D * 4, mem=G * R * 2 * D * 2 + BT * G * D * 8)
    def fxn_1w(out_u:UOp, h_u:UOp, m_u:UOp, w_u:UOp) -> UOp:
      lidx = UOp.special(32, "lidx0")
      gidx0 = UOp.special(R, "gidx0")
      gidx1 = UOp.special(G, "gidx1")
      gidx2 = UOp.special(BT, "gidx2")
      sink = UOp.sink(out_u.base, h_u.base, m_u.base, w_u.base, lidx, gidx0, gidx1, gidx2,
                      arg=KernelInfo(name=name, estimates=est))
      return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))
    return out.custom_kernel(h_c, m_c, w_down, fxn=fxn_1w)[0]

  name = f"cuda_loop_down_{tag}_{G}_{R}_{D}_{m_off}_{int(h_broadcast)}"
  src = _LOOP_CTRL_DOWN_SRC_TMPL.format(
    header=header, tag=tag, vec2=vec2, to_f2=to_f2, name=name,
    G=G, R=R, D=D, m_off=m_off, h_bcast=int(h_broadcast), eps=repr(float(eps)))
  lib = _compile_cuda(dev, name, src)
  g0 = ceildiv(R, 4)
  est = Estimates(ops=BT * G * R * D * 4, mem=G * R * 2 * D * 2 + BT * G * D * 8)

  def fxn(out_u:UOp, h_u:UOp, m_u:UOp, w_u:UOp) -> UOp:
    lidx = UOp.special(128, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(G, "gidx1")
    gidx2 = UOp.special(BT, "gidx2")
    sink = UOp.sink(out_u.base, h_u.base, m_u.base, w_u.base, lidx, gidx0, gidx1, gidx2,
                    arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(h_c, m_c, w_down, fxn=fxn)[0]

_LOOP_CTRL_GATE_SRC_TMPL = """
{header}
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out,
    const float* __restrict__ h,
    const float* __restrict__ msgs,
    const float* __restrict__ z,
    const uint4* __restrict__ w_fg{pb_param}) {{
  constexpr int BT = {BT};
  constexpr int SH_T = {sh_t};
  constexpr int TILE_T = {tile_t};
  constexpr int G = {G};
  constexpr int D = {D};
  constexpr int M_OFF = {m_off};
  constexpr int H_BCAST = {h_bcast};
  constexpr int H_STRIDE = H_BCAST ? 1 : G;

  int tid = threadIdx.x;
  int grp = tid >> 3;   // 0..15 (16 output rows d per CTA)
  int sub = tid & 7;    // 0..7  (8 lanes = 64 rank elements via uint4!)
  int d = blockIdx.x * 16 + grp;
  int g = blockIdx.y;
  int m_eff = {m_eff_expr};
  int bt_start = blockIdx.z * TILE_T;
  if (bt_start >= m_eff) return;
  int bt_end = bt_start + TILE_T;
  if (bt_end > m_eff) bt_end = m_eff;

  float2 f0 = make_float2(0.0f, 0.0f), f1 = f0, f2 = f0, f3 = f0;
  float2 g0 = f0, g1 = f0, g2 = f0, g3 = f0;
  if (d < D) {{
    unsigned long long base = ((unsigned long long)g * D + d) * 16;
    uint4 wf = w_fg[base + sub];
    uint4 wg = w_fg[base + 8 + sub];
    const {vec2}* pf = reinterpret_cast<const {vec2}*>(&wf);
    const {vec2}* pg = reinterpret_cast<const {vec2}*>(&wg);
    f0 = {to_f2}(pf[0]); f1 = {to_f2}(pf[1]); f2 = {to_f2}(pf[2]); f3 = {to_f2}(pf[3]);
    g0 = {to_f2}(pg[0]); g1 = {to_f2}(pg[1]); g2 = {to_f2}(pg[2]); g3 = {to_f2}(pg[3]);
  }}

  __shared__ float sh_z[SH_T][64];
  for (int bt0 = bt_start; bt0 < bt_end; bt0 += SH_T) {{
    int n_t = bt_end - bt0;
    if (n_t > SH_T) n_t = SH_T;
    for (int i = tid; i < n_t * 64; i += 128) {{
      int ti = i >> 6;
      int r = i & 63;
      sh_z[ti][r] = z[((unsigned long long)(bt0 + ti) * G + g) * 64 + r];
    }}
    __syncthreads();

    for (int ti = 0; ti < n_t; ti++) {{
      const float* zp = &sh_z[ti][sub * 8];
      float fv = f0.x * zp[0];
      fv = fmaf(f0.y, zp[1], fv); fv = fmaf(f1.x, zp[2], fv); fv = fmaf(f1.y, zp[3], fv);
      fv = fmaf(f2.x, zp[4], fv); fv = fmaf(f2.y, zp[5], fv); fv = fmaf(f3.x, zp[6], fv); fv = fmaf(f3.y, zp[7], fv);
      float gv = g0.x * zp[0];
      gv = fmaf(g0.y, zp[1], gv); gv = fmaf(g1.x, zp[2], gv); gv = fmaf(g1.y, zp[3], gv);
      gv = fmaf(g2.x, zp[4], gv); gv = fmaf(g2.y, zp[5], gv); gv = fmaf(g3.x, zp[6], gv); gv = fmaf(g3.y, zp[7], gv);
      #pragma unroll
      for (int off = 4; off > 0; off >>= 1) {{
        fv += __shfl_down_sync(0xffffffffu, fv, off);
        gv += __shfl_down_sync(0xffffffffu, gv, off);
      }}
      if (sub == 0 && d < D) {{
        int bt = bt0 + ti;
        float hv = h[((unsigned long long)bt * H_STRIDE + (H_BCAST ? 0 : g)) * D + d];
        float mv = msgs[((unsigned long long)bt * 4 + (M_OFF + g)) * D + d];
        out[((unsigned long long)bt * G + g) * D + d] = hv * (1.0f - tanhf(fv)) + mv * tanhf(gv);
      }}
    }}
    __syncthreads();
  }}
}}
"""

_LOOP_CTRL_GATE_TC_BODY = """
{extra_header}
extern "C" __global__ void __launch_bounds__(256) {name}(
    {out_ct}* __restrict__ out,
    const {in_ct}* __restrict__ h,
    const {in_ct}* __restrict__ msgs,
    const float* __restrict__ z,
    const uint4* __restrict__ w_fg{pb_param}) {{
  constexpr int BT = {BT};
  constexpr int G = {G};
  constexpr int D = {D};
  constexpr int M_OFF = {m_off};
  constexpr int H_BCAST = {h_bcast};
  constexpr int H_STRIDE = H_BCAST ? 1 : G;

  int n0 = blockIdx.x * 64;
  int g = blockIdx.y;
  int m0 = blockIdx.z * 64;
  int m_eff = {m_eff_expr};
  if (m0 >= m_eff) return;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int wm = warp >> 2;  // 0..1 (32 M-rows per warp)
  int wn = warp & 3;   // 0..3 (16 D-cols per warp -> 64 D-cols/CTA)
  int gq = lane >> 2;
  int lt = lane & 3;

  __shared__ union __align__(16) {{
    struct {{
      __half z[64][72];
      __half wf[64][72];
      __half wg[64][72];
    }} mma;
    struct {{
      float f[64][68];
      float g[64][68];
    }} epi;
  }} sh;

  // Stage sh.mma.z[64][64] (1024 float4s / 256 threads = 4 float4/thread)
  #pragma unroll
  for (int it = 0; it < 4; it++) {{
    int idx = it * 256 + tid;
    int mr = idx >> 4;
    int kc = (idx & 15) * 4;
    int gm = m0 + mr;
    float4 zv = (gm < m_eff) ? *reinterpret_cast<const float4*>(z + ((unsigned long long)gm * G + g) * 64 + kc)
                             : make_float4(0.f, 0.f, 0.f, 0.f);
    __half2* dst = reinterpret_cast<__half2*>(&sh.mma.z[mr][kc]);
    dst[0] = __floats2half2_rn(clamp_f16(zv.x), clamp_f16(zv.y));
    dst[1] = __floats2half2_rn(clamp_f16(zv.z), clamp_f16(zv.w));
  }}
  // Stage sh.mma.wf[64][64] & sh.mma.wg[64][64] (64 rows x 8 uint4 = 512 uint4 / 256 threads = 2 iters)
  {{
    int nr0 = tid >> 3;  // 0..31
    int k8 = tid & 7;    // 0..7
    #pragma unroll
    for (int it = 0; it < 2; it++) {{
      int nr = it * 32 + nr0;
      int d = n0 + nr;
      if (d < D) {{
        unsigned long long base = ((unsigned long long)g * D + d) * 16;
        uint4 wf = w_fg[base + k8];
        uint4 wg = w_fg[base + 8 + k8];
        {w_store}
      }} else {{
        *reinterpret_cast<uint4*>(&sh.mma.wf[nr][k8 * 8]) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sh.mma.wg[nr][k8 * 8]) = make_uint4(0, 0, 0, 0);
      }}
    }}
  }}
  __syncthreads();

  float df[2][2][4], dg[2][2][4];
  #pragma unroll
  for (int mi = 0; mi < 2; mi++)
    #pragma unroll
    for (int ni = 0; ni < 2; ni++) {{
      df[mi][ni][0] = df[mi][ni][1] = df[mi][ni][2] = df[mi][ni][3] = 0.0f;
      dg[mi][ni][0] = dg[mi][ni][1] = dg[mi][ni][2] = dg[mi][ni][3] = 0.0f;
    }}

  #pragma unroll
  for (int ks = 0; ks < 4; ks++) {{
    unsigned int a[2][4];
    #pragma unroll
    for (int mi = 0; mi < 2; mi++) {{
      ldmatrix_x4(a[mi][0], a[mi][1], a[mi][2], a[mi][3], &sh.mma.z[wm * 32 + mi * 16 + (lane & 15)][ks * 16 + ((lane >> 4) * 8)]);
    }}
    #pragma unroll
    for (int ni = 0; ni < 2; ni++) {{
      int nr = wn * 16 + ni * 8 + (lane & 7);
      int kc = ks * 16 + (((lane >> 3) & 1) * 8);
      unsigned int bf0, bf1, bg0, bg1;
      ldmatrix_x2(bf0, bf1, &sh.mma.wf[nr][kc]);
      ldmatrix_x2(bg0, bg1, &sh.mma.wg[nr][kc]);
      tc_mma_m16n8k16_f16(df[0][ni], a[0][0], a[0][1], a[0][2], a[0][3], bf0, bf1);
      tc_mma_m16n8k16_f16(dg[0][ni], a[0][0], a[0][1], a[0][2], a[0][3], bg0, bg1);
      tc_mma_m16n8k16_f16(df[1][ni], a[1][0], a[1][1], a[1][2], a[1][3], bf0, bf1);
      tc_mma_m16n8k16_f16(dg[1][ni], a[1][0], a[1][1], a[1][2], a[1][3], bg0, bg1);
    }}
  }}

  __syncthreads();
  #pragma unroll
  for (int mi = 0; mi < 2; mi++) {{
    int r0 = wm * 32 + mi * 16 + gq;
    int r1 = r0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 2; ni++) {{
      int c0 = wn * 16 + ni * 8 + 2 * lt;
      sh.epi.f[r0][c0]     = 1.0f - tanhf(df[mi][ni][0]);
      sh.epi.f[r0][c0 + 1] = 1.0f - tanhf(df[mi][ni][1]);
      sh.epi.g[r0][c0]     = tanhf(dg[mi][ni][0]);
      sh.epi.g[r0][c0 + 1] = tanhf(dg[mi][ni][1]);
      sh.epi.f[r1][c0]     = 1.0f - tanhf(df[mi][ni][2]);
      sh.epi.f[r1][c0 + 1] = 1.0f - tanhf(df[mi][ni][3]);
      sh.epi.g[r1][c0]     = tanhf(dg[mi][ni][2]);
      sh.epi.g[r1][c0 + 1] = tanhf(dg[mi][ni][3]);
    }}
  }}
  __syncthreads();
  #pragma unroll
  for (int it = 0; it < 4; it++) {{
    int idx = it * 256 + tid;
    int mr = idx >> 4;
    int c4 = (idx & 15) * 4;
    int gm = m0 + mr;
    int col = n0 + c4;
    if (gm < m_eff && col < D) {{
      unsigned long long ho = ((unsigned long long)gm * H_STRIDE + (H_BCAST ? 0 : g)) * D + col;
      unsigned long long mo = ((unsigned long long)gm * 4 + (M_OFF + g)) * D + col;
      unsigned long long oo = ((unsigned long long)gm * G + g) * D + col;
      {hm_load}
      float4 fv = *reinterpret_cast<const float4*>(&sh.epi.f[mr][c4]);
      float4 gv = *reinterpret_cast<const float4*>(&sh.epi.g[mr][c4]);
      {out_store}
    }}
  }}
}}
"""

def cuda_loop_ctrl_gate(h:Tensor, msgs:Tensor, z:Tensor, w_fg:Tensor, native_dt:DType,
                        G:int, R:int, D:int, m_off:int, h_broadcast:bool,
                        pos_buf:Tensor|None=None, out_dtype:DType=dtypes.float32) -> Tensor:
  assert R == 64 and native_dt in (dtypes.bfloat16, dtypes.float16)
  B, T = int(msgs.shape[0]), int(msgs.shape[1])
  BT = B * T
  dev = h.device
  assert isinstance(dev, str)
  header, tag, vec2, to_f2 = _half_traits(native_dt)
  has_pb = pos_buf is not None
  pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
  m_eff_expr = "min(BT, pos_buf[1])" if has_pb else "BT"
  z_c = _as_contig(z, dtypes.float32).reshape(BT, G, R)
  extra: list[Tensor] = [pos_buf] if has_pb and pos_buf is not None else []

  if BT >= 64 and D % 4 == 0:
    in_bf16 = int(h.dtype == dtypes.bfloat16 and msgs.dtype == dtypes.bfloat16)
    out_bf16 = int(out_dtype == dtypes.bfloat16)
    h_c = _as_contig(h, dtypes.bfloat16 if in_bf16 else dtypes.float32).reshape(BT, 1 if h_broadcast else G, D)
    m_c = _as_contig(msgs, dtypes.bfloat16 if in_bf16 else dtypes.float32).reshape(BT, 4, D)
    out = Tensor.empty((BT, G, D), dtype=(dtypes.bfloat16 if out_bf16 else dtypes.float32), device=dev)
    extra_header = "#include <cuda_bf16.h>" if (native_dt == dtypes.bfloat16 or in_bf16 or out_bf16) else ""
    in_ct = "__nv_bfloat16" if in_bf16 else "float"
    out_ct = "__nv_bfloat16" if out_bf16 else "float"
    if in_bf16:
      hm_load = (
        "uint2 h2 = *reinterpret_cast<const uint2*>(h + ho);\n"
        "      uint2 m2 = *reinterpret_cast<const uint2*>(msgs + mo);\n"
        "      const __nv_bfloat162* hp = reinterpret_cast<const __nv_bfloat162*>(&h2);\n"
        "      const __nv_bfloat162* mp = reinterpret_cast<const __nv_bfloat162*>(&m2);\n"
        "      float2 h01 = __bfloat1622float2(hp[0]), h23 = __bfloat1622float2(hp[1]);\n"
        "      float2 m01 = __bfloat1622float2(mp[0]), m23 = __bfloat1622float2(mp[1]);\n"
        "      float4 hv = make_float4(h01.x, h01.y, h23.x, h23.y);\n"
        "      float4 mv = make_float4(m01.x, m01.y, m23.x, m23.y);")
    else:
      hm_load = (
        "float4 hv = *reinterpret_cast<const float4*>(h + ho);\n"
        "      float4 mv = *reinterpret_cast<const float4*>(msgs + mo);")
    if out_bf16:
      out_store = (
        "uint2 o2;\n"
        "      __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&o2);\n"
        "      op[0] = __floats2bfloat162_rn(fmaf(hv.x, fv.x, mv.x * gv.x), fmaf(hv.y, fv.y, mv.y * gv.y));\n"
        "      op[1] = __floats2bfloat162_rn(fmaf(hv.z, fv.z, mv.z * gv.z), fmaf(hv.w, fv.w, mv.w * gv.w));\n"
        "      *reinterpret_cast<uint2*>(out + oo) = o2;")
    else:
      out_store = (
        "*reinterpret_cast<float4*>(out + oo) = make_float4(\n"
        "        fmaf(hv.x, fv.x, mv.x * gv.x), fmaf(hv.y, fv.y, mv.y * gv.y),\n"
        "        fmaf(hv.z, fv.z, mv.z * gv.z), fmaf(hv.w, fv.w, mv.w * gv.w));")
    if native_dt == dtypes.float16:
      w_store = ("*reinterpret_cast<uint4*>(&sh.mma.wf[nr][k8 * 8]) = wf;\n"
                 "        *reinterpret_cast<uint4*>(&sh.mma.wg[nr][k8 * 8]) = wg;")
    else:
      w_store = ("const __nv_bfloat162* pf = reinterpret_cast<const __nv_bfloat162*>(&wf);\n"
                 "        const __nv_bfloat162* pg = reinterpret_cast<const __nv_bfloat162*>(&wg);\n"
                 "        __half2* df_p = reinterpret_cast<__half2*>(&sh.mma.wf[nr][k8 * 8]);\n"
                 "        __half2* dg_p = reinterpret_cast<__half2*>(&sh.mma.wg[nr][k8 * 8]);\n"
                 "        #pragma unroll\n        for (int e = 0; e < 4; e++) {\n"
                 "          float2 ff = __bfloat1622float2(pf[e]), fg = __bfloat1622float2(pg[e]);\n"
                 "          df_p[e] = __floats2half2_rn(clamp_f16(ff.x), clamp_f16(ff.y));\n"
                 "          dg_p[e] = __floats2half2_rn(clamp_f16(fg.x), clamp_f16(fg.y));\n"
                 "        }")
    name = f"cuda_loop_gate_tc_{tag}_{BT}_{G}_{D}_{m_off}_{int(h_broadcast)}_{int(has_pb)}_{in_bf16}_{out_bf16}"
    src = _FP16_TC_MMA_HELPER + _LOOP_CTRL_GATE_TC_BODY.format(
      extra_header=extra_header, name=name, in_ct=in_ct, out_ct=out_ct, hm_load=hm_load, out_store=out_store,
      BT=BT, G=G, D=D, m_off=m_off, h_bcast=int(h_broadcast),
      pb_param=pb_param, m_eff_expr=m_eff_expr, w_store=w_store)
    lib = _compile_cuda(dev, name, src)
    g0, g2 = ceildiv(D, 64), ceildiv(BT, 64)
    est = Estimates(ops=BT * G * D * R * 4, mem=G * D * 2 * R * 2 + BT * G * D * ((4 if in_bf16 else 8) + (2 if out_bf16 else 4)))

    def fxn_tc(*uops:UOp) -> UOp:
      lidx = UOp.special(256, "lidx0")
      gidx0 = UOp.special(g0, "gidx0")
      gidx1 = UOp.special(G, "gidx1")
      gidx2 = UOp.special(g2, "gidx2")
      sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, gidx2, arg=KernelInfo(name=name, estimates=est))
      return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

    res = out.custom_kernel(h_c, m_c, z_c, w_fg, *extra, fxn=fxn_tc)[0]
    return res.reshape(B, T, D) if G == 1 else res.reshape(B, T, G, D)

  h_c = _as_contig(h, dtypes.float32).reshape(BT, 1 if h_broadcast else G, D)
  m_c = _as_contig(msgs, dtypes.float32).reshape(BT, 4, D)
  out = Tensor.empty((BT, G, D), dtype=dtypes.float32, device=dev)

  tile_t = 64
  sh_t = min(BT, 32)
  g2 = ceildiv(BT, tile_t) if BT > tile_t else 1
  name = f"cuda_loop_gate_{tag}_{BT}_{G}_{D}_{m_off}_{int(h_broadcast)}_{int(has_pb)}"
  src = _LOOP_CTRL_GATE_SRC_TMPL.format(
    header=header, vec2=vec2, to_f2=to_f2, name=name,
    BT=BT, sh_t=sh_t, tile_t=tile_t, G=G, D=D, m_off=m_off, h_bcast=int(h_broadcast),
    pb_param=pb_param, m_eff_expr=m_eff_expr)
  lib = _compile_cuda(dev, name, src)
  g0 = ceildiv(D, 16)
  est = Estimates(ops=BT * G * D * R * 4, mem=G * D * 2 * R * 2 + BT * G * D * 12)

  def fxn(*uops:UOp) -> UOp:
    lidx = UOp.special(128, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(G, "gidx1")
    gidx2 = UOp.special(g2, "gidx2")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, gidx2, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  res = out.custom_kernel(h_c, m_c, z_c, w_fg, *extra, fxn=fxn)[0]
  return res.reshape(B, T, D) if G == 1 else res.reshape(B, T, G, D)

_REL_KV_PREP_SRC_TMPL = """
#include <cuda_fp16.h>
{fp8_header}
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ q_out,
    {kv_ct}* __restrict__ cache_kv,
    float* __restrict__ k_state,
    float* __restrict__ v_state,
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_clip_w,
    const float* __restrict__ k_conv_w,
    const float* __restrict__ v_conv_w,
    const int* __restrict__ pos_buf{taps_params}{kvsc_param}{hist_param}) {{
  constexpr int B_SZ = {B};
  constexpr int KV_B = {kv_b};
  constexpr int T_MAX = {T_max};
  constexpr int H = {H};
  constexpr int H_KV = {H_kv};
  constexpr int HD = 128;
  constexpr int KV_LEN = {kv_len};
  constexpr int WINDOW = {window};
  constexpr int Q_STRIDE = {q_stride};
  constexpr int Q_OFF = {q_off};
  constexpr int K_STRIDE = {k_stride};
  constexpr int K_OFF = {k_off};
  constexpr int V_STRIDE = {v_stride};
  constexpr int V_OFF = {v_off};
  constexpr float QK_CLIP = {qk_clip}f;
  constexpr float NORM_EPS = {norm_eps}f;
  constexpr float LOG_ALPHA = {log_alpha}f;
  constexpr float LOG_FLOOR = {log_floor}f;
  constexpr float INV_SQRT = {inv_sqrt}f;

  int blk = blockIdx.x;
  int b = blockIdx.y;
  int d = threadIdx.x; // 0..127
  int lane = d & 31;
  int warp = d >> 5;
  int kv_b = (B_SZ == 1) ? pos_buf[3] : ((pos_buf[3] == 2) ? pos_buf[4 + B_SZ + b] : b);
  int pos0 = (B_SZ > 1 && pos_buf[3] != 0) ? pos_buf[4 + b] : pos_buf[0];
  int n_tok = pos_buf[1];
  if (n_tok > T_MAX) n_tok = T_MAX;
  if (pos0 < 0) {{
    if (blk < H) {{
      for (int t = 0; t < n_tok; t++) q_out[(((unsigned long long)b * T_MAX + t) * H + blk) * HD + d] = 0.0f;
    }}
    return;
  }}

  __shared__ float sh_w[4];

  if (blk < H) {{
    int h = blk;
    float qc = q_clip_w[h * HD + d];
    for (int t = 0; t < n_tok; t++) {{
      int p = pos0 + t;
      float ls = (WINDOW > 0) ? 1.0f : (1.0f + LOG_ALPHA * logf(fmaxf(float(p + 1) / LOG_FLOOR, 1.0f)));
      unsigned long long qidx = ((unsigned long long)b * T_MAX + t) * Q_STRIDE + Q_OFF + h * HD + d;
      float val = q_in[qidx] * qc;
      float ss = val * val;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
      if (lane == 0) sh_w[warp] = ss;
      __syncthreads();
      float tot = sh_w[0] + sh_w[1] + sh_w[2] + sh_w[3];
      float scale = (QK_CLIP / fmaxf(sqrtf(tot), QK_CLIP)) * ls;
      q_out[(((unsigned long long)b * T_MAX + t) * H + h) * HD + d] = val * scale;
      __syncthreads();
    }}
  }} else if (blk < H + H_KV) {{
    int hkv = blk - H;
    int c = hkv * HD + d;
    int C = H_KV * HD;
    float w0 = k_conv_w[c * 4 + 0], w1 = k_conv_w[c * 4 + 1], w2 = k_conv_w[c * 4 + 2], w3 = k_conv_w[c * 4 + 3];
    unsigned long long sb = (unsigned long long)kv_b * 3 * C + c;
    float s0 = (pos0 == 0) ? 0.0f : k_state[sb + 0 * C];
    float s1 = (pos0 == 0) ? 0.0f : k_state[sb + 1 * C];
    float s2 = (pos0 == 0) ? 0.0f : k_state[sb + 2 * C];
    {k_hist_init}
    for (int t = 0; t < n_tok; t++) {{
      int p = pos0 + t;
      int slot = (WINDOW > 0) ? (p % KV_LEN) : p;
      unsigned long long kidx = ((unsigned long long)b * T_MAX + t) * K_STRIDE + K_OFF + c;
      float xv = k_in[kidx];
      {k_hist_step}
      {ktaps_load}
      float kc = (xv + (w0 + t0) * s0 + (w1 + t1) * s1 + (w2 + t2) * s2 + (w3 + t3) * xv) * INV_SQRT;
      s0 = s1; s1 = s2; s2 = xv;
      float ss = kc * kc;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
      if (lane == 0) sh_w[warp] = ss;
      __syncthreads();
      float tot = sh_w[0] + sh_w[1] + sh_w[2] + sh_w[3];
      float scale = QK_CLIP / fmaxf(sqrtf(tot), QK_CLIP);
      unsigned long long dst = ((((unsigned long long)0 * KV_B + kv_b) * H_KV + hkv) * KV_LEN + slot) * HD + d;
      {k_store}
      __syncthreads();
    }}
    k_state[sb + 0 * C] = s0; k_state[sb + 1 * C] = s1; k_state[sb + 2 * C] = s2;
  }} else {{
    int hkv = blk - (H + H_KV);
    int c = hkv * HD + d;
    int C = H_KV * HD;
    float w0 = v_conv_w[c * 4 + 0], w1 = v_conv_w[c * 4 + 1], w2 = v_conv_w[c * 4 + 2], w3 = v_conv_w[c * 4 + 3];
    unsigned long long sb = (unsigned long long)kv_b * 3 * C + c;
    float s0 = (pos0 == 0) ? 0.0f : v_state[sb + 0 * C];
    float s1 = (pos0 == 0) ? 0.0f : v_state[sb + 1 * C];
    float s2 = (pos0 == 0) ? 0.0f : v_state[sb + 2 * C];
    {v_hist_init}
    for (int t = 0; t < n_tok; t++) {{
      int p = pos0 + t;
      int slot = (WINDOW > 0) ? (p % KV_LEN) : p;
      unsigned long long vidx = ((unsigned long long)b * T_MAX + t) * V_STRIDE + V_OFF + c;
      float xv = v_in[vidx];
      {v_hist_step}
      {vtaps_load}
      float vc = (xv + (w0 + t0) * s0 + (w1 + t1) * s1 + (w2 + t2) * s2 + (w3 + t3) * xv) * INV_SQRT;
      s0 = s1; s1 = s2; s2 = xv;
      float ss = vc * vc;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
      if (lane == 0) sh_w[warp] = ss;
      __syncthreads();
      float tot = sh_w[0] + sh_w[1] + sh_w[2] + sh_w[3];
      float scale = rsqrtf(tot * (1.0f / 128.0f) + NORM_EPS);
      unsigned long long dst = ((((unsigned long long)1 * KV_B + kv_b) * H_KV + hkv) * KV_LEN + slot) * HD + d;
      {v_store}
      __syncthreads();
    }}
    v_state[sb + 0 * C] = s0; v_state[sb + 1 * C] = s1; v_state[sb + 2 * C] = s2;
  }}
}}
"""

_REL_KV_PREP_PAR_SRC_TMPL = """
#include <cuda_fp16.h>
{bf16_header}
{fp8_header}
extern "C" __global__ void __launch_bounds__(128) {name}(
    {q_out_ct}* __restrict__ q_out,
    {kv_ct}* __restrict__ cache_kv,
    const float* __restrict__ k_state,
    const float* __restrict__ v_state,
    const {in_ct}* __restrict__ q_in,
    const {in_ct}* __restrict__ k_in,
    const {in_ct}* __restrict__ v_in,
    const float* __restrict__ q_clip_w,
    const float* __restrict__ k_conv_w,
    const float* __restrict__ v_conv_w,
    const int* __restrict__ pos_buf{taps_params}{kvsc_param}) {{
  constexpr int B_SZ = {B};
  constexpr int KV_B = {kv_b};
  constexpr int T_MAX = {T_max};
  constexpr int TILE_T = {tile_t};
  constexpr int H = {H};
  constexpr int H_KV = {H_kv};
  constexpr int HD = 128;
  constexpr int KV_LEN = {kv_len};
  constexpr int WINDOW = {window};
  constexpr int Q_STRIDE = {q_stride};
  constexpr int Q_OFF = {q_off};
  constexpr int K_STRIDE = {k_stride};
  constexpr int K_OFF = {k_off};
  constexpr int V_STRIDE = {v_stride};
  constexpr int V_OFF = {v_off};
  constexpr float QK_CLIP = {qk_clip}f;
  constexpr float NORM_EPS = {norm_eps}f;
  constexpr float LOG_ALPHA = {log_alpha}f;
  constexpr float LOG_FLOOR = {log_floor}f;
  constexpr float INV_SQRT = {inv_sqrt}f;

  int blk = blockIdx.x;
  int t0_tile = blockIdx.y * TILE_T;
  int b = blockIdx.z;
  int d = threadIdx.x; // 0..127
  int lane = d & 31;
  int warp = d >> 5;
  int kv_b = (B_SZ == 1) ? pos_buf[3] : ((pos_buf[3] == 2) ? pos_buf[4 + B_SZ + b] : b);
  int pos0 = (B_SZ > 1 && pos_buf[3] != 0) ? pos_buf[4 + b] : pos_buf[0];
  int n_tok = pos_buf[1];
  if (n_tok > T_MAX) n_tok = T_MAX;
  if (pos0 < 0 || t0_tile >= n_tok) return;
  int t_end = t0_tile + TILE_T;
  if (t_end > n_tok) t_end = n_tok;

  __shared__ float sh_w[4];

  if (blk < H) {{
    int h = blk;
    float qc = q_clip_w[h * HD + d];
    for (int t = t0_tile; t < t_end; t++) {{
      int p = pos0 + t;
      float ls = (WINDOW > 0) ? 1.0f : (1.0f + LOG_ALPHA * logf(fmaxf(float(p + 1) / LOG_FLOOR, 1.0f)));
      unsigned long long qidx = ((unsigned long long)b * T_MAX + t) * Q_STRIDE + Q_OFF + h * HD + d;
      float val = {in_load_q} * qc;
      float ss = val * val;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
      if (lane == 0) sh_w[warp] = ss;
      __syncthreads();
      float tot = sh_w[0] + sh_w[1] + sh_w[2] + sh_w[3];
      float scale = (QK_CLIP / fmaxf(sqrtf(tot), QK_CLIP)) * ls;
      {q_out_store}
      __syncthreads();
    }}
  }} else if (blk < H + H_KV) {{
    int hkv = blk - H;
    int c = hkv * HD + d;
    int C = H_KV * HD;
    float w0 = k_conv_w[c * 4 + 0], w1 = k_conv_w[c * 4 + 1], w2 = k_conv_w[c * 4 + 2], w3 = k_conv_w[c * 4 + 3];
    unsigned long long sb = (unsigned long long)kv_b * 3 * C + c;
    auto get_k = [&](int idx) -> float {{
      if (idx >= 0) {{ unsigned long long _ki = ((unsigned long long)b * T_MAX + idx) * K_STRIDE + K_OFF + c; return {in_load_k}; }}
      if (pos0 == 0) return 0.0f;
      return k_state[sb + (unsigned long long)(idx + 3) * C];
    }};
    float s0 = get_k(t0_tile - 3), s1 = get_k(t0_tile - 2), s2 = get_k(t0_tile - 1);
    for (int t = t0_tile; t < t_end; t++) {{
      int p = pos0 + t;
      int slot = (WINDOW > 0) ? (p % KV_LEN) : p;
      unsigned long long _ki = ((unsigned long long)b * T_MAX + t) * K_STRIDE + K_OFF + c;
      float xv = {in_load_k};
      {ktaps_load}
      float kc = (xv + (w0 + t0) * s0 + (w1 + t1) * s1 + (w2 + t2) * s2 + (w3 + t3) * xv) * INV_SQRT;
      s0 = s1; s1 = s2; s2 = xv;
      float ss = kc * kc;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
      if (lane == 0) sh_w[warp] = ss;
      __syncthreads();
      float tot = sh_w[0] + sh_w[1] + sh_w[2] + sh_w[3];
      float scale = QK_CLIP / fmaxf(sqrtf(tot), QK_CLIP);
      unsigned long long dst = ((((unsigned long long)0 * KV_B + kv_b) * H_KV + hkv) * KV_LEN + slot) * HD + d;
      {k_store}
      __syncthreads();
    }}
  }} else {{
    int hkv = blk - (H + H_KV);
    int c = hkv * HD + d;
    int C = H_KV * HD;
    float w0 = v_conv_w[c * 4 + 0], w1 = v_conv_w[c * 4 + 1], w2 = v_conv_w[c * 4 + 2], w3 = v_conv_w[c * 4 + 3];
    unsigned long long sb = (unsigned long long)kv_b * 3 * C + c;
    auto get_v = [&](int idx) -> float {{
      if (idx >= 0) {{ unsigned long long _vi = ((unsigned long long)b * T_MAX + idx) * V_STRIDE + V_OFF + c; return {in_load_v}; }}
      if (pos0 == 0) return 0.0f;
      return v_state[sb + (unsigned long long)(idx + 3) * C];
    }};
    float s0 = get_v(t0_tile - 3), s1 = get_v(t0_tile - 2), s2 = get_v(t0_tile - 1);
    for (int t = t0_tile; t < t_end; t++) {{
      int p = pos0 + t;
      int slot = (WINDOW > 0) ? (p % KV_LEN) : p;
      unsigned long long _vi = ((unsigned long long)b * T_MAX + t) * V_STRIDE + V_OFF + c;
      float xv = {in_load_v};
      {vtaps_load}
      float vc = (xv + (w0 + t0) * s0 + (w1 + t1) * s1 + (w2 + t2) * s2 + (w3 + t3) * xv) * INV_SQRT;
      s0 = s1; s1 = s2; s2 = xv;
      float ss = vc * vc;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
      if (lane == 0) sh_w[warp] = ss;
      __syncthreads();
      float tot = sh_w[0] + sh_w[1] + sh_w[2] + sh_w[3];
      float scale = rsqrtf(tot * (1.0f / 128.0f) + NORM_EPS);
      unsigned long long dst = ((((unsigned long long)1 * KV_B + kv_b) * H_KV + hkv) * KV_LEN + slot) * HD + d;
      {v_store}
      __syncthreads();
    }}
  }}
}}
"""

_REL_KV_STATE_UPD_TMPL = """
{bf16_header}
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ k_state,
    float* __restrict__ v_state,
    const void* __restrict__ dep_q,
    const void* __restrict__ dep_kv,
    const {in_ct}* __restrict__ k_in,
    const {in_ct}* __restrict__ v_in,
    const int* __restrict__ pos_buf{hist_param}) {{
  constexpr int B_SZ = {B};
  constexpr int T_MAX = {T_max};
  constexpr int H_KV = {H_kv};
  constexpr int HD = 128;
  constexpr int C = H_KV * HD;
  constexpr int K_STRIDE = {k_stride};
  constexpr int K_OFF = {k_off};
  constexpr int V_STRIDE = {v_stride};
  constexpr int V_OFF = {v_off};
  (void)dep_q; (void)dep_kv;

  int blk = blockIdx.x;
  int b = blockIdx.y;
  int d = threadIdx.x;
  int kv_b = (B_SZ == 1) ? pos_buf[3] : ((pos_buf[3] == 2) ? pos_buf[4 + B_SZ + b] : b);
  int pos0 = (B_SZ > 1 && pos_buf[3] != 0) ? pos_buf[4 + b] : pos_buf[0];
  int n_tok = pos_buf[1];
  if (n_tok > T_MAX) n_tok = T_MAX;
  if (pos0 < 0 || n_tok <= 0) return;

  bool is_v = (blk >= H_KV);
  int hkv = is_v ? (blk - H_KV) : blk;
  int c = hkv * HD + d;
  float* st = is_v ? v_state : k_state;
  const {in_ct}* src = is_v ? v_in : k_in;
  int stride = is_v ? V_STRIDE : K_STRIDE;
  int off = is_v ? V_OFF : K_OFF;
  unsigned long long sb = (unsigned long long)kv_b * 3 * C + c;
  float os0 = (pos0 == 0) ? 0.0f : st[sb + 0 * C];
  float os1 = (pos0 == 0) ? 0.0f : st[sb + 1 * C];
  float os2 = (pos0 == 0) ? 0.0f : st[sb + 2 * C];
  auto get_val = [&](int idx) -> float {{
    if (idx >= 0) {{ unsigned long long _si = ((unsigned long long)b * T_MAX + idx) * stride + off + c; return {st_load}; }}
    if (idx == -1) return os2;
    if (idx == -2) return os1;
    return os0;
  }};
  {hist_store}
  st[sb + 0 * C] = get_val(n_tok - 3);
  st[sb + 1 * C] = get_val(n_tok - 2);
  st[sb + 2 * C] = get_val(n_tok - 1);
}}
"""

def cuda_rel_kv_prep(q_in:Tensor, k_in:Tensor, v_in:Tensor,
                     q_clip_f32:Tensor, k_conv_w_f32:Tensor, v_conv_w_f32:Tensor,
                     k_state:Tensor, v_state:Tensor, cache_kv:Tensor, pos_buf:Tensor,
                     B:int, T_max:int, H:int, H_kv:int, kv_len:int, window:int,
                     qk_clip:float, norm_eps:float, log_alpha:float, log_floor:float,
                     q_stride:int, q_off:int, k_stride:int, k_off:int, v_stride:int, v_off:int,
                     k_taps:Tensor|None=None, v_taps:Tensor|None=None,
                     k_hist:Tensor|None=None, v_hist:Tensor|None=None,
                     kv_scale:Tensor|None=None,
                     q_out_dtype:DType=dtypes.float32) -> tuple[Tensor, Tensor]:
  dev = q_in.device
  assert isinstance(dev, str)
  has_taps = k_taps is not None and v_taps is not None
  kv_fp8 = kv_scale is not None
  fp8_header = "#include <cuda_fp8.h>" if kv_fp8 else ""
  kv_ct = "unsigned char" if kv_fp8 else "__half"
  kvsc_param = ",\n    float* __restrict__ kv_scale" if kv_fp8 else ""
  def _fp8_store(var:str, kv_i:int) -> str:
    return (f"float _kv = {var} * scale;\n"
            f"      float _am = fabsf(_kv);\n"
            f"      #pragma unroll\n"
            f"      for (int off = 16; off > 0; off >>= 1) _am = fmaxf(_am, __shfl_xor_sync(0xffffffffu, _am, off));\n"
            f"      __syncthreads();\n"
            f"      if (lane == 0) sh_w[warp] = _am;\n"
            f"      __syncthreads();\n"
            f"      float _amx = fmaxf(fmaxf(sh_w[0], sh_w[1]), fmaxf(sh_w[2], sh_w[3]));\n"
            f"      float _sc = (_amx > 0.0f) ? (_amx * (1.0f / 448.0f)) : 1.0f;\n"
            f"      float _isc = (_amx > 0.0f) ? (448.0f / _amx) : 1.0f;\n"
            f"      __nv_fp8_e4m3 _q(_kv * _isc);\n"
            f"      cache_kv[dst] = _q.__x;\n"
            f"      if (d == 0) kv_scale[(((unsigned long long){kv_i} * KV_B + kv_b) * H_KV + hkv) * KV_LEN + slot] = _sc;")
  k_store = _fp8_store("kc", 0) if kv_fp8 else "cache_kv[dst] = __float2half(kc * scale);"
  v_store = _fp8_store("vc", 1) if kv_fp8 else "cache_kv[dst] = __float2half(vc * scale);"
  inv_sqrt = 1.0 / 3.0 if has_taps else (1.0 / math.sqrt(5.0))
  taps_params = (",\n    const float* __restrict__ k_taps,\n    const float* __restrict__ v_taps") if has_taps else ""
  if has_taps:
    ktaps_load = ("unsigned long long tidx = (((unsigned long long)b * T_MAX + t) * H_KV + hkv) * 4;\n"
                  "      float t0 = k_taps[tidx + 3], t1 = k_taps[tidx + 2], t2 = k_taps[tidx + 1], t3 = k_taps[tidx + 0];")
    vtaps_load = ("unsigned long long tidx = (((unsigned long long)b * T_MAX + t) * H_KV + hkv) * 4;\n"
                  "      float t0 = v_taps[tidx + 3], t1 = v_taps[tidx + 2], t2 = v_taps[tidx + 1], t3 = v_taps[tidx + 0];")
  else:
    ktaps_load = "float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;"
    vtaps_load = "float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;"
  use_par = T_max > (16 if getenv("FUSE_REL_KV_PREP", 1) else 1)
  in_bf16 = int(use_par and q_in.dtype == dtypes.bfloat16 and k_in.dtype == dtypes.bfloat16 and v_in.dtype == dtypes.bfloat16)
  q_out_f16 = int(use_par and q_out_dtype == dtypes.half)
  est = Estimates(ops=B * T_max * (H + 2 * H_kv) * 128 * 10, mem=B * T_max * (H * (4 if q_out_f16 else 8) + 2 * H_kv * (5 if kv_fp8 else 6)) * 128)
  q_out = Tensor.empty((B, T_max, H, 128), dtype=(dtypes.half if q_out_f16 else dtypes.float32), device=dev)
  in_dt_use = dtypes.bfloat16 if in_bf16 else dtypes.float32
  qi_c = _as_contig(q_in, in_dt_use)
  ki_c = qi_c if k_in is q_in else _as_contig(k_in, in_dt_use)
  vi_c = qi_c if v_in is q_in else _as_contig(v_in, in_dt_use)
  extra_taps: list[Tensor] = []
  if has_taps:
    assert k_taps is not None and v_taps is not None
    extra_taps = [_as_contig(k_taps, dtypes.float32), _as_contig(v_taps, dtypes.float32)]
  extra_kvsc: list[Tensor] = [kv_scale] if kv_fp8 and kv_scale is not None else []

  kv_b_dim = int(cache_kv.shape[1])
  kvb_sfx = f"_kvb{kv_b_dim}" if kv_b_dim != B else ""
  fp8_sfx = "_fp8" if kv_fp8 else ""
  b_sfx = f"_b{B}" if B > 1 else ""
  if use_par:
    bf16_header = "#include <cuda_bf16.h>" if in_bf16 else ""
    in_ct = "__nv_bfloat16" if in_bf16 else "float"
    in_load_q = "__bfloat162float(q_in[qidx])" if in_bf16 else "q_in[qidx]"
    in_load_k = "__bfloat162float(k_in[_ki])" if in_bf16 else "k_in[_ki]"
    in_load_v = "__bfloat162float(v_in[_vi])" if in_bf16 else "v_in[_vi]"
    st_load = "__bfloat162float(src[_si])" if in_bf16 else "src[_si]"
    q_out_ct = "__half" if q_out_f16 else "float"
    q_out_store = ("q_out[(((unsigned long long)b * T_MAX + t) * H + h) * HD + d] = __float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, val * scale)));"
                   if q_out_f16 else "q_out[(((unsigned long long)b * T_MAX + t) * H + h) * HD + d] = val * scale;")
    ibf_sfx = "_ibf16" if in_bf16 else ""
    qf16_sfx = "_qf16" if q_out_f16 else ""
    tile_t = 16
    g1 = ceildiv(T_max, tile_t)
    name_a = f"cuda_rel_kv_prep_par_{B}_{T_max}_{H}_{H_kv}_{kv_len}_{window}_{q_stride}_{q_off}_{k_stride}_{k_off}_{v_stride}_{v_off}_{int(has_taps)}{kvb_sfx}{fp8_sfx}{ibf_sfx}{qf16_sfx}"
    src_a = _REL_KV_PREP_PAR_SRC_TMPL.format(
      bf16_header=bf16_header, fp8_header=fp8_header, q_out_ct=q_out_ct, q_out_store=q_out_store,
      in_ct=in_ct, in_load_q=in_load_q, in_load_k=in_load_k, in_load_v=in_load_v,
      kv_ct=kv_ct, kvsc_param=kvsc_param, k_store=k_store, v_store=v_store,
      name=name_a, B=B, kv_b=kv_b_dim, T_max=T_max, tile_t=tile_t, H=H, H_kv=H_kv, kv_len=kv_len, window=window,
      q_stride=q_stride, q_off=q_off, k_stride=k_stride, k_off=k_off, v_stride=v_stride, v_off=v_off,
      qk_clip=repr(float(qk_clip)), norm_eps=repr(float(norm_eps)), log_alpha=repr(float(log_alpha)),
      log_floor=repr(float(log_floor)), inv_sqrt=repr(inv_sqrt),
      taps_params=taps_params, ktaps_load=ktaps_load, vtaps_load=vtaps_load)
    lib_a = _compile_cuda(dev, name_a, src_a)
    def fxn_a(*uops:UOp) -> UOp:
      lidx = UOp.special(128, "lidx0")
      gidx0 = UOp.special(H + 2 * H_kv, "gidx0")
      gidx1 = UOp.special(g1, "gidx1")
      gidx2 = UOp.special(B, "gidx2")
      sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, gidx2, arg=KernelInfo(name=name_a, estimates=est))
      return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src_a), UOp(Ops.BINARY, arg=lib_a)))
    res_a = q_out.custom_kernel(cache_kv, k_state, v_state, qi_c, ki_c, vi_c,
                                q_clip_f32, k_conv_w_f32, v_conv_w_f32, pos_buf, *extra_taps, *extra_kvsc, fxn=fxn_a)

    has_hist = k_hist is not None and v_hist is not None and T_max <= 16
    hist_len = int(k_hist.shape[1]) if (has_hist and k_hist is not None) else 11
    hist_param = ",\n    float* __restrict__ k_hist,\n    float* __restrict__ v_hist" if has_hist else ""
    hist_store = ("float* hs = is_v ? v_hist : k_hist;\n"
                  f"  unsigned long long hb = (unsigned long long)kv_b * {hist_len} * C + c;\n"
                  "  hs[hb + 0 * C] = os0; hs[hb + 1 * C] = os1; hs[hb + 2 * C] = os2;\n"
                  "  for (int t = 0; t < n_tok; t++) hs[hb + (3 + t) * C] = get_val(t);") if has_hist else ""
    name_b = f"cuda_rel_kv_st_{T_max}_{H_kv}_{k_stride}_{k_off}_{v_stride}_{v_off}{b_sfx}{ibf_sfx}" + (f"_h{hist_len}" if has_hist else "")
    src_b = _REL_KV_STATE_UPD_TMPL.format(
      bf16_header=bf16_header, in_ct=in_ct, st_load=st_load,
      name=name_b, B=B, T_max=T_max, H_kv=H_kv, k_stride=k_stride, k_off=k_off, v_stride=v_stride, v_off=v_off,
      hist_param=hist_param, hist_store=hist_store)
    lib_b = _compile_cuda(dev, name_b, src_b)
    est_b = Estimates(ops=B * 2 * H_kv * 128 * 4, mem=B * (34 if has_hist else 12) * H_kv * 128 * 4)
    def fxn_b(*uops:UOp) -> UOp:
      lidx = UOp.special(128, "lidx0")
      gidx0 = UOp.special(2 * H_kv, "gidx0")
      gidx1 = UOp.special(B, "gidx1")
      sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name_b, estimates=est_b))
      return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src_b), UOp(Ops.BINARY, arg=lib_b)))
    hist_extra = [k_hist, v_hist] if has_hist and k_hist is not None and v_hist is not None else []
    res_b = res_a[2].custom_kernel(res_a[3], res_a[0], res_a[1], ki_c, vi_c, pos_buf, *hist_extra, fxn=fxn_b)
    kv_out = res_b[3]
    if kv_fp8: kv_out._kv_scale_after = res_a[-1]
    return res_b[2], kv_out

  has_hist = k_hist is not None and v_hist is not None and 1 < T_max <= 16
  hist_len = int(k_hist.shape[1]) if (has_hist and k_hist is not None) else 11
  hist_param = ",\n    float* __restrict__ k_hist,\n    float* __restrict__ v_hist" if has_hist else ""
  k_hist_init = (f"unsigned long long khb = (unsigned long long)kv_b * {hist_len} * C + c;\n"
                 "    k_hist[khb + 0 * C] = s0; k_hist[khb + 1 * C] = s1; k_hist[khb + 2 * C] = s2;") if has_hist else ""
  k_hist_step = "k_hist[khb + (3 + t) * C] = xv;" if has_hist else ""
  v_hist_init = (f"unsigned long long vhb = (unsigned long long)kv_b * {hist_len} * C + c;\n"
                 "    v_hist[vhb + 0 * C] = s0; v_hist[vhb + 1 * C] = s1; v_hist[vhb + 2 * C] = s2;") if has_hist else ""
  v_hist_step = "v_hist[vhb + (3 + t) * C] = xv;" if has_hist else ""
  name = f"cuda_rel_kv_prep_{B}_{T_max}_{H}_{H_kv}_{kv_len}_{window}_{q_stride}_{q_off}_{k_stride}_{k_off}_{v_stride}_{v_off}_{int(has_taps)}{kvb_sfx}{fp8_sfx}" + (f"_h{hist_len}" if has_hist else "")
  src = _REL_KV_PREP_SRC_TMPL.format(
    fp8_header=fp8_header, kv_ct=kv_ct, kvsc_param=kvsc_param, hist_param=hist_param,
    k_hist_init=k_hist_init, k_hist_step=k_hist_step, v_hist_init=v_hist_init, v_hist_step=v_hist_step,
    k_store=k_store, v_store=v_store,
    name=name, B=B, kv_b=kv_b_dim, T_max=T_max, H=H, H_kv=H_kv, kv_len=kv_len, window=window,
    q_stride=q_stride, q_off=q_off, k_stride=k_stride, k_off=k_off, v_stride=v_stride, v_off=v_off,
    qk_clip=repr(float(qk_clip)), norm_eps=repr(float(norm_eps)), log_alpha=repr(float(log_alpha)),
    log_floor=repr(float(log_floor)), inv_sqrt=repr(inv_sqrt),
    taps_params=taps_params, ktaps_load=ktaps_load, vtaps_load=vtaps_load)
  lib = _compile_cuda(dev, name, src)
  def fxn(*uops:UOp) -> UOp:
    lidx = UOp.special(128, "lidx0")
    gidx0 = UOp.special(H + 2 * H_kv, "gidx0")
    gidx1 = UOp.special(B, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))
  hist_extra = [k_hist, v_hist] if has_hist and k_hist is not None and v_hist is not None else []
  kvsc_idx = 11 + len(extra_taps)
  res = q_out.custom_kernel(cache_kv, k_state, v_state, qi_c, ki_c, vi_c,
                            q_clip_f32, k_conv_w_f32, v_conv_w_f32, pos_buf, *extra_taps, *extra_kvsc, *hist_extra, fxn=fxn)
  kv_out = res[1]
  if kv_fp8: kv_out._kv_scale_after = res[kvsc_idx]
  return res[0], kv_out

_REL_FLASH_SPLIT_SRC_TMPL = """
#include <cuda_fp16.h>
{fp8_header}
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ partial,
    const float* __restrict__ q_in,
    const {kv_ct}* __restrict__ cache_kv,
    const float* __restrict__ rel_in,
    const float* __restrict__ rel_clip_w,
    const float* __restrict__ rel_bias_w,
    const int* __restrict__ pos_buf{kvsc_param}) {{
  constexpr int B_SZ = {B};
  constexpr int KV_B = {kv_b};
  constexpr int T_MAX = {T_max};
  constexpr int H = {H};
  constexpr int H_KV = {H_kv};
  constexpr int GROUP = H / H_KV;
  constexpr int S = {S};
  constexpr int HD = 128;
  constexpr int KV_LEN = {kv_len};
  constexpr int KV_POW2 = ((KV_LEN & (KV_LEN - 1)) == 0) ? 1 : 0;
  constexpr int WINDOW = {window};
  constexpr int EXTENT = {extent};
  constexpr int R_STRIDE = {r_stride};
  constexpr int R_OFF = {r_off};
  constexpr float REL_CLIP = {rel_clip}f;
  constexpr float LOG_ALPHA = {log_alpha}f;
  constexpr float LOG_FLOOR = {log_floor}f;
  constexpr float ATTN_SCALE = 0.08838834764831845f; // 1/sqrt(128)

  int hkv = blockIdx.x;
  int s = blockIdx.y;
  int bt = blockIdx.z;
  int b = bt / T_MAX;
  int t = bt - b * T_MAX;
  int tid = threadIdx.x;
  int lane = tid & 31;
  int warp = tid >> 5;
  int h0 = hkv * GROUP;

  int kv_b = (B_SZ == 1) ? pos_buf[3] : ((pos_buf[3] == 2) ? pos_buf[4 + B_SZ + b] : b);
  int pos0 = (B_SZ > 1 && pos_buf[3] != 0) ? pos_buf[4 + b] : pos_buf[0];
  int n_tok = pos_buf[1];
  if (t >= n_tok) return;
  if (pos0 < 0) {{
    if (tid < GROUP) {{
      unsigned long long pout = (((unsigned long long)bt * H + (h0 + tid)) * S + s) * 130;
      partial[pout + 128] = -1e30f;
      partial[pout + 129] = 0.0f;
    }}
    return;
  }}
  int q_pos = pos0 + t;
  int k_start = (WINDOW > 0 && q_pos >= WINDOW) ? (q_pos - WINDOW + 1) : 0;
  int k_end = q_pos + 1;
  int valid_len = k_end - k_start;

  int chunk = (valid_len + S - 1) / S;
  if (chunk < 16) chunk = 16;
  int ks = k_start + s * chunk;
  int ke = ks + chunk;
  if (ke > k_end) ke = k_end;
  if (ks >= ke) {{
    if (tid < GROUP) {{
      unsigned long long pout = (((unsigned long long)bt * H + (h0 + tid)) * S + s) * 130;
      partial[pout + 128] = -1e30f;
      partial[pout + 129] = 0.0f;
    }}
    return;
  }}

  __shared__ float sh_rq[GROUP][16];
  __shared__ float sh_m[4];
  __shared__ float sh_l[4];
  __shared__ float sh_o[4][128];

  // 1. Compute clipped rel_q for all GROUP query heads sharing hkv
  if (warp == 0) {{
    float ls = (WINDOW > 0) ? 1.0f : (1.0f + LOG_ALPHA * logf(fmaxf(float(q_pos + 1) / LOG_FLOOR, 1.0f)));
    #pragma unroll
    for (int g = 0; g < GROUP; g++) {{
      int h = h0 + g;
      float v = (lane < 16) ? (rel_in[(unsigned long long)bt * R_STRIDE + R_OFF + h * 16 + lane] * rel_clip_w[h * 16 + lane]) : 0.0f;
      float ss = v * v;
      #pragma unroll
      for (int off = 8; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
      if (lane < 16) {{
        float sc = (REL_CLIP / fmaxf(sqrtf(ss), REL_CLIP)) * ls;
        sh_rq[g][lane] = v * sc;
      }}
    }}
  }}
  __syncthreads();

  // 2. Load q[0..GROUP-1] into registers
  float4 qv[GROUP];
  #pragma unroll
  for (int g = 0; g < GROUP; g++) {{
    const float4* q4_ptr = reinterpret_cast<const float4*>(q_in + ((unsigned long long)bt * H + (h0 + g)) * HD);
    float4 q = q4_ptr[lane];
    q.x *= ATTN_SCALE; q.y *= ATTN_SCALE; q.z *= ATTN_SCALE; q.w *= ATTN_SCALE;
    qv[g] = q;
  }}

  {kv_base_decl}

  float m[GROUP], l[GROUP], o0[GROUP], o1[GROUP], o2[GROUP], o3[GROUP];
  #pragma unroll
  for (int g = 0; g < GROUP; g++) {{
    m[g] = -1e30f; l[g] = 0.0f;
    o0[g] = 0.0f; o1[g] = 0.0f; o2[g] = 0.0f; o3[g] = 0.0f;
  }}

  // 3. Stream K & V ONCE per warp across all GROUP query heads
  for (int kp = ks + warp; kp < ke; kp += 4) {{
    int slot = (WINDOW > 0) ? (KV_POW2 ? (kp & (KV_LEN - 1)) : (kp % KV_LEN)) : kp;
    {k_load_stmt}

    float dots[GROUP];
    #pragma unroll
    for (int g = 0; g < GROUP; g++) {{
      float dot = qv[g].x * k0.x + qv[g].y * k0.y + qv[g].z * k1.x + qv[g].w * k1.y;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
      dots[g] = dot;
    }}

    int dist = q_pos - kp;
    if (dist < EXTENT) {{
      float rb = (lane < 16) ? rel_bias_w[dist * 16 + lane] : 0.0f;
      #pragma unroll
      for (int g = 0; g < GROUP; g++) {{
        float bv = (lane < 16) ? (rb * sh_rq[g][lane]) : 0.0f;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) bv += __shfl_xor_sync(0xffffffffu, bv, off);
        dots[g] += __shfl_sync(0xffffffffu, bv, 0);
      }}
    }}

    {v_load_stmt}

    #pragma unroll
    for (int g = 0; g < GROUP; g++) {{
      float dot = dots[g];
      float m_new = (l[g] > 0.0f) ? fmaxf(m[g], dot) : dot;
      float alpha = (l[g] > 0.0f) ? expf(m[g] - m_new) : 0.0f;
      float p_val = expf(dot - m_new);
      l[g] = l[g] * alpha + p_val;
      m[g] = m_new;
      o0[g] = o0[g] * alpha + p_val * v0.x;
      o1[g] = o1[g] * alpha + p_val * v0.y;
      o2[g] = o2[g] * alpha + p_val * v1.x;
      o3[g] = o3[g] * alpha + p_val * v1.y;
    }}
  }}

  // 4. Merge 4 warps per head g into unnormalized (o[128], m, l)
  #pragma unroll
  for (int g = 0; g < GROUP; g++) {{
    if (lane == 0) {{ sh_m[warp] = m[g]; sh_l[warp] = l[g]; }}
    sh_o[warp][lane * 4 + 0] = o0[g];
    sh_o[warp][lane * 4 + 1] = o1[g];
    sh_o[warp][lane * 4 + 2] = o2[g];
    sh_o[warp][lane * 4 + 3] = o3[g];
    __syncthreads();

    float m_all = -1e30f;
    for (int w = 0; w < 4; w++) if (sh_l[w] > 0.0f) m_all = (m_all == -1e30f) ? sh_m[w] : fmaxf(m_all, sh_m[w]);
    float l_all = 0.0f, o_val = 0.0f;
    for (int w = 0; w < 4; w++) {{
      if (sh_l[w] > 0.0f) {{
        float sc = expf(sh_m[w] - m_all);
        l_all += sh_l[w] * sc;
        o_val = fmaf(sh_o[w][tid], sc, o_val);
      }}
    }}
    unsigned long long pout = (((unsigned long long)bt * H + (h0 + g)) * S + s) * 130;
    partial[pout + tid] = o_val;
    if (tid == 0) {{ partial[pout + 128] = m_all; partial[pout + 129] = l_all; }}
    __syncthreads();
  }}
}}
"""

_REL_FLASH_MERGE_SRC_TMPL = """
{sink_header}
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out,
    const float* __restrict__ partial,
    {sink_params}
    const float* __restrict__ gate_in,
    const int* __restrict__ pos_buf) {{
  constexpr int T_MAX = {T_max};
  constexpr int H = {H};
  constexpr int S = {S};
  constexpr int S_STRIDE = {s_stride};
  constexpr int S_OFF = {s_off};
  constexpr int G_STRIDE = {g_stride};
  constexpr int G_OFF = {g_off};
  constexpr int SINK_I = {sink_i};
  constexpr int SINK_X_STRIDE = {sink_x_stride};

  int h = blockIdx.x;
  int bt = blockIdx.y;
  int t = bt % T_MAX;
  int tid = threadIdx.x;
  if (t >= pos_buf[1]) return;

  __shared__ float sh_ms[S];
  __shared__ float sh_ls[S];
  unsigned long long base = ((unsigned long long)bt * H + h) * S * 130;
  if (tid < S) {{
    sh_ms[tid] = partial[base + (unsigned long long)tid * 130 + 128];
    sh_ls[tid] = partial[base + (unsigned long long)tid * 130 + 129];
  }}
  {sink_compute}
  __syncthreads();

  float sink_val = {sink_expr};
  float m_all = sink_val;
  #pragma unroll
  for (int s = 0; s < S; s++) {{
    if (sh_ls[s] > 0.0f) m_all = fmaxf(m_all, sh_ms[s]);
  }}
  float l_all = expf(sink_val - m_all);
  float acc = 0.0f;
  #pragma unroll
  for (int s = 0; s < S; s++) {{
    if (sh_ls[s] > 0.0f) {{
      float w = expf(sh_ms[s] - m_all);
      l_all += sh_ls[s] * w;
      acc = fmaf(partial[base + (unsigned long long)s * 130 + tid], w, acc);
    }}
  }}
  float val = acc / l_all;
  float g = gate_in[(unsigned long long)bt * G_STRIDE + G_OFF + h * 128 + tid];
  out[(unsigned long long)bt * (H * 128) + h * 128 + tid] = val / (1.0f + expf(-g));
}}
"""

_REL_FLASH_PREFILL_TC_BODY = """
{fp8_header}
extern "C" __global__ void __launch_bounds__(128) {name}(
    {out_ct}* __restrict__ out,
    const float* __restrict__ q_in,
    const {kv_vec_ct}* __restrict__ cache_kv_v,
    const float* __restrict__ rel_in,
    const float* __restrict__ rel_clip_w,
    const float* __restrict__ rel_bias_w,
    const float* __restrict__ sink_in,
    const float* __restrict__ gate_in,
    const int* __restrict__ pos_buf{kvsc_param}) {{
  constexpr int B_SZ = {B};
  constexpr int KV_B = {kv_b};
  constexpr int T_MAX = {T_max};
  constexpr int H = {H};
  constexpr int H_KV = {H_kv};
  constexpr int GROUP = H / H_KV;
  constexpr int HD = 128;
  constexpr int KV_LEN = {kv_len};
  constexpr int KV_POW2 = ((KV_LEN & (KV_LEN - 1)) == 0) ? 1 : 0;
  constexpr int WINDOW = {window};
  constexpr int EXTENT = {extent};
  constexpr int R_STRIDE = {r_stride};
  constexpr int R_OFF = {r_off};
  constexpr int S_STRIDE = {s_stride};
  constexpr int S_OFF = {s_off};
  constexpr int G_STRIDE = {g_stride};
  constexpr int G_OFF = {g_off};
  constexpr int OUT_F16 = {out_f16};
  constexpr float REL_CLIP = {rel_clip}f;
  constexpr float LOG_ALPHA = {log_alpha}f;
  constexpr float LOG_FLOOR = {log_floor}f;
  constexpr float ATTN_SCALE = 0.08838834764831845f;

  int hkv = blockIdx.y;
  int qt_rev = blockIdx.x / GROUP;
  int g = blockIdx.x % GROUP;
  int h = hkv * GROUP + g;
  // Reverse causal launch order within each KV head so all Q-heads & Q-tiles for the same KV head stream through K/V in lockstep (L2 hit!)
  int qt0 = (gridDim.x / GROUP - 1 - qt_rev) * 64;
  int b = blockIdx.z;

  int pos0 = pos_buf[0];
  int n_tok = pos_buf[1];
  if (n_tok > T_MAX) n_tok = T_MAX;
  if (qt0 >= n_tok) return;
  int q_cnt = n_tok - qt0;
  if (q_cnt > 64) q_cnt = 64;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int gq = lane >> 2;
  int lt = lane & 3;

  __shared__ __align__(16) __half sh_q[64][136];
  __shared__ __align__(16) __half sh_k[32][136];
  __shared__ __align__(16) __half sh_v[32][136];
  __shared__ __align__(16) float sh_rq[64][16];
  __shared__ __align__(16) float sh_rb[96][16];

  // 1. Stage Q[qt0 .. qt0+63] scaled by 1/sqrt(128) into sh_q (__half)
  for (int idx = tid; idx < 2048; idx += 128) {{
    int qr = idx >> 5;
    int dc = (idx & 31) * 4;
    __half2* dst = reinterpret_cast<__half2*>(&sh_q[qr][dc]);
    if (qr < q_cnt) {{
      unsigned long long qoff = (((unsigned long long)b * T_MAX + (qt0 + qr)) * H + h) * HD + dc;
      float4 qv = *reinterpret_cast<const float4*>(q_in + qoff);
      dst[0] = __floats2half2_rn(clamp_f16(qv.x * ATTN_SCALE), clamp_f16(qv.y * ATTN_SCALE));
      dst[1] = __floats2half2_rn(clamp_f16(qv.z * ATTN_SCALE), clamp_f16(qv.w * ATTN_SCALE));
    }} else {{
      __half2 z = __floats2half2_rn(0.0f, 0.0f);
      dst[0] = z; dst[1] = z;
    }}
  }}

  // 2. Precompute clipped rel_q[qt0 .. qt0+63] in FP32
  float rc_lane = (lane < 16) ? rel_clip_w[h * 16 + lane] : 0.0f;
  for (int i = 0; i < 16; i++) {{
    int qr = warp * 16 + i;
    if (qr < q_cnt) {{
      int q_pos = pos0 + qt0 + qr;
      float ls = (WINDOW > 0) ? 1.0f : (1.0f + LOG_ALPHA * logf(fmaxf(float(q_pos + 1) / LOG_FLOOR, 1.0f)));
      unsigned long long bt = (unsigned long long)b * T_MAX + (qt0 + qr);
      float v = (lane < 16) ? (rel_in[bt * R_STRIDE + R_OFF + h * 16 + lane] * rc_lane) : 0.0f;
      float ss = v * v;
      #pragma unroll
      for (int off = 8; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
      if (lane < 16) {{
        float sc = (REL_CLIP / fmaxf(sqrtf(ss), REL_CLIP)) * ls;
        sh_rq[qr][lane] = v * sc;
      }}
    }} else if (lane < 16) {{
      sh_rq[qr][lane] = 0.0f;
    }}
  }}
  __syncthreads();

  int kv_b = (B_SZ == 1) ? pos_buf[3] : ((pos_buf[3] == 2) ? pos_buf[4 + B_SZ + b] : b);
  {pf_kv_base_decl}

  int r0 = warp * 16 + gq;
  int r1 = r0 + 8;
  int qp0 = pos0 + qt0 + r0;
  int qp1 = pos0 + qt0 + r1;

  float m0 = -1e30f, l0 = 0.0f;
  float m1 = -1e30f, l1 = 0.0f;
  float o[16][4];
  #pragma unroll
  for (int di = 0; di < 16; di++) o[di][0] = o[di][1] = o[di][2] = o[di][3] = 0.0f;

  int q_pos_min = pos0 + qt0;
  int q_pos_max = pos0 + qt0 + q_cnt - 1;
  int k_min = (WINDOW > 0 && q_pos_min >= WINDOW) ? (q_pos_min - WINDOW + 1) : 0;
  int k_max = q_pos_max + 1;

  for (int kb = k_min; kb < k_max; kb += 32) {{
    int k_cnt = k_max - kb;
    if (k_cnt > 32) k_cnt = 32;

    // 3a. Direct coalesced copy of K and V tiles into sh_k[32][128] & sh_v[32][128]
    #pragma unroll
    for (int it = 0; it < 4; it++) {{
      int idx = it * 128 + tid;
      int kr = idx >> 4;
      int c8 = idx & 15;
      uint4 kv4 = make_uint4(0u, 0u, 0u, 0u);
      uint4 vv4 = make_uint4(0u, 0u, 0u, 0u);
      if (kr < k_cnt) {{
        int kp = kb + kr;
        int slot = (WINDOW > 0) ? (KV_POW2 ? (kp & (KV_LEN - 1)) : (kp % KV_LEN)) : kp;
        {{ {pf_k_load} }}
        {{ {pf_v_load} }}
      }}
      *reinterpret_cast<uint4*>(&sh_k[kr][c8 * 8]) = kv4;
      *reinterpret_cast<uint4*>(&sh_v[kr][c8 * 8]) = vv4;
    }}

    // 3b. Stage needed slice of rel_bias_w into sh_rb[96][16] via float4 (skip on interior far tiles)
    bool is_interior = (kb + 31 < q_pos_min) && (WINDOW == 0 || (q_pos_max - kb) < WINDOW) && (q_pos_min - (kb + 31) >= EXTENT);
    int d_base = q_pos_min - (kb + k_cnt - 1);
    if (d_base < 0) d_base = 0;
    int d_top = q_pos_max - kb;
    if (!is_interior && d_top >= 0 && d_base < EXTENT) {{
      int d_hi = (d_top < EXTENT) ? d_top : (EXTENT - 1);
      int n_rb = d_hi - d_base + 1;
      for (int idx = tid; idx < n_rb * 4; idx += 128) {{
        int dr = idx >> 2;
        int c4 = idx & 3;
        *reinterpret_cast<float4*>(&sh_rb[dr][c4 * 4]) = *reinterpret_cast<const float4*>(rel_bias_w + (d_base + dr) * 16 + c4 * 4);
      }}
    }}
    __syncthreads();

    // 3c. S = Q @ K^T via ldmatrix_x4 + ldmatrix_x2 + FP16-TC
    float s[4][4];
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) s[ni][0] = s[ni][1] = s[ni][2] = s[ni][3] = 0.0f;

    #pragma unroll
    for (int ks = 0; ks < 8; ks++) {{
      unsigned int a0, a1, a2, a3;
      ldmatrix_x4(a0, a1, a2, a3, &sh_q[warp * 16 + (lane & 15)][ks * 16 + ((lane >> 4) * 8)]);
      #pragma unroll
      for (int ni = 0; ni < 4; ni++) {{
        unsigned int b0, b1;
        ldmatrix_x2(b0, b1, &sh_k[ni * 8 + (lane & 7)][ks * 16 + (((lane >> 3) & 1) * 8)]);
        tc_mma_m16n8k16_f16(s[ni], a0, a1, a2, a3, b0, b1);
      }}
    }}

    // 3d. Add inline FP32 float4 rel_bias + causal/window mask (skipped on interior far tiles)
    if (is_interior) {{
      if (r0 >= q_cnt) {{
        #pragma unroll
        for (int ni = 0; ni < 4; ni++) {{ s[ni][0] = -1e30f; s[ni][1] = -1e30f; }}
      }}
      if (r1 >= q_cnt) {{
        #pragma unroll
        for (int ni = 0; ni < 4; ni++) {{ s[ni][2] = -1e30f; s[ni][3] = -1e30f; }}
      }}
    }} else {{
      auto apply_bias_mask = [&](float val, int r, int qp, int kc) -> float {{
        int kp = kb + kc;
        int dist = qp - kp;
        if (r >= q_cnt || kc >= k_cnt || dist < 0 || (WINDOW > 0 && dist >= WINDOW)) return -1e30f;
        if (dist < EXTENT) {{
          const float4* rq = reinterpret_cast<const float4*>(sh_rq[r]);
          const float4* rb = reinterpret_cast<const float4*>(sh_rb[dist - d_base]);
          float4 q0 = rq[0], b0 = rb[0];
          float4 q1 = rq[1], b1 = rb[1];
          float4 q2 = rq[2], b2 = rb[2];
          float4 q3 = rq[3], b3 = rb[3];
          float bsum = fmaf(q0.x, b0.x, fmaf(q0.y, b0.y, fmaf(q0.z, b0.z, q0.w * b0.w)));
          bsum = fmaf(q1.x, b1.x, fmaf(q1.y, b1.y, fmaf(q1.z, b1.z, fmaf(q1.w, b1.w, bsum))));
          bsum = fmaf(q2.x, b2.x, fmaf(q2.y, b2.y, fmaf(q2.z, b2.z, fmaf(q2.w, b2.w, bsum))));
          bsum = fmaf(q3.x, b3.x, fmaf(q3.y, b3.y, fmaf(q3.z, b3.z, fmaf(q3.w, b3.w, bsum))));
          val += bsum;
        }}
        return val;
      }};
      #pragma unroll
      for (int ni = 0; ni < 4; ni++) {{
        int kc0 = ni * 8 + 2 * lt;
        s[ni][0] = apply_bias_mask(s[ni][0], r0, qp0, kc0);
        s[ni][1] = apply_bias_mask(s[ni][1], r0, qp0, kc0 + 1);
        s[ni][2] = apply_bias_mask(s[ni][2], r1, qp1, kc0);
        s[ni][3] = apply_bias_mask(s[ni][3], r1, qp1, kc0 + 1);
      }}
    }}

    // 3e. Online softmax in registers (4-lane xor reduction + fast hardware __expf)
    float rm0 = fmaxf(fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1])),
                      fmaxf(fmaxf(s[2][0], s[2][1]), fmaxf(s[3][0], s[3][1])));
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
    float rm1 = fmaxf(fmaxf(fmaxf(s[0][2], s[0][3]), fmaxf(s[1][2], s[1][3])),
                      fmaxf(fmaxf(s[2][2], s[2][3]), fmaxf(s[3][2], s[3][3])));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

    bool hk0 = (rm0 > -1e29f);
    bool hk1 = (rm1 > -1e29f);
    float m0_new = hk0 ? ((l0 > 0.0f) ? fmaxf(m0, rm0) : rm0) : m0;
    float m1_new = hk1 ? ((l1 > 0.0f) ? fmaxf(m1, rm1) : rm1) : m1;
    float alpha0 = (hk0 && l0 > 0.0f) ? __expf(m0 - m0_new) : 1.0f;
    float alpha1 = (hk1 && l1 > 0.0f) ? __expf(m1 - m1_new) : 1.0f;

    float p[4][4];
    float rl0 = 0.0f, rl1 = 0.0f;
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) {{
      p[ni][0] = (hk0 && s[ni][0] > -1e29f) ? __expf(s[ni][0] - m0_new) : 0.0f;
      p[ni][1] = (hk0 && s[ni][1] > -1e29f) ? __expf(s[ni][1] - m0_new) : 0.0f;
      p[ni][2] = (hk1 && s[ni][2] > -1e29f) ? __expf(s[ni][2] - m1_new) : 0.0f;
      p[ni][3] = (hk1 && s[ni][3] > -1e29f) ? __expf(s[ni][3] - m1_new) : 0.0f;
      rl0 += p[ni][0] + p[ni][1];
      rl1 += p[ni][2] + p[ni][3];
    }}
    rl0 += __shfl_xor_sync(0xffffffffu, rl0, 1);
    rl0 += __shfl_xor_sync(0xffffffffu, rl0, 2);
    rl1 += __shfl_xor_sync(0xffffffffu, rl1, 1);
    rl1 += __shfl_xor_sync(0xffffffffu, rl1, 2);
    l0 = l0 * alpha0 + rl0;
    l1 = l1 * alpha1 + rl1;
    m0 = m0_new;
    m1 = m1_new;

    #pragma unroll
    for (int di = 0; di < 16; di++) {{
      o[di][0] *= alpha0; o[di][1] *= alpha0;
      o[di][2] *= alpha1; o[di][3] *= alpha1;
    }}

    // 3g. O += P @ V via ldmatrix_x2_trans + FP16-TC (sh_v already staged in 3a)
    #pragma unroll
    for (int ks = 0; ks < 2; ks++) {{
      __half2 h0 = __floats2half2_rn(p[ks * 2][0], p[ks * 2][1]);
      __half2 h1 = __floats2half2_rn(p[ks * 2][2], p[ks * 2][3]);
      __half2 h2 = __floats2half2_rn(p[ks * 2 + 1][0], p[ks * 2 + 1][1]);
      __half2 h3 = __floats2half2_rn(p[ks * 2 + 1][2], p[ks * 2 + 1][3]);
      unsigned int a0 = *reinterpret_cast<const unsigned int*>(&h0);
      unsigned int a1 = *reinterpret_cast<const unsigned int*>(&h1);
      unsigned int a2 = *reinterpret_cast<const unsigned int*>(&h2);
      unsigned int a3 = *reinterpret_cast<const unsigned int*>(&h3);
      #pragma unroll
      for (int di = 0; di < 16; di++) {{
        unsigned int b0, b1;
        ldmatrix_x2_trans(b0, b1, &sh_v[ks * 16 + (lane & 15)][di * 8]);
        tc_mma_m16n8k16_f16(o[di], a0, a1, a2, a3, b0, b1);
      }}
    }}
    if (kb + 32 < k_max) __syncthreads();
  }}

  // 4. Sink + Gate epilogue
  if (r0 < q_cnt) {{
    unsigned long long bt0 = (unsigned long long)b * T_MAX + (qt0 + r0);
    float sv0 = sink_in[bt0 * S_STRIDE + S_OFF + h];
    float mf0 = (l0 > 0.0f) ? fmaxf(m0, sv0) : sv0;
    float sc0 = (l0 > 0.0f) ? expf(m0 - mf0) : 0.0f;
    float inv_l0 = sc0 / (l0 * sc0 + expf(sv0 - mf0));
    #pragma unroll
    for (int di = 0; di < 16; di++) {{
      int d0 = di * 8 + 2 * lt;
      float g0 = gate_in[bt0 * G_STRIDE + G_OFF + h * 128 + d0];
      float g1 = gate_in[bt0 * G_STRIDE + G_OFF + h * 128 + d0 + 1];
      float v0 = (o[di][0] * inv_l0) / (1.0f + expf(-g0));
      float v1 = (o[di][1] * inv_l0) / (1.0f + expf(-g1));
      if constexpr (OUT_F16 == 1) {{
        *reinterpret_cast<__half2*>(&out[bt0 * (H * 128) + h * 128 + d0]) = __floats2half2_rn(clamp_f16(v0), clamp_f16(v1));
      }} else {{
        out[bt0 * (H * 128) + h * 128 + d0]     = v0;
        out[bt0 * (H * 128) + h * 128 + d0 + 1] = v1;
      }}
    }}
  }}
  if (r1 < q_cnt) {{
    unsigned long long bt1 = (unsigned long long)b * T_MAX + (qt0 + r1);
    float sv1 = sink_in[bt1 * S_STRIDE + S_OFF + h];
    float mf1 = (l1 > 0.0f) ? fmaxf(m1, sv1) : sv1;
    float sc1 = (l1 > 0.0f) ? expf(m1 - mf1) : 0.0f;
    float inv_l1 = sc1 / (l1 * sc1 + expf(sv1 - mf1));
    #pragma unroll
    for (int di = 0; di < 16; di++) {{
      int d0 = di * 8 + 2 * lt;
      float g0 = gate_in[bt1 * G_STRIDE + G_OFF + h * 128 + d0];
      float g1 = gate_in[bt1 * G_STRIDE + G_OFF + h * 128 + d0 + 1];
      float v0 = (o[di][2] * inv_l1) / (1.0f + expf(-g0));
      float v1 = (o[di][3] * inv_l1) / (1.0f + expf(-g1));
      if constexpr (OUT_F16 == 1) {{
        *reinterpret_cast<__half2*>(&out[bt1 * (H * 128) + h * 128 + d0]) = __floats2half2_rn(clamp_f16(v0), clamp_f16(v1));
      }} else {{
        out[bt1 * (H * 128) + h * 128 + d0]     = v0;
        out[bt1 * (H * 128) + h * 128 + d0 + 1] = v1;
      }}
    }}
  }}
}}
"""

_REL_FLASH_VERIFY_TC_SPLIT_BODY = """
{fp8_header}
extern "C" __global__ void __launch_bounds__({threads}) {name}(
    float* __restrict__ partial,
    const float* __restrict__ q_in,
    const uint4* __restrict__ cache_kv_v,
    const float* __restrict__ rel_in,
    const float* __restrict__ rel_clip_w,
    const float* __restrict__ rel_bias_w,
    const int* __restrict__ pos_buf{kvsc_param}) {{
  constexpr int B_SZ = {B};
  constexpr int KV_B = {kv_b};
  constexpr int T_MAX = {T_max};
  constexpr int H = {H};
  constexpr int H_KV = {H_kv};
  constexpr int GROUP = H / H_KV;
  constexpr int S = {S};
  constexpr int HD = 128;
  constexpr int M_Q = T_MAX * GROUP;
  constexpr int M_WARPS = {m_warps};
  constexpr int M_PAD = M_WARPS * 16;
  constexpr int THREADS = {threads};
  constexpr int RB_MAX = T_MAX + 32;
  constexpr int KV_LEN = {kv_len};
  constexpr int KV_POW2 = ((KV_LEN & (KV_LEN - 1)) == 0) ? 1 : 0;
  constexpr int WINDOW = {window};
  constexpr int EXTENT = {extent};
  constexpr int R_STRIDE = {r_stride};
  constexpr int R_OFF = {r_off};
  constexpr int KV_FP8 = {kv_fp8};
  constexpr int ROW_U4 = KV_FP8 ? 8 : 16;
  constexpr int N_U4 = 32 * ROW_U4;
  constexpr int L_ITERS = (N_U4 + THREADS - 1) / THREADS;
  constexpr float REL_CLIP = {rel_clip}f;
  constexpr float LOG_ALPHA = {log_alpha}f;
  constexpr float LOG_FLOOR = {log_floor}f;
  constexpr float ATTN_SCALE = 0.08838834764831845f;

  int hkv = blockIdx.x;
  int s = blockIdx.y;
  int b = blockIdx.z;
  int h0 = hkv * GROUP;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int gq = lane >> 2;
  int lt = lane & 3;

  int kv_b = (B_SZ == 1) ? pos_buf[3] : ((pos_buf[3] == 2) ? pos_buf[4 + B_SZ + b] : b);
  int pos0 = (B_SZ > 1 && pos_buf[3] != 0) ? pos_buf[4 + b] : pos_buf[0];
  int n_tok = pos_buf[1];
  if (n_tok > T_MAX) n_tok = T_MAX;
  if (pos0 < 0 || n_tok <= 0) {{
    for (int qr = tid; qr < M_Q; qr += THREADS) {{
      int t = qr / GROUP;
      int g = qr % GROUP;
      unsigned long long pout = ((((unsigned long long)b * T_MAX + t) * H + (h0 + g)) * S + s) * 130;
      partial[pout + 128] = -1e30f;
      partial[pout + 129] = 0.0f;
    }}
    return;
  }}

  int q_pos_min = pos0;
  int q_pos_max = pos0 + n_tok - 1;
  int k_start = (WINDOW > 0 && q_pos_min >= WINDOW) ? (q_pos_min - WINDOW + 1) : 0;
  int k_end = q_pos_max + 1;
  int valid_len = k_end - k_start;

  int chunk = (((valid_len + S - 1) / S) + 31) & ~31;
  if (chunk < 32) chunk = 32;
  int ks = k_start + s * chunk;
  int ke = ks + chunk;
  if (ke > k_end) ke = k_end;
  if (ks >= ke) {{
    for (int qr = tid; qr < M_Q; qr += THREADS) {{
      int t = qr / GROUP;
      int g = qr % GROUP;
      unsigned long long pout = ((((unsigned long long)b * T_MAX + t) * H + (h0 + g)) * S + s) * 130;
      partial[pout + 128] = -1e30f;
      partial[pout + 129] = 0.0f;
    }}
    return;
  }}

  __shared__ __align__(16) __half sh_q[M_PAD][136];
  __shared__ __align__(16) __half sh_k[32][136];
  __shared__ __align__(16) __half sh_v[32][136];
  __shared__ __align__(16) float sh_rq[M_Q][16];
  __shared__ __align__(16) float sh_rb[RB_MAX][16];

  // 1. Stage Q[0..M_Q-1] scaled by 1/sqrt(128) into sh_q (__half)
  for (int idx = tid; idx < M_PAD * 32; idx += THREADS) {{
    int qr = idx >> 5;
    int dc = (idx & 31) * 4;
    __half2* dst = reinterpret_cast<__half2*>(&sh_q[qr][dc]);
    int t = qr / GROUP;
    int g = qr % GROUP;
    if (qr < M_Q && t < n_tok) {{
      int h = h0 + g;
      unsigned long long qoff = (((unsigned long long)b * T_MAX + t) * H + h) * HD + dc;
      float4 qv = *reinterpret_cast<const float4*>(q_in + qoff);
      dst[0] = __floats2half2_rn(clamp_f16(qv.x * ATTN_SCALE), clamp_f16(qv.y * ATTN_SCALE));
      dst[1] = __floats2half2_rn(clamp_f16(qv.z * ATTN_SCALE), clamp_f16(qv.w * ATTN_SCALE));
    }} else {{
      __half2 z = __floats2half2_rn(0.0f, 0.0f);
      dst[0] = z; dst[1] = z;
    }}
  }}

  // 2. Precompute clipped rel_q[0..M_Q-1] in FP32
  for (int qr = warp; qr < M_Q; qr += M_WARPS) {{
    int t = qr / GROUP;
    int g = qr % GROUP;
    int h = h0 + g;
    if (t < n_tok) {{
      int q_pos = pos0 + t;
      float ls = (WINDOW > 0) ? 1.0f : (1.0f + LOG_ALPHA * logf(fmaxf(float(q_pos + 1) / LOG_FLOOR, 1.0f)));
      unsigned long long bt = (unsigned long long)b * T_MAX + t;
      float v = (lane < 16) ? (rel_in[bt * R_STRIDE + R_OFF + h * 16 + lane] * rel_clip_w[h * 16 + lane]) : 0.0f;
      float ss = v * v;
      #pragma unroll
      for (int off = 8; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
      if (lane < 16) {{
        float sc = (REL_CLIP / fmaxf(sqrtf(ss), REL_CLIP)) * ls;
        sh_rq[qr][lane] = v * sc;
      }}
    }} else if (lane < 16) {{
      sh_rq[qr][lane] = 0.0f;
    }}
  }}

  const uint4* k_base = cache_kv_v + ((((unsigned long long)0 * KV_B + kv_b) * H_KV + hkv) * KV_LEN) * ROW_U4;
  const uint4* v_base = cache_kv_v + ((((unsigned long long)1 * KV_B + kv_b) * H_KV + hkv) * KV_LEN) * ROW_U4;
  {ver_sc_base_decl}

  auto prefetch_tile = [&](uint4* pref, const uint4* base, int tile_kb, int tile_cnt) {{
    #pragma unroll
    for (int li = 0; li < L_ITERS; li++) {{
      int idx = tid + li * THREADS;
      uint4 raw = make_uint4(0u, 0u, 0u, 0u);
      if (idx < N_U4) {{
        int kr = KV_FP8 ? (idx >> 3) : (idx >> 4);
        int col = KV_FP8 ? (idx & 7) : (idx & 15);
        if (kr < tile_cnt) {{
          int kp = tile_kb + kr;
          int slot = (WINDOW > 0) ? (KV_POW2 ? (kp & (KV_LEN - 1)) : (kp % KV_LEN)) : kp;
          raw = base[(unsigned long long)slot * ROW_U4 + col];
        }}
      }}
      pref[li] = raw;
    }}
  }};

  auto commit_tile = [&](__half sh[32][136], const uint4* pref, const float* sc_base, int tile_kb, int tile_cnt) {{
    #pragma unroll
    for (int li = 0; li < L_ITERS; li++) {{
      int idx = tid + li * THREADS;
      if (idx < N_U4) {{
        if constexpr (KV_FP8 == 1) {{
          int kr = idx >> 3;
          int c16 = idx & 7;
          uint4 raw = pref[li];
          uint4 lo4 = make_uint4(0u, 0u, 0u, 0u);
          uint4 hi4 = make_uint4(0u, 0u, 0u, 0u);
          if (kr < tile_cnt) {{
            int kp = tile_kb + kr;
            int slot = (WINDOW > 0) ? (KV_POW2 ? (kp & (KV_LEN - 1)) : (kp % KV_LEN)) : kp;
            {ver_fp8_dequant}
          }}
          *reinterpret_cast<uint4*>(&sh[kr][c16 * 16]) = lo4;
          *reinterpret_cast<uint4*>(&sh[kr][c16 * 16 + 8]) = hi4;
        }} else {{
          int kr = idx >> 4;
          int c8 = idx & 15;
          *reinterpret_cast<uint4*>(&sh[kr][c8 * 8]) = pref[li];
        }}
      }}
    }}
  }};

  auto stage_rb = [&](int tile_kb, int tile_cnt, bool& is_int, int& db) {{
    is_int = (tile_cnt == 32) && (tile_kb + 31 < q_pos_min) && (WINDOW == 0 || (q_pos_max - tile_kb) < WINDOW) && (q_pos_min - (tile_kb + 31) >= EXTENT);
    db = q_pos_min - (tile_kb + tile_cnt - 1);
    if (db < 0) db = 0;
    int d_top = q_pos_max - tile_kb;
    if (!is_int && d_top >= 0 && db < EXTENT) {{
      int d_hi = (d_top < EXTENT) ? d_top : (EXTENT - 1);
      int n_rb = d_hi - db + 1;
      for (int idx = tid; idx < n_rb * 4; idx += THREADS) {{
        int dr = idx >> 2;
        int c4 = idx & 3;
        *reinterpret_cast<float4*>(&sh_rb[dr][c4 * 4]) = *reinterpret_cast<const float4*>(rel_bias_w + (db + dr) * 16 + c4 * 4);
      }}
    }}
  }};

  int r0 = warp * 16 + gq;
  int r1 = r0 + 8;
  bool valid_r0 = (r0 < M_Q && (r0 / GROUP) < n_tok);
  int qp0 = pos0 + (valid_r0 ? (r0 / GROUP) : 0);
  bool valid_r1 = (r1 < M_Q && (r1 / GROUP) < n_tok);
  int qp1 = pos0 + (valid_r1 ? (r1 / GROUP) : 0);

  float m0 = -1e30f, l0 = 0.0f;
  float m1 = -1e30f, l1 = 0.0f;
  float o[16][4];
  #pragma unroll
  for (int di = 0; di < 16; di++) o[di][0] = o[di][1] = o[di][2] = o[di][3] = 0.0f;

  // Prologue: load K(ks) into sh_k, stage rel_bias(ks), and start prefetching V(ks)
  uint4 pref[L_ITERS];
  int cnt0 = ke - ks;
  if (cnt0 > 32) cnt0 = 32;
  prefetch_tile(pref, k_base, ks, cnt0);
  commit_tile(sh_k, pref, k_sc_base, ks, cnt0);
  bool is_interior = false;
  int d_base = 0;
  stage_rb(ks, cnt0, is_interior, d_base);
  prefetch_tile(pref, v_base, ks, cnt0);
  __syncthreads();

  for (int kb = ks; kb < ke; kb += 32) {{
    int k_cnt = ke - kb;
    if (k_cnt > 32) k_cnt = 32;
    int next_kb = kb + 32;
    int next_cnt = (next_kb < ke) ? ((ke - next_kb > 32) ? 32 : (ke - next_kb)) : 0;

    // 3c. S = Q @ K^T via ldmatrix_x4 + ldmatrix_x2 + FP16-TC (overlapped with V(kb) prefetch)
    float s_acc[4][4];
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) s_acc[ni][0] = s_acc[ni][1] = s_acc[ni][2] = s_acc[ni][3] = 0.0f;

    #pragma unroll
    for (int kstep = 0; kstep < 8; kstep++) {{
      unsigned int a0, a1, a2, a3;
      ldmatrix_x4(a0, a1, a2, a3, &sh_q[warp * 16 + (lane & 15)][kstep * 16 + ((lane >> 4) * 8)]);
      #pragma unroll
      for (int ni = 0; ni < 4; ni++) {{
        unsigned int b0, b1;
        ldmatrix_x2(b0, b1, &sh_k[ni * 8 + (lane & 7)][kstep * 16 + (((lane >> 3) & 1) * 8)]);
        tc_mma_m16n8k16_f16(s_acc[ni], a0, a1, a2, a3, b0, b1);
      }}
    }}

    // 3d. Apply inline FP32 rel_bias + causal/window mask (skipped on interior far tiles)
    if (is_interior) {{
      if (!valid_r0) {{
        #pragma unroll
        for (int ni = 0; ni < 4; ni++) {{ s_acc[ni][0] = -1e30f; s_acc[ni][1] = -1e30f; }}
      }}
      if (!valid_r1) {{
        #pragma unroll
        for (int ni = 0; ni < 4; ni++) {{ s_acc[ni][2] = -1e30f; s_acc[ni][3] = -1e30f; }}
      }}
    }} else {{
      auto apply_bias_mask = [&](float val, int r, bool valid_r, int qp, int kc) -> float {{
        int kp = kb + kc;
        int dist = qp - kp;
        if (!valid_r || kc >= k_cnt || dist < 0 || (WINDOW > 0 && dist >= WINDOW)) return -1e30f;
        if (dist < EXTENT) {{
          const float4* rq = reinterpret_cast<const float4*>(sh_rq[r]);
          const float4* rb = reinterpret_cast<const float4*>(sh_rb[dist - d_base]);
          float4 q0 = rq[0], b0 = rb[0];
          float4 q1 = rq[1], b1 = rb[1];
          float4 q2 = rq[2], b2 = rb[2];
          float4 q3 = rq[3], b3 = rb[3];
          float bsum = fmaf(q0.x, b0.x, fmaf(q0.y, b0.y, fmaf(q0.z, b0.z, q0.w * b0.w)));
          bsum = fmaf(q1.x, b1.x, fmaf(q1.y, b1.y, fmaf(q1.z, b1.z, fmaf(q1.w, b1.w, bsum))));
          bsum = fmaf(q2.x, b2.x, fmaf(q2.y, b2.y, fmaf(q2.z, b2.z, fmaf(q2.w, b2.w, bsum))));
          bsum = fmaf(q3.x, b3.x, fmaf(q3.y, b3.y, fmaf(q3.z, b3.z, fmaf(q3.w, b3.w, bsum))));
          val += bsum;
        }}
        return val;
      }};
      #pragma unroll
      for (int ni = 0; ni < 4; ni++) {{
        int kc0 = ni * 8 + 2 * lt;
        s_acc[ni][0] = apply_bias_mask(s_acc[ni][0], r0, valid_r0, qp0, kc0);
        s_acc[ni][1] = apply_bias_mask(s_acc[ni][1], r0, valid_r0, qp0, kc0 + 1);
        s_acc[ni][2] = apply_bias_mask(s_acc[ni][2], r1, valid_r1, qp1, kc0);
        s_acc[ni][3] = apply_bias_mask(s_acc[ni][3], r1, valid_r1, qp1, kc0 + 1);
      }}
    }}

    // 3e. Online softmax in registers (4-lane xor reduction + fast hardware __expf)
    float rm0 = fmaxf(fmaxf(fmaxf(s_acc[0][0], s_acc[0][1]), fmaxf(s_acc[1][0], s_acc[1][1])),
                      fmaxf(fmaxf(s_acc[2][0], s_acc[2][1]), fmaxf(s_acc[3][0], s_acc[3][1])));
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
    float rm1 = fmaxf(fmaxf(fmaxf(s_acc[0][2], s_acc[0][3]), fmaxf(s_acc[1][2], s_acc[1][3])),
                      fmaxf(fmaxf(s_acc[2][2], s_acc[2][3]), fmaxf(s_acc[3][2], s_acc[3][3])));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

    bool hk0 = (rm0 > -1e29f);
    bool hk1 = (rm1 > -1e29f);
    float m0_new = hk0 ? ((l0 > 0.0f) ? fmaxf(m0, rm0) : rm0) : m0;
    float m1_new = hk1 ? ((l1 > 0.0f) ? fmaxf(m1, rm1) : rm1) : m1;
    float alpha0 = (hk0 && l0 > 0.0f) ? __expf(m0 - m0_new) : 1.0f;
    float alpha1 = (hk1 && l1 > 0.0f) ? __expf(m1 - m1_new) : 1.0f;

    float p[4][4];
    float rl0 = 0.0f, rl1 = 0.0f;
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) {{
      p[ni][0] = (hk0 && s_acc[ni][0] > -1e29f) ? __expf(s_acc[ni][0] - m0_new) : 0.0f;
      p[ni][1] = (hk0 && s_acc[ni][1] > -1e29f) ? __expf(s_acc[ni][1] - m0_new) : 0.0f;
      p[ni][2] = (hk1 && s_acc[ni][2] > -1e29f) ? __expf(s_acc[ni][2] - m1_new) : 0.0f;
      p[ni][3] = (hk1 && s_acc[ni][3] > -1e29f) ? __expf(s_acc[ni][3] - m1_new) : 0.0f;
      rl0 += p[ni][0] + p[ni][1];
      rl1 += p[ni][2] + p[ni][3];
    }}
    rl0 += __shfl_xor_sync(0xffffffffu, rl0, 1);
    rl0 += __shfl_xor_sync(0xffffffffu, rl0, 2);
    rl1 += __shfl_xor_sync(0xffffffffu, rl1, 1);
    rl1 += __shfl_xor_sync(0xffffffffu, rl1, 2);
    l0 = l0 * alpha0 + rl0;
    l1 = l1 * alpha1 + rl1;
    m0 = m0_new;
    m1 = m1_new;

    #pragma unroll
    for (int di = 0; di < 16; di++) {{
      o[di][0] *= alpha0; o[di][1] *= alpha0;
      o[di][2] *= alpha1; o[di][3] *= alpha1;
    }}

    // 3f. Commit prefetched V(kb) -> sh_v, prefetch K(next_kb) into registers, then BARRIER 1
    commit_tile(sh_v, pref, v_sc_base, kb, k_cnt);
    if (next_cnt > 0) prefetch_tile(pref, k_base, next_kb, next_cnt);
    __syncthreads();

    // 3g. O += P @ V via ldmatrix_x2_trans + FP16-TC (overlapped with K(next_kb) prefetch)
    #pragma unroll
    for (int kstep = 0; kstep < 2; kstep++) {{
      __half2 h0 = __floats2half2_rn(p[kstep * 2][0], p[kstep * 2][1]);
      __half2 h1 = __floats2half2_rn(p[kstep * 2][2], p[kstep * 2][3]);
      __half2 h2 = __floats2half2_rn(p[kstep * 2 + 1][0], p[kstep * 2 + 1][1]);
      __half2 h3 = __floats2half2_rn(p[kstep * 2 + 1][2], p[kstep * 2 + 1][3]);
      unsigned int a0 = *reinterpret_cast<const unsigned int*>(&h0);
      unsigned int a1 = *reinterpret_cast<const unsigned int*>(&h1);
      unsigned int a2 = *reinterpret_cast<const unsigned int*>(&h2);
      unsigned int a3 = *reinterpret_cast<const unsigned int*>(&h3);
      #pragma unroll
      for (int di = 0; di < 16; di++) {{
        unsigned int b0, b1;
        ldmatrix_x2_trans(b0, b1, &sh_v[kstep * 16 + (lane & 15)][di * 8]);
        tc_mma_m16n8k16_f16(o[di], a0, a1, a2, a3, b0, b1);
      }}
    }}

    // 3h. Commit prefetched K(next_kb) -> sh_k, stage rel_bias(next_kb), prefetch V(next_kb), BARRIER 2
    if (next_cnt > 0) {{
      commit_tile(sh_k, pref, k_sc_base, next_kb, next_cnt);
      stage_rb(next_kb, next_cnt, is_interior, d_base);
      prefetch_tile(pref, v_base, next_kb, next_cnt);
      __syncthreads();
    }}
  }}

  // 4. Write UNNORMALIZED partial O + m, l for _REL_FLASH_MERGE_SRC_TMPL
  if (r0 < M_Q) {{
    int t0 = r0 / GROUP;
    int g0 = r0 % GROUP;
    unsigned long long pout0 = ((((unsigned long long)b * T_MAX + t0) * H + (h0 + g0)) * S + s) * 130;
    if (valid_r0 && l0 > 0.0f) {{
      #pragma unroll
      for (int di = 0; di < 16; di++) {{
        int d0 = di * 8 + 2 * lt;
        *reinterpret_cast<float2*>(&partial[pout0 + d0]) = make_float2(o[di][0], o[di][1]);
      }}
      if (lt == 0) {{
        partial[pout0 + 128] = m0;
        partial[pout0 + 129] = l0;
      }}
    }} else if (lt == 0) {{
      partial[pout0 + 128] = -1e30f;
      partial[pout0 + 129] = 0.0f;
    }}
  }}
  if (r1 < M_Q) {{
    int t1 = r1 / GROUP;
    int g1 = r1 % GROUP;
    unsigned long long pout1 = ((((unsigned long long)b * T_MAX + t1) * H + (h0 + g1)) * S + s) * 130;
    if (valid_r1 && l1 > 0.0f) {{
      #pragma unroll
      for (int di = 0; di < 16; di++) {{
        int d0 = di * 8 + 2 * lt;
        *reinterpret_cast<float2*>(&partial[pout1 + d0]) = make_float2(o[di][2], o[di][3]);
      }}
      if (lt == 0) {{
        partial[pout1 + 128] = m1;
        partial[pout1 + 129] = l1;
      }}
    }} else if (lt == 0) {{
      partial[pout1 + 128] = -1e30f;
      partial[pout1 + 129] = 0.0f;
    }}
  }}
}}
"""


_REL_FLASH_VERIFY_FP8_CPASYNC_SPLIT_BODY = """
#include <cuda_fp8.h>
__device__ __forceinline__ void _ver_cp_async_cg_16(void* smem, const void* gmem, bool pred) {{
  unsigned int addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem));
  int src_sz = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\\n" :: "r"(addr), "l"(gmem), "r"(src_sz));
}}
__device__ __forceinline__ void _ver_cp_async_ca_4(void* smem, const void* gmem, bool pred) {{
  unsigned int addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem));
  int src_sz = pred ? 4 : 0;
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\\n" :: "r"(addr), "l"(gmem), "r"(src_sz));
}}
__device__ __forceinline__ void _ver_cp_async_commit() {{
  asm volatile("cp.async.commit_group;\\n" ::: "memory");
}}
template <int N> __device__ __forceinline__ void _ver_cp_async_wait() {{
  asm volatile("cp.async.wait_group %0;\\n" :: "n"(N) : "memory");
}}

extern "C" __global__ void __launch_bounds__({threads}) {name}(
    float* __restrict__ partial,
    const float* __restrict__ q_in,
    const uint4* __restrict__ cache_kv_v,
    const float* __restrict__ rel_in,
    const float* __restrict__ rel_clip_w,
    const float* __restrict__ rel_bias_w,
    const int* __restrict__ pos_buf,
    const float* __restrict__ kv_scale) {{
  constexpr int B_SZ = {B};
  constexpr int KV_B = {kv_b};
  constexpr int T_MAX = {T_max};
  constexpr int H = {H};
  constexpr int H_KV = {H_kv};
  constexpr int GROUP = H / H_KV;
  constexpr int S = {S};
  constexpr int HD = 128;
  constexpr int M_Q = T_MAX * GROUP;
  constexpr int M_WARPS = {m_warps};
  constexpr int M_PAD = M_WARPS * 16;
  constexpr int THREADS = {threads};
  constexpr int RB_MAX = T_MAX + 32;
  constexpr int KV_LEN = {kv_len};
  constexpr int EXTENT = {extent};
  constexpr int R_STRIDE = {r_stride};
  constexpr int R_OFF = {r_off};
  constexpr int ROW_U4 = 8;
  constexpr int N_U4 = 32 * ROW_U4;
  constexpr int L_ITERS = (N_U4 + THREADS - 1) / THREADS;
  constexpr float REL_CLIP = {rel_clip}f;
  constexpr float LOG_ALPHA = {log_alpha}f;
  constexpr float LOG_FLOOR = {log_floor}f;
  constexpr float ATTN_SCALE = 0.08838834764831845f;

  int hkv = blockIdx.x;
  int s = blockIdx.y;
  int b = blockIdx.z;
  int h0 = hkv * GROUP;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int gq = lane >> 2;
  int lt = lane & 3;

  int kv_b = (B_SZ == 1) ? pos_buf[3] : ((pos_buf[3] == 2) ? pos_buf[4 + B_SZ + b] : b);
  int pos0 = (B_SZ > 1 && pos_buf[3] != 0) ? pos_buf[4 + b] : pos_buf[0];
  int n_tok = pos_buf[1];
  if (n_tok > T_MAX) n_tok = T_MAX;
  if (pos0 < 0 || n_tok <= 0) {{
    for (int qr = tid; qr < M_Q; qr += THREADS) {{
      int t = qr / GROUP;
      int g = qr % GROUP;
      unsigned long long pout = ((((unsigned long long)b * T_MAX + t) * H + (h0 + g)) * S + s) * 130;
      partial[pout + 128] = -1e30f;
      partial[pout + 129] = 0.0f;
    }}
    return;
  }}

  int q_pos_min = pos0;
  int q_pos_max = pos0 + n_tok - 1;
  int k_end = q_pos_max + 1;
  int chunk = (((k_end + S - 1) / S) + 31) & ~31;
  if (chunk < 32) chunk = 32;
  int ks = s * chunk;
  int ke = ks + chunk;
  if (ke > k_end) ke = k_end;
  if (ks >= ke) {{
    for (int qr = tid; qr < M_Q; qr += THREADS) {{
      int t = qr / GROUP;
      int g = qr % GROUP;
      unsigned long long pout = ((((unsigned long long)b * T_MAX + t) * H + (h0 + g)) * S + s) * 130;
      partial[pout + 128] = -1e30f;
      partial[pout + 129] = 0.0f;
    }}
    return;
  }}

  __shared__ __align__(16) __half sh_q[M_PAD][136];
  __shared__ __align__(16) unsigned char sh_k_fp8[32][144];
  __shared__ __align__(16) unsigned char sh_v_fp8[32][144];
  __shared__ __align__(16) float sh_ksc[32];
  __shared__ __align__(16) float sh_vsc[32];
  __shared__ __align__(16) float sh_rq[M_Q][16];
  __shared__ __align__(16) float sh_rb[RB_MAX][16];

  const uint4* k_base = cache_kv_v + ((((unsigned long long)0 * KV_B + kv_b) * H_KV + hkv) * KV_LEN) * ROW_U4;
  const uint4* v_base = cache_kv_v + ((((unsigned long long)1 * KV_B + kv_b) * H_KV + hkv) * KV_LEN) * ROW_U4;
  const float* k_sc_base = kv_scale + (((unsigned long long)0 * KV_B + kv_b) * H_KV + hkv) * KV_LEN;
  const float* v_sc_base = kv_scale + (((unsigned long long)1 * KV_B + kv_b) * H_KV + hkv) * KV_LEN;

  auto async_load_tile = [&](unsigned char sh_fp8[32][144], float sh_sc[32],
                             const uint4* base, const float* sc_base, int tile_kb, int tile_cnt) {{
    #pragma unroll
    for (int li = 0; li < L_ITERS; li++) {{
      int idx = tid + li * THREADS;
      if (idx < N_U4) {{
        int kr = idx >> 3;
        int c16 = idx & 7;
        bool pred = (kr < tile_cnt);
        int slot = pred ? (tile_kb + kr) : 0;
        _ver_cp_async_cg_16(&sh_fp8[kr][c16 * 16], base + (unsigned long long)slot * ROW_U4 + c16, pred);
      }}
    }}
    if (tid < 32) {{
      bool pred = (tid < tile_cnt);
      int slot = pred ? (tile_kb + tid) : 0;
      _ver_cp_async_ca_4(&sh_sc[tid], sc_base + slot, pred);
    }}
    _ver_cp_async_commit();
  }};

  auto stage_rb = [&](int tile_kb, int tile_cnt, bool& is_int, int& db) {{
    is_int = (tile_cnt == 32) && (tile_kb + 31 < q_pos_min) && (q_pos_min - (tile_kb + 31) >= EXTENT);
    db = q_pos_min - (tile_kb + tile_cnt - 1);
    if (db < 0) db = 0;
    int d_top = q_pos_max - tile_kb;
    if (!is_int && d_top >= 0 && db < EXTENT) {{
      int d_hi = (d_top < EXTENT) ? d_top : (EXTENT - 1);
      int n_rb = d_hi - db + 1;
      for (int idx = tid; idx < n_rb * 4; idx += THREADS) {{
        int dr = idx >> 2;
        int c4 = idx & 3;
        *reinterpret_cast<float4*>(&sh_rb[dr][c4 * 4]) = *reinterpret_cast<const float4*>(rel_bias_w + (db + dr) * 16 + c4 * 4);
      }}
    }}
  }};

  // Issue K(ks) and V(ks) immediately so DRAM latency overlaps with Q & rel_q staging
  int cnt0 = ke - ks;
  if (cnt0 > 32) cnt0 = 32;
  async_load_tile(sh_k_fp8, sh_ksc, k_base, k_sc_base, ks, cnt0);
  async_load_tile(sh_v_fp8, sh_vsc, v_base, v_sc_base, ks, cnt0);

  // 1. Stage Q[0..M_Q-1] scaled by 1/sqrt(128) into sh_q (__half)
  for (int idx = tid; idx < M_PAD * 32; idx += THREADS) {{
    int qr = idx >> 5;
    int dc = (idx & 31) * 4;
    __half2* dst = reinterpret_cast<__half2*>(&sh_q[qr][dc]);
    int t = qr / GROUP;
    int g = qr % GROUP;
    if (qr < M_Q && t < n_tok) {{
      int h = h0 + g;
      unsigned long long qoff = (((unsigned long long)b * T_MAX + t) * H + h) * HD + dc;
      float4 qv = *reinterpret_cast<const float4*>(q_in + qoff);
      dst[0] = __floats2half2_rn(clamp_f16(qv.x * ATTN_SCALE), clamp_f16(qv.y * ATTN_SCALE));
      dst[1] = __floats2half2_rn(clamp_f16(qv.z * ATTN_SCALE), clamp_f16(qv.w * ATTN_SCALE));
    }} else {{
      __half2 z = __floats2half2_rn(0.0f, 0.0f);
      dst[0] = z; dst[1] = z;
    }}
  }}

  // 2. Precompute clipped rel_q[0..M_Q-1] in FP32
  for (int qr = warp; qr < M_Q; qr += M_WARPS) {{
    int t = qr / GROUP;
    int g = qr % GROUP;
    int h = h0 + g;
    if (t < n_tok) {{
      int q_pos = pos0 + t;
      float ls = 1.0f + LOG_ALPHA * logf(fmaxf(float(q_pos + 1) / LOG_FLOOR, 1.0f));
      unsigned long long bt = (unsigned long long)b * T_MAX + t;
      float v = (lane < 16) ? (rel_in[bt * R_STRIDE + R_OFF + h * 16 + lane] * rel_clip_w[h * 16 + lane]) : 0.0f;
      float ss = v * v;
      #pragma unroll
      for (int off = 8; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
      if (lane < 16) {{
        float sc = (REL_CLIP / fmaxf(sqrtf(ss), REL_CLIP)) * ls;
        sh_rq[qr][lane] = v * sc;
      }}
    }} else if (lane < 16) {{
      sh_rq[qr][lane] = 0.0f;
    }}
  }}

  bool is_interior = false;
  int d_base = 0;
  stage_rb(ks, cnt0, is_interior, d_base);
  _ver_cp_async_wait<1>();
  __syncthreads();

  int r0 = warp * 16 + gq;
  int r1 = r0 + 8;
  bool valid_r0 = (r0 < M_Q && (r0 / GROUP) < n_tok);
  int qp0 = pos0 + (valid_r0 ? (r0 / GROUP) : 0);
  bool valid_r1 = (r1 < M_Q && (r1 / GROUP) < n_tok);
  int qp1 = pos0 + (valid_r1 ? (r1 / GROUP) : 0);

  float m0 = -1e30f, l0 = 0.0f;
  float m1 = -1e30f, l1 = 0.0f;
  float o[16][4];
  #pragma unroll
  for (int di = 0; di < 16; di++) o[di][0] = o[di][1] = o[di][2] = o[di][3] = 0.0f;

  for (int kb = ks; kb < ke; kb += 32) {{
    int k_cnt = ke - kb;
    if (k_cnt > 32) k_cnt = 32;
    int next_kb = kb + 32;
    int next_cnt = (next_kb < ke) ? ((ke - next_kb > 32) ? 32 : (ke - next_kb)) : 0;

    // 3a. S = Q @ K_fp8^T (in-register FP8->FP16 unpack, overlapped with V(kb) cp.async)
    float s_acc[4][4];
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) s_acc[ni][0] = s_acc[ni][1] = s_acc[ni][2] = s_acc[ni][3] = 0.0f;

    #pragma unroll
    for (int kstep = 0; kstep < 8; kstep++) {{
      unsigned int a0, a1, a2, a3;
      ldmatrix_x4(a0, a1, a2, a3, &sh_q[warp * 16 + (lane & 15)][kstep * 16 + ((lane >> 4) * 8)]);
      int k_lo = kstep * 16 + 2 * lt;
      int k_hi = k_lo + 8;
      #pragma unroll
      for (int ni = 0; ni < 4; ni++) {{
        int kn = ni * 8 + gq;
        __nv_fp8x2_storage_t rk0 = *reinterpret_cast<const __nv_fp8x2_storage_t*>(&sh_k_fp8[kn][k_lo]);
        __nv_fp8x2_storage_t rk1 = *reinterpret_cast<const __nv_fp8x2_storage_t*>(&sh_k_fp8[kn][k_hi]);
        __half2_raw hk0 = __nv_cvt_fp8x2_to_halfraw2(rk0, __NV_E4M3);
        __half2_raw hk1 = __nv_cvt_fp8x2_to_halfraw2(rk1, __NV_E4M3);
        unsigned int b0 = *reinterpret_cast<const unsigned int*>(&hk0);
        unsigned int b1 = *reinterpret_cast<const unsigned int*>(&hk1);
        tc_mma_m16n8k16_f16(s_acc[ni], a0, a1, a2, a3, b0, b1);
      }}
    }}

    // Apply per-token K scale ONCE in FP32
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) {{
      float ks0 = sh_ksc[ni * 8 + 2 * lt];
      float ks1 = sh_ksc[ni * 8 + 2 * lt + 1];
      s_acc[ni][0] *= ks0; s_acc[ni][1] *= ks1;
      s_acc[ni][2] *= ks0; s_acc[ni][3] *= ks1;
    }}

    // 3b. Apply inline FP32 rel_bias + causal mask (skipped on interior far tiles)
    if (is_interior) {{
      if (!valid_r0) {{
        #pragma unroll
        for (int ni = 0; ni < 4; ni++) {{ s_acc[ni][0] = -1e30f; s_acc[ni][1] = -1e30f; }}
      }}
      if (!valid_r1) {{
        #pragma unroll
        for (int ni = 0; ni < 4; ni++) {{ s_acc[ni][2] = -1e30f; s_acc[ni][3] = -1e30f; }}
      }}
    }} else {{
      auto apply_bias_mask = [&](float val, int r, bool valid_r, int qp, int kc) -> float {{
        int kp = kb + kc;
        int dist = qp - kp;
        if (!valid_r || kc >= k_cnt || dist < 0) return -1e30f;
        if (dist < EXTENT) {{
          const float4* rq = reinterpret_cast<const float4*>(sh_rq[r]);
          const float4* rb = reinterpret_cast<const float4*>(sh_rb[dist - d_base]);
          float4 q0 = rq[0], b0 = rb[0];
          float4 q1 = rq[1], b1 = rb[1];
          float4 q2 = rq[2], b2 = rb[2];
          float4 q3 = rq[3], b3 = rb[3];
          float bsum = fmaf(q0.x, b0.x, fmaf(q0.y, b0.y, fmaf(q0.z, b0.z, q0.w * b0.w)));
          bsum = fmaf(q1.x, b1.x, fmaf(q1.y, b1.y, fmaf(q1.z, b1.z, fmaf(q1.w, b1.w, bsum))));
          bsum = fmaf(q2.x, b2.x, fmaf(q2.y, b2.y, fmaf(q2.z, b2.z, fmaf(q2.w, b2.w, bsum))));
          bsum = fmaf(q3.x, b3.x, fmaf(q3.y, b3.y, fmaf(q3.z, b3.z, fmaf(q3.w, b3.w, bsum))));
          val += bsum;
        }}
        return val;
      }};
      #pragma unroll
      for (int ni = 0; ni < 4; ni++) {{
        int kc0 = ni * 8 + 2 * lt;
        s_acc[ni][0] = apply_bias_mask(s_acc[ni][0], r0, valid_r0, qp0, kc0);
        s_acc[ni][1] = apply_bias_mask(s_acc[ni][1], r0, valid_r0, qp0, kc0 + 1);
        s_acc[ni][2] = apply_bias_mask(s_acc[ni][2], r1, valid_r1, qp1, kc0);
        s_acc[ni][3] = apply_bias_mask(s_acc[ni][3], r1, valid_r1, qp1, kc0 + 1);
      }}
    }}

    // 3c. Online softmax in registers
    float rm0 = fmaxf(fmaxf(fmaxf(s_acc[0][0], s_acc[0][1]), fmaxf(s_acc[1][0], s_acc[1][1])),
                      fmaxf(fmaxf(s_acc[2][0], s_acc[2][1]), fmaxf(s_acc[3][0], s_acc[3][1])));
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
    float rm1 = fmaxf(fmaxf(fmaxf(s_acc[0][2], s_acc[0][3]), fmaxf(s_acc[1][2], s_acc[1][3])),
                      fmaxf(fmaxf(s_acc[2][2], s_acc[2][3]), fmaxf(s_acc[3][2], s_acc[3][3])));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

    bool hk0 = (rm0 > -1e29f);
    bool hk1 = (rm1 > -1e29f);
    float m0_new = hk0 ? ((l0 > 0.0f) ? fmaxf(m0, rm0) : rm0) : m0;
    float m1_new = hk1 ? ((l1 > 0.0f) ? fmaxf(m1, rm1) : rm1) : m1;
    float alpha0 = (hk0 && l0 > 0.0f) ? __expf(m0 - m0_new) : 1.0f;
    float alpha1 = (hk1 && l1 > 0.0f) ? __expf(m1 - m1_new) : 1.0f;

    float p[4][4];
    float rl0 = 0.0f, rl1 = 0.0f;
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) {{
      p[ni][0] = (hk0 && s_acc[ni][0] > -1e29f) ? __expf(s_acc[ni][0] - m0_new) : 0.0f;
      p[ni][1] = (hk0 && s_acc[ni][1] > -1e29f) ? __expf(s_acc[ni][1] - m0_new) : 0.0f;
      p[ni][2] = (hk1 && s_acc[ni][2] > -1e29f) ? __expf(s_acc[ni][2] - m1_new) : 0.0f;
      p[ni][3] = (hk1 && s_acc[ni][3] > -1e29f) ? __expf(s_acc[ni][3] - m1_new) : 0.0f;
      rl0 += p[ni][0] + p[ni][1];
      rl1 += p[ni][2] + p[ni][3];
    }}
    rl0 += __shfl_xor_sync(0xffffffffu, rl0, 1);
    rl0 += __shfl_xor_sync(0xffffffffu, rl0, 2);
    rl1 += __shfl_xor_sync(0xffffffffu, rl1, 1);
    rl1 += __shfl_xor_sync(0xffffffffu, rl1, 2);
    l0 = l0 * alpha0 + rl0;
    l1 = l1 * alpha1 + rl1;
    m0 = m0_new;
    m1 = m1_new;

    #pragma unroll
    for (int di = 0; di < 16; di++) {{
      o[di][0] *= alpha0; o[di][1] *= alpha0;
      o[di][2] *= alpha1; o[di][3] *= alpha1;
    }}

    // Wait for V(kb) and ensure all warps finished reading sh_k_fp8 before launching K(next_kb)
    _ver_cp_async_wait<0>();
    __syncthreads();
    if (next_cnt > 0) async_load_tile(sh_k_fp8, sh_ksc, k_base, k_sc_base, next_kb, next_cnt);

    // 3d. O += P @ V_fp8 (absorb v_sc/v_sc_max into P in FP32, unpack V_fp8 in-register)
    float v_sc_max = sh_vsc[lane];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v_sc_max = fmaxf(v_sc_max, __shfl_xor_sync(0xffffffffu, v_sc_max, off));
    float inv_v_sc_max = (v_sc_max > 0.0f) ? (1.0f / v_sc_max) : 0.0f;

    unsigned int pa[2][4];
    #pragma unroll
    for (int kstep = 0; kstep < 2; kstep++) {{
      float vs0 = sh_vsc[(kstep * 2) * 8 + 2 * lt] * inv_v_sc_max;
      float vs1 = sh_vsc[(kstep * 2) * 8 + 2 * lt + 1] * inv_v_sc_max;
      float vs2 = sh_vsc[(kstep * 2 + 1) * 8 + 2 * lt] * inv_v_sc_max;
      float vs3 = sh_vsc[(kstep * 2 + 1) * 8 + 2 * lt + 1] * inv_v_sc_max;
      __half2 h0 = __floats2half2_rn(p[kstep * 2][0] * vs0, p[kstep * 2][1] * vs1);
      __half2 h1 = __floats2half2_rn(p[kstep * 2][2] * vs0, p[kstep * 2][3] * vs1);
      __half2 h2 = __floats2half2_rn(p[kstep * 2 + 1][0] * vs2, p[kstep * 2 + 1][1] * vs3);
      __half2 h3 = __floats2half2_rn(p[kstep * 2 + 1][2] * vs2, p[kstep * 2 + 1][3] * vs3);
      pa[kstep][0] = *reinterpret_cast<const unsigned int*>(&h0);
      pa[kstep][1] = *reinterpret_cast<const unsigned int*>(&h1);
      pa[kstep][2] = *reinterpret_cast<const unsigned int*>(&h2);
      pa[kstep][3] = *reinterpret_cast<const unsigned int*>(&h3);
    }}

    #pragma unroll
    for (int di = 0; di < 16; di++) {{
      float ot[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
      int dn = di * 8 + gq;
      #pragma unroll
      for (int kstep = 0; kstep < 2; kstep++) {{
        int r_lo = kstep * 16 + 2 * lt;
        int r_hi = r_lo + 8;
        __nv_fp8x2_storage_t rv0 = static_cast<__nv_fp8x2_storage_t>(sh_v_fp8[r_lo][dn]) |
                                   (static_cast<__nv_fp8x2_storage_t>(sh_v_fp8[r_lo + 1][dn]) << 8);
        __nv_fp8x2_storage_t rv1 = static_cast<__nv_fp8x2_storage_t>(sh_v_fp8[r_hi][dn]) |
                                   (static_cast<__nv_fp8x2_storage_t>(sh_v_fp8[r_hi + 1][dn]) << 8);
        __half2_raw hv0 = __nv_cvt_fp8x2_to_halfraw2(rv0, __NV_E4M3);
        __half2_raw hv1 = __nv_cvt_fp8x2_to_halfraw2(rv1, __NV_E4M3);
        unsigned int b0 = *reinterpret_cast<const unsigned int*>(&hv0);
        unsigned int b1 = *reinterpret_cast<const unsigned int*>(&hv1);
        tc_mma_m16n8k16_f16(ot, pa[kstep][0], pa[kstep][1], pa[kstep][2], pa[kstep][3], b0, b1);
      }}
      o[di][0] = fmaf(ot[0], v_sc_max, o[di][0]);
      o[di][1] = fmaf(ot[1], v_sc_max, o[di][1]);
      o[di][2] = fmaf(ot[2], v_sc_max, o[di][2]);
      o[di][3] = fmaf(ot[3], v_sc_max, o[di][3]);
    }}

    if (next_cnt > 0) {{
      if (M_WARPS > 1) __syncthreads();
      async_load_tile(sh_v_fp8, sh_vsc, v_base, v_sc_base, next_kb, next_cnt);
      stage_rb(next_kb, next_cnt, is_interior, d_base);
      _ver_cp_async_wait<1>();
      __syncthreads();
    }}
  }}

  // 4. Write UNNORMALIZED partial O + m, l for _REL_FLASH_MERGE_SRC_TMPL
  if (r0 < M_Q) {{
    int t0 = r0 / GROUP;
    int g0 = r0 % GROUP;
    unsigned long long pout0 = ((((unsigned long long)b * T_MAX + t0) * H + (h0 + g0)) * S + s) * 130;
    if (valid_r0 && l0 > 0.0f) {{
      #pragma unroll
      for (int di = 0; di < 16; di++) {{
        int d0 = di * 8 + 2 * lt;
        *reinterpret_cast<float2*>(&partial[pout0 + d0]) = make_float2(o[di][0], o[di][1]);
      }}
      if (lt == 0) {{
        partial[pout0 + 128] = m0;
        partial[pout0 + 129] = l0;
      }}
    }} else if (lt == 0) {{
      partial[pout0 + 128] = -1e30f;
      partial[pout0 + 129] = 0.0f;
    }}
  }}
  if (r1 < M_Q) {{
    int t1 = r1 / GROUP;
    int g1 = r1 % GROUP;
    unsigned long long pout1 = ((((unsigned long long)b * T_MAX + t1) * H + (h0 + g1)) * S + s) * 130;
    if (valid_r1 && l1 > 0.0f) {{
      #pragma unroll
      for (int di = 0; di < 16; di++) {{
        int d0 = di * 8 + 2 * lt;
        *reinterpret_cast<float2*>(&partial[pout1 + d0]) = make_float2(o[di][2], o[di][3]);
      }}
      if (lt == 0) {{
        partial[pout1 + 128] = m1;
        partial[pout1 + 129] = l1;
      }}
    }} else if (lt == 0) {{
      partial[pout1 + 128] = -1e30f;
      partial[pout1 + 129] = 0.0f;
    }}
  }}
}}
"""


_REL_FLASH_PREFILL_GQA_TC_BODY = """
{fp8_header}
extern "C" __global__ void __launch_bounds__(192) {name}(
    {out_ct}* __restrict__ out,
    const float* __restrict__ q_in,
    const {kv_vec_ct}* __restrict__ cache_kv_v,
    const float* __restrict__ rel_in,
    const float* __restrict__ rel_clip_w,
    const float* __restrict__ rel_bias_w,
    const float* __restrict__ sink_in,
    const float* __restrict__ gate_in,
    const int* __restrict__ pos_buf{kvsc_param}) {{
  constexpr int B_SZ = {B};
  constexpr int KV_B = {kv_b};
  constexpr int T_MAX = {T_max};
  constexpr int H = {H};
  constexpr int H_KV = {H_kv};
  constexpr int GROUP = 3;
  constexpr int HD = 128;
  constexpr int KV_LEN = {kv_len};
  constexpr int KV_POW2 = ((KV_LEN & (KV_LEN - 1)) == 0) ? 1 : 0;
  constexpr int WINDOW = {window};
  constexpr int EXTENT = {extent};
  constexpr int R_STRIDE = {r_stride};
  constexpr int R_OFF = {r_off};
  constexpr int S_STRIDE = {s_stride};
  constexpr int S_OFF = {s_off};
  constexpr int G_STRIDE = {g_stride};
  constexpr int G_OFF = {g_off};
  constexpr int OUT_F16 = {out_f16};
  constexpr float REL_CLIP = {rel_clip}f;
  constexpr float LOG_ALPHA = {log_alpha}f;
  constexpr float LOG_FLOOR = {log_floor}f;
  constexpr float LOG2E = 1.4426950408889634f;
  constexpr float ATTN_SCALE_L2 = 0.08838834764831845f * LOG2E;

  int hkv = blockIdx.y;
  int qt0 = (gridDim.x - 1 - blockIdx.x) * 32;
  int b = blockIdx.z;

  int pos0 = pos_buf[0];
  int n_tok = pos_buf[1];
  if (n_tok > T_MAX) n_tok = T_MAX;
  if (qt0 >= n_tok) return;
  int q_cnt = n_tok - qt0;
  if (q_cnt > 32) q_cnt = 32;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int gq = lane >> 2;
  int lt = lane & 3;

  __shared__ __align__(16) __half sh_k[32][136];
  __shared__ __align__(16) __half sh_v[32][136];
  __shared__ __align__(16) float sh_rq[96][16];
  __shared__ __align__(16) float sh_rb[64][16];

  int r0 = warp * 16 + gq;
  int r1 = r0 + 8;
  int t0 = r0 / GROUP;
  int g0 = r0 % GROUP;
  int h0_r = hkv * GROUP + g0;
  int t1 = r1 / GROUP;
  int g1 = r1 % GROUP;
  int h1_r = hkv * GROUP + g1;
  bool ok0 = (t0 < q_cnt);
  bool ok1 = (t1 < q_cnt);
  int qp0 = pos0 + qt0 + (ok0 ? t0 : 0);
  int qp1 = pos0 + qt0 + (ok1 ? t1 : 0);

  // 1. Load Q directly into registers qa[8][4] pre-scaled by ATTN_SCALE * log2(e) (zero sh_q SMEM!)
  unsigned int qa[8][4];
  unsigned long long qoff0 = ok0 ? ((((unsigned long long)b * T_MAX + (qt0 + t0)) * H + h0_r) * HD) : 0ULL;
  unsigned long long qoff1 = ok1 ? ((((unsigned long long)b * T_MAX + (qt0 + t1)) * H + h1_r) * HD) : 0ULL;
  #pragma unroll
  for (int ks = 0; ks < 8; ks++) {{
    int c0 = ks * 16 + 2 * lt;
    int c8 = c0 + 8;
    if (ok0) {{
      float2 fa = *reinterpret_cast<const float2*>(q_in + qoff0 + c0);
      float2 fb = *reinterpret_cast<const float2*>(q_in + qoff0 + c8);
      __half2 ha = __floats2half2_rn(clamp_f16(fa.x * ATTN_SCALE_L2), clamp_f16(fa.y * ATTN_SCALE_L2));
      __half2 hb = __floats2half2_rn(clamp_f16(fb.x * ATTN_SCALE_L2), clamp_f16(fb.y * ATTN_SCALE_L2));
      qa[ks][0] = *reinterpret_cast<const unsigned int*>(&ha);
      qa[ks][2] = *reinterpret_cast<const unsigned int*>(&hb);
    }} else {{
      qa[ks][0] = 0u;
      qa[ks][2] = 0u;
    }}
    if (ok1) {{
      float2 fa = *reinterpret_cast<const float2*>(q_in + qoff1 + c0);
      float2 fb = *reinterpret_cast<const float2*>(q_in + qoff1 + c8);
      __half2 ha = __floats2half2_rn(clamp_f16(fa.x * ATTN_SCALE_L2), clamp_f16(fa.y * ATTN_SCALE_L2));
      __half2 hb = __floats2half2_rn(clamp_f16(fb.x * ATTN_SCALE_L2), clamp_f16(fb.y * ATTN_SCALE_L2));
      qa[ks][1] = *reinterpret_cast<const unsigned int*>(&ha);
      qa[ks][3] = *reinterpret_cast<const unsigned int*>(&hb);
    }} else {{
      qa[ks][1] = 0u;
      qa[ks][3] = 0u;
    }}
  }}

  // 2. Precompute clipped rel_q[0..95] scaled by log2(e) in FP32
  for (int i = 0; i < 16; i++) {{
    int qr = warp * 16 + i;
    int qt = qr / GROUP;
    int qg = qr % GROUP;
    int qh = hkv * GROUP + qg;
    if (qt < q_cnt) {{
      int q_pos = pos0 + qt0 + qt;
      float ls = (WINDOW > 0) ? 1.0f : (1.0f + LOG_ALPHA * logf(fmaxf(float(q_pos + 1) / LOG_FLOOR, 1.0f)));
      unsigned long long bt = (unsigned long long)b * T_MAX + (qt0 + qt);
      float v = (lane < 16) ? (rel_in[bt * R_STRIDE + R_OFF + qh * 16 + lane] * rel_clip_w[qh * 16 + lane]) : 0.0f;
      float ss = v * v;
      #pragma unroll
      for (int off = 8; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
      if (lane < 16) {{
        float sc = (REL_CLIP / fmaxf(sqrtf(ss), REL_CLIP)) * ls * LOG2E;
        sh_rq[qr][lane] = v * sc;
      }}
    }} else if (lane < 16) {{
      sh_rq[qr][lane] = 0.0f;
    }}
  }}
  __syncthreads();

  int kv_b = (B_SZ == 1) ? pos_buf[3] : ((pos_buf[3] == 2) ? pos_buf[4 + B_SZ + b] : b);
  {pf_kv_base_decl}

  float m0 = -1e30f, l0 = 0.0f;
  float m1 = -1e30f, l1 = 0.0f;
  float o[16][4];
  #pragma unroll
  for (int di = 0; di < 16; di++) o[di][0] = o[di][1] = o[di][2] = o[di][3] = 0.0f;

  int q_pos_min = pos0 + qt0;
  int q_pos_max = pos0 + qt0 + q_cnt - 1;
  int k_min = (WINDOW > 0 && q_pos_min >= WINDOW) ? (q_pos_min - WINDOW + 1) : 0;
  int k_max = q_pos_max + 1;

  for (int kb = k_min; kb < k_max; kb += 32) {{
    int k_cnt = k_max - kb;
    if (k_cnt > 32) k_cnt = 32;

    // 3a. Cooperative load of K and V tiles into sh_k[32][128] & sh_v[32][128] (shared across all 3 GQA heads!)
    #pragma unroll
    for (int it = 0; it < 3; it++) {{
      int idx = it * 192 + tid;
      if (idx < 512) {{
        int kr = idx >> 4;
        int c8 = idx & 15;
        uint4 kv4 = make_uint4(0u, 0u, 0u, 0u);
        uint4 vv4 = make_uint4(0u, 0u, 0u, 0u);
        if (kr < k_cnt) {{
          int kp = kb + kr;
          int slot = (WINDOW > 0) ? (KV_POW2 ? (kp & (KV_LEN - 1)) : (kp % KV_LEN)) : kp;
          {{ {pf_k_load} }}
          {{ {pf_v_load} }}
        }}
        *reinterpret_cast<uint4*>(&sh_k[kr][c8 * 8]) = kv4;
        *reinterpret_cast<uint4*>(&sh_v[kr][c8 * 8]) = vv4;
      }}
    }}

    // 3b. Stage needed slice of rel_bias_w into sh_rb[64][16] (skip on interior far tiles)
    bool is_interior = (k_cnt == 32) && (kb + 31 < q_pos_min) && (WINDOW == 0 || (q_pos_max - kb) < WINDOW) && (q_pos_min - (kb + 31) >= EXTENT);
    int d_base = q_pos_min - (kb + k_cnt - 1);
    if (d_base < 0) d_base = 0;
    int d_top = q_pos_max - kb;
    if (!is_interior && d_top >= 0 && d_base < EXTENT) {{
      int d_hi = (d_top < EXTENT) ? d_top : (EXTENT - 1);
      int n_rb = d_hi - d_base + 1;
      for (int idx = tid; idx < n_rb * 4; idx += 192) {{
        int dr = idx >> 2;
        int c4 = idx & 3;
        *reinterpret_cast<float4*>(&sh_rb[dr][c4 * 4]) = *reinterpret_cast<const float4*>(rel_bias_w + (d_base + dr) * 16 + c4 * 4);
      }}
    }}
    __syncthreads();

    // 3c. S = Q @ K^T using register-cached qa[8][4] + ldmatrix_x2 + FP16-TC
    float s[4][4];
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) s[ni][0] = s[ni][1] = s[ni][2] = s[ni][3] = 0.0f;

    #pragma unroll
    for (int ks = 0; ks < 8; ks++) {{
      unsigned int a0 = qa[ks][0], a1 = qa[ks][1], a2 = qa[ks][2], a3 = qa[ks][3];
      #pragma unroll
      for (int ni = 0; ni < 4; ni++) {{
        unsigned int b0, b1;
        ldmatrix_x2(b0, b1, &sh_k[ni * 8 + (lane & 7)][ks * 16 + (((lane >> 3) & 1) * 8)]);
        tc_mma_m16n8k16_f16(s[ni], a0, a1, a2, a3, b0, b1);
      }}
    }}

    // 3d. Add inline FP32 rel_bias + causal/window mask (skipped on interior far tiles)
    if (is_interior) {{
      if (!ok0) {{
        #pragma unroll
        for (int ni = 0; ni < 4; ni++) {{ s[ni][0] = -1e30f; s[ni][1] = -1e30f; }}
      }}
      if (!ok1) {{
        #pragma unroll
        for (int ni = 0; ni < 4; ni++) {{ s[ni][2] = -1e30f; s[ni][3] = -1e30f; }}
      }}
    }} else {{
      auto apply_bias_mask = [&](float val, int r, bool ok, int qp, int kc) -> float {{
        int kp = kb + kc;
        int dist = qp - kp;
        if (!ok || kc >= k_cnt || dist < 0 || (WINDOW > 0 && dist >= WINDOW)) return -1e30f;
        if (dist < EXTENT) {{
          const float4* rq = reinterpret_cast<const float4*>(sh_rq[r]);
          const float4* rb = reinterpret_cast<const float4*>(sh_rb[dist - d_base]);
          float4 q0 = rq[0], b0 = rb[0];
          float4 q1 = rq[1], b1 = rb[1];
          float4 q2 = rq[2], b2 = rb[2];
          float4 q3 = rq[3], b3 = rb[3];
          float bsum = fmaf(q0.x, b0.x, fmaf(q0.y, b0.y, fmaf(q0.z, b0.z, q0.w * b0.w)));
          bsum = fmaf(q1.x, b1.x, fmaf(q1.y, b1.y, fmaf(q1.z, b1.z, fmaf(q1.w, b1.w, bsum))));
          bsum = fmaf(q2.x, b2.x, fmaf(q2.y, b2.y, fmaf(q2.z, b2.z, fmaf(q2.w, b2.w, bsum))));
          bsum = fmaf(q3.x, b3.x, fmaf(q3.y, b3.y, fmaf(q3.z, b3.z, fmaf(q3.w, b3.w, bsum))));
          val += bsum;
        }}
        return val;
      }};
      #pragma unroll
      for (int ni = 0; ni < 4; ni++) {{
        int kc0 = ni * 8 + 2 * lt;
        s[ni][0] = apply_bias_mask(s[ni][0], r0, ok0, qp0, kc0);
        s[ni][1] = apply_bias_mask(s[ni][1], r0, ok0, qp0, kc0 + 1);
        s[ni][2] = apply_bias_mask(s[ni][2], r1, ok1, qp1, kc0);
        s[ni][3] = apply_bias_mask(s[ni][3], r1, ok1, qp1, kc0 + 1);
      }}
    }}

    // 3e. Online softmax in registers using single-instruction hardware exp2f
    float rm0 = fmaxf(fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1])),
                      fmaxf(fmaxf(s[2][0], s[2][1]), fmaxf(s[3][0], s[3][1])));
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
    float rm1 = fmaxf(fmaxf(fmaxf(s[0][2], s[0][3]), fmaxf(s[1][2], s[1][3])),
                      fmaxf(fmaxf(s[2][2], s[2][3]), fmaxf(s[3][2], s[3][3])));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

    bool hk0 = (rm0 > -1e29f);
    bool hk1 = (rm1 > -1e29f);
    float m0_new = hk0 ? ((l0 > 0.0f) ? fmaxf(m0, rm0) : rm0) : m0;
    float m1_new = hk1 ? ((l1 > 0.0f) ? fmaxf(m1, rm1) : rm1) : m1;
    float alpha0 = (hk0 && l0 > 0.0f) ? exp2f(m0 - m0_new) : 1.0f;
    float alpha1 = (hk1 && l1 > 0.0f) ? exp2f(m1 - m1_new) : 1.0f;

    float p[4][4];
    float rl0 = 0.0f, rl1 = 0.0f;
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) {{
      p[ni][0] = (hk0 && s[ni][0] > -1e29f) ? exp2f(s[ni][0] - m0_new) : 0.0f;
      p[ni][1] = (hk0 && s[ni][1] > -1e29f) ? exp2f(s[ni][1] - m0_new) : 0.0f;
      p[ni][2] = (hk1 && s[ni][2] > -1e29f) ? exp2f(s[ni][2] - m1_new) : 0.0f;
      p[ni][3] = (hk1 && s[ni][3] > -1e29f) ? exp2f(s[ni][3] - m1_new) : 0.0f;
      rl0 += p[ni][0] + p[ni][1];
      rl1 += p[ni][2] + p[ni][3];
    }}
    rl0 += __shfl_xor_sync(0xffffffffu, rl0, 1);
    rl0 += __shfl_xor_sync(0xffffffffu, rl0, 2);
    rl1 += __shfl_xor_sync(0xffffffffu, rl1, 1);
    rl1 += __shfl_xor_sync(0xffffffffu, rl1, 2);
    l0 = l0 * alpha0 + rl0;
    l1 = l1 * alpha1 + rl1;
    m0 = m0_new;
    m1 = m1_new;

    #pragma unroll
    for (int di = 0; di < 16; di++) {{
      o[di][0] *= alpha0; o[di][1] *= alpha0;
      o[di][2] *= alpha1; o[di][3] *= alpha1;
    }}

    // 3g. O += P @ V via ldmatrix_x2_trans + FP16-TC
    #pragma unroll
    for (int ks = 0; ks < 2; ks++) {{
      __half2 h0 = __floats2half2_rn(p[ks * 2][0], p[ks * 2][1]);
      __half2 h1 = __floats2half2_rn(p[ks * 2][2], p[ks * 2][3]);
      __half2 h2 = __floats2half2_rn(p[ks * 2 + 1][0], p[ks * 2 + 1][1]);
      __half2 h3 = __floats2half2_rn(p[ks * 2 + 1][2], p[ks * 2 + 1][3]);
      unsigned int a0 = *reinterpret_cast<const unsigned int*>(&h0);
      unsigned int a1 = *reinterpret_cast<const unsigned int*>(&h1);
      unsigned int a2 = *reinterpret_cast<const unsigned int*>(&h2);
      unsigned int a3 = *reinterpret_cast<const unsigned int*>(&h3);
      #pragma unroll
      for (int di = 0; di < 16; di++) {{
        unsigned int b0, b1;
        ldmatrix_x2_trans(b0, b1, &sh_v[ks * 16 + (lane & 15)][di * 8]);
        tc_mma_m16n8k16_f16(o[di], a0, a1, a2, a3, b0, b1);
      }}
    }}
    if (kb + 32 < k_max) __syncthreads();
  }}

  // 4. Sink + Gate epilogue (scores & m0/m1 are in log2 units)
  if (ok0) {{
    unsigned long long bt0 = (unsigned long long)b * T_MAX + (qt0 + t0);
    float sv0 = sink_in[bt0 * S_STRIDE + S_OFF + h0_r] * LOG2E;
    float mf0 = (l0 > 0.0f) ? fmaxf(m0, sv0) : sv0;
    float sc0 = (l0 > 0.0f) ? exp2f(m0 - mf0) : 0.0f;
    float inv_l0 = sc0 / (l0 * sc0 + exp2f(sv0 - mf0));
    #pragma unroll
    for (int di = 0; di < 16; di++) {{
      int d0 = di * 8 + 2 * lt;
      float g0_v = gate_in[bt0 * G_STRIDE + G_OFF + h0_r * 128 + d0];
      float g1_v = gate_in[bt0 * G_STRIDE + G_OFF + h0_r * 128 + d0 + 1];
      float v0 = (o[di][0] * inv_l0) / (1.0f + expf(-g0_v));
      float v1 = (o[di][1] * inv_l0) / (1.0f + expf(-g1_v));
      if constexpr (OUT_F16 == 1) {{
        *reinterpret_cast<__half2*>(&out[bt0 * (H * 128) + h0_r * 128 + d0]) = __floats2half2_rn(clamp_f16(v0), clamp_f16(v1));
      }} else {{
        out[bt0 * (H * 128) + h0_r * 128 + d0]     = v0;
        out[bt0 * (H * 128) + h0_r * 128 + d0 + 1] = v1;
      }}
    }}
  }}
  if (ok1) {{
    unsigned long long bt1 = (unsigned long long)b * T_MAX + (qt0 + t1);
    float sv1 = sink_in[bt1 * S_STRIDE + S_OFF + h1_r] * LOG2E;
    float mf1 = (l1 > 0.0f) ? fmaxf(m1, sv1) : sv1;
    float sc1 = (l1 > 0.0f) ? exp2f(m1 - mf1) : 0.0f;
    float inv_l1 = sc1 / (l1 * sc1 + exp2f(sv1 - mf1));
    #pragma unroll
    for (int di = 0; di < 16; di++) {{
      int d0 = di * 8 + 2 * lt;
      float g0_v = gate_in[bt1 * G_STRIDE + G_OFF + h1_r * 128 + d0];
      float g1_v = gate_in[bt1 * G_STRIDE + G_OFF + h1_r * 128 + d0 + 1];
      float v0 = (o[di][2] * inv_l1) / (1.0f + expf(-g0_v));
      float v1 = (o[di][3] * inv_l1) / (1.0f + expf(-g1_v));
      if constexpr (OUT_F16 == 1) {{
        *reinterpret_cast<__half2*>(&out[bt1 * (H * 128) + h1_r * 128 + d0]) = __floats2half2_rn(clamp_f16(v0), clamp_f16(v1));
      }} else {{
        out[bt1 * (H * 128) + h1_r * 128 + d0]     = v0;
        out[bt1 * (H * 128) + h1_r * 128 + d0 + 1] = v1;
      }}
    }}
  }}
}}
"""


_REL_FLASH_PREFILL_SWA_Q128_TC_BODY = """
{rg_hdr}extern "C" __global__ void __launch_bounds__(256, 2) {name}(
    {out_ct}* __restrict__ out,
    const {q_in_ct}* __restrict__ q_in,
    const uint4* __restrict__ cache_kv_v,
    const {rg_ct}* __restrict__ rel_in,
    const float* __restrict__ rel_clip_w,
    const float* __restrict__ rel_bias_w,
    const float* __restrict__ sink_in,
    const {rg_ct}* __restrict__ gate_in,
    const int* __restrict__ pos_buf) {{
  constexpr int B_SZ = {B};
  constexpr int KV_B = {kv_b};
  constexpr int T_MAX = {T_max};
  constexpr int H = {H};
  constexpr int H_KV = {H_kv};
  constexpr int GROUP = H / H_KV;
  constexpr int HD = 128;
  constexpr int KV_LEN = {kv_len};
  constexpr int KV_POW2 = ((KV_LEN & (KV_LEN - 1)) == 0) ? 1 : 0;
  constexpr int WINDOW = {window};
  constexpr int EXTENT = {extent};
  constexpr int R_STRIDE = {r_stride};
  constexpr int R_OFF = {r_off};
  constexpr int S_STRIDE = {s_stride};
  constexpr int S_OFF = {s_off};
  constexpr int G_STRIDE = {g_stride};
  constexpr int G_OFF = {g_off};
  constexpr int OUT_F16 = {out_f16};
  constexpr float REL_CLIP = {rel_clip}f;
  constexpr float LOG2E = 1.4426950408889634f;
  constexpr float ATTN_SCALE_L2 = 0.08838834764831845f * LOG2E;

  int hkv = blockIdx.y;
  int qt_rev = blockIdx.x / GROUP;
  int g = blockIdx.x % GROUP;
  int h = hkv * GROUP + g;
  int qt0 = (gridDim.x / GROUP - 1 - qt_rev) * 128;
  int b = blockIdx.z;

  int pos0 = pos_buf[0];
  int n_tok = pos_buf[1];
  if (n_tok > T_MAX) n_tok = T_MAX;
  if (qt0 >= n_tok) return;
  int q_cnt = n_tok - qt0;
  if (q_cnt > 128) q_cnt = 128;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int gq = lane >> 2;
  int lt = lane & 3;
  int rw0 = warp * 16;
  int r0 = rw0 + gq;
  int r1 = r0 + 8;
  int qp0 = pos0 + qt0 + r0;
  int qp1 = pos0 + qt0 + r1;

  // 1. Register-cached Q (qa[8][4]) pre-scaled by ATTN_SCALE * log2(e) (zero sh_q SMEM!)
  unsigned int qa[8][4];
  unsigned long long qoff0 = (r0 < q_cnt) ? ((((unsigned long long)b * T_MAX + (qt0 + r0)) * H + h) * HD) : 0ULL;
  unsigned long long qoff1 = (r1 < q_cnt) ? ((((unsigned long long)b * T_MAX + (qt0 + r1)) * H + h) * HD) : 0ULL;
  #pragma unroll
  for (int ks = 0; ks < 8; ks++) {{
    int c0 = ks * 16 + 2 * lt;
    int c8 = c0 + 8;
    if (r0 < q_cnt) {{
      {swa_q_load0}
      __half2 ha = __floats2half2_rn(clamp_f16(fa.x * ATTN_SCALE_L2), clamp_f16(fa.y * ATTN_SCALE_L2));
      __half2 hb = __floats2half2_rn(clamp_f16(fb.x * ATTN_SCALE_L2), clamp_f16(fb.y * ATTN_SCALE_L2));
      qa[ks][0] = *reinterpret_cast<const unsigned int*>(&ha);
      qa[ks][2] = *reinterpret_cast<const unsigned int*>(&hb);
    }} else {{
      qa[ks][0] = 0u;
      qa[ks][2] = 0u;
    }}
    if (r1 < q_cnt) {{
      {swa_q_load1}
      __half2 ha = __floats2half2_rn(clamp_f16(fa.x * ATTN_SCALE_L2), clamp_f16(fa.y * ATTN_SCALE_L2));
      __half2 hb = __floats2half2_rn(clamp_f16(fb.x * ATTN_SCALE_L2), clamp_f16(fb.y * ATTN_SCALE_L2));
      qa[ks][1] = *reinterpret_cast<const unsigned int*>(&ha);
      qa[ks][3] = *reinterpret_cast<const unsigned int*>(&hb);
    }} else {{
      qa[ks][1] = 0u;
      qa[ks][3] = 0u;
    }}
  }}

  __shared__ __align__(16) __half sh_k[32][136];
  __shared__ __align__(16) __half sh_v[32][136];
  __shared__ __align__(16) __half2 sh_rq[128][8];
  __shared__ __align__(16) __half2 sh_rb[160][8];

  // 2. Precompute clipped rel_q[qt0 .. qt0+127] scaled by log2(e) as __half2 and cache in registers
  float rc_lane = (lane < 16) ? rel_clip_w[h * 16 + lane] : 0.0f;
  for (int i = 0; i < 16; i++) {{
    int qr = warp * 16 + i;
    unsigned long long bt = (unsigned long long)b * T_MAX + (qt0 + qr);
    float v = (qr < q_cnt && lane < 16) ? ({rel_load} * rc_lane) : 0.0f;
    float ss = v * v;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    float sc = (REL_CLIP / fmaxf(sqrtf(ss), REL_CLIP)) * LOG2E;
    float sv = (qr < q_cnt) ? (v * sc) : 0.0f;
    float sv_hi = __shfl_xor_sync(0xffffffffu, sv, 1);
    if (lane < 16 && (lane & 1) == 0) sh_rq[qr][lane >> 1] = __floats2half2_rn(sv, sv_hi);
  }}
  __syncthreads();

  int kv_b = (B_SZ == 1) ? pos_buf[3] : ((pos_buf[3] == 2) ? pos_buf[4 + B_SZ + b] : b);
  const uint4* k_base = cache_kv_v + ((((unsigned long long)0 * KV_B + kv_b) * H_KV + hkv) * KV_LEN) * 16;
  const uint4* v_base = cache_kv_v + ((((unsigned long long)1 * KV_B + kv_b) * H_KV + hkv) * KV_LEN) * 16;

  float m0 = -1e30f, l0 = 0.0f;
  float m1 = -1e30f, l1 = 0.0f;
  float o[16][4];
  #pragma unroll
  for (int di = 0; di < 16; di++) o[di][0] = o[di][1] = o[di][2] = o[di][3] = 0.0f;

  int q_pos_min = pos0 + qt0;
  int q_pos_max = pos0 + qt0 + q_cnt - 1;
  int k_start = q_pos_min - WINDOW + 1;
  if (k_start < 0) k_start = 0;
  int k_max = q_pos_max + 1;

  for (int kb = k_start; kb < k_max; kb += 32) {{
    int k_cnt = k_max - kb;
    if (k_cnt > 32) k_cnt = 32;

    #pragma unroll
    for (int it = 0; it < 2; it++) {{
      int idx = it * 256 + tid;
      int kr = idx >> 4;
      int c8 = idx & 15;
      uint4 kv4 = make_uint4(0u, 0u, 0u, 0u);
      uint4 vv4 = make_uint4(0u, 0u, 0u, 0u);
      if (kr < k_cnt) {{
        int kp = kb + kr;
        int slot = KV_POW2 ? (kp & (KV_LEN - 1)) : (kp % KV_LEN);
        kv4 = k_base[(unsigned long long)slot * 16 + c8];
        vv4 = v_base[(unsigned long long)slot * 16 + c8];
      }}
      *reinterpret_cast<uint4*>(&sh_k[kr][c8 * 8]) = kv4;
      *reinterpret_cast<uint4*>(&sh_v[kr][c8 * 8]) = vv4;
    }}

    int d_base = q_pos_min - (kb + k_cnt - 1);
    if (d_base < 0) d_base = 0;
    int d_top = q_pos_max - kb;
    if (d_top >= 0 && d_base < EXTENT) {{
      int d_hi = (d_top < EXTENT) ? d_top : (EXTENT - 1);
      int n_rb = d_hi - d_base + 1;
      for (int idx = tid; idx < n_rb * 4; idx += 256) {{
        int dr = idx >> 2;
        int c4 = idx & 3;
        float4 f = *reinterpret_cast<const float4*>(rel_bias_w + (d_base + dr) * 16 + c4 * 4);
        sh_rb[dr][c4 * 2]     = __floats2half2_rn(f.x, f.y);
        sh_rb[dr][c4 * 2 + 1] = __floats2half2_rn(f.z, f.w);
      }}
    }}
    __syncthreads();

    float s[4][4];
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) s[ni][0] = s[ni][1] = s[ni][2] = s[ni][3] = 0.0f;
    #pragma unroll
    for (int ks = 0; ks < 8; ks++) {{
      #pragma unroll
      for (int ni = 0; ni < 4; ni++) {{
        unsigned int b0, b1;
        ldmatrix_x2(b0, b1, &sh_k[ni * 8 + (lane & 7)][ks * 16 + ((lane >> 3) & 1) * 8]);
        tc_mma_m16n8k16_f16(s[ni], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b0, b1);
      }}
    }}

    {{
      uint4 rq0_u0 = *reinterpret_cast<const uint4*>(&sh_rq[r0][0]);
      uint4 rq0_u1 = *reinterpret_cast<const uint4*>(&sh_rq[r0][4]);
      const __half2* rq0_a = reinterpret_cast<const __half2*>(&rq0_u0);
      const __half2* rq0_b = reinterpret_cast<const __half2*>(&rq0_u1);
      auto bias_h2 = [&](float val, int r, int qp, int kc, const __half2* rqa, const __half2* rqb) -> float {{
        int dist = qp - (kb + kc);
        if (r >= q_cnt || kc >= k_cnt || dist < 0 || dist >= WINDOW) return -1e30f;
        if (dist < EXTENT) {{
          const uint4* rbp = reinterpret_cast<const uint4*>(sh_rb[dist - d_base]);
          uint4 u0 = rbp[0], u1 = rbp[1];
          const __half2* b0 = reinterpret_cast<const __half2*>(&u0);
          const __half2* b1 = reinterpret_cast<const __half2*>(&u1);
          __half2 acc = __hmul2(rqa[0], b0[0]);
          acc = __hfma2(rqa[1], b0[1], acc);
          acc = __hfma2(rqa[2], b0[2], acc);
          acc = __hfma2(rqa[3], b0[3], acc);
          acc = __hfma2(rqb[0], b1[0], acc);
          acc = __hfma2(rqb[1], b1[1], acc);
          acc = __hfma2(rqb[2], b1[2], acc);
          acc = __hfma2(rqb[3], b1[3], acc);
          val += __half2float(acc.x) + __half2float(acc.y);
        }}
        return val;
      }};
      #pragma unroll
      for (int ni = 0; ni < 4; ni++) {{
        int kc0 = ni * 8 + 2 * lt;
        s[ni][0] = bias_h2(s[ni][0], r0, qp0, kc0,     rq0_a, rq0_b);
        s[ni][1] = bias_h2(s[ni][1], r0, qp0, kc0 + 1, rq0_a, rq0_b);
      }}
      uint4 rq1_u0 = *reinterpret_cast<const uint4*>(&sh_rq[r1][0]);
      uint4 rq1_u1 = *reinterpret_cast<const uint4*>(&sh_rq[r1][4]);
      const __half2* rq1_a = reinterpret_cast<const __half2*>(&rq1_u0);
      const __half2* rq1_b = reinterpret_cast<const __half2*>(&rq1_u1);
      #pragma unroll
      for (int ni = 0; ni < 4; ni++) {{
        int kc0 = ni * 8 + 2 * lt;
        s[ni][2] = bias_h2(s[ni][2], r1, qp1, kc0,     rq1_a, rq1_b);
        s[ni][3] = bias_h2(s[ni][3], r1, qp1, kc0 + 1, rq1_a, rq1_b);
      }}
    }}

    float rm0 = fmaxf(fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1])),
                      fmaxf(fmaxf(s[2][0], s[2][1]), fmaxf(s[3][0], s[3][1])));
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
    float rm1 = fmaxf(fmaxf(fmaxf(s[0][2], s[0][3]), fmaxf(s[1][2], s[1][3])),
                      fmaxf(fmaxf(s[2][2], s[2][3]), fmaxf(s[3][2], s[3][3])));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

    bool hk0 = (rm0 > -1e29f);
    bool hk1 = (rm1 > -1e29f);
    float m0_new = hk0 ? ((l0 > 0.0f) ? fmaxf(m0, rm0) : rm0) : m0;
    float m1_new = hk1 ? ((l1 > 0.0f) ? fmaxf(m1, rm1) : rm1) : m1;
    float alpha0 = (hk0 && l0 > 0.0f) ? exp2f(m0 - m0_new) : 1.0f;
    float alpha1 = (hk1 && l1 > 0.0f) ? exp2f(m1 - m1_new) : 1.0f;

    float rl0 = 0.0f, rl1 = 0.0f;
    unsigned int p0[4], p1[4];
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) {{
      float p00 = (hk0 && s[ni][0] > -1e29f) ? exp2f(s[ni][0] - m0_new) : 0.0f;
      float p01 = (hk0 && s[ni][1] > -1e29f) ? exp2f(s[ni][1] - m0_new) : 0.0f;
      float p10 = (hk1 && s[ni][2] > -1e29f) ? exp2f(s[ni][2] - m1_new) : 0.0f;
      float p11 = (hk1 && s[ni][3] > -1e29f) ? exp2f(s[ni][3] - m1_new) : 0.0f;
      rl0 += p00 + p01;
      rl1 += p10 + p11;
      __half2 h0 = __floats2half2_rn(p00, p01);
      __half2 h1 = __floats2half2_rn(p10, p11);
      p0[ni] = *reinterpret_cast<const unsigned int*>(&h0);
      p1[ni] = *reinterpret_cast<const unsigned int*>(&h1);
    }}
    rl0 += __shfl_xor_sync(0xffffffffu, rl0, 1);
    rl0 += __shfl_xor_sync(0xffffffffu, rl0, 2);
    rl1 += __shfl_xor_sync(0xffffffffu, rl1, 1);
    rl1 += __shfl_xor_sync(0xffffffffu, rl1, 2);
    l0 = l0 * alpha0 + rl0;
    l1 = l1 * alpha1 + rl1;
    m0 = m0_new;
    m1 = m1_new;

    #pragma unroll
    for (int di = 0; di < 16; di++) {{
      o[di][0] *= alpha0; o[di][1] *= alpha0;
      o[di][2] *= alpha1; o[di][3] *= alpha1;
    }}
    #pragma unroll
    for (int di = 0; di < 16; di++) {{
      unsigned int vb0, vb1, vb2, vb3;
      ldmatrix_x2_trans(vb0, vb1, &sh_v[lane & 15][di * 8]);
      ldmatrix_x2_trans(vb2, vb3, &sh_v[16 + (lane & 15)][di * 8]);
      tc_mma_m16n8k16_f16(o[di], p0[0], p1[0], p0[1], p1[1], vb0, vb1);
      tc_mma_m16n8k16_f16(o[di], p0[2], p1[2], p0[3], p1[3], vb2, vb3);
    }}
    if (kb + 32 < k_max) __syncthreads();
  }}

  // 4. Sink + Gate epilogue
  if (r0 < q_cnt) {{
    unsigned long long bt0 = (unsigned long long)b * T_MAX + (qt0 + r0);
    float sv0 = sink_in[bt0 * S_STRIDE + S_OFF + h] * LOG2E;
    float mf0 = (l0 > 0.0f) ? fmaxf(m0, sv0) : sv0;
    float sc0 = (l0 > 0.0f) ? exp2f(m0 - mf0) : 0.0f;
    float inv_l0 = sc0 / (l0 * sc0 + exp2f(sv0 - mf0));
    #pragma unroll
    for (int di = 0; di < 16; di++) {{
      int d0 = di * 8 + 2 * lt;
      {gate_load0}
      float v0 = (o[di][0] * inv_l0) / (1.0f + expf(-g0_v));
      float v1 = (o[di][1] * inv_l0) / (1.0f + expf(-g1_v));
      if constexpr (OUT_F16 == 1) {{
        *reinterpret_cast<__half2*>(&out[bt0 * (H * 128) + h * 128 + d0]) = __floats2half2_rn(clamp_f16(v0), clamp_f16(v1));
      }} else {{
        out[bt0 * (H * 128) + h * 128 + d0]     = v0;
        out[bt0 * (H * 128) + h * 128 + d0 + 1] = v1;
      }}
    }}
  }}
  if (r1 < q_cnt) {{
    unsigned long long bt1 = (unsigned long long)b * T_MAX + (qt0 + r1);
    float sv1 = sink_in[bt1 * S_STRIDE + S_OFF + h] * LOG2E;
    float mf1 = (l1 > 0.0f) ? fmaxf(m1, sv1) : sv1;
    float sc1 = (l1 > 0.0f) ? exp2f(m1 - mf1) : 0.0f;
    float inv_l1 = sc1 / (l1 * sc1 + exp2f(sv1 - mf1));
    #pragma unroll
    for (int di = 0; di < 16; di++) {{
      int d0 = di * 8 + 2 * lt;
      {gate_load1}
      float v0 = (o[di][2] * inv_l1) / (1.0f + expf(-g0_v));
      float v1 = (o[di][3] * inv_l1) / (1.0f + expf(-g1_v));
      if constexpr (OUT_F16 == 1) {{
        *reinterpret_cast<__half2*>(&out[bt1 * (H * 128) + h * 128 + d0]) = __floats2half2_rn(clamp_f16(v0), clamp_f16(v1));
      }} else {{
        out[bt1 * (H * 128) + h * 128 + d0]     = v0;
        out[bt1 * (H * 128) + h * 128 + d0 + 1] = v1;
      }}
    }}
  }}
}}
"""

_REL_FLASH_PREFILL_MXFP8_TC_BODY = """
{rg_hdr}extern "C" __global__ void __launch_bounds__(256, 2) {name}(
    {out_ct}* __restrict__ out,
    const {q_in_ct}* __restrict__ q_in,
    const uint4* __restrict__ cache_kv_u4,
    const {rg_ct}* __restrict__ rel_in,
    const float* __restrict__ rel_clip_w,
    const float* __restrict__ rel_bias_w,
    const float* __restrict__ sink_in,
    const {rg_ct}* __restrict__ gate_in,
    const int* __restrict__ pos_buf,
    const float* __restrict__ kv_scale) {{
  constexpr int B_SZ = {B};
  constexpr int KV_B = {kv_b};
  constexpr int T_MAX = {T_max};
  constexpr int H = {H};
  constexpr int H_KV = {H_kv};
  constexpr int GROUP = H / H_KV;
  constexpr int HD = 128;
  constexpr int KV_LEN = {kv_len};
  constexpr int EXTENT = {extent};
  constexpr int R_STRIDE = {r_stride};
  constexpr int R_OFF = {r_off};
  constexpr int S_STRIDE = {s_stride};
  constexpr int S_OFF = {s_off};
  constexpr int G_STRIDE = {g_stride};
  constexpr int G_OFF = {g_off};
  constexpr int OUT_F16 = {out_f16};
  constexpr float REL_CLIP = {rel_clip}f;
  constexpr float LOG_ALPHA = {log_alpha}f;
  constexpr float LOG_FLOOR = {log_floor}f;
  constexpr float LOG2E = 1.4426950408889634f;
  constexpr float ATTN_SCALE_L2 = 0.08838834764831845f * LOG2E;

  int hkv = blockIdx.y;
  int qt_rev = blockIdx.x / GROUP;
  int g = blockIdx.x % GROUP;
  int h = hkv * GROUP + g;
  int qt0 = (gridDim.x / GROUP - 1 - qt_rev) * 128;
  int b = blockIdx.z;

  int pos0 = pos_buf[0];
  int n_tok = pos_buf[1];
  if (n_tok > T_MAX) n_tok = T_MAX;
  if (qt0 >= n_tok) return;
  int q_cnt = n_tok - qt0;
  if (q_cnt > 128) q_cnt = 128;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int gq = lane >> 2;
  int lt = lane & 3;

  __shared__ __align__(16) unsigned char sh_q[128][144];
  __shared__ __align__(16) unsigned char sh_qsc[128][4];
  __shared__ __align__(16) unsigned char sh_k[64][144];
  __shared__ __align__(16) unsigned char sh_vt[128][80];
  __shared__ __align__(16) unsigned char sh_p[128][48];
  __shared__ __align__(16) unsigned char sh_psc[128];
  __shared__ __align__(16) float sh_ksc[64];
  __shared__ __align__(16) float sh_vsc[64];
  __shared__ __align__(16) __half2 sh_rq[128][8];

  // 1. Quantize Q[qt0..qt0+q_cnt-1] (128 x 128) scaled by ATTN_SCALE * log2(e) into MXFP8 sh_q + sh_qsc
  {{
    int grp = tid >> 3;   // 0..31 (32 groups of 8 threads)
    int l8 = tid & 7;     // 0..7 (4 floats per thread -> 32 floats/group)
    #pragma unroll
    for (int it = 0; it < 16; it++) {{
      int blk = it * 32 + grp;  // 0..511
      int qr = blk >> 2;        // 0..127
      int k32 = blk & 3;        // 0..3
      if (qr < q_cnt) {{
        unsigned long long qoff = (((unsigned long long)b * T_MAX + (qt0 + qr)) * H + h) * HD + k32 * 32 + l8 * 4;
        {mx_q_load4}
        float v0 = qv.x * ATTN_SCALE_L2, v1 = qv.y * ATTN_SCALE_L2;
        float v2 = qv.z * ATTN_SCALE_L2, v3 = qv.w * ATTN_SCALE_L2;
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        float s_req = amax * (1.0f / 448.0f);
        unsigned int ue;
        if (s_req <= 0.0f) {{
          ue = 127u;
        }} else {{
          unsigned int u = __float_as_uint(s_req);
          ue = ((u >> 23) & 0xFFu) + (((u & 0x7FFFFFu) != 0u) ? 1u : 0u);
          if (ue < 1u) ue = 1u;
          if (ue > 253u) ue = 253u;
        }}
        float inv = __uint_as_float((254u - ue) << 23);
        unsigned int q0 = static_cast<unsigned int>(__nv_cvt_float_to_fp8(v0 * inv, __NV_SATFINITE, __NV_E4M3));
        unsigned int q1 = static_cast<unsigned int>(__nv_cvt_float_to_fp8(v1 * inv, __NV_SATFINITE, __NV_E4M3));
        unsigned int q2 = static_cast<unsigned int>(__nv_cvt_float_to_fp8(v2 * inv, __NV_SATFINITE, __NV_E4M3));
        unsigned int q3 = static_cast<unsigned int>(__nv_cvt_float_to_fp8(v3 * inv, __NV_SATFINITE, __NV_E4M3));
        *reinterpret_cast<unsigned int*>(&sh_q[qr][k32 * 32 + l8 * 4]) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        if (l8 == 0) sh_qsc[qr][k32] = static_cast<unsigned char>(ue);
      }} else {{
        *reinterpret_cast<unsigned int*>(&sh_q[qr][k32 * 32 + l8 * 4]) = 0u;
        if (l8 == 0) sh_qsc[qr][k32] = 127u;
      }}
    }}
  }}

  // 2. Precompute clipped rel_q[qt0 .. qt0+127] scaled by log2(e) as __half2 and cache in registers
  float rc_lane = (lane < 16) ? rel_clip_w[h * 16 + lane] : 0.0f;
  for (int i = 0; i < 16; i++) {{
    int qr = warp * 16 + i;
    int q_pos = pos0 + qt0 + qr;
    float ls = 1.0f + LOG_ALPHA * logf(fmaxf(float(q_pos + 1) / LOG_FLOOR, 1.0f));
    unsigned long long bt = (unsigned long long)b * T_MAX + (qt0 + qr);
    float v = (qr < q_cnt && lane < 16) ? ({rel_load} * rc_lane) : 0.0f;
    float ss = v * v;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    float sc = (REL_CLIP / fmaxf(sqrtf(ss), REL_CLIP)) * ls * LOG2E;
    float sv = (qr < q_cnt) ? (v * sc) : 0.0f;
    float sv_hi = __shfl_xor_sync(0xffffffffu, sv, 1);
    if (lane < 16 && (lane & 1) == 0) sh_rq[qr][lane >> 1] = __floats2half2_rn(sv, sv_hi);
  }}
  __syncthreads();

  int rw0 = warp * 16;
  int r0 = rw0 + gq;
  int r1 = r0 + 8;
  int qp0 = pos0 + qt0 + r0;
  int qp1 = pos0 + qt0 + r1;

  int kv_b = (B_SZ == 1) ? pos_buf[3] : ((pos_buf[3] == 2) ? pos_buf[4 + B_SZ + b] : b);
  const uint4* k_u4 = cache_kv_u4 + ((((unsigned long long)0 * KV_B + kv_b) * H_KV + hkv) * KV_LEN) * 8;
  const uint4* v_u4 = cache_kv_u4 + ((((unsigned long long)1 * KV_B + kv_b) * H_KV + hkv) * KV_LEN) * 8;
  const float* k_sc_base = kv_scale + (((unsigned long long)0 * KV_B + kv_b) * H_KV + hkv) * KV_LEN;
  const float* v_sc_base = kv_scale + (((unsigned long long)1 * KV_B + kv_b) * H_KV + hkv) * KV_LEN;

  float m0 = -1e30f, l0 = 0.0f;
  float m1 = -1e30f, l1 = 0.0f;
  float o[16][4];
  #pragma unroll
  for (int di = 0; di < 16; di++) o[di][0] = o[di][1] = o[di][2] = o[di][3] = 0.0f;

  int q_pos_min = pos0 + qt0;
  int q_pos_max = pos0 + qt0 + q_cnt - 1;
  int k_max = q_pos_max + 1;

  int c16 = tid & 7;
  int q4 = (lane >> 3) & 3;

  for (int kb = 0; kb < k_max; kb += 64) {{
    int k_cnt = k_max - kb;
    if (k_cnt > 64) k_cnt = 64;

    // 3a. Load K (64x128 B) + vectorized non-divergent 4x4 __byte_perm V transpose into sh_vt[128][80]
    if (tid < 64) {{
      if (tid < k_cnt) {{
        int kp = kb + tid;
        sh_ksc[tid] = k_sc_base[kp];
        sh_vsc[tid] = v_sc_base[kp];
      }} else {{
        sh_ksc[tid] = 0.0f;
        sh_vsc[tid] = 0.0f;
      }}
    }}
    #pragma unroll
    for (int it = 0; it < 2; it++) {{
      int kr = it * 32 + (tid >> 3);
      uint4 kv = (kr < k_cnt) ? k_u4[(unsigned long long)(kb + kr) * 8 + c16] : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&sh_k[kr][c16 * 16]) = kv;
      uint4 vv = (kr < k_cnt) ? v_u4[(unsigned long long)(kb + kr) * 8 + c16] : make_uint4(0u, 0u, 0u, 0u);
      unsigned int w0 = (q4 == 0) ? vv.x : ((q4 == 1) ? vv.y : ((q4 == 2) ? vv.z : vv.w));
      unsigned int s1 = (q4 == 0) ? vv.y : ((q4 == 1) ? vv.x : ((q4 == 2) ? vv.w : vv.z));
      unsigned int s2 = (q4 == 0) ? vv.z : ((q4 == 1) ? vv.w : ((q4 == 2) ? vv.x : vv.y));
      unsigned int s3 = (q4 == 0) ? vv.w : ((q4 == 1) ? vv.z : ((q4 == 2) ? vv.y : vv.x));
      unsigned int p1 = __shfl_xor_sync(0xffffffffu, s1, 8);
      unsigned int p2 = __shfl_xor_sync(0xffffffffu, s2, 16);
      unsigned int p3 = __shfl_xor_sync(0xffffffffu, s3, 24);
      unsigned int r0v = (q4 == 0) ? w0 : ((q4 == 1) ? p1 : ((q4 == 2) ? p2 : p3));
      unsigned int r1v = (q4 == 0) ? p1 : ((q4 == 1) ? w0 : ((q4 == 2) ? p3 : p2));
      unsigned int r2v = (q4 == 0) ? p2 : ((q4 == 1) ? p3 : ((q4 == 2) ? w0 : p1));
      unsigned int r3v = (q4 == 0) ? p3 : ((q4 == 1) ? p2 : ((q4 == 2) ? p1 : w0));
      unsigned int p01_lo = __byte_perm(r0v, r1v, 0x5140u);
      unsigned int p23_lo = __byte_perm(r2v, r3v, 0x5140u);
      unsigned int p01_hi = __byte_perm(r0v, r1v, 0x7362u);
      unsigned int p23_hi = __byte_perm(r2v, r3v, 0x7362u);
      int d_base = c16 * 16 + q4 * 4;
      int kr_base = (kr & ~3);
      *reinterpret_cast<unsigned int*>(&sh_vt[d_base + 0][kr_base]) = __byte_perm(p01_lo, p23_lo, 0x5410u);
      *reinterpret_cast<unsigned int*>(&sh_vt[d_base + 1][kr_base]) = __byte_perm(p01_lo, p23_lo, 0x7632u);
      *reinterpret_cast<unsigned int*>(&sh_vt[d_base + 2][kr_base]) = __byte_perm(p01_hi, p23_hi, 0x5410u);
      *reinterpret_cast<unsigned int*>(&sh_vt[d_base + 3][kr_base]) = __byte_perm(p01_hi, p23_hi, 0x7632u);
    }}

    // 3b. Interior fast-path check (rel_bias_w read directly from L1 cache on rare boundary tiles -> saves 6 KB SMEM for 2 CTAs/SM!)
    bool is_interior = (k_cnt == 64) && (kb + 63 < q_pos_min) && (q_pos_min - (kb + 63) >= EXTENT);
    __syncthreads();

    // 3c. S = Q @ K^T via Blackwell mma_mxfp8 (4 k32 steps x 8 n8 tiles = 64 K-cols)
    float s[8][4];
    #pragma unroll
    for (int ni = 0; ni < 8; ni++) s[ni][0] = s[ni][1] = s[ni][2] = s[ni][3] = 0.0f;

    #pragma unroll
    for (int k32 = 0; k32 < 4; k32++) {{
      unsigned int a0, a1, a2, a3;
      mxfp8_ldmatrix_x4(a0, a1, a2, a3, &sh_q[rw0 + (lane & 15)][k32 * 32 + ((lane >> 4) * 16)]);
      unsigned int sfa = (lane & 1) ? sh_qsc[rw0 + gq + 8][k32] : sh_qsc[rw0 + gq][k32];
      #pragma unroll
      for (int ni = 0; ni < 8; ni++) {{
        unsigned int b0, b1;
        mxfp8_ldmatrix_x2(b0, b1, &sh_k[ni * 8 + (lane & 7)][k32 * 32 + (((lane >> 3) & 1) * 16)]);
        tc_mma_m16n8k32_mxfp8(s[ni], a0, a1, a2, a3, b0, b1, sfa, 127u);
      }}
    }}

    // Scale S columns by per-token K scale
    #pragma unroll
    for (int ni = 0; ni < 8; ni++) {{
      int kc0 = ni * 8 + 2 * lt;
      float ks0 = sh_ksc[kc0];
      float ks1 = sh_ksc[kc0 + 1];
      s[ni][0] *= ks0; s[ni][1] *= ks1;
      s[ni][2] *= ks0; s[ni][3] *= ks1;
    }}

    // 3d. Inline rel_bias + causal mask (skipped on interior far tiles -> 96%+ of tiles at long ctx)
    if (is_interior) {{
      if (r0 >= q_cnt) {{
        #pragma unroll
        for (int ni = 0; ni < 8; ni++) {{ s[ni][0] = -1e30f; s[ni][1] = -1e30f; }}
      }}
      if (r1 >= q_cnt) {{
        #pragma unroll
        for (int ni = 0; ni < 8; ni++) {{ s[ni][2] = -1e30f; s[ni][3] = -1e30f; }}
      }}
    }} else {{
      auto apply_bias_mask = [&](float val, int r, int qp, int kc) -> float {{
        int dist = qp - (kb + kc);
        if (r >= q_cnt || kc >= k_cnt || dist < 0) return -1e30f;
        if (dist < EXTENT) {{
          const __half2* rqp = sh_rq[r];
          const float4* rb = reinterpret_cast<const float4*>(rel_bias_w + dist * 16);
          float4 b0 = rb[0], b1 = rb[1], b2 = rb[2], b3 = rb[3];
          __half2 h0 = rqp[0], h1 = rqp[1], h2 = rqp[2], h3 = rqp[3];
          __half2 h4 = rqp[4], h5 = rqp[5], h6 = rqp[6], h7 = rqp[7];
          float bsum = fmaf(__half2float(h0.x), b0.x, fmaf(__half2float(h0.y), b0.y, fmaf(__half2float(h1.x), b0.z, __half2float(h1.y) * b0.w)));
          bsum = fmaf(__half2float(h2.x), b1.x, fmaf(__half2float(h2.y), b1.y, fmaf(__half2float(h3.x), b1.z, fmaf(__half2float(h3.y), b1.w, bsum))));
          bsum = fmaf(__half2float(h4.x), b2.x, fmaf(__half2float(h4.y), b2.y, fmaf(__half2float(h5.x), b2.z, fmaf(__half2float(h5.y), b2.w, bsum))));
          bsum = fmaf(__half2float(h6.x), b3.x, fmaf(__half2float(h6.y), b3.y, fmaf(__half2float(h7.x), b3.z, fmaf(__half2float(h7.y), b3.w, bsum))));
          val += bsum;
        }}
        return val;
      }};
      #pragma unroll
      for (int ni = 0; ni < 8; ni++) {{
        int kc0 = ni * 8 + 2 * lt;
        s[ni][0] = apply_bias_mask(s[ni][0], r0, qp0, kc0);
        s[ni][1] = apply_bias_mask(s[ni][1], r0, qp0, kc0 + 1);
        s[ni][2] = apply_bias_mask(s[ni][2], r1, qp1, kc0);
        s[ni][3] = apply_bias_mask(s[ni][3], r1, qp1, kc0 + 1);
      }}
    }}

    // 3e. Online softmax with hk0/hk1 guards across 64 K-cols (single O rescale per 64 K-tokens!)
    float rm0 = -1e30f, rm1 = -1e30f;
    #pragma unroll
    for (int ni = 0; ni < 8; ni++) {{
      rm0 = fmaxf(rm0, fmaxf(s[ni][0], s[ni][1]));
      rm1 = fmaxf(rm1, fmaxf(s[ni][2], s[ni][3]));
    }}
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

    bool hk0 = (rm0 > -1e29f);
    bool hk1 = (rm1 > -1e29f);
    float m0_new = hk0 ? ((l0 > 0.0f) ? fmaxf(m0, rm0) : rm0) : m0;
    float m1_new = hk1 ? ((l1 > 0.0f) ? fmaxf(m1, rm1) : rm1) : m1;
    float alpha0 = (hk0 && l0 > 0.0f) ? exp2f(m0 - m0_new) : 1.0f;
    float alpha1 = (hk1 && l1 > 0.0f) ? exp2f(m1 - m1_new) : 1.0f;

    #pragma unroll
    for (int di = 0; di < 16; di++) {{
      o[di][0] *= alpha0; o[di][1] *= alpha0;
      o[di][2] *= alpha1; o[di][3] *= alpha1;
    }}

    // 3f+3g. Quantize P*v_sc & accumulate O += P @ V sequentially in two 32-wide halves (reuses sh_p[128][48] -> 49.2 KB SMEM = 2 CTAs/SM!)
    float rl0 = 0.0f, rl1 = 0.0f;
    auto compute_ue = [](float amax) -> unsigned int {{
      float sr = amax * (1.0f / 448.0f);
      if (sr <= 0.0f) return 127u;
      unsigned int u = __float_as_uint(sr);
      unsigned int ue = ((u >> 23) & 0xFFu) + (((u & 0x7FFFFFu) != 0u) ? 1u : 0u);
      if (ue < 1u) ue = 1u;
      if (ue > 253u) ue = 253u;
      return ue;
    }};
    #pragma unroll
    for (int half = 0; half < 2; half++) {{
      float pa0 = 0.0f, pa1 = 0.0f;
      #pragma unroll
      for (int ni = 0; ni < 4; ni++) {{
        int n = half * 4 + ni;
        int kc0 = n * 8 + 2 * lt;
        float vs0 = sh_vsc[kc0];
        float vs1 = sh_vsc[kc0 + 1];
        float p00 = (hk0 && s[n][0] > -1e29f) ? exp2f(s[n][0] - m0_new) : 0.0f;
        float p01 = (hk0 && s[n][1] > -1e29f) ? exp2f(s[n][1] - m0_new) : 0.0f;
        float p10 = (hk1 && s[n][2] > -1e29f) ? exp2f(s[n][2] - m1_new) : 0.0f;
        float p11 = (hk1 && s[n][3] > -1e29f) ? exp2f(s[n][3] - m1_new) : 0.0f;
        rl0 += p00 + p01;
        rl1 += p10 + p11;
        s[n][0] = p00 * vs0; s[n][1] = p01 * vs1;
        s[n][2] = p10 * vs0; s[n][3] = p11 * vs1;
        pa0 = fmaxf(pa0, fmaxf(fabsf(s[n][0]), fabsf(s[n][1])));
        pa1 = fmaxf(pa1, fmaxf(fabsf(s[n][2]), fabsf(s[n][3])));
      }}
      pa0 = fmaxf(pa0, __shfl_xor_sync(0xffffffffu, pa0, 1));
      pa0 = fmaxf(pa0, __shfl_xor_sync(0xffffffffu, pa0, 2));
      pa1 = fmaxf(pa1, __shfl_xor_sync(0xffffffffu, pa1, 1));
      pa1 = fmaxf(pa1, __shfl_xor_sync(0xffffffffu, pa1, 2));
      unsigned int ue0 = compute_ue(pa0);
      unsigned int ue1 = compute_ue(pa1);
      float inv0 = __uint_as_float((254u - ue0) << 23);
      float inv1 = __uint_as_float((254u - ue1) << 23);
      #pragma unroll
      for (int ni = 0; ni < 4; ni++) {{
        int n = half * 4 + ni;
        int kc0 = ni * 8 + 2 * lt;
        unsigned short q0 = static_cast<unsigned short>(__nv_cvt_float_to_fp8(s[n][0] * inv0, __NV_SATFINITE, __NV_E4M3))
                          | (static_cast<unsigned short>(__nv_cvt_float_to_fp8(s[n][1] * inv0, __NV_SATFINITE, __NV_E4M3)) << 8);
        unsigned short q1 = static_cast<unsigned short>(__nv_cvt_float_to_fp8(s[n][2] * inv1, __NV_SATFINITE, __NV_E4M3))
                          | (static_cast<unsigned short>(__nv_cvt_float_to_fp8(s[n][3] * inv1, __NV_SATFINITE, __NV_E4M3)) << 8);
        *reinterpret_cast<unsigned short*>(&sh_p[r0][kc0]) = q0;
        *reinterpret_cast<unsigned short*>(&sh_p[r1][kc0]) = q1;
      }}
      if (lt == 0) {{
        sh_psc[r0] = static_cast<unsigned char>(ue0);
        sh_psc[r1] = static_cast<unsigned char>(ue1);
      }}
      __syncwarp();
      unsigned int pa_0, pa_1, pa_2, pa_3;
      mxfp8_ldmatrix_x4(pa_0, pa_1, pa_2, pa_3, &sh_p[rw0 + (lane & 15)][(lane >> 4) * 16]);
      unsigned int sfa_p = (lane & 1) ? sh_psc[rw0 + gq + 8] : sh_psc[rw0 + gq];
      #pragma unroll
      for (int di = 0; di < 16; di++) {{
        unsigned int b0, b1;
        mxfp8_ldmatrix_x2(b0, b1, &sh_vt[di * 8 + (lane & 7)][half * 32 + ((lane >> 3) & 1) * 16]);
        tc_mma_m16n8k32_mxfp8(o[di], pa_0, pa_1, pa_2, pa_3, b0, b1, sfa_p, 127u);
      }}
    }}
    rl0 += __shfl_xor_sync(0xffffffffu, rl0, 1);
    rl0 += __shfl_xor_sync(0xffffffffu, rl0, 2);
    rl1 += __shfl_xor_sync(0xffffffffu, rl1, 1);
    rl1 += __shfl_xor_sync(0xffffffffu, rl1, 2);
    l0 = l0 * alpha0 + rl0;
    l1 = l1 * alpha1 + rl1;
    m0 = m0_new;
    m1 = m1_new;
    if (kb + 64 < k_max) __syncthreads();
  }}

  // 4. Sink + Gate epilogue (scores & m0/m1 in log2 units)
  if (r0 < q_cnt) {{
    unsigned long long bt0 = (unsigned long long)b * T_MAX + (qt0 + r0);
    float sv0 = sink_in[bt0 * S_STRIDE + S_OFF + h] * LOG2E;
    float mf0 = (l0 > 0.0f) ? fmaxf(m0, sv0) : sv0;
    float sc0 = (l0 > 0.0f) ? exp2f(m0 - mf0) : 0.0f;
    float inv_l0 = sc0 / (l0 * sc0 + exp2f(sv0 - mf0));
    #pragma unroll
    for (int di = 0; di < 16; di++) {{
      int d0 = di * 8 + 2 * lt;
      {gate_load0}
      float v0 = (o[di][0] * inv_l0) / (1.0f + expf(-g0_v));
      float v1 = (o[di][1] * inv_l0) / (1.0f + expf(-g1_v));
      if constexpr (OUT_F16 == 1) {{
        *reinterpret_cast<__half2*>(&out[bt0 * (H * 128) + h * 128 + d0]) = __floats2half2_rn(mxfp8_clamp_f16(v0), mxfp8_clamp_f16(v1));
      }} else {{
        out[bt0 * (H * 128) + h * 128 + d0]     = v0;
        out[bt0 * (H * 128) + h * 128 + d0 + 1] = v1;
      }}
    }}
  }}
  if (r1 < q_cnt) {{
    unsigned long long bt1 = (unsigned long long)b * T_MAX + (qt0 + r1);
    float sv1 = sink_in[bt1 * S_STRIDE + S_OFF + h] * LOG2E;
    float mf1 = (l1 > 0.0f) ? fmaxf(m1, sv1) : sv1;
    float sc1 = (l1 > 0.0f) ? exp2f(m1 - mf1) : 0.0f;
    float inv_l1 = sc1 / (l1 * sc1 + exp2f(sv1 - mf1));
    #pragma unroll
    for (int di = 0; di < 16; di++) {{
      int d0 = di * 8 + 2 * lt;
      {gate_load1}
      float v0 = (o[di][2] * inv_l1) / (1.0f + expf(-g0_v));
      float v1 = (o[di][3] * inv_l1) / (1.0f + expf(-g1_v));
      if constexpr (OUT_F16 == 1) {{
        *reinterpret_cast<__half2*>(&out[bt1 * (H * 128) + h * 128 + d0]) = __floats2half2_rn(mxfp8_clamp_f16(v0), mxfp8_clamp_f16(v1));
      }} else {{
        out[bt1 * (H * 128) + h * 128 + d0]     = v0;
        out[bt1 * (H * 128) + h * 128 + d0 + 1] = v1;
      }}
    }}
  }}
}}
"""


def cuda_rel_flash_attn(q_in:Tensor, cache_kv:Tensor, rel_in:Tensor, rel_clip_f32:Tensor, rel_bias_f32:Tensor,
                        sink_in:Tensor|None, gate_in:Tensor, pos_buf:Tensor,
                        B:int, T_max:int, H:int, H_kv:int, kv_len:int, window:int, extent:int,
                        rel_clip:float, log_alpha:float, log_floor:float,
                        r_stride:int, r_off:int, g_stride:int, g_off:int,
                        s_stride:int|None=None, s_off:int=0,
                        sink_w:Tensor|None=None, sink_dt:DType|None=None,
                        sink_x:Tensor|None=None, sink_x_stride:int=1, sink_I:int=0,
                        out_dtype:DType=dtypes.float32,
                        kv_scale:Tensor|None=None) -> Tensor:
  dev = q_in.device
  assert isinstance(dev, str) and extent <= 1024 and H % H_kv == 0 and (H // H_kv) <= 8
  ss = H if s_stride is None else s_stride
  BT = B * T_max

  _sc_after = getattr(cache_kv, "_kv_scale_after", None)
  kv_sc_use = _sc_after if _sc_after is not None else kv_scale
  kv_fp8 = kv_sc_use is not None
  fp8_header = "#include <cuda_fp8.h>" if kv_fp8 else ""
  kvsc_param = ",\n    const float* __restrict__ kv_scale" if kv_fp8 else ""
  fp8_sfx = "_fp8" if kv_fp8 else ""
  extra_kvsc: list[Tensor] = [kv_sc_use] if kv_fp8 and kv_sc_use is not None else []

  kv_b_dim = int(cache_kv.shape[1])
  kvb_sfx = f"_kvb{kv_b_dim}" if kv_b_dim != B else ""
  kv_vec_ct = "uint2" if kv_fp8 else "uint4"
  if kv_fp8:
    pf_kv_base_decl = (
      "const uint2* k_base = cache_kv_v + ((((unsigned long long)0 * KV_B + kv_b) * H_KV + hkv) * KV_LEN) * 16;\n"
      "  const uint2* v_base = cache_kv_v + ((((unsigned long long)1 * KV_B + kv_b) * H_KV + hkv) * KV_LEN) * 16;\n"
      "  const float* k_sc_base = kv_scale + (((unsigned long long)0 * KV_B + kv_b) * H_KV + hkv) * KV_LEN;\n"
      "  const float* v_sc_base = kv_scale + (((unsigned long long)1 * KV_B + kv_b) * H_KV + hkv) * KV_LEN;"
    )
    def _pf_fp8_load(dst_v:str, base_v:str, sc_v:str) -> str:
      return (
        f"uint2 _pk = {base_v}[(unsigned long long)slot * 16 + c8];\n"
        f"        __half2 _hsc = __float2half2_rn({sc_v}[slot]);\n"
        f"        const __nv_fp8x2_storage_t* _p = reinterpret_cast<const __nv_fp8x2_storage_t*>(&_pk);\n"
        f"        __half2_raw _r0 = __nv_cvt_fp8x2_to_halfraw2(_p[0], __NV_E4M3);\n"
        f"        __half2_raw _r1 = __nv_cvt_fp8x2_to_halfraw2(_p[1], __NV_E4M3);\n"
        f"        __half2_raw _r2 = __nv_cvt_fp8x2_to_halfraw2(_p[2], __NV_E4M3);\n"
        f"        __half2_raw _r3 = __nv_cvt_fp8x2_to_halfraw2(_p[3], __NV_E4M3);\n"
        f"        __half2 _h0 = __hmul2(*reinterpret_cast<__half2*>(&_r0), _hsc);\n"
        f"        __half2 _h1 = __hmul2(*reinterpret_cast<__half2*>(&_r1), _hsc);\n"
        f"        __half2 _h2 = __hmul2(*reinterpret_cast<__half2*>(&_r2), _hsc);\n"
        f"        __half2 _h3 = __hmul2(*reinterpret_cast<__half2*>(&_r3), _hsc);\n"
        f"        {dst_v} = make_uint4(*reinterpret_cast<unsigned int*>(&_h0), *reinterpret_cast<unsigned int*>(&_h1),\n"
        f"                             *reinterpret_cast<unsigned int*>(&_h2), *reinterpret_cast<unsigned int*>(&_h3));"
      )
    pf_k_load = _pf_fp8_load("kv4", "k_base", "k_sc_base")
    pf_v_load = _pf_fp8_load("vv4", "v_base", "v_sc_base")
  else:
    pf_kv_base_decl = (
      "const uint4* k_base = cache_kv_v + ((((unsigned long long)0 * KV_B + kv_b) * H_KV + hkv) * KV_LEN) * 16;\n"
      "  const uint4* v_base = cache_kv_v + ((((unsigned long long)1 * KV_B + kv_b) * H_KV + hkv) * KV_LEN) * 16;"
    )
    pf_k_load = "kv4 = k_base[(unsigned long long)slot * 16 + c8];"
    pf_v_load = "vv4 = v_base[(unsigned long long)slot * 16 + c8];"

  # Prefill FP16/MXFP8 Tensor Core tiled path (B == 1, T_max > 16; verify T_max <= 16 uses multi-slot split-K path below)
  if B == 1 and T_max > 16 and sink_in is not None:
    out_f16 = int(out_dtype == dtypes.half)
    out_ct = "__half" if out_f16 else "float"
    use_pf_mx = (T_max >= 128 and kv_fp8 and window == 0 and _supports_hw_fp4(dev) and bool(getenv("CUDA_PF_MXFP8", 1)))
    use_pf_swa = (not use_pf_mx and T_max >= 128 and not kv_fp8 and window > 0)
    if use_pf_mx or use_pf_swa:
      q_f16 = int(q_in.dtype == dtypes.half)
      rg_bf16 = int(rel_in.dtype == dtypes.bfloat16 and gate_in.dtype == dtypes.bfloat16 and sink_in is not rel_in)
      q_c = _as_contig(q_in, dtypes.half if q_f16 else dtypes.float32)
      rel_c = _as_contig(rel_in, dtypes.bfloat16 if rg_bf16 else dtypes.float32)
      gate_c = rel_c if gate_in is rel_in else _as_contig(gate_in, dtypes.bfloat16 if rg_bf16 else dtypes.float32)
      sink_c = rel_c if (sink_in is rel_in and not rg_bf16) else _as_contig(sink_in, dtypes.float32)
      q_in_ct = "__half" if q_f16 else "float"
      rg_hdr = "#include <cuda_bf16.h>\n" if rg_bf16 else ""
      rg_ct = "__nv_bfloat16" if rg_bf16 else "float"
      rel_load = "__bfloat162float(rel_in[bt * R_STRIDE + R_OFF + h * 16 + lane])" if rg_bf16 else "rel_in[bt * R_STRIDE + R_OFF + h * 16 + lane]"
      if rg_bf16:
        gate_load0 = ("__nv_bfloat162 _g0 = *reinterpret_cast<const __nv_bfloat162*>(gate_in + bt0 * G_STRIDE + G_OFF + h * 128 + d0);\n"
                      "      float2 _gf0 = __bfloat1622float2(_g0); float g0_v = _gf0.x, g1_v = _gf0.y;")
        gate_load1 = ("__nv_bfloat162 _g1 = *reinterpret_cast<const __nv_bfloat162*>(gate_in + bt1 * G_STRIDE + G_OFF + h * 128 + d0);\n"
                      "      float2 _gf1 = __bfloat1622float2(_g1); float g0_v = _gf1.x, g1_v = _gf1.y;")
      else:
        gate_load0 = ("float g0_v = gate_in[bt0 * G_STRIDE + G_OFF + h * 128 + d0];\n"
                      "      float g1_v = gate_in[bt0 * G_STRIDE + G_OFF + h * 128 + d0 + 1];")
        gate_load1 = ("float g0_v = gate_in[bt1 * G_STRIDE + G_OFF + h * 128 + d0];\n"
                      "      float g1_v = gate_in[bt1 * G_STRIDE + G_OFF + h * 128 + d0 + 1];")
      in_sfx = ("_qf16" if q_f16 else "") + ("_rgbf16" if rg_bf16 else "")
      if use_pf_mx:
        mx_q_load4 = ("uint2 _qh = *reinterpret_cast<const uint2*>(q_in + qoff);\n"
                      "        const __half2* _qp = reinterpret_cast<const __half2*>(&_qh);\n"
                      "        float2 _qa = __half22float2(_qp[0]), _qb = __half22float2(_qp[1]);\n"
                      "        float4 qv = make_float4(_qa.x, _qa.y, _qb.x, _qb.y);"
                      if q_f16 else "float4 qv = *reinterpret_cast<const float4*>(q_in + qoff);")
        name_pf = f"cuda_rel_flash_pf_mxfp8_q128_tc_{B}_{T_max}_{H}_{H_kv}_{kv_len}_{extent}_{r_stride}_{r_off}_{ss}_{s_off}_{g_stride}_{g_off}_{out_f16}{kvb_sfx}{in_sfx}"
        src_pf = _MXFP8_TC_MMA_HELPER + _REL_FLASH_PREFILL_MXFP8_TC_BODY.format(
          rg_hdr=rg_hdr, q_in_ct=q_in_ct, rg_ct=rg_ct, mx_q_load4=mx_q_load4, rel_load=rel_load,
          gate_load0=gate_load0, gate_load1=gate_load1, out_ct=out_ct, out_f16=out_f16,
          name=name_pf, B=B, kv_b=kv_b_dim, T_max=T_max, H=H, H_kv=H_kv, kv_len=kv_len, extent=extent,
          r_stride=r_stride, r_off=r_off, s_stride=ss, s_off=s_off, g_stride=g_stride, g_off=g_off,
          rel_clip=repr(float(rel_clip)), log_alpha=repr(float(log_alpha)), log_floor=repr(float(log_floor)))
        lib_pf = _compile_cuda_fp4(dev, name_pf, src_pf)
        g1 = ceildiv(T_max, 128)
        est_k = min(kv_len, 512)
        est_pf = Estimates(ops=BT * H * est_k * 256, mem=B * g1 * H * est_k * 264 + BT * H * (768 if out_f16 else 1024))
        out = Tensor.empty((B, T_max, H * 128), dtype=(dtypes.half if out_f16 else dtypes.float32), device=dev)
        def fxn_pf_mx(*uops:UOp) -> UOp:
          lidx = UOp.special(256, "lidx0")
          gidx0 = UOp.special(g1 * (H // H_kv), "gidx0")
          gidx1 = UOp.special(H_kv, "gidx1")
          gidx2 = UOp.special(B, "gidx2")
          sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, gidx2, arg=KernelInfo(name=name_pf, estimates=est_pf))
          return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src_pf), UOp(Ops.BINARY, arg=lib_pf)))
        return out.custom_kernel(q_c, cache_kv, rel_c, rel_clip_f32, rel_bias_f32, sink_c, gate_c, pos_buf, *extra_kvsc, fxn=fxn_pf_mx)[0]
      if q_f16:
        swa_q_load0 = ("float2 fa = __half22float2(*reinterpret_cast<const __half2*>(q_in + qoff0 + c0));\n"
                       "      float2 fb = __half22float2(*reinterpret_cast<const __half2*>(q_in + qoff0 + c8));")
        swa_q_load1 = ("float2 fa = __half22float2(*reinterpret_cast<const __half2*>(q_in + qoff1 + c0));\n"
                       "      float2 fb = __half22float2(*reinterpret_cast<const __half2*>(q_in + qoff1 + c8));")
      else:
        swa_q_load0 = ("float2 fa = *reinterpret_cast<const float2*>(q_in + qoff0 + c0);\n"
                       "      float2 fb = *reinterpret_cast<const float2*>(q_in + qoff0 + c8);")
        swa_q_load1 = ("float2 fa = *reinterpret_cast<const float2*>(q_in + qoff1 + c0);\n"
                       "      float2 fb = *reinterpret_cast<const float2*>(q_in + qoff1 + c8);")
      name_pf = f"cuda_rel_flash_pf_swa_q128_tc_{B}_{T_max}_{H}_{H_kv}_{kv_len}_{window}_{extent}_{r_stride}_{r_off}_{ss}_{s_off}_{g_stride}_{g_off}_{out_f16}{kvb_sfx}{in_sfx}"
      src_pf = _FP16_TC_MMA_HELPER + _REL_FLASH_PREFILL_SWA_Q128_TC_BODY.format(
        rg_hdr=rg_hdr, q_in_ct=q_in_ct, rg_ct=rg_ct, swa_q_load0=swa_q_load0, swa_q_load1=swa_q_load1,
        rel_load=rel_load, gate_load0=gate_load0, gate_load1=gate_load1, out_ct=out_ct, out_f16=out_f16,
        name=name_pf, B=B, kv_b=kv_b_dim, T_max=T_max, H=H, H_kv=H_kv, kv_len=kv_len, window=window, extent=extent,
        r_stride=r_stride, r_off=r_off, s_stride=ss, s_off=s_off, g_stride=g_stride, g_off=g_off,
        rel_clip=repr(float(rel_clip)))
      lib_pf = _compile_cuda(dev, name_pf, src_pf)
      g1 = ceildiv(T_max, 128)
      est_k = min(kv_len, window)
      est_pf = Estimates(ops=BT * H * est_k * 256, mem=B * g1 * H * est_k * 512 + BT * H * (768 if out_f16 else 1024))
      out = Tensor.empty((B, T_max, H * 128), dtype=(dtypes.half if out_f16 else dtypes.float32), device=dev)
      def fxn_pf_swa(*uops:UOp) -> UOp:
        lidx = UOp.special(256, "lidx0")
        gidx0 = UOp.special(g1 * (H // H_kv), "gidx0")
        gidx1 = UOp.special(H_kv, "gidx1")
        gidx2 = UOp.special(B, "gidx2")
        sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, gidx2, arg=KernelInfo(name=name_pf, estimates=est_pf))
        return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src_pf), UOp(Ops.BINARY, arg=lib_pf)))
      return out.custom_kernel(q_c, cache_kv, rel_c, rel_clip_f32, rel_bias_f32, sink_c, gate_c, pos_buf, fxn=fxn_pf_swa)[0]
    rel_c = _as_contig(rel_in, dtypes.float32)
    gate_c = rel_c if gate_in is rel_in else _as_contig(gate_in, dtypes.float32)
    sink_c = rel_c if sink_in is rel_in else _as_contig(sink_in, dtypes.float32)
    q_c = _as_contig(q_in, dtypes.float32)
    name_pf = f"cuda_rel_flash_pf_tc_{B}_{T_max}_{H}_{H_kv}_{kv_len}_{window}_{extent}_{r_stride}_{r_off}_{ss}_{s_off}_{g_stride}_{g_off}_{out_f16}{kvb_sfx}{fp8_sfx}"
    src_pf = _FP16_TC_MMA_HELPER + _REL_FLASH_PREFILL_TC_BODY.format(
      fp8_header=fp8_header, kv_vec_ct=kv_vec_ct, kvsc_param=kvsc_param,
      pf_kv_base_decl=pf_kv_base_decl, pf_k_load=pf_k_load, pf_v_load=pf_v_load,
      out_ct=out_ct, out_f16=out_f16,
      name=name_pf, B=B, kv_b=kv_b_dim, T_max=T_max, H=H, H_kv=H_kv, kv_len=kv_len, window=window, extent=extent,
      r_stride=r_stride, r_off=r_off, s_stride=ss, s_off=s_off, g_stride=g_stride, g_off=g_off,
      rel_clip=repr(float(rel_clip)), log_alpha=repr(float(log_alpha)), log_floor=repr(float(log_floor)))
    lib_pf = _compile_cuda(dev, name_pf, src_pf)
    g1 = ceildiv(T_max, 64)
    est_k = min(kv_len, window if window > 0 else 512)
    est_pf = Estimates(ops=BT * H * est_k * 256, mem=B * g1 * H * est_k * (264 if kv_fp8 else 512) + BT * H * (768 if out_f16 else 1024))
    out = Tensor.empty((B, T_max, H * 128), dtype=(dtypes.half if out_f16 else dtypes.float32), device=dev)
    def fxn_pf(*uops:UOp) -> UOp:
      lidx = UOp.special(128, "lidx0")
      gidx0 = UOp.special(g1 * (H // H_kv), "gidx0")
      gidx1 = UOp.special(H_kv, "gidx1")
      gidx2 = UOp.special(B, "gidx2")
      sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, gidx2, arg=KernelInfo(name=name_pf, estimates=est_pf))
      return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src_pf), UOp(Ops.BINARY, arg=lib_pf)))
    return out.custom_kernel(q_c, cache_kv, rel_c, rel_clip_f32, rel_bias_f32, sink_c, gate_c, pos_buf, *extra_kvsc, fxn=fxn_pf)[0]
  rel_c = _as_contig(rel_in, dtypes.float32)
  gate_c = rel_c if gate_in is rel_in else _as_contig(gate_in, dtypes.float32)

  use_ver_qbatch = (2 <= T_max <= 16)
  ver_threads = 128
  if use_ver_qbatch:
    use_ver_fp8_cpasync = (window == 0 and kv_fp8 and _supports_hw_fp4(dev) and bool(getenv("VER_ATTN_FP8_CPASYNC", 1)))
    if window == 0:
      if use_ver_fp8_cpasync:
        s_b1 = getenv("VER_ATTN_S_B1", 18)
        s_b2 = getenv("VER_ATTN_S_B2", 9)
        s_b4 = getenv("VER_ATTN_S_B4", 9)
        s_b8 = getenv("VER_ATTN_S_B8", 3)
        S = s_b1 if B == 1 else (s_b2 if B == 2 else (s_b4 if B == 4 else (6 if B == 3 else s_b8)))
      else:
        S = 18 if B == 1 else (9 if B in (2, 4) else (6 if B == 3 else 3))
    else:
      S = 16 if B == 1 else 8
    m_warps = ceildiv(T_max * (H // H_kv), 16)
    ver_threads = m_warps * 32
    if use_ver_fp8_cpasync:
      name_sp = f"cuda_rel_flash_ver_split_fp8cpa_{B}_{T_max}_{H}_{H_kv}_{S}_{kv_len}_{extent}_{r_stride}_{r_off}{kvb_sfx}"
      src_sp = _FP16_TC_MMA_HELPER + _REL_FLASH_VERIFY_FP8_CPASYNC_SPLIT_BODY.format(
        name=name_sp, B=B, kv_b=kv_b_dim, T_max=T_max, m_warps=m_warps, threads=ver_threads, H=H, H_kv=H_kv, S=S,
        kv_len=kv_len, extent=extent, r_stride=r_stride, r_off=r_off,
        rel_clip=repr(float(rel_clip)), log_alpha=repr(float(log_alpha)), log_floor=repr(float(log_floor)))
      lib_sp = _compile_cuda_fp4(dev, name_sp, src_sp)
    else:
      if kv_fp8:
        ver_sc_base_decl = (
          "const float* k_sc_base = kv_scale + (((unsigned long long)0 * KV_B + kv_b) * H_KV + hkv) * KV_LEN;\n"
          "  const float* v_sc_base = kv_scale + (((unsigned long long)1 * KV_B + kv_b) * H_KV + hkv) * KV_LEN;"
        )
        ver_fp8_dequant = (
          "__half2 _hsc = __float2half2_rn(sc_base[slot]);\n"
          "            const __nv_fp8x2_storage_t* _p = reinterpret_cast<const __nv_fp8x2_storage_t*>(&raw);\n"
          "            __half2_raw _r0 = __nv_cvt_fp8x2_to_halfraw2(_p[0], __NV_E4M3);\n"
          "            __half2_raw _r1 = __nv_cvt_fp8x2_to_halfraw2(_p[1], __NV_E4M3);\n"
          "            __half2_raw _r2 = __nv_cvt_fp8x2_to_halfraw2(_p[2], __NV_E4M3);\n"
          "            __half2_raw _r3 = __nv_cvt_fp8x2_to_halfraw2(_p[3], __NV_E4M3);\n"
          "            __half2_raw _r4 = __nv_cvt_fp8x2_to_halfraw2(_p[4], __NV_E4M3);\n"
          "            __half2_raw _r5 = __nv_cvt_fp8x2_to_halfraw2(_p[5], __NV_E4M3);\n"
          "            __half2_raw _r6 = __nv_cvt_fp8x2_to_halfraw2(_p[6], __NV_E4M3);\n"
          "            __half2_raw _r7 = __nv_cvt_fp8x2_to_halfraw2(_p[7], __NV_E4M3);\n"
          "            __half2 _h0 = __hmul2(*reinterpret_cast<__half2*>(&_r0), _hsc);\n"
          "            __half2 _h1 = __hmul2(*reinterpret_cast<__half2*>(&_r1), _hsc);\n"
          "            __half2 _h2 = __hmul2(*reinterpret_cast<__half2*>(&_r2), _hsc);\n"
          "            __half2 _h3 = __hmul2(*reinterpret_cast<__half2*>(&_r3), _hsc);\n"
          "            __half2 _h4 = __hmul2(*reinterpret_cast<__half2*>(&_r4), _hsc);\n"
          "            __half2 _h5 = __hmul2(*reinterpret_cast<__half2*>(&_r5), _hsc);\n"
          "            __half2 _h6 = __hmul2(*reinterpret_cast<__half2*>(&_r6), _hsc);\n"
          "            __half2 _h7 = __hmul2(*reinterpret_cast<__half2*>(&_r7), _hsc);\n"
          "            lo4 = make_uint4(*reinterpret_cast<unsigned int*>(&_h0), *reinterpret_cast<unsigned int*>(&_h1),\n"
          "                             *reinterpret_cast<unsigned int*>(&_h2), *reinterpret_cast<unsigned int*>(&_h3));\n"
          "            hi4 = make_uint4(*reinterpret_cast<unsigned int*>(&_h4), *reinterpret_cast<unsigned int*>(&_h5),\n"
          "                             *reinterpret_cast<unsigned int*>(&_h6), *reinterpret_cast<unsigned int*>(&_h7));"
        )
      else:
        ver_sc_base_decl = "const float* k_sc_base = nullptr; const float* v_sc_base = nullptr;"
        ver_fp8_dequant = ""
      name_sp = f"cuda_rel_flash_ver_split_tc_{B}_{T_max}_{H}_{H_kv}_{S}_{kv_len}_{window}_{extent}_{r_stride}_{r_off}{kvb_sfx}{fp8_sfx}"
      src_sp = _FP16_TC_MMA_HELPER + _REL_FLASH_VERIFY_TC_SPLIT_BODY.format(
        fp8_header=fp8_header, kvsc_param=kvsc_param,
        kv_fp8=int(kv_fp8), ver_sc_base_decl=ver_sc_base_decl, ver_fp8_dequant=ver_fp8_dequant,
        name=name_sp, B=B, kv_b=kv_b_dim, T_max=T_max, m_warps=m_warps, threads=ver_threads, H=H, H_kv=H_kv, S=S,
        kv_len=kv_len, window=window, extent=extent, r_stride=r_stride, r_off=r_off,
        rel_clip=repr(float(rel_clip)), log_alpha=repr(float(log_alpha)), log_floor=repr(float(log_floor)))
      lib_sp = _compile_cuda(dev, name_sp, src_sp)
    est_k = min(kv_len, window if window > 0 else 512)
    est_sp = Estimates(ops=BT * H * est_k * 256, mem=B * H_kv * est_k * (264 if kv_fp8 else 512) + BT * H * S * 520)
  else:
    S = 16 if T_max == 1 else 1
    kv_ct = "unsigned char" if kv_fp8 else "__half"
    if kv_fp8:
      kv_base_decl = (
        "const unsigned int* k_base = reinterpret_cast<const unsigned int*>(cache_kv + ((((unsigned long long)0 * KV_B + kv_b) * H_KV + hkv) * KV_LEN) * HD);\n"
        "  const unsigned int* v_base = reinterpret_cast<const unsigned int*>(cache_kv + ((((unsigned long long)1 * KV_B + kv_b) * H_KV + hkv) * KV_LEN) * HD);\n"
        "  const float* k_sc_base = kv_scale + (((unsigned long long)0 * KV_B + kv_b) * H_KV + hkv) * KV_LEN;\n"
        "  const float* v_sc_base = kv_scale + (((unsigned long long)1 * KV_B + kv_b) * H_KV + hkv) * KV_LEN;"
      )
      k_load_stmt = (
        "unsigned int ku = k_base[(unsigned long long)slot * 32 + lane];\n"
        "    float ksc = k_sc_base[slot];\n"
        "    const __nv_fp8x2_e4m3* kfp = reinterpret_cast<const __nv_fp8x2_e4m3*>(&ku);\n"
        "    float2 k0 = static_cast<float2>(kfp[0]); k0.x *= ksc; k0.y *= ksc;\n"
        "    float2 k1 = static_cast<float2>(kfp[1]); k1.x *= ksc; k1.y *= ksc;"
      )
      v_load_stmt = (
        "unsigned int vu = v_base[(unsigned long long)slot * 32 + lane];\n"
        "    float vsc = v_sc_base[slot];\n"
        "    const __nv_fp8x2_e4m3* vfp = reinterpret_cast<const __nv_fp8x2_e4m3*>(&vu);\n"
        "    float2 v0 = static_cast<float2>(vfp[0]); v0.x *= vsc; v0.y *= vsc;\n"
        "    float2 v1 = static_cast<float2>(vfp[1]); v1.x *= vsc; v1.y *= vsc;"
      )
    else:
      kv_base_decl = (
        "const uint2* k_base = reinterpret_cast<const uint2*>(cache_kv + ((((unsigned long long)0 * KV_B + kv_b) * H_KV + hkv) * KV_LEN) * HD);\n"
        "  const uint2* v_base = reinterpret_cast<const uint2*>(cache_kv + ((((unsigned long long)1 * KV_B + kv_b) * H_KV + hkv) * KV_LEN) * HD);"
      )
      k_load_stmt = (
        "uint2 kv_raw = k_base[(unsigned long long)slot * 32 + lane];\n"
        "    const __half2* kh = reinterpret_cast<const __half2*>(&kv_raw);\n"
        "    float2 k0 = __half22float2(kh[0]);\n"
        "    float2 k1 = __half22float2(kh[1]);"
      )
      v_load_stmt = (
        "uint2 vv_raw = v_base[(unsigned long long)slot * 32 + lane];\n"
        "    const __half2* vh = reinterpret_cast<const __half2*>(&vv_raw);\n"
        "    float2 v0 = __half22float2(vh[0]);\n"
        "    float2 v1 = __half22float2(vh[1]);"
      )
    name_sp = f"cuda_rel_flash_split_{B}_{T_max}_{H}_{H_kv}_{S}_{kv_len}_{window}_{extent}_{r_stride}_{r_off}{kvb_sfx}{fp8_sfx}"
    src_sp = _REL_FLASH_SPLIT_SRC_TMPL.format(
      fp8_header=fp8_header, kv_ct=kv_ct, kvsc_param=kvsc_param,
      kv_base_decl=kv_base_decl, k_load_stmt=k_load_stmt, v_load_stmt=v_load_stmt,
      name=name_sp, B=B, kv_b=kv_b_dim, T_max=T_max, H=H, H_kv=H_kv, S=S, kv_len=kv_len, window=window, extent=extent,
      r_stride=r_stride, r_off=r_off,
      rel_clip=repr(float(rel_clip)), log_alpha=repr(float(log_alpha)), log_floor=repr(float(log_floor)))
    lib_sp = _compile_cuda(dev, name_sp, src_sp)
    est_k = min(kv_len, window if window > 0 else 512)
    est_sp = Estimates(ops=BT * H * est_k * 256, mem=BT * (H_kv * est_k * (264 if kv_fp8 else 512) + H * S * 520))

  fused_sink = sink_w is not None and sink_dt is not None and sink_x is not None and sink_I > 0
  if fused_sink:
    assert sink_w is not None and sink_dt is not None and sink_x is not None and sink_I % 8 == 0
    s_hdr, s_tag, s_vec2, s_to_f2 = _half_traits(sink_dt)
    name_mg = f"cuda_rel_flash_merge_fs_{s_tag}_{T_max}_{H}_{S}_{sink_I}_{sink_x_stride}_{g_stride}_{g_off}"
    sink_params = "const uint4* __restrict__ sink_w,\n    const float* __restrict__ sink_x,"
    sink_compute = (
      f"  __shared__ float sh_sk[4];\n"
      f"  const uint4* sw = sink_w + (unsigned long long)h * (SINK_I / 8);\n"
      f"  const float4* sx4 = reinterpret_cast<const float4*>(sink_x + (unsigned long long)bt * SINK_X_STRIDE * SINK_I);\n"
      f"  float sk_acc = 0.0f;\n"
      f"  for (int j = tid; j < SINK_I / 8; j += 128) {{\n"
      f"    uint4 w4 = sw[j];\n"
      f"    const {s_vec2}* vp = reinterpret_cast<const {s_vec2}*>(&w4);\n"
      f"    float2 f0 = {s_to_f2}(vp[0]), f1 = {s_to_f2}(vp[1]), f2 = {s_to_f2}(vp[2]), f3 = {s_to_f2}(vp[3]);\n"
      f"    float4 xa = sx4[j * 2 + 0], xb = sx4[j * 2 + 1];\n"
      f"    sk_acc = fmaf(f0.x, xa.x, sk_acc); sk_acc = fmaf(f0.y, xa.y, sk_acc);\n"
      f"    sk_acc = fmaf(f1.x, xa.z, sk_acc); sk_acc = fmaf(f1.y, xa.w, sk_acc);\n"
      f"    sk_acc = fmaf(f2.x, xb.x, sk_acc); sk_acc = fmaf(f2.y, xb.y, sk_acc);\n"
      f"    sk_acc = fmaf(f3.x, xb.z, sk_acc); sk_acc = fmaf(f3.y, xb.w, sk_acc);\n"
      f"  }}\n"
      f"  #pragma unroll\n"
      f"  for (int off = 16; off > 0; off >>= 1) sk_acc += __shfl_down_sync(0xffffffffu, sk_acc, off);\n"
      f"  if ((tid & 31) == 0) sh_sk[tid >> 5] = sk_acc;"
    )
    sink_expr = "(sh_sk[0] + sh_sk[1] + sh_sk[2] + sh_sk[3])"
    est_mg = Estimates(ops=BT * H * (128 * (S * 3 + 4) + sink_I * 2), mem=BT * H * (S * 520 + 1024) + H * sink_I * 2)
  else:
    assert sink_in is not None
    s_hdr = ""
    name_mg = f"cuda_rel_flash_merge_{T_max}_{H}_{S}_{ss}_{s_off}_{g_stride}_{g_off}"
    sink_params = "const float* __restrict__ sink_in,"
    sink_compute = ""
    sink_expr = "sink_in[(unsigned long long)bt * S_STRIDE + S_OFF + h]"
    est_mg = Estimates(ops=BT * H * 128 * (S * 3 + 4), mem=BT * H * (S * 520 + 1024))

  src_mg = _REL_FLASH_MERGE_SRC_TMPL.format(
    sink_header=s_hdr, name=name_mg, T_max=T_max, H=H, S=S, s_stride=ss, s_off=s_off, g_stride=g_stride, g_off=g_off,
    sink_i=sink_I, sink_x_stride=sink_x_stride, sink_params=sink_params, sink_compute=sink_compute, sink_expr=sink_expr)
  lib_mg = _compile_cuda(dev, name_mg, src_mg)

  partial = Tensor.empty((BT, H, S, 130), dtype=dtypes.float32, device=dev)

  def fxn_sp(*uops:UOp) -> UOp:
    lidx = UOp.special(ver_threads if use_ver_qbatch else 128, "lidx0")
    gidx0 = UOp.special(H_kv, "gidx0")
    gidx1 = UOp.special(S, "gidx1")
    gidx2 = UOp.special(B if use_ver_qbatch else BT, "gidx2")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, gidx2, arg=KernelInfo(name=name_sp, estimates=est_sp))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src_sp), UOp(Ops.BINARY, arg=lib_sp)))

  partial_out = partial.custom_kernel(q_in, cache_kv, rel_c, rel_clip_f32, rel_bias_f32, pos_buf, *extra_kvsc, fxn=fxn_sp)[0]

  out = Tensor.empty((B, T_max, H * 128), dtype=dtypes.float32, device=dev)
  def fxn_mg(*uops:UOp) -> UOp:
    lidx = UOp.special(128, "lidx0")
    gidx0 = UOp.special(H, "gidx0")
    gidx1 = UOp.special(BT, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name_mg, estimates=est_mg))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src_mg), UOp(Ops.BINARY, arg=lib_mg)))

  if fused_sink:
    assert sink_w is not None and sink_x is not None
    sx_c = _as_contig(sink_x, dtypes.float32)
    return out.custom_kernel(partial_out, sink_w, sx_c, gate_c, pos_buf, fxn=fxn_mg)[0]
  assert sink_in is not None
  sink_c = rel_c if sink_in is rel_in else _as_contig(sink_in, dtypes.float32)
  return out.custom_kernel(partial_out, sink_c, gate_c, pos_buf, fxn=fxn_mg)[0]

_H2D_RING: list = [None] * 256
_H2D_POS: int = 0

def _keep_h2d(arr) -> None:
  global _H2D_POS
  _H2D_RING[_H2D_POS] = arr
  _H2D_POS = (_H2D_POS + 1) & 255

def cuda_write_i32_buf(buf_tensor:Tensor, vals:tuple[int, ...]) -> None:
  from tinygrad.runtime.autogen import cuda
  from tinygrad.runtime.ops_cuda import check
  dev = Device[buf_tensor.device]
  check(cuda.cuCtxSetCurrent(dev.context))
  arr = (ctypes.c_int32 * len(vals))(*vals)
  _keep_h2d(arr)
  check(cuda.cuMemcpyHtoDAsync_v2(buf_tensor.uop.buffer._buf, ctypes.addressof(arr), len(vals) * 4, dev.streams[0]))

class CUDAGraphRunner:
  """Captures a static zero-variable TinyJit decode step on CUDA stream 0 and replays via single cuGraphLaunch."""
  def __init__(self, device:str, B:int, pos_buf:Tensor|None=None):
    from tinygrad.runtime.autogen import cuda
    self.device, self.B = device, B
    self.dev = Device[device]
    self.stream = self.dev.streams[0]
    pos_n = max(16, 4 + 2 * B)
    self.tok_buf = Tensor.zeros(B, 1, dtype=dtypes.int32, device=device).realize()
    self.pos_buf = pos_buf if pos_buf is not None else Tensor.zeros(pos_n, dtype=dtypes.int32, device=device).realize()
    self.temp_buf = Tensor.zeros(B, dtype=dtypes.float32, device=device).realize()
    self.out_buf = Tensor.zeros(B, 1, dtype=dtypes.int32, device=device).realize()
    self.gexec: cuda.CUgraphExec | None = None
    self.warmup_calls = 0
    self.step_global_mem = 0
    self.step_mem_used = 0
    self.rng_step = 0
    self._h_tok = (ctypes.c_int32 * B)()
    self._h_pos = (ctypes.c_int32 * pos_n)()
    self._h_temp = (ctypes.c_float * B)()
    self._h_out = (ctypes.c_int32 * B)()

  def _upload(self, tok_vals:list[int], pos:int|list[int], temp:float|list[float], slot_id:int=0, slot_ids:list[int]|None=None):
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check
    check(cuda.cuCtxSetCurrent(self.dev.context))
    for i, v in enumerate(tok_vals): self._h_tok[i] = int(v)
    if isinstance(pos, int):
      self._h_pos[0], self._h_pos[1], self._h_pos[2], self._h_pos[3] = int(pos), 1, self.rng_step, int(slot_id)
      pos_nbytes = 16
    elif slot_ids is not None:
      assert len(pos) == self.B and len(slot_ids) == self.B and int(self.pos_buf.numel()) >= 4 + 2 * self.B
      self._h_pos[0], self._h_pos[1], self._h_pos[2], self._h_pos[3] = 0, 1, self.rng_step, 2
      for i, p in enumerate(pos): self._h_pos[4 + i] = int(p)
      for i, s in enumerate(slot_ids): self._h_pos[4 + self.B + i] = int(s)
      pos_nbytes = (4 + 2 * self.B) * 4
    else:
      assert len(pos) == self.B and int(self.pos_buf.numel()) >= 4 + self.B
      self._h_pos[0], self._h_pos[1], self._h_pos[2], self._h_pos[3] = 0, 1, self.rng_step, 1
      for i, p in enumerate(pos): self._h_pos[4 + i] = int(p)
      pos_nbytes = (4 + self.B) * 4
    if isinstance(temp, (int, float)):
      tf = float(temp)
      for i in range(self.B): self._h_temp[i] = tf
    else:
      for i, tv in enumerate(temp): self._h_temp[i] = float(tv)
    self.rng_step = (self.rng_step + 1) & 0x7fffffff
    check(cuda.cuMemcpyHtoDAsync_v2(self.tok_buf.uop.buffer._buf, ctypes.addressof(self._h_tok), self.B * 4, self.stream))
    check(cuda.cuMemcpyHtoDAsync_v2(self.pos_buf.uop.buffer._buf, ctypes.addressof(self._h_pos), pos_nbytes, self.stream))
    check(cuda.cuMemcpyHtoDAsync_v2(self.temp_buf.uop.buffer._buf, ctypes.addressof(self._h_temp), self.B * 4, self.stream))

  def run(self, jit_fn, tok_vals:list[int], pos:int|list[int], temp:float|list[float], slot_id:int=0, slot_ids:list[int]|None=None) -> list[int]:
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check
    from tinygrad.helpers import GlobalCounters
    self._upload(tok_vals, pos, temp, slot_id=slot_id, slot_ids=slot_ids)
    if self.gexec is None:
      if self.warmup_calls < 2:
        gm_before = GlobalCounters.global_mem
        jit_fn(self.tok_buf, self.temp_buf, self.pos_buf, self.out_buf)
        self.dev.synchronize()
        self.warmup_calls += 1
        if self.warmup_calls == 2:
          self.step_global_mem = GlobalCounters.global_mem - gm_before
          self.step_mem_used = GlobalCounters.mem_used
      else:
        # Capture CUDA Graph on stream 0, preserve timeline, strip MEM_OP nodes with edge reconnection!
        self.dev.synchronize()
        check(cuda.cuCtxSetCurrent(self.dev.context))
        tl_view = self.dev.timeline.host.view(fmt='B')
        saved_tl = bytes(tl_view[:16])
        graph = cuda.CUgraph()
        gexec = cuda.CUgraphExec()
        check(cuda.cuStreamBeginCapture_v2(self.stream, cuda.CU_STREAM_CAPTURE_MODE_RELAXED))
        jit_fn(self.tok_buf, self.temp_buf, self.pos_buf, self.out_buf)
        check(cuda.cuStreamEndCapture(self.stream, ctypes.byref(graph)))
        for idx_b, bv in enumerate(saved_tl): tl_view[idx_b] = bv

        num = ctypes.c_size_t(0)
        check(cuda.cuGraphGetNodes(graph, None, ctypes.byref(num)))
        nodes = (cuda.CUgraphNode * num.value)()
        check(cuda.cuGraphGetNodes(graph, nodes, ctypes.byref(num)))
        keep_types = (cuda.CU_GRAPH_NODE_TYPE_KERNEL, cuda.CU_GRAPH_NODE_TYPE_MEMCPY, cuda.CU_GRAPH_NODE_TYPE_MEMSET)
        for i in range(num.value):
          nt = cuda.CUgraphNodeType()
          check(cuda.cuGraphNodeGetType(nodes[i], ctypes.byref(nt)))
          if nt.value not in keep_types:
            n_in, n_out = ctypes.c_size_t(0), ctypes.c_size_t(0)
            check(cuda.cuGraphNodeGetDependencies(nodes[i], None, ctypes.byref(n_in)))
            check(cuda.cuGraphNodeGetDependentNodes(nodes[i], None, ctypes.byref(n_out)))
            if n_in.value > 0 and n_out.value > 0:
              in_arr = (cuda.CUgraphNode * n_in.value)()
              out_arr = (cuda.CUgraphNode * n_out.value)()
              check(cuda.cuGraphNodeGetDependencies(nodes[i], in_arr, ctypes.byref(n_in)))
              check(cuda.cuGraphNodeGetDependentNodes(nodes[i], out_arr, ctypes.byref(n_out)))
              pairs_from = (cuda.CUgraphNode * (n_in.value * n_out.value))()
              pairs_to = (cuda.CUgraphNode * (n_in.value * n_out.value))()
              p_idx = 0
              for a in range(n_in.value):
                for b in range(n_out.value):
                  pairs_from[p_idx] = in_arr[a]
                  pairs_to[p_idx] = out_arr[b]
                  p_idx += 1
              check(cuda.cuGraphAddDependencies(graph, pairs_from, pairs_to, p_idx))
            check(cuda.cuGraphDestroyNode(nodes[i]))
        check(cuda.cuGraphInstantiate_v2(ctypes.byref(gexec), graph, None, None, 0))
        self.gexec = gexec
        check(cuda.cuGraphLaunch(self.gexec, self.stream))
        GlobalCounters.global_mem += self.step_global_mem
        GlobalCounters.mem_used = max(GlobalCounters.mem_used, self.step_mem_used)
    else:
      check(cuda.cuGraphLaunch(self.gexec, self.stream))
      GlobalCounters.global_mem += self.step_global_mem
      GlobalCounters.mem_used = max(GlobalCounters.mem_used, self.step_mem_used)

    check(cuda.cuMemcpyDtoHAsync_v2(ctypes.addressof(self._h_out), self.out_buf.uop.buffer._buf, self.B * 4, self.stream))
    check(cuda.cuStreamSynchronize(self.stream))
    return [int(self._h_out[i]) for i in range(self.B)]

_SAMPLE_LOGITS_SRC_TMPL = """
__device__ __forceinline__ float hash_u01(unsigned int seed, unsigned int idx) {{
  unsigned int x = seed * 747796405u + idx * 2891336453u + 1u;
  x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
  x = (x >> 22u) ^ x;
  return fmaxf(float(x & 0x00ffffffu) * (1.0f / 16777216.0f), 1e-7f);
}}

__device__ __forceinline__ unsigned long long sm_kmix(unsigned long long x) {{
  x ^= x >> 30;
  x *= 0xBF58476D1CE4E5B9ull;
  x ^= x >> 27;
  x *= 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}}

__device__ __forceinline__ float sm_race_u(unsigned long long seed, unsigned int pos, unsigned int id) {{
  unsigned long long x = sm_kmix(seed + 0x9E3779B97F4A7C15ull);
  x = sm_kmix(x ^ ((unsigned long long)pos * 0xD1B54A32D192ED03ull));
  x = sm_kmix(x ^ (unsigned long long)id);
  float u = (float((unsigned int)(x >> 40)) + 0.5f) * (1.0f / 16777216.0f);
  return fminf(u, __uint_as_float(0x3F7FFFFFu));
}}

extern "C" __global__ void __launch_bounds__(256) {name}(
    int* __restrict__ out_tok,
    const float* __restrict__ logits,
    const float* __restrict__ temp_buf,
    const int* __restrict__ pos_buf{seed_param}) {{
  constexpr int B_SZ = {B};
  constexpr int T_SZ = {T};
  constexpr int V_PAD = {v_pad};
  constexpr int V = {v_real};
  constexpr float CAP = {cap}f;
  constexpr int PER_ROW_TEMP = {per_row_temp};
  constexpr int HAS_SEED = {has_seed};
  constexpr int USE_LAST_POS = {use_last_pos};
  int row_idx = blockIdx.x;
  int b = row_idx / T_SZ;
  int t = row_idx % T_SZ;
  int tid = threadIdx.x;
  int lane = tid & 31;
  int warp = tid >> 5;
  int p0 = (B_SZ > 1 && pos_buf[3] != 0) ? pos_buf[4 + b] : pos_buf[0];
  if (!USE_LAST_POS && p0 < 0) {{
    if (tid == 0) out_tok[row_idx] = 0;
    return;
  }}
  float temp = PER_ROW_TEMP ? temp_buf[b] : temp_buf[0];
  float inv_t = (temp > 1e-6f) ? (1.0f / temp) : 0.0f;
  unsigned int step_pos = USE_LAST_POS ? (unsigned int)(pos_buf[0] + pos_buf[1]) : (unsigned int)(p0 + t + 1);
  {seed_load}
  const float* row = logits + (unsigned long long)row_idx * V_PAD;

  float best_v = -1e38f;
  int best_i = 0;
  for (int i = tid; i < V; i += 256) {{
    float v = row[i];
    if (CAP > 0.0f) v = CAP * tanhf(v / CAP);
    if (inv_t > 0.0f) {{
      {gumbel_expr}
    }}
    if (v > best_v || (v == best_v && i < best_i)) {{ best_v = v; best_i = i; }}
  }}

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {{
    float ov = __shfl_down_sync(0xffffffffu, best_v, off);
    int oi = __shfl_down_sync(0xffffffffu, best_i, off);
    if (ov > best_v || (ov == best_v && oi < best_i)) {{ best_v = ov; best_i = oi; }}
  }}
  __shared__ float sh_v[8];
  __shared__ int sh_i[8];
  if (lane == 0) {{ sh_v[warp] = best_v; sh_i[warp] = best_i; }}
  __syncthreads();
  if (tid == 0) {{
    float bv = sh_v[0];
    int bi = sh_i[0];
    for (int w = 1; w < 8; w++) {{
      if (sh_v[w] > bv || (sh_v[w] == bv && sh_i[w] < bi)) {{ bv = sh_v[w]; bi = sh_i[w]; }}
    }}
    out_tok[row_idx] = bi;
  }}
}}
"""

def cuda_sample_logits(logits:Tensor, temp_buf:Tensor, pos_buf:Tensor, vocab_size:int, logit_softcap:float,
                       out_buf:Tensor|None=None, seed_buf:Tensor|None=None, use_last_pos:bool=False) -> Tensor:
  if logits.ndim == 3:
    B, T, v_pad = int(logits.shape[0]), int(logits.shape[1]), int(logits.shape[2])
  else:
    B, T, v_pad = int(logits.shape[0]), 1, int(logits.shape[-1])
  dev = logits.device
  assert isinstance(dev, str)
  per_row_temp = int(int(temp_buf.numel()) >= B and B > 1)
  has_seed = int(seed_buf is not None)
  ulp = int(use_last_pos)
  sfx = f"_b{B}_t{T}_prt{per_row_temp}_s{has_seed}_lp{ulp}" if (T > 1 or per_row_temp or has_seed or ulp or B > 1) else ""
  name = f"cuda_sample_logits_{v_pad}_{vocab_size}_{int(logit_softcap * 10)}{sfx}"
  seed_param = ",\n    const int* __restrict__ seed_buf" if has_seed else ""
  if has_seed:
    seed_load = ("int slot_s = (B_SZ == 1) ? pos_buf[3] : ((pos_buf[3] == 2) ? pos_buf[4 + B_SZ + b] : b);\n"
                 "  unsigned long long kseed = ((unsigned long long)(unsigned int)seed_buf[slot_s * 2 + 1] << 32) | (unsigned long long)(unsigned int)seed_buf[slot_s * 2 + 0];")
    gumbel_expr = "float u = sm_race_u(kseed, step_pos, (unsigned int)i);\n      v = v * inv_t - logf(-logf(u));"
  else:
    seed_load = "unsigned int seed = (unsigned int)(pos_buf[2] * 1315423911u + b * 2654435761u + 17u);"
    gumbel_expr = "float u = hash_u01(seed, (unsigned int)i);\n      v = v / temp - logf(-logf(u));"
  src = _SAMPLE_LOGITS_SRC_TMPL.format(
    name=name, B=B, T=T, v_pad=v_pad, v_real=vocab_size, cap=repr(float(logit_softcap)),
    per_row_temp=per_row_temp, has_seed=has_seed, use_last_pos=ulp,
    seed_param=seed_param, seed_load=seed_load, gumbel_expr=gumbel_expr)
  lib = _compile_cuda(dev, name, src)
  est = Estimates(ops=B * T * vocab_size * 4, mem=B * T * vocab_size * 4)
  lg_c = _as_contig(logits, dtypes.float32)
  tp_c = _as_contig(temp_buf, dtypes.float32)
  out = out_buf if out_buf is not None else Tensor.empty((B, T), dtype=dtypes.int32, device=dev)
  extra: list[Tensor] = [seed_buf] if has_seed and seed_buf is not None else []

  def fxn(*uops:UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(B * T, "gidx0")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(lg_c, tp_c, pos_buf, *extra, fxn=fxn)[0]


_VERIFY_REJECT_SAMPLE_TMPL = """
__device__ __forceinline__ unsigned long long vr_kmix(unsigned long long x) {{
  x ^= x >> 30;
  x *= 0xBF58476D1CE4E5B9ull;
  x ^= x >> 27;
  x *= 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}}

__device__ __forceinline__ float vr_acc_u(unsigned long long seed, unsigned int pos) {{
  unsigned long long x = vr_kmix(seed ^ 0x517CC1B727220A95ull);
  x = vr_kmix(x ^ ((unsigned long long)pos * 0x94D049BB133111EBull));
  float u = (float((unsigned int)(x >> 40)) + 0.5f) * (1.0f / 16777216.0f);
  return fminf(u, __uint_as_float(0x3F7FFFFFu));
}}

__device__ __forceinline__ float vr_res_u(unsigned long long seed, unsigned int pos, unsigned int id) {{
  unsigned long long x = vr_kmix(seed ^ 0xA0761D6478BD642Full);
  x = vr_kmix(x ^ ((unsigned long long)pos * 0xE7037ED1A0B428DBull));
  x = vr_kmix(x ^ (unsigned long long)id);
  float u = (float((unsigned int)(x >> 40)) + 0.5f) * (1.0f / 16777216.0f);
  return fminf(u, __uint_as_float(0x3F7FFFFFu));
}}

extern "C" __global__ void __launch_bounds__(256) {name}(
    int* __restrict__ out_tok,
    const float* __restrict__ logits,
    const int* __restrict__ tok_buf,
    const int* __restrict__ cand_ids,
    const float* __restrict__ cand_probs,
    const float* __restrict__ temp_buf,
    const int* __restrict__ pos_buf{seed_param}) {{
  constexpr int B_SZ = {B};
  constexpr int T_SZ = {T};
  constexpr int V_PAD = {v_pad};
  constexpr int V = {v_real};
  constexpr float CAP = {cap}f;
  constexpr int PER_ROW_TEMP = {per_row_temp};
  constexpr int CAND_DEPTH = {cand_depth};
  constexpr int TOP = 16;

  int row_idx = blockIdx.x;
  int b = row_idx / T_SZ;
  int t = row_idx % T_SZ;
  int tid = threadIdx.x;
  int lane = tid & 31;
  int warp = tid >> 5;

  int p0 = (B_SZ > 1 && pos_buf[3] != 0) ? pos_buf[4 + b] : pos_buf[0];
  if (p0 < 0) {{
    if (tid == 0) out_tok[row_idx] = 0;
    return;
  }}
  float temp = PER_ROW_TEMP ? temp_buf[b] : temp_buf[0];
  float inv_t = (temp > 1e-6f) ? (1.0f / temp) : 0.0f;
  unsigned int step_pos = (unsigned int)(p0 + t + 1);
  {seed_load}
  const float* row = logits + (unsigned long long)row_idx * V_PAD;

  __shared__ float sh_v[8];
  __shared__ int sh_i[8];

  // Case A: Greedy (T == 0), 1-pass exact argmax bit-exact with cuda_sample_logits
  if (inv_t <= 0.0f) {{
    float best_v = -1e38f;
    int best_i = 0;
    for (int i = tid; i < V; i += 256) {{
      float v = row[i];
      if (CAP > 0.0f) v = CAP * tanhf(v / CAP);
      if (v > best_v || (v == best_v && i < best_i)) {{ best_v = v; best_i = i; }}
    }}
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {{
      float ov = __shfl_down_sync(0xffffffffu, best_v, off);
      int oi = __shfl_down_sync(0xffffffffu, best_i, off);
      if (ov > best_v || (ov == best_v && oi < best_i)) {{ best_v = ov; best_i = oi; }}
    }}
    if (lane == 0) {{ sh_v[warp] = best_v; sh_i[warp] = best_i; }}
    __syncthreads();
    if (tid == 0) {{
      float bv = sh_v[0];
      int bi = sh_i[0];
      for (int w = 1; w < 8; w++) {{
        if (sh_v[w] > bv || (sh_v[w] == bv && sh_i[w] < bi)) {{ bv = sh_v[w]; bi = sh_i[w]; }}
      }}
      out_tok[row_idx] = bi;
    }}
    return;
  }}

  // Check if this position has a valid draft candidate for rejection sampling
  __shared__ int sh_cid[TOP];
  __shared__ float sh_cpr[TOP];
  __shared__ float sh_qw;
  __shared__ int sh_w;
  if (t < T_SZ - 1 && t < CAND_DEPTH) {{
    if (tid < TOP) {{
      unsigned long long cbase = (unsigned long long)(b * CAND_DEPTH + t) * TOP;
      sh_cid[tid] = cand_ids[cbase + tid];
      sh_cpr[tid] = cand_probs[cbase + tid];
    }}
    __syncthreads();
    if (tid == 0) {{
      int w_tok = tok_buf[b * T_SZ + t + 1];
      float qw = 0.0f;
      if (w_tok >= 0 && w_tok < V) {{
        for (int c = 0; c < TOP; ++c) {{
          if (sh_cid[c] == w_tok) {{ qw = sh_cpr[c]; break; }}
        }}
      }}
      sh_w = w_tok;
      sh_qw = qw;
    }}
    __syncthreads();
  }} else {{
    if (tid == 0) {{ sh_w = -1; sh_qw = 0.0f; }}
    __syncthreads();
  }}

  float q_w = sh_qw;
  int w_tok = sh_w;

  // Case C: Bonus position (t == T_SZ - 1) or invalid/zero-prob draft -> 1-pass exact target sample
  if (q_w <= 0.0f || w_tok < 0 || w_tok >= V) {{
    float best_v = -1e38f;
    int best_i = 0;
    for (int i = tid; i < V; i += 256) {{
      float v = row[i];
      if (CAP > 0.0f) v = CAP * tanhf(v / CAP);
      float u = vr_res_u(kseed, step_pos, (unsigned int)i);
      v = v * inv_t - logf(-logf(u));
      if (v > best_v || (v == best_v && i < best_i)) {{ best_v = v; best_i = i; }}
    }}
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {{
      float ov = __shfl_down_sync(0xffffffffu, best_v, off);
      int oi = __shfl_down_sync(0xffffffffu, best_i, off);
      if (ov > best_v || (ov == best_v && oi < best_i)) {{ best_v = ov; best_i = oi; }}
    }}
    if (lane == 0) {{ sh_v[warp] = best_v; sh_i[warp] = best_i; }}
    __syncthreads();
    if (tid == 0) {{
      float bv = sh_v[0];
      int bi = sh_i[0];
      for (int w = 1; w < 8; w++) {{
        if (sh_v[w] > bv || (sh_v[w] == bv && sh_i[w] < bi)) {{ bv = sh_v[w]; bi = sh_i[w]; }}
      }}
      out_tok[row_idx] = bi;
    }}
    return;
  }}

  // Case B: Speculative Rejection Sampling
  // Pass 1: Single-pass online softmax to compute exact (m_tot, Z_tot)
  float m_loc = -1e38f;
  float s_loc = 0.0f;
  for (int i = tid; i < V; i += 256) {{
    float v = row[i];
    if (CAP > 0.0f) v = CAP * tanhf(v / CAP);
    v *= inv_t;
    if (v > m_loc) {{
      s_loc = s_loc * expf(m_loc - v) + 1.0f;
      m_loc = v;
    }} else {{
      s_loc += expf(v - m_loc);
    }}
  }}
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {{
    float om = __shfl_down_sync(0xffffffffu, m_loc, off);
    float os = __shfl_down_sync(0xffffffffu, s_loc, off);
    if (om > m_loc) {{
      s_loc = s_loc * expf(m_loc - om) + os;
      m_loc = om;
    }} else if (os > 0.0f) {{
      s_loc += os * expf(om - m_loc);
    }}
  }}
  __shared__ float sh_m[8];
  __shared__ float sh_s[8];
  __shared__ float sh_mtot;
  __shared__ float sh_invz;
  __shared__ int sh_acc;
  if (lane == 0) {{ sh_m[warp] = m_loc; sh_s[warp] = s_loc; }}
  __syncthreads();
  if (tid == 0) {{
    float mt = sh_m[0];
    float st = sh_s[0];
    for (int w = 1; w < 8; w++) {{
      float om = sh_m[w], os = sh_s[w];
      if (om > mt) {{
        st = st * expf(mt - om) + os;
        mt = om;
      }} else if (os > 0.0f) {{
        st += os * expf(om - mt);
      }}
    }}
    float rw = row[w_tok];
    if (CAP > 0.0f) rw = CAP * tanhf(rw / CAP);
    float v_w = rw * inv_t;
    float inv_z = 1.0f / st;
    float p_w = expf(v_w - mt) * inv_z;
    float u_acc = vr_acc_u(kseed, step_pos);
    sh_mtot = mt;
    sh_invz = inv_z;
    sh_acc = (u_acc * q_w <= p_w) ? 1 : 0;
    if (sh_acc) out_tok[row_idx] = w_tok;
  }}
  __syncthreads();
  if (sh_acc) return;

  // Pass 2 (only on reject): Sample exact residual norm(max(0, p - q)), guaranteed != w_tok
  float m_tot = sh_mtot;
  float inv_z = sh_invz;
  int c_id[TOP];
  float c_pr[TOP];
  #pragma unroll
  for (int c = 0; c < TOP; ++c) {{ c_id[c] = sh_cid[c]; c_pr[c] = sh_cpr[c]; }}

  float best_v = -1e38f;
  int best_i = -1;
  float fb_v = -1e38f;
  int fb_i = -1;
  for (int i = tid; i < V; i += 256) {{
    if (i == w_tok) continue;
    float v = row[i];
    if (CAP > 0.0f) v = CAP * tanhf(v / CAP);
    v *= inv_t;
    float p_i = expf(v - m_tot) * inv_z;
    float q_i = 0.0f;
    #pragma unroll
    for (int c = 0; c < TOP; ++c) {{
      if (i == c_id[c]) q_i = c_pr[c];
    }}
    float diff = p_i - q_i;
    float g = -logf(-logf(vr_res_u(kseed, step_pos, (unsigned int)i)));
    if (diff > 0.0f) {{
      float gv = logf(diff) + g;
      if (best_i < 0 || gv > best_v || (gv == best_v && i < best_i)) {{ best_v = gv; best_i = i; }}
    }}
    float fv = v + g;
    if (fb_i < 0 || fv > fb_v || (fv == fb_v && i < fb_i)) {{ fb_v = fv; fb_i = i; }}
  }}
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {{
    float ov = __shfl_down_sync(0xffffffffu, best_v, off);
    int oi = __shfl_down_sync(0xffffffffu, best_i, off);
    if (oi >= 0 && (best_i < 0 || ov > best_v || (ov == best_v && oi < best_i))) {{ best_v = ov; best_i = oi; }}
    float ofv = __shfl_down_sync(0xffffffffu, fb_v, off);
    int ofi = __shfl_down_sync(0xffffffffu, fb_i, off);
    if (ofi >= 0 && (fb_i < 0 || ofv > fb_v || (ofv == fb_v && ofi < fb_i))) {{ fb_v = ofv; fb_i = ofi; }}
  }}
  __shared__ float sh_fv[8];
  __shared__ int sh_fi[8];
  if (lane == 0) {{ sh_v[warp] = best_v; sh_i[warp] = best_i; sh_fv[warp] = fb_v; sh_fi[warp] = fb_i; }}
  __syncthreads();
  if (tid == 0) {{
    float bv = -1e38f;
    int bi = -1;
    float bfv = -1e38f;
    int bfi = -1;
    for (int w = 0; w < 8; w++) {{
      int oi = sh_i[w];
      float ov = sh_v[w];
      if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {{ bv = ov; bi = oi; }}
      int ofi = sh_fi[w];
      float ofv = sh_fv[w];
      if (ofi >= 0 && (bfi < 0 || ofv > bfv || (ofv == bfv && ofi < bfi))) {{ bfv = ofv; bfi = ofi; }}
    }}
    out_tok[row_idx] = (bi >= 0) ? bi : (bfi >= 0 ? bfi : ((w_tok == 0) ? 1 : 0));
  }}
}}
"""

def cuda_verify_reject_sample(logits:Tensor, tok_buf:Tensor, cand_ids_buf:Tensor, cand_probs_buf:Tensor,
                              temp_buf:Tensor, pos_buf:Tensor, vocab_size:int, logit_softcap:float,
                              out_buf:Tensor|None=None, seed_buf:Tensor|None=None, cand_depth:int=7) -> Tensor:
  if logits.ndim == 3:
    B, T, v_pad = int(logits.shape[0]), int(logits.shape[1]), int(logits.shape[2])
  else:
    B, T, v_pad = int(logits.shape[0]), 1, int(logits.shape[-1])
  dev = logits.device
  assert isinstance(dev, str)
  per_row_temp = int(int(temp_buf.numel()) >= B and B > 1)
  has_seed = int(seed_buf is not None)
  name = f"cuda_verify_reject_sample_{v_pad}_{vocab_size}_{int(logit_softcap * 10)}_b{B}_t{T}_prt{per_row_temp}_s{has_seed}_d{cand_depth}"
  seed_param = ",\n    const int* __restrict__ seed_buf" if has_seed else ""
  if has_seed:
    seed_load = ("int slot_s = (B_SZ == 1) ? pos_buf[3] : ((pos_buf[3] == 2) ? pos_buf[4 + B_SZ + b] : b);\n"
                 "  unsigned long long kseed = ((unsigned long long)(unsigned int)seed_buf[slot_s * 2 + 1] << 32) | (unsigned long long)(unsigned int)seed_buf[slot_s * 2 + 0];")
  else:
    seed_load = "unsigned long long kseed = (unsigned long long)(unsigned int)(pos_buf[2] * 1315423911u + b * 2654435761u + 17u);"
  src = _VERIFY_REJECT_SAMPLE_TMPL.format(
    name=name, B=B, T=T, v_pad=v_pad, v_real=vocab_size, cap=repr(float(logit_softcap)),
    per_row_temp=per_row_temp, cand_depth=cand_depth, seed_param=seed_param, seed_load=seed_load)
  lib = _compile_cuda(dev, name, src)
  est = Estimates(ops=B * T * vocab_size * 8, mem=B * T * vocab_size * 6)
  lg_c = _as_contig(logits, dtypes.float32)
  tb_c = _as_contig(tok_buf, dtypes.int32)
  ci_c = _as_contig(cand_ids_buf, dtypes.int32)
  cp_c = _as_contig(cand_probs_buf, dtypes.float32)
  tp_c = _as_contig(temp_buf, dtypes.float32)
  out = out_buf if out_buf is not None else Tensor.empty((B, T), dtype=dtypes.int32, device=dev)
  extra: list[Tensor] = [seed_buf] if has_seed and seed_buf is not None else []

  def fxn(*uops:UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(B * T, "gidx0")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(lg_c, tb_c, ci_c, cp_c, tp_c, pos_buf, *extra, fxn=fxn)[0]


_VERIFY_BV_FULL_ROWS_TMPL = """
__device__ __forceinline__ unsigned long long bv_kmix(unsigned long long x) {{
  x ^= x >> 30;
  x *= 0xBF58476D1CE4E5B9ull;
  x ^= x >> 27;
  x *= 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}}

__device__ __forceinline__ float bv_res_u(unsigned long long seed, unsigned int pos, unsigned int id) {{
  unsigned long long x = bv_kmix(seed ^ 0xA0761D6478BD642Full);
  x = bv_kmix(x ^ ((unsigned long long)pos * 0xE7037ED1A0B428DBull));
  x = bv_kmix(x ^ (unsigned long long)id);
  float u = (float((unsigned int)(x >> 40)) + 0.5f) * (1.0f / 16777216.0f);
  return fminf(u, __uint_as_float(0x3F7FFFFFu));
}}

extern "C" __global__ void __launch_bounds__(256) {name}(
    int* __restrict__ bv_out,
    const float* __restrict__ logits,
    const int* __restrict__ cand_ids,
    const float* __restrict__ cand_probs,
    const float* __restrict__ temp_buf,
    const int* __restrict__ pos_buf{seed_param}) {{
  constexpr int B_SZ = {B};
  constexpr int T_SZ = {T};
  constexpr int V_PAD = {v_pad};
  constexpr int V = {v_real};
  constexpr float CAP = {cap}f;
  constexpr int PER_ROW_TEMP = {per_row_temp};
  constexpr int CAND_DEPTH = {cand_depth};
  constexpr int TOP = 16;

  int row_idx = blockIdx.x;
  int b = row_idx / T_SZ;
  int t = row_idx % T_SZ;
  int tid = threadIdx.x;
  int lane = tid & 31;
  int warp = tid >> 5;

  int* out_row = bv_out + (unsigned long long)row_idx * 20;
  int p0 = (B_SZ > 1 && pos_buf[3] != 0) ? pos_buf[4 + b] : pos_buf[0];
  if (p0 < 0) {{
    if (tid < 20) out_row[tid] = 0;
    return;
  }}
  float temp = PER_ROW_TEMP ? temp_buf[b] : temp_buf[0];
  float inv_t = (temp > 1e-6f) ? (1.0f / temp) : 0.0f;
  unsigned int step_pos = (unsigned int)(p0 + t + 1);
  {seed_load}
  const float* row = logits + (unsigned long long)row_idx * V_PAD;

  __shared__ float sh_v[8];
  __shared__ int sh_i[8];

  // Case A: Greedy (T == 0), 1-pass exact argmax bit-exact with cuda_sample_logits
  if (inv_t <= 0.0f) {{
    float best_v = -1e38f;
    int best_i = 0;
    for (int i = tid; i < V; i += 256) {{
      float v = row[i];
      if (CAP > 0.0f) v = CAP * tanhf(v / CAP);
      if (v > best_v || (v == best_v && i < best_i)) {{ best_v = v; best_i = i; }}
    }}
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {{
      float ov = __shfl_down_sync(0xffffffffu, best_v, off);
      int oi = __shfl_down_sync(0xffffffffu, best_i, off);
      if (ov > best_v || (ov == best_v && oi < best_i)) {{ best_v = ov; best_i = oi; }}
    }}
    if (lane == 0) {{ sh_v[warp] = best_v; sh_i[warp] = best_i; }}
    __syncthreads();
    if (tid == 0) {{
      float bv = sh_v[0];
      int bi = sh_i[0];
      for (int w = 1; w < 8; w++) {{
        if (sh_v[w] > bv || (sh_v[w] == bv && sh_i[w] < bi)) {{ bv = sh_v[w]; bi = sh_i[w]; }}
      }}
      out_row[0] = bi;
      out_row[1] = 1;
    }}
    return;
  }}

  // Case B: Full-Vocab Block Verification (1-pass compressed 17-outcome row)
  __shared__ int sh_cid[TOP];
  if (t < T_SZ - 1 && t < CAND_DEPTH) {{
    if (tid < TOP) {{
      unsigned long long cbase = (unsigned long long)(b * CAND_DEPTH + t) * TOP;
      int cid = cand_ids[cbase + tid];
      float cpr = cand_probs[cbase + tid];
      sh_cid[tid] = (cpr > 0.0f && cid >= 0 && cid < V) ? cid : -1;
    }}
    __syncthreads();
    if (tid == 0) {{
      for (int c = 1; c < TOP; ++c) {{
        int idc = sh_cid[c];
        if (idc >= 0) {{
          for (int p = 0; p < c; ++p) {{
            if (sh_cid[p] == idc) {{ sh_cid[c] = -1; break; }}
          }}
        }}
      }}
    }}
    __syncthreads();
  }} else {{
    if (tid < TOP) sh_cid[tid] = -1;
    __syncthreads();
  }}

  int c_id[TOP];
  #pragma unroll
  for (int c = 0; c < TOP; ++c) c_id[c] = sh_cid[c];

  float m_loc = -1e38f;
  float s_loc = 0.0f;
  float out_v = -1e38f;
  int out_i = -1;
  for (int i = tid; i < V; i += 256) {{
    bool in_cand = false;
    #pragma unroll
    for (int c = 0; c < TOP; ++c) {{
      if (i == c_id[c]) in_cand = true;
    }}
    if (in_cand) continue;
    float v = row[i];
    if (CAP > 0.0f) v = CAP * tanhf(v / CAP);
    v *= inv_t;
    if (v > m_loc) {{
      s_loc = s_loc * expf(m_loc - v) + 1.0f;
      m_loc = v;
    }} else {{
      s_loc += expf(v - m_loc);
    }}
    float g = -logf(-logf(bv_res_u(kseed, step_pos, (unsigned int)i)));
    float gv = v + g;
    if (out_i < 0 || gv > out_v || (gv == out_v && i < out_i)) {{ out_v = gv; out_i = i; }}
  }}
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {{
    float om = __shfl_down_sync(0xffffffffu, m_loc, off);
    float os = __shfl_down_sync(0xffffffffu, s_loc, off);
    if (om > m_loc) {{
      s_loc = s_loc * expf(m_loc - om) + os;
      m_loc = om;
    }} else if (os > 0.0f) {{
      s_loc += os * expf(om - m_loc);
    }}
    float ov = __shfl_down_sync(0xffffffffu, out_v, off);
    int oi = __shfl_down_sync(0xffffffffu, out_i, off);
    if (oi >= 0 && (out_i < 0 || ov > out_v || (ov == out_v && oi < out_i))) {{ out_v = ov; out_i = oi; }}
  }}
  __shared__ float sh_m[8];
  __shared__ float sh_s[8];
  if (lane == 0) {{ sh_m[warp] = m_loc; sh_s[warp] = s_loc; sh_v[warp] = out_v; sh_i[warp] = out_i; }}
  __syncthreads();
  if (tid < TOP) {{
    int cid = sh_cid[tid];
    float vc = -1e38f;
    if (cid >= 0) {{
      float rv = row[cid];
      if (CAP > 0.0f) rv = CAP * tanhf(rv / CAP);
      vc = rv * inv_t;
    }}
    out_row[4 + tid] = __float_as_int(vc);
  }}
  if (tid == 0) {{
    float mt = sh_m[0];
    float st = sh_s[0];
    float bv = sh_v[0];
    int bi = sh_i[0];
    for (int w = 1; w < 8; w++) {{
      float om = sh_m[w], os = sh_s[w];
      if (om > mt) {{
        st = st * expf(mt - om) + os;
        mt = om;
      }} else if (os > 0.0f) {{
        st += os * expf(om - mt);
      }}
      float ov = sh_v[w];
      int oi = sh_i[w];
      if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {{ bv = ov; bi = oi; }}
    }}
    out_row[0] = bi;
    out_row[1] = 0;
    out_row[2] = __float_as_int(mt);
    out_row[3] = __float_as_int(st);
  }}
}}
"""


def cuda_verify_bv_full_rows(logits:Tensor, cand_ids_buf:Tensor, cand_probs_buf:Tensor,
                             temp_buf:Tensor, pos_buf:Tensor, vocab_size:int, logit_softcap:float,
                             out_buf:Tensor|None=None, seed_buf:Tensor|None=None, cand_depth:int=7) -> Tensor:
  if logits.ndim == 3:
    B, T, v_pad = int(logits.shape[0]), int(logits.shape[1]), int(logits.shape[2])
  else:
    B, T, v_pad = int(logits.shape[0]), 1, int(logits.shape[-1])
  dev = logits.device
  assert isinstance(dev, str)
  per_row_temp = int(int(temp_buf.numel()) >= B and B > 1)
  has_seed = int(seed_buf is not None)
  name = f"cuda_verify_bv_full_rows_{v_pad}_{vocab_size}_{int(logit_softcap * 10)}_b{B}_t{T}_prt{per_row_temp}_s{has_seed}_d{cand_depth}"
  seed_param = ",\n    const int* __restrict__ seed_buf" if has_seed else ""
  if has_seed:
    seed_load = ("int slot_s = (B_SZ == 1) ? pos_buf[3] : ((pos_buf[3] == 2) ? pos_buf[4 + B_SZ + b] : b);\n"
                 "  unsigned long long kseed = ((unsigned long long)(unsigned int)seed_buf[slot_s * 2 + 1] << 32) | (unsigned long long)(unsigned int)seed_buf[slot_s * 2 + 0];")
  else:
    seed_load = "unsigned long long kseed = (unsigned long long)(unsigned int)(pos_buf[2] * 1315423911u + b * 2654435761u + 17u);"
  src = _VERIFY_BV_FULL_ROWS_TMPL.format(
    name=name, B=B, T=T, v_pad=v_pad, v_real=vocab_size, cap=repr(float(logit_softcap)),
    per_row_temp=per_row_temp, cand_depth=cand_depth, seed_param=seed_param, seed_load=seed_load)
  lib = _compile_cuda(dev, name, src)
  est = Estimates(ops=B * T * vocab_size * 10, mem=B * T * vocab_size * 4)
  lg_c = _as_contig(logits, dtypes.float32)
  ci_c = _as_contig(cand_ids_buf, dtypes.int32)
  cp_c = _as_contig(cand_probs_buf, dtypes.float32)
  tp_c = _as_contig(temp_buf, dtypes.float32)
  out = out_buf if out_buf is not None else Tensor.empty((B * T * 20,), dtype=dtypes.int32, device=dev)
  extra: list[Tensor] = [seed_buf] if has_seed and seed_buf is not None else []

  def fxn(*uops:UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(B * T, "gidx0")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(lg_c, ci_c, cp_c, tp_c, pos_buf, *extra, fxn=fxn)[0]


# ***************** Stage 3A: Expert-Grouped MoE & Blackwell sm_121 Tensor Core GEMMs *****************

_MOE_GROUP_SORT_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    int* __restrict__ sorted_slots,
    int* __restrict__ tile_meta,
    int* __restrict__ tile_count,
    const int* __restrict__ sel{pb_param}) {{
  constexpr int R = {R};
  constexpr int E = {E};
  constexpr int TILE_M = {tile_m};
  constexpr int K_TOK = {k_tok};
  constexpr int SLOT_STRIDE = {slot_stride};

  int tid = threadIdx.x;
  int r_valid = {r_valid_expr};
  __shared__ int sh_cnt[128];
  __shared__ int sh_cur[128];
  __shared__ int sh_wsum[4];
  __shared__ int sh_tsum[4];

  if (tid < 128) sh_cnt[tid] = 0;
  __syncthreads();

  for (int i = tid; i < r_valid; i += 256) {{
    {slot_skip_stmt}
    int eid = sel[i];
    if (eid >= 0 && eid < E) atomicAdd(&sh_cnt[eid], 1);
  }}
  __syncthreads();

  int c_e = (tid < E) ? sh_cnt[tid] : 0;
  int nt_e = (c_e + TILE_M - 1) / TILE_M;
  int inc_c = c_e;
  int inc_t = nt_e;
  if (tid < 128) {{
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {{
      int vc = __shfl_up_sync(0xffffffffu, inc_c, d);
      int vt = __shfl_up_sync(0xffffffffu, inc_t, d);
      if ((tid & 31) >= d) {{ inc_c += vc; inc_t += vt; }}
    }}
    if ((tid & 31) == 31) {{
      sh_wsum[tid >> 5] = inc_c;
      sh_tsum[tid >> 5] = inc_t;
    }}
  }}
  __syncthreads();

  if (tid == 0) {{
    int sc = 0, st = 0;
    for (int w = 0; w < 4; w++) {{
      int wc = sh_wsum[w], wt = sh_tsum[w];
      sh_wsum[w] = sc;
      sh_tsum[w] = st;
      sc += wc;
      st += wt;
    }}
    tile_count[0] = st;
  }}
  __syncthreads();

  if (tid < E) {{
    int off_e = sh_wsum[tid >> 5] + inc_c - c_e;
    int toff_e = sh_tsum[tid >> 5] + inc_t - nt_e;
    sh_cur[tid] = off_e;
    for (int k = 0; k < nt_e; k++) {{
      int p = k * TILE_M;
      int take = c_e - p;
      if (take > TILE_M) take = TILE_M;
      int tm_i = toff_e + k;
      tile_meta[tm_i * 3 + 0] = tid;
      tile_meta[tm_i * 3 + 1] = off_e + p;
      tile_meta[tm_i * 3 + 2] = take;
    }}
  }}
  __syncthreads();

  for (int i = tid; i < r_valid; i += 256) {{
    {slot_skip_stmt}
    int eid = sel[i];
    if (eid >= 0 && eid < E) {{
      int pos = atomicAdd(&sh_cur[eid], 1);
      sorted_slots[pos] = i;
    }}
  }}
}}
"""

def cuda_moe_group_sort(sel:Tensor, E:int, tile_m:int, pos_buf:Tensor|None=None, k_per_tok:int=8,
                        slot_mask:bool=False, slot_stride:int=0) -> tuple[Tensor, Tensor, Tensor, int]:
  R = int(sel.numel())
  assert E <= 128
  dev = sel.device
  assert isinstance(dev, str)
  max_tiles = min(R, E) + (R // tile_m)
  pb_mode = 0 if pos_buf is None else (2 if slot_mask else 1)
  has_pb = pb_mode != 0
  s_stride = slot_stride if slot_stride > 0 else k_per_tok
  ss_sfx = f"_ss{s_stride}" if (pb_mode == 2 and s_stride != k_per_tok) else ""
  name = f"cuda_moe_group_sort_{R}_{E}_{tile_m}_{k_per_tok}_{pb_mode}{ss_sfx}"
  pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
  r_valid_expr = "min(R, pos_buf[1] * K_TOK)" if pb_mode == 1 else "R"
  slot_skip_stmt = "if (pos_buf[3] != 0 && pos_buf[4 + (i / SLOT_STRIDE)] < 0) continue;" if pb_mode == 2 else ""
  src = _MOE_GROUP_SORT_TMPL.format(
    name=name, R=R, E=E, tile_m=tile_m, k_tok=k_per_tok, slot_stride=s_stride, pb_param=pb_param,
    r_valid_expr=r_valid_expr, slot_skip_stmt=slot_skip_stmt)
  lib = _compile_cuda(dev, name, src)
  est = Estimates(ops=R * 4 + E * 4, mem=(R * 2 + max_tiles * 3) * 4)
  sel_c = _as_contig(sel, dtypes.int32).flatten()
  sorted_slots = Tensor.empty((R,), dtype=dtypes.int32, device=dev)
  tile_meta = Tensor.empty((max_tiles, 3), dtype=dtypes.int32, device=dev)
  tile_count = Tensor.empty((1,), dtype=dtypes.int32, device=dev)
  extra: list[Tensor] = [pos_buf] if has_pb and pos_buf is not None else []

  def fxn(*uops:UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(1, "gidx0")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  res = sorted_slots.custom_kernel(tile_meta, tile_count, sel_c, *extra, fxn=fxn)
  return res[0], res[1], res[2], max_tiles


_MOE_ROUTER_TOPK_GROUP_SORT_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    int* __restrict__ out_sel,
    float* __restrict__ out_probs,
    int* __restrict__ sorted_slots,
    int* __restrict__ tile_meta,
    int* __restrict__ tile_count,
    const float* __restrict__ logits{bias_param}{pb_param}) {{
  constexpr int M_ROWS = {M};
  constexpr int E = {E};
  constexpr int K = {K};
  constexpr int TILE_M = {tile_m};
  constexpr int T_MAX = {t_max};
  constexpr int SLOT_STRIDE = {slot_stride};
  constexpr float ROUTED_SCALE = {routed_scale}f;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int m_valid = {m_valid_expr};

  __shared__ int sh_cnt[128];
  __shared__ int sh_cur[128];
  __shared__ int sh_wsum[4];
  __shared__ int sh_tsum[4];
  __shared__ float sh_ps[8][16];

  if (tid < 128) sh_cnt[tid] = 0;
  __syncthreads();

  for (int r = warp; r < m_valid; r += 8) {{
    {row_skip_stmt}
    const float* row_lg = logits + (unsigned long long)r * E;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float rs0 = -1e38f, rs1 = -1e38f, rs2 = -1e38f, rs3 = -1e38f;
    unsigned int alive = 0u;
    int e0 = lane;
    if (e0 < E) {{ s0 = 1.0f / (1.0f + expf(-row_lg[e0])); rs0 = {rs_e0}; alive |= 1u; }}
    int e1 = lane + 32;
    if (e1 < E) {{ s1 = 1.0f / (1.0f + expf(-row_lg[e1])); rs1 = {rs_e1}; alive |= 2u; }}
    int e2 = lane + 64;
    if (e2 < E) {{ s2 = 1.0f / (1.0f + expf(-row_lg[e2])); rs2 = {rs_e2}; alive |= 4u; }}
    int e3 = lane + 96;
    if (e3 < E) {{ s3 = 1.0f / (1.0f + expf(-row_lg[e3])); rs3 = {rs_e3}; alive |= 8u; }}

    float sum_s = 0.0f;
    #pragma unroll
    for (int j = 0; j < K; j++) {{
      float bv = -1e38f;
      int bi = E;
      float bs = 0.0f;
      if ((alive & 1u) && rs0 > bv) {{ bv = rs0; bi = e0; bs = s0; }}
      if ((alive & 2u) && rs1 > bv) {{ bv = rs1; bi = e1; bs = s1; }}
      if ((alive & 4u) && rs2 > bv) {{ bv = rs2; bi = e2; bs = s2; }}
      if ((alive & 8u) && rs3 > bv) {{ bv = rs3; bi = e3; bs = s3; }}
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {{
        float ov = __shfl_down_sync(0xffffffffu, bv, off);
        int oi = __shfl_down_sync(0xffffffffu, bi, off);
        float os = __shfl_down_sync(0xffffffffu, bs, off);
        if (ov > bv || (ov == bv && oi < bi)) {{ bv = ov; bi = oi; bs = os; }}
      }}
      int win = __shfl_sync(0xffffffffu, bi, 0);
      if (win == e0) alive &= ~1u;
      else if (win == e1) alive &= ~2u;
      else if (win == e2) alive &= ~4u;
      else if (win == e3) alive &= ~8u;
      if (lane == 0) {{
        int dst = K - 1 - j;
        out_sel[(unsigned long long)r * K + dst] = win;
        sh_ps[warp][dst] = bs;
        sum_s += bs;
        if (win >= 0 && win < E) atomicAdd(&sh_cnt[win], 1);
      }}
    }}
    if (lane == 0) {{
      float inv_sum = ROUTED_SCALE / sum_s;
      #pragma unroll
      for (int j = 0; j < K; j++) {{
        out_probs[(unsigned long long)r * K + j] = sh_ps[warp][j] * inv_sum;
      }}
    }}
  }}
  __syncthreads();

  int c_e = (tid < E) ? sh_cnt[tid] : 0;
  int nt_e = (c_e + TILE_M - 1) / TILE_M;
  int inc_c = c_e;
  int inc_t = nt_e;
  if (tid < 128) {{
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {{
      int vc = __shfl_up_sync(0xffffffffu, inc_c, d);
      int vt = __shfl_up_sync(0xffffffffu, inc_t, d);
      if ((tid & 31) >= d) {{ inc_c += vc; inc_t += vt; }}
    }}
    if ((tid & 31) == 31) {{
      sh_wsum[tid >> 5] = inc_c;
      sh_tsum[tid >> 5] = inc_t;
    }}
  }}
  __syncthreads();

  if (tid == 0) {{
    int sc = 0, st = 0;
    for (int w = 0; w < 4; w++) {{
      int wc = sh_wsum[w], wt = sh_tsum[w];
      sh_wsum[w] = sc;
      sh_tsum[w] = st;
      sc += wc;
      st += wt;
    }}
    tile_count[0] = st;
  }}
  __syncthreads();

  if (tid < E) {{
    int off_e = sh_wsum[tid >> 5] + inc_c - c_e;
    int toff_e = sh_tsum[tid >> 5] + inc_t - nt_e;
    sh_cur[tid] = off_e;
    for (int k = 0; k < nt_e; k++) {{
      int p = k * TILE_M;
      int take = c_e - p;
      if (take > TILE_M) take = TILE_M;
      int tm_i = toff_e + k;
      tile_meta[tm_i * 3 + 0] = tid;
      tile_meta[tm_i * 3 + 1] = off_e + p;
      tile_meta[tm_i * 3 + 2] = take;
    }}
  }}
  __syncthreads();

  int r_valid = m_valid * K;
  for (int i = tid; i < r_valid; i += 256) {{
    {slot_skip_stmt}
    int eid = out_sel[i];
    if (eid >= 0 && eid < E) {{
      int pos = atomicAdd(&sh_cur[eid], 1);
      sorted_slots[pos] = i;
    }}
  }}
}}
"""


def cuda_moe_router_topk_group_sort(logits:Tensor, bias:Tensor|None, k:int, routed_scale:float, tile_m:int,
                                    pos_buf:Tensor|None=None, slot_mask:bool=False) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, int]:
  E = int(logits.shape[-1])
  B, T = int(logits.shape[0]), int(logits.shape[1])
  M = B * T
  R = M * k
  assert E <= 128 and k <= 16 and M <= 64
  dev = logits.device
  assert isinstance(dev, str)
  max_tiles = min(R, E) + (R // tile_m)
  has_bias = bias is not None
  pb_mode = 0 if pos_buf is None else (2 if slot_mask else 1)
  has_pb = pb_mode != 0
  s_stride = T * k
  ss_sfx = f"_t{T}" if pb_mode == 2 else ""
  name = f"cuda_moe_router_gs_{M}_{E}_{k}_{tile_m}_{int(has_bias)}_{pb_mode}{ss_sfx}"
  bias_param = ",\n    const float* __restrict__ bias" if has_bias else ""
  pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
  m_valid_expr = "min(M_ROWS, pos_buf[1])" if pb_mode == 1 else "M_ROWS"
  row_skip_stmt = "if (pos_buf[3] != 0 && pos_buf[4 + (r / T_MAX)] < 0) continue;" if pb_mode == 2 else ""
  slot_skip_stmt = "if (pos_buf[3] != 0 && pos_buf[4 + (i / SLOT_STRIDE)] < 0) continue;" if pb_mode == 2 else ""
  rs_e0 = "s0 + bias[e0]" if has_bias else "s0"
  rs_e1 = "s1 + bias[e1]" if has_bias else "s1"
  rs_e2 = "s2 + bias[e2]" if has_bias else "s2"
  rs_e3 = "s3 + bias[e3]" if has_bias else "s3"
  src = _MOE_ROUTER_TOPK_GROUP_SORT_TMPL.format(
    name=name, M=M, E=E, K=k, tile_m=tile_m, t_max=T, slot_stride=s_stride, routed_scale=repr(float(routed_scale)),
    bias_param=bias_param, pb_param=pb_param, m_valid_expr=m_valid_expr,
    row_skip_stmt=row_skip_stmt, slot_skip_stmt=slot_skip_stmt,
    rs_e0=rs_e0, rs_e1=rs_e1, rs_e2=rs_e2, rs_e3=rs_e3)
  lib = _compile_cuda(dev, name, src)
  est = Estimates(ops=M * E * (k + 4) + R * 4 + E * 4, mem=M * E * 4 + (R * 4 + max_tiles * 3) * 4)
  logits_c = _as_contig(logits, dtypes.float32).reshape(M, E)
  out_sel = Tensor.empty((R,), dtype=dtypes.int32, device=dev)
  out_probs = Tensor.empty((R,), dtype=dtypes.float32, device=dev)
  sorted_slots = Tensor.empty((R,), dtype=dtypes.int32, device=dev)
  tile_meta = Tensor.empty((max_tiles, 3), dtype=dtypes.int32, device=dev)
  tile_count = Tensor.empty((1,), dtype=dtypes.int32, device=dev)
  extra: list[Tensor] = []
  if has_bias and bias is not None: extra.append(bias)
  if has_pb and pos_buf is not None: extra.append(pos_buf)

  def fxn(*uops:UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(1, "gidx0")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  res = out_sel.custom_kernel(out_probs, sorted_slots, tile_meta, tile_count, logits_c, *extra, fxn=fxn)
  return res[0].reshape(B, T, k), res[1].reshape(B, T, k), res[2], res[3], res[4], max_tiles

_MOE_NVFP4_GROUPED_TMPL = """
__device__ __forceinline__ float g_decode_e4m3(unsigned int e) {{
  if (e == 0x7Fu) return 0.0f;
  if ((e & 0x78u) == 0u) return float(e & 7u) * (1.0f / 1024.0f);
  unsigned int bits = ((((e >> 3) & 0xFu) + 119u) << 23) | ((e & 7u) << 20);
  return __uint_as_float(bits);
}}

extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out,
    const unsigned int* __restrict__ w_u32,
    const float* __restrict__ x,
    const int* __restrict__ sorted_slots,
    const int* __restrict__ tile_meta,
    const int* __restrict__ tile_count{scale_param}) {{
  constexpr int O = {O};
  constexpr int H_OUT = {h_out};
  constexpr int I = {I};
  constexpr int NUM_SUBS = I / 16;
  constexpr int NIT = (NUM_SUBS + 31) / 32;
  constexpr int ROW_U32 = (I / 64) * 9;
  constexpr int X_SHARE = {x_share};
  constexpr float D_MUL = {d_mul}f;
  constexpr int FUSED_SITU = {fused_situ};

  int tile_id = blockIdx.y;
  if (tile_id >= tile_count[0]) return;
  int tid = threadIdx.x;
  int warp_id = tid >> 5;
  int lane = tid & 31;
  int o0 = FUSED_SITU ? (blockIdx.x * 4 + warp_id) : ((blockIdx.x * 4 + warp_id) * 2);
  int o1 = FUSED_SITU ? (o0 + H_OUT) : (o0 + 1);
  if (FUSED_SITU ? (o0 >= H_OUT) : (o0 >= O)) return;
  bool has1 = FUSED_SITU ? true : (o1 < O);

  int eid = tile_meta[tile_id * 3 + 0];
  int start = tile_meta[tile_id * 3 + 1];
  int cnt = tile_meta[tile_id * 3 + 2];

  __shared__ int sh_slot[8];
  __shared__ int sh_xrow[8];
  if (tid < cnt) {{
    int sl = sorted_slots[start + tid];
    sh_slot[tid] = sl;
    sh_xrow[tid] = (X_SHARE == 1) ? sl : (sl / X_SHARE);
  }}
  __syncthreads();

  unsigned long long exp_off = (unsigned long long)eid * (unsigned long long)O * ROW_U32;
  const unsigned int* row0 = w_u32 + exp_off + (unsigned long long)o0 * ROW_U32;
  const unsigned int* row1 = has1 ? (w_u32 + exp_off + (unsigned long long)o1 * ROW_U32) : row0;

  float acc0[8], acc1[8];
  #pragma unroll
  for (int c = 0; c < 8; c++) {{ acc0[c] = 0.0f; acc1[c] = 0.0f; }}

  for (int it = 0; it < NIT; it++) {{
    int sub = lane + it * 32;
    bool valid = (sub < NUM_SUBS);
    int blk_i = sub >> 2;
    int sb = sub & 3;
    int base = blk_i * 9;
    int qoff = base + 1 + sb * 2;

    unsigned int sc0 = (valid && (lane & 3) == 0) ? row0[base] : 0u;
    sc0 = __shfl_sync(0xffffffffu, sc0, lane & ~3);
    unsigned int sc1 = (valid && has1 && (lane & 3) == 0) ? row1[base] : 0u;
    sc1 = __shfl_sync(0xffffffffu, sc1, lane & ~3);

    if (valid) {{
      float d0 = g_decode_e4m3((sc0 >> (sb * 8)) & 0xFFu) * D_MUL;
      unsigned int q0 = row0[qoff], q1 = row0[qoff + 1];
      {unpack_row0}
      for (int c = 0; c < cnt; c++) {{
        const float4* xr4 = reinterpret_cast<const float4*>(x + (unsigned long long)sh_xrow[c] * I);
        float4 xa = xr4[sub * 4 + 0], xb = xr4[sub * 4 + 1], xc = xr4[sub * 4 + 2], xd = xr4[sub * 4 + 3];
        float s = w0 * xa.x;
        s = fmaf(w1, xa.y, s); s = fmaf(w2, xa.z, s); s = fmaf(w3, xa.w, s);
        s = fmaf(w4, xb.x, s); s = fmaf(w5, xb.y, s); s = fmaf(w6, xb.z, s); s = fmaf(w7, xb.w, s);
        s = fmaf(w8, xc.x, s); s = fmaf(w9, xc.y, s); s = fmaf(w10, xc.z, s); s = fmaf(w11, xc.w, s);
        s = fmaf(w12, xd.x, s); s = fmaf(w13, xd.y, s); s = fmaf(w14, xd.z, s); s = fmaf(w15, xd.w, s);
        acc0[c] += s;
      }}
      if (has1) {{
        float d1 = g_decode_e4m3((sc1 >> (sb * 8)) & 0xFFu) * D_MUL;
        unsigned int r0 = row1[qoff], r1 = row1[qoff + 1];
        {unpack_row1}
        for (int c = 0; c < cnt; c++) {{
          const float4* xr4 = reinterpret_cast<const float4*>(x + (unsigned long long)sh_xrow[c] * I);
          float4 xa = xr4[sub * 4 + 0], xb = xr4[sub * 4 + 1], xc = xr4[sub * 4 + 2], xd = xr4[sub * 4 + 3];
          float s = w0 * xa.x;
          s = fmaf(w1, xa.y, s); s = fmaf(w2, xa.z, s); s = fmaf(w3, xa.w, s);
          s = fmaf(w4, xb.x, s); s = fmaf(w5, xb.y, s); s = fmaf(w6, xb.z, s); s = fmaf(w7, xb.w, s);
          s = fmaf(w8, xc.x, s); s = fmaf(w9, xc.y, s); s = fmaf(w10, xc.z, s); s = fmaf(w11, xc.w, s);
          s = fmaf(w12, xd.x, s); s = fmaf(w13, xd.y, s); s = fmaf(w14, xd.z, s); s = fmaf(w15, xd.w, s);
          acc1[c] += s;
        }}
      }}
    }}
  }}

  float sc = {scale_load};
  for (int c = 0; c < cnt; c++) {{
    float v0 = acc0[c], v1 = acc1[c];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {{
      v0 += __shfl_down_sync(0xffffffffu, v0, off);
      v1 += __shfl_down_sync(0xffffffffu, v1, off);
    }}
    if (lane == 0) {{
      {epilogue}
    }}
  }}
}}
"""

def cuda_moe_nvfp4_grouped(w_packed:Tensor, x:Tensor, sel:Tensor, E:int, O:int, I:int, x_share:int,
                           scale:Tensor|None=None, pos_buf:Tensor|None=None, k_per_tok:int=8,
                           fused_situ:tuple[float, float]|None=None) -> Tensor:
  assert I % 64 == 0 and w_packed.uop.contiguous_view_offset() == 0
  if fused_situ is not None: assert O % 2 == 0
  R = int(sel.numel())
  x_rows = int(x.shape[0])
  dev = w_packed.device
  assert isinstance(dev, str)
  use_hw = _supports_hw_fp4(dev)
  sorted_slots, tile_meta, tile_count, max_tiles = cuda_moe_group_sort(sel, E, 8, pos_buf=pos_buf, k_per_tok=k_per_tok)
  has_scale = scale is not None
  h_out = (O // 2) if fused_situ is not None else O
  name = f"cuda_moe_nvfp4_grp_{O}_{I}_{x_share}_{int(has_scale)}_{int(use_hw)}_{int(fused_situ is not None)}"
  scale_param = ",\n    const float* __restrict__ exp_scale" if has_scale else ""
  scale_load = "exp_scale[eid]" if has_scale else "1.0f"
  if use_hw:
    hdr = _HW_FP4_HELPER
    unpack0 = (
      "float2 f0 = hw_fp4x2_to_f2(q0 & 0xFFu), f1 = hw_fp4x2_to_f2((q0 >> 8) & 0xFFu);\n"
      "      float2 f2 = hw_fp4x2_to_f2((q0 >> 16) & 0xFFu), f3 = hw_fp4x2_to_f2((q0 >> 24) & 0xFFu);\n"
      "      float2 f4 = hw_fp4x2_to_f2(q1 & 0xFFu), f5 = hw_fp4x2_to_f2((q1 >> 8) & 0xFFu);\n"
      "      float2 f6 = hw_fp4x2_to_f2((q1 >> 16) & 0xFFu), f7 = hw_fp4x2_to_f2((q1 >> 24) & 0xFFu);\n"
      "      float w0=f0.x*d0, w1=f1.x*d0, w2=f2.x*d0, w3=f3.x*d0, w4=f4.x*d0, w5=f5.x*d0, w6=f6.x*d0, w7=f7.x*d0;\n"
      "      float w8=f0.y*d0, w9=f1.y*d0, w10=f2.y*d0, w11=f3.y*d0, w12=f4.y*d0, w13=f5.y*d0, w14=f6.y*d0, w15=f7.y*d0;"
    )
    unpack1 = (
      "f0 = hw_fp4x2_to_f2(r0 & 0xFFu); f1 = hw_fp4x2_to_f2((r0 >> 8) & 0xFFu);\n"
      "        f2 = hw_fp4x2_to_f2((r0 >> 16) & 0xFFu); f3 = hw_fp4x2_to_f2((r0 >> 24) & 0xFFu);\n"
      "        f4 = hw_fp4x2_to_f2(r1 & 0xFFu); f5 = hw_fp4x2_to_f2((r1 >> 8) & 0xFFu);\n"
      "        f6 = hw_fp4x2_to_f2((r1 >> 16) & 0xFFu); f7 = hw_fp4x2_to_f2((r1 >> 24) & 0xFFu);\n"
      "        w0=f0.x*d1; w1=f1.x*d1; w2=f2.x*d1; w3=f3.x*d1; w4=f4.x*d1; w5=f5.x*d1; w6=f6.x*d1; w7=f7.x*d1;\n"
      "        w8=f0.y*d1; w9=f1.y*d1; w10=f2.y*d1; w11=f3.y*d1; w12=f4.y*d1; w13=f5.y*d1; w14=f6.y*d1; w15=f7.y*d1;"
    )
  else:
    hdr = _NVFP4_SW_DOT
    unpack0 = (
      "float w0=decode_fp4(q0&15u)*d0, w1=decode_fp4((q0>>8)&15u)*d0, w2=decode_fp4((q0>>16)&15u)*d0, w3=decode_fp4((q0>>24)&15u)*d0;\n"
      "      float w4=decode_fp4(q1&15u)*d0, w5=decode_fp4((q1>>8)&15u)*d0, w6=decode_fp4((q1>>16)&15u)*d0, w7=decode_fp4((q1>>24)&15u)*d0;\n"
      "      float w8=decode_fp4((q0>>4)&15u)*d0, w9=decode_fp4((q0>>12)&15u)*d0, w10=decode_fp4((q0>>20)&15u)*d0, w11=decode_fp4((q0>>28)&15u)*d0;\n"
      "      float w12=decode_fp4((q1>>4)&15u)*d0, w13=decode_fp4((q1>>12)&15u)*d0, w14=decode_fp4((q1>>20)&15u)*d0, w15=decode_fp4((q1>>28)&15u)*d0;"
    )
    unpack1 = (
      "w0=decode_fp4(r0&15u)*d1; w1=decode_fp4((r0>>8)&15u)*d1; w2=decode_fp4((r0>>16)&15u)*d1; w3=decode_fp4((r0>>24)&15u)*d1;\n"
      "        w4=decode_fp4(r1&15u)*d1; w5=decode_fp4((r1>>8)&15u)*d1; w6=decode_fp4((r1>>16)&15u)*d1; w7=decode_fp4((r1>>24)&15u)*d1;\n"
      "        w8=decode_fp4((r0>>4)&15u)*d1; w9=decode_fp4((r0>>12)&15u)*d1; w10=decode_fp4((r0>>20)&15u)*d1; w11=decode_fp4((r0>>28)&15u)*d1;\n"
      "        w12=decode_fp4((r1>>4)&15u)*d1; w13=decode_fp4((r1>>12)&15u)*d1; w14=decode_fp4((r1>>20)&15u)*d1; w15=decode_fp4((r1>>28)&15u)*d1;"
    )
  if fused_situ is not None:
    bg, bu = float(fused_situ[0]), float(fused_situ[1])
    epilogue = (f"float g = v0 * sc, u = v1 * sc;\n"
                f"      float sig = 1.0f / (1.0f + expf(-g));\n"
                f"      out[(unsigned long long)sh_slot[c] * H_OUT + o0] = tanhf(g * {repr(1.0/bg)}f) * {repr(bg)}f * sig * tanhf(u * {repr(1.0/bu)}f) * {repr(bu)}f;")
  else:
    epilogue = ("unsigned long long dst = (unsigned long long)sh_slot[c] * O;\n"
                "      out[dst + o0] = v0 * sc;\n"
                "      if (has1) out[dst + o1] = v1 * sc;")
  src = hdr + _MOE_NVFP4_GROUPED_TMPL.format(
    name=name, O=O, h_out=h_out, I=I, x_share=x_share, d_mul=2.0 if use_hw else 1.0,
    fused_situ=int(fused_situ is not None), scale_param=scale_param, scale_load=scale_load,
    unpack_row0=unpack0, unpack_row1=unpack1, epilogue=epilogue)
  lib = _compile_cuda_fp4(dev, name, src)
  g0 = ceildiv(h_out, 4) if fused_situ is not None else ceildiv(O, 8)
  est_u = min(R, E)
  est = Estimates(ops=R * O * I * 2, mem=est_u * O * (I // 64 * 36) + x_rows * I * 4 + R * h_out * 4)
  out = Tensor.empty((R, h_out), dtype=dtypes.float32, device=dev)
  extra: list[Tensor] = [scale] if has_scale and scale is not None else []

  def fxn(*uops:UOp) -> UOp:
    lidx = UOp.special(128, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(max_tiles, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(w_packed, x, sorted_slots, tile_meta, tile_count, *extra, fxn=fxn)[0]

_MOE_FP8_GROUPED_TMPL = """
#include <cuda_fp8.h>
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out,
    const uint4* __restrict__ w_u4,
    const float* __restrict__ row_scale,
    const float* __restrict__ x,
    const int* __restrict__ sorted_slots,
    const int* __restrict__ tile_meta,
    const int* __restrict__ tile_count) {{
  constexpr int O = {O};
  constexpr int H_OUT = {h_out};
  constexpr int I = {I};
  constexpr int ROW_U4 = I / 16;
  constexpr int X_SHARE = {x_share};
  constexpr int FUSED_SITU = {fused_situ};
  constexpr int TILE_M = {tile_m};

  int tile_id = blockIdx.y;
  if (tile_id >= tile_count[0]) return;
  int tid = threadIdx.x;
  int warp_id = tid >> 5;
  int lane = tid & 31;
  int o0 = FUSED_SITU ? (blockIdx.x * 4 + warp_id) : ((blockIdx.x * 4 + warp_id) * 2);
  int o1 = FUSED_SITU ? (o0 + H_OUT) : (o0 + 1);
  if (FUSED_SITU ? (o0 >= H_OUT) : (o0 >= O)) return;
  bool has1 = FUSED_SITU ? true : (o1 < O);

  int eid = tile_meta[tile_id * 3 + 0];
  int start = tile_meta[tile_id * 3 + 1];
  int cnt = tile_meta[tile_id * 3 + 2];

  __shared__ int sh_slot[TILE_M];
  __shared__ int sh_xrow[TILE_M];
  if (tid < cnt) {{
    int sl = sorted_slots[start + tid];
    sh_slot[tid] = sl;
    sh_xrow[tid] = (X_SHARE == 1) ? sl : (sl / X_SHARE);
  }}
  __syncthreads();

  unsigned long long exp_off = (unsigned long long)eid * (unsigned long long)O * ROW_U4;
  const uint4* row0 = w_u4 + exp_off + (unsigned long long)o0 * ROW_U4;
  const uint4* row1 = has1 ? (w_u4 + exp_off + (unsigned long long)o1 * ROW_U4) : row0;

  float acc0[TILE_M], acc1[TILE_M];
  #pragma unroll
  for (int c = 0; c < TILE_M; c++) {{ acc0[c] = 0.0f; acc1[c] = 0.0f; }}

  for (int j = lane; j < ROW_U4; j += 32) {{
    uint4 w4 = row0[j];
    const __nv_fp8x2_e4m3* p = reinterpret_cast<const __nv_fp8x2_e4m3*>(&w4);
    float2 f0 = static_cast<float2>(p[0]), f1 = static_cast<float2>(p[1]);
    float2 f2 = static_cast<float2>(p[2]), f3 = static_cast<float2>(p[3]);
    float2 f4 = static_cast<float2>(p[4]), f5 = static_cast<float2>(p[5]);
    float2 f6 = static_cast<float2>(p[6]), f7 = static_cast<float2>(p[7]);
    #pragma unroll
    for (int c = 0; c < TILE_M; c++) {{
      if (c < cnt) {{
        const float4* xr4 = reinterpret_cast<const float4*>(x + (unsigned long long)sh_xrow[c] * I);
        float4 xa = xr4[j * 4 + 0], xb = xr4[j * 4 + 1], xc = xr4[j * 4 + 2], xd = xr4[j * 4 + 3];
        float s = f0.x * xa.x;
        s = fmaf(f0.y, xa.y, s); s = fmaf(f1.x, xa.z, s); s = fmaf(f1.y, xa.w, s);
        s = fmaf(f2.x, xb.x, s); s = fmaf(f2.y, xb.y, s); s = fmaf(f3.x, xb.z, s); s = fmaf(f3.y, xb.w, s);
        s = fmaf(f4.x, xc.x, s); s = fmaf(f4.y, xc.y, s); s = fmaf(f5.x, xc.z, s); s = fmaf(f5.y, xc.w, s);
        s = fmaf(f6.x, xd.x, s); s = fmaf(f6.y, xd.y, s); s = fmaf(f7.x, xd.z, s); s = fmaf(f7.y, xd.w, s);
        acc0[c] += s;
      }}
    }}
    if (has1) {{
      uint4 u4 = row1[j];
      const __nv_fp8x2_e4m3* q = reinterpret_cast<const __nv_fp8x2_e4m3*>(&u4);
      f0 = static_cast<float2>(q[0]); f1 = static_cast<float2>(q[1]);
      f2 = static_cast<float2>(q[2]); f3 = static_cast<float2>(q[3]);
      f4 = static_cast<float2>(q[4]); f5 = static_cast<float2>(q[5]);
      f6 = static_cast<float2>(q[6]); f7 = static_cast<float2>(q[7]);
      #pragma unroll
      for (int c = 0; c < TILE_M; c++) {{
        if (c < cnt) {{
          const float4* xr4 = reinterpret_cast<const float4*>(x + (unsigned long long)sh_xrow[c] * I);
          float4 xa = xr4[j * 4 + 0], xb = xr4[j * 4 + 1], xc = xr4[j * 4 + 2], xd = xr4[j * 4 + 3];
          float s = f0.x * xa.x;
          s = fmaf(f0.y, xa.y, s); s = fmaf(f1.x, xa.z, s); s = fmaf(f1.y, xa.w, s);
          s = fmaf(f2.x, xb.x, s); s = fmaf(f2.y, xb.y, s); s = fmaf(f3.x, xb.z, s); s = fmaf(f3.y, xb.w, s);
          s = fmaf(f4.x, xc.x, s); s = fmaf(f4.y, xc.y, s); s = fmaf(f5.x, xc.z, s); s = fmaf(f5.y, xc.w, s);
          s = fmaf(f6.x, xd.x, s); s = fmaf(f6.y, xd.y, s); s = fmaf(f7.x, xd.z, s); s = fmaf(f7.y, xd.w, s);
          acc1[c] += s;
        }}
      }}
    }}
  }}

  unsigned long long sc_off = (unsigned long long)eid * O;
  float sc0 = row_scale[sc_off + o0];
  float sc1 = has1 ? row_scale[sc_off + o1] : 0.0f;
  #pragma unroll
  for (int c = 0; c < TILE_M; c++) {{
    if (c < cnt) {{
      float v0 = acc0[c], v1 = acc1[c];
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {{
        v0 += __shfl_down_sync(0xffffffffu, v0, off);
        v1 += __shfl_down_sync(0xffffffffu, v1, off);
      }}
      if (lane == 0) {{
        {epilogue}
      }}
    }}
  }}
}}
"""

def cuda_moe_fp8_grouped(w_fp8:Tensor, row_scale:Tensor, x:Tensor, sel:Tensor, E:int, O:int, I:int, x_share:int,
                         pos_buf:Tensor|None=None, k_per_tok:int=8,
                         fused_situ:tuple[float, float]|None=None,
                         slot_mask:bool=False, slot_stride:int=0,
                         pre_sorted:tuple[Tensor, Tensor, Tensor, int, int]|None=None) -> Tensor:
  assert I % 16 == 0
  if fused_situ is not None: assert O % 2 == 0
  R = int(sel.numel())
  x_rows = int(x.shape[0])
  dev = w_fp8.device
  assert isinstance(dev, str)
  tile_m = 4 if (R <= 4 * k_per_tok) else 8
  if pre_sorted is not None:
    sorted_slots, tile_meta, tile_count, max_tiles, ps_tm = pre_sorted
    assert ps_tm == tile_m, f"pre_sorted tile_m={ps_tm} != expected {tile_m}"
  else:
    sorted_slots, tile_meta, tile_count, max_tiles = cuda_moe_group_sort(
      sel, E, tile_m, pos_buf=pos_buf, k_per_tok=k_per_tok, slot_mask=slot_mask, slot_stride=slot_stride)
  h_out = (O // 2) if fused_situ is not None else O
  name = f"cuda_moe_fp8_grp_{O}_{I}_{x_share}_{int(fused_situ is not None)}" + (f"_tm{tile_m}" if tile_m != 8 else "")
  if fused_situ is not None:
    bg, bu = float(fused_situ[0]), float(fused_situ[1])
    epilogue = (f"float g = v0 * sc0, u = v1 * sc1;\n"
                f"      float sig = 1.0f / (1.0f + expf(-g));\n"
                f"      out[(unsigned long long)sh_slot[c] * H_OUT + o0] = tanhf(g * {repr(1.0/bg)}f) * {repr(bg)}f * sig * tanhf(u * {repr(1.0/bu)}f) * {repr(bu)}f;")
  else:
    epilogue = ("unsigned long long dst = (unsigned long long)sh_slot[c] * O;\n"
                "      out[dst + o0] = v0 * sc0;\n"
                "      if (has1) out[dst + o1] = v1 * sc1;")
  src = _MOE_FP8_GROUPED_TMPL.format(
    name=name, O=O, h_out=h_out, I=I, x_share=x_share, fused_situ=int(fused_situ is not None), tile_m=tile_m, epilogue=epilogue)
  lib = _compile_cuda(dev, name, src)
  g0 = ceildiv(h_out, 4) if fused_situ is not None else ceildiv(O, 8)
  est_u = min(R, E)
  est = Estimates(ops=R * O * I * 2, mem=est_u * (O * I + O * 4) + x_rows * I * 4 + R * h_out * 4)
  out = Tensor.empty((R, h_out), dtype=dtypes.float32, device=dev)

  def fxn(out_u:UOp, w_u:UOp, sc_u:UOp, x_u:UOp, ss_u:UOp, tm_u:UOp, tc_u:UOp) -> UOp:
    lidx = UOp.special(128, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(max_tiles, "gidx1")
    sink = UOp.sink(out_u.base, w_u.base, sc_u.base, x_u.base, ss_u.base, tm_u.base, tc_u.base,
                    lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(w_fp8, row_scale, x, sorted_slots, tile_meta, tile_count, fxn=fxn)[0]

_MOE_NVFP4_GROUPED_TC_BODY = """
__device__ __forceinline__ float tc_decode_e4m3(unsigned int e) {{
  if (e == 0x7Fu) return 0.0f;
  if ((e & 0x78u) == 0u) return float(e & 7u) * (1.0f / 1024.0f);
  unsigned int bits = ((((e >> 3) & 0xFu) + 119u) << 23) | ((e & 7u) << 20);
  return __uint_as_float(bits);
}}
{fp4_helper}

extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out,
    const unsigned int* __restrict__ w_u32,
    const float* __restrict__ x,
    const int* __restrict__ sorted_slots,
    const int* __restrict__ tile_meta,
    const int* __restrict__ tile_count{scale_param}) {{
  constexpr int O = {O};
  constexpr int H_OUT = {h_out};
  constexpr int I = {I};
  constexpr int TILE_M = {tile_m};
  constexpr int MAX_MS = TILE_M / 16;
  constexpr int NUM_BLKS = I / 64;
  constexpr int ROW_U32 = NUM_BLKS * 9;
  constexpr int X_SHARE = {x_share};
  constexpr int FUSED_SITU = {fused_situ};

  int tile_id = blockIdx.y;
  if (tile_id >= tile_count[0]) return;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int gq = lane >> 2;
  int lt = lane & 3;

  int eid = tile_meta[tile_id * 3 + 0];
  int start = tile_meta[tile_id * 3 + 1];
  int cnt = tile_meta[tile_id * 3 + 2];
  int n_ms = (cnt + 15) >> 4;

  __shared__ int sh_slot[TILE_M];
  __shared__ int sh_xrow[TILE_M];
  __shared__ __align__(16) __nv_bfloat16 sh_x[TILE_M][68];
  __shared__ unsigned int sh_w[64][10];
  if (tid < cnt) {{
    int sl = sorted_slots[start + tid];
    sh_slot[tid] = sl;
    sh_xrow[tid] = (X_SHARE == 1) ? sl : (sl / X_SHARE);
  }}
  __syncthreads();

  int n0_cta = blockIdx.x * 64;
  int n_warp_rel = warp * 16;
  unsigned long long exp_off = (unsigned long long)eid * (unsigned long long)O * ROW_U32;
  int qw_off_rel = (lt < 2) ? 0 : 1;
  int qsh = (lt & 1) * 16;

  float dg0[MAX_MS][4], dg1[MAX_MS][4];
  #pragma unroll
  for (int ms = 0; ms < MAX_MS; ms++) {{
    dg0[ms][0] = dg0[ms][1] = dg0[ms][2] = dg0[ms][3] = 0.0f;
    dg1[ms][0] = dg1[ms][1] = dg1[ms][2] = dg1[ms][3] = 0.0f;
  }}
  float du0[FUSED_SITU ? MAX_MS : 1][4], du1[FUSED_SITU ? MAX_MS : 1][4];
  #pragma unroll
  for (int ms = 0; ms < (FUSED_SITU ? MAX_MS : 1); ms++) {{
    du0[ms][0] = du0[ms][1] = du0[ms][2] = du0[ms][3] = 0.0f;
    du1[ms][0] = du1[ms][1] = du1[ms][2] = du1[ms][3] = 0.0f;
  }}

  int x_vecs = cnt * 16;
  for (int blk_i = 0; blk_i < NUM_BLKS; blk_i++) {{
    int k0 = blk_i * 64;
    for (int idx = tid; idx < x_vecs; idx += 128) {{
      int mr = idx >> 4;
      int kc = (idx & 15) * 4;
      float4 xv = *reinterpret_cast<const float4*>(x + (unsigned long long)sh_xrow[mr] * I + k0 + kc);
      __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(&sh_x[mr][kc]);
      dst[0] = __floats2bfloat162_rn(xv.x, xv.y);
      dst[1] = __floats2bfloat162_rn(xv.z, xv.w);
    }}
    int pad_end = n_ms * 16 * 16;
    for (int idx = x_vecs + tid; idx < pad_end; idx += 128) {{
      int mr = idx >> 4;
      int kc = (idx & 15) * 4;
      __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(&sh_x[mr][kc]);
      __nv_bfloat162 z = __floats2bfloat162_rn(0.f, 0.f);
      dst[0] = z; dst[1] = z;
    }}

    int base = blk_i * 9;
    #pragma unroll
    for (int idx = tid; idx < 576; idx += 128) {{
      int nr = idx / 9;
      int c = idx - nr * 9;
      int gn = n0_cta + nr;
      sh_w[nr][c] = (gn < (FUSED_SITU ? H_OUT : O)) ? w_u32[exp_off + (unsigned long long)gn * ROW_U32 + base + c] : 0u;
    }}
    __syncthreads();

    unsigned int sc_word0 = sh_w[n_warp_rel + gq][0];
    unsigned int sc_word1 = sh_w[n_warp_rel + 8 + gq][0];
    #pragma unroll
    for (int sb = 0; sb < 4; sb++) {{
      int qidx = 1 + sb * 2 + qw_off_rel;
      float dsc0 = tc_decode_e4m3((sc_word0 >> (sb * 8)) & 0xFFu) * {d_mul}f;
      unsigned int qw0 = sh_w[n_warp_rel + gq][qidx];
      unsigned int b0_0, b1_0;
      {unpack_b0}
      float dsc1 = tc_decode_e4m3((sc_word1 >> (sb * 8)) & 0xFFu) * {d_mul}f;
      unsigned int qw1 = sh_w[n_warp_rel + 8 + gq][qidx];
      unsigned int b0_1, b1_1;
      {unpack_b1}
      for (int ms = 0; ms < n_ms; ms++) {{
        const unsigned int* sx0 = reinterpret_cast<const unsigned int*>(&sh_x[ms * 16 + gq][sb * 16]);
        const unsigned int* sx1 = reinterpret_cast<const unsigned int*>(&sh_x[ms * 16 + gq + 8][sb * 16]);
        unsigned int a0 = sx0[lt], a1 = sx1[lt], a2 = sx0[4 + lt], a3 = sx1[4 + lt];
        tc_mma_m16n8k16(dg0[ms], a0, a1, a2, a3, b0_0, b1_0);
        tc_mma_m16n8k16(dg1[ms], a0, a1, a2, a3, b0_1, b1_1);
      }}
    }}

    if (FUSED_SITU) {{
      __syncthreads();
      #pragma unroll
      for (int idx = tid; idx < 576; idx += 128) {{
        int nr = idx / 9;
        int c = idx - nr * 9;
        int gn = n0_cta + H_OUT + nr;
        sh_w[nr][c] = (gn < O) ? w_u32[exp_off + (unsigned long long)gn * ROW_U32 + base + c] : 0u;
      }}
      __syncthreads();
      sc_word0 = sh_w[n_warp_rel + gq][0];
      sc_word1 = sh_w[n_warp_rel + 8 + gq][0];
      #pragma unroll
      for (int sb = 0; sb < 4; sb++) {{
        int qidx = 1 + sb * 2 + qw_off_rel;
        float dsc0 = tc_decode_e4m3((sc_word0 >> (sb * 8)) & 0xFFu) * {d_mul}f;
        unsigned int qw0 = sh_w[n_warp_rel + gq][qidx];
        unsigned int b0_0, b1_0;
        {unpack_b0}
        float dsc1 = tc_decode_e4m3((sc_word1 >> (sb * 8)) & 0xFFu) * {d_mul}f;
        unsigned int qw1 = sh_w[n_warp_rel + 8 + gq][qidx];
        unsigned int b0_1, b1_1;
        {unpack_b1}
        for (int ms = 0; ms < n_ms; ms++) {{
          const unsigned int* sx0 = reinterpret_cast<const unsigned int*>(&sh_x[ms * 16 + gq][sb * 16]);
          const unsigned int* sx1 = reinterpret_cast<const unsigned int*>(&sh_x[ms * 16 + gq + 8][sb * 16]);
          unsigned int a0 = sx0[lt], a1 = sx1[lt], a2 = sx0[4 + lt], a3 = sx1[4 + lt];
          tc_mma_m16n8k16(du0[ms], a0, a1, a2, a3, b0_0, b1_0);
          tc_mma_m16n8k16(du1[ms], a0, a1, a2, a3, b0_1, b1_1);
        }}
      }}
    }}
    __syncthreads();
  }}

  float esc = {scale_load};
  int c0 = n0_cta + n_warp_rel + 2 * lt;
  int c1 = n0_cta + n_warp_rel + 8 + 2 * lt;
  for (int ms = 0; ms < n_ms; ms++) {{
    int mr0 = ms * 16 + gq;
    int mr1 = mr0 + 8;
    {epilogue}
  }}
}}
"""

def cuda_moe_nvfp4_grouped_tc(w_packed:Tensor, x:Tensor, sel:Tensor, E:int, O:int, I:int, x_share:int,
                              scale:Tensor|None=None, pos_buf:Tensor|None=None, k_per_tok:int=8,
                              fused_situ:tuple[float, float]|None=None) -> Tensor:
  assert I % 64 == 0 and w_packed.uop.contiguous_view_offset() == 0
  if fused_situ is not None: assert O % 2 == 0
  R = int(sel.numel())
  x_rows = int(x.shape[0])
  dev = w_packed.device
  assert isinstance(dev, str)
  M_est = R // max(k_per_tok, 1)
  tile_m = 64 if M_est >= 32 else 16
  use_hw = _supports_hw_fp4(dev)
  sorted_slots, tile_meta, tile_count, max_tiles = cuda_moe_group_sort(sel, E, tile_m, pos_buf=pos_buf, k_per_tok=k_per_tok)
  has_scale = scale is not None
  h_out = (O // 2) if fused_situ is not None else O
  name = f"cuda_moe_nvfp4_tc_{O}_{I}_{x_share}_{tile_m}_{int(has_scale)}_{int(use_hw)}_{int(fused_situ is not None)}"
  scale_param = ",\n    const float* __restrict__ exp_scale" if has_scale else ""
  scale_load = "exp_scale[eid]" if has_scale else "1.0f"
  if use_hw:
    fp4_helper = _HW_FP4_HELPER
    unpack_b0 = ("float2 fa0 = hw_fp4x2_to_f2((qw0 >> qsh) & 0xFFu), fb0 = hw_fp4x2_to_f2((qw0 >> (qsh + 8)) & 0xFFu);\n"
                 "      b0_0 = tc_pack_bf16x2(fa0.x * dsc0, fb0.x * dsc0); b1_0 = tc_pack_bf16x2(fa0.y * dsc0, fb0.y * dsc0);")
    unpack_b1 = ("float2 fa1 = hw_fp4x2_to_f2((qw1 >> qsh) & 0xFFu), fb1 = hw_fp4x2_to_f2((qw1 >> (qsh + 8)) & 0xFFu);\n"
                 "      b0_1 = tc_pack_bf16x2(fa1.x * dsc1, fb1.x * dsc1); b1_1 = tc_pack_bf16x2(fa1.y * dsc1, fb1.y * dsc1);")
  else:
    fp4_helper = ("__device__ __forceinline__ float tc_decode_fp4(unsigned int nib) {\n"
                  "  unsigned int m = nib & 7u;\n"
                  "  int mag = (m < 4u) ? int(m) : int((4u + ((m & 1u) << 1)) << ((m >> 1) - 2u));\n"
                  "  return (nib & 8u) ? -float(mag) : float(mag);\n}")
    unpack_b0 = ("b0_0 = tc_pack_bf16x2(tc_decode_fp4((qw0 >> qsh) & 15u) * dsc0, tc_decode_fp4((qw0 >> (qsh + 8)) & 15u) * dsc0);\n"
                 "      b1_0 = tc_pack_bf16x2(tc_decode_fp4((qw0 >> (qsh + 4)) & 15u) * dsc0, tc_decode_fp4((qw0 >> (qsh + 12)) & 15u) * dsc0);")
    unpack_b1 = ("b0_1 = tc_pack_bf16x2(tc_decode_fp4((qw1 >> qsh) & 15u) * dsc1, tc_decode_fp4((qw1 >> (qsh + 8)) & 15u) * dsc1);\n"
                 "      b1_1 = tc_pack_bf16x2(tc_decode_fp4((qw1 >> (qsh + 4)) & 15u) * dsc1, tc_decode_fp4((qw1 >> (qsh + 12)) & 15u) * dsc1);")
  if fused_situ is not None:
    bg, bu = float(fused_situ[0]), float(fused_situ[1])
    ib_g, ib_u = repr(1.0 / bg), repr(1.0 / bu)
    bg_s, bu_s = repr(bg), repr(bu)
    epilogue = (
      f"auto situ_fn = [&](float g, float u) -> float {{\n"
      f"      float sig = 1.0f / (1.0f + expf(-g));\n"
      f"      return tanhf(g * {ib_g}f) * {bg_s}f * sig * tanhf(u * {ib_u}f) * {bu_s}f;\n"
      f"    }};\n"
      f"    if (mr0 < cnt) {{\n"
      f"      unsigned long long dst = (unsigned long long)sh_slot[mr0] * H_OUT;\n"
      f"      if (c0 < H_OUT)     out[dst + c0]     = situ_fn(dg0[ms][0] * esc, du0[ms][0] * esc);\n"
      f"      if (c0 + 1 < H_OUT) out[dst + c0 + 1] = situ_fn(dg0[ms][1] * esc, du0[ms][1] * esc);\n"
      f"      if (c1 < H_OUT)     out[dst + c1]     = situ_fn(dg1[ms][0] * esc, du1[ms][0] * esc);\n"
      f"      if (c1 + 1 < H_OUT) out[dst + c1 + 1] = situ_fn(dg1[ms][1] * esc, du1[ms][1] * esc);\n"
      f"    }}\n"
      f"    if (mr1 < cnt) {{\n"
      f"      unsigned long long dst = (unsigned long long)sh_slot[mr1] * H_OUT;\n"
      f"      if (c0 < H_OUT)     out[dst + c0]     = situ_fn(dg0[ms][2] * esc, du0[ms][2] * esc);\n"
      f"      if (c0 + 1 < H_OUT) out[dst + c0 + 1] = situ_fn(dg0[ms][3] * esc, du0[ms][3] * esc);\n"
      f"      if (c1 < H_OUT)     out[dst + c1]     = situ_fn(dg1[ms][2] * esc, du1[ms][2] * esc);\n"
      f"      if (c1 + 1 < H_OUT) out[dst + c1 + 1] = situ_fn(dg1[ms][3] * esc, du1[ms][3] * esc);\n"
      f"    }}"
    )
  else:
    epilogue = (
      "if (mr0 < cnt) {\n"
      "      unsigned long long dst = (unsigned long long)sh_slot[mr0] * O;\n"
      "      if (c0 < O)     out[dst + c0]     = dg0[ms][0] * esc;\n"
      "      if (c0 + 1 < O) out[dst + c0 + 1] = dg0[ms][1] * esc;\n"
      "      if (c1 < O)     out[dst + c1]     = dg1[ms][0] * esc;\n"
      "      if (c1 + 1 < O) out[dst + c1 + 1] = dg1[ms][1] * esc;\n"
      "    }\n"
      "    if (mr1 < cnt) {\n"
      "      unsigned long long dst = (unsigned long long)sh_slot[mr1] * O;\n"
      "      if (c0 < O)     out[dst + c0]     = dg0[ms][2] * esc;\n"
      "      if (c0 + 1 < O) out[dst + c0 + 1] = dg0[ms][3] * esc;\n"
      "      if (c1 < O)     out[dst + c1]     = dg1[ms][2] * esc;\n"
      "      if (c1 + 1 < O) out[dst + c1 + 1] = dg1[ms][3] * esc;\n"
      "    }"
    )
  src = _TC_MMA_HELPER + _MOE_NVFP4_GROUPED_TC_BODY.format(
    name=name, O=O, h_out=h_out, I=I, tile_m=tile_m, x_share=x_share, d_mul=2.0 if use_hw else 1.0,
    fused_situ=int(fused_situ is not None), fp4_helper=fp4_helper, scale_param=scale_param,
    scale_load=scale_load, unpack_b0=unpack_b0, unpack_b1=unpack_b1, epilogue=epilogue)
  lib = _compile_cuda_fp4(dev, name, src)
  g0 = ceildiv(h_out, 64)
  est_u = min(R, E)
  est = Estimates(ops=R * O * I * 2, mem=est_u * O * (I // 64 * 36) + x_rows * I * 4 + R * h_out * 4)
  out = Tensor.empty((R, h_out), dtype=dtypes.float32, device=dev)
  extra: list[Tensor] = [scale] if has_scale and scale is not None else []

  def fxn(*uops:UOp) -> UOp:
    lidx = UOp.special(128, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(max_tiles, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(w_packed, x, sorted_slots, tile_meta, tile_count, *extra, fxn=fxn)[0]

_MOE_FP8_GROUPED_TC_SITU_BODY = """
#include <cuda_fp8.h>
extern "C" __global__ void __launch_bounds__({threads}) {name}(
    {out_ct}* __restrict__ out,
    const uint4* __restrict__ w_u4,
    const float* __restrict__ row_scale,
    const uint4* __restrict__ x_u4,
    const int* __restrict__ sorted_slots,
    const int* __restrict__ tile_meta,
    const int* __restrict__ tile_count) {{
  constexpr int O = {O};
  constexpr int H_OUT = {h_out};
  constexpr int I = {I};
  constexpr int NUM_BLKS = I / 64;
  constexpr int ROW_U4 = I / 16;
  constexpr int ROW_XU4 = I / 8;
  constexpr int X_SHARE = {x_share};
  constexpr int TILE_M = {tile_m};
  constexpr int HALF_M = TILE_M / 2;
  constexpr int OUT_F16 = {out_f16};

  int tile_id = blockIdx.y;
  if (tile_id >= tile_count[0]) return;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int wm = warp >> 2;  // 0..1 (TILE_M=64) or 0..2 (TILE_M=96)
  int wn = warp & 3;   // 0..3 (16 out cols = 16 gate + 16 up per warp)
  int gq = lane >> 2;
  int lt = lane & 3;

  int eid = tile_meta[tile_id * 3 + 0];
  int start = tile_meta[tile_id * 3 + 1];
  int cnt = tile_meta[tile_id * 3 + 2];

  __shared__ int sh_slot[TILE_M];
  __shared__ int sh_xrow[TILE_M];
  __shared__ __align__(16) __half sh_x[TILE_M][72];
  __shared__ __align__(16) __half sh_w[128][72];
  if (tid < TILE_M) {{
    if (tid < cnt) {{
      int sl = sorted_slots[start + tid];
      sh_slot[tid] = sl;
      sh_xrow[tid] = (X_SHARE == 1) ? sl : (sl / X_SHARE);
    }} else {{
      sh_slot[tid] = -1;
      sh_xrow[tid] = -1;
    }}
  }}
  __syncthreads();

  int n0_cta = blockIdx.x * 64;
  unsigned long long exp_off = (unsigned long long)eid * (unsigned long long)O * ROW_U4;

  float dg[2][2][4], du[2][2][4];
  #pragma unroll
  for (int mi = 0; mi < 2; mi++)
    #pragma unroll
    for (int ni = 0; ni < 2; ni++) {{
      dg[mi][ni][0] = dg[mi][ni][1] = dg[mi][ni][2] = dg[mi][ni][3] = 0.0f;
      du[mi][ni][0] = du[mi][ni][1] = du[mi][ni][2] = du[mi][ni][3] = 0.0f;
    }}

  int mr0 = tid >> 3;
  int mr1 = mr0 + HALF_M;
  int kc8 = tid & 7;
  int xr0 = sh_xrow[mr0];
  int xr1 = sh_xrow[mr1];
  int nr = tid >> 2;    // 0..63 (for warp < 8)
  int c4 = tid & 3;     // 0..3
  int gn_g = n0_cta + nr;
  int gn_u = gn_g + H_OUT;
  __half2 hz = __floats2half2_rn(0.0f, 0.0f);

  uint4 xv0_n = (xr0 >= 0) ? x_u4[(unsigned long long)xr0 * ROW_XU4 + kc8] : make_uint4(0u, 0u, 0u, 0u);
  uint4 xv1_n = (xr1 >= 0) ? x_u4[(unsigned long long)xr1 * ROW_XU4 + kc8] : make_uint4(0u, 0u, 0u, 0u);
  uint4 wg_n = (warp < 8 && gn_g < H_OUT) ? w_u4[exp_off + (unsigned long long)gn_g * ROW_U4 + c4] : make_uint4(0u, 0u, 0u, 0u);
  uint4 wu_n = (warp < 8 && gn_g < H_OUT) ? w_u4[exp_off + (unsigned long long)gn_u * ROW_U4 + c4] : make_uint4(0u, 0u, 0u, 0u);

  for (int blk_i = 0; blk_i < NUM_BLKS; blk_i++) {{
    *reinterpret_cast<uint4*>(&sh_x[mr0][kc8 * 8]) = xv0_n;
    *reinterpret_cast<uint4*>(&sh_x[mr1][kc8 * 8]) = xv1_n;
    if (warp < 8) {{
      __half2* dst_g = reinterpret_cast<__half2*>(&sh_w[nr][c4 * 16]);
      __half2* dst_u = reinterpret_cast<__half2*>(&sh_w[64 + nr][c4 * 16]);
      if (gn_g < H_OUT) {{
        const __nv_fp8x2_storage_t* pg = reinterpret_cast<const __nv_fp8x2_storage_t*>(&wg_n);
        const __nv_fp8x2_storage_t* pu = reinterpret_cast<const __nv_fp8x2_storage_t*>(&wu_n);
        #pragma unroll
        for (int e = 0; e < 8; e++) {{
          __half2_raw hrg = __nv_cvt_fp8x2_to_halfraw2(pg[e], __NV_E4M3);
          __half2_raw hru = __nv_cvt_fp8x2_to_halfraw2(pu[e], __NV_E4M3);
          dst_g[e] = *reinterpret_cast<__half2*>(&hrg);
          dst_u[e] = *reinterpret_cast<__half2*>(&hru);
        }}
      }} else {{
        #pragma unroll
        for (int e = 0; e < 8; e++) {{ dst_g[e] = hz; dst_u[e] = hz; }}
      }}
    }}
    __syncthreads();

    int nb = blk_i + 1;
    if (nb < NUM_BLKS) {{
      xv0_n = (xr0 >= 0) ? x_u4[(unsigned long long)xr0 * ROW_XU4 + nb * 8 + kc8] : make_uint4(0u, 0u, 0u, 0u);
      xv1_n = (xr1 >= 0) ? x_u4[(unsigned long long)xr1 * ROW_XU4 + nb * 8 + kc8] : make_uint4(0u, 0u, 0u, 0u);
      if (warp < 8 && gn_g < H_OUT) {{
        wg_n = w_u4[exp_off + (unsigned long long)gn_g * ROW_U4 + nb * 4 + c4];
        wu_n = w_u4[exp_off + (unsigned long long)gn_u * ROW_U4 + nb * 4 + c4];
      }}
    }}

    #pragma unroll
    for (int ks = 0; ks < 4; ks++) {{
      unsigned int a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
      ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, &sh_x[wm * 32 + (lane & 15)][ks * 16 + ((lane >> 4) * 8)]);
      ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, &sh_x[wm * 32 + 16 + (lane & 15)][ks * 16 + ((lane >> 4) * 8)]);
      #pragma unroll
      for (int ni = 0; ni < 2; ni++) {{
        unsigned int bg0, bg1, bu0, bu1;
        ldmatrix_x2(bg0, bg1, &sh_w[wn * 16 + ni * 8 + (lane & 7)][ks * 16 + (((lane >> 3) & 1) * 8)]);
        ldmatrix_x2(bu0, bu1, &sh_w[64 + wn * 16 + ni * 8 + (lane & 7)][ks * 16 + (((lane >> 3) & 1) * 8)]);
        tc_mma_m16n8k16_f16(dg[0][ni], a0_0, a1_0, a2_0, a3_0, bg0, bg1);
        tc_mma_m16n8k16_f16(dg[1][ni], a0_1, a1_1, a2_1, a3_1, bg0, bg1);
        tc_mma_m16n8k16_f16(du[0][ni], a0_0, a1_0, a2_0, a3_0, bu0, bu1);
        tc_mma_m16n8k16_f16(du[1][ni], a0_1, a1_1, a2_1, a3_1, bu0, bu1);
      }}
    }}
    if (nb < NUM_BLKS) __syncthreads();
  }}

  unsigned long long sc_off = (unsigned long long)eid * O;
  auto situ_fn = [&](float g, float u) -> float {{
    float sig = 1.0f / (1.0f + expf(-g));
    return tanhf(g * {ib_g}f) * {bg_s}f * sig * tanhf(u * {ib_u}f) * {bu_s}f;
  }};
  #pragma unroll
  for (int mi = 0; mi < 2; mi++) {{
    int lm0 = wm * 32 + mi * 16 + gq;
    int lm1 = lm0 + 8;
    int tok0 = sh_slot[lm0];
    int tok1 = sh_slot[lm1];
    #pragma unroll
    for (int ni = 0; ni < 2; ni++) {{
      int col = n0_cta + wn * 16 + ni * 8 + 2 * lt;
      float sg0 = (col < H_OUT) ? row_scale[sc_off + col] : 0.f;
      float sg1 = (col + 1 < H_OUT) ? row_scale[sc_off + col + 1] : 0.f;
      float su0 = (col < H_OUT) ? row_scale[sc_off + H_OUT + col] : 0.f;
      float su1 = (col + 1 < H_OUT) ? row_scale[sc_off + H_OUT + col + 1] : 0.f;
      if (tok0 >= 0) {{
        unsigned long long dst = (unsigned long long)tok0 * H_OUT;
        if constexpr (OUT_F16 == 1) {{
          float v0 = (col < H_OUT) ? situ_fn(dg[mi][ni][0] * sg0, du[mi][ni][0] * su0) : 0.f;
          float v1 = (col + 1 < H_OUT) ? situ_fn(dg[mi][ni][1] * sg1, du[mi][ni][1] * su1) : 0.f;
          if constexpr ((H_OUT & 1) == 0) {{
            if (col < H_OUT) *reinterpret_cast<__half2*>(&out[dst + col]) = __floats2half2_rn(clamp_f16(v0), clamp_f16(v1));
          }} else {{
            if (col < H_OUT) out[dst + col] = __float2half_rn(clamp_f16(v0));
            if (col + 1 < H_OUT) out[dst + col + 1] = __float2half_rn(clamp_f16(v1));
          }}
        }} else {{
          if (col < H_OUT)     out[dst + col]     = situ_fn(dg[mi][ni][0] * sg0, du[mi][ni][0] * su0);
          if (col + 1 < H_OUT) out[dst + col + 1] = situ_fn(dg[mi][ni][1] * sg1, du[mi][ni][1] * su1);
        }}
      }}
      if (tok1 >= 0) {{
        unsigned long long dst = (unsigned long long)tok1 * H_OUT;
        if constexpr (OUT_F16 == 1) {{
          float v0 = (col < H_OUT) ? situ_fn(dg[mi][ni][2] * sg0, du[mi][ni][2] * su0) : 0.f;
          float v1 = (col + 1 < H_OUT) ? situ_fn(dg[mi][ni][3] * sg1, du[mi][ni][3] * su1) : 0.f;
          if constexpr ((H_OUT & 1) == 0) {{
            if (col < H_OUT) *reinterpret_cast<__half2*>(&out[dst + col]) = __floats2half2_rn(clamp_f16(v0), clamp_f16(v1));
          }} else {{
            if (col < H_OUT) out[dst + col] = __float2half_rn(clamp_f16(v0));
            if (col + 1 < H_OUT) out[dst + col + 1] = __float2half_rn(clamp_f16(v1));
          }}
        }} else {{
          if (col < H_OUT)     out[dst + col]     = situ_fn(dg[mi][ni][2] * sg0, du[mi][ni][2] * su0);
          if (col + 1 < H_OUT) out[dst + col + 1] = situ_fn(dg[mi][ni][3] * sg1, du[mi][ni][3] * su1);
        }}
      }}
    }}
  }}
}}
"""

_MOE_FP8_GROUPED_TC_PLAIN_BODY = """
#include <cuda_fp8.h>
extern "C" __global__ void __launch_bounds__({threads}) {name}(
    float* __restrict__ out,
    const uint4* __restrict__ w_u4,
    const float* __restrict__ row_scale,
    const uint4* __restrict__ x_u4,
    const int* __restrict__ sorted_slots,
    const int* __restrict__ tile_meta,
    const int* __restrict__ tile_count{probs_param}) {{
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int NUM_BLKS = I / 64;
  constexpr int ROW_U4 = I / 16;
  constexpr int ROW_XU4 = I / 8;
  constexpr int X_SHARE = {x_share};
  constexpr int TILE_M = {tile_m};
  constexpr int HALF_M = TILE_M / 2;
  constexpr int FUSE_PROBS = {fuse_probs};
  constexpr int K_PER_TOK = {k_per_tok};

  int tile_id = blockIdx.y;
  if (tile_id >= tile_count[0]) return;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int wm = warp >> 2;  // 0..1 (TILE_M=64) or 0..2 (TILE_M=96)
  int wn = warp & 3;   // 0..3 (32 N-cols per warp -> 128 cols/CTA)
  int gq = lane >> 2;
  int lt = lane & 3;

  int eid = tile_meta[tile_id * 3 + 0];
  int start = tile_meta[tile_id * 3 + 1];
  int cnt = tile_meta[tile_id * 3 + 2];

  __shared__ int sh_slot[TILE_M];
  __shared__ int sh_xrow[TILE_M];
  __shared__ float sh_prob[TILE_M];
  __shared__ __align__(16) __half sh_x[TILE_M][72];
  __shared__ __align__(16) __half sh_w[128][72];
  if (tid < TILE_M) {{
    if (tid < cnt) {{
      int sl = sorted_slots[start + tid];
      sh_slot[tid] = sl;
      sh_xrow[tid] = (X_SHARE == 1) ? sl : (sl / X_SHARE);
      sh_prob[tid] = {prob_load};
    }} else {{
      sh_slot[tid] = -1;
      sh_xrow[tid] = -1;
      sh_prob[tid] = 0.0f;
    }}
  }}
  __syncthreads();

  int n0_cta = blockIdx.x * 128;
  unsigned long long exp_off = (unsigned long long)eid * (unsigned long long)O * ROW_U4;

  float d[2][4][4];
  #pragma unroll
  for (int mi = 0; mi < 2; mi++)
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) d[mi][ni][0] = d[mi][ni][1] = d[mi][ni][2] = d[mi][ni][3] = 0.0f;

  int mr0 = tid >> 3;
  int mr1 = mr0 + HALF_M;
  int kc8 = tid & 7;
  int xr0 = sh_xrow[mr0];
  int xr1 = sh_xrow[mr1];
  int nr0 = tid >> 2;   // 0..63 (for warp < 8)
  int c4 = tid & 3;     // 0..3
  int gn0 = n0_cta + nr0;
  int gn1 = gn0 + 64;
  __half2 hz = __floats2half2_rn(0.0f, 0.0f);

  uint4 xv0_n = (xr0 >= 0) ? x_u4[(unsigned long long)xr0 * ROW_XU4 + kc8] : make_uint4(0u, 0u, 0u, 0u);
  uint4 xv1_n = (xr1 >= 0) ? x_u4[(unsigned long long)xr1 * ROW_XU4 + kc8] : make_uint4(0u, 0u, 0u, 0u);
  uint4 w0_n = (warp < 8 && gn0 < O) ? w_u4[exp_off + (unsigned long long)gn0 * ROW_U4 + c4] : make_uint4(0u, 0u, 0u, 0u);
  uint4 w1_n = (warp < 8 && gn1 < O) ? w_u4[exp_off + (unsigned long long)gn1 * ROW_U4 + c4] : make_uint4(0u, 0u, 0u, 0u);

  for (int blk_i = 0; blk_i < NUM_BLKS; blk_i++) {{
    *reinterpret_cast<uint4*>(&sh_x[mr0][kc8 * 8]) = xv0_n;
    *reinterpret_cast<uint4*>(&sh_x[mr1][kc8 * 8]) = xv1_n;
    if (warp < 8) {{
      __half2* dst0 = reinterpret_cast<__half2*>(&sh_w[nr0][c4 * 16]);
      __half2* dst1 = reinterpret_cast<__half2*>(&sh_w[64 + nr0][c4 * 16]);
      if (gn0 < O) {{
        const __nv_fp8x2_storage_t* p0 = reinterpret_cast<const __nv_fp8x2_storage_t*>(&w0_n);
        #pragma unroll
        for (int e = 0; e < 8; e++) {{
          __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(p0[e], __NV_E4M3);
          dst0[e] = *reinterpret_cast<__half2*>(&hr);
        }}
      }} else {{
        #pragma unroll
        for (int e = 0; e < 8; e++) dst0[e] = hz;
      }}
      if (gn1 < O) {{
        const __nv_fp8x2_storage_t* p1 = reinterpret_cast<const __nv_fp8x2_storage_t*>(&w1_n);
        #pragma unroll
        for (int e = 0; e < 8; e++) {{
          __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(p1[e], __NV_E4M3);
          dst1[e] = *reinterpret_cast<__half2*>(&hr);
        }}
      }} else {{
        #pragma unroll
        for (int e = 0; e < 8; e++) dst1[e] = hz;
      }}
    }}
    __syncthreads();

    int nb = blk_i + 1;
    if (nb < NUM_BLKS) {{
      xv0_n = (xr0 >= 0) ? x_u4[(unsigned long long)xr0 * ROW_XU4 + nb * 8 + kc8] : make_uint4(0u, 0u, 0u, 0u);
      xv1_n = (xr1 >= 0) ? x_u4[(unsigned long long)xr1 * ROW_XU4 + nb * 8 + kc8] : make_uint4(0u, 0u, 0u, 0u);
      if (warp < 8) {{
        if (gn0 < O) w0_n = w_u4[exp_off + (unsigned long long)gn0 * ROW_U4 + nb * 4 + c4];
        if (gn1 < O) w1_n = w_u4[exp_off + (unsigned long long)gn1 * ROW_U4 + nb * 4 + c4];
      }}
    }}

    #pragma unroll
    for (int ks = 0; ks < 4; ks++) {{
      unsigned int a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
      ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, &sh_x[wm * 32 + (lane & 15)][ks * 16 + ((lane >> 4) * 8)]);
      ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, &sh_x[wm * 32 + 16 + (lane & 15)][ks * 16 + ((lane >> 4) * 8)]);
      #pragma unroll
      for (int ni = 0; ni < 4; ni++) {{
        unsigned int b0, b1;
        ldmatrix_x2(b0, b1, &sh_w[wn * 32 + ni * 8 + (lane & 7)][ks * 16 + (((lane >> 3) & 1) * 8)]);
        tc_mma_m16n8k16_f16(d[0][ni], a0_0, a1_0, a2_0, a3_0, b0, b1);
        tc_mma_m16n8k16_f16(d[1][ni], a0_1, a1_1, a2_1, a3_1, b0, b1);
      }}
    }}
    if (nb < NUM_BLKS) __syncthreads();
  }}

  unsigned long long sc_off = (unsigned long long)eid * O;
  #pragma unroll
  for (int mi = 0; mi < 2; mi++) {{
    int lm0 = wm * 32 + mi * 16 + gq;
    int lm1 = lm0 + 8;
    int tok0 = sh_slot[lm0];
    int tok1 = sh_slot[lm1];
    float p0 = sh_prob[lm0];
    float p1 = sh_prob[lm1];
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) {{
      int col = n0_cta + wn * 32 + ni * 8 + 2 * lt;
      float sc0 = (col < O) ? row_scale[sc_off + col] : 0.f;
      float sc1 = (col + 1 < O) ? row_scale[sc_off + col + 1] : 0.f;
      if (tok0 >= 0) {{
        if constexpr (FUSE_PROBS == 1) {{
          unsigned long long dst = (unsigned long long)(tok0 / K_PER_TOK) * O;
          if (col < O)     atomicAdd(&out[dst + col],     d[mi][ni][0] * sc0 * p0);
          if (col + 1 < O) atomicAdd(&out[dst + col + 1], d[mi][ni][1] * sc1 * p0);
        }} else {{
          unsigned long long dst = (unsigned long long)tok0 * O;
          if (col < O)     out[dst + col]     = d[mi][ni][0] * sc0;
          if (col + 1 < O) out[dst + col + 1] = d[mi][ni][1] * sc1;
        }}
      }}
      if (tok1 >= 0) {{
        if constexpr (FUSE_PROBS == 1) {{
          unsigned long long dst = (unsigned long long)(tok1 / K_PER_TOK) * O;
          if (col < O)     atomicAdd(&out[dst + col],     d[mi][ni][2] * sc0 * p1);
          if (col + 1 < O) atomicAdd(&out[dst + col + 1], d[mi][ni][3] * sc1 * p1);
        }} else {{
          unsigned long long dst = (unsigned long long)tok1 * O;
          if (col < O)     out[dst + col]     = d[mi][ni][2] * sc0;
          if (col + 1 < O) out[dst + col + 1] = d[mi][ni][3] * sc1;
        }}
      }}
    }}
  }}
}}
"""

_MOE_FP8_GROUPED_TC_TM16_SITU_BODY = """
#include <cuda_fp8.h>
extern "C" __global__ void __launch_bounds__({threads}, 2) {name}(
    {out_ct}* __restrict__ out,
    const uint4* __restrict__ w_u4,
    const float* __restrict__ row_scale,
    const uint4* __restrict__ x_u4,
    const int* __restrict__ sorted_slots,
    const int* __restrict__ tile_meta,
    const int* __restrict__ tile_count) {{
  constexpr int O = {O};
  constexpr int H_OUT = {h_out};
  constexpr int I = {I};
  constexpr int NUM_BLKS = I / 64;
  constexpr int ROW_U4 = I / 16;
  constexpr int ROW_XU4 = I / 8;
  constexpr int X_SHARE = {x_share};
  constexpr int OUT_F16 = {out_f16};

  int tile_id = blockIdx.y;
  if (tile_id >= tile_count[0]) return;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int gq = lane >> 2;
  int lt = lane & 3;

  int eid = tile_meta[tile_id * 3 + 0];
  int start = tile_meta[tile_id * 3 + 1];
  int cnt = tile_meta[tile_id * 3 + 2];

  __shared__ int sh_slot[16];
  __shared__ int sh_xrow[16];
  __shared__ __align__(16) __half sh_x[16][72];
  __shared__ __align__(16) __half sh_w[128][72];
  if (tid < 16) {{
    if (tid < cnt) {{
      int sl = sorted_slots[start + tid];
      sh_slot[tid] = sl;
      sh_xrow[tid] = (X_SHARE == 1) ? sl : (sl / X_SHARE);
    }} else {{
      sh_slot[tid] = -1;
      sh_xrow[tid] = -1;
    }}
  }}
  __syncthreads();

  int n0_cta = blockIdx.x * 64;
  unsigned long long exp_off = (unsigned long long)eid * (unsigned long long)O * ROW_U4;

  float dg[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
  float du[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};

  int mr = tid >> 3;
  int kc8 = tid & 7;
  int xr = (tid < 128) ? sh_xrow[mr] : -1;
  int nr = tid >> 2;
  int c4 = tid & 3;
  int gn_g = n0_cta + nr;
  int gn_u = gn_g + H_OUT;
  __half2 hz = __floats2half2_rn(0.0f, 0.0f);

  uint4 xv_n = (xr >= 0) ? x_u4[(unsigned long long)xr * ROW_XU4 + kc8] : make_uint4(0u, 0u, 0u, 0u);
  uint4 wg_n = (gn_g < H_OUT) ? w_u4[exp_off + (unsigned long long)gn_g * ROW_U4 + c4] : make_uint4(0u, 0u, 0u, 0u);
  uint4 wu_n = (gn_g < H_OUT) ? w_u4[exp_off + (unsigned long long)gn_u * ROW_U4 + c4] : make_uint4(0u, 0u, 0u, 0u);

  for (int blk_i = 0; blk_i < NUM_BLKS; blk_i++) {{
    if (tid < 128) *reinterpret_cast<uint4*>(&sh_x[mr][kc8 * 8]) = xv_n;
    {{
      __half2* dst_g = reinterpret_cast<__half2*>(&sh_w[nr][c4 * 16]);
      __half2* dst_u = reinterpret_cast<__half2*>(&sh_w[64 + nr][c4 * 16]);
      if (gn_g < H_OUT) {{
        const __nv_fp8x2_storage_t* pg = reinterpret_cast<const __nv_fp8x2_storage_t*>(&wg_n);
        const __nv_fp8x2_storage_t* pu = reinterpret_cast<const __nv_fp8x2_storage_t*>(&wu_n);
        #pragma unroll
        for (int e = 0; e < 8; e++) {{
          __half2_raw hrg = __nv_cvt_fp8x2_to_halfraw2(pg[e], __NV_E4M3);
          __half2_raw hru = __nv_cvt_fp8x2_to_halfraw2(pu[e], __NV_E4M3);
          dst_g[e] = *reinterpret_cast<__half2*>(&hrg);
          dst_u[e] = *reinterpret_cast<__half2*>(&hru);
        }}
      }} else {{
        #pragma unroll
        for (int e = 0; e < 8; e++) {{ dst_g[e] = hz; dst_u[e] = hz; }}
      }}
    }}
    __syncthreads();

    int nb = blk_i + 1;
    if (nb < NUM_BLKS) {{
      if (xr >= 0) xv_n = x_u4[(unsigned long long)xr * ROW_XU4 + nb * 8 + kc8];
      if (gn_g < H_OUT) {{
        wg_n = w_u4[exp_off + (unsigned long long)gn_g * ROW_U4 + nb * 4 + c4];
        wu_n = w_u4[exp_off + (unsigned long long)gn_u * ROW_U4 + nb * 4 + c4];
      }}
    }}

    #pragma unroll
    for (int ks = 0; ks < 4; ks++) {{
      unsigned int a0, a1, a2, a3, bg0, bg1, bu0, bu1;
      ldmatrix_x4(a0, a1, a2, a3, &sh_x[lane & 15][ks * 16 + ((lane >> 4) * 8)]);
      ldmatrix_x2(bg0, bg1, &sh_w[warp * 8 + (lane & 7)][ks * 16 + (((lane >> 3) & 1) * 8)]);
      ldmatrix_x2(bu0, bu1, &sh_w[64 + warp * 8 + (lane & 7)][ks * 16 + (((lane >> 3) & 1) * 8)]);
      tc_mma_m16n8k16_f16(dg, a0, a1, a2, a3, bg0, bg1);
      tc_mma_m16n8k16_f16(du, a0, a1, a2, a3, bu0, bu1);
    }}
    if (nb < NUM_BLKS) __syncthreads();
  }}

  unsigned long long sc_off = (unsigned long long)eid * O;
  auto situ_fn = [&](float g, float u) -> float {{
    float sig = 1.0f / (1.0f + expf(-g));
    return tanhf(g * {ib_g}f) * {bg_s}f * sig * tanhf(u * {ib_u}f) * {bu_s}f;
  }};
  int tok0 = sh_slot[gq];
  int tok1 = sh_slot[gq + 8];
  int col = n0_cta + warp * 8 + 2 * lt;
  float sg0 = (col < H_OUT) ? row_scale[sc_off + col] : 0.f;
  float sg1 = (col + 1 < H_OUT) ? row_scale[sc_off + col + 1] : 0.f;
  float su0 = (col < H_OUT) ? row_scale[sc_off + H_OUT + col] : 0.f;
  float su1 = (col + 1 < H_OUT) ? row_scale[sc_off + H_OUT + col + 1] : 0.f;
  if (tok0 >= 0) {{
    unsigned long long dst = (unsigned long long)tok0 * H_OUT;
    if constexpr (OUT_F16 == 1) {{
      float v0 = (col < H_OUT) ? situ_fn(dg[0] * sg0, du[0] * su0) : 0.f;
      float v1 = (col + 1 < H_OUT) ? situ_fn(dg[1] * sg1, du[1] * su1) : 0.f;
      if constexpr ((H_OUT & 1) == 0) {{
        if (col < H_OUT) *reinterpret_cast<__half2*>(&out[dst + col]) = __floats2half2_rn(clamp_f16(v0), clamp_f16(v1));
      }} else {{
        if (col < H_OUT) out[dst + col] = __float2half_rn(clamp_f16(v0));
        if (col + 1 < H_OUT) out[dst + col + 1] = __float2half_rn(clamp_f16(v1));
      }}
    }} else {{
      if (col < H_OUT)     out[dst + col]     = situ_fn(dg[0] * sg0, du[0] * su0);
      if (col + 1 < H_OUT) out[dst + col + 1] = situ_fn(dg[1] * sg1, du[1] * su1);
    }}
  }}
  if (tok1 >= 0) {{
    unsigned long long dst = (unsigned long long)tok1 * H_OUT;
    if constexpr (OUT_F16 == 1) {{
      float v0 = (col < H_OUT) ? situ_fn(dg[2] * sg0, du[2] * su0) : 0.f;
      float v1 = (col + 1 < H_OUT) ? situ_fn(dg[3] * sg1, du[3] * su1) : 0.f;
      if constexpr ((H_OUT & 1) == 0) {{
        if (col < H_OUT) *reinterpret_cast<__half2*>(&out[dst + col]) = __floats2half2_rn(clamp_f16(v0), clamp_f16(v1));
      }} else {{
        if (col < H_OUT) out[dst + col] = __float2half_rn(clamp_f16(v0));
        if (col + 1 < H_OUT) out[dst + col + 1] = __float2half_rn(clamp_f16(v1));
      }}
    }} else {{
      if (col < H_OUT)     out[dst + col]     = situ_fn(dg[2] * sg0, du[2] * su0);
      if (col + 1 < H_OUT) out[dst + col + 1] = situ_fn(dg[3] * sg1, du[3] * su1);
    }}
  }}
}}
"""

_MOE_FP8_GROUPED_TC_TM16_PLAIN_BODY = """
#include <cuda_fp8.h>
extern "C" __global__ void __launch_bounds__({threads}, 2) {name}(
    float* __restrict__ out,
    const uint4* __restrict__ w_u4,
    const float* __restrict__ row_scale,
    const uint4* __restrict__ x_u4,
    const int* __restrict__ sorted_slots,
    const int* __restrict__ tile_meta,
    const int* __restrict__ tile_count{probs_param}) {{
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int NUM_BLKS = I / 64;
  constexpr int ROW_U4 = I / 16;
  constexpr int ROW_XU4 = I / 8;
  constexpr int X_SHARE = {x_share};
  constexpr int FUSE_PROBS = {fuse_probs};
  constexpr int K_PER_TOK = {k_per_tok};

  int tile_id = blockIdx.y;
  if (tile_id >= tile_count[0]) return;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int gq = lane >> 2;
  int lt = lane & 3;

  int eid = tile_meta[tile_id * 3 + 0];
  int start = tile_meta[tile_id * 3 + 1];
  int cnt = tile_meta[tile_id * 3 + 2];

  __shared__ int sh_slot[16];
  __shared__ int sh_xrow[16];
  __shared__ float sh_prob[16];
  __shared__ __align__(16) __half sh_x[16][72];
  __shared__ __align__(16) __half sh_w[128][72];
  if (tid < 16) {{
    if (tid < cnt) {{
      int sl = sorted_slots[start + tid];
      sh_slot[tid] = sl;
      sh_xrow[tid] = (X_SHARE == 1) ? sl : (sl / X_SHARE);
      sh_prob[tid] = {prob_load};
    }} else {{
      sh_slot[tid] = -1;
      sh_xrow[tid] = -1;
      sh_prob[tid] = 0.0f;
    }}
  }}
  __syncthreads();

  int n0_cta = blockIdx.x * 128;
  unsigned long long exp_off = (unsigned long long)eid * (unsigned long long)O * ROW_U4;

  float d[2][4];
  #pragma unroll
  for (int ni = 0; ni < 2; ni++) d[ni][0] = d[ni][1] = d[ni][2] = d[ni][3] = 0.0f;

  int mr = tid >> 3;
  int kc8 = tid & 7;
  int xr = (tid < 128) ? sh_xrow[mr] : -1;
  int nr0 = tid >> 2;
  int c4 = tid & 3;
  int gn0 = n0_cta + nr0;
  int gn1 = gn0 + 64;
  __half2 hz = __floats2half2_rn(0.0f, 0.0f);

  uint4 xv_n = (xr >= 0) ? x_u4[(unsigned long long)xr * ROW_XU4 + kc8] : make_uint4(0u, 0u, 0u, 0u);
  uint4 w0_n = (gn0 < O) ? w_u4[exp_off + (unsigned long long)gn0 * ROW_U4 + c4] : make_uint4(0u, 0u, 0u, 0u);
  uint4 w1_n = (gn1 < O) ? w_u4[exp_off + (unsigned long long)gn1 * ROW_U4 + c4] : make_uint4(0u, 0u, 0u, 0u);

  for (int blk_i = 0; blk_i < NUM_BLKS; blk_i++) {{
    if (tid < 128) *reinterpret_cast<uint4*>(&sh_x[mr][kc8 * 8]) = xv_n;
    {{
      __half2* dst0 = reinterpret_cast<__half2*>(&sh_w[nr0][c4 * 16]);
      __half2* dst1 = reinterpret_cast<__half2*>(&sh_w[64 + nr0][c4 * 16]);
      if (gn0 < O) {{
        const __nv_fp8x2_storage_t* p0 = reinterpret_cast<const __nv_fp8x2_storage_t*>(&w0_n);
        #pragma unroll
        for (int e = 0; e < 8; e++) {{
          __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(p0[e], __NV_E4M3);
          dst0[e] = *reinterpret_cast<__half2*>(&hr);
        }}
      }} else {{
        #pragma unroll
        for (int e = 0; e < 8; e++) dst0[e] = hz;
      }}
      if (gn1 < O) {{
        const __nv_fp8x2_storage_t* p1 = reinterpret_cast<const __nv_fp8x2_storage_t*>(&w1_n);
        #pragma unroll
        for (int e = 0; e < 8; e++) {{
          __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(p1[e], __NV_E4M3);
          dst1[e] = *reinterpret_cast<__half2*>(&hr);
        }}
      }} else {{
        #pragma unroll
        for (int e = 0; e < 8; e++) dst1[e] = hz;
      }}
    }}
    __syncthreads();

    int nb = blk_i + 1;
    if (nb < NUM_BLKS) {{
      if (xr >= 0) xv_n = x_u4[(unsigned long long)xr * ROW_XU4 + nb * 8 + kc8];
      if (gn0 < O) w0_n = w_u4[exp_off + (unsigned long long)gn0 * ROW_U4 + nb * 4 + c4];
      if (gn1 < O) w1_n = w_u4[exp_off + (unsigned long long)gn1 * ROW_U4 + nb * 4 + c4];
    }}

    #pragma unroll
    for (int ks = 0; ks < 4; ks++) {{
      unsigned int a0, a1, a2, a3;
      ldmatrix_x4(a0, a1, a2, a3, &sh_x[lane & 15][ks * 16 + ((lane >> 4) * 8)]);
      #pragma unroll
      for (int ni = 0; ni < 2; ni++) {{
        unsigned int b0, b1;
        ldmatrix_x2(b0, b1, &sh_w[warp * 16 + ni * 8 + (lane & 7)][ks * 16 + (((lane >> 3) & 1) * 8)]);
        tc_mma_m16n8k16_f16(d[ni], a0, a1, a2, a3, b0, b1);
      }}
    }}
    if (nb < NUM_BLKS) __syncthreads();
  }}

  unsigned long long sc_off = (unsigned long long)eid * O;
  int tok0 = sh_slot[gq];
  int tok1 = sh_slot[gq + 8];
  float p0 = sh_prob[gq];
  float p1 = sh_prob[gq + 8];
  #pragma unroll
  for (int ni = 0; ni < 2; ni++) {{
    int col = n0_cta + warp * 16 + ni * 8 + 2 * lt;
    float sc0 = (col < O) ? row_scale[sc_off + col] : 0.f;
    float sc1 = (col + 1 < O) ? row_scale[sc_off + col + 1] : 0.f;
    if (tok0 >= 0) {{
      if constexpr (FUSE_PROBS == 1) {{
        unsigned long long dst = (unsigned long long)(tok0 / K_PER_TOK) * O;
        if (col < O)     atomicAdd(&out[dst + col],     d[ni][0] * sc0 * p0);
        if (col + 1 < O) atomicAdd(&out[dst + col + 1], d[ni][1] * sc1 * p0);
      }} else {{
        unsigned long long dst = (unsigned long long)tok0 * O;
        if (col < O)     out[dst + col]     = d[ni][0] * sc0;
        if (col + 1 < O) out[dst + col + 1] = d[ni][1] * sc1;
      }}
    }}
    if (tok1 >= 0) {{
      if constexpr (FUSE_PROBS == 1) {{
        unsigned long long dst = (unsigned long long)(tok1 / K_PER_TOK) * O;
        if (col < O)     atomicAdd(&out[dst + col],     d[ni][2] * sc0 * p1);
        if (col + 1 < O) atomicAdd(&out[dst + col + 1], d[ni][3] * sc1 * p1);
      }} else {{
        unsigned long long dst = (unsigned long long)tok1 * O;
        if (col < O)     out[dst + col]     = d[ni][2] * sc0;
        if (col + 1 < O) out[dst + col + 1] = d[ni][3] * sc1;
      }}
    }}
  }}
}}
"""

_MOE_FP8_MXFP8_SITU_BODY = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    {out_ct}* __restrict__ out,
    const uint4* __restrict__ w_u4,
    const float* __restrict__ row_scale,
    const uint4* __restrict__ x_q_u4,
    const unsigned short* __restrict__ x_sc_u16,
    const int* __restrict__ sorted_slots,
    const int* __restrict__ tile_meta,
    const int* __restrict__ tile_count) {{
  constexpr int O = {O};
  constexpr int H_OUT = {h_out};
  constexpr int I = {I};
  constexpr int NUM_BLKS = I / 64;
  constexpr int ROW_U4 = I / 16;
  constexpr int X_SHARE = {x_share};
  constexpr int OUT_F16 = {out_f16};

  int tile_id = blockIdx.y;
  if (tile_id >= tile_count[0]) return;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int wm = warp >> 2;
  int wn = warp & 3;
  int gq = lane >> 2;
  int lt = lane & 3;

  int eid = tile_meta[tile_id * 3 + 0];
  int start = tile_meta[tile_id * 3 + 1];
  int cnt = tile_meta[tile_id * 3 + 2];

  __shared__ int sh_slot[64];
  __shared__ int sh_xrow[64];
  __shared__ __align__(16) unsigned char sh_x[64][80];
  __shared__ __align__(16) unsigned char sh_xsc[64][4];
  __shared__ __align__(16) unsigned char sh_w[128][80];
  if (tid < 64) {{
    if (tid < cnt) {{
      int sl = sorted_slots[start + tid];
      sh_slot[tid] = sl;
      sh_xrow[tid] = (X_SHARE == 1) ? sl : (sl / X_SHARE);
    }} else {{
      sh_slot[tid] = -1;
      sh_xrow[tid] = -1;
    }}
  }}
  __syncthreads();

  int n0_cta = blockIdx.x * 64;
  unsigned long long exp_off = (unsigned long long)eid * (unsigned long long)O * ROW_U4;

  float dg[2][2][4], du[2][2][4];
  #pragma unroll
  for (int mi = 0; mi < 2; mi++)
    #pragma unroll
    for (int ni = 0; ni < 2; ni++) {{
      dg[mi][ni][0] = dg[mi][ni][1] = dg[mi][ni][2] = dg[mi][ni][3] = 0.0f;
      du[mi][ni][0] = du[mi][ni][1] = du[mi][ni][2] = du[mi][ni][3] = 0.0f;
    }}

  int xm = tid >> 2;
  int xk4 = tid & 3;
  int xr = sh_xrow[xm];
  int gn_g = n0_cta + xm;
  int gn_u = gn_g + H_OUT;

  uint4 xv_n = (xr >= 0) ? x_q_u4[(unsigned long long)xr * ROW_U4 + xk4] : make_uint4(0u, 0u, 0u, 0u);
  unsigned short xsc_n = (xk4 == 0 && xr >= 0) ? x_sc_u16[(unsigned long long)xr * NUM_BLKS] : 0x7F7Fu;
  uint4 wg_n = (gn_g < H_OUT) ? w_u4[exp_off + (unsigned long long)gn_g * ROW_U4 + xk4] : make_uint4(0u, 0u, 0u, 0u);
  uint4 wu_n = (gn_g < H_OUT) ? w_u4[exp_off + (unsigned long long)gn_u * ROW_U4 + xk4] : make_uint4(0u, 0u, 0u, 0u);

  for (int blk_i = 0; blk_i < NUM_BLKS; blk_i++) {{
    *reinterpret_cast<uint4*>(&sh_x[xm][xk4 * 16]) = xv_n;
    if (xk4 == 0) {{
      sh_xsc[xm][0] = static_cast<unsigned char>(xsc_n & 0xFFu);
      sh_xsc[xm][1] = static_cast<unsigned char>(xsc_n >> 8);
    }}
    *reinterpret_cast<uint4*>(&sh_w[xm][xk4 * 16]) = wg_n;
    *reinterpret_cast<uint4*>(&sh_w[64 + xm][xk4 * 16]) = wu_n;
    __syncthreads();

    int nb = blk_i + 1;
    if (nb < NUM_BLKS) {{
      if (xr >= 0) {{
        xv_n = x_q_u4[(unsigned long long)xr * ROW_U4 + nb * 4 + xk4];
        if (xk4 == 0) xsc_n = x_sc_u16[(unsigned long long)xr * NUM_BLKS + nb];
      }}
      if (gn_g < H_OUT) {{
        wg_n = w_u4[exp_off + (unsigned long long)gn_g * ROW_U4 + nb * 4 + xk4];
        wu_n = w_u4[exp_off + (unsigned long long)gn_u * ROW_U4 + nb * 4 + xk4];
      }}
    }}

    int r0 = wm * 32;
    int r1 = r0 + 16;
    #pragma unroll
    for (int k32 = 0; k32 < 2; k32++) {{
      unsigned int a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
      mxfp8_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, &sh_x[r0 + (lane & 15)][k32 * 32 + ((lane >> 4) * 16)]);
      mxfp8_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, &sh_x[r1 + (lane & 15)][k32 * 32 + ((lane >> 4) * 16)]);
      unsigned int sfa0 = (lane & 1) ? sh_xsc[r0 + gq + 8][k32] : sh_xsc[r0 + gq][k32];
      unsigned int sfa1 = (lane & 1) ? sh_xsc[r1 + gq + 8][k32] : sh_xsc[r1 + gq][k32];
      #pragma unroll
      for (int ni = 0; ni < 2; ni++) {{
        unsigned int bg0, bg1, bu0, bu1;
        mxfp8_ldmatrix_x2(bg0, bg1, &sh_w[wn * 16 + ni * 8 + (lane & 7)][k32 * 32 + (((lane >> 3) & 1) * 16)]);
        mxfp8_ldmatrix_x2(bu0, bu1, &sh_w[64 + wn * 16 + ni * 8 + (lane & 7)][k32 * 32 + (((lane >> 3) & 1) * 16)]);
        tc_mma_m16n8k32_mxfp8(dg[0][ni], a0_0, a1_0, a2_0, a3_0, bg0, bg1, sfa0, 127u);
        tc_mma_m16n8k32_mxfp8(dg[1][ni], a0_1, a1_1, a2_1, a3_1, bg0, bg1, sfa1, 127u);
        tc_mma_m16n8k32_mxfp8(du[0][ni], a0_0, a1_0, a2_0, a3_0, bu0, bu1, sfa0, 127u);
        tc_mma_m16n8k32_mxfp8(du[1][ni], a0_1, a1_1, a2_1, a3_1, bu0, bu1, sfa1, 127u);
      }}
    }}
    if (nb < NUM_BLKS) __syncthreads();
  }}

  unsigned long long sc_off = (unsigned long long)eid * O;
  auto situ_fn = [&](float g, float u) -> float {{
    float sig = 1.0f / (1.0f + expf(-g));
    return tanhf(g * {ib_g}f) * {bg_s}f * sig * tanhf(u * {ib_u}f) * {bu_s}f;
  }};
  #pragma unroll
  for (int mi = 0; mi < 2; mi++) {{
    int lm0 = wm * 32 + mi * 16 + gq;
    int lm1 = lm0 + 8;
    int tok0 = sh_slot[lm0];
    int tok1 = sh_slot[lm1];
    #pragma unroll
    for (int ni = 0; ni < 2; ni++) {{
      int col = n0_cta + wn * 16 + ni * 8 + 2 * lt;
      float sg0 = (col < H_OUT) ? row_scale[sc_off + col] : 0.f;
      float sg1 = (col + 1 < H_OUT) ? row_scale[sc_off + col + 1] : 0.f;
      float su0 = (col < H_OUT) ? row_scale[sc_off + H_OUT + col] : 0.f;
      float su1 = (col + 1 < H_OUT) ? row_scale[sc_off + H_OUT + col + 1] : 0.f;
      if (tok0 >= 0) {{
        unsigned long long dst = (unsigned long long)tok0 * H_OUT;
        if constexpr (OUT_F16 == 1) {{
          float v0 = (col < H_OUT) ? situ_fn(dg[mi][ni][0] * sg0, du[mi][ni][0] * su0) : 0.f;
          float v1 = (col + 1 < H_OUT) ? situ_fn(dg[mi][ni][1] * sg1, du[mi][ni][1] * su1) : 0.f;
          if constexpr ((H_OUT & 1) == 0) {{
            if (col < H_OUT) *reinterpret_cast<__half2*>(&out[dst + col]) = __floats2half2_rn(mxfp8_clamp_f16(v0), mxfp8_clamp_f16(v1));
          }} else {{
            if (col < H_OUT) out[dst + col] = __float2half_rn(mxfp8_clamp_f16(v0));
            if (col + 1 < H_OUT) out[dst + col + 1] = __float2half_rn(mxfp8_clamp_f16(v1));
          }}
        }} else {{
          if (col < H_OUT)     out[dst + col]     = situ_fn(dg[mi][ni][0] * sg0, du[mi][ni][0] * su0);
          if (col + 1 < H_OUT) out[dst + col + 1] = situ_fn(dg[mi][ni][1] * sg1, du[mi][ni][1] * su1);
        }}
      }}
      if (tok1 >= 0) {{
        unsigned long long dst = (unsigned long long)tok1 * H_OUT;
        if constexpr (OUT_F16 == 1) {{
          float v0 = (col < H_OUT) ? situ_fn(dg[mi][ni][2] * sg0, du[mi][ni][2] * su0) : 0.f;
          float v1 = (col + 1 < H_OUT) ? situ_fn(dg[mi][ni][3] * sg1, du[mi][ni][3] * su1) : 0.f;
          if constexpr ((H_OUT & 1) == 0) {{
            if (col < H_OUT) *reinterpret_cast<__half2*>(&out[dst + col]) = __floats2half2_rn(mxfp8_clamp_f16(v0), mxfp8_clamp_f16(v1));
          }} else {{
            if (col < H_OUT) out[dst + col] = __float2half_rn(mxfp8_clamp_f16(v0));
            if (col + 1 < H_OUT) out[dst + col + 1] = __float2half_rn(mxfp8_clamp_f16(v1));
          }}
        }} else {{
          if (col < H_OUT)     out[dst + col]     = situ_fn(dg[mi][ni][2] * sg0, du[mi][ni][2] * su0);
          if (col + 1 < H_OUT) out[dst + col + 1] = situ_fn(dg[mi][ni][3] * sg1, du[mi][ni][3] * su1);
        }}
      }}
    }}
  }}
}}
"""

_MOE_FP8_MXFP8_PLAIN_BODY = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,
    const uint4* __restrict__ w_u4,
    const float* __restrict__ row_scale,
    const uint4* __restrict__ x_q_u4,
    const unsigned short* __restrict__ x_sc_u16,
    const int* __restrict__ sorted_slots,
    const int* __restrict__ tile_meta,
    const int* __restrict__ tile_count{probs_param}) {{
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int NUM_BLKS = I / 64;
  constexpr int ROW_U4 = I / 16;
  constexpr int X_SHARE = {x_share};
  constexpr int FUSE_PROBS = {fuse_probs};
  constexpr int K_PER_TOK = {k_per_tok};

  int tile_id = blockIdx.y;
  if (tile_id >= tile_count[0]) return;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int wm = warp >> 2;
  int wn = warp & 3;
  int gq = lane >> 2;
  int lt = lane & 3;

  int eid = tile_meta[tile_id * 3 + 0];
  int start = tile_meta[tile_id * 3 + 1];
  int cnt = tile_meta[tile_id * 3 + 2];

  __shared__ int sh_slot[64];
  __shared__ int sh_xrow[64];
  __shared__ float sh_prob[64];
  __shared__ __align__(16) unsigned char sh_x[64][80];
  __shared__ __align__(16) unsigned char sh_xsc[64][4];
  __shared__ __align__(16) unsigned char sh_w[128][80];
  if (tid < 64) {{
    if (tid < cnt) {{
      int sl = sorted_slots[start + tid];
      sh_slot[tid] = sl;
      sh_xrow[tid] = (X_SHARE == 1) ? sl : (sl / X_SHARE);
      sh_prob[tid] = {prob_load};
    }} else {{
      sh_slot[tid] = -1;
      sh_xrow[tid] = -1;
      sh_prob[tid] = 0.0f;
    }}
  }}
  __syncthreads();

  int n0_cta = blockIdx.x * 128;
  unsigned long long exp_off = (unsigned long long)eid * (unsigned long long)O * ROW_U4;

  float d[2][4][4];
  #pragma unroll
  for (int mi = 0; mi < 2; mi++)
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) d[mi][ni][0] = d[mi][ni][1] = d[mi][ni][2] = d[mi][ni][3] = 0.0f;

  int xm = tid >> 2;
  int xk4 = tid & 3;
  int xr = sh_xrow[xm];
  int gn_a = n0_cta + xm;
  int gn_b = n0_cta + 64 + xm;

  uint4 xv_n = (xr >= 0) ? x_q_u4[(unsigned long long)xr * ROW_U4 + xk4] : make_uint4(0u, 0u, 0u, 0u);
  unsigned short xsc_n = (xk4 == 0 && xr >= 0) ? x_sc_u16[(unsigned long long)xr * NUM_BLKS] : 0x7F7Fu;
  uint4 wa_n = (gn_a < O) ? w_u4[exp_off + (unsigned long long)gn_a * ROW_U4 + xk4] : make_uint4(0u, 0u, 0u, 0u);
  uint4 wb_n = (gn_b < O) ? w_u4[exp_off + (unsigned long long)gn_b * ROW_U4 + xk4] : make_uint4(0u, 0u, 0u, 0u);

  for (int blk_i = 0; blk_i < NUM_BLKS; blk_i++) {{
    *reinterpret_cast<uint4*>(&sh_x[xm][xk4 * 16]) = xv_n;
    if (xk4 == 0) {{
      sh_xsc[xm][0] = static_cast<unsigned char>(xsc_n & 0xFFu);
      sh_xsc[xm][1] = static_cast<unsigned char>(xsc_n >> 8);
    }}
    *reinterpret_cast<uint4*>(&sh_w[xm][xk4 * 16]) = wa_n;
    *reinterpret_cast<uint4*>(&sh_w[64 + xm][xk4 * 16]) = wb_n;
    __syncthreads();

    int nb = blk_i + 1;
    if (nb < NUM_BLKS) {{
      if (xr >= 0) {{
        xv_n = x_q_u4[(unsigned long long)xr * ROW_U4 + nb * 4 + xk4];
        if (xk4 == 0) xsc_n = x_sc_u16[(unsigned long long)xr * NUM_BLKS + nb];
      }}
      if (gn_a < O) wa_n = w_u4[exp_off + (unsigned long long)gn_a * ROW_U4 + nb * 4 + xk4];
      if (gn_b < O) wb_n = w_u4[exp_off + (unsigned long long)gn_b * ROW_U4 + nb * 4 + xk4];
    }}

    int r0 = wm * 32;
    int r1 = r0 + 16;
    #pragma unroll
    for (int k32 = 0; k32 < 2; k32++) {{
      unsigned int a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
      mxfp8_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, &sh_x[r0 + (lane & 15)][k32 * 32 + ((lane >> 4) * 16)]);
      mxfp8_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, &sh_x[r1 + (lane & 15)][k32 * 32 + ((lane >> 4) * 16)]);
      unsigned int sfa0 = (lane & 1) ? sh_xsc[r0 + gq + 8][k32] : sh_xsc[r0 + gq][k32];
      unsigned int sfa1 = (lane & 1) ? sh_xsc[r1 + gq + 8][k32] : sh_xsc[r1 + gq][k32];
      #pragma unroll
      for (int ni = 0; ni < 4; ni++) {{
        unsigned int b0, b1;
        mxfp8_ldmatrix_x2(b0, b1, &sh_w[wn * 32 + ni * 8 + (lane & 7)][k32 * 32 + (((lane >> 3) & 1) * 16)]);
        tc_mma_m16n8k32_mxfp8(d[0][ni], a0_0, a1_0, a2_0, a3_0, b0, b1, sfa0, 127u);
        tc_mma_m16n8k32_mxfp8(d[1][ni], a0_1, a1_1, a2_1, a3_1, b0, b1, sfa1, 127u);
      }}
    }}
    if (nb < NUM_BLKS) __syncthreads();
  }}

  unsigned long long sc_off = (unsigned long long)eid * O;
  #pragma unroll
  for (int mi = 0; mi < 2; mi++) {{
    int lm0 = wm * 32 + mi * 16 + gq;
    int lm1 = lm0 + 8;
    int tok0 = sh_slot[lm0];
    int tok1 = sh_slot[lm1];
    float p0 = sh_prob[lm0];
    float p1 = sh_prob[lm1];
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) {{
      int col = n0_cta + wn * 32 + ni * 8 + 2 * lt;
      float sc0 = (col < O) ? row_scale[sc_off + col] : 0.f;
      float sc1 = (col + 1 < O) ? row_scale[sc_off + col + 1] : 0.f;
      if (tok0 >= 0) {{
        if constexpr (FUSE_PROBS == 1) {{
          unsigned long long dst = (unsigned long long)(tok0 / K_PER_TOK) * O;
          if (col < O)     atomicAdd(&out[dst + col],     d[mi][ni][0] * sc0 * p0);
          if (col + 1 < O) atomicAdd(&out[dst + col + 1], d[mi][ni][1] * sc1 * p0);
        }} else {{
          unsigned long long dst = (unsigned long long)tok0 * O;
          if (col < O)     out[dst + col]     = d[mi][ni][0] * sc0;
          if (col + 1 < O) out[dst + col + 1] = d[mi][ni][1] * sc1;
        }}
      }}
      if (tok1 >= 0) {{
        if constexpr (FUSE_PROBS == 1) {{
          unsigned long long dst = (unsigned long long)(tok1 / K_PER_TOK) * O;
          if (col < O)     atomicAdd(&out[dst + col],     d[mi][ni][2] * sc0 * p1);
          if (col + 1 < O) atomicAdd(&out[dst + col + 1], d[mi][ni][3] * sc1 * p1);
        }} else {{
          unsigned long long dst = (unsigned long long)tok1 * O;
          if (col < O)     out[dst + col]     = d[mi][ni][2] * sc0;
          if (col + 1 < O) out[dst + col + 1] = d[mi][ni][3] * sc1;
        }}
      }}
    }}
  }}
}}
"""

_MOE_FP8_MXFP8_SITU_128_RO_BODY = """
#include <cuda_fp8.h>
extern "C" __global__ void __launch_bounds__(256, 2) {name}(
    unsigned short* __restrict__ out_q2,
    unsigned char* __restrict__ out_sc,
    const uint4* __restrict__ w_u4,
    const float* __restrict__ row_scale,
    const uint4* __restrict__ x_q_u4,
    const unsigned short* __restrict__ x_sc_u16,
    const int* __restrict__ sorted_slots,
    const int* __restrict__ tile_meta,
    const int* __restrict__ tile_count) {{
  constexpr int O = {O};
  constexpr int H_OUT = {h_out};
  constexpr int I = {I};
  constexpr int NUM_BLKS = I / 64;
  constexpr int ROW_U4 = I / 16;
  constexpr int X_SHARE = {x_share};

  int tile_id = blockIdx.y;
  if (tile_id >= tile_count[0]) return;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int wm = warp >> 1;  // 0..3 (32 M-rows/warp)
  int wn = warp & 1;   // 0..1 (32 N-cols/warp = 1 MXFP8 block)
  int gq = lane >> 2;
  int lt = lane & 3;

  int eid = tile_meta[tile_id * 3 + 0];
  int start = tile_meta[tile_id * 3 + 1];
  int cnt = tile_meta[tile_id * 3 + 2];

  __shared__ int sh_xrow[128];
  __shared__ __align__(16) unsigned char sh_x[128][80];
  __shared__ __align__(16) unsigned char sh_xsc[128][4];
  __shared__ __align__(16) unsigned char sh_w[128][80];
  if (tid < 128) {{
    if (tid < cnt) {{
      int sl = sorted_slots[start + tid];
      sh_xrow[tid] = (X_SHARE == 1) ? sl : (sl / X_SHARE);
    }} else {{
      sh_xrow[tid] = -1;
    }}
  }}
  __syncthreads();

  int n0_cta = blockIdx.x * 64;
  unsigned long long exp_off = (unsigned long long)eid * (unsigned long long)O * ROW_U4;

  float dg[2][4][4], du[2][4][4];
  #pragma unroll
  for (int mi = 0; mi < 2; mi++)
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) {{
      dg[mi][ni][0] = dg[mi][ni][1] = dg[mi][ni][2] = dg[mi][ni][3] = 0.0f;
      du[mi][ni][0] = du[mi][ni][1] = du[mi][ni][2] = du[mi][ni][3] = 0.0f;
    }}

  int xm = tid >> 2;
  int xk4 = tid & 3;
  int xr0 = sh_xrow[xm];
  int xr1 = sh_xrow[64 + xm];
  int gn_g = n0_cta + xm;
  int gn_u = gn_g + H_OUT;

  uint4 xv0_n = (xr0 >= 0) ? x_q_u4[(unsigned long long)xr0 * ROW_U4 + xk4] : make_uint4(0u, 0u, 0u, 0u);
  uint4 xv1_n = (xr1 >= 0) ? x_q_u4[(unsigned long long)xr1 * ROW_U4 + xk4] : make_uint4(0u, 0u, 0u, 0u);
  unsigned short xsc0_n = (xk4 == 0 && xr0 >= 0) ? x_sc_u16[(unsigned long long)xr0 * NUM_BLKS] : 0x7F7Fu;
  unsigned short xsc1_n = (xk4 == 0 && xr1 >= 0) ? x_sc_u16[(unsigned long long)xr1 * NUM_BLKS] : 0x7F7Fu;
  uint4 wg_n = (gn_g < H_OUT) ? w_u4[exp_off + (unsigned long long)gn_g * ROW_U4 + xk4] : make_uint4(0u, 0u, 0u, 0u);
  uint4 wu_n = (gn_g < H_OUT) ? w_u4[exp_off + (unsigned long long)gn_u * ROW_U4 + xk4] : make_uint4(0u, 0u, 0u, 0u);

  for (int blk_i = 0; blk_i < NUM_BLKS; blk_i++) {{
    *reinterpret_cast<uint4*>(&sh_x[xm][xk4 * 16]) = xv0_n;
    *reinterpret_cast<uint4*>(&sh_x[64 + xm][xk4 * 16]) = xv1_n;
    if (xk4 == 0) {{
      sh_xsc[xm][0] = static_cast<unsigned char>(xsc0_n & 0xFFu);
      sh_xsc[xm][1] = static_cast<unsigned char>(xsc0_n >> 8);
      sh_xsc[64 + xm][0] = static_cast<unsigned char>(xsc1_n & 0xFFu);
      sh_xsc[64 + xm][1] = static_cast<unsigned char>(xsc1_n >> 8);
    }}
    *reinterpret_cast<uint4*>(&sh_w[xm][xk4 * 16]) = wg_n;
    *reinterpret_cast<uint4*>(&sh_w[64 + xm][xk4 * 16]) = wu_n;
    __syncthreads();

    int nb = blk_i + 1;
    if (nb < NUM_BLKS) {{
      if (xr0 >= 0) {{
        xv0_n = x_q_u4[(unsigned long long)xr0 * ROW_U4 + nb * 4 + xk4];
        if (xk4 == 0) xsc0_n = x_sc_u16[(unsigned long long)xr0 * NUM_BLKS + nb];
      }}
      if (xr1 >= 0) {{
        xv1_n = x_q_u4[(unsigned long long)xr1 * ROW_U4 + nb * 4 + xk4];
        if (xk4 == 0) xsc1_n = x_sc_u16[(unsigned long long)xr1 * NUM_BLKS + nb];
      }}
      if (gn_g < H_OUT) {{
        wg_n = w_u4[exp_off + (unsigned long long)gn_g * ROW_U4 + nb * 4 + xk4];
        wu_n = w_u4[exp_off + (unsigned long long)gn_u * ROW_U4 + nb * 4 + xk4];
      }}
    }}

    int r0 = wm * 32;
    int r1 = r0 + 16;
    #pragma unroll
    for (int k32 = 0; k32 < 2; k32++) {{
      unsigned int a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
      mxfp8_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, &sh_x[r0 + (lane & 15)][k32 * 32 + ((lane >> 4) * 16)]);
      mxfp8_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, &sh_x[r1 + (lane & 15)][k32 * 32 + ((lane >> 4) * 16)]);
      unsigned int sfa0 = (lane & 1) ? sh_xsc[r0 + gq + 8][k32] : sh_xsc[r0 + gq][k32];
      unsigned int sfa1 = (lane & 1) ? sh_xsc[r1 + gq + 8][k32] : sh_xsc[r1 + gq][k32];
      #pragma unroll
      for (int ni = 0; ni < 4; ni++) {{
        int wr = wn * 32 + ni * 8 + (lane & 7);
        int wc = k32 * 32 + (((lane >> 3) & 1) * 16);
        unsigned int bg0, bg1, bu0, bu1;
        mxfp8_ldmatrix_x2(bg0, bg1, &sh_w[wr][wc]);
        mxfp8_ldmatrix_x2(bu0, bu1, &sh_w[64 + wr][wc]);
        tc_mma_m16n8k32_mxfp8(dg[0][ni], a0_0, a1_0, a2_0, a3_0, bg0, bg1, sfa0, 127u);
        tc_mma_m16n8k32_mxfp8(dg[1][ni], a0_1, a1_1, a2_1, a3_1, bg0, bg1, sfa1, 127u);
        tc_mma_m16n8k32_mxfp8(du[0][ni], a0_0, a1_0, a2_0, a3_0, bu0, bu1, sfa0, 127u);
        tc_mma_m16n8k32_mxfp8(du[1][ni], a0_1, a1_1, a2_1, a3_1, bu0, bu1, sfa1, 127u);
      }}
    }}
    if (nb < NUM_BLKS) __syncthreads();
  }}

  unsigned long long sc_off = (unsigned long long)eid * O;
  float sg0[4], sg1[4], su0[4], su1[4];
  #pragma unroll
  for (int ni = 0; ni < 4; ni++) {{
    int col = n0_cta + wn * 32 + ni * 8 + 2 * lt;
    sg0[ni] = (col < H_OUT) ? row_scale[sc_off + col] : 0.f;
    sg1[ni] = (col + 1 < H_OUT) ? row_scale[sc_off + col + 1] : 0.f;
    su0[ni] = (col < H_OUT) ? row_scale[sc_off + H_OUT + col] : 0.f;
    su1[ni] = (col + 1 < H_OUT) ? row_scale[sc_off + H_OUT + col + 1] : 0.f;
  }}

  auto situ_fn = [&](float g, float u) -> float {{
    float sig = 1.0f / (1.0f + expf(-g));
    return tanhf(g * {ib_g}f) * {bg_s}f * sig * tanhf(u * {ib_u}f) * {bu_s}f;
  }};
  int blk32 = (n0_cta + wn * 32) >> 5;
  constexpr int N_BLK32 = H_OUT >> 5;
  constexpr int H_OUT2 = H_OUT >> 1;

  #pragma unroll
  for (int mi = 0; mi < 2; mi++) {{
    #pragma unroll
    for (int hm = 0; hm < 2; hm++) {{
      int lm = wm * 32 + mi * 16 + gq + hm * 8;
      int di = hm * 2;
      float vals[8];
      float amax = 0.0f;
      #pragma unroll
      for (int ni = 0; ni < 4; ni++) {{
        float v0 = situ_fn(dg[mi][ni][di] * sg0[ni], du[mi][ni][di] * su0[ni]);
        float v1 = situ_fn(dg[mi][ni][di + 1] * sg1[ni], du[mi][ni][di + 1] * su1[ni]);
        vals[ni * 2] = v0;
        vals[ni * 2 + 1] = v1;
        amax = fmaxf(amax, fmaxf(fabsf(v0), fabsf(v1)));
      }}
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
      float s_req = amax * (1.0f / 448.0f);
      unsigned int ue;
      if (s_req <= 0.0f) {{
        ue = 127u;
      }} else {{
        unsigned int u = __float_as_uint(s_req);
        ue = ((u >> 23) & 0xFFu) + (((u & 0x7FFFFFu) != 0u) ? 1u : 0u);
        if (ue < 1u) ue = 1u;
        if (ue > 253u) ue = 253u;
      }}
      float inv = __uint_as_float((254u - ue) << 23);
      if (lm < cnt) {{
        unsigned long long dst_row = (unsigned long long)(start + lm);
        #pragma unroll
        for (int ni = 0; ni < 4; ni++) {{
          int col = n0_cta + wn * 32 + ni * 8 + 2 * lt;
          if (col + 1 < H_OUT) {{
            unsigned int q0 = static_cast<unsigned int>(__nv_cvt_float_to_fp8(vals[ni * 2] * inv, __NV_SATFINITE, __NV_E4M3));
            unsigned int q1 = static_cast<unsigned int>(__nv_cvt_float_to_fp8(vals[ni * 2 + 1] * inv, __NV_SATFINITE, __NV_E4M3));
            out_q2[dst_row * H_OUT2 + (col >> 1)] = static_cast<unsigned short>(q0 | (q1 << 8));
          }}
        }}
        if (lt == 0 && blk32 < N_BLK32) out_sc[dst_row * N_BLK32 + blk32] = static_cast<unsigned char>(ue);
      }}
    }}
  }}
}}
"""

_MOE_FP8_MXFP8_PLAIN_128_RO_BODY = """
#include <cuda_bf16.h>
extern "C" __global__ void __launch_bounds__(256, 2) {name}(
    __nv_bfloat16* __restrict__ out,
    const uint4* __restrict__ w_u4,
    const float* __restrict__ row_scale,
    const uint4* __restrict__ x_q_u4,
    const unsigned short* __restrict__ x_sc_u16,
    const int* __restrict__ sorted_slots,
    const int* __restrict__ tile_meta,
    const int* __restrict__ tile_count) {{
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int NUM_BLKS = I / 64;
  constexpr int ROW_U4 = I / 16;

  int tile_id = blockIdx.y;
  if (tile_id >= tile_count[0]) return;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int wm = warp >> 2;  // 0..1 (64 M-rows/warp)
  int wn = warp & 3;   // 0..3 (32 N-cols/warp)
  int gq = lane >> 2;
  int lt = lane & 3;

  int eid = tile_meta[tile_id * 3 + 0];
  int start = tile_meta[tile_id * 3 + 1];
  int cnt = tile_meta[tile_id * 3 + 2];

  __shared__ int sh_slot[128];
  __shared__ __align__(16) unsigned char sh_x[128][80];
  __shared__ __align__(16) unsigned char sh_xsc[128][4];
  __shared__ __align__(16) unsigned char sh_w[128][80];
  if (tid < 128) {{
    sh_slot[tid] = (tid < cnt) ? sorted_slots[start + tid] : -1;
  }}
  __syncthreads();

  int n0_cta = blockIdx.x * 128;
  unsigned long long exp_off = (unsigned long long)eid * (unsigned long long)O * ROW_U4;

  float d[4][4][4];
  #pragma unroll
  for (int mi = 0; mi < 4; mi++)
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) d[mi][ni][0] = d[mi][ni][1] = d[mi][ni][2] = d[mi][ni][3] = 0.0f;

  int xm = tid >> 2;
  int xk4 = tid & 3;
  int xr0 = (xm < cnt) ? (start + xm) : -1;
  int xr1 = (64 + xm < cnt) ? (start + 64 + xm) : -1;
  int gn_a = n0_cta + xm;
  int gn_b = n0_cta + 64 + xm;

  uint4 xv0_n = (xr0 >= 0) ? x_q_u4[(unsigned long long)xr0 * ROW_U4 + xk4] : make_uint4(0u, 0u, 0u, 0u);
  uint4 xv1_n = (xr1 >= 0) ? x_q_u4[(unsigned long long)xr1 * ROW_U4 + xk4] : make_uint4(0u, 0u, 0u, 0u);
  unsigned short xsc0_n = (xk4 == 0 && xr0 >= 0) ? x_sc_u16[(unsigned long long)xr0 * NUM_BLKS] : 0x7F7Fu;
  unsigned short xsc1_n = (xk4 == 0 && xr1 >= 0) ? x_sc_u16[(unsigned long long)xr1 * NUM_BLKS] : 0x7F7Fu;
  uint4 wa_n = (gn_a < O) ? w_u4[exp_off + (unsigned long long)gn_a * ROW_U4 + xk4] : make_uint4(0u, 0u, 0u, 0u);
  uint4 wb_n = (gn_b < O) ? w_u4[exp_off + (unsigned long long)gn_b * ROW_U4 + xk4] : make_uint4(0u, 0u, 0u, 0u);

  for (int blk_i = 0; blk_i < NUM_BLKS; blk_i++) {{
    *reinterpret_cast<uint4*>(&sh_x[xm][xk4 * 16]) = xv0_n;
    *reinterpret_cast<uint4*>(&sh_x[64 + xm][xk4 * 16]) = xv1_n;
    if (xk4 == 0) {{
      sh_xsc[xm][0] = static_cast<unsigned char>(xsc0_n & 0xFFu);
      sh_xsc[xm][1] = static_cast<unsigned char>(xsc0_n >> 8);
      sh_xsc[64 + xm][0] = static_cast<unsigned char>(xsc1_n & 0xFFu);
      sh_xsc[64 + xm][1] = static_cast<unsigned char>(xsc1_n >> 8);
    }}
    *reinterpret_cast<uint4*>(&sh_w[xm][xk4 * 16]) = wa_n;
    *reinterpret_cast<uint4*>(&sh_w[64 + xm][xk4 * 16]) = wb_n;
    __syncthreads();

    int nb = blk_i + 1;
    if (nb < NUM_BLKS) {{
      if (xr0 >= 0) {{
        xv0_n = x_q_u4[(unsigned long long)xr0 * ROW_U4 + nb * 4 + xk4];
        if (xk4 == 0) xsc0_n = x_sc_u16[(unsigned long long)xr0 * NUM_BLKS + nb];
      }}
      if (xr1 >= 0) {{
        xv1_n = x_q_u4[(unsigned long long)xr1 * ROW_U4 + nb * 4 + xk4];
        if (xk4 == 0) xsc1_n = x_sc_u16[(unsigned long long)xr1 * NUM_BLKS + nb];
      }}
      if (gn_a < O) wa_n = w_u4[exp_off + (unsigned long long)gn_a * ROW_U4 + nb * 4 + xk4];
      if (gn_b < O) wb_n = w_u4[exp_off + (unsigned long long)gn_b * ROW_U4 + nb * 4 + xk4];
    }}

    int rbase = wm * 64;
    #pragma unroll
    for (int k32 = 0; k32 < 2; k32++) {{
      unsigned int a0[4], a1[4], a2[4], a3[4], sfa[4];
      #pragma unroll
      for (int mi = 0; mi < 4; mi++) {{
        int rm = rbase + mi * 16;
        mxfp8_ldmatrix_x4(a0[mi], a1[mi], a2[mi], a3[mi], &sh_x[rm + (lane & 15)][k32 * 32 + ((lane >> 4) * 16)]);
        sfa[mi] = (lane & 1) ? sh_xsc[rm + gq + 8][k32] : sh_xsc[rm + gq][k32];
      }}
      #pragma unroll
      for (int ni = 0; ni < 4; ni++) {{
        unsigned int b0, b1;
        mxfp8_ldmatrix_x2(b0, b1, &sh_w[wn * 32 + ni * 8 + (lane & 7)][k32 * 32 + (((lane >> 3) & 1) * 16)]);
        #pragma unroll
        for (int mi = 0; mi < 4; mi++) {{
          tc_mma_m16n8k32_mxfp8(d[mi][ni], a0[mi], a1[mi], a2[mi], a3[mi], b0, b1, sfa[mi], 127u);
        }}
      }}
    }}
    if (nb < NUM_BLKS) __syncthreads();
  }}

  unsigned long long sc_off = (unsigned long long)eid * O;
  float sc0[4], sc1[4];
  #pragma unroll
  for (int ni = 0; ni < 4; ni++) {{
    int col = n0_cta + wn * 32 + ni * 8 + 2 * lt;
    sc0[ni] = (col < O) ? row_scale[sc_off + col] : 0.f;
    sc1[ni] = (col + 1 < O) ? row_scale[sc_off + col + 1] : 0.f;
  }}
  #pragma unroll
  for (int mi = 0; mi < 4; mi++) {{
    int lm0 = wm * 64 + mi * 16 + gq;
    int lm1 = lm0 + 8;
    int tok0 = sh_slot[lm0];
    int tok1 = sh_slot[lm1];
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) {{
      int col = n0_cta + wn * 32 + ni * 8 + 2 * lt;
      if (tok0 >= 0) {{
        unsigned long long dst = (unsigned long long)tok0 * O;
        if (col + 1 < O) {{
          *reinterpret_cast<__nv_bfloat162*>(&out[dst + col]) = __floats2bfloat162_rn(d[mi][ni][0] * sc0[ni], d[mi][ni][1] * sc1[ni]);
        }} else if (col < O) {{
          out[dst + col] = __float2bfloat16_rn(d[mi][ni][0] * sc0[ni]);
        }}
      }}
      if (tok1 >= 0) {{
        unsigned long long dst = (unsigned long long)tok1 * O;
        if (col + 1 < O) {{
          *reinterpret_cast<__nv_bfloat162*>(&out[dst + col]) = __floats2bfloat162_rn(d[mi][ni][2] * sc0[ni], d[mi][ni][3] * sc1[ni]);
        }} else if (col < O) {{
          out[dst + col] = __float2bfloat16_rn(d[mi][ni][2] * sc0[ni]);
        }}
      }}
    }}
  }}
}}
"""

def cuda_moe_fp8_grouped_tc(w_fp8:Tensor, row_scale:Tensor, x:Tensor, sel:Tensor, E:int, O:int, I:int, x_share:int,
                            pos_buf:Tensor|None=None, k_per_tok:int=8,
                            fused_situ:tuple[float, float]|None=None,
                            out_dtype:DType=dtypes.float32, probs:Tensor|None=None,
                            slot_mask:bool=False, slot_stride:int=0,
                            pre_sorted:tuple[Tensor, Tensor, Tensor, int, int]|None=None,
                            mxfp8_out:bool=False, x_mxfp8:tuple[Tensor, Tensor]|None=None,
                            rank_order:bool=False):
  assert I % 64 == 0
  if fused_situ is not None: assert O % 2 == 0 and probs is None
  R = int(sel.numel())
  x_rows = int(x_mxfp8[0].shape[0]) if x_mxfp8 is not None else int(x.shape[0])
  dev = w_fp8.device
  assert isinstance(dev, str)
  h_out = (O // 2) if fused_situ is not None else O
  use_mxfp8 = (R >= 128 * k_per_tok and I % 64 == 0 and _supports_hw_fp4(dev))
  use_ro128 = (use_mxfp8 and R >= 512 * k_per_tok and rank_order and (
    (fused_situ is not None and mxfp8_out and h_out % 64 == 0) or
    (fused_situ is None and x_mxfp8 is not None and probs is None and out_dtype == dtypes.bfloat16)))
  tile_m = 128 if use_ro128 else (16 if (not use_mxfp8 and R <= 16 * k_per_tok and getenv("MOE_FP8_TM16", 1)) else 64)
  threads = 256
  if pre_sorted is not None:
    sorted_slots, tile_meta, tile_count, max_tiles, ps_tm = pre_sorted
    assert ps_tm == tile_m, f"pre_sorted tile_m={ps_tm} != expected {tile_m}"
  else:
    sorted_slots, tile_meta, tile_count, max_tiles = cuda_moe_group_sort(
      sel, E, tile_m, pos_buf=pos_buf, k_per_tok=k_per_tok, slot_mask=slot_mask, slot_stride=slot_stride)
  cast_pb = None if slot_mask else pos_buf
  out_f16 = int(fused_situ is not None and out_dtype == dtypes.half)
  fuse_probs = int(fused_situ is None and probs is not None)
  if use_ro128:
    if fused_situ is not None:
      x_q, x_sc = cuda_quant_mxfp8(x, pos_buf=cast_pb, rows_per_tok=max(1, k_per_tok // max(x_share, 1)))
      bg, bu = float(fused_situ[0]), float(fused_situ[1])
      name = f"cuda_moe_fp8_mxfp8_128_{O}_{I}_{x_share}_1_2_0_0_ro1"
      src = _MXFP8_TC_MMA_HELPER + _MOE_FP8_MXFP8_SITU_128_RO_BODY.format(
        name=name, O=O, h_out=h_out, I=I, x_share=x_share,
        ib_g=repr(1.0 / bg), bg_s=repr(bg), ib_u=repr(1.0 / bu), bu_s=repr(bu))
      g0 = ceildiv(h_out, 64)
      lib = _compile_cuda_fp4(dev, name, src)
      est_u = min(R, E)
      est = Estimates(ops=R * O * I * 2, mem=est_u * (O * I + O * 4) + x_rows * I + R * (h_out + h_out // 32))
      out_q = Tensor.empty((R, h_out), dtype=dtypes.uint8, device=dev)
      out_sc = Tensor.empty((R, h_out // 32), dtype=dtypes.uint8, device=dev)

      def fxn_ro_gu(*uops:UOp) -> UOp:
        lidx = UOp.special(threads, "lidx0")
        gidx0 = UOp.special(g0, "gidx0")
        gidx1 = UOp.special(max_tiles, "gidx1")
        sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
        return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

      res = out_q.custom_kernel(out_sc, w_fp8, row_scale, x_q, x_sc, sorted_slots, tile_meta, tile_count, fxn=fxn_ro_gu)
      return res[0], res[1]
    assert x_mxfp8 is not None
    x_q, x_sc = x_mxfp8
    name = f"cuda_moe_fp8_mxfp8_128_{O}_{I}_{x_share}_0_3_0_0_ro1"
    src = _MXFP8_TC_MMA_HELPER + _MOE_FP8_MXFP8_PLAIN_128_RO_BODY.format(name=name, O=O, I=I)
    g0 = ceildiv(O, 128)
    lib = _compile_cuda_fp4(dev, name, src)
    est_u = min(R, E)
    est = Estimates(ops=R * O * I * 2, mem=est_u * (O * I + O * 4) + R * (I + I // 32) + R * O * 2)
    out = Tensor.empty((R, O), dtype=dtypes.bfloat16, device=dev)

    def fxn_ro_dn(*uops:UOp) -> UOp:
      lidx = UOp.special(threads, "lidx0")
      gidx0 = UOp.special(g0, "gidx0")
      gidx1 = UOp.special(max_tiles, "gidx1")
      sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
      return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

    return out.custom_kernel(w_fp8, row_scale, x_q, x_sc, sorted_slots, tile_meta, tile_count, fxn=fxn_ro_dn)[0]
  if use_mxfp8:
    x_q, x_sc = cuda_quant_mxfp8(x, pos_buf=cast_pb, rows_per_tok=max(1, k_per_tok // max(x_share, 1)))
    name = f"cuda_moe_fp8_mxfp8_{O}_{I}_{x_share}_{int(fused_situ is not None)}_{out_f16}_{fuse_probs}_{k_per_tok if fuse_probs else 0}"
    extra_mx: list[Tensor] = []
    if fused_situ is not None:
      bg, bu = float(fused_situ[0]), float(fused_situ[1])
      out_ct = "__half" if out_f16 else "float"
      src = _MXFP8_TC_MMA_HELPER + _MOE_FP8_MXFP8_SITU_BODY.format(
        name=name, O=O, h_out=h_out, I=I, x_share=x_share, out_ct=out_ct, out_f16=out_f16,
        ib_g=repr(1.0 / bg), bg_s=repr(bg), ib_u=repr(1.0 / bu), bu_s=repr(bu))
      g0 = ceildiv(h_out, 64)
      out = Tensor.empty((R, h_out), dtype=(dtypes.half if out_f16 else dtypes.float32), device=dev)
    else:
      probs_param = ",\n    const float* __restrict__ probs" if fuse_probs else ""
      prob_load = "probs[sl]" if fuse_probs else "1.0f"
      src = _MXFP8_TC_MMA_HELPER + _MOE_FP8_MXFP8_PLAIN_BODY.format(
        name=name, O=O, I=I, x_share=x_share, fuse_probs=fuse_probs, k_per_tok=k_per_tok,
        probs_param=probs_param, prob_load=prob_load)
      g0 = ceildiv(O, 128)
      if fuse_probs and probs is not None:
        assert R % k_per_tok == 0
        out = Tensor.zeros((R // k_per_tok, O), dtype=dtypes.float32, device=dev).contiguous()
        extra_mx.append(_as_contig(probs, dtypes.float32).flatten())
      else:
        out = Tensor.empty((R, O), dtype=dtypes.float32, device=dev)
    lib = _compile_cuda_fp4(dev, name, src)
    est_u = min(R, E)
    out_bytes = (R // k_per_tok) * O * 4 if fuse_probs else R * h_out * (2 if out_f16 else 4)
    est = Estimates(ops=R * O * I * 2, mem=est_u * (O * I + O * 4) + x_rows * I + out_bytes)

    def fxn_mx(*uops:UOp) -> UOp:
      lidx = UOp.special(threads, "lidx0")
      gidx0 = UOp.special(g0, "gidx0")
      gidx1 = UOp.special(max_tiles, "gidx1")
      sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
      return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

    return out.custom_kernel(w_fp8, row_scale, x_q, x_sc, sorted_slots, tile_meta, tile_count, *extra_mx, fxn=fxn_mx)[0]
  x_h = _as_contig(x, dtypes.half) if x.dtype == dtypes.half else cuda_cast_f32_to_f16(x, pos_buf=cast_pb, rows_per_tok=max(1, k_per_tok // max(x_share, 1)))
  name = f"cuda_moe_fp8_tc_p_{O}_{I}_{x_share}_{tile_m}_{int(fused_situ is not None)}_{out_f16}_{fuse_probs}_{k_per_tok if fuse_probs else 0}"
  extra: list[Tensor] = []
  if fused_situ is not None:
    bg, bu = float(fused_situ[0]), float(fused_situ[1])
    out_ct = "__half" if out_f16 else "float"
    situ_tmpl = _MOE_FP8_GROUPED_TC_TM16_SITU_BODY if tile_m == 16 else _MOE_FP8_GROUPED_TC_SITU_BODY
    src = _FP16_TC_MMA_HELPER + situ_tmpl.format(
      name=name, O=O, h_out=h_out, I=I, x_share=x_share, tile_m=tile_m, threads=threads,
      out_ct=out_ct, out_f16=out_f16,
      ib_g=repr(1.0 / bg), bg_s=repr(bg), ib_u=repr(1.0 / bu), bu_s=repr(bu))
    g0 = ceildiv(h_out, 64)
    out = Tensor.empty((R, h_out), dtype=(dtypes.half if out_f16 else dtypes.float32), device=dev)
  else:
    probs_param = ",\n    const float* __restrict__ probs" if fuse_probs else ""
    prob_load = "probs[sl]" if fuse_probs else "1.0f"
    plain_tmpl = _MOE_FP8_GROUPED_TC_TM16_PLAIN_BODY if tile_m == 16 else _MOE_FP8_GROUPED_TC_PLAIN_BODY
    src = _FP16_TC_MMA_HELPER + plain_tmpl.format(
      name=name, O=O, I=I, x_share=x_share, tile_m=tile_m, threads=threads,
      fuse_probs=fuse_probs, k_per_tok=k_per_tok, probs_param=probs_param, prob_load=prob_load)
    g0 = ceildiv(O, 128)
    if fuse_probs and probs is not None:
      assert R % k_per_tok == 0
      out = Tensor.zeros((R // k_per_tok, O), dtype=dtypes.float32, device=dev).contiguous()
      extra.append(_as_contig(probs, dtypes.float32).flatten())
    else:
      out = Tensor.empty((R, O), dtype=dtypes.float32, device=dev)
  lib = _compile_cuda(dev, name, src)
  est_u = min(R, E)
  out_bytes = (R // k_per_tok) * O * 4 if fuse_probs else R * h_out * (2 if out_f16 else 4)
  est = Estimates(ops=R * O * I * 2, mem=est_u * (O * I + O * 4) + x_rows * I * 2 + out_bytes)

  def fxn(*uops:UOp) -> UOp:
    lidx = UOp.special(threads, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(max_tiles, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(w_fp8, row_scale, x_h, sorted_slots, tile_meta, tile_count, *extra, fxn=fxn)[0]

_DENSE_FP8_GEMM_TC_BODY = """
#include <cuda_fp8.h>
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out,
    const uint4* __restrict__ w_u4,
    const float* __restrict__ row_scale,
    const float* __restrict__ x{pb_param}) {{
  constexpr int M = {M};
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int TILE_M = {tile_m};
  constexpr int M_REPS = TILE_M / 32;
  constexpr int ROW_U4 = I / 16;
  constexpr int QKV_MODE = {qkv_mode};
  constexpr int K_OFF = {k_off};
  constexpr int V_OFF = {v_off};
  constexpr int G_OFF = {g_off};

  int n0 = blockIdx.x * 64;
  int m0 = blockIdx.y * TILE_M;
  int m_eff = {m_eff_expr};
  if (m0 >= m_eff) return;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int wm = warp >> 1;
  int wn = warp & 1;
  int gq = lane >> 2;
  int lt = lane & 3;
  int src_idx = QKV_MODE ? ((n0 >= K_OFF && n0 < V_OFF) ? 1 : ((n0 >= V_OFF && n0 < G_OFF) ? 2 : 0)) : 0;
  constexpr int X_STRIDE = QKV_MODE ? 3 : 1;

  __shared__ __align__(16) __nv_bfloat16 sh_x[TILE_M][40];
  __shared__ __align__(16) __nv_bfloat16 sh_w[64][40];

  float d[M_REPS][4][4];
  #pragma unroll
  for (int mi = 0; mi < M_REPS; mi++)
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) d[mi][ni][0] = d[mi][ni][1] = d[mi][ni][2] = d[mi][ni][3] = 0.0f;

  constexpr int X_LOADS = TILE_M * 8;
  for (int k0 = 0; k0 < I; k0 += 32) {{
    #pragma unroll
    for (int idx = tid; idx < X_LOADS; idx += 128) {{
      int mr = idx >> 3;
      int kc = (idx & 7) * 4;
      int gm = m0 + mr;
      float4 xv = (gm < m_eff) ? *reinterpret_cast<const float4*>(x + ((unsigned long long)gm * X_STRIDE + src_idx) * I + k0 + kc)
                               : make_float4(0.f, 0.f, 0.f, 0.f);
      __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(&sh_x[mr][kc]);
      dst[0] = __floats2bfloat162_rn(xv.x, xv.y);
      dst[1] = __floats2bfloat162_rn(xv.z, xv.w);
    }}
    {{
      int nr = tid >> 1;
      int kc = (tid & 1) * 16;
      int gn = n0 + nr;
      __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(&sh_w[nr][kc]);
      if (gn < O) {{
        uint4 w4 = w_u4[(unsigned long long)gn * ROW_U4 + ((k0 + kc) >> 4)];
        const __nv_fp8x2_e4m3* p = reinterpret_cast<const __nv_fp8x2_e4m3*>(&w4);
        #pragma unroll
        for (int e = 0; e < 8; e++) {{
          float2 f = static_cast<float2>(p[e]);
          dst[e] = __floats2bfloat162_rn(f.x, f.y);
        }}
      }} else {{
        __nv_bfloat162 z = __floats2bfloat162_rn(0.f, 0.f);
        #pragma unroll
        for (int e = 0; e < 8; e++) dst[e] = z;
      }}
    }}
    __syncthreads();

    #pragma unroll
    for (int ks = 0; ks < 2; ks++) {{
      #pragma unroll
      for (int mi = 0; mi < M_REPS; mi++) {{
        int mr_base = wm * (M_REPS * 16) + mi * 16;
        const unsigned int* sx0 = reinterpret_cast<const unsigned int*>(&sh_x[mr_base + gq][ks * 16]);
        const unsigned int* sx1 = reinterpret_cast<const unsigned int*>(&sh_x[mr_base + gq + 8][ks * 16]);
        unsigned int a0 = sx0[lt], a1 = sx1[lt], a2 = sx0[4 + lt], a3 = sx1[4 + lt];
        #pragma unroll
        for (int ni = 0; ni < 4; ni++) {{
          const unsigned int* sw = reinterpret_cast<const unsigned int*>(&sh_w[wn * 32 + ni * 8 + gq][ks * 16]);
          tc_mma_m16n8k16(d[mi][ni], a0, a1, a2, a3, sw[lt], sw[4 + lt]);
        }}
      }}
    }}
    __syncthreads();
  }}

  #pragma unroll
  for (int mi = 0; mi < M_REPS; mi++) {{
    int gm0 = m0 + wm * (M_REPS * 16) + mi * 16 + gq;
    int gm1 = gm0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) {{
      int col = n0 + wn * 32 + ni * 8 + 2 * lt;
      float sc0 = (col < O) ? row_scale[col] : 0.f;
      float sc1 = (col + 1 < O) ? row_scale[col + 1] : 0.f;
      if (gm0 < m_eff) {{
        if (col < O) out[(unsigned long long)gm0 * O + col] = d[mi][ni][0] * sc0;
        if (col + 1 < O) out[(unsigned long long)gm0 * O + col + 1] = d[mi][ni][1] * sc1;
      }}
      if (gm1 < m_eff) {{
        if (col < O) out[(unsigned long long)gm1 * O + col] = d[mi][ni][2] * sc0;
        if (col + 1 < O) out[(unsigned long long)gm1 * O + col + 1] = d[mi][ni][3] * sc1;
      }}
    }}
  }}
}}
"""

_DENSE_FP8_MXFP8_128x128_BODY = """
{out_hdr}extern "C" __global__ void __launch_bounds__(256, 2) {name}(
    {out_ct}* __restrict__ out,
    const uint4* __restrict__ w_u4,
    const float* __restrict__ row_scale,
    const uint4* __restrict__ x_q_u4,
    const unsigned short* __restrict__ x_sc_u16{pb_param}) {{
  constexpr int M = {M};
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int X_U4 = I / 16;
  constexpr int W_U4 = I / 16;
  constexpr int NB = I / 64;
  constexpr int QKV_MODE = {qkv_mode};
  constexpr int K_OFF = {k_off};
  constexpr int V_OFF = {v_off};
  constexpr int G_OFF = {g_off};
  constexpr int X_STRIDE = QKV_MODE ? 3 : 1;

  constexpr int GN_TILES = (O + 127) / 128;
  constexpr int GM_TILES = (M + 127) / 128;
  constexpr int SWZ_N = 4;
  int linear_id = blockIdx.y * GN_TILES + blockIdx.x;
  int tiles_per_grp = SWZ_N * GM_TILES;
  int grp = linear_id / tiles_per_grp;
  int rem = linear_id - grp * tiles_per_grp;
  int grp_n = (GN_TILES - grp * SWZ_N < SWZ_N) ? (GN_TILES - grp * SWZ_N) : SWZ_N;
  int n0 = (grp * SWZ_N + (rem % grp_n)) * 128;
  int m0 = (rem / grp_n) * 128;
  int m_eff = {m_eff_expr};
  if (m0 >= m_eff) return;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int wm = warp >> 1;  // 0..3 (32 M-rows per warp -> 128 rows/CTA)
  int wn = warp & 1;   // 0..1 (64 N-cols per warp -> 128 cols/CTA)
  int gq = lane >> 2;
  int lt = lane & 3;
  int src_idx = QKV_MODE ? ((n0 >= K_OFF && n0 < V_OFF) ? 1 : ((n0 >= V_OFF && n0 < G_OFF) ? 2 : 0)) : 0;

  __shared__ __align__(16) unsigned char sh_x[2][128][80];
  __shared__ __align__(16) unsigned char sh_xsc[2][128][2];
  __shared__ __align__(16) unsigned char sh_w[2][128][80];

  float d[2][8][4];
  #pragma unroll
  for (int mi = 0; mi < 2; mi++)
    #pragma unroll
    for (int ni = 0; ni < 8; ni++) d[mi][ni][0] = d[mi][ni][1] = d[mi][ni][2] = d[mi][ni][3] = 0.0f;

  int xm = tid >> 2;   // 0..63
  int xk4 = tid & 3;   // 0..3
  int gm_a = m0 + xm;
  int gm_b = m0 + 64 + xm;
  int gn_a = n0 + xm;
  int gn_b = n0 + 64 + xm;
  unsigned long long x_row_a = (gm_a < m_eff) ? ((unsigned long long)gm_a * X_STRIDE + src_idx) : 0ULL;
  unsigned long long x_row_b = (gm_b < m_eff) ? ((unsigned long long)gm_b * X_STRIDE + src_idx) : 0ULL;

  auto issue = [&](int st, int blk_k) {{
    unsigned long long xa_off = (gm_a < m_eff) ? (x_row_a * X_U4 + blk_k * 4 + xk4) : 0ULL;
    unsigned long long xb_off = (gm_b < m_eff) ? (x_row_b * X_U4 + blk_k * 4 + xk4) : 0ULL;
    unsigned long long wa_off = (gn_a < O) ? ((unsigned long long)gn_a * W_U4 + blk_k * 4 + xk4) : 0ULL;
    unsigned long long wb_off = (gn_b < O) ? ((unsigned long long)gn_b * W_U4 + blk_k * 4 + xk4) : 0ULL;
    cp_async_cg_16(&sh_x[st][xm][xk4 * 16], &x_q_u4[xa_off], gm_a < m_eff);
    cp_async_cg_16(&sh_x[st][64 + xm][xk4 * 16], &x_q_u4[xb_off], gm_b < m_eff);
    cp_async_cg_16(&sh_w[st][xm][xk4 * 16], &w_u4[wa_off], gn_a < O);
    cp_async_cg_16(&sh_w[st][64 + xm][xk4 * 16], &w_u4[wb_off], gn_b < O);
    if (xk4 == 0) {{
      unsigned short s0 = (gm_a < m_eff) ? x_sc_u16[x_row_a * NB + blk_k] : 0x7F7Fu;
      unsigned short s1 = (gm_b < m_eff) ? x_sc_u16[x_row_b * NB + blk_k] : 0x7F7Fu;
      sh_xsc[st][xm][0] = static_cast<unsigned char>(s0 & 0xFFu);
      sh_xsc[st][xm][1] = static_cast<unsigned char>(s0 >> 8);
      sh_xsc[st][64 + xm][0] = static_cast<unsigned char>(s1 & 0xFFu);
      sh_xsc[st][64 + xm][1] = static_cast<unsigned char>(s1 >> 8);
    }}
    cp_async_commit();
  }};

  issue(0, 0);
  for (int blk = 0; blk < NB; blk++) {{
    cp_async_wait<0>();
    __syncthreads();
    int st = blk & 1;
    if (blk + 1 < NB) issue(st ^ 1, blk + 1);

    int r0 = wm * 32;
    int r1 = r0 + 16;
    #pragma unroll
    for (int k32 = 0; k32 < 2; k32++) {{
      unsigned int a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
      mxfp8_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, &sh_x[st][r0 + (lane & 15)][k32 * 32 + ((lane >> 4) * 16)]);
      mxfp8_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, &sh_x[st][r1 + (lane & 15)][k32 * 32 + ((lane >> 4) * 16)]);
      unsigned int sfa0 = (lane & 1) ? sh_xsc[st][r0 + gq + 8][k32] : sh_xsc[st][r0 + gq][k32];
      unsigned int sfa1 = (lane & 1) ? sh_xsc[st][r1 + gq + 8][k32] : sh_xsc[st][r1 + gq][k32];
      #pragma unroll
      for (int ni = 0; ni < 8; ni++) {{
        unsigned int b0, b1;
        mxfp8_ldmatrix_x2(b0, b1, &sh_w[st][wn * 64 + ni * 8 + (lane & 7)][k32 * 32 + (((lane >> 3) & 1) * 16)]);
        tc_mma_m16n8k32_mxfp8(d[0][ni], a0_0, a1_0, a2_0, a3_0, b0, b1, sfa0, 127u);
        tc_mma_m16n8k32_mxfp8(d[1][ni], a0_1, a1_1, a2_1, a3_1, b0, b1, sfa1, 127u);
      }}
    }}
  }}
  cp_async_wait<0>();

  #pragma unroll
  for (int mi = 0; mi < 2; mi++) {{
    int gm0 = m0 + wm * 32 + mi * 16 + gq;
    int gm1 = gm0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 8; ni++) {{
      int col = n0 + wn * 64 + ni * 8 + 2 * lt;
      float sc0 = (col < O) ? row_scale[col] : 0.f;
      float sc1 = (col + 1 < O) ? row_scale[col + 1] : 0.f;
      if (gm0 < m_eff) {{
        {out_store_0}
      }}
      if (gm1 < m_eff) {{
        {out_store_1}
      }}
    }}
  }}
}}
"""


_DENSE_FP8_GEMM_TC_PIPE_BODY = """
#include <cuda_fp8.h>
extern "C" __global__ void __launch_bounds__({threads}) {name}(
    float* __restrict__ out,
    const uint4* __restrict__ w_u4,
    const float* __restrict__ row_scale,
    const uint4* __restrict__ x_h_u4{pb_param}) {{
  constexpr int M = {M};
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int TILE_M = {tile_m};
  constexpr int X_STEP = TILE_M / 4;
  constexpr int W_ITERS = (TILE_M == 128) ? 1 : 2;
  constexpr int W_STEP = 64 / W_ITERS;
  constexpr int X_U4 = I / 8;
  constexpr int W_U4 = I / 16;
  constexpr int NB = I / 64;
  constexpr int QKV_MODE = {qkv_mode};
  constexpr int K_OFF = {k_off};
  constexpr int V_OFF = {v_off};
  constexpr int G_OFF = {g_off};
  constexpr int X_STRIDE = QKV_MODE ? 3 : 1;

  int n0 = blockIdx.x * 64;
  int m0 = blockIdx.y * TILE_M;
  int m_eff = {m_eff_expr};
  if (m0 >= m_eff) return;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int wm = warp >> 1;  // 0..3 (TILE_M=128) or 0..1 (TILE_M=64)
  int wn = warp & 1;   // 0..1
  int gq = lane >> 2;
  int lt = lane & 3;
  int src_idx = QKV_MODE ? ((n0 >= K_OFF && n0 < V_OFF) ? 1 : ((n0 >= V_OFF && n0 < G_OFF) ? 2 : 0)) : 0;

  __shared__ __align__(16) __half sh_x[TILE_M][72];
  __shared__ __align__(16) __half sh_w[64][72];

  float d[2][4][4];
  #pragma unroll
  for (int mi = 0; mi < 2; mi++)
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) d[mi][ni][0] = d[mi][ni][1] = d[mi][ni][2] = d[mi][ni][3] = 0.0f;

  int xm0 = tid >> 3;  // 0..X_STEP-1
  int xk8 = tid & 7;   // 0..7
  int wnr0 = tid >> 2; // 0..W_STEP-1
  int wkc = tid & 3;   // 0..3

  // Prologue: prefetch blk=0
  uint4 x_reg[4];
  #pragma unroll
  for (int it = 0; it < 4; it++) {{
    int gm = m0 + it * X_STEP + xm0;
    x_reg[it] = (gm < m_eff) ? x_h_u4[((unsigned long long)gm * X_STRIDE + src_idx) * X_U4 + xk8] : make_uint4(0, 0, 0, 0);
  }}
  uint4 w_reg[W_ITERS];
  #pragma unroll
  for (int it = 0; it < W_ITERS; it++) {{
    int gn = n0 + it * W_STEP + wnr0;
    w_reg[it] = (gn < O) ? w_u4[(unsigned long long)gn * W_U4 + wkc] : make_uint4(0, 0, 0, 0);
  }}

  for (int blk = 0; blk < NB; blk++) {{
    #pragma unroll
    for (int it = 0; it < 4; it++) *reinterpret_cast<uint4*>(&sh_x[it * X_STEP + xm0][xk8 * 8]) = x_reg[it];
    #pragma unroll
    for (int it = 0; it < W_ITERS; it++) {{
      __half2* dst = reinterpret_cast<__half2*>(&sh_w[it * W_STEP + wnr0][wkc * 16]);
      const __nv_fp8x2_storage_t* p = reinterpret_cast<const __nv_fp8x2_storage_t*>(&w_reg[it]);
      #pragma unroll
      for (int e = 0; e < 8; e++) {{
        __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(p[e], __NV_E4M3);
        dst[e] = *reinterpret_cast<__half2*>(&hr);
      }}
    }}
    __syncthreads();

    if (blk + 1 < NB) {{
      int nb1 = blk + 1;
      #pragma unroll
      for (int it = 0; it < 4; it++) {{
        int gm = m0 + it * X_STEP + xm0;
        x_reg[it] = (gm < m_eff) ? x_h_u4[((unsigned long long)gm * X_STRIDE + src_idx) * X_U4 + nb1 * 8 + xk8] : make_uint4(0, 0, 0, 0);
      }}
      #pragma unroll
      for (int it = 0; it < W_ITERS; it++) {{
        int gn = n0 + it * W_STEP + wnr0;
        w_reg[it] = (gn < O) ? w_u4[(unsigned long long)gn * W_U4 + nb1 * 4 + wkc] : make_uint4(0, 0, 0, 0);
      }}
    }}

    #pragma unroll
    for (int ks = 0; ks < 4; ks++) {{
      unsigned int a[2][4];
      #pragma unroll
      for (int mi = 0; mi < 2; mi++) {{
        ldmatrix_x4(a[mi][0], a[mi][1], a[mi][2], a[mi][3], &sh_x[wm * 32 + mi * 16 + (lane & 15)][ks * 16 + ((lane >> 4) * 8)]);
      }}
      #pragma unroll
      for (int ni = 0; ni < 4; ni++) {{
        unsigned int b0, b1;
        ldmatrix_x2(b0, b1, &sh_w[wn * 32 + ni * 8 + (lane & 7)][ks * 16 + (((lane >> 3) & 1) * 8)]);
        tc_mma_m16n8k16_f16(d[0][ni], a[0][0], a[0][1], a[0][2], a[0][3], b0, b1);
        tc_mma_m16n8k16_f16(d[1][ni], a[1][0], a[1][1], a[1][2], a[1][3], b0, b1);
      }}
    }}
    __syncthreads();
  }}

  #pragma unroll
  for (int mi = 0; mi < 2; mi++) {{
    int gm0 = m0 + wm * 32 + mi * 16 + gq;
    int gm1 = gm0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) {{
      int col = n0 + wn * 32 + ni * 8 + 2 * lt;
      float sc0 = (col < O) ? row_scale[col] : 0.f;
      float sc1 = (col + 1 < O) ? row_scale[col + 1] : 0.f;
      if (gm0 < m_eff) {{
        if (col < O) out[(unsigned long long)gm0 * O + col] = d[mi][ni][0] * sc0;
        if (col + 1 < O) out[(unsigned long long)gm0 * O + col + 1] = d[mi][ni][1] * sc1;
      }}
      if (gm1 < m_eff) {{
        if (col < O) out[(unsigned long long)gm1 * O + col] = d[mi][ni][2] * sc0;
        if (col + 1 < O) out[(unsigned long long)gm1 * O + col + 1] = d[mi][ni][3] * sc1;
      }}
    }}
  }}
}}
"""

_DENSE_FP8_GEMM_TC_PIPE_64x128_BODY = """
#include <cuda_fp8.h>
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,
    const uint4* __restrict__ w_u4,
    const float* __restrict__ row_scale,
    const uint4* __restrict__ x_h_u4{pb_param}) {{
  constexpr int M = {M};
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int X_U4 = I / 8;
  constexpr int W_U4 = I / 16;
  constexpr int NB = I / 64;
  constexpr int QKV_MODE = {qkv_mode};
  constexpr int K_OFF = {k_off};
  constexpr int V_OFF = {v_off};
  constexpr int G_OFF = {g_off};
  constexpr int X_STRIDE = QKV_MODE ? 3 : 1;

  constexpr int GN_TILES = (O + 127) / 128;
  constexpr int GM_TILES = (M + 63) / 64;
  constexpr int SWZ_N = 4;
  int linear_id = blockIdx.y * GN_TILES + blockIdx.x;
  int tiles_per_grp = SWZ_N * GM_TILES;
  int grp = linear_id / tiles_per_grp;
  int rem = linear_id - grp * tiles_per_grp;
  int grp_n = (GN_TILES - grp * SWZ_N < SWZ_N) ? (GN_TILES - grp * SWZ_N) : SWZ_N;
  int n0 = (grp * SWZ_N + (rem % grp_n)) * 128;
  int m0 = (rem / grp_n) * 64;
  int m_eff = {m_eff_expr};
  if (m0 >= m_eff) return;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int wm = warp >> 2;  // 0..1 (32 M-rows per warp)
  int wn = warp & 3;   // 0..3 (32 N-cols per warp -> 128 cols/CTA)
  int gq = lane >> 2;
  int lt = lane & 3;
  int src_idx = QKV_MODE ? ((n0 >= K_OFF && n0 < V_OFF) ? 1 : ((n0 >= V_OFF && n0 < G_OFF) ? 2 : 0)) : 0;

  __shared__ __align__(16) __half sh_x[64][72];
  __shared__ __align__(16) __half sh_w[128][72];

  float d[2][4][4];
  #pragma unroll
  for (int mi = 0; mi < 2; mi++)
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) d[mi][ni][0] = d[mi][ni][1] = d[mi][ni][2] = d[mi][ni][3] = 0.0f;

  int xm0 = tid >> 3;  // 0..31
  int xk8 = tid & 7;   // 0..7
  int wnr0 = tid >> 2; // 0..63
  int wkc = tid & 3;   // 0..3
  int gm_a = m0 + xm0;
  int gm_b = m0 + 32 + xm0;
  int gn_a = n0 + wnr0;
  int gn_b = n0 + 64 + wnr0;

  uint4 xr0 = (gm_a < m_eff) ? x_h_u4[((unsigned long long)gm_a * X_STRIDE + src_idx) * X_U4 + xk8] : make_uint4(0u, 0u, 0u, 0u);
  uint4 xr1 = (gm_b < m_eff) ? x_h_u4[((unsigned long long)gm_b * X_STRIDE + src_idx) * X_U4 + xk8] : make_uint4(0u, 0u, 0u, 0u);
  uint4 wr0 = (gn_a < O) ? w_u4[(unsigned long long)gn_a * W_U4 + wkc] : make_uint4(0u, 0u, 0u, 0u);
  uint4 wr1 = (gn_b < O) ? w_u4[(unsigned long long)gn_b * W_U4 + wkc] : make_uint4(0u, 0u, 0u, 0u);
  __half2 hz = __floats2half2_rn(0.0f, 0.0f);

  for (int blk = 0; blk < NB; blk++) {{
    *reinterpret_cast<uint4*>(&sh_x[xm0][xk8 * 8]) = xr0;
    *reinterpret_cast<uint4*>(&sh_x[32 + xm0][xk8 * 8]) = xr1;
    {{
      __half2* d0 = reinterpret_cast<__half2*>(&sh_w[wnr0][wkc * 16]);
      __half2* d1 = reinterpret_cast<__half2*>(&sh_w[64 + wnr0][wkc * 16]);
      if (gn_a < O) {{
        const __nv_fp8x2_storage_t* p0 = reinterpret_cast<const __nv_fp8x2_storage_t*>(&wr0);
        #pragma unroll
        for (int e = 0; e < 8; e++) {{
          __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(p0[e], __NV_E4M3);
          d0[e] = *reinterpret_cast<__half2*>(&h0);
        }}
      }} else {{
        #pragma unroll
        for (int e = 0; e < 8; e++) d0[e] = hz;
      }}
      if (gn_b < O) {{
        const __nv_fp8x2_storage_t* p1 = reinterpret_cast<const __nv_fp8x2_storage_t*>(&wr1);
        #pragma unroll
        for (int e = 0; e < 8; e++) {{
          __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(p1[e], __NV_E4M3);
          d1[e] = *reinterpret_cast<__half2*>(&h1);
        }}
      }} else {{
        #pragma unroll
        for (int e = 0; e < 8; e++) d1[e] = hz;
      }}
    }}
    __syncthreads();

    int nb1 = blk + 1;
    if (nb1 < NB) {{
      xr0 = (gm_a < m_eff) ? x_h_u4[((unsigned long long)gm_a * X_STRIDE + src_idx) * X_U4 + nb1 * 8 + xk8] : make_uint4(0u, 0u, 0u, 0u);
      xr1 = (gm_b < m_eff) ? x_h_u4[((unsigned long long)gm_b * X_STRIDE + src_idx) * X_U4 + nb1 * 8 + xk8] : make_uint4(0u, 0u, 0u, 0u);
      if (gn_a < O) wr0 = w_u4[(unsigned long long)gn_a * W_U4 + nb1 * 4 + wkc];
      if (gn_b < O) wr1 = w_u4[(unsigned long long)gn_b * W_U4 + nb1 * 4 + wkc];
    }}

    #pragma unroll
    for (int ks = 0; ks < 4; ks++) {{
      unsigned int a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
      ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, &sh_x[wm * 32 + (lane & 15)][ks * 16 + ((lane >> 4) * 8)]);
      ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, &sh_x[wm * 32 + 16 + (lane & 15)][ks * 16 + ((lane >> 4) * 8)]);
      #pragma unroll
      for (int ni = 0; ni < 4; ni++) {{
        unsigned int b0, b1;
        ldmatrix_x2(b0, b1, &sh_w[wn * 32 + ni * 8 + (lane & 7)][ks * 16 + (((lane >> 3) & 1) * 8)]);
        tc_mma_m16n8k16_f16(d[0][ni], a0_0, a1_0, a2_0, a3_0, b0, b1);
        tc_mma_m16n8k16_f16(d[1][ni], a0_1, a1_1, a2_1, a3_1, b0, b1);
      }}
    }}
    if (nb1 < NB) __syncthreads();
  }}

  #pragma unroll
  for (int mi = 0; mi < 2; mi++) {{
    int gm0 = m0 + wm * 32 + mi * 16 + gq;
    int gm1 = gm0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) {{
      int col = n0 + wn * 32 + ni * 8 + 2 * lt;
      float sc0 = (col < O) ? row_scale[col] : 0.f;
      float sc1 = (col + 1 < O) ? row_scale[col + 1] : 0.f;
      if (gm0 < m_eff) {{
        if (col < O) out[(unsigned long long)gm0 * O + col] = d[mi][ni][0] * sc0;
        if (col + 1 < O) out[(unsigned long long)gm0 * O + col + 1] = d[mi][ni][1] * sc1;
      }}
      if (gm1 < m_eff) {{
        if (col < O) out[(unsigned long long)gm1 * O + col] = d[mi][ni][2] * sc0;
        if (col + 1 < O) out[(unsigned long long)gm1 * O + col + 1] = d[mi][ni][3] * sc1;
      }}
    }}
  }}
}}
"""

_DENSE_FP8_GEMM_TC_PIPE_SMALL_BODY = """
#include <cuda_fp8.h>
{x_helper}extern "C" __global__ void __launch_bounds__({threads}) {name}(
    float* __restrict__ out,
    const uint4* __restrict__ w_u4,
    const float* __restrict__ row_scale,
    const {x_ct}* __restrict__ x_in{pb_param}) {{
  constexpr int M = {M};
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int TILE_M = {tile_m};
  constexpr int TILE_N = {tile_n};
  constexpr int THREADS = {threads};
  constexpr int W_STEP = THREADS / 4; // 32 for 128t, 64 for 256t
  constexpr int W_ITERS = (TILE_N + W_STEP - 1) / W_STEP;
  constexpr int N_PER_WARP = TILE_N / 4;
  constexpr int NI_ITERS = N_PER_WARP / 8;
  constexpr int X_U4 = I / 8;
  constexpr int X_F4 = I / 4;
  constexpr int W_U4 = I / 16;
  constexpr int NB = I / 64;
  constexpr int QKV_MODE = {qkv_mode};
  constexpr int K_OFF = {k_off};
  constexpr int V_OFF = {v_off};
  constexpr int G_OFF = {g_off};
  constexpr int X_STRIDE = QKV_MODE ? 3 : 1;

  int n0 = blockIdx.x * TILE_N;
  int m0 = blockIdx.y * TILE_M;
  int m_eff = {m_eff_expr};
  if (m0 >= m_eff) return;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int wm = warp >> 2;  // 0 for 128t, 0..1 for 256t
  int wn = warp & 3;   // 0..3 (N_PER_WARP N-cols/warp -> TILE_N cols/CTA)
  int gq = lane >> 2;
  int lt = lane & 3;
  int src_idx = QKV_MODE ? ((n0 >= K_OFF && n0 < V_OFF) ? 1 : ((n0 >= V_OFF && n0 < G_OFF) ? 2 : 0)) : 0;

  __shared__ __align__(16) __half sh_x[TILE_M][72];
  __shared__ __align__(16) __half sh_w[TILE_N][72];

  float d[NI_ITERS][4];
  #pragma unroll
  for (int ni = 0; ni < NI_ITERS; ni++) d[ni][0] = d[ni][1] = d[ni][2] = d[ni][3] = 0.0f;

  int xm0 = tid >> 3;  // 0..15 (128t) or 0..31 (256t)
  int xk8 = tid & 7;   // 0..7
  int wnr = tid >> 2;  // 0..31 (128t) or 0..63 (256t)
  int wkc = tid & 3;   // 0..3
  int gm_a = m0 + xm0;
  unsigned long long x_row_base = (unsigned long long)gm_a * X_STRIDE + src_idx;
  int gn0 = n0 + wnr;
  int gn1 = n0 + W_STEP + wnr;
  int gn2 = n0 + 2 * W_STEP + wnr;
  int gn3 = n0 + 3 * W_STEP + wnr;

  uint4 xr0 = (gm_a < m_eff) ? {x_load_0} : make_uint4(0u, 0u, 0u, 0u);
  uint4 wr0 = (wnr < TILE_N && gn0 < O) ? w_u4[(unsigned long long)gn0 * W_U4 + wkc] : make_uint4(0u, 0u, 0u, 0u);
  uint4 wr1 = (W_ITERS >= 2 && gn1 < O) ? w_u4[(unsigned long long)gn1 * W_U4 + wkc] : make_uint4(0u, 0u, 0u, 0u);
  uint4 wr2 = (W_ITERS >= 4 && gn2 < O) ? w_u4[(unsigned long long)gn2 * W_U4 + wkc] : make_uint4(0u, 0u, 0u, 0u);
  uint4 wr3 = (W_ITERS >= 4 && gn3 < O) ? w_u4[(unsigned long long)gn3 * W_U4 + wkc] : make_uint4(0u, 0u, 0u, 0u);
  __half2 hz = __floats2half2_rn(0.0f, 0.0f);

  #define _CVT_FP8_ROW(ROW_SH, GN, WR) do {{ \
    __half2* _dst = reinterpret_cast<__half2*>(&sh_w[ROW_SH][wkc * 16]); \
    if ((GN) < O) {{ \
      const __nv_fp8x2_storage_t* _p = reinterpret_cast<const __nv_fp8x2_storage_t*>(&(WR)); \
      _Pragma("unroll") \
      for (int _e = 0; _e < 8; _e++) {{ \
        __half2_raw _h = __nv_cvt_fp8x2_to_halfraw2(_p[_e], __NV_E4M3); \
        _dst[_e] = *reinterpret_cast<__half2*>(&_h); \
      }} \
    }} else {{ \
      _Pragma("unroll") \
      for (int _e = 0; _e < 8; _e++) _dst[_e] = hz; \
    }} \
  }} while (0)

  for (int blk = 0; blk < NB; blk++) {{
    *reinterpret_cast<uint4*>(&sh_x[xm0][xk8 * 8]) = xr0;
    if (wnr < TILE_N) {{ _CVT_FP8_ROW(wnr, gn0, wr0); }}
    if constexpr (W_ITERS >= 2) {{ _CVT_FP8_ROW(W_STEP + wnr, gn1, wr1); }}
    if constexpr (W_ITERS >= 4) {{
      _CVT_FP8_ROW(2 * W_STEP + wnr, gn2, wr2);
      _CVT_FP8_ROW(3 * W_STEP + wnr, gn3, wr3);
    }}
    __syncthreads();

    int nb1 = blk + 1;
    if (nb1 < NB) {{
      xr0 = (gm_a < m_eff) ? {x_load_nb1} : make_uint4(0u, 0u, 0u, 0u);
      if (wnr < TILE_N && gn0 < O) wr0 = w_u4[(unsigned long long)gn0 * W_U4 + nb1 * 4 + wkc];
      if constexpr (W_ITERS >= 2) {{ if (gn1 < O) wr1 = w_u4[(unsigned long long)gn1 * W_U4 + nb1 * 4 + wkc]; }}
      if constexpr (W_ITERS >= 4) {{
        if (gn2 < O) wr2 = w_u4[(unsigned long long)gn2 * W_U4 + nb1 * 4 + wkc];
        if (gn3 < O) wr3 = w_u4[(unsigned long long)gn3 * W_U4 + nb1 * 4 + wkc];
      }}
    }}

    #pragma unroll
    for (int ks = 0; ks < 4; ks++) {{
      unsigned int a0, a1, a2, a3;
      ldmatrix_x4(a0, a1, a2, a3, &sh_x[wm * 16 + (lane & 15)][ks * 16 + ((lane >> 4) * 8)]);
      #pragma unroll
      for (int ni = 0; ni < NI_ITERS; ni++) {{
        unsigned int b0, b1;
        ldmatrix_x2(b0, b1, &sh_w[wn * N_PER_WARP + ni * 8 + (lane & 7)][ks * 16 + (((lane >> 3) & 1) * 8)]);
        tc_mma_m16n8k16_f16(d[ni], a0, a1, a2, a3, b0, b1);
      }}
    }}
    if (nb1 < NB) __syncthreads();
  }}
  #undef _CVT_FP8_ROW

  int gm0 = m0 + wm * 16 + gq;
  int gm1 = gm0 + 8;
  #pragma unroll
  for (int ni = 0; ni < NI_ITERS; ni++) {{
    int col = n0 + wn * N_PER_WARP + ni * 8 + 2 * lt;
    float sc0 = (col < O) ? row_scale[col] : 0.f;
    float sc1 = (col + 1 < O) ? row_scale[col + 1] : 0.f;
    if (gm0 < m_eff) {{
      if (col < O) out[(unsigned long long)gm0 * O + col] = d[ni][0] * sc0;
      if (col + 1 < O) out[(unsigned long long)gm0 * O + col + 1] = d[ni][1] * sc1;
    }}
    if (gm1 < m_eff) {{
      if (col < O) out[(unsigned long long)gm1 * O + col] = d[ni][2] * sc0;
      if (col + 1 < O) out[(unsigned long long)gm1 * O + col + 1] = d[ni][3] * sc1;
    }}
  }}
}}
"""

_DENSE_FP8_MXFP8_64x128_BODY = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,
    const uint4* __restrict__ w_u4,
    const float* __restrict__ row_scale,
    const uint4* __restrict__ x_q_u4,
    const unsigned short* __restrict__ x_sc_u16{pb_param}) {{
  constexpr int M = {M};
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int X_U4 = I / 16;
  constexpr int W_U4 = I / 16;
  constexpr int NB = I / 64;
  constexpr int QKV_MODE = {qkv_mode};
  constexpr int K_OFF = {k_off};
  constexpr int V_OFF = {v_off};
  constexpr int G_OFF = {g_off};
  constexpr int X_STRIDE = QKV_MODE ? 3 : 1;

  constexpr int GN_TILES = (O + 127) / 128;
  constexpr int GM_TILES = (M + 63) / 64;
  constexpr int SWZ_N = 4;
  int linear_id = blockIdx.y * GN_TILES + blockIdx.x;
  int tiles_per_grp = SWZ_N * GM_TILES;
  int grp = linear_id / tiles_per_grp;
  int rem = linear_id - grp * tiles_per_grp;
  int grp_n = (GN_TILES - grp * SWZ_N < SWZ_N) ? (GN_TILES - grp * SWZ_N) : SWZ_N;
  int n0 = (grp * SWZ_N + (rem % grp_n)) * 128;
  int m0 = (rem / grp_n) * 64;
  int m_eff = {m_eff_expr};
  if (m0 >= m_eff) return;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int wm = warp >> 2;  // 0..1 (32 M-rows per warp)
  int wn = warp & 3;   // 0..3 (32 N-cols per warp -> 128 cols/CTA)
  int gq = lane >> 2;
  int lt = lane & 3;
  int src_idx = QKV_MODE ? ((n0 >= K_OFF && n0 < V_OFF) ? 1 : ((n0 >= V_OFF && n0 < G_OFF) ? 2 : 0)) : 0;

  __shared__ __align__(16) unsigned char sh_x[64][80];
  __shared__ __align__(16) unsigned char sh_xsc[64][4];
  __shared__ __align__(16) unsigned char sh_w[128][80];

  float d[2][4][4];
  #pragma unroll
  for (int mi = 0; mi < 2; mi++)
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) d[mi][ni][0] = d[mi][ni][1] = d[mi][ni][2] = d[mi][ni][3] = 0.0f;

  int xm = tid >> 2;   // 0..63
  int xk4 = tid & 3;   // 0..3
  int gm = m0 + xm;
  int gn_a = n0 + xm;
  int gn_b = n0 + 64 + xm;
  unsigned long long x_row_base = (gm < m_eff) ? ((unsigned long long)gm * X_STRIDE + src_idx) : 0ULL;

  uint4 xr = (gm < m_eff) ? x_q_u4[x_row_base * X_U4 + xk4] : make_uint4(0u, 0u, 0u, 0u);
  unsigned short xsc = (xk4 == 0 && gm < m_eff) ? x_sc_u16[x_row_base * NB] : 0x7F7Fu;
  uint4 wr0 = (gn_a < O) ? w_u4[(unsigned long long)gn_a * W_U4 + xk4] : make_uint4(0u, 0u, 0u, 0u);
  uint4 wr1 = (gn_b < O) ? w_u4[(unsigned long long)gn_b * W_U4 + xk4] : make_uint4(0u, 0u, 0u, 0u);

  for (int blk = 0; blk < NB; blk++) {{
    *reinterpret_cast<uint4*>(&sh_x[xm][xk4 * 16]) = xr;
    if (xk4 == 0) {{
      sh_xsc[xm][0] = static_cast<unsigned char>(xsc & 0xFFu);
      sh_xsc[xm][1] = static_cast<unsigned char>(xsc >> 8);
    }}
    *reinterpret_cast<uint4*>(&sh_w[xm][xk4 * 16]) = wr0;
    *reinterpret_cast<uint4*>(&sh_w[64 + xm][xk4 * 16]) = wr1;
    __syncthreads();

    int nb1 = blk + 1;
    if (nb1 < NB) {{
      if (gm < m_eff) {{
        xr = x_q_u4[x_row_base * X_U4 + nb1 * 4 + xk4];
        if (xk4 == 0) xsc = x_sc_u16[x_row_base * NB + nb1];
      }}
      if (gn_a < O) wr0 = w_u4[(unsigned long long)gn_a * W_U4 + nb1 * 4 + xk4];
      if (gn_b < O) wr1 = w_u4[(unsigned long long)gn_b * W_U4 + nb1 * 4 + xk4];
    }}

    int r0 = wm * 32;
    int r1 = r0 + 16;
    #pragma unroll
    for (int k32 = 0; k32 < 2; k32++) {{
      unsigned int a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
      mxfp8_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, &sh_x[r0 + (lane & 15)][k32 * 32 + ((lane >> 4) * 16)]);
      mxfp8_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, &sh_x[r1 + (lane & 15)][k32 * 32 + ((lane >> 4) * 16)]);
      unsigned int sfa0 = (lane & 1) ? sh_xsc[r0 + gq + 8][k32] : sh_xsc[r0 + gq][k32];
      unsigned int sfa1 = (lane & 1) ? sh_xsc[r1 + gq + 8][k32] : sh_xsc[r1 + gq][k32];
      #pragma unroll
      for (int ni = 0; ni < 4; ni++) {{
        unsigned int b0, b1;
        mxfp8_ldmatrix_x2(b0, b1, &sh_w[wn * 32 + ni * 8 + (lane & 7)][k32 * 32 + (((lane >> 3) & 1) * 16)]);
        tc_mma_m16n8k32_mxfp8(d[0][ni], a0_0, a1_0, a2_0, a3_0, b0, b1, sfa0, 127u);
        tc_mma_m16n8k32_mxfp8(d[1][ni], a0_1, a1_1, a2_1, a3_1, b0, b1, sfa1, 127u);
      }}
    }}
    if (nb1 < NB) __syncthreads();
  }}

  #pragma unroll
  for (int mi = 0; mi < 2; mi++) {{
    int gm0 = m0 + wm * 32 + mi * 16 + gq;
    int gm1 = gm0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) {{
      int col = n0 + wn * 32 + ni * 8 + 2 * lt;
      float sc0 = (col < O) ? row_scale[col] : 0.f;
      float sc1 = (col + 1 < O) ? row_scale[col + 1] : 0.f;
      if (gm0 < m_eff) {{
        if (col < O) out[(unsigned long long)gm0 * O + col] = d[mi][ni][0] * sc0;
        if (col + 1 < O) out[(unsigned long long)gm0 * O + col + 1] = d[mi][ni][1] * sc1;
      }}
      if (gm1 < m_eff) {{
        if (col < O) out[(unsigned long long)gm1 * O + col] = d[mi][ni][2] * sc0;
        if (col + 1 < O) out[(unsigned long long)gm1 * O + col + 1] = d[mi][ni][3] * sc1;
      }}
    }}
  }}
}}
"""

_DENSE_FP8_GEMM_TC_PIPE_SMALL_SK_BODY = """
#include <cuda_fp8.h>
{x_helper}extern "C" __global__ void __launch_bounds__({threads}) {name}(
    float* __restrict__ partial,
    const uint4* __restrict__ w_u4,
    const {x_ct}* __restrict__ x_in{pb_param}) {{
  constexpr int M = {M};
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int TILE_M = {tile_m};
  constexpr int TILE_N = {tile_n};
  constexpr int THREADS = {threads};
  constexpr int SK = {sk};
  constexpr int W_STEP = THREADS / 4;
  constexpr int W_ITERS = (TILE_N + W_STEP - 1) / W_STEP;
  constexpr int N_PER_WARP = TILE_N / 4;
  constexpr int NI_ITERS = N_PER_WARP / 8;
  constexpr int X_U4 = I / 8;
  constexpr int X_F4 = I / 4;
  constexpr int W_U4 = I / 16;
  constexpr int NB = I / 64;
  constexpr int NB_PER_K = NB / SK;

  int n0 = blockIdx.x * TILE_N;
  int sk_id = blockIdx.y;
  int blk0 = sk_id * NB_PER_K;
  int blk1 = blk0 + NB_PER_K;
  int m_eff = {m_eff_expr};
  if (m_eff <= 0) return;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int wm = warp >> 2;
  int wn = warp & 3;
  int gq = lane >> 2;
  int lt = lane & 3;

  __shared__ __align__(16) __half sh_x[TILE_M][72];
  __shared__ __align__(16) __half sh_w[TILE_N][72];

  float d[NI_ITERS][4];
  #pragma unroll
  for (int ni = 0; ni < NI_ITERS; ni++) d[ni][0] = d[ni][1] = d[ni][2] = d[ni][3] = 0.0f;

  int xm0 = tid >> 3;
  int xk8 = tid & 7;
  int wnr = tid >> 2;
  int wkc = tid & 3;
  int gm_a = xm0;
  unsigned long long x_row_base = (unsigned long long)gm_a;
  int gn0 = n0 + wnr;
  int gn1 = n0 + W_STEP + wnr;

  int nb0 = blk0;
  uint4 xr0 = (gm_a < m_eff) ? {x_load_blk0} : make_uint4(0u, 0u, 0u, 0u);
  uint4 wr0 = (wnr < TILE_N && gn0 < O) ? w_u4[(unsigned long long)gn0 * W_U4 + nb0 * 4 + wkc] : make_uint4(0u, 0u, 0u, 0u);
  uint4 wr1 = (W_ITERS >= 2 && gn1 < O) ? w_u4[(unsigned long long)gn1 * W_U4 + nb0 * 4 + wkc] : make_uint4(0u, 0u, 0u, 0u);
  __half2 hz = __floats2half2_rn(0.0f, 0.0f);

  #define _CVT_FP8_ROW_SK(ROW_SH, GN, WR) do {{ \
    __half2* _dst = reinterpret_cast<__half2*>(&sh_w[ROW_SH][wkc * 16]); \
    if ((GN) < O) {{ \
      const __nv_fp8x2_storage_t* _p = reinterpret_cast<const __nv_fp8x2_storage_t*>(&(WR)); \
      _Pragma("unroll") \
      for (int _e = 0; _e < 8; _e++) {{ \
        __half2_raw _h = __nv_cvt_fp8x2_to_halfraw2(_p[_e], __NV_E4M3); \
        _dst[_e] = *reinterpret_cast<__half2*>(&_h); \
      }} \
    }} else {{ \
      _Pragma("unroll") \
      for (int _e = 0; _e < 8; _e++) _dst[_e] = hz; \
    }} \
  }} while (0)

  for (int blk = blk0; blk < blk1; blk++) {{
    *reinterpret_cast<uint4*>(&sh_x[xm0][xk8 * 8]) = xr0;
    if (wnr < TILE_N) {{ _CVT_FP8_ROW_SK(wnr, gn0, wr0); }}
    if constexpr (W_ITERS >= 2) {{ _CVT_FP8_ROW_SK(W_STEP + wnr, gn1, wr1); }}
    __syncthreads();

    int nb1 = blk + 1;
    if (nb1 < blk1) {{
      if (gm_a < m_eff) xr0 = {x_load_nb1};
      if (wnr < TILE_N && gn0 < O) wr0 = w_u4[(unsigned long long)gn0 * W_U4 + nb1 * 4 + wkc];
      if (W_ITERS >= 2 && gn1 < O) wr1 = w_u4[(unsigned long long)gn1 * W_U4 + nb1 * 4 + wkc];
    }}

    #pragma unroll
    for (int ks = 0; ks < 4; ks++) {{
      unsigned int a0, a1, a2, a3;
      ldmatrix_x4(a0, a1, a2, a3, &sh_x[wm * 16 + (lane & 15)][ks * 16 + ((lane >> 4) * 8)]);
      #pragma unroll
      for (int ni = 0; ni < NI_ITERS; ni++) {{
        unsigned int b0, b1;
        ldmatrix_x2(b0, b1, &sh_w[wn * N_PER_WARP + ni * 8 + (lane & 7)][ks * 16 + (((lane >> 3) & 1) * 8)]);
        tc_mma_m16n8k16_f16(d[ni], a0, a1, a2, a3, b0, b1);
      }}
    }}
    if (nb1 < blk1) __syncthreads();
  }}
  #undef _CVT_FP8_ROW_SK

  int gm0 = wm * 16 + gq;
  int gm1 = gm0 + 8;
  unsigned long long sk_off = (unsigned long long)sk_id * M * O;
  #pragma unroll
  for (int ni = 0; ni < NI_ITERS; ni++) {{
    int col = n0 + wn * N_PER_WARP + ni * 8 + 2 * lt;
    if (gm0 < m_eff) {{
      if (col < O) partial[sk_off + (unsigned long long)gm0 * O + col] = d[ni][0];
      if (col + 1 < O) partial[sk_off + (unsigned long long)gm0 * O + col + 1] = d[ni][1];
    }}
    if (gm1 < m_eff) {{
      if (col < O) partial[sk_off + (unsigned long long)gm1 * O + col] = d[ni][2];
      if (col + 1 < O) partial[sk_off + (unsigned long long)gm1 * O + col + 1] = d[ni][3];
    }}
  }}
}}
"""

_DENSE_FP8_SPLITK_REDUCE_BODY = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,
    const float* __restrict__ partial,
    const float* __restrict__ row_scale{pb_param}) {{
  constexpr int M = {M};
  constexpr int O = {O};
  constexpr int SK = {sk};
  constexpr unsigned long long STRIDE = (unsigned long long)M * O;
  int m_eff = {m_eff_expr};
  int tot = m_eff * O;
  int idx = blockIdx.x * 256 + threadIdx.x;
  if (idx >= tot) return;
  float s = 0.0f;
  #pragma unroll
  for (int k = 0; k < SK; k++) s += partial[(unsigned long long)k * STRIDE + idx];
  out[idx] = s * row_scale[idx % O];
}}
"""

def cuda_dense_fp8_gemm_tc(w_fp8:Tensor, row_scale:Tensor, x:Tensor, M:int, O:int, I:int,
                           pos_buf:Tensor|None=None, qkv_mode:bool=False,
                           k_off:int=3072, v_off:int=4096, g_off:int=5120,
                           tile_n:int|None=None, out_dtype:DType=dtypes.float32) -> Tensor:
  assert I % 32 == 0
  if qkv_mode: assert k_off % 64 == 0 and v_off % 64 == 0 and g_off % 64 == 0
  dev = w_fp8.device
  assert isinstance(dev, str)
  has_pb = pos_buf is not None
  pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
  m_eff_expr = "min(M, pos_buf[1])" if has_pb else "M"
  extra: list[Tensor] = [pos_buf] if has_pb and pos_buf is not None else []
  use_n128 = (O >= 128 and (not qkv_mode or (k_off % 128 == 0 and v_off % 128 == 0 and g_off % 128 == 0)))
  if M >= 128 and use_n128 and I % 64 == 0 and O % 16 == 0 and _supports_hw_fp4(dev):
    x_q, x_sc = cuda_quant_mxfp8(x, pos_buf=pos_buf, rows_per_tok=(3 if qkv_mode else 1))
    use_m128 = (M >= 512)
    out_bf16 = int(use_m128 and out_dtype == dtypes.bfloat16)
    tile_lbl = "128x128" if use_m128 else "64x128"
    body_tmpl = _DENSE_FP8_MXFP8_128x128_BODY if use_m128 else _DENSE_FP8_MXFP8_64x128_BODY
    bf_sfx = "_bf16" if out_bf16 else ""
    name = f"cuda_dense_fp8_mxfp8_{M}_{O}_{I}_{tile_lbl}_{int(has_pb)}_{int(qkv_mode)}{bf_sfx}"
    if use_m128:
      out_hdr = "#include <cuda_bf16.h>\n" if out_bf16 else ""
      out_ct = "__nv_bfloat16" if out_bf16 else "float"
      if out_bf16:
        out_store_0 = ("if (col + 1 < O) *reinterpret_cast<__nv_bfloat162*>(&out[(unsigned long long)gm0 * O + col]) = __floats2bfloat162_rn(d[mi][ni][0] * sc0, d[mi][ni][1] * sc1);\n"
                       "        else if (col < O) out[(unsigned long long)gm0 * O + col] = __float2bfloat16_rn(d[mi][ni][0] * sc0);")
        out_store_1 = ("if (col + 1 < O) *reinterpret_cast<__nv_bfloat162*>(&out[(unsigned long long)gm1 * O + col]) = __floats2bfloat162_rn(d[mi][ni][2] * sc0, d[mi][ni][3] * sc1);\n"
                       "        else if (col < O) out[(unsigned long long)gm1 * O + col] = __float2bfloat16_rn(d[mi][ni][2] * sc0);")
      else:
        out_store_0 = ("if (col < O) out[(unsigned long long)gm0 * O + col] = d[mi][ni][0] * sc0;\n"
                       "        if (col + 1 < O) out[(unsigned long long)gm0 * O + col + 1] = d[mi][ni][1] * sc1;")
        out_store_1 = ("if (col < O) out[(unsigned long long)gm1 * O + col] = d[mi][ni][2] * sc0;\n"
                       "        if (col + 1 < O) out[(unsigned long long)gm1 * O + col + 1] = d[mi][ni][3] * sc1;")
      src = _MXFP8_TC_MMA_HELPER + body_tmpl.format(
        out_hdr=out_hdr, out_ct=out_ct, out_store_0=out_store_0, out_store_1=out_store_1,
        name=name, M=M, O=O, I=I, qkv_mode=int(qkv_mode),
        k_off=k_off, v_off=v_off, g_off=g_off, pb_param=pb_param, m_eff_expr=m_eff_expr)
    else:
      src = _MXFP8_TC_MMA_HELPER + body_tmpl.format(
        name=name, M=M, O=O, I=I, qkv_mode=int(qkv_mode),
        k_off=k_off, v_off=v_off, g_off=g_off, pb_param=pb_param, m_eff_expr=m_eff_expr)
    lib = _compile_cuda_fp4(dev, name, src)
    g0, g1 = ceildiv(O, 128), ceildiv(M, 128 if use_m128 else 64)
    est = Estimates(ops=M * O * I * 2, mem=O * I + O * 4 + M * (3 if qkv_mode else 1) * I + M * O * (2 if out_bf16 else 4))
    out = Tensor.empty((M, O), dtype=(dtypes.bfloat16 if out_bf16 else dtypes.float32), device=dev)

    def fxn_mx(*uops:UOp) -> UOp:
      lidx = UOp.special(256, "lidx0")
      gidx0 = UOp.special(g0, "gidx0")
      gidx1 = UOp.special(g1, "gidx1")
      sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
      return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

    return out.custom_kernel(w_fp8, row_scale, x_q, x_sc, *extra, fxn=fxn_mx)[0]
  small_tn = tile_n if tile_n is not None else (32 if O <= 1024 else (64 if O <= 16384 else 128))
  small_ok = ((M <= 32 or (M <= 64 and O <= 2304 and not qkv_mode)) and O >= 32 and small_tn in (32, 64, 128)
              and (not qkv_mode or (k_off % small_tn == 0 and v_off % small_tn == 0 and g_off % small_tn == 0)))
  if I % 64 == 0 and (M > 32 or small_ok):
    if small_ok:
      tile_m = 16 if M <= 16 else 32
      threads = 128 if tile_m == 16 else 256
      in_f32 = int(x.dtype == dtypes.float32)
      if in_f32:
        x_h = _as_contig(x, dtypes.float32)
        x_ct = "float4"
        x_helper = (
          "__device__ __forceinline__ uint4 _load_f32_to_h8(const float4* x_f4, unsigned long long row_off, int k_f4) {\n"
          "  float4 a = x_f4[row_off + k_f4];\n"
          "  float4 b = x_f4[row_off + k_f4 + 1];\n"
          "  uint4 r;\n"
          "  __half2* p = reinterpret_cast<__half2*>(&r);\n"
          "  p[0] = __floats2half2_rn(clamp_f16(a.x), clamp_f16(a.y));\n"
          "  p[1] = __floats2half2_rn(clamp_f16(a.z), clamp_f16(a.w));\n"
          "  p[2] = __floats2half2_rn(clamp_f16(b.x), clamp_f16(b.y));\n"
          "  p[3] = __floats2half2_rn(clamp_f16(b.z), clamp_f16(b.w));\n"
          "  return r;\n"
          "}\n")
        x_load_0 = "_load_f32_to_h8(x_in, x_row_base * X_F4, xk8 * 2)"
        x_load_nb1 = "_load_f32_to_h8(x_in, x_row_base * X_F4, nb1 * 16 + xk8 * 2)"
      else:
        x_h = _as_contig(x, dtypes.half) if x.dtype == dtypes.half else cuda_cast_f32_to_f16(x, pos_buf=pos_buf, rows_per_tok=(3 if qkv_mode else 1))
        x_ct = "uint4"
        x_helper = ""
        x_load_0 = "x_in[x_row_base * X_U4 + xk8]"
        x_load_nb1 = "x_in[x_row_base * X_U4 + nb1 * 8 + xk8]"
      use_sk = (not qkv_mode and small_tn in (32, 64) and ceildiv(O, small_tn) <= 48
                and (I // 64) >= 16 and (I // 64) % 4 == 0 and M <= tile_m)
      if use_sk:
        sk = 4
        x_load_blk0 = "_load_f32_to_h8(x_in, x_row_base * X_F4, nb0 * 16 + xk8 * 2)" if in_f32 else "x_in[x_row_base * X_U4 + nb0 * 8 + xk8]"
        name_g = f"cuda_dense_fp8_tc_sk{sk}_{M}_{O}_{I}_{tile_m}x{small_tn}_{int(has_pb)}_{in_f32}"
        src_g = _FP16_TC_MMA_HELPER + _DENSE_FP8_GEMM_TC_PIPE_SMALL_SK_BODY.format(
          x_helper=x_helper, threads=threads, tile_m=tile_m, tile_n=small_tn, sk=sk, x_ct=x_ct,
          x_load_blk0=x_load_blk0, x_load_nb1=x_load_nb1,
          name=name_g, M=M, O=O, I=I, pb_param=pb_param, m_eff_expr=m_eff_expr)
        lib_g = _compile_cuda(dev, name_g, src_g)
        g0_sk = ceildiv(O, small_tn)
        est_g = Estimates(ops=M * O * I * 2, mem=O * I + M * I * (4 if in_f32 else 2) + sk * M * O * 4)
        part = Tensor.empty((sk, M, O), dtype=dtypes.float32, device=dev)

        def fxn_sk_g(*uops:UOp) -> UOp:
          lidx = UOp.special(threads, "lidx0")
          gidx0 = UOp.special(g0_sk, "gidx0")
          gidx1 = UOp.special(sk, "gidx1")
          sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name_g, estimates=est_g))
          return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src_g), UOp(Ops.BINARY, arg=lib_g)))

        p_out = part.custom_kernel(w_fp8, x_h, *extra, fxn=fxn_sk_g)[0]
        name_r = f"cuda_dense_fp8_sk{sk}_red_{M}_{O}_{int(has_pb)}"
        src_r = _DENSE_FP8_SPLITK_REDUCE_BODY.format(name=name_r, M=M, O=O, sk=sk, pb_param=pb_param, m_eff_expr=m_eff_expr)
        lib_r = _compile_cuda(dev, name_r, src_r)
        est_r = Estimates(ops=M * O * sk, mem=M * O * (sk + 1) * 4 + O * 4)
        out = Tensor.empty((M, O), dtype=dtypes.float32, device=dev)

        def fxn_sk_r(*uops:UOp) -> UOp:
          lidx = UOp.special(256, "lidx0")
          gidx0 = UOp.special(ceildiv(M * O, 256), "gidx0")
          sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=name_r, estimates=est_r))
          return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src_r), UOp(Ops.BINARY, arg=lib_r)))

        return out.custom_kernel(p_out, row_scale, *extra, fxn=fxn_sk_r)[0]
      name = f"cuda_dense_fp8_tc_p_{M}_{O}_{I}_{tile_m}x{small_tn}_{int(has_pb)}_{int(qkv_mode)}_{in_f32}"
      src = _FP16_TC_MMA_HELPER + _DENSE_FP8_GEMM_TC_PIPE_SMALL_BODY.format(
        x_helper=x_helper, threads=threads, tile_m=tile_m, tile_n=small_tn, x_ct=x_ct,
        x_load_0=x_load_0, x_load_nb1=x_load_nb1,
        name=name, M=M, O=O, I=I, qkv_mode=int(qkv_mode),
        k_off=k_off, v_off=v_off, g_off=g_off, pb_param=pb_param, m_eff_expr=m_eff_expr)
      g0, g1 = ceildiv(O, small_tn), ceildiv(M, tile_m)
    elif use_n128:
      x_h = _as_contig(x, dtypes.half) if x.dtype == dtypes.half else cuda_cast_f32_to_f16(x, pos_buf=pos_buf, rows_per_tok=(3 if qkv_mode else 1))
      threads = 256
      name = f"cuda_dense_fp8_tc_p_{M}_{O}_{I}_64x128_{int(has_pb)}_{int(qkv_mode)}"
      src = _FP16_TC_MMA_HELPER + _DENSE_FP8_GEMM_TC_PIPE_64x128_BODY.format(
        name=name, M=M, O=O, I=I, qkv_mode=int(qkv_mode),
        k_off=k_off, v_off=v_off, g_off=g_off, pb_param=pb_param, m_eff_expr=m_eff_expr)
      g0, g1 = ceildiv(O, 128), ceildiv(M, 64)
    else:
      x_h = _as_contig(x, dtypes.half) if x.dtype == dtypes.half else cuda_cast_f32_to_f16(x, pos_buf=pos_buf, rows_per_tok=(3 if qkv_mode else 1))
      tile_m = 128 if M >= 128 else 64
      threads = 256 if tile_m == 128 else 128
      name = f"cuda_dense_fp8_tc_p_{M}_{O}_{I}_{tile_m}_{int(has_pb)}_{int(qkv_mode)}"
      src = _FP16_TC_MMA_HELPER + _DENSE_FP8_GEMM_TC_PIPE_BODY.format(
        threads=threads, name=name, M=M, O=O, I=I, tile_m=tile_m, qkv_mode=int(qkv_mode),
        k_off=k_off, v_off=v_off, g_off=g_off, pb_param=pb_param, m_eff_expr=m_eff_expr)
      g0, g1 = ceildiv(O, 64), ceildiv(M, tile_m)
    lib = _compile_cuda(dev, name, src)
    est = Estimates(ops=M * O * I * 2, mem=O * I + O * 4 + M * (3 if qkv_mode else 1) * I * (4 if (M <= 32 and x.dtype == dtypes.float32) else 2) + M * O * 4)
    out = Tensor.empty((M, O), dtype=dtypes.float32, device=dev)

    def fxn_p(*uops:UOp) -> UOp:
      lidx = UOp.special(threads, "lidx0")
      gidx0 = UOp.special(g0, "gidx0")
      gidx1 = UOp.special(g1, "gidx1")
      sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
      return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

    return out.custom_kernel(w_fp8, row_scale, x_h, *extra, fxn=fxn_p)[0]

  tile_m = 32
  name = f"cuda_dense_fp8_tc_{M}_{O}_{I}_{tile_m}_{int(has_pb)}_{int(qkv_mode)}"
  src = _TC_MMA_HELPER + _DENSE_FP8_GEMM_TC_BODY.format(
    name=name, M=M, O=O, I=I, tile_m=tile_m, qkv_mode=int(qkv_mode), k_off=k_off, v_off=v_off, g_off=g_off,
    pb_param=pb_param, m_eff_expr=m_eff_expr)
  lib = _compile_cuda(dev, name, src)
  g0 = ceildiv(O, 64)
  g1 = ceildiv(M, tile_m)
  est = Estimates(ops=M * O * I * 2, mem=O * I + O * 4 + M * (3 if qkv_mode else 1) * I * 4 + M * O * 4)
  out = Tensor.empty((M, O), dtype=dtypes.float32, device=dev)

  def fxn(*uops:UOp) -> UOp:
    lidx = UOp.special(128, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(g1, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(w_fp8, row_scale, x, *extra, fxn=fxn)[0]

_DENSE_HALF_GEMM_TC_BODY = """
{extra_header}
extern "C" __global__ void __launch_bounds__({threads}) {name}(
    float* __restrict__ out,
    const uint4* __restrict__ w_u4,
    const {x_ct}* __restrict__ x{pb_param}) {{
  constexpr int M = {M};
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int TILE_M = {tile_m};
  constexpr int THREADS = {threads};
  constexpr int M_REPS = (TILE_M == 16) ? 1 : (TILE_M / 32);
  constexpr int ROW_U4 = I / 8;
  constexpr int X_STRIDE_MUL = {x_stride_mul};
  constexpr int X_SLOT = {x_slot};

  int n0 = blockIdx.x * 64;
  int m0 = blockIdx.y * TILE_M;
  int m_eff = {m_eff_expr};
  if (m0 >= m_eff) return;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int wm = (TILE_M == 16) ? 0 : (warp >> 1);
  int wn = warp & 1;
  int gq = lane >> 2;
  int lt = lane & 3;

  __shared__ __align__(16) {sh_dt} sh_x[TILE_M][40];
  __shared__ __align__(16) {sh_dt} sh_w[64][40];

  float d[M_REPS][4][4];
  #pragma unroll
  for (int mi = 0; mi < M_REPS; mi++)
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) d[mi][ni][0] = d[mi][ni][1] = d[mi][ni][2] = d[mi][ni][3] = 0.0f;

  constexpr int X_LOADS = TILE_M * {x_loads_per_row};
  for (int k0 = 0; k0 < I; k0 += 32) {{
    #pragma unroll
    for (int idx = tid; idx < X_LOADS; idx += THREADS) {{
      {x_load_body}
    }}
    #pragma unroll
    for (int idx = tid; idx < 256; idx += THREADS) {{
      int nr = idx >> 2;
      int kc = (idx & 3) * 8;
      int gn = n0 + nr;
      if (gn < O) {{
        *reinterpret_cast<uint4*>(&sh_w[nr][kc]) = w_u4[(unsigned long long)gn * ROW_U4 + ((k0 + kc) >> 3)];
      }} else {{
        *reinterpret_cast<uint4*>(&sh_w[nr][kc]) = make_uint4(0, 0, 0, 0);
      }}
    }}
    __syncthreads();

    #pragma unroll
    for (int ks = 0; ks < 2; ks++) {{
      #pragma unroll
      for (int mi = 0; mi < M_REPS; mi++) {{
        int mr_base = wm * (M_REPS * 16) + mi * 16;
        unsigned int a0, a1, a2, a3;
        {load_a}
        #pragma unroll
        for (int ni = 0; ni < 4; ni++) {{
          unsigned int b0, b1;
          {load_b}
          {mma_call}(d[mi][ni], a0, a1, a2, a3, b0, b1);
        }}
      }}
    }}
    __syncthreads();
  }}

  #pragma unroll
  for (int mi = 0; mi < M_REPS; mi++) {{
    int gm0 = m0 + wm * (M_REPS * 16) + mi * 16 + gq;
    int gm1 = gm0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) {{
      int col = n0 + wn * 32 + ni * 8 + 2 * lt;
      if (gm0 < m_eff) {{
        if (col < O) out[(unsigned long long)gm0 * O + col] = d[mi][ni][0];
        if (col + 1 < O) out[(unsigned long long)gm0 * O + col + 1] = d[mi][ni][1];
      }}
      if (gm1 < m_eff) {{
        if (col < O) out[(unsigned long long)gm1 * O + col] = d[mi][ni][2];
        if (col + 1 < O) out[(unsigned long long)gm1 * O + col + 1] = d[mi][ni][3];
      }}
    }}
  }}
}}
"""

def cuda_dense_half_gemm_tc(w_buf:Tensor, native_dt:DType, x:Tensor, M:int, O:int, I:int,
                            pos_buf:Tensor|None=None, x_stride_mul:int=1, x_slot:int=0) -> Tensor:
  assert I % 32 == 0 and native_dt in (dtypes.bfloat16, dtypes.float16)
  dev = w_buf.device
  assert isinstance(dev, str)
  if O <= 128 and M >= 64:
    tile_m, threads = 16, 64
  else:
    tile_m, threads = (64 if M >= 64 else 32), 128
  has_pb = pos_buf is not None
  use_f16 = (native_dt == dtypes.float16)
  x_is_f16 = (x.dtype == dtypes.half)
  tag = "f16" if use_f16 else "bf16"
  if use_f16:
    tc_hdr, extra_header, sh_dt, mma_call = _FP16_TC_MMA_HELPER, "", "__half", "tc_mma_m16n8k16_f16"
    load_a = "ldmatrix_x4(a0, a1, a2, a3, &sh_x[mr_base + (lane & 15)][ks * 16 + ((lane >> 4) * 8)]);"
    load_b = "ldmatrix_x2(b0, b1, &sh_w[wn * 32 + ni * 8 + (lane & 7)][ks * 16 + (((lane >> 3) & 1) * 8)]);"
    if x_is_f16:
      x_ct, x_loads_per_row = "uint4", 4
      x_load_body = (
        "int mr = idx >> 2;\n"
        "      int kc = (idx & 3) * 8;\n"
        "      int gm = m0 + mr;\n"
        "      unsigned long long row = (unsigned long long)gm * X_STRIDE_MUL + X_SLOT;\n"
        "      *reinterpret_cast<uint4*>(&sh_x[mr][kc]) = (gm < m_eff) ? x[row * ROW_U4 + ((k0 + kc) >> 3)] : make_uint4(0u, 0u, 0u, 0u);")
    else:
      x_ct, x_loads_per_row = "float", 8
      x_load_body = (
        "int mr = idx >> 3;\n"
        "      int kc = (idx & 7) * 4;\n"
        "      int gm = m0 + mr;\n"
        "      unsigned long long row = (unsigned long long)gm * X_STRIDE_MUL + X_SLOT;\n"
        "      float4 xv = (gm < m_eff) ? *reinterpret_cast<const float4*>(x + row * I + k0 + kc) : make_float4(0.f, 0.f, 0.f, 0.f);\n"
        "      __half2* dst = reinterpret_cast<__half2*>(&sh_x[mr][kc]);\n"
        "      dst[0] = __floats2half2_rn(clamp_f16(xv.x), clamp_f16(xv.y));\n"
        "      dst[1] = __floats2half2_rn(clamp_f16(xv.z), clamp_f16(xv.w));")
  else:
    tc_hdr, extra_header, sh_dt, mma_call = _TC_MMA_HELPER, ("#include <cuda_fp16.h>" if x_is_f16 else ""), "__nv_bfloat16", "tc_mma_m16n8k16"
    load_a = ("const unsigned int* sx0 = reinterpret_cast<const unsigned int*>(&sh_x[mr_base + gq][ks * 16]);\n"
              "        const unsigned int* sx1 = reinterpret_cast<const unsigned int*>(&sh_x[mr_base + gq + 8][ks * 16]);\n"
              "        a0 = sx0[lt]; a1 = sx1[lt]; a2 = sx0[4 + lt]; a3 = sx1[4 + lt];")
    load_b = ("const unsigned int* sw = reinterpret_cast<const unsigned int*>(&sh_w[wn * 32 + ni * 8 + gq][ks * 16]);\n"
              "          b0 = sw[lt]; b1 = sw[4 + lt];")
    if x_is_f16:
      x_ct, x_loads_per_row = "uint2", 8
      x_load_body = (
        "int mr = idx >> 3;\n"
        "      int kc = (idx & 7) * 4;\n"
        "      int gm = m0 + mr;\n"
        "      unsigned long long row = (unsigned long long)gm * X_STRIDE_MUL + X_SLOT;\n"
        "      __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(&sh_x[mr][kc]);\n"
        "      if (gm < m_eff) {\n"
        "        uint2 raw = x[row * (I / 4) + ((k0 + kc) >> 2)];\n"
        "        const __half2* hp = reinterpret_cast<const __half2*>(&raw);\n"
        "        float2 f0 = __half22float2(hp[0]), f1 = __half22float2(hp[1]);\n"
        "        dst[0] = __floats2bfloat162_rn(f0.x, f0.y); dst[1] = __floats2bfloat162_rn(f1.x, f1.y);\n"
        "      } else {\n"
        "        __nv_bfloat162 z = __floats2bfloat162_rn(0.f, 0.f); dst[0] = z; dst[1] = z;\n"
        "      }")
    else:
      x_ct, x_loads_per_row = "float", 8
      x_load_body = (
        "int mr = idx >> 3;\n"
        "      int kc = (idx & 7) * 4;\n"
        "      int gm = m0 + mr;\n"
        "      unsigned long long row = (unsigned long long)gm * X_STRIDE_MUL + X_SLOT;\n"
        "      float4 xv = (gm < m_eff) ? *reinterpret_cast<const float4*>(x + row * I + k0 + kc) : make_float4(0.f, 0.f, 0.f, 0.f);\n"
        "      __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(&sh_x[mr][kc]);\n"
        "      dst[0] = __floats2bfloat162_rn(xv.x, xv.y);\n"
        "      dst[1] = __floats2bfloat162_rn(xv.z, xv.w);")
  name = f"cuda_dense_{tag}_tc_{M}_{O}_{I}_{tile_m}_{int(has_pb)}_{int(x_is_f16)}_{x_stride_mul}_{x_slot}"
  pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
  m_eff_expr = "min(M, pos_buf[1])" if has_pb else "M"
  src = tc_hdr + _DENSE_HALF_GEMM_TC_BODY.format(
    extra_header=extra_header, threads=threads, name=name, M=M, O=O, I=I, tile_m=tile_m,
    x_ct=x_ct, x_loads_per_row=x_loads_per_row, x_load_body=x_load_body,
    x_stride_mul=x_stride_mul, x_slot=x_slot,
    pb_param=pb_param, m_eff_expr=m_eff_expr, sh_dt=sh_dt, load_a=load_a, load_b=load_b, mma_call=mma_call)
  lib = _compile_cuda(dev, name, src)
  g0 = ceildiv(O, 64)
  g1 = ceildiv(M, tile_m)
  est = Estimates(ops=M * O * I * 2, mem=O * I * 2 + M * I * (2 if x_is_f16 else 4) + M * O * 4)
  x_c = _as_contig(x, dtypes.half if x_is_f16 else dtypes.float32)
  out = Tensor.empty((M, O), dtype=dtypes.float32, device=dev)
  extra: list[Tensor] = [pos_buf] if has_pb and pos_buf is not None else []

  def fxn(*uops:UOp) -> UOp:
    lidx = UOp.special(threads, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(g1, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(w_buf, x_c, *extra, fxn=fxn)[0]

_REPACK_NVFP4_SOA_BODY = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    unsigned int* __restrict__ out_q,
    unsigned int* __restrict__ out_sc,
    const unsigned int* __restrict__ src_u32) {{
  constexpr int E = {E};
  constexpr int O = {O};
  constexpr int NB = {nb};
  constexpr int PAIRED = {paired};
  constexpr int H = PAIRED ? (O / 2) : O;
  constexpr int NG = H / 16;
  constexpr unsigned long long TOTAL = (unsigned long long)E * O * NB;

  unsigned long long idx = (unsigned long long)blockIdx.x * 256ULL + threadIdx.x;
  if (idx >= TOTAL) return;

  int blk = (int)(idx % NB);
  unsigned long long t = idx / NB;
  int o = (int)(t % O);
  int e = (int)(t / O);

  unsigned long long src_base = idx * 9ULL;
  unsigned int sc_u = src_u32[src_base];

  unsigned long long dst_sc;
  if (PAIRED) {{
    int is_up = (o >= H) ? 1 : 0;
    int h_row = o - is_up * H;
    int hg = h_row >> 4;
    int r16 = h_row & 15;
    dst_sc = ((((unsigned long long)e * NG + hg) * NB + blk) * 2ULL + is_up) * 16ULL + r16;
  }} else {{
    int og = o >> 4;
    int r16 = o & 15;
    dst_sc = (((unsigned long long)e * NG + og) * NB + blk) * 16ULL + r16;
  }}
  out_sc[dst_sc] = sc_u;

  unsigned long long dst_q = dst_sc * 8ULL;
  #pragma unroll
  for (int sub = 0; sub < 4; sub++) {{
    unsigned int q0 = src_u32[src_base + 1 + sub * 2];
    unsigned int q1 = src_u32[src_base + 2 + sub * 2];
    unsigned int b0 = q0 & 0xFFu, b1 = (q0 >> 8) & 0xFFu, b2 = (q0 >> 16) & 0xFFu, b3 = (q0 >> 24) & 0xFFu;
    unsigned int b4 = q1 & 0xFFu, b5 = (q1 >> 8) & 0xFFu, b6 = (q1 >> 16) & 0xFFu, b7 = (q1 >> 24) & 0xFFu;
    unsigned int r0 = (b0 & 0xFu) | ((b1 & 0xFu) << 4);
    unsigned int r1 = (b2 & 0xFu) | ((b3 & 0xFu) << 4);
    unsigned int r2 = (b4 & 0xFu) | ((b5 & 0xFu) << 4);
    unsigned int r3 = (b6 & 0xFu) | ((b7 & 0xFu) << 4);
    unsigned int r4 = (b0 >> 4) | ((b1 >> 4) << 4);
    unsigned int r5 = (b2 >> 4) | ((b3 >> 4) << 4);
    unsigned int r6 = (b4 >> 4) | ((b5 >> 4) << 4);
    unsigned int r7 = (b6 >> 4) | ((b7 >> 4) << 4);
    out_q[dst_q + sub * 2]     = r0 | (r1 << 8) | (r2 << 16) | (r3 << 24);
    out_q[dst_q + sub * 2 + 1] = r4 | (r5 << 8) | (r6 << 16) | (r7 << 24);
  }}
}}
"""

def repack_nvfp4_to_soa(w_packed:Tensor, E:int, O:int, I:int, paired:bool=False) -> tuple[Tensor, Tensor]:
  assert I % 64 == 0 and w_packed.uop.contiguous_view_offset() == 0
  assert O % (32 if paired else 16) == 0
  dev = w_packed.device
  assert isinstance(dev, str)
  nb = I // 64
  name = f"repack_nvfp4_soa_{E}_{O}_{I}_{int(paired)}"
  src = _REPACK_NVFP4_SOA_BODY.format(name=name, E=E, O=O, nb=nb, paired=int(paired))
  lib = _compile_cuda(dev, name, src)
  total = E * O * nb
  g0 = ceildiv(total, 256)
  est = Estimates(ops=total * 32, mem=total * 72)
  if paired:
    hg = (O // 2) // 16
    out_q = Tensor.empty((E, hg, nb, 2, 16, 8), dtype=dtypes.uint32, device=dev)
    out_sc = Tensor.empty((E, hg, nb, 2, 16), dtype=dtypes.uint32, device=dev)
  else:
    og = O // 16
    out_q = Tensor.empty((E, og, nb, 16, 8), dtype=dtypes.uint32, device=dev)
    out_sc = Tensor.empty((E, og, nb, 16), dtype=dtypes.uint32, device=dev)

  def fxn(oq_u:UOp, osc_u:UOp, src_u:UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    sink = UOp.sink(oq_u.base, osc_u.base, src_u.base, lidx, gidx0, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  res = out_q.custom_kernel(out_sc, w_packed, fxn=fxn)
  return res[0], res[1]

_MOE_NVFP4_GEMV_SOA_SITU_BODY = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,
    const uint4* __restrict__ w_q,
    const unsigned int* __restrict__ w_sc,
    const float* __restrict__ x,
    const int* __restrict__ sel{scale_param}) {{
  constexpr int H = {h_out};
  constexpr int I = {I};
  constexpr int NB = I / 64;
  constexpr int HG = H / 16;
  constexpr int X_SHARE = {x_share};
  constexpr float D_MUL = {d_mul}f;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int rg = warp >> 1;      // 0..3
  int ks = warp & 1;       // 0..1
  int og = blockIdx.x * 4 + rg;
  int r = blockIdx.y;
  int eid = sel[r];
  int r16 = lane >> 1;     // 0..15
  int half_s = lane & 1;   // 0..1

  __shared__ float sh_x[I];
  const float* xr = x + (unsigned long long)(r / X_SHARE) * I;
  for (int i = tid * 4; i < I; i += 1024) {{
    *reinterpret_cast<float4*>(&sh_x[i]) = *reinterpret_cast<const float4*>(xr + i);
  }}
  __syncthreads();

  float ag = 0.0f, au = 0.0f;
  if (og < HG) {{
    unsigned long long q_grp = ((unsigned long long)eid * HG + og) * NB * 64ULL;
    unsigned long long s_grp = ((unsigned long long)eid * HG + og) * NB * 32ULL;
    for (int blk = ks; blk < NB; blk += 2) {{
      uint4 qg = w_q[q_grp + blk * 64 + lane];
      uint4 qu = w_q[q_grp + blk * 64 + 32 + lane];
      unsigned int sg_u = (w_sc[s_grp + blk * 32 + r16] >> (half_s * 16)) & 0xFFFFu;
      unsigned int su_u = (w_sc[s_grp + blk * 32 + 16 + r16] >> (half_s * 16)) & 0xFFFFu;
      const float* xp = sh_x + blk * 64 + half_s * 32;
      unsigned int qg_a[4] = {{qg.x, qg.y, qg.z, qg.w}};
      unsigned int qu_a[4] = {{qu.x, qu.y, qu.z, qu.w}};
      #pragma unroll
      for (int s = 0; s < 2; s++) {{
        float sg = decode_e4m3((sg_u >> (s * 8)) & 0xFFu) * D_MUL;
        float su = decode_e4m3((su_u >> (s * 8)) & 0xFFu) * D_MUL;
        float pg = 0.0f, pu = 0.0f;
        const float* xs = xp + s * 16;
        #pragma unroll
        for (int j = 0; j < 2; j++) {{
          unsigned int wg = qg_a[s * 2 + j], wu = qu_a[s * 2 + j];
          const float* xj = xs + j * 8;
          #pragma unroll
          for (int b = 0; b < 4; b++) {{
            float2 fg = fp4x2_to_f2((wg >> (b * 8)) & 0xFFu);
            float2 fu = fp4x2_to_f2((wu >> (b * 8)) & 0xFFu);
            pg = fmaf(fg.x, xj[b * 2], pg); pg = fmaf(fg.y, xj[b * 2 + 1], pg);
            pu = fmaf(fu.x, xj[b * 2], pu); pu = fmaf(fu.y, xj[b * 2 + 1], pu);
          }}
        }}
        ag = fmaf(pg, sg, ag);
        au = fmaf(pu, su, au);
      }}
    }}
  }}
  ag += __shfl_xor_sync(0xffffffffu, ag, 1);
  au += __shfl_xor_sync(0xffffffffu, au, 1);
  __shared__ float sh_ag[4][2][16];
  __shared__ float sh_au[4][2][16];
  if (half_s == 0) {{
    sh_ag[rg][ks][r16] = ag;
    sh_au[rg][ks][r16] = au;
  }}
  __syncthreads();
  if (ks == 0 && half_s == 0 && og < HG) {{
    float esc = {scale_load};
    float g = (sh_ag[rg][0][r16] + sh_ag[rg][1][r16]) * esc;
    float u = (sh_au[rg][0][r16] + sh_au[rg][1][r16]) * esc;
    float sig = 1.0f / (1.0f + expf(-g));
    out[(unsigned long long)r * H + og * 16 + r16] = tanhf(g * {ib_g}f) * {bg_s}f * sig * tanhf(u * {ib_u}f) * {bu_s}f;
  }}
}}
"""

_MOE_NVFP4_GEMV_SOA_PLAIN_BODY = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,
    const uint4* __restrict__ w_q,
    const unsigned int* __restrict__ w_sc,
    const float* __restrict__ x,
    const int* __restrict__ sel{scale_param}) {{
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int NB = I / 64;
  constexpr int OG = O / 16;
  constexpr int X_SHARE = {x_share};
  constexpr float D_MUL = {d_mul}f;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int rg = warp >> 1;      // 0..3
  int ks = warp & 1;       // 0..1
  int og = blockIdx.x * 4 + rg;
  int r = blockIdx.y;
  int eid = sel[r];
  int r16 = lane >> 1;     // 0..15
  int half_s = lane & 1;   // 0..1

  __shared__ float sh_x[I];
  const float* xr = x + (unsigned long long)(r / X_SHARE) * I;
  for (int i = tid * 4; i < I; i += 1024) {{
    *reinterpret_cast<float4*>(&sh_x[i]) = *reinterpret_cast<const float4*>(xr + i);
  }}
  __syncthreads();

  float acc = 0.0f;
  if (og < OG) {{
    unsigned long long q_grp = ((unsigned long long)eid * OG + og) * NB * 32ULL;
    unsigned long long s_grp = ((unsigned long long)eid * OG + og) * NB * 16ULL;
    for (int blk = ks; blk < NB; blk += 2) {{
      uint4 qv = w_q[q_grp + blk * 32 + lane];
      unsigned int sc_u = (w_sc[s_grp + blk * 16 + r16] >> (half_s * 16)) & 0xFFFFu;
      const float* xp = sh_x + blk * 64 + half_s * 32;
      unsigned int qa[4] = {{qv.x, qv.y, qv.z, qv.w}};
      #pragma unroll
      for (int s = 0; s < 2; s++) {{
        float sc = decode_e4m3((sc_u >> (s * 8)) & 0xFFu) * D_MUL;
        float p = 0.0f;
        const float* xs = xp + s * 16;
        #pragma unroll
        for (int j = 0; j < 2; j++) {{
          unsigned int w32 = qa[s * 2 + j];
          const float* xj = xs + j * 8;
          #pragma unroll
          for (int b = 0; b < 4; b++) {{
            float2 f2 = fp4x2_to_f2((w32 >> (b * 8)) & 0xFFu);
            p = fmaf(f2.x, xj[b * 2], p); p = fmaf(f2.y, xj[b * 2 + 1], p);
          }}
        }}
        acc = fmaf(p, sc, acc);
      }}
    }}
  }}
  acc += __shfl_xor_sync(0xffffffffu, acc, 1);
  __shared__ float sh_a[4][2][16];
  if (half_s == 0) sh_a[rg][ks][r16] = acc;
  __syncthreads();
  if (ks == 0 && half_s == 0 && og < OG) {{
    float esc = {scale_load};
    out[(unsigned long long)r * O + og * 16 + r16] = (sh_a[rg][0][r16] + sh_a[rg][1][r16]) * esc;
  }}
}}
"""

def cuda_moe_nvfp4_gemv_soa(w_q:Tensor, w_sc:Tensor, x:Tensor, sel:Tensor, E:int, O:int, I:int, x_share:int,
                            scale:Tensor|None=None, fused_situ:tuple[float, float]|None=None) -> Tensor:
  assert I % 64 == 0 and I <= 8192 and O % (32 if fused_situ is not None else 16) == 0
  R = int(sel.numel())
  x_rows = int(x.shape[0])
  dev = w_q.device
  assert isinstance(dev, str)
  use_hw = _supports_hw_fp4(dev)
  has_scale = scale is not None
  h_out = (O // 2) if fused_situ is not None else O
  name = f"cuda_moe_nvfp4_gemv_soa_{O}_{I}_{x_share}_{int(has_scale)}_{int(use_hw)}_{int(fused_situ is not None)}"
  hdr = _HW_FP4_H2_HELPER if use_hw else _SW_FP4_H2_HELPER
  scale_param = ",\n    const float* __restrict__ exp_scale" if has_scale else ""
  scale_load = "exp_scale[eid]" if has_scale else "1.0f"
  d_mul = 2.0 if use_hw else 1.0
  if fused_situ is not None:
    bg, bu = float(fused_situ[0]), float(fused_situ[1])
    src = hdr + _MOE_NVFP4_GEMV_SOA_SITU_BODY.format(
      name=name, h_out=h_out, I=I, x_share=x_share, d_mul=d_mul,
      scale_param=scale_param, scale_load=scale_load,
      ib_g=repr(1.0 / bg), bg_s=repr(bg), ib_u=repr(1.0 / bu), bu_s=repr(bu))
  else:
    src = hdr + _MOE_NVFP4_GEMV_SOA_PLAIN_BODY.format(
      name=name, O=O, I=I, x_share=x_share, d_mul=d_mul, scale_param=scale_param, scale_load=scale_load)
  lib = _compile_cuda_fp4(dev, name, src)
  g0 = ceildiv(h_out // 16, 4)
  est = Estimates(ops=R * O * I * 2, mem=R * O * (I // 64 * 36) + x_rows * I * 4 + R * h_out * 4)
  out = Tensor.empty((R, h_out), dtype=dtypes.float32, device=dev)
  extra: list[Tensor] = [scale] if has_scale and scale is not None else []

  def fxn(*uops:UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(R, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(w_q, w_sc, x, sel, *extra, fxn=fxn)[0]

_MOE_NVFP4_GROUPED_SOA_SITU_BODY = """
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out,
    const uint4* __restrict__ w_q,
    const unsigned int* __restrict__ w_sc,
    const float* __restrict__ x,
    const int* __restrict__ sorted_slots,
    const int* __restrict__ tile_meta,
    const int* __restrict__ tile_count{scale_param}) {{
  constexpr int H = {h_out};
  constexpr int I = {I};
  constexpr int NB = I / 64;
  constexpr int HG = H / 16;
  constexpr int X_SHARE = {x_share};
  constexpr float D_MUL = {d_mul}f;

  int tile_id = blockIdx.y;
  if (tile_id >= tile_count[0]) return;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int r16 = lane >> 1;
  int half_s = lane & 1;
  int og = blockIdx.x * 4 + warp;

  int eid = tile_meta[tile_id * 3 + 0];
  int start = tile_meta[tile_id * 3 + 1];
  int cnt = tile_meta[tile_id * 3 + 2];

  __shared__ int sh_slot[8];
  __shared__ int sh_xrow[8];
  __shared__ __align__(16) float sh_x[8][64];
  if (tid < 8) {{
    if (tid < cnt) {{
      int sl = sorted_slots[start + tid];
      sh_slot[tid] = sl;
      sh_xrow[tid] = (X_SHARE == 1) ? sl : (sl / X_SHARE);
    }} else {{
      sh_slot[tid] = -1;
      sh_xrow[tid] = -1;
    }}
  }}
  __syncthreads();

  float ag[8], au[8];
  #pragma unroll
  for (int c = 0; c < 8; c++) {{ ag[c] = 0.0f; au[c] = 0.0f; }}

  unsigned long long q_grp = ((unsigned long long)eid * HG + og) * NB * 64ULL;
  unsigned long long s_grp = ((unsigned long long)eid * HG + og) * NB * 32ULL;
  int lc = tid >> 4;
  int lk4 = (tid & 15) * 4;

  for (int blk = 0; blk < NB; blk++) {{
    int xr = sh_xrow[lc];
    float4 xv = (xr >= 0) ? *reinterpret_cast<const float4*>(x + (unsigned long long)xr * I + blk * 64 + lk4)
                          : make_float4(0.f, 0.f, 0.f, 0.f);
    *reinterpret_cast<float4*>(&sh_x[lc][lk4]) = xv;
    __syncthreads();

    if (og < HG) {{
      uint4 qg = w_q[q_grp + blk * 64 + lane];
      uint4 qu = w_q[q_grp + blk * 64 + 32 + lane];
      unsigned int sg_u = (w_sc[s_grp + blk * 32 + r16] >> (half_s * 16)) & 0xFFFFu;
      unsigned int su_u = (w_sc[s_grp + blk * 32 + 16 + r16] >> (half_s * 16)) & 0xFFFFu;
      unsigned int qg_a[4] = {{qg.x, qg.y, qg.z, qg.w}};
      unsigned int qu_a[4] = {{qu.x, qu.y, qu.z, qu.w}};
      #pragma unroll
      for (int s = 0; s < 2; s++) {{
        int xoff = half_s * 32 + s * 16;
        float sg = decode_e4m3((sg_u >> (s * 8)) & 0xFFu) * D_MUL;
        unsigned int w0 = qg_a[s * 2], w1 = qg_a[s * 2 + 1];
        float2 f0 = fp4x2_to_f2(w0 & 0xFFu), f1 = fp4x2_to_f2((w0 >> 8) & 0xFFu);
        float2 f2 = fp4x2_to_f2((w0 >> 16) & 0xFFu), f3 = fp4x2_to_f2((w0 >> 24) & 0xFFu);
        float2 f4 = fp4x2_to_f2(w1 & 0xFFu), f5 = fp4x2_to_f2((w1 >> 8) & 0xFFu);
        float2 f6 = fp4x2_to_f2((w1 >> 16) & 0xFFu), f7 = fp4x2_to_f2((w1 >> 24) & 0xFFu);
        #pragma unroll
        for (int c = 0; c < 8; c++) {{
          const float* xp = &sh_x[c][xoff];
          float p = f0.x * xp[0];
          p = fmaf(f0.y, xp[1], p); p = fmaf(f1.x, xp[2], p); p = fmaf(f1.y, xp[3], p);
          p = fmaf(f2.x, xp[4], p); p = fmaf(f2.y, xp[5], p); p = fmaf(f3.x, xp[6], p); p = fmaf(f3.y, xp[7], p);
          p = fmaf(f4.x, xp[8], p); p = fmaf(f4.y, xp[9], p); p = fmaf(f5.x, xp[10], p); p = fmaf(f5.y, xp[11], p);
          p = fmaf(f6.x, xp[12], p); p = fmaf(f6.y, xp[13], p); p = fmaf(f7.x, xp[14], p); p = fmaf(f7.y, xp[15], p);
          ag[c] = fmaf(p, sg, ag[c]);
        }}
        float su = decode_e4m3((su_u >> (s * 8)) & 0xFFu) * D_MUL;
        w0 = qu_a[s * 2]; w1 = qu_a[s * 2 + 1];
        f0 = fp4x2_to_f2(w0 & 0xFFu); f1 = fp4x2_to_f2((w0 >> 8) & 0xFFu);
        f2 = fp4x2_to_f2((w0 >> 16) & 0xFFu); f3 = fp4x2_to_f2((w0 >> 24) & 0xFFu);
        f4 = fp4x2_to_f2(w1 & 0xFFu); f5 = fp4x2_to_f2((w1 >> 8) & 0xFFu);
        f6 = fp4x2_to_f2((w1 >> 16) & 0xFFu); f7 = fp4x2_to_f2((w1 >> 24) & 0xFFu);
        #pragma unroll
        for (int c = 0; c < 8; c++) {{
          const float* xp = &sh_x[c][xoff];
          float p = f0.x * xp[0];
          p = fmaf(f0.y, xp[1], p); p = fmaf(f1.x, xp[2], p); p = fmaf(f1.y, xp[3], p);
          p = fmaf(f2.x, xp[4], p); p = fmaf(f2.y, xp[5], p); p = fmaf(f3.x, xp[6], p); p = fmaf(f3.y, xp[7], p);
          p = fmaf(f4.x, xp[8], p); p = fmaf(f4.y, xp[9], p); p = fmaf(f5.x, xp[10], p); p = fmaf(f5.y, xp[11], p);
          p = fmaf(f6.x, xp[12], p); p = fmaf(f6.y, xp[13], p); p = fmaf(f7.x, xp[14], p); p = fmaf(f7.y, xp[15], p);
          au[c] = fmaf(p, su, au[c]);
        }}
      }}
    }}
    __syncthreads();
  }}

  float esc = {scale_load};
  #pragma unroll
  for (int c = 0; c < 8; c++) {{
    float vg = ag[c] + __shfl_xor_sync(0xffffffffu, ag[c], 1);
    float vu = au[c] + __shfl_xor_sync(0xffffffffu, au[c], 1);
    if (half_s == 0 && c < cnt && og < HG) {{
      float g = vg * esc, u = vu * esc;
      float sig = 1.0f / (1.0f + expf(-g));
      out[(unsigned long long)sh_slot[c] * H + og * 16 + r16] = tanhf(g * {ib_g}f) * {bg_s}f * sig * tanhf(u * {ib_u}f) * {bu_s}f;
    }}
  }}
}}
"""

_MOE_NVFP4_GROUPED_SOA_PLAIN_BODY = """
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out,
    const uint4* __restrict__ w_q,
    const unsigned int* __restrict__ w_sc,
    const float* __restrict__ x,
    const int* __restrict__ sorted_slots,
    const int* __restrict__ tile_meta,
    const int* __restrict__ tile_count{scale_param}) {{
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int NB = I / 64;
  constexpr int OG = O / 16;
  constexpr int X_SHARE = {x_share};
  constexpr float D_MUL = {d_mul}f;

  int tile_id = blockIdx.y;
  if (tile_id >= tile_count[0]) return;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int r16 = lane >> 1;
  int half_s = lane & 1;
  int og = blockIdx.x * 4 + warp;

  int eid = tile_meta[tile_id * 3 + 0];
  int start = tile_meta[tile_id * 3 + 1];
  int cnt = tile_meta[tile_id * 3 + 2];

  __shared__ int sh_slot[8];
  __shared__ int sh_xrow[8];
  __shared__ __align__(16) float sh_x[8][64];
  if (tid < 8) {{
    if (tid < cnt) {{
      int sl = sorted_slots[start + tid];
      sh_slot[tid] = sl;
      sh_xrow[tid] = (X_SHARE == 1) ? sl : (sl / X_SHARE);
    }} else {{
      sh_slot[tid] = -1;
      sh_xrow[tid] = -1;
    }}
  }}
  __syncthreads();

  float acc[8];
  #pragma unroll
  for (int c = 0; c < 8; c++) acc[c] = 0.0f;

  unsigned long long q_grp = ((unsigned long long)eid * OG + og) * NB * 32ULL;
  unsigned long long s_grp = ((unsigned long long)eid * OG + og) * NB * 16ULL;
  int lc = tid >> 4;
  int lk4 = (tid & 15) * 4;

  for (int blk = 0; blk < NB; blk++) {{
    int xr = sh_xrow[lc];
    float4 xv = (xr >= 0) ? *reinterpret_cast<const float4*>(x + (unsigned long long)xr * I + blk * 64 + lk4)
                          : make_float4(0.f, 0.f, 0.f, 0.f);
    *reinterpret_cast<float4*>(&sh_x[lc][lk4]) = xv;
    __syncthreads();

    if (og < OG) {{
      uint4 qv = w_q[q_grp + blk * 32 + lane];
      unsigned int sc_u = (w_sc[s_grp + blk * 16 + r16] >> (half_s * 16)) & 0xFFFFu;
      unsigned int qa[4] = {{qv.x, qv.y, qv.z, qv.w}};
      #pragma unroll
      for (int s = 0; s < 2; s++) {{
        int xoff = half_s * 32 + s * 16;
        float sc = decode_e4m3((sc_u >> (s * 8)) & 0xFFu) * D_MUL;
        unsigned int w0 = qa[s * 2], w1 = qa[s * 2 + 1];
        float2 f0 = fp4x2_to_f2(w0 & 0xFFu), f1 = fp4x2_to_f2((w0 >> 8) & 0xFFu);
        float2 f2 = fp4x2_to_f2((w0 >> 16) & 0xFFu), f3 = fp4x2_to_f2((w0 >> 24) & 0xFFu);
        float2 f4 = fp4x2_to_f2(w1 & 0xFFu), f5 = fp4x2_to_f2((w1 >> 8) & 0xFFu);
        float2 f6 = fp4x2_to_f2((w1 >> 16) & 0xFFu), f7 = fp4x2_to_f2((w1 >> 24) & 0xFFu);
        #pragma unroll
        for (int c = 0; c < 8; c++) {{
          const float* xp = &sh_x[c][xoff];
          float p = f0.x * xp[0];
          p = fmaf(f0.y, xp[1], p); p = fmaf(f1.x, xp[2], p); p = fmaf(f1.y, xp[3], p);
          p = fmaf(f2.x, xp[4], p); p = fmaf(f2.y, xp[5], p); p = fmaf(f3.x, xp[6], p); p = fmaf(f3.y, xp[7], p);
          p = fmaf(f4.x, xp[8], p); p = fmaf(f4.y, xp[9], p); p = fmaf(f5.x, xp[10], p); p = fmaf(f5.y, xp[11], p);
          p = fmaf(f6.x, xp[12], p); p = fmaf(f6.y, xp[13], p); p = fmaf(f7.x, xp[14], p); p = fmaf(f7.y, xp[15], p);
          acc[c] = fmaf(p, sc, acc[c]);
        }}
      }}
    }}
    __syncthreads();
  }}

  float esc = {scale_load};
  #pragma unroll
  for (int c = 0; c < 8; c++) {{
    float v = acc[c] + __shfl_xor_sync(0xffffffffu, acc[c], 1);
    if (half_s == 0 && c < cnt && og < OG) {{
      out[(unsigned long long)sh_slot[c] * O + og * 16 + r16] = v * esc;
    }}
  }}
}}
"""

_MOE_NVFP4_GROUPED_SOA_M4_SITU_BODY = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,
    const uint4* __restrict__ w_q,
    const unsigned int* __restrict__ w_sc,
    const float* __restrict__ x,
    const int* __restrict__ sorted_slots,
    const int* __restrict__ tile_meta,
    const int* __restrict__ tile_count{scale_param}) {{
  constexpr int H = {h_out};
  constexpr int I = {I};
  constexpr int NB = I / 64;
  constexpr int HG = H / 16;
  constexpr int X_SHARE = {x_share};
  constexpr float D_MUL = {d_mul}f;
  constexpr int SH_FULL_ROWS = (I <= 1152) ? 4 : 2;

  int tile_id = blockIdx.y;
  if (tile_id >= tile_count[0]) return;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int rg = warp >> 1;      // 0..3
  int ks = warp & 1;       // 0..1
  int og = blockIdx.x * 4 + rg;
  int r16 = lane >> 1;     // 0..15
  int half_s = lane & 1;   // 0..1

  int eid = tile_meta[tile_id * 3 + 0];
  int start = tile_meta[tile_id * 3 + 1];
  int cnt = tile_meta[tile_id * 3 + 2];

  __shared__ int sh_slot[4];
  __shared__ int sh_xrow[4];
  __shared__ __align__(16) float sh_x[SH_FULL_ROWS * I];
  __shared__ float sh_ag[4][2][16];
  __shared__ float sh_au[4][2][16];

  if (tid < 4) {{
    if (tid < cnt) {{
      int sl = sorted_slots[start + tid];
      sh_slot[tid] = sl;
      sh_xrow[tid] = (X_SHARE == 1) ? sl : (sl / X_SHARE);
    }} else {{
      sh_slot[tid] = 0;
      sh_xrow[tid] = 0;
    }}
  }}
  __syncthreads();

  unsigned long long q_grp = ((unsigned long long)eid * HG + og) * NB * 64ULL;
  unsigned long long s_grp = ((unsigned long long)eid * HG + og) * NB * 32ULL;

  if (cnt == 1) {{
    const float* xr0 = x + (unsigned long long)sh_xrow[0] * I;
    for (int i = tid * 4; i < I; i += 1024) {{
      *reinterpret_cast<float4*>(&sh_x[i]) = *reinterpret_cast<const float4*>(xr0 + i);
    }}
    __syncthreads();

    float ag = 0.0f, au = 0.0f;
    if (og < HG) {{
      for (int blk = ks; blk < NB; blk += 2) {{
        uint4 qg = w_q[q_grp + blk * 64 + lane];
        uint4 qu = w_q[q_grp + blk * 64 + 32 + lane];
        unsigned int sg_u = (w_sc[s_grp + blk * 32 + r16] >> (half_s * 16)) & 0xFFFFu;
        unsigned int su_u = (w_sc[s_grp + blk * 32 + 16 + r16] >> (half_s * 16)) & 0xFFFFu;
        const float* xp = sh_x + blk * 64 + half_s * 32;
        unsigned int qg_a[4] = {{qg.x, qg.y, qg.z, qg.w}};
        unsigned int qu_a[4] = {{qu.x, qu.y, qu.z, qu.w}};
        #pragma unroll
        for (int s = 0; s < 2; s++) {{
          float sg = decode_e4m3((sg_u >> (s * 8)) & 0xFFu) * D_MUL;
          float su = decode_e4m3((su_u >> (s * 8)) & 0xFFu) * D_MUL;
          float pg = 0.0f, pu = 0.0f;
          const float* xs = xp + s * 16;
          #pragma unroll
          for (int j = 0; j < 2; j++) {{
            unsigned int wg = qg_a[s * 2 + j], wu = qu_a[s * 2 + j];
            const float* xj = xs + j * 8;
            #pragma unroll
            for (int b = 0; b < 4; b++) {{
              float2 fg = fp4x2_to_f2((wg >> (b * 8)) & 0xFFu);
              float2 fu = fp4x2_to_f2((wu >> (b * 8)) & 0xFFu);
              pg = fmaf(fg.x, xj[b * 2], pg); pg = fmaf(fg.y, xj[b * 2 + 1], pg);
              pu = fmaf(fu.x, xj[b * 2], pu); pu = fmaf(fu.y, xj[b * 2 + 1], pu);
            }}
          }}
          ag = fmaf(pg, sg, ag);
          au = fmaf(pu, su, au);
        }}
      }}
    }}
    ag += __shfl_xor_sync(0xffffffffu, ag, 1);
    au += __shfl_xor_sync(0xffffffffu, au, 1);
    if (half_s == 0) {{ sh_ag[rg][ks][r16] = ag; sh_au[rg][ks][r16] = au; }}
    __syncthreads();
    if (ks == 0 && half_s == 0 && og < HG) {{
      float esc = {scale_load};
      float g = (sh_ag[rg][0][r16] + sh_ag[rg][1][r16]) * esc;
      float u = (sh_au[rg][0][r16] + sh_au[rg][1][r16]) * esc;
      float sig = 1.0f / (1.0f + expf(-g));
      out[(unsigned long long)sh_slot[0] * H + og * 16 + r16] = tanhf(g * {ib_g}f) * {bg_s}f * sig * tanhf(u * {ib_u}f) * {bu_s}f;
    }}
  }} else if (cnt == 2) {{
    const float* xr0 = x + (unsigned long long)sh_xrow[0] * I;
    const float* xr1 = x + (unsigned long long)sh_xrow[1] * I;
    for (int i = tid * 4; i < I; i += 1024) {{
      *reinterpret_cast<float4*>(&sh_x[i]) = *reinterpret_cast<const float4*>(xr0 + i);
      *reinterpret_cast<float4*>(&sh_x[I + i]) = *reinterpret_cast<const float4*>(xr1 + i);
    }}
    __syncthreads();

    float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
    if (og < HG) {{
      for (int blk = ks; blk < NB; blk += 2) {{
        uint4 qg = w_q[q_grp + blk * 64 + lane];
        uint4 qu = w_q[q_grp + blk * 64 + 32 + lane];
        unsigned int sg_u = (w_sc[s_grp + blk * 32 + r16] >> (half_s * 16)) & 0xFFFFu;
        unsigned int su_u = (w_sc[s_grp + blk * 32 + 16 + r16] >> (half_s * 16)) & 0xFFFFu;
        const float* xp0 = sh_x + blk * 64 + half_s * 32;
        const float* xp1 = xp0 + I;
        unsigned int qg_a[4] = {{qg.x, qg.y, qg.z, qg.w}};
        unsigned int qu_a[4] = {{qu.x, qu.y, qu.z, qu.w}};
        #pragma unroll
        for (int s = 0; s < 2; s++) {{
          float sg = decode_e4m3((sg_u >> (s * 8)) & 0xFFu) * D_MUL;
          float pg0 = 0.0f, pg1 = 0.0f;
          const float* xs0 = xp0 + s * 16;
          const float* xs1 = xp1 + s * 16;
          #pragma unroll
          for (int j = 0; j < 2; j++) {{
            unsigned int wg = qg_a[s * 2 + j];
            const float* x0j = xs0 + j * 8;
            const float* x1j = xs1 + j * 8;
            #pragma unroll
            for (int b = 0; b < 4; b++) {{
              float2 fg = fp4x2_to_f2((wg >> (b * 8)) & 0xFFu);
              pg0 = fmaf(fg.x, x0j[b * 2], pg0); pg0 = fmaf(fg.y, x0j[b * 2 + 1], pg0);
              pg1 = fmaf(fg.x, x1j[b * 2], pg1); pg1 = fmaf(fg.y, x1j[b * 2 + 1], pg1);
            }}
          }}
          ag0 = fmaf(pg0, sg, ag0); ag1 = fmaf(pg1, sg, ag1);
          float su = decode_e4m3((su_u >> (s * 8)) & 0xFFu) * D_MUL;
          float pu0 = 0.0f, pu1 = 0.0f;
          #pragma unroll
          for (int j = 0; j < 2; j++) {{
            unsigned int wu = qu_a[s * 2 + j];
            const float* x0j = xs0 + j * 8;
            const float* x1j = xs1 + j * 8;
            #pragma unroll
            for (int b = 0; b < 4; b++) {{
              float2 fu = fp4x2_to_f2((wu >> (b * 8)) & 0xFFu);
              pu0 = fmaf(fu.x, x0j[b * 2], pu0); pu0 = fmaf(fu.y, x0j[b * 2 + 1], pu0);
              pu1 = fmaf(fu.x, x1j[b * 2], pu1); pu1 = fmaf(fu.y, x1j[b * 2 + 1], pu1);
            }}
          }}
          au0 = fmaf(pu0, su, au0); au1 = fmaf(pu1, su, au1);
        }}
      }}
    }}
    float esc = {scale_load};
    ag0 += __shfl_xor_sync(0xffffffffu, ag0, 1); au0 += __shfl_xor_sync(0xffffffffu, au0, 1);
    if (half_s == 0) {{ sh_ag[rg][ks][r16] = ag0; sh_au[rg][ks][r16] = au0; }}
    __syncthreads();
    if (ks == 0 && half_s == 0 && og < HG) {{
      float g = (sh_ag[rg][0][r16] + sh_ag[rg][1][r16]) * esc;
      float u = (sh_au[rg][0][r16] + sh_au[rg][1][r16]) * esc;
      float sig = 1.0f / (1.0f + expf(-g));
      out[(unsigned long long)sh_slot[0] * H + og * 16 + r16] = tanhf(g * {ib_g}f) * {bg_s}f * sig * tanhf(u * {ib_u}f) * {bu_s}f;
    }}
    __syncthreads();
    ag1 += __shfl_xor_sync(0xffffffffu, ag1, 1); au1 += __shfl_xor_sync(0xffffffffu, au1, 1);
    if (half_s == 0) {{ sh_ag[rg][ks][r16] = ag1; sh_au[rg][ks][r16] = au1; }}
    __syncthreads();
    if (ks == 0 && half_s == 0 && og < HG) {{
      float g = (sh_ag[rg][0][r16] + sh_ag[rg][1][r16]) * esc;
      float u = (sh_au[rg][0][r16] + sh_au[rg][1][r16]) * esc;
      float sig = 1.0f / (1.0f + expf(-g));
      out[(unsigned long long)sh_slot[1] * H + og * 16 + r16] = tanhf(g * {ib_g}f) * {bg_s}f * sig * tanhf(u * {ib_u}f) * {bu_s}f;
    }}
  }} else {{
    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
    if constexpr (SH_FULL_ROWS >= 4) {{
      const float* xr0 = x + (unsigned long long)sh_xrow[0] * I;
      const float* xr1 = x + (unsigned long long)sh_xrow[1] * I;
      const float* xr2 = x + (unsigned long long)sh_xrow[2] * I;
      const float* xr3 = (cnt == 4) ? (x + (unsigned long long)sh_xrow[3] * I) : xr2;
      for (int i = tid * 4; i < I; i += 1024) {{
        *reinterpret_cast<float4*>(&sh_x[0 * I + i]) = *reinterpret_cast<const float4*>(xr0 + i);
        *reinterpret_cast<float4*>(&sh_x[1 * I + i]) = *reinterpret_cast<const float4*>(xr1 + i);
        *reinterpret_cast<float4*>(&sh_x[2 * I + i]) = *reinterpret_cast<const float4*>(xr2 + i);
        if (cnt == 4) *reinterpret_cast<float4*>(&sh_x[3 * I + i]) = *reinterpret_cast<const float4*>(xr3 + i);
      }}
      __syncthreads();
      if (og < HG) {{
        for (int blk = ks; blk < NB; blk += 2) {{
          uint4 qg = w_q[q_grp + blk * 64 + lane];
          uint4 qu = w_q[q_grp + blk * 64 + 32 + lane];
          unsigned int sg_u = (w_sc[s_grp + blk * 32 + r16] >> (half_s * 16)) & 0xFFFFu;
          unsigned int su_u = (w_sc[s_grp + blk * 32 + 16 + r16] >> (half_s * 16)) & 0xFFFFu;
          const float* xp0 = sh_x + blk * 64 + half_s * 32;
          const float* xp1 = xp0 + I;
          const float* xp2 = xp0 + 2 * I;
          const float* xp3 = xp0 + 3 * I;
          unsigned int qg_a[4] = {{qg.x, qg.y, qg.z, qg.w}};
          unsigned int qu_a[4] = {{qu.x, qu.y, qu.z, qu.w}};
          #pragma unroll
          for (int s = 0; s < 2; s++) {{
            float sg = decode_e4m3((sg_u >> (s * 8)) & 0xFFu) * D_MUL;
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
            const float* xs0 = xp0 + s * 16; const float* xs1 = xp1 + s * 16;
            const float* xs2 = xp2 + s * 16; const float* xs3 = xp3 + s * 16;
            #pragma unroll
            for (int j = 0; j < 2; j++) {{
              unsigned int wg = qg_a[s * 2 + j];
              int j8 = j * 8;
              #pragma unroll
              for (int b = 0; b < 4; b++) {{
                float2 fg = fp4x2_to_f2((wg >> (b * 8)) & 0xFFu);
                int bi = j8 + b * 2;
                p0 = fmaf(fg.x, xs0[bi], p0); p0 = fmaf(fg.y, xs0[bi + 1], p0);
                p1 = fmaf(fg.x, xs1[bi], p1); p1 = fmaf(fg.y, xs1[bi + 1], p1);
                p2 = fmaf(fg.x, xs2[bi], p2); p2 = fmaf(fg.y, xs2[bi + 1], p2);
                if (cnt == 4) {{ p3 = fmaf(fg.x, xs3[bi], p3); p3 = fmaf(fg.y, xs3[bi + 1], p3); }}
              }}
            }}
            ag0 = fmaf(p0, sg, ag0); ag1 = fmaf(p1, sg, ag1); ag2 = fmaf(p2, sg, ag2);
            if (cnt == 4) ag3 = fmaf(p3, sg, ag3);
            float su = decode_e4m3((su_u >> (s * 8)) & 0xFFu) * D_MUL;
            p0 = 0.0f; p1 = 0.0f; p2 = 0.0f; p3 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 2; j++) {{
              unsigned int wu = qu_a[s * 2 + j];
              int j8 = j * 8;
              #pragma unroll
              for (int b = 0; b < 4; b++) {{
                float2 fu = fp4x2_to_f2((wu >> (b * 8)) & 0xFFu);
                int bi = j8 + b * 2;
                p0 = fmaf(fu.x, xs0[bi], p0); p0 = fmaf(fu.y, xs0[bi + 1], p0);
                p1 = fmaf(fu.x, xs1[bi], p1); p1 = fmaf(fu.y, xs1[bi + 1], p1);
                p2 = fmaf(fu.x, xs2[bi], p2); p2 = fmaf(fu.y, xs2[bi + 1], p2);
                if (cnt == 4) {{ p3 = fmaf(fu.x, xs3[bi], p3); p3 = fmaf(fu.y, xs3[bi + 1], p3); }}
              }}
            }}
            au0 = fmaf(p0, su, au0); au1 = fmaf(p1, su, au1); au2 = fmaf(p2, su, au2);
            if (cnt == 4) au3 = fmaf(p3, su, au3);
          }}
        }}
      }}
    }} else {{
      int lc = tid >> 5;
      int lk4 = (tid & 31) * 4;
      for (int k2 = 0; k2 < NB; k2 += 2) {{
        if (lc < cnt) {{
          *reinterpret_cast<float4*>(&sh_x[lc * 128 + lk4]) =
            *reinterpret_cast<const float4*>(x + (unsigned long long)sh_xrow[lc] * I + k2 * 64 + lk4);
        }}
        __syncthreads();
        if (og < HG) {{
          int blk = k2 + ks;
          uint4 qg = w_q[q_grp + blk * 64 + lane];
          uint4 qu = w_q[q_grp + blk * 64 + 32 + lane];
          unsigned int sg_u = (w_sc[s_grp + blk * 32 + r16] >> (half_s * 16)) & 0xFFFFu;
          unsigned int su_u = (w_sc[s_grp + blk * 32 + 16 + r16] >> (half_s * 16)) & 0xFFFFu;
          const float* xp0 = sh_x + ks * 64 + half_s * 32;
          const float* xp1 = xp0 + 128;
          const float* xp2 = xp0 + 256;
          const float* xp3 = xp0 + 384;
          unsigned int qg_a[4] = {{qg.x, qg.y, qg.z, qg.w}};
          unsigned int qu_a[4] = {{qu.x, qu.y, qu.z, qu.w}};
          #pragma unroll
          for (int s = 0; s < 2; s++) {{
            float sg = decode_e4m3((sg_u >> (s * 8)) & 0xFFu) * D_MUL;
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
            const float* xs0 = xp0 + s * 16; const float* xs1 = xp1 + s * 16;
            const float* xs2 = xp2 + s * 16; const float* xs3 = xp3 + s * 16;
            #pragma unroll
            for (int j = 0; j < 2; j++) {{
              unsigned int wg = qg_a[s * 2 + j];
              int j8 = j * 8;
              #pragma unroll
              for (int b = 0; b < 4; b++) {{
                float2 fg = fp4x2_to_f2((wg >> (b * 8)) & 0xFFu);
                int bi = j8 + b * 2;
                p0 = fmaf(fg.x, xs0[bi], p0); p0 = fmaf(fg.y, xs0[bi + 1], p0);
                p1 = fmaf(fg.x, xs1[bi], p1); p1 = fmaf(fg.y, xs1[bi + 1], p1);
                p2 = fmaf(fg.x, xs2[bi], p2); p2 = fmaf(fg.y, xs2[bi + 1], p2);
                if (cnt == 4) {{ p3 = fmaf(fg.x, xs3[bi], p3); p3 = fmaf(fg.y, xs3[bi + 1], p3); }}
              }}
            }}
            ag0 = fmaf(p0, sg, ag0); ag1 = fmaf(p1, sg, ag1); ag2 = fmaf(p2, sg, ag2);
            if (cnt == 4) ag3 = fmaf(p3, sg, ag3);
            float su = decode_e4m3((su_u >> (s * 8)) & 0xFFu) * D_MUL;
            p0 = 0.0f; p1 = 0.0f; p2 = 0.0f; p3 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 2; j++) {{
              unsigned int wu = qu_a[s * 2 + j];
              int j8 = j * 8;
              #pragma unroll
              for (int b = 0; b < 4; b++) {{
                float2 fu = fp4x2_to_f2((wu >> (b * 8)) & 0xFFu);
                int bi = j8 + b * 2;
                p0 = fmaf(fu.x, xs0[bi], p0); p0 = fmaf(fu.y, xs0[bi + 1], p0);
                p1 = fmaf(fu.x, xs1[bi], p1); p1 = fmaf(fu.y, xs1[bi + 1], p1);
                p2 = fmaf(fu.x, xs2[bi], p2); p2 = fmaf(fu.y, xs2[bi + 1], p2);
                if (cnt == 4) {{ p3 = fmaf(fu.x, xs3[bi], p3); p3 = fmaf(fu.y, xs3[bi + 1], p3); }}
              }}
            }}
            au0 = fmaf(p0, su, au0); au1 = fmaf(p1, su, au1); au2 = fmaf(p2, su, au2);
            if (cnt == 4) au3 = fmaf(p3, su, au3);
          }}
        }}
        __syncthreads();
      }}
    }}
    float esc = {scale_load};
    #define _SITU_EMIT_ROW(AG, AU, ROW_IDX) do {{ \
      float _vg = (AG) + __shfl_xor_sync(0xffffffffu, (AG), 1); \
      float _vu = (AU) + __shfl_xor_sync(0xffffffffu, (AU), 1); \
      if (half_s == 0) {{ sh_ag[rg][ks][r16] = _vg; sh_au[rg][ks][r16] = _vu; }} \
      __syncthreads(); \
      if (ks == 0 && half_s == 0 && og < HG) {{ \
        float g = (sh_ag[rg][0][r16] + sh_ag[rg][1][r16]) * esc; \
        float u = (sh_au[rg][0][r16] + sh_au[rg][1][r16]) * esc; \
        float sig = 1.0f / (1.0f + expf(-g)); \
        out[(unsigned long long)sh_slot[ROW_IDX] * H + og * 16 + r16] = tanhf(g * {ib_g}f) * {bg_s}f * sig * tanhf(u * {ib_u}f) * {bu_s}f; \
      }} \
      __syncthreads(); \
    }} while (0)
    _SITU_EMIT_ROW(ag0, au0, 0);
    _SITU_EMIT_ROW(ag1, au1, 1);
    _SITU_EMIT_ROW(ag2, au2, 2);
    if (cnt == 4) {{ _SITU_EMIT_ROW(ag3, au3, 3); }}
    #undef _SITU_EMIT_ROW
  }}
}}
"""

_MOE_NVFP4_GROUPED_SOA_M4_PLAIN_BODY = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,
    const uint4* __restrict__ w_q,
    const unsigned int* __restrict__ w_sc,
    const float* __restrict__ x,
    const int* __restrict__ sorted_slots,
    const int* __restrict__ tile_meta,
    const int* __restrict__ tile_count{scale_param}) {{
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int NB = I / 64;
  constexpr int OG = O / 16;
  constexpr int X_SHARE = {x_share};
  constexpr float D_MUL = {d_mul}f;
  constexpr int SH_FULL_ROWS = (I <= 1152) ? 4 : 2;

  int tile_id = blockIdx.y;
  if (tile_id >= tile_count[0]) return;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int rg = warp >> 1;      // 0..3
  int ks = warp & 1;       // 0..1
  int og = blockIdx.x * 4 + rg;
  int r16 = lane >> 1;     // 0..15
  int half_s = lane & 1;   // 0..1

  int eid = tile_meta[tile_id * 3 + 0];
  int start = tile_meta[tile_id * 3 + 1];
  int cnt = tile_meta[tile_id * 3 + 2];

  __shared__ int sh_slot[4];
  __shared__ int sh_xrow[4];
  __shared__ __align__(16) float sh_x[SH_FULL_ROWS * I];
  __shared__ float sh_a[4][2][16];

  if (tid < 4) {{
    if (tid < cnt) {{
      int sl = sorted_slots[start + tid];
      sh_slot[tid] = sl;
      sh_xrow[tid] = (X_SHARE == 1) ? sl : (sl / X_SHARE);
    }} else {{
      sh_slot[tid] = 0;
      sh_xrow[tid] = 0;
    }}
  }}
  __syncthreads();

  unsigned long long q_grp = ((unsigned long long)eid * OG + og) * NB * 32ULL;
  unsigned long long s_grp = ((unsigned long long)eid * OG + og) * NB * 16ULL;

  if (cnt == 1) {{
    const float* xr0 = x + (unsigned long long)sh_xrow[0] * I;
    for (int i = tid * 4; i < I; i += 1024) {{
      *reinterpret_cast<float4*>(&sh_x[i]) = *reinterpret_cast<const float4*>(xr0 + i);
    }}
    __syncthreads();

    float acc = 0.0f;
    if (og < OG) {{
      for (int blk = ks; blk < NB; blk += 2) {{
        uint4 qv = w_q[q_grp + blk * 32 + lane];
        unsigned int sc_u = (w_sc[s_grp + blk * 16 + r16] >> (half_s * 16)) & 0xFFFFu;
        const float* xp = sh_x + blk * 64 + half_s * 32;
        unsigned int qa[4] = {{qv.x, qv.y, qv.z, qv.w}};
        #pragma unroll
        for (int s = 0; s < 2; s++) {{
          float sc = decode_e4m3((sc_u >> (s * 8)) & 0xFFu) * D_MUL;
          float p = 0.0f;
          const float* xs = xp + s * 16;
          #pragma unroll
          for (int j = 0; j < 2; j++) {{
            unsigned int w32 = qa[s * 2 + j];
            const float* xj = xs + j * 8;
            #pragma unroll
            for (int b = 0; b < 4; b++) {{
              float2 f2 = fp4x2_to_f2((w32 >> (b * 8)) & 0xFFu);
              p = fmaf(f2.x, xj[b * 2], p); p = fmaf(f2.y, xj[b * 2 + 1], p);
            }}
          }}
          acc = fmaf(p, sc, acc);
        }}
      }}
    }}
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    if (half_s == 0) sh_a[rg][ks][r16] = acc;
    __syncthreads();
    if (ks == 0 && half_s == 0 && og < OG) {{
      float esc = {scale_load};
      out[(unsigned long long)sh_slot[0] * O + og * 16 + r16] = (sh_a[rg][0][r16] + sh_a[rg][1][r16]) * esc;
    }}
  }} else if (cnt == 2) {{
    const float* xr0 = x + (unsigned long long)sh_xrow[0] * I;
    const float* xr1 = x + (unsigned long long)sh_xrow[1] * I;
    for (int i = tid * 4; i < I; i += 1024) {{
      *reinterpret_cast<float4*>(&sh_x[i]) = *reinterpret_cast<const float4*>(xr0 + i);
      *reinterpret_cast<float4*>(&sh_x[I + i]) = *reinterpret_cast<const float4*>(xr1 + i);
    }}
    __syncthreads();

    float acc0 = 0.0f, acc1 = 0.0f;
    if (og < OG) {{
      for (int blk = ks; blk < NB; blk += 2) {{
        uint4 qv = w_q[q_grp + blk * 32 + lane];
        unsigned int sc_u = (w_sc[s_grp + blk * 16 + r16] >> (half_s * 16)) & 0xFFFFu;
        const float* xp0 = sh_x + blk * 64 + half_s * 32;
        const float* xp1 = xp0 + I;
        unsigned int qa[4] = {{qv.x, qv.y, qv.z, qv.w}};
        #pragma unroll
        for (int s = 0; s < 2; s++) {{
          float sc = decode_e4m3((sc_u >> (s * 8)) & 0xFFu) * D_MUL;
          float p0 = 0.0f, p1 = 0.0f;
          const float* xs0 = xp0 + s * 16;
          const float* xs1 = xp1 + s * 16;
          #pragma unroll
          for (int j = 0; j < 2; j++) {{
            unsigned int w32 = qa[s * 2 + j];
            const float* x0j = xs0 + j * 8;
            const float* x1j = xs1 + j * 8;
            #pragma unroll
            for (int b = 0; b < 4; b++) {{
              float2 f2 = fp4x2_to_f2((w32 >> (b * 8)) & 0xFFu);
              p0 = fmaf(f2.x, x0j[b * 2], p0); p0 = fmaf(f2.y, x0j[b * 2 + 1], p0);
              p1 = fmaf(f2.x, x1j[b * 2], p1); p1 = fmaf(f2.y, x1j[b * 2 + 1], p1);
            }}
          }}
          acc0 = fmaf(p0, sc, acc0); acc1 = fmaf(p1, sc, acc1);
        }}
      }}
    }}
    float esc = {scale_load};
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
    if (half_s == 0) sh_a[rg][ks][r16] = acc0;
    __syncthreads();
    if (ks == 0 && half_s == 0 && og < OG) {{
      out[(unsigned long long)sh_slot[0] * O + og * 16 + r16] = (sh_a[rg][0][r16] + sh_a[rg][1][r16]) * esc;
    }}
    __syncthreads();
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
    if (half_s == 0) sh_a[rg][ks][r16] = acc1;
    __syncthreads();
    if (ks == 0 && half_s == 0 && og < OG) {{
      out[(unsigned long long)sh_slot[1] * O + og * 16 + r16] = (sh_a[rg][0][r16] + sh_a[rg][1][r16]) * esc;
    }}
  }} else {{
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if constexpr (SH_FULL_ROWS >= 4) {{
      const float* xr0 = x + (unsigned long long)sh_xrow[0] * I;
      const float* xr1 = x + (unsigned long long)sh_xrow[1] * I;
      const float* xr2 = x + (unsigned long long)sh_xrow[2] * I;
      const float* xr3 = (cnt == 4) ? (x + (unsigned long long)sh_xrow[3] * I) : xr2;
      for (int i = tid * 4; i < I; i += 1024) {{
        *reinterpret_cast<float4*>(&sh_x[0 * I + i]) = *reinterpret_cast<const float4*>(xr0 + i);
        *reinterpret_cast<float4*>(&sh_x[1 * I + i]) = *reinterpret_cast<const float4*>(xr1 + i);
        *reinterpret_cast<float4*>(&sh_x[2 * I + i]) = *reinterpret_cast<const float4*>(xr2 + i);
        if (cnt == 4) *reinterpret_cast<float4*>(&sh_x[3 * I + i]) = *reinterpret_cast<const float4*>(xr3 + i);
      }}
      __syncthreads();
      if (og < OG) {{
        for (int blk = ks; blk < NB; blk += 2) {{
          uint4 qv = w_q[q_grp + blk * 32 + lane];
          unsigned int sc_u = (w_sc[s_grp + blk * 16 + r16] >> (half_s * 16)) & 0xFFFFu;
          const float* xp0 = sh_x + blk * 64 + half_s * 32;
          const float* xp1 = xp0 + I;
          const float* xp2 = xp0 + 2 * I;
          const float* xp3 = xp0 + 3 * I;
          unsigned int qa[4] = {{qv.x, qv.y, qv.z, qv.w}};
          #pragma unroll
          for (int s = 0; s < 2; s++) {{
            float sc = decode_e4m3((sc_u >> (s * 8)) & 0xFFu) * D_MUL;
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
            const float* xs0 = xp0 + s * 16; const float* xs1 = xp1 + s * 16;
            const float* xs2 = xp2 + s * 16; const float* xs3 = xp3 + s * 16;
            #pragma unroll
            for (int j = 0; j < 2; j++) {{
              unsigned int w32 = qa[s * 2 + j];
              int j8 = j * 8;
              #pragma unroll
              for (int b = 0; b < 4; b++) {{
                float2 f2 = fp4x2_to_f2((w32 >> (b * 8)) & 0xFFu);
                int bi = j8 + b * 2;
                p0 = fmaf(f2.x, xs0[bi], p0); p0 = fmaf(f2.y, xs0[bi + 1], p0);
                p1 = fmaf(f2.x, xs1[bi], p1); p1 = fmaf(f2.y, xs1[bi + 1], p1);
                p2 = fmaf(f2.x, xs2[bi], p2); p2 = fmaf(f2.y, xs2[bi + 1], p2);
                if (cnt == 4) {{ p3 = fmaf(f2.x, xs3[bi], p3); p3 = fmaf(f2.y, xs3[bi + 1], p3); }}
              }}
            }}
            acc0 = fmaf(p0, sc, acc0); acc1 = fmaf(p1, sc, acc1); acc2 = fmaf(p2, sc, acc2);
            if (cnt == 4) acc3 = fmaf(p3, sc, acc3);
          }}
        }}
      }}
    }} else {{
      int lc = tid >> 5;
      int lk4 = (tid & 31) * 4;
      for (int k2 = 0; k2 < NB; k2 += 2) {{
        if (lc < cnt) {{
          *reinterpret_cast<float4*>(&sh_x[lc * 128 + lk4]) =
            *reinterpret_cast<const float4*>(x + (unsigned long long)sh_xrow[lc] * I + k2 * 64 + lk4);
        }}
        __syncthreads();
        if (og < OG) {{
          int blk = k2 + ks;
          uint4 qv = w_q[q_grp + blk * 32 + lane];
          unsigned int sc_u = (w_sc[s_grp + blk * 16 + r16] >> (half_s * 16)) & 0xFFFFu;
          const float* xp0 = sh_x + ks * 64 + half_s * 32;
          const float* xp1 = xp0 + 128;
          const float* xp2 = xp0 + 256;
          const float* xp3 = xp0 + 384;
          unsigned int qa[4] = {{qv.x, qv.y, qv.z, qv.w}};
          #pragma unroll
          for (int s = 0; s < 2; s++) {{
            float sc = decode_e4m3((sc_u >> (s * 8)) & 0xFFu) * D_MUL;
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
            const float* xs0 = xp0 + s * 16; const float* xs1 = xp1 + s * 16;
            const float* xs2 = xp2 + s * 16; const float* xs3 = xp3 + s * 16;
            #pragma unroll
            for (int j = 0; j < 2; j++) {{
              unsigned int w32 = qa[s * 2 + j];
              int j8 = j * 8;
              #pragma unroll
              for (int b = 0; b < 4; b++) {{
                float2 f2 = fp4x2_to_f2((w32 >> (b * 8)) & 0xFFu);
                int bi = j8 + b * 2;
                p0 = fmaf(f2.x, xs0[bi], p0); p0 = fmaf(f2.y, xs0[bi + 1], p0);
                p1 = fmaf(f2.x, xs1[bi], p1); p1 = fmaf(f2.y, xs1[bi + 1], p1);
                p2 = fmaf(f2.x, xs2[bi], p2); p2 = fmaf(f2.y, xs2[bi + 1], p2);
                if (cnt == 4) {{ p3 = fmaf(f2.x, xs3[bi], p3); p3 = fmaf(f2.y, xs3[bi + 1], p3); }}
              }}
            }}
            acc0 = fmaf(p0, sc, acc0); acc1 = fmaf(p1, sc, acc1); acc2 = fmaf(p2, sc, acc2);
            if (cnt == 4) acc3 = fmaf(p3, sc, acc3);
          }}
        }}
        __syncthreads();
      }}
    }}
    float esc = {scale_load};
    #define _PLAIN_EMIT_ROW(ACC, ROW_IDX) do {{ \
      float _v = (ACC) + __shfl_xor_sync(0xffffffffu, (ACC), 1); \
      if (half_s == 0) sh_a[rg][ks][r16] = _v; \
      __syncthreads(); \
      if (ks == 0 && half_s == 0 && og < OG) {{ \
        out[(unsigned long long)sh_slot[ROW_IDX] * O + og * 16 + r16] = (sh_a[rg][0][r16] + sh_a[rg][1][r16]) * esc; \
      }} \
      __syncthreads(); \
    }} while (0)
    _PLAIN_EMIT_ROW(acc0, 0);
    _PLAIN_EMIT_ROW(acc1, 1);
    _PLAIN_EMIT_ROW(acc2, 2);
    if (cnt == 4) {{ _PLAIN_EMIT_ROW(acc3, 3); }}
    #undef _PLAIN_EMIT_ROW
  }}
}}
"""

def cuda_moe_nvfp4_grouped_soa(w_q:Tensor, w_sc:Tensor, x:Tensor, sel:Tensor, E:int, O:int, I:int, x_share:int,
                               scale:Tensor|None=None, pos_buf:Tensor|None=None, k_per_tok:int=8,
                               fused_situ:tuple[float, float]|None=None,
                               slot_mask:bool=False, slot_stride:int=0,
                               pre_sorted:tuple[Tensor, Tensor, Tensor, int, int]|None=None) -> Tensor:
  assert I % 64 == 0 and O % (32 if fused_situ is not None else 16) == 0
  R = int(sel.numel())
  x_rows = int(x.shape[0])
  dev = w_q.device
  assert isinstance(dev, str)
  use_hw = _supports_hw_fp4(dev)
  use_m4 = (R <= 8 * k_per_tok) and (I % 128 == 0) and (I <= 4608)
  tile_m = 4 if use_m4 else 8
  if pre_sorted is not None:
    sorted_slots, tile_meta, tile_count, max_tiles, ps_tm = pre_sorted
    assert ps_tm == tile_m, f"pre_sorted tile_m={ps_tm} != expected {tile_m}"
  else:
    sorted_slots, tile_meta, tile_count, max_tiles = cuda_moe_group_sort(
      sel, E, tile_m, pos_buf=pos_buf, k_per_tok=k_per_tok, slot_mask=slot_mask, slot_stride=slot_stride)
  has_scale = scale is not None
  h_out = (O // 2) if fused_situ is not None else O
  m4_tag = "m4_" if use_m4 else ""
  name = f"cuda_moe_nvfp4_grp_soa_{m4_tag}{O}_{I}_{x_share}_{int(has_scale)}_{int(use_hw)}_{int(fused_situ is not None)}"
  hdr = _HW_FP4_H2_HELPER if use_hw else _SW_FP4_H2_HELPER
  scale_param = ",\n    const float* __restrict__ exp_scale" if has_scale else ""
  scale_load = "exp_scale[eid]" if has_scale else "1.0f"
  d_mul = 2.0 if use_hw else 1.0
  if fused_situ is not None:
    bg, bu = float(fused_situ[0]), float(fused_situ[1])
    body = _MOE_NVFP4_GROUPED_SOA_M4_SITU_BODY if use_m4 else _MOE_NVFP4_GROUPED_SOA_SITU_BODY
    src = hdr + body.format(
      name=name, h_out=h_out, I=I, x_share=x_share, d_mul=d_mul,
      scale_param=scale_param, scale_load=scale_load,
      ib_g=repr(1.0 / bg), bg_s=repr(bg), ib_u=repr(1.0 / bu), bu_s=repr(bu))
  else:
    body = _MOE_NVFP4_GROUPED_SOA_M4_PLAIN_BODY if use_m4 else _MOE_NVFP4_GROUPED_SOA_PLAIN_BODY
    src = hdr + body.format(
      name=name, O=O, I=I, x_share=x_share, d_mul=d_mul, scale_param=scale_param, scale_load=scale_load)
  lib = _compile_cuda_fp4(dev, name, src)
  g0 = ceildiv(h_out // 16, 4)
  threads = 256 if use_m4 else 128
  est_u = min(R, E)
  est = Estimates(ops=R * O * I * 2, mem=est_u * O * (I // 64 * 36) + x_rows * I * 4 + R * h_out * 4)
  out = Tensor.empty((R, h_out), dtype=dtypes.float32, device=dev)
  extra: list[Tensor] = [scale] if has_scale and scale is not None else []

  def fxn(*uops:UOp) -> UOp:
    lidx = UOp.special(threads, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(max_tiles, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(w_q, w_sc, x, sorted_slots, tile_meta, tile_count, *extra, fxn=fxn)[0]

_MOE_NVFP4_TC_SOA_SITU_BODY = """
extern "C" __global__ void __launch_bounds__({threads}) {name}(
    {out_ct}* __restrict__ out,
    const uint4* __restrict__ w_q,
    const unsigned int* __restrict__ w_sc,
    const uint4* __restrict__ x_u4,
    const int* __restrict__ sorted_slots,
    const int* __restrict__ tile_meta,
    const int* __restrict__ tile_count{scale_param}) {{
  constexpr int H = {h_out};
  constexpr int I = {I};
  constexpr int NB = I / 64;
  constexpr int ROW_XU4 = I / 8;
  constexpr int HG = H / 16;
  constexpr int X_SHARE = {x_share};
  constexpr int TILE_M = {tile_m};
  constexpr int HALF_M = TILE_M / 2;
  constexpr int OUT_F16 = {out_f16};
  constexpr float D_MUL = {d_mul}f;

  int tile_id = blockIdx.y;
  if (tile_id >= tile_count[0]) return;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int wm = warp >> 2;  // 0..1 (TILE_M=64) or 0..2 (TILE_M=96)
  int wn = warp & 3;   // 0..3 (16 out cols = 16 gate + 16 up per warp)
  int gq = lane >> 2;
  int lt = lane & 3;

  int eid = tile_meta[tile_id * 3 + 0];
  int start = tile_meta[tile_id * 3 + 1];
  int cnt = tile_meta[tile_id * 3 + 2];

  __shared__ int sh_slot[TILE_M];
  __shared__ int sh_xrow[TILE_M];
  __shared__ __align__(16) __half sh_x[TILE_M][72];
  __shared__ __align__(16) __half sh_w[128][72];
  if (tid < TILE_M) {{
    if (tid < cnt) {{
      int sl = sorted_slots[start + tid];
      sh_slot[tid] = sl;
      sh_xrow[tid] = (X_SHARE == 1) ? sl : (sl / X_SHARE);
    }} else {{
      sh_slot[tid] = -1;
      sh_xrow[tid] = -1;
    }}
  }}
  __syncthreads();

  float dg[2][2][4], du[2][2][4];
  #pragma unroll
  for (int mi = 0; mi < 2; mi++)
    #pragma unroll
    for (int ni = 0; ni < 2; ni++) {{
      dg[mi][ni][0] = dg[mi][ni][1] = dg[mi][ni][2] = dg[mi][ni][3] = 0.0f;
      du[mi][ni][0] = du[mi][ni][1] = du[mi][ni][2] = du[mi][ni][3] = 0.0f;
    }}

  int mr0 = tid >> 3;
  int mr1 = mr0 + HALF_M;
  int kc8 = tid & 7;
  int xr0 = sh_xrow[mr0];
  int xr1 = sh_xrow[mr1];
  int g_blk = blockIdx.x * 4;
  int w_grp = warp >> 1;   // 0..3 (for warp < 8)
  int is_up = warp & 1;    // 0=gate, 1=up
  int r16 = lane >> 1;     // 0..15
  int half_s = lane & 1;   // 0..1
  int og = g_blk + w_grp;
  unsigned long long q_base = ((unsigned long long)eid * HG + og) * NB * 64ULL;
  unsigned long long s_base = ((unsigned long long)eid * HG + og) * NB * 32ULL;
  __half2 hz = __floats2half2_rn(0.0f, 0.0f);

  uint4 xv0_n = (xr0 >= 0) ? x_u4[(unsigned long long)xr0 * ROW_XU4 + kc8] : make_uint4(0u, 0u, 0u, 0u);
  uint4 xv1_n = (xr1 >= 0) ? x_u4[(unsigned long long)xr1 * ROW_XU4 + kc8] : make_uint4(0u, 0u, 0u, 0u);
  uint4 q4_n = (warp < 8 && og < HG) ? w_q[q_base + is_up * 32 + lane] : make_uint4(0u, 0u, 0u, 0u);
  unsigned int sc_n = (warp < 8 && og < HG) ? ((w_sc[s_base + is_up * 16 + r16] >> (half_s * 16)) & 0xFFFFu) : 0u;

  for (int blk = 0; blk < NB; blk++) {{
    *reinterpret_cast<uint4*>(&sh_x[mr0][kc8 * 8]) = xv0_n;
    *reinterpret_cast<uint4*>(&sh_x[mr1][kc8 * 8]) = xv1_n;
    if (warp < 8) {{
      __half2* dst = reinterpret_cast<__half2*>(&sh_w[is_up * 64 + w_grp * 16 + r16][half_s * 32]);
      if (og < HG) {{
        unsigned int qa[4] = {{q4_n.x, q4_n.y, q4_n.z, q4_n.w}};
        #pragma unroll
        for (int s = 0; s < 2; s++) {{
          __half2 sc2 = __float2half2_rn(decode_e4m3((sc_n >> (s * 8)) & 0xFFu) * D_MUL);
          #pragma unroll
          for (int j = 0; j < 2; j++) {{
            unsigned int w32 = qa[s * 2 + j];
            #pragma unroll
            for (int b = 0; b < 4; b++) {{
              dst[s * 8 + j * 4 + b] = __hmul2(fp4x2_to_h2((w32 >> (b * 8)) & 0xFFu), sc2);
            }}
          }}
        }}
      }} else {{
        #pragma unroll
        for (int k = 0; k < 16; k++) dst[k] = hz;
      }}
    }}
    __syncthreads();

    int nb = blk + 1;
    if (nb < NB) {{
      xv0_n = (xr0 >= 0) ? x_u4[(unsigned long long)xr0 * ROW_XU4 + nb * 8 + kc8] : make_uint4(0u, 0u, 0u, 0u);
      xv1_n = (xr1 >= 0) ? x_u4[(unsigned long long)xr1 * ROW_XU4 + nb * 8 + kc8] : make_uint4(0u, 0u, 0u, 0u);
      if (warp < 8 && og < HG) {{
        q4_n = w_q[q_base + nb * 64 + is_up * 32 + lane];
        sc_n = (w_sc[s_base + nb * 32 + is_up * 16 + r16] >> (half_s * 16)) & 0xFFFFu;
      }}
    }}

    #pragma unroll
    for (int ks = 0; ks < 4; ks++) {{
      unsigned int a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
      ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, &sh_x[wm * 32 + (lane & 15)][ks * 16 + ((lane >> 4) * 8)]);
      ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, &sh_x[wm * 32 + 16 + (lane & 15)][ks * 16 + ((lane >> 4) * 8)]);
      #pragma unroll
      for (int ni = 0; ni < 2; ni++) {{
        unsigned int bg0, bg1, bu0, bu1;
        ldmatrix_x2(bg0, bg1, &sh_w[wn * 16 + ni * 8 + (lane & 7)][ks * 16 + (((lane >> 3) & 1) * 8)]);
        ldmatrix_x2(bu0, bu1, &sh_w[64 + wn * 16 + ni * 8 + (lane & 7)][ks * 16 + (((lane >> 3) & 1) * 8)]);
        tc_mma_m16n8k16_f16(dg[0][ni], a0_0, a1_0, a2_0, a3_0, bg0, bg1);
        tc_mma_m16n8k16_f16(dg[1][ni], a0_1, a1_1, a2_1, a3_1, bg0, bg1);
        tc_mma_m16n8k16_f16(du[0][ni], a0_0, a1_0, a2_0, a3_0, bu0, bu1);
        tc_mma_m16n8k16_f16(du[1][ni], a0_1, a1_1, a2_1, a3_1, bu0, bu1);
      }}
    }}
    if (nb < NB) __syncthreads();
  }}

  float esc = {scale_load};
  auto situ_fn = [&](float g, float u) -> float {{
    float sig = 1.0f / (1.0f + expf(-g));
    return tanhf(g * {ib_g}f) * {bg_s}f * sig * tanhf(u * {ib_u}f) * {bu_s}f;
  }};
  #pragma unroll
  for (int mi = 0; mi < 2; mi++) {{
    int lm0 = wm * 32 + mi * 16 + gq;
    int lm1 = lm0 + 8;
    int tok0 = sh_slot[lm0];
    int tok1 = sh_slot[lm1];
    #pragma unroll
    for (int ni = 0; ni < 2; ni++) {{
      int col = g_blk * 16 + wn * 16 + ni * 8 + 2 * lt;
      if (tok0 >= 0) {{
        unsigned long long dst = (unsigned long long)tok0 * H;
        if constexpr (OUT_F16 == 1) {{
          if (col < H) {{
            float v0 = situ_fn(dg[mi][ni][0] * esc, du[mi][ni][0] * esc);
            float v1 = situ_fn(dg[mi][ni][1] * esc, du[mi][ni][1] * esc);
            *reinterpret_cast<__half2*>(&out[dst + col]) = __floats2half2_rn(clamp_f16(v0), clamp_f16(v1));
          }}
        }} else {{
          if (col < H)     out[dst + col]     = situ_fn(dg[mi][ni][0] * esc, du[mi][ni][0] * esc);
          if (col + 1 < H) out[dst + col + 1] = situ_fn(dg[mi][ni][1] * esc, du[mi][ni][1] * esc);
        }}
      }}
      if (tok1 >= 0) {{
        unsigned long long dst = (unsigned long long)tok1 * H;
        if constexpr (OUT_F16 == 1) {{
          if (col < H) {{
            float v0 = situ_fn(dg[mi][ni][2] * esc, du[mi][ni][2] * esc);
            float v1 = situ_fn(dg[mi][ni][3] * esc, du[mi][ni][3] * esc);
            *reinterpret_cast<__half2*>(&out[dst + col]) = __floats2half2_rn(clamp_f16(v0), clamp_f16(v1));
          }}
        }} else {{
          if (col < H)     out[dst + col]     = situ_fn(dg[mi][ni][2] * esc, du[mi][ni][2] * esc);
          if (col + 1 < H) out[dst + col + 1] = situ_fn(dg[mi][ni][3] * esc, du[mi][ni][3] * esc);
        }}
      }}
    }}
  }}
}}
"""

_MOE_NVFP4_TC_SOA_PLAIN_BODY = """
extern "C" __global__ void __launch_bounds__({threads}) {name}(
    float* __restrict__ out,
    const uint4* __restrict__ w_q,
    const unsigned int* __restrict__ w_sc,
    const uint4* __restrict__ x_u4,
    const int* __restrict__ sorted_slots,
    const int* __restrict__ tile_meta,
    const int* __restrict__ tile_count{scale_param}{probs_param}) {{
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int NB = I / 64;
  constexpr int ROW_XU4 = I / 8;
  constexpr int OG = O / 16;
  constexpr int X_SHARE = {x_share};
  constexpr int TILE_M = {tile_m};
  constexpr int HALF_M = TILE_M / 2;
  constexpr int FUSE_PROBS = {fuse_probs};
  constexpr int K_PER_TOK = {k_per_tok};
  constexpr float D_MUL = {d_mul}f;

  int tile_id = blockIdx.y;
  if (tile_id >= tile_count[0]) return;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int wm = warp >> 2;  // 0..1 (TILE_M=64) or 0..2 (TILE_M=96)
  int wn = warp & 3;   // 0..3 (32 N-cols per warp -> 128 cols/CTA)
  int gq = lane >> 2;
  int lt = lane & 3;

  int eid = tile_meta[tile_id * 3 + 0];
  int start = tile_meta[tile_id * 3 + 1];
  int cnt = tile_meta[tile_id * 3 + 2];

  __shared__ int sh_slot[TILE_M];
  __shared__ int sh_xrow[TILE_M];
  __shared__ float sh_prob[TILE_M];
  __shared__ __align__(16) __half sh_x[TILE_M][72];
  __shared__ __align__(16) __half sh_w[128][72];
  if (tid < TILE_M) {{
    if (tid < cnt) {{
      int sl = sorted_slots[start + tid];
      sh_slot[tid] = sl;
      sh_xrow[tid] = (X_SHARE == 1) ? sl : (sl / X_SHARE);
      sh_prob[tid] = {prob_load};
    }} else {{
      sh_slot[tid] = -1;
      sh_xrow[tid] = -1;
      sh_prob[tid] = 0.0f;
    }}
  }}
  __syncthreads();

  float d[2][4][4];
  #pragma unroll
  for (int mi = 0; mi < 2; mi++)
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) d[mi][ni][0] = d[mi][ni][1] = d[mi][ni][2] = d[mi][ni][3] = 0.0f;

  int mr0 = tid >> 3;
  int mr1 = mr0 + HALF_M;
  int kc8 = tid & 7;
  int xr0 = sh_xrow[mr0];
  int xr1 = sh_xrow[mr1];
  int g_blk = blockIdx.x * 8;
  int og = g_blk + warp;
  int r16 = lane >> 1;
  int half_s = lane & 1;
  unsigned long long q_base = ((unsigned long long)eid * OG + og) * NB * 32ULL;
  unsigned long long s_base = ((unsigned long long)eid * OG + og) * NB * 16ULL;
  __half2 hz = __floats2half2_rn(0.0f, 0.0f);

  uint4 xv0_n = (xr0 >= 0) ? x_u4[(unsigned long long)xr0 * ROW_XU4 + kc8] : make_uint4(0u, 0u, 0u, 0u);
  uint4 xv1_n = (xr1 >= 0) ? x_u4[(unsigned long long)xr1 * ROW_XU4 + kc8] : make_uint4(0u, 0u, 0u, 0u);
  uint4 q4_n = (warp < 8 && og < OG) ? w_q[q_base + lane] : make_uint4(0u, 0u, 0u, 0u);
  unsigned int sc_n = (warp < 8 && og < OG) ? ((w_sc[s_base + r16] >> (half_s * 16)) & 0xFFFFu) : 0u;

  for (int blk = 0; blk < NB; blk++) {{
    *reinterpret_cast<uint4*>(&sh_x[mr0][kc8 * 8]) = xv0_n;
    *reinterpret_cast<uint4*>(&sh_x[mr1][kc8 * 8]) = xv1_n;
    if (warp < 8) {{
      __half2* dst = reinterpret_cast<__half2*>(&sh_w[warp * 16 + r16][half_s * 32]);
      if (og < OG) {{
        unsigned int qa[4] = {{q4_n.x, q4_n.y, q4_n.z, q4_n.w}};
        #pragma unroll
        for (int s = 0; s < 2; s++) {{
          __half2 sc2 = __float2half2_rn(decode_e4m3((sc_n >> (s * 8)) & 0xFFu) * D_MUL);
          #pragma unroll
          for (int j = 0; j < 2; j++) {{
            unsigned int w32 = qa[s * 2 + j];
            #pragma unroll
            for (int b = 0; b < 4; b++) {{
              dst[s * 8 + j * 4 + b] = __hmul2(fp4x2_to_h2((w32 >> (b * 8)) & 0xFFu), sc2);
            }}
          }}
        }}
      }} else {{
        #pragma unroll
        for (int k = 0; k < 16; k++) dst[k] = hz;
      }}
    }}
    __syncthreads();

    int nb = blk + 1;
    if (nb < NB) {{
      xv0_n = (xr0 >= 0) ? x_u4[(unsigned long long)xr0 * ROW_XU4 + nb * 8 + kc8] : make_uint4(0u, 0u, 0u, 0u);
      xv1_n = (xr1 >= 0) ? x_u4[(unsigned long long)xr1 * ROW_XU4 + nb * 8 + kc8] : make_uint4(0u, 0u, 0u, 0u);
      if (warp < 8 && og < OG) {{
        q4_n = w_q[q_base + nb * 32 + lane];
        sc_n = (w_sc[s_base + nb * 16 + r16] >> (half_s * 16)) & 0xFFFFu;
      }}
    }}

    #pragma unroll
    for (int ks = 0; ks < 4; ks++) {{
      unsigned int a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
      ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, &sh_x[wm * 32 + (lane & 15)][ks * 16 + ((lane >> 4) * 8)]);
      ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, &sh_x[wm * 32 + 16 + (lane & 15)][ks * 16 + ((lane >> 4) * 8)]);
      #pragma unroll
      for (int ni = 0; ni < 4; ni++) {{
        unsigned int b0, b1;
        ldmatrix_x2(b0, b1, &sh_w[wn * 32 + ni * 8 + (lane & 7)][ks * 16 + (((lane >> 3) & 1) * 8)]);
        tc_mma_m16n8k16_f16(d[0][ni], a0_0, a1_0, a2_0, a3_0, b0, b1);
        tc_mma_m16n8k16_f16(d[1][ni], a0_1, a1_1, a2_1, a3_1, b0, b1);
      }}
    }}
    if (nb < NB) __syncthreads();
  }}

  float esc = {scale_load};
  #pragma unroll
  for (int mi = 0; mi < 2; mi++) {{
    int lm0 = wm * 32 + mi * 16 + gq;
    int lm1 = lm0 + 8;
    int tok0 = sh_slot[lm0];
    int tok1 = sh_slot[lm1];
    float p0 = sh_prob[lm0];
    float p1 = sh_prob[lm1];
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) {{
      int col = g_blk * 16 + wn * 32 + ni * 8 + 2 * lt;
      if (tok0 >= 0) {{
        if constexpr (FUSE_PROBS == 1) {{
          unsigned long long dst = (unsigned long long)(tok0 / K_PER_TOK) * O;
          float sc0 = esc * p0;
          if (col < O)     atomicAdd(&out[dst + col],     d[mi][ni][0] * sc0);
          if (col + 1 < O) atomicAdd(&out[dst + col + 1], d[mi][ni][1] * sc0);
        }} else {{
          unsigned long long dst = (unsigned long long)tok0 * O;
          if (col < O)     out[dst + col]     = d[mi][ni][0] * esc;
          if (col + 1 < O) out[dst + col + 1] = d[mi][ni][1] * esc;
        }}
      }}
      if (tok1 >= 0) {{
        if constexpr (FUSE_PROBS == 1) {{
          unsigned long long dst = (unsigned long long)(tok1 / K_PER_TOK) * O;
          float sc1 = esc * p1;
          if (col < O)     atomicAdd(&out[dst + col],     d[mi][ni][2] * sc1);
          if (col + 1 < O) atomicAdd(&out[dst + col + 1], d[mi][ni][3] * sc1);
        }} else {{
          unsigned long long dst = (unsigned long long)tok1 * O;
          if (col < O)     out[dst + col]     = d[mi][ni][2] * esc;
          if (col + 1 < O) out[dst + col + 1] = d[mi][ni][3] * esc;
        }}
      }}
    }}
  }}
}}
"""

_MOE_NVFP4_TC_SOA_TM16_SITU_BODY = """
extern "C" __global__ void __launch_bounds__({threads}, 2) {name}(
    {out_ct}* __restrict__ out,
    const uint4* __restrict__ w_q,
    const unsigned int* __restrict__ w_sc,
    const uint4* __restrict__ x_u4,
    const int* __restrict__ sorted_slots,
    const int* __restrict__ tile_meta,
    const int* __restrict__ tile_count{scale_param}) {{
  constexpr int H = {h_out};
  constexpr int I = {I};
  constexpr int NB = I / 64;
  constexpr int ROW_XU4 = I / 8;
  constexpr int HG = H / 16;
  constexpr int X_SHARE = {x_share};
  constexpr int OUT_F16 = {out_f16};
  constexpr float D_MUL = {d_mul}f;

  int tile_id = blockIdx.y;
  if (tile_id >= tile_count[0]) return;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int gq = lane >> 2;
  int lt = lane & 3;

  int eid = tile_meta[tile_id * 3 + 0];
  int start = tile_meta[tile_id * 3 + 1];
  int cnt = tile_meta[tile_id * 3 + 2];

  __shared__ int sh_slot[16];
  __shared__ int sh_xrow[16];
  __shared__ __align__(16) __half sh_x[16][72];
  __shared__ __align__(16) __half sh_w[128][72];
  if (tid < 16) {{
    if (tid < cnt) {{
      int sl = sorted_slots[start + tid];
      sh_slot[tid] = sl;
      sh_xrow[tid] = (X_SHARE == 1) ? sl : (sl / X_SHARE);
    }} else {{
      sh_slot[tid] = -1;
      sh_xrow[tid] = -1;
    }}
  }}
  __syncthreads();

  float dg[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
  float du[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};

  int mr = tid >> 3;
  int kc8 = tid & 7;
  int xr = (tid < 128) ? sh_xrow[mr] : -1;
  int g_blk = blockIdx.x * 4;
  int w_grp = warp >> 1;
  int is_up = warp & 1;
  int r16 = lane >> 1;
  int half_s = lane & 1;
  int og = g_blk + w_grp;
  unsigned long long q_base = ((unsigned long long)eid * HG + og) * NB * 64ULL;
  unsigned long long s_base = ((unsigned long long)eid * HG + og) * NB * 32ULL;
  __half2 hz = __floats2half2_rn(0.0f, 0.0f);

  uint4 xv_n = (xr >= 0) ? x_u4[(unsigned long long)xr * ROW_XU4 + kc8] : make_uint4(0u, 0u, 0u, 0u);
  uint4 q4_n = (og < HG) ? w_q[q_base + is_up * 32 + lane] : make_uint4(0u, 0u, 0u, 0u);
  unsigned int sc_n = (og < HG) ? ((w_sc[s_base + is_up * 16 + r16] >> (half_s * 16)) & 0xFFFFu) : 0u;

  for (int blk = 0; blk < NB; blk++) {{
    if (tid < 128) *reinterpret_cast<uint4*>(&sh_x[mr][kc8 * 8]) = xv_n;
    {{
      __half2* dst = reinterpret_cast<__half2*>(&sh_w[is_up * 64 + w_grp * 16 + r16][half_s * 32]);
      if (og < HG) {{
        unsigned int qa[4] = {{q4_n.x, q4_n.y, q4_n.z, q4_n.w}};
        #pragma unroll
        for (int s = 0; s < 2; s++) {{
          __half2 sc2 = __float2half2_rn(decode_e4m3((sc_n >> (s * 8)) & 0xFFu) * D_MUL);
          #pragma unroll
          for (int j = 0; j < 2; j++) {{
            unsigned int w32 = qa[s * 2 + j];
            #pragma unroll
            for (int b = 0; b < 4; b++) {{
              dst[s * 8 + j * 4 + b] = __hmul2(fp4x2_to_h2((w32 >> (b * 8)) & 0xFFu), sc2);
            }}
          }}
        }}
      }} else {{
        #pragma unroll
        for (int k = 0; k < 16; k++) dst[k] = hz;
      }}
    }}
    __syncthreads();

    int nb = blk + 1;
    if (nb < NB) {{
      if (xr >= 0) xv_n = x_u4[(unsigned long long)xr * ROW_XU4 + nb * 8 + kc8];
      if (og < HG) {{
        q4_n = w_q[q_base + nb * 64 + is_up * 32 + lane];
        sc_n = (w_sc[s_base + nb * 32 + is_up * 16 + r16] >> (half_s * 16)) & 0xFFFFu;
      }}
    }}

    #pragma unroll
    for (int ks = 0; ks < 4; ks++) {{
      unsigned int a0, a1, a2, a3, bg0, bg1, bu0, bu1;
      ldmatrix_x4(a0, a1, a2, a3, &sh_x[lane & 15][ks * 16 + ((lane >> 4) * 8)]);
      ldmatrix_x2(bg0, bg1, &sh_w[warp * 8 + (lane & 7)][ks * 16 + (((lane >> 3) & 1) * 8)]);
      ldmatrix_x2(bu0, bu1, &sh_w[64 + warp * 8 + (lane & 7)][ks * 16 + (((lane >> 3) & 1) * 8)]);
      tc_mma_m16n8k16_f16(dg, a0, a1, a2, a3, bg0, bg1);
      tc_mma_m16n8k16_f16(du, a0, a1, a2, a3, bu0, bu1);
    }}
    if (nb < NB) __syncthreads();
  }}

  float esc = {scale_load};
  auto situ_fn = [&](float g, float u) -> float {{
    float sig = 1.0f / (1.0f + expf(-g));
    return tanhf(g * {ib_g}f) * {bg_s}f * sig * tanhf(u * {ib_u}f) * {bu_s}f;
  }};
  int tok0 = sh_slot[gq];
  int tok1 = sh_slot[gq + 8];
  int col = g_blk * 16 + warp * 8 + 2 * lt;
  if (tok0 >= 0) {{
    unsigned long long dst = (unsigned long long)tok0 * H;
    if constexpr (OUT_F16 == 1) {{
      if (col < H) {{
        float v0 = situ_fn(dg[0] * esc, du[0] * esc);
        float v1 = situ_fn(dg[1] * esc, du[1] * esc);
        *reinterpret_cast<__half2*>(&out[dst + col]) = __floats2half2_rn(clamp_f16(v0), clamp_f16(v1));
      }}
    }} else {{
      if (col < H)     out[dst + col]     = situ_fn(dg[0] * esc, du[0] * esc);
      if (col + 1 < H) out[dst + col + 1] = situ_fn(dg[1] * esc, du[1] * esc);
    }}
  }}
  if (tok1 >= 0) {{
    unsigned long long dst = (unsigned long long)tok1 * H;
    if constexpr (OUT_F16 == 1) {{
      if (col < H) {{
        float v0 = situ_fn(dg[2] * esc, du[2] * esc);
        float v1 = situ_fn(dg[3] * esc, du[3] * esc);
        *reinterpret_cast<__half2*>(&out[dst + col]) = __floats2half2_rn(clamp_f16(v0), clamp_f16(v1));
      }}
    }} else {{
      if (col < H)     out[dst + col]     = situ_fn(dg[2] * esc, du[2] * esc);
      if (col + 1 < H) out[dst + col + 1] = situ_fn(dg[3] * esc, du[3] * esc);
    }}
  }}
}}
"""

_MOE_NVFP4_TC_SOA_TM16_PLAIN_BODY = """
extern "C" __global__ void __launch_bounds__({threads}, 2) {name}(
    float* __restrict__ out,
    const uint4* __restrict__ w_q,
    const unsigned int* __restrict__ w_sc,
    const uint4* __restrict__ x_u4,
    const int* __restrict__ sorted_slots,
    const int* __restrict__ tile_meta,
    const int* __restrict__ tile_count{scale_param}{probs_param}) {{
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int NB = I / 64;
  constexpr int ROW_XU4 = I / 8;
  constexpr int OG = O / 16;
  constexpr int X_SHARE = {x_share};
  constexpr int FUSE_PROBS = {fuse_probs};
  constexpr int K_PER_TOK = {k_per_tok};
  constexpr float D_MUL = {d_mul}f;

  int tile_id = blockIdx.y;
  if (tile_id >= tile_count[0]) return;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int gq = lane >> 2;
  int lt = lane & 3;

  int eid = tile_meta[tile_id * 3 + 0];
  int start = tile_meta[tile_id * 3 + 1];
  int cnt = tile_meta[tile_id * 3 + 2];

  __shared__ int sh_slot[16];
  __shared__ int sh_xrow[16];
  __shared__ float sh_prob[16];
  __shared__ __align__(16) __half sh_x[16][72];
  __shared__ __align__(16) __half sh_w[128][72];
  if (tid < 16) {{
    if (tid < cnt) {{
      int sl = sorted_slots[start + tid];
      sh_slot[tid] = sl;
      sh_xrow[tid] = (X_SHARE == 1) ? sl : (sl / X_SHARE);
      sh_prob[tid] = {prob_load};
    }} else {{
      sh_slot[tid] = -1;
      sh_xrow[tid] = -1;
      sh_prob[tid] = 0.0f;
    }}
  }}
  __syncthreads();

  float d[2][4];
  #pragma unroll
  for (int ni = 0; ni < 2; ni++) d[ni][0] = d[ni][1] = d[ni][2] = d[ni][3] = 0.0f;

  int mr = tid >> 3;
  int kc8 = tid & 7;
  int xr = (tid < 128) ? sh_xrow[mr] : -1;
  int g_blk = blockIdx.x * 8;
  int og = g_blk + warp;
  int r16 = lane >> 1;
  int half_s = lane & 1;
  unsigned long long q_base = ((unsigned long long)eid * OG + og) * NB * 32ULL;
  unsigned long long s_base = ((unsigned long long)eid * OG + og) * NB * 16ULL;
  __half2 hz = __floats2half2_rn(0.0f, 0.0f);

  uint4 xv_n = (xr >= 0) ? x_u4[(unsigned long long)xr * ROW_XU4 + kc8] : make_uint4(0u, 0u, 0u, 0u);
  uint4 q4_n = (og < OG) ? w_q[q_base + lane] : make_uint4(0u, 0u, 0u, 0u);
  unsigned int sc_n = (og < OG) ? ((w_sc[s_base + r16] >> (half_s * 16)) & 0xFFFFu) : 0u;

  for (int blk = 0; blk < NB; blk++) {{
    if (tid < 128) *reinterpret_cast<uint4*>(&sh_x[mr][kc8 * 8]) = xv_n;
    {{
      __half2* dst = reinterpret_cast<__half2*>(&sh_w[warp * 16 + r16][half_s * 32]);
      if (og < OG) {{
        unsigned int qa[4] = {{q4_n.x, q4_n.y, q4_n.z, q4_n.w}};
        #pragma unroll
        for (int s = 0; s < 2; s++) {{
          __half2 sc2 = __float2half2_rn(decode_e4m3((sc_n >> (s * 8)) & 0xFFu) * D_MUL);
          #pragma unroll
          for (int j = 0; j < 2; j++) {{
            unsigned int w32 = qa[s * 2 + j];
            #pragma unroll
            for (int b = 0; b < 4; b++) {{
              dst[s * 8 + j * 4 + b] = __hmul2(fp4x2_to_h2((w32 >> (b * 8)) & 0xFFu), sc2);
            }}
          }}
        }}
      }} else {{
        #pragma unroll
        for (int k = 0; k < 16; k++) dst[k] = hz;
      }}
    }}
    __syncthreads();

    int nb = blk + 1;
    if (nb < NB) {{
      if (xr >= 0) xv_n = x_u4[(unsigned long long)xr * ROW_XU4 + nb * 8 + kc8];
      if (og < OG) {{
        q4_n = w_q[q_base + nb * 32 + lane];
        sc_n = (w_sc[s_base + nb * 16 + r16] >> (half_s * 16)) & 0xFFFFu;
      }}
    }}

    #pragma unroll
    for (int ks = 0; ks < 4; ks++) {{
      unsigned int a0, a1, a2, a3;
      ldmatrix_x4(a0, a1, a2, a3, &sh_x[lane & 15][ks * 16 + ((lane >> 4) * 8)]);
      #pragma unroll
      for (int ni = 0; ni < 2; ni++) {{
        unsigned int b0, b1;
        ldmatrix_x2(b0, b1, &sh_w[warp * 16 + ni * 8 + (lane & 7)][ks * 16 + (((lane >> 3) & 1) * 8)]);
        tc_mma_m16n8k16_f16(d[ni], a0, a1, a2, a3, b0, b1);
      }}
    }}
    if (nb < NB) __syncthreads();
  }}

  float esc = {scale_load};
  int tok0 = sh_slot[gq];
  int tok1 = sh_slot[gq + 8];
  float p0 = sh_prob[gq];
  float p1 = sh_prob[gq + 8];
  #pragma unroll
  for (int ni = 0; ni < 2; ni++) {{
    int col = g_blk * 16 + warp * 16 + ni * 8 + 2 * lt;
    if (tok0 >= 0) {{
      if constexpr (FUSE_PROBS == 1) {{
        unsigned long long dst = (unsigned long long)(tok0 / K_PER_TOK) * O;
        float sc0 = esc * p0;
        if (col < O)     atomicAdd(&out[dst + col],     d[ni][0] * sc0);
        if (col + 1 < O) atomicAdd(&out[dst + col + 1], d[ni][1] * sc0);
      }} else {{
        unsigned long long dst = (unsigned long long)tok0 * O;
        if (col < O)     out[dst + col]     = d[ni][0] * esc;
        if (col + 1 < O) out[dst + col + 1] = d[ni][1] * esc;
      }}
    }}
    if (tok1 >= 0) {{
      if constexpr (FUSE_PROBS == 1) {{
        unsigned long long dst = (unsigned long long)(tok1 / K_PER_TOK) * O;
        float sc1 = esc * p1;
        if (col < O)     atomicAdd(&out[dst + col],     d[ni][2] * sc1);
        if (col + 1 < O) atomicAdd(&out[dst + col + 1], d[ni][3] * sc1);
      }} else {{
        unsigned long long dst = (unsigned long long)tok1 * O;
        if (col < O)     out[dst + col]     = d[ni][2] * esc;
        if (col + 1 < O) out[dst + col + 1] = d[ni][3] * esc;
      }}
    }}
  }}
}}
"""

_MOE_NVFP4_MXFP8_SOA_SITU_BODY = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    {out_ct}* __restrict__ out,
    const uint4* __restrict__ w_q,
    const unsigned int* __restrict__ w_sc,
    const uint4* __restrict__ x_q_u4,
    const unsigned short* __restrict__ x_sc_u16,
    const int* __restrict__ sorted_slots,
    const int* __restrict__ tile_meta,
    const int* __restrict__ tile_count{scale_param}) {{
  constexpr int H = {h_out};
  constexpr int I = {I};
  constexpr int NB = I / 64;
  constexpr int ROW_XQU4 = I / 16;
  constexpr int HG = H / 16;
  constexpr int X_SHARE = {x_share};
  constexpr int OUT_F16 = {out_f16};
  constexpr float D_MUL = {d_mul}f;

  int tile_id = blockIdx.y;
  if (tile_id >= tile_count[0]) return;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int wm = warp >> 2;
  int wn = warp & 3;
  int gq = lane >> 2;
  int lt = lane & 3;

  int eid = tile_meta[tile_id * 3 + 0];
  int start = tile_meta[tile_id * 3 + 1];
  int cnt = tile_meta[tile_id * 3 + 2];

  __shared__ int sh_slot[64];
  __shared__ int sh_xrow[64];
  __shared__ __align__(16) unsigned char sh_x[64][80];
  __shared__ __align__(16) unsigned char sh_xsc[64][4];
  __shared__ __align__(16) unsigned char sh_w[128][80];
  __shared__ __align__(16) unsigned char sh_wsc[128][4];
  if (tid < 64) {{
    if (tid < cnt) {{
      int sl = sorted_slots[start + tid];
      sh_slot[tid] = sl;
      sh_xrow[tid] = (X_SHARE == 1) ? sl : (sl / X_SHARE);
    }} else {{
      sh_slot[tid] = -1;
      sh_xrow[tid] = -1;
    }}
  }}
  __syncthreads();

  float dg[2][2][4], du[2][2][4];
  #pragma unroll
  for (int mi = 0; mi < 2; mi++)
    #pragma unroll
    for (int ni = 0; ni < 2; ni++) {{
      dg[mi][ni][0] = dg[mi][ni][1] = dg[mi][ni][2] = dg[mi][ni][3] = 0.0f;
      du[mi][ni][0] = du[mi][ni][1] = du[mi][ni][2] = du[mi][ni][3] = 0.0f;
    }}

  int xm = tid >> 2;
  int xk4 = tid & 3;
  int xr = sh_xrow[xm];
  int g_blk = blockIdx.x * 4;
  int w_grp = warp >> 1;
  int is_up = warp & 1;
  int r16 = lane >> 1;
  int half_s = lane & 1;
  int og = g_blk + w_grp;
  int w_row = is_up * 64 + w_grp * 16 + r16;
  unsigned long long q_base = ((unsigned long long)eid * HG + og) * NB * 64ULL;
  unsigned long long s_base = ((unsigned long long)eid * HG + og) * NB * 32ULL;

  uint4 xv_n = (xr >= 0) ? x_q_u4[(unsigned long long)xr * ROW_XQU4 + xk4] : make_uint4(0u, 0u, 0u, 0u);
  unsigned short xsc_n = (xk4 == 0 && xr >= 0) ? x_sc_u16[(unsigned long long)xr * NB] : 0x7F7Fu;
  uint4 q4_n = (og < HG) ? w_q[q_base + is_up * 32 + lane] : make_uint4(0u, 0u, 0u, 0u);
  unsigned int sc_n = (og < HG) ? ((w_sc[s_base + is_up * 16 + r16] >> (half_s * 16)) & 0xFFFFu) : 0u;

  for (int blk = 0; blk < NB; blk++) {{
    *reinterpret_cast<uint4*>(&sh_x[xm][xk4 * 16]) = xv_n;
    if (xk4 == 0) {{
      sh_xsc[xm][0] = static_cast<unsigned char>(xsc_n & 0xFFu);
      sh_xsc[xm][1] = static_cast<unsigned char>(xsc_n >> 8);
    }}
    if (og < HG) {{
      float s0 = decode_e4m3(sc_n & 0xFFu) * D_MUL;
      float s1 = decode_e4m3((sc_n >> 8) & 0xFFu) * D_MUL;
      float smax = fmaxf(s0, s1);
      float s_req = smax * (6.0f / 448.0f);
      unsigned int ue_b;
      if (s_req <= 0.0f) {{
        ue_b = 127u;
      }} else {{
        unsigned int u = __float_as_uint(s_req);
        ue_b = ((u >> 23) & 0xFFu) + (((u & 0x7FFFFFu) != 0u) ? 1u : 0u);
        if (ue_b < 1u) ue_b = 1u;
        if (ue_b > 253u) ue_b = 253u;
      }}
      float inv_b = __uint_as_float((254u - ue_b) << 23);
      sh_wsc[w_row][half_s] = static_cast<unsigned char>(ue_b);
      unsigned int qa[4] = {{q4_n.x, q4_n.y, q4_n.z, q4_n.w}};
      __half2 sc_arr[2] = {{__float2half2_rn(s0 * inv_b), __float2half2_rn(s1 * inv_b)}};
      #pragma unroll
      for (int s = 0; s < 2; s++) {{
        __half2 sc2 = sc_arr[s];
        unsigned int out_w[4];
        #pragma unroll
        for (int j = 0; j < 2; j++) {{
          unsigned int w32 = qa[s * 2 + j];
          __half2 h0 = __hmul2(fp4x2_to_h2(w32 & 0xFFu), sc2);
          __half2 h1 = __hmul2(fp4x2_to_h2((w32 >> 8) & 0xFFu), sc2);
          __half2 h2 = __hmul2(fp4x2_to_h2((w32 >> 16) & 0xFFu), sc2);
          __half2 h3 = __hmul2(fp4x2_to_h2((w32 >> 24) & 0xFFu), sc2);
          unsigned short p0 = __nv_cvt_halfraw2_to_fp8x2(static_cast<__half2_raw>(h0), __NV_SATFINITE, __NV_E4M3);
          unsigned short p1 = __nv_cvt_halfraw2_to_fp8x2(static_cast<__half2_raw>(h1), __NV_SATFINITE, __NV_E4M3);
          unsigned short p2 = __nv_cvt_halfraw2_to_fp8x2(static_cast<__half2_raw>(h2), __NV_SATFINITE, __NV_E4M3);
          unsigned short p3 = __nv_cvt_halfraw2_to_fp8x2(static_cast<__half2_raw>(h3), __NV_SATFINITE, __NV_E4M3);
          out_w[j * 2 + 0] = (unsigned int)p0 | ((unsigned int)p1 << 16);
          out_w[j * 2 + 1] = (unsigned int)p2 | ((unsigned int)p3 << 16);
        }}
        *reinterpret_cast<uint4*>(&sh_w[w_row][half_s * 32 + s * 16]) = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
      }}
    }} else {{
      sh_wsc[w_row][half_s] = 127u;
      *reinterpret_cast<uint4*>(&sh_w[w_row][half_s * 32]) = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&sh_w[w_row][half_s * 32 + 16]) = make_uint4(0u, 0u, 0u, 0u);
    }}
    __syncthreads();

    int nb = blk + 1;
    if (nb < NB) {{
      if (xr >= 0) {{
        xv_n = x_q_u4[(unsigned long long)xr * ROW_XQU4 + nb * 4 + xk4];
        if (xk4 == 0) xsc_n = x_sc_u16[(unsigned long long)xr * NB + nb];
      }}
      if (og < HG) {{
        q4_n = w_q[q_base + nb * 64 + is_up * 32 + lane];
        sc_n = (w_sc[s_base + nb * 32 + is_up * 16 + r16] >> (half_s * 16)) & 0xFFFFu;
      }}
    }}

    int r0 = wm * 32;
    int r1 = r0 + 16;
    #pragma unroll
    for (int k32 = 0; k32 < 2; k32++) {{
      unsigned int a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
      mxfp8_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, &sh_x[r0 + (lane & 15)][k32 * 32 + ((lane >> 4) * 16)]);
      mxfp8_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, &sh_x[r1 + (lane & 15)][k32 * 32 + ((lane >> 4) * 16)]);
      unsigned int sfa0 = (lane & 1) ? sh_xsc[r0 + gq + 8][k32] : sh_xsc[r0 + gq][k32];
      unsigned int sfa1 = (lane & 1) ? sh_xsc[r1 + gq + 8][k32] : sh_xsc[r1 + gq][k32];
      #pragma unroll
      for (int ni = 0; ni < 2; ni++) {{
        unsigned int bg0, bg1, bu0, bu1;
        int ng = wn * 16 + ni * 8;
        int nu = 64 + ng;
        mxfp8_ldmatrix_x2(bg0, bg1, &sh_w[ng + (lane & 7)][k32 * 32 + (((lane >> 3) & 1) * 16)]);
        mxfp8_ldmatrix_x2(bu0, bu1, &sh_w[nu + (lane & 7)][k32 * 32 + (((lane >> 3) & 1) * 16)]);
        unsigned int sfbg = sh_wsc[ng + gq][k32];
        unsigned int sfbu = sh_wsc[nu + gq][k32];
        tc_mma_m16n8k32_mxfp8(dg[0][ni], a0_0, a1_0, a2_0, a3_0, bg0, bg1, sfa0, sfbg);
        tc_mma_m16n8k32_mxfp8(dg[1][ni], a0_1, a1_1, a2_1, a3_1, bg0, bg1, sfa1, sfbg);
        tc_mma_m16n8k32_mxfp8(du[0][ni], a0_0, a1_0, a2_0, a3_0, bu0, bu1, sfa0, sfbu);
        tc_mma_m16n8k32_mxfp8(du[1][ni], a0_1, a1_1, a2_1, a3_1, bu0, bu1, sfa1, sfbu);
      }}
    }}
    if (nb < NB) __syncthreads();
  }}

  float esc = {scale_load};
  auto situ_fn = [&](float g, float u) -> float {{
    float sig = 1.0f / (1.0f + expf(-g));
    return tanhf(g * {ib_g}f) * {bg_s}f * sig * tanhf(u * {ib_u}f) * {bu_s}f;
  }};
  #pragma unroll
  for (int mi = 0; mi < 2; mi++) {{
    int lm0 = wm * 32 + mi * 16 + gq;
    int lm1 = lm0 + 8;
    int tok0 = sh_slot[lm0];
    int tok1 = sh_slot[lm1];
    #pragma unroll
    for (int ni = 0; ni < 2; ni++) {{
      int col = g_blk * 16 + wn * 16 + ni * 8 + 2 * lt;
      if (tok0 >= 0) {{
        unsigned long long dst = (unsigned long long)tok0 * H;
        if constexpr (OUT_F16 == 1) {{
          if (col < H) {{
            float v0 = situ_fn(dg[mi][ni][0] * esc, du[mi][ni][0] * esc);
            float v1 = situ_fn(dg[mi][ni][1] * esc, du[mi][ni][1] * esc);
            *reinterpret_cast<__half2*>(&out[dst + col]) = __floats2half2_rn(mxfp8_clamp_f16(v0), mxfp8_clamp_f16(v1));
          }}
        }} else {{
          if (col < H)     out[dst + col]     = situ_fn(dg[mi][ni][0] * esc, du[mi][ni][0] * esc);
          if (col + 1 < H) out[dst + col + 1] = situ_fn(dg[mi][ni][1] * esc, du[mi][ni][1] * esc);
        }}
      }}
      if (tok1 >= 0) {{
        unsigned long long dst = (unsigned long long)tok1 * H;
        if constexpr (OUT_F16 == 1) {{
          if (col < H) {{
            float v0 = situ_fn(dg[mi][ni][2] * esc, du[mi][ni][2] * esc);
            float v1 = situ_fn(dg[mi][ni][3] * esc, du[mi][ni][3] * esc);
            *reinterpret_cast<__half2*>(&out[dst + col]) = __floats2half2_rn(mxfp8_clamp_f16(v0), mxfp8_clamp_f16(v1));
          }}
        }} else {{
          if (col < H)     out[dst + col]     = situ_fn(dg[mi][ni][2] * esc, du[mi][ni][2] * esc);
          if (col + 1 < H) out[dst + col + 1] = situ_fn(dg[mi][ni][3] * esc, du[mi][ni][3] * esc);
        }}
      }}
    }}
  }}
}}
"""

_MOE_NVFP4_MXFP8_SOA_PLAIN_BODY = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,
    const uint4* __restrict__ w_q,
    const unsigned int* __restrict__ w_sc,
    const uint4* __restrict__ x_q_u4,
    const unsigned short* __restrict__ x_sc_u16,
    const int* __restrict__ sorted_slots,
    const int* __restrict__ tile_meta,
    const int* __restrict__ tile_count{scale_param}{probs_param}) {{
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int NB = I / 64;
  constexpr int ROW_XQU4 = I / 16;
  constexpr int OG = O / 16;
  constexpr int X_SHARE = {x_share};
  constexpr int FUSE_PROBS = {fuse_probs};
  constexpr int K_PER_TOK = {k_per_tok};
  constexpr float D_MUL = {d_mul}f;

  int tile_id = blockIdx.y;
  if (tile_id >= tile_count[0]) return;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int wm = warp >> 2;
  int wn = warp & 3;
  int gq = lane >> 2;
  int lt = lane & 3;

  int eid = tile_meta[tile_id * 3 + 0];
  int start = tile_meta[tile_id * 3 + 1];
  int cnt = tile_meta[tile_id * 3 + 2];

  __shared__ int sh_slot[64];
  __shared__ int sh_xrow[64];
  __shared__ float sh_prob[64];
  __shared__ __align__(16) unsigned char sh_x[64][80];
  __shared__ __align__(16) unsigned char sh_xsc[64][4];
  __shared__ __align__(16) unsigned char sh_w[128][80];
  __shared__ __align__(16) unsigned char sh_wsc[128][4];
  if (tid < 64) {{
    if (tid < cnt) {{
      int sl = sorted_slots[start + tid];
      sh_slot[tid] = sl;
      sh_xrow[tid] = (X_SHARE == 1) ? sl : (sl / X_SHARE);
      sh_prob[tid] = {prob_load};
    }} else {{
      sh_slot[tid] = -1;
      sh_xrow[tid] = -1;
      sh_prob[tid] = 0.0f;
    }}
  }}
  __syncthreads();

  float d[2][4][4];
  #pragma unroll
  for (int mi = 0; mi < 2; mi++)
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) d[mi][ni][0] = d[mi][ni][1] = d[mi][ni][2] = d[mi][ni][3] = 0.0f;

  int xm = tid >> 2;
  int xk4 = tid & 3;
  int xr = sh_xrow[xm];
  int g_blk = blockIdx.x * 8;
  int og = g_blk + warp;
  int r16 = lane >> 1;
  int half_s = lane & 1;
  int w_row = warp * 16 + r16;
  unsigned long long q_base = ((unsigned long long)eid * OG + og) * NB * 32ULL;
  unsigned long long s_base = ((unsigned long long)eid * OG + og) * NB * 16ULL;

  uint4 xv_n = (xr >= 0) ? x_q_u4[(unsigned long long)xr * ROW_XQU4 + xk4] : make_uint4(0u, 0u, 0u, 0u);
  unsigned short xsc_n = (xk4 == 0 && xr >= 0) ? x_sc_u16[(unsigned long long)xr * NB] : 0x7F7Fu;
  uint4 q4_n = (og < OG) ? w_q[q_base + lane] : make_uint4(0u, 0u, 0u, 0u);
  unsigned int sc_n = (og < OG) ? ((w_sc[s_base + r16] >> (half_s * 16)) & 0xFFFFu) : 0u;

  for (int blk = 0; blk < NB; blk++) {{
    *reinterpret_cast<uint4*>(&sh_x[xm][xk4 * 16]) = xv_n;
    if (xk4 == 0) {{
      sh_xsc[xm][0] = static_cast<unsigned char>(xsc_n & 0xFFu);
      sh_xsc[xm][1] = static_cast<unsigned char>(xsc_n >> 8);
    }}
    if (og < OG) {{
      float s0 = decode_e4m3(sc_n & 0xFFu) * D_MUL;
      float s1 = decode_e4m3((sc_n >> 8) & 0xFFu) * D_MUL;
      float smax = fmaxf(s0, s1);
      float s_req = smax * (6.0f / 448.0f);
      unsigned int ue_b;
      if (s_req <= 0.0f) {{
        ue_b = 127u;
      }} else {{
        unsigned int u = __float_as_uint(s_req);
        ue_b = ((u >> 23) & 0xFFu) + (((u & 0x7FFFFFu) != 0u) ? 1u : 0u);
        if (ue_b < 1u) ue_b = 1u;
        if (ue_b > 253u) ue_b = 253u;
      }}
      float inv_b = __uint_as_float((254u - ue_b) << 23);
      sh_wsc[w_row][half_s] = static_cast<unsigned char>(ue_b);
      unsigned int qa[4] = {{q4_n.x, q4_n.y, q4_n.z, q4_n.w}};
      __half2 sc_arr[2] = {{__float2half2_rn(s0 * inv_b), __float2half2_rn(s1 * inv_b)}};
      #pragma unroll
      for (int s = 0; s < 2; s++) {{
        __half2 sc2 = sc_arr[s];
        unsigned int out_w[4];
        #pragma unroll
        for (int j = 0; j < 2; j++) {{
          unsigned int w32 = qa[s * 2 + j];
          __half2 h0 = __hmul2(fp4x2_to_h2(w32 & 0xFFu), sc2);
          __half2 h1 = __hmul2(fp4x2_to_h2((w32 >> 8) & 0xFFu), sc2);
          __half2 h2 = __hmul2(fp4x2_to_h2((w32 >> 16) & 0xFFu), sc2);
          __half2 h3 = __hmul2(fp4x2_to_h2((w32 >> 24) & 0xFFu), sc2);
          unsigned short p0 = __nv_cvt_halfraw2_to_fp8x2(static_cast<__half2_raw>(h0), __NV_SATFINITE, __NV_E4M3);
          unsigned short p1 = __nv_cvt_halfraw2_to_fp8x2(static_cast<__half2_raw>(h1), __NV_SATFINITE, __NV_E4M3);
          unsigned short p2 = __nv_cvt_halfraw2_to_fp8x2(static_cast<__half2_raw>(h2), __NV_SATFINITE, __NV_E4M3);
          unsigned short p3 = __nv_cvt_halfraw2_to_fp8x2(static_cast<__half2_raw>(h3), __NV_SATFINITE, __NV_E4M3);
          out_w[j * 2 + 0] = (unsigned int)p0 | ((unsigned int)p1 << 16);
          out_w[j * 2 + 1] = (unsigned int)p2 | ((unsigned int)p3 << 16);
        }}
        *reinterpret_cast<uint4*>(&sh_w[w_row][half_s * 32 + s * 16]) = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
      }}
    }} else {{
      sh_wsc[w_row][half_s] = 127u;
      *reinterpret_cast<uint4*>(&sh_w[w_row][half_s * 32]) = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&sh_w[w_row][half_s * 32 + 16]) = make_uint4(0u, 0u, 0u, 0u);
    }}
    __syncthreads();

    int nb = blk + 1;
    if (nb < NB) {{
      if (xr >= 0) {{
        xv_n = x_q_u4[(unsigned long long)xr * ROW_XQU4 + nb * 4 + xk4];
        if (xk4 == 0) xsc_n = x_sc_u16[(unsigned long long)xr * NB + nb];
      }}
      if (og < OG) {{
        q4_n = w_q[q_base + nb * 32 + lane];
        sc_n = (w_sc[s_base + nb * 16 + r16] >> (half_s * 16)) & 0xFFFFu;
      }}
    }}

    int r0 = wm * 32;
    int r1 = r0 + 16;
    #pragma unroll
    for (int k32 = 0; k32 < 2; k32++) {{
      unsigned int a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
      mxfp8_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, &sh_x[r0 + (lane & 15)][k32 * 32 + ((lane >> 4) * 16)]);
      mxfp8_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, &sh_x[r1 + (lane & 15)][k32 * 32 + ((lane >> 4) * 16)]);
      unsigned int sfa0 = (lane & 1) ? sh_xsc[r0 + gq + 8][k32] : sh_xsc[r0 + gq][k32];
      unsigned int sfa1 = (lane & 1) ? sh_xsc[r1 + gq + 8][k32] : sh_xsc[r1 + gq][k32];
      #pragma unroll
      for (int ni = 0; ni < 4; ni++) {{
        unsigned int b0, b1;
        int nb_col = wn * 32 + ni * 8;
        mxfp8_ldmatrix_x2(b0, b1, &sh_w[nb_col + (lane & 7)][k32 * 32 + (((lane >> 3) & 1) * 16)]);
        unsigned int sfb = sh_wsc[nb_col + gq][k32];
        tc_mma_m16n8k32_mxfp8(d[0][ni], a0_0, a1_0, a2_0, a3_0, b0, b1, sfa0, sfb);
        tc_mma_m16n8k32_mxfp8(d[1][ni], a0_1, a1_1, a2_1, a3_1, b0, b1, sfa1, sfb);
      }}
    }}
    if (nb < NB) __syncthreads();
  }}

  float esc = {scale_load};
  #pragma unroll
  for (int mi = 0; mi < 2; mi++) {{
    int lm0 = wm * 32 + mi * 16 + gq;
    int lm1 = lm0 + 8;
    int tok0 = sh_slot[lm0];
    int tok1 = sh_slot[lm1];
    float p0 = sh_prob[lm0];
    float p1 = sh_prob[lm1];
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) {{
      int col = g_blk * 16 + wn * 32 + ni * 8 + 2 * lt;
      if (tok0 >= 0) {{
        if constexpr (FUSE_PROBS == 1) {{
          unsigned long long dst = (unsigned long long)(tok0 / K_PER_TOK) * O;
          float sc0 = esc * p0;
          if (col < O)     atomicAdd(&out[dst + col],     d[mi][ni][0] * sc0);
          if (col + 1 < O) atomicAdd(&out[dst + col + 1], d[mi][ni][1] * sc0);
        }} else {{
          unsigned long long dst = (unsigned long long)tok0 * O;
          if (col < O)     out[dst + col]     = d[mi][ni][0] * esc;
          if (col + 1 < O) out[dst + col + 1] = d[mi][ni][1] * esc;
        }}
      }}
      if (tok1 >= 0) {{
        if constexpr (FUSE_PROBS == 1) {{
          unsigned long long dst = (unsigned long long)(tok1 / K_PER_TOK) * O;
          float sc1 = esc * p1;
          if (col < O)     atomicAdd(&out[dst + col],     d[mi][ni][2] * sc1);
          if (col + 1 < O) atomicAdd(&out[dst + col + 1], d[mi][ni][3] * sc1);
        }} else {{
          unsigned long long dst = (unsigned long long)tok1 * O;
          if (col < O)     out[dst + col]     = d[mi][ni][2] * esc;
          if (col + 1 < O) out[dst + col + 1] = d[mi][ni][3] * esc;
        }}
      }}
    }}
  }}
}}
"""

_MOE_NVFP4_FP4_SOA_SITU_BODY = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    {out_ct}* __restrict__ out,
    const uint4* __restrict__ w_q,
    const unsigned int* __restrict__ w_sc,
    const uint4* __restrict__ x_q_u4,
    const unsigned int* __restrict__ x_sc_u32,
    const int* __restrict__ sorted_slots,
    const int* __restrict__ tile_meta,
    const int* __restrict__ tile_count{scale_param}) {{
  constexpr int H = {h_out};
  constexpr int I = {I};
  constexpr int NB = I / 64;
  constexpr int ROW_XQU4 = I / 32;
  constexpr int HG = H / 16;
  constexpr int X_SHARE = {x_share};
  constexpr int OUT_F16 = {out_f16};
  constexpr int TILE_M = {tile_m};
  constexpr int X_LOAD_THREADS = TILE_M * 2;
  constexpr int N_REPS = (TILE_M == 128) ? 4 : 2;
  constexpr int WN_COLS = N_REPS * 8;

  int tile_id = blockIdx.y;
  if (tile_id >= tile_count[0]) return;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int wm = (TILE_M == 128) ? (warp >> 1) : (warp >> 2);
  int wn = (TILE_M == 128) ? (warp & 1) : (warp & 3);
  int gq = lane >> 2;
  int lt = lane & 3;

  int eid = tile_meta[tile_id * 3 + 0];
  int start = tile_meta[tile_id * 3 + 1];
  int cnt = tile_meta[tile_id * 3 + 2];

  __shared__ int sh_slot[TILE_M];
  __shared__ int sh_xrow[TILE_M];
  __shared__ __align__(16) unsigned char sh_x[TILE_M][48];
  __shared__ __align__(16) unsigned int sh_xsc[TILE_M];
  __shared__ __align__(16) unsigned char sh_w[128][48];
  __shared__ __align__(16) unsigned int sh_wsc[128];
  if (tid < TILE_M) {{
    if (tid < cnt) {{
      int sl = sorted_slots[start + tid];
      sh_slot[tid] = sl;
      sh_xrow[tid] = (X_SHARE == 1) ? sl : (sl / X_SHARE);
    }} else {{
      sh_slot[tid] = -1;
      sh_xrow[tid] = -1;
    }}
  }}
  __syncthreads();

  float dg[2][N_REPS][4], du[2][N_REPS][4];
  #pragma unroll
  for (int mi = 0; mi < 2; mi++)
    #pragma unroll
    for (int ni = 0; ni < N_REPS; ni++) {{
      dg[mi][ni][0] = dg[mi][ni][1] = dg[mi][ni][2] = dg[mi][ni][3] = 0.0f;
      du[mi][ni][0] = du[mi][ni][1] = du[mi][ni][2] = du[mi][ni][3] = 0.0f;
    }}

  int xr_i = tid >> 1;
  int xk2 = tid & 1;
  int xr = (tid < X_LOAD_THREADS) ? sh_xrow[xr_i] : -1;
  int g_blk = blockIdx.x * 4;
  int w_grp = warp >> 1;
  int is_up = warp & 1;
  int r16 = lane >> 1;
  int half_s = lane & 1;
  int og = g_blk + w_grp;
  int w_row = is_up * 64 + w_grp * 16 + r16;
  unsigned long long q_base = ((unsigned long long)eid * HG + og) * NB * 64ULL;
  unsigned long long s_base = ((unsigned long long)eid * HG + og) * NB * 32ULL;

  uint4 xv_n = (xr >= 0) ? x_q_u4[(unsigned long long)xr * ROW_XQU4 + xk2] : make_uint4(0u, 0u, 0u, 0u);
  unsigned int xsc_n = (tid < X_LOAD_THREADS && xk2 == 0 && xr >= 0) ? x_sc_u32[(unsigned long long)xr * NB] : 0u;
  uint4 q4_n = (og < HG) ? w_q[q_base + is_up * 32 + lane] : make_uint4(0u, 0u, 0u, 0u);
  unsigned int sc_n = (og < HG && half_s == 0) ? w_sc[s_base + is_up * 16 + r16] : 0u;
  bool warp_active = (wm * 32 < cnt);

  for (int blk = 0; blk < NB; blk++) {{
    if (tid < X_LOAD_THREADS) {{
      *reinterpret_cast<uint4*>(&sh_x[xr_i][xk2 * 16]) = xv_n;
      if (xk2 == 0) sh_xsc[xr_i] = xsc_n;
    }}
    *reinterpret_cast<uint4*>(&sh_w[w_row][half_s * 16]) = q4_n;
    if (half_s == 0) sh_wsc[w_row] = sc_n;
    __syncthreads();

    int nb = blk + 1;
    if (nb < NB) {{
      if (xr >= 0) {{
        xv_n = x_q_u4[(unsigned long long)xr * ROW_XQU4 + nb * 2 + xk2];
        if (xk2 == 0) xsc_n = x_sc_u32[(unsigned long long)xr * NB + nb];
      }}
      if (og < HG) {{
        q4_n = w_q[q_base + nb * 64 + is_up * 32 + lane];
        if (half_s == 0) sc_n = w_sc[s_base + nb * 32 + is_up * 16 + r16];
      }}
    }}

    if (warp_active) {{
      int r0 = wm * 32;
      int r1 = r0 + 16;
      unsigned int a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
      mxfp8_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, &sh_x[r0 + (lane & 15)][(lane >> 4) * 16]);
      mxfp8_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, &sh_x[r1 + (lane & 15)][(lane >> 4) * 16]);
      unsigned int sfa0 = (lane & 1) ? sh_xsc[r0 + gq + 8] : sh_xsc[r0 + gq];
      unsigned int sfa1 = (lane & 1) ? sh_xsc[r1 + gq + 8] : sh_xsc[r1 + gq];
      #pragma unroll
      for (int ni = 0; ni < N_REPS; ni++) {{
        unsigned int bg0, bg1, bu0, bu1;
        int ng = wn * WN_COLS + ni * 8;
        int nu = 64 + ng;
        mxfp8_ldmatrix_x2(bg0, bg1, &sh_w[ng + (lane & 7)][((lane >> 3) & 1) * 16]);
        mxfp8_ldmatrix_x2(bu0, bu1, &sh_w[nu + (lane & 7)][((lane >> 3) & 1) * 16]);
        unsigned int sfbg = sh_wsc[ng + gq];
        unsigned int sfbu = sh_wsc[nu + gq];
        tc_mma_m16n8k64_nvfp4(dg[0][ni], a0_0, a1_0, a2_0, a3_0, bg0, bg1, sfa0, sfbg);
        tc_mma_m16n8k64_nvfp4(dg[1][ni], a0_1, a1_1, a2_1, a3_1, bg0, bg1, sfa1, sfbg);
        tc_mma_m16n8k64_nvfp4(du[0][ni], a0_0, a1_0, a2_0, a3_0, bu0, bu1, sfa0, sfbu);
        tc_mma_m16n8k64_nvfp4(du[1][ni], a0_1, a1_1, a2_1, a3_1, bu0, bu1, sfa1, sfbu);
      }}
    }}
    if (nb < NB) __syncthreads();
  }}

  if (!warp_active) return;
  float esc = {scale_load};
  auto situ_fn = [&](float g, float u) -> float {{
    float sig = 1.0f / (1.0f + expf(-g));
    return tanhf(g * {ib_g}f) * {bg_s}f * sig * tanhf(u * {ib_u}f) * {bu_s}f;
  }};
  #pragma unroll
  for (int mi = 0; mi < 2; mi++) {{
    int lm0 = wm * 32 + mi * 16 + gq;
    int lm1 = lm0 + 8;
    int tok0 = sh_slot[lm0];
    int tok1 = sh_slot[lm1];
    #pragma unroll
    for (int ni = 0; ni < N_REPS; ni++) {{
      int col = g_blk * 16 + wn * WN_COLS + ni * 8 + 2 * lt;
      if (tok0 >= 0) {{
        unsigned long long dst = (unsigned long long)tok0 * H;
        if constexpr (OUT_F16 == 1) {{
          if (col < H) {{
            float v0 = situ_fn(dg[mi][ni][0] * esc, du[mi][ni][0] * esc);
            float v1 = situ_fn(dg[mi][ni][1] * esc, du[mi][ni][1] * esc);
            *reinterpret_cast<__half2*>(&out[dst + col]) = __floats2half2_rn(mxfp8_clamp_f16(v0), mxfp8_clamp_f16(v1));
          }}
        }} else {{
          if (col < H)     out[dst + col]     = situ_fn(dg[mi][ni][0] * esc, du[mi][ni][0] * esc);
          if (col + 1 < H) out[dst + col + 1] = situ_fn(dg[mi][ni][1] * esc, du[mi][ni][1] * esc);
        }}
      }}
      if (tok1 >= 0) {{
        unsigned long long dst = (unsigned long long)tok1 * H;
        if constexpr (OUT_F16 == 1) {{
          if (col < H) {{
            float v0 = situ_fn(dg[mi][ni][2] * esc, du[mi][ni][2] * esc);
            float v1 = situ_fn(dg[mi][ni][3] * esc, du[mi][ni][3] * esc);
            *reinterpret_cast<__half2*>(&out[dst + col]) = __floats2half2_rn(mxfp8_clamp_f16(v0), mxfp8_clamp_f16(v1));
          }}
        }} else {{
          if (col < H)     out[dst + col]     = situ_fn(dg[mi][ni][2] * esc, du[mi][ni][2] * esc);
          if (col + 1 < H) out[dst + col + 1] = situ_fn(dg[mi][ni][3] * esc, du[mi][ni][3] * esc);
        }}
      }}
    }}
  }}
}}
"""

_MOE_NVFP4_FP4_SOA_SITU_NVFP4_BODY = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    uint2* __restrict__ out_q8,
    unsigned char* __restrict__ out_sc,
    const uint4* __restrict__ w_q,
    const unsigned int* __restrict__ w_sc,
    const uint4* __restrict__ x_q_u4,
    const unsigned int* __restrict__ x_sc_u32,
    const int* __restrict__ sorted_slots,
    const int* __restrict__ tile_meta,
    const int* __restrict__ tile_count{scale_param}) {{
  constexpr int H = {h_out};
  constexpr int KB = H / 16;
  constexpr int I = {I};
  constexpr int NB = I / 64;
  constexpr int ROW_XQU4 = I / 32;
  constexpr int HG = H / 16;
  constexpr int X_SHARE = {x_share};
  constexpr int TILE_M = {tile_m};
  constexpr int RANK_ORDER = {rank_order};
  constexpr int X_LOAD_THREADS = TILE_M * 2;
  constexpr int N_REPS = (TILE_M == 128) ? 4 : 2;
  constexpr int WN_COLS = N_REPS * 8;

  int tile_id = blockIdx.y;
  if (tile_id >= tile_count[0]) return;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int wm = (TILE_M == 128) ? (warp >> 1) : (warp >> 2);
  int wn = (TILE_M == 128) ? (warp & 1) : (warp & 3);
  int gq = lane >> 2;
  int lt = lane & 3;

  int eid = tile_meta[tile_id * 3 + 0];
  int start = tile_meta[tile_id * 3 + 1];
  int cnt = tile_meta[tile_id * 3 + 2];

  __shared__ int sh_slot[TILE_M];
  __shared__ int sh_xrow[TILE_M];
  __shared__ __align__(16) unsigned char sh_x[TILE_M][48];
  __shared__ __align__(16) unsigned int sh_xsc[TILE_M];
  __shared__ __align__(16) unsigned char sh_w[128][48];
  __shared__ __align__(16) unsigned int sh_wsc[128];
  if (tid < TILE_M) {{
    if (tid < cnt) {{
      int sl = sorted_slots[start + tid];
      sh_slot[tid] = sl;
      sh_xrow[tid] = (X_SHARE == 1) ? sl : (sl / X_SHARE);
    }} else {{
      sh_slot[tid] = -1;
      sh_xrow[tid] = -1;
    }}
  }}
  __syncthreads();

  float dg[2][N_REPS][4], du[2][N_REPS][4];
  #pragma unroll
  for (int mi = 0; mi < 2; mi++)
    #pragma unroll
    for (int ni = 0; ni < N_REPS; ni++) {{
      dg[mi][ni][0] = dg[mi][ni][1] = dg[mi][ni][2] = dg[mi][ni][3] = 0.0f;
      du[mi][ni][0] = du[mi][ni][1] = du[mi][ni][2] = du[mi][ni][3] = 0.0f;
    }}

  int xr_i = tid >> 1;
  int xk2 = tid & 1;
  int xr = (tid < X_LOAD_THREADS) ? sh_xrow[xr_i] : -1;
  int g_blk = blockIdx.x * 4;
  int w_grp = warp >> 1;
  int is_up = warp & 1;
  int r16 = lane >> 1;
  int half_s = lane & 1;
  int og = g_blk + w_grp;
  int w_row = is_up * 64 + w_grp * 16 + r16;
  unsigned long long q_base = ((unsigned long long)eid * HG + og) * NB * 64ULL;
  unsigned long long s_base = ((unsigned long long)eid * HG + og) * NB * 32ULL;

  uint4 xv_n = (xr >= 0) ? x_q_u4[(unsigned long long)xr * ROW_XQU4 + xk2] : make_uint4(0u, 0u, 0u, 0u);
  unsigned int xsc_n = (tid < X_LOAD_THREADS && xk2 == 0 && xr >= 0) ? x_sc_u32[(unsigned long long)xr * NB] : 0u;
  uint4 q4_n = (og < HG) ? w_q[q_base + is_up * 32 + lane] : make_uint4(0u, 0u, 0u, 0u);
  unsigned int sc_n = (og < HG && half_s == 0) ? w_sc[s_base + is_up * 16 + r16] : 0u;
  bool warp_active = (wm * 32 < cnt);

  for (int blk = 0; blk < NB; blk++) {{
    if (tid < X_LOAD_THREADS) {{
      *reinterpret_cast<uint4*>(&sh_x[xr_i][xk2 * 16]) = xv_n;
      if (xk2 == 0) sh_xsc[xr_i] = xsc_n;
    }}
    *reinterpret_cast<uint4*>(&sh_w[w_row][half_s * 16]) = q4_n;
    if (half_s == 0) sh_wsc[w_row] = sc_n;
    __syncthreads();

    int nb = blk + 1;
    if (nb < NB) {{
      if (xr >= 0) {{
        xv_n = x_q_u4[(unsigned long long)xr * ROW_XQU4 + nb * 2 + xk2];
        if (xk2 == 0) xsc_n = x_sc_u32[(unsigned long long)xr * NB + nb];
      }}
      if (og < HG) {{
        q4_n = w_q[q_base + nb * 64 + is_up * 32 + lane];
        if (half_s == 0) sc_n = w_sc[s_base + nb * 32 + is_up * 16 + r16];
      }}
    }}

    if (warp_active) {{
      int r0 = wm * 32;
      int r1 = r0 + 16;
      unsigned int a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
      mxfp8_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, &sh_x[r0 + (lane & 15)][(lane >> 4) * 16]);
      mxfp8_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, &sh_x[r1 + (lane & 15)][(lane >> 4) * 16]);
      unsigned int sfa0 = (lane & 1) ? sh_xsc[r0 + gq + 8] : sh_xsc[r0 + gq];
      unsigned int sfa1 = (lane & 1) ? sh_xsc[r1 + gq + 8] : sh_xsc[r1 + gq];
      #pragma unroll
      for (int ni = 0; ni < N_REPS; ni++) {{
        unsigned int bg0, bg1, bu0, bu1;
        int ng = wn * WN_COLS + ni * 8;
        int nu = 64 + ng;
        mxfp8_ldmatrix_x2(bg0, bg1, &sh_w[ng + (lane & 7)][((lane >> 3) & 1) * 16]);
        mxfp8_ldmatrix_x2(bu0, bu1, &sh_w[nu + (lane & 7)][((lane >> 3) & 1) * 16]);
        unsigned int sfbg = sh_wsc[ng + gq];
        unsigned int sfbu = sh_wsc[nu + gq];
        tc_mma_m16n8k64_nvfp4(dg[0][ni], a0_0, a1_0, a2_0, a3_0, bg0, bg1, sfa0, sfbg);
        tc_mma_m16n8k64_nvfp4(dg[1][ni], a0_1, a1_1, a2_1, a3_1, bg0, bg1, sfa1, sfbg);
        tc_mma_m16n8k64_nvfp4(du[0][ni], a0_0, a1_0, a2_0, a3_0, bu0, bu1, sfa0, sfbu);
        tc_mma_m16n8k64_nvfp4(du[1][ni], a0_1, a1_1, a2_1, a3_1, bu0, bu1, sfa1, sfbu);
      }}
    }}
    if (nb < NB) __syncthreads();
  }}

  if (!warp_active) return;
  float esc = {scale_load};
  auto situ_fn = [&](float g, float u) -> float {{
    float sig = 1.0f / (1.0f + expf(-g));
    return tanhf(g * {ib_g}f) * {bg_s}f * sig * tanhf(u * {ib_u}f) * {bu_s}f;
  }};
  auto emit_nvfp4_blk = [&](int tok, int blk_idx, float v0, float v1, float v2, float v3) {{
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    float s_raw = fminf(amax * (1.0f / 6.0f), 448.0f);
    unsigned char sc_b = 0u;
    float inv = 0.0f;
    if (s_raw > 0.0f) {{
      sc_b = static_cast<unsigned char>(__nv_cvt_float_to_fp8(s_raw, __NV_SATFINITE, __NV_E4M3));
      if ((sc_b & 0x7Fu) == 0x7Fu) sc_b = 0x7Eu;
      float sc_val = decode_e4m3(sc_b) * 2.0f;
      if (sc_val > 0.0f) {{
        float r;
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(sc_val));
        r = __fmaf_rn(r, __fmaf_rn(-sc_val, r, 1.0f), r);
        inv = __fmaf_rn(r, __fmaf_rn(-sc_val, r, 1.0f), r);
      }}
    }}
    unsigned int b_lo = f2_to_fp4x2(v0 * inv, v1 * inv);
    unsigned int b_hi = f2_to_fp4x2(v2 * inv, v3 * inv);
    unsigned int x = b_lo | (b_hi << 16);
    unsigned int y = x | (__shfl_down_sync(0xffffffffu, x, 1) << 8);
    unsigned int z = __shfl_down_sync(0xffffffffu, y, 2);
    if (lt == 0 && tok >= 0 && blk_idx < KB) {{
      unsigned int w0 = (y & 0xFFFFu) | (z << 16);
      unsigned int w1 = (y >> 16) | (z & 0xFFFF0000u);
      out_q8[(unsigned long long)tok * KB + blk_idx] = make_uint2(w0, w1);
      out_sc[(unsigned long long)tok * KB + blk_idx] = sc_b;
    }}
  }};

  #pragma unroll
  for (int mi = 0; mi < 2; mi++) {{
    int lm0 = wm * 32 + mi * 16 + gq;
    int lm1 = lm0 + 8;
    int tok0 = sh_slot[lm0];
    int tok1 = sh_slot[lm1];
    int out_r0 = RANK_ORDER ? ((tok0 >= 0) ? (start + lm0) : -1) : tok0;
    int out_r1 = RANK_ORDER ? ((tok1 >= 0) ? (start + lm1) : -1) : tok1;
    #pragma unroll
    for (int bp = 0; bp < N_REPS / 2; bp++) {{
      int n0 = bp * 2, n1 = bp * 2 + 1;
      int blk_idx = (g_blk * 16 + wn * WN_COLS + bp * 16) >> 4;
      float a0 = situ_fn(dg[mi][n0][0] * esc, du[mi][n0][0] * esc);
      float a1 = situ_fn(dg[mi][n0][1] * esc, du[mi][n0][1] * esc);
      float a2 = situ_fn(dg[mi][n1][0] * esc, du[mi][n1][0] * esc);
      float a3 = situ_fn(dg[mi][n1][1] * esc, du[mi][n1][1] * esc);
      emit_nvfp4_blk(out_r0, blk_idx, a0, a1, a2, a3);
      float b0 = situ_fn(dg[mi][n0][2] * esc, du[mi][n0][2] * esc);
      float b1 = situ_fn(dg[mi][n0][3] * esc, du[mi][n0][3] * esc);
      float b2 = situ_fn(dg[mi][n1][2] * esc, du[mi][n1][2] * esc);
      float b3 = situ_fn(dg[mi][n1][3] * esc, du[mi][n1][3] * esc);
      emit_nvfp4_blk(out_r1, blk_idx, b0, b1, b2, b3);
    }}
  }}
}}
"""

_MOE_NVFP4_FP4_SOA_PLAIN_BODY = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    {out_ct}* __restrict__ out,
    const uint4* __restrict__ w_q,
    const unsigned int* __restrict__ w_sc,
    const uint4* __restrict__ x_q_u4,
    const unsigned int* __restrict__ x_sc_u32,
    const int* __restrict__ sorted_slots,
    const int* __restrict__ tile_meta,
    const int* __restrict__ tile_count{scale_param}{probs_param}) {{
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int NB = I / 64;
  constexpr int ROW_XQU4 = I / 32;
  constexpr int OG = O / 16;
  constexpr int X_SHARE = {x_share};
  constexpr int FUSE_PROBS = {fuse_probs};
  constexpr int K_PER_TOK = {k_per_tok};
  constexpr int TILE_M = {tile_m};
  constexpr int RANK_ORDER = {rank_order};
  constexpr int OUT_BF16 = {out_bf16};
  constexpr int X_LOAD_THREADS = TILE_M * 2;
  constexpr int N_REPS = (TILE_M == 128) ? 8 : 4;
  constexpr int WN_COLS = N_REPS * 8;

  int tile_id = blockIdx.y;
  if (tile_id >= tile_count[0]) return;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int wm = (TILE_M == 128) ? (warp >> 1) : (warp >> 2);
  int wn = (TILE_M == 128) ? (warp & 1) : (warp & 3);
  int gq = lane >> 2;
  int lt = lane & 3;

  int eid = tile_meta[tile_id * 3 + 0];
  int start = tile_meta[tile_id * 3 + 1];
  int cnt = tile_meta[tile_id * 3 + 2];

  __shared__ int sh_slot[TILE_M];
  __shared__ int sh_xrow[TILE_M];
  __shared__ float sh_prob[TILE_M];
  __shared__ __align__(16) unsigned char sh_x[TILE_M][48];
  __shared__ __align__(16) unsigned int sh_xsc[TILE_M];
  __shared__ __align__(16) unsigned char sh_w[128][48];
  __shared__ __align__(16) unsigned int sh_wsc[128];
  if (tid < TILE_M) {{
    if (tid < cnt) {{
      int sl = sorted_slots[start + tid];
      sh_slot[tid] = sl;
      sh_xrow[tid] = RANK_ORDER ? (start + tid) : ((X_SHARE == 1) ? sl : (sl / X_SHARE));
      sh_prob[tid] = {prob_load};
    }} else {{
      sh_slot[tid] = -1;
      sh_xrow[tid] = -1;
      sh_prob[tid] = 0.0f;
    }}
  }}
  __syncthreads();

  float d[2][N_REPS][4];
  #pragma unroll
  for (int mi = 0; mi < 2; mi++)
    #pragma unroll
    for (int ni = 0; ni < N_REPS; ni++) d[mi][ni][0] = d[mi][ni][1] = d[mi][ni][2] = d[mi][ni][3] = 0.0f;

  int xr_i = tid >> 1;
  int xk2 = tid & 1;
  int xr = (tid < X_LOAD_THREADS) ? sh_xrow[xr_i] : -1;
  int g_blk = blockIdx.x * 8;
  int og = g_blk + warp;
  int r16 = lane >> 1;
  int half_s = lane & 1;
  int w_row = warp * 16 + r16;
  unsigned long long q_base = ((unsigned long long)eid * OG + og) * NB * 32ULL;
  unsigned long long s_base = ((unsigned long long)eid * OG + og) * NB * 16ULL;

  uint4 xv_n = (xr >= 0) ? x_q_u4[(unsigned long long)xr * ROW_XQU4 + xk2] : make_uint4(0u, 0u, 0u, 0u);
  unsigned int xsc_n = (tid < X_LOAD_THREADS && xk2 == 0 && xr >= 0) ? x_sc_u32[(unsigned long long)xr * NB] : 0u;
  uint4 q4_n = (og < OG) ? w_q[q_base + lane] : make_uint4(0u, 0u, 0u, 0u);
  unsigned int sc_n = (og < OG && half_s == 0) ? w_sc[s_base + r16] : 0u;
  bool warp_active = (wm * 32 < cnt);

  for (int blk = 0; blk < NB; blk++) {{
    if (tid < X_LOAD_THREADS) {{
      *reinterpret_cast<uint4*>(&sh_x[xr_i][xk2 * 16]) = xv_n;
      if (xk2 == 0) sh_xsc[xr_i] = xsc_n;
    }}
    *reinterpret_cast<uint4*>(&sh_w[w_row][half_s * 16]) = q4_n;
    if (half_s == 0) sh_wsc[w_row] = sc_n;
    __syncthreads();

    int nb = blk + 1;
    if (nb < NB) {{
      if (xr >= 0) {{
        xv_n = x_q_u4[(unsigned long long)xr * ROW_XQU4 + nb * 2 + xk2];
        if (xk2 == 0) xsc_n = x_sc_u32[(unsigned long long)xr * NB + nb];
      }}
      if (og < OG) {{
        q4_n = w_q[q_base + nb * 32 + lane];
        if (half_s == 0) sc_n = w_sc[s_base + nb * 16 + r16];
      }}
    }}

    if (warp_active) {{
      int r0 = wm * 32;
      int r1 = r0 + 16;
      unsigned int a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
      mxfp8_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, &sh_x[r0 + (lane & 15)][(lane >> 4) * 16]);
      mxfp8_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, &sh_x[r1 + (lane & 15)][(lane >> 4) * 16]);
      unsigned int sfa0 = (lane & 1) ? sh_xsc[r0 + gq + 8] : sh_xsc[r0 + gq];
      unsigned int sfa1 = (lane & 1) ? sh_xsc[r1 + gq + 8] : sh_xsc[r1 + gq];
      #pragma unroll
      for (int ni = 0; ni < N_REPS; ni++) {{
        unsigned int b0, b1;
        int nb_col = wn * WN_COLS + ni * 8;
        mxfp8_ldmatrix_x2(b0, b1, &sh_w[nb_col + (lane & 7)][((lane >> 3) & 1) * 16]);
        unsigned int sfb = sh_wsc[nb_col + gq];
        tc_mma_m16n8k64_nvfp4(d[0][ni], a0_0, a1_0, a2_0, a3_0, b0, b1, sfa0, sfb);
        tc_mma_m16n8k64_nvfp4(d[1][ni], a0_1, a1_1, a2_1, a3_1, b0, b1, sfa1, sfb);
      }}
    }}
    if (nb < NB) __syncthreads();
  }}

  if (!warp_active) return;
  float esc = {scale_load};
  #pragma unroll
  for (int mi = 0; mi < 2; mi++) {{
    int lm0 = wm * 32 + mi * 16 + gq;
    int lm1 = lm0 + 8;
    int tok0 = sh_slot[lm0];
    int tok1 = sh_slot[lm1];
    float p0 = sh_prob[lm0];
    float p1 = sh_prob[lm1];
    #pragma unroll
    for (int ni = 0; ni < N_REPS; ni++) {{
      int col = g_blk * 16 + wn * WN_COLS + ni * 8 + 2 * lt;
      if (tok0 >= 0) {{
        if constexpr (FUSE_PROBS == 1) {{
          unsigned long long dst = (unsigned long long)(tok0 / K_PER_TOK) * O;
          float sc0 = esc * p0;
          if (col < O)     atomicAdd(&out[dst + col],     d[mi][ni][0] * sc0);
          if (col + 1 < O) atomicAdd(&out[dst + col + 1], d[mi][ni][1] * sc0);
        }} else if constexpr (OUT_BF16 == 1) {{
          unsigned long long dst = (unsigned long long)tok0 * O;
          if (col + 1 < O) {{
            *reinterpret_cast<__nv_bfloat162*>(&out[dst + col]) = __floats2bfloat162_rn(d[mi][ni][0] * esc, d[mi][ni][1] * esc);
          }} else if (col < O) {{
            out[dst + col] = __float2bfloat16_rn(d[mi][ni][0] * esc);
          }}
        }} else {{
          unsigned long long dst = (unsigned long long)tok0 * O;
          if (col < O)     out[dst + col]     = d[mi][ni][0] * esc;
          if (col + 1 < O) out[dst + col + 1] = d[mi][ni][1] * esc;
        }}
      }}
      if (tok1 >= 0) {{
        if constexpr (FUSE_PROBS == 1) {{
          unsigned long long dst = (unsigned long long)(tok1 / K_PER_TOK) * O;
          float sc1 = esc * p1;
          if (col < O)     atomicAdd(&out[dst + col],     d[mi][ni][2] * sc1);
          if (col + 1 < O) atomicAdd(&out[dst + col + 1], d[mi][ni][3] * sc1);
        }} else if constexpr (OUT_BF16 == 1) {{
          unsigned long long dst = (unsigned long long)tok1 * O;
          if (col + 1 < O) {{
            *reinterpret_cast<__nv_bfloat162*>(&out[dst + col]) = __floats2bfloat162_rn(d[mi][ni][2] * esc, d[mi][ni][3] * esc);
          }} else if (col < O) {{
            out[dst + col] = __float2bfloat16_rn(d[mi][ni][2] * esc);
          }}
        }} else {{
          unsigned long long dst = (unsigned long long)tok1 * O;
          if (col < O)     out[dst + col]     = d[mi][ni][2] * esc;
          if (col + 1 < O) out[dst + col + 1] = d[mi][ni][3] * esc;
        }}
      }}
    }}
  }}
}}
"""

_MOE_NVFP4_FP4_SOA_SITU_NVFP4_V3_BODY = """
template <int NT, int NB, int HG, int ROW_XQU4, int RANK_ORDER>
__device__ __forceinline__ void {name}_run(
    uint2* __restrict__ out_q8,
    unsigned char* __restrict__ out_sc,
    const uint4* __restrict__ w_q,
    const unsigned int* __restrict__ w_sc,
    const uint4* __restrict__ x_q_u4,
    const unsigned int* __restrict__ x_sc_u32,
    int (&sh_slot)[128],
    int (&sh_xrow)[128],
    unsigned char (&sh_x)[4][128][32],
    unsigned int (&sh_xsc)[4][128],
    unsigned char (&sh_w)[4][128][32],
    unsigned int (&sh_wsc)[4][128],
    int eid, int start, int g_blk, float esc) {{
  constexpr int KB = HG;
  int tid = threadIdx.x;
  int wn = tid >> 5;
  int lane = tid & 31;
  int gq = lane >> 2;
  int lt = lane & 3;

  int xr_i0 = tid >> 1;
  int xk2_0 = tid & 1;
  int xr0 = sh_xrow[xr_i0];
  int xr1 = sh_xrow[64 + xr_i0];
  int xrs = sh_xrow[tid];
  unsigned long long xr0_base = (xr0 >= 0) ? ((unsigned long long)xr0 * ROW_XQU4 + xk2_0) : 0ULL;
  unsigned long long xr1_base = (xr1 >= 0) ? ((unsigned long long)xr1 * ROW_XQU4 + xk2_0) : 0ULL;
  unsigned long long xrs_base = (xrs >= 0) ? ((unsigned long long)xrs * NB) : 0ULL;

  // 4 og groups = 64 gate + 64 up = 128 W rows (256 uint4s -> 2 loads/thread; 128 uint32 scales -> 1 load/thread)
  int w_idx0 = tid;
  int w_grp0 = w_idx0 >> 6;
  int w_rem0 = w_idx0 & 63;
  int w_row0 = (w_rem0 >> 5) * 64 + w_grp0 * 16 + ((w_rem0 >> 1) & 15);
  int w_hs0 = w_rem0 & 1;
  int w_og0 = g_blk + w_grp0;
  unsigned long long wq_base0 = (w_og0 < HG) ? ((((unsigned long long)eid * HG + w_og0) * NB) * 64ULL + w_rem0) : 0ULL;

  int w_idx1 = 128 + tid;
  int w_grp1 = w_idx1 >> 6;
  int w_rem1 = w_idx1 & 63;
  int w_row1 = (w_rem1 >> 5) * 64 + w_grp1 * 16 + ((w_rem1 >> 1) & 15);
  int w_hs1 = w_rem1 & 1;
  int w_og1 = g_blk + w_grp1;
  unsigned long long wq_base1 = (w_og1 < HG) ? ((((unsigned long long)eid * HG + w_og1) * NB) * 64ULL + w_rem1) : 0ULL;

  int ws_grp = tid >> 5;
  int ws_rem = tid & 31;
  int ws_row = (ws_rem >> 4) * 64 + ws_grp * 16 + (ws_rem & 15);
  int ws_og = g_blk + ws_grp;
  unsigned long long wsc_base = (ws_og < HG) ? ((((unsigned long long)eid * HG + ws_og) * NB) * 32ULL + ws_rem) : 0ULL;

  auto stage = [&](int st, int blk_k) {{
    cp_async_cg_16(&sh_x[st][xr_i0][xk2_0 * 16], &x_q_u4[xr0_base + (xr0 >= 0 ? (unsigned long long)blk_k * 2 : 0ULL)], xr0 >= 0);
    cp_async_cg_16(&sh_x[st][64 + xr_i0][xk2_0 * 16], &x_q_u4[xr1_base + (xr1 >= 0 ? (unsigned long long)blk_k * 2 : 0ULL)], xr1 >= 0);
    cp_async_ca_4(&sh_xsc[st][tid], &x_sc_u32[xrs_base + (xrs >= 0 ? (unsigned long long)blk_k : 0ULL)], xrs >= 0);
    cp_async_cg_16(&sh_w[st][w_row0][w_hs0 * 16], &w_q[wq_base0 + (w_og0 < HG ? (unsigned long long)blk_k * 64 : 0ULL)], w_og0 < HG);
    cp_async_cg_16(&sh_w[st][w_row1][w_hs1 * 16], &w_q[wq_base1 + (w_og1 < HG ? (unsigned long long)blk_k * 64 : 0ULL)], w_og1 < HG);
    cp_async_ca_4(&sh_wsc[st][ws_row], &w_sc[wsc_base + (ws_og < HG ? (unsigned long long)blk_k * 32 : 0ULL)], ws_og < HG);
  }};

  auto sum_stage = [&](float (&dg)[NT][2][4], float (&du)[NT][2][4], int st) {{
    unsigned int a[NT][4], sa[NT];
    #pragma unroll
    for (int r = 0; r < NT; r++) {{
      const unsigned int* p0 = reinterpret_cast<const unsigned int*>(&sh_x[st][r * 16 + gq][0]);
      const unsigned int* p1 = reinterpret_cast<const unsigned int*>(&sh_x[st][r * 16 + gq + 8][0]);
      a[r][0] = p0[lt]; a[r][1] = p1[lt]; a[r][2] = p0[4 + lt]; a[r][3] = p1[4 + lt];
      sa[r] = (lane & 1) ? sh_xsc[st][r * 16 + gq + 8] : sh_xsc[st][r * 16 + gq];
    }}
    #pragma unroll
    for (int ni = 0; ni < 2; ni++) {{
      int ng = wn * 16 + ni * 8;
      int nu = 64 + ng;
      const unsigned int* pwg = reinterpret_cast<const unsigned int*>(&sh_w[st][ng + gq][0]);
      const unsigned int* pwu = reinterpret_cast<const unsigned int*>(&sh_w[st][nu + gq][0]);
      unsigned int bg0 = pwg[lt], bg1 = pwg[4 + lt], sfbg = sh_wsc[st][ng + gq];
      unsigned int bu0 = pwu[lt], bu1 = pwu[4 + lt], sfbu = sh_wsc[st][nu + gq];
      #pragma unroll
      for (int r = 0; r < NT; r++) {{
        tc_mma_m16n8k64_nvfp4(dg[r][ni], a[r][0], a[r][1], a[r][2], a[r][3], bg0, bg1, sa[r], sfbg);
        tc_mma_m16n8k64_nvfp4(du[r][ni], a[r][0], a[r][1], a[r][2], a[r][3], bu0, bu1, sa[r], sfbu);
      }}
    }}
  }};

  float dg[NT][2][4], du[NT][2][4];
  #pragma unroll
  for (int r = 0; r < NT; r++)
    #pragma unroll
    for (int ni = 0; ni < 2; ni++) {{
      dg[r][ni][0] = dg[r][ni][1] = dg[r][ni][2] = dg[r][ni][3] = 0.0f;
      du[r][ni][0] = du[r][ni][1] = du[r][ni][2] = du[r][ni][3] = 0.0f;
    }}

  stage(0, 0);
  stage(1, 1);
  cp_async_commit();

  for (int g = 0; g < NB; g += 2) {{
    cp_async_wait<0>();
    __syncthreads();
    if (g + 2 < NB) stage((g + 2) & 3, g + 2);
    if (g + 3 < NB) stage((g + 3) & 3, g + 3);
    cp_async_commit();
    sum_stage(dg, du, g & 3);
    sum_stage(dg, du, (g + 1) & 3);
  }}
  cp_async_wait<0>();

  auto situ_fn = [&](float g, float u) -> float {{
    float sig = 1.0f / (1.0f + expf(-g));
    return tanhf(g * {ib_g}f) * {bg_s}f * sig * tanhf(u * {ib_u}f) * {bu_s}f;
  }};
  auto emit_nvfp4_blk = [&](int tok, int blk_idx, float v0, float v1, float v2, float v3) {{
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    float s_raw = fminf(amax * (1.0f / 6.0f), 448.0f);
    unsigned char sc_b = 0u;
    float inv = 0.0f;
    if (s_raw > 0.0f) {{
      sc_b = static_cast<unsigned char>(__nv_cvt_float_to_fp8(s_raw, __NV_SATFINITE, __NV_E4M3));
      if ((sc_b & 0x7Fu) == 0x7Fu) sc_b = 0x7Eu;
      float sc_val = decode_e4m3(sc_b) * 2.0f;
      if (sc_val > 0.0f) {{
        float r;
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(sc_val));
        r = __fmaf_rn(r, __fmaf_rn(-sc_val, r, 1.0f), r);
        inv = __fmaf_rn(r, __fmaf_rn(-sc_val, r, 1.0f), r);
      }}
    }}
    unsigned int b_lo = f2_to_fp4x2(v0 * inv, v1 * inv);
    unsigned int b_hi = f2_to_fp4x2(v2 * inv, v3 * inv);
    unsigned int x = b_lo | (b_hi << 16);
    unsigned int y = x | (__shfl_down_sync(0xffffffffu, x, 1) << 8);
    unsigned int z = __shfl_down_sync(0xffffffffu, y, 2);
    if (lt == 0 && tok >= 0 && blk_idx < KB) {{
      unsigned int w0 = (y & 0xFFFFu) | (z << 16);
      unsigned int w1 = (y >> 16) | (z & 0xFFFF0000u);
      out_q8[(unsigned long long)tok * KB + blk_idx] = make_uint2(w0, w1);
      out_sc[(unsigned long long)tok * KB + blk_idx] = sc_b;
    }}
  }};

  int blk_idx = g_blk + wn;
  #pragma unroll
  for (int r = 0; r < NT; r++) {{
    int lm0 = r * 16 + gq;
    int lm1 = lm0 + 8;
    int tok0 = sh_slot[lm0];
    int tok1 = sh_slot[lm1];
    int out_r0 = RANK_ORDER ? ((tok0 >= 0) ? (start + lm0) : -1) : tok0;
    int out_r1 = RANK_ORDER ? ((tok1 >= 0) ? (start + lm1) : -1) : tok1;
    float a0 = situ_fn(dg[r][0][0] * esc, du[r][0][0] * esc);
    float a1 = situ_fn(dg[r][0][1] * esc, du[r][0][1] * esc);
    float a2 = situ_fn(dg[r][1][0] * esc, du[r][1][0] * esc);
    float a3 = situ_fn(dg[r][1][1] * esc, du[r][1][1] * esc);
    emit_nvfp4_blk(out_r0, blk_idx, a0, a1, a2, a3);
    float b0 = situ_fn(dg[r][0][2] * esc, du[r][0][2] * esc);
    float b1 = situ_fn(dg[r][0][3] * esc, du[r][0][3] * esc);
    float b2 = situ_fn(dg[r][1][2] * esc, du[r][1][2] * esc);
    float b3 = situ_fn(dg[r][1][3] * esc, du[r][1][3] * esc);
    emit_nvfp4_blk(out_r1, blk_idx, b0, b1, b2, b3);
  }}
}}

extern "C" __global__ void __launch_bounds__(128) {name}(
    uint2* __restrict__ out_q8,
    unsigned char* __restrict__ out_sc,
    const uint4* __restrict__ w_q,
    const unsigned int* __restrict__ w_sc,
    const uint4* __restrict__ x_q_u4,
    const unsigned int* __restrict__ x_sc_u32,
    const int* __restrict__ sorted_slots,
    const int* __restrict__ tile_meta,
    const int* __restrict__ tile_count{scale_param}) {{
  constexpr int H = {h_out};
  constexpr int I = {I};
  constexpr int NB = I / 64;
  constexpr int ROW_XQU4 = I / 32;
  constexpr int HG = H / 16;
  constexpr int X_SHARE = {x_share};
  constexpr int RANK_ORDER = {rank_order};

  int tile_id = blockIdx.y;
  if (tile_id >= tile_count[0]) return;
  int tid = threadIdx.x;
  int eid = tile_meta[tile_id * 3 + 0];
  int start = tile_meta[tile_id * 3 + 1];
  int cnt = tile_meta[tile_id * 3 + 2];
  if (cnt <= 0) return;

  __shared__ int sh_slot[128];
  __shared__ int sh_xrow[128];
  __shared__ __align__(16) unsigned char sh_x[4][128][32];
  __shared__ __align__(16) unsigned int sh_xsc[4][128];
  __shared__ __align__(16) unsigned char sh_w[4][128][32];
  __shared__ __align__(16) unsigned int sh_wsc[4][128];
  if (tid < cnt) {{
    int sl = sorted_slots[start + tid];
    sh_slot[tid] = sl;
    sh_xrow[tid] = (X_SHARE == 1) ? sl : (sl / X_SHARE);
  }} else {{
    sh_slot[tid] = -1;
    sh_xrow[tid] = -1;
  }}
  __syncthreads();

  int g_blk = blockIdx.x * 4;
  float esc = {scale_load};
  int nt = (cnt + 15) >> 4;
  if (nt > 8) nt = 8;
  switch (nt) {{
    case 8: {name}_run<8, NB, HG, ROW_XQU4, RANK_ORDER>(out_q8, out_sc, w_q, w_sc, x_q_u4, x_sc_u32, sh_slot, sh_xrow, sh_x, sh_xsc, sh_w, sh_wsc, eid, start, g_blk, esc); break;
    case 7: {name}_run<7, NB, HG, ROW_XQU4, RANK_ORDER>(out_q8, out_sc, w_q, w_sc, x_q_u4, x_sc_u32, sh_slot, sh_xrow, sh_x, sh_xsc, sh_w, sh_wsc, eid, start, g_blk, esc); break;
    case 6: {name}_run<6, NB, HG, ROW_XQU4, RANK_ORDER>(out_q8, out_sc, w_q, w_sc, x_q_u4, x_sc_u32, sh_slot, sh_xrow, sh_x, sh_xsc, sh_w, sh_wsc, eid, start, g_blk, esc); break;
    case 5: {name}_run<5, NB, HG, ROW_XQU4, RANK_ORDER>(out_q8, out_sc, w_q, w_sc, x_q_u4, x_sc_u32, sh_slot, sh_xrow, sh_x, sh_xsc, sh_w, sh_wsc, eid, start, g_blk, esc); break;
    case 4: {name}_run<4, NB, HG, ROW_XQU4, RANK_ORDER>(out_q8, out_sc, w_q, w_sc, x_q_u4, x_sc_u32, sh_slot, sh_xrow, sh_x, sh_xsc, sh_w, sh_wsc, eid, start, g_blk, esc); break;
    case 3: {name}_run<3, NB, HG, ROW_XQU4, RANK_ORDER>(out_q8, out_sc, w_q, w_sc, x_q_u4, x_sc_u32, sh_slot, sh_xrow, sh_x, sh_xsc, sh_w, sh_wsc, eid, start, g_blk, esc); break;
    case 2: {name}_run<2, NB, HG, ROW_XQU4, RANK_ORDER>(out_q8, out_sc, w_q, w_sc, x_q_u4, x_sc_u32, sh_slot, sh_xrow, sh_x, sh_xsc, sh_w, sh_wsc, eid, start, g_blk, esc); break;
    default: {name}_run<1, NB, HG, ROW_XQU4, RANK_ORDER>(out_q8, out_sc, w_q, w_sc, x_q_u4, x_sc_u32, sh_slot, sh_xrow, sh_x, sh_xsc, sh_w, sh_wsc, eid, start, g_blk, esc); break;
  }}
}}
"""

_MOE_NVFP4_FP4_SOA_PLAIN_V3_BODY = """
template <int NT, int O, int NB, int OG, int ROW_XQU4, int FUSE_PROBS, int K_PER_TOK, int OUT_BF16>
__device__ __forceinline__ void {name}_run(
    {out_ct}* __restrict__ out,
    const uint4* __restrict__ w_q,
    const unsigned int* __restrict__ w_sc,
    const uint4* __restrict__ x_q_u4,
    const unsigned int* __restrict__ x_sc_u32,
    int (&sh_slot)[128],
    int (&sh_xrow)[128],
    float (&sh_prob)[128],
    unsigned char (&sh_x)[4][128][32],
    unsigned int (&sh_xsc)[4][128],
    unsigned char (&sh_w)[4][128][32],
    unsigned int (&sh_wsc)[4][128],
    int eid, int g_blk, float esc) {{
  int tid = threadIdx.x;
  int wn = tid >> 5;
  int lane = tid & 31;
  int gq = lane >> 2;
  int lt = lane & 3;

  int xr_i0 = tid >> 1;
  int xk2_0 = tid & 1;
  int xr0 = sh_xrow[xr_i0];
  int xr1 = sh_xrow[64 + xr_i0];
  int xrs = sh_xrow[tid];

  auto stage = [&](int st, int blk_k) {{
    unsigned long long xr0_u = (xr0 >= 0) ? (unsigned long long)xr0 : 0ULL;
    unsigned long long xr1_u = (xr1 >= 0) ? (unsigned long long)xr1 : 0ULL;
    unsigned long long xrs_u = (xrs >= 0) ? (unsigned long long)xrs : 0ULL;
    cp_async_cg_16(&sh_x[st][xr_i0][xk2_0 * 16], &x_q_u4[xr0_u * ROW_XQU4 + blk_k * 2 + xk2_0], xr0 >= 0);
    cp_async_cg_16(&sh_x[st][64 + xr_i0][xk2_0 * 16], &x_q_u4[xr1_u * ROW_XQU4 + blk_k * 2 + xk2_0], xr1 >= 0);
    cp_async_ca_4(&sh_xsc[st][tid], &x_sc_u32[xrs_u * NB + blk_k], xrs >= 0);
    #pragma unroll
    for (int it = 0; it < 2; it++) {{
      int idx = it * 128 + tid;
      int grp8 = idx >> 5;
      int rem32 = idx & 31;
      int r16 = rem32 >> 1;
      int half_s = rem32 & 1;
      int og = g_blk + grp8;
      int w_row = grp8 * 16 + r16;
      unsigned long long off = (og < OG) ? ((((unsigned long long)eid * OG + og) * NB + blk_k) * 32ULL + rem32) : 0ULL;
      cp_async_cg_16(&sh_w[st][w_row][half_s * 16], &w_q[off], og < OG);
    }}
    int grp8_s = tid >> 4;
    int r16_s = tid & 15;
    int og_s = g_blk + grp8_s;
    unsigned long long soff = (og_s < OG) ? ((((unsigned long long)eid * OG + og_s) * NB + blk_k) * 16ULL + r16_s) : 0ULL;
    cp_async_ca_4(&sh_wsc[st][tid], &w_sc[soff], og_s < OG);
  }};

  auto sum_stage = [&](float (&d)[NT][4][4], int st) {{
    unsigned int a[NT][4], sa[NT];
    #pragma unroll
    for (int r = 0; r < NT; r++) {{
      const unsigned int* p0 = reinterpret_cast<const unsigned int*>(&sh_x[st][r * 16 + gq][0]);
      const unsigned int* p1 = reinterpret_cast<const unsigned int*>(&sh_x[st][r * 16 + gq + 8][0]);
      a[r][0] = p0[lt]; a[r][1] = p1[lt]; a[r][2] = p0[4 + lt]; a[r][3] = p1[4 + lt];
      sa[r] = (lane & 1) ? sh_xsc[st][r * 16 + gq + 8] : sh_xsc[st][r * 16 + gq];
    }}
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) {{
      int nb_col = wn * 32 + ni * 8;
      const unsigned int* pw = reinterpret_cast<const unsigned int*>(&sh_w[st][nb_col + gq][0]);
      unsigned int b0 = pw[lt], b1 = pw[4 + lt], sfb = sh_wsc[st][nb_col + gq];
      #pragma unroll
      for (int r = 0; r < NT; r++) {{
        tc_mma_m16n8k64_nvfp4(d[r][ni], a[r][0], a[r][1], a[r][2], a[r][3], b0, b1, sa[r], sfb);
      }}
    }}
  }};

  float d[NT][4][4];
  #pragma unroll
  for (int r = 0; r < NT; r++)
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) d[r][ni][0] = d[r][ni][1] = d[r][ni][2] = d[r][ni][3] = 0.0f;

  stage(0, 0);
  stage(1, 1);
  cp_async_commit();

  for (int g = 0; g < NB; g += 2) {{
    cp_async_wait<0>();
    __syncthreads();
    if (g + 2 < NB) stage((g + 2) & 3, g + 2);
    if (g + 3 < NB) stage((g + 3) & 3, g + 3);
    cp_async_commit();
    sum_stage(d, g & 3);
    sum_stage(d, (g + 1) & 3);
  }}
  cp_async_wait<0>();

  #pragma unroll
  for (int r = 0; r < NT; r++) {{
    int lm0 = r * 16 + gq;
    int lm1 = lm0 + 8;
    int tok0 = sh_slot[lm0];
    int tok1 = sh_slot[lm1];
    float p0 = sh_prob[lm0];
    float p1 = sh_prob[lm1];
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) {{
      int col = g_blk * 16 + wn * 32 + ni * 8 + 2 * lt;
      if (tok0 >= 0) {{
        if constexpr (FUSE_PROBS == 1) {{
          unsigned long long dst = (unsigned long long)(tok0 / K_PER_TOK) * O;
          float sc0 = esc * p0;
          if (col < O)     atomicAdd(&out[dst + col],     d[r][ni][0] * sc0);
          if (col + 1 < O) atomicAdd(&out[dst + col + 1], d[r][ni][1] * sc0);
        }} else if constexpr (OUT_BF16 == 1) {{
          unsigned long long dst = (unsigned long long)tok0 * O;
          if (col + 1 < O) {{
            *reinterpret_cast<__nv_bfloat162*>(&out[dst + col]) = __floats2bfloat162_rn(d[r][ni][0] * esc, d[r][ni][1] * esc);
          }} else if (col < O) {{
            out[dst + col] = __float2bfloat16_rn(d[r][ni][0] * esc);
          }}
        }} else {{
          unsigned long long dst = (unsigned long long)tok0 * O;
          if (col < O)     out[dst + col]     = d[r][ni][0] * esc;
          if (col + 1 < O) out[dst + col + 1] = d[r][ni][1] * esc;
        }}
      }}
      if (tok1 >= 0) {{
        if constexpr (FUSE_PROBS == 1) {{
          unsigned long long dst = (unsigned long long)(tok1 / K_PER_TOK) * O;
          float sc1 = esc * p1;
          if (col < O)     atomicAdd(&out[dst + col],     d[r][ni][2] * sc1);
          if (col + 1 < O) atomicAdd(&out[dst + col + 1], d[r][ni][3] * sc1);
        }} else if constexpr (OUT_BF16 == 1) {{
          unsigned long long dst = (unsigned long long)tok1 * O;
          if (col + 1 < O) {{
            *reinterpret_cast<__nv_bfloat162*>(&out[dst + col]) = __floats2bfloat162_rn(d[r][ni][2] * esc, d[r][ni][3] * esc);
          }} else if (col < O) {{
            out[dst + col] = __float2bfloat16_rn(d[r][ni][2] * esc);
          }}
        }} else {{
          unsigned long long dst = (unsigned long long)tok1 * O;
          if (col < O)     out[dst + col]     = d[r][ni][2] * esc;
          if (col + 1 < O) out[dst + col + 1] = d[r][ni][3] * esc;
        }}
      }}
    }}
  }}
}}

extern "C" __global__ void __launch_bounds__(128) {name}(
    {out_ct}* __restrict__ out,
    const uint4* __restrict__ w_q,
    const unsigned int* __restrict__ w_sc,
    const uint4* __restrict__ x_q_u4,
    const unsigned int* __restrict__ x_sc_u32,
    const int* __restrict__ sorted_slots,
    const int* __restrict__ tile_meta,
    const int* __restrict__ tile_count{scale_param}{probs_param}) {{
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int NB = I / 64;
  constexpr int ROW_XQU4 = I / 32;
  constexpr int OG = O / 16;
  constexpr int X_SHARE = {x_share};
  constexpr int FUSE_PROBS = {fuse_probs};
  constexpr int K_PER_TOK = {k_per_tok};
  constexpr int RANK_ORDER = {rank_order};
  constexpr int OUT_BF16 = {out_bf16};

  int tile_id = blockIdx.y;
  if (tile_id >= tile_count[0]) return;
  int tid = threadIdx.x;
  int eid = tile_meta[tile_id * 3 + 0];
  int start = tile_meta[tile_id * 3 + 1];
  int cnt = tile_meta[tile_id * 3 + 2];
  if (cnt <= 0) return;

  __shared__ int sh_slot[128];
  __shared__ int sh_xrow[128];
  __shared__ float sh_prob[128];
  __shared__ __align__(16) unsigned char sh_x[4][128][32];
  __shared__ __align__(16) unsigned int sh_xsc[4][128];
  __shared__ __align__(16) unsigned char sh_w[4][128][32];
  __shared__ __align__(16) unsigned int sh_wsc[4][128];
  if (tid < cnt) {{
    int sl = sorted_slots[start + tid];
    sh_slot[tid] = sl;
    sh_xrow[tid] = RANK_ORDER ? (start + tid) : ((X_SHARE == 1) ? sl : (sl / X_SHARE));
    sh_prob[tid] = {prob_load};
  }} else {{
    sh_slot[tid] = -1;
    sh_xrow[tid] = -1;
    sh_prob[tid] = 0.0f;
  }}
  __syncthreads();

  int g_blk = blockIdx.x * 8;
  float esc = {scale_load};
  int nt = (cnt + 15) >> 4;
  if (nt > 8) nt = 8;
  switch (nt) {{
    case 8: {name}_run<8, O, NB, OG, ROW_XQU4, FUSE_PROBS, K_PER_TOK, OUT_BF16>(out, w_q, w_sc, x_q_u4, x_sc_u32, sh_slot, sh_xrow, sh_prob, sh_x, sh_xsc, sh_w, sh_wsc, eid, g_blk, esc); break;
    case 7: {name}_run<7, O, NB, OG, ROW_XQU4, FUSE_PROBS, K_PER_TOK, OUT_BF16>(out, w_q, w_sc, x_q_u4, x_sc_u32, sh_slot, sh_xrow, sh_prob, sh_x, sh_xsc, sh_w, sh_wsc, eid, g_blk, esc); break;
    case 6: {name}_run<6, O, NB, OG, ROW_XQU4, FUSE_PROBS, K_PER_TOK, OUT_BF16>(out, w_q, w_sc, x_q_u4, x_sc_u32, sh_slot, sh_xrow, sh_prob, sh_x, sh_xsc, sh_w, sh_wsc, eid, g_blk, esc); break;
    case 5: {name}_run<5, O, NB, OG, ROW_XQU4, FUSE_PROBS, K_PER_TOK, OUT_BF16>(out, w_q, w_sc, x_q_u4, x_sc_u32, sh_slot, sh_xrow, sh_prob, sh_x, sh_xsc, sh_w, sh_wsc, eid, g_blk, esc); break;
    case 4: {name}_run<4, O, NB, OG, ROW_XQU4, FUSE_PROBS, K_PER_TOK, OUT_BF16>(out, w_q, w_sc, x_q_u4, x_sc_u32, sh_slot, sh_xrow, sh_prob, sh_x, sh_xsc, sh_w, sh_wsc, eid, g_blk, esc); break;
    case 3: {name}_run<3, O, NB, OG, ROW_XQU4, FUSE_PROBS, K_PER_TOK, OUT_BF16>(out, w_q, w_sc, x_q_u4, x_sc_u32, sh_slot, sh_xrow, sh_prob, sh_x, sh_xsc, sh_w, sh_wsc, eid, g_blk, esc); break;
    case 2: {name}_run<2, O, NB, OG, ROW_XQU4, FUSE_PROBS, K_PER_TOK, OUT_BF16>(out, w_q, w_sc, x_q_u4, x_sc_u32, sh_slot, sh_xrow, sh_prob, sh_x, sh_xsc, sh_w, sh_wsc, eid, g_blk, esc); break;
    default: {name}_run<1, O, NB, OG, ROW_XQU4, FUSE_PROBS, K_PER_TOK, OUT_BF16>(out, w_q, w_sc, x_q_u4, x_sc_u32, sh_slot, sh_xrow, sh_prob, sh_x, sh_xsc, sh_w, sh_wsc, eid, g_blk, esc); break;
  }}
}}
"""

def cuda_moe_nvfp4_grouped_tc_soa(w_q:Tensor, w_sc:Tensor, x:Tensor, sel:Tensor, E:int, O:int, I:int, x_share:int,
                                  scale:Tensor|None=None, pos_buf:Tensor|None=None, k_per_tok:int=8,
                                  fused_situ:tuple[float, float]|None=None,
                                  out_dtype:DType=dtypes.float32, probs:Tensor|None=None,
                                  slot_mask:bool=False, slot_stride:int=0,
                                  pre_sorted:tuple[Tensor, Tensor, Tensor, int, int]|None=None,
                                  nvfp4_out:bool=False, x_nvfp4:tuple[Tensor, Tensor]|None=None,
                                  rank_order:bool=False):
  assert I % 64 == 0 and O % (32 if fused_situ is not None else 16) == 0
  if fused_situ is not None: assert probs is None
  R = int(sel.numel())
  x_rows = int(x_nvfp4[0].shape[0]) if x_nvfp4 is not None else int(x.shape[0])
  dev = w_q.device
  assert isinstance(dev, str)
  use_hw = _supports_hw_fp4(dev)
  use_fp4_tc = (R >= 128 * k_per_tok and I % 64 == 0 and use_hw)
  tile_m = 128 if (use_fp4_tc and R >= 512 * k_per_tok) else (16 if (not use_fp4_tc and R <= 64 * k_per_tok) else 64)
  threads = 256
  if pre_sorted is not None:
    sorted_slots, tile_meta, tile_count, max_tiles, ps_tm = pre_sorted
    assert ps_tm == tile_m, f"pre_sorted tile_m={ps_tm} != expected {tile_m}"
  else:
    sorted_slots, tile_meta, tile_count, max_tiles = cuda_moe_group_sort(
      sel, E, tile_m, pos_buf=pos_buf, k_per_tok=k_per_tok, slot_mask=slot_mask, slot_stride=slot_stride)
  cast_pb = None if slot_mask else pos_buf
  has_scale = scale is not None
  h_out = (O // 2) if fused_situ is not None else O
  out_f16 = int(fused_situ is not None and out_dtype == dtypes.half)
  fuse_probs = int(fused_situ is None and probs is not None)
  scale_param = ",\n    const float* __restrict__ exp_scale" if has_scale else ""
  scale_load = "exp_scale[eid]" if has_scale else "1.0f"
  d_mul = 2.0 if use_hw else 1.0
  extra: list[Tensor] = [scale] if has_scale and scale is not None else []
  if use_fp4_tc:
    if x_nvfp4 is not None:
      x_q, x_sc = x_nvfp4
    else:
      x_q, x_sc = cuda_quant_nvfp4(x, pos_buf=cast_pb, rows_per_tok=max(1, k_per_tok // max(x_share, 1)))
    emit_fp4 = bool(fused_situ is not None and nvfp4_out)
    out_bf16 = int(fused_situ is None and probs is None and out_dtype == dtypes.bfloat16)
    ro_flag = int(rank_order and (emit_fp4 or x_nvfp4 is not None))
    use_v3_up = bool(emit_fp4 and tile_m == 128 and (I // 64) % 2 == 0 and h_out % 64 == 0)
    use_v3_dn = bool((fused_situ is None) and tile_m == 128 and (I // 64) % 2 == 0 and O % 128 == 0)
    v3_tag = "_v3" if (use_v3_up or use_v3_dn) else ""
    out_tag = 2 if emit_fp4 else (3 if out_bf16 else out_f16)
    name = f"cuda_moe_nvfp4_fp4_soa_{tile_m}_{O}_{I}_{x_share}_{int(has_scale)}_{int(fused_situ is not None)}_{out_tag}_{fuse_probs}_{k_per_tok if fuse_probs else 0}" + (f"_ro{ro_flag}" if ro_flag else "") + v3_tag
    hdr = ("#include <cuda_bf16.h>\n" if out_bf16 else "") + (_DECODE_E4M3_HELPER if emit_fp4 else "") + _MXFP8_TC_MMA_HELPER + _NVFP4_TC_MMA_HELPER
    if emit_fp4:
      assert fused_situ is not None and h_out % 64 == 0
      bg, bu = float(fused_situ[0]), float(fused_situ[1])
      body_up = _MOE_NVFP4_FP4_SOA_SITU_NVFP4_V3_BODY if use_v3_up else _MOE_NVFP4_FP4_SOA_SITU_NVFP4_BODY
      src = hdr + body_up.format(
        name=name, h_out=h_out, I=I, x_share=x_share, tile_m=tile_m, rank_order=ro_flag,
        scale_param=scale_param, scale_load=scale_load,
        ib_g=repr(1.0 / bg), bg_s=repr(bg), ib_u=repr(1.0 / bu), bu_s=repr(bu))
      g0 = ceildiv(h_out, 64)
      thr_up = 128 if use_v3_up else threads
      lib = _compile_cuda_fp4(dev, name, src)
      est_u = min(R, E)
      out_bytes = R * (h_out // 2 + h_out // 16)
      est = Estimates(ops=R * O * I * 2, mem=est_u * O * (I // 64 * 36) + x_rows * (I // 2 + I // 16) + out_bytes)
      out_q = Tensor.empty((R, h_out // 2), dtype=dtypes.uint8, device=dev)
      out_sc = Tensor.empty((R, h_out // 16), dtype=dtypes.uint8, device=dev)

      def fxn_fp4_out(*uops:UOp) -> UOp:
        lidx = UOp.special(thr_up, "lidx0")
        gidx0 = UOp.special(g0, "gidx0")
        gidx1 = UOp.special(max_tiles, "gidx1")
        sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
        return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

      res = out_q.custom_kernel(out_sc, w_q, w_sc, x_q, x_sc, sorted_slots, tile_meta, tile_count, *extra, fxn=fxn_fp4_out)
      return res[0], res[1]
    if fused_situ is not None:
      bg, bu = float(fused_situ[0]), float(fused_situ[1])
      out_ct = "__half" if out_f16 else "float"
      src = hdr + _MOE_NVFP4_FP4_SOA_SITU_BODY.format(
        name=name, h_out=h_out, I=I, x_share=x_share, out_ct=out_ct, out_f16=out_f16, tile_m=tile_m,
        scale_param=scale_param, scale_load=scale_load,
        ib_g=repr(1.0 / bg), bg_s=repr(bg), ib_u=repr(1.0 / bu), bu_s=repr(bu))
      g0 = ceildiv(h_out, 64)
      thr_use = threads
      out = Tensor.empty((R, h_out), dtype=(dtypes.half if out_f16 else dtypes.float32), device=dev)
    else:
      probs_param = ",\n    const float* __restrict__ probs" if fuse_probs else ""
      prob_load = "probs[sl]" if fuse_probs else "1.0f"
      out_ct = "__nv_bfloat16" if out_bf16 else "float"
      body_dn = _MOE_NVFP4_FP4_SOA_PLAIN_V3_BODY if use_v3_dn else _MOE_NVFP4_FP4_SOA_PLAIN_BODY
      src = hdr + body_dn.format(
        name=name, O=O, I=I, x_share=x_share, fuse_probs=fuse_probs, k_per_tok=k_per_tok, tile_m=tile_m,
        rank_order=ro_flag, out_bf16=out_bf16, out_ct=out_ct,
        scale_param=scale_param, scale_load=scale_load, probs_param=probs_param, prob_load=prob_load)
      g0 = ceildiv(O, 128)
      thr_use = 128 if use_v3_dn else threads
      if fuse_probs and probs is not None:
        assert R % k_per_tok == 0
        out = Tensor.zeros((R // k_per_tok, O), dtype=dtypes.float32, device=dev).contiguous()
        extra.append(_as_contig(probs, dtypes.float32).flatten())
      else:
        out = Tensor.empty((R, O), dtype=(dtypes.bfloat16 if out_bf16 else dtypes.float32), device=dev)
    lib = _compile_cuda_fp4(dev, name, src)
    est_u = min(R, E)
    out_bytes = (R // k_per_tok) * O * 4 if fuse_probs else R * h_out * (2 if (out_f16 or out_bf16) else 4)
    est = Estimates(ops=R * O * I * 2, mem=est_u * O * (I // 64 * 36) + x_rows * (I // 2 + I // 16) + out_bytes)

    def fxn_fp4(*uops:UOp) -> UOp:
      lidx = UOp.special(thr_use, "lidx0")
      gidx0 = UOp.special(g0, "gidx0")
      gidx1 = UOp.special(max_tiles, "gidx1")
      sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
      return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

    return out.custom_kernel(w_q, w_sc, x_q, x_sc, sorted_slots, tile_meta, tile_count, *extra, fxn=fxn_fp4)[0]
  x_h = _as_contig(x, dtypes.half) if x.dtype == dtypes.half else cuda_cast_f32_to_f16(x, pos_buf=cast_pb, rows_per_tok=max(1, k_per_tok // max(x_share, 1)))
  name = f"cuda_moe_nvfp4_tc_soa_p_{O}_{I}_{x_share}_{tile_m}_{int(has_scale)}_{int(use_hw)}_{int(fused_situ is not None)}_{out_f16}_{fuse_probs}_{k_per_tok if fuse_probs else 0}"
  hdr = _FP16_TC_MMA_HELPER + (_HW_FP4_H2_HELPER if use_hw else _SW_FP4_H2_HELPER)
  if fused_situ is not None:
    bg, bu = float(fused_situ[0]), float(fused_situ[1])
    out_ct = "__half" if out_f16 else "float"
    situ_tmpl = _MOE_NVFP4_TC_SOA_TM16_SITU_BODY if tile_m == 16 else _MOE_NVFP4_TC_SOA_SITU_BODY
    src = hdr + situ_tmpl.format(
      name=name, h_out=h_out, I=I, x_share=x_share, tile_m=tile_m, threads=threads,
      out_ct=out_ct, out_f16=out_f16, d_mul=d_mul,
      scale_param=scale_param, scale_load=scale_load,
      ib_g=repr(1.0 / bg), bg_s=repr(bg), ib_u=repr(1.0 / bu), bu_s=repr(bu))
    g0 = ceildiv(h_out, 64)
    out = Tensor.empty((R, h_out), dtype=(dtypes.half if out_f16 else dtypes.float32), device=dev)
  else:
    probs_param = ",\n    const float* __restrict__ probs" if fuse_probs else ""
    prob_load = "probs[sl]" if fuse_probs else "1.0f"
    plain_tmpl = _MOE_NVFP4_TC_SOA_TM16_PLAIN_BODY if tile_m == 16 else _MOE_NVFP4_TC_SOA_PLAIN_BODY
    src = hdr + plain_tmpl.format(
      name=name, O=O, I=I, x_share=x_share, tile_m=tile_m, threads=threads,
      fuse_probs=fuse_probs, k_per_tok=k_per_tok, d_mul=d_mul,
      scale_param=scale_param, scale_load=scale_load, probs_param=probs_param, prob_load=prob_load)
    g0 = ceildiv(O, 128)
    if fuse_probs and probs is not None:
      assert R % k_per_tok == 0
      out = Tensor.zeros((R // k_per_tok, O), dtype=dtypes.float32, device=dev).contiguous()
      extra.append(_as_contig(probs, dtypes.float32).flatten())
    else:
      out = Tensor.empty((R, O), dtype=dtypes.float32, device=dev)
  lib = _compile_cuda_fp4(dev, name, src)
  est_u = min(R, E)
  out_bytes = (R // k_per_tok) * O * 4 if fuse_probs else R * h_out * (2 if out_f16 else 4)
  est = Estimates(ops=R * O * I * 2, mem=est_u * O * (I // 64 * 36) + x_rows * I * 2 + out_bytes)

  def fxn(*uops:UOp) -> UOp:
    lidx = UOp.special(threads, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(max_tiles, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(w_q, w_sc, x_h, sorted_slots, tile_meta, tile_count, *extra, fxn=fxn)[0]


# ***************** Stage 4A: Speculative Verification (Conv Rewind, Taps) & DFlash 2 Kernels *****************

def cuda_write_f32_buf(buf_tensor:Tensor, vals:tuple[float, ...]) -> None:
  from tinygrad.runtime.autogen import cuda
  from tinygrad.runtime.ops_cuda import check
  dev = Device[buf_tensor.device]
  check(cuda.cuCtxSetCurrent(dev.context))
  arr = (ctypes.c_float * len(vals))(*vals)
  _keep_h2d(arr)
  check(cuda.cuMemcpyHtoDAsync_v2(buf_tensor.uop.buffer._buf, ctypes.addressof(arr), len(vals) * 4, dev.streams[0]))

def cuda_write_u64_buf(buf_tensor:Tensor, vals:tuple[int, ...]) -> None:
  from tinygrad.runtime.autogen import cuda
  from tinygrad.runtime.ops_cuda import check
  dev = Device[buf_tensor.device]
  check(cuda.cuCtxSetCurrent(dev.context))
  arr = (ctypes.c_uint64 * len(vals))(*vals)
  _keep_h2d(arr)
  check(cuda.cuMemcpyHtoDAsync_v2(buf_tensor.uop.buffer._buf, ctypes.addressof(arr), len(vals) * 8, dev.streams[0]))

def cuda_read_i32_buf(buf_tensor:Tensor, n:int) -> list[int]:
  from tinygrad.runtime.autogen import cuda
  from tinygrad.runtime.ops_cuda import check
  dev = Device[buf_tensor.device]
  check(cuda.cuCtxSetCurrent(dev.context))
  arr = (ctypes.c_int32 * n)()
  check(cuda.cuMemcpyDtoHAsync_v2(ctypes.addressof(arr), buf_tensor.uop.buffer._buf, n * 4, dev.streams[0]))
  check(cuda.cuStreamSynchronize(dev.streams[0]))
  return [int(arr[i]) for i in range(n)]

def cuda_read_f32_buf(buf_tensor:Tensor, n:int) -> list[float]:
  from tinygrad.runtime.autogen import cuda
  from tinygrad.runtime.ops_cuda import check
  dev = Device[buf_tensor.device]
  check(cuda.cuCtxSetCurrent(dev.context))
  arr = (ctypes.c_float * n)()
  check(cuda.cuMemcpyDtoHAsync_v2(ctypes.addressof(arr), buf_tensor.uop.buffer._buf, n * 4, dev.streams[0]))
  check(cuda.cuStreamSynchronize(dev.streams[0]))
  return [float(arr[i]) for i in range(n)]

class GenericCUDAGraph:
  """Captures any static TinyJit callable on CUDA stream 0 and replays via a single cuGraphLaunch."""
  def __init__(self, device:str, jit_fn):
    from tinygrad.runtime.autogen import cuda
    self.device = device
    self.dev = Device[device]
    self.stream = self.dev.streams[0]
    self.jit_fn = jit_fn
    self.gexec: cuda.CUgraphExec | None = None
    self.warmup_calls = 0

  def run(self) -> None:
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check
    check(cuda.cuCtxSetCurrent(self.dev.context))
    if self.gexec is None:
      if self.warmup_calls < 2:
        self.jit_fn()
        self.dev.synchronize()
        self.warmup_calls += 1
        return
      self.dev.synchronize()
      check(cuda.cuCtxSetCurrent(self.dev.context))
      tl_view = self.dev.timeline.host.view(fmt='B')
      saved_tl = bytes(tl_view[:16])
      graph = cuda.CUgraph()
      gexec = cuda.CUgraphExec()
      check(cuda.cuStreamBeginCapture_v2(self.stream, cuda.CU_STREAM_CAPTURE_MODE_RELAXED))
      try:
        self.jit_fn()
      finally:
        check(cuda.cuStreamEndCapture(self.stream, ctypes.byref(graph)))
      for idx_b, bv in enumerate(saved_tl): tl_view[idx_b] = bv
      num = ctypes.c_size_t(0)
      check(cuda.cuGraphGetNodes(graph, None, ctypes.byref(num)))
      nodes = (cuda.CUgraphNode * num.value)()
      check(cuda.cuGraphGetNodes(graph, nodes, ctypes.byref(num)))
      keep_types = (cuda.CU_GRAPH_NODE_TYPE_KERNEL, cuda.CU_GRAPH_NODE_TYPE_MEMCPY, cuda.CU_GRAPH_NODE_TYPE_MEMSET)
      for i in range(num.value):
        nt = cuda.CUgraphNodeType()
        check(cuda.cuGraphNodeGetType(nodes[i], ctypes.byref(nt)))
        if nt.value not in keep_types:
          n_in, n_out = ctypes.c_size_t(0), ctypes.c_size_t(0)
          check(cuda.cuGraphNodeGetDependencies(nodes[i], None, ctypes.byref(n_in)))
          check(cuda.cuGraphNodeGetDependentNodes(nodes[i], None, ctypes.byref(n_out)))
          if n_in.value > 0 and n_out.value > 0:
            in_arr = (cuda.CUgraphNode * n_in.value)()
            out_arr = (cuda.CUgraphNode * n_out.value)()
            check(cuda.cuGraphNodeGetDependencies(nodes[i], in_arr, ctypes.byref(n_in)))
            check(cuda.cuGraphNodeGetDependentNodes(nodes[i], out_arr, ctypes.byref(n_out)))
            pairs_from = (cuda.CUgraphNode * (n_in.value * n_out.value))()
            pairs_to = (cuda.CUgraphNode * (n_in.value * n_out.value))()
            p_idx = 0
            for a in range(n_in.value):
              for b in range(n_out.value):
                pairs_from[p_idx] = in_arr[a]
                pairs_to[p_idx] = out_arr[b]
                p_idx += 1
            check(cuda.cuGraphAddDependencies(graph, pairs_from, pairs_to, p_idx))
          check(cuda.cuGraphDestroyNode(nodes[i]))
      check(cuda.cuGraphInstantiate_v2(ctypes.byref(gexec), graph, None, None, 0))
      self.gexec = gexec
      check(cuda.cuGraphLaunch(self.gexec, self.stream))
    else:
      check(cuda.cuGraphLaunch(self.gexec, self.stream))


_CONV_REWIND_BATCH_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    int* __restrict__ dummy_out,
    const unsigned long long* __restrict__ state_ptrs,
    const unsigned long long* __restrict__ hist_ptrs,
    const int* __restrict__ site_c,
    const int* __restrict__ slot_nkeep) {{
  int site = blockIdx.x;
  int slot = blockIdx.y;
  int nk = slot_nkeep[slot];
  if (nk <= 0) return;
  int C = site_c[site];
  float* st = reinterpret_cast<float*>(state_ptrs[site]);
  const float* hs = reinterpret_cast<const float*>(hist_ptrs[site]);
  unsigned long long sb = (unsigned long long)slot * 3 * C;
  unsigned long long hb = (unsigned long long)slot * {hist_len} * C;
  for (int c = threadIdx.x; c < C; c += 256) {{
    st[sb + 0 * C + c] = hs[hb + (unsigned long long)nk * C + c];
    st[sb + 1 * C + c] = hs[hb + (unsigned long long)(nk + 1) * C + c];
    st[sb + 2 * C + c] = hs[hb + (unsigned long long)(nk + 2) * C + c];
  }}
  if (site == 0 && slot == 0 && threadIdx.x == 0) dummy_out[0] = nk;
}}
"""

def cuda_conv_rewind_batch(state_ptrs_u64:Tensor, hist_ptrs_u64:Tensor, site_c_i32:Tensor,
                           slot_nkeep_i32:Tensor, n_sites:int, max_batch:int,
                           dummy_buf:Tensor|None=None, hist_len:int=11) -> Tensor:
  dev = state_ptrs_u64.device
  assert isinstance(dev, str)
  name = f"cuda_conv_rewind_batch_{n_sites}_{max_batch}" + (f"_h{hist_len}" if hist_len != 11 else "")
  src = _CONV_REWIND_BATCH_TMPL.format(name=name, hist_len=int(hist_len))
  lib = _compile_cuda(dev, name, src)
  est = Estimates(ops=n_sites * max_batch * 2304 * 3, mem=n_sites * max_batch * 2304 * 6 * 4)
  out = dummy_buf if dummy_buf is not None else Tensor.empty((1,), dtype=dtypes.int32, device=dev)

  def fxn(out_u:UOp, sp_u:UOp, hp_u:UOp, sc_u:UOp, nk_u:UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(n_sites, "gidx0")
    gidx1 = UOp.special(max_batch, "gidx1")
    sink = UOp.sink(out_u.base, sp_u.base, hp_u.base, sc_u.base, nk_u.base,
                    lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(state_ptrs_u64, hist_ptrs_u64, site_c_i32, slot_nkeep_i32, fxn=fxn)[0]


_PACK_TAPS_BF16_TMPL = """
#include <cuda_bf16.h>
extern "C" __global__ void __launch_bounds__(256) {name}(
    __nv_bfloat16* __restrict__ out,
    const {ct0}* __restrict__ t0,
    const {ct1}* __restrict__ t1,
    const {ct2}* __restrict__ t2,
    const {ct3}* __restrict__ t3) {{
  constexpr int D = {D};
  constexpr int D4 = D / 4;
  constexpr int BF_MASK = {bf_mask};
  int r = blockIdx.x;
  int k = blockIdx.y;
  uint2* d2 = reinterpret_cast<uint2*>(out + ((unsigned long long)r * 4 + k) * D);
  if ((BF_MASK >> k) & 1) {{
    const __nv_bfloat16* src = (k == 0) ? reinterpret_cast<const __nv_bfloat16*>(t0) :
                               ((k == 1) ? reinterpret_cast<const __nv_bfloat16*>(t1) :
                               ((k == 2) ? reinterpret_cast<const __nv_bfloat16*>(t2) :
                                           reinterpret_cast<const __nv_bfloat16*>(t3)));
    const uint2* s2 = reinterpret_cast<const uint2*>(src + (unsigned long long)r * D);
    for (int i = threadIdx.x; i < D4; i += 256) d2[i] = s2[i];
  }} else {{
    const float* src = (k == 0) ? reinterpret_cast<const float*>(t0) :
                       ((k == 1) ? reinterpret_cast<const float*>(t1) :
                       ((k == 2) ? reinterpret_cast<const float*>(t2) :
                                   reinterpret_cast<const float*>(t3)));
    const float4* s4 = reinterpret_cast<const float4*>(src + (unsigned long long)r * D);
    for (int i = threadIdx.x; i < D4; i += 256) {{
      float4 v = s4[i];
      __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y);
      __nv_bfloat162 b = __floats2bfloat162_rn(v.z, v.w);
      uint2 pk;
      pk.x = *reinterpret_cast<unsigned int*>(&a);
      pk.y = *reinterpret_cast<unsigned int*>(&b);
      d2[i] = pk;
    }}
  }}
}}
"""

def cuda_pack_taps_bf16(t0:Tensor, t1:Tensor, t2:Tensor, t3:Tensor, out_buf:Tensor|None=None) -> Tensor:
  B, T, D = int(t0.shape[0]), int(t0.shape[1]), int(t0.shape[2])
  assert D % 4 == 0
  dev = t0.device
  assert isinstance(dev, str)
  taps = (t0, t1, t2, t3)
  bf_mask = sum((1 << k) for k, t in enumerate(taps) if t.dtype == dtypes.bfloat16)
  cts = ["__nv_bfloat16" if ((bf_mask >> k) & 1) else "float" for k in range(4)]
  name = f"cuda_pack_taps_bf16_{D}" + (f"_m{bf_mask}" if bf_mask else "")
  src = _PACK_TAPS_BF16_TMPL.format(name=name, D=D, bf_mask=bf_mask, ct0=cts[0], ct1=cts[1], ct2=cts[2], ct3=cts[3])
  lib = _compile_cuda(dev, name, src)
  in_bytes = sum(2 if ((bf_mask >> k) & 1) else 4 for k in range(4))
  est = Estimates(ops=B * T * 4 * D, mem=B * T * D * (in_bytes + 8))
  s0, s1, s2, s3 = [_as_contig(t, dtypes.bfloat16 if ((bf_mask >> k) & 1) else dtypes.float32) for k, t in enumerate(taps)]
  out = out_buf if out_buf is not None else Tensor.empty((B, T, 4, D), dtype=dtypes.bfloat16, device=dev)

  def fxn(out_u:UOp, u0:UOp, u1:UOp, u2:UOp, u3:UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(B * T, "gidx0")
    gidx1 = UOp.special(4, "gidx1")
    sink = UOp.sink(out_u.base, u0.base, u1.base, u2.base, u3.base, lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(s0, s1, s2, s3, fxn=fxn)[0]


_DFLASH2_CONV_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,
    const float* __restrict__ z,
    const float* __restrict__ dyn,
    const float* __restrict__ base{res_param}) {{
  constexpr int C = {C};
  constexpr int BLOCK = 8;
  constexpr int GROUP = 16;
  constexpr int GROUPS = C / GROUP;
  constexpr int WHICH = {which};
  constexpr int ADD = {add};
  int r = blockIdx.x;
  int t = r % BLOCK;
  const float* dr = dyn + (unsigned long long)r * 4 * GROUPS + WHICH * 2 * GROUPS;
  const float* bp = base + WHICH * 2 * C;
  for (int c = threadIdx.x; c < C; c += 256) {{
    int g = c >> 4;
    float y = (bp[c] + dr[g]) * z[(unsigned long long)r * C + c];
    if (t > 0) y += (bp[C + c] + dr[GROUPS + g]) * z[(unsigned long long)(r - 1) * C + c];
    out[(unsigned long long)r * C + c] = {out_expr};
  }}
}}
"""

def cuda_dflash2_conv(z:Tensor, dyn:Tensor, base:Tensor, which:int, res:Tensor|None=None) -> Tensor:
  M, C = int(z.shape[0]), int(z.shape[1])
  assert C % 16 == 0 and which in (0, 1)
  dev = z.device
  assert isinstance(dev, str)
  add = int(res is not None)
  name = f"cuda_dflash2_conv_{C}_{which}_{add}"
  res_param = ",\n    const float* __restrict__ res" if add else ""
  out_expr = "res[(unsigned long long)r * C + c] + y" if add else "y"
  src = _DFLASH2_CONV_TMPL.format(name=name, C=C, which=which, add=add, res_param=res_param, out_expr=out_expr)
  lib = _compile_cuda(dev, name, src)
  est = Estimates(ops=M * C * 6, mem=M * C * (12 if add else 8))
  zc, dc, bc = _as_contig(z, dtypes.float32), _as_contig(dyn, dtypes.float32), _as_contig(base, dtypes.float32)
  out = Tensor.empty((M, C), dtype=dtypes.float32, device=dev)
  extra: list[Tensor] = [_as_contig(res, dtypes.float32)] if add and res is not None else []

  def fxn(*uops:UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(M, "gidx0")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(zc, dc, bc, *extra, fxn=fxn)[0]


_DFLASH2_SWIGLU_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,
    const float* __restrict__ gu) {{
  constexpr int F = {F};
  int r = blockIdx.x;
  const float* g = gu + (unsigned long long)r * 2 * F;
  int c_end = (blockIdx.y + 1) * 1024;
  if (c_end > F) c_end = F;
  for (int c = blockIdx.y * 1024 + threadIdx.x; c < c_end; c += 256) {{
    float x = g[c];
    float s = x / (1.0f + expf(-x));
    out[(unsigned long long)r * F + c] = s * g[F + c];
  }}
}}
"""

def cuda_dflash2_swiglu(gu:Tensor) -> Tensor:
  M, two_F = int(gu.shape[0]), int(gu.shape[1])
  assert two_F % 2 == 0
  F = two_F // 2
  dev = gu.device
  assert isinstance(dev, str)
  name = f"cuda_dflash2_swiglu_{F}"
  src = _DFLASH2_SWIGLU_TMPL.format(name=name, F=F)
  lib = _compile_cuda(dev, name, src)
  est = Estimates(ops=M * F * 6, mem=M * F * 12)
  guc = _as_contig(gu, dtypes.float32)
  out = Tensor.empty((M, F), dtype=dtypes.float32, device=dev)
  g1 = ceildiv(F, 1024)

  def fxn(out_u:UOp, gu_u:UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(M, "gidx0")
    gidx1 = UOp.special(g1, "gidx1")
    sink = UOp.sink(out_u.base, gu_u.base, lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(guc, fxn=fxn)[0]


_DFLASH2_NORM_ROPE_HELPER = """
#include <cuda_bf16.h>
__device__ __forceinline__ void df2_norm_rope(
    const float* x, const float* w, float eps, long long pos, float log_theta_over_128,
    __nv_bfloat16* out, float* red) {{
  const int d = threadIdx.x;
  const float a = x[d], b = x[d + 64];
  float s = a * a + b * b;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  if ((d & 31) == 0) red[d >> 5] = s;
  __syncthreads();
  const float rinv = rsqrtf((red[0] + red[1]) * (1.0f / 128.0f) + eps);
  __syncthreads();
  const float na = (a * rinv) * w[d];
  const float nb = (b * rinv) * w[d + 64];
  const float inv = __expf(-(float)(2 * d) * log_theta_over_128);
  float ang = (float)pos * inv;
  float k_cyc = rintf(ang * 0.15915494309189535f);
  ang = fmaf(-k_cyc, 6.2831854820251465f, ang);
  float sn, cs;
  __sincosf(ang, &sn, &cs);
  out[d] = __float2bfloat16_rn(na * cs - nb * sn);
  out[d + 64] = __float2bfloat16_rn(nb * cs + na * sn);
}}
"""

_DFLASH2_BLOCK_QKV_TMPL = _DFLASH2_NORM_ROPE_HELPER + """
extern "C" __global__ void __launch_bounds__(64) {name}(
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ kb_out,
    __nv_bfloat16* __restrict__ vb_out,
    const float* __restrict__ qkv,
    const float* __restrict__ qn,
    const float* __restrict__ kn,
    const int* __restrict__ bpos) {{
  constexpr int QH = 32;
  constexpr int KVH = 8;
  constexpr int HD = 128;
  constexpr int KVW = KVH * HD;
  constexpr int LDQ = (QH + 2 * KVH) * HD;
  constexpr float EPS = {eps}f;
  constexpr float LOG_THETA_128 = {log_theta_128}f;
  __shared__ float red[2];
  const int r = blockIdx.x, h = blockIdx.y;
  const int p = bpos[r];
  if (p < 0) return;
  const float* row = qkv + (unsigned long long)r * LDQ;
  if (h < QH) {{
    df2_norm_rope(row + h * HD, qn, EPS, (long long)p, LOG_THETA_128, q_out + (unsigned long long)r * QH * HD + h * HD, red);
  }} else {{
    const int kh = h - QH;
    df2_norm_rope(row + QH * HD + kh * HD, kn, EPS, (long long)p, LOG_THETA_128, kb_out + (unsigned long long)r * KVW + kh * HD, red);
    const float* v = row + QH * HD + KVW + kh * HD;
    __nv_bfloat16* vo = vb_out + (unsigned long long)r * KVW + kh * HD;
    vo[threadIdx.x] = __float2bfloat16_rn(v[threadIdx.x]);
    vo[threadIdx.x + 64] = __float2bfloat16_rn(v[threadIdx.x + 64]);
  }}
}}
"""

def cuda_dflash2_block_qkv(qkv:Tensor, qn:Tensor, kn:Tensor, bpos:Tensor,
                           eps:float=1e-6, theta:float=10000.0) -> tuple[Tensor, Tensor, Tensor]:
  M, ldq = int(qkv.shape[0]), int(qkv.shape[1])
  assert ldq == 6144
  dev = qkv.device
  assert isinstance(dev, str)
  name = f"cuda_dflash2_block_qkv_{int(theta)}"
  src = _DFLASH2_BLOCK_QKV_TMPL.format(name=name, eps=repr(float(eps)), log_theta_128=repr(math.log(float(theta)) / 128.0))
  lib = _compile_cuda(dev, name, src)
  est = Estimates(ops=M * 40 * 128 * 12, mem=M * 6144 * 6)
  qkv_c, qn_c, kn_c = _as_contig(qkv, dtypes.float32), _as_contig(qn, dtypes.float32), _as_contig(kn, dtypes.float32)
  q_out = Tensor.empty((M, 32, 128), dtype=dtypes.bfloat16, device=dev)
  kb_out = Tensor.empty((M, 8, 128), dtype=dtypes.bfloat16, device=dev)
  vb_out = Tensor.empty((M, 8, 128), dtype=dtypes.bfloat16, device=dev)

  def fxn(qu:UOp, kbu:UOp, vbu:UOp, qkvu:UOp, qnu:UOp, knu:UOp, bpu:UOp) -> UOp:
    lidx = UOp.special(64, "lidx0")
    gidx0 = UOp.special(M, "gidx0")
    gidx1 = UOp.special(40, "gidx1")
    sink = UOp.sink(qu.base, kbu.base, vbu.base, qkvu.base, qnu.base, knu.base, bpu.base,
                    lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  res = q_out.custom_kernel(kb_out, vb_out, qkv_c, qn_c, kn_c, bpos, fxn=fxn)
  return res[0], res[1], res[2]


_DFLASH2_CTX_KV_TMPL = _DFLASH2_NORM_ROPE_HELPER + """
extern "C" __global__ void __launch_bounds__(64) {name}(
    __nv_bfloat16* __restrict__ ring,
    const float* __restrict__ kv,
    const float* __restrict__ kn,
    const int* __restrict__ meta) {{
  constexpr int KVH = 8;
  constexpr int HD = 128;
  constexpr int KVW = KVH * HD;
  constexpr int WIN = 2048;
  constexpr int NLAYERS = 5;
  constexpr int LAYER = {layer};
  constexpr float EPS = {eps}f;
  constexpr float LOG_THETA_128 = {log_theta_128}f;
  __shared__ float red[2];
  const int r = blockIdx.x, kh = blockIdx.y;
  const int n_valid = meta[2];
  if (r >= n_valid) return;
  const int slot_id = meta[0];
  const long long p = (long long)meta[1] + r;
  const int rpos = (int)(p % WIN);
  const float* row = kv + (unsigned long long)r * 2 * KVW;
  const unsigned long long ring_base = (((unsigned long long)slot_id * NLAYERS + LAYER) * 2) * WIN * KVW;
  __nv_bfloat16* rK = ring + ring_base;
  __nv_bfloat16* rV = rK + (unsigned long long)WIN * KVW;
  df2_norm_rope(row + kh * HD, kn, EPS, p, LOG_THETA_128, rK + (unsigned long long)rpos * KVW + kh * HD, red);
  __nv_bfloat16* vo = rV + (unsigned long long)rpos * KVW + kh * HD;
  vo[threadIdx.x] = __float2bfloat16_rn(row[KVW + kh * HD + threadIdx.x]);
  vo[threadIdx.x + 64] = __float2bfloat16_rn(row[KVW + kh * HD + threadIdx.x + 64]);
}}
"""

def cuda_dflash2_ctx_kv(kv:Tensor, kn:Tensor, ring_bf16:Tensor, meta_i32:Tensor, layer_idx:int,
                        eps:float=1e-6, theta:float=10000.0) -> Tensor:
  N_max, two_kvw = int(kv.shape[0]), int(kv.shape[1])
  assert two_kvw == 2048 and 0 <= layer_idx < 5
  dev = kv.device
  assert isinstance(dev, str)
  name = f"cuda_dflash2_ctx_kv_l{layer_idx}_{int(theta)}"
  src = _DFLASH2_CTX_KV_TMPL.format(name=name, layer=layer_idx, eps=repr(float(eps)), log_theta_128=repr(math.log(float(theta)) / 128.0))
  lib = _compile_cuda(dev, name, src)
  est = Estimates(ops=N_max * 8 * 128 * 12, mem=N_max * 2048 * 6)
  kvc, knc = _as_contig(kv, dtypes.float32), _as_contig(kn, dtypes.float32)

  def fxn(ru:UOp, kvu:UOp, knu:UOp, mu:UOp) -> UOp:
    lidx = UOp.special(64, "lidx0")
    gidx0 = UOp.special(N_max, "gidx0")
    gidx1 = UOp.special(8, "gidx1")
    sink = UOp.sink(ru.base, kvu.base, knu.base, mu.base, lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return ring_bf16.custom_kernel(kvc, knc, meta_i32, fxn=fxn)[0]


_DFLASH2_CTX_KV_BATCH_TMPL = _DFLASH2_NORM_ROPE_HELPER + """
extern "C" __global__ void __launch_bounds__(64) {name}(
    __nv_bfloat16* __restrict__ ring,
    const float* __restrict__ kv,
    const float* __restrict__ kn,
    const int* __restrict__ meta_batch) {{
  constexpr int KVH = 8;
  constexpr int HD = 128;
  constexpr int KVW = KVH * HD;
  constexpr int WIN = 2048;
  constexpr int NLAYERS = 5;
  constexpr int LAYER = {layer};
  constexpr float EPS = {eps}f;
  constexpr float LOG_THETA_128 = {log_theta_128}f;
  __shared__ float red[2];
  const int row_i = blockIdx.x, kh = blockIdx.y;
  const int s = row_i >> 3;
  const int t = row_i & 7;
  const int n_valid = meta_batch[s * 3 + 2];
  if (t >= n_valid) return;
  const int slot_id = meta_batch[s * 3 + 0];
  const long long p = (long long)meta_batch[s * 3 + 1] + t;
  const int rpos = (int)(p % WIN);
  const float* row = kv + (unsigned long long)row_i * 2 * KVW;
  const unsigned long long ring_base = (((unsigned long long)slot_id * NLAYERS + LAYER) * 2) * WIN * KVW;
  __nv_bfloat16* rK = ring + ring_base;
  __nv_bfloat16* rV = rK + (unsigned long long)WIN * KVW;
  df2_norm_rope(row + kh * HD, kn, EPS, p, LOG_THETA_128, rK + (unsigned long long)rpos * KVW + kh * HD, red);
  __nv_bfloat16* vo = rV + (unsigned long long)rpos * KVW + kh * HD;
  vo[threadIdx.x] = __float2bfloat16_rn(row[KVW + kh * HD + threadIdx.x]);
  vo[threadIdx.x + 64] = __float2bfloat16_rn(row[KVW + kh * HD + threadIdx.x + 64]);
}}
"""

def cuda_dflash2_ctx_kv_batch(kv:Tensor, kn:Tensor, ring_bf16:Tensor, meta_batch_i32:Tensor, layer_idx:int,
                              eps:float=1e-6, theta:float=10000.0) -> Tensor:
  M_tot, two_kvw = int(kv.shape[0]), int(kv.shape[1])
  assert M_tot % 8 == 0 and two_kvw == 2048 and 0 <= layer_idx < 5
  dev = kv.device
  assert isinstance(dev, str)
  name = f"cuda_dflash2_ctx_kv_batch_l{layer_idx}_{int(theta)}"
  src = _DFLASH2_CTX_KV_BATCH_TMPL.format(name=name, layer=layer_idx, eps=repr(float(eps)), log_theta_128=repr(math.log(float(theta)) / 128.0))
  lib = _compile_cuda(dev, name, src)
  est = Estimates(ops=M_tot * 8 * 128 * 12, mem=M_tot * 2048 * 6)
  kvc, knc = _as_contig(kv, dtypes.float32), _as_contig(kn, dtypes.float32)

  def fxn(ru:UOp, kvu:UOp, knu:UOp, mu:UOp) -> UOp:
    lidx = UOp.special(64, "lidx0")
    gidx0 = UOp.special(M_tot, "gidx0")
    gidx1 = UOp.special(8, "gidx1")
    sink = UOp.sink(ru.base, kvu.base, knu.base, mu.base, lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return ring_bf16.custom_kernel(kvc, knc, meta_batch_i32, fxn=fxn)[0]


_DFLASH2_ATTN_PART_TMPL = """
#include <cuda_bf16.h>
__device__ __forceinline__ float df2_bf(__nv_bfloat16 x) {{ return __bfloat162float(x); }}

extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ pm,
    float* __restrict__ pl,
    float* __restrict__ pacc,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ kb,
    const __nv_bfloat16* __restrict__ vb,
    const __nv_bfloat16* __restrict__ ring,
    const int* __restrict__ slot_meta) {{
  constexpr int QH = 32;
  constexpr int KVH = 8;
  constexpr int HD = 128;
  constexpr int KVW = KVH * HD;
  constexpr int WIN = 2048;
  constexpr int BLOCK = 8;
  constexpr int CH = 16;
  constexpr int NLAYERS = 5;
  constexpr int LAYER = {layer};
  constexpr float SCALE = {scale}f;

  const int s = blockIdx.x, kh = blockIdx.y, c = blockIdx.z;
  const int j = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int r = s * BLOCK + j;
  const int slot_id = slot_meta[s * 3 + 0];
  const long long start = (long long)slot_meta[s * 3 + 1];
  const long long from_p = (long long)slot_meta[s * 3 + 2];
  if (start < 0) {{
    #pragma unroll
    for (int h = 0; h < 4; ++h) {{
      const unsigned long long at = ((unsigned long long)r * QH + kh * 4 + h) * CH + c;
      float* pa = pacc + at * HD + lane * 4;
      pa[0] = 0.f; pa[1] = 0.f; pa[2] = 0.f; pa[3] = 0.f;
      if (lane == 0) {{ pm[at] = __uint_as_float(0xFF800000u); pl[at] = 0.f; }}
    }}
    return;
  }}

  const long long p = start + j;
  long long lo = p - (WIN - 1);
  if (lo < from_p) lo = from_p;
  if (lo < 0) lo = 0;
  const long long n_ctx = start > lo ? start - lo : 0;
  const long long T = n_ctx + BLOCK;
  const long long L = (T + CH - 1) / CH;
  const long long n0 = (long long)c * L;
  const long long n1 = (n0 + L < T) ? (n0 + L) : T;

  float qv0[4], qv1[4], qv2[4], qv3[4];
  float acc0[4], acc1[4], acc2[4], acc3[4];
  const float NEG_INF = __uint_as_float(0xFF800000u);
  float m0 = NEG_INF, m1 = NEG_INF, m2 = NEG_INF, m3 = NEG_INF;
  float l0 = 0.f, l1 = 0.f, l2 = 0.f, l3 = 0.f;
  const __nv_bfloat16* qb = q + (unsigned long long)r * QH * HD + (kh * 4) * HD + lane * 4;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {{
    qv0[i] = df2_bf(qb[0 * HD + i]) * SCALE; acc0[i] = 0.f;
    qv1[i] = df2_bf(qb[1 * HD + i]) * SCALE; acc1[i] = 0.f;
    qv2[i] = df2_bf(qb[2 * HD + i]) * SCALE; acc2[i] = 0.f;
    qv3[i] = df2_bf(qb[3 * HD + i]) * SCALE; acc3[i] = 0.f;
  }}

  const unsigned long long ring_base = (((unsigned long long)slot_id * NLAYERS + LAYER) * 2) * WIN * KVW;
  const __nv_bfloat16* K = ring + ring_base;
  const __nv_bfloat16* V = K + (unsigned long long)WIN * KVW;

  for (long long n = n0; n < n1; ++n) {{
    const __nv_bfloat16 *kr, *vr;
    if (n < n_ctx) {{
      const int rslot = (int)((lo + n) % WIN);
      kr = K + (unsigned long long)rslot * KVW + kh * HD + lane * 4;
      vr = V + (unsigned long long)rslot * KVW + kh * HD + lane * 4;
    }} else {{
      const unsigned long long rb = (unsigned long long)s * BLOCK + (unsigned long long)(n - n_ctx);
      kr = kb + rb * KVW + kh * HD + lane * 4;
      vr = vb + rb * KVW + kh * HD + lane * 4;
    }}
    float k0 = df2_bf(kr[0]), k1 = df2_bf(kr[1]), k2 = df2_bf(kr[2]), k3 = df2_bf(kr[3]);
    float v0 = df2_bf(vr[0]), v1 = df2_bf(vr[1]), v2 = df2_bf(vr[2]), v3 = df2_bf(vr[3]);

    #define _DF2_HEAD_STEP(qv, mm, ll, ac) do {{ \
      float d = qv[0]*k0 + qv[1]*k1 + qv[2]*k2 + qv[3]*k3; \
      for (int off = 16; off > 0; off >>= 1) d += __shfl_xor_sync(0xffffffffu, d, off); \
      float mn = fmaxf(mm, d); \
      float corr = __expf(mm - mn), pe = __expf(d - mn); \
      ll = ll * corr + pe; \
      ac[0] = ac[0] * corr + pe * v0; ac[1] = ac[1] * corr + pe * v1; \
      ac[2] = ac[2] * corr + pe * v2; ac[3] = ac[3] * corr + pe * v3; \
      mm = mn; \
    }} while (0)
    _DF2_HEAD_STEP(qv0, m0, l0, acc0);
    _DF2_HEAD_STEP(qv1, m1, l1, acc1);
    _DF2_HEAD_STEP(qv2, m2, l2, acc2);
    _DF2_HEAD_STEP(qv3, m3, l3, acc3);
    #undef _DF2_HEAD_STEP
  }}

  #define _DF2_HEAD_STORE(hi, mm, ll, ac) do {{ \
    const unsigned long long at = ((unsigned long long)r * QH + kh * 4 + hi) * CH + c; \
    float* pa = pacc + at * HD + lane * 4; \
    pa[0] = ac[0]; pa[1] = ac[1]; pa[2] = ac[2]; pa[3] = ac[3]; \
    if (lane == 0) {{ pm[at] = mm; pl[at] = ll; }} \
  }} while (0)
  _DF2_HEAD_STORE(0, m0, l0, acc0);
  _DF2_HEAD_STORE(1, m1, l1, acc1);
  _DF2_HEAD_STORE(2, m2, l2, acc2);
  _DF2_HEAD_STORE(3, m3, l3, acc3);
  #undef _DF2_HEAD_STORE
}}
"""

_DFLASH2_ATTN_TC_PART_TMPL = """
extern "C" __global__ void __launch_bounds__(64, 2) {name}(
    float* __restrict__ pm,
    float* __restrict__ pl,
    float* __restrict__ pacc,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ kb,
    const __nv_bfloat16* __restrict__ vb,
    const __nv_bfloat16* __restrict__ ring,
    const int* __restrict__ slot_meta) {{
  constexpr int QH = 32;
  constexpr int KVH = 8;
  constexpr int HD = 128;
  constexpr int KVW = KVH * HD;
  constexpr int WIN = 2048;
  constexpr int BLOCK = 8;
  constexpr int CH = {ch};
  constexpr int NLAYERS = 5;
  constexpr int LAYER = {layer};
  constexpr float SCALE = {scale}f;
  const float NEG_INF = __uint_as_float(0xFF800000u);

  const int s = blockIdx.x, kh = blockIdx.y, c = blockIdx.z;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gq = lane >> 2;
  const int lt = lane & 3;

  const int slot_id = slot_meta[s * 3 + 0];
  const long long start = (long long)slot_meta[s * 3 + 1];
  const long long from_p = (long long)slot_meta[s * 3 + 2];

  if (start < 0) {{
    if (tid < 32) {{
      int j = tid >> 2, g = tid & 3;
      unsigned long long at = ((unsigned long long)(s * BLOCK + j) * QH + kh * 4 + g) * CH + c;
      pm[at] = NEG_INF;
      pl[at] = 0.f;
    }}
    return;
  }}

  long long lo_min = start - (WIN - 1);
  if (lo_min < from_p) lo_min = from_p;
  if (lo_min < 0) lo_min = 0;
  const long long n_ctx = (start > lo_min) ? (start - lo_min) : 0;
  const long long T = n_ctx + BLOCK;
  long long L = (((T + CH - 1) / CH) + 31LL) & ~31LL;
  if (L < 32) L = 32;
  const long long n0 = (long long)c * L;
  const long long n1 = (n0 + L < T) ? (n0 + L) : T;
  if (n0 >= n1) {{
    if (tid < 32) {{
      int j = tid >> 2, g = tid & 3;
      unsigned long long at = ((unsigned long long)(s * BLOCK + j) * QH + kh * 4 + g) * CH + c;
      pm[at] = NEG_INF;
      pl[at] = 0.f;
    }}
    return;
  }}

  __shared__ __align__(16) __nv_bfloat16 sh_q[32][136];
  __shared__ __align__(16) __nv_bfloat16 sh_k[32][136];
  __shared__ __align__(16) __nv_bfloat16 sh_v[32][136];

  // Stage Q[32][128] scaled by 1/sqrt(128)
  #pragma unroll
  for (int idx = tid; idx < 512; idx += 64) {{
    int qr = idx >> 4;
    int dc = (idx & 15) * 8;
    int j = qr >> 2;
    int g = qr & 3;
    uint4 raw = *reinterpret_cast<const uint4*>(q + ((unsigned long long)(s * BLOCK + j) * QH + kh * 4 + g) * HD + dc);
    const __nv_bfloat162* src2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(&sh_q[qr][dc]);
    #pragma unroll
    for (int e = 0; e < 4; e++) {{
      float2 f = __bfloat1622float2(src2[e]);
      dst2[e] = __floats2bfloat162_rn(f.x * SCALE, f.y * SCALE);
    }}
  }}
  __syncthreads();

  const unsigned long long ring_base = (((unsigned long long)slot_id * NLAYERS + LAYER) * 2) * WIN * KVW;
  const __nv_bfloat16* K = ring + ring_base;
  const __nv_bfloat16* V = K + (unsigned long long)WIN * KVW;

  const int r0 = warp * 16 + gq;
  const int r1 = r0 + 8;
  long long lo0 = start + (r0 >> 2) - (WIN - 1);
  if (lo0 < from_p) lo0 = from_p;
  if (lo0 < 0) lo0 = 0;
  long long lo1 = start + (r1 >> 2) - (WIN - 1);
  if (lo1 < from_p) lo1 = from_p;
  if (lo1 < 0) lo1 = 0;

  float m0 = NEG_INF, l0 = 0.f;
  float m1 = NEG_INF, l1 = 0.f;
  float o[16][4];
  #pragma unroll
  for (int di = 0; di < 16; di++) o[di][0] = o[di][1] = o[di][2] = o[di][3] = 0.f;

  for (long long kb_i = n0; kb_i < n1; kb_i += 32) {{
    int k_cnt = (int)((n1 - kb_i > 32) ? 32 : (n1 - kb_i));
    #pragma unroll
    for (int idx = tid; idx < 512; idx += 64) {{
      int kr = idx >> 4;
      int dc = (idx & 15) * 8;
      if (kr < k_cnt) {{
        long long ni_k = kb_i + kr;
        if (ni_k < n_ctx) {{
          int rslot = (int)((lo_min + ni_k) % WIN);
          unsigned long long off = (unsigned long long)rslot * KVW + kh * HD + dc;
          *reinterpret_cast<uint4*>(&sh_k[kr][dc]) = *reinterpret_cast<const uint4*>(K + off);
          *reinterpret_cast<uint4*>(&sh_v[kr][dc]) = *reinterpret_cast<const uint4*>(V + off);
        }} else {{
          unsigned long long rb = (unsigned long long)s * BLOCK + (unsigned long long)(ni_k - n_ctx);
          unsigned long long off = rb * KVW + kh * HD + dc;
          *reinterpret_cast<uint4*>(&sh_k[kr][dc]) = *reinterpret_cast<const uint4*>(kb + off);
          *reinterpret_cast<uint4*>(&sh_v[kr][dc]) = *reinterpret_cast<const uint4*>(vb + off);
        }}
      }} else {{
        *reinterpret_cast<uint4*>(&sh_k[kr][dc]) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&sh_v[kr][dc]) = make_uint4(0u, 0u, 0u, 0u);
      }}
    }}
    __syncthreads();

    float s_acc[4][4];
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) s_acc[ni][0] = s_acc[ni][1] = s_acc[ni][2] = s_acc[ni][3] = 0.f;

    #pragma unroll
    for (int kstep = 0; kstep < 8; kstep++) {{
      unsigned int a0, a1, a2, a3;
      ldmatrix_x4(a0, a1, a2, a3, &sh_q[warp * 16 + (lane & 15)][kstep * 16 + ((lane >> 4) * 8)]);
      #pragma unroll
      for (int ni = 0; ni < 4; ni++) {{
        unsigned int b0, b1;
        ldmatrix_x2(b0, b1, &sh_k[ni * 8 + (lane & 7)][kstep * 16 + (((lane >> 3) & 1) * 8)]);
        tc_mma_m16n8k16(s_acc[ni], a0, a1, a2, a3, b0, b1);
      }}
    }}

    if (k_cnt < 32 || kb_i < 8) {{
      #pragma unroll
      for (int ni = 0; ni < 4; ni++) {{
        int kc0 = ni * 8 + 2 * lt;
        int kc1 = kc0 + 1;
        long long n_k0 = kb_i + kc0;
        long long n_k1 = kb_i + kc1;
        if (kc0 >= k_cnt || (n_k0 < n_ctx && lo_min + n_k0 < lo0)) s_acc[ni][0] = NEG_INF;
        if (kc1 >= k_cnt || (n_k1 < n_ctx && lo_min + n_k1 < lo0)) s_acc[ni][1] = NEG_INF;
        if (kc0 >= k_cnt || (n_k0 < n_ctx && lo_min + n_k0 < lo1)) s_acc[ni][2] = NEG_INF;
        if (kc1 >= k_cnt || (n_k1 < n_ctx && lo_min + n_k1 < lo1)) s_acc[ni][3] = NEG_INF;
      }}
    }}

    float rm0 = fmaxf(fmaxf(fmaxf(s_acc[0][0], s_acc[0][1]), fmaxf(s_acc[1][0], s_acc[1][1])),
                      fmaxf(fmaxf(s_acc[2][0], s_acc[2][1]), fmaxf(s_acc[3][0], s_acc[3][1])));
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
    float rm1 = fmaxf(fmaxf(fmaxf(s_acc[0][2], s_acc[0][3]), fmaxf(s_acc[1][2], s_acc[1][3])),
                      fmaxf(fmaxf(s_acc[2][2], s_acc[2][3]), fmaxf(s_acc[3][2], s_acc[3][3])));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

    bool hk0 = (rm0 > -1e29f);
    bool hk1 = (rm1 > -1e29f);
    float m0_new = hk0 ? ((l0 > 0.f) ? fmaxf(m0, rm0) : rm0) : m0;
    float m1_new = hk1 ? ((l1 > 0.f) ? fmaxf(m1, rm1) : rm1) : m1;
    float alpha0 = (hk0 && l0 > 0.f) ? __expf(m0 - m0_new) : 1.f;
    float alpha1 = (hk1 && l1 > 0.f) ? __expf(m1 - m1_new) : 1.f;

    float p[4][4];
    float rl0 = 0.f, rl1 = 0.f;
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) {{
      p[ni][0] = (hk0 && s_acc[ni][0] > -1e29f) ? __expf(s_acc[ni][0] - m0_new) : 0.f;
      p[ni][1] = (hk0 && s_acc[ni][1] > -1e29f) ? __expf(s_acc[ni][1] - m0_new) : 0.f;
      p[ni][2] = (hk1 && s_acc[ni][2] > -1e29f) ? __expf(s_acc[ni][2] - m1_new) : 0.f;
      p[ni][3] = (hk1 && s_acc[ni][3] > -1e29f) ? __expf(s_acc[ni][3] - m1_new) : 0.f;
      rl0 += p[ni][0] + p[ni][1];
      rl1 += p[ni][2] + p[ni][3];
    }}
    rl0 += __shfl_xor_sync(0xffffffffu, rl0, 1);
    rl0 += __shfl_xor_sync(0xffffffffu, rl0, 2);
    rl1 += __shfl_xor_sync(0xffffffffu, rl1, 1);
    rl1 += __shfl_xor_sync(0xffffffffu, rl1, 2);
    l0 = l0 * alpha0 + rl0;
    l1 = l1 * alpha1 + rl1;
    m0 = m0_new;
    m1 = m1_new;

    #pragma unroll
    for (int di = 0; di < 16; di++) {{
      o[di][0] *= alpha0; o[di][1] *= alpha0;
      o[di][2] *= alpha1; o[di][3] *= alpha1;
    }}

    unsigned int pa[2][4];
    #pragma unroll
    for (int kstep = 0; kstep < 2; kstep++) {{
      pa[kstep][0] = tc_pack_bf16x2(p[kstep * 2][0], p[kstep * 2][1]);
      pa[kstep][1] = tc_pack_bf16x2(p[kstep * 2][2], p[kstep * 2][3]);
      pa[kstep][2] = tc_pack_bf16x2(p[kstep * 2 + 1][0], p[kstep * 2 + 1][1]);
      pa[kstep][3] = tc_pack_bf16x2(p[kstep * 2 + 1][2], p[kstep * 2 + 1][3]);
    }}

    #pragma unroll
    for (int di = 0; di < 16; di++) {{
      int dn = di * 8 + gq;
      #pragma unroll
      for (int kstep = 0; kstep < 2; kstep++) {{
        int r_lo = kstep * 16 + 2 * lt;
        int r_hi = r_lo + 8;
        unsigned int b0 = static_cast<unsigned int>(*reinterpret_cast<const unsigned short*>(&sh_v[r_lo][dn])) |
                          (static_cast<unsigned int>(*reinterpret_cast<const unsigned short*>(&sh_v[r_lo + 1][dn])) << 16);
        unsigned int b1 = static_cast<unsigned int>(*reinterpret_cast<const unsigned short*>(&sh_v[r_hi][dn])) |
                          (static_cast<unsigned int>(*reinterpret_cast<const unsigned short*>(&sh_v[r_hi + 1][dn])) << 16);
        tc_mma_m16n8k16(o[di], pa[kstep][0], pa[kstep][1], pa[kstep][2], pa[kstep][3], b0, b1);
      }}
    }}
    if (kb_i + 32 < n1) __syncthreads();
  }}

  const unsigned long long at0 = ((unsigned long long)(s * BLOCK + (r0 >> 2)) * QH + kh * 4 + (r0 & 3)) * CH + c;
  if (l0 > 0.f) {{
    #pragma unroll
    for (int di = 0; di < 16; di++) {{
      *reinterpret_cast<float2*>(&pacc[at0 * HD + di * 8 + 2 * lt]) = make_float2(o[di][0], o[di][1]);
    }}
    if (lt == 0) {{ pm[at0] = m0; pl[at0] = l0; }}
  }} else if (lt == 0) {{
    pm[at0] = NEG_INF; pl[at0] = 0.f;
  }}

  const unsigned long long at1 = ((unsigned long long)(s * BLOCK + (r1 >> 2)) * QH + kh * 4 + (r1 & 3)) * CH + c;
  if (l1 > 0.f) {{
    #pragma unroll
    for (int di = 0; di < 16; di++) {{
      *reinterpret_cast<float2*>(&pacc[at1 * HD + di * 8 + 2 * lt]) = make_float2(o[di][2], o[di][3]);
    }}
    if (lt == 0) {{ pm[at1] = m1; pl[at1] = l1; }}
  }} else if (lt == 0) {{
    pm[at1] = NEG_INF; pl[at1] = 0.f;
  }}
}}
"""

_DFLASH2_ATTN_MERGE_TMPL = """
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out,
    const float* __restrict__ pm,
    const float* __restrict__ pl,
    const float* __restrict__ pacc) {{
  constexpr int QH = 32;
  constexpr int HD = 128;
  constexpr int CH = {ch};
  const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  const unsigned long long base = ((unsigned long long)r * QH + h) * CH;
  const float NEG_INF = __uint_as_float(0xFF800000u);
  float m = NEG_INF;
  #pragma unroll
  for (int c = 0; c < CH; ++c) m = fmaxf(m, pm[base + c]);
  float l = 0.f, a = 0.f;
  if (m > NEG_INF) {{
    #pragma unroll
    for (int c = 0; c < CH; ++c) {{
      float lc = pl[base + c];
      if (lc > 0.f) {{
        float w = __expf(pm[base + c] - m);
        l += lc * w;
        a += pacc[(base + c) * HD + d] * w;
      }}
    }}
  }}
  out[(unsigned long long)r * QH * HD + h * HD + d] = (l > 0.f) ? (a / l) : 0.f;
}}
"""

def cuda_dflash2_attn(q_bf16:Tensor, kb_bf16:Tensor, vb_bf16:Tensor, ring_bf16:Tensor,
                      slot_meta_i32:Tensor, layer_idx:int) -> Tensor:
  M = int(q_bf16.shape[0])
  assert M % 8 == 0 and 0 <= layer_idx < 5
  S = M // 8
  dev = q_bf16.device
  assert isinstance(dev, str)
  use_tc = bool(getenv("DFLASH2_ATTN_TC", 1))
  if use_tc:
    ch_env = getenv("DFLASH2_ATTN_CH", 0)
    ch = ch_env if ch_env > 0 else (12 if S == 1 else (6 if S == 2 else (2 if S >= 6 else 4)))
    name_p = f"cuda_dflash2_attn_tc_part_l{layer_idx}_c{ch}"
    src_p = _TC_MMA_HELPER + _DFLASH2_ATTN_TC_PART_TMPL.format(name=name_p, layer=layer_idx, ch=ch, scale=repr(1.0 / math.sqrt(128.0)))
    part_threads = 64
  else:
    ch = 16
    name_p = f"cuda_dflash2_attn_part_l{layer_idx}"
    src_p = _DFLASH2_ATTN_PART_TMPL.format(name=name_p, layer=layer_idx, scale=repr(1.0 / math.sqrt(128.0)))
    part_threads = 256
  lib_p = _compile_cuda(dev, name_p, src_p)
  est_p = Estimates(ops=S * 8 * 32 * 2048 * 256, mem=S * 2048 * 8 * 128 * 4)
  pm = Tensor.empty((M, 32, ch), dtype=dtypes.float32, device=dev)
  pl = Tensor.empty((M, 32, ch), dtype=dtypes.float32, device=dev)
  pacc = Tensor.empty((M, 32, ch, 128), dtype=dtypes.float32, device=dev)

  def fxn_p(pmu:UOp, plu:UOp, pau:UOp, qu:UOp, kbu:UOp, vbu:UOp, ru:UOp, smu:UOp) -> UOp:
    lidx = UOp.special(part_threads, "lidx0")
    gidx0 = UOp.special(S, "gidx0")
    gidx1 = UOp.special(8, "gidx1")
    gidx2 = UOp.special(ch, "gidx2")
    sink = UOp.sink(pmu.base, plu.base, pau.base, qu.base, kbu.base, vbu.base, ru.base, smu.base,
                    lidx, gidx0, gidx1, gidx2, arg=KernelInfo(name=name_p, estimates=est_p))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src_p), UOp(Ops.BINARY, arg=lib_p)))

  res_p = pm.custom_kernel(pl, pacc, q_bf16, kb_bf16, vb_bf16, ring_bf16, slot_meta_i32, fxn=fxn_p)

  name_m = f"cuda_dflash2_attn_merge_c{ch}"
  src_m = _DFLASH2_ATTN_MERGE_TMPL.format(name=name_m, ch=ch)
  lib_m = _compile_cuda(dev, name_m, src_m)
  est_m = Estimates(ops=M * 32 * 128 * ch * 2, mem=M * 32 * ch * 128 * 4)
  out = Tensor.empty((M, 4096), dtype=dtypes.float32, device=dev)

  def fxn_m(ou:UOp, pmu:UOp, plu:UOp, pau:UOp) -> UOp:
    lidx = UOp.special(128, "lidx0")
    gidx0 = UOp.special(M, "gidx0")
    gidx1 = UOp.special(32, "gidx1")
    sink = UOp.sink(ou.base, pmu.base, plu.base, pau.base, lidx, gidx0, gidx1, arg=KernelInfo(name=name_m, estimates=est_m))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src_m), UOp(Ops.BINARY, arg=lib_m)))

  return out.custom_kernel(res_p[0], res_p[1], res_p[2], fxn=fxn_m)[0]


_DFLASH2_TOP16_HELPER = """
__device__ __forceinline__ bool df2_better(float a, int ia, float b, int ib) {{
  return a > b || (a == b && ia < ib);
}}

__device__ void df2_take_best(float* sv, int* si, int n, float* rv, int* ri, float* outv, int* outi) {{
  float bv = __uint_as_float(0xFF800000u);
  int bi = 0x7fffffff, bs = -1;
  for (int j = threadIdx.x; j < n; j += blockDim.x) {{
    if (df2_better(sv[j], si[j], bv, bi)) {{
      bv = sv[j]; bi = si[j]; bs = j;
    }}
  }}
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {{
    float ov = __shfl_xor_sync(0xffffffffu, bv, o);
    int oi = __shfl_xor_sync(0xffffffffu, bi, o);
    int os = __shfl_xor_sync(0xffffffffu, bs, o);
    if (df2_better(ov, oi, bv, bi)) {{
      bv = ov; bi = oi; bs = os;
    }}
  }}
  const int w = threadIdx.x >> 5;
  if ((threadIdx.x & 31) == 0) {{
    rv[w] = bv; ri[w] = bi; ri[8 + w] = bs;
  }}
  __syncthreads();
  if (threadIdx.x == 0) {{
    int best = 0;
    for (int k = 1; k < 8; ++k) {{
      if (df2_better(rv[k], ri[k], rv[best], ri[best])) best = k;
    }}
    *outv = rv[best];
    *outi = ri[best];
    if (ri[8 + best] >= 0) sv[ri[8 + best]] = __uint_as_float(0xFF800000u);
  }}
  __syncthreads();
}}
"""

_DFLASH2_TOP16_PART_TMPL = _DFLASH2_TOP16_HELPER + """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ pv,
    int* __restrict__ pi,
    const float* __restrict__ logits) {{
  constexpr int CHUNK_COLS = 4096;
  constexpr int TOP = 16;
  constexpr int V_PAD = {v_pad};
  constexpr int V_REAL = {v_real};
  __shared__ float sv[CHUNK_COLS];
  __shared__ int si[CHUNK_COLS];
  __shared__ float rv[8];
  __shared__ int ri[16];
  const int r = blockIdx.x;
  const int c0 = blockIdx.y * CHUNK_COLS;
  int n = V_REAL - c0;
  if (n > CHUNK_COLS) n = CHUNK_COLS;
  if (n < 0) n = 0;
  const float* row = logits + (unsigned long long)r * V_PAD + c0;
  for (int j = threadIdx.x; j < n; j += 256) {{
    sv[j] = row[j];
    si[j] = c0 + j;
  }}
  __syncthreads();
  const unsigned long long base = ((unsigned long long)r * gridDim.y + blockIdx.y) * TOP;
  for (int t = 0; t < TOP; ++t) df2_take_best(sv, si, n, rv, ri, pv + base + t, pi + base + t);
}}
"""

_DFLASH2_TOP16_MERGE_TMPL = _DFLASH2_TOP16_HELPER + """
extern "C" __global__ void __launch_bounds__(256) {name}(
    int* __restrict__ cand,
    const float* __restrict__ pv,
    const int* __restrict__ pi{s2f_param}) {{
  constexpr int CHUNKS = {chunks};
  constexpr int TOP = 16;
  constexpr int N = CHUNKS * TOP;
  __shared__ float sv[64 * TOP];
  __shared__ int si[64 * TOP];
  __shared__ float rv[8];
  __shared__ int ri[16];
  __shared__ float ov[TOP];
  __shared__ int oi[TOP];
  const int r = blockIdx.x;
  for (int j = threadIdx.x; j < N; j += 256) {{
    sv[j] = pv[(unsigned long long)r * N + j];
    si[j] = pi[(unsigned long long)r * N + j];
  }}
  __syncthreads();
  for (int t = 0; t < TOP; ++t) df2_take_best(sv, si, N, rv, ri, ov + t, oi + t);
  if (threadIdx.x < TOP) {{
    cand[(unsigned long long)r * 2 * TOP + threadIdx.x] = {id_map_expr};
    cand[(unsigned long long)r * 2 * TOP + TOP + threadIdx.x] = __float_as_int(ov[threadIdx.x]);
  }}
}}
"""

_DFLASH2_SELECT_RAW_TMPL = """
#include <cuda_bf16.h>
__device__ __forceinline__ unsigned long long df2_kmix(unsigned long long x) {{
  x ^= x >> 30;
  x *= 0xBF58476D1CE4E5B9ull;
  x ^= x >> 27;
  x *= 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}}
__device__ __forceinline__ float df2_race_u(unsigned long long seed, unsigned int pos, unsigned int id) {{
  unsigned long long x = df2_kmix(seed + 0x9E3779B97F4A7C15ull);
  x = df2_kmix(x ^ ((unsigned long long)pos * 0xD1B54A32D192ED03ull));
  x = df2_kmix(x ^ (unsigned long long)id);
  float u = (float((unsigned int)(x >> 40)) + 0.5f) * (1.0f / 16777216.0f);
  return fminf(u, __uint_as_float(0x3F7FFFFFu));
}}

extern "C" __global__ void __launch_bounds__(256) {name}(
    int* __restrict__ walks,
    float* __restrict__ chances,{cand_out_params}
    const int* __restrict__ anchors,
    const int* __restrict__ cand,
    const float* __restrict__ g,
    const __nv_bfloat16* __restrict__ pred,
    const __nv_bfloat16* __restrict__ succ,
    const int* __restrict__ keys) {{
  constexpr int BLOCK = 8;
  constexpr int DEPTH = 7;
  constexpr int RANK = 256;
  constexpr int TOP = 16;
  constexpr float CAP = {cap}f;
  constexpr int OUT_CAND = {out_cand};
  constexpr int BV_CTX_CH = {bv_ctx_ch};
  __shared__ float pg[RANK];
  __shared__ float sc[TOP];
  __shared__ float q_sh[TOP];
  __shared__ int prev_s;
  const int s = blockIdx.x, tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
  int* walk = walks + s * BLOCK;
  float* ch = chances + s * BLOCK;
  const int anchor = anchors[s];
  if (anchor < 0) {{
    if (tid < BLOCK) {{ walk[tid] = 0; ch[tid] = 0.0f; }}
    {cand_zero_stmt}
    return;
  }}
  if (tid == 0) {{
    prev_s = anchor;
    walk[0] = anchor;
    ch[0] = 1.0f;
  }}
  __syncthreads();

  unsigned long long seed = ((unsigned long long)(unsigned int)keys[s * 4 + 1] << 32) | (unsigned long long)(unsigned int)keys[s * 4 + 0];
  float inv_t = __int_as_float(keys[s * 4 + 2]);
  unsigned int first_pos = (unsigned int)keys[s * 4 + 3];

  for (int t = 1; t < BLOCK; ++t) {{
    const int r = s * DEPTH + (t - 1);
    const int prev = prev_s;
    pg[tid] = __bfloat162float(pred[(unsigned long long)prev * RANK + tid]) * g[(unsigned long long)r * RANK + tid];
    __syncthreads();
    for (int k = 0; k < 2; ++k) {{
      const int c = w * 2 + k;
      const int id = cand[(unsigned long long)r * 2 * TOP + c];
      const __nv_bfloat16* S_ptr = succ + (unsigned long long)id * RANK;
      float d = 0.f;
      for (int i = lane; i < RANK; i += 32) d += pg[i] * __bfloat162float(S_ptr[i]);
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
      if (lane == 0) sc[c] = __int_as_float(cand[(unsigned long long)r * 2 * TOP + TOP + c]) + d;
    }}
    __syncthreads();
    if (tid == 0) {{
      int best = 0;
      if (inv_t > 0.0f) {{
        float bestv = __uint_as_float(0xFF800000u);
        for (int c = 0; c < TOP; ++c) {{
          unsigned int id = (unsigned int)cand[(unsigned long long)r * 2 * TOP + c];
          float v = CAP * tanhf(sc[c] / CAP) * inv_t - logf(-logf(df2_race_u(seed, first_pos + (unsigned int)(t - 1), id)));
          if (v > bestv) {{ bestv = v; best = c; }}
        }}
      }} else {{
        for (int c = 1; c < TOP; ++c) {{
          if (sc[c] > sc[best]) best = c;
        }}
      }}
      float scale_t = (inv_t > 0.0f) ? inv_t : 1.0f;
      float max_s = -1e38f;
      float scaled[TOP];
      for (int c = 0; c < TOP; ++c) {{
        scaled[c] = CAP * tanhf(sc[c] / CAP) * scale_t;
        if (scaled[c] > max_s) max_s = scaled[c];
      }}
      float z = 0.0f;
      for (int c = 0; c < TOP; ++c) {{
        scaled[c] = expf(scaled[c] - max_s);
        z += scaled[c];
      }}
      float inv_z = 1.0f / z;
      for (int c = 0; c < TOP; ++c) q_sh[c] = scaled[c] * inv_z;
      int id = cand[(unsigned long long)r * 2 * TOP + best];
      walk[t] = id;
      if (BV_CTX_CH) {{
        float h_max = -1e38f;
        float h_sc[TOP];
        for (int c = 0; c < TOP; ++c) {{
          h_sc[c] = CAP * tanhf(__int_as_float(cand[(unsigned long long)r * 2 * TOP + TOP + c]) / CAP) * scale_t;
          if (h_sc[c] > h_max) h_max = h_sc[c];
        }}
        float hz = 0.0f;
        float hz2 = 0.0f;
        for (int c = 0; c < TOP; ++c) {{
          float e = expf(h_sc[c] - h_max);
          hz += e;
          hz2 += e * e;
        }}
        ch[t] = (inv_t > 0.0f) ? (hz2 / (hz * hz)) : (1.0f / hz);
      }} else {{
        ch[t] = q_sh[best];
      }}
      prev_s = id;
    }}
    __syncthreads();
    {cand_store_stmt}
  }}
}}
"""
_DFLASH2_SELECT_TMPL = (_DFLASH2_SELECT_RAW_TMPL
  .replace("{out_cand}", "0").replace("{bv_ctx_ch}", "0").replace("{cand_out_params}", "")
  .replace("{cand_zero_stmt}", "").replace("{cand_store_stmt}", ""))

def cuda_dflash2_top16_select(logits_f32:Tensor, g_f32:Tensor, anchors_i32:Tensor,
                              pred_bf16:Tensor, succ_bf16:Tensor, keys_i32:Tensor,
                              vocab_size:int=200058, cap:float=30.0,
                              walks_buf:Tensor|None=None, chances_buf:Tensor|None=None,
                              cand_ids_buf:Tensor|None=None, cand_probs_buf:Tensor|None=None,
                              short_to_full:Tensor|None=None, bv_ctx_chances:bool=False):
  R, v_pad = int(logits_f32.shape[0]), int(logits_f32.shape[1])
  assert R % 7 == 0 and int(g_f32.shape[0]) == R and int(g_f32.shape[1]) == 256
  S = R // 7
  chunks = ceildiv(vocab_size, 4096)
  assert chunks <= 64
  dev = logits_f32.device
  assert isinstance(dev, str)

  name_p = f"cuda_dflash2_top16_part_{v_pad}_{vocab_size}"
  src_p = _DFLASH2_TOP16_PART_TMPL.format(name=name_p, v_pad=v_pad, v_real=vocab_size)
  lib_p = _compile_cuda(dev, name_p, src_p)
  est_p = Estimates(ops=R * vocab_size * 16, mem=R * vocab_size * 4)
  lg_c = _as_contig(logits_f32, dtypes.float32)
  pv = Tensor.empty((R, chunks, 16), dtype=dtypes.float32, device=dev)
  pi = Tensor.empty((R, chunks, 16), dtype=dtypes.int32, device=dev)

  def fxn_p(pvu:UOp, piu:UOp, lgu:UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(R, "gidx0")
    gidx1 = UOp.special(chunks, "gidx1")
    sink = UOp.sink(pvu.base, piu.base, lgu.base, lidx, gidx0, gidx1, arg=KernelInfo(name=name_p, estimates=est_p))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src_p), UOp(Ops.BINARY, arg=lib_p)))

  res_p = pv.custom_kernel(pi, lg_c, fxn=fxn_p)

  has_s2f = short_to_full is not None
  name_m = f"cuda_dflash2_top16_merge_{chunks}" + ("_s2f" if has_s2f else "")
  s2f_param = ",\n    const int* __restrict__ short_to_full" if has_s2f else ""
  id_map_expr = "short_to_full[oi[threadIdx.x]]" if has_s2f else "oi[threadIdx.x]"
  src_m = _DFLASH2_TOP16_MERGE_TMPL.format(name=name_m, chunks=chunks, s2f_param=s2f_param, id_map_expr=id_map_expr)
  lib_m = _compile_cuda(dev, name_m, src_m)
  est_m = Estimates(ops=R * chunks * 256, mem=R * chunks * 16 * 8)
  cand = Tensor.empty((R, 32), dtype=dtypes.int32, device=dev)
  extra_m: list[Tensor] = [_as_contig(short_to_full, dtypes.int32)] if has_s2f and short_to_full is not None else []

  def fxn_m(*uops:UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(R, "gidx0")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, arg=KernelInfo(name=name_m, estimates=est_m))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src_m), UOp(Ops.BINARY, arg=lib_m)))

  cand_out = cand.custom_kernel(res_p[0], res_p[1], *extra_m, fxn=fxn_m)[0]

  out_cand = int(cand_ids_buf is not None and cand_probs_buf is not None)
  bv_ctx_ch = int(bv_ctx_chances)
  name_s = f"cuda_dflash2_select_{int(cap * 10)}" + ("_c1" if out_cand else "") + ("_bvch" if bv_ctx_ch else "")
  cand_out_params = "\n    int* __restrict__ cand_ids,\n    float* __restrict__ cand_probs," if out_cand else ""
  cand_zero_stmt = ("if (tid < DEPTH * TOP) { cand_ids[(unsigned long long)s * DEPTH * TOP + tid] = 0; "
                    "cand_probs[(unsigned long long)s * DEPTH * TOP + tid] = 0.0f; }") if out_cand else ""
  cand_store_stmt = ("if (tid < TOP) { cand_ids[(unsigned long long)r * TOP + tid] = cand[(unsigned long long)r * 2 * TOP + tid]; "
                     "cand_probs[(unsigned long long)r * TOP + tid] = q_sh[tid]; }") if out_cand else ""
  src_s = _DFLASH2_SELECT_RAW_TMPL.format(
    name=name_s, cap=repr(float(cap)), out_cand=out_cand, bv_ctx_ch=bv_ctx_ch, cand_out_params=cand_out_params,
    cand_zero_stmt=cand_zero_stmt, cand_store_stmt=cand_store_stmt)
  lib_s = _compile_cuda(dev, name_s, src_s)
  est_s = Estimates(ops=S * 7 * 16 * 256 * 2, mem=S * 7 * 17 * 256 * 2)
  g_c = _as_contig(g_f32, dtypes.float32)
  walks = walks_buf if walks_buf is not None else Tensor.empty((S, 8), dtype=dtypes.int32, device=dev)
  chances = chances_buf if chances_buf is not None else Tensor.empty((S, 8), dtype=dtypes.float32, device=dev)

  if out_cand:
    assert cand_ids_buf is not None and cand_probs_buf is not None
    def fxn_sc(wu:UOp, chu:UOp, ciu:UOp, cpu:UOp, au:UOp, cu:UOp, gu:UOp, pru:UOp, suu:UOp, ku:UOp) -> UOp:
      lidx = UOp.special(256, "lidx0")
      gidx0 = UOp.special(S, "gidx0")
      sink = UOp.sink(wu.base, chu.base, ciu.base, cpu.base, au.base, cu.base, gu.base, pru.base, suu.base, ku.base,
                      lidx, gidx0, arg=KernelInfo(name=name_s, estimates=est_s))
      return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src_s), UOp(Ops.BINARY, arg=lib_s)))
    res_s = walks.custom_kernel(chances, cand_ids_buf, cand_probs_buf, anchors_i32, cand_out, g_c, pred_bf16, succ_bf16, keys_i32, fxn=fxn_sc)
    return res_s[0], res_s[1], res_s[2], res_s[3]

  def fxn_s(wu:UOp, chu:UOp, au:UOp, cu:UOp, gu:UOp, pru:UOp, suu:UOp, ku:UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(S, "gidx0")
    sink = UOp.sink(wu.base, chu.base, au.base, cu.base, gu.base, pru.base, suu.base, ku.base,
                    lidx, gidx0, arg=KernelInfo(name=name_s, estimates=est_s))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src_s), UOp(Ops.BINARY, arg=lib_s)))

  res_s = walks.custom_kernel(chances, anchors_i32, cand_out, g_c, pred_bf16, succ_bf16, keys_i32, fxn=fxn_s)
  return res_s[0], res_s[1]


# ==============================================================================
# TinyEagle: 1-Layer Autoregressive Drafter Kernels (EAGLE-3 / TinyGrad-native)
# ==============================================================================

_EAGLE_EH_FUSE_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ out,
    const float* __restrict__ emb,
    const float* __restrict__ h,
    const float* __restrict__ enorm,
    const float* __restrict__ hnorm) {{
  constexpr int D = {D};
  constexpr float EPS = {eps}f;
  int r = blockIdx.x;
  int tid = threadIdx.x;
  const float* er = emb + (unsigned long long)r * D;
  const float* hr = h + (unsigned long long)r * D;
  float* orow = out + (unsigned long long)r * (2 * D);
  float sse = 0.0f, ssh = 0.0f;
  for (int i = tid; i < D; i += 256) {{
    float ve = er[i], vh = hr[i];
    sse = fmaf(ve, ve, sse);
    ssh = fmaf(vh, vh, ssh);
  }}
  int lane = tid & 31, warp = tid >> 5;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {{
    sse += __shfl_xor_sync(0xffffffffu, sse, off);
    ssh += __shfl_xor_sync(0xffffffffu, ssh, off);
  }}
  __shared__ float sh_e[8], sh_h[8];
  if (lane == 0) {{ sh_e[warp] = sse; sh_h[warp] = ssh; }}
  __syncthreads();
  if (warp == 0) {{
    sse = (lane < 8) ? sh_e[lane] : 0.0f;
    ssh = (lane < 8) ? sh_h[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {{
      sse += __shfl_xor_sync(0xffffffffu, sse, off);
      ssh += __shfl_xor_sync(0xffffffffu, ssh, off);
    }}
    if (lane == 0) {{
      sh_e[0] = rsqrtf(sse * (1.0f / D) + EPS);
      sh_h[0] = rsqrtf(ssh * (1.0f / D) + EPS);
    }}
  }}
  __syncthreads();
  float inve = sh_e[0], invh = sh_h[0];
  for (int i = tid; i < D; i += 256) {{
    orow[i]     = er[i] * inve * enorm[i];
    orow[D + i] = hr[i] * invh * hnorm[i];
  }}
}}
"""


def cuda_eagle_eh_fuse(emb:Tensor, h:Tensor, enorm:Tensor, hnorm:Tensor, eps:float=1e-6) -> Tensor:
  dev = emb.device
  assert isinstance(dev, str)
  D = int(emb.shape[-1])
  R = int(emb.numel()) // D
  name = f"cuda_eagle_eh_fuse_{D}"
  src = _EAGLE_EH_FUSE_TMPL.format(name=name, D=D, eps=repr(float(eps)))
  lib = _compile_cuda(dev, name, src)
  est = Estimates(ops=R * D * 8, mem=R * D * 16 + D * 8)
  out = Tensor.empty((R, 2 * D), dtype=dtypes.float32, device=dev)
  e_c = _as_contig(emb, dtypes.float32)
  h_c = _as_contig(h, dtypes.float32)
  def fxn(ou:UOp, eu:UOp, hu:UOp, enu:UOp, hnu:UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(R, "gidx0")
    sink = UOp.sink(ou.base, eu.base, hu.base, enu.base, hnu.base, lidx, gidx0, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))
  return out.custom_kernel(e_c, h_c, enorm, hnorm, fxn=fxn)[0]


_EAGLE_KV_INGEST_TMPL = """
#include <cuda_bf16.h>
extern "C" __global__ void __launch_bounds__(128) {name}(
    __nv_bfloat16* __restrict__ ring_bf16,
    const float* __restrict__ kv_in,
    const float* __restrict__ k_norm,
    const int* __restrict__ meta) {{
  // meta (batch=0): [slot_id, start_pos, n_tok, 0]
  // meta (batch=1): [slot_0, start_0, n_0, slot_1, start_1, n_1, ...] with row_stride=ROW_STRIDE
  constexpr int BATCHED = {batched};
  constexpr int ROW_STRIDE = {row_stride};
  constexpr int H_KV = 8;
  constexpr int HD = 128;
  constexpr int WIN = 2048;
  constexpr float EPS = {eps}f;
  constexpr float LOG_THETA_OVER_128 = {log_theta_over_128}f;

  int hkv = blockIdx.x;
  int t = blockIdx.y;
  int si = BATCHED ? blockIdx.z : 0;
  int slot = meta[si * (BATCHED ? 3 : 4) + 0];
  int sp   = meta[si * (BATCHED ? 3 : 4) + 1];
  int ntok = meta[si * (BATCHED ? 3 : 4) + 2];
  if (t >= ntok) return;

  int tid = threadIdx.x;  // 0..127
  int row = si * ROW_STRIDE + t;
  const float* kp = kv_in + (unsigned long long)row * 2048 + hkv * HD;
  const float* vp = kv_in + (unsigned long long)row * 2048 + 1024 + hkv * HD;

  float kv = kp[tid];
  float ss = kv * kv;
  int lane = tid & 31, warp = tid >> 5;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
  __shared__ float sh_ss[4];
  __shared__ float sh_k[128];
  if (lane == 0) sh_ss[warp] = ss;
  __syncthreads();
  float tot = sh_ss[0] + sh_ss[1] + sh_ss[2] + sh_ss[3];
  sh_k[tid] = kv * rsqrtf(tot * (1.0f / HD) + EPS) * k_norm[tid];
  __syncthreads();

  int pos = sp + t;
  int half_i = (tid < 64) ? tid : (tid - 64);
  float inv_f = __expf(-(float)(2 * half_i) * LOG_THETA_OVER_128);
  float ang = (float)pos * inv_f;
  float k_cyc = rintf(ang * 0.15915494309189535f);
  ang = fmaf(-k_cyc, 6.2831854820251465f, ang);
  float sn, cs;
  __sincosf(ang, &sn, &cs);
  float k_rot = (tid < 64) ? (sh_k[half_i] * cs - sh_k[half_i + 64] * sn)
                           : (sh_k[half_i + 64] * cs + sh_k[half_i] * sn);
  int rpos = pos & (WIN - 1);
  unsigned long long slice = (unsigned long long)WIN * H_KV * HD;
  unsigned long long base = (unsigned long long)slot * 2 * slice + ((unsigned long long)rpos * H_KV + hkv) * HD + tid;
  ring_bf16[base]         = __float2bfloat16_rn(k_rot);
  ring_bf16[base + slice] = __float2bfloat16_rn(vp[tid]);
}}
"""


def cuda_eagle_kv_ingest(kv_f32:Tensor, k_norm:Tensor, ring_bf16:Tensor, meta_i32:Tensor,
                         max_t:int, n_slots:int=1, batched:bool=False,
                         eps:float=1e-6, theta:float=1000000.0) -> Tensor:
  dev = kv_f32.device
  assert isinstance(dev, str)
  name = f"cuda_eagle_kv_ingest_b{int(batched)}_{max_t}_{n_slots}"
  src = _EAGLE_KV_INGEST_TMPL.format(name=name, batched=int(batched), row_stride=max_t,
                                     eps=repr(float(eps)), log_theta_over_128=repr(float(math.log(float(theta)) / 128.0)))
  lib = _compile_cuda(dev, name, src)
  est = Estimates(ops=n_slots * max_t * 8 * 128 * 8, mem=n_slots * max_t * 2048 * 6)
  kv_c = _as_contig(kv_f32, dtypes.float32)
  def fxn(ru:UOp, kvu:UOp, knu:UOp, mu:UOp) -> UOp:
    lidx = UOp.special(128, "lidx0")
    gidx0 = UOp.special(8, "gidx0")
    gidx1 = UOp.special(max_t, "gidx1")
    if batched:
      gidx2 = UOp.special(n_slots, "gidx2")
      sink = UOp.sink(ru.base, kvu.base, knu.base, mu.base, lidx, gidx0, gidx1, gidx2, arg=KernelInfo(name=name, estimates=est))
    else:
      sink = UOp.sink(ru.base, kvu.base, knu.base, mu.base, lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))
  return ring_bf16.custom_kernel(kv_c, k_norm, meta_i32, fxn=fxn)[0]


_EAGLE_ROPE_KV_ATTN_TMPL = """
#include <cuda_bf16.h>
extern "C" __global__ void __launch_bounds__(128) {name}(
    float* __restrict__ out,
    __nv_bfloat16* __restrict__ ring_bf16,
    const float* __restrict__ qkv,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const int* __restrict__ slot_meta) {{
  // slot_meta[si*3 + 0..2] = [slot_id, anchor_pos, ring_from]
  // Writes K/V for cur_pos = anchor_pos + STEP_K into ring_bf16, attends causally over [ring_from .. cur_pos]
  constexpr int H_KV = 8;
  constexpr int GROUP = 3;
  constexpr int H = 24;
  constexpr int HD = 128;
  constexpr int WIN = 2048;
  constexpr int STEP_K = {step_k};
  constexpr float EPS = {eps}f;
  constexpr float LOG_THETA_OVER_128 = {log_theta_over_128}f;
  constexpr float SCALE = 0.08838834764831845f;

  int hkv = blockIdx.x;
  int si = blockIdx.y;
  int tid = threadIdx.x;   // 0..127
  int warp = tid >> 5;     // 0..3
  int lane = tid & 31;     // 0..31

  int slot = slot_meta[si * 3 + 0];
  int cur_pos = slot_meta[si * 3 + 1] + STEP_K;
  int r_from = slot_meta[si * 3 + 2];
  if (cur_pos - r_from + 1 > WIN) r_from = cur_pos - WIN + 1;
  int n_ctx = cur_pos - r_from + 1;

  const float* row_qkv = qkv + (unsigned long long)si * 5120;
  __shared__ float sh_ss[4];
  __shared__ float sh_tmp[128];
  __shared__ float sh_q[GROUP][128];

  int half_i = (tid < 64) ? tid : (tid - 64);
  float inv_f = __expf(-(float)(2 * half_i) * LOG_THETA_OVER_128);
  float ang = (float)cur_pos * inv_f;
  float k_cyc = rintf(ang * 0.15915494309189535f);
  ang = fmaf(-k_cyc, 6.2831854820251465f, ang);
  float sn, cs;
  __sincosf(ang, &sn, &cs);

  // 1. K RMSNorm + RoPE -> write K and V into ring_bf16[slot, 0/1, cur_pos & 2047, hkv, tid]
  {{
    float kv = row_qkv[3072 + hkv * HD + tid];
    float ss = kv * kv;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    if (lane == 0) sh_ss[warp] = ss;
    __syncthreads();
    float tot = sh_ss[0] + sh_ss[1] + sh_ss[2] + sh_ss[3];
    sh_tmp[tid] = kv * rsqrtf(tot * (1.0f / HD) + EPS) * k_norm[tid];
    __syncthreads();
    float k_rot = (tid < 64) ? (sh_tmp[half_i] * cs - sh_tmp[half_i + 64] * sn)
                             : (sh_tmp[half_i + 64] * cs + sh_tmp[half_i] * sn);
    int rpos = cur_pos & (WIN - 1);
    unsigned long long slice = (unsigned long long)WIN * H_KV * HD;
    unsigned long long base = (unsigned long long)slot * 2 * slice + ((unsigned long long)rpos * H_KV + hkv) * HD + tid;
    ring_bf16[base]         = __float2bfloat16_rn(k_rot);
    ring_bf16[base + slice] = __float2bfloat16_rn(row_qkv[4096 + hkv * HD + tid]);
  }}

  // 2. Q[0..2] RMSNorm + RoPE * SCALE -> sh_q[g][tid]
  #pragma unroll
  for (int g = 0; g < GROUP; g++) {{
    int h = hkv * GROUP + g;
    float qv = row_qkv[h * HD + tid];
    float ss = qv * qv;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    if (lane == 0) sh_ss[warp] = ss;
    __syncthreads();
    float tot = sh_ss[0] + sh_ss[1] + sh_ss[2] + sh_ss[3];
    sh_tmp[tid] = qv * rsqrtf(tot * (1.0f / HD) + EPS) * q_norm[tid];
    __syncthreads();
    float q_rot = (tid < 64) ? (sh_tmp[half_i] * cs - sh_tmp[half_i + 64] * sn)
                             : (sh_tmp[half_i + 64] * cs + sh_tmp[half_i] * sn);
    sh_q[g][tid] = q_rot * SCALE;
    __syncthreads();
  }}

  // 3. 4-warp split-KV causal GQA (each lane owns 4 dims: lane*4 .. +3)
  int d0 = lane * 4;
  float q0[4], q1[4], q2[4];
  #pragma unroll
  for (int j = 0; j < 4; j++) {{
    q0[j] = sh_q[0][d0 + j];
    q1[j] = sh_q[1][d0 + j];
    q2[j] = sh_q[2][d0 + j];
  }}
  float m0 = -1e30f, l0 = 0.0f, o0[4] = {{0.f, 0.f, 0.f, 0.f}};
  float m1 = -1e30f, l1 = 0.0f, o1[4] = {{0.f, 0.f, 0.f, 0.f}};
  float m2 = -1e30f, l2 = 0.0f, o2[4] = {{0.f, 0.f, 0.f, 0.f}};

  unsigned long long slice = (unsigned long long)WIN * H_KV * HD;
  const __nv_bfloat16* k_slot = ring_bf16 + (unsigned long long)slot * 2 * slice;
  const __nv_bfloat16* v_slot = k_slot + slice;

  for (int t = warp; t < n_ctx; t += 4) {{
    int rpos = (r_from + t) & (WIN - 1);
    unsigned long long off = ((unsigned long long)rpos * H_KV + hkv) * HD + d0;
    uint2 kr = *reinterpret_cast<const uint2*>(k_slot + off);
    uint2 vr = *reinterpret_cast<const uint2*>(v_slot + off);
    const __nv_bfloat162* kp2 = reinterpret_cast<const __nv_bfloat162*>(&kr);
    const __nv_bfloat162* vp2 = reinterpret_cast<const __nv_bfloat162*>(&vr);
    float2 kf0 = __bfloat1622float2(kp2[0]), kf1 = __bfloat1622float2(kp2[1]);
    float2 vf0 = __bfloat1622float2(vp2[0]), vf1 = __bfloat1622float2(vp2[1]);
    float s0 = fmaf(q0[0], kf0.x, fmaf(q0[1], kf0.y, fmaf(q0[2], kf1.x, q0[3] * kf1.y)));
    float s1 = fmaf(q1[0], kf0.x, fmaf(q1[1], kf0.y, fmaf(q1[2], kf1.x, q1[3] * kf1.y)));
    float s2 = fmaf(q2[0], kf0.x, fmaf(q2[1], kf0.y, fmaf(q2[2], kf1.x, q2[3] * kf1.y)));
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) {{
      s0 += __shfl_xor_sync(0xffffffffu, s0, sh);
      s1 += __shfl_xor_sync(0xffffffffu, s1, sh);
      s2 += __shfl_xor_sync(0xffffffffu, s2, sh);
    }}
    float nm0 = fmaxf(m0, s0), a0 = (l0 > 0.f) ? __expf(m0 - nm0) : 0.f, w0 = __expf(s0 - nm0);
    l0 = l0 * a0 + w0; m0 = nm0;
    o0[0] = fmaf(o0[0], a0, w0 * vf0.x); o0[1] = fmaf(o0[1], a0, w0 * vf0.y);
    o0[2] = fmaf(o0[2], a0, w0 * vf1.x); o0[3] = fmaf(o0[3], a0, w0 * vf1.y);

    float nm1 = fmaxf(m1, s1), a1 = (l1 > 0.f) ? __expf(m1 - nm1) : 0.f, w1 = __expf(s1 - nm1);
    l1 = l1 * a1 + w1; m1 = nm1;
    o1[0] = fmaf(o1[0], a1, w1 * vf0.x); o1[1] = fmaf(o1[1], a1, w1 * vf0.y);
    o1[2] = fmaf(o1[2], a1, w1 * vf1.x); o1[3] = fmaf(o1[3], a1, w1 * vf1.y);

    float nm2 = fmaxf(m2, s2), a2 = (l2 > 0.f) ? __expf(m2 - nm2) : 0.f, w2 = __expf(s2 - nm2);
    l2 = l2 * a2 + w2; m2 = nm2;
    o2[0] = fmaf(o2[0], a2, w2 * vf0.x); o2[1] = fmaf(o2[1], a2, w2 * vf0.y);
    o2[2] = fmaf(o2[2], a2, w2 * vf1.x); o2[3] = fmaf(o2[3], a2, w2 * vf1.y);
  }}

  __shared__ float sh_m[4][GROUP];
  __shared__ float sh_l[4][GROUP];
  __shared__ float sh_o[4][GROUP][128];
  if (lane == 0) {{
    sh_m[warp][0] = m0; sh_l[warp][0] = l0;
    sh_m[warp][1] = m1; sh_l[warp][1] = l1;
    sh_m[warp][2] = m2; sh_l[warp][2] = l2;
  }}
  #pragma unroll
  for (int j = 0; j < 4; j++) {{
    sh_o[warp][0][d0 + j] = o0[j];
    sh_o[warp][1][d0 + j] = o1[j];
    sh_o[warp][2][d0 + j] = o2[j];
  }}
  __syncthreads();

  #pragma unroll
  for (int g = 0; g < GROUP; g++) {{
    float mg = fmaxf(fmaxf(sh_m[0][g], sh_m[1][g]), fmaxf(sh_m[2][g], sh_m[3][g]));
    float lg = 0.0f, og = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; w++) {{
      if (sh_l[w][g] > 0.0f) {{
        float sc = __expf(sh_m[w][g] - mg);
        lg += sh_l[w][g] * sc;
        og += sh_o[w][g][tid] * sc;
      }}
    }}
    int h = hkv * GROUP + g;
    out[(unsigned long long)(si * H + h) * HD + tid] = (lg > 0.0f) ? (og / lg) : 0.0f;
  }}
}}
"""


def cuda_eagle_rope_kv_attn(qkv_f32:Tensor, q_norm:Tensor, k_norm:Tensor,
                            ring_bf16:Tensor, slot_meta_i32:Tensor, step_k:int,
                            eps:float=1e-6, theta:float=1000000.0) -> tuple[Tensor, Tensor]:
  dev = qkv_f32.device
  assert isinstance(dev, str)
  S = int(qkv_f32.shape[0])
  name = f"cuda_eagle_rope_kv_attn_k{step_k}"
  src = _EAGLE_ROPE_KV_ATTN_TMPL.format(name=name, step_k=int(step_k), eps=repr(float(eps)),
                                        log_theta_over_128=repr(float(math.log(float(theta)) / 128.0)))
  lib = _compile_cuda(dev, name, src)
  est = Estimates(ops=S * 24 * 512 * 256, mem=S * 8 * 512 * 512)
  out = Tensor.empty((S, 3072), dtype=dtypes.float32, device=dev)
  qkv_c = _as_contig(qkv_f32, dtypes.float32)
  def fxn(ou:UOp, ru:UOp, qkvu:UOp, qnu:UOp, knu:UOp, smu:UOp) -> UOp:
    lidx = UOp.special(128, "lidx0")
    gidx0 = UOp.special(8, "gidx0")
    gidx1 = UOp.special(S, "gidx1")
    sink = UOp.sink(ou.base, ru.base, qkvu.base, qnu.base, knu.base, smu.base, lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))
  res = out.custom_kernel(ring_bf16, qkv_c, q_norm, k_norm, slot_meta_i32, fxn=fxn)
  return res[0], res[1]


_EAGLE_TOP16_PART_TMPL = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    float* __restrict__ part_v,
    int* __restrict__ part_i,
    const float* __restrict__ logits) {{
  constexpr int V = {V};
  constexpr int N_PART = {n_part};
  constexpr int CHUNK = 2048;
  int blk = blockIdx.x;
  int si = blockIdx.y;
  int tid = threadIdx.x;
  int lane = tid & 31, warp = tid >> 5;
  const float* row = logits + (unsigned long long)si * V + blk * CHUNK;
  float vals[8];
  #pragma unroll
  for (int j = 0; j < 8; j++) vals[j] = row[tid + j * 256];
  unsigned int used = 0u;
  __shared__ float sw_v[8];
  __shared__ int sw_i[8];
  __shared__ int sw_t[8];
  __shared__ int win_tid_sh;
  __shared__ int win_j_sh;

  for (int r = 0; r < 16; r++) {{
    float bv = -1e30f;
    int bj = -1;
    #pragma unroll
    for (int j = 0; j < 8; j++) {{
      if (!(used & (1u << j)) && vals[j] > bv) {{ bv = vals[j]; bj = j; }}
    }}
    int bi = (bj >= 0) ? (blk * CHUNK + tid + bj * 256) : 0;
    int bt = (bj >= 0) ? ((tid << 3) | bj) : -1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {{
      float ov = __shfl_xor_sync(0xffffffffu, bv, off);
      int oi = __shfl_xor_sync(0xffffffffu, bi, off);
      int ot = __shfl_xor_sync(0xffffffffu, bt, off);
      if (ov > bv || (ov == bv && oi < bi && ot >= 0)) {{ bv = ov; bi = oi; bt = ot; }}
    }}
    if (lane == 0) {{ sw_v[warp] = bv; sw_i[warp] = bi; sw_t[warp] = bt; }}
    __syncthreads();
    if (warp == 0) {{
      float wv = (lane < 8) ? sw_v[lane] : -1e30f;
      int wi = (lane < 8) ? sw_i[lane] : 0;
      int wt = (lane < 8) ? sw_t[lane] : -1;
      #pragma unroll
      for (int off = 4; off > 0; off >>= 1) {{
        float ov = __shfl_xor_sync(0xffffffffu, wv, off);
        int oi = __shfl_xor_sync(0xffffffffu, wi, off);
        int ot = __shfl_xor_sync(0xffffffffu, wt, off);
        if (ov > wv || (ov == wv && oi < wi && ot >= 0)) {{ wv = ov; wi = oi; wt = ot; }}
      }}
      if (lane == 0) {{
        unsigned long long oidx = ((unsigned long long)si * N_PART + blk) * 16 + r;
        part_v[oidx] = wv;
        part_i[oidx] = wi;
        win_tid_sh = (wt >= 0) ? (wt >> 3) : -1;
        win_j_sh = (wt >= 0) ? (wt & 7) : -1;
      }}
    }}
    __syncthreads();
    if (tid == win_tid_sh && win_j_sh >= 0) used |= (1u << win_j_sh);
    __syncthreads();
  }}
}}
"""


_EAGLE_TOP16_SELECT_TMPL = """
__device__ __forceinline__ unsigned long long _eagle_sm64(unsigned long long x) {{
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}}

extern "C" __global__ void __launch_bounds__(256) {name}(
    int* __restrict__ next_tok,
    int* __restrict__ walks,
    int* __restrict__ cand_ids,
    float* __restrict__ cand_probs,
    const float* __restrict__ part_v,
    const int* __restrict__ part_i,
    const int* __restrict__ short_to_full,
    const int* __restrict__ cur_tok,
    const int* __restrict__ keys) {{
  // keys[si*4 + 0..3] = [seed_lo, seed_hi, inv_t_bits, pos_base]
  constexpr int N_CAND = {n_cand};
  constexpr int DEPTH = {cand_depth};
  constexpr int T_VER = {t_ver};
  constexpr int STEP_K = {step_k};
  constexpr float CAP = {cap}f;
  constexpr float INV_CAP = 1.0f / CAP;

  int si = blockIdx.x;
  int tid = threadIdx.x;
  int lane = tid & 31, warp = tid >> 5;
  float my_v = (tid < N_CAND) ? part_v[(unsigned long long)si * N_CAND + tid] : -1e30f;
  int my_i = (tid < N_CAND) ? part_i[(unsigned long long)si * N_CAND + tid] : 0;

  __shared__ float sw_v[8];
  __shared__ int sw_i[8];
  __shared__ int sw_t[8];
  __shared__ float top_v[16];
  __shared__ int top_full[16];
  __shared__ float top_p[16];
  __shared__ int win_tid_sh;

  for (int r = 0; r < 16; r++) {{
    float bv = my_v;
    int bi = my_i;
    int bt = tid;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {{
      float ov = __shfl_xor_sync(0xffffffffu, bv, off);
      int oi = __shfl_xor_sync(0xffffffffu, bi, off);
      int ot = __shfl_xor_sync(0xffffffffu, bt, off);
      if (ov > bv || (ov == bv && oi < bi)) {{ bv = ov; bi = oi; bt = ot; }}
    }}
    if (lane == 0) {{ sw_v[warp] = bv; sw_i[warp] = bi; sw_t[warp] = bt; }}
    __syncthreads();
    if (warp == 0) {{
      float wv = (lane < 8) ? sw_v[lane] : -1e30f;
      int wi = (lane < 8) ? sw_i[lane] : 0;
      int wt = (lane < 8) ? sw_t[lane] : -1;
      #pragma unroll
      for (int off = 4; off > 0; off >>= 1) {{
        float ov = __shfl_xor_sync(0xffffffffu, wv, off);
        int oi = __shfl_xor_sync(0xffffffffu, wi, off);
        int ot = __shfl_xor_sync(0xffffffffu, wt, off);
        if (ov > wv || (ov == wv && oi < wi)) {{ wv = ov; wi = oi; wt = ot; }}
      }}
      if (lane == 0) {{
        top_v[r] = (CAP > 0.0f) ? (CAP * tanhf(wv * INV_CAP)) : wv;
        top_full[r] = short_to_full[wi];
        win_tid_sh = wt;
      }}
    }}
    __syncthreads();
    if (tid == win_tid_sh) my_v = -1e30f;
    __syncthreads();
  }}

  if (tid < 16) {{
    int inv_t_bits = keys[si * 4 + 2];
    float inv_t = __int_as_float(inv_t_bits);
    float prob;
    if (inv_t <= 0.0f) {{
      prob = (tid == 0) ? 1.0f : 0.0f;
    }} else {{
      float m = top_v[0];
      float e = __expf((top_v[tid] - m) * inv_t);
      float s = e;
      #pragma unroll
      for (int off = 8; off > 0; off >>= 1) s += __shfl_xor_sync(0x0000ffffu, s, off);
      prob = e / fmaxf(s, 1e-30f);
    }}
    top_p[tid] = prob;
    unsigned long long cbase = ((unsigned long long)si * DEPTH + STEP_K) * 16 + tid;
    cand_ids[cbase] = top_full[tid];
    cand_probs[cbase] = prob;
  }}
  __syncthreads();

  if (tid == 0) {{
    if constexpr (STEP_K == 0) walks[si * T_VER + 0] = cur_tok[si];
    float inv_t = __int_as_float(keys[si * 4 + 2]);
    int pick = 0;
    if (inv_t > 0.0f) {{
      unsigned long long seed = (unsigned long long)(unsigned int)keys[si * 4 + 0] | ((unsigned long long)(unsigned int)keys[si * 4 + 1] << 32);
      unsigned long long pos_b = (unsigned long long)(unsigned int)keys[si * 4 + 3];
      unsigned long long h = _eagle_sm64(seed ^ ((pos_b + (unsigned long long)STEP_K) * 0x9e3779b97f4a7c15ULL) ^ 0x4541474c4533ULL);
      float u = (float)((h >> 40) & 0xffffffULL) * (1.0f / 16777216.0f);
      float cdf = 0.0f;
      for (int r = 0; r < 16; r++) {{
        cdf += top_p[r];
        if (u < cdf || r == 15) {{ pick = r; break; }}
      }}
    }}
    int tok_out = top_full[pick];
    next_tok[si] = tok_out;
    walks[si * T_VER + STEP_K + 1] = tok_out;
  }}
}}
"""


def cuda_eagle_top16_sample(logits_f32:Tensor, short_to_full_i32:Tensor, cur_tok_i32:Tensor, keys_i32:Tensor,
                            walks_buf:Tensor, cand_ids_buf:Tensor, cand_probs_buf:Tensor,
                            step_k:int, cand_depth:int, t_ver:int, cap:float=30.0) -> tuple[Tensor, Tensor, Tensor, Tensor]:
  dev = logits_f32.device
  assert isinstance(dev, str)
  S, V = int(logits_f32.shape[0]), int(logits_f32.shape[1])
  assert V % 2048 == 0 and V // 2048 <= 16
  n_part = V // 2048
  n_cand = n_part * 16
  name_p = f"cuda_eagle_top16_part_{V}"
  src_p = _EAGLE_TOP16_PART_TMPL.format(name=name_p, V=V, n_part=n_part)
  lib_p = _compile_cuda(dev, name_p, src_p)
  est_p = Estimates(ops=S * V * 2, mem=S * V * 4 + S * n_cand * 8)
  part_v = Tensor.empty((S, n_cand), dtype=dtypes.float32, device=dev)
  part_i = Tensor.empty((S, n_cand), dtype=dtypes.int32, device=dev)
  lg_c = _as_contig(logits_f32, dtypes.float32)
  def fxn_p(pvu:UOp, piu:UOp, lgu:UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(n_part, "gidx0")
    gidx1 = UOp.special(S, "gidx1")
    sink = UOp.sink(pvu.base, piu.base, lgu.base, lidx, gidx0, gidx1, arg=KernelInfo(name=name_p, estimates=est_p))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src_p), UOp(Ops.BINARY, arg=lib_p)))
  res_p = part_v.custom_kernel(part_i, lg_c, fxn=fxn_p)

  name_s = f"cuda_eagle_top16_sel_{n_cand}_d{cand_depth}_t{t_ver}_k{step_k}_{int(cap * 10)}"
  src_s = _EAGLE_TOP16_SELECT_TMPL.format(name=name_s, n_cand=n_cand, cand_depth=cand_depth,
                                          t_ver=t_ver, step_k=step_k, cap=repr(float(cap)))
  lib_s = _compile_cuda(dev, name_s, src_s)
  est_s = Estimates(ops=S * n_cand * 16, mem=S * n_cand * 8 + S * 128)
  next_tok = Tensor.empty((S,), dtype=dtypes.int32, device=dev)
  def fxn_s(ntu:UOp, wu:UOp, ciu:UOp, cpu:UOp, pvu:UOp, piu:UOp, sfu:UOp, ctu:UOp, ku:UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(S, "gidx0")
    sink = UOp.sink(ntu.base, wu.base, ciu.base, cpu.base, pvu.base, piu.base, sfu.base, ctu.base, ku.base,
                    lidx, gidx0, arg=KernelInfo(name=name_s, estimates=est_s))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src_s), UOp(Ops.BINARY, arg=lib_s)))
  res_s = next_tok.custom_kernel(walks_buf, cand_ids_buf, cand_probs_buf, res_p[0], res_p[1], short_to_full_i32, cur_tok_i32, keys_i32, fxn=fxn_s)
  return res_s[0], res_s[1], res_s[2], res_s[3]


# ==============================================================================
# Lossless 12-bit bf16x weight coding & Tensor Core GEMM (m16n8k16)
#
# The 12-bit bf16x tile format (sign+mantissa bytes, 4-bit exponent offsets per
# 8x32 tile, raw fallback for tiles spanning >= 16 exponents) and register decode
# follow pico by Andy Shu (MIT License, Copyright (c) 2026 Andy Shu).
# ==============================================================================

_BF16X_HELPER = """
template <unsigned int M_MUL>
__device__ __forceinline__ unsigned int bf16x_mad_imm(unsigned int a, unsigned int c) {
  unsigned int d;
  asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "n"(M_MUL), "r"(c));
  return d;
}
__device__ __forceinline__ uint4 bf16x_dec(unsigned int s0, unsigned int s1, unsigned int e, unsigned int hb) {
  const unsigned int e2 = e >> 8;
  uint4 o;
  o.x = (__byte_perm(s0, 0, 0x1100u) & 0x807F807Fu) | bf16x_mad_imm<128u>(e & 0x000F000Fu, hb);
  o.y = (__byte_perm(s0, 0, 0x3322u) & 0x807F807Fu) | bf16x_mad_imm<8u>(e & 0x00F000F0u, hb);
  o.z = (__byte_perm(s1, 0, 0x1100u) & 0x807F807Fu) | bf16x_mad_imm<128u>(e2 & 0x000F000Fu, hb);
  o.w = (__byte_perm(s1, 0, 0x3322u) & 0x807F807Fu) | bf16x_mad_imm<8u>(e2 & 0x00F000F0u, hb);
  return o;
}
__device__ __forceinline__ uint4 bf16x_ldg(unsigned int h, const void* r_ptr, const void* s_ptr, const void* e_ptr) {
  uint4 v;
  asm volatile(
    "{\\n\\t.reg .pred p;\\n\\tsetp.lt.s32 p, %4, 0;\\n\\t"
    "@p ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%5];\\n\\t"
    "@!p ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%6];\\n\\t"
    "@!p ld.global.nc.L1::no_allocate.u32 %2, [%7];\\n\\t}"
    : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
    : "r"(h), "l"(r_ptr), "l"(s_ptr), "l"(e_ptr));
  return v;
}
"""

_BF16X_PACK_P1_BODY = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    uint2* __restrict__ sm_out,
    unsigned int* __restrict__ exp_out,
    unsigned int* __restrict__ hdr_out,
    unsigned int* __restrict__ raw_cnt,
    const unsigned short* __restrict__ w) {{
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int KT = {KT};
  constexpr unsigned long long TOTAL_TILES = {T}ULL;

  unsigned long long tile_idx = (unsigned long long)blockIdx.x * 8ULL + (unsigned long long)(threadIdx.x >> 5);
  if (tile_idx >= TOTAL_TILES) return;
  int lane = threadIdx.x & 31;
  int lt = lane & 3;
  unsigned long long n8 = tile_idx / (unsigned long long)KT;
  int p = (int)(tile_idx % (unsigned long long)KT);
  int row = (int)n8 * 8 + (lane >> 2);

  unsigned short b[8];
  int min_e = 255, max_e = 0;
  #pragma unroll
  for (int j = 0; j < 8; j++) {{
    int col = p * 32 + 16 * (j >> 2) + 2 * lt + (j & 1) + 8 * ((j >> 1) & 1);
    unsigned short v = (row < O) ? w[(unsigned long long)row * I + col] : 0u;
    b[j] = v;
    int e = (int)((v >> 7) & 0xFFu);
    if (e < min_e) min_e = e;
    if (e > max_e) max_e = e;
  }}
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {{
    min_e = min(min_e, __shfl_xor_sync(0xffffffffu, min_e, off));
    max_e = max(max_e, __shfl_xor_sync(0xffffffffu, max_e, off));
  }}

  if (max_e - min_e < 16) {{
    unsigned int s0 = 0u, s1 = 0u;
    #pragma unroll
    for (int j = 0; j < 4; j++) {{
      unsigned int sm0 = (((unsigned int)b[j] >> 8) & 0x80u) | ((unsigned int)b[j] & 0x7Fu);
      unsigned int sm1 = (((unsigned int)b[j + 4] >> 8) & 0x80u) | ((unsigned int)b[j + 4] & 0x7Fu);
      s0 |= sm0 << (j * 8);
      s1 |= sm1 << (j * 8);
    }}
    unsigned int d0 = ((unsigned int)((b[0] >> 7) & 0xFFu)) - (unsigned int)min_e;
    unsigned int d1 = ((unsigned int)((b[1] >> 7) & 0xFFu)) - (unsigned int)min_e;
    unsigned int d2 = ((unsigned int)((b[2] >> 7) & 0xFFu)) - (unsigned int)min_e;
    unsigned int d3 = ((unsigned int)((b[3] >> 7) & 0xFFu)) - (unsigned int)min_e;
    unsigned int d4 = ((unsigned int)((b[4] >> 7) & 0xFFu)) - (unsigned int)min_e;
    unsigned int d5 = ((unsigned int)((b[5] >> 7) & 0xFFu)) - (unsigned int)min_e;
    unsigned int d6 = ((unsigned int)((b[6] >> 7) & 0xFFu)) - (unsigned int)min_e;
    unsigned int d7 = ((unsigned int)((b[7] >> 7) & 0xFFu)) - (unsigned int)min_e;
    unsigned int ep = d0 | (d2 << 4) | (d4 << 8) | (d6 << 12)
                    | (d1 << 16) | (d3 << 20) | (d5 << 24) | (d7 << 28);
    sm_out[tile_idx * 32ULL + lane] = make_uint2(s0, s1);
    exp_out[tile_idx * 32ULL + lane] = ep;
    if (lane == 0) hdr_out[tile_idx] = ((unsigned int)min_e << 23) | ((unsigned int)min_e << 7);
  }} else {{
    sm_out[tile_idx * 32ULL + lane] = make_uint2(0u, 0u);
    exp_out[tile_idx * 32ULL + lane] = 0u;
    if (lane == 0) {{
      unsigned int r_idx = atomicAdd(raw_cnt, 1u);
      hdr_out[tile_idx] = 0x80000000u | r_idx;
    }}
  }}
}}
"""

_BF16X_PACK_P2_BODY = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    uint4* __restrict__ raw_out,
    const unsigned int* __restrict__ hdr_in,
    const unsigned short* __restrict__ w) {{
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int KT = {KT};
  constexpr unsigned long long TOTAL_TILES = {T}ULL;

  unsigned long long tile_idx = (unsigned long long)blockIdx.x * 8ULL + (unsigned long long)(threadIdx.x >> 5);
  if (tile_idx >= TOTAL_TILES) return;
  unsigned int h = hdr_in[tile_idx];
  if ((int)h >= 0) return;

  int lane = threadIdx.x & 31;
  int lt = lane & 3;
  unsigned long long n8 = tile_idx / (unsigned long long)KT;
  int p = (int)(tile_idx % (unsigned long long)KT);
  int row = (int)n8 * 8 + (lane >> 2);
  unsigned long long r_idx = (unsigned long long)(h & 0x7FFFFFFFu);

  unsigned short b[8];
  #pragma unroll
  for (int j = 0; j < 8; j++) {{
    int col = p * 32 + 16 * (j >> 2) + 2 * lt + (j & 1) + 8 * ((j >> 1) & 1);
    b[j] = (row < O) ? w[(unsigned long long)row * I + col] : 0u;
  }}
  uint4 rv;
  rv.x = (unsigned int)b[0] | ((unsigned int)b[1] << 16);
  rv.y = (unsigned int)b[2] | ((unsigned int)b[3] << 16);
  rv.z = (unsigned int)b[4] | ((unsigned int)b[5] << 16);
  rv.w = (unsigned int)b[6] | ((unsigned int)b[7] << 16);
  raw_out[r_idx * 32ULL + lane] = rv;
}}
"""

_BF16X_UNPACK_BODY = """
extern "C" __global__ void __launch_bounds__(256) {name}(
    unsigned short* __restrict__ out,
    const uint2* __restrict__ sm_in,
    const unsigned int* __restrict__ exp_in,
    const unsigned int* __restrict__ hdr_in,
    const uint4* __restrict__ raw_in) {{
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int KT = {KT};
  constexpr unsigned long long TOTAL_TILES = {T}ULL;

  unsigned long long tile_idx = (unsigned long long)blockIdx.x * 8ULL + (unsigned long long)(threadIdx.x >> 5);
  if (tile_idx >= TOTAL_TILES) return;
  int lane = threadIdx.x & 31;
  int lt = lane & 3;
  unsigned long long n8 = tile_idx / (unsigned long long)KT;
  int p = (int)(tile_idx % (unsigned long long)KT);
  int row = (int)n8 * 8 + (lane >> 2);

  unsigned int h = hdr_in[tile_idx];
  uint4 v;
  if ((int)h < 0) {{
    unsigned long long r_idx = (unsigned long long)(h & 0x7FFFFFFFu);
    v = raw_in[r_idx * 32ULL + lane];
  }} else {{
    uint2 sm = sm_in[tile_idx * 32ULL + lane];
    unsigned int ep = exp_in[tile_idx * 32ULL + lane];
    v = bf16x_dec(sm.x, sm.y, ep, h);
  }}
  if (row >= O) return;
  unsigned short vals[8] = {{
    (unsigned short)(v.x & 0xFFFFu), (unsigned short)(v.x >> 16),
    (unsigned short)(v.y & 0xFFFFu), (unsigned short)(v.y >> 16),
    (unsigned short)(v.z & 0xFFFFu), (unsigned short)(v.z >> 16),
    (unsigned short)(v.w & 0xFFFFu), (unsigned short)(v.w >> 16),
  }};
  #pragma unroll
  for (int j = 0; j < 8; j++) {{
    int col = p * 32 + 16 * (j >> 2) + 2 * lt + (j & 1) + 8 * ((j >> 1) & 1);
    out[(unsigned long long)row * I + col] = vals[j];
  }}
}}
"""


def pack_bf16_to_bf16x(w_buf:Tensor, O:int, I:int) -> tuple[Tensor, Tensor, Tensor, Tensor, int, int]:
  """Losslessly pack a contiguous (O, I) BF16 weight matrix into 12-bit bf16x tiles on GPU."""
  assert I % 32 == 0 and O > 0 and w_buf.nbytes() == O * I * 2
  dev = w_buf.device
  assert isinstance(dev, str)
  w_c = w_buf.contiguous() if w_buf.uop.contiguous_view_offset() != 0 else w_buf
  N8 = ceildiv(O, 8)
  KT = I // 32
  T = N8 * KT
  g0 = ceildiv(T, 8)

  name_p1 = f"cuda_bf16x_pack_p1_{O}_{I}"
  src_p1 = _BF16X_PACK_P1_BODY.format(name=name_p1, O=O, I=I, KT=KT, T=T)
  lib_p1 = _compile_cuda(dev, name_p1, src_p1)
  est_p1 = Estimates(ops=T * 256 * 6, mem=O * I * 2 + T * 388)

  sm_buf = Tensor.empty((T, 32, 2), dtype=dtypes.uint32, device=dev)
  exp_buf = Tensor.empty((T, 32), dtype=dtypes.uint32, device=dev)
  hdr_buf = Tensor.empty((T,), dtype=dtypes.uint32, device=dev)
  raw_cnt = Tensor.zeros((1,), dtype=dtypes.uint32, device=dev).realize()

  def fxn_p1(sm_u:UOp, exp_u:UOp, hdr_u:UOp, cnt_u:UOp, w_u:UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    sink = UOp.sink(sm_u.base, exp_u.base, hdr_u.base, cnt_u.base, w_u.base, lidx, gidx0,
                    arg=KernelInfo(name=name_p1, estimates=est_p1))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src_p1), UOp(Ops.BINARY, arg=lib_p1)))

  res_p1 = sm_buf.custom_kernel(exp_buf, hdr_buf, raw_cnt, w_c, fxn=fxn_p1)
  sm_out, exp_out, hdr_out, cnt_out = res_p1[0], res_p1[1], res_p1[2], res_p1[3]
  Tensor.realize(sm_out, exp_out, hdr_out, cnt_out)
  n_raw = int(cnt_out.item())

  raw_buf = Tensor.zeros((max(n_raw, 1), 32, 4), dtype=dtypes.uint32, device=dev)
  if n_raw > 0:
    name_p2 = f"cuda_bf16x_pack_p2_{O}_{I}"
    src_p2 = _BF16X_PACK_P2_BODY.format(name=name_p2, O=O, I=I, KT=KT, T=T)
    lib_p2 = _compile_cuda(dev, name_p2, src_p2)
    est_p2 = Estimates(ops=n_raw * 256, mem=T * 4 + n_raw * 1024)
    def fxn_p2(raw_u:UOp, hdr_u:UOp, w_u:UOp) -> UOp:
      lidx = UOp.special(256, "lidx0")
      gidx0 = UOp.special(g0, "gidx0")
      sink = UOp.sink(raw_u.base, hdr_u.base, w_u.base, lidx, gidx0,
                      arg=KernelInfo(name=name_p2, estimates=est_p2))
      return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src_p2), UOp(Ops.BINARY, arg=lib_p2)))
    raw_buf = raw_buf.custom_kernel(hdr_out, w_c, fxn=fxn_p2)[0]
  Tensor.realize(raw_buf)
  return sm_out, exp_out, hdr_out, raw_buf, O, I


def unpack_bf16x_to_bf16(sm_buf:Tensor, exp_buf:Tensor, hdr_buf:Tensor, raw_buf:Tensor, O:int, I:int) -> Tensor:
  """Unpack a 12-bit bf16x weight matrix back to exact (O, I) BF16 on GPU."""
  assert I % 32 == 0 and O > 0
  dev = sm_buf.device
  assert isinstance(dev, str)
  N8 = ceildiv(O, 8)
  KT = I // 32
  T = N8 * KT
  g0 = ceildiv(T, 8)
  name = f"cuda_bf16x_unpack_{O}_{I}"
  src = _BF16X_HELPER + _BF16X_UNPACK_BODY.format(name=name, O=O, I=I, KT=KT, T=T)
  lib = _compile_cuda(dev, name, src)
  est = Estimates(ops=T * 256 * 4, mem=T * 388 + O * I * 2)
  out = Tensor.empty((O, I), dtype=dtypes.bfloat16, device=dev)

  def fxn(out_u:UOp, sm_u:UOp, exp_u:UOp, hdr_u:UOp, raw_u:UOp) -> UOp:
    lidx = UOp.special(256, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    sink = UOp.sink(out_u.base, sm_u.base, exp_u.base, hdr_u.base, raw_u.base, lidx, gidx0,
                    arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(sm_buf, exp_buf, hdr_buf, raw_buf, fxn=fxn)[0]


_DENSE_BF16X_GEMM_BODY = """
{extra_header}
extern "C" __global__ void __launch_bounds__({threads}) {name}(
    {out_ct}* __restrict__ out,
    const uint2* __restrict__ sm_buf,
    const unsigned int* __restrict__ exp_buf,
    const unsigned int* __restrict__ hdr_buf,
    const uint4* __restrict__ raw_buf,
    const {x_ct}* __restrict__ x{pb_param}) {{
  constexpr int M = {M};
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int N8 = {N8};
  constexpr int KT = {KT};
  constexpr int WARPS = {warps};
  constexpr int THREADS = {threads};
  constexpr int MT = {MT};
  constexpr int NT = {NT};
  constexpr int TC = {TC};
  constexpr int CHUNKS = KT / TC;
  constexpr int ROWS = MT * 16;
  constexpr int K_CHUNK = TC * 32;
  constexpr int SH_STRIDE = K_CHUNK + 8;
  constexpr int QKV_MODE = {qkv_mode};
  constexpr int K_OFF = {k_off};
  constexpr int V_OFF = {v_off};
  constexpr int G_OFF = {g_off};
  constexpr int X_STRIDE_MUL = QKV_MODE ? 3 : 1;

  int m0 = blockIdx.y * ROWS;
  int m_eff = {m_eff_expr};
  if (m0 >= m_eff) return;
  int active_rows = m_eff - m0;
  if (active_rows > ROWS) active_rows = ROWS;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int gq = lane >> 2;
  int lt = lane & 3;
  int nb0 = (blockIdx.x * WARPS + warp) * NT;
  int col0_cta = blockIdx.x * (WARPS * NT * 8);
  int src_idx = QKV_MODE ? ((col0_cta >= K_OFF && col0_cta < V_OFF) ? 1 : ((col0_cta >= V_OFF && col0_cta < G_OFF) ? 2 : 0)) : 0;

  __shared__ __align__(16) __nv_bfloat16 sh_x[2][ROWS][SH_STRIDE];

  unsigned long long tile0[NT];
  #pragma unroll
  for (int j = 0; j < NT; j++) {{
    int n_clamped = nb0 + j;
    if (n_clamped >= N8) n_clamped = N8 - 1;
    tile0[j] = (unsigned long long)n_clamped * (unsigned long long)KT;
  }}

  auto heads = [&](int c) -> unsigned int {{
    if (lane >= NT * TC || c >= CHUNKS) return 0u;
    int j = lane / TC;
    int t = lane % TC;
    return hdr_buf[tile0[j] + (unsigned long long)(c * TC + t)];
  }};

  auto load_tiles = [&](uint4 (&v)[NT][TC], unsigned int hh, int c) {{
    #pragma unroll
    for (int j = 0; j < NT; j++) {{
      #pragma unroll
      for (int t = 0; t < TC; t++) {{
        unsigned int h = __shfl_sync(0xffffffffu, hh, j * TC + t);
        unsigned long long ti = tile0[j] + (unsigned long long)(c * TC + t);
        unsigned long long r_idx = (unsigned long long)(h & 0x7FFFFFFFu);
        v[j][t] = bf16x_ldg(h, raw_buf + r_idx * 32ULL + lane, sm_buf + ti * 32ULL + lane, exp_buf + ti * 32ULL + lane);
      }}
    }}
  }};

  auto stage_x = [&](int buf, int c) {{
    int k_base = c * K_CHUNK;
    int x_loads = active_rows * {x_loads_per_row};
    for (int q = tid; q < x_loads; q += THREADS) {{
      {x_stage_body}
    }}
  }};

  float acc[MT][NT][4];
  #pragma unroll
  for (int mi = 0; mi < MT; mi++)
    #pragma unroll
    for (int j = 0; j < NT; j++) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.0f;

  uint4 cur[NT][TC], nxt[NT][TC];
  unsigned int hc = heads(0);
  unsigned int hn = heads(1);
  load_tiles(cur, hc, 0);
  stage_x(0, 0);
  __syncthreads();

  for (int c = 0; c < CHUNKS; c++) {{
    int cur_buf = c & 1;
    if (c + 1 < CHUNKS) {{
      load_tiles(nxt, hn, c + 1);
      stage_x(cur_buf ^ 1, c + 1);
    }}
    unsigned int hcur = hc;
    #pragma unroll
    for (int t = 0; t < TC; t++) {{
      uint4 bw[NT];
      #pragma unroll
      for (int j = 0; j < NT; j++) {{
        unsigned int h = __shfl_sync(0xffffffffu, hcur, j * TC + t);
        uint4 v = cur[j][t];
        bw[j] = ((int)h < 0) ? v : bf16x_dec(v.x, v.y, v.z, h);
      }}
      #pragma unroll
      for (int s = 0; s < 2; s++) {{
        int k_sub = t * 32 + s * 16;
        #pragma unroll
        for (int mi = 0; mi < MT; mi++) {{
          const unsigned int* sx0 = reinterpret_cast<const unsigned int*>(&sh_x[cur_buf][mi * 16 + gq][k_sub]);
          const unsigned int* sx1 = reinterpret_cast<const unsigned int*>(&sh_x[cur_buf][mi * 16 + gq + 8][k_sub]);
          unsigned int a0 = sx0[lt], a1 = sx1[lt], a2 = sx0[4 + lt], a3 = sx1[4 + lt];
          #pragma unroll
          for (int j = 0; j < NT; j++) {{
            unsigned int b0 = (s == 0) ? bw[j].x : bw[j].z;
            unsigned int b1 = (s == 0) ? bw[j].y : bw[j].w;
            tc_mma_m16n8k16(acc[mi][j], a0, a1, a2, a3, b0, b1);
          }}
        }}
      }}
    }}
    if (c + 1 < CHUNKS) {{
      #pragma unroll
      for (int j = 0; j < NT; j++)
        #pragma unroll
        for (int t = 0; t < TC; t++) cur[j][t] = nxt[j][t];
      hc = hn;
      hn = heads(c + 2);
      __syncthreads();
    }}
  }}

  #pragma unroll
  for (int mi = 0; mi < MT; mi++) {{
    int gm0 = m0 + mi * 16 + gq;
    int gm1 = gm0 + 8;
    #pragma unroll
    for (int j = 0; j < NT; j++) {{
      int col = (nb0 + j) * 8 + 2 * lt;
      if (gm0 < m_eff) {{
        {store_gm0}
      }}
      if (gm1 < m_eff) {{
        {store_gm1}
      }}
    }}
  }}
}}
"""


_DENSE_BF16X_PREFILL_128x128_BODY = """
{extra_header}
extern "C" __global__ void __launch_bounds__(256, 2) {name}(
    {out_ct}* __restrict__ out,
    const uint2* __restrict__ sm_buf,
    const unsigned int* __restrict__ exp_buf,
    const unsigned int* __restrict__ hdr_buf,
    const uint4* __restrict__ raw_buf,
    const {x_ct}* __restrict__ x{pb_param}) {{
  constexpr int M = {M};
  constexpr int O = {O};
  constexpr int I = {I};
  constexpr int N8 = {N8};
  constexpr int KT = {KT};
  constexpr int QKV_MODE = {qkv_mode};
  constexpr int K_OFF = {k_off};
  constexpr int V_OFF = {v_off};
  constexpr int G_OFF = {g_off};
  constexpr int X_STRIDE_MUL = QKV_MODE ? 3 : 1;

  constexpr int GN_TILES = (O + 127) / 128;
  constexpr int GM_TILES = (M + 127) / 128;
  constexpr int SWZ_N = 4;
  int linear_id = blockIdx.y * GN_TILES + blockIdx.x;
  int tiles_per_grp = SWZ_N * GM_TILES;
  int grp = linear_id / tiles_per_grp;
  int rem = linear_id - grp * tiles_per_grp;
  int grp_n = (GN_TILES - grp * SWZ_N < SWZ_N) ? (GN_TILES - grp * SWZ_N) : SWZ_N;
  int n0 = (grp * SWZ_N + (rem % grp_n)) * 128;
  int m0 = (rem / grp_n) * 128;
  int m_eff = {m_eff_expr};
  if (m0 >= m_eff) return;
  int active_rows = m_eff - m0;
  if (active_rows > 128) active_rows = 128;

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int gq = lane >> 2;
  int lt = lane & 3;
  int wm = warp >> 2;  // 0..1 (64 M-rows per warp)
  int wn = warp & 3;   // 0..3 (32 N-cols per warp)
  int src_idx = QKV_MODE ? ((n0 >= K_OFF && n0 < V_OFF) ? 1 : ((n0 >= V_OFF && n0 < G_OFF) ? 2 : 0)) : 0;

  __shared__ __align__(16) __nv_bfloat16 sh_x[2][128][40];
  __shared__ __align__(16) __nv_bfloat16 sh_w[2][128][40];

  int n_idx0 = (n0 >> 3) + warp * 2;
  int n_idx1 = n_idx0 + 1;
  if (n_idx0 >= N8) n_idx0 = N8 - 1;
  if (n_idx1 >= N8) n_idx1 = N8 - 1;
  unsigned long long base0 = (unsigned long long)n_idx0 * (unsigned long long)KT;
  unsigned long long base1 = (unsigned long long)n_idx1 * (unsigned long long)KT;

  auto stage_x = [&](int buf, int k) {{
    int k_base = k * 32;
    int x_loads = active_rows * {x_loads_per_row};
    for (int q = tid; q < x_loads; q += 256) {{
      {x_stage_body}
    }}
  }};

  auto load_w = [&](uint4 &v0, uint4 &v1, unsigned int &h0, unsigned int &h1, int k) {{
    unsigned long long ti0 = base0 + (unsigned long long)k;
    unsigned long long ti1 = base1 + (unsigned long long)k;
    h0 = hdr_buf[ti0];
    h1 = hdr_buf[ti1];
    unsigned long long r0 = (unsigned long long)(h0 & 0x7FFFFFFFu);
    unsigned long long r1 = (unsigned long long)(h1 & 0x7FFFFFFFu);
    v0 = bf16x_ldg(h0, raw_buf + r0 * 32ULL + lane, sm_buf + ti0 * 32ULL + lane, exp_buf + ti0 * 32ULL + lane);
    v1 = bf16x_ldg(h1, raw_buf + r1 * 32ULL + lane, sm_buf + ti1 * 32ULL + lane, exp_buf + ti1 * 32ULL + lane);
  }};

  auto store_w = [&](int buf, uint4 v0, uint4 v1, unsigned int h0, unsigned int h1) {{
    uint4 bw0 = ((int)h0 < 0) ? v0 : bf16x_dec(v0.x, v0.y, v0.z, h0);
    uint4 bw1 = ((int)h1 < 0) ? v1 : bf16x_dec(v1.x, v1.y, v1.z, h1);
    unsigned int* d0 = reinterpret_cast<unsigned int*>(&sh_w[buf][warp * 16 + gq][0]);
    d0[lt] = bw0.x; d0[4 + lt] = bw0.y; d0[8 + lt] = bw0.z; d0[12 + lt] = bw0.w;
    unsigned int* d1 = reinterpret_cast<unsigned int*>(&sh_w[buf][warp * 16 + 8 + gq][0]);
    d1[lt] = bw1.x; d1[4 + lt] = bw1.y; d1[8 + lt] = bw1.z; d1[12 + lt] = bw1.w;
  }};

  float acc[4][4][4];
  #pragma unroll
  for (int mi = 0; mi < 4; mi++)
    #pragma unroll
    for (int j = 0; j < 4; j++) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.0f;

  uint4 nw0, nw1;
  unsigned int nh0, nh1;
  stage_x(0, 0);
  load_w(nw0, nw1, nh0, nh1, 0);
  store_w(0, nw0, nw1, nh0, nh1);
  __syncthreads();

  for (int k = 0; k < KT; k++) {{
    int st = k & 1;
    if (k + 1 < KT) {{
      stage_x(st ^ 1, k + 1);
      load_w(nw0, nw1, nh0, nh1, k + 1);
    }}
    #pragma unroll
    for (int k16 = 0; k16 < 2; k16++) {{
      unsigned int b0[4], b1[4];
      #pragma unroll
      for (int j = 0; j < 4; j++) {{
        ldmatrix_x2(b0[j], b1[j], &sh_w[st][wn * 32 + j * 8 + (lane & 7)][k16 * 16 + (((lane >> 3) & 1) * 8)]);
      }}
      #pragma unroll
      for (int mi = 0; mi < 4; mi++) {{
        unsigned int a0, a1, a2, a3;
        ldmatrix_x4(a0, a1, a2, a3, &sh_x[st][wm * 64 + mi * 16 + (lane & 15)][k16 * 16 + ((lane >> 4) * 8)]);
        #pragma unroll
        for (int j = 0; j < 4; j++) {{
          tc_mma_m16n8k16(acc[mi][j], a0, a1, a2, a3, b0[j], b1[j]);
        }}
      }}
    }}
    if (k + 1 < KT) {{
      store_w(st ^ 1, nw0, nw1, nh0, nh1);
      __syncthreads();
    }}
  }}

  #pragma unroll
  for (int mi = 0; mi < 4; mi++) {{
    int gm0 = m0 + wm * 64 + mi * 16 + gq;
    int gm1 = gm0 + 8;
    #pragma unroll
    for (int j = 0; j < 4; j++) {{
      int col = n0 + wn * 32 + j * 8 + 2 * lt;
      if (gm0 < m_eff) {{
        {store_gm0}
      }}
      if (gm1 < m_eff) {{
        {store_gm1}
      }}
    }}
  }}
}}
"""


def cuda_dense_bf16x_gemm(sm_buf:Tensor, exp_buf:Tensor, hdr_buf:Tensor, raw_buf:Tensor, x:Tensor,
                          M:int, O:int, I:int, pos_buf:Tensor|None=None,
                          qkv_mode:bool=False, k_off:int=3072, v_off:int=4096, g_off:int=5120,
                          out_dtype:DType=dtypes.float32) -> Tensor:
  assert I % 32 == 0 and O > 0 and M > 0
  dev = sm_buf.device
  assert isinstance(dev, str)
  N8 = ceildiv(O, 8)
  KT = I // 32
  use_pf128 = (M >= 128 and O >= 128
               and (not qkv_mode or (k_off % 128 == 0 and v_off % 128 == 0 and g_off % 128 == 0)))
  if use_pf128:
    threads = 256
    k_chunk_elems = 32
  else:
    if M <= 16:
      MT = 1
      warps = 3 if (not qkv_mode and O <= 4096 and N8 % 3 == 0) else (4 if O <= 16384 else 8)
      NT = 1
      TC = 4 if KT % 4 == 0 else (2 if KT % 2 == 0 else 1)
    elif M <= 32:
      MT = 2
      warps = 3 if (not qkv_mode and O <= 4096 and N8 % 3 == 0) else (4 if O <= 16384 else 8)
      NT = 1
      TC = 4 if KT % 4 == 0 else (2 if KT % 2 == 0 else 1)
    else:
      MT = 4
      warps = 8
      NT = 2
      TC = 2 if KT % 2 == 0 else 1
    threads = warps * 32
    cta_cols = warps * NT * 8
    assert (not qkv_mode) or (k_off % cta_cols == 0 and v_off % cta_cols == 0 and g_off % cta_cols == 0)
    k_chunk_elems = TC * 32
  has_pb = pos_buf is not None
  out_bf16 = (out_dtype == dtypes.bfloat16)
  in_dt = x.dtype if x.dtype in (dtypes.float32, dtypes.half, dtypes.bfloat16) else dtypes.float32
  in_tag = "f16" if in_dt == dtypes.half else ("bf16" if in_dt == dtypes.bfloat16 else "f32")
  extra_header = "#include <cuda_fp16.h>" if in_dt == dtypes.half else ""
  if in_dt == dtypes.bfloat16:
    x_ct = "uint4"
    x_loads_per_row = k_chunk_elems // 8
    x_stage_body = (
      f"int r = q / {x_loads_per_row};\n"
      f"      int kc = (q % {x_loads_per_row}) * 8;\n"
      "      unsigned long long row_x = (unsigned long long)(m0 + r) * X_STRIDE_MUL + src_idx;\n"
      "      *reinterpret_cast<uint4*>(&sh_x[buf][r][kc]) = x[row_x * (I / 8) + ((k_base + kc) >> 3)];")
  elif in_dt == dtypes.half:
    x_ct = "uint2"
    x_loads_per_row = k_chunk_elems // 4
    x_stage_body = (
      f"int r = q / {x_loads_per_row};\n"
      f"      int kc = (q % {x_loads_per_row}) * 4;\n"
      "      unsigned long long row_x = (unsigned long long)(m0 + r) * X_STRIDE_MUL + src_idx;\n"
      "      __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(&sh_x[buf][r][kc]);\n"
      "      uint2 raw = x[row_x * (I / 4) + ((k_base + kc) >> 2)];\n"
      "      const __half2* hp = reinterpret_cast<const __half2*>(&raw);\n"
      "      float2 f0 = __half22float2(hp[0]), f1 = __half22float2(hp[1]);\n"
      "      dst[0] = __floats2bfloat162_rn(f0.x, f0.y); dst[1] = __floats2bfloat162_rn(f1.x, f1.y);")
  else:
    x_ct = "float"
    x_loads_per_row = k_chunk_elems // 4
    x_stage_body = (
      f"int r = q / {x_loads_per_row};\n"
      f"      int kc = (q % {x_loads_per_row}) * 4;\n"
      "      unsigned long long row_x = (unsigned long long)(m0 + r) * X_STRIDE_MUL + src_idx;\n"
      "      float4 xv = *reinterpret_cast<const float4*>(x + row_x * I + k_base + kc);\n"
      "      __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(&sh_x[buf][r][kc]);\n"
      "      dst[0] = __floats2bfloat162_rn(xv.x, xv.y); dst[1] = __floats2bfloat162_rn(xv.z, xv.w);")
  out_ct = "__nv_bfloat16" if out_bf16 else "float"
  if out_bf16:
    if O % 2 == 0:
      store_gm0 = "if (col + 1 < O) *reinterpret_cast<__nv_bfloat162*>(&out[(unsigned long long)gm0 * O + col]) = __floats2bfloat162_rn(acc[mi][j][0], acc[mi][j][1]);"
      store_gm1 = "if (col + 1 < O) *reinterpret_cast<__nv_bfloat162*>(&out[(unsigned long long)gm1 * O + col]) = __floats2bfloat162_rn(acc[mi][j][2], acc[mi][j][3]);"
    else:
      store_gm0 = ("if (col < O) out[(unsigned long long)gm0 * O + col] = __float2bfloat16_rn(acc[mi][j][0]);\n"
                   "        if (col + 1 < O) out[(unsigned long long)gm0 * O + col + 1] = __float2bfloat16_rn(acc[mi][j][1]);")
      store_gm1 = ("if (col < O) out[(unsigned long long)gm1 * O + col] = __float2bfloat16_rn(acc[mi][j][2]);\n"
                   "        if (col + 1 < O) out[(unsigned long long)gm1 * O + col + 1] = __float2bfloat16_rn(acc[mi][j][3]);")
  else:
    store_gm0 = ("if (col < O) out[(unsigned long long)gm0 * O + col] = acc[mi][j][0];\n"
                 "        if (col + 1 < O) out[(unsigned long long)gm0 * O + col + 1] = acc[mi][j][1];")
    store_gm1 = ("if (col < O) out[(unsigned long long)gm1 * O + col] = acc[mi][j][2];\n"
                 "        if (col + 1 < O) out[(unsigned long long)gm1 * O + col + 1] = acc[mi][j][3];")

  pb_param = ",\n    const int* __restrict__ pos_buf" if has_pb else ""
  m_eff_expr = "min(M, pos_buf[1])" if has_pb else "M"
  if use_pf128:
    name = f"cuda_dense_bf16x_pf128_{in_tag}_{'bf16' if out_bf16 else 'f32'}_{M}_{O}_{I}_{int(has_pb)}_{int(qkv_mode)}"
    src = _TC_MMA_HELPER + _BF16X_HELPER + _DENSE_BF16X_PREFILL_128x128_BODY.format(
      extra_header=extra_header, name=name, out_ct=out_ct, x_ct=x_ct, pb_param=pb_param,
      M=M, O=O, I=I, N8=N8, KT=KT, qkv_mode=int(qkv_mode),
      k_off=k_off, v_off=v_off, g_off=g_off, m_eff_expr=m_eff_expr,
      x_loads_per_row=x_loads_per_row, x_stage_body=x_stage_body,
      store_gm0=store_gm0, store_gm1=store_gm1)
    g0 = ceildiv(O, 128)
    g1 = ceildiv(M, 128)
  else:
    name = f"cuda_dense_bf16x_{in_tag}_{'bf16' if out_bf16 else 'f32'}_{M}_{O}_{I}_w{warps}_mt{MT}_nt{NT}_tc{TC}_{int(has_pb)}_{int(qkv_mode)}"
    src = _TC_MMA_HELPER + _BF16X_HELPER + _DENSE_BF16X_GEMM_BODY.format(
      extra_header=extra_header, name=name, out_ct=out_ct, x_ct=x_ct, pb_param=pb_param,
      M=M, O=O, I=I, N8=N8, KT=KT, warps=warps, threads=threads, MT=MT, NT=NT, TC=TC, qkv_mode=int(qkv_mode),
      k_off=k_off, v_off=v_off, g_off=g_off, m_eff_expr=m_eff_expr,
      x_loads_per_row=x_loads_per_row, x_stage_body=x_stage_body,
      store_gm0=store_gm0, store_gm1=store_gm1)
    g0 = ceildiv(N8, warps * NT)
    g1 = ceildiv(M, MT * 16)
  lib = _compile_cuda(dev, name, src)
  est = Estimates(ops=M * O * I * 2, mem=int(O * I * 1.54) + M * (3 if qkv_mode else 1) * I * in_dt.itemsize + M * O * (2 if out_bf16 else 4))
  x_c = _as_contig(x, in_dt)
  out = Tensor.empty((M, O), dtype=(dtypes.bfloat16 if out_bf16 else dtypes.float32), device=dev)
  extra: list[Tensor] = [pos_buf] if has_pb and pos_buf is not None else []

  def fxn(*uops:UOp) -> UOp:
    lidx = UOp.special(threads, "lidx0")
    gidx0 = UOp.special(g0, "gidx0")
    gidx1 = UOp.special(g1, "gidx1")
    sink = UOp.sink(*(u.base for u in uops), lidx, gidx0, gidx1, arg=KernelInfo(name=name, estimates=est))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=src), UOp(Ops.BINARY, arg=lib)))

  return out.custom_kernel(sm_buf, exp_buf, hdr_buf, raw_buf, x_c, *extra, fxn=fxn)[0]
