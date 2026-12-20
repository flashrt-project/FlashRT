// SPDX-License-Identifier: Apache-2.0
//
// Shared device helpers of the hybrid-decoder kernels (libraries flashrt_hybrid_sm120 and, from the same sources,
// flashrt_hybrid_sm80).
//
// Numerics: BF16 storage between operations, FP32 inside them. Quantized weights are dequantized exactly
// to BF16 in registers (E2M1 x E4M3 and E4M3 values are exactly representable), so a product is the weight-only
// (A16) reading of the checkpoint. Compiled without fast-math.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <string.h>

namespace frt_hybrid {

__device__ __forceinline__ float bf16lo(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float bf16hi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }
__device__ __forceinline__ float bf2f(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float round_bf16(float f) { return __bfloat162float(__float2bfloat16_rn(f)); }
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}

template <int W = 32>
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = W / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
template <int W = 32>
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = W / 2; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

// Streamed 16-byte load that does not allocate in L1 (weights are read once per pass).
__device__ __forceinline__ uint4 ldg_stream(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p));
  return r;
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}

// Instructions by target (device code). Programmatic dependent launch exists from SM 9.0, the FP8 conversions from
// SM 8.9, the FP4 conversions from SM 10.0. Below, the PDL helpers are empty (a kernel then starts after its
// predecessor completed, which is all the contract needs) and a conversion the target lacks traps: the entries that
// quantize activations are not called there (flash_rt/hardware/rtx/hybrid_sm80.py refuses them by name).
#define FRT_HY_HAS_PDL (__CUDA_ARCH__ >= 900)
#define FRT_HY_HAS_E4M3 (__CUDA_ARCH__ >= 890)
#define FRT_HY_HAS_E2M1 (__CUDA_ARCH__ >= 1000)

// Programmatic dependent launch. Contract for every kernel launched with PDL: each block calls pdl_wait()
// unconditionally, and before it reads only static data (weights, constants) and writes nothing global.
// pdl_wait() first releases the next kernel of the stream, so its static prologue (weight loads) overlaps this
// kernel's whole run; correctness is transitive: a grid completes only after its wait returned, i.e. after its
// predecessor completed.
__device__ __forceinline__ void pdl_wait() {
#if FRT_HY_HAS_PDL
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
// For a kernel whose successor is a library kernel (cuBLASLt): those read some inputs (the device alpha) before
// their own wait, so the successor is released only at this kernel's completion.
__device__ __forceinline__ void pdl_wait_only() {
#if FRT_HY_HAS_PDL
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

// FP32 -> E2M1 x 8 (round to nearest, saturating), element 0 in the low nibble of byte 0.
__device__ __forceinline__ uint32_t cvt_e2m1x8(const float* v) {
  uint32_t out;
#if !FRT_HY_HAS_E2M1
  __trap();
  out = 0;
#else
  asm volatile(
      "{\n.reg .b8 b0, b1, b2, b3;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
      "mov.b32 %0, {b0, b1, b2, b3};\n}"
      : "=r"(out)
      : "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]));
#endif
  return out;
}

// FP32 -> E4M3 byte (round to nearest, saturating).
__device__ __forceinline__ uint8_t cvt_e4m3(float f) {
  uint16_t r;
#if !FRT_HY_HAS_E4M3
  __trap();
  r = 0;
#else
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(0.f), "f"(f));
#endif
  return (uint8_t)(r & 0xFF);
}

// Byte offset of block scale (row r, 16-element block kb) in the 128 x 4 tiled layout of cuBLASLt / CUTLASS
// (VEC16_UE4M3): tiles of 128 rows x 4 blocks, row-major over tiles; inside a tile [r % 32][r / 32 % 4][kb % 4].
__device__ __forceinline__ size_t sf_offset(int r, int kb, int kb_tiles) {
  return ((size_t)(r >> 7) * kb_tiles + (kb >> 2)) * 512 + (r & 31) * 16 + ((r >> 5) & 3) * 4 + (kb & 3);
}

// E4M3 byte (non-negative scale) -> FP32, exact (normal and subnormal).
__device__ __forceinline__ float e4m3_to_f32(uint32_t b) {
  float m = __uint_as_float((b & 0x7Fu) << 20) * 0x1p120f;
  return (b & 0x80u) ? -m : m;
}

// Four E2M1 codes in the low 16 bits of `w` (nibbles 0..3) -> two BF16x2 (nibble 0 low half of r0).
// Magnitudes come from byte tables through prmt, signs are or-ed into the high bytes.
struct E2M1Tables {
  static constexpr uint32_t kLo0 = 0xC0800000u, kLo1 = 0xC0804000u;  // low bytes of {0,.5,1,1.5 | 2,3,4,6}
  static constexpr uint32_t kHi0 = 0x3F3F3F00u, kHi1 = 0x40404040u;  // high bytes
};

// Eight E2M1 codes (one 32-bit word: byte i = codes 2i (low nibble), 2i+1 (high nibble)) -> four BF16x2:
// r[i] = {value(code 2i), value(code 2i+1)}.
__device__ __forceinline__ void e2m1x8_to_bf16x2(uint32_t w, uint32_t r[4]) {
  const uint32_t mag = w & 0x77777777u;
  const uint32_t s_lo = (w << 4) & 0x80808080u;  // byte i bit 7 = sign of code 2i
  const uint32_t s_hi = w & 0x80808080u;         // byte i bit 7 = sign of code 2i+1
  // codes 0..3 = nibbles 0..3 of mag (bytes 0, 1)
  {
    const uint32_t sel = mag & 0xFFFFu;
    const uint32_t lo4 = prmt(E2M1Tables::kLo0, E2M1Tables::kLo1, sel);
    uint32_t hi4 = prmt(E2M1Tables::kHi0, E2M1Tables::kHi1, sel);
    hi4 |= prmt(s_lo, s_hi, 0x5140u);  // [s(c0), s(c1), s(c2), s(c3)]
    r[0] = prmt(lo4, hi4, 0x5140u);
    r[1] = prmt(lo4, hi4, 0x7362u);
  }
  {
    const uint32_t sel = mag >> 16;
    const uint32_t lo4 = prmt(E2M1Tables::kLo0, E2M1Tables::kLo1, sel);
    uint32_t hi4 = prmt(E2M1Tables::kHi0, E2M1Tables::kHi1, sel);
    hi4 |= prmt(s_lo, s_hi, 0x7362u);
    r[2] = prmt(lo4, hi4, 0x5140u);
    r[3] = prmt(lo4, hi4, 0x7362u);
  }
}

// Two E4M3 bytes (b0 low) -> BF16x2, exact: place the 7 exponent/mantissa bits into the BF16 fields
// (value * 2^-120) and rebias with an exact BF16 multiply by 2^120.
__device__ __forceinline__ uint32_t e4m3x2_to_bf16x2(uint32_t two /* b0 | b1 << 16 */) {
  const uint32_t bits = ((two & 0x007F007Fu) << 4) | ((two & 0x00800080u) << 8);
  __nv_bfloat162 v = *reinterpret_cast<const __nv_bfloat162*>(&bits);
  const __nv_bfloat162 k = __floats2bfloat162_rn(0x1p120f, 0x1p120f);
  v = __hmul2(v, k);
  return *reinterpret_cast<uint32_t*>(&v);
}

__device__ __forceinline__ uint32_t bf16x2_mul(uint32_t a, uint32_t b) {
  __nv_bfloat162 x = *reinterpret_cast<const __nv_bfloat162*>(&a);
  __nv_bfloat162 y = *reinterpret_cast<const __nv_bfloat162*>(&b);
  x = __hmul2(x, y);
  return *reinterpret_cast<uint32_t*>(&x);
}

__device__ __forceinline__ void mma_bf16_16816(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t r[4], const void* smem) {
  uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t r[2], const void* smem) {
  uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(r[0]), "=r"(r[1]) : "r"(a));
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
  uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(a), "l"(gmem));
}
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_all;" ::: "memory"); }
__device__ __forceinline__ void cp_async4(void* smem, const void* gmem) {
  uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(a), "l"(gmem) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }

}  // namespace frt_hybrid
