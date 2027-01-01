// SPDX-License-Identifier: Apache-2.0
//
// The DeltaNet's gated norm over long runs, out = bf16(rmsnorm(o) * w) * silu(z), as BF16 rows or as the next product's
// MXFP8 operand: the values of gated_norm_rs_kernel (csrc/hybrid_sm110/rowscale_consumers.cu). What differs is what a warp
// waits for: a block keeps to one head, so the head's scales and weights are loaded once, before the previous kernel has
// finished; 16-byte accesses, two rows a warp and four in flight; roundings to BF16 in pairs; the FP32 SiLU by its
// expression with the division's fast path written out (the shared table costs four scattered loads of the L2 for every
// sixteen bytes of output).
#include "hybrid_sm100/long_rows.h"
#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/launch.cuh"

namespace frt_hybrid {
namespace {

constexpr int kD = 128;

struct GatedLong {
  const __nv_bfloat16* o;      // [R][heads][128]
  const __nv_bfloat16* z;      // [R][ldz]
  int ldz;
  const float* rs_z;           // per-column scales of z applied on load, or null
  const __nv_bfloat16* w;      // [128]
  __nv_bfloat16* out;          // [R][heads][128], or null: the operand
  uint8_t* xq;                 // E4M3 [R][K], K = heads * 128
  uint8_t* xsf;                // UE8M0 per 32 columns, 128 x 4 tiled; rows R .. Rp - 1 get unit scales
  float* xscale;
  float* alpha;
  float seg[4];
  int R, Rp, heads;
  float eps;
};

// a / b, correctly rounded: the fast path of the IEEE division, for |a| in [2^-60, 2^60], b in [1, 2^60]
__device__ __forceinline__ float div_in_range(float a, float b) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(b));   // (1 / b is far from subnormal)
  r = fmaf(r, fmaf(-b, r, 1.f), r);
  float q = a * r;
  q = fmaf(fmaf(-b, q, a), r, q);
  return fmaf(fmaf(-b, q, a), r, q);
}
__device__ __forceinline__ bool silu_in_range(float z) { return fabsf(z) >= 0x1p-60f && fabsf(z) <= 40.f; }
__device__ __forceinline__ float silu_exact(float z) { return z / (1.f + expf(-z)); }
__device__ __forceinline__ float silu_fast(float z) { return div_in_range(z, 1.f + expf(-z)); }

// Rounding to BF16 two values at a time: the packed conversion is an ordinary instruction, the conversion of a single
// value (round_bf16) runs on the conversion unit at an eighth of its rate. The same bits.
__device__ __forceinline__ void round8(float x[8]) {
#pragma unroll
  for (int k = 0; k < 8; k += 2) {
    const uint32_t p = pack_bf16x2(x[k], x[k + 1]);
    x[k] = bf16lo(p);
    x[k + 1] = bf16hi(p);
  }
}
__device__ __forceinline__ void unpack8(uint4 v, float x[8]) {
  x[0] = bf16lo(v.x); x[1] = bf16hi(v.x); x[2] = bf16lo(v.y); x[3] = bf16hi(v.y);
  x[4] = bf16lo(v.z); x[5] = bf16hi(v.z); x[6] = bf16lo(v.w); x[7] = bf16hi(v.w);
}

// smallest power of two 2^e with bm / 2^e <= 448, clamped to [-127, 127], from bm's bits; 2^-e (the rule of lt_quant_kernel<FP8>)
__device__ __forceinline__ int mx8_exp(float bm) {
  const uint32_t b = __float_as_uint(bm);
  if (b == 0u) return -127;
  const int E = (int)(b >> 23) - 127;
  if (E == -127) return -127;
  return max(-127, min(127, E - 8 + ((b & 0x7FFFFFu) > 0x600000u ? 1 : 0)));
}
__device__ __forceinline__ float mx8_inv(int e) {
  return e < 127 ? __uint_as_float((uint32_t)(127 - e) << 23) : __uint_as_float(0x00400000u);
}
// two values -> two E4M3 bytes (lo in the low one)
__device__ __forceinline__ uint32_t cvt_e4m3x2(float lo, float hi) {
  uint16_t r;
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}

// block (head, 32 rows); half a warp to a row, a lane to eight columns; two pairs of rows a warp
template <bool MX8>
__global__ void __launch_bounds__(256) gated_norm_long_kernel(const __grid_constant__ GatedLong p) {
  constexpr int PAIRS = 2;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, half = lane >> 4, m = lane & 15;
  const int h = blockIdx.x, col = h * kD + 8 * m, K = p.heads * kD;
  float wv[8], rs[8];
  unpack8(*reinterpret_cast<const uint4*>(p.w + 8 * m), wv);
  if (p.rs_z) {
#pragma unroll
    for (int k = 0; k < 8; ++k) rs[k] = p.rs_z[col + k];
  }
  pdl_wait();
  if (MX8 && blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
    p.xscale[0] = 1.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) p.alpha[i] = p.seg[i];
  }
  uint4 ow[PAIRS], zw[PAIRS];
  int row[PAIRS];
#pragma unroll
  for (int i = 0; i < PAIRS; ++i) {
    const int r = row[i] = (blockIdx.y * 8 + warp) * 2 * PAIRS + 2 * i + half;
    if (r < p.R) {
      ow[i] = *reinterpret_cast<const uint4*>(p.o + (size_t)r * K + col);
      zw[i] = *reinterpret_cast<const uint4*>(p.z + (size_t)r * p.ldz + col);
    } else {
      ow[i] = zw[i] = make_uint4(0u, 0u, 0u, 0u);
      if (MX8 && r < p.Rp && (lane & 3) == 0) p.xsf[sf_offset(r, col / 32, (K / 32 + 3) / 4)] = 127;
    }
  }
#pragma unroll
  for (int i = 0; i < PAIRS; ++i) {
    float v[8], z[8];
    unpack8(ow[i], v);
    unpack8(zw[i], z);
    // the sum of squares as a warp of four columns a lane adds it: fours of columns 64 apart, then 32, 16, 8, 4
    float s[2];
#pragma unroll
    for (int q = 0; q < 2; ++q)
      s[q] = fmaf(v[4 * q + 3], v[4 * q + 3], fmaf(v[4 * q + 2], v[4 * q + 2], fmaf(v[4 * q + 1], v[4 * q + 1], v[4 * q] * v[4 * q])));
#pragma unroll
    for (int d = 8; d > 0; d >>= 1) {
      s[0] = __fadd_rn(s[0], __shfl_xor_sync(0xffffffffu, s[0], d));
      s[1] = __fadd_rn(s[1], __shfl_xor_sync(0xffffffffu, s[1], d));
    }
    const float inv = rsqrtf(__fadd_rn(__fadd_rn(s[0], s[1]) / (float)kD, p.eps));
    bool in = true;
    if (p.rs_z) {
#pragma unroll
      for (int k = 0; k < 8; ++k) z[k] *= rs[k];
      round8(z);
    }
    float sz[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      sz[k] = silu_fast(z[k]);
      in = in && silu_in_range(z[k]);
    }
    if (!in) {   // (zero, tiny or large gates)
#pragma unroll
      for (int k = 0; k < 8; ++k) sz[k] = silu_exact(z[k]);
    }
    float y[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) y[k] = __fmul_rn(v[k], inv);
    round8(y);
#pragma unroll
    for (int k = 0; k < 8; ++k) y[k] = __fmul_rn(wv[k], y[k]);
    round8(y);
#pragma unroll
    for (int k = 0; k < 8; ++k) y[k] = __fmul_rn(y[k], sz[k]);
    round8(y);
    const int r = row[i];
    if constexpr (MX8) {
      float bm = fabsf(y[0]);
#pragma unroll
      for (int k = 1; k < 8; ++k) bm = fmaxf(bm, fabsf(y[k]));
      bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
      bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 2));
      const int e = mx8_exp(bm);
      const float qi = mx8_inv(e);
      if (r < p.R) {
        *reinterpret_cast<uint2*>(p.xq + (size_t)r * K + col) =
            make_uint2(cvt_e4m3x2(y[0] * qi, y[1] * qi) | cvt_e4m3x2(y[2] * qi, y[3] * qi) << 16,
                       cvt_e4m3x2(y[4] * qi, y[5] * qi) | cvt_e4m3x2(y[6] * qi, y[7] * qi) << 16);
        if ((lane & 3) == 0) p.xsf[sf_offset(r, col / 32, (K / 32 + 3) / 4)] = (uint8_t)(e + 127);
      }
    } else if (r < p.R) {
      *reinterpret_cast<uint4*>(p.out + (size_t)r * K + col) =
          make_uint4(pack_bf16x2(y[0], y[1]), pack_bf16x2(y[2], y[3]), pack_bf16x2(y[4], y[5]), pack_bf16x2(y[6], y[7]));
    }
  }
}

// every BF16 value: the fast form inside its range, and the range's complement is what the kernel sends to the expression
__global__ void silu_check_kernel(int* out) {
  const float z = __uint_as_float((uint32_t)(blockIdx.x * 256 + threadIdx.x) << 16);
  if (silu_in_range(z) && __float_as_uint(silu_fast(z)) != __float_as_uint(silu_exact(z))) atomicAdd(out, 1);
}

int run(const GatedLong& p, cudaStream_t s, int pdl) {
  if (((uintptr_t)p.o | (uintptr_t)p.z | (uintptr_t)p.w | (uintptr_t)p.out) & 15 || ((uintptr_t)p.xq & 7) || p.ldz % 8 || p.R < 1) return 1;
  const dim3 grid(p.heads, (p.Rp + 31) / 32);
  return rc_of(p.xq ? launch_k(gated_norm_long_kernel<true>, grid, dim3(256), 0, s, pdl, p)
                    : launch_k(gated_norm_long_kernel<false>, grid, dim3(256), 0, s, pdl, p));
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

extern "C" int frt_hy_gated_norm_long(const void* o, const void* z, int ldz, const float* rs_z, const void* w, void* out,
                                      int R, int heads, float eps, cudaStream_t s, int pdl) {
  GatedLong p{};
  p.o = (const __nv_bfloat16*)o; p.z = (const __nv_bfloat16*)z; p.ldz = ldz; p.rs_z = rs_z; p.w = (const __nv_bfloat16*)w;
  p.out = (__nv_bfloat16*)out; p.R = p.Rp = R; p.heads = heads; p.eps = eps;
  return run(p, s, pdl);
}

extern "C" int frt_hy_gated_norm_long_mx8(const void* o, const void* z, int ldz, const float* rs_z, const void* w, int R,
                                          int heads, float eps, void* xq, void* xsf, float* xscale, float* alpha,
                                          const float* seg, cudaStream_t s, int pdl) {
  if (!xq) return 1;
  GatedLong p{};
  p.o = (const __nv_bfloat16*)o; p.z = (const __nv_bfloat16*)z; p.ldz = ldz; p.rs_z = rs_z; p.w = (const __nv_bfloat16*)w;
  p.xq = (uint8_t*)xq; p.xsf = (uint8_t*)xsf; p.xscale = xscale; p.alpha = alpha;
  for (int i = 0; i < 4; ++i) p.seg[i] = seg ? seg[i] : 1.f;
  p.R = R; p.Rp = (R + 127) / 128 * 128; p.heads = heads; p.eps = eps;
  return run(p, s, pdl);
}

extern "C" int frt_hy_silu_f32_mismatches(int* out, cudaStream_t s) {
  cudaMemsetAsync(out, 0, sizeof(int), s);
  return rc_of(launch_k(silu_check_kernel, dim3(256), dim3(256), 0, s, 0, out));
}
