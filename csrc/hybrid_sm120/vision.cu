// SPDX-License-Identifier: Apache-2.0
//
// Vision tower pieces (ViT blocks of Qwen3.5-family VLMs) around frt_hy_lt_gemm:
//   frt_hy_layernorm: LayerNorm (weight, bias) of rows, BF16 out and / or MXFP8 (E4M3 + UE8M0 per 32 in the 128 x 4
//     tiled layout of frt_hy_lt_gemm) of the BF16-rounded result; `merge` rows may be read as one row of the
//     quantized matrix (the patch merger's [S / 4][4 D] view of [S][D]).
//   frt_hy_act_quant: activation (none / GELU tanh / GELU erf) of BF16 rows, rounded to BF16, written back (BF16 path,
//     K % 8 == 0) and / or quantized to MXFP8 (K % 32 == 0).
//   frt_hy_rotary_2d: in place on the q and k parts of a fused qkv row: x * cos + rotate_half(x) * sin in FP32 (cos /
//     sin [S][Dh] FP32), as the reference.
// MXFP8 blocks: the same encoding as frt_hy_lt_quant (smallest power-of-two scale keeping the block within E4M3).
// Scale padding rows (to 128) are left to the caller (fill 127 once).
#include <math.h>

#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/hybrid_sm120.h"
#include "hybrid_sm120/launch.cuh"

namespace frt_hybrid {
namespace {

// one 32-element block -> 32 E4M3 bytes + the UE8M0 exponent byte
__device__ __forceinline__ uint8_t mxfp8_block(const float (&v)[32], uint4& lo, uint4& hi) {
  float bm = 0.f;
#pragma unroll
  for (int k = 0; k < 32; ++k) bm = fmaxf(bm, fabsf(v[k]));
  int e = bm > 0.f ? (int)ceilf(log2f(bm / 448.f)) : -127;
  if (bm > 0.f && ldexpf(448.f, e - 1) >= bm) e -= 1;   // log2f rounding guard
  if (bm > 0.f && ldexpf(448.f, e) < bm) e += 1;
  e = max(-127, min(127, e));
  const float inv = ldexpf(1.f, -e);
  uint32_t o[8];
#pragma unroll
  for (int k = 0; k < 8; ++k)
    o[k] = cvt_e4m3(v[4 * k] * inv) | (cvt_e4m3(v[4 * k + 1] * inv) << 8) | (cvt_e4m3(v[4 * k + 2] * inv) << 16) |
           (cvt_e4m3(v[4 * k + 3] * inv) << 24);
  lo = make_uint4(o[0], o[1], o[2], o[3]);
  hi = make_uint4(o[4], o[5], o[6], o[7]);
  return (uint8_t)(e + 127);
}

constexpr int kLnThreads = 128;
constexpr int kLnMaxVec = 4;   // D <= 128 * 8 * 4

// block per row
__global__ void __launch_bounds__(kLnThreads) layernorm_kernel(const __nv_bfloat16* __restrict__ x, int ldx, int D,
                                                               const __nv_bfloat16* __restrict__ w,
                                                               const __nv_bfloat16* __restrict__ b, float eps,
                                                               __nv_bfloat16* __restrict__ y, int ldy,
                                                               uint8_t* __restrict__ xq, uint8_t* __restrict__ xsf,
                                                               int merge) {
  extern __shared__ __align__(16) __nv_bfloat16 ln_row[];   // D
  __shared__ float red[2][kLnThreads / 32];
  pdl_wait_only();
  const int r = blockIdx.x, tid = threadIdx.x, nv = D / 8;
  const __nv_bfloat16* row = x + (size_t)r * ldx;
  float v[kLnMaxVec][8];
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < kLnMaxVec; ++i) {
    const int c = tid + i * kLnThreads;
    if (c < nv) {
      const uint4 u = *reinterpret_cast<const uint4*>(row + c * 8);
      const uint32_t q[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        v[i][2 * k] = bf16lo(q[k]);
        v[i][2 * k + 1] = bf16hi(q[k]);
        s += v[i][2 * k] + v[i][2 * k + 1];
      }
    }
  }
  s = warp_sum(s);
  if ((tid & 31) == 0) red[0][tid >> 5] = s;
  __syncthreads();
  float mean = 0.f;
#pragma unroll
  for (int i = 0; i < kLnThreads / 32; ++i) mean += red[0][i];
  mean /= D;
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < kLnMaxVec; ++i)
    if (tid + i * kLnThreads < nv)
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const float d = v[i][k] - mean;
        ss = fmaf(d, d, ss);
      }
  ss = warp_sum(ss);
  if ((tid & 31) == 0) red[1][tid >> 5] = ss;
  __syncthreads();
  float var = 0.f;
#pragma unroll
  for (int i = 0; i < kLnThreads / 32; ++i) var += red[1][i];
  const float rstd = rsqrtf(var / D + eps);
#pragma unroll
  for (int i = 0; i < kLnMaxVec; ++i) {
    const int c = tid + i * kLnThreads;
    if (c < nv) {
      const uint4 wu = *reinterpret_cast<const uint4*>(w + c * 8);
      const uint4 bu = *reinterpret_cast<const uint4*>(b + c * 8);
      const uint32_t wq[4] = {wu.x, wu.y, wu.z, wu.w}, bq[4] = {bu.x, bu.y, bu.z, bu.w};
      uint32_t o[4];
#pragma unroll
      for (int k = 0; k < 4; ++k)
        o[k] = pack_bf16x2(fmaf((v[i][2 * k] - mean) * rstd, bf16lo(wq[k]), bf16lo(bq[k])),
                           fmaf((v[i][2 * k + 1] - mean) * rstd, bf16hi(wq[k]), bf16hi(bq[k])));
      const uint4 ou = make_uint4(o[0], o[1], o[2], o[3]);
      if (y) *reinterpret_cast<uint4*>(y + (size_t)r * ldy + c * 8) = ou;
      *reinterpret_cast<uint4*>(ln_row + c * 8) = ou;
    }
  }
  if (!xq) return;
  __syncthreads();
  const int nb = D / 32, K = merge * D, kb_tiles = (K / 32 + 3) / 4;
  for (int g = tid; g < nb; g += kLnThreads) {
    float f[32];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const uint4 u = *reinterpret_cast<const uint4*>(ln_row + g * 32 + 8 * q);
      const uint32_t wq[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        f[8 * q + 2 * k] = bf16lo(wq[k]);
        f[8 * q + 2 * k + 1] = bf16hi(wq[k]);
      }
    }
    uint4 lo, hi;
    const uint8_t sc = mxfp8_block(f, lo, hi);
    uint4* dst = reinterpret_cast<uint4*>(xq + (size_t)r * D + g * 32);   // [M / merge][K] row-major == [M][D]
    dst[0] = lo;
    dst[1] = hi;
    xsf[sf_offset(r / merge, (r % merge) * nb + g, kb_tiles)] = sc;
  }
}

__device__ __forceinline__ float act_of(float x, int act) {
  if (act == 1) {   // GELU, tanh approximation (as torch's approximate="tanh")
    const float k0 = 0.7978845608028654f, k1 = 0.044715f;
    return 0.5f * x * (1.f + tanhf(k0 * (x + k1 * x * x * x)));
  }
  if (act == 2) return 0.5f * x * (1.f + erff(x * 0.7071067811865476f));   // GELU (erf)
  return x;
}

// grid: rows; a thread per 32-element block
__global__ void __launch_bounds__(128) act_quant_kernel(__nv_bfloat16* __restrict__ x, int ldx, int K, int act,
                                                        int write_bf16, uint8_t* __restrict__ xq,
                                                        uint8_t* __restrict__ xsf) {
  pdl_wait_only();
  const int r = blockIdx.x, kb_tiles = (K / 32 + 3) / 4;
  __nv_bfloat16* row = x + (size_t)r * ldx;
  if (!xq) {   // BF16 only: 8 elements per step (K % 8 == 0)
    for (int c = threadIdx.x; c < K / 8; c += 128) {
      const uint4 u = *reinterpret_cast<const uint4*>(row + c * 8);
      const uint32_t wq[4] = {u.x, u.y, u.z, u.w};
      uint32_t o[4];
#pragma unroll
      for (int k = 0; k < 4; ++k)
        o[k] = pack_bf16x2(act_of(bf16lo(wq[k]), act), act_of(bf16hi(wq[k]), act));
      *reinterpret_cast<uint4*>(row + c * 8) = make_uint4(o[0], o[1], o[2], o[3]);
    }
    return;
  }
  for (int g = threadIdx.x; g < K / 32; g += 128) {
    float f[32];
    uint32_t o[16];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const uint4 u = *reinterpret_cast<const uint4*>(row + g * 32 + 8 * q);
      const uint32_t wq[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        f[8 * q + 2 * k] = round_bf16(act_of(bf16lo(wq[k]), act));
        f[8 * q + 2 * k + 1] = round_bf16(act_of(bf16hi(wq[k]), act));
        o[4 * q + k] = pack_bf16x2(f[8 * q + 2 * k], f[8 * q + 2 * k + 1]);
      }
    }
    if (write_bf16) {
      uint4* d = reinterpret_cast<uint4*>(row + g * 32);
#pragma unroll
      for (int q = 0; q < 4; ++q) d[q] = make_uint4(o[4 * q], o[4 * q + 1], o[4 * q + 2], o[4 * q + 3]);
    }
    if (xq) {
      uint4 lo, hi;
      const uint8_t sc = mxfp8_block(f, lo, hi);
      uint4* dst = reinterpret_cast<uint4*>(xq + (size_t)r * K + g * 32);
      dst[0] = lo;
      dst[1] = hi;
      xsf[sf_offset(r, g, kb_tiles)] = sc;
    }
  }
}

// thread per (row, head, pair i < Dh / 2) of q and of k
__global__ void __launch_bounds__(256) rotary_2d_kernel(__nv_bfloat16* __restrict__ qkv, int ld, int S, int H, int Dh,
                                                        const float* __restrict__ cs, const float* __restrict__ sn) {
  pdl_wait();
  const int half = Dh / 2;
  const long long n = (long long)S * 2 * H * half;
  for (long long t = (long long)blockIdx.x * 256 + threadIdx.x; t < n; t += (long long)gridDim.x * 256) {
    const int i = (int)(t % half);
    const long long rest = t / half;
    const int hh = (int)(rest % (2 * H));   // q heads then k heads
    const int s = (int)(rest / (2 * H));
    __nv_bfloat16* p = qkv + (size_t)s * ld + (size_t)hh * Dh;
    const float x1 = bf2f(p[i]), x2 = bf2f(p[i + half]);
    const float* c = cs + (size_t)s * Dh;
    const float* z = sn + (size_t)s * Dh;
    p[i] = __float2bfloat16_rn(__fadd_rn(__fmul_rn(x1, c[i]), __fmul_rn(-x2, z[i])));
    p[i + half] = __float2bfloat16_rn(__fadd_rn(__fmul_rn(x2, c[i + half]), __fmul_rn(x1, z[i + half])));
  }
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

extern "C" {

int frt_hy_layernorm(const void* x, int ldx, int M, int D, const void* w, const void* b, float eps, void* y, int ldy,
                     void* xq, void* xsf, int merge, cudaStream_t s, int pdl) {
  if (D % 32 || D > kLnThreads * 8 * kLnMaxVec || ldx % 8 || (y && ldy % 8) || (!y && !xq) || merge < 1 ||
      M % merge)
    return 1;
  return rc_of(launch_k(layernorm_kernel, dim3(M), dim3(kLnThreads), (size_t)D * 2, s, pdl, (const __nv_bfloat16*)x,
                        ldx, D, (const __nv_bfloat16*)w, (const __nv_bfloat16*)b, eps, (__nv_bfloat16*)y, ldy,
                        (uint8_t*)xq, (uint8_t*)xsf, merge));
}

int frt_hy_act_quant(void* x, int ldx, int M, int K, int act, int write_bf16, void* xq, void* xsf, cudaStream_t s,
                     int pdl) {
  if ((xq ? K % 32 : K % 8) || ldx % 8 || act < 0 || act > 2 || (!write_bf16 && !xq)) return 1;
  return rc_of(launch_k(act_quant_kernel, dim3(M), dim3(128), 0, s, pdl, (__nv_bfloat16*)x, ldx, K, act, write_bf16,
                        (uint8_t*)xq, (uint8_t*)xsf));
}

int frt_hy_rotary_2d(void* qkv, int ld, int S, int H, int Dh, const float* cs, const float* sn, cudaStream_t s,
                     int pdl) {
  if (Dh % 2) return 1;
  const long long n = (long long)S * 2 * H * (Dh / 2);
  const int grid = (int)min(n / 256 + 1, (long long)4096);
  return rc_of(launch_k(rotary_2d_kernel, dim3(grid), dim3(256), 0, s, pdl, (__nv_bfloat16*)qkv, ld, S, H, Dh, cs, sn));
}

}  // extern "C"
