// SPDX-License-Identifier: Apache-2.0
//
// RMSNorm straight into the quantized operand of the next long-row GEMM (prefill): the normalised BF16 row is
// never stored, only its MXFP8 (E4M3, UE8M0 per 32) or static-scale NVFP4 (E2M1, E4M3 per 16 relative to a
// calibrated global scale) operand in the tiled layout of frt_hy_lt_gemm.
//
// norm_quant: the row is read as BF16 h.
// add_norm_quant: first h = bf16(acc * rs + h) (the per-row-scaled FP32 product of the previous GEMM added to the
//   residual stream, as frt_hy_rowscale_out mode 1), h written back, then the same.
//
// Every value is bitwise that of the unfused chain (rowscale_out ->) rmsnorm -> lt_quant / lt_quant_static /
// quant_mx8: the sum of squares runs in rmsnorm_kernel's order (thread t: columns t + 256 i, then the block sum),
// the normalised values go through shared memory to the block quantizers.
#include <cstring>

#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/hybrid_sm120.h"
#include "hybrid_sm120/launch.cuh"

namespace frt_hybrid {
namespace {

constexpr int kPer = 16;  // columns per thread: H <= 4096

template <int NW>
__device__ __forceinline__ float block_sum_nq(float v, float* red) {
  v = warp_sum(v);
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  __syncthreads();
  if (l == 0) red[w] = v;
  __syncthreads();
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < NW; ++i) s += red[i];
  return s;
}

struct NormQuant {
  const float* acc;  // add: [M][H] FP32 product
  const float* rs;   // add: [H] per-row weight scales of that product
  __nv_bfloat16* h;  // [M][ldh] residual stream (add: updated)
  int ldh;
  const __nv_bfloat16* w;  // norm weight [H]
  float eps, offset;
  int M, H;
  const float* gscale;  // NVFP4: calibrated global scale (device scalar)
  uint8_t* xq;
  uint8_t* xsf;
  int kb_tiles;
  float* xscale;
  float4 seg;
  float* alpha;
};

// ADD: 0 none, 1 acc * rs + h as two roundings (FMUL, FADD), 2 as one FMA
template <int FMT, int ADD>
__global__ void __launch_bounds__(256) norm_quant_kernel(const __grid_constant__ NormQuant p) {
  __shared__ float red[8];
  extern __shared__ __align__(16) __nv_bfloat16 sn[];  // [H] normalised row
  const int r = blockIdx.x, t = threadIdx.x;
  const int H = p.H;
  float wv[kPer];
#pragma unroll
  for (int i = 0; i < kPer; ++i) {
    const int c = t + i * 256;
    wv[i] = c < H ? p.offset + bf2f(p.w[c]) : 0.f;
  }
  pdl_wait_only();
  const float s = FMT == FRT_HY_NVFP4 ? *p.gscale : 1.f;
  if (r == 0 && t == 0) {
    p.xscale[0] = s;
    p.alpha[0] = s * p.seg.x;
    p.alpha[1] = s * p.seg.y;
    p.alpha[2] = s * p.seg.z;
    p.alpha[3] = s * p.seg.w;
  }
  constexpr int BS = FMT == FRT_HY_NVFP4 ? 16 : 32;
  if (r >= p.M) {  // padding rows of the 128-row scale tiles
    for (int b = t; b < H / BS; b += 256) p.xsf[sf_offset(r, b, p.kb_tiles)] = FMT == FRT_HY_NVFP4 ? 0 : 127;
    return;
  }
  __nv_bfloat16* __restrict__ hr = p.h + (size_t)r * p.ldh;
  const float* __restrict__ ar = p.acc + (size_t)r * H;
  const float* __restrict__ rs = p.rs;
  // every load before any store (h is read and written)
  float v[kPer], ss = 0.f;
#pragma unroll
  for (int i = 0; i < kPer; ++i) {
    const int c = t + i * 256;
    v[i] = c < H ? bf2f(hr[c]) : 0.f;
  }
  if constexpr (ADD) {
    float a[kPer], sc[kPer];
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
      const int c = t + i * 256;
      a[i] = c < H ? ar[c] : 0.f;
      sc[i] = c < H ? rs[c] : 0.f;
    }
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
      const int c = t + i * 256;
      const float x = ADD == 2 ? fmaf(a[i], sc[i], v[i]) : __fadd_rn(__fmul_rn(a[i], sc[i]), v[i]);
      const __nv_bfloat16 hb = __float2bfloat16_rn(x);
      if (c < H) hr[c] = hb;
      v[i] = c < H ? __bfloat162float(hb) : 0.f;
    }
  }
#pragma unroll
  for (int i = 0; i < kPer; ++i) ss += v[i] * v[i];
  ss = block_sum_nq<8>(ss, red);
  const float inv = rsqrtf(ss / H + p.eps);
#pragma unroll
  for (int i = 0; i < kPer; ++i) {
    const int c = t + i * 256;
    if (c < H) sn[c] = __float2bfloat16_rn(v[i] * inv * wv[i]);
  }
  __syncthreads();
  for (int b = t; b < H / BS; b += 256) {
    const uint4* w16 = reinterpret_cast<const uint4*>(sn + b * BS);
    if constexpr (FMT == FRT_HY_FP8) {
      uint32_t w[16];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const uint4 u = w16[q];
        w[4 * q] = u.x; w[4 * q + 1] = u.y; w[4 * q + 2] = u.z; w[4 * q + 3] = u.w;
      }
      float bm = 0.f;
#pragma unroll
      for (int k = 0; k < 16; ++k) bm = fmaxf(bm, fmaxf(fabsf(bf16lo(w[k])), fabsf(bf16hi(w[k]))));
      int e = bm > 0.f ? (int)ceilf(log2f(bm / 448.f)) : -127;
      if (bm > 0.f && ldexpf(448.f, e - 1) >= bm) e -= 1;
      if (bm > 0.f && ldexpf(448.f, e) < bm) e += 1;
      e = max(-127, min(127, e));
      const float iv = ldexpf(1.f, -e);
      uint32_t o[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const uint32_t a0 = cvt_e4m3(bf16lo(w[2 * k]) * iv), a1 = cvt_e4m3(bf16hi(w[2 * k]) * iv);
        const uint32_t a2 = cvt_e4m3(bf16lo(w[2 * k + 1]) * iv), a3 = cvt_e4m3(bf16hi(w[2 * k + 1]) * iv);
        o[k] = a0 | (a1 << 8) | (a2 << 16) | (a3 << 24);
      }
      uint4* dst = reinterpret_cast<uint4*>(p.xq + (size_t)r * H + b * 32);
      dst[0] = make_uint4(o[0], o[1], o[2], o[3]);
      dst[1] = make_uint4(o[4], o[5], o[6], o[7]);
      p.xsf[sf_offset(r, b, p.kb_tiles)] = (uint8_t)(e + 127);
    } else {
      const uint4 u0 = w16[0], u1 = w16[1];
      const uint32_t w32[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
      float x[16];
      float bm = 0.f;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        x[2 * k] = bf16lo(w32[k]);
        x[2 * k + 1] = bf16hi(w32[k]);
        bm = fmaxf(bm, fmaxf(fabsf(x[2 * k]), fabsf(x[2 * k + 1])));
      }
      const uint8_t sq = cvt_e4m3(bm / 6.f / s);
      const float sd = e4m3_to_f32(sq) * s;
      const float iv = sd > 0.f ? 1.f / sd : 0.f;
#pragma unroll
      for (int k = 0; k < 16; ++k) x[k] *= iv;
      const uint32_t q0 = cvt_e2m1x8(x), q1 = cvt_e2m1x8(x + 8);
      *reinterpret_cast<uint2*>(p.xq + (size_t)r * (H / 2) + b * 8) = make_uint2(q0, q1);
      p.xsf[sf_offset(r, b, p.kb_tiles)] = sq;
    }
  }
}

template <int FMT, int ADD>
int launch_nq(const NormQuant& p, cudaStream_t s, int pdl) {
  const int Mp = (p.M + 127) / 128 * 128;
  return rc_of(launch_k(norm_quant_kernel<FMT, ADD>, dim3(Mp), dim3(256), (size_t)p.H * 2, s, pdl, p));
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

// format FRT_HY_FP8 (gscale unused) or FRT_HY_NVFP4 (static: gscale); acc / rs null: norm only; add_mode 1 / 2:
// acc * rs + h rounded twice / fused (the form that matches frt_hy_rowscale_out on this build).
extern "C" int frt_hy_norm_quant(int format, const float* acc, const float* rs, int add_mode, void* h, int ldh,
                                 const void* w, float eps, float offset, int M, int H, const float* gscale, void* xq,
                                 void* xsf, float* xscale, const float* seg_scale, float* alpha, cudaStream_t s,
                                 int pdl) {
  if (H > 256 * kPer || H % 32 || ldh % 8 || M < 1 || !alpha) return 1;
  if (format == FRT_HY_NVFP4 && !gscale) return 1;
  if ((acc == nullptr) != (add_mode == 0) || (acc && !rs)) return 1;
  // (every byte set, the padding after ldh and kb_tiles too: a captured launch's parameters are compared byte for
  // byte when a graph is pointed at other buffers, and padding left as the stack had it differs between captures)
  NormQuant p;
  std::memset(&p, 0, sizeof p);
  p.acc = acc, p.rs = rs, p.h = (__nv_bfloat16*)h, p.ldh = ldh, p.w = (const __nv_bfloat16*)w, p.eps = eps;
  p.offset = offset, p.M = M, p.H = H, p.gscale = gscale, p.xq = (uint8_t*)xq, p.xsf = (uint8_t*)xsf;
  p.kb_tiles = format == FRT_HY_NVFP4 ? (H / 16 + 3) / 4 : (H / 32 + 3) / 4;
  p.xscale = xscale, p.seg = make_float4(1.f, 1.f, 1.f, 1.f), p.alpha = alpha;
  if (seg_scale) p.seg = make_float4(seg_scale[0], seg_scale[1], seg_scale[2], seg_scale[3]);
  if (format == FRT_HY_FP8) {
    if (add_mode == 0) return launch_nq<FRT_HY_FP8, 0>(p, s, pdl);
    if (add_mode == 1) return launch_nq<FRT_HY_FP8, 1>(p, s, pdl);
    return launch_nq<FRT_HY_FP8, 2>(p, s, pdl);
  }
  if (format == FRT_HY_NVFP4) {
    if (add_mode == 0) return launch_nq<FRT_HY_NVFP4, 0>(p, s, pdl);
    if (add_mode == 1) return launch_nq<FRT_HY_NVFP4, 1>(p, s, pdl);
    return launch_nq<FRT_HY_NVFP4, 2>(p, s, pdl);
  }
  return 1;
}
