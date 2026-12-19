// SPDX-License-Identifier: Apache-2.0
//
// Rows FP4 GEMM: y[R, N] = x[R, K] . W[N, K]^T for R <= 16 rows (verification / decode) on the FP4 tensor cores:
// W4A4 (NVFP4 weights and activations, E4M3 per 16, FP32 accumulate), mma.m16n8k64 kind::mxf4nvf4 block_scale 4X.
//
// Weights live in "units" (a second, load-time copy of the checkpoint's NVFP4 weights): 512 bytes per 16 output
// features x 64 reduction elements, the A fragments of the mma as they are (lane g = lane / 4, t = lane % 4 holds
// row g bytes [4t, 4t+4), row g+8 bytes [4t, ..), row g bytes [16+4t, ..), row g+8 bytes [16+4t, ..) of the unit's
// 32-byte row segment); unit scales 64 bytes [row 0..15][4 blocks of 16]. Activations: per row NVFP4 (E2M1 codes,
// E4M3 per 16, FP32 per row: gs = amax / (448 * 6)) from frt_hy_quant_rows_fp4.
// Block = one 16-feature tile x all rows (one or two n-tiles of 8); its 8 warps split the K units, stream their
// weight units (prefetch depth 3), read the activation fragments from L1, and the partial accumulators are summed
// in warp order through shared memory (deterministic). Epilogue: FP32 accumulator x weight scale (segment or row)
// x row scale; BF16, FP32 or BF16 residual add.
#include <cstdlib>
#include <cstring>

#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/hybrid_sm120.h"
#include "hybrid_sm120/launch.cuh"

namespace frt_hybrid {
namespace {

constexpr int kW = 8;      // warps per block
// weight units in flight per warp: the kernel's kPF (3; with XPF also 4, 6, 8: FRT_HY_FP4_PF)

__device__ __forceinline__ uint4 ldg_nc(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

__device__ __forceinline__ void mma_fp4(float c[4], const uint4& a, uint32_t b0, uint32_t b1, uint32_t sfa,
                                        uint32_t sfb, int tidb) {
  switch (tidb) {
#define FRT_MMA_FP4(T)                                                                                       \
  case T:                                                                                                    \
    asm volatile(                                                                                            \
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 " \
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};"           \
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])                                                     \
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "r"(sfa), "h"((uint16_t)0),              \
          "h"((uint16_t)0), "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)T));                                   \
    break;
    FRT_MMA_FP4(0) FRT_MMA_FP4(1) FRT_MMA_FP4(2) FRT_MMA_FP4(3)
#undef FRT_MMA_FP4
  }
}

struct Fp4Rows {
  const uint8_t* w;      // units
  const uint8_t* wsf;    // unit scales
  const uint8_t* xq;     // [R][K/2]
  const uint8_t* xsf;    // [R][K/16]
  const float* xgs;      // [R]
  int R, N, K;
  void* y;
  int ldy;
  int epilogue;
  int seg_end[4];
  float seg_scale[4];
  const float* row_scale;
};

__device__ __forceinline__ float wscale(const Fp4Rows& p, int row) {
  if (p.row_scale) return p.row_scale[row];
  float s = p.seg_scale[3];
#pragma unroll
  for (int i = 2; i >= 0; --i)
    if (row < p.seg_end[i]) s = p.seg_scale[i];
  return s;
}

// TPW feature tiles per warp: the activation fragments of a unit are loaded once and serve TPW tiles.
// XPF: the activation fragments (and their scales) of the units in flight are prefetched with the weights instead of
// being read just before their mma (same values, same mma order: bitwise the same result).
template <int NT, int TPW, bool XPF, int kPF = 3>
__global__ void __launch_bounds__(kW * 32) rows_fp4_kernel(const __grid_constant__ Fp4Rows p) {
  __shared__ float red[kW][TPW][NT][4][32];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, l = lane & 3;
  const int tile0 = blockIdx.x * TPW;
  const int units = p.K / 64;
  const int per = (units + kW - 1) / kW;
  const int u0 = warp * per, u1 = min(units, u0 + per);
  const uint8_t* wt[TPW];
  const uint8_t* ws[TPW];
#pragma unroll
  for (int i = 0; i < TPW; ++i) {
    wt[i] = p.w + (size_t)(tile0 + i) * units * 512 + lane * 16;
    ws[i] = p.wsf + (size_t)(tile0 + i) * units * 64 + (l == 1 ? g + 8 : g) * 4;
  }
  uint4 wq[kPF][TPW];
  uint32_t wsf[kPF][TPW];
#pragma unroll
  for (int f = 0; f < kPF; ++f)
#pragma unroll
    for (int i = 0; i < TPW; ++i)
      if (u0 + f < u1) {
        wq[f][i] = ldg_nc(wt[i] + (size_t)(u0 + f) * 512);
        wsf[f][i] = *reinterpret_cast<const uint32_t*>(ws[i] + (size_t)(u0 + f) * 64);
      }
  pdl_wait();
  const int kb = p.K / 2, ks = p.K / 16;
  const uint8_t* xr[NT];
#pragma unroll
  for (int j = 0; j < NT; ++j) xr[j] = p.xq + (size_t)min(j * 8 + g, p.R - 1) * kb + 4 * l;
  const uint8_t* sr = p.xsf + (size_t)min(l * 8 + g, p.R - 1) * ks;
  float acc[TPW][NT][4];
#pragma unroll
  for (int i = 0; i < TPW; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
  uint32_t xs[kPF], xb[kPF][NT][2];
  if constexpr (XPF) {
#pragma unroll
    for (int f = 0; f < kPF; ++f)
      if (u0 + f < u1) {
        xs[f] = *reinterpret_cast<const uint32_t*>(sr + (u0 + f) * 4);
#pragma unroll
        for (int j = 0; j < NT; ++j) {
          xb[f][j][0] = *reinterpret_cast<const uint32_t*>(xr[j] + (u0 + f) * 32);
          xb[f][j][1] = *reinterpret_cast<const uint32_t*>(xr[j] + (u0 + f) * 32 + 16);
        }
      }
  }
  for (int u = u0; u < u1; u += kPF) {
#pragma unroll
    for (int f = 0; f < kPF; ++f) {
      const int uu = u + f;
      if (uu < u1) {
        uint4 a[TPW];
        uint32_t sa[TPW];
#pragma unroll
        for (int i = 0; i < TPW; ++i) { a[i] = wq[f][i]; sa[i] = wsf[f][i]; }
        uint32_t sb, bx[NT][2];
        if constexpr (XPF) {
          sb = xs[f];
#pragma unroll
          for (int j = 0; j < NT; ++j) { bx[j][0] = xb[f][j][0]; bx[j][1] = xb[f][j][1]; }
        }
        if (uu + kPF < u1) {
#pragma unroll
          for (int i = 0; i < TPW; ++i) {
            wq[f][i] = ldg_nc(wt[i] + (size_t)(uu + kPF) * 512);
            wsf[f][i] = *reinterpret_cast<const uint32_t*>(ws[i] + (size_t)(uu + kPF) * 64);
          }
          if constexpr (XPF) {
            xs[f] = *reinterpret_cast<const uint32_t*>(sr + (uu + kPF) * 4);
#pragma unroll
            for (int j = 0; j < NT; ++j) {
              xb[f][j][0] = *reinterpret_cast<const uint32_t*>(xr[j] + (uu + kPF) * 32);
              xb[f][j][1] = *reinterpret_cast<const uint32_t*>(xr[j] + (uu + kPF) * 32 + 16);
            }
          }
        }
        if constexpr (!XPF) {
          sb = *reinterpret_cast<const uint32_t*>(sr + uu * 4);
#pragma unroll
          for (int j = 0; j < NT; ++j) {
            bx[j][0] = *reinterpret_cast<const uint32_t*>(xr[j] + uu * 32);
            bx[j][1] = *reinterpret_cast<const uint32_t*>(xr[j] + uu * 32 + 16);
          }
        }
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
          for (int i = 0; i < TPW; ++i) mma_fp4(acc[i][j], a[i], bx[j][0], bx[j][1], sa[i], sb, j);
      }
    }
  }
#pragma unroll
  for (int i = 0; i < TPW; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) red[warp][i][j][e][lane] = acc[i][j][e];
  __syncthreads();
  // warp i (< TPW) finishes tile i: partials summed in warp order
  if (warp >= TPW) return;
  const int i = warp;
  float out[NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      float s = red[0][i][j][e][lane];
#pragma unroll
      for (int w = 1; w < kW; ++w) s += red[w][i][j][e][lane];
      out[j][e] = s;
    }
  // D fragment: rows g (c0, c1) and g + 8 (c2, c3); columns (rows of x) j*8 + 2l, +1
  const int row0 = (tile0 + i) * 16 + g, row1 = row0 + 8;
  const float ws0 = wscale(p, row0), ws1 = wscale(p, row1);
#pragma unroll
  for (int j = 0; j < NT; ++j) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int r = j * 8 + 2 * l + e;
      if (r >= p.R) continue;
      const float gs = p.xgs[r];
      const float v0 = out[j][e] * ws0 * gs, v1 = out[j][2 + e] * ws1 * gs;
      if (p.epilogue == FRT_HY_EPI_F32) {
        float* y = reinterpret_cast<float*>(p.y) + (size_t)r * p.ldy;
        y[row0] = v0;
        y[row1] = v1;
      } else {
        __nv_bfloat16* y = reinterpret_cast<__nv_bfloat16*>(p.y) + (size_t)r * p.ldy;
        if (p.epilogue == FRT_HY_EPI_ADD) {
          y[row0] = __float2bfloat16_rn(bf2f(y[row0]) + round_bf16(v0));
          y[row1] = __float2bfloat16_rn(bf2f(y[row1]) + round_bf16(v1));
        } else {
          y[row0] = __float2bfloat16_rn(v0);
          y[row1] = __float2bfloat16_rn(v1);
        }
      }
    }
  }
}

__device__ __forceinline__ uint32_t e2m1x8(const float* v) {
  uint32_t out;
  asm volatile(
      "{\n.reg .b8 b0, b1, b2, b3;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
      "mov.b32 %0, {b0, b1, b2, b3};\n}"
      : "=r"(out)
      : "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]));
  return out;
}

__device__ __forceinline__ uint8_t e4m3_of(float f) {
  uint16_t r;
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(0.f), "f"(f));
  return (uint8_t)(r & 0xFF);
}

// one block per row: gs = amax / (448 * 6); block scale = e4m3(block_amax / 6 / gs); code = e2m1(x / (scale gs))
__global__ void __launch_bounds__(256) quant_rows_fp4_kernel(const __nv_bfloat16* __restrict__ x, int ldx, int K,
                                                             uint8_t* __restrict__ xq, uint8_t* __restrict__ xsf,
                                                             float* __restrict__ xgs) {
  __shared__ float red[8];
  pdl_wait();
  const int r = blockIdx.x;
  const __nv_bfloat16* row = x + (size_t)r * ldx;
  float mx = 0.f;
  for (int i = threadIdx.x * 8; i < K; i += 256 * 8) {
    const uint4 v = *reinterpret_cast<const uint4*>(row + i);
    const uint32_t* w = reinterpret_cast<const uint32_t*>(&v);
#pragma unroll
    for (int k = 0; k < 4; ++k) mx = fmaxf(mx, fmaxf(fabsf(bf16lo(w[k])), fabsf(bf16hi(w[k]))));
  }
  mx = warp_max(mx);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = mx;
  __syncthreads();
  mx = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) mx = fmaxf(mx, red[i]);
  const float gs = mx > 0.f ? mx / (448.f * 6.f) : 1.f;
  if (threadIdx.x == 0) xgs[r] = gs;
  for (int b = threadIdx.x; b < K / 16; b += 256) {
    float v[16];
    const uint4 v0 = *reinterpret_cast<const uint4*>(row + b * 16);
    const uint4 v1 = *reinterpret_cast<const uint4*>(row + b * 16 + 8);
    const uint32_t w[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    float bm = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      v[2 * k] = bf16lo(w[k]);
      v[2 * k + 1] = bf16hi(w[k]);
      bm = fmaxf(bm, fmaxf(fabsf(v[2 * k]), fabsf(v[2 * k + 1])));
    }
    const uint8_t sq = e4m3_of(bm / 6.f / gs);
    const float sd = e4m3_to_f32(sq) * gs;
    const float inv = sd > 0.f ? 1.f / sd : 0.f;
#pragma unroll
    for (int k = 0; k < 16; ++k) v[k] *= inv;
    *reinterpret_cast<uint2*>(xq + (size_t)r * (K / 2) + b * 8) = make_uint2(e2m1x8(v), e2m1x8(v + 8));
    xsf[(size_t)r * (K / 16) + b] = sq;
  }
}

// Static global (a checkpoint's calibrated input_scale, device scalar): one thread per 16-element block, no reduction
__global__ void __launch_bounds__(256) quant_rows_fp4_static_kernel(const __nv_bfloat16* __restrict__ x, int ldx, int R,
                                                                    int K, const float* __restrict__ gsp,
                                                                    uint8_t* __restrict__ xq, uint8_t* __restrict__ xsf,
                                                                    float* __restrict__ xgs) {
  pdl_wait();
  const float gs = *gsp;
  const int nb = K / 16;
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= R * nb) return;
  const int r = i / nb, b = i - r * nb;
  if (b == 0) xgs[r] = gs;
  const __nv_bfloat16* row = x + (size_t)r * ldx + b * 16;
  const uint4 v0 = *reinterpret_cast<const uint4*>(row);
  const uint4 v1 = *reinterpret_cast<const uint4*>(row + 8);
  const uint32_t w[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
  float v[16], bm = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    v[2 * k] = bf16lo(w[k]);
    v[2 * k + 1] = bf16hi(w[k]);
    bm = fmaxf(bm, fmaxf(fabsf(v[2 * k]), fabsf(v[2 * k + 1])));
  }
  const uint8_t sq = e4m3_of(bm / 6.f / gs);
  const float sd = e4m3_to_f32(sq) * gs;
  const float inv = sd > 0.f ? 1.f / sd : 0.f;
#pragma unroll
  for (int k = 0; k < 16; ++k) v[k] *= inv;
  *reinterpret_cast<uint2*>(xq + (size_t)r * (K / 2) + b * 8) = make_uint2(e2m1x8(v), e2m1x8(v + 8));
  xsf[(size_t)r * nb + b] = sq;
}

// 16 BF16 values -> one NVFP4 block of quant_rows_fp4_static_kernel (static global gs): same arithmetic
__device__ __forceinline__ void quant_block_static(const uint32_t (&w)[8], float gs, uint8_t* xq, uint8_t* xsf) {
  float v[16], bm = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    v[2 * k] = bf16lo(w[k]);
    v[2 * k + 1] = bf16hi(w[k]);
    bm = fmaxf(bm, fmaxf(fabsf(v[2 * k]), fabsf(v[2 * k + 1])));
  }
  const uint8_t sq = e4m3_of(bm / 6.f / gs);
  const float sd = e4m3_to_f32(sq) * gs;
  const float inv = sd > 0.f ? 1.f / sd : 0.f;
#pragma unroll
  for (int k = 0; k < 16; ++k) v[k] *= inv;
  *reinterpret_cast<uint2*>(xq) = make_uint2(e2m1x8(v), e2m1x8(v + 8));
  *xsf = sq;
}

// frt_hy_rmsnorm (rmsnorm_kernel<20>'s values) + frt_hy_quant_rows_fp4_static of the normed rows, one block per row:
// the normed row goes to shared memory (and xn), then one thread per 16-element block quantizes it.
__global__ void __launch_bounds__(256) norm_quant_rows_fp4_static_kernel(
    const __nv_bfloat16* __restrict__ x, int ldx, int K, const __nv_bfloat16* __restrict__ nw, float eps, float offset,
    __nv_bfloat16* __restrict__ xn, int ldn, const float* __restrict__ gsp, uint8_t* __restrict__ xq,
    uint8_t* __restrict__ xsf, float* __restrict__ xgs) {
  constexpr int kPer = 20;
  __shared__ float red[8];
  __shared__ __align__(16) __nv_bfloat16 row[256 * kPer];
  const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  float wv[kPer];
#pragma unroll
  for (int i = 0; i < kPer; ++i) {
    const int c = threadIdx.x + i * 256;
    wv[i] = c < K ? offset + bf2f(nw[c]) : 0.f;
  }
  pdl_wait();
  float v[kPer], ss = 0.f;
#pragma unroll
  for (int i = 0; i < kPer; ++i) {
    const int c = threadIdx.x + i * 256;
    v[i] = c < K ? bf2f(x[(size_t)r * ldx + c]) : 0.f;
    ss += v[i] * v[i];
  }
  ss = warp_sum(ss);
  __syncthreads();
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  float b = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) b += red[i];
  const float inv = rsqrtf(b / K + eps);
#pragma unroll
  for (int i = 0; i < kPer; ++i) {
    const int c = threadIdx.x + i * 256;
    if (c < K) {
      const __nv_bfloat16 o = __float2bfloat16_rn(v[i] * inv * wv[i]);
      row[c] = o;
      xn[(size_t)r * ldn + c] = o;
    }
  }
  __syncthreads();
  const float gs = *gsp;
  if (threadIdx.x == 0) xgs[r] = gs;
  for (int bk = threadIdx.x; bk < K / 16; bk += 256) {
    const uint4 v0 = *reinterpret_cast<const uint4*>(row + bk * 16);
    const uint4 v1 = *reinterpret_cast<const uint4*>(row + bk * 16 + 8);
    const uint32_t w[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    quant_block_static(w, gs, xq + (size_t)r * (K / 2) + bk * 8, xsf + (size_t)r * (K / 16) + bk);
  }
}

// frt_hy_silu_mul_scaled (silu_mul_scale_kernel's values) + frt_hy_quant_rows_fp4_static, one thread per 16-element
// block of the activation (gu [R][2I] = [gate | up], pqs [I]).
__global__ void __launch_bounds__(256) silu_quant_rows_fp4_static_kernel(
    const __nv_bfloat16* __restrict__ gu, int ldg, const __nv_bfloat16* __restrict__ pqs, int R, int I,
    const float* __restrict__ gsp, uint8_t* __restrict__ xq, uint8_t* __restrict__ xsf, float* __restrict__ xgs) {
  pdl_wait();
  const float gs = *gsp;
  const int nb = I / 16;
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= R * nb) return;
  const int r = i / nb, bk = i - r * nb;
  if (bk == 0) xgs[r] = gs;
  uint32_t w[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int c = bk * 16 + 2 * k;
    const __nv_bfloat162 g = *reinterpret_cast<const __nv_bfloat162*>(gu + (size_t)r * ldg + c);
    const __nv_bfloat162 u = *reinterpret_cast<const __nv_bfloat162*>(gu + (size_t)r * ldg + I + c);
    const __nv_bfloat162 sc = *reinterpret_cast<const __nv_bfloat162*>(pqs + c);
    const float g0 = __low2float(g), g1 = __high2float(g);
    const float s0 = round_bf16(g0 / (1.f + expf(-g0))), s1 = round_bf16(g1 / (1.f + expf(-g1)));
    const float m0 = round_bf16(s0 * __low2float(u)), m1 = round_bf16(s1 * __high2float(u));
    const __nv_bfloat162 a = __floats2bfloat162_rn(m0 * __low2float(sc), m1 * __high2float(sc));
    w[k] = *reinterpret_cast<const uint32_t*>(&a);
  }
  quant_block_static(w, gs, xq + (size_t)r * (I / 2) + bk * 8, xsf + (size_t)r * nb + bk);
}

// One thread per (tile, unit, lane): the lane's 16 bytes of the unit (A fragment order).
__global__ void repack_fp4_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int N, int K) {
  const int units = K / 64;
  const long total = (long)(N / 16) * units * 32;
  for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < total; i += (long)gridDim.x * blockDim.x) {
    const int lane = i & 31;
    const long tu = i >> 5;
    const int u = tu % units;
    const long tile = tu / units;
    const int g = lane >> 2, t = lane & 3;
    const uint8_t* a0 = src + (size_t)(tile * 16 + g) * (K / 2) + (size_t)u * 32;
    const uint8_t* a1 = a0 + (size_t)8 * (K / 2);
    uint8_t out[16];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      out[j] = a0[4 * t + j];
      out[4 + j] = a1[4 * t + j];
      out[8 + j] = a0[16 + 4 * t + j];
      out[12 + j] = a1[16 + 4 * t + j];
    }
    uint4 val;
    memcpy(&val, out, 16);
    reinterpret_cast<uint4*>(dst)[i] = val;
  }
}

// scales [N, K/16] (linear) -> per (tile, unit) 64 bytes [row 0..15][4 blocks]
__global__ void repack_fp4_sf_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int N, int K) {
  const int units = K / 64;
  const long total = (long)(N / 16) * units * 64;
  for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < total; i += (long)gridDim.x * blockDim.x) {
    const int b = i & 3, row = (i >> 2) & 15;
    const long tu = i >> 6;
    const int u = tu % units;
    const long tile = tu / units;
    dst[i] = src[(size_t)(tile * 16 + row) * (K / 16) + u * 4 + b];
  }
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

extern "C" int frt_hy_repack_fp4(const void* w, const void* sf, void* units, void* units_sf, int N, int K,
                                 cudaStream_t s) {
  if (N % 16 || K % 64) return 1;
  repack_fp4_kernel<<<2048, 256, 0, s>>>((const uint8_t*)w, (uint8_t*)units, N, K);
  repack_fp4_sf_kernel<<<1024, 256, 0, s>>>((const uint8_t*)sf, (uint8_t*)units_sf, N, K);
  return cudaGetLastError() == cudaSuccess ? 0 : 5;
}

extern "C" int frt_hy_quant_rows_fp4(const void* x, int ldx, int R, int K, void* xq, void* xsf, float* xgs,
                                     cudaStream_t s, int pdl) {
  if (K % 16 || ldx % 8 || R < 1) return 1;
  return rc_of(launch_k(quant_rows_fp4_kernel, dim3(R), dim3(256), 0, s, pdl, (const __nv_bfloat16*)x, ldx, K,
                        (uint8_t*)xq, (uint8_t*)xsf, xgs));
}

extern "C" int frt_hy_quant_rows_fp4_static(const void* x, int ldx, int R, int K, const float* gs, void* xq, void* xsf,
                                            float* xgs, cudaStream_t s, int pdl) {
  if (K % 16 || ldx % 8 || R < 1 || !gs) return 1;
  const int n = R * (K / 16);
  return rc_of(launch_k(quant_rows_fp4_static_kernel, dim3((n + 255) / 256), dim3(256), 0, s, pdl,
                        (const __nv_bfloat16*)x, ldx, R, K, gs, (uint8_t*)xq, (uint8_t*)xsf, xgs));
}

extern "C" int frt_hy_norm_quant_rows_fp4_static(const void* x, int ldx, int R, int K, const void* norm_w, float eps,
                                                 float offset, void* xn, int ldn, const float* gs, void* xq, void* xsf,
                                                 float* xgs, cudaStream_t s, int pdl) {
  if (R < 1 || R > 16 || K % 16 || K > 256 * 20 || ldx % 8) return 1;
  return rc_of(launch_k(norm_quant_rows_fp4_static_kernel, dim3(R), dim3(256), 0, s, pdl, (const __nv_bfloat16*)x, ldx, K,
                        (const __nv_bfloat16*)norm_w, eps, offset, (__nv_bfloat16*)xn, ldn, gs, (uint8_t*)xq,
                        (uint8_t*)xsf, xgs));
}

extern "C" int frt_hy_silu_quant_rows_fp4_static(const void* gu, int ldg, const void* pqs, int R, int I, const float* gs,
                                                 void* xq, void* xsf, float* xgs, cudaStream_t s, int pdl) {
  if (R < 1 || R > 16 || I % 16 || ldg % 2) return 1;
  const int n = R * (I / 16);
  return rc_of(launch_k(silu_quant_rows_fp4_static_kernel, dim3((n + 255) / 256), dim3(256), 0, s, pdl,
                        (const __nv_bfloat16*)gu, ldg, (const __nv_bfloat16*)pqs, R, I, gs, (uint8_t*)xq, (uint8_t*)xsf,
                        xgs));
}

// activation fragments prefetched with the weights (rows_fp4_kernel XPF)
static int g_fp4_xpf = getenv("FRT_HY_FP4_XPF") ? atoi(getenv("FRT_HY_FP4_XPF")) : 1;
extern "C" void frt_hy_set_fp4_xpf(int on) { g_fp4_xpf = on; }
static int g_fp4_pf = getenv("FRT_HY_FP4_PF") ? atoi(getenv("FRT_HY_FP4_PF")) : 3;
extern "C" void frt_hy_set_fp4_pf(int pf) { g_fp4_pf = pf; }

extern "C" int frt_hy_rows_fp4(const frt_hy_rows_fp4_args* a, cudaStream_t s) {
  if (a->R < 1 || a->R > 16 || a->N % 16 || a->K % 64) return 1;
  Fp4Rows p{(const uint8_t*)a->units, (const uint8_t*)a->units_sf, (const uint8_t*)a->xq, (const uint8_t*)a->xsf,
            a->xgs, a->R, a->N, a->K, a->y, a->ldy, a->epilogue, {}, {}, (const float*)a->row_scale};
  for (int i = 0; i < 4; ++i) { p.seg_end[i] = a->seg_end[i]; p.seg_scale[i] = a->seg_scale[i]; }
  const int tiles = a->N / 16;
  // tiles per warp: 4 when two n-tiles of activations are shared (R > 8: 2x faster than 1 on Ora's MLP shapes), else 1
  const int tpw = (a->R > 8 && tiles % 4 == 0) ? 4 : 1;
  const int tpw_env = getenv("FRT_HY_FP4_TPW") ? atoi(getenv("FRT_HY_FP4_TPW")) : 0;
  const int t = (tpw_env && tiles % tpw_env == 0) ? tpw_env : tpw;
  const dim3 grid(tiles / t);
  const bool two = a->R > 8;
#define FRT_FP4_PF(NT, T, PF) launch_k(rows_fp4_kernel<NT, T, true, PF>, grid, dim3(kW * 32), 0, s, a->pdl, p)
#define FRT_FP4_GO(NT, T)                                                                                   \
  return rc_of(!g_fp4_xpf ? launch_k(rows_fp4_kernel<NT, T, false>, grid, dim3(kW * 32), 0, s, a->pdl, p) \
               : g_fp4_pf == 8 ? FRT_FP4_PF(NT, T, 8) : g_fp4_pf == 6 ? FRT_FP4_PF(NT, T, 6)                 \
               : g_fp4_pf == 4 ? FRT_FP4_PF(NT, T, 4) : FRT_FP4_PF(NT, T, 3));
  if (two) { if (t == 4) FRT_FP4_GO(2, 4) if (t == 2) FRT_FP4_GO(2, 2) FRT_FP4_GO(2, 1) }
  if (t == 4) FRT_FP4_GO(1, 4) if (t == 2) FRT_FP4_GO(1, 2) FRT_FP4_GO(1, 1)
#undef FRT_FP4_GO
#undef FRT_FP4_PF
}
