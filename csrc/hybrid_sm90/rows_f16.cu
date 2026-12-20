// SPDX-License-Identifier: Apache-2.0
//
// Rows GEMM for FP8 weights through the FP16 tensor-core format (SM 9.0): frt_hy_rows_gemm and frt_hy_rows_gemm_norm
// (csrc/hybrid_sm120/rows_gemm.cu, rows_gemm_n.cu: R <= 16 rows, weight-only, BF16 activations, FP32 accumulation)
// with the E4M3 codes turned into FP16 instead of BF16.
//
// The rows GEMM streams the weights once and is bound by the instructions that dequantize them: E4M3 -> BF16 is seven
// instructions per two codes, and on an H100 FP8 weights pass at 2.1 TB/s where DRAM gives 3.2. SM 8.9 and later have
// cvt.rn.f16x2.e4m3x2: two codes -> two FP16 values in one instruction, exactly (every E4M3 value is an FP16 value).
// The activations then have to be FP16 too. A BF16 value is an FP16 value when its magnitude lies in
// [2^-17, 65504] (or is zero): then the products are the same real numbers, FP32 holds each exactly and the tensor
// cores add them in the same order -- the library kernels' bits. Outside that range the activation is rounded to
// FP16 (below 2^-17: to a multiple of 2^-24) or saturates at 65504.
//
// Everything else is the library kernels', line for line: the same tiles per block, K ranges per warp, k
// permutation, merge order, K split, epilogue.
#include <algorithm>
#include <cstdlib>

#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/hybrid_sm120.h"
#include "hybrid_sm120/launch.cuh"
#include "hybrid_sm90/hybrid_sm90.h"

namespace frt_hybrid {
namespace {

constexpr int kWarps = 8;
constexpr int kThreads = kWarps * 32;
constexpr int kElems = 128;                 // FP8: elements of a row per 128-byte chunk
constexpr int kLaneElems = kElems / 4;
constexpr int kXloads = kLaneElems / 8;     // 16-byte activation loads per n-tile per chunk
constexpr int kPer = 20;                    // the norm in front: K <= 5120

struct Out {
  void* y;
  int ldy;
  int epilogue;
  int seg_end[4];
  float seg_scale[4];
  const float* row_scale;  // optional FP32 [N]
};

struct Params {
  const uint8_t* w;
  const __nv_bfloat16* x;
  int ldx;
  int N, K, R;
  Out out;
  const uint8_t* pf;
  long long pf_bytes;
  const uint8_t* pf2;
  long long pf2_bytes;
  int kb;
  float* ws;
  int* cnt;
  const __nv_bfloat16* nw;   // the norm in front: its weight
  float eps, offset;
};

__device__ __forceinline__ float seg_scale_of(const Out& p, int row) {
  if (p.row_scale) return p.row_scale[row];
  float s = p.seg_scale[3];
#pragma unroll
  for (int i = 2; i >= 0; --i)
    if (row < p.seg_end[i]) s = p.seg_scale[i];
  return s;
}

__device__ __forceinline__ void store_out(const Out& p, int n, int row, float v) {
  v *= seg_scale_of(p, row);
  if (p.epilogue == FRT_HY_EPI_F32) {
    reinterpret_cast<float*>(p.y)[(size_t)n * p.ldy + row] = v;
  } else if (p.epilogue == FRT_HY_EPI_BF16) {
    reinterpret_cast<__nv_bfloat16*>(p.y)[(size_t)n * p.ldy + row] = __float2bfloat16_rn(v);
  } else {  // residual add in place: y = bf16(y + bf16(v))
    __nv_bfloat16* y = reinterpret_cast<__nv_bfloat16*>(p.y) + (size_t)n * p.ldy + row;
    *y = __float2bfloat16_rn(__bfloat162float(*y) + round_bf16(v));
  }
}

#ifndef FRT_HY_PF_LAST
#define FRT_HY_PF_LAST 256
#endif
__device__ __forceinline__ void prefetch_share(const uint8_t* base, long long bytes) {
  if (!base || bytes <= 0) return;
  const int nblk = (int)(gridDim.x * gridDim.y), bid = (int)(blockIdx.y * gridDim.x + blockIdx.x);
  const int nb = FRT_HY_PF_LAST > 0 ? min(nblk, FRT_HY_PF_LAST) : nblk;
  const int b = bid - (nblk - nb);
  if (b < 0) return;
  const long long per = ((bytes + nb - 1) / nb + 127) & ~127LL;
  const long long lo = (long long)b * per, hi = min(bytes, lo + per);
  for (long long o = lo + (long long)threadIdx.x * 128; o < hi; o += (long long)blockDim.x * 128)
    asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(base + o));
}

// position of element k of a normalized row in shared memory: 16 bytes of padding per 64 elements, so the 4 lanes
// of a quad (32 elements apart) hit different banks
__host__ __device__ __forceinline__ int xs_pos(int k) { return k + (k >> 6) * 8; }

constexpr int kNormSmem = 4 * (kThreads * kPer + (kThreads * kPer >> 6) * 8) * 2;   // 4 normalized rows of K 5120

// two E4M3 codes (the low 16 bits of `two`) -> two FP16 values, exactly; the first code in the low half
__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint32_t two) {
  uint32_t r;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"((uint16_t)two));
  return r;
}

// two BF16 values (one word) -> two FP16 values: exact for magnitudes in [2^-17, 65504] and zero, else rounded to
// nearest / saturated
__device__ __forceinline__ uint32_t bf16x2_to_f16x2(uint32_t w) {
  uint32_t r;
  asm("cvt.rn.satfinite.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(bf16hi(w)), "f"(bf16lo(w)));
  return r;
}

__device__ __forceinline__ void mma_f16_16816(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// k-steps 2j, 2j+1 of a chunk: A fragments from the lane's 32 bytes of rows g (wa) and g+8 (wb), as
// rows_gemm.cu decode<FP8>
__device__ __forceinline__ void decode(const uint4 (&wa)[2], const uint4 (&wb)[2], int j, uint32_t a[2][4]) {
  const uint32_t* A = reinterpret_cast<const uint32_t*>(wa);
  const uint32_t* B = reinterpret_cast<const uint32_t*>(wb);
#pragma unroll
  for (int t = 0; t < 2; ++t) {
    const uint32_t qa = A[2 * j + t], qb = B[2 * j + t];
    a[t][0] = e4m3x2_to_f16x2(qa); a[t][1] = e4m3x2_to_f16x2(qb);
    a[t][2] = e4m3x2_to_f16x2(qa >> 16); a[t][3] = e4m3x2_to_f16x2(qb >> 16);
  }
}

// rows_gemm.cu rows_gemm_kernel<FRT_HY_FP8, NT, TPB, XP>
template <int NT, int TPB, bool XP>
__global__ void __launch_bounds__(kThreads) rows_f16_kernel(const __grid_constant__ Params p) {
  constexpr int KSPLIT = kWarps / TPB;
  __shared__ float red[kWarps][NT * 4 * 32];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, l = lane & 3;
  const int tiles = p.N / 16;
  const int tile = min(blockIdx.x * TPB + warp % TPB, tiles - 1);
  const int ks = warp / TPB;
  const size_t rowbytes = (size_t)p.K;
  const int chunks = (int)(rowbytes / 128);
  const int bper = chunks / p.kb, bextra = chunks % p.kb, by = blockIdx.y;
  const int bc0 = by * bper + min(by, bextra), bnc = bper + (by < bextra ? 1 : 0);   // this block's chunks
  const int per = bnc / KSPLIT, extra = bnc % KSPLIT;
  const int c0 = bc0 + ks * per + min(ks, extra), nc = per + (ks < extra ? 1 : 0);
  const int r0 = tile * 16 + g;
  const uint8_t* pa = p.w + (size_t)r0 * rowbytes + (size_t)c0 * 128 + 32 * l;
  const uint8_t* pb = pa + 8 * rowbytes;
  uint4 wa[2], wb[2];
  auto load_w = [&](int c, uint4 (&qa)[2], uint4 (&qb)[2]) {
    const size_t o = (size_t)c * 128;
    qa[0] = ldg_stream(pa + o); qa[1] = ldg_stream(pa + o + 16);
    qb[0] = ldg_stream(pb + o); qb[1] = ldg_stream(pb + o + 16);
  };
  if (nc > 0) load_w(0, wa, wb);  // static data only: before the wait
  pdl_wait();
  const __nv_bfloat16* xr[NT];
#pragma unroll
  for (int n = 0; n < NT; ++n) xr[n] = p.x + (size_t)min(n * 8 + g, p.R - 1) * p.ldx + (size_t)c0 * kElems + kLaneElems * l;
  float c[NT][4];
#pragma unroll
  for (int n = 0; n < NT; ++n) c[n][0] = c[n][1] = c[n][2] = c[n][3] = 0.f;
  auto load_x = [&](int n, int cc, int j) {     // 8 activations of the chunk as FP16
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(xr[n] + (size_t)cc * kElems + 8 * j));
    return make_uint4(bf16x2_to_f16x2(v.x), bf16x2_to_f16x2(v.y), bf16x2_to_f16x2(v.z), bf16x2_to_f16x2(v.w));
  };
  uint4 xn[NT][kXloads];
  if constexpr (XP) {
    if (nc > 0) {
#pragma unroll
      for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int j = 0; j < kXloads; ++j) xn[n][j] = load_x(n, 0, j);
    }
  }
  for (int cc = 0; cc < nc; ++cc) {
    uint4 xv[NT][kXloads];
    if constexpr (XP) {
#pragma unroll
      for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int j = 0; j < kXloads; ++j) xv[n][j] = xn[n][j];
    } else {
#pragma unroll
      for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int j = 0; j < kXloads; ++j) xv[n][j] = load_x(n, cc, j);
    }
    uint4 na[2], nb[2];
    if (cc + 1 < nc) {
      load_w(cc + 1, na, nb);
      if constexpr (XP) {
#pragma unroll
        for (int n = 0; n < NT; ++n)
#pragma unroll
          for (int j = 0; j < kXloads; ++j) xn[n][j] = load_x(n, cc + 1, j);
      }
    }
#pragma unroll
    for (int j = 0; j < kXloads; ++j) {
      uint32_t a[2][4];
      decode(wa, wb, j, a);
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        mma_f16_16816(c[n], a[0], xv[n][j].x, xv[n][j].y);
        mma_f16_16816(c[n], a[1], xv[n][j].z, xv[n][j].w);
      }
    }
    wa[0] = na[0]; wa[1] = na[1]; wb[0] = nb[0]; wb[1] = nb[1];
  }
  prefetch_share(p.pf, p.pf_bytes);
  prefetch_share(p.pf2, p.pf2_bytes);
#pragma unroll
  for (int n = 0; n < NT; ++n)
#pragma unroll
    for (int e = 0; e < 4; ++e) red[warp][(n * 4 + e) * 32 + lane] = c[n][e];
  __syncthreads();
  constexpr int kSlab = TPB * NT * 128;   // a block's sums
  if (p.kb > 1) {
    __shared__ int last;
    float* mine = p.ws + ((size_t)blockIdx.y * gridDim.x + blockIdx.x) * kSlab;
    for (int idx = threadIdx.x; idx < kSlab; idx += kThreads) {
      const int t = idx / (NT * 128), rest = idx % (NT * 128);
      float v = 0.f;
#pragma unroll
      for (int k = 0; k < KSPLIT; ++k) v += red[k * TPB + t][rest];
      mine[idx] = v;
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(&p.cnt[blockIdx.x], 1) == p.kb - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
  }
  for (int idx = threadIdx.x; idx < kSlab; idx += kThreads) {
    const int t = idx / (NT * 128), rest = idx % (NT * 128);
    float v = 0.f;
    if (p.kb > 1) {
      for (int b = 0; b < p.kb; ++b) v += __ldcg(p.ws + ((size_t)b * gridDim.x + blockIdx.x) * kSlab + idx);
    } else {
#pragma unroll
      for (int k = 0; k < KSPLIT; ++k) v += red[k * TPB + t][rest];
    }
    const int n = rest / 128, e = (rest / 32) & 3, ln = rest & 31;
    const int gg = ln >> 2, ll = ln & 3;
    const int tl = blockIdx.x * TPB + t;
    if (tl >= tiles) continue;
    const int row = tl * 16 + gg + (e >= 2 ? 8 : 0);
    const int tk = n * 8 + 2 * ll + (e & 1);
    if (tk < p.R) store_out(p.out, tk, row, v);
  }
  if (p.kb > 1 && threadIdx.x == 0) p.cnt[blockIdx.x] = 0;
}

// rows_gemm_n.cu rows_gemm_norm_kernel<FRT_HY_FP8, TPB>: the normalized activations are kept in shared memory as
// FP16 (the BF16 value the norm kernel writes, converted once)
template <int TPB>
__global__ void __launch_bounds__(kThreads, 4) rows_f16_norm_kernel(const __grid_constant__ Params p) {
  constexpr int KSPLIT = kWarps / TPB;
  __shared__ float red[kWarps][4 * 32];
  extern __shared__ __align__(16) uint16_t xs[];   // [R][xs_pos(K)] FP16
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, l = lane & 3;
  const int tiles = p.N / 16;
  const int tile = min(blockIdx.x * TPB + warp % TPB, tiles - 1);
  const int ks = warp / TPB;
  const size_t rowbytes = (size_t)p.K;
  const int chunks = (int)(rowbytes / 128);
  const int per = chunks / KSPLIT, extra = chunks % KSPLIT;
  const int c0 = ks * per + min(ks, extra), nc = per + (ks < extra ? 1 : 0);
  const int r0 = tile * 16 + g;
  const uint8_t* pa = p.w + (size_t)r0 * rowbytes + (size_t)c0 * 128 + 32 * l;
  const uint8_t* pb = pa + 8 * rowbytes;
  uint4 wa[2], wb[2];
  auto load_w = [&](int c, uint4 (&qa)[2], uint4 (&qb)[2]) {
    const size_t o = (size_t)c * 128;
    qa[0] = ldg_stream(pa + o); qa[1] = ldg_stream(pa + o + 16);
    qb[0] = ldg_stream(pb + o); qb[1] = ldg_stream(pb + o + 16);
  };
  if (nc > 0) load_w(0, wa, wb);  // static data only: before the wait
  pdl_wait();
  const int xrow = xs_pos(p.K);
  {  // rmsnorm_kernel<20> (rows_ops.cu), as rows_gemm_n.cu
    float* rn = &red[0][0];
    for (int r = 0; r < p.R; ++r) {
      const __nv_bfloat16* xg = p.x + (size_t)r * p.ldx;
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < kPer; ++i) {
        const int c = threadIdx.x + i * 256;
        const float v = c < p.K ? bf2f(xg[c]) : 0.f;
        ss += v * v;
      }
      ss = warp_sum(ss);
      __syncthreads();
      if (lane == 0) rn[warp] = ss;
      __syncthreads();
      float b = 0.f;
#pragma unroll
      for (int i = 0; i < kWarps; ++i) b += rn[i];
      const float inv = rsqrtf(b / p.K + p.eps);
#pragma unroll
      for (int i = 0; i < kPer; ++i) {
        const int c = threadIdx.x + i * 256;
        if (c < p.K) {
          const float wv = p.offset + bf2f(p.nw[c]);
          const float out = round_bf16(bf2f(xg[c]) * inv * wv);          // the norm's BF16 output
          uint16_t h;
          asm("cvt.rn.satfinite.f16.f32 %0, %1;" : "=h"(h) : "f"(out));
          xs[(size_t)r * xrow + xs_pos(c)] = h;
        }
      }
    }
    __syncthreads();
  }
  const uint16_t* xr = xs + (size_t)min(g, p.R - 1) * xrow;
  const int kl = c0 * kElems + kLaneElems * l;
  float c[4] = {0.f, 0.f, 0.f, 0.f};
  for (int cc = 0; cc < nc; ++cc) {
    uint4 xv[kXloads];
    const uint16_t* xc = xr + xs_pos(kl + cc * kElems);
#pragma unroll
    for (int j = 0; j < kXloads; ++j) xv[j] = *reinterpret_cast<const uint4*>(xc + 8 * j);
    uint4 na[2], nb[2];
    if (cc + 1 < nc) load_w(cc + 1, na, nb);
#pragma unroll
    for (int j = 0; j < kXloads; ++j) {
      uint32_t a[2][4];
      decode(wa, wb, j, a);
      mma_f16_16816(c, a[0], xv[j].x, xv[j].y);
      mma_f16_16816(c, a[1], xv[j].z, xv[j].w);
    }
    wa[0] = na[0]; wa[1] = na[1]; wb[0] = nb[0]; wb[1] = nb[1];
  }
#pragma unroll
  for (int e = 0; e < 4; ++e) red[warp][e * 32 + lane] = c[e];
  __syncthreads();
  for (int idx = threadIdx.x; idx < TPB * 128; idx += kThreads) {
    const int t = idx / 128, rest = idx % 128;
    float v = 0.f;
#pragma unroll
    for (int k = 0; k < KSPLIT; ++k) v += red[k * TPB + t][rest];
    const int e = (rest / 32) & 3, ln = rest & 31;
    const int gg = ln >> 2, ll = ln & 3;
    const int tl = blockIdx.x * TPB + t;
    if (tl >= tiles) continue;
    const int row = tl * 16 + gg + (e >= 2 ? 8 : 0);
    const int tk = 2 * ll + (e & 1);
    if (tk < p.R) store_out(p.out, tk, row, v);
  }
}

// rows_gu.cu's persistent form for an FP8 gate | up weight: act[r][c] = bf16(bf16(bf16(silu(g)) * u) * pqs[c]) with
// g, u the rows GEMM's BF16 outputs of gate row c and up row I + c. gridDim.x blocks walk units of 8 channels (one
// mma tile = gate rows c .. c + 7 as rows 0 .. 7 and up rows I + c .. as rows 8 .. 15, so the thread that finishes an
// output holds both g and u of its channel); 8 warps split the K chunks as the rows GEMM does at one tile per block,
// each warp runs its chunks in order with the next (unit, chunk)'s codes in flight, the partials meet in warp order.
// NORM: the RMSNorm in front (R <= 4), its output kept in shared memory as FP16.
struct GuParams {
  const uint8_t* w;          // [2I][K] E4M3: gate rows 0 .. I - 1, up rows I .. 2I - 1
  const float* rs;           // [2I] row scales
  const __nv_bfloat16* x;    // [R][ldx]
  int ldx;
  int R, I, K;
  const __nv_bfloat16* pqs;  // [I] or null
  __nv_bfloat16* act;        // [R][lda]
  int lda;
  const __nv_bfloat16* nw;
  float eps, offset;
};

template <bool NORM>
__global__ void __launch_bounds__(kThreads, 2) rows_f16_gu_kernel(const __grid_constant__ GuParams p) {
  __shared__ float red[2][kWarps][128];
  extern __shared__ __align__(16) uint16_t xs[];   // NORM: [R][xs_pos(K)] FP16
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, l = lane & 3;
  const size_t rowbytes = (size_t)p.K;
  const int chunks = (int)(rowbytes / 128);
  const int per = chunks / kWarps, extra = chunks % kWarps;
  const int c0 = warp * per + min(warp, extra), nc = per + (warp < extra ? 1 : 0);
  const int nunit = p.I / 8;
  auto load = [&](int un, int c, uint4 (&w)[2][2]) {   // [gate row | up row][16-byte half] of this lane's channel
    const uint8_t* pg = p.w + (size_t)(un * 8 + g) * rowbytes + (size_t)(c0 + c) * 128 + 32 * l;
    const uint8_t* pu = pg + (size_t)p.I * rowbytes;
    w[0][0] = ldg_stream(pg); w[0][1] = ldg_stream(pg + 16);
    w[1][0] = ldg_stream(pu); w[1][1] = ldg_stream(pu + 16);
  };
  int un = blockIdx.x;
  uint4 cur[2][2], nxt[2][2];
  if (un < nunit) load(un, 0, cur);                 // static data only: before the wait
  float wv[NORM ? kPer : 1];
  if constexpr (NORM) {
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
      const int c = threadIdx.x + i * 256;
      wv[i] = c < p.K ? p.offset + bf2f(p.nw[c]) : 0.f;
    }
  }
  pdl_wait();
  const int xrow = NORM ? xs_pos(p.K) : p.ldx;
  if constexpr (NORM) {   // out = bf16(x * rsqrt(mean(x^2) + eps) * (offset + w)), each block for itself
    float* rn = &red[0][0][0];
    for (int r = 0; r < p.R; ++r) {
      float v[kPer], ss = 0.f;
#pragma unroll
      for (int i = 0; i < kPer; ++i) {
        const int c = threadIdx.x + i * 256;
        v[i] = c < p.K ? bf2f(p.x[(size_t)r * p.ldx + c]) : 0.f;
        ss += v[i] * v[i];
      }
      ss = warp_sum(ss);
      __syncthreads();
      if (lane == 0) rn[warp] = ss;
      __syncthreads();
      float b = 0.f;
#pragma unroll
      for (int i = 0; i < kWarps; ++i) b += rn[i];
      const float inv = rsqrtf(b / p.K + p.eps);
#pragma unroll
      for (int i = 0; i < kPer; ++i) {
        const int c = threadIdx.x + i * 256;
        if (c < p.K) {
          uint16_t h;
          asm("cvt.rn.satfinite.f16.f32 %0, %1;" : "=h"(h) : "f"(round_bf16(v[i] * inv * wv[i])));
          xs[(size_t)r * xrow + xs_pos(c)] = h;
        }
      }
    }
    __syncthreads();
  }
  const int k0 = c0 * kElems + kLaneElems * l;      // this lane's first element (its 32 of a chunk sit in one 64-block)
  const size_t xrow_off = (size_t)min(g, p.R - 1) * xrow;
  for (int it = 0; un < nunit; ++it, un += gridDim.x) {
    const int nun = un + gridDim.x;
    float cc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int c = 0; c < nc; ++c) {
      if (c + 1 < nc) load(un, c + 1, nxt);
      else if (nun < nunit) load(nun, 0, nxt);
#pragma unroll
      for (int j = 0; j < kXloads; ++j) {
        uint4 xv;
        if constexpr (NORM) {
          xv = *reinterpret_cast<const uint4*>(xs + xrow_off + xs_pos(k0 + c * kElems) + 8 * j);
        } else {
          const uint4 v = __ldg(reinterpret_cast<const uint4*>(p.x + xrow_off + k0 + (size_t)c * kElems + 8 * j));
          xv = make_uint4(bf16x2_to_f16x2(v.x), bf16x2_to_f16x2(v.y), bf16x2_to_f16x2(v.z), bf16x2_to_f16x2(v.w));
        }
        uint32_t a[2][4];
        decode(cur[0], cur[1], j, a);
        mma_f16_16816(cc, a[0], xv.x, xv.y);
        mma_f16_16816(cc, a[1], xv.z, xv.w);
      }
      cur[0][0] = nxt[0][0]; cur[0][1] = nxt[0][1]; cur[1][0] = nxt[1][0]; cur[1][1] = nxt[1][1];
    }
    float* rb = &red[it & 1][0][0];
#pragma unroll
    for (int e = 0; e < 4; ++e) rb[warp * 128 + e * 32 + lane] = cc[e];
    __syncthreads();
    if (threadIdx.x < 64) {   // (e in {0, 1}, lane): gate at e, up at e + 2 -> channel un * 8 + gg, token 2 ll + e
      const int e = threadIdx.x >> 5, ln = threadIdx.x & 31;
      float vg = 0.f, vu = 0.f;
#pragma unroll
      for (int k = 0; k < kWarps; ++k) {
        vg += rb[k * 128 + e * 32 + ln];
        vu += rb[k * 128 + (e + 2) * 32 + ln];
      }
      const int ch = un * 8 + (ln >> 2), tk = 2 * (ln & 3) + e;
      if (tk < p.R) {
        const float gv = round_bf16(vg * p.rs[ch]), uv = round_bf16(vu * p.rs[p.I + ch]);
        const float sv = round_bf16(gv / (1.f + expf(-gv)));
        const float m = round_bf16(sv * uv);
        p.act[(size_t)tk * p.lda + ch] = __float2bfloat16_rn(p.pqs ? m * bf2f(p.pqs[ch]) : m);
      }
    }
    // the other red buffer is free again before it is written (two iterations on), by this barrier
  }
}

// blocks per SM of the gate | up kernel; env FRT_SM90_GU_PER_SM
static int g_gu_per_sm = getenv("FRT_SM90_GU_PER_SM") ? atoi(getenv("FRT_SM90_GU_PER_SM")) : 2;

static int g_rows_xp = getenv("FRT_HY_ROWS_XP") ? atoi(getenv("FRT_HY_ROWS_XP")) : 1;

template <int NT, int TPB>
cudaError_t launch(const Params& p, cudaStream_t stream, int pdl) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((p.N / 16 + TPB - 1) / TPB, p.kb);
  cfg.blockDim = dim3(kThreads);
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  return (g_rows_xp == 2 || (g_rows_xp == 1 && NT == 1)) ? cudaLaunchKernelEx(&cfg, rows_f16_kernel<NT, TPB, true>, p)
                                                         : cudaLaunchKernelEx(&cfg, rows_f16_kernel<NT, TPB, false>, p);
}

cudaError_t dispatch(const Params& p, int nt, int tpb, cudaStream_t s, int pdl) {
  if (nt == 1) {
    if (tpb == 1) return launch<1, 1>(p, s, pdl);
    if (tpb == 2) return launch<1, 2>(p, s, pdl);
    return launch<1, 4>(p, s, pdl);
  }
  if (tpb == 1) return launch<2, 1>(p, s, pdl);
  if (tpb == 2) return launch<2, 2>(p, s, pdl);
  return launch<2, 4>(p, s, pdl);
}

Params params(const frt_hy_rows_gemm_args* a) {
  Params p = {};
  p.w = static_cast<const uint8_t*>(a->w);
  p.x = static_cast<const __nv_bfloat16*>(a->x);
  p.ldx = a->ldx; p.N = a->N; p.K = a->K; p.R = a->R;
  p.out.y = a->y; p.out.ldy = a->ldy; p.out.epilogue = a->epilogue;
  for (int i = 0; i < 4; ++i) { p.out.seg_end[i] = a->seg_end[i]; p.out.seg_scale[i] = a->seg_scale[i]; }
  p.out.row_scale = static_cast<const float*>(a->row_scale);
  return p;
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

extern "C" int frt_hy_rows_f16(const frt_hy_rows_gemm_args* a, cudaStream_t stream) {
  if (a->format != FRT_HY_FP8) return 1;
  if (a->R < 1 || a->R > 16 || a->N % 16) return 1;
  if (a->K % kElems || a->ldx % 8) return 2;
  Params p = params(a);
  p.pf = static_cast<const uint8_t*>(a->pf); p.pf_bytes = a->pf_bytes;
  p.pf2 = static_cast<const uint8_t*>(a->pf2); p.pf2_bytes = a->pf2_bytes;
  // tiles per block and the K split: frt_hy_rows_gemm's rules (the same partial sums)
  int tpb = a->tpb == 1 || a->tpb == 2 || a->tpb == 4 ? a->tpb : 0;
  const int chunks = a->K / kElems, tiles = a->N / 16;
  const int nt = a->R > 8 ? 2 : 1;
  auto ws_ok = [&](int k, int t) {
    const long long need = (long long)k * ((tiles + t - 1) / t) * t * nt * 128;
    return a->ws && a->cnt && a->ws_floats >= need && (tiles + t - 1) / t <= (1 << 16) && chunks / k >= kWarps / t;
  };
  int kb = a->kb > 0 ? a->kb : 1;
  if (!tpb) {
    tpb = 1;
    if (a->kb == 0 && chunks >= 64 && tiles >= 256 && ws_ok(2, 4)) {
      tpb = 4;
      kb = 2;
    } else {
      for (int t : {4, 2})
        if (tiles / t >= 256 && chunks / (kWarps / t) >= 5) { tpb = t; break; }
    }
  }
  if (kb > 1 && !ws_ok(kb, tpb)) kb = 1;
  p.kb = kb;
  p.ws = a->ws;
  p.cnt = a->cnt;
  return rc_of(dispatch(p, nt, tpb, stream, a->pdl));
}

extern "C" int frt_hy_rows_f16_norm(const frt_hy_rows_gemm_args* a, const void* norm_w, float eps, float offset,
                                    cudaStream_t stream) {
  if (a->format != FRT_HY_FP8) return 1;
  if (a->R < 1 || a->R > 4 || a->N % 16 || a->K > kThreads * kPer) return 1;
  if (a->K % kElems || a->ldx % 8) return 2;
  Params p = params(a);
  p.kb = 1;
  p.nw = static_cast<const __nv_bfloat16*>(norm_w);
  p.eps = eps; p.offset = offset;
  int tpb = a->tpb == 1 || a->tpb == 2 || a->tpb == 4 ? a->tpb : 0;
  const int tiles = a->N / 16;
  if (!tpb) {
    const int chunks = a->K / kElems;
    tpb = 1;
    for (int t : {4, 2})
      if (tiles / t >= 256 && chunks / (kWarps / t) >= 5) { tpb = t; break; }
  }
  const size_t smem = (size_t)a->R * xs_pos(a->K) * 2;
  static bool attr = false;      // 4 rows of K 5120 pass the default 48 KB with the kernels' own arrays
  if (!attr) {
    for (auto e : {cudaFuncSetAttribute(rows_f16_norm_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, kNormSmem),
                   cudaFuncSetAttribute(rows_f16_norm_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, kNormSmem),
                   cudaFuncSetAttribute(rows_f16_norm_kernel<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, kNormSmem)})
      if (e != cudaSuccess) return 6;
    attr = true;
  }
  if (tpb == 1) return rc_of(launch_k(rows_f16_norm_kernel<1>, dim3(tiles), dim3(kThreads), smem, stream, a->pdl, p));
  if (tpb == 2)
    return rc_of(launch_k(rows_f16_norm_kernel<2>, dim3((tiles + 1) / 2), dim3(kThreads), smem, stream, a->pdl, p));
  return rc_of(launch_k(rows_f16_norm_kernel<4>, dim3((tiles + 3) / 4), dim3(kThreads), smem, stream, a->pdl, p));
}

// frt_hy_rows_gu / frt_hy_rows_gu_norm (hybrid_sm120.h) for an FP8 gate | up weight [2 I][K] with row scales [2 I],
// through FP16: the values of frt_hy_rows_f16 at one tile per block followed by frt_hy_silu_mul(_scaled).
// R <= 8 (with the norm: R <= 4, K <= 5120), I % 8 == 0, K % 128 == 0, K >= 1024, ldx % 8 == 0.
extern "C" int frt_hy_rows_f16_gu(const void* w, const float* row_scale, const void* x, int ldx, int R, int I, int K,
                                  const void* pqs, void* act, int lda, cudaStream_t s, int pdl) {
  if (R < 1 || R > 8 || I % 8 || K % kElems || K < kWarps * kElems || ldx % 8 || !row_scale) return 1;
  GuParams p{(const uint8_t*)w, row_scale, (const __nv_bfloat16*)x, ldx, R, I, K, (const __nv_bfloat16*)pqs,
             (__nv_bfloat16*)act, lda, nullptr, 0.f, 0.f};
  static int sms = 0;
  if (!sms) cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
  const int blocks = std::min(std::max(g_gu_per_sm, 1) * sms, I / 8);
  return rc_of(launch_k(rows_f16_gu_kernel<false>, dim3(blocks), dim3(kThreads), 0, s, pdl, p));
}

extern "C" int frt_hy_rows_f16_gu_norm(const void* w, const float* row_scale, const void* x, int ldx, int R, int I,
                                       int K, const void* pqs, void* act, int lda, const void* norm_w, float eps,
                                       float offset, cudaStream_t s, int pdl) {
  if (R < 1 || R > 4 || I % 8 || K % kElems || K < kWarps * kElems || K > kThreads * kPer || ldx % 8 || !row_scale)
    return 1;
  GuParams p{(const uint8_t*)w, row_scale, (const __nv_bfloat16*)x, ldx, R, I, K, (const __nv_bfloat16*)pqs,
             (__nv_bfloat16*)act, lda, (const __nv_bfloat16*)norm_w, eps, offset};
  static int sms = 0;
  if (!sms) cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
  const int blocks = std::min(std::max(g_gu_per_sm, 1) * sms, I / 8);
  const size_t smem = (size_t)R * xs_pos(K) * 2;
  static bool attr = false;
  if (!attr) {
    if (cudaFuncSetAttribute(rows_f16_gu_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kNormSmem) !=
        cudaSuccess)
      return 6;
    attr = true;
  }
  return rc_of(launch_k(rows_f16_gu_kernel<true>, dim3(blocks), dim3(kThreads), smem, s, pdl, p));
}
