// SPDX-License-Identifier: Apache-2.0
//
// Rows GEMM over a BF16 weight with the SwiGLU activation in front: y[R, N] = act[R, K] . W[N, K]^T for R <= 16 rows,
// act = bf16(bf16(silu(gate)) * up) of gu [R][2 K] = [gate | up], times a per-column scale (rounded once more) when
// one is given: the outputs are those of frt_hy_silu_mul (frt_hy_silu_mul_scaled) + frt_hy_rows_gemm with K in one
// block.
//
// The arithmetic after the activation is rows_gemm.cu's (same tiles per block, chunk ranges per warp, k order, warp
// order of the partial sums, epilogue). The activation is made chunk by chunk under the weights' streaming, so the
// GEMM waits on gate|up directly and the launch between them is gone. Every block makes the columns it multiplies for
// itself; with few rows the MMA operand holds a token in only 4 of the warp's 32 lanes, so a warp first divides a
// chunk's M rows x 64 columns evenly over its lanes (M: the rows rounded up to 1, 2, 4 or 8) and hands them over
// through shared memory. A warp writes and reads only its own part of it, between warp syncs: no block barrier and no
// other block is involved.
#include "hybrid_sm110/fast_silu.cuh"
#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/hybrid_sm120.h"
#include "hybrid_sm120/launch.cuh"

namespace frt_hybrid {
namespace {

constexpr int kWarps = 8;
constexpr int kThreads = kWarps * 32;
constexpr int kElems = 64;   // columns of a chunk (128 bytes of a weight row)

struct Out {
  void* y;
  int ldy;
  int epilogue;
  int seg_end[4];
  float seg_scale[4];
  const float* row_scale;
};

struct Params {
  const uint8_t* w;
  const __nv_bfloat16* gu;
  int ldg;
  const __nv_bfloat16* scale;
  int N, K, R;
  Out out;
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
  } else {
    __nv_bfloat16* y = reinterpret_cast<__nv_bfloat16*>(p.y) + (size_t)n * p.ldy + row;
    *y = __float2bfloat16_rn(__bfloat162float(*y) + round_bf16(v));
  }
}

// a lane's share of a chunk: W words (2 columns each) of gate, up and scale
template <int W>
__device__ __forceinline__ void load_words(const __nv_bfloat16* p, uint32_t (&v)[W]) {
  if constexpr (W == 1) {
    v[0] = *reinterpret_cast<const uint32_t*>(p);
  } else if constexpr (W == 2) {
    const uint2 a = *reinterpret_cast<const uint2*>(p);
    v[0] = a.x; v[1] = a.y;
  } else {
#pragma unroll
    for (int i = 0; i < W / 4; ++i) {
      const uint4 a = *reinterpret_cast<const uint4*>(p + 8 * i);
      v[4 * i] = a.x; v[4 * i + 1] = a.y; v[4 * i + 2] = a.z; v[4 * i + 3] = a.w;
    }
  }
}
template <int W>
__device__ __forceinline__ void store_words(__nv_bfloat16* p, const uint32_t (&v)[W]) {
  if constexpr (W == 1) *reinterpret_cast<uint32_t*>(p) = v[0];
  else if constexpr (W == 2) *reinterpret_cast<uint2*>(p) = make_uint2(v[0], v[1]);
  else *reinterpret_cast<uint4*>(p) = make_uint4(v[0], v[1], v[2], v[3]);
}

template <int W, bool SCALE>
struct Raw {
  uint32_t g[W], u[W], s[SCALE ? W : 1];
};

// silu_bf16 = bf16(g / (1 + expf(-g))) for every BF16 g (fast_silu.cuh)
template <int W, bool SCALE>
__device__ __forceinline__ void activate(const Raw<W, SCALE>& r, uint32_t (&x)[W]) {
#pragma unroll
  for (int i = 0; i < W; ++i) {
    const float m0 = silu_bf16(bf16lo(r.g[i])) * bf16lo(r.u[i]), m1 = silu_bf16(bf16hi(r.g[i])) * bf16hi(r.u[i]);
    if constexpr (SCALE) x[i] = pack_bf16x2(round_bf16(m0) * bf16lo(r.s[i]), round_bf16(m1) * bf16hi(r.s[i]));
    else x[i] = pack_bf16x2(m0, m1);
  }
}

// M: rows of an 8-token tile that are made (1, 2, 4, 8); NT: token tiles (R > 8: 2, M 8)
template <int NT, int M, int TPB, bool SCALE>
__global__ void __launch_bounds__(kThreads, M < 8 ? 3 : NT == 1 ? 2 : 1) rows_gemm_silu_kernel(const __grid_constant__ Params p) {
  constexpr int KSPLIT = kWarps / TPB;
  constexpr int W = M;   // words a lane makes: M rows x 64 columns / 32 lanes / 2 columns a word
  __shared__ float red[kWarps][NT * 4 * 32];
  __shared__ __align__(16) __nv_bfloat16 xs[M < 8 ? kWarps : 1][M < 8 ? M : 1][kElems];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, l = lane & 3;
  const int tiles = p.N / 16;
  const int tile = min(blockIdx.x * TPB + warp % TPB, tiles - 1);
  const int ks = warp / TPB;
  const size_t rowbytes = (size_t)p.K * 2;
  const int chunks = p.K / kElems;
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
  if (nc > 0) load_w(0, wa, wb);   // static data only: before the wait
  pdl_wait();
  // lane (g, l) makes columns 16 l + 2 W (g / M) .. + 2 W of row g % M (M 8: its own operand)
  const int mrow = g % M, mcol = 16 * l + 2 * W * (g / M);
  const __nv_bfloat16* xg[NT];
#pragma unroll
  for (int n = 0; n < NT; ++n)
    xg[n] = p.gu + (size_t)min(n * 8 + mrow, p.R - 1) * p.ldg + (size_t)c0 * kElems + mcol;
  const __nv_bfloat16* sc = p.scale + (size_t)c0 * kElems + mcol;
  auto load_x = [&](int c, Raw<W, SCALE> (&r)[NT]) {
#pragma unroll
    for (int n = 0; n < NT; ++n) {
      load_words<W>(xg[n] + c * kElems, r[n].g);
      load_words<W>(xg[n] + p.K + c * kElems, r[n].u);
      if constexpr (SCALE) load_words<W>(sc + c * kElems, r[n].s);
    }
  };
  float c[NT][4];
#pragma unroll
  for (int n = 0; n < NT; ++n) c[n][0] = c[n][1] = c[n][2] = c[n][3] = 0.f;
  Raw<W, SCALE> xr[NT];
  if (nc > 0) load_x(0, xr);
  for (int cc = 0; cc < nc; ++cc) {
    uint4 na[2], nb[2];
    Raw<W, SCALE> xn[NT];
    if (cc + 1 < nc) {   // the next chunk's weights and activation inputs, one chunk ahead
      load_w(cc + 1, na, nb);
      load_x(cc + 1, xn);
    }
    uint32_t xv[NT][8];   // the lane's 16 columns of its tokens
#pragma unroll
    for (int n = 0; n < NT; ++n) {
      if constexpr (M == 8) {
        activate<W, SCALE>(xr[n], xv[n]);
      } else {
        uint32_t x[W];
        activate<W, SCALE>(xr[n], x);
        __syncwarp();   // every lane has read the chunk before
        store_words<W>(&xs[warp][mrow][mcol], x);
        __syncwarp();
        load_words<8>(&xs[warp][mrow][16 * l], xv[n]);
      }
    }
    const uint32_t* A = reinterpret_cast<const uint32_t*>(wa);
    const uint32_t* B = reinterpret_cast<const uint32_t*>(wb);
#pragma unroll
    for (int j = 0; j < 4; ++j) {   // rows_gemm.cu's k-steps: 4 columns a lane each
      const uint32_t a[4] = {A[2 * j], B[2 * j], A[2 * j + 1], B[2 * j + 1]};
#pragma unroll
      for (int n = 0; n < NT; ++n) mma_bf16_16816(c[n], a, xv[n][2 * j], xv[n][2 * j + 1]);
    }
    wa[0] = na[0]; wa[1] = na[1]; wb[0] = nb[0]; wb[1] = nb[1];
#pragma unroll
    for (int n = 0; n < NT; ++n) xr[n] = xn[n];
  }
#pragma unroll
  for (int n = 0; n < NT; ++n)
#pragma unroll
    for (int e = 0; e < 4; ++e) red[warp][(n * 4 + e) * 32 + lane] = c[n][e];
  __syncthreads();
  for (int idx = threadIdx.x; idx < TPB * NT * 128; idx += kThreads) {
    const int t = idx / (NT * 128), rest = idx % (NT * 128);
    float v = 0.f;
#pragma unroll
    for (int k = 0; k < KSPLIT; ++k) v += red[k * TPB + t][rest];
    const int n = rest / 128, e = (rest / 32) & 3, ln = rest & 31;
    const int gg = ln >> 2, ll = ln & 3;
    const int tl = blockIdx.x * TPB + t;
    if (tl >= tiles) continue;
    const int row = tl * 16 + gg + (e >= 2 ? 8 : 0);
    const int tk = n * 8 + 2 * ll + (e & 1);
    if (tk < p.R) store_out(p.out, tk, row, v);
  }
}

template <int NT, int M, int TPB>
cudaError_t launch(const Params& p, cudaStream_t s, int pdl) {
  const dim3 grid((p.N / 16 + TPB - 1) / TPB);
  return p.scale ? launch_k(rows_gemm_silu_kernel<NT, M, TPB, true>, grid, dim3(kThreads), 0, s, pdl, p)
                 : launch_k(rows_gemm_silu_kernel<NT, M, TPB, false>, grid, dim3(kThreads), 0, s, pdl, p);
}

template <int NT, int M>
cudaError_t dispatch(const Params& p, int tpb, cudaStream_t s, int pdl) {
  if (tpb == 1) return launch<NT, M, 1>(p, s, pdl);
  if (tpb == 2) return launch<NT, M, 2>(p, s, pdl);
  return launch<NT, M, 4>(p, s, pdl);
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

// a: frt_hy_rows_gemm's arguments of the product (format FRT_HY_BF16, kb 1), x = gu [R][ldx >= 2 K] = [gate | up];
// scale: BF16 [K] or null
extern "C" int frt_hy_rows_gemm_silu(const frt_hy_rows_gemm_args* a, const void* scale, cudaStream_t stream) {
  if (a->format != FRT_HY_BF16) return 4;
  if (a->kb != 1) return 5;   // K split across blocks adds other partial sums
  if (a->R < 1 || a->R > 16 || a->N < 16 || a->N % 16) return 1;
  if (a->K < kElems || a->K % kElems || a->ldx % 8 || a->ldx < 2 * a->K) return 2;
  if (((uintptr_t)a->x | (uintptr_t)scale | (uintptr_t)a->w) & 15) return 3;
  Params p = {};
  p.w = static_cast<const uint8_t*>(a->w);
  p.gu = static_cast<const __nv_bfloat16*>(a->x);
  p.ldg = a->ldx;
  p.scale = static_cast<const __nv_bfloat16*>(scale);
  p.N = a->N; p.K = a->K; p.R = a->R;
  p.out.y = a->y; p.out.ldy = a->ldy; p.out.epilogue = a->epilogue;
  for (int i = 0; i < 4; ++i) { p.out.seg_end[i] = a->seg_end[i]; p.out.seg_scale[i] = a->seg_scale[i]; }
  p.out.row_scale = static_cast<const float*>(a->row_scale);
  // tiles per block: frt_hy_rows_gemm's rule (the same partial sums)
  int tpb = a->tpb == 1 || a->tpb == 2 || a->tpb == 4 ? a->tpb : 0;
  if (!tpb) {
    const int chunks = a->K / kElems, tiles = a->N / 16;
    tpb = 1;
    for (int t : {4, 2})
      if (tiles / t >= 256 && chunks / (kWarps / t) >= 5) { tpb = t; break; }
  }
  cudaError_t e;
  if (p.R > 8) e = dispatch<2, 8>(p, tpb, stream, a->pdl);
  else if (p.R > 4) e = dispatch<1, 8>(p, tpb, stream, a->pdl);
  else if (p.R > 2) e = dispatch<1, 4>(p, tpb, stream, a->pdl);
  else if (p.R == 2) e = dispatch<1, 2>(p, tpb, stream, a->pdl);
  else e = dispatch<1, 1>(p, tpb, stream, a->pdl);
  return rc_of(e);
}
