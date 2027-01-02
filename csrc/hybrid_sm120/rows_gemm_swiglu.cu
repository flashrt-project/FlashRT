// SPDX-License-Identifier: Apache-2.0
//
// Rows GEMM of an MLP's fused gate|up weight in BF16 whose epilogue writes the activation: act[R, I] =
// bf16(bf16(silu(g)) * u) (times a per-column scale, rounded once more, when one is given) with [g | u] =
// x[R, K] . W[2 I, K]^T in BF16, R <= 16. The outputs are those of frt_hy_rows_gemm (K in one block) + frt_hy_silu_mul
// (frt_hy_silu_mul_scaled); with a norm weight, R <= 4 rows, those of frt_hy_rows_gemm_norm + the activation.
//
// The product of a 16-row tile depends on the tile and on the chunk ranges of the warps, not on which tiles share a
// block. A block of rows_gemm.cu holds TPB consecutive tiles; here it holds TPB / 2 tiles of the gate and the same
// tiles of the up half, so a column's gate and up meet in the block that made them: the activation is computed once
// (the down projection's kernel would make it in every block, rows_gemm_silu.cu), and neither [gate | up] nor a launch
// between the two products is left.
#include "hybrid_sm110/fast_silu.cuh"
#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/hybrid_sm120.h"
#include "hybrid_sm120/launch.cuh"

namespace frt_hybrid {
namespace {

constexpr int kWarps = 8;
constexpr int kThreads = kWarps * 32;
constexpr int kElems = 64;   // columns of a chunk (128 bytes of a weight row)
constexpr int kPer = 20;     // rmsnorm_kernel<20>: K <= 5120

struct Params {
  const uint8_t* w;
  const __nv_bfloat16* x;
  int ldx;
  int N, K, R;
  int seg_end[4];
  float seg_scale[4];
  const float* row_scale;
  const __nv_bfloat16* pqs;
  __nv_bfloat16* act;
  int lda;
  const __nv_bfloat16* nw;
  float eps, offset;
};

// shared-memory column of a normed row: 16 bytes of padding per 64 columns (rows_gemm_n.cu)
__host__ __device__ __forceinline__ int xs_pos(int k) { return k + (k >> 6) * 8; }

__device__ __forceinline__ float scale_of(const Params& p, int row) {
  if (p.row_scale) return p.row_scale[row];
  float s = p.seg_scale[3];
#pragma unroll
  for (int i = 2; i >= 0; --i)
    if (row < p.seg_end[i]) s = p.seg_scale[i];
  return s;
}

// NT: 8-token tiles; NORM (NT 1): x is the residual stream, each block norms its rows into shared memory first
template <int NT, int TPB, bool NORM>
__global__ void __launch_bounds__(kThreads, 3) rows_gemm_swiglu_kernel(const __grid_constant__ Params p) {
  constexpr int KSPLIT = kWarps / TPB, PAIRS = TPB / 2;
  __shared__ float red[kWarps][NT * 4 * 32];
  extern __shared__ __align__(16) __nv_bfloat16 xs[];   // NORM: [R][xs_pos(K)]
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, l = lane & 3;
  const int half = p.N / 32;   // tiles of the gate
  const int tt = warp % TPB, ks = warp / TPB;
  const int tile = min(blockIdx.x * PAIRS + tt % PAIRS, half - 1) + (tt >= PAIRS ? half : 0);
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
  const int xrow = xs_pos(p.K);
  if constexpr (NORM) {   // as rows_gemm_n.cu: rmsnorm_kernel<20>'s sums, the outputs from a second read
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
          xs[(size_t)r * xrow + xs_pos(c)] = __float2bfloat16_rn(bf2f(xg[c]) * inv * wv);
        }
      }
    }
    __syncthreads();
  }
  const int kl = c0 * kElems + 16 * l;
  const __nv_bfloat16* xr[NT];
#pragma unroll
  for (int n = 0; n < NT; ++n) xr[n] = p.x + (size_t)min(n * 8 + g, p.R - 1) * p.ldx + kl;
  auto load_x = [&](int c, uint4 (&v)[NT][2]) {
    if constexpr (NORM) {
      const __nv_bfloat16* a = xs + (size_t)min(g, p.R - 1) * xrow + xs_pos(kl + c * kElems);
      v[0][0] = *reinterpret_cast<const uint4*>(a);
      v[0][1] = *reinterpret_cast<const uint4*>(a + 8);
    } else {
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        v[n][0] = __ldg(reinterpret_cast<const uint4*>(xr[n] + (size_t)c * kElems));
        v[n][1] = __ldg(reinterpret_cast<const uint4*>(xr[n] + (size_t)c * kElems + 8));
      }
    }
  };
  float c[NT][4];
#pragma unroll
  for (int n = 0; n < NT; ++n) c[n][0] = c[n][1] = c[n][2] = c[n][3] = 0.f;
  constexpr bool AHEAD = NT == 1 && !NORM;   // the rows of the next chunk loaded with its weights (rows_gemm.cu's XP)
  uint4 xn[NT][2];
  if constexpr (AHEAD) {
    if (nc > 0) load_x(0, xn);
  }
  for (int cc = 0; cc < nc; ++cc) {
    uint4 xv[NT][2], na[2], nb[2];
    if constexpr (AHEAD) {
      xv[0][0] = xn[0][0]; xv[0][1] = xn[0][1];
    } else {
      load_x(cc, xv);
    }
    if (cc + 1 < nc) {
      load_w(cc + 1, na, nb);
      if constexpr (AHEAD) load_x(cc + 1, xn);
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const uint32_t a0[4] = {j ? wa[1].x : wa[0].x, j ? wb[1].x : wb[0].x, j ? wa[1].y : wa[0].y, j ? wb[1].y : wb[0].y};
      const uint32_t a1[4] = {j ? wa[1].z : wa[0].z, j ? wb[1].z : wb[0].z, j ? wa[1].w : wa[0].w, j ? wb[1].w : wb[0].w};
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        mma_bf16_16816(c[n], a0, xv[n][j].x, xv[n][j].y);
        mma_bf16_16816(c[n], a1, xv[n][j].z, xv[n][j].w);
      }
    }
    wa[0] = na[0]; wa[1] = na[1]; wb[0] = nb[0]; wb[1] = nb[1];
  }
#pragma unroll
  for (int n = 0; n < NT; ++n)
#pragma unroll
    for (int e = 0; e < 4; ++e) red[warp][(n * 4 + e) * 32 + lane] = c[n][e];
  __syncthreads();
  for (int idx = threadIdx.x; idx < PAIRS * NT * 128; idx += kThreads) {
    const int t = idx / (NT * 128), rest = idx % (NT * 128);
    float vg = 0.f, vu = 0.f;
#pragma unroll
    for (int k = 0; k < KSPLIT; ++k) {
      vg += red[k * TPB + t][rest];
      vu += red[k * TPB + PAIRS + t][rest];
    }
    const int n = rest / 128, e = (rest / 32) & 3, ln = rest & 31;
    const int tl = blockIdx.x * PAIRS + t;
    if (tl >= half) continue;
    const int col = tl * 16 + (ln >> 2) + (e >= 2 ? 8 : 0), tk = n * 8 + 2 * (ln & 3) + (e & 1);
    if (tk >= p.R) continue;
    const float gv = round_bf16(vg * scale_of(p, col)), uv = round_bf16(vu * scale_of(p, p.N / 2 + col));
    float a = silu_bf16(gv) * uv;   // silu_bf16 = bf16(g / (1 + expf(-g))) for every BF16 g (fast_silu.cuh)
    if (p.pqs) a = round_bf16(a) * bf2f(p.pqs[col]);
    p.act[(size_t)tk * p.lda + col] = __float2bfloat16_rn(a);
  }
}

template <int TPB>
cudaError_t launch(const Params& p, cudaStream_t s, int pdl) {
  const dim3 grid((p.N / 32 + TPB / 2 - 1) / (TPB / 2));
  if (p.nw) return launch_k(rows_gemm_swiglu_kernel<1, TPB, true>, grid, dim3(kThreads), (size_t)p.R * xs_pos(p.K) * 2, s, pdl, p);
  if (p.R <= 8) return launch_k(rows_gemm_swiglu_kernel<1, TPB, false>, grid, dim3(kThreads), 0, s, pdl, p);
  return launch_k(rows_gemm_swiglu_kernel<2, TPB, false>, grid, dim3(kThreads), 0, s, pdl, p);
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

// a: the arguments of the gate|up product (format FRT_HY_BF16, kb 1, epilogue FRT_HY_EPI_BF16, N = 2 I) with y = act
// [R][ldy >= I]; pqs: BF16 [I] or null; norm_w (R <= 4, K <= 5120): x is the residual stream, normed as
// frt_hy_rows_gemm_norm does. 6: a shape whose rows GEMM runs one tile per block (nothing launched)
extern "C" int frt_hy_rows_gemm_swiglu(const frt_hy_rows_gemm_args* a, const void* pqs, const void* norm_w, float eps,
                                       float offset, cudaStream_t stream) {
  if (a->format != FRT_HY_BF16) return 4;
  if (a->kb != 1 || a->epilogue != FRT_HY_EPI_BF16) return 5;
  if (a->R < 1 || a->R > 16 || a->N < 32 || a->N % 32 || a->ldy < a->N / 2) return 1;
  if (a->K < kElems || a->K % kElems || a->ldx % 8) return 2;
  if (norm_w && (a->R > 4 || a->K > 256 * kPer)) return 1;
  Params p = {};
  p.w = static_cast<const uint8_t*>(a->w);
  p.x = static_cast<const __nv_bfloat16*>(a->x);
  p.ldx = a->ldx; p.N = a->N; p.K = a->K; p.R = a->R;
  for (int i = 0; i < 4; ++i) { p.seg_end[i] = a->seg_end[i]; p.seg_scale[i] = a->seg_scale[i]; }
  p.row_scale = static_cast<const float*>(a->row_scale);
  p.pqs = static_cast<const __nv_bfloat16*>(pqs);
  p.act = static_cast<__nv_bfloat16*>(a->y);
  p.lda = a->ldy;
  p.nw = static_cast<const __nv_bfloat16*>(norm_w);
  p.eps = eps; p.offset = offset;
  int tpb = a->tpb == 1 || a->tpb == 2 || a->tpb == 4 ? a->tpb : 0;   // frt_hy_rows_gemm's rule
  if (!tpb) {
    const int chunks = a->K / kElems, tiles = a->N / 16;
    tpb = 1;
    for (int t : {4, 2})
      if (tiles / t >= 256 && chunks / (kWarps / t) >= 5) { tpb = t; break; }
  }
  if (tpb == 1) return 6;
  return rc_of(tpb == 2 ? launch<2>(p, stream, a->pdl) : launch<4>(p, stream, a->pdl));
}
