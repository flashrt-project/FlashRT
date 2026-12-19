// SPDX-License-Identifier: Apache-2.0
//
// Rows GEMM with the RMSNorm in front: y[R, N] = rmsnorm(h[R, K]) . W[N, K]^T for R <= 4 decode rows, the norm of
// frt_hy_rmsnorm_strided (out = bf16(x * rsqrt(mean(x^2) + eps) * (offset + w))) computed by every block for itself
// into shared memory, then the arithmetic of rows_gemm.cu at the same tiles-per-block (same chunk ranges per warp,
// same k order, same warp-order merge, same epilogue; K in one block): the outputs are those of
// frt_hy_rmsnorm_strided + frt_hy_rows_gemm.
//
// The norm kernel between the residual-add GEMM and the projection costs its launch and a dependent handoff; here
// the projection waits on the residual add directly. The activations come from shared memory (16 bytes of padding
// per 64 elements: the 4 lanes of a quad read 32 / 64 / 16 elements apart without bank conflicts).
#include <algorithm>

#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/hybrid_sm120.h"
#include "hybrid_sm120/launch.cuh"

namespace frt_hybrid {
namespace {

constexpr int kWarps = 8;
constexpr int kThreads = kWarps * 32;
constexpr int kPer = 20;   // rmsnorm_kernel<20>: K <= 5120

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
  const uint8_t* sf;
  const __nv_bfloat16* x;   // residual stream rows [R][ldx]
  int ldx;
  int N, K, R;
  int kb_tiles;
  Out out;
  const __nv_bfloat16* nw;
  float eps, offset;
};

__host__ __device__ __forceinline__ int xs_pos(int k) { return k + (k >> 6) * 8; }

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

template <int FMT>
struct Fmt {
  static constexpr int elems = FMT == FRT_HY_NVFP4 ? 256 : FMT == FRT_HY_FP8 ? 128 : 64;
  static constexpr int lane_elems = elems / 4;
  static constexpr int xloads = lane_elems / 8;
};

template <int FMT>
__device__ __forceinline__ void decode(const uint4 (&wa)[2], const uint4 (&wb)[2], uint32_t sa, uint32_t sb, int j,
                                       uint32_t a[2][4]) {
  const uint32_t* A = reinterpret_cast<const uint32_t*>(wa);
  const uint32_t* B = reinterpret_cast<const uint32_t*>(wb);
  if constexpr (FMT == FRT_HY_NVFP4) {
    uint32_t ra[4], rb[4];
    e2m1x8_to_bf16x2(A[j], ra);
    e2m1x8_to_bf16x2(B[j], rb);
    const float fa = e4m3_to_f32((sa >> (8 * (j >> 1))) & 0xFF), fb = e4m3_to_f32((sb >> (8 * (j >> 1))) & 0xFF);
    const uint32_t ma = pack_bf16x2(fa, fa), mb = pack_bf16x2(fb, fb);
    a[0][0] = bf16x2_mul(ra[0], ma); a[0][1] = bf16x2_mul(rb[0], mb);
    a[0][2] = bf16x2_mul(ra[1], ma); a[0][3] = bf16x2_mul(rb[1], mb);
    a[1][0] = bf16x2_mul(ra[2], ma); a[1][1] = bf16x2_mul(rb[2], mb);
    a[1][2] = bf16x2_mul(ra[3], ma); a[1][3] = bf16x2_mul(rb[3], mb);
  } else if constexpr (FMT == FRT_HY_FP8) {
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      const uint32_t qa = A[2 * j + t], qb = B[2 * j + t];
      a[t][0] = e4m3x2_to_bf16x2(prmt(qa, 0, 0x7170u)); a[t][1] = e4m3x2_to_bf16x2(prmt(qb, 0, 0x7170u));
      a[t][2] = e4m3x2_to_bf16x2(prmt(qa, 0, 0x7372u)); a[t][3] = e4m3x2_to_bf16x2(prmt(qb, 0, 0x7372u));
    }
  } else {
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      a[t][0] = A[4 * j + 2 * t]; a[t][1] = B[4 * j + 2 * t];
      a[t][2] = A[4 * j + 2 * t + 1]; a[t][3] = B[4 * j + 2 * t + 1];
    }
  }
}

// FP8 / BF16 at 4 blocks per SM like the rows GEMM (64 registers there)
template <int FMT, int TPB>
__global__ void __launch_bounds__(kThreads, FMT == FRT_HY_NVFP4 ? 2 : 4) rows_gemm_norm_kernel(const __grid_constant__ Params p) {
  using F = Fmt<FMT>;
  constexpr int KSPLIT = kWarps / TPB;
  __shared__ float red[kWarps][4 * 32];
  extern __shared__ __align__(16) __nv_bfloat16 xs[];   // [R][xs_pos(K)]
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, l = lane & 3;
  const int tiles = p.N / 16;
  const int tile = min(blockIdx.x * TPB + warp % TPB, tiles - 1);
  const int ks = warp / TPB;
  const size_t rowbytes = FMT == FRT_HY_NVFP4 ? (size_t)p.K / 2 : FMT == FRT_HY_FP8 ? (size_t)p.K : (size_t)p.K * 2;
  const int chunks = (int)(rowbytes / 128);
  const int per = chunks / KSPLIT, extra = chunks % KSPLIT;
  const int c0 = ks * per + min(ks, extra), nc = per + (ks < extra ? 1 : 0);
  const int r0 = tile * 16 + g;
  const uint8_t* pa = p.w + (size_t)r0 * rowbytes + (size_t)c0 * 128 + 32 * l;
  const uint8_t* pb = pa + 8 * rowbytes;
  uint4 wa[2], wb[2];
  uint32_t sa = 0, sb = 0;
  auto load_w = [&](int c, uint4 (&qa)[2], uint4 (&qb)[2], uint32_t& xa, uint32_t& xb) {
    const size_t o = (size_t)c * 128;
    qa[0] = ldg_stream(pa + o); qa[1] = ldg_stream(pa + o + 16);
    qb[0] = ldg_stream(pb + o); qb[1] = ldg_stream(pb + o + 16);
    if constexpr (FMT == FRT_HY_NVFP4) {
      const int kb = (c0 + c) * 16 + 4 * l;
      xa = __ldg(reinterpret_cast<const uint32_t*>(p.sf + sf_offset(r0, kb, p.kb_tiles)));
      xb = __ldg(reinterpret_cast<const uint32_t*>(p.sf + sf_offset(r0 + 8, kb, p.kb_tiles)));
    }
  };
  if (nc > 0) load_w(0, wa, wb, sa, sb);  // static data only: before the wait
  pdl_wait();
  const int xrow = xs_pos(p.K);
  {  // rmsnorm_kernel<20> (rows_ops.cu): thread t sums columns t, t + 256, .. in order; warp order across warps.
     // Two passes over the row (sum of squares, then the outputs from a second read) keep the registers low.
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
  // a lane's 8-element groups of a chunk stay inside one 64-element block: xs_pos(k + 8 j) = xs_pos(k) + 8 j
  const __nv_bfloat16* xr = xs + (size_t)min(g, p.R - 1) * xrow;
  const int kl = c0 * F::elems + F::lane_elems * l;
  float c[4] = {0.f, 0.f, 0.f, 0.f};
  for (int cc = 0; cc < nc; ++cc) {
    uint4 xv[F::xloads];
    const __nv_bfloat16* xc = xr + xs_pos(kl + cc * F::elems);
#pragma unroll
    for (int j = 0; j < F::xloads; ++j) xv[j] = *reinterpret_cast<const uint4*>(xc + 8 * j);
    uint4 na[2], nb[2];
    uint32_t nsa = 0, nsb = 0;
    if (cc + 1 < nc) load_w(cc + 1, na, nb, nsa, nsb);
#pragma unroll
    for (int j = 0; j < F::xloads; ++j) {
      uint32_t a[2][4];
      decode<FMT>(wa, wb, sa, sb, j, a);
      mma_bf16_16816(c, a[0], xv[j].x, xv[j].y);
      mma_bf16_16816(c, a[1], xv[j].z, xv[j].w);
    }
    wa[0] = na[0]; wa[1] = na[1]; wb[0] = nb[0]; wb[1] = nb[1];
    sa = nsa; sb = nsb;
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

template <int FMT>
cudaError_t dispatch(const Params& p, int tpb, size_t smem, cudaStream_t s, int pdl) {
  const int tiles = p.N / 16;
  if (tpb == 1) return launch_k(rows_gemm_norm_kernel<FMT, 1>, dim3(tiles), dim3(kThreads), smem, s, pdl, p);
  if (tpb == 2) return launch_k(rows_gemm_norm_kernel<FMT, 2>, dim3((tiles + 1) / 2), dim3(kThreads), smem, s, pdl, p);
  return launch_k(rows_gemm_norm_kernel<FMT, 4>, dim3((tiles + 3) / 4), dim3(kThreads), smem, s, pdl, p);
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

extern "C" int frt_hy_rows_gemm_norm(const frt_hy_rows_gemm_args* a, const void* norm_w, float eps, float offset,
                                     cudaStream_t stream) {
  if (a->R < 1 || a->R > 4 || a->N % 16 || a->K > kThreads * kPer) return 1;
  const int ce = a->format == FRT_HY_NVFP4 ? 256 : a->format == FRT_HY_FP8 ? 128 : 64;
  if (a->K % ce || a->ldx % 8) return 2;
  Params p = {};
  p.w = static_cast<const uint8_t*>(a->w);
  p.sf = static_cast<const uint8_t*>(a->sf);
  p.x = static_cast<const __nv_bfloat16*>(a->x);
  p.ldx = a->ldx; p.N = a->N; p.K = a->K; p.R = a->R;
  p.kb_tiles = (a->K / 16 + 3) / 4;
  p.out.y = a->y; p.out.ldy = a->ldy; p.out.epilogue = a->epilogue;
  for (int i = 0; i < 4; ++i) { p.out.seg_end[i] = a->seg_end[i]; p.out.seg_scale[i] = a->seg_scale[i]; }
  p.out.row_scale = static_cast<const float*>(a->row_scale);
  p.nw = static_cast<const __nv_bfloat16*>(norm_w);
  p.eps = eps; p.offset = offset;
  // tiles per block: frt_hy_rows_gemm's rule (the same partial sums)
  int tpb = a->tpb == 1 || a->tpb == 2 || a->tpb == 4 ? a->tpb : 0;
  if (!tpb) {
    const int chunks = a->K / ce, tiles = a->N / 16;
    tpb = 1;
    for (int t : {4, 2})
      if (tiles / t >= 256 && chunks / (kWarps / t) >= 5) { tpb = t; break; }
  }
  const size_t smem = (size_t)a->R * xs_pos(a->K) * 2;
  cudaError_t e;
  switch (a->format) {
    case FRT_HY_NVFP4: e = dispatch<FRT_HY_NVFP4>(p, tpb, smem, stream, a->pdl); break;
    case FRT_HY_FP8: e = dispatch<FRT_HY_FP8>(p, tpb, smem, stream, a->pdl); break;
    case FRT_HY_BF16: e = dispatch<FRT_HY_BF16>(p, tpb, smem, stream, a->pdl); break;
    default: return 4;
  }
  return e == cudaSuccess ? 0 : 100 + (int)e;
}
