// SPDX-License-Identifier: Apache-2.0
//
// Rows GEMM: y[R, N] = x[R, K] . W[N, K]^T for R <= 16 rows (decode / verification), weight-only quantized W in
// the checkpoint layout: row-major [N, K] (NVFP4 packed [N, K/2], low nibble = even column, E4M3 block scales of
// 16 elements in the 128 x 4 tiled layout shared with frt_hy_lt_gemm; FP8 E4M3; BF16).
//
// The K reduction is cut into chunks of 128 bytes per row (NVFP4 256 / FP8 128 / BF16 64 elements: whole DRAM
// lines; 32-byte pieces per row stream at half the bandwidth). For a chunk, lane (g = lane / 4, l = lane % 4) loads
// 32 bytes of rows g and g + 8 (E = 64 / 32 / 16 elements at chunk_k0 + E * l), dequantizes them exactly to BF16
// (E2M1 x E4M3 and E4M3 are BF16 values) and runs E / 4 k-steps of mma.m16n8k16 in which it supplies elements
// base + 4s + {0, 1} (slots 2l, 2l+1) and base + 4s + {2, 3} (slots 2l+8, 2l+9); the activations are read at the
// same positions (one 16-byte load per two k-steps), so the products are those of the natural order in a permuted
// summation order. Segment / row scales multiply the FP32 accumulator in the epilogue.
//
// A block holds TPB 16-row tiles; its 8 warps are TPB tiles x (8 / TPB) contiguous chunk ranges (warps of one range
// read the same activations through L1). Partial sums meet in shared memory in warp order: deterministic.
// With a K split across blocks (gridDim.y = kb, for long K: each block reads only its part of the activations),
// the blocks' sums meet in a workspace and the last block of the tile group adds them in block order.
#include <cstdlib>

#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/hybrid_sm120.h"
#include "hybrid_sm120/launch.cuh"

namespace frt_hybrid {
namespace {

constexpr int kWarps = 8;
constexpr int kThreads = kWarps * 32;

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
  const uint8_t* sf;
  const __nv_bfloat16* x;
  int ldx;
  int N, K, R;
  int kb_tiles;  // NVFP4: ceil(K / 64), scale tiles per 128 rows
  Out out;
  const uint8_t* pf;
  long long pf_bytes;
  const uint8_t* pf2;
  long long pf2_bytes;
  int kb;
  float* ws;
  int* cnt;
};

// This block's share of an L2 prefetch range (128-byte lines, evict_last), issued after its main loop: the next
// GEMM starts on lines already in L2 while the kernels in between run (cycle -1.7% at 8 MB; larger ranges, every
// block prefetching, a side-stream or an extra programmatic kernel were all worse, 2026-12-18).
#ifndef FRT_HY_PF_LAST
#define FRT_HY_PF_LAST 256   // only the grid's last blocks (its final wave) prefetch: the others still stream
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

template <int FMT>
struct Fmt {
  static constexpr int elems = FMT == FRT_HY_NVFP4 ? 256 : FMT == FRT_HY_FP8 ? 128 : 64;  // per row per chunk
  static constexpr int lane_elems = elems / 4;
  static constexpr int xloads = lane_elems / 8;  // 16-byte activation loads per n-tile per chunk
};

// k-steps 2j, 2j+1 of a chunk: A fragments from the lane's 32 bytes of rows g (wa) and g+8 (wb).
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

// XP: the activations of the next chunk are loaded with its weights (one chunk ahead) instead of at the top of the
// chunk that uses them; same values, same mma order (bitwise the same result)
template <int FMT, int NT, int TPB, bool XP = false>
__global__ void __launch_bounds__(kThreads) rows_gemm_kernel(const __grid_constant__ Params p) {
  using F = Fmt<FMT>;
  constexpr int KSPLIT = kWarps / TPB;
  __shared__ float red[kWarps][NT * 4 * 32];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, l = lane & 3;
  const int tiles = p.N / 16;
  const int tile = min(blockIdx.x * TPB + warp % TPB, tiles - 1);
  const int ks = warp / TPB;
  const size_t rowbytes = FMT == FRT_HY_NVFP4 ? (size_t)p.K / 2 : FMT == FRT_HY_FP8 ? (size_t)p.K : (size_t)p.K * 2;
  const int chunks = (int)(rowbytes / 128);
  const int bper = chunks / p.kb, bextra = chunks % p.kb, by = blockIdx.y;
  const int bc0 = by * bper + min(by, bextra), bnc = bper + (by < bextra ? 1 : 0);   // this block's chunks
  const int per = bnc / KSPLIT, extra = bnc % KSPLIT;
  const int c0 = bc0 + ks * per + min(ks, extra), nc = per + (ks < extra ? 1 : 0);
  const int r0 = tile * 16 + g;
  const uint8_t* pa = p.w + (size_t)r0 * rowbytes + (size_t)c0 * 128 + 32 * l;
  const uint8_t* pb = pa + 8 * rowbytes;
  uint4 wa[2], wb[2];
  uint32_t sa = 0, sb = 0;
  auto ld = [&](const uint8_t* a) { return ldg_stream(a); };
  auto load_w = [&](int c, uint4 (&qa)[2], uint4 (&qb)[2], uint32_t& xa, uint32_t& xb) {
    const size_t o = (size_t)c * 128;
    qa[0] = ld(pa + o); qa[1] = ld(pa + o + 16);
    qb[0] = ld(pb + o); qb[1] = ld(pb + o + 16);
    if constexpr (FMT == FRT_HY_NVFP4) {
      const int kb = (c0 + c) * 16 + 4 * l;
      xa = __ldg(reinterpret_cast<const uint32_t*>(p.sf + sf_offset(r0, kb, p.kb_tiles)));
      xb = __ldg(reinterpret_cast<const uint32_t*>(p.sf + sf_offset(r0 + 8, kb, p.kb_tiles)));
    }
  };
  if (nc > 0) load_w(0, wa, wb, sa, sb);  // static data only: before the wait
  pdl_wait();
  const __nv_bfloat16* xr[NT];
#pragma unroll
  for (int n = 0; n < NT; ++n) xr[n] = p.x + (size_t)min(n * 8 + g, p.R - 1) * p.ldx + (size_t)c0 * F::elems + F::lane_elems * l;
  float c[NT][4];
#pragma unroll
  for (int n = 0; n < NT; ++n) c[n][0] = c[n][1] = c[n][2] = c[n][3] = 0.f;
  uint4 xn[NT][F::xloads];
  if constexpr (XP) {
    if (nc > 0) {
#pragma unroll
      for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int j = 0; j < F::xloads; ++j) xn[n][j] = __ldg(reinterpret_cast<const uint4*>(xr[n] + 8 * j));
    }
  }
  for (int cc = 0; cc < nc; ++cc) {
    uint4 xv[NT][F::xloads];
    if constexpr (XP) {
#pragma unroll
      for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int j = 0; j < F::xloads; ++j) xv[n][j] = xn[n][j];
    } else {
#pragma unroll
      for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int j = 0; j < F::xloads; ++j) xv[n][j] = __ldg(reinterpret_cast<const uint4*>(xr[n] + (size_t)cc * F::elems + 8 * j));
    }
    uint4 na[2], nb[2];
    uint32_t nsa = 0, nsb = 0;
    if (cc + 1 < nc) {
      load_w(cc + 1, na, nb, nsa, nsb);
      if constexpr (XP) {
#pragma unroll
        for (int n = 0; n < NT; ++n)
#pragma unroll
          for (int j = 0; j < F::xloads; ++j)
            xn[n][j] = __ldg(reinterpret_cast<const uint4*>(xr[n] + (size_t)(cc + 1) * F::elems + 8 * j));
      }
    }
#pragma unroll
    for (int j = 0; j < F::xloads; ++j) {
      uint32_t a[2][4];
      decode<FMT>(wa, wb, sa, sb, j, a);
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        mma_bf16_16816(c[n], a[0], xv[n][j].x, xv[n][j].y);
        mma_bf16_16816(c[n], a[1], xv[n][j].z, xv[n][j].w);
      }
    }
    wa[0] = na[0]; wa[1] = na[1]; wb[0] = nb[0]; wb[1] = nb[1];
    sa = nsa; sb = nsb;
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

// XP form: 1 (default) for one n-tile (R <= 8: decode, -0.09 ms per action turn), 2 for every call (16-row verify
// GEMMs are slower with it: +0.13 ms per round), 0 off
static int g_rows_xp = getenv("FRT_HY_ROWS_XP") ? atoi(getenv("FRT_HY_ROWS_XP")) : 1;

template <int FMT, int NT, int TPB>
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
  return (g_rows_xp == 2 || (g_rows_xp == 1 && NT == 1)) ? frt_hybrid::launch_ex(cfg, rows_gemm_kernel<FMT, NT, TPB, true>, p)
                   : frt_hybrid::launch_ex(cfg, rows_gemm_kernel<FMT, NT, TPB>, p);
}

template <int FMT>
cudaError_t dispatch(const Params& p, int nt, int tpb, cudaStream_t s, int pdl) {
  if (nt == 1) {
    if (tpb == 1) return launch<FMT, 1, 1>(p, s, pdl);
    if (tpb == 2) return launch<FMT, 1, 2>(p, s, pdl);
    return launch<FMT, 1, 4>(p, s, pdl);
  }
  if (tpb == 1) return launch<FMT, 2, 1>(p, s, pdl);
  if (tpb == 2) return launch<FMT, 2, 2>(p, s, pdl);
  return launch<FMT, 2, 4>(p, s, pdl);
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

extern "C" void frt_hy_set_rows_xp(int on) { g_rows_xp = on; }

extern "C" int frt_hy_rows_gemm(const frt_hy_rows_gemm_args* a, cudaStream_t stream) {
  if (a->R < 1 || a->R > 16 || a->N % 16) return 1;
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
  p.pf = static_cast<const uint8_t*>(a->pf); p.pf_bytes = a->pf_bytes;
  p.pf2 = static_cast<const uint8_t*>(a->pf2); p.pf2_bytes = a->pf2_bytes;
  // default: the most tiles per block that keeps the grid at >= 256 blocks and every warp at >= 5 chunks; long K
  // (>= 64 chunks, e.g. an MLP down projection): 4 tiles per block and K in two blocks, so that a block reads half
  // the activations for four tiles (one tile per block over all of K re-reads them from L2 per tile: 1.38 ->
  // 1.63 TB/s at 5120 x 17408 NVFP4, 2026-12-18)
  int tpb = a->tpb == 1 || a->tpb == 2 || a->tpb == 4 ? a->tpb : 0;
  const int chunks = a->K / ce, tiles = a->N / 16;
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
  cudaError_t e;
  switch (a->format) {
    case FRT_HY_NVFP4: e = dispatch<FRT_HY_NVFP4>(p, nt, tpb, stream, a->pdl); break;
    case FRT_HY_FP8: e = dispatch<FRT_HY_FP8>(p, nt, tpb, stream, a->pdl); break;
    case FRT_HY_BF16: e = dispatch<FRT_HY_BF16>(p, nt, tpb, stream, a->pdl); break;
    default: return 4;
  }
  return e == cudaSuccess ? 0 : 100 + (int)e;
}
