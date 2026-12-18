// SPDX-License-Identifier: Apache-2.0
//
// Rows GEMM: y[R, N] = x[R, K] . W[N, K]^T for R <= 16 rows (decode / verification), weight-only quantized W.
//
// W is repacked once at load into "units": 512 bytes per 16 output features and unit_k reduction elements
// (NVFP4: 64, FP8: 32, BF16: 16). NVFP4 / FP8 units are the A fragments of the low-precision mma
// (m16n8k64 e2m1 / m16n8k32 e4m3): lane (g = lane / 4, l = lane % 4) holds 4 words = row g bytes [4l, 4l+4),
// row g+8 bytes [4l, 4l+4), row g bytes [16+4l, ..), row g+8 bytes [16+4l, ..) of the unit's 32-byte row segment.
// The prefill GEMM (lp_gemm.cu) feeds them to the tensor cores as they are. Here (rows <= 16) they are
// dequantized exactly to BF16 (E2M1 x E4M3 and E4M3 are BF16 values) and multiplied on mma.m16n8k16; the
// reduction order inside a unit is a permutation of k, applied identically to the activations when they are
// staged into shared memory (4-byte pieces), so the products are those of the natural order. NVFP4 scales: per
// unit 64 bytes, [row 0..15][4 blocks of 16] E4M3. The per-tensor scale multiplies the FP32 accumulator.
// BF16 units are the natural mma.m16n8k16 A fragments (activations in natural order).
//
// Grid: x = groups of 8 tiles (128 output features, one per warp), y = K splits. With more than one split every
// block writes FP32 partials and the last block of a group (arrival counter) sums them in split order and runs
// the epilogue: deterministic.
#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/hybrid_sm120.h"

namespace frt_hybrid {
namespace {

constexpr int kWarps = 8;
constexpr int kThreads = kWarps * 32;
constexpr int kUnitBytes = 512;

template <int FMT>
struct Fmt;
template <>
struct Fmt<FRT_HY_NVFP4> { static constexpr int unit_k = 64; };
template <>
struct Fmt<FRT_HY_FP8> { static constexpr int unit_k = 32; };
template <>
struct Fmt<FRT_HY_BF16> { static constexpr int unit_k = 16; };

struct Params {
  const uint8_t* w;
  const uint8_t* sf;
  const __nv_bfloat16* x;
  int ldx;
  int N, K, R;
  int units_per_split;  // K units per block
  int splits;
  void* y;
  int ldy;
  int epilogue;
  float* partial;  // [splits][R][N]
  int* counters;   // [gridDim.x]
  int seg_end[4];
  float seg_scale[4];
  const float* row_scale;  // optional FP32 [N]
};

__device__ __forceinline__ float seg_scale_of(const Params& p, int row) {
  if (p.row_scale) return p.row_scale[row];
  float s = p.seg_scale[3];
#pragma unroll
  for (int i = 2; i >= 0; --i)
    if (row < p.seg_end[i]) s = p.seg_scale[i];
  return s;
}

__device__ __forceinline__ void store_out(const Params& p, int n, int row, float v) {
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

// Decode one unit (16 bytes of this lane, plus scales) into BF16 A fragments of unit_k / 16 k-steps (permuted k):
//   NVFP4 step s: a0 = row g elements (8l+2s, +1), a1 = row g+8 same, a2 = row g (32+8l+2s, +1), a3 = row g+8;
//   FP8   step s: a0 = row g elements (4l+2s, +1), a1 = row g+8 same, a2 = row g (16+4l+2s, +1), a3 = row g+8.
template <int FMT>
__device__ __forceinline__ void decode_unit(const uint4 q, const uint8_t* sf_unit, int g, int l, uint32_t a[][4]) {
  if constexpr (FMT == FRT_HY_NVFP4) {
    // block of word 0/1: l/2; of word 2/3: 2 + l/2
    const uint32_t s0 = *reinterpret_cast<const uint32_t*>(sf_unit + g * 4);        // row g, blocks 0..3
    const uint32_t s1 = *reinterpret_cast<const uint32_t*>(sf_unit + (g + 8) * 4);  // row g+8
    const int b0 = l >> 1, b2 = 2 + (l >> 1);
    const float f00 = e4m3_to_f32((s0 >> (8 * b0)) & 0xFF), f02 = e4m3_to_f32((s0 >> (8 * b2)) & 0xFF);
    const float f10 = e4m3_to_f32((s1 >> (8 * b0)) & 0xFF), f12 = e4m3_to_f32((s1 >> (8 * b2)) & 0xFF);
    uint32_t v0[4], v1[4], v2[4], v3[4];
    e2m1x8_to_bf16x2(q.x, v0);
    e2m1x8_to_bf16x2(q.y, v1);
    e2m1x8_to_bf16x2(q.z, v2);
    e2m1x8_to_bf16x2(q.w, v3);
    const uint32_t m00 = pack_bf16x2(f00, f00), m02 = pack_bf16x2(f02, f02);
    const uint32_t m10 = pack_bf16x2(f10, f10), m12 = pack_bf16x2(f12, f12);
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      a[s][0] = bf16x2_mul(v0[s], m00);
      a[s][1] = bf16x2_mul(v1[s], m10);
      a[s][2] = bf16x2_mul(v2[s], m02);
      a[s][3] = bf16x2_mul(v3[s], m12);
    }
  } else if constexpr (FMT == FRT_HY_FP8) {
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      const uint32_t sel = s ? 0x7372u : 0x7170u;  // bytes (2s, 2s+1) -> b0 | b1 << 16
      a[s][0] = e4m3x2_to_bf16x2(prmt(q.x, 0, sel));
      a[s][1] = e4m3x2_to_bf16x2(prmt(q.y, 0, sel));
      a[s][2] = e4m3x2_to_bf16x2(prmt(q.z, 0, sel));
      a[s][3] = e4m3x2_to_bf16x2(prmt(q.w, 0, sel));
    }
  } else {
    a[0][0] = q.x;
    a[0][1] = q.y;
    a[0][2] = q.z;
    a[0][3] = q.w;
  }
}

// Stage x[0..R-1][k0 .. k0 + n*UK) into shared memory rows of ldsx elements, in the order decode_unit's k-steps
// read (BF16: natural). One 16-byte global chunk -> 4 words scattered (NVFP4 / FP8).
template <int FMT>
__device__ __forceinline__ void stage_x(__nv_bfloat16* sx, int ldsx, const __nv_bfloat16* x, int ldx, int R, int k0,
                                        int nelem, int tid, int nthreads) {
  const int chunks_per_row = nelem / 8;
  const int total = R * chunks_per_row;
  if constexpr (FMT == FRT_HY_BF16) {
    for (int c = tid; c < total; c += nthreads) {
      const int r = c / chunks_per_row, cc = c - r * chunks_per_row;
      cp_async16(sx + r * ldsx + cc * 8, x + (size_t)r * ldx + k0 + cc * 8);
    }
    cp_async_wait_all();
  } else {
    constexpr int UK = FMT == FRT_HY_NVFP4 ? 64 : 32;
    for (int c = tid; c < total; c += nthreads) {
      const int r = c / chunks_per_row, cc = c - r * chunks_per_row;
      const uint4 v = *reinterpret_cast<const uint4*>(x + (size_t)r * ldx + k0 + cc * 8);
      const uint32_t w[4] = {v.x, v.y, v.z, v.w};
      const int u = cc / (UK / 8), ci = cc % (UK / 8);   // unit, chunk inside the unit
      uint8_t* base = reinterpret_cast<uint8_t*>(sx + r * ldsx + u * UK);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        int off;
        if constexpr (FMT == FRT_HY_NVFP4) {
          const int half = ci >> 2, l = ci & 3;          // elements half*32 + 8l + 2p
          off = (2 * p + half) * 16 + 4 * l;
        } else {
          const int half = ci >> 1, l = 2 * (ci & 1) + (p >> 1), s = p & 1;  // half*16 + 4l + 2s
          off = (2 * s + half) * 16 + 4 * l;
        }
        *reinterpret_cast<uint32_t*>(base + off) = w[p];
      }
    }
  }
}

template <int FMT, int NT>
__global__ void __launch_bounds__(kThreads) rows_gemm_kernel(const __grid_constant__ Params p) {
  constexpr int UK = Fmt<FMT>::unit_k;
  constexpr int KS = UK / 16;  // k-steps per unit
  constexpr int kPre = 4;      // units held in registers ahead of use
  extern __shared__ __align__(16) uint8_t smem_raw[];
  __shared__ int s_last;

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int tiles = p.N / 16;
  const int tile = blockIdx.x * kWarps + warp;
  const int split = blockIdx.y;
  const int units_k = p.K / UK;
  const int u0 = split * p.units_per_split;
  const int nu = min(p.units_per_split, units_k - u0);
  const int kspan = p.units_per_split * UK;  // elements of x staged
  const int ldsx = kspan + 8;                // padded row (bank spread)
  __nv_bfloat16* sx = reinterpret_cast<__nv_bfloat16*>(smem_raw);

  const bool active = tile < tiles;
  const uint8_t* wt = p.w + ((size_t)tile * units_k + u0) * kUnitBytes + lane * 16;
  const uint8_t* st = (FMT == FRT_HY_NVFP4) ? p.sf + ((size_t)tile * units_k + u0) * 64 : nullptr;

  // weights before the dependency wait
  uint4 q[kPre];
#pragma unroll
  for (int i = 0; i < kPre; ++i)
    if (active && i < nu) q[i] = ldg_stream(wt + (size_t)i * kUnitBytes);

  pdl_wait();
  // stage x[0..R-1][u0*UK .. +kspan] (rows >= R are left as they are: their columns are never stored)
  stage_x<FMT>(sx, ldsx, p.x, p.ldx, p.R, u0 * UK, nu * UK, threadIdx.x, kThreads);
  __syncthreads();
  pdl_launch();

  float c[NT][4];
#pragma unroll
  for (int n = 0; n < NT; ++n) c[n][0] = c[n][1] = c[n][2] = c[n][3] = 0.f;

  if (active) {
    // ldmatrix addresses: lane -> row (lane & 7) of n-tile, column block 8 * (lane >> 3)
    const __nv_bfloat16* xb = sx + (lane & 7) * ldsx + 8 * (lane >> 3);
    for (int u = 0; u < nu; u += kPre) {
#pragma unroll
      for (int i = 0; i < kPre; ++i) {
        if (u + i < nu) {
          uint32_t a[KS][4];
          decode_unit<FMT>(q[i], st + (size_t)(u + i) * 64, g, lane & 3, a);
          if (u + i + kPre < nu) q[i] = ldg_stream(wt + (size_t)(u + i + kPre) * kUnitBytes);
#pragma unroll
          for (int s = 0; s < KS; s += 2) {
            // x4: k-steps s and s+1 (4 column blocks of 8)
#pragma unroll
            for (int n = 0; n < NT; ++n) {
              uint32_t b[4];
              const int kk = (u + i) * UK + 16 * s;
              if constexpr (KS >= 2) {
                ldmatrix_x4(b, xb + n * 8 * ldsx + kk);
                mma_bf16_16816(c[n], a[s], b[0], b[1]);
                mma_bf16_16816(c[n], a[s + 1], b[2], b[3]);
              } else {
                // one k-step per unit (BF16): x2 (lanes 0..15 give the addresses)
                ldmatrix_x2(b, xb + n * 8 * ldsx + kk);
                mma_bf16_16816(c[n], a[s], b[0], b[1]);
              }
            }
          }
        }
      }
    }
  }

  // epilogue: thread holds rows (16 tile + g, + 8), tokens n*8 + 2t, +1
  const int t = lane & 3;
  const int row0 = tile * 16 + g, row1 = row0 + 8;
  if (p.splits == 1) {
    if (active) {
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        const int tk = n * 8 + 2 * t;
        if (tk < p.R) { store_out(p, tk, row0, c[n][0]); store_out(p, tk, row1, c[n][2]); }
        if (tk + 1 < p.R) { store_out(p, tk + 1, row0, c[n][1]); store_out(p, tk + 1, row1, c[n][3]); }
      }
    }
    return;
  }
  if (active) {
    float* part = p.partial + (size_t)split * p.R * p.N;
#pragma unroll
    for (int n = 0; n < NT; ++n) {
      const int tk = n * 8 + 2 * t;
      if (tk < p.R) { part[(size_t)tk * p.N + row0] = c[n][0]; part[(size_t)tk * p.N + row1] = c[n][2]; }
      if (tk + 1 < p.R) { part[(size_t)(tk + 1) * p.N + row0] = c[n][1]; part[(size_t)(tk + 1) * p.N + row1] = c[n][3]; }
    }
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) s_last = atomicAdd(&p.counters[blockIdx.x], 1) == p.splits - 1;
  __syncthreads();
  if (!s_last) return;
  __threadfence();
  const int rows_here = min(kWarps * 16, p.N - blockIdx.x * kWarps * 16);
  // fixed split order (deterministic); loads of 8 splits issued together
  for (int idx = threadIdx.x; idx < rows_here * p.R; idx += kThreads) {
    const int tk = idx / rows_here, row = blockIdx.x * kWarps * 16 + (idx - tk * rows_here);
    const float* src = p.partial + (size_t)tk * p.N + row;
    const size_t stride = (size_t)p.R * p.N;
    float v = 0.f;
    int s = 0;
    for (; s + 8 <= p.splits; s += 8) {
      float t[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) t[j] = __ldcg(src + (size_t)(s + j) * stride);
#pragma unroll
      for (int j = 0; j < 8; ++j) v += t[j];
    }
    for (; s < p.splits; ++s) v += __ldcg(src + (size_t)s * stride);
    store_out(p, tk, row, v);
  }
  if (threadIdx.x == 0) p.counters[blockIdx.x] = 0;
}

// ---------------------------------------------------------------------------------------------------------------
// v2: one 16-row tile per block, its 8 warps split K (contiguous unit ranges); activations read straight from
// global memory (L1): with the units' k permutation a lane's B fragments of a whole unit are 2 loads (NVFP4: 16 B
// at k 8l and 32 + 8l; FP8: 8 B at 4l and 16 + 4l; BF16: 4 B at 2l, 8 + 2l per k-step). The 8 partial
// accumulators are summed in warp order through shared memory: no global partials, deterministic.
// ---------------------------------------------------------------------------------------------------------------
template <int FMT>
__device__ __forceinline__ void load_b(const __nv_bfloat16* xr, int k0, int l, uint32_t b[][2]) {
  if constexpr (FMT == FRT_HY_NVFP4) {
    const uint4 lo = __ldg(reinterpret_cast<const uint4*>(xr + k0 + 8 * l));
    const uint4 hi = __ldg(reinterpret_cast<const uint4*>(xr + k0 + 32 + 8 * l));
    b[0][0] = lo.x; b[1][0] = lo.y; b[2][0] = lo.z; b[3][0] = lo.w;
    b[0][1] = hi.x; b[1][1] = hi.y; b[2][1] = hi.z; b[3][1] = hi.w;
  } else if constexpr (FMT == FRT_HY_FP8) {
    const uint2 lo = __ldg(reinterpret_cast<const uint2*>(xr + k0 + 4 * l));
    const uint2 hi = __ldg(reinterpret_cast<const uint2*>(xr + k0 + 16 + 4 * l));
    b[0][0] = lo.x; b[1][0] = lo.y;
    b[0][1] = hi.x; b[1][1] = hi.y;
  } else {
    b[0][0] = __ldg(reinterpret_cast<const uint32_t*>(xr + k0 + 2 * l));
    b[0][1] = __ldg(reinterpret_cast<const uint32_t*>(xr + k0 + 8 + 2 * l));
  }
}

template <int FMT, int NT, int TPB>
__global__ void __launch_bounds__(kThreads) rows_gemm2_kernel(const __grid_constant__ Params p) {
  constexpr int UK = Fmt<FMT>::unit_k;
  constexpr int KS = UK / 16;
  constexpr int kPre = 4;
  __shared__ float red[kWarps][TPB * NT * 4 * 32];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, l = lane & 3;
  const int tiles = p.N / 16;
  const int tile0 = blockIdx.x * TPB;
  const int units = p.K / UK;
  const int per = units / kWarps, extra = units % kWarps;
  const int u0 = warp * per + min(warp, extra);
  const int nu = per + (warp < extra ? 1 : 0);
  const uint8_t* wt[TPB];
  const uint8_t* st[TPB];
#pragma unroll
  for (int t = 0; t < TPB; ++t) {
    const int tile = min(tile0 + t, tiles - 1);
    wt[t] = p.w + ((size_t)tile * units + u0) * kUnitBytes + lane * 16;
    st[t] = (FMT == FRT_HY_NVFP4) ? p.sf + ((size_t)tile * units + u0) * 64 : nullptr;
  }
  uint4 q[TPB][kPre];
#pragma unroll
  for (int i = 0; i < kPre; ++i)
#pragma unroll
    for (int t = 0; t < TPB; ++t)
      if (i < nu) q[t][i] = ldg_stream(wt[t] + (size_t)i * kUnitBytes);
  pdl_wait();
  const __nv_bfloat16* xr[NT];
#pragma unroll
  for (int n = 0; n < NT; ++n) xr[n] = p.x + (size_t)min(n * 8 + g, p.R - 1) * p.ldx;
  float c[TPB][NT][4];
#pragma unroll
  for (int t = 0; t < TPB; ++t)
#pragma unroll
    for (int n = 0; n < NT; ++n) c[t][n][0] = c[t][n][1] = c[t][n][2] = c[t][n][3] = 0.f;
  for (int u = 0; u < nu; u += kPre) {
#pragma unroll
    for (int i = 0; i < kPre; ++i) {
      if (u + i < nu) {
        const int k0 = (u0 + u + i) * UK;
        uint32_t b[NT][KS][2];
#pragma unroll
        for (int n = 0; n < NT; ++n) load_b<FMT>(xr[n], k0, l, b[n]);
#pragma unroll
        for (int t = 0; t < TPB; ++t) {
          uint32_t a[KS][4];
          decode_unit<FMT>(q[t][i], st[t] + (size_t)(u + i) * 64, g, l, a);
          if (u + i + kPre < nu) q[t][i] = ldg_stream(wt[t] + (size_t)(u + i + kPre) * kUnitBytes);
#pragma unroll
          for (int n = 0; n < NT; ++n)
#pragma unroll
            for (int s = 0; s < KS; ++s) mma_bf16_16816(c[t][n], a[s], b[n][s][0], b[n][s][1]);
        }
      }
    }
  }
  pdl_launch();
#pragma unroll
  for (int t = 0; t < TPB; ++t)
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int e = 0; e < 4; ++e) red[warp][((t * NT + n) * 4 + e) * 32 + lane] = c[t][n][e];
  __syncthreads();
  for (int idx = threadIdx.x; idx < TPB * NT * 4 * 32; idx += kThreads) {
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) v += red[w][idx];
    const int t = idx / (NT * 128), n = (idx / 128) % NT, e = (idx / 32) & 3, ln = idx & 31;
    const int gg = ln >> 2, ll = ln & 3;
    const int tile = tile0 + t;
    if (tile >= tiles) continue;
    const int row = tile * 16 + gg + (e >= 2 ? 8 : 0);
    const int tk = n * 8 + 2 * ll + (e & 1);
    if (tk < p.R) store_out(p, tk, row, v);
  }
}

#ifndef FRT_HY_TPB
#define FRT_HY_TPB 1
#endif
template <int FMT, int NT>
cudaError_t launch2(const Params& p, cudaStream_t stream, int pdl) {
  constexpr int TPB = FRT_HY_TPB;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((p.N / 16 + TPB - 1) / TPB);
  cfg.blockDim = dim3(kThreads);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  return cudaLaunchKernelEx(&cfg, rows_gemm2_kernel<FMT, NT, TPB>, p);
}

template <int FMT, int NT>
cudaError_t launch(const Params& p, int groups, cudaStream_t stream, int pdl) {
  constexpr int UK = Fmt<FMT>::unit_k;
  const int kspan = p.units_per_split * UK;
  const size_t smem = (size_t)(NT * 8) * (kspan + 8) * sizeof(__nv_bfloat16);
  auto kern = rows_gemm_kernel<FMT, NT>;
  static bool attr_done = false;
  if (!attr_done) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
    attr_done = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(groups, p.splits);
  cfg.blockDim = dim3(kThreads);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  return cudaLaunchKernelEx(&cfg, kern, p);
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

extern "C" int frt_hy_rows_gemm(const frt_hy_rows_gemm_args* a, cudaStream_t stream) {
  if (a->R < 1 || a->R > 16 || a->N % 16 || a->units_per_split < 0) return 1;
  if (a->units_per_split == 0) {  // v2: block per tile, K split across the block's warps
    Params p = {};
    p.w = static_cast<const uint8_t*>(a->w);
    p.sf = static_cast<const uint8_t*>(a->sf);
    p.x = static_cast<const __nv_bfloat16*>(a->x);
    p.ldx = a->ldx; p.N = a->N; p.K = a->K; p.R = a->R;
    p.y = a->y; p.ldy = a->ldy; p.epilogue = a->epilogue;
    for (int i = 0; i < 4; ++i) { p.seg_end[i] = a->seg_end[i]; p.seg_scale[i] = a->seg_scale[i]; }
    p.row_scale = static_cast<const float*>(a->row_scale);
    const int uk = a->format == FRT_HY_NVFP4 ? 64 : a->format == FRT_HY_FP8 ? 32 : 16;
    if (a->K % uk || (a->ldx % 8)) return 2;
    const bool two = a->R > 8;
    cudaError_t e;
    switch (a->format) {
      case FRT_HY_NVFP4: e = two ? launch2<FRT_HY_NVFP4, 2>(p, stream, a->pdl) : launch2<FRT_HY_NVFP4, 1>(p, stream, a->pdl); break;
      case FRT_HY_FP8: e = two ? launch2<FRT_HY_FP8, 2>(p, stream, a->pdl) : launch2<FRT_HY_FP8, 1>(p, stream, a->pdl); break;
      case FRT_HY_BF16: e = two ? launch2<FRT_HY_BF16, 2>(p, stream, a->pdl) : launch2<FRT_HY_BF16, 1>(p, stream, a->pdl); break;
      default: return 4;
    }
    return e == cudaSuccess ? 0 : 100 + (int)e;
  }
  Params p = {};
  p.w = static_cast<const uint8_t*>(a->w);
  p.sf = static_cast<const uint8_t*>(a->sf);
  p.x = static_cast<const __nv_bfloat16*>(a->x);
  p.ldx = a->ldx;
  p.N = a->N;
  p.K = a->K;
  p.R = a->R;
  p.units_per_split = a->units_per_split;
  int uk = a->format == FRT_HY_NVFP4 ? 64 : a->format == FRT_HY_FP8 ? 32 : 16;
  if (a->K % uk) return 2;
  const int units = a->K / uk;
  p.splits = (units + a->units_per_split - 1) / a->units_per_split;
  p.y = a->y;
  p.ldy = a->ldy;
  p.epilogue = a->epilogue;
  p.partial = static_cast<float*>(a->partial);
  p.counters = static_cast<int*>(a->counters);
  for (int i = 0; i < 4; ++i) {
    p.seg_end[i] = a->seg_end[i];
    p.seg_scale[i] = a->seg_scale[i];
  }
  p.row_scale = static_cast<const float*>(a->row_scale);
  if (p.splits > 1 && (!p.partial || !p.counters)) return 3;
  const int groups = (a->N / 16 + kWarps - 1) / kWarps;
  cudaError_t e;
  const bool two = a->R > 8;
  if ((size_t)(two ? 16 : 8) * (a->units_per_split * uk + 8) * 2 > 96 * 1024) return 6;  // staged x too large
  switch (a->format) {
    case FRT_HY_NVFP4: e = two ? launch<FRT_HY_NVFP4, 2>(p, groups, stream, a->pdl) : launch<FRT_HY_NVFP4, 1>(p, groups, stream, a->pdl); break;
    case FRT_HY_FP8: e = two ? launch<FRT_HY_FP8, 2>(p, groups, stream, a->pdl) : launch<FRT_HY_FP8, 1>(p, groups, stream, a->pdl); break;
    case FRT_HY_BF16: e = two ? launch<FRT_HY_BF16, 2>(p, groups, stream, a->pdl) : launch<FRT_HY_BF16, 1>(p, groups, stream, a->pdl); break;
    default: return 4;
  }
  return e == cudaSuccess ? 0 : 100 + (int)e;
}

// ---------------------------------------------------------------------------------------------------------------
// Repacking (run once at load). Source: row-major W [N, K] in the checkpoint layout:
//   NVFP4: packed [N, K/2] uint8 (low nibble = even column), scales [N, K/16] E4M3;
//   FP8:   [N, K] E4M3;  BF16: [N, K].
// ---------------------------------------------------------------------------------------------------------------
namespace frt_hybrid {
namespace {

// One thread per (tile, unit, lane): writes the lane's 16 bytes.
__global__ void repack_kernel(int fmt, const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int N, int K) {
  const int uk = fmt == FRT_HY_NVFP4 ? 64 : fmt == FRT_HY_FP8 ? 32 : 16;
  const int units = K / uk;
  const long total = (long)(N / 16) * units * 32;
  for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < total; i += (long)gridDim.x * blockDim.x) {
    const int lane = i & 31;
    const long tu = i >> 5;
    const int u = tu % units;
    const int tile = tu / units;
    const int g = lane >> 2, t = lane & 3;
    const int r0 = tile * 16 + g, r1 = r0 + 8;
    uint8_t out[16];
    if (fmt != FRT_HY_BF16) {
      // words: row r0 bytes [4t, 4t+4), r1 same, r0 bytes [16+4t, ..), r1 same of the unit's 32-byte row segment
      const size_t ld = fmt == FRT_HY_NVFP4 ? K / 2 : K;
      const uint8_t* a0 = src + (size_t)r0 * ld + (size_t)u * 32;
      const uint8_t* a1 = src + (size_t)r1 * ld + (size_t)u * 32;
      for (int j = 0; j < 4; ++j) {
        out[j] = a0[4 * t + j];
        out[4 + j] = a1[4 * t + j];
        out[8 + j] = a0[16 + 4 * t + j];
        out[12 + j] = a1[16 + 4 * t + j];
      }
    } else {
      const uint16_t* a0 = reinterpret_cast<const uint16_t*>(src) + (size_t)r0 * K;
      const uint16_t* a1 = reinterpret_cast<const uint16_t*>(src) + (size_t)r1 * K;
      const int k0 = u * 16 + 2 * t, k1 = k0 + 8;
      uint16_t v[8] = {a0[k0], a0[k0 + 1], a1[k0], a1[k0 + 1], a0[k1], a0[k1 + 1], a1[k1], a1[k1 + 1]};
      for (int j = 0; j < 8; ++j) { out[2 * j] = v[j] & 0xFF; out[2 * j + 1] = v[j] >> 8; }
    }
    uint4 val;
    memcpy(&val, out, 16);
    reinterpret_cast<uint4*>(dst)[i] = val;
  }
}

// NVFP4 scales [N, K/16] -> per (tile, unit) 64 bytes [row 0..15][4 blocks].
__global__ void repack_sf_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int N, int K) {
  const int units = K / 64;
  const long total = (long)(N / 16) * units * 64;
  for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < total; i += (long)gridDim.x * blockDim.x) {
    const int b = i & 3, row = (i >> 2) & 15;
    const long tu = i >> 6;
    const int u = tu % units, tile = tu / units;
    dst[i] = src[(size_t)(tile * 16 + row) * (K / 16) + u * 4 + b];
  }
}

}  // namespace
}  // namespace frt_hybrid

extern "C" int frt_hy_repack(int format, const void* src, const void* src_sf, void* dst, void* dst_sf, int N, int K,
                             cudaStream_t stream) {
  if (N % 16) return 1;
  repack_kernel<<<1024, 256, 0, stream>>>(format, static_cast<const uint8_t*>(src), static_cast<uint8_t*>(dst), N, K);
  if (format == FRT_HY_NVFP4)
    repack_sf_kernel<<<1024, 256, 0, stream>>>(static_cast<const uint8_t*>(src_sf), static_cast<uint8_t*>(dst_sf), N, K);
  return cudaGetLastError() == cudaSuccess ? 0 : 5;
}

// ---------------------------------------------------------------------------------------------------------------
// Unpack (for large-row products on dense BF16 GEMMs): units -> dense BF16 [N, K] of the exactly representable
// part (NVFP4: E2M1 x E4M3 block scale; FP8: E4M3; BF16: as is). The per-tensor scale is not applied.
// ---------------------------------------------------------------------------------------------------------------
namespace frt_hybrid {
namespace {

__global__ void unpack_kernel(int fmt, const uint8_t* __restrict__ src, const uint8_t* __restrict__ sf,
                              __nv_bfloat16* __restrict__ dst, int N, int K) {
  const int uk = fmt == FRT_HY_NVFP4 ? 64 : fmt == FRT_HY_FP8 ? 32 : 16;
  const int units = K / uk;
  const long total = (long)(N / 16) * units * 32;
  for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < total; i += (long)gridDim.x * blockDim.x) {
    const int lane = i & 31;
    const long tu = i >> 5;
    const int u = tu % units, tile = tu / units;
    const int g = lane >> 2, t = lane & 3;
    const int r0 = tile * 16 + g, r1 = r0 + 8;
    const uint4 q = reinterpret_cast<const uint4*>(src)[i];
    uint32_t a[4][4];
    if (fmt == FRT_HY_NVFP4) decode_unit<FRT_HY_NVFP4>(q, sf + (size_t)tu * 64, g, t, a);
    else if (fmt == FRT_HY_FP8) decode_unit<FRT_HY_FP8>(q, nullptr, g, t, a);
    else decode_unit<FRT_HY_BF16>(q, nullptr, g, t, a);
    const int ks = uk / 16;
    for (int s = 0; s < ks; ++s) {
      int k0, k1;  // element pairs of a[s][0] (row r0) / a[s][2]; rows r1 the same
      if (fmt == FRT_HY_NVFP4) { k0 = u * 64 + 8 * t + 2 * s; k1 = k0 + 32; }
      else if (fmt == FRT_HY_FP8) { k0 = u * 32 + 4 * t + 2 * s; k1 = k0 + 16; }
      else { k0 = u * 16 + 2 * t; k1 = k0 + 8; }
      *reinterpret_cast<uint32_t*>(dst + (size_t)r0 * K + k0) = a[s][0];
      *reinterpret_cast<uint32_t*>(dst + (size_t)r1 * K + k0) = a[s][1];
      *reinterpret_cast<uint32_t*>(dst + (size_t)r0 * K + k1) = a[s][2];
      *reinterpret_cast<uint32_t*>(dst + (size_t)r1 * K + k1) = a[s][3];
    }
  }
}

}  // namespace
}  // namespace frt_hybrid

extern "C" int frt_hy_unpack(int format, const void* w, const void* sf, void* dst, int N, int K, cudaStream_t stream) {
  unpack_kernel<<<2048, 256, 0, stream>>>(format, static_cast<const uint8_t*>(w), static_cast<const uint8_t*>(sf),
                                          static_cast<__nv_bfloat16*>(dst), N, K);
  return cudaGetLastError() == cudaSuccess ? 0 : 5;
}
