// SPDX-License-Identifier: Apache-2.0
//
// Rows GEMM: y[R, N] = x[R, K] . W[N, K]^T for R <= 16 rows (decode / verification), weight-only quantized W.
//
// W is repacked once at load into "units": 512 bytes that one warp turns into the A fragments of
// mma.m16n8k16 for 16 output features and unit_k reduction elements (NVFP4: 64, FP8: 32, BF16: 16). Lane
// (g = lane / 4, t = lane % 4) holds, per k-step s, the elements (row g | g+8) x (k 16s + 2t, +1 | 16s + 8 + 2t, +1)
// in the order of the a0..a3 registers. NVFP4 scales: per unit 64 bytes, [row 0..15][4 blocks of 16] E4M3.
// Dequantization is exact (E2M1 x E4M3 and E4M3 are BF16 values); the per-tensor scale multiplies the FP32
// accumulator. The activations go through shared memory (cp.async) and ldmatrix.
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

// Decode one unit (16 bytes of this lane, plus scales) into A fragments of unit_k / 16 k-steps.
template <int FMT>
__device__ __forceinline__ void decode_unit(const uint4 q, const uint8_t* sf_unit, int g, uint32_t a[][4]) {
  if constexpr (FMT == FRT_HY_NVFP4) {
    // 4 k-steps, each a 32-bit word: bytes [row g k(2t,2t+1)][row g+8 ..][row g k+8 ..][row g+8 k+8 ..]
    const uint32_t s0 = *reinterpret_cast<const uint32_t*>(sf_unit + g * 4);        // row g, blocks 0..3
    const uint32_t s1 = *reinterpret_cast<const uint32_t*>(sf_unit + (g + 8) * 4);  // row g+8
    const uint32_t words[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      uint32_t v[4];
      e2m1x8_to_bf16x2(words[s], v);
      // scales of block s for rows g and g+8 as BF16x2 broadcasts
      const float f0 = e4m3_to_f32((s0 >> (8 * s)) & 0xFF);
      const float f1 = e4m3_to_f32((s1 >> (8 * s)) & 0xFF);
      const uint32_t m0 = pack_bf16x2(f0, f0), m1 = pack_bf16x2(f1, f1);
      a[s][0] = bf16x2_mul(v[0], m0);
      a[s][1] = bf16x2_mul(v[1], m1);
      a[s][2] = bf16x2_mul(v[2], m0);
      a[s][3] = bf16x2_mul(v[3], m1);
    }
  } else if constexpr (FMT == FRT_HY_FP8) {
    // 2 k-steps, each 8 bytes: [row g k(2t,2t+1)] [row g+8 ..] [row g k+8 ..] [row g+8 k+8 ..] (2 bytes each)
    const uint32_t words[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      const uint32_t w0 = words[2 * s], w1 = words[2 * s + 1];
      a[s][0] = e4m3x2_to_bf16x2(prmt(w0, 0, 0x7170u));
      a[s][1] = e4m3x2_to_bf16x2(prmt(w0, 0, 0x7372u));
      a[s][2] = e4m3x2_to_bf16x2(prmt(w1, 0, 0x7170u));
      a[s][3] = e4m3x2_to_bf16x2(prmt(w1, 0, 0x7372u));
    }
  } else {
    a[0][0] = q.x;
    a[0][1] = q.y;
    a[0][2] = q.z;
    a[0][3] = q.w;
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
  {
    const int chunks_per_row = (nu * UK) / 8;
    const int total = p.R * chunks_per_row;
    for (int c = threadIdx.x; c < total; c += kThreads) {
      const int r = c / chunks_per_row, cc = c - r * chunks_per_row;
      cp_async16(sx + r * ldsx + cc * 8, p.x + (size_t)r * p.ldx + (size_t)u0 * UK + cc * 8);
    }
    cp_async_wait_all();
  }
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
          decode_unit<FMT>(q[i], st + (size_t)(u + i) * 64, g, a);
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
  for (int idx = threadIdx.x; idx < rows_here * p.R; idx += kThreads) {
    const int tk = idx / rows_here, row = blockIdx.x * kWarps * 16 + (idx - tk * rows_here);
    float v = 0.f;
    for (int s = 0; s < p.splits; ++s) v += __ldcg(p.partial + ((size_t)s * p.R + tk) * p.N + row);
    store_out(p, tk, row, v);
  }
  if (threadIdx.x == 0) p.counters[blockIdx.x] = 0;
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
  if (a->R < 1 || a->R > 16 || a->N % 16 || a->units_per_split < 1) return 1;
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
    if (fmt == FRT_HY_NVFP4) {
      // per k-step s (4): bytes [r0 k 16s+2t][r1 ..][r0 k 16s+8+2t][r1 ..]; one byte = 2 codes (cols 2j, 2j+1)
      const size_t ld = K / 2;
      for (int s = 0; s < 4; ++s) {
        const int k0 = u * 64 + 16 * s + 2 * t, k1 = k0 + 8;
        out[4 * s + 0] = src[r0 * ld + k0 / 2];
        out[4 * s + 1] = src[r1 * ld + k0 / 2];
        out[4 * s + 2] = src[r0 * ld + k1 / 2];
        out[4 * s + 3] = src[r1 * ld + k1 / 2];
      }
    } else if (fmt == FRT_HY_FP8) {
      for (int s = 0; s < 2; ++s) {
        const int k0 = u * 32 + 16 * s + 2 * t, k1 = k0 + 8;
        const uint8_t* a0 = src + (size_t)r0 * K;
        const uint8_t* a1 = src + (size_t)r1 * K;
        out[8 * s + 0] = a0[k0]; out[8 * s + 1] = a0[k0 + 1];
        out[8 * s + 2] = a1[k0]; out[8 * s + 3] = a1[k0 + 1];
        out[8 * s + 4] = a0[k1]; out[8 * s + 5] = a0[k1 + 1];
        out[8 * s + 6] = a1[k1]; out[8 * s + 7] = a1[k1 + 1];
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
    if (fmt == FRT_HY_NVFP4) decode_unit<FRT_HY_NVFP4>(q, sf + (size_t)tu * 64, g, a);
    else if (fmt == FRT_HY_FP8) decode_unit<FRT_HY_FP8>(q, nullptr, g, a);
    else decode_unit<FRT_HY_BF16>(q, nullptr, g, a);
    const int ks = uk / 16;
    for (int s = 0; s < ks; ++s) {
      const int k0 = u * uk + 16 * s + 2 * t, k1 = k0 + 8;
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
