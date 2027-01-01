// SPDX-License-Identifier: Apache-2.0
//
// Long rows (prefill) through cuBLASLt on the weights' checkpoint layout: [N, K] row-major (NVFP4 packed [N, K/2],
// low nibble = even element, block scales in the 128 x 4 tiled layout; FP8 E4M3; BF16).
//
// frt_hy_lt_quant: activations quantized for block-scaled GEMMs. NVFP4: global s = amax / (448 * 6) over the tensor
//   (two passes: row amax, then every block reduces the row maxima itself, so the result does not depend on
//   scheduling) and E4M3 scales of 16 elements; FP8: MXFP8, a power-of-two (UE8M0) scale per 32 elements, the
//   smallest that keeps the block within E4M3 (s = 1). The same pass writes the GEMMs' scalar multipliers
//   alpha[i] = s * seg_scale[i] (one per weight segment; cuBLASLt on sm_120 takes no per-channel alpha). FP8
//   weights keep their per-tensor scale (alpha) and run as MXFP8 with unit block scales (UE8M0 127).
// frt_hy_lt_gemm: y[M, N] = alpha * (x . w^T) (+ y), FP32 accumulate, BF16 or FP32 out (alpha: device scalar).
//   Plans (descriptors and the heuristic's first algorithm) are cached per shape; the heuristic is deterministic,
//   so is the algorithm. frt_hy_lt_table names other algorithms per shape: a file's text, not a measurement made at
//   start, so every process runs the same ones.
// frt_hy_rowscale_out: y = acc[m][n] * rs[n] (BF16, BF16 added to y, or FP32): per-row weight scales after an
//   FP32-output GEMM.
#include <cublasLt.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/hybrid_sm120.h"
#include "hybrid_sm120/launch.cuh"

namespace frt_hybrid {
namespace {

__global__ void __launch_bounds__(256) amax_rows_kernel(const __nv_bfloat16* __restrict__ x, int ldx, int K,
                                                        float* __restrict__ rmax) {
  __shared__ float red[8];
  pdl_wait();
  const __nv_bfloat16* row = x + (size_t)blockIdx.x * ldx;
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
  if (threadIdx.x == 0) {
    float m = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) m = fmaxf(m, red[i]);
    rmax[blockIdx.x] = m;
  }
}

// grid: rows (NVFP4: padded to 128; the padding rows write zero block scales)
// STATIC (NVFP4): the global scale is the calibrated device scalar *gscale (a checkpoint's input_scale), not the
// tensor's amax / (448 * 6); block scales saturate to E4M3 like the calibrated W4A4 path
template <int FMT, bool STATIC = false>
__global__ void __launch_bounds__(256) lt_quant_kernel(const __nv_bfloat16* __restrict__ x, int ldx, int M, int K,
                                                       const float* __restrict__ rmax, uint8_t* __restrict__ xq,
                                                       uint8_t* __restrict__ xsf, int kb_tiles,
                                                       float* __restrict__ xscale, float4 seg_scale,
                                                       float* __restrict__ alpha,
                                                       const float* __restrict__ gscale = nullptr) {
  __shared__ float red[8];
  pdl_wait_only();
  const int r = blockIdx.x;
  float s = 1.f;   // MXFP8: no tensor scale (the block scales carry it all)
  if constexpr (STATIC) {
    s = *gscale;
  } else if constexpr (FMT == FRT_HY_NVFP4) {
    float mx = 0.f;
    for (int i = threadIdx.x; i < M; i += 256) mx = fmaxf(mx, rmax[i]);
    mx = warp_max(mx);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = mx;
    __syncthreads();
    mx = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) mx = fmaxf(mx, red[i]);
    s = mx > 0.f ? mx / (448.f * 6.f) : 1.f;
  }
  if (r == 0 && threadIdx.x == 0) {
    xscale[0] = s;
    if (alpha) {
      alpha[0] = s * seg_scale.x;
      alpha[1] = s * seg_scale.y;
      alpha[2] = s * seg_scale.z;
      alpha[3] = s * seg_scale.w;
    }
  }
  const __nv_bfloat16* row = x + (size_t)r * ldx;
  if constexpr (FMT == FRT_HY_FP8) {
    // one 32-element block per thread per iteration
    for (int b = threadIdx.x; b < K / 32; b += 256) {
      if (r >= M) {
        xsf[sf_offset(r, b, kb_tiles)] = 127;
        continue;
      }
      uint32_t w[16];
      float bm = 0.f;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const uint4 v = *reinterpret_cast<const uint4*>(row + b * 32 + 8 * q);
        w[4 * q] = v.x; w[4 * q + 1] = v.y; w[4 * q + 2] = v.z; w[4 * q + 3] = v.w;
      }
#pragma unroll
      for (int k = 0; k < 16; ++k) bm = fmaxf(bm, fmaxf(fabsf(bf16lo(w[k])), fabsf(bf16hi(w[k]))));
      // smallest power of two 2^e with bm / 2^e <= 448
      int e = bm > 0.f ? (int)ceilf(log2f(bm / 448.f)) : -127;
      if (bm > 0.f && ldexpf(448.f, e - 1) >= bm) e -= 1;   // log2f rounding guard
      if (bm > 0.f && ldexpf(448.f, e) < bm) e += 1;
      e = max(-127, min(127, e));
      const float inv = ldexpf(1.f, -e);
      uint32_t o[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const uint32_t a0 = cvt_e4m3(bf16lo(w[2 * k]) * inv), a1 = cvt_e4m3(bf16hi(w[2 * k]) * inv);
        const uint32_t a2 = cvt_e4m3(bf16lo(w[2 * k + 1]) * inv), a3 = cvt_e4m3(bf16hi(w[2 * k + 1]) * inv);
        o[k] = a0 | (a1 << 8) | (a2 << 16) | (a3 << 24);
      }
      uint4* dst = reinterpret_cast<uint4*>(xq + (size_t)r * K + b * 32);
      dst[0] = make_uint4(o[0], o[1], o[2], o[3]);
      dst[1] = make_uint4(o[4], o[5], o[6], o[7]);
      xsf[sf_offset(r, b, kb_tiles)] = (uint8_t)(e + 127);
    }
  } else {
    for (int b = threadIdx.x; b < K / 16; b += 256) {
      if (r >= M) {
        xsf[sf_offset(r, b, kb_tiles)] = 0;
        continue;
      }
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
      const uint8_t sq = cvt_e4m3(bm / 6.f / s);
      const float sd = e4m3_to_f32(sq) * s;
      const float inv = sd > 0.f ? 1.f / sd : 0.f;
#pragma unroll
      for (int k = 0; k < 16; ++k) v[k] *= inv;
      const uint32_t q0 = cvt_e2m1x8(v), q1 = cvt_e2m1x8(v + 8);
      *reinterpret_cast<uint2*>(xq + (size_t)r * (K / 2) + b * 8) = make_uint2(q0, q1);
      xsf[sf_offset(r, b, kb_tiles)] = sq;
    }
  }
}

// MLP activation straight into the static-scale NVFP4 operand of the down projection: per 16-element block the
// values bf16(bf16(bf16(silu(g)) * u) * pqs) of silu_mul_scale_kernel, quantized as lt_quant_kernel<NVFP4, true>
// (the BF16 activation never goes to memory). grid: rows padded to 128 (padding rows: zero block scales).
__global__ void __launch_bounds__(256) silu_mul_quant_static_kernel(const __nv_bfloat16* __restrict__ gu, int ldg,
                                                                    const __nv_bfloat16* __restrict__ pqs, int M,
                                                                    int I, const float* __restrict__ gscale,
                                                                    uint8_t* __restrict__ xq, uint8_t* __restrict__ xsf,
                                                                    int kb_tiles, float* __restrict__ xscale,
                                                                    float4 seg_scale, float* __restrict__ alpha) {
  pdl_wait_only();
  const int r = blockIdx.x;
  const float s = *gscale;
  if (r == 0 && threadIdx.x == 0) {
    xscale[0] = s;
    alpha[0] = s * seg_scale.x;
    alpha[1] = s * seg_scale.y;
    alpha[2] = s * seg_scale.z;
    alpha[3] = s * seg_scale.w;
  }
  const __nv_bfloat16* row = gu + (size_t)r * ldg;
  for (int b = threadIdx.x; b < I / 16; b += 256) {
    if (r >= M) {
      xsf[sf_offset(r, b, kb_tiles)] = 0;
      continue;
    }
    uint32_t gw[8], uw[8], sw[8];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint4 g4 = *reinterpret_cast<const uint4*>(row + b * 16 + 8 * h);
      const uint4 u4 = *reinterpret_cast<const uint4*>(row + I + b * 16 + 8 * h);
      const uint4 s4 = *reinterpret_cast<const uint4*>(pqs + b * 16 + 8 * h);
      gw[4 * h] = g4.x; gw[4 * h + 1] = g4.y; gw[4 * h + 2] = g4.z; gw[4 * h + 3] = g4.w;
      uw[4 * h] = u4.x; uw[4 * h + 1] = u4.y; uw[4 * h + 2] = u4.z; uw[4 * h + 3] = u4.w;
      sw[4 * h] = s4.x; sw[4 * h + 1] = s4.y; sw[4 * h + 2] = s4.z; sw[4 * h + 3] = s4.w;
    }
    float v[16];
    float bm = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float g0 = bf16lo(gw[k]), g1 = bf16hi(gw[k]);
      const float s0 = round_bf16(g0 / (1.f + expf(-g0))), s1 = round_bf16(g1 / (1.f + expf(-g1)));
      const float m0 = round_bf16(s0 * bf16lo(uw[k])), m1 = round_bf16(s1 * bf16hi(uw[k]));
      v[2 * k] = round_bf16(m0 * bf16lo(sw[k]));
      v[2 * k + 1] = round_bf16(m1 * bf16hi(sw[k]));
      bm = fmaxf(bm, fmaxf(fabsf(v[2 * k]), fabsf(v[2 * k + 1])));
    }
    const uint8_t sq = cvt_e4m3(bm / 6.f / s);
    const float sd = e4m3_to_f32(sq) * s;
    const float inv = sd > 0.f ? 1.f / sd : 0.f;
#pragma unroll
    for (int k = 0; k < 16; ++k) v[k] *= inv;
    const uint32_t q0 = cvt_e2m1x8(v), q1 = cvt_e2m1x8(v + 8);
    *reinterpret_cast<uint2*>(xq + (size_t)r * (I / 2) + b * 8) = make_uint2(q0, q1);
    xsf[sf_offset(r, b, kb_tiles)] = sq;
  }
}

// MXFP8 operand of BF16 rows [M, K] (K % 32 == 0), the values of lt_quant_kernel<FP8>: warp per row, lanes over the
// 32-element blocks (lt_quant_kernel keeps one row per 256 threads: K / 32 of them busy). grid: rows padded to 128
// / 8; padding rows get unit scales.
__global__ void __launch_bounds__(256) quant_mx8_kernel(const __nv_bfloat16* __restrict__ x, int ldx, int M, int K,
                                                        uint8_t* __restrict__ xq, uint8_t* __restrict__ xsf,
                                                        int kb_tiles) {
  pdl_wait_only();
  const int r = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  const __nv_bfloat16* row = x + (size_t)r * ldx;
  for (int b = lane; b < K / 32; b += 32) {
    if (r >= M) {
      xsf[sf_offset(r, b, kb_tiles)] = 127;
      continue;
    }
    uint32_t w[16];
    float bm = 0.f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const uint4 v = *reinterpret_cast<const uint4*>(row + b * 32 + 8 * q);
      w[4 * q] = v.x; w[4 * q + 1] = v.y; w[4 * q + 2] = v.z; w[4 * q + 3] = v.w;
    }
#pragma unroll
    for (int k = 0; k < 16; ++k) bm = fmaxf(bm, fmaxf(fabsf(bf16lo(w[k])), fabsf(bf16hi(w[k]))));
    int e = bm > 0.f ? (int)ceilf(log2f(bm / 448.f)) : -127;
    if (bm > 0.f && ldexpf(448.f, e - 1) >= bm) e -= 1;
    if (bm > 0.f && ldexpf(448.f, e) < bm) e += 1;
    e = max(-127, min(127, e));
    const float inv = ldexpf(1.f, -e);
    uint32_t o[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const uint32_t a0 = cvt_e4m3(bf16lo(w[2 * k]) * inv), a1 = cvt_e4m3(bf16hi(w[2 * k]) * inv);
      const uint32_t a2 = cvt_e4m3(bf16lo(w[2 * k + 1]) * inv), a3 = cvt_e4m3(bf16hi(w[2 * k + 1]) * inv);
      o[k] = a0 | (a1 << 8) | (a2 << 16) | (a3 << 24);
    }
    uint4* dst = reinterpret_cast<uint4*>(xq + (size_t)r * K + b * 32);
    dst[0] = make_uint4(o[0], o[1], o[2], o[3]);
    dst[1] = make_uint4(o[4], o[5], o[6], o[7]);
    xsf[sf_offset(r, b, kb_tiles)] = (uint8_t)(e + 127);
  }
}

// y[m][n] = bf16(y[m][n] * rs[n]) in place (BF16-output GEMM, per-row weight scales after it: one more BF16
// rounding than rowscale_out, half its traffic). 8 columns per thread.
__global__ void __launch_bounds__(256) rowscale_bf16_kernel(__nv_bfloat16* __restrict__ y, int ldy, int N,
                                                            const float* __restrict__ rs) {
  pdl_wait();
  const int m = blockIdx.y;
  for (int n = (blockIdx.x * 256 + threadIdx.x) * 8; n < N; n += gridDim.x * 256 * 8) {
    uint4* p = reinterpret_cast<uint4*>(y + (size_t)m * ldy + n);
    const uint4 v = *p;
    const float4 s0 = *reinterpret_cast<const float4*>(rs + n), s1 = *reinterpret_cast<const float4*>(rs + n + 4);
    *p = make_uint4(pack_bf16x2(bf16lo(v.x) * s0.x, bf16hi(v.x) * s0.y), pack_bf16x2(bf16lo(v.y) * s0.z, bf16hi(v.y) * s0.w),
                    pack_bf16x2(bf16lo(v.z) * s1.x, bf16hi(v.z) * s1.y), pack_bf16x2(bf16lo(v.w) * s1.z, bf16hi(v.w) * s1.w));
  }
}

// mode: 0 y = bf16(v), 1 y = bf16(y + v), 2 y = v (FP32 y)
__global__ void __launch_bounds__(256) rowscale_out_kernel(const float* __restrict__ acc, int N,
                                                           const float* __restrict__ rs, void* __restrict__ y,
                                                           int ldy, int mode) {
  pdl_wait();
  const int m = blockIdx.y;
  for (int n = blockIdx.x * 256 + threadIdx.x; n < N; n += gridDim.x * 256) {
    float v = acc[(size_t)m * N + n] * rs[n];
    if (mode == 2) {
      reinterpret_cast<float*>(y)[(size_t)m * ldy + n] = v;
      continue;
    }
    __nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(y) + (size_t)m * ldy + n;
    if (mode == 1) v += bf2f(*yb);
    *yb = __float2bfloat16_rn(v);
  }
}

// ------------------------------------------------------------------------------------------------- cuBLASLt
struct Plan {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
  cublasLtMatmulAlgo_t algo;
};

// One line of an algorithm table (frt_hy_lt_table): the algorithm of the products of this format, N, K and output kind
// at rows lo .. hi. The library's own descriptor is its identity: 64 bytes the library documents as storable for use
// with the same library version (an index into the heuristic's list is not: the list follows the row count).
struct TableEntry {
  int format, N, K, kind, lo, hi;
  size_t version;
  cublasLtMatmulAlgo_t algo;
  bool told = false;   // its refusal has been reported
};

// output kind of a call: bit 0 FP32 output, bit 1 accumulate, bits 2.. bias (1) / bias + GELU (2)
int kind_of(const frt_hy_lt_gemm_args& a) {
  return (a.out_f32 ? 1 : 0) | (a.accumulate ? 2 : 0) | ((a.bias ? 1 + (a.gelu ? 1 : 0) : 0) << 2);
}

struct Lt {
  std::vector<TableEntry> table;
  long long table_plans = 0, table_refused = 0;
  std::mutex mu;
  cublasLtHandle_t h = nullptr;
  void* ws = nullptr;
  float* consts = nullptr;  // device {0, 1}: beta
  size_t ws_bytes = 32u << 20;
  std::unordered_map<std::string, Plan> plans;
};

Lt& lt() {
  static Lt s;
  return s;
}

// Block-scaled GEMMs (NVFP4, MXFP8) came with cuBLAS 12.9; an older library plans BF16 problems only
// (frt_hy_lt_gemm returns 27 for the other formats).
#if CUBLAS_VER_MAJOR > 12 || (CUBLAS_VER_MAJOR == 12 && CUBLAS_VER_MINOR >= 9)
#define FRT_LT_BLOCK_SCALED 1
#else
#define FRT_LT_BLOCK_SCALED 0
#endif

cudaDataType_t dtype_of(int fmt) {
#if FRT_LT_BLOCK_SCALED
  return fmt == FRT_HY_NVFP4 ? CUDA_R_4F_E2M1 : fmt == FRT_HY_FP8 ? CUDA_R_8F_E4M3 : CUDA_R_16BF;
#else
  (void)fmt;
  return CUDA_R_16BF;
#endif
}

#define LT_OK(x)                     \
  do {                               \
    if ((x) != CUBLAS_STATUS_SUCCESS) \
      return nullptr;                \
  } while (0)

// The attributes a reader can tell an algorithm by: id, tile, stages, split K, reduction, CTA swizzling, inner shape,
// cluster shape (-1: the library does not say)
void algo_attrs(const cublasLtMatmulAlgo_t& algo, int out[8]) {
  static const cublasLtMatmulAlgoConfigAttributes_t at[8] = {
      CUBLASLT_ALGO_CONFIG_ID, CUBLASLT_ALGO_CONFIG_TILE_ID, CUBLASLT_ALGO_CONFIG_STAGES_ID,
      CUBLASLT_ALGO_CONFIG_SPLITK_NUM, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING,
      (cublasLtMatmulAlgoConfigAttributes_t)7, (cublasLtMatmulAlgoConfigAttributes_t)8};   // (newer headers name these)
  for (int i = 0; i < 8; ++i) {
    size_t w;
    out[i] = 0;   // (some attributes are 2 bytes wide)
    if (cublasLtMatmulAlgoConfigGetAttribute(&algo, at[i], &out[i], sizeof(int), &w) != CUBLAS_STATUS_SUCCESS) {
      out[i] = 0;
      if (cublasLtMatmulAlgoConfigGetAttribute(&algo, at[i], &out[i], sizeof(uint16_t), &w) != CUBLAS_STATUS_SUCCESS)
        out[i] = -1;
    }
  }
}

// The table's algorithm for this problem, when it names one that this library runs here; an entry the library does not
// take is reported on stderr (once) and counted, and the caller keeps its own algorithm.
void take_table(const frt_hy_lt_gemm_args& a, Plan& p) {
  Lt& L = lt();
  for (TableEntry& e : L.table) {
    if (e.format != a.format || e.N != a.N || e.K != a.K || e.kind != kind_of(a) || a.M < e.lo || a.M > e.hi) continue;
    char why[96] = "";
    cublasLtMatmulHeuristicResult_t chk = {};
    int at[8];
    algo_attrs(e.algo, at);
    if (e.version != cublasLtGetVersion()) {
      snprintf(why, sizeof why, "recorded with cuBLASLt %zu, this is %zu", e.version, cublasLtGetVersion());
    } else if (a.split_k < 0 && at[3] != 1) {
      snprintf(why, sizeof why, "it splits K %d ways, the call asks for one accumulator", at[3]);
    } else {
      const cublasStatus_t st = cublasLtMatmulAlgoCheck(L.h, p.op, p.la, p.lb, p.lc, p.lc, &e.algo, &chk);
      if (st != CUBLAS_STATUS_SUCCESS || chk.state != CUBLAS_STATUS_SUCCESS)
        snprintf(why, sizeof why, "the library does not take it (status %d, state %d)", (int)st, (int)chk.state);
      else if (chk.workspaceSize > L.ws_bytes)
        snprintf(why, sizeof why, "it needs %zu bytes of workspace", chk.workspaceSize);
    }
    if (why[0]) {
      ++L.table_refused;
      if (!e.told)
        fprintf(stderr, "frt_hy_lt_gemm: the algorithm table's entry for format %d N %d K %d kind %d rows %d..%d is not "
                "used, the library's own choice runs: %s\n", e.format, e.N, e.K, e.kind, e.lo, e.hi, why);
      e.told = true;
      return;
    }
    p.algo = e.algo;
    ++L.table_plans;
    return;
  }
}

Plan* plan_for(const frt_hy_lt_gemm_args& a, std::vector<cublasLtMatmulHeuristicResult_t>* offered = nullptr) {
  Lt& L = lt();
  char key[160];
  snprintf(key, sizeof key, "%d/%d/%d/%d/%d/%d/%d/%d/%d/%d/%d", a.format, a.M, a.N, a.K, a.ldx, a.ldy, a.out_f32,
           a.accumulate, a.alpha_vec ? 1 : 0, a.bias ? 1 + (a.gelu ? 1 : 0) : 0, a.split_k);
  auto it = L.plans.find(key);
  if (it != L.plans.end() && !offered) return &it->second;
  Plan p;
  LT_OK(cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
  LT_OK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta));
  LT_OK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb));
  const cublasLtPointerMode_t pm =
      a.alpha_vec ? CUBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_HOST : CUBLASLT_POINTER_MODE_DEVICE;
  LT_OK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pm, sizeof pm));
  if (a.bias) {
    const cublasLtEpilogue_t ep = a.gelu ? CUBLASLT_EPILOGUE_GELU_BIAS : CUBLASLT_EPILOGUE_BIAS;
    const cudaDataType_t bt = CUDA_R_16BF;
    LT_OK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof ep));
    LT_OK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bt, sizeof bt));
    const void* dummy = L.ws;
    LT_OK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &dummy, sizeof dummy));
  }
#if FRT_LT_BLOCK_SCALED
  if (a.format != FRT_HY_BF16) {
    const cublasLtMatmulMatrixScale_t sm =
        a.format == FRT_HY_NVFP4 ? CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3 : CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    LT_OK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof sm));
    LT_OK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof sm));
    // placeholders so the heuristic sees a scaled problem; the real pointers are set per call
    const void* dummy = L.ws;
    LT_OK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dummy, sizeof dummy));
    LT_OK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dummy, sizeof dummy));
  }
#endif
  const cudaDataType_t t = dtype_of(a.format);
  const int ldb = a.format == FRT_HY_BF16 ? a.ldx : a.K;
  LT_OK(cublasLtMatrixLayoutCreate(&p.la, t, a.K, a.N, a.K));
  LT_OK(cublasLtMatrixLayoutCreate(&p.lb, t, a.K, a.M, ldb));
  LT_OK(cublasLtMatrixLayoutCreate(&p.lc, a.out_f32 ? CUDA_R_32F : CUDA_R_16BF, a.N, a.M, a.ldy));
  cublasLtMatmulPreference_t pref;
  LT_OK(cublasLtMatmulPreferenceCreate(&pref));
  LT_OK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &L.ws_bytes,
                                             sizeof L.ws_bytes));
  if (offered) {   // frt_hy_lt_candidates: the heuristic's list, nothing planned
    int m = 0;
    const cublasStatus_t so = cublasLtMatmulAlgoGetHeuristic(L.h, p.op, p.la, p.lb, p.lc, p.lc, pref,
                                                             (int)offered->size(), offered->data(), &m);
    offered->resize(so == CUBLAS_STATUS_SUCCESS ? m : 0);
    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatmulDescDestroy(p.op);
    for (auto l : {p.la, p.lb, p.lc}) cublasLtMatrixLayoutDestroy(l);
    return nullptr;
  }
  cublasLtMatmulHeuristicResult_t res[16];
  int n = 0;
  const cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(L.h, p.op, p.la, p.lb, p.lc, p.lc, pref, 16, res, &n);
  cublasLtMatmulPreferenceDestroy(pref);
  if (st != CUBLAS_STATUS_SUCCESS || n < 1) return nullptr;
  int pick = 0;
  // narrow outputs (N <= 4096) over many rows: 128 x 128 tiles make ~1.5 waves on 170 SMs;
  // the first split-K candidate (FP32 partial sums, deterministic reduction) is 7-13% faster there (959 rows:
  // NVFP4 4096 x 12288 101.3 -> 88.2 us, FP8 4096 x 4096 64.4 -> 60.0; vision fc2 1152 x 4352 at 3192 rows 70.0 -> 58.9)
  // split_k 2 (Thor, whose heuristic offers no split-K algorithm for these shapes): the second result instead, a
  // narrower-tile kernel (920 rows: NVFP4 4096 x 12288 265.8 -> 226.9 us, FP8 4096 x 4096 141.3 -> 114.9; vision fc2
  // at 3192 rows 138.9 -> 116.0)
  if (a.split_k == 2 && a.N <= 4096 && a.K >= 4096 && a.M >= 256 && n > 1) pick = 1;
  if (a.split_k == 1 && a.N <= 4096 && a.K >= 4096 && a.M >= 256) {   // (short K, e.g. the vision qkv, is slower)
    for (int i = 0; i < n; ++i) {
      int sk = 1;
      size_t w;
      cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof sk, &w);
      if (sk != 1 && res[i].workspaceSize <= L.ws_bytes) { pick = i; break; }
    }
  }
  p.algo = res[pick < n ? pick : 0].algo;
  // split_k < 0: never split K -- one FP32 accumulator per output. On SM 8.0 the heuristic's first results for BF16
  // narrow outputs over a long K (N 4096, K 12288), and all of them at a few rows, split K and add partial sums
  // rounded to the output type (40% of the BF16 outputs then differ from the single-accumulator product). The first
  // result is taken with its split count set to 1 (checked by the library), else the next one.
  if (a.split_k < 0) {
    bool found = false;
    for (int i = 0; i < n && !found; ++i) {
      cublasLtMatmulAlgo_t algo = res[i].algo;
      const int one = 1, none = CUBLASLT_REDUCTION_SCHEME_NONE;
      cublasLtMatmulHeuristicResult_t chk;
      if (cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &one, sizeof one) ||
          cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &none, sizeof none))
        continue;
      if (cublasLtMatmulAlgoCheck(L.h, p.op, p.la, p.lb, p.lc, p.lc, &algo, &chk) != CUBLAS_STATUS_SUCCESS ||
          chk.state != CUBLAS_STATUS_SUCCESS || chk.workspaceSize > L.ws_bytes)
        continue;
      p.algo = algo;
      found = true;
    }
    if (!found) return nullptr;
  }
  if (!L.table.empty()) take_table(a, p);
  return &(L.plans[key] = p);
}

// the library's handle, workspace and constants, on the first call (L.mu held)
int open_lt(Lt& L) {
  if (L.h) return 0;
  if (cublasLtCreate(&L.h) != CUBLAS_STATUS_SUCCESS) return 20;
  if (cudaMalloc(&L.ws, L.ws_bytes) != cudaSuccess) return 21;
  const float c[2] = {0.f, 1.f};
  if (cudaMalloc(&L.consts, sizeof c) != cudaSuccess) return 21;
  if (cudaMemcpy(L.consts, c, sizeof c, cudaMemcpyHostToDevice) != cudaSuccess) return 21;
  return 0;
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

extern "C" {

int frt_hy_lt_quant(int format, const void* x, int ldx, int M, int K, float* rmax, void* xq, void* xsf,
                    float* xscale, const float* seg_scale, float* alpha, cudaStream_t s, int pdl) {
  float4 ss = make_float4(1.f, 1.f, 1.f, 1.f);
  if (seg_scale) ss = make_float4(seg_scale[0], seg_scale[1], seg_scale[2], seg_scale[3]);
  if (K % 16 || ldx % 8 || M < 1 || (format != FRT_HY_NVFP4 && format != FRT_HY_FP8)) return 1;
  const int Mp = (M + 127) / 128 * 128;
  if (format == FRT_HY_FP8) {   // MXFP8: block scales only, no row maxima pass
    if (K % 32) return 1;
    return rc_of(launch_k(lt_quant_kernel<FRT_HY_FP8>, dim3(Mp), dim3(256), 0, s, pdl, (const __nv_bfloat16*)x, ldx, M,
                          K, (const float*)nullptr, (uint8_t*)xq, (uint8_t*)xsf, (K / 32 + 3) / 4, xscale, ss, alpha,
                          (const float*)nullptr));
  }
  int rc = rc_of(launch_k(amax_rows_kernel, dim3(M), dim3(256), 0, s, pdl, (const __nv_bfloat16*)x, ldx, K, rmax));
  if (rc) return rc;
  const int kb_tiles = (K / 16 + 3) / 4;
  return rc_of(launch_k(lt_quant_kernel<FRT_HY_NVFP4>, dim3(Mp), dim3(256), 0, s, pdl, (const __nv_bfloat16*)x, ldx,
                        M, K, (const float*)rmax, (uint8_t*)xq, (uint8_t*)xsf, kb_tiles, xscale, ss, alpha,
                        (const float*)nullptr));
}

int frt_hy_lt_quant_static(const void* x, int ldx, int M, int K, const float* gscale, void* xq, void* xsf,
                           float* xscale, const float* seg_scale, float* alpha, cudaStream_t s, int pdl) {
  float4 ss = make_float4(1.f, 1.f, 1.f, 1.f);
  if (seg_scale) ss = make_float4(seg_scale[0], seg_scale[1], seg_scale[2], seg_scale[3]);
  if (K % 16 || ldx % 8 || M < 1 || !gscale) return 1;
  const int Mp = (M + 127) / 128 * 128;
  const int kb_tiles = (K / 16 + 3) / 4;
  return rc_of(launch_k(lt_quant_kernel<FRT_HY_NVFP4, true>, dim3(Mp), dim3(256), 0, s, pdl, (const __nv_bfloat16*)x,
                        ldx, M, K, (const float*)nullptr, (uint8_t*)xq, (uint8_t*)xsf, kb_tiles, xscale, ss, alpha,
                        gscale));
}

int frt_hy_silu_mul_quant_static(const void* gu, int ldg, const void* pqs, int M, int I, const float* gscale, void* xq,
                                 void* xsf, float* xscale, const float* seg_scale, float* alpha, cudaStream_t s,
                                 int pdl) {
  float4 ss = make_float4(1.f, 1.f, 1.f, 1.f);
  if (seg_scale) ss = make_float4(seg_scale[0], seg_scale[1], seg_scale[2], seg_scale[3]);
  if (I % 16 || ldg % 8 || M < 1 || !gscale || !alpha) return 1;
  const int Mp = (M + 127) / 128 * 128;
  const int kb_tiles = (I / 16 + 3) / 4;
  return rc_of(launch_k(silu_mul_quant_static_kernel, dim3(Mp), dim3(256), 0, s, pdl, (const __nv_bfloat16*)gu, ldg,
                        (const __nv_bfloat16*)pqs, M, I, gscale, (uint8_t*)xq, (uint8_t*)xsf, kb_tiles, xscale, ss,
                        alpha));
}

int frt_hy_quant_mx8(const void* x, int ldx, int M, int K, void* xq, void* xsf, cudaStream_t s, int pdl) {
  if (K % 32 || ldx % 8 || M < 1) return 1;
  const int Mp = (M + 127) / 128 * 128;
  return rc_of(launch_k(quant_mx8_kernel, dim3(Mp / 8), dim3(256), 0, s, pdl, (const __nv_bfloat16*)x, ldx, M, K,
                        (uint8_t*)xq, (uint8_t*)xsf, (K / 32 + 3) / 4));
}

int frt_hy_lt_gemm(const frt_hy_lt_gemm_args* a, cudaStream_t s) {
  Lt& L = lt();
  std::lock_guard<std::mutex> g(L.mu);
  if (const int rc = open_lt(L)) return rc;
  if (a->bias && a->out_f32) return 25;
  if (!FRT_LT_BLOCK_SCALED && a->format != FRT_HY_BF16) return 27;
  Plan* p = plan_for(*a);
  if (!p) return 22;
  if (a->bias &&
      cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &a->bias, sizeof a->bias))
    return 23;
#if FRT_LT_BLOCK_SCALED
  if (a->format != FRT_HY_BF16) {
    if (!a->w_sf || !a->x_sf) return 24;
    if (cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a->w_sf, sizeof a->w_sf) ||
        cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &a->x_sf, sizeof a->x_sf))
      return 23;
  }
#endif
  if (a->bias && cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &a->bias, sizeof a->bias))
    return 23;
  static const float host_beta[2] = {0.f, 1.f};
  const float* beta = a->alpha_vec ? host_beta + (a->accumulate ? 1 : 0) : L.consts + (a->accumulate ? 1 : 0);
  // a caller-owned workspace no smaller than the one the algorithm was chosen for (the library's)
  void* ws = a->ws && a->ws_bytes >= (long long)L.ws_bytes ? a->ws : L.ws;
  if (a->ws && ws != a->ws) return 26;
  const cublasStatus_t st = cublasLtMatmul(L.h, p->op, a->alpha_vec ? a->alpha_vec : a->alpha, a->w, p->la, a->x,
                                           p->lb, beta, a->y, p->lc, a->y, p->lc, &p->algo, ws, L.ws_bytes, s);
  return st == CUBLAS_STATUS_SUCCESS ? 0 : 30 + (int)st;
}

// The algorithm table of frt_hy_lt_gemm: text, one product a line,
//   algo <format> <N> <K> <kind> <rows lo> <rows hi> <cuBLASLt version> <8 hexadecimal words of the descriptor> [...]
// (kind: kind_of above; what follows the descriptor and lines starting with # are for the reader). The first line that
// covers a call names its algorithm. Null or an empty text: no table. Returns the entries read, or -(line) of the first
// malformed one (the table is then empty). Plans made before are made again.
int frt_hy_lt_table(const char* text) {
  Lt& L = lt();
  std::lock_guard<std::mutex> g(L.mu);
  for (auto& kv : L.plans) {
    cublasLtMatmulDescDestroy(kv.second.op);
    for (auto l : {kv.second.la, kv.second.lb, kv.second.lc}) cublasLtMatrixLayoutDestroy(l);
  }
  L.plans.clear();
  L.table.clear();
  L.table_plans = L.table_refused = 0;
  int line = 0;
  for (const char* s = text; s && *s;) {
    const char* end = strchr(s, '\n');
    std::string t(s, end ? (size_t)(end - s) : strlen(s));
    s = end ? end + 1 : s + t.size();
    ++line;
    const size_t b = t.find_first_not_of(" \t\r");
    if (b == std::string::npos || t[b] == '#') continue;
    TableEntry e;
    unsigned long long w[8];
    if (sscanf(t.c_str() + b, "algo %d %d %d %d %d %d %zu %llx %llx %llx %llx %llx %llx %llx %llx", &e.format, &e.N, &e.K,
               &e.kind, &e.lo, &e.hi, &e.version, w, w + 1, w + 2, w + 3, w + 4, w + 5, w + 6, w + 7) != 15 ||
        e.format < 0 || e.format > 2 || e.N < 1 || e.K < 1 || e.lo < 1 || e.hi < e.lo) {
      L.table.clear();
      return -line;
    }
    for (int i = 0; i < 8; ++i) e.algo.data[i] = w[i];
    L.table.push_back(e);
  }
  return (int)L.table.size();
}

// plans made with the table's algorithm, and calls' shapes whose entry was refused, since the table was set
void frt_hy_lt_table_use(long long* used, long long* refused) {
  Lt& L = lt();
  std::lock_guard<std::mutex> g(L.mu);
  *used = L.table_plans;
  *refused = L.table_refused;
}

// The heuristic's list for the product a describes: up to max descriptors (8 words each) and their attributes (8 ints
// each: algo_attrs), in its order. Returns their number, or -(code).
int frt_hy_lt_candidates(const frt_hy_lt_gemm_args* a, int max, unsigned long long* algos, int* attrs,
                         long long* version) {
  Lt& L = lt();
  std::lock_guard<std::mutex> g(L.mu);
  if (const int rc = open_lt(L)) return -rc;
  if (max < 1 || (!FRT_LT_BLOCK_SCALED && a->format != FRT_HY_BF16)) return -27;
  std::vector<cublasLtMatmulHeuristicResult_t> res((size_t)max);
  plan_for(*a, &res);
  int n = 0;
  for (const auto& r : res) {
    if (r.workspaceSize > L.ws_bytes) continue;
    for (int i = 0; i < 8; ++i) algos[8 * n + i] = r.algo.data[i];
    algo_attrs(r.algo, attrs + 8 * n);
    ++n;
  }
  *version = (long long)cublasLtGetVersion();
  return n;
}

int frt_hy_rowscale_bf16(void* y, int ldy, int M, int N, const float* rs, cudaStream_t s, int pdl) {
  if (N % 8 || ldy % 8 || (reinterpret_cast<uintptr_t>(rs) & 15)) return 1;
  return rc_of(launch_k(rowscale_bf16_kernel, dim3(min((N / 8 + 255) / 256, 16), M), dim3(256), 0, s, pdl,
                        (__nv_bfloat16*)y, ldy, N, rs));
}

int frt_hy_rowscale_out(const float* acc, int M, int N, const float* rs, void* y, int ldy, int mode, cudaStream_t s,
                        int pdl) {
  if (mode < 0 || mode > 2) return 1;
  return rc_of(launch_k(rowscale_out_kernel, dim3(min((N + 255) / 256, 16), M), dim3(256), 0, s, pdl, acc, N, rs, y,
                        ldy, mode));
}

}  // extern "C"
