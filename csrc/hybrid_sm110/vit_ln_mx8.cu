// SPDX-License-Identifier: Apache-2.0
//
// Vision LayerNorm (+ residual) straight into the next GEMM's MXFP8 operand, one warp per row with 16-byte accesses
// (Thor): the values of frt_hy_layernorm_mx8, bit for bit. That kernel gives a row a 256-thread block: thread t sums
// its elements t, t + 256, ... in order, each warp reduces with warp_sum's xor tree, the eight warp sums add in warp
// order; then 36 of its threads quantize the row's 32-column blocks behind a third barrier. Here lane l loads
// elements 8 l + 256 k .. + 7 (k = 0, 1, ...), so it holds exactly the block kernel's threads 8 l .. 8 l + 7: their
// partial sums keep their element order, the xor tree's steps 16 and 8 are shuffles between lanes (l ^ 2, l ^ 1) and
// steps 4, 2, 1 pairs inside the lane, and the eight virtual warps' sums add in order. Four consecutive lanes hold one
// 32-column block: its max is two shuffles, each lane converts and stores its 8 values.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/launch.cuh"

namespace frt_hybrid {
namespace {

// smallest e with bm <= 448 2^e, clamped to [-127, 127], and 2^-e (the log2f form of lt_quant_kernel<FP8> /
// layernorm_mx8_kernel on every finite non-negative float: frt_hy_mx8_exp_mismatches)
__device__ __forceinline__ int ln8_exp(float bm) {
  const uint32_t b = __float_as_uint(bm);
  if (b == 0u) return -127;
  const int E = (int)(b >> 23) - 127;
  if (E == -127) return -127;
  return max(-127, min(127, E - 8 + ((b & 0x7FFFFFu) > 0x600000u ? 1 : 0)));
}
__device__ __forceinline__ float ln8_inv(int e) {
  return e < 127 ? __uint_as_float((uint32_t)(127 - e) << 23) : __uint_as_float(0x00400000u);
}

// v[8]: the eight virtual threads' partials of this lane -> each one's warp_sum (the xor tree over its virtual warp)
__device__ __forceinline__ void xor_tree8(float (&v)[8]) {
  float o[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) o[j] = __shfl_xor_sync(0xffffffffu, v[j], 2);   // t ^ 16
#pragma unroll
  for (int j = 0; j < 8; ++j) v[j] += o[j];
#pragma unroll
  for (int j = 0; j < 8; ++j) o[j] = __shfl_xor_sync(0xffffffffu, v[j], 1);   // t ^ 8
#pragma unroll
  for (int j = 0; j < 8; ++j) v[j] += o[j];
#pragma unroll
  for (int m = 4; m >= 1; m >>= 1) {                                          // t ^ 4, ^ 2, ^ 1: inside the lane
    float n[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) n[j] = v[j] + v[j ^ m];
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = n[j];
  }
}

template <bool RES, int NK>   // NK: 256-column chunks of the row (ceil(H / 256))
__global__ void __launch_bounds__(256) ln_mx8_rows_kernel(__nv_bfloat16* __restrict__ x, int ldx,
                                                          const __nv_bfloat16* __restrict__ a, int lda,
                                                          const __nv_bfloat16* __restrict__ w,
                                                          const __nv_bfloat16* __restrict__ b, int M, int H, float eps,
                                                          uint8_t* __restrict__ xq, uint8_t* __restrict__ xsf,
                                                          int kb_tiles) {
  pdl_wait_only();
  const int lane = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (r >= M) {   // padding rows of the 128-row scale tiles (grid: rows padded to 128)
    for (int bk = lane; bk < H / 32; bk += 32) xsf[sf_offset(r, bk, kb_tiles)] = 127;
    return;
  }
  float v[NK][8];
#pragma unroll
  for (int k = 0; k < NK; ++k) {
    const int c = 256 * k + 8 * lane;
    if (c < H) {
      const uint4 xv = *reinterpret_cast<const uint4*>(x + (size_t)r * ldx + c);
      const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
      if (RES) {
        const uint4 av = *reinterpret_cast<const uint4*>(a + (size_t)r * lda + c);
        const uint32_t aw[4] = {av.x, av.y, av.z, av.w};
        uint32_t sw[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          v[k][2 * q] = bf16lo(xw[q]) + bf16lo(aw[q]);
          v[k][2 * q + 1] = bf16hi(xw[q]) + bf16hi(aw[q]);
          sw[q] = pack_bf16x2(v[k][2 * q], v[k][2 * q + 1]);
        }
        *reinterpret_cast<uint4*>(x + (size_t)r * ldx + c) = make_uint4(sw[0], sw[1], sw[2], sw[3]);
      } else {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          v[k][2 * q] = bf16lo(xw[q]);
          v[k][2 * q + 1] = bf16hi(xw[q]);
        }
      }
    }
  }
  // mean
  float p[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    float sum = 0.f;
#pragma unroll
    for (int k = 0; k < NK; ++k)
      if (256 * k + 8 * lane < H) sum += v[k][j];
    p[j] = sum;
  }
  xor_tree8(p);
  // virtual warp w's sum sits in lanes 4 w .. 4 w + 3 (any of its 8 slots): add them in warp order
  float mean = 0.f;
#pragma unroll
  for (int wv = 0; wv < 8; ++wv) mean += __shfl_sync(0xffffffffu, p[0], 4 * wv);
  mean /= H;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    float var = 0.f;
#pragma unroll
    for (int k = 0; k < NK; ++k)
      if (256 * k + 8 * lane < H) {
        const float d = v[k][j] - mean;
        var += d * d;
      }
    p[j] = var;
  }
  xor_tree8(p);
  float tv = 0.f;
#pragma unroll
  for (int wv = 0; wv < 8; ++wv) tv += __shfl_sync(0xffffffffu, p[0], 4 * wv);
  const float inv = rsqrtf(tv / H + eps);
  // normalise, round to BF16, quantize per 32 columns (4 lanes)
#pragma unroll
  for (int k = 0; k < NK; ++k) {
    const int c = 256 * k + 8 * lane;
    if (256 * k >= H) break;
    float y[8], bm = 0.f;
    if (c < H) {
      const uint4 wq = *reinterpret_cast<const uint4*>(w + c), bq = *reinterpret_cast<const uint4*>(b + c);
      const uint32_t ww[4] = {wq.x, wq.y, wq.z, wq.w}, bw[4] = {bq.x, bq.y, bq.z, bq.w};
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float wj = (j & 1) ? bf16hi(ww[j >> 1]) : bf16lo(ww[j >> 1]);
        const float bj = (j & 1) ? bf16hi(bw[j >> 1]) : bf16lo(bw[j >> 1]);
        y[j] = round_bf16((v[k][j] - mean) * inv * wj + bj);
        bm = fmaxf(bm, fabsf(y[j]));
      }
    }
    // lanes past H (a short last chunk) take part in the shuffles with bm = 0 and their group stays out of the row
    bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
    bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 2));
    if (c < H) {
      const int e = ln8_exp(bm);
      const float iv = ln8_inv(e);
      uint32_t o[2];
#pragma unroll
      for (int q = 0; q < 2; ++q)
        o[q] = cvt_e4m3(y[4 * q] * iv) | (cvt_e4m3(y[4 * q + 1] * iv) << 8) | (cvt_e4m3(y[4 * q + 2] * iv) << 16) |
               ((uint32_t)cvt_e4m3(y[4 * q + 3] * iv) << 24);
      *reinterpret_cast<uint2*>(xq + (size_t)r * H + c) = make_uint2(o[0], o[1]);
      if ((lane & 3) == 0) xsf[sf_offset(r, c / 32, kb_tiles)] = (uint8_t)(e + 127);
    }
  }
}

template <bool RES>
int launch_rows(void* x, int ldx, const void* res, int ldr, const void* w, const void* b, int M, int H, float eps,
                void* xq, void* xsf, cudaStream_t s, int pdl) {
  const int Mp = (M + 127) / 128 * 128, kb = (H / 32 + 3) / 4;
  const dim3 grid(Mp / 8);
#define FRT_LN_ROWS(NK)                                                                                          \
  return rc_of(launch_k(ln_mx8_rows_kernel<RES, NK>, grid, dim3(256), 0, s, pdl, (__nv_bfloat16*)x, ldx,          \
                        (const __nv_bfloat16*)res, ldr, (const __nv_bfloat16*)w, (const __nv_bfloat16*)b, M, H, eps, \
                        (uint8_t*)xq, (uint8_t*)xsf, kb))
  switch ((H + 255) / 256) {
    case 1: FRT_LN_ROWS(1);
    case 2: FRT_LN_ROWS(2);
    case 3: FRT_LN_ROWS(3);
    case 4: FRT_LN_ROWS(4);
    case 5: FRT_LN_ROWS(5);
    case 6: FRT_LN_ROWS(6);
    case 7: FRT_LN_ROWS(7);
    case 8: FRT_LN_ROWS(8);
  }
#undef FRT_LN_ROWS
  return 1;
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

// As frt_hy_layernorm_mx8 (same arguments, same values: x += res written back, LayerNorm into the MXFP8 operand xq /
// xsf, rows padded to 128 with unit scales), one warp per row. Requires H % 32 == 0, H <= 2048, 16-byte aligned rows.
extern "C" int frt_hy_layernorm_mx8_rows(void* x, int ldx, const void* res, int ldr, const void* w, const void* b,
                                         int M, int H, float eps, void* xq, void* xsf, cudaStream_t s, int pdl) {
  if (H > 256 * 8 || H % 32 || M < 1 || ldx % 8 || (res && ldr % 8)) return 1;
  if ((((uintptr_t)x | (uintptr_t)res | (uintptr_t)w | (uintptr_t)b) & 15) || ((uintptr_t)xq & 7)) return 1;
  if (res) return launch_rows<true>(x, ldx, res, ldr, w, b, M, H, eps, xq, xsf, s, pdl);
  return launch_rows<false>(x, ldx, nullptr, 0, w, b, M, H, eps, xq, xsf, s, pdl);
}
