// SPDX-License-Identifier: Apache-2.0
//
// frt_hy_layernorm_res (vit_ops.cu) for the thousands of rows of a vision tower, one warp per row with 16-byte
// accesses, the same values: LayerNorm of x, or of the unrounded x + res with x updated, stored in BF16. The order of
// that kernel's sums is kept as in vit_ln_mx8.cu, which writes a quantized operand instead: lane l holds columns
// 256 k + 8 l .. + 7, the block kernel's threads 8 l .. 8 l + 7.
#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/launch.cuh"

namespace frt_hybrid {
namespace {

// the eight virtual threads' partials of this lane -> each one's warp_sum (the xor tree over its virtual warp), then the
// eight virtual warps' sums added in order
__device__ __forceinline__ float ordered_sum(float (&v)[8]) {
#pragma unroll
  for (int o = 2; o > 0; o >>= 1)
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] += __shfl_xor_sync(0xffffffffu, v[j], o);
  const float q = ((v[0] + v[4]) + (v[2] + v[6])) + ((v[1] + v[5]) + (v[3] + v[7]));
  float t = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) t += __shfl_sync(0xffffffffu, q, 4 * k);
  return t;
}

template <bool RES, int NK>   // NK: 256-column chunks of the row (ceil(H / 256))
__global__ void __launch_bounds__(256) ln_rows_kernel(__nv_bfloat16* __restrict__ x, int ldx,
                                                      const __nv_bfloat16* __restrict__ a, int lda,
                                                      const __nv_bfloat16* __restrict__ w,
                                                      const __nv_bfloat16* __restrict__ b, __nv_bfloat16* __restrict__ y,
                                                      int ldy, int R, int H, float eps) {
  pdl_wait();
  const int lane = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (r >= R) return;
  float v[NK][8], p[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int k = 0; k < NK; ++k) {
    const int c = 256 * k + 8 * lane;
    if (c < H) {
      const uint4 xv = *reinterpret_cast<const uint4*>(x + (size_t)r * ldx + c);
      const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
      uint32_t aw[4] = {0u, 0u, 0u, 0u};
      if constexpr (RES) {
        const uint4 av = *reinterpret_cast<const uint4*>(a + (size_t)r * lda + c);
        aw[0] = av.x; aw[1] = av.y; aw[2] = av.z; aw[3] = av.w;
      }
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        v[k][2 * q] = RES ? bf16lo(xw[q]) + bf16lo(aw[q]) : bf16lo(xw[q]);
        v[k][2 * q + 1] = RES ? bf16hi(xw[q]) + bf16hi(aw[q]) : bf16hi(xw[q]);
      }
      if constexpr (RES)
        *reinterpret_cast<uint4*>(x + (size_t)r * ldx + c) =
            make_uint4(pack_bf16x2(v[k][0], v[k][1]), pack_bf16x2(v[k][2], v[k][3]), pack_bf16x2(v[k][4], v[k][5]),
                       pack_bf16x2(v[k][6], v[k][7]));
#pragma unroll
      for (int j = 0; j < 8; ++j) p[j] += v[k][j];
    }
  }
  const float mean = ordered_sum(p) / H;
#pragma unroll
  for (int j = 0; j < 8; ++j) p[j] = 0.f;
#pragma unroll
  for (int k = 0; k < NK; ++k)
    if (256 * k + 8 * lane < H) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float d = v[k][j] - mean;
        p[j] += d * d;
      }
    }
  const float inv = rsqrtf(ordered_sum(p) / H + eps);
#pragma unroll
  for (int k = 0; k < NK; ++k) {
    const int c = 256 * k + 8 * lane;
    if (c < H) {
      const uint4 wv = *reinterpret_cast<const uint4*>(w + c), bv = *reinterpret_cast<const uint4*>(b + c);
      const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w}, bw[4] = {bv.x, bv.y, bv.z, bv.w};
      uint32_t o[4];
#pragma unroll
      for (int q = 0; q < 4; ++q)
        o[q] = pack_bf16x2((v[k][2 * q] - mean) * inv * bf16lo(ww[q]) + bf16lo(bw[q]),
                           (v[k][2 * q + 1] - mean) * inv * bf16hi(ww[q]) + bf16hi(bw[q]));
      *reinterpret_cast<uint4*>(y + (size_t)r * ldy + c) = make_uint4(o[0], o[1], o[2], o[3]);
    }
  }
}

template <int NK>
int launch(void* x, int ldx, const void* res, int ldr, const void* w, const void* b, void* y, int ldy, int R, int H,
           float eps, cudaStream_t s, int pdl) {
  const auto go = [&](auto kernel) {
    return rc_of(launch_k(kernel, dim3((R + 7) / 8), dim3(256), 0, s, pdl, (__nv_bfloat16*)x, ldx,
                          (const __nv_bfloat16*)res, ldr, (const __nv_bfloat16*)w, (const __nv_bfloat16*)b,
                          (__nv_bfloat16*)y, ldy, R, H, eps));
  };
  return res ? go(ln_rows_kernel<true, NK>) : go(ln_rows_kernel<false, NK>);
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

// arguments and values of frt_hy_layernorm_res; H <= 1280, H and the strides multiples of 8, 16-byte aligned rows
extern "C" int frt_hy_layernorm_res_rows(void* x, int ldx, const void* res, int ldr, const void* w, const void* b, void* y,
                                         int ldy, int R, int H, float eps, cudaStream_t s, int pdl) {
  if (R < 1 || H < 8 || H > 1280 || H % 8 || ldx % 8 || ldy % 8 || (res && ldr % 8) ||
      (((uintptr_t)x | (uintptr_t)res | (uintptr_t)w | (uintptr_t)b | (uintptr_t)y) & 15))
    return 1;
  switch ((H + 255) / 256) {
    case 5: return launch<5>(x, ldx, res, ldr, w, b, y, ldy, R, H, eps, s, pdl);
    case 4: return launch<4>(x, ldx, res, ldr, w, b, y, ldy, R, H, eps, s, pdl);
  }
  return launch<3>(x, ldx, res, ldr, w, b, y, ldy, R, H, eps, s, pdl);
}
