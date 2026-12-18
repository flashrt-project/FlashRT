// SPDX-License-Identifier: Apache-2.0
//
// Elementwise / row operations of ViT towers (Qwen3-VL family vision blocks) in BF16 with FP32 math.
//
// frt_hy_layernorm: y = bf16(LN(x) * w + b) over rows of H (FP32 statistics, two-pass variance as torch).
//   With a residual: s = f32(x) + f32(a) (unrounded), x <- bf16(s), y = bf16(LN(s) * w + b): the fused residual
//   add + norm of the official runtime (the norm sees the unrounded sum).
// frt_hy_rope2d_qk: in place on q and k of a packed qkv buffer [N][3][heads][D]: NeoX halves h = D / 2,
//   o1 = bf16(bf16(x1 c) - bf16(x2 s)), o2 = bf16(bf16(x2 c) + bf16(x1 s)) with per-row FP32 cos / sin [N][h]
//   (every product and sum rounded to BF16, as the official Triton kernel).
#include <algorithm>

#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/hybrid_sm120.h"
#include "hybrid_sm120/launch.cuh"

namespace frt_hybrid {
namespace {

// one block (256 threads) per row, H <= 256 * 8; each thread keeps up to 8 values in registers
template <bool RES>
__global__ void __launch_bounds__(256) layernorm_kernel(__nv_bfloat16* __restrict__ x, int ldx,
                                                        const __nv_bfloat16* __restrict__ a, int lda,
                                                        const __nv_bfloat16* __restrict__ w,
                                                        const __nv_bfloat16* __restrict__ b,
                                                        __nv_bfloat16* __restrict__ y, int ldy, int H, float eps) {
  __shared__ float red[8];
  pdl_wait();
  const int r = blockIdx.x;
  float v[8];
  int n = 0;
  float sum = 0.f;
  for (int c = threadIdx.x; c < H; c += 256, ++n) {
    float s = bf2f(x[(size_t)r * ldx + c]);
    if (RES) {
      s += bf2f(a[(size_t)r * lda + c]);
      x[(size_t)r * ldx + c] = __float2bfloat16_rn(s);
    }
    v[n] = s;
    sum += s;
  }
  sum = warp_sum(sum);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sum;
  __syncthreads();
  float mean = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) mean += red[i];
  mean /= H;
  __syncthreads();
  float var = 0.f;
  for (int i = 0; i < n; ++i) {
    const float d = v[i] - mean;
    var += d * d;
  }
  var = warp_sum(var);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = var;
  __syncthreads();
  float tv = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) tv += red[i];
  const float inv = rsqrtf(tv / H + eps);
  n = 0;
  for (int c = threadIdx.x; c < H; c += 256, ++n)
    y[(size_t)r * ldy + c] = __float2bfloat16_rn((v[n] - mean) * inv * bf2f(w[c]) + bf2f(b[c]));
}

__global__ void __launch_bounds__(256) rope2d_qk_kernel(__nv_bfloat16* __restrict__ qkv, int N, int heads, int D,
                                                        const float* __restrict__ cs, const float* __restrict__ sn) {
  pdl_wait();
  const int h = D / 2;
  const long total = (long)N * 2 * heads * h;
  for (long i = blockIdx.x * 256L + threadIdx.x; i < total; i += (long)gridDim.x * 256) {
    const int j = (int)(i % h);
    const long t = i / h;
    const int hd = (int)(t % heads);
    const int which = (int)((t / heads) % 2);   // 0: q, 1: k
    const long r = t / (2L * heads);
    __nv_bfloat16* p = qkv + ((r * 3 + which) * heads + hd) * D;
    const float x1 = bf2f(p[j]), x2 = bf2f(p[j + h]);
    const float c = cs[r * h + j], s = sn[r * h + j];
    const float o1 = round_bf16(round_bf16(x1 * c) - round_bf16(x2 * s));
    const float o2 = round_bf16(round_bf16(x2 * c) + round_bf16(x1 * s));
    p[j] = __float2bfloat16_rn(o1);
    p[j + h] = __float2bfloat16_rn(o2);
  }
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

extern "C" int frt_hy_layernorm(void* x, int ldx, const void* res, int ldr, const void* w, const void* b, void* y,
                                int ldy, int R, int H, float eps, cudaStream_t s, int pdl) {
  if (H > 256 * 8) return 1;
  if (res)
    return rc_of(launch_k(layernorm_kernel<true>, dim3(R), dim3(256), 0, s, pdl, (__nv_bfloat16*)x, ldx,
                          (const __nv_bfloat16*)res, ldr, (const __nv_bfloat16*)w, (const __nv_bfloat16*)b,
                          (__nv_bfloat16*)y, ldy, H, eps));
  return rc_of(launch_k(layernorm_kernel<false>, dim3(R), dim3(256), 0, s, pdl, (__nv_bfloat16*)x, ldx,
                        (const __nv_bfloat16*)nullptr, 0, (const __nv_bfloat16*)w, (const __nv_bfloat16*)b,
                        (__nv_bfloat16*)y, ldy, H, eps));
}

extern "C" int frt_hy_rope2d_qk(void* qkv, int N, int heads, int D, const float* cos_t, const float* sin_t,
                                cudaStream_t s, int pdl) {
  if (D % 2) return 1;
  const long total = (long)N * 2 * heads * (D / 2);
  const int blocks = (int)std::min<long>((total + 255) / 256, 170L * 16);
  return rc_of(launch_k(rope2d_qk_kernel, dim3(blocks), dim3(256), 0, s, pdl, (__nv_bfloat16*)qkv, N, heads, D,
                        cos_t, sin_t));
}
