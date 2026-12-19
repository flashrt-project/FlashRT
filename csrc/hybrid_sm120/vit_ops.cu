// SPDX-License-Identifier: Apache-2.0
//
// Elementwise / row operations of ViT towers (Qwen3-VL family vision blocks) in BF16 with FP32 math.
//
// frt_hy_layernorm_res: y = bf16(LN(x) * w + b) over rows of H (FP32 statistics, two-pass variance as torch).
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

// layernorm_kernel straight into the MXFP8 operand of the next GEMM (E4M3, UE8M0 per 32, tiled scales; the
// normalised row never goes to memory): the same values as layernorm_kernel then quant_mx8. grid: rows padded to 128.
template <bool RES>
__global__ void __launch_bounds__(256) layernorm_mx8_kernel(__nv_bfloat16* __restrict__ x, int ldx,
                                                            const __nv_bfloat16* __restrict__ a, int lda,
                                                            const __nv_bfloat16* __restrict__ w,
                                                            const __nv_bfloat16* __restrict__ b, int M, int H,
                                                            float eps, uint8_t* __restrict__ xq,
                                                            uint8_t* __restrict__ xsf, int kb_tiles) {
  __shared__ float red[8];
  extern __shared__ __align__(16) __nv_bfloat16 sn[];
  pdl_wait_only();
  const int r = blockIdx.x;
  if (r >= M) {
    for (int bk = threadIdx.x; bk < H / 32; bk += 256) xsf[sf_offset(r, bk, kb_tiles)] = 127;
    return;
  }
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
    sn[c] = __float2bfloat16_rn((v[n] - mean) * inv * bf2f(w[c]) + bf2f(b[c]));
  __syncthreads();
  for (int bk = threadIdx.x; bk < H / 32; bk += 256) {
    const uint4* p16 = reinterpret_cast<const uint4*>(sn + bk * 32);
    uint32_t q[16];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint4 u = p16[k];
      q[4 * k] = u.x; q[4 * k + 1] = u.y; q[4 * k + 2] = u.z; q[4 * k + 3] = u.w;
    }
    float bm = 0.f;
#pragma unroll
    for (int k = 0; k < 16; ++k) bm = fmaxf(bm, fmaxf(fabsf(bf16lo(q[k])), fabsf(bf16hi(q[k]))));
    int e = bm > 0.f ? (int)ceilf(log2f(bm / 448.f)) : -127;
    if (bm > 0.f && ldexpf(448.f, e - 1) >= bm) e -= 1;
    if (bm > 0.f && ldexpf(448.f, e) < bm) e += 1;
    e = max(-127, min(127, e));
    const float iv = ldexpf(1.f, -e);
    uint32_t o[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const uint32_t a0 = cvt_e4m3(bf16lo(q[2 * k]) * iv), a1 = cvt_e4m3(bf16hi(q[2 * k]) * iv);
      const uint32_t a2 = cvt_e4m3(bf16lo(q[2 * k + 1]) * iv), a3 = cvt_e4m3(bf16hi(q[2 * k + 1]) * iv);
      o[k] = a0 | (a1 << 8) | (a2 << 16) | (a3 << 24);
    }
    uint4* dst = reinterpret_cast<uint4*>(xq + (size_t)r * H + bk * 32);
    dst[0] = make_uint4(o[0], o[1], o[2], o[3]);
    dst[1] = make_uint4(o[4], o[5], o[6], o[7]);
    xsf[sf_offset(r, bk, kb_tiles)] = (uint8_t)(e + 127);
  }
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

// rope2d_qk_kernel's values, block per row, 32-bit indices, two adjacent j per thread (h even)
__global__ void __launch_bounds__(128) rope2d_qk_rows_kernel(__nv_bfloat16* __restrict__ qkv, int heads, int D,
                                                             const float* __restrict__ cs,
                                                             const float* __restrict__ sn) {
  pdl_wait();
  const int r = blockIdx.x, h = D / 2, hp = h / 2;
  const int items = 2 * heads * hp;
  const float* cr = cs + (size_t)r * h;
  const float* sr = sn + (size_t)r * h;
  __nv_bfloat16* row = qkv + (size_t)r * 3 * heads * D;
  for (int it = threadIdx.x; it < items; it += blockDim.x) {
    const int wh = it / hp, j = (it - wh * hp) * 2;   // wh = which * heads + head (q heads, then k heads)
    __nv_bfloat16* p = row + (size_t)wh * D;
    const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(p + j);
    const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(p + j + h);
    const float2 c = *reinterpret_cast<const float2*>(cr + j), s = *reinterpret_cast<const float2*>(sr + j);
    const float x1[2] = {__low2float(a), __high2float(a)}, x2[2] = {__low2float(b), __high2float(b)};
    const float cc[2] = {c.x, c.y}, ss[2] = {s.x, s.y};
    float o1[2], o2[2];
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      o1[q] = round_bf16(round_bf16(x1[q] * cc[q]) - round_bf16(x2[q] * ss[q]));
      o2[q] = round_bf16(round_bf16(x2[q] * cc[q]) + round_bf16(x1[q] * ss[q]));
    }
    *reinterpret_cast<__nv_bfloat162*>(p + j) = __floats2bfloat162_rn(o1[0], o1[1]);
    *reinterpret_cast<__nv_bfloat162*>(p + j + h) = __floats2bfloat162_rn(o2[0], o2[1]);
  }
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

extern "C" int frt_hy_rope2d_qk_rows(void* qkv, int N, int heads, int D, const float* cos_t, const float* sin_t,
                                     cudaStream_t s, int pdl) {
  if (D % 4) return 1;
  return rc_of(launch_k(rope2d_qk_rows_kernel, dim3(N), dim3(128), 0, s, pdl, (__nv_bfloat16*)qkv, heads, D, cos_t,
                        sin_t));
}

extern "C" int frt_hy_layernorm_res(void* x, int ldx, const void* res, int ldr, const void* w, const void* b,
                                    void* y, int ldy, int R, int H, float eps, cudaStream_t s, int pdl) {
  if (H > 256 * 8) return 1;
  if (res)
    return rc_of(launch_k(layernorm_kernel<true>, dim3(R), dim3(256), 0, s, pdl, (__nv_bfloat16*)x, ldx,
                          (const __nv_bfloat16*)res, ldr, (const __nv_bfloat16*)w, (const __nv_bfloat16*)b,
                          (__nv_bfloat16*)y, ldy, H, eps));
  return rc_of(launch_k(layernorm_kernel<false>, dim3(R), dim3(256), 0, s, pdl, (__nv_bfloat16*)x, ldx,
                        (const __nv_bfloat16*)nullptr, 0, (const __nv_bfloat16*)w, (const __nv_bfloat16*)b,
                        (__nv_bfloat16*)y, ldy, H, eps));
}

extern "C" int frt_hy_layernorm_mx8(void* x, int ldx, const void* res, int ldr, const void* w, const void* b, int M,
                                    int H, float eps, void* xq, void* xsf, cudaStream_t s, int pdl) {
  if (H > 256 * 8 || H % 32) return 1;
  const int Mp = (M + 127) / 128 * 128, kb = (H / 32 + 3) / 4;
  if (res)
    return rc_of(launch_k(layernorm_mx8_kernel<true>, dim3(Mp), dim3(256), (size_t)H * 2, s, pdl, (__nv_bfloat16*)x,
                          ldx, (const __nv_bfloat16*)res, ldr, (const __nv_bfloat16*)w, (const __nv_bfloat16*)b, M, H,
                          eps, (uint8_t*)xq, (uint8_t*)xsf, kb));
  return rc_of(launch_k(layernorm_mx8_kernel<false>, dim3(Mp), dim3(256), (size_t)H * 2, s, pdl, (__nv_bfloat16*)x,
                        ldx, (const __nv_bfloat16*)nullptr, 0, (const __nv_bfloat16*)w, (const __nv_bfloat16*)b, M,
                        H, eps, (uint8_t*)xq, (uint8_t*)xsf, kb));
}

extern "C" int frt_hy_rope2d_qk(void* qkv, int N, int heads, int D, const float* cos_t, const float* sin_t,
                                cudaStream_t s, int pdl) {
  if (D % 2) return 1;
  const long total = (long)N * 2 * heads * (D / 2);
  const int blocks = (int)std::min<long>((total + 255) / 256, 170L * 16);
  return rc_of(launch_k(rope2d_qk_kernel, dim3(blocks), dim3(256), 0, s, pdl, (__nv_bfloat16*)qkv, N, heads, D,
                        cos_t, sin_t));
}
