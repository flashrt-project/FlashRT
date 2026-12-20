// SPDX-License-Identifier: Apache-2.0
//
// E4M3 activations for the FP8 long-row GEMM (frt_hy_gemm90_e4m3): one scale per row, no calibration data --
// m = max |x| over the row, xs = m / 448, xq = e4m3(x * (448 / m)). E4M3 keeps three mantissa bits at every
// magnitude down to 2^-9 of the scale, so the few channels that hold most of a row's energy do not cost the others
// their precision (an INT8 row needs a second group for them, csrc/hybrid_sm80/quant_s8.cu).
//
// A block is one row: 256 threads take 16 elements each per pass (one 32-byte line of the row), first the maximum,
// then the conversion from L1.
#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/launch.cuh"
#include "hybrid_sm90/hybrid_sm90.h"

namespace frt_hybrid {
namespace {

constexpr int kThreads = 256;

// two FP32 -> two E4M3 bytes (round to nearest even, saturating), lo in the low byte
__device__ __forceinline__ uint32_t cvt_e4m3x2(float lo, float hi) {
  uint16_t r;
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}

__global__ void __launch_bounds__(kThreads) e4m3_quant_kernel(const __nv_bfloat16* x, int ldx, int K, uint8_t* xq,
                                                               int ldq, float* xs) {
  __shared__ float red[kThreads / 32];
  const int tid = threadIdx.x, r = blockIdx.x;
  const uint4* xr = reinterpret_cast<const uint4*>(x + (size_t)r * ldx);
  const int chunks = K / 16;                    // 16 elements: 32 bytes of the row, 16 bytes of the result
  float mx = 0.f;
  for (int c = tid; c < chunks; c += kThreads) {
    const uint4 a = xr[2 * c], b = xr[2 * c + 1];
    const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) mx = fmaxf(mx, fmaxf(fabsf(bf16lo(w[i])), fabsf(bf16hi(w[i]))));
  }
  mx = warp_max(mx);
  if ((tid & 31) == 0) red[tid >> 5] = mx;
  __syncthreads();
  mx = red[0];
#pragma unroll
  for (int i = 1; i < kThreads / 32; ++i) mx = fmaxf(mx, red[i]);
  const float inv = mx > 0.f ? __fdiv_rn(448.f, mx) : 0.f;
  if (tid == 0) xs[r] = __fdiv_rn(mx, 448.f);
  uint4* qr = reinterpret_cast<uint4*>(xq + (size_t)r * ldq);
  for (int c = tid; c < chunks; c += kThreads) {
    const uint4 a = xr[2 * c], b = xr[2 * c + 1];
    const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    uint32_t q[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
      q[i] = cvt_e4m3x2(__fmul_rn(bf16lo(w[2 * i]), inv), __fmul_rn(bf16hi(w[2 * i]), inv)) |
             cvt_e4m3x2(__fmul_rn(bf16lo(w[2 * i + 1]), inv), __fmul_rn(bf16hi(w[2 * i + 1]), inv)) << 16;
    qr[c] = make_uint4(q[0], q[1], q[2], q[3]);
  }
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

extern "C" int frt_hy_e4m3_quant_rows(const void* x, int ldx, int R, int K, void* xq, int ldq, float* xs,
                                      cudaStream_t s) {
  if (R < 1 || K < 16 || K % 16 || ldx % 8 || ldq % 16 || (reinterpret_cast<uintptr_t>(x) & 15) ||
      (reinterpret_cast<uintptr_t>(xq) & 15))
    return 1;
  return rc_of(launch_k(e4m3_quant_kernel, dim3(R), dim3(kThreads), 0, s, 0, static_cast<const __nv_bfloat16*>(x), ldx,
                        K, static_cast<uint8_t*>(xq), ldq, xs));
}
