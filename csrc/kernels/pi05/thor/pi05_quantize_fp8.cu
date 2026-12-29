#include "kernels/pi05/thor/pi05_fp8_primitives.cuh"
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include "kernels/pi05/thor/pi05_pdl.cuh"

__global__ void quantize_fp8_kernel(const __half* in, __nv_fp8_e4m3* out, const float* descale_ptr, int n) {
    flashrt_pdl_wait_and_trigger();
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i >= n) return;
    float inv_scale = 1.0f / fmaxf(*descale_ptr, 1e-12f);
    const __half2* in2 = reinterpret_cast<const __half2*>(in);
    __half2 vA = in2[i/2], vB = in2[i/2+1];
    float fv[4] = {__half2float(vA.x), __half2float(vA.y),
                   __half2float(vB.x), __half2float(vB.y)};
    __nv_fp8_e4m3 fp8_pack[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        fp8_pack[j] = __nv_fp8_e4m3(fminf(fmaxf(fv[j] * inv_scale, -448.f), 448.f));
    }
    *reinterpret_cast<uint32_t*>(out + i) = *reinterpret_cast<uint32_t*>(fp8_pack);
}

void pi05_quantize_fp8_static_fp16(const __half* input, __nv_fp8_e4m3* output,
                               const float* d_scale, int n, cudaStream_t stream) {
    // 4 elem/thread, matching production quant_fp8_static_k
    int threads = 256;
    int blocks = (n / 4 + threads - 1) / threads;
    flash_rt::fp4::launch_maybe_pdl(quantize_fp8_kernel, dim3(blocks), dim3(threads), 0, stream, input, output, d_scale, n);
}

namespace flash_rt {
namespace fp4 {
namespace {
__global__ void __launch_bounds__(256)
quantize_fp8_v2_kernel(const uint4* __restrict__ in, uint2* __restrict__ out, const float* __restrict__ descale_ptr, int n8) {
  flashrt_pdl_wait_and_trigger();
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= n8) return;
  const float inv_scale = 1.0f / fmaxf(*descale_ptr, 1e-12f);
  const uint4 v = in[i];
  const __half* h = reinterpret_cast<const __half*>(&v);
  uint2 o;
  __nv_fp8_e4m3* ob = reinterpret_cast<__nv_fp8_e4m3*>(&o);
  #pragma unroll
  for (int j = 0; j < 8; ++j) ob[j] = __nv_fp8_e4m3(fminf(fmaxf(__half2float(h[j]) * inv_scale, -448.f), 448.f));
  out[i] = o;
}
}  // namespace

int quantize_fp8_static_fp16_v2(const void* in, void* out, const float* descale, int n, cudaStream_t stream) {
  if (n <= 0 || (n & 7) || (reinterpret_cast<uintptr_t>(in) & 15) || (reinterpret_cast<uintptr_t>(out) & 7)) return -1;
  const int n8 = n / 8;
  launch_maybe_pdl(quantize_fp8_v2_kernel, dim3((n8 + 255) / 256), dim3(256), 0, stream,
                   static_cast<const uint4*>(in), static_cast<uint2*>(out), descale, n8);
  const cudaError_t e = cudaGetLastError();
  return (e == cudaSuccess) ? 0 : -static_cast<int>(e);
}
}  // namespace fp4
}  // namespace flash_rt
