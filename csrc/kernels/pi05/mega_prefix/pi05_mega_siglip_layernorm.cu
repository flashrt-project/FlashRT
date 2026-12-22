// SPDX-License-Identifier: Apache-2.0
// Fuse the final SigLIP LayerNorm with the static FP8 projector input.
// Keep the 256-thread reduction order and BF16 rounding of layer_norm_kernel
// in norm.cu. The final loop applies the same scale and clamp as the FP8
// quantizer. The optional BF16 output can be omitted.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstring>
#include "common.cuh"

extern "C" __global__ void pi05_mega_siglip_layernorm_fp8(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ weight,
                                            const __nv_bfloat16* __restrict__ bias, __nv_bfloat16* __restrict__ out,
                                            __nv_fp8_e4m3* __restrict__ out8, int dim, float eps,
                                            const float* __restrict__ scale) {
    using T = __nv_bfloat16;
    using T2 = typename packed2<T>::type;
    int row = blockIdx.x;
    const T2* x2 = reinterpret_cast<const T2*>(x + row * dim);
    T2* out2 = out ? reinterpret_cast<T2*>(out + row * dim) : nullptr;
    const T2* w2 = reinterpret_cast<const T2*>(weight);
    const T2* b2 = reinterpret_cast<const T2*>(bias);
    int dim2 = dim >> 1;

    extern __shared__ float shared[];
    float local_sum = 0.0f;
    for (int i = threadIdx.x; i < dim2; i += blockDim.x) {
        T2 val = x2[i];
        local_sum += to_f32(val.x) + to_f32(val.y);
    }
    float mean = block_reduce_sum(local_sum, shared) / dim;

    float local_var = 0.0f;
    for (int i = threadIdx.x; i < dim2; i += blockDim.x) {
        T2 val = x2[i];
        float d0 = to_f32(val.x) - mean, d1 = to_f32(val.y) - mean;
        local_var += d0 * d0 + d1 * d1;
    }
    float inv_std = rsqrtf(block_reduce_sum(local_var, shared) / dim + eps);

    const float inv_s = 1.0f / (*scale);
    __nv_fp8_e4m3* o8 = out8 + row * dim;
    for (int i = threadIdx.x; i < dim2; i += blockDim.x) {
        T2 xv = x2[i], wv = w2[i], bv = b2[i];
        float v0 = (to_f32(xv.x) - mean) * inv_std * to_f32(wv.x) + to_f32(bv.x);
        float v1 = (to_f32(xv.y) - mean) * inv_std * to_f32(wv.y) + to_f32(bv.y);
        const T2 o = make_packed2<T>(from_f32<T>(v0), from_f32<T>(v1));
        if (out2) out2[i] = o;
        const float q0 = to_f32(o.x) * inv_s, q1 = to_f32(o.y) * inv_s;
        o8[2 * i] = __nv_fp8_e4m3(fminf(fmaxf(q0, -448.0f), 448.0f));
        o8[2 * i + 1] = __nv_fp8_e4m3(fminf(fmaxf(q1, -448.0f), 448.0f));
    }
}

extern "C" {
int pi05_mega_siglip_final_layernorm_fp8(const void* x, const void* w, const void* b, void* out_bf16, void* out8, int rows, int dim, float eps,
                          const float* scale, cudaStream_t s) {
    if (rows < 1 || dim % 2 != 0) return -1;
    pi05_mega_siglip_layernorm_fp8<<<rows, 256, 256 * sizeof(float), s>>>(
        static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(w), static_cast<const __nv_bfloat16*>(b),
        static_cast<__nv_bfloat16*>(out_bf16), static_cast<__nv_fp8_e4m3*>(out8), dim, eps, scale);
    return static_cast<int>(cudaGetLastError());
}
int pi05_mega_siglip_layernorm_kernel_info(const char* name, int* out7) {
    if (std::strcmp(name, "pi05_mega_siglip_layernorm_fp8")) return -1;
    const void* f = reinterpret_cast<const void*>(pi05_mega_siglip_layernorm_fp8);
    cudaFuncAttributes at{};
    cudaError_t e = cudaFuncGetAttributes(&at, f);
    if (e) return e;
    int occ = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, f, 256, 1024);
    out7[0] = at.numRegs; out7[1] = static_cast<int>(at.localSizeBytes); out7[2] = static_cast<int>(at.sharedSizeBytes);
    out7[3] = at.maxThreadsPerBlock; out7[4] = at.binaryVersion; out7[5] = 1024; out7[6] = occ;
    return 0;
}
}
