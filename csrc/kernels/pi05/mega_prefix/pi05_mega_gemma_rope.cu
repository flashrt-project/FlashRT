// SPDX-License-Identifier: Apache-2.0
// Split Gemma QKV and apply RoPE with eight consecutive BF16 elements
// per thread. Each row contains eight 256-wide query heads, one K head
// and one V head. Keep the pair arithmetic and rounding of qkv_split_rope.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cstring>
#include "nvfp4_skinny_common.cuh"

namespace pi05_mega_rope {
using flash_rt::nvfp4_skinny::bf2;
using flash_rt::nvfp4_skinny::pack_bf2;

// Gemma QKV row: 2048 query + 256 key + 256 value columns; 320 chunks of eight per row.
extern "C" __global__ void __launch_bounds__(256) pi05_mega_gemma_rope_v8(const __nv_bfloat16* __restrict__ qkv,
                                                                   const __nv_bfloat16* __restrict__ rope,
                                                                   __nv_bfloat16* __restrict__ Q, __nv_bfloat16* __restrict__ K,
                                                                   __nv_bfloat16* __restrict__ V, int rows) {
    const int g = blockIdx.x * 256 + threadIdx.x;
    if (g >= rows * 320) return;
    const int row = g / 320, c = (g - row * 320) * 8;
    uint4 x = *reinterpret_cast<const uint4*>(qkv + static_cast<size_t>(row) * 2560 + c);
    __nv_bfloat16* dst;
    if (c < 2304) {
        const uint4 cs = *reinterpret_cast<const uint4*>(rope + static_cast<size_t>(row) * 256 + (c & 255));
        uint32_t* p = reinterpret_cast<uint32_t*>(&x);
        const uint32_t* t = reinterpret_cast<const uint32_t*>(&cs);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 q = bf2(p[k]), w = bf2(t[k]);   // (x0, x1) and (cos, sin) of one rotation pair
            p[k] = pack_bf2(q.x * w.x - q.y * w.y, q.y * w.x + q.x * w.y);
        }
        dst = c < 2048 ? Q + static_cast<size_t>(row) * 2048 + c : K + static_cast<size_t>(row) * 256 + (c - 2048);
    } else {
        dst = V + static_cast<size_t>(row) * 256 + (c - 2304);
    }
    *reinterpret_cast<uint4*>(dst) = x;
}

}  // namespace pi05_mega_rope

extern "C" {

int pi05_mega_gemma_rope_vec(const void* qkv, const void* rope, void* Q, void* K, void* V, int rows, cudaStream_t s) {
    if (rows < 1) return -1;
    for (const void* p : {qkv, rope, static_cast<const void*>(Q), static_cast<const void*>(K), static_cast<const void*>(V)})
        if (reinterpret_cast<uintptr_t>(p) & 15) return -1;
    pi05_mega_rope::pi05_mega_gemma_rope_v8<<<(rows * 320 + 255) / 256, 256, 0, s>>>(
        static_cast<const __nv_bfloat16*>(qkv), static_cast<const __nv_bfloat16*>(rope), static_cast<__nv_bfloat16*>(Q),
        static_cast<__nv_bfloat16*>(K), static_cast<__nv_bfloat16*>(V), rows);
    return static_cast<int>(cudaGetLastError());
}

int pi05_mega_gemma_rope_kernel_info(const char* name, int* out7) {
    const void* f = nullptr;
    if (!f && !std::strcmp(name, "pi05_mega_gemma_rope_v8")) f = reinterpret_cast<const void*>(pi05_mega_rope::pi05_mega_gemma_rope_v8);
    if (!f) return -1;
    cudaFuncAttributes at{};
    cudaError_t e = cudaFuncGetAttributes(&at, f);
    if (e) return e;
    int occ = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, f, 256, 0);
    out7[0] = at.numRegs; out7[1] = static_cast<int>(at.localSizeBytes); out7[2] = static_cast<int>(at.sharedSizeBytes);
    out7[3] = at.maxThreadsPerBlock; out7[4] = at.binaryVersion; out7[5] = 0; out7[6] = occ;
    return 0;
}
}
