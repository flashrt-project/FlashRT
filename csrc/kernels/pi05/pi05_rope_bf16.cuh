// SPDX-License-Identifier: Apache-2.0
// RoPE of BF16 pairs in 16-byte chunks, by the expressions of qkv_split_rope
// (csrc/kernels/rope.cu): (x0 c - x1 s, x1 c + x0 s), each rounded to BF16.
#pragma once

#include <cstdint>

#include <cuda_bf16.h>

namespace flash_rt {
namespace pi05_rope_bf16 {

// One (x0, x1) pair with its (cos, sin), both packed low | high.
__device__ __forceinline__ uint32_t rope_pair(uint32_t x, uint32_t w) {
    const float2 xv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x));
    const float2 cs = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w));
    const __nv_bfloat162 r = __halves2bfloat162(__float2bfloat16(xv.x * cs.x - xv.y * cs.y),
                                                __float2bfloat16(xv.y * cs.x + xv.x * cs.y));
    return *reinterpret_cast<const uint32_t*>(&r);
}

// Four pairs: x and w point at 16-byte-aligned chunks of a row and of its
// (cos, sin) table.
__device__ __forceinline__ uint4 rope_chunk(const __nv_bfloat16* x, const __nv_bfloat16* w) {
    const uint4 xv = *reinterpret_cast<const uint4*>(x);
    const uint4 wv = *reinterpret_cast<const uint4*>(w);
    return make_uint4(rope_pair(xv.x, wv.x), rope_pair(xv.y, wv.y), rope_pair(xv.z, wv.z),
                      rope_pair(xv.w, wv.w));
}

}  // namespace pi05_rope_bf16
}  // namespace flash_rt
