// SPDX-License-Identifier: Apache-2.0
//
// SiLU of a BF16 value, rounded to BF16: round_bf16(g / (1 + expf(-g))) (no fast-math) from two MUFU approximations
// instead of the accurate expf and the IEEE division. The two agree on all 65536 BF16 inputs on Thor (checked
// exhaustively by frt_hy_silu_bf16_mismatches, run by the tests): the approximations' few-ulp errors never straddle a
// BF16 rounding boundary, and without flushing the subnormal quotients of very negative g survive.
#pragma once

#include "hybrid_sm120/common.cuh"

namespace frt_hybrid {

__device__ __forceinline__ float silu_bf16(float g) {
  float e, r;
  asm("ex2.approx.f32 %0, %1;" : "=f"(e) : "f"(-g * 1.4426950408889634f));
  asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(1.f + e));
  return round_bf16(g * r);
}

}  // namespace frt_hybrid
