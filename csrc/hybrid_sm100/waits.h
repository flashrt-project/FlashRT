// SPDX-License-Identifier: Apache-2.0
//
// What a kernel's waits need besides the instructions: a dependency the compiler keeps, and random pauses around the
// waits for a stress build (NVCC_EXTRA=-DFRT_HY_JITTER=<most cycles>): an order of
// events that only the usual timing gives does not survive them. Nothing in the normal build.
#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

namespace frt_hybrid {

// 0, computed from v (a population count is at most 32) where the compiler cannot see it: `__popc(v) >> 6` in the source
// is folded to a constant, and the instruction it was to hold back then depends on nothing. For the address of an
// mbarrier arrival or a barrier's id that must not overtake the shared-memory loads v comes from.
__device__ __forceinline__ uint32_t zero_after(uint32_t v) {
  uint32_t r;
  asm volatile("{\n .reg .u32 n;\n popc.b32 n, %1;\n shr.u32 %0, n, 6;\n}" : "=r"(r) : "r"(v));
  return r;
}

__device__ __forceinline__ void jitter() {
#ifdef FRT_HY_JITTER
  const long long t0 = clock64();
  uint32_t h = (uint32_t)t0 * 2654435761u ^ (threadIdx.x >> 5) * 40503u ^ blockIdx.x * 7919u;   // a warp waits as one
  h = __shfl_sync(0xffffffffu, h, 0);
  h ^= h >> 15;
  h *= 2246822519u;
  h ^= h >> 13;
  const long long n = (h & 3) == 0 ? h % (FRT_HY_JITTER) : 0;     // one pause in four
  while (clock64() - t0 < n) {}
#endif
}

}  // namespace frt_hybrid
