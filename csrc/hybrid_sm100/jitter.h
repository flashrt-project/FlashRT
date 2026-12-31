// SPDX-License-Identifier: Apache-2.0
//
// Random pauses around the waits of a kernel, for a stress build (NVCC_EXTRA=-DFRT_HY_JITTER=<most cycles>): an order of
// events that only the usual timing gives does not survive them. Nothing in the normal build.
#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

namespace frt_hybrid {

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
