// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime.h>

namespace frt_hybrid {

// Launch with optional programmatic dependent launch (the kernel calls pdl_wait() before reading the previous
// kernel's outputs).
template <typename Kernel, typename... Args>
inline cudaError_t launch_k(Kernel kern, dim3 grid, dim3 block, size_t smem, cudaStream_t stream, int pdl,
                            Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  return cudaLaunchKernelEx(&cfg, kern, args...);
}

inline int rc_of(cudaError_t e) { return e == cudaSuccess ? 0 : 100 + (int)e; }

}  // namespace frt_hybrid
