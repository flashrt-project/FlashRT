// SPDX-License-Identifier: Apache-2.0
//
// R rows of BF16 from one buffer to another, each with its own row stride: what `dst[:R, k].copy_(src[:R])` does.
// PyTorch runs that assignment on a kernel that takes a 536-byte functor by value (the offset calculators of both
// tensors, 25 dimensions each); the bytes of the dimensions a tensor does not have are whatever the host stack
// held, stale device addresses among them. A CUDA graph that is pointed at other buffers before a replay
// (flash_rt/core/cuda_graph_rebind.py) cannot tell those from the addresses the kernel reads, so its passes copy
// with this kernel: two addresses and four integers.
#include "hybrid_sm100/copy_rows.h"
#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/launch.cuh"

namespace frt_hybrid {
namespace {

__global__ void __launch_bounds__(256) copy_rows_kernel(const __nv_bfloat16* __restrict__ src, int lds,
                                                        __nv_bfloat16* __restrict__ dst, int ldd, int chunks) {
  pdl_wait();
  const uint4* s = reinterpret_cast<const uint4*>(src + (size_t)blockIdx.y * lds);
  uint4* d = reinterpret_cast<uint4*>(dst + (size_t)blockIdx.y * ldd);
  for (int c = blockIdx.x * 256 + threadIdx.x; c < chunks; c += gridDim.x * 256) d[c] = s[c];
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

extern "C" int frt_hy_copy_rows(const void* src, int lds, void* dst, int ldd, int R, int n, cudaStream_t s, int pdl) {
  if (R < 1 || n < 8 || n % 8 || lds % 8 || ldd % 8 || ((uintptr_t)src & 15) || ((uintptr_t)dst & 15)) return 1;
  const int chunks = n / 8, bx = (chunks + 255) / 256;
  return rc_of(launch_k(copy_rows_kernel, dim3(bx, R), dim3(256), 0, s, pdl, (const __nv_bfloat16*)src, lds,
                        (__nv_bfloat16*)dst, ldd, chunks));
}
