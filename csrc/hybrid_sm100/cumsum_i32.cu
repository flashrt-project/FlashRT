// SPDX-License-Identifier: Apache-2.0
//
// Inclusive prefix sums of n int32 in one block of 1024 threads, with no allocation: thread t sums its run of
// ceil(n / 1024) elements, the runs' totals are scanned in shared memory, each thread then writes its run. What
// torch.cumsum(src, 0, dtype=int32, out=dst) gives; that operator takes scratch from the device's allocator on every
// call (cudaMalloc, not PyTorch's cache), which a server's request path must not do. Sizes of a few hundred thousand.
#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/launch.cuh"

namespace frt_hybrid {
namespace {

__global__ void __launch_bounds__(1024) cumsum_i32_kernel(const int* __restrict__ src, int* __restrict__ dst, int n) {
  __shared__ int tot[1024];
  const int t = threadIdx.x, run = (n + 1023) / 1024;
  const int lo = min(t * run, n), hi = min(lo + run, n);
  int s = 0;
  for (int i = lo; i < hi; ++i) s += src[i];
  tot[t] = s;
  __syncthreads();
  for (int d = 1; d < 1024; d <<= 1) {        // the totals' inclusive scan: every thread reads before any writes
    const int v = t >= d ? tot[t - d] : 0;
    __syncthreads();
    tot[t] += v;
    __syncthreads();
  }
  int acc = t ? tot[t - 1] : 0;
  for (int i = lo; i < hi; ++i) {
    acc += src[i];
    dst[i] = acc;
  }
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

// dst[i] = src[0] + ... + src[i] for i < n (int32, wrapping); src and dst do not overlap. 0, or 1 for n < 1.
extern "C" int frt_hy_cumsum_i32(const int* src, int* dst, int n, cudaStream_t s) {
  if (n < 1 || !src || !dst) return 1;
  return rc_of(launch_k(cumsum_i32_kernel, dim3(1), dim3(1024), 0, s, 0, src, dst, n));
}
