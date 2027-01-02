// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime.h>

#include <type_traits>
#include <utility>

namespace frt_hybrid {

// A kernel argument with every padding byte zero. A structure built in place (P p{a, b, ...}) leaves its padding as
// the host's stack had it; the kernel never reads it, but a captured launch's parameters are compared byte for byte
// when one graph is pointed at the buffers of another group, and two captures then differed in bytes that mean nothing.
template <typename T>
inline void clear_padding(T& a) {
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 11 && !defined(FRT_HY_KEEP_PADDING)   // (the define: a tests' mutant)
  if constexpr (std::is_class_v<T>) __builtin_clear_padding(&a);
#else
  (void)a;
#endif
}

// The parameters a CUTLASS device adapter launches its kernel with (it passes their address): cleared after
// initialize(), before run().
template <typename Adapter>
inline void clear_params_padding(const Adapter& g) {
  clear_padding(const_cast<std::remove_const_t<std::remove_reference_t<decltype(g.params())>>&>(g.params()));
}

// cudaLaunchKernelEx with the arguments converted to the kernel's own parameter types (as its C++ form does) and
// their padding cleared.
template <typename... Exp, typename... Act>
inline cudaError_t launch_ex(const cudaLaunchConfig_t& cfg, void (*kern)(Exp...), Act&&... args) {
  return [&](Exp... c) {
    (clear_padding(c), ...);
    void* p[sizeof...(Exp) + 1] = {&c...};
    return ::cudaLaunchKernelExC(&cfg, (const void*)kern, p);
  }(std::forward<Act>(args)...);
}

// Launch with optional programmatic dependent launch (the kernel calls pdl_wait() before reading the previous
// kernel's outputs).
template <typename... Exp, typename... Args>
inline cudaError_t launch_k(void (*kern)(Exp...), dim3 grid, dim3 block, size_t smem, cudaStream_t stream, int pdl,
                            Args&&... args) {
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
  return launch_ex(cfg, kern, std::forward<Args>(args)...);
}

inline int rc_of(cudaError_t e) { return e == cudaSuccess ? 0 : 100 + (int)e; }

}  // namespace frt_hybrid
