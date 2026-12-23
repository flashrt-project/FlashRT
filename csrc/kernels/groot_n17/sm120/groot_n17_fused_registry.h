// The fused GR00T N1.7 kernels by name, for a launcher that fills in their parameters from the text of the parameter list
// (flash_rt/runtime/kernel_launch.py). FUSED_KERNEL (groot_n17_fused_ops.cuh) puts a kernel on this list.
#pragma once

namespace flash_rt {
namespace groot_n17_fused {

struct KernelEntry {
    const char* name;
    const char* parameters;                                   // as in the source: "uint32_t rows, const char* input, .."
    int threads;                                              // of a block
    const void* stub;                                         // what cudaGetKernel takes
    const KernelEntry* next;

    static inline const KernelEntry* first = nullptr;

    KernelEntry(const char* name_, const char* parameters_, int threads_, const void* stub_)
        : name(name_), parameters(parameters_), threads(threads_), stub(stub_), next(first) { first = this; }
};

}  // namespace groot_n17_fused
}  // namespace flash_rt
