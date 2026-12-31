// The fused kernels for SM89 by name, for a launcher that fills in their parameters from the text of the parameter list
// (flash_rt/runtime/kernel_launch.py). FUSED_KERNEL (groot_n17/sm89/groot_n17_sm89_ops.cuh) puts a kernel on this list.
#pragma once

namespace flash_rt {
namespace fused_sm89 {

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

}  // namespace fused_sm89
}  // namespace flash_rt
