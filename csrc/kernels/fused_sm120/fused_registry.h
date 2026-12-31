// The kernels of the fused pipelines by name, for a launcher that fills in their parameters from the text of the parameter list
// (flash_rt/runtime/kernel_launch.py). Every model has a list of its own; FUSED_KERNEL (fused_ops.cuh) puts a kernel on the
// list of the model whose namespace it is in.
#pragma once

namespace flash_rt {
namespace fused {

namespace groot_n17 { struct Model; }
namespace pi05 { struct Model; }

template <class Model>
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

}  // namespace fused
}  // namespace flash_rt
