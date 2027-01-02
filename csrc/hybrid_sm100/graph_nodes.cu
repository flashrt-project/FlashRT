// The kernel nodes of an executable CUDA graph set to new parameters, in one call (host code only).
//
// flash_rt/core/cuda_graph_rebind.py points a captured graph at other buffers before a replay: the parameters of
// every node that holds a buffer address are rewritten and handed to the driver. From Python that is one foreign
// call per node (0.7 us); a shared action turn of four sessions has 1200 such nodes.
#include <cstddef>

extern "C" {

// set: cuGraphExecKernelNodeSetParams of the driver the caller has loaded (0: success). nodes[i] takes the
// parameters at params + i * stride (CUDA_KERNEL_NODE_PARAMS). Returns the first error, or 0.
int frt_hy_graph_set_nodes(void* exec, int (*set)(void*, void*, const void*), size_t n, void* const* nodes,
                           const void* params, size_t stride) {
    const char* p = static_cast<const char*>(params);
    for (size_t i = 0; i < n; i++) {
        int r = set(exec, nodes[i], p + i * stride);
        if (r != 0) return r;
    }
    return 0;
}

}  // extern "C"
