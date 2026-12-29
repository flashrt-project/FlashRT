// Pi0.5 on SM110 and SM120. A completed first expert evaluation chooses one pre-built tail.
// The reduction sees exactly the ten physical gripper coordinates. Every graph
// launch sets its own predicate, independently of all preceding observations.
#include <cuda_runtime.h>
#include <cmath>

namespace {
constexpr int kRows = 10, kWidth = 32, kArm = 6, kPhysical = 7;
constexpr int kTag = kRows * kWidth;
constexpr int kSaved = kTag + 4;  // keep the host copy an integral number of 16-byte pieces

__global__ void choose(float* x, cudaGraphConditionalHandle predicate, float lo, float hi, unsigned cases) {
    const unsigned lane = threadIdx.x;
    for (unsigned i = lane; i < kRows * kPhysical; i += 32)
        x[kSaved + i] = x[i / kPhysical * kWidth + i % kPhysical];

    const float g = lane < kRows ? (x[lane * kWidth + kArm] + 1.f) * .5f * (hi - lo + 1.e-6f) + lo : 0.f;
    const unsigned positive = __ballot_sync(0xffffffffu, g > 0.f);
    const unsigned negative = __ballot_sync(0xffffffffu, g < 0.f);
    const unsigned uncertain = __ballot_sync(0xffffffffu, !isfinite(g) || fabsf(g) < .8f);
    if (lane == 0) {
        const auto risk = [=](unsigned mask) {
            return (uncertain & mask) || ((positive & mask) && (negative & mask));
        };
        // A two-way switch uses the full block as its only window.
        const unsigned route = unsigned(risk(0x3ffu)) + unsigned(cases == 3 && risk(0x1fu));
        x[kTag] = float(route);
        cudaGraphSetConditional(predicate, route);
    }
}

// Low-risk tail only. Extrapolate the six arm coordinates in normalized units.
// Neither the gripper nor the other two routes use this approximation.
__global__ void extrapolate(float* x, float factor) {
    const unsigned i = threadIdx.x;
    if (i < kRows * kArm) {
        const unsigned j = i / kArm * kWidth + i % kArm;
        x[j] = fmaf(factor, x[j] - x[kSaved + i / kArm * kPhysical + i % kArm], x[j]);
    }
}

// Each CTA owns one action. Stage all seven endpoint inputs before any warp
// writes to x. One warp per arm axis, with contiguous residual and weight
// accesses and a fixed reduction order. The gripper is never overwritten.
__global__ void correct(float* x, const float* noise, const float* residual, const char* stats,
                        const float* weights) {
    constexpr int width = 1024, stride = 1072;
    __shared__ float features[46];
    const unsigned row = blockIdx.x, tid = threadIdx.x;
    const unsigned axis = tid / 32, lane = tid & 31;
    if (tid < 7) {
        const float first = x[kSaved + row * kPhysical + tid];
        features[tid] = first;
        features[tid + 7] = x[row * kWidth + tid] - first;
    }
    if (tid < 32) features[14 + tid] = noise[row * kWidth + tid];
    // Same fixed-point sum of squares as the fused expert decoder.
    const long long squares = *reinterpret_cast<const long long*>(stats + row * 128 + 8);
    const float inv = rsqrtf(fmaf(float(squares), 1.f / (width * 1048576.f), 1.e-6f));
    __syncthreads();
    const float* w = weights + axis * stride;
    float v = 0.f;
    for (unsigned j = lane; j < 46; j += 32) v = fmaf(w[j], features[j], v);
    #pragma unroll
    for (unsigned j = lane; j < width; j += 32)
        v = fmaf(w[46 + j], residual[row * width + j] * inv, v);
    #pragma unroll
    for (int shift = 16; shift > 0; shift /= 2) v += __shfl_down_sync(0xffffffff, v, shift);
    if (!lane) x[row * kWidth + axis] += v + w[1070];
}
}  // namespace

// The parent owns the empty body graphs. KernelGraph supplies both
// the ordinary dependency edges and the programmatic edges inside each tail.
extern "C" int pi05_add_switch_v3(cudaGraph_t parent, float* x, float lo, float hi, unsigned cases,
                                cudaGraphNode_t* nodes, cudaGraph_t* bodies) {
    if (!parent || !x || !nodes || !bodies || (cases != 2 && cases != 3) ||
        !std::isfinite(lo) || !std::isfinite(hi) || hi <= lo)
        return cudaErrorInvalidValue;
    cudaGraphConditionalHandle predicate;
    auto rc = cudaGraphConditionalHandleCreate(&predicate, parent);
    if (rc != cudaSuccess) return rc;
    void* args[] = {&x, &predicate, &lo, &hi, &cases};
    cudaKernelNodeParams kernel = {};
    kernel.func = reinterpret_cast<void*>(choose);
    kernel.blockDim = dim3(32);
    kernel.gridDim = dim3(1);
    kernel.kernelParams = args;
    rc = cudaGraphAddKernelNode(nodes, parent, nullptr, 0, &kernel);
    if (rc != cudaSuccess) return rc;
    cudaGraphNodeParams branch = {};
    branch.type = cudaGraphNodeTypeConditional;
    branch.conditional.handle = predicate;
    branch.conditional.type = cudaGraphCondTypeSwitch;
    branch.conditional.size = cases;
#if CUDART_VERSION >= 13000
    rc = cudaGraphAddNode(nodes + 1, parent, nullptr, nullptr, 0, &branch);
#else
    rc = cudaGraphAddNode(nodes + 1, parent, nullptr, 0, &branch);
#endif
    if (rc != cudaSuccess) return rc;
    for (unsigned i = 0; i < cases; ++i) bodies[i] = branch.conditional.phGraph_out[i];
    return cudaSuccess;
}

extern "C" int pi05_add_extrapolation(cudaGraph_t body, float* x, float factor, cudaGraphNode_t* node) {
    if (!body || !x || !node) return cudaErrorInvalidValue;
    void* args[] = {&x, &factor};
    cudaKernelNodeParams kernel = {};
    kernel.func = reinterpret_cast<void*>(extrapolate);
    kernel.blockDim = dim3(64);
    kernel.gridDim = dim3(1);
    kernel.kernelParams = args;
    return cudaGraphAddKernelNode(node, body, nullptr, 0, &kernel);
}

extern "C" int pi05_add_readout(cudaGraph_t body, float* x, const float* noise, const float* residual,
                                const char* stats, const float* weights, cudaGraphNode_t* node) {
    if (!body || !x || !noise || !residual || !stats || !weights || !node) return cudaErrorInvalidValue;
    void* args[] = {&x, &noise, &residual, &stats, &weights};
    cudaKernelNodeParams kernel = {};
    kernel.func = reinterpret_cast<void*>(correct);
    kernel.blockDim = dim3(kArm * 32);
    kernel.gridDim = dim3(kRows);
    kernel.kernelParams = args;
    return cudaGraphAddKernelNode(node, body, nullptr, 0, &kernel);
}
