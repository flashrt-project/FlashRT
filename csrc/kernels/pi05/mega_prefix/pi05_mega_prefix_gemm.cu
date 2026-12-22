// SPDX-License-Identifier: Apache-2.0
// Pi0.5 prefix GEMMs for SM120a. Each kernel has an independent grid and
// shared memory budget. The NVFP4 tiles follow the CUTLASS K order and
// epilogue functors, including the conversion to UE4M3 block scales.
//
// Gemma Gate/Up interleaves the two [16384,2048] weights. GeGLU writes the
// compact [M,16384] NVFP4 input for Down directly. One full row group uses
// 128x256 tiles sharing the A panel. The split_last_pair schedule splits its final
// pair into two 128x128 tiles. A tail of up to 32 rows uses masked 32x128
// tiles and writes zero scales for the padded rows.
//
// The final Gemma layer uses 32x64 tiles to project just columns 2048..2559
// of the transposed FP8 QKV weight. K is rounded to BF16 before RoPE. The
// kernel writes both K and V to their cache slices. Prefix export still
// requires the original QKV projection.
//
// SigLIP uses 128x128 tiles for QKV and Up. Up fuses bias, GELU and NVFP4
// quantization with a staged writeback. Both the attention output and Down
// projections use 64x64 tiles with bias and an in-place residual add.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#define PI05_MEGA_FUSED_GEGLU 1
#include "pi05_mega_nvfp4_gemm.cuh"

namespace pi05_mega_tiles {
constexpr int P_SMEM = 98304;
#include "pi05_mega_gemma_gate_up_pair.cuh"
#include "pi05_mega_gemma_gate_up_tile.cuh"
#include "pi05_mega_fp8_tile.cuh"
}  // namespace pi05_mega_tiles

namespace pi05_mega_gemm {
using namespace pi05_mega_tiles;

// ───────────────────────────── Gemma Gate/Up ─────────────────────────────
constexpr int GU_N = 32768, GU_K = 2048;
constexpr int GU_SMEM = 3 * 27648;   // gemma_gate_up_pair's three K128 slots (the largest of the three tile types)
static_assert(4 * 18432 <= GU_SMEM && TileCfg<32, 128, 4>::SMEM <= GU_SMEM, "Gate/Up tiles");

struct GuArgs {
    const uint8_t* A; const uint8_t* SFA; const uint8_t* B; const uint8_t* SFB;
    uint8_t* D; uint8_t* SFD; const float* ag; const float* au; const float* nc;
    int M, R, tail, order;   // valid rows, full 128-row groups, valid rows of the last group (0..32), 0 pair-major / 1 row-major
};

__device__ __forceinline__ Fp4Gemm gu_gemm(const GuArgs& a) {
    Fp4Gemm g;
    g.A = a.A; g.SFA = a.SFA; g.B = a.B; g.SFB = a.SFB; g.bias = nullptr; g.C = nullptr; g.D = a.D; g.SFD = a.SFD;
    g.alpha = a.ag; g.alpha2 = a.au; g.nc = a.nc; g.beta = 0.f; g.M = a.M; g.N = GU_N; g.K = GU_K; g.epi = EPI_GEGLU_FP4;
    g.sk = nullptr; g.sk_tn = 0;
    return g;
}

template <int SPLIT>
__device__ __forceinline__ void gu_body(const GuArgs& a) {
    extern __shared__ __align__(128) uint8_t smem[];
    const Fp4Gemm g = gu_gemm(a);
    const int x = blockIdx.x;
    constexpr int PAIRS = SPLIT ? 127 : 128;
    const int npair = a.R * PAIRS, nsingle = SPLIT ? 2 * a.R : 0;
    if (x < npair) {
        // pair-major: adjacent CTAs take the same weight pair for successive row groups; row-major: the same rows
        const int row = a.order == 0 ? x % a.R : x / PAIRS, pair = a.order == 0 ? x / a.R : x % PAIRS;
        gemma_gate_up_pair(g, row, pair, smem);
    } else if (x < npair + nsingle) {
        const int y = x - npair;               // row y % R, column tile 254 + y / R
        gemma_gate_up_tile(g, y % a.R, 254 + y / a.R, smem);
    } else {
        const int col = x - npair - nsingle;   // 128-column interleaved tile of the short last row group
        fp4_gemm_tile<32, 128, 2, 4, 4>(g, a.R * 4, col, smem);
        // The reference GEMM computes all padded rows (zero inputs) and writes UE4M3 0 for them; do the same for the
        // rows of this scale atom that the masked tile leaves out (disjoint bytes from the epilogue's valid rows).
        const int r = threadIdx.x;
        if (r < 128 && r >= a.tail) {
            uint8_t* atom = a.SFD + (static_cast<size_t>(a.R) * (GU_N / 128) + col) * 512;
            *reinterpret_cast<uint32_t*>(atom + (r & 31) * 16 + ((r >> 5) & 3) * 4) = 0u;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 1) pi05_mega_gemma_gate_up_pairs(const GuArgs a) { gu_body<0>(a); }
extern "C" __global__ void __launch_bounds__(256, 1) pi05_mega_gemma_gate_up_split_last_pair(const GuArgs a) { gu_body<1>(a); }

// ───────────────────────────── Gemma QKV + RoPE ─────────────────────────────
constexpr int QKV_SMEM = 73728;   // reserved dynamic shared memory for the K/V launch
static_assert(4 * (32 + 256) * 64 <= QKV_SMEM && 4 * (128 + 64) * 64 <= QKV_SMEM && 4 * (96 + 128) * 64 <= QKV_SMEM, "QKV");
struct QkvArgs {
    const uint8_t* A; const uint8_t* B; __nv_bfloat16* Q; const float* sa; const float* sb;
    const __nv_bfloat16* rope; __nv_bfloat16* kc; __nv_bfloat16* vc; int M, R, col0;
};
// K/V-only (col0 = 2048): 32x64 tiles over the 512 K/V columns, every row (the last row tile masked).
extern "C" __global__ void __launch_bounds__(256, 1) pi05_mega_gemma_qkv_rope_kv32(const QkvArgs a) {
    extern __shared__ __align__(128) uint8_t smem[];
    const int u = blockIdx.x;
    fp8_tile<1, 64, true, 32, 2, 4>(a.A, a.B, a.Q, a.sa, a.sb, a.M, 2560, 2048, u / 8, 32 + u % 8, 0, smem, a.rope, a.kc, a.vc);
}
// ───────────────────────────── SigLIP QKV / Up ─────────────────────────────
constexpr int VG_SMEM = TileCfg<128, 128, 4>::SMEM;
static_assert(TileCfg<64, 128, 4>::SMEM <= VG_SMEM && 128 * (128 / 2 + 4) * 4 <= VG_SMEM, "vision tiles");
struct VArgs {
    const uint8_t* A; const uint8_t* SFA; const uint8_t* B; const uint8_t* SFB; const __nv_bfloat16* bias;
    void* D; uint8_t* SFD; const float* alpha; const float* nc; int M, N, K;
};
__device__ __forceinline__ Fp4Gemm v_gemm(const VArgs& a, int epi) {
    Fp4Gemm g;
    g.A = a.A; g.SFA = a.SFA; g.B = a.B; g.SFB = a.SFB; g.bias = a.bias; g.C = nullptr; g.D = a.D; g.SFD = a.SFD;
    g.alpha = a.alpha; g.alpha2 = nullptr; g.nc = a.nc; g.beta = 0.f; g.M = a.M; g.N = a.N; g.K = a.K; g.epi = epi;
    g.sk = nullptr; g.sk_tn = 0;
    return g;
}
extern "C" __global__ void __launch_bounds__(256, 1) pi05_mega_siglip_qkv_t128(const VArgs a) {
    extern __shared__ __align__(128) uint8_t smem[];
    const int nt = a.N / 128;
    fp4_gemm_tile<128, 128, 2, 4, 4>(v_gemm(a, EPI_BIAS), blockIdx.x / nt, blockIdx.x % nt, smem);
}
extern "C" __global__ void __launch_bounds__(256, 1) pi05_mega_siglip_up_t128(const VArgs a) {
    extern __shared__ __align__(128) uint8_t smem[];
    const int nt = a.N / 128;
    fp4_gemm_tile<128, 128, 2, 4, 4>(v_gemm(a, EPI_BIAS_GELU_FP4), blockIdx.x / nt, blockIdx.x % nt, smem);
}

__device__ __forceinline__ Fp4Gemm vdn_gemm(const VArgs& a) {
    Fp4Gemm g;
    g.A = a.A; g.SFA = a.SFA; g.B = a.B; g.SFB = a.SFB; g.bias = a.bias; g.C = static_cast<const __nv_bfloat16*>(a.D); g.D = a.D;
    g.SFD = nullptr; g.alpha = a.alpha; g.alpha2 = nullptr; g.nc = nullptr; g.beta = 1.f; g.M = a.M; g.N = a.N; g.K = a.K;
    g.epi = EPI_BIAS_RES; g.sk = nullptr; g.sk_tn = 0;
    return g;
}
// SigLIP bias + in-place residual NVFP4 GEMMs (O: K = 1152, Down: K = 4352), x [M,1152] += alpha * A W^T + bias.
extern "C" __global__ void __launch_bounds__(256, 1) pi05_mega_siglip_residual_t64(const VArgs a) {
    extern __shared__ __align__(128) uint8_t smem[];
    const int nt = a.N / 64;
    fp4_gemm_tile<64, 64, 2, 4, 4>(vdn_gemm(a), blockIdx.x / nt, blockIdx.x % nt, smem);
}
}  // namespace pi05_mega_gemm

// ───────────────────────────── host API ─────────────────────────────
namespace {
template <class K>
int set_smem(K kernel, int bytes) {
    return static_cast<int>(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
}
const void* kernel_by_name(const char* n, int& dyn);
}  // namespace

extern "C" {
// Gate/Up. Returns -1 for an unsupported shape (caller keeps the reference path), else a CUDA error code.
// variant: 0 pairs (all 128 pairs per full row group), 1 split_last_pair. order: 0 pair-major, 1 row-major. Writes *units.
int pi05_mega_gemma_gate_up(const void* A, const void* SFA, const void* B, const void* SFB, void* D, void* SFD, const float* ag,
                const float* au, const float* nc, int M, int variant, int order, int* units, cudaStream_t s) {
    const int R = M / 128, tail = M % 128;
    if (R < 1 || tail > 32 || (variant != 0 && variant != 1) || (order != 0 && order != 1)) return -1;
    pi05_mega_gemm::GuArgs a{static_cast<const uint8_t*>(A), static_cast<const uint8_t*>(SFA), static_cast<const uint8_t*>(B),
                 static_cast<const uint8_t*>(SFB), static_cast<uint8_t*>(D), static_cast<uint8_t*>(SFD), ag, au, nc,
                 M, R, tail, order};
    const int n = R * (variant ? 127 : 128) + (variant ? 2 * R : 0) + (tail ? 256 : 0);
    if (units) *units = n;
    auto k = variant ? pi05_mega_gemm::pi05_mega_gemma_gate_up_split_last_pair : pi05_mega_gemm::pi05_mega_gemma_gate_up_pairs;
    int e = set_smem(k, pi05_mega_gemm::GU_SMEM);
    if (e) return e;
    k<<<n, 256, pi05_mega_gemm::GU_SMEM, s>>>(a);
    return static_cast<int>(cudaGetLastError());
}

// Gemma final-layer K/V projection with RoPE. B has FP8 shape [2560,2048].
// Only tile 2 with col0 = 2048 is supported.
int pi05_mega_gemma_qkv_rope(const void* A, const void* B, void* Q, const float* sa, const float* sb, const void* rope, void* kc,
                      void* vc, int M, int col0, int tile, int* units, cudaStream_t s) {
    const int R = M / 128, tail = M % 128;
    if (M < 1 || (col0 != 0 && col0 != 2048) || tile < 0 || tile > 2 || (tile == 0 && tail > 32) || (tile == 2 && col0 != 2048))
        return -1;
    pi05_mega_gemm::QkvArgs a{static_cast<const uint8_t*>(A), static_cast<const uint8_t*>(B), static_cast<__nv_bfloat16*>(Q), sa, sb,
                  static_cast<const __nv_bfloat16*>(rope), static_cast<__nv_bfloat16*>(kc), static_cast<__nv_bfloat16*>(vc),
                  M, R, col0};
    int n;
    void (*k)(pi05_mega_gemm::QkvArgs);
    if (tile == 2) {
        n = ((M + 31) / 32) * 8;
        k = pi05_mega_gemm::pi05_mega_gemma_qkv_rope_kv32;
    } else {
        return -1;
    }
    if (units) *units = n;
    int e = set_smem(k, pi05_mega_gemm::QKV_SMEM);
    if (e) return e;
    k<<<n, 256, pi05_mega_gemm::QKV_SMEM, s>>>(a);
    return static_cast<int>(cudaGetLastError());
}

// Tile 0 (128x128) produces SigLIP QKV with bias (op 0) or quantized Up with bias and GELU (op 1).
int pi05_mega_siglip_gemm(const void* A, const void* SFA, const void* B, const void* SFB, const void* bias, void* D, void* SFD,
                const float* alpha, const float* nc, int M, int N, int K, int op, int tile, int* units, cudaStream_t s) {
    if (M % 128 != 0 || N % 128 != 0 || K % 128 != 0 || (op == 1 && (tile != 0 || !SFD || !nc)) || op < 0 || op > 1 ||
        tile < 0 || tile > 1)
        return -1;
    pi05_mega_gemm::VArgs a{static_cast<const uint8_t*>(A), static_cast<const uint8_t*>(SFA), static_cast<const uint8_t*>(B),
                static_cast<const uint8_t*>(SFB), static_cast<const __nv_bfloat16*>(bias), D, static_cast<uint8_t*>(SFD), alpha,
                nc, M, N, K};
    if (tile != 0) return -1;
    void (*k)(pi05_mega_gemm::VArgs) = op == 1 ? pi05_mega_gemm::pi05_mega_siglip_up_t128 : pi05_mega_gemm::pi05_mega_siglip_qkv_t128;
    const int n = (M / (tile == 0 ? 128 : 64)) * (N / 128);
    if (units) *units = n;
    int e = set_smem(k, pi05_mega_gemm::VG_SMEM);
    if (e) return e;
    k<<<n, 256, pi05_mega_gemm::VG_SMEM, s>>>(a);
    return static_cast<int>(cudaGetLastError());
}

// Tile 0 (64x64) adds bias and the residual in the SigLIP attention output and Down projections.
int pi05_mega_siglip_residual(const void* H, const void* SFH, const void* B, const void* SFB, const void* bias, void* x, const float* alpha,
               int M, int K, int tile, int* units, cudaStream_t s) {
    if (M % 64 != 0 || K % 128 != 0 || tile < 0 || tile > 2) return -1;
    pi05_mega_gemm::VArgs a{static_cast<const uint8_t*>(H), static_cast<const uint8_t*>(SFH), static_cast<const uint8_t*>(B),
                static_cast<const uint8_t*>(SFB), static_cast<const __nv_bfloat16*>(bias), x, nullptr, alpha, nullptr, M, 1152, K};
    if (tile != 0) return -1;
    void (*k)(pi05_mega_gemm::VArgs) = pi05_mega_gemm::pi05_mega_siglip_residual_t64;
    const int n = tile == 0 ? (M / 64) * 18 : tile == 1 ? (M / 32) * 18 : (M / 64) * 36;
    if (units) *units = n;
    int e = set_smem(k, pi05_mega_gemm::VG_SMEM);
    if (e) return e;
    k<<<n, 256, pi05_mega_gemm::VG_SMEM, s>>>(a);
    return static_cast<int>(cudaGetLastError());
}

// Static resources of one kernel of this object: [regs, local bytes, static smem, max threads, binary version,
// dynamic smem used by its launcher, occupancy (blocks/SM at that smem)]. Returns -1 for an unknown name.
int pi05_mega_prefix_gemm_kernel_info(const char* name, int* out7) {
    int dyn = 0;
    const void* f = kernel_by_name(name, dyn);
    if (!f) return -1;
    cudaFuncAttributes at{};
    cudaError_t e = cudaFuncGetAttributes(&at, f);
    if (e) return e;
    cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn);
    int occ = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, f, 256, dyn);
    out7[0] = at.numRegs; out7[1] = static_cast<int>(at.localSizeBytes); out7[2] = static_cast<int>(at.sharedSizeBytes);
    out7[3] = at.maxThreadsPerBlock; out7[4] = at.binaryVersion; out7[5] = dyn; out7[6] = occ;
    return 0;
}
}

namespace {
const void* kernel_by_name(const char* n, int& dyn) {
    struct E { const char* n; const void* f; int smem; };
    static const E tab[] = {
        {"pi05_mega_gemma_gate_up_pairs", reinterpret_cast<const void*>(pi05_mega_gemm::pi05_mega_gemma_gate_up_pairs), pi05_mega_gemm::GU_SMEM},
        {"pi05_mega_gemma_gate_up_split_last_pair", reinterpret_cast<const void*>(pi05_mega_gemm::pi05_mega_gemma_gate_up_split_last_pair), pi05_mega_gemm::GU_SMEM},
        {"pi05_mega_gemma_qkv_rope_kv32", reinterpret_cast<const void*>(pi05_mega_gemm::pi05_mega_gemma_qkv_rope_kv32), pi05_mega_gemm::QKV_SMEM},
        {"pi05_mega_siglip_qkv_t128", reinterpret_cast<const void*>(pi05_mega_gemm::pi05_mega_siglip_qkv_t128), pi05_mega_gemm::VG_SMEM},
        {"pi05_mega_siglip_up_t128", reinterpret_cast<const void*>(pi05_mega_gemm::pi05_mega_siglip_up_t128), pi05_mega_gemm::VG_SMEM},
        {"pi05_mega_siglip_residual_t64", reinterpret_cast<const void*>(pi05_mega_gemm::pi05_mega_siglip_residual_t64), pi05_mega_gemm::VG_SMEM},
    };
    for (const auto& e : tab)
        if (std::strcmp(e.n, n) == 0) {
            dyn = e.smem;
            return e.f;
        }
    return nullptr;
}
}  // namespace
