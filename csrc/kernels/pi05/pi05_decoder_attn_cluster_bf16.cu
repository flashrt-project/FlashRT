// SPDX-License-Identifier: Apache-2.0
// Attention of the Pi0.5 action rows over the cached prefix. See the header.
#include "pi05_decoder_attn_cluster_bf16.cuh"

#include <cmath>
#include <cstdint>

#include <cooperative_groups.h>

#include "pi05_rope_bf16.cuh"

namespace flash_rt {
namespace pi05_dec_attn_cluster {
namespace {

using pi05_rope_bf16::rope_chunk;

constexpr int HD = 256;                    // head width
constexpr int THREADS = 256;               // eight warps
constexpr int KB = 64;                     // keys per sub-block (eight per warp)
constexpr int MAX_SUB = 4;                 // sub-blocks a CTA takes
constexpr int MAX_CTAS = 8;                // CTAs of a cluster
constexpr int QG = HD / 32;                // 32-dim groups of a query
constexpr int VSTRIDE = HD * 2 + 16;       // bytes per staged V row (bank spread for ldmatrix)
constexpr int Q_WORDS = QG * 2 * 4 * 32;   // query fragments
constexpr int P_WORDS = 8 * 2 * 32;        // probability fragments of one sub-block
constexpr int STAT_WORDS = 2 * 8 * 16;     // per-warp row maxima and sums
constexpr int W_STRIDE = MAX_CTAS + 1;     // combine weights of a query + reciprocal sum
constexpr int W_WORDS = 16 * W_STRIDE;
constexpr int PARTIAL = 16 * HD + 32;      // floats per (query tile, CTA)

constexpr size_t smem_bytes(int sub) {
    return static_cast<size_t>(Q_WORDS + STAT_WORDS + W_WORDS + sub * P_WORDS) * 4 +
           static_cast<size_t>(sub) * KB * VSTRIDE;
}

__device__ __forceinline__ void cp_async_16(void* dst, const void* src, bool valid) {
    const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    const int n = valid ? 16 : 0;   // bytes past the source size are zero-filled
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "r"(n));
}

__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack_bf16(float x, float y) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(x, y);
    return *reinterpret_cast<const uint32_t*>(&v);
}

// grid (query tiles, CTAs of a cluster); cluster (1, gridDim.y). CTA y takes
// keys [y * sub * 64, (y + 1) * sub * 64).
//
// FROM_QKV false: Q is [queries, 256], K and V hold every key, and
// valid = *seqused if given, else kv_len.
// FROM_QKV true: Q is the QKV projection of the action rows,
// [rows, (heads + 2) * 256], and `rope` their (cos, sin) pairs [rows, 256].
// Queries and the rows' own K get their RoPE here, as qkv_split_rope applies
// it. K and V hold the prefix keys [0, prefix); the action rows are keys
// [prefix, prefix + rows), read from the projection. prefix = *seqused if
// given, else prefix_len.
template <bool FROM_QKV>
__global__ void __launch_bounds__(THREADS)
attn_kernel(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ K,
            const __nv_bfloat16* __restrict__ V, __nv_bfloat16* __restrict__ O, float* partials,
            int queries, int kv_len, const int* __restrict__ seqused, float scale, int sub,
            const __nv_bfloat16* __restrict__ rope, int heads, int prefix_len) {
    extern __shared__ __align__(16) uint32_t smem[];
    uint32_t* sQ = smem;                                        // [QG * 2][4][32]
    float* stat = reinterpret_cast<float*>(sQ + Q_WORDS);       // [2][8][16]
    float* sW = stat + STAT_WORDS;                              // [16][W_STRIDE]
    uint32_t* sP = reinterpret_cast<uint32_t*>(sW + W_WORDS);   // [sub][8][2][32]
    uint8_t* sV = reinterpret_cast<uint8_t*>(sP + sub * P_WORDS);

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, h = lane >> 2, l = lane & 3;
    const int q0 = blockIdx.x * 16;
    const int ctas = gridDim.y;
    const int key0 = blockIdx.y * sub * KB;
    const int qkv_dim = (heads + 2) * HD;
    // Keys below `prefix` come from K and V; in FROM_QKV the rest are the action rows.
    const int prefix = FROM_QKV ? min(seqused ? seqused[0] : prefix_len, kv_len) : 0;
    const int valid = FROM_QKV ? min(prefix + queries / heads, kv_len)
                               : (seqused ? min(seqused[0], kv_len) : kv_len);

    // The CTA's V rows, staged while the scores are computed.
    for (int c = tid; c < sub * KB * (HD / 8); c += THREADS) {
        const int row = c / (HD / 8), col = c % (HD / 8);
        const int key = key0 + row;
        const bool ok = key < valid;
        const __nv_bfloat16* src = V + static_cast<size_t>(ok ? key : 0) * HD + col * 8;
        if (FROM_QKV && ok && key >= prefix)
            src = Q + static_cast<size_t>(key - prefix) * qkv_dim + (heads + 1) * HD + col * 8;
        cp_async_16(sV + row * VSTRIDE + col * 16, src, ok);
    }
    asm volatile("cp.async.commit_group;\n" ::);
    // The query tile in fragment order: one 16-byte chunk is (row, group, l).
    for (int c = tid; c < 16 * QG * 4; c += THREADS) {
        const int ll = c & 3;
        const int g = (c >> 2) % QG;
        const int r = (c >> 2) / QG;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (q0 + r < queries) {
            if (FROM_QKV) {
                const int row = (q0 + r) / heads, head = (q0 + r) % heads;
                v = rope_chunk(Q + static_cast<size_t>(row) * qkv_dim + head * HD + g * 32 + ll * 8,
                               rope + static_cast<size_t>(row) * HD + g * 32 + ll * 8);
            } else {
                v = *reinterpret_cast<const uint4*>(Q + static_cast<size_t>(q0 + r) * HD + g * 32 + ll * 8);
            }
        }
        uint32_t* base = sQ + g * 256 + (r & 7) * 4 + ll;
        const int hi = r >> 3;
        base[(0 + hi) * 32] = v.x;
        base[(2 + hi) * 32] = v.y;
        base[(4 + hi) * 32] = v.z;
        base[(6 + hi) * 32] = v.w;
    }
    __syncthreads();

    // Scores. In sub-block s the warp owns keys key0 + s * 64 + warp * 8 + [0, 8);
    // lane (h, l) loads key + h and ends with queries h and h + 8 at keys + 2l, + 2l + 1.
    float sc[MAX_SUB][4];
    float m0 = -INFINITY, m1 = -INFINITY;
#pragma unroll
    for (int s = 0; s < MAX_SUB; ++s) {
#pragma unroll
        for (int i = 0; i < 4; ++i) sc[s][i] = 0.f;
        if (s < sub) {
            const int kbase = key0 + s * KB + warp * 8;
            uint4 kf[QG];
#pragma unroll
            for (int g = 0; g < QG; ++g) {
                kf[g] = make_uint4(0u, 0u, 0u, 0u);
                const int key = kbase + h;
                if (FROM_QKV && key >= prefix) {
                    if (key < valid)
                        kf[g] = rope_chunk(
                            Q + static_cast<size_t>(key - prefix) * qkv_dim + heads * HD + g * 32 + l * 8,
                            rope + static_cast<size_t>(key - prefix) * HD + g * 32 + l * 8);
                } else if (key < valid) {
                    kf[g] = *reinterpret_cast<const uint4*>(K + static_cast<size_t>(key) * HD + g * 32 + l * 8);
                }
            }
#pragma unroll
            for (int g = 0; g < QG; ++g) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const uint32_t* f = sQ + g * 256 + j * 128 + lane;
                    mma_bf16(sc[s], f[0], f[32], f[64], f[96],
                             j == 0 ? kf[g].x : kf[g].z, j == 0 ? kf[g].y : kf[g].w);
                }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) sc[s][i] *= scale;
            if (kbase + 2 * l < valid) { m0 = fmaxf(m0, sc[s][0]); m1 = fmaxf(m1, sc[s][2]); }
            if (kbase + 2 * l + 1 < valid) { m0 = fmaxf(m0, sc[s][1]); m1 = fmaxf(m1, sc[s][3]); }
        }
    }
    // The CTA's maxima: the four lanes of a row group, then the eight warps.
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1)); m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1)); m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));
    if (l == 0) { stat[warp * 16 + h] = m0; stat[warp * 16 + h + 8] = m1; }
    __syncthreads();
    m0 = stat[h]; m1 = stat[h + 8];
#pragma unroll
    for (int w = 1; w < 8; ++w) { m0 = fmaxf(m0, stat[w * 16 + h]); m1 = fmaxf(m1, stat[w * 16 + h + 8]); }

    // Probabilities relative to the CTA's maximum, their sums, BF16 fragments.
    float s0 = 0.f, s1 = 0.f;
#pragma unroll
    for (int s = 0; s < MAX_SUB; ++s) {
        if (s < sub) {
            const int k2 = key0 + s * KB + warp * 8 + 2 * l;
            const bool v0 = k2 < valid, v1 = k2 + 1 < valid;
            const float p0 = v0 ? expf(sc[s][0] - m0) : 0.f, p1 = v1 ? expf(sc[s][1] - m0) : 0.f;
            const float p2 = v0 ? expf(sc[s][2] - m1) : 0.f, p3 = v1 ? expf(sc[s][3] - m1) : 0.f;
            sP[s * P_WORDS + warp * 64 + lane] = pack_bf16(p0, p1);
            sP[s * P_WORDS + warp * 64 + 32 + lane] = pack_bf16(p2, p3);
            s0 += p0 + p1;
            s1 += p2 + p3;
        }
    }
    s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
    s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
    float* sums = stat + 8 * 16;
    if (l == 0) { sums[warp * 16 + h] = s0; sums[warp * 16 + h + 8] = s1; }
    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();
    s0 = sums[h]; s1 = sums[h + 8];
#pragma unroll
    for (int w = 1; w < 8; ++w) { s0 += sums[w * 16 + h]; s1 += sums[w * 16 + h + 8]; }

    // P V of the CTA's keys in k16 steps; warp w owns dims [32w, 32w + 32).
    float acc[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[j][i] = 0.f;
#pragma unroll
    for (int s = 0; s < MAX_SUB; ++s) {
        if (s < sub) {
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint32_t* p = sP + s * P_WORDS + (2 * ks) * 64 + lane;
                const uint32_t a0 = p[0], a1 = p[32], a2 = p[64], a3 = p[96];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(
                        sV + (s * KB + ks * 16 + (lane & 15)) * VSTRIDE + (warp * 4 + j) * 16));
                    uint32_t b0, b1;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(b0), "=r"(b1) : "r"(addr));
                    mma_bf16(acc[j], a0, a1, a2, a3, b0, b1);
                }
            }
        }
    }
    float* tile = partials + static_cast<size_t>(blockIdx.x) * ctas * PARTIAL;
    float* part = tile + blockIdx.y * PARTIAL;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int dim = (warp * 4 + j) * 8 + 2 * l;
        *reinterpret_cast<float2*>(part + h * HD + dim) = make_float2(acc[j][0], acc[j][1]);
        *reinterpret_cast<float2*>(part + (h + 8) * HD + dim) = make_float2(acc[j][2], acc[j][3]);
    }
    if (warp == 0 && l == 0) {
        part[16 * HD + h] = m0; part[16 * HD + h + 8] = m1;
        part[16 * HD + 16 + h] = s0; part[16 * HD + 16 + h + 8] = s1;
    }

    // Every CTA of the cluster has left its partial.
    __threadfence();
    cooperative_groups::this_cluster().sync();

    // Combine weights of the tile's queries: e^(m_b - M), and 1 / sum_b e^(m_b - M) s_b.
    if (tid < 16) {
        float mb[MAX_CTAS];
        float top = -INFINITY;
#pragma unroll
        for (int b = 0; b < MAX_CTAS; ++b) {
            mb[b] = b < ctas ? tile[b * PARTIAL + 16 * HD + tid] : -INFINITY;
            top = fmaxf(top, mb[b]);
        }
        float denom = 0.f;
#pragma unroll
        for (int b = 0; b < MAX_CTAS; ++b) {
            float w = 0.f;
            if (b < ctas && mb[b] != -INFINITY) {     // a CTA past the valid keys adds nothing
                w = expf(mb[b] - top);
                denom += w * tile[b * PARTIAL + 16 * HD + 16 + tid];
            }
            sW[tid * W_STRIDE + b] = w;
        }
        sW[tid * W_STRIDE + MAX_CTAS] = 1.0f / denom;
    }
    __syncthreads();
    // An item is (query, four dims); CTA y takes every ctas-th one.
    for (int i = tid * ctas + blockIdx.y; i < 16 * (HD / 4); i += THREADS * ctas) {
        const int r = i / (HD / 4), d = (i % (HD / 4)) * 4;
        if (q0 + r >= queries) continue;
        float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
#pragma unroll
        for (int b = 0; b < MAX_CTAS; ++b) {
            if (b < ctas) {
                const float w = sW[r * W_STRIDE + b];
                const float4 v = *reinterpret_cast<const float4*>(tile + b * PARTIAL + r * HD + d);
                o0 += w * v.x; o1 += w * v.y; o2 += w * v.z; o3 += w * v.w;
            }
        }
        const float inv = sW[r * W_STRIDE + MAX_CTAS];
        __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(O + static_cast<size_t>(q0 + r) * HD + d);
        dst[0] = __floats2bfloat162_rn(o0 * inv, o1 * inv);
        dst[1] = __floats2bfloat162_rn(o2 * inv, o3 * inv);
    }
}

bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }

// Sub-blocks per CTA and CTAs per cluster for kv_len keys; false past the largest shape.
bool layout(int kv_len, int* sub, int* ctas) {
    for (int s = 1; s <= MAX_SUB; ++s) {
        const int c = (kv_len + s * KB - 1) / (s * KB);
        if (c <= MAX_CTAS) {
            *sub = s;
            *ctas = c;
            return true;
        }
    }
    return false;
}

}  // namespace

int max_kv_len() { return MAX_SUB * KB * MAX_CTAS; }

size_t scratch_floats(int rows, int heads, int kv_len) {
    int sub = 0, ctas = 0;
    if (rows < 1 || heads < 1 || kv_len < 1 || !layout(kv_len, &sub, &ctas)) return 0;
    return static_cast<size_t>((rows * heads + 15) / 16) * ctas * PARTIAL;
}

namespace {

template <bool FROM_QKV>
int launch(const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V, __nv_bfloat16* O,
           int rows, int heads, int head_dim, int kv_len, const int* seqused, float scale, float* scratch,
           const __nv_bfloat16* rope, int prefix_len, cudaStream_t stream) {
    int sub = 0, ctas = 0;
    if (head_dim != HD || rows < 1 || heads < 1 || kv_len < 1 || scratch == nullptr ||
        !layout(kv_len, &sub, &ctas))
        return static_cast<int>(cudaErrorInvalidValue);
    // 16-byte loads of Q, K and V (cp.async for V), and of the partials.
    if (!aligned16(Q) || !aligned16(K) || !aligned16(V) || !aligned16(scratch) ||
        (FROM_QKV && !aligned16(rope)))
        return static_cast<int>(cudaErrorInvalidValue);
    // Per context, so set on every launch (a launch is a graph capture, not a replay).
    const cudaError_t smem_rc = cudaFuncSetAttribute(
        attn_kernel<FROM_QKV>, cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(smem_bytes(MAX_SUB)));
    if (smem_rc != cudaSuccess) return static_cast<int>(smem_rc);
    const int queries = rows * heads;
    cudaLaunchAttribute attribute[1];
    attribute[0].id = cudaLaunchAttributeClusterDimension;
    attribute[0].val.clusterDim.x = 1;
    attribute[0].val.clusterDim.y = ctas;
    attribute[0].val.clusterDim.z = 1;
    cudaLaunchConfig_t config = {};
    config.gridDim = dim3((queries + 15) / 16, ctas, 1);
    config.blockDim = dim3(THREADS, 1, 1);
    config.dynamicSmemBytes = smem_bytes(sub);
    config.stream = stream;
    config.attrs = attribute;
    config.numAttrs = 1;
    return static_cast<int>(cudaLaunchKernelEx(&config, attn_kernel<FROM_QKV>, Q, K, V, O, scratch, queries,
                                               kv_len, seqused, scale, sub, rope, heads, prefix_len));
}

}  // namespace

int attn(const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V, __nv_bfloat16* O,
         int rows, int heads, int head_dim, int kv_len, const int* seqused, float scale, float* scratch,
         cudaStream_t stream) {
    return launch<false>(Q, K, V, O, rows, heads, head_dim, kv_len, seqused, scale, scratch, nullptr, 0,
                         stream);
}

int attn_qkv(const __nv_bfloat16* qkv, const __nv_bfloat16* rope, const __nv_bfloat16* K,
             const __nv_bfloat16* V, __nv_bfloat16* O, int rows, int heads, int head_dim, int kv_len,
             const int* prefix, int prefix_len, float scale, float* scratch, cudaStream_t stream) {
    if (rope == nullptr || (prefix == nullptr && (prefix_len < 0 || prefix_len + rows > kv_len)))
        return static_cast<int>(cudaErrorInvalidValue);
    return launch<true>(qkv, K, V, O, rows, heads, head_dim, kv_len, prefix, scale, scratch, rope,
                        prefix_len, stream);
}

}  // namespace pi05_dec_attn_cluster
}  // namespace flash_rt
