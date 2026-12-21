// SPDX-License-Identifier: Apache-2.0
// The skinny FP8 decoder family for up to 64 rows a CTA on sm_120a. See the header.
#include "pi05_decoder_skinny_wide_sm120.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace flash_rt {
namespace pi05_dec_skinny_wide {
namespace {

// ── helpers: the skinny family's (pi05_decoder_skinny_fp8_sm120.cu) ─────────
__device__ __forceinline__ void mma_e4m3(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void cp_async_16(void* dst, const void* src, bool valid) {
    const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    const int n = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "r"(n));
}

__device__ __forceinline__ uint4 ldg_stream(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ void pdl_prologue() {
    asm volatile("griddepcontrol.launch_dependents;\n" ::);
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
}

__device__ __forceinline__ uint8_t to_e4m3_bits(float v) {
    const __nv_fp8_e4m3 q(fminf(fmaxf(v, -448.0f), 448.0f));
    return *reinterpret_cast<const uint8_t*>(&q);
}

// ── gemm: one weight slice in registers over up to four 16-row tiles ────────
constexpr int MT = MAX_ROWS / 16;

template <int BN, int KC, int NW, bool ABF16, bool PDL>
__global__ void __launch_bounds__(NW * 32)
gemm_kernel(const void* __restrict__ A_, const float* __restrict__ a_scale,
            const uint8_t* __restrict__ W, float* __restrict__ partials, int M, int N, int K, int tpc) {
    constexpr int THREADS = NW * 32;
    constexpr int NT = BN / 8;
    constexpr int NTW = NT / NW;
    constexpr int KG = KC / 64;
    constexpr int ASTRIDE = KC + 16;
    static_assert(NT % NW == 0, "n8 tiles must split across warps");
    __shared__ __align__(16) uint8_t sA[MT * 16 * ASTRIDE];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, h = lane >> 2, l = lane & 3;
    const int n0 = blockIdx.x * BN;
    const int kb = blockIdx.y * KC;
    const int m0 = blockIdx.z * tpc * 16;
    const int tiles = min(tpc, (M - m0 + 15) / 16);

    uint4 w[KG][NTW];
#pragma unroll
    for (int g = 0; g < KG; ++g)
#pragma unroll
        for (int t = 0; t < NTW; ++t) {
            const int n = n0 + (warp * NTW + t) * 8 + h;
            w[g][t] = ldg_stream(W + static_cast<size_t>(n) * K + kb + g * 64 + l * 16);
        }

    if constexpr (PDL) pdl_prologue();

    const int ach = tiles * 16 * (KC / 16);
    if constexpr (!ABF16) {
        const uint8_t* A = static_cast<const uint8_t*>(A_);
        for (int c = tid; c < ach; c += THREADS) {
            const int row = c / (KC / 16);
            const int ko = (c % (KC / 16)) * 16;
            const bool v = m0 + row < M;
            cp_async_16(sA + row * ASTRIDE + ko, A + static_cast<size_t>(v ? m0 + row : 0) * K + kb + ko, v);
        }
        asm volatile("cp.async.commit_group;\n" ::);
        asm volatile("cp.async.wait_group 0;\n" ::);
    } else {
        const __nv_bfloat16* A = static_cast<const __nv_bfloat16*>(A_);
        const float inv = 1.0f / (*a_scale);
        for (int c = tid; c < ach; c += THREADS) {
            const int row = c / (KC / 16);
            const int ko = (c % (KC / 16)) * 16;
            uint8_t q[16];
            if (m0 + row < M) {
                const __nv_bfloat16* src = A + static_cast<size_t>(m0 + row) * K + kb + ko;
                const uint4 p0 = *reinterpret_cast<const uint4*>(src);
                const uint4 p1 = *reinterpret_cast<const uint4*>(src + 8);
                const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&p0);
                const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&p1);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 f0 = __bfloat1622float2(b0[i]);
                    const float2 f1 = __bfloat1622float2(b1[i]);
                    q[2 * i] = to_e4m3_bits(f0.x * inv);
                    q[2 * i + 1] = to_e4m3_bits(f0.y * inv);
                    q[8 + 2 * i] = to_e4m3_bits(f1.x * inv);
                    q[8 + 2 * i + 1] = to_e4m3_bits(f1.y * inv);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) q[i] = 0;
            }
            *reinterpret_cast<uint4*>(sA + row * ASTRIDE + ko) = *reinterpret_cast<const uint4*>(q);
        }
    }
    __syncthreads();

    float* base = partials + static_cast<size_t>(blockIdx.y) * M * N;
    for (int mt = 0; mt < tiles; ++mt) {
        const uint8_t* tA = sA + mt * 16 * ASTRIDE;
        float acc[NTW][4];
#pragma unroll
        for (int t = 0; t < NTW; ++t)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[t][i] = 0.f;

        // mma logical k (4l+i | 16+4l+i) <-> physical kb + g*64 + 16l + 8j + (i | 4+i)
#pragma unroll
        for (int g = 0; g < KG; ++g) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint8_t* r0 = tA + h * ASTRIDE + g * 64 + l * 16 + j * 8;
                const uint8_t* r1 = r0 + 8 * ASTRIDE;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(r0);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(r1);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(r0 + 4);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(r1 + 4);
#pragma unroll
                for (int t = 0; t < NTW; ++t) {
                    const uint32_t b0 = j == 0 ? w[g][t].x : w[g][t].z;
                    const uint32_t b1 = j == 0 ? w[g][t].y : w[g][t].w;
                    mma_e4m3(acc[t], a0, a1, a2, a3, b0, b1);
                }
            }
        }

#pragma unroll
        for (int t = 0; t < NTW; ++t) {
            const int col = n0 + (warp * NTW + t) * 8 + 2 * l;
            const int row0 = m0 + mt * 16 + h;
            if (row0 < M)
                *reinterpret_cast<float2*>(base + static_cast<size_t>(row0) * N + col) =
                    make_float2(acc[t][0], acc[t][1]);
            if (row0 + 8 < M)
                *reinterpret_cast<float2*>(base + static_cast<size_t>(row0 + 8) * N + col) =
                    make_float2(acc[t][2], acc[t][3]);
        }
    }
}

// ── attn: the skinny attn's tile over up to four 16-row query tiles ────────
namespace attn_impl {

constexpr int HD = 256;
constexpr int KCH = 64;                 // keys per CTA
constexpr int THREADS = 128;            // 4 warps
constexpr int KSTR = HD + 8;            // bf16 elements per K/V/Q smem row
constexpr int PSTR = KCH + 8;           // bf16 elements per P smem row
constexpr int PART = 2 * MAX_ROWS + MAX_ROWS * HD;   // floats per split partial: m[64], l[64], O[64][256]
constexpr int MAX_SPLITS = 32;
constexpr size_t SMEM = (2 * KCH + 16) * KSTR * 2 + 16 * PSTR * 2 + 16 * KCH * 4 + 32 * 4;

__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t& r0, uint32_t& r1, const void* p) {
    const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(a));
}

__device__ __forceinline__ uint32_t ld32(const __nv_bfloat16* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

// One CTA per (key chunk, head, sample): its keys and values staged once; per
// 16-row query tile S = Q K^T, row max and exp-sum, O = P V, written as the
// tile's rows of an FP32 partial for the combine kernel.
template <bool PDL>
__global__ void __launch_bounds__(THREADS)
attn_split_kernel(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ K,
                  const __nv_bfloat16* __restrict__ V, int rows, int heads, int q_row_stride,
                  int kv_len, const int* __restrict__ seqused, long long kv_sample_stride,
                  float scale, float* __restrict__ scratch, int splits, int tpc) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    __nv_bfloat16* sK = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* sV = sK + KCH * KSTR;
    __nv_bfloat16* sQ = sV + KCH * KSTR;
    __nv_bfloat16* sP = sQ + 16 * KSTR;
    float* sS = reinterpret_cast<float*>(sP + 16 * PSTR);
    float* sM = sS + 16 * KCH;
    float* sL = sM + 16;

    const int groups = (rows + 16 * tpc - 1) / (16 * tpc);
    const int split = blockIdx.x, head = blockIdx.y, sample = blockIdx.z / groups;
    const int first = (blockIdx.z % groups) * tpc;          // the CTA's first 16-row tile
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    if constexpr (PDL) pdl_prologue();

    const int valid = seqused ? seqused[0] : kv_len;
    const int k0 = split * KCH;
    const __nv_bfloat16* Kb = K + static_cast<size_t>(sample) * kv_sample_stride * HD;
    const __nv_bfloat16* Vb = V + static_cast<size_t>(sample) * kv_sample_stride * HD;
    const __nv_bfloat16* Qb = Q + static_cast<size_t>(sample) * rows * q_row_stride + head * HD;
    float* part = scratch + (static_cast<size_t>(sample * heads + head) * splits + split) * PART;
    const int last = min(first + tpc, (rows + 15) / 16);

    for (int c = tid; c < KCH * (HD / 8); c += THREADS) {
        const int r = c / (HD / 8);
        const int d = (c % (HD / 8)) * 8;
        const bool ok = (k0 + r) < valid && (k0 + r) < kv_len;
        const size_t src = static_cast<size_t>(ok ? k0 + r : 0) * HD + d;
        cp_async_16(sK + r * KSTR + d, Kb + src, ok);
    }
    for (int c = tid; c < 16 * (HD / 8); c += THREADS) {
        const int r = first * 16 + c / (HD / 8);
        const int d = (c % (HD / 8)) * 8;
        const bool ok = r < rows;
        cp_async_16(sQ + (r - first * 16) * KSTR + d, Qb + static_cast<size_t>(ok ? r : 0) * q_row_stride + d, ok);
    }
    asm volatile("cp.async.commit_group;\n" ::);
    for (int c = tid; c < KCH * (HD / 8); c += THREADS) {
        const int r = c / (HD / 8);
        const int d = (c % (HD / 8)) * 8;
        const bool ok = (k0 + r) < valid && (k0 + r) < kv_len;
        const size_t src = static_cast<size_t>(ok ? k0 + r : 0) * HD + d;
        cp_async_16(sV + r * KSTR + d, Vb + src, ok);
    }
    asm volatile("cp.async.commit_group;\n" ::);

    for (int tile = first; tile < last; ++tile) {
        const int q0 = tile * 16;
        if (tile == first) {
            asm volatile("cp.async.wait_group 1;\n" ::);   // K and Q landed; V still in flight
        } else {
            // the previous tile is done with sQ, sS, sP, sM, sL (barrier at the loop's end)
            for (int c = tid; c < 16 * (HD / 8); c += THREADS) {
                const int r = c / (HD / 8);
                const int d = (c % (HD / 8)) * 8;
                const bool ok = q0 + r < rows;
                cp_async_16(sQ + r * KSTR + d, Qb + static_cast<size_t>(ok ? q0 + r : 0) * q_row_stride + d, ok);
            }
            asm volatile("cp.async.commit_group;\n" ::);
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();

        // S = Q K^T for this warp's 16 keys (two n8 tiles).
        float s[2][4];
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) s[j][e] = 0.f;
#pragma unroll
        for (int ks = 0; ks < HD / 16; ++ks) {
            const int d0 = ks * 16 + 2 * t;
            const uint32_t a0 = ld32(sQ + g * KSTR + d0);
            const uint32_t a1 = ld32(sQ + (g + 8) * KSTR + d0);
            const uint32_t a2 = ld32(sQ + g * KSTR + d0 + 8);
            const uint32_t a3 = ld32(sQ + (g + 8) * KSTR + d0 + 8);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int key = (warp * 2 + j) * 8 + g;
                const uint32_t b0 = ld32(sK + key * KSTR + d0);
                const uint32_t b1 = ld32(sK + key * KSTR + d0 + 8);
                mma_bf16(s[j], a0, a1, a2, a3, b0, b1);
            }
        }
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int row = g + (e >= 2 ? 8 : 0);
                const int key = (warp * 2 + j) * 8 + 2 * t + (e & 1);
                sS[row * KCH + key] = (k0 + key) < valid ? s[j][e] * scale : -INFINITY;
            }
        __syncthreads();

        // Row statistics and P = exp(S - m): 8 threads per row, 8 keys each.
        {
            const int row = tid >> 3, prt = tid & 7;
            float m = -INFINITY;
#pragma unroll
            for (int k = 0; k < 8; ++k) m = fmaxf(m, sS[row * KCH + prt * 8 + k]);
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
            float l = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float v = sS[row * KCH + prt * 8 + k];
                const float pval = (m == -INFINITY) ? 0.f : __expf(v - m);
                l += pval;
                sP[row * PSTR + prt * 8 + k] = __float2bfloat16(pval);
            }
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
            if (prt == 0) { sM[row] = m; sL[row] = l; }
        }
        if (tile == first) asm volatile("cp.async.wait_group 0;\n" ::);   // V landed
        __syncthreads();

        // O = P V for this warp's 64 output dims (eight n8 tiles).
        float o[8][4];
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) o[j][e] = 0.f;
#pragma unroll
        for (int ks = 0; ks < KCH / 16; ++ks) {
            const int kk = ks * 16 + 2 * t;
            const uint32_t a0 = ld32(sP + g * PSTR + kk);
            const uint32_t a1 = ld32(sP + (g + 8) * PSTR + kk);
            const uint32_t a2 = ld32(sP + g * PSTR + kk + 8);
            const uint32_t a3 = ld32(sP + (g + 8) * PSTR + kk + 8);
            const __nv_bfloat16* vrow = sV + (ks * 16 + (lane & 15)) * KSTR + warp * 64;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t b0, b1;
                ldmatrix_x2_trans(b0, b1, vrow + j * 8);
                mma_bf16(o[j], a0, a1, a2, a3, b0, b1);
            }
        }

        if (tid < 16) { part[q0 + tid] = sM[tid]; part[MAX_ROWS + q0 + tid] = sL[tid]; }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = warp * 64 + j * 8 + 2 * t;
            *reinterpret_cast<float2*>(part + 2 * MAX_ROWS + (q0 + g) * HD + d) = make_float2(o[j][0], o[j][1]);
            *reinterpret_cast<float2*>(part + 2 * MAX_ROWS + (q0 + g + 8) * HD + d) = make_float2(o[j][2], o[j][3]);
        }
        __syncthreads();
    }
}

// One CTA per (row, head, sample); thread owns two output dims (the skinny
// attn's combine over this partial layout).
template <bool PDL>
__global__ void __launch_bounds__(THREADS)
attn_combine_kernel(const float* __restrict__ scratch, __nv_bfloat16* __restrict__ O, int rows,
                    int heads, int q_row_stride, int splits) {
    __shared__ float sW[MAX_SPLITS];
    __shared__ float sInv;
    const int row = blockIdx.x, head = blockIdx.y, sample = blockIdx.z;
    const int tid = threadIdx.x;
    if constexpr (PDL) pdl_prologue();
    const float* base = scratch + static_cast<size_t>(sample * heads + head) * splits * PART;
    if (tid < 32) {
        const float ms = tid < splits ? base[tid * PART + row] : -INFINITY;
        const float ls = tid < splits ? base[tid * PART + MAX_ROWS + row] : 0.f;
        float M = ms;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
        const float w = (ms == -INFINITY) ? 0.f : __expf(ms - M);
        float L = w * ls;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) L += __shfl_xor_sync(0xffffffffu, L, o);
        sW[tid] = w;
        if (tid == 0) sInv = 1.0f / L;
    }
    __syncthreads();
    float acc0 = 0.f, acc1 = 0.f;
#pragma unroll 8
    for (int sp = 0; sp < splits; ++sp) {
        const float2 ov = *reinterpret_cast<const float2*>(base + sp * PART + 2 * MAX_ROWS + row * HD + 2 * tid);
        const float w = sW[sp];
        acc0 += w * ov.x;
        acc1 += w * ov.y;
    }
    *reinterpret_cast<__nv_bfloat162*>(
        O + (static_cast<size_t>(sample) * rows + row) * q_row_stride + head * HD + 2 * tid) =
        __floats2bfloat162_rn(acc0 * sInv, acc1 * sInv);
}

}  // namespace attn_impl

template <typename... Args>
int launch_ex(const void* fn, dim3 grid, dim3 block, size_t smem, cudaStream_t stream, bool pdl, Args... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = pdl ? 1 : 0;
    void* pargs[] = {(void*)&args...};
    return static_cast<int>(cudaLaunchKernelExC(&cfg, fn, pargs));
}

template <int BN, int KC, int NW, bool ABF16>
int launch_gemm(const void* A, const float* a_scale, const void* W, float* partials, int M, int N, int K,
                int tpc, bool pdl, cudaStream_t stream) {
    if (M < 1 || N % BN != 0 || K % KC != 0 || tpc < 1 || tpc > MT) return static_cast<int>(cudaErrorInvalidValue);
    const dim3 grid(N / BN, K / KC, (M + 16 * tpc - 1) / (16 * tpc));
    const uint8_t* w = static_cast<const uint8_t*>(W);
    if (pdl)
        return launch_ex((const void*)gemm_kernel<BN, KC, NW, ABF16, true>, grid, dim3(NW * 32), 0, stream, true,
                         A, a_scale, w, partials, M, N, K, tpc);
    return launch_ex((const void*)gemm_kernel<BN, KC, NW, ABF16, false>, grid, dim3(NW * 32), 0, stream, false,
                     A, a_scale, w, partials, M, N, K, tpc);
}

// The skinny gemm's configurations, same numbering (pi05_dec_skinny::config_*).
template <bool ABF16>
int dispatch_gemm(const void* A, const float* a_scale, const void* W, float* partials, int M, int N, int K,
                  int cfg, int tpc, bool pdl, cudaStream_t stream) {
    switch (cfg) {
        case 0: return launch_gemm<128, 256, 4, ABF16>(A, a_scale, W, partials, M, N, K, tpc, pdl, stream);
        case 1: return launch_gemm<64, 256, 4, ABF16>(A, a_scale, W, partials, M, N, K, tpc, pdl, stream);
        case 2: return launch_gemm<128, 128, 4, ABF16>(A, a_scale, W, partials, M, N, K, tpc, pdl, stream);
        case 3: return launch_gemm<64, 128, 4, ABF16>(A, a_scale, W, partials, M, N, K, tpc, pdl, stream);
        case 4: return launch_gemm<128, 512, 4, ABF16>(A, a_scale, W, partials, M, N, K, tpc, pdl, stream);
        case 5: return launch_gemm<64, 512, 4, ABF16>(A, a_scale, W, partials, M, N, K, tpc, pdl, stream);
        case 6: return launch_gemm<128, 256, 8, ABF16>(A, a_scale, W, partials, M, N, K, tpc, pdl, stream);
        case 7: return launch_gemm<256, 256, 8, ABF16>(A, a_scale, W, partials, M, N, K, tpc, pdl, stream);
        default: return static_cast<int>(cudaErrorInvalidValue);
    }
}

}  // namespace

int gemm(const void* A, const void* W, float* partials, int M, int N, int K, int cfg, int tiles_per_cta, bool pdl,
         cudaStream_t stream) {
    return dispatch_gemm<false>(A, nullptr, W, partials, M, N, K, cfg, tiles_per_cta, pdl, stream);
}

int gemm_bf16_act(const __nv_bfloat16* A, const float* a_scale, const void* W, float* partials, int M, int N,
                  int K, int cfg, int tiles_per_cta, bool pdl, cudaStream_t stream) {
    return dispatch_gemm<true>(A, a_scale, W, partials, M, N, K, cfg, tiles_per_cta, pdl, stream);
}

int attn_splits(int kv_len) { return (kv_len + attn_impl::KCH - 1) / attn_impl::KCH; }

size_t attn_scratch_floats(int splits, int samples, int heads) {
    return static_cast<size_t>(splits) * samples * heads * attn_impl::PART;
}

int attn(const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V, __nv_bfloat16* O,
         int rows_per_sample, int samples, int heads, int q_row_stride, int kv_len, const int* seqused,
         long long kv_sample_stride, float scale, float* scratch, int tiles_per_cta, bool pdl,
         cudaStream_t stream) {
    using namespace attn_impl;
    const int splits = attn_splits(kv_len);
    if (rows_per_sample < 1 || rows_per_sample > MAX_ROWS || kv_len < 1 || heads < 1 || samples < 1 ||
        splits > MAX_SPLITS || tiles_per_cta < 1 || tiles_per_cta > MAX_ROWS / 16)
        return static_cast<int>(cudaErrorInvalidValue);
    const int groups = (rows_per_sample + 16 * tiles_per_cta - 1) / (16 * tiles_per_cta);
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute((const void*)attn_split_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM);
        cudaFuncSetAttribute((const void*)attn_split_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM);
        attr_set = true;
    }
    const void* fn = pdl ? (const void*)attn_split_kernel<true> : (const void*)attn_split_kernel<false>;
    int rc = launch_ex(fn, dim3(splits, heads, samples * groups), dim3(THREADS), SMEM, stream, pdl, Q, K, V,
                       rows_per_sample, heads, q_row_stride, kv_len, seqused, kv_sample_stride, scale, scratch, splits,
                       tiles_per_cta);
    if (rc != 0) return rc;
    const void* fn2 = pdl ? (const void*)attn_combine_kernel<true> : (const void*)attn_combine_kernel<false>;
    return launch_ex(fn2, dim3(rows_per_sample, heads, samples), dim3(THREADS), 0, stream, pdl,
                     static_cast<const float*>(scratch), O, rows_per_sample, heads, q_row_stride, splits);
}

}  // namespace pi05_dec_skinny_wide
}  // namespace flash_rt
