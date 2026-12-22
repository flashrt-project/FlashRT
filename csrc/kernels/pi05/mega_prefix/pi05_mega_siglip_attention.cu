// SPDX-License-Identifier: Apache-2.0
// SigLIP attention (16 heads x 72, non-causal, each 256-token view a separate batch),
// compiled with the flash_rt_kernels flag set like fused_qkv_attention.cu.
//
// Every warp runs fused_qkv_attention_kernel<bf16, 72, *>'s per-row arithmetic unchanged: the Q tile scaled by
// softmax_scale * log2(e) and rounded to BF16 in shared memory, 64-key K / transposed-V chunks, m16n8k16 BF16 MMAs over
// the zero-padded 80-wide head, the same online-softmax update order, 1 / l and the BF16 rounding of the output.
//
//   pi05_mega_siglip_attention_h1w4_bf16   the original grid (one head, 64 query rows, 4 warps per CTA) and BF16 output, specialized to
//       SigLIP: no bias or RoPE paths (the QKV GEMM epilogue applies the bias) and Q / K / V addressed from one fused QKV
//       row with the 1152-wide output row fixed at compile time.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstring>
#include "nvfp4_skinny_common.cuh"

namespace pi05_mega_attention {
using namespace flash_rt::nvfp4_skinny;
constexpr int kChunk = 64, HD = 72, HDP = 80, KS = HDP / 16, NT = HD / 8, H2 = HD / 2, VW = 4, UK = H2 / VW;
constexpr int UNITS = kChunk * UK, KST = HDP + 8, OUT_COLS = 1152;

__device__ __forceinline__ void mma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t ld2(const __nv_bfloat16* p) { return *reinterpret_cast<const uint32_t*>(p); }

// nvfp4_prefill_sm120.cu sf_index / quant_quad4_swz (same code)
__device__ __forceinline__ size_t sf_index(int row, int blk, int nb4) {
    return (static_cast<size_t>(row >> 7) * nb4 + (blk >> 2)) * 512 + (row & 31) * 16 + ((row >> 5) & 3) * 4 + (blk & 3);
}
__device__ __forceinline__ void quant_quad4_swz(float v0, float v1, float v2, float v3, uint8_t* out2, uint8_t* sf,
                                                int row, int blk, int nb4, bool write_sf, bool store) {
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const uint8_t s = act_scale_code(amax * (1.0f / 6.0f));
    const float d = ue4m3_value(s);
    const float inv = d > 0.f ? 1.0f / d : 0.f;
    const uint16_t q = e2m1x4(v0 * inv, v1 * inv, v2 * inv, v3 * inv);
    if (store) {
        *reinterpret_cast<uint16_t*>(out2) = q;
        if (write_sf) sf[sf_index(row, blk, nb4)] = s;
    }
}

template <int WPH, int MODE, int HEADS = 2>   // MODE 0 BF16 out, 1 NVFP4 (HEADS 2), 2 NVFP4 complete groups + BF16 boundary
__device__ __forceinline__ void vis_attn_h2(const __nv_bfloat16* __restrict__ qkv, int ld, __nv_bfloat16* __restrict__ out,
                                            uint8_t* __restrict__ out4, uint8_t* __restrict__ out_sf, const float* gs,
                                            int S, float scale_log2) {
    constexpr bool FP4 = MODE != 0;
    static_assert(MODE != 1 || HEADS == 2, "complete groups need two heads");
    constexpr int NW = HEADS * WPH, GT = WPH * 32;          // warps per CTA, threads per head group
    constexpr int kTileQ = WPH * 16, UQ = kTileQ * UK;
    constexpr int UPT = (UNITS + GT - 1) / GT, UPTQ = (UQ + GT - 1) / GT;
    constexpr int KROWS = kChunk > kTileQ ? kChunk : kTileQ;
    using V = uint2;                                          // VW = 4 bf16
    __shared__ __align__(16) __nv_bfloat16 ks_all[HEADS][KROWS][KST];
    __shared__ __align__(16) __nv_bfloat16 vt_all[HEADS][HD][kChunk + 8];

    const int pairh = blockIdx.y, b = blockIdx.z;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int hg = warp / WPH, w = warp % WPH, tg = threadIdx.x % GT;   // head group, warp within it, thread within it
    auto& ks = ks_all[hg];
    auto& vt = vt_all[hg];
    const int h = HEADS * pairh + hg;
    const size_t base = static_cast<size_t>(b) * S;
    const int col0 = h * HD;
    const __nv_bfloat16* q = qkv;
    const __nv_bfloat16* k = qkv + OUT_COLS;
    const __nv_bfloat16* v = qkv + 2 * OUT_COLS;

    for (int i = tg; i < KROWS * (HDP - HD); i += GT) ks[i / (HDP - HD)][HD + i % (HDP - HD)] = __float2bfloat16(0.f);

    // ── Q tile through shared memory: softmax scale * log2 e (no bias, no RoPE in SigLIP) ──
    const int q0 = blockIdx.x * kTileQ;
    {
        V lo_r[UPTQ], hi_r[UPTQ];
#pragma unroll
        for (int u = 0; u < UPTQ; ++u) {
            const int i = u * GT + tg;
            const int r = i / UK, c = (i % UK) * VW;
            const bool valid = i < UQ && q0 + r < S;
            const size_t row = base + q0 + r;
            lo_r[u] = valid ? *reinterpret_cast<const V*>(q + row * ld + col0 + c) : V{};
            hi_r[u] = valid ? *reinterpret_cast<const V*>(q + row * ld + col0 + c + H2) : V{};
        }
        __syncthreads();
#pragma unroll
        for (int u = 0; u < UPTQ; ++u) {
            const int i = u * GT + tg;
            if (i >= UQ) continue;
            const int r = i / UK, c = (i % UK) * VW;
            float lo[VW], hi[VW];
            const float2 a0 = bf2(lo_r[u].x), a1 = bf2(lo_r[u].y), b0 = bf2(hi_r[u].x), b1 = bf2(hi_r[u].y);
            lo[0] = a0.x; lo[1] = a0.y; lo[2] = a1.x; lo[3] = a1.y;
            hi[0] = b0.x; hi[1] = b0.y; hi[2] = b1.x; hi[3] = b1.y;
#pragma unroll
            for (int j = 0; j < VW; ++j) {
                lo[j] *= scale_log2;
                hi[j] *= scale_log2;
            }
            *reinterpret_cast<V*>(&ks[r][c]) = make_uint2(pack_bf2(lo[0], lo[1]), pack_bf2(lo[2], lo[3]));
            *reinterpret_cast<V*>(&ks[r][c + H2]) = make_uint2(pack_bf2(hi[0], hi[1]), pack_bf2(hi[2], hi[3]));
        }
        __syncthreads();
    }
    uint32_t qa[KS][4];
#pragma unroll
    for (int kk = 0; kk < KS; ++kk) {
        qa[kk][0] = ld2(&ks[w * 16 + g][kk * 16 + t * 2]);
        qa[kk][1] = ld2(&ks[w * 16 + g + 8][kk * 16 + t * 2]);
        qa[kk][2] = ld2(&ks[w * 16 + g][kk * 16 + 8 + t * 2]);
        qa[kk][3] = ld2(&ks[w * 16 + g + 8][kk * 16 + 8 + t * 2]);
    }

    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    float o[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;

    V rk_lo[UPT], rk_hi[UPT], rv_lo[UPT], rv_hi[UPT];
    auto load_chunk = [&](int c0) {
#pragma unroll
        for (int u = 0; u < UPT; ++u) {
            const int i = u * GT + tg;
            const int r = i / UK, c = (i % UK) * VW;
            const bool valid = i < UNITS && c0 + r < S;
            const size_t row = base + c0 + r;
            rk_lo[u] = valid ? *reinterpret_cast<const V*>(k + row * ld + col0 + c) : V{};
            rk_hi[u] = valid ? *reinterpret_cast<const V*>(k + row * ld + col0 + c + H2) : V{};
            rv_lo[u] = valid ? *reinterpret_cast<const V*>(v + row * ld + col0 + c) : V{};
            rv_hi[u] = valid ? *reinterpret_cast<const V*>(v + row * ld + col0 + c + H2) : V{};
        }
    };
    load_chunk(0);
    for (int c0 = 0; c0 < S; c0 += kChunk) {
        __syncthreads();   // previous chunk (or the Q tile) fully consumed
#pragma unroll
        for (int u = 0; u < UPT; ++u) {
            const int i = u * GT + tg;
            if (i >= UNITS) continue;
            const int r = i / UK, c = (i % UK) * VW;
            // K: unpack + pack (identity on BF16); V: transposed, each value rounded through T(float) as the original
            float lo[VW], hi[VW];
            const float2 a0 = bf2(rk_lo[u].x), a1 = bf2(rk_lo[u].y), b0 = bf2(rk_hi[u].x), b1 = bf2(rk_hi[u].y);
            lo[0] = a0.x; lo[1] = a0.y; lo[2] = a1.x; lo[3] = a1.y;
            hi[0] = b0.x; hi[1] = b0.y; hi[2] = b1.x; hi[3] = b1.y;
            *reinterpret_cast<V*>(&ks[r][c]) = make_uint2(pack_bf2(lo[0], lo[1]), pack_bf2(lo[2], lo[3]));
            *reinterpret_cast<V*>(&ks[r][c + H2]) = make_uint2(pack_bf2(hi[0], hi[1]), pack_bf2(hi[2], hi[3]));
            const float2 c0v = bf2(rv_lo[u].x), c1v = bf2(rv_lo[u].y), d0v = bf2(rv_hi[u].x), d1v = bf2(rv_hi[u].y);
            lo[0] = c0v.x; lo[1] = c0v.y; lo[2] = c1v.x; lo[3] = c1v.y;
            hi[0] = d0v.x; hi[1] = d0v.y; hi[2] = d1v.x; hi[3] = d1v.y;
#pragma unroll
            for (int j = 0; j < VW; ++j) {
                vt[c + j][r] = __float2bfloat16(lo[j]);
                vt[c + H2 + j][r] = __float2bfloat16(hi[j]);
            }
        }
        __syncthreads();
        if (c0 + kChunk < S) load_chunk(c0 + kChunk);

        float s[kChunk / 8][4];
#pragma unroll
        for (int n = 0; n < kChunk / 8; ++n) {
            s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f;
#pragma unroll
            for (int kk = 0; kk < KS; ++kk)
                mma(s[n], qa[kk], ld2(&ks[n * 8 + g][kk * 16 + t * 2]), ld2(&ks[n * 8 + g][kk * 16 + 8 + t * 2]));
        }
        float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int n = 0; n < kChunk / 8; ++n) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (c0 + n * 8 + t * 2 + (j & 1) >= S) s[n][j] = -INFINITY;
                mx[j >> 1] = fmaxf(mx[j >> 1], s[n][j]);
            }
        }
        float corr[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 1));
            mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 2));
            const float mn = fmaxf(m[r], mx[r]);
            corr[r] = exp2f(m[r] - mn);
            m[r] = mn;
            l[r] *= corr[r];
        }
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            o[n][0] *= corr[0]; o[n][1] *= corr[0];
            o[n][2] *= corr[1]; o[n][3] *= corr[1];
        }
        uint32_t pa[kChunk / 16][4];
#pragma unroll
        for (int n = 0; n < kChunk / 8; ++n) {
            const float p0 = exp2f(s[n][0] - m[0]), p1 = exp2f(s[n][1] - m[0]);
            const float p2 = exp2f(s[n][2] - m[1]), p3 = exp2f(s[n][3] - m[1]);
            l[0] += p0 + p1;
            l[1] += p2 + p3;
            pa[n >> 1][(n & 1) * 2 + 0] = pack_bf2(p0, p1);
            pa[n >> 1][(n & 1) * 2 + 1] = pack_bf2(p2, p3);
        }
#pragma unroll
        for (int kk = 0; kk < kChunk / 16; ++kk) {
#pragma unroll
            for (int n = 0; n < NT; ++n)
                mma(o[n], pa[kk], ld2(&vt[n * 8 + g][kk * 16 + t * 2]), ld2(&vt[n * 8 + g][kk * 16 + 8 + t * 2]));
        }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        l[r] += __shfl_xor_sync(0xffffffffu, l[r], 1);
        l[r] += __shfl_xor_sync(0xffffffffu, l[r], 2);
    }
    if constexpr (!FP4) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int row = q0 + w * 16 + g + r * 8;
            if (row >= S) continue;
            const float inv = 1.f / l[r];
            __nv_bfloat16* dst = out + (base + row) * OUT_COLS + col0;
#pragma unroll
            for (int n = 0; n < NT; ++n)
                *reinterpret_cast<uint32_t*>(dst + n * 8 + t * 2) = pack_bf2(o[n][2 * r] * inv, o[n][2 * r + 1] * inv);
        }
    } else if constexpr (MODE == 2) {
        // One head: stage its BF16 outputs [kTileQ][72]; quantize the four complete groups, store the eight boundary
        // columns (even head: its last eight, odd head: its first eight) as BF16 for the fixup launch.
        constexpr int SP = 72 + 8;
        __nv_bfloat16* st = &ks_all[0][0][0];
        __syncthreads();
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int rl = w * 16 + g + r * 8;
            const float inv = 1.f / l[r];
#pragma unroll
            for (int n = 0; n < NT; ++n)
                *reinterpret_cast<uint32_t*>(st + rl * SP + n * 8 + t * 2) = pack_bf2(o[n][2 * r] * inv, o[n][2 * r + 1] * inv);
        }
        __syncthreads();
        const int c_full = (h & 1) ? 8 : 0, c_bnd = (h & 1) ? 0 : 64;
        const float ig = 1.0f / (*gs);
        constexpr int QUADS = kTileQ * 16;
        static_assert(QUADS % (NW * 32) == 0, "quad shuffles");
#pragma unroll 1
        for (int qd = threadIdx.x; qd < QUADS; qd += NW * 32) {
            const int rl = qd / 16, cl = c_full + (qd % 16) * 4;
            const bool valid = q0 + rl < S;
            const uint2 xv = *reinterpret_cast<const uint2*>(st + rl * SP + cl);
            const float2 a = bf2(xv.x), bb = bf2(xv.y);
            const int row = static_cast<int>(base) + q0 + rl, c0 = col0 + cl;
            quant_quad4_swz(a.x * ig, a.y * ig, bb.x * ig, bb.y * ig, out4 + (static_cast<size_t>(row) * OUT_COLS + c0) / 2,
                            out_sf, row, c0 / 16, (OUT_COLS / 16 + 3) / 4, (threadIdx.x & 3) == 0, valid);
        }
        for (int i = threadIdx.x; i < kTileQ * 4; i += NW * 32) {   // 8 boundary columns = 4 BF16 pairs per row
            const int rl = i / 4, cp = c_bnd + (i % 4) * 2;
            if (q0 + rl < S)
                *reinterpret_cast<uint32_t*>(out + (base + q0 + rl) * OUT_COLS + col0 + cp) =
                    *reinterpret_cast<const uint32_t*>(st + rl * SP + cp);
        }
    } else {
        // Stage the BF16-rounded outputs of both heads: [kTileQ][144] (fits in the K buffers once every warp is done).
        constexpr int SP = 144 + 8;   // pitch in bf16
        static_assert(kTileQ * SP * 2 <= static_cast<int>(sizeof(ks_all)), "output staging");
        __nv_bfloat16* st = &ks_all[0][0][0];
        __syncthreads();                                    // every warp finished reading the last K / V chunk
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int rl = w * 16 + g + r * 8;
            const float inv = 1.f / l[r];
#pragma unroll
            for (int n = 0; n < NT; ++n)
                *reinterpret_cast<uint32_t*>(st + rl * SP + hg * HD + n * 8 + t * 2) =
                    pack_bf2(o[n][2 * r] * inv, o[n][2 * r + 1] * inv);
        }
        __syncthreads();
        const float ig = 1.0f / (*gs);
        constexpr int QUADS = kTileQ * 36;                  // 36 quads of four per 144-column row
        static_assert(QUADS % (NW * 32) == 0, "every lane takes part in every quad iteration (quad shuffles)");
#pragma unroll 1
        for (int qd = threadIdx.x; qd < QUADS; qd += NW * 32) {
            const int rl = qd / 36, cl = (qd % 36) * 4;
            const bool valid = q0 + rl < S;
            const uint2 xv = *reinterpret_cast<const uint2*>(st + rl * SP + cl);
            const float2 a = bf2(xv.x), bb = bf2(xv.y);
            const int row = static_cast<int>(base) + q0 + rl, c0 = pairh * 144 + cl;
            quant_quad4_swz(a.x * ig, a.y * ig, bb.x * ig, bb.y * ig, out4 + (static_cast<size_t>(row) * OUT_COLS + c0) / 2,
                            out_sf, row, c0 / 16, (OUT_COLS / 16 + 3) / 4, (threadIdx.x & 3) == 0, valid);
        }
    }
}

#define PI05_MEGA_SIGLIP_ATTENTION(NAME, WPH, MODE, HEADS)                                                                                    \
    extern "C" __global__ void __launch_bounds__(HEADS * WPH * 32) NAME(const __nv_bfloat16* qkv, int ld, __nv_bfloat16* out, \
                                                                        uint8_t* out4, uint8_t* out_sf, const float* gs,     \
                                                                        int S, float sl2) {                                   \
        vis_attn_h2<WPH, MODE, HEADS>(qkv, ld, out, out4, out_sf, gs, S, sl2);                                                \
    }
PI05_MEGA_SIGLIP_ATTENTION(pi05_mega_siglip_attention_h1w4_bf16, 4, 0, 1)
#undef PI05_MEGA_SIGLIP_ATTENTION
}  // namespace pi05_mega_attention

extern "C" {
// One head and four warps per CTA. QKV has shape [views*S, 3456] after bias.
// The launcher accepts variant 1 with BF16 output for the existing NVFP4 quantizer.
int pi05_mega_siglip_attention(const void* qkv, int ld, void* out, void* out4, void* out_sf, const float* gs, int views, int S, int heads,
                int hd, float scale, int variant, int fp4, int* grid_out, cudaStream_t s) {
    if (hd != 72 || heads != 16 || ld != 3 * 1152 || views < 1 || S < 1 ||
        (variant != 1 && variant != 2 && variant != 4 && variant != 5)) return -1;
    if (fp4 ? (!out4 || !out_sf || !gs || ((variant == 1 || variant == 5) && !out)) : !out) return -1;
    if (variant != 1 || fp4) return -1;
    const float sl2 = scale * 1.4426950408889634f;
    const int tq = (variant == 1 || variant == 5) ? 64 : variant * 16;
    const dim3 grid((S + tq - 1) / tq, (variant == 1 || variant == 5) ? heads : heads / 2, views);
    if (grid_out) { grid_out[0] = grid.x; grid_out[1] = grid.y; grid_out[2] = grid.z; }
    auto* q = static_cast<const __nv_bfloat16*>(qkv);
    auto* o = static_cast<__nv_bfloat16*>(out);
    auto* o4 = static_cast<uint8_t*>(out4);
    auto* sf = static_cast<uint8_t*>(out_sf);
    if (variant == 1) pi05_mega_attention::pi05_mega_siglip_attention_h1w4_bf16<<<grid, 128, 0, s>>>(q, ld, o, o4, sf, gs, S, sl2);
    return static_cast<int>(cudaGetLastError());
}

int pi05_mega_siglip_attention_kernel_info(const char* name, int* out7) {
    const void* f = nullptr;
    int threads = 256;
    if (!f && !std::strcmp(name, "pi05_mega_siglip_attention_h1w4_bf16")) { f = reinterpret_cast<const void*>(pi05_mega_attention::pi05_mega_siglip_attention_h1w4_bf16); threads = 128; }
    if (!f) return -1;
    cudaFuncAttributes at{};
    cudaError_t e = cudaFuncGetAttributes(&at, f);
    if (e) return e;
    int occ = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, f, threads, 0);
    out7[0] = at.numRegs; out7[1] = static_cast<int>(at.localSizeBytes); out7[2] = static_cast<int>(at.sharedSizeBytes);
    out7[3] = at.maxThreadsPerBlock; out7[4] = at.binaryVersion; out7[5] = 0; out7[6] = occ;
    return 0;
}
}
