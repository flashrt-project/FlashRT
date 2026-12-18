// SPDX-License-Identifier: Apache-2.0
// Pi0.5 NVFP4 action decoder as one persistent kernel (sm_120a, chunk <= 16 rows).
// See docs/pi05_mega_decoder.md for the schedule, tuning experiments and limits.
//
// The captured decoder graph launches 10 kernels per layer per denoising step plus
// 2 per step around the layers: 1,820 launches for 18 layers and 10 steps. Here one
// kernel of 256-thread CTAs runs the same arithmetic, with bit-identical results, for
// the whole denoising loop. Each CTA belongs to one pool and loops over steps and layers:
//
//   rows     one CTA per chunk row: action in, both adaptive norms, final norm,
//            action out. x, gate, x_normed and the noise row live in smem, so a
//            denoising step boundary needs no inter-CTA sync at all. The first
//            row also derives the (step, layer) scale table at the start of a run,
//            which keeps a recalibration effective without another capture.
//   qkv      GEMM tile with RoPE and the K/V cache write in its epilogue.
//   gu       gate-up tile with GeGLU and NVFP4 output in its epilogue.
//   o        O tile over the even or the odd heads. These are the two running sums of
//            sum_pair, so each CTA reads half of the attention output.
//   down     down tile over one of its 4 K splits, as the skinny GEMM.
//   split    cross-attention over 64 keys for one head: K goes through smem into
//            registers, then V takes its place in smem, all before the wait.
//   combine  two (row, head) attention combines per CTA, with NVFP4 output for the
//            O GEMM (quantized once here instead of in every O tile).
//
// What decides the speed, all measured on an RTX 5090:
//
//   - Nothing on the path from a wake to the first mma may be avoidable. Weights and
//     their block scales stream in while a CTA waits, into registers and smem. Only a load
//     pins work before a wait: the assembler treats a .nc load as constant memory and may
//     issue it again after the wait, and plain arithmetic sinks past it too.
//   - Pairwise read timings on this GPU suggested 48 L2 slices. For each aligned
//     1 KiB region we tested, 256-byte chunks 0 and 2 contended, as did 1 and 3.
//     See ACT_RS below for why a packed pair of rows would hit the same slices.
//   - The smem port and the global load path of an SM limit the kernels at 8 warps; FP
//     math does not contend. Each hop costs at least one fence and one L2 round trip.
//
// Placement: pool_order tunes sharing between CTAs. The counters below enforce
// dependencies independently of where the hardware schedules each block.
//
// Ordering: a producer pool bumps a device counter after its stores; a consumer polls it.
// Stores from all threads are ordered before the counter by a CTA barrier followed by one
// gpu-scope fence (a causal chain in the PTX memory model). Data other CTAs write is only
// read through paths that never allocate in L1 (cp.async.cg, ld.L1::no_allocate), so a CTA
// that outlives many ops cannot see a stale line.
//
// Every wait is bounded. A timeout marks the output with NaN (see wait_ge).
#include "nvfp4_skinny_common.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "pi05/pi05_mega_decoder_sm120.cuh"

namespace flash_rt {
namespace pi05_mega {

using namespace flash_rt::nvfp4_skinny;

constexpr int DIM = 1024, HALF = 4096, NH = 8, HD = 256, QD = NH * HD, THREADS = 256;
constexpr int N_QKV = (NH + 2) * HD;
constexpr int KDIM_IN = 32;
constexpr size_t SMEM_BYTES = 49152;
constexpr uint32_t SPIN_LIMIT = 1u << 21;
constexpr int MAX_SPLITS = 12;

// Tile widths selected by timing the decoder on an RTX 5090.
constexpr int Q_AW = 4, GU_AW = 8, O_AW = 8, COMBINE_TILES = 2;
constexpr int NQ = N_QKV / (16 * Q_AW), NGU = HALF / (8 * GU_AW), NO = 2 * DIM / (8 * O_AW), ND = 32;
constexpr uint32_t PACE_SPLIT_CLK = 32;   // spreads the K/V traffic of the split pool over x * this many clocks

// Attention layout (as the split-KV kernels).
constexpr int KCH = 64, KSTR = HD + 8, PSTR = KCH + 8, PART = 32 + 16 * HD;

enum Counter { C_ROWS, C_QKV, C_SPLIT, C_COMBINE, C_O, C_GU, C_DOWN, C_DONE, C_INIT, C_COUNT };
constexpr int C_STRIDE = 1024;   // uint32 elements: one counter per 4 KiB

// Row strides in bytes. Each p.act row holds 1024 FP4 values (512 bytes).
// With packed rows, rows 0 and 1 would hit the same two L2 slices. Spacing
// the rows 1 KiB apart spread 16 rows over 32 slices in the first 16 KiB
// of a 64 KiB-aligned allocation on the 5090. Up to 64 gate-up CTAs reuse
// these rows. Only performance depends on this measured address pattern.
constexpr uint32_t ACT_RS = 1024, SF_RS = 512, AL_RS = HALF / 2, SL_RS = HALF / 16, AO_RS = QD / 2, SO_RS = QD / 16;
constexpr size_t KIB = 1024;
constexpr size_t A_ACT = 0, A_CNT = 64 * KIB, A_ERR = 124 * KIB, A_ACT_O = 128 * KIB, A_ACT_O_SF = 192 * KIB,
                 A_O_PART = 512 * KIB, A_DOWN_PART = 768 * KIB, ARENA_BYTES = 1024 * KIB, ARENA_ALIGN = 2048 * KIB;
static_assert(C_COUNT * C_STRIDE * 4 <= static_cast<int>(A_ERR - A_CNT), "counters");
static_assert(A_O_PART + 2 * 16 * DIM * 4 <= A_DOWN_PART && A_DOWN_PART + 4 * 16 * DIM * 4 <= ARENA_BYTES, "partial sums");


// Device table, read-only while the kernel runs.
struct LayerEntry {
    const uint8_t* w_qkv; const uint8_t* sf_qkv;
    const uint8_t* w_o; const uint8_t* sf_o;
    const uint8_t* w_gu; const uint8_t* sf_gu;
    const uint8_t* w_down; const uint8_t* sf_down;
    __nv_bfloat16* k_write; __nv_bfloat16* v_write;
    const __nv_bfloat16* k_base; const __nv_bfloat16* v_base;
};

// FP8 calibration scales differ per denoising step: one entry per (step, layer).
struct StepScale {
    float alpha_qkv, alpha_o, alpha_gu, alpha_down;
    float inv_gs_qkv, inv_gs_o, inv_gs_gu, inv_gs_down;
};

struct MegaParams {
    uint32_t* cnt; uint32_t* err; const LayerEntry* table; StepScale* scales;
    const HostLayer* host_table; const HostScale* host_scales;
    __nv_bfloat16* noise; __nv_bfloat16* action;
    const __nv_bfloat16* w_in; const __nv_bfloat16* b_in; const __nv_bfloat16* w_out; const __nv_bfloat16* b_out;
    uint8_t* act; uint8_t* act_sf; uint8_t* act_large; uint8_t* act_sf_large;
    uint8_t* act_o; uint8_t* act_o_sf;
    float* down_part; float* o_part;
    __nv_bfloat16* Q; float* scratch;
    const __nv_bfloat16* rope;
    const __nv_bfloat16* style_attn; const __nv_bfloat16* style_ffn; const __nv_bfloat16* style_final;
    const int* devpos; const int* seqused;
    const uint16_t* remap;     // physical CTA -> position in the pool order
    int M, steps, layers, splits, kv_len, dec_key0;
    int e_rows, e_q, e_gu, e_o, e_down, e_split;
    float scale, eps;
};

// ── Primitives ───────────────────────────────────────────────────────────

// Atomic, hence strong at gpu scope.
__device__ __forceinline__ void red_add(uint32_t* p, uint32_t v) {
    asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
}

// Loads meant to finish during a wait. A .nc load counts as constant memory (LDG...CONSTANT
// in the machine code), so the assembler may re-issue it after the wait, right on the
// critical path, to save a register. It did that with the style tables. These cannot move
// past the barrier in the wait.
__device__ __forceinline__ uint2 ldg_pre8(const void* p) {
    uint2 v;
    asm volatile("ld.global.L1::no_allocate.v2.u32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t ldg_pre4(const void* p) {
    uint32_t v;
    asm volatile("ld.global.L1::no_allocate.u32 %0, [%1];\n" : "=r"(v) : "l"(p));
    return v;
}

// Data other pools write: .nc is only defined for memory that does not change.
__device__ __forceinline__ uint4 ldg_mut(const void* p) {
    uint4 v;
    asm volatile("ld.global.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

// The poll must go to the L2 every time: a strong load cannot leave the loop.
__device__ __forceinline__ uint32_t ld32_poll(const void* p) {
    uint32_t v;
    asm volatile("ld.relaxed.gpu.global.L1::no_allocate.u32 %0, [%1];\n" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t clk32() {
    uint32_t c;
    asm volatile("mov.u32 %0, %%clock;\n" : "=r"(c));
    return c;
}

__device__ __forceinline__ uint32_t* counter(const MegaParams& p, int c) { return p.cnt + c * C_STRIDE; }


// Thread 0 polls with a strong read that goes straight to the L2, then one acquire:
// with the producer's fence + counter write (a release pattern) and the CTA barriers on
// both sides, that orders every producer store before every load after the wait.
//
// After its first timeout, thread 0 records a sticky error and polls only once
// per subsequent wait. All threads still reach the CTA barriers. Discard the
// result and let the host reset the counters after the kernel has finished.
__device__ __forceinline__ void wait_ge(const MegaParams& p, int c, uint32_t target, int tid, uint32_t& limit) {
    if (tid == 0) {
        const uint32_t* cnt = counter(p, c);
        uint32_t spins = 0;
        for (;;) {
            if (ld32_poll(cnt) >= target) {
                [[maybe_unused]] uint32_t v;
                asm volatile("ld.global.acquire.gpu.u32 %0, [%1];\n" : "=r"(v) : "l"(cnt) : "memory");
                break;
            }
            if (++spins > limit) {
                if (limit != 0u) {
                    limit = 0u;
                    red_add(p.err, 1u);
                }
                break;
            }
        }
    }
    __syncthreads();
}

#define MEGA_WAIT(c, target) wait_ge(p, (c), (target), tid, limit)

// All threads have issued their stores; one gpu-scope fence, then the counter.
__device__ __forceinline__ void op_done(const MegaParams& p, int c, int tid) {
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        red_add(counter(p, c), 1u);
    }
}

__device__ __forceinline__ float u2f(uint32_t v) { return __uint_as_float(v); }

// sum_pair for one split, on values still in registers.
__device__ __forceinline__ float2 one_split(float a, float b, float alpha) {
    const float s0x = 0.f + a, s0y = 0.f + b;
    return __bfloat1622float2(__floats2bfloat162_rn((s0x + 0.f) * alpha, (s0y + 0.f) * alpha));
}

// quant_quad4 without the stores.
__device__ __forceinline__ void quant_quad4_bits(float v0, float v1, float v2, float v3, uint16_t& bits,
                                                 uint8_t& code) {
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const uint8_t s = act_scale_code(amax * (1.0f / 6.0f));
    const float d = ue4m3_value(s);
    const float inv = d > 0.f ? 1.0f / d : 0.f;
    bits = e2m1x4(v0 * inv, v1 * inv, v2 * inv, v3 * inv);
    code = s;
}

__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t& r0, uint32_t& r1, const void* p) {
    const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a));
}

__device__ __forceinline__ uint32_t ld32s(const __nv_bfloat16* p) { return *reinterpret_cast<const uint32_t*>(p); }

// One instruction for the four A words of an m16n8 mma fragment. Lanes 0..15 name
// rows 0..15 of the first eight columns, lanes 16..31 the same rows eight 16-bit
// columns on: row + lane % 16, offset (lane / 16) * 16 bytes.
__device__ __forceinline__ void ldm_x4(uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, const void* p) {
    const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(a));
}

// ── NVFP4 GEMM pieces ────────────────────────────────────────────────────

// Streams this thread's part of the weight tiles into registers. Warp-local tile t
// is [N / 8] tile nt0 + t * nt_stride; kb0 is the first 128-wide K chunk.
template <int KCH_, int NTW>
__device__ __forceinline__ void load_weights(uint4 (*w)[NTW], const uint8_t* W, int kchunks, int kb0, int lane, int nt0,
                                             int nt_stride) {
#pragma unroll
    for (int c = 0; c < KCH_; ++c)
#pragma unroll
        for (int t = 0; t < NTW; ++t) {
            const size_t tile = static_cast<size_t>(nt0 + t * nt_stride) * kchunks + kb0 + c;
            w[c][t] = ldg_stream(W + (tile * 32 + lane) * 16);
        }
}

// What a thread copies when it wakes. Every instruction after a wake is on the critical
// path, and the compilers sink plain arithmetic back past a wait, so the addresses are
// written to smem once and read into registers before each wait: a load cannot cross it.
// Rows past M are not copied: later rows of the mma fragments only produce output rows
// that nobody reads.
struct PlanEntry {
    const void* s;
    uint32_t d, pad;
};
constexpr int PLAN_COPIES = 3, SPLAN = SMEM_BYTES - THREADS * PLAN_COPIES * static_cast<int>(sizeof(PlanEntry));

struct CopyRegs {
    const void* s[PLAN_COPIES];
    uint32_t d[PLAN_COPIES];
};

__device__ __forceinline__ uint32_t smem_addr(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

// Rows of e2m1 activations and their block scales.
template <int ASTR, int SSTR>
__device__ __forceinline__ void plan_act(uint8_t* smem, uint8_t* sA, uint8_t* sS, const uint8_t* A, const uint8_t* SFA, uint32_t a_rs,
                                         uint32_t s_rs, int M, int tid) {
    static_assert(SSTR % 16 == 0, "scale rows are copied in 16-byte units");
    PlanEntry* me = reinterpret_cast<PlanEntry*>(smem + SPLAN) + tid * PLAN_COPIES;
    const int na = M * 32, total = M * 36;
#pragma unroll
    for (int k = 0; k < PLAN_COPIES; ++k) {
        const int i = tid + k * THREADS;
        if (i < total) {
            if (i < na) {
                const int row = i >> 5, off = (i & 31) << 4;
                me[k].d = smem_addr(sA + row * ASTR + off);
                me[k].s = A + static_cast<size_t>(row) * a_rs + off;
            } else {
                const int j = i - na, row = j >> 2, off = (j & 3) << 4;
                me[k].d = smem_addr(sS + row * SSTR + off);
                me[k].s = SFA + static_cast<size_t>(row) * s_rs + off;
            }
        }
    }
}

__device__ __forceinline__ CopyRegs plan_read(const uint8_t* smem, int tid, int total) {
    const PlanEntry* me = reinterpret_cast<const PlanEntry*>(smem + SPLAN) + tid * PLAN_COPIES;
    CopyRegs c;
    c.d[0] = 0u; c.d[1] = 0u; c.d[2] = 0u;
    c.s[0] = nullptr; c.s[1] = nullptr; c.s[2] = nullptr;
    if (tid < total) { c.s[0] = me[0].s; c.d[0] = me[0].d; }
    if (tid + THREADS < total) { c.s[1] = me[1].s; c.d[1] = me[1].d; }
    if (tid + 2 * THREADS < total) { c.s[2] = me[2].s; c.d[2] = me[2].d; }
    return c;
}

__device__ __forceinline__ void plan_run(const CopyRegs& c, int tid, int total) {
    if (tid < total) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(c.d[0]), "l"(c.s[0]));
    if (tid + THREADS < total) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(c.d[1]), "l"(c.s[1]));
    if (tid + 2 * THREADS < total) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(c.d[2]), "l"(c.s[2]));
    asm volatile("cp.async.commit_group;\n" ::);
    asm volatile("cp.async.wait_group 0;\n" ::);
}


// One K chunk of the mma loop: 2 x 64 k of the NTW tiles of a warp. sSB holds 64 bytes
// of block scales per (warp-local tile, chunk); tl0 is the warp's first tile.
template <int NTW, int ASTR, int SSTR>
__device__ __forceinline__ void mma_chunk(float (*acc)[4], const uint4* w, const uint8_t* sA, const uint8_t* sS,
                                          const uint8_t* sSB, int tl0, int chunks, int c, int lane) {
    const int t1 = lane >> 2;
    const int sau = (lane & 1) * 8 + (lane >> 2);
    const uint8_t* ra0 = sA + (lane & 15) * ASTR + (lane >> 4) * 16;
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        uint32_t a0, a1, a2, a3;
        ldm_x4(a0, a1, a2, a3, ra0 + c * 64 + s * 32);
        const uint32_t sfa = *reinterpret_cast<const uint32_t*>(sS + sau * SSTR + c * 8 + s * 4);
#pragma unroll
        for (int t = 0; t < NTW; ++t) {
            const uint32_t b0 = s == 0 ? w[t].x : w[t].z;
            const uint32_t b1 = s == 0 ? w[t].y : w[t].w;
            const uint32_t sfb = *reinterpret_cast<const uint32_t*>(sSB + ((tl0 + t) * chunks + c) * 64 + t1 * 8 + s * 4);
            mma_nvf4(acc[t], a0, a1, a2, a3, b0, b1, sfa, sfb);
        }
    }
}

// ── rows: one CTA per chunk row ──────────────────────────────────────────

constexpr int RS_X = 64, RS_G = RS_X + 2048, RS_XN = RS_G + 2048, RS_NOISE = RS_XN + 2048, RS_WP = RS_NOISE + 64,
              RS_PART = RS_WP + 32;

__device__ __forceinline__ float row_rms(float sq, int tid, float* wp, float eps) {
    sq = warp_sum(sq);
    if ((tid & 31) == 0) wp[tid >> 5] = sq;
    __syncthreads();
    const float4 w0 = reinterpret_cast<const float4*>(wp)[0], w1 = reinterpret_cast<const float4*>(wp)[1];
    float total = 0.f;
    total += w0.x; total += w0.y; total += w0.z; total += w0.w;
    total += w1.x; total += w1.y; total += w1.z; total += w1.w;
    return rsqrtf(total / DIM + eps);
}

// Residual + adaptive norm -> NVFP4 (pi05_dec_skinny_fp4::residual_ada_norm) on
// projected values already rounded to BF16.
__device__ __forceinline__ void op_norm_fp4(const MegaParams& p, int row, int tid, float2 x0, float2 x1, float inv_gs,
                                            uint2 sc, uint2 sh, uint2 gt, uint8_t* smem) {
    __nv_bfloat16* sX = reinterpret_cast<__nv_bfloat16*>(smem + RS_X);
    __nv_bfloat16* sG = reinterpret_cast<__nv_bfloat16*>(smem + RS_G);
    float* wp = reinterpret_cast<float*>(smem + RS_WP);
    const int n0 = tid * 4;
    const uint2 rr = *reinterpret_cast<const uint2*>(sX + n0);
    const uint2 gg = *reinterpret_cast<const uint2*>(sG + n0);
    const float2 r0 = bf2(rr.x), r1 = bf2(rr.y), g0 = bf2(gg.x), g1 = bf2(gg.y);
    const float v[4] = {r0.x + x0.x * g0.x, r0.y + x0.y * g0.y, r1.x + x1.x * g1.x, r1.y + x1.y * g1.y};
    const __nv_bfloat162 k0 = __floats2bfloat162_rn(v[0], v[1]);
    const __nv_bfloat162 k1 = __floats2bfloat162_rn(v[2], v[3]);
    uint2 kept;
    kept.x = *reinterpret_cast<const uint32_t*>(&k0);
    kept.y = *reinterpret_cast<const uint32_t*>(&k1);
    *reinterpret_cast<uint2*>(sX + n0) = kept;
    const float sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
    const float rms = row_rms(sq, tid, wp, p.eps);
    const float2 kf0 = __bfloat1622float2(k0), kf1 = __bfloat1622float2(k1);
    const float2 s0 = bf2(sc.x), s1 = bf2(sc.y), h0 = bf2(sh.x), h1 = bf2(sh.y);
    uint16_t bits;
    uint8_t code;
    quant_quad4_bits((kf0.x * rms * (1.0f + s0.x) + h0.x) * inv_gs, (kf0.y * rms * (1.0f + s0.y) + h0.y) * inv_gs,
                     (kf1.x * rms * (1.0f + s1.x) + h1.x) * inv_gs, (kf1.y * rms * (1.0f + s1.y) + h1.y) * inv_gs, bits, code);
    *reinterpret_cast<uint16_t*>(p.act + static_cast<size_t>(row) * ACT_RS + 2 * tid) = bits;
    if ((tid & 3) == 0) p.act_sf[static_cast<size_t>(row) * SF_RS + (tid >> 2)] = code;
    *reinterpret_cast<uint2*>(sG + n0) = gt;
}

// Last layer: residual + adaptive norm -> BF16 (pi05_dec_skinny::residual_ada_norm).
// Its thread layout differs from op_norm_fp4 (pairs t and t + 256), which matters
// for the FP32 sum order.
__device__ __forceinline__ void op_norm_final(const MegaParams& p, int row, int tid, float alpha, const uint32_t* sv,
                                              const uint32_t* hv, uint8_t* smem) {
    __nv_bfloat162* res2 = reinterpret_cast<__nv_bfloat162*>(smem + RS_X);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(smem + RS_G);
    __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(smem + RS_XN);
    float* wp = reinterpret_cast<float*>(smem + RS_WP);
    const size_t base = static_cast<size_t>(row) * DIM;
    const size_t elements = static_cast<size_t>(p.M) * DIM;
    constexpr int DSPLITS = 4;
    uint2 pv[2][DSPLITS];
#pragma unroll
    for (int q = 0; q < 2; ++q)
#pragma unroll
        for (int s = 0; s < DSPLITS; ++s)
            pv[q][s] = ldg_pre8(p.down_part + s * elements + base + 2 * (tid + q * 256));
    __nv_bfloat162 kept[2];
    float sq = 0.f;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int i = tid + q * 256;
        const float2 x = __bfloat1622float2(__floats2bfloat162_rn(
            ((0.f + u2f(pv[q][0].x) + u2f(pv[q][2].x)) + (0.f + u2f(pv[q][1].x) + u2f(pv[q][3].x))) * alpha,
            ((0.f + u2f(pv[q][0].y) + u2f(pv[q][2].y)) + (0.f + u2f(pv[q][1].y) + u2f(pv[q][3].y))) * alpha));
        const float2 rv = __bfloat1622float2(res2[i]);
        const float2 gv = __bfloat1622float2(g2[i]);
        const float r0 = rv.x + x.x * gv.x;
        const float r1 = rv.y + x.y * gv.y;
        kept[q] = __floats2bfloat162_rn(r0, r1);
        res2[i] = kept[q];
        const float2 qq = __bfloat1622float2(kept[q]);
        sq += qq.x * qq.x + qq.y * qq.y;
    }
    const float rms = row_rms(sq, tid, wp, p.eps);
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int i = tid + q * 256;
        const float2 rv = __bfloat1622float2(kept[q]);
        const float2 s = bf2(sv[q]), h = bf2(hv[q]);
        const float n0 = rv.x * rms;
        const float n1 = rv.y * rms;
        const float v0 = n0 * (1.0f + s.x) + h.x;
        const float v1 = n1 * (1.0f + s.y) + h.y;
        out2[i] = __floats2bfloat162_rn(v0, v1);
    }
}

// Action input projection + first adaptive norm (pi05_dec_skinny_fp4::action_in_norm).
__device__ __forceinline__ void op_action_in(const MegaParams& p, int row, int tid, float inv_gs, uint2 sc, uint2 sh,
                                             uint2 gt, uint8_t* smem) {
    __nv_bfloat16* sX = reinterpret_cast<__nv_bfloat16*>(smem + RS_X);
    __nv_bfloat16* sG = reinterpret_cast<__nv_bfloat16*>(smem + RS_G);
    const __nv_bfloat16* sN = reinterpret_cast<const __nv_bfloat16*>(smem + RS_NOISE);
    float* wp = reinterpret_cast<float*>(smem + RS_WP);
    const int n0 = tid * 4;
    const uint2 bv = ldg_stream8(p.b_in + n0);
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int kb = 0; kb < KDIM_IN / 8; ++kb) {
        uint2 raw[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) raw[j] = ldg_stream8(p.w_in + (kb * 8 + j) * DIM + n0);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float nv = __bfloat162float(sN[kb * 8 + j]);
            const float2 w0 = bf2(raw[j].x), w1 = bf2(raw[j].y);
            acc[0] += nv * w0.x; acc[1] += nv * w0.y;
            acc[2] += nv * w1.x; acc[3] += nv * w1.y;
        }
    }
    const float2 g0 = __bfloat1622float2(__floats2bfloat162_rn(acc[0], acc[1]));
    const float2 g1 = __bfloat1622float2(__floats2bfloat162_rn(acc[2], acc[3]));
    const float2 bv0 = bf2(bv.x), bv1 = bf2(bv.y);
    const __nv_bfloat162 x0 = __floats2bfloat162_rn(g0.x + bv0.x, g0.y + bv0.y);
    const __nv_bfloat162 x1 = __floats2bfloat162_rn(g1.x + bv1.x, g1.y + bv1.y);
    __nv_bfloat162* xrow = reinterpret_cast<__nv_bfloat162*>(sX + n0);
    xrow[0] = x0; xrow[1] = x1;
    const float2 xf0 = __bfloat1622float2(x0), xf1 = __bfloat1622float2(x1);
    const float sq = xf0.x * xf0.x + xf0.y * xf0.y + xf1.x * xf1.x + xf1.y * xf1.y;
    const float rms = row_rms(sq, tid, wp, p.eps);
    const float2 s0 = bf2(sc.x), s1 = bf2(sc.y), h0 = bf2(sh.x), h1 = bf2(sh.y);
    uint16_t bits;
    uint8_t code;
    quant_quad4_bits((xf0.x * rms * (1.0f + s0.x) + h0.x) * inv_gs, (xf0.y * rms * (1.0f + s0.y) + h0.y) * inv_gs,
                     (xf1.x * rms * (1.0f + s1.x) + h1.x) * inv_gs, (xf1.y * rms * (1.0f + s1.y) + h1.y) * inv_gs, bits, code);
    *reinterpret_cast<uint16_t*>(p.act + static_cast<size_t>(row) * ACT_RS + 2 * tid) = bits;
    if ((tid & 3) == 0) p.act_sf[static_cast<size_t>(row) * SF_RS + (tid >> 2)] = code;
    *reinterpret_cast<uint2*>(sG + n0) = gt;
}

// Output projection + Euler update (pi05_dec_skinny::action_out_residual).
__device__ __forceinline__ void op_action_out(const MegaParams& p, int row, int tid, bool last, uint8_t* smem) {
    constexpr int KDIM = 1024, NDIM = 32, SLICES = 8, KS = KDIM / SLICES;
    const __nv_bfloat16* sXN = reinterpret_cast<const __nv_bfloat16*>(smem + RS_XN);
    __nv_bfloat16* sN = reinterpret_cast<__nv_bfloat16*>(smem + RS_NOISE);
    float* part = reinterpret_cast<float*>(smem + RS_PART);
    const int n = tid & 31, slice = tid >> 5;
    const float bias = __bfloat162float(p.b_out[n]);
    const __nv_bfloat16* xr = sXN + slice * KS;
    const __nv_bfloat16* wr = p.w_out + static_cast<size_t>(slice) * KS * NDIM + n;
    float acc = 0.f;
#pragma unroll 16
    for (int k = 0; k < KS; ++k) acc += __bfloat162float(xr[k]) * __bfloat162float(wr[k * NDIM]);
    part[slice * NDIM + n] = acc;
    __syncthreads();
    if (slice == 0) {
        float total = 0.f;
#pragma unroll
        for (int s2 = 0; s2 < SLICES; ++s2) total += part[s2 * NDIM + n];
        const float g = __bfloat162float(__float2bfloat16(total));
        const __nv_bfloat16 a = __float2bfloat16(g + bias);
        const __nv_bfloat16 old = sN[n];
        const __nv_bfloat16 next = __float2bfloat16(__bfloat162float(old) + __bfloat162float(a));
        sN[n] = next;
        if (last) {
            const size_t idx = static_cast<size_t>(row) * NDIM + n;
            p.action[idx] = a;
            p.noise[idx] = next;
        }
    }
    __syncthreads();
}

// (*a_gs) * (*w_gs) and 1 / (*gs) as the separate kernels compute them, one thread
// per (step, layer).
__device__ __forceinline__ void derive_scales(const MegaParams& p, int tid) {
    const int L = p.layers, T = p.steps * L;
    for (int n = tid; n < T; n += THREADS) {
        const HostScale* g = p.host_scales + n;
        const HostLayer* h = p.host_table + n % L;
        const float gq = *reinterpret_cast<const float*>(g->gs_qkv);
        const float go = *reinterpret_cast<const float*>(g->gs_o);
        const float gg = *reinterpret_cast<const float*>(g->gs_gu);
        const float gd = *reinterpret_cast<const float*>(g->gs_down);
        StepScale* t = p.scales + n;
        t->alpha_qkv = gq * (*reinterpret_cast<const float*>(h->wgs_qkv));
        t->alpha_o = go * (*reinterpret_cast<const float*>(h->wgs_o));
        t->alpha_gu = gg * (*reinterpret_cast<const float*>(h->wgs_gu));
        t->alpha_down = gd * (*reinterpret_cast<const float*>(h->wgs_down));
        t->inv_gs_qkv = 1.0f / gq;
        t->inv_gs_o = 1.0f / go;
        t->inv_gs_gu = 1.0f / gg;
        t->inv_gs_down = 1.0f / gd;
    }
}

#define ROW_WAIT(c, target) wait_ge(p, (c), (target), tid, limit)

__device__ __forceinline__ void pool_rows(const MegaParams& p, int row, uint8_t* smem) {
    uint32_t limit = SPIN_LIMIT;
    const int tid = threadIdx.x, n0 = tid * 4;
    const int M = p.M, L = p.layers;
    const size_t base = static_cast<size_t>(row) * DIM;
    const size_t elements = static_cast<size_t>(M) * DIM;
    const size_t style_row_off = static_cast<size_t>(row) * 3 * DIM;
    const size_t style_layer = static_cast<size_t>(M) * 3 * DIM;

    if (row == 0) {
        derive_scales(p, tid);
        op_done(p, C_INIT, tid);
    }
    ROW_WAIT(C_INIT, 1u);

    // Initial noise for this row.
    if (tid < 8) {
        const uint2 v = ldg_stream8(p.noise + static_cast<size_t>(row) * KDIM_IN + 4 * tid);
        *reinterpret_cast<uint2*>(smem + RS_NOISE + 8 * tid) = v;
    }
    __syncthreads();

    for (int s = 0; s < p.steps; ++s) {
        {
            const __nv_bfloat16* st = p.style_attn + static_cast<size_t>(s) * L * style_layer + style_row_off;
            const uint2 sc = ldg_stream8(st + n0), sh = ldg_stream8(st + DIM + n0), gt = ldg_stream8(st + 2 * DIM + n0);
            op_action_in(p, row, tid, p.scales[s * L].inv_gs_qkv, sc, sh, gt, smem);
            op_done(p, C_ROWS, tid);
        }
        for (int l = 0; l < L; ++l) {
            const uint32_t n = static_cast<uint32_t>(s) * L + l + 1;
            const StepScale* e = p.scales + (n - 1);
            {
                const __nv_bfloat16* st = p.style_ffn + (static_cast<size_t>(s) * L + l) * style_layer + style_row_off;
                const uint2 sc = ldg_pre8(st + n0), sh = ldg_pre8(st + DIM + n0), gt = ldg_pre8(st + 2 * DIM + n0);
                const float oalpha = e->alpha_o, oinv = e->inv_gs_gu;
                ROW_WAIT(C_O, static_cast<uint32_t>(NO) * n);
                const uint4 oa = ldg_mut(p.o_part + base + n0);
                const uint4 ob = ldg_mut(p.o_part + elements + base + n0);
                const float2 ox0 = __bfloat1622float2(__floats2bfloat162_rn((u2f(oa.x) + u2f(ob.x)) * oalpha, (u2f(oa.y) + u2f(ob.y)) * oalpha));
                const float2 ox1 = __bfloat1622float2(__floats2bfloat162_rn((u2f(oa.z) + u2f(ob.z)) * oalpha, (u2f(oa.w) + u2f(ob.w)) * oalpha));
                op_norm_fp4(p, row, tid, ox0, ox1, oinv, sc, sh, gt, smem);
                op_done(p, C_ROWS, tid);
            }
            if (l < L - 1) {
                const __nv_bfloat16* st = p.style_attn + (static_cast<size_t>(s) * L + l + 1) * style_layer + style_row_off;
                const uint2 sc = ldg_pre8(st + n0), sh = ldg_pre8(st + DIM + n0), gt = ldg_pre8(st + 2 * DIM + n0);
                const float alpha = e->alpha_down, dinv = e[1].inv_gs_qkv;
                ROW_WAIT(C_DOWN, static_cast<uint32_t>(ND) * n);
                const uint4 a0 = ldg_mut(p.down_part + base + n0);
                const uint4 a1 = ldg_mut(p.down_part + elements + base + n0);
                const uint4 a2 = ldg_mut(p.down_part + 2 * elements + base + n0);
                const uint4 a3 = ldg_mut(p.down_part + 3 * elements + base + n0);
                const float2 x0 = __bfloat1622float2(__floats2bfloat162_rn(((0.f + u2f(a0.x) + u2f(a2.x)) + (0.f + u2f(a1.x) + u2f(a3.x))) * alpha,
                                                                           ((0.f + u2f(a0.y) + u2f(a2.y)) + (0.f + u2f(a1.y) + u2f(a3.y))) * alpha));
                const float2 x1 = __bfloat1622float2(__floats2bfloat162_rn(((0.f + u2f(a0.z) + u2f(a2.z)) + (0.f + u2f(a1.z) + u2f(a3.z))) * alpha,
                                                                           ((0.f + u2f(a0.w) + u2f(a2.w)) + (0.f + u2f(a1.w) + u2f(a3.w))) * alpha));
                op_norm_fp4(p, row, tid, x0, x1, dinv, sc, sh, gt, smem);
                op_done(p, C_ROWS, tid);
            } else {
                const __nv_bfloat16* st = p.style_final + static_cast<size_t>(s) * style_layer + style_row_off;
                uint32_t sv[2], hv[2];
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    sv[q] = ldg_pre4(st + 2 * (tid + q * 256));
                    hv[q] = ldg_pre4(st + DIM + 2 * (tid + q * 256));
                }
                const float falpha = e->alpha_down;
                ROW_WAIT(C_DOWN, static_cast<uint32_t>(ND) * n);
                op_norm_final(p, row, tid, falpha, sv, hv, smem);
            }
        }
        __syncthreads();
        op_action_out(p, row, tid, s == p.steps - 1, smem);
    }
    // Every pool has finished once all rows are here (their last ops are ancestors of the
    // final norm), so the first row can reset the counters for the next run. After a timeout
    // that does not hold, so the error stays set until the host has reset everything.
    __threadfence();
    __syncthreads();
    if (tid < KDIM_IN && ld32_poll(p.err) != 0u)
        *reinterpret_cast<uint16_t*>(p.noise + static_cast<size_t>(row) * KDIM_IN + tid) = 0x7FC0;
    if (tid == 0) red_add(counter(p, C_DONE), 1u);
    if (row == 0) {
        ROW_WAIT(C_DONE, static_cast<uint32_t>(M));
        if (tid == 0) {
            // The final wait itself can time out after every row checked err.
            // Mark this replay before returning, even if its values were finite.
            if (limit == 0u) {
                *reinterpret_cast<uint16_t*>(p.noise) = 0x7FC0;
                return;
            }
            for (int c = 0; c < C_COUNT; ++c) *counter(p, c) = 0u;
            __threadfence();
        }
    }
}

// ── qkv: GEMM + RoPE + K/V cache write ───────────────────────────────────

__device__ __forceinline__ void pool_q(const MegaParams& p, int x, uint8_t* smem) {
    constexpr int KCH_ = 8, NTW = 2, ASTR = 528, SSTR = 80;
    uint32_t limit = SPIN_LIMIT;
    uint8_t* sA = smem + 64;
    uint8_t* sS = sA + 16 * ASTR;
    uint8_t* sSB = sS + 16 * SSTR;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, t0 = lane & 3, t1 = lane >> 2;
    const int M = p.M, L = p.layers, T = p.steps * L;
    const int pos = p.devpos ? *p.devpos : 0;
    const bool qw = warp < Q_AW;
    const int qcol0 = x * (16 * Q_AW) + warp * 16;
    // RoPE pairs are constant for the run: read once.
    uint32_t rp[NTW][2];
#pragma unroll
    for (int t = 0; t < NTW; ++t) {
        rp[t][0] = rp[t][1] = 0u;
        if (qw) {
            const int col = qcol0 + t * 8 + 2 * t0;
            if (col < QD + HD) {
                const int d = (col < QD ? col : col - QD) % HD;
                if (t1 < M) rp[t][0] = *reinterpret_cast<const uint32_t*>(p.rope + t1 * HD + d);
                if (t1 + 8 < M) rp[t][1] = *reinterpret_cast<const uint32_t*>(p.rope + (t1 + 8) * HD + d);
            }
        }
    }
    __syncthreads();
    const int total = M * 36;
    plan_act<ASTR, SSTR>(smem, sA, sS, p.act, p.act_sf, ACT_RS, SF_RS, M, tid);
    MEGA_WAIT(C_INIT, 1u);      // the scales are read before each op's wait
    for (int n = 0; n < T; ++n) {
        const int s = n / L, l = n % L;
        const LayerEntry* e = p.table + l;
        const uint32_t rows_base = static_cast<uint32_t>(s) * 2 * L + 2 * l;
        uint4 w[KCH_][NTW];
        for (int i = tid; i < 2 * Q_AW * KCH_ * 4; i += THREADS) {
            const int tl = i / (KCH_ * 4), c = (i / 4) % KCH_, part = i % 4;
            const size_t tile = static_cast<size_t>(x * (2 * Q_AW) + tl) * 8 + c;
            cp_async_16(sSB + (tl * KCH_ + c) * 64 + part * 16, e->sf_qkv + tile * 64 + part * 16, true);
        }
        asm volatile("cp.async.commit_group;\n" ::);
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        if (qw) load_weights<KCH_, NTW>(w, e->w_qkv, 8, 0, lane, qcol0 / 8, 1);
        // Plain loads after a wake miss the L1 (the wait invalidates it): keep them out of the op.
        const float alpha = p.scales[n].alpha_qkv;
        __nv_bfloat16* const k_write = e->k_write;
        __nv_bfloat16* const v_write = e->v_write;
        const CopyRegs plan = plan_read(smem, tid, total);
        MEGA_WAIT(C_ROWS, static_cast<uint32_t>(M) * (rows_base + 1));
        plan_run(plan, tid, total);
        __syncthreads();
        if (qw) {
            float acc[NTW][4];
#pragma unroll
            for (int t = 0; t < NTW; ++t)
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[t][i] = 0.f;
#pragma unroll
            for (int c = 0; c < KCH_; ++c) mma_chunk<NTW, ASTR, SSTR>(acc, w[c], sA, sS, sSB, warp * NTW, KCH_, c, lane);
#pragma unroll
            for (int t = 0; t < NTW; ++t) {
                const int col = qcol0 + t * 8 + 2 * t0;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int row = t1 + 8 * h;
                    if (row < M) {
                        const float2 v = one_split(acc[t][2 * h], acc[t][2 * h + 1], alpha);
                        const size_t kv_row = static_cast<size_t>(pos + row);
                        if (col < QD + HD) {
                            const float2 cs = bf2(rp[t][h]);
                            const __nv_bfloat162 packed =
                                __floats2bfloat162_rn(v.x * cs.x - v.y * cs.y, v.y * cs.x + v.x * cs.y);
                            if (col < QD)
                                *reinterpret_cast<__nv_bfloat162*>(p.Q + static_cast<size_t>(row) * QD + col) = packed;
                            else
                                *reinterpret_cast<__nv_bfloat162*>(k_write + kv_row * HD + (col - QD)) = packed;
                        } else {
                            *reinterpret_cast<__nv_bfloat162*>(v_write + kv_row * HD + (col - QD - HD)) =
                                __floats2bfloat162_rn(v.x, v.y);
                        }
                    }
                }
            }
        }
        op_done(p, C_QKV, tid);
    }
}

// ── gu: gate and up columns of one output range + GeGLU -> NVFP4 ─────────

__device__ __forceinline__ void pool_gu(const MegaParams& p, int x, uint8_t* smem) {
    constexpr int KCH_ = 8, NTW = 2, ASTR = 528, SSTR = 80;
    uint32_t limit = SPIN_LIMIT;
    uint8_t* sA = smem + 64;
    uint8_t* sS = sA + 16 * ASTR;
    uint8_t* sSB = sS + 16 * SSTR;                           // [16 tiles][8 chunks][64]
    float* sV = reinterpret_cast<float*>(sSB + 16 * KCH_ * 64);    // [16][64]
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, t0 = lane & 3, t1 = lane >> 2;
    const int M = p.M, L = p.layers, T = p.steps * L;
    const int gq2 = 2 * GU_AW;     // output quads per row of this CTA
    const int tasks = M * gq2;
    const int total = M * 36;
    plan_act<ASTR, SSTR>(smem, sA, sS, p.act, p.act_sf, ACT_RS, SF_RS, M, tid);
    MEGA_WAIT(C_INIT, 1u);
    for (int n = 0; n < T; ++n) {
        const int s = n / L, l = n % L;
        const LayerEntry* e = p.table + l;
        const uint32_t rows_base = static_cast<uint32_t>(s) * 2 * L + 2 * l;
        uint4 w[KCH_][NTW];
        for (int i = tid; i < 2 * GU_AW * KCH_ * 4; i += THREADS) {
            const int tl = i / (KCH_ * 4), c = (i / 4) % KCH_, part = i % 4;
            const size_t tile = static_cast<size_t>(x * GU_AW + tl / 2 + (tl & 1) * (HALF / 8)) * 8 + c;
            cp_async_16(sSB + (tl * KCH_ + c) * 64 + part * 16, e->sf_gu + tile * 64 + part * 16, true);
        }
        asm volatile("cp.async.commit_group;\n" ::);
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        // Tile 0 of a warp holds gate columns, tile 1 the matching up columns.
        load_weights<KCH_, NTW>(w, e->w_gu, 8, 0, lane, x * GU_AW + warp, HALF / 8);
        const float alpha = p.scales[n].alpha_gu, inv_gs = p.scales[n].inv_gs_down;
        const CopyRegs plan = plan_read(smem, tid, total);
        MEGA_WAIT(C_ROWS, static_cast<uint32_t>(M) * (rows_base + 2));
        plan_run(plan, tid, total);
        __syncthreads();
        {
            float acc[NTW][4];
#pragma unroll
            for (int t = 0; t < NTW; ++t)
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[t][i] = 0.f;
#pragma unroll
            for (int c = 0; c < KCH_; ++c) mma_chunk<NTW, ASTR, SSTR>(acc, w[c], sA, sS, sSB, warp * NTW, KCH_, c, lane);
            const int idx = warp * 8 + 2 * t0;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = t1 + 8 * h;
                if (row < M) {
                    const float2 g = one_split(acc[0][2 * h], acc[0][2 * h + 1], alpha);
                    const float2 u = one_split(acc[1][2 * h], acc[1][2 * h + 1], alpha);
                    sV[row * 64 + idx] = tanh_gelu(g.x) * u.x * inv_gs;
                    sV[row * 64 + idx + 1] = tanh_gelu(g.y) * u.y * inv_gs;
                }
            }
        }
        __syncthreads();
        // Quads of four values, as gate_gelu: lanes past the end clamp so that every
        // quad shuffles with its full membership.
        if (warp * 32 < tasks) {
            const bool valid = tid < tasks;
            const int index = valid ? tid : tasks - 4 + (tid & 3);
            const int row = index / gq2, q4 = index % gq2;
            const float* vp = sV + row * 64 + q4 * 4;
            uint16_t bits;
            uint8_t code;
            quant_quad4_bits(vp[0], vp[1], vp[2], vp[3], bits, code);
            if (valid) {
                const int q = x * gq2 + q4;
                *reinterpret_cast<uint16_t*>(p.act_large + static_cast<size_t>(row) * AL_RS + 2 * q) = bits;
                if ((q & 3) == 0) p.act_sf_large[static_cast<size_t>(row) * SL_RS + (q >> 2)] = code;
            }
        }
        op_done(p, C_GU, tid);
    }
}

// ── o: some columns x the even or the odd heads ──────────────────────────

__device__ __forceinline__ void pool_o(const MegaParams& p, int x, uint8_t* smem) {
    constexpr int KCH_ = 8, NTW = 1, ASTR = 528, SSTR = 80;
    uint32_t limit = SPIN_LIMIT;
    uint8_t* sA = smem + 64;
    uint8_t* sS = sA + 16 * ASTR;
    uint8_t* sSB = sS + 16 * SSTR;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, t0 = lane & 3, t1 = lane >> 2;
    const int M = p.M, L = p.layers, T = p.steps * L;
    const uint32_t combine_ctas = static_cast<uint32_t>(M) * NH / COMBINE_TILES;
    const int ntiles = DIM / (8 * O_AW);
    const int xx = x % ntiles, y = x / ntiles;
    const int ocol = xx * (8 * O_AW) + warp * 8 + 2 * t0;
    float* obase = p.o_part + static_cast<size_t>(y) * M * DIM;
    const int total = M * 36;
    // A 128-byte piece and a 16-byte scale piece per head and row.
    {
        PlanEntry* me = reinterpret_cast<PlanEntry*>(smem + SPLAN) + tid * PLAN_COPIES;
        const int na = M * 32;
#pragma unroll
        for (int k = 0; k < PLAN_COPIES; ++k) {
            const int i = tid + k * THREADS;
            if (i < total) {
                if (i < na) {
                    const int row = i >> 5, off = (i & 31) << 4;
                    const int src = (off / 128) * 256 + y * 128 + off % 128;
                    me[k].d = smem_addr(sA + row * ASTR + off);
                    me[k].s = p.act_o + static_cast<size_t>(row) * AO_RS + src;
                } else {
                    const int j = i - na, row = j >> 2, off = (j & 3) << 4;
                    me[k].d = smem_addr(sS + row * SSTR + off);
                    me[k].s = p.act_o_sf + static_cast<size_t>(row) * SO_RS + off * 2 + y * 16;
                }
            }
        }
    }
    for (int n = 0; n < T; ++n) {
        const LayerEntry* e = p.table + n % L;
        uint4 w[KCH_][NTW];
        for (int i = tid; i < O_AW * KCH_ * 4; i += THREADS) {
            const int tl = i / (KCH_ * 4), c = (i / 4) % KCH_, part = i % 4;
            const int chunk = (c / 2) * 4 + y * 2 + c % 2;   // heads y, y + 2, y + 4, y + 6
            const size_t tile = static_cast<size_t>(xx * O_AW + tl) * (QD / 128) + chunk;
            cp_async_16(sSB + (tl * KCH_ + c) * 64 + part * 16, e->sf_o + tile * 64 + part * 16, true);
        }
        asm volatile("cp.async.commit_group;\n" ::);
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        {
#pragma unroll
            for (int c = 0; c < KCH_; ++c) {
                const int chunk = (c / 2) * 4 + y * 2 + c % 2;
                const size_t tile = static_cast<size_t>(xx * O_AW + warp) * (QD / 128) + chunk;
                w[c][0] = ldg_stream(e->w_o + (tile * 32 + lane) * 16);
            }
        }
        const CopyRegs plan = plan_read(smem, tid, total);
        MEGA_WAIT(C_COMBINE, combine_ctas * (n + 1));
        plan_run(plan, tid, total);
        __syncthreads();
        {
            float sum[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                float acc[1][4] = {{0.f, 0.f, 0.f, 0.f}};
#pragma unroll
                for (int c = 2 * h; c < 2 * h + 2; ++c) mma_chunk<NTW, ASTR, SSTR>(acc, w[c], sA, sS, sSB, warp, KCH_, c, lane);
#pragma unroll
                for (int i = 0; i < 4; ++i) sum[i] += acc[0][i];
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = t1 + 8 * h;
                if (row < M)
                    *reinterpret_cast<float2*>(obase + static_cast<size_t>(row) * DIM + ocol) = make_float2(sum[2 * h], sum[2 * h + 1]);
            }
        }
        op_done(p, C_O, tid);
    }
}

// ── down: 128 columns x one K split, as the skinny GEMM ──────────────────

__device__ __forceinline__ void pool_down(const MegaParams& p, int x, uint8_t* smem) {
    constexpr int KCH_ = 8, NTW = 2, ASTR = 528, SSTR = 80;
    uint32_t limit = SPIN_LIMIT;
    uint8_t* sA = smem + 64;
    uint8_t* sS = sA + 16 * ASTR;
    uint8_t* sSB = sS + 16 * SSTR;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, t0 = lane & 3, t1 = lane >> 2;
    const int M = p.M, L = p.layers, T = p.steps * L;
    const int xx = x % 8, y = x / 8;
    float* dbase = p.down_part + static_cast<size_t>(y) * M * DIM;
    const int total = M * 36;
    plan_act<ASTR, SSTR>(smem, sA, sS, p.act_large + y * 512, p.act_sf_large + y * 64, AL_RS, SL_RS, M, tid);
    for (int n = 0; n < T; ++n) {
        const LayerEntry* e = p.table + n % L;
        uint4 w[KCH_][NTW];
        for (int i = tid; i < 16 * KCH_ * 4; i += THREADS) {
            const int tl = i / (KCH_ * 4), c = (i / 4) % KCH_, part = i % 4;
            const size_t tile = static_cast<size_t>(xx * 16 + tl) * (HALF / 128) + y * 8 + c;
            cp_async_16(sSB + (tl * KCH_ + c) * 64 + part * 16, e->sf_down + tile * 64 + part * 16, true);
        }
        asm volatile("cp.async.commit_group;\n" ::);
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        load_weights<KCH_, NTW>(w, e->w_down, HALF / 128, y * 8, lane, xx * 16 + warp * NTW, 1);
        const CopyRegs plan = plan_read(smem, tid, total);
        MEGA_WAIT(C_GU, static_cast<uint32_t>(NGU) * (n + 1));
        plan_run(plan, tid, total);
        __syncthreads();
        float acc[NTW][4];
#pragma unroll
        for (int t = 0; t < NTW; ++t)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[t][i] = 0.f;
#pragma unroll
        for (int c = 0; c < KCH_; ++c) mma_chunk<NTW, ASTR, SSTR>(acc, w[c], sA, sS, sSB, warp * NTW, KCH_, c, lane);
#pragma unroll
        for (int t = 0; t < NTW; ++t) {
            const int col = xx * 128 + (warp * NTW + t) * 8 + 2 * t0;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = t1 + 8 * h;
                if (row < M)
                    *reinterpret_cast<float2*>(dbase + static_cast<size_t>(row) * DIM + col) = make_float2(acc[t][2 * h], acc[t][2 * h + 1]);
            }
        }
        op_done(p, C_DOWN, tid);
    }
}

// ── split: cross-attention over one key chunk for one head ───────────────

constexpr int AS_V = 64, AS_Q = AS_V + KCH * KSTR * 2, AS_P = AS_Q + 16 * KSTR * 2, AS_S = AS_P + 16 * PSTR * 2,
              AS_M = AS_S + 16 * KCH * 4, AS_L = AS_M + 64;
static_assert(AS_L + 64 <= static_cast<int>(SMEM_BYTES), "attention smem");

__device__ __forceinline__ void pool_split(const MegaParams& p, int x, uint8_t* smem) {
    uint32_t limit = SPIN_LIMIT;
    __nv_bfloat16* sV = reinterpret_cast<__nv_bfloat16*>(smem + AS_V);
    __nv_bfloat16* sQ = reinterpret_cast<__nv_bfloat16*>(smem + AS_Q);
    __nv_bfloat16* sP = reinterpret_cast<__nv_bfloat16*>(smem + AS_P);
    float* sS = reinterpret_cast<float*>(smem + AS_S);
    float* sM = reinterpret_cast<float*>(smem + AS_M);
    float* sL = reinterpret_cast<float*>(smem + AS_L);
    const int split = x % p.splits, head = x / p.splits;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int M = p.M, L = p.layers, T = p.steps * L;
    const int k0 = split * KCH;
    const int pos = p.devpos ? *p.devpos : 0;
    const int valid = p.seqused ? *p.seqused : p.kv_len;
    const int dec0 = p.dec_key0 + pos;
    // The keys of this chunk that the decoder itself writes, layer by layer.
    const int dec_lo = dec0 > k0 ? dec0 : k0;
    int dec_hi = dec0 + M < k0 + KCH ? dec0 + M : k0 + KCH;
    if (dec_hi > valid) dec_hi = valid;
    if (dec_hi > p.kv_len) dec_hi = p.kv_len;
    const int dec_copies = dec_hi > dec_lo ? (dec_hi - dec_lo) * (HD / 8) : 0;
    const bool has_dec = dec_copies > 0;
    float* part = p.scratch + (static_cast<size_t>(head) * p.splits + split) * PART;
    const int key = k0 + warp * 8 + g;           // this lane's K row in the S mma
    // Keys of this chunk that exist. For the others S is -inf and P exactly 0, so their
    // mma work could only add +0 to accumulators that started at +0.
    const int valid_keys = (valid < p.kv_len ? valid : p.kv_len) - k0;
    const bool key_ok = key < valid && key < p.kv_len;
    const bool key_dec = key_ok && key >= dec0;
    // Rows of the row-statistics threads in this warp; the rest skip them.
    const int rows_here = M - 4 * warp;
    const uint32_t stat_mask = rows_here >= 4 ? 0xffffffffu : (1u << (8 * (rows_here > 0 ? rows_here : 0))) - 1u;

    for (int n = 0; n < T; ++n) {
        const LayerEntry* e = p.table + n % L;
        const __nv_bfloat16* Kb = e->k_base;
        const __nv_bfloat16* Vb = e->v_base;
        if (tid == 0) {
            const uint32_t t0 = clk32(), d = PACE_SPLIT_CLK * static_cast<uint32_t>(x);
            while (clk32() - t0 < d) {}
        }
        __syncthreads();
        // K and V of the encoder prefix are constant: fetch them while waiting. K passes
        // through smem, because whole 16-byte copies move far fewer bytes through the L2
        // than per-lane reads of what the mma fragments want, then V takes its place.
        // A key of the other pass gets no copy at all: source size 0 zero-fills.
        for (int c = tid; c < KCH * (HD / 8); c += THREADS) {
            const int r = c / (HD / 8), d = (c % (HD / 8)) * 8, kk = k0 + r;
            const bool ok = kk < valid && kk < p.kv_len;
            if (!(ok && kk >= dec0))
                cp_async_16(sV + r * KSTR + d, Kb + static_cast<size_t>(ok ? kk : 0) * HD + d, ok);
        }
        asm volatile("cp.async.commit_group;\n" ::);
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        uint32_t kr[HD / 16][2];
#pragma unroll
        for (int ks = 0; ks < HD / 16; ++ks) {
            const int d0 = ks * 16 + 2 * t;
            kr[ks][0] = ld32s(sV + (warp * 8 + g) * KSTR + d0);
            kr[ks][1] = ld32s(sV + (warp * 8 + g) * KSTR + d0 + 8);
        }
        __syncthreads();
        for (int c = tid; c < KCH * (HD / 8); c += THREADS) {
            const int r = c / (HD / 8), d = (c % (HD / 8)) * 8, kk = k0 + r;
            const bool ok = kk < valid && kk < p.kv_len;
            if (!(ok && kk >= dec0))
                cp_async_16(sV + r * KSTR + d, Vb + static_cast<size_t>(ok ? kk : 0) * HD + d, ok);
        }
        asm volatile("cp.async.commit_group;\n" ::);
        MEGA_WAIT(C_QKV, static_cast<uint32_t>(NQ) * (n + 1));
        if (has_dec) {
            // Decoder keys take the same route as the prefix: 16-byte copies into smem
            // (their V rows are not needed until later), then into registers.
            for (int c = tid; c < dec_copies; c += THREADS) {
                const int kk = dec_lo + c / (HD / 8), d = (c % (HD / 8)) * 8;
                cp_async_16(sV + (kk - k0) * KSTR + d, Kb + static_cast<size_t>(kk) * HD + d, true);
            }
        }
        for (int c = tid; c < M * (HD / 8); c += THREADS) {
            const int r = c / (HD / 8), d = (c % (HD / 8)) * 8;
            cp_async_16(sQ + r * KSTR + d, p.Q + static_cast<size_t>(r) * QD + head * HD + d, true);
        }
        asm volatile("cp.async.commit_group;\n" ::);
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        if (has_dec) {
            if (key_dec) {
#pragma unroll
                for (int ks = 0; ks < HD / 16; ++ks) {
                    const int d0 = ks * 16 + 2 * t;
                    kr[ks][0] = ld32s(sV + (warp * 8 + g) * KSTR + d0);
                    kr[ks][1] = ld32s(sV + (warp * 8 + g) * KSTR + d0 + 8);
                }
            }
            __syncthreads();
            for (int c = tid; c < dec_copies; c += THREADS) {
                const int kk = dec_lo + c / (HD / 8), d = (c % (HD / 8)) * 8;
                cp_async_16(sV + (kk - k0) * KSTR + d, Vb + static_cast<size_t>(kk) * HD + d, true);
            }
            asm volatile("cp.async.commit_group;\n" ::);
        }

        // S = Q K^T: one n8 tile (8 keys) per warp.
        {
            float sv[4] = {0.f, 0.f, 0.f, 0.f};
            const __nv_bfloat16* q0 = sQ + (lane & 15) * KSTR + (lane >> 4) * 8;
            if (warp * 8 < valid_keys) {
#pragma unroll
                for (int ks = 0; ks < HD / 16; ++ks) {
                    uint32_t a0, a1, a2, a3;
                    ldm_x4(a0, a1, a2, a3, q0 + ks * 16);
                    mma_bf16(sv, a0, a1, a2, a3, kr[ks][0], kr[ks][1]);
                }
            }
#pragma unroll
            for (int ee = 0; ee < 4; ++ee) {
                const int row = g + (ee >= 2 ? 8 : 0);
                if (row < M) {
                    const int kk = warp * 8 + 2 * t + (ee & 1);
                    sS[row * KCH + kk] = (k0 + kk) < valid ? sv[ee] * p.scale : -INFINITY;
                }
            }
        }
        __syncthreads();

        // P = exp(S - m): 8 threads per row, 8 keys each (the split kernel's layout).
        if (tid < 8 * M) {
            const int row = tid >> 3, pt = tid & 7;
            // One read of the eight S values, one write of the eight P values.
            const float4* sr = reinterpret_cast<const float4*>(sS + row * KCH + pt * 8);
            const float4 v0 = sr[0], v1 = sr[1];
            const float v[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
            float m = -INFINITY;
#pragma unroll
            for (int k = 0; k < 8; ++k) m = fmaxf(m, v[k]);
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(stat_mask, m, o));
            float lv = 0.f;
            uint32_t pk[4];
#pragma unroll
            for (int k = 0; k < 8; k += 2) {
                const float pa = (m == -INFINITY) ? 0.f : __expf(v[k] - m);
                const float pb = (m == -INFINITY) ? 0.f : __expf(v[k + 1] - m);
                lv += pa;
                lv += pb;
                const __nv_bfloat162 pp = __floats2bfloat162_rn(pa, pb);
                pk[k / 2] = *reinterpret_cast<const uint32_t*>(&pp);
            }
            *reinterpret_cast<uint4*>(sP + row * PSTR + pt * 8) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) lv += __shfl_xor_sync(stat_mask, lv, o);
            if (pt == 0) { sM[row] = m; sL[row] = lv; }
        }
        if (has_dec) asm volatile("cp.async.wait_group 0;\n" ::);   // decoder V rows
        __syncthreads();

        // O = P V: 32 output dims per warp (four n8 tiles).
        float o[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int ee = 0; ee < 4; ++ee) o[j][ee] = 0.f;
#pragma unroll
        for (int ks = 0; ks < KCH / 16; ++ks) {
            if (ks * 16 < valid_keys) {
                uint32_t a0, a1, a2, a3;
                ldm_x4(a0, a1, a2, a3, sP + (lane & 15) * PSTR + (lane >> 4) * 8 + ks * 16);
                const __nv_bfloat16* vrow = sV + (ks * 16 + (lane & 15)) * KSTR + warp * 32;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t b0, b1;
                    ldmatrix_x2_trans(b0, b1, vrow + j * 8);
                    mma_bf16(o[j], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        if (tid < M) { part[tid] = sM[tid]; part[16 + tid] = sL[tid]; }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d = warp * 32 + j * 8 + 2 * t;
            if (g < M) *reinterpret_cast<float2*>(part + 32 + g * HD + d) = make_float2(o[j][0], o[j][1]);
            if (g + 8 < M) *reinterpret_cast<float2*>(part + 32 + (g + 8) * HD + d) = make_float2(o[j][2], o[j][3]);
        }
        op_done(p, C_SPLIT, tid);
    }
}

// ── combine: two (row, head) tiles per CTA, four warps each ──────────────

__device__ __forceinline__ void pool_combine(const MegaParams& p, int x, uint8_t* smem) {
    uint32_t limit = SPIN_LIMIT;
    float* sW = reinterpret_cast<float*>(smem + 64);   // [2][32]
    float* sInv = sW + 64;                             // [2]
    const int tid = threadIdx.x, sub = tid >> 7, t7 = tid & 127;
    const int tile = COMBINE_TILES * x + sub, row = tile % p.M, head = tile / p.M;
    const int splits = p.splits, L = p.layers, T = p.steps * L;
    const uint32_t round = static_cast<uint32_t>(NH) * splits;
    const float* base = p.scratch + static_cast<size_t>(head) * splits * PART;
    MEGA_WAIT(C_INIT, 1u);
    for (int n = 0; n < T; ++n) {
        const float inv_gs = p.scales[n].inv_gs_o;
        MEGA_WAIT(C_SPLIT, round * (n + 1));
        if (t7 < 32) {
            const uint32_t mr = t7 < splits ? ldg_pre4(base + t7 * PART + row) : 0u;
            const uint32_t lr = t7 < splits ? ldg_pre4(base + t7 * PART + 16 + row) : 0u;
            const float ms = t7 < splits ? u2f(mr) : -INFINITY;
            const float ls = t7 < splits ? u2f(lr) : 0.f;
            float Mx = ms;
            // At most 16 splits: the lanes past them hold -inf and +0, so the first round of
            // the 32-lane trees changes nothing.
            static_assert(MAX_SPLITS <= 16, "combine shuffles over 16 lanes");
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) Mx = fmaxf(Mx, __shfl_xor_sync(0xffffffffu, Mx, o));
            const float wv = (ms == -INFINITY) ? 0.f : __expf(ms - Mx);
            float Lv = wv * ls;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) Lv += __shfl_xor_sync(0xffffffffu, Lv, o);
            sW[sub * 32 + t7] = wv;
            if (t7 == 0) sInv[sub] = 1.0f / Lv;
        }
        __syncthreads();
        {
            uint2 ov[MAX_SPLITS];
    #pragma unroll
            for (int i = 0; i < MAX_SPLITS; ++i) {
                const int sp = i < splits ? i : 0;
                ov[i] = ldg_pre8(base + sp * PART + 32 + row * HD + 2 * t7);
            }
            float acc0 = 0.f, acc1 = 0.f;
    #pragma unroll
            for (int i = 0; i < MAX_SPLITS; ++i) {
                if (i < splits) {
                    const float wv = sW[sub * 32 + i];
                    acc0 += wv * u2f(ov[i].x);
                    acc1 += wv * u2f(ov[i].y);
                }
            }
            const float inv = sInv[sub];
            const float2 f = __bfloat1622float2(__floats2bfloat162_rn(acc0 * inv, acc1 * inv));
            // One 16-element NVFP4 block over eight lanes, each lane owning two values.
            const float v0 = f.x * inv_gs, v1 = f.y * inv_gs;
            float amax = fmaxf(fabsf(v0), fabsf(v1));
    #pragma unroll
            for (int o = 1; o < 8; o <<= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const uint8_t code = act_scale_code(amax * (1.0f / 6.0f));
            const float d = ue4m3_value(code);
            const float qinv = d > 0.f ? 1.0f / d : 0.f;
            const uint16_t bits = e2m1x4(v0 * qinv, v1 * qinv, 0.f, 0.f);
            p.act_o[static_cast<size_t>(row) * AO_RS + head * (HD / 2) + t7] = static_cast<uint8_t>(bits & 0xff);
            if ((t7 & 7) == 0)
                p.act_o_sf[static_cast<size_t>(row) * SO_RS + head * (HD / 16) + (t7 >> 3)] = code;
        }
        op_done(p, C_COMBINE, tid);
    }
}

// ── The kernel ───────────────────────────────────────────────────────────

__global__ void __launch_bounds__(THREADS, 2) mega_kernel(const MegaParams p) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    const int cta = p.remap[blockIdx.x];
    if (cta < p.e_rows) pool_rows(p, cta, smem_raw);
    else if (cta < p.e_q) pool_q(p, cta - p.e_rows, smem_raw);
    else if (cta < p.e_gu) pool_gu(p, cta - p.e_q, smem_raw);
    else if (cta < p.e_o) pool_o(p, cta - p.e_gu, smem_raw);
    else if (cta < p.e_down) pool_down(p, cta - p.e_o, smem_raw);
    else if (cta < p.e_split) pool_split(p, cta - p.e_down, smem_raw);
    else pool_combine(p, cta - p.e_split, smem_raw);
}


// ── Host side ────────────────────────────────────────────────────────────

struct Handle {
    MegaParams p;
    LayerEntry* table = nullptr;
    StepScale* scales = nullptr;
    HostLayer* host_table = nullptr;
    HostScale* host_scales = nullptr;
    uint16_t* remap = nullptr;
    uint8_t* arena = nullptr;
    int grid = 0;
};

void destroy(Handle* h) {
    if (!h) return;
    cudaFree(h->table);
    cudaFree(h->scales);
    cudaFree(h->host_table);
    cudaFree(h->host_scales);
    cudaFree(h->remap);
    cudaFree(h->arena);
    delete h;
}

static cudaError_t upload_tables(Handle* h, const HostArgs& a) {
    const int L = a.layers, T = a.steps * L;
    cudaError_t rc = cudaMemcpy(h->host_table, a.layer, sizeof(HostLayer) * L, cudaMemcpyHostToDevice);
    if (rc) return rc;
    rc = cudaMemcpy(h->host_scales, a.scale_ptr, sizeof(HostScale) * T, cudaMemcpyHostToDevice);
    if (rc) return rc;
    std::vector<LayerEntry> tmp(L);
    for (int l = 0; l < L; ++l) {
        const HostLayer& s = a.layer[l];
        LayerEntry& e = tmp[l];
        std::memset(&e, 0, sizeof(e));
        e.w_qkv = reinterpret_cast<const uint8_t*>(s.w_qkv); e.sf_qkv = reinterpret_cast<const uint8_t*>(s.sf_qkv);
        e.w_o = reinterpret_cast<const uint8_t*>(s.w_o); e.sf_o = reinterpret_cast<const uint8_t*>(s.sf_o);
        e.w_gu = reinterpret_cast<const uint8_t*>(s.w_gu); e.sf_gu = reinterpret_cast<const uint8_t*>(s.sf_gu);
        e.w_down = reinterpret_cast<const uint8_t*>(s.w_down); e.sf_down = reinterpret_cast<const uint8_t*>(s.sf_down);
        e.k_write = reinterpret_cast<__nv_bfloat16*>(s.k_write); e.v_write = reinterpret_cast<__nv_bfloat16*>(s.v_write);
        e.k_base = reinterpret_cast<const __nv_bfloat16*>(s.k_base); e.v_base = reinterpret_cast<const __nv_bfloat16*>(s.v_base);
    }
    return cudaMemcpy(h->table, tmp.data(), sizeof(LayerEntry) * L, cudaMemcpyHostToDevice);
}

// Assign block indices to pools, not an execution order. On a 170-SM RTX 5090,
// tracing %smid showed that blocks i and i+170 often shared an SM. Pair a pool
// that prefetches weights with one that is idle then to reduce contention.
// Changing M changes pool boundaries, so we timed permutations for each M.
// CUDA does not guarantee these pairings. Any permutation is correct.
// r q g o d s c = rows, qkv, gate-up, o, down, split, combine.
static const char* pool_order(int M) {
    static const char* const orders[17] = {
        "",
        "ogrdqsc", "ogrdqsc", "ogrdqsc", "ogrdqsc", "ogrdqsc", "ogrdqsc", "ogrdqsc", "ogrdqsc",  // 1..8
        "ogdrqsc",                                                                                 // 9
        "qogdrcs",                                                                                 // 10
        "rgdoqsc",                                                                                 // 11
        "drgqosc", "drgqosc", "drgqosc",                                                           // 12..14
        "dgrqosc", "dgrqosc",                                                                      // 15, 16
    };
    return orders[M];
}

static void placement(const MegaParams& p, int grid, uint16_t* map) {
    int i = 0;
    for (const char* c = pool_order(p.M); *c; ++c) {
        int v = 0, end = 0;
        switch (*c) {
            case 'r': v = 0; end = p.e_rows; break;
            case 'q': v = p.e_rows; end = p.e_q; break;
            case 'g': v = p.e_q; end = p.e_gu; break;
            case 'o': v = p.e_gu; end = p.e_o; break;
            case 'd': v = p.e_o; end = p.e_down; break;
            case 's': v = p.e_down; end = p.e_split; break;
            default: v = p.e_split; end = grid; break;
        }
        while (v < end) map[i++] = static_cast<uint16_t>(v++);
    }
}

// Only a known unsupported configuration may fall back to the skinny path.
// Propagate CUDA failures through pybind and release partially allocated buffers.
static void check_setup(cudaError_t rc, const char* operation) {
    if (rc != cudaSuccess)
        throw std::runtime_error(std::string("pi05_mega_create: ") + operation + ": " + cudaGetErrorString(rc));
}

Handle* create(const HostArgs& a, std::string* message) {
    auto unsupported = [&](const std::string& m) -> Handle* {
        if (message) *message = m;
        return nullptr;
    };
    if (a.M < 1 || a.M > 16) return unsupported("chunk must be 1..16 rows");
    if (a.kv_len < a.M || a.kv_len > KCH * MAX_SPLITS)
        return unsupported("unsupported number of attention splits");
    const int splits = (a.kv_len + KCH - 1) / KCH;
    if (a.layers < 1 || a.layers > 64 || a.steps < 1 || a.steps > 1024 / a.layers)
        return unsupported("invalid number of (step, layer) entries");
    const int total_ops = a.steps * a.layers;

    int dev = 0;
    cudaDeviceProp prop;
    check_setup(cudaGetDevice(&dev), "get current device");
    check_setup(cudaGetDeviceProperties(&prop, dev), "read device properties");
    const int sms = prop.multiProcessorCount;

    std::unique_ptr<Handle, decltype(&destroy)> h(new Handle(), destroy);
    MegaParams& p = h->p;
    p.e_rows = a.M;
    p.e_q = p.e_rows + NQ;
    p.e_gu = p.e_q + NGU;
    p.e_o = p.e_gu + NO;
    p.e_down = p.e_o + ND;
    p.e_split = p.e_down + NH * splits;
    h->grid = p.e_split + NH * a.M / COMBINE_TILES;

    cudaFuncAttributes attr;
    int per_sm = 0;
    check_setup(cudaFuncSetAttribute(mega_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(SMEM_BYTES)), "enable dynamic shared memory");
    check_setup(cudaFuncGetAttributes(&attr, mega_kernel), "read kernel attributes");
    check_setup(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, mega_kernel, THREADS, SMEM_BYTES),
                "query occupancy");
    // Counters span CTAs. Require the complete grid to fit a cooperative launch
    // before allocating scratch. Placement within that grid is immaterial.
    if (!prop.cooperativeLaunch || h->grid > per_sm * sms) {
        return unsupported("the kernel needs " + std::to_string(h->grid) + " resident CTAs; this GPU keeps " +
                           std::to_string(per_sm * sms) + " (" + std::to_string(attr.numRegs) + " registers, " +
                           std::to_string(SMEM_BYTES) + " bytes of smem)" +
                           (prop.cooperativeLaunch ? "" : " and has no cooperative launch"));
    }
    check_setup(cudaMalloc(&h->table, sizeof(LayerEntry) * a.layers), "allocate layer table");
    check_setup(cudaMalloc(&h->host_table, sizeof(HostLayer) * a.layers), "allocate layer pointers");
    check_setup(cudaMalloc(&h->scales, sizeof(StepScale) * total_ops), "allocate scales");
    check_setup(cudaMalloc(&h->host_scales, sizeof(HostScale) * total_ops), "allocate scale pointers");
    check_setup(cudaMalloc(&h->arena, ARENA_BYTES + ARENA_ALIGN), "allocate scratch");
    uint8_t* base = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(h->arena) + ARENA_ALIGN - 1) & ~(ARENA_ALIGN - 1));
    check_setup(cudaMemset(base, 0, ARENA_BYTES), "zero scratch");

    p.table = h->table; p.scales = h->scales; p.host_table = h->host_table; p.host_scales = h->host_scales;
    p.act = base + A_ACT;
    p.act_sf = base + (a.M > 10 ? a.M : 10) * KIB;
    p.cnt = reinterpret_cast<uint32_t*>(base + A_CNT);
    p.err = reinterpret_cast<uint32_t*>(base + A_ERR);
    p.act_o = base + A_ACT_O;
    p.act_o_sf = base + A_ACT_O_SF;
    p.o_part = reinterpret_cast<float*>(base + A_O_PART);
    p.down_part = reinterpret_cast<float*>(base + A_DOWN_PART);
#define PTR(field, T) p.field = reinterpret_cast<T>(a.field)
    PTR(noise, __nv_bfloat16*); PTR(action, __nv_bfloat16*);
    PTR(w_in, const __nv_bfloat16*); PTR(b_in, const __nv_bfloat16*); PTR(w_out, const __nv_bfloat16*); PTR(b_out, const __nv_bfloat16*);
    PTR(act_large, uint8_t*); PTR(act_sf_large, uint8_t*);
    PTR(Q, __nv_bfloat16*); PTR(scratch, float*);
    PTR(rope, const __nv_bfloat16*); PTR(style_attn, const __nv_bfloat16*); PTR(style_ffn, const __nv_bfloat16*); PTR(style_final, const __nv_bfloat16*);
    PTR(devpos, const int*); PTR(seqused, const int*);
#undef PTR
    p.M = a.M; p.steps = a.steps; p.layers = a.layers; p.splits = splits;
    p.kv_len = a.kv_len; p.dec_key0 = a.dec_key0;
    p.scale = a.scale; p.eps = a.eps;
    std::vector<uint16_t> map(h->grid);
    placement(p, h->grid, map.data());
    check_setup(cudaMalloc(&h->remap, sizeof(uint16_t) * h->grid), "allocate CTA map");
    check_setup(cudaMemcpy(h->remap, map.data(), sizeof(uint16_t) * h->grid, cudaMemcpyHostToDevice), "upload CTA map");
    p.remap = h->remap;
    // The runs go to the pipeline's stream, which does not wait for the default stream used here.
    check_setup(upload_tables(h.get(), a), "upload tables");
    check_setup(cudaDeviceSynchronize(), "synchronize setup");
    if (message) {
        *message = "grid=" + std::to_string(h->grid) + " ctas_per_sm=" + std::to_string(per_sm) + " sms=" +
                   std::to_string(sms) + " regs=" + std::to_string(attr.numRegs) + " smem=" + std::to_string(SMEM_BYTES) +
                   " stack=" + std::to_string(attr.localSizeBytes) + " splits=" + std::to_string(splits) + " cooperative=1";
    }
    return h.release();
}

cudaError_t launch(Handle* h, cudaStream_t stream) {
    cudaLaunchAttribute cooperative;
    cooperative.id = cudaLaunchAttributeCooperative;
    cooperative.val.cooperative = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(h->grid);
    cfg.blockDim = dim3(THREADS);
    cfg.dynamicSmemBytes = SMEM_BYTES;
    cfg.stream = stream;
    cfg.attrs = &cooperative;
    cfg.numAttrs = 1;
    MegaParams arg = h->p;
    void* args[] = {&arg};
    return cudaLaunchKernelExC(&cfg, reinterpret_cast<const void*>(mega_kernel), args);
}

int check(Handle* h) {
    uint32_t e = 0;
    if (cudaMemcpy(&e, h->p.err, 4, cudaMemcpyDeviceToHost)) return -1;
    if (e && (cudaMemset(h->p.cnt, 0, C_COUNT * C_STRIDE * sizeof(uint32_t)) || cudaMemset(h->p.err, 0, 4) ||
              cudaDeviceSynchronize()))
        return -1;
    return static_cast<int>(e);
}

uint32_t* error_word(Handle* h) { return h->p.err; }

}  // namespace pi05_mega
}  // namespace flash_rt
