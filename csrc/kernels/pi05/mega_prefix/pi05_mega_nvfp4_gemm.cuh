// SPDX-License-Identifier: Apache-2.0
// Device-callable NVFP4 GEMM tile for SM120a.
// Same MMA instruction (mxf4nvf4 block_scale scale_vec::4X m16n8k64) and the same sequential K order as the
// CUTLASS SM120 block-scaled mainloop (k64 steps in ascending K, zero-initialized FP32 accumulators), so each
// output element is computed by the identical instruction sequence regardless of the M/N tile shape. Epilogues
// replicate CUTLASS LinCombPerColBiasEltAct(+BlockScaleFactor) with CUTLASS's own functors.
#pragma once
#include "nvfp4_skinny_common.cuh"

#include <cutlass/numeric_conversion.h>
#include <cutlass/numeric_types.h>
#include <cutlass/fast_math.h>
#include <cutlass/functional.h>
#include <cutlass/epilogue/thread/activation.h>

#include <cfloat>

namespace pi05_mega_tiles {
using namespace flash_rt::nvfp4_skinny;

constexpr int BKB = 64;      // bytes of one row per k-tile (128 e2m1)
constexpr int SFATOM = 512;  // CUTLASS Sm1xxBlockScaledConfig<16> atom: 128 rows x 4 scales

enum Epi : int { EPI_BIAS = 0, EPI_BIAS_RES = 1, EPI_BIAS_GELU_FP4 = 2, EPI_GEGLU_FP4 = 3 };

struct Fp4Gemm {
    const uint8_t* A; const uint8_t* SFA;   // e2m1 [M,K] row-major, K/2 bytes per row
    const uint8_t* B; const uint8_t* SFB;   // e2m1 [N,K]
    const __nv_bfloat16* bias;              // [N]
    const __nv_bfloat16* C;                 // [M,N] residual source (EPI_BIAS_RES), may alias D
    void* D;                                // BF16 [M,N] or e2m1 [M,N/2]
    uint8_t* SFD;                           // EPI_BIAS_GELU_FP4: output scales (CUTLASS layout)
    const float* alpha; const float* nc;    // device scalars
    const float* alpha2;                    // EPI_GEGLU_FP4: alpha_up (alpha = alpha_gate)
    float beta;
    int M, N, K, epi;
    const int* sk;                          // optional stream-K replay: per 128x128 tile [nr, k0,k1, ...] in 128-k tiles
    int sk_tn;                              // 128-wide N tiles of the replayed GEMM
    // Carry=3 covers one K range [xk0, xk1) of a 128x64 Down tile. The range index xr
    // and xlast decide the cross-CTA partial exchange through xws (per-thread fragment slots) and the flag xflag.
    int xk0, xk1, xr, xlast; float4* xws; uint32_t* xflag; uint32_t* xerr; uint32_t xlimit;
};
constexpr int PI05_MEGA_SPLIT_K_STRIDE = 9;           // up to 4 k-ranges per output tile

__device__ __forceinline__ uint32_t s_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void cpa16(uint32_t dst, const void* src, bool valid) {
    const int n = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(n));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ void ldsm4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ uint32_t lds32(uint32_t a) {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(a));
    return v;
}
// swizzled 64-byte rows: 16-byte chunk c of row r lives at chunk c ^ ((r >> 1) & 3) (conflict-free ldmatrix)
__device__ __forceinline__ uint32_t swz(int r, int c) { return static_cast<uint32_t>(r * 64 + ((c ^ ((r >> 1) & 3)) << 4)); }
__device__ __forceinline__ uint32_t sf_off(int r) { return static_cast<uint32_t>((r & 31) * 16 + ((r >> 5) & 3) * 4); }

template <int BM, int BN, int STAGES>
struct TileCfg {
    static constexpr int NA = BM > 128 ? BM / 128 : 1, NB = BN > 128 ? BN / 128 : 1;   // 128-row SF atoms per k64
    static constexpr int A_BYTES = BM * BKB, B_BYTES = BN * BKB, SFA_BYTES = NA * 2 * SFATOM, SFB_BYTES = NB * 2 * SFATOM;
    static constexpr int STAGE = A_BYTES + B_BYTES + SFA_BYTES + SFB_BYTES;
    static constexpr int SMEM = STAGES * STAGE;
};

#if defined(PI05_MEGA_FUSED_GEGLU)
#include "pi05_mega_gemma_geglu.cuh"
#endif
#include "pi05_mega_siglip_gelu.cuh"
// One BM x BN output tile (tm, tn) with 256 threads (8 warps laid out WM x WN). smem: TileCfg<>::SMEM bytes.
struct NoWait { __device__ __forceinline__ void operator()() const {} };
struct NoPanel { __device__ __forceinline__ void operator()(int) const {} };

// The weight (B) stages of the prologue are issued before `wait()` (the dependency wait of the A operand), as one
// cp.async group; the A stages follow as one group each. Same data and MMA order either way.
// `panel(kt)` runs (all threads) before the A loads of k-tile kt are issued (K-panel dependency waits).
template <int BM, int BN, int WM, int WN, int STAGES, int Carry = 0, class Wait = NoWait, class Panel = NoPanel>
__device__ __forceinline__ void fp4_gemm_tile(const Fp4Gemm& g, int tm, int tn, uint8_t* smem, const Wait& wait = Wait{},
                                              const Panel& panel = Panel{}) {
    static_assert(WM * WN == 8, "8 warps");
    constexpr int WTM = BM / WM, WTN = BN / WN, MI = WTM / 16, NI = WTN / 8;
    static_assert(MI >= 1 && NI >= 2 && NI % 2 == 0, "warp tile");
    using Cfg = TileCfg<BM, BN, STAGES>;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm0 = (warp / WN) * WTM, wn0 = (warp % WN) * WTN;
    const int m0 = tm * BM, n0 = tn * BN;
    constexpr bool dn=(Carry>=2);   // Carry 2: Down with in-CTA stream-K replay; 3: one range, cross-CTA partials
    const int KT = dn ? 128 : g.K/128, nb4 = dn ? 256 : g.K/64;
    const int lda = dn ? 8192 : g.K/2;
    const uint32_t sbase = s_u32(smem);
    const uint8_t* sfa_g = g.SFA + static_cast<size_t>(m0 >> 7) * nb4 * SFATOM;
    const uint8_t* sfb_g = g.SFB + static_cast<size_t>(n0 >> 7) * nb4 * SFATOM;

    auto load_generic = [&](int slot, int kt, int part) {   // part: 1 = A + SFA, 2 = B + SFB, 3 = both
        const uint32_t sa = sbase + slot * Cfg::STAGE, sb = sa + Cfg::A_BYTES, ssa = sb + Cfg::B_BYTES,
                       ssb = ssa + Cfg::SFA_BYTES;
        if (part & 1)
#pragma unroll
        for (int i = 0; i < (BM * 4 + 255) / 256; ++i) {
            const int id = tid + i * 256;
            if (id < BM * 4) {
                const int r = id >> 2, c = id & 3, gr = m0 + r;
                const bool ok = gr < g.M;
                cpa16(sa + swz(r, c), g.A + (ok ? gr : 0) * lda + kt * BKB + c * 16, ok);
            }
        }
        if (part & 2)
#pragma unroll
        for (int i = 0; i < (BN * 4 + 255) / 256; ++i) {
            const int id = tid + i * 256;
            if (id < BN * 4) {
                const int r = id >> 2, c = id & 3;
                cpa16(sb + swz(r, c), g.B + (n0 + r) * lda + kt * BKB + c * 16, true);
            }
        }
        // scale atoms: smem [atom][k64 s][512]; global atom (row128 block a, k64 g) at ((blk0 + a) * nb4 + g) * 512
        if (part & 1)
            for (int id = tid; id < Cfg::NA * 64; id += 256) {
                const int a = id >> 6, s = (id >> 5) & 1, c = id & 31;
                cpa16(ssa + (a * 2 + s) * SFATOM + c * 16,
                      sfa_g + (static_cast<size_t>(a) * nb4 + kt * 2 + s) * SFATOM + c * 16, true);
            }
        if (part & 2)
            for (int id = tid; id < Cfg::NB * 64; id += 256) {
                const int a = id >> 6, s = (id >> 5) & 1, c = id & 31;
                cpa16(ssb + (a * 2 + s) * SFATOM + c * 16,
                      sfb_g + (static_cast<size_t>(a) * nb4 + kt * 2 + s) * SFATOM + c * 16, true);
            }
    };

    // Specialized 128x64 Down loop. The A row mask and all byte offsets
    // are invariant over 128 K steps. One warp subset issues both scales.
    const int ry=tid>>2, col=(tid&3)*16;
    const auto* x0=g.A + ((m0+ry<g.M) ? (m0+ry)*lda : 0) + col;
    const auto* x1=g.A + ((m0+ry+64<g.M) ? (m0+ry+64)*lda : 0) + col;
    const auto* w0=g.B + (n0+ry)*lda + col;
    const auto* sf=(tid<64?sfa_g:sfb_g)+(tid&63)*16;
    const unsigned initial=sbase+swz(ry,tid&3);
    auto load=[&](int slot,int kt,int part) {
        if constexpr((Carry==2 || Carry==3) && BM==128 && BN==64) {
            int off=slot*Cfg::STAGE;
            cpa16(initial+off+8192,w0+kt*64,true);
            cpa16(initial+off,x0+kt*64,m0+ry<g.M);
            cpa16(initial+off+4096,x1+kt*64,m0+ry+64<g.M);
            if(tid<128) cpa16(sbase+off+12288+tid*16,sf+kt*1024,true);
        } else load_generic(slot,kt,part);
    };
    // stream-K replay (g.sk): the k-ranges of this tile's units, in K order; partials combine as CUTLASS's deterministic
    // fixup does: W = P0; W = W + P_i (middle units); acc = P_last + W (final split). Without g.sk: one range [0, KT).
#if defined(PI05_MEGA_SPECIALIZATION) && PI05_MEGA_SPECIALIZATION == 1
    const int* ske = nullptr;   // SigLIP does not use stream-K replay.
#else
    const int* ske = g.sk ? g.sk + ((m0 >> 7) * g.sk_tn + (n0 >> 7)) * PI05_MEGA_SPLIT_K_STRIDE : nullptr;
#endif
    const int ranges = ske ? ske[0] : 1;
    // Carry keeps the K-stage ring live across the original Stream-K ranges.
    // The host verifies contiguous [0,KT) coverage and 1..4 ranges per tile.
    const int nr = Carry ? 1 : ranges;
    const int first_cut = Carry && ranges>1 ? ske[2] : KT+1;
    const int second_cut = Carry && ranges>2 ? ske[4] : KT+1;
    const int third_cut = Carry && ranges>3 ? ske[6] : KT+1;
    int cut = first_cut;
    float acc[MI][NI][4], wsum[MI][NI][4];
    // per-lane constant smem offsets
    const int a_row0 = wm0 + (lane & 15), a_chk = lane >> 4;
    const int b_row0 = wn0 + (lane & 7) + ((lane >> 4) << 3), b_chk = (lane >> 3) & 1;
    const unsigned ao=swz(a_row0,a_chk),bo=swz(b_row0,b_chk);
    const int arm = BM >= 128 ? 0 : (m0 & 127), arn = BN >= 128 ? 0 : (n0 & 127);
  for (int rr = 0; rr < nr; ++rr) {
    const int kb = Carry == 3 ? g.xk0 : !Carry && ske ? ske[1 + 2 * rr] : 0;
    const int ke = Carry == 3 ? g.xk1 : !Carry && ske ? ske[2 + 2 * rr] : KT, nk = ke - kb;
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int j = 0; j < NI; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;

    if constexpr((Carry==2 || Carry==3) && BM==128 && BN==64) {
#pragma unroll
        for(int i=0;i<STAGES-1;++i) {load(i,kb+i,3); cp_commit();}
    } else {
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s)
        if (s < nk) load(s, kb + s, 2);
    cp_commit();                                    // group: all prologue weight stages
    if (rr == 0) wait();                            // A operand dependencies (CTA barrier inside)
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < nk) { panel(kb + s); load(s, kb + s, 1); }
        cp_commit();                                // one group per prologue A stage
    }
    }
#pragma unroll 4
    for (int it = 0; it < nk; ++it) {
        cp_wait<STAGES - 2>();
        __syncthreads();
        if (it + STAGES - 1 < nk) { panel(kb + it + STAGES - 1); load((it + STAGES - 1) % STAGES, kb + it + STAGES - 1, 3); }
        cp_commit();
        const int slot = it % STAGES;
        const uint32_t sa = sbase + slot * Cfg::STAGE, sb = sa + Cfg::A_BYTES, ssa = sb + Cfg::B_BYTES,
                       ssb = ssa + Cfg::SFA_BYTES;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            uint32_t a[MI][4], b[NI][2], sfa[MI], sfb[NI];
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
                const int r = a_row0 + mi * 16;
                ldsm4(a[mi][0], a[mi][1], a[mi][2], a[mi][3], sa + (ao ^ (s * 32)) + 1024*mi);
                const int ar = arm + wm0 + mi * 16 + (lane & 1) * 8 + (lane >> 2);   // row within the SF atoms
                sfa[mi] = lds32(ssa + ((ar >> 7) * 2 + s) * SFATOM + sf_off(ar & 127));
            }
#pragma unroll
            for (int nj = 0; nj < NI / 2; ++nj) {
                const int r = b_row0 + nj * 16;
                ldsm4(b[2 * nj][0], b[2 * nj][1], b[2 * nj + 1][0], b[2 * nj + 1][1], sb + (bo ^ (s * 32)) + 1024*nj);
            }
#pragma unroll
            for (int j = 0; j < NI; ++j) {
                const int an = arn + wn0 + j * 8 + (lane >> 2);
                sfb[j] = lds32(ssb + ((an >> 7) * 2 + s) * SFATOM + sf_off(an & 127));
            }
#pragma unroll
            for (int mi = 0; mi < MI; ++mi)
#pragma unroll
                for (int j = 0; j < NI; ++j)
                    mma_nvf4(acc[mi][j], a[mi][0], a[mi][1], a[mi][2], a[mi][3], b[j][0], b[j][1], sfa[mi], sfb[j]);
        }
        if constexpr (Carry) {
            if (it+1==cut) {
                // No pending cp.async stage aliases the private partial.
                static_assert(Carry==1 || Cfg::SMEM + BM*BN*sizeof(float) <= 98304);
                const bool first = cut==first_cut;
#pragma unroll
                for (int i=0;i<MI;++i)
#pragma unroll
                    for (int j=0;j<NI;++j) {
                        if constexpr (Carry==1) {
#pragma unroll
                            for (int e=0;e<4;++e)
                                wsum[i][j][e] = first ? acc[i][j][e] : wsum[i][j][e]+acc[i][j][e];
                        } else {
                            float4* partial = reinterpret_cast<float4*>(smem+Cfg::SMEM);
                            const int off = (i*NI+j)*256+tid;
                            const float4 x = make_float4(acc[i][j][0],acc[i][j][1],acc[i][j][2],acc[i][j][3]);
                            if (first) partial[off]=x;
                            else {
                                const float4 y=partial[off];
                                partial[off]=make_float4(y.x+x.x,y.y+x.y,y.z+x.z,y.w+x.w);
                            }
                        }
#pragma unroll
                        for (int e=0;e<4;++e) acc[i][j][e]=0.f;
                    }
                cut=first ? second_cut : third_cut;
            }
        }
    }
    cp_wait<0>();
    __syncthreads();   // smem free for the next range / tile / op
    if constexpr (Carry) {
        if (ranges>1) {
#pragma unroll
            for (int i=0;i<MI;++i)
#pragma unroll
                for (int j=0;j<NI;++j) {
                    if constexpr (Carry==1) {
#pragma unroll
                        for (int e=0;e<4;++e)
                            acc[i][j][e] = acc[i][j][e] + wsum[i][j][e];
                    } else {
                        const float4* partial = reinterpret_cast<const float4*>(smem+Cfg::SMEM);
                        const float4 y=partial[(i*NI+j)*256+tid];
                        acc[i][j][0]+=y.x; acc[i][j][1]+=y.y;
                        acc[i][j][2]+=y.z; acc[i][j][3]+=y.w;
                    }
                }
        }
    } else if (nr > 1) {
#pragma unroll
        for (int i = 0; i < MI; ++i)
#pragma unroll
            for (int j = 0; j < NI; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    if (rr == 0) wsum[i][j][e] = acc[i][j][e];
                    else if (rr < nr - 1) wsum[i][j][e] = wsum[i][j][e] + acc[i][j][e];
                    else acc[i][j][e] = acc[i][j][e] + wsum[i][j][e];
                }
    }
  }

#if defined(PI05_MEGA_SPECIALIZATION) && PI05_MEGA_SPECIALIZATION == 2
    if constexpr (Carry == 3) {
        // Reference deterministic fixup order: W = P0; W = W + P_mid; acc = P_last + W. Range r waits for range r-1's
        // release (bounded), reads W from L2 (.cg), and either stores the running sum and releases r+1 or finishes here.
        float4* const w = g.xws + tid;
        if (g.xr > 0) {
            if (tid == 0) {
                uint32_t spins = 0, v;
                for (;;) {
                    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(g.xflag));
                    if (v >= static_cast<uint32_t>(g.xr)) {
                        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(g.xflag) : "memory");
                        break;
                    }
                    if (++spins > g.xlimit) { atomicAdd(g.xerr, 1u); break; }
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int i = 0; i < MI; ++i)
#pragma unroll
            for (int j = 0; j < NI; ++j) {
                float4* const slot = w + (i * NI + j) * 256;
                const float4 x = make_float4(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3]);
                if (g.xr == 0) {
                    *slot = x;
                } else {
                    float4 y;
                    asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(y.x), "=f"(y.y), "=f"(y.z), "=f"(y.w) : "l"(slot));
                    if (!g.xlast) {
                        *slot = make_float4(y.x + x.x, y.y + x.y, y.z + x.z, y.w + x.w);
                    } else {
                        acc[i][j][0] = x.x + y.x; acc[i][j][1] = x.y + y.y; acc[i][j][2] = x.z + y.z; acc[i][j][3] = x.w + y.w;
                    }
                }
            }
        if (!g.xlast) {
            __syncthreads();
            if (tid == 0) asm volatile("red.release.gpu.global.add.u32 [%0], 1;\n" ::"l"(g.xflag) : "memory");
            return;
        }
    }
#endif
    // ── epilogue ──
    const float alpha = *g.alpha;
    if (g.epi == EPI_BIAS || g.epi == EPI_BIAS_RES) {
        __nv_bfloat16* D = static_cast<__nv_bfloat16*>(g.D);
        constexpr bool vector_store = Carry==2 || (BM==128 && BN==128) || (BM==64 && BN==64);
        constexpr int pitch=BN/2+4;
        const bool res = g.epi == EPI_BIAS_RES && g.C != nullptr;   // beta = 0 without C: CUTLASS loads no source
#pragma unroll
        for (int j = 0; j < NI; ++j) {
            const int c = n0 + wn0 + j * 8 + (lane & 3) * 2;
            const float2 bv = bf2(*reinterpret_cast<const uint32_t*>(g.bias + c));
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int r = m0 + wm0 + mi * 16 + (lane >> 2) + h * 8;
                    if (r >= g.M) continue;
                    float z0 = fmaf(alpha, acc[mi][j][2 * h], bv.x), z1 = fmaf(alpha, acc[mi][j][2 * h + 1], bv.y);
                    const size_t o = static_cast<size_t>(r) * g.N + c;
                    if (res) {
                        const float2 cv = bf2(*reinterpret_cast<const uint32_t*>(g.C + o));
                        z0 = fmaf(g.beta, cv.x, z0);
                        z1 = fmaf(g.beta, cv.y, z1);
                    }
                    uint32_t z=pack_bf2(z0,z1);
                    if constexpr(vector_store) {
                        reinterpret_cast<uint32_t*>(smem)[(r-m0)*pitch+(c-n0)/2]=z;
                    } else *reinterpret_cast<uint32_t*>(D+o)=z;
                }
            }
        }
        if constexpr(vector_store) {
            static_assert(BM*pitch*4<=98304 && BM*BN%2048==0);
            __syncthreads();
#pragma unroll
            for (int idx=0;idx<BM*BN/2048;idx++) {
                int z=idx*256+tid,i=z/(BN/8),j=z%(BN/8);
                if (m0+i<g.M) {
                    auto* dst=D+static_cast<size_t>(m0+i)*g.N+n0+j*8;
                    *reinterpret_cast<uint4*>(dst)=reinterpret_cast<uint4*>(smem)[i*(pitch/4)+j];
                }
            }
        }
    }
#if !defined(PI05_MEGA_SPECIALIZATION) || PI05_MEGA_SPECIALIZATION != 1   // Gemma GeGLU epilogue
    else if (g.epi == EPI_GEGLU_FP4) {
#if defined(PI05_MEGA_FUSED_GEGLU)
        if constexpr ((BM == 128 || BM == 32) && BN == 128 && WM == 2 && WN == 4) {
            if ((m0 & 127) == 0 && (g.N & 127) == 0) {
                gemma_geglu_epilogue<BM>(g, acc, m0, n0, wm0, wn0, lane, smem);
                return;
            }
        }
#endif
        // GeluMulBlockScaleFactor<32> (sm120_gelu_mul_blockscale_visitor.hpp) on interleaved gate|up columns: per pair
        // sm = GELU_taylor(alpha_gate*gate) * (alpha_up*up); one UE4M3 scale per 32 interleaved columns (16 outputs);
        // written straight to the compact layout [M, N/2] (the values fold + even-column compaction produce).
      if constexpr (NI % 4 == 0) {   // 4 n8 tiles per 32-column scale block (other tile shapes never take this epilogue)
        const float ag = alpha, au = *g.alpha2, nc = *g.nc;
        const float ncsd = nc * cutlass::reciprocal_approximate_ftz<float>{}(6.0f);
        cutlass::epilogue::thread::GELU_taylor<float> gelu;
        cutlass::NumericConverter<cutlass::float_ue4m3_t, float> to_sf;
        cutlass::NumericConverter<float, cutlass::float_ue4m3_t> from_sf;
        uint8_t* D = static_cast<uint8_t*>(g.D);
        const int ldc = g.N / 4, nb4o = (g.N / 32 + 3) / 4, q = lane & 3;
#pragma unroll
        for (int j0 = 0; j0 < NI; j0 += 4) {
            const int cb = n0 + wn0 + j0 * 8;           // 32-column interleaved block start
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int r = m0 + wm0 + mi * 16 + (lane >> 2) + h * 8;
                    float v[4];
#pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        const float gg = ag * acc[mi][j0 + t][2 * h], uu = au * acc[mi][j0 + t][2 * h + 1];
                        v[t] = gelu(gg) * uu;
                    }
                    cutlass::maximum_absolute_value_reduction<float, true> amax_op;
                    float amax = 0.f;
#pragma unroll
                    for (int t = 0; t < 4; ++t) amax = amax_op(amax, v[t]);
                    amax = amax_op(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                    amax = amax_op(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                    const cutlass::float_ue4m3_t sq = to_sf(amax * ncsd);
                    float as = nc * cutlass::reciprocal_approximate_ftz<float>{}(from_sf(sq));
                    as = cutlass::minimum_with_nan_propagation<float>{}(as, FLT_MAX);
#pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        const uint32_t nib = e2m1x4(v[t] * as, 0.f, 0.f, 0.f) & 0xFu;
                        const uint32_t hi = __shfl_xor_sync(0xffffffffu, nib, 1);
                        if (r < g.M && (q & 1) == 0)
                            D[static_cast<size_t>(r) * ldc + (cb / 2 + 4 * t + q) / 2] = static_cast<uint8_t>(nib | (hi << 4));
                    }
                    if (r < g.M && q == 0) {
                        const int blk = cb / 32;
                        g.SFD[(static_cast<size_t>(r >> 7) * nb4o + (blk >> 2)) * 512 + (r & 31) * 16 + ((r >> 5) & 3) * 4 +
                              (blk & 3)] = sq.storage;
                    }
                }
            }
        }
      }
    }
#endif
#if !defined(PI05_MEGA_SPECIALIZATION) || PI05_MEGA_SPECIALIZATION != 2   // SigLIP GELU epilogue
    else {   // EPI_BIAS_GELU_FP4: z = GELU_taylor(alpha*acc + bias), 16-column UE4M3 block scales (CUTLASS SM120 visitor)
        if constexpr(BM==128 && BN==128 && WM==2 && WN==4) {
            if(g.M==512 && g.N==4352) {
                ge_vis_epi<true>(g,acc,m0,n0,wm0,wn0,smem);
                return;
            }
        }
        const float nc = *g.nc;
        const float ncsd = nc * cutlass::reciprocal_approximate_ftz<float>{}(6.0f);
        cutlass::epilogue::thread::GELU_taylor<float> gelu;
        cutlass::NumericConverter<cutlass::float_ue4m3_t, float> to_sf;
        cutlass::NumericConverter<float, cutlass::float_ue4m3_t> from_sf;
        uint8_t* D = static_cast<uint8_t*>(g.D);
        const int nb4o = g.N / 64;
#pragma unroll
        for (int j = 0; j < NI; j += 2) {
            const int cb = n0 + wn0 + j * 8;                // 16-column block start
            const int c = cb + (lane & 3) * 2;
            const float2 b0 = bf2(*reinterpret_cast<const uint32_t*>(g.bias + c));
            const float2 b1 = bf2(*reinterpret_cast<const uint32_t*>(g.bias + c + 8));
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int r = m0 + wm0 + mi * 16 + (lane >> 2) + h * 8;
                    float z[4] = {gelu(fmaf(alpha, acc[mi][j][2 * h], b0.x)), gelu(fmaf(alpha, acc[mi][j][2 * h + 1], b0.y)),
                                  gelu(fmaf(alpha, acc[mi][j + 1][2 * h], b1.x)), gelu(fmaf(alpha, acc[mi][j + 1][2 * h + 1], b1.y))};
                    cutlass::maximum_absolute_value_reduction<float, true> amax_op;
                    float amax = 0.f;
#pragma unroll
                    for (int q = 0; q < 4; ++q) amax = amax_op(amax, z[q]);
                    amax = amax_op(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                    amax = amax_op(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                    const float pvscale = amax * ncsd;
                    const cutlass::float_ue4m3_t q = to_sf(pvscale);
                    const float rcp = cutlass::reciprocal_approximate_ftz<float>{}(from_sf(q));
                    float as = nc * rcp;
                    as = cutlass::minimum_with_nan_propagation<float>{}(as, FLT_MAX);
                    if (r < g.M) {
                        const uint16_t lo = e2m1x4(z[0] * as, z[1] * as, 0.f, 0.f) & 0xFF;
                        const uint16_t hi = e2m1x4(z[2] * as, z[3] * as, 0.f, 0.f) & 0xFF;
                        uint8_t* drow = D + static_cast<size_t>(r) * (g.N / 2);
                        drow[c / 2] = static_cast<uint8_t>(lo);
                        drow[(c + 8) / 2] = static_cast<uint8_t>(hi);
                        if ((lane & 3) == 0) {
                            const int blk = cb / 16;
                            g.SFD[(static_cast<size_t>(r >> 7) * nb4o + (blk >> 2)) * 512 + (r & 31) * 16 +
                                  ((r >> 5) & 3) * 4 + (blk & 3)] = q.storage;
                        }
                    }
                }
            }
        }
    }
#endif
}

}  // namespace pi05_mega_tiles
