// SPDX-License-Identifier: Apache-2.0
//
// Certified argmax of a BF16 LM head (frt_hy_cert_argmax): for R <= 16 rows x (BF16) the greedy token
//   argmax_j bf16(l_j) over the allowed ids j (ties to the lowest id, -0 == +0, NaN above all),
//   l = the FP32 output of frt_hy_rows_gemm on the BF16 head (rows_gemm_kernel<BF16, NT, 4>),
// without streaming the whole head. A per-row int8 copy q_j (scale sc_j, r_j = |w_j - sc_j q_j|_2) gives coarse
// scores s_j = sc_j (x16 . q_j) on FP16 tensor cores (x16 = x in FP16, dx = |x - x16|_2) with the bound
//   |l_j - s_j| <= |x| (r_j + g_ref |w_j|) + (dx + g_c (|x| + dx)) |sc_j q_j| + 2^-22 |s_j|
// (Cauchy-Schwarz on the quantization terms; g_ref, g_c bound the FP32 accumulations of the reference and of this
// kernel: 2^-17 of the magnitude sum per 16-product mma step, 128 steps per warp). Bounds are evaluated with
// upward / downward rounding. With M = max_j (s_j - e_j), a row whose upper bound is below M - 2^-6 |M| cannot
// reach the winner's BF16 value (two BF16 units of margin), so every other allowed row is a candidate; candidates
// get their exact value from the BF16 head with the reference arithmetic (same lanes, chunk ranges, mma order and
// warp-order merge, then the segment scale) and a (value, -id) maximum picks the token.
//
// One call = four kernels (PDL chain): prep (x16, |x|, dx) -> coarse (bounds; max lower bound per row) -> select
// (candidate list) -> exact (values + argmax; the last block writes the tokens and resets the round state).
// The allowed ids are 0..n_text-1 and extra_id; the coarse copy holds them in that order (row n_text = extra_id).
#include <cuda_fp16.h>

#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/hybrid_sm120.h"
#include "hybrid_sm120/launch.cuh"

namespace frt_hybrid {
namespace {

constexpr int kWarps = 8;
constexpr int kThreads = kWarps * 32;
constexpr int kTpb = 4;                  // tiles per block (the reference head's rows_gemm shape)
constexpr int kKsplit = kWarps / kTpb;   // chunk ranges per tile
constexpr float kGc = 0x1p-9f;           // coarse accumulation bound (>= 128 steps x 2^-17, see above)
constexpr unsigned int kOrdNegInf = 0x007FFFFFu;

struct CertState {           // zero except m[], mb[] = kOrdNegInf between rounds
  unsigned int m[16];        // ordered max lower bound per row (first coarse stage)
  unsigned int mb[16];       // two-stage: the int8 stage's
  int bad;                   // a bound was not finite: every allowed row is a candidate
  int count;                 // candidates of the round (exact stage)
  int done;                  // exact blocks finished
  int last_count;            // candidates of the previous round (diagnostics)
  int count_a;               // two-stage: rows the int4 stage keeps
  int last_count_a;
  unsigned long long key[16];
};

__device__ __forceinline__ unsigned int ord_f32(float f) {
  const unsigned int b = __float_as_uint(f);
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
__device__ __forceinline__ float unord_f32(unsigned int u) {
  return __uint_as_float((u & 0x80000000u) ? (u & 0x7FFFFFFFu) : ~u);
}

__device__ __forceinline__ void mma_f16_16816(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// two int8 (biased by 128: byte ^ 0x80) -> f16x2, exactly: 0x64XX = 1024 + XX, minus 1152
__device__ __forceinline__ uint32_t u8x2_to_f16x2(uint32_t biased, uint32_t sel) {
  const uint32_t h = prmt(biased, 0x64646464u, sel);
  __half2 v = *reinterpret_cast<const __half2*>(&h);
  const __half2 k = __halves2half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480));
  v = __hsub2(v, k);
  return *reinterpret_cast<uint32_t*>(&v);
}

// ------------------------------------------------------------------------------------------------ prep
__global__ void __launch_bounds__(kThreads) cert_prep_kernel(const __nv_bfloat16* __restrict__ x, int ldx, int K,
                                                             __half* __restrict__ x16, float* __restrict__ nrm) {
  pdl_wait();
  const int r = blockIdx.x;
  const __nv_bfloat16* xr = x + (size_t)r * ldx;
  float ss = 0.f, dd = 0.f;
  int bad = 0;
  for (int k = threadIdx.x * 2; k < K; k += kThreads * 2) {
    const __nv_bfloat162 v = *reinterpret_cast<const __nv_bfloat162*>(xr + k);
    const float a = __low2float(v), b = __high2float(v);
    const __half2 h = __floats2half2_rn(a, b);
    *reinterpret_cast<__half2*>(x16 + (size_t)r * K + k) = h;
    const float ha = __low2float(h), hb = __high2float(h);
    if (!isfinite(ha) || !isfinite(hb)) bad = 1;
    ss = __fmaf_ru(a, a, __fmaf_ru(b, b, ss));
    const float da = a - ha, db = b - hb;  // exact
    dd = __fmaf_ru(da, da, __fmaf_ru(db, db, dd));
  }
  __shared__ float s_ss[kWarps], s_dd[kWarps];
  __shared__ int s_bad;
  if (threadIdx.x == 0) s_bad = 0;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    ss = __fadd_ru(ss, __shfl_xor_sync(0xffffffffu, ss, o));
    dd = __fadd_ru(dd, __shfl_xor_sync(0xffffffffu, dd, o));
  }
  __syncthreads();
  if (bad) s_bad = 1;
  if ((threadIdx.x & 31) == 0) { s_ss[threadIdx.x >> 5] = ss; s_dd[threadIdx.x >> 5] = dd; }
  __syncthreads();
  if (threadIdx.x == 0) {
    float a = 0.f, b = 0.f;
    for (int w = 0; w < kWarps; ++w) { a = __fadd_ru(a, s_ss[w]); b = __fadd_ru(b, s_dd[w]); }
    nrm[r] = __fsqrt_ru(a);
    nrm[16 + r] = __fsqrt_ru(b);
    nrm[32 + r] = (s_bad || !isfinite(a)) ? 1.f : 0.f;
  }
}

// ------------------------------------------------------------------------------------------------ coarse
struct CoarseP {
  const uint8_t* q;      // int8 [ncp][K] (int4 stage: packed nibbles [ncp][K / 2])
  const float4* cst;     // [ncp]: sc, A = r + g_ref |w|, B = |sc q|, 0
  const __half* x16;     // [16][K]
  const float* nrm;      // |x| [16], dx [16], bad [16]
  int R, K, nc, ncp;
  __half* ub;            // [16][ncp] upper bounds, rounded up (gather: by list position)
  CertState* st;
  unsigned int* m;       // max lower bounds this stage feeds
  const __half* s4;      // int4 stage: FP16 block scales [ncp][K / 16]
  const int* list;       // gather: coarse rows to bound (count *n_list)
  const int* n_list;
};

// bounds of one 16-row tile's outputs from the merged partial sums (both coarse stages)
template <int NT>
__device__ __forceinline__ void coarse_epilogue(const CoarseP& p, float (*red)[NT * 4 * 32], unsigned int* smax,
                                                int tile0, bool gather, int n_list, bool& bad) {
  for (int idx = threadIdx.x; idx < kTpb * NT * 128; idx += kThreads) {
    const int t = idx / (NT * 128), rest = idx % (NT * 128);
    float v = 0.f;
#pragma unroll
    for (int k = 0; k < kKsplit; ++k) v += red[k * kTpb + t][rest];
    const int n = rest / 128, e = (rest / 32) & 3, ln = rest & 31;
    const int pos = (tile0 + t) * 16 + (ln >> 2) + (e >= 2 ? 8 : 0);
    const int tk = n * 8 + 2 * (ln & 3) + (e & 1);
    if (tk >= p.R) continue;
    const bool valid = gather ? pos < n_list : pos < p.nc;
    if (gather && !valid) continue;
    const int row = gather ? p.list[pos] : pos;
    float hi = -INFINITY;
    if (valid) {
      const float4 cs = p.cst[row];
      const float s = v * cs.x;
      const float nx = p.nrm[tk], dx = p.nrm[16 + tk];
      const float err = __fmaf_ru(nx, cs.y, __fmaf_ru(__fmaf_ru(kGc, __fadd_ru(nx, dx), dx), cs.z,
                                                      __fmul_ru(fabsf(s), 0x1p-22f)));
      const float lo = __fsub_rd(s, err);
      hi = __fadd_ru(s, err);
      if (!isfinite(lo) || !isfinite(hi)) bad = true;
      else atomicMax(&smax[tk], ord_f32(lo));
    }
    p.ub[(size_t)tk * p.ncp + pos] = __float2half_ru(hi);
  }
}

template <int NT>
__global__ void __launch_bounds__(kThreads) cert_coarse_kernel(const __grid_constant__ CoarseP p) {
  __shared__ float red[kWarps][NT * 4 * 32];
  __shared__ unsigned int smax[16];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, l = lane & 3;
  const int tile = blockIdx.x * kTpb + warp % kTpb;  // ncp is a multiple of 16 * kTpb
  const int ks = warp / kTpb;
  const int per = p.K / 128 / kKsplit;
  const int c0 = ks * per;
  const int r0 = tile * 16 + g;
  const uint8_t* pa = p.q + (size_t)r0 * p.K + (size_t)c0 * 128 + 32 * l;
  const uint8_t* pb = pa + 8 * (size_t)p.K;
  if (threadIdx.x < 16) smax[threadIdx.x] = 0u;
  uint4 wa[2], wb[2];
  wa[0] = ldg_stream(pa); wa[1] = ldg_stream(pa + 16);
  wb[0] = ldg_stream(pb); wb[1] = ldg_stream(pb + 16);
  pdl_wait();
  const __half* xr[NT];
#pragma unroll
  for (int n = 0; n < NT; ++n) xr[n] = p.x16 + (size_t)min(n * 8 + g, p.R - 1) * p.K + (size_t)c0 * 128 + 32 * l;
  float c[NT][4];
#pragma unroll
  for (int n = 0; n < NT; ++n) c[n][0] = c[n][1] = c[n][2] = c[n][3] = 0.f;
  for (int cc = 0; cc < per; ++cc) {
    uint4 xv[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int j = 0; j < 4; ++j) xv[n][j] = __ldg(reinterpret_cast<const uint4*>(xr[n] + (size_t)cc * 128 + 8 * j));
    uint4 na[2], nb[2];
    if (cc + 1 < per) {
      const size_t o = (size_t)(cc + 1) * 128;
      na[0] = ldg_stream(pa + o); na[1] = ldg_stream(pa + o + 16);
      nb[0] = ldg_stream(pb + o); nb[1] = ldg_stream(pb + o + 16);
    }
    const uint32_t* A = reinterpret_cast<const uint32_t*>(wa);
    const uint32_t* B = reinterpret_cast<const uint32_t*>(wb);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      uint32_t a[2][4];
#pragma unroll
      for (int t = 0; t < 2; ++t) {
        const uint32_t qa = A[2 * j + t] ^ 0x80808080u, qb = B[2 * j + t] ^ 0x80808080u;
        a[t][0] = u8x2_to_f16x2(qa, 0x4140u); a[t][1] = u8x2_to_f16x2(qb, 0x4140u);
        a[t][2] = u8x2_to_f16x2(qa, 0x4342u); a[t][3] = u8x2_to_f16x2(qb, 0x4342u);
      }
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        mma_f16_16816(c[n], a[0], xv[n][j].x, xv[n][j].y);
        mma_f16_16816(c[n], a[1], xv[n][j].z, xv[n][j].w);
      }
    }
    wa[0] = na[0]; wa[1] = na[1]; wb[0] = nb[0]; wb[1] = nb[1];
  }
#pragma unroll
  for (int n = 0; n < NT; ++n)
#pragma unroll
    for (int e = 0; e < 4; ++e) red[warp][(n * 4 + e) * 32 + lane] = c[n][e];
  __syncthreads();
  bool bad = false;
  coarse_epilogue<NT>(p, red, smax, blockIdx.x * kTpb, false, 0, bad);
  if (bad) p.st->bad = 1;
  __syncthreads();
  if (threadIdx.x < p.R && smax[threadIdx.x]) atomicMax(&p.m[threadIdx.x], smax[threadIdx.x]);
}

// int8 stage on the rows of a list (two-stage form): the arithmetic of cert_coarse_kernel per tile, rows gathered;
// persistent blocks over groups of kTpb tiles (the list length is on the device)
template <int NT>
__global__ void __launch_bounds__(kThreads) cert_coarse_g_kernel(const __grid_constant__ CoarseP p) {
  __shared__ float red[kWarps][NT * 4 * 32];
  __shared__ unsigned int smax[16];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, l = lane & 3;
  const int ks = warp / kTpb;
  const int per = p.K / 128 / kKsplit;
  const int c0 = ks * per;
  if (threadIdx.x < 16) smax[threadIdx.x] = 0u;
  pdl_wait();
  const int n_list = *p.n_list;
  const int groups = (n_list + 16 * kTpb - 1) / (16 * kTpb);
  bool bad = false;
  const __half* xr[NT];
#pragma unroll
  for (int n = 0; n < NT; ++n) xr[n] = p.x16 + (size_t)min(n * 8 + g, p.R - 1) * p.K + (size_t)c0 * 128 + 32 * l;
  for (int grp = blockIdx.x; grp < groups; grp += gridDim.x) {
    const int ia = (grp * kTpb + warp % kTpb) * 16 + g;
    const int ra = p.list[min(ia, n_list - 1)], rb = p.list[min(ia + 8, n_list - 1)];
    const uint8_t* pa = p.q + (size_t)ra * p.K + (size_t)c0 * 128 + 32 * l;
    const uint8_t* pb = p.q + (size_t)rb * p.K + (size_t)c0 * 128 + 32 * l;
    uint4 wa[2], wb[2];
    wa[0] = ldg_stream(pa); wa[1] = ldg_stream(pa + 16);
    wb[0] = ldg_stream(pb); wb[1] = ldg_stream(pb + 16);
    float c[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n) c[n][0] = c[n][1] = c[n][2] = c[n][3] = 0.f;
    for (int cc = 0; cc < per; ++cc) {
      uint4 xv[NT][4];
#pragma unroll
      for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int j = 0; j < 4; ++j) xv[n][j] = __ldg(reinterpret_cast<const uint4*>(xr[n] + (size_t)cc * 128 + 8 * j));
      uint4 na[2], nb[2];
      if (cc + 1 < per) {
        const size_t o = (size_t)(cc + 1) * 128;
        na[0] = ldg_stream(pa + o); na[1] = ldg_stream(pa + o + 16);
        nb[0] = ldg_stream(pb + o); nb[1] = ldg_stream(pb + o + 16);
      }
      const uint32_t* A = reinterpret_cast<const uint32_t*>(wa);
      const uint32_t* B = reinterpret_cast<const uint32_t*>(wb);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint32_t a[2][4];
#pragma unroll
        for (int t = 0; t < 2; ++t) {
          const uint32_t qa = A[2 * j + t] ^ 0x80808080u, qb = B[2 * j + t] ^ 0x80808080u;
          a[t][0] = u8x2_to_f16x2(qa, 0x4140u); a[t][1] = u8x2_to_f16x2(qb, 0x4140u);
          a[t][2] = u8x2_to_f16x2(qa, 0x4342u); a[t][3] = u8x2_to_f16x2(qb, 0x4342u);
        }
#pragma unroll
        for (int n = 0; n < NT; ++n) {
          mma_f16_16816(c[n], a[0], xv[n][j].x, xv[n][j].y);
          mma_f16_16816(c[n], a[1], xv[n][j].z, xv[n][j].w);
        }
      }
      wa[0] = na[0]; wa[1] = na[1]; wb[0] = nb[0]; wb[1] = nb[1];
    }
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int e = 0; e < 4; ++e) red[warp][(n * 4 + e) * 32 + lane] = c[n][e];
    __syncthreads();
    coarse_epilogue<NT>(p, red, smax, grp * kTpb, true, n_list, bad);
    __syncthreads();
  }
  if (bad) p.st->bad = 1;
  if (threadIdx.x < p.R && smax[threadIdx.x]) atomicMax(&p.m[threadIdx.x], smax[threadIdx.x]);
}

// int4 stage (two-stage form): nibbles q + 8 of 16-element blocks with FP16 block scales s (8 significant bits, so
// q s is exact in FP16): a lane's 32 bytes of a 256-element chunk are its 64 elements, a 32-bit word holding 8
// (bits: e0 0, e2 4, e4 8, e6 12, e1 16, e3 20, e5 24, e7 28); k-step t takes elements 4t .. 4t + 3; the x16 values
// are read at the same elements. Row scale 1 (cst.x = 1).
__device__ __forceinline__ uint32_t u4x2_to_f16x2(uint32_t w, int shift, uint32_t scale2) {
  const uint32_t h = ((w >> shift) & 0x000F000Fu) | 0x64006400u;   // 1024 + nibble
  __half2 v = *reinterpret_cast<const __half2*>(&h);
  const __half2 k = __halves2half2(__ushort_as_half(0x6408), __ushort_as_half(0x6408));   // 1032
  v = __hmul2(__hsub2(v, k), *reinterpret_cast<const __half2*>(&scale2));
  return *reinterpret_cast<uint32_t*>(&v);
}

template <int NT>
__global__ void __launch_bounds__(kThreads) cert_coarse4_kernel(const __grid_constant__ CoarseP p) {
  __shared__ float red[kWarps][NT * 4 * 32];
  __shared__ unsigned int smax[16];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, l = lane & 3;
  const int tile = blockIdx.x * kTpb + warp % kTpb;
  const int ks = warp / kTpb;
  const int per = p.K / 256 / kKsplit;   // 256-element chunks per warp
  const int c0 = ks * per;
  const int r0 = tile * 16 + g;
  const uint8_t* pa = p.q + (size_t)r0 * (p.K / 2) + (size_t)c0 * 128 + 32 * l;
  const uint8_t* pb = pa + 8 * (size_t)(p.K / 2);
  const __half* sa = p.s4 + (size_t)r0 * (p.K / 16) + (size_t)c0 * 16 + 4 * l;
  const __half* sb = sa + 8 * (size_t)(p.K / 16);
  if (threadIdx.x < 16) smax[threadIdx.x] = 0u;
  uint4 wa[2], wb[2];
  uint2 xa, xb;
  wa[0] = ldg_stream(pa); wa[1] = ldg_stream(pa + 16);
  wb[0] = ldg_stream(pb); wb[1] = ldg_stream(pb + 16);
  xa = __ldg(reinterpret_cast<const uint2*>(sa));
  xb = __ldg(reinterpret_cast<const uint2*>(sb));
  pdl_wait();
  const __half* xr[NT];
#pragma unroll
  for (int n = 0; n < NT; ++n) xr[n] = p.x16 + (size_t)min(n * 8 + g, p.R - 1) * p.K + (size_t)c0 * 256 + 64 * l;
  float c[NT][4];
#pragma unroll
  for (int n = 0; n < NT; ++n) c[n][0] = c[n][1] = c[n][2] = c[n][3] = 0.f;
  for (int cc = 0; cc < per; ++cc) {
    uint4 na[2], nb[2];
    uint2 nxa = xa, nxb = xb;
    if (cc + 1 < per) {
      const size_t o = (size_t)(cc + 1) * 128;
      na[0] = ldg_stream(pa + o); na[1] = ldg_stream(pa + o + 16);
      nb[0] = ldg_stream(pb + o); nb[1] = ldg_stream(pb + o + 16);
      nxa = __ldg(reinterpret_cast<const uint2*>(sa + (size_t)(cc + 1) * 16));
      nxb = __ldg(reinterpret_cast<const uint2*>(sb + (size_t)(cc + 1) * 16));
    }
    const uint32_t* A = reinterpret_cast<const uint32_t*>(wa);
    const uint32_t* B = reinterpret_cast<const uint32_t*>(wb);
    const uint32_t sca[4] = {xa.x & 0xFFFFu, xa.x >> 16, xa.y & 0xFFFFu, xa.y >> 16};
    const uint32_t scb[4] = {xb.x & 0xFFFFu, xb.x >> 16, xb.y & 0xFFFFu, xb.y >> 16};
#pragma unroll
    for (int j = 0; j < 8; ++j) {          // word j: elements 8j .. 8j + 7 = k-steps 2j, 2j + 1 (block j / 2)
      const uint32_t s2a = sca[j >> 1] * 0x10001u, s2b = scb[j >> 1] * 0x10001u;
      uint32_t a0[4], a1[4];
      a0[0] = u4x2_to_f16x2(A[j], 0, s2a); a0[1] = u4x2_to_f16x2(B[j], 0, s2b);
      a0[2] = u4x2_to_f16x2(A[j], 4, s2a); a0[3] = u4x2_to_f16x2(B[j], 4, s2b);
      a1[0] = u4x2_to_f16x2(A[j], 8, s2a); a1[1] = u4x2_to_f16x2(B[j], 8, s2b);
      a1[2] = u4x2_to_f16x2(A[j], 12, s2a); a1[3] = u4x2_to_f16x2(B[j], 12, s2b);
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xr[n] + (size_t)cc * 256 + 8 * j));
        mma_f16_16816(c[n], a0, xv.x, xv.y);
        mma_f16_16816(c[n], a1, xv.z, xv.w);
      }
    }
    wa[0] = na[0]; wa[1] = na[1]; wb[0] = nb[0]; wb[1] = nb[1];
    xa = nxa; xb = nxb;
  }
#pragma unroll
  for (int n = 0; n < NT; ++n)
#pragma unroll
    for (int e = 0; e < 4; ++e) red[warp][(n * 4 + e) * 32 + lane] = c[n][e];
  __syncthreads();
  bool bad = false;
  coarse_epilogue<NT>(p, red, smax, blockIdx.x * kTpb, false, 0, bad);
  if (bad) p.st->bad = 1;
  __syncthreads();
  if (threadIdx.x < p.R && smax[threadIdx.x]) atomicMax(&p.m[threadIdx.x], smax[threadIdx.x]);
}

// ------------------------------------------------------------------------------------------------ select
// Over coarse rows c < nc (src == null) or the positions of a previous list (src, *n_src): a candidate when some
// row's upper bound ub[i][pos] reaches T_i = M_i - 2^-6 |M_i|, M_i = max of the lower bounds of m (and mb).
// Emits coarse indices (ids == 0) or token ids (ids == 1: c < n_text ? c : extra_id).
struct SelectP {
  const __half* ub;
  const float* nrm;
  int R, nc, ncp, n_text, extra_id;
  const int* src;
  const int* n_src;
  const unsigned int* m;
  const unsigned int* mb;
  CertState* st;
  int* list;
  int* count;
  int ids;
};

__global__ void __launch_bounds__(256) cert_select_kernel(const __grid_constant__ SelectP p) {
  __shared__ float T[16];
  __shared__ int s_bad;
  pdl_wait();
  if (threadIdx.x == 0) {
    int b = p.st->bad;
    for (int i = 0; i < p.R; ++i) b |= p.nrm[32 + i] != 0.f;
    s_bad = b;
  }
  if (threadIdx.x < p.R) {
    float M = unord_f32(p.m[threadIdx.x]);
    if (p.mb) M = fmaxf(M, unord_f32(p.mb[threadIdx.x]));
    T[threadIdx.x] = __fsub_rd(M, __fmaf_ru(fabsf(M), 0x1p-6f, 1e-30f));
  }
  __syncthreads();
  const int n = p.src ? *p.n_src : p.nc;
  const int pos = blockIdx.x * 256 + threadIdx.x;
  bool cand = false;
  int c = 0;
  if (pos < n) {
    c = p.src ? p.src[pos] : pos;
    if (s_bad) {
      cand = true;
    } else {
      for (int i = 0; i < p.R; ++i) cand |= __half2float(p.ub[(size_t)i * p.ncp + pos]) >= T[i];
    }
  }
  const unsigned int bal = __ballot_sync(0xffffffffu, cand);
  if (bal) {
    const int lane = threadIdx.x & 31;
    int base = 0;
    if (lane == 0) base = atomicAdd(p.count, __popc(bal));
    base = __shfl_sync(0xffffffffu, base, 0);
    if (cand) p.list[base + __popc(bal & ((1u << lane) - 1u))] = p.ids ? (c < p.n_text ? c : p.extra_id) : c;
  }
}

// ------------------------------------------------------------------------------------------------ exact
struct ExactP {
  const uint8_t* w;          // BF16 head [V][K]
  const __nv_bfloat16* x;
  int ldx, R, K;
  float scale;               // the head's segment scale (store_out multiplies by it)
  const int* list;
  CertState* st;
  int64_t* am;
};

// rows_gemm_kernel<BF16, NT, 4>'s accumulation for the candidate rows of the list, then bf16 + (value, -id) max
template <int NT>
__global__ void __launch_bounds__(kThreads) cert_exact_kernel(const __grid_constant__ ExactP p) {
  __shared__ float red[kWarps][NT * 4 * 32];
  __shared__ unsigned long long skey[16];
  __shared__ int s_last;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, l = lane & 3;
  if (threadIdx.x < 16) skey[threadIdx.x] = 0ull;
  pdl_wait();
  const int count = *reinterpret_cast<volatile int*>(&p.st->count);
  const size_t rowbytes = (size_t)p.K * 2;
  const int chunks = (int)(rowbytes / 128);
  const int per = chunks / kKsplit, extra = chunks % kKsplit;
  const int t = warp % kTpb, ks = warp / kTpb;
  const int c0 = ks * per + min(ks, extra), nc = per + (ks < extra ? 1 : 0);
  const int groups = (count + 16 * kTpb - 1) / (16 * kTpb);
  for (int grp = blockIdx.x; grp < groups; grp += gridDim.x) {
    const int ia = (grp * kTpb + t) * 16 + g;
    const int ra = p.list[min(ia, count - 1)], rb = p.list[min(ia + 8, count - 1)];
    const uint8_t* pa = p.w + (size_t)ra * rowbytes + (size_t)c0 * 128 + 32 * l;
    const uint8_t* pb = p.w + (size_t)rb * rowbytes + (size_t)c0 * 128 + 32 * l;
    uint4 wa[2], wb[2];
    if (nc > 0) { wa[0] = ldg_stream(pa); wa[1] = ldg_stream(pa + 16); wb[0] = ldg_stream(pb); wb[1] = ldg_stream(pb + 16); }
    const __nv_bfloat16* xr[NT];
#pragma unroll
    for (int n = 0; n < NT; ++n) xr[n] = p.x + (size_t)min(n * 8 + g, p.R - 1) * p.ldx + (size_t)c0 * 64 + 16 * l;
    float c[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n) c[n][0] = c[n][1] = c[n][2] = c[n][3] = 0.f;
    for (int cc = 0; cc < nc; ++cc) {
      uint4 xv[NT][2];
#pragma unroll
      for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int j = 0; j < 2; ++j) xv[n][j] = __ldg(reinterpret_cast<const uint4*>(xr[n] + (size_t)cc * 64 + 8 * j));
      uint4 na[2], nb[2];
      if (cc + 1 < nc) {
        const size_t o = (size_t)(cc + 1) * 128;
        na[0] = ldg_stream(pa + o); na[1] = ldg_stream(pa + o + 16);
        nb[0] = ldg_stream(pb + o); nb[1] = ldg_stream(pb + o + 16);
      }
      const uint32_t* A = reinterpret_cast<const uint32_t*>(wa);
      const uint32_t* B = reinterpret_cast<const uint32_t*>(wb);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        uint32_t a[2][4];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          a[u][0] = A[4 * j + 2 * u]; a[u][1] = B[4 * j + 2 * u];
          a[u][2] = A[4 * j + 2 * u + 1]; a[u][3] = B[4 * j + 2 * u + 1];
        }
#pragma unroll
        for (int n = 0; n < NT; ++n) {
          mma_bf16_16816(c[n], a[0], xv[n][j].x, xv[n][j].y);
          mma_bf16_16816(c[n], a[1], xv[n][j].z, xv[n][j].w);
        }
      }
      wa[0] = na[0]; wa[1] = na[1]; wb[0] = nb[0]; wb[1] = nb[1];
    }
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int e = 0; e < 4; ++e) red[warp][(n * 4 + e) * 32 + lane] = c[n][e];
    __syncthreads();
    for (int idx = threadIdx.x; idx < kTpb * NT * 128; idx += kThreads) {
      const int tt = idx / (NT * 128), rest = idx % (NT * 128);
      float v = 0.f;
#pragma unroll
      for (int k = 0; k < kKsplit; ++k) v += red[k * kTpb + tt][rest];
      const int n = rest / 128, e = (rest / 32) & 3, ln = rest & 31;
      const int li = (grp * kTpb + tt) * 16 + (ln >> 2) + (e >= 2 ? 8 : 0);
      const int tk = n * 8 + 2 * (ln & 3) + (e & 1);
      if (li >= count || tk >= p.R) continue;
      v *= p.scale;
      uint32_t b = __bfloat16_as_ushort(__float2bfloat16_rn(v));
      if ((b & 0x7FFFu) == 0) b = 0;                                   // -0 == +0
      if ((b & 0x7F80u) == 0x7F80u && (b & 0x7Fu)) b = 0x7FC0u;       // NaN: above everything
      const uint32_t o16 = (b & 0x8000u) ? (~b & 0xFFFFu) : (b | 0x8000u);
      const uint32_t id = (uint32_t)p.list[li];
      atomicMax(&skey[tk], ((unsigned long long)o16 << 32) | (0xFFFFFFFFu - id));
    }
    __syncthreads();
  }
  if (threadIdx.x < p.R && skey[threadIdx.x]) atomicMax(&p.st->key[threadIdx.x], skey[threadIdx.x]);
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) s_last = atomicAdd(&p.st->done, 1) == (int)gridDim.x - 1;
  __syncthreads();
  if (!s_last) return;
  __threadfence();
  if (threadIdx.x < 16) {
    const int i = threadIdx.x;
    volatile unsigned long long* kp = &p.st->key[i];
    if (i < p.R) p.am[i] = (int64_t)(0xFFFFFFFFu - (uint32_t)(*kp & 0xFFFFFFFFull));
    *kp = 0ull;
    p.st->m[i] = kOrdNegInf;
    p.st->mb[i] = kOrdNegInf;
  }
  if (threadIdx.x == 0) {
    p.st->last_count = count;
    p.st->last_count_a = p.st->count_a;
    p.st->count_a = 0;
    p.st->bad = 0;
    p.st->count = 0;
    p.st->done = 0;
  }
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

extern "C" int frt_hy_cert_state_ints(void) { return (int)(sizeof(CertState) / 4); }

extern "C" int frt_hy_cert_argmax(const frt_hy_cert_head* h, const void* x, int ldx, int R, int64_t* am,
                                  cudaStream_t s, int pdl) {
  if (R < 1 || R > 16 || h->K % 512 || ldx % 8 || h->ncp % (16 * kTpb) || h->nc > h->ncp) return 1;
  float* nrm = static_cast<float*>(h->nrm);
  CertState* st = static_cast<CertState*>(h->state);
  const bool two = h->q4 != nullptr;
  cudaError_t e = launch_k(cert_prep_kernel, dim3(R), dim3(kThreads), 0, s, pdl,
                           static_cast<const __nv_bfloat16*>(x), ldx, h->K, static_cast<__half*>(h->x16), nrm);
  if (e != cudaSuccess) return rc_of(e);
  CoarseP cp = {};
  cp.x16 = static_cast<const __half*>(h->x16);
  cp.nrm = nrm;
  cp.R = R; cp.K = h->K; cp.nc = h->nc; cp.ncp = h->ncp;
  cp.st = st;
  const dim3 cg(h->ncp / (16 * kTpb));
  SelectP sp = {};
  sp.nrm = nrm; sp.R = R; sp.nc = h->nc; sp.ncp = h->ncp; sp.n_text = h->n_text; sp.extra_id = h->extra_id; sp.st = st;
  const dim3 sg((h->nc + 255) / 256);
  if (two) {
    // int4 stage over every allowed row -> list A (coarse rows)
    cp.q = static_cast<const uint8_t*>(h->q4);
    cp.s4 = static_cast<const __half*>(h->s4);
    cp.cst = static_cast<const float4*>(h->cst4);
    cp.ub = static_cast<__half*>(h->ub);
    cp.m = st->m;
    e = R > 8 ? launch_k(cert_coarse4_kernel<2>, cg, dim3(kThreads), 0, s, pdl, cp)
              : launch_k(cert_coarse4_kernel<1>, cg, dim3(kThreads), 0, s, pdl, cp);
    if (e != cudaSuccess) return rc_of(e);
    sp.ub = static_cast<const __half*>(h->ub); sp.m = st->m; sp.mb = nullptr;
    sp.list = static_cast<int*>(h->list2); sp.count = &st->count_a; sp.ids = 0;
    e = launch_k(cert_select_kernel, sg, dim3(256), 0, s, pdl, sp);
    if (e != cudaSuccess) return rc_of(e);
    // int8 stage over list A -> final list (token ids)
    CoarseP gp = cp;
    gp.q = static_cast<const uint8_t*>(h->q);
    gp.s4 = nullptr;
    gp.cst = static_cast<const float4*>(h->cst);
    gp.ub = static_cast<__half*>(h->ub2);
    gp.m = st->mb;
    gp.list = static_cast<const int*>(h->list2);
    gp.n_list = &st->count_a;
    const dim3 gg(h->exact_blocks > 0 ? h->exact_blocks : 1);
    e = R > 8 ? launch_k(cert_coarse_g_kernel<2>, gg, dim3(kThreads), 0, s, pdl, gp)
              : launch_k(cert_coarse_g_kernel<1>, gg, dim3(kThreads), 0, s, pdl, gp);
    if (e != cudaSuccess) return rc_of(e);
    sp.ub = static_cast<const __half*>(h->ub2); sp.m = st->m; sp.mb = st->mb;
    sp.src = static_cast<const int*>(h->list2); sp.n_src = &st->count_a;
    sp.list = static_cast<int*>(h->list); sp.count = &st->count; sp.ids = 1;
    e = launch_k(cert_select_kernel, sg, dim3(256), 0, s, pdl, sp);
    if (e != cudaSuccess) return rc_of(e);
  } else {
    cp.q = static_cast<const uint8_t*>(h->q);
    cp.cst = static_cast<const float4*>(h->cst);
    cp.ub = static_cast<__half*>(h->ub);
    cp.m = st->m;
    e = R > 8 ? launch_k(cert_coarse_kernel<2>, cg, dim3(kThreads), 0, s, pdl, cp)
              : launch_k(cert_coarse_kernel<1>, cg, dim3(kThreads), 0, s, pdl, cp);
    if (e != cudaSuccess) return rc_of(e);
    sp.ub = static_cast<const __half*>(h->ub); sp.m = st->m; sp.mb = nullptr;
    sp.list = static_cast<int*>(h->list); sp.count = &st->count; sp.ids = 1;
    e = launch_k(cert_select_kernel, sg, dim3(256), 0, s, pdl, sp);
    if (e != cudaSuccess) return rc_of(e);
  }
  ExactP ep = {};
  ep.w = static_cast<const uint8_t*>(h->w);
  ep.x = static_cast<const __nv_bfloat16*>(x);
  ep.ldx = ldx; ep.R = R; ep.K = h->K; ep.scale = h->scale;
  ep.list = static_cast<const int*>(h->list);
  ep.st = st;
  ep.am = am;
  const dim3 eg(h->exact_blocks > 0 ? h->exact_blocks : 1);
  e = R > 8 ? launch_k(cert_exact_kernel<2>, eg, dim3(kThreads), 0, s, pdl, ep)
            : launch_k(cert_exact_kernel<1>, eg, dim3(kThreads), 0, s, pdl, ep);
  return rc_of(e);
}
