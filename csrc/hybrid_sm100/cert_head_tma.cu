// SPDX-License-Identifier: Apache-2.0
//
// The certified argmax of a BF16 LM head (csrc/hybrid_sm120/cert_head.cu: the certificate, its bounds and constants) at
// the memory's rate on SM 10.0. The tokens are the full head's by the same proof; what changes is how the bytes move:
//   prep     x16, |x|, dx (the bound's inputs), x16 with each 16 columns permuted for the coarse stage;
//   coarse   s_j = sc_j (x16 . q_j) for every allowed row j. One block per SM, persistent over tiles of 256 weight rows;
//            the int8 copy streams by TMA (32 KB boxes: 256 rows x 128 columns, three in flight, issued by a warp of its
//            own), x is the 16-row operand of mma.m16n8k16 and stays in shared memory, so a weight byte is loaded once
//            per warp and x once per 32 weight rows. The accumulation is 128 products deep, twice, as the bound assumes;
//   select   the rows whose upper bound reaches a row's threshold;
//   exact    their BF16 rows with the reference head's arithmetic (rows_gemm_kernel<BF16, NT, 4>: lanes, chunk ranges, mma
//            order, merge, scale), 16 rows a block from shared memory; a (value, -id) maximum picks the token.
// INT form (frt_hy_cert_argmax_i8): x as a fixed-point row sx (128 xh + xl), two int8 rows, on mma.m16n8k32: no weight is
// converted, and the coarse sum is exact, so its error constant is zero and only |x - sx X| and the copy's own error stay.
// The bounds differ from cert_head.cu's in rounding only (another summation order inside the same error constant), so the
// candidate lists may differ by borderline rows; the tokens cannot.
#include <cuda.h>
#include <cuda_fp16.h>

#include <algorithm>

#include "hybrid_sm100/cert_head_tma.h"
#include "hybrid_sm100/waits.h"
#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/launch.cuh"

namespace frt_hybrid {
namespace {
namespace cert {

constexpr float kGc = 0x1p-9f;                 // coarse accumulation bound: 128 steps x 2^-17 a sum, twice over
constexpr unsigned int kOrdNegInf = 0x007FFFFFu;

struct State {               // cert_head.cu's CertState (one head serves both)
  unsigned int m[16];        // ordered max lower bound per row
  unsigned int mb[16];
  int bad, count, done, last_count, count_a, last_count_a;
  unsigned long long key[16];
};

__device__ __forceinline__ unsigned int ord_f32(float f) {
  const unsigned int b = __float_as_uint(f);
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
__device__ __forceinline__ float unord_f32(unsigned int u) {
  return __uint_as_float((u & 0x80000000u) ? (u & 0x7FFFFFFFu) : ~u);
}
__device__ __forceinline__ uint32_t sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mb_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count));
}
__device__ __forceinline__ void mb_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mb_expect(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mb_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
               ::"r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void tma_2d(uint32_t dst, const CUtensorMap* map, int x, int y, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               ::"r"(dst), "l"(map), "r"(x), "r"(y), "r"(bar) : "memory");
}
__device__ __forceinline__ void bulk_1d(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void ldm_x4(uint32_t r[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ uint4 lds16(uint32_t a) {
  uint4 r;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a));
  return r;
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

__device__ __forceinline__ void mma_i8_16832(int c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// ------------------------------------------------------------------------------------------------ prep
// x16 [16][K] as the coarse stage's A operand wants it: a thread's B fragment holds four consecutive weights (one 32-bit
// word of int8), which mma places at products 2t, 2t + 1, 8 + 2t, 9 + 2t of its 16; x's columns 4t .. 4t + 3 go there.
__global__ void __launch_bounds__(256) prep_kernel(const __nv_bfloat16* __restrict__ x, int ldx, int K, int R,
                                                   __half* __restrict__ x16, float* __restrict__ nrm) {
  __shared__ float s_ss[8], s_dd[8];
  __shared__ int s_bad;
  if (threadIdx.x == 0) s_bad = 0;
  __syncthreads();
  pdl_wait();
  const int row = blockIdx.x, r = min(row, R - 1);      // rows past R repeat the last one (never read back)
  float ss = 0.f, dd = 0.f;
  int bad = 0;
#pragma unroll 2
  for (int u = threadIdx.x; u < K / 8; u += 256) {
    const uint4 raw = *reinterpret_cast<const uint4*>(x + (size_t)r * ldx + 8 * u);
    const uint32_t* w = reinterpret_cast<const uint32_t*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float a = bf16lo(w[i]), b = bf16hi(w[i]);
      const __half2 h = __floats2half2_rn(a, b);
      const int pair = (u & 1) * 4 + i;                 // pair of columns inside 16
      *reinterpret_cast<__half2*>(x16 + (size_t)row * K + (u >> 1) * 16 + 2 * ((pair >> 1) + 4 * (pair & 1))) = h;
      const float ha = __low2float(h), hb = __high2float(h);
      if (!isfinite(ha) || !isfinite(hb)) bad = 1;
      ss = __fmaf_ru(a, a, __fmaf_ru(b, b, ss));
      const float da = a - ha, db = b - hb;             // exact
      dd = __fmaf_ru(da, da, __fmaf_ru(db, db, dd));
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    ss = __fadd_ru(ss, __shfl_xor_sync(0xffffffffu, ss, o));
    dd = __fadd_ru(dd, __shfl_xor_sync(0xffffffffu, dd, o));
  }
  if (bad) s_bad = 1;
  if ((threadIdx.x & 31) == 0) { s_ss[threadIdx.x >> 5] = ss; s_dd[threadIdx.x >> 5] = dd; }
  __syncthreads();
  if (threadIdx.x == 0) {
    float a = 0.f, b = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) { a = __fadd_ru(a, s_ss[w]); b = __fadd_ru(b, s_dd[w]); }
    nrm[row] = __fsqrt_ru(a);
    nrm[16 + row] = __fsqrt_ru(b);
    nrm[32 + row] = (s_bad || !isfinite(a)) ? 1.f : 0.f;
  }
}

// INT form: X = round(x / sx), |X| <= 16256, X = 128 xh + xl; xh [16][K] then xl [16][K] in x16's bytes, sx in nrm[48 + row]
// (the buffer holds 64), dx = |x - sx X| rounded up
__global__ void __launch_bounds__(256) prep_i8_kernel(const __nv_bfloat16* __restrict__ x, int ldx, int K, int R,
                                                      int8_t* __restrict__ xq, float* __restrict__ nrm) {
  __shared__ float s_a[8], s_b[8];
  __shared__ int s_bad;
  const int tid = threadIdx.x, row = blockIdx.x;
  if (tid == 0) s_bad = 0;
  __syncthreads();
  pdl_wait();
  const int r = min(row, R - 1), n = K / 8;                         // 16-byte units, at most two a thread
  float v[2][8], mx = 0.f, ss = 0.f;
  int bad = 0;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int u = tid + 256 * i;
    uint4 raw = make_uint4(0, 0, 0, 0);
    if (u < n) raw = *reinterpret_cast<const uint4*>(x + (size_t)r * ldx + 8 * u);
    const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) { v[i][2 * k] = bf16lo(w[k]); v[i][2 * k + 1] = bf16hi(w[k]); }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      if (!isfinite(v[i][k])) bad = 1;
      mx = fmaxf(mx, fabsf(v[i][k]));
      ss = __fmaf_ru(v[i][k], v[i][k], ss);
    }
  }
  mx = warp_max(mx);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss = __fadd_ru(ss, __shfl_xor_sync(0xffffffffu, ss, o));
  if (bad) s_bad = 1;
  if ((tid & 31) == 0) { s_a[tid >> 5] = mx; s_b[tid >> 5] = ss; }
  __syncthreads();
  float t2 = 0.f;
  mx = 0.f;
#pragma unroll
  for (int w = 0; w < 8; ++w) { mx = fmaxf(mx, s_a[w]); t2 = __fadd_ru(t2, s_b[w]); }
  const bool ok = !s_bad && isfinite(t2);
  // a normal scale, so that sx X below is within 2^-24 of the product: rows of tiny values keep |X| small instead
  const float sx = fmaxf(mx / 16256.f, 0x1p-100f);
  float dd = 0.f;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int u = tid + 256 * i;
    uint32_t hi[2] = {0, 0}, lo[2] = {0, 0};
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int X = ok ? max(-16256, min(16256, (int)rintf(v[i][k] / sx))) : 0;
      const int l = ((X + 64) & 127) - 64, h = (X - l) >> 7;
      hi[k >> 2] |= (uint32_t)(h & 255) << (8 * (k & 3));
      lo[k >> 2] |= (uint32_t)(l & 255) << (8 * (k & 3));
      const float p = sx * (float)X;                                  // the difference, and the product's own rounding
      const float d = __fadd_ru(fabsf(v[i][k] - p), __fmul_ru(fabsf(p) + fabsf(v[i][k]), 0x1p-23f));
      dd = __fmaf_ru(d, d, dd);
    }
    if (u < n) {
      *reinterpret_cast<uint2*>(xq + (size_t)row * K + 8 * u) = make_uint2(hi[0], hi[1]);
      *reinterpret_cast<uint2*>(xq + (size_t)(16 + row) * K + 8 * u) = make_uint2(lo[0], lo[1]);
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) dd = __fadd_ru(dd, __shfl_xor_sync(0xffffffffu, dd, o));
  __syncthreads();
  if ((tid & 31) == 0) s_a[tid >> 5] = dd;
  __syncthreads();
  if (tid == 0) {
    float b = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) b = __fadd_ru(b, s_a[w]);
    nrm[row] = __fsqrt_ru(t2);
    nrm[16 + row] = __fsqrt_ru(b);
    nrm[32 + row] = ok ? 0.f : 1.f;
    nrm[48 + row] = sx;
  }
}

// ------------------------------------------------------------------------------------------------ coarse
constexpr int kTile = 256;                     // weight rows of a tile
constexpr int kBox = 32768;                    // a stage: 256 rows x 128 int8
constexpr int kNS = 3;                         // stages in flight
constexpr int kXat = kNS * kBox;               // x16 [K / 64][16][64]: 128-byte rows, 16-byte units swizzled by the row
constexpr int kXmax = 131072;
constexpr int kBarsC = kXat + kXmax;           // full[kNS], empty[kNS]
constexpr int kSmemC = kBarsC + 64 + 512;

struct Coarse {
  const float4* cst;     // [ncp]: sc, A = r + g_ref |w|, B = |sc q|, 0
  const __half* x16;
  const float* nrm;
  __half* ub;            // [ncp][16] upper bounds, rounded up
  State* st;
  int R, K, nc, ncp, tiles;
  int boxed;             // the copy is stored box after box ([tile][stage][256 rows][128]) instead of row after row
};

template <bool INT>
__global__ void __launch_bounds__(288, 1) coarse_kernel(const __grid_constant__ CUtensorMap tq, const __grid_constant__ Coarse p) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t sm = sa(smem_raw), full = sm + kBarsC, empty = full + 8 * kNS;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int S = p.K / 128;
  if (tid == 0) {
#pragma unroll
    for (int i = 0; i < kNS; ++i) { mb_init(full + 8 * i, 1); mb_init(empty + 8 * i, 8); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp == 8) {                             // the int8 copy is static: its first stages start before the wait
    if (lane == 0) {
      int n = 0;
      for (int tile = blockIdx.x; tile < p.tiles; tile += gridDim.x)
        for (int s = 0; s < S; ++s, ++n) {
          const int slot = n % kNS;
          if (n >= kNS) mb_wait(empty + 8 * slot, (n / kNS - 1) & 1);
          mb_expect(full + 8 * slot, kBox);
          tma_2d(sm + slot * kBox, &tq, p.boxed ? 0 : s * 128, (p.boxed ? tile * S + s : tile) * kTile, full + 8 * slot);
        }
    }
    pdl_wait();
    return;
  }
  pdl_wait();
  // x into shared memory: unit c (8 columns; INT: 16 columns of xh, the rows of xl behind all of xh's columns) of row r
  if (INT) {
    const int nu = p.K / 16, units = 32 * nu;
#pragma unroll 8
    for (int i = tid; i < units; i += 256) {
      const int r = i / nu, c = i % nu, rr = r & 15;
      const uint4 v = *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(p.x16) + (size_t)r * p.K + 16 * c);
      *reinterpret_cast<uint4*>(smem_raw + kXat + (r >> 4) * (kXmax / 2) + (c >> 3) * 2048 + rr * 128 + (((c & 7) ^ (rr & 7)) << 4)) = v;
    }
  } else {
    const int units = 16 * (p.K / 8);
#pragma unroll 8
    for (int i = tid; i < units; i += 256) {
      const int r = i / (p.K / 8), c = i % (p.K / 8);
      const uint4 v = *reinterpret_cast<const uint4*>(p.x16 + (size_t)r * p.K + 8 * c);
      *reinterpret_cast<uint4*>(smem_raw + kXat + (c >> 3) * 2048 + r * 128 + (((c & 7) ^ (r & 7)) << 4)) = v;
    }
  }
  asm volatile("bar.sync 1, 256;" ::: "memory");
  const int g = lane >> 2, t = lane & 3;
  const uint32_t xr = sm + kXat + (lane & 15) * 128, xs = (lane & 7) ^ (lane >> 4);     // A: row, unit bit
  const int wrow = warp * 32 + lane;                                                     // B: a matrix row a lane
  const float nx0 = p.nrm[g], dx0 = p.nrm[16 + g], nx1 = p.nrm[8 + g], dx1 = p.nrm[24 + g];
  float lmax[2] = {-INFINITY, -INFINITY};
  bool bad = false;
  int n = 0;
  for (int tile = blockIdx.x; tile < p.tiles; tile += gridDim.x) {
    float c[4][4], h[4][4];
    int ih[4][4], il[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int e = 0; e < 4; ++e) { c[i][e] = h[i][e] = 0.f; ih[i][e] = il[i][e] = 0; }
    for (int s = 0; s < S; ++s, ++n) {
      const int slot = n % kNS;
      if (!INT && s == S / 2) {                // two sums of half the columns each
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
          for (int e = 0; e < 4; ++e) { h[i][e] = c[i][e]; c[i][e] = 0.f; }
      }
      jitter();
      mb_wait(full + 8 * slot, (n / kNS) & 1);
      const uint32_t wat = sm + slot * kBox + wrow * 128, xat = xr + s * 4096;
      uint32_t seen = 0;
      if (INT) {
        const uint32_t xi = xr + s * 2048;
#pragma unroll
        for (int k = 0; k < 4; ++k) {          // 32 columns
          uint32_t ah[4], al[4], q0[4], q1[4];
          ldm_x4(ah, xi + (((k * 2) ^ xs) << 4));
          ldm_x4(al, xi + kXmax / 2 + (((k * 2) ^ xs) << 4));
          ldm_x4(q0, wat + (((2 * k) ^ (wrow & 7)) << 4));
          ldm_x4(q1, wat + (((2 * k + 1) ^ (wrow & 7)) << 4));
          if (k == 3) jitter();
          seen |= q0[0] | q0[1] | q0[2] | q0[3] | q1[0] | q1[1] | q1[2] | q1[3] | ah[3] | al[3];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            mma_i8_16832(ih[i], ah, q0[i], q1[i]);
            mma_i8_16832(il[i], al, q0[i], q1[i]);
          }
        }
      }
#pragma unroll
      for (int k = 0; k < (INT ? 0 : 8); ++k) {
        uint32_t a[4], q[4];
        ldm_x4(a, xat + (k >> 2) * 2048 + ((((k & 3) * 2) ^ xs) << 4));
        ldm_x4(q, wat + ((k ^ (wrow & 7)) << 4));
        if (k == 6) jitter();
        seen |= q[0] | q[1] | q[2] | q[3] | a[3];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const uint32_t b = q[i] ^ 0x80808080u;
          mma_f16_16816(c[i], a, u8x2_to_f16x2(b, 0x4140u), u8x2_to_f16x2(b, 0x4342u));
        }
      }
      // the slot is free once these loads are back: the barrier's address hangs on their values
      const uint32_t dep = zero_after(seen);
      if (lane == 0) mb_arrive(empty + 8 * slot + dep);
    }
    // bounds of the warp's 32 rows
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int pos = tile * kTile + warp * 32 + 8 * i + 2 * t + e;
        const bool in = pos < p.ncp, valid = pos < p.nc;
        const float4 cs = valid ? p.cst[pos] : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const float nx = j ? nx1 : nx0, dx = j ? dx1 : dx0;
          float sc, own = dx;                  // the score; the bound's factor of |sc q|: |x - x^| and the sum's own error
          if (INT) {                           // exact in 64 bits, three roundings to FP32
            const long long v = 128ll * ih[i][2 * j + e] + il[i][2 * j + e];
            sc = __fmul_rn(__fmul_rn((float)v, p.nrm[48 + g + 8 * j]), cs.x);
          } else {
            const float v = (0.f + h[i][2 * j + e]) + c[i][2 * j + e];
            sc = __fmul_rn(v, cs.x);
            own = __fmaf_ru(kGc, __fadd_ru(nx, dx), dx);
          }
          const float err = __fmaf_ru(nx, cs.y, __fmaf_ru(own, cs.z, __fmul_ru(fabsf(sc), 0x1p-22f)));
          const float lo = __fsub_rd(sc, err), hi = __fadd_ru(sc, err);
          const bool on = valid && g + 8 * j < p.R;
          if (on && (!isfinite(lo) || !isfinite(hi))) bad = true;
          else if (on) lmax[j] = fmaxf(lmax[j], lo);
          if (in) p.ub[(size_t)pos * 16 + g + 8 * j] = valid ? __float2half_ru(hi) : __ushort_as_half(0xFC00);
        }
      }
  }
  // the block's maxima, then one atomic a row
  float* red = reinterpret_cast<float*>(smem_raw + kBarsC + 64);   // [8 warps][16]
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    float m = fmaxf(lmax[j], __shfl_xor_sync(0xffffffffu, lmax[j], 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
    if (t == 0) red[warp * 16 + g + 8 * j] = m;
  }
  if (bad) p.st->bad = 1;
  asm volatile("bar.sync 1, 256;" ::: "memory");
  if (tid < p.R) {
    float m = red[tid];
#pragma unroll
    for (int w = 1; w < 8; ++w) m = fmaxf(m, red[w * 16 + tid]);
    if (m > -INFINITY) atomicMax(&p.st->m[tid], ord_f32(m));
  }
}

// ------------------------------------------------------------------------------------------------ select
struct Select {
  const __half* ub;
  const float* nrm;
  State* st;
  int* list;
  int R, nc, n_text, extra_id;
};

// a candidate when some row's upper bound reaches T_i = M_i - 2^-6 |M_i| (cert_select_kernel's rule); a thread a position
__global__ void __launch_bounds__(256) select_kernel(const __grid_constant__ Select p) {
  __shared__ float T[16];
  __shared__ int s_bad;
  const int tid = threadIdx.x, lane = tid & 31;
  pdl_wait();
  uint4 u[2][2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int pos = (blockIdx.x * 2 + i) * 256 + tid;
    if (pos < p.nc) {
      u[i][0] = *reinterpret_cast<const uint4*>(p.ub + (size_t)pos * 16);
      u[i][1] = *reinterpret_cast<const uint4*>(p.ub + (size_t)pos * 16 + 8);
    }
  }
  if (tid < 16) {
    float t = INFINITY;                        // rows past R exclude nothing
    if (tid < p.R) {
      const float M = unord_f32(p.st->m[tid]);
      t = __fsub_rd(M, __fmaf_ru(fabsf(M), 0x1p-6f, 1e-30f));
    }
    T[tid] = t;
  }
  if (tid == 16) {
    int b = p.st->bad;
    for (int i = 0; i < p.R; ++i) b |= p.nrm[32 + i] != 0.f;
    s_bad = b;
  }
  __syncthreads();
  float th[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) th[i] = T[i];
  const bool all = s_bad;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int pos = (blockIdx.x * 2 + i) * 256 + tid;
    bool cand = false;
    if (pos < p.nc) {
      cand = all;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint32_t w[4] = {u[i][h].x, u[i][h].y, u[i][h].z, u[i][h].w};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const __half2 v = *reinterpret_cast<const __half2*>(&w[e]);
          cand |= __low2float(v) >= th[8 * h + 2 * e];
          cand |= __high2float(v) >= th[8 * h + 2 * e + 1];
        }
      }
    }
    const unsigned int bal = __ballot_sync(0xffffffffu, cand);
    if (bal) {
      int base = 0;
      if (lane == 0) base = atomicAdd(&p.st->count, __popc(bal));
      base = __shfl_sync(0xffffffffu, base, 0);
      if (cand) p.list[base + __popc(bal & ((1u << lane) - 1u))] = pos < p.n_text ? pos : p.extra_id;
    }
  }
}

// ------------------------------------------------------------------------------------------------ exact
constexpr int kRowsE = 16;                     // candidates of a task
struct Exact {
  const uint8_t* w;                            // the BF16 head [V][K]
  const __nv_bfloat16* x;
  int ldx, R, K;
  float scale;
  const int* list;
  State* st;
  int64_t* am;
};

// Task (16 candidates, 8 rows of x): both operands whole in shared memory by bulk copies, then rows_gemm_kernel<BF16>'s
// accumulation -- the row's 128-byte chunks in two ranges, a warp each, added in range order.
__global__ void __launch_bounds__(64) exact_kernel(const __grid_constant__ Exact p) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  __shared__ __align__(8) uint64_t bar;
  __shared__ float red[2][4 * 32];
  __shared__ int ids[kRowsE];
  const uint32_t sm = sa(smem_raw), bp = sa(&bar);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, l = lane & 3;
  const int rb = p.K * 2, pitch = rb + 16;     // rows 16 bytes apart in the banks
  const uint32_t xat = sm + kRowsE * pitch;
  if (tid == 0) mb_init(bp, 1);
  __syncthreads();
  pdl_wait();
  const int count = *reinterpret_cast<volatile int*>(&p.st->count);
  const int nxh = p.R > 8 ? 2 : 1, tasks = (count + kRowsE - 1) / kRowsE * nxh;
  if ((int)blockIdx.x >= tasks) return;
  const int nx = min(8, p.R - 8 * (int)(blockIdx.x % nxh));   // gridDim.x is even: a block keeps its rows of x
  const int x0 = 8 * (blockIdx.x % nxh);
  unsigned long long best = 0ull, best1 = 0ull;               // rows x0 + 2 l, + 1
  int phase = 0;
  for (int task = blockIdx.x; task < tasks; task += gridDim.x, ++phase) {
    const int li = task / nxh * kRowsE;
    if (tid < kRowsE) ids[tid] = p.list[min(li + tid, count - 1)];
    __syncthreads();
    if (tid == 0) {
      mb_expect(bp, kRowsE * rb + (phase == 0 ? nx * rb : 0));
      for (int r = 0; r < kRowsE; ++r) bulk_1d(sm + r * pitch, p.w + (size_t)ids[r] * rb, rb, bp);
      if (phase == 0) for (int r = 0; r < nx; ++r) bulk_1d(xat + r * pitch, p.x + (size_t)(x0 + r) * p.ldx, rb, bp);
    }
    jitter();
    mb_wait(bp, phase & 1);
    const int half = p.K / 128;                                // chunks (64 columns) of a range
    const uint32_t wa = sm + g * pitch + warp * half * 128 + 32 * l, wb = wa + 8 * pitch;
    const uint32_t xa = xat + min(g, nx - 1) * pitch + warp * half * 128 + 32 * l;
    float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
    for (int cc = 0; cc < half; ++cc) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const uint4 A = lds16(wa + cc * 128 + 16 * j), B = lds16(wb + cc * 128 + 16 * j), X = lds16(xa + cc * 128 + 16 * j);
        const uint32_t a0[4] = {A.x, B.x, A.y, B.y}, a1[4] = {A.z, B.z, A.w, B.w};
        mma_bf16_16816(c, a0, X.x, X.y);
        mma_bf16_16816(c, a1, X.z, X.w);
      }
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) red[warp][e * 32 + lane] = c[e];
    __syncthreads();
    if (warp == 0) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {            // candidate row g (+ 8), row x0 + 2 l (+ 1)
        float v = 0.f;
#pragma unroll
        for (int k = 0; k < 2; ++k) v += red[k][e * 32 + lane];
        const int i = g + (e >= 2 ? 8 : 0);
        v *= p.scale;
        uint32_t b = __bfloat16_as_ushort(__float2bfloat16_rn(v));
        if ((b & 0x7FFFu) == 0) b = 0;                                  // -0 == +0
        if ((b & 0x7F80u) == 0x7F80u && (b & 0x7Fu)) b = 0x7FC0u;      // NaN: above everything
        const uint32_t o16 = (b & 0x8000u) ? (~b & 0xFFFFu) : (b | 0x8000u);
        const unsigned long long key = li + i < count ? ((unsigned long long)o16 << 32) | (0xFFFFFFFFu - (uint32_t)ids[i]) : 0ull;
        if (e & 1) best1 = key > best1 ? key : best1;
        else best = key > best ? key : best;
      }
    }
    jitter();
    __syncthreads();                           // the values above were computed from the last loads of this task
  }
  if (warp != 0) return;
#pragma unroll
  for (int o = 4; o < 32; o <<= 1) {
    const unsigned long long a = __shfl_xor_sync(0xffffffffu, best, o), b = __shfl_xor_sync(0xffffffffu, best1, o);
    best = a > best ? a : best;
    best1 = b > best1 ? b : best1;
  }
  if (g == 0) {
    if (2 * l < nx) atomicMax(&p.st->key[x0 + 2 * l], best);
    if (2 * l + 1 < nx) atomicMax(&p.st->key[x0 + 2 * l + 1], best1);
  }
  __threadfence();
  __syncwarp();
  int last = 0;
  if (lane == 0) last = atomicAdd(&p.st->done, 1) == min(tasks, (int)gridDim.x) - 1;
  last = __shfl_sync(0xffffffffu, last, 0);
  if (!last) return;
  __threadfence();
  if (lane < 16) {
    const unsigned long long k = atomicExch(&p.st->key[lane], 0ull);   // (read by an atomic: never a line held here)
    if (lane < p.R) p.am[lane] = (int64_t)(0xFFFFFFFFu - (uint32_t)(k & 0xFFFFFFFFull));
    p.st->m[lane] = kOrdNegInf;
    p.st->mb[lane] = kOrdNegInf;
  }
  if (lane == 0) {
    p.st->last_count = count;
    p.st->bad = 0;
    p.st->count = 0;
    p.st->done = 0;
  }
}

typedef CUresult (*EncodeTiled)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                                const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
bool bytes_map(CUtensorMap* m, const void* p, int rows, int K) {
  static EncodeTiled fn = [] {
    void* fp = nullptr;
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fp, cudaEnableDefault, &q);
    return reinterpret_cast<EncodeTiled>(fp);
  }();
  if (!fn) return false;
  const cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)rows}, strides[1] = {(cuuint64_t)K};
  const cuuint32_t box[2] = {128, kTile}, es[2] = {1, 1};
  return fn(m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(p), dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
            CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

}  // namespace cert
}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

static int cert_launch(const frt_hy_cert_head* h, const void* x, int ldx, int R, int64_t* am, cudaStream_t s, int pdl,
                       bool int_form) {
  using namespace frt_hybrid::cert;
  if (R < 1 || R > 16 || h->K % 512 || h->K > 4096 || ldx % 8 || h->ncp % 64 || h->nc > h->ncp) return 1;
  static const int sms = [] { int d = 0, c = 0; cudaGetDevice(&d); cudaDeviceGetAttribute(&c, cudaDevAttrMultiProcessorCount, d);
                              return c; }();
  static const cudaError_t attr = [] {
    cudaError_t e = cudaFuncSetAttribute(coarse_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemC);
    if (e == cudaSuccess) e = cudaFuncSetAttribute(coarse_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemC);
    return e != cudaSuccess ? e : cudaFuncSetAttribute(exact_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 24 * (8192 + 16));
  }();
  if (attr != cudaSuccess) return rc_of(attr);
  CUtensorMap tq;
  const int tiles = (h->ncp + kTile - 1) / kTile;
  const bool boxed = h->s4 != nullptr && h->q4 == nullptr;
  if (!(boxed ? bytes_map(&tq, h->s4, tiles * (h->K / 128) * kTile, 128) : bytes_map(&tq, h->q, h->ncp, h->K))) return 2;
  State* st = static_cast<State*>(h->state);
  __half* x16 = static_cast<__half*>(h->x16);
  float* nrm = static_cast<float*>(h->nrm);
  const __nv_bfloat16* xb = static_cast<const __nv_bfloat16*>(x);
  cudaError_t e = int_form ? launch_k(prep_i8_kernel, dim3(16), dim3(256), 0, s, pdl, xb, ldx, h->K, R, reinterpret_cast<int8_t*>(x16), nrm)
                           : launch_k(prep_kernel, dim3(16), dim3(256), 0, s, pdl, xb, ldx, h->K, R, x16, nrm);
  if (e != cudaSuccess) return rc_of(e);
  Coarse cp{static_cast<const float4*>(h->cst), x16, nrm, static_cast<__half*>(h->ub), st, R, h->K, h->nc, h->ncp, tiles, boxed};
  const int each = (tiles + sms - 1) / sms;      // tiles of the busiest block; no more blocks than that takes
  const dim3 grid((tiles + each - 1) / each);
  e = int_form ? launch_k(coarse_kernel<true>, grid, dim3(288), kSmemC, s, pdl, tq, cp)
               : launch_k(coarse_kernel<false>, grid, dim3(288), kSmemC, s, pdl, tq, cp);
  if (e != cudaSuccess) return rc_of(e);
  Select sp{static_cast<const __half*>(h->ub), nrm, st, static_cast<int*>(h->list), R, h->nc, h->n_text, h->extra_id};
  e = launch_k(select_kernel, dim3((h->nc + 511) / 512), dim3(256), 0, s, pdl, sp);
  if (e != cudaSuccess) return rc_of(e);
  Exact ep{static_cast<const uint8_t*>(h->w), static_cast<const __nv_bfloat16*>(x), ldx, R, h->K, h->scale,
           static_cast<const int*>(h->list), st, am};
  const int pitch = h->K * 2 + 16;
  return rc_of(launch_k(exact_kernel, dim3(std::max(2, sms / 2 * 2)), dim3(64), (size_t)24 * pitch, s, pdl, ep));
}

extern "C" int frt_hy_cert_argmax_tma(const frt_hy_cert_head* h, const void* x, int ldx, int R, int64_t* am,
                                      cudaStream_t s, int pdl) {
  return cert_launch(h, x, ldx, R, am, s, pdl, false);
}
extern "C" int frt_hy_cert_argmax_i8(const frt_hy_cert_head* h, const void* x, int ldx, int R, int64_t* am,
                                     cudaStream_t s, int pdl) {
  return cert_launch(h, x, ldx, R, am, s, pdl, true);
}
