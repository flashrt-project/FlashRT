// SPDX-License-Identifier: Apache-2.0
//
// Gated DeltaNet over long COMMIT runs (prefill) for Jetson AGX Thor: the WY form of csrc/hybrid_sm120/gdn_wy.cu with
// the same values (bitwise: tests/test_hybrid_sm110_gdn.py), in two kernels instead of three. On SM 12 the scan hands
// S0 (BF16) and v_new^T to the out kernel through the workspace (~24 MB per layer at 920 rows, plus a P per output
// half); Thor's 273 GB/s makes that round trip the cost. Here the prep kernel also writes P = (Q K^T) o M (8 KB per
// v-head and chunk, the out kernel's arithmetic) and the scan computes each chunk's output columns while S0 and
// v_new are on chip.
#include <algorithm>
#include <cstdlib>

#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/hybrid_sm120.h"
#include "hybrid_sm120/launch.cuh"

namespace frt_hybrid {
namespace {

constexpr int kC = 64, kD = 128, kVb = 32;
constexpr int kLdB = kD + 8;   // bf16 rows of 128
constexpr int kLdT = kC + 8;   // bf16 rows of 64
constexpr int kLdU = kVb + 4;  // fp32 rows of 32 (16-byte aligned)

struct WyArgs {
  const __nv_bfloat16* v;    // [R][ldv]
  int ldv;
  const __nv_bfloat16* ab;   // [R][lda]
  int lda, ab_lo;
  const float* neg_exp_a;
  const float* dt_bias;
  float* state;              // [vh][Dv][Dk]
  __nv_bfloat16* out;        // [R][vh][Dv]
  uint8_t* ws;               // workspace, see ws layout
  int R, kh, vh, nchunks;
  const __nv_bfloat16* qk16;  // q / k in BF16 [R][2 kh][128] (as gdn_conv_run writes them)
  const float* ab_rs;         // per-column scales of ab applied on load (the deferred frt_hy_rowscale_bf16), or null
};

// workspace per (v-head h, chunk c) of the RTX three-kernel form: w bf16 [C][D] | u f32 [C][D] | kT bf16 [D][C] |
// gamma f32 [C] |
//   S0 bf16 [D(v)][D(k)] | vnT bf16 [D(v)][C]
constexpr size_t kWsW = (size_t)kC * kD * 2, kWsU = (size_t)kC * kD * 4, kWsK = (size_t)kD * kC * 2;
constexpr size_t kWsG = kC * 4, kWsS = (size_t)kD * kD * 2, kWsV = (size_t)kD * kC * 2;
constexpr size_t kWsP = (size_t)kC * kC * 2;
// the fused path keeps no S0 / v_new^T and no k^T (the scan reads the k rows): w | u | gamma | P
constexpr size_t kWsChunk = kWsW + kWsU + kWsG + kWsP;
struct WsPtr {
  __nv_bfloat16 *w, *P;
  float *u, *gam;
};
__device__ __forceinline__ WsPtr ws_at(const WyArgs& p, int h, int c) {
  uint8_t* b = p.ws + ((size_t)h * p.nchunks + c) * kWsChunk;
  WsPtr r;
  r.w = reinterpret_cast<__nv_bfloat16*>(b);
  r.u = reinterpret_cast<float*>(b + kWsW);
  r.gam = reinterpret_cast<float*>(b + kWsW + kWsU);
  r.P = reinterpret_cast<__nv_bfloat16*>(b + kWsW + kWsU + kWsG);
  return r;
}

__device__ __forceinline__ uint32_t ld32(const __nv_bfloat16* p) { return *reinterpret_cast<const uint32_t*>(p); }
// B fragment (16 x 8) from row-major storage [k][n] (n contiguous) at (k0, n0): two transposed 8 x 8 loads
__device__ __forceinline__ void frag_b_trans(uint32_t& b0, uint32_t& b1, const __nv_bfloat16* base, int ld, int n0,
                                             int k0, int lane) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(base + (k0 + (lane & 15)) * ld + n0);
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];" : "=r"(b0), "=r"(b1) : "r"(a));
}

// A fragment (16 x 16, row-major [m][k] bf16 rows of ld) at (m0, k0)
__device__ __forceinline__ void frag_a(uint32_t a[4], const __nv_bfloat16* base, int ld, int m0, int k0, int g, int tq) {
  a[0] = ld32(base + (m0 + g) * ld + k0 + 2 * tq);
  a[1] = ld32(base + (m0 + g + 8) * ld + k0 + 2 * tq);
  a[2] = ld32(base + (m0 + g) * ld + k0 + 2 * tq + 8);
  a[3] = ld32(base + (m0 + g + 8) * ld + k0 + 2 * tq + 8);
}
// B fragment (16 x 8) from storage [n][k] (k contiguous) at (k0, n0)
__device__ __forceinline__ void frag_b(uint32_t& b0, uint32_t& b1, const __nv_bfloat16* base, int ld, int n0, int k0,
                                       int g, int tq) {
  b0 = ld32(base + (n0 + g) * ld + k0 + 2 * tq);
  b1 = ld32(base + (n0 + g) * ld + k0 + 2 * tq + 8);
}

// k (or q) rows [r0, r0 + 64) of k-head kh0 (offset in the 2 kh heads) -> bf16 smem rows; zero past n
__device__ __forceinline__ void load_rows_bf16(const WyArgs& p, int r0, int n, int head, __nv_bfloat16* dst) {
  for (int e = threadIdx.x; e < kC * (kD / 4); e += blockDim.x) {
    const int t = e / (kD / 4), c4 = (e % (kD / 4)) * 4;
    const size_t off = (size_t)(r0 + t) * 2 * p.kh * kD + (size_t)head * kD + c4;
    uint2 b = make_uint2(0u, 0u);
    if (t < n) b = *reinterpret_cast<const uint2*>(p.qk16 + off);
    *reinterpret_cast<uint2*>(dst + t * kLdB + c4) = b;
  }
}

#ifdef FRT_WYF_STAMPS
__device__ unsigned long long g_wyf_prep_stamps[32 * 16 * 10];
__device__ __forceinline__ void wyf_pstamp(int h, int c, int k) {
  if (threadIdx.x == 0 && c < 16) {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    g_wyf_prep_stamps[(h * 16 + c) * 10 + k] = t;
  }
}
#define WYF_PSTAMP(k) wyf_pstamp(h, c, k)
#else
#define WYF_PSTAMP(k)
#endif
// ------------------------------------------------------------------------------------------------- prep
// Persistent: two blocks per SM loop over the (v-head, chunk) items (chunk-major, the two v-heads of a k-head next to
// each other), k / v rows of the next item and its raw gates in flight while the current one is computed (the
// one-item-per-block form paid a DRAM latency at every block's start, with its loads and its stores never
// overlapping). Each item's arithmetic is unchanged, in this order: gates; beta v; G = K K^T -> A; P = (Q K^T) o M
// (it reads only q, k and gamma); T = (I + A)^-1; beta e^gamma k (into A / T's space, dead by then); w, u.
// smem: k [2][C][kLdB] | v [2][C][kLdB] | { A, T fp32 [C][C + 1] } or { beta e^gamma k [C][kLdB] } | T bf16 [C][kLdT]
// (the off-diagonal partial products in its space during the inverse) | gamma, beta, beta e^gamma [C]
constexpr size_t kPrepSmem = (4 * kC * kLdB + kC * kLdT) * 2 + (2 * kC * (kC + 1) + 3 * kC) * 4;
static_assert(kC * kLdB * 2 <= 2 * kC * (kC + 1) * 4, "beta e^gamma k fits A / T's space");
static_assert(3 * 16 * 17 * 4 <= kC * kLdT * 2, "partial products fit T bf16's space");
static_assert(kC * (kD + 8) * 4 <= 2 * kC * (kC + 1) * 4 + kC * kLdT * 2, "staged u fits A / T and T bf16's space");

__global__ void __launch_bounds__(256, 2) gdn_wyf_prep_kernel(const __grid_constant__ WyArgs p) {
  extern __shared__ __align__(16) uint8_t smem[];
  __nv_bfloat16* kbuf = reinterpret_cast<__nv_bfloat16*>(smem);   // [2][C][kLdB] k rows
  __nv_bfloat16* vbuf = kbuf + 2 * kC * kLdB;                       // [2][C][kLdB] v rows (beta v in place)
  float* sA = reinterpret_cast<float*>(vbuf + 2 * kC * kLdB);       // [C][C + 1] A
  float* sT = sA + kC * (kC + 1);                                  // [C][C + 1] T
  __nv_bfloat16* skb = reinterpret_cast<__nv_bfloat16*>(sA);       // [C][kLdB] beta e^gamma k (after the inverse)
  __nv_bfloat16* sTb = reinterpret_cast<__nv_bfloat16*>(sT + kC * (kC + 1));   // [C][kLdT] T (bf16, A operand)
  float* sX = reinterpret_cast<float*>(sTb);                       // [3][16][17] off-diagonal partial products
  float* sg = reinterpret_cast<float*>(sTb + kC * kLdT);            // [C] gamma
  float* sb = sg + kC;                                             // [C] beta
  float* sc = sb + kC;                                             // [C] beta e^gamma
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
  const int items = p.vh * p.nchunks;
  // item -> (v-head, chunk): chunk-major
  // raw gate inputs of an item, loaded ahead and used one item later (no arithmetic on them at issue: a use right after
  // the load would wait for it): a, b (and their low parts) as BF16 bits, their column scales, dt_bias, -exp(A_log)
  struct Raw {
    uint32_t ab[4];
    float rs[4], dtb, nea;
  };
  auto issue = [&](int it, int buf, Raw& raw) {   // k / v rows (16-byte async copies, rows past n zero) + gate inputs
    const int h = it % p.vh, c = it / p.vh, khead = h / (p.vh / p.kh);
    const int r0 = c * kC, n = min(kC, p.R - r0);
    __nv_bfloat16* sk = kbuf + buf * kC * kLdB;
    __nv_bfloat16* sv = vbuf + buf * kC * kLdB;
#pragma unroll
    for (int i = 0; i < kC * (kD / 8) / 256; ++i) {
      const int e = tid + i * 256, t = e / (kD / 8), c8 = (e % (kD / 8)) * 8;
      if (t < n) {
        cp_async16(sk + t * kLdB + c8, p.qk16 + (size_t)(r0 + t) * 2 * p.kh * kD + (size_t)(p.kh + khead) * kD + c8);
        cp_async16(sv + t * kLdB + c8, p.v + (size_t)(r0 + t) * p.ldv + h * kD + c8);
      } else {
        *reinterpret_cast<uint4*>(sk + t * kLdB + c8) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(sv + t * kLdB + c8) = make_uint4(0, 0, 0, 0);
      }
    }
    cp_async_commit();
    if (tid < n) {
      const unsigned short* abr = reinterpret_cast<const unsigned short*>(p.ab) + (size_t)(r0 + tid) * p.lda;
      const int cols[4] = {h, p.vh + h, p.ab_lo + h, p.ab_lo + p.vh + h};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (i >= 2 && !p.ab_lo) break;
        raw.ab[i] = abr[cols[i]];
        raw.rs[i] = p.ab_rs ? p.ab_rs[cols[i]] : 1.f;
      }
      raw.dtb = p.dt_bias[h];
      raw.nea = p.neg_exp_a[h];
    }
  };
  // q rows of an item (zero past n) into the A / T space, issued when the previous item is done with that space
  __nv_bfloat16* sq = reinterpret_cast<__nv_bfloat16*>(sA);        // [C][kLdB] q rows (until P)
  auto issue_q = [&](int it) {
    const int c = it / p.vh, khead = (it % p.vh) / (p.vh / p.kh);
    const int r0 = c * kC, n = min(kC, p.R - r0);
#pragma unroll
    for (int i = 0; i < kC * (kD / 8) / 256; ++i) {
      const int e = tid + i * 256, t = e / (kD / 8), c8 = (e % (kD / 8)) * 8;
      if (t < n)
        cp_async16(sq + t * kLdB + c8, p.qk16 + (size_t)(r0 + t) * 2 * p.kh * kD + (size_t)khead * kD + c8);
      else
        *reinterpret_cast<uint4*>(sq + t * kLdB + c8) = make_uint4(0u, 0u, 0u, 0u);
    }
    cp_async_commit();
  };
  pdl_wait();
  Raw raw{}, raw_next{};
  int buf = 0;
  if (blockIdx.x < items) {
    issue(blockIdx.x, 0, raw);
    issue_q(blockIdx.x);
  }
  for (int it = blockIdx.x; it < items; it += gridDim.x, buf ^= 1) {
    const int h = it % p.vh, c = it / p.vh;
    const int r0 = c * kC, n = min(kC, p.R - r0);
    const WsPtr ws = ws_at(p, h, c);
    __nv_bfloat16* sk = kbuf + buf * kC * kLdB;
    __nv_bfloat16* svb = vbuf + buf * kC * kLdB;
    WYF_PSTAMP(0);
    if (it != (int)blockIdx.x) raw = raw_next;   // loaded an item ago
    if (it + gridDim.x < items) issue(it + gridDim.x, buf ^ 1, raw_next);
    else cp_async_commit();   // keep the group count: the wait below covers this item's k / v and q
    (void)r0;
    WYF_PSTAMP(8);
    if (tid < kC) {
      float gl = 0.f, b = 0.f;
      if (tid < n) {
        // the RTX prep's values: bf16 a / b with the deferred column scales applied on load
        auto ld = [&](int i) {
          const float x = __uint_as_float(raw.ab[i] << 16);
          return p.ab_rs ? round_bf16(x * raw.rs[i]) : x;
        };
        float a = ld(0), bb = ld(1);
        if (p.ab_lo) { a += ld(2); bb += ld(3); }
        const float xa = a + raw.dtb;
        const float sp = xa > 20.f ? xa : log1pf(expf(xa));
        gl = raw.nea * sp;
        b = round_bf16(1.f / (1.f + expf(-bb)));
      }
      sg[tid] = gl;
      sb[tid] = b;
    }
    WYF_PSTAMP(9);
    __syncthreads();
    WYF_PSTAMP(5);
    if (warp == 0) {
      float a0 = sg[2 * lane], a1 = sg[2 * lane + 1], sum = a0 + a1;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const float y = __shfl_up_sync(0xffffffffu, sum, o);
        if (lane >= o) sum += y;
      }
      const float prev = sum - (a0 + a1);
      sg[2 * lane] = prev + a0;
      sg[2 * lane + 1] = prev + a0 + a1;
      sc[2 * lane] = sb[2 * lane] * expf(prev + a0);
      sc[2 * lane + 1] = sb[2 * lane + 1] * expf(prev + a0 + a1);
    }
    cp_async_wait<1>();   // this item's k / v and q rows (the next item's k / v may still be in flight)
    __syncthreads();
    WYF_PSTAMP(6);
    // beta v in place over the raw v rows (the u product reads them transposed by ldmatrix)
    for (int e = tid; e < kC * (kD / 8); e += 256) {
      const int i = e / (kD / 8), d8 = (e % (kD / 8)) * 8;
      const uint4 x = *reinterpret_cast<const uint4*>(svb + i * kLdB + d8);
      const float bi = sb[i];
      *reinterpret_cast<uint4*>(svb + i * kLdB + d8) =
          make_uint4(pack_bf16x2(bi * bf16lo(x.x), bi * bf16hi(x.x)), pack_bf16x2(bi * bf16lo(x.y), bi * bf16hi(x.y)),
                     pack_bf16x2(bi * bf16lo(x.z), bi * bf16hi(x.z)), pack_bf16x2(bi * bf16lo(x.w), bi * bf16hi(x.w)));
    }
    // P = (Q K^T) o M -> bf16 [C][C] (staged in T bf16's space) in the workspace: the q / k rows in shared memory, the warp mapping,
    // products and mask of the RTX out kernel (gdn_wy_out2_kernel), so P is its value
    {
      const int mt = warp >> 1;
      float acc[4][4] = {};
#pragma unroll
      for (int ks = 0; ks < kD / 16; ++ks) {
        uint32_t qf[4];
        frag_a(qf, sq, kLdB, mt * 16, ks * 16, g, tq);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          uint32_t b0, b1;
          frag_b(b0, b1, sk, kLdB, ((warp & 1) * 4 + j) * 8, ks * 16, g, tq);
          mma_bf16_16816(acc[j], qf, b0, b1);
        }
      }
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int e = 0; e < 4; e += 2) {
          const int t = mt * 16 + g + (e >= 2 ? 8 : 0), i = ((warp & 1) * 4 + j) * 8 + 2 * tq;
          const float m0 = (i <= t) ? expf(sg[t] - sg[i]) : 0.f, m1 = (i + 1 <= t) ? expf(sg[t] - sg[i + 1]) : 0.f;
          *reinterpret_cast<uint32_t*>(sTb + t * kLdT + i) = pack_bf16x2(m0 * acc[j][e], m1 * acc[j][e + 1]);
        }
    }
    __syncthreads();   // q consumed: A / T take its space; P staged
#pragma unroll
    for (int i = 0; i < kC * (kC / 8) / 256; ++i) {   // P to the workspace in 16-byte rows
      const int e = tid + i * 256, t = e / (kC / 8), c8 = (e % (kC / 8)) * 8;
      *reinterpret_cast<uint4*>(ws.P + t * kC + c8) = *reinterpret_cast<const uint4*>(sTb + t * kLdT + c8);
    }
    WYF_PSTAMP(1);
    for (int e = tid; e < kC * kC; e += 256) sT[(e / kC) * (kC + 1) + e % kC] = 0.f;
    // G = K K^T (warp -> m-tile warp / 2, n-tiles (warp % 2) * 4 + j) -> A (strictly lower, gated)
    {
      const int mt = warp >> 1;
      float acc[4][4] = {};
#pragma unroll
      for (int ks = 0; ks < kD / 16; ++ks) {
        uint32_t a[4];
        frag_a(a, sk, kLdB, mt * 16, ks * 16, g, tq);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          uint32_t b0, b1;
          frag_b(b0, b1, sk, kLdB, ((warp & 1) * 4 + j) * 8, ks * 16, g, tq);
          mma_bf16_16816(acc[j], a, b0, b1);
        }
      }
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int t = mt * 16 + g + (e >= 2 ? 8 : 0), i = ((warp & 1) * 4 + j) * 8 + 2 * tq + (e & 1);
          sA[t * (kC + 1) + i] = (i < t && t < n) ? sb[t] * expf(sg[t] - sg[i]) * acc[j][e] : 0.f;
        }
    }
    __syncthreads();
    WYF_PSTAMP(2);
    // T = (I + A)^-1, blocked by 16. Diagonal blocks (warps 0-1, half a warp each): lane -> column j (lane % 16), all
    // 16 rows; T[t][j] = -sum_{i=j}^{t-1} A[t][i] T[i][j] keeps its ascending-i fmaf chain, and row i's value (needed at
    // step i) is in the lane already: one dependent FMA per step, no shuffle
    if (warp < 2) {
      const int b0 = (2 * warp + (lane >> 4)) * 16, jl = lane & 15;
      float sacc[16];
#pragma unroll
      for (int t = 0; t < 16; ++t) sacc[t] = 0.f;
#pragma unroll
      for (int il = 0; il < 15; ++il) {
        const float tij = il == jl ? 1.f : -sacc[il];
        const bool on = il >= jl;
#pragma unroll
        for (int t = il + 1; t < 16; ++t) {
          const float upd = fmaf(sA[(b0 + t) * (kC + 1) + b0 + il], tij, sacc[t]);
          sacc[t] = on ? upd : sacc[t];
        }
      }
      sT[(b0 + jl) * (kC + 1) + b0 + jl] = 1.f;
#pragma unroll
      for (int t = 0; t < 16; ++t)
        if (t > jl) sT[(b0 + t) * (kC + 1) + b0 + jl] = -sacc[t];
    }
    __syncthreads();
    WYF_PSTAMP(7);
    // off-diagonal block rows I: X_J = sum_{m=J*16}^{I*16-1} A_Im T_mJ, then T_IJ = -T_II X_J; thread -> (r, cc) of
    // every J < I, the J chains interleaved (each in ascending m)
    {
      const int r = tid / 16, cc = tid % 16;
#pragma unroll
      for (int I = 1; I < 4; ++I) {
        float x[3] = {0.f, 0.f, 0.f};
#pragma unroll
        for (int m = 0; m < I * 16; ++m) {
          const float a = sA[(I * 16 + r) * (kC + 1) + m];
#pragma unroll
          for (int J = 0; J < 3; ++J)
            if (J < I && m >= J * 16) x[J] = fmaf(a, sT[m * (kC + 1) + J * 16 + cc], x[J]);
        }
#pragma unroll
        for (int J = 0; J < 3; ++J)
          if (J < I) sX[(J * 16 + r) * 17 + cc] = x[J];
        __syncthreads();
        float y[3] = {0.f, 0.f, 0.f};
#pragma unroll
        for (int m = 0; m < 16; ++m) {
          const float t = sT[(I * 16 + r) * (kC + 1) + I * 16 + m];
#pragma unroll
          for (int J = 0; J < 3; ++J)
            if (J < I) y[J] = fmaf(t, sX[(J * 16 + m) * 17 + cc], y[J]);
        }
#pragma unroll
        for (int J = 0; J < 3; ++J)
          if (J < I) sT[(I * 16 + r) * (kC + 1) + J * 16 + cc] = -y[J];
        __syncthreads();
      }
    }
    // T -> bf16 (over the partial products: consumed, the loop above ends with a barrier), gamma to the workspace
    for (int e = tid; e < kC * kC / 2; e += 256) {
      const int t = e / (kC / 2), i = (e % (kC / 2)) * 2;
      *reinterpret_cast<uint32_t*>(sTb + t * kLdT + i) = pack_bf16x2(sT[t * (kC + 1) + i], sT[t * (kC + 1) + i + 1]);
    }
    if (tid < kC) ws.gam[tid] = sg[tid];
    __syncthreads();   // A / T (fp32) consumed: beta e^gamma k takes their space
    // beta e^gamma k into smem rows (read transposed by ldmatrix in the w product)
    for (int e = tid; e < kC * (kD / 8); e += 256) {
      const int i = e / (kD / 8), d8 = (e % (kD / 8)) * 8;
      const uint4 x = *reinterpret_cast<const uint4*>(sk + i * kLdB + d8);
      const float ci = sc[i];
      *reinterpret_cast<uint4*>(skb + i * kLdB + d8) =
          make_uint4(pack_bf16x2(ci * bf16lo(x.x), ci * bf16hi(x.x)), pack_bf16x2(ci * bf16lo(x.y), ci * bf16hi(x.y)),
                     pack_bf16x2(ci * bf16lo(x.z), ci * bf16hi(x.z)), pack_bf16x2(ci * bf16lo(x.w), ci * bf16hi(x.w)));
    }
    __syncthreads();
    WYF_PSTAMP(3);
    // w = T (beta e^gamma K) [C x D] -> bf16;  u = T (beta V) [C x D] -> fp32. warp -> m-tile warp / 2, 8 n-tiles
    {
      const int mt = warp >> 1, nb = (warp & 1) * 8;
      float aw[8][4] = {}, au[8][4] = {};
#pragma unroll
      for (int ks = 0; ks < kC / 16; ++ks) {
        uint32_t a[4];
        frag_a(a, sTb, kLdT, mt * 16, ks * 16, g, tq);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          uint32_t b0, b1;
          frag_b_trans(b0, b1, skb, kLdB, (nb + j) * 8, ks * 16, lane);
          mma_bf16_16816(aw[j], a, b0, b1);
          frag_b_trans(b0, b1, svb, kLdB, (nb + j) * 8, ks * 16, lane);
          mma_bf16_16816(au[j], a, b0, b1);
        }
      }
      // staged in shared memory (w over the k rows, dead since beta e^gamma k; u over A / T and T bf16 once every
      // warp's products are done), then written in 16-byte rows
      __nv_bfloat16* stw = sk;                                        // [C][kLdB]
      float* stu = sA;                                                // [C][kD + 8]
#pragma unroll
      for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int t = mt * 16 + g + 8 * hf, d = (nb + j) * 8 + 2 * tq;
          *reinterpret_cast<uint32_t*>(stw + t * kLdB + d) = pack_bf16x2(aw[j][2 * hf], aw[j][2 * hf + 1]);
        }
      __syncthreads();
#pragma unroll
      for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int t = mt * 16 + g + 8 * hf, d = (nb + j) * 8 + 2 * tq;
          *reinterpret_cast<float2*>(stu + t * (kD + 8) + d) = make_float2(au[j][2 * hf], au[j][2 * hf + 1]);
        }
      __syncthreads();
#pragma unroll
      for (int i = 0; i < kC * (kD / 8) / 256; ++i) {
        const int e = tid + i * 256, t = e / (kD / 8), c8 = (e % (kD / 8)) * 8;
        *reinterpret_cast<uint4*>(ws.w + t * kD + c8) = *reinterpret_cast<const uint4*>(stw + t * kLdB + c8);
      }
#pragma unroll
      for (int i = 0; i < kC * (kD / 4) / 256; ++i) {
        const int e = tid + i * 256, t = e / (kD / 4), c4 = (e % (kD / 4)) * 4;
        *reinterpret_cast<uint4*>(ws.u + t * kD + c4) = *reinterpret_cast<const uint4*>(stu + t * (kD + 8) + c4);
      }
    }
    WYF_PSTAMP(4);
    __syncthreads();   // this item's buffers and A / T space free for the next item
    if (it + gridDim.x < items) issue_q(it + gridDim.x);
    else cp_async_commit();
  }
  cp_async_wait<0>();
}

// ------------------------------------------------------------------------------------------------- scan + out
// Block per (v-head, 32 state rows), chunks in order (the RTX scan's mapping and arithmetic), and each chunk's output
// columns of the block computed in the block from the values the RTX scan hands to its out kernel through the
// workspace: S0 hi (shi, already staged for v_new) and v_new^T (svn), with P = (Q K^T) o M from the prep kernel and
// the q A-fragments from global memory; the products, their order and the epilogue are the out kernel's, so the
// output is its value. No S0 / v_new^T round trip through DRAM, no out kernel.
#ifdef FRT_WYF_STAMPS
// diagnostic build only: per block and chunk, globaltimer at the chunk's phase boundaries (thread 0, after syncs)
__device__ unsigned long long g_wyf_stamps[32 * 8 * 16 * 8];
__device__ __forceinline__ void wyf_stamp(int h, int sl, int c, int k) {
  if (threadIdx.x == 0 && c < 16) {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    g_wyf_stamps[((h * 8 + sl) * 16 + c) * 8 + k] = t;
  }
}
#define WYF_STAMP(k) wyf_stamp(h, blockIdx.x, c, k)
#else
#define WYF_STAMP(k)
#endif

template <int VB>   // state rows per block: 32 (2 v-tiles of 16) or 16
__global__ void __launch_bounds__(256) gdn_wyf_scan_out_kernel(const __grid_constant__ WyArgs p) {
  constexpr int VT = VB / 16, NJ = VB / 16, KT = 2 * VT, LdU = VB + 4;
  extern __shared__ __align__(16) uint8_t smem[];
  __nv_bfloat16* sw = reinterpret_cast<__nv_bfloat16*>(smem);   // [C][kLdB] w
  __nv_bfloat16* skT = sw + kC * kLdB;                           // [C][kLdB] k rows (region [D][kLdT])
  __nv_bfloat16* shi = skT + kD * kLdT;                          // [Vb][kLdB] S0 hi
  __nv_bfloat16* slo = shi + VB * kLdB;                         // [Vb][kLdB] S0 lo
  __nv_bfloat16* dhi = slo + VB * kLdB;                         // [Vb][kLdT] (D v_new)^T hi
  __nv_bfloat16* dlo = dhi + VB * kLdT;                         // [Vb][kLdT] lo
  __nv_bfloat16* svn = dlo + VB * kLdT;                         // [Vb][kLdT] v_new^T (bf16)
  __nv_bfloat16* sP = svn + VB * kLdT;                          // [C][kLdT] P
  __nv_bfloat16* sq = sP + kC * kLdT;                           // [C][kLdB] q rows of the chunk
  float* su = reinterpret_cast<float*>(sq + kC * kLdB);          // [C][LdU] u slice
  float* sg = su + kC * LdU;                                    // [C]
  // blockIdx.x = slice, so a head's slices are launched together and read its chunk operands (w, k^T, P, q) while
  // they are in L2: one DRAM read per head instead of one per slice (Thor's L2 does not hold a layer's workspace)
  const int h = blockIdx.y, vb = blockIdx.x * VB, tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
  const int sm_ = warp % VT, sn0 = (warp / VT) * KT;   // state tiles: v rows sm_*16 (+g, +8), k cols (sn0 + j)*8
  const int khead = h / (p.vh / p.kh);
  const int mt = warp >> 1;                          // v_new / output rows mt * 16 + g (+ 8)
  float* st = p.state + ((size_t)h * kD + vb) * kD;
  auto load_wug = [&](int c) {   // w, the u slice, gamma and the q rows of chunk c (zero past its rows)
    const WsPtr ws = ws_at(p, h, c);
    const int r0 = c * kC, n = min(kC, p.R - r0);
#pragma unroll
    for (int i = 0; i < kC * (kD / 8) / 256; ++i) {
      const int e = tid + i * 256, t = e / (kD / 8), c8 = (e % (kD / 8)) * 8;
      cp_async16(sw + t * kLdB + c8, ws.w + t * kD + c8);
      if (t < n)
        cp_async16(sq + t * kLdB + c8, p.qk16 + (size_t)(r0 + t) * 2 * p.kh * kD + (size_t)khead * kD + c8);
      else
        *reinterpret_cast<uint4*>(sq + t * kLdB + c8) = make_uint4(0u, 0u, 0u, 0u);
    }
#pragma unroll
    for (int i = 0; i < kC * (VB / 4) / 256; ++i) {
      const int e = tid + i * 256, t = e / (VB / 4), c4 = (e % (VB / 4)) * 4;
      cp_async16(su + t * LdU + c4, ws.u + t * kD + vb + c4);
    }
    if (tid < kC / 4) cp_async16(sg + tid * 4, ws.gam + tid * 4);
    cp_async_commit();
  };
  auto load_k = [&](int c) {   // k rows (zero past the chunk's rows) and P of chunk c
    const WsPtr ws = ws_at(p, h, c);
    const int r0 = c * kC, n = min(kC, p.R - r0);
#pragma unroll
    for (int i = 0; i < kC * (kD / 8) / 256; ++i) {
      const int e = tid + i * 256, t = e / (kD / 8), c8 = (e % (kD / 8)) * 8;
      if (t < n)
        cp_async16(skT + t * kLdB + c8, p.qk16 + (size_t)(r0 + t) * 2 * p.kh * kD + (size_t)(p.kh + khead) * kD + c8);
      else
        *reinterpret_cast<uint4*>(skT + t * kLdB + c8) = make_uint4(0u, 0u, 0u, 0u);
    }
#pragma unroll
    for (int i = 0; i < kC * (kC / 8) / 256; ++i) {
      const int e = tid + i * 256, t = e / (kC / 8), c8 = (e % (kC / 8)) * 8;
      cp_async16(sP + t * kLdT + c8, ws.P + t * kC + c8);
    }
    cp_async_commit();
  };
  pdl_wait();
  float S[KT][4];
#pragma unroll
  for (int j = 0; j < KT; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e)
      S[j][e] = st[(sm_ * 16 + g + (e >= 2 ? 8 : 0)) * kD + (sn0 + j) * 8 + 2 * tq + (e & 1)];
  load_wug(0);
  load_k(0);
  for (int c = 0; c < p.nchunks; ++c) {
    const int r0 = c * kC, n = min(kC, p.R - r0);
    WYF_STAMP(0);
    // S0 -> hi / lo smem rows [v][k]
#pragma unroll
    for (int j = 0; j < KT; ++j)
#pragma unroll
      for (int e = 0; e < 4; e += 2) {
        const int vv = sm_ * 16 + g + (e >= 2 ? 8 : 0), kk = (sn0 + j) * 8 + 2 * tq;
        const __nv_bfloat16 h0 = __float2bfloat16_rn(S[j][e]), h1 = __float2bfloat16_rn(S[j][e + 1]);
        __nv_bfloat162 hh; hh.x = h0; hh.y = h1;
        *reinterpret_cast<__nv_bfloat162*>(shi + vv * kLdB + kk) = hh;
        *reinterpret_cast<uint32_t*>(slo + vv * kLdB + kk) =
            pack_bf16x2(S[j][e] - __bfloat162float(h0), S[j][e + 1] - __bfloat162float(h1));
      }
    cp_async_wait<1>();          // w, u, gamma, q of this chunk (the k^T / P group may still be in flight)
    __syncthreads();
    WYF_STAMP(1);
    // v_new = u - w S0^T [C x Vb]: warp -> m-tile warp / 2, n-tiles (warp % 2) * 2 + 0..1; the output's Q S0^T
    // (same rows / columns, S0 hi) as independent accumulators in the same loop (each in its own k order)
    float eg[2];                 // e^gamma of the output rows (sg is overwritten by the next chunk's loads)
    float aq[NJ][4] = {};
    {
      float acc[NJ][4] = {};
#pragma unroll
      for (int ks = 0; ks < kD / 16; ++ks) {
        uint32_t a[4], qf[4];
        frag_a(a, sw, kLdB, mt * 16, ks * 16, g, tq);
        frag_a(qf, sq, kLdB, mt * 16, ks * 16, g, tq);
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
          const int n0 = ((warp & 1) * NJ + j) * 8;
          uint32_t b0, b1;
          frag_b(b0, b1, shi, kLdB, n0, ks * 16, g, tq);
          mma_bf16_16816(acc[j], a, b0, b1);
          mma_bf16_16816(aq[j], qf, b0, b1);
          frag_b(b0, b1, slo, kLdB, n0, ks * 16, g, tq);
          mma_bf16_16816(acc[j], a, b0, b1);
        }
      }
      WYF_STAMP(6);
      const float gC = sg[n - 1];
      const int t0 = mt * 16 + g;
      const float dec0 = t0 < n ? expf(gC - sg[t0]) : 0.f, dec1 = t0 + 8 < n ? expf(gC - sg[t0 + 8]) : 0.f;
#pragma unroll
      for (int j = 0; j < NJ; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int t = t0 + (e >= 2 ? 8 : 0), vv = ((warp & 1) * NJ + j) * 8 + 2 * tq + (e & 1);
          const float x = t < n ? su[t * LdU + vv] - acc[j][e] : 0.f;
          const float dx = t < n ? x * (e >= 2 ? dec1 : dec0) : 0.f;
          const __nv_bfloat16 hi = __float2bfloat16_rn(dx);
          dhi[vv * kLdT + t] = hi;
          dlo[vv * kLdT + t] = __float2bfloat16_rn(dx - __bfloat162float(hi));
          svn[vv * kLdT + t] = __float2bfloat16_rn(x);
        }
      eg[0] = expf(sg[mt * 16 + g]);
      eg[1] = expf(sg[mt * 16 + g + 8]);
    }
    const float eC = expf(sg[n - 1]);
    WYF_STAMP(7);
    __syncthreads();             // w / u / gamma consumed; v_new staged
    if (c + 1 < p.nchunks) load_wug(c + 1);
    else cp_async_commit();    // keep the group count: the wait below must cover this chunk's k^T / P
    WYF_STAMP(2);
    cp_async_wait<1>();          // k^T and P of this chunk
    __syncthreads();
    WYF_STAMP(3);
    // O[:, vb .. vb + Vb - 1] = e^gamma (Q S0^T) + P v_new: warp -> m-tile warp / 2, n-tiles (warp % 2) * 2 + j
    {
      float ap[NJ][4] = {};
#pragma unroll
      for (int ks = 0; ks < kC / 16; ++ks) {
        uint32_t a[4];
        frag_a(a, sP, kLdT, mt * 16, ks * 16, g, tq);
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
          uint32_t b0, b1;
          frag_b(b0, b1, svn, kLdT, ((warp & 1) * NJ + j) * 8, ks * 16, g, tq);
          mma_bf16_16816(ap[j], a, b0, b1);
        }
      }
#pragma unroll
      for (int j = 0; j < NJ; ++j)
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int t = mt * 16 + g + 8 * hf, d = vb + ((warp & 1) * NJ + j) * 8 + 2 * tq;
          if (t >= n) continue;
          const float e_ = eg[hf];
          *reinterpret_cast<uint32_t*>(p.out + ((size_t)(r0 + t) * p.vh + h) * kD + d) =
              pack_bf16x2(e_ * aq[j][2 * hf] + ap[j][2 * hf], e_ * aq[j][2 * hf + 1] + ap[j][2 * hf + 1]);
        }
    }
    WYF_STAMP(4);
    // S <- e^gamma_C S0 + (D v_new)^T K
#pragma unroll
    for (int j = 0; j < KT; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) S[j][e] *= eC;
#pragma unroll
    for (int ks = 0; ks < kC / 16; ++ks) {
      uint32_t ah[4], al[4];
      frag_a(ah, dhi, kLdT, sm_ * 16, ks * 16, g, tq);
      frag_a(al, dlo, kLdT, sm_ * 16, ks * 16, g, tq);
#pragma unroll
      for (int j = 0; j < KT; ++j) {
        uint32_t b0, b1;
        frag_b_trans(b0, b1, skT, kLdB, (sn0 + j) * 8, ks * 16, lane);   // K[t][d]: the k^T fragment
        mma_bf16_16816(S[j], ah, b0, b1);
        mma_bf16_16816(S[j], al, b0, b1);
      }
    }
    __syncthreads();             // k^T, P, D v_new, v_new, S0 consumed
    WYF_STAMP(5);
    if (c + 1 < p.nchunks) load_k(c + 1);
    else cp_async_commit();
  }
  cp_async_wait<0>();
#pragma unroll
  for (int j = 0; j < KT; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e)
      st[(sm_ * 16 + g + (e >= 2 ? 8 : 0)) * kD + (sn0 + j) * 8 + 2 * tq + (e & 1)] = S[j][e];
}

template <int VB>
constexpr size_t scan_out_smem() {
  return (2 * kC * kLdB + kD * kLdT + 2 * VB * kLdB + 3 * VB * kLdT + kC * kLdT) * 2 + (kC * (VB + 4) + kC) * 4;
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

extern "C" size_t frt_hy_gdn_wyf_ws_bytes(int R, int vh) {
  return (size_t)vh * ((R + kC - 1) / kC) * kWsChunk;
}

// As frt_hy_gdn_recur_wy16 (same arguments and values), in two kernels: prep (+ P), then scan + output.
// ab_rs: ab's per-column scales applied on load (or null)
extern "C" int frt_hy_gdn_recur_wyf(const void* qk16, const void* v, int ldv, const void* ab, int lda, int ab_lo,
                                    const float* neg_exp_a, const float* dt_bias, float* state, void* out, int R,
                                    int kh, int vh, void* ws, const float* ab_rs, cudaStream_t s, int pdl) {
  if (R < 1 || vh % kh || !ws) return 1;
  // state rows per scan block: 32 (128 blocks, 2 per SM) or 16 (256 blocks, 3 per SM: 467 -> 646 us per layer at
  // 920 rows, the per-chunk chain does not shorten and the shared operands are read twice as often); env FRT_HY_WYF_VB
  static const int vb = [] { const char* e = std::getenv("FRT_HY_WYF_VB"); return e && std::atoi(e) == 16 ? 16 : 32; }();
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(gdn_wyf_prep_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kPrepSmem);
    cudaFuncSetAttribute(gdn_wyf_scan_out_kernel<16>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         (int)scan_out_smem<16>());
    cudaFuncSetAttribute(gdn_wyf_scan_out_kernel<32>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         (int)scan_out_smem<32>());
    attr = true;
  }
  WyArgs p{(const __nv_bfloat16*)v, ldv, (const __nv_bfloat16*)ab, lda, ab_lo, neg_exp_a, dt_bias, state,
           (__nv_bfloat16*)out, (uint8_t*)ws, R, kh, vh, (R + kC - 1) / kC, (const __nv_bfloat16*)qk16, ab_rs};
  static const int prep_blocks = [] {   // two per SM (persistent)
    int dev = 0, sms = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    return 2 * sms;
  }();
  int rc = rc_of(launch_k(gdn_wyf_prep_kernel, dim3(std::min(prep_blocks, vh * p.nchunks)), dim3(256), kPrepSmem, s,
                          pdl, p));
  if (rc) return rc;
  if (vb == 32)
    return rc_of(launch_k(gdn_wyf_scan_out_kernel<32>, dim3(kD / 32, vh), dim3(256), scan_out_smem<32>(), s, pdl, p));
  return rc_of(launch_k(gdn_wyf_scan_out_kernel<16>, dim3(kD / 16, vh), dim3(256), scan_out_smem<16>(), s, pdl, p));
}

#ifdef FRT_WYF_STAMPS
extern "C" int frt_hy_wyf_stamps(void* host, int bytes) {
  return (int)cudaMemcpyFromSymbol(host, g_wyf_stamps, bytes);
}
extern "C" int frt_hy_wyf_prep_stamps(void* host, int bytes) {
  return (int)cudaMemcpyFromSymbol(host, g_wyf_prep_stamps, bytes);
}
#endif
