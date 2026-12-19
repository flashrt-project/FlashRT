// SPDX-License-Identifier: Apache-2.0
//
// Gated DeltaNet over long COMMIT runs (prefill), chunk-parallel WY form in three kernels (the decomposition of the
// FLA chunk kernels that GDN serving stacks use), BF16 tensor cores with FP32 accumulation:
//   prep (block per v-head x chunk, all chunks in parallel):
//     gamma = cumsum(g); A[t][i] = beta_t e^(gamma_t - gamma_i) (k_t . k_i) (i < t); T = (I + A)^-1;
//     w = T diag(beta e^gamma) K  [C x Dk],  u = T diag(beta) V  [C x Dv]
//   scan (block per v-head x 32 state rows, chunks in order; the only sequential part):
//     v_new = u - w S0^T;  S <- e^gamma_C S0 + (diag(e^(gamma_C - gamma)) v_new)^T K
//   out (block per v-head x chunk, in parallel): O = diag(e^gamma) Q S0^T + (Q K^T o M) v_new,
//     M[t][i] = e^(gamma_t - gamma_i) for i <= t.
// Precision (the error band is that of the serving runtime's multi-row path, which rounds q / k to BF16): q, k, T,
// w, beta V, P and the per-chunk state used by the output in BF16; u and v_new in FP32; the recurrent state FP32 in
// registers, multiplied as BF16 hi + lo (two passes) so the carried state keeps ~16 significant bits per product.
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
};

// workspace per (v-head h, chunk c): w bf16 [C][D] | u f32 [C][D] | kT bf16 [D][C] | gamma f32 [C] |
//   S0 bf16 [D(v)][D(k)] | vnT bf16 [D(v)][C]
constexpr size_t kWsW = (size_t)kC * kD * 2, kWsU = (size_t)kC * kD * 4, kWsK = (size_t)kD * kC * 2;
constexpr size_t kWsG = kC * 4, kWsS = (size_t)kD * kD * 2, kWsV = (size_t)kD * kC * 2;
constexpr size_t kWsChunk = kWsW + kWsU + kWsK + kWsG + kWsS + kWsV;
struct WsPtr {
  __nv_bfloat16 *w, *kT, *S0, *vnT;
  float *u, *gam;
};
__device__ __forceinline__ WsPtr ws_at(const WyArgs& p, int h, int c) {
  uint8_t* b = p.ws + ((size_t)h * p.nchunks + c) * kWsChunk;
  WsPtr r;
  r.w = reinterpret_cast<__nv_bfloat16*>(b);
  r.u = reinterpret_cast<float*>(b + kWsW);
  r.kT = reinterpret_cast<__nv_bfloat16*>(b + kWsW + kWsU);
  r.gam = reinterpret_cast<float*>(b + kWsW + kWsU + kWsK);
  r.S0 = reinterpret_cast<__nv_bfloat16*>(b + kWsW + kWsU + kWsK + kWsG);
  r.vnT = reinterpret_cast<__nv_bfloat16*>(b + kWsW + kWsU + kWsK + kWsG + kWsS);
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

// ------------------------------------------------------------------------------------------------- prep
__global__ void __launch_bounds__(256) gdn_wy_prep_kernel(const __grid_constant__ WyArgs p) {
  extern __shared__ __align__(16) uint8_t smem[];
  __nv_bfloat16* sk = reinterpret_cast<__nv_bfloat16*>(smem);   // [C][kLdB] k
  __nv_bfloat16* skb = sk + kC * kLdB;                           // [C][kLdB] beta e^gamma k (region [D][kLdT])
  __nv_bfloat16* svb = skb + kD * kLdT;                          // [C][kLdB] beta v (region [D][kLdT])
  __nv_bfloat16* sTb = svb + kD * kLdT;                          // [C][kLdT] T (bf16, A operand)
  float* sA = reinterpret_cast<float*>(sTb + kC * kLdT);         // [C][C + 1] A
  float* sT = sA + kC * (kC + 1);                                // [C][C + 1] T
  float* sg = sT + kC * (kC + 1);                                // [C] gamma
  float* sb = sg + kC;                                           // [C] beta
  float* sc = sb + kC;                                           // [C] beta e^gamma
  float* sX = sc + kC;                                           // [3][16][17] off-diagonal partial products
  const int h = blockIdx.x, c = blockIdx.y, tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
  const int khead = h / (p.vh / p.kh);
  const int r0 = c * kC, n = min(kC, p.R - r0);
  const WsPtr ws = ws_at(p, h, c);
  pdl_wait();
  load_rows_bf16(p, r0, n, p.kh + khead, sk);
  if (tid < kC) {
    float gl = 0.f, b = 0.f;
    if (tid < n) {
      const __nv_bfloat16* abr = p.ab + (size_t)(r0 + tid) * p.lda;
      float a = bf2f(abr[h]), bb = bf2f(abr[p.vh + h]);
      if (p.ab_lo) { a += bf2f(abr[p.ab_lo + h]); bb += bf2f(abr[p.ab_lo + p.vh + h]); }
      const float xa = a + p.dt_bias[h];
      const float sp = xa > 20.f ? xa : log1pf(expf(xa));
      gl = p.neg_exp_a[h] * sp;
      b = round_bf16(1.f / (1.f + expf(-bb)));
    }
    sg[tid] = gl;
    sb[tid] = b;
  }
  for (int e = tid; e < kC * kC; e += 256) sT[(e / kC) * (kC + 1) + e % kC] = 0.f;
  __syncthreads();
  if (warp == 0) {
    float a0 = sg[2 * lane], a1 = sg[2 * lane + 1], s = a0 + a1;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const float y = __shfl_up_sync(0xffffffffu, s, o);
      if (lane >= o) s += y;
    }
    const float prev = s - (a0 + a1);
    sg[2 * lane] = prev + a0;
    sg[2 * lane + 1] = prev + a0 + a1;
    sc[2 * lane] = sb[2 * lane] * expf(prev + a0);
    sc[2 * lane + 1] = sb[2 * lane + 1] * expf(prev + a0 + a1);
  }
  // beta v: 16-byte loads of v rows (coalesced) into smem rows (the u product reads them transposed by ldmatrix)
  for (int e = tid; e < kC * (kD / 8); e += 256) {
    const int i = e / (kD / 8), d8 = (e % (kD / 8)) * 8;
    uint4 x = make_uint4(0, 0, 0, 0);
    if (i < n) x = *reinterpret_cast<const uint4*>(p.v + (size_t)(r0 + i) * p.ldv + h * kD + d8);
    const float bi = sb[i];
    *reinterpret_cast<uint4*>(svb + i * kLdB + d8) =
        make_uint4(pack_bf16x2(bi * bf16lo(x.x), bi * bf16hi(x.x)), pack_bf16x2(bi * bf16lo(x.y), bi * bf16hi(x.y)),
                   pack_bf16x2(bi * bf16lo(x.z), bi * bf16hi(x.z)), pack_bf16x2(bi * bf16lo(x.w), bi * bf16hi(x.w)));
  }
  __syncthreads();
  // beta e^gamma k into smem rows (read transposed by ldmatrix in the w product); k^T to the workspace, row i fastest
  // (coalesced global writes)
  for (int e = tid; e < kC * (kD / 8); e += 256) {
    const int i = e / (kD / 8), d8 = (e % (kD / 8)) * 8;
    const uint4 x = *reinterpret_cast<const uint4*>(sk + i * kLdB + d8);
    const float ci = sc[i];
    *reinterpret_cast<uint4*>(skb + i * kLdB + d8) =
        make_uint4(pack_bf16x2(ci * bf16lo(x.x), ci * bf16hi(x.x)), pack_bf16x2(ci * bf16lo(x.y), ci * bf16hi(x.y)),
                   pack_bf16x2(ci * bf16lo(x.z), ci * bf16hi(x.z)), pack_bf16x2(ci * bf16lo(x.w), ci * bf16hi(x.w)));
  }
  for (int e = tid; e < kD * (kC / 2); e += 256) {
    const int d = e / (kC / 2), i = (e % (kC / 2)) * 2;
    __nv_bfloat162 kk; kk.x = sk[i * kLdB + d]; kk.y = sk[(i + 1) * kLdB + d];
    *reinterpret_cast<__nv_bfloat162*>(ws.kT + d * kC + i) = kk;
  }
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
  // T = (I + A)^-1, blocked by 16. Diagonal blocks (warps 0-3): lane -> column j (lane % 16) and 8 rows (half
  // lane / 16); row il's sum is complete after step il - 1 and every later row adds its term at step il, so each
  // T[t][j] = -sum_{i=j}^{t-1} A[t][i] T[i][j] keeps its ascending-i fmaf chain (15 steps instead of a column's 120)
  if (warp < 4) {
    const int b0 = warp * 16, jl = lane & 15, j = b0 + jl, hs = (lane >> 4) * 8;
    float sacc[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) sacc[r] = 0.f;
#pragma unroll
    for (int il = 0; il < 15; ++il) {
      float mine = 0.f;
#pragma unroll
      for (int r = 0; r < 8; ++r)
        if (r == (il & 7)) mine = sacc[r];
      const float other = __shfl_xor_sync(0xffffffffu, mine, 16);
      const float tij = il == jl ? 1.f : -(((il >> 3) == (lane >> 4)) ? mine : other);
      if (il >= jl) {
#pragma unroll
        for (int r = 0; r < 8; ++r)
          if (hs + r > il) sacc[r] = fmaf(sA[(b0 + hs + r) * (kC + 1) + b0 + il], tij, sacc[r]);
      }
    }
    if (lane < 16) sT[j * (kC + 1) + j] = 1.f;
#pragma unroll
    for (int r = 0; r < 8; ++r)
      if (hs + r > jl) sT[(b0 + hs + r) * (kC + 1) + j] = -sacc[r];
  }
  __syncthreads();
  // off-diagonal block rows I: X_J = sum_{m=J*16}^{I*16-1} A_Im T_mJ, then T_IJ = -T_II X_J; thread -> (r, cc) of every
  // J < I, the J chains interleaved (each in ascending m)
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
  for (int e = tid; e < kC * kC / 2; e += 256) {
    const int t = e / (kC / 2), i = (e % (kC / 2)) * 2;
    *reinterpret_cast<uint32_t*>(sTb + t * kLdT + i) = pack_bf16x2(sT[t * (kC + 1) + i], sT[t * (kC + 1) + i + 1]);
  }
  if (tid < kC) ws.gam[tid] = sg[tid];
  __syncthreads();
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
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int t = mt * 16 + g + 8 * hf, d = (nb + j) * 8 + 2 * tq;
        *reinterpret_cast<uint32_t*>(ws.w + t * kD + d) = pack_bf16x2(aw[j][2 * hf], aw[j][2 * hf + 1]);
        *reinterpret_cast<float2*>(ws.u + t * kD + d) = make_float2(au[j][2 * hf], au[j][2 * hf + 1]);
      }
  }
}


// ------------------------------------------------------------------------------------------------- scan
__global__ void __launch_bounds__(256) gdn_wy_scan_kernel(const __grid_constant__ WyArgs p) {
  extern __shared__ __align__(16) uint8_t smem[];
  __nv_bfloat16* sw = reinterpret_cast<__nv_bfloat16*>(smem);   // [C][kLdB] w
  __nv_bfloat16* skT = sw + kC * kLdB;                           // [D][kLdT] k^T
  __nv_bfloat16* shi = skT + kD * kLdT;                          // [Vb][kLdB] S0 hi
  __nv_bfloat16* slo = shi + kVb * kLdB;                         // [Vb][kLdB] S0 lo
  __nv_bfloat16* dhi = slo + kVb * kLdB;                         // [Vb][kLdT] (D v_new)^T hi
  __nv_bfloat16* dlo = dhi + kVb * kLdT;                         // [Vb][kLdT] lo
  float* su = reinterpret_cast<float*>(dlo + kVb * kLdT);        // [C][kLdU] u slice
  float* sg = su + kC * kLdU;                                    // [C]
  const int h = blockIdx.x, vb = blockIdx.y * kVb, tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
  const int sm_ = warp & 1, sn0 = (warp >> 1) * 4;   // state tiles: v rows sm_*16 (+g, +8), k cols (sn0 + j)*8
  float* st = p.state + ((size_t)h * kD + vb) * kD;
  auto load_wug = [&](int c) {
    const WsPtr ws = ws_at(p, h, c);
    for (int e = tid; e < kC * (kD / 8); e += 256) {
      const int t = e / (kD / 8), c8 = (e % (kD / 8)) * 8;
      cp_async16(sw + t * kLdB + c8, ws.w + t * kD + c8);
    }
    for (int e = tid; e < kC * (kVb / 4); e += 256) {
      const int t = e / (kVb / 4), c4 = (e % (kVb / 4)) * 4;
      cp_async16(su + t * kLdU + c4, ws.u + t * kD + vb + c4);
    }
    if (tid < kC / 4) cp_async16(sg + tid * 4, ws.gam + tid * 4);
    cp_async_commit();
  };
  auto load_k = [&](int c) {
    const WsPtr ws = ws_at(p, h, c);
    for (int e = tid; e < kD * (kC / 8); e += 256) {
      const int d = e / (kC / 8), c8 = (e % (kC / 8)) * 8;
      cp_async16(skT + d * kLdT + c8, ws.kT + d * kC + c8);
    }
    cp_async_commit();
  };
  pdl_wait();
  float S[4][4];
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e)
      S[j][e] = st[(sm_ * 16 + g + (e >= 2 ? 8 : 0)) * kD + (sn0 + j) * 8 + 2 * tq + (e & 1)];
  load_wug(0);
  load_k(0);
  for (int c = 0; c < p.nchunks; ++c) {
    const int r0 = c * kC, n = min(kC, p.R - r0);
    const WsPtr ws = ws_at(p, h, c);
    // S0 -> hi / lo smem rows [v][k]; S0 hi -> workspace for the output kernel
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int e = 0; e < 4; e += 2) {
        const int vv = sm_ * 16 + g + (e >= 2 ? 8 : 0), kk = (sn0 + j) * 8 + 2 * tq;
        const __nv_bfloat16 h0 = __float2bfloat16_rn(S[j][e]), h1 = __float2bfloat16_rn(S[j][e + 1]);
        __nv_bfloat162 hh; hh.x = h0; hh.y = h1;
        *reinterpret_cast<__nv_bfloat162*>(shi + vv * kLdB + kk) = hh;
        *reinterpret_cast<uint32_t*>(slo + vv * kLdB + kk) =
            pack_bf16x2(S[j][e] - __bfloat162float(h0), S[j][e + 1] - __bfloat162float(h1));
        *reinterpret_cast<__nv_bfloat162*>(ws.S0 + (size_t)(vb + vv) * kD + kk) = hh;
      }
    cp_async_wait<1>();          // w, u, gamma of this chunk (the k^T group may still be in flight)
    __syncthreads();
    // v_new = u - w S0^T [C x Vb]: warp -> m-tile warp / 2, n-tiles (warp % 2) * 2 + 0..1
    {
      const int mt = warp >> 1;
      float acc[2][4] = {};
#pragma unroll
      for (int ks = 0; ks < kD / 16; ++ks) {
        uint32_t a[4];
        frag_a(a, sw, kLdB, mt * 16, ks * 16, g, tq);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int n0 = ((warp & 1) * 2 + j) * 8;
          uint32_t b0, b1;
          frag_b(b0, b1, shi, kLdB, n0, ks * 16, g, tq);
          mma_bf16_16816(acc[j], a, b0, b1);
          frag_b(b0, b1, slo, kLdB, n0, ks * 16, g, tq);
          mma_bf16_16816(acc[j], a, b0, b1);
        }
      }
      const float gC = sg[n - 1];
#pragma unroll
      for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int t = mt * 16 + g + (e >= 2 ? 8 : 0), vv = ((warp & 1) * 2 + j) * 8 + 2 * tq + (e & 1);
          const float x = t < n ? su[t * kLdU + vv] - acc[j][e] : 0.f;
          const float dx = t < n ? x * expf(gC - sg[t]) : 0.f;
          const __nv_bfloat16 hi = __float2bfloat16_rn(dx);
          dhi[vv * kLdT + t] = hi;
          dlo[vv * kLdT + t] = __float2bfloat16_rn(dx - __bfloat162float(hi));
          ws.vnT[(size_t)(vb + vv) * kC + t] = __float2bfloat16_rn(x);
        }
    }
    const float eC = expf(sg[n - 1]);
    __syncthreads();             // w / u / gamma consumed; v_new staged
    if (c + 1 < p.nchunks) load_wug(c + 1);
    else cp_async_commit();    // keep the group count: the wait below must cover this chunk's k^T
    cp_async_wait<1>();          // k^T of this chunk
    __syncthreads();
    // S <- e^gamma_C S0 + (D v_new)^T K
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) S[j][e] *= eC;
#pragma unroll
    for (int ks = 0; ks < kC / 16; ++ks) {
      uint32_t ah[4], al[4];
      frag_a(ah, dhi, kLdT, sm_ * 16, ks * 16, g, tq);
      frag_a(al, dlo, kLdT, sm_ * 16, ks * 16, g, tq);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint32_t b0, b1;
        frag_b(b0, b1, skT, kLdT, (sn0 + j) * 8, ks * 16, g, tq);
        mma_bf16_16816(S[j], ah, b0, b1);
        mma_bf16_16816(S[j], al, b0, b1);
      }
    }
    __syncthreads();             // k^T, D v_new consumed
    if (c + 1 < p.nchunks) load_k(c + 1);
    else cp_async_commit();
  }
  cp_async_wait<0>();
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e)
      st[(sm_ * 16 + g + (e >= 2 ? 8 : 0)) * kD + (sn0 + j) * 8 + 2 * tq + (e & 1)] = S[j][e];
}

// ------------------------------------------------------------------------------------------------- out
// Block per (v-head, chunk, half of Dv) (grid z = 2): each half recomputes P (Q K^T o M); the Q fragments come
// straight from global memory into registers (used by both products), S0's rows of the half are read into registers
// before P and stored over the K rows once P is done: 36 KB of shared memory, 2 blocks per SM (a whole-head block
// needs 97.5 KB: 1 block per SM, ~3 waves at 917 rows).
__global__ void __launch_bounds__(256, 2) gdn_wy_out2_kernel(const __grid_constant__ WyArgs p) {
  extern __shared__ __align__(16) uint8_t smem[];
  __nv_bfloat16* sk = reinterpret_cast<__nv_bfloat16*>(smem);   // [C][kLdB] k, then [64 v][kLdB] S0 rows of the half
  __nv_bfloat16* svn = sk + kC * kLdB;                           // [64 v][kLdT] v_new^T rows of the half
  __nv_bfloat16* sP = svn + 64 * kLdT;                           // [C][kLdT] P
  float* sg = reinterpret_cast<float*>(sP + kC * kLdT);          // [C]
  const int h = blockIdx.x, c = blockIdx.y, half = blockIdx.z, tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
  const int khead = h / (p.vh / p.kh);
  const int r0 = c * kC, n = min(kC, p.R - r0);
  const WsPtr ws = ws_at(p, h, c);
  const int vb = half * 64;
  pdl_wait();
  for (int e = tid; e < 64 * (kC / 8); e += 256) {
    const int d = e / (kC / 8), c8 = (e % (kC / 8)) * 8;
    cp_async16(svn + d * kLdT + c8, ws.vnT + (size_t)(vb + d) * kC + c8);
  }
  if (tid < kC / 4) cp_async16(sg + tid * 4, ws.gam + tid * 4);
  cp_async_commit();
  uint4 s0r[4];   // S0 rows vb .. vb + 63 (64 x 256 B): 4 x 16 B per thread, to shared memory after P
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int e = tid + i * 256, d = e / (kD / 8), c8 = (e % (kD / 8)) * 8;
    s0r[i] = *reinterpret_cast<const uint4*>(ws.S0 + (size_t)(vb + d) * kD + c8);
  }
  load_rows_bf16(p, r0, n, p.kh + khead, sk);
  const int mt = warp >> 1;
  uint32_t qa[kD / 16][4];   // A fragments of q rows mt * 16 + g (+ 8), as frag_a gives them from the staged rows
  {
    const int t0 = mt * 16 + g, t1 = t0 + 8;
#pragma unroll
    for (int ks = 0; ks < kD / 16; ++ks) {
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int col = ks * 16 + 2 * tq + 8 * hh;
        uint32_t x0 = 0u, x1 = 0u;
        const size_t o0 = (size_t)(r0 + t0) * 2 * p.kh * kD + (size_t)khead * kD + col;
        const size_t o1 = (size_t)(r0 + t1) * 2 * p.kh * kD + (size_t)khead * kD + col;
        if (t0 < n) x0 = *reinterpret_cast<const uint32_t*>(p.qk16 + o0);
        if (t1 < n) x1 = *reinterpret_cast<const uint32_t*>(p.qk16 + o1);
        qa[ks][2 * hh] = x0;
        qa[ks][2 * hh + 1] = x1;
      }
    }
  }
  cp_async_wait<0>();
  __syncthreads();
  // P = (Q K^T) o M -> bf16
  {
    float acc[4][4] = {};
#pragma unroll
    for (int ks = 0; ks < kD / 16; ++ks) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint32_t b0, b1;
        frag_b(b0, b1, sk, kLdB, ((warp & 1) * 4 + j) * 8, ks * 16, g, tq);
        mma_bf16_16816(acc[j], qa[ks], b0, b1);
      }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int e = 0; e < 4; e += 2) {
        const int t = mt * 16 + g + (e >= 2 ? 8 : 0), i = ((warp & 1) * 4 + j) * 8 + 2 * tq;
        const float m0 = (i <= t) ? expf(sg[t] - sg[i]) : 0.f, m1 = (i + 1 <= t) ? expf(sg[t] - sg[i + 1]) : 0.f;
        *reinterpret_cast<uint32_t*>(sP + t * kLdT + i) = pack_bf16x2(m0 * acc[j][e], m1 * acc[j][e + 1]);
      }
  }
  __syncthreads();   // k consumed: S0 rows of the half take its place
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int e = tid + i * 256, d = e / (kD / 8), c8 = (e % (kD / 8)) * 8;
    *reinterpret_cast<uint4*>(sk + d * kLdB + c8) = s0r[i];
  }
  __syncthreads();
  // O[:, vb .. vb + 63] = e^gamma (Q S0^T) + P v_new: warp -> m-tile warp / 2, n-tiles (warp % 2) * 4 + j
  const int nb = (warp & 1) * 4;
  float aq[4][4] = {}, ap[4][4] = {};
#pragma unroll
  for (int ks = 0; ks < kD / 16; ++ks) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      uint32_t b0, b1;
      frag_b(b0, b1, sk, kLdB, (nb + j) * 8, ks * 16, g, tq);
      mma_bf16_16816(aq[j], qa[ks], b0, b1);
    }
  }
#pragma unroll
  for (int ks = 0; ks < kC / 16; ++ks) {
    uint32_t a[4];
    frag_a(a, sP, kLdT, mt * 16, ks * 16, g, tq);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      uint32_t b0, b1;
      frag_b(b0, b1, svn, kLdT, (nb + j) * 8, ks * 16, g, tq);
      mma_bf16_16816(ap[j], a, b0, b1);
    }
  }
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int t = mt * 16 + g + 8 * hf, d = vb + (nb + j) * 8 + 2 * tq;
      if (t >= n) continue;
      const float eg = expf(sg[t]);
      *reinterpret_cast<uint32_t*>(p.out + ((size_t)(r0 + t) * p.vh + h) * kD + d) =
          pack_bf16x2(eg * aq[j][2 * hf] + ap[j][2 * hf], eg * aq[j][2 * hf + 1] + ap[j][2 * hf + 1]);
    }
}

constexpr size_t kPrepSmem = (kC * kLdB + 2 * kD * kLdT + kC * kLdT) * 2 + (2 * kC * (kC + 1) + 3 * kC + 3 * 16 * 17) * 4;
constexpr size_t kScanSmem = (kC * kLdB + kD * kLdT + 2 * kVb * kLdB + 2 * kVb * kLdT) * 2 + (kC * kLdU + kC) * 4;
constexpr size_t kOut2Smem = (kC * kLdB + 64 * kLdT + kC * kLdT) * 2 + kC * 4;
static_assert(kPrepSmem <= 101376 && kScanSmem <= 101376 && kOut2Smem <= 101376,
              "sm_120: <= 99 KB per block");

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

extern "C" size_t frt_hy_gdn_wy_ws_bytes(int R, int vh) {
  return (size_t)vh * ((R + kC - 1) / kC) * kWsChunk;
}

// q / k in BF16 (as gdn_conv_run writes them for this consumer)
extern "C" int frt_hy_gdn_recur_wy16(const void* qk16, const void* v, int ldv, const void* ab, int lda, int ab_lo,
                                     const float* neg_exp_a, const float* dt_bias, float* state, void* out, int R,
                                     int kh, int vh, void* ws, cudaStream_t s, int pdl) {
  if (R < 1 || vh % kh || !ws) return 1;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(gdn_wy_prep_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kPrepSmem);
    cudaFuncSetAttribute(gdn_wy_scan_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kScanSmem);
    attr = true;
  }
  WyArgs p{(const __nv_bfloat16*)v, ldv, (const __nv_bfloat16*)ab, lda, ab_lo, neg_exp_a, dt_bias, state,
           (__nv_bfloat16*)out, (uint8_t*)ws, R, kh, vh, (R + kC - 1) / kC, (const __nv_bfloat16*)qk16};
  int rc = rc_of(launch_k(gdn_wy_prep_kernel, dim3(vh, p.nchunks), dim3(256), kPrepSmem, s, pdl, p));
  if (rc) return rc;
  rc = rc_of(launch_k(gdn_wy_scan_kernel, dim3(vh, kD / kVb), dim3(256), kScanSmem, s, pdl, p));
  if (rc) return rc;
  return rc_of(launch_k(gdn_wy_out2_kernel, dim3(vh, p.nchunks, 2), dim3(256), kOut2Smem, s, pdl, p));
}
