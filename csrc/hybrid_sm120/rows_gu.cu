// SPDX-License-Identifier: Apache-2.0
//
// Decode-size gate|up projection straight into the MLP activation: act[r][c] = bf16(bf16(bf16(silu(g)) * u) * pqs[c])
// with g, u the rows GEMM's BF16 outputs of gate row c and up row I + c (NVFP4 weights, BF16 activations, R <= 8).
//
// The rows GEMM (rows_gemm.cu) runs one 16-row tile per block and writes the 2I gate|up outputs, then a SiLU kernel
// reads them back. Here a block takes gate rows 16 pt .. +15 AND up rows I + 16 pt .. +15, so the thread that
// finishes an output holds both g and u of its channel and writes act directly (no gate|up round trip, no SiLU
// launch). Everything else is the rows GEMM's arithmetic at its 1-tile-per-block shape, hence the same bits:
// 8 warps split the K chunks (128 bytes per row) exactly as KSPLIT = 8 does there, each warp runs its chunks in
// order (mma.m16n8k16 over the exactly dequantized BF16 weights, same k permutation), the partials meet in warp
// order, and the epilogue rounds g = bf16(acc * scale_gate), u = bf16(acc * scale_up) before the SiLU of
// silu_mul_scale_kernel.
//
// Memory: a warp issues all its weight chunks (2 at K = 4096) before computing; the E4M3 block scales come from the
// units copy of the weight (frt_hy_repack_fp4: [tile][64-element unit][16 rows][4], contiguous per tile), so a warp's
// scale reads cover whole sectors (the 128 x 4 tiled layout of the checkpoint scales uses a quarter of each sector).
#include <algorithm>
#include <cstdlib>

#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/hybrid_sm120.h"
#include "hybrid_sm120/launch.cuh"

namespace frt_hybrid {
namespace {

constexpr int kWarps = 8, kThreads = 256, kMaxC = 2;

struct GuParams {
  const uint8_t* w;          // [2I][K/2]: gate rows 0 .. I - 1, up rows I .. 2I - 1
  const uint8_t* usf;        // units scales: [2I / 16][K / 64][16][4]
  const __nv_bfloat16* x;    // [R][ldx]
  int ldx;
  int R, I, K;
  float sg, su;              // segment scales of the gate and up rows
  const __nv_bfloat16* pqs;  // [I] (AWQ pre-quant scale of the next linear) or null
  __nv_bfloat16* act;        // [R][lda]
  int lda;
  const __nv_bfloat16* nw;   // persistent form with the RMSNorm in front: x is the residual stream, nw its weight
  float eps, offset;
};

// normalized activations in shared memory: 16 bytes of padding per 64 elements, so the 4 lanes of a quad (64
// elements apart) hit different banks
__host__ __device__ __forceinline__ int xs_pos(int k) { return k + (k >> 6) * 8; }

// k-steps 2j, 2j+1 of a chunk from the lane's 32 bytes of rows g (A) and g + 8 (B): rows_gemm.cu decode<NVFP4>
__device__ __forceinline__ void decode4(const uint4 (&wa)[2], const uint4 (&wb)[2], uint32_t sa, uint32_t sb, int j,
                                        uint32_t a[2][4]) {
  const uint32_t* A = reinterpret_cast<const uint32_t*>(wa);
  const uint32_t* B = reinterpret_cast<const uint32_t*>(wb);
  uint32_t ra[4], rb[4];
  e2m1x8_to_bf16x2(A[j], ra);
  e2m1x8_to_bf16x2(B[j], rb);
  const float fa = e4m3_to_f32((sa >> (8 * (j >> 1))) & 0xFF), fb = e4m3_to_f32((sb >> (8 * (j >> 1))) & 0xFF);
  const uint32_t ma = pack_bf16x2(fa, fa), mb = pack_bf16x2(fb, fb);
  a[0][0] = bf16x2_mul(ra[0], ma); a[0][1] = bf16x2_mul(rb[0], mb);
  a[0][2] = bf16x2_mul(ra[1], ma); a[0][3] = bf16x2_mul(rb[1], mb);
  a[1][0] = bf16x2_mul(ra[2], ma); a[1][1] = bf16x2_mul(rb[2], mb);
  a[1][2] = bf16x2_mul(ra[3], ma); a[1][3] = bf16x2_mul(rb[3], mb);
}

template <int NT>
__global__ void __launch_bounds__(kThreads, 2) rows_gu_kernel(const __grid_constant__ GuParams p) {
  __shared__ float red[kWarps][2][NT * 128];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, l = lane & 3;
  const int pt = blockIdx.x;
  const size_t rowbytes = (size_t)p.K / 2;
  const int chunks = (int)(rowbytes / 128);
  const int per = chunks / kWarps, extra = chunks % kWarps;
  const int c0 = warp * per + min(warp, extra), nc = per + (warp < extra ? 1 : 0);
  const uint8_t* pg = p.w + (size_t)(16 * pt + g) * rowbytes + (size_t)c0 * 128 + 32 * l;
  const uint8_t* pu = pg + (size_t)p.I * rowbytes;
  const int units = p.K / 64;
  const uint8_t* sgp = p.usf + (size_t)pt * units * 64 + g * 4;
  const uint8_t* sup = p.usf + (size_t)(p.I / 16 + pt) * units * 64 + g * 4;
  // all of this warp's weight chunks and scales in flight before anything waits (static data: before pdl_wait)
  uint4 wg[kMaxC][2][2], wu[kMaxC][2][2];
  uint32_t sg[kMaxC][2], su[kMaxC][2];
#pragma unroll
  for (int c = 0; c < kMaxC; ++c) {
    if (c < nc) {
      const size_t o = (size_t)c * 128;
      wg[c][0][0] = ldg_stream(pg + o); wg[c][0][1] = ldg_stream(pg + o + 16);
      wg[c][1][0] = ldg_stream(pg + 8 * rowbytes + o); wg[c][1][1] = ldg_stream(pg + 8 * rowbytes + o + 16);
      wu[c][0][0] = ldg_stream(pu + o); wu[c][0][1] = ldg_stream(pu + o + 16);
      wu[c][1][0] = ldg_stream(pu + 8 * rowbytes + o); wu[c][1][1] = ldg_stream(pu + 8 * rowbytes + o + 16);
      const size_t uo = (size_t)((c0 + c) * 4 + l) * 64;
      sg[c][0] = __ldg(reinterpret_cast<const uint32_t*>(sgp + uo));
      sg[c][1] = __ldg(reinterpret_cast<const uint32_t*>(sgp + uo + 32));
      su[c][0] = __ldg(reinterpret_cast<const uint32_t*>(sup + uo));
      su[c][1] = __ldg(reinterpret_cast<const uint32_t*>(sup + uo + 32));
    }
  }
  pdl_wait();
  const __nv_bfloat16* xr[NT];
#pragma unroll
  for (int n = 0; n < NT; ++n) xr[n] = p.x + (size_t)min(n * 8 + g, p.R - 1) * p.ldx + (size_t)c0 * 256 + 64 * l;
  float cg[NT][4], cu[NT][4];
#pragma unroll
  for (int n = 0; n < NT; ++n) cg[n][0] = cg[n][1] = cg[n][2] = cg[n][3] = cu[n][0] = cu[n][1] = cu[n][2] = cu[n][3] = 0.f;
#pragma unroll
  for (int c = 0; c < kMaxC; ++c) {
    if (c < nc) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        uint4 xv[NT];
#pragma unroll
        for (int n = 0; n < NT; ++n) xv[n] = __ldg(reinterpret_cast<const uint4*>(xr[n] + (size_t)c * 256 + 8 * j));
        uint32_t a[2][4];
        decode4(wg[c][0], wg[c][1], sg[c][0], sg[c][1], j, a);
#pragma unroll
        for (int n = 0; n < NT; ++n) {
          mma_bf16_16816(cg[n], a[0], xv[n].x, xv[n].y);
          mma_bf16_16816(cg[n], a[1], xv[n].z, xv[n].w);
        }
        decode4(wu[c][0], wu[c][1], su[c][0], su[c][1], j, a);
#pragma unroll
        for (int n = 0; n < NT; ++n) {
          mma_bf16_16816(cu[n], a[0], xv[n].x, xv[n].y);
          mma_bf16_16816(cu[n], a[1], xv[n].z, xv[n].w);
        }
      }
    }
  }
#pragma unroll
  for (int n = 0; n < NT; ++n)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      red[warp][0][(n * 4 + e) * 32 + lane] = cg[n][e];
      red[warp][1][(n * 4 + e) * 32 + lane] = cu[n][e];
    }
  __syncthreads();
  for (int idx = threadIdx.x; idx < NT * 128; idx += kThreads) {
    float vg = 0.f, vu = 0.f;
#pragma unroll
    for (int k = 0; k < kWarps; ++k) {
      vg += red[k][0][idx];
      vu += red[k][1][idx];
    }
    const int n = idx / 128, e = (idx / 32) & 3, ln = idx & 31;
    const int ch = 16 * pt + (ln >> 2) + (e >= 2 ? 8 : 0);
    const int tk = n * 8 + 2 * (ln & 3) + (e & 1);
    if (tk < p.R) {
      const float gv = round_bf16(vg * p.sg), uv = round_bf16(vu * p.su);
      const float s = round_bf16(gv / (1.f + expf(-gv)));
      const float m = round_bf16(s * uv);
      p.act[(size_t)tk * p.lda + ch] = __float2bfloat16_rn(p.pqs ? m * bf2f(p.pqs[ch]) : m);
    }
  }
}

// Persistent form (R <= 8): gridDim.x blocks walk units of 8 channels (one mma tile = gate rows c .. c + 7 as rows
// 0 .. 7 and up rows I + c .. as rows 8 .. 15: an output row's accumulation does not depend on its tile mates, so
// the values are those above), prefetching the next unit's weights and scales while the current one computes and
// finishes; the per-unit merge uses a double-buffered shared array.
template <bool NORM>
__global__ void __launch_bounds__(kThreads, 2) rows_gu_persist_kernel(const __grid_constant__ GuParams p) {
  __shared__ float red[2][kWarps][128];
  extern __shared__ __align__(16) __nv_bfloat16 xs[];   // NORM: [R][xs_pos(K)]
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, l = lane & 3;
  const size_t rowbytes = (size_t)p.K / 2;
  const int chunks = (int)(rowbytes / 128);
  const int per = chunks / kWarps, extra = chunks % kWarps;
  const int c0 = warp * per + min(warp, extra), nc = per + (warp < extra ? 1 : 0);
  const int units = p.K / 64, nunit = p.I / 8;
  uint4 wcur[kMaxC][2][2], wnxt[kMaxC][2][2];   // [chunk][gate row g | up row g][16-byte half]
  uint32_t scur[kMaxC][2], snxt[kMaxC][2];
  auto load_unit = [&](int un, uint4 (&w)[kMaxC][2][2], uint32_t (&sc)[kMaxC][2]) {
    const int ch = un * 8 + g;                       // channel of this lane's rows
    const uint8_t* pg = p.w + (size_t)ch * rowbytes + (size_t)c0 * 128 + 32 * l;
    const uint8_t* pu = pg + (size_t)p.I * rowbytes;
    // scales: units copy rows are the checkpoint's 16-row tiles
    const uint8_t* sgp = p.usf + (size_t)(ch >> 4) * units * 64 + (ch & 15) * 4;
    const uint8_t* sup = p.usf + (size_t)((p.I + ch) >> 4) * units * 64 + ((p.I + ch) & 15) * 4;
#pragma unroll
    for (int c = 0; c < kMaxC; ++c) {
      if (c < nc) {
        const size_t o = (size_t)c * 128;
        w[c][0][0] = ldg_stream(pg + o); w[c][0][1] = ldg_stream(pg + o + 16);
        w[c][1][0] = ldg_stream(pu + o); w[c][1][1] = ldg_stream(pu + o + 16);
        const size_t uo = (size_t)((c0 + c) * 4 + l) * 64;
        sc[c][0] = __ldg(reinterpret_cast<const uint32_t*>(sgp + uo));
        sc[c][1] = __ldg(reinterpret_cast<const uint32_t*>(sup + uo));
      }
    }
  };
  int un = blockIdx.x;
  if (un < nunit) load_unit(un, wcur, scur);
  constexpr int kPer = 20;   // rmsnorm_kernel<20> (rows_ops.cu): thread t sums columns t, t + 256, .. in order
  float wv[NORM ? kPer : 1];
  if constexpr (NORM) {
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
      const int c = threadIdx.x + i * 256;
      wv[i] = c < p.K ? p.offset + bf2f(p.nw[c]) : 0.f;
    }
  }
  pdl_wait();
  const int xrow = NORM ? xs_pos(p.K) : p.ldx;
  if constexpr (NORM) {   // out = bf16(x * rsqrt(mean(x^2) + eps) * (offset + w)), each block for itself
    float* rn = &red[0][0][0];
    for (int r = 0; r < p.R; ++r) {
      float v[kPer], ss = 0.f;
#pragma unroll
      for (int i = 0; i < kPer; ++i) {
        const int c = threadIdx.x + i * 256;
        v[i] = c < p.K ? bf2f(p.x[(size_t)r * p.ldx + c]) : 0.f;
        ss += v[i] * v[i];
      }
      ss = warp_sum(ss);
      __syncthreads();
      if (lane == 0) rn[warp] = ss;
      __syncthreads();
      float b = 0.f;
#pragma unroll
      for (int i = 0; i < kWarps; ++i) b += rn[i];
      const float inv = rsqrtf(b / p.K + p.eps);
#pragma unroll
      for (int i = 0; i < kPer; ++i) {
        const int c = threadIdx.x + i * 256;
        if (c < p.K) xs[(size_t)r * xrow + xs_pos(c)] = __float2bfloat16_rn(v[i] * inv * wv[i]);
      }
    }
    __syncthreads();
  }
  const __nv_bfloat16* xr = (NORM ? xs : p.x) + (size_t)min(g, p.R - 1) * xrow + (NORM ? xs_pos(c0 * 256 + 64 * l)
                                                                                          : c0 * 256 + 64 * l);
  for (int it = 0; un < nunit; ++it, un += gridDim.x) {
    const int nx = un + gridDim.x;
    if (nx < nunit) load_unit(nx, wnxt, snxt);
    float cc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int c = 0; c < kMaxC; ++c) {
      if (c < nc) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          // NORM: xs_pos(k0 + 256 c + 8 j) = xs_pos(k0) + 288 c + 8 j (k0 = 256 c0 + 64 l; 8 j < 64)
          const uint4 xv = NORM ? *reinterpret_cast<const uint4*>(xr + c * 288 + 8 * j)
                                : __ldg(reinterpret_cast<const uint4*>(xr + (size_t)c * 256 + 8 * j));
          uint32_t a[2][4];
          decode4(wcur[c][0], wcur[c][1], scur[c][0], scur[c][1], j, a);
          mma_bf16_16816(cc, a[0], xv.x, xv.y);
          mma_bf16_16816(cc, a[1], xv.z, xv.w);
        }
      }
    }
    float* rb = &red[it & 1][0][0];
#pragma unroll
    for (int e = 0; e < 4; ++e) rb[warp * 128 + e * 32 + lane] = cc[e];
    __syncthreads();
    if (threadIdx.x < 64) {   // (e in {0, 1}, lane): gate at e, up at e + 2 -> channel un * 8 + gg, token 2 ll + e
      const int e = threadIdx.x >> 5, ln = threadIdx.x & 31;
      float vg = 0.f, vu = 0.f;
#pragma unroll
      for (int k = 0; k < kWarps; ++k) {
        vg += rb[k * 128 + e * 32 + ln];
        vu += rb[k * 128 + (e + 2) * 32 + ln];
      }
      const int ch = un * 8 + (ln >> 2), tk = 2 * (ln & 3) + e;
      if (tk < p.R) {
        const float gv = round_bf16(vg * p.sg), uv = round_bf16(vu * p.su);
        const float s = round_bf16(gv / (1.f + expf(-gv)));
        const float m = round_bf16(s * uv);
        p.act[(size_t)tk * p.lda + ch] = __float2bfloat16_rn(p.pqs ? m * bf2f(p.pqs[ch]) : m);
      }
    }
    // the other red buffer is free again before it is written (two iterations on), by this barrier
#pragma unroll
    for (int c = 0; c < kMaxC; ++c) {
      wcur[c][0][0] = wnxt[c][0][0]; wcur[c][0][1] = wnxt[c][0][1];
      wcur[c][1][0] = wnxt[c][1][0]; wcur[c][1][1] = wnxt[c][1][1];
      scur[c][0] = snxt[c][0]; scur[c][1] = snxt[c][1];
    }
  }
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

// blocks per SM of the persistent form (0: one block per 16-channel pair tile); env FRT_HY_GU_PERSIST
static int g_gu_persist = getenv("FRT_HY_GU_PERSIST") ? atoi(getenv("FRT_HY_GU_PERSIST")) : 2;
extern "C" void frt_hy_set_gu_persist(int per_sm) { g_gu_persist = per_sm; }

// gate|up with the RMSNorm in front (persistent form, R <= 4): x = the residual stream rows, norm_w / eps / offset
// those of frt_hy_rmsnorm; the normalized rows are those of rmsnorm_kernel (each block computes them for itself)
extern "C" int frt_hy_rows_gu_norm(const void* w, const void* units_sf, const void* x, int ldx, int R, int I, int K,
                                   float scale_gate, float scale_up, const void* pqs, void* act, int lda,
                                   const void* norm_w, float eps, float offset, cudaStream_t s, int pdl) {
  if (R < 1 || R > 4 || I % 8 || K % 256 || K > 256 * 20 || (K / 256 + kWarps - 1) / kWarps > kMaxC || ldx % 8)
    return 1;
  GuParams p{(const uint8_t*)w, (const uint8_t*)units_sf, (const __nv_bfloat16*)x, ldx, R, I, K, scale_gate,
             scale_up, (const __nv_bfloat16*)pqs, (__nv_bfloat16*)act, lda, (const __nv_bfloat16*)norm_w, eps, offset};
  static int sms = 0;
  if (!sms) cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
  const int blocks = std::min(2 * sms, I / 8);
  const size_t smem = (size_t)R * xs_pos(K) * 2;
  return rc_of(launch_k(rows_gu_persist_kernel<true>, dim3(blocks), dim3(kThreads), smem, s, pdl, p));
}

extern "C" int frt_hy_rows_gu(const void* w, const void* units_sf, const void* x, int ldx, int R, int I, int K,
                              float scale_gate, float scale_up, const void* pqs, void* act, int lda, cudaStream_t s,
                              int pdl) {
  if (R < 1 || R > 16 || I % 16 || K % 256 || (K / 256 + kWarps - 1) / kWarps > kMaxC || ldx % 8) return 1;
  GuParams p{(const uint8_t*)w, (const uint8_t*)units_sf, (const __nv_bfloat16*)x, ldx, R, I, K, scale_gate,
             scale_up, (const __nv_bfloat16*)pqs, (__nv_bfloat16*)act, lda, nullptr, 0.f, 0.f};
  const int persist = g_gu_persist;
  if (R <= 8 && persist > 0) {
    static int sms = 0;
    if (!sms) cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    const int blocks = std::min(persist * sms, I / 8);
    return rc_of(launch_k(rows_gu_persist_kernel<false>, dim3(blocks), dim3(kThreads), 0, s, pdl, p));
  }
  if (R <= 8) return rc_of(launch_k(rows_gu_kernel<1>, dim3(I / 16), dim3(kThreads), 0, s, pdl, p));
  return rc_of(launch_k(rows_gu_kernel<2>, dim3(I / 16), dim3(kThreads), 0, s, pdl, p));
}
