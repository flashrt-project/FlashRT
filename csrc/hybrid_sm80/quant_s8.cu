// SPDX-License-Identifier: Apache-2.0
//
// Operands of the INT8 long-row GEMM (frt_hy_gemm_s8) from BF16 rows.
//
// A row of activations holds a few channels far above the rest (in the normalized residual stream one channel
// carries most of a row's energy), so one INT8 scale per row would leave the others a couple of levels. The G = 32
// channels of largest magnitude over the call's rows form a second group with its own row scales:
//
//   frt_hy_s8_select   cmax[k] = max over the rows of |x[r][k]|; the G largest (ties: the lower channel) -> idx[G]
//                      (ascending channels) and flag[k] = place in idx + 1 for them, 0 for the others
//   frt_hy_s8_quant    per row: s = max |x| over the unflagged channels / 127, xq = rint(x * (127 / max)) clamped to
//                      [-127, 127] with the flagged channels 0; the same for the row's G flagged values -> xo, xos
//   frt_hy_s8_outlier_weights
//                      the weights of the G channels, from the weight's K-major BF16 image wt[K][N]: per output row n
//                      s = max over the group / 127, wo[n][G] INT8, wos[n] = s * scale[n]
//   frt_hy_s8_outlier_weights_packed
//                      the same from the weight's own codes in K-major order (a quarter to a half of the image's bytes)
//
// A zero maximum gives scale 0 and codes 0. Deterministic: maxima and exact comparisons only.
#include <algorithm>

#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/hybrid_sm120.h"
#include "hybrid_sm120/launch.cuh"
#include "hybrid_sm80/hybrid_sm80.h"

namespace frt_hybrid {
namespace {

constexpr int kG = 32;

__global__ void zero_u32_kernel(uint32_t* p, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) p[i] = 0;
}

constexpr int kBands = 4;   // row bands per column strip (blocks along y)

// block (strip of 256 columns, row band): thread (chunk c of 8 columns, class q of 8) takes the band's rows
// r = q mod 8; the eight classes of a chunk meet in shared memory and one thread per chunk merges the band into cmax
// with an atomic max per column (non-negative floats order as their bits; kBands writers per column)
__global__ void __launch_bounds__(256) colmax_kernel(const __nv_bfloat16* __restrict__ x, int ldx, int R, int K,
                                                     uint32_t* __restrict__ cmax) {
  __shared__ uint32_t part[8][32][8];
  const int c = threadIdx.x & 31, q = threadIdx.x >> 5;
  const int k = (blockIdx.x * 32 + c) * 8;
  const int rows = (R + kBands - 1) / kBands, r0 = blockIdx.y * rows, r1 = min(R, r0 + rows);
  uint32_t lo[4] = {0, 0, 0, 0}, hi[4] = {0, 0, 0, 0};   // the float bits of |x| of the 8 columns
  if (k < K) {
    for (int r = r0 + q; r < r1; r += 8) {
      const uint4 v = *reinterpret_cast<const uint4*>(x + (size_t)r * ldx + k);
      const uint32_t* w = reinterpret_cast<const uint32_t*>(&v);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        lo[e] = max(lo[e], (w[e] & 0x7fffu) << 16);
        hi[e] = max(hi[e], w[e] & 0x7fff0000u);
      }
    }
  }
#pragma unroll
  for (int e = 0; e < 4; ++e) { part[q][c][2 * e] = lo[e]; part[q][c][2 * e + 1] = hi[e]; }
  __syncthreads();
  if (q == 0 && k < K) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      uint32_t m = part[0][c][e];
#pragma unroll
      for (int i = 1; i < 8; ++i) m = max(m, part[i][c][e]);
      if (k + e < K) atomicMax(cmax + k + e, m);
    }
  }
}

// One block. The keys are the BF16 magnitudes (15 bits). The G largest, ties to the lower channel: a histogram of the
// top 12 key bits, then of the low 3 inside the bin where the count from the top passes G, give the threshold key T
// and the number of entries above it; a prefix sum over the threads (which own ascending channel ranges) places the
// entries above T and the first G - above entries equal to T in channel order: idx [G] ascending, flag [K] = place + 1.
__global__ void __launch_bounds__(1024) top_kernel(const uint32_t* __restrict__ cmax, int K, int G,
                                                   int* __restrict__ idx, uint8_t* __restrict__ flag) {
  __shared__ int hist[4096];
  __shared__ int coarse[64];
  __shared__ int hist2[8];
  __shared__ int wtot[32];
  __shared__ int sh[4];   // bin of the threshold, entries above it, threshold key, ties to take
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int c = (K + 1023) / 1024, k0 = tid * c, k1 = min(K, k0 + c);
  for (int i = tid; i < 4096; i += 1024) hist[i] = 0;
  if (tid < 8) hist2[tid] = 0;
  __syncthreads();
  for (int k = k0; k < k1; ++k) atomicAdd(hist + (cmax[k] >> 19), 1);
  __syncthreads();
  if (tid < 64) {
    int t = 0;
#pragma unroll 8
    for (int i = 0; i < 64; ++i) t += hist[tid * 64 + i];
    coarse[tid] = t;
  }
  __syncthreads();
  if (tid == 0) {
    int above = 0, grp = 63;
    while (grp > 0 && above + coarse[grp] < G) above += coarse[grp--];
    int bin = grp * 64 + 63;
    while (bin > grp * 64 && above + hist[bin] < G) above += hist[bin--];
    sh[0] = bin; sh[1] = above;
  }
  __syncthreads();
  const int bin = sh[0];
  for (int k = k0; k < k1; ++k)
    if ((int)(cmax[k] >> 19) == bin) atomicAdd(hist2 + ((cmax[k] >> 16) & 7), 1);
  __syncthreads();
  if (tid == 0) {
    int above = sh[1], low = 7;
    while (low > 0 && above + hist2[low] < G) above += hist2[low--];
    sh[1] = above; sh[2] = (bin << 3) | low; sh[3] = G - above;
  }
  __syncthreads();
  const int T = sh[2], need = sh[3];
  int cnt = 0;   // own entries above T (low half), equal to T (high half)
  for (int k = k0; k < k1; ++k) {
    const int key = (int)(cmax[k] >> 16);
    cnt += (key > T) + ((key == T) << 16);
  }
  // exclusive prefix over the threads
  int incl = cnt;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += v;
  }
  if (lane == 31) wtot[warp] = incl;
  __syncthreads();
  if (warp == 0) {
    int v = wtot[lane];
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int u = __shfl_up_sync(0xffffffffu, v, o);
      if (lane >= o) v += u;
    }
    wtot[lane] = v - wtot[lane];   // exclusive: the warps before
  }
  __syncthreads();
  const int before = wtot[warp] + incl - cnt;
  int a = before & 0xffff, t = before >> 16;
  for (int k = k0; k < k1; ++k) {
    const int key = (int)(cmax[k] >> 16);
    int place = -1;
    if (key > T) place = a++ + min(t, need);
    else if (key == T) { if (t < need) place = a + t; ++t; }
    flag[k] = (uint8_t)(place + 1);
    if (place >= 0) idx[place] = k;
  }
}

// one block per row
__global__ void __launch_bounds__(256) quant_kernel(const __nv_bfloat16* __restrict__ x, int ldx, int K,
                                                    const uint8_t* __restrict__ flag, const int* __restrict__ idx,
                                                    int8_t* __restrict__ xq, int ldq, float* __restrict__ xs,
                                                    int8_t* __restrict__ xo, float* __restrict__ xos) {
  __shared__ float red[8], red2[8];
  __shared__ float inv_sh[2];
  const int r = blockIdx.x, tid = threadIdx.x;
  const __nv_bfloat16* row = x + (size_t)r * ldx;
  float mx = 0.f;
  for (int k = tid * 8; k < K; k += 256 * 8) {
    const uint4 v = *reinterpret_cast<const uint4*>(row + k);
    const unsigned long long f = *reinterpret_cast<const unsigned long long*>(flag + k);
    const uint32_t* w = reinterpret_cast<const uint32_t*>(&v);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      if (!((f >> (16 * e)) & 0xff)) mx = fmaxf(mx, fabsf(bf16lo(w[e])));
      if (!((f >> (16 * e + 8)) & 0xff)) mx = fmaxf(mx, fabsf(bf16hi(w[e])));
    }
  }
  float mo = 0.f, vo = 0.f;
  if (tid < kG) {
    vo = bf2f(row[idx[tid]]);
    mo = fabsf(vo);
  }
  mx = warp_max(mx);
  mo = warp_max(mo);
  if ((tid & 31) == 0) { red[tid >> 5] = mx; red2[tid >> 5] = mo; }
  __syncthreads();
  if (tid == 0) {
    float a = 0.f, b = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { a = fmaxf(a, red[i]); b = fmaxf(b, red2[i]); }
    xs[r] = a / 127.f;
    xos[r] = b / 127.f;
    inv_sh[0] = a > 0.f ? 127.f / a : 0.f;
    inv_sh[1] = b > 0.f ? 127.f / b : 0.f;
  }
  __syncthreads();
  const float inv = inv_sh[0], invo = inv_sh[1];
  for (int k = tid * 8; k < K; k += 256 * 8) {
    const uint4 v = *reinterpret_cast<const uint4*>(row + k);
    const unsigned long long f = *reinterpret_cast<const unsigned long long*>(flag + k);
    const uint32_t* w = reinterpret_cast<const uint32_t*>(&v);
    unsigned long long out = 0;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float val = (e & 1) ? bf16hi(w[e >> 1]) : bf16lo(w[e >> 1]);
      int q = __float2int_rn(__fmul_rn(val, inv));
      q = max(-127, min(127, q));
      if ((f >> (8 * e)) & 0xff) q = 0;
      out |= (unsigned long long)(uint8_t)(int8_t)q << (8 * e);
    }
    *reinterpret_cast<unsigned long long*>(xq + (size_t)r * ldq + k) = out;
  }
  if (tid < kG) {
    int q = __float2int_rn(__fmul_rn(vo, invo));
    xo[(size_t)r * kG + tid] = (int8_t)max(-127, min(127, q));
  }
}

// one thread per output row n: the G weights of the group from the K-major image
__global__ void __launch_bounds__(256) outlier_weights_kernel(const __nv_bfloat16* __restrict__ wt, int N,
                                                              const int* __restrict__ idx,
                                                              const float* __restrict__ scale,
                                                              int8_t* __restrict__ wo, float* __restrict__ wos) {
  const int n = blockIdx.x * 256 + threadIdx.x;
  if (n >= N) return;
  float v[kG];
  float mx = 0.f;
#pragma unroll
  for (int c = 0; c < kG; ++c) {
    v[c] = bf2f(wt[(size_t)idx[c] * N + n]);
    mx = fmaxf(mx, fabsf(v[c]));
  }
  const float inv = mx > 0.f ? 127.f / mx : 0.f;
  uint32_t out[kG / 4];
#pragma unroll
  for (int c = 0; c < kG / 4; ++c) out[c] = 0;
#pragma unroll
  for (int c = 0; c < kG; ++c) {
    int q = __float2int_rn(__fmul_rn(v[c], inv));
    q = max(-127, min(127, q));
    out[c >> 2] |= (uint32_t)(uint8_t)(int8_t)q << (8 * (c & 3));
  }
#pragma unroll
  for (int c = 0; c < kG / 4; ++c) reinterpret_cast<uint32_t*>(wo + (size_t)n * kG)[c] = out[c];
  wos[n] = __fmul_rn(mx / 127.f, scale ? scale[n] : 1.f);
}

// E2M1 code (bit 3 = sign) -> FP32: 0, .5, 1, 1.5, 2, 3, 4, 6
__device__ __forceinline__ float e2m1_to_f32(uint32_t c) {
  const float m = __uint_as_float((c & 7u) << 22) * 0x1p126f;
  return (c & 8u) ? -m : m;
}

// The same from the weight's own codes in K-major order (FMT: FRT_HY_NVFP4 codes ct[K/2][N], low nibble = even
// column, with the block scales st[K/16][N]; FRT_HY_FP8 ct[K][N]). code value x block scale is exact in FP32 and is
// the value the BF16 image holds.
template <int FMT>
__global__ void __launch_bounds__(256) outlier_weights_packed_kernel(const uint8_t* __restrict__ ct,
                                                                     const uint8_t* __restrict__ st, int N,
                                                                     const int* __restrict__ idx,
                                                                     const float* __restrict__ scale,
                                                                     int8_t* __restrict__ wo, float* __restrict__ wos) {
  const int n = blockIdx.x * 256 + threadIdx.x;
  if (n >= N) return;
  float v[kG];
  float mx = 0.f;
#pragma unroll
  for (int c = 0; c < kG; ++c) {
    const int k = idx[c];
    if (FMT == FRT_HY_NVFP4) {
      const uint32_t code = (ct[(size_t)(k >> 1) * N + n] >> (4 * (k & 1))) & 15u;
      v[c] = __fmul_rn(e2m1_to_f32(code), e4m3_to_f32(st[(size_t)(k >> 4) * N + n]));
    } else {
      v[c] = e4m3_to_f32(ct[(size_t)k * N + n]);
    }
    mx = fmaxf(mx, fabsf(v[c]));
  }
  const float inv = mx > 0.f ? 127.f / mx : 0.f;
  uint32_t out[kG / 4];
#pragma unroll
  for (int c = 0; c < kG / 4; ++c) out[c] = 0;
#pragma unroll
  for (int c = 0; c < kG; ++c) {
    int q = __float2int_rn(__fmul_rn(v[c], inv));
    q = max(-127, min(127, q));
    out[c >> 2] |= (uint32_t)(uint8_t)(int8_t)q << (8 * (c & 3));
  }
#pragma unroll
  for (int c = 0; c < kG / 4; ++c) reinterpret_cast<uint32_t*>(wo + (size_t)n * kG)[c] = out[c];
  wos[n] = __fmul_rn(mx / 127.f, scale ? scale[n] : 1.f);
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

extern "C" int frt_hy_s8_select(const void* x, int ldx, int R, int K, uint32_t* cmax, int* idx, uint8_t* flag,
                                cudaStream_t s) {
  if (R < 1 || K < kG || K > 65535 || K % 8 || ldx % 8 || (reinterpret_cast<uintptr_t>(x) & 15)) return 1;
  int rc = rc_of(launch_k(zero_u32_kernel, dim3((K + 1023) / 1024), dim3(1024), 0, s, 0, cmax, K));
  if (rc) return rc;
  rc = rc_of(launch_k(colmax_kernel, dim3((K + 255) / 256, kBands), dim3(256), 0, s, 0, (const __nv_bfloat16*)x, ldx,
                      R, K, cmax));
  if (rc) return rc;
  return rc_of(launch_k(top_kernel, dim3(1), dim3(1024), 0, s, 0, cmax, K, kG, idx, flag));
}

extern "C" int frt_hy_s8_quant(const void* x, int ldx, int R, int K, const uint8_t* flag, const int* idx, void* xq,
                               int ldq, float* xs, void* xo, float* xos, cudaStream_t s) {
  if (R < 1 || K < kG || K % 8 || ldx % 8 || ldq % 8 || (reinterpret_cast<uintptr_t>(x) & 15) ||
      (reinterpret_cast<uintptr_t>(flag) & 7) || (reinterpret_cast<uintptr_t>(xq) & 7))
    return 1;
  return rc_of(launch_k(quant_kernel, dim3(R), dim3(256), 0, s, 0, (const __nv_bfloat16*)x, ldx, K, flag, idx,
                        (int8_t*)xq, ldq, xs, (int8_t*)xo, xos));
}

extern "C" int frt_hy_s8_outlier_weights(const void* wt, int N, const int* idx, const float* scale, void* wo,
                                         float* wos, cudaStream_t s) {
  if (N < 1 || (reinterpret_cast<uintptr_t>(wo) & 3)) return 1;
  return rc_of(launch_k(outlier_weights_kernel, dim3((N + 255) / 256), dim3(256), 0, s, 0, (const __nv_bfloat16*)wt,
                        N, idx, scale, (int8_t*)wo, wos));
}

extern "C" int frt_hy_s8_outlier_weights_packed(const void* ct, const void* st, int format, int N, const int* idx,
                                                const float* scale, void* wo, float* wos, cudaStream_t s) {
  if (N < 1 || (reinterpret_cast<uintptr_t>(wo) & 3)) return 1;
  const dim3 grid((N + 255) / 256), block(256);
  const uint8_t *c = (const uint8_t*)ct, *t = (const uint8_t*)st;
  if (format == FRT_HY_NVFP4) {
    if (!t) return 1;
    return rc_of(launch_k(outlier_weights_packed_kernel<FRT_HY_NVFP4>, grid, block, 0, s, 0, c, t, N, idx, scale,
                          (int8_t*)wo, wos));
  }
  if (format == FRT_HY_FP8)
    return rc_of(launch_k(outlier_weights_packed_kernel<FRT_HY_FP8>, grid, block, 0, s, 0, c, t, N, idx, scale,
                          (int8_t*)wo, wos));
  if (format == FRT_HY_BF16) return frt_hy_s8_outlier_weights(ct, N, idx, scale, wo, wos, s);
  return 1;
}
