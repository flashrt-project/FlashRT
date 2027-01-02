// SPDX-License-Identifier: Apache-2.0
//
// Attention prep (q / k RMSNorm, rotary, q out, k / v into the cache) for long row counts: the values of
// csrc/hybrid_sm110/attn_prep_rows.cu, a warp to four rows of one head instead of a block to one row at a time.
//
// There a thread holds one column, so every row costs a block four barriers and a trip through shared memory. Here a lane
// holds eight columns and a warp a whole row: the mean square is the same tree of additions (a butterfly over each 32
// columns, then the eight sums in order) taken through shuffles for four rows at once, and the rotation fetches its
// partner columns from the lane four on.
#include "hybrid_sm100/long_rows.h"
#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/launch.cuh"

namespace frt_hybrid {
namespace {

constexpr int kD = 256, kRot = 64, kNR = 4;   // columns of a head, rotated columns, rows of a warp

struct AttnPrepLong {
  const __nv_bfloat16* qkv;
  int ldq;
  const __nv_bfloat16* q_norm;
  const __nv_bfloat16* k_norm;
  __nv_bfloat16* q_out;
  __nv_bfloat16* k_cache;
  __nv_bfloat16* v_cache;
  const int* kv_len;
  const int* pos3;
  const int* pos_base;
  const float* inv_freq;
  const float* rs;   // per-column scales of qkv applied on load (the deferred frt_hy_rowscale_bf16), or null
  int heads, kv_heads, R;
  float eps;
};

__device__ __forceinline__ void unpack8(uint4 v, float x[8]) {
  x[0] = bf16lo(v.x); x[1] = bf16hi(v.x); x[2] = bf16lo(v.y); x[3] = bf16hi(v.y);
  x[4] = bf16lo(v.z); x[5] = bf16hi(v.z); x[6] = bf16lo(v.w); x[7] = bf16hi(v.w);
}
// bf16(x rs), rounded two values at a time (the packed conversion: the bits of round_bf16 at a fraction of its cost)
__device__ __forceinline__ void scale8(float x[8], const float rs[8]) {
#pragma unroll
  for (int k = 0; k < 8; k += 2) {
    const uint32_t p = pack_bf16x2(x[k] * rs[k], x[k + 1] * rs[k + 1]);
    x[k] = bf16lo(p);
    x[k + 1] = bf16hi(p);
  }
}

// 1 / rms of kNR rows, a lane holding columns 8 lane .. + 7: block_sum8 of a thread a column, bit for bit
__device__ __forceinline__ void rms_inv(const float (&x)[kNR][8], float eps, float (&inv)[kNR]) {
  const int lane = threadIdx.x & 31;
  const bool hi = lane & 2, od = lane & 1;
  float c[kNR];
#pragma unroll
  for (int n = 0; n < kNR; ++n) {
    float a[4], b[2];
#pragma unroll
    for (int k = 0; k < 4; ++k) {   // columns 16 apart
      const float lo = x[n][k] * x[n][k], up = x[n][4 + k] * x[n][4 + k];
      const float r = __shfl_xor_sync(0xffffffffu, hi ? lo : up, 2);
      a[k] = __fadd_rn(hi ? up : lo, r);
    }
#pragma unroll
    for (int k = 0; k < 2; ++k) {   // 8 apart
      const float r = __shfl_xor_sync(0xffffffffu, od ? a[k] : a[2 + k], 1);
      b[k] = __fadd_rn(od ? a[2 + k] : a[k], r);
    }
    float v = __fadd_rn(hi ? b[1] : b[0], __shfl_xor_sync(0xffffffffu, hi ? b[0] : b[1], 2));   // 4 apart
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));                                          // 2 apart
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 2));                                          // 1 apart
    c[n] = v;   // the sum of columns 32 (lane / 4) .. + 31
  }
  const int h = lane & 3;             // lane h of every four adds up row h
  const float mine = h == 0 ? c[0] : h == 1 ? c[1] : h == 2 ? c[2] : c[3];
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) s = __fadd_rn(s, __shfl_sync(0xffffffffu, mine, 4 * i + h));
  const float v = rsqrtf(__fadd_rn(s / (float)kD, eps));
#pragma unroll
  for (int n = 0; n < kNR; ++n) inv[n] = __shfl_sync(0xffffffffu, v, n);
}

// block (head or key head, 32 rows)
__global__ void __launch_bounds__(256) attn_prep_long_kernel(const __grid_constant__ AttnPrepLong p) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, hh = blockIdx.x;
  const bool is_q = hh < p.heads;
  const int h = is_q ? hh : hh - p.heads;
  const int col = (is_q ? h * 2 * kD : p.heads * 2 * kD + h * kD) + 8 * lane;
  const int vcol = p.heads * 2 * kD + (p.kv_heads + h) * kD + 8 * lane;
  const int r0 = (blockIdx.y * 8 + warp) * kNR;
  float wn[8], rs[8], rv[8];
  unpack8(*reinterpret_cast<const uint4*>((is_q ? p.q_norm : p.k_norm) + 8 * lane), wn);
#pragma unroll
  for (int k = 0; k < 8; ++k) wn[k] = 1.f + wn[k];
  const float freq = p.inv_freq[lane];
  if (p.rs) {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      rs[k] = p.rs[col + k];
      rv[k] = is_q ? 1.f : p.rs[vcol + k];
    }
  }
  pdl_wait();
  if (r0 >= p.R) return;
  uint4 xw[kNR], vw[kNR];
  int pos[kNR];
  const int slot0 = is_q ? 0 : *p.kv_len, pos0 = p.pos3 ? 0 : *p.pos_base;
#pragma unroll
  for (int n = 0; n < kNR; ++n) {
    const int r = min(r0 + n, p.R - 1);   // (rows past the last repeat it and are not written)
    xw[n] = *reinterpret_cast<const uint4*>(p.qkv + (size_t)r * p.ldq + col);
    if (!is_q) vw[n] = *reinterpret_cast<const uint4*>(p.qkv + (size_t)r * p.ldq + vcol);
    pos[n] = p.pos3 ? p.pos3[r * 3 + lane % 3] : pos0 + r;
  }
  float x[kNR][8], inv[kNR];
#pragma unroll
  for (int n = 0; n < kNR; ++n) {
    unpack8(xw[n], x[n]);
    if (p.rs) scale8(x[n], rs);
  }
  rms_inv(x, p.eps, inv);
#pragma unroll
  for (int n = 0; n < kNR; ++n) {
    const int r = r0 + n;
    uint32_t y[4];
#pragma unroll
    for (int k = 0; k < 4; ++k)
      y[k] = pack_bf16x2(__fmul_rn(__fmul_rn(x[n][2 * k], inv[n]), wn[2 * k]), __fmul_rn(__fmul_rn(x[n][2 * k + 1], inv[n]), wn[2 * k + 1]));
    // the rotation of columns 0 .. 63, lanes 0 .. 7: a column and the one 32 on with the frequency they share
    float cn, sn;
    sincosf(__fmul_rn((float)pos[n], freq), &sn, &cn);
    const uint32_t cs = pack_bf16x2(cn, sn);
    const bool low = (lane & 4) == 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint32_t o = __shfl_xor_sync(0xffffffffu, y[k], 4);
      const uint32_t c0 = __shfl_sync(0xffffffffu, cs, (8 * (lane & 3) + 2 * k) & 31);
      const uint32_t c1 = __shfl_sync(0xffffffffu, cs, (8 * (lane & 3) + 2 * k + 1) & 31);
      const float m0 = __fmul_rn(bf16hi(c0), bf16lo(o)), m1 = __fmul_rn(bf16hi(c1), bf16hi(o));
      const uint32_t t = pack_bf16x2(fmaf(bf16lo(y[k]), bf16lo(c0), low ? -m0 : m0), fmaf(bf16hi(y[k]), bf16lo(c1), low ? -m1 : m1));
      if (lane < kRot / 8) y[k] = t;
    }
    if (r >= p.R) break;
    const uint4 out = make_uint4(y[0], y[1], y[2], y[3]);
    if (is_q) {
      *reinterpret_cast<uint4*>(p.q_out + ((size_t)r * p.heads + h) * kD + 8 * lane) = out;
    } else {
      const size_t at = ((size_t)(slot0 + r) * p.kv_heads + h) * kD + 8 * lane;
      *reinterpret_cast<uint4*>(p.k_cache + at) = out;
      uint4 v = vw[n];
      if (p.rs) {
        float f[8];
        unpack8(v, f);
        scale8(f, rv);
        v = make_uint4(pack_bf16x2(f[0], f[1]), pack_bf16x2(f[2], f[3]), pack_bf16x2(f[4], f[5]), pack_bf16x2(f[6], f[7]));
      }
      *reinterpret_cast<uint4*>(p.v_cache + at) = v;
    }
  }
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

extern "C" int frt_hy_attn_prep_long(const void* qkv, int ldq, const void* q_norm, const void* k_norm, void* q_out,
                                     void* k_cache, void* v_cache, const int* kv_len, const int* pos3,
                                     const int* pos_base, const float* inv_freq, int R, int heads, int kv_heads, int D,
                                     int rot, float eps, const float* rs, cudaStream_t s, int pdl) {
  if (D != kD || rot != kRot || R < 1) return 1;
  if ((((uintptr_t)qkv | (uintptr_t)q_norm | (uintptr_t)k_norm | (uintptr_t)q_out | (uintptr_t)k_cache | (uintptr_t)v_cache) & 15) ||
      ldq % 8)
    return 2;
  const AttnPrepLong p{(const __nv_bfloat16*)qkv, ldq, (const __nv_bfloat16*)q_norm, (const __nv_bfloat16*)k_norm,
                       (__nv_bfloat16*)q_out, (__nv_bfloat16*)k_cache, (__nv_bfloat16*)v_cache, kv_len, pos3, pos_base,
                       inv_freq, rs, heads, kv_heads, R, eps};
  return rc_of(launch_k(attn_prep_long_kernel, dim3(heads + kv_heads, (R + 31) / 32), dim3(256), 0, s, pdl, p));
}
