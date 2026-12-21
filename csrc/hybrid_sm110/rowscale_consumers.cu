// SPDX-License-Identifier: Apache-2.0
//
// Readers of a per-row-scaled FP8 projection's output with the row scale applied on load (Thor). The long-row path
// writes the GEMM's BF16 product and frt_hy_rowscale_bf16 then rewrites it in place as bf16(y * rs[n]) (45 MB of
// traffic per layer at 920 rows); these kernels read the unscaled product and form the same bf16(y * rs[n]) when they
// load a value, so they see what they would have read after the rescale. Otherwise each is the hybrid library's
// kernel (gdn.cu gdn_conv_run_kernel / gdn_conv_state_kernel, rows_ops.cu gated_norm_kernel / attn_gate_kernel):
// same arithmetic, same values (the conv's SiLU of a BF16 value through silu_bf16, equal to the accurate form on every
// BF16 input). rs null: no scale (the original kernels' values).
#include "hybrid_sm120/common.cuh"
#include "hybrid_sm110/fast_silu.cuh"
#include "hybrid_sm120/hybrid_sm120.h"
#include "hybrid_sm120/launch.cuh"

namespace frt_hybrid {
namespace {

__device__ __forceinline__ float rs_on(float x, const float* rs, int col) { return rs ? round_bf16(x * rs[col]) : x; }
__device__ __forceinline__ __nv_bfloat16 rs_on_bf(__nv_bfloat16 x, const float* rs, int col) {
  return rs ? __float2bfloat16_rn(__bfloat162float(x) * rs[col]) : x;
}

template <int RW, typename QK>
__global__ void __launch_bounds__(128) conv_run_rs_kernel(const __nv_bfloat16* __restrict__ x, int ldx,
                                                          const float* __restrict__ rs,
                                                          const __nv_bfloat16* __restrict__ w,
                                                          const __nv_bfloat16* __restrict__ state,
                                                          QK* __restrict__ qk, __nv_bfloat16* __restrict__ vout,
                                                          int ldv, int R, int C, int kh) {
  const int grp = blockIdx.x, lane = threadIdx.x & 31;
  const int r0 = (blockIdx.y * 4 + (threadIdx.x >> 5)) * RW;
  const int ca = grp * 128 + lane * 2, cb = ca + 64;
  float wv[4][4];
  {
    const uint4 ua = *reinterpret_cast<const uint4*>(w + (size_t)ca * 4);
    const uint4 ub = *reinterpret_cast<const uint4*>(w + (size_t)cb * 4);
    const uint32_t u[8] = {ua.x, ua.y, ua.z, ua.w, ub.x, ub.y, ub.z, ub.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      wv[j][0] = bf16lo(u[2 * j]);
      wv[j][1] = bf16hi(u[2 * j]);
      wv[j][2] = bf16lo(u[2 * j + 1]);
      wv[j][3] = bf16hi(u[2 * j + 1]);
    }
  }
  pdl_wait();
  if (r0 >= R) return;
  float s[RW + 3][4];
#pragma unroll
  for (int i = 0; i < RW + 3; ++i) {
    const int rr = r0 - 3 + i;
    uint32_t a = 0u, b = 0u;
    if (rr < 0) {
      a = *reinterpret_cast<const uint32_t*>(state + (size_t)(3 + rr) * C + ca);
      b = *reinterpret_cast<const uint32_t*>(state + (size_t)(3 + rr) * C + cb);
      s[i][0] = bf16lo(a); s[i][1] = bf16hi(a); s[i][2] = bf16lo(b); s[i][3] = bf16hi(b);
    } else {
      if (rr < R) {
        a = *reinterpret_cast<const uint32_t*>(x + (size_t)rr * ldx + ca);
        b = *reinterpret_cast<const uint32_t*>(x + (size_t)rr * ldx + cb);
      }
      s[i][0] = rs_on(bf16lo(a), rs, ca); s[i][1] = rs_on(bf16hi(a), rs, ca + 1);
      s[i][2] = rs_on(bf16lo(b), rs, cb); s[i][3] = rs_on(bf16hi(b), rs, cb + 1);
    }
  }
#pragma unroll
  for (int i = 0; i < RW; ++i) {
    const int r = r0 + i;
    float o[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float acc = wv[j][0] * s[i][j];
      acc = fmaf(wv[j][1], s[i + 1][j], acc);
      acc = fmaf(wv[j][2], s[i + 2][j], acc);
      acc = fmaf(wv[j][3], s[i + 3][j], acc);
      o[j] = silu_bf16(round_bf16(acc));   // = round_bf16(a / (1 + expf(-a))) for every BF16 a
    }
    if (grp < 2 * kh) {
      const float h0 = warp_sum(o[0] * o[0] + o[1] * o[1]);
      const float h1 = warp_sum(o[2] * o[2] + o[3] * o[3]);
      const float inv = rsqrtf(h0 + h1 + 1e-6f) * (grp < kh ? rsqrtf(128.f) : 1.f);
      if (r < R) {
        QK* dst = qk + ((size_t)r * 2 * kh + grp) * 128 + lane * 2;
        if constexpr (sizeof(QK) == 4) {
          *reinterpret_cast<float2*>(dst) = make_float2(o[0] * inv, o[1] * inv);
          *reinterpret_cast<float2*>(dst + 64) = make_float2(o[2] * inv, o[3] * inv);
        } else {
          *reinterpret_cast<uint32_t*>(dst) = pack_bf16x2(o[0] * inv, o[1] * inv);
          *reinterpret_cast<uint32_t*>(dst + 64) = pack_bf16x2(o[2] * inv, o[3] * inv);
        }
      }
    } else if (r < R) {
      __nv_bfloat16* dst = vout + (size_t)r * ldv + (ca - 2 * kh * 128);
      *reinterpret_cast<uint32_t*>(dst) = pack_bf16x2(o[0], o[1]);
      *reinterpret_cast<uint32_t*>(dst + 64) = pack_bf16x2(o[2], o[3]);
    }
  }
}

__global__ void __launch_bounds__(256) conv_state_rs_kernel(const __nv_bfloat16* __restrict__ x, int ldx,
                                                            const float* __restrict__ rs,
                                                            __nv_bfloat16* __restrict__ state, int R, int C) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  pdl_wait();
  if (c < C) {
    __nv_bfloat16 v[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      const int src = R - 3 + j;
      v[j] = src >= 0 ? rs_on_bf(x[(size_t)src * ldx + c], rs, c) : state[(size_t)(3 + src) * C + c];
    }
#pragma unroll
    for (int j = 0; j < 3; ++j) state[(size_t)j * C + c] = v[j];
  }
}

// The MXFP8 operand of the next GEMM written instead of the BF16 output (what frt_hy_lt_quant would make of it): E4M3
// values and UE8M0 scales per 32 columns in the tiled layout; rows R .. Rp - 1 get unit scales
struct Mx8Out {
  uint8_t* xq;
  uint8_t* xsf;
  int K, kb_tiles;
  float* xscale;
  float* alpha;
  float4 seg;
};

// smallest power of two 2^e with bm / 2^e <= 448, clamped to [-127, 127] (lt_quant_kernel<FP8>'s rule, which reaches
// it through log2f with corrections), from bm's bits: bm = m 2^E (m in [1, 2)) <= 1.75 2^(8 + e) iff
// e >= E - 8 + (m > 1.75); a subnormal bm (E <= -127) gives e <= -133, clamped
__device__ __forceinline__ int mx8_exp(float bm) {
  const uint32_t b = __float_as_uint(bm);
  if (b == 0u) return -127;
  const int E = (int)(b >> 23) - 127;
  if (E == -127) return -127;
  const int e = E - 8 + ((b & 0x7FFFFFu) > 0x600000u ? 1 : 0);
  return max(-127, min(127, e));
}
// 2^-e for e in [-127, 127] (ldexpf(1, -e): 2^-127 is subnormal)
__device__ __forceinline__ float mx8_inv(int e) {
  return e < 127 ? __uint_as_float((uint32_t)(127 - e) << 23) : __uint_as_float(0x00400000u);
}

// every finite non-negative float: mx8_exp against lt_quant_kernel<FP8>'s form (the test's exhaustive check)
__global__ void mx8_exp_check_kernel(int* mismatches) {
  for (uint32_t b = blockIdx.x * blockDim.x + threadIdx.x; b < 0x7F800000u; b += gridDim.x * blockDim.x) {
    const float bm = __uint_as_float(b);
    int e = bm > 0.f ? (int)ceilf(log2f(bm / 448.f)) : -127;
    if (bm > 0.f && ldexpf(448.f, e - 1) >= bm) e -= 1;
    if (bm > 0.f && ldexpf(448.f, e) < bm) e += 1;
    e = max(-127, min(127, e));
    if (e != mx8_exp(bm) || __float_as_uint(ldexpf(1.f, -e)) != __float_as_uint(mx8_inv(e))) atomicAdd(mismatches, 1);
  }
}

__device__ __forceinline__ void mx8_head(const Mx8Out& q) {
  q.xscale[0] = 1.f;
  q.alpha[0] = q.seg.x; q.alpha[1] = q.seg.y; q.alpha[2] = q.seg.z; q.alpha[3] = q.seg.w;
}

// silu_tab[b] = z / (1 + expf(-z)) for the BF16 value z with bits b: gated_norm's FP32 SiLU of its BF16 z, from the
// same instruction sequence (expf's range reduction, MUFU.EX2, the + 1 fused into its last FFMA, the IEEE division;
// checked in the SASS of both kernels), so a lookup gives the value the expression gives
__global__ void silu_tab_kernel(float* tab) {
  const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
  const float z = __uint_as_float(b << 16);
  tab[b] = z / (1.f + expf(-z));
}

// tab: silu_tab (or null: the expression)
template <bool MX8, bool TAB = false>
__global__ void __launch_bounds__(256) gated_norm_rs_kernel(const __nv_bfloat16* __restrict__ o,
                                                            const __nv_bfloat16* __restrict__ z, int ldz,
                                                            const float* __restrict__ rs_z,
                                                            const __nv_bfloat16* __restrict__ w,
                                                            __nv_bfloat16* __restrict__ out, int R, int heads, float eps,
                                                            Mx8Out q, const float* __restrict__ tab) {
  constexpr int D = 128, IPW = 4;   // items (row, head) per warp, their loads issued together
  const int lane = threadIdx.x & 31;
  const int item0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * IPW;
  float wv[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) wv[i] = bf2f(w[lane * 4 + i]);
  pdl_wait();
  if constexpr (MX8) {
    if (item0 == 0 && lane == 0) mx8_head(q);
#pragma unroll
    for (int it = 0; it < IPW; ++it) {
      const int item = item0 + it, r = item / heads, h = item - r * heads;
      if (r >= R && r < (R + 127) / 128 * 128 && (lane & 7) == 0)
        q.xsf[sf_offset(r, (h * D + lane * 4) / 32, q.kb_tiles)] = 127;
    }
  }
  // 4 consecutive elements per lane in one 8-byte access each (o, z, out; the row scales in one 16-byte access)
  uint2 ov[IPW], zv[IPW];
  float4 rz[IPW];
#pragma unroll
  for (int it = 0; it < IPW; ++it) {
    const int item = item0 + it, r = item / heads, h = item - r * heads;
    if (item < R * heads) {
      ov[it] = *reinterpret_cast<const uint2*>(o + ((size_t)r * heads + h) * D + lane * 4);
      zv[it] = *reinterpret_cast<const uint2*>(z + (size_t)r * ldz + h * D + lane * 4);
      if (rs_z) rz[it] = *reinterpret_cast<const float4*>(rs_z + h * D + lane * 4);
    }
  }
#pragma unroll
  for (int it = 0; it < IPW; ++it) {
    const int item = item0 + it, r = item / heads, h = item - r * heads;
    if (item >= R * heads) break;
    const float ow[4] = {bf16lo(ov[it].x), bf16hi(ov[it].x), bf16lo(ov[it].y), bf16hi(ov[it].y)};
    float zw[4] = {bf16lo(zv[it].x), bf16hi(zv[it].x), bf16lo(zv[it].y), bf16hi(zv[it].y)};
    if (rs_z) {
      zw[0] = round_bf16(zw[0] * rz[it].x); zw[1] = round_bf16(zw[1] * rz[it].y);
      zw[2] = round_bf16(zw[2] * rz[it].z); zw[3] = round_bf16(zw[3] * rz[it].w);
    }
    float v[4], ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) { v[i] = ow[i]; ss += v[i] * v[i]; }
    ss = warp_sum(ss);
    const float inv = rsqrtf(ss / D + eps);
    float res[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float nrm = round_bf16(v[i] * inv);
      const float y = round_bf16(wv[i] * nrm);
      const float zz = zw[i];
      if constexpr (TAB) {
        res[i] = y * __ldg(tab + (__float_as_uint(zz) >> 16));
      } else {
        res[i] = y * (zz / (1.f + expf(-zz)));
      }
    }
    if constexpr (MX8) {   // the BF16 values, quantized per 32 columns (8 lanes)
      float vb[4], bm = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) { vb[i] = round_bf16(res[i]); bm = fmaxf(bm, fabsf(vb[i])); }
#pragma unroll
      for (int m = 1; m < 8; m <<= 1) bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, m));
      const int e = mx8_exp(bm);
      const float qi = mx8_inv(e);
      const int col = h * D + lane * 4;
      *reinterpret_cast<uint32_t*>(q.xq + (size_t)r * q.K + col) =
          cvt_e4m3(vb[0] * qi) | (cvt_e4m3(vb[1] * qi) << 8) | (cvt_e4m3(vb[2] * qi) << 16) |
          ((uint32_t)cvt_e4m3(vb[3] * qi) << 24);
      if ((lane & 7) == 0) q.xsf[sf_offset(r, col / 32, q.kb_tiles)] = (uint8_t)(e + 127);
    } else {
      *reinterpret_cast<uint2*>(out + ((size_t)r * heads + h) * D + lane * 4) =
          make_uint2(pack_bf16x2(res[0], res[1]), pack_bf16x2(res[2], res[3]));
    }
  }
}

template <bool MX8>
__global__ void __launch_bounds__(256) attn_gate_rs_kernel(const __nv_bfloat16* __restrict__ o,
                                                           const __nv_bfloat16* __restrict__ qg, int ldq,
                                                           const float* __restrict__ rs,
                                                           __nv_bfloat16* __restrict__ out, int heads, int D, int R,
                                                           Mx8Out q) {
  pdl_wait();
  const int r = blockIdx.y;
  const int n8 = heads * D / 8;
  if constexpr (MX8) {
    if (r == 0 && blockIdx.x == 0 && threadIdx.x == 0) mx8_head(q);
    if (r >= R) {   // padding rows of the 128-row scale tiles
      for (int b = blockIdx.x * 256 + threadIdx.x; b < heads * D / 32; b += gridDim.x * 256)
        q.xsf[sf_offset(r, b, q.kb_tiles)] = 127;
      return;
    }
  }
  for (int i = blockIdx.x * 256 + threadIdx.x; i < n8; i += gridDim.x * 256) {
    const int e = i * 8, h = e / D, d = e - h * D;
    const int gc = h * 2 * D + D + d;
    const uint4 ov = *reinterpret_cast<const uint4*>(o + (size_t)r * heads * D + e);
    const uint4 gv = *reinterpret_cast<const uint4*>(qg + (size_t)r * ldq + gc);
    const uint32_t* op = reinterpret_cast<const uint32_t*>(&ov);
    const uint32_t* gp = reinterpret_cast<const uint32_t*>(&gv);
    uint4 res;
    uint32_t* rp = reinterpret_cast<uint32_t*>(&res);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float g0 = rs_on(bf16lo(gp[k]), rs, gc + 2 * k), g1 = rs_on(bf16hi(gp[k]), rs, gc + 2 * k + 1);
      const float s0 = round_bf16(1.f / (1.f + expf(-g0))), s1 = round_bf16(1.f / (1.f + expf(-g1)));
      rp[k] = pack_bf16x2(bf16lo(op[k]) * s0, bf16hi(op[k]) * s1);
    }
    if constexpr (MX8) {   // 32 columns = 4 threads (n8 % 4 == 0, consecutive lanes)
      float v[8], bm = 0.f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        v[2 * k] = bf16lo(rp[k]); v[2 * k + 1] = bf16hi(rp[k]);
        bm = fmaxf(bm, fmaxf(fabsf(v[2 * k]), fabsf(v[2 * k + 1])));
      }
      bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
      bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 2));
      const int ex = mx8_exp(bm);
      const float inv = mx8_inv(ex);
      uint32_t w8[2];
#pragma unroll
      for (int k = 0; k < 2; ++k)
        w8[k] = cvt_e4m3(v[4 * k] * inv) | (cvt_e4m3(v[4 * k + 1] * inv) << 8) |
                (cvt_e4m3(v[4 * k + 2] * inv) << 16) | ((uint32_t)cvt_e4m3(v[4 * k + 3] * inv) << 24);
      *reinterpret_cast<uint2*>(q.xq + (size_t)r * q.K + e) = make_uint2(w8[0], w8[1]);
      if ((threadIdx.x & 3) == 0) q.xsf[sf_offset(r, e / 32, q.kb_tiles)] = (uint8_t)(ex + 127);
    } else {
      *reinterpret_cast<uint4*>(out + (size_t)r * heads * D + e) = res;
    }
  }
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

// frt_hy_gdn_conv_run (COMMIT, BF16 q / k) with x's columns scaled by rs on load (rs null: the original)
extern "C" int frt_hy_gdn_conv_run_rs(const void* x, int ldx, const float* rs, const void* w, void* state, void* qk,
                                      void* v_out, int ldv, int R, int C, int kh, cudaStream_t s, int pdl) {
  constexpr int RW = 8;
  if (C % 128) return 1;
  const dim3 grid(C / 128, (R + 4 * RW - 1) / (4 * RW));
  int rc = rc_of(launch_k(conv_run_rs_kernel<RW, __nv_bfloat16>, grid, dim3(128), 0, s, pdl, (const __nv_bfloat16*)x,
                          ldx, rs, (const __nv_bfloat16*)w, (const __nv_bfloat16*)state, (__nv_bfloat16*)qk,
                          (__nv_bfloat16*)v_out, ldv, R, C, kh));
  if (rc) return rc;
  return rc_of(launch_k(conv_state_rs_kernel, dim3((C + 255) / 256), dim3(256), 0, s, pdl, (const __nv_bfloat16*)x,
                        ldx, rs, (__nv_bfloat16*)state, R, C));
}

// The gated norms' SiLU by lookup: frt_hy_silu_table_fill writes the 65536 FP32 values into tab (65536 floats);
// frt_hy_set_silu_table(tab) makes frt_hy_gated_norm_rs / _mx8 read it (null: the expression). Same values.
static const float* g_silu_tab = nullptr;
extern "C" int frt_hy_silu_table_fill(float* tab, cudaStream_t s) {
  silu_tab_kernel<<<256, 256, 0, s>>>(tab);
  return (int)cudaGetLastError();
}
extern "C" void frt_hy_set_silu_table(const float* tab) { g_silu_tab = tab; }

extern "C" int frt_hy_gated_norm_rs(const void* o, const void* z, int ldz, const float* rs_z, const void* w, void* out,
                                    int R, int heads, float eps, cudaStream_t s, int pdl) {
  const int items = R * heads;
  if ((((uintptr_t)o | (uintptr_t)z | (uintptr_t)out) & 7) || (ldz & 3) || (rs_z && ((uintptr_t)rs_z & 15))) return 1;
  return rc_of(launch_k(g_silu_tab ? gated_norm_rs_kernel<false, true> : gated_norm_rs_kernel<false, false>,
                        dim3((items + 31) / 32), dim3(256), 0, s, pdl,
                        (const __nv_bfloat16*)o, (const __nv_bfloat16*)z, ldz, rs_z, (const __nv_bfloat16*)w,
                        (__nv_bfloat16*)out, R, heads, eps, Mx8Out{}, g_silu_tab));
}

static Mx8Out mx8_out(void* xq, void* xsf, int K, float* xscale, float* alpha, const float* seg) {
  Mx8Out q{(uint8_t*)xq, (uint8_t*)xsf, K, (K / 32 + 3) / 4, xscale, alpha, make_float4(1.f, 1.f, 1.f, 1.f)};
  if (seg) q.seg = make_float4(seg[0], seg[1], seg[2], seg[3]);
  return q;
}

// Finite non-negative floats on which the MXFP8 scale exponent of the *_mx8 kernels differs from frt_hy_lt_quant's
// (expected 0)
extern "C" int frt_hy_mx8_exp_mismatches(int* mismatches_dev, cudaStream_t s) {
  cudaMemsetAsync(mismatches_dev, 0, sizeof(int), s);
  mx8_exp_check_kernel<<<1024, 256, 0, s>>>(mismatches_dev);
  return (int)cudaGetLastError();
}

// frt_hy_gated_norm_rs whose output is the next GEMM's MXFP8 operand [R, heads * 128] (xq, xsf tiled, rows padded to
// 128 with unit scales; xscale = 1, alpha = seg): frt_hy_lt_quant of the BF16 output, without that output
extern "C" int frt_hy_gated_norm_rs_mx8(const void* o, const void* z, int ldz, const float* rs_z, const void* w,
                                        int R, int heads, float eps, void* xq, void* xsf, float* xscale, float* alpha,
                                        const float* seg, cudaStream_t s, int pdl) {
  const int items = (R + 127) / 128 * 128 * heads;
  if ((((uintptr_t)o | (uintptr_t)z | (uintptr_t)xq) & 7) || (ldz & 3) || (rs_z && ((uintptr_t)rs_z & 15))) return 1;
  return rc_of(launch_k(g_silu_tab ? gated_norm_rs_kernel<true, true> : gated_norm_rs_kernel<true, false>,
                        dim3((items + 31) / 32), dim3(256), 0, s, pdl,
                        (const __nv_bfloat16*)o, (const __nv_bfloat16*)z, ldz, rs_z, (const __nv_bfloat16*)w,
                        (__nv_bfloat16*)nullptr, R, heads, eps, mx8_out(xq, xsf, heads * 128, xscale, alpha, seg),
                        g_silu_tab));
}

extern "C" int frt_hy_attn_gate_rs(const void* o, const void* qg, int ldq, const float* rs, void* out, int R, int heads,
                                   int D, cudaStream_t s, int pdl) {
  const int bx = (heads * D / 8 + 255) / 256;
  return rc_of(launch_k(attn_gate_rs_kernel<false>, dim3(bx, R), dim3(256), 0, s, pdl, (const __nv_bfloat16*)o,
                        (const __nv_bfloat16*)qg, ldq, rs, (__nv_bfloat16*)out, heads, D, R, Mx8Out{}));
}

// frt_hy_attn_gate_rs whose output is the next GEMM's MXFP8 operand [R, heads * D] (as frt_hy_gated_norm_rs_mx8)
extern "C" int frt_hy_attn_gate_rs_mx8(const void* o, const void* qg, int ldq, const float* rs, int R, int heads,
                                       int D, void* xq, void* xsf, float* xscale, float* alpha, const float* seg,
                                       cudaStream_t s, int pdl) {
  if ((heads * D / 8) % 32 || ((uintptr_t)xq & 7)) return 1;   // whole warps (the 4-lane scale groups)
  const int bx = (heads * D / 8 + 255) / 256;
  return rc_of(launch_k(attn_gate_rs_kernel<true>, dim3(bx, (R + 127) / 128 * 128), dim3(256), 0, s, pdl,
                        (const __nv_bfloat16*)o, (const __nv_bfloat16*)qg, ldq, rs, (__nv_bfloat16*)nullptr, heads, D,
                        R, mx8_out(xq, xsf, heads * D, xscale, alpha, seg)));
}
