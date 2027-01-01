// SPDX-License-Identifier: Apache-2.0
//
// Long-row forms (a prefill's thousand rows) of two row operations of rows_ops.cu whose output is stored in BF16
// (weights that take BF16 activations: a quantized weight's operand is written directly, norm_quant.cu):
//
//   frt_hy_rmsnorm_rows    = frt_hy_rmsnorm_strided
//   frt_hy_silu_mul_rows   = frt_hy_silu_mul / frt_hy_silu_mul_scaled
//
// The values are those kernels' to the last bit. Those were written for a few rows: a thread touches 2 or 4 bytes at a
// time, a row's norm takes 8 warps, and the activation is cut into blocks of 512 columns (25656 blocks at 1069 rows x
// 12288). Here every access is 16 bytes and a grid is about one wave of blocks.
#include "hybrid_sm110/fast_silu.cuh"
#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/launch.cuh"

namespace frt_hybrid {
namespace {

// ------------------------------------------------------------------------------------------------ RMSNorm
// One warp per row; lane t holds columns 8 t .. 8 t + 7 of each of the PER 256-column stripes. rmsnorm_kernel's sum of
// squares: thread q of 256 adds columns q + 256 i in order of i, then the lanes of a warp are added in a butterfly
// (16, 8, 4, 2, 1 apart), then the 8 warps in order. Its thread q is element q % 8 of lane q / 8 here, so the same
// tree is two shuffles (lanes 2 and 1 apart), three additions in the lane, and the 8 quads of lanes in order.
template <int PER, int RB>
__global__ void __launch_bounds__(RB * 32) rmsnorm_rows_kernel(const __nv_bfloat16* __restrict__ x, int ldx,
                                                               const __nv_bfloat16* __restrict__ w,
                                                               __nv_bfloat16* __restrict__ out, int ldo, int R,
                                                               float eps, float offset) {
  const int lane = threadIdx.x & 31, r = blockIdx.x * RB + (threadIdx.x >> 5);
  uint4 wb[PER];
#pragma unroll
  for (int i = 0; i < PER; ++i) wb[i] = *reinterpret_cast<const uint4*>(w + i * 256 + lane * 8);
  pdl_wait();
  if (r >= R) return;
  uint4 xb[PER];
#pragma unroll
  for (int i = 0; i < PER; ++i) xb[i] = *reinterpret_cast<const uint4*>(x + (size_t)r * ldx + i * 256 + lane * 8);
  float s[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int i = 0; i < PER; ++i) {
    const uint32_t u[4] = {xb[i].x, xb[i].y, xb[i].z, xb[i].w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float a = bf16lo(u[j]), b = bf16hi(u[j]);
      s[2 * j] = fmaf(a, a, s[2 * j]);
      s[2 * j + 1] = fmaf(b, b, s[2 * j + 1]);
    }
  }
#pragma unroll
  for (int o = 2; o > 0; o >>= 1)
#pragma unroll
    for (int j = 0; j < 8; ++j) s[j] += __shfl_xor_sync(0xffffffffu, s[j], o);
  const float q = ((s[0] + s[4]) + (s[2] + s[6])) + ((s[1] + s[5]) + (s[3] + s[7]));
  float t = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) t += __shfl_sync(0xffffffffu, q, 4 * k);
  const float inv = rsqrtf(t / (PER * 256) + eps);
#pragma unroll
  for (int i = 0; i < PER; ++i) {
    const uint32_t u[4] = {xb[i].x, xb[i].y, xb[i].z, xb[i].w}, v[4] = {wb[i].x, wb[i].y, wb[i].z, wb[i].w};
    uint32_t o[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      o[j] = pack_bf16x2(bf16lo(u[j]) * inv * (offset + bf16lo(v[j])), bf16hi(u[j]) * inv * (offset + bf16hi(v[j])));
    *reinterpret_cast<uint4*>(out + (size_t)r * ldo + i * 256 + lane * 8) = make_uint4(o[0], o[1], o[2], o[3]);
  }
}

// ------------------------------------------------------------------------------------------------ SiLU x up
// One block per row; warp w takes the 256-column stripes w, w + 8, .., the loads of CH stripes issued together.
// silu_bf16 = bf16(g / (1 + expf(-g))) for every BF16 g (fast_silu.cuh).
constexpr int CH = 3;

template <bool SCALE>
__global__ void __launch_bounds__(256) silu_mul_rows_kernel(const __nv_bfloat16* __restrict__ gu, int ldg,
                                                            const __nv_bfloat16* __restrict__ scale,
                                                            __nv_bfloat16* __restrict__ out, int ldo, int I) {
  pdl_wait();
  const int lane = threadIdx.x & 31, stripes = I / 256;
  const __nv_bfloat16* g = gu + (size_t)blockIdx.x * ldg + lane * 8;
  __nv_bfloat16* dst = out + (size_t)blockIdx.x * ldo + lane * 8;
  for (int s0 = threadIdx.x >> 5; s0 < stripes; s0 += 8 * CH) {
    uint4 gb[CH], ub[CH], sb[CH];
#pragma unroll
    for (int i = 0; i < CH; ++i) {
      const int c = (s0 + 8 * i) * 256;
      if (c < I) {
        gb[i] = *reinterpret_cast<const uint4*>(g + c);
        ub[i] = *reinterpret_cast<const uint4*>(g + I + c);
        if constexpr (SCALE) sb[i] = *reinterpret_cast<const uint4*>(scale + c + lane * 8);
      }
    }
#pragma unroll
    for (int i = 0; i < CH; ++i) {
      const int c = (s0 + 8 * i) * 256;
      if (c >= I) break;
      const uint32_t a[4] = {gb[i].x, gb[i].y, gb[i].z, gb[i].w}, u[4] = {ub[i].x, ub[i].y, ub[i].z, ub[i].w};
      uint32_t o[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float m0 = silu_bf16(bf16lo(a[j])) * bf16lo(u[j]), m1 = silu_bf16(bf16hi(a[j])) * bf16hi(u[j]);
        if constexpr (SCALE) {
          const uint32_t k = j == 0 ? sb[i].x : j == 1 ? sb[i].y : j == 2 ? sb[i].z : sb[i].w;
          o[j] = pack_bf16x2(round_bf16(m0) * bf16lo(k), round_bf16(m1) * bf16hi(k));
        } else {
          o[j] = pack_bf16x2(m0, m1);
        }
      }
      *reinterpret_cast<uint4*>(dst + c) = make_uint4(o[0], o[1], o[2], o[3]);
    }
  }
}

template <int PER>
int launch_norm(const void* x, int ldx, const void* w, void* out, int ldo, int R, float eps, float offset,
                cudaStream_t s, int pdl) {
  constexpr int RB = 2;   // rows per block
  return rc_of(launch_k(rmsnorm_rows_kernel<PER, RB>, dim3((R + RB - 1) / RB), dim3(RB * 32), 0, s, pdl,
                        (const __nv_bfloat16*)x, ldx, (const __nv_bfloat16*)w, (__nv_bfloat16*)out, ldo, R, eps, offset));
}

bool on16(const void* p) { return ((uintptr_t)p & 15) == 0; }

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

// frt_hy_rmsnorm_strided for H = 2048, 4096 or 5120, 16-byte aligned rows (another shape: 1, nothing launched)
extern "C" int frt_hy_rmsnorm_rows(const void* x, int ldx, const void* w, void* out, int ldo, int R, int H, float eps,
                                   float offset, cudaStream_t s, int pdl) {
  if (R < 1 || ldx % 8 || ldo % 8 || !on16(x) || !on16(w) || !on16(out)) return 1;
  if (H == 2048) return launch_norm<8>(x, ldx, w, out, ldo, R, eps, offset, s, pdl);
  if (H == 4096) return launch_norm<16>(x, ldx, w, out, ldo, R, eps, offset, s, pdl);
  if (H == 5120) return launch_norm<20>(x, ldx, w, out, ldo, R, eps, offset, s, pdl);
  return 1;
}

// frt_hy_silu_mul (scale null) / frt_hy_silu_mul_scaled for I % 256 == 0, 16-byte aligned rows
extern "C" int frt_hy_silu_mul_rows(const void* gu, int ldg, const void* scale, void* out, int ldo, int R, int I,
                                    cudaStream_t s, int pdl) {
  if (R < 1 || I < 256 || I % 256 || ldg % 8 || ldo % 8 || !on16(gu) || !on16(out) || !on16(scale)) return 1;
  const auto launch = [&](auto kernel) {
    return rc_of(launch_k(kernel, dim3(R), dim3(256), 0, s, pdl, (const __nv_bfloat16*)gu, ldg,
                          (const __nv_bfloat16*)scale, (__nv_bfloat16*)out, ldo, I));
  };
  return scale ? launch(silu_mul_rows_kernel<true>) : launch(silu_mul_rows_kernel<false>);
}
