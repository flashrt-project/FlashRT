// SPDX-License-Identifier: Apache-2.0
// Fused BF16 passes of the Pi0.5 action expert. See the header.
#include "pi05_decoder_fused_bf16.cuh"

#include <cstddef>

#include "common.cuh"
#include "pi05/pi05_rope_bf16.cuh"

namespace flash_rt {
namespace pi05_dec_fused_bf16 {
namespace {

// The mean square uses the shared kernels' block reduction (common.cuh), so
// its summation order, and with it the norm, is theirs bit for bit.
//
// One 256-thread block per row; dim must be a multiple of 512 (pairs per thread = dim / 512).
// x may be the buffer `out` and gate the buffer `gate_out`: a thread reads its
// elements of both before the block's barrier and writes them after it.
template <int DIM>
__global__ void __launch_bounds__(256)
residual_ada_norm_kernel(const __nv_bfloat16* x_, __nv_bfloat16* __restrict__ residual,
                         const __nv_bfloat16* gate, const __nv_bfloat16* __restrict__ weight,
                         const __nv_bfloat16* __restrict__ style, __nv_bfloat16* out,
                         __nv_bfloat16* gate_out, float eps) {
    constexpr int PPT = DIM / 512;
    __shared__ float warp_partial[8];
    const int row = blockIdx.x;
    const size_t base = static_cast<size_t>(row) * DIM;
    const __nv_bfloat16* style_row = style + static_cast<size_t>(row) * 3 * DIM;
    const __nv_bfloat162* sc2 = reinterpret_cast<const __nv_bfloat162*>(style_row);
    const __nv_bfloat162* sh2 = reinterpret_cast<const __nv_bfloat162*>(style_row + DIM);
    const __nv_bfloat162* gt2 = reinterpret_cast<const __nv_bfloat162*>(style_row + 2 * DIM);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(weight);
    __nv_bfloat162 wv2[PPT], sv2[PPT], hv2[PPT], gv2[PPT];
#pragma unroll
    for (int p = 0; p < PPT; ++p) {
        const int i = threadIdx.x + p * 256;
        wv2[p] = w2[i]; sv2[p] = sc2[i]; hv2[p] = sh2[i]; gv2[p] = gt2[i];
    }
    __nv_bfloat162* res2 = reinterpret_cast<__nv_bfloat162*>(residual + base);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(gate + base);
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(x_ + base);
    __nv_bfloat162 kept[PPT];
    float sq = 0.f;
#pragma unroll
    for (int p = 0; p < PPT; ++p) {
        const int i = threadIdx.x + p * 256;
        const float2 x = __bfloat1622float2(x2[i]);
        const float2 rv = __bfloat1622float2(res2[i]);
        const float2 gv = __bfloat1622float2(g2[i]);
        kept[p] = __floats2bfloat162_rn(rv.x + x.x * gv.x, rv.y + x.y * gv.y);
        res2[i] = kept[p];
        const float2 q = __bfloat1622float2(kept[p]);   // as gate_mul_residual + ada_rms_norm_style
        sq += q.x * q.x + q.y * q.y;
    }
    const float rms = rsqrtf(block_reduce_sum(sq, warp_partial) / DIM + eps);
#pragma unroll
    for (int p = 0; p < PPT; ++p) {
        const int i = threadIdx.x + p * 256;
        const float2 rv = __bfloat1622float2(kept[p]);
        const float2 wv = __bfloat1622float2(wv2[p]);
        const float2 sv = __bfloat1622float2(sv2[p]);
        const float2 hv = __bfloat1622float2(hv2[p]);
        const float n0 = rv.x * rms * wv.x;
        const float n1 = rv.y * rms * wv.y;
        reinterpret_cast<__nv_bfloat162*>(out + base)[i] =
            __floats2bfloat162_rn(n0 * (1.0f + sv.x) + hv.x, n1 * (1.0f + sv.y) + hv.y);
        reinterpret_cast<__nv_bfloat162*>(gate_out + base)[i] = gv2[p];
    }
}

// residual += x, then the RMS norm of the updated row: residual_add followed
// by rms_norm, with their roundings and the shared block reduction. One
// 256-thread block per row; dim a multiple of 512. x may be the buffer `out`.
template <int DIM>
__global__ void __launch_bounds__(256)
residual_rms_norm_kernel(const __nv_bfloat16* x_, __nv_bfloat16* __restrict__ residual,
                         const __nv_bfloat16* __restrict__ weight, __nv_bfloat16* out, float eps) {
    constexpr int PPT = DIM / 512;
    __shared__ float warp_partial[8];
    const size_t base = static_cast<size_t>(blockIdx.x) * DIM;
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(weight);
    __nv_bfloat162* res2 = reinterpret_cast<__nv_bfloat162*>(residual + base);
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(x_ + base);
    __nv_bfloat162 kept[PPT], wv2[PPT];
    float sq = 0.f;
#pragma unroll
    for (int p = 0; p < PPT; ++p) {
        const int i = threadIdx.x + p * 256;
        wv2[p] = w2[i];
        const float2 x = __bfloat1622float2(x2[i]);
        const float2 rv = __bfloat1622float2(res2[i]);
        kept[p] = __floats2bfloat162_rn(rv.x + x.x, rv.y + x.y);
        res2[i] = kept[p];
        const float2 q = __bfloat1622float2(kept[p]);   // rms_norm reads the stored row
        sq += q.x * q.x + q.y * q.y;
    }
    const float rms = rsqrtf(block_reduce_sum(sq, warp_partial) / DIM + eps);
#pragma unroll
    for (int p = 0; p < PPT; ++p) {
        const int i = threadIdx.x + p * 256;
        const float2 rv = __bfloat1622float2(kept[p]);
        const float2 wv = __bfloat1622float2(wv2[p]);
        reinterpret_cast<__nv_bfloat162*>(out + base)[i] =
            __floats2bfloat162_rn(rv.x * rms * wv.x, rv.y * rms * wv.y);
    }
}

// The RMS norm with the norm's weight as an FP32 vector: x * rms * w, w read as
// stored (a model's 1 + g kept in FP32). With HAS_X, residual += x first, as
// residual_rms_norm; without, the row is `residual` as it is and nothing is
// written back. The sum of squares and its reduction are residual_rms_norm's.
template <int DIM, bool HAS_X>
__global__ void __launch_bounds__(256)
rms_norm_f32w_kernel(const __nv_bfloat16* x_, __nv_bfloat16* residual, const float* __restrict__ weight,
                     __nv_bfloat16* out, float eps) {
    constexpr int PPT = DIM / 512;
    __shared__ float warp_partial[8];
    const size_t base = static_cast<size_t>(blockIdx.x) * DIM;
    const float2* w2 = reinterpret_cast<const float2*>(weight);
    __nv_bfloat162* res2 = reinterpret_cast<__nv_bfloat162*>(residual + base);
    __nv_bfloat162 kept[PPT];
    float2 wv2[PPT];
    float sq = 0.f;
#pragma unroll
    for (int p = 0; p < PPT; ++p) {
        const int i = threadIdx.x + p * 256;
        wv2[p] = w2[i];
        if (HAS_X) {
            const float2 x = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(x_ + base)[i]);
            const float2 rv = __bfloat1622float2(res2[i]);
            kept[p] = __floats2bfloat162_rn(rv.x + x.x, rv.y + x.y);
            res2[i] = kept[p];
        } else {
            kept[p] = res2[i];
        }
        const float2 q = __bfloat1622float2(kept[p]);
        sq += q.x * q.x + q.y * q.y;
    }
    const float rms = rsqrtf(block_reduce_sum(sq, warp_partial) / DIM + eps);
#pragma unroll
    for (int p = 0; p < PPT; ++p) {
        const int i = threadIdx.x + p * 256;
        const float2 rv = __bfloat1622float2(kept[p]);
        reinterpret_cast<__nv_bfloat162*>(out + base)[i] =
            __floats2bfloat162_rn(rv.x * rms * wv2[p].x, rv.y * rms * wv2[p].y);
    }
}

// ── passes over 16-byte chunks ──
// The shared kernels below take one element per thread; these take a
// 16-byte chunk (eight elements) per load and store with the same
// arithmetic per element.

inline bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }

// gate_geglu's expression for one element (csrc/kernels/activation.cu).
__device__ __forceinline__ __nv_bfloat16 geglu_one(__nv_bfloat16 gate, __nv_bfloat16 up) {
    const float g = __bfloat162float(gate);
    const float u = __bfloat162float(up);
    const float gelu = g / (1.0f + expf(-1.5957691216057308f * g * (1.0f + 0.044715f * g * g)));
    return __float2bfloat16(gelu * u);
}

constexpr int GEGLU_CHUNKS = 4;   // chunks per thread

// out = gelu(gate) * up. out may be gate or up: a chunk is read before it is written.
__global__ void __launch_bounds__(256)
geglu_kernel(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out, long long chunks) {
    const long long first = (static_cast<long long>(blockIdx.x) * 256 + threadIdx.x) * GEGLU_CHUNKS;
#pragma unroll
    for (int j = 0; j < GEGLU_CHUNKS; ++j) {
        const long long c = first + j;
        if (c < chunks) {
            const uint4 gv = reinterpret_cast<const uint4*>(gate)[c];
            const uint4 uv = reinterpret_cast<const uint4*>(up)[c];
            const __nv_bfloat16* gh = reinterpret_cast<const __nv_bfloat16*>(&gv);
            const __nv_bfloat16* uh = reinterpret_cast<const __nv_bfloat16*>(&uv);
            uint4 ov;
            __nv_bfloat16* oh = reinterpret_cast<__nv_bfloat16*>(&ov);
#pragma unroll
            for (int i = 0; i < 8; ++i) oh[i] = geglu_one(gh[i], uh[i]);
            reinterpret_cast<uint4*>(out)[c] = ov;
        }
    }
}

// qkv_split_rope: a row of the projection is `heads` query heads, K and V,
// head_dim wide each; RoPE on the query heads and K, V copied.
__global__ void __launch_bounds__(256)
qkv_split_rope_kernel(const __nv_bfloat16* __restrict__ qkv, const __nv_bfloat16* __restrict__ rope,
                      __nv_bfloat16* __restrict__ Q, __nv_bfloat16* __restrict__ K,
                      __nv_bfloat16* __restrict__ V, int rows, int heads, int head_dim) {
    const int head_chunks = head_dim / 8;
    const int row_chunks = (heads + 2) * head_chunks;
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= rows * row_chunks) return;
    const int row = idx / row_chunks, c = idx % row_chunks;
    const int section = c / head_chunks, in = c % head_chunks;
    const __nv_bfloat16* src = qkv + static_cast<size_t>(row) * row_chunks * 8 + c * 8;
    if (section <= heads) {
        const uint4 v = pi05_rope_bf16::rope_chunk(src, rope + static_cast<size_t>(row) * head_dim + in * 8);
        __nv_bfloat16* dst = section < heads ? Q + static_cast<size_t>(row) * heads * head_dim + c * 8
                                             : K + static_cast<size_t>(row) * head_dim + in * 8;
        *reinterpret_cast<uint4*>(dst) = v;
    } else {
        *reinterpret_cast<uint4*>(V + static_cast<size_t>(row) * head_dim + in * 8) =
            *reinterpret_cast<const uint4*>(src);
    }
}

// add_bias_bf16 then qkv_split: Q | K | V = bf16(projection + bias), `dim` wide each.
__global__ void __launch_bounds__(256)
bias_qkv_split_kernel(const __nv_bfloat16* __restrict__ qkv, const __nv_bfloat16* __restrict__ bias,
                      __nv_bfloat16* __restrict__ Q, __nv_bfloat16* __restrict__ K,
                      __nv_bfloat16* __restrict__ V, int rows, int dim) {
    const int part_chunks = dim / 8;
    const int row_chunks = 3 * part_chunks;
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= rows * row_chunks) return;
    const int row = idx / row_chunks, c = idx % row_chunks;
    const int part = c / part_chunks, in = c % part_chunks;
    uint4 xv = *reinterpret_cast<const uint4*>(qkv + static_cast<size_t>(row) * row_chunks * 8 + c * 8);
    const uint4 bv = *reinterpret_cast<const uint4*>(bias + c * 8);
    __nv_bfloat16* xh = reinterpret_cast<__nv_bfloat16*>(&xv);
    const __nv_bfloat16* bh = reinterpret_cast<const __nv_bfloat16*>(&bv);
#pragma unroll
    for (int i = 0; i < 8; ++i) xh[i] = __float2bfloat16(__bfloat162float(xh[i]) + __bfloat162float(bh[i]));
    __nv_bfloat16* base = part == 0 ? Q : (part == 1 ? K : V);
    *reinterpret_cast<uint4*>(base + static_cast<size_t>(row) * dim + in * 8) = xv;
}

// x = bf16(bf16(noise @ W_in) + b_in) into the residual stream, then the
// first layer's adaptive RMS norm. One 256-thread block per row, four
// output features per thread. W_in is [32, 1024] (the library layout).
__global__ void __launch_bounds__(256)
action_in_norm_kernel(const __nv_bfloat16* __restrict__ noise, const __nv_bfloat16* __restrict__ w_in,
                      const __nv_bfloat16* __restrict__ b_in, __nv_bfloat16* __restrict__ x,
                      const __nv_bfloat16* __restrict__ weight, const __nv_bfloat16* __restrict__ style,
                      __nv_bfloat16* __restrict__ out, __nv_bfloat16* __restrict__ gate_out, float eps) {
    constexpr int DIM = 1024, KDIM = 32;
    __shared__ float warp_partial[8];
    const int row = blockIdx.x, tid = threadIdx.x;
    const int n0 = tid * 4;
    const __nv_bfloat16* style_row = style + static_cast<size_t>(row) * 3 * DIM;
    float2 wq[KDIM][2];
#pragma unroll
    for (int k = 0; k < KDIM; ++k) {
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(w_in + k * DIM + n0);
        wq[k][0] = __bfloat1622float2(wp[0]);
        wq[k][1] = __bfloat1622float2(wp[1]);
    }
    const float2 bv0 = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(b_in + n0)[0]);
    const float2 bv1 = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(b_in + n0)[1]);
    const float2 wv0 = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(weight + n0)[0]);
    const float2 wv1 = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(weight + n0)[1]);
    const float2 s0 = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(style_row + n0)[0]);
    const float2 s1 = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(style_row + n0)[1]);
    const float2 h0 = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(style_row + DIM + n0)[0]);
    const float2 h1 = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(style_row + DIM + n0)[1]);
    const __nv_bfloat162 gt0 = reinterpret_cast<const __nv_bfloat162*>(style_row + 2 * DIM + n0)[0];
    const __nv_bfloat162 gt1 = reinterpret_cast<const __nv_bfloat162*>(style_row + 2 * DIM + n0)[1];
    float nv[KDIM];
#pragma unroll
    for (int k = 0; k < KDIM; k += 2) {
        const float2 v = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162*>(noise + static_cast<size_t>(row) * KDIM + k));
        nv[k] = v.x; nv[k + 1] = v.y;
    }
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < KDIM; ++k) {
        acc[0] += nv[k] * wq[k][0].x; acc[1] += nv[k] * wq[k][0].y;
        acc[2] += nv[k] * wq[k][1].x; acc[3] += nv[k] * wq[k][1].y;
    }
    // GEMM output rounded to BF16, then bias added and rounded again
    const float2 g0 = __bfloat1622float2(__floats2bfloat162_rn(acc[0], acc[1]));
    const float2 g1 = __bfloat1622float2(__floats2bfloat162_rn(acc[2], acc[3]));
    const __nv_bfloat162 x0 = __floats2bfloat162_rn(g0.x + bv0.x, g0.y + bv0.y);
    const __nv_bfloat162 x1 = __floats2bfloat162_rn(g1.x + bv1.x, g1.y + bv1.y);
    __nv_bfloat162* xrow = reinterpret_cast<__nv_bfloat162*>(x + static_cast<size_t>(row) * DIM + n0);
    xrow[0] = x0; xrow[1] = x1;
    const float2 xf0 = __bfloat1622float2(x0), xf1 = __bfloat1622float2(x1);
    float sq = xf0.x * xf0.x + xf0.y * xf0.y + xf1.x * xf1.x + xf1.y * xf1.y;
    const float rms = rsqrtf(block_reduce_sum(sq, warp_partial) / DIM + eps);
    __nv_bfloat162* orow = reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(row) * DIM + n0);
    orow[0] = __floats2bfloat162_rn(xf0.x * rms * wv0.x * (1.0f + s0.x) + h0.x,
                                    xf0.y * rms * wv0.y * (1.0f + s0.y) + h0.y);
    orow[1] = __floats2bfloat162_rn(xf1.x * rms * wv1.x * (1.0f + s1.x) + h1.x,
                                    xf1.y * rms * wv1.y * (1.0f + s1.y) + h1.y);
    __nv_bfloat162* grow = reinterpret_cast<__nv_bfloat162*>(gate_out + static_cast<size_t>(row) * DIM + n0);
    grow[0] = gt0; grow[1] = gt1;
}

// a = bf16(bf16(x_normed @ W_out) + b_out) (W_out [1024, 32] and b_out carry
// the -1 / num_steps factor), optionally traced, then noise += a in BF16.
__global__ void __launch_bounds__(256)
action_out_residual_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w_out,
                           const __nv_bfloat16* __restrict__ b_out, __nv_bfloat16* __restrict__ action,
                           __nv_bfloat16* __restrict__ noise, __nv_bfloat16* __restrict__ trace_x,
                           __nv_bfloat16* __restrict__ trace_delta) {
    constexpr int KDIM = 1024, NDIM = 32, SLICES = 8, KS = KDIM / SLICES;
    __shared__ float part[SLICES][NDIM];
    const int row = blockIdx.x, tid = threadIdx.x;
    const int n = tid & 31, slice = tid >> 5;
    const float bias = __bfloat162float(b_out[n]);
    const __nv_bfloat16* xr = x + static_cast<size_t>(row) * KDIM + slice * KS;
    const __nv_bfloat16* wr = w_out + static_cast<size_t>(slice) * KS * NDIM + n;
    float acc = 0.f;
#pragma unroll 8
    for (int k = 0; k < KS; ++k) acc += __bfloat162float(xr[k]) * __bfloat162float(wr[k * NDIM]);
    part[slice][n] = acc;
    __syncthreads();
    if (slice == 0) {
        float total = 0.f;
#pragma unroll
        for (int s2 = 0; s2 < SLICES; ++s2) total += part[s2][n];
        const float g = __bfloat162float(__float2bfloat16(total));
        const __nv_bfloat16 a = __float2bfloat16(g + bias);
        const size_t idx = static_cast<size_t>(row) * NDIM + n;
        const __nv_bfloat16 old = noise[idx];
        action[idx] = a;
        if (trace_x) { trace_x[idx] = old; trace_delta[idx] = a; }
        noise[idx] = __float2bfloat16(__bfloat162float(old) + __bfloat162float(a));
    }
}

// ── FP32 modulation and FP32 projection weights ──
// The two action-expert kernels above for a pipeline that keeps the adaptive
// norms' modulation and the action projection's parameters in FP32. The
// modulation is one FP32 row [3 * DIM] (scale | shift | gate) for every row
// of the launch (it depends on the denoising step, not on the row); there is
// no norm weight. Where the BF16 kernels leave an operation to the
// translation unit's flags these state it:
//   norm apply    fma(x * rms, 1 + scale, shift), one rounding to BF16;
//   gate          the FP32 gate rounded to BF16, nearest even on its bits;
//   projection    per output the chain acc = fma(noise[k], w[k], acc) over
//                 k ascending from +0 (IEEE), rounded to BF16, then the FP32
//                 bias added (IEEE) and the sum rounded to BF16.
// The sum of squares and its reduction are the BF16 kernels'.
__device__ __forceinline__ float fma_ieee(float a, float b, float c) {
    float r;
    asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
    return r;
}
__device__ __forceinline__ float add_ieee(float a, float b) {
    float r;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
__device__ __forceinline__ __nv_bfloat16 bf16_nearest_even(float value) {
    unsigned u = __float_as_uint(value);
    u = (u & 0x7fffffffu) > 0x7f800000u ? (u | 0x00400000u) : u + 0x7fffu + ((u >> 16) & 1u);
    return __ushort_as_bfloat16(static_cast<unsigned short>(u >> 16));
}

template <int DIM>
__global__ void __launch_bounds__(256)
residual_ada_norm_f32m_kernel(const __nv_bfloat16* x_, __nv_bfloat16* __restrict__ residual,
                              const __nv_bfloat16* gate, const float* __restrict__ modulation,
                              __nv_bfloat16* out, __nv_bfloat16* gate_out, float eps) {
    constexpr int PPT = DIM / 512;
    __shared__ float warp_partial[8];
    const size_t base = static_cast<size_t>(blockIdx.x) * DIM;
    const float2* sc2 = reinterpret_cast<const float2*>(modulation);
    const float2* sh2 = reinterpret_cast<const float2*>(modulation + DIM);
    const float2* gt2 = reinterpret_cast<const float2*>(modulation + 2 * DIM);
    float2 sv2[PPT], hv2[PPT], gv2[PPT];
#pragma unroll
    for (int p = 0; p < PPT; ++p) {
        const int i = threadIdx.x + p * 256;
        sv2[p] = sc2[i]; hv2[p] = sh2[i]; gv2[p] = gt2[i];
    }
    __nv_bfloat162* res2 = reinterpret_cast<__nv_bfloat162*>(residual + base);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(gate + base);
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(x_ + base);
    __nv_bfloat162 kept[PPT];
    float sq = 0.f;
#pragma unroll
    for (int p = 0; p < PPT; ++p) {
        const int i = threadIdx.x + p * 256;
        const float2 x = __bfloat1622float2(x2[i]);
        const float2 rv = __bfloat1622float2(res2[i]);
        const float2 gv = __bfloat1622float2(g2[i]);
        kept[p] = __floats2bfloat162_rn(rv.x + x.x * gv.x, rv.y + x.y * gv.y);
        res2[i] = kept[p];
        const float2 q = __bfloat1622float2(kept[p]);
        sq += q.x * q.x + q.y * q.y;
    }
    const float rms = rsqrtf(block_reduce_sum(sq, warp_partial) / DIM + eps);
#pragma unroll
    for (int p = 0; p < PPT; ++p) {
        const int i = threadIdx.x + p * 256;
        const float2 rv = __bfloat1622float2(kept[p]);
        reinterpret_cast<__nv_bfloat162*>(out + base)[i] = __floats2bfloat162_rn(
            __fmaf_rn(rv.x * rms, 1.0f + sv2[p].x, hv2[p].x), __fmaf_rn(rv.y * rms, 1.0f + sv2[p].y, hv2[p].y));
        __nv_bfloat162 g;
        g.x = bf16_nearest_even(gv2[p].x);
        g.y = bf16_nearest_even(gv2[p].y);
        reinterpret_cast<__nv_bfloat162*>(gate_out + base)[i] = g;
    }
}

// W_in is [32, 1024] FP32 (the library layout of the BF16 kernel), b_in [1024] FP32.
__global__ void __launch_bounds__(256)
action_in_norm_f32_kernel(const __nv_bfloat16* __restrict__ noise, const float* __restrict__ w_in,
                          const float* __restrict__ b_in, __nv_bfloat16* __restrict__ x,
                          const float* __restrict__ modulation, __nv_bfloat16* __restrict__ out,
                          __nv_bfloat16* __restrict__ gate_out, float eps) {
    constexpr int DIM = 1024, KDIM = 32;
    __shared__ float warp_partial[8];
    const int row = blockIdx.x, tid = threadIdx.x;
    const int n0 = tid * 4;
    const float4 bv = *reinterpret_cast<const float4*>(b_in + n0);
    const float4 sv = *reinterpret_cast<const float4*>(modulation + n0);
    const float4 hv = *reinterpret_cast<const float4*>(modulation + DIM + n0);
    const float4 gv = *reinterpret_cast<const float4*>(modulation + 2 * DIM + n0);
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < KDIM; ++k) {
        const float nv = __bfloat162float(noise[static_cast<size_t>(row) * KDIM + k]);
        const float4 w = *reinterpret_cast<const float4*>(w_in + k * DIM + n0);
        acc[0] = fma_ieee(nv, w.x, acc[0]); acc[1] = fma_ieee(nv, w.y, acc[1]);
        acc[2] = fma_ieee(nv, w.z, acc[2]); acc[3] = fma_ieee(nv, w.w, acc[3]);
    }
    // the product rounded to BF16, then the FP32 bias added and rounded again
    const float2 g0 = __bfloat1622float2(__floats2bfloat162_rn(acc[0], acc[1]));
    const float2 g1 = __bfloat1622float2(__floats2bfloat162_rn(acc[2], acc[3]));
    const __nv_bfloat162 x0 = __floats2bfloat162_rn(add_ieee(g0.x, bv.x), add_ieee(g0.y, bv.y));
    const __nv_bfloat162 x1 = __floats2bfloat162_rn(add_ieee(g1.x, bv.z), add_ieee(g1.y, bv.w));
    __nv_bfloat162* xrow = reinterpret_cast<__nv_bfloat162*>(x + static_cast<size_t>(row) * DIM + n0);
    xrow[0] = x0; xrow[1] = x1;
    const float2 xf0 = __bfloat1622float2(x0), xf1 = __bfloat1622float2(x1);
    float sq = xf0.x * xf0.x + xf0.y * xf0.y + xf1.x * xf1.x + xf1.y * xf1.y;
    const float rms = rsqrtf(block_reduce_sum(sq, warp_partial) / DIM + eps);
    __nv_bfloat162* orow = reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(row) * DIM + n0);
    orow[0] = __floats2bfloat162_rn(__fmaf_rn(xf0.x * rms, 1.0f + sv.x, hv.x), __fmaf_rn(xf0.y * rms, 1.0f + sv.y, hv.y));
    orow[1] = __floats2bfloat162_rn(__fmaf_rn(xf1.x * rms, 1.0f + sv.z, hv.z), __fmaf_rn(xf1.y * rms, 1.0f + sv.w, hv.w));
    __nv_bfloat162* grow = reinterpret_cast<__nv_bfloat162*>(gate_out + static_cast<size_t>(row) * DIM + n0);
    __nv_bfloat162 ga, gb;
    ga.x = bf16_nearest_even(gv.x); ga.y = bf16_nearest_even(gv.y);
    gb.x = bf16_nearest_even(gv.z); gb.y = bf16_nearest_even(gv.w);
    grow[0] = ga; grow[1] = gb;
}

}  // namespace

int residual_ada_norm_f32m(const __nv_bfloat16* x, __nv_bfloat16* residual, const __nv_bfloat16* gate,
                           const float* modulation, __nv_bfloat16* out, __nv_bfloat16* gate_out,
                           int rows, int dim, float eps, cudaStream_t stream) {
    if (dim != 1024 || rows < 1 || (reinterpret_cast<uintptr_t>(modulation) & 15))
        return static_cast<int>(cudaErrorInvalidValue);
    residual_ada_norm_f32m_kernel<1024><<<rows, 256, 0, stream>>>(x, residual, gate, modulation, out, gate_out, eps);
    return static_cast<int>(cudaGetLastError());
}

int action_in_norm_f32(const __nv_bfloat16* noise, const float* w_in, const float* b_in, __nv_bfloat16* x,
                       const float* modulation, __nv_bfloat16* out, __nv_bfloat16* gate_out, int rows,
                       float eps, cudaStream_t stream) {
    if (rows < 1 || ((reinterpret_cast<uintptr_t>(modulation) | reinterpret_cast<uintptr_t>(w_in)
                      | reinterpret_cast<uintptr_t>(b_in)) & 15))
        return static_cast<int>(cudaErrorInvalidValue);
    action_in_norm_f32_kernel<<<rows, 256, 0, stream>>>(noise, w_in, b_in, x, modulation, out, gate_out, eps);
    return static_cast<int>(cudaGetLastError());
}

int residual_ada_norm(const __nv_bfloat16* x, __nv_bfloat16* residual, const __nv_bfloat16* gate,
                      const __nv_bfloat16* weight, const __nv_bfloat16* style, __nv_bfloat16* out,
                      __nv_bfloat16* gate_out, int rows, int dim, float eps, cudaStream_t stream) {
    if (dim != 1024 || rows < 1) return static_cast<int>(cudaErrorInvalidValue);
    residual_ada_norm_kernel<1024><<<rows, 256, 0, stream>>>(x, residual, gate, weight, style, out, gate_out,
                                                              eps);
    return static_cast<int>(cudaGetLastError());
}

int residual_rms_norm(const __nv_bfloat16* x, __nv_bfloat16* residual, const __nv_bfloat16* weight,
                      __nv_bfloat16* out, int rows, int dim, float eps, cudaStream_t stream) {
    if (dim != 2048 || rows < 1) return static_cast<int>(cudaErrorInvalidValue);
    residual_rms_norm_kernel<2048><<<rows, 256, 0, stream>>>(x, residual, weight, out, eps);
    return static_cast<int>(cudaGetLastError());
}

int residual_rms_norm_f32w(const __nv_bfloat16* x, __nv_bfloat16* residual, const float* weight,
                           __nv_bfloat16* out, int rows, int dim, float eps, cudaStream_t stream) {
    if (dim != 2048 || rows < 1 || (reinterpret_cast<uintptr_t>(weight) & 7)) return static_cast<int>(cudaErrorInvalidValue);
    rms_norm_f32w_kernel<2048, true><<<rows, 256, 0, stream>>>(x, residual, weight, out, eps);
    return static_cast<int>(cudaGetLastError());
}

int rms_norm_f32w(const __nv_bfloat16* x, const float* weight, __nv_bfloat16* out, int rows, int dim,
                  float eps, cudaStream_t stream) {
    if (dim != 2048 || rows < 1 || x == out || (reinterpret_cast<uintptr_t>(weight) & 7))
        return static_cast<int>(cudaErrorInvalidValue);
    rms_norm_f32w_kernel<2048, false><<<rows, 256, 0, stream>>>(
        nullptr, const_cast<__nv_bfloat16*>(x), weight, out, eps);
    return static_cast<int>(cudaGetLastError());
}

int geglu(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out, long long n,
          cudaStream_t stream) {
    if (n < 8 || (n & 7) || !aligned16(gate) || !aligned16(up) || !aligned16(out))
        return REFUSED;
    const long long chunks = n / 8;
    const long long blocks = (chunks + 256 * GEGLU_CHUNKS - 1) / (256 * GEGLU_CHUNKS);
    geglu_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(gate, up, out, chunks);
    return static_cast<int>(cudaGetLastError());
}

int qkv_split_rope(const __nv_bfloat16* qkv, const __nv_bfloat16* rope, __nv_bfloat16* Q,
                   __nv_bfloat16* K, __nv_bfloat16* V, int rows, int heads, int head_dim,
                   cudaStream_t stream) {
    if (rows < 1 || heads < 1 || head_dim < 8 || (head_dim & 7) || !aligned16(qkv) || !aligned16(rope) ||
        !aligned16(Q) || !aligned16(K) || !aligned16(V))
        return REFUSED;
    const long long chunks = static_cast<long long>(rows) * (heads + 2) * (head_dim / 8);
    if (chunks > 0x7fffffffLL) return REFUSED;
    qkv_split_rope_kernel<<<static_cast<unsigned>((chunks + 255) / 256), 256, 0, stream>>>(
        qkv, rope, Q, K, V, rows, heads, head_dim);
    return static_cast<int>(cudaGetLastError());
}

int bias_qkv_split(const __nv_bfloat16* qkv, const __nv_bfloat16* bias, __nv_bfloat16* Q,
                   __nv_bfloat16* K, __nv_bfloat16* V, int rows, int dim, cudaStream_t stream) {
    if (rows < 1 || dim < 8 || (dim & 7) || !aligned16(qkv) || !aligned16(bias) || !aligned16(Q) ||
        !aligned16(K) || !aligned16(V))
        return REFUSED;
    const long long chunks = static_cast<long long>(rows) * 3 * (dim / 8);
    if (chunks > 0x7fffffffLL) return REFUSED;
    bias_qkv_split_kernel<<<static_cast<unsigned>((chunks + 255) / 256), 256, 0, stream>>>(
        qkv, bias, Q, K, V, rows, dim);
    return static_cast<int>(cudaGetLastError());
}

int action_in_norm(const __nv_bfloat16* noise, const __nv_bfloat16* w_in, const __nv_bfloat16* b_in,
                   __nv_bfloat16* x, const __nv_bfloat16* weight, const __nv_bfloat16* style,
                   __nv_bfloat16* out, __nv_bfloat16* gate_out, int rows, float eps, cudaStream_t stream) {
    if (rows < 1) return static_cast<int>(cudaErrorInvalidValue);
    action_in_norm_kernel<<<rows, 256, 0, stream>>>(noise, w_in, b_in, x, weight, style, out, gate_out, eps);
    return static_cast<int>(cudaGetLastError());
}

int action_out_residual(const __nv_bfloat16* x, const __nv_bfloat16* w_out, const __nv_bfloat16* b_out,
                        __nv_bfloat16* action, __nv_bfloat16* noise, __nv_bfloat16* trace_x,
                        __nv_bfloat16* trace_delta, int rows, cudaStream_t stream) {
    if (rows < 1) return static_cast<int>(cudaErrorInvalidValue);
    action_out_residual_kernel<<<rows, 256, 0, stream>>>(x, w_out, b_out, action, noise, trace_x, trace_delta);
    return static_cast<int>(cudaGetLastError());
}

}  // namespace pi05_dec_fused_bf16
}  // namespace flash_rt
