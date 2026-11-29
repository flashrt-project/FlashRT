// SPDX-License-Identifier: Apache-2.0
// Fused BF16 passes of the Pi0.5 action expert. See the header.
#include "pi05_decoder_fused_bf16.cuh"

#include <cstddef>

#include "common.cuh"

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

}  // namespace

int residual_ada_norm(const __nv_bfloat16* x, __nv_bfloat16* residual, const __nv_bfloat16* gate,
                      const __nv_bfloat16* weight, const __nv_bfloat16* style, __nv_bfloat16* out,
                      __nv_bfloat16* gate_out, int rows, int dim, float eps, cudaStream_t stream) {
    if (dim != 1024 || rows < 1) return static_cast<int>(cudaErrorInvalidValue);
    residual_ada_norm_kernel<1024><<<rows, 256, 0, stream>>>(x, residual, gate, weight, style, out, gate_out,
                                                              eps);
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
