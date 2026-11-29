// SPDX-License-Identifier: Apache-2.0
#pragma once

// Fused BF16 passes of Pi0.5.
//
// The action expert runs ten denoising steps of eighteen layers over a few
// dozen rows. Its GEMMs are bound by the weight stream; what is left is the
// number of small launches around them. These kernels fold the elementwise
// stages that follow a projection into one launch each; residual_rms_norm
// does the same for the prefix layers' residual and norm.
//
// Inputs and outputs are BF16 and the arithmetic of each fused stage is the
// arithmetic of the kernels it replaces, in the same order with the same
// roundings and the same reduction order: residual_ada_norm is bit-identical
// to gate_mul_residual followed by ada_rms_norm_style, residual_rms_norm to
// residual_add followed by rms_norm. The two action projections are computed
// here instead of by a library GEMM and can differ from it in FP32 summation
// order only.
//
// geglu, qkv_split_rope and bias_qkv_split are the shared one-element-per-
// thread passes (gate_geglu; qkv_split_rope; add_bias_bf16 + qkv_split) over
// 16-byte chunks: the same arithmetic per element, bit-identical results,
// fewer threads per byte. Their operands are 16-byte aligned; they return
// REFUSED, having launched nothing, for operands they cannot take.
//
// Every function returns 0 on success and otherwise a cudaError_t value
// (or REFUSED).
//
// Plain launches: the kernels do not use programmatic dependent launch.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace flash_rt {
namespace pi05_dec_fused_bf16 {

// A chunked pass did not launch: unaligned operand, or not whole chunks.
constexpr int REFUSED = -1;

// residual += x * gate; then the adaptive RMS norm of the updated row with
// style (scale | shift | gate, 3 * dim per row) and the norm weight into
// `out`; gate_out receives the style gate. x is a GEMM's BF16 output. The
// arithmetic of gate_mul_residual followed by ada_rms_norm_style. dim = 1024.
// x may alias out, and gate may alias gate_out.
int residual_ada_norm(const __nv_bfloat16* x, __nv_bfloat16* residual,
                      const __nv_bfloat16* gate, const __nv_bfloat16* weight,
                      const __nv_bfloat16* style, __nv_bfloat16* out,
                      __nv_bfloat16* gate_out, int rows, int dim, float eps,
                      cudaStream_t stream);

// The same for a pipeline that keeps the modulation in FP32: one FP32 row
// [3 * dim] (scale | shift | gate, 16-byte aligned) for every row of the
// launch, no norm weight; the apply is fma(x * rms, 1 + scale, shift) and the
// gate is the FP32 gate rounded to BF16. dim = 1024.
int residual_ada_norm_f32m(const __nv_bfloat16* x, __nv_bfloat16* residual, const __nv_bfloat16* gate,
                           const float* modulation, __nv_bfloat16* out, __nv_bfloat16* gate_out,
                           int rows, int dim, float eps, cudaStream_t stream);

// The action input projection with FP32 parameters and that norm:
// x = bf16(bf16(chain) + b_in) with chain the fma chain over the 32 inputs
// in ascending order from +0 (noise [rows, 32] BF16, w_in [32, 1024] FP32,
// b_in [1024] FP32), then the adaptive RMS norm of x with the FP32
// modulation row into `out` and the gate into `gate_out`.
int action_in_norm_f32(const __nv_bfloat16* noise, const float* w_in, const float* b_in, __nv_bfloat16* x,
                       const float* modulation, __nv_bfloat16* out, __nv_bfloat16* gate_out, int rows,
                       float eps, cudaStream_t stream);

// residual += x; then the RMS norm of the updated row with the norm weight
// into `out`. The arithmetic of residual_add followed by rms_norm.
// dim = 2048. x may alias out.
int residual_rms_norm(const __nv_bfloat16* x, __nv_bfloat16* residual,
                      const __nv_bfloat16* weight, __nv_bfloat16* out,
                      int rows, int dim, float eps, cudaStream_t stream);

// The same with the norm's weight as an FP32 vector [dim] (x * rms * w, w as
// stored), and the norm alone of a row that is not updated (x is read, not
// written; x and out must be different buffers). dim = 2048; the weight
// 8-byte aligned.
int residual_rms_norm_f32w(const __nv_bfloat16* x, __nv_bfloat16* residual, const float* weight,
                           __nv_bfloat16* out, int rows, int dim, float eps, cudaStream_t stream);
int rms_norm_f32w(const __nv_bfloat16* x, const float* weight, __nv_bfloat16* out, int rows, int dim,
                  float eps, cudaStream_t stream);

// out = gelu(gate) * up over n elements (n a multiple of 8), gate_geglu's
// arithmetic. out may be gate or up.
int geglu(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out,
          long long n, cudaStream_t stream);

// qkv [rows, (heads + 2) * head_dim] -> Q [rows, heads * head_dim] and
// K [rows, head_dim] with RoPE from rope [rows, head_dim] (cos, sin pairs),
// V [rows, head_dim] copied: qkv_split_rope's arithmetic.
int qkv_split_rope(const __nv_bfloat16* qkv, const __nv_bfloat16* rope,
                   __nv_bfloat16* Q, __nv_bfloat16* K, __nv_bfloat16* V,
                   int rows, int heads, int head_dim, cudaStream_t stream);

// Q | K | V [rows, dim] = bf16(qkv [rows, 3 * dim] + bias [3 * dim]):
// add_bias_bf16 followed by qkv_split. qkv is not modified.
int bias_qkv_split(const __nv_bfloat16* qkv, const __nv_bfloat16* bias,
                   __nv_bfloat16* Q, __nv_bfloat16* K, __nv_bfloat16* V,
                   int rows, int dim, cudaStream_t stream);

// Action input projection (K = 32, N = 1024, W_in [32, 1024]) with bias,
// written to the residual stream x, followed by the first layer's adaptive
// RMS norm into `out` (weight, style as above). One CTA per row.
int action_in_norm(const __nv_bfloat16* noise, const __nv_bfloat16* w_in,
                   const __nv_bfloat16* b_in, __nv_bfloat16* x,
                   const __nv_bfloat16* weight, const __nv_bfloat16* style,
                   __nv_bfloat16* out, __nv_bfloat16* gate_out, int rows,
                   float eps, cudaStream_t stream);

// Action output projection (K = 1024, N = 32, W_out [1024, 32]) with bias
// into `action`, the optional trace copies (pre-update noise, increment),
// then the in-place BF16 update noise += action. One CTA per row.
int action_out_residual(const __nv_bfloat16* x, const __nv_bfloat16* w_out,
                        const __nv_bfloat16* b_out, __nv_bfloat16* action,
                        __nv_bfloat16* noise, __nv_bfloat16* trace_x,
                        __nv_bfloat16* trace_delta, int rows, cudaStream_t stream);

}  // namespace pi05_dec_fused_bf16
}  // namespace flash_rt
