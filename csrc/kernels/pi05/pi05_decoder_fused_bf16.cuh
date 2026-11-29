// SPDX-License-Identifier: Apache-2.0
#pragma once

// Fused BF16 passes of the Pi0.5 action expert.
//
// The action expert runs ten denoising steps of eighteen layers over a few
// dozen rows. Its GEMMs are bound by the weight stream; what is left is the
// number of small launches around them. These kernels fold the elementwise
// stages that follow a projection into one launch each.
//
// Inputs and outputs are BF16 and the arithmetic of each fused stage is the
// arithmetic of the kernels it replaces, in the same order with the same
// roundings and the same reduction order: residual_ada_norm is bit-identical
// to gate_mul_residual followed by ada_rms_norm_style. The two action
// projections are computed here instead of by a library GEMM and can differ
// from it in FP32 summation order only.
//
// Plain launches: the kernels do not use programmatic dependent launch.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace flash_rt {
namespace pi05_dec_fused_bf16 {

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
