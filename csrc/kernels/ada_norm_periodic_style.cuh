// SPDX-License-Identifier: Apache-2.0
#pragma once

// Adaptive RMS norms whose style rows repeat: row r reads style row
// r % style_rows. A batch of action chunks then reads one chunk's styles
// (style_rows = the chunk's rows) instead of a copy tiled once per sample.
//
// Each is the kernel of the same name without the suffix (norm.cu,
// fusion.cu) with that one change to the style row: the same per-element
// expressions, block size and reduction, compiled with the same flags, so
// with style_rows = seq_len the bits are those kernels' bits.
//
// Returns 0, a cudaError_t value, or REFUSED (nothing launched) for
// style_rows < 1, seq_len < 1 or an odd dim.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace flash_rt {
namespace periodic_style {

constexpr int REFUSED = -1;

// out = norm(x) * (1 + scale) + shift; gate_out = gate (the style's thirds).
int ada_rms_norm_style(const __nv_bfloat16* x, const __nv_bfloat16* weight, const __nv_bfloat16* style,
                       __nv_bfloat16* out, __nv_bfloat16* gate_out, int seq_len, int dim, int style_rows,
                       float eps, cudaStream_t stream);

// As ada_rms_norm_style, quantized to FP8 E4M3 with the static scale *d_scale.
int ada_rms_norm_style_fp8(const __nv_bfloat16* x, const __nv_bfloat16* weight, const __nv_bfloat16* style,
                           __nv_fp8_e4m3* out, __nv_bfloat16* gate_out, int seq_len, int dim, int style_rows,
                           float eps, const float* d_scale, cudaStream_t stream);

// residual += x * gate, then ada_rms_norm_style_fp8 of the new residual.
int gate_residual_ada_norm_fp8(__nv_bfloat16* residual, const __nv_bfloat16* x, const __nv_bfloat16* gate,
                               const __nv_bfloat16* weight, const __nv_bfloat16* style, __nv_fp8_e4m3* out,
                               __nv_bfloat16* gate_out, int seq_len, int dim, int style_rows, float eps,
                               const float* d_scale, cudaStream_t stream);

}  // namespace periodic_style
}  // namespace flash_rt
