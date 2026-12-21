// SPDX-License-Identifier: Apache-2.0
#pragma once
// partials_attention (nvfp4_skinny_attention_sm120.cuh) for several samples
// in one launch: a skinny NVFP4 projection GEMM ran over the rows of all
// samples, and each sample attends over its own keys only.
//
//   partials  fp32 [splits][batch * rows][n_proj]; sample b's query rows are
//             [b * rows, (b + 1) * rows).
//   self  (k_ext == nullptr): sample b's keys are its own rows (K / V columns
//             of the same partials, as partials_attention); kv_rows == rows,
//             kv_used == nullptr.
//   cross (k_ext != nullptr): K / V BF16 [batch * kv_rows, kv_ld]; sample b
//             attends to rows [b * kv_rows, b * kv_rows + n_b), n_b =
//             kv_used[b] (device int per sample, clamped to [1, kv_rows]) or
//             kv_rows when kv_used is null. kv_used is read before the grid
//             dependency wait: no kernel of the current PDL chain may write it.
//   out       BF16 [batch * rows, heads * hd].
//
// Per sample the arithmetic is partials_attention's with kv_seq = n_b (same
// staging, the same key ranges per warp, the same merge), so a sample's
// output equals partials_attention run on that sample alone, bit for bit.
// hd == 48 or 64. A sample's keys are staged in shared memory whole: kv_rows
// is refused past what the device's opt-in shared memory holds (about 480
// keys at hd 48, 350 at hd 64 on sm_120). No NVFP4 output variant.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace flash_rt {
namespace nvfp4_skinny {

int partials_attention_batched(const float* partials, int splits, const float* a_gs, const float* w_gs,
                               const __nv_bfloat16* bias, int n_proj, const __nv_bfloat16* k_ext,
                               const __nv_bfloat16* v_ext, int kv_ld, int kv_rows, const int* kv_used,
                               bool kv_static, __nv_bfloat16* out, int batch, int rows, int heads, int hd,
                               float scale, bool pdl, cudaStream_t stream);

}  // namespace nvfp4_skinny
}  // namespace flash_rt
