// SPDX-License-Identifier: Apache-2.0
//
// C ABI of the DFlash 2 candidate selector (SM 10.0 build), next to csrc/hybrid_sm120/hybrid_sm120.h.
#pragma once

#include <cuda_runtime_api.h>

#ifdef __cplusplus
extern "C" {
#endif

// frt_hy_df_topk_v2's arguments and results (drafts, ids32, the slice lists pv / pi, top_vals), for rows <= 16,
// slices == 128, at most 256 logits a slice, rank 256; scratch as there (its counter zero, and left zero).
int frt_hy_df_topk_v3(const float* logits, int rows, int V, int slices, float* pv, int* pi, const void* hid,
                      const void* pred_cb, const void* succ_cb, const long long* anchor, long long* drafts,
                      float* top_vals, int rank, float softcap, const int* vmap, int* ids32, void* scratch,
                      cudaStream_t s, int pdl);

#ifdef __cplusplus
}
#endif
