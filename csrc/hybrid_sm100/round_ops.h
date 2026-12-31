// SPDX-License-Identifier: Apache-2.0
//
// C ABI of a verify round's bookkeeping kernels (SM 10.0 build), next to csrc/hybrid_sm120/hybrid_sm120.h.
#pragma once

#include <cuda_runtime_api.h>

#ifdef __cplusplus
extern "C" {
#endif

// n (<= 64) 64-bit words at src into host-mapped memory host_dst[0, n), then *seq += 1 (device) and host_dst[n] = *seq,
// ordered for a host that polls host_dst[n]: when it reads the new count, the n words are there. No copy engine and no
// end of the stream's work to wait for.
int frt_hy_put_host_seq(const void* src, void* host_dst, int n, void* seq, cudaStream_t s, int pdl);

// The first rows of a draft block [B][H] BF16: x[0] = the embedding of *anchor, x[1 ..] = x_mask (one row), hb = the
// RMSNorm of x (frt_hy_rmsnorm_strided's values with offset 0; hb_mask: that of x_mask, made once), *pos32 =
// *anchor_pos. The embedding comes from cache[map[id]] when map and cache are given and map[id] >= 0, else from table
// (host-mapped or device memory). H <= 5120, a multiple of 8.
int frt_hy_df_block_begin(const void* anchor, const void* anchor_pos, const int* map, const void* cache, const void* table,
                          const void* x_mask, const void* hb_mask, const void* norm_w, float eps, void* x, void* hb,
                          int* pos32, int B, int H, cudaStream_t s, int pdl);

#ifdef __cplusplus
}
#endif
