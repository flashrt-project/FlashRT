// SPDX-License-Identifier: Apache-2.0
//
// C ABI of the rows copy (SM 10.0 build), next to rows_umma.h.
#pragma once

#include <cuda_runtime_api.h>

#ifdef __cplusplus
extern "C" {
#endif

// dst[r][0, n) = src[r][0, n) for r < R: BF16 rows with row strides lds / ldd (elements); n and the strides multiples
// of 8, the rows 16-byte aligned. The copy of a strided tensor assignment on a kernel whose parameters are the two
// addresses and four integers.
int frt_hy_copy_rows(const void* src, int lds, void* dst, int ldd, int R, int n, cudaStream_t s, int pdl);

#ifdef __cplusplus
}
#endif
