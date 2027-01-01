// SPDX-License-Identifier: Apache-2.0
//
// C ABI of the certified LM-head argmax streamed by TMA (SM 10.0 build), next to csrc/hybrid_sm120/hybrid_sm120.h.
#pragma once

#include "hybrid_sm120/hybrid_sm120.h"

#ifdef __cplusplus
extern "C" {
#endif

// Both entries: with h->q4 null and h->s4 set, s4 is the int8 copy stored as the kernel reads it, box after box --
// [ceil(ncp / 256)][K / 128][256 rows][128 columns], rows past ncp zero -- and h->q is not read.
// frt_hy_cert_argmax (one int8 stage: q4 is not read) with the same tokens, on the same head and scratch; K <= 4096 and
// a multiple of 512. The two calls can follow one another on one frt_hy_cert_head: each leaves its state clean.
int frt_hy_cert_argmax_tma(const frt_hy_cert_head* h, const void* x, int ldx, int R, int64_t* am, cudaStream_t s, int pdl);

// The same with x in two int8 terms and integer products: no conversion of the weights, an exact coarse sum. h->nrm holds
// 64 floats here.
int frt_hy_cert_argmax_i8(const frt_hy_cert_head* h, const void* x, int ldx, int R, int64_t* am, cudaStream_t s, int pdl);

#ifdef __cplusplus
}
#endif
