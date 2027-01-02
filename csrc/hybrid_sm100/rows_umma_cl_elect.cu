// SPDX-License-Identifier: Apache-2.0
//
// The kernels of rows_umma_cl.cu with their copies and MMAs issued by an elected lane of a warp that walks as a whole
// (FRT_HY_UMMA_CL_ELECT there), under entries of their own: frt_hy_rows_umma_cl_elect, frt_hy_rows_fp4_umma_cl_elect,
// frt_hy_rows_mx8_umma_cl_elect, and their own knobs, frt_hy_rows_umma_cl_knob_elect. The same values.
#define FRT_HY_UMMA_CL_ELECT
#define frt_hy_rows_umma_cl frt_hy_rows_umma_cl_elect
#define frt_hy_rows_umma_cl_knob frt_hy_rows_umma_cl_knob_elect
#define frt_hy_rows_fp4_umma_cl frt_hy_rows_fp4_umma_cl_elect
#define frt_hy_rows_mx8_umma_cl frt_hy_rows_mx8_umma_cl_elect
#define frt_hy_umma_cl_probe frt_hy_umma_cl_probe_elect
#include "hybrid_sm100/rows_umma_cl.cu"
