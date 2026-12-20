// SPDX-License-Identifier: Apache-2.0
//
// MXFP8 x MXFP8 GEMM on cuBLASLt whose epilogue writes MXFP8 (Thor): y = MXFP8(epi(alpha * acc + bias)), E4M3 values
// with UE8M0 scales per 32 outputs computed by cuBLASLt (D block scaling), the scales in the tiled 128 x 4 layout a
// block-scaled operand takes -- the next GEMM reads the output as its activations. The vision tower's fc1 (GELU-bias)
// feeds fc2 this way: the BF16 activation (27 MB at 3192 x 4352) is neither written nor re-read for frt_hy_quant_mx8.
// Values: the GELU output is quantized from FP32 (the BF16 path rounds it to BF16 first) by cuBLASLt's scale rule.
#include <cublasLt.h>
#include <cuda_bf16.h>

#include <cstdio>
#include <mutex>
#include <string>
#include <unordered_map>

#include "hybrid_sm120/hybrid_sm120.h"

namespace frt_hybrid {
namespace {

struct Mx8Plan {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr, ld = nullptr;
  cublasLtMatmulAlgo_t algo;
};

struct Mx8Lt {
  std::mutex mu;
  cublasLtHandle_t h = nullptr;
  void* ws = nullptr;
  float* consts = nullptr;   // device {0, 1}
  size_t ws_bytes = 32u << 20;
  std::unordered_map<std::string, Mx8Plan> plans;
  int last_status = 0;
};

Mx8Lt& mx() {
  static Mx8Lt s;
  return s;
}

#define MX_OK(x)                                            \
  do {                                                      \
    cublasStatus_t _st = (x);                               \
    if (_st != CUBLAS_STATUS_SUCCESS) { L.last_status = (int)_st; return nullptr; } \
  } while (0)

Mx8Plan* plan_for(const frt_hy_lt_gemm_args& a) {
  Mx8Lt& L = mx();
  char key[128];
  snprintf(key, sizeof key, "%d/%d/%d/%d/%d", a.M, a.N, a.K, a.gelu, a.split_k);
  auto it = L.plans.find(key);
  if (it != L.plans.end()) return &it->second;
  Mx8Plan p;
  MX_OK(cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
  MX_OK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta));
  MX_OK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb));
  const cublasLtPointerMode_t pm = CUBLASLT_POINTER_MODE_DEVICE;
  MX_OK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pm, sizeof pm));
  const cublasLtEpilogue_t ep = a.gelu ? CUBLASLT_EPILOGUE_GELU_BIAS : CUBLASLT_EPILOGUE_BIAS;
  const cudaDataType_t bt = CUDA_R_16BF;
  MX_OK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof ep));
  MX_OK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bt, sizeof bt));
  const void* dummy = L.ws;
  MX_OK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &dummy, sizeof dummy));
  const cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
  MX_OK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof sm));
  MX_OK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof sm));
  MX_OK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_D_OUT_SCALE_MODE, &sm, sizeof sm));
  MX_OK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dummy, sizeof dummy));
  MX_OK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dummy, sizeof dummy));
  MX_OK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_D_OUT_SCALE_POINTER, &dummy, sizeof dummy));
  MX_OK(cublasLtMatrixLayoutCreate(&p.la, CUDA_R_8F_E4M3, a.K, a.N, a.K));
  MX_OK(cublasLtMatrixLayoutCreate(&p.lb, CUDA_R_8F_E4M3, a.K, a.M, a.K));
  MX_OK(cublasLtMatrixLayoutCreate(&p.lc, CUDA_R_16BF, a.N, a.M, a.N));
  MX_OK(cublasLtMatrixLayoutCreate(&p.ld, CUDA_R_8F_E4M3, a.N, a.M, a.N));
  cublasLtMatmulPreference_t pref;
  MX_OK(cublasLtMatmulPreferenceCreate(&pref));
  MX_OK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &L.ws_bytes,
                                             sizeof L.ws_bytes));
  cublasLtMatmulHeuristicResult_t res[8];
  int n = 0;
  const cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(L.h, p.op, p.la, p.lb, p.lc, p.ld, pref, 8, res, &n);
  cublasLtMatmulPreferenceDestroy(pref);
  if (st != CUBLAS_STATUS_SUCCESS || n < 1) { L.last_status = st != CUBLAS_STATUS_SUCCESS ? (int)st : 99; return nullptr; }
  int pick = (a.split_k == 2 && n > 1 && a.N <= 4096 && a.K >= 4096 && a.M >= 256) ? 1 : 0;
  p.algo = res[pick].algo;
  return &(L.plans[key] = p);
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

// a: format FP8, w / w_sf (weight), x / x_sf (MXFP8 activations), alpha (device scalar), M, N, K, bias (BF16, required),
// gelu, split_k (2: the second heuristic result for narrow outputs, as frt_hy_lt_gemm); y: E4M3 [M][N] (ldy = N) and
// ysf: its UE8M0 scales, tiled. c_scratch: a BF16 [M][N] buffer (the C operand's layout; not read, beta = 0).
extern "C" int frt_hy_lt_gemm_mx8out(const frt_hy_lt_gemm_args* a, void* ysf, void* c_scratch, cudaStream_t s) {
  Mx8Lt& L = mx();
  std::lock_guard<std::mutex> g(L.mu);
  if (a->format != FRT_HY_FP8 || !a->bias || !a->w_sf || !a->x_sf || !ysf || !c_scratch || a->N % 32 || a->K % 32)
    return 1;
  if (!L.h) {
    if (cublasLtCreate(&L.h) != CUBLAS_STATUS_SUCCESS) return 20;
    if (cudaMalloc(&L.ws, L.ws_bytes) != cudaSuccess) return 21;
    const float c[2] = {0.f, 1.f};
    if (cudaMalloc(&L.consts, sizeof c) != cudaSuccess) return 21;
    if (cudaMemcpy(L.consts, c, sizeof c, cudaMemcpyHostToDevice) != cudaSuccess) return 21;
  }
  Mx8Plan* p = plan_for(*a);
  if (!p) return 1000 + L.last_status;
  if (cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &a->bias, sizeof a->bias) ||
      cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a->w_sf, sizeof a->w_sf) ||
      cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &a->x_sf, sizeof a->x_sf) ||
      cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_D_OUT_SCALE_POINTER, &ysf, sizeof ysf))
    return 23;
  const cublasStatus_t st = cublasLtMatmul(L.h, p->op, a->alpha, a->w, p->la, a->x, p->lb, L.consts, c_scratch, p->lc,
                                           a->y, p->ld, &p->algo, L.ws, L.ws_bytes, s);
  return st == CUBLAS_STATUS_SUCCESS ? 0 : 30 + (int)st;
}
