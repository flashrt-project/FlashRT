#include "gemm_runner.h"
#include <algorithm>
#include <iostream>
#include <vector>

// ================================================================
// GemmRunner: cuBLASLt-based GEMM for FP8/NVFP4 on Blackwell
// Direct C++ calls, zero Python overhead
// ================================================================

GemmRunner::GemmRunner() {
    CUBLAS_CHECK(cublasLtCreate(&handle_));
    workspace_size_ = 256 * 1024 * 1024;  // 256 MB workspace (enables split-K etc.)
    CUDA_CHECK(cudaMalloc(&workspace_, workspace_size_));
    // Pre-allocate device scale storage for fp8_run
    CUDA_CHECK(cudaMalloc(&d_scale_a_, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_scale_b_, sizeof(float)));
}

GemmRunner::~GemmRunner() {
    // Destroy cached descriptors
    for (auto& [key, entry] : gemm_cache_) {
        cublasLtMatrixLayoutDestroy(entry.A_desc);
        cublasLtMatrixLayoutDestroy(entry.B_desc);
        if (entry.has_C_desc) cublasLtMatrixLayoutDestroy(entry.C_desc);
        cublasLtMatrixLayoutDestroy(entry.D_desc);
        cublasLtMatmulDescDestroy(entry.matmul_desc);
    }
    gemm_cache_.clear();
    for (auto& [key, entry] : selected_cache_) {
        cublasLtMatrixLayoutDestroy(entry.A_desc);
        cublasLtMatrixLayoutDestroy(entry.B_desc);
        cublasLtMatrixLayoutDestroy(entry.D_desc);
        cublasLtMatmulDescDestroy(entry.matmul_desc);
    }
    selected_cache_.clear();
    if (d_scale_b_) cudaFree(d_scale_b_);
    if (d_scale_a_) cudaFree(d_scale_a_);
    if (workspace_) cudaFree(workspace_);
    if (handle_) cublasLtDestroy(handle_);
}

// ================================================================
// Descriptor cache: create once, reuse across all calls
// ================================================================
GemmRunner::CachedGemm& GemmRunner::get_or_create_cached(GemmType type, int M, int N, int K) {
    GemmKey key{static_cast<int>(type), M, N, K};
    auto it = gemm_cache_.find(key);
    if (it != gemm_cache_.end()) return it->second;

    CachedGemm entry;
    cublasLtOrder_t row_order = CUBLASLT_ORDER_ROW;
    cublasOperation_t op_N = CUBLAS_OP_N;
    cublasOperation_t op_T = CUBLAS_OP_T;

#ifdef ENABLE_NVFP4
    if (type == FP4_NN_DEV) {
        CUBLAS_CHECK(cublasLtMatmulDescCreate(&entry.matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_T, sizeof(op_T)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_N, sizeof(op_N)));

        int32_t block_scale = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc,
            CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &block_scale, sizeof(block_scale)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc,
            CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &block_scale, sizeof(block_scale)));

        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&entry.A_desc, CUDA_R_4F_E2M1, K, N, K));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&entry.B_desc, CUDA_R_4F_E2M1, K, M, K));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&entry.C_desc, CUDA_R_16BF, N, M, N));
        entry.has_C_desc = true;
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&entry.D_desc, CUDA_R_16BF, N, M, N));
    } else
#endif
    if (type == FP8_NN_DEV) {
        CUBLAS_CHECK(cublasLtMatmulDescCreate(&entry.matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_N, sizeof(op_N)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_N, sizeof(op_N)));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&entry.A_desc, CUDA_R_8F_E4M3, M, K, K));
        CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(entry.A_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&entry.B_desc, CUDA_R_8F_E4M3, K, N, N));
        CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(entry.B_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&entry.D_desc, CUDA_R_16BF, M, N, N));
        CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(entry.D_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));
    } else if (type == FP8_NN_DEV_FP16) {
        // FP8 NN with FP16 output: same A/B layouts as FP8_NN_DEV.
        CUBLAS_CHECK(cublasLtMatmulDescCreate(&entry.matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_N, sizeof(op_N)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_N, sizeof(op_N)));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&entry.A_desc, CUDA_R_8F_E4M3, M, K, K));
        CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(entry.A_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&entry.B_desc, CUDA_R_8F_E4M3, K, N, N));
        CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(entry.B_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&entry.D_desc, CUDA_R_16F, M, N, N));
        CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(entry.D_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));
    } else if (type == FP8_NT_DEV) {
        CUBLAS_CHECK(cublasLtMatmulDescCreate(&entry.matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_N, sizeof(op_N)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_T, sizeof(op_T)));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&entry.A_desc, CUDA_R_8F_E4M3, M, K, K));
        CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(entry.A_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&entry.B_desc, CUDA_R_8F_E4M3, N, K, K));
        CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(entry.B_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&entry.D_desc, CUDA_R_16BF, M, N, N));
        CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(entry.D_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));
    } else if (type == BF16_NN_FP32) {
        CUBLAS_CHECK(cublasLtMatmulDescCreate(&entry.matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_N, sizeof(op_N)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_N, sizeof(op_N)));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&entry.A_desc, CUDA_R_16BF, M, K, K));
        CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(entry.A_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&entry.B_desc, CUDA_R_16BF, K, N, N));
        CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(entry.B_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&entry.D_desc, CUDA_R_32F, M, N, N));
        CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(entry.D_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));
    } else if (type == FP16_NN) {
        // FP16 no-transpose: D(M,N) = A(M,K) @ B(K,N)
        CUBLAS_CHECK(cublasLtMatmulDescCreate(&entry.matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_N, sizeof(op_N)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_N, sizeof(op_N)));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&entry.A_desc, CUDA_R_16F, M, K, K));
        CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(entry.A_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&entry.B_desc, CUDA_R_16F, K, N, N));
        CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(entry.B_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&entry.D_desc, CUDA_R_16F, M, N, N));
        CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(entry.D_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));
    } else {
        // BF16_NN or BF16_NN_RES
        CUBLAS_CHECK(cublasLtMatmulDescCreate(&entry.matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_N, sizeof(op_N)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_N, sizeof(op_N)));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&entry.A_desc, CUDA_R_16BF, M, K, K));
        CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(entry.A_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&entry.B_desc, CUDA_R_16BF, K, N, N));
        CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(entry.B_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&entry.D_desc, CUDA_R_16BF, M, N, N));
        CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(entry.D_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));
    }

    // Get heuristic top-1 algorithm as default
    cublasLtMatmulPreference_t preference;
    CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&preference));
    CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(preference,
        CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size_, sizeof(workspace_size_)));

    int returned_results = 0;
    cublasLtMatmulHeuristicResult_t heuristic;
    auto C_layout = entry.has_C_desc ? entry.C_desc : entry.D_desc;
    CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(handle_, entry.matmul_desc,
        entry.A_desc, entry.B_desc, C_layout, entry.D_desc,
        preference, 1, &heuristic, &returned_results));
    cublasLtMatmulPreferenceDestroy(preference);

    if (returned_results == 0) {
        throw std::runtime_error("cuBLASLt: no algorithm found for cached GEMM");
    }
    entry.algo = heuristic.algo;
    if (type == BF16_NN_UNSPLIT) {
        auto split_of = [](const cublasLtMatmulAlgo_t& algo) {
            int split_k = 0;
            size_t written = 0;
            CUBLAS_CHECK(cublasLtMatmulAlgoConfigGetAttribute(&algo,
                CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &split_k, sizeof(split_k), &written));
            return split_k;
        };
        // The first of the library's ranked algorithms that keeps the inner
        // dimension in one piece.
        constexpr int kRanked = 32;
        cublasLtMatmulHeuristicResult_t ranked[kRanked];
        int found = 0;
        cublasLtMatmulPreference_t pref;
        CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref,
            CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size_, sizeof(workspace_size_)));
        CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(handle_, entry.matmul_desc,
            entry.A_desc, entry.B_desc, C_layout, entry.D_desc,
            pref, kRanked, ranked, &found));
        cublasLtMatmulPreferenceDestroy(pref);
        bool chosen = false;
        for (int i = 0; i < found && !chosen; ++i) {
            if (ranked[i].state != CUBLAS_STATUS_SUCCESS || split_of(ranked[i].algo) != 1) continue;
            entry.algo = ranked[i].algo;
            chosen = true;
        }
        if (!chosen) {
            // Every ranked algorithm splits (a few rows of a wide inner
            // dimension): the default with its split removed, if the
            // library accepts that configuration for the shape.
            cublasLtMatmulAlgo_t whole = heuristic.algo;
            const int one = 1;
            const uint32_t no_reduction = CUBLASLT_REDUCTION_SCHEME_NONE;
            CUBLAS_CHECK(cublasLtMatmulAlgoConfigSetAttribute(&whole,
                CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &one, sizeof(one)));
            CUBLAS_CHECK(cublasLtMatmulAlgoConfigSetAttribute(&whole,
                CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &no_reduction, sizeof(no_reduction)));
            cublasLtMatmulHeuristicResult_t checked;
            const cublasStatus_t status = cublasLtMatmulAlgoCheck(handle_, entry.matmul_desc,
                entry.A_desc, entry.B_desc, C_layout, entry.D_desc, &whole, &checked);
            if (status == CUBLAS_STATUS_SUCCESS && checked.state == CUBLAS_STATUS_SUCCESS
                    && checked.workspaceSize <= workspace_size_ && split_of(checked.algo) == 1) {
                entry.algo = checked.algo;
                chosen = true;
            }
        }
        if (!chosen) {
            throw std::runtime_error("cuBLASLt: no algorithm without a split of the inner dimension for "
                                     + std::to_string(M) + "x" + std::to_string(N) + "x" + std::to_string(K));
        }
    }

    auto [inserted_it, _] = gemm_cache_.emplace(key, entry);
    return inserted_it->second;
}

// ================================================================
// Autotune: benchmark top-N algorithms and pick the fastest
// ================================================================
void GemmRunner::autotune_cached(CachedGemm& entry, void* A, void* B, void* D,
                                  float alpha, float beta, int num_algos,
                                  float* d_scale_a, float* d_scale_b) {
    // Update scale pointers if FP8
    if (d_scale_a) {
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc,
            CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_scale_a, sizeof(d_scale_a)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc,
            CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_scale_b, sizeof(d_scale_b)));
    }

    auto C_layout = entry.has_C_desc ? entry.C_desc : entry.D_desc;

    cublasLtMatmulPreference_t preference;
    CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&preference));
    CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(preference,
        CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size_, sizeof(workspace_size_)));

    std::vector<cublasLtMatmulHeuristicResult_t> heuristics(num_algos);
    int returned_results = 0;
    CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(handle_, entry.matmul_desc,
        entry.A_desc, entry.B_desc, C_layout, entry.D_desc,
        preference, num_algos, heuristics.data(), &returned_results));
    cublasLtMatmulPreferenceDestroy(preference);

    if (returned_results == 0) {
        std::cerr << "  autotune: no algorithms found, keeping default" << std::endl;
        return;
    }

    // Benchmark each algorithm
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    float best_ms = 1e9f;
    int best_idx = 0;
    const int warmup_iters = 3;
    const int bench_iters = 10;

    for (int i = 0; i < returned_results; ++i) {
        // Warmup
        bool algo_ok = true;
        for (int w = 0; w < warmup_iters; ++w) {
            cublasStatus_t st = cublasLtMatmul(handle_, entry.matmul_desc,
                &alpha, A, entry.A_desc, B, entry.B_desc,
                &beta, D, C_layout, D, entry.D_desc,
                &heuristics[i].algo, workspace_, workspace_size_, 0);
            if (st != CUBLAS_STATUS_SUCCESS) { algo_ok = false; break; }
        }
        if (!algo_ok) continue;
        CUDA_CHECK(cudaDeviceSynchronize());

        // Benchmark
        CUDA_CHECK(cudaEventRecord(start));
        for (int b = 0; b < bench_iters; ++b) {
            cublasLtMatmul(handle_, entry.matmul_desc,
                &alpha, A, entry.A_desc, B, entry.B_desc,
                &beta, D, C_layout, D, entry.D_desc,
                &heuristics[i].algo, workspace_, workspace_size_, 0);
        }
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        ms /= bench_iters;

        if (ms < best_ms) {
            best_ms = ms;
            best_idx = i;
        }
    }

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    entry.algo = heuristics[best_idx].algo;
    std::cout << "  autotune: tested " << returned_results << " algos, best="
              << best_idx << " (" << best_ms * 1000.0f << " us)" << std::endl;
}

void GemmRunner::autotune_bf16_nn(void* A, void* B, void* D,
                                   int M, int N, int K, int num_algos) {
    auto& entry = get_or_create_cached(BF16_NN, M, N, K);
    autotune_cached(entry, A, B, D, 1.0f, 0.0f, num_algos);
}

void GemmRunner::autotune_fp16_nn(void* A, void* B, void* D,
                                   int M, int N, int K, int num_algos) {
    auto& entry = get_or_create_cached(FP16_NN, M, N, K);
    autotune_cached(entry, A, B, D, 1.0f, 0.0f, num_algos);
}

void GemmRunner::autotune_fp8_nn_dev(void* A, void* B, void* D,
                                      int M, int N, int K,
                                      float* d_scale_a, float* d_scale_b,
                                      int num_algos) {
    auto& entry = get_or_create_cached(FP8_NN_DEV, M, N, K);
    autotune_cached(entry, A, B, D, 1.0f, 0.0f, num_algos, d_scale_a, d_scale_b);
}

void GemmRunner::autotune_fp8_nn_dev_fp16(void* A, void* B, void* D,
                                           int M, int N, int K,
                                           float* d_scale_a, float* d_scale_b,
                                           int num_algos) {
    auto& entry = get_or_create_cached(FP8_NN_DEV_FP16, M, N, K);
    autotune_cached(entry, A, B, D, 1.0f, 0.0f, num_algos, d_scale_a, d_scale_b);
}

// FP8 no-transpose with FP16 output: D_fp16 = A_fp8(M,K) @ B_fp8(K,N)
void GemmRunner::fp8_nn_dev_fp16(void* A, void* B, void* D,
                                  int M, int N, int K,
                                  float* d_scale_a, float* d_scale_b,
                                  cudaStream_t stream) {
    auto& entry = get_or_create_cached(FP8_NN_DEV_FP16, M, N, K);
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc,
        CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_scale_a, sizeof(d_scale_a)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc,
        CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_scale_b, sizeof(d_scale_b)));

    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasLtMatmul(handle_, entry.matmul_desc,
        &alpha, A, entry.A_desc, B, entry.B_desc,
        &beta, D, entry.D_desc, D, entry.D_desc,
        &entry.algo, workspace_, workspace_size_, stream));
}

void GemmRunner::autotune_fp8_nt_dev(void* A, void* B, void* D,
                                      int M, int N, int K,
                                      float* d_scale_a, float* d_scale_b,
                                      int num_algos) {
    auto& entry = get_or_create_cached(FP8_NT_DEV, M, N, K);
    autotune_cached(entry, A, B, D, 1.0f, 0.0f, num_algos, d_scale_a, d_scale_b);
}

// ================================================================
//  BF16 GEMM via cuBLASLt
//  Computes D = alpha * A @ B^T + beta * D
//  A: (M,K) row-major, B: (N,K) row-major → B^T is (K,N)
//
//  cuBLASLt uses column-major convention:
//    Row-major A(M,K) = Col-major A^T(K,M)
//    Row-major B(N,K) = Col-major B^T(K,N)
//    Goal: D = A @ B^T
//    In col-major: D^T = B @ A^T
//    So: cublasLt(B_col, A_col) where B_col = B^T(K,N), A_col = A^T(K,M)
//    op_B = CUBLAS_OP_T on B_row → gives B^T = col(K,N)  -> NO
//    Actually simpler: treat row-major as transposed col-major
// ================================================================
float GemmRunner::bf16_gemm(void* A, void* B, void* D,
                            int M, int N, int K,
                            float alpha, float beta,
                            int warmup, int iters) {
    // cuBLASLt is column-major. For row-major:
    //   D_row(M,N) = A_row(M,K) @ B_row(N,K)^T
    // Equivalent in col-major:
    //   D_col(N,M) = B_col(N,K) @ A_col(K,M)
    // where B_col(N,K) is B_row(N,K) interpreted as col-major with ld=K
    // and A_col(K,M) is A_row(M,K) interpreted as col-major with ld=K
    // But that gives D in (N,M) col-major = (M,N) row-major. Perfect.

    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatrixLayout_t A_desc, B_desc, D_desc;

    // Create matmul descriptor
    CUBLAS_CHECK(cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));

    // For col-major convention: D(N,M) = B(N,K) @ A(K,M)
    // B_row(N,K) in row-major = B_col with transB=T, or direct col with ld=K
    // A_row(M,K) in row-major = A_col with transA=T
    cublasOperation_t op_N = CUBLAS_OP_N;
    cublasOperation_t op_T = CUBLAS_OP_T;

    // D(N,M)_col = B(N,K) @ A^T(K,M)
    // B: row-major (N,K) → col-major: need to transpose. Set transa=T with shape (K,N)
    // Actually let's use the standard approach:
    //   In col-major: C(M,N) = op(A)(M,K) @ op(B)(K,N)
    //   With row-major data, flip M↔N:
    //   cublasLt: C_col(N,M) = B_col(N,K) * A_col(K,M)
    //   B_row(N,K) → col-major(K,N) with transa=CUBLAS_OP_T → op(B_col) = B^T(N,K)
    //   Hmm, this is getting confusing. Let me use the simple recipe:

    // Simple recipe for row-major: swap A and B, use CUBLAS_OP_T for what was row-major
    // D_row(M,N) = A_row(M,K) @ B_row(N,K)^T
    // cuBLASLt col-major: C(N,M) = B(N,K) @ A^T(K,M)
    //   matA_for_cublas = B_row, shape in col-major desc: (N, K), order=row → desc(K, N, ld=K) with op=T? No...

    // Simplest: use cublasLt with row-major layout descriptors
    // cuBLASLt supports CUBLASLT_ORDER_ROW since CUDA 11+

    // A: (M, K) row-major
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&A_desc, CUDA_R_16BF, M, K, K));  // rows=M, cols=K, ld=K
    cublasLtOrder_t row_order = CUBLASLT_ORDER_ROW;
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(A_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));

    // B: (N, K) row-major, need B^T(K, N) in the GEMM
    // So describe B as (K, N) col-major? Or (N, K) row-major with transB?
    // With row-major: B(N, K) → transpose gives (K, N)
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_16BF, N, K, K));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(B_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));

    // D: (M, N) row-major
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&D_desc, CUDA_R_16BF, M, N, N));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(D_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));

    // Set transB = T (we want A @ B^T)
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_N, sizeof(op_N)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_T, sizeof(op_T)));

    // Find best algo
    cublasLtMatmulPreference_t preference;
    CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&preference));
    CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(preference,
        CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size_, sizeof(workspace_size_)));

    int returned_results = 0;
    cublasLtMatmulHeuristicResult_t heuristic;
    CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(handle_, matmul_desc,
        A_desc, B_desc, D_desc, D_desc, preference, 1, &heuristic, &returned_results));

    if (returned_results == 0) {
        throw std::runtime_error("cuBLASLt: no suitable algorithm found for BF16 GEMM");
    }

    // Warmup
    for (int i = 0; i < warmup; ++i) {
        CUBLAS_CHECK(cublasLtMatmul(handle_, matmul_desc,
            &alpha, A, A_desc, B, B_desc, &beta, D, D_desc, D, D_desc,
            &heuristic.algo, workspace_, workspace_size_, 0));
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    // Benchmark
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iters; ++i) {
        CUBLAS_CHECK(cublasLtMatmul(handle_, matmul_desc,
            &alpha, A, A_desc, B, B_desc, &beta, D, D_desc, D, D_desc,
            &heuristic.algo, workspace_, workspace_size_, 0));
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

    // Cleanup
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    cublasLtMatmulPreferenceDestroy(preference);
    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatrixLayoutDestroy(D_desc);
    cublasLtMatmulDescDestroy(matmul_desc);

    return ms / iters;
}

// ================================================================
//  FP8 GEMM via cuBLASLt
//  D_bf16 = (scale_a * scale_b) * A_fp8 @ B_fp8^T
//  A: (M,K) row-major fp8_e4m3
//  B: (N,K) row-major fp8_e4m3
//  D: (M,N) row-major bf16
// ================================================================
float GemmRunner::fp8_gemm(void* A, void* B, void* D,
                           int M, int N, int K,
                           float scale_a, float scale_b,
                           int warmup, int iters) {
    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatrixLayout_t A_desc, B_desc, D_desc;

    // FP8 compute in FP32
    CUBLAS_CHECK(cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));

    cublasLtOrder_t row_order = CUBLASLT_ORDER_ROW;
    cublasOperation_t op_N = CUBLAS_OP_N;
    cublasOperation_t op_T = CUBLAS_OP_T;

    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_N, sizeof(op_N)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_T, sizeof(op_T)));

    // A: (M, K) fp8_e4m3 row-major
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&A_desc, CUDA_R_8F_E4M3, M, K, K));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(A_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));

    // B: (N, K) fp8_e4m3 row-major
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_8F_E4M3, N, K, K));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(B_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));

    // D: (M, N) bf16 row-major
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&D_desc, CUDA_R_16BF, M, N, N));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(D_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));

    // Set scale pointers (device memory)
    float* d_scale_a;
    float* d_scale_b;
    CUDA_CHECK(cudaMalloc(&d_scale_a, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_scale_b, sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_scale_a, &scale_a, sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_scale_b, &scale_b, sizeof(float), cudaMemcpyHostToDevice));

    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmul_desc,
        CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_scale_a, sizeof(d_scale_a)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmul_desc,
        CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_scale_b, sizeof(d_scale_b)));

    // Find best algo
    cublasLtMatmulPreference_t preference;
    CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&preference));
    CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(preference,
        CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size_, sizeof(workspace_size_)));

    int returned_results = 0;
    cublasLtMatmulHeuristicResult_t heuristic;
    CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(handle_, matmul_desc,
        A_desc, B_desc, D_desc, D_desc, preference, 1, &heuristic, &returned_results));

    if (returned_results == 0) {
        // Cleanup before throwing
        cudaFree(d_scale_a);
        cudaFree(d_scale_b);
        cublasLtMatmulPreferenceDestroy(preference);
        cublasLtMatrixLayoutDestroy(A_desc);
        cublasLtMatrixLayoutDestroy(B_desc);
        cublasLtMatrixLayoutDestroy(D_desc);
        cublasLtMatmulDescDestroy(matmul_desc);
        throw std::runtime_error("cuBLASLt: no suitable algorithm found for FP8 GEMM");
    }

    // alpha/beta for the outer scaling (scale_a * scale_b is handled by cuBLASLt internally)
    float alpha = 1.0f;
    float beta = 0.0f;

    // Warmup
    for (int i = 0; i < warmup; ++i) {
        CUBLAS_CHECK(cublasLtMatmul(handle_, matmul_desc,
            &alpha, A, A_desc, B, B_desc, &beta, D, D_desc, D, D_desc,
            &heuristic.algo, workspace_, workspace_size_, 0));
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    // Benchmark
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iters; ++i) {
        CUBLAS_CHECK(cublasLtMatmul(handle_, matmul_desc,
            &alpha, A, A_desc, B, B_desc, &beta, D, D_desc, D, D_desc,
            &heuristic.algo, workspace_, workspace_size_, 0));
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

    // Cleanup
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    cudaFree(d_scale_a);
    cudaFree(d_scale_b);
    cublasLtMatmulPreferenceDestroy(preference);
    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatrixLayoutDestroy(D_desc);
    cublasLtMatmulDescDestroy(matmul_desc);

    return ms / iters;
}

#ifdef ENABLE_NVFP4
// ================================================================
//  NVFP4 Block-Scaled GEMM via cuBLASLt
//  Matching NVIDIA's LtNvfp4Matmul example exactly.
//
//  Col-major convention. Computes: D(m,n) = op(A)(m,k) @ op(B)(k,n)
//  with transa=OP_T, transb=OP_N.
//
//  For row-major weight-only quantization:
//    Weights are pre-converted to col-major FP4 format.
//    Activations are dynamically quantized to col-major FP4.
//
//  All inputs/outputs are col-major FP4 packed data.
//  A: col-major (K, M) FP4 with transa=OP_T → gives A^T = (M, K)
//  B: col-major (K, N) FP4 with transb=OP_N → gives (K, N)
//  C: col-major (M, N) BF16
//  D: col-major (M, N) FP4
//
//  SFA: scale factors for A (one UE4M3 per 16 elements in K-dim)
//  SFB: scale factors for B (one UE4M3 per 16 elements in K-dim)
// ================================================================
float GemmRunner::fp4_gemm(void* A, void* SFA, void* B, void* SFB, void* D,
                           int M, int N, int K,
                           int warmup, int iters) {
    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatrixLayout_t A_desc, B_desc, C_desc, D_desc;

    CUBLAS_CHECK(cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));

    // Match NVIDIA example exactly: transa=OP_T, transb=OP_N
    cublasOperation_t op_N = CUBLAS_OP_N;
    cublasOperation_t op_T = CUBLAS_OP_T;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_T, sizeof(op_T)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_N, sizeof(op_N)));

    // Block-scaled mode: VEC16_UE4M3 for all (matching NVIDIA example)
    int32_t block_scale = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmul_desc,
        CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &block_scale, sizeof(block_scale)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmul_desc,
        CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &block_scale, sizeof(block_scale)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmul_desc,
        CUBLASLT_MATMUL_DESC_D_SCALE_MODE, &block_scale, sizeof(block_scale)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmul_desc,
        CUBLASLT_MATMUL_DESC_D_OUT_SCALE_MODE, &block_scale, sizeof(block_scale)));

    // Scale pointers (device memory)
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmul_desc,
        CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &SFA, sizeof(SFA)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmul_desc,
        CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &SFB, sizeof(SFB)));

    // D scale factors (output quantization scales)
    // For benchmarking, allocate dummy scales
    int d_scale_elems = (M * N + 15) / 16;  // one UE4M3 per 16 output elements
    void* d_scale_ptr;
    void* d_out_scale_ptr;
    CUDA_CHECK(cudaMalloc(&d_scale_ptr, d_scale_elems));
    CUDA_CHECK(cudaMemset(d_scale_ptr, 0x3C, d_scale_elems));
    CUDA_CHECK(cudaMalloc(&d_out_scale_ptr, d_scale_elems));
    CUDA_CHECK(cudaMemset(d_out_scale_ptr, 0x3C, d_scale_elems));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmul_desc,
        CUBLASLT_MATMUL_DESC_D_SCALE_POINTER, &d_scale_ptr, sizeof(d_scale_ptr)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmul_desc,
        CUBLASLT_MATMUL_DESC_D_OUT_SCALE_POINTER, &d_out_scale_ptr, sizeof(d_out_scale_ptr)));

    // Matrix layouts (col-major, default cuBLASLt convention)
    // A: stored as col-major (K, M), ld = K
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&A_desc, CUDA_R_4F_E2M1, K, M, K));
    // B: stored as col-major (K, N), ld = K
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_4F_E2M1, K, N, K));
    // C: col-major (M, N), BF16, ld = M
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&C_desc, CUDA_R_16BF, M, N, M));
    // D: col-major (M, N), FP4, ld = M
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&D_desc, CUDA_R_4F_E2M1, M, N, M));

    // Find best algo
    cublasLtMatmulPreference_t preference;
    CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&preference));
    CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(preference,
        CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size_, sizeof(workspace_size_)));

    int returned_results = 0;
    cublasLtMatmulHeuristicResult_t heuristic;
    CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(handle_, matmul_desc,
        A_desc, B_desc, C_desc, D_desc, preference, 1, &heuristic, &returned_results));

    if (returned_results == 0) {
        cudaFree(d_scale_ptr);
        cudaFree(d_out_scale_ptr);
        cublasLtMatmulPreferenceDestroy(preference);
        cublasLtMatrixLayoutDestroy(A_desc);
        cublasLtMatrixLayoutDestroy(B_desc);
        cublasLtMatrixLayoutDestroy(C_desc);
        cublasLtMatrixLayoutDestroy(D_desc);
        cublasLtMatmulDescDestroy(matmul_desc);
        throw std::runtime_error("cuBLASLt: no suitable algorithm found for FP4 block-scaled GEMM");
    }

    float alpha = 1.0f;
    float beta = 0.0f;

    // Allocate C (BF16 accumulator) and D_fp4 output
    void* C_buf;
    CUDA_CHECK(cudaMalloc(&C_buf, (size_t)M * N * 2));
    CUDA_CHECK(cudaMemset(C_buf, 0, (size_t)M * N * 2));

    // Warmup
    for (int i = 0; i < warmup; ++i) {
        CUBLAS_CHECK(cublasLtMatmul(handle_, matmul_desc,
            &alpha, A, A_desc, B, B_desc, &beta, C_buf, C_desc, D, D_desc,
            &heuristic.algo, workspace_, workspace_size_, 0));
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    // Benchmark
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iters; ++i) {
        CUBLAS_CHECK(cublasLtMatmul(handle_, matmul_desc,
            &alpha, A, A_desc, B, B_desc, &beta, C_buf, C_desc, D, D_desc,
            &heuristic.algo, workspace_, workspace_size_, 0));
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

    // Cleanup
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    cudaFree(C_buf);
    cudaFree(d_scale_ptr);
    cudaFree(d_out_scale_ptr);
    cublasLtMatmulPreferenceDestroy(preference);
    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatrixLayoutDestroy(C_desc);
    cublasLtMatrixLayoutDestroy(D_desc);
    cublasLtMatmulDescDestroy(matmul_desc);

    return ms / iters;
}
#endif  // ENABLE_NVFP4

// ================================================================
//  BF16 inference run: D = A(M,K) @ B(N,K)^T  (no timing, no sync)
// ================================================================
void GemmRunner::bf16_run(void* A, void* B, void* D,
                          int M, int N, int K, cudaStream_t stream) {
    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatrixLayout_t A_desc, B_desc, D_desc;

    CUBLAS_CHECK(cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));

    cublasLtOrder_t row_order = CUBLASLT_ORDER_ROW;
    cublasOperation_t op_N = CUBLAS_OP_N;
    cublasOperation_t op_T = CUBLAS_OP_T;

    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_N, sizeof(op_N)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_T, sizeof(op_T)));

    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&A_desc, CUDA_R_16BF, M, K, K));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(A_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_16BF, N, K, K));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(B_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&D_desc, CUDA_R_16BF, M, N, N));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(D_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));

    cublasLtMatmulPreference_t preference;
    CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&preference));
    CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(preference,
        CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size_, sizeof(workspace_size_)));

    int returned_results = 0;
    cublasLtMatmulHeuristicResult_t heuristic;
    CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(handle_, matmul_desc,
        A_desc, B_desc, D_desc, D_desc, preference, 1, &heuristic, &returned_results));

    if (returned_results == 0) {
        cublasLtMatmulPreferenceDestroy(preference);
        cublasLtMatrixLayoutDestroy(A_desc);
        cublasLtMatrixLayoutDestroy(B_desc);
        cublasLtMatrixLayoutDestroy(D_desc);
        cublasLtMatmulDescDestroy(matmul_desc);
        throw std::runtime_error("cuBLASLt bf16_run: no algorithm found");
    }

    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasLtMatmul(handle_, matmul_desc,
        &alpha, A, A_desc, B, B_desc, &beta, D, D_desc, D, D_desc,
        &heuristic.algo, workspace_, workspace_size_, stream));

    cublasLtMatmulPreferenceDestroy(preference);
    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatrixLayoutDestroy(D_desc);
    cublasLtMatmulDescDestroy(matmul_desc);
}

// ================================================================
//  BF16 no-transpose: D(M,N) = A(M,K) @ B(K,N)  (row-major)
//  B is NOT transposed. For Pi05 weights stored as (K, N).
// ================================================================
void GemmRunner::bf16_nn(void* A, void* B, void* D,
                         int M, int N, int K, cudaStream_t stream) {
    auto& entry = get_or_create_cached(BF16_NN, M, N, K);
    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasLtMatmul(handle_, entry.matmul_desc,
        &alpha, A, entry.A_desc, B, entry.B_desc,
        &beta, D, entry.D_desc, D, entry.D_desc,
        &entry.algo, workspace_, workspace_size_, stream));
}

void GemmRunner::bf16_nn_unsplit(void* A, void* B, void* D,
                                 int M, int N, int K, cudaStream_t stream) {
    auto& entry = get_or_create_cached(BF16_NN_UNSPLIT, M, N, K);
    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasLtMatmul(handle_, entry.matmul_desc,
        &alpha, A, entry.A_desc, B, entry.B_desc,
        &beta, D, entry.D_desc, D, entry.D_desc,
        &entry.algo, workspace_, workspace_size_, stream));
}

GemmRunner::AlgoConfig GemmRunner::bf16_nn_unsplit_config(int M, int N, int K) {
    auto& entry = get_or_create_cached(BF16_NN_UNSPLIT, M, N, K);
    auto read = [&](cublasLtMatmulAlgoConfigAttributes_t attribute) {
        // Each attribute is an integer of the size the library reports.
        uint64_t value = 0;
        size_t size = 0;
        CUBLAS_CHECK(cublasLtMatmulAlgoConfigGetAttribute(&entry.algo, attribute, nullptr, 0, &size));
        if (size == 0 || size > sizeof(value)) return -1;
        CUBLAS_CHECK(cublasLtMatmulAlgoConfigGetAttribute(&entry.algo, attribute, &value, size, &size));
        return static_cast<int>(value);
    };
    return {read(CUBLASLT_ALGO_CONFIG_ID), read(CUBLASLT_ALGO_CONFIG_TILE_ID),
            read(CUBLASLT_ALGO_CONFIG_STAGES_ID), read(CUBLASLT_ALGO_CONFIG_SPLITK_NUM),
            read(CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME), read(CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING),
            read(CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION), read(CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID)};
}

GemmRunner::CachedGemm& GemmRunner::get_or_create_selected(int M, int N, int K, int ldb, int ldd,
                                                           int select_rows) {
    const std::array<int, 6> key{M, N, K, ldb, ldd, select_rows};
    auto it = selected_cache_.find(key);
    if (it != selected_cache_.end()) return it->second;
    if (M <= 0 || N <= 0 || K <= 0 || ldb < N || ldd < N || select_rows <= 0) {
        throw std::invalid_argument("bf16_nn_selected: positive M, N, K, select_rows and ldb, ldd >= N are required");
    }
    const cublasLtOrder_t row_order = CUBLASLT_ORDER_ROW;
    const cublasOperation_t op_N = CUBLAS_OP_N;
    auto layout = [&](int rows, int cols, int ld) {
        cublasLtMatrixLayout_t l;
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&l, CUDA_R_16BF, rows, cols, ld));
        CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));
        return l;
    };
    CachedGemm entry;
    CUBLAS_CHECK(cublasLtMatmulDescCreate(&entry.matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_N, sizeof(op_N)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_N, sizeof(op_N)));
    entry.A_desc = layout(M, K, K);
    entry.B_desc = layout(K, N, ldb);
    entry.D_desc = layout(M, N, ldd);
    auto release = [&]() {
        cublasLtMatrixLayoutDestroy(entry.A_desc);
        cublasLtMatrixLayoutDestroy(entry.B_desc);
        cublasLtMatrixLayoutDestroy(entry.D_desc);
        cublasLtMatmulDescDestroy(entry.matmul_desc);
    };
    // the library's first-ranked algorithm for select_rows rows
    cublasLtMatrixLayout_t select_A = layout(select_rows, K, K);
    cublasLtMatrixLayout_t select_D = layout(select_rows, N, ldd);
    cublasLtMatmulPreference_t preference;
    CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&preference));
    CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(preference,
        CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size_, sizeof(workspace_size_)));
    int found = 0;
    cublasLtMatmulHeuristicResult_t heuristic;
    const cublasStatus_t status = cublasLtMatmulAlgoGetHeuristic(handle_, entry.matmul_desc,
        select_A, entry.B_desc, select_D, select_D, preference, 1, &heuristic, &found);
    cublasLtMatmulPreferenceDestroy(preference);
    cublasLtMatrixLayoutDestroy(select_A);
    cublasLtMatrixLayoutDestroy(select_D);
    if (status != CUBLAS_STATUS_SUCCESS || found == 0) {
        release();
        throw std::runtime_error("bf16_nn_selected: no algorithm for " + std::to_string(select_rows) + " rows");
    }
    // and that it runs M rows
    cublasLtMatmulHeuristicResult_t checked;
    const cublasStatus_t check = cublasLtMatmulAlgoCheck(handle_, entry.matmul_desc,
        entry.A_desc, entry.B_desc, entry.D_desc, entry.D_desc, &heuristic.algo, &checked);
    if (check != CUBLAS_STATUS_SUCCESS || checked.state != CUBLAS_STATUS_SUCCESS
            || checked.workspaceSize > workspace_size_) {
        release();
        throw std::runtime_error("bf16_nn_selected: the algorithm chosen for " + std::to_string(select_rows)
                                 + " rows cannot run " + std::to_string(M) + " rows (" + std::to_string(M) + "x"
                                 + std::to_string(N) + "x" + std::to_string(K) + ")");
    }
    entry.algo = heuristic.algo;
    return selected_cache_.emplace(key, entry).first->second;
}

void GemmRunner::bf16_nn_selected(void* A, void* B, void* D, int M, int N, int K,
                                  int ldb, int ldd, int select_rows, cudaStream_t stream) {
    auto& entry = get_or_create_selected(M, N, K, ldb, ldd, select_rows);
    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasLtMatmul(handle_, entry.matmul_desc,
        &alpha, A, entry.A_desc, B, entry.B_desc,
        &beta, D, entry.D_desc, D, entry.D_desc,
        &entry.algo, workspace_, workspace_size_, stream));
}

GemmRunner::AlgoConfig GemmRunner::bf16_nn_selected_config(int M, int N, int K, int ldb, int ldd,
                                                            int select_rows) {
    auto& entry = get_or_create_selected(M, N, K, ldb, ldd, select_rows);
    auto read = [&](cublasLtMatmulAlgoConfigAttributes_t attribute) {
        uint64_t value = 0;
        size_t size = 0;
        CUBLAS_CHECK(cublasLtMatmulAlgoConfigGetAttribute(&entry.algo, attribute, nullptr, 0, &size));
        if (size == 0 || size > sizeof(value)) return -1;
        CUBLAS_CHECK(cublasLtMatmulAlgoConfigGetAttribute(&entry.algo, attribute, &value, size, &size));
        return static_cast<int>(value);
    };
    return {read(CUBLASLT_ALGO_CONFIG_ID), read(CUBLASLT_ALGO_CONFIG_TILE_ID),
            read(CUBLASLT_ALGO_CONFIG_STAGES_ID), read(CUBLASLT_ALGO_CONFIG_SPLITK_NUM),
            read(CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME), read(CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING),
            read(CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION), read(CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID)};
}

// ================================================================
//  bf16_nn_matched: bf16_nn_selected's bits by the fastest algorithm
//  that gives them for the call's rows
// ================================================================
namespace {

__global__ void match_fill_kernel(uint16_t* out, size_t count, uint32_t seed) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < count;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        uint32_t h = static_cast<uint32_t>(i) * 0x9E3779B1u ^ seed;
        h ^= h >> 16; h *= 0x85EBCA6Bu; h ^= h >> 13; h *= 0xC2B2AE35u; h ^= h >> 16;
        const float u = static_cast<float>(h >> 8) * (1.0f / 16777216.0f) * 2.0f - 1.0f;   // [-1, 1)
        out[i] = __bfloat16_as_ushort(__float2bfloat16(u));
    }
}

__global__ void match_compare_kernel(const uint16_t* a, const uint16_t* b, int rows, int cols, int ld,
                                     unsigned int* differ) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
         i < static_cast<size_t>(rows) * cols; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const size_t at = (i / cols) * static_cast<size_t>(ld) + i % cols;
        if (a[at] != b[at]) { atomicOr(differ, 1u); return; }
    }
}

GemmRunner::AlgoConfig match_read_config(const cublasLtMatmulAlgo_t& algo) {
    auto read = [&](cublasLtMatmulAlgoConfigAttributes_t attribute) {
        uint64_t value = 0;
        size_t size = 0;
        if (cublasLtMatmulAlgoConfigGetAttribute(&algo, attribute, nullptr, 0, &size) != CUBLAS_STATUS_SUCCESS
                || size == 0 || size > sizeof(value)) return -1;
        cublasLtMatmulAlgoConfigGetAttribute(&algo, attribute, &value, size, &size);
        return static_cast<int>(value);
    };
    return {read(CUBLASLT_ALGO_CONFIG_ID), read(CUBLASLT_ALGO_CONFIG_TILE_ID),
            read(CUBLASLT_ALGO_CONFIG_STAGES_ID), read(CUBLASLT_ALGO_CONFIG_SPLITK_NUM),
            read(CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME), read(CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING),
            read(CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION), read(CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID)};
}

}  // namespace

GemmRunner::MatchReport GemmRunner::bf16_nn_match(int M, int N, int K, int ldb, int ldd, int select_rows) {
    const std::array<int, 6> key{M, N, K, ldb, ldd, select_rows};
    auto done = matched_report_.find(key);
    if (done != matched_report_.end()) return done->second;
    CachedGemm& entry = get_or_create_selected(M, N, K, ldb, ldd, select_rows);
    const AlgoConfig selected = match_read_config(entry.algo);

    // Two inputs of the call's shape, the selected algorithm's outputs, a candidate's output.
    const size_t a_count = static_cast<size_t>(M) * K, b_count = static_cast<size_t>(K) * ldb;
    const size_t d_count = static_cast<size_t>(M) * ldd;
    uint16_t *a[2] = {nullptr, nullptr}, *b[2] = {nullptr, nullptr}, *ref[2] = {nullptr, nullptr}, *out = nullptr;
    unsigned int* differ = nullptr;
    cudaStream_t s = nullptr;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    auto release = [&]() {
        for (int i = 0; i < 2; ++i) { cudaFree(a[i]); cudaFree(b[i]); cudaFree(ref[i]); }
        cudaFree(out); cudaFree(differ);
        if (e0) cudaEventDestroy(e0);
        if (e1) cudaEventDestroy(e1);
        if (s) cudaStreamDestroy(s);
    };
    try {
        CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreate(&e0));
        CUDA_CHECK(cudaEventCreate(&e1));
        for (int i = 0; i < 2; ++i) {
            CUDA_CHECK(cudaMalloc(&a[i], a_count * 2));
            CUDA_CHECK(cudaMalloc(&b[i], b_count * 2));
            CUDA_CHECK(cudaMalloc(&ref[i], d_count * 2));
            match_fill_kernel<<<1024, 256, 0, s>>>(a[i], a_count, 0x1234567u + 2 * i);
            match_fill_kernel<<<1024, 256, 0, s>>>(b[i], b_count, 0x7654321u + 2 * i);
        }
        CUDA_CHECK(cudaMalloc(&out, d_count * 2));
        CUDA_CHECK(cudaMalloc(&differ, sizeof(unsigned int)));
        CUDA_CHECK(cudaGetLastError());

        const float alpha = 1.0f, beta = 0.0f;
        auto run = [&](const cublasLtMatmulAlgo_t& algo, int input, void* d) {
            return cublasLtMatmul(handle_, entry.matmul_desc, &alpha, a[input], entry.A_desc, b[input], entry.B_desc,
                                  &beta, d, entry.D_desc, d, entry.D_desc, &algo, workspace_, workspace_size_, s);
        };
        for (int i = 0; i < 2; ++i) CUBLAS_CHECK(run(entry.algo, i, ref[i]));
        auto equal = [&](const cublasLtMatmulAlgo_t& algo) {
            for (int i = 0; i < 2; ++i) {
                if (run(algo, i, out) != CUBLAS_STATUS_SUCCESS) return false;
                CUDA_CHECK(cudaMemsetAsync(differ, 0, sizeof(unsigned int), s));
                match_compare_kernel<<<512, 256, 0, s>>>(ref[i], out, M, N, ldd, differ);
                unsigned int host = 1;
                CUDA_CHECK(cudaMemcpyAsync(&host, differ, sizeof(host), cudaMemcpyDeviceToHost, s));
                CUDA_CHECK(cudaStreamSynchronize(s));
                if (cudaGetLastError() != cudaSuccess || host != 0) return false;
            }
            return true;
        };
        auto time_us = [&](const cublasLtMatmulAlgo_t& algo) {
            for (int i = 0; i < 3; ++i) run(algo, 0, out);
            std::vector<float> t;
            for (int i = 0; i < 11; ++i) {
                CUDA_CHECK(cudaEventRecord(e0, s));
                run(algo, 0, out);
                CUDA_CHECK(cudaEventRecord(e1, s));
                CUDA_CHECK(cudaEventSynchronize(e1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
                t.push_back(ms * 1000.0f);
            }
            std::sort(t.begin(), t.end());
            return t[t.size() / 2];
        };

        // The candidates, each with the selected algorithm's split of the inner dimension.
        std::vector<cublasLtMatmulAlgo_t> candidates;
        std::vector<std::array<int, 7>> seen;
        auto add = [&](cublasLtMatmulAlgo_t algo) {
            const int32_t split = selected.split_k;
            const uint32_t reduction = static_cast<uint32_t>(selected.reduction);
            if (split >= 0)
                cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &split, sizeof(split));
            if (selected.reduction >= 0)
                cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &reduction,
                                                     sizeof(reduction));
            const AlgoConfig c = match_read_config(algo);
            const std::array<int, 7> id{c.id, c.tile, c.stages, c.split_k, c.reduction, c.swizzle, c.custom};
            if (std::find(seen.begin(), seen.end(), id) != seen.end()) return;
            cublasLtMatmulHeuristicResult_t checked;
            if (cublasLtMatmulAlgoCheck(handle_, entry.matmul_desc, entry.A_desc, entry.B_desc, entry.D_desc,
                                        entry.D_desc, &algo, &checked) != CUBLAS_STATUS_SUCCESS
                    || checked.state != CUBLAS_STATUS_SUCCESS || checked.workspaceSize > workspace_size_) return;
            seen.push_back(id);
            candidates.push_back(algo);
        };
        add(entry.algo);
        cublasLtMatmulPreference_t preference;
        CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&preference));
        CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                          &workspace_size_, sizeof(workspace_size_)));
        const cublasLtOrder_t row_order = CUBLASLT_ORDER_ROW;
        for (int rows : {M, select_rows}) {
            cublasLtMatrixLayout_t la, ld;
            CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&la, CUDA_R_16BF, rows, K, K));
            CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(la, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));
            CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&ld, CUDA_R_16BF, rows, N, ldd));
            CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(ld, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));
            cublasLtMatmulHeuristicResult_t results[64];
            int found = 0;
            if (cublasLtMatmulAlgoGetHeuristic(handle_, entry.matmul_desc, la, entry.B_desc, ld, ld, preference, 64,
                                               results, &found) == CUBLAS_STATUS_SUCCESS)
                for (int i = 0; i < found; ++i) add(results[i].algo);
            cublasLtMatrixLayoutDestroy(la);
            cublasLtMatrixLayoutDestroy(ld);
        }
        cublasLtMatmulPreferenceDestroy(preference);
        // every tile, stage count and swizzle of the selected algorithm's family
        {
            cublasLtMatmulAlgo_t family;
            if (cublasLtMatmulAlgoInit(handle_, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF,
                                       CUDA_R_16BF, selected.id, &family) == CUBLAS_STATUS_SUCCESS) {
                auto caps = [&](cublasLtMatmulAlgoCapAttributes_t attribute) {
                    size_t size = 0;
                    std::vector<uint32_t> ids;
                    if (cublasLtMatmulAlgoCapGetAttribute(&family, attribute, nullptr, 0, &size) == CUBLAS_STATUS_SUCCESS
                            && size >= sizeof(uint32_t)) {
                        ids.resize(size / sizeof(uint32_t));
                        cublasLtMatmulAlgoCapGetAttribute(&family, attribute, ids.data(), size, &size);
                    }
                    return ids;
                };
                std::vector<uint32_t> tiles = caps(CUBLASLT_ALGO_CAP_TILE_IDS), stages = caps(CUBLASLT_ALGO_CAP_STAGES_IDS);
                if (tiles.empty()) tiles.push_back(static_cast<uint32_t>(selected.tile));
                if (stages.empty()) stages.push_back(static_cast<uint32_t>(selected.stages));
                int32_t swizzle_support = 0;
                size_t size = 0;
                cublasLtMatmulAlgoCapGetAttribute(&family, CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT, &swizzle_support,
                                                  sizeof(swizzle_support), &size);
                for (uint32_t tile : tiles)
                    for (uint32_t stage : stages)
                        for (uint32_t swizzle = 0; swizzle <= (swizzle_support ? 1u : 0u); ++swizzle) {
                            cublasLtMatmulAlgo_t algo = family;
                            const uint32_t custom = static_cast<uint32_t>(selected.custom > 0 ? selected.custom : 0);
                            cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile));
                            cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stage, sizeof(stage));
                            cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &swizzle,
                                                                 sizeof(swizzle));
                            cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &custom,
                                                                 sizeof(custom));
                            add(algo);
                        }
            }
        }

        MatchReport report{static_cast<int>(candidates.size()), 0, 0.0f, 0.0f, selected, selected};
        cublasLtMatmulAlgo_t best = entry.algo;
        report.selected_us = report.matched_us = time_us(entry.algo);
        for (size_t i = 1; i < candidates.size(); ++i) {
            if (!equal(candidates[i])) continue;
            ++report.equal;
            const float us = time_us(candidates[i]);
            if (us < report.matched_us) { report.matched_us = us; best = candidates[i]; }
        }
        report.equal += 1;                          // the selected algorithm itself
        report.matched = match_read_config(best);
        CUDA_CHECK(cudaStreamSynchronize(s));
        release();
        matched_algo_[key] = best;
        return matched_report_.emplace(key, report).first->second;
    } catch (...) {
        cudaStreamSynchronize(s);
        release();
        throw;
    }
}

void GemmRunner::bf16_nn_matched(void* A, void* B, void* D, int M, int N, int K,
                                 int ldb, int ldd, int select_rows, cudaStream_t stream) {
    const std::array<int, 6> key{M, N, K, ldb, ldd, select_rows};
    auto& entry = get_or_create_selected(M, N, K, ldb, ldd, select_rows);
    auto it = matched_algo_.find(key);
    if (it == matched_algo_.end()) {
        cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(stream, &capturing));
        if (capturing == cudaStreamCaptureStatusNone) {
            bf16_nn_match(M, N, K, ldb, ldd, select_rows);
            it = matched_algo_.find(key);
        }
    }
    const cublasLtMatmulAlgo_t& algo = it != matched_algo_.end() ? it->second : entry.algo;
    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasLtMatmul(handle_, entry.matmul_desc,
        &alpha, A, entry.A_desc, B, entry.B_desc,
        &beta, D, entry.D_desc, D, entry.D_desc,
        &algo, workspace_, workspace_size_, stream));
}

// ================================================================
//  FP16 no-transpose: D(M,N) = A(M,K) @ B(K,N)
//  Same as bf16_nn but with FP16 (CUDA_R_16F) data types.
// ================================================================
void GemmRunner::fp16_nn(void* A, void* B, void* D,
                         int M, int N, int K, cudaStream_t stream) {
    auto& entry = get_or_create_cached(FP16_NN, M, N, K);
    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasLtMatmul(handle_, entry.matmul_desc,
        &alpha, A, entry.A_desc, B, entry.B_desc,
        &beta, D, entry.D_desc, D, entry.D_desc,
        &entry.algo, workspace_, workspace_size_, stream));
}

// ================================================================
//  BF16 no-transpose with fused residual: D(M,N) += A(M,K) @ B(K,N)
//  Uses beta=1 to accumulate matmul result into D in FP32, avoiding
//  a BF16 round-trip that separate matmul+residual_add would cause.
// ================================================================
void GemmRunner::bf16_nn_fp32(void* A, void* B, void* D,
                              int M, int N, int K, cudaStream_t stream) {
    auto& entry = get_or_create_cached(BF16_NN_FP32, M, N, K);
    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasLtMatmul(handle_, entry.matmul_desc,
        &alpha, A, entry.A_desc, B, entry.B_desc,
        &beta, D, entry.D_desc, D, entry.D_desc,
        &entry.algo, workspace_, workspace_size_, stream));
}

void GemmRunner::bf16_nn_res(void* A, void* B, void* D,
                              int M, int N, int K, cudaStream_t stream) {
    auto& entry = get_or_create_cached(BF16_NN_RES, M, N, K);
    float alpha = 1.0f, beta = 1.0f;
    CUBLAS_CHECK(cublasLtMatmul(handle_, entry.matmul_desc,
        &alpha, A, entry.A_desc, B, entry.B_desc,
        &beta, D, entry.D_desc, D, entry.D_desc,
        &entry.algo, workspace_, workspace_size_, stream));
}

// FP16 row-major GEMM plus per-column bias, using the transposed
// column-major view so cuBLASLt's bias epilogue addresses D's columns.
void GemmRunner::fp16_nn_bias(void* A, void* B, void* D, void* bias,
                              int M, int N, int K, cudaStream_t stream) {
    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatrixLayout_t A_desc, B_desc, D_desc;

    CUBLAS_CHECK(cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t op_N = CUBLAS_OP_N;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_N, sizeof(op_N)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_N, sizeof(op_N)));
    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
    cudaDataType_t bias_type = CUDA_R_16F;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bias_type, sizeof(bias_type)));

    // column-major views: A' = B (N x K, ld N), B' = A (K x M, ld K), D' = D (N x M, ld N)
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&A_desc, CUDA_R_16F, N, K, N));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_16F, K, M, K));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&D_desc, CUDA_R_16F, N, M, N));

    cublasLtMatmulPreference_t preference;
    CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&preference));
    CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(preference,
        CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size_, sizeof(workspace_size_)));

    int returned_results = 0;
    cublasLtMatmulHeuristicResult_t heuristics[8];
    cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(handle_, matmul_desc,
        A_desc, B_desc, D_desc, D_desc, preference, 8, heuristics, &returned_results);
    cublasStatus_t st = CUBLAS_STATUS_NOT_SUPPORTED;
    if (hs == CUBLAS_STATUS_SUCCESS) {
        float alpha = 1.0f, beta = 0.0f;
        for (int i = 0; i < returned_results; ++i) {
            st = cublasLtMatmul(handle_, matmul_desc,
                &alpha, B, A_desc, A, B_desc, &beta, D, D_desc, D, D_desc,
                &heuristics[i].algo, workspace_, workspace_size_, stream);
            if (st == CUBLAS_STATUS_SUCCESS) break;
        }
    }
    cublasLtMatmulPreferenceDestroy(preference);
    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatrixLayoutDestroy(D_desc);
    cublasLtMatmulDescDestroy(matmul_desc);
    if (hs != CUBLAS_STATUS_SUCCESS || returned_results == 0)
        throw std::runtime_error("cuBLASLt fp16_nn_bias: no algorithm found");
    if (st != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cuBLASLt fp16_nn_bias: matmul failed for every heuristic");
}

// ================================================================
//  BF16 no-transpose with BIAS epilogue: D(M,N) = A(M,K) @ B(K,N) + bias(N)
//  Uses cuBLASLt EPILOGUE_BIAS to fuse bias addition into GEMM.
// ================================================================
void GemmRunner::bf16_nn_bias(void* A, void* B, void* D, void* bias,
                               int M, int N, int K, cudaStream_t stream) {
    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatrixLayout_t A_desc, B_desc, D_desc;

    CUBLAS_CHECK(cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));

    cublasLtOrder_t row_order = CUBLASLT_ORDER_ROW;
    cublasOperation_t op_N = CUBLAS_OP_N;

    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_N, sizeof(op_N)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_N, sizeof(op_N)));

    // Set BIAS epilogue
    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
    cudaDataType_t bias_type = CUDA_R_16BF;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bias_type, sizeof(bias_type)));

    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&A_desc, CUDA_R_16BF, M, K, K));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(A_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_16BF, K, N, N));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(B_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&D_desc, CUDA_R_16BF, M, N, N));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(D_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));

    cublasLtMatmulPreference_t preference;
    CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&preference));
    CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(preference,
        CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size_, sizeof(workspace_size_)));

    int returned_results = 0;
    cublasLtMatmulHeuristicResult_t heuristic;
    CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(handle_, matmul_desc,
        A_desc, B_desc, D_desc, D_desc, preference, 1, &heuristic, &returned_results));

    if (returned_results == 0) {
        cublasLtMatmulPreferenceDestroy(preference);
        cublasLtMatrixLayoutDestroy(A_desc);
        cublasLtMatrixLayoutDestroy(B_desc);
        cublasLtMatrixLayoutDestroy(D_desc);
        cublasLtMatmulDescDestroy(matmul_desc);
        throw std::runtime_error("cuBLASLt bf16_nn_bias: no algorithm found");
    }

    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasLtMatmul(handle_, matmul_desc,
        &alpha, A, A_desc, B, B_desc, &beta, D, D_desc, D, D_desc,
        &heuristic.algo, workspace_, workspace_size_, stream));

    cublasLtMatmulPreferenceDestroy(preference);
    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatrixLayoutDestroy(D_desc);
    cublasLtMatmulDescDestroy(matmul_desc);
}

// ================================================================
//  BF16 + BIAS epilogue over the (N,K) weight layout:
//      D(M,N) = A(M,K) @ B(N,K)^T + bias(N)
//
//  bf16_nn_bias above asks cuBLASLt for row-order layouts with a BIAS
//  epilogue. That combination returns CUBLAS_STATUS_NOT_SUPPORTED for a range
//  of BF16 shapes on sm_120 -- callers elsewhere in this tree already work
//  around it by falling back to a separate bias add (see
//  flash_rt/models/motus/_linear_swap.py and
//  flash_rt/models/lingbot/kernel_ops.py, which both document the same
//  status), and the workaround costs an extra BF16 rounding on the sum. This
//  entry reaches the same fused epilogue through column-major matrix views,
//  the formulation fp16_nn_bias already uses: a row-major (M,N) buffer is a
//  column-major (N,M) one, so the operands are issued in cuBLASLt's native
//  order and D^T = B A^T is written directly.
//
//  Like fp16_nn_bias and unlike bf16_nn_bias, this walks the heuristic list
//  until one actually launches, because a heuristic that reports success can
//  still fail at matmul time on these shapes.
void GemmRunner::bf16_nt_bias(void* A, void* B, void* D, void* bias,
                              int M, int N, int K, cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0)
        throw std::invalid_argument("cuBLASLt bf16_nt_bias: M, N and K must be positive");
    if (!A || !B || !D || !bias)
        throw std::invalid_argument("cuBLASLt bf16_nt_bias: A, B, D and bias must be non-null");
    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatrixLayout_t A_desc, B_desc, D_desc;

    CUBLAS_CHECK(cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    // A is the weight (N,K) seen transposed, B is the activation (M,K) seen as is
    cublasOperation_t op_T = CUBLAS_OP_T, op_N = CUBLAS_OP_N;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_T, sizeof(op_T)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_N, sizeof(op_N)));
    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
    cudaDataType_t bias_type = CUDA_R_16BF;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bias_type, sizeof(bias_type)));

    // column-major views: A' = B (K x N, ld K), B' = A (K x M, ld K), D' = D (N x M, ld N)
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&A_desc, CUDA_R_16BF, K, N, K));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_16BF, K, M, K));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&D_desc, CUDA_R_16BF, N, M, N));

    cublasLtMatmulPreference_t preference;
    CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&preference));
    CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(preference,
        CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size_, sizeof(workspace_size_)));

    // Preserve FP32 accumulation across split-K too: output-type or in-place
    // reductions would round partial sums to BF16 before the bias epilogue.
    uint32_t reduction_mask = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
    CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(preference,
        CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &reduction_mask, sizeof(reduction_mask)));

    int returned_results = 0;
    cublasLtMatmulHeuristicResult_t heuristics[8];
    cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(handle_, matmul_desc,
        A_desc, B_desc, D_desc, D_desc, preference, 8, heuristics, &returned_results);
    cublasStatus_t st = CUBLAS_STATUS_NOT_SUPPORTED;
    if (hs == CUBLAS_STATUS_SUCCESS) {
        float alpha = 1.0f, beta = 0.0f;
        for (int i = 0; i < returned_results; ++i) {
            st = cublasLtMatmul(handle_, matmul_desc,
                &alpha, B, A_desc, A, B_desc, &beta, D, D_desc, D, D_desc,
                &heuristics[i].algo, workspace_, workspace_size_, stream);
            if (st == CUBLAS_STATUS_SUCCESS) break;
        }
    }
    cublasLtMatmulPreferenceDestroy(preference);
    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatrixLayoutDestroy(D_desc);
    cublasLtMatmulDescDestroy(matmul_desc);
    if (hs != CUBLAS_STATUS_SUCCESS || returned_results == 0)
        throw std::runtime_error("cuBLASLt bf16_nt_bias: no algorithm found");
    if (st != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cuBLASLt bf16_nt_bias: matmul failed for every heuristic");
}

// ================================================================
//  BF16 GEMM + BIAS + GELU epilogue: D(M,N) = GELU(A(M,K) @ B(K,N) + bias(N))
//  Fuses GEMM + bias + GELU into single cuBLASLt launch.
// ================================================================
// ================================================================
//  BF16 GEMM + fused FP32-bias epilogue.  The epilogue adds the bias to
//  the FP32 accumulator and rounds once, which is PyTorch's linear path.
// ================================================================
void GemmRunner::bf16_nn_bias_f32(void* A, void* B, void* D, void* bias,
                                  int M, int N, int K, cudaStream_t stream) {
    GemmKey key{108, M, N, K};
    auto it = gemm_cache_.find(key);
    if (it == gemm_cache_.end()) {
        CachedGemm entry;
        cublasLtOrder_t row_order = CUBLASLT_ORDER_ROW;
        cublasOperation_t op_N = CUBLAS_OP_N;
        CUBLAS_CHECK(cublasLtMatmulDescCreate(&entry.matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_N, sizeof(op_N)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_N, sizeof(op_N)));
        cublasLtEpilogue_t epi = CUBLASLT_EPILOGUE_BIAS;
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi)));
        cudaDataType_t btype = CUDA_R_32F;
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &btype, sizeof(btype)));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&entry.A_desc, CUDA_R_16BF, M, K, K));
        CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(entry.A_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&entry.B_desc, CUDA_R_16BF, K, N, N));
        CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(entry.B_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&entry.D_desc, CUDA_R_16BF, M, N, N));
        CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(entry.D_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));
        cublasLtMatmulPreference_t pref;
        CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size_, sizeof(workspace_size_)));
        cublasLtMatmulHeuristicResult_t result; int ret = 0;
        CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(handle_, entry.matmul_desc, entry.A_desc, entry.B_desc, entry.D_desc, entry.D_desc, pref, 1, &result, &ret));
        if (ret == 0) {
            cublasLtMatmulPreferenceDestroy(pref);
            cublasLtMatrixLayoutDestroy(entry.A_desc);
            cublasLtMatrixLayoutDestroy(entry.B_desc);
            cublasLtMatrixLayoutDestroy(entry.D_desc);
            cublasLtMatmulDescDestroy(entry.matmul_desc);
            throw std::runtime_error("cuBLASLt bf16_nn_bias_f32: no algorithm found");
        }
        entry.algo = result.algo;
        cublasLtMatmulPreferenceDestroy(pref);
        it = gemm_cache_.emplace(key, entry).first;
    }
    CachedGemm& entry = it->second;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc,
        CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasLtMatmul(handle_, entry.matmul_desc,
        &alpha, A, entry.A_desc, B, entry.B_desc,
        &beta, D, entry.D_desc, D, entry.D_desc,
        &entry.algo, workspace_, workspace_size_, stream));
}

void GemmRunner::bf16_nn_bias_gelu(void* A, void* B, void* D, void* bias,
                                    int M, int N, int K, cudaStream_t stream) {
    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatrixLayout_t A_desc, B_desc, D_desc;

    CUBLAS_CHECK(cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));

    cublasLtOrder_t row_order = CUBLASLT_ORDER_ROW;
    cublasOperation_t op_N = CUBLAS_OP_N;

    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_N, sizeof(op_N)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_N, sizeof(op_N)));

    // Set GELU_BIAS epilogue
    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_GELU_BIAS;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
    cudaDataType_t bias_type = CUDA_R_16BF;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bias_type, sizeof(bias_type)));

    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&A_desc, CUDA_R_16BF, M, K, K));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(A_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_16BF, K, N, N));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(B_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&D_desc, CUDA_R_16BF, M, N, N));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(D_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));

    cublasLtMatmulPreference_t preference;
    CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&preference));
    CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(preference,
        CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size_, sizeof(workspace_size_)));

    int returned_results = 0;
    cublasLtMatmulHeuristicResult_t heuristic;
    CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(handle_, matmul_desc,
        A_desc, B_desc, D_desc, D_desc, preference, 1, &heuristic, &returned_results));

    if (returned_results == 0) {
        cublasLtMatmulPreferenceDestroy(preference);
        cublasLtMatrixLayoutDestroy(A_desc);
        cublasLtMatrixLayoutDestroy(B_desc);
        cublasLtMatrixLayoutDestroy(D_desc);
        cublasLtMatmulDescDestroy(matmul_desc);
        throw std::runtime_error("cuBLASLt bf16_nn_bias_gelu: no algorithm found");
    }

    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasLtMatmul(handle_, matmul_desc,
        &alpha, A, A_desc, B, B_desc, &beta, D, D_desc, D, D_desc,
        &heuristic.algo, workspace_, workspace_size_, stream));

    cublasLtMatmulPreferenceDestroy(preference);
    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatrixLayoutDestroy(D_desc);
    cublasLtMatmulDescDestroy(matmul_desc);
}

// ================================================================
//  BF16 GEMM + BIAS + residual epilogue: D(M,N) = A(M,K) @ B(K,N) + bias(N) + D
//  Combines bias and residual accumulation in one GEMM launch.
// ================================================================
void GemmRunner::bf16_nn_bias_res(void* A, void* B, void* D, void* bias,
                                   int M, int N, int K, cudaStream_t stream) {
    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatrixLayout_t A_desc, B_desc, D_desc;

    CUBLAS_CHECK(cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));

    cublasLtOrder_t row_order = CUBLASLT_ORDER_ROW;
    cublasOperation_t op_N = CUBLAS_OP_N;

    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_N, sizeof(op_N)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_N, sizeof(op_N)));

    // Set BIAS epilogue with beta=1 for residual
    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
    cudaDataType_t bias_type = CUDA_R_16BF;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bias_type, sizeof(bias_type)));

    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&A_desc, CUDA_R_16BF, M, K, K));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(A_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_16BF, K, N, N));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(B_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&D_desc, CUDA_R_16BF, M, N, N));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(D_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));

    cublasLtMatmulPreference_t preference;
    CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&preference));
    CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(preference,
        CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size_, sizeof(workspace_size_)));

    int returned_results = 0;
    cublasLtMatmulHeuristicResult_t heuristic;
    CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(handle_, matmul_desc,
        A_desc, B_desc, D_desc, D_desc, preference, 1, &heuristic, &returned_results));

    if (returned_results == 0) {
        cublasLtMatmulPreferenceDestroy(preference);
        cublasLtMatrixLayoutDestroy(A_desc);
        cublasLtMatrixLayoutDestroy(B_desc);
        cublasLtMatrixLayoutDestroy(D_desc);
        cublasLtMatmulDescDestroy(matmul_desc);
        throw std::runtime_error("cuBLASLt bf16_nn_bias_res: no algorithm found");
    }

    float alpha = 1.0f, beta = 1.0f;
    CUBLAS_CHECK(cublasLtMatmul(handle_, matmul_desc,
        &alpha, A, A_desc, B, B_desc, &beta, D, D_desc, D, D_desc,
        &heuristic.algo, workspace_, workspace_size_, stream));

    cublasLtMatmulPreferenceDestroy(preference);
    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatrixLayoutDestroy(D_desc);
    cublasLtMatmulDescDestroy(matmul_desc);
}

// ================================================================
//  FP8 inference run: D_bf16 = scale_a * scale_b * A_fp8 @ B_fp8^T
// ================================================================
void GemmRunner::fp8_run(void* A, void* B, void* D,
                         int M, int N, int K,
                         float scale_a, float scale_b,
                         cudaStream_t stream) {
    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatrixLayout_t A_desc, B_desc, D_desc;

    CUBLAS_CHECK(cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));

    cublasLtOrder_t row_order = CUBLASLT_ORDER_ROW;
    cublasOperation_t op_N = CUBLAS_OP_N;
    cublasOperation_t op_T = CUBLAS_OP_T;

    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_N, sizeof(op_N)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_T, sizeof(op_T)));

    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&A_desc, CUDA_R_8F_E4M3, M, K, K));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(A_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_8F_E4M3, N, K, K));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(B_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&D_desc, CUDA_R_16BF, M, N, N));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(D_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));

    CUDA_CHECK(cudaMemcpyAsync(d_scale_a_, &scale_a, sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_scale_b_, &scale_b, sizeof(float), cudaMemcpyHostToDevice, stream));

    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmul_desc,
        CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_scale_a_, sizeof(d_scale_a_)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmul_desc,
        CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_scale_b_, sizeof(d_scale_b_)));

    cublasLtMatmulPreference_t preference;
    CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&preference));
    CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(preference,
        CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size_, sizeof(workspace_size_)));

    int returned_results = 0;
    cublasLtMatmulHeuristicResult_t heuristic;
    CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(handle_, matmul_desc,
        A_desc, B_desc, D_desc, D_desc, preference, 1, &heuristic, &returned_results));

    if (returned_results == 0) {
        cublasLtMatmulPreferenceDestroy(preference);
        cublasLtMatrixLayoutDestroy(A_desc);
        cublasLtMatrixLayoutDestroy(B_desc);
        cublasLtMatrixLayoutDestroy(D_desc);
        cublasLtMatmulDescDestroy(matmul_desc);
        throw std::runtime_error("cuBLASLt fp8_run: no algorithm found");
    }

    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasLtMatmul(handle_, matmul_desc,
        &alpha, A, A_desc, B, B_desc, &beta, D, D_desc, D, D_desc,
        &heuristic.algo, workspace_, workspace_size_, stream));

    cublasLtMatmulPreferenceDestroy(preference);
    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatrixLayoutDestroy(D_desc);
    cublasLtMatmulDescDestroy(matmul_desc);
}

// ================================================================
//  FP8 inference with device scale pointers (CUDA Graph compatible)
//  D_bf16 = scale_a * scale_b * A_fp8(M,K) @ B_fp8(N,K)^T
//  d_scale_a, d_scale_b are device float* (no host-device memcpy)
// ================================================================
void GemmRunner::fp8_run_dev(void* A, void* B, void* D,
                              int M, int N, int K,
                              float* d_scale_a, float* d_scale_b,
                              cudaStream_t stream) {
    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatrixLayout_t A_desc, B_desc, D_desc;

    CUBLAS_CHECK(cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));

    cublasLtOrder_t row_order = CUBLASLT_ORDER_ROW;
    cublasOperation_t op_N = CUBLAS_OP_N;
    cublasOperation_t op_T = CUBLAS_OP_T;

    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_N, sizeof(op_N)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_T, sizeof(op_T)));

    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&A_desc, CUDA_R_8F_E4M3, M, K, K));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(A_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_8F_E4M3, N, K, K));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(B_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&D_desc, CUDA_R_16BF, M, N, N));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(D_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));

    // Device scale pointers — no memcpy needed, CUDA Graph compatible
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmul_desc,
        CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_scale_a, sizeof(d_scale_a)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmul_desc,
        CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_scale_b, sizeof(d_scale_b)));

    cublasLtMatmulPreference_t preference;
    CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&preference));
    CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(preference,
        CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size_, sizeof(workspace_size_)));

    int returned_results = 0;
    cublasLtMatmulHeuristicResult_t heuristic;
    CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(handle_, matmul_desc,
        A_desc, B_desc, D_desc, D_desc, preference, 1, &heuristic, &returned_results));

    if (returned_results == 0) {
        cublasLtMatmulPreferenceDestroy(preference);
        cublasLtMatrixLayoutDestroy(A_desc);
        cublasLtMatrixLayoutDestroy(B_desc);
        cublasLtMatrixLayoutDestroy(D_desc);
        cublasLtMatmulDescDestroy(matmul_desc);
        throw std::runtime_error("cuBLASLt fp8_run_dev: no algorithm found");
    }

    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasLtMatmul(handle_, matmul_desc,
        &alpha, A, A_desc, B, B_desc, &beta, D, D_desc, D, D_desc,
        &heuristic.algo, workspace_, workspace_size_, stream));

    cublasLtMatmulPreferenceDestroy(preference);
    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatrixLayoutDestroy(D_desc);
    cublasLtMatmulDescDestroy(matmul_desc);
}

// FP8 no-transpose: D_bf16 = A_fp8(M,K) @ B_fp8(K,N) with device scale pointers
// Matches bf16_nn layout — B stored as (K,N) row-major, no transpose
void GemmRunner::fp8_nn_dev(void* A, void* B, void* D,
                             int M, int N, int K,
                             float* d_scale_a, float* d_scale_b,
                             cudaStream_t stream) {
    auto& entry = get_or_create_cached(FP8_NN_DEV, M, N, K);
    // Update scale pointers per-call (different layers have different scales)
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc,
        CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_scale_a, sizeof(d_scale_a)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc,
        CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_scale_b, sizeof(d_scale_b)));

    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasLtMatmul(handle_, entry.matmul_desc,
        &alpha, A, entry.A_desc, B, entry.B_desc,
        &beta, D, entry.D_desc, D, entry.D_desc,
        &entry.algo, workspace_, workspace_size_, stream));
}

// FP8 transpose-B path: D_bf16 = A_fp8(M,K) @ B_fp8(N,K)^T
// with device scale pointers. This layout is used by the SM89 route,
// where cuBLASLt FP8 rejects the no-transpose NN descriptor.
void GemmRunner::fp8_nt_dev(void* A, void* B, void* D,
                             int M, int N, int K,
                             float* d_scale_a, float* d_scale_b,
                             cudaStream_t stream) {
    auto& entry = get_or_create_cached(FP8_NT_DEV, M, N, K);
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc,
        CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_scale_a, sizeof(d_scale_a)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc,
        CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_scale_b, sizeof(d_scale_b)));

    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasLtMatmul(handle_, entry.matmul_desc,
        &alpha, A, entry.A_desc, B, entry.B_desc,
        &beta, D, entry.D_desc, D, entry.D_desc,
        &entry.algo, workspace_, workspace_size_, stream));
}

// ================================================================
//  FP8 GEMM + BIAS epilogue: D = alpha * A_fp8(M,K) @ B_fp8(K,N) + bias(N)
//  Cached descriptor (pi05 pattern): same shape → same algo. Bias ptr set per-call.
// ================================================================
void GemmRunner::fp8_nn_bias(void* A, void* B, void* D, void* bias,
                              int M, int N, int K, float alpha,
                              cudaStream_t stream) {
    // Cache key: use N+2000000 to distinguish from other FP8 GEMM variants (same as pi05)
    GemmKey key{100, M, N + 2000000, K};
    auto it = gemm_cache_.find(key);
    if (it == gemm_cache_.end()) {
        CachedGemm entry;
        cublasOperation_t opN = CUBLAS_OP_N;
        CUBLAS_CHECK(cublasLtMatmulDescCreate(&entry.matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
        cublasLtEpilogue_t epi = CUBLASLT_EPILOGUE_BIAS;
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi)));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&entry.A_desc, CUDA_R_8F_E4M3, N, K, N));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&entry.B_desc, CUDA_R_8F_E4M3, K, M, K));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&entry.D_desc, CUDA_R_16F, N, M, N));
        cublasLtMatmulPreference_t pref;
        CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size_, sizeof(workspace_size_)));
        cublasLtMatmulHeuristicResult_t result; int ret = 0;
        CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(handle_, entry.matmul_desc, entry.A_desc, entry.B_desc, entry.D_desc, entry.D_desc, pref, 1, &result, &ret));
        entry.algo = result.algo;
        cublasLtMatmulPreferenceDestroy(pref);
        gemm_cache_[key] = entry;
        it = gemm_cache_.find(key);
    }
    auto& e = it->second;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(e.matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
    float beta = 0.0f;
    CUBLAS_CHECK(cublasLtMatmul(handle_, e.matmul_desc, &alpha, B, e.A_desc, A, e.B_desc,
        &beta, D, e.D_desc, D, e.D_desc, &e.algo, workspace_, workspace_size_, stream));
}

// ================================================================
//  G6.7: FP8 GEMM + BIAS epilogue, BF16 output (and BF16 bias dtype).
//  Same logic as fp8_nn_bias above but D and bias are __nv_bfloat16.
//  cuBLASLt sm_120 historically returned NOT_SUPPORTED with FP8+bias
//  on Wan FFN shapes under CUDA 12; CUDA 13 may behave differently.
//  cublasLtMatmulAlgoGetHeuristic returns 0 algos → propagated as
//  cuBLAS error so caller can fall back.
// ================================================================
void GemmRunner::fp8_nn_bias_bf16(void* A, void* B, void* D, void* bias,
                                   int M, int N, int K, float alpha,
                                   cudaStream_t stream) {
    GemmKey key{103, M, N + 5000000, K};
    auto it = gemm_cache_.find(key);
    if (it == gemm_cache_.end()) {
        CachedGemm entry;
        cublasOperation_t opN = CUBLAS_OP_N;
        CUBLAS_CHECK(cublasLtMatmulDescCreate(&entry.matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
        cublasLtEpilogue_t epi = CUBLASLT_EPILOGUE_BIAS;
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi)));
        cudaDataType_t btype = CUDA_R_16BF;
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &btype, sizeof(btype)));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&entry.A_desc, CUDA_R_8F_E4M3, N, K, N));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&entry.B_desc, CUDA_R_8F_E4M3, K, M, K));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&entry.D_desc, CUDA_R_16BF, N, M, N));
        cublasLtMatmulPreference_t pref;
        CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size_, sizeof(workspace_size_)));
        cublasLtMatmulHeuristicResult_t result; int ret = 0;
        CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(handle_, entry.matmul_desc, entry.A_desc, entry.B_desc, entry.D_desc, entry.D_desc, pref, 1, &result, &ret));
        if (ret == 0) {
            cublasLtMatmulPreferenceDestroy(pref);
            cublasLtMatmulDescDestroy(entry.matmul_desc);
            cublasLtMatrixLayoutDestroy(entry.A_desc);
            cublasLtMatrixLayoutDestroy(entry.B_desc);
            cublasLtMatrixLayoutDestroy(entry.D_desc);
            throw std::runtime_error(
                "fp8_nn_bias_bf16: cuBLASLt returned 0 algorithms (NOT_SUPPORTED on this shape)");
        }
        entry.algo = result.algo;
        cublasLtMatmulPreferenceDestroy(pref);
        gemm_cache_[key] = entry;
        it = gemm_cache_.find(key);
    }
    auto& e = it->second;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(e.matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
    float beta = 0.0f;
    CUBLAS_CHECK(cublasLtMatmul(handle_, e.matmul_desc, &alpha, B, e.A_desc, A, e.B_desc,
        &beta, D, e.D_desc, D, e.D_desc, &e.algo, workspace_, workspace_size_, stream));
}

// ================================================================
//  FP8 GEMM + BIAS + residual: D += alpha * A_fp8(M,K) @ B_fp8(K,N) + bias(N)
//  Cached descriptor. beta=1.
// ================================================================
void GemmRunner::fp8_nn_bias_res(void* A, void* B, void* D, void* bias,
                                  int M, int N, int K, float alpha,
                                  cudaStream_t stream) {
    GemmKey key{101, M, N + 4000000, K};
    auto it = gemm_cache_.find(key);
    if (it == gemm_cache_.end()) {
        CachedGemm entry;
        cublasOperation_t opN = CUBLAS_OP_N;
        CUBLAS_CHECK(cublasLtMatmulDescCreate(&entry.matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
        cublasLtEpilogue_t epi = CUBLASLT_EPILOGUE_BIAS;
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi)));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&entry.A_desc, CUDA_R_8F_E4M3, N, K, N));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&entry.B_desc, CUDA_R_8F_E4M3, K, M, K));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&entry.D_desc, CUDA_R_16F, N, M, N));
        cublasLtMatmulPreference_t pref;
        CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size_, sizeof(workspace_size_)));
        cublasLtMatmulHeuristicResult_t result; int ret = 0;
        CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(handle_, entry.matmul_desc, entry.A_desc, entry.B_desc, entry.D_desc, entry.D_desc, pref, 1, &result, &ret));
        entry.algo = result.algo;
        cublasLtMatmulPreferenceDestroy(pref);
        gemm_cache_[key] = entry;
        it = gemm_cache_.find(key);
    }
    auto& e = it->second;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(e.matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
    float beta = 1.0f;
    CUBLAS_CHECK(cublasLtMatmul(handle_, e.matmul_desc, &alpha, B, e.A_desc, A, e.B_desc,
        &beta, D, e.D_desc, D, e.D_desc, &e.algo, workspace_, workspace_size_, stream));
}

// ================================================================
//  FP8 GEMM + GELU + BIAS epilogue: D = GELU(alpha * A_fp8(M,K) @ B_fp8(K,N) + bias(N))
//  Matches pi05 gmm_fp8_kn_gelu_bias. Output is FP16.
// ================================================================
void GemmRunner::fp8_nn_gelu_bias(void* A, void* B, void* D, void* bias,
                                   int M, int N, int K, float alpha,
                                   cudaStream_t stream) {
    GemmKey key{102, M, N + 3000000, K};
    auto it = gemm_cache_.find(key);
    if (it == gemm_cache_.end()) {
        CachedGemm entry;
        cublasOperation_t opN = CUBLAS_OP_N;
        CUBLAS_CHECK(cublasLtMatmulDescCreate(&entry.matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
        cublasLtEpilogue_t epi = CUBLASLT_EPILOGUE_GELU_BIAS;
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi)));
        cudaDataType_t btype = CUDA_R_16F;
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &btype, sizeof(btype)));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&entry.A_desc, CUDA_R_8F_E4M3, N, K, N));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&entry.B_desc, CUDA_R_8F_E4M3, K, M, K));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&entry.D_desc, CUDA_R_16F, N, M, N));
        cublasLtMatmulPreference_t pref;
        CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size_, sizeof(workspace_size_)));
        cublasLtMatmulHeuristicResult_t result; int ret = 0;
        CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(handle_, entry.matmul_desc, entry.A_desc, entry.B_desc, entry.D_desc, entry.D_desc, pref, 1, &result, &ret));
        entry.algo = result.algo;
        cublasLtMatmulPreferenceDestroy(pref);
        gemm_cache_[key] = entry;
        it = gemm_cache_.find(key);
    }
    auto& e = it->second;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(e.matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
    float beta = 0.0f;
    CUBLAS_CHECK(cublasLtMatmul(handle_, e.matmul_desc, &alpha, B, e.A_desc, A, e.B_desc,
        &beta, D, e.D_desc, D, e.D_desc, &e.algo, workspace_, workspace_size_, stream));
}

// ================================================================
//  FP8 GEMM with device descale → FP16 output
//  Uses GemmRunner's handle_ for consistent algo. Col-major layout matching pi05.
// ================================================================
void GemmRunner::fp8_descale_fp16(void* A, void* B, void* D,
                                    int M, int N, int K,
                                    float* act_descale, float* w_descale,
                                    cudaStream_t stream) {
    GemmKey key{103, M, N + 6000000, K};
    auto it = gemm_cache_.find(key);
    if (it == gemm_cache_.end()) {
        CachedGemm entry;
        cublasOperation_t opN = CUBLAS_OP_N;
        CUBLAS_CHECK(cublasLtMatmulDescCreate(&entry.matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&entry.A_desc, CUDA_R_8F_E4M3, N, K, N));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&entry.B_desc, CUDA_R_8F_E4M3, K, M, K));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&entry.D_desc, CUDA_R_16F, N, M, N));
        cublasLtMatmulPreference_t pref;
        CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size_, sizeof(workspace_size_)));
        cublasLtMatmulHeuristicResult_t result; int ret = 0;
        CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(handle_, entry.matmul_desc, entry.A_desc, entry.B_desc, entry.D_desc, entry.D_desc, pref, 1, &result, &ret));
        entry.algo = result.algo;
        cublasLtMatmulPreferenceDestroy(pref);
        gemm_cache_[key] = entry;
        it = gemm_cache_.find(key);
    }
    auto& e = it->second;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(e.matmul_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_descale, sizeof(w_descale)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(e.matmul_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &act_descale, sizeof(act_descale)));
    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasLtMatmul(handle_, e.matmul_desc, &alpha, B, e.A_desc, A, e.B_desc,
        &beta, D, e.D_desc, D, e.D_desc, &e.algo, workspace_, workspace_size_, stream));
}

#ifdef ENABLE_NVFP4
// ================================================================
//  NVFP4 block-scaled inference: D_bf16(M,N) = Act_fp4(M,K) × W_fp4(K,N)
// ================================================================
void GemmRunner::fp4_nn_dev(void* A_fp4, void* SFA, void* B_fp4, void* SFB,
                             void* D, int M, int N, int K,
                             cudaStream_t stream) {
    auto& entry = get_or_create_cached(FP4_NN_DEV, M, N, K);
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc,
        CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &SFA, sizeof(SFA)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc,
        CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &SFB, sizeof(SFB)));

    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasLtMatmul(handle_, entry.matmul_desc,
        &alpha, A_fp4, entry.A_desc, B_fp4, entry.B_desc,
        &beta, D, entry.C_desc, D, entry.D_desc,
        &entry.algo, workspace_, workspace_size_, stream));
}

void GemmRunner::autotune_fp4_nn_dev(void* A_fp4, void* SFA, void* B_fp4, void* SFB,
                                       void* D, int M, int N, int K,
                                       int num_algos) {
    auto& entry = get_or_create_cached(FP4_NN_DEV, M, N, K);
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc,
        CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &SFA, sizeof(SFA)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc,
        CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &SFB, sizeof(SFB)));
    autotune_cached(entry, A_fp4, B_fp4, D, 1.0f, 0.0f, num_algos);
}
#endif  // ENABLE_NVFP4

// ================================================================
//  *_at: a cached product on M rows with the algorithm its plain entry
//  runs for select_rows rows
// ================================================================
GemmRunner::CachedGemm& GemmRunner::descale_fp16_cached(int M, int N, int K) {
    // as fp8_descale_fp16 makes its entry, under its key
    GemmKey key{103, M, N + 6000000, K};
    auto it = gemm_cache_.find(key);
    if (it != gemm_cache_.end()) return it->second;
    CachedGemm entry;
    cublasOperation_t opN = CUBLAS_OP_N;
    CUBLAS_CHECK(cublasLtMatmulDescCreate(&entry.matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&entry.A_desc, CUDA_R_8F_E4M3, N, K, N));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&entry.B_desc, CUDA_R_8F_E4M3, K, M, K));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&entry.D_desc, CUDA_R_16F, N, M, N));
    cublasLtMatmulPreference_t pref;
    CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
    CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                      &workspace_size_, sizeof(workspace_size_)));
    cublasLtMatmulHeuristicResult_t result;
    int ret = 0;
    const cublasStatus_t status = cublasLtMatmulAlgoGetHeuristic(handle_, entry.matmul_desc, entry.A_desc,
        entry.B_desc, entry.D_desc, entry.D_desc, pref, 1, &result, &ret);
    cublasLtMatmulPreferenceDestroy(pref);
    if (status != CUBLAS_STATUS_SUCCESS || ret == 0) {
        cublasLtMatrixLayoutDestroy(entry.A_desc);
        cublasLtMatrixLayoutDestroy(entry.B_desc);
        cublasLtMatrixLayoutDestroy(entry.D_desc);
        cublasLtMatmulDescDestroy(entry.matmul_desc);
        throw std::runtime_error("cuBLASLt: no algorithm for fp8_descale_fp16 " + std::to_string(M) + "x"
                                 + std::to_string(N) + "x" + std::to_string(K) + " (status "
                                 + std::to_string(static_cast<int>(status)) + ")");
    }
    entry.algo = result.algo;
    return gemm_cache_.emplace(key, entry).first->second;
}

GemmRunner::CachedGemm& GemmRunner::plain_cached(int kind, int M, int N, int K) {
    switch (kind) {
        case AT_FP16_NN: return get_or_create_cached(FP16_NN, M, N, K);
        case AT_BF16_NN: return get_or_create_cached(BF16_NN, M, N, K);
        case AT_FP8_NT_DEV: return get_or_create_cached(FP8_NT_DEV, M, N, K);
        case AT_FP8_DESCALE_FP16: return descale_fp16_cached(M, N, K);
        case AT_FP8_NT_DEV_FP16: return nt_fp16_cached(M, N, K);
        case AT_FP8_NN_DEV: return get_or_create_cached(FP8_NN_DEV, M, N, K);
        default: break;
    }
    throw std::invalid_argument("GemmRunner: unknown product kind " + std::to_string(kind));
}

GemmRunner::CachedGemm& GemmRunner::get_or_create_at(int kind, int M, int N, int K, int select_rows) {
    const std::array<int, 5> key{kind, M, N, K, select_rows};
    auto it = at_cache_.find(key);
    if (it != at_cache_.end()) return it->second;
    if (M <= 0 || N <= 0 || K <= 0 || select_rows <= 0) {
        throw std::invalid_argument("GemmRunner *_at: positive M, N, K and select_rows are required");
    }
    const cublasLtMatmulAlgo_t algo = plain_cached(kind, select_rows, N, K).algo;
    CachedGemm entry = plain_cached(kind, M, N, K);    // its descriptors stay owned by gemm_cache_
    entry.algo = algo;
    cublasLtMatmulHeuristicResult_t checked;
    const cublasStatus_t status = cublasLtMatmulAlgoCheck(handle_, entry.matmul_desc, entry.A_desc, entry.B_desc,
        entry.has_C_desc ? entry.C_desc : entry.D_desc, entry.D_desc, &entry.algo, &checked);
    if (status != CUBLAS_STATUS_SUCCESS || checked.state != CUBLAS_STATUS_SUCCESS
            || checked.workspaceSize > workspace_size_) {
        throw std::runtime_error("GemmRunner *_at: the algorithm run for " + std::to_string(select_rows)
                                 + " rows cannot run " + std::to_string(M) + " rows (" + std::to_string(M) + "x"
                                 + std::to_string(N) + "x" + std::to_string(K) + ")");
    }
    return at_cache_.emplace(key, entry).first->second;
}

void GemmRunner::fp16_nn_at(void* A, void* B, void* D, int M, int N, int K, int select_rows,
                            cudaStream_t stream) {
    auto& e = get_or_create_at(AT_FP16_NN, M, N, K, select_rows);
    const cublasLtMatmulAlgo_t& algo = at_algo(AT_FP16_NN, M, N, K, select_rows, stream);
    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasLtMatmul(handle_, e.matmul_desc, &alpha, A, e.A_desc, B, e.B_desc,
        &beta, D, e.D_desc, D, e.D_desc, &algo, workspace_, workspace_size_, stream));
}

void GemmRunner::bf16_nn_at(void* A, void* B, void* D, int M, int N, int K, int select_rows,
                            cudaStream_t stream) {
    auto& e = get_or_create_at(AT_BF16_NN, M, N, K, select_rows);
    const cublasLtMatmulAlgo_t& algo = at_algo(AT_BF16_NN, M, N, K, select_rows, stream);
    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasLtMatmul(handle_, e.matmul_desc, &alpha, A, e.A_desc, B, e.B_desc,
        &beta, D, e.D_desc, D, e.D_desc, &algo, workspace_, workspace_size_, stream));
}

void GemmRunner::fp8_nt_dev_at(void* A, void* B, void* D, int M, int N, int K,
                               float* d_scale_a, float* d_scale_b, int select_rows, cudaStream_t stream) {
    auto& e = get_or_create_at(AT_FP8_NT_DEV, M, N, K, select_rows);
    const cublasLtMatmulAlgo_t& algo = at_algo(AT_FP8_NT_DEV, M, N, K, select_rows, stream);
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(e.matmul_desc,
        CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_scale_a, sizeof(d_scale_a)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(e.matmul_desc,
        CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_scale_b, sizeof(d_scale_b)));
    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasLtMatmul(handle_, e.matmul_desc, &alpha, A, e.A_desc, B, e.B_desc,
        &beta, D, e.D_desc, D, e.D_desc, &algo, workspace_, workspace_size_, stream));
}

void GemmRunner::fp8_descale_fp16_at(void* A, void* B, void* D, int M, int N, int K,
                                     float* act_descale, float* w_descale, int select_rows,
                                     cudaStream_t stream) {
    auto& e = get_or_create_at(AT_FP8_DESCALE_FP16, M, N, K, select_rows);
    const cublasLtMatmulAlgo_t& algo = at_algo(AT_FP8_DESCALE_FP16, M, N, K, select_rows, stream);
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(e.matmul_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                                &w_descale, sizeof(w_descale)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(e.matmul_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                                &act_descale, sizeof(act_descale)));
    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasLtMatmul(handle_, e.matmul_desc, &alpha, B, e.A_desc, A, e.B_desc,
        &beta, D, e.D_desc, D, e.D_desc, &algo, workspace_, workspace_size_, stream));
}

void GemmRunner::fp8_nt_dev_fp16_at(void* A, void* B, void* D, int M, int N, int K,
                                    float* d_scale_a, float* d_scale_b, int select_rows, cudaStream_t stream) {
    auto& e = get_or_create_at(AT_FP8_NT_DEV_FP16, M, N, K, select_rows);
    const cublasLtMatmulAlgo_t& algo = at_algo(AT_FP8_NT_DEV_FP16, M, N, K, select_rows, stream);
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(e.matmul_desc,
        CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_scale_a, sizeof(d_scale_a)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(e.matmul_desc,
        CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_scale_b, sizeof(d_scale_b)));
    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasLtMatmul(handle_, e.matmul_desc, &alpha, A, e.A_desc, B, e.B_desc,
        &beta, D, e.D_desc, D, e.D_desc, &algo, workspace_, workspace_size_, stream));
}

void GemmRunner::fp8_nn_dev_at(void* A, void* B, void* D, int M, int N, int K,
                               float* d_scale_a, float* d_scale_b, int select_rows, cudaStream_t stream) {
    auto& e = get_or_create_at(AT_FP8_NN_DEV, M, N, K, select_rows);
    const cublasLtMatmulAlgo_t& algo = at_algo(AT_FP8_NN_DEV, M, N, K, select_rows, stream);
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(e.matmul_desc,
        CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_scale_a, sizeof(d_scale_a)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(e.matmul_desc,
        CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_scale_b, sizeof(d_scale_b)));
    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasLtMatmul(handle_, e.matmul_desc, &alpha, A, e.A_desc, B, e.B_desc,
        &beta, D, e.D_desc, D, e.D_desc, &algo, workspace_, workspace_size_, stream));
}

bool GemmRunner::at_runs(int kind, int M, int N, int K, int select_rows) {
    const std::array<int, 5> key{kind, M, N, K, select_rows};
    if (at_cache_.count(key)) return true;
    if (kind < AT_FP16_NN || kind > AT_FP8_NN_DEV || M <= 0 || N <= 0 || K <= 0 || select_rows <= 0) {
        throw std::invalid_argument("GemmRunner at_runs: a kind and positive M, N, K, select_rows are required");
    }
    const cublasLtMatmulAlgo_t algo = plain_cached(kind, select_rows, N, K).algo;
    CachedGemm& plain = plain_cached(kind, M, N, K);
    cublasLtMatmulHeuristicResult_t checked;
    const cublasStatus_t status = cublasLtMatmulAlgoCheck(handle_, plain.matmul_desc, plain.A_desc, plain.B_desc,
        plain.has_C_desc ? plain.C_desc : plain.D_desc, plain.D_desc, &algo, &checked);
    return status == CUBLAS_STATUS_SUCCESS && checked.state == CUBLAS_STATUS_SUCCESS
           && checked.workspaceSize <= workspace_size_;
}

GemmRunner::AlgoConfig GemmRunner::at_config(int kind, int M, int N, int K, int select_rows) {
    auto& e = get_or_create_at(kind, M, N, K, select_rows);
    auto read = [&](cublasLtMatmulAlgoConfigAttributes_t attribute) {
        uint64_t value = 0;
        size_t size = 0;
        CUBLAS_CHECK(cublasLtMatmulAlgoConfigGetAttribute(&e.algo, attribute, nullptr, 0, &size));
        if (size == 0 || size > sizeof(value)) return -1;
        CUBLAS_CHECK(cublasLtMatmulAlgoConfigGetAttribute(&e.algo, attribute, &value, size, &size));
        return static_cast<int>(value);
    };
    return {read(CUBLASLT_ALGO_CONFIG_ID), read(CUBLASLT_ALGO_CONFIG_TILE_ID),
            read(CUBLASLT_ALGO_CONFIG_STAGES_ID), read(CUBLASLT_ALGO_CONFIG_SPLITK_NUM),
            read(CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME), read(CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING),
            read(CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION), read(CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID)};
}

// ================================================================
//  *_at: the fastest algorithm with the selected algorithm's bits
// ================================================================
#include <cuda_fp16.h>

namespace {

// an operand: type 0 bf16, 1 fp16, 2 fp8 e4m3; values uniform in [-1, 1), or (wide) of
// random sign and binary exponent in [-7, 3], whose products and sums need more bits than an
// accumulator keeps (on uniform FP8 values every product, and most sums, are exact, so
// algorithms accumulating otherwise give the same bits there)
__global__ void at_fill_kernel(void* out, size_t count, uint32_t seed, int type, bool wide) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < count;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        uint32_t h = static_cast<uint32_t>(i) * 0x9E3779B1u ^ seed;
        h ^= h >> 16; h *= 0x85EBCA6Bu; h ^= h >> 13; h *= 0xC2B2AE35u; h ^= h >> 16;
        float u = static_cast<float>(h >> 8) * (1.0f / 16777216.0f) * 2.0f - 1.0f;
        if (wide) {
            const int e = static_cast<int>(h % 11u) - 7;
            u = copysignf(ldexpf(1.0f + fabsf(u), e), u);
        }
        if (type == 0) {
            static_cast<uint16_t*>(out)[i] = __bfloat16_as_ushort(__float2bfloat16(u));
        } else if (type == 1) {
            static_cast<uint16_t*>(out)[i] = __half_as_ushort(__float2half(u));
        } else {
            static_cast<uint8_t*>(out)[i] = __nv_cvt_float_to_fp8(u, __NV_SATFINITE, __NV_E4M3);
        }
    }
}

}  // namespace

const cublasLtMatmulAlgo_t& GemmRunner::at_algo(int kind, int M, int N, int K, int select_rows,
                                                cudaStream_t stream) {
    const std::array<int, 5> key{kind, M, N, K, select_rows};
    auto it = at_matched_.find(key);
    if (it == at_matched_.end()) {
        cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(stream, &capturing));
        if (capturing == cudaStreamCaptureStatusNone) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            try {
                at_match(kind, M, N, K, select_rows);
            } catch (const std::exception&) {
                // no match (its inputs did not fit): the selected algorithm, once and for all
                cudaGetLastError();
                at_matched_[key] = get_or_create_at(kind, M, N, K, select_rows).algo;
            }
            it = at_matched_.find(key);
        }
    }
    return it != at_matched_.end() ? it->second : get_or_create_at(kind, M, N, K, select_rows).algo;
}

GemmRunner::MatchReport GemmRunner::at_match(int kind, int M, int N, int K, int select_rows) {
    const std::array<int, 5> key{kind, M, N, K, select_rows};
    auto done = at_report_.find(key);
    if (done != at_report_.end()) return done->second;
    CachedGemm& entry = get_or_create_at(kind, M, N, K, select_rows);
    const AlgoConfig selected = match_read_config(entry.algo);
    const bool fp8 = kind == AT_FP8_NT_DEV || kind == AT_FP8_DESCALE_FP16 || kind == AT_FP8_NT_DEV_FP16
                     || kind == AT_FP8_NN_DEV;
    const int in_type = kind == AT_BF16_NN ? 0 : (kind == AT_FP16_NN ? 1 : 2);
    const size_t in_bytes = fp8 ? 1 : 2;
    // the operands in the order the descriptors take them (fp8_descale_fp16
    // puts the weight first)
    const bool weight_first = kind == AT_FP8_DESCALE_FP16;
    const size_t first_count = static_cast<size_t>(weight_first ? N : M) * K;
    const size_t second_count = static_cast<size_t>(weight_first ? M : N) * K;
    const size_t d_count = static_cast<size_t>(M) * N;
    // input pairs: enough that about 2^18 outputs are compared (a few rows give few), 2 to 64
    const size_t outputs = static_cast<size_t>(M) * N;
    const int rounds = static_cast<int>(std::min<size_t>(64, std::max<size_t>(2, ((1u << 18) + outputs - 1) / outputs)));
    std::vector<void*> x(rounds, nullptr), y(rounds, nullptr);
    std::vector<uint16_t*> ref(rounds, nullptr);
    void* ws = nullptr;
    uint16_t* out = nullptr;
    unsigned int* differ = nullptr;
    float* scales = nullptr;
    size_t ws_size = 0;
    cudaStream_t s = nullptr;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    auto reset_scales = [&]() {
        // the descriptor is the plain entry's too: no pointer into this match's memory stays on it
        if (!fp8) return;
        float* none = nullptr;
        cublasLtMatmulDescSetAttribute(entry.matmul_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &none, sizeof(none));
        cublasLtMatmulDescSetAttribute(entry.matmul_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &none, sizeof(none));
    };
    auto release = [&]() {
        for (int i = 0; i < rounds; ++i) { cudaFree(x[i]); cudaFree(y[i]); cudaFree(ref[i]); }
        cudaFree(out); cudaFree(differ); cudaFree(scales); cudaFree(ws);
        if (e0) cudaEventDestroy(e0);
        if (e1) cudaEventDestroy(e1);
        if (s) cudaStreamDestroy(s);
    };
    try {
        // The candidates, each with the selected algorithm's split of the inner dimension.
        std::vector<cublasLtMatmulAlgo_t> candidates;
        std::vector<std::array<int, 7>> seen;
        const cublasLtMatrixLayout_t C_desc = entry.has_C_desc ? entry.C_desc : entry.D_desc;
        auto add = [&](cublasLtMatmulAlgo_t algo) {
            const int32_t split = selected.split_k;
            const uint32_t reduction = static_cast<uint32_t>(selected.reduction);
            if (split >= 0)
                cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &split, sizeof(split));
            if (selected.reduction >= 0)
                cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &reduction,
                                                     sizeof(reduction));
            const AlgoConfig c = match_read_config(algo);
            if (c.id != selected.id) return;            // the selected algorithm's family only
            const std::array<int, 7> id{c.id, c.tile, c.stages, c.split_k, c.reduction, c.swizzle, c.custom};
            if (std::find(seen.begin(), seen.end(), id) != seen.end()) return;
            cublasLtMatmulHeuristicResult_t checked;
            if (cublasLtMatmulAlgoCheck(handle_, entry.matmul_desc, entry.A_desc, entry.B_desc, C_desc,
                                        entry.D_desc, &algo, &checked) != CUBLAS_STATUS_SUCCESS
                    || checked.state != CUBLAS_STATUS_SUCCESS || checked.workspaceSize > workspace_size_) return;
            seen.push_back(id);
            candidates.push_back(algo);
            ws_size = std::max(ws_size, checked.workspaceSize);
        };
        add(entry.algo);
        if (candidates.empty()) {
            throw std::runtime_error("GemmRunner at_match: the selected algorithm does not run "
                                     + std::to_string(M) + " rows");
        }
        cublasLtMatmulPreference_t preference;
        CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&preference));
        CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                          &workspace_size_, sizeof(workspace_size_)));
        for (int rows : {M, select_rows}) {
            CachedGemm& plain = plain_cached(kind, rows, N, K);
            cublasLtMatmulHeuristicResult_t results[64];
            int found = 0;
            if (cublasLtMatmulAlgoGetHeuristic(handle_, plain.matmul_desc, plain.A_desc, plain.B_desc,
                                               plain.has_C_desc ? plain.C_desc : plain.D_desc, plain.D_desc,
                                               preference, 64, results, &found) == CUBLAS_STATUS_SUCCESS)
                for (int i = 0; i < found; ++i) add(results[i].algo);
        }
        cublasLtMatmulPreferenceDestroy(preference);
        // every tile, stage count and swizzle of the selected algorithm's family
        {
            const cudaDataType_t in = kind == AT_BF16_NN ? CUDA_R_16BF : (kind == AT_FP16_NN ? CUDA_R_16F : CUDA_R_8F_E4M3);
            const cudaDataType_t o = (kind == AT_BF16_NN || kind == AT_FP8_NT_DEV || kind == AT_FP8_NN_DEV)
                                         ? CUDA_R_16BF : CUDA_R_16F;
            cublasLtMatmulAlgo_t family;
            if (cublasLtMatmulAlgoInit(handle_, CUBLAS_COMPUTE_32F, CUDA_R_32F, in, in, o, o, selected.id,
                                       &family) == CUBLAS_STATUS_SUCCESS) {
                auto caps = [&](cublasLtMatmulAlgoCapAttributes_t attribute) {
                    size_t size = 0;
                    std::vector<uint32_t> ids;
                    if (cublasLtMatmulAlgoCapGetAttribute(&family, attribute, nullptr, 0, &size) == CUBLAS_STATUS_SUCCESS
                            && size >= sizeof(uint32_t)) {
                        ids.resize(size / sizeof(uint32_t));
                        cublasLtMatmulAlgoCapGetAttribute(&family, attribute, ids.data(), size, &size);
                    }
                    return ids;
                };
                std::vector<uint32_t> tiles = caps(CUBLASLT_ALGO_CAP_TILE_IDS), stages = caps(CUBLASLT_ALGO_CAP_STAGES_IDS);
                if (tiles.empty()) tiles.push_back(static_cast<uint32_t>(selected.tile));
                if (stages.empty()) stages.push_back(static_cast<uint32_t>(selected.stages));
                int32_t swizzle_support = 0;
                size_t size = 0;
                cublasLtMatmulAlgoCapGetAttribute(&family, CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT, &swizzle_support,
                                                  sizeof(swizzle_support), &size);
                for (uint32_t tile : tiles)
                    for (uint32_t stage : stages)
                        for (uint32_t swizzle = 0; swizzle <= (swizzle_support ? 1u : 0u); ++swizzle) {
                            cublasLtMatmulAlgo_t algo = family;
                            const uint32_t custom = static_cast<uint32_t>(selected.custom > 0 ? selected.custom : 0);
                            cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile));
                            cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stage, sizeof(stage));
                            cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &swizzle,
                                                                 sizeof(swizzle));
                            cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &custom,
                                                                 sizeof(custom));
                            add(algo);
                        }
            }
        }

        // Two inputs of the call's shape, the selected algorithm's outputs, a candidate's output; a
        // workspace of the match's own.
        CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreate(&e0));
        CUDA_CHECK(cudaEventCreate(&e1));
        for (int i = 0; i < rounds; ++i) {
            CUDA_CHECK(cudaMalloc(&x[i], first_count * in_bytes));
            CUDA_CHECK(cudaMalloc(&y[i], second_count * in_bytes));
            CUDA_CHECK(cudaMalloc(&ref[i], d_count * 2));
            at_fill_kernel<<<1024, 256, 0, s>>>(x[i], first_count, 0x1234567u + 2 * i, in_type, i % 2 == 1);
            at_fill_kernel<<<1024, 256, 0, s>>>(y[i], second_count, 0x7654321u + 2 * i, in_type, i % 2 == 1);
        }
        CUDA_CHECK(cudaMalloc(&out, d_count * 2));
        CUDA_CHECK(cudaMalloc(&differ, sizeof(unsigned int)));
        // FP8 operand scales of no special value, another pair per input: an algorithm that applies
        // them otherwise (in another order, or folded) gives other bits there, as on real scales
        CUDA_CHECK(cudaMalloc(&scales, 4 * sizeof(float)));
        if (ws_size > 0) CUDA_CHECK(cudaMalloc(&ws, ws_size));
        const float host_scales[4] = {0.3711f, 1.9063f, 2.2969f, 0.0613f};
        CUDA_CHECK(cudaMemcpyAsync(scales, host_scales, sizeof(host_scales), cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaGetLastError());
        const float alpha = 1.0f, beta = 0.0f;
        auto run = [&](const cublasLtMatmulAlgo_t& algo, int input, void* d) {
            if (fp8) {
                float* sa = scales + 2 * (input % 2);
                float* sb = scales + 2 * (input % 2) + 1;
                cublasLtMatmulDescSetAttribute(entry.matmul_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sa, sizeof(sa));
                cublasLtMatmulDescSetAttribute(entry.matmul_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sb, sizeof(sb));
            }
            return cublasLtMatmul(handle_, entry.matmul_desc, &alpha, x[input], entry.A_desc, y[input], entry.B_desc,
                                  &beta, d, C_desc, d, entry.D_desc, &algo, ws, ws_size, s);
        };
        for (int i = 0; i < rounds; ++i) CUBLAS_CHECK(run(entry.algo, i, ref[i]));
        std::vector<int> order;                     // the wide inputs (odd) first: they reject most
        for (int i = 1; i < rounds; i += 2) order.push_back(i);
        for (int i = 0; i < rounds; i += 2) order.push_back(i);
        auto equal = [&](const cublasLtMatmulAlgo_t& algo) {
            for (int i : order) {
                if (run(algo, i, out) != CUBLAS_STATUS_SUCCESS) return false;
                CUDA_CHECK(cudaMemsetAsync(differ, 0, sizeof(unsigned int), s));
                match_compare_kernel<<<512, 256, 0, s>>>(ref[i], out, M, N, N, differ);
                unsigned int host = 1;
                CUDA_CHECK(cudaMemcpyAsync(&host, differ, sizeof(host), cudaMemcpyDeviceToHost, s));
                CUDA_CHECK(cudaStreamSynchronize(s));
                if (cudaGetLastError() != cudaSuccess || host != 0) return false;
            }
            return true;
        };
        auto time_us = [&](const cublasLtMatmulAlgo_t& algo) {
            for (int i = 0; i < 2; ++i) run(algo, 0, out);
            std::vector<float> t;
            for (int i = 0; i < 7; ++i) {
                CUDA_CHECK(cudaEventRecord(e0, s));
                run(algo, 0, out);
                CUDA_CHECK(cudaEventRecord(e1, s));
                CUDA_CHECK(cudaEventSynchronize(e1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
                t.push_back(ms * 1000.0f);
            }
            std::sort(t.begin(), t.end());
            return t[t.size() / 2];
        };
        MatchReport report{static_cast<int>(candidates.size()), 1, 0.0f, 0.0f, selected, selected};
        cublasLtMatmulAlgo_t best = entry.algo;
        report.selected_us = report.matched_us = time_us(entry.algo);
        // the equal candidates by one run each (after the equality runs), then the fastest few timed
        std::vector<std::pair<float, size_t>> quick;
        for (size_t i = 1; i < candidates.size(); ++i) {
            if (!equal(candidates[i])) continue;
            ++report.equal;
            CUDA_CHECK(cudaEventRecord(e0, s));
            run(candidates[i], 0, out);
            CUDA_CHECK(cudaEventRecord(e1, s));
            CUDA_CHECK(cudaEventSynchronize(e1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            quick.emplace_back(ms, i);
        }
        std::sort(quick.begin(), quick.end());
        for (size_t k = 0; k < quick.size() && k < 8; ++k) {
            const float us = time_us(candidates[quick[k].second]);
            if (us < report.matched_us) { report.matched_us = us; best = candidates[quick[k].second]; }
        }
        report.matched = match_read_config(best);
        CUDA_CHECK(cudaStreamSynchronize(s));
        reset_scales();
        release();
        at_matched_[key] = best;
        return at_report_.emplace(key, report).first->second;
    } catch (...) {
        if (s) cudaStreamSynchronize(s);
        reset_scales();
        release();
        throw;
    }
}

// ================================================================
//  fp8_nt_dev_fp16: D_fp16(M,N) = A_fp8(M,K) @ B_fp8(N,K)^T, device scales
// ================================================================
GemmRunner::CachedGemm& GemmRunner::nt_fp16_cached(int M, int N, int K) {
    // fp8_nt_dev's descriptors with an FP16 output
    GemmKey key{104, M, N + 7000000, K};
    auto it = gemm_cache_.find(key);
    if (it != gemm_cache_.end()) return it->second;
    const cublasLtOrder_t row_order = CUBLASLT_ORDER_ROW;
    const cublasOperation_t op_N = CUBLAS_OP_N, op_T = CUBLAS_OP_T;
    CachedGemm entry;
    CUBLAS_CHECK(cublasLtMatmulDescCreate(&entry.matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_N, sizeof(op_N)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(entry.matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_T, sizeof(op_T)));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&entry.A_desc, CUDA_R_8F_E4M3, M, K, K));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(entry.A_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&entry.B_desc, CUDA_R_8F_E4M3, N, K, K));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(entry.B_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&entry.D_desc, CUDA_R_16F, M, N, N));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(entry.D_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order)));
    cublasLtMatmulPreference_t pref;
    CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
    CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                      &workspace_size_, sizeof(workspace_size_)));
    cublasLtMatmulHeuristicResult_t result;
    int ret = 0;
    const cublasStatus_t status = cublasLtMatmulAlgoGetHeuristic(handle_, entry.matmul_desc, entry.A_desc,
        entry.B_desc, entry.D_desc, entry.D_desc, pref, 1, &result, &ret);
    cublasLtMatmulPreferenceDestroy(pref);
    if (status != CUBLAS_STATUS_SUCCESS || ret == 0) {
        cublasLtMatrixLayoutDestroy(entry.A_desc);
        cublasLtMatrixLayoutDestroy(entry.B_desc);
        cublasLtMatrixLayoutDestroy(entry.D_desc);
        cublasLtMatmulDescDestroy(entry.matmul_desc);
        throw std::runtime_error("cuBLASLt: no algorithm for fp8_nt_dev_fp16 " + std::to_string(M) + "x"
                                 + std::to_string(N) + "x" + std::to_string(K) + " (status "
                                 + std::to_string(static_cast<int>(status)) + ")");
    }
    entry.algo = result.algo;
    return gemm_cache_.emplace(key, entry).first->second;
}

void GemmRunner::fp8_nt_dev_fp16(void* A, void* B, void* D, int M, int N, int K,
                                 float* d_scale_a, float* d_scale_b, cudaStream_t stream) {
    auto& e = nt_fp16_cached(M, N, K);
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(e.matmul_desc,
        CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_scale_a, sizeof(d_scale_a)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(e.matmul_desc,
        CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_scale_b, sizeof(d_scale_b)));
    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasLtMatmul(handle_, e.matmul_desc, &alpha, A, e.A_desc, B, e.B_desc,
        &beta, D, e.D_desc, D, e.D_desc, &e.algo, workspace_, workspace_size_, stream));
}

// ================================================================
//  fp8_kn_available: FP8 kernels for a (K,N) weight in this cuBLASLt
// ================================================================
bool GemmRunner::fp8_kn_available() {
    cublasLtHandle_t handle = nullptr;
    if (cublasLtCreate(&handle) != CUBLAS_STATUS_SUCCESS) return false;
    const int M = 128, N = 4096, K = 4096;
    const cublasLtOrder_t row_order = CUBLASLT_ORDER_ROW;
    const cublasOperation_t op_N = CUBLAS_OP_N;
    size_t workspace = 256u << 20;
    auto heuristics = [&](bool rows) {
        // rows: fp8_nn_dev's row-major descriptors (BF16 out); else fp8_descale_fp16's column-major ones (FP16 out)
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t a = nullptr, b = nullptr, d = nullptr;
        cublasLtMatmulPreference_t pref = nullptr;
        int found = 0;
        if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS) {
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_N, sizeof(op_N));
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_N, sizeof(op_N));
            if (rows) {
                cublasLtMatrixLayoutCreate(&a, CUDA_R_8F_E4M3, M, K, K);
                cublasLtMatrixLayoutCreate(&b, CUDA_R_8F_E4M3, K, N, N);
                cublasLtMatrixLayoutCreate(&d, CUDA_R_16BF, M, N, N);
                for (auto l : {a, b, d})
                    if (l) cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_ORDER, &row_order, sizeof(row_order));
            } else {
                cublasLtMatrixLayoutCreate(&a, CUDA_R_8F_E4M3, N, K, N);
                cublasLtMatrixLayoutCreate(&b, CUDA_R_8F_E4M3, K, M, K);
                cublasLtMatrixLayoutCreate(&d, CUDA_R_16F, N, M, N);
            }
            if (a && b && d && cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
                cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace,
                                                     sizeof(workspace));
                cublasLtMatmulHeuristicResult_t result;
                if (cublasLtMatmulAlgoGetHeuristic(handle, desc, a, b, d, d, pref, 1, &result, &found)
                        != CUBLAS_STATUS_SUCCESS) found = 0;
            }
        }
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        for (auto l : {a, b, d}) if (l) cublasLtMatrixLayoutDestroy(l);
        if (desc) cublasLtMatmulDescDestroy(desc);
        return found > 0;
    };
    const bool available = heuristics(true) && heuristics(false);
    cublasLtDestroy(handle);
    return available;
}
