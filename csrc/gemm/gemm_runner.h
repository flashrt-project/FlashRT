#pragma once

#include <cublasLt.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <map>
#include <array>
#include <functional>

// Check cuBLAS status
#define CUBLAS_CHECK(expr)                                              \
    do {                                                                \
        cublasStatus_t status = (expr);                                 \
        if (status != CUBLAS_STATUS_SUCCESS) {                          \
            throw std::runtime_error(                                   \
                std::string("cuBLAS error at ") + __FILE__ + ":" +      \
                std::to_string(__LINE__) + " code=" +                   \
                std::to_string(static_cast<int>(status)));              \
        }                                                               \
    } while (0)

#define CUDA_CHECK(expr)                                                \
    do {                                                                \
        cudaError_t err = (expr);                                       \
        if (err != cudaSuccess) {                                       \
            throw std::runtime_error(                                   \
                std::string("CUDA error at ") + __FILE__ + ":" +        \
                std::to_string(__LINE__) + ": " +                       \
                cudaGetErrorString(err));                                \
        }                                                               \
    } while (0)

class GemmRunner {
public:
    GemmRunner();
    ~GemmRunner();

    // BF16 GEMM: D = alpha * A @ B^T + beta * C
    // A: (M, K) row-major bf16
    // B: (N, K) row-major bf16 (transposed as col-major in GEMM)
    // D: (M, N) row-major bf16
    float bf16_gemm(void* A, void* B, void* D,
                    int M, int N, int K,
                    float alpha, float beta,
                    int warmup, int iters);

    // FP8 GEMM: D = scale_a * scale_b * (A_fp8 @ B_fp8^T)
    // A: (M, K) row-major fp8_e4m3
    // B: (N, K) row-major fp8_e4m3
    // D: (M, N) row-major bf16
    float fp8_gemm(void* A, void* B, void* D,
                   int M, int N, int K,
                   float scale_a, float scale_b,
                   int warmup, int iters);

#ifdef ENABLE_NVFP4
    // NVFP4 Block-Scaled GEMM: D = A_fp4 @ B_fp4^T (with per-16-element UE4M3 scales)
    float fp4_gemm(void* A, void* SFA, void* B, void* SFB, void* D,
                   int M, int N, int K,
                   int warmup, int iters);
#endif

    // ── Inference (no timing, no sync, stream-based) ──

    // BF16: D = A(M,K) @ B(N,K)^T  (row-major, B transposed)
    void bf16_run(void* A, void* B, void* D,
                  int M, int N, int K,
                  cudaStream_t stream = 0);

    // BF16 + BIAS epilogue over the same B layout as bf16_run:
    //   D(M,N) = A(M,K) @ B(N,K)^T + bias(N), all row-major BF16, fp32 accumulate.
    // B is an nn.Linear weight as stored, (N,K), so no transpose or repack is
    // needed on the caller's side, and the sum is rounded to BF16 exactly once.
    // bf16_nn_bias computes the same shape from a (K,N) B; this is the (N,K)
    // twin, and it reaches cuBLASLt through column-major views because the
    // row-order formulation with a BIAS epilogue has no algorithm on sm_120 —
    // see the note in gemm_runner.cu.
    void bf16_nt_bias(void* A, void* B, void* D, void* bias,
                      int M, int N, int K,
                      cudaStream_t stream = 0);

    // BF16: D = A(M,K) @ B(K,N)  (row-major, no transpose)
    // FP16 GEMM with a fused per-column bias epilogue.
    void fp16_nn_bias(void* A, void* B, void* D, void* bias,
                      int M, int N, int K, cudaStream_t stream);

    void bf16_nn(void* A, void* B, void* D,
                 int M, int N, int K,
                 cudaStream_t stream = 0);

    // The same product on an algorithm that does not split the inner
    // dimension (split-K 1): the library's first-ranked one, or, where every
    // ranked algorithm splits, its default with the split removed. The
    // library's default follows the shape and may split K for some row
    // counts, which sums an output's terms in another order; this entry
    // keeps one order whatever the row count where the library's unsplit
    // algorithms for the shape agree (SM90: one family for every row count).
    // On SM80 the first-ranked unsplit algorithm changes family with the row
    // count and the families do not sum in one order: use bf16_nn_selected
    // there. Throws when the library has no such algorithm for the shape.
    void bf16_nn_unsplit(void* A, void* B, void* D,
                         int M, int N, int K,
                         cudaStream_t stream = 0);
    // The configuration bf16_nn_unsplit runs for a shape, as the library
    // reports it.
    struct AlgoConfig {
        int id, tile, stages, split_k, reduction, swizzle, custom, cluster;
    };
    AlgoConfig bf16_nn_unsplit_config(int M, int N, int K);
    // BF16 no-transpose, D(M,N) = A(M,K) @ B(K,N) with B and D row-major at
    // leading dimensions ldb and ldd (>= N), run with the algorithm the
    // library ranks first for `select_rows` rows of the same operands rather
    // than for M. An engine whose GEMMs run the algorithm chosen at a fixed
    // row count (FlashRT-Train pins its algorithms at a reference row count)
    // is matched by asking at that count. Throws when that algorithm cannot
    // run M rows.
    void bf16_nn_selected(void* A, void* B, void* D, int M, int N, int K,
                          int ldb, int ldd, int select_rows,
                          cudaStream_t stream = 0);
    AlgoConfig bf16_nn_selected_config(int M, int N, int K, int ldb, int ldd,
                                       int select_rows);
    // bf16_nn_selected's output bits, by the fastest algorithm that gives
    // them for M rows. The candidates are the library's algorithms for M and
    // for select_rows and every tile, stage count and swizzle of the selected
    // algorithm's family, each with the selected algorithm's split of the
    // inner dimension; a candidate is kept only when its output equals the
    // selected algorithm's bit for bit on two inputs of the call's shape (an
    // algorithm that orders an output's terms otherwise does not), and the
    // fastest kept one is run. The match is made on a call outside stream
    // capture (bf16_nn_match makes it ahead); until then, and when nothing is
    // faster, the selected algorithm runs.
    void bf16_nn_matched(void* A, void* B, void* D, int M, int N, int K,
                         int ldb, int ldd, int select_rows,
                         cudaStream_t stream = 0);
    struct MatchReport {
        int candidates, equal;
        float selected_us, matched_us;
        AlgoConfig selected, matched;
    };
    MatchReport bf16_nn_match(int M, int N, int K, int ldb, int ldd, int select_rows);

    // fp16_nn, bf16_nn, fp8_nt_dev, fp8_descale_fp16, fp8_nt_dev_fp16 and fp8_nn_dev on M rows with the
    // algorithm the plain entry runs for `select_rows` rows of the same
    // operands: the one this runner has cached for that shape (the
    // library's first-ranked, or the autotuned one where the shape was
    // autotuned here), read at the first call. The algorithm fixes how an
    // output's terms are summed (the split of the inner dimension, the
    // instruction order), so a pass that stacks several samples' rows can
    // compute each row as the plain entry does on one sample's rows.
    // Throws when that algorithm cannot run M rows.
    void fp16_nn_at(void* A, void* B, void* D, int M, int N, int K, int select_rows,
                    cudaStream_t stream = 0);
    void bf16_nn_at(void* A, void* B, void* D, int M, int N, int K, int select_rows,
                    cudaStream_t stream = 0);
    void fp8_nt_dev_at(void* A, void* B, void* D, int M, int N, int K,
                       float* d_scale_a, float* d_scale_b, int select_rows,
                       cudaStream_t stream = 0);
    void fp8_descale_fp16_at(void* A, void* B, void* D, int M, int N, int K,
                             float* act_descale, float* w_descale, int select_rows,
                             cudaStream_t stream = 0);
    void fp8_nt_dev_fp16_at(void* A, void* B, void* D, int M, int N, int K,
                            float* d_scale_a, float* d_scale_b, int select_rows,
                            cudaStream_t stream = 0);
    void fp8_nn_dev_at(void* A, void* B, void* D, int M, int N, int K,
                       float* d_scale_a, float* d_scale_b, int select_rows,
                       cudaStream_t stream = 0);
    // The kinds of the *_at entries, and the configuration of the algorithm
    // an entry selects (it runs that one or, once matched, another with its
    // output bits; at_match reports which).
    enum AtKind { AT_FP16_NN = 0, AT_BF16_NN = 1, AT_FP8_NT_DEV = 2, AT_FP8_DESCALE_FP16 = 3,
                  AT_FP8_NT_DEV_FP16 = 4, AT_FP8_NN_DEV = 5 };
    AlgoConfig at_config(int kind, int M, int N, int K, int select_rows);
    // Whether that algorithm runs M rows (an algorithm the library picks for
    // a row or two may not).
    bool at_runs(int kind, int M, int N, int K, int select_rows);
    // An *_at entry runs the fastest algorithm that gives the selected
    // algorithm's output bits on M rows, as bf16_nn_match finds it (the
    // library's algorithms for M and for select_rows rows and every tile,
    // stage count and swizzle of the selected algorithm's family, with its
    // split of the inner dimension; kept when equal bit for bit on two
    // inputs of the call's shape, one uniform in [-1, 1) and one of random
    // sign and binary exponent in [-7, 3], whose sums an accumulator does not
    // keep exactly, on FP8 with scales of no special value: uniform FP8
    // values alone sum exactly, and algorithms that accumulate otherwise
    // agree there). The match is made at the entry's first
    // call outside stream capture, or here ahead; until then, and where the
    // match fails (no memory for its inputs), the selected algorithm runs.
    MatchReport at_match(int kind, int M, int N, int K, int select_rows);

    // BF16 GEMM with a fused FP32 bias epilogue (PyTorch addmm equivalent).
    void bf16_nn_bias_f32(void* A, void* B, void* D, void* bias,
                          int M, int N, int K, cudaStream_t stream = 0);

    // BF16 inputs with an FP32 output.  Used to reproduce a fused-bias
    // epilogue exactly: accumulate in FP32, add the bias, round once.
    void bf16_nn_fp32(void* A, void* B, void* D,
                      int M, int N, int K,
                      cudaStream_t stream = 0);

    // FP16: D = A(M,K) @ B(K,N)  (row-major, no transpose)
    void fp16_nn(void* A, void* B, void* D,
                 int M, int N, int K,
                 cudaStream_t stream = 0);

    // BF16 with residual: D += A(M,K) @ B(K,N)  (row-major, no transpose)
    // Fuses residual add into GEMM accumulator (FP32), avoiding BF16 round-trip
    void bf16_nn_res(void* A, void* B, void* D,
                     int M, int N, int K,
                     cudaStream_t stream = 0);

    // BF16 + BIAS epilogue: D = A(M,K) @ B(K,N) + bias(N)
    void bf16_nn_bias(void* A, void* B, void* D, void* bias,
                       int M, int N, int K,
                       cudaStream_t stream = 0);

    // BF16 + BIAS + GELU epilogue: D = GELU(A(M,K) @ B(K,N) + bias(N))
    void bf16_nn_bias_gelu(void* A, void* B, void* D, void* bias,
                            int M, int N, int K,
                            cudaStream_t stream = 0);

    // BF16 + BIAS + residual: D += A(M,K) @ B(K,N) + bias(N)
    void bf16_nn_bias_res(void* A, void* B, void* D, void* bias,
                           int M, int N, int K,
                           cudaStream_t stream = 0);

    // FP8: D_bf16 = scale_a * scale_b * A_fp8(M,K) @ B_fp8(N,K)^T
    void fp8_run(void* A, void* B, void* D,
                 int M, int N, int K,
                 float scale_a, float scale_b,
                 cudaStream_t stream = 0);

    // FP8 with device scale pointers (CUDA Graph compatible)
    // d_scale_a, d_scale_b: device float* (already on GPU)
    void fp8_run_dev(void* A, void* B, void* D,
                     int M, int N, int K,
                     float* d_scale_a, float* d_scale_b,
                     cudaStream_t stream = 0);

    // FP8 no-transpose: D_bf16 = A_fp8(M,K) @ B_fp8(K,N) with device scale pointers
    // Matches bf16_nn layout — B stored as (K,N), no transpose
    void fp8_nn_dev(void* A, void* B, void* D,
                    int M, int N, int K,
                    float* d_scale_a, float* d_scale_b,
                    cudaStream_t stream = 0);

    // FP8 no-transpose: D_fp16 = A_fp8(M,K) @ B_fp8(K,N) with device scale pointers
    // Same as fp8_nn_dev but with FP16 output (avoids bf16→fp16 cast overhead).
    // Supports autotuning via autotune_fp8_nn_dev_fp16.
    void fp8_nn_dev_fp16(void* A, void* B, void* D,
                         int M, int N, int K,
                         float* d_scale_a, float* d_scale_b,
                         cudaStream_t stream = 0);

    // FP8 transpose-B path for SM89-compatible cuBLASLt layouts:
    // D_bf16 = A_fp8(M,K) @ B_fp8(N,K)^T with device scale pointers.
    // B is stored as (N,K) row-major.
    void fp8_nt_dev(void* A, void* B, void* D,
                    int M, int N, int K,
                    float* d_scale_a, float* d_scale_b,
                    cudaStream_t stream = 0);

    // FP8 with host alpha + BIAS epilogue: D = alpha * A_fp8 @ B_fp8 + bias
    // Matches pi05 gmm_fp8_kn_bias: host scalar alpha, per-GEMM bias vector
    void fp8_nn_bias(void* A, void* B, void* D, void* bias,
                     int M, int N, int K, float alpha,
                     cudaStream_t stream = 0);

    // G6.7: FP8 GEMM with host alpha + BIAS epilogue, BF16 output
    // Same as fp8_nn_bias but with BF16 output and BF16 bias dtype.
    // Targets Motus Wan FP8 sites (which run bf16 throughout; the fp16
    // variant above forces an extra cast). Throws if cuBLASLt sm_120
    // returns no algorithm for the requested shape (caller must fall
    // back to fp8_nn_dev + add_bias_bf16).
    void fp8_nn_bias_bf16(void* A, void* B, void* D, void* bias,
                           int M, int N, int K, float alpha,
                           cudaStream_t stream = 0);

    // FP8 with host alpha + BIAS + residual: D += alpha * A_fp8 @ B_fp8 + bias
    // Matches pi05 gmm_fp8_kn_bias_res: beta=1 for residual accumulate
    void fp8_nn_bias_res(void* A, void* B, void* D, void* bias,
                         int M, int N, int K, float alpha,
                         cudaStream_t stream = 0);

    // FP8 with host alpha + GELU + BIAS epilogue: D = GELU(alpha * A_fp8 @ B_fp8 + bias)
    // Matches pi05 gmm_fp8_kn_gelu_bias: FP16 output with GELU activation
    void fp8_nn_gelu_bias(void* A, void* B, void* D, void* bias,
                          int M, int N, int K, float alpha,
                          cudaStream_t stream = 0);

    // FP8 with device descale → FP16 output (matches pi05 gmm_fp8_kn_descale)
    // Uses shared handle_ for consistent algo selection
    void fp8_descale_fp16(void* A, void* B, void* D,
                           int M, int N, int K,
                           float* act_descale, float* w_descale,
                           cudaStream_t stream = 0);

    // fp8_nt_dev with an FP16 output: D_fp16 = A_fp8(M,K) @ B_fp8(N,K)^T,
    // device scale pointers. The weight is stored (N,K): the operand order
    // cuBLASLt has FP8 kernels for on every GPU and library version (cuBLAS
    // 12 on sm_120 has none for a (K,N) weight; fp8_descale_fp16 takes one).
    void fp8_nt_dev_fp16(void* A, void* B, void* D,
                         int M, int N, int K,
                         float* d_scale_a, float* d_scale_b,
                         cudaStream_t stream = 0);
    // Whether the loaded cuBLASLt has FP8 kernels for a (K,N) weight on the
    // current device (fp8_nn_dev, fp8_descale_fp16), asked of its heuristic
    // at one shape (128 x 4096 x 4096): cuBLAS 12 has none on sm_120.
    static bool fp8_kn_available();

#ifdef ENABLE_NVFP4
    // NVFP4 block-scaled: D_bf16 = A_fp4(M,K) @ B_fp4(K,N) with per-16-block UE4M3 scales
    void fp4_nn_dev(void* A_fp4, void* SFA, void* B_fp4, void* SFB,
                    void* D, int M, int N, int K,
                    cudaStream_t stream = 0);
#endif

    // ── Autotune: benchmark top-N algorithms and cache the best ──
    // Call before CUDA Graph capture. Uses dummy data at the provided pointers.
    void autotune_bf16_nn(void* A, void* B, void* D,
                          int M, int N, int K, int num_algos = 16);
    void autotune_fp16_nn(void* A, void* B, void* D,
                          int M, int N, int K, int num_algos = 16);
    void autotune_fp8_nn_dev(void* A, void* B, void* D,
                             int M, int N, int K,
                             float* d_scale_a, float* d_scale_b,
                             int num_algos = 16);
    void autotune_fp8_nn_dev_fp16(void* A, void* B, void* D,
                                  int M, int N, int K,
                                  float* d_scale_a, float* d_scale_b,
                                  int num_algos = 16);
    void autotune_fp8_nt_dev(void* A, void* B, void* D,
                             int M, int N, int K,
                             float* d_scale_a, float* d_scale_b,
                             int num_algos = 16);
#ifdef ENABLE_NVFP4
    void autotune_fp4_nn_dev(void* A_fp4, void* SFA, void* B_fp4, void* SFB,
                              void* D, int M, int N, int K,
                              int num_algos = 16);
#endif

private:
    cublasLtHandle_t handle_;
    void* workspace_;
    size_t workspace_size_;
    // Pre-allocated device scale storage for fp8_run
    float* d_scale_a_;
    float* d_scale_b_;

    // ── GEMM descriptor + algorithm cache ──
    enum GemmType { BF16_NN = 0, BF16_NN_RES = 1, FP8_NN_DEV = 2,
                    FP8_NT_DEV = 5, FP16_NN = 4, FP8_NN_DEV_FP16 = 6,
                    BF16_NN_FP32 = 7, BF16_NN_UNSPLIT = 8
#ifdef ENABLE_NVFP4
        , FP4_NN_DEV = 3
#endif
    };

    struct GemmKey {
        int type, M, N, K;
        bool operator==(const GemmKey& o) const {
            return type == o.type && M == o.M && N == o.N && K == o.K;
        }
    };

    struct GemmKeyHash {
        size_t operator()(const GemmKey& k) const {
            size_t h = std::hash<int>()(k.type);
            h ^= std::hash<int>()(k.M) + 0x9e3779b9 + (h << 6) + (h >> 2);
            h ^= std::hash<int>()(k.N) + 0x9e3779b9 + (h << 6) + (h >> 2);
            h ^= std::hash<int>()(k.K) + 0x9e3779b9 + (h << 6) + (h >> 2);
            return h;
        }
    };

    struct CachedGemm {
        cublasLtMatmulDesc_t matmul_desc;
        cublasLtMatrixLayout_t A_desc, B_desc, C_desc, D_desc;
        cublasLtMatmulAlgo_t algo;
        bool has_C_desc = false;  // FP4 needs separate C descriptor (BF16 != FP4)
    };

    std::unordered_map<GemmKey, CachedGemm, GemmKeyHash> gemm_cache_;
    // bf16_nn_selected: (M, N, K, ldb, ldd, select_rows) -> descriptors, algorithm
    std::map<std::array<int, 6>, CachedGemm> selected_cache_;
    CachedGemm& get_or_create_selected(int M, int N, int K, int ldb, int ldd, int select_rows);
    // bf16_nn_matched: the same key -> the algorithm run, and what the match found
    std::map<std::array<int, 6>, cublasLtMatmulAlgo_t> matched_algo_;
    std::map<std::array<int, 6>, MatchReport> matched_report_;
    // *_at: (kind, M, N, K, select_rows) -> the plain entry's descriptors
    // for M rows (owned by gemm_cache_) with its algorithm for select_rows
    std::map<std::array<int, 5>, CachedGemm> at_cache_;
    CachedGemm& get_or_create_at(int kind, int M, int N, int K, int select_rows);
    std::map<std::array<int, 5>, cublasLtMatmulAlgo_t> at_matched_;
    std::map<std::array<int, 5>, MatchReport> at_report_;
    // the algorithm an *_at call runs (matching first where it can)
    const cublasLtMatmulAlgo_t& at_algo(int kind, int M, int N, int K, int select_rows, cudaStream_t stream);
    // the plain entry's cache entry of a kind; fp8_descale_fp16's is made as
    // that entry makes it
    CachedGemm& plain_cached(int kind, int M, int N, int K);
    CachedGemm& descale_fp16_cached(int M, int N, int K);
    // fp8_nt_dev_fp16's cache entry
    CachedGemm& nt_fp16_cached(int M, int N, int K);

    // Setup descriptors for a given GEMM type and shape, store in cache
    CachedGemm& get_or_create_cached(GemmType type, int M, int N, int K);
    // Autotune helper: benchmark algorithms and pick the best
    void autotune_cached(CachedGemm& entry, void* A, void* B, void* D,
                         float alpha, float beta, int num_algos,
                         float* d_scale_a = nullptr, float* d_scale_b = nullptr);
};
