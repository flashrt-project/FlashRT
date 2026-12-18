// SPDX-License-Identifier: Apache-2.0
//
// C ABI of libflashrt_hybrid_sm120: kernels of hybrid decoders (gated DeltaNet + gated attention, Qwen3.5
// family) and of the DFlash 2 drafter on SM120. Every entry takes device pointers and a stream, allocates
// nothing, and returns 0 on success.
#pragma once

#include <cuda_runtime_api.h>

#ifdef __cplusplus
extern "C" {
#endif

// weight formats
#define FRT_HY_NVFP4 0
#define FRT_HY_FP8 1
#define FRT_HY_BF16 2

// rows GEMM epilogues
#define FRT_HY_EPI_BF16 0  // y[r][n] = bf16(acc * scale)
#define FRT_HY_EPI_F32 1   // y[r][n] = acc * scale (FP32)
#define FRT_HY_EPI_ADD 2   // y[r][n] = bf16(y[r][n] + bf16(acc * scale))   (residual add in place)

// state modes (DeltaNet convolution / recurrence)
#define FRT_HY_COMMIT 0  // rows become part of the state
#define FRT_HY_PEEK 1    // outputs only, state unchanged (verification rows)
#define FRT_HY_FOLD 2    // state only: fold the first *nrows rows

typedef struct {
  int format;            // FRT_HY_*
  const void* w;         // repacked units
  const void* sf;        // NVFP4 repacked block scales (else unused)
  const void* x;         // BF16 [R][ldx]
  int ldx;
  int N, K, R;           // R in 1..16, N % 16 == 0, K % unit_k == 0
  int units_per_split;   // K units per block (unit_k = 64 / 32 / 16 for NVFP4 / FP8 / BF16)
  void* y;
  int ldy;
  int epilogue;          // FRT_HY_EPI_*
  void* partial;         // FP32 [splits][R][N] when K is split
  void* counters;        // int [ceil(N / 128)], zero before the first call (kept zero by the kernel)
  int seg_end[4];        // output rows [seg_end[i-1], seg_end[i]) use seg_scale[i]; unused entries: large
  float seg_scale[4];
  int pdl;               // launch with programmatic dependent launch
  const void* row_scale; // optional FP32 [N]: per-output-row scale (replaces the segment scales)
} frt_hy_rows_gemm_args;

int frt_hy_rows_gemm(const frt_hy_rows_gemm_args* a, cudaStream_t stream);

// Repack a checkpoint weight [N, K] into rows-GEMM units (and NVFP4 scales [N, K/16] into unit scales).
// dst: N * K / unit_elems_per_byte bytes (NVFP4: N*K/2, FP8: N*K, BF16: 2*N*K); dst_sf: N * K / 16 bytes.
int frt_hy_repack(int format, const void* src, const void* src_sf, void* dst, void* dst_sf, int N, int K,
                  cudaStream_t stream);

// Long rows (prefill) on the tensor cores: activations quantized per row (frt_hy_quant_rows), weights in units.
typedef struct {
  int format;            // FRT_HY_NVFP4 (W4A4) or FRT_HY_FP8 (W8A8)
  const void* w;         // units
  const void* sf;        // NVFP4 unit scales
  const void* xq;        // NVFP4 [M][K/2] / FP8 [M][K]
  const void* xsf;       // NVFP4 [M][K/16] E4M3
  const float* xgs;      // [M] per-row activation scale
  int M, N, K;           // K % (4 * unit_k) == 0
  void* y;
  int ldy;
  int epilogue;          // FRT_HY_EPI_*
  int seg_end[4];
  float seg_scale[4];
  const void* row_scale; // optional FP32 [N]
  int pdl;
} frt_hy_lp_gemm_args;

int frt_hy_lp_gemm(const frt_hy_lp_gemm_args* a, cudaStream_t s);
// x BF16 [M][ldx] -> NVFP4 (codes [M][K/2], E4M3 per 16 [M][K/16], FP32 per row) or FP8 (E4M3 [M][K], FP32 per row)
int frt_hy_quant_rows(int format, const void* x, int ldx, int M, int K, void* xq, void* xsf, float* xgs,
                      cudaStream_t s, int pdl);

// Units -> dense BF16 [N, K] of the exactly representable part (no per-tensor / segment scale).
int frt_hy_unpack(int format, const void* w, const void* sf, void* dst, int N, int K, cudaStream_t stream);

int frt_hy_embed(const int* ids, const void* table, void* out, int ldo, int R, int H, cudaStream_t s, int pdl);
int frt_hy_rmsnorm(const void* x, int ldx, const void* w, void* out, int ldo, int R, int H, float eps, float offset,
                   cudaStream_t s, int pdl);
int frt_hy_silu_mul(const void* gu, int ldg, void* out, int ldo, int R, int I, cudaStream_t s, int pdl);
int frt_hy_attn_gate(const void* o, const void* qg, int ldq, void* out, int R, int heads, int D, cudaStream_t s, int pdl);
int frt_hy_attn_prep(const void* qkv, int ldq, const void* q_norm, const void* k_norm, void* q_out, void* k_cache,
                     void* v_cache, const int* kv_len, const int* pos3, const int* pos_base, const float* inv_freq,
                     int R, int heads, int kv_heads, int D, int rot, float eps, cudaStream_t s, int pdl);
int frt_hy_gated_norm(const void* o, const void* z, int ldz, const void* w, void* out, int R, int heads, float eps,
                      cudaStream_t s, int pdl);
int frt_hy_argmax(const float* x, int ldx, int R, int V, int* out, float* pv, int* pi, int* counters, int slices,
                  cudaStream_t s, int pdl);
// DeltaNet conv + SiLU of R rows of x (q | k | v channels, pre-conv); q, k leave l2-normalised FP32
// qk[r][2 kh][128] (q scaled by 1/sqrt(128)), v BF16 v_out[r][ldv]. mode FRT_HY_COMMIT / PEEK / FOLD (state only,
// first *nrows rows).
int frt_hy_gdn_conv(const void* x, int ldx, const void* w, void* state, float* qk, void* v_out, int ldv, int R,
                    const int* nrows, int C, int kh, int mode, cudaStream_t s, int pdl);
// DeltaNet recurrence over R rows (or *nrows in FOLD mode). State FP32 [vh][Dv][Dk]. ab: a (vh), b (vh) per row;
// ab_lo > 0: a and b are sums of two parts (the second at ab + ab_lo).
int frt_hy_gdn_recur(const float* qk, const void* v, int ldv, const void* ab, int lda, int ab_lo, const float* neg_exp_a,
                     const float* dt_bias, float* state, void* out, int R, const int* nrows, int kh, int vh, int mode,
                     cudaStream_t s, int pdl);

// Causal attention of R <= 16 new rows (already written to the cache at *kv_len ..) over the cache; split-KV
// with `chunk` keys per split (max_splits * chunk >= slots). o_part: FP32 [max_splits][R*heads][D],
// ml_part: FP32 [max_splits][R*heads][2]. out: BF16 [R][heads][D].
int frt_hy_attn_rows(const void* q, const void* k_cache, const void* v_cache, const int* kv_len, void* out,
                     float* o_part, float* ml_part, int R, int heads, int kv_heads, int D, int chunk, int max_splits,
                     float scale, cudaStream_t s, int pdl);

// Ring + sliding window attention (DFlash drafters): keys at positions [max(0, *pos - window), *pos + R) in slot
// position & (ring - 1); row r sees positions >= *pos + r - window (the block itself bidirectionally).
// max_splits * chunk >= window + R.
int frt_hy_attn_ring(const void* q, const void* k_ring, const void* v_ring, const int* pos, void* out,
                     float* o_part, float* ml_part, int R, int heads, int kv_heads, int D, int window, int ring,
                     int chunk, int max_splits, float scale, cudaStream_t s, int pdl);

// DFlash 2 drafter block operations (see dflash2.cu).
int frt_hy_df_conv(const void* x, int ldx, const void* coef, int ldc, int side_off, const void* base, void* out,
                   void* res, const void* norm_w, void* out_norm, int B, int H, int G, float eps, cudaStream_t s,
                   int pdl);
int frt_hy_df_qk(const void* qkv, int ldq, int k_off, int v_off, const void* q_norm, const void* k_norm, void* q_out,
                 void* k_ring, void* v_ring, const long long* pos0, long long* ring_pos, int R, int nh, int nkv, int D,
                 int ring, const float* inv_freq, float eps, cudaStream_t s, int pdl);
int frt_hy_df_topk(const float* logits, int rows, int V, int slices, float* pv, int* pi, const void* hid,
                   const void* pred_cb, const void* succ_cb, const long long* anchor, long long* drafts,
                   float* top_vals, int rank, float softcap, cudaStream_t s, int pdl);

#ifdef __cplusplus
}
#endif
