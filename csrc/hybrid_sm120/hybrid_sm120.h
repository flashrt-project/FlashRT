// SPDX-License-Identifier: Apache-2.0
//
// C ABI of libflashrt_hybrid_sm120: kernels of hybrid decoders (gated DeltaNet + gated attention, Qwen3.5
// family) and of the DFlash 2 drafter on SM120. Every entry takes device pointers and a stream and returns 0 on
// success; nothing allocates except frt_hy_lt_gemm (cuBLASLt handle, workspace) on its first call.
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
  const void* w;         // [N, K] row-major (NVFP4: [N, K/2] bytes, low nibble = even column)
  const void* sf;        // NVFP4: block scales [N, K/16] E4M3 in the 128 x 4 tiled layout (else unused)
  const void* x;         // BF16 [R][ldx]
  int ldx;
  int N, K, R;           // R in 1..16, N % 16 == 0, K a multiple of 256 / 128 / 64 (NVFP4 / FP8 / BF16)
  void* y;
  int ldy;
  int epilogue;          // FRT_HY_EPI_*
  int seg_end[4];        // output rows [seg_end[i-1], seg_end[i]) use seg_scale[i]; unused entries: large
  float seg_scale[4];
  int pdl;               // launch with programmatic dependent launch
  const void* row_scale; // optional FP32 [N]: per-output-row scale (replaces the segment scales)
  int tpb;               // 16-row tiles per block (1, 2, 4; 0 = by shape)
  const void* pf;        // optional: after its main loop the grid prefetches [pf, pf + pf_bytes) into L2 (evict_last),
  long long pf_bytes;    //   e.g. the next GEMM's weights, so DRAM keeps streaming across the kernels in between
  const void* pf2;
  long long pf2_bytes;
  int kb;                // K split across blocks (1: none; 0: by shape). kb > 1: partial sums meet in ws, the
  float* ws;             //   last block of a tile group adds them in block order (deterministic);
  long long ws_floats;   //   ws: kb * (N / 16) * 256 FP32, cnt: N / 16 ints, zero (left zero)
  int* cnt;
} frt_hy_rows_gemm_args;

int frt_hy_rows_gemm(const frt_hy_rows_gemm_args* a, cudaStream_t stream);


// x BF16 [M][ldx] -> NVFP4 (codes [M][K/2], E4M3 per 16 [M][K/16], FP32 per row) or FP8 (E4M3 [M][K], FP32 per row)
// Long rows through cuBLASLt on checkpoint-layout weights ([N, K] row-major; NVFP4 block scales 128 x 4 tiled).
typedef struct {
  int format;            // FRT_HY_NVFP4 / FRT_HY_FP8 / FRT_HY_BF16
  const void* w;         // [N, K] (NVFP4: [N, K/2] bytes)
  const void* w_sf;      // tiled block scales of w: NVFP4 E4M3 per 16; FP8 UE8M0 per 32 (unit scales: bytes 127)
  const void* x;         // quantized activations [M, K] (frt_hy_lt_quant), or BF16 [M, ldx]
  int ldx;
  const void* x_sf;      // tiled block scales of x (frt_hy_lt_quant)
  const float* alpha;    // device scalar multiplier of the FP32 accumulator
  int M, N, K;
  void* y;
  int ldy;
  int out_f32;           // FP32 output instead of BF16
  int accumulate;        // y = alpha * acc + y
  const void* bias;      // optional BF16 [N], added after alpha (BF16 output only)
  void* ws;              // optional workspace (else the library's): GEMMs that may run concurrently on different
  long long ws_bytes;    //   streams need their own (split-K reductions keep state in it)
} frt_hy_lt_gemm_args;
int frt_hy_lt_gemm(const frt_hy_lt_gemm_args* a, cudaStream_t s);
// Activation quantization for frt_hy_lt_gemm (NVFP4: per-tensor global + E4M3 per 16; FP8: MXFP8, UE8M0 per 32);
// rmax: [M] scratch; xsf: tiled, rows padded to 128;
// writes xscale[0] and, when alpha is set, alpha[i] = xscale * seg_scale[i] (i < 4; seg_scale host, null = 1).
int frt_hy_lt_quant(int format, const void* x, int ldx, int M, int K, float* rmax, void* xq, void* xsf,
                    float* xscale, const float* seg_scale, float* alpha, cudaStream_t s, int pdl);
// Vision tower pieces (vision.cu). LayerNorm of M rows of D (D % 32 == 0) to BF16 y and / or MXFP8 (xq [M][D] bytes,
// xsf tiled for rows of merge * D: `merge` consecutive rows form one row of the quantized matrix).
int frt_hy_layernorm(const void* x, int ldx, int M, int D, const void* w, const void* b, float eps, void* y, int ldy,
                     void* xq, void* xsf, int merge, cudaStream_t s, int pdl);
// act: 0 none, 1 GELU (tanh), 2 GELU (erf); BF16 result written back (write_bf16) and / or quantized to MXFP8.
int frt_hy_act_quant(void* x, int ldx, int M, int K, int act, int write_bf16, void* xq, void* xsf, cudaStream_t s,
                     int pdl);
// 2D rotary in place on the q and k heads of qkv rows ([S][ld]: q heads, k heads, ...), cos / sin FP32 [S][Dh].
int frt_hy_rotary_2d(void* qkv, int ld, int S, int H, int Dh, const float* cs, const float* sn, cudaStream_t s,
                     int pdl);
// y[m, n] = acc[m, n] * rs[n]: per-row weight scales after an FP32-output frt_hy_lt_gemm.
// mode 0: BF16 y; 1: BF16 y += (one rounding); 2: FP32 y.
int frt_hy_rowscale_out(const float* acc, int M, int N, const float* rs, void* y, int ldy, int mode, cudaStream_t s,
                        int pdl);


int frt_hy_embed(const int* ids, const void* table, void* out, int ldo, int R, int H, cudaStream_t s, int pdl);
// n_words (<= 4096) 64-bit words from device memory to pinned host memory (its UVA pointer) with plain stores
int frt_hy_put_host(const void* src, void* host_dst, int n_words, cudaStream_t s, int pdl);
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
// Lazy fold: verification rows (PEEK) after first folding the *pn rows the previous verification accepted (pending
// rows: pre-conv inputs px [n][ldpx]; q / k, v, a / b in qk_p / v_p / ab_p, same layouts as the call's own rows).
// The conv kernel reads the conv state and the pending rows; the recurrence kernel then folds both states.
int frt_hy_gdn_conv_lazy(const void* x, int ldx, const void* w, const void* state, float* qk, void* v_out, int ldv,
                         int R, int C, int kh, const void* px, int ldpx, const int* pn, cudaStream_t s, int pdl);
int frt_hy_gdn_recur_lazy(const float* qk, const void* v, int ldv, const void* ab, int lda, int ab_lo,
                          const float* neg_exp_a, const float* dt_bias, float* state, void* out, int R, int kh, int vh,
                          const float* qk_p, const void* v_p, const void* ab_p, const int* pn, const void* cx, int ldcx,
                          void* cstate, int C, cudaStream_t s, int pdl);

// Fold the first *nrows verification rows of every layer (FOLD of gdn_conv + gdn_recur for all layers, one
// launch): per-layer strides for the row buffers, nea / dtb stacked [layer][vh]; block per (layer, hpb v-heads).
int frt_hy_gdn_fold_layers(const float* qk, long long qk_ls, int qk_ld, const void* v, long long v_ls, int ldv,
                           const void* ab, long long ab_ls, int lda, int ab_lo, const float* nea, const float* dtb,
                           float* state, const void* cx, long long cx_ls, int ldcx, void* cstate, int C,
                           const int* nrows, int layers, int kh, int vh, int hpb, cudaStream_t s, int pdl);
// Long rows (prefill, COMMIT): the same recurrence over chunks of 16 rows (gdn_chunk.cu); writes outputs and the
// final state. scratch: 16-byte aligned, at least frt_hy_gdn_chunked_scratch(R, kh, vh) floats.
long long frt_hy_gdn_chunked_scratch(int R, int kh, int vh);
int frt_hy_gdn_chunked(const float* qk, const void* v, int ldv, const void* ab, int lda, int ab_lo,
                       const float* neg_exp_a, const float* dt_bias, float* state, void* out, int R, int kh, int vh,
                       float* scratch, long long scratch_floats, cudaStream_t s, int pdl);

// Causal attention of R <= 16 new rows (already written to the cache at *kv_len ..) over the cache; split-KV
// with `chunk` keys per split (max_splits * chunk >= slots). o_part: FP32 [max_splits][R*heads][D],
// ml_part: FP32 [max_splits][R*heads][2]. out: BF16 [R][heads][D].
int frt_hy_attn_rows(const void* q, const void* k_cache, const void* v_cache, const int* kv_len, void* out,
                     float* o_part, float* ml_part, int R, int heads, int kv_heads, int D, int chunk, int max_splits,
                     int target_splits, float scale, cudaStream_t s, int pdl);
// frt_hy_attn_rows with the gated attention's output gate fused (= attn_rows then attn_gate).
int frt_hy_attn_rows_gated(const void* q, const void* k_cache, const void* v_cache, const int* kv_len,
                           void* out, float* o_part, float* ml_part, int R, int heads, int kv_heads, int D,
                           int chunk, int max_splits, int target_splits, float scale, const void* qg,
                           int ldq, cudaStream_t s, int pdl);

// Ring + sliding window attention (DFlash drafters): keys at positions [max(0, *pos - window), *pos + R) in slot
// position & (ring - 1); row r sees positions >= *pos + r - window (the block itself bidirectionally).
// max_splits * chunk >= window + R.
int frt_hy_attn_ring(const void* q, const void* k_ring, const void* v_ring, const int* pos, void* out,
                     float* o_part, float* ml_part, int R, int heads, int kv_heads, int D, int window, int ring,
                     int chunk, int max_splits, int target_splits, float scale, cudaStream_t s, int pdl);
// target_splits > 0: keys per split sized on the device from the live key count (about target_splits splits per kv
// head, the grid's other blocks exit) and the key-group kernel; 0: fixed `chunk` and the one-group kernel.

// DFlash 2 drafter block operations (see dflash2.cu).
int frt_hy_df_conv(const void* x, int ldx, const void* coef, int ldc, int side_off, const void* base, void* out,
                   void* res, const void* norm_w, void* out_norm, int B, int H, int G, float eps, cudaStream_t s,
                   int pdl);
int frt_hy_df_qk(const void* qkv, int ldq, int k_off, int v_off, const void* q_norm, const void* k_norm, void* q_out,
                 void* k_ring, void* v_ring, const long long* pos0, long long* ring_pos, int R, int nh, int nkv, int D,
                 int ring, const float* inv_freq, float eps, cudaStream_t s, int pdl);
// vmap (optional): logit column -> token id when the logits cover a draft vocabulary (ascending token ids).
int frt_hy_df_topk(const float* logits, int rows, int V, int slices, float* pv, int* pi, const void* hid,
                   const void* pred_cb, const void* succ_cb, const long long* anchor, long long* drafts,
                   float* top_vals, int rank, float softcap, const int* vmap, int* ids32, cudaStream_t s,
                   int pdl);

// Acceptance of one greedy speculative cycle in one launch (see spec.cu): accepted count, emitted tokens, the
// output / counters / positions the drafter and host read next, stat = [n + 1, done, emitted].
int frt_hy_spec_accept(const int* argmax, const long long* drafts, const long long* stop, int nstop, long long* out,
                       long long out_len, long long* count, void* done, int* n_commit, long long* old_len,
                       int* kv_len, int* pos, long long* anchor, long long* anchor_pos, long long* stat, int B,
                       cudaStream_t s, int pdl);

#ifdef __cplusplus
}
#endif
