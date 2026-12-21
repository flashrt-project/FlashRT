// SPDX-License-Identifier: Apache-2.0
//
// C ABI of libflashrt_hybrid_sm120: kernels of hybrid decoders (gated DeltaNet + gated attention, Qwen3.5
// family) and of the DFlash 2 drafter on SM120. Every entry takes device pointers and a stream and returns 0 on
// success; nothing allocates except frt_hy_lt_gemm (cuBLASLt handle, workspace) on its first call.
#pragma once

#include <cuda_runtime_api.h>
#include <stdbool.h>
#include <stdint.h>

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
// R <= 4 rows: frt_hy_rmsnorm_strided of x (the residual stream; norm_w, eps, offset as there) + frt_hy_rows_gemm,
// one kernel (each block normalizes the rows for itself; same values)
int frt_hy_rows_gemm_norm(const frt_hy_rows_gemm_args* a, const void* norm_w, float eps, float offset,
                          cudaStream_t stream);
// Decode-size gate|up -> MLP activation (rows_gu.cu): w = NVFP4 [2I][K/2] (gate rows, then up rows), units_sf its
// frt_hy_repack_fp4 scales; act[r][c] = bf16(bf16(bf16(silu(g)) * u) * pqs[c]) (pqs null: no last product) with g, u
// the rows GEMM's BF16 outputs (segment scales scale_gate / scale_up). R <= 16, K / 256 <= 16.
int frt_hy_rows_gu(const void* w, const void* units_sf, const void* x, int ldx, int R, int I, int K, float scale_gate,
                   float scale_up, const void* pqs, void* act, int lda, cudaStream_t s, int pdl);

// Rows FP4 GEMM (rows_fp4.cu): W4A4 for R <= 16 on the FP4 tensor cores. Weights as units (frt_hy_repack_fp4 of a
// checkpoint NVFP4 weight [N, K/2] with linear E4M3 scales [N, K/16]); activations per row from
// frt_hy_quant_rows_fp4 (E2M1 [R][K/2], E4M3 per 16 [R][K/16], FP32 per row).
typedef struct {
  const void* units;
  const void* units_sf;
  const void* xq;
  const void* xsf;
  const float* xgs;
  int R, N, K;
  void* y;
  int ldy;
  int epilogue;
  int seg_end[4];
  float seg_scale[4];
  int pdl;
  const void* row_scale;
} frt_hy_rows_fp4_args;
// 9..16-row W4A4 operands with the op before them: frt_hy_rmsnorm_strided (also written to xn) +
// quant_rows_fp4_static, and frt_hy_silu_mul_scaled + quant_rows_fp4_static (the activation is not written), same
// values
int frt_hy_norm_quant_rows_fp4_static(const void* x, int ldx, int R, int K, const void* norm_w, float eps, float offset,
                                      void* xn, int ldn, const float* gs, void* xq, void* xsf, float* xgs,
                                      cudaStream_t s, int pdl);
int frt_hy_silu_quant_rows_fp4_static(const void* gu, int ldg, const void* pqs, int R, int I, const float* gs, void* xq,
                                      void* xsf, float* xgs, cudaStream_t s, int pdl);
int frt_hy_rows_fp4(const frt_hy_rows_fp4_args* a, cudaStream_t s);
int frt_hy_quant_rows_fp4(const void* x, int ldx, int R, int K, void* xq, void* xsf, float* xgs, cudaStream_t s,
                          int pdl);
// as frt_hy_quant_rows_fp4 with a calibrated global (device scalar gs: a checkpoint's input_scale) for every row
int frt_hy_quant_rows_fp4_static(const void* x, int ldx, int R, int K, const float* gs, void* xq, void* xsf, float* xgs,
                                 cudaStream_t s, int pdl);
int frt_hy_repack_fp4(const void* w, const void* sf, void* units, void* units_sf, int N, int K, cudaStream_t s);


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
  const void* bias;      // optional BF16 [N], added in the epilogue after alpha (BF16 output only)
  void* ws;              // optional workspace (else the library's): GEMMs that may run concurrently on different
  long long ws_bytes;    //   streams need their own (split-K reductions keep state in it)
  const float* alpha_vec;  // non-null: per output column multiplier [N] (device) instead of alpha (per-row weight
                           // scales in the epilogue: BF16 y = bf16(alpha_vec[n] * acc (+ y)))
  int gelu;                // with bias: y = gelu_tanh(alpha * acc + bias) (cuBLASLt GELU_BIAS)
  int split_k;             // 1: narrow outputs over many rows (N <= 4096, K >= 4096, M >= 256) take the heuristic's
                           // first split-K algorithm (deterministic reduction); 0: its first algorithm
                           // 2: the same shapes take the heuristic's second result (Thor: no split-K
                           // algorithm offered; the second is the faster narrow-tile kernel there)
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
// NVFP4 activations with a calibrated global scale (device scalar gscale, e.g. a checkpoint's input_scale; W4A4 as
// exported): E4M3 per 16 relative to it; alpha[i] = gscale * seg_scale[i]
int frt_hy_lt_quant_static(const void* x, int ldx, int M, int K, const float* gscale, void* xq, void* xsf,
                           float* xscale, const float* seg_scale, float* alpha, cudaStream_t s, int pdl);
// RMSNorm of h [M, H] (weight offset + w) straight into the operand of the next frt_hy_lt_gemm: format FRT_HY_FP8
// (MXFP8) or FRT_HY_NVFP4 (static global scale *gscale); writes xscale / alpha as frt_hy_lt_quant(_static). With
// acc / rs (add_mode 1: FMUL + FADD, 2: FMA): first h = bf16(acc * rs + h) (frt_hy_rowscale_out mode 1), h updated.
// Bitwise the unfused chain.
int frt_hy_norm_quant(int format, const float* acc, const float* rs, int add_mode, void* h, int ldh, const void* w,
                      float eps, float offset, int M, int H, const float* gscale, void* xq, void* xsf, float* xscale,
                      const float* seg_scale, float* alpha, cudaStream_t s, int pdl);
// frt_hy_layernorm_res (optionally x += res first, x updated) straight into the MXFP8 operand of the next GEMM (xq
// [M][H], tiled UE8M0 scales, rows padded to 128): the values of frt_hy_layernorm_res then frt_hy_quant_mx8.
int frt_hy_layernorm_mx8(void* x, int ldx, const void* res, int ldr, const void* w, const void* b, int M, int H,
                         float eps, void* xq, void* xsf, cudaStream_t s, int pdl);
// frt_hy_rope2d_qk, block per row (32-bit indexing, two columns per thread; D % 4 == 0): the same values.
int frt_hy_rope2d_qk_rows(void* qkv, int N, int heads, int D, const float* cos_t, const float* sin_t, cudaStream_t s,
                          int pdl);
// Causal attention of the last R of T cached keys (prefill), head_dim 256, heads == 4 * kv_heads: q [R][ldq] (head h at
// h * 256), k / v [T][kv_heads][256], out [R][ldo] (attn_prefill.cu). splits 0: automatic (stream-K over the SMs once a
// cached prefix of >= R / 2 keys exists, else one block per tile and key chunk); > 0: stream-K with that many blocks.
// Scratch: o_part >= 2 * SMs * 64 * 256 and ml_part >= 2 * SMs * 64 * 2 FP32, counters >= ceil(R / 16) * kv_heads ints
// zero-initialized once (the kernels leave them zero). Partials are merged in a fixed order (deterministic).
int frt_hy_attn_prefill(const void* q, int ldq, const void* k, const void* v, void* out, int ldo, float* o_part,
                        float* ml_part, int* counters, int R, int T, int heads, int kv_heads, int D, int splits,
                        float scale, cudaStream_t s, int pdl);
// Vision-tower attention, 16 heads of 72, non-causal per image (vit_attn72.cu): qkv [images * L][ld] (Q | K | V, 1152
// each), out [images * L][ldo]; stream-K over the SMs (blocks 0: two per SM), FP16 P.V per 64-key tile. Scratch: o_part
// >= 2 * 2 * SMs * 64 * 72 and ml_part >= 2 * 2 * SMs * 64 * 2 FP32 (two slots per block), counters >= images * 16 *
// ceil(L / 64) ints zeroed once (the kernel leaves them zero).
int frt_hy_vit_attn72(const void* qkv, int ld, void* out, int ldo, int images, int L, float scale, float* o_part,
                      float* ml_part, int* counters, int blocks, cudaStream_t s, int pdl);
// frt_hy_attn_rows merge: calls with at least `from` splits take the wide merge (default 128; 0 = never)
void frt_hy_set_combine_wide(int from);
void frt_hy_set_attn_dec(int on);
void frt_hy_set_gu_persist(int per_sm);
void frt_hy_set_attn_ns(int ns);
void frt_hy_set_rows_xp(int on);
// top-k temperature sampling of one score row + the progressive repeat guard (topk_sample.cu)
int frt_hy_topk_sample_guard(const float* scores, int N, int k, const float* temp, const float* q1, const float* q2,
                             const int64_t* ids, int64_t* tokens, const int64_t* prev, const int64_t* repeat_slot,
                             bool* triggered, int slot, int* next_id, cudaStream_t s, int pdl);
// text tokens of a verify block at a temperature (text_sample.cu): per row the masked top-k of bf16(scores), then the
// draft kept with the target's probability or a draw without it; cfg = [top_k, keep id], T and u on the device
int frt_hy_text_sample_max_k(void);
long long frt_hy_text_sample_scratch(int R, int V);
int frt_hy_text_sample(const float* logits, int ld, int R, int V, int limit, const int* cfg, const float* temp,
                       const long long* drafts, int n_drafts, const float* u, float* cand_v, int* cand_i,
                       long long* out, cudaStream_t s, int pdl);
// greedy route token over route scores + the repeat guard of slot 0 (temperature 0)
int frt_hy_route_guard(const float* scores, int n_route, const int64_t* route_ids, int n_action, const int64_t* ids,
                       int64_t action0, const int64_t* prev, const int64_t* repeat_slot, bool* triggered,
                       int64_t* route_tok, int64_t* tokens, cudaStream_t s, int pdl);
// Certified argmax of a BF16 LM head (cert_head.cu): am[r] = argmax over ids {0..n_text-1, extra_id} of
// bf16(rows_gemm(head) . x_r) (ties to the lowest id, -0 == +0) for R <= 16 rows, exact, while reading an int8 copy
// of the allowed rows plus the BF16 rows of the candidates the copy's error bound cannot exclude.
typedef struct {
  const void* q;     // int8 [ncp][K]: rows 0..n_text-1 = ids, row n_text = extra_id, rows nc.. zero
  const void* cst;   // float [ncp][4]: scale, |w - scale q| + 2^-10 |w|, |scale q|, 0 (rounded up)
  const void* w;     // the BF16 head [V][K] (frt_hy_rows_gemm's weight)
  float scale;       // its segment scale
  int K, nc, ncp, n_text, extra_id;  // nc = n_text + 1; ncp: multiple of 64
  void* x16;         // scratch fp16 [16][K]
  void* nrm;         // scratch float [48]
  void* ub;          // scratch fp16 [16][ncp]
  void* list;        // scratch int [ncp]
  void* state;       // int [frt_hy_cert_state_ints()]: zero except the first 32 = 0x007FFFFF; left so by each call
  int exact_blocks;
  // optional int4 first stage (q4 null: one int8 stage): nibbles q + 8 [ncp][K/2] (a lane's 32 bytes of a 256-element
  // chunk: words of 8 elements, bits e0 0, e2 4, e4 8, e6 12, e1 16, e3 20, e5 24, e7 28), FP16 block scales of 16
  // elements with 8 significant bits [ncp][K/16], cst4 [ncp][4] (1, |w - w4| + 2^-10 |w|, |w4|, 0); the int8 stage
  // then bounds only the rows the int4 stage keeps
  const void* q4;
  const void* s4;
  const void* cst4;
  void* ub2;         // scratch fp16 [16][ncp]
  void* list2;       // scratch int [ncp]
} frt_hy_cert_head;
int frt_hy_cert_state_ints(void);
int frt_hy_cert_argmax(const frt_hy_cert_head* h, const void* x, int ldx, int R, int64_t* am, cudaStream_t s, int pdl);
// MXFP8 operand (E4M3, UE8M0 per 32, tiled scales, rows padded to 128) of BF16 rows [M, K]: frt_hy_lt_quant's FP8
// values, a warp per row.
int frt_hy_quant_mx8(const void* x, int ldx, int M, int K, void* xq, void* xsf, cudaStream_t s, int pdl);
// MLP activation bf16(silu(g) * u * pqs) (gu = [g | u], I columns each, as frt_hy_silu_mul_scaled) quantized straight
// to the static-scale NVFP4 operand of frt_hy_lt_gemm (as frt_hy_lt_quant_static of that activation).
int frt_hy_silu_mul_quant_static(const void* gu, int ldg, const void* pqs, int M, int I, const float* gscale, void* xq,
                                 void* xsf, float* xscale, const float* seg_scale, float* alpha, cudaStream_t s,
                                 int pdl);
// y[m, n] = bf16(y[m, n] * rs[n]) in place: per-row weight scales after a BF16-output frt_hy_lt_gemm (alpha 1).
int frt_hy_rowscale_bf16(void* y, int ldy, int M, int N, const float* rs, cudaStream_t s, int pdl);
// y[m, n] = acc[m, n] * rs[n]: per-row weight scales after an FP32-output frt_hy_lt_gemm.
// mode 0: BF16 y; 1: BF16 y += (one rounding); 2: FP32 y.
int frt_hy_rowscale_out(const float* acc, int M, int N, const float* rs, void* y, int ldy, int mode, cudaStream_t s,
                        int pdl);


int frt_hy_embed(const int* ids, const void* table, void* out, int ldo, int R, int H, cudaStream_t s, int pdl);
// frt_hy_embed with a device copy of some rows: map [vocab] -> slot in cache [n, H] or -1 (row from table); rows
// whose id is skip_id are left untouched (skip_id -1: none)
int frt_hy_embed_cached(const int* ids, const int* map, const void* cache, const void* table, void* out, int ldo, int R,
                        int H, int skip_id, cudaStream_t s, int pdl);
// frt_hy_embed leaving rows whose id is skip_id untouched (placeholders another producer fills)
int frt_hy_embed_skip(const int* ids, const void* table, void* out, int ldo, int R, int H, int skip_id, cudaStream_t s,
                      int pdl);
// n_words (<= 4096) 64-bit words from device memory to pinned host memory (its UVA pointer) with plain stores
int frt_hy_put_host(const void* src, void* host_dst, int n_words, cudaStream_t s, int pdl);
int frt_hy_rmsnorm(const void* x, int ldx, const void* w, void* out, int ldo, int R, int H, float eps, float offset,
                   cudaStream_t s, int pdl);
// frt_hy_rmsnorm with a block of 256 threads per row, thread t summing columns t, t + 256, .. (any width; the order
// of the kernels that apply the norm inside another: frt_hy_rows_gemm_norm, frt_hy_rows_gu_norm, frt_hy_norm_quant,
// frt_hy_norm_quant_rows_fp4_static). frt_hy_rmsnorm takes a thread per 8 columns where the width allows.
int frt_hy_rmsnorm_strided(const void* x, int ldx, const void* w, void* out, int ldo, int R, int H, float eps,
                           float offset, cudaStream_t s, int pdl);
int frt_hy_silu_mul(const void* gu, int ldg, void* out, int ldo, int R, int I, cudaStream_t s, int pdl);
// silu_mul, then times scale[c] (BF16 [I]; AWQ pre_quant_scale of the down projection), each product rounded
int frt_hy_silu_mul_scaled(const void* gu, int ldg, const void* scale, void* out, int ldo, int R, int I,
                           cudaStream_t s, int pdl);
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
// One committed row (decode): frt_hy_gdn_conv R = 1, COMMIT in one kernel (each thread advances the conv state of
// the channels it read).
int frt_hy_gdn_conv1(const void* x, int ldx, const void* w, void* state, float* qk, void* v_out, int ldv, int C, int kh,
                     cudaStream_t s, int pdl);
// The same conv for long runs (warp per 8 consecutive rows, sliding window; bitwise frt_hy_gdn_conv): COMMIT / PEEK;
// qk_bf16: q / k written as BF16 (rounded from the same FP32 values) for consumers that load them as BF16.
int frt_hy_gdn_conv_run(const void* x, int ldx, const void* w, void* state, void* qk, int qk_bf16, void* v_out, int ldv,
                        int R, int C, int kh, int mode, cudaStream_t s, int pdl);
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

// Chunked DeltaNet in three kernels (gdn_wy.cu: parallel prep w / u, sequential state scan, parallel output), BF16
// tensor cores; ws: frt_hy_gdn_wy_ws_bytes(R, vh) bytes.
// q / k in BF16 [R][2 kh][128] (frt_hy_gdn_conv_run with qk_bf16).
size_t frt_hy_gdn_wy_ws_bytes(int R, int vh);
int frt_hy_gdn_recur_wy16(const void* qk16, const void* v, int ldv, const void* ab, int lda, int ab_lo,
                          const float* neg_exp_a, const float* dt_bias, float* state, void* out, int R, int kh, int vh,
                          void* ws, cudaStream_t s, int pdl);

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

// As frt_hy_attn_ring with the block causal: row r sees positions [*pos + r - window, *pos + r].
int frt_hy_attn_ring_causal(const void* q, const void* k_ring, const void* v_ring, const int* pos, void* out,
                            float* o_part, float* ml_part, int R, int heads, int kv_heads, int D, int window, int ring,
                            int chunk, int max_splits, int target_splits, float scale, cudaStream_t s, int pdl);

// ViT row ops (vit_ops.cu). LayerNorm of rows of H (<= 2048) with weight and bias; res non-null: x <- bf16(x + res)
// and the norm of the unrounded sum. rope2d_qk: in place on q and k of qkv [N][3][heads][D], cos / sin FP32 [N][D/2].
int frt_hy_layernorm_res(void* x, int ldx, const void* res, int ldr, const void* w, const void* b, void* y, int ldy,
                         int R, int H, float eps, cudaStream_t s, int pdl);
int frt_hy_rope2d_qk(void* qkv, int N, int heads, int D, const float* cos_t, const float* sin_t, cudaStream_t s,
                     int pdl);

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
// DFlash 2 verify round bookkeeping (Ora stops): the round program's integer steps as kernels
int frt_hy_df_round_prep(long long* drafts, const long long* anchor, int* ids, int n, long long im_end, long long nl,
                         cudaStream_t s, int pdl);
int frt_hy_df_round_accept(const long long* am, const long long* drafts, int B, long long im_end, long long done,
                           int* n_commit, long long* stat, long long* anchor, const int* kv_len, long long* old_len,
                           cudaStream_t s, int pdl);
int frt_hy_df_round_advance(int* kv_len, int* pos, const int* n_commit, long long* anchor_pos, cudaStream_t s,
                            int pdl);
// frt_hy_df_topk, same drafts in fewer serial steps (warp-per-slice top-k, per-step score tables, walk)
int frt_hy_df_topk_v2(const float* logits, int rows, int V, int slices, float* pv, int* pi, const void* hid,
                      const void* pred_cb, const void* succ_cb, const long long* anchor, long long* drafts,
                      float* top_vals, int rank, float softcap, const int* vmap, int* ids32, void* scratch,
                      cudaStream_t s, int pdl);  // scratch: float [16 * 16 * 16] + int [16 * 16] + int counter (zero,
                                                 // left zero)

// Acceptance of one greedy speculative cycle in one launch (see spec.cu): accepted count, emitted tokens, the
// output / counters / positions the drafter and host read next, stat = [n + 1, done, emitted].
int frt_hy_spec_accept(const int* argmax, const long long* drafts, const long long* stop, int nstop, long long* out,
                       long long out_len, long long* count, void* done, int* n_commit, long long* old_len,
                       int* kv_len, int* pos, long long* anchor, long long* anchor_pos, long long* stat, int B,
                       cudaStream_t s, int pdl);

#ifdef __cplusplus
}
#endif
