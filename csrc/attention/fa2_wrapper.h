#ifndef FLASHRT_ATTENTION_FA2_WRAPPER_H
#define FLASHRT_ATTENTION_FA2_WRAPPER_H

#include <cuda_runtime_api.h>

#if defined(_WIN32)
#if defined(FLASHRT_FA2_NATIVE_BUILD)
#define FLASHRT_FA2_NATIVE_API __declspec(dllexport)
#elif defined(FLASHRT_FA2_NATIVE_SHARED)
#define FLASHRT_FA2_NATIVE_API __declspec(dllimport)
#else
#define FLASHRT_FA2_NATIVE_API
#endif
#elif defined(__GNUC__) && defined(FLASHRT_FA2_NATIVE_BUILD)
#define FLASHRT_FA2_NATIVE_API __attribute__((visibility("default")))
#else
#define FLASHRT_FA2_NATIVE_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

FLASHRT_FA2_NATIVE_API void fvk_attention_fa2_fwd_fp16(
    const void* q_ptr, const void* k_ptr, const void* v_ptr,
    void* o_ptr, void* softmax_lse_ptr,
    void* softmax_lse_accum_ptr, void* o_accum_ptr,
    int batch, int seqlen_q, int seqlen_k,
    int num_heads_q, int num_heads_kv, int head_dim,
    int q_batch_stride, int q_row_stride, int q_head_stride,
    int k_batch_stride, int k_row_stride, int k_head_stride,
    int v_batch_stride, int v_row_stride, int v_head_stride,
    int o_batch_stride, int o_row_stride, int o_head_stride,
    float softmax_scale, int num_sms, cudaStream_t stream);

FLASHRT_FA2_NATIVE_API void fvk_attention_fa2_fwd_bf16(
    const void* q_ptr, const void* k_ptr, const void* v_ptr,
    void* o_ptr, void* softmax_lse_ptr,
    void* softmax_lse_accum_ptr, void* o_accum_ptr,
    int batch, int seqlen_q, int seqlen_k,
    int num_heads_q, int num_heads_kv, int head_dim,
    int q_batch_stride, int q_row_stride, int q_head_stride,
    int k_batch_stride, int k_row_stride, int k_head_stride,
    int v_batch_stride, int v_row_stride, int v_head_stride,
    int o_batch_stride, int o_row_stride, int o_head_stride,
    float softmax_scale, int num_sms, cudaStream_t stream);

FLASHRT_FA2_NATIVE_API void fvk_attention_fa2_fwd_bf16_window(
    const void* q_ptr, const void* k_ptr, const void* v_ptr,
    void* o_ptr, void* softmax_lse_ptr,
    void* softmax_lse_accum_ptr, void* o_accum_ptr,
    int batch, int seqlen_q, int seqlen_k,
    int num_heads_q, int num_heads_kv, int head_dim,
    int q_batch_stride, int q_row_stride, int q_head_stride,
    int k_batch_stride, int k_row_stride, int k_head_stride,
    int v_batch_stride, int v_row_stride, int v_head_stride,
    int o_batch_stride, int o_row_stride, int o_head_stride,
    float softmax_scale, int window_left, int window_right, int num_sms,
    cudaStream_t stream);

FLASHRT_FA2_NATIVE_API void fvk_attention_fa2_fwd_bf16_seqused(
    const void* q_ptr, const void* k_ptr, const void* v_ptr,
    void* o_ptr, void* softmax_lse_ptr, const void* seqused_k_ptr,
    int batch, int seqlen_q, int seqlen_k,
    int num_heads_q, int num_heads_kv, int head_dim,
    int q_batch_stride, int q_row_stride, int q_head_stride,
    int k_batch_stride, int k_row_stride, int k_head_stride,
    int v_batch_stride, int v_row_stride, int v_head_stride,
    int o_batch_stride, int o_row_stride, int o_head_stride,
    float softmax_scale, int num_sms, cudaStream_t stream);

// fp16 counterpart of fvk_attention_fa2_fwd_bf16_seqused: K/V length per
// batch entry from device memory (seqused_k[b]), one split.
FLASHRT_FA2_NATIVE_API void fvk_attention_fa2_fwd_fp16_seqused(
    const void* q_ptr, const void* k_ptr, const void* v_ptr,
    void* o_ptr, void* softmax_lse_ptr, const void* seqused_k_ptr,
    int batch, int seqlen_q, int seqlen_k,
    int num_heads_q, int num_heads_kv, int head_dim,
    int q_batch_stride, int q_row_stride, int q_head_stride,
    int k_batch_stride, int k_row_stride, int k_head_stride,
    int v_batch_stride, int v_row_stride, int v_head_stride,
    int o_batch_stride, int o_row_stride, int o_head_stride,
    float softmax_scale, int num_sms, cudaStream_t stream);

FLASHRT_FA2_NATIVE_API void fvk_attention_fa2_fwd_bf16_seqused_splitkv(
    const void* q_ptr, const void* k_ptr, const void* v_ptr,
    void* o_ptr, void* softmax_lse_ptr, const void* seqused_k_ptr,
    void* softmax_lse_accum_ptr, void* o_accum_ptr,
    int batch, int seqlen_q, int seqlen_k,
    int num_heads_q, int num_heads_kv, int head_dim,
    int q_batch_stride, int q_row_stride, int q_head_stride,
    int k_batch_stride, int k_row_stride, int k_head_stride,
    int v_batch_stride, int v_row_stride, int v_head_stride,
    int o_batch_stride, int o_row_stride, int o_head_stride,
    float softmax_scale, int num_sms, cudaStream_t stream);

// Short-query FA2 tile entry (bf16). head_dim in (0, 128]; seqused_k_ptr
// may be null. Dispatches to the narrow-query-tile traits rather than the
// vendored <128,64,4> default. See fa2_tile_inst/flash_fwd_smallq_bf16_sm80.cu.
FLASHRT_FA2_NATIVE_API void fvk_attention_fa2_fwd_bf16_tile(
    const void* q_ptr, const void* k_ptr, const void* v_ptr,
    void* o_ptr, void* softmax_lse_ptr, const void* seqused_k_ptr,
    int batch, int seqlen_q, int seqlen_k,
    int num_heads_q, int num_heads_kv, int head_dim,
    int q_batch_stride, int q_row_stride, int q_head_stride,
    int k_batch_stride, int k_row_stride, int k_head_stride,
    int v_batch_stride, int v_row_stride, int v_head_stride,
    int o_batch_stride, int o_row_stride, int o_head_stride,
    float softmax_scale, int num_sms, cudaStream_t stream);

// VLA-only smallq entry: same contract as fwd_bf16_tile, with the
// target-validated hd64 tile enabled. Other callers keep fwd_bf16_tile.
FLASHRT_FA2_NATIVE_API void fvk_attention_fa2_fwd_bf16_tile_vla(
    const void* q_ptr, const void* k_ptr, const void* v_ptr,
    void* o_ptr, void* softmax_lse_ptr, const void* seqused_k_ptr,
    int batch, int seqlen_q, int seqlen_k,
    int num_heads_q, int num_heads_kv, int head_dim,
    int q_batch_stride, int q_row_stride, int q_head_stride,
    int k_batch_stride, int k_row_stride, int k_head_stride,
    int v_batch_stride, int v_row_stride, int v_head_stride,
    int o_batch_stride, int o_row_stride, int o_head_stride,
    float softmax_scale, int num_sms, cudaStream_t stream);

// X-VLA tile entries are exported by the raw library for its Python adapter.
// PDL is explicit per call; existing FA2 entry signatures are unchanged.

// head_dim 64 tile <64,32,64,4> (head_dim must be exactly 64).
FLASHRT_FA2_NATIVE_API void fvk_attention_fa2_fwd_bf16_tile64m32(
    const void* q_ptr, const void* k_ptr, const void* v_ptr,
    void* o_ptr, void* softmax_lse_ptr, const void* seqused_k_ptr,
    int batch, int seqlen_q, int seqlen_k,
    int num_heads_q, int num_heads_kv, int head_dim,
    int q_batch_stride, int q_row_stride, int q_head_stride,
    int k_batch_stride, int k_row_stride, int k_head_stride,
    int v_batch_stride, int v_row_stride, int v_head_stride,
    int o_batch_stride, int o_row_stride, int o_head_stride,
    float softmax_scale, int num_sms, cudaStream_t stream, int enable_pdl);

// head_dim 64 tile <64,32,64,2>: 32 query rows on two warps (head_dim 64).
FLASHRT_FA2_NATIVE_API void fvk_attention_fa2_fwd_bf16_tile64m32w2(
    const void* q_ptr, const void* k_ptr, const void* v_ptr,
    void* o_ptr, void* softmax_lse_ptr, const void* seqused_k_ptr,
    int batch, int seqlen_q, int seqlen_k,
    int num_heads_q, int num_heads_kv, int head_dim,
    int q_batch_stride, int q_row_stride, int q_head_stride,
    int k_batch_stride, int k_row_stride, int k_head_stride,
    int v_batch_stride, int v_row_stride, int v_head_stride,
    int o_batch_stride, int o_row_stride, int o_head_stride,
    float softmax_scale, int num_sms, cudaStream_t stream, int enable_pdl);

// head_dim 64 tile <64,64,64,4> (head_dim must be exactly 64).
FLASHRT_FA2_NATIVE_API void fvk_attention_fa2_fwd_bf16_tile64(
    const void* q_ptr, const void* k_ptr, const void* v_ptr,
    void* o_ptr, void* softmax_lse_ptr, const void* seqused_k_ptr,
    int batch, int seqlen_q, int seqlen_k,
    int num_heads_q, int num_heads_kv, int head_dim,
    int q_batch_stride, int q_row_stride, int q_head_stride,
    int k_batch_stride, int k_row_stride, int k_head_stride,
    int v_batch_stride, int v_row_stride, int v_head_stride,
    int o_batch_stride, int o_row_stride, int o_head_stride,
    float softmax_scale, int num_sms, cudaStream_t stream, int enable_pdl);


// Target-validated smallq tile with the NVFP4 O epilogue: packed e2m1 +
// swizzled UE4M3 scales, head_dim 64, contiguous [batch*seqlen, heads*64] O.
FLASHRT_FA2_NATIVE_API void fvk_attention_fa2_fwd_bf16_tile_fp4out(
    const void* q_ptr, const void* k_ptr, const void* v_ptr,
    void* o_fp4_ptr, void* o_sf_ptr, void* softmax_lse_ptr,
    int batch, int seqlen_q, int seqlen_k,
    int num_heads_q, int num_heads_kv, int head_dim,
    int q_batch_stride, int q_row_stride, int q_head_stride,
    int k_batch_stride, int k_row_stride, int k_head_stride,
    int v_batch_stride, int v_row_stride, int v_head_stride,
    int o_batch_stride, int o_row_stride, int o_head_stride,
    float softmax_scale, cudaStream_t stream);

// head_dim 64 tile with a fused NVFP4 quantize of the O tile (head_dim must be 64;
// null o_packed/o_sfa falls back to fvk_attention_fa2_fwd_bf16_tile64).
FLASHRT_FA2_NATIVE_API void fvk_attention_fa2_fwd_bf16_tile64_qnvfp4(
    const void* q_ptr, const void* k_ptr, const void* v_ptr,
    void* o_ptr, void* softmax_lse_ptr, const void* seqused_k_ptr,
    void* o_packed_ptr, void* o_sfa_ptr,
    int o_packed_row_bytes, int o_sfa_n_col_blocks,
    int batch, int seqlen_q, int seqlen_k,
    int num_heads_q, int num_heads_kv, int head_dim,
    int q_batch_stride, int q_row_stride, int q_head_stride,
    int k_batch_stride, int k_row_stride, int k_head_stride,
    int v_batch_stride, int v_row_stride, int v_head_stride,
    int o_batch_stride, int o_row_stride, int o_head_stride,
    float softmax_scale, int num_sms, cudaStream_t stream, int enable_pdl);

// Batched variant: per-batch packed/SF operands are contiguous and the
// caller passes their byte strides. Zero strides = the entry above.
FLASHRT_FA2_NATIVE_API void fvk_attention_fa2_fwd_bf16_tile64_qnvfp4_batched(
    const void* q_ptr, const void* k_ptr, const void* v_ptr,
    void* o_ptr, void* softmax_lse_ptr, const void* seqused_k_ptr,
    void* o_packed_ptr, void* o_sfa_ptr,
    int o_packed_row_bytes, int o_sfa_n_col_blocks,
    int o_packed_batch_stride, int o_sfa_batch_stride,
    int batch, int seqlen_q, int seqlen_k,
    int num_heads_q, int num_heads_kv, int head_dim,
    int q_batch_stride, int q_row_stride, int q_head_stride,
    int k_batch_stride, int k_row_stride, int k_head_stride,
    int v_batch_stride, int v_row_stride, int v_head_stride,
    int o_batch_stride, int o_row_stride, int o_head_stride,
    float softmax_scale, int num_sms, cudaStream_t stream, int enable_pdl);

// Same with the two-warp 32-row tile.
FLASHRT_FA2_NATIVE_API void fvk_attention_fa2_fwd_bf16_tile64m32w2_qnvfp4(
    const void* q_ptr, const void* k_ptr, const void* v_ptr,
    void* o_ptr, void* softmax_lse_ptr, const void* seqused_k_ptr,
    void* o_packed_ptr, void* o_sfa_ptr,
    int o_packed_row_bytes, int o_sfa_n_col_blocks,
    int batch, int seqlen_q, int seqlen_k,
    int num_heads_q, int num_heads_kv, int head_dim,
    int q_batch_stride, int q_row_stride, int q_head_stride,
    int k_batch_stride, int k_row_stride, int k_head_stride,
    int v_batch_stride, int v_row_stride, int v_head_stride,
    int o_batch_stride, int o_row_stride, int o_head_stride,
    float softmax_scale, int num_sms, cudaStream_t stream, int enable_pdl);

FLASHRT_FA2_NATIVE_API void fvk_attention_fa2_fwd_bf16_causal(
    const void* q_ptr, const void* k_ptr, const void* v_ptr,
    void* o_ptr, void* softmax_lse_ptr,
    void* softmax_lse_accum_ptr, void* o_accum_ptr,
    int batch, int seqlen_q, int seqlen_k,
    int num_heads_q, int num_heads_kv, int head_dim,
    int q_batch_stride, int q_row_stride, int q_head_stride,
    int k_batch_stride, int k_row_stride, int k_head_stride,
    int v_batch_stride, int v_row_stride, int v_head_stride,
    int o_batch_stride, int o_row_stride, int o_head_stride,
    float softmax_scale, int num_sms, cudaStream_t stream);

// FlashRT local patch 4: siblings of fvk_attention_fa2_fwd_bf16{,_causal} that also
// write a static-FP8 (e4m3) copy of the attention output, so a consumer GEMM reads its
// quantized activation straight from the attention kernel instead of from a separate
// quantize pass. `o_fp8_scale_ptr` is the device scalar quantize_fp8_static would read;
// the FP8 values match that kernel bit for bit. Pass o_fp8_ptr = nullptr to get exactly
// the behaviour of the entry without the suffix. `o_bf16_skip != 0` additionally drops
// the bf16 store for callers whose only consumer is the FP8 copy.
FLASHRT_FA2_NATIVE_API void fvk_attention_fa2_fwd_bf16_fp8out(
    const void* q_ptr, const void* k_ptr, const void* v_ptr,
    void* o_ptr, void* softmax_lse_ptr,
    void* softmax_lse_accum_ptr, void* o_accum_ptr,
    int batch, int seqlen_q, int seqlen_k,
    int num_heads_q, int num_heads_kv, int head_dim,
    int q_batch_stride, int q_row_stride, int q_head_stride,
    int k_batch_stride, int k_row_stride, int k_head_stride,
    int v_batch_stride, int v_row_stride, int v_head_stride,
    int o_batch_stride, int o_row_stride, int o_head_stride,
    float softmax_scale, int num_sms, cudaStream_t stream,
    void* o_fp8_ptr, const void* o_fp8_scale_ptr,
    int o_fp8_batch_stride, int o_fp8_row_stride, int o_fp8_head_stride,
    int o_bf16_skip);

FLASHRT_FA2_NATIVE_API void fvk_attention_fa2_fwd_bf16_causal_fp8out(
    const void* q_ptr, const void* k_ptr, const void* v_ptr,
    void* o_ptr, void* softmax_lse_ptr,
    void* softmax_lse_accum_ptr, void* o_accum_ptr,
    int batch, int seqlen_q, int seqlen_k,
    int num_heads_q, int num_heads_kv, int head_dim,
    int q_batch_stride, int q_row_stride, int q_head_stride,
    int k_batch_stride, int k_row_stride, int k_head_stride,
    int v_batch_stride, int v_row_stride, int v_head_stride,
    int o_batch_stride, int o_row_stride, int o_head_stride,
    float softmax_scale, int num_sms, cudaStream_t stream,
    void* o_fp8_ptr, const void* o_fp8_scale_ptr,
    int o_fp8_batch_stride, int o_fp8_row_stride, int o_fp8_head_stride,
    int o_bf16_skip);

#ifdef FLASHRT_FA2_FP16_CAUSAL
FLASHRT_FA2_NATIVE_API void fvk_attention_fa2_fwd_fp16_causal(
    const void* q_ptr, const void* k_ptr, const void* v_ptr,
    void* o_ptr, void* softmax_lse_ptr,
    void* softmax_lse_accum_ptr, void* o_accum_ptr,
    int batch, int seqlen_q, int seqlen_k,
    int num_heads_q, int num_heads_kv, int head_dim,
    int q_batch_stride, int q_row_stride, int q_head_stride,
    int k_batch_stride, int k_row_stride, int k_head_stride,
    int v_batch_stride, int v_row_stride, int v_head_stride,
    int o_batch_stride, int o_row_stride, int o_head_stride,
    float softmax_scale, int num_sms, cudaStream_t stream);
#endif

// True only when the opt-in BF16 head-dim-64 X-VLA tile profile is compiled.
FLASHRT_FA2_NATIVE_API int fvk_attention_fa2_has_xvla_tile64();

// LaWAM-only tile selection; legacy entries keep the upstream dispatch.
FLASHRT_FA2_NATIVE_API void fvk_attention_fa2_lawam_fwd_bf16_fp8out(
    const void* q_ptr, const void* k_ptr, const void* v_ptr,
    void* o_ptr, void* softmax_lse_ptr,
    void* softmax_lse_accum_ptr, void* o_accum_ptr,
    int batch, int seqlen_q, int seqlen_k,
    int num_heads_q, int num_heads_kv, int head_dim,
    int q_batch_stride, int q_row_stride, int q_head_stride,
    int k_batch_stride, int k_row_stride, int k_head_stride,
    int v_batch_stride, int v_row_stride, int v_head_stride,
    int o_batch_stride, int o_row_stride, int o_head_stride,
    float softmax_scale, int num_sms, cudaStream_t stream,
    void* o_fp8_ptr, const void* o_fp8_scale_ptr,
    int o_fp8_batch_stride, int o_fp8_row_stride, int o_fp8_head_stride,
    int o_bf16_skip);
FLASHRT_FA2_NATIVE_API void fvk_attention_fa2_lawam_fwd_fp16(
    const void* q_ptr, const void* k_ptr, const void* v_ptr,
    void* o_ptr, void* softmax_lse_ptr,
    void* softmax_lse_accum_ptr, void* o_accum_ptr,
    int batch, int seqlen_q, int seqlen_k,
    int num_heads_q, int num_heads_kv, int head_dim,
    int q_batch_stride, int q_row_stride, int q_head_stride,
    int k_batch_stride, int k_row_stride, int k_head_stride,
    int v_batch_stride, int v_row_stride, int v_head_stride,
    int o_batch_stride, int o_row_stride, int o_head_stride,
    float softmax_scale, int num_sms, cudaStream_t stream);
FLASHRT_FA2_NATIVE_API void fvk_attention_fa2_lawam_fwd_bf16(
    const void* q_ptr, const void* k_ptr, const void* v_ptr,
    void* o_ptr, void* softmax_lse_ptr,
    void* softmax_lse_accum_ptr, void* o_accum_ptr,
    int batch, int seqlen_q, int seqlen_k,
    int num_heads_q, int num_heads_kv, int head_dim,
    int q_batch_stride, int q_row_stride, int q_head_stride,
    int k_batch_stride, int k_row_stride, int k_head_stride,
    int v_batch_stride, int v_row_stride, int v_head_stride,
    int o_batch_stride, int o_row_stride, int o_head_stride,
    float softmax_scale, int num_sms, cudaStream_t stream);
FLASHRT_FA2_NATIVE_API void fvk_attention_fa2_lawam_fwd_bf16_causal(
    const void* q_ptr, const void* k_ptr, const void* v_ptr,
    void* o_ptr, void* softmax_lse_ptr,
    void* softmax_lse_accum_ptr, void* o_accum_ptr,
    int batch, int seqlen_q, int seqlen_k,
    int num_heads_q, int num_heads_kv, int head_dim,
    int q_batch_stride, int q_row_stride, int q_head_stride,
    int k_batch_stride, int k_row_stride, int k_head_stride,
    int v_batch_stride, int v_row_stride, int v_head_stride,
    int o_batch_stride, int o_row_stride, int o_head_stride,
    float softmax_scale, int num_sms, cudaStream_t stream);
FLASHRT_FA2_NATIVE_API void fvk_attention_fa2_lawam_fwd_fp16_causal(
    const void* q_ptr, const void* k_ptr, const void* v_ptr,
    void* o_ptr, void* softmax_lse_ptr,
    void* softmax_lse_accum_ptr, void* o_accum_ptr,
    int batch, int seqlen_q, int seqlen_k,
    int num_heads_q, int num_heads_kv, int head_dim,
    int q_batch_stride, int q_row_stride, int q_head_stride,
    int k_batch_stride, int k_row_stride, int k_head_stride,
    int v_batch_stride, int v_row_stride, int v_head_stride,
    int o_batch_stride, int o_row_stride, int o_head_stride,
    float softmax_scale, int num_sms, cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif  // FLASHRT_ATTENTION_FA2_WRAPPER_H
