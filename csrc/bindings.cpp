// ================================================================
// FlashRT — pybind11 bindings
// Exposes GemmRunner + all CUDA kernels to Python
// ================================================================

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#ifdef FLASHRT_ENABLE_LINGBOT_VA_SM89
#include "kernels/wan_adaln.cuh"
#endif  // FLASHRT_ENABLE_LINGBOT_VA_SM89
#ifdef FLASHRT_PI05_STRICT_VISUAL_SM87
#include "kernels/bias_epilogue_bf16.cuh"
#include "kernels/pi05/pi05_projector_norm_int8.cuh"
#endif
#include "context.h"
#include "gemm/gemm_runner.h"
#include "gemm/fp8_block128_gemm.cuh"
// Process-wide kernel policy and PDL helpers are exposed on every
// architecture; the bindings below are unconditional.
#include "kernels/kernel_policy.h"
#include "kernels/pdl_launch.cuh"
#ifdef ENABLE_CUTLASS_SM120_BLOCK_FP8
#include "gemm/cutlass_sm120_block128_fp8_gemm.cuh"
#include "gemm/fp8_smallM_handtuned_sm120.cuh"
#include "gemm/fp8_smallM_handtuned_splitk_sm120.cuh"
#include "gemm/cutlass_sm120_block128_fp8_gemm_bias_sm120.cuh"
#include "gemm/fp8_smallM_splitk_block128_sm120.cuh"
#include "gemm/fp8_smallM_handtuned_ldmatrix_sm120.cuh"
#endif
#ifdef ENABLE_DECODE_GEMV_M1
#include "gemm/fp8_gemv_m1_sm120.cuh"
#include "gemm/bf16_gemv_m1_sm120.cuh"
#endif
#ifdef ENABLE_CUTLASS_SM120_NVFP4_W4A16
#include "gemm/fp4/cutlass_nvfp4_w4a16_gemm_sm120.cuh"
#include "gemm/fp4/cutlass_nvfp4_gemm_bias_gelu_bf16out_sm120.cuh"
#include "gemm/fp4/cutlass_nvfp4_gemm_bias_gelu_fp4out_sm120.cuh"
#include "gemm/fp4/cutlass_nvfp4_gemm_bias_gelu_fp4out_k128_sm120.cuh"
#include "gemm/fp4/cutlass_nvfp4_dual_gemm_silu_fp4out_sm120.cuh"
#include "gemm/fp4/cutlass_nvfp4_gemm_dn_streamk_bias_sm120.cuh"
#include "kernels/xvla_fp4_gemm_sm120.cuh"
#ifdef FLASHRT_HAVE_SM120_NVFP4_DEV
#include "gemm/fp4/cutlass_nvfp4_w4a16_tilesweep_sm120.cuh"
#include "gemm/fp4/normfold/cutlass_nvfp4_normfold_probe_sm120.cuh"
#endif
#endif
#ifdef ENABLE_CUTLASS_SM100_NVFP4_W4A16
#include "gemm/fp4/cutlass_nvfp4_w4a16_gemm_sm100.cuh"
#endif
#ifdef FLASHRT_HAVE_QWEN35MOE_GROUPED_SM100
#include "gemm/fp4/cutlass_nvfp4_moe_grouped_sm100.cuh"
#endif
#ifdef ENABLE_ACTION_FFN_MEGAKERNEL_V6T
#include "kernels/megakernel/action_ffn_megakernel_v6t_sm120.cuh"
#endif
#ifdef ENABLE_UND_FFN_MEGAKERNEL_V5T
#include "kernels/megakernel/und_ffn_megakernel_v5t_sm120.cuh"
#include "kernels/megakernel/und_ffn_megakernel_v5split_stage3_sm120.cuh"
#endif
#ifdef ENABLE_TINYFP8_KERNELS
#include "kernels/megakernel/tinyfp8_kernels_sm120.cuh"
#endif
#ifdef ENABLE_QWEN36_FLASHINFER_XQA
#include "kernels/qwen36_flashinfer_xqa.cuh"
#endif
#ifdef ENABLE_PI05_NVFP4
#include "kernels/pi05/pi05_geglu_nvfp4_quant.cuh"
#endif
#ifdef ENABLE_PI05_SDE
#include "kernels/pi05/pi05_sde_step.cuh"
#endif
#ifdef FLASHRT_PI05_DECODER_SKINNY_SM120
#include "kernels/pi05/pi05_decoder_skinny_fp8_sm120.cuh"
#endif
#ifdef FLASHRT_PI05_DECODER_FP4_SM120
#include "kernels/pi05/pi05_decoder_skinny_fp4_sm120.cuh"
#endif
#ifdef FLASHRT_PI05_MEGA_SM120
#include "kernels/pi05/pi05_mega_decoder_sm120.cuh"
#endif
#ifdef FLASHRT_PI05_DECODER_FUSED_BF16
#include "kernels/pi05/pi05_decoder_fused_bf16.cuh"
#include "kernels/pi05/pi05_iso_batch.cuh"
#endif
#ifdef FLASHRT_PI05_SM90
#include "kernels/pi05/pi05_decoder_attn_cluster_bf16.cuh"
#endif
#ifdef FLASHRT_SHARED_ARITH
#include "kernels/shared_arith/shared_arith.cuh"
#endif
#ifdef FLASHRT_PERIODIC_STYLE_NORMS
#include "kernels/ada_norm_periodic_style.cuh"
#endif
#ifdef FLASHRT_PI05_DECODER_SKINNY_WIDE_SM120
#include "kernels/pi05/pi05_decoder_skinny_wide_sm120.cuh"
#endif
#ifdef FLASHRT_NVFP4_SKINNY_SM120
#include "gemm/fp4/nvfp4_skinny_gemm_sm120.cuh"
#include "gemm/fp4/nvfp4_skinny_consumers_sm120.cuh"
#include "gemm/fp4/nvfp4_skinny_attention_sm120.cuh"
#include "gemm/fp4/nvfp4_skinny_attention_batched_sm120.cuh"
#include "gemm/fp4/cutlass_nvfp4_gemm_bias_res_sm120.cuh"
#include "gemm/fp4/cutlass_nvfp4_gemm_bias_res_k128_sm120.cuh"
#include "gemm/fp4/cutlass_nvfp4_gemm_bias_gelu_fp8out_k128_sm120.cuh"
#include "gemm/fp4/cutlass_nvfp4_gemm_glu_fp4out_sm120.cuh"
#include "kernels/vla_preprocess.cuh"
#include "kernels/nvfp4_prefill_sm120.cuh"
#include "kernels/fp8_prefill_fp16.cuh"
#include "kernels/fused_qkv_attention.cuh"
#elif defined(FLASHRT_FP8_PREFILL)
#include "kernels/fp8_prefill_fp16.cuh"
#endif
#if defined(FLASHRT_HAVE_GROOT_N17_FUSED) || defined(FLASHRT_HAVE_PI05_FUSED_NVFP4) || defined(FLASHRT_HAVE_PI05_THOR_LITE)
#define FLASHRT_HAVE_FUSED_PIPELINE
#include "kernels/fused_sm120/fused_registry.h"
#include "runtime/graph_host_call.h"
#include <memory>
#endif
#ifdef FLASHRT_HAVE_FUSED_SM89
#include "kernels/fused_sm89_registry.h"
#endif
#if defined(ENABLE_CUTLASS_SM120_NVFP4_W4A16) || defined(ENABLE_CUTLASS_SM100_NVFP4_W4A16)
#include "quantize/nvfp4_sf_reshape_sm120.cuh"
#endif
#ifdef ENABLE_FP8_CONV3D_V17
extern "C" int fp8_conv3d_v17_ndhwc_bf16out(
    const void* cache_x_fp8, const void* new_x_fp8,
    const void* w_fp8, void* y_bf16,
    const void* bias_bf16,
    int N, int T_cache, int T_new, int H, int W, int Ci, int Co,
    float alpha, cudaStream_t stream);
extern "C" int fp8_conv3d_v17_anyco_ndhwc_bf16out(
    const void* cache_x_fp8, const void* new_x_fp8,
    const void* w_fp8, void* y_bf16,
    const void* bias_bf16,
    int N, int T_cache, int T_new, int H, int W, int Ci, int Co,
    float alpha, cudaStream_t stream);
#endif
#ifdef ENABLE_FP8_CONV3D_V18
extern "C" int fp8_conv3d_v18_ncdhw_res_bf16out(
    const void* cache_x_fp8, const void* new_x_fp8,
    const void* w_fp8, void* y_bf16,
    const void* bias_bf16, const void* residual_bf16,
    int N, int T_cache, int T_new, int H, int W, int Ci, int Co,
    float alpha, cudaStream_t stream);
#endif
#ifdef ENABLE_BF16_CONV3D_V0
extern "C" int bf16_conv3d_v0_ndhwc_bf16out(
    const void* cache_x_bf16, const void* new_x_bf16,
    const void* w_bf16, void* y_bf16,
    const void* bias_bf16,
    int N, int T_cache, int T_new, int H, int W, int Ci, int Co,
    float alpha, cudaStream_t stream);
#endif
#ifdef ENABLE_FP8_CONV2D_3X3_V1
extern "C" int fp8_conv2d_3x3_v1_nhwc_bf16out(
    const void* x_fp8, const void* w_fp8, void* y_bf16,
    const void* bias_bf16,
    int N, int H, int W, int Ci, int Co,
    float alpha, cudaStream_t stream);
extern "C" int fp8_conv2d_3x3_v2_nhwc_bf16out(
    const void* x_fp8, const void* w_fp8, void* y_bf16,
    const void* bias_bf16,
    int N, int H, int W, int Ci, int Co,
    float alpha, cudaStream_t stream);
extern "C" int fp8_conv2d_3x3_v2_nhwc_ncdhw_bf16out(
    const void* x_fp8, const void* w_fp8, void* y_bf16,
    const void* bias_bf16,
    int B, int T, int H, int W, int Ci, int Co,
    float alpha, cudaStream_t stream);
#endif
#ifdef ENABLE_CUDNN_FP8_CONV2D_3X3
extern "C" int cudnn_fp8_conv2d_3x3_nhwc_bf16out(
    const void* x_fp8, const void* w_fp8, void* y_bf16,
    const void* bias_bf16,
    int N, int H, int W, int Ci, int Co,
    float alpha, cudaStream_t stream);
#endif
#ifdef ENABLE_MOTUS
extern "C" int motus_fp4_conv3d_v19sf_ndhwc_bf16out(
    const void*, const void*, const void*, const void*, const void*,
    const void*, void*, const void*,
    int, int, int, int, int, int, int, float, cudaStream_t);
extern "C" int motus_fp4_conv3d_v19sf_ndhwc_bf16out_v2(
    const void*, const void*, const void*, const void*, const void*,
    const void*, const void*, void*, const void*,
    int, int, int, int, int, int, int, float, cudaStream_t);
extern "C" int motus_fp4_conv3d_v19sfb_ncdhw_res_bf16out(
    const void*, const void*, const void*, const void*, const void*,
    const void*, void*, const void*, const void*,
    int, int, int, int, int, int, int, float, cudaStream_t);
extern "C" int motus_fp4_conv3d_v19sfb_ncdhw_res_bf16out_v2(
    const void*, const void*, const void*, const void*, const void*,
    const void*, const void*, void*, const void*, const void*,
    int, int, int, int, int, int, int, float, cudaStream_t);
extern "C" int motus_fp4_conv3d_v19sfbk128_ncdhw_res_bf16out(
    const void*, const void*, const void*, const void*, const void*,
    const void*, void*, const void*, const void*,
    int, int, int, int, int, int, int, float, cudaStream_t);
extern "C" int motus_bf16_rms_silu_quant_nvfp4_to_ndhwc_v1(
    const void*, const void*, const void*, void*, void*,
    int, int, int, int, int, float, cudaStream_t);
#endif
#ifdef ENABLE_SM80_INT8_CUTLASS
extern "C" int cutlass_int8_silu_gated_bf16out(
    void const*, void const*, void const*, void const*, void const*, void*,
    int, int, int, cudaStream_t);
extern "C" int cutlass_int8_geglu_bf16out(
    void const*, void const*, void const*, void const*, void const*, void*,
    int, int, int, cudaStream_t);
extern "C" int cutlass_int8_rowwise_bf16out(
    void const*, void const*, void const*, void const*, void*,
    int, int, int, cudaStream_t);
extern "C" int cutlass_int8_rowwise_bf16out_t64x128(
    void const*, void const*, void const*, void const*, void*,
    int, int, int, cudaStream_t);
#ifdef FLASHRT_ENABLE_CHAMELEON
extern "C" int cutlass_int8_rowwise_fp16out(
    void const*, void const*, void const*, void const*, void*,
    int, int, int, cudaStream_t);
extern "C" int cutlass_int8_rowwise_fp16out_bias(
    void const*, void const*, void const*, void const*, void const*, void*,
    int, int, int, cudaStream_t);
// INT4 W4A4 (QuaRot rotated) rowwise family — Orin SM87.
extern "C" int cutlass_int4_rowwise_fp16out(
    void const*, void const*, void const*, void const*, void*,
    int, int, int, cudaStream_t);
extern "C" int cutlass_int4_rowwise_fp16out_bias(
    void const*, void const*, void const*, void const*, void const*, void*,
    int, int, int, cudaStream_t);
extern "C" int cutlass_int4_rowwise_bf16out(
    void const*, void const*, void const*, void const*, void*,
    int, int, int, cudaStream_t);
extern "C" int cutlass_int4_silu_gated_bf16out(
    void const*, void const*, void const*, void const*, void const*, void*,
    int, int, int, cudaStream_t);
extern "C" void residual_add_rms_norm_fht_int4_fp16(
    __half*, const __half*, const __half*, uint8_t*, float*,
    int, int, float, cudaStream_t);
extern "C" void rms_norm_fht_int4_fp16(
    const __half*, const __half*, uint8_t*, float*,
    int, int, float, cudaStream_t);
extern "C" void fht_int4_quant_fp16(
    const __half*, uint8_t*, float*, int, int, cudaStream_t);
extern "C" void residual_add_rms_norm_fht_int8_fp16(
    __half*, const __half*, const __half*, int8_t*, float*,
    int, int, float, cudaStream_t);
extern "C" void rms_norm_fht_int8_fp16(
    const __half*, const __half*, int8_t*, float*,
    int, int, float, cudaStream_t);
extern "C" void fht_int8_quant_fp16(
    const __half*, int8_t*, float*, int, int, cudaStream_t);
extern "C" void fht128_int4_quant_bf16(
    const __nv_bfloat16*, uint8_t*, float*, int, int, cudaStream_t);
#endif  // FLASHRT_ENABLE_CHAMELEON
#endif  // ENABLE_SM80_INT8_CUTLASS

#ifdef FLASHRT_ENABLE_CHAMELEON
// Fused QK-LayerNorm + rotate_half RoPE kernel.
// Implementation: csrc/kernels/qk_norm_rope_fused.cu
extern "C" void flash_rt_qk_norm_rope_fused_fp16(
    const __half* q,    const __half* k,
    const __half* q_w,  const __half* q_b,
    const __half* k_w,  const __half* k_b,
    const __half* cos_t, const __half* sin_t,
    __half* q_out, __half* k_out,
    int seq_len, int num_heads, int dim, float eps,
    cudaStream_t stream);

// Fused per-K AWQ inv_s mul + per-tensor static FP8 quantize for FP16
// inputs. Implementation: csrc/quantize/awq_quant_fp8_static_fp16.cu
extern "C" void flash_rt_awq_quant_fp8_static_fp16(
    const void*  in_fp16,
    const void*  inv_s_fp16,
    void*        out_fp8,
    const float* act_scale,
    long long M, int K,
    cudaStream_t stream);
#endif  // FLASHRT_ENABLE_CHAMELEON

#include "kernels/kernels.h"
#include "kernels/fusion.cuh"
#include "kernels/attention_seqused_fused.cuh"
#ifdef FLASHRT_HAVE_MELBAND_ROFORMER
#include "kernels/mbr_kernels.cuh"
#endif
#ifdef FLASHRT_HAVE_QWEN36_KERNELS
#include "kernels/causal_conv1d_qwen36.cuh"
#include "kernels/linear_attention/gated_delta_wy_bf16.cuh"
#include "kernels/gated_deltanet_qwen36.cuh"
#endif
#include "kernels/qwen3_qkv_post_proc.cuh"
#ifdef ENABLE_CUTLASS_SM120_NVFP4_W4A16
#include "kernels/xvla_rtx.cuh"
#endif
#include "kernels/pdl_switch.cuh"
#include "kernels/pdl_shared.cuh"
#include "kernels/xvla_quantize_pdl.cuh"
#include "kernels/xvla_fp8_quant_pdl.cuh"
#ifdef ENABLE_CUTLASS_SM120_NVFP4_W4A16
#include "kernels/xvla_vision_sm120.cuh"
#endif
#if defined(FLASHRT_HAVE_HYVLA_THOR) || defined(FLASHRT_HAVE_HYVLA_ORIN)
#include "kernels/hyvla_fused_thor.cuh"
#include "kernels/hyvla_vit_fuse.cuh"
#include "kernels/hyvla_prefill_attn.cuh"
#include "kernels/hyvla_euler.cuh"
#ifdef FLASHRT_HAVE_HYVLA_THOR
#include "kernels/hyvla_quant_fp8_thor.cuh"
#include "kernels/hyvla_ffn_fp8_thor.cuh"
#endif
#endif
#ifdef FLASHRT_HAVE_NVFP4_SWIZZLE
#include "kernels/silu_mul_to_nvfp4_swizzled.cuh"
#include "kernels/fp4_swiglu_compact_sm120.cuh"
#endif
#ifdef FLASHRT_HAVE_QWEN36_KERNELS
#include "kernels/rms_norm_gated_silu_qwen36.cuh"
#endif
#include "kernels/silu_mul_qwen36.cuh"
#include "kernels/rms_norm_hf_bf16.cuh"
#include "kernels/bf16_matmul_cublaslt_ref.cuh"
#include "kernels/act_bf16.cuh"
#include "kernels/embedding_lookup_bf16.cuh"
#ifdef FLASHRT_HAVE_MOLMOACT2
#include "kernels/molmoact2_kernels.cuh"
#include "kernels/molmoact2_action_mk_sm120.cuh"
#include "kernels/molmo_smallm_gemm_sm120.cuh"
#endif
#ifdef FLASHRT_HAVE_AUDIO_CODEBOOK
#include "kernels/delayed_codebook_kernels.cuh"
#endif
#ifdef FLASHRT_HAVE_COSMOS3_EDGE
#include "kernels/cosmos3_edge_misc.cuh"
#endif
#ifdef FLASHRT_HAVE_ALPAMAYO15
#include "kernels/alpamayo15_kernels.cuh"
#include "kernels/alpamayo15_request_kernels.cuh"
#include "kernels/alpamayo15_flashdrive_kernels.cuh"
// csrc/gemm/alpamayo15_bf16_gemm_sm100.cu
extern "C" int flashrt_a15_bf16_gemm_sm100_workspace(int, int, int, int, int, int, unsigned long long*);
extern "C" int flashrt_a15_bf16_gemm_sm100(const void*, const void*, const void*, const void*, void*, int, int, int, int, int,
                                           void*, unsigned long long, int, cudaStream_t);
extern "C" int flashrt_a15_fp8_gemm_sm100_workspace(int, int, int, int, unsigned long long*);
extern "C" int flashrt_a15_fp8_gemm_act_sm100_workspace(int, int, int, int, int, unsigned long long*);
extern "C" int flashrt_a15_fp8_gemm_act_sm100(const void*, const void*, const float*, const float*, const void*, const void*, void*,
                                              int, int, int, int, int, void*, unsigned long long, int, cudaStream_t);
extern "C" int flashrt_a15_fp8_gemm_sm100(const void*, const void*, const float*, const float*, void*, int, int, int, int, int, void*,
                                          unsigned long long, int, cudaStream_t);
extern "C" int flashrt_a15_int8_gemm_sm100_workspace(int, int, int, int, unsigned long long*);
extern "C" int flashrt_a15_int8_gemm_sm100(const void*, const void*, const float*, const float*, void*, int, int, int, int,
                                           void*, unsigned long long, int, cudaStream_t);
// csrc/gemm/alpamayo15_flashdrive_w4a8_sm100.cu
extern "C" int flashrt_fd_w4a8_gemm_sm100_sizes(int M, int N, int K, unsigned long long* workspace_bytes,
                                                long long* ones_elems);
extern "C" int flashrt_fd_w4a8_gemm_sm100(const void* xq, const void* w8, const int* sf_group, const int* sf_ones,
                                          const float* a_scale, void* out, int M, int N, int K, void* workspace,
                                          unsigned long long workspace_bytes, int pdl, cudaStream_t stream);
#endif
#ifdef FLASHRT_HAVE_COSMOS3_REASONER
#include "kernels/cosmos3_reasoner_attn.cuh"
#include "kernels/cosmos3_reasoner_gemv.cuh"
#endif
#ifdef FLASHRT_HAVE_QWEN36_KERNELS
#include "kernels/qwen36_misc.cuh"
#endif
#ifdef FLASHRT_HAVE_QWEN35MOE_CORE
#include "kernels/qwen35moe_layout.cuh"
#include "kernels/bf16_matvec_sm120.cuh"
#include "kernels/gdn_recurrent_seq_sm120.cuh"
#include "kernels/gdn_wy_prefill_edge.cuh"
#include "kernels/causal_conv1d_rows_edge.cuh"
#include "kernels/act_fuse_sm120.cuh"
#include "kernels/moe_router_topk_sm120.cuh"
#include "kernels/moe_route_prefill_edge.cuh"
#include "kernels/moe_shared_combine_edge.cuh"
#include "kernels/moe_weighted_sum_sm120.cuh"
#include "kernels/qwen35moe_e0m3_dequant.cuh"
#endif  // FLASHRT_HAVE_QWEN35MOE_CORE
#ifdef FLASHRT_HAVE_QWEN35MOE_W4A16
#include "kernels/w4a16_matvec_sm120.cuh"
#include "kernels/moe_grouped_w4a16_sm120.cuh"
#include "kernels/w4a16_edge_sm120.cuh"
#include "kernels/w4a16_mrows_edge_sm120.cuh"
#include "kernels/w4a16_gemm_sm120.cuh"
#include "kernels/qwen35moe_grouped_quant.cuh"
#endif  // FLASHRT_HAVE_QWEN35MOE_W4A16
#ifdef FLASHRT_HAVE_QWEN35MOE_W4A4
#include "kernels/moe_grouped_gemv_sm120.cuh"
#include "kernels/moe_m16_mma_sm120.cuh"
#include "kernels/moe_m64_mma_sm120.cuh"
#include "kernels/moe_blocktile_mma_sm120.cuh"
#endif  // FLASHRT_HAVE_QWEN35MOE_W4A4
#ifdef FLASHRT_HAVE_W16A16_SM120
#include "kernels/w16a16_gemm_sm120.cuh"
#endif
#include "kernels/bf16_matvec_qwen36.cuh"
#include "kernels/bf16_matmul_bf16.cuh"
#ifdef FLASHRT_HAVE_QWEN36_KERNELS
#include "kernels/bf16_matmul_qwen36.cuh"
#include "kernels/bf16_matmul_qwen36_thor.cuh"
#endif
#include "kernels/fp4_w4a4_matvec_sm120.cuh"
#include "kernels/fp4_w4a4_mma_sm120.cuh"
#include "kernels/fp4_w4a4_mma_warpsplit_sm120.cuh"
#include "kernels/fp4_w4a4_mma_warpsplit_mrows_sm120.cuh"
#include "kernels/fp4_w4a4_mma_cksplit_sm120.cuh"
#include "quantize/fp8_block128_dequant.cuh"
#ifdef FLASHRT_HAVE_NVFP4_SWIZZLE
#include "quantize/fp8_block128_to_nvfp4_swizzled.cuh"
#ifdef FLASHRT_ENABLE_LINGBOT_VA_SM89
#include "quantize/nvfp4_pack_tile_major.cuh"
#endif  // FLASHRT_ENABLE_LINGBOT_VA_SM89
#include "quantize/bf16_weight_to_nvfp4_swizzled.cuh"
#ifdef FLASHRT_ENABLE_LINGBOT_VA_SM89
#include "quantize/bf16_norm_tail_ncdhw.cuh"
#include "quantize/bf16_avgdown3d_ndhwc.cuh"
#endif  // FLASHRT_ENABLE_LINGBOT_VA_SM89
#endif
#include "quantize/fp8_per_token_block_quant.cuh"
#include "quantize/bias_gelu_quantize_fp8.cuh"
#include "quantize/gelu_mul_quant_nvfp4_swizzled.cuh"
#ifdef FLASHRT_HAVE_MOTUS_VAE_FP8
#include "quantize/awq_quant_fp8_static_bf16.cuh"
#endif
#include "quantize/rope_apply_bf16.cuh"
#include "quantize/ada_layer_norm_fp8.cuh"
#ifdef FLASHRT_HAVE_MOTUS_VAE_FP8
#include "quantize/bf16_rms_silu_quant_fp8_ncdhw_to_ndhwc_v4.cuh"
#include "quantize/bf16_rms_silu_ncdhw.cuh"
#include "quantize/bf16_ndhwc_to_ncdhw_transpose.cuh"
#include "quantize/bf16_quant_fp8_ncdhw_to_ndhwc.cuh"
#endif
#include "quantize/qkv_split_norm_rope_bf16.cuh"
#ifdef FLASHRT_ENABLE_LINGBOT_VA_SM89
#include "attention/sage2/sage2_attn_raw.cuh"
#include "kernels/flow_euler_window.cuh"
#include "kernels/xattn_probs.cuh"
#endif  // FLASHRT_ENABLE_LINGBOT_VA_SM89
#ifdef FLASHRT_HAVE_THOR_VLA_KERNELS
#include "kernels/qk_norm_rope_rotate_half_bf16.cuh"
#endif
#include "attention/fmha_dispatch.h"
#ifdef ENABLE_MOTUS_SAGE2_RAW
#include "attention/sage2/sage2_attn_raw.cuh"
#endif
#ifdef ENABLE_SAGE2_F8_RAW
#include "attention/sage2/sage2_attn_f8_raw.cuh"
#endif
#ifdef ENABLE_QWEN3_FP8_PREFILL_ATTN
#include "attention/fmha_fp8_causal_gqa_sm120.cuh"
#endif
#ifdef FLASHRT_HAVE_MOLMOACT2
#include "attention/molmo_vit_attn_bf16_sm120.cuh"
#endif

namespace py = pybind11;

static void* to_ptr(uintptr_t addr) { return reinterpret_cast<void*>(addr); }
template<typename T> static T* typed_ptr(uintptr_t addr) { return reinterpret_cast<T*>(addr); }
static cudaStream_t to_stream(uintptr_t s) { return reinterpret_cast<cudaStream_t>(s); }

#ifdef FLASHRT_HAVE_FUSED_PIPELINE
// The kernels of a fused pipeline by name (csrc/kernels/fused_sm120/fused_registry.h).
template <class Model>
static void bind_fused_kernels(py::module_& m, const char* kernels_name, const char* handle_name) {
    using Entry = flash_rt::fused::KernelEntry<Model>;
    m.def(kernels_name, [] {
        py::dict kernels;
        for (auto* k = Entry::first; k; k = k->next) kernels[k->name] = py::make_tuple(k->parameters, k->threads);
        return kernels;
    }, "{name: (parameter list, threads per block)} of the kernels of this fused pipeline.");
    m.def(handle_name, [](const std::string& name) {
        for (auto* k = Entry::first; k; k = k->next)
            if (name == k->name) {
                cudaKernel_t kernel = nullptr;
                const cudaError_t status = cudaGetKernel(&kernel, k->stub);
                if (status != cudaSuccess)
                    throw std::runtime_error("cudaGetKernel(" + name + "): " + cudaGetErrorString(status));
                return reinterpret_cast<uintptr_t>(kernel);
            }
        throw py::key_error(name);
    }, py::arg("name"), "The CUkernel of a kernel of this fused pipeline, as an integer.");
}
#endif

static std::string kernel_shape(
    std::initializer_list<std::pair<const char*, long long>> dims) {
    std::ostringstream out;
    bool first = true;
    for (const auto& [name, value] : dims) {
        out << (first ? "" : ", ") << name << '=' << value;
        first = false;
    }
    return out.str();
}

static void require_kernel(bool condition, const char* kernel,
                           const std::string& reason,
                           const std::string& shape) {
    if (!condition) {
        throw py::value_error(std::string(kernel) + ": " + reason +
                              " (" + shape + ")");
    }
}

static void require_kernel_ptrs(
    const char* kernel,
    std::initializer_list<std::pair<const char*, uintptr_t>> ptrs,
    const std::string& shape) {
    for (const auto& [name, value] : ptrs) {
        require_kernel(value != 0, kernel,
                       std::string(name) + " pointer must be non-null", shape);
    }
}

// TurboQuant unpack + combine (csrc/quantize/tq_dequant_kv.cu)
extern "C" void tq_unpack_packed_mixed_launch(
    const void* k_idx_packed, const void* k_qjl_packed,
    const void* v_idx_packed,
    const void* cb_k_mse, const void* cb_v,
    void* y_k_bf16, void* qjl_fp32, void* y_v_bf16,
    int M, int b_k_mse, int b_v,
    cudaStream_t stream);
extern "C" void tq_unpack_packed_bf16_launch(
    const void* k_idx_packed, const void* k_qjl_packed,
    const void* v_idx_packed,
    const void* cb_k_mse, const void* cb_v,
    void* y_k, void* qjl_bf, void* y_v,
    int M, int b_k_mse, int b_v,
    cudaStream_t stream);
extern "C" void tq_write_kv_packed_launch(
    const void* k_in, const void* v_in,
    int s_start, int S,
    const void* rotation, const void* jl,
    const void* cb_k_mse, const void* cb_v,
    void* k_idx_packed_layer, void* k_qjl_packed_layer,
    void* k_norm_layer, void* k_rnorm_layer,
    void* v_idx_packed_layer, void* v_norm_layer,
    int b_k_mse, int b_v,
    cudaStream_t stream);
extern "C" void tq_write_k1_unit_norm_launch(
    const void* k_in, const void* v_in,
    void* k_unit_out, void* v_unit_out,
    void* norm_k_out, void* norm_v_out,
    int M, int b_k_mse, int b_v, cudaStream_t stream);
extern "C" void tq_write_k2_argmin_pack_launch(
    const void* y_k, const void* y_v,
    const void* cb_k_mse, const void* cb_v,
    void* k_idx_packed_layer, void* v_idx_packed_layer,
    void* dq_in,
    int s_start, int num_kv, int M,
    int b_k_mse, int b_v, cudaStream_t stream);
extern "C" void tq_write_k3_residual_rnorm_launch(
    const void* k_unit, const void* dq_k,
    void* residual, void* rnorm_k,
    int M, cudaStream_t stream);
extern "C" void tq_write_k4_qjl_norms_launch(
    const void* Sr,
    const void* norm_k, const void* rnorm_k, const void* norm_v,
    void* k_qjl_packed_layer,
    void* k_norm_layer, void* k_rnorm_layer, void* v_norm_layer,
    int s_start, int num_kv, int M, cudaStream_t stream);
extern "C" void tq_unpack_packed_fp32_launch(
    const void* k_idx_packed, const void* k_qjl_packed,
    const void* v_idx_packed,
    const void* cb_k_mse, const void* cb_v,
    void* y_k, void* qjl_f, void* y_v,
    int M, int b_k_mse, int b_v,
    cudaStream_t stream);
extern "C" void tq_combine_kv_bf16_launch(
    const void* k_mse, const void* k_qjl, const void* v_unit,
    const void* k_norm, const void* k_rnorm, const void* v_norm,
    void* k_out, void* v_out,
    int M, float coef,
    cudaStream_t stream);
extern "C" void tq_combine_kv_fp32_in_launch(
    const void* k_mse, const void* k_qjl, const void* v_unit,
    const void* k_norm, const void* k_rnorm, const void* v_norm,
    void* k_out, void* v_out,
    int M, float coef,
    cudaStream_t stream);
extern "C" void tq_bf16_fp32_gemm_launch(
    const void* a_bf16, const void* b_bf16,
    void* c_fp32,
    int M, int N, int K,
    cudaStream_t stream);
extern "C" void tq_fp32_gemm_tf32_launch(
    const void* a_fp32, const void* b_fp32,
    void* c_fp32,
    int M, int N, int K,
    cudaStream_t stream);
extern "C" void tq_fp32_gemm_fp32_launch(
    const void* a_fp32, const void* b_fp32,
    void* c_fp32,
    int M, int N, int K,
    cudaStream_t stream);
extern "C" void tq_fp32_gemm_fp32_bt_launch(
    const void* a_fp32, const void* b_fp32,
    void* c_fp32,
    int M, int N, int K,
    cudaStream_t stream);
extern "C" void tq_fp32_gemm_lt_launch(
    const void* a_fp32, const void* b_fp32,
    void* c_fp32,
    int M, int N, int K,
    cudaStream_t stream);
extern "C" void tq_fp32_gemm_lt_bt_launch(
    const void* a_fp32, const void* b_fp32,
    void* c_fp32,
    int M, int N, int K,
    cudaStream_t stream);
extern "C" void tq_fp32_gemm_lt_algo_launch(
    const void* a_fp32, const void* b_fp32,
    void* c_fp32,
    int M, int N, int K,
    int algo_idx,
    cudaStream_t stream);
extern "C" void tq_fp32_gemm_lt_bt_algo_launch(
    const void* a_fp32, const void* b_fp32,
    void* c_fp32,
    int M, int N, int K,
    int algo_idx,
    cudaStream_t stream);
extern "C" void wmma_probe_launch(
    const void* a_bf16, const void* b_bf16, void* c_fp32,
    int M, cudaStream_t stream);
extern "C" void tq_cutlass_bf16_gemm_launch(
    const void* a_bf16, const void* b_bf16, void* d_bf16,
    int M, int N, int K, cudaStream_t stream);
extern "C" void tq_cutlass_v_combine_launch(
    const void* a_bf16, const void* b_bf16, const void* norm_v_fp32,
    void* d_bf16, int M, int N, int K, cudaStream_t stream);

void layer_norm_no_affine_fp8_static_bf16(
    const __nv_bfloat16* x, __nv_fp8_e4m3* out, const float* d_scale,
    int seq_len, int dim, float eps, cudaStream_t stream);
void ada_layer_norm_bf16_per_token(
    const __nv_bfloat16* x, const __nv_bfloat16* scale,
    const __nv_bfloat16* shift, __nv_bfloat16* out,
    int seq_len, int dim, float eps, cudaStream_t stream);
extern "C" void tq_cutlass_k_combine_launch(
    const void* a_bf16, const void* b_bf16,
    const void* sr_fp32,
    const void* norm_k_fp32, const void* coef_rnorm_fp32,
    void* d_bf16, int M, int N, int K, cudaStream_t stream);
extern "C" void tq_dequant_kv_fused_launch(
    const void* k_idx_packed, const void* k_qjl_packed,
    const void* k_norm, const void* k_rnorm,
    const void* v_idx_packed, const void* v_norm,
    const void* rotation, const void* jl,
    const void* cb_k_mse, const void* cb_v,
    void* k_out, void* v_out,
    int M, float coef,
    int b_k_mse, int b_v,
    cudaStream_t stream);

#ifdef ENABLE_NVFP4
extern "C" int run_w4a8_gemm(void*, void*, void*, void*, void*, int, int, int, cudaStream_t);
extern "C" float launch_w4a8_gemm(void*, void*, void*, void*, void*, void*, int, int, int, float, float, int, int);
#endif

// ENABLE_FA2 moved to a separate pybind module (flash_rt_fa2.so —
// csrc/fa2_bindings.cpp). This keeps the main flash_rt_kernels.so
// small and its build fast by isolating FA2's heavy CUTLASS 3.x
// template codegen.

#ifdef ENABLE_SM100_CUTLASS
extern "C" int cutlass_fp8_sq(void*, void*, void*, int, int, int, float, float, cudaStream_t);
extern "C" int cutlass_fp8_t1(void*, void*, void*, int, int, int, float, float, cudaStream_t);
extern "C" int cutlass_fp8_wide(void*, void*, void*, int, int, int, float, float, cudaStream_t);
// CUTLASS FP16 variants (encoder/SigLIP FP16 path)
extern "C" int cutlass_fp16_plain(void*, void*, void*, int, int, int, float, float, cudaStream_t);
extern "C" int cutlass_fp16_sq(void*, void*, void*, int, int, int, float, float, cudaStream_t);
extern "C" int cutlass_fp16_t1(void*, void*, void*, int, int, int, float, float, cudaStream_t);
extern "C" int cutlass_fp16_wide(void*, void*, void*, int, int, int, float, float, cudaStream_t);
extern "C" int cutlass_fp16_k64(void*, void*, void*, int, int, int, float, float, cudaStream_t);
extern "C" int cutlass_fp16_2sm21(void*, void*, void*, int, int, int, float, float, cudaStream_t);
extern "C" int cutlass_fp16_k64_gelu(void*, void*, void*, int, int, int, float, float, cudaStream_t);
extern "C" int cutlass_fp16_sq_gelu(void*, void*, void*, int, int, int, float, float, cudaStream_t);
extern "C" int cutlass_fp16_k64_mul_aux(void*, void*, void*, void*, int, int, int, cudaStream_t);
#ifdef FLASHRT_HAVE_SM100_ENCODER_MLP
extern "C" int encoder_mlp_fused_fp16(void*, void*, void*, void*,
                                       void*, void*, void*, void*,
                                       int, int, int, int, cudaStream_t);
#endif
extern "C" int flashrt_megakernel_single_fp16(void*, void*, void*,
                                               int, int, int,
                                               float, float, cudaStream_t);
extern "C" int flashrt_megakernel_geglu_fp16(void*, void*, void*,
                                              void*, void*,
                                              int, int, int,
                                              cudaStream_t);
// Fused encoder GeGLU + down-proj with residual.
// Args: (X, W_gate, W_up, W_down, hidden_scratch, x_inout, M, H, D, stream).
// Computes x_inout += GeGLU(X @ W_gate, X @ W_up) @ W_down, bundling the
// GeGLU megakernel and the down GEMM (beta=1) into one C entry.
extern "C" int flashrt_megakernel_geglu_g8_fp16(void*, void*, void*,
                                                 void*,
                                                 void*, void*,
                                                 int, int, int,
                                                 cudaStream_t);

// Bundle: rms_norm + GeGLU + down-proj + residual into one C entry.
extern "C" int flashrt_encoder_ffn_block_fp16(void*, void*, void*,
                                               void*, void*, void*,
                                               void*, void*,
                                               int, int, int, float,
                                               cudaStream_t);

// Bundle: rms_norm + QKV (k64) into one C entry.
extern "C" int flashrt_rms_qkv_fp16(void*, void*, void*, void*, void*,
                                     int, int, int, float, cudaStream_t);
#ifdef FLASHRT_HAVE_SM100_SWEEP
extern "C" int cutlass_fp16_sweep(int variant, void*, void*, void*, int, int, int, float, float, cudaStream_t);
extern "C" int cutlass_fp16_sweep_count();
#endif
extern "C" int cutlass_fp8_plain(void*, void*, void*, int, int, int, float, float, cudaStream_t);
extern "C" int cutlass_fp8_gelu(void*, void*, void*, int, int, int, float, float, cudaStream_t);
extern "C" int cutlass_fp8_sq_f32out(void*, void*, void*, int, int, int, float, float, cudaStream_t);
extern "C" int cutlass_fp8_wide_f32out(void*, void*, void*, int, int, int, float, float, cudaStream_t);
extern "C" int cutlass_fp8_sq_bf16out(void*, void*, void*, int, int, int, float, float, cudaStream_t);
extern "C" int cutlass_fp8_wide_bf16out(void*, void*, void*, int, int, int, float, float, cudaStream_t);
extern "C" int cutlass_fp8_t1_bf16out(void*, void*, void*, int, int, int, float, float, cudaStream_t);
#endif

#ifdef ENABLE_LINGBOT
#include "kernels/lingbot_kernels.h"   // LingBot-VLA model kernel decls (lingbot_-prefixed, Thor sm_110a)
#endif

#ifdef FLASHRT_HAVE_THOR_VLA_KERNELS
// Vectorized fp16 backbone helpers (csrc/kernels/vec_fp16_backbone.cu) and
// the masked-softmax MHA variants (csrc/kernels/attention_mha_masked.cu).
// Both compile only on SM100-class builds; see the CMake gate.
extern "C" {
int rms_norm_fp16_vec(const __half*, const __half*, __half*, int, int, float,
                      cudaStream_t);
int layer_norm_fp16_vec(const __half*, const __half*, const __half*, __half*,
                        int, int, float, cudaStream_t);
int layer_norm_fp8_static_fp16_vec(const __half*, const __half*, const __half*,
                                   __nv_fp8_e4m3*, const float*, int, int,
                                   float, cudaStream_t);
int rope_rotate_half_fp16_vec(__half*, const __half*, const __half*, int, int,
                              int, cudaStream_t);
int quantize_fp8_static_fp16_vec(const __half*, __nv_fp8_e4m3*, const float*,
                                 int, cudaStream_t);
int gpu_repeat_interleave_heads_vec(const __half*, __half*, int, int, int,
                                    int, cudaStream_t);
int residual_add_fp16_vec(__half*, const __half*, int, cudaStream_t);
void attention_mha_fp16_masked(cublasHandle_t, const __half*, const __half*,
                               const __half*, __half*, __half*, int, int, int,
                               int, float, cudaStream_t);
void attention_mha_bf16_masked(cublasHandle_t, const __nv_bfloat16*,
                               const __nv_bfloat16*, const __nv_bfloat16*,
                               __nv_bfloat16*, __nv_bfloat16*, int, int, int,
                               int, float, int, int, cudaStream_t);
}
#endif  // FLASHRT_HAVE_THOR_VLA_KERNELS

PYBIND11_MODULE(flash_rt_kernels, m) {
#ifdef FLASHRT_HAVE_VLA_JEPA
    py::class_<flash_rt::kernels::KernelPolicy>(m, "VlaJepaKernelPolicy")
        .def(py::init([](bool fast_producers, bool pdl) {
            return flash_rt::kernels::KernelPolicy{fast_producers, pdl};
        }), py::arg("fast_producers") = true, py::arg("pdl") = true)
        .def("run", [](const flash_rt::kernels::KernelPolicy& policy,
                       py::function function, py::args args, py::kwargs kwargs) {
            flash_rt::kernels::ScopedKernelPolicy scope(policy);
            return function(*args, **kwargs);
        }, "Run one model call with an exception-safe, thread-local launch policy.");
#endif
    m.def("get_kernel_fast_paths", [] {
              return py::make_tuple(flash_rt::kernels::fast_producers(),
                                    flash_rt::kernels::pdl_default());
          },
          "Return the current call's (fast_producers, pdl) kernel policy.");
    m.def("pdl_enabled", [] { return flash_rt::pdl::enabled(); },
          "Whether PDL launches are enabled after the FLASHRT_PDL/policy checks.");

#ifdef FLASHRT_ENABLE_LINGBOT_VA_SM89
    m.def("bf16_norm_tail_ncdhw",
        [](uintptr_t x_bf16, uintptr_t nrm_fp32, uintptr_t gamma_bf16,
           uintptr_t bias_bf16, uintptr_t y_bf16, int B, int C, int T, int H,
           int W, float scale, uintptr_t stream) {
            return flash_rt::quantize::bf16_norm_tail_ncdhw(
                to_ptr(x_bf16), to_ptr(nrm_fp32), to_ptr(gamma_bf16),
                bias_bf16 ? to_ptr(bias_bf16) : nullptr,
                to_ptr(y_bf16), B, C, T, H, W, scale, to_stream(stream));
        },
        py::arg("x_bf16"), py::arg("nrm_fp32"), py::arg("gamma_bf16"),
        py::arg("bias_bf16"), py::arg("y_bf16"),
        py::arg("B"), py::arg("C"), py::arg("T"), py::arg("H"), py::arg("W"),
        py::arg("scale"), py::arg("stream") = 0);

    m.def("bf16_norm_tail_ndhwc",
        [](uintptr_t x_bf16, uintptr_t nrm_fp32, uintptr_t gamma_bf16,
           uintptr_t bias_bf16, uintptr_t y_bf16, int B, int C, int T, int H,
           int W, float scale, uintptr_t stream) {
            return flash_rt::quantize::bf16_norm_tail_ndhwc(
                to_ptr(x_bf16), to_ptr(nrm_fp32), to_ptr(gamma_bf16),
                bias_bf16 ? to_ptr(bias_bf16) : nullptr,
                to_ptr(y_bf16), B, C, T, H, W, scale, to_stream(stream));
        },
        py::arg("x_bf16"), py::arg("nrm_fp32"), py::arg("gamma_bf16"),
        py::arg("bias_bf16"), py::arg("y_bf16"),
        py::arg("B"), py::arg("C"), py::arg("T"), py::arg("H"), py::arg("W"),
        py::arg("scale"), py::arg("stream") = 0);

    m.def("bf16_avgdown3d_ndhwc",
        [](uintptr_t x, uintptr_t y, int B, int C, int T, int H, int W, int ft, int fs,
           int out_ch, int order, uintptr_t stream) {
            return flash_rt::quantize::bf16_avgdown3d_ndhwc(
                to_ptr(x), to_ptr(y), B, C, T, H, W, ft, fs, out_ch, order, to_stream(stream));
        },
        py::arg("x"), py::arg("y"), py::arg("B"), py::arg("C"), py::arg("T"), py::arg("H"),
        py::arg("W"), py::arg("ft"), py::arg("fs"), py::arg("out_ch"), py::arg("order") = 0,
        py::arg("stream") = 0);

    m.def("bf16_norm_tail_ndhwc_v8",
        [](uintptr_t x_bf16, uintptr_t nrm_fp32, uintptr_t gamma_bf16,
           uintptr_t bias_bf16, uintptr_t y_bf16, int B, int C, int T, int H,
           int W, float scale, int silu, uintptr_t stream) {
            return flash_rt::quantize::bf16_norm_tail_ndhwc_v8(
                to_ptr(x_bf16), to_ptr(nrm_fp32), to_ptr(gamma_bf16),
                bias_bf16 ? to_ptr(bias_bf16) : nullptr,
                to_ptr(y_bf16), B, C, T, H, W, scale, silu, to_stream(stream));
        },
        py::arg("x_bf16"), py::arg("nrm_fp32"), py::arg("gamma_bf16"),
        py::arg("bias_bf16"), py::arg("y_bf16"),
        py::arg("B"), py::arg("C"), py::arg("T"), py::arg("H"), py::arg("W"),
        py::arg("scale"), py::arg("silu"), py::arg("stream") = 0);

#endif  // FLASHRT_ENABLE_LINGBOT_VA_SM89

    m.doc() = "FlashRT C++/CUDA inference kernels";

    // ── FvkContext: per-instance cuBLAS handle ──
    py::class_<FvkContext>(m, "FvkContext")
        .def(py::init<>())
        .def_property_readonly("handle_ptr", [](const FvkContext& ctx) {
            return reinterpret_cast<uintptr_t>(ctx.cublas_handle);
        });

    // Whether the loaded cuBLASLt has FP8 kernels for a (K,N) weight here
    // (cuBLAS 12 has none on sm_120): the FP8 weight layout to pack.
    m.def("fp8_kn_available", &GemmRunner::fp8_kn_available);

    // ── GemmRunner ──
    py::class_<GemmRunner>(m, "GemmRunner")
        .def(py::init<>())
        .def("bf16_gemm", [](GemmRunner& self,
                              uintptr_t A, uintptr_t B, uintptr_t D,
                              int M, int N, int K,
                              float alpha, float beta,
                              int warmup, int iters) {
            return self.bf16_gemm(to_ptr(A), to_ptr(B), to_ptr(D),
                                  M, N, K, alpha, beta, warmup, iters);
        }, py::arg("A"), py::arg("B"), py::arg("D"),
           py::arg("M"), py::arg("N"), py::arg("K"),
           py::arg("alpha") = 1.0f, py::arg("beta") = 0.0f,
           py::arg("warmup") = 3, py::arg("iters") = 100)
        .def("fp8_gemm", [](GemmRunner& self,
                             uintptr_t A, uintptr_t B, uintptr_t D,
                             int M, int N, int K,
                             float scale_a, float scale_b,
                             int warmup, int iters) {
            return self.fp8_gemm(to_ptr(A), to_ptr(B), to_ptr(D),
                                 M, N, K, scale_a, scale_b, warmup, iters);
        }, py::arg("A"), py::arg("B"), py::arg("D"),
           py::arg("M"), py::arg("N"), py::arg("K"),
           py::arg("scale_a") = 1.0f, py::arg("scale_b") = 1.0f,
           py::arg("warmup") = 3, py::arg("iters") = 100)
#ifdef ENABLE_NVFP4
        .def("fp4_gemm", [](GemmRunner& self,
                             uintptr_t A, uintptr_t SFA,
                             uintptr_t B, uintptr_t SFB,
                             uintptr_t D,
                             int M, int N, int K,
                             int warmup, int iters) {
            return self.fp4_gemm(to_ptr(A), to_ptr(SFA),
                                 to_ptr(B), to_ptr(SFB),
                                 to_ptr(D), M, N, K, warmup, iters);
        }, py::arg("A"), py::arg("SFA"),
           py::arg("B"), py::arg("SFB"), py::arg("D"),
           py::arg("M"), py::arg("N"), py::arg("K"),
           py::arg("warmup") = 3, py::arg("iters") = 100)
#endif
        // Inference methods (stream-based, CUDA Graph compatible)
        .def("fp16_nn", [](GemmRunner& self,
                            uintptr_t A, uintptr_t B, uintptr_t D,
                            int M, int N, int K, uintptr_t stream) {
            self.fp16_nn(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K, to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"),
           py::arg("M"), py::arg("N"), py::arg("K"), py::arg("stream") = 0)
        .def("fp16_nn_bias", [](GemmRunner& self,
                                 uintptr_t A, uintptr_t B, uintptr_t D, uintptr_t bias,
                                 int M, int N, int K, uintptr_t stream) {
            self.fp16_nn_bias(to_ptr(A), to_ptr(B), to_ptr(D), to_ptr(bias), M, N, K, to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"), py::arg("bias"),
           py::arg("M"), py::arg("N"), py::arg("K"), py::arg("stream") = 0)
        .def("bf16_nn", [](GemmRunner& self,
                            uintptr_t A, uintptr_t B, uintptr_t D,
                            int M, int N, int K, uintptr_t stream) {
            self.bf16_nn(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K, to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"),
           py::arg("M"), py::arg("N"), py::arg("K"), py::arg("stream") = 0)
        .def("bf16_nn_unsplit", [](GemmRunner& self,
                                    uintptr_t A, uintptr_t B, uintptr_t D,
                                    int M, int N, int K, uintptr_t stream) {
            self.bf16_nn_unsplit(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K, to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"),
           py::arg("M"), py::arg("N"), py::arg("K"), py::arg("stream") = 0)
        .def("bf16_nn_selected", [](GemmRunner& self,
                                     uintptr_t A, uintptr_t B, uintptr_t D,
                                     int M, int N, int K, int ldb, int ldd, int select_rows,
                                     uintptr_t stream) {
            self.bf16_nn_selected(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K, ldb, ldd, select_rows,
                                  to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"), py::arg("M"), py::arg("N"), py::arg("K"),
           py::arg("ldb"), py::arg("ldd"), py::arg("select_rows"), py::arg("stream") = 0)
        .def("bf16_nn_matched", [](GemmRunner& self,
                                    uintptr_t A, uintptr_t B, uintptr_t D,
                                    int M, int N, int K, int ldb, int ldd, int select_rows,
                                    uintptr_t stream) {
            self.bf16_nn_matched(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K, ldb, ldd, select_rows,
                                 to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"), py::arg("M"), py::arg("N"), py::arg("K"),
           py::arg("ldb"), py::arg("ldd"), py::arg("select_rows"), py::arg("stream") = 0)
        .def("bf16_nn_match", [](GemmRunner& self, int M, int N, int K, int ldb, int ldd, int select_rows) {
            const GemmRunner::MatchReport r = self.bf16_nn_match(M, N, K, ldb, ldd, select_rows);
            auto config = [](const GemmRunner::AlgoConfig& c) {
                py::dict d;
                d["id"] = c.id; d["tile"] = c.tile; d["stages"] = c.stages; d["split_k"] = c.split_k;
                d["reduction"] = c.reduction; d["swizzle"] = c.swizzle; d["custom"] = c.custom;
                return d;
            };
            py::dict report;
            report["candidates"] = r.candidates;
            report["equal"] = r.equal;
            report["selected_us"] = r.selected_us;
            report["matched_us"] = r.matched_us;
            report["selected"] = config(r.selected);
            report["matched"] = config(r.matched);
            return report;
        }, py::arg("M"), py::arg("N"), py::arg("K"), py::arg("ldb"), py::arg("ldd"), py::arg("select_rows"))
        .def("bf16_nn_selected_config", [](GemmRunner& self, int M, int N, int K, int ldb, int ldd,
                                            int select_rows) {
            const GemmRunner::AlgoConfig c = self.bf16_nn_selected_config(M, N, K, ldb, ldd, select_rows);
            py::dict config;
            config["id"] = c.id;
            config["tile"] = c.tile;
            config["stages"] = c.stages;
            config["split_k"] = c.split_k;
            config["reduction"] = c.reduction;
            config["swizzle"] = c.swizzle;
            config["custom"] = c.custom;
            config["cluster"] = c.cluster;
            return config;
        }, py::arg("M"), py::arg("N"), py::arg("K"), py::arg("ldb"), py::arg("ldd"), py::arg("select_rows"))
        .def("bf16_nn_unsplit_config", [](GemmRunner& self, int M, int N, int K) {
            const GemmRunner::AlgoConfig c = self.bf16_nn_unsplit_config(M, N, K);
            py::dict config;
            config["id"] = c.id;
            config["tile"] = c.tile;
            config["stages"] = c.stages;
            config["split_k"] = c.split_k;
            config["reduction"] = c.reduction;
            config["swizzle"] = c.swizzle;
            config["custom"] = c.custom;
            config["cluster"] = c.cluster;
            return config;
        }, py::arg("M"), py::arg("N"), py::arg("K"))
        // The cached products on M rows with the algorithm the plain entry
        // runs for select_rows rows (gemm_runner.h).
        .def("fp16_nn_at", [](GemmRunner& self, uintptr_t A, uintptr_t B, uintptr_t D,
                              int M, int N, int K, int select_rows, uintptr_t stream) {
            self.fp16_nn_at(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K, select_rows, to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"), py::arg("M"), py::arg("N"), py::arg("K"),
           py::arg("select_rows"), py::arg("stream") = 0)
        .def("bf16_nn_at", [](GemmRunner& self, uintptr_t A, uintptr_t B, uintptr_t D,
                              int M, int N, int K, int select_rows, uintptr_t stream) {
            self.bf16_nn_at(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K, select_rows, to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"), py::arg("M"), py::arg("N"), py::arg("K"),
           py::arg("select_rows"), py::arg("stream") = 0)
        .def("fp8_nt_dev_at", [](GemmRunner& self, uintptr_t A, uintptr_t B, uintptr_t D,
                                 int M, int N, int K, uintptr_t d_scale_a, uintptr_t d_scale_b,
                                 int select_rows, uintptr_t stream) {
            self.fp8_nt_dev_at(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K,
                               reinterpret_cast<float*>(d_scale_a), reinterpret_cast<float*>(d_scale_b),
                               select_rows, to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"), py::arg("M"), py::arg("N"), py::arg("K"),
           py::arg("d_scale_a"), py::arg("d_scale_b"), py::arg("select_rows"), py::arg("stream") = 0)
        .def("fp8_descale_fp16_at", [](GemmRunner& self, uintptr_t A, uintptr_t B, uintptr_t D,
                                       int M, int N, int K, uintptr_t act_descale, uintptr_t w_descale,
                                       int select_rows, uintptr_t stream) {
            self.fp8_descale_fp16_at(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K,
                                     reinterpret_cast<float*>(act_descale), reinterpret_cast<float*>(w_descale),
                                     select_rows, to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"), py::arg("M"), py::arg("N"), py::arg("K"),
           py::arg("act_descale"), py::arg("w_descale"), py::arg("select_rows"), py::arg("stream") = 0)
        .def("fp8_nn_dev_at", [](GemmRunner& self, uintptr_t A, uintptr_t B, uintptr_t D,
                                 int M, int N, int K, uintptr_t d_scale_a, uintptr_t d_scale_b,
                                 int select_rows, uintptr_t stream) {
            self.fp8_nn_dev_at(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K,
                               reinterpret_cast<float*>(d_scale_a), reinterpret_cast<float*>(d_scale_b),
                               select_rows, to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"), py::arg("M"), py::arg("N"), py::arg("K"),
           py::arg("d_scale_a"), py::arg("d_scale_b"), py::arg("select_rows"), py::arg("stream") = 0)
        .def("fp8_nt_dev_fp16_at", [](GemmRunner& self, uintptr_t A, uintptr_t B, uintptr_t D,
                                      int M, int N, int K, uintptr_t d_scale_a, uintptr_t d_scale_b,
                                      int select_rows, uintptr_t stream) {
            self.fp8_nt_dev_fp16_at(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K,
                                    reinterpret_cast<float*>(d_scale_a), reinterpret_cast<float*>(d_scale_b),
                                    select_rows, to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"), py::arg("M"), py::arg("N"), py::arg("K"),
           py::arg("d_scale_a"), py::arg("d_scale_b"), py::arg("select_rows"), py::arg("stream") = 0)
        .def("at_config", [](GemmRunner& self, const std::string& kind, int M, int N, int K, int select_rows) {
            static const std::map<std::string, int> kinds{
                {"fp16_nn", GemmRunner::AT_FP16_NN}, {"bf16_nn", GemmRunner::AT_BF16_NN},
                {"fp8_nt_dev", GemmRunner::AT_FP8_NT_DEV}, {"fp8_descale_fp16", GemmRunner::AT_FP8_DESCALE_FP16},
                {"fp8_nt_dev_fp16", GemmRunner::AT_FP8_NT_DEV_FP16}, {"fp8_nn_dev", GemmRunner::AT_FP8_NN_DEV}};
            const auto k = kinds.find(kind);
            if (k == kinds.end()) throw std::invalid_argument("at_config: unknown kind " + kind);
            const GemmRunner::AlgoConfig c = self.at_config(k->second, M, N, K, select_rows);
            py::dict config;
            config["id"] = c.id;
            config["tile"] = c.tile;
            config["stages"] = c.stages;
            config["split_k"] = c.split_k;
            config["reduction"] = c.reduction;
            config["swizzle"] = c.swizzle;
            config["custom"] = c.custom;
            config["cluster"] = c.cluster;
            return config;
        }, py::arg("kind"), py::arg("M"), py::arg("N"), py::arg("K"), py::arg("select_rows"))
        .def("at_runs", [](GemmRunner& self, const std::string& kind, int M, int N, int K, int select_rows) {
            static const std::map<std::string, int> kinds{
                {"fp16_nn", GemmRunner::AT_FP16_NN}, {"bf16_nn", GemmRunner::AT_BF16_NN},
                {"fp8_nt_dev", GemmRunner::AT_FP8_NT_DEV}, {"fp8_descale_fp16", GemmRunner::AT_FP8_DESCALE_FP16},
                {"fp8_nt_dev_fp16", GemmRunner::AT_FP8_NT_DEV_FP16}, {"fp8_nn_dev", GemmRunner::AT_FP8_NN_DEV}};
            const auto k = kinds.find(kind);
            if (k == kinds.end()) throw std::invalid_argument("at_runs: unknown kind " + kind);
            return self.at_runs(k->second, M, N, K, select_rows);
        }, py::arg("kind"), py::arg("M"), py::arg("N"), py::arg("K"), py::arg("select_rows"))
        .def("at_match", [](GemmRunner& self, const std::string& kind, int M, int N, int K, int select_rows) {
            static const std::map<std::string, int> kinds{
                {"fp16_nn", GemmRunner::AT_FP16_NN}, {"bf16_nn", GemmRunner::AT_BF16_NN},
                {"fp8_nt_dev", GemmRunner::AT_FP8_NT_DEV}, {"fp8_descale_fp16", GemmRunner::AT_FP8_DESCALE_FP16},
                {"fp8_nt_dev_fp16", GemmRunner::AT_FP8_NT_DEV_FP16}, {"fp8_nn_dev", GemmRunner::AT_FP8_NN_DEV}};
            const auto k = kinds.find(kind);
            if (k == kinds.end()) throw std::invalid_argument("at_match: unknown kind " + kind);
            const GemmRunner::MatchReport r = self.at_match(k->second, M, N, K, select_rows);
            auto config = [](const GemmRunner::AlgoConfig& c) {
                py::dict d;
                d["id"] = c.id; d["tile"] = c.tile; d["stages"] = c.stages; d["split_k"] = c.split_k;
                d["reduction"] = c.reduction; d["swizzle"] = c.swizzle; d["custom"] = c.custom;
                return d;
            };
            py::dict report;
            report["candidates"] = r.candidates;
            report["equal"] = r.equal;
            report["selected_us"] = r.selected_us;
            report["matched_us"] = r.matched_us;
            report["selected"] = config(r.selected);
            report["matched"] = config(r.matched);
            return report;
        }, py::arg("kind"), py::arg("M"), py::arg("N"), py::arg("K"), py::arg("select_rows"))
        .def("bf16_nn_bias_f32", [](GemmRunner& self,
                                     uintptr_t A, uintptr_t B, uintptr_t D,
                                     uintptr_t bias, int M, int N, int K,
                                     uintptr_t stream) {
            self.bf16_nn_bias_f32(to_ptr(A), to_ptr(B), to_ptr(D), to_ptr(bias),
                                  M, N, K, to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"), py::arg("bias"),
           py::arg("M"), py::arg("N"), py::arg("K"), py::arg("stream") = 0)
        .def("bf16_nn_fp32", [](GemmRunner& self,
                                 uintptr_t A, uintptr_t B, uintptr_t D,
                                 int M, int N, int K, uintptr_t stream) {
            self.bf16_nn_fp32(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K, to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"),
           py::arg("M"), py::arg("N"), py::arg("K"), py::arg("stream") = 0)
        .def("bf16_nn_res", [](GemmRunner& self,
                                uintptr_t A, uintptr_t B, uintptr_t D,
                                int M, int N, int K, uintptr_t stream) {
            self.bf16_nn_res(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K, to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"),
           py::arg("M"), py::arg("N"), py::arg("K"), py::arg("stream") = 0)
        .def("bf16_nn_bias", [](GemmRunner& self,
                                 uintptr_t A, uintptr_t B, uintptr_t D, uintptr_t bias,
                                 int M, int N, int K, uintptr_t stream) {
            self.bf16_nn_bias(to_ptr(A), to_ptr(B), to_ptr(D), to_ptr(bias),
                               M, N, K, to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"), py::arg("bias"),
           py::arg("M"), py::arg("N"), py::arg("K"), py::arg("stream") = 0)
        .def("bf16_run", [](GemmRunner& self,
                                 uintptr_t A, uintptr_t B, uintptr_t D,
                                 int M, int N, int K, uintptr_t stream) {
            self.bf16_run(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K, to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"),
           py::arg("M"), py::arg("N"), py::arg("K"), py::arg("stream") = 0,
           "D = A(M,K) @ B(N,K)^T, no bias epilogue. Same B layout as bf16_nt_bias.")
        .def("bf16_nt_bias", [](GemmRunner& self,
                                 uintptr_t A, uintptr_t B, uintptr_t D, uintptr_t bias,
                                 int M, int N, int K, uintptr_t stream) {
            self.bf16_nt_bias(to_ptr(A), to_ptr(B), to_ptr(D), to_ptr(bias),
                               M, N, K, to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"), py::arg("bias"),
           py::arg("M"), py::arg("N"), py::arg("K"), py::arg("stream") = 0,
           "D(M,N) = A(M,K) @ B(N,K)^T + bias(N), B being an nn.Linear weight as "
           "stored. Same B layout as bf16_run, with the bias fused into the epilogue.")
        .def("bf16_nn_bias_gelu", [](GemmRunner& self,
                                      uintptr_t A, uintptr_t B, uintptr_t D, uintptr_t bias,
                                      int M, int N, int K, uintptr_t stream) {
            self.bf16_nn_bias_gelu(to_ptr(A), to_ptr(B), to_ptr(D), to_ptr(bias),
                                    M, N, K, to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"), py::arg("bias"),
           py::arg("M"), py::arg("N"), py::arg("K"), py::arg("stream") = 0)
        .def("bf16_nn_bias_res", [](GemmRunner& self,
                                     uintptr_t A, uintptr_t B, uintptr_t D, uintptr_t bias,
                                     int M, int N, int K, uintptr_t stream) {
            self.bf16_nn_bias_res(to_ptr(A), to_ptr(B), to_ptr(D), to_ptr(bias),
                                   M, N, K, to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"), py::arg("bias"),
           py::arg("M"), py::arg("N"), py::arg("K"), py::arg("stream") = 0)
        .def("fp8_run_dev", [](GemmRunner& self,
                                uintptr_t A, uintptr_t B, uintptr_t D,
                                int M, int N, int K,
                                uintptr_t d_scale_a, uintptr_t d_scale_b,
                                uintptr_t stream) {
            self.fp8_run_dev(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K,
                              reinterpret_cast<float*>(d_scale_a),
                              reinterpret_cast<float*>(d_scale_b), to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"),
           py::arg("M"), py::arg("N"), py::arg("K"),
           py::arg("d_scale_a"), py::arg("d_scale_b"), py::arg("stream") = 0)
        .def("fp8_nn_dev", [](GemmRunner& self,
                               uintptr_t A, uintptr_t B, uintptr_t D,
                               int M, int N, int K,
                               uintptr_t d_scale_a, uintptr_t d_scale_b,
                               uintptr_t stream) {
            self.fp8_nn_dev(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K,
                             reinterpret_cast<float*>(d_scale_a),
                             reinterpret_cast<float*>(d_scale_b), to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"),
           py::arg("M"), py::arg("N"), py::arg("K"),
           py::arg("d_scale_a"), py::arg("d_scale_b"), py::arg("stream") = 0)
        .def("fp8_nt_dev", [](GemmRunner& self,
                               uintptr_t A, uintptr_t B, uintptr_t D,
                               int M, int N, int K,
                               uintptr_t d_scale_a, uintptr_t d_scale_b,
                               uintptr_t stream) {
            self.fp8_nt_dev(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K,
                             reinterpret_cast<float*>(d_scale_a),
                             reinterpret_cast<float*>(d_scale_b), to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"),
           py::arg("M"), py::arg("N"), py::arg("K"),
           py::arg("d_scale_a"), py::arg("d_scale_b"), py::arg("stream") = 0)
        // FP8 no-transpose with FP16 output (row-major, device scale ptrs)
        .def("fp8_nn_dev_fp16", [](GemmRunner& self,
                                    uintptr_t A, uintptr_t B, uintptr_t D,
                                    int M, int N, int K,
                                    uintptr_t d_scale_a, uintptr_t d_scale_b,
                                    uintptr_t stream) {
            self.fp8_nn_dev_fp16(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K,
                                 reinterpret_cast<float*>(d_scale_a),
                                 reinterpret_cast<float*>(d_scale_b), to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"),
           py::arg("M"), py::arg("N"), py::arg("K"),
           py::arg("d_scale_a"), py::arg("d_scale_b"), py::arg("stream") = 0)
        // FP8 with device descale → FP16 (GemmRunner handle, matching pi05)
        .def("fp8_descale_fp16", [](GemmRunner& self,
                                     uintptr_t A, uintptr_t B, uintptr_t D,
                                     int M, int N, int K,
                                     uintptr_t act_descale, uintptr_t w_descale, uintptr_t stream) {
            self.fp8_descale_fp16(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K,
                                   reinterpret_cast<float*>(act_descale),
                                   reinterpret_cast<float*>(w_descale), to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"),
           py::arg("M"), py::arg("N"), py::arg("K"),
           py::arg("act_descale"), py::arg("w_descale"), py::arg("stream") = 0)
        // FP8 with an (N,K) weight and an FP16 output, device scales
        .def("fp8_nt_dev_fp16", [](GemmRunner& self, uintptr_t A, uintptr_t B, uintptr_t D,
                                   int M, int N, int K, uintptr_t d_scale_a, uintptr_t d_scale_b,
                                   uintptr_t stream) {
            self.fp8_nt_dev_fp16(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K,
                                 reinterpret_cast<float*>(d_scale_a), reinterpret_cast<float*>(d_scale_b),
                                 to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"), py::arg("M"), py::arg("N"), py::arg("K"),
           py::arg("d_scale_a"), py::arg("d_scale_b"), py::arg("stream") = 0)
        // FP8 GEMM with epilogues (matches pi05 cublaslt_fp8.cuh)
        .def("fp8_nn_bias", [](GemmRunner& self,
                                uintptr_t A, uintptr_t B, uintptr_t D, uintptr_t bias,
                                int M, int N, int K, float alpha, uintptr_t stream) {
            self.fp8_nn_bias(to_ptr(A), to_ptr(B), to_ptr(D), to_ptr(bias),
                              M, N, K, alpha, to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"), py::arg("bias"),
           py::arg("M"), py::arg("N"), py::arg("K"), py::arg("alpha") = 1.0f, py::arg("stream") = 0)
        .def("fp8_nn_bias_bf16", [](GemmRunner& self,
                                     uintptr_t A, uintptr_t B, uintptr_t D, uintptr_t bias,
                                     int M, int N, int K, float alpha, uintptr_t stream) {
            self.fp8_nn_bias_bf16(to_ptr(A), to_ptr(B), to_ptr(D), to_ptr(bias),
                                   M, N, K, alpha, to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"), py::arg("bias"),
           py::arg("M"), py::arg("N"), py::arg("K"), py::arg("alpha") = 1.0f, py::arg("stream") = 0)
        .def("fp8_nn_bias_res", [](GemmRunner& self,
                                    uintptr_t A, uintptr_t B, uintptr_t D, uintptr_t bias,
                                    int M, int N, int K, float alpha, uintptr_t stream) {
            self.fp8_nn_bias_res(to_ptr(A), to_ptr(B), to_ptr(D), to_ptr(bias),
                                  M, N, K, alpha, to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"), py::arg("bias"),
           py::arg("M"), py::arg("N"), py::arg("K"), py::arg("alpha") = 1.0f, py::arg("stream") = 0)
        .def("fp8_nn_gelu_bias", [](GemmRunner& self,
                                     uintptr_t A, uintptr_t B, uintptr_t D, uintptr_t bias,
                                     int M, int N, int K, float alpha, uintptr_t stream) {
            self.fp8_nn_gelu_bias(to_ptr(A), to_ptr(B), to_ptr(D), to_ptr(bias),
                                   M, N, K, alpha, to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"), py::arg("bias"),
           py::arg("M"), py::arg("N"), py::arg("K"), py::arg("alpha") = 1.0f, py::arg("stream") = 0)
        // Autotune
        .def("autotune_bf16_nn", [](GemmRunner& self,
                                     uintptr_t A, uintptr_t B, uintptr_t D,
                                     int M, int N, int K, int num_algos) {
            self.autotune_bf16_nn(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K, num_algos);
        }, py::arg("A"), py::arg("B"), py::arg("D"),
           py::arg("M"), py::arg("N"), py::arg("K"), py::arg("num_algos") = 16)
        .def("autotune_fp16_nn", [](GemmRunner& self,
                                     uintptr_t A, uintptr_t B, uintptr_t D,
                                     int M, int N, int K, int num_algos) {
            self.autotune_fp16_nn(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K, num_algos);
        }, py::arg("A"), py::arg("B"), py::arg("D"),
           py::arg("M"), py::arg("N"), py::arg("K"), py::arg("num_algos") = 16)
        .def("autotune_fp8_nn_dev", [](GemmRunner& self,
                                        uintptr_t A, uintptr_t B, uintptr_t D,
                                        int M, int N, int K,
                                        uintptr_t d_scale_a, uintptr_t d_scale_b,
                                        int num_algos) {
            self.autotune_fp8_nn_dev(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K,
                                      reinterpret_cast<float*>(d_scale_a),
                                      reinterpret_cast<float*>(d_scale_b), num_algos);
        }, py::arg("A"), py::arg("B"), py::arg("D"),
           py::arg("M"), py::arg("N"), py::arg("K"),
           py::arg("d_scale_a"), py::arg("d_scale_b"), py::arg("num_algos") = 16)
        .def("autotune_fp8_nt_dev", [](GemmRunner& self,
                                        uintptr_t A, uintptr_t B, uintptr_t D,
                                        int M, int N, int K,
                                        uintptr_t d_scale_a, uintptr_t d_scale_b,
                                        int num_algos) {
            self.autotune_fp8_nt_dev(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K,
                                      reinterpret_cast<float*>(d_scale_a),
                                      reinterpret_cast<float*>(d_scale_b), num_algos);
        }, py::arg("A"), py::arg("B"), py::arg("D"),
           py::arg("M"), py::arg("N"), py::arg("K"),
           py::arg("d_scale_a"), py::arg("d_scale_b"), py::arg("num_algos") = 16)
        .def("autotune_fp8_nn_dev_fp16", [](GemmRunner& self,
                                             uintptr_t A, uintptr_t B, uintptr_t D,
                                             int M, int N, int K,
                                             uintptr_t d_scale_a, uintptr_t d_scale_b,
                                             int num_algos) {
            self.autotune_fp8_nn_dev_fp16(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K,
                                           reinterpret_cast<float*>(d_scale_a),
                                           reinterpret_cast<float*>(d_scale_b), num_algos);
        }, py::arg("A"), py::arg("B"), py::arg("D"),
           py::arg("M"), py::arg("N"), py::arg("K"),
           py::arg("d_scale_a"), py::arg("d_scale_b"), py::arg("num_algos") = 16)
#ifdef ENABLE_NVFP4
        .def("fp4_nn_dev", [](GemmRunner& self,
                               uintptr_t A_fp4, uintptr_t SFA,
                               uintptr_t B_fp4, uintptr_t SFB,
                               uintptr_t D,
                               int M, int N, int K, uintptr_t stream) {
            self.fp4_nn_dev(to_ptr(A_fp4), to_ptr(SFA),
                             to_ptr(B_fp4), to_ptr(SFB),
                             to_ptr(D), M, N, K, to_stream(stream));
        }, py::arg("A_fp4"), py::arg("SFA"),
           py::arg("B_fp4"), py::arg("SFB"), py::arg("D"),
           py::arg("M"), py::arg("N"), py::arg("K"), py::arg("stream") = 0)
        .def("autotune_fp4_nn_dev", [](GemmRunner& self,
                                        uintptr_t A_fp4, uintptr_t SFA,
                                        uintptr_t B_fp4, uintptr_t SFB,
                                        uintptr_t D,
                                        int M, int N, int K, int num_algos) {
            self.autotune_fp4_nn_dev(to_ptr(A_fp4), to_ptr(SFA),
                                      to_ptr(B_fp4), to_ptr(SFB),
                                      to_ptr(D), M, N, K, num_algos);
        }, py::arg("A_fp4"), py::arg("SFA"),
           py::arg("B_fp4"), py::arg("SFB"), py::arg("D"),
           py::arg("M"), py::arg("N"), py::arg("K"), py::arg("num_algos") = 16)
#endif
    ;

    // ── Kernel functions ──
    // Norm
    m.def("rms_norm", [](uintptr_t x, uintptr_t weight, uintptr_t out,
                          int seq_len, int dim, float eps, uintptr_t stream) {
        rms_norm(typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(weight),
                 typed_ptr<__nv_bfloat16>(out), seq_len, dim, eps, to_stream(stream));
    }, py::arg("x"), py::arg("weight"), py::arg("out"),
       py::arg("seq_len"), py::arg("dim"), py::arg("eps") = 1e-6f, py::arg("stream") = 0);

    m.def("gemma3_rms_norm_bf16",
        [](uintptr_t x, long long x_stride, uintptr_t weight,
           uintptr_t out, long long out_stride,
           uintptr_t residual, long long res_stride,
           int rows, int rows_per_group, long long group_stride,
           int dim, float eps, uintptr_t stream) {
            gemma3_rms_norm_bf16(
                typed_ptr<__nv_bfloat16>(x), x_stride, typed_ptr<__nv_bfloat16>(weight),
                out ? typed_ptr<__nv_bfloat16>(out) : nullptr, out_stride,
                residual ? typed_ptr<__nv_bfloat16>(residual) : nullptr, res_stride,
                rows, rows_per_group, group_stride, dim, eps, to_stream(stream));
        },
        py::arg("x"), py::arg("x_stride"), py::arg("weight"),
        py::arg("out"), py::arg("out_stride"),
        py::arg("residual"), py::arg("res_stride"),
        py::arg("rows"), py::arg("rows_per_group"), py::arg("group_stride"),
        py::arg("dim"), py::arg("eps") = 1e-6f, py::arg("stream") = 0,
        "Gemma3 RMSNorm: y = bf16(fp32(x) * rsqrt(mean(fp32(x)^2) + eps) * (1 + fp32(w))). "
        "Rows may be strided; a non-zero residual is updated with HF's two roundings. "
        "Pass out = 0 or residual = 0 to skip one of the two stores.");

    m.def("gemma3_norm_gate_residual_v8_bf16",
        [](uintptr_t x, uintptr_t weight, uintptr_t gate, uintptr_t residual,
           int rows, int dim, float eps, uintptr_t stream) {
            gemma3_norm_gate_residual_v8_bf16(
                typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(weight),
                typed_ptr<__nv_bfloat16>(gate), typed_ptr<__nv_bfloat16>(residual),
                rows, dim, eps, to_stream(stream));
        },
        py::arg("x"), py::arg("weight"), py::arg("gate"), py::arg("residual"),
        py::arg("rows"), py::arg("dim"), py::arg("eps") = 1e-6f, py::arg("stream") = 0,
        "residual = bf16(residual + bf16(bf16(gemma3_norm(x)) * gate)), 8 columns per "
        "thread and contiguous rows. x and residual are (rows, dim); weight and gate "
        "are per-column, dim-wide. Three roundings, one per store; gate_mul_residual "
        "is not a substitute (it takes x directly with a single rounding).");

    m.def("gemma3_norm_gate_residual_ada_v8_bf16",
        [](uintptr_t x, uintptr_t weight, uintptr_t gate, uintptr_t residual,
           uintptr_t mod, uintptr_t out, int rows, int dim, float eps, uintptr_t stream) {
            gemma3_norm_gate_residual_ada_v8_bf16(
                typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(weight),
                typed_ptr<__nv_bfloat16>(gate), typed_ptr<__nv_bfloat16>(residual),
                typed_ptr<__nv_bfloat16>(mod), typed_ptr<__nv_bfloat16>(out),
                rows, dim, eps, to_stream(stream));
        },
        py::arg("x"), py::arg("weight"), py::arg("gate"), py::arg("residual"),
        py::arg("mod"), py::arg("out"), py::arg("rows"), py::arg("dim"),
        py::arg("eps") = 1e-6f, py::arg("stream") = 0,
        "residual = bf16(residual + bf16(bf16(norm(x)) * gate)), then "
        "out = bf16(residual * rsqrt(mean(residual^2) + eps) * (1 + mod[:dim]) + mod[dim:]), "
        "8 columns per thread over dim / 8 threads. One kernel rather than the "
        "gate-residual kernel plus ada_rms_norm: the reference reduces the second "
        "mean with this kernel's block shape, and the standalone entry reduces it "
        "in the strided order, which differs on a few elements in ten thousand.");
    m.def("gemma3_rms_norm_v8_bf16",
        [](uintptr_t x, long long x_stride, uintptr_t weight,
           uintptr_t out, long long out_stride, uintptr_t residual, long long res_stride,
           int rows, int rows_per_group, long long group_stride,
           int dim, float eps, uintptr_t stream) {
            gemma3_rms_norm_v8_bf16(typed_ptr<__nv_bfloat16>(x), x_stride,
                                    typed_ptr<__nv_bfloat16>(weight),
                                    out ? typed_ptr<__nv_bfloat16>(out) : nullptr, out_stride,
                                    residual ? typed_ptr<__nv_bfloat16>(residual) : nullptr, res_stride,
                                    rows, rows_per_group, group_stride, dim, eps, to_stream(stream));
        },
        py::arg("x"), py::arg("x_stride"), py::arg("weight"),
        py::arg("out"), py::arg("out_stride"), py::arg("residual"), py::arg("res_stride"),
        py::arg("rows"), py::arg("rows_per_group"), py::arg("group_stride"),
        py::arg("dim"), py::arg("eps") = 1e-6f, py::arg("stream") = 0,
        "Gemma3 RMSNorm over contiguous rows, 8 columns per thread. Same formula as "
        "gemma3_rms_norm_bf16 but a different summation order, so the two are not "
        "bit-comparable; pass residual = 0 or out = 0 to skip one of the stores. "
        "dim must be a multiple of 8.");

    m.def("res_ln_quant_v8_bf16",
        [](uintptr_t r, uintptr_t y, uintptr_t b, uintptr_t w, uintptr_t beta, uintptr_t xn,
           uintptr_t q, uintptr_t scale, int rows, int dim, float eps, uintptr_t stream) {
            res_ln_quant_v8_bf16(typed_ptr<__nv_bfloat16>(r),
                                 y ? typed_ptr<__nv_bfloat16>(y) : nullptr,
                                 b ? typed_ptr<__nv_bfloat16>(b) : nullptr,
                                 typed_ptr<__nv_bfloat16>(w), typed_ptr<__nv_bfloat16>(beta),
                                 xn ? typed_ptr<__nv_bfloat16>(xn) : nullptr,
                                 q ? typed_ptr<__nv_fp8_e4m3>(q) : nullptr,
                                 typed_ptr<float>(scale), rows, dim, eps, to_stream(stream));
        },
        py::arg("r"), py::arg("y"), py::arg("b"), py::arg("w"), py::arg("beta"), py::arg("xn"),
        py::arg("q"), py::arg("scale"), py::arg("rows"), py::arg("dim"),
        py::arg("eps") = 1e-6f, py::arg("stream") = 0,
        "residual add + LayerNorm + static FP8 quantize, one pass, one rounding per output. "
        "y == 0 skips the residual (and then b is unused); xn == 0 skips the normalised "
        "bf16 store; q == 0 skips the quantise.");

    m.def("gemma3_qk_norm_rope_v8_bf16",
        [](uintptr_t q, long long q_stride, int nhq, uintptr_t k, long long k_stride, int nhk,
           uintptr_t wq, uintptr_t wk, uintptr_t cosT, uintptr_t sinT,
           int seq, float eps, uintptr_t stream) {
            gemma3_qk_norm_rope_v8_bf16(typed_ptr<__nv_bfloat16>(q), q_stride, nhq,
                                        typed_ptr<__nv_bfloat16>(k), k_stride, nhk,
                                        typed_ptr<__nv_bfloat16>(wq), typed_ptr<__nv_bfloat16>(wk),
                                        typed_ptr<__nv_bfloat16>(cosT), typed_ptr<__nv_bfloat16>(sinT),
                                        seq, eps, to_stream(stream));
        },
        py::arg("q"), py::arg("q_stride"), py::arg("nhq"), py::arg("k"), py::arg("k_stride"),
        py::arg("nhk"), py::arg("wq"), py::arg("wk"), py::arg("cos"), py::arg("sin"),
        py::arg("seq"), py::arg("eps") = 1e-6f, py::arg("stream") = 0,
        "DM05: (1+w) RMSNorm then HF rotate-half RoPE, in place, over q and the cached k "
        "rows, head_dim 256, one warp per (row, head). Bit-identical to "
        "gemma3_rms_norm_v8_bf16 x2 + rope_hf_bf16 x2 but one launch instead of four.");

    m.def("gemma3_rms_norm_fp8_bf16",
        [](uintptr_t x, uintptr_t weight, uintptr_t out, uintptr_t a_scale,
           int rows, int dim, float eps, uintptr_t stream) {
            gemma3_rms_norm_fp8_bf16(typed_ptr<__nv_bfloat16>(x),
                                     typed_ptr<__nv_bfloat16>(weight),
                                     typed_ptr<__nv_fp8_e4m3>(out),
                                     reinterpret_cast<const float*>(a_scale),
                                     rows, dim, eps, to_stream(stream));
        },
        py::arg("x"), py::arg("weight"), py::arg("out"), py::arg("a_scale"),
        py::arg("rows"), py::arg("dim"), py::arg("eps") = 1e-6f, py::arg("stream") = 0,
        "Gemma3 RMSNorm writing a static per-tensor FP8 (e4m3) GEMM input directly. "
        "Byte-identical to quantize_fp8_static over the bf16 norm output, so the "
        "bf16 intermediate never has to be written. dim must be a multiple of 8.");

    m.def("linear_f32_in_bf16_out",
        [](uintptr_t x, uintptr_t W, uintptr_t b, uintptr_t out,
           int rows, int N, int K, uintptr_t stream) {
            flash_rt::kernels::linear_f32_in_bf16_out(
                reinterpret_cast<const float*>(x), reinterpret_cast<const float*>(W),
                reinterpret_cast<const float*>(b),
                reinterpret_cast<__nv_bfloat16*>(out), rows, N, K, to_stream(stream));
        },
        py::arg("x"), py::arg("W"), py::arg("b"), py::arg("out"),
        py::arg("rows"), py::arg("N"), py::arg("K"), py::arg("stream") = 0,
        "out[t, n] = bf16(sum_k x[t, k] * W[n, k] + b[n]), x/W/b fp32 and W stored "
        "(N, K). fp32 accumulate with no TF32; one thread per output element.");

    m.def("linear_bf16_in_f32_out",
        [](uintptr_t x, uintptr_t W, uintptr_t b, uintptr_t out,
           int rows, int N, int K, uintptr_t stream) {
            flash_rt::kernels::linear_bf16_in_f32_out(
                reinterpret_cast<const __nv_bfloat16*>(x),
                reinterpret_cast<const float*>(W), reinterpret_cast<const float*>(b),
                reinterpret_cast<float*>(out), rows, N, K, to_stream(stream));
        },
        py::arg("x"), py::arg("W"), py::arg("b"), py::arg("out"),
        py::arg("rows"), py::arg("N"), py::arg("K"), py::arg("stream") = 0,
        "out[t, n] = sum_k fp32(x[t, k]) * W[n, k] + b[n], x bf16 and the output "
        "fp32. fp32 accumulate with no TF32; one warp per output element.");

    m.def("resize_norm_u8_hwc_to_bf16_chw",
        [](uintptr_t in, uintptr_t out, int nv, int H, int W, int OH, int OW,
           uintptr_t stream) {
            flash_rt::kernels::resize_norm_u8_hwc_to_bf16_chw(
                reinterpret_cast<const uint8_t*>(in),
                reinterpret_cast<__nv_bfloat16*>(out), nv, H, W, OH, OW,
                to_stream(stream));
        },
        py::arg("in"), py::arg("out"), py::arg("nv"), py::arg("H"), py::arg("W"),
        py::arg("OH"), py::arg("OW"), py::arg("stream") = 0,
        "Bilinear resize of uint8 frames with OpenCV INTER_LINEAR arithmetic, then "
        "rescale and normalize to bf16: (nv, H, W, 3) uint8 HWC in, (nv, 3, OH, OW) "
        "bf16 CHW out, with (x - 127.5) / 127.5.");

    m.def("patch_im2col_nchw_bf16",
        [](uintptr_t in, uintptr_t out, int nv, int C, int H, int W, int P, uintptr_t stream) {
            patch_im2col_nchw_bf16(
                reinterpret_cast<const __nv_bfloat16*>(in),
                reinterpret_cast<__nv_bfloat16*>(out), nv, C, H, W, P, to_stream(stream));
        },
        py::arg("input"), py::arg("output"), py::arg("nv"), py::arg("C"),
        py::arg("H"), py::arg("W"), py::arg("P"), py::arg("stream") = 0,
        "bf16 NCHW patch im2col: (nv, C, H, W) to (nv*gh*gw, C*P*P), column order "
        "(c, kh, kw) to match conv.weight.reshape(out_ch, C*P*P), patches row-major. "
        "H and W must be multiples of P.");

    m.def("gemma3_rms_norm_nvfp4_swizzled",
        [](uintptr_t x, uintptr_t weight, uintptr_t cap, uintptr_t packed, uintptr_t sf,
           int rows, int dim, float eps, uintptr_t stream) {
            gemma3_rms_norm_nvfp4_swizzled(
                typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(weight),
                cap ? reinterpret_cast<const float*>(cap) : nullptr,
                reinterpret_cast<uint8_t*>(packed), reinterpret_cast<uint8_t*>(sf),
                rows, dim, eps, to_stream(stream));
        },
        py::arg("x"), py::arg("weight"), py::arg("cap"), py::arg("packed"), py::arg("sf"),
        py::arg("rows"), py::arg("dim"), py::arg("eps") = 1e-6f, py::arg("stream") = 0,
        "Gemma3 RMSNorm written straight into a clipped static NVFP4 GEMM input: "
        "e2m1 per 16-element group, UE4M3 swizzled block scales, per-group clip from "
        "cap (0 disables). dim must be a multiple of 16 with dim/8 <= 1024.");
    m.def("gemma3_rms_norm_nvfp4_sf_bytes", &gemma3_rms_norm_nvfp4_sf_bytes,
        py::arg("rows"), py::arg("dim"), "Bytes to allocate for the scale factors.");

    m.def("gelu_mul_bf16",
        [](uintptr_t gate, uintptr_t up, uintptr_t out, long long n, uintptr_t stream) {
            flash_rt::kernels::gelu_mul_bf16(
                reinterpret_cast<const __nv_bfloat16*>(gate),
                reinterpret_cast<const __nv_bfloat16*>(up),
                reinterpret_cast<__nv_bfloat16*>(out), n, to_stream(stream));
        },
        py::arg("gate"), py::arg("up"), py::arg("out"), py::arg("n"), py::arg("stream") = 0,
        "out = bf16(bf16(gelu_tanh(gate)) * up): the activation rounds to bf16 before "
        "the product and the product rounds again.");
    m.def("gelu_mul_quant_fp8_static_bf16",
        [](uintptr_t gate, uintptr_t up, uintptr_t act_scale, uintptr_t out,
           long long n, uintptr_t stream) {
            flash_rt::kernels::gelu_mul_quant_fp8_static_bf16(
                reinterpret_cast<const __nv_bfloat16*>(gate),
                reinterpret_cast<const __nv_bfloat16*>(up),
                reinterpret_cast<const float*>(act_scale),
                reinterpret_cast<__nv_fp8_e4m3*>(out), n, to_stream(stream));
        },
        py::arg("gate"), py::arg("up"), py::arg("act_scale"), py::arg("out"),
        py::arg("n"), py::arg("stream") = 0,
        "The same gated product written straight as a static FP8 e4m3 GEMM input; "
        "the bf16 product never reaches memory. n must be a multiple of 8.");

    m.def("ada_rms_norm",
        [](uintptr_t x, uintptr_t mod, uintptr_t out, int rows, int dim,
           float eps, uintptr_t stream) {
            ada_rms_norm(typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(mod),
                         typed_ptr<__nv_bfloat16>(out), rows, dim, eps, to_stream(stream));
        },
        py::arg("x"), py::arg("mod"), py::arg("out"), py::arg("rows"), py::arg("dim"),
        py::arg("eps") = 1e-6f, py::arg("stream") = 0,
        "Adaptive RMSNorm with one modulation shared by every row: mod is a 2*dim "
        "bfloat16 vector, scale at [0,dim) and shift at [dim,2*dim). No weight and "
        "no gate output; ada_rms_norm_style is the per-row styled variant.");

    m.def("bias_rms_norm_bf16", [](uintptr_t x, uintptr_t bias, uintptr_t weight,
                                    uintptr_t out, int seq_len, int dim,
                                    float eps, uintptr_t stream) {
        bias_rms_norm_bf16(typed_ptr<__nv_bfloat16>(x),
                           typed_ptr<__nv_bfloat16>(bias),
                           typed_ptr<__nv_bfloat16>(weight),
                           typed_ptr<__nv_bfloat16>(out),
                           seq_len, dim, eps, to_stream(stream));
    }, py::arg("x"), py::arg("bias"), py::arg("weight"), py::arg("out"),
       py::arg("seq_len"), py::arg("dim"), py::arg("eps") = 1e-6f, py::arg("stream") = 0);

#ifdef FLASHRT_ENABLE_LINGBOT_VA_SM89
    m.def("bias_rms_norm_bf16_q8", [](uintptr_t x, uintptr_t bias, uintptr_t weight,
                                      uintptr_t out, uintptr_t out_q8,
                                      int seq_len, int dim, float eps, float scale,
                                      uintptr_t stream) {
        bias_rms_norm_bf16_q8(typed_ptr<__nv_bfloat16>(x),
                              typed_ptr<__nv_bfloat16>(bias),
                              typed_ptr<__nv_bfloat16>(weight),
                              typed_ptr<__nv_bfloat16>(out),
                              reinterpret_cast<int8_t*>(out_q8),
                              seq_len, dim, eps, scale, to_stream(stream));
    }, py::arg("x"), py::arg("bias"), py::arg("weight"), py::arg("out"),
       py::arg("out_q8"), py::arg("seq_len"), py::arg("dim"),
       py::arg("eps") = 1e-6f, py::arg("scale") = 1.0f, py::arg("stream") = 0);

    m.def("quantize_i8_f16", [](uintptr_t k, uintptr_t v, uintptr_t k8, uintptr_t v16,
                                long n, float scale, uintptr_t stream) {
        quantize_i8_f16(reinterpret_cast<const void*>(k),
                        reinterpret_cast<const void*>(v),
                        reinterpret_cast<void*>(k8), reinterpret_cast<void*>(v16),
                        n, scale, to_stream(stream));
    }, py::arg("k"), py::arg("v"), py::arg("k8"), py::arg("v16"),
       py::arg("n"), py::arg("scale") = 1.0f, py::arg("stream") = 0);


#endif  // FLASHRT_ENABLE_LINGBOT_VA_SM89
    m.def("rms_norm_inplace", [](uintptr_t weight, uintptr_t x,
                                  int seq_len, int dim, float eps, uintptr_t stream) {
        rms_norm_inplace(typed_ptr<__nv_bfloat16>(weight),
                         typed_ptr<__nv_bfloat16>(x), seq_len, dim, eps, to_stream(stream));
    }, py::arg("weight"), py::arg("x"),
       py::arg("seq_len"), py::arg("dim"), py::arg("eps") = 1e-6f, py::arg("stream") = 0);

#ifdef FLASHRT_HAVE_MOLMOACT2
    // ── MolmoAct2 model-specific helpers (see csrc/kernels/molmoact2_kernels.cu) ──
    m.def("molmo_mul_bf16", [](uintptr_t a, uintptr_t b, uintptr_t out, int n,
                                uintptr_t stream, uintptr_t of8,
                                uintptr_t fscale) {
        return flash_rt::molmoact2::mul_bf16_out(
            to_ptr(a), to_ptr(b), to_ptr(out), n, to_stream(stream),
            to_ptr(of8), to_ptr(fscale));
    }, py::arg("a"), py::arg("b"), py::arg("out"), py::arg("n"),
       py::arg("stream") = 0, py::arg("of8") = 0,
       py::arg("fscale") = 0);

    m.def("molmo_rms_norm768_heads96",
          [](uintptr_t x, uintptr_t out, int rows, float eps, float eps_head,
             uintptr_t stream, int hm_rows, int hm_stride) {
        return flash_rt::molmoact2::rms_norm768_heads96(
            to_ptr(x), to_ptr(out), rows, eps, eps_head, to_stream(stream),
            hm_rows, hm_stride);
    }, py::arg("x"), py::arg("out"), py::arg("rows"), py::arg("eps"),
       py::arg("eps_head"), py::arg("stream") = 0, py::arg("hm_rows") = 0,
       py::arg("hm_stride") = 0);
    m.def("molmo_rms_norm768_ctx_warp",
          [](uintptr_t x, uintptr_t out, int rows, float eps, float eps_head,
             int heads, int hm_rows, int hm_stride, uintptr_t stream) {
        return flash_rt::molmoact2::rms_norm768_ctx_warp(
            to_ptr(x), to_ptr(out), rows, eps, eps_head, heads, hm_rows,
            hm_stride, to_stream(stream));
    }, py::arg("x"), py::arg("out"), py::arg("rows"), py::arg("eps"),
       py::arg("eps_head"), py::arg("heads"), py::arg("hm_rows") = 0,
       py::arg("hm_stride") = 0, py::arg("stream") = 0);
    m.def("molmo_rms_norm768_headmajor",
          [](uintptr_t x, uintptr_t out, int rows, float eps, int hm_rows,
             int hm_stride, uintptr_t stream) {
        return flash_rt::molmoact2::rms_norm768_headmajor(
            to_ptr(x), to_ptr(out), rows, eps, hm_rows, hm_stride,
            to_stream(stream));
    }, py::arg("x"), py::arg("out"), py::arg("rows"), py::arg("eps"),
       py::arg("hm_rows"), py::arg("hm_stride"), py::arg("stream") = 0);
    m.def("molmo_rms_norm_bf16",
          [](uintptr_t x, uintptr_t w, uintptr_t out, int rows, int dim,
             float eps, uintptr_t stream) {
        return flash_rt::molmoact2::rms_norm_bf16(
            to_ptr(x), to_ptr(w), to_ptr(out), rows, dim, eps,
            to_stream(stream));
    }, py::arg("x"), py::arg("w"), py::arg("out"), py::arg("rows"),
       py::arg("dim"), py::arg("eps") = 1e-6f, py::arg("stream") = 0);

    m.def("molmo_gate_residual_bf16",
          [](uintptr_t res, uintptr_t x, uintptr_t gate, int rows, int dim,
             uintptr_t stream) {
        return flash_rt::molmoact2::gate_residual_bf16(
            to_ptr(res), to_ptr(x), to_ptr(gate), rows, dim,
            to_stream(stream));
    }, py::arg("res"), py::arg("x"), py::arg("gate"), py::arg("rows"),
       py::arg("dim"), py::arg("stream") = 0);

    m.def("molmo_bias_rms_norm_bf16",
          [](uintptr_t x, uintptr_t bias, uintptr_t w, uintptr_t out,
             int rows, int heads, int hd, float eps, uintptr_t stream) {
              return flash_rt::molmoact2::bias_rms_norm_bf16(
                  reinterpret_cast<const void*>(x),
                  reinterpret_cast<const void*>(bias),
                  reinterpret_cast<const void*>(w),
                  reinterpret_cast<void*>(out), rows, heads, hd, eps,
                  reinterpret_cast<cudaStream_t>(stream));
          }, py::arg("x"), py::arg("bias"), py::arg("w"), py::arg("out"),
             py::arg("rows"), py::arg("heads"), py::arg("hd"), py::arg("eps"),
             py::arg("stream") = 0);
    m.def("molmo_skinny_qkv_split_bias",
          [](uintptr_t p, int splits, uintptr_t ags, uintptr_t wgs,
             uintptr_t bias, uintptr_t Q, uintptr_t K, uintptr_t V, int rows,
             int qd, int kd, int vd, uintptr_t stream) {
        return flash_rt::molmoact2::skinny_qkv_split_bias(
            to_ptr(p), splits, to_ptr(ags), to_ptr(wgs), to_ptr(bias),
            to_ptr(Q), to_ptr(K), to_ptr(V), rows, qd, kd, vd,
            to_stream(stream));
    }, py::arg("partials"), py::arg("splits"), py::arg("ags"),
       py::arg("wgs"), py::arg("bias"), py::arg("q"), py::arg("k"),
       py::arg("v"), py::arg("rows"), py::arg("qd"), py::arg("kd"),
       py::arg("vd"), py::arg("stream") = 0);
    m.def("molmo_skinny_gate_residual",
          [](uintptr_t p, int splits, uintptr_t ags, uintptr_t wgs,
             uintptr_t bias, uintptr_t res, uintptr_t gate, int rows, int dim,
             uintptr_t stream) {
        return flash_rt::molmoact2::skinny_gate_residual(
            to_ptr(p), splits, to_ptr(ags), to_ptr(wgs), to_ptr(bias),
            to_ptr(res), to_ptr(gate), rows, dim, to_stream(stream));
    }, py::arg("partials"), py::arg("splits"), py::arg("ags"),
       py::arg("wgs"), py::arg("bias"), py::arg("res"), py::arg("gate"),
       py::arg("rows"), py::arg("dim"), py::arg("stream") = 0);
    m.def("molmo_skinny_bias_rms_norm",
          [](uintptr_t p, int splits, uintptr_t ags, uintptr_t wgs,
             uintptr_t bias, uintptr_t out, int rows, int heads, int hd,
             float eps, uintptr_t stream) {
        return flash_rt::molmoact2::skinny_bias_rms_norm(
            to_ptr(p), splits, to_ptr(ags), to_ptr(wgs), to_ptr(bias),
            to_ptr(out), rows, heads, hd, eps, to_stream(stream));
    }, py::arg("partials"), py::arg("splits"), py::arg("ags"),
       py::arg("wgs"), py::arg("bias"), py::arg("out"), py::arg("rows"),
       py::arg("heads"), py::arg("hd"), py::arg("eps") = 1e-6f,
       py::arg("stream") = 0);
    m.def("molmo_skinny_silu_mul",
          [](uintptr_t pg, int sg, uintptr_t ags_g, uintptr_t wgs_g,
             uintptr_t pu, int su, uintptr_t ags_u, uintptr_t wgs_u,
             uintptr_t bg, uintptr_t bu, uintptr_t out, int rows, int dim,
             uintptr_t stream) {
        return flash_rt::molmoact2::skinny_silu_mul(
            to_ptr(pg), sg, to_ptr(ags_g), to_ptr(wgs_g), to_ptr(pu), su,
            to_ptr(ags_u), to_ptr(wgs_u), to_ptr(bg), to_ptr(bu),
            to_ptr(out), rows, dim, to_stream(stream));
    }, py::arg("pg"), py::arg("splits_g"), py::arg("ags_g"),
       py::arg("wgs_g"), py::arg("pu"), py::arg("splits_u"),
       py::arg("ags_u"), py::arg("wgs_u"), py::arg("bg"), py::arg("bu"),
       py::arg("out"), py::arg("rows"), py::arg("dim"),
       py::arg("stream") = 0);
    m.def("molmo_layer_norm_quant_fp8",
          [](uintptr_t x, uintptr_t w, uintptr_t b, uintptr_t out,
             uintptr_t scale, int rows, int dim, float eps,
             uintptr_t stream) {
        return flash_rt::molmoact2::layer_norm_quant_fp8(
            to_ptr(x), to_ptr(w), to_ptr(b), to_ptr(out), to_ptr(scale),
            rows, dim, eps, to_stream(stream));
    }, py::arg("x"), py::arg("w"), py::arg("b"), py::arg("out"),
       py::arg("scale"), py::arg("rows"), py::arg("dim"),
       py::arg("eps") = 1e-6f, py::arg("stream") = 0);
    m.def("molmo_reciprocal_f32",
          [](uintptr_t src, uintptr_t dst, int n, uintptr_t stream) {
        return flash_rt::molmoact2::reciprocal_f32(to_ptr(src), to_ptr(dst), n,
                                                   to_stream(stream));
    }, py::arg("src"), py::arg("dst"), py::arg("n"), py::arg("stream") = 0);
    m.def("molmo_bias_gelu_quant_fp8_vec",
          [](uintptr_t x, uintptr_t b, uintptr_t out, uintptr_t scale,
             int rows, int dim, uintptr_t stream) {
        return flash_rt::molmoact2::bias_gelu_quant_fp8_vec(
            to_ptr(x), to_ptr(b), to_ptr(out), to_ptr(scale), rows, dim,
            to_stream(stream));
    }, py::arg("x"), py::arg("b"), py::arg("out"), py::arg("scale"),
       py::arg("rows"), py::arg("dim"), py::arg("stream") = 0);
    m.def("molmo_bias_gelu_quant_fp8",
          [](uintptr_t x, uintptr_t b, uintptr_t out, uintptr_t scale,
             int rows, int dim, uintptr_t stream) {
        return flash_rt::molmoact2::bias_gelu_quant_fp8(
            to_ptr(x), to_ptr(b), to_ptr(out), to_ptr(scale), rows, dim,
            to_stream(stream));
    }, py::arg("x"), py::arg("b"), py::arg("out"), py::arg("scale"),
       py::arg("rows"), py::arg("dim"), py::arg("stream") = 0);
    m.def("molmo_qkv_split_bias_norm_rope",
          [](uintptr_t qkv, uintptr_t bias, uintptr_t qw, uintptr_t kw,
             uintptr_t cos_t, uintptr_t sin_t, uintptr_t Q, uintptr_t K,
             uintptr_t V, int rows, int qd, int kd, int vd, int nq, int nk,
             int hd, float eps, int has_bias, int has_rope,
             uintptr_t kf8, uintptr_t vf8, uintptr_t kscale,
             uintptr_t vscale, uintptr_t qf8, uintptr_t qscale,
             uintptr_t stream) {
        return flash_rt::molmoact2::qkv_split_bias_norm_rope(
            to_ptr(qkv), to_ptr(bias), to_ptr(qw), to_ptr(kw), to_ptr(cos_t),
            to_ptr(sin_t), to_ptr(Q), to_ptr(K), to_ptr(V), rows, qd, kd,
            vd, nq, nk, hd, eps, has_bias, has_rope, to_ptr(kf8),
            to_ptr(vf8), to_ptr(kscale), to_ptr(vscale), to_ptr(qf8),
            to_ptr(qscale), to_stream(stream));
    }, py::arg("qkv"), py::arg("bias"), py::arg("qw"), py::arg("kw"),
       py::arg("cos_t"), py::arg("sin_t"), py::arg("q"), py::arg("k"),
       py::arg("v"), py::arg("rows"), py::arg("qd"), py::arg("kd"),
       py::arg("vd"), py::arg("nq"), py::arg("nk"), py::arg("hd"),
       py::arg("eps") = 1e-6f, py::arg("has_bias") = 1,
       py::arg("has_rope") = 1, py::arg("kf8") = 0, py::arg("vf8") = 0,
       py::arg("kscale") = 0, py::arg("vscale") = 0, py::arg("qf8") = 0,
       py::arg("qscale") = 0, py::arg("stream") = 0);
    m.def("molmo_qkv_norm_rope_fp8_hd128",
          [](uintptr_t qkv, uintptr_t qw, uintptr_t kw, uintptr_t cos_t,
             uintptr_t sin_t, uintptr_t qf8, uintptr_t kf8, uintptr_t vf8,
             uintptr_t qscale, uintptr_t kscale, uintptr_t vscale, int rows,
             int nq, int nk, int vd, float eps, uintptr_t stream) {
        return flash_rt::molmoact2::qkv_norm_rope_fp8_hd128(
            to_ptr(qkv), to_ptr(qw), to_ptr(kw), to_ptr(cos_t), to_ptr(sin_t),
            to_ptr(qf8), to_ptr(kf8), to_ptr(vf8), to_ptr(qscale),
            to_ptr(kscale), to_ptr(vscale), rows, nq, nk, vd, eps,
            to_stream(stream));
    }, py::arg("qkv"), py::arg("qw"), py::arg("kw"), py::arg("cos_t"),
       py::arg("sin_t"), py::arg("qf8"), py::arg("kf8"), py::arg("vf8"),
       py::arg("qscale"), py::arg("kscale"), py::arg("vscale"),
       py::arg("rows"), py::arg("nq"), py::arg("nk"), py::arg("vd"),
       py::arg("eps") = 1e-6f, py::arg("stream") = 0);
    m.def("molmo_qkv_split_vec",
          [](uintptr_t qkv, uintptr_t Q, uintptr_t K, uintptr_t V, int rows,
             int qd, int kd, int vd, uintptr_t stream) {
        return flash_rt::molmoact2::qkv_split_vec(
            to_ptr(qkv), to_ptr(Q), to_ptr(K), to_ptr(V), rows, qd, kd, vd,
            to_stream(stream));
    }, py::arg("qkv"), py::arg("q"), py::arg("k"), py::arg("v"),
       py::arg("rows"), py::arg("qd"), py::arg("kd"), py::arg("vd"),
       py::arg("stream") = 0);
    m.def("molmo_qkv_split_bias",
          [](uintptr_t qkv, uintptr_t bias, uintptr_t Q, uintptr_t K,
             uintptr_t V, int seq, int qd, int kd, int vd, uintptr_t stream) {
        return flash_rt::molmoact2::qkv_split_bias(
            to_ptr(qkv), to_ptr(bias), to_ptr(Q), to_ptr(K), to_ptr(V),
            seq, qd, kd, vd, to_stream(stream));
    }, py::arg("qkv"), py::arg("bias"), py::arg("Q"), py::arg("K"),
       py::arg("V"), py::arg("seq"), py::arg("qd"), py::arg("kd"),
       py::arg("vd"), py::arg("stream") = 0);

    m.def("molmo_smallm_gemm_bias_res_bf16out",
        [](uintptr_t A, uintptr_t SFA, uintptr_t B, uintptr_t SFB,
           uintptr_t bias, uintptr_t C, uintptr_t D, int M, int N, int K,
           uintptr_t alpha, float beta, uintptr_t stream) {
            return flash_rt::kernels::molmo_smallm_gemm_bias_res_bf16out(
                to_ptr(A), to_ptr(SFA), to_ptr(B), to_ptr(SFB), to_ptr(bias),
                to_ptr(C), to_ptr(D), M, N, K, to_ptr(alpha), beta,
                to_stream(stream));
        },
        py::arg("A"), py::arg("SFA"), py::arg("B"), py::arg("SFB"),
        py::arg("bias"), py::arg("C"), py::arg("D"),
        py::arg("M"), py::arg("N"), py::arg("K"), py::arg("alpha"),
        py::arg("beta") = 0.0f, py::arg("stream") = 0);
    m.def("molmo_skinny_gate_residual_mod_rms768_quant_fp8",
        [](uintptr_t partials, int splits, uintptr_t ags, uintptr_t wgs,
           uintptr_t bias, uintptr_t res, uintptr_t gate, uintptr_t scale,
           uintptr_t shift, uintptr_t out, uintptr_t qscale, int rows,
           float eps, uintptr_t stream) {
            return flash_rt::molmoact2::skinny_gate_residual_mod_rms768_quant_fp8(
                to_ptr(partials), splits, to_ptr(ags), to_ptr(wgs),
                to_ptr(bias), to_ptr(res), to_ptr(gate), to_ptr(scale),
                to_ptr(shift), to_ptr(out), to_ptr(qscale), rows, eps,
                to_stream(stream));
        },
        py::arg("partials"), py::arg("splits"), py::arg("ags"),
        py::arg("wgs"), py::arg("bias"), py::arg("res"), py::arg("gate"),
        py::arg("scale"), py::arg("shift"), py::arg("out"),
        py::arg("qscale"), py::arg("rows"), py::arg("eps") = 1e-6f,
        py::arg("stream") = 0);
    m.def("molmo_mod_rms_norm_rows768_quant_fp8_exact",
        [](uintptr_t x, uintptr_t scale, uintptr_t shift, uintptr_t out,
           uintptr_t qscale, int rows, float eps, uintptr_t stream) {
            return flash_rt::molmoact2::mod_rms_norm_rows768_quant_fp8_exact(
                to_ptr(x), to_ptr(scale), to_ptr(shift), to_ptr(out),
                to_ptr(qscale), rows, eps, to_stream(stream));
        },
        py::arg("x"), py::arg("scale"), py::arg("shift"), py::arg("out"),
        py::arg("qscale"), py::arg("rows"), py::arg("eps"),
        py::arg("stream") = 0);
    m.def("molmo_mod_rms_norm_rows768_exact",
        [](uintptr_t x, uintptr_t scale, uintptr_t shift, uintptr_t out,
           int rows, float eps, uintptr_t stream) {
            return flash_rt::molmoact2::mod_rms_norm_rows768_exact(
                to_ptr(x), to_ptr(scale), to_ptr(shift), to_ptr(out), rows,
                eps, to_stream(stream));
        },
        py::arg("x"), py::arg("scale"), py::arg("shift"), py::arg("out"),
        py::arg("rows"), py::arg("eps"), py::arg("stream") = 0);
    m.def("molmo_bias_rms_norm_rows96_exact",
        [](uintptr_t x, uintptr_t bias, uintptr_t out, int rows, int heads,
           float eps, uintptr_t stream) {
            return flash_rt::molmoact2::bias_rms_norm_rows96_exact(
                to_ptr(x), to_ptr(bias), to_ptr(out), rows, heads, eps,
                to_stream(stream));
        },
        py::arg("x"), py::arg("bias"), py::arg("out"), py::arg("rows"),
        py::arg("heads"), py::arg("eps"), py::arg("stream") = 0);
    m.def("molmo_rms_norm_rows96_exact",
          [](uintptr_t x, uintptr_t out, int rows, float eps, uintptr_t stream) {
        return flash_rt::molmoact2::rms_norm_rows96_exact(
            to_ptr(x), to_ptr(out), rows, eps, to_stream(stream));
    }, py::arg("x"), py::arg("out"), py::arg("rows"), py::arg("eps"),
       py::arg("stream") = 0);
    m.def("molmo_rms_norm_rows_bf16",
          [](uintptr_t x, uintptr_t w, uintptr_t out, int rows, int dim,
             float eps, uintptr_t stream) {
        return flash_rt::molmoact2::rms_norm_rows_bf16(
            to_ptr(x), to_ptr(w), to_ptr(out), rows, dim, eps,
            to_stream(stream));
    }, py::arg("x"), py::arg("w"), py::arg("out"), py::arg("rows"),
       py::arg("dim"), py::arg("eps"), py::arg("stream") = 0);
    m.def("molmo_silu_mul_bias",
          [](uintptr_t g, uintptr_t u, uintptr_t bg, uintptr_t bu,
             uintptr_t out, int rows, int dim, uintptr_t stream) {
        return flash_rt::molmoact2::silu_mul_bias(
            to_ptr(g), to_ptr(u), to_ptr(bg), to_ptr(bu), to_ptr(out),
            rows, dim, to_stream(stream));
    }, py::arg("g"), py::arg("u"), py::arg("bg"), py::arg("bu"),
       py::arg("out"), py::arg("rows"), py::arg("dim"),
       py::arg("stream") = 0);

    m.def("action_swiglu_fp8",
          [](uintptr_t A, uintptr_t Wu, uintptr_t Wg, uintptr_t bu,
             uintptr_t bg, uintptr_t out, int M, int K, int N,
             float alpha_u, float alpha_g, uintptr_t stream) {
        return flash_rt::molmoact2::action_swiglu_fp8(
            to_ptr(A), to_ptr(Wu), to_ptr(Wg), to_ptr(bu), to_ptr(bg),
            to_ptr(out), M, K, N, alpha_u, alpha_g, to_stream(stream));
    }, py::arg("A"), py::arg("Wu"), py::arg("Wg"), py::arg("bu"),
       py::arg("bg"), py::arg("out"), py::arg("M"), py::arg("K"),
       py::arg("N"), py::arg("alpha_u"), py::arg("alpha_g"),
       py::arg("stream") = 0);

    // Action-expert persistent layer kernel. `params` holds the raw bytes of
    // flash_rt::molmoact2::ActionMkParams (built by the MolmoAct2 pipeline).
    m.def("molmo_action_mk_layers",
          [](py::bytes params, int grid, uintptr_t stream) {
        const std::string raw = params;
        if (raw.size() != sizeof(flash_rt::molmoact2::ActionMkParams)) return -1;
        flash_rt::molmoact2::ActionMkParams p;
        std::memcpy(&p, raw.data(), sizeof(p));
        return flash_rt::molmoact2::action_mk_layers(p, grid, to_stream(stream));
    }, py::arg("params"), py::arg("grid"), py::arg("stream") = 0);

    m.def("molmo_action_mk_max_grid", &flash_rt::molmoact2::action_mk_max_grid);

    m.def("molmo_action_mk_struct_sizes", []() {
        return py::make_tuple(
            sizeof(flash_rt::molmoact2::ActionMkLayer),
            sizeof(flash_rt::molmoact2::ActionMkScales),
            sizeof(flash_rt::molmoact2::ActionMkParams),
            flash_rt::molmoact2::action_mk_smem_bytes());
    });

    m.def("molmo_action_mk_pack_fp8",
          [](uintptr_t w, uintptr_t out, int N, int K, int kn, uintptr_t stream) {
        return flash_rt::molmoact2::action_mk_pack_fp8(
            to_ptr(w), to_ptr(out), N, K, kn, to_stream(stream));
    }, py::arg("w"), py::arg("out"), py::arg("N"), py::arg("K"),
       py::arg("kn"), py::arg("stream") = 0);

    m.def("molmo_gate_residual_bias",
          [](uintptr_t res, uintptr_t x, uintptr_t gate, uintptr_t bias,
             int rows, int dim, uintptr_t stream) {
        return flash_rt::molmoact2::gate_residual_bias(
            to_ptr(res), to_ptr(x), to_ptr(gate), to_ptr(bias), rows, dim,
            to_stream(stream));
    }, py::arg("res"), py::arg("x"), py::arg("gate"), py::arg("bias"),
       py::arg("rows"), py::arg("dim"), py::arg("stream") = 0);

    m.def("molmo_mod_rms_norm_quant_fp8",
          [](uintptr_t x, uintptr_t w, uintptr_t scale, uintptr_t shift,
             uintptr_t out, uintptr_t qscale, int rows, int dim, float eps,
             uintptr_t stream) {
        return flash_rt::molmoact2::mod_rms_norm_quant_fp8(
            to_ptr(x), to_ptr(w), to_ptr(scale), to_ptr(shift), to_ptr(out),
            to_ptr(qscale), rows, dim, eps, to_stream(stream));
    }, py::arg("x"), py::arg("w"), py::arg("scale"), py::arg("shift"),
       py::arg("out"), py::arg("qscale"), py::arg("rows"), py::arg("dim"),
       py::arg("eps") = 1e-6f, py::arg("stream") = 0);

    m.def("molmo_silu_mul_quant_fp8",
          [](uintptr_t g, uintptr_t u, uintptr_t bg, uintptr_t bu,
             uintptr_t out, uintptr_t qscale, int rows, int dim,
             uintptr_t stream) {
        return flash_rt::molmoact2::silu_mul_quant_fp8(
            to_ptr(g), to_ptr(u), to_ptr(bg), to_ptr(bu), to_ptr(out),
            to_ptr(qscale), rows, dim, to_stream(stream));
    }, py::arg("g"), py::arg("u"), py::arg("bg"), py::arg("bu"),
       py::arg("out"), py::arg("qscale"), py::arg("rows"), py::arg("dim"),
       py::arg("stream") = 0);

    m.def("molmo_cast_bf16_to_fp16",
          [](uintptr_t src, uintptr_t dst, int n, uintptr_t stream) {
        return flash_rt::molmoact2::cast_bf16_to_fp16(
            to_ptr(src), to_ptr(dst), n, to_stream(stream));
    }, py::arg("src"), py::arg("dst"), py::arg("n"), py::arg("stream") = 0);

    m.def("molmo_cast_fp16_to_bf16",
          [](uintptr_t src, uintptr_t dst, int n, uintptr_t stream) {
        return flash_rt::molmoact2::cast_fp16_to_bf16(
            to_ptr(src), to_ptr(dst), n, to_stream(stream));
    }, py::arg("src"), py::arg("dst"), py::arg("n"), py::arg("stream") = 0);

    m.def("molmo_silu_mul_bf16",
          [](uintptr_t g, uintptr_t u, uintptr_t out, int n, uintptr_t stream) {
        return flash_rt::molmoact2::silu_mul_bf16(
            to_ptr(g), to_ptr(u), to_ptr(out), n, to_stream(stream));
    }, py::arg("g"), py::arg("u"), py::arg("out"), py::arg("n"),
       py::arg("stream") = 0);

    m.def("molmo_bias_round_bf16",
          [](uintptr_t acc, uintptr_t bias, uintptr_t out, int rows, int dim,
             uintptr_t stream) {
        return flash_rt::molmoact2::bias_round_bf16(
            to_ptr(acc), to_ptr(bias), to_ptr(out), rows, dim,
            to_stream(stream));
    }, py::arg("acc"), py::arg("bias"), py::arg("out"), py::arg("rows"),
       py::arg("dim"), py::arg("stream") = 0);

    m.def("molmo_add_bias_bf16",
          [](uintptr_t x, uintptr_t bias, int rows, int dim, uintptr_t stream) {
        return flash_rt::molmoact2::add_bias_bf16(
            to_ptr(x), to_ptr(bias), rows, dim, to_stream(stream));
    }, py::arg("x"), py::arg("bias"), py::arg("rows"), py::arg("dim"),
       py::arg("stream") = 0);

    m.def("molmo_action_denorm_bf16",
          [](uintptr_t traj, uintptr_t out, uintptr_t q01, uintptr_t q99,
             uintptr_t mask, int rows, int stride, int act_dim,
             uintptr_t stream) {
        return flash_rt::molmoact2::action_denorm_bf16(
            to_ptr(traj), to_ptr(out), to_ptr(q01), to_ptr(q99),
            to_ptr(mask), rows, stride, act_dim, to_stream(stream));
    }, py::arg("traj"), py::arg("out"), py::arg("q01"), py::arg("q99"),
       py::arg("mask"), py::arg("rows"), py::arg("stride"),
       py::arg("act_dim"), py::arg("stream") = 0);

    m.def("molmo_qk_norm_rope_bf16",
          [](uintptr_t x, uintptr_t w, uintptr_t cos_t, uintptr_t sin_t,
             int S, int NH, int HD, float eps, int has_weight,
             uintptr_t stream) {
        return flash_rt::molmoact2::qk_norm_rope_bf16(
            to_ptr(x), to_ptr(w), to_ptr(cos_t), to_ptr(sin_t), S, NH, HD,
            eps, has_weight, to_stream(stream));
    }, py::arg("x"), py::arg("w"), py::arg("cos_table"),
       py::arg("sin_table"), py::arg("S"), py::arg("NH"), py::arg("HD"),
       py::arg("eps") = 1e-6f, py::arg("has_weight") = 1,
       py::arg("stream") = 0);

    m.def("molmo_pool_mean_bf16",
          [](uintptr_t feats, uintptr_t idx, uintptr_t out, int P, int I, int D,
             uintptr_t stream, uintptr_t of8, uintptr_t fscale) {
        return flash_rt::molmoact2::pool_mean_bf16(
            to_ptr(feats), to_ptr(idx), to_ptr(out), P, I, D,
            to_stream(stream), to_ptr(of8), to_ptr(fscale));
    }, py::arg("feats"), py::arg("idx"), py::arg("out"),
       py::arg("P"), py::arg("I"), py::arg("D"), py::arg("stream") = 0,
       py::arg("of8") = 0, py::arg("fscale") = 0);

    m.def("molmo_pool_attn_bf16",
          [](uintptr_t q, uintptr_t k, uintptr_t v, uintptr_t idx,
             uintptr_t out, int P, int I, int NH, int HD, float scale,
             uintptr_t stream, uintptr_t of8, uintptr_t fscale) {
        return flash_rt::molmoact2::pool_attn_bf16(
            to_ptr(q), to_ptr(k), to_ptr(v), to_ptr(idx), to_ptr(out),
            P, I, NH, HD, scale, to_stream(stream), to_ptr(of8),
            to_ptr(fscale));
    }, py::arg("q"), py::arg("k"), py::arg("v"), py::arg("idx"),
       py::arg("out"), py::arg("P"), py::arg("I"), py::arg("NH"),
       py::arg("HD"), py::arg("scale"), py::arg("stream") = 0,
       py::arg("of8") = 0, py::arg("fscale") = 0);
    m.def("molmo_concat2_quant_fp8",
          [](uintptr_t a, uintptr_t b, uintptr_t out, int rows, int cols_a,
             int cols_b, uintptr_t stream, uintptr_t of8,
             uintptr_t fscale) {
        return flash_rt::molmoact2::concat2_quant_fp8(
            to_ptr(a), to_ptr(b), to_ptr(out), rows, cols_a, cols_b,
            to_stream(stream), to_ptr(of8), to_ptr(fscale));
    }, py::arg("a"), py::arg("b"), py::arg("out"), py::arg("rows"),
       py::arg("cols_a"), py::arg("cols_b"), py::arg("stream") = 0,
       py::arg("of8") = 0, py::arg("fscale") = 0);

    m.def("molmo_mod_rms_norm_bf16",
          [](uintptr_t x, uintptr_t w, uintptr_t scale, uintptr_t shift,
             uintptr_t out, int rows, int dim, float eps, uintptr_t stream) {
        return flash_rt::molmoact2::mod_rms_norm_bf16(
            to_ptr(x), to_ptr(w), to_ptr(scale), to_ptr(shift), to_ptr(out),
            rows, dim, eps, to_stream(stream));
    }, py::arg("x"), py::arg("w"), py::arg("scale"), py::arg("shift"),
       py::arg("out"), py::arg("rows"), py::arg("dim"),
       py::arg("eps") = 1e-6f, py::arg("stream") = 0);

    m.def("molmo_state_discretize_f32",
          [](uintptr_t state, uintptr_t q01, uintptr_t q99, uintptr_t mask,
             uintptr_t zero_mask, uintptr_t ids, int D, int num_tokens,
             int base_id, uintptr_t stream) {
        return flash_rt::molmoact2::state_discretize_f32(
            to_ptr(state), to_ptr(q01), to_ptr(q99), to_ptr(mask),
            to_ptr(zero_mask), to_ptr(ids), D, num_tokens, base_id,
            to_stream(stream));
    }, py::arg("state"), py::arg("q01"), py::arg("q99"),
       py::arg("mask"), py::arg("zero_mask"), py::arg("ids"),
       py::arg("D"), py::arg("num_tokens"), py::arg("base_id"),
       py::arg("stream") = 0);

    m.def("molmo_mask_dims_bf16",
          [](uintptr_t x, int rows, int dim, int valid, uintptr_t stream) {
        return flash_rt::molmoact2::mask_dims_bf16(
            to_ptr(x), rows, dim, valid, to_stream(stream));
    }, py::arg("x"), py::arg("rows"), py::arg("dim"), py::arg("valid"),
       py::arg("stream") = 0);

    m.def("molmo_bias_round_add_bf16",
          [](uintptr_t acc, uintptr_t bias, uintptr_t add, uintptr_t out,
             int rows, int dim, uintptr_t stream) {
        return flash_rt::molmoact2::bias_round_add_bf16(
            to_ptr(acc), to_ptr(bias), to_ptr(add), to_ptr(out), rows, dim,
            to_stream(stream));
    }, py::arg("acc"), py::arg("bias"), py::arg("add"), py::arg("out"),
       py::arg("rows"), py::arg("dim"), py::arg("stream") = 0);
    m.def("molmo_resize_patchify_bf16",
          [](uintptr_t img, uintptr_t out, int H, int W, int C, int OH,
             int OW, int patch, uintptr_t stream, int out_stride) {
        return flash_rt::molmoact2::resize_patchify_bf16(
            to_ptr(img), to_ptr(out), H, W, C, OH, OW, patch,
            to_stream(stream), out_stride);
    }, py::arg("img"), py::arg("out"), py::arg("H"), py::arg("W"),
       py::arg("C"), py::arg("OH"), py::arg("OW"), py::arg("patch"),
       py::arg("stream") = 0, py::arg("out_stride") = 0);

    // MolmoAct2 bindings are compiled only with -DFLASHRT_ENABLE_MOLMOACT2=ON.
#endif  // FLASHRT_HAVE_MOLMOACT2
    m.def("layer_norm", [](uintptr_t x, uintptr_t weight, uintptr_t bias,
                            uintptr_t out, int seq_len, int dim, float eps, uintptr_t stream) {
        layer_norm(typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(weight),
                   typed_ptr<__nv_bfloat16>(bias), typed_ptr<__nv_bfloat16>(out),
                   seq_len, dim, eps, to_stream(stream));
    }, py::arg("x"), py::arg("weight"), py::arg("bias"), py::arg("out"),
       py::arg("seq_len"), py::arg("dim"), py::arg("eps") = 1e-6f, py::arg("stream") = 0);
#ifdef FLASHRT_ENABLE_LINGBOT_VA_SM89

    m.def("gated_residual_sstp_layer_norm_fp8_block128",
        [](uintptr_t residual, uintptr_t x, uintptr_t xbias, uintptr_t gate_ss_row,
           uintptr_t gate_tp, uintptr_t weight, uintptr_t bias, uintptr_t out,
           uintptr_t out_scale, int seq_len, int dim, float eps, uintptr_t stream) {
        gated_residual_sstp_layer_norm_fp8_block128(
            typed_ptr<__nv_bfloat16>(residual), typed_ptr<__nv_bfloat16>(x),
            typed_ptr<__nv_bfloat16>(xbias), reinterpret_cast<const float*>(gate_ss_row),
            reinterpret_cast<const float*>(gate_tp), typed_ptr<__nv_bfloat16>(weight),
            typed_ptr<__nv_bfloat16>(bias), reinterpret_cast<__nv_fp8_e4m3*>(out),
            reinterpret_cast<float*>(out_scale), seq_len, dim, eps, to_stream(stream));
    }, py::arg("residual"), py::arg("x"), py::arg("xbias"), py::arg("gate_ss_row"),
       py::arg("gate_tp"), py::arg("weight"), py::arg("bias"), py::arg("out"),
       py::arg("out_scale"), py::arg("seq_len"), py::arg("dim"),
       py::arg("eps") = 1e-6f, py::arg("stream") = 0,
       "Wan gated residual (sstp form) then layer_norm_fp8_block128 of the updated "
       "residual in one launch; bit-identical to the two launches.");

    m.def("layer_norm_fp8_block128",
        [](uintptr_t x, uintptr_t weight, uintptr_t bias, uintptr_t out,
           uintptr_t out_scale, int seq_len, int dim, float eps, uintptr_t stream) {
        layer_norm_fp8_block128(typed_ptr<__nv_bfloat16>(x),
                                typed_ptr<__nv_bfloat16>(weight),
                                typed_ptr<__nv_bfloat16>(bias),
                                reinterpret_cast<__nv_fp8_e4m3*>(out),
                                reinterpret_cast<float*>(out_scale),
                                seq_len, dim, eps, to_stream(stream));
    }, py::arg("x"), py::arg("weight"), py::arg("bias"), py::arg("out"),
       py::arg("out_scale"), py::arg("seq_len"), py::arg("dim"),
       py::arg("eps") = 1e-6f, py::arg("stream") = 0,
       "LayerNorm emitting FP8 with 128-wide per-token scales in one launch, "
       "bit-identical to layer_norm followed by "
       "fp8_per_token_block128_quant_bf16.");
#endif  // FLASHRT_ENABLE_LINGBOT_VA_SM89

    m.def("ada_rms_norm_style", [](uintptr_t x, uintptr_t weight, uintptr_t style,
                                    uintptr_t out, uintptr_t gate_out,
                                    int seq_len, int dim, float eps, uintptr_t stream) {
        ada_rms_norm_style(typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(weight),
                           typed_ptr<__nv_bfloat16>(style),
                           typed_ptr<__nv_bfloat16>(out), typed_ptr<__nv_bfloat16>(gate_out),
                           seq_len, dim, eps, to_stream(stream));
    }, py::arg("x"), py::arg("weight"), py::arg("style"),
       py::arg("out"), py::arg("gate_out"),
       py::arg("seq_len"), py::arg("dim"), py::arg("eps") = 1e-6f, py::arg("stream") = 0);

    // Fused Norm → FP8
    m.def("rms_norm_fp8", [](uintptr_t x, uintptr_t weight, uintptr_t out,
                              int seq_len, int dim, float eps,
                              uintptr_t d_scale, uintptr_t stream) {
        rms_norm_fp8(typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(weight),
                     typed_ptr<__nv_fp8_e4m3>(out), seq_len, dim, eps,
                     reinterpret_cast<const float*>(d_scale), to_stream(stream));
    }, py::arg("x"), py::arg("weight"), py::arg("out"),
       py::arg("seq_len"), py::arg("dim"), py::arg("eps") = 1e-6f,
       py::arg("d_scale") = 0, py::arg("stream") = 0);

    m.def("ada_rms_norm_style_fp8", [](uintptr_t x, uintptr_t weight, uintptr_t style,
                                        uintptr_t out, uintptr_t gate_out,
                                        int seq_len, int dim, float eps,
                                        uintptr_t d_scale, uintptr_t stream) {
        ada_rms_norm_style_fp8(typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(weight),
                               typed_ptr<__nv_bfloat16>(style),
                               typed_ptr<__nv_fp8_e4m3>(out), typed_ptr<__nv_bfloat16>(gate_out),
                               seq_len, dim, eps,
                               reinterpret_cast<const float*>(d_scale), to_stream(stream));
    }, py::arg("x"), py::arg("weight"), py::arg("style"),
       py::arg("out"), py::arg("gate_out"),
       py::arg("seq_len"), py::arg("dim"), py::arg("eps") = 1e-6f,
       py::arg("d_scale") = 0, py::arg("stream") = 0);

    m.def("residual_add_rms_norm_fp8", [](uintptr_t residual, uintptr_t x,
                                           uintptr_t weight, uintptr_t out,
                                           int seq_len, int dim, float eps,
                                           uintptr_t d_scale, uintptr_t stream) {
        residual_add_rms_norm_fp8(typed_ptr<__nv_bfloat16>(residual),
                                   typed_ptr<__nv_bfloat16>(x),
                                   typed_ptr<__nv_bfloat16>(weight),
                                   typed_ptr<__nv_fp8_e4m3>(out),
                                   seq_len, dim, eps,
                                   reinterpret_cast<const float*>(d_scale), to_stream(stream));
    }, py::arg("residual"), py::arg("x"), py::arg("weight"), py::arg("out"),
       py::arg("seq_len"), py::arg("dim"), py::arg("eps") = 1e-6f,
       py::arg("d_scale") = 0, py::arg("stream") = 0);

    m.def("residual_add_rms_norm", [](uintptr_t residual, uintptr_t x,
                                       uintptr_t weight, uintptr_t out,
                                       int seq_len, int dim, float eps, uintptr_t stream) {
        residual_add_rms_norm(typed_ptr<__nv_bfloat16>(residual),
                               typed_ptr<__nv_bfloat16>(x),
                               typed_ptr<__nv_bfloat16>(weight),
                               typed_ptr<__nv_bfloat16>(out),
                               seq_len, dim, eps, to_stream(stream));
    }, py::arg("residual"), py::arg("x"), py::arg("weight"), py::arg("out"),
       py::arg("seq_len"), py::arg("dim"), py::arg("eps") = 1e-6f, py::arg("stream") = 0);

    // Fused: residual_add + rms_norm with FP16 output (no quantize).
    m.def("residual_add_rms_norm_fp16", [](uintptr_t residual, uintptr_t x,
                                            uintptr_t weight, uintptr_t out,
                                            int seq_len, int dim, float eps,
                                            uintptr_t stream) {
        residual_add_rms_norm_fp16(reinterpret_cast<__half*>(residual),
                                    reinterpret_cast<const __half*>(x),
                                    reinterpret_cast<const __half*>(weight),
                                    reinterpret_cast<__half*>(out),
                                    seq_len, dim, eps, to_stream(stream));
    }, py::arg("residual"), py::arg("x"), py::arg("weight"), py::arg("out"),
       py::arg("seq_len"), py::arg("dim"), py::arg("eps") = 1e-6f, py::arg("stream") = 0);

    // Activation — GEGLU (tanh-approx GELU(gate) * up), not SiLU.
    m.def("gate_geglu", [](uintptr_t gate, uintptr_t up, uintptr_t out, int n, uintptr_t stream) {
        gate_geglu(typed_ptr<__nv_bfloat16>(gate), typed_ptr<__nv_bfloat16>(up),
                      typed_ptr<__nv_bfloat16>(out), n, to_stream(stream));
    }, py::arg("gate"), py::arg("up"), py::arg("out"), py::arg("n"), py::arg("stream") = 0);

    m.def("gate_geglu_fp16", [](uintptr_t gate, uintptr_t up, uintptr_t out, int n, uintptr_t stream) {
        gate_geglu_fp16(typed_ptr<__half>(gate), typed_ptr<__half>(up),
                           typed_ptr<__half>(out), n, to_stream(stream));
    }, py::arg("gate"), py::arg("up"), py::arg("out"), py::arg("n"), py::arg("stream") = 0);

    m.def("gelu_inplace", [](uintptr_t x, int n, uintptr_t stream) {
        gelu_inplace(typed_ptr<__nv_bfloat16>(x), n, to_stream(stream));
    }, py::arg("x"), py::arg("n"), py::arg("stream") = 0);

    // ── MelBandRoformer custom fused kernels (gated) ──
#ifdef FLASHRT_HAVE_MELBAND_ROFORMER
    m.def("mbr_qkv_split_rope", [](uintptr_t qkv, uintptr_t cosT, uintptr_t sinT,
            uintptr_t Q, uintptr_t K, uintptr_t V,
            int B, int T, int H, int D, uintptr_t stream) {
        flash_rt::mbr::qkv_split_rope(typed_ptr<__nv_bfloat16>(qkv),
            typed_ptr<float>(cosT), typed_ptr<float>(sinT),
            typed_ptr<__nv_bfloat16>(Q), typed_ptr<__nv_bfloat16>(K),
            typed_ptr<__nv_bfloat16>(V), B, T, H, D, to_stream(stream));
    }, py::arg("qkv"), py::arg("cosT"), py::arg("sinT"),
       py::arg("Q"), py::arg("K"), py::arg("V"),
       py::arg("B"), py::arg("T"), py::arg("H"), py::arg("D"), py::arg("stream") = 0);

    m.def("mbr_gated_attn_quant", [](uintptr_t o, uintptr_t gates, uintptr_t out_fp8,
            int B, int H, int T, int D, float scale, uintptr_t stream) {
        flash_rt::mbr::gated_attn_quant(typed_ptr<__nv_bfloat16>(o),
            typed_ptr<__nv_bfloat16>(gates), typed_ptr<__nv_fp8_e4m3>(out_fp8),
            B, H, T, D, scale, to_stream(stream));
    }, py::arg("o"), py::arg("gates"), py::arg("out_fp8"),
       py::arg("B"), py::arg("H"), py::arg("T"), py::arg("D"),
       py::arg("scale"), py::arg("stream") = 0);

    m.def("mbr_fp8_dequant_bf16", [](uintptr_t inp, float scale, uintptr_t out, int n, uintptr_t stream) {
        flash_rt::mbr::fp8_dequant_bf16(typed_ptr<__nv_fp8_e4m3>(inp), scale,
            typed_ptr<__nv_bfloat16>(out), n, to_stream(stream));
    }, py::arg("inp"), py::arg("scale"), py::arg("out"), py::arg("n"), py::arg("stream") = 0);

    m.def("mbr_resadd_rmsnorm_fp8_keepres", [](uintptr_t a, uintptr_t b, uintptr_t gamma,
            uintptr_t sum_out, uintptr_t norm_fp8, int M, int dim, float scale, uintptr_t stream) {
        flash_rt::mbr::resadd_rmsnorm_fp8_keepres(typed_ptr<__nv_bfloat16>(a),
            typed_ptr<__nv_bfloat16>(b), typed_ptr<__nv_bfloat16>(gamma),
            typed_ptr<__nv_bfloat16>(sum_out), typed_ptr<__nv_fp8_e4m3>(norm_fp8),
            M, dim, scale, to_stream(stream));
    }, py::arg("a"), py::arg("b"), py::arg("gamma"),
       py::arg("sum_out"), py::arg("norm_fp8"),
       py::arg("M"), py::arg("dim"), py::arg("scale"), py::arg("stream") = 0);

    m.def("mbr_fused_add_rmsnorm_bf16", [](uintptr_t a, uintptr_t b, uintptr_t gamma,
            uintptr_t out, int M, int dim, uintptr_t stream) {
        flash_rt::mbr::fused_add_rmsnorm_bf16(typed_ptr<__nv_bfloat16>(a),
            typed_ptr<__nv_bfloat16>(b), typed_ptr<__nv_bfloat16>(gamma),
            typed_ptr<__nv_bfloat16>(out), M, dim, to_stream(stream));
    }, py::arg("a"), py::arg("b"), py::arg("gamma"), py::arg("out"),
       py::arg("M"), py::arg("dim"), py::arg("stream") = 0);
#endif // FLASHRT_HAVE_MELBAND_ROFORMER

    // G7.11 — fused (bias + GELU(tanh)) in-place on bf16 (M, N) tensor.
    m.def("bias_gelu_inplace_bf16", [](uintptr_t x, uintptr_t bias,
                                         int M, int N, uintptr_t stream) {
        bias_gelu_inplace_bf16(typed_ptr<__nv_bfloat16>(x),
                                typed_ptr<__nv_bfloat16>(bias),
                                M, N, to_stream(stream));
    }, py::arg("x"), py::arg("bias"),
       py::arg("M"), py::arg("N"), py::arg("stream") = 0);

    m.def("gate_geglu_merged", [](uintptr_t merged, uintptr_t out,
                                   int seq, int half_dim, uintptr_t stream) {
        gate_geglu_merged(typed_ptr<__nv_bfloat16>(merged),
                              typed_ptr<__nv_bfloat16>(out), seq, half_dim, to_stream(stream));
    }, py::arg("merged"), py::arg("out"), py::arg("seq"), py::arg("half_dim"), py::arg("stream") = 0);

    m.def("gate_geglu_merged_fp8", [](uintptr_t merged, uintptr_t out,
                                       int seq, int half_dim,
                                       uintptr_t d_scale, uintptr_t stream) {
        gate_geglu_merged_fp8(typed_ptr<__nv_bfloat16>(merged),
                                  typed_ptr<__nv_fp8_e4m3>(out), seq, half_dim,
                                  reinterpret_cast<const float*>(d_scale), to_stream(stream));
    }, py::arg("merged"), py::arg("out"), py::arg("seq"), py::arg("half_dim"),
       py::arg("d_scale") = 0, py::arg("stream") = 0);

    // RoPE
    m.def("rope_apply", [](uintptr_t rope_weights, uintptr_t Q, uintptr_t K,
                            int seq_len, int num_heads, int head_dim, uintptr_t stream) {
        rope_apply(typed_ptr<__nv_bfloat16>(rope_weights),
                   typed_ptr<__nv_bfloat16>(Q), typed_ptr<__nv_bfloat16>(K),
                   seq_len, num_heads, head_dim, to_stream(stream));
    }, py::arg("rope_weights"), py::arg("Q"), py::arg("K"),
       py::arg("seq_len"), py::arg("num_heads"), py::arg("head_dim"), py::arg("stream") = 0);

    m.def("qkv_split", [](uintptr_t qkv, uintptr_t Q, uintptr_t K, uintptr_t V,
                           int seq, int q_dim, int k_dim, int v_dim, uintptr_t stream) {
        qkv_split(typed_ptr<__nv_bfloat16>(qkv),
                   typed_ptr<__nv_bfloat16>(Q), typed_ptr<__nv_bfloat16>(K),
                   typed_ptr<__nv_bfloat16>(V), seq, q_dim, k_dim, v_dim, to_stream(stream));
    }, py::arg("qkv"), py::arg("Q"), py::arg("K"), py::arg("V"),
       py::arg("seq"), py::arg("q_dim"), py::arg("k_dim"), py::arg("v_dim"), py::arg("stream") = 0);

    m.def("qkv_split_fp16", [](uintptr_t qkv, uintptr_t Q, uintptr_t K, uintptr_t V,
                                int seq, int q_dim, int k_dim, int v_dim, uintptr_t stream) {
        qkv_split_fp16(typed_ptr<__half>(qkv),
                        typed_ptr<__half>(Q), typed_ptr<__half>(K),
                        typed_ptr<__half>(V), seq, q_dim, k_dim, v_dim, to_stream(stream));
    }, py::arg("qkv"), py::arg("Q"), py::arg("K"), py::arg("V"),
       py::arg("seq"), py::arg("q_dim"), py::arg("k_dim"), py::arg("v_dim"), py::arg("stream") = 0);

    m.def("rope_hf_bf16",
        [](uintptr_t x, long long row_stride, int heads, int dim,
           uintptr_t cos_tab, uintptr_t sin_tab, int seq, uintptr_t stream) {
            rope_hf_bf16(typed_ptr<__nv_bfloat16>(x), row_stride, heads, dim,
                         typed_ptr<__nv_bfloat16>(cos_tab), typed_ptr<__nv_bfloat16>(sin_tab),
                         seq, to_stream(stream));
        },
        py::arg("x"), py::arg("row_stride"), py::arg("heads"), py::arg("dim"),
        py::arg("cos_table"), py::arg("sin_table"), py::arg("seq"), py::arg("stream") = 0,
        "HuggingFace rotate_half RoPE in place, with HF's intermediate bf16 roundings "
        "on each product and full-width [seq, dim] cos/sin tables. Rows may be strided "
        "so per-head slices of a fused QKV buffer rotate in place.");

    m.def("qkv_split_rope", [](uintptr_t qkv, uintptr_t rope_weights,
                                 uintptr_t Q, uintptr_t K, uintptr_t V,
                                 int seq, int q_dim, int k_dim, int v_dim,
                                 int head_dim, uintptr_t stream) {
        qkv_split_rope(typed_ptr<__nv_bfloat16>(qkv), typed_ptr<__nv_bfloat16>(rope_weights),
                        typed_ptr<__nv_bfloat16>(Q), typed_ptr<__nv_bfloat16>(K),
                        typed_ptr<__nv_bfloat16>(V),
                        seq, q_dim, k_dim, v_dim, head_dim, to_stream(stream));
    }, py::arg("qkv"), py::arg("rope_weights"),
       py::arg("Q"), py::arg("K"), py::arg("V"),
       py::arg("seq"), py::arg("q_dim"), py::arg("k_dim"), py::arg("v_dim"),
       py::arg("head_dim"), py::arg("stream") = 0);

    // QKV split + RoPE with a runtime device K/V-cache row offset (devpos).
    // K/V are cache BASE pointers; row written = devpos[0] + token index.
    m.def("qkv_split_rope_devpos", [](uintptr_t qkv, uintptr_t rope_weights,
                                       uintptr_t Q, uintptr_t K, uintptr_t V,
                                       uintptr_t devpos,
                                       int seq, int q_dim, int k_dim, int v_dim,
                                       int head_dim, uintptr_t stream) {
        qkv_split_rope_devpos(typed_ptr<__nv_bfloat16>(qkv),
                              typed_ptr<__nv_bfloat16>(rope_weights),
                              typed_ptr<__nv_bfloat16>(Q), typed_ptr<__nv_bfloat16>(K),
                              typed_ptr<__nv_bfloat16>(V),
                              typed_ptr<int>(devpos),
                              seq, q_dim, k_dim, v_dim, head_dim, to_stream(stream));
    }, py::arg("qkv"), py::arg("rope_weights"),
       py::arg("Q"), py::arg("K"), py::arg("V"), py::arg("devpos"),
       py::arg("seq"), py::arg("q_dim"), py::arg("k_dim"), py::arg("v_dim"),
       py::arg("head_dim"), py::arg("stream") = 0);

    // Elementwise
    m.def("gate_mul_residual", [](uintptr_t residual, uintptr_t x, uintptr_t gate, int n, uintptr_t stream) {
        gate_mul_residual(typed_ptr<__nv_bfloat16>(residual),
                          typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(gate), n, to_stream(stream));
    }, py::arg("residual"), py::arg("x"), py::arg("gate"), py::arg("n"), py::arg("stream") = 0);

    m.def("bias_residual", [](uintptr_t residual, uintptr_t x, uintptr_t bias,
                               int seq_len, int dim, uintptr_t stream) {
        bias_residual(typed_ptr<__nv_bfloat16>(residual),
                      typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(bias),
                      seq_len, dim, to_stream(stream));
    }, py::arg("residual"), py::arg("x"), py::arg("bias"),
       py::arg("seq_len"), py::arg("dim"), py::arg("stream") = 0);

#ifdef FLASHRT_HAVE_VLA_JEPA
    m.def("vla_action_postprocess", [](uintptr_t actions, uintptr_t out,
                                   uintptr_t amin, uintptr_t amax, int rows,
                                   int cols, int gripper_dim,
                                   float gripper_threshold, uintptr_t stream) {
        flash_rt::kernels::vla_action_postprocess(typed_ptr<__nv_bfloat16>(actions),
                           reinterpret_cast<float*>(out),
                           reinterpret_cast<const float*>(amin),
                           reinterpret_cast<const float*>(amax),
                           rows, cols, gripper_dim, gripper_threshold,
                           to_stream(stream));
    }, py::arg("actions"), py::arg("out"), py::arg("action_min"),
       py::arg("action_max"), py::arg("rows"), py::arg("cols"),
       py::arg("gripper_dim"), py::arg("gripper_threshold"),
       py::arg("stream") = 0);

    // VLA-JEPA boundary preprocessing (repository-native replacements for the
    // torch area/bicubic resizes, normalize, patchify and state normalization
    // that used to run as ATen kernels inside the captured graph).
    m.def("vla_frames_area_resize", [](uintptr_t frames, uintptr_t out,
                                       uintptr_t ybounds, uintptr_t xbounds,
                                       int views, int H, int W, int C, int oh,
                                       int ow, uintptr_t stream) {
        flash_rt::kernels::vla_frames_area_resize(
            reinterpret_cast<const uint8_t*>(frames),
            reinterpret_cast<float*>(out),
            reinterpret_cast<const void*>(ybounds),
            reinterpret_cast<const void*>(xbounds), views, H, W, C, oh, ow,
            to_stream(stream));
    }, py::arg("frames"), py::arg("out"), py::arg("ybounds"),
       py::arg("xbounds"), py::arg("views"), py::arg("H"), py::arg("W"),
       py::arg("C"), py::arg("oh"), py::arg("ow"), py::arg("stream") = 0);

    m.def("vla_frames_bicubic_resize", [](uintptr_t src, uintptr_t out, int n,
                                          int ih, int iw, int oh, int ow,
                                          uintptr_t stream) {
        flash_rt::kernels::vla_frames_bicubic_resize(reinterpret_cast<const float*>(src),
                                  reinterpret_cast<float*>(out), n, ih, iw, oh,
                                  ow, to_stream(stream));
    }, py::arg("src"), py::arg("out"), py::arg("n"), py::arg("ih"),
       py::arg("iw"), py::arg("oh"), py::arg("ow"), py::arg("stream") = 0);

    m.def("vla_frames_bicubic_patchify", [](uintptr_t src, uintptr_t out, int views,
                                            int C, int ih, int iw, int oh, int ow,
                                            int tps, int ps, int merge, float mean,
                                            float std_, uintptr_t stream) {
        return flash_rt::kernels::vla_frames_bicubic_patchify(
            reinterpret_cast<const float*>(src), typed_ptr<__nv_bfloat16>(out), views, C,
            ih, iw, oh, ow, tps, ps, merge, mean, std_, to_stream(stream));
    }, py::arg("src"), py::arg("out"), py::arg("views"), py::arg("C"),
       py::arg("ih"), py::arg("iw"), py::arg("oh"), py::arg("ow"), py::arg("tps"),
       py::arg("ps"), py::arg("merge"), py::arg("mean"), py::arg("std"),
       py::arg("stream") = 0,
       "bicubic resize + patchify in one launch; False if the geometry is not instantiated.");

    m.def("vla_frames_patchify", [](uintptr_t src, uintptr_t out, int views,
                                    int C, int H, int W, int tps, int ps,
                                    int merge, float mean, float std_,
                                    uintptr_t stream) {
        flash_rt::kernels::vla_frames_patchify(reinterpret_cast<const float*>(src),
                            typed_ptr<__nv_bfloat16>(out), views, C, H, W, tps,
                            ps, merge, mean, std_, to_stream(stream));
    }, py::arg("src"), py::arg("out"), py::arg("views"), py::arg("C"),
       py::arg("H"), py::arg("W"), py::arg("tps"), py::arg("ps"),
       py::arg("merge"), py::arg("mean"), py::arg("std"),
       py::arg("stream") = 0);

    m.def("vla_state_normalize", [](uintptr_t raw, uintptr_t mean, uintptr_t std_,
                                    float eps, int n, uintptr_t out,
                                    uintptr_t stream) {
        flash_rt::kernels::vla_state_normalize(reinterpret_cast<const float*>(raw),
                            reinterpret_cast<const float*>(mean),
                            reinterpret_cast<const float*>(std_), eps, n,
                            typed_ptr<__nv_bfloat16>(out), to_stream(stream));
    }, py::arg("raw"), py::arg("mean"), py::arg("std"), py::arg("eps"),
       py::arg("n"), py::arg("out"), py::arg("stream") = 0);

    m.def("vla_dit_step_rows", [](uintptr_t x, uintptr_t head, uintptr_t pos, int head_rows,
                                  int act_rows, int dim, uintptr_t stream) {
        return flash_rt::kernels::vla_dit_step_rows(
            typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(head), typed_ptr<__nv_bfloat16>(pos),
            head_rows, act_rows, dim, to_stream(stream));
    }, py::arg("x"), py::arg("head"), py::arg("pos"), py::arg("head_rows"), py::arg("act_rows"),
       py::arg("dim"), py::arg("stream") = 0);

#endif  // FLASHRT_HAVE_VLA_JEPA

    m.def("residual_add", [](uintptr_t residual, uintptr_t x, int n,
                             uintptr_t stream, bool include_tail) {
        residual_add(typed_ptr<__nv_bfloat16>(residual),
                     typed_ptr<__nv_bfloat16>(x), n, to_stream(stream),
                     include_tail);
    }, py::arg("residual"), py::arg("x"), py::arg("n"), py::arg("stream") = 0,
       py::arg("include_tail") = false);

    // Bias add over the leading `cols` columns of a row of stride `ld`. The row
    // is allowed to be wider than the bias, which add_bias_bf16 does not cover.
    m.def("add_bias_rows_bf16", [](uintptr_t x, long long ld, uintptr_t bias,
                                   long long rows, int cols, uintptr_t stream) {
        add_bias_rows_bf16(typed_ptr<__nv_bfloat16>(x), ld, typed_ptr<__nv_bfloat16>(bias),
                           rows, cols, to_stream(stream));
    }, py::arg("x"), py::arg("ld"), py::arg("bias"), py::arg("rows"), py::arg("cols"),
       py::arg("stream") = 0);

    // fp32 flow/ODE step ops: x += v * dt, x[r,c] *= m[c], and the copying form
    // of the latter with a nullable mask.
    m.def("axpy_f32", [](uintptr_t x, uintptr_t v, float dt, int n, uintptr_t stream) {
        axpy_f32(typed_ptr<float>(x), typed_ptr<float>(v), dt, n, to_stream(stream));
    }, py::arg("x"), py::arg("v"), py::arg("dt"), py::arg("n"), py::arg("stream") = 0);

    m.def("mul_cols_f32", [](uintptr_t x, uintptr_t m, long long rows, int cols, uintptr_t stream) {
        mul_cols_f32(typed_ptr<float>(x), typed_ptr<float>(m), rows, cols, to_stream(stream));
    }, py::arg("x"), py::arg("m"), py::arg("rows"), py::arg("cols"), py::arg("stream") = 0);

    m.def("copy_scaled_cols_f32", [](uintptr_t dst, uintptr_t src, uintptr_t m,
                                     long long rows, int cols, uintptr_t stream) {
        copy_scaled_cols_f32(typed_ptr<float>(dst), typed_ptr<float>(src),
                             m ? typed_ptr<float>(m) : nullptr, rows, cols, to_stream(stream));
    }, py::arg("dst"), py::arg("src"), py::arg("m"), py::arg("rows"), py::arg("cols"),
       py::arg("stream") = 0,
       "dst[r, c] = m ? src[r, c] * m[c] : src[r, c]; pass m = 0 for a plain copy.");

#ifdef ENABLE_PI05_SDE
    // Stochastic denoising step: x += a + (*sigma) * eps, bit-identical to
    // residual_add when *sigma == 0 (device-side sigma, graph-safe).
    m.def("pi05_sde_residual_add", [](uintptr_t x, uintptr_t a, uintptr_t eps, uintptr_t sigma, int n,
                                 uintptr_t stream) {
        return flash_rt::pi05_sde_residual_add(typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(a),
                                          typed_ptr<__nv_bfloat16>(eps), typed_ptr<float>(sigma), n,
                                          to_stream(stream));
    }, py::arg("x"), py::arg("a"), py::arg("eps"), py::arg("sigma"), py::arg("n"), py::arg("stream") = 0);
#endif

    // G6.7: residual += (x + bias) * gate. Replaces add_bias + gate_mul_residual chain.
    m.def("bias_gate_mul_residual_bf16",
          [](uintptr_t residual, uintptr_t x, uintptr_t bias, uintptr_t gate,
             int seq_len, int dim, uintptr_t stream) {
        bias_gate_mul_residual_bf16(typed_ptr<__nv_bfloat16>(residual),
                                     typed_ptr<__nv_bfloat16>(x),
                                     typed_ptr<__nv_bfloat16>(bias),
                                     typed_ptr<__nv_bfloat16>(gate),
                                     seq_len, dim, to_stream(stream));
    }, py::arg("residual"), py::arg("x"), py::arg("bias"), py::arg("gate"),
       py::arg("seq_len"), py::arg("dim"), py::arg("stream") = 0);

    m.def("cfg_combine_into_residual",
          [](uintptr_t residual, uintptr_t v_cond, uintptr_t v_uncond,
             float beta, int n, uintptr_t stream) {
        cfg_combine_into_residual(typed_ptr<__nv_bfloat16>(residual),
                                  typed_ptr<__nv_bfloat16>(v_cond),
                                  typed_ptr<__nv_bfloat16>(v_uncond),
                                  beta, n, to_stream(stream));
    }, py::arg("residual"), py::arg("v_cond"), py::arg("v_uncond"),
       py::arg("beta"), py::arg("n"), py::arg("stream") = 0);

    // Fusion
    m.def("gate_residual_ada_norm_fp8", [](uintptr_t residual, uintptr_t x,
                                            uintptr_t gate, uintptr_t weight,
                                            uintptr_t style,
                                            uintptr_t out, uintptr_t gate_out,
                                            int seq_len, int dim, float eps,
                                            uintptr_t d_scale, uintptr_t stream) {
        gate_residual_ada_norm_fp8(typed_ptr<__nv_bfloat16>(residual),
                                    typed_ptr<__nv_bfloat16>(x),
                                    typed_ptr<__nv_bfloat16>(gate),
                                    typed_ptr<__nv_bfloat16>(weight),
                                    typed_ptr<__nv_bfloat16>(style),
                                    typed_ptr<__nv_fp8_e4m3>(out),
                                    typed_ptr<__nv_bfloat16>(gate_out),
                                    seq_len, dim, eps,
                                    reinterpret_cast<const float*>(d_scale), to_stream(stream));
    }, py::arg("residual"), py::arg("x"), py::arg("gate"), py::arg("weight"),
       py::arg("style"), py::arg("out"), py::arg("gate_out"),
       py::arg("seq_len"), py::arg("dim"), py::arg("eps") = 1e-6f,
       py::arg("d_scale") = 0, py::arg("stream") = 0);

    m.def("gate_residual_ada_norm_fp16", [](uintptr_t residual, uintptr_t x,
                                             uintptr_t gate, uintptr_t weight,
                                             uintptr_t style,
                                             uintptr_t out, uintptr_t gate_out,
                                             int seq_len, int dim, float eps,
                                             uintptr_t stream) {
        gate_residual_ada_norm_fp16(reinterpret_cast<__half*>(residual),
                                     reinterpret_cast<const __half*>(x),
                                     reinterpret_cast<const __half*>(gate),
                                     reinterpret_cast<const __half*>(weight),
                                     reinterpret_cast<const __half*>(style),
                                     reinterpret_cast<__half*>(out),
                                     reinterpret_cast<__half*>(gate_out),
                                     seq_len, dim, eps, to_stream(stream));
    }, py::arg("residual"), py::arg("x"), py::arg("gate"), py::arg("weight"),
       py::arg("style"), py::arg("out"), py::arg("gate_out"),
       py::arg("seq_len"), py::arg("dim"), py::arg("eps") = 1e-6f,
       py::arg("stream") = 0);

    // Quantize
    m.def("quantize_fp8", [](uintptr_t input, uintptr_t output,
                              uintptr_t d_scale, int n, uintptr_t stream) {
        return quantize_fp8(typed_ptr<__nv_bfloat16>(input),
                            typed_ptr<__nv_fp8_e4m3>(output),
                            reinterpret_cast<float*>(d_scale), n, to_stream(stream));
    }, py::arg("input"), py::arg("output"), py::arg("d_scale"), py::arg("n"), py::arg("stream") = 0);

    m.def("quantize_fp8_static", [](uintptr_t input, uintptr_t output,
                                     uintptr_t d_scale, int n, uintptr_t stream) {
        quantize_fp8_static(typed_ptr<__nv_bfloat16>(input),
                            typed_ptr<__nv_fp8_e4m3>(output),
                            reinterpret_cast<const float*>(d_scale), n, to_stream(stream));
    }, py::arg("input"), py::arg("output"), py::arg("d_scale"), py::arg("n"), py::arg("stream") = 0);

    m.def("quantize_fp8_device", [](uintptr_t input, uintptr_t output,
                                     uintptr_t d_scale, int n, uintptr_t stream) {
        quantize_fp8_device(typed_ptr<__nv_bfloat16>(input),
                            typed_ptr<__nv_fp8_e4m3>(output),
                            reinterpret_cast<float*>(d_scale), n, to_stream(stream));
    }, py::arg("input"), py::arg("output"), py::arg("d_scale"), py::arg("n"), py::arg("stream") = 0);

    m.def("fp8_accumulate_scale_max", [](uintptr_t src_scale,
                                         uintptr_t dst_scale,
                                         uintptr_t stream) {
        fp8_accumulate_scale_max(reinterpret_cast<const float*>(src_scale),
                                 reinterpret_cast<float*>(dst_scale),
                                 to_stream(stream));
    }, py::arg("src_scale"), py::arg("dst_scale"), py::arg("stream") = 0);

    // FP16 device-only FP8 quantize (GPU absmax + scale + quantize, CUDA Graph compatible)
    m.def("quantize_fp8_device_fp16", [](uintptr_t input, uintptr_t output,
                                          uintptr_t d_scale, int n, uintptr_t stream) {
        quantize_fp8_device_fp16(reinterpret_cast<const __half*>(input),
                                  typed_ptr<__nv_fp8_e4m3>(output),
                                  reinterpret_cast<float*>(d_scale), n, to_stream(stream));
    }, py::arg("input"), py::arg("output"), py::arg("d_scale"), py::arg("n"), py::arg("stream") = 0);

    // Fused RMSNorm + dynamic per-tensor FP8 quantize (FP16 backbone).
    m.def("rms_norm_quantize_dynamic_fp8_fp16", [](uintptr_t x, uintptr_t weight,
                                                     uintptr_t xn_out, uintptr_t fp8_out,
                                                     uintptr_t d_scale, int seq_len, int dim,
                                                     float eps, uintptr_t stream) {
        rms_norm_quantize_dynamic_fp8_fp16(
            reinterpret_cast<const __half*>(x), reinterpret_cast<const __half*>(weight),
            reinterpret_cast<__half*>(xn_out), typed_ptr<__nv_fp8_e4m3>(fp8_out),
            reinterpret_cast<float*>(d_scale), seq_len, dim, eps, to_stream(stream));
    }, py::arg("x"), py::arg("weight"), py::arg("xn_out"), py::arg("fp8_out"),
       py::arg("d_scale"), py::arg("seq_len"), py::arg("dim"), py::arg("eps") = 1e-5f,
       py::arg("stream") = 0);

    // Fused GEGLU (tanh-approx GELU(gate)*up) + dynamic per-tensor FP8 quantize.
    m.def("gate_geglu_quantize_dynamic_fp8_fp16", [](uintptr_t gate, uintptr_t up,
                                                      uintptr_t h_out, uintptr_t fp8_out,
                                                      uintptr_t d_scale, int n, uintptr_t stream) {
        gate_geglu_quantize_dynamic_fp8_fp16(
            reinterpret_cast<const __half*>(gate), reinterpret_cast<const __half*>(up),
            reinterpret_cast<__half*>(h_out), typed_ptr<__nv_fp8_e4m3>(fp8_out),
            reinterpret_cast<float*>(d_scale), n, to_stream(stream));
    }, py::arg("gate"), py::arg("up"), py::arg("h_out"), py::arg("fp8_out"),
       py::arg("d_scale"), py::arg("n"), py::arg("stream") = 0);

    // Fused residual add (in-place) + RMSNorm + dynamic per-tensor FP8 quantize.
    m.def("residual_add_rms_norm_quantize_dynamic_fp8_fp16",
          [](uintptr_t residual, uintptr_t x, uintptr_t weight,
             uintptr_t xn_out, uintptr_t fp8_out, uintptr_t d_scale,
             int seq_len, int dim, float eps, uintptr_t stream) {
        residual_add_rms_norm_quantize_dynamic_fp8_fp16(
            reinterpret_cast<__half*>(residual), reinterpret_cast<const __half*>(x),
            reinterpret_cast<const __half*>(weight), reinterpret_cast<__half*>(xn_out),
            typed_ptr<__nv_fp8_e4m3>(fp8_out), reinterpret_cast<float*>(d_scale),
            seq_len, dim, eps, to_stream(stream));
    }, py::arg("residual"), py::arg("x"), py::arg("weight"), py::arg("xn_out"),
       py::arg("fp8_out"), py::arg("d_scale"), py::arg("seq_len"), py::arg("dim"),
       py::arg("eps") = 1e-5f, py::arg("stream") = 0);

// Bindings below cover the BF16->NVFP4 quantize / norm-fused-quantize
// family. The kernels themselves live in csrc/kernels/quantize.cu and
// are compiled into flash_rt_kernels unconditionally for every Blackwell
// target (sm_110 Thor and sm_120 RTX). The original gate is sm_120-only
// because the symbol family was introduced alongside the Motus NVFP4
// path; Qwen3.6 on Thor reaches the same fused norm + quant kernels at
// every pre-projection site, so the SM100 W4A16 build also opts in here.
#if defined(ENABLE_NVFP4) || defined(ENABLE_CUTLASS_SM100_NVFP4_W4A16)
    m.def("quantize_bf16_to_nvfp4", [](uintptr_t input, uintptr_t fp4_data,
                                         uintptr_t scale_factors, int rows, int cols,
                                         uintptr_t stream) {
        quantize_bf16_to_nvfp4(typed_ptr<__nv_bfloat16>(input),
                                reinterpret_cast<uint8_t*>(fp4_data),
                                reinterpret_cast<uint8_t*>(scale_factors),
                                rows, cols, to_stream(stream));
    }, py::arg("input"), py::arg("fp4_data"), py::arg("scale_factors"),
       py::arg("rows"), py::arg("cols"), py::arg("stream") = 0);

    m.def("quantize_bf16_to_nvfp4_swizzled", [](uintptr_t input, uintptr_t fp4_data,
                                                  uintptr_t scale_factors, int rows, int cols,
                                                  uintptr_t stream) {
        quantize_bf16_to_nvfp4_swizzled(typed_ptr<__nv_bfloat16>(input),
                                         reinterpret_cast<uint8_t*>(fp4_data),
                                         reinterpret_cast<uint8_t*>(scale_factors),
                                         rows, cols, to_stream(stream));
    }, py::arg("input"), py::arg("fp4_data"), py::arg("scale_factors"),
       py::arg("rows"), py::arg("cols"), py::arg("stream") = 0);

#ifdef ENABLE_PI05_NVFP4
    m.def("pi05_geglu_merged_to_nvfp4_swizzled", [](uintptr_t merged, uintptr_t fp4_out, uintptr_t sf_out,
                                               int rows, int half, uintptr_t stream) {
        return flash_rt::quantize::pi05_geglu_merged_to_nvfp4_swizzled(
            typed_ptr<__nv_bfloat16>(merged), reinterpret_cast<uint8_t*>(fp4_out),
            reinterpret_cast<uint8_t*>(sf_out), rows, half, to_stream(stream));
    }, py::arg("merged"), py::arg("fp4_out"), py::arg("sf_out"), py::arg("rows"), py::arg("half"),
       py::arg("stream") = 0);
#endif

    m.def("quantize_bf16_to_nvfp4_swizzled_v2", [](uintptr_t input, uintptr_t fp4_data,
                                                   uintptr_t scale_factors, int rows, int cols,
                                                   uintptr_t stream) {
        quantize_bf16_to_nvfp4_swizzled_v2(typed_ptr<__nv_bfloat16>(input),
                                           reinterpret_cast<uint8_t*>(fp4_data),
                                           reinterpret_cast<uint8_t*>(scale_factors),
                                           rows, cols, to_stream(stream));
    }, py::arg("input"), py::arg("fp4_data"), py::arg("scale_factors"),
       py::arg("rows"), py::arg("cols"), py::arg("stream") = 0);

    m.def("quantize_bf16_to_nvfp4_swizzled_k14336",
        [](uintptr_t input, uintptr_t fp4_data, uintptr_t scale_factors,
           int rows, int cols, uintptr_t stream) {
            return quantize_bf16_to_nvfp4_swizzled_k14336(
                typed_ptr<__nv_bfloat16>(input),
                reinterpret_cast<uint8_t*>(fp4_data),
                reinterpret_cast<uint8_t*>(scale_factors),
                rows, cols, to_stream(stream));
        }, py::arg("input"), py::arg("fp4_data"),
        py::arg("scale_factors"), py::arg("rows"), py::arg("cols"),
        py::arg("stream") = 0);

    m.def("quantize_bf16_to_nvfp4_swizzled_clipped",
        [](uintptr_t input, uintptr_t clip_amax, uintptr_t fp4_data,
           uintptr_t scale_factors, int rows, int cols, uintptr_t stream) {
            quantize_bf16_to_nvfp4_swizzled_clipped(
                typed_ptr<__nv_bfloat16>(input),
                reinterpret_cast<const float*>(clip_amax),
                reinterpret_cast<uint8_t*>(fp4_data),
                reinterpret_cast<uint8_t*>(scale_factors),
                rows, cols, to_stream(stream));
        }, py::arg("input"), py::arg("clip_amax"), py::arg("fp4_data"),
        py::arg("scale_factors"), py::arg("rows"), py::arg("cols"),
        py::arg("stream") = 0);

    m.def("quantize_bf16_to_nvfp4_swizzled_static_groups",
        [](uintptr_t input, uintptr_t group_amax, uintptr_t fp4_data,
           uintptr_t scale_factors, int rows, int cols, uintptr_t stream) {
            quantize_bf16_to_nvfp4_swizzled_static_groups(
                typed_ptr<__nv_bfloat16>(input),
                reinterpret_cast<const float*>(group_amax),
                reinterpret_cast<uint8_t*>(fp4_data),
                reinterpret_cast<uint8_t*>(scale_factors),
                rows, cols, to_stream(stream));
        }, py::arg("input"), py::arg("group_amax"), py::arg("fp4_data"),
        py::arg("scale_factors"), py::arg("rows"), py::arg("cols"),
        py::arg("stream") = 0);

    m.def("quantize_bf16_to_nvfp4_swizzled_secondmax",
        [](uintptr_t input, uintptr_t fp4_data, uintptr_t scale_factors,
           int rows, int cols, float scale_mult, uintptr_t stream) {
            quantize_bf16_to_nvfp4_swizzled_secondmax(
                typed_ptr<__nv_bfloat16>(input),
                reinterpret_cast<uint8_t*>(fp4_data),
                reinterpret_cast<uint8_t*>(scale_factors),
                rows, cols, scale_mult, to_stream(stream));
        }, py::arg("input"), py::arg("fp4_data"),
        py::arg("scale_factors"), py::arg("rows"), py::arg("cols"),
        py::arg("scale_mult") = 1.0f, py::arg("stream") = 0);

    m.def("quantize_bf16_to_nvfp4_swizzled_mse",
        [](uintptr_t input, uintptr_t fp4_data, uintptr_t scale_factors,
           int rows, int cols, uintptr_t stream) {
            quantize_bf16_to_nvfp4_swizzled_mse(
                typed_ptr<__nv_bfloat16>(input),
                reinterpret_cast<uint8_t*>(fp4_data),
                reinterpret_cast<uint8_t*>(scale_factors),
                rows, cols, to_stream(stream));
        }, py::arg("input"), py::arg("fp4_data"),
        py::arg("scale_factors"), py::arg("rows"), py::arg("cols"),
        py::arg("stream") = 0);

    m.def("awq_quant_bf16_to_nvfp4_swizzled", [](uintptr_t input,
                                                  uintptr_t inv_s,
                                                  uintptr_t fp4_data,
                                                  uintptr_t scale_factors,
                                                  int rows, int cols,
                                                  uintptr_t stream) {
        awq_quant_bf16_to_nvfp4_swizzled(
            typed_ptr<__nv_bfloat16>(input),
            typed_ptr<__nv_bfloat16>(inv_s),
            reinterpret_cast<uint8_t*>(fp4_data),
            reinterpret_cast<uint8_t*>(scale_factors),
            rows, cols, to_stream(stream));
    }, py::arg("input"), py::arg("inv_s"), py::arg("fp4_data"),
       py::arg("scale_factors"), py::arg("rows"), py::arg("cols"),
       py::arg("stream") = 0);

    m.def("bias_gelu_quant_bf16_to_nvfp4_swizzled",
        [](uintptr_t input, uintptr_t bias,
           uintptr_t fp4_data, uintptr_t scale_factors,
           int rows, int cols, uintptr_t stream) {
            bias_gelu_quant_bf16_to_nvfp4_swizzled(
                typed_ptr<__nv_bfloat16>(input),
                typed_ptr<__nv_bfloat16>(bias),
                reinterpret_cast<uint8_t*>(fp4_data),
                reinterpret_cast<uint8_t*>(scale_factors),
                rows, cols, to_stream(stream));
        },
        py::arg("input"), py::arg("bias"),
        py::arg("fp4_data"), py::arg("scale_factors"),
        py::arg("rows"), py::arg("cols"), py::arg("stream") = 0);

    m.def("bias_gelu_quant_bf16_to_nvfp4_swizzled_v2",
        [](uintptr_t input, uintptr_t bias,
           uintptr_t fp4_data, uintptr_t scale_factors,
           int rows, int cols, uintptr_t stream) {
            bias_gelu_quant_bf16_to_nvfp4_swizzled_v2(
                typed_ptr<__nv_bfloat16>(input),
                typed_ptr<__nv_bfloat16>(bias),
                reinterpret_cast<uint8_t*>(fp4_data),
                reinterpret_cast<uint8_t*>(scale_factors),
                rows, cols, to_stream(stream));
        },
        py::arg("input"), py::arg("bias"),
        py::arg("fp4_data"), py::arg("scale_factors"),
        py::arg("rows"), py::arg("cols"), py::arg("stream") = 0);

    m.def("bias_gelu_quant_bf16_to_nvfp4_swizzled_v2_bf16round",
        [](uintptr_t input, uintptr_t bias,
           uintptr_t fp4_data, uintptr_t scale_factors,
           int rows, int cols, uintptr_t stream) {
            bias_gelu_quant_bf16_to_nvfp4_swizzled_v2_bf16round(
                typed_ptr<__nv_bfloat16>(input),
                typed_ptr<__nv_bfloat16>(bias),
                reinterpret_cast<uint8_t*>(fp4_data),
                reinterpret_cast<uint8_t*>(scale_factors),
                rows, cols, to_stream(stream));
        },
        py::arg("input"), py::arg("bias"),
        py::arg("fp4_data"), py::arg("scale_factors"),
        py::arg("rows"), py::arg("cols"), py::arg("stream") = 0);

    m.def("gather_bf16_cols",
        [](uintptr_t input, uintptr_t indices, uintptr_t output,
           int rows, int cols, int n_idx, uintptr_t stream) {
            gather_bf16_cols(
                typed_ptr<__nv_bfloat16>(input),
                reinterpret_cast<const int*>(indices),
                typed_ptr<__nv_bfloat16>(output),
                rows, cols, n_idx, to_stream(stream));
        },
        py::arg("input"), py::arg("indices"), py::arg("output"),
        py::arg("rows"), py::arg("cols"), py::arg("n_idx"),
        py::arg("stream") = 0);

    m.def("add_side_bias_gelu_gather_zero_quant_bf16_to_nvfp4_swizzled",
        [](uintptr_t main, uintptr_t side, uintptr_t bias,
           uintptr_t zero_gather_indices, uintptr_t side_out,
           uintptr_t fp4_data, uintptr_t scale_factors,
           int rows, int cols, int n_idx, uintptr_t stream) {
            add_side_bias_gelu_gather_zero_quant_bf16_to_nvfp4_swizzled(
                typed_ptr<__nv_bfloat16>(main),
                typed_ptr<__nv_bfloat16>(side),
                typed_ptr<__nv_bfloat16>(bias),
                reinterpret_cast<const int*>(zero_gather_indices),
                typed_ptr<__nv_bfloat16>(side_out),
                reinterpret_cast<uint8_t*>(fp4_data),
                reinterpret_cast<uint8_t*>(scale_factors),
                rows, cols, n_idx, to_stream(stream));
        },
        py::arg("main"), py::arg("side"), py::arg("bias"),
        py::arg("zero_gather_indices"), py::arg("side_out"),
        py::arg("fp4_data"), py::arg("scale_factors"),
        py::arg("rows"), py::arg("cols"), py::arg("n_idx"),
        py::arg("stream") = 0);

    m.def("awq_bias_gelu_quant_bf16_to_nvfp4_swizzled",
        [](uintptr_t input, uintptr_t bias, uintptr_t inv_s,
           uintptr_t fp4_data, uintptr_t scale_factors,
           int rows, int cols, uintptr_t stream) {
            awq_bias_gelu_quant_bf16_to_nvfp4_swizzled(
                typed_ptr<__nv_bfloat16>(input),
                typed_ptr<__nv_bfloat16>(bias),
                typed_ptr<__nv_bfloat16>(inv_s),
                reinterpret_cast<uint8_t*>(fp4_data),
                reinterpret_cast<uint8_t*>(scale_factors),
                rows, cols, to_stream(stream));
        },
        py::arg("input"), py::arg("bias"), py::arg("inv_s"),
        py::arg("fp4_data"), py::arg("scale_factors"),
        py::arg("rows"), py::arg("cols"), py::arg("stream") = 0);

    m.def("bias_gelu_quant_cached_bf16_to_nvfp4_swizzled",
        [](uintptr_t input, uintptr_t bias,
           uintptr_t fp4_data, uintptr_t scale_factors,
           int rows, int cols, uintptr_t stream) {
            bias_gelu_quant_cached_bf16_to_nvfp4_swizzled(
                typed_ptr<__nv_bfloat16>(input),
                typed_ptr<__nv_bfloat16>(bias),
                reinterpret_cast<uint8_t*>(fp4_data),
                reinterpret_cast<uint8_t*>(scale_factors),
                rows, cols, to_stream(stream));
        },
        py::arg("input"), py::arg("bias"),
        py::arg("fp4_data"), py::arg("scale_factors"),
        py::arg("rows"), py::arg("cols"), py::arg("stream") = 0);

    m.def("awq_bias_gelu_quant_cached_bf16_to_nvfp4_swizzled",
        [](uintptr_t input, uintptr_t bias, uintptr_t inv_s,
           uintptr_t fp4_data, uintptr_t scale_factors,
           int rows, int cols, uintptr_t stream) {
            awq_bias_gelu_quant_cached_bf16_to_nvfp4_swizzled(
                typed_ptr<__nv_bfloat16>(input),
                typed_ptr<__nv_bfloat16>(bias),
                typed_ptr<__nv_bfloat16>(inv_s),
                reinterpret_cast<uint8_t*>(fp4_data),
                reinterpret_cast<uint8_t*>(scale_factors),
                rows, cols, to_stream(stream));
        },
        py::arg("input"), py::arg("bias"), py::arg("inv_s"),
        py::arg("fp4_data"), py::arg("scale_factors"),
        py::arg("rows"), py::arg("cols"), py::arg("stream") = 0);

    // Fused: rms_norm(x, weight) -> nvfp4 packed + swizzled SF.
    // Replaces (rms_norm + quantize_bf16_to_nvfp4_swizzled) at every
    // pre-projection norm site on the NVFP4 path. weight = Qwen3.5
    // (1+w) precomputed tensor (same convention as fvk.rms_norm).
    m.def("rms_norm_to_nvfp4_swizzled_bf16",
        [](uintptr_t x, uintptr_t weight,
           uintptr_t packed, uintptr_t sf_swz,
           int rows, int cols, float eps, uintptr_t stream) {
            rms_norm_to_nvfp4_swizzled_bf16(
                typed_ptr<__nv_bfloat16>(x),
                typed_ptr<__nv_bfloat16>(weight),
                reinterpret_cast<uint8_t*>(packed),
                reinterpret_cast<uint8_t*>(sf_swz),
                rows, cols, eps, to_stream(stream));
        },
        py::arg("x"), py::arg("weight"),
        py::arg("packed"), py::arg("sf_swz"),
        py::arg("rows"), py::arg("cols"),
        py::arg("eps") = 1e-6f, py::arg("stream") = 0);

    // Atomic-free amax variant (bit-identical to the above).
    m.def("rms_norm_to_nvfp4_swizzled_bf16_v2",
        [](uintptr_t x, uintptr_t weight,
           uintptr_t packed, uintptr_t sf_swz,
           int rows, int cols, float eps, uintptr_t stream) {
            rms_norm_to_nvfp4_swizzled_bf16_v2(
                typed_ptr<__nv_bfloat16>(x),
                typed_ptr<__nv_bfloat16>(weight),
                reinterpret_cast<uint8_t*>(packed),
                reinterpret_cast<uint8_t*>(sf_swz),
                rows, cols, eps, to_stream(stream));
        },
        py::arg("x"), py::arg("weight"),
        py::arg("packed"), py::arg("sf_swz"),
        py::arg("rows"), py::arg("cols"),
        py::arg("eps") = 1e-6f, py::arg("stream") = 0);

    m.def("rms_norm_to_nvfp4_swizzled_bf16_v3",
        [](uintptr_t x, uintptr_t weight,
           uintptr_t packed, uintptr_t sf_swz,
           int rows, int cols, float eps, uintptr_t stream) {
            rms_norm_to_nvfp4_swizzled_bf16_v3(
                typed_ptr<__nv_bfloat16>(x),
                typed_ptr<__nv_bfloat16>(weight),
                reinterpret_cast<uint8_t*>(packed),
                reinterpret_cast<uint8_t*>(sf_swz),
                rows, cols, eps, to_stream(stream));
        },
        py::arg("x"), py::arg("weight"),
        py::arg("packed"), py::arg("sf_swz"),
        py::arg("rows"), py::arg("cols"),
        py::arg("eps") = 1e-6f, py::arg("stream") = 0);

    // Fused: affine LayerNorm(x, weight, bias) -> nvfp4 packed +
    // swizzled SF. Used by Motus cross-attn norm3 -> Q NVFP4 path.
    m.def("residual_add_bias_layer_norm_to_nvfp4_swizzled_bf16",
        [](uintptr_t residual, uintptr_t x_add, uintptr_t add_bias,
           uintptr_t weight, uintptr_t bias, uintptr_t packed, uintptr_t sf_swz,
           int rows, int cols, float eps, uintptr_t stream, int merge) {
            return residual_add_bias_layer_norm_to_nvfp4_swizzled_bf16(
                typed_ptr<__nv_bfloat16>(residual),
                typed_ptr<__nv_bfloat16>(x_add),
                typed_ptr<__nv_bfloat16>(add_bias),
                typed_ptr<__nv_bfloat16>(weight),
                typed_ptr<__nv_bfloat16>(bias),
                reinterpret_cast<uint8_t*>(packed),
                reinterpret_cast<uint8_t*>(sf_swz),
                rows, cols, eps, to_stream(stream), merge);
        },
        py::arg("residual"), py::arg("x_add"), py::arg("add_bias"),
        py::arg("weight"), py::arg("bias"), py::arg("packed"), py::arg("sf_swz"),
        py::arg("rows"), py::arg("cols"), py::arg("eps"), py::arg("stream") = 0,
        py::arg("merge") = 1,
        "residual += x_add + add_bias (bf16), then LayerNorm -> NVFP4 "
        "(bit-identical to residual_add_bias_bf16 + layer_norm_to_nvfp4_swizzled_bf16).");
    m.def("layer_norm_to_nvfp4_swizzled_bf16",
        [](uintptr_t x, uintptr_t weight, uintptr_t bias,
           uintptr_t packed, uintptr_t sf_swz,
           int rows, int cols, float eps, uintptr_t stream) {
            layer_norm_to_nvfp4_swizzled_bf16(
                typed_ptr<__nv_bfloat16>(x),
                typed_ptr<__nv_bfloat16>(weight),
                typed_ptr<__nv_bfloat16>(bias),
                reinterpret_cast<uint8_t*>(packed),
                reinterpret_cast<uint8_t*>(sf_swz),
                rows, cols, eps, to_stream(stream));
        },
        py::arg("x"), py::arg("weight"), py::arg("bias"),
        py::arg("packed"), py::arg("sf_swz"),
        py::arg("rows"), py::arg("cols"),
        py::arg("eps") = 1e-6f, py::arg("stream") = 0);

    // Fused: residual_add(h_in, attn_proj) -> h_post (bf16 written to
    // global) -> rms_norm(h_post, weight) -> nvfp4 packed + swizzled SF.
    // Replaces the (torch.add + rms_norm + quantize_bf16_to_nvfp4_swizzled)
    // 3-launch sequence at every per-layer post-attn / post-MLP transition
    // on the NVFP4 path. h_post is preserved in BF16 because the next
    // residual addition (post-MLP) needs it.
    m.def("residual_add_rms_norm_to_nvfp4_swizzled_bf16",
        [](uintptr_t h_in, uintptr_t attn_proj, uintptr_t h_post,
           uintptr_t weight,
           uintptr_t packed, uintptr_t sf_swz,
           int rows, int cols, float eps, uintptr_t stream) {
            residual_add_rms_norm_to_nvfp4_swizzled_bf16(
                typed_ptr<__nv_bfloat16>(h_in),
                typed_ptr<__nv_bfloat16>(attn_proj),
                typed_ptr<__nv_bfloat16>(h_post),
                typed_ptr<__nv_bfloat16>(weight),
                reinterpret_cast<uint8_t*>(packed),
                reinterpret_cast<uint8_t*>(sf_swz),
                rows, cols, eps, to_stream(stream));
        },
        py::arg("h_in"), py::arg("attn_proj"), py::arg("h_post"),
        py::arg("weight"),
        py::arg("packed"), py::arg("sf_swz"),
        py::arg("rows"), py::arg("cols"),
        py::arg("eps") = 1e-6f, py::arg("stream") = 0);

    // Faster bit-identical variant (register prefetch + fused atomic-free
    // back-phase + branchless e2m1). Falls back to v1 for cols > 4096.
    m.def("residual_add_rms_norm_to_nvfp4_swizzled_bf16_v2",
        [](uintptr_t h_in, uintptr_t attn_proj, uintptr_t h_post,
           uintptr_t weight, uintptr_t packed, uintptr_t sf_swz,
           int rows, int cols, float eps, uintptr_t stream) {
            residual_add_rms_norm_to_nvfp4_swizzled_bf16_v2(
                typed_ptr<__nv_bfloat16>(h_in),
                typed_ptr<__nv_bfloat16>(attn_proj),
                typed_ptr<__nv_bfloat16>(h_post),
                typed_ptr<__nv_bfloat16>(weight),
                reinterpret_cast<uint8_t*>(packed),
                reinterpret_cast<uint8_t*>(sf_swz),
                rows, cols, eps, to_stream(stream));
        },
        py::arg("h_in"), py::arg("attn_proj"), py::arg("h_post"),
        py::arg("weight"),
        py::arg("packed"), py::arg("sf_swz"),
        py::arg("rows"), py::arg("cols"),
        py::arg("eps") = 1e-6f, py::arg("stream") = 0);

    // Bit-identical to v1; register-cached residual (no re-read) + dynamic
    // per-thread count + tunable threads (128..1024). Falls back to v1.
    m.def("residual_add_rms_norm_to_nvfp4_swizzled_bf16_v3",
        [](uintptr_t h_in, uintptr_t attn_proj, uintptr_t h_post,
           uintptr_t weight, uintptr_t packed, uintptr_t sf_swz,
           int rows, int cols, float eps, int threads, uintptr_t stream) {
            residual_add_rms_norm_to_nvfp4_swizzled_bf16_v3(
                typed_ptr<__nv_bfloat16>(h_in),
                typed_ptr<__nv_bfloat16>(attn_proj),
                typed_ptr<__nv_bfloat16>(h_post),
                typed_ptr<__nv_bfloat16>(weight),
                reinterpret_cast<uint8_t*>(packed),
                reinterpret_cast<uint8_t*>(sf_swz),
                rows, cols, eps, threads, to_stream(stream));
        },
        py::arg("h_in"), py::arg("attn_proj"), py::arg("h_post"),
        py::arg("weight"),
        py::arg("packed"), py::arg("sf_swz"),
        py::arg("rows"), py::arg("cols"),
        py::arg("eps") = 1e-6f, py::arg("threads") = 256,
        py::arg("stream") = 0);
#endif

    // Patch embedding
    m.def("patch_im2col", [](uintptr_t input, uintptr_t output, int nv, uintptr_t stream) {
        patch_im2col(reinterpret_cast<const half*>(input),
                     reinterpret_cast<half*>(output), nv, to_stream(stream));
    }, py::arg("input"), py::arg("output"), py::arg("nv"), py::arg("stream") = 0);

    m.def("patch_im2col_uint8",
          [](uintptr_t input, uintptr_t lut, uintptr_t output, int nv,
             uintptr_t stream) {
              patch_im2col_uint8(
                  reinterpret_cast<const uint8_t*>(input),
                  reinterpret_cast<const half*>(lut),
                  reinterpret_cast<half*>(output), nv, to_stream(stream));
          }, py::arg("input"), py::arg("lut"), py::arg("output"),
             py::arg("nv"), py::arg("stream") = 0);

    m.def("patch_embed_bias_pos", [](uintptr_t output, uintptr_t bias, uintptr_t pos_emb,
                                      int S, int D, int S_per_view, uintptr_t stream) {
        patch_embed_bias_pos(reinterpret_cast<half*>(output),
                             reinterpret_cast<const half*>(bias),
                             reinterpret_cast<const half*>(pos_emb),
                             S, D, S_per_view, to_stream(stream));
    }, py::arg("output"), py::arg("bias"), py::arg("pos_emb"),
       py::arg("S"), py::arg("D"), py::arg("S_per_view"), py::arg("stream") = 0);

    // ── FP16 variants (Thor SM110 path) ──
    // All use uintptr_t for pointers, same as BF16 versions.

    // Norm FP16
    m.def("rms_norm_fp16", [](uintptr_t x, uintptr_t weight, uintptr_t out,
                               int seq_len, int dim, float eps, uintptr_t stream) {
        rms_norm_fp16(reinterpret_cast<const __half*>(x), reinterpret_cast<const __half*>(weight),
                       reinterpret_cast<__half*>(out), seq_len, dim, eps, to_stream(stream));
    }, py::arg("x"), py::arg("weight"), py::arg("out"),
       py::arg("seq_len"), py::arg("dim"), py::arg("eps") = 1e-6f, py::arg("stream") = 0);

    m.def("layer_norm_fp16", [](uintptr_t x, uintptr_t weight, uintptr_t bias,
                                 uintptr_t out, int seq_len, int dim, float eps, uintptr_t stream) {
        layer_norm_fp16(reinterpret_cast<const __half*>(x), reinterpret_cast<const __half*>(weight),
                         reinterpret_cast<const __half*>(bias), reinterpret_cast<__half*>(out),
                         seq_len, dim, eps, to_stream(stream));
    }, py::arg("x"), py::arg("weight"), py::arg("bias"), py::arg("out"),
       py::arg("seq_len"), py::arg("dim"), py::arg("eps") = 1e-6f, py::arg("stream") = 0);

    m.def("ada_rms_norm_style_fp16",
          [](uintptr_t x, uintptr_t weight, uintptr_t style,
             uintptr_t out, uintptr_t gate_out,
             int seq_len, int dim, float eps, uintptr_t stream) {
        ada_rms_norm_style_fp16(
            reinterpret_cast<const __half*>(x),
            reinterpret_cast<const __half*>(weight),
            reinterpret_cast<const __half*>(style),
            reinterpret_cast<__half*>(out),
            reinterpret_cast<__half*>(gate_out),
            seq_len, dim, eps, to_stream(stream));
    }, py::arg("x"), py::arg("weight"), py::arg("style"),
       py::arg("out"), py::arg("gate_out"),
       py::arg("seq_len"), py::arg("dim"), py::arg("eps") = 1e-6f,
       py::arg("stream") = 0);

    m.def("layer_norm_fp8", [](uintptr_t x, uintptr_t out, uintptr_t gamma, uintptr_t beta,
                                int seq_len, int dim, float eps, uintptr_t stream) {
        layer_norm_fp8(reinterpret_cast<const __half*>(x), reinterpret_cast<__nv_fp8_e4m3*>(out),
                        reinterpret_cast<const __half*>(gamma), reinterpret_cast<const __half*>(beta),
                        seq_len, dim, eps, to_stream(stream));
    }, py::arg("x"), py::arg("out"), py::arg("gamma"), py::arg("beta"),
       py::arg("seq_len"), py::arg("dim"), py::arg("eps") = 1e-6f, py::arg("stream") = 0);

    // QKV Split + RoPE + KV Cache (FP16, matches pi05 qkv_split_rope_kvcache_k)
    m.def("qkv_split_rope_kvcache_fp16", [](uintptr_t qkv, uintptr_t rope,
                                              uintptr_t Q, uintptr_t Kc, uintptr_t Vc,
                                              int S, int Q_dim, int K_dim, int HD, int qkv_stride,
                                              int kc_offset, int kc_stride, uintptr_t stream) {
        qkv_split_rope_kvcache_fp16(reinterpret_cast<const __half*>(qkv),
                                     reinterpret_cast<const __half*>(rope),
                                     reinterpret_cast<__half*>(Q),
                                     reinterpret_cast<__half*>(Kc),
                                     reinterpret_cast<__half*>(Vc),
                                     S, Q_dim, K_dim, HD, qkv_stride,
                                     kc_offset, kc_stride, to_stream(stream));
    }, py::arg("qkv"), py::arg("rope"), py::arg("Q"), py::arg("Kc"), py::arg("Vc"),
       py::arg("S"), py::arg("Q_dim"), py::arg("K_dim"), py::arg("HD"), py::arg("qkv_stride"),
       py::arg("kc_offset"), py::arg("kc_stride"), py::arg("stream") = 0);

#ifdef FLASHRT_HAVE_THOR_VLA_KERNELS
    // Vectorized bit-exact variant (16B moves); returns nonzero without
    // launching on unaligned shapes so callers can use the scalar kernel.
    m.def("qkv_split_rope_kvcache_fp16_vec", [](uintptr_t qkv, uintptr_t rope,
                                              uintptr_t Q, uintptr_t Kc, uintptr_t Vc,
                                              int S, int Q_dim, int K_dim, int HD, int qkv_stride,
                                              long kc_offset, int kc_stride, uintptr_t stream) {
        return qkv_split_rope_kvcache_fp16_vec(
                                     reinterpret_cast<const __half*>(qkv),
                                     reinterpret_cast<const __half*>(rope),
                                     reinterpret_cast<__half*>(Q),
                                     reinterpret_cast<__half*>(Kc),
                                     reinterpret_cast<__half*>(Vc),
                                     S, Q_dim, K_dim, HD, qkv_stride,
                                     kc_offset, kc_stride, to_stream(stream));
    }, py::arg("qkv"), py::arg("rope"), py::arg("Q"), py::arg("Kc"), py::arg("Vc"),
       py::arg("S"), py::arg("Q_dim"), py::arg("K_dim"), py::arg("HD"), py::arg("qkv_stride"),
       py::arg("kc_offset"), py::arg("kc_stride"), py::arg("stream") = 0);
#endif  // FLASHRT_HAVE_THOR_VLA_KERNELS

    // QKV Split + RoPE + KV Cache (FP16) with runtime device K/V row offset.
    // Same shape contract as qkv_split_rope_kvcache_fp16; K/V row =
    // devpos[0] + token row inside the layer slab.
    m.def("qkv_split_rope_kvcache_fp16_devpos", [](uintptr_t qkv, uintptr_t rope,
                                              uintptr_t Q, uintptr_t Kc, uintptr_t Vc,
                                              uintptr_t devpos,
                                              int S, int Q_dim, int K_dim, int HD, int qkv_stride,
                                              int kc_offset, int kc_stride, uintptr_t stream) {
        qkv_split_rope_kvcache_fp16_devpos(reinterpret_cast<const __half*>(qkv),
                                     reinterpret_cast<const __half*>(rope),
                                     reinterpret_cast<__half*>(Q),
                                     reinterpret_cast<__half*>(Kc),
                                     reinterpret_cast<__half*>(Vc),
                                     reinterpret_cast<const int*>(devpos),
                                     S, Q_dim, K_dim, HD, qkv_stride,
                                     kc_offset, kc_stride, to_stream(stream));
    }, py::arg("qkv"), py::arg("rope"), py::arg("Q"), py::arg("Kc"), py::arg("Vc"),
       py::arg("devpos"),
       py::arg("S"), py::arg("Q_dim"), py::arg("K_dim"), py::arg("HD"), py::arg("qkv_stride"),
       py::arg("kc_offset"), py::arg("kc_stride"), py::arg("stream") = 0);

    // Elementwise FP16
    m.def("bias_residual_fp16", [](uintptr_t residual, uintptr_t x, uintptr_t bias,
                                    int seq_len, int dim, uintptr_t stream) {
        bias_residual_fp16(reinterpret_cast<__half*>(residual), reinterpret_cast<const __half*>(x),
                            reinterpret_cast<const __half*>(bias), seq_len, dim, to_stream(stream));
    }, py::arg("residual"), py::arg("x"), py::arg("bias"),
       py::arg("seq_len"), py::arg("dim"), py::arg("stream") = 0);

    m.def("bias_residual_strict_fp16",
          [](uintptr_t residual, uintptr_t x, uintptr_t bias,
             int seq_len, int dim, uintptr_t stream) {
        bias_residual_strict_fp16(
            reinterpret_cast<__half*>(residual),
            reinterpret_cast<const __half*>(x),
            reinterpret_cast<const __half*>(bias),
            seq_len, dim, to_stream(stream));
    }, py::arg("residual"), py::arg("x"), py::arg("bias"),
       py::arg("seq_len"), py::arg("dim"), py::arg("stream") = 0);

    m.def("bias_residual_layer_norm_fp16",
          [](uintptr_t residual, uintptr_t x, uintptr_t bias_pre,
             uintptr_t ln_weight, uintptr_t ln_bias, uintptr_t out,
             int seq_len, int dim, float eps, uintptr_t stream) {
        bias_residual_layer_norm_fp16(
            reinterpret_cast<__half*>(residual),
            reinterpret_cast<const __half*>(x),
            reinterpret_cast<const __half*>(bias_pre),
            reinterpret_cast<const __half*>(ln_weight),
            reinterpret_cast<const __half*>(ln_bias),
            reinterpret_cast<__half*>(out),
            seq_len, dim, eps, to_stream(stream));
    }, py::arg("residual"), py::arg("x"), py::arg("bias_pre"),
       py::arg("ln_weight"), py::arg("ln_bias"), py::arg("out"),
       py::arg("seq_len"), py::arg("dim"), py::arg("eps") = 1e-6f,
       py::arg("stream") = 0);

    m.def("residual_add_fp16", [](uintptr_t residual, uintptr_t x, int n, uintptr_t stream) {
        residual_add_fp16(reinterpret_cast<__half*>(residual), reinterpret_cast<const __half*>(x),
                           n, to_stream(stream));
    }, py::arg("residual"), py::arg("x"), py::arg("n"), py::arg("stream") = 0);

    m.def("clamp_inplace_fp16", [](uintptr_t x, float limit, int n, uintptr_t stream) {
        clamp_inplace_fp16(reinterpret_cast<__half*>(x), limit, n, to_stream(stream));
    }, py::arg("x"), py::arg("limit"), py::arg("n"), py::arg("stream") = 0,
       "In-place symmetric clamp: x = min(max(x, -limit), +limit). "
       "CUDA-Graph safe. Generic fp16 activation-range guard.");

#ifdef FLASHRT_ENABLE_CHAMELEON
    // Fused QK-LayerNorm + rotate_half RoPE, FP16, in-place on q/k.
    //   q, k       : [Se, NH*HD] FP16 (head-interleaved, in-place)
    //   q_w/q_b    : [HD] FP16 (per-head LayerNorm params, shared across heads)
    //   cos/sin    : [Se, HD] FP16 (rotate_half-tiled)
    //   dim        : HD — the RoPE writeback currently covers exactly the
    //                Chameleon production shape dim=128; other dimensions are
    //                rejected until the kernel genuinely supports them.
    m.def("qk_norm_rope_fused_fp16", [](uintptr_t q, uintptr_t k,
                                         uintptr_t q_weight, uintptr_t q_bias,
                                         uintptr_t k_weight, uintptr_t k_bias,
                                         uintptr_t cos_table, uintptr_t sin_table,
                                         int seq_len, int num_heads, int dim,
                                         float eps, uintptr_t stream) {
        if (dim != 128)
            throw py::value_error(
                "qk_norm_rope_fused_fp16 currently supports dim==128 only, got "
                + std::to_string(dim));
        if (seq_len <= 0 || num_heads <= 0)
            throw py::value_error(
                "qk_norm_rope_fused_fp16 requires seq_len>0 and num_heads>0, got "
                + std::to_string(seq_len) + ", " + std::to_string(num_heads));
        if (!(eps > 0.f))
            throw py::value_error("qk_norm_rope_fused_fp16 requires eps>0");
        flash_rt_qk_norm_rope_fused_fp16(
            reinterpret_cast<const __half*>(q),       reinterpret_cast<const __half*>(k),
            reinterpret_cast<const __half*>(q_weight), reinterpret_cast<const __half*>(q_bias),
            reinterpret_cast<const __half*>(k_weight), reinterpret_cast<const __half*>(k_bias),
            reinterpret_cast<const __half*>(cos_table),
            reinterpret_cast<const __half*>(sin_table),
            reinterpret_cast<__half*>(q), reinterpret_cast<__half*>(k),
            seq_len, num_heads, dim, eps, to_stream(stream));
    }, py::arg("q"), py::arg("k"),
       py::arg("q_weight"), py::arg("q_bias"),
       py::arg("k_weight"), py::arg("k_bias"),
       py::arg("cos_table"), py::arg("sin_table"),
       py::arg("seq_len"), py::arg("num_heads"), py::arg("dim"),
       py::arg("eps") = 1e-5f, py::arg("stream") = 0);
#endif  // FLASHRT_ENABLE_CHAMELEON

#ifdef FLASHRT_HAVE_THOR_VLA_KERNELS
    m.def("qk_norm_rope_rotate_half_bf16",
          [](uintptr_t x, uintptr_t w, uintptr_t cos_t, uintptr_t sin_t,
             int S, int NH, int HD, float eps, uintptr_t stream) -> int {
        return flash_rt::kernels::qk_norm_rope_rotate_half_bf16(
            to_ptr(x), to_ptr(w), to_ptr(cos_t), to_ptr(sin_t),
            S, NH, HD, eps, to_stream(stream));
    }, py::arg("x"), py::arg("w"), py::arg("cos_table"), py::arg("sin_table"),
       py::arg("S"), py::arg("NH"), py::arg("HD"), py::arg("eps") = 1e-6f,
       py::arg("stream") = 0);
#endif  // FLASHRT_HAVE_THOR_VLA_KERNELS

    m.def("gate_mul_residual_fp16",
          [](uintptr_t residual, uintptr_t x, uintptr_t gate,
             int n, uintptr_t stream) {
        gate_mul_residual_fp16(
            reinterpret_cast<__half*>(residual),
            reinterpret_cast<const __half*>(x),
            reinterpret_cast<const __half*>(gate),
            n, to_stream(stream));
    }, py::arg("residual"), py::arg("x"), py::arg("gate"),
       py::arg("n"), py::arg("stream") = 0);

    m.def("cfg_combine_into_residual_fp16",
          [](uintptr_t residual, uintptr_t v_cond, uintptr_t v_uncond,
             float beta, int n, uintptr_t stream) {
        cfg_combine_into_residual_fp16(reinterpret_cast<__half*>(residual),
                                       reinterpret_cast<const __half*>(v_cond),
                                       reinterpret_cast<const __half*>(v_uncond),
                                       beta, n, to_stream(stream));
    }, py::arg("residual"), py::arg("v_cond"), py::arg("v_uncond"),
       py::arg("beta"), py::arg("n"), py::arg("stream") = 0);

    // Activation FP16
    m.def("gelu_inplace_fp16", [](uintptr_t x, int n, uintptr_t stream) {
        gelu_inplace_fp16(reinterpret_cast<__half*>(x), n, to_stream(stream));
    }, py::arg("x"), py::arg("n"), py::arg("stream") = 0);

    m.def("bias_gelu_fp16_strict", [](uintptr_t x, uintptr_t bias,
                                       int seq_len, int dim, uintptr_t stream) {
        cudaStream_t s = to_stream(stream);
        add_bias_fp16(reinterpret_cast<__half*>(x),
                      reinterpret_cast<const __half*>(bias),
                      seq_len, dim, s);
        gelu_inplace_fp16(reinterpret_cast<__half*>(x), seq_len * dim, s);
    }, py::arg("x"), py::arg("bias"), py::arg("seq_len"), py::arg("dim"),
       py::arg("stream") = 0);

    m.def("gate_geglu_merged_fp16", [](uintptr_t merged, uintptr_t out,
                                        int seq, int half_dim, uintptr_t stream) {
        gate_geglu_merged_fp16(reinterpret_cast<const __half*>(merged),
                                   reinterpret_cast<__half*>(out), seq, half_dim, to_stream(stream));
    }, py::arg("merged"), py::arg("out"), py::arg("seq"), py::arg("half_dim"), py::arg("stream") = 0);

    m.def("mul_fp16", [](uintptr_t a, uintptr_t b, uintptr_t out,
                         int n, uintptr_t stream) {
        mul_fp16(reinterpret_cast<const __half*>(a),
                 reinterpret_cast<const __half*>(b),
                 reinterpret_cast<__half*>(out), n, to_stream(stream));
    }, py::arg("a"), py::arg("b"), py::arg("out"), py::arg("n"), py::arg("stream") = 0);

    // Merged GEGLU (tanh-approx GELU) → FP8 (FP16 input, matches pi05 FFN quant path)
    m.def("gate_geglu_merged_fp8_fp16", [](uintptr_t merged, uintptr_t out,
                                            int seq, int half_dim,
                                            uintptr_t d_scale, uintptr_t stream) {
        gate_geglu_merged_fp8_fp16(reinterpret_cast<const __half*>(merged),
                                       typed_ptr<__nv_fp8_e4m3>(out), seq, half_dim,
                                       reinterpret_cast<const float*>(d_scale), to_stream(stream));
    }, py::arg("merged"), py::arg("out"), py::arg("seq"), py::arg("half_dim"),
       py::arg("d_scale"), py::arg("stream") = 0);

    // Norm FP16 → FP8 (fused, with scale)
    m.def("rms_norm_fp8_fp16", [](uintptr_t x, uintptr_t weight, uintptr_t out,
                                    int seq_len, int dim, float eps,
                                    uintptr_t d_scale, uintptr_t stream) {
        rms_norm_fp8_fp16(reinterpret_cast<const __half*>(x), reinterpret_cast<const __half*>(weight),
                           typed_ptr<__nv_fp8_e4m3>(out), seq_len, dim, eps,
                           reinterpret_cast<const float*>(d_scale), to_stream(stream));
    }, py::arg("x"), py::arg("weight"), py::arg("out"),
       py::arg("seq_len"), py::arg("dim"), py::arg("eps") = 1e-6f,
       py::arg("d_scale") = 0, py::arg("stream") = 0);

    // RMSNorm → FP8 without weight (FP16, verbatim production rms_norm_fp8_static_k)
    m.def("rms_norm_fp8_noweight_fp16", [](uintptr_t x, uintptr_t out,
                                            int seq_len, int dim,
                                            uintptr_t d_scale, uintptr_t stream) {
        rms_norm_fp8_noweight_fp16(reinterpret_cast<const __half*>(x),
                                    typed_ptr<__nv_fp8_e4m3>(out), seq_len, dim,
                                    reinterpret_cast<const float*>(d_scale), to_stream(stream));
    }, py::arg("x"), py::arg("out"),
       py::arg("seq_len"), py::arg("dim"),
       py::arg("d_scale"), py::arg("stream") = 0);

    // Residual + RMSNorm → FP8 without weight (FP16, matches production res_rms_fp8_static_k)
    m.def("residual_add_rms_norm_fp8_noweight_fp16", [](uintptr_t residual, uintptr_t x,
                                                          uintptr_t out,
                                                          int seq_len, int dim,
                                                          uintptr_t d_scale, uintptr_t stream) {
        residual_add_rms_norm_fp8_noweight_fp16(reinterpret_cast<__half*>(residual),
                                                  reinterpret_cast<const __half*>(x),
                                                  typed_ptr<__nv_fp8_e4m3>(out), seq_len, dim,
                                                  reinterpret_cast<const float*>(d_scale), to_stream(stream));
    }, py::arg("residual"), py::arg("x"), py::arg("out"),
       py::arg("seq_len"), py::arg("dim"),
       py::arg("d_scale"), py::arg("stream") = 0);

    // Residual + RMSNorm → FP8 (FP16)
    m.def("residual_add_rms_norm_fp8_fp16", [](uintptr_t residual, uintptr_t x,
                                                 uintptr_t weight, uintptr_t out,
                                                 int seq_len, int dim, float eps,
                                                 uintptr_t d_scale, uintptr_t stream) {
        residual_add_rms_norm_fp8_fp16(reinterpret_cast<__half*>(residual),
                                        reinterpret_cast<const __half*>(x),
                                        reinterpret_cast<const __half*>(weight),
                                        typed_ptr<__nv_fp8_e4m3>(out), seq_len, dim, eps,
                                        reinterpret_cast<const float*>(d_scale), to_stream(stream));
    }, py::arg("residual"), py::arg("x"), py::arg("weight"), py::arg("out"),
       py::arg("seq_len"), py::arg("dim"), py::arg("eps") = 1e-6f,
       py::arg("d_scale") = 0, py::arg("stream") = 0);

    // Split SiLU → FP8 (FP16, separate gate/up)
    m.def("silu_mul_split_fp8_fp16", [](uintptr_t gate, uintptr_t up, uintptr_t out,
                                         int n, uintptr_t d_scale, uintptr_t stream) {
        silu_mul_split_fp8_fp16(reinterpret_cast<const __half*>(gate),
                                 reinterpret_cast<const __half*>(up),
                                 typed_ptr<__nv_fp8_e4m3>(out), n,
                                 reinterpret_cast<const float*>(d_scale), to_stream(stream));
    }, py::arg("gate"), py::arg("up"), py::arg("out"),
       py::arg("n"), py::arg("d_scale"), py::arg("stream") = 0);

    // ── Production-exact kernels (no weight, no scale) ──

    // RMSNorm → FP8 (no weight, no d_scale). Matches pi05 fused_rms_fp8.
    m.def("plain_rms_fp8_fp16", [](uintptr_t x, uintptr_t out,
                                     int seq_len, int dim, uintptr_t stream) {
        plain_rms_fp8_fp16(reinterpret_cast<const __half*>(x),
                            typed_ptr<__nv_fp8_e4m3>(out), seq_len, dim, to_stream(stream));
    }, py::arg("x"), py::arg("out"), py::arg("seq_len"), py::arg("dim"),
       py::arg("stream") = 0);

    // Residual + RMSNorm → FP8 (no weight, no d_scale). Matches pi05 res_rms_fp8_k.
    m.def("plain_res_rms_fp8_fp16", [](uintptr_t residual, uintptr_t x,
                                         uintptr_t out, int seq_len, int dim,
                                         uintptr_t stream) {
        plain_res_rms_fp8_fp16(reinterpret_cast<__half*>(residual),
                                reinterpret_cast<const __half*>(x),
                                typed_ptr<__nv_fp8_e4m3>(out), seq_len, dim, to_stream(stream));
    }, py::arg("residual"), py::arg("x"), py::arg("out"),
       py::arg("seq_len"), py::arg("dim"), py::arg("stream") = 0);

    // Cast FP16 → FP8 (no scale). Matches pi05 cast_fp16_fp8_k.
    m.def("cast_fp16_fp8", [](uintptr_t input, uintptr_t output, int n, uintptr_t stream) {
        cast_fp16_fp8(reinterpret_cast<const __half*>(input),
                       typed_ptr<__nv_fp8_e4m3>(output), n, to_stream(stream));
    }, py::arg("input"), py::arg("output"), py::arg("n"), py::arg("stream") = 0);

    // Quantize FP16→FP8
    m.def("quantize_fp8_static_fp16", [](uintptr_t input, uintptr_t output,
                                          uintptr_t d_scale, int n, uintptr_t stream) {
        quantize_fp8_static_fp16(reinterpret_cast<const __half*>(input),
                                  typed_ptr<__nv_fp8_e4m3>(output),
                                  reinterpret_cast<const float*>(d_scale), n, to_stream(stream));
    }, py::arg("input"), py::arg("output"), py::arg("d_scale"), py::arg("n"), py::arg("stream") = 0);

    // ── Decoder fused kernels (FP16, matching pi05 ae_forward_static) ──
    m.def("fused_adarms_fp8_static_fp16", [](uintptr_t x, uintptr_t style,
            uintptr_t out, uintptr_t gate_out, int S, int D, uintptr_t descale, uintptr_t stream) {
        fused_adarms_fp8_static_fp16(reinterpret_cast<const __half*>(x), reinterpret_cast<const __half*>(style),
            typed_ptr<__nv_fp8_e4m3>(out), reinterpret_cast<__half*>(gate_out),
            S, D, reinterpret_cast<const float*>(descale), to_stream(stream));
    }, py::arg("x"), py::arg("style"), py::arg("out"), py::arg("gate_out"),
       py::arg("S"), py::arg("D"), py::arg("descale"), py::arg("stream") = 0);

    m.def("gate_res_adarms_fp8_static_fp16", [](uintptr_t gemm_out, uintptr_t prev_gate,
            uintptr_t residual, uintptr_t style, uintptr_t fp8_out, uintptr_t gate_out,
            int S, int D, uintptr_t descale, uintptr_t stream) {
        gate_res_adarms_fp8_static_fp16(reinterpret_cast<const __half*>(gemm_out),
            reinterpret_cast<const __half*>(prev_gate), reinterpret_cast<__half*>(residual),
            reinterpret_cast<const __half*>(style), typed_ptr<__nv_fp8_e4m3>(fp8_out),
            reinterpret_cast<__half*>(gate_out), S, D, reinterpret_cast<const float*>(descale), to_stream(stream));
    }, py::arg("gemm_out"), py::arg("prev_gate"), py::arg("residual"), py::arg("style"),
       py::arg("fp8_out"), py::arg("gate_out"), py::arg("S"), py::arg("D"), py::arg("descale"), py::arg("stream") = 0);

    m.def("geglu_fp8_static_fp16", [](uintptr_t merged, uintptr_t out, int S, int H,
            uintptr_t descale, uintptr_t stream) {
        geglu_fp8_static_fp16(reinterpret_cast<const __half*>(merged), typed_ptr<__nv_fp8_e4m3>(out),
            S, H, reinterpret_cast<const float*>(descale), to_stream(stream));
    }, py::arg("merged"), py::arg("out"), py::arg("S"), py::arg("H"), py::arg("descale"), py::arg("stream") = 0);

    m.def("gate_res_fp16", [](uintptr_t gemm_out, uintptr_t gate, uintptr_t residual, int n, uintptr_t stream) {
        gate_res_fp16(reinterpret_cast<const __half*>(gemm_out), reinterpret_cast<const __half*>(gate),
            reinterpret_cast<__half*>(residual), n, to_stream(stream));
    }, py::arg("gemm_out"), py::arg("gate"), py::arg("residual"), py::arg("n"), py::arg("stream") = 0);

    m.def("adarms_fp16", [](uintptr_t x, uintptr_t style, uintptr_t out, uintptr_t gate_out,
            int S, int D, uintptr_t stream) {
        adarms_fp16(reinterpret_cast<const __half*>(x), reinterpret_cast<const __half*>(style),
            reinterpret_cast<__half*>(out), reinterpret_cast<__half*>(gate_out), S, D, to_stream(stream));
    }, py::arg("x"), py::arg("style"), py::arg("out"), py::arg("gate_out"),
       py::arg("S"), py::arg("D"), py::arg("stream") = 0);

    // Simple bias add (pi05 bias_k)
    m.def("add_bias_fp16", [](uintptr_t x, uintptr_t b, int S, int D, uintptr_t stream) {
        add_bias_fp16(reinterpret_cast<__half*>(x), reinterpret_cast<const __half*>(b),
                       S, D, to_stream(stream));
    }, py::arg("x"), py::arg("b"), py::arg("S"), py::arg("D"), py::arg("stream") = 0);

    // cuBLAS NN GEMM: C = A @ B + beta * C (pi05 gmm)
    // Requires FvkContext for cuBLAS handle.
    m.def("gmm_fp16", [](FvkContext& ctx, uintptr_t A, uintptr_t B, uintptr_t C,
                           int M, int N, int K, float beta, uintptr_t stream) {
        gmm_fp16(ctx.cublas_handle,
                  reinterpret_cast<const __half*>(A), reinterpret_cast<const __half*>(B),
                  reinterpret_cast<__half*>(C), M, N, K, beta, to_stream(stream));
    }, py::arg("ctx"), py::arg("A"), py::arg("B"), py::arg("C"),
       py::arg("M"), py::arg("N"), py::arg("K"), py::arg("beta") = 0.0f, py::arg("stream") = 0);

    m.def("gmm_fp16_alpha", [](FvkContext& ctx, uintptr_t A, uintptr_t B, uintptr_t C,
                               int M, int N, int K, float alpha, float beta,
                               uintptr_t stream) {
        gmm_fp16_alpha(ctx.cublas_handle,
                       reinterpret_cast<const __half*>(A),
                       reinterpret_cast<const __half*>(B),
                       reinterpret_cast<__half*>(C),
                       M, N, K, alpha, beta, to_stream(stream));
    }, py::arg("ctx"), py::arg("A"), py::arg("B"), py::arg("C"),
       py::arg("M"), py::arg("N"), py::arg("K"), py::arg("alpha"),
       py::arg("beta") = 0.0f, py::arg("stream") = 0);

    m.def("gmm_fp16_out_fp32", [](FvkContext& ctx, uintptr_t A, uintptr_t B, uintptr_t C,
                                  int M, int N, int K, uintptr_t stream) {
        gmm_fp16_out_fp32(ctx.cublas_handle,
                          reinterpret_cast<const __half*>(A),
                          reinterpret_cast<const __half*>(B),
                          reinterpret_cast<float*>(C),
                          M, N, K, to_stream(stream));
    }, py::arg("ctx"), py::arg("A"), py::arg("B"), py::arg("C"),
       py::arg("M"), py::arg("N"), py::arg("K"), py::arg("stream") = 0);

    m.def("action_update_from_fp32", [](uintptr_t delta, uintptr_t bias, uintptr_t noise,
                                        int S, int D, float dt, bool residual,
                                        uintptr_t stream) {
        action_update_from_fp32(reinterpret_cast<const float*>(delta),
                                reinterpret_cast<const __half*>(bias),
                                reinterpret_cast<__half*>(noise),
                                S, D, dt, residual, to_stream(stream));
    }, py::arg("delta"), py::arg("bias"), py::arg("noise"),
       py::arg("S"), py::arg("D"), py::arg("dt"),
       py::arg("residual") = true, py::arg("stream") = 0);

    // FP8 GEMM with device descale → FP16 output (pi05 gmm_fp8_kn_descale)
    m.def("fp8_gemm_descale_fp16", [](uintptr_t A, uintptr_t B, uintptr_t C,
            int M, int N, int K, uintptr_t act_descale, uintptr_t w_descale, uintptr_t stream) {
        fp8_gemm_descale_fp16(to_ptr(A), to_ptr(B), to_ptr(C), M, N, K,
            reinterpret_cast<const float*>(act_descale), reinterpret_cast<const float*>(w_descale),
            to_stream(stream));
    }, py::arg("A"), py::arg("B"), py::arg("C"),
       py::arg("M"), py::arg("N"), py::arg("K"),
       py::arg("act_descale"), py::arg("w_descale"), py::arg("stream") = 0);

    // FP8 GEMM with device descale → FP32 output (for models with activations > FP16 range)
    m.def("fp8_gemm_descale_f32out", [](uintptr_t A, uintptr_t B, uintptr_t C,
            int M, int N, int K, uintptr_t act_descale, uintptr_t w_descale, uintptr_t stream) {
        fp8_gemm_descale_f32out(to_ptr(A), to_ptr(B), to_ptr(C), M, N, K,
            reinterpret_cast<const float*>(act_descale), reinterpret_cast<const float*>(w_descale),
            to_stream(stream));
    }, py::arg("A"), py::arg("B"), py::arg("C"),
       py::arg("M"), py::arg("N"), py::arg("K"),
       py::arg("act_descale"), py::arg("w_descale"), py::arg("stream") = 0);

    // FP8 GEMM with device descale → BF16 output (Pi0-FAST decode_step path)
    m.def("fp8_gemm_descale_bf16out", [](uintptr_t A, uintptr_t B, uintptr_t C,
            int M, int N, int K, uintptr_t act_descale, uintptr_t w_descale, uintptr_t stream) {
        fp8_gemm_descale_bf16out(to_ptr(A), to_ptr(B), to_ptr(C), M, N, K,
            reinterpret_cast<const float*>(act_descale), reinterpret_cast<const float*>(w_descale),
            to_stream(stream));
    }, py::arg("A"), py::arg("B"), py::arg("C"),
       py::arg("M"), py::arg("N"), py::arg("K"),
       py::arg("act_descale"), py::arg("w_descale"), py::arg("stream") = 0);

    // cuBLAS decomposed attention (GQA, matching pi05 engine)
    // Requires FvkContext for cuBLAS handle.
    m.def("attention_qkv_fp16", [](FvkContext& ctx, uintptr_t Q, uintptr_t K, uintptr_t V,
                                    uintptr_t logits, uintptr_t out,
                                    int S, int S_kv, int NH, int HD,
                                    float attn_scale, uintptr_t stream) {
        attention_qkv_fp16(ctx.cublas_handle,
                            reinterpret_cast<const __half*>(Q),
                            reinterpret_cast<const __half*>(K),
                            reinterpret_cast<const __half*>(V),
                            reinterpret_cast<__half*>(logits),
                            reinterpret_cast<__half*>(out),
                            S, S_kv, NH, HD, attn_scale, to_stream(stream));
    }, py::arg("ctx"), py::arg("Q"), py::arg("K"), py::arg("V"),
       py::arg("logits"), py::arg("out"),
       py::arg("S"), py::arg("S_kv"), py::arg("NH"), py::arg("HD"),
       py::arg("attn_scale") = 1.0f, py::arg("stream") = 0);

    // Fixed-shape cuBLAS decomposed attention. S_kv_max is graph-captured;
    // seqused_k is a device int32[1] containing the valid K/V rows.
    m.def("attention_qkv_fp16_seqused", [](FvkContext& ctx, uintptr_t Q, uintptr_t K, uintptr_t V,
                                    uintptr_t logits, uintptr_t out,
                                    int S, int S_kv_max, int NH, int HD,
                                    uintptr_t seqused_k, float attn_scale, uintptr_t stream) {
        attention_qkv_fp16_seqused(ctx.cublas_handle,
                            reinterpret_cast<const __half*>(Q),
                            reinterpret_cast<const __half*>(K),
                            reinterpret_cast<const __half*>(V),
                            reinterpret_cast<__half*>(logits),
                            reinterpret_cast<__half*>(out),
                            S, S_kv_max, NH, HD,
                            reinterpret_cast<const int*>(seqused_k),
                            attn_scale, to_stream(stream));
    }, py::arg("ctx"), py::arg("Q"), py::arg("K"), py::arg("V"),
       py::arg("logits"), py::arg("out"),
       py::arg("S"), py::arg("S_kv_max"), py::arg("NH"), py::arg("HD"),
       py::arg("seqused_k"), py::arg("attn_scale") = 1.0f, py::arg("stream") = 0);

#ifdef FLASHRT_HAVE_THOR_VLA_KERNELS
    m.def("attention_qkv_fp16_seqused_v2", [](FvkContext& ctx, uintptr_t Q, uintptr_t K, uintptr_t V,
                                    uintptr_t logits, uintptr_t out,
                                    int S, int S_kv_max, int NH, int HD,
                                    uintptr_t seqused_k, float attn_scale, uintptr_t stream) {
        attention_qkv_fp16_seqused_v2(ctx.cublas_handle,
                            reinterpret_cast<const __half*>(Q),
                            reinterpret_cast<const __half*>(K),
                            reinterpret_cast<const __half*>(V),
                            reinterpret_cast<__half*>(logits),
                            reinterpret_cast<__half*>(out),
                            S, S_kv_max, NH, HD,
                            reinterpret_cast<const int*>(seqused_k),
                            attn_scale, to_stream(stream));
    }, py::arg("ctx"), py::arg("Q"), py::arg("K"), py::arg("V"),
       py::arg("logits"), py::arg("out"),
       py::arg("S"), py::arg("S_kv_max"), py::arg("NH"), py::arg("HD"),
       py::arg("seqused_k"), py::arg("attn_scale") = 1.0f, py::arg("stream") = 0,
       "seqused attention with the -inf mask folded into softmax "
       "(one fewer kernel than the mask + softmax chain)");
#endif  // FLASHRT_HAVE_THOR_VLA_KERNELS

    // Padded attention: supports odd S_kv (pads logits lda to even).
    // logits buffer must have room for S*NH * (S_kv + S_kv%2) elements.
    m.def("attention_qkv_fp16_padded", [](FvkContext& ctx, uintptr_t Q, uintptr_t K, uintptr_t V,
                                    uintptr_t logits, uintptr_t out,
                                    int S, int S_kv, int NH, int HD,
                                    float attn_scale, uintptr_t stream) {
        attention_qkv_fp16_padded(ctx.cublas_handle,
                            reinterpret_cast<const __half*>(Q),
                            reinterpret_cast<const __half*>(K),
                            reinterpret_cast<const __half*>(V),
                            reinterpret_cast<__half*>(logits),
                            reinterpret_cast<__half*>(out),
                            S, S_kv, NH, HD, attn_scale, to_stream(stream));
    }, py::arg("ctx"), py::arg("Q"), py::arg("K"), py::arg("V"),
       py::arg("logits"), py::arg("out"),
       py::arg("S"), py::arg("S_kv"), py::arg("NH"), py::arg("HD"),
       py::arg("attn_scale") = 1.0f, py::arg("stream") = 0);

    // State-masked attention: single call with AR mask for Pi0 state token.
    m.def("attention_qkv_fp16_state_masked", [](FvkContext& ctx, uintptr_t Q, uintptr_t K, uintptr_t V,
                                    uintptr_t logits, uintptr_t out,
                                    int S, int S_kv, int NH, int HD,
                                    int state_nk, float attn_scale, uintptr_t stream) {
        attention_qkv_fp16_state_masked(ctx.cublas_handle,
                            reinterpret_cast<const __half*>(Q),
                            reinterpret_cast<const __half*>(K),
                            reinterpret_cast<const __half*>(V),
                            reinterpret_cast<__half*>(logits),
                            reinterpret_cast<__half*>(out),
                            S, S_kv, NH, HD, state_nk, attn_scale, to_stream(stream));
    }, py::arg("ctx"), py::arg("Q"), py::arg("K"), py::arg("V"),
       py::arg("logits"), py::arg("out"),
       py::arg("S"), py::arg("S_kv"), py::arg("NH"), py::arg("HD"),
       py::arg("state_nk"), py::arg("attn_scale") = 1.0f, py::arg("stream") = 0);

    m.def("softmax_fp16", [](uintptr_t data, int rows, int cols, uintptr_t stream) {
        softmax_fp16(reinterpret_cast<__half*>(data), rows, cols, to_stream(stream));
    }, py::arg("data"), py::arg("rows"), py::arg("cols"), py::arg("stream") = 0);

    // ── CUTLASS FP8 GEMMs (SM100/SM110, pi05-equivalent tile configs) ──
#ifdef ENABLE_SM100_CUTLASS
    m.def("cutlass_fp8_sq", [](uintptr_t A, uintptr_t B, uintptr_t D,
                                 int M, int N, int K, float alpha, float beta, uintptr_t stream) {
        return cutlass_fp8_sq(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K, alpha, beta, to_stream(stream));
    }, py::arg("A"), py::arg("B"), py::arg("D"),
       py::arg("M"), py::arg("N"), py::arg("K"),
       py::arg("alpha") = 1.0f, py::arg("beta") = 0.0f, py::arg("stream") = 0);

    m.def("cutlass_fp8_t1", [](uintptr_t A, uintptr_t B, uintptr_t D,
                                 int M, int N, int K, float alpha, float beta, uintptr_t stream) {
        return cutlass_fp8_t1(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K, alpha, beta, to_stream(stream));
    }, py::arg("A"), py::arg("B"), py::arg("D"),
       py::arg("M"), py::arg("N"), py::arg("K"),
       py::arg("alpha") = 1.0f, py::arg("beta") = 0.0f, py::arg("stream") = 0);

    m.def("cutlass_fp8_wide", [](uintptr_t A, uintptr_t B, uintptr_t D,
                                   int M, int N, int K, float alpha, float beta, uintptr_t stream) {
        return cutlass_fp8_wide(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K, alpha, beta, to_stream(stream));
    }, py::arg("A"), py::arg("B"), py::arg("D"),
       py::arg("M"), py::arg("N"), py::arg("K"),
       py::arg("alpha") = 1.0f, py::arg("beta") = 0.0f, py::arg("stream") = 0);

    m.def("cutlass_fp8_plain", [](uintptr_t A, uintptr_t B, uintptr_t D,
                                    int M, int N, int K, float alpha, float beta, uintptr_t stream) {
        return cutlass_fp8_plain(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K, alpha, beta, to_stream(stream));
    }, py::arg("A"), py::arg("B"), py::arg("D"),
       py::arg("M"), py::arg("N"), py::arg("K"),
       py::arg("alpha") = 1.0f, py::arg("beta") = 0.0f, py::arg("stream") = 0);

    m.def("cutlass_fp8_gelu", [](uintptr_t A, uintptr_t B, uintptr_t D,
                                   int M, int N, int K, float alpha, float beta, uintptr_t stream) {
        return cutlass_fp8_gelu(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K, alpha, beta, to_stream(stream));
    }, py::arg("A"), py::arg("B"), py::arg("D"),
       py::arg("M"), py::arg("N"), py::arg("K"),
       py::arg("alpha") = 1.0f, py::arg("beta") = 0.0f, py::arg("stream") = 0);

    // ── CUTLASS FP16 GEMMs (FP16 path, NT layout — B is [N,K] row-major) ──
    m.def("cutlass_fp16_plain", [](uintptr_t A, uintptr_t B, uintptr_t D,
                                     int M, int N, int K, float alpha, float beta, uintptr_t stream) {
        return cutlass_fp16_plain(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K, alpha, beta, to_stream(stream));
    }, py::arg("A"), py::arg("B"), py::arg("D"),
       py::arg("M"), py::arg("N"), py::arg("K"),
       py::arg("alpha") = 1.0f, py::arg("beta") = 0.0f, py::arg("stream") = 0);

    m.def("cutlass_fp16_sq", [](uintptr_t A, uintptr_t B, uintptr_t D,
                                  int M, int N, int K, float alpha, float beta, uintptr_t stream) {
        return cutlass_fp16_sq(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K, alpha, beta, to_stream(stream));
    }, py::arg("A"), py::arg("B"), py::arg("D"),
       py::arg("M"), py::arg("N"), py::arg("K"),
       py::arg("alpha") = 1.0f, py::arg("beta") = 0.0f, py::arg("stream") = 0);

    m.def("cutlass_fp16_t1", [](uintptr_t A, uintptr_t B, uintptr_t D,
                                  int M, int N, int K, float alpha, float beta, uintptr_t stream) {
        return cutlass_fp16_t1(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K, alpha, beta, to_stream(stream));
    }, py::arg("A"), py::arg("B"), py::arg("D"),
       py::arg("M"), py::arg("N"), py::arg("K"),
       py::arg("alpha") = 1.0f, py::arg("beta") = 0.0f, py::arg("stream") = 0);

    m.def("cutlass_fp16_wide", [](uintptr_t A, uintptr_t B, uintptr_t D,
                                    int M, int N, int K, float alpha, float beta, uintptr_t stream) {
        return cutlass_fp16_wide(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K, alpha, beta, to_stream(stream));
    }, py::arg("A"), py::arg("B"), py::arg("D"),
       py::arg("M"), py::arg("N"), py::arg("K"),
       py::arg("alpha") = 1.0f, py::arg("beta") = 0.0f, py::arg("stream") = 0);

    m.def("cutlass_fp16_k64", [](uintptr_t A, uintptr_t B, uintptr_t D,
                                  int M, int N, int K, float alpha, float beta, uintptr_t stream) {
        return cutlass_fp16_k64(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K, alpha, beta, to_stream(stream));
    }, py::arg("A"), py::arg("B"), py::arg("D"),
       py::arg("M"), py::arg("N"), py::arg("K"),
       py::arg("alpha") = 1.0f, py::arg("beta") = 0.0f, py::arg("stream") = 0);

    m.def("cutlass_fp16_2sm21", [](uintptr_t A, uintptr_t B, uintptr_t D,
                                    int M, int N, int K, float alpha, float beta, uintptr_t stream) {
        return cutlass_fp16_2sm21(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K, alpha, beta, to_stream(stream));
    }, py::arg("A"), py::arg("B"), py::arg("D"),
       py::arg("M"), py::arg("N"), py::arg("K"),
       py::arg("alpha") = 1.0f, py::arg("beta") = 0.0f, py::arg("stream") = 0);

    m.def("cutlass_fp16_k64_gelu", [](uintptr_t A, uintptr_t B, uintptr_t D,
                                       int M, int N, int K, float alpha, float beta, uintptr_t stream) {
        return cutlass_fp16_k64_gelu(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K, alpha, beta, to_stream(stream));
    }, py::arg("A"), py::arg("B"), py::arg("D"),
       py::arg("M"), py::arg("N"), py::arg("K"),
       py::arg("alpha") = 1.0f, py::arg("beta") = 0.0f, py::arg("stream") = 0);

    m.def("cutlass_fp16_sq_gelu", [](uintptr_t A, uintptr_t B, uintptr_t D,
                                      int M, int N, int K, float alpha, float beta, uintptr_t stream) {
        return cutlass_fp16_sq_gelu(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K, alpha, beta, to_stream(stream));
    }, py::arg("A"), py::arg("B"), py::arg("D"),
       py::arg("M"), py::arg("N"), py::arg("K"),
       py::arg("alpha") = 1.0f, py::arg("beta") = 0.0f, py::arg("stream") = 0);

    m.def("cutlass_fp16_k64_mul_aux", [](uintptr_t A, uintptr_t B, uintptr_t Aux, uintptr_t D,
                                          int M, int N, int K, uintptr_t stream) {
        return cutlass_fp16_k64_mul_aux(to_ptr(A), to_ptr(B), to_ptr(Aux), to_ptr(D),
                                         M, N, K, to_stream(stream));
    }, py::arg("A"), py::arg("B"), py::arg("Aux"), py::arg("D"),
       py::arg("M"), py::arg("N"), py::arg("K"), py::arg("stream") = 0);

    // Path C foundation: vendored production sm100_gemm_tma_warpspecialized
    // kernel struct, single GEMM.  Must match cutlass_fp16_sq isolation
    // perf before extending to multi-mainloop megakernel.
    m.def("flashrt_megakernel_single_fp16",
          [](uintptr_t A, uintptr_t B, uintptr_t D, int M, int N, int K,
             float alpha, float beta, uintptr_t stream) {
              return flashrt_megakernel_single_fp16(
                  to_ptr(A), to_ptr(B), to_ptr(D), M, N, K,
                  alpha, beta, to_stream(stream));
          },
          py::arg("A"), py::arg("B"), py::arg("D"),
          py::arg("M"), py::arg("N"), py::arg("K"),
          py::arg("alpha") = 1.0f, py::arg("beta") = 0.0f,
          py::arg("stream") = 0);

    // GeGLU megakernel: one launch computes hidden = GELU(X @ W_gate) * (X @ W_up).
    // The two sub-GEMMs share one tcgen05.alloc; each CTA work tile runs the
    // gate GEMM then the up GEMM in series via a single AccumulatorPipeline.
    m.def("flashrt_megakernel_geglu_fp16",
          [](uintptr_t X, uintptr_t W_gate, uintptr_t W_up,
             uintptr_t D_gate_scratch, uintptr_t hidden,
             int M, int N, int K, uintptr_t stream) {
              return flashrt_megakernel_geglu_fp16(
                  to_ptr(X), to_ptr(W_gate), to_ptr(W_up),
                  to_ptr(D_gate_scratch), to_ptr(hidden),
                  M, N, K, to_stream(stream));
          },
          py::arg("X"), py::arg("W_gate"), py::arg("W_up"),
          py::arg("D_gate_scratch"), py::arg("hidden"),
          py::arg("M"), py::arg("N"), py::arg("K"),
          py::arg("stream") = 0);

    // Fused GeGLU + down-proj with residual: the GeGLU megakernel and the
    // down GEMM (beta=1) are bundled inside one .cu entry (two launches).
    m.def("flashrt_megakernel_geglu_g8_fp16",
          [](uintptr_t X, uintptr_t W_gate, uintptr_t W_up,
             uintptr_t W_down,
             uintptr_t hidden_scratch, uintptr_t x_inout,
             int M, int H, int D, uintptr_t stream) {
              return flashrt_megakernel_geglu_g8_fp16(
                  to_ptr(X), to_ptr(W_gate), to_ptr(W_up),
                  to_ptr(W_down),
                  to_ptr(hidden_scratch), to_ptr(x_inout),
                  M, H, D, to_stream(stream));
          },
          py::arg("X"), py::arg("W_gate"), py::arg("W_up"),
          py::arg("W_down"),
          py::arg("hidden_scratch"), py::arg("x_inout"),
          py::arg("M"), py::arg("H"), py::arg("D"),
          py::arg("stream") = 0);

    // Bundle: rms_norm + QKV (k64) in one C entry.
    m.def("flashrt_rms_qkv_fp16",
          [](uintptr_t x, uintptr_t rms_weight, uintptr_t x_norm,
             uintptr_t qkv_weight, uintptr_t qkv_out,
             int M, int D, int N_qkv, float rms_eps, uintptr_t stream) {
              return flashrt_rms_qkv_fp16(
                  to_ptr(x), to_ptr(rms_weight), to_ptr(x_norm),
                  to_ptr(qkv_weight), to_ptr(qkv_out),
                  M, D, N_qkv, rms_eps, to_stream(stream));
          },
          py::arg("x"), py::arg("rms_weight"), py::arg("x_norm"),
          py::arg("qkv_weight"), py::arg("qkv_out"),
          py::arg("M"), py::arg("D"), py::arg("N_qkv"),
          py::arg("rms_eps") = 1e-6f, py::arg("stream") = 0);

    // Bundled FFN block: rms_norm + GeGLU megakernel + down-proj + residual
    // in one C entry.
    m.def("flashrt_encoder_ffn_block_fp16",
          [](uintptr_t x_resid, uintptr_t rms_weight, uintptr_t x_norm,
             uintptr_t W_gate, uintptr_t W_up, uintptr_t W_down,
             uintptr_t gate_scratch, uintptr_t hidden_scratch,
             int M, int H, int D, float rms_eps, uintptr_t stream) {
              return flashrt_encoder_ffn_block_fp16(
                  to_ptr(x_resid), to_ptr(rms_weight), to_ptr(x_norm),
                  to_ptr(W_gate), to_ptr(W_up), to_ptr(W_down),
                  to_ptr(gate_scratch), to_ptr(hidden_scratch),
                  M, H, D, rms_eps, to_stream(stream));
          },
          py::arg("x_resid"), py::arg("rms_weight"), py::arg("x_norm"),
          py::arg("W_gate"), py::arg("W_up"), py::arg("W_down"),
          py::arg("gate_scratch"), py::arg("hidden_scratch"),
          py::arg("M"), py::arg("H"), py::arg("D"),
          py::arg("rms_eps") = 1e-6f, py::arg("stream") = 0);

#ifdef FLASHRT_HAVE_SM100_ENCODER_MLP
    // Path C encoder MLP megakernel scaffold (WIP, off by default; built only
    // with -DFLASHRT_BUILD_SM100_ENCODER_MLP=ON).
    m.def("encoder_mlp_fused_fp16",
          [](uintptr_t X, uintptr_t W_gate, uintptr_t W_up, uintptr_t W_down,
             uintptr_t gate_buf, uintptr_t up_buf, uintptr_t hid_buf, uintptr_t out,
             int M, int N_out, int K, int H, uintptr_t stream) {
              return encoder_mlp_fused_fp16(
                  to_ptr(X), to_ptr(W_gate), to_ptr(W_up), to_ptr(W_down),
                  to_ptr(gate_buf), to_ptr(up_buf), to_ptr(hid_buf), to_ptr(out),
                  M, N_out, K, H, to_stream(stream));
          },
          py::arg("X"), py::arg("W_gate"), py::arg("W_up"), py::arg("W_down"),
          py::arg("gate_buf"), py::arg("up_buf"), py::arg("hid_buf"), py::arg("out"),
          py::arg("M"), py::arg("N_out"), py::arg("K"), py::arg("H"),
          py::arg("stream") = 0);
#endif

#ifdef FLASHRT_HAVE_SM100_SWEEP
    // FP16 tile-sweep bench dispatch (off by default; built only with
    // -DFLASHRT_BUILD_SM100_SWEEP=ON).
    m.def("cutlass_fp16_sweep", [](int variant, uintptr_t A, uintptr_t B, uintptr_t D,
                                    int M, int N, int K, float alpha, float beta, uintptr_t stream) {
        return cutlass_fp16_sweep(variant, to_ptr(A), to_ptr(B), to_ptr(D),
                                  M, N, K, alpha, beta, to_stream(stream));
    }, py::arg("variant"), py::arg("A"), py::arg("B"), py::arg("D"),
       py::arg("M"), py::arg("N"), py::arg("K"),
       py::arg("alpha") = 1.0f, py::arg("beta") = 0.0f, py::arg("stream") = 0);
    m.def("cutlass_fp16_sweep_count", []() { return cutlass_fp16_sweep_count(); });
#endif

    // FP32 output variants — for models with activations exceeding FP16 range
    m.def("cutlass_fp8_sq_f32out", [](uintptr_t A, uintptr_t B, uintptr_t D,
                                       int M, int N, int K, float alpha, float beta, uintptr_t stream) {
        return cutlass_fp8_sq_f32out(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K, alpha, beta, to_stream(stream));
    }, py::arg("A"), py::arg("B"), py::arg("D"),
       py::arg("M"), py::arg("N"), py::arg("K"),
       py::arg("alpha") = 1.0f, py::arg("beta") = 0.0f, py::arg("stream") = 0);

    m.def("cutlass_fp8_wide_f32out", [](uintptr_t A, uintptr_t B, uintptr_t D,
                                         int M, int N, int K, float alpha, float beta, uintptr_t stream) {
        return cutlass_fp8_wide_f32out(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K, alpha, beta, to_stream(stream));
    }, py::arg("A"), py::arg("B"), py::arg("D"),
       py::arg("M"), py::arg("N"), py::arg("K"),
       py::arg("alpha") = 1.0f, py::arg("beta") = 0.0f, py::arg("stream") = 0);

    // BF16 output variants — for models trained in BF16 with large activations
    m.def("cutlass_fp8_sq_bf16out", [](uintptr_t A, uintptr_t B, uintptr_t D,
                                        int M, int N, int K, float alpha, float beta, uintptr_t stream) {
        return cutlass_fp8_sq_bf16out(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K, alpha, beta, to_stream(stream));
    }, py::arg("A"), py::arg("B"), py::arg("D"),
       py::arg("M"), py::arg("N"), py::arg("K"),
       py::arg("alpha") = 1.0f, py::arg("beta") = 0.0f, py::arg("stream") = 0);

    m.def("cutlass_fp8_wide_bf16out", [](uintptr_t A, uintptr_t B, uintptr_t D,
                                          int M, int N, int K, float alpha, float beta, uintptr_t stream) {
        return cutlass_fp8_wide_bf16out(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K, alpha, beta, to_stream(stream));
    }, py::arg("A"), py::arg("B"), py::arg("D"),
       py::arg("M"), py::arg("N"), py::arg("K"),
       py::arg("alpha") = 1.0f, py::arg("beta") = 0.0f, py::arg("stream") = 0);

    m.def("cutlass_fp8_t1_bf16out", [](uintptr_t A, uintptr_t B, uintptr_t D,
                                        int M, int N, int K, float alpha, float beta, uintptr_t stream) {
        return cutlass_fp8_t1_bf16out(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K, alpha, beta, to_stream(stream));
    }, py::arg("A"), py::arg("B"), py::arg("D"),
       py::arg("M"), py::arg("N"), py::arg("K"),
       py::arg("alpha") = 1.0f, py::arg("beta") = 0.0f, py::arg("stream") = 0);

    m.def("has_cutlass_sm100", []() { return true; });
#else
    m.def("has_cutlass_sm100", []() { return false; });
#endif

    // BF16 noweight norm kernels (always available, not SM100-gated)
    m.def("rms_norm_fp8_noweight_bf16", [](uintptr_t x, uintptr_t out,
            int seq_len, int dim, uintptr_t d_scale, uintptr_t stream) {
        rms_norm_fp8_noweight_bf16(reinterpret_cast<const __nv_bfloat16*>(x),
            reinterpret_cast<__nv_fp8_e4m3*>(out), seq_len, dim,
            reinterpret_cast<const float*>(d_scale), to_stream(stream));
    }, py::arg("x"), py::arg("out"), py::arg("seq_len"), py::arg("dim"),
       py::arg("d_scale"), py::arg("stream") = 0);

    m.def("residual_add_rms_norm_fp8_noweight_bf16", [](uintptr_t residual, uintptr_t x,
            uintptr_t out, int seq_len, int dim, uintptr_t d_scale, uintptr_t stream) {
        residual_add_rms_norm_fp8_noweight_bf16(reinterpret_cast<__nv_bfloat16*>(residual),
            reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<__nv_fp8_e4m3*>(out),
            seq_len, dim, reinterpret_cast<const float*>(d_scale), to_stream(stream));
    }, py::arg("residual"), py::arg("x"), py::arg("out"),
       py::arg("seq_len"), py::arg("dim"), py::arg("d_scale"), py::arg("stream") = 0);

    // Hardware info
    m.def("get_sm_version", []() {
        int device;
        cudaGetDevice(&device);
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, device);
        return prop.major * 10 + prop.minor;
    });

#ifdef ENABLE_NVFP4
    m.def("has_nvfp4", []() { return true; });
#else
    m.def("has_nvfp4", []() { return false; });
#endif

    // ── Attention dispatch ──
    m.def("load_fmha_library", [](const std::string& path) {
        return load_fmha_library(path.c_str());
    }, py::arg("path"));

    m.def("load_fmha_strided_library", [](const std::string& path) {
        return load_fmha_strided_library(path.c_str());
    }, py::arg("path"));

    m.def("has_cutlass_fmha", &has_cutlass_fmha);

    m.def("fmha_forward", [](uintptr_t Q, uintptr_t K, uintptr_t V, uintptr_t O,
                              int seq_q, int seq_kv, int num_heads, int head_dim,
                              float scale, uintptr_t stream) {
        return fmha_forward(typed_ptr<__nv_bfloat16>(Q), typed_ptr<__nv_bfloat16>(K),
                            typed_ptr<__nv_bfloat16>(V), typed_ptr<__nv_bfloat16>(O),
                            seq_q, seq_kv, num_heads, head_dim, scale, to_stream(stream));
    }, py::arg("Q"), py::arg("K"), py::arg("V"), py::arg("O"),
       py::arg("seq_q"), py::arg("seq_kv"), py::arg("num_heads"), py::arg("head_dim"),
       py::arg("scale") = 1.0f, py::arg("stream") = 0);

    m.def("fmha_strided_forward", [](uintptr_t qkv_buf, uintptr_t O,
                                      int seq, int num_heads, int head_dim,
                                      float scale, uintptr_t stream) {
        return fmha_strided_forward(typed_ptr<__nv_bfloat16>(qkv_buf),
                                     typed_ptr<__nv_bfloat16>(O),
                                     seq, num_heads, head_dim, scale, to_stream(stream));
    }, py::arg("qkv_buf"), py::arg("O"),
       py::arg("seq"), py::arg("num_heads"), py::arg("head_dim"),
       py::arg("scale") = 1.0f, py::arg("stream") = 0);

    // Full strided FMHA: Q/K/V separate pointers + batch + strides
    // Used by SigLIP multi-view: batch=NV, seq=256, stride=3*D
    m.def("fmha_strided_full", [](uintptr_t Q, uintptr_t K, uintptr_t V, uintptr_t O,
                                   int batch, int seq_q, int seq_kv,
                                   int nheads_q, int nheads_kv, int head_dim,
                                   int stride_q, int stride_kv, uintptr_t stream) {
        return fmha_strided_full(to_ptr(Q), to_ptr(K), to_ptr(V), to_ptr(O),
                                  batch, seq_q, seq_kv, nheads_q, nheads_kv, head_dim,
                                  stride_q, stride_kv, to_stream(stream));
    }, py::arg("Q"), py::arg("K"), py::arg("V"), py::arg("O"),
       py::arg("batch"), py::arg("seq_q"), py::arg("seq_kv"),
       py::arg("nheads_q"), py::arg("nheads_kv"), py::arg("head_dim"),
       py::arg("stride_q"), py::arg("stride_kv"), py::arg("stream") = 0);

    // ── DiT kernels (GROOT N1.6) ──

    // LayerNorm without affine parameters (elementwise_affine=False)
    m.def("layer_norm_no_affine_fp16", [](uintptr_t x, uintptr_t out,
                                           int seq_len, int dim, float eps, uintptr_t stream) {
        extern void layer_norm_no_affine_fp16(const __half*, __half*, int, int, float, cudaStream_t);
        layer_norm_no_affine_fp16(reinterpret_cast<const __half*>(x),
                                   reinterpret_cast<__half*>(out),
                                   seq_len, dim, eps, to_stream(stream));
    }, py::arg("x"), py::arg("out"),
       py::arg("seq_len"), py::arg("dim"), py::arg("eps") = 1e-5f, py::arg("stream") = 0);

    // Fused AdaLayerNorm: LN(x, no_affine) * (1 + scale) + shift
    m.def("ada_layer_norm_fp16", [](uintptr_t x, uintptr_t scale, uintptr_t shift,
                                     uintptr_t out, int seq_len, int dim, float eps, uintptr_t stream) {
        extern void ada_layer_norm_fp16(const __half*, const __half*, const __half*,
                                         __half*, int, int, float, cudaStream_t);
        ada_layer_norm_fp16(reinterpret_cast<const __half*>(x),
                             reinterpret_cast<const __half*>(scale),
                             reinterpret_cast<const __half*>(shift),
                             reinterpret_cast<__half*>(out),
                             seq_len, dim, eps, to_stream(stream));
    }, py::arg("x"), py::arg("scale"), py::arg("shift"),
       py::arg("out"), py::arg("seq_len"), py::arg("dim"),
       py::arg("eps") = 1e-5f, py::arg("stream") = 0);

    // ── GPU memory ops (CUDA Graph compatible, explicit stream) ──
    m.def("gpu_copy", [](uintptr_t dst, uintptr_t src, int nbytes, uintptr_t stream) {
        extern void gpu_copy_async(void*, const void*, size_t, cudaStream_t);
        gpu_copy_async(reinterpret_cast<void*>(dst), reinterpret_cast<const void*>(src),
                        nbytes, to_stream(stream));
    }, py::arg("dst"), py::arg("src"), py::arg("nbytes"), py::arg("stream") = 0);

    m.def("concat2_bf16", [](uintptr_t a, uintptr_t b, uintptr_t out,
                             int rows, int cols_a, int cols_b,
                             uintptr_t stream) {
        concat2_bf16(
            reinterpret_cast<const __nv_bfloat16*>(a),
            reinterpret_cast<const __nv_bfloat16*>(b),
            reinterpret_cast<__nv_bfloat16*>(out),
            rows, cols_a, cols_b, to_stream(stream));
    }, py::arg("a"), py::arg("b"), py::arg("out"),
       py::arg("rows"), py::arg("cols_a"), py::arg("cols_b"),
       py::arg("stream") = 0);

    m.def("cuda_read_i32_sync", [](uintptr_t src, uintptr_t stream) {
        int host = 0;
        cudaStream_t st = to_stream(stream);
        cudaError_t err = cudaMemcpyAsync(
            &host, reinterpret_cast<const void*>(src), sizeof(int),
            cudaMemcpyDeviceToHost, st);
        if (err != cudaSuccess) {
            throw std::runtime_error(cudaGetErrorString(err));
        }
        err = cudaStreamSynchronize(st);
        if (err != cudaSuccess) {
            throw std::runtime_error(cudaGetErrorString(err));
        }
        return host;
    }, py::arg("src"), py::arg("stream") = 0);

    m.def("gpu_fill_neginf_fp16", [](uintptr_t dst, int n, uintptr_t stream) {
        extern void gpu_fill_neginf_fp16(__half*, int, cudaStream_t);
        gpu_fill_neginf_fp16(reinterpret_cast<__half*>(dst), n, to_stream(stream));
    }, py::arg("dst"), py::arg("n"), py::arg("stream") = 0);

    m.def("gpu_strided_copy_fp16", [](uintptr_t src, uintptr_t dst,
                                       int rows, int dst_cols, int src_stride, int col_offset,
                                       uintptr_t stream) {
        extern void gpu_strided_copy_fp16(const __half*, __half*, int, int, int, int, cudaStream_t);
        gpu_strided_copy_fp16(reinterpret_cast<const __half*>(src), reinterpret_cast<__half*>(dst),
                               rows, dst_cols, src_stride, col_offset, to_stream(stream));
    }, py::arg("src"), py::arg("dst"),
       py::arg("rows"), py::arg("dst_cols"), py::arg("src_stride"), py::arg("col_offset"),
       py::arg("stream") = 0);

    m.def("gpu_cast_fp32_to_fp16", [](uintptr_t src, uintptr_t dst, int n, uintptr_t stream) {
        extern void gpu_cast_fp32_to_fp16(const float*, __half*, int, cudaStream_t);
        gpu_cast_fp32_to_fp16(reinterpret_cast<const float*>(src),
                               reinterpret_cast<__half*>(dst), n, to_stream(stream));
    }, py::arg("src"), py::arg("dst"), py::arg("n"), py::arg("stream") = 0);

    m.def("gpu_euler_step", [](uintptr_t actions, uintptr_t velocity,
                                int T, int action_dim, float dt, int vel_elem_offset,
                                uintptr_t stream) {
        extern void gpu_euler_step(float*, const __half*, int, int, float, int, cudaStream_t);
        gpu_euler_step(reinterpret_cast<float*>(actions),
                        reinterpret_cast<const __half*>(velocity),
                        T, action_dim, dt, vel_elem_offset, to_stream(stream));
    }, py::arg("actions"), py::arg("velocity"),
       py::arg("T"), py::arg("action_dim"), py::arg("dt"), py::arg("vel_elem_offset"),
       py::arg("stream") = 0);

    // SiLU in-place FP16 (for DiT action encoder)
    m.def("silu_inplace_fp16", [](uintptr_t x, int n, uintptr_t stream) {
        extern void silu_inplace_fp16(__half*, int, cudaStream_t);
        silu_inplace_fp16(reinterpret_cast<__half*>(x), n, to_stream(stream));
    }, py::arg("x"), py::arg("n"), py::arg("stream") = 0);

    // Fused add + SiLU in-place: a = silu(a + b). Used by Pi0 action_time_mlp.
    m.def("fused_add_silu_fp16", [](uintptr_t a, uintptr_t b, int n, uintptr_t stream) {
        extern void fused_add_silu_fp16(__half*, const __half*, int, cudaStream_t);
        fused_add_silu_fp16(reinterpret_cast<__half*>(a),
                            reinterpret_cast<const __half*>(b), n, to_stream(stream));
    }, py::arg("a"), py::arg("b"), py::arg("n"), py::arg("stream") = 0);

    m.def("fused_add_silu_bf16", [](uintptr_t a, uintptr_t b, int n, uintptr_t stream) {
        extern void fused_add_silu_bf16(__nv_bfloat16*, const __nv_bfloat16*, int, cudaStream_t);
        fused_add_silu_bf16(reinterpret_cast<__nv_bfloat16*>(a),
                            reinterpret_cast<const __nv_bfloat16*>(b), n, to_stream(stream));
    }, py::arg("a"), py::arg("b"), py::arg("n"), py::arg("stream") = 0);

    // ReLU in-place FP16 (for DiT action decoder)
    m.def("relu_inplace_fp16", [](uintptr_t x, int n, uintptr_t stream) {
        extern void relu_inplace_fp16(__half*, int, cudaStream_t);
        relu_inplace_fp16(reinterpret_cast<__half*>(x), n, to_stream(stream));
    }, py::arg("x"), py::arg("n"), py::arg("stream") = 0);

    m.def("relu_inplace_bf16", [](uintptr_t x, int n, uintptr_t stream) {
        extern void relu_inplace_bf16(__nv_bfloat16*, int, cudaStream_t);
        relu_inplace_bf16(reinterpret_cast<__nv_bfloat16*>(x), n, to_stream(stream));
    }, py::arg("x"), py::arg("n"), py::arg("stream") = 0);

    m.def("relu2_inplace_bf16", [](uintptr_t x, int n, uintptr_t stream) {
        const auto shape = kernel_shape({{"n", n}});
        require_kernel(n >= 0, "relu2_inplace_bf16", "n must be non-negative", shape);
        if (n == 0) {
            return;
        }
        require_kernel_ptrs("relu2_inplace_bf16", {{"x", x}}, shape);
        extern void relu2_inplace_bf16(__nv_bfloat16*, int, cudaStream_t);
        relu2_inplace_bf16(reinterpret_cast<__nv_bfloat16*>(x), n, to_stream(stream));
    }, py::arg("x"), py::arg("n"), py::arg("stream") = 0);

    // GQA KV repeat interleave (for Qwen3 8→16 heads)
    m.def("gpu_repeat_interleave_heads", [](uintptr_t src, uintptr_t dst,
                                             int S, int NH_src, int HD, int repeat, uintptr_t stream) {
        extern void gpu_repeat_interleave_heads(const __half*, __half*, int, int, int, int, cudaStream_t);
        gpu_repeat_interleave_heads(reinterpret_cast<const __half*>(src),
                                     reinterpret_cast<__half*>(dst),
                                     S, NH_src, HD, repeat, to_stream(stream));
    }, py::arg("src"), py::arg("dst"),
       py::arg("S"), py::arg("NH_src"), py::arg("HD"), py::arg("repeat"),
       py::arg("stream") = 0);

    // Qwen3 RoPE (rotate_half style, in-place)
    m.def("rope_rotate_half_fp16", [](uintptr_t x, uintptr_t cos_table, uintptr_t sin_table,
                                       int S, int NH, int HD, uintptr_t stream) {
        extern void rope_rotate_half_fp16(__half*, const __half*, const __half*, int, int, int, cudaStream_t);
        rope_rotate_half_fp16(reinterpret_cast<__half*>(x),
                               reinterpret_cast<const __half*>(cos_table),
                               reinterpret_cast<const __half*>(sin_table),
                               S, NH, HD, to_stream(stream));
    }, py::arg("x"), py::arg("cos_table"), py::arg("sin_table"),
       py::arg("S"), py::arg("NH"), py::arg("HD"), py::arg("stream") = 0);

#ifdef FLASHRT_HAVE_THOR_VLA_KERNELS
    // ── Vectorized fp16 backbone helpers (16-byte loads; additive) ──
    m.def("rms_norm_fp16_vec", [](uintptr_t x, uintptr_t w, uintptr_t out,
                                  int rows, int dim, float eps,
                                  uintptr_t stream) -> int {
        return rms_norm_fp16_vec(reinterpret_cast<const __half*>(x),
                                 reinterpret_cast<const __half*>(w),
                                 reinterpret_cast<__half*>(out),
                                 rows, dim, eps, to_stream(stream));
    }, py::arg("x"), py::arg("w"), py::arg("out"), py::arg("rows"),
       py::arg("dim"), py::arg("eps") = 1e-6f, py::arg("stream") = 0);

    m.def("layer_norm_fp16_vec", [](uintptr_t x, uintptr_t w, uintptr_t b,
                                    uintptr_t out, int rows, int dim,
                                    float eps, uintptr_t stream) -> int {
        return layer_norm_fp16_vec(reinterpret_cast<const __half*>(x),
                                   reinterpret_cast<const __half*>(w),
                                   reinterpret_cast<const __half*>(b),
                                   reinterpret_cast<__half*>(out),
                                   rows, dim, eps, to_stream(stream));
    }, py::arg("x"), py::arg("w"), py::arg("b"), py::arg("out"),
       py::arg("rows"), py::arg("dim"), py::arg("eps") = 1e-6f,
       py::arg("stream") = 0);

    m.def("layer_norm_fp8_static_fp16_vec",
          [](uintptr_t x, uintptr_t w, uintptr_t b, uintptr_t out,
             uintptr_t d_scale, int rows, int dim, float eps,
             uintptr_t stream) -> int {
        return layer_norm_fp8_static_fp16_vec(
            reinterpret_cast<const __half*>(x),
            reinterpret_cast<const __half*>(w),
            reinterpret_cast<const __half*>(b),
            reinterpret_cast<__nv_fp8_e4m3*>(out),
            reinterpret_cast<const float*>(d_scale),
            rows, dim, eps, to_stream(stream));
    }, py::arg("x"), py::arg("w"), py::arg("b"), py::arg("out"),
       py::arg("d_scale"), py::arg("rows"), py::arg("dim"),
       py::arg("eps") = 1e-6f, py::arg("stream") = 0);

    m.def("rope_rotate_half_fp16_vec", [](uintptr_t x, uintptr_t cos_table,
                                          uintptr_t sin_table, int S, int NH,
                                          int HD, uintptr_t stream) -> int {
        return rope_rotate_half_fp16_vec(
            reinterpret_cast<__half*>(x),
            reinterpret_cast<const __half*>(cos_table),
            reinterpret_cast<const __half*>(sin_table),
            S, NH, HD, to_stream(stream));
    }, py::arg("x"), py::arg("cos_table"), py::arg("sin_table"),
       py::arg("S"), py::arg("NH"), py::arg("HD"), py::arg("stream") = 0);

    m.def("quantize_fp8_static_fp16_vec", [](uintptr_t in, uintptr_t out,
                                             uintptr_t d_scale, int n,
                                             uintptr_t stream) -> int {
        return quantize_fp8_static_fp16_vec(
            reinterpret_cast<const __half*>(in),
            reinterpret_cast<__nv_fp8_e4m3*>(out),
            reinterpret_cast<const float*>(d_scale), n, to_stream(stream));
    }, py::arg("in"), py::arg("out"), py::arg("d_scale"), py::arg("n"),
       py::arg("stream") = 0);

    m.def("residual_add_fp16_vec", [](uintptr_t residual, uintptr_t x, int n,
                                      uintptr_t stream) -> int {
        return residual_add_fp16_vec(reinterpret_cast<__half*>(residual),
                                     reinterpret_cast<const __half*>(x),
                                     n, to_stream(stream));
    }, py::arg("residual"), py::arg("x"), py::arg("n"), py::arg("stream") = 0);

    m.def("gpu_repeat_interleave_heads_vec", [](uintptr_t src, uintptr_t dst,
                                                int S, int NH_src, int HD,
                                                int repeat,
                                                uintptr_t stream) -> int {
        return gpu_repeat_interleave_heads_vec(
            reinterpret_cast<const __half*>(src),
            reinterpret_cast<__half*>(dst),
            S, NH_src, HD, repeat, to_stream(stream));
    }, py::arg("src"), py::arg("dst"), py::arg("S"), py::arg("NH_src"),
       py::arg("HD"), py::arg("repeat"), py::arg("stream") = 0);

#endif  // FLASHRT_HAVE_THOR_VLA_KERNELS

    // MHA batched cuBLAS attention (for DiT — per-head independent attention)
    m.def("attention_mha_fp16", [](FvkContext& ctx, uintptr_t Q, uintptr_t K, uintptr_t V,
                                    uintptr_t logits, uintptr_t out,
                                    int S_q, int S_kv, int NH, int HD,
                                    float attn_scale, uintptr_t stream) {
        extern void attention_mha_fp16(cublasHandle_t, const __half*, const __half*, const __half*,
                                        __half*, __half*, int, int, int, int, float, cudaStream_t);
        attention_mha_fp16(ctx.cublas_handle,
                            reinterpret_cast<const __half*>(Q),
                            reinterpret_cast<const __half*>(K),
                            reinterpret_cast<const __half*>(V),
                            reinterpret_cast<__half*>(logits),
                            reinterpret_cast<__half*>(out),
                            S_q, S_kv, NH, HD, attn_scale, to_stream(stream));
    }, py::arg("ctx"), py::arg("Q"), py::arg("K"), py::arg("V"),
       py::arg("logits"), py::arg("out"),
       py::arg("S_q"), py::arg("S_kv"), py::arg("NH"), py::arg("HD"),
       py::arg("attn_scale") = 1.0f, py::arg("stream") = 0);

    // Causal MHA — N1.7 Qwen3-VL LLM (is_causal=True per HF). Same layout
    // and cuBLAS path as attention_mha_fp16; differs only in the softmax
    // step (strict upper-triangular mask via softmax_causal_fp16).
    m.def("attention_mha_causal_fp16",
          [](FvkContext& ctx, uintptr_t Q, uintptr_t K, uintptr_t V,
             uintptr_t logits, uintptr_t out,
             int S_q, int S_kv, int NH, int HD,
             float attn_scale, uintptr_t stream) {
        extern void attention_mha_causal_fp16(
            cublasHandle_t, const __half*, const __half*, const __half*,
            __half*, __half*, int, int, int, int, float, cudaStream_t);
        attention_mha_causal_fp16(ctx.cublas_handle,
                                   reinterpret_cast<const __half*>(Q),
                                   reinterpret_cast<const __half*>(K),
                                   reinterpret_cast<const __half*>(V),
                                   reinterpret_cast<__half*>(logits),
                                   reinterpret_cast<__half*>(out),
                                   S_q, S_kv, NH, HD, attn_scale,
                                   to_stream(stream));
    }, py::arg("ctx"), py::arg("Q"), py::arg("K"), py::arg("V"),
       py::arg("logits"), py::arg("out"),
       py::arg("S_q"), py::arg("S_kv"), py::arg("NH"), py::arg("HD"),
       py::arg("attn_scale") = 1.0f, py::arg("stream") = 0);

    // FA2 bindings (fvk.attention_fa2_fwd_fp16/bf16) moved to a separate
    // pybind module flash_rt_fa2.so — see csrc/fa2_bindings.cpp. This
    // keeps flash_rt_kernels.so small and fast to rebuild.

    // ── DiT bf16 helpers (Phase 5a-2) ────────────────────────────────
    m.def("layer_norm_no_affine_bf16",
          [](uintptr_t x, uintptr_t out, int seq_len, int dim, float eps,
             uintptr_t stream) {
        extern void layer_norm_no_affine_bf16(
            const __nv_bfloat16*, __nv_bfloat16*, int, int, float, cudaStream_t);
        layer_norm_no_affine_bf16(
            reinterpret_cast<const __nv_bfloat16*>(x),
            reinterpret_cast<__nv_bfloat16*>(out),
            seq_len, dim, eps, to_stream(stream));
    }, py::arg("x"), py::arg("out"), py::arg("seq_len"), py::arg("dim"),
       py::arg("eps") = 1e-5f, py::arg("stream") = 0);

    m.def("ada_layer_norm_bf16",
          [](uintptr_t x, uintptr_t scale, uintptr_t shift, uintptr_t out,
             int seq_len, int dim, float eps, uintptr_t stream) {
        extern void ada_layer_norm_bf16(
            const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*,
            __nv_bfloat16*, int, int, float, cudaStream_t);
        ada_layer_norm_bf16(
            reinterpret_cast<const __nv_bfloat16*>(x),
            reinterpret_cast<const __nv_bfloat16*>(scale),
            reinterpret_cast<const __nv_bfloat16*>(shift),
            reinterpret_cast<__nv_bfloat16*>(out),
            seq_len, dim, eps, to_stream(stream));
    }, py::arg("x"), py::arg("scale"), py::arg("shift"), py::arg("out"),
       py::arg("seq_len"), py::arg("dim"),
       py::arg("eps") = 1e-5f, py::arg("stream") = 0);

    m.def("add_bias_add_bf16",
          [](uintptr_t x, uintptr_t b, uintptr_t r, int S, int D, uintptr_t stream) {
        extern int add_bias_add_bf16(__nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*,
                                     int, int, cudaStream_t);
        return add_bias_add_bf16(reinterpret_cast<__nv_bfloat16*>(x),
                                 reinterpret_cast<const __nv_bfloat16*>(b),
                                 reinterpret_cast<const __nv_bfloat16*>(r), S, D, to_stream(stream));
    }, py::arg("x"), py::arg("b"), py::arg("r"), py::arg("S"), py::arg("D"), py::arg("stream") = 0,
       "x = bf16(bf16(x + b[col]) + r): add_bias_bf16 then residual_add in one pass.");
    m.def("add_bias_bf16",
          [](uintptr_t x, uintptr_t b, int S, int D, uintptr_t stream) {
        extern void add_bias_bf16(
            __nv_bfloat16*, const __nv_bfloat16*, int, int, cudaStream_t);
        add_bias_bf16(reinterpret_cast<__nv_bfloat16*>(x),
                       reinterpret_cast<const __nv_bfloat16*>(b),
                       S, D, to_stream(stream));
    }, py::arg("x"), py::arg("b"), py::arg("S"), py::arg("D"),
       py::arg("stream") = 0);

#ifdef FLASHRT_ENABLE_LINGBOT_VA_SM89
    // ── Wan2.2 / LingBot-VA AdaLN (arch-neutral) ──
    m.def("wan_adaln_ln_fp8", [](uintptr_t x, uintptr_t ss_table, uintptr_t tproj,
                                  uintptr_t out_fp8, uintptr_t act_scale,
                                  int B, int S, int D, int scale_idx, int shift_idx,
                                  float eps, uintptr_t stream) {
        flash_rt::wan_adaln::wan_adaln_ln_fp8(
            x, ss_table, tproj, out_fp8, act_scale,
            B, S, D, scale_idx, shift_idx, eps, stream);
    }, py::arg("x"), py::arg("ss_table"), py::arg("tproj"),
       py::arg("out_fp8"), py::arg("act_scale"),
       py::arg("B"), py::arg("S"), py::arg("D"),
       py::arg("scale_idx"), py::arg("shift_idx"),
       py::arg("eps") = 1e-6f, py::arg("stream") = 0,
       "LayerNorm (no affine) + per-token AdaLN modulate + FP8 static quant.");

    m.def("wan_adaln_residual_ln_fp8",
          [](uintptr_t residual, uintptr_t x, uintptr_t gate_vec,
             uintptr_t ss_table, uintptr_t tproj,
             uintptr_t out_fp8, uintptr_t act_scale,
             int B, int S, int D, int scale_idx, int shift_idx,
             float eps, uintptr_t stream) {
        flash_rt::wan_adaln::wan_adaln_residual_ln_fp8(
            residual, x, gate_vec, ss_table, tproj, out_fp8, act_scale,
            B, S, D, scale_idx, shift_idx, eps, stream);
    }, py::arg("residual"), py::arg("x"), py::arg("gate_vec_fp32"),
       py::arg("ss_table"), py::arg("tproj"),
       py::arg("out_fp8"), py::arg("act_scale"),
       py::arg("B"), py::arg("S"), py::arg("D"),
       py::arg("scale_idx"), py::arg("shift_idx"),
       py::arg("eps") = 1e-6f, py::arg("stream") = 0,
       "residual += x*gate, then AdaLN(LayerNorm) + FP8 static quant.");

    m.def("wan_adaln_residual_ln_bf16",
          [](uintptr_t residual, uintptr_t x, uintptr_t gate_vec,
             uintptr_t ss_table, uintptr_t tproj, uintptr_t out_bf16,
             int B, int S, int D, int scale_idx, int shift_idx,
             float eps, uintptr_t stream) {
        flash_rt::wan_adaln::wan_adaln_residual_ln_bf16(
            residual, x, gate_vec, ss_table, tproj, out_bf16,
            B, S, D, scale_idx, shift_idx, eps, stream);
    }, py::arg("residual"), py::arg("x"), py::arg("gate_vec"),
       py::arg("ss_table"), py::arg("tproj"), py::arg("out_bf16"),
       py::arg("B"), py::arg("S"), py::arg("D"),
       py::arg("scale_idx"), py::arg("shift_idx"),
       py::arg("eps") = 1e-6f, py::arg("stream") = 0,
       "residual += x*gate, then AdaLN(LayerNorm) with bf16 output.");

    m.def("wan_gated_residual_bf16",
          [](uintptr_t residual, uintptr_t x, uintptr_t gate_vec,
             int B, int S, int D, uintptr_t stream) {
        flash_rt::wan_adaln::wan_gated_residual_bf16(
            residual, x, gate_vec, B, S, D, stream);
    }, py::arg("residual"), py::arg("x"), py::arg("gate_vec_fp32"),
       py::arg("B"), py::arg("S"), py::arg("D"), py::arg("stream") = 0,
       "residual += x * gate_vec, bf16 round on the sum only. gate_vec is fp32 "
       "(the eager block never rounds it) and may be 0 for a plain add.");

    m.def("wan_adaln_residual_ln_fp8_block128",
          [](uintptr_t residual, uintptr_t x, uintptr_t gate_vec, uintptr_t ss_table,
             uintptr_t tproj, uintptr_t out_fp8, uintptr_t out_scale,
             int B, int S, int D, int scale_idx, int shift_idx, float eps,
             uintptr_t stream, int tp_bcast) {
        flash_rt::wan_adaln::wan_adaln_residual_ln_fp8_block128(
            residual, x, gate_vec, ss_table, tproj, out_fp8, out_scale,
            B, S, D, scale_idx, shift_idx, eps, stream, tp_bcast);
    }, py::arg("residual"), py::arg("x"), py::arg("gate_vec_fp32"),
       py::arg("ss_table_fp32"), py::arg("tproj_bf16"), py::arg("out_fp8"),
       py::arg("out_scale_fp32"), py::arg("B"), py::arg("S"), py::arg("D"),
       py::arg("scale_idx"), py::arg("shift_idx"), py::arg("eps") = 1e-6f,
       py::arg("stream") = 0, py::arg("tp_bcast") = 0,
       "AdaLN + LayerNorm emitting FP8 with 128-wide per-token scales in one "
       "launch, bit-identical to this kernel followed by "
       "fp8_per_token_block128_quant_bf16.");

    m.def("wan_gated_residual_sstp_adaln_fp8_block128",
          [](uintptr_t residual, uintptr_t x, uintptr_t xbias, uintptr_t gate_ss_row,
             uintptr_t gate_tp, uintptr_t ss_table, uintptr_t tproj, uintptr_t out_fp8,
             uintptr_t out_scale, int B, int S, int D, int scale_idx, int shift_idx,
             float eps, uintptr_t stream, int tp_bcast) {
        flash_rt::wan_adaln::wan_gated_residual_sstp_adaln_fp8_block128(
            residual, x, xbias, gate_ss_row, gate_tp, ss_table, tproj, out_fp8,
            out_scale, B, S, D, scale_idx, shift_idx, eps, stream, tp_bcast);
    }, py::arg("residual"), py::arg("x"), py::arg("xbias_bf16"),
       py::arg("gate_ss_row_fp32"), py::arg("gate_tp_fp32"), py::arg("ss_table_fp32"),
       py::arg("tproj_bf16"), py::arg("out_fp8"), py::arg("out_scale_fp32"),
       py::arg("B"), py::arg("S"), py::arg("D"), py::arg("scale_idx"),
       py::arg("shift_idx"), py::arg("eps") = 1e-6f, py::arg("stream") = 0,
       py::arg("tp_bcast") = 0,
       "wan_gated_residual_sstp_bias_bf16 then wan_adaln_residual_ln_fp8_block128 "
       "(x = 0) on the updated residual, in one launch; bit-identical to the pair.");

    m.def("wan_gated_residual_sstp_bias_bf16",
          [](uintptr_t residual, uintptr_t x, uintptr_t bias_bf16, uintptr_t ss_row,
             uintptr_t tp, int B, int S, int D, uintptr_t stream, int tp_bcast) {
        flash_rt::wan_adaln::wan_gated_residual_sstp_bias_bf16(
            residual, x, bias_bf16, ss_row, tp, B, S, D, stream, tp_bcast);
    }, py::arg("residual"), py::arg("x"), py::arg("bias_bf16"), py::arg("ss_row_fp32"),
       py::arg("tp_fp32"), py::arg("B"), py::arg("S"), py::arg("D"),
       py::arg("stream") = 0, py::arg("tp_bcast") = 0,
       "As wan_gated_residual_sstp_bf16, with the producer's bias folded in: the "
       "caller skips its add_bias_bf16 launch over x. bf16(fp32(x) + fp32(bias[d])) "
       "then the same gate multiply and residual add, so it is exactly the two "
       "launches it replaces. bias_bf16 is [D] and may be 0.");

    m.def("wan_gated_residual_bias_bf16",
          [](uintptr_t residual, uintptr_t x, uintptr_t bias_bf16, uintptr_t gate_vec,
             int B, int S, int D, uintptr_t stream) {
        flash_rt::wan_adaln::wan_gated_residual_bias_bf16(
            residual, x, bias_bf16, gate_vec, B, S, D, stream);
    }, py::arg("residual"), py::arg("x"), py::arg("bias_bf16"),
       py::arg("gate_vec_fp32"), py::arg("B"), py::arg("S"), py::arg("D"),
       py::arg("stream") = 0,
       "As wan_gated_residual_bf16, with the producer's bias folded in before the "
       "gate multiply. bias_bf16 is [D] and may be 0.");

#endif  // FLASHRT_ENABLE_LINGBOT_VA_SM89
    m.def("cast_fp16_to_bf16",
          [](uintptr_t in, uintptr_t out, int n, uintptr_t stream) {
        extern void cast_fp16_to_bf16(
            const __half*, __nv_bfloat16*, int, cudaStream_t);
        cast_fp16_to_bf16(reinterpret_cast<const __half*>(in),
                           reinterpret_cast<__nv_bfloat16*>(out),
                           n, to_stream(stream));
    }, py::arg("in"), py::arg("out"), py::arg("n"), py::arg("stream") = 0);

    m.def("cast_bf16_to_fp16",
          [](uintptr_t in, uintptr_t out, int n, uintptr_t stream) {
        extern void cast_bf16_to_fp16(
            const __nv_bfloat16*, __half*, int, cudaStream_t);
        cast_bf16_to_fp16(reinterpret_cast<const __nv_bfloat16*>(in),
                           reinterpret_cast<__half*>(out),
                           n, to_stream(stream));
    }, py::arg("in"), py::arg("out"), py::arg("n"), py::arg("stream") = 0);

    // ── DiT bf16 attention path (Phase 5a-2) ─────────────────────────
    m.def("softmax_bf16", [](uintptr_t data, int rows, int cols,
                              uintptr_t stream) {
        extern void softmax_bf16(__nv_bfloat16*, int, int, cudaStream_t);
        softmax_bf16(reinterpret_cast<__nv_bfloat16*>(data),
                      rows, cols, to_stream(stream));
    }, py::arg("data"), py::arg("rows"), py::arg("cols"),
       py::arg("stream") = 0);

    m.def("gpu_fill_neginf_bf16", [](uintptr_t x, int n, uintptr_t stream) {
        extern void gpu_fill_neginf_bf16(__nv_bfloat16*, int, cudaStream_t);
        gpu_fill_neginf_bf16(reinterpret_cast<__nv_bfloat16*>(x),
                              n, to_stream(stream));
    }, py::arg("x"), py::arg("n"), py::arg("stream") = 0);

    m.def("attention_mha_bf16",
          [](FvkContext& ctx, uintptr_t Q, uintptr_t K, uintptr_t V,
             uintptr_t logits, uintptr_t out,
             int S_q, int S_kv, int NH, int HD,
             float attn_scale, int logits_kv_stride, uintptr_t stream) {
        extern void attention_mha_bf16(
            cublasHandle_t, const __nv_bfloat16*, const __nv_bfloat16*,
            const __nv_bfloat16*, __nv_bfloat16*, __nv_bfloat16*,
            int, int, int, int, float, int, cudaStream_t);
        attention_mha_bf16(ctx.cublas_handle,
                            reinterpret_cast<const __nv_bfloat16*>(Q),
                            reinterpret_cast<const __nv_bfloat16*>(K),
                            reinterpret_cast<const __nv_bfloat16*>(V),
                            reinterpret_cast<__nv_bfloat16*>(logits),
                            reinterpret_cast<__nv_bfloat16*>(out),
                            S_q, S_kv, NH, HD, attn_scale,
                            logits_kv_stride, to_stream(stream));
    }, py::arg("ctx"), py::arg("Q"), py::arg("K"), py::arg("V"),
       py::arg("logits"), py::arg("out"),
       py::arg("S_q"), py::arg("S_kv"), py::arg("NH"), py::arg("HD"),
       py::arg("attn_scale") = 1.0f, py::arg("logits_kv_stride") = 0,
       py::arg("stream") = 0);

#ifdef FLASHRT_HAVE_THOR_VLA_KERNELS
    // Masked-softmax MHA variants: no -inf logits pre-fill needed (the
    // softmax reads/writes only the valid S_kv columns).
    m.def("attention_mha_fp16_masked",
          [](FvkContext& ctx, uintptr_t Q, uintptr_t K, uintptr_t V,
             uintptr_t logits, uintptr_t out,
             int S_q, int S_kv, int NH, int HD,
             float attn_scale, uintptr_t stream) {
        attention_mha_fp16_masked(ctx.cublas_handle,
                            reinterpret_cast<const __half*>(Q),
                            reinterpret_cast<const __half*>(K),
                            reinterpret_cast<const __half*>(V),
                            reinterpret_cast<__half*>(logits),
                            reinterpret_cast<__half*>(out),
                            S_q, S_kv, NH, HD, attn_scale, to_stream(stream));
    }, py::arg("ctx"), py::arg("Q"), py::arg("K"), py::arg("V"),
       py::arg("logits"), py::arg("out"),
       py::arg("S_q"), py::arg("S_kv"), py::arg("NH"), py::arg("HD"),
       py::arg("attn_scale") = 1.0f, py::arg("stream") = 0);

    m.def("attention_mha_bf16_masked",
          [](FvkContext& ctx, uintptr_t Q, uintptr_t K, uintptr_t V,
             uintptr_t logits, uintptr_t out,
             int S_q, int S_kv, int NH, int HD,
             float attn_scale, int logits_kv_stride, int qkv_token_stride,
             uintptr_t stream) {
        attention_mha_bf16_masked(ctx.cublas_handle,
                            reinterpret_cast<const __nv_bfloat16*>(Q),
                            reinterpret_cast<const __nv_bfloat16*>(K),
                            reinterpret_cast<const __nv_bfloat16*>(V),
                            reinterpret_cast<__nv_bfloat16*>(logits),
                            reinterpret_cast<__nv_bfloat16*>(out),
                            S_q, S_kv, NH, HD, attn_scale,
                            logits_kv_stride, qkv_token_stride,
                            to_stream(stream));
    }, py::arg("ctx"), py::arg("Q"), py::arg("K"), py::arg("V"),
       py::arg("logits"), py::arg("out"),
       py::arg("S_q"), py::arg("S_kv"), py::arg("NH"), py::arg("HD"),
       py::arg("attn_scale") = 1.0f, py::arg("logits_kv_stride") = 0,
       py::arg("qkv_token_stride") = 0, py::arg("stream") = 0);
#endif  // FLASHRT_HAVE_THOR_VLA_KERNELS

    // ------------------------------------------------------------------
    //  FP8 block-128 dequantization + GEMM.
    //  Used by Qwen3.6-27B as a portable fallback when native
    //  block-scaled FP8 GEMM is unavailable or not selected.
    //  All entries are additive — existing fp8_gemm_descale_* untouched.
    // ------------------------------------------------------------------
    m.def("fp8_block128_dequantize_to_bf16",
        [](uintptr_t in_fp8, uintptr_t scale, uintptr_t out_bf16,
           int N, int K, uintptr_t stream) {
            flash_rt::quantize::fp8_block128_dequantize_to_bf16(
                to_ptr(in_fp8),
                reinterpret_cast<const float*>(scale),
                to_ptr(out_bf16),
                N, K, to_stream(stream));
        },
        py::arg("in_fp8"), py::arg("scale"), py::arg("out_bf16"),
        py::arg("N"), py::arg("K"), py::arg("stream") = 0);

    // Single-shot FP8 block-128 -> NVFP4 (swizzled SF + per-tensor global).
    // Replaces the lossy two-step (dequantize_to_bf16 + bf16_to_nvfp4_swizzled)
    // for weight tensors — see csrc/quantize/fp8_block128_to_nvfp4_swizzled.cuh
    // for the precision rationale (no BF16 mantissa truncation, proper UE4M3
    // SF range via per-tensor global_scale).
    //
    // Caller pre-allocates: nvfp4_packed (N, K/2 u8), nvfp4_sf_swizzled
    // (nvfp4_sf_swizzled_bytes(N, K) u8, zeroed), scratch_global_amax (1 fp32),
    // out_global_scale (1 fp32). out_global_scale is to be passed as the GEMM
    // alpha (= act_global * w_global; for per-token activation quant
    // act_global = 1 so alpha = w_global = out_global_scale).
#ifdef FLASHRT_HAVE_NVFP4_SWIZZLE
    m.def("fp8_block128_to_nvfp4_swizzled_bf16",
        [](uintptr_t w_fp8, uintptr_t w_block_scale_fp32,
           uintptr_t nvfp4_packed, uintptr_t nvfp4_sf_swizzled,
           uintptr_t scratch_global_amax, uintptr_t out_global_scale,
           int N, int K, uintptr_t stream) {
            flash_rt::quantize::fp8_block128_to_nvfp4_swizzled_bf16(
                to_ptr(w_fp8),
                reinterpret_cast<const float*>(w_block_scale_fp32),
                reinterpret_cast<uint8_t*>(nvfp4_packed),
                reinterpret_cast<uint8_t*>(nvfp4_sf_swizzled),
                reinterpret_cast<float*>(scratch_global_amax),
                reinterpret_cast<float*>(out_global_scale),
                N, K, to_stream(stream));
        },
        py::arg("w_fp8"), py::arg("w_block_scale_fp32"),
        py::arg("nvfp4_packed"), py::arg("nvfp4_sf_swizzled"),
        py::arg("scratch_global_amax"), py::arg("out_global_scale"),
#ifdef FLASHRT_ENABLE_LINGBOT_VA_SM89
        py::arg("N"), py::arg("K"), py::arg("stream") = 0);

    // Per-128 scale-factor variant (see the header). Same payload and SF
    // layouts; only the e2m1 codebook scale granularity changes, so the
    // delivered GEMM reconstructs it without any kernel change.
    m.def("fp8_block128_to_nvfp4_sf128_swizzled_bf16",
        [](uintptr_t w_fp8, uintptr_t w_block_scale_fp32,
           uintptr_t nvfp4_packed, uintptr_t nvfp4_sf_swizzled,
           uintptr_t scratch_global_amax, uintptr_t out_global_scale,
           int N, int K, uintptr_t stream) {
            flash_rt::quantize::fp8_block128_to_nvfp4_sf128_swizzled_bf16(
                to_ptr(w_fp8),
                reinterpret_cast<const float*>(w_block_scale_fp32),
                reinterpret_cast<uint8_t*>(nvfp4_packed),
                reinterpret_cast<uint8_t*>(nvfp4_sf_swizzled),
                reinterpret_cast<float*>(scratch_global_amax),
                reinterpret_cast<float*>(out_global_scale),
                N, K, to_stream(stream));
        },
        py::arg("w_fp8"), py::arg("w_block_scale_fp32"),
        py::arg("nvfp4_packed"), py::arg("nvfp4_sf_swizzled"),
        py::arg("scratch_global_amax"), py::arg("out_global_scale"),
        py::arg("N"), py::arg("K"), py::arg("stream") = 0);

    m.def("fp8_block128_to_nvfp4_sf128_plain_bf16",
        [](uintptr_t w_fp8, uintptr_t w_block_scale_fp32,
           uintptr_t nvfp4_packed, uintptr_t sf128_plain,
           uintptr_t scratch_global_amax, uintptr_t out_global_scale,
           int N, int K, uintptr_t stream) {
            flash_rt::quantize::fp8_block128_to_nvfp4_sf128_plain_bf16(
                to_ptr(w_fp8),
                reinterpret_cast<const float*>(w_block_scale_fp32),
                reinterpret_cast<uint8_t*>(nvfp4_packed),
                reinterpret_cast<uint8_t*>(sf128_plain),
                reinterpret_cast<float*>(scratch_global_amax),
                reinterpret_cast<float*>(out_global_scale),
                N, K, to_stream(stream));
        },
        py::arg("w_fp8"), py::arg("w_block_scale_fp32"),
        py::arg("nvfp4_packed"), py::arg("sf128_plain"),
        py::arg("scratch_global_amax"), py::arg("out_global_scale"),
        py::arg("N"), py::arg("K"), py::arg("stream") = 0);

    // Pure permutation of the NVFP4 payload into the GEMM's tile-major image
    // (see csrc/quantize/nvfp4_pack_tile_major.cuh). Values, SF and global
    // scale are unchanged; only the packed-weight address pattern improves.
    m.def("nvfp4_pack_tile_major",
        [](uintptr_t packed, uintptr_t packed_tile_major, int N, int K,
           uintptr_t stream) {
            int rc = flash_rt::quantize::nvfp4_pack_tile_major(
                reinterpret_cast<const uint8_t*>(packed),
                reinterpret_cast<uint8_t*>(packed_tile_major),
                N, K, to_stream(stream));
            if (rc != 0)
                throw std::runtime_error(
                    "nvfp4_pack_tile_major: N must be a multiple of 64 and K "
                    "of 128");
        },
        py::arg("nvfp4_packed"), py::arg("nvfp4_packed_tile_major"),
#endif  // FLASHRT_ENABLE_LINGBOT_VA_SM89
        py::arg("N"), py::arg("K"), py::arg("stream") = 0);

    // Single-shot BF16 weight -> NVFP4 (swizzled SF + per-tensor global).
    // For weights that arrive as plain BF16 (e.g. the 30% of Qwen3.6
    // NVFP4 ckpt weights left unquantized: lin-attn in_proj_qkv / z /
    // out_proj). Same alpha = out_global_scale contract as the FP8
    // sibling.
    m.def("bf16_weight_to_nvfp4_swizzled",
        [](uintptr_t w_bf16,
           uintptr_t nvfp4_packed, uintptr_t nvfp4_sf_swizzled,
           uintptr_t scratch_global_amax, uintptr_t out_global_scale,
           int N, int K, uintptr_t stream) {
            flash_rt::quantize::bf16_weight_to_nvfp4_swizzled(
                typed_ptr<__nv_bfloat16>(w_bf16),
                reinterpret_cast<uint8_t*>(nvfp4_packed),
                reinterpret_cast<uint8_t*>(nvfp4_sf_swizzled),
                reinterpret_cast<float*>(scratch_global_amax),
                reinterpret_cast<float*>(out_global_scale),
                N, K, to_stream(stream));
        },
        py::arg("w_bf16"),
        py::arg("nvfp4_packed"), py::arg("nvfp4_sf_swizzled"),
        py::arg("scratch_global_amax"), py::arg("out_global_scale"),
        py::arg("N"), py::arg("K"), py::arg("stream") = 0);
#endif  // FLASHRT_HAVE_NVFP4_SWIZZLE (fp8/bf16 weight -> nvfp4 swizzled)

    // ── TurboQuant unpack (Phase 3A B9 step S3) ───────────────────────
    // Packed B8 (4-bit K idx + 1-bit qjl + 4-bit V idx) → 3 BF16 outputs:
    // y_k, qjl_bf, y_v (each shape (M=S*4, 256)).  Caller follows up
    // with two cuBLAS bf16 GEMMs (rotation, jl) and the combine kernel.
    // Phase 3B-α 3.5b: mixed unpack (yk/yv bf16, qjl fp32) — fuses
    // the bf16→fp32 qjl cast into the unpack, saves ~192 MB BW/call
    // at 32K vs the bf16-then-cast pattern.
    m.def("tq_unpack_packed_mixed",
        [](uintptr_t k_idx_packed, uintptr_t k_qjl_packed,
           uintptr_t v_idx_packed,
           uintptr_t cb_k_mse, uintptr_t cb_v,
           uintptr_t y_k_bf16, uintptr_t qjl_fp32, uintptr_t y_v_bf16,
           int M, int b_k_mse, int b_v, uintptr_t stream) {
            tq_unpack_packed_mixed_launch(
                to_ptr(k_idx_packed), to_ptr(k_qjl_packed),
                to_ptr(v_idx_packed),
                to_ptr(cb_k_mse), to_ptr(cb_v),
                reinterpret_cast<void*>(y_k_bf16),
                reinterpret_cast<void*>(qjl_fp32),
                reinterpret_cast<void*>(y_v_bf16),
                M, b_k_mse, b_v, to_stream(stream));
        },
        py::arg("k_idx_packed"), py::arg("k_qjl_packed"),
        py::arg("v_idx_packed"),
        py::arg("cb_k_mse"), py::arg("cb_v"),
        py::arg("y_k_bf16"), py::arg("qjl_fp32"), py::arg("y_v_bf16"),
        py::arg("M"), py::arg("b_k_mse"), py::arg("b_v"),
        py::arg("stream") = 0);

    m.def("tq_unpack_packed_bf16",
        [](uintptr_t k_idx_packed, uintptr_t k_qjl_packed,
           uintptr_t v_idx_packed,
           uintptr_t cb_k_mse, uintptr_t cb_v,
           uintptr_t y_k, uintptr_t qjl_bf, uintptr_t y_v,
           int M, int b_k_mse, int b_v, uintptr_t stream) {
            tq_unpack_packed_bf16_launch(
                to_ptr(k_idx_packed), to_ptr(k_qjl_packed),
                to_ptr(v_idx_packed),
                to_ptr(cb_k_mse), to_ptr(cb_v),
                reinterpret_cast<void*>(y_k),
                reinterpret_cast<void*>(qjl_bf),
                reinterpret_cast<void*>(y_v),
                M, b_k_mse, b_v, to_stream(stream));
        },
        py::arg("k_idx_packed"), py::arg("k_qjl_packed"),
        py::arg("v_idx_packed"),
        py::arg("cb_k_mse"), py::arg("cb_v"),
        py::arg("y_k"), py::arg("qjl_bf"), py::arg("y_v"),
        py::arg("M"), py::arg("b_k_mse"), py::arg("b_v"),
        py::arg("stream") = 0);

    // ── TurboQuant combine ────────────────────────────────────────────
    // Element-wise: K = norm·(K_mse + coef·rnorm·K_qjl); V = v_norm·V_unit.
    m.def("tq_combine_kv_bf16",
        [](uintptr_t k_mse, uintptr_t k_qjl, uintptr_t v_unit,
           uintptr_t k_norm, uintptr_t k_rnorm, uintptr_t v_norm,
           uintptr_t k_out, uintptr_t v_out,
           int M, float coef, uintptr_t stream) {
            tq_combine_kv_bf16_launch(
                to_ptr(k_mse), to_ptr(k_qjl), to_ptr(v_unit),
                to_ptr(k_norm), to_ptr(k_rnorm), to_ptr(v_norm),
                reinterpret_cast<void*>(k_out),
                reinterpret_cast<void*>(v_out),
                M, coef, to_stream(stream));
        },
        py::arg("k_mse"), py::arg("k_qjl"), py::arg("v_unit"),
        py::arg("k_norm"), py::arg("k_rnorm"), py::arg("v_norm"),
        py::arg("k_out"), py::arg("v_out"),
        py::arg("M"), py::arg("coef"), py::arg("stream") = 0);

    m.def("tq_write_kv_packed",
        [](uintptr_t k_in, uintptr_t v_in,
           int s_start, int S,
           uintptr_t rotation, uintptr_t jl,
           uintptr_t cb_k_mse, uintptr_t cb_v,
           uintptr_t k_idx_packed_layer, uintptr_t k_qjl_packed_layer,
           uintptr_t k_norm_layer, uintptr_t k_rnorm_layer,
           uintptr_t v_idx_packed_layer, uintptr_t v_norm_layer,
           int b_k_mse, int b_v, uintptr_t stream) {
            tq_write_kv_packed_launch(
                to_ptr(k_in), to_ptr(v_in),
                s_start, S,
                to_ptr(rotation), to_ptr(jl),
                to_ptr(cb_k_mse), to_ptr(cb_v),
                reinterpret_cast<void*>(k_idx_packed_layer),
                reinterpret_cast<void*>(k_qjl_packed_layer),
                reinterpret_cast<void*>(k_norm_layer),
                reinterpret_cast<void*>(k_rnorm_layer),
                reinterpret_cast<void*>(v_idx_packed_layer),
                reinterpret_cast<void*>(v_norm_layer),
                b_k_mse, b_v, to_stream(stream));
        },
        py::arg("k_in"), py::arg("v_in"),
        py::arg("s_start"), py::arg("S"),
        py::arg("rotation"), py::arg("jl"),
        py::arg("cb_k_mse"), py::arg("cb_v"),
        py::arg("k_idx_packed_layer"), py::arg("k_qjl_packed_layer"),
        py::arg("k_norm_layer"), py::arg("k_rnorm_layer"),
        py::arg("v_idx_packed_layer"), py::arg("v_norm_layer"),
        py::arg("b_k_mse"), py::arg("b_v"),
        py::arg("stream") = 0);

    // ── B9-S10: capture-safe write path (K1-K4 + 3 cuBLAS GEMMs) ───
    m.def("tq_write_k1_unit_norm",
        [](uintptr_t k_in, uintptr_t v_in,
           uintptr_t k_unit_out, uintptr_t v_unit_out,
           uintptr_t norm_k_out, uintptr_t norm_v_out,
           int M, int b_k_mse, int b_v, uintptr_t stream) {
            tq_write_k1_unit_norm_launch(
                to_ptr(k_in), to_ptr(v_in),
                reinterpret_cast<void*>(k_unit_out),
                reinterpret_cast<void*>(v_unit_out),
                reinterpret_cast<void*>(norm_k_out),
                reinterpret_cast<void*>(norm_v_out),
                M, b_k_mse, b_v, to_stream(stream));
        },
        py::arg("k_in"), py::arg("v_in"),
        py::arg("k_unit_out"), py::arg("v_unit_out"),
        py::arg("norm_k_out"), py::arg("norm_v_out"),
        py::arg("M"), py::arg("b_k_mse"), py::arg("b_v"),
        py::arg("stream") = 0);

    m.def("tq_write_k2_argmin_pack",
        [](uintptr_t y_k, uintptr_t y_v,
           uintptr_t cb_k_mse, uintptr_t cb_v,
           uintptr_t k_idx_packed_layer, uintptr_t v_idx_packed_layer,
           uintptr_t dq_in,
           int s_start, int num_kv, int M,
           int b_k_mse, int b_v, uintptr_t stream) {
            tq_write_k2_argmin_pack_launch(
                to_ptr(y_k), to_ptr(y_v),
                to_ptr(cb_k_mse), to_ptr(cb_v),
                reinterpret_cast<void*>(k_idx_packed_layer),
                reinterpret_cast<void*>(v_idx_packed_layer),
                reinterpret_cast<void*>(dq_in),
                s_start, num_kv, M,
                b_k_mse, b_v, to_stream(stream));
        },
        py::arg("y_k"), py::arg("y_v"),
        py::arg("cb_k_mse"), py::arg("cb_v"),
        py::arg("k_idx_packed_layer"), py::arg("v_idx_packed_layer"),
        py::arg("dq_in"),
        py::arg("s_start"), py::arg("num_kv"), py::arg("M"),
        py::arg("b_k_mse"), py::arg("b_v"),
        py::arg("stream") = 0);

    m.def("tq_write_k3_residual_rnorm",
        [](uintptr_t k_unit, uintptr_t dq_k,
           uintptr_t residual, uintptr_t rnorm_k,
           int M, uintptr_t stream) {
            tq_write_k3_residual_rnorm_launch(
                to_ptr(k_unit), to_ptr(dq_k),
                reinterpret_cast<void*>(residual),
                reinterpret_cast<void*>(rnorm_k),
                M, to_stream(stream));
        },
        py::arg("k_unit"), py::arg("dq_k"),
        py::arg("residual"), py::arg("rnorm_k"),
        py::arg("M"), py::arg("stream") = 0);

    m.def("tq_write_k4_qjl_norms",
        [](uintptr_t Sr,
           uintptr_t norm_k, uintptr_t rnorm_k, uintptr_t norm_v,
           uintptr_t k_qjl_packed_layer,
           uintptr_t k_norm_layer, uintptr_t k_rnorm_layer,
           uintptr_t v_norm_layer,
           int s_start, int num_kv, int M, uintptr_t stream) {
            tq_write_k4_qjl_norms_launch(
                to_ptr(Sr),
                to_ptr(norm_k), to_ptr(rnorm_k), to_ptr(norm_v),
                reinterpret_cast<void*>(k_qjl_packed_layer),
                reinterpret_cast<void*>(k_norm_layer),
                reinterpret_cast<void*>(k_rnorm_layer),
                reinterpret_cast<void*>(v_norm_layer),
                s_start, num_kv, M, to_stream(stream));
        },
        py::arg("Sr"),
        py::arg("norm_k"), py::arg("rnorm_k"), py::arg("norm_v"),
        py::arg("k_qjl_packed_layer"),
        py::arg("k_norm_layer"), py::arg("k_rnorm_layer"),
        py::arg("v_norm_layer"),
        py::arg("s_start"), py::arg("num_kv"), py::arg("M"),
        py::arg("stream") = 0);

    m.def("tq_unpack_packed_fp32",
        [](uintptr_t k_idx_packed, uintptr_t k_qjl_packed,
           uintptr_t v_idx_packed,
           uintptr_t cb_k_mse, uintptr_t cb_v,
           uintptr_t y_k, uintptr_t qjl_f, uintptr_t y_v,
           int M, int b_k_mse, int b_v, uintptr_t stream) {
            tq_unpack_packed_fp32_launch(
                to_ptr(k_idx_packed), to_ptr(k_qjl_packed),
                to_ptr(v_idx_packed),
                to_ptr(cb_k_mse), to_ptr(cb_v),
                reinterpret_cast<void*>(y_k),
                reinterpret_cast<void*>(qjl_f),
                reinterpret_cast<void*>(y_v),
                M, b_k_mse, b_v, to_stream(stream));
        },
        py::arg("k_idx_packed"), py::arg("k_qjl_packed"),
        py::arg("v_idx_packed"),
        py::arg("cb_k_mse"), py::arg("cb_v"),
        py::arg("y_k"), py::arg("qjl_f"), py::arg("y_v"),
        py::arg("M"), py::arg("b_k_mse"), py::arg("b_v"),
        py::arg("stream") = 0);

    m.def("tq_fp32_gemm_tf32",
        [](uintptr_t a_fp32, uintptr_t b_fp32, uintptr_t c_fp32,
           int M, int N, int K, uintptr_t stream) {
            tq_fp32_gemm_tf32_launch(
                to_ptr(a_fp32), to_ptr(b_fp32),
                reinterpret_cast<void*>(c_fp32),
                M, N, K, to_stream(stream));
        },
        py::arg("a_fp32"), py::arg("b_fp32"), py::arg("c_fp32"),
        py::arg("M"), py::arg("N"), py::arg("K"),
        py::arg("stream") = 0);

    m.def("tq_fp32_gemm_fp32",
        [](uintptr_t a_fp32, uintptr_t b_fp32, uintptr_t c_fp32,
           int M, int N, int K, uintptr_t stream) {
            tq_fp32_gemm_fp32_launch(
                to_ptr(a_fp32), to_ptr(b_fp32),
                reinterpret_cast<void*>(c_fp32),
                M, N, K, to_stream(stream));
        },
        py::arg("a_fp32"), py::arg("b_fp32"), py::arg("c_fp32"),
        py::arg("M"), py::arg("N"), py::arg("K"),
        py::arg("stream") = 0);

    m.def("tq_fp32_gemm_fp32_bt",
        [](uintptr_t a_fp32, uintptr_t b_fp32, uintptr_t c_fp32,
           int M, int N, int K, uintptr_t stream) {
            tq_fp32_gemm_fp32_bt_launch(
                to_ptr(a_fp32), to_ptr(b_fp32),
                reinterpret_cast<void*>(c_fp32),
                M, N, K, to_stream(stream));
        },
        py::arg("a_fp32"), py::arg("b_fp32"), py::arg("c_fp32"),
        py::arg("M"), py::arg("N"), py::arg("K"),
        py::arg("stream") = 0);

    m.def("tq_fp32_gemm_lt",
        [](uintptr_t a_fp32, uintptr_t b_fp32, uintptr_t c_fp32,
           int M, int N, int K, uintptr_t stream) {
            tq_fp32_gemm_lt_launch(
                to_ptr(a_fp32), to_ptr(b_fp32),
                reinterpret_cast<void*>(c_fp32),
                M, N, K, to_stream(stream));
        },
        py::arg("a_fp32"), py::arg("b_fp32"), py::arg("c_fp32"),
        py::arg("M"), py::arg("N"), py::arg("K"),
        py::arg("stream") = 0);

    m.def("tq_fp32_gemm_lt_bt",
        [](uintptr_t a_fp32, uintptr_t b_fp32, uintptr_t c_fp32,
           int M, int N, int K, uintptr_t stream) {
            tq_fp32_gemm_lt_bt_launch(
                to_ptr(a_fp32), to_ptr(b_fp32),
                reinterpret_cast<void*>(c_fp32),
                M, N, K, to_stream(stream));
        },
        py::arg("a_fp32"), py::arg("b_fp32"), py::arg("c_fp32"),
        py::arg("M"), py::arg("N"), py::arg("K"),
        py::arg("stream") = 0);

    m.def("tq_fp32_gemm_lt_algo",
        [](uintptr_t a_fp32, uintptr_t b_fp32, uintptr_t c_fp32,
           int M, int N, int K, int algo_idx, uintptr_t stream) {
            tq_fp32_gemm_lt_algo_launch(
                to_ptr(a_fp32), to_ptr(b_fp32),
                reinterpret_cast<void*>(c_fp32),
                M, N, K, algo_idx, to_stream(stream));
        },
        py::arg("a_fp32"), py::arg("b_fp32"), py::arg("c_fp32"),
        py::arg("M"), py::arg("N"), py::arg("K"),
        py::arg("algo_idx"), py::arg("stream") = 0);

    m.def("tq_fp32_gemm_lt_bt_algo",
        [](uintptr_t a_fp32, uintptr_t b_fp32, uintptr_t c_fp32,
           int M, int N, int K, int algo_idx, uintptr_t stream) {
            tq_fp32_gemm_lt_bt_algo_launch(
                to_ptr(a_fp32), to_ptr(b_fp32),
                reinterpret_cast<void*>(c_fp32),
                M, N, K, algo_idx, to_stream(stream));
        },
        py::arg("a_fp32"), py::arg("b_fp32"), py::arg("c_fp32"),
        py::arg("M"), py::arg("N"), py::arg("K"),
        py::arg("algo_idx"), py::arg("stream") = 0);

    m.def("tq_bf16_fp32_gemm",
        [](uintptr_t a_bf16, uintptr_t b_bf16, uintptr_t c_fp32,
           int M, int N, int K, uintptr_t stream) {
            tq_bf16_fp32_gemm_launch(
                to_ptr(a_bf16), to_ptr(b_bf16),
                reinterpret_cast<void*>(c_fp32),
                M, N, K, to_stream(stream));
        },
        py::arg("a_bf16"), py::arg("b_bf16"), py::arg("c_fp32"),
        py::arg("M"), py::arg("N"), py::arg("K"),
        py::arg("stream") = 0);

    m.def("tq_combine_kv_fp32_in",
        [](uintptr_t k_mse, uintptr_t k_qjl, uintptr_t v_unit,
           uintptr_t k_norm, uintptr_t k_rnorm, uintptr_t v_norm,
           uintptr_t k_out, uintptr_t v_out,
           int M, float coef, uintptr_t stream) {
            tq_combine_kv_fp32_in_launch(
                to_ptr(k_mse), to_ptr(k_qjl), to_ptr(v_unit),
                to_ptr(k_norm), to_ptr(k_rnorm), to_ptr(v_norm),
                reinterpret_cast<void*>(k_out),
                reinterpret_cast<void*>(v_out),
                M, coef, to_stream(stream));
        },
        py::arg("k_mse"), py::arg("k_qjl"), py::arg("v_unit"),
        py::arg("k_norm"), py::arg("k_rnorm"), py::arg("v_norm"),
        py::arg("k_out"), py::arg("v_out"),
        py::arg("M"), py::arg("coef"), py::arg("stream") = 0);

    // α probe: CUTLASS bf16×bf16→bf16 GEMM at sm_120.
    m.def("tq_cutlass_bf16_gemm",
        [](uintptr_t a_bf16, uintptr_t b_bf16, uintptr_t d_bf16,
           int M, int N, int K, uintptr_t stream) {
            tq_cutlass_bf16_gemm_launch(
                to_ptr(a_bf16), to_ptr(b_bf16),
                reinterpret_cast<void*>(d_bf16),
                M, N, K, to_stream(stream));
        },
        py::arg("a_bf16"), py::arg("b_bf16"), py::arg("d_bf16"),
        py::arg("M"), py::arg("N"), py::arg("K"),
        py::arg("stream") = 0);

    // α Phase 2: CUTLASS EVT V combine — D = norm_v[r] * (A @ B), bf16 out.
    m.def("tq_cutlass_v_combine",
        [](uintptr_t a_bf16, uintptr_t b_bf16, uintptr_t norm_v_fp32,
           uintptr_t d_bf16, int M, int N, int K, uintptr_t stream) {
            tq_cutlass_v_combine_launch(
                to_ptr(a_bf16), to_ptr(b_bf16), to_ptr(norm_v_fp32),
                reinterpret_cast<void*>(d_bf16),
                M, N, K, to_stream(stream));
        },
        py::arg("a_bf16"), py::arg("b_bf16"), py::arg("norm_v_fp32"),
        py::arg("d_bf16"),
        py::arg("M"), py::arg("N"), py::arg("K"),
        py::arg("stream") = 0);

    // α Phase 2: CUTLASS EVT K combine — D = norm_k[r]*(A@B + coef_rnorm[r]*Sr).
    m.def("tq_cutlass_k_combine",
        [](uintptr_t a_bf16, uintptr_t b_bf16, uintptr_t sr_fp32,
           uintptr_t norm_k_fp32, uintptr_t coef_rnorm_fp32,
           uintptr_t d_bf16, int M, int N, int K, uintptr_t stream) {
            tq_cutlass_k_combine_launch(
                to_ptr(a_bf16), to_ptr(b_bf16), to_ptr(sr_fp32),
                to_ptr(norm_k_fp32), to_ptr(coef_rnorm_fp32),
                reinterpret_cast<void*>(d_bf16),
                M, N, K, to_stream(stream));
        },
        py::arg("a_bf16"), py::arg("b_bf16"), py::arg("sr_fp32"),
        py::arg("norm_k_fp32"), py::arg("coef_rnorm_fp32"),
        py::arg("d_bf16"),
        py::arg("M"), py::arg("N"), py::arg("K"),
        py::arg("stream") = 0);

    // α probe: hand-rolled wmma bf16×bf16→fp32 GEMM kernel.
    m.def("wmma_probe",
        [](uintptr_t a_bf16, uintptr_t b_bf16, uintptr_t c_fp32,
           int M, uintptr_t stream) {
            wmma_probe_launch(
                to_ptr(a_bf16), to_ptr(b_bf16),
                reinterpret_cast<void*>(c_fp32),
                M, to_stream(stream));
        },
        py::arg("a_bf16"), py::arg("b_bf16"), py::arg("c_fp32"),
        py::arg("M"), py::arg("stream") = 0);

    // Phase 3B-α S3: single-launch fused dequant.
    // Replaces unpack + 2× cuBLAS GEMM + combine with one kernel.
    m.def("tq_dequant_kv_fused",
        [](uintptr_t k_idx_packed, uintptr_t k_qjl_packed,
           uintptr_t k_norm, uintptr_t k_rnorm,
           uintptr_t v_idx_packed, uintptr_t v_norm,
           uintptr_t rotation, uintptr_t jl,
           uintptr_t cb_k_mse, uintptr_t cb_v,
           uintptr_t k_out, uintptr_t v_out,
           int M, float coef, int b_k_mse, int b_v, uintptr_t stream) {
            tq_dequant_kv_fused_launch(
                to_ptr(k_idx_packed), to_ptr(k_qjl_packed),
                to_ptr(k_norm), to_ptr(k_rnorm),
                to_ptr(v_idx_packed), to_ptr(v_norm),
                to_ptr(rotation), to_ptr(jl),
                to_ptr(cb_k_mse), to_ptr(cb_v),
                reinterpret_cast<void*>(k_out),
                reinterpret_cast<void*>(v_out),
                M, coef, b_k_mse, b_v, to_stream(stream));
        },
        py::arg("k_idx_packed"), py::arg("k_qjl_packed"),
        py::arg("k_norm"), py::arg("k_rnorm"),
        py::arg("v_idx_packed"), py::arg("v_norm"),
        py::arg("rotation"), py::arg("jl"),
        py::arg("cb_k_mse"), py::arg("cb_v"),
        py::arg("k_out"), py::arg("v_out"),
        py::arg("M"), py::arg("coef"),
        py::arg("b_k_mse"), py::arg("b_v"),
        py::arg("stream") = 0);

    // Per-token x per-128K FP8 quant (replaces HF triton_fp8_act_quant).
    // Pre-allocated output_fp8 + output_scale buffers from caller.
    m.def("fp8_per_token_block128_quant_bf16",
        [](uintptr_t input, uintptr_t output_fp8, uintptr_t output_scale,
           int M, int K, uintptr_t stream) {
            flash_rt::quantize::fp8_per_token_block128_quant_bf16(
                to_ptr(input), to_ptr(output_fp8),
                reinterpret_cast<float*>(output_scale),
                M, K, to_stream(stream));
        },
        py::arg("input"), py::arg("output_fp8"),
        py::arg("output_scale"),
        py::arg("M"), py::arg("K"), py::arg("stream") = 0);
#ifdef FLASHRT_ENABLE_LINGBOT_VA_SM89

    m.def("fp8_per_token_block128_quant_warp_bf16",
        [](uintptr_t input, uintptr_t output_fp8, uintptr_t output_scale,
           int M, int K, uintptr_t stream) {
            flash_rt::quantize::fp8_per_token_block128_quant_warp_bf16(
                to_ptr(input), to_ptr(output_fp8),
                reinterpret_cast<float*>(output_scale),
                M, K, to_stream(stream));
        },
        py::arg("input"), py::arg("output_fp8"),
        py::arg("output_scale"),
        py::arg("M"), py::arg("K"), py::arg("stream") = 0);

    m.def("gelu_tanh_bias_to_fp8_block128_warp_bf16",
        [](uintptr_t input, uintptr_t bias, uintptr_t output_fp8,
           uintptr_t output_scale, int M, int K, uintptr_t stream) {
            flash_rt::quantize::gelu_tanh_bias_to_fp8_block128_bf16(
                to_ptr(input), to_ptr(bias), to_ptr(output_fp8),
                reinterpret_cast<float*>(output_scale), M, K, to_stream(stream));
        },
        py::arg("input"), py::arg("bias"), py::arg("output_fp8"),
        py::arg("output_scale"), py::arg("M"), py::arg("K"),
        py::arg("stream") = 0);
#endif  // FLASHRT_ENABLE_LINGBOT_VA_SM89

    // Fused RMSNorm / residual-add+RMSNorm / SwiGLU -> block-128 FP8 quant.
    // Each writes the FP8 activation + per-128-K-block scale consumed directly
    // by fp8_block128_gemm_cutlass_sm120_bf16out, removing the intermediate
    // bf16 round-trip and the standalone quant launch. K must be a multiple of
    // 128.
    m.def("rms_norm_to_fp8_block128_bf16",
        [](uintptr_t input, uintptr_t weight, uintptr_t output_fp8,
           uintptr_t output_scale, int M, int K, float eps, uintptr_t stream) {
            flash_rt::quantize::rms_norm_to_fp8_block128_bf16(
                to_ptr(input), to_ptr(weight), to_ptr(output_fp8),
                reinterpret_cast<float*>(output_scale),
                M, K, eps, to_stream(stream));
        },
        py::arg("input"), py::arg("weight"), py::arg("output_fp8"),
        py::arg("output_scale"),
        py::arg("M"), py::arg("K"), py::arg("eps") = 1e-6f,
        py::arg("stream") = 0);

    m.def("residual_add_rms_norm_to_fp8_block128_bf16",
        [](uintptr_t residual, uintptr_t x, uintptr_t residual_out,
           uintptr_t weight, uintptr_t output_fp8, uintptr_t output_scale,
           int M, int K, float eps, uintptr_t stream) {
            flash_rt::quantize::residual_add_rms_norm_to_fp8_block128_bf16(
                to_ptr(residual), to_ptr(x), to_ptr(residual_out),
                to_ptr(weight), to_ptr(output_fp8),
                reinterpret_cast<float*>(output_scale),
                M, K, eps, to_stream(stream));
        },
        py::arg("residual"), py::arg("x"), py::arg("residual_out"),
        py::arg("weight"), py::arg("output_fp8"), py::arg("output_scale"),
        py::arg("M"), py::arg("K"), py::arg("eps") = 1e-6f,
        py::arg("stream") = 0);

    m.def("silu_mul_merged_to_fp8_block128_bf16",
        [](uintptr_t gate_up, uintptr_t output_fp8, uintptr_t output_scale,
           int M, int K, uintptr_t stream) {
            flash_rt::quantize::silu_mul_merged_to_fp8_block128_bf16(
                to_ptr(gate_up), to_ptr(output_fp8),
                reinterpret_cast<float*>(output_scale),
                M, K, to_stream(stream));
        },
        py::arg("gate_up"), py::arg("output_fp8"), py::arg("output_scale"),
        py::arg("M"), py::arg("K"), py::arg("stream") = 0);

    // Fused per-column bias-add + erf-GELU + block-128 FP8 quant (bit-exact
    // with out+bias -> gelu_erf -> fp8_per_token_block128_quant). Removes the
    // standalone bias-add + gelu + quant kernels for the ViT fc1->fc2 path.
    m.def("gelu_erf_bias_to_fp8_block128_bf16",
        [](uintptr_t input, uintptr_t bias, uintptr_t output_fp8,
           uintptr_t output_scale, int M, int K, uintptr_t stream) {
            flash_rt::quantize::gelu_erf_bias_to_fp8_block128_bf16(
                to_ptr(input), to_ptr(bias), to_ptr(output_fp8),
                reinterpret_cast<float*>(output_scale),
                M, K, to_stream(stream));
        },
        py::arg("input"), py::arg("bias"), py::arg("output_fp8"),
        py::arg("output_scale"),
        py::arg("M"), py::arg("K"), py::arg("stream") = 0);

    // G7.7 — Fused IM2COL + FP8 e4m3 quantize for 3x3x3 stride-1
    // already-padded Conv3d. Caller pads x with F.pad to (T_pad, H_pad, W_pad)
    // first; this kernel emits col_fp8 (M=B*To*Ho*Wo, K=27*Ci) ready for
    // GemmRunner.fp8_nn_dev. Per-tensor act_scale (device fp32 scalar).

    // G7.21 — IM2COL+FP8 v2 with shared-memory tile (sm_120-tuned).

    // G7.10 — Fused (add_bias + GELU(tanh) + per-tensor FP8 quantize)
    // for FP8 FFN intermediate. bias may be 0 (passed as null pointer).
    m.def("bias_gelu_quantize_fp8_static_bf16",
        [](uintptr_t in_bf16, uintptr_t bias_bf16, uintptr_t out_fp8,
           uintptr_t act_scale, long long M, int N, uintptr_t stream) {
            flash_rt::quantize::bias_gelu_quantize_fp8_static_bf16(
                to_ptr(in_bf16),
                bias_bf16 ? to_ptr(bias_bf16) : nullptr,
                to_ptr(out_fp8),
                reinterpret_cast<const float*>(act_scale),
                M, N, to_stream(stream));
        },
        py::arg("in_bf16"), py::arg("bias_bf16"),
        py::arg("out_fp8"), py::arg("act_scale"),
        py::arg("M"), py::arg("N"),
        py::arg("stream") = 0);

    m.def("gelu_mul_quant_nvfp4_swizzled",
        [](uintptr_t gate, uintptr_t up, uintptr_t cap, uintptr_t packed, uintptr_t sf,
           int rows, int cols, uintptr_t stream) {
            flash_rt::kernels::gelu_mul_quant_nvfp4_swizzled(
                to_ptr(gate), to_ptr(up),
                cap ? reinterpret_cast<const float*>(cap) : nullptr,
                reinterpret_cast<uint8_t*>(packed), reinterpret_cast<uint8_t*>(sf),
                rows, cols, to_stream(stream));
        },
        py::arg("gate"), py::arg("up"), py::arg("cap"), py::arg("packed"), py::arg("sf"),
        py::arg("rows"), py::arg("cols"), py::arg("stream") = 0,
        "Gated GeGLU activation straight into a clipped static NVFP4 GEMM input: "
        "quant(bf16(bf16(gelu_tanh(gate)) * up)) with per-16 e2m1 values, UE4M3 "
        "swizzled group scales and a per-group clip from `cap` (null disables).");
    m.def("gelu_mul_quant_nvfp4_sf_bytes", &flash_rt::kernels::gelu_mul_quant_nvfp4_sf_bytes,
        py::arg("rows"), py::arg("cols"), "Bytes the caller must allocate for sf.");

    m.def("bias_gelu_quantize_fp8_static_bf16_rounded",
        [](uintptr_t in_bf16, uintptr_t bias_bf16, uintptr_t out_fp8,
           uintptr_t act_scale, long long M, int N, uintptr_t stream) {
            flash_rt::quantize::bias_gelu_quantize_fp8_static_bf16_rounded(
                reinterpret_cast<const __nv_bfloat16*>(to_ptr(in_bf16)),
                bias_bf16 ? reinterpret_cast<const __nv_bfloat16*>(to_ptr(bias_bf16)) : nullptr,
                reinterpret_cast<__nv_fp8_e4m3*>(to_ptr(out_fp8)),
                reinterpret_cast<const float*>(act_scale),
                M, N, to_stream(stream));
        },
        py::arg("in_bf16"), py::arg("bias_bf16"),
        py::arg("out_fp8"), py::arg("act_scale"),
        py::arg("M"), py::arg("N"),
        py::arg("stream") = 0,
        "bias + GELU(tanh) + static FP8 e4m3, with the activation rounded to bf16 "
        "before the scale and cast -- matching bias_gelu_bf16 followed by "
        "quantize_fp8_static. bias_bf16 may be null.");

    m.def("bias_gelu_quantize_fp8_static_bf16_rounded_v8",
        [](uintptr_t in_bf16, uintptr_t bias_bf16, uintptr_t out_fp8,
           uintptr_t act_scale, long long M, int N, uintptr_t stream) {
            flash_rt::quantize::bias_gelu_quantize_fp8_static_bf16_rounded_v8(
                reinterpret_cast<const __nv_bfloat16*>(to_ptr(in_bf16)),
                reinterpret_cast<const __nv_bfloat16*>(to_ptr(bias_bf16)),
                reinterpret_cast<__nv_fp8_e4m3*>(to_ptr(out_fp8)),
                reinterpret_cast<const float*>(act_scale),
                M, N, to_stream(stream));
        },
        py::arg("in_bf16"), py::arg("bias_bf16"),
        py::arg("out_fp8"), py::arg("act_scale"),
        py::arg("M"), py::arg("N"),
        py::arg("stream") = 0,
        "Bit-identical to bias_gelu_quantize_fp8_static_bf16_rounded, 8 columns per "
        "thread instead of one: the sibling's 2-byte-per-thread access pattern runs at "
        "306 GB/s where this reaches the memory floor. Requires N % 8 == 0 and a "
        "non-null bias_bf16.");

    // G7.15 — Fused 3D RoPE apply (bf16 → fp32) replacing 5-6 Python
    // launches per call with one CUDA kernel.
    m.def("rope_apply_bf16_to_fp32",
        [](uintptr_t in_bf16, uintptr_t freqs_re, uintptr_t freqs_im,
           uintptr_t out_fp32, int B, int T, int N, int head_dim,
           int seq_len, uintptr_t stream) {
            flash_rt::quantize::rope_apply_bf16_to_fp32(
                to_ptr(in_bf16),
                reinterpret_cast<const float*>(freqs_re),
                reinterpret_cast<const float*>(freqs_im),
                to_ptr(out_fp32),
                B, T, N, head_dim, seq_len, to_stream(stream));
        },
        py::arg("in_bf16"), py::arg("freqs_re"), py::arg("freqs_im"),
        py::arg("out_fp32"), py::arg("B"), py::arg("T"), py::arg("N"),
        py::arg("head_dim"), py::arg("seq_len"),
        py::arg("stream") = 0);

    // G7.16 — bf16 output variant of rope_apply (keeps cat in bf16
    // so FA2 dispatches its bf16 tensor-core fast path).
    m.def("rope_apply_bf16_to_bf16",
        [](uintptr_t in_bf16, uintptr_t freqs_re, uintptr_t freqs_im,
           uintptr_t out_bf16, int B, int T, int N, int head_dim,
           int seq_len, uintptr_t stream) {
            flash_rt::quantize::rope_apply_bf16_to_bf16(
                to_ptr(in_bf16),
                reinterpret_cast<const float*>(freqs_re),
                reinterpret_cast<const float*>(freqs_im),
                to_ptr(out_bf16),
                B, T, N, head_dim, seq_len, to_stream(stream));
        },
        py::arg("in_bf16"), py::arg("freqs_re"), py::arg("freqs_im"),
        py::arg("out_bf16"), py::arg("B"), py::arg("T"), py::arg("N"),
        py::arg("head_dim"), py::arg("seq_len"),
        py::arg("stream") = 0);

    // G7.17 — Fused AdaLayerNorm + per-tensor FP8 quantize. Replaces
    // the motus 2-launch chain (ada_layer_norm_bf16 + quantize_fp8_static)
    // with one kernel; eliminates the bf16 intermediate buffer
    // round-trip (memory-bound, dominant cost at T=2520).
    m.def("ada_layer_norm_fp8",
        [](uintptr_t x_bf16, uintptr_t scale_bf16, uintptr_t shift_bf16,
           uintptr_t out_fp8, uintptr_t act_scale,
           int seq_len, int dim, float eps, uintptr_t stream) {
            flash_rt::quantize::ada_layer_norm_fp8(
                to_ptr(x_bf16), to_ptr(scale_bf16), to_ptr(shift_bf16),
                to_ptr(out_fp8),
                reinterpret_cast<const float*>(act_scale),
                seq_len, dim, eps, to_stream(stream));
        },
        py::arg("x_bf16"), py::arg("scale_bf16"), py::arg("shift_bf16"),
        py::arg("out_fp8"), py::arg("act_scale"),
        py::arg("seq_len"), py::arg("dim"),
        py::arg("eps") = 1e-6f, py::arg("stream") = 0);

    m.def("ada_layer_norm_nvfp4_swizzled",
        [](uintptr_t x_bf16, uintptr_t scale_bf16, uintptr_t shift_bf16,
           uintptr_t packed_u8, uintptr_t sf_swizzled_u8,
           int seq_len, int dim, float eps, uintptr_t stream) {
            flash_rt::quantize::ada_layer_norm_nvfp4_swizzled(
                to_ptr(x_bf16), to_ptr(scale_bf16), to_ptr(shift_bf16),
                to_ptr(packed_u8), to_ptr(sf_swizzled_u8),
                seq_len, dim, eps, to_stream(stream));
        },
        py::arg("x_bf16"), py::arg("scale_bf16"), py::arg("shift_bf16"),
        py::arg("packed_u8"), py::arg("sf_swizzled_u8"),
        py::arg("seq_len"), py::arg("dim"),
        py::arg("eps") = 1e-6f, py::arg("stream") = 0);

    // G7.23 — Fused {RMS_norm + SiLU + per-tensor FP8 quantize + NCDHW→NDHWC}
    // for motus VAE ResidualBlock chain. Replaces 3 BF16 launches + 1 permute
    // with one kernel; halves memory traffic on the VAE feature path.

    // G7.23 v19 — bare BF16 -> FP8 quant with NCDHW -> NDHWC permute.
    // Used by the (1,1,1) shortcut conv FP8 path (no RMS / SiLU / gamma).
#ifdef FLASHRT_HAVE_MOTUS_VAE_FP8
    m.def("bf16_quant_fp8_ncdhw_to_ndhwc",
        [](uintptr_t x_bf16, uintptr_t y_fp8,
           int B, int C, int T, int H, int W,
           float act_scale, uintptr_t stream) {
            return flash_rt::quantize::bf16_quant_fp8_ncdhw_to_ndhwc(
                to_ptr(x_bf16), to_ptr(y_fp8),
                B, C, T, H, W, act_scale, to_stream(stream));
        },
        py::arg("x_bf16"), py::arg("y_fp8"),
        py::arg("B"), py::arg("C"), py::arg("T"), py::arg("H"), py::arg("W"),
        py::arg("act_scale"), py::arg("stream") = 0);

    // G7.23 — fast 5D BF16 NDHWC -> NCDHW transpose (replaces aten's
    // generic .permute().contiguous() copy on the v17 conv output).
    m.def("bf16_ndhwc_to_ncdhw_transpose",
        [](uintptr_t x_NDHWC, uintptr_t y_NCDHW,
           int B, int C, int T, int H, int W, uintptr_t stream) {
            return flash_rt::quantize::bf16_ndhwc_to_ncdhw_transpose(
                to_ptr(x_NDHWC), to_ptr(y_NCDHW),
                B, C, T, H, W, to_stream(stream));
        },
        py::arg("x_NDHWC"), py::arg("y_NCDHW"),
        py::arg("B"), py::arg("C"), py::arg("T"), py::arg("H"), py::arg("W"),
        py::arg("stream") = 0);

    m.def("bf16_ndhwc_to_ncdhw_bias_bf16",
        [](uintptr_t x_NDHWC, uintptr_t bias_C, uintptr_t y_NCDHW,
           int B, int C, int T, int H, int W, uintptr_t stream) {
            return flash_rt::quantize::bf16_ndhwc_to_ncdhw_bias_bf16(
                to_ptr(x_NDHWC), to_ptr(bias_C), to_ptr(y_NCDHW),
                B, C, T, H, W, to_stream(stream));
        },
        py::arg("x_NDHWC"), py::arg("bias_C"), py::arg("y_NCDHW"),
        py::arg("B"), py::arg("C"), py::arg("T"), py::arg("H"), py::arg("W"),
        py::arg("stream") = 0);

    // G7.23 v4 — v3 + x cached in regs (bf162 packed); 2-4× CTAs/SM gain.
    m.def("bf16_rms_silu_quant_fp8_ncdhw_to_ndhwc_v4",
        [](uintptr_t x_bf16, uintptr_t gamma_bf16, uintptr_t y_fp8,
           int B, int C, int T, int H, int W,
           float act_scale, float eps, uintptr_t stream) {
            return flash_rt::quantize::bf16_rms_silu_quant_fp8_ncdhw_to_ndhwc_v4(
                to_ptr(x_bf16), to_ptr(gamma_bf16), to_ptr(y_fp8),
                B, C, T, H, W, act_scale, eps, to_stream(stream));
        },
        py::arg("x_bf16"), py::arg("gamma_bf16"), py::arg("y_fp8"),
        py::arg("B"), py::arg("C"), py::arg("T"), py::arg("H"), py::arg("W"),
        py::arg("act_scale"), py::arg("eps") = 1e-6f, py::arg("stream") = 0);
#endif  // FLASHRT_HAVE_MOTUS_VAE_FP8

    // G7.23 v3 — v2 + uint32 vec smem read (eliminates 4-8 way bank conflict).

    // G7.23 v2 — single-pass + smem-transposed coalesced write. Same API.

    // G7.19 — Fused QKV split + WanRMSNorm + 3D RoPE for Wan video Q/K.
    // Replaces 5+ launches (split×3 + norm_q + norm_k + rope×2) with 1.
    m.def("qkv_split_norm_rope_bf16",
        [](uintptr_t packed_qkv, uintptr_t norm_q_w, uintptr_t norm_k_w,
           uintptr_t freqs_re, uintptr_t freqs_im,
           uintptr_t q_rope_out, uintptr_t k_rope_out,
           int B, int L_v, int N, int D_h, int seq_len, float eps,
           uintptr_t stream) {
            flash_rt::quantize::qkv_split_norm_rope_bf16(
                to_ptr(packed_qkv), to_ptr(norm_q_w), to_ptr(norm_k_w),
                reinterpret_cast<const float*>(freqs_re),
                reinterpret_cast<const float*>(freqs_im),
                to_ptr(q_rope_out), to_ptr(k_rope_out),
                B, L_v, N, D_h, seq_len, eps, to_stream(stream));
        },
        py::arg("packed_qkv"), py::arg("norm_q_w"), py::arg("norm_k_w"),
        py::arg("freqs_re"), py::arg("freqs_im"),
        py::arg("q_rope_out"), py::arg("k_rope_out"),
        py::arg("B"), py::arg("L_v"), py::arg("N"), py::arg("D_h"),
        py::arg("seq_len"), py::arg("eps") = 1e-6f,
        py::arg("stream") = 0);

    // In-place RMSnorm + RoPE on joint Q/K (pairs with qkv_scatter_mega)

    // G7.14 — Fused (per-K AWQ inv_s mul + per-tensor static FP8
    // quantize) for AWQ FP8 sites in action_expert + und_expert.
#ifdef FLASHRT_HAVE_MOTUS_VAE_FP8
    m.def("awq_quant_fp8_static_bf16",
        [](uintptr_t in_bf16, uintptr_t inv_s_bf16, uintptr_t out_fp8,
           uintptr_t act_scale, long long M, int K, uintptr_t stream) {
            flash_rt::quantize::awq_quant_fp8_static_bf16(
                to_ptr(in_bf16),
                to_ptr(inv_s_bf16),
                to_ptr(out_fp8),
                reinterpret_cast<const float*>(act_scale),
                M, K, to_stream(stream));
        },
        py::arg("in_bf16"), py::arg("inv_s_bf16"),
        py::arg("out_fp8"), py::arg("act_scale"),
        py::arg("M"), py::arg("K"),
        py::arg("stream") = 0);

    // FP16 variant of awq_quant_fp8_static for FP16-backbone models
    // (Chameleon-7B residual stream). Requires both the Motus FP8 gate
    // and the Chameleon build option.
#ifdef FLASHRT_ENABLE_CHAMELEON
    m.def("awq_quant_fp8_static_fp16",
        [](uintptr_t in_fp16, uintptr_t inv_s_fp16, uintptr_t out_fp8,
           uintptr_t act_scale, long long M, int K, uintptr_t stream) {
            flash_rt_awq_quant_fp8_static_fp16(
                to_ptr(in_fp16),
                to_ptr(inv_s_fp16),
                to_ptr(out_fp8),
                reinterpret_cast<const float*>(act_scale),
                M, K, to_stream(stream));
        },
        py::arg("in_fp16"), py::arg("inv_s_fp16"),
        py::arg("out_fp8"), py::arg("act_scale"),
        py::arg("M"), py::arg("K"),
        py::arg("stream") = 0);
#endif  // FLASHRT_ENABLE_CHAMELEON
#endif  // FLASHRT_HAVE_MOTUS_VAE_FP8

    // Motus 205ms path bindings. These are the production fused kernels
    // used by the cleaned Motus frontend; probe/test kernels stay archived.
    m.def("dequantize_fp8_static_bf16",
        [](uintptr_t input, uintptr_t output, uintptr_t d_scale,
           int n, uintptr_t stream) {
            dequantize_fp8_static_bf16(
                typed_ptr<__nv_fp8_e4m3>(input),
                typed_ptr<__nv_bfloat16>(output),
                reinterpret_cast<const float*>(d_scale),
                n, to_stream(stream));
        },
        py::arg("input"), py::arg("output"), py::arg("d_scale"),
        py::arg("n"), py::arg("stream") = 0);

    m.def("dequantize_fp8_static_bf16_2",
        [](uintptr_t in0, uintptr_t in1,
           uintptr_t out0, uintptr_t out1,
           uintptr_t s0, uintptr_t s1,
           int n, uintptr_t stream) {
            dequantize_fp8_static_bf16_2(
                typed_ptr<__nv_fp8_e4m3>(in0),
                typed_ptr<__nv_fp8_e4m3>(in1),
                typed_ptr<__nv_bfloat16>(out0),
                typed_ptr<__nv_bfloat16>(out1),
                reinterpret_cast<const float*>(s0),
                reinterpret_cast<const float*>(s1),
                n, to_stream(stream));
        },
        py::arg("in0"), py::arg("in1"),
        py::arg("out0"), py::arg("out1"),
        py::arg("s0"), py::arg("s1"),
        py::arg("n"), py::arg("stream") = 0);

    m.def("dequantize_fp8_static_bf16_6",
        [](uintptr_t in0, uintptr_t in1, uintptr_t in2,
           uintptr_t in3, uintptr_t in4, uintptr_t in5,
           uintptr_t out0, uintptr_t out1, uintptr_t out2,
           uintptr_t out3, uintptr_t out4, uintptr_t out5,
           uintptr_t s0, uintptr_t s1, uintptr_t s2,
           uintptr_t s3, uintptr_t s4, uintptr_t s5,
           int n, uintptr_t stream) {
            dequantize_fp8_static_bf16_6(
                typed_ptr<__nv_fp8_e4m3>(in0),
                typed_ptr<__nv_fp8_e4m3>(in1),
                typed_ptr<__nv_fp8_e4m3>(in2),
                typed_ptr<__nv_fp8_e4m3>(in3),
                typed_ptr<__nv_fp8_e4m3>(in4),
                typed_ptr<__nv_fp8_e4m3>(in5),
                typed_ptr<__nv_bfloat16>(out0),
                typed_ptr<__nv_bfloat16>(out1),
                typed_ptr<__nv_bfloat16>(out2),
                typed_ptr<__nv_bfloat16>(out3),
                typed_ptr<__nv_bfloat16>(out4),
                typed_ptr<__nv_bfloat16>(out5),
                reinterpret_cast<const float*>(s0),
                reinterpret_cast<const float*>(s1),
                reinterpret_cast<const float*>(s2),
                reinterpret_cast<const float*>(s3),
                reinterpret_cast<const float*>(s4),
                reinterpret_cast<const float*>(s5),
                n, to_stream(stream));
        },
        py::arg("in0"), py::arg("in1"), py::arg("in2"),
        py::arg("in3"), py::arg("in4"), py::arg("in5"),
        py::arg("out0"), py::arg("out1"), py::arg("out2"),
        py::arg("out3"), py::arg("out4"), py::arg("out5"),
        py::arg("s0"), py::arg("s1"), py::arg("s2"),
        py::arg("s3"), py::arg("s4"), py::arg("s5"),
        py::arg("n"), py::arg("stream") = 0);

    m.def("adaln_modulation6_bf16",
        [](uintptr_t adaln_params, uintptr_t layer_modulation,
           uintptr_t out0, uintptr_t out1, uintptr_t out2,
           uintptr_t out3, uintptr_t out4, uintptr_t out5,
           int B, int S, int D, uintptr_t stream) {
            adaln_modulation6_bf16(
                reinterpret_cast<const float*>(adaln_params),
                reinterpret_cast<const float*>(layer_modulation),
                typed_ptr<__nv_bfloat16>(out0),
                typed_ptr<__nv_bfloat16>(out1),
                typed_ptr<__nv_bfloat16>(out2),
                typed_ptr<__nv_bfloat16>(out3),
                typed_ptr<__nv_bfloat16>(out4),
                typed_ptr<__nv_bfloat16>(out5),
                B, S, D, to_stream(stream));
        },
        py::arg("adaln_params"), py::arg("layer_modulation"),
        py::arg("out0"), py::arg("out1"), py::arg("out2"),
        py::arg("out3"), py::arg("out4"), py::arg("out5"),
        py::arg("B"), py::arg("S"), py::arg("D"),
        py::arg("stream") = 0);

    m.def("ada_layer_norm_bf16_per_token",
        [](uintptr_t x, uintptr_t scale, uintptr_t shift, uintptr_t out,
           int seq_len, int dim, float eps, uintptr_t stream) {
            ada_layer_norm_bf16_per_token(
                typed_ptr<__nv_bfloat16>(x),
                typed_ptr<__nv_bfloat16>(scale),
                typed_ptr<__nv_bfloat16>(shift),
                typed_ptr<__nv_bfloat16>(out),
                seq_len, dim, eps, to_stream(stream));
        },
        py::arg("x"), py::arg("scale"), py::arg("shift"), py::arg("out"),
        py::arg("seq_len"), py::arg("dim"),
        py::arg("eps") = 1e-6f, py::arg("stream") = 0);

    m.def("ada_layer_norm_fp8_modfp8",
        [](uintptr_t x_bf16, uintptr_t scale_fp8, uintptr_t shift_fp8,
           uintptr_t scale_deq, uintptr_t shift_deq,
           uintptr_t out_fp8, uintptr_t act_scale,
           int seq_len, int dim, float eps, uintptr_t stream) {
            flash_rt::quantize::ada_layer_norm_fp8_modfp8(
                to_ptr(x_bf16), to_ptr(scale_fp8), to_ptr(shift_fp8),
                reinterpret_cast<const float*>(scale_deq),
                reinterpret_cast<const float*>(shift_deq),
                to_ptr(out_fp8),
                reinterpret_cast<const float*>(act_scale),
                seq_len, dim, eps, to_stream(stream));
        },
        py::arg("x_bf16"), py::arg("scale_fp8"), py::arg("shift_fp8"),
        py::arg("scale_deq"), py::arg("shift_deq"),
        py::arg("out_fp8"), py::arg("act_scale"),
        py::arg("seq_len"), py::arg("dim"),
        py::arg("eps") = 1e-6f, py::arg("stream") = 0);

    m.def("ada_layer_norm_nvfp4_swizzled_modfp8",
        [](uintptr_t x_bf16, uintptr_t scale_fp8, uintptr_t shift_fp8,
           uintptr_t scale_deq, uintptr_t shift_deq,
           uintptr_t packed_u8, uintptr_t sf_swizzled_u8,
           int seq_len, int dim, float eps, uintptr_t stream) {
            flash_rt::quantize::ada_layer_norm_nvfp4_swizzled_modfp8(
                to_ptr(x_bf16), to_ptr(scale_fp8), to_ptr(shift_fp8),
                reinterpret_cast<const float*>(scale_deq),
                reinterpret_cast<const float*>(shift_deq),
                to_ptr(packed_u8), to_ptr(sf_swizzled_u8),
                seq_len, dim, eps, to_stream(stream));
        },
        py::arg("x_bf16"), py::arg("scale_fp8"), py::arg("shift_fp8"),
        py::arg("scale_deq"), py::arg("shift_deq"),
        py::arg("packed_u8"), py::arg("sf_swizzled_u8"),
        py::arg("seq_len"), py::arg("dim"),
        py::arg("eps") = 1e-6f, py::arg("stream") = 0);

    m.def("awq_ada_layer_norm_fp8",
        [](uintptr_t x_bf16, uintptr_t scale_bf16, uintptr_t shift_bf16,
           uintptr_t inv_s_bf16, uintptr_t out_fp8, uintptr_t act_scale,
           int seq_len, int dim, float eps, uintptr_t stream) {
            flash_rt::quantize::awq_ada_layer_norm_fp8(
                to_ptr(x_bf16), to_ptr(scale_bf16), to_ptr(shift_bf16),
                to_ptr(inv_s_bf16), to_ptr(out_fp8),
                reinterpret_cast<const float*>(act_scale),
                seq_len, dim, eps, to_stream(stream));
        },
        py::arg("x_bf16"), py::arg("scale_bf16"), py::arg("shift_bf16"),
        py::arg("inv_s_bf16"), py::arg("out_fp8"), py::arg("act_scale"),
        py::arg("seq_len"), py::arg("dim"),
        py::arg("eps") = 1e-6f, py::arg("stream") = 0);

#ifdef FLASHRT_HAVE_MOTUS_VAE_FP8
    m.def("awq_quant2_fp8_static_bf16",
        [](uintptr_t in0_bf16, uintptr_t inv_s0_bf16, uintptr_t out0_fp8,
           uintptr_t act_scale0, long long M0, int K0,
           uintptr_t in1_bf16, uintptr_t inv_s1_bf16, uintptr_t out1_fp8,
           uintptr_t act_scale1, long long M1, int K1, uintptr_t stream) {
            flash_rt::quantize::awq_quant2_fp8_static_bf16(
                to_ptr(in0_bf16), to_ptr(inv_s0_bf16), to_ptr(out0_fp8),
                reinterpret_cast<const float*>(act_scale0), M0, K0,
                to_ptr(in1_bf16), to_ptr(inv_s1_bf16), to_ptr(out1_fp8),
                reinterpret_cast<const float*>(act_scale1), M1, K1,
                to_stream(stream));
        },
        py::arg("in0_bf16"), py::arg("inv_s0_bf16"),
        py::arg("out0_fp8"), py::arg("act_scale0"),
        py::arg("M0"), py::arg("K0"),
        py::arg("in1_bf16"), py::arg("inv_s1_bf16"),
        py::arg("out1_fp8"), py::arg("act_scale1"),
        py::arg("M1"), py::arg("K1"), py::arg("stream") = 0);
#endif  // FLASHRT_HAVE_MOTUS_VAE_FP8

    m.def("layer_norm_no_affine_fp8_static_bf16",
        [](uintptr_t x, uintptr_t out, uintptr_t d_scale,
           int seq_len, int dim, float eps, uintptr_t stream) {
            layer_norm_no_affine_fp8_static_bf16(
                typed_ptr<__nv_bfloat16>(x),
                typed_ptr<__nv_fp8_e4m3>(out),
                reinterpret_cast<const float*>(d_scale),
                seq_len, dim, eps, to_stream(stream));
        },
        py::arg("x"), py::arg("out"), py::arg("d_scale"),
        py::arg("seq_len"), py::arg("dim"),
        py::arg("eps") = 1e-6f, py::arg("stream") = 0);

    m.def("add_bf16_out",
        [](uintptr_t a, uintptr_t b, uintptr_t out, int n, uintptr_t stream) {
            add_bf16_out(typed_ptr<__nv_bfloat16>(a),
                         typed_ptr<__nv_bfloat16>(b),
                         typed_ptr<__nv_bfloat16>(out),
                         n, to_stream(stream));
        },
        py::arg("a"), py::arg("b"), py::arg("out"),
        py::arg("n"), py::arg("stream") = 0);

    m.def("euler_step_bf16_out",
        [](uintptr_t latent, uintptr_t velocity, uintptr_t out,
           float dt, int n, uintptr_t stream) {
            euler_step_bf16_out(typed_ptr<__nv_bfloat16>(latent),
                                typed_ptr<__nv_bfloat16>(velocity),
                                typed_ptr<__nv_bfloat16>(out),
                                dt, n, to_stream(stream));
        },
        py::arg("latent"), py::arg("velocity"), py::arg("out"),
        py::arg("dt"), py::arg("n"), py::arg("stream") = 0);

    m.def("teacher_force_first_frame_bf16",
        [](uintptr_t video_latent, uintptr_t cond_latent,
           int B, int C, int T, int H, int W, uintptr_t stream) {
            teacher_force_first_frame_bf16(
                typed_ptr<__nv_bfloat16>(video_latent),
                typed_ptr<__nv_bfloat16>(cond_latent),
                B, C, T, H, W, to_stream(stream));
        },
        py::arg("video_latent"), py::arg("cond_latent"),
        py::arg("B"), py::arg("C"), py::arg("T"), py::arg("H"), py::arg("W"),
        py::arg("stream") = 0);

    m.def("motus_decode_postprocess_bf16_to_fp32",
        [](uintptr_t decoded, uintptr_t out,
           int B, int C, int T_in, int H, int W, uintptr_t stream) {
            motus_decode_postprocess_bf16_to_fp32(
                typed_ptr<__nv_bfloat16>(decoded),
                reinterpret_cast<float*>(out),
                B, C, T_in, H, W, to_stream(stream));
        },
        py::arg("decoded"), py::arg("out"),
        py::arg("B"), py::arg("C"), py::arg("T_in"),
        py::arg("H"), py::arg("W"), py::arg("stream") = 0);

    m.def("cast_bf16_to_fp32",
        [](uintptr_t src, uintptr_t dst, int n, uintptr_t stream) {
            cast_bf16_to_fp32(typed_ptr<__nv_bfloat16>(src),
                              reinterpret_cast<float*>(dst),
                              n, to_stream(stream));
        },
        py::arg("src"), py::arg("dst"), py::arg("n"),
        py::arg("stream") = 0);

    m.def("ncdhw_to_blc_bf16",
        [](uintptr_t x, uintptr_t out,
           int B, int C, int T, int H, int W, uintptr_t stream) {
            ncdhw_to_blc_bf16(typed_ptr<__nv_bfloat16>(x),
                              typed_ptr<__nv_bfloat16>(out),
                              B, C, T, H, W, to_stream(stream));
        },
        py::arg("x"), py::arg("out"),
        py::arg("B"), py::arg("C"), py::arg("T"), py::arg("H"), py::arg("W"),
        py::arg("stream") = 0);

    m.def("dup_up3d_bf16",
        [](uintptr_t x, uintptr_t out,
           int B, int Cin, int Cout, int T, int H, int W,
           int factor_t, int factor_s, int repeats, int first_chunk,
           uintptr_t stream) {
            dup_up3d_bf16(typed_ptr<__nv_bfloat16>(x),
                          typed_ptr<__nv_bfloat16>(out),
                          B, Cin, Cout, T, H, W,
                          factor_t, factor_s, repeats, first_chunk,
                          to_stream(stream));
        },
        py::arg("x"), py::arg("out"),
        py::arg("B"), py::arg("Cin"), py::arg("Cout"),
        py::arg("T"), py::arg("H"), py::arg("W"),
        py::arg("factor_t"), py::arg("factor_s"),
        py::arg("repeats"), py::arg("first_chunk"),
        py::arg("stream") = 0);

    m.def("time_unshuffle2_bf16",
        [](uintptr_t x, uintptr_t out,
           int B, int C, int T, int H, int W, uintptr_t stream) {
            time_unshuffle2_bf16(typed_ptr<__nv_bfloat16>(x),
                                 typed_ptr<__nv_bfloat16>(out),
                                 B, C, T, H, W, to_stream(stream));
        },
        py::arg("x"), py::arg("out"),
        py::arg("B"), py::arg("C"), py::arg("T"), py::arg("H"), py::arg("W"),
        py::arg("stream") = 0);

    m.def("add_bias_ncdhw_bf16",
        [](uintptr_t x, uintptr_t bias,
           int B, int C, int T, int H, int W, uintptr_t stream) {
            add_bias_ncdhw_bf16(typed_ptr<__nv_bfloat16>(x),
                                typed_ptr<__nv_bfloat16>(bias),
                                B, C, T, H, W, to_stream(stream));
        },
        py::arg("x"), py::arg("bias"),
        py::arg("B"), py::arg("C"), py::arg("T"), py::arg("H"), py::arg("W"),
        py::arg("stream") = 0);

    m.def("update_cache2_ncdhw_bf16",
        [](uintptr_t cur, uintptr_t prev, uintptr_t out,
           int B, int C, int T, int H, int W, uintptr_t stream) {
            update_cache2_ncdhw_bf16(
                typed_ptr<__nv_bfloat16>(cur),
                typed_ptr<__nv_bfloat16>(prev),
                typed_ptr<__nv_bfloat16>(out),
                B, C, T, H, W, to_stream(stream));
        },
        py::arg("cur"), py::arg("prev"), py::arg("out"),
        py::arg("B"), py::arg("C"), py::arg("T"), py::arg("H"), py::arg("W"),
        py::arg("stream") = 0);

    m.def("gate_mul_residual_out_bf16",
        [](uintptr_t residual, uintptr_t x, uintptr_t gate,
           uintptr_t out, int n, uintptr_t stream) {
            gate_mul_residual_out_bf16(
                typed_ptr<__nv_bfloat16>(residual),
                typed_ptr<__nv_bfloat16>(x),
                typed_ptr<__nv_bfloat16>(gate),
                typed_ptr<__nv_bfloat16>(out),
                n, to_stream(stream));
        },
        py::arg("residual"), py::arg("x"), py::arg("gate"),
        py::arg("out"), py::arg("n"), py::arg("stream") = 0);

    m.def("gate_mul_residual_out_bf16_g1d",
        [](uintptr_t residual, uintptr_t x, uintptr_t gate_1d,
           uintptr_t out, int seq_len, int dim, uintptr_t stream) {
            gate_mul_residual_out_bf16_g1d(
                typed_ptr<__nv_bfloat16>(residual),
                typed_ptr<__nv_bfloat16>(x),
                typed_ptr<__nv_bfloat16>(gate_1d),
                typed_ptr<__nv_bfloat16>(out),
                seq_len, dim, to_stream(stream));
        },
        py::arg("residual"), py::arg("x"), py::arg("gate_1d"),
        py::arg("out"), py::arg("seq_len"), py::arg("dim"),
        py::arg("stream") = 0);

    m.def("gate_mul_residual_out_bf16_gate_fp8",
        [](uintptr_t residual, uintptr_t x, uintptr_t gate,
           uintptr_t gate_scale, uintptr_t out, int n, uintptr_t stream) {
            gate_mul_residual_out_bf16_gate_fp8(
                typed_ptr<__nv_bfloat16>(residual),
                typed_ptr<__nv_bfloat16>(x),
                typed_ptr<__nv_fp8_e4m3>(gate),
                reinterpret_cast<const float*>(gate_scale),
                typed_ptr<__nv_bfloat16>(out),
                n, to_stream(stream));
        },
        py::arg("residual"), py::arg("x"), py::arg("gate"),
        py::arg("gate_scale"), py::arg("out"),
        py::arg("n"), py::arg("stream") = 0);

    m.def("bias_residual_out_bf16",
        [](uintptr_t residual, uintptr_t x, uintptr_t bias,
           uintptr_t out, int seq_len, int dim, uintptr_t stream) {
            bias_residual_out_bf16(
                typed_ptr<__nv_bfloat16>(residual),
                typed_ptr<__nv_bfloat16>(x),
                typed_ptr<__nv_bfloat16>(bias),
                typed_ptr<__nv_bfloat16>(out),
                seq_len, dim, to_stream(stream));
        },
        py::arg("residual"), py::arg("x"), py::arg("bias"),
        py::arg("out"), py::arg("seq_len"), py::arg("dim"),
        py::arg("stream") = 0);

    m.def("bias_gate_mul_residual_out_bf16",
        [](uintptr_t residual, uintptr_t x, uintptr_t bias, uintptr_t gate,
           uintptr_t out, int seq_len, int dim, uintptr_t stream) {
            bias_gate_mul_residual_out_bf16(
                typed_ptr<__nv_bfloat16>(residual),
                typed_ptr<__nv_bfloat16>(x),
                typed_ptr<__nv_bfloat16>(bias),
                typed_ptr<__nv_bfloat16>(gate),
                typed_ptr<__nv_bfloat16>(out),
                seq_len, dim, to_stream(stream));
        },
        py::arg("residual"), py::arg("x"), py::arg("bias"),
        py::arg("gate"), py::arg("out"),
        py::arg("seq_len"), py::arg("dim"), py::arg("stream") = 0);

    m.def("bias_gate_mul_residual_out_bf16_g1d",
        [](uintptr_t residual, uintptr_t x, uintptr_t bias, uintptr_t gate_1d,
           uintptr_t out, int seq_len, int dim, uintptr_t stream) {
            bias_gate_mul_residual_out_bf16_g1d(
                typed_ptr<__nv_bfloat16>(residual),
                typed_ptr<__nv_bfloat16>(x),
                typed_ptr<__nv_bfloat16>(bias),
                typed_ptr<__nv_bfloat16>(gate_1d),
                typed_ptr<__nv_bfloat16>(out),
                seq_len, dim, to_stream(stream));
        },
        py::arg("residual"), py::arg("x"), py::arg("bias"),
        py::arg("gate_1d"), py::arg("out"),
        py::arg("seq_len"), py::arg("dim"), py::arg("stream") = 0);

    m.def("bias_gate_mul_residual_out_bf16_gate_fp8",
        [](uintptr_t residual, uintptr_t x, uintptr_t bias,
           uintptr_t gate, uintptr_t gate_scale, uintptr_t out,
           int seq_len, int dim, uintptr_t stream) {
            bias_gate_mul_residual_out_bf16_gate_fp8(
                typed_ptr<__nv_bfloat16>(residual),
                typed_ptr<__nv_bfloat16>(x),
                typed_ptr<__nv_bfloat16>(bias),
                typed_ptr<__nv_fp8_e4m3>(gate),
                reinterpret_cast<const float*>(gate_scale),
                typed_ptr<__nv_bfloat16>(out),
                seq_len, dim, to_stream(stream));
        },
        py::arg("residual"), py::arg("x"), py::arg("bias"),
        py::arg("gate"), py::arg("gate_scale"), py::arg("out"),
        py::arg("seq_len"), py::arg("dim"), py::arg("stream") = 0);

#ifdef FLASHRT_HAVE_MOTUS_VAE_FP8
    m.def("bf16_rms_silu_ncdhw",
        [](uintptr_t x_bf16, uintptr_t gamma_bf16, uintptr_t y_bf16,
           uintptr_t prev_cache_bf16, uintptr_t next_cache_bf16,
           int B, int C, int T, int H, int W, float eps,
           uintptr_t stream) {
            return flash_rt::quantize::bf16_rms_silu_ncdhw(
                to_ptr(x_bf16), to_ptr(gamma_bf16), to_ptr(y_bf16),
                prev_cache_bf16 ? to_ptr(prev_cache_bf16) : nullptr,
                next_cache_bf16 ? to_ptr(next_cache_bf16) : nullptr,
                B, C, T, H, W, eps, to_stream(stream));
        },
        py::arg("x_bf16"), py::arg("gamma_bf16"), py::arg("y_bf16"),
        py::arg("prev_cache_bf16"), py::arg("next_cache_bf16"),
        py::arg("B"), py::arg("C"), py::arg("T"), py::arg("H"), py::arg("W"),
        py::arg("eps") = 1e-6f, py::arg("stream") = 0);

    m.def("bf16_rms_norm_ncdhw",
        [](uintptr_t x_bf16, uintptr_t gamma_bf16, uintptr_t bias_bf16,
           uintptr_t y_bf16, int B, int C, int T, int H, int W,
           float eps, uintptr_t stream) {
            return flash_rt::quantize::bf16_rms_norm_ncdhw(
                to_ptr(x_bf16), to_ptr(gamma_bf16),
                bias_bf16 ? to_ptr(bias_bf16) : nullptr,
                to_ptr(y_bf16), B, C, T, H, W, eps, to_stream(stream));
        },
        py::arg("x_bf16"), py::arg("gamma_bf16"), py::arg("bias_bf16"),
        py::arg("y_bf16"),
        py::arg("B"), py::arg("C"), py::arg("T"), py::arg("H"), py::arg("W"),
        py::arg("eps") = 1e-6f, py::arg("stream") = 0);

    m.def("bf16_pack_t1_cache3_nchw_channels_last",
        [](uintptr_t prev_cache_bf16, uintptr_t cur_bf16, uintptr_t out_bf16,
           int C, int H, int W, uintptr_t stream) {
            return flash_rt::quantize::bf16_pack_t1_cache3_nchw_channels_last(
                to_ptr(prev_cache_bf16), to_ptr(cur_bf16), to_ptr(out_bf16),
                C, H, W, to_stream(stream));
        },
        py::arg("prev_cache_bf16"), py::arg("cur_bf16"), py::arg("out_bf16"),
        py::arg("C"), py::arg("H"), py::arg("W"), py::arg("stream") = 0);

    m.def("bf16_ndhwc_to_ncdhw_add_bf16",
        [](uintptr_t x_NDHWC, uintptr_t residual_NCDHW, uintptr_t y_NCDHW,
           int B, int C, int T, int H, int W,
           long long rs_b, long long rs_c, long long rs_t,
           long long rs_h, long long rs_w, uintptr_t stream) {
            return flash_rt::quantize::bf16_ndhwc_to_ncdhw_add_bf16(
                to_ptr(x_NDHWC), to_ptr(residual_NCDHW), to_ptr(y_NCDHW),
                B, C, T, H, W, rs_b, rs_c, rs_t, rs_h, rs_w,
                to_stream(stream));
        },
        py::arg("x_NDHWC"), py::arg("residual_NCDHW"), py::arg("y_NCDHW"),
        py::arg("B"), py::arg("C"), py::arg("T"), py::arg("H"), py::arg("W"),
        py::arg("rs_b"), py::arg("rs_c"), py::arg("rs_t"),
        py::arg("rs_h"), py::arg("rs_w"), py::arg("stream") = 0);

    m.def("bf16_upsample2x_quant_fp8_nchw_to_nhwc",
        [](uintptr_t x_bf16, uintptr_t y_fp8,
           int N, int C, int H, int W, float act_scale, uintptr_t stream) {
            return flash_rt::quantize::bf16_upsample2x_quant_fp8_nchw_to_nhwc(
                to_ptr(x_bf16), to_ptr(y_fp8),
                N, C, H, W, act_scale, to_stream(stream));
        },
        py::arg("x_bf16"), py::arg("y_fp8"),
        py::arg("N"), py::arg("C"), py::arg("H"), py::arg("W"),
        py::arg("act_scale"), py::arg("stream") = 0);
#endif  // FLASHRT_HAVE_MOTUS_VAE_FP8

    m.def("qkv_split_bias_norm_rope_v_bf16",
        [](uintptr_t packed_qkv, uintptr_t qkv_bias,
           uintptr_t norm_q_w, uintptr_t norm_k_w,
           uintptr_t freqs_re, uintptr_t freqs_im,
           uintptr_t q_rope_out, uintptr_t k_rope_out, uintptr_t v_out,
           int B, int L_v, int N, int D_h, int seq_len,
           float eps, uintptr_t stream) {
            flash_rt::quantize::qkv_split_bias_norm_rope_v_bf16(
                to_ptr(packed_qkv), to_ptr(qkv_bias),
                to_ptr(norm_q_w), to_ptr(norm_k_w),
                reinterpret_cast<const float*>(freqs_re),
                reinterpret_cast<const float*>(freqs_im),
                to_ptr(q_rope_out), to_ptr(k_rope_out), to_ptr(v_out),
                B, L_v, N, D_h, seq_len, eps, to_stream(stream));
        },
        py::arg("packed_qkv"), py::arg("qkv_bias"),
        py::arg("norm_q_w"), py::arg("norm_k_w"),
        py::arg("freqs_re"), py::arg("freqs_im"),
        py::arg("q_rope_out"), py::arg("k_rope_out"), py::arg("v_out"),
        py::arg("B"), py::arg("L_v"), py::arg("N"), py::arg("D_h"),
        py::arg("seq_len"), py::arg("eps") = 1e-6f,
        py::arg("stream") = 0);

    m.def("qkv_split_bias_norm_rope_v_cat_bf16",
        [](uintptr_t packed_qkv, uintptr_t qkv_bias,
           uintptr_t norm_q_w, uintptr_t norm_k_w,
           uintptr_t freqs_re, uintptr_t freqs_im,
           uintptr_t q_cat_out, uintptr_t k_cat_out, uintptr_t v_cat_out,
           int B, int total_L, int video_offset, int L_v,
           int N, int D_h, int seq_len, float eps, uintptr_t stream) {
            flash_rt::quantize::qkv_split_bias_norm_rope_v_cat_bf16(
                to_ptr(packed_qkv), to_ptr(qkv_bias),
                to_ptr(norm_q_w), to_ptr(norm_k_w),
                reinterpret_cast<const float*>(freqs_re),
                reinterpret_cast<const float*>(freqs_im),
                to_ptr(q_cat_out), to_ptr(k_cat_out), to_ptr(v_cat_out),
                B, total_L, video_offset, L_v, N, D_h, seq_len, eps,
                to_stream(stream));
        },
        py::arg("packed_qkv"), py::arg("qkv_bias"),
        py::arg("norm_q_w"), py::arg("norm_k_w"),
        py::arg("freqs_re"), py::arg("freqs_im"),
        py::arg("q_cat_out"), py::arg("k_cat_out"), py::arg("v_cat_out"),
        py::arg("B"), py::arg("total_L"), py::arg("video_offset"),
        py::arg("L_v"), py::arg("N"), py::arg("D_h"),
        py::arg("seq_len"), py::arg("eps") = 1e-6f,
        py::arg("stream") = 0);
#ifdef FLASHRT_ENABLE_LINGBOT_VA_SM89

    m.def("qkv_split_bias_norm_rope_v_cat2_bf16",
        [](uintptr_t packed_qkv, uintptr_t qkv_bias,
           uintptr_t norm_q_w, uintptr_t norm_k_w,
           uintptr_t freqs_re, uintptr_t freqs_im,
           uintptr_t q_cat_out, uintptr_t k_cat_out, uintptr_t v_cat_out,
           int B, int Lq, int off_q, int Lkv, int off_kv, int L_v,
           int N, int D_h, int seq_len, float eps, uintptr_t stream) {
            flash_rt::quantize::qkv_split_bias_norm_rope_v_cat2_bf16(
                to_ptr(packed_qkv), to_ptr(qkv_bias),
                to_ptr(norm_q_w), to_ptr(norm_k_w),
                reinterpret_cast<const float*>(freqs_re),
                reinterpret_cast<const float*>(freqs_im),
                to_ptr(q_cat_out), to_ptr(k_cat_out), to_ptr(v_cat_out),
                B, Lq, off_q, Lkv, off_kv, L_v, N, D_h, seq_len, eps,
                to_stream(stream));
        },
        py::arg("packed_qkv"), py::arg("qkv_bias"),
        py::arg("norm_q_w"), py::arg("norm_k_w"),
        py::arg("freqs_re"), py::arg("freqs_im"),
        py::arg("q_cat_out"), py::arg("k_cat_out"), py::arg("v_cat_out"),
        py::arg("B"), py::arg("Lq"), py::arg("off_q"), py::arg("Lkv"),
        py::arg("off_kv"), py::arg("L_v"), py::arg("N"), py::arg("D_h"),
        py::arg("seq_len"), py::arg("eps") = 1e-6f,
        py::arg("stream") = 0);

    m.def("qkv_split_bias_norm_rope_v_cat2_sage",
        [](uintptr_t packed_qkv, uintptr_t qkv_bias,
           uintptr_t norm_q_w, uintptr_t norm_k_w,
           uintptr_t freqs_re, uintptr_t freqs_im,
           uintptr_t q_cat_out, uintptr_t k_cat_out, uintptr_t v_cat_out,
           int B, int Lq, int off_q, int Lkv, int off_kv, int L_v,
           int N, int D_h, int seq_len, float eps,
           float q_scale, float k_scale, uintptr_t stream,
           int v_out_rows, int off_v, uintptr_t q_scale_h, uintptr_t k_scale_h,
           uintptr_t ring_origin, int ring_R) {
            flash_rt::quantize::qkv_split_bias_norm_rope_v_cat2_sage(
                to_ptr(packed_qkv), to_ptr(qkv_bias),
                to_ptr(norm_q_w), to_ptr(norm_k_w),
                reinterpret_cast<const float*>(freqs_re),
                reinterpret_cast<const float*>(freqs_im),
                to_ptr(q_cat_out), to_ptr(k_cat_out), to_ptr(v_cat_out),
                B, Lq, off_q, Lkv, off_kv, L_v, N, D_h, seq_len, eps,
                q_scale, k_scale, v_out_rows, off_v, to_stream(stream),
                reinterpret_cast<const float*>(q_scale_h),
                reinterpret_cast<const float*>(k_scale_h),
                reinterpret_cast<const int*>(ring_origin), ring_R);
        },
        py::arg("packed_qkv"), py::arg("qkv_bias"),
        py::arg("norm_q_w"), py::arg("norm_k_w"),
        py::arg("freqs_re"), py::arg("freqs_im"),
        py::arg("q_cat_out"), py::arg("k_cat_out"), py::arg("v_cat_out"),
        py::arg("B"), py::arg("Lq"), py::arg("off_q"), py::arg("Lkv"),
        py::arg("off_kv"), py::arg("L_v"), py::arg("N"), py::arg("D_h"),
        py::arg("seq_len"), py::arg("eps") = 1e-6f,
        py::arg("q_scale") = 1.0f, py::arg("k_scale") = 1.0f,
        py::arg("stream") = 0,
        py::arg("v_out_rows") = -1, py::arg("off_v") = -1,
        py::arg("q_scale_h") = 0, py::arg("k_scale_h") = 0,
        py::arg("ring_origin") = 0, py::arg("ring_R") = 0,
        "QKV split+norm+RoPE emitting int8 q/k (static scales; per head when "
        "q_scale_h/k_scale_h are given) and fp16 v "
        "for the Sage2 SM89 attention core.");

    m.def("v_transpose_f8",
        [](uintptr_t src, uintptr_t dst, long total, int H, int D, int LT,
           int off, int PAD, float scale, uintptr_t stream) {
            flash_rt::quantize::v_transpose_f8(
                to_ptr(src), to_ptr(dst), total, H, D, LT, off, PAD, scale,
                to_stream(stream));
        },
        py::arg("src"), py::arg("dst"), py::arg("total"), py::arg("H"),
        py::arg("D"), py::arg("LT"), py::arg("off"), py::arg("PAD"),
        py::arg("scale") = 1.0f, py::arg("stream") = 0,
        "fp16 V -> fp8 e4m3 transposed into [B, D, H, PAD] at KV offset off.");

    m.def("kv_window_shift_sage",
        [](uintptr_t k, uintptr_t vt, int B, int total, int row_bytes, int pad,
           int keep, int drop, uintptr_t stream) {
            int rc = flash_rt::quantize::kv_window_shift_sage(
                to_ptr(k), to_ptr(vt), B, total, row_bytes, pad, keep, drop,
                to_stream(stream));
            if (rc != 0)
                throw std::runtime_error("kv_window_shift_sage failed (rc=" +
                                         std::to_string(rc) + ")");
        },
        py::arg("k"), py::arg("vt"), py::arg("B"), py::arg("total"),
        py::arg("row_bytes"), py::arg("pad"), py::arg("keep"), py::arg("drop"),
        py::arg("stream") = 0,
        "In-place one-pass window shift of a Sage int8-K / transposed fp8-V cache.");

    m.def("v_transpose_f8_tile",
        [](uintptr_t src, uintptr_t dst, int B, int H, int D, int LT,
           int off, int PAD, float scale, uintptr_t stream) {
            flash_rt::quantize::v_transpose_f8_tile(
                to_ptr(src), to_ptr(dst), B, H, D, LT, off, PAD, scale,
                to_stream(stream));
        },
        py::arg("src"), py::arg("dst"), py::arg("B"), py::arg("H"),
        py::arg("D"), py::arg("LT"), py::arg("off"), py::arg("PAD"),
        py::arg("scale") = 1.0f, py::arg("stream") = 0,
        "Coalesced 32x32-tile fp16 V -> fp8 e4m3 transpose (off must be 16-aligned).");

    m.def("kv_ring_advance",
        [](uintptr_t origin, int drop, int ring_R, uintptr_t stream) {
            int rc = flash_rt::quantize::kv_ring_advance(to_ptr(origin), drop, ring_R,
                                                         to_stream(stream));
            if (rc != 0)
                throw std::runtime_error("kv_ring_advance failed (rc=" + std::to_string(rc) + ")");
        },
        py::arg("origin"), py::arg("drop"), py::arg("ring_R"), py::arg("stream") = 0,
        "K-ring window move: origin = (origin + drop) % ring_R on the device.");

    m.def("sage2_attn_self_f8",
        [](uintptr_t Q, uintptr_t K, uintptr_t V, uintptr_t O,
           uintptr_t q_scale, uintptr_t k_scale, uintptr_t v_scale,
           int B, int Sq, int Skv, int H, float sm_scale,
           int q_bz, int k_bz, int v_padded_k, int o_bz, uintptr_t stream) {
            int rc = flash_rt::attention::sage2::qk_int8_sv_f8_bf16_nhd_d128_strided(
                to_ptr(Q), to_ptr(K), to_ptr(V), to_ptr(O),
                to_ptr(q_scale), to_ptr(k_scale), to_ptr(v_scale),
                B, Sq, Skv, H, sm_scale, q_bz, k_bz, v_padded_k, o_bz,
                to_stream(stream));
            if (rc != 0)
                throw std::runtime_error("sage2_attn_self_f8 launch failed");
        },
        py::arg("Q"), py::arg("K"), py::arg("V"), py::arg("O"),
        py::arg("q_scale"), py::arg("k_scale"), py::arg("v_scale"),
        py::arg("batch"), py::arg("seqlen_q"), py::arg("seqlen_k"),
        py::arg("num_heads"), py::arg("softmax_scale"),
        py::arg("q_batch_stride"), py::arg("k_batch_stride"),
        py::arg("v_padded_k"), py::arg("o_batch_stride"),
        py::arg("stream") = 0,
        "Sage2 SM89 attention, V in per-channel fp8 [B, D, H, PAD].");

    m.def("flow_cfg_euler_patch_bf16",
        [](uintptr_t pred, uintptr_t lat, uintptr_t out, int C, int F, int H, int W,
           int ph, int pw, int ld, float g, float dsig, uintptr_t stream) {
            int rc = flash_rt::kernels::flow_cfg_euler_patch_bf16(
                to_ptr(pred), to_ptr(lat), to_ptr(out), C, F, H, W, ph, pw, ld, g, dsig,
                to_stream(stream));
            if (rc != 0)
                throw std::runtime_error("flow_cfg_euler_patch_bf16 failed (rc=" +
                                         std::to_string(rc) + ")");
        },
        py::arg("pred"), py::arg("lat"), py::arg("out"), py::arg("C"), py::arg("F"),
        py::arg("H"), py::arg("W"), py::arg("ph"), py::arg("pw"), py::arg("ld"),
        py::arg("g"), py::arg("dsig"), py::arg("stream") = 0,
        "CFG blend + Euler step from a [2, L, ld] bf16 patch sequence into a "
        "[C, F, H, W] latent (bf16 roundings of the tensor expressions).");

    m.def("xattn_probs_fp8",
        [](uintptr_t q, int ld_q, uintptr_t keys, int ld_k, uintptr_t log2_mult,
           uintptr_t row_elem, uintptr_t elem_k0, uintptr_t elem_nk, uintptr_t elem_col0,
           uintptr_t col_scale, uintptr_t P, int ld_p, int L, int heads, int hd,
           float scale, float p_mul, uintptr_t stream) {
            int rc = flash_rt::kernels::xattn_probs_fp8(
                to_ptr(q), ld_q, to_ptr(keys), ld_k,
                reinterpret_cast<const float*>(log2_mult),
                reinterpret_cast<const int*>(row_elem), reinterpret_cast<const int*>(elem_k0),
                reinterpret_cast<const int*>(elem_nk), reinterpret_cast<const int*>(elem_col0),
                reinterpret_cast<const float*>(col_scale), to_ptr(P), ld_p, L, heads, hd,
                scale, p_mul, to_stream(stream));
            if (rc != 0)
                throw std::runtime_error("xattn_probs_fp8 failed (rc=" +
                                         std::to_string(rc) + ")");
        },
        py::arg("q"), py::arg("ld_q"), py::arg("keys"), py::arg("ld_k"),
        py::arg("log2_mult"), py::arg("row_elem"), py::arg("elem_k0"), py::arg("elem_nk"),
        py::arg("elem_col0"), py::arg("col_scale"), py::arg("P"), py::arg("ld_p"),
        py::arg("L"), py::arg("heads"), py::arg("hd"), py::arg("scale"), py::arg("p_mul"),
        py::arg("stream") = 0,
        "Cross-attention probabilities over a few distinct text keys as FP8 "
        "operands of the projected-value GEMM.");

    m.def("flow_euler_window_bf16",
        [](uintptr_t xs, uintptr_t v, uintptr_t dsig, int s, int ws, int r, int n,
           int E, int v_ch, int v_ld, int v_pt, bool extrap, uintptr_t nl,
           uintptr_t mask, int ch_stride, int ws_next, uintptr_t stream) {
            int rc = flash_rt::kernels::flow_euler_window_bf16(
                to_ptr(xs), to_ptr(v), reinterpret_cast<const float*>(dsig), s, ws, r,
                n, E, v_ch, v_ld, v_pt, extrap, to_ptr(nl), to_ptr(mask), ch_stride,
                ws_next, to_stream(stream));
            if (rc != 0)
                throw std::runtime_error("flow_euler_window_bf16 failed (rc=" +
                                         std::to_string(rc) + ")");
        },
        py::arg("xs"), py::arg("v"), py::arg("dsig"), py::arg("s"), py::arg("ws"),
        py::arg("r"), py::arg("n"), py::arg("E"), py::arg("v_ch"), py::arg("v_ld"),
        py::arg("v_pt"), py::arg("extrap"), py::arg("nl"),
        py::arg("mask"), py::arg("ch_stride"), py::arg("ws_next"),
        py::arg("stream") = 0,
        "One sliding-window Picard sweep's Euler recurrence over bf16 latents "
        "(and the next sweep's masked inputs).");

    m.def("sage2_attn_self_f8_lse",
        [](uintptr_t Q, uintptr_t K, uintptr_t V, uintptr_t O, uintptr_t lse,
           uintptr_t q_scale, uintptr_t k_scale, uintptr_t v_scale,
           int B, int Sq, int Skv, int H, float sm_scale,
           int q_bz, int k_bz, int v_padded_k, int o_bz,
           uintptr_t stream, bool per_head_scales, int tile,
           uintptr_t ring_origin, int ring_R, int ring_start) {
            int rc = ring_R > 0
                ? flash_rt::attention::sage2::qk_int8_sv_f8_bf16_nhd_d128_strided_ring(
                      to_ptr(Q), to_ptr(K), to_ptr(V), to_ptr(O),
                      reinterpret_cast<float*>(lse),
                      to_ptr(q_scale), to_ptr(k_scale), to_ptr(v_scale),
                      B, Sq, Skv, H, sm_scale, q_bz, k_bz, v_padded_k, o_bz,
                      to_stream(stream), nullptr, nullptr, per_head_scales, tile,
                      reinterpret_cast<const int*>(ring_origin), ring_R, ring_start)
                : flash_rt::attention::sage2::qk_int8_sv_f8_bf16_nhd_d128_strided_lse(
                      to_ptr(Q), to_ptr(K), to_ptr(V), to_ptr(O),
                      reinterpret_cast<float*>(lse),
                      to_ptr(q_scale), to_ptr(k_scale), to_ptr(v_scale),
                      B, Sq, Skv, H, sm_scale, q_bz, k_bz, v_padded_k, o_bz,
                      to_stream(stream), per_head_scales, tile);
            if (rc != 0)
                throw std::runtime_error("sage2_attn_self_f8_lse launch failed");
        },
        py::arg("Q"), py::arg("K"), py::arg("V"), py::arg("O"), py::arg("lse"),
        py::arg("q_scale"), py::arg("k_scale"), py::arg("v_scale"),
        py::arg("batch"), py::arg("seqlen_q"), py::arg("seqlen_k"),
        py::arg("num_heads"), py::arg("softmax_scale"),
        py::arg("q_batch_stride"), py::arg("k_batch_stride"),
        py::arg("v_padded_k"), py::arg("o_batch_stride"),
        py::arg("stream") = 0, py::arg("per_head_scales") = false, py::arg("tile") = 0,
        py::arg("ring_origin") = 0, py::arg("ring_R") = 0, py::arg("ring_start") = 0,
        "Sage2 SM89 attention (tile 0: 128x32, 1: 32x16, 2: 128x16), V fp8 [B, D, H, PAD], "
        "also writing the log2-domain LSE [B, H, S_q]. ring_R > 0: K is a ring "
        "(see qk_int8_sv_f8_bf16_nhd_d128_strided_ring).");

    m.def("sage2_tail_merge_fp8",
        [](uintptr_t q8, uintptr_t k8, uintptr_t v16, uintptr_t o_shared,
           uintptr_t lse_shared, uintptr_t q_scale, uintptr_t k_scale,
           bool per_head, float sm_scale, int groups, int group_rows, int H,
           uintptr_t out_fp8, uintptr_t out_scale, uintptr_t out_bf16,
           uintptr_t stream, int rs_reduce) {
            int rc = flash_rt::attention::sage2::sage2_tail_merge_fp8(
                to_ptr(q8), to_ptr(k8), to_ptr(v16), to_ptr(o_shared),
                reinterpret_cast<const float*>(lse_shared),
                reinterpret_cast<const float*>(q_scale),
                reinterpret_cast<const float*>(k_scale), per_head, sm_scale,
                groups, group_rows, H, to_ptr(out_fp8),
                reinterpret_cast<float*>(out_scale), to_ptr(out_bf16),
                to_stream(stream), rs_reduce);
            if (rc != 0)
                throw std::runtime_error("sage2_tail_merge_fp8 failed (rc=" +
                                         std::to_string(rc) + ")");
        },
        py::arg("q8"), py::arg("k8"), py::arg("v16"), py::arg("o_shared"),
        py::arg("lse_shared"), py::arg("q_scale"), py::arg("k_scale"),
        py::arg("per_head"), py::arg("sm_scale"), py::arg("groups"),
        py::arg("group_rows"), py::arg("num_heads"), py::arg("out_fp8"),
        py::arg("out_scale"), py::arg("out_bf16") = 0, py::arg("stream") = 0,
        py::arg("rs_reduce") = 0,
        "Private 16-key segment per 16-row query group merged with a shared "
        "segment (normalised output + log2 LSE); FP8 block-128 output.");

    m.def("sage2_attn_self_f8_tile",
        [](uintptr_t Q, uintptr_t K, uintptr_t V, uintptr_t O,
           uintptr_t q_scale, uintptr_t k_scale, uintptr_t v_scale,
           int B, int Sq, int Skv, int H, float sm_scale,
           int q_bz, int k_bz, int v_padded_k, int o_bz, int tile,
           uintptr_t stream, float pad_extra, bool pad_exact, uintptr_t out_fp8,
           uintptr_t out_fp8_scale, bool per_head_scales,
           uintptr_t ring_origin, int ring_R, int ring_start) {
            if (ring_R > 0) {
                if (pad_extra != 0.0f)
                    throw std::runtime_error("sage2_attn_self_f8_tile: no pad_extra on a K ring");
                int rc = flash_rt::attention::sage2::qk_int8_sv_f8_bf16_nhd_d128_strided_ring(
                    to_ptr(Q), to_ptr(K), to_ptr(V), to_ptr(O), nullptr,
                    to_ptr(q_scale), to_ptr(k_scale), to_ptr(v_scale),
                    B, Sq, Skv, H, sm_scale, q_bz, k_bz, v_padded_k, o_bz,
                    to_stream(stream), to_ptr(out_fp8),
                    reinterpret_cast<float*>(out_fp8_scale), per_head_scales, tile,
                    reinterpret_cast<const int*>(ring_origin), ring_R, ring_start);
                if (rc != 0)
                    throw std::runtime_error("sage2_attn_self_f8_tile (ring) launch failed (rc=" +
                                             std::to_string(rc) + ")");
                return;
            }
            auto fn = (tile == 1)
                          ? flash_rt::attention::sage2::qk_int8_sv_f8_bf16_nhd_d128_strided_sq
                          : (tile == 2)
                                ? flash_rt::attention::sage2::qk_int8_sv_f8_bf16_nhd_d128_strided_w16
                          : (tile == 3)
                                ? flash_rt::attention::sage2::qk_int8_sv_f8_bf16_nhd_d128_strided_q64
                                : flash_rt::attention::sage2::qk_int8_sv_f8_bf16_nhd_d128_strided;
            int rc = fn(to_ptr(Q), to_ptr(K), to_ptr(V), to_ptr(O),
                        to_ptr(q_scale), to_ptr(k_scale), to_ptr(v_scale),
                        B, Sq, Skv, H, sm_scale, q_bz, k_bz, v_padded_k, o_bz,
                        to_stream(stream), pad_extra, pad_exact, to_ptr(out_fp8),
                        reinterpret_cast<float*>(out_fp8_scale), per_head_scales);
            if (rc != 0)
                throw std::runtime_error("sage2_attn_self_f8_tile launch failed");
        },
        py::arg("Q"), py::arg("K"), py::arg("V"), py::arg("O"),
        py::arg("q_scale"), py::arg("k_scale"), py::arg("v_scale"),
        py::arg("batch"), py::arg("seqlen_q"), py::arg("seqlen_k"),
        py::arg("num_heads"), py::arg("softmax_scale"),
        py::arg("q_batch_stride"), py::arg("k_batch_stride"),
        py::arg("v_padded_k"), py::arg("o_batch_stride"),
        py::arg("tile") = 0, py::arg("stream") = 0, py::arg("pad_extra") = 0.0f, py::arg("pad_exact") = false,
        py::arg("out_fp8") = 0, py::arg("out_fp8_scale") = 0,
        py::arg("per_head_scales") = false,
        py::arg("ring_origin") = 0, py::arg("ring_R") = 0, py::arg("ring_start") = 0,
        "Sage2 SM89 attention with a query-tile selector: 0 = 128x32 (delivered),\n"
        "1 = 32x16 short-query tile (S_q <= 32), 2 = 128x16 eight-warp tile,\n"
        "3 = 64x16 four-warp tile.\n"
        "pad_extra > 0: the last key stands for pad_extra + 1 identical K/V rows;\n"
        "pad_exact weights all of them at the fp32 probability instead of its e4m3 rounding.\n"
        "out_fp8/out_fp8_scale: emit O as FP8 with one scale per (row, head) -- the\n"
        "fp8_per_token_block128_quant of the bf16 output -- instead of bf16.\n"
        "per_head_scales: q_scale/k_scale are [num_heads] static per-head scales.\n"
        "ring_R > 0: K is a ring (key j at row (ring_origin[0] + ring_start + j) % ring_R).");

    m.def("sage2_attn_self",
        [](uintptr_t Q, uintptr_t K, uintptr_t V, uintptr_t O,
           uintptr_t q_scale, uintptr_t k_scale,
           int B, int Sq, int Skv, int H, float sm_scale,
           int q_bz, int k_bz, int v_bz, int o_bz, uintptr_t stream) {
            int rc = flash_rt::attention::sage2::qk_int8_sv_f16_bf16_nhd_d128_strided(
                to_ptr(Q), to_ptr(K), to_ptr(V), to_ptr(O),
                to_ptr(q_scale), to_ptr(k_scale), B, Sq, Skv, H, sm_scale,
                q_bz, k_bz, v_bz, o_bz, to_stream(stream));
            if (rc != 0)
                throw std::runtime_error("sage2_attn_self launch failed");
        },
        py::arg("Q"), py::arg("K"), py::arg("V"), py::arg("O"),
        py::arg("q_scale"), py::arg("k_scale"),
        py::arg("batch"), py::arg("seqlen_q"), py::arg("seqlen_k"),
        py::arg("num_heads"), py::arg("softmax_scale"),
        py::arg("q_batch_stride"), py::arg("k_batch_stride"),
        py::arg("v_batch_stride"), py::arg("o_batch_stride"),
        py::arg("stream") = 0,
        "Sage2 SM89 self-attention (int8 QK, fp16 V), explicit batch strides "
        "so the KV cache's fixed-capacity prefix can be used in place.");

#endif  // FLASHRT_ENABLE_LINGBOT_VA_SM89

    m.def("qkv_split_norm2_bf16",
        [](uintptr_t packed_a, uintptr_t norm_a_q_w, uintptr_t norm_a_k_w,
           uintptr_t q_a_out, uintptr_t k_a_out,
           int B, int L_a, int N, int D_h, float eps_a,
           uintptr_t packed_u, uintptr_t norm_u_q_w, uintptr_t norm_u_k_w,
           uintptr_t q_u_out, uintptr_t k_u_out,
           int L_u, float eps_u, uintptr_t stream) {
            flash_rt::quantize::qkv_split_norm2_bf16(
                to_ptr(packed_a), to_ptr(norm_a_q_w), to_ptr(norm_a_k_w),
                to_ptr(q_a_out), to_ptr(k_a_out),
                B, L_a, N, D_h, eps_a,
                to_ptr(packed_u), to_ptr(norm_u_q_w), to_ptr(norm_u_k_w),
                to_ptr(q_u_out), to_ptr(k_u_out), L_u, eps_u,
                to_stream(stream));
        },
        py::arg("packed_a"), py::arg("norm_a_q_w"), py::arg("norm_a_k_w"),
        py::arg("q_a_out"), py::arg("k_a_out"),
        py::arg("B"), py::arg("L_a"), py::arg("N"), py::arg("D_h"),
        py::arg("eps_a"),
        py::arg("packed_u"), py::arg("norm_u_q_w"), py::arg("norm_u_k_w"),
        py::arg("q_u_out"), py::arg("k_u_out"),
        py::arg("L_u"), py::arg("eps_u"), py::arg("stream") = 0);

    m.def("qkv_split_norm2_cat_bf16",
        [](uintptr_t packed_a, uintptr_t norm_a_q_w, uintptr_t norm_a_k_w,
           uintptr_t packed_u, uintptr_t norm_u_q_w, uintptr_t norm_u_k_w,
           uintptr_t q_cat_out, uintptr_t k_cat_out, uintptr_t v_cat_out,
           int B, int total_L, int L_v, int L_a, int L_u,
           int N, int D_h, float eps_a, float eps_u, uintptr_t stream) {
            flash_rt::quantize::qkv_split_norm2_cat_bf16(
                to_ptr(packed_a), to_ptr(norm_a_q_w), to_ptr(norm_a_k_w),
                to_ptr(packed_u), to_ptr(norm_u_q_w), to_ptr(norm_u_k_w),
                to_ptr(q_cat_out), to_ptr(k_cat_out), to_ptr(v_cat_out),
                B, total_L, L_v, L_a, L_u, N, D_h, eps_a, eps_u,
                to_stream(stream));
        },
        py::arg("packed_a"), py::arg("norm_a_q_w"), py::arg("norm_a_k_w"),
        py::arg("packed_u"), py::arg("norm_u_q_w"), py::arg("norm_u_k_w"),
        py::arg("q_cat_out"), py::arg("k_cat_out"), py::arg("v_cat_out"),
        py::arg("B"), py::arg("total_L"), py::arg("L_v"),
        py::arg("L_a"), py::arg("L_u"), py::arg("N"), py::arg("D_h"),
        py::arg("eps_a"), py::arg("eps_u"), py::arg("stream") = 0);

    m.def("qkv_split_joint3_cat_bf16",
        [](uintptr_t packed_v, uintptr_t qkv_v_bias,
           uintptr_t norm_v_q_w, uintptr_t norm_v_k_w,
           uintptr_t freqs_re, uintptr_t freqs_im,
           uintptr_t packed_a, uintptr_t norm_a_q_w, uintptr_t norm_a_k_w,
           uintptr_t packed_u, uintptr_t norm_u_q_w, uintptr_t norm_u_k_w,
           uintptr_t q_cat_out, uintptr_t k_cat_out, uintptr_t v_cat_out,
           int B, int total_L, int L_v, int L_a, int L_u,
           int N, int D_h, int seq_len,
           float eps_v, float eps_a, float eps_u, uintptr_t stream) {
            flash_rt::quantize::qkv_split_joint3_cat_bf16(
                to_ptr(packed_v), to_ptr(qkv_v_bias),
                to_ptr(norm_v_q_w), to_ptr(norm_v_k_w),
                reinterpret_cast<const float*>(freqs_re),
                reinterpret_cast<const float*>(freqs_im),
                to_ptr(packed_a), to_ptr(norm_a_q_w), to_ptr(norm_a_k_w),
                to_ptr(packed_u), to_ptr(norm_u_q_w), to_ptr(norm_u_k_w),
                to_ptr(q_cat_out), to_ptr(k_cat_out), to_ptr(v_cat_out),
                B, total_L, L_v, L_a, L_u, N, D_h, seq_len,
                eps_v, eps_a, eps_u, to_stream(stream));
        },
        py::arg("packed_v"), py::arg("qkv_v_bias"),
        py::arg("norm_v_q_w"), py::arg("norm_v_k_w"),
        py::arg("freqs_re"), py::arg("freqs_im"),
        py::arg("packed_a"), py::arg("norm_a_q_w"), py::arg("norm_a_k_w"),
        py::arg("packed_u"), py::arg("norm_u_q_w"), py::arg("norm_u_k_w"),
        py::arg("q_cat_out"), py::arg("k_cat_out"), py::arg("v_cat_out"),
        py::arg("B"), py::arg("total_L"), py::arg("L_v"),
        py::arg("L_a"), py::arg("L_u"), py::arg("N"), py::arg("D_h"),
        py::arg("seq_len"), py::arg("eps_v"), py::arg("eps_a"),
        py::arg("eps_u"), py::arg("stream") = 0);

    m.def("concat3_qkv_bf16_fast",
        [](uintptr_t q0, uintptr_t q1, uintptr_t q2,
           uintptr_t k0, uintptr_t k1, uintptr_t k2,
           uintptr_t v0, uintptr_t v1, uintptr_t v2,
           uintptr_t q_out, uintptr_t k_out, uintptr_t v_out,
           int B, int L0, int L1, int L2, int H, int D,
           long long q0s0, long long q0s1,
           long long q1s0, long long q1s1,
           long long q2s0, long long q2s1,
           long long k0s0, long long k0s1,
           long long k1s0, long long k1s1,
           long long k2s0, long long k2s1,
           long long v0s0, long long v0s1,
           long long v1s0, long long v1s1,
           long long v2s0, long long v2s1,
           uintptr_t stream) {
            concat3_qkv_bf16_fast(
                typed_ptr<__nv_bfloat16>(q0), typed_ptr<__nv_bfloat16>(q1),
                typed_ptr<__nv_bfloat16>(q2), typed_ptr<__nv_bfloat16>(k0),
                typed_ptr<__nv_bfloat16>(k1), typed_ptr<__nv_bfloat16>(k2),
                typed_ptr<__nv_bfloat16>(v0), typed_ptr<__nv_bfloat16>(v1),
                typed_ptr<__nv_bfloat16>(v2), typed_ptr<__nv_bfloat16>(q_out),
                typed_ptr<__nv_bfloat16>(k_out), typed_ptr<__nv_bfloat16>(v_out),
                B, L0, L1, L2, H, D,
                q0s0, q0s1, q1s0, q1s1, q2s0, q2s1,
                k0s0, k0s1, k1s0, k1s1, k2s0, k2s1,
                v0s0, v0s1, v1s0, v1s1, v2s0, v2s1,
                to_stream(stream));
        },
        py::arg("q0"), py::arg("q1"), py::arg("q2"),
        py::arg("k0"), py::arg("k1"), py::arg("k2"),
        py::arg("v0"), py::arg("v1"), py::arg("v2"),
        py::arg("q_out"), py::arg("k_out"), py::arg("v_out"),
        py::arg("B"), py::arg("L0"), py::arg("L1"), py::arg("L2"),
        py::arg("H"), py::arg("D"),
        py::arg("q0s0"), py::arg("q0s1"), py::arg("q1s0"), py::arg("q1s1"),
        py::arg("q2s0"), py::arg("q2s1"), py::arg("k0s0"), py::arg("k0s1"),
        py::arg("k1s0"), py::arg("k1s1"), py::arg("k2s0"), py::arg("k2s1"),
        py::arg("v0s0"), py::arg("v0s1"), py::arg("v1s0"), py::arg("v1s1"),
        py::arg("v2s0"), py::arg("v2s1"), py::arg("stream") = 0);

    m.def("concat3_qkv_bf16",
        [](uintptr_t q0, uintptr_t q1, uintptr_t q2,
           uintptr_t k0, uintptr_t k1, uintptr_t k2,
           uintptr_t v0, uintptr_t v1, uintptr_t v2,
           uintptr_t q_out, uintptr_t k_out, uintptr_t v_out,
           int B, int L0, int L1, int L2, int H, int D,
           long long q0s0, long long q0s1, long long q0s2,
           long long q1s0, long long q1s1, long long q1s2,
           long long q2s0, long long q2s1, long long q2s2,
           long long k0s0, long long k0s1, long long k0s2,
           long long k1s0, long long k1s1, long long k1s2,
           long long k2s0, long long k2s1, long long k2s2,
           long long v0s0, long long v0s1, long long v0s2,
           long long v1s0, long long v1s1, long long v1s2,
           long long v2s0, long long v2s1, long long v2s2,
           uintptr_t stream) {
            concat3_qkv_bf16(
                typed_ptr<__nv_bfloat16>(q0), typed_ptr<__nv_bfloat16>(q1),
                typed_ptr<__nv_bfloat16>(q2), typed_ptr<__nv_bfloat16>(k0),
                typed_ptr<__nv_bfloat16>(k1), typed_ptr<__nv_bfloat16>(k2),
                typed_ptr<__nv_bfloat16>(v0), typed_ptr<__nv_bfloat16>(v1),
                typed_ptr<__nv_bfloat16>(v2), typed_ptr<__nv_bfloat16>(q_out),
                typed_ptr<__nv_bfloat16>(k_out), typed_ptr<__nv_bfloat16>(v_out),
                B, L0, L1, L2, H, D,
                q0s0, q0s1, q0s2, q1s0, q1s1, q1s2,
                q2s0, q2s1, q2s2, k0s0, k0s1, k0s2,
                k1s0, k1s1, k1s2, k2s0, k2s1, k2s2,
                v0s0, v0s1, v0s2, v1s0, v1s1, v1s2,
                v2s0, v2s1, v2s2, to_stream(stream));
        });

    m.def("quant_per_warp_int8_bf16_d128",
        [](uintptr_t x, uintptr_t out, uintptr_t scale,
           int B, int L, int H, uintptr_t stream) {
            quant_per_warp_int8_bf16_d128(
                typed_ptr<__nv_bfloat16>(x), reinterpret_cast<int8_t*>(out),
                reinterpret_cast<float*>(scale), B, L, H, to_stream(stream));
        },
        py::arg("x"), py::arg("out"), py::arg("scale"),
        py::arg("B"), py::arg("L"), py::arg("H"), py::arg("stream") = 0);

#if defined(ENABLE_MOTUS_SAGE2_RAW) && defined(ENABLE_SAGE2_F8_RAW)
    m.def("sage2_qk_int8_sv_f8_bf16_nhd_d128",
        [](uintptr_t q_int8, uintptr_t k_int8, uintptr_t v_fp8,
           uintptr_t out_bf16, uintptr_t q_scale, uintptr_t k_scale,
           uintptr_t v_scale, int B, int Lq, int Lk, int H,
           float softmax_scale, uintptr_t stream) {
            return flash_rt::attention::sage2::qk_int8_sv_f8_bf16_nhd_d128(
                to_ptr(q_int8), to_ptr(k_int8), to_ptr(v_fp8),
                to_ptr(out_bf16), to_ptr(q_scale), to_ptr(k_scale),
                to_ptr(v_scale), B, Lq, Lk, H, softmax_scale,
                to_stream(stream));
        },
        py::arg("q_int8"), py::arg("k_int8"), py::arg("v_fp8"),
        py::arg("out_bf16"), py::arg("q_scale"), py::arg("k_scale"),
        py::arg("v_scale"), py::arg("B"), py::arg("Lq"),
        py::arg("Lk"), py::arg("H"), py::arg("softmax_scale"),
        py::arg("stream") = 0);
#endif

#ifdef ENABLE_MOTUS_SAGE2_RAW
    m.def("sage2_qk_int8_sv_f16_bf16_nhd_d128",
        [](uintptr_t q_int8, uintptr_t k_int8, uintptr_t v_half,
           uintptr_t out_bf16, uintptr_t q_scale, uintptr_t k_scale,
           int B, int Lq, int Lk, int H, float softmax_scale,
           uintptr_t stream) {
            return flash_rt::attention::sage2::qk_int8_sv_f16_bf16_nhd_d128(
                to_ptr(q_int8), to_ptr(k_int8), to_ptr(v_half),
                to_ptr(out_bf16), to_ptr(q_scale), to_ptr(k_scale),
                B, Lq, Lk, H, softmax_scale, to_stream(stream));
        },
        py::arg("q_int8"), py::arg("k_int8"), py::arg("v_half"),
        py::arg("out_bf16"), py::arg("q_scale"), py::arg("k_scale"),
        py::arg("B"), py::arg("Lq"), py::arg("Lk"), py::arg("H"),
        py::arg("softmax_scale"), py::arg("stream") = 0);

    m.def("sage2_qk_int8_sv_f16_bf16_gqa_nhd_d256",
        [](uintptr_t q_int8, uintptr_t k_int8, uintptr_t v_half,
           uintptr_t out_bf16, uintptr_t q_scale, uintptr_t k_scale,
           int B, int Lq, int Lk, int Hq, int Hkv, float softmax_scale,
           uintptr_t stream) {
            return flash_rt::attention::sage2::qk_int8_sv_f16_bf16_gqa_nhd_d256(
                to_ptr(q_int8), to_ptr(k_int8), to_ptr(v_half),
                to_ptr(out_bf16), to_ptr(q_scale), to_ptr(k_scale),
                B, Lq, Lk, Hq, Hkv, softmax_scale, to_stream(stream));
        },
        py::arg("q_int8"), py::arg("k_int8"), py::arg("v_half"),
        py::arg("out_bf16"), py::arg("q_scale"), py::arg("k_scale"),
        py::arg("B"), py::arg("Lq"), py::arg("Lk"),
        py::arg("Hq"), py::arg("Hkv"), py::arg("softmax_scale"),
        py::arg("stream") = 0);
#endif

#if defined(ENABLE_MOTUS_SAGE2_RAW) && defined(ENABLE_SAGE2_F8_RAW)
    m.def("sage2_qk_int8_sv_f8_bf16_gqa_nhd_d256",
        [](uintptr_t q_int8, uintptr_t k_int8, uintptr_t v_fp8,
           uintptr_t out_bf16, uintptr_t q_scale, uintptr_t k_scale,
           uintptr_t v_scale, int B, int Lq, int Lk, int Hq, int Hkv,
           float softmax_scale, uintptr_t stream) {
            return flash_rt::attention::sage2::qk_int8_sv_f8_bf16_gqa_nhd_d256(
                to_ptr(q_int8), to_ptr(k_int8), to_ptr(v_fp8),
                to_ptr(out_bf16), to_ptr(q_scale), to_ptr(k_scale),
                to_ptr(v_scale), B, Lq, Lk, Hq, Hkv, softmax_scale,
                to_stream(stream));
        },
        py::arg("q_int8"), py::arg("k_int8"), py::arg("v_fp8"),
        py::arg("out_bf16"), py::arg("q_scale"), py::arg("k_scale"),
        py::arg("v_scale"), py::arg("B"), py::arg("Lq"),
        py::arg("Lk"), py::arg("Hq"), py::arg("Hkv"),
        py::arg("softmax_scale"), py::arg("stream") = 0);
#endif

#ifdef ENABLE_QWEN3_FP8_PREFILL_ATTN
    // Additive fp8-QK / fp16-PV causal GQA attention (qwen3 prefill).
    m.def("sage2_qk_f8_sv_f16_bf16_gqa_nhd_d128_causal",
        [](uintptr_t q_fp8, uintptr_t k_fp8, uintptr_t v_fp16,
           uintptr_t out_bf16, uintptr_t q_scale, uintptr_t k_scale,
           int B, int Lq, int Lk, int Hq, int Hkv,
           float softmax_scale, bool per_token, uintptr_t stream) {
            return flash_rt::attention::sage2::qk_f8_sv_f16_bf16_gqa_nhd_d128_causal(
                to_ptr(q_fp8), to_ptr(k_fp8), to_ptr(v_fp16),
                to_ptr(out_bf16), to_ptr(q_scale), to_ptr(k_scale),
                B, Lq, Lk, Hq, Hkv, softmax_scale, per_token, to_stream(stream));
        },
        py::arg("q_fp8"), py::arg("k_fp8"), py::arg("v_fp16"),
        py::arg("out_bf16"), py::arg("q_scale"), py::arg("k_scale"),
        py::arg("B"), py::arg("Lq"), py::arg("Lk"),
        py::arg("Hq"), py::arg("Hkv"),
        py::arg("softmax_scale"), py::arg("per_token") = false,
        py::arg("stream") = 0);

    // All-fp8 causal GQA attention (raw e4m3 Q/K/V, bf16 out). Returns
    // non-zero when the shape is unsupported (caller falls back to FA2).
    m.def("fmha_fp8_causal_gqa_nhd_d128",
        [](uintptr_t q_fp8, uintptr_t k_fp8, uintptr_t v_fp8,
           uintptr_t out_bf16, int Lq, int Lk, int Hq, int Hkv,
           float softmax_scale, uintptr_t stream) {
            return flash_rt::attention::fmha_fp8_causal_gqa_nhd_d128(
                to_ptr(q_fp8), to_ptr(k_fp8), to_ptr(v_fp8),
                to_ptr(out_bf16), Lq, Lk, Hq, Hkv,
                softmax_scale, to_stream(stream));
        },
        py::arg("q_fp8"), py::arg("k_fp8"), py::arg("v_fp8"),
        py::arg("out_bf16"), py::arg("Lq"), py::arg("Lk"),
        py::arg("Hq"), py::arg("Hkv"),
        py::arg("softmax_scale"), py::arg("stream") = 0);

    // fp4-out variant: O emitted as NVFP4 packed + swizzled SF (the o_proj
    // A-operand), skipping the bf16 O round-trip + quantize launch.
    m.def("fmha_fp8_causal_gqa_nhd_d128_fp4out",
        [](uintptr_t q_fp8, uintptr_t k_fp8, uintptr_t v_fp8,
           uintptr_t out_fp4, uintptr_t out_sf,
           int Lq, int Lk, int Hq, int Hkv,
           float softmax_scale, uintptr_t stream) {
            return flash_rt::attention::fmha_fp8_causal_gqa_nhd_d128_fp4out(
                to_ptr(q_fp8), to_ptr(k_fp8), to_ptr(v_fp8),
                to_ptr(out_fp4), to_ptr(out_sf), Lq, Lk, Hq, Hkv,
                softmax_scale, to_stream(stream));
        },
        py::arg("q_fp8"), py::arg("k_fp8"), py::arg("v_fp8"),
        py::arg("out_fp4"), py::arg("out_sf"),
        py::arg("Lq"), py::arg("Lk"), py::arg("Hq"), py::arg("Hkv"),
        py::arg("softmax_scale"), py::arg("stream") = 0);
#endif

#ifdef FLASHRT_HAVE_MOLMOACT2
    // MolmoAct2 text prefill: the 64x64 FP8 causal GQA tile and its
    // two-producer-warp sibling. Implemented in the shared SM120 FP8 prefill
    // object (FLASHRT_ENABLE_QWEN3_FP8_PREFILL, which the MolmoAct2 gate
    // enables).
#if defined(ENABLE_QWEN3_FP8_PREFILL_ATTN)
    m.def("fmha_fp8_causal_gqa_q64_nhd_d128_fp4out_wsp",
        [](uintptr_t q_fp8, uintptr_t k_fp8, uintptr_t v_fp8,
           uintptr_t out_fp4, uintptr_t out_sf,
           int Lq, int Lk, int Hq, int Hkv,
           float softmax_scale, uintptr_t stream) {
            return flash_rt::attention::fmha_fp8_causal_gqa_q64_nhd_d128_fp4out_wsp(
                to_ptr(q_fp8), to_ptr(k_fp8), to_ptr(v_fp8),
                to_ptr(out_fp4), to_ptr(out_sf), Lq, Lk, Hq, Hkv,
                softmax_scale, to_stream(stream));
        },
        py::arg("q_fp8"), py::arg("k_fp8"), py::arg("v_fp8"),
        py::arg("out_fp4"), py::arg("out_sf"),
        py::arg("Lq"), py::arg("Lk"), py::arg("Hq"), py::arg("Hkv"),
        py::arg("softmax_scale"), py::arg("stream") = 0);
    m.def("fmha_fp8_causal_gqa_q64_nhd_d128_fp4out",
        [](uintptr_t q_fp8, uintptr_t k_fp8, uintptr_t v_fp8,
           uintptr_t out_fp4, uintptr_t out_sf,
           int Lq, int Lk, int Hq, int Hkv,
           float softmax_scale, uintptr_t stream) {
            return flash_rt::attention::fmha_fp8_causal_gqa_q64_nhd_d128_fp4out(
                to_ptr(q_fp8), to_ptr(k_fp8), to_ptr(v_fp8),
                to_ptr(out_fp4), to_ptr(out_sf), Lq, Lk, Hq, Hkv,
                softmax_scale, to_stream(stream));
        },
        py::arg("q_fp8"), py::arg("k_fp8"), py::arg("v_fp8"),
        py::arg("out_fp4"), py::arg("out_sf"),
        py::arg("Lq"), py::arg("Lk"), py::arg("Hq"), py::arg("Hkv"),
        py::arg("softmax_scale"), py::arg("stream") = 0);
#endif  // ENABLE_QWEN3_FP8_PREFILL_ATTN

    // MolmoAct2 vision-tower BF16 attention (head_dim 72, 16 heads,
    // non-causal). Returns non-zero for an unsupported shape.
    m.def("molmo_vit_attn_bf16",
        [](uintptr_t q, uintptr_t k, uintptr_t v, uintptr_t out,
           int batch, int seqlen, int heads, int head_dim,
           int qkv_row_stride, int out_row_stride,
           float softmax_scale, uintptr_t stream) {
            return flash_rt::attention::molmo_vit_attn_bf16(
                to_ptr(q), to_ptr(k), to_ptr(v), to_ptr(out),
                batch, seqlen, heads, head_dim,
                qkv_row_stride, out_row_stride, softmax_scale,
                to_stream(stream));
        },
        py::arg("q"), py::arg("k"), py::arg("v"), py::arg("out"),
        py::arg("batch"), py::arg("seqlen"), py::arg("heads"),
        py::arg("head_dim"), py::arg("qkv_row_stride"),
        py::arg("out_row_stride"), py::arg("softmax_scale"),
        py::arg("stream") = 0);

    m.def("molmo_vit_attn_bf16_fp8out",
        [](uintptr_t q, uintptr_t k, uintptr_t v, uintptr_t out_fp8,
           uintptr_t out_scale, int batch, int seqlen, int heads,
           int head_dim, int qkv_row_stride, int out_row_stride,
           float softmax_scale, uintptr_t stream) {
            return flash_rt::attention::molmo_vit_attn_bf16_fp8out(
                to_ptr(q), to_ptr(k), to_ptr(v), to_ptr(out_fp8),
                reinterpret_cast<const float*>(out_scale),
                batch, seqlen, heads, head_dim,
                qkv_row_stride, out_row_stride, softmax_scale,
                to_stream(stream));
        },
        py::arg("q"), py::arg("k"), py::arg("v"), py::arg("out_fp8"),
        py::arg("out_scale"), py::arg("batch"), py::arg("seqlen"),
        py::arg("heads"), py::arg("head_dim"), py::arg("qkv_row_stride"),
        py::arg("out_row_stride"), py::arg("softmax_scale"),
        py::arg("stream") = 0);

    m.def("molmo_vit_attn_f16pv",
        [](uintptr_t q, uintptr_t k, uintptr_t v, uintptr_t out,
           int batch, int seqlen, int heads, int head_dim,
           int qkv_row_stride, int out_row_stride,
           float softmax_scale, uintptr_t stream) {
            return flash_rt::attention::molmo_vit_attn_f16pv(
                to_ptr(q), to_ptr(k), to_ptr(v), to_ptr(out),
                batch, seqlen, heads, head_dim,
                qkv_row_stride, out_row_stride, softmax_scale,
                to_stream(stream));
        },
        py::arg("q"), py::arg("k"), py::arg("v"), py::arg("out"),
        py::arg("batch"), py::arg("seqlen"), py::arg("heads"),
        py::arg("head_dim"), py::arg("qkv_row_stride"),
        py::arg("out_row_stride"), py::arg("softmax_scale"),
        py::arg("stream") = 0);

    m.def("molmo_vit_attn_bf16_persist",
        [](uintptr_t q, uintptr_t k, uintptr_t v, uintptr_t out,
           int batch, int seqlen, int heads, int head_dim,
           int qkv_row_stride, int out_row_stride,
           float softmax_scale, int blocks, uintptr_t stream) {
            return flash_rt::attention::molmo_vit_attn_bf16_persist(
                to_ptr(q), to_ptr(k), to_ptr(v), to_ptr(out),
                batch, seqlen, heads, head_dim,
                qkv_row_stride, out_row_stride, softmax_scale, blocks,
                to_stream(stream));
        },
        py::arg("q"), py::arg("k"), py::arg("v"), py::arg("out"),
        py::arg("batch"), py::arg("seqlen"), py::arg("heads"),
        py::arg("head_dim"), py::arg("qkv_row_stride"),
        py::arg("out_row_stride"), py::arg("softmax_scale"),
        py::arg("blocks") = 72, py::arg("stream") = 0);
#endif

#if defined(ENABLE_QWEN3_FP8_PREFILL_ATTN) && defined(FLASHRT_HAVE_VLA_JEPA)
    // Target-validated 16/8 64-row fp4-out tile (4 warps x 16 rows, two CTAs
    // per SM). New VLA-only symbol; upstream q64 entries unchanged.
    m.def("fmha_fp8_causal_gqa_q64_fp4out_vla",
        [](uintptr_t q_fp8, uintptr_t k_fp8, uintptr_t v_fp8,
           uintptr_t out_fp4, uintptr_t out_sf,
           int Lq, int Lk, int Hq, int Hkv,
           float softmax_scale, uintptr_t stream) {
            return flash_rt::attention::
                fmha_fp8_causal_gqa_q64_fp4out_vla(
                    to_ptr(q_fp8), to_ptr(k_fp8), to_ptr(v_fp8),
                    to_ptr(out_fp4), to_ptr(out_sf), Lq, Lk, Hq, Hkv,
                    softmax_scale, to_stream(stream));
        },
        py::arg("q_fp8"), py::arg("k_fp8"), py::arg("v_fp8"),
        py::arg("out_fp4"), py::arg("out_sf"),
        py::arg("Lq"), py::arg("Lk"), py::arg("Hq"), py::arg("Hkv"),
        py::arg("softmax_scale"), py::arg("stream") = 0);

    // VLA-JEPA (16 Q / 8 KV) 64x64 tiles. New symbols only; the MolmoAct2
    // 32/8 q64 entries are untouched.
    m.def("fmha_fp8_causal_gqa_q64_nhd_d128_16_8",
        [](uintptr_t q_fp8, uintptr_t k_fp8, uintptr_t v_fp8,
           uintptr_t out_bf16,
           int Lq, int Lk, int Hq, int Hkv,
           float softmax_scale, uintptr_t stream) {
            return flash_rt::attention::
                fmha_fp8_causal_gqa_q64_nhd_d128_16_8(
                    to_ptr(q_fp8), to_ptr(k_fp8), to_ptr(v_fp8),
                    to_ptr(out_bf16), Lq, Lk, Hq, Hkv,
                    softmax_scale, to_stream(stream));
        },
        py::arg("q_fp8"), py::arg("k_fp8"), py::arg("v_fp8"),
        py::arg("out_bf16"),
        py::arg("Lq"), py::arg("Lk"), py::arg("Hq"), py::arg("Hkv"),
        py::arg("softmax_scale"), py::arg("stream") = 0);
    m.def("fmha_fp8_causal_gqa_q64_nhd_d128_fp4out_16_8",
        [](uintptr_t q_fp8, uintptr_t k_fp8, uintptr_t v_fp8,
           uintptr_t out_fp4, uintptr_t out_sf,
           int Lq, int Lk, int Hq, int Hkv,
           float softmax_scale, uintptr_t stream) {
            return flash_rt::attention::
                fmha_fp8_causal_gqa_q64_nhd_d128_fp4out_16_8(
                    to_ptr(q_fp8), to_ptr(k_fp8), to_ptr(v_fp8),
                    to_ptr(out_fp4), to_ptr(out_sf), Lq, Lk, Hq, Hkv,
                    softmax_scale, to_stream(stream));
        },
        py::arg("q_fp8"), py::arg("k_fp8"), py::arg("v_fp8"),
        py::arg("out_fp4"), py::arg("out_sf"),
        py::arg("Lq"), py::arg("Lk"), py::arg("Hq"), py::arg("Hkv"),
        py::arg("softmax_scale"), py::arg("stream") = 0);
#endif

    m.def("quant_per_block_int8_bf16_d128",
        [](uintptr_t x, uintptr_t out, uintptr_t scale,
           int B, int L, int H, uintptr_t stream) {
            quant_per_block_int8_bf16_d128(
                typed_ptr<__nv_bfloat16>(x), reinterpret_cast<int8_t*>(out),
                reinterpret_cast<float*>(scale), B, L, H, to_stream(stream));
        },
        py::arg("x"), py::arg("out"), py::arg("scale"),
        py::arg("B"), py::arg("L"), py::arg("H"), py::arg("stream") = 0);

    m.def("quant_per_warp_fp8_bf16_d128",
        [](uintptr_t x, uintptr_t out, uintptr_t scale,
           int B, int L, int Lpad, int H, uintptr_t stream) {
            quant_per_warp_fp8_bf16_d128(
                typed_ptr<__nv_bfloat16>(x), reinterpret_cast<void*>(out),
                reinterpret_cast<float*>(scale), B, L, Lpad, H, to_stream(stream));
        },
        py::arg("x"), py::arg("out"), py::arg("scale"),
        py::arg("B"), py::arg("L"), py::arg("Lpad"), py::arg("H"),
        py::arg("stream") = 0);

    m.def("quant_per_block64_fp8_bf16_d128",
        [](uintptr_t x, uintptr_t out, uintptr_t scale,
           int B, int L, int Lpad, int H, uintptr_t stream) {
            quant_per_block64_fp8_bf16_d128(
                typed_ptr<__nv_bfloat16>(x), reinterpret_cast<void*>(out),
                reinterpret_cast<float*>(scale), B, L, Lpad, H, to_stream(stream));
        },
        py::arg("x"), py::arg("out"), py::arg("scale"),
        py::arg("B"), py::arg("L"), py::arg("Lpad"), py::arg("H"),
        py::arg("stream") = 0);

    m.def("quant_per_token_fp8_bf16_d128",
        [](uintptr_t x, uintptr_t out, uintptr_t scale,
           int B, int L, int H, uintptr_t stream) {
            quant_per_token_fp8_bf16_d128(
                typed_ptr<__nv_bfloat16>(x), reinterpret_cast<void*>(out),
                reinterpret_cast<float*>(scale), B, L, H, to_stream(stream));
        },
        py::arg("x"), py::arg("out"), py::arg("scale"),
        py::arg("B"), py::arg("L"), py::arg("H"), py::arg("stream") = 0);

    m.def("concat3_v_transpose_pad_permute_bf16_d128",
        [](uintptr_t v0, uintptr_t v1, uintptr_t v2, uintptr_t v_tpp_out,
           int B, int L0, int L1, int L2, int H,
           long long v0s0, long long v0s1,
           long long v1s0, long long v1s1,
           long long v2s0, long long v2s1,
           uintptr_t stream) {
            concat3_v_transpose_pad_permute_bf16_d128(
                typed_ptr<__nv_bfloat16>(v0), typed_ptr<__nv_bfloat16>(v1),
                typed_ptr<__nv_bfloat16>(v2), typed_ptr<__nv_bfloat16>(v_tpp_out),
                B, L0, L1, L2, H,
                v0s0, v0s1, v1s0, v1s1, v2s0, v2s1,
                to_stream(stream));
        },
        py::arg("v0"), py::arg("v1"), py::arg("v2"), py::arg("v_tpp_out"),
        py::arg("B"), py::arg("L0"), py::arg("L1"), py::arg("L2"),
        py::arg("H"), py::arg("v0s0"), py::arg("v0s1"),
        py::arg("v1s0"), py::arg("v1s1"),
        py::arg("v2s0"), py::arg("v2s1"), py::arg("stream") = 0);

    m.def("v_tpp_bf16_quant_fp8_d128",
        [](uintptr_t v_tpp, uintptr_t v_fp8, uintptr_t v_scale,
           int B, int L, int H, uintptr_t stream) {
            v_tpp_bf16_quant_fp8_d128(
                typed_ptr<__nv_bfloat16>(v_tpp),
                reinterpret_cast<int8_t*>(v_fp8),
                reinterpret_cast<float*>(v_scale),
                B, L, H, to_stream(stream));
        },
        py::arg("v_tpp"), py::arg("v_fp8"), py::arg("v_scale"),
        py::arg("B"), py::arg("L"), py::arg("H"), py::arg("stream") = 0);

    m.def("concat3_qk_int8_v_fp16_d128",
        [](uintptr_t q0, uintptr_t q1, uintptr_t q2,
           uintptr_t k0, uintptr_t k1, uintptr_t k2,
           uintptr_t v0, uintptr_t v1, uintptr_t v2,
           uintptr_t q_out, uintptr_t k_out, uintptr_t v_fp16_out,
           uintptr_t q_scale, uintptr_t k_scale,
           int B, int L0, int L1, int L2, int H,
           long long q0s0, long long q0s1,
           long long q1s0, long long q1s1,
           long long q2s0, long long q2s1,
           long long k0s0, long long k0s1,
           long long k1s0, long long k1s1,
           long long k2s0, long long k2s1,
           long long v0s0, long long v0s1,
           long long v1s0, long long v1s1,
           long long v2s0, long long v2s1,
           uintptr_t stream) {
            concat3_qk_int8_v_fp16_d128(
                typed_ptr<__nv_bfloat16>(q0), typed_ptr<__nv_bfloat16>(q1),
                typed_ptr<__nv_bfloat16>(q2), typed_ptr<__nv_bfloat16>(k0),
                typed_ptr<__nv_bfloat16>(k1), typed_ptr<__nv_bfloat16>(k2),
                typed_ptr<__nv_bfloat16>(v0), typed_ptr<__nv_bfloat16>(v1),
                typed_ptr<__nv_bfloat16>(v2),
                reinterpret_cast<int8_t*>(q_out), reinterpret_cast<int8_t*>(k_out),
                reinterpret_cast<__half*>(v_fp16_out),
                reinterpret_cast<float*>(q_scale),
                reinterpret_cast<float*>(k_scale),
                B, L0, L1, L2, H,
                q0s0, q0s1, q1s0, q1s1, q2s0, q2s1,
                k0s0, k0s1, k1s0, k1s1, k2s0, k2s1,
                v0s0, v0s1, v1s0, v1s1, v2s0, v2s1,
                to_stream(stream));
        });

    m.def("concat3_qk_int8_v_fp8_d128",
        [](uintptr_t q0, uintptr_t q1, uintptr_t q2,
           uintptr_t k0, uintptr_t k1, uintptr_t k2,
           uintptr_t v0, uintptr_t v1, uintptr_t v2,
           uintptr_t q_out, uintptr_t k_out, uintptr_t v_fp8_out,
           uintptr_t q_scale, uintptr_t k_scale, uintptr_t v_scale,
           int B, int L0, int L1, int L2, int H,
           long long q0s0, long long q0s1,
           long long q1s0, long long q1s1,
           long long q2s0, long long q2s1,
           long long k0s0, long long k0s1,
           long long k1s0, long long k1s1,
           long long k2s0, long long k2s1,
           long long v0s0, long long v0s1,
           long long v1s0, long long v1s1,
           long long v2s0, long long v2s1,
           uintptr_t stream) {
            concat3_qk_int8_v_fp8_d128(
                typed_ptr<__nv_bfloat16>(q0), typed_ptr<__nv_bfloat16>(q1),
                typed_ptr<__nv_bfloat16>(q2), typed_ptr<__nv_bfloat16>(k0),
                typed_ptr<__nv_bfloat16>(k1), typed_ptr<__nv_bfloat16>(k2),
                typed_ptr<__nv_bfloat16>(v0), typed_ptr<__nv_bfloat16>(v1),
                typed_ptr<__nv_bfloat16>(v2),
                reinterpret_cast<int8_t*>(q_out),
                reinterpret_cast<int8_t*>(k_out),
                reinterpret_cast<int8_t*>(v_fp8_out),
                reinterpret_cast<float*>(q_scale),
                reinterpret_cast<float*>(k_scale),
                reinterpret_cast<float*>(v_scale),
                B, L0, L1, L2, H,
                q0s0, q0s1, q1s0, q1s1, q2s0, q2s1,
                k0s0, k0s1, k1s0, k1s1, k2s0, k2s1,
                v0s0, v0s1, v1s0, v1s1, v2s0, v2s1,
                to_stream(stream));
        },
        py::arg("q0"), py::arg("q1"), py::arg("q2"),
        py::arg("k0"), py::arg("k1"), py::arg("k2"),
        py::arg("v0"), py::arg("v1"), py::arg("v2"),
        py::arg("q_out"), py::arg("k_out"), py::arg("v_fp8_out"),
        py::arg("q_scale"), py::arg("k_scale"), py::arg("v_scale"),
        py::arg("B"), py::arg("L0"), py::arg("L1"), py::arg("L2"),
        py::arg("H"),
        py::arg("q0s0"), py::arg("q0s1"), py::arg("q1s0"), py::arg("q1s1"),
        py::arg("q2s0"), py::arg("q2s1"), py::arg("k0s0"), py::arg("k0s1"),
        py::arg("k1s0"), py::arg("k1s1"), py::arg("k2s0"), py::arg("k2s1"),
        py::arg("v0s0"), py::arg("v0s1"), py::arg("v1s0"), py::arg("v1s1"),
        py::arg("v2s0"), py::arg("v2s1"), py::arg("stream") = 0);

    m.def("motus_joint_residual3_out_bf16",
        [](uintptr_t v_residual, uintptr_t v_x, uintptr_t v_bias,
           uintptr_t v_gate, uintptr_t v_out, int v_n, int v_dim,
           uintptr_t a_residual, uintptr_t a_x, uintptr_t a_bias,
           uintptr_t a_gate, uintptr_t a_out, int a_n, int a_dim,
           uintptr_t u_residual, uintptr_t u_x, uintptr_t u_out,
           int u_n, int u_dim, uintptr_t stream) {
            motus_joint_residual3_out_bf16(
                typed_ptr<__nv_bfloat16>(v_residual),
                typed_ptr<__nv_bfloat16>(v_x),
                typed_ptr<__nv_bfloat16>(v_bias),
                typed_ptr<__nv_bfloat16>(v_gate),
                typed_ptr<__nv_bfloat16>(v_out), v_n, v_dim,
                typed_ptr<__nv_bfloat16>(a_residual),
                typed_ptr<__nv_bfloat16>(a_x),
                typed_ptr<__nv_bfloat16>(a_bias),
                typed_ptr<__nv_bfloat16>(a_gate),
                typed_ptr<__nv_bfloat16>(a_out), a_n, a_dim,
                typed_ptr<__nv_bfloat16>(u_residual),
                typed_ptr<__nv_bfloat16>(u_x),
                typed_ptr<__nv_bfloat16>(u_out), u_n, u_dim,
                to_stream(stream));
        });

    m.def("motus_joint_residual3_out_bf16_vgate_fp8",
        [](uintptr_t v_residual, uintptr_t v_x, uintptr_t v_bias,
           uintptr_t v_gate, uintptr_t v_gate_scale, uintptr_t v_out,
           int v_n, int v_dim,
           uintptr_t a_residual, uintptr_t a_x, uintptr_t a_bias,
           uintptr_t a_gate, uintptr_t a_out, int a_n, int a_dim,
           uintptr_t u_residual, uintptr_t u_x, uintptr_t u_out,
           int u_n, int u_dim, uintptr_t stream) {
            motus_joint_residual3_out_bf16_vgate_fp8(
                typed_ptr<__nv_bfloat16>(v_residual),
                typed_ptr<__nv_bfloat16>(v_x),
                typed_ptr<__nv_bfloat16>(v_bias),
                typed_ptr<__nv_fp8_e4m3>(v_gate),
                reinterpret_cast<const float*>(v_gate_scale),
                typed_ptr<__nv_bfloat16>(v_out), v_n, v_dim,
                typed_ptr<__nv_bfloat16>(a_residual),
                typed_ptr<__nv_bfloat16>(a_x),
                typed_ptr<__nv_bfloat16>(a_bias),
                typed_ptr<__nv_bfloat16>(a_gate),
                typed_ptr<__nv_bfloat16>(a_out), a_n, a_dim,
                typed_ptr<__nv_bfloat16>(u_residual),
                typed_ptr<__nv_bfloat16>(u_x),
                typed_ptr<__nv_bfloat16>(u_out), u_n, u_dim,
                to_stream(stream));
        });

    m.def("motus_joint_residual3_out_bf16_action_nobias",
        [](uintptr_t v_residual, uintptr_t v_x, uintptr_t v_bias,
           uintptr_t v_gate, uintptr_t v_out, int v_n, int v_dim,
           uintptr_t a_residual, uintptr_t a_x, uintptr_t a_gate,
           uintptr_t a_out, int a_n, int a_dim,
           uintptr_t u_residual, uintptr_t u_x, uintptr_t u_out,
           int u_n, int u_dim, uintptr_t stream) {
            motus_joint_residual3_out_bf16_action_nobias(
                typed_ptr<__nv_bfloat16>(v_residual),
                typed_ptr<__nv_bfloat16>(v_x),
                typed_ptr<__nv_bfloat16>(v_bias),
                typed_ptr<__nv_bfloat16>(v_gate),
                typed_ptr<__nv_bfloat16>(v_out), v_n, v_dim,
                typed_ptr<__nv_bfloat16>(a_residual),
                typed_ptr<__nv_bfloat16>(a_x),
                typed_ptr<__nv_bfloat16>(a_gate),
                typed_ptr<__nv_bfloat16>(a_out), a_n, a_dim,
                typed_ptr<__nv_bfloat16>(u_residual),
                typed_ptr<__nv_bfloat16>(u_x),
                typed_ptr<__nv_bfloat16>(u_out), u_n, u_dim,
                to_stream(stream));
        });

    m.def("motus_joint_residual3_out_bf16_g1d_action_nobias",
        [](uintptr_t v_residual, uintptr_t v_x, uintptr_t v_bias,
           uintptr_t v_gate_1d, uintptr_t v_out, int v_n, int v_dim,
           uintptr_t a_residual, uintptr_t a_x, uintptr_t a_gate_1d,
           uintptr_t a_out, int a_n, int a_dim,
           uintptr_t u_residual, uintptr_t u_x, uintptr_t u_out,
           int u_n, int u_dim, uintptr_t stream) {
            motus_joint_residual3_out_bf16_g1d_action_nobias(
                typed_ptr<__nv_bfloat16>(v_residual),
                typed_ptr<__nv_bfloat16>(v_x),
                typed_ptr<__nv_bfloat16>(v_bias),
                typed_ptr<__nv_bfloat16>(v_gate_1d),
                typed_ptr<__nv_bfloat16>(v_out), v_n, v_dim,
                typed_ptr<__nv_bfloat16>(a_residual),
                typed_ptr<__nv_bfloat16>(a_x),
                typed_ptr<__nv_bfloat16>(a_gate_1d),
                typed_ptr<__nv_bfloat16>(a_out), a_n, a_dim,
                typed_ptr<__nv_bfloat16>(u_residual),
                typed_ptr<__nv_bfloat16>(u_x),
                typed_ptr<__nv_bfloat16>(u_out), u_n, u_dim,
                to_stream(stream));
        });

    m.def("motus_joint_residual3_out_bf16_vgate_fp8_action_nobias",
        [](uintptr_t v_residual, uintptr_t v_x, uintptr_t v_bias,
           uintptr_t v_gate, uintptr_t v_gate_scale, uintptr_t v_out,
           int v_n, int v_dim,
           uintptr_t a_residual, uintptr_t a_x, uintptr_t a_gate,
           uintptr_t a_out, int a_n, int a_dim,
           uintptr_t u_residual, uintptr_t u_x, uintptr_t u_out,
           int u_n, int u_dim, uintptr_t stream) {
            motus_joint_residual3_out_bf16_vgate_fp8_action_nobias(
                typed_ptr<__nv_bfloat16>(v_residual),
                typed_ptr<__nv_bfloat16>(v_x),
                typed_ptr<__nv_bfloat16>(v_bias),
                typed_ptr<__nv_fp8_e4m3>(v_gate),
                reinterpret_cast<const float*>(v_gate_scale),
                typed_ptr<__nv_bfloat16>(v_out), v_n, v_dim,
                typed_ptr<__nv_bfloat16>(a_residual),
                typed_ptr<__nv_bfloat16>(a_x),
                typed_ptr<__nv_bfloat16>(a_gate),
                typed_ptr<__nv_bfloat16>(a_out), a_n, a_dim,
                typed_ptr<__nv_bfloat16>(u_residual),
                typed_ptr<__nv_bfloat16>(u_x),
                typed_ptr<__nv_bfloat16>(u_out), u_n, u_dim,
                to_stream(stream));
        });

    m.def("fp8_per_token_block128_dequantize_to_bf16",
        [](uintptr_t in_fp8, uintptr_t scale, uintptr_t out_bf16,
           int M, int K, uintptr_t stream) {
            flash_rt::quantize::fp8_per_token_block128_dequantize_to_bf16(
                to_ptr(in_fp8),
                reinterpret_cast<const float*>(scale),
                to_ptr(out_bf16),
                M, K, to_stream(stream));
        },
        py::arg("in_fp8"), py::arg("scale"), py::arg("out_bf16"),
        py::arg("M"), py::arg("K"), py::arg("stream") = 0);

    m.def("fp8_block128_gemm_descale_bf16out",
        [](uintptr_t A, uintptr_t B, uintptr_t D,
           int M, int N, int K,
           uintptr_t act_scale, uintptr_t w_scale,
           uintptr_t scratch_A, uintptr_t scratch_B,
           uintptr_t stream) {
            flash_rt::gemm::fp8_block128_gemm_descale_bf16out(
                to_ptr(A), to_ptr(B), to_ptr(D),
                M, N, K,
                reinterpret_cast<const float*>(act_scale),
                reinterpret_cast<const float*>(w_scale),
                to_ptr(scratch_A), to_ptr(scratch_B),
                to_stream(stream));
        },
        py::arg("A"), py::arg("B"), py::arg("D"),
        py::arg("M"), py::arg("N"), py::arg("K"),
        py::arg("act_block_scale"), py::arg("w_block_scale"),
        py::arg("scratch_A_bf16"), py::arg("scratch_B_bf16"),
        py::arg("stream") = 0);

#ifdef FLASHRT_HAVE_QWEN36_KERNELS
    // Phase 3.2 — causal_conv1d for Qwen3.6 linear-attention. SiLU
    // fused into the epilogue. Two variants for prefill / decode.
    m.def("causal_conv1d_qwen36_bf16",
        [](uintptr_t x, uintptr_t w, uintptr_t bias, uintptr_t out,
           int B, int S, int conv_dim, int k, bool apply_silu,
           uintptr_t stream) {
            flash_rt::kernels::causal_conv1d_qwen36_bf16(
                to_ptr(x), to_ptr(w),
                bias ? to_ptr(bias) : nullptr,
                to_ptr(out),
                B, S, conv_dim, k, apply_silu, to_stream(stream));
        },
        py::arg("x"), py::arg("w"), py::arg("bias"), py::arg("out"),
        py::arg("B"), py::arg("S"), py::arg("conv_dim"), py::arg("k"),
        py::arg("apply_silu") = true, py::arg("stream") = 0);

    m.def("causal_conv1d_qwen36_update_bf16",
        [](uintptr_t x_new, uintptr_t w, uintptr_t bias,
           uintptr_t out, uintptr_t state,
           int B, int conv_dim, int k, bool apply_silu,
           uintptr_t stream) {
            flash_rt::kernels::causal_conv1d_qwen36_update_bf16(
                to_ptr(x_new), to_ptr(w),
                bias ? to_ptr(bias) : nullptr,
                to_ptr(out), to_ptr(state),
                B, conv_dim, k, apply_silu, to_stream(stream));
        },
        py::arg("x_new"), py::arg("w"), py::arg("bias"),
        py::arg("out"), py::arg("state"),
        py::arg("B"), py::arg("conv_dim"), py::arg("k"),
        py::arg("apply_silu") = true, py::arg("stream") = 0);

    m.def("causal_conv1d_qwen36_update_inout_bf16",
        [](uintptr_t x_new, uintptr_t w, uintptr_t bias,
           uintptr_t out, uintptr_t state_in, uintptr_t state_out,
           int B, int conv_dim, int k, bool apply_silu,
           uintptr_t stream) {
            flash_rt::kernels::causal_conv1d_qwen36_update_inout_bf16(
                to_ptr(x_new), to_ptr(w),
                bias ? to_ptr(bias) : nullptr,
                to_ptr(out),
                to_ptr(state_in), to_ptr(state_out),
                B, conv_dim, k, apply_silu, to_stream(stream));
        },
        py::arg("x_new"), py::arg("w"), py::arg("bias"),
        py::arg("out"),
        py::arg("state_in"), py::arg("state_out"),
        py::arg("B"), py::arg("conv_dim"), py::arg("k"),
        py::arg("apply_silu") = true, py::arg("stream") = 0);

    m.def("causal_conv1d_qwen36_update_chunk_bf16",
        [](uintptr_t x, uintptr_t w, uintptr_t bias,
           uintptr_t out, uintptr_t state,
           int B, int S, int conv_dim, int k, bool apply_silu,
           uintptr_t stream) {
            flash_rt::kernels::causal_conv1d_qwen36_update_chunk_bf16(
                to_ptr(x), to_ptr(w),
                bias ? to_ptr(bias) : nullptr,
                to_ptr(out), to_ptr(state),
                B, S, conv_dim, k, apply_silu, to_stream(stream));
        },
        py::arg("x"), py::arg("w"), py::arg("bias"),
        py::arg("out"), py::arg("state"),
        py::arg("B"), py::arg("S"), py::arg("conv_dim"), py::arg("k"),
        py::arg("apply_silu") = true, py::arg("stream") = 0);

    m.def("causal_conv1d_qwen36_update_chunk_saves_bf16",
        [](uintptr_t x, uintptr_t w, uintptr_t bias,
           uintptr_t out, uintptr_t state,
           uintptr_t state_steps, int64_t step_stride,
           int B, int S, int conv_dim, int k, bool apply_silu,
           uintptr_t stream) {
            flash_rt::kernels::causal_conv1d_qwen36_update_chunk_saves_bf16(
                to_ptr(x), to_ptr(w),
                bias ? to_ptr(bias) : nullptr,
                to_ptr(out), to_ptr(state),
                to_ptr(state_steps), step_stride,
                B, S, conv_dim, k, apply_silu, to_stream(stream));
        },
        py::arg("x"), py::arg("w"), py::arg("bias"),
        py::arg("out"), py::arg("state"),
        py::arg("state_steps"), py::arg("step_stride"),
        py::arg("B"), py::arg("S"), py::arg("conv_dim"), py::arg("k"),
        py::arg("apply_silu") = true, py::arg("stream") = 0);

    m.def("causal_conv1d_qwen36_update_chunk_parallel_bf16",
        [](uintptr_t x, uintptr_t w, uintptr_t bias,
           uintptr_t out, uintptr_t state,
           int B, int S, int conv_dim, int k, bool apply_silu,
           uintptr_t stream) {
            flash_rt::kernels::causal_conv1d_qwen36_update_chunk_parallel_bf16(
                to_ptr(x), to_ptr(w),
                bias ? to_ptr(bias) : nullptr,
                to_ptr(out), to_ptr(state),
                B, S, conv_dim, k, apply_silu, to_stream(stream));
        },
        py::arg("x"), py::arg("w"), py::arg("bias"),
        py::arg("out"), py::arg("state"),
        py::arg("B"), py::arg("S"), py::arg("conv_dim"), py::arg("k"),
        py::arg("apply_silu") = true, py::arg("stream") = 0);

    m.def("causal_conv1d_qwen36_update_chunk_parallel_gqa_bf16",
        [](uintptr_t x, uintptr_t w, uintptr_t bias,
           uintptr_t q16, uintptr_t k16, uintptr_t v48, uintptr_t state,
           int B, int S, int conv_dim, int k, bool apply_silu,
           uintptr_t stream) {
            flash_rt::kernels::causal_conv1d_qwen36_update_chunk_parallel_gqa_bf16(
                to_ptr(x), to_ptr(w),
                bias ? to_ptr(bias) : nullptr,
                to_ptr(q16), to_ptr(k16), to_ptr(v48), to_ptr(state),
                B, S, conv_dim, k, apply_silu, to_stream(stream));
        },
        py::arg("x"), py::arg("w"), py::arg("bias"),
        py::arg("q16"), py::arg("k16"), py::arg("v48"), py::arg("state"),
        py::arg("B"), py::arg("S"), py::arg("conv_dim"), py::arg("k"),
        py::arg("apply_silu") = true, py::arg("stream") = 0);
#endif  // FLASHRT_HAVE_QWEN36_KERNELS (causal_conv1d_qwen36)

    // Phase 4.4 — stream-invariant bf16 matvec for Qwen3.6 (replaces F.linear
    // / cuBLASLt for the small in_proj_a/b and the lm_head bf16 GEMM whose
    // per-stream / per-graph algo selection breaks CUDA Graph correctness).
    m.def("bf16_matvec_qwen36_bf16",
        [](uintptr_t x, uintptr_t W, uintptr_t out,
           int N, int K, uintptr_t stream) {
            flash_rt::kernels::bf16_matvec_qwen36_bf16(
                reinterpret_cast<const __nv_bfloat16*>(x),
                reinterpret_cast<const __nv_bfloat16*>(W),
                reinterpret_cast<__nv_bfloat16*>(out),
                N, K, to_stream(stream));
        },
        py::arg("x"), py::arg("W"), py::arg("out"),
        py::arg("N"), py::arg("K"), py::arg("stream") = 0);

    // bf16 row-major matmul for small M (= Qwen3.6 NVFP4 verify path).
    // Sibling of bf16_matvec_qwen36_bf16: same warp-per-output kernel
    // but tiled across M output rows so W is read once instead of M
    // times. Replaces the K-loop matvec at lin-attn unquantized
    // projections (in_proj_qkv / in_proj_z / out_proj). Stream-invariant
    // and CUDA Graph compatible.
    // Neutral name for the model-neutral small-M bf16 matmul (#112). The
    // legacy bf16_matmul_qwen36_bf16 below is a thin wrapper over this same
    // implementation; both bindings are kept so existing call sites keep
    // working while non-Qwen3.6 paths migrate to the neutral name.
    m.def("bf16_matmul_bf16",
        [](uintptr_t x, uintptr_t W, uintptr_t out,
           int M, int N, int K, uintptr_t stream) {
            flash_rt::kernels::bf16_matmul_bf16(
                reinterpret_cast<const __nv_bfloat16*>(x),
                reinterpret_cast<const __nv_bfloat16*>(W),
                reinterpret_cast<__nv_bfloat16*>(out),
                M, N, K, to_stream(stream));
        },
        py::arg("x"), py::arg("W"), py::arg("out"),
        py::arg("M"), py::arg("N"), py::arg("K"), py::arg("stream") = 0);

    // max_algos=0 (the default) keeps the environment-driven autotune this
    // entry has always had; a caller passes 1 to take the heuristic's own pick
    // and get a run-to-run reproducible reduction order. See the header.
    m.def("bf16_matmul_cublaslt_bf16",
        [](uintptr_t x, uintptr_t W, uintptr_t out,
           int M, int N, int K, uintptr_t stream, int max_algos) {
            flash_rt::kernels::bf16_matmul_cublaslt_bf16(
                reinterpret_cast<const __nv_bfloat16*>(x),
                reinterpret_cast<const __nv_bfloat16*>(W),
                reinterpret_cast<__nv_bfloat16*>(out),
                M, N, K, to_stream(stream), max_algos);
        },
        py::arg("x"), py::arg("W"), py::arg("out"),
        py::arg("M"), py::arg("N"), py::arg("K"), py::arg("stream") = 0,
        py::arg("max_algos") = 0);

    m.def("bf16_matmul_cublaslt_bias_bf16",
        [](uintptr_t x, uintptr_t W, uintptr_t bias, uintptr_t out,
           int M, int N, int K, uintptr_t stream, int max_algos) {
            flash_rt::kernels::bf16_matmul_cublaslt_bias_bf16(
                reinterpret_cast<const __nv_bfloat16*>(x),
                reinterpret_cast<const __nv_bfloat16*>(W),
                reinterpret_cast<const __nv_bfloat16*>(bias),
                reinterpret_cast<__nv_bfloat16*>(out),
                M, N, K, to_stream(stream), max_algos);
        },
        py::arg("x"), py::arg("W"), py::arg("bias"), py::arg("out"),
        py::arg("M"), py::arg("N"), py::arg("K"), py::arg("stream") = 0,
        py::arg("max_algos") = 0,
        "out = x @ W^T + bias (cuBLASLt bias epilogue, one bf16 rounding).");

    m.def("bf16_matmul_cublaslt_bias_ex_bf16",
        [](uintptr_t x, uintptr_t W, uintptr_t bias, uintptr_t out,
           int M, int N, int K, int ldo, bool relu, uintptr_t stream, int max_algos) {
            flash_rt::kernels::bf16_matmul_cublaslt_bias_ex_bf16(
                reinterpret_cast<const __nv_bfloat16*>(x),
                reinterpret_cast<const __nv_bfloat16*>(W),
                reinterpret_cast<const __nv_bfloat16*>(bias),
                reinterpret_cast<__nv_bfloat16*>(out),
                M, N, K, ldo, relu, to_stream(stream), max_algos);
        },
        py::arg("x"), py::arg("W"), py::arg("bias"), py::arg("out"),
        py::arg("M"), py::arg("N"), py::arg("K"), py::arg("ldo") = 0, py::arg("relu") = false,
        py::arg("stream") = 0, py::arg("max_algos") = 0,
        "out = [relu](x @ W^T + bias) with output row stride ldo (cuBLASLt epilogue).");

#ifdef FLASHRT_HAVE_QWEN36_KERNELS
    m.def("bf16_matmul_qwen36_bf16",
        [](uintptr_t x, uintptr_t W, uintptr_t out,
           int M, int N, int K, uintptr_t stream) {
            flash_rt::kernels::bf16_matmul_qwen36_bf16(
                reinterpret_cast<const __nv_bfloat16*>(x),
                reinterpret_cast<const __nv_bfloat16*>(W),
                reinterpret_cast<__nv_bfloat16*>(out),
                M, N, K, to_stream(stream));
        },
        py::arg("x"), py::arg("W"), py::arg("out"),
        py::arg("M"), py::arg("N"), py::arg("K"), py::arg("stream") = 0);

    // Thor-only MTP prompt-tail fc matmul. Returns 0 on success, a
    // non-zero value if the device cannot support the kernel's
    // shared-memory configuration; the caller must fall back to
    // bf16_matmul_qwen36_bf16 in that case.
    m.def("bf16_matmul_qwen36_thor_mtp_fc_bf16",
        [](uintptr_t x, uintptr_t W, uintptr_t out,
           int M, int N, uintptr_t stream) -> int {
            return flash_rt::kernels::bf16_matmul_qwen36_thor_mtp_fc_bf16(
                reinterpret_cast<const __nv_bfloat16*>(x),
                reinterpret_cast<const __nv_bfloat16*>(W),
                reinterpret_cast<__nv_bfloat16*>(out),
                M, N, to_stream(stream));
        },
        py::arg("x"), py::arg("W"), py::arg("out"),
        py::arg("M"), py::arg("N"), py::arg("stream") = 0);

    m.def("bf16_matmul_qwen36_ab96_bf16",
        [](uintptr_t x, uintptr_t W_ab, uintptr_t out_ab,
           int M, uintptr_t stream) {
            flash_rt::kernels::bf16_matmul_qwen36_ab96_bf16(
                reinterpret_cast<const __nv_bfloat16*>(x),
                reinterpret_cast<const __nv_bfloat16*>(W_ab),
                reinterpret_cast<__nv_bfloat16*>(out_ab),
                M, to_stream(stream));
        },
        py::arg("x"), py::arg("W_ab"), py::arg("out_ab"),
        py::arg("M"), py::arg("stream") = 0);

    m.def("bf16_matmul_qwen36_ab96_m4_bf16",
        [](uintptr_t x, uintptr_t W_ab, uintptr_t out_ab,
           int M, uintptr_t stream) {
            flash_rt::kernels::bf16_matmul_qwen36_ab96_m4_bf16(
                reinterpret_cast<const __nv_bfloat16*>(x),
                reinterpret_cast<const __nv_bfloat16*>(W_ab),
                reinterpret_cast<__nv_bfloat16*>(out_ab),
                M, to_stream(stream));
        },
        py::arg("x"), py::arg("W_ab"), py::arg("out_ab"),
        py::arg("M"), py::arg("stream") = 0);

    m.def("bf16_matmul_qwen36_ab96_m4_pair_bf16",
        [](uintptr_t x, uintptr_t W_ab, uintptr_t out_ab,
           int M, uintptr_t stream) {
            flash_rt::kernels::bf16_matmul_qwen36_ab96_m4_pair_bf16(
                reinterpret_cast<const __nv_bfloat16*>(x),
                reinterpret_cast<const __nv_bfloat16*>(W_ab),
                reinterpret_cast<__nv_bfloat16*>(out_ab),
                M, to_stream(stream));
        },
        py::arg("x"), py::arg("W_ab"), py::arg("out_ab"),
        py::arg("M"), py::arg("stream") = 0);

    m.def("bf16_matmul_qwen36_ab96_lt_bf16",
        [](uintptr_t x, uintptr_t W_ab, uintptr_t out_ab,
           int M, uintptr_t stream) {
            flash_rt::kernels::bf16_matmul_qwen36_ab96_lt_bf16(
                reinterpret_cast<const __nv_bfloat16*>(x),
                reinterpret_cast<const __nv_bfloat16*>(W_ab),
                reinterpret_cast<__nv_bfloat16*>(out_ab),
                M, to_stream(stream));
        },
        py::arg("x"), py::arg("W_ab"), py::arg("out_ab"),
        py::arg("M"), py::arg("stream") = 0);
#endif  // FLASHRT_HAVE_QWEN36_KERNELS (bf16_matmul_qwen36 legacy + thor + ab96)

    // Neutral name for the model-neutral bf16 embedding lookup (#112). The
    // legacy qwen36_embedding_lookup_bf16 below is a thin wrapper over this
    // same implementation; both bindings are kept so existing call sites keep
    // working while non-Qwen3.6 paths migrate to the neutral name.
    m.def("embedding_lookup_bf16",
        [](uintptr_t token_ids, uintptr_t embed, uintptr_t out,
           int rows, int hidden, uintptr_t stream) {
            flash_rt::kernels::embedding_lookup_bf16(
                reinterpret_cast<const int64_t*>(token_ids),
                reinterpret_cast<const __nv_bfloat16*>(embed),
                reinterpret_cast<__nv_bfloat16*>(out),
                rows, hidden, to_stream(stream));
        },
        py::arg("token_ids"), py::arg("embed"), py::arg("out"),
        py::arg("rows"), py::arg("hidden"), py::arg("stream") = 0);

    m.def("embedding_lookup_merge_bf16",
        [](uintptr_t token_ids, uintptr_t img_index, uintptr_t embed, uintptr_t img,
           uintptr_t out, int rows, int hidden, float scale, uintptr_t stream) {
            flash_rt::kernels::embedding_lookup_merge_bf16(
                reinterpret_cast<const int64_t*>(token_ids),
                reinterpret_cast<const int*>(img_index),
                reinterpret_cast<const __nv_bfloat16*>(embed),
                reinterpret_cast<const __nv_bfloat16*>(img),
                reinterpret_cast<__nv_bfloat16*>(out),
                rows, hidden, scale, to_stream(stream));
        },
        py::arg("token_ids"), py::arg("img_index"), py::arg("embed"), py::arg("img"),
        py::arg("out"), py::arg("rows"), py::arg("hidden"), py::arg("scale"),
        py::arg("stream") = 0,
        "Prefix embedding with a multimodal merge. Row r takes img[img_index[r]] when "
        "img_index[r] >= 0 (a host-computed -1 marks a text row) and "
        "bf16(embed[token_ids[r]] * scale) otherwise.");

#ifdef FLASHRT_HAVE_AUDIO_CODEBOOK
    m.def("delayed_codebook_argmax_embed_bf16",
        [](uintptr_t logits, uintptr_t codebook, uintptr_t codes_out,
           uintptr_t embed_out, int num_codebooks, int codebook_vocab,
           int hidden, int delay, int boc, uintptr_t stream) {
            flash_rt::kernels::delayed_codebook_argmax_embed_bf16(
                reinterpret_cast<const __nv_bfloat16*>(logits),
                reinterpret_cast<const __nv_bfloat16*>(codebook),
                reinterpret_cast<int64_t*>(codes_out),
                reinterpret_cast<__nv_bfloat16*>(embed_out),
                num_codebooks, codebook_vocab, hidden, delay, boc,
                to_stream(stream));
        },
        py::arg("logits"), py::arg("codebook"), py::arg("codes_out"),
        py::arg("embed_out"), py::arg("num_codebooks"),
        py::arg("codebook_vocab"), py::arg("hidden"), py::arg("delay"),
        py::arg("boc"), py::arg("stream") = 0);
    m.def("delayed_codebook_sample_embed_bf16",
        [](uintptr_t logits, uintptr_t codebook, uintptr_t codes_out,
           uintptr_t embed_out, int num_codebooks, int codebook_vocab,
           int hidden, int delay, int boc, float temperature, uint64_t seed,
           uint64_t step, uintptr_t stream) {
            flash_rt::kernels::delayed_codebook_sample_embed_bf16(
                reinterpret_cast<const __nv_bfloat16*>(logits),
                reinterpret_cast<const __nv_bfloat16*>(codebook),
                reinterpret_cast<int64_t*>(codes_out),
                reinterpret_cast<__nv_bfloat16*>(embed_out),
                num_codebooks, codebook_vocab, hidden, delay, boc,
                temperature, seed, step, to_stream(stream));
        },
        py::arg("logits"), py::arg("codebook"), py::arg("codes_out"),
        py::arg("embed_out"), py::arg("num_codebooks"),
        py::arg("codebook_vocab"), py::arg("hidden"), py::arg("delay"),
        py::arg("boc"), py::arg("temperature"), py::arg("seed"),
        py::arg("step"), py::arg("stream") = 0);
#endif

#ifdef FLASHRT_HAVE_COSMOS3_EDGE
    m.def("cosmos3_edge_qk_norm_rope_bf16",
        [](uintptr_t q_in, uintptr_t k_in, uintptr_t q_weight, uintptr_t k_weight,
           uintptr_t cos, uintptr_t sin, uintptr_t q_out, uintptr_t k_out,
           int rows, int q_heads, int k_heads, int head_dim, int rope_dim,
           float eps, uintptr_t stream) {
            const auto shape = kernel_shape({{"rows", rows}, {"q_heads", q_heads},
                                             {"k_heads", k_heads}, {"head_dim", head_dim},
                                             {"rope_dim", rope_dim}});
            require_kernel_ptrs("cosmos3_edge_qk_norm_rope_bf16",
                {{"q_in", q_in}, {"k_in", k_in}, {"q_weight", q_weight},
                 {"k_weight", k_weight}, {"cos", cos}, {"sin", sin},
                 {"q_out", q_out}, {"k_out", k_out}}, shape);
            require_kernel(rows > 0 && q_heads > 0 && k_heads > 0 &&
                           head_dim > 0 && head_dim <= 512 && (head_dim % 2) == 0 &&
                           rope_dim > 0 && rope_dim <= head_dim && (rope_dim % 2) == 0,
                           "cosmos3_edge_qk_norm_rope_bf16",
                           "dimensions must be positive; head_dim must be even and <= 512; "
                           "rope_dim must be even and <= head_dim", shape);
            require_kernel(std::isfinite(eps) && eps > 0.0f,
                           "cosmos3_edge_qk_norm_rope_bf16",
                           "eps must be finite and positive", shape);
            flash_rt::kernels::cosmos3_edge_qk_norm_rope_bf16(
                reinterpret_cast<const __nv_bfloat16*>(q_in),
                reinterpret_cast<const __nv_bfloat16*>(k_in),
                reinterpret_cast<const __nv_bfloat16*>(q_weight),
                reinterpret_cast<const __nv_bfloat16*>(k_weight),
                reinterpret_cast<const __nv_bfloat16*>(cos),
                reinterpret_cast<const __nv_bfloat16*>(sin),
                reinterpret_cast<__nv_bfloat16*>(q_out),
                reinterpret_cast<__nv_bfloat16*>(k_out),
                rows, q_heads, k_heads, head_dim, rope_dim, eps,
                to_stream(stream));
        },
        py::arg("q_in"), py::arg("k_in"), py::arg("q_weight"),
        py::arg("k_weight"), py::arg("cos"), py::arg("sin"),
        py::arg("q_out"), py::arg("k_out"), py::arg("rows"),
        py::arg("q_heads"), py::arg("k_heads"), py::arg("head_dim"),
        py::arg("rope_dim"), py::arg("eps"), py::arg("stream") = 0);

    m.def("cosmos3_edge_fill_flat_velocity_bf16",
        [](uintptr_t action, uintptr_t velocity, int flat_dim, int action_numel, uintptr_t stream) {
            const auto shape = kernel_shape({{"flat_dim", flat_dim}, {"action_numel", action_numel}});
            require_kernel_ptrs("cosmos3_edge_fill_flat_velocity_bf16",
                                {{"action", action}, {"velocity", velocity}}, shape);
            require_kernel(flat_dim > 0 && action_numel > 0 && action_numel <= flat_dim,
                           "cosmos3_edge_fill_flat_velocity_bf16",
                           "require 0 < action_numel <= flat_dim", shape);
            flash_rt::kernels::cosmos3_edge_fill_flat_velocity_bf16(
                reinterpret_cast<const __nv_bfloat16*>(action),
                reinterpret_cast<__nv_bfloat16*>(velocity),
                flat_dim,
                action_numel,
                to_stream(stream));
        },
        py::arg("action"), py::arg("velocity"), py::arg("flat_dim"),
        py::arg("action_numel"), py::arg("stream") = 0);

    m.def("cosmos3_edge_add_bias_zero_action_tail_bf16",
        [](uintptr_t action, uintptr_t bias, int rows, int cols, int valid_cols, uintptr_t stream) {
            const auto shape = kernel_shape({{"rows", rows}, {"cols", cols},
                                             {"valid_cols", valid_cols}});
            require_kernel_ptrs("cosmos3_edge_add_bias_zero_action_tail_bf16",
                                {{"action", action}, {"bias", bias}}, shape);
            require_kernel(rows > 0 && cols > 0 && valid_cols >= 0 && valid_cols <= cols,
                           "cosmos3_edge_add_bias_zero_action_tail_bf16",
                           "require rows > 0, cols > 0, and 0 <= valid_cols <= cols", shape);
            flash_rt::kernels::cosmos3_edge_add_bias_zero_action_tail_bf16(
                reinterpret_cast<__nv_bfloat16*>(action),
                reinterpret_cast<const __nv_bfloat16*>(bias),
                rows,
                cols,
                valid_cols,
                to_stream(stream));
        },
        py::arg("action"), py::arg("bias"), py::arg("rows"), py::arg("cols"),
        py::arg("valid_cols"), py::arg("stream") = 0);

    m.def("cosmos3_edge_scatter_rows_bf16",
        [](uintptr_t src, uintptr_t dst, uintptr_t row_indices, int rows, int hidden, uintptr_t stream) {
            const auto shape = kernel_shape({{"rows", rows}, {"hidden", hidden}});
            require_kernel_ptrs("cosmos3_edge_scatter_rows_bf16",
                                {{"src", src}, {"dst", dst}, {"row_indices", row_indices}}, shape);
            require_kernel(rows > 0 && hidden > 0, "cosmos3_edge_scatter_rows_bf16",
                           "rows and hidden must be positive", shape);
            flash_rt::kernels::cosmos3_edge_scatter_rows_bf16(
                reinterpret_cast<const __nv_bfloat16*>(src),
                reinterpret_cast<__nv_bfloat16*>(dst),
                reinterpret_cast<const int64_t*>(row_indices),
                rows,
                hidden,
                to_stream(stream));
        },
        py::arg("src"), py::arg("dst"), py::arg("row_indices"),
        py::arg("rows"), py::arg("hidden"), py::arg("stream") = 0);

    m.def("cosmos3_edge_gather_rows_bf16",
        [](uintptr_t src, uintptr_t dst, uintptr_t row_indices, int rows, int hidden, uintptr_t stream) {
            const auto shape = kernel_shape({{"rows", rows}, {"hidden", hidden}});
            require_kernel_ptrs("cosmos3_edge_gather_rows_bf16",
                                {{"src", src}, {"dst", dst}, {"row_indices", row_indices}}, shape);
            require_kernel(rows > 0 && hidden > 0, "cosmos3_edge_gather_rows_bf16",
                           "rows and hidden must be positive", shape);
            flash_rt::kernels::cosmos3_edge_gather_rows_bf16(
                reinterpret_cast<const __nv_bfloat16*>(src),
                reinterpret_cast<__nv_bfloat16*>(dst),
                reinterpret_cast<const int64_t*>(row_indices),
                rows,
                hidden,
                to_stream(stream));
        },
        py::arg("src"), py::arg("dst"), py::arg("row_indices"),
        py::arg("rows"), py::arg("hidden"), py::arg("stream") = 0);
#endif

#ifdef FLASHRT_HAVE_ALPAMAYO15
    // Request-level kernels of the full-request engine (alpamayo15_request_kernels.cuh): gathers / scatters, M-RoPE
    // tables, the sampler with its decode bookkeeping, the action expert's input encoding and output projection, the
    // trajectory integration.
    m.def("alpamayo15_gather_rows_bf16",
        [](uintptr_t table, int ld_table, uintptr_t idx, uintptr_t out, int ld_out, int rows, int dim, uintptr_t stream) {
            const int rc = flash_rt::kernels::alpamayo15_gather_rows_bf16(
                reinterpret_cast<const void*>(table), ld_table, reinterpret_cast<const long long*>(idx),
                reinterpret_cast<void*>(out), ld_out, rows, dim, to_stream(stream));
            require_kernel(rc == 0, "alpamayo15_gather_rows_bf16", "unsupported shape or alignment",
                           kernel_shape({{"rows", rows}, {"dim", dim}, {"rc", rc}}));
        },
        py::arg("table"), py::arg("ld_table"), py::arg("idx"), py::arg("out"), py::arg("ld_out"), py::arg("rows"), py::arg("dim"),
        py::arg("stream") = 0);
    m.def("alpamayo15_gather_rows_bytes",
        [](uintptr_t table, long long ld_table, uintptr_t idx, uintptr_t base, uintptr_t out, long long ld_out, int rows,
           long long row_bytes, uintptr_t stream) {
            const int rc = flash_rt::kernels::alpamayo15_gather_rows_bytes(
                reinterpret_cast<const void*>(table), ld_table, reinterpret_cast<const long long*>(idx),
                reinterpret_cast<const long long*>(base), reinterpret_cast<void*>(out), ld_out, rows, row_bytes, to_stream(stream));
            require_kernel(rc == 0, "alpamayo15_gather_rows_bytes", "unsupported shape or alignment",
                           kernel_shape({{"rows", rows}, {"row_bytes", (int)row_bytes}, {"rc", rc}}));
        },
        py::arg("table"), py::arg("ld_table"), py::arg("idx"), py::arg("base"), py::arg("out"), py::arg("ld_out"), py::arg("rows"),
        py::arg("row_bytes"), py::arg("stream") = 0);
    m.def("alpamayo15_cast_f32_bf16",
        [](uintptr_t x, uintptr_t out, long long n, uintptr_t stream) {
            const int rc = flash_rt::kernels::alpamayo15_cast_f32_bf16(reinterpret_cast<const float*>(x), reinterpret_cast<void*>(out), n,
                                                                       to_stream(stream));
            require_kernel(rc == 0, "alpamayo15_cast_f32_bf16", "unsupported size or alignment", kernel_shape({{"n", (int)n}, {"rc", rc}}));
        },
        py::arg("x"), py::arg("out"), py::arg("n"), py::arg("stream") = 0);
    m.def("alpamayo15_cast_f16_bf16",
        [](uintptr_t x, uintptr_t out, long long n, uintptr_t stream) {
            const int rc = flash_rt::kernels::alpamayo15_cast_f16_bf16(reinterpret_cast<const void*>(x), reinterpret_cast<void*>(out), n,
                                                                       to_stream(stream));
            require_kernel(rc == 0, "alpamayo15_cast_f16_bf16", "unsupported size or alignment", kernel_shape({{"n", (int)n}, {"rc", rc}}));
        },
        py::arg("x"), py::arg("out"), py::arg("n"), py::arg("stream") = 0);
    m.def("alpamayo15_dflash_propose",
        [](uintptr_t proposed, uintptr_t first, long long stop_id, long long traj_id, uintptr_t block, int B, uintptr_t stream) {
            const int rc = flash_rt::kernels::alpamayo15_dflash_propose(
                reinterpret_cast<const long long*>(proposed), reinterpret_cast<const long long*>(first), stop_id, traj_id,
                reinterpret_cast<long long*>(block), B, to_stream(stream));
            require_kernel(rc == 0, "alpamayo15_dflash_propose", "unsupported block", kernel_shape({{"B", B}, {"rc", rc}}));
        },
        py::arg("proposed"), py::arg("first"), py::arg("stop_id"), py::arg("traj_id"), py::arg("block"), py::arg("B"), py::arg("stream") = 0);
    m.def("alpamayo15_dflash_decide",
        [](uintptr_t block, uintptr_t posterior, long long stop_id, long long period_id, int B, uintptr_t stats, uintptr_t stream) {
            const int rc = flash_rt::kernels::alpamayo15_dflash_decide(
                reinterpret_cast<const long long*>(block), reinterpret_cast<const long long*>(posterior), stop_id, period_id, B,
                reinterpret_cast<long long*>(stats), to_stream(stream));
            require_kernel(rc == 0, "alpamayo15_dflash_decide", "unsupported block", kernel_shape({{"B", B}, {"rc", rc}}));
        },
        py::arg("block"), py::arg("posterior"), py::arg("stop_id"), py::arg("period_id"), py::arg("B"), py::arg("stats"), py::arg("stream") = 0);
    m.def("alpamayo15_scatter_rows_bf16",
        [](uintptr_t dst, int ld_dst, uintptr_t idx, uintptr_t src, int ld_src, int rows, int dim, int add, uintptr_t stream) {
            const int rc = flash_rt::kernels::alpamayo15_scatter_rows_bf16(
                reinterpret_cast<void*>(dst), ld_dst, reinterpret_cast<const long long*>(idx), reinterpret_cast<const void*>(src),
                ld_src, rows, dim, add, to_stream(stream));
            require_kernel(rc == 0, "alpamayo15_scatter_rows_bf16", "unsupported shape or alignment",
                           kernel_shape({{"rows", rows}, {"dim", dim}, {"rc", rc}}));
        },
        py::arg("dst"), py::arg("ld_dst"), py::arg("idx"), py::arg("src"), py::arg("ld_src"), py::arg("rows"), py::arg("dim"),
        py::arg("add"), py::arg("stream") = 0);
    m.def("alpamayo15_mrope_tables",
        [](uintptr_t pos3, uintptr_t inv_freq, int sec_h, int sec_w, float scaling, uintptr_t cos, uintptr_t sin, int P, int D,
           int out_f32, uintptr_t stream) {
            const int rc = flash_rt::kernels::alpamayo15_mrope_tables(
                reinterpret_cast<const int*>(pos3), reinterpret_cast<const float*>(inv_freq), sec_h, sec_w, scaling,
                reinterpret_cast<void*>(cos), reinterpret_cast<void*>(sin), P, D, out_f32, to_stream(stream));
            require_kernel(rc == 0, "alpamayo15_mrope_tables", "unsupported shape", kernel_shape({{"P", P}, {"D", D}, {"rc", rc}}));
        },
        py::arg("pos3"), py::arg("inv_freq"), py::arg("sec_h"), py::arg("sec_w"), py::arg("scaling"), py::arg("cos"), py::arg("sin"),
        py::arg("P"), py::arg("D"), py::arg("out_f32") = 0, py::arg("stream") = 0);
    m.def("alpamayo15_cublaslt_init", []() {
            const int rc = flash_rt::kernels::alpamayo15_cublaslt_init();
            require_kernel(rc == 0, "alpamayo15_cublaslt_init", "cuBLASLt handle / workspace creation failed (rc=" + std::to_string(rc) + ")", "");
        });
    m.def("alpamayo15_cublaslt_gemm_bf16",
        [](uintptr_t A, uintptr_t W, uintptr_t bias, uintptr_t C, uintptr_t D, int M, int N, int K, int ldc, int ldd, int act,
           uintptr_t stream) {
            const auto shape = kernel_shape({{"M", M}, {"N", N}, {"K", K}, {"ldc", ldc}, {"ldd", ldd}, {"act", act}});
            require_kernel_ptrs("alpamayo15_cublaslt_gemm_bf16", {{"A", A}, {"W", W}, {"D", D}}, shape);
            const int rc = flash_rt::kernels::alpamayo15_cublaslt_gemm_bf16(
                reinterpret_cast<const void*>(A), reinterpret_cast<const void*>(W), reinterpret_cast<const void*>(bias),
                reinterpret_cast<const void*>(C), reinterpret_cast<void*>(D), M, N, K, ldc, ldd, act, to_stream(stream));
            require_kernel(rc == 0, "alpamayo15_cublaslt_gemm_bf16",
                           "unsupported shape/alignment, uninitialized or failed cuBLASLt call (rc=" + std::to_string(rc) + ")", shape);
        },
        py::arg("A"), py::arg("W"), py::arg("bias"), py::arg("C"), py::arg("D"), py::arg("M"), py::arg("N"), py::arg("K"),
        py::arg("ldc"), py::arg("ldd"), py::arg("act") = 0, py::arg("stream") = 0);
    m.def("alpamayo15_cublaslt_gemm_fp8",
        [](uintptr_t A8, uintptr_t W8, uintptr_t a_scale, uintptr_t w_scale, uintptr_t D, int M, int N, int K, int ldd, uintptr_t stream) {
            const auto shape = kernel_shape({{"M", M}, {"N", N}, {"K", K}, {"ldd", ldd}});
            require_kernel_ptrs("alpamayo15_cublaslt_gemm_fp8", {{"A8", A8}, {"W8", W8}, {"a_scale", a_scale}, {"w_scale", w_scale}, {"D", D}}, shape);
            const int rc = flash_rt::kernels::alpamayo15_cublaslt_gemm_fp8(
                reinterpret_cast<const void*>(A8), reinterpret_cast<const void*>(W8), reinterpret_cast<const float*>(a_scale),
                reinterpret_cast<const float*>(w_scale), reinterpret_cast<void*>(D), M, N, K, ldd > 0 ? ldd : N, to_stream(stream));
            require_kernel(rc == 0, "alpamayo15_cublaslt_gemm_fp8",
                           "unsupported shape/alignment, uninitialized or failed cuBLASLt call (rc=" + std::to_string(rc) + ")", shape);
        },
        py::arg("A8"), py::arg("W8"), py::arg("a_scale"), py::arg("w_scale"), py::arg("D"), py::arg("M"), py::arg("N"), py::arg("K"),
        py::arg("ldd") = 0, py::arg("stream") = 0);
    m.def("alpamayo15_sample_workspace_bytes", [](int n) { return flash_rt::kernels::alpamayo15_sample_workspace_bytes(n); }, py::arg("n"));
    m.def("alpamayo15_sample_tokens_bf16",
        [](uintptr_t logits, int ld, int n, int V, int mask_lo, int mask_n, float temperature, float top_p, int top_p_rule,
           uintptr_t rng, int rng_blocks, uintptr_t scratch, uintptr_t workspace, long long workspace_bytes, uintptr_t tok,
           uintptr_t unfinished, long long pad_id, uintptr_t slot, uintptr_t rpos, uintptr_t len, uintptr_t glen, uintptr_t stream) {
            const int rc = flash_rt::kernels::alpamayo15_sample_tokens_bf16(
                reinterpret_cast<const void*>(logits), ld, n, V, mask_lo, mask_n, temperature, top_p, top_p_rule,
                reinterpret_cast<unsigned long long*>(rng), rng_blocks, reinterpret_cast<float*>(scratch), reinterpret_cast<void*>(workspace),
                workspace_bytes, reinterpret_cast<long long*>(tok), reinterpret_cast<const long long*>(unfinished), pad_id,
                reinterpret_cast<long long*>(slot), reinterpret_cast<long long*>(rpos), reinterpret_cast<int*>(len),
                reinterpret_cast<int*>(glen), to_stream(stream));
            require_kernel(rc == 0, "alpamayo15_sample_tokens_bf16", "unsupported arguments",
                           kernel_shape({{"n", n}, {"V", V}, {"mask_lo", mask_lo}, {"mask_n", mask_n}, {"rc", rc}}));
        },
        py::arg("logits"), py::arg("ld"), py::arg("n"), py::arg("V"), py::arg("mask_lo"), py::arg("mask_n"), py::arg("temperature"),
        py::arg("top_p"), py::arg("top_p_rule"), py::arg("rng"), py::arg("rng_blocks"), py::arg("scratch"), py::arg("workspace"),
        py::arg("workspace_bytes"), py::arg("tok"), py::arg("unfinished") = 0, py::arg("pad_id") = 0, py::arg("slot") = 0,
        py::arg("rpos") = 0, py::arg("len") = 0, py::arg("glen") = 0, py::arg("stream") = 0);
    m.def("alpamayo15_action_fourier_bf16",
        [](uintptr_t x, int x_bf16, uintptr_t t, uintptr_t freqs, int rows, int rows_per_sample, int act_dim, int nf, uintptr_t out,
           int ld_out, uintptr_t stream) {
            const int rc = flash_rt::kernels::alpamayo15_action_fourier_bf16(
                reinterpret_cast<const void*>(x), x_bf16, reinterpret_cast<const void*>(t), reinterpret_cast<const void*>(freqs), rows,
                rows_per_sample, act_dim, nf, reinterpret_cast<void*>(out), ld_out, to_stream(stream));
            require_kernel(rc == 0, "alpamayo15_action_fourier_bf16", "unsupported shape",
                           kernel_shape({{"rows", rows}, {"act_dim", act_dim}, {"nf", nf}, {"rc", rc}}));
        },
        py::arg("x"), py::arg("x_bf16"), py::arg("t"), py::arg("freqs"), py::arg("rows"), py::arg("rows_per_sample"), py::arg("act_dim"),
        py::arg("nf"), py::arg("out"), py::arg("ld_out"), py::arg("stream") = 0);
    m.def("alpamayo15_euler_bf16",
        [](uintptr_t x, uintptr_t v, float dt, int n, uintptr_t stream) {
            const int rc = flash_rt::kernels::alpamayo15_euler_bf16(reinterpret_cast<void*>(x), reinterpret_cast<const void*>(v), dt, n,
                                                                    to_stream(stream));
            require_kernel(rc == 0, "alpamayo15_euler_bf16", "unsupported size", kernel_shape({{"n", n}, {"rc", rc}}));
        },
        py::arg("x"), py::arg("v"), py::arg("dt"), py::arg("n"), py::arg("stream") = 0);
    m.def("alpamayo15_layernorm_f32out_bf16",
        [](uintptr_t x, uintptr_t w, uintptr_t b, uintptr_t out, int rows, int dim, float eps, uintptr_t stream) {
            const int rc = flash_rt::kernels::alpamayo15_layernorm_f32out_bf16(
                reinterpret_cast<const void*>(x), reinterpret_cast<const void*>(w), reinterpret_cast<const void*>(b),
                reinterpret_cast<float*>(out), rows, dim, eps, to_stream(stream));
            require_kernel(rc == 0, "alpamayo15_layernorm_f32out_bf16", "unsupported shape", kernel_shape({{"rows", rows}, {"dim", dim}, {"rc", rc}}));
        },
        py::arg("x"), py::arg("w"), py::arg("b"), py::arg("out"), py::arg("rows"), py::arg("dim"), py::arg("eps"), py::arg("stream") = 0);
    m.def("alpamayo15_action_out_euler",
        [](uintptr_t hn, uintptr_t w, uintptr_t b, float dt, uintptr_t x, uintptr_t v_out, int rows, int E, int act_dim,
           uintptr_t stream) {
            const int rc = flash_rt::kernels::alpamayo15_action_out_euler(
                reinterpret_cast<const void*>(hn), reinterpret_cast<const void*>(w), reinterpret_cast<const void*>(b), dt,
                reinterpret_cast<float*>(x), reinterpret_cast<void*>(v_out), rows, E, act_dim, to_stream(stream));
            require_kernel(rc == 0, "alpamayo15_action_out_euler", "unsupported shape", kernel_shape({{"rows", rows}, {"E", E}, {"rc", rc}}));
        },
        py::arg("hn"), py::arg("w"), py::arg("b"), py::arg("dt"), py::arg("x"), py::arg("v_out"), py::arg("rows"), py::arg("E"),
        py::arg("act_dim"), py::arg("stream") = 0);
    m.def("alpamayo15_action_to_traj",
        [](uintptr_t action, uintptr_t v0, uintptr_t z, int n, int T, float dt, float accel_mean, float accel_std, float kappa_mean,
           float kappa_std, uintptr_t xyz, uintptr_t rot, uintptr_t stream) {
            const int rc = flash_rt::kernels::alpamayo15_action_to_traj(
                reinterpret_cast<const float*>(action), reinterpret_cast<const float*>(v0), reinterpret_cast<const float*>(z), n, T,
                dt, accel_mean, accel_std, kappa_mean, kappa_std, reinterpret_cast<float*>(xyz), reinterpret_cast<float*>(rot),
                to_stream(stream));
            require_kernel(rc == 0, "alpamayo15_action_to_traj", "unsupported shape", kernel_shape({{"n", n}, {"T", T}, {"rc", rc}}));
        },
        py::arg("action"), py::arg("v0"), py::arg("z"), py::arg("n"), py::arg("T"), py::arg("dt"), py::arg("accel_mean"),
        py::arg("accel_std"), py::arg("kappa_mean"), py::arg("kappa_std"), py::arg("xyz"), py::arg("rot"), py::arg("stream") = 0);
    m.def("alpamayo15_vision_rope_qk_bf16",
        [](uintptr_t qkv, uintptr_t cos, uintptr_t sin, int S, int H, int D, uintptr_t stream) {
            const auto shape = kernel_shape({{"S", S}, {"H", H}, {"D", D}});
            require_kernel_ptrs("alpamayo15_vision_rope_qk_bf16",
                {{"qkv", qkv}, {"cos", cos}, {"sin", sin}}, shape);
            const int rc = flash_rt::kernels::alpamayo15_vision_rope_qk_bf16(
                reinterpret_cast<void*>(qkv), reinterpret_cast<const float*>(cos),
                reinterpret_cast<const float*>(sin), S, H, D, to_stream(stream));
            require_kernel(rc == 0, "alpamayo15_vision_rope_qk_bf16",
                           "invalid shape or launch failure (rc=" + std::to_string(rc) + ")", shape);
        },
        py::arg("qkv"), py::arg("cos"), py::arg("sin"), py::arg("S"), py::arg("H"), py::arg("D"),
        py::arg("stream") = 0);

    m.def("alpamayo15_res_rms_f32_bf16",
        [](uintptr_t residual, uintptr_t delta, uintptr_t weight, uintptr_t out,
           int rows, int dim, float eps, uintptr_t stream) {
            const auto shape = kernel_shape({{"rows", rows}, {"dim", dim}});
            require_kernel_ptrs("alpamayo15_res_rms_f32_bf16",
                {{"residual", residual}, {"weight", weight}, {"out", out}}, shape);
            const int rc = flash_rt::kernels::alpamayo15_res_rms_f32_bf16(
                reinterpret_cast<float*>(residual), reinterpret_cast<const void*>(delta),
                reinterpret_cast<const void*>(weight), reinterpret_cast<void*>(out),
                rows, dim, eps, to_stream(stream));
            require_kernel(rc == 0, "alpamayo15_res_rms_f32_bf16",
                           "invalid shape or launch failure (rc=" + std::to_string(rc) + ")", shape);
        },
        py::arg("residual"), py::arg("delta"), py::arg("weight"), py::arg("out"),
        py::arg("rows"), py::arg("dim"), py::arg("eps"), py::arg("stream") = 0);

    m.def("alpamayo15_expert_qk_prep_bf16",
        [](uintptr_t qkv, uintptr_t q_norm_w, uintptr_t k_norm_w, uintptr_t cos, uintptr_t sin,
           uintptr_t q_out, uintptr_t k_out, uintptr_t v_out, uintptr_t slot_ptr, int rows, int Hq, int Hk,
           int k_row_stride, int rows_per_batch, long long batch_stride, float eps, uintptr_t stream) {
            const auto shape = kernel_shape({{"rows", rows}, {"Hq", Hq}, {"Hk", Hk},
                                             {"k_row_stride", k_row_stride}});
            require_kernel_ptrs("alpamayo15_expert_qk_prep_bf16",
                {{"qkv", qkv}, {"q_norm_w", q_norm_w}, {"k_norm_w", k_norm_w}, {"cos", cos},
                 {"sin", sin}, {"q_out", q_out}, {"k_out", k_out}, {"v_out", v_out}}, shape);
            const int rc = flash_rt::kernels::alpamayo15_expert_qk_prep_bf16(
                reinterpret_cast<const void*>(qkv), reinterpret_cast<const void*>(q_norm_w),
                reinterpret_cast<const void*>(k_norm_w), reinterpret_cast<const float*>(cos),
                reinterpret_cast<const float*>(sin), reinterpret_cast<void*>(q_out),
                reinterpret_cast<void*>(k_out), reinterpret_cast<void*>(v_out),
                reinterpret_cast<const long long*>(slot_ptr),
                rows, Hq, Hk, k_row_stride, rows_per_batch, batch_stride, eps, to_stream(stream));
            require_kernel(rc == 0, "alpamayo15_expert_qk_prep_bf16",
                           "invalid shape or launch failure (rc=" + std::to_string(rc) + ")", shape);
        },
        py::arg("qkv"), py::arg("q_norm_w"), py::arg("k_norm_w"), py::arg("cos"), py::arg("sin"),
        py::arg("q_out"), py::arg("k_out"), py::arg("v_out"), py::arg("slot_ptr"), py::arg("rows"),
        py::arg("Hq"), py::arg("Hk"), py::arg("k_row_stride"), py::arg("rows_per_batch"), py::arg("batch_stride"),
        py::arg("eps"), py::arg("stream") = 0);

    m.def("alpamayo15_rms_fp8_rows_bf16",
        [](uintptr_t residual, uintptr_t delta, uintptr_t weight, uintptr_t q, uintptr_t scale,
           int rows, int dim, float eps, uintptr_t stream) {
            const auto shape = kernel_shape({{"rows", rows}, {"dim", dim}});
            require_kernel_ptrs("alpamayo15_rms_fp8_rows_bf16",
                {{"residual", residual}, {"weight", weight}, {"q", q}, {"scale", scale}}, shape);
            const int rc = flash_rt::kernels::alpamayo15_rms_fp8_rows_bf16(
                reinterpret_cast<void*>(residual), reinterpret_cast<const void*>(delta),
                reinterpret_cast<const void*>(weight), reinterpret_cast<void*>(q), reinterpret_cast<float*>(scale),
                rows, dim, eps, to_stream(stream));
            require_kernel(rc == 0, "alpamayo15_rms_fp8_rows_bf16",
                           "invalid shape/alignment or launch failure (rc=" + std::to_string(rc) + ")", shape);
        },
        py::arg("residual"), py::arg("delta"), py::arg("weight"), py::arg("q"), py::arg("scale"), py::arg("rows"),
        py::arg("dim"), py::arg("eps"), py::arg("stream") = 0);

    m.def("alpamayo15_res_rms_f32_fp8_rows_bf16",
        [](uintptr_t residual, uintptr_t delta, uintptr_t weight, uintptr_t q, uintptr_t scale,
           int rows, int dim, float eps, uintptr_t stream) {
            const auto shape = kernel_shape({{"rows", rows}, {"dim", dim}});
            require_kernel_ptrs("alpamayo15_res_rms_f32_fp8_rows_bf16",
                {{"residual", residual}, {"weight", weight}, {"q", q}, {"scale", scale}}, shape);
            const int rc = flash_rt::kernels::alpamayo15_res_rms_f32_fp8_rows_bf16(
                reinterpret_cast<float*>(residual), reinterpret_cast<const void*>(delta),
                reinterpret_cast<const void*>(weight), reinterpret_cast<void*>(q), reinterpret_cast<float*>(scale),
                rows, dim, eps, to_stream(stream));
            require_kernel(rc == 0, "alpamayo15_res_rms_f32_fp8_rows_bf16",
                           "invalid shape/alignment or launch failure (rc=" + std::to_string(rc) + ")", shape);
        },
        py::arg("residual"), py::arg("delta"), py::arg("weight"), py::arg("q"), py::arg("scale"), py::arg("rows"),
        py::arg("dim"), py::arg("eps"), py::arg("stream") = 0);

    m.def("alpamayo15_silu_mul_fp8_rows_bf16",
        [](uintptr_t gate, uintptr_t up, int ld, uintptr_t q, uintptr_t scale, int rows, int F, uintptr_t stream) {
            const auto shape = kernel_shape({{"rows", rows}, {"F", F}, {"ld", ld}});
            require_kernel_ptrs("alpamayo15_silu_mul_fp8_rows_bf16", {{"gate", gate}, {"up", up}, {"q", q}, {"scale", scale}}, shape);
            const int rc = flash_rt::kernels::alpamayo15_silu_mul_fp8_rows_bf16(
                reinterpret_cast<const void*>(gate), reinterpret_cast<const void*>(up), ld, reinterpret_cast<void*>(q),
                reinterpret_cast<float*>(scale), rows, F, to_stream(stream));
            require_kernel(rc == 0, "alpamayo15_silu_mul_fp8_rows_bf16",
                           "invalid shape/alignment or launch failure (rc=" + std::to_string(rc) + ")", shape);
        },
        py::arg("gate"), py::arg("up"), py::arg("ld"), py::arg("q"), py::arg("scale"), py::arg("rows"), py::arg("F"),
        py::arg("stream") = 0);

    m.def("alpamayo15_rms_bf16",
        [](uintptr_t residual, uintptr_t delta, uintptr_t weight, uintptr_t out,
           int rows, int dim, float eps, uintptr_t stream) {
            const auto shape = kernel_shape({{"rows", rows}, {"dim", dim}});
            require_kernel_ptrs("alpamayo15_rms_bf16",
                {{"residual", residual}, {"weight", weight}, {"out", out}}, shape);
            const int rc = flash_rt::kernels::alpamayo15_rms_bf16(
                reinterpret_cast<void*>(residual), reinterpret_cast<const void*>(delta),
                reinterpret_cast<const void*>(weight), reinterpret_cast<void*>(out),
                rows, dim, eps, to_stream(stream));
            require_kernel(rc == 0, "alpamayo15_rms_bf16",
                           "invalid shape or launch failure (rc=" + std::to_string(rc) + ")", shape);
        },
        py::arg("residual"), py::arg("delta"), py::arg("weight"), py::arg("out"),
        py::arg("rows"), py::arg("dim"), py::arg("eps"), py::arg("stream") = 0);

    m.def("alpamayo15_vlm_qk_prep_bf16",
        [](uintptr_t qkv, uintptr_t q_norm_w, uintptr_t k_norm_w, uintptr_t cos, uintptr_t sin,
           uintptr_t q_out, uintptr_t k_cache, uintptr_t v_cache, uintptr_t slot_ptr, int rows,
           int Hq, int Hk, int kv_row_stride, int rows_per_batch, long long batch_stride, float eps,
           uintptr_t stream) {
            const auto shape = kernel_shape({{"rows", rows}, {"Hq", Hq}, {"Hk", Hk},
                                             {"kv_row_stride", kv_row_stride}});
            require_kernel_ptrs("alpamayo15_vlm_qk_prep_bf16",
                {{"qkv", qkv}, {"q_norm_w", q_norm_w}, {"k_norm_w", k_norm_w}, {"cos", cos},
                 {"sin", sin}, {"q_out", q_out}, {"k_cache", k_cache}, {"v_cache", v_cache}}, shape);
            const int rc = flash_rt::kernels::alpamayo15_vlm_qk_prep_bf16(
                reinterpret_cast<const void*>(qkv), reinterpret_cast<const void*>(q_norm_w),
                reinterpret_cast<const void*>(k_norm_w), reinterpret_cast<const void*>(cos),
                reinterpret_cast<const void*>(sin), reinterpret_cast<void*>(q_out),
                reinterpret_cast<void*>(k_cache), reinterpret_cast<void*>(v_cache),
                reinterpret_cast<const long long*>(slot_ptr), rows, Hq, Hk, kv_row_stride,
                rows_per_batch, batch_stride, eps, to_stream(stream));
            require_kernel(rc == 0, "alpamayo15_vlm_qk_prep_bf16",
                           "invalid shape or launch failure (rc=" + std::to_string(rc) + ")", shape);
        },
        py::arg("qkv"), py::arg("q_norm_w"), py::arg("k_norm_w"), py::arg("cos"), py::arg("sin"),
        py::arg("q_out"), py::arg("k_cache"), py::arg("v_cache"), py::arg("slot_ptr"), py::arg("rows"),
        py::arg("Hq"), py::arg("Hk"), py::arg("kv_row_stride"), py::arg("rows_per_batch"),
        py::arg("batch_stride"), py::arg("eps"), py::arg("stream") = 0);

    m.def("alpamayo15_w8a16_gemm_bf16",
        [](uintptr_t w_frag, uintptr_t scale, uintptr_t x, uintptr_t y, int M, int N, int K, uintptr_t stream, int fmt) {
            const auto shape = kernel_shape({{"M", M}, {"N", N}, {"K", K}, {"fmt", fmt}});
            require_kernel_ptrs("alpamayo15_w8a16_gemm_bf16",
                {{"w_frag", w_frag}, {"scale", scale}, {"x", x}, {"y", y}}, shape);
            const int rc = flash_rt::kernels::alpamayo15_w8a16_gemm_bf16(
                reinterpret_cast<const void*>(w_frag), reinterpret_cast<const float*>(scale),
                reinterpret_cast<const void*>(x), reinterpret_cast<void*>(y), M, N, K, fmt, to_stream(stream));
            require_kernel(rc == 0, "alpamayo15_w8a16_gemm_bf16",
                           "invalid shape/alignment or launch failure (rc=" + std::to_string(rc) + ")", shape);
        },
        py::arg("w_frag"), py::arg("scale"), py::arg("x"), py::arg("y"), py::arg("M"), py::arg("N"),
        py::arg("K"), py::arg("stream") = 0, py::arg("fmt") = 0);

    m.def("alpamayo15_w4a8_gemm_grouped",
        [](const std::vector<uintptr_t>& xq, const std::vector<uintptr_t>& a_scale, uintptr_t w_pack,
           const std::vector<uintptr_t>& out, int M, const std::vector<int>& N, int K, int ld_out, int prefetch, int warps,
           uintptr_t stream, int ksplit, const std::vector<uintptr_t>& col_scale, const std::vector<int>& n_valid,
           uintptr_t pf_ptr, size_t pf_bytes) {
            const int n = static_cast<int>(xq.size());
            const auto shape = kernel_shape({{"M", M}, {"K", K}, {"n_problems", n}, {"ld_out", ld_out},
                                             {"prefetch", prefetch}, {"warps", warps}, {"ksplit", ksplit}});
            require_kernel(n >= 1 && n <= 3 && a_scale.size() == xq.size() && out.size() == xq.size() && N.size() == xq.size() &&
                           (col_scale.empty() || col_scale.size() == xq.size()) &&
                           (n_valid.empty() || n_valid.size() == xq.size()),
                           "alpamayo15_w4a8_gemm_grouped", "1-3 problems with matching argument lists", shape);
            require_kernel_ptrs("alpamayo15_w4a8_gemm_grouped", {{"w_pack", w_pack}}, shape);
            std::vector<const void*> q(n);
            std::vector<const float*> as(n), cs(n, nullptr);
            std::vector<void*> o(n);
            for (int i = 0; i < n; ++i) {
                q[i] = reinterpret_cast<const void*>(xq[i]); as[i] = reinterpret_cast<const float*>(a_scale[i]);
                o[i] = reinterpret_cast<void*>(out[i]);
                if (!col_scale.empty()) cs[i] = reinterpret_cast<const float*>(col_scale[i]);
            }
            const int rc = flash_rt::kernels::alpamayo15_w4a8_gemm_grouped(
                n, q.data(), as.data(), reinterpret_cast<const void*>(w_pack), o.data(), M, N.data(), K, ld_out, prefetch, warps,
                ksplit, to_stream(stream), cs.data(), n_valid.empty() ? nullptr : n_valid.data(),
                reinterpret_cast<const void*>(pf_ptr), pf_bytes);
            require_kernel(rc == 0, "alpamayo15_w4a8_gemm_grouped",
                           "invalid shape/alignment or launch failure (rc=" + std::to_string(rc) + ")", shape);
        },
        py::arg("xq"), py::arg("a_scale"), py::arg("w_pack"), py::arg("out"), py::arg("M"), py::arg("N"), py::arg("K"),
        py::arg("ld_out"), py::arg("prefetch") = 2, py::arg("warps") = 4, py::arg("stream") = 0, py::arg("ksplit") = 0,
        py::arg("col_scale") = std::vector<uintptr_t>{}, py::arg("n_valid") = std::vector<int>{}, py::arg("pf_ptr") = 0,
        py::arg("pf_bytes") = 0);

    m.def("alpamayo15_w4a8_gemm_grouped_q",
        [](const std::vector<uintptr_t>& xr, const std::vector<uintptr_t>& part, const std::vector<uintptr_t>& igs, uintptr_t w_pack,
           const std::vector<uintptr_t>& out, int M, const std::vector<int>& N, int K, int ld_out, int prefetch, int warps,
           uintptr_t stream, int ksplit, const std::vector<uintptr_t>& col_scale, const std::vector<int>& n_valid,
           uintptr_t pf_ptr, size_t pf_bytes) {
            const int n = static_cast<int>(xr.size());
            const auto shape = kernel_shape({{"M", M}, {"K", K}, {"n_problems", n}, {"ld_out", ld_out},
                                             {"prefetch", prefetch}, {"warps", warps}, {"ksplit", ksplit}});
            require_kernel(n >= 1 && n <= 3 && part.size() == xr.size() && igs.size() == xr.size() && out.size() == xr.size() &&
                           N.size() == xr.size() && (col_scale.empty() || col_scale.size() == xr.size()) &&
                           (n_valid.empty() || n_valid.size() == xr.size()),
                           "alpamayo15_w4a8_gemm_grouped_q", "1-3 problems with matching argument lists", shape);
            require_kernel_ptrs("alpamayo15_w4a8_gemm_grouped_q", {{"w_pack", w_pack}}, shape);
            std::vector<const void*> x(n);
            std::vector<const float*> pt(n), gs(n), cs(n, nullptr);
            std::vector<void*> o(n);
            for (int i = 0; i < n; ++i) {
                x[i] = reinterpret_cast<const void*>(xr[i]); pt[i] = reinterpret_cast<const float*>(part[i]);
                gs[i] = reinterpret_cast<const float*>(igs[i]); o[i] = reinterpret_cast<void*>(out[i]);
                if (!col_scale.empty()) cs[i] = reinterpret_cast<const float*>(col_scale[i]);
            }
            const int rc = flash_rt::kernels::alpamayo15_w4a8_gemm_grouped_q(
                n, x.data(), pt.data(), gs.data(), reinterpret_cast<const void*>(w_pack), o.data(), M, N.data(), K, ld_out, prefetch,
                warps, ksplit, to_stream(stream), cs.data(), n_valid.empty() ? nullptr : n_valid.data(),
                reinterpret_cast<const void*>(pf_ptr), pf_bytes);
            require_kernel(rc == 0, "alpamayo15_w4a8_gemm_grouped_q",
                           "invalid shape/alignment or launch failure (rc=" + std::to_string(rc) + ")", shape);
        },
        py::arg("xr"), py::arg("part"), py::arg("igs"), py::arg("w_pack"), py::arg("out"), py::arg("M"), py::arg("N"), py::arg("K"),
        py::arg("ld_out"), py::arg("prefetch") = 2, py::arg("warps") = 4, py::arg("stream") = 0, py::arg("ksplit") = 0,
        py::arg("col_scale") = std::vector<uintptr_t>{}, py::arg("n_valid") = std::vector<int>{}, py::arg("pf_ptr") = 0,
        py::arg("pf_bytes") = 0);

    m.def("alpamayo15_quantize_int8_rows_bf16",
        [](uintptr_t x, int ld_x, uintptr_t q, uintptr_t scale, int rows, int K, uintptr_t stream) {
            const auto shape = kernel_shape({{"rows", rows}, {"K", K}, {"ld_x", ld_x}});
            require_kernel_ptrs("alpamayo15_quantize_int8_rows_bf16", {{"x", x}, {"q", q}, {"scale", scale}}, shape);
            const int rc = flash_rt::kernels::alpamayo15_quantize_int8_rows_bf16(
                reinterpret_cast<const void*>(x), ld_x, reinterpret_cast<void*>(q), reinterpret_cast<float*>(scale), rows, K,
                to_stream(stream));
            require_kernel(rc == 0, "alpamayo15_quantize_int8_rows_bf16",
                           "invalid shape/alignment or launch failure (rc=" + std::to_string(rc) + ")", shape);
        },
        py::arg("x"), py::arg("ld_x"), py::arg("q"), py::arg("scale"), py::arg("rows"), py::arg("K"), py::arg("stream") = 0);

    // FlashDrive (Alpamayo 1.5) backend: un-rotated cache maintenance (alpamayo15_flashdrive_kernels.cuh).
    m.def("flashdrive_qk_prep_bf16",
        [](uintptr_t q, uintptr_t k, uintptr_t v, int q_ld, int k_ld, int v_ld, uintptr_t q_norm_w,
           uintptr_t k_norm_w, uintptr_t cos, uintptr_t sin, int fp32_rule, uintptr_t q_out, uintptr_t k_raw,
           long long kr_rs, long long kr_hs, uintptr_t k_rope, long long k_rs, long long k_hs, uintptr_t v_out,
           long long v_rs, long long v_hs, uintptr_t row_map, uintptr_t slot_ptr, int rows, int Hq, int Hk,
           float eps, uintptr_t stream, int f16_in) {
            const auto shape = kernel_shape({{"rows", rows}, {"Hq", Hq}, {"Hk", Hk}, {"q_ld", q_ld},
                                             {"k_ld", k_ld}, {"v_ld", v_ld}, {"fp32_rule", fp32_rule},
                                             {"f16_in", f16_in}});
            require_kernel_ptrs("flashdrive_qk_prep_bf16",
                {{"q", q}, {"k", k}, {"v", v}, {"q_norm_w", q_norm_w}, {"k_norm_w", k_norm_w}, {"cos", cos},
                 {"sin", sin}, {"q_out", q_out}, {"k_raw", k_raw}, {"k_rope", k_rope}, {"v_out", v_out}}, shape);
            const int rc = flash_rt::kernels::flashdrive_qk_prep_bf16(
                reinterpret_cast<const void*>(q), reinterpret_cast<const void*>(k), reinterpret_cast<const void*>(v),
                q_ld, k_ld, v_ld, reinterpret_cast<const void*>(q_norm_w), reinterpret_cast<const void*>(k_norm_w),
                reinterpret_cast<const void*>(cos), reinterpret_cast<const void*>(sin), fp32_rule, f16_in,
                reinterpret_cast<void*>(q_out), reinterpret_cast<void*>(k_raw), kr_rs, kr_hs, reinterpret_cast<void*>(k_rope), k_rs, k_hs,
                reinterpret_cast<void*>(v_out), v_rs, v_hs, reinterpret_cast<const long long*>(row_map),
                reinterpret_cast<const long long*>(slot_ptr), rows, Hq, Hk, eps, to_stream(stream));
            require_kernel(rc == 0, "flashdrive_qk_prep_bf16",
                           "invalid shape/alignment or launch failure (rc=" + std::to_string(rc) + ")", shape);
        },
        py::arg("q"), py::arg("k"), py::arg("v"), py::arg("q_ld"), py::arg("k_ld"), py::arg("v_ld"),
        py::arg("q_norm_w"), py::arg("k_norm_w"), py::arg("cos"), py::arg("sin"), py::arg("fp32_rule"),
        py::arg("q_out"), py::arg("k_raw"), py::arg("kr_rs"), py::arg("kr_hs"), py::arg("k_rope"), py::arg("k_rs"), py::arg("k_hs"),
        py::arg("v_out"), py::arg("v_rs"), py::arg("v_hs"), py::arg("row_map"), py::arg("slot_ptr"),
        py::arg("rows"), py::arg("Hq"), py::arg("Hk"), py::arg("eps"), py::arg("stream") = 0, py::arg("f16_in") = 0);

    m.def("flashdrive_w4a8_gemm_sm100_sizes",
        [](int M, int N, int K) {
            unsigned long long ws = 0;
            long long ones = 0;
            const int rc = flashrt_fd_w4a8_gemm_sm100_sizes(M, N, K, &ws, &ones);
            require_kernel(rc == 0, "flashdrive_w4a8_gemm_sm100_sizes", "unsupported shape (M, N, K > 0, K % 128, N % 8)",
                           kernel_shape({{"M", M}, {"N", N}, {"K", K}}));
            return py::make_tuple(ws, ones);
        },
        py::arg("M"), py::arg("N"), py::arg("K"));

    m.def("flashdrive_w4a8_gemm_sm100",
        [](uintptr_t xq, uintptr_t w8, uintptr_t sf_group, uintptr_t sf_ones, uintptr_t a_scale, uintptr_t out,
           int M, int N, int K, uintptr_t workspace, unsigned long long workspace_bytes, uintptr_t stream, int ktile,
           int sm_pair) {
            const auto shape = kernel_shape({{"M", M}, {"N", N}, {"K", K}});
            require_kernel_ptrs("flashdrive_w4a8_gemm_sm100",
                {{"xq", xq}, {"w8", w8}, {"sf_group", sf_group}, {"sf_ones", sf_ones}, {"a_scale", a_scale},
                 {"out", out}}, shape);
            const int rc = flashrt_fd_w4a8_gemm_sm100(
                reinterpret_cast<const void*>(xq), reinterpret_cast<const void*>(w8),
                reinterpret_cast<const int*>(sf_group), reinterpret_cast<const int*>(sf_ones),
                reinterpret_cast<const float*>(a_scale), reinterpret_cast<void*>(out), M, N, K,
                reinterpret_cast<void*>(workspace), workspace_bytes, (flash_rt::kernels::alpamayo15_pdl() ? 1 : 0) | (ktile == 256 ? 2 : 0) | (sm_pair ? 4 : 0), to_stream(stream));
            require_kernel(rc == 0, "flashdrive_w4a8_gemm_sm100",
                           "invalid shape/alignment/workspace or launch failure (rc=" + std::to_string(rc) + ")", shape);
        },
        py::arg("xq"), py::arg("w8"), py::arg("sf_group"), py::arg("sf_ones"), py::arg("a_scale"), py::arg("out"),
        py::arg("M"), py::arg("N"), py::arg("K"), py::arg("workspace"), py::arg("workspace_bytes"),
        py::arg("stream") = 0, py::arg("ktile") = 128, py::arg("sm_pair") = 0);

    m.def("flashdrive_rms_f16delta_bf16",
        [](uintptr_t residual, uintptr_t delta, uintptr_t weight, uintptr_t out, int rows, int dim, float eps,
           uintptr_t stream) {
            const auto shape = kernel_shape({{"rows", rows}, {"dim", dim}});
            require_kernel_ptrs("flashdrive_rms_f16delta_bf16",
                {{"residual", residual}, {"delta", delta}, {"weight", weight}, {"out", out}}, shape);
            const int rc = flash_rt::kernels::flashdrive_rms_f16delta_bf16(
                reinterpret_cast<void*>(residual), reinterpret_cast<const void*>(delta),
                reinterpret_cast<const void*>(weight), reinterpret_cast<void*>(out), rows, dim, eps, to_stream(stream));
            require_kernel(rc == 0, "flashdrive_rms_f16delta_bf16",
                           "invalid shape or launch failure (rc=" + std::to_string(rc) + ")", shape);
        },
        py::arg("residual"), py::arg("delta"), py::arg("weight"), py::arg("out"), py::arg("rows"), py::arg("dim"),
        py::arg("eps"), py::arg("stream") = 0);

    m.def("flashdrive_silu_mul_f16in_bf16",
        [](uintptr_t gate, uintptr_t up, uintptr_t out, long long n, uintptr_t stream) {
            const auto shape = kernel_shape({{"n", n}});
            require_kernel_ptrs("flashdrive_silu_mul_f16in_bf16", {{"gate", gate}, {"up", up}, {"out", out}}, shape);
            const int rc = flash_rt::kernels::flashdrive_silu_mul_f16in_bf16(
                reinterpret_cast<const void*>(gate), reinterpret_cast<const void*>(up), reinterpret_cast<void*>(out), n,
                to_stream(stream));
            require_kernel(rc == 0, "flashdrive_silu_mul_f16in_bf16",
                           "invalid shape or launch failure (rc=" + std::to_string(rc) + ")", shape);
        },
        py::arg("gate"), py::arg("up"), py::arg("out"), py::arg("n"), py::arg("stream") = 0);

    m.def("flashdrive_rope_rows",
        [](uintptr_t src, long long s_rs, long long s_hs, uintptr_t dst, long long d_rs, long long d_hs,
           uintptr_t cos, uintptr_t sin, int fp32_rule, uintptr_t row_map, long long row0, uintptr_t slot_ptr,
           uintptr_t n_ptr, int rows, int Hk, uintptr_t stream) {
            const auto shape = kernel_shape({{"rows", rows}, {"Hk", Hk}, {"fp32_rule", fp32_rule}});
            require_kernel_ptrs("flashdrive_rope_rows", {{"src", src}, {"dst", dst}, {"cos", cos}, {"sin", sin}}, shape);
            const int rc = flash_rt::kernels::flashdrive_rope_rows(
                reinterpret_cast<const void*>(src), s_rs, s_hs, reinterpret_cast<void*>(dst), d_rs, d_hs,
                reinterpret_cast<const void*>(cos), reinterpret_cast<const void*>(sin), fp32_rule,
                reinterpret_cast<const long long*>(row_map), row0, reinterpret_cast<const long long*>(slot_ptr),
                reinterpret_cast<const int*>(n_ptr), rows, Hk, to_stream(stream));
            require_kernel(rc == 0, "flashdrive_rope_rows",
                           "invalid shape/alignment or launch failure (rc=" + std::to_string(rc) + ")", shape);
        },
        py::arg("src"), py::arg("s_rs"), py::arg("s_hs"), py::arg("dst"), py::arg("d_rs"), py::arg("d_hs"),
        py::arg("cos"), py::arg("sin"), py::arg("fp32_rule"), py::arg("row_map"), py::arg("row0"),
        py::arg("slot_ptr"), py::arg("n_ptr"), py::arg("rows"), py::arg("Hk"), py::arg("stream") = 0);

    m.def("flashdrive_w4a8_act_prep",
        [](uintptr_t x, int ld_x, int rows, int K, const std::vector<uintptr_t>& theta,
           const std::vector<uintptr_t>& pairs, const std::vector<uintptr_t>& scales, const std::vector<uintptr_t>& igs,
           const std::vector<uintptr_t>& xr, const std::vector<uintptr_t>& part, const std::vector<uintptr_t>& xq,
           const std::vector<uintptr_t>& a_scale, uintptr_t stream) {
            const int n = static_cast<int>(theta.size());
            const auto shape = kernel_shape({{"rows", rows}, {"K", K}, {"ld_x", ld_x}, {"n_sets", n}});
            require_kernel(n >= 1 && n <= 3 && pairs.size() == theta.size() && scales.size() == theta.size() &&
                           igs.size() == theta.size() && xr.size() == theta.size() && part.size() == theta.size() &&
                           xq.size() == theta.size() && a_scale.size() == theta.size(),
                           "flashdrive_w4a8_act_prep", "1-3 rotation sets with matching argument lists", shape);
            require_kernel_ptrs("flashdrive_w4a8_act_prep", {{"x", x}}, shape);
            std::vector<const void*> th(n), pr(n), sc(n);
            std::vector<const float*> gs(n);
            std::vector<void*> q(n), r(n);
            std::vector<float*> as(n), pt(n);
            for (int i = 0; i < n; ++i) {
                th[i] = reinterpret_cast<const void*>(theta[i]); pr[i] = reinterpret_cast<const void*>(pairs[i]);
                sc[i] = reinterpret_cast<const void*>(scales[i]); gs[i] = reinterpret_cast<const float*>(igs[i]);
                r[i] = reinterpret_cast<void*>(xr[i]); pt[i] = reinterpret_cast<float*>(part[i]);
                q[i] = reinterpret_cast<void*>(xq[i]); as[i] = reinterpret_cast<float*>(a_scale[i]);
            }
            const int rc = flash_rt::kernels::flashdrive_w4a8_act_prep(
                reinterpret_cast<const void*>(x), ld_x, rows, K, n, th.data(), pr.data(), sc.data(), gs.data(),
                r.data(), pt.data(), q.data(), as.data(), to_stream(stream));
            require_kernel(rc == 0, "flashdrive_w4a8_act_prep",
                           "invalid shape/alignment or launch failure (rc=" + std::to_string(rc) + ")", shape);
        },
        py::arg("x"), py::arg("ld_x"), py::arg("rows"), py::arg("K"), py::arg("theta"), py::arg("pairs"),
        py::arg("scales"), py::arg("igs"), py::arg("xr"), py::arg("part"), py::arg("xq"), py::arg("a_scale"),
        py::arg("stream") = 0);

    m.def("flashdrive_w4a8_rotate",
        [](uintptr_t x, int ld_x, int rows, int K, const std::vector<uintptr_t>& theta, const std::vector<uintptr_t>& pairs,
           const std::vector<uintptr_t>& scales, const std::vector<uintptr_t>& xr, const std::vector<uintptr_t>& part, uintptr_t stream) {
            const int n = static_cast<int>(theta.size());
            const auto shape = kernel_shape({{"rows", rows}, {"K", K}, {"ld_x", ld_x}, {"n_sets", n}});
            require_kernel(n >= 1 && n <= 3 && pairs.size() == theta.size() && scales.size() == theta.size() &&
                           xr.size() == theta.size() && part.size() == theta.size(),
                           "flashdrive_w4a8_rotate", "1-3 rotation sets with matching argument lists", shape);
            require_kernel_ptrs("flashdrive_w4a8_rotate", {{"x", x}}, shape);
            std::vector<const void*> th(n), pr(n), sc(n);
            std::vector<void*> r(n);
            std::vector<float*> pt(n);
            for (int i = 0; i < n; ++i) {
                th[i] = reinterpret_cast<const void*>(theta[i]); pr[i] = reinterpret_cast<const void*>(pairs[i]);
                sc[i] = reinterpret_cast<const void*>(scales[i]); r[i] = reinterpret_cast<void*>(xr[i]);
                pt[i] = reinterpret_cast<float*>(part[i]);
            }
            const int rc = flash_rt::kernels::flashdrive_w4a8_rotate(
                reinterpret_cast<const void*>(x), ld_x, rows, K, n, th.data(), pr.data(), sc.data(), r.data(), pt.data(), to_stream(stream));
            require_kernel(rc == 0, "flashdrive_w4a8_rotate",
                           "invalid shape/alignment or launch failure (rc=" + std::to_string(rc) + ")", shape);
        },
        py::arg("x"), py::arg("ld_x"), py::arg("rows"), py::arg("K"), py::arg("theta"), py::arg("pairs"), py::arg("scales"),
        py::arg("xr"), py::arg("part"), py::arg("stream") = 0);

    m.def("flashdrive_shift_cache",
        [](uintptr_t k_ptrs, uintptr_t v_ptrs, long long kv_rs, long long kv_hs, uintptr_t kvlm, uintptr_t cos,
           uintptr_t sin, uintptr_t ranges, int n_views, int F, int L, int S, int Hk, uintptr_t stream) {
            const auto shape = kernel_shape({{"n_views", n_views}, {"F", F}, {"L", L}, {"S", S}, {"Hk", Hk}});
            require_kernel_ptrs("flashdrive_shift_cache",
                                {{"k_ptrs", k_ptrs}, {"v_ptrs", v_ptrs}, {"kvlm", kvlm}, {"cos", cos}, {"sin", sin},
                                 {"ranges", ranges}}, shape);
            const int rc = flash_rt::kernels::flashdrive_shift_cache(
                reinterpret_cast<const void* const*>(k_ptrs), reinterpret_cast<const void* const*>(v_ptrs), kv_rs, kv_hs,
                reinterpret_cast<void*>(kvlm), reinterpret_cast<const void*>(cos), reinterpret_cast<const void*>(sin),
                reinterpret_cast<const int*>(ranges), n_views, F, L, S, Hk, to_stream(stream));
            require_kernel(rc == 0, "flashdrive_shift_cache",
                           "invalid shape/alignment or launch failure (rc=" + std::to_string(rc) + ")", shape);
        },
        py::arg("k_ptrs"), py::arg("v_ptrs"), py::arg("kv_rs"), py::arg("kv_hs"), py::arg("kvlm"), py::arg("cos"),
        py::arg("sin"), py::arg("ranges"), py::arg("n_views"), py::arg("F"), py::arg("L"), py::arg("S"), py::arg("Hk"),
        py::arg("stream") = 0);

    m.def("flashdrive_w4a8_gemm_small",
        [](uintptr_t xq, uintptr_t a_scale, uintptr_t w_pack, uintptr_t zp, uintptr_t sg, uintptr_t out, int M, int N,
           int K, uintptr_t stream, int ld_out, int out_bf16) {
            const auto shape = kernel_shape({{"M", M}, {"N", N}, {"K", K}});
            require_kernel_ptrs("flashdrive_w4a8_gemm_small",
                                {{"xq", xq}, {"a_scale", a_scale}, {"w_pack", w_pack}, {"zp", zp}, {"sg", sg}, {"out", out}},
                                shape);
            const int rc = flash_rt::kernels::flashdrive_w4a8_gemm_small(
                reinterpret_cast<const void*>(xq), reinterpret_cast<const float*>(a_scale),
                reinterpret_cast<const void*>(w_pack), reinterpret_cast<const void*>(zp),
                reinterpret_cast<const int*>(sg), reinterpret_cast<void*>(out), M, N, K, to_stream(stream), ld_out, out_bf16);
            require_kernel(rc == 0, "flashdrive_w4a8_gemm_small",
                           "invalid shape/alignment or launch failure (rc=" + std::to_string(rc) + ")", shape);
        },
        py::arg("xq"), py::arg("a_scale"), py::arg("w_pack"), py::arg("zp"), py::arg("sg"), py::arg("out"), py::arg("M"),
        py::arg("N"), py::arg("K"), py::arg("stream") = 0, py::arg("ld_out") = 0, py::arg("out_bf16") = 0);

    m.def("flashdrive_bf16_gemm_small",
        [](uintptr_t x, int ld_x, uintptr_t w, uintptr_t y, int ld_y, int y_f32, int M, int N, int K, uintptr_t stream) {
            const auto shape = kernel_shape({{"M", M}, {"N", N}, {"K", K}, {"ld_x", ld_x}, {"ld_y", ld_y}});
            require_kernel_ptrs("flashdrive_bf16_gemm_small", {{"x", x}, {"w", w}, {"y", y}}, shape);
            const int rc = flash_rt::kernels::flashdrive_bf16_gemm_small(
                reinterpret_cast<const void*>(x), ld_x, reinterpret_cast<const void*>(w), reinterpret_cast<void*>(y), ld_y,
                y_f32, M, N, K, to_stream(stream));
            require_kernel(rc == 0, "flashdrive_bf16_gemm_small",
                           "invalid shape/alignment or launch failure (rc=" + std::to_string(rc) + ")", shape);
        },
        py::arg("x"), py::arg("ld_x"), py::arg("w"), py::arg("y"), py::arg("ld_y"), py::arg("y_f32"), py::arg("M"),
        py::arg("N"), py::arg("K"), py::arg("stream") = 0);

    m.def("flashdrive_draft_qkv_prep_bf16",
        [](uintptr_t q, uintptr_t k, uintptr_t v, int q_ld, int k_ld, int v_ld, uintptr_t q_norm_w, uintptr_t k_norm_w,
           uintptr_t cos, uintptr_t sin, uintptr_t q_out, uintptr_t k_out, uintptr_t v_out, int nq, int ctx, int Hq,
           int Hk, float eps, uintptr_t stream) {
            const auto shape = kernel_shape({{"nq", nq}, {"ctx", ctx}, {"Hq", Hq}, {"Hk", Hk}});
            require_kernel_ptrs("flashdrive_draft_qkv_prep_bf16",
                                {{"q", q}, {"k", k}, {"v", v}, {"q_norm_w", q_norm_w}, {"k_norm_w", k_norm_w}, {"cos", cos},
                                 {"sin", sin}, {"q_out", q_out}, {"k_out", k_out}, {"v_out", v_out}}, shape);
            const int rc = flash_rt::kernels::flashdrive_draft_qkv_prep_bf16(
                reinterpret_cast<const void*>(q), reinterpret_cast<const void*>(k), reinterpret_cast<const void*>(v),
                q_ld, k_ld, v_ld, reinterpret_cast<const void*>(q_norm_w), reinterpret_cast<const void*>(k_norm_w),
                reinterpret_cast<const void*>(cos), reinterpret_cast<const void*>(sin), reinterpret_cast<void*>(q_out),
                reinterpret_cast<void*>(k_out), reinterpret_cast<void*>(v_out), nq, ctx, Hq, Hk, eps, to_stream(stream));
            require_kernel(rc == 0, "flashdrive_draft_qkv_prep_bf16",
                           "invalid shape/alignment or launch failure (rc=" + std::to_string(rc) + ")", shape);
        },
        py::arg("q"), py::arg("k"), py::arg("v"), py::arg("q_ld"), py::arg("k_ld"), py::arg("v_ld"), py::arg("q_norm_w"),
        py::arg("k_norm_w"), py::arg("cos"), py::arg("sin"), py::arg("q_out"), py::arg("k_out"), py::arg("v_out"),
        py::arg("nq"), py::arg("ctx"), py::arg("Hq"), py::arg("Hk"), py::arg("eps"), py::arg("stream") = 0);

    m.def("flashdrive_w4a8_rotate_dense",
        [](uintptr_t x, int ld_x, int rows, int K, const std::vector<uintptr_t>& rot, const std::vector<uintptr_t>& scales,
           const std::vector<uintptr_t>& xr, const std::vector<uintptr_t>& part, uintptr_t stream) {
            const int n = static_cast<int>(rot.size());
            const auto shape = kernel_shape({{"rows", rows}, {"K", K}, {"ld_x", ld_x}, {"n_sets", n}});
            require_kernel(n >= 1 && n <= 3 && scales.size() == rot.size() && xr.size() == rot.size() && part.size() == rot.size(),
                           "flashdrive_w4a8_rotate_dense", "1-3 rotation sets with matching argument lists", shape);
            require_kernel_ptrs("flashdrive_w4a8_rotate_dense", {{"x", x}}, shape);
            std::vector<const void*> r(n), sc(n);
            std::vector<void*> xo(n);
            std::vector<float*> pt(n);
            for (int i = 0; i < n; ++i) {
                r[i] = reinterpret_cast<const void*>(rot[i]); sc[i] = reinterpret_cast<const void*>(scales[i]);
                xo[i] = reinterpret_cast<void*>(xr[i]); pt[i] = reinterpret_cast<float*>(part[i]);
            }
            const int rc = flash_rt::kernels::flashdrive_w4a8_rotate_dense(
                reinterpret_cast<const void*>(x), ld_x, rows, K, n, r.data(), sc.data(), xo.data(), pt.data(), to_stream(stream));
            require_kernel(rc == 0, "flashdrive_w4a8_rotate_dense",
                           "invalid shape/alignment or launch failure (rc=" + std::to_string(rc) + ")", shape);
        },
        py::arg("x"), py::arg("ld_x"), py::arg("rows"), py::arg("K"), py::arg("rot"), py::arg("scales"), py::arg("xr"),
        py::arg("part"), py::arg("stream") = 0);

    m.def("flashdrive_w4a8_quant",
        [](int rows, int K, const std::vector<uintptr_t>& xr, const std::vector<uintptr_t>& part, const std::vector<uintptr_t>& igs,
           const std::vector<uintptr_t>& xq, const std::vector<uintptr_t>& a_scale, uintptr_t stream) {
            const int n = static_cast<int>(xr.size());
            const auto shape = kernel_shape({{"rows", rows}, {"K", K}, {"n_sets", n}});
            require_kernel(n >= 1 && n <= 3 && part.size() == xr.size() && igs.size() == xr.size() && xq.size() == xr.size() &&
                           a_scale.size() == xr.size(), "flashdrive_w4a8_quant", "1-3 sets with matching argument lists", shape);
            std::vector<const void*> xi(n);
            std::vector<const float*> pt(n), gs(n);
            std::vector<void*> q(n);
            std::vector<float*> as(n);
            for (int i = 0; i < n; ++i) {
                xi[i] = reinterpret_cast<const void*>(xr[i]); pt[i] = reinterpret_cast<const float*>(part[i]);
                gs[i] = reinterpret_cast<const float*>(igs[i]); q[i] = reinterpret_cast<void*>(xq[i]);
                as[i] = reinterpret_cast<float*>(a_scale[i]);
            }
            const int rc = flash_rt::kernels::flashdrive_w4a8_quant(rows, K, n, xi.data(), pt.data(), gs.data(), q.data(),
                                                                    as.data(), to_stream(stream));
            require_kernel(rc == 0, "flashdrive_w4a8_quant",
                           "invalid shape/alignment or launch failure (rc=" + std::to_string(rc) + ")", shape);
        },
        py::arg("rows"), py::arg("K"), py::arg("xr"), py::arg("part"), py::arg("igs"), py::arg("xq"), py::arg("a_scale"),
        py::arg("stream") = 0);

    m.def("alpamayo15_layernorm_bf16",
        [](uintptr_t x, uintptr_t w, uintptr_t b, uintptr_t out, int rows, int dim, float eps, uintptr_t stream) {
            const auto shape = kernel_shape({{"rows", rows}, {"dim", dim}});
            require_kernel_ptrs("alpamayo15_layernorm_bf16", {{"x", x}, {"w", w}, {"b", b}, {"out", out}}, shape);
            const int rc = flash_rt::kernels::alpamayo15_layernorm_bf16(
                reinterpret_cast<const void*>(x), reinterpret_cast<const void*>(w), reinterpret_cast<const void*>(b),
                reinterpret_cast<void*>(out), rows, dim, eps, to_stream(stream));
            require_kernel(rc == 0, "alpamayo15_layernorm_bf16",
                           "invalid shape/alignment or launch failure (rc=" + std::to_string(rc) + ")", shape);
        },
        py::arg("x"), py::arg("w"), py::arg("b"), py::arg("out"), py::arg("rows"), py::arg("dim"), py::arg("eps"),
        py::arg("stream") = 0);

    m.def("alpamayo15_layernorm_fp8_rows_bf16",
        [](uintptr_t x, uintptr_t w, uintptr_t b, uintptr_t q, uintptr_t scale, int rows, int dim, float eps, uintptr_t stream) {
            const auto shape = kernel_shape({{"rows", rows}, {"dim", dim}});
            require_kernel_ptrs("alpamayo15_layernorm_fp8_rows_bf16", {{"x", x}, {"w", w}, {"b", b}, {"q", q}, {"scale", scale}}, shape);
            const int rc = flash_rt::kernels::alpamayo15_layernorm_fp8_rows_bf16(
                reinterpret_cast<const void*>(x), reinterpret_cast<const void*>(w), reinterpret_cast<const void*>(b),
                reinterpret_cast<void*>(q), reinterpret_cast<float*>(scale), rows, dim, eps, to_stream(stream));
            require_kernel(rc == 0, "alpamayo15_layernorm_fp8_rows_bf16",
                           "invalid shape/alignment or launch failure (rc=" + std::to_string(rc) + ")", shape);
        },
        py::arg("x"), py::arg("w"), py::arg("b"), py::arg("q"), py::arg("scale"), py::arg("rows"), py::arg("dim"), py::arg("eps"),
        py::arg("stream") = 0);
    m.def("alpamayo15_silu_mul_split_bf16",
        [](uintptr_t gate, uintptr_t up, int ld, uintptr_t out, int rows, int F, uintptr_t stream) {
            const auto shape = kernel_shape({{"rows", rows}, {"F", F}, {"ld", ld}});
            require_kernel_ptrs("alpamayo15_silu_mul_split_bf16", {{"gate", gate}, {"up", up}, {"out", out}}, shape);
            const int rc = flash_rt::kernels::alpamayo15_silu_mul_split_bf16(
                reinterpret_cast<const void*>(gate), reinterpret_cast<const void*>(up), ld, reinterpret_cast<void*>(out),
                rows, F, to_stream(stream));
            require_kernel(rc == 0, "alpamayo15_silu_mul_split_bf16",
                           "invalid shape/alignment or launch failure (rc=" + std::to_string(rc) + ")", shape);
        },
        py::arg("gate"), py::arg("up"), py::arg("ld"), py::arg("out"), py::arg("rows"), py::arg("F"), py::arg("stream") = 0);

    m.def("alpamayo15_quantize_fp8_rows_bf16",
        [](uintptr_t x, int ld_x, uintptr_t q, uintptr_t scale, int rows, int K, uintptr_t stream) {
            const auto shape = kernel_shape({{"rows", rows}, {"K", K}, {"ld_x", ld_x}});
            require_kernel_ptrs("alpamayo15_quantize_fp8_rows_bf16", {{"x", x}, {"q", q}, {"scale", scale}}, shape);
            const int rc = flash_rt::kernels::alpamayo15_quantize_fp8_rows_bf16(
                reinterpret_cast<const void*>(x), ld_x, reinterpret_cast<void*>(q), reinterpret_cast<float*>(scale), rows, K,
                to_stream(stream));
            require_kernel(rc == 0, "alpamayo15_quantize_fp8_rows_bf16",
                           "invalid shape/alignment or launch failure (rc=" + std::to_string(rc) + ")", shape);
        },
        py::arg("x"), py::arg("ld_x"), py::arg("q"), py::arg("scale"), py::arg("rows"), py::arg("K"), py::arg("stream") = 0);

    m.def("alpamayo15_fp8_gemm_sm100_workspace",
        [](int M, int N, int K, int tile) {
            unsigned long long nbytes = 0;
            const int rc = flashrt_a15_fp8_gemm_sm100_workspace(M, N, K, tile, &nbytes);
            require_kernel(rc == 0, "alpamayo15_fp8_gemm_sm100_workspace", "unsupported shape",
                           kernel_shape({{"M", M}, {"N", N}, {"K", K}, {"tile", tile}}));
            return nbytes;
        },
        py::arg("M"), py::arg("N"), py::arg("K"), py::arg("tile") = 1);
    m.def("alpamayo15_fp8_gemm_act_sm100_workspace",
        [](int M, int N, int K, int act, int residual) {
            unsigned long long nbytes = 0;
            const int rc = flashrt_a15_fp8_gemm_act_sm100_workspace(M, N, K, act, residual, &nbytes);
            require_kernel(rc == 0, "alpamayo15_fp8_gemm_act_sm100_workspace", "unsupported shape",
                           kernel_shape({{"M", M}, {"N", N}, {"K", K}, {"act", act}, {"residual", residual}}));
            return nbytes;
        },
        py::arg("M"), py::arg("N"), py::arg("K"), py::arg("act"), py::arg("residual"));
    m.def("alpamayo15_fp8_gemm_act_sm100",
        [](uintptr_t A, uintptr_t B, uintptr_t a_s, uintptr_t w_s, uintptr_t bias, uintptr_t C, uintptr_t D, int M, int N, int K,
           int act, int ldd, uintptr_t workspace, unsigned long long workspace_bytes, uintptr_t stream) {
            const auto shape = kernel_shape({{"M", M}, {"N", N}, {"K", K}, {"act", act}, {"ldd", ldd}});
            require_kernel_ptrs("alpamayo15_fp8_gemm_act_sm100", {{"A", A}, {"B", B}, {"a_s", a_s}, {"w_s", w_s}, {"D", D}}, shape);
            const int rc = flashrt_a15_fp8_gemm_act_sm100(
                reinterpret_cast<const void*>(A), reinterpret_cast<const void*>(B), reinterpret_cast<const float*>(a_s),
                reinterpret_cast<const float*>(w_s), reinterpret_cast<const void*>(bias), reinterpret_cast<const void*>(C),
                reinterpret_cast<void*>(D), M, N, K, act, ldd > 0 ? ldd : N, reinterpret_cast<void*>(workspace), workspace_bytes,
                flash_rt::kernels::alpamayo15_pdl(), to_stream(stream));
            require_kernel(rc == 0, "alpamayo15_fp8_gemm_act_sm100",
                           "unsupported shape/alignment or launch failure (rc=" + std::to_string(rc) + ")", shape);
        },
        py::arg("A"), py::arg("B"), py::arg("a_s"), py::arg("w_s"), py::arg("bias"), py::arg("C"), py::arg("D"), py::arg("M"),
        py::arg("N"), py::arg("K"), py::arg("act"), py::arg("ldd"), py::arg("workspace"), py::arg("workspace_bytes"),
        py::arg("stream") = 0);
    m.def("alpamayo15_fp8_gemm_sm100",
        [](uintptr_t A, uintptr_t B, uintptr_t a_s, uintptr_t w_s, uintptr_t D, int M, int N, int K, uintptr_t workspace,
           unsigned long long workspace_bytes, uintptr_t stream, int tile, int ldd) {
            const auto shape = kernel_shape({{"M", M}, {"N", N}, {"K", K}, {"tile", tile}, {"ldd", ldd}});
            require_kernel_ptrs("alpamayo15_fp8_gemm_sm100", {{"A", A}, {"B", B}, {"a_s", a_s}, {"w_s", w_s}, {"D", D}}, shape);
            const int rc = flashrt_a15_fp8_gemm_sm100(
                reinterpret_cast<const void*>(A), reinterpret_cast<const void*>(B), reinterpret_cast<const float*>(a_s),
                reinterpret_cast<const float*>(w_s), reinterpret_cast<void*>(D), M, N, K, tile, ldd > 0 ? ldd : N,
                reinterpret_cast<void*>(workspace), workspace_bytes, flash_rt::kernels::alpamayo15_pdl(), to_stream(stream));
            require_kernel(rc == 0, "alpamayo15_fp8_gemm_sm100",
                           "unsupported shape/alignment or launch failure (rc=" + std::to_string(rc) + ")", shape);
        },
        py::arg("A"), py::arg("B"), py::arg("a_s"), py::arg("w_s"), py::arg("D"), py::arg("M"), py::arg("N"), py::arg("K"),
        py::arg("workspace"), py::arg("workspace_bytes"), py::arg("stream") = 0, py::arg("tile") = 1, py::arg("ldd") = 0);

    m.def("alpamayo15_int8_gemm_sm100_workspace",
        [](int M, int N, int K, int tile) {
            unsigned long long nbytes = 0;
            const int rc = flashrt_a15_int8_gemm_sm100_workspace(M, N, K, tile, &nbytes);
            require_kernel(rc == 0, "alpamayo15_int8_gemm_sm100_workspace", "unsupported shape",
                           kernel_shape({{"M", M}, {"N", N}, {"K", K}, {"tile", tile}}));
            return nbytes;
        },
        py::arg("M"), py::arg("N"), py::arg("K"), py::arg("tile") = 0);
    m.def("alpamayo15_int8_gemm_sm100",
        [](uintptr_t A, uintptr_t B, uintptr_t a_s, uintptr_t w_s, uintptr_t D, int M, int N, int K, int tile,
           uintptr_t workspace, unsigned long long workspace_bytes, uintptr_t stream) {
            const auto shape = kernel_shape({{"M", M}, {"N", N}, {"K", K}, {"tile", tile}});
            require_kernel_ptrs("alpamayo15_int8_gemm_sm100", {{"A", A}, {"B", B}, {"a_s", a_s}, {"w_s", w_s}, {"D", D}}, shape);
            const int rc = flashrt_a15_int8_gemm_sm100(
                reinterpret_cast<const void*>(A), reinterpret_cast<const void*>(B), reinterpret_cast<const float*>(a_s),
                reinterpret_cast<const float*>(w_s), reinterpret_cast<void*>(D), M, N, K, tile,
                reinterpret_cast<void*>(workspace), workspace_bytes, flash_rt::kernels::alpamayo15_pdl(), to_stream(stream));
            require_kernel(rc == 0, "alpamayo15_int8_gemm_sm100",
                           "unsupported shape/alignment or launch failure (rc=" + std::to_string(rc) + ")", shape);
        },
        py::arg("A"), py::arg("B"), py::arg("a_s"), py::arg("w_s"), py::arg("D"), py::arg("M"), py::arg("N"), py::arg("K"),
        py::arg("tile"), py::arg("workspace"), py::arg("workspace_bytes"), py::arg("stream") = 0);

    m.def("flashdrive_w4a8_gemm_tile",
        [](uintptr_t xq, uintptr_t a_scale, uintptr_t w_pack, uintptr_t zp, uintptr_t sg, uintptr_t out, int M, int N,
           int K, uintptr_t stream, int ld_out, int out_bf16) {
            const auto shape = kernel_shape({{"M", M}, {"N", N}, {"K", K}});
            require_kernel_ptrs("flashdrive_w4a8_gemm_tile",
                                {{"xq", xq}, {"a_scale", a_scale}, {"w_pack", w_pack}, {"zp", zp}, {"sg", sg}, {"out", out}},
                                shape);
            const int rc = flash_rt::kernels::flashdrive_w4a8_gemm_tile(
                reinterpret_cast<const void*>(xq), reinterpret_cast<const float*>(a_scale),
                reinterpret_cast<const void*>(w_pack), reinterpret_cast<const void*>(zp),
                reinterpret_cast<const int*>(sg), reinterpret_cast<void*>(out), M, N, K, to_stream(stream), ld_out, out_bf16);
            require_kernel(rc == 0, "flashdrive_w4a8_gemm_tile",
                           "invalid shape/alignment or launch failure (rc=" + std::to_string(rc) + ")", shape);
        },
        py::arg("xq"), py::arg("a_scale"), py::arg("w_pack"), py::arg("zp"), py::arg("sg"), py::arg("out"), py::arg("M"),
        py::arg("N"), py::arg("K"), py::arg("stream") = 0, py::arg("ld_out") = 0, py::arg("out_bf16") = 0);

    m.def("flashdrive_bf16_gemm_frag",
        [](uintptr_t x, int ld_x, uintptr_t w_frag, uintptr_t y, int ld_y, int y_f32, int M, int N, int K, uintptr_t stream) {
            const auto shape = kernel_shape({{"M", M}, {"N", N}, {"K", K}, {"ld_x", ld_x}, {"ld_y", ld_y}});
            require_kernel_ptrs("flashdrive_bf16_gemm_frag", {{"x", x}, {"w_frag", w_frag}, {"y", y}}, shape);
            const int rc = flash_rt::kernels::flashdrive_bf16_gemm_frag(
                reinterpret_cast<const void*>(x), ld_x, reinterpret_cast<const void*>(w_frag), reinterpret_cast<void*>(y), ld_y,
                y_f32, M, N, K, to_stream(stream));
            require_kernel(rc == 0, "flashdrive_bf16_gemm_frag",
                           "invalid shape/alignment or launch failure (rc=" + std::to_string(rc) + ")", shape);
        },
        py::arg("x"), py::arg("ld_x"), py::arg("w_frag"), py::arg("y"), py::arg("ld_y"), py::arg("y_f32"), py::arg("M"),
        py::arg("N"), py::arg("K"), py::arg("stream") = 0);

    m.def("flashdrive_w4a8_act_prep_tile",
        [](int mode, uintptr_t src, uintptr_t src2, int src_ld, uintptr_t residual, int res_ld, uintptr_t norm_w, float eps,
           int rows, int K, const std::vector<uintptr_t>& theta, const std::vector<uintptr_t>& pairs,
           const std::vector<uintptr_t>& scales, const std::vector<uintptr_t>& igs, const std::vector<uintptr_t>& xq,
           const std::vector<uintptr_t>& a_scale, int tile_rows, int cluster, uintptr_t stream) {
            const int n = static_cast<int>(theta.size());
            const auto shape = kernel_shape({{"mode", mode}, {"rows", rows}, {"K", K}, {"n_sets", n}, {"tile_rows", tile_rows},
                                             {"cluster", cluster}});
            require_kernel(n >= 1 && n <= 3 && pairs.size() == theta.size() && scales.size() == theta.size() &&
                           igs.size() == theta.size() && xq.size() == theta.size() && a_scale.size() == theta.size(),
                           "flashdrive_w4a8_act_prep_tile", "1-3 rotation sets with matching argument lists", shape);
            std::vector<const void*> th(n), pr(n), sc(n);
            std::vector<const float*> gs(n);
            std::vector<void*> q(n);
            std::vector<float*> as(n);
            for (int i = 0; i < n; ++i) {
                th[i] = reinterpret_cast<const void*>(theta[i]); pr[i] = reinterpret_cast<const void*>(pairs[i]);
                sc[i] = reinterpret_cast<const void*>(scales[i]); gs[i] = reinterpret_cast<const float*>(igs[i]);
                q[i] = reinterpret_cast<void*>(xq[i]); as[i] = reinterpret_cast<float*>(a_scale[i]);
            }
            const int rc = flash_rt::kernels::flashdrive_w4a8_act_prep_tile(
                mode, reinterpret_cast<const void*>(src), reinterpret_cast<const void*>(src2), src_ld,
                reinterpret_cast<void*>(residual), res_ld, reinterpret_cast<const void*>(norm_w), eps, rows, K, n, th.data(),
                pr.data(), sc.data(), gs.data(), q.data(), as.data(), tile_rows, cluster, to_stream(stream));
            require_kernel(rc == 0, "flashdrive_w4a8_act_prep_tile",
                           "invalid shape/alignment or launch failure (rc=" + std::to_string(rc) + ")", shape);
        },
        py::arg("mode"), py::arg("src"), py::arg("src2"), py::arg("src_ld"), py::arg("residual"), py::arg("res_ld"),
        py::arg("norm_w"), py::arg("eps"), py::arg("rows"), py::arg("K"), py::arg("theta"), py::arg("pairs"), py::arg("scales"),
        py::arg("igs"), py::arg("xq"), py::arg("a_scale"), py::arg("tile_rows") = 0, py::arg("cluster") = 0,
        py::arg("stream") = 0);

    m.def("alpamayo15_set_pdl", [](bool on) { flash_rt::kernels::alpamayo15_set_pdl(on); }, py::arg("on"),
          "Programmatic dependent launch for every FlashDrive-backend kernel and GEMM (process-wide).");
    // BF16 tcgen05 GEMM with fused bias / GELU / residual (csrc/gemm/alpamayo15_bf16_gemm_sm100.cu).
    m.def("alpamayo15_bf16_gemm_sm100_workspace",
        [](int M, int N, int K, int act, int tile, int residual) {
            unsigned long long nbytes = 0;
            const int rc = flashrt_a15_bf16_gemm_sm100_workspace(M, N, K, act, tile, residual, &nbytes);
            require_kernel(rc == 0, "alpamayo15_bf16_gemm_sm100_workspace", "unsupported shape or epilogue",
                           kernel_shape({{"M", M}, {"N", N}, {"K", K}, {"act", act}, {"tile", tile}, {"residual", residual}}));
            return nbytes;
        },
        py::arg("M"), py::arg("N"), py::arg("K"), py::arg("act"), py::arg("tile"), py::arg("residual"));
    m.def("alpamayo15_bf16_gemm_sm100",
        [](uintptr_t A, uintptr_t B, uintptr_t bias, uintptr_t C, uintptr_t D, int M, int N, int K, int act, int tile,
           uintptr_t workspace, unsigned long long workspace_bytes, uintptr_t stream) {
            const auto shape = kernel_shape({{"M", M}, {"N", N}, {"K", K}, {"act", act}, {"tile", tile}});
            require_kernel_ptrs("alpamayo15_bf16_gemm_sm100", {{"A", A}, {"B", B}, {"D", D}}, shape);
            const int rc = flashrt_a15_bf16_gemm_sm100(
                reinterpret_cast<const void*>(A), reinterpret_cast<const void*>(B), reinterpret_cast<const void*>(bias),
                reinterpret_cast<const void*>(C), reinterpret_cast<void*>(D), M, N, K, act, tile,
                reinterpret_cast<void*>(workspace), workspace_bytes, flash_rt::kernels::alpamayo15_pdl(), to_stream(stream));
            require_kernel(rc == 0, "alpamayo15_bf16_gemm_sm100",
                           "unsupported shape/alignment or launch failure (rc=" + std::to_string(rc) + ")", shape);
        },
        py::arg("A"), py::arg("B"), py::arg("bias"), py::arg("C"), py::arg("D"), py::arg("M"), py::arg("N"), py::arg("K"),
        py::arg("act"), py::arg("tile"), py::arg("workspace"), py::arg("workspace_bytes"), py::arg("stream") = 0);
#endif

#ifdef FLASHRT_HAVE_COSMOS3_REASONER
    m.def("cosmos3_reasoner_decode_attn_fp8kv_bf16",
        [](uintptr_t q, uintptr_t k_cache, uintptr_t v_cache, uintptr_t len_ptr,
           uintptr_t out, uintptr_t part_acc, uintptr_t part_ml,
           int num_heads, int num_kv_heads, float scale, uintptr_t stream) {
            const auto shape = kernel_shape({{"num_heads", num_heads},
                                             {"num_kv_heads", num_kv_heads}});
            require_kernel_ptrs("cosmos3_reasoner_decode_attn_fp8kv_bf16",
                {{"q", q}, {"k_cache", k_cache}, {"v_cache", v_cache},
                 {"len_ptr", len_ptr}, {"out", out}, {"part_acc", part_acc},
                 {"part_ml", part_ml}}, shape);
            require_kernel(num_heads > 0 && num_kv_heads > 0 &&
                           (num_heads % num_kv_heads) == 0,
                           "cosmos3_reasoner_decode_attn_fp8kv_bf16",
                           "head counts must be positive and num_kv_heads must divide num_heads",
                           shape);
            require_kernel(std::isfinite(scale) && scale > 0.0f,
                           "cosmos3_reasoner_decode_attn_fp8kv_bf16",
                           "scale must be finite and positive", shape);
            flash_rt::kernels::cosmos3_reasoner_decode_attn_fp8kv_bf16(
                reinterpret_cast<const __nv_bfloat16*>(q),
                reinterpret_cast<const __nv_fp8_e4m3*>(k_cache),
                reinterpret_cast<const __nv_fp8_e4m3*>(v_cache),
                reinterpret_cast<const int*>(len_ptr),
                reinterpret_cast<__nv_bfloat16*>(out),
                reinterpret_cast<float*>(part_acc),
                reinterpret_cast<float*>(part_ml),
                num_heads, num_kv_heads, scale, to_stream(stream));
        },
        py::arg("q"), py::arg("k_cache"), py::arg("v_cache"), py::arg("len_ptr"),
        py::arg("out"), py::arg("part_acc"), py::arg("part_ml"),
        py::arg("num_heads"), py::arg("num_kv_heads"),
        py::arg("scale"), py::arg("stream") = 0);

    m.def("cosmos3_reasoner_rope_kv_fp8_bf16",
        [](uintptr_t q_in, uintptr_t k_in, uintptr_t v_in, uintptr_t cos_t, uintptr_t sin_t,
           uintptr_t pos_ptr, uintptr_t slot_ptr, uintptr_t q_out,
           uintptr_t k_cache, uintptr_t v_cache, int num_heads, int num_kv_heads, uintptr_t stream) {
            const auto shape = kernel_shape({{"num_heads", num_heads},
                                             {"num_kv_heads", num_kv_heads}});
            require_kernel_ptrs("cosmos3_reasoner_rope_kv_fp8_bf16",
                {{"q_in", q_in}, {"k_in", k_in}, {"v_in", v_in},
                 {"cos_t", cos_t}, {"sin_t", sin_t}, {"pos_ptr", pos_ptr},
                 {"slot_ptr", slot_ptr}, {"q_out", q_out},
                 {"k_cache", k_cache}, {"v_cache", v_cache}}, shape);
            require_kernel(num_heads > 0 && num_kv_heads > 0,
                           "cosmos3_reasoner_rope_kv_fp8_bf16",
                           "head counts must be positive", shape);
            flash_rt::kernels::cosmos3_reasoner_rope_kv_fp8_bf16(
                reinterpret_cast<const __nv_bfloat16*>(q_in),
                reinterpret_cast<const __nv_bfloat16*>(k_in),
                reinterpret_cast<const __nv_bfloat16*>(v_in),
                reinterpret_cast<const __nv_bfloat16*>(cos_t),
                reinterpret_cast<const __nv_bfloat16*>(sin_t),
                reinterpret_cast<const long long*>(pos_ptr),
                reinterpret_cast<const long long*>(slot_ptr),
                reinterpret_cast<__nv_bfloat16*>(q_out),
                reinterpret_cast<__nv_fp8_e4m3*>(k_cache),
                reinterpret_cast<__nv_fp8_e4m3*>(v_cache),
                num_heads, num_kv_heads, to_stream(stream));
        },
        py::arg("q_in"), py::arg("k_in"), py::arg("v_in"), py::arg("cos_t"), py::arg("sin_t"),
        py::arg("pos_ptr"), py::arg("slot_ptr"), py::arg("q_out"),
        py::arg("k_cache"), py::arg("v_cache"),
        py::arg("num_heads"), py::arg("num_kv_heads"), py::arg("stream") = 0);

    m.def("cosmos3_reasoner_rope_kv_bf16",
        [](uintptr_t q_in, uintptr_t k_in, uintptr_t v_in, uintptr_t cos_t, uintptr_t sin_t,
           uintptr_t pos_ptr, uintptr_t slot_ptr, uintptr_t q_out,
           uintptr_t k_cache, uintptr_t v_cache, int num_heads, int num_kv_heads, uintptr_t stream) {
            const auto shape = kernel_shape({{"num_heads", num_heads},
                                             {"num_kv_heads", num_kv_heads}});
            require_kernel_ptrs("cosmos3_reasoner_rope_kv_bf16",
                {{"q_in", q_in}, {"k_in", k_in}, {"v_in", v_in},
                 {"cos_t", cos_t}, {"sin_t", sin_t}, {"pos_ptr", pos_ptr},
                 {"slot_ptr", slot_ptr}, {"q_out", q_out},
                 {"k_cache", k_cache}, {"v_cache", v_cache}}, shape);
            require_kernel(num_heads > 0 && num_kv_heads > 0,
                           "cosmos3_reasoner_rope_kv_bf16",
                           "head counts must be positive", shape);
            flash_rt::kernels::cosmos3_reasoner_rope_kv_bf16(
                reinterpret_cast<const __nv_bfloat16*>(q_in),
                reinterpret_cast<const __nv_bfloat16*>(k_in),
                reinterpret_cast<const __nv_bfloat16*>(v_in),
                reinterpret_cast<const __nv_bfloat16*>(cos_t),
                reinterpret_cast<const __nv_bfloat16*>(sin_t),
                reinterpret_cast<const long long*>(pos_ptr),
                reinterpret_cast<const long long*>(slot_ptr),
                reinterpret_cast<__nv_bfloat16*>(q_out),
                reinterpret_cast<__nv_bfloat16*>(k_cache),
                reinterpret_cast<__nv_bfloat16*>(v_cache),
                num_heads, num_kv_heads, to_stream(stream));
        },
        py::arg("q_in"), py::arg("k_in"), py::arg("v_in"), py::arg("cos_t"), py::arg("sin_t"),
        py::arg("pos_ptr"), py::arg("slot_ptr"), py::arg("q_out"),
        py::arg("k_cache"), py::arg("v_cache"),
        py::arg("num_heads"), py::arg("num_kv_heads"), py::arg("stream") = 0);

    m.def("cosmos3_reasoner_decode_attn_bf16",
        [](uintptr_t q, uintptr_t k_cache, uintptr_t v_cache, uintptr_t len_ptr,
           uintptr_t out, uintptr_t part_acc, uintptr_t part_ml,
           int num_heads, int num_kv_heads, float scale, uintptr_t stream) {
            const auto shape = kernel_shape({{"num_heads", num_heads},
                                             {"num_kv_heads", num_kv_heads}});
            require_kernel_ptrs("cosmos3_reasoner_decode_attn_bf16",
                {{"q", q}, {"k_cache", k_cache}, {"v_cache", v_cache},
                 {"len_ptr", len_ptr}, {"out", out}, {"part_acc", part_acc},
                 {"part_ml", part_ml}}, shape);
            require_kernel(num_heads > 0 && num_kv_heads > 0 &&
                           (num_heads % num_kv_heads) == 0,
                           "cosmos3_reasoner_decode_attn_bf16",
                           "head counts must be positive and num_kv_heads must divide num_heads",
                           shape);
            require_kernel(std::isfinite(scale) && scale > 0.0f,
                           "cosmos3_reasoner_decode_attn_bf16",
                           "scale must be finite and positive", shape);
            flash_rt::kernels::cosmos3_reasoner_decode_attn_bf16(
                reinterpret_cast<const __nv_bfloat16*>(q),
                reinterpret_cast<const __nv_bfloat16*>(k_cache),
                reinterpret_cast<const __nv_bfloat16*>(v_cache),
                reinterpret_cast<const int*>(len_ptr),
                reinterpret_cast<__nv_bfloat16*>(out),
                reinterpret_cast<float*>(part_acc),
                reinterpret_cast<float*>(part_ml),
                num_heads, num_kv_heads, scale, to_stream(stream));
        },
        py::arg("q"), py::arg("k_cache"), py::arg("v_cache"), py::arg("len_ptr"),
        py::arg("out"), py::arg("part_acc"), py::arg("part_ml"),
        py::arg("num_heads"), py::arg("num_kv_heads"),
        py::arg("scale"), py::arg("stream") = 0);

    m.def("cosmos3_reasoner_gemv_w4a16_bf16",
        [](uintptr_t w_packed, uintptr_t w_scales, uintptr_t a, uintptr_t out,
           int n_rows, int k, uintptr_t stream) {
            const auto shape = kernel_shape({{"n_rows", n_rows}, {"k", k}});
            require_kernel_ptrs("cosmos3_reasoner_gemv_w4a16_bf16",
                {{"w_packed", w_packed}, {"w_scales", w_scales},
                 {"a", a}, {"out", out}}, shape);
            require_kernel(n_rows > 0 && k > 0 && (k % 16) == 0,
                           "cosmos3_reasoner_gemv_w4a16_bf16",
                           "n_rows must be positive and k must be a positive multiple of 16",
                           shape);
            flash_rt::kernels::cosmos3_reasoner_gemv_w4a16_bf16(
                reinterpret_cast<const uint8_t*>(w_packed),
                reinterpret_cast<const __nv_bfloat16*>(w_scales),
                reinterpret_cast<const __nv_bfloat16*>(a),
                reinterpret_cast<__nv_bfloat16*>(out),
                n_rows, k, to_stream(stream));
        },
        py::arg("w_packed"), py::arg("w_scales"), py::arg("a"), py::arg("out"),
        py::arg("n_rows"), py::arg("k"), py::arg("stream") = 0);
#endif

#ifdef FLASHRT_HAVE_COSMOS3_EDGE
    m.def("cosmos3_edge_qk_norm_rope_strided_bf16",
        [](uintptr_t q_in, uintptr_t k_in, uintptr_t q_weight, uintptr_t k_weight,
           uintptr_t cos, uintptr_t sin, uintptr_t q_out, uintptr_t k_out,
           int rows, int q_heads, int k_heads, int q_in_row_stride, int k_in_row_stride,
           float eps, uintptr_t stream) {
            const auto shape = kernel_shape({{"rows", rows}, {"q_heads", q_heads},
                                             {"k_heads", k_heads},
                                             {"q_in_row_stride", q_in_row_stride},
                                             {"k_in_row_stride", k_in_row_stride}});
            require_kernel_ptrs("cosmos3_edge_qk_norm_rope_strided_bf16",
                {{"q_in", q_in}, {"k_in", k_in}, {"q_weight", q_weight},
                 {"k_weight", k_weight}, {"cos", cos}, {"sin", sin},
                 {"q_out", q_out}, {"k_out", k_out}}, shape);
            require_kernel(rows > 0 && q_heads > 0 && k_heads > 0 &&
                           q_in_row_stride >= q_heads * 128 &&
                           k_in_row_stride >= k_heads * 128,
                           "cosmos3_edge_qk_norm_rope_strided_bf16",
                           "rows/head counts must be positive and row strides must cover 128 values per head",
                           shape);
            require_kernel(std::isfinite(eps) && eps > 0.0f,
                           "cosmos3_edge_qk_norm_rope_strided_bf16",
                           "eps must be finite and positive", shape);
            flash_rt::kernels::cosmos3_edge_qk_norm_rope_strided_bf16(
                reinterpret_cast<const __nv_bfloat16*>(q_in),
                reinterpret_cast<const __nv_bfloat16*>(k_in),
                reinterpret_cast<const __nv_bfloat16*>(q_weight),
                reinterpret_cast<const __nv_bfloat16*>(k_weight),
                reinterpret_cast<const __nv_bfloat16*>(cos),
                reinterpret_cast<const __nv_bfloat16*>(sin),
                reinterpret_cast<__nv_bfloat16*>(q_out),
                reinterpret_cast<__nv_bfloat16*>(k_out),
                rows, q_heads, k_heads, q_in_row_stride, k_in_row_stride, eps,
                to_stream(stream));
        },
        py::arg("q_in"), py::arg("k_in"), py::arg("q_weight"), py::arg("k_weight"),
        py::arg("cos"), py::arg("sin"), py::arg("q_out"), py::arg("k_out"),
        py::arg("rows"), py::arg("q_heads"), py::arg("k_heads"),
        py::arg("q_in_row_stride"), py::arg("k_in_row_stride"),
        py::arg("eps"), py::arg("stream") = 0);

    m.def("cosmos3_edge_relu2_to_fp8_static_bf16",
        [](uintptr_t x, uintptr_t out, uintptr_t d_scale, int numel, uintptr_t stream) {
            const auto shape = kernel_shape({{"numel", numel}});
            require_kernel_ptrs("cosmos3_edge_relu2_to_fp8_static_bf16",
                                {{"x", x}, {"out", out}, {"d_scale", d_scale}}, shape);
            require_kernel(numel > 0 && (numel % 2) == 0,
                           "cosmos3_edge_relu2_to_fp8_static_bf16",
                           "numel must be a positive even number", shape);
            flash_rt::kernels::cosmos3_edge_relu2_to_fp8_static_bf16(
                reinterpret_cast<const __nv_bfloat16*>(x),
                reinterpret_cast<__nv_fp8_e4m3*>(out),
                reinterpret_cast<const float*>(d_scale),
                numel,
                to_stream(stream));
        },
        py::arg("x"), py::arg("out"), py::arg("d_scale"),
        py::arg("numel"), py::arg("stream") = 0);

    m.def("cosmos3_edge_copy_action_tail_f32_to_bf16",
        [](uintptr_t flat_noise, uintptr_t action, int flat_dim, int action_numel, uintptr_t stream) {
            const auto shape = kernel_shape({{"flat_dim", flat_dim}, {"action_numel", action_numel}});
            require_kernel_ptrs("cosmos3_edge_copy_action_tail_f32_to_bf16",
                                {{"flat_noise", flat_noise}, {"action", action}}, shape);
            require_kernel(flat_dim > 0 && action_numel > 0 && action_numel <= flat_dim,
                           "cosmos3_edge_copy_action_tail_f32_to_bf16",
                           "require 0 < action_numel <= flat_dim", shape);
            flash_rt::kernels::cosmos3_edge_copy_action_tail_f32_to_bf16(
                reinterpret_cast<const float*>(flat_noise),
                reinterpret_cast<__nv_bfloat16*>(action),
                flat_dim,
                action_numel,
                to_stream(stream));
        },
        py::arg("flat_noise"), py::arg("action"), py::arg("flat_dim"),
        py::arg("action_numel"), py::arg("stream") = 0);

    m.def("cosmos3_edge_add_action_bias_timestep_bf16",
        [](uintptr_t x, uintptr_t static_bias, uintptr_t timestep, int rows, int hidden, uintptr_t stream) {
            const auto shape = kernel_shape({{"rows", rows}, {"hidden", hidden}});
            require_kernel_ptrs("cosmos3_edge_add_action_bias_timestep_bf16",
                                {{"x", x}, {"static_bias", static_bias},
                                 {"timestep", timestep}}, shape);
            require_kernel(rows > 0 && hidden > 0,
                           "cosmos3_edge_add_action_bias_timestep_bf16",
                           "rows and hidden must be positive", shape);
            flash_rt::kernels::cosmos3_edge_add_action_bias_timestep_bf16(
                reinterpret_cast<__nv_bfloat16*>(x),
                reinterpret_cast<const __nv_bfloat16*>(static_bias),
                reinterpret_cast<const __nv_bfloat16*>(timestep),
                rows,
                hidden,
                to_stream(stream));
        },
        py::arg("x"), py::arg("static_bias"), py::arg("timestep"),
        py::arg("rows"), py::arg("hidden"), py::arg("stream") = 0);

    m.def("cosmos3_edge_add_bf16",
        [](uintptr_t a, uintptr_t b, uintptr_t out, int numel, uintptr_t stream) {
            const auto shape = kernel_shape({{"numel", numel}});
            require_kernel_ptrs("cosmos3_edge_add_bf16",
                                {{"a", a}, {"b", b}, {"out", out}}, shape);
            require_kernel(numel > 0, "cosmos3_edge_add_bf16",
                           "numel must be positive", shape);
            flash_rt::kernels::cosmos3_edge_add_bf16(
                reinterpret_cast<const __nv_bfloat16*>(a),
                reinterpret_cast<const __nv_bfloat16*>(b),
                reinterpret_cast<__nv_bfloat16*>(out),
                numel,
                to_stream(stream));
        },
        py::arg("a"), py::arg("b"), py::arg("out"), py::arg("numel"),
        py::arg("stream") = 0);

    m.def("cosmos3_edge_avgdown3d_bf16",
        [](uintptr_t x, uintptr_t out, int b, int c, int t, int h, int w,
           int out_c, int factor_t, int factor_s, int group_size, uintptr_t stream) {
            const auto shape = kernel_shape({{"b", b}, {"c", c}, {"t", t},
                                             {"h", h}, {"w", w}, {"out_c", out_c},
                                             {"factor_t", factor_t}, {"factor_s", factor_s},
                                             {"group_size", group_size}});
            require_kernel_ptrs("cosmos3_edge_avgdown3d_bf16",
                                {{"x", x}, {"out", out}}, shape);
            require_kernel(b > 0 && c > 0 && t > 0 && h > 0 && w > 0 &&
                           out_c > 0 && factor_t > 0 && factor_s > 0 && group_size > 0,
                           "cosmos3_edge_avgdown3d_bf16",
                           "all dimensions and factors must be positive", shape);
            const long long factor = static_cast<long long>(factor_t) * factor_s * factor_s;
            require_kernel(static_cast<long long>(c) * factor ==
                               static_cast<long long>(out_c) * group_size &&
                           (h % factor_s) == 0 && (w % factor_s) == 0,
                           "cosmos3_edge_avgdown3d_bf16",
                           "channel packing must match and spatial dimensions must be divisible by factor_s",
                           shape);
            flash_rt::kernels::cosmos3_edge_avgdown3d_bf16(
                reinterpret_cast<const __nv_bfloat16*>(x),
                reinterpret_cast<__nv_bfloat16*>(out),
                b,
                c,
                t,
                h,
                w,
                out_c,
                factor_t,
                factor_s,
                group_size,
                to_stream(stream));
        },
        py::arg("x"), py::arg("out"), py::arg("b"), py::arg("c"),
        py::arg("t"), py::arg("h"), py::arg("w"), py::arg("out_c"),
        py::arg("factor_t"), py::arg("factor_s"), py::arg("group_size"),
        py::arg("stream") = 0);

    m.def("cosmos3_edge_unipc_step_f32_bf16",
        [](uintptr_t sample, uintptr_t velocity, uintptr_t prev_m1,
           uintptr_t prev_m2, uintptr_t prev_last_sample, uintptr_t next_sample,
           uintptr_t current_m, uintptr_t current_last_sample, int numel,
           float sigma, int corrector_order, int predictor_order,
           float c_sample, float c_last, float c_prev_m1, float c_prev_m2,
           float c_curr_m, float p_sample, float p_curr_m, float p_prev_m1,
           uintptr_t stream) {
            const auto shape = kernel_shape({{"numel", numel},
                                             {"corrector_order", corrector_order},
                                             {"predictor_order", predictor_order}});
            require_kernel_ptrs("cosmos3_edge_unipc_step_f32_bf16",
                {{"sample", sample}, {"velocity", velocity}, {"next_sample", next_sample},
                 {"current_m", current_m}, {"current_last_sample", current_last_sample}}, shape);
            require_kernel(numel > 0 && corrector_order >= 0 && corrector_order <= 2 &&
                           predictor_order >= 1 && predictor_order <= 2,
                           "cosmos3_edge_unipc_step_f32_bf16",
                           "numel must be positive; corrector_order must be 0..2 and predictor_order 1..2",
                           shape);
            if (corrector_order >= 1 || predictor_order >= 2) {
                require_kernel_ptrs("cosmos3_edge_unipc_step_f32_bf16",
                                    {{"prev_m1", prev_m1}}, shape);
            }
            if (corrector_order >= 1) {
                require_kernel_ptrs("cosmos3_edge_unipc_step_f32_bf16",
                                    {{"prev_last_sample", prev_last_sample}}, shape);
            }
            if (corrector_order >= 2) {
                require_kernel_ptrs("cosmos3_edge_unipc_step_f32_bf16",
                                    {{"prev_m2", prev_m2}}, shape);
            }
            require_kernel(std::isfinite(sigma) && std::isfinite(c_sample) &&
                           std::isfinite(c_last) && std::isfinite(c_prev_m1) &&
                           std::isfinite(c_prev_m2) && std::isfinite(c_curr_m) &&
                           std::isfinite(p_sample) && std::isfinite(p_curr_m) &&
                           std::isfinite(p_prev_m1),
                           "cosmos3_edge_unipc_step_f32_bf16",
                           "scheduler coefficients must be finite", shape);
            flash_rt::kernels::cosmos3_edge_unipc_step_f32_bf16(
                reinterpret_cast<const float*>(sample),
                reinterpret_cast<const __nv_bfloat16*>(velocity),
                reinterpret_cast<const float*>(prev_m1),
                reinterpret_cast<const float*>(prev_m2),
                reinterpret_cast<const float*>(prev_last_sample),
                reinterpret_cast<float*>(next_sample),
                reinterpret_cast<float*>(current_m),
                reinterpret_cast<float*>(current_last_sample),
                numel,
                sigma,
                corrector_order,
                predictor_order,
                c_sample,
                c_last,
                c_prev_m1,
                c_prev_m2,
                c_curr_m,
                p_sample,
                p_curr_m,
                p_prev_m1,
                to_stream(stream));
        },
        py::arg("sample"), py::arg("velocity"), py::arg("prev_m1"),
        py::arg("prev_m2"), py::arg("prev_last_sample"), py::arg("next_sample"),
        py::arg("current_m"), py::arg("current_last_sample"), py::arg("numel"),
        py::arg("sigma"), py::arg("corrector_order"), py::arg("predictor_order"),
        py::arg("c_sample"), py::arg("c_last"), py::arg("c_prev_m1"),
        py::arg("c_prev_m2"), py::arg("c_curr_m"), py::arg("p_sample"),
        py::arg("p_curr_m"), py::arg("p_prev_m1"), py::arg("stream") = 0);
#endif

#ifdef FLASHRT_HAVE_QWEN36_KERNELS
    m.def("qwen36_embedding_lookup_bf16",
        [](uintptr_t token_ids, uintptr_t embed, uintptr_t out,
           int rows, int hidden, uintptr_t stream) {
            flash_rt::kernels::qwen36_embedding_lookup_bf16(
                reinterpret_cast<const int64_t*>(token_ids),
                reinterpret_cast<const __nv_bfloat16*>(embed),
                reinterpret_cast<__nv_bfloat16*>(out),
                rows, hidden, to_stream(stream));
        },
        py::arg("token_ids"), py::arg("embed"), py::arg("out"),
        py::arg("rows"), py::arg("hidden"), py::arg("stream") = 0);

    m.def("qwen36_partial_rope_qk_bf16",
        [](uintptr_t q_in, uintptr_t k_in, uintptr_t cos, uintptr_t sin,
           uintptr_t q_out, uintptr_t k_out, int rows, int q_heads,
           int k_heads, int head_dim, int rope_dim, uintptr_t stream) {
            flash_rt::kernels::qwen36_partial_rope_qk_bf16(
                reinterpret_cast<const __nv_bfloat16*>(q_in),
                reinterpret_cast<const __nv_bfloat16*>(k_in),
                reinterpret_cast<const __nv_bfloat16*>(cos),
                reinterpret_cast<const __nv_bfloat16*>(sin),
                reinterpret_cast<__nv_bfloat16*>(q_out),
                reinterpret_cast<__nv_bfloat16*>(k_out),
                rows, q_heads, k_heads, head_dim, rope_dim,
                to_stream(stream));
        },
        py::arg("q_in"), py::arg("k_in"), py::arg("cos"), py::arg("sin"),
        py::arg("q_out"), py::arg("k_out"), py::arg("rows"),
        py::arg("q_heads"), py::arg("k_heads"), py::arg("head_dim"),
        py::arg("rope_dim"), py::arg("stream") = 0);

    m.def("qwen36_tq_prepare_scalars",
        [](uintptr_t k_norm, uintptr_t k_rnorm, uintptr_t v_norm,
           uintptr_t norm_k, uintptr_t coef_rnorm, uintptr_t norm_v,
           int n, float coef, uintptr_t stream) {
            flash_rt::kernels::qwen36_tq_prepare_scalars(
                reinterpret_cast<const __half*>(k_norm),
                reinterpret_cast<const __half*>(k_rnorm),
                reinterpret_cast<const __half*>(v_norm),
                reinterpret_cast<float*>(norm_k),
                reinterpret_cast<float*>(coef_rnorm),
                reinterpret_cast<float*>(norm_v),
                n, coef, to_stream(stream));
        },
        py::arg("k_norm"), py::arg("k_rnorm"), py::arg("v_norm"),
        py::arg("norm_k"), py::arg("coef_rnorm"), py::arg("norm_v"),
        py::arg("n"), py::arg("coef"), py::arg("stream") = 0);

    m.def("qwen36_argmax_bf16",
        [](uintptr_t logits, uintptr_t argmax_out,
           int rows, int vocab, uintptr_t stream) {
            flash_rt::kernels::qwen36_argmax_bf16(
                reinterpret_cast<const __nv_bfloat16*>(logits),
                reinterpret_cast<int64_t*>(argmax_out),
                rows, vocab, to_stream(stream));
        },
        py::arg("logits"), py::arg("argmax_out"),
        py::arg("rows"), py::arg("vocab"), py::arg("stream") = 0);

    m.def("qwen36_spec_accept_greedy_bf16",
        [](uintptr_t logits, uintptr_t drafts, uintptr_t argmax_out,
           uintptr_t accept_n, int rows, int vocab, int spec_k,
           uintptr_t stream) {
            flash_rt::kernels::qwen36_spec_accept_greedy_bf16(
                reinterpret_cast<const __nv_bfloat16*>(logits),
                reinterpret_cast<const int64_t*>(drafts),
                reinterpret_cast<int64_t*>(argmax_out),
                reinterpret_cast<int*>(accept_n),
                rows, vocab, spec_k, to_stream(stream));
        },
        py::arg("logits"), py::arg("drafts"), py::arg("argmax_out"),
        py::arg("accept_n"), py::arg("rows"), py::arg("vocab"),
        py::arg("spec_k"), py::arg("stream") = 0);

    m.def("qwen36_spec_accept_partitioned_bf16",
        [](uintptr_t logits, uintptr_t drafts, uintptr_t argmax_out,
           uintptr_t accept_n, uintptr_t partial_vals,
           uintptr_t partial_idx, int rows, int vocab, int spec_k,
           int parts, uintptr_t stream) {
            flash_rt::kernels::qwen36_spec_accept_partitioned_bf16(
                reinterpret_cast<const __nv_bfloat16*>(logits),
                reinterpret_cast<const int64_t*>(drafts),
                reinterpret_cast<int64_t*>(argmax_out),
                reinterpret_cast<int*>(accept_n),
                reinterpret_cast<float*>(partial_vals),
                reinterpret_cast<int*>(partial_idx),
                rows, vocab, spec_k, parts, to_stream(stream));
        },
        py::arg("logits"), py::arg("drafts"), py::arg("argmax_out"),
        py::arg("accept_n"), py::arg("partial_vals"),
        py::arg("partial_idx"), py::arg("rows"), py::arg("vocab"),
        py::arg("spec_k"), py::arg("parts"), py::arg("stream") = 0);
#endif  // FLASHRT_HAVE_QWEN36_KERNELS (qwen36_misc)

    // Phase 4.3 — SiLU-gate elementwise multiply for Qwen3.6 SwiGLU MLP.
    // out[i] = silu(gate[i]) * up[i], bf16 in/out, fp32 internal.
    // Replaces the F.silu(gate) * up Python composite (2 allocs/call).
    m.def("silu_mul_qwen36_bf16",
        [](uintptr_t gate, uintptr_t up, uintptr_t out,
           int n, uintptr_t stream) {
            flash_rt::kernels::silu_mul_qwen36_bf16(
                reinterpret_cast<const __nv_bfloat16*>(gate),
                reinterpret_cast<const __nv_bfloat16*>(up),
                reinterpret_cast<__nv_bfloat16*>(out),
                n, to_stream(stream));
        },
        py::arg("gate"), py::arg("up"), py::arg("out"),
        py::arg("n"), py::arg("stream") = 0);

    // Framework-free elementwise activations (shared hot path).
    m.def("silu_bf16",
        [](uintptr_t x, int n, uintptr_t stream) {
            flash_rt::kernels::silu_bf16(
                reinterpret_cast<__nv_bfloat16*>(x), n, to_stream(stream));
        },
        py::arg("x"), py::arg("n"), py::arg("stream") = 0);

    m.def("gelu_erf_bf16",
        [](uintptr_t x, int n, uintptr_t stream) {
            flash_rt::kernels::gelu_erf_bf16(
                reinterpret_cast<__nv_bfloat16*>(x), n, to_stream(stream));
        },
        py::arg("x"), py::arg("n"), py::arg("stream") = 0);

    m.def("silu_mul_merged_bf16",
        [](uintptr_t merged, uintptr_t out,
           int seq, int half_dim, uintptr_t stream) {
            flash_rt::kernels::silu_mul_merged_bf16(
                reinterpret_cast<const __nv_bfloat16*>(merged),
                reinterpret_cast<__nv_bfloat16*>(out),
                seq, half_dim, to_stream(stream));
        },
        py::arg("merged"), py::arg("out"),
        py::arg("seq"), py::arg("half_dim"), py::arg("stream") = 0);

    // HF-parity BF16 RMSNorm / q-k RMSNorm + RoPE / SiLU gate: same rounding
    // points and fp32 reduction order as PyTorch eager, so outputs equal the
    // HuggingFace reference bit for bit. torch_reduce: 0 = PyTorch <= 2.9,
    // 1 = PyTorch >= 2.10 reduction tree. `pdl` launches with programmatic
    // stream serialization (SM90+; pass false on SM8x).
    m.def("rms_norm_hf_bf16",
        [](uintptr_t x, uintptr_t weight, uintptr_t out, int rows, int dim,
           float eps, int torch_reduce, bool pdl, uintptr_t stream) {
            flash_rt::kernels::rms_norm_hf_bf16(
                typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(weight),
                typed_ptr<__nv_bfloat16>(out), rows, dim, eps, torch_reduce,
                pdl, to_stream(stream));
        },
        py::arg("x"), py::arg("weight"), py::arg("out"), py::arg("rows"),
        py::arg("dim"), py::arg("eps"), py::arg("torch_reduce"),
        py::arg("pdl") = false, py::arg("stream") = 0,
        "w * bf16(x * rsqrt(mean(x^2) + eps)) per row, torch's reduction "
        "order. dim % 4 == 0 and dim > 128; out must not alias x.");

    m.def("residual_add_rms_norm_hf_bf16",
        [](uintptr_t residual, uintptr_t delta, uintptr_t weight, uintptr_t out,
           int rows, int dim, float eps, int torch_reduce, bool pdl,
           uintptr_t stream) {
            flash_rt::kernels::residual_add_rms_norm_hf_bf16(
                typed_ptr<__nv_bfloat16>(residual),
                typed_ptr<__nv_bfloat16>(delta),
                typed_ptr<__nv_bfloat16>(weight),
                typed_ptr<__nv_bfloat16>(out), rows, dim, eps, torch_reduce,
                pdl, to_stream(stream));
        },
        py::arg("residual"), py::arg("delta"), py::arg("weight"),
        py::arg("out"), py::arg("rows"), py::arg("dim"), py::arg("eps"),
        py::arg("torch_reduce"), py::arg("pdl") = false, py::arg("stream") = 0,
        "residual = bf16(residual + delta) in place, then "
        "out = rms_norm_hf_bf16(residual).");

    m.def("qk_rms_norm_rope_hf_bf16",
        [](uintptr_t q, long long q_row_stride, int q_heads,
           uintptr_t k, long long k_row_stride, int k_heads,
           uintptr_t q_weight, uintptr_t k_weight,
           uintptr_t cos_half, uintptr_t sin_half,
           int seq, int head_dim, float eps, int torch_reduce, bool pdl,
           uintptr_t stream) {
            flash_rt::kernels::qk_rms_norm_rope_hf_bf16(
                typed_ptr<__nv_bfloat16>(q), q_row_stride, q_heads,
                typed_ptr<__nv_bfloat16>(k), k_row_stride, k_heads,
                typed_ptr<__nv_bfloat16>(q_weight),
                typed_ptr<__nv_bfloat16>(k_weight),
                typed_ptr<__nv_bfloat16>(cos_half),
                typed_ptr<__nv_bfloat16>(sin_half),
                seq, head_dim, eps, torch_reduce, pdl, to_stream(stream));
        },
        py::arg("q"), py::arg("q_row_stride"), py::arg("q_heads"),
        py::arg("k"), py::arg("k_row_stride"), py::arg("k_heads"),
        py::arg("q_weight"), py::arg("k_weight"),
        py::arg("cos_half"), py::arg("sin_half"),
        py::arg("seq"), py::arg("head_dim"), py::arg("eps"),
        py::arg("torch_reduce"), py::arg("pdl") = false, py::arg("stream") = 0,
        "Per-head RMSNorm then rotate-half RoPE over q and k, in place, "
        "head_dim 128; cos_half/sin_half are [seq, head_dim / 2] bf16.");

    m.def("bf16_matmul_cublaslt_ref_bf16",
        [](uintptr_t x, uintptr_t W, uintptr_t out, int M, int N, int K,
           bool tuned, uintptr_t stream) {
            flash_rt::kernels::bf16_matmul_cublaslt_ref_bf16(
                typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(W),
                typed_ptr<__nv_bfloat16>(out), M, N, K, tuned,
                to_stream(stream));
        },
        py::arg("x"), py::arg("W"), py::arg("out"), py::arg("M"), py::arg("N"),
        py::arg("K"), py::arg("tuned") = false, py::arg("stream") = 0,
        "out[M,N] = x[M,K] @ W[N,K]^T on cuBLASLt's heuristic first choice -- "
        "the algorithm torch's matmul runs, so its bits. tuned=True may run a "
        "faster candidate that matched the first choice on random probe "
        "operands (an empirical check, not a guarantee).");

    m.def("silu_mul_hf_bf16",
        [](uintptr_t gate, uintptr_t up, uintptr_t out, long long n, bool pdl,
           uintptr_t stream) {
            flash_rt::kernels::silu_mul_hf_bf16(
                typed_ptr<__nv_bfloat16>(gate), typed_ptr<__nv_bfloat16>(up),
                typed_ptr<__nv_bfloat16>(out), n, pdl, to_stream(stream));
        },
        py::arg("gate"), py::arg("up"), py::arg("out"), py::arg("n"),
        py::arg("pdl") = false, py::arg("stream") = 0,
        "out = bf16(bf16(silu(gate)) * up); n % 8 == 0, 16-byte aligned, "
        "out may alias gate.");

    m.def("sigmoid_mul_qwen36_bf16",
        [](uintptr_t gate, uintptr_t x, uintptr_t out,
           int n, uintptr_t stream) {
            flash_rt::kernels::sigmoid_mul_qwen36_bf16(
                reinterpret_cast<const __nv_bfloat16*>(gate),
                reinterpret_cast<const __nv_bfloat16*>(x),
                reinterpret_cast<__nv_bfloat16*>(out),
                n, to_stream(stream));
        },
        py::arg("gate"), py::arg("x"), py::arg("out"),
        py::arg("n"), py::arg("stream") = 0);

    // Fused RMSNorm + weight + silu(gate) for Qwen3.6 linear-attn output.
#ifdef FLASHRT_HAVE_QWEN36_KERNELS
    m.def("rms_norm_gated_silu_qwen36_bf16",
        [](uintptr_t x, uintptr_t gate, uintptr_t weight, uintptr_t out,
           int M, int dim, float eps, uintptr_t stream) {
            flash_rt::kernels::rms_norm_gated_silu_qwen36_bf16(
                to_ptr(x), to_ptr(gate), to_ptr(weight), to_ptr(out),
                M, dim, eps, to_stream(stream));
        },
        py::arg("x"), py::arg("gate"), py::arg("weight"), py::arg("out"),
        py::arg("M"), py::arg("dim"), py::arg("eps") = 1e-6f,
        py::arg("stream") = 0);

    // Phase 3.3 — Gated DeltaNet recurrent (single-token decode).
    m.def("gated_deltanet_recurrent_qwen36_bf16",
        [](uintptr_t q, uintptr_t k, uintptr_t v,
           uintptr_t g, uintptr_t beta,
           uintptr_t state, uintptr_t out,
           int B, int num_v_heads, int head_k_dim, int head_v_dim,
           bool use_qk_l2norm, uintptr_t stream) {
            flash_rt::kernels::gated_deltanet_recurrent_qwen36_bf16(
                to_ptr(q), to_ptr(k), to_ptr(v),
                to_ptr(g), to_ptr(beta),
                to_ptr(state), to_ptr(out),
                B, num_v_heads, head_k_dim, head_v_dim,
                use_qk_l2norm, to_stream(stream));
        },
        py::arg("q"), py::arg("k"), py::arg("v"),
        py::arg("g"), py::arg("beta"),
        py::arg("state"), py::arg("out"),
        py::arg("B"), py::arg("num_v_heads"),
        py::arg("head_k_dim"), py::arg("head_v_dim"),
        py::arg("use_qk_l2norm") = true, py::arg("stream") = 0);

    m.def("gated_deltanet_recurrent_edge_qwen36_bf16",
        [](uintptr_t q, uintptr_t k, uintptr_t v,
           uintptr_t g, uintptr_t beta,
           uintptr_t state, uintptr_t out,
           int B, int num_v_heads, int head_k_dim, int head_v_dim,
           bool use_qk_l2norm, uintptr_t stream) {
            const int rc =
                flash_rt::kernels::gated_deltanet_recurrent_edge_qwen36_bf16(
                    to_ptr(q), to_ptr(k), to_ptr(v),
                    to_ptr(g), to_ptr(beta),
                    to_ptr(state), to_ptr(out),
                    B, num_v_heads, head_k_dim, head_v_dim,
                    use_qk_l2norm, to_stream(stream));
            if (rc != 0) {
                throw std::runtime_error(
                    "gated_deltanet_recurrent_edge_qwen36_bf16 failed with "
                    + std::to_string(rc) + " for B=" + std::to_string(B)
                    + " num_v_heads=" + std::to_string(num_v_heads)
                    + " head_k_dim=" + std::to_string(head_k_dim)
                    + " head_v_dim=" + std::to_string(head_v_dim)
                    + " (this entry supports head dims of 128 only)");
            }
        },
        py::arg("q"), py::arg("k"), py::arg("v"),
        py::arg("g"), py::arg("beta"),
        py::arg("state"), py::arg("out"),
        py::arg("B"), py::arg("num_v_heads"),
        py::arg("head_k_dim"), py::arg("head_v_dim"),
        py::arg("use_qk_l2norm") = true, py::arg("stream") = 0);

    // In/out-state variant for K-iter chained per-step save (A2c-3).
    m.def("gated_deltanet_recurrent_inout_qwen36_bf16",
        [](uintptr_t q, uintptr_t k, uintptr_t v,
           uintptr_t g, uintptr_t beta,
           uintptr_t state_in, uintptr_t state_out, uintptr_t out,
           int B, int num_v_heads, int head_k_dim, int head_v_dim,
           bool use_qk_l2norm, uintptr_t stream) {
            flash_rt::kernels::gated_deltanet_recurrent_inout_qwen36_bf16(
                to_ptr(q), to_ptr(k), to_ptr(v),
                to_ptr(g), to_ptr(beta),
                to_ptr(state_in), to_ptr(state_out), to_ptr(out),
                B, num_v_heads, head_k_dim, head_v_dim,
                use_qk_l2norm, to_stream(stream));
        },
        py::arg("q"), py::arg("k"), py::arg("v"),
        py::arg("g"), py::arg("beta"),
        py::arg("state_in"), py::arg("state_out"), py::arg("out"),
        py::arg("B"), py::arg("num_v_heads"),
        py::arg("head_k_dim"), py::arg("head_v_dim"),
        py::arg("use_qk_l2norm") = true, py::arg("stream") = 0);

    // FP32-state variant (Thor K-row no-LSB-jitter path).
    m.def("gated_deltanet_recurrent_qwen36_f32state_bf16io",
        [](uintptr_t q, uintptr_t k, uintptr_t v,
           uintptr_t g, uintptr_t beta,
           uintptr_t state_f32, uintptr_t out,
           int B, int num_v_heads, int head_k_dim, int head_v_dim,
           bool use_qk_l2norm, uintptr_t stream) {
            flash_rt::kernels::gated_deltanet_recurrent_qwen36_f32state_bf16io(
                to_ptr(q), to_ptr(k), to_ptr(v),
                to_ptr(g), to_ptr(beta),
                to_ptr(state_f32), to_ptr(out),
                B, num_v_heads, head_k_dim, head_v_dim,
                use_qk_l2norm, to_stream(stream));
        },
        py::arg("q"), py::arg("k"), py::arg("v"),
        py::arg("g"), py::arg("beta"),
        py::arg("state_f32"), py::arg("out"),
        py::arg("B"), py::arg("num_v_heads"),
        py::arg("head_k_dim"), py::arg("head_v_dim"),
        py::arg("use_qk_l2norm") = true, py::arg("stream") = 0);

    m.def("gated_deltanet_chunk_qwen36_bf16",
        [](uintptr_t q, uintptr_t k, uintptr_t v,
           uintptr_t g, uintptr_t beta,
           uintptr_t state, uintptr_t out,
           int S, int num_v_heads, int head_k_dim, int head_v_dim,
           bool use_qk_l2norm, uintptr_t stream) {
            flash_rt::kernels::gated_deltanet_chunk_qwen36_bf16(
                to_ptr(q), to_ptr(k), to_ptr(v),
                to_ptr(g), to_ptr(beta),
                to_ptr(state), to_ptr(out),
                S, num_v_heads, head_k_dim, head_v_dim,
                use_qk_l2norm, to_stream(stream));
        },
        py::arg("q"), py::arg("k"), py::arg("v"),
        py::arg("g"), py::arg("beta"),
        py::arg("state"), py::arg("out"),
        py::arg("S"), py::arg("num_v_heads"),
        py::arg("head_k_dim"), py::arg("head_v_dim"),
        py::arg("use_qk_l2norm") = true, py::arg("stream") = 0);

    m.def("gated_deltanet_chunk_smem_qwen36_bf16",
        [](uintptr_t q, uintptr_t k, uintptr_t v,
           uintptr_t g, uintptr_t beta,
           uintptr_t state, uintptr_t out,
           int S, int num_v_heads, int head_k_dim, int head_v_dim,
           bool use_qk_l2norm, uintptr_t stream) {
            flash_rt::kernels::gated_deltanet_chunk_smem_qwen36_bf16(
                to_ptr(q), to_ptr(k), to_ptr(v),
                to_ptr(g), to_ptr(beta),
                to_ptr(state), to_ptr(out),
                S, num_v_heads, head_k_dim, head_v_dim,
                use_qk_l2norm, to_stream(stream));
        },
        py::arg("q"), py::arg("k"), py::arg("v"),
        py::arg("g"), py::arg("beta"),
        py::arg("state"), py::arg("out"),
        py::arg("S"), py::arg("num_v_heads"),
        py::arg("head_k_dim"), py::arg("head_v_dim"),
        py::arg("use_qk_l2norm") = true, py::arg("stream") = 0);

    m.def("qwen36_lin_split_qkv_broadcast_bf16",
        [](uintptr_t conv_out, uintptr_t q48,
           uintptr_t k48, uintptr_t v48,
           int S, uintptr_t stream) {
            flash_rt::kernels::qwen36_lin_split_qkv_broadcast_bf16(
                to_ptr(conv_out), to_ptr(q48),
                to_ptr(k48), to_ptr(v48),
                S, to_stream(stream));
        },
        py::arg("conv_out"), py::arg("q48"),
        py::arg("k48"), py::arg("v48"),
        py::arg("S"), py::arg("stream") = 0);

    m.def("qwen36_lin_split_qkv_gqa_bf16",
        [](uintptr_t conv_out, uintptr_t q16,
           uintptr_t k16, uintptr_t v48,
           int S, uintptr_t stream) {
            flash_rt::kernels::qwen36_lin_split_qkv_gqa_bf16(
                to_ptr(conv_out), to_ptr(q16),
                to_ptr(k16), to_ptr(v48),
                S, to_stream(stream));
        },
        py::arg("conv_out"), py::arg("q16"),
        py::arg("k16"), py::arg("v48"),
        py::arg("S"), py::arg("stream") = 0);

    m.def("qwen36_split_q_gate_bf16",
        [](uintptr_t q_proj, uintptr_t q_pre,
           uintptr_t gate, int S, uintptr_t stream) {
            flash_rt::kernels::qwen36_split_q_gate_bf16(
                to_ptr(q_proj), to_ptr(q_pre), to_ptr(gate),
                S, to_stream(stream));
        },
        py::arg("q_proj"), py::arg("q_pre"), py::arg("gate"),
        py::arg("S"), py::arg("stream") = 0);
#endif  // FLASHRT_HAVE_QWEN36_KERNELS (gated_deltanet_qwen36 part 1)

#ifdef FLASHRT_HAVE_QWEN35MOE_CORE
    m.def("qwen35moe_lin_split_qkv_broadcast_bf16",
        [](uintptr_t conv_out, uintptr_t q32,
           uintptr_t k32, uintptr_t v32,
           int S, uintptr_t stream) {
            flash_rt::kernels::qwen35moe_lin_split_qkv_broadcast_bf16(
                to_ptr(conv_out), to_ptr(q32),
                to_ptr(k32), to_ptr(v32),
                S, to_stream(stream));
        },
        py::arg("conv_out"), py::arg("q32"),
        py::arg("k32"), py::arg("v32"),
        py::arg("S"), py::arg("stream") = 0);

    m.def("qwen35moe_split_q_gate_bf16",
        [](uintptr_t q_proj, uintptr_t q_pre,
           uintptr_t gate, int S, uintptr_t stream) {
            flash_rt::kernels::qwen35moe_split_q_gate_bf16(
                to_ptr(q_proj), to_ptr(q_pre), to_ptr(gate),
                S, to_stream(stream));
        },
        py::arg("q_proj"), py::arg("q_pre"), py::arg("gate"),
        py::arg("S"), py::arg("stream") = 0);

    m.def("bf16_matvec_sm120_bf16",
        [](uintptr_t x, uintptr_t W, uintptr_t out,
           int N, int K, uintptr_t stream) -> int {
            return flash_rt::kernels::bf16_matvec_sm120_bf16(
                to_ptr(x), to_ptr(W), to_ptr(out), N, K, to_stream(stream));
        },
        py::arg("x"), py::arg("W"), py::arg("out"),
        py::arg("N"), py::arg("K"), py::arg("stream") = 0);

    m.def("moe_weighted_sum_sm120_bf16",
        [](uintptr_t d_dn, uintptr_t rows, uintptr_t tw, uintptr_t out,
           int S, int TOPK, int HID, int dn_stride, uintptr_t stream) -> int {
            return flash_rt::kernels::moe_weighted_sum_sm120_bf16(
                to_ptr(d_dn), to_ptr(rows), to_ptr(tw), to_ptr(out),
                S, TOPK, HID, dn_stride, to_stream(stream));
        },
        py::arg("d_dn"), py::arg("rows"), py::arg("tw"), py::arg("out"),
        py::arg("S"), py::arg("TOPK"), py::arg("HID"), py::arg("dn_stride"),
        py::arg("stream") = 0);

    m.def("moe_router_topk_warp_sm120_bf16",
        [](uintptr_t logits, uintptr_t out_idx, uintptr_t out_val,
           int n_experts, int k, uintptr_t stream) {
            return flash_rt::kernels::moe_router_topk_warp_sm120_bf16(
                to_ptr(logits), to_ptr(out_idx), to_ptr(out_val),
                n_experts, k, to_stream(stream));
        },
        py::arg("logits"), py::arg("out_idx"), py::arg("out_val"),
        py::arg("n_experts"), py::arg("k"), py::arg("stream") = 0);

    m.def("moe_router_topk_sm120_bf16",
        [](uintptr_t logits, uintptr_t out_idx, uintptr_t out_val,
           int n_experts, int k, uintptr_t stream) -> int {
            return flash_rt::kernels::moe_router_topk_sm120_bf16(
                to_ptr(logits), to_ptr(out_idx), to_ptr(out_val),
                n_experts, k, to_stream(stream));
        },
        py::arg("logits"), py::arg("out_idx"), py::arg("out_val"),
        py::arg("n_experts"), py::arg("k"), py::arg("stream") = 0);

    m.def("silu_mul_sm120_bf16",
        [](uintptr_t g, uintptr_t u, uintptr_t out, int n,
           uintptr_t stream) -> int {
            return flash_rt::kernels::silu_mul_sm120_bf16(
                to_ptr(g), to_ptr(u), to_ptr(out), n, to_stream(stream));
        },
        py::arg("g"), py::arg("u"), py::arg("out"), py::arg("n"),
        py::arg("stream") = 0);

    m.def("sigmoid_mul_sm120_bf16",
        [](uintptr_t x, uintptr_t gate, uintptr_t out, int n,
           uintptr_t stream) -> int {
            return flash_rt::kernels::sigmoid_mul_sm120_bf16(
                to_ptr(x), to_ptr(gate), to_ptr(out), n, to_stream(stream));
        },
        py::arg("x"), py::arg("gate"), py::arg("out"), py::arg("n"),
        py::arg("stream") = 0);

    m.def("qwen35moe_e0m3_dequant_bf16",
        [](uintptr_t packed, uintptr_t scale, uintptr_t out,
           int rows, int cols, int group_size, float global_scale,
           uintptr_t stream) -> int {
            return flash_rt::kernels::qwen35moe_e0m3_dequant_bf16(
                to_ptr(packed), to_ptr(scale), to_ptr(out),
                rows, cols, group_size, global_scale, to_stream(stream));
        },
        py::arg("packed"), py::arg("scale"), py::arg("out"),
        py::arg("rows"), py::arg("cols"), py::arg("group_size"),
        py::arg("global_scale"), py::arg("stream") = 0);

    m.def("gdn_recurrent_seq_sm120_bf16",
        [](uintptr_t q, uintptr_t k, uintptr_t v, uintptr_t g, uintptr_t beta,
           uintptr_t state, uintptr_t out, int S, int num_v_heads,
           int head_dim, bool use_qk_l2norm, uintptr_t stream) -> int {
            return flash_rt::kernels::gdn_recurrent_seq_sm120_bf16(
                to_ptr(q), to_ptr(k), to_ptr(v), to_ptr(g), to_ptr(beta),
                to_ptr(state), to_ptr(out), S, num_v_heads, head_dim,
                use_qk_l2norm, to_stream(stream));
        },
        py::arg("q"), py::arg("k"), py::arg("v"), py::arg("g"), py::arg("beta"),
        py::arg("state"), py::arg("out"), py::arg("S"), py::arg("num_v_heads"),
        py::arg("head_dim"), py::arg("use_qk_l2norm") = true,
        py::arg("stream") = 0);

    m.def("moe_shared_gate_combine_edge_bf16",
        [](uintptr_t routed, uintptr_t shared, uintptr_t gate, uintptr_t out,
           int S, int dim, uintptr_t stream) {
            flash_rt::kernels::moe_shared_gate_combine_edge_bf16(
                to_ptr(routed), to_ptr(shared), to_ptr(gate), to_ptr(out),
                S, dim, to_stream(stream));
        },
        py::arg("routed"), py::arg("shared"), py::arg("gate"),
        py::arg("out"), py::arg("S"), py::arg("dim"),
        py::arg("stream") = 0);

    m.def("moe_route_prefill_bf16",
        [](uintptr_t logits, uintptr_t ti, uintptr_t tw, uintptr_t se,
           uintptr_t stok, uintptr_t inv, uintptr_t group_off, uintptr_t ws,
           int ws_bytes, int S, int n_experts, int topk,
           uintptr_t stream) -> int {
            return flash_rt::kernels::moe_route_prefill_bf16(
                to_ptr(logits), to_ptr(ti), to_ptr(tw), to_ptr(se),
                to_ptr(stok), to_ptr(inv), to_ptr(group_off), to_ptr(ws),
                ws_bytes, S, n_experts, topk, to_stream(stream));
        },
        py::arg("logits"), py::arg("ti"), py::arg("tw"), py::arg("se"),
        py::arg("stok"), py::arg("inv"), py::arg("group_off"), py::arg("ws"),
        py::arg("ws_bytes"), py::arg("S"), py::arg("n_experts"),
        py::arg("topk"), py::arg("stream") = 0);

    m.def("moe_route_prefill_workspace_bytes",
        [](int S, int topk, int n_experts) -> int {
            return flash_rt::kernels::moe_route_prefill_workspace_bytes(
                S, topk, n_experts);
        },
        py::arg("S"), py::arg("topk"), py::arg("n_experts"));

    m.def("moe_route_sfa_offsets",
        [](uintptr_t group_off, uintptr_t sfa_off, int n_experts, int n_col,
           uintptr_t stream) {
            flash_rt::kernels::moe_route_sfa_offsets(
                to_ptr(group_off), to_ptr(sfa_off), n_experts, n_col,
                to_stream(stream));
        },
        py::arg("group_off"), py::arg("sfa_off"), py::arg("n_experts"),
        py::arg("n_col"), py::arg("stream") = 0);

    m.def("causal_conv1d_qwen36_rows_hist_bf16",
        [](uintptr_t x, uintptr_t w, uintptr_t bias, uintptr_t hist,
           uintptr_t out, int B, int S, int conv_dim, int k, bool apply_silu,
           uintptr_t stream) {
            flash_rt::kernels::causal_conv1d_qwen36_rows_hist_bf16(
                to_ptr(x), to_ptr(w), to_ptr(bias), to_ptr(hist), to_ptr(out),
                B, S, conv_dim, k, apply_silu, to_stream(stream));
        },
        py::arg("x"), py::arg("w"), py::arg("bias"), py::arg("hist"),
        py::arg("out"), py::arg("B"), py::arg("S"), py::arg("conv_dim"),
        py::arg("k"), py::arg("apply_silu") = true, py::arg("stream") = 0);

    m.def("causal_conv1d_qwen36_rows_bf16",
        [](uintptr_t x, uintptr_t w, uintptr_t bias, uintptr_t out,
           int B, int S, int conv_dim, int k, bool apply_silu,
           uintptr_t stream) {
            flash_rt::kernels::causal_conv1d_qwen36_rows_bf16(
                to_ptr(x), to_ptr(w), to_ptr(bias), to_ptr(out),
                B, S, conv_dim, k, apply_silu, to_stream(stream));
        },
        py::arg("x"), py::arg("w"), py::arg("bias"), py::arg("out"),
        py::arg("B"), py::arg("S"), py::arg("conv_dim"), py::arg("k"),
        py::arg("apply_silu") = true, py::arg("stream") = 0);

    m.def("w4a16_mrows_edge_sm120_bf16",
        [](uintptr_t x, uintptr_t W, uintptr_t SFB, uintptr_t out,
           int M, int N, int K, double alpha, uintptr_t stream) -> int {
            return flash_rt::kernels::w4a16_mrows_edge_sm120_bf16(
                to_ptr(x), to_ptr(W), to_ptr(SFB), to_ptr(out),
                M, N, K, static_cast<float>(alpha), to_stream(stream));
        },
        py::arg("x"), py::arg("W"), py::arg("SFB"), py::arg("out"),
        py::arg("M"), py::arg("N"), py::arg("K"), py::arg("alpha"),
        py::arg("stream") = 0);

    m.def("gdn_wy_norm_pack_q_cumsum_edge_bf16",
        [](uintptr_t q, uintptr_t k, uintptr_t g, uintptr_t k_l2,
           uintptr_t q_pack, uintptr_t g_cumsum, int S, int num_k_heads,
           int num_v_heads, int head_dim, int qk_group, uintptr_t stream) {
            flash_rt::kernels::gdn_wy_norm_pack_q_cumsum_edge_bf16(
                to_ptr(q), to_ptr(k), to_ptr(g), to_ptr(k_l2),
                to_ptr(q_pack), to_ptr(g_cumsum), S, num_k_heads,
                num_v_heads, head_dim, qk_group, to_stream(stream));
        },
        py::arg("q"), py::arg("k"), py::arg("g"), py::arg("k_l2"),
        py::arg("q_pack"), py::arg("g_cumsum"), py::arg("S"),
        py::arg("num_k_heads"), py::arg("num_v_heads"), py::arg("head_dim"),
        py::arg("qk_group"), py::arg("stream") = 0);

    m.def("gdn_wy_pack_v_edge_bf16",
        [](uintptr_t v, uintptr_t v_pack, int S, int num_v_heads,
           int head_dim, uintptr_t stream) {
            flash_rt::kernels::gdn_wy_pack_v_edge_bf16(
                to_ptr(v), to_ptr(v_pack), S, num_v_heads, head_dim,
                to_stream(stream));
        },
        py::arg("v"), py::arg("v_pack"), py::arg("S"),
        py::arg("num_v_heads"), py::arg("head_dim"),
        py::arg("stream") = 0);
#endif  // FLASHRT_HAVE_QWEN35MOE_CORE

#ifdef FLASHRT_HAVE_QWEN35MOE_W4A16
    m.def("w4a16_matvec_sm120_bf16",
        [](uintptr_t x, uintptr_t W, uintptr_t sfb, uintptr_t out,
           int N, int K, float alpha, uintptr_t stream) -> int {
            return flash_rt::kernels::w4a16_matvec_sm120_bf16(
                to_ptr(x), to_ptr(W), to_ptr(sfb), to_ptr(out),
                N, K, alpha, to_stream(stream));
        },
        py::arg("x"), py::arg("W"), py::arg("sfb"), py::arg("out"),
        py::arg("N"), py::arg("K"), py::arg("alpha"), py::arg("stream") = 0);

    m.def("w4a16_gemm_sm120_bf16",
        [](uintptr_t X, uintptr_t W, uintptr_t SFB, uintptr_t Y,
           int M, int N, int K, float alpha, uintptr_t stream) -> int {
            return flash_rt::gemm::w4a16_gemm_sm120_bf16(
                to_ptr(X), to_ptr(W), to_ptr(SFB), to_ptr(Y),
                M, N, K, alpha, to_stream(stream));
        },
        py::arg("X"), py::arg("W"), py::arg("SFB"), py::arg("Y"),
        py::arg("M"), py::arg("N"), py::arg("K"),
        py::arg("alpha") = 1.0f, py::arg("stream") = 0);

    m.def("moe_grouped_w4a16_sm120_bf16",
        [](uintptr_t A, uintptr_t W, uintptr_t sfb, uintptr_t alpha,
           uintptr_t eidx, uintptr_t D, int slots, int N, int K,
           long a_stride, long w_stride, long sfb_stride,
           uintptr_t stream) -> int {
            return flash_rt::kernels::moe_grouped_w4a16_sm120_bf16(
                to_ptr(A), to_ptr(W), to_ptr(sfb), to_ptr(alpha), to_ptr(eidx),
                to_ptr(D), slots, N, K, a_stride, w_stride, sfb_stride,
                to_stream(stream));
        },
        py::arg("A"), py::arg("W"), py::arg("sfb"), py::arg("alpha"),
        py::arg("eidx"), py::arg("D"), py::arg("slots"), py::arg("N"),
        py::arg("K"), py::arg("a_stride"), py::arg("w_stride"),
        py::arg("sfb_stride"), py::arg("stream") = 0);

    // Bitwise-identical variants tuned for a part where these two are compute
    // bound rather than bandwidth bound. See w4a16_edge_sm120.cuh.
    m.def("w4a16_matvec_edge_sm120_bf16",
        [](uintptr_t x, uintptr_t W, uintptr_t sfb, uintptr_t out,
           int N, int K, float alpha, uintptr_t stream) -> int {
            return flash_rt::kernels::w4a16_matvec_edge_sm120_bf16(
                to_ptr(x), to_ptr(W), to_ptr(sfb), to_ptr(out),
                N, K, alpha, to_stream(stream));
        },
        py::arg("x"), py::arg("W"), py::arg("sfb"), py::arg("out"),
        py::arg("N"), py::arg("K"), py::arg("alpha"), py::arg("stream") = 0);

    m.def("moe_grouped_w4a16_edge_sm120_bf16",
        [](uintptr_t A, uintptr_t W, uintptr_t sfb, uintptr_t alpha,
           uintptr_t eidx, uintptr_t D, int slots, int N, int K,
           long a_stride, long w_stride, long sfb_stride,
           uintptr_t stream) -> int {
            return flash_rt::kernels::moe_grouped_w4a16_edge_sm120_bf16(
                to_ptr(A), to_ptr(W), to_ptr(sfb), to_ptr(alpha), to_ptr(eidx),
                to_ptr(D), slots, N, K, a_stride, w_stride, sfb_stride,
                to_stream(stream));
        },
        py::arg("A"), py::arg("W"), py::arg("sfb"), py::arg("alpha"),
        py::arg("eidx"), py::arg("D"), py::arg("slots"), py::arg("N"),
        py::arg("K"), py::arg("a_stride"), py::arg("w_stride"),
        py::arg("sfb_stride"), py::arg("stream") = 0);

    // Grouped NVFP4 activation quantisers (csrc/kernels/qwen35moe_grouped_quant.cu).
    // Only the MoE prefill of this model calls them, and they write the
    // grouped GEMM's per-group scale-factor layout rather than the general
    // quantiser's, so they are built and declared with this tier.
    m.def("moe_grouped_silu_quant_nvfp4_bf16",
        [](uintptr_t merged, uintptr_t expert_of_row, uintptr_t group_off,
           uintptr_t sfa_off, uintptr_t out_packed, uintptr_t out_sf,
           int slots, int inter, uintptr_t stream) -> int {
            return moe_grouped_silu_quant_nvfp4_bf16(
                to_ptr(merged), to_ptr(expert_of_row), to_ptr(group_off),
                to_ptr(sfa_off), to_ptr(out_packed), to_ptr(out_sf),
                slots, inter, to_stream(stream));
        },
        py::arg("merged"), py::arg("expert_of_row"), py::arg("group_off"),
        py::arg("sfa_off"), py::arg("out_packed"), py::arg("out_sf"),
        py::arg("slots"), py::arg("inter"), py::arg("stream") = 0);

    m.def("moe_grouped_silu_quant_nvfp4_warp_bf16",
        [](uintptr_t merged, uintptr_t expert_of_row, uintptr_t group_off,
           uintptr_t sfa_off, uintptr_t out_packed, uintptr_t out_sf,
           int slots, int inter, uintptr_t stream) -> int {
            return moe_grouped_silu_quant_nvfp4_warp_bf16(
                to_ptr(merged), to_ptr(expert_of_row), to_ptr(group_off),
                to_ptr(sfa_off), to_ptr(out_packed), to_ptr(out_sf),
                slots, inter, to_stream(stream));
        },
        py::arg("merged"), py::arg("expert_of_row"), py::arg("group_off"),
        py::arg("sfa_off"), py::arg("out_packed"), py::arg("out_sf"),
        py::arg("slots"), py::arg("inter"), py::arg("stream") = 0);

    m.def("moe_grouped_quant_nvfp4_bf16",
        [](uintptr_t A, uintptr_t expert_of_row, uintptr_t group_off,
           uintptr_t sfa_off, uintptr_t src_row,
           uintptr_t out_packed, uintptr_t out_sf,
           int slots, int K, uintptr_t stream) -> int {
            return moe_grouped_quant_nvfp4_bf16(
                to_ptr(A), to_ptr(expert_of_row), to_ptr(group_off),
                to_ptr(sfa_off), to_ptr(src_row),
                to_ptr(out_packed), to_ptr(out_sf),
                slots, K, to_stream(stream));
        },
        py::arg("A"), py::arg("expert_of_row"), py::arg("group_off"),
        py::arg("sfa_off"), py::arg("src_row"),
        py::arg("out_packed"), py::arg("out_sf"),
        py::arg("slots"), py::arg("K"), py::arg("stream") = 0);
#endif  // FLASHRT_HAVE_QWEN35MOE_W4A16

#ifdef FLASHRT_HAVE_QWEN35MOE_W4A4
    m.def("moe_m16_mma_sm120_bf16",
        [](uintptr_t A, uintptr_t B, uintptr_t sfa, uintptr_t sfb, uintptr_t D,
           uintptr_t alpha, uintptr_t te, int num_tiles, int N, int K,
           long sfa_stride, long w_stride, long sfb_stride,
           uintptr_t stream) -> int {
            return flash_rt::gemm::moe_m16_mma_sm120_bf16(
                to_ptr(A), to_ptr(B), to_ptr(sfa), to_ptr(sfb), to_ptr(D),
                to_ptr(alpha), to_ptr(te), num_tiles, N, K,
                sfa_stride, w_stride, sfb_stride, to_stream(stream));
        },
        py::arg("A"), py::arg("B"), py::arg("sfa"), py::arg("sfb"),
        py::arg("D"), py::arg("alpha"), py::arg("te"), py::arg("num_tiles"),
        py::arg("N"), py::arg("K"), py::arg("sfa_stride"), py::arg("w_stride"),
        py::arg("sfb_stride"), py::arg("stream") = 0);

    m.def("moe_m64_mma_sm120_bf16",
        [](uintptr_t A, uintptr_t B, uintptr_t sfa, uintptr_t sfb, uintptr_t D,
           uintptr_t alpha, uintptr_t te, int num_tiles, int N, int K,
           long sfa_stride, long w_stride, long sfb_stride,
           uintptr_t stream) -> int {
            return flash_rt::gemm::moe_m64_mma_sm120_bf16(
                to_ptr(A), to_ptr(B), to_ptr(sfa), to_ptr(sfb), to_ptr(D),
                to_ptr(alpha), to_ptr(te), num_tiles, N, K,
                sfa_stride, w_stride, sfb_stride, to_stream(stream));
        },
        py::arg("A"), py::arg("B"), py::arg("sfa"), py::arg("sfb"),
        py::arg("D"), py::arg("alpha"), py::arg("te"), py::arg("num_tiles"),
        py::arg("N"), py::arg("K"), py::arg("sfa_stride"), py::arg("w_stride"),
        py::arg("sfb_stride"), py::arg("stream") = 0);

    m.def("moe_blocktile_mma_sm120_bf16",
        [](uintptr_t A, uintptr_t B, uintptr_t sfa, uintptr_t sfb, uintptr_t D,
           uintptr_t alpha, uintptr_t te, int num_tiles, int N, int K,
           long sfa_stride, long w_stride, long sfb_stride,
           uintptr_t stream) -> int {
            return flash_rt::gemm::moe_blocktile_mma_sm120_bf16(
                to_ptr(A), to_ptr(B), to_ptr(sfa), to_ptr(sfb), to_ptr(D),
                to_ptr(alpha), to_ptr(te), num_tiles, N, K,
                sfa_stride, w_stride, sfb_stride, to_stream(stream));
        },
        py::arg("A"), py::arg("B"), py::arg("sfa"), py::arg("sfb"),
        py::arg("D"), py::arg("alpha"), py::arg("te"), py::arg("num_tiles"),
        py::arg("N"), py::arg("K"), py::arg("sfa_stride"), py::arg("w_stride"),
        py::arg("sfb_stride"), py::arg("stream") = 0);

    m.def("moe_grouped_gemv_sm120_bf16",
        [](uintptr_t A_stack, uintptr_t B_stack, uintptr_t D,
           uintptr_t SFA_stack, uintptr_t SFB_stack,
           uintptr_t alpha_stack, uintptr_t expert_idx,
           int E, int N, int K,
           long a_stride, long sfa_stride, long w_stride, long sfb_stride,
           uintptr_t stream) -> int {
            return flash_rt::gemm::moe_grouped_gemv_sm120_bf16(
                to_ptr(A_stack), to_ptr(B_stack), to_ptr(D),
                to_ptr(SFA_stack), to_ptr(SFB_stack),
                to_ptr(alpha_stack), to_ptr(expert_idx),
                E, N, K, a_stride, sfa_stride, w_stride, sfb_stride,
                to_stream(stream));
        },
        py::arg("A_stack"), py::arg("B_stack"), py::arg("D"),
        py::arg("SFA_stack"), py::arg("SFB_stack"),
        py::arg("alpha_stack"), py::arg("expert_idx"),
        py::arg("E"), py::arg("N"), py::arg("K"),
        py::arg("a_stride"), py::arg("sfa_stride"),
        py::arg("w_stride"), py::arg("sfb_stride"),
        py::arg("stream") = 0);
#endif  // FLASHRT_HAVE_QWEN35MOE_W4A4

#ifdef FLASHRT_HAVE_W16A16_SM120
    m.def("w16a16_gemm_sm120_bf16",
        [](uintptr_t X, uintptr_t W, uintptr_t Y,
           int M, int N, int K, float alpha, uintptr_t stream) -> int {
            return flash_rt::gemm::w16a16_gemm_sm120_bf16(
                to_ptr(X), to_ptr(W), to_ptr(Y),
                M, N, K, alpha, to_stream(stream));
        },
        py::arg("X"), py::arg("W"), py::arg("Y"),
        py::arg("M"), py::arg("N"), py::arg("K"),
        py::arg("alpha") = 1.0f, py::arg("stream") = 0);
#endif

#ifdef FLASHRT_HAVE_QWEN36_KERNELS
    m.def("qwen36_gdn_gating_bf16",
        [](uintptr_t a, uintptr_t b,
           uintptr_t neg_exp_A_log, uintptr_t dt_bias,
           uintptr_t g_out, uintptr_t beta_out,
           int S, int num_heads, uintptr_t stream) {
            flash_rt::kernels::qwen36_gdn_gating_bf16(
                to_ptr(a), to_ptr(b),
                reinterpret_cast<const float*>(neg_exp_A_log),
                reinterpret_cast<const float*>(dt_bias),
                to_ptr(g_out), to_ptr(beta_out),
                S, num_heads, to_stream(stream));
        },
        py::arg("a"), py::arg("b"),
        py::arg("neg_exp_A_log"), py::arg("dt_bias"),
        py::arg("g_out"), py::arg("beta_out"),
        py::arg("S"), py::arg("num_heads"),
        py::arg("stream") = 0);

    m.def("qwen36_gdn_gating_strided_bf16",
        [](uintptr_t a, uintptr_t b,
           uintptr_t neg_exp_A_log, uintptr_t dt_bias,
           uintptr_t g_out, uintptr_t beta_out,
           int S, int num_heads, int a_stride, int b_stride,
           uintptr_t stream) {
            flash_rt::kernels::qwen36_gdn_gating_strided_bf16(
                to_ptr(a), to_ptr(b),
                reinterpret_cast<const float*>(neg_exp_A_log),
                reinterpret_cast<const float*>(dt_bias),
                to_ptr(g_out), to_ptr(beta_out),
                S, num_heads, a_stride, b_stride, to_stream(stream));
        },
        py::arg("a"), py::arg("b"),
        py::arg("neg_exp_A_log"), py::arg("dt_bias"),
        py::arg("g_out"), py::arg("beta_out"),
        py::arg("S"), py::arg("num_heads"),
        py::arg("a_stride"), py::arg("b_stride"),
        py::arg("stream") = 0);

    m.def("qwen36_gdn_chunk_from_conv_smem_bf16",
        [](uintptr_t conv_out, uintptr_t a, uintptr_t b,
           uintptr_t neg_exp_A_log, uintptr_t dt_bias,
           uintptr_t state, uintptr_t out,
           int S, int num_v_heads, bool use_qk_l2norm,
           uintptr_t stream) {
            flash_rt::kernels::qwen36_gdn_chunk_from_conv_smem_bf16(
                to_ptr(conv_out), to_ptr(a), to_ptr(b),
                reinterpret_cast<const float*>(neg_exp_A_log),
                reinterpret_cast<const float*>(dt_bias),
                to_ptr(state), to_ptr(out),
                S, num_v_heads, use_qk_l2norm, to_stream(stream));
        },
        py::arg("conv_out"), py::arg("a"), py::arg("b"),
        py::arg("neg_exp_A_log"), py::arg("dt_bias"),
        py::arg("state"), py::arg("out"),
        py::arg("S"), py::arg("num_v_heads"),
        py::arg("use_qk_l2norm") = true, py::arg("stream") = 0);

    m.def("qwen36_gdn_chunk_from_conv_smem_strided_bf16",
        [](uintptr_t conv_out, uintptr_t a, uintptr_t b,
           uintptr_t neg_exp_A_log, uintptr_t dt_bias,
           uintptr_t state, uintptr_t out,
           int S, int num_v_heads, int a_stride, int b_stride,
           bool use_qk_l2norm, uintptr_t stream) {
            flash_rt::kernels::qwen36_gdn_chunk_from_conv_smem_strided_bf16(
                to_ptr(conv_out), to_ptr(a), to_ptr(b),
                reinterpret_cast<const float*>(neg_exp_A_log),
                reinterpret_cast<const float*>(dt_bias),
                to_ptr(state), to_ptr(out),
                S, num_v_heads, a_stride, b_stride,
                use_qk_l2norm, to_stream(stream));
        },
        py::arg("conv_out"), py::arg("a"), py::arg("b"),
        py::arg("neg_exp_A_log"), py::arg("dt_bias"),
        py::arg("state"), py::arg("out"),
        py::arg("S"), py::arg("num_v_heads"),
        py::arg("a_stride"), py::arg("b_stride"),
        py::arg("use_qk_l2norm") = true, py::arg("stream") = 0);

    m.def("qwen36_gdn_chunk_from_conv_smem_strided_saves_bf16",
        [](uintptr_t conv_out, uintptr_t a, uintptr_t b,
           uintptr_t neg_exp_A_log, uintptr_t dt_bias,
           uintptr_t state, uintptr_t state_steps, int64_t step_stride,
           uintptr_t out,
           int S, int num_v_heads, int a_stride, int b_stride,
           bool use_qk_l2norm, uintptr_t stream) {
            flash_rt::kernels::
                qwen36_gdn_chunk_from_conv_smem_strided_saves_bf16(
                    to_ptr(conv_out), to_ptr(a), to_ptr(b),
                    reinterpret_cast<const float*>(neg_exp_A_log),
                    reinterpret_cast<const float*>(dt_bias),
                    to_ptr(state), to_ptr(state_steps), step_stride,
                    to_ptr(out),
                    S, num_v_heads, a_stride, b_stride,
                    use_qk_l2norm, to_stream(stream));
        },
        py::arg("conv_out"), py::arg("a"), py::arg("b"),
        py::arg("neg_exp_A_log"), py::arg("dt_bias"),
        py::arg("state"), py::arg("state_steps"),
        py::arg("step_stride"), py::arg("out"),
        py::arg("S"), py::arg("num_v_heads"),
        py::arg("a_stride"), py::arg("b_stride"),
        py::arg("use_qk_l2norm") = true, py::arg("stream") = 0);

    m.def("qwen36_gdn_wy_norm_cumsum_bf16",
        [](uintptr_t q16, uintptr_t k16, uintptr_t g,
           uintptr_t q16_l2, uintptr_t k16_l2, uintptr_t g_cumsum,
           int S, uintptr_t stream) {
            flash_rt::kernels::qwen36_gdn_wy_norm_cumsum_bf16(
                to_ptr(q16), to_ptr(k16), to_ptr(g),
                to_ptr(q16_l2), to_ptr(k16_l2), to_ptr(g_cumsum),
                S, to_stream(stream));
        },
        py::arg("q16"), py::arg("k16"), py::arg("g"),
        py::arg("q16_l2"), py::arg("k16_l2"), py::arg("g_cumsum"),
        py::arg("S"), py::arg("stream") = 0);

    m.def("qwen36_gdn_wy_norm_cumsum_pack_q_bf16",
        [](uintptr_t q16, uintptr_t k16, uintptr_t g,
           uintptr_t q16_l2, uintptr_t k16_l2,
           uintptr_t q_pack_hv, uintptr_t g_cumsum,
           int S, uintptr_t stream) {
            flash_rt::kernels::qwen36_gdn_wy_norm_cumsum_pack_q_bf16(
                to_ptr(q16), to_ptr(k16), to_ptr(g),
                to_ptr(q16_l2), to_ptr(k16_l2),
                to_ptr(q_pack_hv), to_ptr(g_cumsum),
                S, to_stream(stream));
        },
        py::arg("q16"), py::arg("k16"), py::arg("g"),
        py::arg("q16_l2"), py::arg("k16_l2"),
        py::arg("q_pack_hv"), py::arg("g_cumsum"),
        py::arg("S"), py::arg("stream") = 0);

    m.def("qwen36_gdn_wy_norm_cumsum_pack_qk_bf16",
        [](uintptr_t q16, uintptr_t k16, uintptr_t g,
           uintptr_t q16_l2, uintptr_t k16_l2,
           uintptr_t q_pack_hv, uintptr_t k_pack_hk,
           uintptr_t g_cumsum, int S, uintptr_t stream) {
            flash_rt::kernels::qwen36_gdn_wy_norm_cumsum_pack_qk_bf16(
                to_ptr(q16), to_ptr(k16), to_ptr(g),
                to_ptr(q16_l2), to_ptr(k16_l2),
                to_ptr(q_pack_hv), to_ptr(k_pack_hk),
                to_ptr(g_cumsum), S, to_stream(stream));
        },
        py::arg("q16"), py::arg("k16"), py::arg("g"),
        py::arg("q16_l2"), py::arg("k16_l2"),
        py::arg("q_pack_hv"), py::arg("k_pack_hk"),
        py::arg("g_cumsum"), py::arg("S"), py::arg("stream") = 0);

    m.def("qwen36_gdn_wy_kkt_b64_bf16",
        [](uintptr_t k16_l2, uintptr_t beta, uintptr_t g_cumsum,
           uintptr_t A, int S, uintptr_t stream) {
            flash_rt::kernels::qwen36_gdn_wy_kkt_b64_bf16(
                to_ptr(k16_l2), to_ptr(beta), to_ptr(g_cumsum),
                to_ptr(A), S, to_stream(stream));
        },
        py::arg("k16_l2"), py::arg("beta"), py::arg("g_cumsum"),
        py::arg("A"), py::arg("S"), py::arg("stream") = 0);

    m.def("linear_attn_gdn_wy_kkt_b64_bf16_cublaslt",
        [](uintptr_t k_l2, uintptr_t beta, uintptr_t g_cumsum,
           uintptr_t k_pack, uintptr_t kkt_base, uintptr_t A,
           int S, int num_k_heads, int num_v_heads,
           int head_dim, int qk_group, uintptr_t stream) {
            flash_rt::kernels::linear_attention::gdn_wy_kkt_b64_bf16_cublaslt(
                to_ptr(k_l2), to_ptr(beta), to_ptr(g_cumsum),
                to_ptr(k_pack), to_ptr(kkt_base), to_ptr(A),
                S, num_k_heads, num_v_heads, head_dim, qk_group,
                to_stream(stream));
        },
        py::arg("k_l2"), py::arg("beta"), py::arg("g_cumsum"),
        py::arg("k_pack"), py::arg("kkt_base"), py::arg("A"),
        py::arg("S"), py::arg("num_k_heads"), py::arg("num_v_heads"),
        py::arg("head_dim"), py::arg("qk_group"),
        py::arg("stream") = 0);

    m.def("linear_attn_gdn_wy_kkt_b64_bf16_cublaslt_packed_k",
        [](uintptr_t k_pack, uintptr_t beta, uintptr_t g_cumsum,
           uintptr_t kkt_base, uintptr_t A,
           int S, int num_k_heads, int num_v_heads,
           int head_dim, int qk_group, uintptr_t stream) {
            flash_rt::kernels::linear_attention::
                gdn_wy_kkt_b64_bf16_cublaslt_packed_k(
                    to_ptr(k_pack), to_ptr(beta), to_ptr(g_cumsum),
                    to_ptr(kkt_base), to_ptr(A),
                    S, num_k_heads, num_v_heads, head_dim, qk_group,
                    to_stream(stream));
        },
        py::arg("k_pack"), py::arg("beta"), py::arg("g_cumsum"),
        py::arg("kkt_base"), py::arg("A"),
        py::arg("S"), py::arg("num_k_heads"), py::arg("num_v_heads"),
        py::arg("head_dim"), py::arg("qk_group"),
        py::arg("stream") = 0);

    m.def("linear_attn_gdn_wy_kkt_b64_bf16_cublaslt_packed_k_only",
        [](uintptr_t k_pack, uintptr_t kkt_base,
           int S, int num_k_heads, int head_dim, uintptr_t stream) {
            flash_rt::kernels::linear_attention::
                gdn_wy_kkt_b64_bf16_cublaslt_packed_k_only(
                    to_ptr(k_pack), to_ptr(kkt_base),
                    S, num_k_heads, head_dim, to_stream(stream));
        },
        py::arg("k_pack"), py::arg("kkt_base"),
        py::arg("S"), py::arg("num_k_heads"), py::arg("head_dim"),
        py::arg("stream") = 0);

    m.def("linear_attn_gdn_wy_kkt_b64_bf16_cublaslt_nogate",
        [](uintptr_t k_l2, uintptr_t beta,
           uintptr_t k_pack, uintptr_t kkt_base, uintptr_t A,
           int S, int num_k_heads, int num_v_heads,
           int head_dim, int qk_group, uintptr_t stream) {
            flash_rt::kernels::linear_attention::
                gdn_wy_kkt_b64_bf16_cublaslt_nogate(
                    to_ptr(k_l2), to_ptr(beta), to_ptr(k_pack),
                    to_ptr(kkt_base), to_ptr(A),
                    S, num_k_heads, num_v_heads, head_dim, qk_group,
                    to_stream(stream));
        },
        py::arg("k_l2"), py::arg("beta"),
        py::arg("k_pack"), py::arg("kkt_base"), py::arg("A"),
        py::arg("S"), py::arg("num_k_heads"), py::arg("num_v_heads"),
        py::arg("head_dim"), py::arg("qk_group"),
        py::arg("stream") = 0);

    m.def("linear_attn_gdn_wy_recompute_wu_b64_bf16_cublaslt",
        [](uintptr_t k_l2, uintptr_t v, uintptr_t beta,
           uintptr_t g_cumsum, uintptr_t Ai,
           uintptr_t Ai_pack, uintptr_t rhs_w, uintptr_t rhs_u,
           uintptr_t w_pack, uintptr_t u_pack,
           uintptr_t w, uintptr_t u,
           int S, int num_k_heads, int num_v_heads,
           int head_dim, int qk_group, uintptr_t stream) {
            flash_rt::kernels::linear_attention::
                gdn_wy_recompute_wu_b64_bf16_cublaslt(
                    to_ptr(k_l2), to_ptr(v), to_ptr(beta),
                    to_ptr(g_cumsum), to_ptr(Ai),
                    to_ptr(Ai_pack), to_ptr(rhs_w), to_ptr(rhs_u),
                    to_ptr(w_pack), to_ptr(u_pack),
                    to_ptr(w), to_ptr(u),
                    S, num_k_heads, num_v_heads, head_dim, qk_group,
                    to_stream(stream));
        },
        py::arg("k_l2"), py::arg("v"), py::arg("beta"),
        py::arg("g_cumsum"), py::arg("Ai"),
        py::arg("Ai_pack"), py::arg("rhs_w"), py::arg("rhs_u"),
        py::arg("w_pack"), py::arg("u_pack"),
        py::arg("w"), py::arg("u"),
        py::arg("S"), py::arg("num_k_heads"), py::arg("num_v_heads"),
        py::arg("head_dim"), py::arg("qk_group"),
        py::arg("stream") = 0);

    m.def("linear_attn_gdn_wy_recompute_wu_b64_bf16_cublaslt_packed",
        [](uintptr_t k_l2, uintptr_t v, uintptr_t beta,
           uintptr_t g_cumsum, uintptr_t Ai,
           uintptr_t Ai_pack, uintptr_t rhs_w, uintptr_t rhs_u,
           uintptr_t w_pack, uintptr_t u_pack,
           int S, int num_k_heads, int num_v_heads,
           int head_dim, int qk_group, uintptr_t stream) {
            flash_rt::kernels::linear_attention::
                gdn_wy_recompute_wu_b64_bf16_cublaslt_packed(
                    to_ptr(k_l2), to_ptr(v), to_ptr(beta),
                    to_ptr(g_cumsum), to_ptr(Ai),
                    to_ptr(Ai_pack), to_ptr(rhs_w), to_ptr(rhs_u),
                    to_ptr(w_pack), to_ptr(u_pack),
                    S, num_k_heads, num_v_heads, head_dim, qk_group,
                    to_stream(stream));
        },
        py::arg("k_l2"), py::arg("v"), py::arg("beta"),
        py::arg("g_cumsum"), py::arg("Ai"),
        py::arg("Ai_pack"), py::arg("rhs_w"), py::arg("rhs_u"),
        py::arg("w_pack"), py::arg("u_pack"),
        py::arg("S"), py::arg("num_k_heads"), py::arg("num_v_heads"),
        py::arg("head_dim"), py::arg("qk_group"),
        py::arg("stream") = 0);

    m.def("linear_attn_gdn_wy_recompute_wu_b64_bf16_cublaslt_packed_rhs",
        [](uintptr_t k_l2, uintptr_t v, uintptr_t beta,
           uintptr_t g_cumsum, uintptr_t Ai_pack,
           uintptr_t rhs_w, uintptr_t rhs_u,
           uintptr_t w_pack, uintptr_t u_pack,
           int S, int num_k_heads, int num_v_heads,
           int head_dim, int qk_group, uintptr_t stream) {
            flash_rt::kernels::linear_attention::
                gdn_wy_recompute_wu_b64_bf16_cublaslt_packed_rhs(
                    to_ptr(k_l2), to_ptr(v), to_ptr(beta),
                    to_ptr(g_cumsum), to_ptr(Ai_pack),
                    to_ptr(rhs_w), to_ptr(rhs_u),
                    to_ptr(w_pack), to_ptr(u_pack),
                    S, num_k_heads, num_v_heads, head_dim, qk_group,
                    to_stream(stream));
        },
        py::arg("k_l2"), py::arg("v"), py::arg("beta"),
        py::arg("g_cumsum"), py::arg("Ai_pack"),
        py::arg("rhs_w"), py::arg("rhs_u"),
        py::arg("w_pack"), py::arg("u_pack"),
        py::arg("S"), py::arg("num_k_heads"), py::arg("num_v_heads"),
        py::arg("head_dim"), py::arg("qk_group"),
        py::arg("stream") = 0);

    m.def("linear_attn_gdn_wy_recompute_wu_b64_bf16_cublaslt_packed_rhs_nogate",
        [](uintptr_t k_l2, uintptr_t v, uintptr_t beta,
           uintptr_t g_cumsum, uintptr_t Ai_pack,
           uintptr_t rhs_w, uintptr_t rhs_u,
           uintptr_t w_pack, uintptr_t u_pack,
           int S, int num_k_heads, int num_v_heads,
           int head_dim, int qk_group, uintptr_t stream) {
            flash_rt::kernels::linear_attention::
                gdn_wy_recompute_wu_b64_bf16_cublaslt_packed_rhs_nogate(
                    to_ptr(k_l2), to_ptr(v), to_ptr(beta),
                    to_ptr(g_cumsum), to_ptr(Ai_pack),
                    to_ptr(rhs_w), to_ptr(rhs_u),
                    to_ptr(w_pack), to_ptr(u_pack),
                    S, num_k_heads, num_v_heads, head_dim, qk_group,
                    to_stream(stream));
        },
        py::arg("k_l2"), py::arg("v"), py::arg("beta"),
        py::arg("g_cumsum"), py::arg("Ai_pack"),
        py::arg("rhs_w"), py::arg("rhs_u"),
        py::arg("w_pack"), py::arg("u_pack"),
        py::arg("S"), py::arg("num_k_heads"), py::arg("num_v_heads"),
        py::arg("head_dim"), py::arg("qk_group"),
        py::arg("stream") = 0);

    m.def("linear_attn_gdn_wy_solve_tril_b64_f32_parallel",
        [](uintptr_t A, uintptr_t Ai, int S, int num_v_heads,
           uintptr_t stream) {
            flash_rt::kernels::linear_attention::
                gdn_wy_solve_tril_b64_f32_parallel(
                    to_ptr(A), to_ptr(Ai), S, num_v_heads,
                    to_stream(stream));
        },
        py::arg("A"), py::arg("Ai"), py::arg("S"),
        py::arg("num_v_heads"), py::arg("stream") = 0);

    m.def("linear_attn_gdn_wy_solve_tril_b64_f32_parallel_pack",
        [](uintptr_t A, uintptr_t Ai, uintptr_t Ai_pack,
           int S, int num_v_heads, uintptr_t stream) {
            flash_rt::kernels::linear_attention::
                gdn_wy_solve_tril_b64_f32_parallel_pack(
                    to_ptr(A), to_ptr(Ai), to_ptr(Ai_pack),
                    S, num_v_heads, to_stream(stream));
        },
        py::arg("A"), py::arg("Ai"), py::arg("Ai_pack"),
        py::arg("S"), py::arg("num_v_heads"), py::arg("stream") = 0);

    m.def("linear_attn_gdn_wy_solve_tril_b64_f32_fused_pack",
        [](uintptr_t A, uintptr_t Ai, uintptr_t Ai_pack,
           int S, int num_v_heads, uintptr_t stream) {
            flash_rt::kernels::linear_attention::
                gdn_wy_solve_tril_b64_f32_fused_pack(
                    to_ptr(A), to_ptr(Ai), to_ptr(Ai_pack),
                    S, num_v_heads, to_stream(stream));
        },
        py::arg("A"), py::arg("Ai"), py::arg("Ai_pack"),
        py::arg("S"), py::arg("num_v_heads"), py::arg("stream") = 0);

    m.def("linear_attn_gdn_wy_solve_tril_b64_f32_fused_pack_only",
        [](uintptr_t A, uintptr_t Ai_pack,
           int S, int num_v_heads, uintptr_t stream) {
            flash_rt::kernels::linear_attention::
                gdn_wy_solve_tril_b64_f32_fused_pack_only(
                    to_ptr(A), to_ptr(Ai_pack),
                    S, num_v_heads, to_stream(stream));
        },
        py::arg("A"), py::arg("Ai_pack"),
        py::arg("S"), py::arg("num_v_heads"), py::arg("stream") = 0);

    m.def("linear_attn_gdn_wy_solve_tril_b64_from_kkt_pack_only",
        [](uintptr_t kkt_base, uintptr_t beta, uintptr_t g_cumsum,
           uintptr_t Ai_pack,
           int S, int num_k_heads, int num_v_heads, int qk_group,
           uintptr_t stream) {
            flash_rt::kernels::linear_attention::
                gdn_wy_solve_tril_b64_from_kkt_pack_only(
                    to_ptr(kkt_base), to_ptr(beta), to_ptr(g_cumsum),
                    to_ptr(Ai_pack),
                    S, num_k_heads, num_v_heads, qk_group,
                    to_stream(stream));
        },
        py::arg("kkt_base"), py::arg("beta"), py::arg("g_cumsum"),
        py::arg("Ai_pack"),
        py::arg("S"), py::arg("num_k_heads"), py::arg("num_v_heads"),
        py::arg("qk_group"), py::arg("stream") = 0);

    m.def("linear_attn_gdn_wy_output_o_b64_bf16_cublaslt",
        [](uintptr_t q_l2, uintptr_t k_l2, uintptr_t v_new,
           uintptr_t h0, uintptr_t g_cumsum,
           uintptr_t q_pack, uintptr_t k_pack_hv, uintptr_t v_pack,
           uintptr_t qk_base, uintptr_t local_a_pack,
           uintptr_t qh_pack, uintptr_t local_pack, uintptr_t out,
           int S, int num_k_heads, int num_v_heads,
           int head_dim, int qk_group, uintptr_t stream) {
            flash_rt::kernels::linear_attention::
                gdn_wy_output_o_b64_bf16_cublaslt(
                    to_ptr(q_l2), to_ptr(k_l2), to_ptr(v_new),
                    to_ptr(h0), to_ptr(g_cumsum),
                    to_ptr(q_pack), to_ptr(k_pack_hv), to_ptr(v_pack),
                    to_ptr(qk_base), to_ptr(local_a_pack),
                    to_ptr(qh_pack), to_ptr(local_pack), to_ptr(out),
                    S, num_k_heads, num_v_heads, head_dim, qk_group,
                    to_stream(stream));
        },
        py::arg("q_l2"), py::arg("k_l2"), py::arg("v_new"),
        py::arg("h0"), py::arg("g_cumsum"),
        py::arg("q_pack"), py::arg("k_pack_hv"), py::arg("v_pack"),
        py::arg("qk_base"), py::arg("local_a_pack"),
        py::arg("qh_pack"), py::arg("local_pack"), py::arg("out"),
        py::arg("S"), py::arg("num_k_heads"), py::arg("num_v_heads"),
        py::arg("head_dim"), py::arg("qk_group"),
        py::arg("stream") = 0);

    m.def("linear_attn_gdn_wy_output_o_b64_bf16_cublaslt_packed_k",
        [](uintptr_t q_l2, uintptr_t k_pack_hv, uintptr_t v_new,
           uintptr_t h0, uintptr_t g_cumsum,
           uintptr_t q_pack, uintptr_t v_pack,
           uintptr_t qk_base, uintptr_t local_a_pack,
           uintptr_t qh_pack, uintptr_t local_pack, uintptr_t out,
           int S, int num_k_heads, int num_v_heads,
           int head_dim, int qk_group, uintptr_t stream) {
            flash_rt::kernels::linear_attention::
                gdn_wy_output_o_b64_bf16_cublaslt_packed_k(
                    to_ptr(q_l2), to_ptr(k_pack_hv), to_ptr(v_new),
                    to_ptr(h0), to_ptr(g_cumsum),
                    to_ptr(q_pack), to_ptr(v_pack),
                    to_ptr(qk_base), to_ptr(local_a_pack),
                    to_ptr(qh_pack), to_ptr(local_pack), to_ptr(out),
                    S, num_k_heads, num_v_heads, head_dim, qk_group,
                    to_stream(stream));
        },
        py::arg("q_l2"), py::arg("k_pack_hv"), py::arg("v_new"),
        py::arg("h0"), py::arg("g_cumsum"),
        py::arg("q_pack"), py::arg("v_pack"),
        py::arg("qk_base"), py::arg("local_a_pack"),
        py::arg("qh_pack"), py::arg("local_pack"), py::arg("out"),
        py::arg("S"), py::arg("num_k_heads"), py::arg("num_v_heads"),
        py::arg("head_dim"), py::arg("qk_group"),
        py::arg("stream") = 0);

    m.def("linear_attn_gdn_wy_output_o_b64_bf16_cublaslt_packed_kv",
        [](uintptr_t q_l2, uintptr_t k_pack_hv, uintptr_t v_pack,
           uintptr_t h0, uintptr_t g_cumsum,
           uintptr_t q_pack, uintptr_t qk_base,
           uintptr_t local_a_pack, uintptr_t qh_pack,
           uintptr_t local_pack, uintptr_t out,
           int S, int num_k_heads, int num_v_heads,
           int head_dim, int qk_group, uintptr_t stream) {
            flash_rt::kernels::linear_attention::
                gdn_wy_output_o_b64_bf16_cublaslt_packed_kv(
                    to_ptr(q_l2), to_ptr(k_pack_hv), to_ptr(v_pack),
                    to_ptr(h0), to_ptr(g_cumsum),
                    to_ptr(q_pack), to_ptr(qk_base), to_ptr(local_a_pack),
                    to_ptr(qh_pack), to_ptr(local_pack), to_ptr(out),
                    S, num_k_heads, num_v_heads, head_dim, qk_group,
                    to_stream(stream));
        },
        py::arg("q_l2"), py::arg("k_pack_hv"), py::arg("v_pack"),
        py::arg("h0"), py::arg("g_cumsum"),
        py::arg("q_pack"), py::arg("qk_base"),
        py::arg("local_a_pack"), py::arg("qh_pack"),
        py::arg("local_pack"), py::arg("out"),
        py::arg("S"), py::arg("num_k_heads"), py::arg("num_v_heads"),
        py::arg("head_dim"), py::arg("qk_group"),
        py::arg("stream") = 0);

    m.def("linear_attn_gdn_wy_output_o_b64_bf16_cublaslt_packed_qkv",
        [](uintptr_t q_pack, uintptr_t k_pack_hv, uintptr_t v_pack,
           uintptr_t h0, uintptr_t g_cumsum,
           uintptr_t qk_base, uintptr_t local_a_pack,
           uintptr_t qh_pack, uintptr_t local_pack, uintptr_t out,
           int S, int num_k_heads, int num_v_heads,
           int head_dim, int qk_group, uintptr_t stream) {
            flash_rt::kernels::linear_attention::
                gdn_wy_output_o_b64_bf16_cublaslt_packed_qkv(
                    to_ptr(q_pack), to_ptr(k_pack_hv), to_ptr(v_pack),
                    to_ptr(h0), to_ptr(g_cumsum),
                    to_ptr(qk_base), to_ptr(local_a_pack),
                    to_ptr(qh_pack), to_ptr(local_pack), to_ptr(out),
                    S, num_k_heads, num_v_heads, head_dim, qk_group,
                    to_stream(stream));
        },
        py::arg("q_pack"), py::arg("k_pack_hv"), py::arg("v_pack"),
        py::arg("h0"), py::arg("g_cumsum"),
        py::arg("qk_base"), py::arg("local_a_pack"),
        py::arg("qh_pack"), py::arg("local_pack"), py::arg("out"),
        py::arg("S"), py::arg("num_k_heads"), py::arg("num_v_heads"),
        py::arg("head_dim"), py::arg("qk_group"),
        py::arg("stream") = 0);

    // FLA-style hand-tuned recompute_wu. Fuses pack_rhs + 2 cublasLt mmas
    // into a single kernel; only writes w_pack / u_pack.
    m.def("linear_attn_gdn_wy_recompute_wu_b64_bf16_mma_fla",
        [](uintptr_t k_l2, uintptr_t v, uintptr_t beta, uintptr_t g_cumsum,
           uintptr_t Ai_pack, uintptr_t w_pack, uintptr_t u_pack,
           int S, int num_k_heads, int num_v_heads, int head_dim,
           int qk_group, uintptr_t stream) {
            flash_rt::kernels::linear_attention::
                gdn_wy_recompute_wu_b64_bf16_mma_fla(
                    to_ptr(k_l2), to_ptr(v), to_ptr(beta), to_ptr(g_cumsum),
                    to_ptr(Ai_pack), to_ptr(w_pack), to_ptr(u_pack),
                    S, num_k_heads, num_v_heads, head_dim, qk_group,
                    to_stream(stream));
        },
        py::arg("k_l2"), py::arg("v"), py::arg("beta"), py::arg("g_cumsum"),
        py::arg("Ai_pack"), py::arg("w_pack"), py::arg("u_pack"),
        py::arg("S"), py::arg("num_k_heads"), py::arg("num_v_heads"),
        py::arg("head_dim"), py::arg("qk_group"),
        py::arg("stream") = 0);

    // FLA-style hand-tuned output_o. Drop-in for output_o packed_qkv but
    // no scratch buffers needed.
    m.def("linear_attn_gdn_wy_output_o_b64_bf16_mma_fla",
        [](uintptr_t q_pack, uintptr_t k_pack_hv, uintptr_t v_pack,
           uintptr_t h, uintptr_t g_cumsum, uintptr_t out,
           int S, int num_v_heads, int head_dim, double scale,
           uintptr_t stream) {
            flash_rt::kernels::linear_attention::
                gdn_wy_output_o_b64_bf16_mma_fla(
                    to_ptr(q_pack), to_ptr(k_pack_hv), to_ptr(v_pack),
                    to_ptr(h), to_ptr(g_cumsum), to_ptr(out),
                    S, num_v_heads, head_dim,
                    static_cast<float>(scale), to_stream(stream));
        },
        py::arg("q_pack"), py::arg("k_pack_hv"), py::arg("v_pack"),
        py::arg("h"), py::arg("g_cumsum"), py::arg("out"),
        py::arg("S"), py::arg("num_v_heads"), py::arg("head_dim"),
        py::arg("scale"),
        py::arg("stream") = 0);

    // Raw-K variant: output_o reads k_l2 (S, num_k_heads, head_dim)
    // directly and does GQA expansion in-kernel.
    m.def("linear_attn_gdn_wy_output_o_b64_bf16_mma_fla_rawk",
        [](uintptr_t q_pack, uintptr_t k_l2, uintptr_t v_pack,
           uintptr_t h, uintptr_t g_cumsum, uintptr_t out,
           int S, int num_k_heads, int num_v_heads, int head_dim,
           int qk_group, double scale, uintptr_t stream) {
            flash_rt::kernels::linear_attention::
                gdn_wy_output_o_b64_bf16_mma_fla_rawk(
                    to_ptr(q_pack), to_ptr(k_l2), to_ptr(v_pack),
                    to_ptr(h), to_ptr(g_cumsum), to_ptr(out),
                    S, num_k_heads, num_v_heads, head_dim, qk_group,
                    static_cast<float>(scale), to_stream(stream));
        },
        py::arg("q_pack"), py::arg("k_l2"), py::arg("v_pack"),
        py::arg("h"), py::arg("g_cumsum"), py::arg("out"),
        py::arg("S"), py::arg("num_k_heads"), py::arg("num_v_heads"),
        py::arg("head_dim"), py::arg("qk_group"), py::arg("scale"),
        py::arg("stream") = 0);

    m.def("linear_attn_gdn_wy_chunk_h_b64_bf16_cublaslt",
        [](uintptr_t k_l2, uintptr_t u, uintptr_t w,
           uintptr_t g_cumsum, uintptr_t state,
           uintptr_t h0, uintptr_t v_new,
           uintptr_t k_pack_hv, uintptr_t w_pack, uintptr_t u_pack,
           uintptr_t wh_pack, uintptr_t decayed_v_pack,
           int S, int num_k_heads, int num_v_heads,
           int head_dim, int qk_group, uintptr_t stream) {
            flash_rt::kernels::linear_attention::
                gdn_wy_chunk_h_b64_bf16_cublaslt(
                    to_ptr(k_l2), to_ptr(u), to_ptr(w), to_ptr(g_cumsum),
                    to_ptr(state), to_ptr(h0), to_ptr(v_new),
                    to_ptr(k_pack_hv), to_ptr(w_pack), to_ptr(u_pack),
                    to_ptr(wh_pack), to_ptr(decayed_v_pack),
                    S, num_k_heads, num_v_heads, head_dim, qk_group,
                    to_stream(stream));
        },
        py::arg("k_l2"), py::arg("u"), py::arg("w"),
        py::arg("g_cumsum"), py::arg("state"),
        py::arg("h0"), py::arg("v_new"),
        py::arg("k_pack_hv"), py::arg("w_pack"), py::arg("u_pack"),
        py::arg("wh_pack"), py::arg("decayed_v_pack"),
        py::arg("S"), py::arg("num_k_heads"), py::arg("num_v_heads"),
        py::arg("head_dim"), py::arg("qk_group"),
        py::arg("stream") = 0);

    m.def("linear_attn_gdn_wy_chunk_h_b64_bf16_cublaslt_f32state",
        [](uintptr_t k_l2, uintptr_t u, uintptr_t w,
           uintptr_t g_cumsum, uintptr_t state,
           uintptr_t h0, uintptr_t v_new,
           uintptr_t k_pack_hv, uintptr_t w_pack, uintptr_t u_pack,
           uintptr_t wh_pack, uintptr_t decayed_v_pack,
           uintptr_t state_f32, uintptr_t delta_f32,
           int S, int num_k_heads, int num_v_heads,
           int head_dim, int qk_group, uintptr_t stream) {
            flash_rt::kernels::linear_attention::
                gdn_wy_chunk_h_b64_bf16_cublaslt_f32state(
                    to_ptr(k_l2), to_ptr(u), to_ptr(w), to_ptr(g_cumsum),
                    to_ptr(state), to_ptr(h0), to_ptr(v_new),
                    to_ptr(k_pack_hv), to_ptr(w_pack), to_ptr(u_pack),
                    to_ptr(wh_pack), to_ptr(decayed_v_pack),
                    to_ptr(state_f32), to_ptr(delta_f32),
                    S, num_k_heads, num_v_heads, head_dim, qk_group,
                    to_stream(stream));
        },
        py::arg("k_l2"), py::arg("u"), py::arg("w"),
        py::arg("g_cumsum"), py::arg("state"),
        py::arg("h0"), py::arg("v_new"),
        py::arg("k_pack_hv"), py::arg("w_pack"), py::arg("u_pack"),
        py::arg("wh_pack"), py::arg("decayed_v_pack"),
        py::arg("state_f32"), py::arg("delta_f32"),
        py::arg("S"), py::arg("num_k_heads"), py::arg("num_v_heads"),
        py::arg("head_dim"), py::arg("qk_group"),
        py::arg("stream") = 0);

    m.def("linear_attn_gdn_wy_chunk_h_b64_bf16_cublaslt_f32gemm",
        [](uintptr_t k_l2, uintptr_t u, uintptr_t w,
           uintptr_t g_cumsum, uintptr_t state,
           uintptr_t h0, uintptr_t v_new,
           uintptr_t k_pack_hv, uintptr_t w_pack, uintptr_t u_pack,
           uintptr_t wh_pack, uintptr_t decayed_v_pack,
           uintptr_t state_f32, uintptr_t chunk_f32, uintptr_t acc_f32,
           int S, int num_k_heads, int num_v_heads,
           int head_dim, int qk_group, uintptr_t stream) {
            flash_rt::kernels::linear_attention::
                gdn_wy_chunk_h_b64_bf16_cublaslt_f32gemm(
                    to_ptr(k_l2), to_ptr(u), to_ptr(w), to_ptr(g_cumsum),
                    to_ptr(state), to_ptr(h0), to_ptr(v_new),
                    to_ptr(k_pack_hv), to_ptr(w_pack), to_ptr(u_pack),
                    to_ptr(wh_pack), to_ptr(decayed_v_pack),
                    to_ptr(state_f32), to_ptr(chunk_f32), to_ptr(acc_f32),
                    S, num_k_heads, num_v_heads, head_dim, qk_group,
                    to_stream(stream));
        },
        py::arg("k_l2"), py::arg("u"), py::arg("w"),
        py::arg("g_cumsum"), py::arg("state"),
        py::arg("h0"), py::arg("v_new"),
        py::arg("k_pack_hv"), py::arg("w_pack"), py::arg("u_pack"),
        py::arg("wh_pack"), py::arg("decayed_v_pack"),
        py::arg("state_f32"), py::arg("chunk_f32"), py::arg("acc_f32"),
        py::arg("S"), py::arg("num_k_heads"), py::arg("num_v_heads"),
        py::arg("head_dim"), py::arg("qk_group"),
        py::arg("stream") = 0);

    m.def("linear_attn_gdn_wy_chunk_h_b64_bf16_cublaslt_f32gemm_packed_wu",
        [](uintptr_t k_l2, uintptr_t w_pack, uintptr_t u_pack,
           uintptr_t g_cumsum, uintptr_t state,
           uintptr_t h0, uintptr_t v_new,
           uintptr_t k_pack_hv, uintptr_t decayed_v_pack,
           uintptr_t state_f32, uintptr_t chunk_f32, uintptr_t acc_f32,
           int S, int num_k_heads, int num_v_heads,
           int head_dim, int qk_group, uintptr_t stream) {
            flash_rt::kernels::linear_attention::
                gdn_wy_chunk_h_b64_bf16_cublaslt_f32gemm_packed_wu(
                    to_ptr(k_l2), to_ptr(w_pack), to_ptr(u_pack),
                    to_ptr(g_cumsum), to_ptr(state), to_ptr(h0),
                    to_ptr(v_new), to_ptr(k_pack_hv),
                    to_ptr(decayed_v_pack), to_ptr(state_f32),
                    to_ptr(chunk_f32), to_ptr(acc_f32),
                    S, num_k_heads, num_v_heads, head_dim, qk_group,
                    to_stream(stream));
        },
        py::arg("k_l2"), py::arg("w_pack"), py::arg("u_pack"),
        py::arg("g_cumsum"), py::arg("state"),
        py::arg("h0"), py::arg("v_new"),
        py::arg("k_pack_hv"), py::arg("decayed_v_pack"),
        py::arg("state_f32"), py::arg("chunk_f32"), py::arg("acc_f32"),
        py::arg("S"), py::arg("num_k_heads"), py::arg("num_v_heads"),
        py::arg("head_dim"), py::arg("qk_group"),
        py::arg("stream") = 0);

    m.def("linear_attn_gdn_wy_chunk_h_b64_bf16_cublaslt_packed_wu",
        [](uintptr_t k_l2, uintptr_t w_pack, uintptr_t u_pack,
           uintptr_t g_cumsum, uintptr_t state,
           uintptr_t h0, uintptr_t v_new,
           uintptr_t k_pack_hv, uintptr_t wh_pack,
           uintptr_t decayed_v_pack,
           int S, int num_k_heads, int num_v_heads,
           int head_dim, int qk_group, uintptr_t stream) {
            flash_rt::kernels::linear_attention::
                gdn_wy_chunk_h_b64_bf16_cublaslt_packed_wu(
                    to_ptr(k_l2), to_ptr(w_pack), to_ptr(u_pack),
                    to_ptr(g_cumsum), to_ptr(state), to_ptr(h0),
                    to_ptr(v_new), to_ptr(k_pack_hv), to_ptr(wh_pack),
                    to_ptr(decayed_v_pack),
                    S, num_k_heads, num_v_heads, head_dim, qk_group,
                    to_stream(stream));
        },
        py::arg("k_l2"), py::arg("w_pack"), py::arg("u_pack"),
        py::arg("g_cumsum"), py::arg("state"),
        py::arg("h0"), py::arg("v_new"),
        py::arg("k_pack_hv"), py::arg("wh_pack"),
        py::arg("decayed_v_pack"),
        py::arg("S"), py::arg("num_k_heads"), py::arg("num_v_heads"),
        py::arg("head_dim"), py::arg("qk_group"),
        py::arg("stream") = 0);

    // FLA-style mma.sync + cp.async chunk_h kernel.
    // RAW input layout, head_dim must be 128. See .cuh for shape contract.
    // v_new_packed and k_pack_hv are optional packed side outputs (pass 0 to skip).
    m.def("linear_attn_gdn_wy_chunk_h_b64_bf16_mma_fla",
        [](uintptr_t k_l2, uintptr_t w, uintptr_t u,
           uintptr_t g_cumsum, uintptr_t state,
           uintptr_t h_out, uintptr_t v_new,
           uintptr_t v_new_packed, uintptr_t k_pack_hv,
           int S, int num_k_heads, int num_v_heads,
           int head_dim, int qk_group, uintptr_t stream) {
            flash_rt::kernels::linear_attention::
                gdn_wy_chunk_h_b64_bf16_mma_fla(
                    to_ptr(k_l2), to_ptr(w), to_ptr(u),
                    to_ptr(g_cumsum), to_ptr(state),
                    to_ptr(h_out), to_ptr(v_new),
                    to_ptr(v_new_packed), to_ptr(k_pack_hv),
                    S, num_k_heads, num_v_heads, head_dim, qk_group,
                    to_stream(stream));
        },
        py::arg("k_l2"), py::arg("w"), py::arg("u"),
        py::arg("g_cumsum"), py::arg("state"),
        py::arg("h_out"), py::arg("v_new"),
        py::arg("v_new_packed"), py::arg("k_pack_hv"),
        py::arg("S"), py::arg("num_k_heads"), py::arg("num_v_heads"),
        py::arg("head_dim"), py::arg("qk_group"),
        py::arg("stream") = 0);

    m.def("qwen36_gdn_wy_solve_tril_b64_f32",
        [](uintptr_t A, uintptr_t Ai, int S, uintptr_t stream) {
            flash_rt::kernels::qwen36_gdn_wy_solve_tril_b64_f32(
                to_ptr(A), to_ptr(Ai), S, to_stream(stream));
        },
        py::arg("A"), py::arg("Ai"), py::arg("S"),
        py::arg("stream") = 0);

    m.def("qwen36_gdn_wy_recompute_wu_b64_bf16",
        [](uintptr_t k16_l2, uintptr_t v48, uintptr_t beta,
           uintptr_t g_cumsum, uintptr_t Ai,
           uintptr_t w48, uintptr_t u48,
           int S, uintptr_t stream) {
            flash_rt::kernels::qwen36_gdn_wy_recompute_wu_b64_bf16(
                to_ptr(k16_l2), to_ptr(v48), to_ptr(beta),
                to_ptr(g_cumsum), to_ptr(Ai),
                to_ptr(w48), to_ptr(u48),
                S, to_stream(stream));
        },
        py::arg("k16_l2"), py::arg("v48"), py::arg("beta"),
        py::arg("g_cumsum"), py::arg("Ai"),
        py::arg("w48"), py::arg("u48"),
        py::arg("S"), py::arg("stream") = 0);

    m.def("qwen36_gdn_wy_chunk_h_b64_bf16",
        [](uintptr_t k16_l2, uintptr_t u48, uintptr_t w48,
           uintptr_t g_cumsum, uintptr_t state,
           uintptr_t h0, uintptr_t v_new,
           int S, uintptr_t stream) {
            flash_rt::kernels::qwen36_gdn_wy_chunk_h_b64_bf16(
                to_ptr(k16_l2), to_ptr(u48), to_ptr(w48),
                to_ptr(g_cumsum), to_ptr(state),
                to_ptr(h0), to_ptr(v_new),
                S, to_stream(stream));
        },
        py::arg("k16_l2"), py::arg("u48"), py::arg("w48"),
        py::arg("g_cumsum"), py::arg("state"),
        py::arg("h0"), py::arg("v_new"),
        py::arg("S"), py::arg("stream") = 0);

    m.def("qwen36_gdn_wy_output_o_b64_bf16",
        [](uintptr_t q16_l2, uintptr_t k16_l2, uintptr_t v_new,
           uintptr_t h0, uintptr_t g_cumsum, uintptr_t out,
           int S, uintptr_t stream) {
            flash_rt::kernels::qwen36_gdn_wy_output_o_b64_bf16(
                to_ptr(q16_l2), to_ptr(k16_l2), to_ptr(v_new),
                to_ptr(h0), to_ptr(g_cumsum), to_ptr(out),
                S, to_stream(stream));
        },
        py::arg("q16_l2"), py::arg("k16_l2"), py::arg("v_new"),
        py::arg("h0"), py::arg("g_cumsum"), py::arg("out"),
        py::arg("S"), py::arg("stream") = 0);
#endif  // FLASHRT_HAVE_QWEN36_KERNELS (gated_deltanet + linear_attention WY)

#ifdef ENABLE_CUTLASS_SM120_BLOCK_FP8
    // Path B: native CUTLASS block-128 FP8 GEMM on SM120a — no
    // dequant intermediate, ~12-13x faster than Path D for Qwen3.6
    // shapes. Drop-in replacement (no scratch buffers needed).
    m.def("fp8_block128_gemm_cutlass_sm120_bf16out",
        [](uintptr_t A, uintptr_t B, uintptr_t D,
           int M, int N, int K,
           uintptr_t act_scale, uintptr_t w_scale,
           uintptr_t stream, int schedule) {
            flash_rt::gemm::fp8_block128_gemm_cutlass_sm120_bf16out(
                to_ptr(A), to_ptr(B), to_ptr(D),
                M, N, K,
                reinterpret_cast<const float*>(act_scale),
                reinterpret_cast<const float*>(w_scale),
                to_stream(stream), schedule);
        },
        py::arg("A"), py::arg("B"), py::arg("D"),
        py::arg("M"), py::arg("N"), py::arg("K"),
        py::arg("act_block_scale"), py::arg("w_block_scale"),
        py::arg("stream") = 0, py::arg("schedule") = -1);

    // Same GEMM with a per-column (N,) bf16 bias fused in the epilogue.
    m.def("fp8_block128_gemm_cutlass_sm120_bf16out_bias",
        [](uintptr_t A, uintptr_t B, uintptr_t D, uintptr_t bias,
           int M, int N, int K,
           uintptr_t act_scale, uintptr_t w_scale,
           uintptr_t stream) {
            flash_rt::gemm::fp8_block128_gemm_cutlass_sm120_bf16out_bias(
                to_ptr(A), to_ptr(B), to_ptr(D), to_ptr(bias),
                M, N, K,
                reinterpret_cast<const float*>(act_scale),
                reinterpret_cast<const float*>(w_scale),
                to_stream(stream));
        },
        py::arg("A"), py::arg("B"), py::arg("D"), py::arg("bias"),
        py::arg("M"), py::arg("N"), py::arg("K"),
        py::arg("act_block_scale"), py::arg("w_block_scale"),
        py::arg("stream") = 0);


    // Hand-tuned inline-PTX FP8 GEMM (no cutlass scaffold).
#define BIND_HANDTUNED(NAME)                                                 \
    m.def("ht_" #NAME,                                                       \
        [](uintptr_t A, uintptr_t B, uintptr_t D,                            \
           int M, int N, int K, float alpha, uintptr_t stream) {             \
            return flash_rt::gemm::smallM_hand::NAME(                        \
                to_ptr(A), to_ptr(B), to_ptr(D),                             \
                M, N, K, alpha, to_stream(stream));                          \
        },                                                                   \
        py::arg("A"), py::arg("B"), py::arg("D"),                            \
        py::arg("M"), py::arg("N"), py::arg("K"), py::arg("alpha"),          \
        py::arg("stream") = 0)

    BIND_HANDTUNED(fp8_gemm_16x64x128_w4);
    BIND_HANDTUNED(fp8_gemm_16x128x128_w4);
    BIND_HANDTUNED(fp8_gemm_16x256x128_w8);
    BIND_HANDTUNED(fp8_gemm_32x64x128_w4);
    BIND_HANDTUNED(fp8_gemm_32x128x128_w4);
    BIND_HANDTUNED(fp8_gemm_32x128x128_w8);
    BIND_HANDTUNED(fp8_gemm_16x64x128_w4_s3);
    BIND_HANDTUNED(fp8_gemm_16x128x128_w4_s3);
    BIND_HANDTUNED(fp8_gemm_32x64x128_w4_s3);
    BIND_HANDTUNED(fp8_gemm_32x128x128_w4_s3);
    BIND_HANDTUNED(fp8_gemm_16x64x256_w4);
    BIND_HANDTUNED(fp8_gemm_16x128x256_w4);
    BIND_HANDTUNED(fp8_gemm_32x64x256_w4);
    BIND_HANDTUNED(fp8_gemm_32x128x256_w4);
    BIND_HANDTUNED(fp8_gemm_16x192x128_w4);
    BIND_HANDTUNED(fp8_gemm_16x192x128_w8);
    BIND_HANDTUNED(fp8_gemm_32x192x128_w4);
    BIND_HANDTUNED(fp8_gemm_16x64x128_w4_s4);
    BIND_HANDTUNED(fp8_gemm_32x64x128_w4_s4);
    BIND_HANDTUNED(fp8_gemm_16x384x128_w8);
    BIND_HANDTUNED(fp8_gemm_32x384x128_w8);
    BIND_HANDTUNED(fp8_gemm_16x64x128_w8);
    BIND_HANDTUNED(fp8_gemm_32x64x128_w8);
    BIND_HANDTUNED(fp8_gemm_32x64x128_w4_s5);
    BIND_HANDTUNED(fp8_gemm_16x64x64_w4);
    BIND_HANDTUNED(fp8_gemm_16x128x64_w4);
    BIND_HANDTUNED(fp8_gemm_32x64x64_w4);
    BIND_HANDTUNED(fp8_gemm_32x128x64_w4);
    BIND_HANDTUNED(fp8_gemm_16x64x64_w4_s3);
    BIND_HANDTUNED(fp8_gemm_16x64x64_w4_s4);
    BIND_HANDTUNED(fp8_gemm_16x384x128_w4_big);
    BIND_HANDTUNED(fp8_gemm_32x384x128_w4_big);
    BIND_HANDTUNED(fp8_gemm_16x512x128_w8_big);
    BIND_HANDTUNED(fp8_gemm_16x256x128_w4_big);
    BIND_HANDTUNED(fp8_gemm_32x256x128_w4_big);
    BIND_HANDTUNED(fp8_gemm_64x64x128_w4);
    BIND_HANDTUNED(fp8_gemm_64x128x128_w4);
    BIND_HANDTUNED(fp8_gemm_64x128x128_w8);
    BIND_HANDTUNED(fp8_gemm_128x64x128_w4);
    BIND_HANDTUNED(fp8_gemm_128x128x128_w4);
    BIND_HANDTUNED(fp8_gemm_128x128x128_w8);
    BIND_HANDTUNED(fp8_gemm_64x256x128_w4_big);
    BIND_HANDTUNED(fp8_gemm_64x256x128_w8_big);
    BIND_HANDTUNED(fp8_gemm_128x256x128_w8_big);

#undef BIND_HANDTUNED

    // ldmatrix + 128B swizzle variants (v2 hand-tuned).
#define BIND_LDMATRIX(NAME)                                                  \
    m.def("ht_" #NAME,                                                       \
        [](uintptr_t A, uintptr_t B, uintptr_t D,                            \
           int M, int N, int K, float alpha, uintptr_t stream) {             \
            return flash_rt::gemm::smallM_ld::NAME(                          \
                to_ptr(A), to_ptr(B), to_ptr(D),                             \
                M, N, K, alpha, to_stream(stream));                          \
        },                                                                   \
        py::arg("A"), py::arg("B"), py::arg("D"),                            \
        py::arg("M"), py::arg("N"), py::arg("K"), py::arg("alpha"),          \
        py::arg("stream") = 0)

    BIND_LDMATRIX(ld_fp8_gemm_16x64x128_w4);
    BIND_LDMATRIX(ld_fp8_gemm_16x128x128_w4);
    BIND_LDMATRIX(ld_fp8_gemm_16x256x128_w8);
    BIND_LDMATRIX(ld_fp8_gemm_32x64x128_w4);
    BIND_LDMATRIX(ld_fp8_gemm_32x128x128_w4);
    BIND_LDMATRIX(ld_fp8_gemm_32x128x128_w8);
    BIND_LDMATRIX(ld_fp8_gemm_16x64x128_w4_s3);
    BIND_LDMATRIX(ld_fp8_gemm_16x128x128_w4_s3);
    BIND_LDMATRIX(ld_fp8_gemm_32x64x128_w4_s3);
    BIND_LDMATRIX(ld_fp8_gemm_32x128x128_w4_s3);
    BIND_LDMATRIX(ld_fp8_gemm_16x192x128_w4);
    BIND_LDMATRIX(ld_fp8_gemm_32x192x128_w4);
    BIND_LDMATRIX(ld_fp8_gemm_16x64x128_w4_s4);
    BIND_LDMATRIX(ld_fp8_gemm_16x64x128_w4_s5);
    BIND_LDMATRIX(ld_fp8_gemm_32x64x128_w4_s4);
    BIND_LDMATRIX(ld_fp8_gemm_32x64x128_w4_s5);
    BIND_LDMATRIX(ld_fp8_gemm_16x128x128_w4_s4);
    BIND_LDMATRIX(ld_fp8_gemm_32x128x128_w4_s4);
    BIND_LDMATRIX(ld_fp8_gemm_16x64x256_w4);
    BIND_LDMATRIX(ld_fp8_gemm_16x128x256_w4);
    BIND_LDMATRIX(ld_fp8_gemm_32x64x256_w4);
    BIND_LDMATRIX(ld_fp8_gemm_32x128x256_w4);
    BIND_LDMATRIX(ld_fp8_gemm_16x64x256_w4_s3);
    BIND_LDMATRIX(ld_fp8_gemm_16x64x64_w4);
    BIND_LDMATRIX(ld_fp8_gemm_16x128x64_w4);
    BIND_LDMATRIX(ld_fp8_gemm_32x64x64_w4);
    BIND_LDMATRIX(ld_fp8_gemm_16x64x64_w4_s3);
    BIND_LDMATRIX(ld_fp8_gemm_16x64x64_w4_s4);
    // und_qkv attack variants (M=188, K=512)
    BIND_LDMATRIX(ld_fp8_gemm_64x64x128_w4);
    BIND_LDMATRIX(ld_fp8_gemm_64x128x128_w4);
    BIND_LDMATRIX(ld_fp8_gemm_64x64x256_w4);
    BIND_LDMATRIX(ld_fp8_gemm_64x128x256_w4);
    BIND_LDMATRIX(ld_fp8_gemm_64x64x256_w4_s3);
    BIND_LDMATRIX(ld_fp8_gemm_32x64x256_w4_s3);
    BIND_LDMATRIX(ld_fp8_gemm_32x128x256_w4_s3);
    BIND_LDMATRIX(ld_fp8_gemm_128x64x128_w4);
    BIND_LDMATRIX(ld_fp8_gemm_128x128x128_w4);
#undef BIND_LDMATRIX


    // SplitK variants — extra `k_split` int + scratch fp32 buffer ptr.
#define BIND_SPLITK(NAME)                                                    \
    m.def("ht_" #NAME,                                                       \
        [](uintptr_t A, uintptr_t B, uintptr_t D,                            \
           int M, int N, int K, int k_split, float alpha,                    \
           uintptr_t scratch, uintptr_t stream) {                            \
            return flash_rt::gemm::smallM_splitk::NAME(                      \
                to_ptr(A), to_ptr(B), to_ptr(D),                             \
                M, N, K, k_split, alpha, to_ptr(scratch),                    \
                to_stream(stream));                                          \
        },                                                                   \
        py::arg("A"), py::arg("B"), py::arg("D"),                            \
        py::arg("M"), py::arg("N"), py::arg("K"),                            \
        py::arg("k_split"), py::arg("alpha"), py::arg("scratch"),            \
        py::arg("stream") = 0)

    BIND_SPLITK(splitk_fp8_gemm_16x64x128_w4);
    BIND_SPLITK(splitk_fp8_gemm_16x64x256_w4);
    BIND_SPLITK(splitk_fp8_gemm_32x64x128_w4);

#undef BIND_SPLITK

    // Block-128-scaled split-K: A/B block-128 FP8 + (M,K/128)/(N/128,K/128)
    // fp32 scales. alpha is folded into the scales (pass 1).
    m.def("splitk_b128_fp8_gemm_32x64x128_w4",
        [](uintptr_t A, uintptr_t B, uintptr_t AS, uintptr_t WS, uintptr_t D,
           int M, int N, int K, int Kb, int k_split, uintptr_t scratch,
           uintptr_t stream) {
            return flash_rt::gemm::smallM_splitk::splitk_b128_fp8_gemm_32x64x128_w4(
                to_ptr(A), to_ptr(B),
                reinterpret_cast<const float*>(AS),
                reinterpret_cast<const float*>(WS),
                to_ptr(D), M, N, K, Kb, k_split, to_ptr(scratch),
                to_stream(stream));
        },
        py::arg("A"), py::arg("B"), py::arg("AS"), py::arg("WS"), py::arg("D"),
        py::arg("M"), py::arg("N"), py::arg("K"), py::arg("Kb"),
        py::arg("k_split"), py::arg("scratch"), py::arg("stream") = 0);
#endif  // ENABLE_CUTLASS_SM120_BLOCK_FP8

#ifdef FLASHRT_PI05_DECODER_SKINNY_SM120
    // Skinny FP8 decoder GEMM family (sm_120a): K-split partials + fused consumers,
    // optional programmatic dependent launch. See kernels/pi05/pi05_decoder_skinny_fp8_sm120.cuh.
    m.def("pi05_dec_skinny_available", []() {
        int dev = 0, major = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
        return major == 12;
    });
    m.def("pi05_dec_skinny_config_count", []() { return flash_rt::pi05_dec_skinny::config_count(); });
    m.def("pi05_dec_skinny_config_k_chunk", [](int cfg) { return flash_rt::pi05_dec_skinny::config_k_chunk(cfg); },
          py::arg("cfg"));
    m.def("pi05_dec_skinny_config_supports", [](int cfg, int N, int K) {
        return flash_rt::pi05_dec_skinny::config_supports(cfg, N, K);
    }, py::arg("cfg"), py::arg("N"), py::arg("K"));
    m.def("pi05_dec_skinny_gemm", [](uintptr_t A, uintptr_t W, uintptr_t partials,
                                int M, int N, int K, int cfg, bool pdl, uintptr_t stream) {
        return flash_rt::pi05_dec_skinny::gemm(to_ptr(A), to_ptr(W), typed_ptr<float>(partials),
                                          M, N, K, cfg, pdl, to_stream(stream));
    }, py::arg("A"), py::arg("W"), py::arg("partials"), py::arg("M"), py::arg("N"), py::arg("K"),
       py::arg("cfg"), py::arg("pdl") = true, py::arg("stream") = 0);
    m.def("pi05_dec_skinny_gemm_bf16_act", [](uintptr_t A, uintptr_t a_scale, uintptr_t W, uintptr_t partials,
                                         int M, int N, int K, int cfg, bool pdl, uintptr_t stream) {
        return flash_rt::pi05_dec_skinny::gemm_bf16_act(typed_ptr<__nv_bfloat16>(A), typed_ptr<float>(a_scale),
                                                   to_ptr(W), typed_ptr<float>(partials),
                                                   M, N, K, cfg, pdl, to_stream(stream));
    }, py::arg("A"), py::arg("a_scale"), py::arg("W"), py::arg("partials"), py::arg("M"), py::arg("N"),
       py::arg("K"), py::arg("cfg"), py::arg("pdl") = true, py::arg("stream") = 0);
    m.def("pi05_dec_skinny_sum_rope", [](uintptr_t partials, int splits, uintptr_t a_scale, uintptr_t w_scale,
                                    uintptr_t rope, uintptr_t Q, uintptr_t K, uintptr_t V, uintptr_t devpos,
                                    int rows, int q_dim, int k_dim, int v_dim, int head_dim,
                                    int sample_rows, long long kv_sample_stride, bool pdl,
                                    uintptr_t stream) {
        return flash_rt::pi05_dec_skinny::sum_rope(typed_ptr<float>(partials), splits, typed_ptr<float>(a_scale),
                                              typed_ptr<float>(w_scale), typed_ptr<__nv_bfloat16>(rope),
                                              typed_ptr<__nv_bfloat16>(Q), typed_ptr<__nv_bfloat16>(K),
                                              typed_ptr<__nv_bfloat16>(V), typed_ptr<int>(devpos),
                                              rows, q_dim, k_dim, v_dim, head_dim, sample_rows,
                                              kv_sample_stride, pdl, to_stream(stream));
    }, py::arg("partials"), py::arg("splits"), py::arg("a_scale"), py::arg("w_scale"), py::arg("rope"),
       py::arg("Q"), py::arg("K"), py::arg("V"), py::arg("devpos"), py::arg("rows"), py::arg("q_dim"),
       py::arg("k_dim"), py::arg("v_dim"), py::arg("head_dim"), py::arg("sample_rows") = 0,
       py::arg("kv_sample_stride") = 0, py::arg("pdl") = true, py::arg("stream") = 0);
    m.def("pi05_dec_skinny_residual_ada_norm", [](uintptr_t partials, int splits, uintptr_t a_scale, uintptr_t w_scale,
                                             uintptr_t residual, uintptr_t gate, uintptr_t weight, uintptr_t style,
                                             uintptr_t out_fp8, uintptr_t out_bf16, uintptr_t out_scale,
                                             uintptr_t gate_out, int rows, int dim, float eps, bool pdl,
                                             uintptr_t stream) {
        return flash_rt::pi05_dec_skinny::residual_ada_norm(
            typed_ptr<float>(partials), splits, typed_ptr<float>(a_scale), typed_ptr<float>(w_scale),
            typed_ptr<__nv_bfloat16>(residual), typed_ptr<__nv_bfloat16>(gate), typed_ptr<__nv_bfloat16>(weight),
            typed_ptr<__nv_bfloat16>(style), typed_ptr<__nv_fp8_e4m3>(out_fp8), typed_ptr<__nv_bfloat16>(out_bf16),
            typed_ptr<float>(out_scale), typed_ptr<__nv_bfloat16>(gate_out), rows, dim, eps, pdl, to_stream(stream));
    }, py::arg("partials"), py::arg("splits"), py::arg("a_scale"), py::arg("w_scale"), py::arg("residual"),
       py::arg("gate"), py::arg("weight"), py::arg("style"), py::arg("out_fp8") = 0, py::arg("out_bf16") = 0,
       py::arg("out_scale") = 0, py::arg("gate_out") = 0, py::arg("rows") = 0, py::arg("dim") = 1024,
       py::arg("eps") = 1e-6f, py::arg("pdl") = true, py::arg("stream") = 0);
    m.def("pi05_dec_skinny_residual_gate_mul", [](uintptr_t partials, int splits, uintptr_t a_scale, uintptr_t w_scale,
                                             uintptr_t residual, uintptr_t gate, int rows, int dim, bool pdl,
                                             uintptr_t stream) {
        return flash_rt::pi05_dec_skinny::residual_gate_mul(
            typed_ptr<float>(partials), splits, typed_ptr<float>(a_scale), typed_ptr<float>(w_scale),
            typed_ptr<__nv_bfloat16>(residual), typed_ptr<__nv_bfloat16>(gate), rows, dim, pdl, to_stream(stream));
    }, py::arg("partials"), py::arg("splits"), py::arg("a_scale"), py::arg("w_scale"), py::arg("residual"),
       py::arg("gate"), py::arg("rows"), py::arg("dim"), py::arg("pdl") = true, py::arg("stream") = 0);
    m.def("pi05_dec_skinny_gate_gelu_fp8", [](uintptr_t partials, int splits, uintptr_t a_scale, uintptr_t w_scale,
                                         uintptr_t out, int rows, int half, uintptr_t out_scale, bool pdl,
                                         uintptr_t stream) {
        return flash_rt::pi05_dec_skinny::gate_gelu_fp8(
            typed_ptr<float>(partials), splits, typed_ptr<float>(a_scale), typed_ptr<float>(w_scale),
            typed_ptr<__nv_fp8_e4m3>(out), rows, half, typed_ptr<float>(out_scale), pdl, to_stream(stream));
    }, py::arg("partials"), py::arg("splits"), py::arg("a_scale"), py::arg("w_scale"), py::arg("out"),
       py::arg("rows"), py::arg("half"), py::arg("out_scale"), py::arg("pdl") = true, py::arg("stream") = 0);
    m.def("pi05_dec_skinny_attn_splits", [](int kv_len) { return flash_rt::pi05_dec_skinny::attn_splits(kv_len); },
          py::arg("kv_len"));
    m.def("pi05_dec_skinny_attn_scratch_floats", [](int splits, int samples, int heads) {
        return flash_rt::pi05_dec_skinny::attn_scratch_floats(splits, samples, heads);
    }, py::arg("splits"), py::arg("samples"), py::arg("heads"));
    m.def("pi05_dec_skinny_attn", [](uintptr_t Q, uintptr_t K, uintptr_t V, uintptr_t O, int rows_per_sample,
                                int samples, int heads, int q_row_stride, int kv_len, uintptr_t seqused,
                                long long kv_sample_stride, float scale, uintptr_t scratch, uintptr_t counters,
                                bool pdl, uintptr_t stream) {
        return flash_rt::pi05_dec_skinny::attn(
            typed_ptr<__nv_bfloat16>(Q), typed_ptr<__nv_bfloat16>(K), typed_ptr<__nv_bfloat16>(V),
            typed_ptr<__nv_bfloat16>(O), rows_per_sample, samples, heads, q_row_stride, kv_len,
            typed_ptr<int>(seqused), kv_sample_stride, scale, typed_ptr<float>(scratch),
            typed_ptr<int>(counters), pdl, to_stream(stream));
    }, py::arg("Q"), py::arg("K"), py::arg("V"), py::arg("O"), py::arg("rows_per_sample"), py::arg("samples"),
       py::arg("heads"), py::arg("q_row_stride"), py::arg("kv_len"), py::arg("seqused"), py::arg("kv_sample_stride"),
       py::arg("scale"), py::arg("scratch"), py::arg("counters"), py::arg("pdl") = true, py::arg("stream") = 0);
    m.def("pi05_dec_skinny_action_in_norm", [](uintptr_t noise, uintptr_t w_in, uintptr_t b_in, uintptr_t x,
                                          uintptr_t weight, uintptr_t style, uintptr_t out, uintptr_t gate_out,
                                          uintptr_t out_scale, int rows, float eps, bool pdl, uintptr_t stream) {
        return flash_rt::pi05_dec_skinny::action_in_norm(
            typed_ptr<__nv_bfloat16>(noise), typed_ptr<__nv_bfloat16>(w_in), typed_ptr<__nv_bfloat16>(b_in),
            typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(weight), typed_ptr<__nv_bfloat16>(style),
            typed_ptr<__nv_fp8_e4m3>(out), typed_ptr<__nv_bfloat16>(gate_out), typed_ptr<float>(out_scale),
            rows, eps, pdl, to_stream(stream));
    }, py::arg("noise"), py::arg("w_in"), py::arg("b_in"), py::arg("x"), py::arg("weight"), py::arg("style"),
       py::arg("out"), py::arg("gate_out"), py::arg("out_scale"), py::arg("rows"), py::arg("eps") = 1e-6f,
       py::arg("pdl") = true, py::arg("stream") = 0);
    m.def("pi05_dec_skinny_action_out_residual", [](uintptr_t x, uintptr_t w_out, uintptr_t b_out, uintptr_t action,
                                               uintptr_t noise, uintptr_t trace_x, uintptr_t trace_delta, int rows,
                                               bool pdl, uintptr_t stream) {
        return flash_rt::pi05_dec_skinny::action_out_residual(
            typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(w_out), typed_ptr<__nv_bfloat16>(b_out),
            typed_ptr<__nv_bfloat16>(action), typed_ptr<__nv_bfloat16>(noise), typed_ptr<__nv_bfloat16>(trace_x),
            typed_ptr<__nv_bfloat16>(trace_delta), rows, pdl, to_stream(stream));
    }, py::arg("x"), py::arg("w_out"), py::arg("b_out"), py::arg("action"), py::arg("noise"),
       py::arg("trace_x") = 0, py::arg("trace_delta") = 0, py::arg("rows") = 0, py::arg("pdl") = true,
       py::arg("stream") = 0);
#ifdef ENABLE_PI05_SDE
    m.def("pi05_dec_skinny_action_out_residual_sde", [](uintptr_t x, uintptr_t w_out, uintptr_t b_out, uintptr_t action,
                                                   uintptr_t noise, uintptr_t trace_x, uintptr_t trace_delta,
                                                   uintptr_t eps, uintptr_t sigma, int rows, bool pdl,
                                                   uintptr_t stream) {
        return flash_rt::pi05_dec_skinny::action_out_residual_sde(
            typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(w_out), typed_ptr<__nv_bfloat16>(b_out),
            typed_ptr<__nv_bfloat16>(action), typed_ptr<__nv_bfloat16>(noise), typed_ptr<__nv_bfloat16>(trace_x),
            typed_ptr<__nv_bfloat16>(trace_delta), typed_ptr<__nv_bfloat16>(eps), typed_ptr<float>(sigma), rows,
            pdl, to_stream(stream));
    }, py::arg("x"), py::arg("w_out"), py::arg("b_out"), py::arg("action"), py::arg("noise"),
       py::arg("trace_x"), py::arg("trace_delta"), py::arg("eps"), py::arg("sigma"), py::arg("rows"),
       py::arg("pdl") = true, py::arg("stream") = 0);
#endif  // ENABLE_PI05_SDE
#endif  // FLASHRT_PI05_DECODER_SKINNY_SM120

#ifdef FLASHRT_PI05_DECODER_FUSED_BF16
    // Fused BF16 passes of the Pi0.5 action expert. See
    // kernels/pi05/pi05_decoder_fused_bf16.cuh.
    m.def("pi05_dec_fused_residual_ada_norm", [](uintptr_t x, uintptr_t residual, uintptr_t gate,
                                                 uintptr_t weight, uintptr_t style, uintptr_t out,
                                                 uintptr_t gate_out, int rows, int dim, float eps,
                                                 uintptr_t stream) {
        return flash_rt::pi05_dec_fused_bf16::residual_ada_norm(
            typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(residual), typed_ptr<__nv_bfloat16>(gate),
            typed_ptr<__nv_bfloat16>(weight), typed_ptr<__nv_bfloat16>(style), typed_ptr<__nv_bfloat16>(out),
            typed_ptr<__nv_bfloat16>(gate_out), rows, dim, eps, to_stream(stream));
    }, py::arg("x"), py::arg("residual"), py::arg("gate"), py::arg("weight"), py::arg("style"),
       py::arg("out"), py::arg("gate_out"), py::arg("rows"), py::arg("dim"), py::arg("eps") = 1e-6f,
       py::arg("stream") = 0);
    m.def("pi05_dec_fused_action_in_norm", [](uintptr_t noise, uintptr_t w_in, uintptr_t b_in,
                                              uintptr_t x, uintptr_t weight, uintptr_t style,
                                              uintptr_t out, uintptr_t gate_out, int rows, float eps,
                                              uintptr_t stream) {
        return flash_rt::pi05_dec_fused_bf16::action_in_norm(
            typed_ptr<__nv_bfloat16>(noise), typed_ptr<__nv_bfloat16>(w_in), typed_ptr<__nv_bfloat16>(b_in),
            typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(weight), typed_ptr<__nv_bfloat16>(style),
            typed_ptr<__nv_bfloat16>(out), typed_ptr<__nv_bfloat16>(gate_out), rows, eps, to_stream(stream));
    }, py::arg("noise"), py::arg("w_in"), py::arg("b_in"), py::arg("x"), py::arg("weight"), py::arg("style"),
       py::arg("out"), py::arg("gate_out"), py::arg("rows"), py::arg("eps") = 1e-6f, py::arg("stream") = 0);
    m.def("pi05_dec_fused_action_out_residual", [](uintptr_t x, uintptr_t w_out, uintptr_t b_out,
                                                   uintptr_t action, uintptr_t noise, uintptr_t trace_x,
                                                   uintptr_t trace_delta, int rows, uintptr_t stream) {
        return flash_rt::pi05_dec_fused_bf16::action_out_residual(
            typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(w_out), typed_ptr<__nv_bfloat16>(b_out),
            typed_ptr<__nv_bfloat16>(action), typed_ptr<__nv_bfloat16>(noise),
            typed_ptr<__nv_bfloat16>(trace_x), typed_ptr<__nv_bfloat16>(trace_delta), rows,
            to_stream(stream));
    }, py::arg("x"), py::arg("w_out"), py::arg("b_out"), py::arg("action"), py::arg("noise"),
       py::arg("trace_x"), py::arg("trace_delta"), py::arg("rows"), py::arg("stream") = 0);
    m.def("pi05_dec_fused_residual_ada_norm_f32m", [](uintptr_t x, uintptr_t residual, uintptr_t gate,
                                                      uintptr_t modulation, uintptr_t out, uintptr_t gate_out,
                                                      int rows, int dim, float eps, uintptr_t stream) {
        return flash_rt::pi05_dec_fused_bf16::residual_ada_norm_f32m(
            typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(residual), typed_ptr<__nv_bfloat16>(gate),
            typed_ptr<float>(modulation), typed_ptr<__nv_bfloat16>(out), typed_ptr<__nv_bfloat16>(gate_out),
            rows, dim, eps, to_stream(stream));
    }, py::arg("x"), py::arg("residual"), py::arg("gate"), py::arg("modulation"), py::arg("out"),
       py::arg("gate_out"), py::arg("rows"), py::arg("dim"), py::arg("eps") = 1e-6f, py::arg("stream") = 0);
    m.def("pi05_dec_fused_action_in_norm_f32", [](uintptr_t noise, uintptr_t w_in, uintptr_t b_in, uintptr_t x,
                                                  uintptr_t modulation, uintptr_t out, uintptr_t gate_out,
                                                  int rows, float eps, uintptr_t stream) {
        return flash_rt::pi05_dec_fused_bf16::action_in_norm_f32(
            typed_ptr<__nv_bfloat16>(noise), typed_ptr<float>(w_in), typed_ptr<float>(b_in),
            typed_ptr<__nv_bfloat16>(x), typed_ptr<float>(modulation), typed_ptr<__nv_bfloat16>(out),
            typed_ptr<__nv_bfloat16>(gate_out), rows, eps, to_stream(stream));
    }, py::arg("noise"), py::arg("w_in"), py::arg("b_in"), py::arg("x"), py::arg("modulation"), py::arg("out"),
       py::arg("gate_out"), py::arg("rows"), py::arg("eps") = 1e-6f, py::arg("stream") = 0);
    m.def("pi05_fused_residual_rms_norm", [](uintptr_t x, uintptr_t residual, uintptr_t weight,
                                             uintptr_t out, int rows, int dim, float eps,
                                             uintptr_t stream) {
        return flash_rt::pi05_dec_fused_bf16::residual_rms_norm(
            typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(residual), typed_ptr<__nv_bfloat16>(weight),
            typed_ptr<__nv_bfloat16>(out), rows, dim, eps, to_stream(stream));
    }, py::arg("x"), py::arg("residual"), py::arg("weight"), py::arg("out"), py::arg("rows"),
       py::arg("dim"), py::arg("eps") = 1e-6f, py::arg("stream") = 0);
    m.def("pi05_fused_residual_rms_norm_f32w", [](uintptr_t x, uintptr_t residual, uintptr_t weight,
                                                  uintptr_t out, int rows, int dim, float eps,
                                                  uintptr_t stream) {
        return flash_rt::pi05_dec_fused_bf16::residual_rms_norm_f32w(
            typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(residual), typed_ptr<float>(weight),
            typed_ptr<__nv_bfloat16>(out), rows, dim, eps, to_stream(stream));
    }, py::arg("x"), py::arg("residual"), py::arg("weight"), py::arg("out"), py::arg("rows"),
       py::arg("dim"), py::arg("eps") = 1e-6f, py::arg("stream") = 0);
    m.def("pi05_fused_rms_norm_f32w", [](uintptr_t x, uintptr_t weight, uintptr_t out, int rows, int dim,
                                         float eps, uintptr_t stream) {
        return flash_rt::pi05_dec_fused_bf16::rms_norm_f32w(
            typed_ptr<__nv_bfloat16>(x), typed_ptr<float>(weight), typed_ptr<__nv_bfloat16>(out),
            rows, dim, eps, to_stream(stream));
    }, py::arg("x"), py::arg("weight"), py::arg("out"), py::arg("rows"), py::arg("dim"),
       py::arg("eps") = 1e-6f, py::arg("stream") = 0);
    m.def("pi05_fused_geglu", [](uintptr_t gate, uintptr_t up, uintptr_t out, long long n,
                                 uintptr_t stream) {
        return flash_rt::pi05_dec_fused_bf16::geglu(
            typed_ptr<__nv_bfloat16>(gate), typed_ptr<__nv_bfloat16>(up), typed_ptr<__nv_bfloat16>(out),
            n, to_stream(stream));
    }, py::arg("gate"), py::arg("up"), py::arg("out"), py::arg("n"), py::arg("stream") = 0);
    m.def("pi05_fused_qkv_split_rope", [](uintptr_t qkv, uintptr_t rope, uintptr_t Q, uintptr_t K,
                                          uintptr_t V, int rows, int heads, int head_dim,
                                          uintptr_t stream) {
        return flash_rt::pi05_dec_fused_bf16::qkv_split_rope(
            typed_ptr<__nv_bfloat16>(qkv), typed_ptr<__nv_bfloat16>(rope), typed_ptr<__nv_bfloat16>(Q),
            typed_ptr<__nv_bfloat16>(K), typed_ptr<__nv_bfloat16>(V), rows, heads, head_dim,
            to_stream(stream));
    }, py::arg("qkv"), py::arg("rope"), py::arg("Q"), py::arg("K"), py::arg("V"), py::arg("rows"),
       py::arg("heads"), py::arg("head_dim"), py::arg("stream") = 0);
    m.def("pi05_iso_keys_model_order", [](uintptr_t src, uintptr_t dst, long long rows, int heads, int head_dim,
                                          uintptr_t stream) {
        return flash_rt::pi05_iso_batch::keys_model_order(typed_ptr<__nv_bfloat16>(src), typed_ptr<__nv_bfloat16>(dst),
                                                          rows, heads, head_dim, to_stream(stream));
    }, py::arg("src"), py::arg("dst"), py::arg("rows"), py::arg("heads"), py::arg("head_dim"), py::arg("stream") = 0);
    m.def("pi05_iso_qkv_split_rope_slab", [](uintptr_t qkv, uintptr_t rope, uintptr_t Q, uintptr_t K,
                                             uintptr_t V, uintptr_t offsets, int samples, int rows_per_sample,
                                             int slab, int heads, int head_dim, uintptr_t stream) {
        return flash_rt::pi05_iso_batch::qkv_split_rope_slab(
            typed_ptr<__nv_bfloat16>(qkv), typed_ptr<__nv_bfloat16>(rope), typed_ptr<__nv_bfloat16>(Q),
            typed_ptr<__nv_bfloat16>(K), typed_ptr<__nv_bfloat16>(V), typed_ptr<int>(offsets), samples,
            rows_per_sample, slab, heads, head_dim, to_stream(stream));
    }, py::arg("qkv"), py::arg("rope"), py::arg("Q"), py::arg("K"), py::arg("V"), py::arg("offsets"),
       py::arg("samples"), py::arg("rows_per_sample"), py::arg("slab"), py::arg("heads"), py::arg("head_dim"),
       py::arg("stream") = 0);
    m.def("pi05_fused_bias_qkv_split", [](uintptr_t qkv, uintptr_t bias, uintptr_t Q, uintptr_t K,
                                          uintptr_t V, int rows, int dim, uintptr_t stream) {
        return flash_rt::pi05_dec_fused_bf16::bias_qkv_split(
            typed_ptr<__nv_bfloat16>(qkv), typed_ptr<__nv_bfloat16>(bias), typed_ptr<__nv_bfloat16>(Q),
            typed_ptr<__nv_bfloat16>(K), typed_ptr<__nv_bfloat16>(V), rows, dim, to_stream(stream));
    }, py::arg("qkv"), py::arg("bias"), py::arg("Q"), py::arg("K"), py::arg("V"), py::arg("rows"),
       py::arg("dim"), py::arg("stream") = 0);
#endif  // FLASHRT_PI05_DECODER_FUSED_BF16

#ifdef FLASHRT_PI05_SM90
    // Attention of the Pi0.5 action rows as one launch (SM90). See
    // kernels/pi05/pi05_decoder_attn_cluster_bf16.cuh.
    m.def("pi05_dec_attn_cluster_max_kv_len", []() {
        return flash_rt::pi05_dec_attn_cluster::max_kv_len();
    });
    m.def("pi05_dec_attn_cluster_scratch_floats", [](int rows, int heads, int kv_len) {
        return flash_rt::pi05_dec_attn_cluster::scratch_floats(rows, heads, kv_len);
    }, py::arg("rows"), py::arg("heads"), py::arg("kv_len"));
    m.def("pi05_dec_attn_cluster", [](uintptr_t Q, uintptr_t K, uintptr_t V, uintptr_t O, int rows,
                                      int heads, int head_dim, int kv_len, uintptr_t seqused, float scale,
                                      uintptr_t scratch, uintptr_t stream) {
        return flash_rt::pi05_dec_attn_cluster::attn(
            typed_ptr<__nv_bfloat16>(Q), typed_ptr<__nv_bfloat16>(K), typed_ptr<__nv_bfloat16>(V),
            typed_ptr<__nv_bfloat16>(O), rows, heads, head_dim, kv_len, typed_ptr<int>(seqused), scale,
            typed_ptr<float>(scratch), to_stream(stream));
    }, py::arg("Q"), py::arg("K"), py::arg("V"), py::arg("O"), py::arg("rows"), py::arg("heads"),
       py::arg("head_dim"), py::arg("kv_len"), py::arg("seqused"), py::arg("scale"), py::arg("scratch"),
       py::arg("stream") = 0);
    m.def("pi05_dec_attn_cluster_qkv", [](uintptr_t qkv, uintptr_t rope, uintptr_t K, uintptr_t V,
                                          uintptr_t O, int rows, int heads, int head_dim, int kv_len,
                                          uintptr_t prefix, int prefix_len, float scale,
                                          uintptr_t scratch, uintptr_t stream) {
        return flash_rt::pi05_dec_attn_cluster::attn_qkv(
            typed_ptr<__nv_bfloat16>(qkv), typed_ptr<__nv_bfloat16>(rope), typed_ptr<__nv_bfloat16>(K),
            typed_ptr<__nv_bfloat16>(V), typed_ptr<__nv_bfloat16>(O), rows, heads, head_dim, kv_len,
            typed_ptr<int>(prefix), prefix_len, scale, typed_ptr<float>(scratch), to_stream(stream));
    }, py::arg("qkv"), py::arg("rope"), py::arg("K"), py::arg("V"), py::arg("O"), py::arg("rows"),
       py::arg("heads"), py::arg("head_dim"), py::arg("kv_len"), py::arg("prefix"),
       py::arg("prefix_len"), py::arg("scale"), py::arg("scratch"), py::arg("stream") = 0);
#endif  // FLASHRT_PI05_SM90

#ifdef FLASHRT_PI05_DECODER_SKINNY_WIDE_SM120
    // The skinny decoder family for up to 64 rows a CTA:
    // kernels/pi05/pi05_decoder_skinny_wide_sm120.cuh.
    m.def("pi05_dec_skinny_wide_gemm", [](uintptr_t A, uintptr_t W, uintptr_t partials, int M, int N, int K, int cfg,
                                          int tiles_per_cta, bool pdl, uintptr_t stream) {
        return flash_rt::pi05_dec_skinny_wide::gemm(to_ptr(A), to_ptr(W), typed_ptr<float>(partials), M, N, K, cfg,
                                                    tiles_per_cta, pdl, to_stream(stream));
    }, py::arg("A"), py::arg("W"), py::arg("partials"), py::arg("M"), py::arg("N"), py::arg("K"), py::arg("cfg"),
       py::arg("tiles_per_cta"), py::arg("pdl") = true, py::arg("stream") = 0);
    m.def("pi05_dec_skinny_wide_gemm_bf16_act", [](uintptr_t A, uintptr_t a_scale, uintptr_t W, uintptr_t partials,
                                                   int M, int N, int K, int cfg, int tiles_per_cta, bool pdl,
                                                   uintptr_t stream) {
        return flash_rt::pi05_dec_skinny_wide::gemm_bf16_act(typed_ptr<__nv_bfloat16>(A), typed_ptr<float>(a_scale),
                                                             to_ptr(W), typed_ptr<float>(partials), M, N, K, cfg,
                                                             tiles_per_cta, pdl, to_stream(stream));
    }, py::arg("A"), py::arg("a_scale"), py::arg("W"), py::arg("partials"), py::arg("M"), py::arg("N"), py::arg("K"),
       py::arg("cfg"), py::arg("tiles_per_cta"), py::arg("pdl") = true, py::arg("stream") = 0);
    m.def("pi05_dec_skinny_wide_attn_splits", [](int kv_len) {
        return flash_rt::pi05_dec_skinny_wide::attn_splits(kv_len);
    }, py::arg("kv_len"));
    m.def("pi05_dec_skinny_wide_attn_scratch_floats", [](int splits, int samples, int heads) {
        return flash_rt::pi05_dec_skinny_wide::attn_scratch_floats(splits, samples, heads);
    }, py::arg("splits"), py::arg("samples"), py::arg("heads"));
    m.def("pi05_dec_skinny_wide_attn", [](uintptr_t Q, uintptr_t K, uintptr_t V, uintptr_t O, int rows_per_sample,
                                          int samples, int heads, int q_row_stride, int kv_len, uintptr_t seqused,
                                          long long kv_sample_stride, float scale, uintptr_t scratch,
                                          int tiles_per_cta, bool pdl, uintptr_t stream) {
        return flash_rt::pi05_dec_skinny_wide::attn(
            typed_ptr<__nv_bfloat16>(Q), typed_ptr<__nv_bfloat16>(K), typed_ptr<__nv_bfloat16>(V),
            typed_ptr<__nv_bfloat16>(O), rows_per_sample, samples, heads, q_row_stride, kv_len,
            typed_ptr<int>(seqused), kv_sample_stride, scale, typed_ptr<float>(scratch), tiles_per_cta, pdl,
            to_stream(stream));
    }, py::arg("Q"), py::arg("K"), py::arg("V"), py::arg("O"), py::arg("rows_per_sample"), py::arg("samples"),
       py::arg("heads"), py::arg("q_row_stride"), py::arg("kv_len"), py::arg("seqused"), py::arg("kv_sample_stride"),
       py::arg("scale"), py::arg("scratch"), py::arg("tiles_per_cta"), py::arg("pdl") = true, py::arg("stream") = 0);
#endif  // FLASHRT_PI05_DECODER_SKINNY_WIDE_SM120

#ifdef FLASHRT_PERIODIC_STYLE_NORMS
    // Adaptive norms whose style row r is r % style_rows (a batch of action
    // chunks over one chunk's styles): kernels/ada_norm_periodic_style.cuh.
    m.def("ada_rms_norm_style_periodic", [](uintptr_t x, uintptr_t weight, uintptr_t style, uintptr_t out,
                                            uintptr_t gate_out, int seq_len, int dim, int style_rows, float eps,
                                            uintptr_t stream) {
        return flash_rt::periodic_style::ada_rms_norm_style(
            typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(weight), typed_ptr<__nv_bfloat16>(style),
            typed_ptr<__nv_bfloat16>(out), typed_ptr<__nv_bfloat16>(gate_out), seq_len, dim, style_rows, eps,
            to_stream(stream));
    }, py::arg("x"), py::arg("weight"), py::arg("style"), py::arg("out"), py::arg("gate_out"),
       py::arg("seq_len"), py::arg("dim"), py::arg("style_rows"), py::arg("eps") = 1e-6f, py::arg("stream") = 0);
    m.def("ada_rms_norm_style_fp8_periodic", [](uintptr_t x, uintptr_t weight, uintptr_t style, uintptr_t out,
                                                uintptr_t gate_out, int seq_len, int dim, int style_rows, float eps,
                                                uintptr_t d_scale, uintptr_t stream) {
        return flash_rt::periodic_style::ada_rms_norm_style_fp8(
            typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(weight), typed_ptr<__nv_bfloat16>(style),
            typed_ptr<__nv_fp8_e4m3>(out), typed_ptr<__nv_bfloat16>(gate_out), seq_len, dim, style_rows, eps,
            reinterpret_cast<const float*>(d_scale), to_stream(stream));
    }, py::arg("x"), py::arg("weight"), py::arg("style"), py::arg("out"), py::arg("gate_out"),
       py::arg("seq_len"), py::arg("dim"), py::arg("style_rows"), py::arg("eps"), py::arg("d_scale"),
       py::arg("stream") = 0);
    m.def("gate_residual_ada_norm_fp8_periodic", [](uintptr_t residual, uintptr_t x, uintptr_t gate,
                                                    uintptr_t weight, uintptr_t style, uintptr_t out,
                                                    uintptr_t gate_out, int seq_len, int dim, int style_rows,
                                                    float eps, uintptr_t d_scale, uintptr_t stream) {
        return flash_rt::periodic_style::gate_residual_ada_norm_fp8(
            typed_ptr<__nv_bfloat16>(residual), typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(gate),
            typed_ptr<__nv_bfloat16>(weight), typed_ptr<__nv_bfloat16>(style), typed_ptr<__nv_fp8_e4m3>(out),
            typed_ptr<__nv_bfloat16>(gate_out), seq_len, dim, style_rows, eps,
            reinterpret_cast<const float*>(d_scale), to_stream(stream));
    }, py::arg("residual"), py::arg("x"), py::arg("gate"), py::arg("weight"), py::arg("style"), py::arg("out"),
       py::arg("gate_out"), py::arg("seq_len"), py::arg("dim"), py::arg("style_rows"), py::arg("eps"),
       py::arg("d_scale"), py::arg("stream") = 0);
#endif  // FLASHRT_PERIODIC_STYLE_NORMS

#ifdef FLASHRT_SHARED_ARITH
    // Kernels of stated arithmetic (the same source a training engine
    // compiles): kernels/shared_arith/shared_arith.cuh.
    m.def("shared_linear_ordered", [](uintptr_t x, uintptr_t w, uintptr_t bias, uintptr_t out, long long rows,
                                      int in_features, int out_features, int lanes, bool x_bf16,
                                      uintptr_t stream) {
        return flash_rt::shared_arith_kernels::linear_ordered(
            reinterpret_cast<const void*>(x), x_bf16, typed_ptr<float>(w), typed_ptr<float>(bias),
            typed_ptr<float>(out), rows, in_features, out_features, lanes, to_stream(stream));
    }, py::arg("x"), py::arg("w"), py::arg("bias"), py::arg("out"), py::arg("rows"), py::arg("in_features"),
       py::arg("out_features"), py::arg("lanes"), py::arg("x_bf16") = false, py::arg("stream") = 0);
    m.def("shared_silu", [](uintptr_t in, uintptr_t out, long long n, uintptr_t stream) {
        return flash_rt::shared_arith_kernels::silu(typed_ptr<float>(in), typed_ptr<float>(out), n, to_stream(stream));
    }, py::arg("in"), py::arg("out"), py::arg("n"), py::arg("stream") = 0);
    m.def("shared_euler_step", [](uintptr_t x, uintptr_t v, float dt, uintptr_t out, uintptr_t out_bf16,
                                  long long n, uintptr_t stream) {
        return flash_rt::shared_arith_kernels::euler_step(
            typed_ptr<float>(x), typed_ptr<float>(v), dt, typed_ptr<float>(out), typed_ptr<uint16_t>(out_bf16), n,
            to_stream(stream));
    }, py::arg("x"), py::arg("v"), py::arg("dt"), py::arg("out"), py::arg("out_bf16"), py::arg("n"),
       py::arg("stream") = 0);
    m.def("shared_affine_step", [](uintptr_t x, uintptr_t v, uintptr_t eps, uintptr_t a, uintptr_t b, uintptr_t sigma,
                                   uintptr_t out, uintptr_t out_bf16, long long n, uintptr_t stream) {
        return flash_rt::shared_arith_kernels::affine_step(
            typed_ptr<float>(x), typed_ptr<float>(v), typed_ptr<float>(eps), typed_ptr<float>(a), typed_ptr<float>(b),
            typed_ptr<float>(sigma), typed_ptr<float>(out), typed_ptr<uint16_t>(out_bf16), n, to_stream(stream));
    }, py::arg("x"), py::arg("v"), py::arg("eps"), py::arg("a"), py::arg("b"), py::arg("sigma"), py::arg("out"),
       py::arg("out_bf16"), py::arg("n"), py::arg("stream") = 0);
    m.def("shared_widen_bf16", [](uintptr_t in, uintptr_t out, long long n, uintptr_t stream) {
        return flash_rt::shared_arith_kernels::widen_bf16(typed_ptr<uint16_t>(in), typed_ptr<float>(out), n,
                                                          to_stream(stream));
    }, py::arg("in"), py::arg("out"), py::arg("n"), py::arg("stream") = 0);
    m.def("shared_attention", [](uintptr_t q, uintptr_t k, uintptr_t v, uintptr_t out, uintptr_t counts,
                                 int count, float scale, int groups, int minor, int rows, int head_dim,
                                 long long q_group, long long kv_group, bool pairs, uintptr_t stream) {
        return flash_rt::shared_arith_kernels::attention(
            typed_ptr<uint16_t>(q), typed_ptr<uint16_t>(k), typed_ptr<uint16_t>(v), typed_ptr<uint16_t>(out),
            typed_ptr<int>(counts), count, scale, groups, minor, rows, head_dim, q_group, kv_group, pairs,
            to_stream(stream));
    }, py::arg("q"), py::arg("k"), py::arg("v"), py::arg("out"), py::arg("counts"), py::arg("count"),
       py::arg("scale"), py::arg("groups"), py::arg("minor"), py::arg("rows"), py::arg("head_dim"),
       py::arg("q_group"), py::arg("kv_group"), py::arg("pairs") = false, py::arg("stream") = 0);
    m.def("shared_attention_launch_available", [](int spread, int block_rows) {
        return flash_rt::shared_arith_kernels::attention_launch_available(spread, block_rows);
    }, py::arg("spread"), py::arg("block_rows"));
    m.def("shared_attention_form", [](uintptr_t q, uintptr_t k, uintptr_t v, uintptr_t out, uintptr_t counts,
                                      int count, float scale, int groups, int minor, int rows, int head_dim,
                                      long long q_group, long long kv_group, bool pairs, int form, uintptr_t stream) {
        return flash_rt::shared_arith_kernels::attention_form(
            typed_ptr<uint16_t>(q), typed_ptr<uint16_t>(k), typed_ptr<uint16_t>(v), typed_ptr<uint16_t>(out),
            typed_ptr<int>(counts), count, scale, groups, minor, rows, head_dim, q_group, kv_group, pairs, form,
            to_stream(stream));
    }, py::arg("q"), py::arg("k"), py::arg("v"), py::arg("out"), py::arg("counts"), py::arg("count"),
       py::arg("scale"), py::arg("groups"), py::arg("minor"), py::arg("rows"), py::arg("head_dim"),
       py::arg("q_group"), py::arg("kv_group"), py::arg("pairs"), py::arg("form"), py::arg("stream") = 0);
    m.def("shared_attention_view", [](uintptr_t q, uintptr_t k, uintptr_t v, uintptr_t out, uintptr_t counts,
                                      int count, float scale, int groups, int minor, int rows, int head_dim,
                                      long long q_group, long long kv_group, bool pairs, uintptr_t w, uintptr_t l,
                                      uintptr_t t, uintptr_t m, uintptr_t l_seg, uintptr_t a_seg, int w_pitch,
                                      int seg_pitch, int spread, int block_rows, uintptr_t stream) {
        return flash_rt::shared_arith_kernels::attention_view(
            typed_ptr<uint16_t>(q), typed_ptr<uint16_t>(k), typed_ptr<uint16_t>(v), typed_ptr<uint16_t>(out),
            typed_ptr<int>(counts), count, scale, groups, minor, rows, head_dim, q_group, kv_group, pairs,
            typed_ptr<uint16_t>(w), typed_ptr<float>(l), typed_ptr<float>(t), typed_ptr<float>(m),
            typed_ptr<float>(l_seg), typed_ptr<float>(a_seg), w_pitch, seg_pitch, spread, block_rows,
            to_stream(stream));
    }, py::arg("q"), py::arg("k"), py::arg("v"), py::arg("out"), py::arg("counts"), py::arg("count"),
       py::arg("scale"), py::arg("groups"), py::arg("minor"), py::arg("rows"), py::arg("head_dim"),
       py::arg("q_group"), py::arg("kv_group"), py::arg("pairs"), py::arg("w"), py::arg("l"), py::arg("t"),
       py::arg("m"), py::arg("l_seg"), py::arg("a_seg"), py::arg("w_pitch"), py::arg("seg_pitch"),
       py::arg("spread") = 0, py::arg("block_rows") = 0, py::arg("stream") = 0);
    m.def("shared_vision_attention", [](uintptr_t q, uintptr_t k, uintptr_t v, uintptr_t out, uintptr_t row_m,
                                        uintptr_t row_l, float scale, int batch, int tokens, int heads,
                                        int head_dim, uintptr_t stream) {
        return flash_rt::shared_arith_kernels::vision_attention(
            typed_ptr<uint16_t>(q), typed_ptr<uint16_t>(k), typed_ptr<uint16_t>(v), typed_ptr<uint16_t>(out),
            typed_ptr<float>(row_m), typed_ptr<float>(row_l), scale, batch, tokens, heads, head_dim,
            to_stream(stream));
    }, py::arg("q"), py::arg("k"), py::arg("v"), py::arg("out"), py::arg("row_m"), py::arg("row_l"),
       py::arg("scale"), py::arg("batch"), py::arg("tokens"), py::arg("heads"), py::arg("head_dim"),
       py::arg("stream") = 0);
#endif  // FLASHRT_SHARED_ARITH

#ifdef FLASHRT_NVFP4_SKINNY_SM120
    // Skinny NVFP4 (W4A4) GEMM family (sm_120a): fragment-major packed weights
    // streamed before the PDL wait, K-split FP32 partials, and fused block
    // consumers that emit the next NVFP4 operand. See
    // gemm/fp4/nvfp4_skinny_gemm_sm120.cuh and nvfp4_skinny_consumers_sm120.cuh.
    m.def("nvfp4_skinny_config_count", []() { return flash_rt::nvfp4_skinny::config_count(); });
    m.def("nvfp4_skinny_config_k_chunk", [](int cfg) { return flash_rt::nvfp4_skinny::config_k_chunk(cfg); },
          py::arg("cfg"));
    m.def("nvfp4_skinny_config_supports", [](int cfg, int N, int K) {
        return flash_rt::nvfp4_skinny::config_supports(cfg, N, K);
    }, py::arg("cfg"), py::arg("N"), py::arg("K"));
    m.def("nvfp4_skinny_gemm", [](uintptr_t A, uintptr_t SFA, uintptr_t W, uintptr_t SFB, uintptr_t partials,
                                 int M, int N, int K, int cfg, bool pdl, uintptr_t stream) {
        return flash_rt::nvfp4_skinny::gemm(to_ptr(A), to_ptr(SFA), to_ptr(W), to_ptr(SFB),
                                            typed_ptr<float>(partials), M, N, K, cfg, pdl, to_stream(stream));
    }, py::arg("A"), py::arg("SFA"), py::arg("W"), py::arg("SFB"), py::arg("partials"), py::arg("M"),
       py::arg("N"), py::arg("K"), py::arg("cfg"), py::arg("pdl") = true, py::arg("stream") = 0);
    m.def("nvfp4_skinny_gemm_bf16_act", [](uintptr_t A, uintptr_t a_gs, uintptr_t W, uintptr_t SFB,
                                          uintptr_t partials, int M, int N, int K, int cfg, bool pdl,
                                          uintptr_t stream) {
        return flash_rt::nvfp4_skinny::gemm_bf16_act(typed_ptr<__nv_bfloat16>(A), typed_ptr<float>(a_gs),
                                                     to_ptr(W), to_ptr(SFB), typed_ptr<float>(partials),
                                                     M, N, K, cfg, pdl, to_stream(stream));
    }, py::arg("A"), py::arg("a_gs"), py::arg("W"), py::arg("SFB"), py::arg("partials"), py::arg("M"),
       py::arg("N"), py::arg("K"), py::arg("cfg"), py::arg("pdl") = true, py::arg("stream") = 0);
    m.def("nvfp4_skinny_gemm_gate_residual_fused",
          [](uintptr_t A, uintptr_t a_gs, uintptr_t W, uintptr_t SFB,
             uintptr_t partials, uintptr_t ags, uintptr_t wgs, uintptr_t bias,
             uintptr_t res, uintptr_t gate, uintptr_t counters,
             int M, int N, int K, int cfg, uintptr_t stream) {
        flash_rt::nvfp4_skinny::SkinnyFusedEpilogue fg;
        fg.ags = reinterpret_cast<const float*>(ags);
        fg.wgs = reinterpret_cast<const float*>(wgs);
        fg.bias = reinterpret_cast<const __nv_bfloat16*>(bias);
        fg.res = reinterpret_cast<__nv_bfloat16*>(res);
        fg.gate = reinterpret_cast<const __nv_bfloat16*>(gate);
        fg.counters = reinterpret_cast<int*>(counters);
        return flash_rt::nvfp4_skinny::gemm_gate_residual_fused(
            reinterpret_cast<const __nv_bfloat16*>(A),
            reinterpret_cast<const float*>(a_gs),
            to_ptr(W), to_ptr(SFB), reinterpret_cast<float*>(partials), &fg,
            M, N, K, cfg, to_stream(stream));
    }, py::arg("A"), py::arg("a_gs"), py::arg("W"), py::arg("SFB"),
       py::arg("partials"), py::arg("ags"), py::arg("wgs"), py::arg("bias"),
       py::arg("res"), py::arg("gate"), py::arg("counters"),
       py::arg("M"), py::arg("N"), py::arg("K"), py::arg("cfg"),
       py::arg("stream") = 0);
    m.def("nvfp4_skinny_pack_weight", [](uintptr_t w, uintptr_t sf, uintptr_t w_packed, uintptr_t sf_packed,
                                        int N, int K, uintptr_t stream) {
        return flash_rt::nvfp4_skinny::pack_weight(typed_ptr<uint8_t>(w), typed_ptr<uint8_t>(sf),
                                                  typed_ptr<uint8_t>(w_packed), typed_ptr<uint8_t>(sf_packed),
                                                  N, K, to_stream(stream));
    }, py::arg("w"), py::arg("sf"), py::arg("w_packed"), py::arg("sf_packed"), py::arg("N"), py::arg("K"),
       py::arg("stream") = 0);
    m.def("nvfp4_skinny_quantize_weight", [](uintptr_t w, uintptr_t gs, uintptr_t out, uintptr_t out_sf,
                                            int N, int K, uintptr_t stream, int mse_steps) {
        return flash_rt::nvfp4_skinny::quantize_weight(typed_ptr<__nv_bfloat16>(w), typed_ptr<float>(gs),
                                                      typed_ptr<uint8_t>(out), typed_ptr<uint8_t>(out_sf),
                                                      N, K, mse_steps, to_stream(stream));
    }, py::arg("w"), py::arg("gs"), py::arg("out"), py::arg("out_sf"), py::arg("N"), py::arg("K"),
       py::arg("stream") = 0, py::arg("mse_steps") = 0);
    m.def("nvfp4_skinny_layer_norm", [](uintptr_t x, uintptr_t scale, uintptr_t shift, uintptr_t out,
                                       uintptr_t out_sf, uintptr_t out_gs, uintptr_t out_bf16, int rows, int dim,
                                       float eps, bool pdl, uintptr_t stream) {
        return flash_rt::nvfp4_skinny::layer_norm_fp4(
            typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(scale), typed_ptr<__nv_bfloat16>(shift),
            typed_ptr<uint8_t>(out), typed_ptr<uint8_t>(out_sf), typed_ptr<float>(out_gs),
            typed_ptr<__nv_bfloat16>(out_bf16), rows, dim, eps, pdl, to_stream(stream));
    }, py::arg("x"), py::arg("scale"), py::arg("shift"), py::arg("out"), py::arg("out_sf"), py::arg("out_gs"),
       py::arg("out_bf16"), py::arg("rows"), py::arg("dim"), py::arg("eps"), py::arg("pdl") = true,
       py::arg("stream") = 0);
    m.def("nvfp4_skinny_partials_attention", [](uintptr_t partials, int splits, uintptr_t a_gs, uintptr_t w_gs,
                                               uintptr_t bias, int n_proj, uintptr_t k_ext, uintptr_t v_ext,
                                               int kv_ld, int kv_seq, bool kv_static, uintptr_t out, int rows,
                                               int heads, int hd, float scale, bool pdl, uintptr_t stream,
                                               uintptr_t out4, uintptr_t out_sf) {
        return flash_rt::nvfp4_skinny::partials_attention(
            typed_ptr<float>(partials), splits, typed_ptr<float>(a_gs), typed_ptr<float>(w_gs),
            typed_ptr<__nv_bfloat16>(bias), n_proj, typed_ptr<__nv_bfloat16>(k_ext), typed_ptr<__nv_bfloat16>(v_ext),
            kv_ld, kv_seq, kv_static, typed_ptr<__nv_bfloat16>(out), rows, heads, hd, scale, pdl, to_stream(stream),
            typed_ptr<uint8_t>(out4), typed_ptr<uint8_t>(out_sf));
    }, py::arg("partials"), py::arg("splits"), py::arg("a_gs"), py::arg("w_gs"), py::arg("bias"), py::arg("n_proj"),
       py::arg("k_ext"), py::arg("v_ext"), py::arg("kv_ld"), py::arg("kv_seq"), py::arg("kv_static"), py::arg("out"),
       py::arg("rows"), py::arg("heads"), py::arg("hd"), py::arg("scale"), py::arg("pdl") = true,
       py::arg("stream") = 0, py::arg("out4") = 0, py::arg("out_sf") = 0);
    m.def("nvfp4_skinny_partials_attention_batched",
          [](uintptr_t partials, int splits, uintptr_t a_gs, uintptr_t w_gs, uintptr_t bias, int n_proj,
             uintptr_t k_ext, uintptr_t v_ext, int kv_ld, int kv_rows, uintptr_t kv_used, bool kv_static,
             uintptr_t out, int batch, int rows, int heads, int hd, float scale, bool pdl, uintptr_t stream) {
        return flash_rt::nvfp4_skinny::partials_attention_batched(
            typed_ptr<float>(partials), splits, typed_ptr<float>(a_gs), typed_ptr<float>(w_gs),
            typed_ptr<__nv_bfloat16>(bias), n_proj, typed_ptr<__nv_bfloat16>(k_ext), typed_ptr<__nv_bfloat16>(v_ext),
            kv_ld, kv_rows, typed_ptr<int>(kv_used), kv_static, typed_ptr<__nv_bfloat16>(out), batch, rows, heads,
            hd, scale, pdl, to_stream(stream));
    }, py::arg("partials"), py::arg("splits"), py::arg("a_gs"), py::arg("w_gs"), py::arg("bias"), py::arg("n_proj"),
       py::arg("k_ext"), py::arg("v_ext"), py::arg("kv_ld"), py::arg("kv_rows"), py::arg("kv_used"),
       py::arg("kv_static"), py::arg("out"), py::arg("batch"), py::arg("rows"), py::arg("heads"), py::arg("hd"),
       py::arg("scale"), py::arg("pdl") = true, py::arg("stream") = 0);
    m.def("nvfp4_skinny_q_cross_attention", [](uintptr_t A, uintptr_t SFA, uintptr_t W, uintptr_t SFB,
                                              uintptr_t a_gs, uintptr_t w_gs, uintptr_t bias, uintptr_t k_ext,
                                              uintptr_t v_ext, int kv_ld, int kv_seq, uintptr_t out, int rows,
                                              int heads, int hd, int K, int splits, float scale, bool pdl,
                                              uintptr_t stream, uintptr_t out4, uintptr_t out_sf) {
        return flash_rt::nvfp4_skinny::q_cross_attention(
            to_ptr(A), to_ptr(SFA), to_ptr(W), to_ptr(SFB), typed_ptr<float>(a_gs), typed_ptr<float>(w_gs),
            typed_ptr<__nv_bfloat16>(bias), typed_ptr<__nv_bfloat16>(k_ext), typed_ptr<__nv_bfloat16>(v_ext),
            kv_ld, kv_seq, typed_ptr<__nv_bfloat16>(out), rows, heads, hd, K, splits, scale, pdl,
            to_stream(stream), typed_ptr<uint8_t>(out4), typed_ptr<uint8_t>(out_sf));
    }, py::arg("A"), py::arg("SFA"), py::arg("W"), py::arg("SFB"), py::arg("a_gs"), py::arg("w_gs"),
       py::arg("bias"), py::arg("k_ext"), py::arg("v_ext"), py::arg("kv_ld"), py::arg("kv_seq"), py::arg("out"),
       py::arg("rows"), py::arg("heads"), py::arg("hd"), py::arg("K"), py::arg("splits"), py::arg("scale"),
       py::arg("pdl") = true, py::arg("stream") = 0, py::arg("out4") = 0, py::arg("out_sf") = 0);
    m.def("nvfp4_skinny_qkv_self_attention", [](uintptr_t A, uintptr_t SFA, uintptr_t W, uintptr_t SFB,
                                               uintptr_t a_gs, uintptr_t w_gs, uintptr_t bias, uintptr_t out,
                                               int rows, int heads, int hd, int K, float scale, bool pdl,
                                               uintptr_t stream, uintptr_t out4, uintptr_t out_sf) {
        return flash_rt::nvfp4_skinny::qkv_self_attention(
            to_ptr(A), to_ptr(SFA), to_ptr(W), to_ptr(SFB), typed_ptr<float>(a_gs), typed_ptr<float>(w_gs),
            typed_ptr<__nv_bfloat16>(bias), typed_ptr<__nv_bfloat16>(out), rows, heads, hd, K, scale, pdl,
            to_stream(stream), typed_ptr<uint8_t>(out4), typed_ptr<uint8_t>(out_sf));
    }, py::arg("A"), py::arg("SFA"), py::arg("W"), py::arg("SFB"), py::arg("a_gs"), py::arg("w_gs"),
       py::arg("bias"), py::arg("out"), py::arg("rows"), py::arg("heads"), py::arg("hd"), py::arg("K"),
       py::arg("scale"), py::arg("pdl") = true, py::arg("stream") = 0, py::arg("out4") = 0, py::arg("out_sf") = 0);
    m.def("nvfp4_skinny_sum_bias_residual_norm", [](uintptr_t partials, int splits, uintptr_t a_gs, uintptr_t w_gs,
                                                   uintptr_t bias, uintptr_t residual, uintptr_t scale,
                                                   uintptr_t shift, uintptr_t out, uintptr_t out_sf,
                                                   uintptr_t out_gs, uintptr_t out_bf16, int rows, int dim,
                                                   float eps, bool pdl, uintptr_t stream) {
        return flash_rt::nvfp4_skinny::sum_bias_residual_norm(
            typed_ptr<float>(partials), splits, typed_ptr<float>(a_gs), typed_ptr<float>(w_gs),
            typed_ptr<__nv_bfloat16>(bias), typed_ptr<__nv_bfloat16>(residual), typed_ptr<__nv_bfloat16>(scale),
            typed_ptr<__nv_bfloat16>(shift), typed_ptr<uint8_t>(out), typed_ptr<uint8_t>(out_sf),
            typed_ptr<float>(out_gs), typed_ptr<__nv_bfloat16>(out_bf16), rows, dim, eps, pdl, to_stream(stream));
    }, py::arg("partials"), py::arg("splits"), py::arg("a_gs"), py::arg("w_gs"), py::arg("bias"),
       py::arg("residual"), py::arg("scale"), py::arg("shift"), py::arg("out"), py::arg("out_sf"),
       py::arg("out_gs"), py::arg("out_bf16"), py::arg("rows"), py::arg("dim"), py::arg("eps"),
       py::arg("pdl") = true, py::arg("stream") = 0);
    m.def("nvfp4_skinny_sum_bias_gelu", [](uintptr_t partials, int splits, uintptr_t a_gs, uintptr_t w_gs,
                                          uintptr_t bias, uintptr_t out, uintptr_t out_sf, uintptr_t out_gs,
                                          int rows, int n, bool pdl, uintptr_t stream) {
        return flash_rt::nvfp4_skinny::sum_bias_gelu_fp4(
            typed_ptr<float>(partials), splits, typed_ptr<float>(a_gs), typed_ptr<float>(w_gs),
            typed_ptr<__nv_bfloat16>(bias), typed_ptr<uint8_t>(out), typed_ptr<uint8_t>(out_sf),
            typed_ptr<float>(out_gs), rows, n, pdl, to_stream(stream));
    }, py::arg("partials"), py::arg("splits"), py::arg("a_gs"), py::arg("w_gs"), py::arg("bias"), py::arg("out"),
       py::arg("out_sf"), py::arg("out_gs"), py::arg("rows"), py::arg("n"), py::arg("pdl") = true,
       py::arg("stream") = 0);
    // NVFP4 prefill: CUTLASS block-scaled GEMM with bias + residual source, and the
    // row kernels producing / routing its operands (swizzled UE4M3 scales).
    // See gemm/fp4/cutlass_nvfp4_gemm_bias_res_sm120.cuh, kernels/nvfp4_prefill_sm120.cuh.
    m.def("nvfp4_gemm_bias_res_bf16out", [](uintptr_t A, uintptr_t B, uintptr_t SFA, uintptr_t SFB, uintptr_t bias,
                                           uintptr_t C, uintptr_t D, int M, int N, int K, uintptr_t alpha,
                                           float beta, int schedule, uintptr_t stream) {
        return flash_rt::gemm::nvfp4_gemm_bias_res_bf16out_sm120(to_ptr(A), to_ptr(B), to_ptr(SFA), to_ptr(SFB),
                                                                to_ptr(bias), to_ptr(C), to_ptr(D), M, N, K,
                                                                typed_ptr<float>(alpha), beta, schedule,
                                                                to_stream(stream));
    }, py::arg("A"), py::arg("B"), py::arg("SFA"), py::arg("SFB"), py::arg("bias"), py::arg("C"), py::arg("D"),
       py::arg("M"), py::arg("N"), py::arg("K"), py::arg("alpha"), py::arg("beta"), py::arg("schedule") = 0,
       py::arg("stream") = 0);
    m.def("nvfp4_gemm_bias_res_k128_bf16out", [](uintptr_t A, uintptr_t B2, uintptr_t SFA, uintptr_t SFB, uintptr_t bias,
                                                uintptr_t C, uintptr_t D, int M, int N, int K, uintptr_t alpha,
                                                float beta, int schedule, uintptr_t stream) {
        return flash_rt::gemm::nvfp4_gemm_bias_res_k128_bf16out_sm120(to_ptr(A), to_ptr(B2), to_ptr(SFA), to_ptr(SFB),
                                                                      to_ptr(bias), to_ptr(C), to_ptr(D), M, N, K,
                                                                      typed_ptr<float>(alpha), beta, schedule,
                                                                      to_stream(stream));
    }, py::arg("A"), py::arg("B"), py::arg("SFA"), py::arg("SFB"), py::arg("bias"), py::arg("C"), py::arg("D"),
       py::arg("M"), py::arg("N"), py::arg("K"), py::arg("alpha"), py::arg("beta"), py::arg("schedule") = 0,
       py::arg("stream") = 0);
    m.def("nvfp4_gemm_bias_gelu_fp8out_k128", [](uintptr_t A, uintptr_t B2, uintptr_t SFA, uintptr_t SFB,
                                                uintptr_t bias, uintptr_t D, int M, int N, int K,
                                                uintptr_t alpha, uintptr_t inv_scale, uintptr_t stream) {
        return flash_rt::gemm::nvfp4_gemm_bias_gelu_fp8out_k128_sm120(
            to_ptr(A), to_ptr(B2), to_ptr(SFA), to_ptr(SFB), to_ptr(bias), to_ptr(D), M, N, K,
            typed_ptr<float>(alpha), typed_ptr<float>(inv_scale), to_stream(stream));
    }, py::arg("A"), py::arg("B"), py::arg("SFA"), py::arg("SFB"), py::arg("bias"), py::arg("D"),
       py::arg("M"), py::arg("N"), py::arg("K"), py::arg("alpha"), py::arg("inv_scale"),
       py::arg("stream") = 0);
    m.def("nvfp4_sf_bytes", [](int rows, int cols) { return flash_rt::nvfp4_prefill::sf_bytes(rows, cols); },
          py::arg("rows"), py::arg("cols"));
    m.def("nvfp4_norm_quant", [](uintptr_t x, uintptr_t weight, uintptr_t bias, int mode, float eps, uintptr_t out,
                                uintptr_t out_sf, uintptr_t gs, int rows, int dim, uintptr_t stream,
                                uintptr_t residual, uintptr_t residual_bias) {
        return flash_rt::nvfp4_prefill::norm_quant(typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(residual),
                                                   typed_ptr<__nv_bfloat16>(weight), typed_ptr<__nv_bfloat16>(bias),
                                                   mode, eps, typed_ptr<uint8_t>(out), typed_ptr<uint8_t>(out_sf),
                                                   typed_ptr<float>(gs), rows, dim, to_stream(stream),
                                                   typed_ptr<__nv_bfloat16>(residual_bias));
    }, py::arg("x"), py::arg("weight"), py::arg("bias"), py::arg("mode"), py::arg("eps"), py::arg("out"),
       py::arg("out_sf"), py::arg("gs"), py::arg("rows"), py::arg("dim"), py::arg("stream") = 0,
       py::arg("residual") = 0, py::arg("residual_bias") = 0);
    m.def("nvfp4_norm_quant_warp", [](uintptr_t x, uintptr_t weight, uintptr_t bias, int mode, float eps, uintptr_t out,
                                uintptr_t out_sf, uintptr_t gs, int rows, int dim, uintptr_t stream,
                                uintptr_t residual, uintptr_t residual_bias, int mw_wpr) {
        return flash_rt::nvfp4_prefill::norm_quant_warp(typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(residual),
                                                   typed_ptr<__nv_bfloat16>(weight), typed_ptr<__nv_bfloat16>(bias),
                                                   mode, eps, typed_ptr<uint8_t>(out), typed_ptr<uint8_t>(out_sf),
                                                   typed_ptr<float>(gs), rows, dim, to_stream(stream),
                                                   typed_ptr<__nv_bfloat16>(residual_bias), mw_wpr);
    }, py::arg("x"), py::arg("weight"), py::arg("bias"), py::arg("mode"), py::arg("eps"), py::arg("out"),
       py::arg("out_sf"), py::arg("gs"), py::arg("rows"), py::arg("dim"), py::arg("stream") = 0,
       py::arg("residual") = 0, py::arg("residual_bias") = 0, py::arg("mw_wpr") = 0);
    m.def("nvfp4_gelu_mul_quant", [](uintptr_t a, uintptr_t b, uintptr_t out, uintptr_t out_sf, uintptr_t gs,
                                     int rows, int cols, uintptr_t stream) {
        return flash_rt::nvfp4_prefill::gelu_mul_quant(typed_ptr<__nv_bfloat16>(a), typed_ptr<__nv_bfloat16>(b),
                                                       typed_ptr<uint8_t>(out), typed_ptr<uint8_t>(out_sf),
                                                       typed_ptr<float>(gs), rows, cols, to_stream(stream));
    }, py::arg("a"), py::arg("b"), py::arg("out"), py::arg("out_sf"), py::arg("gs"), py::arg("rows"),
       py::arg("cols"), py::arg("stream") = 0);
    m.def("nvfp4_gemm_bias_gelu_fp4out", [](uintptr_t A, uintptr_t B, uintptr_t SFA, uintptr_t SFB, uintptr_t bias,
                                           uintptr_t D, uintptr_t SFD, int M, int N, int K, uintptr_t alpha,
                                           uintptr_t norm_constant, uintptr_t stream) {
        return flash_rt::gemm::nvfp4_gemm_bias_gelu_fp4out_sm120(to_ptr(A), to_ptr(B), to_ptr(SFA), to_ptr(SFB),
                                                                to_ptr(bias), to_ptr(D), to_ptr(SFD), M, N, K,
                                                                typed_ptr<float>(alpha), typed_ptr<float>(norm_constant),
                                                                to_stream(stream));
    }, py::arg("A"), py::arg("B"), py::arg("SFA"), py::arg("SFB"), py::arg("bias"), py::arg("D"), py::arg("SFD"),
       py::arg("M"), py::arg("N"), py::arg("K"), py::arg("alpha"), py::arg("norm_constant"), py::arg("stream") = 0);
    m.def("nvfp4_gemm_geglu_fold_fp4out", [](uintptr_t A, uintptr_t B_il, uintptr_t SFA, uintptr_t SFB_il,
                                            uintptr_t D, uintptr_t SFD, int M, int N_il, int K, uintptr_t alpha_gate,
                                            uintptr_t alpha_up, uintptr_t norm_constant, uintptr_t stream) {
        return flash_rt::gemm::nvfp4_gemm_geglu_fold_fp4out_sm120(to_ptr(A), to_ptr(B_il), to_ptr(SFA),
                                                                 to_ptr(SFB_il), to_ptr(D), to_ptr(SFD), M, N_il, K,
                                                                 typed_ptr<float>(alpha_gate),
                                                                 typed_ptr<float>(alpha_up),
                                                                 typed_ptr<float>(norm_constant), to_stream(stream));
    }, py::arg("A"), py::arg("B_il"), py::arg("SFA"), py::arg("SFB_il"), py::arg("D"), py::arg("SFD"), py::arg("M"),
       py::arg("N_il"), py::arg("K"), py::arg("alpha_gate"), py::arg("alpha_up"), py::arg("norm_constant"),
       py::arg("stream") = 0);
    m.def("nvfp4_quant", [](uintptr_t x, int ld, uintptr_t out, uintptr_t out_sf, uintptr_t gs, int rows, int cols,
                           uintptr_t stream) {
        return flash_rt::nvfp4_prefill::quant(typed_ptr<__nv_bfloat16>(x), ld, typed_ptr<uint8_t>(out),
                                              typed_ptr<uint8_t>(out_sf), typed_ptr<float>(gs), rows, cols,
                                              to_stream(stream));
    }, py::arg("x"), py::arg("ld"), py::arg("out"), py::arg("out_sf"), py::arg("gs"), py::arg("rows"),
       py::arg("cols"), py::arg("stream") = 0);
    m.def("nvfp4_qk_norm_rope", [](uintptr_t qkv, int ld, int q_off, int k_off, int n_q, int n_k, int hd,
                                  uintptr_t cos, uintptr_t sin, uintptr_t q_norm, uintptr_t k_norm, float eps, int S,
                                  uintptr_t stream) {
        return flash_rt::nvfp4_prefill::qk_norm_rope(typed_ptr<__nv_bfloat16>(qkv), ld, q_off, k_off, n_q, n_k, hd,
                                                     typed_ptr<float>(cos), typed_ptr<float>(sin),
                                                     typed_ptr<__nv_bfloat16>(q_norm),
                                                     typed_ptr<__nv_bfloat16>(k_norm), eps, S, to_stream(stream));
    }, py::arg("qkv"), py::arg("ld"), py::arg("q_off"), py::arg("k_off"), py::arg("n_q"), py::arg("n_k"),
       py::arg("hd"), py::arg("cos"), py::arg("sin"), py::arg("q_norm"), py::arg("k_norm"), py::arg("eps"),
       py::arg("S"), py::arg("stream") = 0);
    m.def("nvfp4_scatter_add_rows", [](uintptr_t h, uintptr_t src, uintptr_t idx, int n, int dim, uintptr_t stream) {
        return flash_rt::nvfp4_prefill::scatter_add_rows(typed_ptr<__nv_bfloat16>(h), typed_ptr<__nv_bfloat16>(src),
                                                         typed_ptr<int64_t>(idx), n, dim, to_stream(stream));
    }, py::arg("h"), py::arg("src"), py::arg("idx"), py::arg("n"), py::arg("dim"), py::arg("stream") = 0);

    // Non-causal prefill attention straight from projection rows (bias /
    // RoPE on load). See kernels/fused_qkv_attention.cuh.
    m.def("fused_qkv_attention", [](int dtype, uintptr_t q, uintptr_t k, uintptr_t v, int ld, uintptr_t q_bias,
                                   uintptr_t k_bias, uintptr_t v_bias, uintptr_t cos, uintptr_t sin, uintptr_t out,
                                   int out_ld, int batches, int S, int heads, int hd, float scale, uintptr_t stream) {
        return flash_rt::prefill_attention::fused_qkv_attention(
            dtype, reinterpret_cast<const void*>(q), reinterpret_cast<const void*>(k),
            reinterpret_cast<const void*>(v), ld, reinterpret_cast<const void*>(q_bias),
            reinterpret_cast<const void*>(k_bias), reinterpret_cast<const void*>(v_bias),
            reinterpret_cast<const void*>(cos), reinterpret_cast<const void*>(sin), reinterpret_cast<void*>(out),
            out_ld, batches, S, heads, hd, scale, to_stream(stream));
    }, py::arg("dtype"), py::arg("q"), py::arg("k"), py::arg("v"), py::arg("ld"), py::arg("q_bias"),
       py::arg("k_bias"), py::arg("v_bias"), py::arg("cos"), py::arg("sin"), py::arg("out"), py::arg("out_ld"),
       py::arg("batches"), py::arg("S"), py::arg("heads"), py::arg("hd"), py::arg("scale"), py::arg("stream") = 0);
#endif  // FLASHRT_NVFP4_SKINNY_SM120

#if defined(FLASHRT_NVFP4_SKINNY_SM120) || defined(FLASHRT_FP8_PREFILL)
    // FP8 prefill on an FP16 residual stream: fused residual / norm / bias /
    // activation / RoPE producers and consumers around per-tensor FP8 GEMMs.
    // See kernels/fp8_prefill_fp16.cuh.
    m.def("fp8_residual_norm_quant", [](uintptr_t x, uintptr_t delta, uintptr_t delta_bias, uintptr_t delta2,
                                       uintptr_t x_copy, uintptr_t weight, uintptr_t bias, int mode, float eps,
                                       uintptr_t out_fp8, uintptr_t scale, uintptr_t out_f16, int rows, int dim,
                                       uintptr_t stream) {
        return flash_rt::fp8_prefill::residual_norm_quant(
            typed_ptr<__half>(x), typed_ptr<__half>(delta), typed_ptr<__half>(delta_bias), typed_ptr<__half>(delta2),
            typed_ptr<__half>(x_copy), typed_ptr<__half>(weight), typed_ptr<__half>(bias), mode, eps,
            typed_ptr<__nv_fp8_e4m3>(out_fp8), typed_ptr<float>(scale), typed_ptr<__half>(out_f16), rows, dim,
            to_stream(stream));
    }, py::arg("x"), py::arg("delta"), py::arg("delta_bias"), py::arg("delta2"), py::arg("x_copy"),
       py::arg("weight"), py::arg("bias"), py::arg("mode"), py::arg("eps"), py::arg("out_fp8"), py::arg("scale"),
       py::arg("out_f16"), py::arg("rows"), py::arg("dim"), py::arg("stream") = 0);
    m.def("fp8_bias_gelu_quant", [](uintptr_t x, int ld, uintptr_t bias, uintptr_t out, uintptr_t scale, int rows,
                                   int n, uintptr_t stream) {
        return flash_rt::fp8_prefill::bias_gelu_quant(typed_ptr<__half>(x), ld, typed_ptr<__half>(bias),
                                                      typed_ptr<__nv_fp8_e4m3>(out), typed_ptr<float>(scale), rows,
                                                      n, to_stream(stream));
    }, py::arg("x"), py::arg("ld"), py::arg("bias"), py::arg("out"), py::arg("scale"), py::arg("rows"),
       py::arg("n"), py::arg("stream") = 0);
    m.def("fp8_qkv_split", [](uintptr_t q_in, uintptr_t k_in, uintptr_t v_in, int ld, uintptr_t q_bias,
                             uintptr_t k_bias, uintptr_t v_bias, float k_mul, float v_mul, uintptr_t q_norm,
                             uintptr_t k_norm, float eps, uintptr_t cos, uintptr_t sin, uintptr_t q_out,
                             uintptr_t k_out, uintptr_t v_out, bool out_bf16, int S, int n_q, int n_k, int hd,
                             uintptr_t stream) {
        return flash_rt::fp8_prefill::qkv_split(
            typed_ptr<__half>(q_in), typed_ptr<__half>(k_in), typed_ptr<__half>(v_in), ld, typed_ptr<__half>(q_bias),
            typed_ptr<__half>(k_bias), typed_ptr<__half>(v_bias), k_mul, v_mul, typed_ptr<__half>(q_norm),
            typed_ptr<__half>(k_norm), eps, typed_ptr<__half>(cos), typed_ptr<__half>(sin),
            reinterpret_cast<void*>(q_out), reinterpret_cast<void*>(k_out), reinterpret_cast<void*>(v_out), out_bf16,
            S, n_q, n_k, hd, to_stream(stream));
    }, py::arg("q_in"), py::arg("k_in"), py::arg("v_in"), py::arg("ld"), py::arg("q_bias"), py::arg("k_bias"),
       py::arg("v_bias"), py::arg("k_mul"), py::arg("v_mul"), py::arg("q_norm"), py::arg("k_norm"), py::arg("eps"),
       py::arg("cos"), py::arg("sin"), py::arg("q_out"), py::arg("k_out"), py::arg("v_out"), py::arg("out_bf16"),
       py::arg("S"), py::arg("n_q"), py::arg("n_k"), py::arg("hd"), py::arg("stream") = 0);
#endif  // FLASHRT_NVFP4_SKINNY_SM120 || FLASHRT_FP8_PREFILL

#ifdef FLASHRT_PI05_MEGA_SM120
    // The whole Pi0.5 NVFP4 decoder as one persistent kernel (sm_120a): see
    // kernels/pi05/pi05_mega_decoder_sm120.cu. Handles are opaque integers to Python.
    m.def("pi05_mega_args_size", []() { return sizeof(flash_rt::pi05_mega::HostArgs); });
    m.def("pi05_mega_create", [](uintptr_t args) {
        std::string message;
        flash_rt::pi05_mega::Handle* h =
            flash_rt::pi05_mega::create(*reinterpret_cast<const flash_rt::pi05_mega::HostArgs*>(args), &message);
        return py::make_tuple(reinterpret_cast<uintptr_t>(h), message);
    }, py::arg("args"));
    m.def("pi05_mega_launch", [](uintptr_t h, uintptr_t stream) {
        return static_cast<int>(flash_rt::pi05_mega::launch(reinterpret_cast<flash_rt::pi05_mega::Handle*>(h),
                                                            to_stream(stream)));
    }, py::arg("handle"), py::arg("stream") = 0);
    m.def("pi05_mega_check", [](uintptr_t h) {
        return flash_rt::pi05_mega::check(reinterpret_cast<flash_rt::pi05_mega::Handle*>(h));
    }, py::arg("handle"));
    m.def("pi05_mega_error_ptr", [](uintptr_t h) {
        return reinterpret_cast<uintptr_t>(
            flash_rt::pi05_mega::error_word(reinterpret_cast<flash_rt::pi05_mega::Handle*>(h)));
    }, py::arg("handle"));
    m.def("pi05_mega_destroy", [](uintptr_t h) {
        flash_rt::pi05_mega::destroy(reinterpret_cast<flash_rt::pi05_mega::Handle*>(h));
    }, py::arg("handle"));
#endif  // FLASHRT_PI05_MEGA_SM120

#ifdef FLASHRT_PI05_DECODER_FP4_SM120
    // Pi0.5 action-decoder consumers for the skinny NVFP4 family (sm_120a): they
    // emit the next GEMM's NVFP4 operand directly. See
    // kernels/pi05/pi05_decoder_skinny_fp4_sm120.cuh.
    m.def("pi05_dec_fp4_residual_ada_norm", [](uintptr_t partials, int splits, uintptr_t a_gs, uintptr_t w_gs,
                                              uintptr_t residual, uintptr_t gate, uintptr_t weight, uintptr_t style,
                                              uintptr_t out, uintptr_t out_sf, uintptr_t out_gs, uintptr_t gate_out,
                                              int rows, int dim, float eps, bool pdl, uintptr_t stream) {
        return flash_rt::pi05_dec_skinny_fp4::residual_ada_norm(
            typed_ptr<float>(partials), splits, typed_ptr<float>(a_gs), typed_ptr<float>(w_gs),
            typed_ptr<__nv_bfloat16>(residual), typed_ptr<__nv_bfloat16>(gate), typed_ptr<__nv_bfloat16>(weight),
            typed_ptr<__nv_bfloat16>(style), typed_ptr<uint8_t>(out), typed_ptr<uint8_t>(out_sf),
            typed_ptr<float>(out_gs), typed_ptr<__nv_bfloat16>(gate_out), rows, dim, eps, pdl, to_stream(stream));
    }, py::arg("partials"), py::arg("splits"), py::arg("a_gs"), py::arg("w_gs"), py::arg("residual"),
       py::arg("gate"), py::arg("weight"), py::arg("style"), py::arg("out"), py::arg("out_sf"), py::arg("out_gs"),
       py::arg("gate_out"), py::arg("rows"), py::arg("dim"), py::arg("eps"), py::arg("pdl") = true,
       py::arg("stream") = 0);
    m.def("pi05_dec_fp4_gate_gelu", [](uintptr_t partials, int splits, uintptr_t a_gs, uintptr_t w_gs,
                                      uintptr_t out, uintptr_t out_sf, int rows, int half, uintptr_t out_gs,
                                      bool pdl, uintptr_t stream) {
        return flash_rt::pi05_dec_skinny_fp4::gate_gelu(
            typed_ptr<float>(partials), splits, typed_ptr<float>(a_gs), typed_ptr<float>(w_gs),
            typed_ptr<uint8_t>(out), typed_ptr<uint8_t>(out_sf), rows, half, typed_ptr<float>(out_gs), pdl,
            to_stream(stream));
    }, py::arg("partials"), py::arg("splits"), py::arg("a_gs"), py::arg("w_gs"), py::arg("out"),
       py::arg("out_sf"), py::arg("rows"), py::arg("half"), py::arg("out_gs"), py::arg("pdl") = true,
       py::arg("stream") = 0);
    m.def("pi05_dec_fp4_action_in_norm", [](uintptr_t noise, uintptr_t w_in, uintptr_t b_in, uintptr_t x,
                                           uintptr_t weight, uintptr_t style, uintptr_t out, uintptr_t out_sf,
                                           uintptr_t gate_out, uintptr_t out_gs, int rows, float eps, bool pdl,
                                           uintptr_t stream) {
        return flash_rt::pi05_dec_skinny_fp4::action_in_norm(
            typed_ptr<__nv_bfloat16>(noise), typed_ptr<__nv_bfloat16>(w_in), typed_ptr<__nv_bfloat16>(b_in),
            typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(weight), typed_ptr<__nv_bfloat16>(style),
            typed_ptr<uint8_t>(out), typed_ptr<uint8_t>(out_sf), typed_ptr<__nv_bfloat16>(gate_out),
            typed_ptr<float>(out_gs), rows, eps, pdl, to_stream(stream));
    }, py::arg("noise"), py::arg("w_in"), py::arg("b_in"), py::arg("x"), py::arg("weight"), py::arg("style"),
       py::arg("out"), py::arg("out_sf"), py::arg("gate_out"), py::arg("out_gs"), py::arg("rows"),
       py::arg("eps"), py::arg("pdl") = true, py::arg("stream") = 0);
#endif  // FLASHRT_PI05_DECODER_FP4_SM120

#ifdef ENABLE_DECODE_GEMV_M1
    // Dedicated M=1 GEMV (FP8 + BF16), warp-per-output-row, no MMA padding tax.
    // Internal decode kernels: callers must pass M=1 and K aligned (FP8 K%16,
    // BF16 K%8). These hold for the fixed Higgs/Qwen decode shapes; the kernels
    // do not validate, so do not expose these to arbitrary external shapes.
#define BIND_GEMV_M1(NAME)                                                   \
    m.def("ht_" #NAME,                                                       \
        [](uintptr_t A, uintptr_t B, uintptr_t D,                            \
           int M, int N, int K, float alpha, uintptr_t stream) {             \
            return flash_rt::gemm::gemv_m1::NAME(                            \
                to_ptr(A), to_ptr(B), to_ptr(D),                             \
                M, N, K, alpha, to_stream(stream));                          \
        },                                                                   \
        py::arg("A"), py::arg("B"), py::arg("D"),                            \
        py::arg("M"), py::arg("N"), py::arg("K"), py::arg("alpha"),          \
        py::arg("stream") = 0)

    BIND_GEMV_M1(gemv_fp8_m1_w4);
    BIND_GEMV_M1(gemv_fp8_m1_w8);
    BIND_GEMV_M1(gemv_fp8_m1_w16);
    BIND_GEMV_M1(gemv_fp8_m1_resadd_w4);
    BIND_GEMV_M1(gemv_fp8_m1_resadd_w8);

    // Device-scale variant: alpha = act_scale[0] * w_descale computed
    // in-kernel, so the per-call activation scale stays on-device (no host
    // sync to form alpha). Used by the fp8 lm_head tail.
    m.def("ht_gemv_fp8_m1_w16_dscale",
        [](uintptr_t A, uintptr_t B, uintptr_t D, int M, int N, int K,
           uintptr_t act_scale, float w_descale, uintptr_t stream) {
            return flash_rt::gemm::gemv_m1::gemv_fp8_m1_w16_dscale(
                to_ptr(A), to_ptr(B), to_ptr(D), M, N, K,
                to_ptr(act_scale), w_descale, to_stream(stream));
        },
        py::arg("A"), py::arg("B"), py::arg("D"),
        py::arg("M"), py::arg("N"), py::arg("K"),
        py::arg("act_scale"), py::arg("w_descale"), py::arg("stream") = 0);

    // Dedicated M=1 BF16 GEMV (all-BF16 decode; no smem A-stage -> full occ).
    BIND_GEMV_M1(gemv_bf16_m1_w4);
    BIND_GEMV_M1(gemv_bf16_m1_w8);
    BIND_GEMV_M1(gemv_bf16_m1_w16);

#undef BIND_GEMV_M1
#endif  // ENABLE_DECODE_GEMV_M1

#ifdef ENABLE_FP8_CONV3D_V17
    m.def("fp8_conv3d_v17_ndhwc_bf16out",
        [](uintptr_t cache_x_fp8, uintptr_t new_x_fp8,
           uintptr_t w_fp8, uintptr_t y_bf16,
           uintptr_t bias_bf16,
           int N, int T_cache, int T_new, int H, int W, int Ci, int Co,
           float alpha, uintptr_t stream) {
            return ::fp8_conv3d_v17_ndhwc_bf16out(
                to_ptr(cache_x_fp8), to_ptr(new_x_fp8),
                to_ptr(w_fp8), to_ptr(y_bf16),
                to_ptr(bias_bf16),
                N, T_cache, T_new, H, W, Ci, Co, alpha,
                to_stream(stream));
        },
        py::arg("cache_x_fp8"), py::arg("new_x_fp8"),
        py::arg("w_fp8"), py::arg("y_bf16"),
        py::arg("bias_bf16") = 0,
        py::arg("N"), py::arg("T_cache"), py::arg("T_new"),
        py::arg("H"), py::arg("W"),
        py::arg("Ci"), py::arg("Co"),
        py::arg("alpha") = 1.0f, py::arg("stream") = 0);

    m.def("fp8_conv3d_v17_anyco_ndhwc_bf16out",
        [](uintptr_t cache_x_fp8, uintptr_t new_x_fp8,
           uintptr_t w_fp8, uintptr_t y_bf16,
           uintptr_t bias_bf16,
           int N, int T_cache, int T_new, int H, int W, int Ci, int Co,
           float alpha, uintptr_t stream) {
            return ::fp8_conv3d_v17_anyco_ndhwc_bf16out(
                to_ptr(cache_x_fp8), to_ptr(new_x_fp8),
                to_ptr(w_fp8), to_ptr(y_bf16),
                to_ptr(bias_bf16),
                N, T_cache, T_new, H, W, Ci, Co, alpha,
                to_stream(stream));
        },
        py::arg("cache_x_fp8"), py::arg("new_x_fp8"),
        py::arg("w_fp8"), py::arg("y_bf16"),
        py::arg("bias_bf16") = 0,
        py::arg("N"), py::arg("T_cache"), py::arg("T_new"),
        py::arg("H"), py::arg("W"),
        py::arg("Ci"), py::arg("Co"),
        py::arg("alpha") = 1.0f, py::arg("stream") = 0);
#endif
#ifdef ENABLE_FP8_CONV3D_V18
    m.def("fp8_conv3d_v18_ncdhw_res_bf16out",
        [](uintptr_t cache_x_fp8, uintptr_t new_x_fp8,
           uintptr_t w_fp8, uintptr_t y_bf16,
           uintptr_t bias_bf16, uintptr_t residual_bf16,
           int N, int T_cache, int T_new, int H, int W, int Ci, int Co,
           float alpha, uintptr_t stream) {
            return ::fp8_conv3d_v18_ncdhw_res_bf16out(
                to_ptr(cache_x_fp8), to_ptr(new_x_fp8),
                to_ptr(w_fp8), to_ptr(y_bf16),
                to_ptr(bias_bf16), to_ptr(residual_bf16),
                N, T_cache, T_new, H, W, Ci, Co, alpha,
                to_stream(stream));
        },
        py::arg("cache_x_fp8"), py::arg("new_x_fp8"),
        py::arg("w_fp8"), py::arg("y_bf16"),
        py::arg("bias_bf16") = 0,
        py::arg("residual_bf16") = 0,
        py::arg("N"), py::arg("T_cache"), py::arg("T_new"),
        py::arg("H"), py::arg("W"),
        py::arg("Ci"), py::arg("Co"),
        py::arg("alpha") = 1.0f, py::arg("stream") = 0);
#endif
#ifdef ENABLE_BF16_CONV3D_V0
    m.def("bf16_conv3d_v0_ndhwc_bf16out",
        [](uintptr_t cache_x_bf16, uintptr_t new_x_bf16,
           uintptr_t w_bf16, uintptr_t y_bf16,
           uintptr_t bias_bf16,
           int N, int T_cache, int T_new, int H, int W, int Ci, int Co,
           float alpha, uintptr_t stream) {
            return ::bf16_conv3d_v0_ndhwc_bf16out(
                to_ptr(cache_x_bf16), to_ptr(new_x_bf16),
                to_ptr(w_bf16), to_ptr(y_bf16),
                to_ptr(bias_bf16),
                N, T_cache, T_new, H, W, Ci, Co, alpha,
                to_stream(stream));
        },
        py::arg("cache_x_bf16"), py::arg("new_x_bf16"),
        py::arg("w_bf16"), py::arg("y_bf16"),
        py::arg("bias_bf16") = 0,
        py::arg("N"), py::arg("T_cache"), py::arg("T_new"),
        py::arg("H"), py::arg("W"),
        py::arg("Ci"), py::arg("Co"),
        py::arg("alpha") = 1.0f, py::arg("stream") = 0);
#endif
#ifdef ENABLE_FP8_CONV2D_3X3_V1
    m.def("fp8_conv2d_3x3_v1_nhwc_bf16out",
        [](uintptr_t x_fp8, uintptr_t w_fp8, uintptr_t y_bf16,
           uintptr_t bias_bf16,
           int N, int H, int W, int Ci, int Co,
           float alpha, uintptr_t stream) {
            return ::fp8_conv2d_3x3_v1_nhwc_bf16out(
                to_ptr(x_fp8), to_ptr(w_fp8), to_ptr(y_bf16),
                to_ptr(bias_bf16),
                N, H, W, Ci, Co, alpha,
                to_stream(stream));
        },
        py::arg("x_fp8"), py::arg("w_fp8"), py::arg("y_bf16"),
        py::arg("bias_bf16") = 0,
        py::arg("N"), py::arg("H"), py::arg("W"),
        py::arg("Ci"), py::arg("Co"),
        py::arg("alpha") = 1.0f, py::arg("stream") = 0);
    m.def("fp8_conv2d_3x3_v2_nhwc_bf16out",
        [](uintptr_t x_fp8, uintptr_t w_fp8, uintptr_t y_bf16,
           uintptr_t bias_bf16,
           int N, int H, int W, int Ci, int Co,
           float alpha, uintptr_t stream) {
            return ::fp8_conv2d_3x3_v2_nhwc_bf16out(
                to_ptr(x_fp8), to_ptr(w_fp8), to_ptr(y_bf16),
                to_ptr(bias_bf16),
                N, H, W, Ci, Co, alpha,
                to_stream(stream));
        },
        py::arg("x_fp8"), py::arg("w_fp8"), py::arg("y_bf16"),
        py::arg("bias_bf16") = 0,
        py::arg("N"), py::arg("H"), py::arg("W"),
        py::arg("Ci"), py::arg("Co"),
        py::arg("alpha") = 1.0f, py::arg("stream") = 0);
    m.def("fp8_conv2d_3x3_v2_nhwc_ncdhw_bf16out",
        [](uintptr_t x_fp8, uintptr_t w_fp8, uintptr_t y_bf16,
           uintptr_t bias_bf16,
           int B, int T, int H, int W, int Ci, int Co,
           float alpha, uintptr_t stream) {
            return ::fp8_conv2d_3x3_v2_nhwc_ncdhw_bf16out(
                to_ptr(x_fp8), to_ptr(w_fp8), to_ptr(y_bf16),
                to_ptr(bias_bf16),
                B, T, H, W, Ci, Co, alpha,
                to_stream(stream));
        },
        py::arg("x_fp8"), py::arg("w_fp8"), py::arg("y_bf16"),
        py::arg("bias_bf16") = 0,
        py::arg("B"), py::arg("T"), py::arg("H"), py::arg("W"),
        py::arg("Ci"), py::arg("Co"),
        py::arg("alpha") = 1.0f, py::arg("stream") = 0);
#endif
#ifdef ENABLE_CUDNN_FP8_CONV2D_3X3
    m.def("cudnn_fp8_conv2d_3x3_nhwc_bf16out",
        [](uintptr_t x_fp8, uintptr_t w_fp8, uintptr_t y_bf16,
           uintptr_t bias_bf16,
           int N, int H, int W, int Ci, int Co,
           float alpha, uintptr_t stream) {
            return ::cudnn_fp8_conv2d_3x3_nhwc_bf16out(
                to_ptr(x_fp8), to_ptr(w_fp8), to_ptr(y_bf16),
                to_ptr(bias_bf16),
                N, H, W, Ci, Co, alpha,
                to_stream(stream));
        },
        py::arg("x_fp8"), py::arg("w_fp8"), py::arg("y_bf16"),
        py::arg("bias_bf16") = 0,
        py::arg("N"), py::arg("H"), py::arg("W"),
        py::arg("Ci"), py::arg("Co"),
        py::arg("alpha") = 1.0f, py::arg("stream") = 0);
#endif


#ifdef ENABLE_CUTLASS_SM120_NVFP4_W4A16
    // NVFP4 W4A16 GEMM on SM120a (RTX 5090 / Blackwell GeForce).
    // Used by the Qwen3.6 NVFP4 main path (alternative to FP8 Path B).
    //
    // Inputs:
    //   A_packed (M, K/2) u8  — FP4 e2m1 act, two values per byte
    //   B_packed (N, K/2) u8  — FP4 e2m1 weight, row-major (HF natural);
    //                            CUTLASS reads as (K, N) ColumnMajor.
    //   D_bf16   (M, N)  bf16 — output, row-major
    //   SFA      (M, K/16) e4m3 — Sm1xx blockscaled atom layout
    //   SFB      (N, K/16) e4m3 — Sm1xx blockscaled atom layout
    //   alpha    f32          = act_global_scale * w_global_scale
    //
    // The activation quantizer (BF16->FP4 + FP8 SF) emits SFA in the
    // expected layout; the weight loader does the same one-time
    // transform on SFB at ckpt load.
    m.def("fp4_w4a16_gemm_sm120_bf16out",
        [](uintptr_t A_packed, uintptr_t B_packed, uintptr_t D,
           int M, int N, int K,
           uintptr_t SFA, uintptr_t SFB,
           float alpha,
           uintptr_t stream) {
            flash_rt::gemm::fp4_w4a16_gemm_sm120_bf16out(
                to_ptr(A_packed), to_ptr(B_packed), to_ptr(D),
                M, N, K,
                to_ptr(SFA), to_ptr(SFB),
                alpha,
                to_stream(stream));
        },
        py::arg("A_packed"), py::arg("B_packed"), py::arg("D"),
        py::arg("M"), py::arg("N"), py::arg("K"),
        py::arg("SFA"), py::arg("SFB"),
        py::arg("alpha") = 1.0f,
        py::arg("stream") = 0);

    m.def("fp4_w4a16_gemm_sm120_bf16out_bias",
        [](uintptr_t A_packed, uintptr_t B_packed, uintptr_t D,
           uintptr_t bias, int M, int N, int K,
           uintptr_t SFA, uintptr_t SFB, float alpha, uintptr_t stream) {
            flash_rt::gemm::fp4_w4a16_gemm_sm120_bf16out_bias(
                to_ptr(A_packed), to_ptr(B_packed), to_ptr(D), to_ptr(bias),
                M, N, K, to_ptr(SFA), to_ptr(SFB), alpha, to_stream(stream));
        },
        py::arg("A_packed"), py::arg("B_packed"), py::arg("D"),
        py::arg("bias"), py::arg("M"), py::arg("N"), py::arg("K"),
        py::arg("SFA"), py::arg("SFB"),
        py::arg("alpha") = 1.0f, py::arg("stream") = 0);

    m.def("fp4_w4a16_gemm_residual_sm120_bf16out",
        [](uintptr_t A_packed, uintptr_t B_packed, uintptr_t C_residual,
           uintptr_t D, int M, int N, int K,
           uintptr_t SFA, uintptr_t SFB, float alpha, uintptr_t stream) {
            flash_rt::gemm::fp4_w4a16_gemm_residual_sm120_bf16out(
                to_ptr(A_packed), to_ptr(B_packed), to_ptr(C_residual),
                to_ptr(D), M, N, K, to_ptr(SFA), to_ptr(SFB),
                alpha, to_stream(stream));
        },
        py::arg("A_packed"), py::arg("B_packed"), py::arg("C_residual"),
        py::arg("D"), py::arg("M"), py::arg("N"), py::arg("K"),
        py::arg("SFA"), py::arg("SFB"),
        py::arg("alpha") = 1.0f, py::arg("stream") = 0);

    // Model-scoped <128,128,128> twins (VLA-JEPA). Same output as the three
    // entries above; additive names, so existing callers keep the shared
    // <128,128,256> default unchanged.
#ifdef FLASHRT_HAVE_VLA_JEPA
    m.def("fp4_w4a16_gemm_sm120_bf16out_k128",
        [](uintptr_t A_packed, uintptr_t B_packed, uintptr_t D,
           int M, int N, int K,
           uintptr_t SFA, uintptr_t SFB,
           float alpha, uintptr_t stream) {
            flash_rt::gemm::fp4_w4a16_gemm_sm120_bf16out_k128(
                to_ptr(A_packed), to_ptr(B_packed), to_ptr(D),
                M, N, K, to_ptr(SFA), to_ptr(SFB), alpha, to_stream(stream));
        },
        py::arg("A_packed"), py::arg("B_packed"), py::arg("D"),
        py::arg("M"), py::arg("N"), py::arg("K"),
        py::arg("SFA"), py::arg("SFB"),
        py::arg("alpha") = 1.0f, py::arg("stream") = 0);

    m.def("fp4_w4a16_gemm_residual_sm120_bf16out_k128",
        [](uintptr_t A_packed, uintptr_t B_packed, uintptr_t C_residual,
           uintptr_t D, int M, int N, int K,
           uintptr_t SFA, uintptr_t SFB, float alpha, uintptr_t stream) {
            flash_rt::gemm::fp4_w4a16_gemm_residual_sm120_bf16out_k128(
                to_ptr(A_packed), to_ptr(B_packed), to_ptr(C_residual),
                to_ptr(D), M, N, K, to_ptr(SFA), to_ptr(SFB),
                alpha, to_stream(stream));
        },
        py::arg("A_packed"), py::arg("B_packed"), py::arg("C_residual"),
        py::arg("D"), py::arg("M"), py::arg("N"), py::arg("K"),
        py::arg("SFA"), py::arg("SFB"),
        py::arg("alpha") = 1.0f, py::arg("stream") = 0);

    m.def("fp4_w4a16_gemm_sm120_bf16out_bias_k128",
        [](uintptr_t A_packed, uintptr_t B_packed, uintptr_t D,
           uintptr_t bias, int M, int N, int K,
           uintptr_t SFA, uintptr_t SFB, float alpha, uintptr_t stream) {
            flash_rt::gemm::fp4_w4a16_gemm_sm120_bf16out_bias_k128(
                to_ptr(A_packed), to_ptr(B_packed), to_ptr(D), to_ptr(bias),
                M, N, K, to_ptr(SFA), to_ptr(SFB), alpha, to_stream(stream));
        },
        py::arg("A_packed"), py::arg("B_packed"), py::arg("D"),
        py::arg("bias"), py::arg("M"), py::arg("N"), py::arg("K"),
        py::arg("SFA"), py::arg("SFB"),
        py::arg("alpha") = 1.0f, py::arg("stream") = 0);

    // Wide-N variant of fp4_w4a16_gemm_sm120_bf16out. TileShape
    // <128, 256, 128> instead of <128, 128, 256>. Profiled faster
    // for shapes with very large N (lm_head N=248320: 88% peak BW
    // vs 64% baseline; MLP gate/up N=17408: 66% vs 56%). Slower for
    // small/medium N — caller must dispatch by shape.
#endif
    m.def("fp4_w4a16_gemm_sm120_bf16out_widen",
        [](uintptr_t A_packed, uintptr_t B_packed, uintptr_t D,
           int M, int N, int K,
           uintptr_t SFA, uintptr_t SFB,
           float alpha,
           uintptr_t stream) {
            flash_rt::gemm::fp4_w4a16_gemm_sm120_bf16out_widen(
                to_ptr(A_packed), to_ptr(B_packed), to_ptr(D),
                M, N, K,
                to_ptr(SFA), to_ptr(SFB),
                alpha,
                to_stream(stream));
        },
        py::arg("A_packed"), py::arg("B_packed"), py::arg("D"),
        py::arg("M"), py::arg("N"), py::arg("K"),
        py::arg("SFA"), py::arg("SFB"),
        py::arg("alpha") = 1.0f,
        py::arg("stream") = 0);

    m.def("fp4_w4a16_gemm_sm120_bf16out_pingpong",
        [](uintptr_t A_packed, uintptr_t B_packed, uintptr_t D,
           int M, int N, int K,
           uintptr_t SFA, uintptr_t SFB,
           float alpha,
           uintptr_t stream) {
            flash_rt::gemm::fp4_w4a16_gemm_sm120_bf16out_pingpong(
                to_ptr(A_packed), to_ptr(B_packed), to_ptr(D),
                M, N, K,
                to_ptr(SFA), to_ptr(SFB),
                alpha,
                to_stream(stream));
        },
        py::arg("A_packed"), py::arg("B_packed"), py::arg("D"),
        py::arg("M"), py::arg("N"), py::arg("K"),
        py::arg("SFA"), py::arg("SFB"),
        py::arg("alpha") = 1.0f,
        py::arg("stream") = 0);

    m.def("fp4_w4a16_gemm_sm120_bf16out_pingpong_bias",
        [](uintptr_t A_packed, uintptr_t B_packed, uintptr_t D,
           uintptr_t bias, int M, int N, int K,
           uintptr_t SFA, uintptr_t SFB, float alpha, uintptr_t stream) {
            flash_rt::gemm::fp4_w4a16_gemm_sm120_bf16out_pingpong_bias(
                to_ptr(A_packed), to_ptr(B_packed), to_ptr(D), to_ptr(bias),
                M, N, K, to_ptr(SFA), to_ptr(SFB), alpha, to_stream(stream));
        },
        py::arg("A_packed"), py::arg("B_packed"), py::arg("D"),
        py::arg("bias"), py::arg("M"), py::arg("N"), py::arg("K"),
        py::arg("SFA"), py::arg("SFB"),
        py::arg("alpha") = 1.0f, py::arg("stream") = 0);

    // Recipe C step 1: NVFP4 W4A16 GEMM with fused per-col bias + GELU(tanh)
    // epilogue, BF16 output. Replaces (cutlass GEMM_up + bias_gelu_inplace)
    // 2-launch chain in motus Wan FFN forward. Schedule:
    // KernelTmaWarpSpecializedPingpong + PersistentScheduler (sweep-winner
    // at M=360 K=3072 N=14336; pingpong vs cooperative ~+0.6 µs/call).
    m.def("fp4_w4a16_gemm_bias_gelu_bf16out_sm120",
        [](uintptr_t A_packed, uintptr_t B_packed,
           uintptr_t SFA, uintptr_t SFB,
           uintptr_t bias, uintptr_t D,
           int M, int N, int K,
           float alpha,
           uintptr_t stream) {
            flash_rt::gemm::fp4_w4a16_gemm_bias_gelu_bf16out_sm120(
                to_ptr(A_packed), to_ptr(B_packed),
                to_ptr(SFA), to_ptr(SFB),
                to_ptr(bias), to_ptr(D),
                M, N, K,
                alpha,
                to_stream(stream));
        },
        py::arg("A_packed"), py::arg("B_packed"),
        py::arg("SFA"), py::arg("SFB"),
        py::arg("bias"), py::arg("D"),
        py::arg("M"), py::arg("N"), py::arg("K"),
        py::arg("alpha") = 1.0f,
        py::arg("stream") = 0);

    // Recipe C step 2: NVFP4 W4A16 GEMM with fused per-col bias + GELU(tanh)
    // + per-block-16 NVFP4 quant epilogue. Replaces the 3-launch chain
    // (GEMM_up + bias_gelu_inplace + quantize_bf16_to_nvfp4_swizzled) with
    // one cutlass-fork kernel that outputs FP4 packed + cutlass-swizzled
    // UE4M3 SF directly. Used as the GEMM_up half of the motus Wan FFN
    // Task A+B chain.
    m.def("fp4_w4a16_gemm_bias_gelu_fp4out_sm120",
        [](uintptr_t A_packed, uintptr_t B_packed,
           uintptr_t SFA, uintptr_t SFB,
           uintptr_t bias, uintptr_t D_packed, uintptr_t SFD,
           int M, int N, int K,
           float alpha,
           uintptr_t stream) {
            flash_rt::gemm::fp4_w4a16_gemm_bias_gelu_fp4out_sm120(
                to_ptr(A_packed), to_ptr(B_packed),
                to_ptr(SFA), to_ptr(SFB),
                to_ptr(bias),
                to_ptr(D_packed), to_ptr(SFD),
                M, N, K,
                alpha,
                to_stream(stream));
        },
        py::arg("A_packed"), py::arg("B_packed"),
        py::arg("SFA"), py::arg("SFB"),
        py::arg("bias"), py::arg("D_packed"), py::arg("SFD"),
        py::arg("M"), py::arg("N"), py::arg("K"),
        py::arg("alpha") = 1.0f,
        py::arg("stream") = 0);

    // 128-deep K tile used by the VLA-JEPA tower; new symbol so existing
    // callers keep the upstream 256-deep tile above.
#ifdef FLASHRT_HAVE_VLA_JEPA
    m.def("fp4_w4a16_gemm_bias_gelu_fp4out_sm120_k128",
        [](uintptr_t A_packed, uintptr_t B_packed,
           uintptr_t SFA, uintptr_t SFB,
           uintptr_t bias, uintptr_t D_packed, uintptr_t SFD,
           int M, int N, int K,
           float alpha,
           uintptr_t stream) {
            flash_rt::gemm::fp4_w4a16_gemm_bias_gelu_fp4out_sm120_k128(
                to_ptr(A_packed), to_ptr(B_packed),
                to_ptr(SFA), to_ptr(SFB),
                to_ptr(bias),
                to_ptr(D_packed), to_ptr(SFD),
                M, N, K,
                alpha,
                to_stream(stream));
        },
        py::arg("A_packed"), py::arg("B_packed"),
        py::arg("SFA"), py::arg("SFB"),
        py::arg("bias"), py::arg("D_packed"), py::arg("SFD"),
        py::arg("M"), py::arg("N"), py::arg("K"),
        py::arg("alpha") = 1.0f,
        py::arg("stream") = 0);

    // Fused SwiGLU NVFP4 GEMM (gate+up share A, silu(gate)*up, FP4 out).
    // M0 scaffold = single projection silu(A@Bgate)->FP4; dual accumulator
    // lands incrementally on this stable interface. See
    // cutlass_nvfp4_dual_gemm_silu_fp4out_sm120.cuh.
#endif
    m.def("fp4_w4a16_dual_gemm_silu_fp4out_sm120",
        [](uintptr_t A_packed, uintptr_t Bgate_packed, uintptr_t Bup_packed,
           uintptr_t SFA, uintptr_t SFBgate, uintptr_t SFBup,
           uintptr_t D_packed, uintptr_t SFD,
           int M, int N, int K,
           float alpha_gate, float alpha_up,
           uintptr_t stream, bool ceil_sf) {
            flash_rt::gemm::fp4_w4a16_dual_gemm_silu_fp4out_sm120(
                to_ptr(A_packed), to_ptr(Bgate_packed), to_ptr(Bup_packed),
                to_ptr(SFA), to_ptr(SFBgate), to_ptr(SFBup),
                to_ptr(D_packed), to_ptr(SFD),
                M, N, K,
                alpha_gate, alpha_up,
                to_stream(stream), ceil_sf);
        },
        py::arg("A_packed"), py::arg("Bgate_packed"), py::arg("Bup_packed"),
        py::arg("SFA"), py::arg("SFBgate"), py::arg("SFBup"),
        py::arg("D_packed"), py::arg("SFD"),
        py::arg("M"), py::arg("N"), py::arg("K"),
        py::arg("alpha_gate") = 1.0f, py::arg("alpha_up") = 1.0f,
        py::arg("stream") = 0, py::arg("ceil_sf") = false);

    // Even-column compaction of the SwiGLU epilogue-fold FP4 output
    // ([M,inter] dup'd bytes -> [M,inter/2] packed NVFP4). SFD passes through.
    m.def("fp4_swiglu_even_col_compact",
        [](uintptr_t in_packed, uintptr_t out_packed, int M, int inter,
           uintptr_t stream) {
            flash_rt::kernels::fp4_swiglu_even_col_compact(
                to_ptr(in_packed), to_ptr(out_packed), M, inter, to_stream(stream));
        },
        py::arg("in_packed"), py::arg("out_packed"),
        py::arg("M"), py::arg("inter"), py::arg("stream") = 0);

    // Vectorized variant of the above (16B-load / 8B-store) — same semantics.
    m.def("fp4_swiglu_even_col_compact_v2",
        [](uintptr_t in_packed, uintptr_t out_packed, int M, int inter,
           uintptr_t stream) {
            flash_rt::kernels::fp4_swiglu_even_col_compact_v2(
                to_ptr(in_packed), to_ptr(out_packed), M, inter, to_stream(stream));
        },
        py::arg("in_packed"), py::arg("out_packed"),
        py::arg("M"), py::arg("inter"), py::arg("stream") = 0);

#ifdef FLASHRT_HAVE_SM120_NVFP4_DEV
    // Tile-shape sweep over the production SM120 fp4 GEMM family (BF16 out),
    // for measuring per-tile efficiency (e.g. the 128x64 dual-accumulator
    // tile) and tuning narrow-N shapes. Returns 0 on success.
    m.def("fp4_w4a16_tilesweep_sm120_bf16out",
        [](int variant, uintptr_t A, uintptr_t B, uintptr_t D,
           int M, int N, int K, uintptr_t SFA, uintptr_t SFB,
           float alpha, uintptr_t stream) {
            return flash_rt::gemm::fp4_w4a16_tilesweep_sm120_bf16out(
                variant, to_ptr(A), to_ptr(B), to_ptr(D), M, N, K,
                to_ptr(SFA), to_ptr(SFB), alpha, to_stream(stream));
        },
        py::arg("variant"), py::arg("A"), py::arg("B"), py::arg("D"),
        py::arg("M"), py::arg("N"), py::arg("K"),
        py::arg("SFA"), py::arg("SFB"),
        py::arg("alpha") = 1.0f, py::arg("stream") = 0);
    m.def("fp4_w4a16_tilesweep_sm120_num_variants",
        []() { return flash_rt::gemm::fp4_w4a16_tilesweep_sm120_num_variants(); });
    m.def("fp4_w4a16_tilesweep_sm120_name",
        [](int v) { return std::string(flash_rt::gemm::fp4_w4a16_tilesweep_sm120_name(v)); });

    // M-FULL-3a-i probe: forked NormFold CollectiveMma at identity (no A-path
    // transform). Same signature/semantics as fp4_w4a16_gemm_sm120_bf16out;
    // proves the forked sm120 blockscaled collective is instantiable + matches
    // production bit-for-bit before the RMSNorm-into-A-load fold is added.
    m.def("fp4_normfold_probe_sm120_bf16out",
        [](uintptr_t A, uintptr_t B, uintptr_t D,
           int M, int N, int K, uintptr_t SFA, uintptr_t SFB,
           float alpha, uintptr_t stream) {
            return flash_rt::gemm::fp4_normfold_probe_sm120_bf16out(
                to_ptr(A), to_ptr(B), to_ptr(D), M, N, K,
                to_ptr(SFA), to_ptr(SFB), alpha, to_stream(stream));
        },
        py::arg("A"), py::arg("B"), py::arg("D"),
        py::arg("M"), py::arg("N"), py::arg("K"),
        py::arg("SFA"), py::arg("SFB"),
        py::arg("alpha") = 1.0f, py::arg("stream") = 0);
    m.def("fp4_normfold_probe_sm120_bf16out_v",
        [](int variant, uintptr_t A, uintptr_t B, uintptr_t D,
           int M, int N, int K, uintptr_t SFA, uintptr_t SFB,
           float alpha, uintptr_t stream) {
            return flash_rt::gemm::fp4_normfold_probe_sm120_bf16out_v(
                variant, to_ptr(A), to_ptr(B), to_ptr(D), M, N, K,
                to_ptr(SFA), to_ptr(SFB), alpha, to_stream(stream));
        },
        py::arg("variant"), py::arg("A"), py::arg("B"), py::arg("D"),
        py::arg("M"), py::arg("N"), py::arg("K"),
        py::arg("SFA"), py::arg("SFB"),
        py::arg("alpha") = 1.0f, py::arg("stream") = 0);
    m.def("fp4_normfold_bf16a_probe_sm120",
        [](uintptr_t A, uintptr_t B, uintptr_t D,
           int M, int N, int K, uintptr_t SFB,
           float alpha, uintptr_t stream) {
            return flash_rt::gemm::fp4_normfold_bf16a_probe_sm120(
                to_ptr(A), to_ptr(B), to_ptr(D), M, N, K,
                to_ptr(SFB), alpha, to_stream(stream));
        },
        py::arg("A"), py::arg("B"), py::arg("D"),
        py::arg("M"), py::arg("N"), py::arg("K"), py::arg("SFB"),
        py::arg("alpha") = 1.0f, py::arg("stream") = 0);

    m.def("fp4_normfold_pq_probe_sm120",
        [](uintptr_t A, uintptr_t B, uintptr_t D,
           int M, int N, int K, uintptr_t SFB,
           float alpha, uintptr_t stream) {
            return flash_rt::gemm::fp4_normfold_pq_probe_sm120(
                to_ptr(A), to_ptr(B), to_ptr(D), M, N, K,
                to_ptr(SFB), alpha, to_stream(stream));
        },
        py::arg("A"), py::arg("B"), py::arg("D"),
        py::arg("M"), py::arg("N"), py::arg("K"), py::arg("SFB"),
        py::arg("alpha") = 1.0f, py::arg("stream") = 0);
#endif

    // Recipe C step 3: NVFP4 W4A16 GEMM_dn + per-col bias epilogue, BF16
    // output, **StreamK scheduler**. Replaces (GEMM_dn + add_bias_bf16)
    // chain. StreamK recovers SM utilization at motus Wan FFN GEMM_dn
    // shape (72 CTAs / 170 SMs = 0.42 wave → ~1.7 wave) for 1.277× over
    // the default PersistentScheduler.
    m.def("fp4_w4a16_gemm_dn_streamk_bias_bf16out_sm120",
        [](uintptr_t A_packed, uintptr_t B_packed,
           uintptr_t SFA, uintptr_t SFB,
           uintptr_t bias, uintptr_t D,
           int M, int N, int K,
           float alpha,
           uintptr_t stream) {
            flash_rt::gemm::fp4_w4a16_gemm_dn_streamk_bias_bf16out_sm120(
                to_ptr(A_packed), to_ptr(B_packed),
                to_ptr(SFA), to_ptr(SFB),
                to_ptr(bias), to_ptr(D),
                M, N, K,
                alpha,
                to_stream(stream));
        },
        py::arg("A_packed"), py::arg("B_packed"),
        py::arg("SFA"), py::arg("SFB"),
        py::arg("bias"), py::arg("D"),
        py::arg("M"), py::arg("N"), py::arg("K"),
        py::arg("alpha") = 1.0f,
        py::arg("stream") = 0);

    m.def("fp4_w4a16_gemm_dn_streamk_bf16out_sm120",
        [](uintptr_t A_packed, uintptr_t B_packed,
           uintptr_t SFA, uintptr_t SFB,
           uintptr_t D,
           int M, int N, int K,
           float alpha,
           uintptr_t stream) {
            flash_rt::gemm::fp4_w4a16_gemm_dn_streamk_bf16out_sm120(
                to_ptr(A_packed), to_ptr(B_packed),
                to_ptr(SFA), to_ptr(SFB),
                to_ptr(D),
                M, N, K,
                alpha,
                to_stream(stream));
        },
        py::arg("A_packed"), py::arg("B_packed"),
        py::arg("SFA"), py::arg("SFB"),
        py::arg("D"),
        py::arg("M"), py::arg("N"), py::arg("K"),
        py::arg("alpha") = 1.0f,
        py::arg("stream") = 0);

    // Reshape linear (rows, K/16) FP8E4M3 group-scale tensor into the
    // CUTLASS Sm1xx blockscaled tile-interleaved layout that the
    // GEMM kernel expects. Run once per weight tensor at ckpt load.
    // The activation path uses quantize_bf16_to_nvfp4_swizzled which
    // already emits the swizzled layout directly.
    m.def("nvfp4_sf_linear_to_swizzled",
        [](uintptr_t src_linear, uintptr_t dst_swz,
           int rows, int D, bool is_sfb, uintptr_t stream) {
            return flash_rt::fp4::nvfp4_sf_linear_to_swizzled(
                to_ptr(src_linear), to_ptr(dst_swz),
                rows, D, is_sfb, to_stream(stream));
        },
        py::arg("src_linear"), py::arg("dst_swz"),
        py::arg("rows"), py::arg("D"),
        py::arg("is_sfb") = false, py::arg("stream") = 0);

    m.def("nvfp4_sf_swizzled_bytes",
        &flash_rt::fp4::nvfp4_sf_swizzled_bytes,
        py::arg("rows"), py::arg("D"));

    // ── NVFP4 W4A4 M=1 matvec (custom, decode hot path) ──
    // Hand-rolled SM120 kernel specialized for M=1 LLM decode where
    // CUTLASS NVFP4 GEMM tiles assume M ≥ 16 and run at ~30% of HBM
    // BW. This kernel targets ~70%+ HBM BW utilization (~2× decode
    // speedup). K must be in {4096, 12288}; N must be a multiple of
    // 32. SF layouts identical to the existing fp4_w4a16 GEMM.
    m.def("fp4_w4a4_matvec_sm120_bf16out",
        [](uintptr_t A_packed, uintptr_t B_packed, uintptr_t D,
           int N, int K,
           uintptr_t SFA, uintptr_t SFB,
           float alpha,
           uintptr_t stream) -> int {
            return flash_rt::gemm::fp4_w4a4_matvec_sm120_bf16out(
                to_ptr(A_packed), to_ptr(B_packed), to_ptr(D),
                N, K, to_ptr(SFA), to_ptr(SFB),
                alpha, to_stream(stream));
        },
        py::arg("A_packed"), py::arg("B_packed"), py::arg("D"),
        py::arg("N"), py::arg("K"),
        py::arg("SFA"), py::arg("SFB"),
        py::arg("alpha") = 1.0f,
        py::arg("stream") = 0,
        R"pbdoc(
NVFP4 W4A4 M=1 matvec (custom SM120 kernel).

Drop-in for ``fp4_w4a16_gemm_sm120_bf16out`` at M=1, ~2× faster on
the LLM decode hot path. Supported K: {4096, 12288}; N must be a
multiple of 32. Returns 0 on success, nonzero argument-error code.
)pbdoc");

    m.def("fp4_w4a4_matvec_sm120_init",
        []() { flash_rt::gemm::fp4_w4a4_matvec_init_luts(); },
        "Idempotent UE4M3 LUT initialization for the matvec kernel.");

    // ── P2-S1: tensor-core NVFP4 W4A4 single-tile MMA ──
    // Uses cute SM120_16x8x64_TN_VS<e2m1, e2m1, float, ue4m3, VS=16>
    // atom (PTX mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec
    // ::4X.m16n8k64). Single-tile only (M_pad=16, N=8, K=64) — gate
    // for cos = 1.000 vs CUTLASS reference. Subsequent P2-Sx steps add
    // K accumulation, N-tile parallelism, cp.async pipelining, etc.
    m.def("fp4_w4a4_mma_sm120_single_tile_bf16out",
        [](uintptr_t A_packed, uintptr_t B_packed, uintptr_t D,
           uintptr_t SFA, uintptr_t SFB,
           float alpha,
           uintptr_t stream) -> int {
            return flash_rt::gemm::fp4_w4a4_mma_sm120_single_tile_bf16out(
                to_ptr(A_packed), to_ptr(B_packed), to_ptr(D),
                to_ptr(SFA), to_ptr(SFB),
                alpha, to_stream(stream));
        },
        py::arg("A_packed"), py::arg("B_packed"), py::arg("D"),
        py::arg("SFA"), py::arg("SFB"),
        py::arg("alpha") = 1.0f,
        py::arg("stream") = 0,
        R"pbdoc(
NVFP4 W4A4 single-tile tensor-core MMA (SM120, P2-S1).

Single (M=16 padded from M=1, N=8, K=64) tile. Inputs in linear
row/col-major byte form (caller responsibility). Used by gate-S1 to
verify the MMA atom invocation matches CUTLASS at iso shape.
)pbdoc");

    m.def("fp4_w4a4_mma_sm120_multi_k_bf16out",
        [](uintptr_t A_packed, uintptr_t B_packed, uintptr_t D,
           uintptr_t SFA, uintptr_t SFB,
           float alpha, int K,
           uintptr_t stream) -> int {
            return flash_rt::gemm::fp4_w4a4_mma_sm120_multi_k_bf16out(
                to_ptr(A_packed), to_ptr(B_packed), to_ptr(D),
                to_ptr(SFA), to_ptr(SFB),
                alpha, K, to_stream(stream));
        },
        py::arg("A_packed"), py::arg("B_packed"), py::arg("D"),
        py::arg("SFA"), py::arg("SFB"),
        py::arg("alpha") = 1.0f,
        py::arg("K"),
        py::arg("stream") = 0,
        R"pbdoc(
NVFP4 W4A4 multi-K tensor-core MMA (SM120, P2-S2).

Single warp, single (N=8) col-tile, full K-loop in K_TILE=64 chunks
with f32 fragment accumulation across tiles. K must be a multiple
of 64. Used by gate-S2 to verify cos = 1.000 vs reference at the
production shapes K=4096 / K=12288.
)pbdoc");

    m.def("fp4_w4a4_mma_sm120_full_n_bf16out",
        [](uintptr_t A_packed, uintptr_t B_packed, uintptr_t D,
           int N, int K,
           uintptr_t SFA, uintptr_t SFB,
           float alpha,
           uintptr_t stream) -> int {
            return flash_rt::gemm::fp4_w4a4_mma_sm120_full_n_bf16out(
                to_ptr(A_packed), to_ptr(B_packed), to_ptr(D),
                N, K, to_ptr(SFA), to_ptr(SFB),
                alpha, to_stream(stream));
        },
        py::arg("A_packed"), py::arg("B_packed"), py::arg("D"),
        py::arg("N"), py::arg("K"),
        py::arg("SFA"), py::arg("SFB"),
        py::arg("alpha") = 1.0f,
        py::arg("stream") = 0,
        R"pbdoc(
NVFP4 W4A4 full-N tensor-core MMA (SM120, P2-S3).

Block: 4 warps × 8 N-cols/warp = 32 N-cols/block.
gridDim.x = ceil(N / 32). A and SFA shared across warps; B and SFB
per-warp. Drop-in replacement signature for fp4_w4a4_matvec_sm120
(R2 SIMT) — same args, ~targeting 2× speedup once perf gates close.
N must be a multiple of 32; K must be a multiple of 64.
)pbdoc");

    m.def("fp4_w4a4_mma_sm120_warpsplit_bf16out",
        [](uintptr_t A, uintptr_t B, uintptr_t D, int N, int K, uintptr_t SFA,
           uintptr_t SFB, float alpha, int warps, int stages,
           uintptr_t stream) -> int {
            return flash_rt::gemm::fp4_w4a4_mma_sm120_warpsplit_bf16out(
                to_ptr(A), to_ptr(B), to_ptr(D), N, K, to_ptr(SFA),
                to_ptr(SFB), alpha, warps, stages, to_stream(stream));
        },
        py::arg("A"), py::arg("B"), py::arg("D"), py::arg("N"), py::arg("K"),
        py::arg("SFA"), py::arg("SFB"), py::arg("alpha") = 1.0f,
        py::arg("warps") = 4, py::arg("stages") = 4, py::arg("stream") = 0,
        R"pbdoc(
NVFP4 W4A4 warp-split-K M=1 GEMV (SM120) for long-K / small-N decode shapes
(mlp_down K=17408, out/o_proj K=6144) the single-warp full_n kernel underfills.
8 N-cols/block, `warps` warps each streaming K/warps, partials summed in shared
memory (intra-block) -> CUDA-graph-replay safe; fills the SMs. cos=1.000 vs
full_n. N%8==0; K%64==0; (K/64)%warps==0; warps in {2,4,8}; stages in {3,4,6}.
)pbdoc");

    m.def("fp4_w4a4_mma_sm120_warpsplit_mrows_bf16out",
        [](uintptr_t A, uintptr_t B, uintptr_t D, int M, int N, int K,
           uintptr_t SFA, uintptr_t SFB, float alpha, int warps, int stages,
           uintptr_t stream) -> int {
            return flash_rt::gemm::fp4_w4a4_mma_sm120_warpsplit_mrows_bf16out(
                to_ptr(A), to_ptr(B), to_ptr(D), M, N, K, to_ptr(SFA),
                to_ptr(SFB), alpha, warps, stages, to_stream(stream));
        },
        py::arg("A"), py::arg("B"), py::arg("D"), py::arg("M"), py::arg("N"),
        py::arg("K"), py::arg("SFA"), py::arg("SFB"), py::arg("alpha") = 1.0f,
        py::arg("warps") = 4, py::arg("stages") = 4, py::arg("stream") = 0,
        R"pbdoc(
NVFP4 W4A4 small-M (M<=16) warp-split-K GEMM (SM120) for the spec verify-path
long-K shapes (mlp_down K=17408 at M=K_draft+1). The 16x8x64 MMA atom computes
a full 16-row tile, so M<=16 rows cost the same weight HBM as M=1; combined with
warp-split-K (K split across `warps`, partials summed in shared memory ->
graph-replay safe) to fill the SMs on long K. M in 1..16; N%8==0; K%64==0;
(K/64)%warps==0; warps in {2,4,8}; stages in {3,4,6}.
)pbdoc");

    m.def("fp4_w4a4_mma_sm120_cksplit_bf16out",
        [](uintptr_t A, uintptr_t B, uintptr_t D, int M, int N, int K,
           uintptr_t SFA, uintptr_t SFB, float alpha, int cols, int kg,
           int stages, uintptr_t stream) -> int {
            return flash_rt::gemm::fp4_w4a4_mma_cksplit_bf16out(
                to_ptr(A), to_ptr(B), to_ptr(D), M, N, K, to_ptr(SFA),
                to_ptr(SFB), alpha, cols, kg, stages, to_stream(stream));
        },
        py::arg("A"), py::arg("B"), py::arg("D"), py::arg("M"), py::arg("N"),
        py::arg("K"), py::arg("SFA"), py::arg("SFB"), py::arg("alpha") = 1.0f,
        py::arg("cols") = 32, py::arg("kg") = 2, py::arg("stages") = 3,
        py::arg("stream") = 0,
        R"pbdoc(
NVFP4 W4A4 small-M (M<=48) col-tile x K-group split GEMM (SM120) for the
narrow-N long-K expert o/dn shapes (M=41, N=1024, K=2048). A block owns `cols`
N-columns and splits K into `kg` groups; each K group's col-tiles share the
same A/SFA smem tile, so A is read once per block. K-group partials are summed
in shared memory (graph-replay safe). Configs: cols in {16,32,64}, kg in {2,4},
stages in {2,3}. M in 1..48; K%64==0; (K/64)%kg==0; N%cols==0.
)pbdoc");

#endif

// ─────────────────────────────────────────────────────────────────────
// SM100 NVFP4 W4A16 GEMM bindings (Thor SM110).
//
// Mutually exclusive with ENABLE_CUTLASS_SM120_NVFP4_W4A16; the CMake
// gates ensure only one of the two object libraries is linked into
// flash_rt_kernels for a given GPU_ARCH. The public Python names are
// kept identical to the SM120 surface ("fp4_w4a16_gemm_sm120_bf16out*")
// because that is the frozen ABI the Qwen3.6 frontend already calls;
// the underlying implementation is dispatched by build arch.
//
// On Thor only the three core W4A16 entries are needed by the Qwen
// frontend (default / widen / pingpong). The Motus-specific
// bias_gelu / streamk fp4-out variants are SM120-exclusive and stay
// out of the Thor surface.
// ─────────────────────────────────────────────────────────────────────
#ifdef ENABLE_CUTLASS_SM100_NVFP4_W4A16
    m.def("fp4_w4a16_gemm_sm120_bf16out",
        [](uintptr_t A_packed, uintptr_t B_packed, uintptr_t D,
           int M, int N, int K,
           uintptr_t SFA, uintptr_t SFB,
           float alpha,
           uintptr_t stream) {
            flash_rt::gemm::fp4_w4a16_gemm_sm100_bf16out(
                to_ptr(A_packed), to_ptr(B_packed), to_ptr(D),
                M, N, K,
                to_ptr(SFA), to_ptr(SFB),
                alpha,
                to_stream(stream));
        },
        py::arg("A_packed"), py::arg("B_packed"), py::arg("D"),
        py::arg("M"), py::arg("N"), py::arg("K"),
        py::arg("SFA"), py::arg("SFB"),
        py::arg("alpha") = 1.0f,
        py::arg("stream") = 0);

    m.def("fp4_w4a16_gemm_sm120_bf16out_widen",
        [](uintptr_t A_packed, uintptr_t B_packed, uintptr_t D,
           int M, int N, int K,
           uintptr_t SFA, uintptr_t SFB,
           float alpha,
           uintptr_t stream) {
            flash_rt::gemm::fp4_w4a16_gemm_sm100_bf16out_widen(
                to_ptr(A_packed), to_ptr(B_packed), to_ptr(D),
                M, N, K,
                to_ptr(SFA), to_ptr(SFB),
                alpha,
                to_stream(stream));
        },
        py::arg("A_packed"), py::arg("B_packed"), py::arg("D"),
        py::arg("M"), py::arg("N"), py::arg("K"),
        py::arg("SFA"), py::arg("SFB"),
        py::arg("alpha") = 1.0f,
        py::arg("stream") = 0);

    m.def("fp4_w4a16_gemm_sm120_bf16out_pingpong",
        [](uintptr_t A_packed, uintptr_t B_packed, uintptr_t D,
           int M, int N, int K,
           uintptr_t SFA, uintptr_t SFB,
           float alpha,
           uintptr_t stream) {
            flash_rt::gemm::fp4_w4a16_gemm_sm100_bf16out_pingpong(
                to_ptr(A_packed), to_ptr(B_packed), to_ptr(D),
                M, N, K,
                to_ptr(SFA), to_ptr(SFB),
                alpha,
                to_stream(stream));
        },
        py::arg("A_packed"), py::arg("B_packed"), py::arg("D"),
        py::arg("M"), py::arg("N"), py::arg("K"),
        py::arg("SFA"), py::arg("SFB"),
        py::arg("alpha") = 1.0f,
        py::arg("stream") = 0);

    // SF reshape (memory permutation only, arch-agnostic). Same Python
    // names as the SM120 surface so the weight loader works unchanged.
    m.def("nvfp4_sf_linear_to_swizzled",
        [](uintptr_t src_linear, uintptr_t dst_swz,
           int rows, int D, bool is_sfb, uintptr_t stream) {
            return flash_rt::fp4::nvfp4_sf_linear_to_swizzled(
                to_ptr(src_linear), to_ptr(dst_swz),
                rows, D, is_sfb, to_stream(stream));
        },
        py::arg("src_linear"), py::arg("dst_swz"),
        py::arg("rows"), py::arg("D"),
        py::arg("is_sfb") = false, py::arg("stream") = 0);

    m.def("nvfp4_sf_swizzled_bytes",
        &flash_rt::fp4::nvfp4_sf_swizzled_bytes,
        py::arg("rows"), py::arg("D"));
#endif  // ENABLE_CUTLASS_SM100_NVFP4_W4A16

// Grouped NVFP4 MoE GEMM (qwen3_5_moe weight-only tier on Thor). Its own
// object library and its own gate: a Thor build that does not ask for this
// model neither compiles it nor exports these names.
#ifdef FLASHRT_HAVE_QWEN35MOE_GROUPED_SM100
    // Every routed expert of a layer in one launch, with the per-group shapes
    // taken from device memory so the routing never reaches the host.
    m.def("moe_grouped_gemm_nvfp4_sm100_bf16out",
        [](uintptr_t A_packed, uintptr_t SFA, uintptr_t W_stack,
           uintptr_t SFB_stack, uintptr_t alpha_dev, uintptr_t D,
           uintptr_t group_off, uintptr_t sfa_off,
           int groups, int N, int K, long w_stride, long sfb_stride,
           uintptr_t scratch, size_t scratch_bytes,
           uintptr_t stream) -> int {
            return flash_rt::gemm::moe_grouped_gemm_nvfp4_sm100_bf16out(
                to_ptr(A_packed), to_ptr(SFA), to_ptr(W_stack),
                to_ptr(SFB_stack), to_ptr(alpha_dev), to_ptr(D),
                to_ptr(group_off), to_ptr(sfa_off),
                groups, N, K, w_stride, sfb_stride,
                to_ptr(scratch), scratch_bytes, to_stream(stream));
        },
        py::arg("A_packed"), py::arg("SFA"), py::arg("W_stack"),
        py::arg("SFB_stack"), py::arg("alpha_dev"), py::arg("D"),
        py::arg("group_off"), py::arg("sfa_off"), py::arg("groups"),
        py::arg("N"), py::arg("K"), py::arg("w_stride"),
        py::arg("sfb_stride"), py::arg("scratch"),
        py::arg("scratch_bytes"), py::arg("stream") = 0);

    m.def("moe_grouped_gemm_nvfp4_sm100_scratch_bytes",
        [](int groups) -> size_t {
            return flash_rt::gemm::moe_grouped_gemm_nvfp4_sm100_scratch_bytes(
                groups);
        },
        py::arg("groups"));
#endif  // FLASHRT_HAVE_QWEN35MOE_GROUPED_SM100

#ifdef ENABLE_ACTION_FFN_MEGAKERNEL_V6T
    // Action FFN megakernel V6tuned (ku256_sd4_su3 tile). Fused FP8
    // W4A8 GEMM_up + bias + GELU + intermediate FP8 quant + GEMM_dn +
    // bias + gate * acc + residual_add for the Pi0.5 action expert.
    // Shape lock: M<=32, K_up=1024, N_up=4096, K_dn=4096, N_dn=1024.
    m.def("action_ffn_v6t_launch_sm120",
        [](uintptr_t x_fp8_in,
           uintptr_t up_w_NK, uintptr_t up_bias,
           uintptr_t dn_inv_s, uintptr_t dn_w_NK, uintptr_t dn_bias,
           uintptr_t gate, uintptr_t residual,
           uintptr_t y_out,
           uintptr_t up_fp8_scr,
           int M, int K_up, int N_up, int K_dn, int N_dn,
           float up_alpha, float dn_alpha, float dn_act_scale,
           uintptr_t stream) {
            return flash_rt::megakernel::action_ffn_v6t_launch_sm120(
                to_ptr(x_fp8_in),
                to_ptr(up_w_NK), to_ptr(up_bias),
                to_ptr(dn_inv_s), to_ptr(dn_w_NK), to_ptr(dn_bias),
                to_ptr(gate), to_ptr(residual),
                to_ptr(y_out),
                to_ptr(up_fp8_scr),
                M, K_up, N_up, K_dn, N_dn,
                up_alpha, dn_alpha, dn_act_scale,
                to_stream(stream));
        });
#endif

#ifdef ENABLE_UND_FFN_MEGAKERNEL_V5T
    // Und FFN megakernel V5tuned. Fused FP8 W4A8 norm + GEMM_up + GELU +
    // FP8 quant + GEMM_dn + bias + residual_add for the Pi0.5 understanding
    // module. Shape: M ≤ 144, K_up=512, N_up=2048, K_dn=2048, N_dn=512.
    m.def("und_ffn_v5t_launch_sm120",
        [](uintptr_t x_in, uintptr_t up_inv_s,
           uintptr_t up_w_NK, uintptr_t up_bias,
           uintptr_t dn_inv_s, uintptr_t dn_w_NK, uintptr_t dn_bias,
           uintptr_t residual_in,
           uintptr_t y_out,
           uintptr_t x_fp8_scr, uintptr_t up_fp8_scr,
           int M, int K_up, int N_up, int K_dn, int N_dn,
           float up_alpha, float dn_alpha,
           float up_act_scale, float dn_act_scale,
           uintptr_t barrier_state, uintptr_t stream) {
            return flash_rt::megakernel::und_ffn_v5t_launch_sm120(
                to_ptr(x_in), to_ptr(up_inv_s),
                to_ptr(up_w_NK), to_ptr(up_bias),
                to_ptr(dn_inv_s), to_ptr(dn_w_NK), to_ptr(dn_bias),
                to_ptr(residual_in),
                to_ptr(y_out),
                to_ptr(x_fp8_scr), to_ptr(up_fp8_scr),
                M, K_up, N_up, K_dn, N_dn,
                up_alpha, dn_alpha, up_act_scale, dn_act_scale,
                to_ptr(barrier_state), to_stream(stream));
        });

    // Stage3 und FFN split megakernel. Same math as V5t, split into
    // up/intermediate and down/residual launches for M=188.
    m.def("und_ffn_v5split_stage3_launch_sm120",
        [](uintptr_t x_in, uintptr_t up_inv_s,
           uintptr_t up_w_NK, uintptr_t up_bias,
           uintptr_t dn_inv_s, uintptr_t dn_w_NK, uintptr_t dn_bias,
           uintptr_t residual_in,
           uintptr_t y_out,
           uintptr_t x_fp8_scr, uintptr_t up_fp8_scr,
           int M, int K_up, int N_up, int K_dn, int N_dn,
           float up_alpha, float dn_alpha,
           float up_act_scale, float dn_act_scale,
           uintptr_t barrier_state, uintptr_t stream) {
            return flash_rt::megakernel::und_ffn_v5split_stage3_launch_sm120(
                to_ptr(x_in), to_ptr(up_inv_s),
                to_ptr(up_w_NK), to_ptr(up_bias),
                to_ptr(dn_inv_s), to_ptr(dn_w_NK), to_ptr(dn_bias),
                to_ptr(residual_in),
                to_ptr(y_out),
                to_ptr(x_fp8_scr), to_ptr(up_fp8_scr),
                M, K_up, N_up, K_dn, N_dn,
                up_alpha, dn_alpha, up_act_scale, dn_act_scale,
                to_ptr(barrier_state), to_stream(stream));
        });
#endif

#ifdef ENABLE_TINYFP8_KERNELS
    // tiny_fp8: 5 small-shape 2-stage FP8 GEMM variants for the motus
    // action-expert / und-module sites. D = alpha * (A_fp8 @ B_fp8^T) -> bf16
    // with B stored in (N, K) row-major (pre-transposed at install time).
    auto bind_tiny = [&m](const char* name, auto fnptr) {
        m.def(name,
            [fnptr](uintptr_t A, uintptr_t B, uintptr_t D,
                    int M, int N, int K, float alpha, uintptr_t stream) {
                return fnptr(to_ptr(A), to_ptr(B), to_ptr(D),
                              M, N, K, alpha, to_stream(stream));
            });
    };
    bind_tiny("tinyfp8_gemm_M8_N32_K128_sm120",
              flash_rt::megakernel::tinyfp8_gemm_M8_N32_K128_sm120);
    bind_tiny("tinyfp8_gemm_M8_N32_K256_sm120",
              flash_rt::megakernel::tinyfp8_gemm_M8_N32_K256_sm120);
    bind_tiny("tinyfp8_gemm_M8_N32_K512_sm120",
              flash_rt::megakernel::tinyfp8_gemm_M8_N32_K512_sm120);
    bind_tiny("tinyfp8_gemm_M16_N32_K64_sm120",
              flash_rt::megakernel::tinyfp8_gemm_M16_N32_K64_sm120);
    bind_tiny("tinyfp8_gemm_M16_N64_K64_sm120",
              flash_rt::megakernel::tinyfp8_gemm_M16_N64_K64_sm120);
    bind_tiny("tinyfp8_gemm_M32_N32_K128_sm120",
              flash_rt::megakernel::tinyfp8_gemm_M32_N32_K128_sm120);
    bind_tiny("tinyfp8_gemm_M32_N32_K512_sm120",
              flash_rt::megakernel::tinyfp8_gemm_M32_N32_K512_sm120);
    bind_tiny("tinyfp8_gemm3_M16_N64_K128_sm120",
              flash_rt::megakernel::tinyfp8_gemm3_M16_N64_K128_sm120);
#endif

    // ── P3A-S2 (F1-lite): fused qkv post-processing ──
    // Replaces (q_norm + RoPE + Q_buf copy) with one launch and
    // (k_norm + RoPE + K_cache write + V_cache write) with another.
    // head_dim hardcoded at 128 (Qwen3-8B); S=1 decode hot path only.
    m.def("qwen3_q_norm_rope_qstage_bf16",
        [](uintptr_t q_pre, uintptr_t q_norm_w,
           uintptr_t cos, uintptr_t sin,
           uintptr_t q_buf_dst,
           int n_q_heads, float eps, uintptr_t stream) -> int {
            return flash_rt::kernels::qwen3_q_norm_rope_qstage_bf16(
                to_ptr(q_pre), to_ptr(q_norm_w),
                to_ptr(cos), to_ptr(sin),
                to_ptr(q_buf_dst),
                n_q_heads, eps, to_stream(stream));
        },
        py::arg("q_pre"), py::arg("q_norm_w"),
        py::arg("cos"), py::arg("sin"),
        py::arg("q_buf_dst"),
        py::arg("n_q_heads"), py::arg("eps") = 1e-6f,
        py::arg("stream") = 0);

#ifdef FLASHRT_HAVE_NVFP4_SWIZZLE
    m.def("silu_mul_to_nvfp4_swizzled_bf16",
        [](uintptr_t gate, uintptr_t up,
           uintptr_t packed, uintptr_t sf_swz,
           int rows, int cols, uintptr_t stream) -> int {
            return flash_rt::kernels::silu_mul_to_nvfp4_swizzled_bf16(
                to_ptr(gate), to_ptr(up),
                to_ptr(packed), to_ptr(sf_swz),
                rows, cols, to_stream(stream));
        },
        py::arg("gate"), py::arg("up"),
        py::arg("packed"), py::arg("sf_swz"),
        py::arg("rows"), py::arg("cols"), py::arg("stream") = 0);

    m.def("silu_mul_merged_to_nvfp4_swizzled_bf16",
        [](uintptr_t merged_gate_up,
           uintptr_t packed, uintptr_t sf_swz,
           int rows, int cols, uintptr_t stream) -> int {
            return flash_rt::kernels::silu_mul_merged_to_nvfp4_swizzled_bf16(
                to_ptr(merged_gate_up),
                to_ptr(packed), to_ptr(sf_swz),
                rows, cols, to_stream(stream));
        },
        py::arg("merged_gate_up"),
        py::arg("packed"), py::arg("sf_swz"),
        py::arg("rows"), py::arg("cols"), py::arg("stream") = 0);

    m.def("silu_mul_merged_to_nvfp4_swizzled_vec_bf16",
        [](uintptr_t merged_gate_up,
           uintptr_t packed, uintptr_t sf_swz,
           int rows, int cols, uintptr_t stream) -> int {
            return flash_rt::kernels::silu_mul_merged_to_nvfp4_swizzled_vec_bf16(
                to_ptr(merged_gate_up),
                to_ptr(packed), to_ptr(sf_swz),
                rows, cols, to_stream(stream));
        },
        py::arg("merged_gate_up"),
        py::arg("packed"), py::arg("sf_swz"),
        py::arg("rows"), py::arg("cols"), py::arg("stream") = 0);

    m.def("silu_mul_merged_to_nvfp4_swizzled_grouped_bf16",
        [](uintptr_t merged_gate_up,
           uintptr_t packed, uintptr_t sf_swz,
           int rows, int cols, uintptr_t stream) -> int {
            return flash_rt::kernels::silu_mul_merged_to_nvfp4_swizzled_grouped_bf16(
                to_ptr(merged_gate_up),
                to_ptr(packed), to_ptr(sf_swz),
                rows, cols, to_stream(stream));
        },
        py::arg("merged_gate_up"),
        py::arg("packed"), py::arg("sf_swz"),
        py::arg("rows"), py::arg("cols"), py::arg("stream") = 0);

    m.def("silu_mul_merged_to_nvfp4_swizzled_grouped32_bf16",
        [](uintptr_t merged_gate_up,
           uintptr_t packed, uintptr_t sf_swz,
           int rows, int cols, uintptr_t stream) -> int {
            return flash_rt::kernels::silu_mul_merged_to_nvfp4_swizzled_grouped32_bf16(
                to_ptr(merged_gate_up),
                to_ptr(packed), to_ptr(sf_swz),
                rows, cols, to_stream(stream));
        },
        py::arg("merged_gate_up"),
        py::arg("packed"), py::arg("sf_swz"),
        py::arg("rows"), py::arg("cols"), py::arg("stream") = 0);
#endif  // FLASHRT_HAVE_NVFP4_SWIZZLE (silu_mul_to_nvfp4_swizzled)

    m.def("qwen3_k_norm_rope_kvwrite_bf16",
        [](uintptr_t k_pre, uintptr_t v_pre, uintptr_t k_norm_w,
           uintptr_t cos, uintptr_t sin,
           uintptr_t k_cache_dst, uintptr_t v_cache_dst,
           int n_kv_heads, float eps, uintptr_t stream) -> int {
            return flash_rt::kernels::qwen3_k_norm_rope_kvwrite_bf16(
                to_ptr(k_pre), to_ptr(v_pre), to_ptr(k_norm_w),
                to_ptr(cos), to_ptr(sin),
                to_ptr(k_cache_dst), to_ptr(v_cache_dst),
                n_kv_heads, eps, to_stream(stream));
        },
        py::arg("k_pre"), py::arg("v_pre"), py::arg("k_norm_w"),
        py::arg("cos"), py::arg("sin"),
        py::arg("k_cache_dst"), py::arg("v_cache_dst"),
        py::arg("n_kv_heads"), py::arg("eps") = 1e-6f,
        py::arg("stream") = 0);

    m.def("qwen3_k_norm_rope_kvwrite_devpos_bf16",
        [](uintptr_t k_pre, uintptr_t v_pre, uintptr_t k_norm_w,
           uintptr_t cos, uintptr_t sin,
           uintptr_t k_cache_base, uintptr_t v_cache_base,
           uintptr_t cur_pos, int row_elems,
           int n_kv_heads, float eps, uintptr_t stream) -> int {
            return flash_rt::kernels::qwen3_k_norm_rope_kvwrite_devpos_bf16(
                to_ptr(k_pre), to_ptr(v_pre), to_ptr(k_norm_w),
                to_ptr(cos), to_ptr(sin),
                to_ptr(k_cache_base), to_ptr(v_cache_base),
                to_ptr(cur_pos), row_elems,
                n_kv_heads, eps, to_stream(stream));
        },
        py::arg("k_pre"), py::arg("v_pre"), py::arg("k_norm_w"),
        py::arg("cos"), py::arg("sin"),
        py::arg("k_cache_base"), py::arg("v_cache_base"),
        py::arg("cur_pos"), py::arg("row_elems"),
        py::arg("n_kv_heads"), py::arg("eps") = 1e-6f,
        py::arg("stream") = 0);

    // Prefill (S>1) batched q/k/v post-processing. Reads strided q/k/v
    // from the fused QKV output (in_row_stride = qkv_N) in place — no
    // contiguous copy — and writes Q_buf / K_cache / V_cache for all S
    // rows. Folds rms_norm + RoPE + 3 copies into 2 launches.
    m.def("qwen3_q_norm_rope_qstage_prefill_bf16",
        [](uintptr_t q_pre, uintptr_t q_norm_w,
           uintptr_t cos, uintptr_t sin, uintptr_t q_buf_dst,
           int n_q_heads, int S, int in_row_stride, int out_row_stride,
           float eps, uintptr_t stream) -> int {
            return flash_rt::kernels::qwen3_q_norm_rope_qstage_prefill_bf16(
                to_ptr(q_pre), to_ptr(q_norm_w),
                to_ptr(cos), to_ptr(sin), to_ptr(q_buf_dst),
                n_q_heads, S, in_row_stride, out_row_stride,
                eps, to_stream(stream));
        },
        py::arg("q_pre"), py::arg("q_norm_w"),
        py::arg("cos"), py::arg("sin"), py::arg("q_buf_dst"),
        py::arg("n_q_heads"), py::arg("S"),
        py::arg("in_row_stride"), py::arg("out_row_stride"),
        py::arg("eps") = 1e-6f, py::arg("stream") = 0);

    m.def("qwen3_k_norm_rope_kvwrite_prefill_bf16",
        [](uintptr_t k_pre, uintptr_t v_pre, uintptr_t k_norm_w,
           uintptr_t cos, uintptr_t sin,
           uintptr_t k_cache_dst, uintptr_t v_cache_dst,
           int n_kv_heads, int S, int in_row_stride, int cache_row_stride,
           float eps, uintptr_t stream) -> int {
            return flash_rt::kernels::qwen3_k_norm_rope_kvwrite_prefill_bf16(
                to_ptr(k_pre), to_ptr(v_pre), to_ptr(k_norm_w),
                to_ptr(cos), to_ptr(sin),
                to_ptr(k_cache_dst), to_ptr(v_cache_dst),
                n_kv_heads, S, in_row_stride, cache_row_stride,
                eps, to_stream(stream));
        },
        py::arg("k_pre"), py::arg("v_pre"), py::arg("k_norm_w"),
        py::arg("cos"), py::arg("sin"),
        py::arg("k_cache_dst"), py::arg("v_cache_dst"),
        py::arg("n_kv_heads"), py::arg("S"),
        py::arg("in_row_stride"), py::arg("cache_row_stride"),
        py::arg("eps") = 1e-6f, py::arg("stream") = 0);

    // v3 warp-per-row vectorized contiguous-4 (256B/warp transaction; ~1 ULP).
    m.def("qwen3_q_norm_rope_qstage_prefill_v3_bf16",
        [](uintptr_t q_pre, uintptr_t q_norm_w,
           uintptr_t cos, uintptr_t sin, uintptr_t q_buf_dst,
           int n_q_heads, int S, int in_row_stride, int out_row_stride,
           float eps, uintptr_t stream) -> int {
            return flash_rt::kernels::qwen3_q_norm_rope_qstage_prefill_v3_bf16(
                to_ptr(q_pre), to_ptr(q_norm_w),
                to_ptr(cos), to_ptr(sin), to_ptr(q_buf_dst),
                n_q_heads, S, in_row_stride, out_row_stride,
                eps, to_stream(stream));
        },
        py::arg("q_pre"), py::arg("q_norm_w"),
        py::arg("cos"), py::arg("sin"), py::arg("q_buf_dst"),
        py::arg("n_q_heads"), py::arg("S"),
        py::arg("in_row_stride"), py::arg("out_row_stride"),
        py::arg("eps") = 1e-6f, py::arg("stream") = 0);

    m.def("qwen3_k_norm_rope_kvwrite_prefill_v3_bf16",
        [](uintptr_t k_pre, uintptr_t v_pre, uintptr_t k_norm_w,
           uintptr_t cos, uintptr_t sin,
           uintptr_t k_cache_dst, uintptr_t v_cache_dst,
           int n_kv_heads, int S, int in_row_stride, int cache_row_stride,
           float eps, uintptr_t stream) -> int {
            return flash_rt::kernels::qwen3_k_norm_rope_kvwrite_prefill_v3_bf16(
                to_ptr(k_pre), to_ptr(v_pre), to_ptr(k_norm_w),
                to_ptr(cos), to_ptr(sin),
                to_ptr(k_cache_dst), to_ptr(v_cache_dst),
                n_kv_heads, S, in_row_stride, cache_row_stride,
                eps, to_stream(stream));
        },
        py::arg("k_pre"), py::arg("v_pre"), py::arg("k_norm_w"),
        py::arg("cos"), py::arg("sin"),
        py::arg("k_cache_dst"), py::arg("v_cache_dst"),
        py::arg("n_kv_heads"), py::arg("S"),
        py::arg("in_row_stride"), py::arg("cache_row_stride"),
        py::arg("eps") = 1e-6f, py::arg("stream") = 0);

    m.def("qwen3_q_norm_rope_qstage_prefill_v3_fp8",
        [](uintptr_t q_pre, uintptr_t q_norm_w, uintptr_t cos, uintptr_t sin,
           uintptr_t q_buf_dst, uintptr_t q8_dst, uintptr_t q_scale_dst,
           int n_q_heads, int S, int in_row_stride, int out_row_stride,
           float eps, uintptr_t stream) -> int {
            return flash_rt::kernels::qwen3_q_norm_rope_qstage_prefill_v3_fp8(
                to_ptr(q_pre), to_ptr(q_norm_w), to_ptr(cos), to_ptr(sin),
                to_ptr(q_buf_dst), to_ptr(q8_dst), to_ptr(q_scale_dst),
                n_q_heads, S, in_row_stride, out_row_stride, eps,
                to_stream(stream));
        },
        py::arg("q_pre"), py::arg("q_norm_w"), py::arg("cos"), py::arg("sin"),
        py::arg("q_buf_dst"), py::arg("q8_dst"), py::arg("q_scale_dst"),
        py::arg("n_q_heads"), py::arg("S"),
        py::arg("in_row_stride"), py::arg("out_row_stride"),
        py::arg("eps") = 1e-6f, py::arg("stream") = 0);

    m.def("qwen3_k_norm_rope_kvwrite_prefill_v3_fp8",
        [](uintptr_t k_pre, uintptr_t v_pre, uintptr_t k_norm_w,
           uintptr_t cos, uintptr_t sin,
           uintptr_t k_cache_dst, uintptr_t v_cache_dst,
           uintptr_t k8_dst, uintptr_t k_scale_dst, uintptr_t v_fp16_dst,
           int n_kv_heads, int S, int in_row_stride, int cache_row_stride,
           float eps, uintptr_t stream) -> int {
            return flash_rt::kernels::qwen3_k_norm_rope_kvwrite_prefill_v3_fp8(
                to_ptr(k_pre), to_ptr(v_pre), to_ptr(k_norm_w),
                to_ptr(cos), to_ptr(sin),
                to_ptr(k_cache_dst), to_ptr(v_cache_dst),
                to_ptr(k8_dst), to_ptr(k_scale_dst), to_ptr(v_fp16_dst),
                n_kv_heads, S, in_row_stride, cache_row_stride, eps,
                to_stream(stream));
        },
        py::arg("k_pre"), py::arg("v_pre"), py::arg("k_norm_w"),
        py::arg("cos"), py::arg("sin"),
        py::arg("k_cache_dst"), py::arg("v_cache_dst"),
        py::arg("k8_dst"), py::arg("k_scale_dst"), py::arg("v_fp16_dst"),
        py::arg("n_kv_heads"), py::arg("S"),
        py::arg("in_row_stride"), py::arg("cache_row_stride"),
        py::arg("eps") = 1e-6f, py::arg("stream") = 0);

    // Direct-e4m3 variants (no per-token scale; V emitted as e4m3) feeding
    // the all-fp8 prefill attention.
    m.def("qwen3_q_norm_rope_qstage_prefill_v3_fp8_direct",
        [](uintptr_t q_pre, uintptr_t q_norm_w, uintptr_t cos, uintptr_t sin,
           uintptr_t q_buf_dst, uintptr_t q8_dst,
           int n_q_heads, int S, int in_row_stride, int out_row_stride,
           float eps, uintptr_t stream) -> int {
            return flash_rt::kernels::qwen3_q_norm_rope_qstage_prefill_v3_fp8_direct(
                to_ptr(q_pre), to_ptr(q_norm_w), to_ptr(cos), to_ptr(sin),
                to_ptr(q_buf_dst), to_ptr(q8_dst),
                n_q_heads, S, in_row_stride, out_row_stride, eps,
                to_stream(stream));
        },
        py::arg("q_pre"), py::arg("q_norm_w"), py::arg("cos"), py::arg("sin"),
        py::arg("q_buf_dst"), py::arg("q8_dst"),
        py::arg("n_q_heads"), py::arg("S"),
        py::arg("in_row_stride"), py::arg("out_row_stride"),
        py::arg("eps") = 1e-6f, py::arg("stream") = 0);

    m.def("qwen3_k_norm_rope_kvwrite_prefill_v3_fp8_direct",
        [](uintptr_t k_pre, uintptr_t v_pre, uintptr_t k_norm_w,
           uintptr_t cos, uintptr_t sin,
           uintptr_t k_cache_dst, uintptr_t v_cache_dst,
           uintptr_t k8_dst, uintptr_t v8_dst,
           int n_kv_heads, int S, int in_row_stride, int cache_row_stride,
           float eps, uintptr_t stream) -> int {
            return flash_rt::kernels::qwen3_k_norm_rope_kvwrite_prefill_v3_fp8_direct(
                to_ptr(k_pre), to_ptr(v_pre), to_ptr(k_norm_w),
                to_ptr(cos), to_ptr(sin),
                to_ptr(k_cache_dst), to_ptr(v_cache_dst),
                to_ptr(k8_dst), to_ptr(v8_dst),
                n_kv_heads, S, in_row_stride, cache_row_stride, eps,
                to_stream(stream));
        },
        py::arg("k_pre"), py::arg("v_pre"), py::arg("k_norm_w"),
        py::arg("cos"), py::arg("sin"),
        py::arg("k_cache_dst"), py::arg("v_cache_dst"),
        py::arg("k8_dst"), py::arg("v8_dst"),
        py::arg("n_kv_heads"), py::arg("S"),
        py::arg("in_row_stride"), py::arg("cache_row_stride"),
        py::arg("eps") = 1e-6f, py::arg("stream") = 0);

    // One launch for the Q and K/V direct producers (all-fp8 prefill route):
    // grid.y selects the Q stage (0) or the K/V write (1).
    m.def("qwen3_qk_norm_rope_prefill_v3_fp8_direct",
        [](uintptr_t q_pre, uintptr_t k_pre, uintptr_t v_pre,
           uintptr_t q_norm_w, uintptr_t k_norm_w,
           uintptr_t cos, uintptr_t sin,
           uintptr_t q8_dst, uintptr_t k8_dst, uintptr_t v8_dst,
           int n_q_heads, int n_kv_heads, int S, int in_row_stride,
           float eps, uintptr_t stream) -> int {
            return flash_rt::kernels::qwen3_qk_norm_rope_prefill_v3_fp8_direct(
                to_ptr(q_pre), to_ptr(k_pre), to_ptr(v_pre),
                to_ptr(q_norm_w), to_ptr(k_norm_w),
                to_ptr(cos), to_ptr(sin),
                to_ptr(q8_dst), to_ptr(k8_dst), to_ptr(v8_dst),
                n_q_heads, n_kv_heads, S, in_row_stride, eps, to_stream(stream));
        },
        py::arg("q_pre"), py::arg("k_pre"), py::arg("v_pre"),
        py::arg("q_norm_w"), py::arg("k_norm_w"),
        py::arg("cos"), py::arg("sin"),
        py::arg("q8_dst"), py::arg("k8_dst"), py::arg("v8_dst"),
        py::arg("n_q_heads"), py::arg("n_kv_heads"), py::arg("S"),
        py::arg("in_row_stride"), py::arg("eps") = 1e-6f,
        py::arg("stream") = 0);

    m.def("ada_rms_norm_style_int8", [](uintptr_t x, uintptr_t weight, uintptr_t style,
                                         uintptr_t out, uintptr_t gate_out,
                                         int seq_len, int dim, float eps,
                                         uintptr_t d_scales, uintptr_t stream) {
        ada_rms_norm_style_int8(
            typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(weight),
            typed_ptr<__nv_bfloat16>(style), typed_ptr<int8_t>(out),
            typed_ptr<__nv_bfloat16>(gate_out), seq_len, dim, eps,
            reinterpret_cast<float*>(d_scales), to_stream(stream));
    }, py::arg("x"), py::arg("weight"), py::arg("style"),
       py::arg("out"), py::arg("gate_out"),
       py::arg("seq_len"), py::arg("dim"), py::arg("eps") = 1e-6f,
       py::arg("d_scales") = 0, py::arg("stream") = 0);

    m.def("avg_pool_vision_tokens", [](uintptr_t x, uintptr_t out,
                                        int nv, int H, int W, int dim,
                                        int pool_factor, uintptr_t stream) {
        avg_pool_vision_tokens(
            typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(out),
            nv, H, W, dim, pool_factor, to_stream(stream));
    }, py::arg("x"), py::arg("out"), py::arg("nv"), py::arg("H"), py::arg("W"),
       py::arg("dim"), py::arg("pool_factor"), py::arg("stream") = 0);

    m.def("pi05_strict_visual_available", []() {
#ifdef FLASHRT_PI05_STRICT_VISUAL_SM87
        return true;
#else
        return false;
#endif
    }, "Whether this build owns the optional SM87 Pi0.5 strict visual kernels.");

    m.def("qkv_split_bias_bf16",
          [](uintptr_t x, uintptr_t bias, uintptr_t q, uintptr_t k, uintptr_t v,
             int rows, int hq, int hk, int hv, uintptr_t stream) {
#ifdef FLASHRT_PI05_STRICT_VISUAL_SM87
              if (!x || !bias || !q || !k || !v || rows <= 0 ||
                  hq <= 0 || hk <= 0 || hv <= 0)
                  throw std::invalid_argument(
                      "qkv_split_bias_bf16: require non-null pointers and positive dimensions");
              flash_rt::kernels::qkv_split_bias_bf16(
                  typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(bias),
                  typed_ptr<__nv_bfloat16>(q), typed_ptr<__nv_bfloat16>(k),
                  typed_ptr<__nv_bfloat16>(v), rows, hq, hk, hv, to_stream(stream));
              CUDA_CHECK(cudaGetLastError());
#else
              throw std::runtime_error(
                  "qkv_split_bias_bf16 was not built; enable FLASHRT_ENABLE_PI05_STRICT_VISUAL_SM87");
#endif
          }, py::arg("x"), py::arg("bias"), py::arg("q"), py::arg("k"), py::arg("v"),
          py::arg("rows"), py::arg("hq"), py::arg("hk"), py::arg("hv"), py::arg("stream") = 0,
          "Split BF16(x+bias) from [rows,hq+hk+hv] into row-major Q/K/V.");

    m.def("pi05_projector_bias_rms_norm_int8",
          [](uintptr_t x, uintptr_t bias, uintptr_t weight, uintptr_t out, uintptr_t scales,
             int rows, int cols, int image_rows, float eps, uintptr_t stream) {
#ifdef FLASHRT_PI05_STRICT_VISUAL_SM87
              flash_rt::pi05::projector_bias_rms_norm_int8(
                  typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(bias),
                  typed_ptr<__nv_bfloat16>(weight), reinterpret_cast<int8_t*>(out),
                  reinterpret_cast<float*>(scales), rows, cols, image_rows, eps,
                  to_stream(stream));
#else
              throw std::runtime_error(
                  "pi05_projector_bias_rms_norm_int8 was not built; "
                  "enable FLASHRT_ENABLE_PI05_STRICT_VISUAL_SM87");
#endif
          }, py::arg("x"), py::arg("bias"), py::arg("weight"), py::arg("out"),
          py::arg("scales"), py::arg("rows"), py::arg("cols"), py::arg("image_rows"),
          py::arg("eps"), py::arg("stream") = 0,
          "In-place BF16 bias on visual prefix, then RMSNorm and dynamic per-token INT8.");

    m.def("rms_norm_int8_rowwise", [](uintptr_t x, uintptr_t weight,
                                       uintptr_t out, uintptr_t scales,
                                       int seq_len, int dim, float eps,
                                       uintptr_t stream) {
        rms_norm_int8_rowwise(
            typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(weight),
            typed_ptr<int8_t>(out), reinterpret_cast<float*>(scales),
            seq_len, dim, eps, to_stream(stream));
    }, py::arg("x"), py::arg("weight"), py::arg("out"), py::arg("scales"),
       py::arg("seq_len"), py::arg("dim"), py::arg("eps") = 1e-6f,
       py::arg("stream") = 0);

    m.def("residual_add_rms_norm_int8_rowwise", [](uintptr_t residual, uintptr_t x,
                                                    uintptr_t weight,
                                                    uintptr_t out, uintptr_t scales,
                                                    int seq_len, int dim, float eps,
                                                    uintptr_t stream) {
        residual_add_rms_norm_int8_rowwise(
            typed_ptr<__nv_bfloat16>(residual), typed_ptr<__nv_bfloat16>(x),
            typed_ptr<__nv_bfloat16>(weight),
            typed_ptr<int8_t>(out), reinterpret_cast<float*>(scales),
            seq_len, dim, eps, to_stream(stream));
    }, py::arg("residual"), py::arg("x"), py::arg("weight"),
       py::arg("out"), py::arg("scales"),
       py::arg("seq_len"), py::arg("dim"), py::arg("eps") = 1e-6f,
       py::arg("stream") = 0);

#ifdef FLASHRT_ENABLE_CHAMELEON
    // Chameleon-7B INT8 rowwise-per-token quantize with FP16 backbone.
    m.def("rms_norm_int8_rowwise_fp16", [](uintptr_t x, uintptr_t weight,
                                            uintptr_t out, uintptr_t scales,
                                            int seq_len, int dim, float eps,
                                            uintptr_t stream) {
        rms_norm_int8_rowwise_fp16(
            typed_ptr<__half>(x), typed_ptr<__half>(weight),
            typed_ptr<int8_t>(out), reinterpret_cast<float*>(scales),
            seq_len, dim, eps, to_stream(stream));
    }, py::arg("x"), py::arg("weight"), py::arg("out"), py::arg("scales"),
       py::arg("seq_len"), py::arg("dim"), py::arg("eps") = 1e-6f,
       py::arg("stream") = 0);

    m.def("residual_add_rms_norm_int8_rowwise_fp16",
          [](uintptr_t residual, uintptr_t x, uintptr_t weight,
             uintptr_t out, uintptr_t scales,
             int seq_len, int dim, float eps, uintptr_t stream) {
        residual_add_rms_norm_int8_rowwise_fp16(
            typed_ptr<__half>(residual), typed_ptr<__half>(x),
            typed_ptr<__half>(weight),
            typed_ptr<int8_t>(out), reinterpret_cast<float*>(scales),
            seq_len, dim, eps, to_stream(stream));
    }, py::arg("residual"), py::arg("x"), py::arg("weight"),
       py::arg("out"), py::arg("scales"),
       py::arg("seq_len"), py::arg("dim"), py::arg("eps") = 1e-6f,
       py::arg("stream") = 0);
#endif  // FLASHRT_ENABLE_CHAMELEON

    m.def("bias_residual_layer_norm_bf16", [](uintptr_t residual, uintptr_t x,
                                                uintptr_t bias_pre,
                                                uintptr_t ln_weight, uintptr_t ln_bias,
                                                uintptr_t out,
                                                int seq_len, int dim, float eps,
                                                uintptr_t stream) {
        bias_residual_layer_norm_bf16(
            typed_ptr<__nv_bfloat16>(residual), typed_ptr<__nv_bfloat16>(x),
            typed_ptr<__nv_bfloat16>(bias_pre),
            typed_ptr<__nv_bfloat16>(ln_weight),
            typed_ptr<__nv_bfloat16>(ln_bias),
            typed_ptr<__nv_bfloat16>(out), seq_len, dim, eps,
            to_stream(stream));
    }, py::arg("residual"), py::arg("x"), py::arg("bias_pre"),
       py::arg("ln_weight"), py::arg("ln_bias"), py::arg("out"),
       py::arg("seq_len"), py::arg("dim"), py::arg("eps") = 1e-6f,
       py::arg("stream") = 0);

    m.def("bias_gelu_bf16", [](uintptr_t x, uintptr_t bias,
                                int seq_len, int dim, uintptr_t stream) {
        bias_gelu_inplace_bf16(typed_ptr<__nv_bfloat16>(x),
                               typed_ptr<__nv_bfloat16>(bias),
                               seq_len, dim, to_stream(stream));
    }, py::arg("x"), py::arg("bias"), py::arg("seq_len"), py::arg("dim"),
       py::arg("stream") = 0);

    m.def("bias_gelu_bf16_strict", [](uintptr_t x, uintptr_t bias,
                                       int seq_len, int dim, uintptr_t stream) {
        bias_gelu_inplace_bf16_strict(typed_ptr<__nv_bfloat16>(x),
                                      typed_ptr<__nv_bfloat16>(bias),
                                      seq_len, dim, to_stream(stream));
    }, py::arg("x"), py::arg("bias"), py::arg("seq_len"), py::arg("dim"),
       py::arg("stream") = 0);

    m.def("gate_residual_ada_norm_int8", [](uintptr_t residual, uintptr_t x,
                                             uintptr_t gate, uintptr_t weight,
                                             uintptr_t style,
                                             uintptr_t out, uintptr_t gate_out,
                                             int seq_len, int dim, float eps,
                                             uintptr_t d_scales, uintptr_t stream) {
        gate_residual_ada_norm_int8(
            typed_ptr<__nv_bfloat16>(residual), typed_ptr<__nv_bfloat16>(x),
            typed_ptr<__nv_bfloat16>(gate), typed_ptr<__nv_bfloat16>(weight),
            typed_ptr<__nv_bfloat16>(style), typed_ptr<int8_t>(out),
            typed_ptr<__nv_bfloat16>(gate_out), seq_len, dim, eps,
            reinterpret_cast<float*>(d_scales), to_stream(stream));
    }, py::arg("residual"), py::arg("x"), py::arg("gate"), py::arg("weight"),
       py::arg("style"), py::arg("out"), py::arg("gate_out"),
       py::arg("seq_len"), py::arg("dim"), py::arg("eps") = 1e-6f,
       py::arg("d_scales") = 0, py::arg("stream") = 0);

    m.def("quantize_int8_static", [](uintptr_t input, uintptr_t output,
                                      uintptr_t scale, int n, uintptr_t stream) {
        quantize_int8_static(typed_ptr<__nv_bfloat16>(input), typed_ptr<int8_t>(output),
                             reinterpret_cast<const float*>(scale), n, to_stream(stream));
    }, py::arg("input"), py::arg("output"), py::arg("scale"), py::arg("n"), py::arg("stream") = 0);

    m.def("quantize_int8_device", [](uintptr_t input, uintptr_t output,
                                      uintptr_t d_scale, int n, uintptr_t stream) {
        quantize_int8_device(typed_ptr<__nv_bfloat16>(input), typed_ptr<int8_t>(output),
                             reinterpret_cast<float*>(d_scale), n, to_stream(stream));
    }, py::arg("input"), py::arg("output"), py::arg("d_scale"), py::arg("n"), py::arg("stream") = 0);

    m.def("quantize_int8_rowwise", [](uintptr_t input, uintptr_t output,
                                       uintptr_t d_scales, int rows, int cols,
                                       uintptr_t stream) {
        quantize_int8_rowwise(typed_ptr<__nv_bfloat16>(input), typed_ptr<int8_t>(output),
                              reinterpret_cast<float*>(d_scales), rows, cols, to_stream(stream));
    }, py::arg("input"), py::arg("output"), py::arg("d_scales"), py::arg("rows"), py::arg("cols"), py::arg("stream") = 0);

#ifdef FLASHRT_ENABLE_CHAMELEON
    m.def("quantize_int8_rowwise_fp16", [](uintptr_t input, uintptr_t output,
                                            uintptr_t d_scales, int rows, int cols,
                                            uintptr_t stream) {
        quantize_int8_rowwise_fp16(typed_ptr<__half>(input), typed_ptr<int8_t>(output),
                                    reinterpret_cast<float*>(d_scales), rows, cols, to_stream(stream));
    }, py::arg("input"), py::arg("output"), py::arg("d_scales"), py::arg("rows"), py::arg("cols"), py::arg("stream") = 0);
#endif  // FLASHRT_ENABLE_CHAMELEON

    m.def("quantize_int8_rowwise_static", [](uintptr_t input, uintptr_t output,
                                              uintptr_t d_scales, int rows, int cols,
                                              uintptr_t stream) {
        quantize_int8_rowwise_static(typed_ptr<__nv_bfloat16>(input), typed_ptr<int8_t>(output),
                                     reinterpret_cast<const float*>(d_scales), rows, cols, to_stream(stream));
    }, py::arg("input"), py::arg("output"), py::arg("d_scales"), py::arg("rows"), py::arg("cols"), py::arg("stream") = 0);

    m.def("dequant_int32_to_bf16", [](uintptr_t input, uintptr_t output,
                                       uintptr_t d_act_scale, uintptr_t d_weight_scale,
                                       int n, uintptr_t stream) {
        dequant_int32_to_bf16(typed_ptr<int32_t>(input), typed_ptr<__nv_bfloat16>(output),
                              reinterpret_cast<const float*>(d_act_scale),
                              reinterpret_cast<const float*>(d_weight_scale), n, to_stream(stream));
    }, py::arg("input"), py::arg("output"), py::arg("d_act_scale"), py::arg("d_weight_scale"),
       py::arg("n"), py::arg("stream") = 0);

    m.def("cutlass_int8_silu_gated_bf16out",
          [](uintptr_t act, uintptr_t up_w, uintptr_t act_s, uintptr_t wt_s,
             uintptr_t gate, uintptr_t D, int M, int N, int K, uintptr_t stream) {
#ifdef ENABLE_SM80_INT8_CUTLASS
              return cutlass_int8_silu_gated_bf16out(to_ptr(act), to_ptr(up_w), to_ptr(act_s),
                  to_ptr(wt_s), to_ptr(gate), to_ptr(D), M, N, K, to_stream(stream));
#else
              throw std::runtime_error("cutlass_int8_silu_gated_bf16out was not built");
#endif
          }, py::arg("act"), py::arg("up_w"), py::arg("act_scale"), py::arg("wt_scale"),
             py::arg("gate_buf"), py::arg("D"), py::arg("M"), py::arg("N"), py::arg("K"), py::arg("stream") = 0);

#ifdef ENABLE_SM80_INT8_CUTLASS
    m.def("cutlass_int8_geglu_bf16out",
          [](uintptr_t act, uintptr_t up_w, uintptr_t act_s, uintptr_t wt_s,
             uintptr_t gate, uintptr_t D, int M, int N, int K, uintptr_t stream) {
              return cutlass_int8_geglu_bf16out(to_ptr(act), to_ptr(up_w), to_ptr(act_s),
                  to_ptr(wt_s), to_ptr(gate), to_ptr(D), M, N, K, to_stream(stream));
          }, py::arg("act"), py::arg("up_w"), py::arg("act_scale"), py::arg("wt_scale"),
             py::arg("gate_buf"), py::arg("D"), py::arg("M"), py::arg("N"), py::arg("K"), py::arg("stream") = 0);
#endif

    m.def("cutlass_int8_rowwise_bf16out",
          [](uintptr_t A, uintptr_t B, uintptr_t act_scale, uintptr_t weight_scale,
             uintptr_t D, int M, int N, int K, uintptr_t stream) {
#ifdef ENABLE_SM80_INT8_CUTLASS
              return cutlass_int8_rowwise_bf16out(to_ptr(A), to_ptr(B), to_ptr(act_scale),
                  to_ptr(weight_scale), to_ptr(D), M, N, K, to_stream(stream));
#else
              throw std::runtime_error("cutlass_int8_rowwise_bf16out was not built");
#endif
          }, py::arg("A"), py::arg("B"), py::arg("act_scale"), py::arg("weight_scale"),
          py::arg("D"), py::arg("M"), py::arg("N"), py::arg("K"), py::arg("stream") = 0);

    m.def("cutlass_int8_rowwise_bf16out_t64x128",
          [](uintptr_t A, uintptr_t B, uintptr_t act_scale, uintptr_t weight_scale,
             uintptr_t D, int M, int N, int K, uintptr_t stream) {
#ifdef ENABLE_SM80_INT8_CUTLASS
              return cutlass_int8_rowwise_bf16out_t64x128(to_ptr(A), to_ptr(B), to_ptr(act_scale),
                  to_ptr(weight_scale), to_ptr(D), M, N, K, to_stream(stream));
#else
              throw std::runtime_error("cutlass_int8_rowwise_bf16out_t64x128 was not built");
#endif
          }, py::arg("A"), py::arg("B"), py::arg("act_scale"), py::arg("weight_scale"),
          py::arg("D"), py::arg("M"), py::arg("N"), py::arg("K"), py::arg("stream") = 0);

#ifdef FLASHRT_ENABLE_CHAMELEON
    // Chameleon-7B SM80/SM87 INT8/INT4 rowwise GEMM (fp16-out) + FHT/QuaRot
    // rotation bindings. Gated on FLASHRT_ENABLE_CHAMELEON (outer guard) in
    // addition to ENABLE_SM80_INT8_CUTLASS (inner guards below).
    m.def("cutlass_int8_rowwise_fp16out",
          [](uintptr_t A, uintptr_t B, uintptr_t act_scale, uintptr_t weight_scale,
             uintptr_t D, int M, int N, int K, uintptr_t stream) {
#if defined(ENABLE_SM80_INT8_CUTLASS) && defined(FLASHRT_ENABLE_CHAMELEON)
              return cutlass_int8_rowwise_fp16out(to_ptr(A), to_ptr(B), to_ptr(act_scale),
                  to_ptr(weight_scale), to_ptr(D), M, N, K, to_stream(stream));
#else
              throw std::runtime_error("cutlass_int8_rowwise_fp16out was not built "
                  "(requires ENABLE_SM80_INT8_CUTLASS and FLASHRT_ENABLE_CHAMELEON)");
#endif
          }, py::arg("A"), py::arg("B"), py::arg("act_scale"), py::arg("weight_scale"),
          py::arg("D"), py::arg("M"), py::arg("N"), py::arg("K"), py::arg("stream") = 0);

    m.def("cutlass_int8_rowwise_fp16out_bias",
          [](uintptr_t A, uintptr_t B, uintptr_t act_scale, uintptr_t weight_scale,
             uintptr_t bias, uintptr_t D, int M, int N, int K, uintptr_t stream) {
#if defined(ENABLE_SM80_INT8_CUTLASS) && defined(FLASHRT_ENABLE_CHAMELEON)
              return cutlass_int8_rowwise_fp16out_bias(to_ptr(A), to_ptr(B), to_ptr(act_scale),
                  to_ptr(weight_scale), to_ptr(bias), to_ptr(D), M, N, K, to_stream(stream));
#else
              throw std::runtime_error("cutlass_int8_rowwise_fp16out_bias was not built "
                  "(requires ENABLE_SM80_INT8_CUTLASS and FLASHRT_ENABLE_CHAMELEON)");
#endif
          }, py::arg("A"), py::arg("B"), py::arg("act_scale"), py::arg("weight_scale"),
          py::arg("bias"), py::arg("D"), py::arg("M"), py::arg("N"), py::arg("K"),
          py::arg("stream") = 0);

    m.def("cutlass_int4_rowwise_fp16out",
          [](uintptr_t A, uintptr_t B, uintptr_t act_scale, uintptr_t weight_scale,
             uintptr_t D, int M, int N, int K, uintptr_t stream) {
#if defined(ENABLE_SM80_INT8_CUTLASS) && defined(FLASHRT_ENABLE_CHAMELEON)
              return cutlass_int4_rowwise_fp16out(to_ptr(A), to_ptr(B), to_ptr(act_scale),
                  to_ptr(weight_scale), to_ptr(D), M, N, K, to_stream(stream));
#else
              throw std::runtime_error("cutlass_int4_rowwise_fp16out was not built "
                  "(requires ENABLE_SM80_INT8_CUTLASS and FLASHRT_ENABLE_CHAMELEON)");
#endif
          }, py::arg("A"), py::arg("B"), py::arg("act_scale"), py::arg("weight_scale"),
          py::arg("D"), py::arg("M"), py::arg("N"), py::arg("K"), py::arg("stream") = 0);

    m.def("cutlass_int4_rowwise_fp16out_bias",
          [](uintptr_t A, uintptr_t B, uintptr_t act_scale, uintptr_t weight_scale,
             uintptr_t bias, uintptr_t D, int M, int N, int K, uintptr_t stream) {
#if defined(ENABLE_SM80_INT8_CUTLASS) && defined(FLASHRT_ENABLE_CHAMELEON)
              return cutlass_int4_rowwise_fp16out_bias(to_ptr(A), to_ptr(B), to_ptr(act_scale),
                  to_ptr(weight_scale), to_ptr(bias), to_ptr(D), M, N, K, to_stream(stream));
#else
              throw std::runtime_error("cutlass_int4_rowwise_fp16out_bias was not built "
                  "(requires ENABLE_SM80_INT8_CUTLASS and FLASHRT_ENABLE_CHAMELEON)");
#endif
          }, py::arg("A"), py::arg("B"), py::arg("act_scale"), py::arg("weight_scale"),
          py::arg("bias"), py::arg("D"), py::arg("M"), py::arg("N"), py::arg("K"),
          py::arg("stream") = 0);

    m.def("cutlass_int4_rowwise_bf16out",
          [](uintptr_t A, uintptr_t B, uintptr_t act_scale, uintptr_t weight_scale,
             uintptr_t D, int M, int N, int K, uintptr_t stream) {
#if defined(ENABLE_SM80_INT8_CUTLASS) && defined(FLASHRT_ENABLE_CHAMELEON)
              return cutlass_int4_rowwise_bf16out(to_ptr(A), to_ptr(B), to_ptr(act_scale),
                  to_ptr(weight_scale), to_ptr(D), M, N, K, to_stream(stream));
#else
              throw std::runtime_error("cutlass_int4_rowwise_bf16out was not built "
                  "(requires ENABLE_SM80_INT8_CUTLASS and FLASHRT_ENABLE_CHAMELEON)");
#endif
          }, py::arg("A"), py::arg("B"), py::arg("act_scale"), py::arg("weight_scale"),
          py::arg("D"), py::arg("M"), py::arg("N"), py::arg("K"), py::arg("stream") = 0);

    m.def("cutlass_int4_silu_gated_bf16out",
          [](uintptr_t act, uintptr_t up_w, uintptr_t act_s, uintptr_t wt_s,
             uintptr_t gate, uintptr_t D, int M, int N, int K, uintptr_t stream) {
#if defined(ENABLE_SM80_INT8_CUTLASS) && defined(FLASHRT_ENABLE_CHAMELEON)
              return cutlass_int4_silu_gated_bf16out(to_ptr(act), to_ptr(up_w), to_ptr(act_s),
                  to_ptr(wt_s), to_ptr(gate), to_ptr(D), M, N, K, to_stream(stream));
#else
              throw std::runtime_error("cutlass_int4_silu_gated_bf16out was not built "
                  "(requires ENABLE_SM80_INT8_CUTLASS and FLASHRT_ENABLE_CHAMELEON)");
#endif
          }, py::arg("act"), py::arg("up_w"), py::arg("act_scale"), py::arg("wt_scale"),
             py::arg("gate_buf"), py::arg("D"), py::arg("M"), py::arg("N"), py::arg("K"),
             py::arg("stream") = 0);

    m.def("residual_add_rms_norm_fht_int4_fp16",
          [](uintptr_t residual, uintptr_t x, uintptr_t weight, uintptr_t out,
             uintptr_t scales, int seq_len, int dim, float eps, uintptr_t stream) {
#if defined(ENABLE_SM80_INT8_CUTLASS) && defined(FLASHRT_ENABLE_CHAMELEON)
              residual_add_rms_norm_fht_int4_fp16(
                  typed_ptr<__half>(residual), typed_ptr<__half>(x),
                  typed_ptr<__half>(weight), typed_ptr<uint8_t>(out),
                  reinterpret_cast<float*>(scales), seq_len, dim, eps,
                  to_stream(stream));
#else
              throw std::runtime_error("residual_add_rms_norm_fht_int4_fp16 was not built "
                  "(requires ENABLE_SM80_INT8_CUTLASS and FLASHRT_ENABLE_CHAMELEON)");
#endif
          }, py::arg("residual"), py::arg("x"), py::arg("weight"), py::arg("out"),
          py::arg("scales"), py::arg("seq_len"), py::arg("dim"),
          py::arg("eps") = 1e-5f, py::arg("stream") = 0);

    m.def("rms_norm_fht_int4_fp16",
          [](uintptr_t x, uintptr_t weight, uintptr_t out, uintptr_t scales,
             int seq_len, int dim, float eps, uintptr_t stream) {
#if defined(ENABLE_SM80_INT8_CUTLASS) && defined(FLASHRT_ENABLE_CHAMELEON)
              rms_norm_fht_int4_fp16(
                  typed_ptr<__half>(x), typed_ptr<__half>(weight),
                  typed_ptr<uint8_t>(out), reinterpret_cast<float*>(scales),
                  seq_len, dim, eps, to_stream(stream));
#else
              throw std::runtime_error("rms_norm_fht_int4_fp16 was not built "
                  "(requires ENABLE_SM80_INT8_CUTLASS and FLASHRT_ENABLE_CHAMELEON)");
#endif
          }, py::arg("x"), py::arg("weight"), py::arg("out"), py::arg("scales"),
          py::arg("seq_len"), py::arg("dim"), py::arg("eps") = 1e-5f,
          py::arg("stream") = 0);

    m.def("fht_int4_quant_fp16",
          [](uintptr_t x, uintptr_t out, uintptr_t scales,
             int seq_len, int dim, uintptr_t stream) {
#if defined(ENABLE_SM80_INT8_CUTLASS) && defined(FLASHRT_ENABLE_CHAMELEON)
              fht_int4_quant_fp16(
                  typed_ptr<__half>(x), typed_ptr<uint8_t>(out),
                  reinterpret_cast<float*>(scales), seq_len, dim,
                  to_stream(stream));
#else
              throw std::runtime_error("fht_int4_quant_fp16 was not built "
                  "(requires ENABLE_SM80_INT8_CUTLASS and FLASHRT_ENABLE_CHAMELEON)");
#endif
          }, py::arg("x"), py::arg("out"), py::arg("scales"),
          py::arg("seq_len"), py::arg("dim"), py::arg("stream") = 0);

    // W8A8 + Hadamard: same rotation as the int4 entries, int8 output, so
    // the unmodified cutlass_int8_rowwise_* GEMMs consume it. Conditions
    // massive-activation channels at 8-bit resolution.
    //   out    : int8 [seq_len, dim]  (NOT nibble-packed)
    //   scales : fp32 [seq_len], with 1/sqrt(dim) already folded in
    m.def("residual_add_rms_norm_fht_int8_fp16",
          [](uintptr_t residual, uintptr_t x, uintptr_t weight, uintptr_t out,
             uintptr_t scales, int seq_len, int dim, float eps, uintptr_t stream) {
#if defined(ENABLE_SM80_INT8_CUTLASS) && defined(FLASHRT_ENABLE_CHAMELEON)
              residual_add_rms_norm_fht_int8_fp16(
                  typed_ptr<__half>(residual), typed_ptr<__half>(x),
                  typed_ptr<__half>(weight), typed_ptr<int8_t>(out),
                  reinterpret_cast<float*>(scales), seq_len, dim, eps,
                  to_stream(stream));
#else
              throw std::runtime_error("residual_add_rms_norm_fht_int8_fp16 was not built "
                  "(requires ENABLE_SM80_INT8_CUTLASS and FLASHRT_ENABLE_CHAMELEON)");
#endif
          }, py::arg("residual"), py::arg("x"), py::arg("weight"), py::arg("out"),
          py::arg("scales"), py::arg("seq_len"), py::arg("dim"),
          py::arg("eps") = 1e-5f, py::arg("stream") = 0);

    m.def("rms_norm_fht_int8_fp16",
          [](uintptr_t x, uintptr_t weight, uintptr_t out, uintptr_t scales,
             int seq_len, int dim, float eps, uintptr_t stream) {
#if defined(ENABLE_SM80_INT8_CUTLASS) && defined(FLASHRT_ENABLE_CHAMELEON)
              rms_norm_fht_int8_fp16(
                  typed_ptr<__half>(x), typed_ptr<__half>(weight),
                  typed_ptr<int8_t>(out), reinterpret_cast<float*>(scales),
                  seq_len, dim, eps, to_stream(stream));
#else
              throw std::runtime_error("rms_norm_fht_int8_fp16 was not built "
                  "(requires ENABLE_SM80_INT8_CUTLASS and FLASHRT_ENABLE_CHAMELEON)");
#endif
          }, py::arg("x"), py::arg("weight"), py::arg("out"), py::arg("scales"),
          py::arg("seq_len"), py::arg("dim"), py::arg("eps") = 1e-5f,
          py::arg("stream") = 0);

    m.def("fht_int8_quant_fp16",
          [](uintptr_t x, uintptr_t out, uintptr_t scales,
             int seq_len, int dim, uintptr_t stream) {
#if defined(ENABLE_SM80_INT8_CUTLASS) && defined(FLASHRT_ENABLE_CHAMELEON)
              fht_int8_quant_fp16(
                  typed_ptr<__half>(x), typed_ptr<int8_t>(out),
                  reinterpret_cast<float*>(scales), seq_len, dim,
                  to_stream(stream));
#else
              throw std::runtime_error("fht_int8_quant_fp16 was not built "
                  "(requires ENABLE_SM80_INT8_CUTLASS and FLASHRT_ENABLE_CHAMELEON)");
#endif
          }, py::arg("x"), py::arg("out"), py::arg("scales"),
          py::arg("seq_len"), py::arg("dim"), py::arg("stream") = 0);

    m.def("fht128_int4_quant_bf16",
          [](uintptr_t x, uintptr_t out, uintptr_t scales,
             int seq_len, int dim, uintptr_t stream) {
#if defined(ENABLE_SM80_INT8_CUTLASS) && defined(FLASHRT_ENABLE_CHAMELEON)
              fht128_int4_quant_bf16(
                  typed_ptr<__nv_bfloat16>(x), typed_ptr<uint8_t>(out),
                  reinterpret_cast<float*>(scales), seq_len, dim,
                  to_stream(stream));
#else
              throw std::runtime_error("fht128_int4_quant_bf16 was not built "
                  "(requires ENABLE_SM80_INT8_CUTLASS and FLASHRT_ENABLE_CHAMELEON)");
#endif
          }, py::arg("x"), py::arg("out"), py::arg("scales"),
          py::arg("seq_len"), py::arg("dim"), py::arg("stream") = 0);
#endif  // FLASHRT_ENABLE_CHAMELEON


#ifdef ENABLE_MOTUS
    m.def("motus_fp4_conv3d_v19sf_ndhwc_bf16out",
        [](uintptr_t cache_x_fp4, uintptr_t new_x_fp4, uintptr_t w_fp4,
           uintptr_t cache_sfa, uintptr_t new_sfa, uintptr_t w_sfb,
           uintptr_t y_bf16, uintptr_t bias_bf16,
           int N, int T_cache, int T_new, int H, int W, int Ci, int Co,
           float alpha, uintptr_t stream) {
            return ::motus_fp4_conv3d_v19sf_ndhwc_bf16out(
                to_ptr(cache_x_fp4), to_ptr(new_x_fp4), to_ptr(w_fp4),
                to_ptr(cache_sfa), to_ptr(new_sfa), to_ptr(w_sfb),
                to_ptr(y_bf16), bias_bf16 ? to_ptr(bias_bf16) : nullptr,
                N, T_cache, T_new, H, W, Ci, Co, alpha, to_stream(stream));
        });
    m.def("motus_fp4_conv3d_v19sf_ndhwc_bf16out_v2",
        [](uintptr_t cache_x_fp4, uintptr_t new_x_fp4, uintptr_t w_fp4,
           uintptr_t cache_sfa, uintptr_t new_sfa, uintptr_t w_sfb,
           uintptr_t outer_w_fp32, uintptr_t y_bf16, uintptr_t bias_bf16,
           int N, int T_cache, int T_new, int H, int W, int Ci, int Co,
           float alpha, uintptr_t stream) {
            return ::motus_fp4_conv3d_v19sf_ndhwc_bf16out_v2(
                to_ptr(cache_x_fp4), to_ptr(new_x_fp4), to_ptr(w_fp4),
                to_ptr(cache_sfa), to_ptr(new_sfa), to_ptr(w_sfb),
                to_ptr(outer_w_fp32), to_ptr(y_bf16),
                bias_bf16 ? to_ptr(bias_bf16) : nullptr,
                N, T_cache, T_new, H, W, Ci, Co, alpha, to_stream(stream));
        });
    m.def("motus_fp4_conv3d_v19sfb_ncdhw_res_bf16out",
        [](uintptr_t cache_x_fp4, uintptr_t new_x_fp4, uintptr_t w_fp4,
           uintptr_t cache_sfa, uintptr_t new_sfa, uintptr_t w_sfb,
           uintptr_t y_bf16, uintptr_t bias_bf16, uintptr_t residual_bf16,
           int N, int T_cache, int T_new, int H, int W, int Ci, int Co,
           float alpha, uintptr_t stream) {
            return ::motus_fp4_conv3d_v19sfb_ncdhw_res_bf16out(
                to_ptr(cache_x_fp4), to_ptr(new_x_fp4), to_ptr(w_fp4),
                to_ptr(cache_sfa), to_ptr(new_sfa), to_ptr(w_sfb),
                to_ptr(y_bf16), bias_bf16 ? to_ptr(bias_bf16) : nullptr,
                residual_bf16 ? to_ptr(residual_bf16) : nullptr,
                N, T_cache, T_new, H, W, Ci, Co, alpha, to_stream(stream));
        });
    m.def("motus_fp4_conv3d_v19sfb_ncdhw_res_bf16out_v2",
        [](uintptr_t cache_x_fp4, uintptr_t new_x_fp4, uintptr_t w_fp4,
           uintptr_t cache_sfa, uintptr_t new_sfa, uintptr_t w_sfb,
           uintptr_t outer_w_fp32, uintptr_t y_bf16,
           uintptr_t bias_bf16, uintptr_t residual_bf16,
           int N, int T_cache, int T_new, int H, int W, int Ci, int Co,
           float alpha, uintptr_t stream) {
            return ::motus_fp4_conv3d_v19sfb_ncdhw_res_bf16out_v2(
                to_ptr(cache_x_fp4), to_ptr(new_x_fp4), to_ptr(w_fp4),
                to_ptr(cache_sfa), to_ptr(new_sfa), to_ptr(w_sfb),
                to_ptr(outer_w_fp32), to_ptr(y_bf16),
                bias_bf16 ? to_ptr(bias_bf16) : nullptr,
                residual_bf16 ? to_ptr(residual_bf16) : nullptr,
                N, T_cache, T_new, H, W, Ci, Co, alpha, to_stream(stream));
        });
    m.def("motus_fp4_conv3d_v19sfbk128_ncdhw_res_bf16out",
        [](uintptr_t cache_x_fp4, uintptr_t new_x_fp4, uintptr_t w_fp4,
           uintptr_t cache_sfa, uintptr_t new_sfa, uintptr_t w_sfb,
           uintptr_t y_bf16, uintptr_t bias_bf16, uintptr_t residual_bf16,
           int N, int T_cache, int T_new, int H, int W, int Ci, int Co,
           float alpha, uintptr_t stream) {
            return ::motus_fp4_conv3d_v19sfbk128_ncdhw_res_bf16out(
                to_ptr(cache_x_fp4), to_ptr(new_x_fp4), to_ptr(w_fp4),
                to_ptr(cache_sfa), to_ptr(new_sfa), to_ptr(w_sfb),
                to_ptr(y_bf16), bias_bf16 ? to_ptr(bias_bf16) : nullptr,
                residual_bf16 ? to_ptr(residual_bf16) : nullptr,
                N, T_cache, T_new, H, W, Ci, Co, alpha, to_stream(stream));
        });
    m.def("motus_bf16_rms_silu_quant_nvfp4_to_ndhwc_v1",
        [](uintptr_t x_bf16, uintptr_t gamma_bf16, uintptr_t awq_inv_scale_fp32,
           uintptr_t y_fp4, uintptr_t y_sf,
           int B, int C, int T, int H, int W, float eps, uintptr_t stream) {
            return ::motus_bf16_rms_silu_quant_nvfp4_to_ndhwc_v1(
                to_ptr(x_bf16), to_ptr(gamma_bf16),
                awq_inv_scale_fp32 ? to_ptr(awq_inv_scale_fp32) : nullptr,
                to_ptr(y_fp4), to_ptr(y_sf),
                B, C, T, H, W, eps, to_stream(stream));
        });
#endif

#ifdef ENABLE_QWEN36_FLASHINFER_XQA
    m.def("qwen36_flashinfer_xqa_bf16_fp8kv_spec",
        [](uintptr_t q, uintptr_t k_cache, uintptr_t v_cache,
           uintptr_t page_table, uintptr_t seq_lens, uintptr_t mask,
           uintptr_t out, uintptr_t semaphores, uintptr_t scratch,
           int max_seq_len, int q_seq_len, int sm_count,
           float q_scale, float kv_scale, bool enable_pdl,
           int64_t k_stride_page, int64_t k_stride_token,
           int64_t k_stride_head, uintptr_t stream) {
            qwen36_flashinfer_xqa_bf16_fp8kv_spec(
                to_ptr(q), to_ptr(k_cache), to_ptr(v_cache),
                reinterpret_cast<const int32_t*>(to_ptr(page_table)),
                reinterpret_cast<const uint32_t*>(to_ptr(seq_lens)),
                reinterpret_cast<const uint32_t*>(to_ptr(mask)),
                to_ptr(out),
                reinterpret_cast<uint32_t*>(to_ptr(semaphores)),
                to_ptr(scratch),
                max_seq_len, q_seq_len, sm_count, q_scale, kv_scale,
                enable_pdl, k_stride_page, k_stride_token, k_stride_head,
                to_stream(stream));
        },
        py::arg("q"), py::arg("k_cache"), py::arg("v_cache"),
        py::arg("page_table"), py::arg("seq_lens"), py::arg("mask"),
        py::arg("out"), py::arg("semaphores"), py::arg("scratch"),
        py::arg("max_seq_len"), py::arg("q_seq_len"), py::arg("sm_count"),
        py::arg("q_scale"), py::arg("kv_scale"), py::arg("enable_pdl"),
        py::arg("k_stride_page"), py::arg("k_stride_token"),
        py::arg("k_stride_head"), py::arg("stream") = 0);
#endif

#if defined(FLASHRT_HAVE_HYVLA_THOR) || defined(FLASHRT_HAVE_HYVLA_ORIN)
    m.def("hyvla_rope_qknorm_kvwrite_bf16",
        [](uintptr_t qkv, uintptr_t cos, uintptr_t sin, uintptr_t qn_w,
           uintptr_t kn_w, uintptr_t q_out, uintptr_t kbuf, uintptr_t vbuf,
           int S, int nq, int nkv, int hd, int S_tot, int off, float eps,
           int kv_rep, uintptr_t stream) {
            if (S <= 0 || nq <= 0 || nkv <= 0 || S_tot <= 0)
                throw py::value_error(
                    "hyvla_rope_qknorm_kvwrite_bf16 requires S>0, nq>0, "
                    "nkv>0, S_tot>0");
            if (hd != 128)
                throw py::value_error(
                    "hyvla_rope_qknorm_kvwrite_bf16 supports hd==128 only, "
                    "got " + std::to_string(hd));
            if (off < 0 || S > S_tot || off > S_tot - S)
                throw py::value_error(
                    "hyvla_rope_qknorm_kvwrite_bf16: invalid offset window "
                    "off=" + std::to_string(off) + " S=" + std::to_string(S) +
                    " S_tot=" + std::to_string(S_tot));
            if (!(eps > 0.f))
                throw py::value_error(
                    "hyvla_rope_qknorm_kvwrite_bf16 requires eps>0");
            if (kv_rep < 1)
                throw py::value_error(
                    "hyvla_rope_qknorm_kvwrite_bf16 requires kv_rep>=1");
            if (nq % nkv != 0 || nq / nkv != kv_rep)
                throw py::value_error(
                    "hyvla_rope_qknorm_kvwrite_bf16 requires "
                    "nq == nkv * kv_rep; got nq=" + std::to_string(nq) +
                    " nkv=" + std::to_string(nkv) +
                    " kv_rep=" + std::to_string(kv_rep));
            hyvla_rope_qknorm_kvwrite_bf16(
                reinterpret_cast<const void*>(qkv),
                reinterpret_cast<const void*>(cos),
                reinterpret_cast<const void*>(sin),
                reinterpret_cast<const void*>(qn_w),
                reinterpret_cast<const void*>(kn_w),
                reinterpret_cast<void*>(q_out),
                reinterpret_cast<void*>(kbuf),
                reinterpret_cast<void*>(vbuf),
                S, nq, nkv, hd, S_tot, off, eps, kv_rep, to_stream(stream));
        },
        py::arg("qkv"), py::arg("cos"), py::arg("sin"), py::arg("qn_w"),
        py::arg("kn_w"), py::arg("q_out"), py::arg("kbuf"), py::arg("vbuf"),
        py::arg("S"), py::arg("nq"), py::arg("nkv"), py::arg("hd"),
        py::arg("S_tot"), py::arg("off"), py::arg("eps") = 1e-5f,
        py::arg("kv_rep") = 1, py::arg("stream") = 0,
        "Hy-VLA fused RoPE(q,k)+QK-Norm(q,k)+KV-write megakernel (bf16). "
        "kv_rep>1 stores the KV cache pre-expanded for GQA.");

    m.def("hyvla_rope_qknorm_kvwrite_parallel_bf16",
        [](uintptr_t qkv, uintptr_t cos, uintptr_t sin, uintptr_t qn_w,
           uintptr_t kn_w, uintptr_t q_out, uintptr_t kbuf, uintptr_t vbuf,
           int S, int nq, int nkv, int hd, int S_tot, int off, float eps,
           int kv_rep, uintptr_t stream) {
            if (S <= 0 || nq <= 0 || nkv <= 0 || S_tot <= 0)
                throw py::value_error(
                    "hyvla_rope_qknorm_kvwrite_parallel_bf16 requires S>0, "
                    "nq>0, nkv>0, S_tot>0");
            if (hd != 128)
                throw py::value_error(
                    "hyvla_rope_qknorm_kvwrite_parallel_bf16 supports hd==128 "
                    "only, got " + std::to_string(hd));
            if (off < 0 || S > S_tot || off > S_tot - S)
                throw py::value_error(
                    "hyvla_rope_qknorm_kvwrite_parallel_bf16: invalid offset "
                    "window off=" + std::to_string(off) + " S=" +
                    std::to_string(S) + " S_tot=" + std::to_string(S_tot));
            if (!(eps > 0.f))
                throw py::value_error(
                    "hyvla_rope_qknorm_kvwrite_parallel_bf16 requires eps>0");
            if (kv_rep < 1)
                throw py::value_error(
                    "hyvla_rope_qknorm_kvwrite_parallel_bf16 requires "
                    "kv_rep>=1");
            if (nq % nkv != 0 || nq / nkv != kv_rep)
                throw py::value_error(
                    "hyvla_rope_qknorm_kvwrite_parallel_bf16 requires "
                    "nq == nkv * kv_rep; got nq=" + std::to_string(nq) +
                    " nkv=" + std::to_string(nkv) +
                    " kv_rep=" + std::to_string(kv_rep));
            hyvla_rope_qknorm_kvwrite_parallel_bf16(
                reinterpret_cast<const void*>(qkv),
                reinterpret_cast<const void*>(cos),
                reinterpret_cast<const void*>(sin),
                reinterpret_cast<const void*>(qn_w),
                reinterpret_cast<const void*>(kn_w),
                reinterpret_cast<void*>(q_out),
                reinterpret_cast<void*>(kbuf),
                reinterpret_cast<void*>(vbuf),
                S, nq, nkv, hd, S_tot, off, eps, kv_rep, to_stream(stream));
        },
        py::arg("qkv"), py::arg("cos"), py::arg("sin"), py::arg("qn_w"),
        py::arg("kn_w"), py::arg("q_out"), py::arg("kbuf"), py::arg("vbuf"),
        py::arg("S"), py::arg("nq"), py::arg("nkv"), py::arg("hd"),
        py::arg("S_tot"), py::arg("off"), py::arg("eps") = 1e-5f,
        py::arg("kv_rep") = 1, py::arg("stream") = 0,
        "Hy-VLA fused RoPE(q,k)+QK-Norm(q,k)+KV-write (bf16), parallel-head "
        "grid (S, nq+2*nkv); bit-exact with hyvla_rope_qknorm_kvwrite_bf16.");

    m.def("hyvla_rope_qknorm_kvwrite_qb_bf16",
        [](uintptr_t qkv, uintptr_t cos, uintptr_t sin, uintptr_t qn_w,
           uintptr_t kn_w, uintptr_t qb, uintptr_t kbuf, uintptr_t vbuf,
           int S, int nq, int nkv, int hd, int S_tot, int off, float eps,
           int kv_rep, uintptr_t stream) {
            if (S <= 0 || nq <= 0 || nkv <= 0 || S_tot <= 0)
                throw py::value_error(
                    "hyvla_rope_qknorm_kvwrite_qb_bf16 requires S>0, nq>0, "
                    "nkv>0, S_tot>0");
            if (hd != 128)
                throw py::value_error(
                    "hyvla_rope_qknorm_kvwrite_qb_bf16 supports hd==128 only, "
                    "got " + std::to_string(hd));
            if (off < 0 || S > S_tot || off > S_tot - S)
                throw py::value_error(
                    "hyvla_rope_qknorm_kvwrite_qb_bf16: invalid offset window "
                    "off=" + std::to_string(off) + " S=" + std::to_string(S) +
                    " S_tot=" + std::to_string(S_tot));
            if (!(eps > 0.f))
                throw py::value_error(
                    "hyvla_rope_qknorm_kvwrite_qb_bf16 requires eps>0");
            if (kv_rep < 1)
                throw py::value_error(
                    "hyvla_rope_qknorm_kvwrite_qb_bf16 requires kv_rep>=1");
            if (nq % nkv != 0 || nq / nkv != kv_rep)
                throw py::value_error(
                    "hyvla_rope_qknorm_kvwrite_qb_bf16 requires "
                    "nq == nkv * kv_rep; got nq=" + std::to_string(nq) +
                    " nkv=" + std::to_string(nkv) +
                    " kv_rep=" + std::to_string(kv_rep));
            hyvla_rope_qknorm_kvwrite_qb_bf16(
                reinterpret_cast<const void*>(qkv),
                reinterpret_cast<const void*>(cos),
                reinterpret_cast<const void*>(sin),
                reinterpret_cast<const void*>(qn_w),
                reinterpret_cast<const void*>(kn_w),
                reinterpret_cast<void*>(qb),
                reinterpret_cast<void*>(kbuf),
                reinterpret_cast<void*>(vbuf),
                S, nq, nkv, hd, S_tot, off, eps, kv_rep, to_stream(stream));
        },
        py::arg("qkv"), py::arg("cos"), py::arg("sin"), py::arg("qn_w"),
        py::arg("kn_w"), py::arg("qb"), py::arg("kbuf"), py::arg("vbuf"),
        py::arg("S"), py::arg("nq"), py::arg("nkv"), py::arg("hd"),
        py::arg("S_tot"), py::arg("off"), py::arg("eps") = 1e-5f,
        py::arg("kv_rep") = 1, py::arg("stream") = 0,
        "Hy-VLA fused RoPE(q,k)+QK-Norm(q,k)+KV-write (bf16) writing Q directly "
        "in the FA2 denoise (2,S,nq,hd) packing (replaces the prepare_q pass).");

    m.def("hyvla_prefill_attn_bf16",
        [](uintptr_t q, uintptr_t k, uintptr_t v, uintptr_t o,
           uintptr_t mask, uintptr_t active, int S, int H, float scale,
           int q_stride_h, int k_stride_h, int v_stride_h, uintptr_t stream) {
            if (S <= 0 || H <= 0)
                throw py::value_error(
                    "hyvla_prefill_attn_bf16 requires S>0, H>0");
            hyvla_prefill_attn_bf16(
                reinterpret_cast<const void*>(q),
                reinterpret_cast<const void*>(k),
                reinterpret_cast<const void*>(v),
                reinterpret_cast<void*>(o),
                reinterpret_cast<const void*>(mask),
                reinterpret_cast<const void*>(active),
                S, H, scale, q_stride_h, k_stride_h, v_stride_h,
                to_stream(stream));
        },
        py::arg("q"), py::arg("k"), py::arg("v"), py::arg("o"),
        py::arg("mask"), py::arg("active"), py::arg("S"), py::arg("H"),
        py::arg("scale") = 1.0f,
        py::arg("q_stride_h"), py::arg("k_stride_h"), py::arg("v_stride_h"),
        py::arg("stream") = 0,
        "Hy-VLA prefill block-sparse segment-mask attention (bf16, SM80 WMMA). "
        "q/k/v are (H,S,128) row-major with d-stride 1 and row-stride 128; "
        "*_stride_h is the head stride. O is written (S,H,128) row-major "
        "(consumer layout). mask is (S,S) fp32 additive (0/-inf); "
        "active is a (ceil(S/64),H) uint32 bitmask of active key blocks.");

    m.def("hyvla_euler_update_bf16_fp32",
        [](uintptr_t x, uintptr_t v, uintptr_t x_bf16, float dt, long n,
           uintptr_t stream) {
            hyvla_euler_update_bf16_fp32(
                reinterpret_cast<void*>(x),
                reinterpret_cast<const void*>(v),
                reinterpret_cast<void*>(x_bf16), dt, n, to_stream(stream));
        },
        py::arg("x"), py::arg("v"), py::arg("x_bf16"), py::arg("dt"),
        py::arg("n"), py::arg("stream") = 0,
        "Hy-VLA denoise Euler update: x_fp32 += dt * (float)v_bf16, also "
        "emitting a bf16 copy; v=0/dt=0 only refreshes the bf16 copy.");

    m.def("hyvla_vit_add_layer_norm_bf16",
        [](uintptr_t residual, uintptr_t x_add, uintptr_t ln_weight,
           uintptr_t ln_bias, uintptr_t out, int rows, int dim, float eps,
           uintptr_t stream) {
            if (rows <= 0 || dim <= 0 || (dim & 1) != 0)
                throw py::value_error(
                    "hyvla_vit_add_layer_norm_bf16 requires rows>0 and a "
                    "positive even dim");
            if (!(eps > 0.f))
                throw py::value_error(
                    "hyvla_vit_add_layer_norm_bf16 requires eps>0");
            hyvla_vit_add_layer_norm_bf16(
                reinterpret_cast<void*>(residual),
                reinterpret_cast<const void*>(x_add),
                reinterpret_cast<const void*>(ln_weight),
                reinterpret_cast<const void*>(ln_bias),
                reinterpret_cast<void*>(out), rows, dim, eps,
                to_stream(stream));
        },
        py::arg("residual"), py::arg("x_add"), py::arg("ln_weight"),
        py::arg("ln_bias"), py::arg("out"), py::arg("rows"), py::arg("dim"),
        py::arg("eps") = 1e-6f, py::arg("stream") = 0,
        "Hy-VLA ViT fused residual-add (bf16 round, in-place) + LayerNorm.");

    m.def("hyvla_vit_res_add_ln_time_bf16",
        [](uintptr_t residual, uintptr_t x_add, uintptr_t pe,
           uintptr_t ln_weight, uintptr_t ln_bias, uintptr_t out,
           int rows, int dim, int n, int kf, float eps, uintptr_t stream) {
            if (rows <= 0 || dim <= 0 || (dim & 1) != 0)
                throw py::value_error(
                    "hyvla_vit_res_add_ln_time_bf16 requires rows>0 and a "
                    "positive even dim");
            hyvla_vit_res_add_ln_time_bf16(
                reinterpret_cast<void*>(residual),
                reinterpret_cast<const void*>(x_add),
                reinterpret_cast<const void*>(pe),
                reinterpret_cast<const void*>(ln_weight),
                reinterpret_cast<const void*>(ln_bias),
                reinterpret_cast<void*>(out), rows, dim, n, kf, eps,
                to_stream(stream));
        },
        py::arg("residual"), py::arg("x_add"), py::arg("pe"),
        py::arg("ln_weight"), py::arg("ln_bias"), py::arg("out"),
        py::arg("rows"), py::arg("dim"), py::arg("n"), py::arg("kf"),
        py::arg("eps") = 1e-6f, py::arg("stream") = 0,
        "Hy-VLA ViT spacetime fused residual-add (in-place) + "
        "LayerNorm(residual + time_pe); x_add may be 0 to skip the add.");

    m.def("hyvla_vit_tail_slice_bf16",
        [](uintptr_t x, uintptr_t x_add, uintptr_t out,
           int num_cam, int K, int n, int d, uintptr_t stream) {
            hyvla_vit_tail_slice_bf16(
                reinterpret_cast<const void*>(x),
                reinterpret_cast<const void*>(x_add),
                reinterpret_cast<void*>(out), num_cam, K, n, d,
                to_stream(stream));
        },
        py::arg("x"), py::arg("x_add"), py::arg("out"),
        py::arg("num_cam"), py::arg("K"), py::arg("n"), py::arg("d"),
        py::arg("stream") = 0,
        "Hy-VLA ViT tail: out(num_cam,n,d) = last history frame of (x + x_add); "
        "x/x_add are (num_cam*K,n,d), x_add may be 0.");

    m.def("hyvla_vit_pos_add_bf16",
        [](uintptr_t xbuf, uintptr_t pe, uintptr_t out,
           int B, int n, int d, uintptr_t stream) {
            hyvla_vit_pos_add_bf16(
                reinterpret_cast<const void*>(xbuf),
                reinterpret_cast<const void*>(pe),
                reinterpret_cast<void*>(out), B, n, d, to_stream(stream));
        },
        py::arg("xbuf"), py::arg("pe"), py::arg("out"),
        py::arg("B"), py::arg("n"), py::arg("d"), py::arg("stream") = 0,
        "Hy-VLA ViT patch+pos embedding: out(B,n,d) = xbuf(B,d,n)^T + pe(n,d).");

    m.def("hyvla_vit_patch_bias_bf16",
        [](uintptr_t y, uintptr_t bias, int B, int C, int H, int W,
           uintptr_t stream) {
            hyvla_vit_patch_bias_bf16(
                reinterpret_cast<void*>(y),
                reinterpret_cast<const void*>(bias), B, C, H, W,
                to_stream(stream));
        },
        py::arg("y"), py::arg("bias"), py::arg("B"), py::arg("C"),
        py::arg("H"), py::arg("W"), py::arg("stream") = 0,
        "Hy-VLA ViT patch-embed bias add: y(B,C,H,W) += bias(C,).");

    m.def("hyvla_merger_pool_bf16",
        [](uintptr_t x, uintptr_t new_x, uintptr_t fused,
           int B, int H, int W, int C, uintptr_t stream) {
            hyvla_merger_pool_bf16(
                reinterpret_cast<const void*>(x),
                reinterpret_cast<void*>(new_x),
                reinterpret_cast<void*>(fused), B, H, W, C,
                to_stream(stream));
        },
        py::arg("x"), py::arg("new_x"), py::arg("fused"),
        py::arg("B"), py::arg("H"), py::arg("W"), py::arg("C"),
        py::arg("stream") = 0,
        "Hy-VLA merger pool: new_x(B,H/2,W/2,4,C), fused(B,H/2,W/2,4,2C).");

    m.def("hyvla_merger_gate_bf16",
        [](uintptr_t score, uintptr_t new_x, uintptr_t out,
           int B, int h, int w, int C, uintptr_t stream) {
            hyvla_merger_gate_bf16(
                reinterpret_cast<const void*>(score),
                reinterpret_cast<const void*>(new_x),
                reinterpret_cast<void*>(out), B, h, w, C, to_stream(stream));
        },
        py::arg("score"), py::arg("new_x"), py::arg("out"),
        py::arg("B"), py::arg("h"), py::arg("w"), py::arg("C"),
        py::arg("stream") = 0,
        "Hy-VLA merger gate: out = sum_g new_x[g]*softmax_g(score).");

    m.def("hyvla_prefix_scatter_bf16",
        [](uintptr_t merged, uintptr_t buf, uintptr_t dest, int nt, int C,
           uintptr_t stream) {
            hyvla_prefix_scatter_bf16(
                reinterpret_cast<const void*>(merged),
                reinterpret_cast<void*>(buf),
                reinterpret_cast<const void*>(dest), nt, C, to_stream(stream));
        },
        py::arg("merged"), py::arg("buf"), py::arg("dest"),
        py::arg("nt"), py::arg("C"), py::arg("stream") = 0,
        "Hy-VLA prefix scatter: buf[dest[j], :] = merged[j, :].");

m.def("hyvla_vit_add_layer_norm_to_fp8_block128_bf16",
        [](uintptr_t residual, uintptr_t x_add, uintptr_t ln_weight,
           uintptr_t ln_bias, uintptr_t out_fp8, uintptr_t scale,
           int rows, int dim, float eps, uintptr_t stream) {
            if (rows <= 0 || dim <= 0 || (dim % 128) != 0)
                throw py::value_error(
                    "hyvla_vit_add_layer_norm_to_fp8_block128_bf16 requires "
                    "rows>0 and a dim multiple of 128");
            if (!(eps > 0.f))
                throw py::value_error(
                    "hyvla_vit_add_layer_norm_to_fp8_block128_bf16 requires "
                    "eps>0");
            hyvla_vit_add_layer_norm_to_fp8_block128_bf16(
                reinterpret_cast<void*>(residual),
                reinterpret_cast<const void*>(x_add),
                reinterpret_cast<const void*>(ln_weight),
                reinterpret_cast<const void*>(ln_bias),
                reinterpret_cast<void*>(out_fp8),
                reinterpret_cast<float*>(scale),
                rows, dim, eps, to_stream(stream));
        },
        py::arg("residual"), py::arg("x_add"), py::arg("ln_weight"),
        py::arg("ln_bias"), py::arg("out_fp8"), py::arg("scale"),
        py::arg("rows"), py::arg("dim"),
        py::arg("eps") = 1e-6f, py::arg("stream") = 0,
        "Hy-VLA ViT fused residual-add + LayerNorm + block-128 FP8 quant.");

    m.def("hyvla_fa2_denoise_gather_o_fp8_block128_bf16",
        [](uintptr_t ob, uintptr_t a8, uintptr_t ascale, int S, int H, int D,
           uintptr_t stream) {
            if (S <= 0 || H <= 0 || D <= 0 || (H * D) % 128 != 0)
                throw py::value_error(
                    "hyvla_fa2_denoise_gather_o_fp8_block128_bf16 requires "
                    "S,H,D>0 and (H*D)%128==0");
            hyvla_fa2_denoise_gather_o_fp8_block128_bf16(
                reinterpret_cast<const void*>(ob),
                reinterpret_cast<void*>(a8), reinterpret_cast<void*>(ascale),
                S, H, D, to_stream(stream));
        },
        py::arg("ob"), py::arg("a8"), py::arg("ascale"),
        py::arg("S"), py::arg("H"), py::arg("D"), py::arg("stream") = 0,
        "Hy-VLA denoise FA2 output gather + block-128 FP8 quant.");

    m.def("hyvla_fa2_denoise_gather_o_nvfp4_bf16",
        [](uintptr_t ob, uintptr_t packed, uintptr_t sf_swz, int S, int H,
           int D, uintptr_t stream) {
            if (S <= 0 || H <= 0 || D <= 0 || (H * D) % 16 != 0)
                throw py::value_error(
                    "hyvla_fa2_denoise_gather_o_nvfp4_bf16 requires "
                    "S,H,D>0 and (H*D)%16==0");
            hyvla_fa2_denoise_gather_o_nvfp4_bf16(
                reinterpret_cast<const void*>(ob),
                reinterpret_cast<void*>(packed), reinterpret_cast<void*>(sf_swz),
                S, H, D, to_stream(stream));
        },
        py::arg("ob"), py::arg("packed"), py::arg("sf_swz"),
        py::arg("S"), py::arg("H"), py::arg("D"), py::arg("stream") = 0,
        "Hy-VLA denoise FA2 output gather + NVFP4 swizzled quant.");

    m.def("hyvla_vit_proj_gather_nvfp4_swizzled_bf16",
        [](uintptr_t o, uintptr_t out_fp4, uintptr_t out_sfa, int bk, int H,
           int N, int Ds, int Dh, uintptr_t stream) {
            hyvla_vit_proj_gather_nvfp4_swizzled_bf16(
                reinterpret_cast<const void*>(o),
                reinterpret_cast<void*>(out_fp4),
                reinterpret_cast<void*>(out_sfa), bk, H, N, Ds, Dh,
                to_stream(stream));
        },
        py::arg("o"), py::arg("out_fp4"), py::arg("out_sfa"), py::arg("bk"),
        py::arg("H"), py::arg("N"), py::arg("Ds"), py::arg("Dh"),
        py::arg("stream") = 0,
        "Hy-VLA ViT spatial-output gather + NVFP4 swizzled quant.");

    m.def("hyvla_resize_pad_bilinear_bf16",
        [](uintptr_t in, uintptr_t out, int B, int Cc, int H, int W,
           int RH, int RW, int OH, int OW, int pad_top, int pad_left,
           float pad_value, uintptr_t stream) {
            hyvla_resize_pad_bilinear_bf16(
                reinterpret_cast<const void*>(in),
                reinterpret_cast<void*>(out), B, Cc, H, W, RH, RW, OH, OW,
                pad_top, pad_left, pad_value, to_stream(stream));
        },
        py::arg("in"), py::arg("out"), py::arg("B"), py::arg("Cc"),
        py::arg("H"), py::arg("W"), py::arg("RH"), py::arg("RW"),
        py::arg("OH"), py::arg("OW"), py::arg("pad_top"), py::arg("pad_left"),
        py::arg("pad_value") = 0.0f, py::arg("stream") = 0,
        "Hy-VLA aspect-preserving bilinear resize + centre pad (bf16).");

    m.def("hyvla_resize_pad_bilinear_scale_bf16",
        [](uintptr_t in, uintptr_t out, int B, int Cc, int H, int W,
           int RH, int RW, int OH, int OW, int pad_top, int pad_left,
           float pad_value, float scale, float offset, uintptr_t stream) {
            hyvla_resize_pad_bilinear_scale_bf16(
                reinterpret_cast<const void*>(in),
                reinterpret_cast<void*>(out), B, Cc, H, W, RH, RW, OH, OW,
                pad_top, pad_left, pad_value, scale, offset, to_stream(stream));
        },
        py::arg("in"), py::arg("out"), py::arg("B"), py::arg("Cc"),
        py::arg("H"), py::arg("W"), py::arg("RH"), py::arg("RW"),
        py::arg("OH"), py::arg("OW"), py::arg("pad_top"), py::arg("pad_left"),
        py::arg("pad_value") = 0.0f, py::arg("scale") = 1.0f,
        py::arg("offset") = 0.0f, py::arg("stream") = 0,
        "Hy-VLA resize+pad with a fused affine: out = resize(...)*scale + offset.");

    m.def("hyvla_vit_add_layer_norm_to_nvfp4_swizzled_bf16",
        [](uintptr_t residual, uintptr_t x_add, uintptr_t ln_weight,
           uintptr_t ln_bias, uintptr_t out_fp4, uintptr_t out_sfa,
           int rows, int dim, float eps, uintptr_t stream) {
            if (rows <= 0 || dim <= 0 || (dim % 16) != 0)
                throw py::value_error(
                    "hyvla_vit_add_layer_norm_to_nvfp4_swizzled_bf16 requires "
                    "rows>0 and dim%16==0");
            if (!(eps > 0.f))
                throw py::value_error(
                    "hyvla_vit_add_layer_norm_to_nvfp4_swizzled_bf16 requires "
                    "eps>0");
            hyvla_vit_add_layer_norm_to_nvfp4_swizzled_bf16(
                reinterpret_cast<void*>(residual),
                reinterpret_cast<const void*>(x_add),
                reinterpret_cast<const void*>(ln_weight),
                reinterpret_cast<const void*>(ln_bias),
                reinterpret_cast<void*>(out_fp4),
                reinterpret_cast<void*>(out_sfa),
                rows, dim, eps, to_stream(stream));
        },
        py::arg("residual"), py::arg("x_add"), py::arg("ln_weight"),
        py::arg("ln_bias"), py::arg("out_fp4"), py::arg("out_sfa"),
        py::arg("rows"), py::arg("dim"),
        py::arg("eps") = 1e-6f, py::arg("stream") = 0,
        "Hy-VLA ViT fused residual-add + LayerNorm + NVFP4 swizzled quant.");

    m.def("hyvla_vit_temporal_mix_bf16",
        [](uintptr_t q, uintptr_t k, uintptr_t v, uintptr_t out,
           int b, int kf, int H, int N, int D,
           int64_t s_bk, int64_t s_h, int64_t s_n,
           float scale, uintptr_t stream) {
            if (b <= 0 || H <= 0 || N <= 0 || D <= 0 || kf < 1 || kf > 8 ||
                D > 128)
                throw py::value_error(
                    "hyvla_vit_temporal_mix_bf16 requires b,H,N,D>0, "
                    "1<=kf<=8 and D<=128");
            hyvla_vit_temporal_mix_bf16(
                reinterpret_cast<const void*>(q),
                reinterpret_cast<const void*>(k),
                reinterpret_cast<const void*>(v),
                reinterpret_cast<void*>(out),
                b, kf, H, N, D, (long)s_bk, (long)s_h, (long)s_n, scale,
                to_stream(stream));
        },
        py::arg("q"), py::arg("k"), py::arg("v"), py::arg("out"),
        py::arg("b"), py::arg("kf"), py::arg("H"), py::arg("N"), py::arg("D"),
        py::arg("s_bk"), py::arg("s_h"), py::arg("s_n"),
        py::arg("scale") = 1.0f, py::arg("stream") = 0,
        "Hy-VLA ViT spacetime causal-in-time mix (bf16). q/k/v are "
        "(b*kf,H,N,D) with caller strides; out is contiguous that shape.");

    m.def("hyvla_fa2_denoise_prepare_q_bf16",
        [](uintptr_t q, uintptr_t qb, int S, int H, int D, uintptr_t stream) {
            if (S <= 1 || H <= 0 || D <= 0)
                throw py::value_error(
                    "hyvla_fa2_denoise_prepare_q_bf16 requires S>1, H>0, D>0");
            hyvla_fa2_denoise_prepare_q_bf16(
                reinterpret_cast<const void*>(q),
                reinterpret_cast<void*>(qb), S, H, D, to_stream(stream));
        },
        py::arg("q"), py::arg("qb"), py::arg("S"), py::arg("H"), py::arg("D"),
        py::arg("stream") = 0,
        "Hy-VLA FA2 denoise query gather: q (1,H,S,D) -> qb (2,S,H,D); writes "
        "only non-dummy rows (qb must be pre-zeroed).");

#ifdef FLASHRT_HAVE_HYVLA_THOR
    m.def("hyvla_quant_fp8_dyn_bf16",
        [](uintptr_t x, uintptr_t out, uintptr_t scale, int n, uintptr_t stream) {
            if (n <= 0)
                throw py::value_error("hyvla_quant_fp8_dyn_bf16 requires n>0");
            hyvla_quant_fp8_dyn_bf16(
                reinterpret_cast<const void*>(x),
                reinterpret_cast<void*>(out),
                reinterpret_cast<float*>(scale), n, to_stream(stream));
        },
        py::arg("x"), py::arg("out"), py::arg("scale"), py::arg("n"),
        py::arg("stream") = 0,
        "Hy-VLA single-CTA dynamic per-tensor FP8 quant (small M, graph-safe).");

    m.def("hyvla_ffn_gu_silu_bf16",
        [](uintptr_t x, uintptr_t gu, uintptr_t act, int M, int K, int Nout,
           uintptr_t sx, float sgu, uintptr_t stream) {
            if (M <= 0 || K <= 0 || Nout <= 0)
                throw py::value_error(
                    "hyvla_ffn_gu_silu_bf16 requires M>0, K>0, Nout>0");
            if (K % 16 != 0)
                throw py::value_error(
                    "hyvla_ffn_gu_silu_bf16 requires K%16==0, got K=" +
                    std::to_string(K));
            if (Nout % 32 != 0)
                throw py::value_error(
                    "hyvla_ffn_gu_silu_bf16 requires Nout%32==0, got Nout=" +
                    std::to_string(Nout));
            hyvla_ffn_gu_silu_bf16(
                reinterpret_cast<const void*>(x), reinterpret_cast<const void*>(gu),
                reinterpret_cast<void*>(act), M, K, Nout,
                reinterpret_cast<const void*>(sx), sgu, to_stream(stream));
        },
        py::arg("x"), py::arg("gu"), py::arg("act"), py::arg("M"), py::arg("K"),
        py::arg("Nout"), py::arg("sx"), py::arg("sgu"), py::arg("stream") = 0,
        "Hy-VLA FFN kernel A: gu-GEMM gate/up + silu_mul -> bf16 act (Thor).");

    m.def("hyvla_ffn_dn_res_bf16",
        [](uintptr_t a, uintptr_t dn, uintptr_t res, uintptr_t y, int M, int K, int N,
           uintptr_t sa, float sdn, uintptr_t stream) {
            if (M <= 0 || K <= 0 || N <= 0)
                throw py::value_error(
                    "hyvla_ffn_dn_res_bf16 requires M>0, K>0, N>0");
            if (K % 16 != 0)
                throw py::value_error(
                    "hyvla_ffn_dn_res_bf16 requires K%16==0, got K=" +
                    std::to_string(K));
            if (N % 32 != 0)
                throw py::value_error(
                    "hyvla_ffn_dn_res_bf16 requires N%32==0, got N=" +
                    std::to_string(N));
            hyvla_ffn_dn_res_bf16(
                reinterpret_cast<const void*>(a), reinterpret_cast<const void*>(dn),
                reinterpret_cast<const void*>(res), reinterpret_cast<void*>(y),
                M, K, N, reinterpret_cast<const void*>(sa), sdn, to_stream(stream));
        },
        py::arg("a"), py::arg("dn"), py::arg("res"), py::arg("y"), py::arg("M"),
        py::arg("K"), py::arg("N"), py::arg("sa"), py::arg("sdn"),
        py::arg("stream") = 0,
        "Hy-VLA FFN kernel B: dn-GEMM + residual -> bf16 (Thor).");
#endif
#endif

#ifdef ENABLE_LINGBOT
#include "kernels/lingbot_bindings.inc"   // m.def("lingbot_...", &lingbot_...) for the LingBot-VLA model
#endif

    // The implementation is in csrc/kernels/fp4_w4a4_mma_sm120.cu, compiled
    // into flash_rt_kernels by the Group A block (CMakeLists.txt) only for
    // GPU_ARCH 120/121. Guard the binding with the SAME condition that defines
    // ENABLE_CUTLASS_SM120_NVFP4_W4A16, so on every other arch the Python
    // symbol and its implementation drop together -- the pattern the
    // fp4_w4a4_* bindings above already use.
#ifdef ENABLE_CUTLASS_SM120_NVFP4_W4A16
    m.def("fp4_w4a4_mma_sm120_gated_geglu_fp4out",
        [](uintptr_t A_packed, uintptr_t B_packed,
           uintptr_t D_packed, uintptr_t SFD,
           uintptr_t SFA, uintptr_t SFB,
           float alpha, int N, int K, uintptr_t stream) -> int {
          return flash_rt::gemm::fp4_w4a4_mma_sm120_gated_geglu_fp4out(
              to_ptr(A_packed), to_ptr(B_packed),
              to_ptr(D_packed), to_ptr(SFD),
              to_ptr(SFA), to_ptr(SFB),
              alpha, N, K, to_stream(stream));
        },
        py::arg("A_packed"), py::arg("B_packed"),
        py::arg("D_packed"), py::arg("SFD"),
        py::arg("SFA"), py::arg("SFB"),
        py::arg("alpha") = 1.0f, py::arg("N"), py::arg("K"),
        py::arg("stream") = 0);

#ifdef FLASHRT_BUILD_XVLA
    // X-VLA small-M NVFP4 GEMMs (csrc/kernels/xvla_fp4_gemm_sm120.cu, same
    // GPU_ARCH 120/121 block). Same operands and arguments as the cutlass
    // entries they replace, bit-identical outputs; return 0 on success.
    m.def("xvla_fp4_gemm_bias_bf16out",
        [](uintptr_t A_packed, uintptr_t B_packed, uintptr_t D, uintptr_t bias,
           int M, int N, int K, uintptr_t SFA, uintptr_t SFB, float alpha,
           uintptr_t stream) -> int {
          return flash_rt::xvla::fp4_gemm_bias_bf16out(
              to_ptr(A_packed), to_ptr(B_packed), to_ptr(D), to_ptr(bias),
              M, N, K, to_ptr(SFA), to_ptr(SFB), alpha, to_stream(stream));
        },
        py::arg("A_packed"), py::arg("B_packed"), py::arg("D"),
        py::arg("bias"), py::arg("M"), py::arg("N"), py::arg("K"),
        py::arg("SFA"), py::arg("SFB"),
        py::arg("alpha") = 1.0f, py::arg("stream") = 0);
    m.def("xvla_fp4_gemm_bias_gelu_fp4out",
        [](uintptr_t A_packed, uintptr_t B_packed, uintptr_t SFA, uintptr_t SFB,
           uintptr_t bias, uintptr_t D_packed, uintptr_t SFD, int M, int N, int K,
           float alpha, uintptr_t stream) -> int {
          return flash_rt::xvla::fp4_gemm_bias_gelu_fp4out(
              to_ptr(A_packed), to_ptr(B_packed), to_ptr(SFA), to_ptr(SFB),
              to_ptr(bias), to_ptr(D_packed), to_ptr(SFD), M, N, K, alpha,
              to_stream(stream));
        },
        py::arg("A_packed"), py::arg("B_packed"), py::arg("SFA"),
        py::arg("SFB"), py::arg("bias"), py::arg("D_packed"), py::arg("SFD"),
        py::arg("M"), py::arg("N"), py::arg("K"),
        py::arg("alpha") = 1.0f, py::arg("stream") = 0);
#endif  // FLASHRT_BUILD_XVLA
#endif  // ENABLE_CUTLASS_SM120_NVFP4_W4A16

#if defined(ENABLE_CUTLASS_SM120_NVFP4_W4A16) && defined(FLASHRT_BUILD_XVLA)
    // ── X-VLA (soft-prompted flow-matching VLA) graph-safe bf16 helpers ──
    m.def("xvla_add2_bf16", [](uintptr_t a, uintptr_t b, uintptr_t out, int n,
                               uintptr_t stream) {
        flash_rt::xvla::add2_bf16(typed_ptr<__nv_bfloat16>(a),
                                  typed_ptr<__nv_bfloat16>(b),
                                  typed_ptr<__nv_bfloat16>(out), n, to_stream(stream));
    }, py::arg("a"), py::arg("b"), py::arg("out"), py::arg("n"), py::arg("stream") = 0);
    m.def("xvla_flow_step_bf16",
          [](uintptr_t x1, uintptr_t prev, uintptr_t act_tok, uintptr_t time,
             double t, int rows, int dim, int stride, int g0, int g1, int toff,
             int time_dim, uintptr_t stream) {
        flash_rt::xvla::flow_step_bf16(
            typed_ptr<__nv_bfloat16>(x1), typed_ptr<__nv_bfloat16>(prev),
            typed_ptr<__nv_bfloat16>(act_tok), typed_ptr<__nv_bfloat16>(time),
            static_cast<float>(t), rows, dim, stride, g0, g1, toff, time_dim,
            to_stream(stream));
    }, py::arg("x1"), py::arg("prev"), py::arg("act_tok"), py::arg("time"),
       py::arg("t"), py::arg("rows"), py::arg("dim"), py::arg("stride"),
       py::arg("g0"), py::arg("g1"), py::arg("toff"), py::arg("time_dim"),
       py::arg("stream") = 0);
    m.def("xvla_action_decoder_gemv",
          [](uintptr_t x, uintptr_t w, uintptr_t bias, uintptr_t out,
             int M, int N, int K, uintptr_t stream) {
        flash_rt::xvla::action_decoder_gemv_bf16(
            typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(w),
            typed_ptr<__nv_bfloat16>(bias), typed_ptr<__nv_bfloat16>(out),
            M, N, K, to_stream(stream));
    }, py::arg("x"), py::arg("w"), py::arg("bias"), py::arg("out"),
       py::arg("M"), py::arg("N"), py::arg("K"), py::arg("stream") = 0);

    m.def("xvla_proprio_bf16",
          [](uintptr_t state, uintptr_t act_tok, int rows, int stride, int poff,
             int dim_proprio, int n_state, int g0, int g1, uintptr_t stream) {
        flash_rt::xvla::proprio_bf16(
            typed_ptr<float>(state), typed_ptr<__nv_bfloat16>(act_tok), rows,
            stride, poff, dim_proprio, n_state, g0, g1, to_stream(stream));
    }, py::arg("state"), py::arg("act_tok"), py::arg("rows"), py::arg("stride"),
       py::arg("poff"), py::arg("dim_proprio"), py::arg("n_state"),
       py::arg("g0"), py::arg("g1"), py::arg("stream") = 0);
    m.def("xvla_finalize_bf16",
          [](uintptr_t in, uintptr_t out, int rows, int dim, int stride, int g0,
             int g1, uintptr_t stream) {
        flash_rt::xvla::finalize_bf16(typed_ptr<__nv_bfloat16>(in),
                                      typed_ptr<float>(out), rows, dim, stride,
                                      g0, g1, to_stream(stream));
    }, py::arg("in"), py::arg("out"), py::arg("rows"), py::arg("dim"),
       py::arg("stride"), py::arg("g0"), py::arg("g1"), py::arg("stream") = 0);
    m.def("xvla_cast_f16_to_bf16", [](uintptr_t in, uintptr_t out, int n,
                                      uintptr_t stream) {
        flash_rt::xvla::cast_f16_to_bf16(typed_ptr<__half>(in),
                                         typed_ptr<__nv_bfloat16>(out), n,
                                         to_stream(stream));
    }, py::arg("in"), py::arg("out"), py::arg("n"), py::arg("stream") = 0);
    m.def("xvla_copy_f16", [](uintptr_t in, uintptr_t out, int n, uintptr_t stream) {
        flash_rt::xvla::copy_f16(typed_ptr<__half>(in), typed_ptr<__half>(out), n,
                                 to_stream(stream));
    }, py::arg("in"), py::arg("out"), py::arg("n"), py::arg("stream") = 0);
    m.def("xvla_copy_bf16", [](uintptr_t in, uintptr_t out, int n, uintptr_t stream) {
        flash_rt::xvla::copy_bf16(typed_ptr<__nv_bfloat16>(in),
                                  typed_ptr<__nv_bfloat16>(out), n, to_stream(stream));
    }, py::arg("in"), py::arg("out"), py::arg("n"), py::arg("stream") = 0);
    m.def("xvla_ln_quant_bf16_nt256",
          [](uintptr_t x, uintptr_t w, uintptr_t b, uintptr_t packed,
             uintptr_t sf, int rows, int cols, float eps, uintptr_t stream) {
        flash_rt::xvla::ln_quant_bf16_nt256(typed_ptr<__nv_bfloat16>(x),
                                            typed_ptr<__nv_bfloat16>(w),
                                            typed_ptr<__nv_bfloat16>(b),
                                            reinterpret_cast<uint8_t*>(packed),
                                            reinterpret_cast<uint8_t*>(sf), rows,
                                            cols, eps, to_stream(stream));
    }, py::arg("x"), py::arg("ln_weight"), py::arg("ln_bias"), py::arg("packed"),
       py::arg("scale_factors"), py::arg("rows"), py::arg("cols"),
       py::arg("eps") = 1e-5f, py::arg("stream") = 0);
    m.def("xvla_ln_bf16",
        [](uintptr_t x, uintptr_t out, uintptr_t w, uintptr_t b, int64_t rows,
           int64_t cols, double eps, uintptr_t stream) {
            flash_rt::xvla::ln_bf16((const __nv_bfloat16*)to_ptr(x),
                                    (__nv_bfloat16*)to_ptr(out),
                                    (const __nv_bfloat16*)to_ptr(w),
                                    (const __nv_bfloat16*)to_ptr(b),
                                    (int)rows, (int)cols, (float)eps,
                                    to_stream(stream));
        },
        py::arg("x"), py::arg("out"), py::arg("w"), py::arg("b"),
        py::arg("rows"), py::arg("cols"), py::arg("eps"), py::arg("stream") = 0);
    m.def("xvla_ln_quant_bf16",
          [](uintptr_t x, uintptr_t w, uintptr_t b, uintptr_t packed,
             uintptr_t sf, int rows, int cols, float eps, uintptr_t stream) {
        flash_rt::xvla::ln_quant_bf16(typed_ptr<__nv_bfloat16>(x),
                                      typed_ptr<__nv_bfloat16>(w),
                                      typed_ptr<__nv_bfloat16>(b),
                                      reinterpret_cast<uint8_t*>(packed),
                                      reinterpret_cast<uint8_t*>(sf), rows, cols,
                                      eps, to_stream(stream));
    }, py::arg("x"), py::arg("ln_weight"), py::arg("ln_bias"), py::arg("packed"),
       py::arg("scale_factors"), py::arg("rows"), py::arg("cols"),
       py::arg("eps") = 1e-5f, py::arg("stream") = 0);
    py::class_<flash_rt::pdl::Scope>(m, "xvla_pdl_scope")
        .def(py::init<bool>(), py::arg("enabled"))
        .def("__enter__", [](flash_rt::pdl::Scope& scope) -> flash_rt::pdl::Scope& {
            scope.enter(); return scope;
        }, py::return_value_policy::reference_internal)
        .def("__exit__", [](flash_rt::pdl::Scope& scope, py::object, py::object, py::object) {
            scope.leave();
        });

    m.def("xvla_add_ln_quant_bf16",
          [](uintptr_t residual, uintptr_t h, uintptr_t w, uintptr_t b,
             uintptr_t packed, uintptr_t sf, int rows, int cols, float eps,
             uintptr_t stream) {
        flash_rt::xvla::add_ln_quant_bf16(typed_ptr<__nv_bfloat16>(residual),
                                          typed_ptr<__nv_bfloat16>(h),
                                          typed_ptr<__nv_bfloat16>(w),
                                          typed_ptr<__nv_bfloat16>(b),
                                          reinterpret_cast<uint8_t*>(packed),
                                          reinterpret_cast<uint8_t*>(sf), rows, cols,
                                          eps, to_stream(stream));
    }, py::arg("residual"), py::arg("h"), py::arg("ln_weight"), py::arg("ln_bias"),
       py::arg("packed"), py::arg("scale_factors"), py::arg("rows"),
       py::arg("cols"), py::arg("eps") = 1e-5f, py::arg("stream") = 0);
    m.def("xvla_add_ln_quant_norm_bf16",
          [](uintptr_t residual, uintptr_t h, uintptr_t norm_out, uintptr_t w,
             uintptr_t b, uintptr_t packed, uintptr_t sf, int rows, int cols,
             float eps, uintptr_t stream) {
        flash_rt::xvla::add_ln_quant_norm_bf16(
            typed_ptr<__nv_bfloat16>(residual), typed_ptr<__nv_bfloat16>(h),
            typed_ptr<__nv_bfloat16>(norm_out), typed_ptr<__nv_bfloat16>(w),
            typed_ptr<__nv_bfloat16>(b), reinterpret_cast<uint8_t*>(packed),
            reinterpret_cast<uint8_t*>(sf), rows, cols, eps, to_stream(stream));
    }, py::arg("residual"), py::arg("h"), py::arg("norm_out"), py::arg("ln_weight"),
       py::arg("ln_bias"), py::arg("packed"), py::arg("scale_factors"),
       py::arg("rows"), py::arg("cols"), py::arg("eps") = 1e-5f,
       py::arg("stream") = 0);

    // ── X-VLA / Florence-2 DaViT vision tower ──
    // ── X-VLA / Florence-2 DaViT vision tower (bf16 + fp16) ──
    m.def("xvla_vision_ln_f16_bf16",
          [](uintptr_t x, uintptr_t w, uintptr_t b, uintptr_t out, int rows,
             int dim, double eps, uintptr_t stream) {
        flash_rt::xvla::vision_ln_f16_bf16(
            typed_ptr<__half>(x), typed_ptr<__half>(w), typed_ptr<__half>(b),
            typed_ptr<__nv_bfloat16>(out), rows, dim, static_cast<float>(eps),
            to_stream(stream));
    }, py::arg("x"), py::arg("w"), py::arg("b"), py::arg("out"), py::arg("rows"),
       py::arg("dim"), py::arg("eps"), py::arg("stream") = 0);
    m.def("xvla_vision_resize", [](uintptr_t src, uintptr_t dst, int n, int cin,
                                   int hin, int win_, int hout, int wout, bool h,
                                   uintptr_t stream) {
        flash_rt::xvla::vision_resize_bilinear_f32(to_ptr(dst), typed_ptr<float>(src),
                                                   n, cin, hin, win_, hout, wout, h,
                                                   to_stream(stream));
    }, py::arg("src"), py::arg("dst"), py::arg("n"), py::arg("cin"), py::arg("hin"),
       py::arg("win"), py::arg("hout"), py::arg("wout"), py::arg("half"),
       py::arg("stream") = 0);
    m.def("xvla_vision_im2col", [](uintptr_t x, uintptr_t col, int H, int W, int cin,
                                   int k, int stride, int pad, int out_h, int out_w,
                                   int batch, bool h, uintptr_t stream) {
        flash_rt::xvla::vision_im2col(to_ptr(col), to_ptr(x), H, W, cin, k, stride,
                                      pad, out_h, out_w, batch, h, to_stream(stream));
    }, py::arg("x"), py::arg("col"), py::arg("H"), py::arg("W"), py::arg("cin"),
       py::arg("k"), py::arg("stride"), py::arg("pad"), py::arg("out_h"),
       py::arg("out_w"), py::arg("batch"), py::arg("half"),
       py::arg("stream") = 0);
    m.def("xvla_vision_add_bias", [](uintptr_t x, uintptr_t bias, int rows, int cols,
                                     bool h, uintptr_t stream) {
        flash_rt::xvla::vision_add_bias(to_ptr(x), to_ptr(bias), rows, cols, h,
                                        to_stream(stream));
    }, py::arg("x"), py::arg("bias"), py::arg("rows"), py::arg("cols"),
       py::arg("half"), py::arg("stream") = 0);
    m.def("xvla_vision_dwconv3x3_res", [](uintptr_t x, uintptr_t w, uintptr_t bias,
                                          uintptr_t out, int H, int W, int C,
                                          int batch, bool h, uintptr_t stream) {
        flash_rt::xvla::vision_dwconv3x3_res(to_ptr(out), to_ptr(x), to_ptr(w),
                                             to_ptr(bias), H, W, C, batch, h,
                                             to_stream(stream));
    }, py::arg("x"), py::arg("w"), py::arg("bias"), py::arg("out"), py::arg("H"),
       py::arg("W"), py::arg("C"), py::arg("batch"), py::arg("half"),
       py::arg("stream") = 0);
    m.def("xvla_vision_window_attn", [](uintptr_t qkv, uintptr_t out, int nw, int ws,
                                        int C, int heads, bool h, uintptr_t stream) {
        flash_rt::xvla::vision_window_attn(to_ptr(out), to_ptr(qkv), nw, ws, C, heads,
                                           h, to_stream(stream));
    }, py::arg("qkv"), py::arg("out"), py::arg("nw"), py::arg("ws"), py::arg("C"),
       py::arg("heads"), py::arg("half"), py::arg("stream") = 0);
    m.def("xvla_vision_window_qkv_pad",
          [](uintptr_t qkv, uintptr_t bias, uintptr_t q, uintptr_t k, uintptr_t v,
             int H, int W, int ws, int C, int heads, int nwin, int batch, bool h,
             uintptr_t stream) {
        flash_rt::xvla::vision_window_qkv_pad(to_ptr(q), to_ptr(k), to_ptr(v),
                                              to_ptr(qkv), to_ptr(bias), H, W, ws,
                                              C, heads, nwin, batch, h,
                                              to_stream(stream));
    }, py::arg("qkv"), py::arg("bias"), py::arg("q"), py::arg("k"), py::arg("v"),
       py::arg("H"), py::arg("W"), py::arg("ws"), py::arg("C"), py::arg("heads"),
       py::arg("nwin"), py::arg("batch"), py::arg("half"), py::arg("stream") = 0);
    m.def("xvla_vision_window_qkv_pad_fill",
          [](uintptr_t q, uintptr_t k, uintptr_t v, uintptr_t bias, int nw,
             int ws, int C, int heads, bool h, uintptr_t stream) {
        flash_rt::xvla::vision_window_qkv_pad_fill(to_ptr(q), to_ptr(k), to_ptr(v),
                                                   to_ptr(bias), nw, ws, C, heads,
                                                   h, to_stream(stream));
    }, py::arg("q"), py::arg("k"), py::arg("v"), py::arg("bias"), py::arg("nw"),
       py::arg("ws"), py::arg("C"), py::arg("heads"), py::arg("half"),
       py::arg("stream") = 0);
    m.def("xvla_vision_window_out_unpad_to_nvfp4",
        [](uintptr_t packed, uintptr_t sf, uintptr_t o, int H, int W, int ws,
           int C, int heads, int batch, bool half, uintptr_t stream) {
            flash_rt::xvla::vision_window_out_unpad_to_nvfp4(
                to_ptr(packed), to_ptr(sf), to_ptr(o), H, W, ws, C, heads, batch,
                half, to_stream(stream));
        },
        py::arg("packed"), py::arg("scale_factors"), py::arg("o"),
        py::arg("H"), py::arg("W"), py::arg("window"), py::arg("C"),
        py::arg("heads"), py::arg("batch"), py::arg("half"),
        py::arg("stream") = 0);
    m.def("xvla_vision_channel_attn", [](uintptr_t qkv, uintptr_t out, uintptr_t ws_f,
                                         int N, int C, int groups, int batch, bool h,
                                         uintptr_t stream) {
        flash_rt::xvla::vision_channel_attn(to_ptr(out), to_ptr(qkv),
                                            typed_ptr<float>(ws_f), N, C, groups,
                                            batch, h, to_stream(stream));
    }, py::arg("qkv"), py::arg("out"), py::arg("attn_ws"), py::arg("N"), py::arg("C"),
       py::arg("groups"), py::arg("batch"), py::arg("half"), py::arg("stream") = 0);
    m.def("xvla_vision_gelu_erf_to_nvfp4",
        [](uintptr_t x, uintptr_t packed, uintptr_t sf, int rows, int cols,
           uintptr_t stream) {
            flash_rt::xvla::vision_gelu_erf_to_nvfp4(
                to_ptr(x), to_ptr(packed), to_ptr(sf), rows, cols,
                to_stream(stream));
        },
        py::arg("x"), py::arg("packed"), py::arg("scale_factors"),
        py::arg("rows"), py::arg("cols"), py::arg("stream") = 0);
    m.def("xvla_vision_projector_pack",
          [](uintptr_t feat, uintptr_t pos, uintptr_t temporal, uintptr_t out,
             int rows, int dim, bool h, uintptr_t stream) {
        flash_rt::xvla::vision_projector_pack(to_ptr(out), to_ptr(feat), to_ptr(pos),
                                              to_ptr(temporal), rows, dim, h,
                                              to_stream(stream));
    }, py::arg("feat"), py::arg("pos"), py::arg("temporal"), py::arg("out"),
       py::arg("rows"), py::arg("dim"), py::arg("half"), py::arg("stream") = 0);

    // Additive opt-in entries used by the X-VLA pipeline.  The existing
    // add_bias_bf16 / residual_add / layer_norm / quantize_..._v2 /
    // fp8_per_token_block128_quant_bf16 bindings above are unchanged.
    m.def("add_bias_bf16_pdl",
          [](uintptr_t x, uintptr_t b, int S, int D, uintptr_t stream) {
              add_bias_bf16_pdl(typed_ptr<__nv_bfloat16>(x),
                                typed_ptr<__nv_bfloat16>(b), S, D,
                                to_stream(stream));
          }, py::arg("x"), py::arg("b"), py::arg("S"), py::arg("D"),
             py::arg("stream") = 0);
    m.def("residual_add_pdl",
          [](uintptr_t residual, uintptr_t x, int n, uintptr_t stream) {
              residual_add_pdl(typed_ptr<__nv_bfloat16>(residual),
                               typed_ptr<__nv_bfloat16>(x), n,
                               to_stream(stream));
          }, py::arg("residual"), py::arg("x"), py::arg("n"),
             py::arg("stream") = 0);
    m.def("layer_norm_pdl",
          [](uintptr_t x, uintptr_t weight, uintptr_t bias, uintptr_t out,
             int seq_len, int dim, float eps, uintptr_t stream) {
              layer_norm_pdl(typed_ptr<__nv_bfloat16>(x),
                             typed_ptr<__nv_bfloat16>(weight),
                             typed_ptr<__nv_bfloat16>(bias),
                             typed_ptr<__nv_bfloat16>(out), seq_len, dim, eps,
                             to_stream(stream));
          }, py::arg("x"), py::arg("weight"), py::arg("bias"), py::arg("out"),
             py::arg("seq_len"), py::arg("dim"), py::arg("eps") = 1e-5f,
             py::arg("stream") = 0);
    m.def("quantize_bf16_to_nvfp4_swizzled_v3",
          [](uintptr_t input, uintptr_t fp4_data, uintptr_t scale_factors,
             int rows, int cols, uintptr_t stream) {
              quantize_bf16_to_nvfp4_swizzled_v3(
                  typed_ptr<__nv_bfloat16>(input),
                  reinterpret_cast<uint8_t*>(fp4_data),
                  reinterpret_cast<uint8_t*>(scale_factors), rows, cols,
                  to_stream(stream));
          }, py::arg("input"), py::arg("fp4_data"), py::arg("scale_factors"),
             py::arg("rows"), py::arg("cols"), py::arg("stream") = 0);
    m.def("fp8_per_token_block128_quant_bf16_v2",
          [](uintptr_t input, uintptr_t output_fp8, uintptr_t output_scale,
             int M, int K, uintptr_t stream) {
              flash_rt::quantize::fp8_per_token_block128_quant_bf16_v2(
                  to_ptr(input), to_ptr(output_fp8),
                  typed_ptr<float>(output_scale), M, K, to_stream(stream));
          }, py::arg("input"), py::arg("output_fp8"), py::arg("output_scale"),
             py::arg("M"), py::arg("K"), py::arg("stream") = 0);
#endif  // ENABLE_CUTLASS_SM120_NVFP4_W4A16 + FLASHRT_BUILD_XVLA

#ifdef FLASHRT_HAVE_GROOT_N17_FUSED
    bind_fused_kernels<flash_rt::fused::groot_n17::Model>(m, "groot_n17_fused_kernels", "groot_n17_fused_kernel_handle");
#endif
#ifdef FLASHRT_HAVE_PI05_FUSED_NVFP4
    bind_fused_kernels<flash_rt::fused::pi05::Model>(m, "pi05_fused_nvfp4_kernels", "pi05_fused_nvfp4_kernel_handle");
#endif
#ifdef FLASHRT_HAVE_PI05_THOR_LITE
    bind_fused_kernels<flash_rt::fused::pi05::Model>(m, "pi05_thor_lite_kernels", "pi05_thor_lite_kernel_handle");
#endif
#ifdef FLASHRT_HAVE_FUSED_PIPELINE
    using flash_rt::GraphHostCall;
    py::class_<GraphHostCall>(m, "GraphHostCall",
        "Calls of a CUDA graph from host memory to host memory (csrc/runtime/graph_host_call.h).")
        .def(py::init([](const std::vector<std::pair<std::size_t, bool>>& inputs, std::size_t outputs, bool bf16_outputs) {
            std::vector<GraphHostCall::Input> all;
            for (const auto& [bytes, bf16] : inputs) all.push_back({bytes, bf16});
            return std::make_unique<GraphHostCall>(std::move(all), outputs, bf16_outputs);
        }), py::arg("inputs"), py::arg("outputs"), py::arg("bf16_outputs") = true,
            "Page-locked memory for inputs of (bytes, whether they are BF16 values), one behind the other, and an output of "
            "so many values, BF16 or fp32.")
        .def("input_address", &GraphHostCall::input_address, py::arg("index"))
        .def_property_readonly("output_address", &GraphHostCall::output_address)
        .def_property_readonly("done_address", &GraphHostCall::done_address)
        .def("call", [](GraphHostCall& self, uintptr_t graph, uintptr_t stream, py::tuple inputs, py::handle output) {
            struct View {                                     // contiguous, or the buffer protocol raises
                Py_buffer b{};
                View(py::handle from, int flags) {
                    if (PyObject_GetBuffer(from.ptr(), &b, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | flags)) throw py::error_already_set();
                }
                View(const View&) = delete;
                ~View() { PyBuffer_Release(&b); }
                bool fp32() const { return std::strcmp(b.format, "f") == 0; }
            };
            if (inputs.size() != self.inputs().size())
                throw py::value_error("expected " + std::to_string(self.inputs().size()) + " inputs");
            std::vector<std::unique_ptr<View>> views;
            std::vector<GraphHostCall::Source> sources;
            for (std::size_t i = 0; i < inputs.size(); ++i) {
                views.push_back(std::make_unique<View>(inputs[i], 0));
                const View& v = *views.back();
                const std::size_t bytes = v.b.len, size = self.inputs()[i].bytes;
                const bool converts = self.inputs()[i].bf16 && v.fp32();
                if (converts ? bytes > 2 * size : bytes != size || v.fp32())
                    throw py::value_error("input " + std::to_string(i) + ": expected " + std::to_string(size) + " bytes"
                                          + (self.inputs()[i].bf16 ? ", or up to " + std::to_string(size / 2) + " fp32 values" : ""));
                sources.push_back({v.b.buf, bytes, converts});
            }
            const View out(output, PyBUF_WRITABLE);
            if (!out.fp32() || static_cast<std::size_t>(out.b.len) != self.outputs() * 4)
                throw py::value_error("expected an output of " + std::to_string(self.outputs()) + " fp32 values");
            py::gil_scoped_release release;
            return self.call(reinterpret_cast<cudaGraphExec_t>(graph), to_stream(stream), sources,
                             static_cast<float*>(out.b.buf));
        }, py::arg("graph"), py::arg("stream"), py::arg("inputs"), py::arg("output"),
           "Copies the inputs (buffers: the bytes themselves, or fp32 values for a BF16 input, filled up with 0), launches "
           "the graph, waits for its word and returns it, with the answer in ``output`` (fp32).")
        .def("stay_awake", &GraphHostCall::stay_awake, py::call_guard<py::gil_scoped_release>(),
             "Until sleep(), a thread of the lowest priority keeps the core of the thread that makes the calls busy.")
        .def("sleep", &GraphHostCall::sleep, py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("awake", &GraphHostCall::awake);
#endif

#ifdef FLASHRT_HAVE_FUSED_SM89
    m.def("fused_sm89_kernels", [] {
        py::dict kernels;
        for (auto* k = flash_rt::fused_sm89::KernelEntry::first; k; k = k->next)
            kernels[k->name] = py::make_tuple(k->parameters, k->threads);
        return kernels;
    }, "{name: (parameter list, threads per block)} of the fused GR00T N1.7 and Pi0.5 kernels for SM89.");
    m.def("fused_sm89_kernel_handle", [](const std::string& name) {
        for (auto* k = flash_rt::fused_sm89::KernelEntry::first; k; k = k->next)
            if (name == k->name) {
                cudaKernel_t kernel = nullptr;
                const cudaError_t status = cudaGetKernel(&kernel, k->stub);
                if (status != cudaSuccess)
                    throw std::runtime_error("cudaGetKernel(" + name + "): " + cudaGetErrorString(status));
                return reinterpret_cast<uintptr_t>(kernel);
            }
        throw py::key_error(name);
    }, py::arg("name"), "The CUkernel of a fused kernel for SM89, as an integer.");
#endif
}
