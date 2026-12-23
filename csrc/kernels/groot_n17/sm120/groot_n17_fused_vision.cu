// GR00T N1.7's vision tower (512 patches of two views, 1024 wide, 16 heads, FFN 4096) and its mergers.
#include "groot_n17_fused_int8_attention.cuh"
#include "groot_n17_fused_int8_layers.cuh"

namespace flash_rt {
namespace groot_n17_fused {
namespace vision {

constexpr int PATCHES = 512, WIDTH = 1024, HEAD = 64, FFN = 4096, MERGED = 4 * WIDTH, TOKENS = PATCHES / 4;

struct PatchEmbed : Int8Defaults {                            // K: a patch's 768 numbers twice, for two bytes of a weight
    static constexpr int M = PATCHES, N = WIDTH, K = 1536, TILE_M = 64, TILE_N = 64, WARPS_M = 4, WARPS_N = 1, STAGES = 4,
                         OUT_BYTES = 3, BOXES = 1;
};
struct QkvFirst : Int8Defaults {
    static constexpr int M = PATCHES, N = 3 * WIDTH, K = WIDTH, TILE_M = 128, TILE_N = 80, WARPS_M = 4, WARPS_N = 2, STAGES = 3;
    static constexpr bool COUNTS_ROWS = true;
};
struct Qkv : QkvFirst { static constexpr int WAIT_ROWS = 64, WAIT_BLOCKS = 16; };
struct AttentionOutput : Int8Defaults {
    static constexpr int M = PATCHES, N = WIDTH, K = WIDTH, TILE_M = 64, TILE_N = 64, WARPS_M = 4, WARPS_N = 1, STAGES = 4,
                         OUT_BYTES = 3, BOXES = 1, WAIT_ROWS = 64, WAIT_BLOCKS = 16;
    static constexpr bool COUNTS_ROWS = true;
};
struct FfnUp : Int8Defaults {
    static constexpr int M = PATCHES, N = FFN, K = WIDTH, TILE_M = 128, TILE_N = 128, WARPS_M = 8, WARPS_N = 2, STAGE = 64,
                         STAGES = 4, OUT_BYTES = 1, WAIT_ROWS = 64, WAIT_BLOCKS = 16;
    static constexpr bool COUNTS_ROWS = true;
};
struct FfnDown : Int8Defaults {
    static constexpr int M = PATCHES, N = WIDTH, K = FFN, TILE_M = 64, TILE_N = 128, WARPS_M = 4, WARPS_N = 2, STAGES = 3,
                         PARTS = 2, OUT_BYTES = 3, BOXES = 1, WAIT_ROWS = 128, WAIT_BLOCKS = 32;
    static constexpr bool COUNTS_ROWS = true;
};
struct TapFc1 : Int8Defaults {
    static constexpr int M = TOKENS, N = MERGED, K = MERGED, TILE_M = 128, TILE_N = 128, WARPS_M = 2, WARPS_N = 4, STAGES = 2,
                         OUT_BYTES = 1;
};
struct TapFc2 : Int8Defaults {
    static constexpr int M = TOKENS, N = 2048, K = MERGED, TILE_M = 128, TILE_N = 64, WARPS_M = 2, WARPS_N = 2, STAGES = 3;
};
struct MergerFc1 : TapFc1 { static constexpr int TILE_M = 64, TILE_N = 64, STAGES = 3; };
struct MergerFc2 : TapFc2 { static constexpr int TILE_M = 64, TILE_N = 32, STAGES = 4; };

// Patches (pixel - 128, exact) x 16-bit weights as two INT8 halves + bias + position = the residual, the first layer's
// operand and row sums.
FUSED_KERNEL(vit_patch_embed, Int8Product<PatchEmbed>::THREADS,
             TENSOR input, TENSOR input_scale, TENSOR weight, TENSOR position, const float* weight_scale, const float* bias,
             const float* next_norm_weight, TENSOR residual, char* clear_end_stats, TENSOR output, char* clear_stats,
             float* output_scale, char* output_stats) {
    add_to_residual<PatchEmbed>(input, input_scale, weight, nullptr, weight_scale, bias,
                                {&residual, &position, nullptr, next_norm_weight, &output, output_scale, output_stats,
                                 clear_stats, clear_end_stats, nullptr, nullptr}, nullptr);
}
// Behind the patch embedding: starts when that launch has finished, not by rows.
FUSED_KERNEL(vit_qkv_first, Int8Product<QkvFirst>::THREADS,
             TENSOR input, TENSOR input_scale, TENSOR weight, const float* weight_scale, const float* norm_c1,
             const float* norm_c2, TENSOR output, const char* input_stats, float eps, const float2* rope, char* rows_ready_out) {
    norm_qkv<QkvFirst, HEAD>(input, input_scale, weight, nullptr, weight_scale, norm_c1, norm_c2, output, input_stats, eps,
                             rope, rows_ready_out);
}
FUSED_KERNEL(vit_qkv, Int8Product<Qkv>::THREADS,
             TENSOR input, TENSOR input_scale, TENSOR weight, const char* rows_ready_in, const float* weight_scale,
             const float* norm_c1, const float* norm_c2, TENSOR output, const char* input_stats, float eps, const float2* rope,
             char* rows_ready_out) {
    norm_qkv<Qkv, HEAD>(input, input_scale, weight, rows_ready_in, weight_scale, norm_c1, norm_c2, output, input_stats, eps,
                        rope, rows_ready_out);
}
FUSED_KERNEL(vit_attention_output, Int8Product<AttentionOutput>::THREADS,
             TENSOR input, TENSOR input_scale, TENSOR weight, TENSOR residual, const char* rows_ready_in,
             const float* weight_scale, const float* bias, const float* next_norm_weight, TENSOR output, char* clear_stats,
             float* output_scale, char* output_stats, char* rows_ready_out) {
    add_to_residual<AttentionOutput>(input, input_scale, weight, rows_ready_in, weight_scale, bias,
                                     {&residual, &residual, nullptr, next_norm_weight, &output, output_scale, output_stats,
                                      clear_stats, nullptr, nullptr, nullptr}, rows_ready_out);
}
FUSED_KERNEL(vit_ffn_up, Int8Product<FfnUp>::THREADS,
             TENSOR input, TENSOR input_scale, TENSOR weight, const char* rows_ready_in, const float* weight_scale,
             const float* norm_c1, const float* norm_c2, TENSOR output, const char* input_stats, float eps, float* output_scale,
             char* rows_ready_out) {
    norm_ffn_up<FfnUp>(input, input_scale, weight, rows_ready_in, weight_scale, norm_c1, norm_c2, output, input_stats, eps,
                       output_scale, rows_ready_out);
}
FUSED_KERNEL(vit_ffn_down, Int8Product<FfnDown>::THREADS,
             TENSOR input, TENSOR input_scale, TENSOR weight, TENSOR residual, const char* rows_ready_in, char* partials,
             uint32_t* partial_flags, const float* weight_scale, const float* bias, const float* next_norm_weight,
             TENSOR output, char* clear_stats, float* output_scale, char* output_stats, char* rows_ready_out) {
    add_to_residual<FfnDown>(input, input_scale, weight, rows_ready_in, weight_scale, bias,
                             {&residual, &residual, nullptr, next_norm_weight, &output, output_scale, output_stats,
                              clear_stats, nullptr, partials, partial_flags}, rows_ready_out);
}

// ── Mergers: 2 x 2 patches become a row of 4096 -> a row of the language model ──
// Their LayerNorm: over the merged row (WHOLE; the sums are its patches' together), or patch by patch.
template <bool WHOLE>
FUSED_FN void merger_operand(const char* input_stats, float eps, const char* residual, const float* norm_weight,
                             const float* norm_bias, float* output_scale, int8_t* output) {
    let_successor_start();
    RowPiece at(MERGED / 64);
    const uint32_t patch = at.block / (WIDTH / 64), column = (at.block % (WIDTH / 64) << 6) + (at.quad << 2);
    const uint32_t row = at.row * 4 + patch, constant = WHOLE ? at.column() : column;
    float w[4][4], t[4][4], x[16];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        load_constants(w[e], norm_weight, constant + 16 * e);
        load_constants(t[e], norm_bias, constant + 16 * e);
    }
    FUSED_KEEP_LOADS_ABOVE();
    wait_for_predecessor();
    float2 moments = row_moments(input_stats, WHOLE ? at.row * 4 : row, WHOLE ? MERGED : WIDTH);
#pragma unroll
    for (int e = 1; e < (WHOLE ? 4 : 1); ++e) {
        const float2 more = row_moments(input_stats, at.row * 4 + e, MERGED);
        moments = {moments.x + more.x, moments.y + more.y};
    }
    const RowNorm norm = row_norm(moments, eps);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        float r[4];
        load_fp16(r, residual, (static_cast<uint64_t>(row) * WIDTH + column) * 2 + 32 * e);
#pragma unroll
        for (int i = 0; i < 4; ++i) x[4 * e + i] = fmaf(fmaf(r[i], norm.scale, -norm.mean), w[e][i], t[e][i]);
    }
    store_operand(at, x, output, output_scale, MERGED, TOKENS);
}

FUSED_KERNEL(tap_norm, 1024,
             const char* input_stats, float eps, const char* residual, const float* norm_weight, const float* norm_bias,
             float* output_scale, int8_t* output) {
    merger_operand<true>(input_stats, eps, residual, norm_weight, norm_bias, output_scale, output);
}
FUSED_KERNEL(merger_norm, 256,
             const char* input_stats, float eps, const char* residual, const float* norm_weight, const float* norm_bias,
             float* output_scale, int8_t* output) {
    merger_operand<false>(input_stats, eps, residual, norm_weight, norm_bias, output_scale, output);
}
FUSED_KERNEL(tap_fc1, Int8Product<TapFc1>::THREADS,
             TENSOR input, TENSOR input_scale, TENSOR weight, const float* weight_scale, const float* bias, TENSOR output,
             float* output_scale) {
    project_gelu<TapFc1>(input, input_scale, weight, weight_scale, bias, output, output_scale);
}
FUSED_KERNEL(merger_fc1, Int8Product<MergerFc1>::THREADS,
             TENSOR input, TENSOR input_scale, TENSOR weight, const float* weight_scale, const float* bias, TENSOR output,
             float* output_scale) {
    project_gelu<MergerFc1>(input, input_scale, weight, weight_scale, bias, output, output_scale);
}
FUSED_KERNEL(tap_fc2, Int8Product<TapFc2>::THREADS,
             TENSOR input, TENSOR input_scale, TENSOR weight, const float* weight_scale, const float* bias, TENSOR output,
             uint32_t row0, uint32_t row1) {
    project_rows<TapFc2>(input, input_scale, weight, weight_scale, bias, output, row0, row1);
}
FUSED_KERNEL(merger_fc2, Int8Product<MergerFc2>::THREADS,
             TENSOR input, TENSOR input_scale, TENSOR weight, const float* weight_scale, const float* bias, TENSOR output,
             uint32_t row0, uint32_t row1) {
    project_rows<MergerFc2>(input, input_scale, weight, weight_scale, bias, output, row0, row1);
}

// Self-attention of a view's 256 patches. Block: one head, 64 query rows of a view. The keys and values stay as they are
// stored (rows `stride` values apart); starts by counted rows and counts its own.
FUSED_KERNEL(vit_attention, 128,
             const char* rows_ready_in, uint32_t stride, float query_scale, const char* query, const char* key,
             const char* value, TENSOR output, uint32_t rows, float* output_scale, char* rows_ready_out) {
    constexpr int KEYS = 256, ROWS = 64, CHUNK = 64, THREADS = 128, PIECES = HEAD / 8;
    constexpr int VALUES_AT = KEYS * SpacedRows::STRIDE, OUTPUT_AT = 2 * VALUES_AT;
    let_successor_start();
    const uint32_t tid = threadIdx.x, shared = shared_address(stages), view = blockIdx.z * KEYS, head = blockIdx.y;
    const uint32_t first_row = view + blockIdx.x * ROWS;
    const auto row_at = [&](const char* tensor, uint32_t row) {
        return tensor + (static_cast<uint64_t>(row) * stride + head * HEAD) * 2;
    };
    FUSED_KEEP_LOADS_ABOVE();
    if (tid < 32) await_rows(rows_ready_in, blockIdx.z * 2, 2, 39);             // the whole view's: keys
    block_barrier();
    RunningAttention<CHUNK, SpacedRows> attention;
#pragma unroll
    for (int d = 0; d < HEAD / 8; ++d)
        FUSED_FOR_HALVES(h) {
            const float2 q = from_bf16(load<uint32_t>(row_at(query, first_row + attention.row(h)), (tid & 3) * 4 + 16 * d));
            attention.query[d / 2][2 * (d % 2) + h] = to_bf16(q.x * query_scale, q.y * query_scale);
        }
#pragma unroll
    for (int which = 0; which < 2; ++which)
#pragma unroll
        for (int i = 0; i < KEYS * PIECES / THREADS; ++i) {
            const uint32_t row = (tid + i * THREADS) / PIECES, piece = tid % PIECES;
            copy16_in(shared + which * VALUES_AT + SpacedRows::at(row, piece),
                      row_at(which ? value : key, view + row) + 16 * piece);
        }
    copies16_in_end();
    copies16_in_wait(0);
    block_barrier();
#pragma unroll
    for (int i = 0; i < KEYS; i += CHUNK)
        attention.take(shared + i * SpacedRows::STRIDE, shared + VALUES_AT + i * SpacedRows::STRIDE,
                       [](int, uint32_t, float s) { return s; });
    attention.put(shared + OUTPUT_AT, output_scale + static_cast<uint64_t>(head) * rows, first_row);
    shared_to_copy_fence();
    block_barrier();
    if (tid == 0) {
        copy_box_out(output, head * HEAD, first_row, shared + OUTPUT_AT);
        copies_out_wait();
        count_rows(rows_ready_out, blockIdx.z * (KEYS / ROWS) + blockIdx.x);
    }
    wait_for_predecessor();
}

}  // namespace vision
}  // namespace groot_n17_fused
}  // namespace flash_rt
