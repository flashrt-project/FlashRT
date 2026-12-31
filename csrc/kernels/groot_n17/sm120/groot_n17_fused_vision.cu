// GR00T N1.7's vision tower (512 patches of two views, 1024 wide, 16 heads, FFN 4096) and its mergers.
#include "groot_n17_fused_int8_attention.cuh"
#include "groot_n17_fused_int8_layers.cuh"

namespace flash_rt {
namespace fused {
namespace groot_n17 {
namespace vision {

constexpr int PATCHES = 512, WIDTH = 1024, HEAD = 64, FFN = 4096, MERGED = 4 * WIDTH, TOKENS = PATCHES / 4;

struct PatchEmbed : Int8Defaults {                            // K: a patch's 768 numbers twice, for two bytes of a weight
    static constexpr int M = PATCHES, N = WIDTH, K = 1536, TILE_M = 64, TILE_N = 64, WARPS_M = 4, WARPS_N = 1, STAGES = 4,
                         OUT_BYTES = 3, BOXES = 1;
};
// The tower's launches start by tiles: every block says when its tile is written, and a block of the next launch sends for a
// step of K as soon as the tiles in it are.
struct QkvFirst : Int8Defaults {
    static constexpr int M = PATCHES, N = 3 * WIDTH, K = WIDTH, TILE_M = 64, TILE_N = 128, WARPS_M = 4, WARPS_N = 2, STAGES = 3;
    static constexpr bool SETS_WORDS = true;
};
struct FfnDown : Int8Defaults {
    static constexpr int M = PATCHES, N = WIDTH, K = FFN, TILE_M = 64, TILE_N = 128, WARPS_M = 4, WARPS_N = 2, STAGES = 3,
                         PARTS = 2, OUT_BYTES = 3, BOXES = 1, FROM_M = 64, FROM_N = 192;
    static constexpr bool SETS_WORDS = true;
};
struct Qkv : QkvFirst {
    static constexpr int FROM_M = FfnDown::TILE_M / FfnDown::PARTS, FROM_N = FfnDown::TILE_N;
    static constexpr bool NORMS_ROWS = true;
};
constexpr int ATTENTION_ROWS = 64;                            // queries a block of vit_attention
struct AttentionOutput : Int8Defaults {
    static constexpr int M = PATCHES, N = WIDTH, K = WIDTH, TILE_M = 64, TILE_N = 64, WARPS_M = 4, WARPS_N = 1, STAGES = 4,
                         OUT_BYTES = 3, BOXES = 1, FROM_M = ATTENTION_ROWS, FROM_N = HEAD;
    static constexpr bool SETS_WORDS = true, AHEAD = true;
};
struct FfnUp : Int8Defaults {
    static constexpr int M = PATCHES, N = FFN, K = WIDTH, TILE_M = 64, TILE_N = 192, WARPS_M = 4, WARPS_N = 3, STAGE = 64,
                         STAGES = 4, OUT_BYTES = 1, FROM_M = AttentionOutput::TILE_M, FROM_N = AttentionOutput::TILE_N;
    static constexpr bool SETS_WORDS = true, NORMS_ROWS = true;
};
static_assert(FfnDown::FROM_M == FfnUp::TILE_M && FfnDown::FROM_N == FfnUp::TILE_N, "the tiles in front of the FFN's end");
struct TapFc1 : Int8Defaults {
    static constexpr int M = TOKENS, N = MERGED, K = MERGED, TILE_M = 128, TILE_N = 128, WARPS_M = 8, WARPS_N = 2, STAGES = 2,
                         OUT_BYTES = 1;
};
struct TapFc2 : Int8Defaults {
    static constexpr int M = TOKENS, N = 2048, K = MERGED, TILE_M = 128, TILE_N = 64, WARPS_M = 8, WARPS_N = 1, STAGES = 3;
    static constexpr bool AHEAD = true;
};
struct MergerFc1 : TapFc1 { static constexpr int WARPS_M = 2, WARPS_N = 4, TILE_M = 64, TILE_N = 64, STAGES = 3; };
struct MergerFc2 : TapFc2 {
    static constexpr int WARPS_M = 2, WARPS_N = 2, TILE_M = 64, TILE_N = 32, STAGES = 4;
    static constexpr bool AHEAD = false;
};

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
// Behind the patch embedding: waits for that whole launch.
FUSED_KERNEL(vit_qkv_first, Int8Product<QkvFirst>::THREADS,
             TENSOR input, TENSOR input_scale, TENSOR weight, const float* weight_scale, const float* norm_c1,
             const float* norm_c2, TENSOR output, TENSOR values, float* output_scale, const char* input_stats, float eps,
             const float2* rope, char* tiles_ready_out) {
    norm_qkv_int8<QkvFirst, HEAD>(input, input_scale, weight, nullptr, weight_scale, norm_c1, norm_c2, output, values,
                                  output_scale, input_stats, eps, rope, tiles_ready_out);
}
FUSED_KERNEL(vit_qkv, Int8Product<Qkv>::THREADS,
             TENSOR input, TENSOR input_scale, TENSOR weight, const char* tiles_ready_in, const float* weight_scale,
             const float* norm_c1, const float* norm_c2, TENSOR output, TENSOR values, float* output_scale,
             const char* input_stats, float eps, const float2* rope, char* tiles_ready_out) {
    norm_qkv_int8<Qkv, HEAD>(input, input_scale, weight, tiles_ready_in, weight_scale, norm_c1, norm_c2, output, values,
                             output_scale, input_stats, eps, rope, tiles_ready_out);
}
FUSED_KERNEL(vit_attention_output, Int8Product<AttentionOutput>::THREADS,
             TENSOR input, TENSOR input_scale, TENSOR weight, TENSOR residual, const char* tiles_ready_in,
             const float* weight_scale, const float* bias, const float* next_norm_weight, TENSOR output, char* clear_stats,
             float* output_scale, char* output_stats, char* tiles_ready_out) {
    add_to_residual<AttentionOutput>(input, input_scale, weight, tiles_ready_in, weight_scale, bias,
                                     {&residual, &residual, nullptr, next_norm_weight, &output, output_scale, output_stats,
                                      clear_stats, nullptr, nullptr, nullptr}, tiles_ready_out);
}
FUSED_KERNEL(vit_ffn_up, Int8Product<FfnUp>::THREADS,
             TENSOR input, TENSOR input_scale, TENSOR weight, const char* tiles_ready_in, const float* weight_scale,
             const float* norm_c1, const float* norm_c2, TENSOR output, const char* input_stats, float eps, float* output_scale,
             char* tiles_ready_out) {
    norm_ffn_up<FfnUp>(input, input_scale, weight, tiles_ready_in, weight_scale, norm_c1, norm_c2, output, input_stats, eps,
                       output_scale, tiles_ready_out);
}
FUSED_KERNEL(vit_ffn_down, Int8Product<FfnDown>::THREADS,
             TENSOR input, TENSOR input_scale, TENSOR weight, TENSOR residual, const char* tiles_ready_in, char* partials,
             uint32_t* partial_flags, const float* weight_scale, const float* bias, const float* next_norm_weight,
             TENSOR output, char* clear_stats, float* output_scale, char* output_stats, char* tiles_ready_out) {
    add_to_residual<FfnDown>(input, input_scale, weight, tiles_ready_in, weight_scale, bias,
                             {&residual, &residual, nullptr, next_norm_weight, &output, output_scale, output_stats,
                              clear_stats, nullptr, partials, partial_flags}, tiles_ready_out);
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

// Self-attention of a picture's 256 patches. Block: one head, 64 query rows. Four warps compute; a fifth sends for the queries
// and for 64 keys and values at a time, each as soon as the tiles they lie in are written.
FUSED_KERNEL(vit_attention, 160,
             const char* tiles_ready_in, float query_scale, TENSOR query, TENSOR key, TENSOR value, const float* input_scale,
             TENSOR output, uint32_t rows, float* output_scale, char* tiles_ready_out) {
    constexpr int KEYS = PATCHES / 2, ROWS = ATTENTION_ROWS, CHUNK = RunningAttentionInt8::KEYS, CHUNKS = KEYS / CHUNK;
    constexpr int BOX_BYTES = CHUNK * HEAD, SCALES_BYTES = CHUNK / 16 * 4;
    constexpr int SCALES_AT = 128, CHUNKS_AT = 1024, QUERY_AT = CHUNKS_AT + CHUNKS * 2 * BOX_BYTES,
                  OUTPUT_AT = QUERY_AT + ROWS * HEAD;
    static_assert(CHUNK == QkvFirst::TILE_M && ROWS == QkvFirst::TILE_M, "the queries, and a chunk, are a row of tiles");
    let_successor_start();
    const uint32_t tid = threadIdx.x, lane = tid & 31, shared = shared_address(stages), head = blockIdx.y;
    const uint32_t first_row = blockIdx.x * ROWS;
    const uint32_t query_here = shared, chunk_here = shared + 8;                // copy barriers: the queries', a chunk's each
    // The scales of the queries, and of each chunk's keys and values
    const uint32_t query_scales = shared + SCALES_AT, chunk_scales = query_scales + SCALES_BYTES;
    const bool sends = tid >= 128;
    if (tid == 128) {
#pragma unroll
        for (int i = 0; i <= CHUNKS; ++i) barrier_init(shared + 8 * i, 1);
        barrier_init_fence();
    }
    block_barrier();
    RunningAttentionInt8 attention;
    if (sends) {
        // Waits for the tiles with this head's queries (kind 0), or keys and values (1), of the rows from `row` on.
        const auto await = [&](int kind, uint32_t row) {
            const uint32_t which = kind + (kind ? lane / 2 % 2 : 0);
            const uint32_t word = tile_at(row, (which * WIDTH + head * HEAD + (lane & 1) * (HEAD - 1)) / QkvFirst::TILE_N);
            while (lanes_that(tile_word(tiles_ready_in, word) != 0) != 0xffffffffu) look_again_later();
            warp_barrier();
            copies_see_loads();
        };
        // Their scales: of the queries (kind 0), keys (1), values (2)
        const auto scales = [&](int kind, uint32_t row) {
            return input_scale + (kind * (WIDTH / HEAD) + head) * (PATCHES / 16) + row / 16;
        };
        await(0, first_row);
        if (lane == 0) {
            barrier_expect(query_here, ROWS * HEAD + SCALES_BYTES);
            copy_box_in(shared + QUERY_AT, query, head * HEAD, first_row, query_here);
            copy_in(query_scales, scales(0, first_row), SCALES_BYTES, query_here);
        }
#pragma unroll
        for (int i = 0; i < CHUNKS; ++i) {
            await(1, i * CHUNK);
            if (lane == 0) {
                const uint32_t to = shared + CHUNKS_AT + i * 2 * BOX_BYTES, here = chunk_here + 8 * i;
                const uint32_t scales_to = chunk_scales + i * 2 * SCALES_BYTES;
                barrier_expect(here, 2 * (BOX_BYTES + SCALES_BYTES));
                copy_box_in(to, key, WIDTH + head * HEAD, i * CHUNK, here);
                copy_box_in(to + BOX_BYTES, value, i * CHUNK, head * HEAD, here);
                copy_in(scales_to, scales(1, i * CHUNK), SCALES_BYTES, here);
                copy_in(scales_to + SCALES_BYTES, scales(2, i * CHUNK), SCALES_BYTES, here);
            }
        }
    } else {
        barrier_wait(query_here, 0);
        attention.take_queries(shared + QUERY_AT, query_scales, query_scale);
#pragma unroll
        for (int i = 0; i < CHUNKS; ++i) {
            const uint32_t at = shared + CHUNKS_AT + i * 2 * BOX_BYTES, scales_at = chunk_scales + i * 2 * SCALES_BYTES;
            barrier_wait(chunk_here + 8 * i, 0);
            attention.take(at, at + BOX_BYTES, scales_at, scales_at + SCALES_BYTES);
        }
        attention.put(shared + OUTPUT_AT, output_scale + static_cast<uint64_t>(head) * rows, first_row);
    }
    shared_to_copy_fence();
    block_barrier();
    if (tid == 128) {
        copy_box_out(output, head * HEAD, first_row, shared + OUTPUT_AT);
        copies_out_wait();
        stores_seen();                                        // the copies have only been sent off when the wait returns
        tile_done(tiles_ready_out, tile_at(first_row, head));
    }
    wait_for_predecessor();
}

}  // namespace vision
}  // namespace groot_n17
}  // namespace fused
}  // namespace flash_rt
