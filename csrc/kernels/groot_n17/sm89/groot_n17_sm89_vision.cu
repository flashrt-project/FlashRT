// GR00T N1.7's vision tower (256 patches a picture, 1024 wide, 16 heads, FFN 4096) and its mergers, for sm_89. A layer's launches
// are for one picture and have 64 blocks: the two pictures' chains run side by side, each on half of the multiprocessors.
#include "groot_n17_sm89_attention.cuh"
#include "groot_n17_sm89_int8_layers.cuh"

namespace flash_rt {
namespace groot_n17_fused {
namespace sm89 {
namespace vision {

constexpr int PATCHES = 256, ALL_PATCHES = 512, WIDTH = 1024, HEAD = 64, FFN = 4096, MERGED = 4 * WIDTH, TOKENS = ALL_PATCHES / 4;

// M: of the operand's scales, which are of both pictures
struct PatchEmbed : Int8Defaults {                            // K: a patch's 768 numbers twice, for two bytes of a weight
    static constexpr int M = ALL_PATCHES, N = WIDTH, K = 1536, TILE_M = 64, TILE_N = 64, WARPS_M = 4, WARPS_N = 2, BOXES = 1;
};
struct Qkv : Int8Defaults {
    static constexpr int M = ALL_PATCHES, N = 3 * WIDTH, K = WIDTH, TILE_M = 64, TILE_N = 192, WARPS_M = 4, WARPS_N = 3, STAGE = 64, STAGES = 4;
};
struct AttentionOutput : Int8Defaults {
    static constexpr int M = ALL_PATCHES, N = WIDTH, K = WIDTH, TILE_M = 64, TILE_N = 64, WARPS_M = 4, WARPS_N = 2, BOXES = 1;
};
struct FfnUp : Int8Defaults {
    static constexpr int M = ALL_PATCHES, N = FFN, K = WIDTH, TILE_M = 128, TILE_N = 128, WARPS_M = 4, WARPS_N = 4, STAGE = 64, STAGES = 3;
};
struct FfnDown : Int8Defaults {
    static constexpr int M = ALL_PATCHES, N = WIDTH, K = FFN, TILE_M = 128, TILE_N = 64, WARPS_M = 2, WARPS_N = 4, PARTS = 2, BOXES = 1;
};
struct MergerFc1 : Int8Defaults {
    static constexpr int M = TOKENS, N = MERGED, K = MERGED, TILE_M = 128, TILE_N = 128, WARPS_M = 2, WARPS_N = 4, STAGE = 64, STAGES = 4;
};
struct MergerFc2 : Int8Defaults {
    static constexpr int M = TOKENS, N = 2048, K = MERGED, TILE_M = 128, TILE_N = 64, WARPS_M = 4, WARPS_N = 2;
};

// Patches (pixel - 128, exact) x 16-bit weights as two INT8 halves + bias + position = the residual, the first layer's operand and
// row sums; of both pictures.
FUSED_KERNEL(vit_patch_embed, Int8Product<PatchEmbed>::THREADS, const char* input, const char* input_scale, const char* weight, const char* ahead,
             uint32_t ahead_lines, const char* position, const float* weight_scale, const float* bias, const float* next_norm_weight, char* residual,
             char* clear_end_stats, char* output, char* clear_stats, float* output_scale, char* output_stats) {
    add_to_residual<PatchEmbed>(input, input_scale, {weight, ahead, ahead_lines}, weight_scale, bias,
                                {position, nullptr, residual, ALL_PATCHES, next_norm_weight, {output, output_scale, WIDTH, ALL_PATCHES},
                                 output_stats, clear_stats, clear_end_stats, nullptr, 0});
}
FUSED_KERNEL(vit_qkv, Int8Product<Qkv>::THREADS, const char* input, const char* input_scale, const char* weight, const char* ahead,
             uint32_t ahead_lines, const float* weight_scale, const float* norm_c1, const float* norm_c2, char* output, char* values,
             float* output_scale, const char* input_stats, float eps, const float2* rope) {
    norm_qkv_int8<Qkv, HEAD>(input, input_scale, {weight, ahead, ahead_lines}, weight_scale, norm_c1, norm_c2, output, values, output_scale,
                             ALL_PATCHES, input_stats, eps, rope);
}
FUSED_KERNEL(vit_attention_output, Int8Product<AttentionOutput>::THREADS, const char* input, const char* input_scale, const char* weight,
             const char* ahead, uint32_t ahead_lines, char* residual, const float* weight_scale, const float* bias, const float* next_norm_weight,
             char* output, char* clear_stats, float* output_scale, char* output_stats) {
    add_to_residual<AttentionOutput>(input, input_scale, {weight, ahead, ahead_lines}, weight_scale, bias,
                                     {residual, nullptr, residual, PATCHES, next_norm_weight, {output, output_scale, WIDTH, ALL_PATCHES},
                                      output_stats, clear_stats, nullptr, nullptr, 0});
}
FUSED_KERNEL(vit_ffn_up, Int8Product<FfnUp>::THREADS, const char* input, const char* input_scale, const char* weight, const char* ahead,
             uint32_t ahead_lines, const float* weight_scale, const float* norm_c1, const float* norm_c2, char* output, const char* input_stats,
             float eps, float* output_scale) {
    norm_ffn_up<FfnUp>(input, input_scale, {weight, ahead, ahead_lines}, weight_scale, norm_c1, norm_c2, input_stats, eps,
                       {output, output_scale, FFN, ALL_PATCHES});
}
FUSED_KERNEL(vit_ffn_down, Int8Product<FfnDown>::THREADS, const char* input, const char* input_scale, const char* weight, const char* ahead,
             uint32_t ahead_lines, char* residual, char* partials, uint32_t bit, const float* weight_scale, const float* bias,
             const float* next_norm_weight, char* output, char* clear_stats, float* output_scale, char* output_stats) {
    add_to_residual<FfnDown>(input, input_scale, {weight, ahead, ahead_lines}, weight_scale, bias,
                             {residual, nullptr, residual, PATCHES, next_norm_weight, {output, output_scale, WIDTH, ALL_PATCHES},
                              output_stats, clear_stats, nullptr, partials, bit});
}

// ── Mergers: 2 x 2 patches become a row of 4096 -> a row of the language model ──
// Their LayerNorm: over the merged row (WHOLE; the sums are its patches' together), or patch by patch.
template <bool WHOLE>
FUSED_FN void merger_operand(const char* input_stats, float eps, const char* residual, const float* norm_weight,
                             const float* norm_bias, float* output_scale, char* output) {
    const RowPiece at(MERGED); const uint32_t patch = at.col / WIDTH, column = at.col % WIDTH, row = at.row * 4 + patch;
    float w[8], t[8], r[8]; load_constants(w, norm_weight, WHOLE ? at.col : column); load_constants(t, norm_bias, WHOLE ? at.col : column);
    load_fp16(r, residual, (static_cast<uint64_t>(row) * WIDTH + column) * 2);
    longlong2 s = row_sums(input_stats, WHOLE ? at.row * 4 : row);
    if constexpr (WHOLE) each<3>([&](auto e) { const longlong2 more = row_sums(input_stats, at.row * 4 + e + 1); s = {s.x + more.x, s.y + more.y}; });
    const RowNorm norm = row_norm(s, WHOLE ? MERGED : WIDTH, eps);
    each<8>([&](auto i) { r[i] = fmaf(fmaf(r[i], norm.scale, -norm.mean), w[i], t[i]); });
    put_int8<64>({output, output_scale, MERGED, TOKENS}, at.row, at.col, r);
}
FUSED_KERNEL(tap_norm, 512,
             const char* input_stats, float eps, const char* residual, const float* norm_weight, const float* norm_bias,
             float* output_scale, char* output) {
    merger_operand<true>(input_stats, eps, residual, norm_weight, norm_bias, output_scale, output);
}
FUSED_KERNEL(merger_norm, 512,
             const char* input_stats, float eps, const char* residual, const float* norm_weight, const float* norm_bias,
             float* output_scale, char* output) {
    merger_operand<false>(input_stats, eps, residual, norm_weight, norm_bias, output_scale, output);
}
FUSED_KERNEL(merger_fc1, Int8Product<MergerFc1>::THREADS, const char* input, const char* input_scale, const char* weight, const char* ahead,
             uint32_t ahead_lines, const float* weight_scale, const float* bias, char* output, float* output_scale) {
    project_gelu<MergerFc1>(input, input_scale, {weight, ahead, ahead_lines}, weight_scale, bias, {output, output_scale, MERGED, TOKENS});
}
FUSED_KERNEL(merger_fc2, Int8Product<MergerFc2>::THREADS, const char* input, const char* input_scale, const char* weight, const char* ahead,
             uint32_t ahead_lines, const float* weight_scale, const float* bias, char* output, uint32_t row0, uint32_t row1) {
    project_rows<MergerFc2>(input, input_scale, {weight, ahead, ahead_lines}, weight_scale, bias, output, row0, row1);
}

// Self-attention of a picture's 256 patches. Block: one head (grid y), 64 query rows. The keys and values lie 64 at a time.
FUSED_KERNEL(vit_attention, 128,
             float query_scale, const char* query, const char* key, const char* value, const float* input_scale, char* output,
             float* output_scale) {
    constexpr int ROWS = 64, CHUNK = RunningAttentionInt8::KEYS, CHUNKS = PATCHES / CHUNK, KEY_BYTES = CHUNK * HEAD, STRIDE = 2 * WIDTH;
    constexpr int KEYS_AT = 256, VALUES_AT = KEYS_AT + CHUNKS * KEY_BYTES, QUERY_AT = VALUES_AT + CHUNKS * KEY_BYTES, OUTPUT_AT = QUERY_AT;
    const uint32_t tid = threadIdx.x, shared = shared_address(block_memory), head = blockIdx.y, first_row = blockIdx.x * ROWS;
    RunningAttentionInt8 attention;
    // The scales: of the keys and values, 16 rows each
    const float* scales = input_scale + (WIDTH / HEAD + head) * (ALL_PATCHES / 16);
    if (tid < PATCHES / 16 / 2)
        each<2>([&](auto i) {
            store_shared2(shared + (i * (PATCHES / 16) + tid * 2) * 4,
                          load<float2>(scales, i * (WIDTH / HEAD) * (ALL_PATCHES / 16) * 4ull + tid * 8));
        });
    const float own_scale =
        load<float>(input_scale, (static_cast<uint64_t>(head) * (ALL_PATCHES / 16) + first_row / 16 + (tid >> 5)) * 4) * query_scale;
    rows_in<128, HEAD, ROWS>(shared + QUERY_AT, query + static_cast<uint64_t>(first_row) * STRIDE + head * HEAD, STRIDE);
    each<CHUNKS>([&](auto i) {
        rows_in<128, HEAD, CHUNK>(shared + KEYS_AT + i * KEY_BYTES, key + static_cast<uint64_t>(i * CHUNK) * STRIDE + WIDTH + head * HEAD, STRIDE);
        rows_in<128, CHUNK, HEAD>(shared + VALUES_AT + i * KEY_BYTES, value + static_cast<uint64_t>(head * HEAD) * ALL_PATCHES + i * CHUNK,
                                  ALL_PATCHES);
        copies_end();
    });
    each<CHUNKS>([&](auto i) {
        copies_wait<CHUNKS - 1 - i>(); block_barrier();
        if constexpr (i == 0) attention.take_queries(shared + QUERY_AT, own_scale);
        attention.take(shared + KEYS_AT + i * KEY_BYTES, shared + VALUES_AT + i * KEY_BYTES, shared + i * (CHUNK / 16) * 4,
                       shared + (PATCHES / 16 + i * (CHUNK / 16)) * 4);
    });
    block_barrier();
    attention.put(shared + OUTPUT_AT, output_scale + static_cast<uint64_t>(head) * ALL_PATCHES + first_row);
    block_barrier();
    put_attention_out<128, HEAD, ROWS>(shared + OUTPUT_AT, output + static_cast<uint64_t>(first_row) * WIDTH + head * HEAD, WIDTH);
}

}  // namespace vision
}  // namespace sm89
}  // namespace groot_n17_fused
}  // namespace flash_rt
