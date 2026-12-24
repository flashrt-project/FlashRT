// The keys and values GR00T N1.7's action head takes from the backbone, for sm_89: those of all layers that attend to text, and of all
// that attend to images, are one product each on the rows they see.
#include "groot_n17_sm89_int8_layers.cuh"

namespace flash_rt {
namespace groot_n17_fused {
namespace sm89 {
namespace cross {

constexpr int FEATURES = 2048, VALUES = 8 * 2 * 1536;         // 8 layers' keys and values, 1536 each

struct TextKv : Int8Defaults {
    static constexpr int M = 32, N = VALUES, K = FEATURES, TILE_M = 32, TILE_N = 96, WARPS_M = 1, WARPS_N = 4, STAGES = 4, CONSTANTS = 2;
};
struct ImageKv : TextKv { static constexpr int M = 128, TILE_M = 128, WARPS_M = 2, STAGES = 3; };

// Projection + bias, BF16 [row][VALUES]
template <class S>
FUSED_FN void project(const char* input, const char* input_scale, const Weight& weight, const float* weight_scale, const float* bias, char* output) {
    Int8Product<S> p;
    p.run(input, input_scale, weight, [] {}, weight_scale, bias);
    p.share_sums();
    p.each_piece(0, S::TILE_M, [&](uint32_t row, uint32_t col) {
        float v[8]; with_bias(v, p, row, col); store_bf16(output, (static_cast<uint64_t>(p.row0 + row) * S::N + p.col0 + col) * 2, v);
    });
}
// Rows row_index[0 .. rows) of the features (FP16) as an operand of `all_rows` rows, the others zeros. A block a row
FUSED_KERNEL(cross_rows, 256, uint32_t rows, uint32_t all_rows, const uint32_t* row_index, const char* input, char* output, float* output_scale) {
    const RowPiece at(FEATURES); const bool real = at.row < rows; float x[8];
    load_fp16(x, input, (static_cast<uint64_t>(real ? load<uint32_t>(row_index + at.row) : 0) * FEATURES + at.col) * 2);
    each<8>([&](auto i) { x[i] = real ? x[i] : 0.f; });
    put_int8<64>({output, output_scale, FEATURES, int(all_rows)}, at.row, at.col, x);
}
FUSED_KERNEL(cross_text_kv, Int8Product<TextKv>::THREADS, const char* input, const char* input_scale, const char* weight, const char* ahead,
             uint32_t ahead_lines, const float* weight_scale, const float* bias, char* output) {
    project<TextKv>(input, input_scale, {weight, ahead, ahead_lines}, weight_scale, bias, output);
}
FUSED_KERNEL(cross_image_kv, Int8Product<ImageKv>::THREADS, const char* input, const char* input_scale, const char* weight, const char* ahead,
             uint32_t ahead_lines, const float* weight_scale, const float* bias, char* output) {
    project<ImageKv>(input, input_scale, {weight, ahead, ahead_lines}, weight_scale, bias, output);
}

}  // namespace cross
}  // namespace sm89
}  // namespace groot_n17_fused
}  // namespace flash_rt
