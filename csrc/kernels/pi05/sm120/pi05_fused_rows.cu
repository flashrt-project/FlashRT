// Pi0.5 Plan A. Score each picture's 256 rows at the input to vision layer 24. Both towers still complete all 27 layers.
// Keep 96 and 160 rows, preserving their original rotary positions. The text follows the selected image rows in memory.
// Only the packed NVFP4 codes, block scales and sums of squares of the selected image rows move before the projection.
//
//     vision 23 | vision 24 ... 26 ....................................... | lite_operand_move | lite_vision_end
//               | lite_row_scores_1152 | lite_row_choice | lite_row_turns |
#include "../../fused_sm120/fused_wide_layers.cuh"

namespace flash_rt {
namespace fused {
namespace pi05 {
namespace rows {

constexpr uint32_t kNoRow = 0xffffffffu;

// scores [row] = direction . r / rms(r), r: a row of the residual. direction: a number for every column, as they lie for the
// residual's scales. A block has a tile of rows and all columns, a warp an eighth of them. The order of the sums is always the same.
FUSED_KERNEL(lite_row_scores_1152, 256,
             const char* residual, const char* squares, const char* direction, float eps, float* scores, uint32_t first_tile,
             uint32_t all_tiles) {
    constexpr int WIDTH = 1152, PANELS = WIDTH / 16 / 8;      // of a warp
    let_successor_start();
    const uint32_t shared = shared_address(stages), warp = threadIdx.x >> 5, lane = threadIdx.x & 31, q = lane >> 2;
    const uint32_t tile = first_tile + blockIdx.x;
    uint32_t by[PANELS][4], r[PANELS][4];
#pragma unroll
    for (int p = 0; p < PANELS; ++p) load_uncached(by[p], direction + (warp * PANELS + p) * 64, (lane & 3) * 16);
    FUSED_KEEP_LOADS_ABOVE();
    wait_for_predecessor();
#pragma unroll
    for (int p = 0; p < PANELS; ++p) load_written(r[p], panel_at(residual, all_tiles, warp * PANELS + p, tile));
    float s[2] = {0.f, 0.f};
#pragma unroll
    for (int p = 0; p < PANELS; ++p)
        FUSED_FOR_HALVES(h)
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const float2 x = from_fp16(r[p][2 * h + c]);
                s[h] = fmaf(x.x, as_float(by[p][2 * c]), fmaf(x.y, as_float(by[p][2 * c + 1]), s[h]));
            }
#pragma unroll
    for (int o = 1; o < 4; o *= 2) FUSED_FOR_HALVES(h) s[h] = s[h] + lane_xor(s[h], o);
    if ((lane & 3) == 0) store_shared2(shared + (warp * 8 + q) * 8, {s[0], s[1]});
    block_barrier();
    if (warp || (lane & 3)) return;
    float2 sum = {0.f, 0.f};
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        const float2 x = load_shared2(shared + (w * 8 + q) * 8);
        sum = {sum.x + x.x, sum.y + x.y};
    }
    FUSED_FOR_HALVES(h) {                                     // squares: 64 bits a row (RowNorms)
        const uint32_t row = tile * 16 + q + 8 * h;
        uint32_t v[2];
        load_written(v, squares + row * 8ull);
        const float unit = 1.f / (static_cast<float>(WIDTH) * kFixed);
        const float mean = fmaf(static_cast<float>(v[1]), 4294967296.f * unit, fmaf(static_cast<float>(v[0]), unit, eps));
        store<float>(scores, row * 4ull, (h ? sum.y : sum.x) * rsqrt_approx(mean));
    }
}

// Of either view's 256 rows the `keep` with the largest scores stay (of equal ones the first). They go on in ascending order of their
// score, for the second view with `bias` added (equal ones as they lie), and behind them the rows of the words, whole tiles of them.
// kept [row there is from now on]: the row it was, or kNoRow where there is none. One block.
FUSED_KERNEL(lite_row_choice, 256,
             const float* scores, uint32_t* kept, uint32_t keep_first, uint32_t keep_second, float bias, uint32_t words) {
    constexpr uint32_t VIEW = 256;
    let_successor_start();
    const uint32_t shared = shared_address(stages), i = threadIdx.x;
    wait_for_predecessor();
    // Make selection a total order. A NaN would otherwise get rank zero and overwrite a selected row. Non-finite scores
    // lose to all finite scores; among them the lower original row index still wins, even if an entire view is non-finite.
    const auto ranked = [](float x) { return isfinite(x) ? x : -HUGE_VALF; };
    store_shared2(shared + i * 8, {ranked(scores[i]), ranked(scores[VIEW + i])});
    block_barrier();
    const float2 mine = load_shared2(shared + i * 8);
    uint32_t better[2] = {0, 0}, place[2] = {0, 0};
#pragma unroll 8
    for (uint32_t k = 0; k < VIEW; ++k) {
        const float2 other = load_shared2(shared + k * 8);
        better[0] += other.x > mine.x || (other.x == mine.x && k < i);
        better[1] += other.y > mine.y || (other.y == mine.y && k < i);
    }
    const bool stay[2] = {better[0] < keep_first, better[1] < keep_second};
    // +infinity is reserved for discarded rows. Even overflowing finite additions must sort before that sentinel.
    const float other_view = fminf(mine.y + (isfinite(bias) ? bias : 0.f), 0x1.fffffep127f);
    const float2 value = {stay[0] ? mine.x : HUGE_VALF, stay[1] ? other_view : HUGE_VALF};
    block_barrier();
    store_shared2(shared + i * 8, value);
    block_barrier();
#pragma unroll 8
    for (uint32_t k = 0; k < VIEW; ++k) {
        const float2 other = load_shared2(shared + k * 8);
        place[0] += (other.x < value.x || (other.x == value.x && k < i)) + (other.y < value.x);
        place[1] += (other.x <= value.y) + (other.y < value.y || (other.y == value.y && k < i));
    }
    if (stay[0]) kept[place[0]] = i;
    if (stay[1]) kept[place[1]] = VIEW + i;
    const uint32_t behind = keep_first + keep_second, end = (behind + words + 15) / 16 * 16;
#pragma unroll 1
    for (uint32_t w = i; behind + w < end; w += 256) kept[behind + w] = w < words ? 2 * VIEW + w : kNoRow;
}

// The table of rotations for the rows that stay: eight bytes are four columns of a row in a panel of 16, as in the residual. A block
// has a tile, a thread a row and one of 16 panels. The Q, K, V kernel reads this in front of its wait: it has to be over when
// lite_operand_move, a launch before the ones in front of that kernel, lets its successors start.
FUSED_KERNEL(lite_row_turns, 256, const uint32_t* kept, const char* turns, char* output, uint32_t all_tiles, uint32_t output_tiles) {
    let_successor_start();
    wait_for_predecessor();
    const uint32_t row = blockIdx.x * 16 + (threadIdx.x >> 4), panel = threadIdx.x & 15, was = kept[row];
    const auto piece_at = [&](uint32_t tiles, uint32_t of_row, uint32_t j) {
        return static_cast<uint64_t>(panel * tiles + (of_row >> 4)) * kPanel + ((of_row & 7) * 4 + j) * 16 + (of_row >> 3 & 1) * 8;
    };
    uint2 x[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) x[j] = was == kNoRow ? uint2{0, 0} : load<uint2>(turns, piece_at(all_tiles, was, j));
#pragma unroll
    for (int j = 0; j < 4; ++j) store<uint2>(output, piece_at(output_tiles, row, j), x[j]);
}

// An operand of 128 x `stages` columns, and its rows' sums of squares: of either half of a stage a row has 2 x 16 bytes of codes and
// four of scales. A block has a tile of the rows that stay, a thread a row and every 16th of its pieces.
FUSED_KERNEL(lite_operand_move, 256,
             const uint32_t* kept, const char* operand, const char* squares, char* operand_out, char* squares_out, uint32_t stages,
             uint32_t all_tiles, uint32_t output_tiles) {
    const uint32_t tile = blockIdx.x, row = tile * 16 + (threadIdx.x >> 4);
    wait_for_predecessor();
    let_successor_start();                                    // behind the wait: see lite_row_turns
    const uint32_t was = kept[row];
#pragma unroll 1
    for (uint32_t i = threadIdx.x & 15; i < stages * 6; i += 16) {
        const uint32_t half = i / 3, piece = i % 3, stage = half >> 1, at = (half & 1) * (kInputUnit / 2) + piece * 256;
        const char* from = operand + static_cast<uint64_t>(stage * all_tiles + (was >> 4)) * kInputUnit + at;
        char* to = operand_out + static_cast<uint64_t>(stage * output_tiles + tile) * kInputUnit + at;
        if (piece < 2) store<uint4>(to, (row & 15) * 16, load<uint4>(from, (was & 15) * 16));
        else store<uint32_t>(to, (row & 15) * 4, load<uint32_t>(from, (was & 15) * 4));
    }
    if ((threadIdx.x & 15) == 0) store<uint2>(squares_out, row * 8ull, load<uint2>(squares, was * 8ull));
}

}  // namespace rows
}  // namespace pi05
}  // namespace fused
}  // namespace flash_rt
