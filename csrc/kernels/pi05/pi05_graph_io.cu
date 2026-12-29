// The ends of a call, from and to the host's page-locked memory: pictures, token ids and noise on their way in, actions on their
// way out.
#include <cmath>
#include "../fused_sm120/fused_transfers.cuh"

namespace flash_rt {
namespace fused {
namespace pi05 {
namespace transfers {

FUSED_KERNEL(copy, 256, uint32_t count, const char* input, char* output) {      // count: of 16 bytes
    copy_pieces(count, input, output);
}
FUSED_KERNEL(actions_to_host, 256, uint32_t count, const char* input, char* output, uint32_t* done) {       // count: up to 256
    hand_to_host<256>(count, input, output, done, [] { return 1u; });
}

}  // namespace transfers

namespace rows {
constexpr uint32_t kNoRow = 0xffffffffu;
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
}  // namespace rows
}  // namespace pi05
}  // namespace fused
}  // namespace flash_rt
