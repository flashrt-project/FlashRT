// The ends of a call, for sm_89. From and to the host's pinned memory: camera pictures to the first operand, actions back. On the
// device: pixel values to the first operand, token ids, the state, the actions.
#include "groot_n17_sm89_ops.cuh"

namespace flash_rt {
namespace groot_n17_fused {
namespace sm89 {
namespace transfers {

constexpr int SIDE = 256, CROP = 243, PATCH = 16, PATCH_VALUES = 3 * 2 * PATCH * PATCH;

FUSED_KERNEL(copy, 256, uint32_t count, const char* input, char* output) {      // count: of 16 bytes
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) store(output, i * 16ull, load<uint4>(input, i * 16ull));
}
// Rows of the token embedding, FP16 [vocabulary][width]; the others of `output` become zeros
FUSED_KERNEL(embed_tokens, 256, uint32_t rows, uint32_t width, const char* ids, const char* table, char* output) {
    const uint32_t n = blockIdx.x * blockDim.x + threadIdx.x, across = width / 8, row = n / across, at = n % across * 16;
    uint4 x = {0, 0, 0, 0}; if (row < rows) x = load<uint4>(table, load<uint64_t>(ids, row * 8ull) * width * 2 + at);
    store(output, static_cast<uint64_t>(row) * width * 2 + at, x);
}
// Up to 24 KB, FP32. One block, so that the word the host waits for comes last: 1, or 2 when the token ids had been refused (check_token_ids).
FUSED_KERNEL(actions_to_host, 256, uint32_t count, char* output, const char* input, const uint32_t* refused, uint32_t* done) {
    each<6>([&](auto n) { const uint32_t i = threadIdx.x + n * 256; if (i < count) store(output, i * 16ull, load<uint4>(input, i * 16ull)); });
    asm volatile("membar.sys;" ::: "memory");
    block_barrier();
    if (threadIdx.x == 0) store<uint32_t>(done, 0, load<uint32_t>(refused) ? 2u : 1u);
}
// Token ids from the caller, for a table of `vocabulary` rows: one outside it becomes 0, so that nothing is read past the table.
// `refused`, which the end of the call looks at, is set for those and unless the id `placeholder` is at the image positions (64
// from row0 and 64 from row1) and nowhere else.
FUSED_KERNEL(check_token_ids, 256, uint32_t count, uint32_t vocabulary, uint32_t placeholder, uint32_t row0, uint32_t row1,
             const char* input, char* output, uint32_t* refused) {
    const uint32_t i = threadIdx.x; const bool image = i - row0 < 64 || i - row1 < 64; bool wrong = false;
    if (i < count) {
        const uint64_t id = load<uint64_t>(input, i * 8ull);                     // a negative one is a large one
        wrong = id >= vocabulary || (id == placeholder) != image; store<uint64_t>(output, i * 8ull, id < vocabulary ? id : 0);
    }
    const bool any = __syncthreads_or(wrong); if (i == 0) store<uint32_t>(refused, 0, any);
}
// NaN when the token ids had been refused: they are no actions of any prompt.
FUSED_KERNEL(actions_out, 256, uint32_t count, const char* input, const uint32_t* refused, char* output) {         // count: of 16 bytes, FP32
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= count) return;
    const float4 x = load<float4>(input, i * 16ull); const float none = as_float(0x7fc00000u);
    store(output, i * 16ull, load<uint32_t>(refused) ? float4{none, none, none, none} : x);
}

// The centre CROP of SIDE pixels, enlarged to SIDE as OpenCV's INTER_AREA does it (integers, coefficients of 11 bits), in patches:
// [patch][3 colours][2 frames, the same][16][16], and INT8 (pixel - 128). taps[i]: the first of the two source indices of index i,
// and the second one's coefficient << 16. A thread: four neighbouring pixels, all colours.
FUSED_KERNEL(pixels, 256, const uint8_t* pictures, const uint32_t* taps, char* output) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x, patch = i >> 6, y = (i >> 2) & 15, x = (i & 3) << 2, p = patch & 255;
    // Patches go in groups of 2 x 2
    const uint32_t row = ((((p >> 5) << 1) + ((p >> 1) & 1)) << 4) + y, col = ((((p >> 2) & 7) << 1) + (p & 1) << 4) + x;
    struct Tap {
        uint32_t first, second, a, b;
        FUSED_FN explicit Tap(uint32_t w)
            : first(w & 0xffff), second(min((w & 0xffff) + 1, (SIDE - CROP) / 2u + CROP - 1)), a(2048 - (w >> 16)), b(w >> 16) {}
    };
    const Tap down(load<uint32_t>(taps + row));
    const uint4 w = load<uint4>(taps + col);
    const Tap across[4] = {Tap(w.x), Tap(w.y), Tap(w.z), Tap(w.w)};
    const uint8_t* picture = pictures + static_cast<uint64_t>(patch >> 8) * (SIDE * SIDE * 3);
    const uint8_t *upper = picture + down.first * (SIDE * 3), *lower = picture + down.second * (SIDE * 3); uint32_t out[3] = {0, 0, 0};
    each<12>([&](auto n) {
        constexpr int e = n / 3, c = n % 3; const Tap& t = across[e];
        const uint32_t h0 = upper[t.first * 3 + c] * t.a + upper[t.second * 3 + c] * t.b,
                       h1 = lower[t.first * 3 + c] * t.a + lower[t.second * 3 + c] * t.b;
        out[c] |= (((down.a * (h0 >> 4)) >> 16) + ((down.b * (h1 >> 4)) >> 16) + 2) >> 2 << (8 * e);
    });
    each<6>([&](auto n) {
        store<uint32_t>(output, static_cast<uint64_t>(patch) * PATCH_VALUES + (y << 4) + x + n / 2 * PATCH * PATCH + n % 2 * (PATCH_VALUES / 2),
                        out[n / 2] ^ 0x80808080u);
    });
}
// The same operand from the pixel values the policy's processor makes, fp32 (pixel / 255 - 0.5) / 0.5 in patches of the same order:
// back to pixel - 128, from the first of the two frames. A thread: four neighbouring pixels of a colour.
FUSED_KERNEL(pixel_values, 256, const char* input, char* output) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x, colour = PATCH_VALUES / 2 / 4;
    const uint32_t patch = i / colour, c = i % colour / (PATCH * PATCH / 4), at = i % (PATCH * PATCH / 4) * 4;
    const uint64_t first = static_cast<uint64_t>(patch) * PATCH_VALUES;
    const float4 v = load<float4>(input, (first + c * 2 * PATCH * PATCH + at) * 4);
    const auto pixel = [](float x) { return static_cast<uint32_t>(static_cast<int>(rintf(fminf(fmaxf(x * 127.5f - 0.5f, -128.f), 127.f)))) & 0xffu; };
    const uint32_t x = pixel(v.x) | pixel(v.y) << 8 | pixel(v.z) << 16 | pixel(v.w) << 24;
    store<uint32_t>(output, first + c * PATCH * PATCH + at, x); store<uint32_t>(output, first + PATCH_VALUES / 2 + c * PATCH * PATCH + at, x);
}

}  // namespace transfers
}  // namespace sm89
}  // namespace groot_n17_fused
}  // namespace flash_rt
