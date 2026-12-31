// A layer of a few dozen rows: a product with all that happens to its output before the next one.
//
// At this size a kernel is as long as its round trips to memory, so what a layer needs is asked for as early as it exists:
// constants in front of the wait, with the weights; what the kernel in front has written right behind the wait, while the
// operand is on its way. A layer is a struct with these steps for a piece (four columns of a row; a thread has several):
//   before(piece)      loads constants and works out addresses
//   seen()             a word made of them (FUSED_KEEP_ABOVE)
//   behind(piece)      loads what changes
//   finish(piece, v)   takes the four sums; or, for the pieces side by side, work_out(piece, v), put(piece) and count(piece)
#pragma once
#include "fused_bf16_product.cuh"
#include "fused_nvfp4_product.cuh"

namespace flash_rt {
namespace fused {

// Whether a layer normalizes the product's rows (SharedNorm norm), and whether it finishes in steps
template <class Layer> FUSED_FN constexpr bool normalizes(decltype(Layer::norm.at)) { return true; }
template <class Layer> FUSED_FN constexpr bool normalizes(...) { return false; }
template <class Layer> FUSED_FN constexpr bool in_steps(decltype(&Layer::work_out)) { return true; }
template <class Layer> FUSED_FN constexpr bool in_steps(...) { return false; }

// also_behind(): behind the wait. ahead(): in front of it, when the weights have been asked for.
template <class Product, class Layer, class Also = Nothing, class Ahead = Nothing>
FUSED_FN void run_layer(Product& product, const Layer& common, const Also& also_behind = Also(), const Ahead& ahead = Ahead()) {
    constexpr bool kNorm = normalizes<Layer>(0);
    constexpr Successor kSuccessor = Product::S::SUCCESSOR;
    Layer layer[Product::QUADS];
    Quad piece[Product::QUADS];
    uint32_t sums[Product::QUADS];
#pragma unroll
    for (int i = 0; i < Product::QUADS; ++i) {
        layer[i] = common; piece[i] = product.piece(i); sums[i] = product.sums_of(piece[i]);
        layer[i].before(piece[i]);
        if constexpr (kNorm) layer[i].norm.at = product.shared + Product::NORMS_AT + (piece[i].row - product.row0) * 8;
    }
    // The rows' norms: a thread works out one, which is in shared memory before the barrier the sums meet at.
    const char* row_stats = nullptr;
    uint32_t norm_row = 0;
    if constexpr (kNorm) {
        norm_row = product.tid - Product::S::NORMS_WARP * 32u;
        row_stats = common.norm.stats + static_cast<uint64_t>(product.row0 + norm_row) * kStatsStride;
    }
    product.load_weights();
    ahead();
    FUSED_KEEP_ABOVE([&] {
        uint64_t x = product.seen() ^ as_word(row_stats);
#pragma unroll
        for (int i = 0; i < Product::QUADS; ++i) x ^= sums[i] ^ layer[i].seen();
        return x;
    }());
    if constexpr (kSuccessor == Successor::kBehindTheLoads) let_successor_start();
    wait_for_predecessor();
    if constexpr (kSuccessor == Successor::kBehindTheWait) let_successor_start();
    product.send();
    also_behind();
#pragma unroll
    for (int i = 0; i < Product::QUADS; ++i) layer[i].behind(piece[i]);
    if constexpr (kNorm) {
        const bool mine = norm_row < uint32_t(Product::TILE_ROWS) && product.row0 + norm_row < uint32_t(Product::S::ROWS);
        longlong2 row_sums = {0, 0};
        if (mine) row_sums = load<longlong2>(row_stats);
        product.multiply([&] {
            if (!mine) return;
            const RowNorm n = row_norm(row_moments(row_sums, Product::S::K), common.norm.eps);
            store_shared2(product.shared + Product::NORMS_AT + norm_row * 8, {n.mean, n.scale});
        });
    } else product.multiply();
    // Warps without an output are done: what follows would only take the others' turns
    if (Product::BUSY < Product::THREADS && product.tid >= uint32_t(Product::BUSY)) return;
    if constexpr (in_steps<Layer>(0)) {
        float v[Product::QUADS][4];
#pragma unroll
        for (int i = 0; i < Product::QUADS; ++i) product.sums(v[i], sums[i]);
#pragma unroll
        for (int i = 0; i < Product::QUADS; ++i) layer[i].work_out(piece[i], v[i]);
#pragma unroll
        for (int i = 0; i < Product::QUADS; ++i) layer[i].put(piece[i]);
#pragma unroll
        for (int i = 0; i < Product::QUADS; ++i) layer[i].count(piece[i]);
    } else {
#pragma unroll
        for (int i = 0; i < Product::QUADS; ++i) {
            float v[4];
            product.sums(v, sums[i]);
            layer[i].finish(piece[i], v);
        }
    }
}
FUSED_FN uint32_t word(const uint2& x) { return x.x ^ x.y; }
FUSED_FN uint32_t word(const float4& x) { return bits(x.x) ^ bits(x.y) ^ bits(x.z) ^ bits(x.w); }

template <class T> FUSED_FN T* bf16_place(T* matrix, uint32_t width, const Quad& at) {
    return matrix + (static_cast<uint64_t>(at.row) * width + at.col) * 2;
}
FUSED_FN uint2 to_bf16(const float (&v)[4]) { return {to_bf16(v[0], v[1]), to_bf16(v[2], v[3])}; }
FUSED_FN void clear_rows(char* stats, int rows) {             // by one block
    if (threadIdx.x < uint32_t(rows)) clear_row_sums(stats, threadIdx.x);
}

}  // namespace fused
}  // namespace flash_rt
