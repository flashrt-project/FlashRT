// pi0.5's action expert for sm_89: ten rows, 18 layers, all denoising steps in one launch that stays.
//
// 80 blocks compute, a multiprocessor each; those on the others send for the weights ahead of their use. A layer is five steps, and every
// one needs all of what the step in front made: queries, keys and values (80 blocks); attention (a head and a ninth of the prefix's keys: 72;
// a head and the rows' own: 8) and putting its parts together; the attention's output, the FFN's gate and up, and down (64 each).
#include "pi05_sm89_action.cuh"

namespace flash_rt {
namespace pi05_fused {
namespace sm89 {
namespace action {

static_assert(Memory::BYTES == 888448 && LAYER_BYTES == 9191424 && LAYER_CONSTANTS == 25600, "the launches' code has these numbers");

struct Four {
    float4 a, b;
};
FUSED_FN Four constants_at(const float* first, const float* second, uint32_t i) {
    const uint4 x = look_at_pairs(reinterpret_cast<const char*>(first + i)), y = look_at_pairs(reinterpret_cast<const char*>(second + i));
    return {{as_float(x.x), as_float(x.y), as_float(x.z), as_float(x.w)}, {as_float(y.x), as_float(y.y), as_float(y.z), as_float(y.w)}};
}

// Queries and keys turned by their position: INT8 [32 columns][row][4][8] and a scale per row and 32 columns; values: [32 columns][column][4 rows][4].
// Keys and values have the same scale for all rows
FUSED_FN void put_heads(const Block& b, const Four& c, const float4& turn, uint32_t bit) {
    const uint32_t tid = b.tid, row = min(tid >> 3, uint32_t(ROWS - 1)), t = tid & 7;
    const bool in = tid < 96, ok = tid < ROWS * 8, shared_scale = blockIdx.x >= uint32_t(OWNERS);
    float4 v = {0.f, 0.f, 0.f, 0.f};
    float n = 0.f;
    if (in) {
        v = b.total(row, t);
        n = ok ? b.norm(row) : 0.f;
    }
    Block::meet();
    float most = 0.f;
    if (in) {
        v = {v.x * n, v.y * n, v.z * n, v.w * n};
        v = times_plus(v, c.a, c.b);
        if (!ok) v = {0.f, 0.f, 0.f, 0.f};
        v = {fmaf(v.x, turn.x, -(v.y * turn.y)), fmaf(v.x, turn.y, v.y * turn.x), fmaf(v.z, turn.z, -(v.w * turn.w)),
             fmaf(v.z, turn.w, v.w * turn.z)};
        most = largest_of(v);
        each<3>([&](auto i) { most = fmaxf(most, lane_xor(most, 1 << i)); });
    }
    if (shared_scale) {
        if (in) {
            most = fmaxf(most, lane_xor(most, 8));
            most = fmaxf(most, lane_xor(most, 16));
            if (b.lane == 0) store_shared(b.shared + Block::SUMS + b.warp * 4, most);
        }
        Block::meet();
        if (in) {
            const float4 x = load_shared4(b.shared + Block::SUMS);
            most = fmaxf(fmaxf(x.x, x.y), x.z);
        }
    }
    if (!in) return;
    const Coder k(most, bit);
    store_word_if(ok && t == 0, b.m.at + Memory::OF_HEADS_SCALES + blockIdx.x * 64 + row * 4, k.scale);
    char* to = b.m.at + Memory::OF_HEADS + blockIdx.x * 512;
    if (blockIdx.x < 72) {
        const uint32_t mine = k.word(v, t < 4), other = __shfl_xor_sync(0xffffffffu, mine, 4);
        store_word_pair_if(ok && t < 4, to + row * 32 + t * 8, mine, other);
    } else {  // a lane gets a column of the warp's four rows
        const bool mark = b.lane < 8;
        const uint32_t mine = (mark ? k.marked(v.x) : k.code(v.x)) | (mark ? k.marked(v.y) : k.code(v.y)) << 8 |
                              (mark ? k.marked(v.z) : k.code(v.z)) << 16 | (mark ? k.marked(v.w) : k.code(v.w)) << 24,
                       e = b.lane >> 3;
        uint32_t of = 0;
        each<4>([&](auto i) { of |= (word_from_lane(mine, t + 8 * i) >> (8 * e) & 255u) << (8 * i); });
        store_word_if(true, to + (t * 4 + e) * 16 + b.warp * 4, of);
    }
}
// GELU of the gate times up: 64 columns of the hidden layer. gate, up: the products' sums, for the threads of ROWS x 16
FUSED_FN void put_hidden(const Block& b, float4 g, float4 u, const Four& gate, const Four& up, uint32_t bit) {
    const uint32_t tid = b.tid, row = tid >> 4, t = tid & 15;
    if (tid >= ROWS * 16) return;
    const float n = b.norm(row);
    const float4 s = {n, n, n, n};
    g = times_plus(times(g, s), gate.a, gate.b);
    u = times_plus(times(u, s), up.a, up.b);
    const float4 x = {gelu(g.x) * u.x, gelu(g.y) * u.y, gelu(g.z) * u.z, gelu(g.w) * u.w};
    float most = largest_of(x);
    each<4>([&](auto i) { most = fmaxf(most, lane_xor(most, 1 << i)); });
    const Coder k(most, bit);
    const uint32_t mine = k.word(x, (t & 4) == 0), first = b.lane & 16 | t & 3;
    const Operand4 to = b.m.xm();
    const uint4 all = {word_from_lane(mine, first), word_from_lane(mine, first + 4), word_from_lane(mine, first + 8),
                       word_from_lane(mine, first + 12)};
    store_pairs_if(t < 4, to.codes + (blockIdx.x * ROWS + row) * 64 + (t & 3) * 16,
                   {as_float(all.x), as_float(all.y), as_float(all.z), as_float(all.w)});
    store_word_if(t == 0, to.scales + (row * (FFN / 64) + blockIdx.x) * 4, k.scale);
    if (tid == 159) b.add_to_count(Block::HIDDEN);
}
// The actions' part of a step: rows of VALUES numbers, that every block has, to the residual's columns; and back
FUSED_FN void enter(const Block& b, const float* weight, const float* bias, const float* next_weight, uint32_t bit) {
    const uint32_t first = blockIdx.x / 4 * 64;
    FUSED_ROLLED
    for (uint32_t n = b.tid; n < ROWS * 64; n += COMPUTE) {
        const uint32_t row = n / 64, c = first + n % 64;
        float s = load<float>(bias + c);
        each<VALUES / 4>([&](auto i) {
            const float4 x = load_shared4(b.shared + Block::X_AT + row * (VALUES * 4) + i * 16), y = load<float4>(weight + c * VALUES + i * 4);
            s = fmaf(x.x, y.x, s);
            s = fmaf(x.y, y.y, s);
            s = fmaf(x.z, y.z, s);
            s = fmaf(x.w, y.w, s);
        });
        store_shared(b.shared + Block::KEPT_AT + n * 4, s);
    }
    Block::meet();
    if (b.tid < Block::KEEPERS) b.publish(load_shared4(b.kept_at()), load<float4>(next_weight + first + (b.tid & 15) * 4), 0, b.m.x0(), bit);
}
// The velocity: an owner has the part of 64 columns in a quarter of its numbers
FUSED_FN void leave(const Block& b, const float4& r, const float4& norm_weight, const float* weight, const float* bias, float dt) {
    constexpr uint32_t kAdders = OWNERS / 4, kMine = VALUES / 4;
    const uint32_t row = b.tid >> 4, o = (b.tid & 15) * 2, at = b.tid / kMine, out = blockIdx.x % 4 * kMine + b.tid % kMine;
    char* to = b.m.at + Memory::VELOCITY;
    const bool keeper = b.tid < Block::KEEPERS;
    if (keeper) {
        store_shared4(b.shared + Block::SUMS + b.tid * 16, times(r, norm_weight));
        b.add_squares(r, 2);
    }
    Block::meet();
    if (at < uint32_t(ROWS)) {
        float s = 0.f;
        each<16>([&](auto i) {
            const float4 x = load_shared4(b.shared + Block::SUMS + (at * 16 + i) * 16),
                         y = load<float4>(weight + out * WIDTH + blockIdx.x / 4 * 64 + i * 4);
            s = fmaf(x.x, y.x, s);
            s = fmaf(x.y, y.y, s);
            s = fmaf(x.z, y.z, s);
            s = fmaf(x.w, y.w, s);
        });
        add_to_counter_if(true, to + (at * VALUES + out) * 8, (round_to_int64(s * kFixed) << 8) + 1);
    }
    b.take_norms(2);
    float sum[2] = {0.f, 0.f};
    if (keeper) {
        const uint32_t seen = b.shared + Block::SEEN_X_AT + (row * VALUES + o) * 8;
        const longlong2 was = load_shared_pair(seen);
        longlong2 now;
        do now = look_at_counters(to + (row * VALUES + o) * 8);
        while (((static_cast<uint32_t>(now.x - was.x) ^ kAdders) | (static_cast<uint32_t>(now.y - was.y) ^ kAdders)) & 255u);
        store_shared_pair(seen, now);
        sum[0] = static_cast<float>((now.x - was.x) >> 8) * (1.f / kFixed);
        sum[1] = static_cast<float>((now.y - was.y) >> 8) * (1.f / kFixed);
    }
    Block::meet();
    if (keeper) {
        const uint32_t at = b.shared + Block::X_AT + (row * VALUES + o) * 4;
        const float2 x = load_shared2(at), t = load<float2>(bias + o);
        const float n = b.norm(row);
        store_shared2(at, {fmaf(-dt, fmaf(sum[0], n, t.x), x.x), fmaf(-dt, fmaf(sum[1], n, t.y), x.y)});
    }
    Block::meet();
}

// constants: FP32 [step][layer][LAYER_CONSTANTS], for each product two arrays in the order of the blocks' columns: the weights' scales (with the gate
// behind a residual's product), and what is added (with the norm's shift) or the next norm's weight. rope: [position][128][cos, sin].
// key, value ..: of the prefix, a layer every key_bytes ..; its scales every 192 numbers. noise, actions: FP32 [ROWS][VALUES]. window, period: pump
FUSED_KERNEL(action_steps, THREADS, const char* weight, const float* constants, const float* first_norm_weight, const float* rope,
             const float* in_weight, const float* in_bias, const float* out_weight, const float* out_bias, const char* key, const char* value,
             const float* key_scale, const float* value_scale, uint32_t key_bytes, uint32_t value_bytes, uint32_t key_rows, uint32_t rows,
             const float* noise, float* actions, char* memory, uint32_t steps, uint32_t window, uint32_t period) {
    constexpr uint32_t kLines = LAYERS * LAYER_LINES;
    if (blockIdx.x >= uint32_t(HEAD_BLOCKS)) {
        pump(weight, kLines, Memory{memory}.used(), 0, steps * kLines, window, HEAD_BLOCKS, period);
        return;
    }
    const Block b(memory);
    const uint32_t tid = b.tid, me = blockIdx.x;
    const bool owner = me < uint32_t(OWNERS), attends = me < uint32_t(ATTENDING);
    const float dt = 1.f / static_cast<float>(steps);
    const uint32_t slabs = owner ? SLABS : attends ? 3 : 1;  // of a layer, that the block takes part in: the first ones
    b.begin();
    block_barrier();
    if (tid >= uint32_t(COMPUTE)) {
        FUSED_ROLLED
        for (uint32_t n = 0; n < steps * LAYERS * slabs; ++n) {
            const uint32_t layer = n / slabs % LAYERS, which = n % slabs;
            b.room_for(n);
            if (which == 1 || which == 2)
                b.bring_prefix(n,
                               {key + static_cast<uint64_t>(layer) * key_bytes, value + static_cast<uint64_t>(layer) * value_bytes,
                                key_scale + layer * (4 * kScaleCells), value_scale + layer * (4 * kScaleCells), key_rows, rows},
                               which == 2);
            else {
                const uint32_t before = which ? HEAD_BLOCKS + (which - 3) * OWNERS : 0;
                b.bring(n, weight + static_cast<uint64_t>(layer) * LAYER_BYTES + static_cast<uint64_t>(before + me) * SLAB);
                if (me == 0 && tid == uint32_t(COMPUTE)) set_word(b.m.used(), n / slabs * LAYER_LINES + before * (SLAB / 128));
            }
        }
        if (me == 0 && tid == uint32_t(COMPUTE)) set_word(b.m.used(), steps * kLines);
        return;
    }
    each<2>([&](auto i) {
        const uint32_t n = tid + i * COMPUTE;
        if (n < uint32_t(ROWS * VALUES)) {
            store_shared(b.shared + Block::X_AT + n * 4, load<float>(noise + n));
            store_shared2(b.shared + Block::SEEN_X_AT + n * 8, {0.f, 0.f});
        }
    });
    if (tid < 3 * ROWS) store_shared2(b.shared + Block::SEEN_AT + tid * 8, {0.f, 0.f});
    Block::meet();
    FUSED_ROLLED
    for (uint32_t step = 0; step < steps; ++step) {
        if (owner) enter(b, in_weight, in_bias, first_norm_weight + step * WIDTH, 1);
        FUSED_ROLLED
        for (uint32_t layer = 0; layer < uint32_t(LAYERS); ++layer) {
            const uint32_t bit = (layer + 1) & 1, count = step * LAYERS + layer + 1, slab = (count - 1) * slabs;
            const float* c = constants + (count - 1) * LAYER_CONSTANTS;
            Block::Taken t;
            {
                const uint32_t i = me * 32 + (tid & 7) * 4, column = (me < 64 ? me % 8 : me - 64) * 32 + (tid & 7) * 4,
                               row = min(tid >> 3, uint32_t(ROWS - 1));
                Four k;
                float4 turn;
                if (tid < 96) {
                    k = constants_at(c + C_HEADS, c + C_HEADS + HEAD_BLOCKS * 32, i);
                    turn = me < 72 ? load<float4>(rope + ((rows + row) * 128 + column / 2) * 2) : float4{1.f, 0.f, 1.f, 0.f};
                }
                b.take_norms(0);
                Block::meet();
                b.take(t, b.m.x0(), WIDTH / 64, b.warp * 2, bit);
                b.multiply(slab, t, 0);
                Block::meet();
                put_heads(b, k, turn, bit);
            }
            if (attends) b.attend(slab + 1, rows, bit);
            else b.attend_own(me - ATTENDING, bit);
            b.combine(bit, count);
            if (!owner) continue;
            const uint32_t part = me % 4, columns = me / 4 * 64 + (tid & 15) * 4;
            const bool keeper = tid < Block::KEEPERS;
            {
                Four k;
                if (keeper) k = constants_at(c + C_OUT, c + C_OUT + WIDTH, columns);
                b.block_waits_for(Block::COMBINED, count * HEAD_BLOCKS);
                b.take(t, b.m.xo(), HEADS * HEAD / 64, (part * 4 + b.warp % 4) * 2, bit);
                b.multiply(slab + 3, t, b.warp / 4 * 32);
                Block::meet();
                float4 mine;
                if (keeper) mine = b.total<4>(tid >> 4, tid & 15, (tid & 15) / 8 * 4);
                Block::meet();
                if (keeper) b.publish(b.add_to_residual(mine, k.a, 0, bit), k.b, 1, b.m.x1(), bit);
            }
            {
                Four gate, both;
                const uint32_t i = me * 128 + (tid & 15) * 4;
                if (keeper) {
                    gate = constants_at(c + C_UP, c + C_UP + 2 * FFN, i);
                    both = constants_at(c + C_UP, c + C_UP + 2 * FFN, i + 64);
                }
                b.take_norms(1);
                Block::meet();
                b.take(t, b.m.x1(), WIDTH / 64, b.warp * 2, bit);
                float4 total[2];
                each<2>([&](auto of) {
                    b.multiply(slab + 4 + of * 2, t, 0);
                    b.multiply(slab + 5 + of * 2, t, 32);
                    Block::meet();
                    if (keeper) total[of] = b.total(tid >> 4, tid & 15);
                    Block::meet();
                });
                put_hidden(b, total[0], total[1], gate, both, bit);
            }
            {
                Four k;
                if (keeper) k = constants_at(c + C_DOWN, c + C_DOWN + WIDTH, columns);
                b.block_waits_for(Block::HIDDEN, count * OWNERS);
                b.take(t, b.m.xm(), FFN / 64, (part * 8 + b.warp) * 2, bit);
                b.multiply(slab + 8, t, 0);
                b.multiply(slab + 9, t, 32);
                Block::meet();
                float4 r;
                if (keeper) r = b.total(tid >> 4, tid & 15);
                Block::meet();
                if (keeper) r = b.add_to_residual(r, k.a, 1, bit);
                if (layer + 1 == uint32_t(LAYERS)) leave(b, r, k.b, out_weight, out_bias + step * VALUES, dt);
                else if (keeper) b.publish(r, k.b, 0, b.m.x0(), bit ^ 1);
            }
        }
    }
    if (me == 0)
        each<2>([&](auto i) {
            const uint32_t n = tid + i * COMPUTE;
            if (n < uint32_t(ROWS * VALUES)) store(actions + n, 0, load_shared(b.shared + Block::X_AT + n * 4));
        });
}
// Some time in front of it: the counts begin at nothing
FUSED_KERNEL(action_prepare, 32, char* memory) {
    for (uint32_t n = blockIdx.x * 32 + threadIdx.x; n < (Memory::BYTES - Memory::SQUARES) / 8; n += gridDim.x * 32)
        store(memory + Memory::SQUARES, n * 8, 0ull);
}

}  // namespace action
}  // namespace sm89
}  // namespace pi05_fused
}  // namespace flash_rt
