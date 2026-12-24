// INT8 products on many rows. A multiprocessor has one block, which stays for all of the launch and works through pieces of the product
// one behind the other: a tile of ROWS rows and COLUMNS columns, over a run of K.
//
//   Y[m][n] = sum over blocks b of K of input_scale[b][m] * (input[m][b] . weight[n][b])
//
// Eight warps, that all multiply and all copy. K passes through a ring of four stages of 64 in shared memory, which goes on
// from one piece to the next: while a piece's sums are finished, the next one's first stages arrive. A warp has CELLS cells of 8
// columns, over all of the tile's rows.
//
// Every instruction that is not a product takes a cycle of the tensor cores' time (a product of a warp: 16). So sums stay integers
// over all columns of K that share a scale; a stage's addresses are constants; copies are counted by the hardware when they land.
//
// Operands lie as [64 of K][row][64], in the order they are read in. Their scales, and whatever else is one number a row, lie in the
// order of the lanes: a lane has rows q, q + 8, q + 16, .. of a tile (q: its number / 4), side by side here (lane_order).
#pragma once
#include "../../groot_n17/sm89/groot_n17_sm89_attention.cuh"

namespace flash_rt {
namespace pi05_fused {
namespace sm89 {
using namespace groot_n17_fused::sm89;

struct StreamDefaults {
    static constexpr int ROW_CELLS = 11, CELLS = 2;  // of 16 rows, in the tile; of 8 columns, in a warp's part of it
    static constexpr int SCALE_COLUMNS = 256;        // K that shares a scale (64 or 256)
    static constexpr int ROOM = 0;                   // bytes of shared memory for the sums' work
};
// A piece of the product. input: the first stage of K, at the tile's first row; input_scale: likewise, [scale's columns of K][lane_order];
// weight: [stage of K][COLUMNS][64]. stages: a multiple of four.
struct Piece {
    const char *input, *input_scale, *weight;
    uint32_t stages;
};

template <class Shape> struct Stream {
    using S = Shape;
    static constexpr int WARPS = 8, THREADS = 256, STAGE = 64, SLOTS = 4, R = S::ROW_CELLS, C = S::CELLS, ROWS = 16 * R, COLUMNS = 8 * WARPS * C;
    static constexpr int LANE_ROWS = (2 * R + 3) / 4 * 4, ROW_NUMBERS = 8 * LANE_ROWS;  // a lane's rows, rounded up to whole copies
    static constexpr int SCALE_STAGES = S::SCALE_COLUMNS / STAGE;
    static_assert(SCALE_STAGES == 1 || SCALE_STAGES == SLOTS, "64 or 256 columns to a scale");
    // Shared memory: whether a slot has landed (an mbarrier), how often it has been read; the slots; their scales; the sums' work
    static constexpr int LANDED_AT = 0, READ_AT = 32, SLOTS_AT = 128, SLOT_BYTES = (ROWS + COLUMNS) * STAGE,
                         SCALES_AT = SLOTS_AT + SLOTS * SLOT_BYTES;
    static constexpr int TOTALS_AT = SCALES_AT + SLOTS / SCALE_STAGES * ROW_NUMBERS * 4, ROOM_AT = TOTALS_AT + ROW_NUMBERS * 4,
                         SHARED_BYTES = ROOM_AT + S::ROOM;
    static_assert(SHARED_BYTES <= 101376, "more shared memory than a block can have");

    uint32_t tid, warp, lane, shared;
    float sum[R][C][4];  // rows row(r, 0), row(r, 1), columns column(c), + 1

    // Where a number of row `of_row` of a tile lies
    FUSED_FN static uint32_t lane_order(uint32_t of_row) { return (of_row & 7) * LANE_ROWS + (of_row >> 3); }
    FUSED_FN uint32_t row(int r, int h) const { return (lane >> 2) + r * 16 + 8 * h; }  // in the tile
    FUSED_FN uint32_t column(int c) const { return (warp * C + c) * 8 + ((lane & 3) << 1); }

    // f(r, h, x) for the lane's rows: numbers of the tile's rows that lie at `at` in the order of the lanes
    template <class F> FUSED_FN void each_row_number(uint32_t at, const F& f) const {
        each<LANE_ROWS / 4>([&](auto g) {
            const float4 x = load_shared4(at + ((lane >> 2) * LANE_ROWS + g * 4) * 4);
            const float of[4] = {x.x, x.y, x.z, x.w};
            each<4>([&](auto e) {
                constexpr int k = g * 4 + e;
                if constexpr (k < 2 * R) f(Index<k / 2>{}, Index<k % 2>{}, of[e]);
            });
        });
    }

    // piece(i): the i-th of `pieces`; finish(i): what becomes of its sums
    template <class Pieces, class Finish> FUSED_FN void run(uint32_t pieces, uint32_t rows_apart, const Pieces& piece, const Finish& finish) {
        tid = computed_here(threadIdx.x);
        warp = tid >> 5;
        lane = tid & 31;
        shared = shared_address(block_memory);
        if (tid < SLOTS) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(shared + LANDED_AT + tid * 8), "r"(THREADS) : "memory");
            store_shared(shared + READ_AT + tid * 4, 0u);
        }
        const uint32_t row8 = lane & 7, quarter = lane >> 3;
        each<2>([&](auto k) {
            input_at[k] = computed_here(shared + SLOTS_AT + in_rows<STAGE>(row8 + ((quarter & 1) << 3), 2 * k + (quarter >> 1)));
            weight_at[k] = computed_here(shared + SLOTS_AT + ROWS * STAGE +
                                         in_rows<STAGE>(warp * (C * 8) + row8 + ((quarter >> 1) << 3), 2 * k + (quarter & 1)));
        });
        to = computed_here(shared + SLOTS_AT + warp * 512 + in_rows<STAGE>(lane >> 2, lane & 3));
        apart = rows_apart * STAGE;
        each<4>([&](auto i) { start[i] = computed_here(kRoundBits); });
        block_barrier();
        coming = 0;
        first_of(piece(0));
        uint32_t rounds = 0;  // rounds: of the ring, begun
        each<SLOTS - 1>([&](auto j) { send<j>(); });
        FUSED_ROLLED
        for (uint32_t i = 0; i < pieces; ++i) {
            uint32_t round = piece(i).stages / SLOTS, t[R][C][4];
            float total[4] = {0.f, 0.f, 0.f, 0.f};
            each<R * C * 4>([&](auto e) { sum[e / 4 / C][e / 4 % C][e % 4] = 0.f; });
            FUSED_ROLLED
            do {
                each<SLOTS>([&](auto j) {
                    wait_landed<j>(rounds & 1);
                    constexpr int next = (j + SLOTS - 1) % SLOTS;
                    if constexpr (j == 1) {
                        if (left == 0 && coming + 1 < pieces) first_of(piece(++coming));
                    }
                    multiply<j, 0>(t);
                    if (left > 0 || j == 0) {
                        wait_read<next>(j == 0 ? rounds : rounds + 1);
                        send<next>();
                    }
                    multiply<j, 1>(t);
                    have_read<j>();
                    if constexpr ((j + 1) % SCALE_STAGES == 0) add_up<j>(t, total);
                });
                ++rounds;
            } while (--round);
            if (tid < ROW_NUMBERS / 4) store_shared4(shared + TOTALS_AT + tid * 16, {total[0], total[1], total[2], total[3]});
            block_barrier();
            each_row_number(shared + TOTALS_AT, [&](auto r, auto h, float x) {
                each<C * 2>([&](auto c) {
                    float& s = sum[r][c / 2][2 * h + c % 2];
                    s = fmaf(x, -kRound, s);
                });
            });
            finish(i);
        }
    }

private:
    uint32_t input_at[2], weight_at[2], start[4], to, coming, left;
    uint64_t apart;
    const char *input, *weight, *scales;  // what is copied next
    FUSED_FN void first_of(const Piece& p) {
        input = p.input + warp * 512 + lane * 16;
        weight = p.weight + warp * 512 + lane * 16;
        scales = p.input_scale + tid * 16;
        left = p.stages;
    }
    // The next stage of K, to slot J: groups of eight rows, 512 bytes, one for every warp in turn
    template <int J> FUSED_FN void send() {
        constexpr int kGroups = ROWS / 8, kWeightGroups = COLUMNS / 8;
        const uint32_t at = to;
        each<(kGroups + WARPS - 1) / WARPS>([&](auto n) {
            if constexpr ((n + 1) * WARPS <= kGroups) copy16_at<J * SLOT_BYTES + n * WARPS * 512, n * WARPS * 512>(at, input);
            else copy16_if<J * SLOT_BYTES + n * WARPS * 512, n * WARPS * 512>(warp < uint32_t(kGroups % WARPS), at, input);
        });
        each<kWeightGroups / WARPS>([&](auto n) { copy16_at<J * SLOT_BYTES + ROWS * STAGE + n * WARPS * 512, n * WARPS * 512>(at, weight); });
        if constexpr ((J + 1) % SCALE_STAGES == 0) {
            copy16_if<SCALES_AT + J / SCALE_STAGES * ROW_NUMBERS * 4, 0>(tid < ROW_NUMBERS / 4, shared + tid * 16, scales);
            scales += ROW_NUMBERS * 4;
        }
        input += apart;
        weight += COLUMNS * STAGE;
        --left;
        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0 + %1];" ::"r"(shared), "n"(LANDED_AT + J * 8) : "memory");
    }
    template <int TO, int FROM> FUSED_FN static void copy16_if(bool mine, uint32_t to, const char* from) {
        asm volatile("{ .reg .pred p;\n setp.ne.u32 p, %4, 0;\n @p cp.async.cg.shared.global [%0 + %2], [%1 + %3], 16; }" ::"r"(to), "l"(from),
                     "n"(TO), "n"(FROM), "r"(uint32_t(mine))
                     : "memory");
    }
    template <int J> FUSED_FN void wait_landed(uint32_t parity) const {
        uint32_t there;
        do
            asm volatile("{ .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1 + %3], %2;\n selp.u32 %0, 1, 0, p; }"
                         : "=r"(there)
                         : "r"(shared), "r"(parity), "n"(LANDED_AT + J * 8)
                         : "memory");
        while (!there);
    }
    // The matrices read are in registers when a warp says so: products that use them have begun
    template <int J> FUSED_FN void have_read() const {
        asm volatile("{ .reg .pred p;\n setp.eq.u32 p, %1, 0;\n @p red.relaxed.cta.shared.add.u32 [%0 + %2], 1; }" ::"r"(shared), "r"(lane),
                     "n"(READ_AT + J * 4)
                     : "memory");
    }
    template <int J> FUSED_FN void wait_read(uint32_t times) const {
        uint32_t n;
        do asm volatile("ld.relaxed.cta.shared.u32 %0, [%1 + %2];" : "=r"(n) : "r"(shared), "n"(READ_AT + J * 4) : "memory");
        while (n < times * WARPS);
    }
    template <int J, int K> FUSED_FN void multiply(uint32_t (&t)[R][C][4]) const {
        constexpr int AT = J * SLOT_BYTES, AHEAD = 2;
        uint32_t b[(C + 1) / 2][4], a[AHEAD + 1][4];
        each<(C + 1) / 2>([&](auto c) { load_matrices_at<AT + c * 16 * STAGE>(b[c], weight_at[K]); });
        each<AHEAD>([&](auto r) { load_matrices_at<AT + r * 16 * STAGE>(a[r], input_at[K]); });
        each<R>([&](auto r) {
            if constexpr (r + AHEAD < R) load_matrices_at<AT + (r + AHEAD) * 16 * STAGE>(a[(r + AHEAD) % (AHEAD + 1)], input_at[K]);
            each<C>([&](auto c) {
                if constexpr (J % SCALE_STAGES == 0 && K == 0) {
                    const uint32_t w[2] = {b[c / 2][c % 2 * 2], b[c / 2][c % 2 * 2 + 1]};
                    mma_int8(t[r][c], a[r % (AHEAD + 1)], w, start);
                } else mma_int8(t[r][c], a[r % (AHEAD + 1)], &b[c / 2][c % 2 * 2]);
            });
        });
    }
    template <int AT> FUSED_FN static void load_matrices_at(uint32_t (&r)[4], uint32_t at) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4 + %5];"
                     : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                     : "r"(at), "n"(AT)
                     : "memory");
    }
    // The integer sums of the columns that share a scale start at the bits of 1.5 * 2^23: taken for a float they are that number plus
    // the sum. 1.5 * 2^23 times the scales' total comes off at the end; the first lanes keep the totals.
    template <int J> FUSED_FN void add_up(const uint32_t (&t)[R][C][4], float (&total)[4]) {
        const uint32_t at = shared + SCALES_AT + J / SCALE_STAGES * ROW_NUMBERS * 4;
        if (tid < ROW_NUMBERS / 4) {
            const float4 x = load_shared4(at + tid * 16);
            total[0] = total[0] + x.x;
            total[1] = total[1] + x.y;
            total[2] = total[2] + x.z;
            total[3] = total[3] + x.w;
        }
        each_row_number(at, [&](auto r, auto h, float x) {
            each<C * 2>([&](auto c) {
                float& s = sum[r][c / 2][2 * h + c % 2];
                s = fmaf(as_float(t[r][c / 2][2 * h + c % 2]), x, s);
            });
        });
    }
};

}  // namespace sm89
}  // namespace pi05_fused
}  // namespace flash_rt
