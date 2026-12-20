// SPDX-License-Identifier: Apache-2.0
//
// Long-row GEMMs on the SM80 tensor cores: y[M][N] = epilogue(x[M][K] . w[N][K]^T), BF16 x BF16 (FP32 accumulate) and
// INT8 x INT8 (INT32 accumulate, twice the multiply-adds per mma).
//
// SM 8.0 has no FP8 / FP4 tensor-core format, so long rows multiply either the weight's exact BF16 image by BF16
// activations (the weight-only reading of the checkpoint, as the rows GEMM gives for 16 rows or fewer), or INT8
// operands made from them (frt_hy_gemm_s8, see hybrid_sm80.h for its two activation groups). The tensor cores are
// the bound (A800: one mma per 2.06 cycles per SM: 303 TFLOP/s in BF16, 607 TOP/s in INT8; L2 feeds 4.9 TB/s), so
// the kernel is laid out to keep every SM issuing:
//
// * a block is 8 warps, each with a 64-row (MW x 16) by NB x 8-column tile of accumulators (at MW 4, NB 8: 128
//   per thread, 256 x 128 outputs per block): the larger the warp tile, the fewer operand bytes pass through shared
//   memory per mma (128 bytes at 64 x 64);
// * the grid is sized to whole waves over the SMs: the tile (MW 3..4, NB 4 / 6 / 8) with the least waves x time of
//   a block is taken per shape (e.g. 920 x 4096 outputs: 5 x 43 blocks of 192 x 96 = 2 waves on 108 SMs, where 4 x 32
//   blocks of 256 x 128 would leave 88 SMs idle in a second wave). No K split: one accumulator per output, k
//   ascending;
// * operands come through cp.async into shared memory, 128 bytes of a row per stage (64 BF16 or 128 INT8 elements,
//   four mma steps), 3 stages in flight, a row's eight 16-byte chunks permuted by its index so that ldmatrix reads
//   eight rows without bank conflicts (the INT8 fragments of mma.m16n8k32 have the byte layout of the BF16 ones of
//   m16n8k16); blocks walk m fastest, so the blocks of a weight strip run together and read it from L2;
// * a warp's stream is mma after mma: the fragments of the next step are loaded (ldmatrix) between the mma of the
//   current one into a second register set, and the cp.async of the stage three ahead are spread between the mma of
//   a stage's last step, so nothing but the stage barrier sits between two mma batches;
// * the epilogue waits for nothing from L2: the per-column / per-row vectors are copied to shared memory when the
//   block starts and the old output tile (FRT_HY_EPI_ADD) during the last stages; the results are formed in shared
//   memory and leave in 16-byte stores (read and written pair by pair, a 192 x 128 tile took 12-22 us of a block's
//   ~100: each load waits for L2 or DRAM).
//
// BF16 epilogue: scale[n] (FP32, segment and per-row scales of the weight) times the accumulator, rounded to BF16
// once (FRT_HY_EPI_BF16) or added to y as the rows GEMM does, y = bf16(y + bf16(acc * scale)) (FRT_HY_EPI_ADD). With a
// bias (a linear layer): acc * scale + bias[n] in the same two forms. (An activation stays a kernel of its own: a GELU
// inside this epilogue cost a 3192 x 4352 linear 84 us -- 8 warps per SM hide no latency -- against 35 us apart.)
#include <algorithm>
#include <type_traits>

#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/hybrid_sm120.h"
#include "hybrid_sm120/launch.cuh"
#include "hybrid_sm80/hybrid_sm80.h"

namespace frt_hybrid {
namespace {

constexpr int kWarps = 8, kThreads = kWarps * 32;
constexpr int kStageB = 128;                // bytes of a row per stage = 8 chunks of 16 = 4 mma steps
constexpr int kStages = 3;

struct Gemm {
  const unsigned char* x;    // [M][ldx bytes]
  const unsigned char* w;    // [N][K bytes]
  __nv_bfloat16* y;
  const float* scale;        // BF16: [N] or null. INT8: [N] weight row scales (times the weight's own scales)
  int ldx, ldy, M, N, K;     // ldx, K in bytes
  int tm, epi;
  // BF16 only
  const __nv_bfloat16* bias; // [N] or null
  // INT8 only
  const float* xs;           // [M] activation row scales
  const unsigned char* xo;   // [M][32] second activation group (or null)
  const unsigned char* wo;   // [N][32] its weights
  const float* xos;          // [M], [N] its scales
  const float* wos;
};

__device__ __forceinline__ void mma_s8_16832(int c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// MW: 16-row fragments per warp along M (4 warps along M); NB: 8-column fragments per warp along N (2 warps along N);
// S8: INT8 operands (else BF16)
template <int MW, int NB, bool S8>
struct Tile {
  static constexpr int MT = 4 * MW * 16, NT = 2 * NB * 8;    // block tile: rows x columns
  static constexpr int AB = MT * 128, BB = NT * 128;         // bytes of a stage: x rows, w rows
  static constexpr int SB = AB + BB;
  static constexpr int YS = (NT * 2 + 127) / 128 * 128;      // bytes of an output row in shared memory
  static constexpr int YC = NT / 8, YH = MT / 2;             // 16-byte chunks of an output row; rows per half
  // per-column and per-row vectors of the epilogue (FP32 scale [NT], wos [NT], xs [MT], xos [MT]; BF16 bias [NT])
  static constexpr int V_SCALE = 0, V_WOS = 4 * NT, V_XS = 8 * NT, V_XOS = 8 * NT + 4 * MT, V_BIAS = 8 * NT + 8 * MT;
  static constexpr int VB = (10 * NT + 8 * MT + 15) / 16 * 16;
  static constexpr int BYTES = kStages * SB + VB;
};

template <int MW, int NB, bool S8>
__global__ void __launch_bounds__(kThreads, 1) gemm_kernel(const Gemm p) {
  using T = Tile<MW, NB, S8>;
  constexpr int MT = T::MT, NT = T::NT, AB = T::AB, SB = T::SB, YS = T::YS, YC = T::YC, YH = T::YH;
  extern __shared__ __align__(16) unsigned char smem[];
  unsigned char* const vec = smem + kStages * SB;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int bm = blockIdx.x % p.tm, bn = blockIdx.x / p.tm;
  const int m0 = bm * MT, n0 = bn * NT;
  const int stages = p.K / kStageB;
  const bool add = p.epi == FRT_HY_EPI_ADD;
  const bool two = S8 && p.xo != nullptr;

  // Operand chunk slots: a thread loads chunk (tid & 7) of rows (tid >> 3) + 32 c; chunk c of row r sits at
  // r * 128 + ((c ^ (r & 7)) << 4), so the eight rows one ldmatrix reads (stride 128 bytes = all 32 banks) take eight
  // different chunk slots. Rows past the end repeat the last row (their outputs are not stored).
  constexpr int CA = MT / 32, C = MT / 32 + NT / 32;   // cp.async per thread and stage: x rows, all
  constexpr int L = MW + NB / 2, Q = MW * NB;          // ldmatrix and mma per warp and step
  constexpr int UY = (YH * YC + kThreads - 1) / kThreads;   // cp.async per thread for half an output tile
  const int lr = tid >> 3, lc = tid & 7;
  const int slot = (lc ^ (lr & 7)) << 4;
  // an output row's chunk c sits at ((c & ~7) | ((c & 7) ^ (r & 7))) << 4 of its row: the eight rows a warp's lanes
  // write (one 4-byte pair each per lane) land in different banks
  auto y_slot = [](int r, int c) { return ((c & ~7) | ((c & 7) ^ (r & 7))) << 4; };
  enum { kNone, kStage, kY0, kY1, kGroup };
  // load u of a job into `buf`: kStage: operands of stage `st` (0 <= st < stages); kY0 / kY1: a half of the old
  // output tile (FRT_HY_EPI_ADD); kGroup: the second INT8 group's rows (two chunks per row, as a stage's first two)
  auto cp = [&](int job, unsigned char* buf, int st, int u) {
    if (job == kStage) {
      const int k0 = st * kStageB + 16 * lc;
      if (u < CA) {
        const int r = lr + 32 * u;
        cp_async16(buf + r * 128 + slot, p.x + (unsigned)(min(m0 + r, p.M - 1) * p.ldx + k0));
      } else {
        const int r = lr + 32 * (u - CA);
        cp_async16(buf + AB + r * 128 + slot, p.w + (unsigned)(min(n0 + r, p.N - 1) * p.K + k0));
      }
    } else if (job == kY0 || job == kY1) {
      if (u < UY) {
        const int q = min(tid + kThreads * u, YH * YC - 1);
        const int r = q / YC, c = q % YC;
        const int m = min(m0 + (job == kY1 ? YH : 0) + r, p.M - 1), n = min(n0 + 8 * c, p.N - 8);
        cp_async16(buf + r * YS + y_slot(r, c), p.y + (size_t)m * p.ldy + n);
      }
    } else if (job == kGroup) {
      if (lc < 2) {
        if (u < CA) {
          const int r = lr + 32 * u;
          cp_async16(buf + r * 128 + slot, p.xo + (unsigned)(min(m0 + r, p.M - 1) * 32 + 16 * lc));
        } else {
          const int r = lr + 32 * (u - CA);
          cp_async16(buf + AB + r * 128 + slot, p.wo + (unsigned)(min(n0 + r, p.N - 1) * 32 + 16 * lc));
        }
      }
    }
  };

  typename std::conditional<S8, int, float>::type acc[MW][NB][4];
#pragma unroll
  for (int i = 0; i < MW; ++i)
#pragma unroll
    for (int j = 0; j < NB; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[i][j][e] = 0;

  // this warp's tile inside the block, and this lane's row inside an ldmatrix (matrix = lane / 8)
  const int wr = (warp >> 1) * (MW * 16), wc = (warp & 1) * (NB * 8);
  const int mat = lane >> 3, rr = lane & 7;
  const int a_lane = (wr + rr + 8 * (mat & 1)) * 128, b_lane = AB + (wc + rr + 8 * (mat >> 1)) * 128;
  uint32_t a[2][MW][4], b[2][NB][2];   // two register sets of fragments: the step being multiplied, the next one
  // fragment load q of step kk of the stage at `st` into `set`: q < MW the 16-row x fragment q -- matrices (rows 0-7,
  // bytes 0-15), (8-15, 0-15), (0-7, 16-31), (8-15, 16-31) of the step; else the pair of 8-column w fragments
  // 2 (q - MW) -- (n 0-7, bytes 0-15), (0-7, 16-31), (8-15, 0-15), (8-15, 16-31)
  auto load = [&](int set, const unsigned char* st, int kk, int q) {
    if (q < MW) {
      ldmatrix_x4(a[set][q], st + a_lane + q * (16 * 128) + (((2 * kk + (mat >> 1)) ^ rr) << 4));
    } else {
      const int j = 2 * (q - MW);
      uint32_t t[4];
      ldmatrix_x4(t, st + b_lane + j * (8 * 128) + (((2 * kk + (mat & 1)) ^ rr) << 4));
      b[set][j][0] = t[0]; b[set][j][1] = t[1]; b[set][j + 1][0] = t[2]; b[set][j + 1][1] = t[3];
    }
  };
  // the mma of the fragments in `set`; between them the loads of step kk of the stage at `nx` into the other set and
  // the cp.async of `job` into `ibuf`
  auto step = [&](int set, const unsigned char* nx, int kk, int job, unsigned char* ibuf, int ist) {
#pragma unroll
    for (int q = 0; q < Q; ++q) {
      if constexpr (S8) mma_s8_16832(acc[q / NB][q % NB], a[set][q / NB], b[set][q % NB][0], b[set][q % NB][1]);
      else mma_bf16_16816(acc[q / NB][q % NB], a[set][q / NB], b[set][q % NB][0], b[set][q % NB][1]);
      if (q % (Q / L) == 0 && q / (Q / L) < L) load(set ^ 1, nx, kk, q / (Q / L));
      if (job != kNone && q % (Q / C) == 0 && q / (Q / C) < C) cp(job, ibuf, ist, q / (Q / C));
    }
  };

  // the epilogue's vectors, 4 bytes each: they are in shared memory long before the K loop ends
  if (tid < NT) {
    if (p.scale) cp_async4(vec + T::V_SCALE + 4 * tid, p.scale + min(n0 + tid, p.N - 1));
    if (two) cp_async4(vec + T::V_WOS + 4 * tid, p.wos + min(n0 + tid, p.N - 1));
    if (p.bias && tid < NT / 2) cp_async4(vec + T::V_BIAS + 4 * tid, p.bias + min(n0 + 2 * tid, p.N - 2));
  }
  if (S8 && tid < MT) {
    cp_async4(vec + T::V_XS + 4 * tid, p.xs + min(m0 + tid, p.M - 1));
    if (two) cp_async4(vec + T::V_XOS + 4 * tid, p.xos + min(m0 + tid, p.M - 1));
  }
  cp_async_commit();

  unsigned char* st = smem;            // the buffers of stages s, s + 1, s + 2
  unsigned char* st1 = smem + SB;
  unsigned char* st2 = smem + 2 * SB;
#pragma unroll
  for (int t = 0; t < kStages; ++t) {
    if (t < stages) {
#pragma unroll
      for (int c = 0; c < C; ++c) cp(kStage, smem + t * SB, t, c);
    }
    cp_async_commit();
  }
  cp_async_wait<kStages - 1>();
  __syncthreads();
#pragma unroll
  for (int q = 0; q < L; ++q) load(0, st, 0, q);
  // The buffer a stage leaves free takes the stage three ahead. The last three stages stand outside the loop (so that
  // nothing of theirs is kept in registers across it): their buffers take the two halves of the old output tile
  // (FRT_HY_EPI_ADD: read during the K loop instead of pair by pair in the epilogue) and the second INT8 group.
  const bool ahead = stages >= kStages;
  unsigned char* ya = nullptr;   // the buffers of the output tile's halves
  unsigned char* yb = nullptr;
  unsigned char* gb = st;        // the buffer of the second group's rows (the last stage's)
  int s = 0;
  for (; s + kStages < stages; ++s) {
    step(0, st, 1, kNone, nullptr, 0);
    step(1, st, 2, kNone, nullptr, 0);
    step(0, st, 3, kNone, nullptr, 0);
    // every warp holds the stage's last fragments: its buffer is free; stage s + 1 has arrived
    cp_async_wait<kStages - 2>();
    __syncthreads();
    step(1, st1, 0, kStage, st, s + kStages);
    cp_async_commit();
    unsigned char* t = st;
    st = st1; st1 = st2; st2 = t;
  }
#pragma unroll
  for (int left = kStages - 1; left >= 0; --left) {   // stages after this one
    if (stages - 1 - s != left) continue;
    step(0, st, 1, kNone, nullptr, 0);
    step(1, st, 2, kNone, nullptr, 0);
    step(0, st, 3, kNone, nullptr, 0);
    cp_async_wait<kStages - 2>();
    __syncthreads();
    if (left == 2) {
      ya = st;
      if (add) step(1, st1, 0, kY0, st, 0); else step(1, st1, 0, kNone, nullptr, 0);
    } else if (left == 1) {
      if (ahead) yb = st;
      if (add && ahead) step(1, st1, 0, kY1, st, 0); else step(1, st1, 0, kNone, nullptr, 0);
    } else {
      gb = st;
      if (two) step(1, st1, 0, kGroup, st, 0); else step(1, st1, 0, kNone, nullptr, 0);
    }
    cp_async_commit();
    unsigned char* t = st;
    st = st1; st1 = st2; st2 = t;
    ++s;
  }
  cp_async_wait<0>();
  __syncthreads();       // every warp is out of the K loop; everything issued has arrived
  if constexpr (S8) {
    if (two) {           // the second group's fragments (its rows sit in gb like a stage's first step)
#pragma unroll
      for (int q = 0; q < L; ++q) load(0, gb, 0, q);
    }
  }
  if (!ya) {             // fewer than three stages: the output tile's halves take the two other buffers now
    const int k3 = (int)((gb - smem) / SB);
    ya = smem + ((k3 + 1) % kStages) * SB;
    yb = smem + ((k3 + 2) % kStages) * SB;
    __syncthreads();     // (the group's fragments are in registers)
    if (add) {
#pragma unroll
      for (int u = 0; u < UY; ++u) { cp(kY0, ya, 0, u); cp(kY1, yb, 0, u); }
      cp_async_commit();
      cp_async_wait<0>();
      __syncthreads();
    }
  }

  // epilogue: accumulator (i, j): rows g, g + 8 of fragment i, columns 2t, 2t + 1 of fragment j. The values go to the
  // output tile in shared memory (over the old values with FRT_HY_EPI_ADD), then to y in 16-byte stores.
  const int g = lane >> 2, t2 = (lane & 3) * 2;
  const float* v_scale = reinterpret_cast<const float*>(vec + T::V_SCALE);
#pragma unroll
  for (int j = 0; j < NB; ++j) {
    const int col = wc + 8 * j + t2;             // column pair inside the tile
    float s0 = 1.f, s1 = 1.f;
    if (p.scale) { s0 = v_scale[col]; s1 = v_scale[col + 1]; }
    float e0 = 0.f, e1 = 0.f;                    // BF16: bias; INT8: the second group's weight scales
    if constexpr (S8) {
      if (two) {
        const float* v = reinterpret_cast<const float*>(vec + T::V_WOS);
        e0 = v[col]; e1 = v[col + 1];
      }
    } else {
      if (p.bias) {
        const uint32_t bb = *reinterpret_cast<const uint32_t*>(vec + T::V_BIAS + 2 * col);
        e0 = bf16lo(bb); e1 = bf16hi(bb);
      }
    }
#pragma unroll
    for (int i = 0; i < MW; ++i) {
      int o[4] = {0, 0, 0, 0};
      if constexpr (S8) {
        if (two) mma_s8_16832(o, a[0][i], b[0][j][0], b[0][j][1]);
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int row = wr + 16 * i + g + 8 * h;                 // row inside the tile
        const int r = row >= YH ? row - YH : row;
        uint32_t* out = reinterpret_cast<uint32_t*>((row >= YH ? yb : ya) + r * YS + y_slot(r, col >> 3) + 2 * (col & 7));
        float v0, v1;
        if constexpr (S8) {
          // v = float(acc) * (xs[m] * ws[n]) + float(acc of the second group) * (xos[m] * wos[n]), each operation
          // rounded on its own (no contraction)
          const float xs = reinterpret_cast<const float*>(vec + T::V_XS)[row];
          v0 = __fmul_rn((float)acc[i][j][2 * h], __fmul_rn(xs, s0));
          v1 = __fmul_rn((float)acc[i][j][2 * h + 1], __fmul_rn(xs, s1));
          if (two) {
            const float xo = reinterpret_cast<const float*>(vec + T::V_XOS)[row];
            v0 = __fadd_rn(v0, __fmul_rn((float)o[2 * h], __fmul_rn(xo, e0)));
            v1 = __fadd_rn(v1, __fmul_rn((float)o[2 * h + 1], __fmul_rn(xo, e1)));
          }
        } else {
          v0 = acc[i][j][2 * h] * s0; v1 = acc[i][j][2 * h + 1] * s1;
          if (p.bias) { v0 += e0; v1 += e1; }   // a linear layer: bf16(acc * scale + bias)
        }
        if (add) {
          const uint32_t old = *out;
          v0 = bf16lo(old) + round_bf16(v0);
          v1 = bf16hi(old) + round_bf16(v1);
        }
        *out = pack_bf16x2(v0, v1);
      }
    }
  }
  __syncthreads();
#pragma unroll
  for (int u = 0; u < (MT * YC + kThreads - 1) / kThreads; ++u) {
    const int q = tid + kThreads * u;
    if (q >= MT * YC) break;
    const int row = q / YC, c = q % YC;
    const int m = m0 + row, n = n0 + 8 * c;
    if (m >= p.M || n >= p.N) continue;
    const int r = row >= YH ? row - YH : row;
    *reinterpret_cast<uint4*>(p.y + (size_t)m * p.ldy + n) =
        *reinterpret_cast<const uint4*>((row >= YH ? yb : ya) + r * YS + y_slot(r, c));
  }
}

int sm_count() {
  static const int sms = [] {
    int d = 0, n = 0;
    cudaGetDevice(&d);
    cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d);
    return n > 0 ? n : 108;
  }();
  return sms;
}

// The tile with the least waves x time of a block. A block's time = start + stages x stage + epilogue, measured per
// tile on an A800 (us; 920 x 12288 outputs, globaltimer inside the kernel): larger tiles pass fewer operand bytes per
// mma (256 x 128 runs its K loop at 95% of the tensor cores' rate, 192 x 64 at 68%) but leave more of the last wave
// idle and have the longer epilogue.
struct TileCost { int tile; float start, stage, stage_s8, epi, epi_add, epi_s8; };
constexpr TileCost kTiles[] = {
    {44, 2.7f, 1.59f, 1.65f, 4.4f, 9.8f, 8.7f}, {34, 2.3f, 1.25f, 1.30f, 3.6f, 5.3f, 6.8f},
    {43, 2.3f, 1.34f, 1.40f, 3.5f, 6.0f, 7.0f}, {33, 2.1f, 1.04f, 1.07f, 2.8f, 4.1f, 5.3f},
    {42, 2.2f, 1.12f, 1.13f, 2.3f, 3.5f, 4.8f}, {32, 1.8f, 0.82f, 0.82f, 1.9f, 2.7f, 3.7f}};

int plan(int M, int N, int stages, bool s8, bool add, int* tm, int* tn) {
  const int sms = sm_count();
  float best = -1.f;
  int pick = 44;
  for (const TileCost& t : kTiles) {
    const int MT = 64 * (t.tile / 10), NT = 32 * (t.tile % 10);
    const long blocks = (long)((M + MT - 1) / MT) * ((N + NT - 1) / NT);
    const float block = t.start + stages * (s8 ? t.stage_s8 : t.stage) + (s8 ? t.epi_s8 : add ? t.epi_add : t.epi);
    const float cost = (float)((blocks + sms - 1) / sms) * block;
    if (best < 0.f || cost < best) { best = cost; pick = t.tile; }
  }
  const int MT = 64 * (pick / 10), NT = 32 * (pick % 10);
  *tm = (M + MT - 1) / MT;
  *tn = (N + NT - 1) / NT;
  return pick;
}

template <int MW, int NB, bool S8>
int launch(const Gemm& p, int tn, cudaStream_t s) {
  constexpr int bytes = Tile<MW, NB, S8>::BYTES;
  static bool attr = false;
  if (!attr) {
    if (cudaFuncSetAttribute(gemm_kernel<MW, NB, S8>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess)
      return 6;
    attr = true;
  }
  return rc_of(launch_k(gemm_kernel<MW, NB, S8>, dim3(p.tm * tn), dim3(kThreads), bytes, s, 0, p));
}

template <bool S8>
int run(Gemm& p, int tile, cudaStream_t s) {
  int tn;
  if (!tile) {
    tile = plan(p.M, p.N, p.K / kStageB, S8, p.epi == FRT_HY_EPI_ADD, &p.tm, &tn);
  } else {
    const int MT = 64 * (tile / 10), NT = 32 * (tile % 10);
    if (tile / 10 < 3 || tile / 10 > 4 || tile % 10 < 2 || tile % 10 > 4) return 1;
    p.tm = (p.M + MT - 1) / MT;
    tn = (p.N + NT - 1) / NT;
  }
  switch (tile) {
    case 44: return launch<4, 8, S8>(p, tn, s);
    case 43: return launch<4, 6, S8>(p, tn, s);
    case 42: return launch<4, 4, S8>(p, tn, s);
    case 34: return launch<3, 8, S8>(p, tn, s);
    case 33: return launch<3, 6, S8>(p, tn, s);
    case 32: return launch<3, 4, S8>(p, tn, s);
  }
  return 1;
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

extern "C" int frt_hy_gemm_plan(int M, int N, int K, int s8, int epilogue, int* blocks) {
  int tm, tn;
  const int t = plan(M, N, (s8 ? K : 2 * K) / kStageB, s8 != 0, epilogue == FRT_HY_EPI_ADD, &tm, &tn);
  if (blocks) *blocks = tm * tn;
  return t;
}

extern "C" int frt_hy_gemm_bf16(const frt_hy_gemm_bf16_args* a, cudaStream_t s) {
  if (a->M < 1 || a->N < 8 || a->N % 8 || a->K < 64 || a->K % 64 || a->ldx % 8 || a->ldy % 8 ||
      (reinterpret_cast<uintptr_t>(a->x) & 15) || (reinterpret_cast<uintptr_t>(a->w) & 15) ||
      (reinterpret_cast<uintptr_t>(a->y) & 15) ||
      (a->epilogue != FRT_HY_EPI_BF16 && a->epilogue != FRT_HY_EPI_ADD))
    return 1;
  Gemm p{(const unsigned char*)a->x, (const unsigned char*)a->w, (__nv_bfloat16*)a->y, a->scale, 2 * a->ldx, a->ldy,
         a->M, a->N, 2 * a->K, 1, a->epilogue, (const __nv_bfloat16*)a->bias, nullptr, nullptr, nullptr, nullptr,
         nullptr};
  return run<false>(p, a->tile, s);
}

extern "C" int frt_hy_gemm_s8(const frt_hy_gemm_s8_args* a, cudaStream_t s) {
  if (a->M < 1 || a->N < 8 || a->N % 8 || a->K < kStageB || a->K % kStageB || a->ldx % 16 || a->ldy % 8 ||
      (reinterpret_cast<uintptr_t>(a->xq) & 15) || (reinterpret_cast<uintptr_t>(a->wq) & 15) ||
      (reinterpret_cast<uintptr_t>(a->y) & 15) || !a->xs || !a->ws ||
      (a->epilogue != FRT_HY_EPI_BF16 && a->epilogue != FRT_HY_EPI_ADD))
    return 1;
  if (a->xo && (!a->wo || !a->xos || !a->wos || (reinterpret_cast<uintptr_t>(a->xo) & 15) ||
                (reinterpret_cast<uintptr_t>(a->wo) & 15)))
    return 1;
  Gemm p{(const unsigned char*)a->xq, (const unsigned char*)a->wq, (__nv_bfloat16*)a->y, a->ws, a->ldx, a->ldy,
         a->M, a->N, a->K, 1, a->epilogue, nullptr, a->xs, (const unsigned char*)a->xo, (const unsigned char*)a->wo,
         a->xos, a->wos};
  return run<true>(p, a->tile, s);
}
