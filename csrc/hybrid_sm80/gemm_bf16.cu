// SPDX-License-Identifier: Apache-2.0
//
// Long-row GEMM on the SM80 BF16 tensor cores: y[M][N] = epilogue(x[M][K] . w[N][K]^T).
//
// SM 8.0 has no FP8 / FP4 tensor-core format, so long rows multiply the weight's exact BF16 image by BF16 activations
// (the weight-only reading of the checkpoint, as the rows GEMM gives for 16 rows or fewer). The tensor cores are the
// bound (A800: one mma.m16n8k16 per 2.06 cycles per SM, 303 TFLOP/s; L2 feeds 4.9 TB/s), so the kernel is laid out
// to keep every SM issuing:
//
// * a block is 8 warps, each with a 64-row (MW x 16) by NB x 8-column tile of accumulators (at MW 4, NB 8: 128 FP32
//   per thread, 256 x 128 outputs per block): the larger the warp tile, the fewer operand bytes pass through shared
//   memory per mma (128 bytes at 64 x 64);
// * the grid is sized to whole waves over the SMs: the tile (MW 3..4, NB 4 / 6 / 8) with the least waves x tile area
//   is taken per shape (e.g. 920 x 4096 outputs: 5 x 43 blocks of 192 x 96 = 2 waves on 108 SMs, where 4 x 32 blocks
//   of 256 x 128 would leave 88 SMs idle in a second wave). No K split: one FP32 accumulator per output, k ascending;
// * operands come through cp.async into shared memory, 64 k per stage, 3 stages in flight, a row's eight 16-byte
//   chunks permuted by its index so that ldmatrix reads eight rows without bank conflicts; blocks walk m fastest, so
//   the blocks of a weight strip run together and read it from L2;
// * a warp's stream is mma after mma: the fragments of the next 16-k step are loaded (ldmatrix) between the mma of the
//   current one into a second register set, and the cp.async of the stage three ahead are spread between the mma of
//   a stage's last step, so nothing but the stage barrier sits between two mma batches.
//
// Epilogue: scale[n] (FP32, segment and per-row scales of the weight) times the accumulator, rounded to BF16 once
// (FRT_HY_EPI_BF16) or added to y as the rows GEMM does, y = bf16(y + bf16(acc * scale)) (FRT_HY_EPI_ADD).
#include <algorithm>

#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/hybrid_sm120.h"
#include "hybrid_sm120/launch.cuh"
#include "hybrid_sm80/hybrid_sm80.h"

namespace frt_hybrid {
namespace {

constexpr int kWarps = 8, kThreads = kWarps * 32;
constexpr int kStageK = 64;                 // k per stage: a row of a stage is 128 bytes = 8 chunks of 16
constexpr int kStages = 3;

struct Gemm {
  const __nv_bfloat16* x;
  const __nv_bfloat16* w;
  __nv_bfloat16* y;
  const float* scale;
  int ldx, ldy, M, N, K, tm, epi;
};

// MW: 16-row fragments per warp along M (4 warps along M); NB: 8-column fragments per warp along N (2 warps along N)
template <int MW, int NB>
__global__ void __launch_bounds__(kThreads, 1) gemm_bf16_kernel(const Gemm p) {
  constexpr int MT = 4 * MW * 16, NT = 2 * NB * 8;    // block tile: rows x columns
  constexpr int AB = MT * 128, BB = NT * 128;         // bytes of a stage: x rows, w rows
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int bm = blockIdx.x % p.tm, bn = blockIdx.x / p.tm;
  const int m0 = bm * MT, n0 = bn * NT;
  const int stages = p.K / kStageK;

  // Operand chunk slots: a thread loads chunk (tid & 7) of rows (tid >> 3) + 32 c; chunk c of row r sits at
  // r * 128 + ((c ^ (r & 7)) << 4), so the eight rows one ldmatrix reads (stride 128 bytes = all 32 banks) take eight
  // different chunk slots. Rows past the end repeat the last row (their outputs are not stored).
  constexpr int SB = AB + BB;                      // bytes of a stage
  constexpr int CA = MT / 32, C = MT / 32 + NT / 32;   // cp.async per thread and stage: x rows, all
  constexpr int L = MW + NB / 2, Q = MW * NB;      // ldmatrix and mma per warp and 16-k step
  const int lr = tid >> 3, lc = tid & 7;
  const int slot = (lc ^ (lr & 7)) << 4;
  // load c of stage `st` (clamped to the last one: a stage past the end refills a free buffer with valid bytes)
  auto cp = [&](unsigned char* buf, int st, int c) {
    const int k0 = min(st, stages - 1) * kStageK + 8 * lc;
    if (c < CA) {
      const int r = lr + 32 * c;
      cp_async16(buf + r * 128 + slot, p.x + (unsigned)(min(m0 + r, p.M - 1) * p.ldx + k0));
    } else {
      const int r = lr + 32 * (c - CA);
      cp_async16(buf + AB + r * 128 + slot, p.w + (unsigned)(min(n0 + r, p.N - 1) * p.K + k0));
    }
  };

  float acc[MW][NB][4];
#pragma unroll
  for (int i = 0; i < MW; ++i)
#pragma unroll
    for (int j = 0; j < NB; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;

  // this warp's tile inside the block, and this lane's row inside an ldmatrix (matrix = lane / 8)
  const int wr = (warp >> 1) * (MW * 16), wc = (warp & 1) * (NB * 8);
  const int mat = lane >> 3, rr = lane & 7;
  const int a_lane = (wr + rr + 8 * (mat & 1)) * 128, b_lane = AB + (wc + rr + 8 * (mat >> 1)) * 128;
  uint32_t a[2][MW][4], b[2][NB][2];   // two register sets of fragments: the step being multiplied, the next one
  // fragment load q of step kk of the stage at `st` into `set`: q < MW the 16-row x fragment q -- matrices (rows 0-7,
  // k 0-7), (8-15, 0-7), (0-7, 8-15), (8-15, 8-15); else the pair of 8-column w fragments 2 (q - MW) -- (n 0-7, k 0-7),
  // (0-7, 8-15), (8-15, 0-7), (8-15, 8-15)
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
  // the mma of the fragments in `set`; between them the loads of step kk of the stage at `nx` into the other set and,
  // with `ibuf`, the cp.async of stage `ist` into that buffer
  auto step = [&](int set, const unsigned char* nx, int kk, unsigned char* ibuf, int ist) {
#pragma unroll
    for (int q = 0; q < Q; ++q) {
      mma_bf16_16816(acc[q / NB][q % NB], a[set][q / NB], b[set][q % NB][0], b[set][q % NB][1]);
      if (q % (Q / L) == 0 && q / (Q / L) < L) load(set ^ 1, nx, kk, q / (Q / L));
      if (ibuf && q % (Q / C) == 0 && q / (Q / C) < C) cp(ibuf, ist, q / (Q / C));
    }
  };

  unsigned char* st = smem;            // the buffers of stages s, s + 1, s + 2
  unsigned char* st1 = smem + SB;
  unsigned char* st2 = smem + 2 * SB;
#pragma unroll
  for (int t = 0; t < kStages; ++t) {
#pragma unroll
    for (int c = 0; c < C; ++c) cp(smem + t * SB, t, c);
    cp_async_commit();
  }
  cp_async_wait<kStages - 1>();
  __syncthreads();
#pragma unroll
  for (int q = 0; q < L; ++q) load(0, st, 0, q);
  for (int s = 0; s < stages; ++s) {
    step(0, st, 1, nullptr, 0);
    step(1, st, 2, nullptr, 0);
    step(0, st, 3, nullptr, 0);
    // every warp holds the stage's last fragments: its buffer is free for stage s + 3; stage s + 1 has arrived
    cp_async_wait<kStages - 2>();
    __syncthreads();
    step(1, st1, 0, st, s + kStages);
    cp_async_commit();
    unsigned char* t = st;
    st = st1; st1 = st2; st2 = t;
  }

  // epilogue: accumulator (i, j): rows g, g + 8 of fragment i, columns 2t, 2t + 1 of fragment j
  const int g = lane >> 2, t2 = (lane & 3) * 2;
#pragma unroll
  for (int j = 0; j < NB; ++j) {
    const int n = n0 + wc + 8 * j + t2;
    if (n >= p.N) continue;
    float s0 = 1.f, s1 = 1.f;
    if (p.scale) { s0 = p.scale[n]; s1 = p.scale[n + 1]; }
#pragma unroll
    for (int i = 0; i < MW; ++i) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int m = m0 + wr + 16 * i + g + 8 * h;
        if (m >= p.M) continue;
        uint32_t* out = reinterpret_cast<uint32_t*>(p.y + (size_t)m * p.ldy + n);
        float v0 = acc[i][j][2 * h] * s0, v1 = acc[i][j][2 * h + 1] * s1;
        if (p.epi == FRT_HY_EPI_ADD) {
          const uint32_t old = *out;
          v0 = bf16lo(old) + round_bf16(v0);
          v1 = bf16hi(old) + round_bf16(v1);
        }
        *out = pack_bf16x2(v0, v1);
      }
    }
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

// the tile with the least waves x tile area (time of a wave ~ its tile's area); ties: the larger tile (fewer bytes per
// product)
int plan(int M, int N, int* tm, int* tn) {
  const int sms = sm_count();
  long best = -1;
  int pick = 44;
  for (int mw = 4; mw >= 3; --mw)
    for (int nw = 4; nw >= 2; --nw) {
      const int MT = 64 * mw, NT = 32 * nw;
      const long blocks = (long)((M + MT - 1) / MT) * ((N + NT - 1) / NT);
      const long cost = ((blocks + sms - 1) / sms) * mw * nw;
      if (best < 0 || cost < best) { best = cost; pick = 10 * mw + nw; }
    }
  const int MT = 64 * (pick / 10), NT = 32 * (pick % 10);
  *tm = (M + MT - 1) / MT;
  *tn = (N + NT - 1) / NT;
  return pick;
}

template <int MW, int NB>
int launch(const Gemm& p, int tn, cudaStream_t s) {
  constexpr int bytes = kStages * (4 * MW * 16 + 2 * NB * 8) * 128;
  static bool attr = false;
  if (!attr) {
    if (cudaFuncSetAttribute(gemm_bf16_kernel<MW, NB>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess)
      return 6;
    attr = true;
  }
  return rc_of(launch_k(gemm_bf16_kernel<MW, NB>, dim3(p.tm * tn), dim3(kThreads), bytes, s, 0, p));
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

extern "C" int frt_hy_gemm_bf16_plan(int M, int N, int* blocks) {
  int tm, tn;
  const int t = plan(M, N, &tm, &tn);
  if (blocks) *blocks = tm * tn;
  return t;
}

extern "C" int frt_hy_gemm_bf16(const frt_hy_gemm_bf16_args* a, cudaStream_t s) {
  if (a->M < 1 || a->N < 2 || (a->N & 1) || a->K < kStageK || a->K % kStageK || a->ldx % 8 || (a->ldy & 1) ||
      (reinterpret_cast<uintptr_t>(a->x) & 15) || (reinterpret_cast<uintptr_t>(a->w) & 15) ||
      (a->epilogue != FRT_HY_EPI_BF16 && a->epilogue != FRT_HY_EPI_ADD))
    return 1;
  Gemm p{(const __nv_bfloat16*)a->x, (const __nv_bfloat16*)a->w, (__nv_bfloat16*)a->y, a->scale, a->ldx, a->ldy,
         a->M, a->N, a->K, 1, a->epilogue};
  int tn, tile = a->tile;
  if (!tile) {
    tile = plan(a->M, a->N, &p.tm, &tn);
  } else {
    const int MT = 64 * (tile / 10), NT = 32 * (tile % 10);
    if (tile / 10 < 3 || tile / 10 > 4 || tile % 10 < 2 || tile % 10 > 4) return 1;
    p.tm = (a->M + MT - 1) / MT;
    tn = (a->N + NT - 1) / NT;
  }
  switch (tile) {
    case 44: return launch<4, 8>(p, tn, s);
    case 43: return launch<4, 6>(p, tn, s);
    case 42: return launch<4, 4>(p, tn, s);
    case 34: return launch<3, 8>(p, tn, s);
    case 33: return launch<3, 6>(p, tn, s);
    case 32: return launch<3, 4>(p, tn, s);
  }
  return 1;
}
