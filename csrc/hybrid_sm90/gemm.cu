// SPDX-License-Identifier: Apache-2.0
//
// Long-row GEMMs on the SM 9.0 tensor cores: y[M][N] = epilogue(x[M][K] . w[N][K]^T) on warpgroup MMA, the operands
// and the output moved by TMA: the BF16 and INT8 GEMMs of csrc/hybrid_sm80/gemm.cu (the same operands, epilogues and
// bits) and an FP8 one.
//
// What an H100 gives (132 SMs, measured): wgmma multiplies 981 TFLOP/s in BF16, 1906 in FP8 and 2027 TOP/s in INT8
// when its operands sit in shared memory (mma.sync: 660 in BF16, 1344 in INT8); TMA moves 3.2 TB/s from DRAM and up
// to 11 TB/s from L2 into the SMs. What binds a GEMM is shared memory itself: about 155 bytes per ns pass through
// an SM's shared memory, the operands wgmma reads (64 rows and `columns` rows of 32 bytes per instruction) and the
// bytes TMA writes together. A block of a rows x b columns moves 2 / b + 1 / 64 + 1 / a bytes through it per 8-bit
// product, so the tile is as large as the register file allows and the K loop still runs at about 70% of the
// multipliers' rate (1160 ns per stage at 192 x 256, 833 with the operands at rest):
//
// * a block is 1 to 3 warpgroups, each 64 rows of x against the same `columns` (128 / 192 / 256) rows of w: at
//   192 x 256 a thread holds 128 accumulators (384 threads: 168 registers each; a warp set aside for the copies
//   would leave 128);
// * a stage is 128 bytes of each row (64 BF16 or 128 8-bit elements, four wgmma of 64 x columns), two TMA boxes into
//   one of 3 buffers; the boxes are written with a row's 16-byte chunks permuted by its index (SWIZZLE_128B), which
//   is what wgmma reads. One thread issues the copies between its group's batches, a stage when the one before it
//   arrived; a batch stays in flight while the next stage's barrier is awaited;
// * blocks walk the rows fastest, so the blocks of a strip of w run together and read it from L2; the tile is the one
//   with the least waves x block time for the shape (plan below);
// * the epilogue reads nothing from global memory: its vectors come by cp.async and the second INT8 group's rows by
//   TMA when the block starts, the old output tile (FRT_HY_EPI_ADD) by TMA into the buffers the last stages leave;
//   the results are formed in shared memory (64-column boxes in the same permuted layout: a warp's stores land in 32
//   banks) and leave as TMA boxes, each as soon as it is complete -- rows and columns past the tensor are not
//   written.
//
// INT8 (frt_hy_gemm90_s8): the integer sums and the FP32 operations of frt_hy_gemm_s8, bit for bit; the second group
// (32 channels) is one mma.sync per 16 x 8 outputs in the epilogue, as there. BF16 (frt_hy_gemm90_bf16): one FP32
// accumulator per output, 16-element steps in ascending k -- wgmma sums a step as mma.sync does: the SM80 kernel's
// bits. FP8 (frt_hy_gemm90_e4m3): E4M3 x E4M3, one FP32 accumulator per output in 32-element steps, times the row
// scales of both operands: an FP8 checkpoint's own codes against activations quantized per row
// (csrc/hybrid_sm90/quant_e4m3.cu). The FP8 multipliers sum a step in fixed point aligned to its largest product: a
// product about 2^13 times smaller than that one is dropped (448 x 448 next to 1; the same products in another step
// are summed exactly) -- the card's arithmetic, the same for every FP8 GEMM on it.
#include <algorithm>
#include <type_traits>

#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/hybrid_sm120.h"
#include "hybrid_sm120/launch.cuh"
#include "hybrid_sm90/hybrid_sm90.h"
#include "hybrid_sm90/tma.cuh"
#include "hybrid_sm90/wgmma.cuh"

namespace frt_hybrid {
namespace {

constexpr int kStageB = 128;   // bytes of a row per stage = 4 wgmma steps
constexpr int kS = 3;          // stage buffers
enum { kBf16 = 0, kS8 = 1, kE4m3 = 2 };

struct Gemm90 {
  const float* scale;          // BF16: [N] or null. INT8: [N] weight row scales (times the weight's own scales)
  int M, N, K;                 // K in bytes
  int tm, epi, two;            // two: INT8 with the second group
  const __nv_bfloat16* bias;   // BF16: [N] or null
  const float* xs;             // INT8: [M] activation row scales
  const float* xos;            // INT8: [M], [N] the second group's scales
  const float* wos;
};


__device__ __forceinline__ void mma_s8_16832(int c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <int FMT, int N, typename T>
__device__ __forceinline__ void wg(T* d, uint64_t a, uint64_t b) {
  if constexpr (FMT == kBf16) {
    if constexpr (N == 128) wg_bf16_128(d, a, b, 1);
    else if constexpr (N == 192) wg_bf16_192(d, a, b, 1);
    else wg_bf16_256(d, a, b, 1);
  } else if constexpr (FMT == kS8) {
    if constexpr (N == 128) wg_s8_128(d, a, b, 1);
    else if constexpr (N == 192) wg_s8_192(d, a, b, 1);
    else wg_s8_256(d, a, b, 1);
  } else {
    if constexpr (N == 128) wg_e4m3_128(d, a, b, 1);
    else if constexpr (N == 192) wg_e4m3_192(d, a, b, 1);
    else wg_e4m3_256(d, a, b, 1);
  }
}

// G warpgroups (64 rows of x each) x N columns (rows of w)
template <int G, int N, int FMT>
struct Cfg {
  static constexpr int MT = 64 * G, NT = N, CW = 4 * G, CT = 128 * G, THREADS = CT;
  static constexpr int AB = MT * 128, BB = NT * 128, SB = AB + BB;   // bytes of a stage: x rows, w rows
  static constexpr int YB = MT * 128, YBOX = NT / 64;                // an output box: MT rows x 64 columns
  static constexpr int YPS = SB / YB;                                // boxes in a stage buffer
  // per-column and per-row vectors of the epilogue (FP32 scale [NT], wos [NT], xs [MT], xos [MT]; BF16 bias [NT])
  static constexpr int V_SCALE = 0, V_WOS = 4 * NT, V_XS = 8 * NT, V_XOS = 8 * NT + 4 * MT, V_BIAS = 8 * NT + 8 * MT;
  static constexpr int VB = (10 * NT + 8 * MT + 15) / 16 * 16;
  static constexpr int GB = FMT == kS8 ? (MT + NT) * 32 : 0;        // the second INT8 group's rows: x, then w
  static constexpr int BARS = 2 * kS + 1;                           // full, empty per buffer; the second group's
  static constexpr int BYTES = kS * SB + GB + VB + 8 * BARS + 1024; // (+ the alignment of the stage buffers)
  static_assert(2 * YPS >= YBOX, "the output tile fits in two stage buffers");
};

template <int G, int N, int FMT>
__global__ void __launch_bounds__(Cfg<G, N, FMT>::THREADS, 1)
gemm90_kernel(const __grid_constant__ CUtensorMap tx, const __grid_constant__ CUtensorMap tw,
              const __grid_constant__ CUtensorMap ty, const __grid_constant__ CUtensorMap txo,
              const __grid_constant__ CUtensorMap two_, const Gemm90 p) {
  using C = Cfg<G, N, FMT>;
  constexpr int MT = C::MT, NT = C::NT, AB = C::AB, SB = C::SB, YB = C::YB, CT = C::CT;
  extern __shared__ __align__(16) unsigned char raw[];
  unsigned char* const sm =
      reinterpret_cast<unsigned char*>((reinterpret_cast<uintptr_t>(raw) + 1023) & ~uintptr_t(1023));
  unsigned char* const gb = sm + kS * SB;
  unsigned char* const vec = gb + C::GB;
  const uint32_t full0 = smem_u32(vec + C::VB), empty0 = full0 + 8 * kS, gbar = empty0 + 8 * kS;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int bm = blockIdx.x % p.tm, bn = blockIdx.x / p.tm;
  const int m0 = bm * MT, n0 = bn * NT;
  const int stages = p.K / kStageB;
  const bool add = p.epi == FRT_HY_EPI_ADD;
  const bool two = FMT == kS8 && p.two;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < kS; ++s) {
      mbar_init(full0 + 8 * s, 1);
      mbar_init(empty0 + 8 * s, C::CW);
    }
    mbar_init(gbar, 1);
    mbar_init_fence();
  }
  __syncthreads();

  // Stage i (0 <= i < stages) takes buffer i % kS; after them, as the last stages leave their buffers, the two halves
  // of the output tile (stages, stages + 1: its old values with FRT_HY_EPI_ADD). Phase i / kS of a buffer's barriers
  // belongs to (virtual) stage i.
  unsigned char* const yh0 = sm + (stages % kS) * SB;
  unsigned char* const yh1 = sm + ((stages + 1) % kS) * SB;

  // (Virtual) stage i into its buffer, called by every lane of warp 0 (lane 0 issues): there is no warp set aside
  // for the copies -- with one, 3 groups x 256 columns do not fit the register file -- so warp 0 issues a stage's two
  // boxes between its wgmma batches. One stage is on its way at a time, the next issued when it arrived: L2 feeds an
  // SM fastest with about 64 KB outstanding (85 to 90 bytes per ns; 60 with more than 90 KB), and a stage that
  // arrived waits in the third buffer, so the request's latency is hidden all the same.
  auto issue = [&](int i) {
    const int slot = i % kS;
    unsigned char* const buf = sm + slot * SB;
    const uint32_t fb = full0 + 8 * slot;
    if (i >= kS) mbar_wait(empty0 + 8 * slot, ((i / kS) - 1) & 1);
    if (lane != 0) return;
    if (i < stages) {
      mbar_expect_tx(fb, SB);
      tma_load(smem_u32(buf), &tx, i * kStageB, m0, fb);
      tma_load(smem_u32(buf + AB), &tw, i * kStageB, n0, fb);
    } else {
      const int b0 = (i - stages) * C::YPS, b1 = min(C::YBOX, b0 + C::YPS);
      if (add && b1 > b0) {
        mbar_expect_tx(fb, (b1 - b0) * YB);
        for (int b = b0; b < b1; ++b) tma_load(smem_u32(buf + (b - b0) * YB), &ty, 2 * n0 + 128 * b, m0, fb);
      } else {
        mbar_arrive(fb);
      }
    }
  };
  if (warp == 0) {
    issue(0);
    if (two && lane == 0) {      // the second group's rows: read in the epilogue, on their way from the start
      mbar_expect_tx(gbar, (MT + NT) * 32);
      tma_load(smem_u32(gb), &txo, 0, m0, gbar);
      tma_load(smem_u32(gb + MT * 32), &two_, 0, n0, gbar);
    }
  }
  {
    // The epilogue's vectors, 4 bytes each: they are in shared memory long before the K loop ends.
    for (int i = tid; i < NT; i += CT) {
      if (p.scale) cp_async4(vec + C::V_SCALE + 4 * i, p.scale + min(n0 + i, p.N - 1));
      if (two) cp_async4(vec + C::V_WOS + 4 * i, p.wos + min(n0 + i, p.N - 1));
    }
    if constexpr (FMT != kBf16) {
      for (int i = tid; i < MT; i += CT) {
        cp_async4(vec + C::V_XS + 4 * i, p.xs + min(m0 + i, p.M - 1));
        if (two) cp_async4(vec + C::V_XOS + 4 * i, p.xos + min(m0 + i, p.M - 1));
      }
    } else {
      if (p.bias)
        for (int i = tid; i < NT / 2; i += CT) cp_async4(vec + C::V_BIAS + 4 * i, p.bias + min(n0 + 2 * i, p.N - 2));
    }
    cp_async_commit();

    typename std::conditional<FMT == kS8, int, float>::type acc[N / 2];
#pragma unroll
    for (int i = 0; i < N / 2; ++i) acc[i] = 0;
    const int grp = warp >> 2;                       // this warp's group: rows 64 grp ... of the tile
    for (int i = 0; i < stages; ++i) {
      const int slot = i % kS;
      const uint32_t buf = smem_u32(sm + slot * SB);
      mbar_wait(full0 + 8 * slot, (i / kS) & 1);
      if (warp == 0) issue(i + 1);                   // (its buffer: stage i - 2's, every warp is through with it)
      wg_fence();
#pragma unroll
      for (int k = 0; k < 4; ++k)
        wg<FMT, N>(acc, wg_desc(buf + grp * (64 * 128) + 32 * k), wg_desc(buf + AB + 32 * k));
      wg_commit();
      if (i > 0) {                                   // the batch before this one is through: its buffer is free
        wg_wait<1>();
        if (lane == 0) mbar_arrive(empty0 + 8 * ((i - 1) % kS));
      }
    }
    wg_wait<0>();
    if (lane == 0) mbar_arrive(empty0 + 8 * ((stages - 1) % kS));

    cp_async_wait_all();
    mbar_wait(full0 + 8 * (stages % kS), (stages / kS) & 1);
    if (warp == 0) issue(stages + 1);
    mbar_wait(full0 + 8 * ((stages + 1) % kS), ((stages + 1) / kS) & 1);
    if (two) mbar_wait(gbar, 0);
    __syncthreads();                                 // every thread's vectors have arrived

    // Accumulator 4 j + 2 h + c of a lane: row 16 (warp % 4) + lane / 4 + 8 h of its group, column 8 j + 2 (lane % 4)
    // + c. The values go to the output boxes in shared memory (over the old values with FRT_HY_EPI_ADD); a box
    // (64 columns) leaves as soon as every warp wrote its part. Shared memory is touched as few times as the values
    // allow (its accesses, not the arithmetic, are what the epilogue takes): the row scales sit in registers, a pair
    // of column scales is one 8-byte load.
    const int g = lane >> 2, t = lane & 3;
    const int wrow = grp * 64 + (warp & 3) * 16;     // this warp's 16 rows inside the tile
    const float* const v_scale = reinterpret_cast<const float*>(vec + C::V_SCALE);
    uint32_t af[4] = {0, 0, 0, 0}, bt[4] = {0, 0, 0, 0};
    float xs[2] = {1.f, 1.f}, xo[2] = {0.f, 0.f};
    if constexpr (FMT != kBf16) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        xs[h] = reinterpret_cast<const float*>(vec + C::V_XS)[wrow + g + 8 * h];
        if (two) xo[h] = reinterpret_cast<const float*>(vec + C::V_XOS)[wrow + g + 8 * h];
      }
    }
    if constexpr (FMT == kS8) {
      // the second group's x fragment of the warp's 16 rows: matrices (rows 0-7, bytes 0-15), (8-15, 0-15),
      // (0-7, 16-31), (8-15, 16-31)
      if (two) ldmatrix_x4(af, gb + (wrow + (lane & 7) + 8 * ((lane >> 3) & 1)) * 32 + 16 * (lane >> 4));
    }
#pragma unroll
    for (int j = 0; j < N / 8; ++j) {
      const int col = 8 * j + 2 * t;                 // column pair inside the tile
      float2 sc = make_float2(1.f, 1.f);
      if (p.scale) sc = *reinterpret_cast<const float2*>(v_scale + col);
      float2 e = make_float2(0.f, 0.f);              // BF16: bias; INT8: the second group's weight scales
      int o[4] = {0, 0, 0, 0};
      if constexpr (FMT == kS8) {
        if (two) {
          // w fragments of columns 8 j .. 8 j + 15: (n 0-7, bytes 0-15), (0-7, 16-31), (8-15, 0-15), (8-15, 16-31)
          if ((j & 1) == 0)
            ldmatrix_x4(bt, gb + MT * 32 + (8 * j + (lane & 7) + 8 * (lane >> 4)) * 32 + 16 * ((lane >> 3) & 1));
          e = *reinterpret_cast<const float2*>(vec + C::V_WOS + 4 * col);
          mma_s8_16832(o, af, bt[2 * (j & 1)], bt[2 * (j & 1) + 1]);
        }
      } else if constexpr (FMT == kBf16) {
        if (p.bias) {
          const uint32_t bb = *reinterpret_cast<const uint32_t*>(vec + C::V_BIAS + 2 * col);
          e = make_float2(bf16lo(bb), bf16hi(bb));
        }
      }
      unsigned char* const box = (j / 8 < C::YPS ? yh0 + (j / 8) * YB : yh1 + (j / 8 - C::YPS) * YB);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int row = wrow + g + 8 * h;            // row inside the tile
        uint32_t* out = reinterpret_cast<uint32_t*>(box + row * 128 + (((j & 7) ^ (row & 7)) << 4) + 4 * t);
        float v0, v1;
        if constexpr (FMT == kS8) {
          // v = float(acc) * (xs[m] * ws[n]) + float(acc of the second group) * (xos[m] * wos[n]), each operation
          // rounded on its own (no contraction)
          v0 = __fmul_rn((float)acc[4 * j + 2 * h], __fmul_rn(xs[h], sc.x));
          v1 = __fmul_rn((float)acc[4 * j + 2 * h + 1], __fmul_rn(xs[h], sc.y));
          if (two) {
            v0 = __fadd_rn(v0, __fmul_rn((float)o[2 * h], __fmul_rn(xo[h], e.x)));
            v1 = __fadd_rn(v1, __fmul_rn((float)o[2 * h + 1], __fmul_rn(xo[h], e.y)));
          }
        } else if constexpr (FMT == kE4m3) {
          // v = acc * (xs[m] * ws[n]), each operation rounded on its own
          v0 = __fmul_rn(acc[4 * j + 2 * h], __fmul_rn(xs[h], sc.x));
          v1 = __fmul_rn(acc[4 * j + 2 * h + 1], __fmul_rn(xs[h], sc.y));
        } else {
          v0 = acc[4 * j + 2 * h] * sc.x; v1 = acc[4 * j + 2 * h + 1] * sc.y;
          if (p.bias) { v0 += e.x; v1 += e.y; }      // a linear layer: bf16(acc * scale + bias)
        }
        if (add) {
          const uint32_t old = *out;
          v0 = bf16lo(old) + round_bf16(v0);
          v1 = bf16hi(old) + round_bf16(v1);
        }
        *out = pack_bf16x2(v0, v1);
      }
      if ((j & 7) == 7) {                            // box j / 8 is complete
        tma_fence();
        __syncthreads();
        if (tid == 0 && n0 + 8 * (j - 7) < p.N) tma_store(&ty, 2 * n0 + 128 * (j / 8), m0, smem_u32(box));
      }
    }
  }
  if (tid == 0) {
    tma_store_commit();
    tma_store_wait();
  }
}

int sm_count() {
  static const int sms = [] {
    int d = 0, n = 0;
    cudaGetDevice(&d);
    cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d);
    return n > 0 ? n : 132;
  }();
  return sms;
}

// The tile with the least waves x time of a block, from what was measured on an H100 (block timers inside the
// kernel): a block takes its start (the first stage's way from L2), per stage the larger of what the multipliers need
// (0.27 ns per column and wgmma per SM) and what shared memory passes (155 bytes per ns: the operands wgmma reads --
// 4 x groups x (64 + columns) x 32 bytes -- and the stage TMA writes), and its epilogue (by outputs; the INT8 one
// with its second group costs twice the BF16 one). The grid runs in waves over the SMs, so a tile that fills a wave
// beats a larger one that leaves SMs idle (917 x 4096 outputs: 80 blocks of 192 x 256 use 80 of 132 SMs, 128 blocks
// of 128 x 256 all of them) and one that spills a few blocks into another wave loses to a smaller one.
int plan(int M, int N, int stages, int fmt, int* tm, int* tn) {
  const int sms = sm_count();
  const float epi_full = fmt == kS8 ? 7.4f : fmt == kE4m3 ? 5.0f : 3.7f;   // us at 192 x 256
  float best = -1.f;
  int pick = 3256;
  for (int g = 1; g <= 3; ++g) {
    if (g > 1 && M <= 64 * (g - 1)) break;         // more groups than rows
    for (int c : {256, 192, 128}) {
      const long blocks = (long)((M + 64 * g - 1) / (64 * g)) * ((N + c - 1) / c);
      const float mult = 4.f * g * 0.27f * c;                                             // ns per stage
      const float mem = (4.f * g * (64 + c) * 32 + (64 * g + c) * 128) / 155.f;
      const float block = 1.5f + stages * 1e-3f * (mult > mem ? mult : mem) + epi_full * (64 * g * c) / (192.f * 256.f);
      const float cost = (float)((blocks + sms - 1) / sms) * block;
      if (best < 0.f || cost < best) { best = cost; pick = 1000 * g + c; }
    }
  }
  const int G = pick / 1000, nt = pick % 1000;
  *tm = (M + 64 * G - 1) / (64 * G);
  *tn = (N + nt - 1) / nt;
  return pick;
}

template <int G, int N, int FMT>
int launch(const CUtensorMap* const* maps, const Gemm90& p, int tn, cudaStream_t s) {
  using C = Cfg<G, N, FMT>;
  static bool attr = false;
  if (!attr) {
    if (cudaFuncSetAttribute(gemm90_kernel<G, N, FMT>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::BYTES) !=
        cudaSuccess)
      return 6;
    attr = true;
  }
  return rc_of(launch_k(gemm90_kernel<G, N, FMT>, dim3(p.tm * tn), dim3(C::THREADS), C::BYTES, s, 0, *maps[0],
                        *maps[1], *maps[2], *maps[3], *maps[4], p));
}

// x [M][ldx bytes], w [N][K bytes], y BF16 [M][ldy]; xo / wo [.][32] or null
template <int FMT>
int run(Gemm90& p, int tile, const void* x, long ldx, const void* w, void* y, long ldy, const void* xo,
        const void* wo, cudaStream_t s) {
  int tn;
  if (!tile) {
    tile = plan(p.M, p.N, p.K / kStageB, FMT, &p.tm, &tn);
  } else {
    const int G = tile / 1000, nt = tile % 1000;
    if (G < 1 || G > 3 || (nt != 128 && nt != 192 && nt != 256)) return 1;
    p.tm = (p.M + 64 * G - 1) / (64 * G);
    tn = (p.N + nt - 1) / nt;
  }
  const int G = tile / 1000, nt = tile % 1000;
  const CUtensorMap* maps[5];
  maps[0] = tensor_map(x, p.M, p.K, ldx, 64 * G, 128, true);
  maps[1] = tensor_map(w, p.N, p.K, p.K, nt, 128, true);
  maps[2] = tensor_map(y, p.M, 2L * p.N, 2 * ldy, 64 * G, 128, true);
  maps[3] = p.two ? tensor_map(xo, p.M, 32, 32, 64 * G, 32, false) : maps[0];
  maps[4] = p.two ? tensor_map(wo, p.N, 32, 32, nt, 32, false) : maps[1];
  for (const CUtensorMap* m : maps)
    if (!m) return 1;
#define FRT_GEMM90_CASE(g, n) \
  case 1000 * g + n: return launch<g, n, FMT>(maps, p, tn, s);
  switch (tile) {
    FRT_GEMM90_CASE(1, 128) FRT_GEMM90_CASE(1, 192) FRT_GEMM90_CASE(1, 256)
    FRT_GEMM90_CASE(2, 128) FRT_GEMM90_CASE(2, 192) FRT_GEMM90_CASE(2, 256)
    FRT_GEMM90_CASE(3, 128) FRT_GEMM90_CASE(3, 192) FRT_GEMM90_CASE(3, 256)
  }
#undef FRT_GEMM90_CASE
  return 1;
}

bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15) == 0; }

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

extern "C" int frt_hy_gemm90_plan(int M, int N, int K, int format, int* blocks) {
  int tm, tn;
  const int t = plan(M, N, (format == kBf16 ? 2 * K : K) / kStageB, format, &tm, &tn);
  if (blocks) *blocks = tm * tn;
  return t;
}

extern "C" int frt_hy_gemm90_bf16(const frt_hy_gemm_bf16_args* a, cudaStream_t s) {
  if (a->M < 1 || a->N < 8 || a->N % 8 || a->K < 64 || a->K % 64 || a->ldx % 8 || a->ldy % 8 || !aligned16(a->x) ||
      !aligned16(a->w) || !aligned16(a->y) || (a->epilogue != FRT_HY_EPI_BF16 && a->epilogue != FRT_HY_EPI_ADD))
    return 1;
  Gemm90 p{a->scale, a->M, a->N, 2 * a->K, 1, a->epilogue, 0, (const __nv_bfloat16*)a->bias, nullptr, nullptr, nullptr};
  return run<kBf16>(p, a->tile, a->x, 2L * a->ldx, a->w, a->y, a->ldy, nullptr, nullptr, s);
}

extern "C" int frt_hy_gemm90_e4m3(const frt_hy_gemm_s8_args* a, cudaStream_t s) {
  if (a->M < 1 || a->N < 8 || a->N % 8 || a->K < kStageB || a->K % kStageB || a->ldx % 16 || a->ldy % 8 ||
      !aligned16(a->xq) || !aligned16(a->wq) || !aligned16(a->y) || !a->xs || !a->ws || a->xo || a->wo ||
      (a->epilogue != FRT_HY_EPI_BF16 && a->epilogue != FRT_HY_EPI_ADD))
    return 1;
  Gemm90 p{a->ws, a->M, a->N, a->K, 1, a->epilogue, 0, nullptr, a->xs, nullptr, nullptr};
  return run<kE4m3>(p, a->tile, a->xq, a->ldx, a->wq, a->y, a->ldy, nullptr, nullptr, s);
}

extern "C" int frt_hy_gemm90_s8(const frt_hy_gemm_s8_args* a, cudaStream_t s) {
  if (a->M < 1 || a->N < 8 || a->N % 8 || a->K < kStageB || a->K % kStageB || a->ldx % 16 || a->ldy % 8 ||
      !aligned16(a->xq) || !aligned16(a->wq) || !aligned16(a->y) || !a->xs || !a->ws ||
      (a->epilogue != FRT_HY_EPI_BF16 && a->epilogue != FRT_HY_EPI_ADD))
    return 1;
  if (a->xo && (!a->wo || !a->xos || !a->wos || !aligned16(a->xo) || !aligned16(a->wo))) return 1;
  Gemm90 p{a->ws, a->M, a->N, a->K, 1, a->epilogue, a->xo != nullptr, nullptr, a->xs, a->xos, a->wos};
  return run<kS8>(p, a->tile, a->xq, a->ldx, a->wq, a->y, a->ldy, a->xo, a->wo, s);
}
