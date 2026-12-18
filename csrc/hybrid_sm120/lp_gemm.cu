// SPDX-License-Identifier: Apache-2.0
//
// Low-precision tensor-core GEMM for long rows (prefill): y[M, N] = x[M, K] . W[N, K]^T with W in rows-GEMM units
// (the A fragments of the low-precision mma) and x quantized per row:
//   NVFP4 weights: x -> NVFP4 (E2M1, E4M3 per 16, FP32 per row), mma.m16n8k64 kind::mxf4nvf4 block_scale 4X;
//   FP8 weights:   x -> E4M3 (FP32 per row),                     mma.m16n8k32 kind::f8f6f4.
// The FP32 accumulator is scaled by the weight's per-tensor (segment) or per-row scale and the row's activation
// scale. Same precision class as the checkpoint's W4A4 / W8A8 serving; decode keeps the weight-only path.
//
// Block: 8 warps x 16 output features = 128 features, TOK tokens. Each warp streams its own weight tile (16-byte
// fragments straight to registers, one stage ahead); the activations of TOK tokens go through shared memory in
// 3 cp.async stages of U = 4 units (token rows padded to 9 x 16 bytes, scale rows to 5 words: conflict-free).
#include "hybrid_sm120/common.cuh"
#include "hybrid_sm120/hybrid_sm120.h"
#include "hybrid_sm120/launch.cuh"

#include <cstdlib>

namespace frt_hybrid {
namespace {

constexpr int kWarps = 8;
constexpr int kU = 4;          // units per stage
constexpr int kStages = 2;
constexpr int kRowB = kU * 32 + 16;   // bytes per token row per stage (data + pad)
constexpr int kSfW = kU + 1;          // scale words per token per stage

struct LpParams {
  const uint8_t* w;      // units
  const uint8_t* wsf;    // NVFP4 unit scales
  const uint8_t* xq;     // [M][K/2] (NVFP4) or [M][K] (FP8)
  const uint8_t* xsf;    // [M][K/16] (NVFP4)
  const float* xgs;      // [M]
  int M, N, K;
  void* y;
  int ldy;
  int epilogue;
  int seg_end[4];
  float seg_scale[4];
  const float* row_scale;
};

__device__ __forceinline__ float wscale(const LpParams& p, int row) {
  if (p.row_scale) return p.row_scale[row];
  float s = p.seg_scale[3];
#pragma unroll
  for (int i = 2; i >= 0; --i)
    if (row < p.seg_end[i]) s = p.seg_scale[i];
  return s;
}

__device__ __forceinline__ void mma_fp4(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1, uint32_t sfa,
                                        uint32_t sfb, int tidb) {
  // tidB selects which lane group (lane % 4) provides the B scales of this n-tile
  switch (tidb) {
#define FRT_MMA_FP4(T)                                                                                       \
  case T:                                                                                                    \
    asm volatile(                                                                                            \
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 " \
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};"           \
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])                                                     \
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"((uint16_t)0),          \
          "h"((uint16_t)0), "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)T));                                   \
    break;
    FRT_MMA_FP4(0) FRT_MMA_FP4(1) FRT_MMA_FP4(2) FRT_MMA_FP4(3)
#undef FRT_MMA_FP4
  }
}

__device__ __forceinline__ void mma_fp8(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <int FMT, int TOK>
__global__ void __launch_bounds__(kWarps * 32) lp_gemm_kernel(const __grid_constant__ LpParams p) {
  constexpr int NT = TOK / 8;
  extern __shared__ __align__(16) uint8_t smem[];
  uint8_t* sx = smem;                                         // [kStages][TOK][kRowB]
  uint32_t* ssf = reinterpret_cast<uint32_t*>(smem + kStages * TOK * kRowB);  // [kStages][TOK][kSfW]
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, l = lane & 3;
  const int tok0 = blockIdx.x * TOK;
  const int tile = blockIdx.y * kWarps + warp;
  const int tiles = p.N / 16;
  const bool active = tile < tiles;
  constexpr int UK = FMT == FRT_HY_NVFP4 ? 64 : 32;
  const int units = p.K / UK;
  const int stages = units / kU;
  const int rowbytes = FMT == FRT_HY_NVFP4 ? p.K / 2 : p.K;  // bytes per activation row
  const uint8_t* wt = p.w + ((size_t)(active ? tile : 0) * units) * 512 + lane * 16;
  const uint8_t* wst = FMT == FRT_HY_NVFP4 ? p.wsf + (size_t)(active ? tile : 0) * units * 64 + (l == 1 ? g + 8 : g) * 4
                                           : nullptr;

  auto load_x = [&](int buf, int st) {
    // TOK rows x U units x 32 bytes = TOK * 8 chunks of 16 bytes
    for (int c = threadIdx.x; c < TOK * kU * 2; c += kWarps * 32) {
      const int r = c / (kU * 2), cc = c % (kU * 2);
      const int tok = min(tok0 + r, p.M - 1);
      cp_async16(sx + (buf * TOK + r) * kRowB + cc * 16, p.xq + (size_t)tok * rowbytes + (size_t)st * kU * 32 + cc * 16);
    }
    if constexpr (FMT == FRT_HY_NVFP4) {
      // scales: U units x 4 bytes per token = one 16-byte chunk per token
      for (int r = threadIdx.x; r < TOK; r += kWarps * 32) {
        const int tok = min(tok0 + r, p.M - 1);
        const uint4 v = *reinterpret_cast<const uint4*>(p.xsf + (size_t)tok * (p.K / 16) + st * kU * 4);
        uint32_t* d = ssf + (buf * TOK + r) * kSfW;
        d[0] = v.x; d[1] = v.y; d[2] = v.z; d[3] = v.w;
      }
    }
    asm volatile("cp.async.commit_group;");
  };

  float acc[NT][4];
#pragma unroll
  for (int n = 0; n < NT; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;

  // weights of stage 0 before the dependency wait
  uint4 wq[2][kU];
  uint32_t wsf[2][kU];
#pragma unroll
  for (int u = 0; u < kU; ++u) {
    wq[0][u] = ldg_stream(wt + (size_t)u * 512);
    if constexpr (FMT == FRT_HY_NVFP4) wsf[0][u] = *reinterpret_cast<const uint32_t*>(wst + (size_t)u * 64);
  }
  pdl_wait();
  for (int s = 0; s < kStages - 1 && s < stages; ++s) load_x(s, s);

  for (int st = 0; st < stages; ++st) {
    const int cur = st & 1;
    if (st + 1 < stages) {
#pragma unroll
      for (int u = 0; u < kU; ++u) {
        wq[cur ^ 1][u] = ldg_stream(wt + (size_t)((st + 1) * kU + u) * 512);
        if constexpr (FMT == FRT_HY_NVFP4)
          wsf[cur ^ 1][u] = *reinterpret_cast<const uint32_t*>(wst + (size_t)((st + 1) * kU + u) * 64);
      }
    }
    if (st + kStages - 1 < stages) {
      load_x((st + kStages - 1) % kStages, st + kStages - 1);
      asm volatile("cp.async.wait_group %0;" ::"n"(kStages - 1) : "memory");
    } else {
      asm volatile("cp.async.wait_group 0;" ::: "memory");
    }
    __syncthreads();
    const int buf = st % kStages;
    const uint8_t* xs = sx + (size_t)buf * TOK * kRowB;
    if (active) {
#pragma unroll
      for (int u = 0; u < kU; ++u) {
        const uint32_t a[4] = {wq[cur][u].x, wq[cur][u].y, wq[cur][u].z, wq[cur][u].w};
        if constexpr (FMT == FRT_HY_NVFP4) {
#pragma unroll
          for (int grp = 0; grp < NT / 4; ++grp) {
            // this lane's B scales: token grp*32 + l*8 + g
            const uint32_t sfb = ssf[(buf * TOK + grp * 32 + l * 8 + g) * kSfW + u];
#pragma unroll
            for (int j = 0; j < 4; j += 2) {
              const int n = grp * 4 + j;
              // ldmatrix x4: [n-tile n bytes 0-15 | bytes 16-31 | n-tile n+1 bytes 0-15 | bytes 16-31]
              uint32_t b[4];
              ldmatrix_x4(b, xs + (n * 8 + (lane & 7) + 8 * (lane >> 4)) * kRowB + u * 32 + 16 * ((lane >> 3) & 1));
              mma_fp4(acc[n], a, b[0], b[1], wsf[cur][u], sfb, j);
              mma_fp4(acc[n + 1], a, b[2], b[3], wsf[cur][u], sfb, j + 1);
            }
          }
        } else {
#pragma unroll
          for (int n = 0; n < NT; n += 2) {
            uint32_t b[4];
            ldmatrix_x4(b, xs + (n * 8 + (lane & 7) + 8 * (lane >> 4)) * kRowB + u * 32 + 16 * ((lane >> 3) & 1));
            mma_fp8(acc[n], a, b[0], b[1]);
            mma_fp8(acc[n + 1], a, b[2], b[3]);
          }
        }
      }
    }
    __syncthreads();
  }
  pdl_launch();
  if (!active) return;
  // epilogue: rows (16 tile + g, + 8), tokens n*8 + 2l, +1
  const int row0 = tile * 16 + g, row1 = row0 + 8;
  const float ws0 = wscale(p, row0), ws1 = wscale(p, row1);
#pragma unroll
  for (int n = 0; n < NT; ++n) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int tok = tok0 + n * 8 + 2 * l + e;
      if (tok >= p.M) continue;
      const float xs_ = p.xgs[tok];
      const float v0 = acc[n][e] * ws0 * xs_, v1 = acc[n][2 + e] * ws1 * xs_;
      if (p.epilogue == FRT_HY_EPI_F32) {
        float* y = reinterpret_cast<float*>(p.y) + (size_t)tok * p.ldy;
        y[row0] = v0;
        y[row1] = v1;
      } else {
        __nv_bfloat16* y = reinterpret_cast<__nv_bfloat16*>(p.y) + (size_t)tok * p.ldy;
        if (p.epilogue == FRT_HY_EPI_ADD) {
          y[row0] = __float2bfloat16_rn(bf2f(y[row0]) + round_bf16(v0));
          y[row1] = __float2bfloat16_rn(bf2f(y[row1]) + round_bf16(v1));
        } else {
          y[row0] = __float2bfloat16_rn(v0);
          y[row1] = __float2bfloat16_rn(v1);
        }
      }
    }
  }
}

// Variant 2: warp tile = 2 weight tiles (32 features) x WN n-tiles (WN * 8 tokens); block = 8 warps along features
// (256) x WN * 8 tokens. Every weight byte is read by one warp; B fragments serve both m-tiles (one ldmatrix per
// 4 mma).
template <int FMT, int WN>
__global__ void __launch_bounds__(kWarps * 32) lp_gemm2_kernel(const __grid_constant__ LpParams p) {
  constexpr int TOK = WN * 8;
  extern __shared__ __align__(16) uint8_t smem[];
  uint8_t* sx = smem;                                                         // [kStages][TOK][kRowB]
  uint32_t* ssf = reinterpret_cast<uint32_t*>(smem + kStages * TOK * kRowB);  // [kStages][TOK][kSfW]
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, l = lane & 3;
  const int wt = 0;
  const int tok0 = blockIdx.x * TOK;
  const int tiles = p.N / 16;
  const int t0 = (blockIdx.y * kWarps + warp) * 2;    // this warp's two weight tiles
  const bool act0 = t0 < tiles, act1 = t0 + 1 < tiles;
  constexpr int UK = FMT == FRT_HY_NVFP4 ? 64 : 32;
  const int units = p.K / UK;
  const int stages = units / kU;
  const int rowbytes = FMT == FRT_HY_NVFP4 ? p.K / 2 : p.K;
  const uint8_t* wt0 = p.w + ((size_t)(act0 ? t0 : 0) * units) * 512 + lane * 16;
  const uint8_t* wt1 = p.w + ((size_t)(act1 ? t0 + 1 : 0) * units) * 512 + lane * 16;
  const int sfr = (l == 1 ? g + 8 : g) * 4;
  const uint8_t* ws0 = FMT == FRT_HY_NVFP4 ? p.wsf + (size_t)(act0 ? t0 : 0) * units * 64 + sfr : nullptr;
  const uint8_t* ws1 = FMT == FRT_HY_NVFP4 ? p.wsf + (size_t)(act1 ? t0 + 1 : 0) * units * 64 + sfr : nullptr;

  auto load_x = [&](int buf, int st) {
    for (int c = threadIdx.x; c < TOK * kU * 2; c += kWarps * 32) {
      const int r = c / (kU * 2), cc = c % (kU * 2);
      const int tok = min(tok0 + r, p.M - 1);
      cp_async16(sx + (buf * TOK + r) * kRowB + cc * 16, p.xq + (size_t)tok * rowbytes + (size_t)st * kU * 32 + cc * 16);
    }
    if constexpr (FMT == FRT_HY_NVFP4) {
      for (int r = threadIdx.x; r < TOK; r += kWarps * 32) {
        const int tok = min(tok0 + r, p.M - 1);
        const uint4 v = *reinterpret_cast<const uint4*>(p.xsf + (size_t)tok * (p.K / 16) + st * kU * 4);
        uint32_t* d = ssf + (buf * TOK + r) * kSfW;
        d[0] = v.x; d[1] = v.y; d[2] = v.z; d[3] = v.w;
      }
    }
    asm volatile("cp.async.commit_group;");
  };

  float acc[2][WN][4];
#pragma unroll
  for (int m = 0; m < 2; ++m)
#pragma unroll
    for (int n = 0; n < WN; ++n) acc[m][n][0] = acc[m][n][1] = acc[m][n][2] = acc[m][n][3] = 0.f;
  uint4 wq[2][2][kU];
  uint32_t wsf[2][2][kU];
#pragma unroll
  for (int u = 0; u < kU; ++u) {
    wq[0][0][u] = ldg_stream(wt0 + (size_t)u * 512);
    wq[0][1][u] = ldg_stream(wt1 + (size_t)u * 512);
    if constexpr (FMT == FRT_HY_NVFP4) {
      wsf[0][0][u] = *reinterpret_cast<const uint32_t*>(ws0 + (size_t)u * 64);
      wsf[0][1][u] = *reinterpret_cast<const uint32_t*>(ws1 + (size_t)u * 64);
    }
  }
  pdl_wait();
  for (int s = 0; s < kStages - 1 && s < stages; ++s) load_x(s, s);
  for (int st = 0; st < stages; ++st) {
    const int cur = st & 1;
    if (st + 1 < stages) {
#pragma unroll
      for (int u = 0; u < kU; ++u) {
        wq[cur ^ 1][0][u] = ldg_stream(wt0 + (size_t)((st + 1) * kU + u) * 512);
        wq[cur ^ 1][1][u] = ldg_stream(wt1 + (size_t)((st + 1) * kU + u) * 512);
        if constexpr (FMT == FRT_HY_NVFP4) {
          wsf[cur ^ 1][0][u] = *reinterpret_cast<const uint32_t*>(ws0 + (size_t)((st + 1) * kU + u) * 64);
          wsf[cur ^ 1][1][u] = *reinterpret_cast<const uint32_t*>(ws1 + (size_t)((st + 1) * kU + u) * 64);
        }
      }
    }
    if (st + kStages - 1 < stages) {
      load_x((st + kStages - 1) % kStages, st + kStages - 1);
      asm volatile("cp.async.wait_group %0;" ::"n"(kStages - 1) : "memory");
    } else {
      asm volatile("cp.async.wait_group 0;" ::: "memory");
    }
    __syncthreads();
    const int buf = st % kStages;
    const uint8_t* xs = sx + (size_t)buf * TOK * kRowB + (size_t)wt * WN * 8 * kRowB;
    if (act0) {
#pragma unroll
      for (int u = 0; u < kU; ++u) {
        const uint32_t a0[4] = {wq[cur][0][u].x, wq[cur][0][u].y, wq[cur][0][u].z, wq[cur][0][u].w};
        const uint32_t a1[4] = {wq[cur][1][u].x, wq[cur][1][u].y, wq[cur][1][u].z, wq[cur][1][u].w};
#pragma unroll
        for (int n = 0; n < WN; n += 2) {
          uint32_t b[4];
          ldmatrix_x4(b, xs + (n * 8 + (lane & 7) + 8 * (lane >> 4)) * kRowB + u * 32 + 16 * ((lane >> 3) & 1));
          if constexpr (FMT == FRT_HY_NVFP4) {
            // scale group of 4 n-tiles: this lane's token grp*32 + l*8 + g of the warp's token range
            const int grp = n >> 2;
            const uint32_t sfb = ssf[(buf * TOK + wt * WN * 8 + grp * 32 + l * 8 + g) * kSfW + u];
            mma_fp4(acc[0][n], a0, b[0], b[1], wsf[cur][0][u], sfb, n & 3);
            mma_fp4(acc[0][n + 1], a0, b[2], b[3], wsf[cur][0][u], sfb, (n + 1) & 3);
            mma_fp4(acc[1][n], a1, b[0], b[1], wsf[cur][1][u], sfb, n & 3);
            mma_fp4(acc[1][n + 1], a1, b[2], b[3], wsf[cur][1][u], sfb, (n + 1) & 3);
          } else {
            mma_fp8(acc[0][n], a0, b[0], b[1]);
            mma_fp8(acc[0][n + 1], a0, b[2], b[3]);
            mma_fp8(acc[1][n], a1, b[0], b[1]);
            mma_fp8(acc[1][n + 1], a1, b[2], b[3]);
          }
        }
      }
    }
    __syncthreads();
  }
  pdl_launch();
#pragma unroll
  for (int m = 0; m < 2; ++m) {
    if (m == 0 ? !act0 : !act1) continue;
    const int row0 = (t0 + m) * 16 + g, row1 = row0 + 8;
    const float ws0_ = wscale(p, row0), ws1_ = wscale(p, row1);
#pragma unroll
    for (int n = 0; n < WN; ++n) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int tok = tok0 + wt * WN * 8 + n * 8 + 2 * l + e;
        if (tok >= p.M) continue;
        const float xs_ = p.xgs[tok];
        const float v0 = acc[m][n][e] * ws0_ * xs_, v1 = acc[m][n][2 + e] * ws1_ * xs_;
        if (p.epilogue == FRT_HY_EPI_F32) {
          float* y = reinterpret_cast<float*>(p.y) + (size_t)tok * p.ldy;
          y[row0] = v0;
          y[row1] = v1;
        } else {
          __nv_bfloat16* y = reinterpret_cast<__nv_bfloat16*>(p.y) + (size_t)tok * p.ldy;
          if (p.epilogue == FRT_HY_EPI_ADD) {
            y[row0] = __float2bfloat16_rn(bf2f(y[row0]) + round_bf16(v0));
            y[row1] = __float2bfloat16_rn(bf2f(y[row1]) + round_bf16(v1));
          } else {
            y[row0] = __float2bfloat16_rn(v0);
            y[row1] = __float2bfloat16_rn(v1);
          }
        }
      }
    }
  }
}

template <int FMT, int WN>
cudaError_t lp2_launch(const LpParams& p, cudaStream_t s, int pdl) {
  constexpr int TOK = WN * 8;
  const size_t smem = (size_t)kStages * TOK * kRowB + (FMT == FRT_HY_NVFP4 ? (size_t)kStages * TOK * kSfW * 4 : 0);
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(lp_gemm2_kernel<FMT, WN>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    attr = true;
  }
  const dim3 grid((p.M + TOK - 1) / TOK, (p.N / 16 + 15) / 16);
  return launch_k(lp_gemm2_kernel<FMT, WN>, grid, dim3(kWarps * 32), smem, s, pdl, p);
}

// ---------------------------------------------------------------------------------------------- quantization
// NVFP4 per row: gs = amax / (448 * 6); block scale = e4m3(block_amax / 6 / gs); code = e2m1(x / (scale * gs)).
__device__ __forceinline__ uint32_t cvt_e2m1x8(const float* v) {
  uint32_t out;
  asm volatile(
      "{\n.reg .b8 b0, b1, b2, b3;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
      "mov.b32 %0, {b0, b1, b2, b3};\n}"
      : "=r"(out)
      : "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]));
  return out;
}

__device__ __forceinline__ uint8_t cvt_e4m3(float f) {
  uint16_t r;
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(0.f), "f"(f));
  return (uint8_t)(r & 0xFF);
}

template <int FMT>
__global__ void __launch_bounds__(256) quant_rows_kernel(const __nv_bfloat16* __restrict__ x, int ldx, int K,
                                                         uint8_t* __restrict__ xq, uint8_t* __restrict__ xsf,
                                                         float* __restrict__ xgs) {
  __shared__ float red[8];
  pdl_wait();
  const int r = blockIdx.x;
  const __nv_bfloat16* row = x + (size_t)r * ldx;
  float mx = 0.f;
  for (int i = threadIdx.x * 8; i < K; i += 256 * 8) {
    const uint4 v = *reinterpret_cast<const uint4*>(row + i);
    const uint32_t* w = reinterpret_cast<const uint32_t*>(&v);
#pragma unroll
    for (int k = 0; k < 4; ++k) mx = fmaxf(mx, fmaxf(fabsf(bf16lo(w[k])), fabsf(bf16hi(w[k]))));
  }
  mx = warp_max(mx);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = mx;
  __syncthreads();
  mx = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) mx = fmaxf(mx, red[i]);
  if constexpr (FMT == FRT_HY_FP8) {
    const float gs = mx > 0.f ? mx / 448.f : 1.f;
    const float inv = 1.f / gs;
    if (threadIdx.x == 0) xgs[r] = gs;
    for (int i = threadIdx.x * 8; i < K; i += 256 * 8) {
      const uint4 v = *reinterpret_cast<const uint4*>(row + i);
      const uint32_t* w = reinterpret_cast<const uint32_t*>(&v);
      uint32_t o[2] = {0, 0};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const uint32_t lo = cvt_e4m3(bf16lo(w[k]) * inv), hi = cvt_e4m3(bf16hi(w[k]) * inv);
        o[k >> 1] |= (lo | (hi << 8)) << (16 * (k & 1));
      }
      *reinterpret_cast<uint2*>(xq + (size_t)r * K + i) = make_uint2(o[0], o[1]);
    }
  } else {
    const float gs = mx > 0.f ? mx / (448.f * 6.f) : 1.f;
    if (threadIdx.x == 0) xgs[r] = gs;
    // one 16-element block per thread per iteration
    for (int b = threadIdx.x; b < K / 16; b += 256) {
      float v[16];
      const uint4 v0 = *reinterpret_cast<const uint4*>(row + b * 16);
      const uint4 v1 = *reinterpret_cast<const uint4*>(row + b * 16 + 8);
      const uint32_t w[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
      float bm = 0.f;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        v[2 * k] = bf16lo(w[k]);
        v[2 * k + 1] = bf16hi(w[k]);
        bm = fmaxf(bm, fmaxf(fabsf(v[2 * k]), fabsf(v[2 * k + 1])));
      }
      const uint8_t sq = cvt_e4m3(bm / 6.f / gs);
      const float sd = e4m3_to_f32(sq) * gs;
      const float inv = sd > 0.f ? 1.f / sd : 0.f;
#pragma unroll
      for (int k = 0; k < 16; ++k) v[k] *= inv;
      const uint32_t q0 = cvt_e2m1x8(v), q1 = cvt_e2m1x8(v + 8);
      *reinterpret_cast<uint2*>(xq + (size_t)r * (K / 2) + b * 8) = make_uint2(q0, q1);
      xsf[(size_t)r * (K / 16) + b] = sq;
    }
  }
  pdl_launch();
}

template <int FMT, int TOK>
cudaError_t lp_launch(const LpParams& p, cudaStream_t s, int pdl) {
  const size_t smem = (size_t)kStages * TOK * kRowB + (FMT == FRT_HY_NVFP4 ? (size_t)kStages * TOK * kSfW * 4 : 0);
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(lp_gemm_kernel<FMT, TOK>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    attr = true;
  }
  const dim3 grid((p.M + TOK - 1) / TOK, (p.N / 16 + kWarps - 1) / kWarps);
  return launch_k(lp_gemm_kernel<FMT, TOK>, grid, dim3(kWarps * 32), smem, s, pdl, p);
}

}  // namespace
}  // namespace frt_hybrid

using namespace frt_hybrid;

extern "C" {

int frt_hy_quant_rows(int format, const void* x, int ldx, int M, int K, void* xq, void* xsf, float* xgs,
                      cudaStream_t s, int pdl) {
  if (K % 16) return 1;
  if (format == FRT_HY_NVFP4)
    return rc_of(launch_k(quant_rows_kernel<FRT_HY_NVFP4>, dim3(M), dim3(256), 0, s, pdl, (const __nv_bfloat16*)x, ldx, K,
                          (uint8_t*)xq, (uint8_t*)xsf, xgs));
  if (format == FRT_HY_FP8)
    return rc_of(launch_k(quant_rows_kernel<FRT_HY_FP8>, dim3(M), dim3(256), 0, s, pdl, (const __nv_bfloat16*)x, ldx, K,
                          (uint8_t*)xq, (uint8_t*)nullptr, xgs));
  return 2;
}

int frt_hy_lp_gemm(const frt_hy_lp_gemm_args* a, cudaStream_t s) {
  const int uk = a->format == FRT_HY_NVFP4 ? 64 : 32;
  if (a->N % 16 || a->K % (uk * kU) || a->M < 1) return 1;
  LpParams p{static_cast<const uint8_t*>(a->w), static_cast<const uint8_t*>(a->sf), static_cast<const uint8_t*>(a->xq),
             static_cast<const uint8_t*>(a->xsf), a->xgs, a->M, a->N, a->K, a->y, a->ldy, a->epilogue, {}, {},
             static_cast<const float*>(a->row_scale)};
  for (int i = 0; i < 4; ++i) { p.seg_end[i] = a->seg_end[i]; p.seg_scale[i] = a->seg_scale[i]; }
  cudaError_t e;
  static const int variant = [] { const char* v = getenv("FRT_HY_LP_VARIANT"); return v ? atoi(v) : 1; }();
  // token tile: enough blocks to fill the GPU (N / 128 feature blocks x M / TOK token blocks)
  const bool big = (long)(a->N / 256) * ((a->M + 63) / 64) >= 340;
  if (variant == 2) {
    if (a->format == FRT_HY_NVFP4)
      e = big ? lp2_launch<FRT_HY_NVFP4, 8>(p, s, a->pdl) : lp2_launch<FRT_HY_NVFP4, 4>(p, s, a->pdl);
    else if (a->format == FRT_HY_FP8)
      e = big ? lp2_launch<FRT_HY_FP8, 8>(p, s, a->pdl) : lp2_launch<FRT_HY_FP8, 4>(p, s, a->pdl);
    else
      return 2;
  } else {
    // token tile: the largest that still gives ~2 blocks per SM (weights are re-read once per token block)
    const long fblk = (a->N / 16 + kWarps - 1) / kWarps;
    // (a 256-token tile measured slower: one block per SM and register pressure)
    const int tok = fblk * ((a->M + 127) / 128) >= 200 ? 128 : 64;
    if (a->format == FRT_HY_NVFP4)
      e = tok == 256 ? lp_launch<FRT_HY_NVFP4, 256>(p, s, a->pdl) : tok == 128 ? lp_launch<FRT_HY_NVFP4, 128>(p, s, a->pdl)
                                                                             : lp_launch<FRT_HY_NVFP4, 64>(p, s, a->pdl);
    else if (a->format == FRT_HY_FP8)
      e = tok == 256 ? lp_launch<FRT_HY_FP8, 256>(p, s, a->pdl) : tok == 128 ? lp_launch<FRT_HY_FP8, 128>(p, s, a->pdl)
                                                                           : lp_launch<FRT_HY_FP8, 64>(p, s, a->pdl);
    else
      return 2;
  }
  return rc_of(e);
}

}  // extern "C"
