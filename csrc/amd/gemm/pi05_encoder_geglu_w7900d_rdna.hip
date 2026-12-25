// Pi0.5 W7900D encoder. Round each projection to BF16 and evaluate
// GeGLU in FP32, as in the merged activation path.
#include "../kernels/wmma_rdna.h"

#include <cstdint>
#include <stdexcept>
#include <string>

#if !defined(FLASHRT_AMD_RDNA3)
#error "Pi0.5 W7900D GeGLU requires gfx1100"
#endif

namespace {
using Fragment = RdnaWmmaFragment;
using HalfFragment = __bf16 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ Fragment load_fragment(
    const Fragment *base, int offset, int lane) {
  const auto *pair = reinterpret_cast<const HalfFragment *>(base + offset);
  const auto lo = pair[lane], hi = pair[lane + 16];
  return __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
}

// Repeat X in the original Gate/Up workspace so any circular K traversal
// reads a contiguous window. Only the last tile can need row padding.
__global__ void pi05_pack_encoder_x(const Fragment *__restrict__ x,
                                    HalfFragment *__restrict__ packed, int rows) {
  const int lane = threadIdx.x & 15;
  const int row = blockIdx.y * 16 + lane;
  const int k = blockIdx.x * 16 + threadIdx.x / 16;
  const Fragment a = x[(row < rows ? row : 0) * 128 + k];
  const int dst = (blockIdx.y * 256 + k) * 32 + lane;
  const HalfFragment lo = __builtin_shufflevector(a, a, 0, 1, 2, 3, 4, 5, 6, 7);
  const HalfFragment hi = __builtin_shufflevector(a, a, 8, 9, 10, 11, 12, 13, 14, 15);
  packed[dst] = lo;
  packed[dst + 16] = hi;
  packed[dst + 4096] = lo;
  packed[dst + 4096 + 16] = hi;
}

// One wave computes 32 rows by 32 pairs of output columns.
__global__ __launch_bounds__(32)
void pi05_encoder_geglu(const Fragment *__restrict__ x,
                        const Fragment *__restrict__ w,
                        __hip_bfloat16 *__restrict__ out, int rows, int groups) {
  const int lane = threadIdx.x, col = lane & 15;
  const int mt = (blockIdx.x % groups) * 2, nt = (blockIdx.x / groups) * 2;
  // In the merged projection, a 96-column stripe advances K by 128.
  // The Up half begins 16384 columns later, partway into a stripe.
  const int gate_start = (nt / 6 % 16) * 8;
  const int up_start = ((nt + 1024) / 6 % 16) * 8;
  RdnaWmmaAccumulator gate[2][2] = {}, up[2][2] = {};
  // Only the second tile can be absent. Reuse the last packed tile
  // for inactive rows without reading past the workspace.
  const int xt[2] = {mt, min(mt + 1, (rows - 1) / 16)};
#pragma unroll 4
  for (int k = 0; k < 128; ++k) {
    Fragment xg[2], xu[2], b[2], c[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      xg[i] = load_fragment(x, (xt[i] * 256 + k + gate_start) * 16, col);
      xu[i] = load_fragment(x, (xt[i] * 256 + k + up_start) * 16, col);
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int offset = ((nt + j) * 128 + k) * 32;
      b[j] = load_fragment(w, offset, col);
      c[j] = load_fragment(w, offset + 16, col);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        gate[i][j] = rdna_wmma_bf16(xg[i], b[j], gate[i][j]);
        up[i][j] = rdna_wmma_bf16(xu[i], c[j], up[i][j]);
      }
    }
  }
  // Issue both column stores for the same row together.
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int h = 0; h < 8; ++h) {
      const int row = (mt + i) * 16 + rdna_wmma_accumulator_row(lane, h);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const float g = __bfloat162float(__float2bfloat16(gate[i][j][h]));
        const float u = __bfloat162float(__float2bfloat16(up[i][j][h]));
        // Use the same expression as gelu_tanh_rdna in activation_rdna.hip.
        const float exponent = -1.5957691216057308f * g * (1.0f + 0.044715f * g * g);
        const float activated = g / (1.0f + __expf(exponent));
        if (row < rows)
          out[row * 16384 + (nt + j) * 16 + col] = __float2bfloat16(activated * u);
      }
    }
  }
}

void check_launch() {
  const auto status = hipGetLastError();
  if (status != hipSuccess)
    throw std::runtime_error(std::string("pi05_encoder_geglu_rdna3_w7900d: ") + hipGetErrorString(status));
}
} // namespace

void pi05_encoder_geglu_rdna3_w7900d(__hip_bfloat16 *out, const __hip_bfloat16 *x,
                               const __hip_bfloat16 *packed, __hip_bfloat16 *scratch,
                               int rows, hipStream_t stream) {
  if (rows < 513 || rows > 712)
    throw std::invalid_argument("pi05_encoder_geglu_rdna3_w7900d: expected 513..712 rows, got " +
                                std::to_string(rows));
  const int tiles = (rows + 15) / 16;
  struct Region { uintptr_t address; size_t bytes; size_t alignment; };
  const Region spans[] = {
    {reinterpret_cast<uintptr_t>(out), rows * 16384 * sizeof(*out), alignof(__hip_bfloat16)},
    {reinterpret_cast<uintptr_t>(x), rows * 2048 * sizeof(*x), alignof(Fragment)},
    {reinterpret_cast<uintptr_t>(packed), 32768 * 2048 * sizeof(*packed), alignof(Fragment)},
    {reinterpret_cast<uintptr_t>(scratch), tiles * 16 * 4096 * sizeof(*scratch), alignof(Fragment)},
  };
  for (int i = 0; i < 4; ++i) {
    const auto a = spans[i];
    if (!a.address || a.address % a.alignment)
      throw std::invalid_argument("pi05_encoder_geglu_rdna3_w7900d: invalid pointer or alignment");
    for (int j = 0; j < i; ++j) {
      const auto b = spans[j];
      if (a.address <= b.address ? b.address - a.address < a.bytes : a.address - b.address < b.bytes)
        throw std::invalid_argument("pi05_encoder_geglu_rdna3_w7900d: overlapping buffers");
    }
  }
  auto *tile_x = reinterpret_cast<HalfFragment *>(scratch);
  pi05_pack_encoder_x<<<dim3(8, tiles), 256, 0, stream>>>(
      reinterpret_cast<const Fragment *>(x), tile_x, rows);
  check_launch();
  const int groups = (rows + 31) / 32;
  pi05_encoder_geglu<<<groups * 512, 32, 0, stream>>>(
      reinterpret_cast<const Fragment *>(scratch),
      reinterpret_cast<const Fragment *>(packed), out, rows, groups);
  check_launch();
}
