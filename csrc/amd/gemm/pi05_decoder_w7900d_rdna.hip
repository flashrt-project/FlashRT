// Ten-row Pi0.5 BF16 decoder linear projections on W7900D.
#include "../kernels/wmma_rdna.h"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace {

// Retain the wave assignments, WMMA order, and serial FP32 reduction of
// smallm_wmma_bf16_stream_rdna_kernel. Tile W as [N/16,K/16,16,16] so each
// half-wave reads a contiguous 16x16 block. Only five row pairs need LDS.
template <int K, int N, int Waves>
__global__ __launch_bounds__(Waves * 32) void pi05_decoder_w7900d_kernel(
    const __hip_bfloat16 *__restrict__ input,
    const __hip_bfloat16 *__restrict__ packed,
    __hip_bfloat16 *__restrict__ output) {
  __shared__ float partial[5][Waves][32];
  constexpr int steps = K / (16 * Waves);
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = lane & 15;
  const int row = n < 10 ? n : 0;
  const auto *x = reinterpret_cast<const RdnaWmmaFragment *>(input) +
                  row * (K / 16) + wave * steps;
  const auto *w = reinterpret_cast<const RdnaWmmaFragment *>(packed) +
                  blockIdx.x * K + wave * steps * 16 + n;

  RdnaWmmaAccumulator accum = {};
#pragma unroll 4
  for (int k = 0; k < steps; ++k)
    accum = rdna_wmma_bf16(x[k], w[k * 16], accum);
#pragma unroll
  for (int j = 0; j < 5; ++j)
    partial[j][wave][lane] = accum[j];
  __syncthreads();
  if (wave < 5) {
    float sum = partial[wave][0][lane];
#pragma unroll
    for (int j = 1; j < Waves; ++j)
      sum += partial[wave][j][lane];
    const int r = 2 * wave + (lane >> 4);
    output[r * N + blockIdx.x * 16 + n] = __float2bfloat16(sum);
  }
}

bool overlaps(const void *a, size_t bytes_a, const void *b, size_t bytes_b) {
  const auto x = reinterpret_cast<uintptr_t>(a);
  const auto y = reinterpret_cast<uintptr_t>(b);
  return x <= y ? y - x < bytes_a : x - y < bytes_b;
}

} // namespace

void pi05_decoder_w7900d_rdna(const __hip_bfloat16 *input, const __hip_bfloat16 *packed,
                         __hip_bfloat16 *out, int rows, int columns, int inner,
                         hipStream_t stream) {
  if (rows != 10 || !((inner == 1024 && (columns == 2560 || columns == 8192)) ||
                      (columns == 1024 && (inner == 2048 || inner == 4096))))
    throw std::invalid_argument("pi05_decoder_w7900d_rdna: unsupported M,N,K");
  const size_t x = rows * inner * sizeof(*input);
  const size_t w = columns * inner * sizeof(*packed);
  const size_t y = rows * columns * sizeof(*out);
  if (!input || !packed || !out || reinterpret_cast<uintptr_t>(input) % 32 ||
      reinterpret_cast<uintptr_t>(packed) % 32 ||
      reinterpret_cast<uintptr_t>(out) % alignof(__hip_bfloat16) ||
      overlaps(input, x, out, y) || overlaps(packed, w, out, y) ||
      overlaps(input, x, packed, w))
    throw std::invalid_argument("pi05_decoder_w7900d_rdna: invalid alignment or overlapping buffers");
  if (columns == 2560)
    pi05_decoder_w7900d_kernel<1024, 2560, 8><<<160, 256, 0, stream>>>(input, packed, out);
  else if (columns == 8192)
    pi05_decoder_w7900d_kernel<1024, 8192, 16><<<512, 512, 0, stream>>>(input, packed, out);
  else if (inner == 2048)
    pi05_decoder_w7900d_kernel<2048, 1024, 16><<<64, 512, 0, stream>>>(input, packed, out);
  else
    pi05_decoder_w7900d_kernel<4096, 1024, 16><<<64, 512, 0, stream>>>(input, packed, out);
  const auto status = hipGetLastError();
  if (status != hipSuccess)
    throw std::runtime_error(std::string("pi05_decoder_w7900d_rdna: ") + hipGetErrorString(status));
}
