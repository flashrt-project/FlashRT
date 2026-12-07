// The instructions the kernels of stated arithmetic are written in (linear.cuh, attention.cuh): IEEE round to nearest
// even, as PTX instructions, so that a translation unit's math flags (flush-to-zero, fast division, contraction) do
// not change them; and bf16 as its bits. Self-contained (CUDA headers only); kept byte for byte the same wherever it is
// used.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace shared_arith {

__device__ __forceinline__ float fma_rn(float a, float b, float c) {
  float r;
  asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
  return r;
}
__device__ __forceinline__ float mul_rn(float a, float b) {
  float r;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float add_rn(float a, float b) {
  float r;
  asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float sub_rn(float a, float b) {
  float r;
  asm("sub.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float div_rn(float a, float b) {
  float r;
  asm("div.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

// bf16 as its 16 bits: the value is the fp32 with those high bits; the rounding is to nearest, ties to even, on the
// fp32's bits (subnormals and the carry into the exponent included; a NaN stays a NaN).
__host__ __device__ __forceinline__ float bf16_value(uint16_t bits) {
  union {
    uint32_t u;
    float f;
  } v;
  v.u = static_cast<uint32_t>(bits) << 16;
  return v.f;
}
__host__ __device__ __forceinline__ uint16_t bf16_round(float value) {
  union {
    float f;
    uint32_t u;
  } v;
  v.f = value;
  if ((v.u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((v.u >> 16) | 0x0040u);
  return static_cast<uint16_t>((v.u + 0x7fffu + ((v.u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float operand(float value) { return value; }
__device__ __forceinline__ float operand(uint16_t bits) { return bf16_value(bits); }

inline dim3 grid_for(long long threads, int block) {
  const long long blocks = (threads + block - 1) / block;
  const long long limit = 65535;
  if (blocks <= limit) return dim3(static_cast<unsigned>(blocks));
  return dim3(static_cast<unsigned>(limit), static_cast<unsigned>((blocks + limit - 1) / limit));
}

}  // namespace shared_arith
