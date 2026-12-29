#pragma once
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace flash_rt::fp4 {
struct L2StreamUnits {
  const void* ptr[234];
  unsigned bytes[234];
  unsigned short unit_begin[19];
  int nunits = 18;
};
int quantize_fp8_static_fp16_v2(const void*, void*, const float*, int, cudaStream_t);
int stream_weights(L2StreamUnits const&, int*, int, int, cudaStream_t);
int signal_step(int*, int, cudaStream_t);
}  // namespace flash_rt::fp4
namespace flash_rt::pi05 {
void* new_attention();
void free_attention(void*);
int attention(void*, void*, const void*, const void*, void*, int, cudaStream_t);
int mixed_gu(int, const char*, const char*, const char*, const char*, void*, char*, char*, cudaStream_t);
int qkv_nine(const void*, const void*, const void*, const void*, void*, cudaStream_t);
}  // namespace flash_rt::pi05
namespace flash_rt::fused_fp4 {
int pi05_dec_ares_geglu(const void*, const void*, const void*, const void*, void*, void*,
                        int, int, int, cudaStream_t);
void pi05_next_norm(const __half*, const __half*, __half*, const __half*, uint8_t*, uint8_t*,
                    __half*, int, int, cudaStream_t);
}  // namespace flash_rt::fused_fp4
