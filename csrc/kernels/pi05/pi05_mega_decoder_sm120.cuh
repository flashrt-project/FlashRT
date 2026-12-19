// SPDX-License-Identifier: Apache-2.0
// Pi0.5 NVFP4 action decoder as one persistent kernel: see the .cu file.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <string>

namespace flash_rt {
namespace pi05_mega {

// Per layer: NVFP4 weights, their block scales and global scales, and the K/V cache.
struct HostLayer {
    uint64_t w_qkv, sf_qkv, w_o, sf_o, w_gu, sf_gu, w_down, sf_down;
    uint64_t k_write, v_write, k_base, v_base;
    uint64_t wgs_qkv, wgs_o, wgs_gu, wgs_down;
};

// Per (step, layer): where the calibrated activation scales are. They are read at the start
// of every run, as the captured kernels read them on every launch.
struct HostScale {
    uint64_t gs_qkv, gs_o, gs_gu, gs_down;
};

struct HostArgs {
    int32_t M, steps, layers, kv_len, dec_key0, reserved;
    float scale, eps;
    uint64_t noise, action, w_in, b_in, w_out, b_out, act_large, act_sf_large;
    uint64_t Q, scratch, rope, style_attn, style_ffn, style_final, devpos, seqused;
    HostLayer layer[64];
    HostScale scale_ptr[1024];
};

struct Handle;

// Returns nullptr with a reason for unsupported configurations. CUDA setup
// errors throw. On success, *message describes the launch geometry.
Handle* create(const HostArgs& args, std::string* message);

// One whole decoder run, as a cooperative launch. Works under graph capture; create() does not.
cudaError_t launch(Handle* h, cudaStream_t stream);

// Waits that timed out since the last check, or -1. The kernel must not be running. After a
// timeout every run returns NaN until this has been called, which also resets the kernel.
int check(Handle* h);

// The device word a timed-out wait counts up. Tests set it to exercise the error path on a
// complete, healthy run.
uint32_t* error_word(Handle* h);

void destroy(Handle* h);

}  // namespace pi05_mega
}  // namespace flash_rt
