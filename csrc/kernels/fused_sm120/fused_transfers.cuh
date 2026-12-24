// The ends of a call: its input lies in the host's page-locked memory and its output goes there (csrc/runtime/graph_host_call.h).
#pragma once
#include "fused_ops.cuh"

namespace flash_rt {
namespace fused {

// count: of 16 bytes; blocks of 256 threads
FUSED_FN void copy_pieces(uint32_t count, const char* input, char* output) {
    let_successor_start();
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    wait_for_predecessor();
    if (i < count) store<uint4>(output, i * 16ull, load<uint4>(input, i * 16ull));
}
// One block of 256 threads, for up to MOST pieces of 16 bytes, so that the word the host waits for comes last: word()
template <int MOST, class Word>
FUSED_FN void hand_to_host(uint32_t count, const char* input, char* output, uint32_t* done, Word word) {
    let_successor_start();
    wait_for_predecessor();
#pragma unroll
    for (int base = 0; base < MOST; base += 256) {
        const uint32_t i = threadIdx.x + base;
        if (i < count) store<uint4>(output, i * 16ull, load<uint4>(input, i * 16ull));
    }
    asm volatile("membar.sys;" ::: "memory");
    block_barrier();
    if (threadIdx.x == 0) store<uint32_t>(done, 0, word());
}

}  // namespace fused
}  // namespace flash_rt
