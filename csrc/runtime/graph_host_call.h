// Calls of a CUDA graph from host memory to host memory: the caller's arrays go into page-locked memory the graph reads, the
// graph is launched, and when its last kernel has set a word there, its output is handed back.
//
// All of it is one function, because a control loop sleeps between two calls. Behind a sleep the caches are cold and the core
// is slow, and what an interpreter does step by step takes several times as long as in a benchmark that never pauses.
// stay_awake() goes further: a thread that never sleeps does the copying, launching and waiting, and keeps the GPU from
// going idle with a launch now and then. It takes a CPU core.
//
// The input lies in write-combined memory: the CPU's stores pass its caches by, and the GPU's reads need not look into them.
// One call at a time. Linux only.
#pragma once

#include <cuda_runtime.h>
#include <pthread.h>
#include <sched.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace flash_rt {

class GraphHostCall {
public:
    struct Input { std::size_t bytes; bool bf16; };
    // What the caller has for an input: its bytes, or for one that is BF16 fp32 values (what they do not fill becomes 0).
    struct Source { const void* data; std::size_t bytes; bool fp32; };

    // outputs: BF16 values the graph writes. The inputs lie one behind the other, each at a multiple of 256 bytes.
    GraphHostCall(std::vector<Input> inputs, std::size_t outputs) : inputs_(std::move(inputs)), outputs_(outputs) {
        check(cudaGetDevice(&device_), "asking for the device");
        std::size_t room = 0;
        for (const Input& input : inputs_) { offsets_.push_back(room); room += (input.bytes + 255) / 256 * 256; }
        void *in = nullptr, *out = nullptr;
        check(cudaHostAlloc(&in, room, cudaHostAllocWriteCombined), "allocating page-locked memory");
        in_ = static_cast<char*>(in);
        const std::size_t answer = (outputs_ * 2 + 255) / 256 * 256;
        const cudaError_t status = cudaHostAlloc(&out, answer + 256, cudaHostAllocDefault);
        if (status != cudaSuccess) cudaFreeHost(in);
        check(status, "allocating page-locked memory");
        out_ = static_cast<std::uint16_t*>(out);
        done_ = reinterpret_cast<volatile std::uint32_t*>(static_cast<char*>(out) + answer);
        std::memset(in, 0, room);
        std::memset(out, 0, answer + 256);
    }
    ~GraphHostCall() {
        sleep();
        cudaFreeHost(in_);
        cudaFreeHost(out_);
    }
    GraphHostCall(const GraphHostCall&) = delete;
    GraphHostCall& operator=(const GraphHostCall&) = delete;

    const std::vector<Input>& inputs() const { return inputs_; }
    std::size_t outputs() const { return outputs_; }
    // Where the graph finds the i-th input, writes its output, and sets the word that is not 0 when all is done.
    std::uintptr_t input_address(std::size_t i) const { return on_device(in_ + offsets_.at(i)); }
    std::uintptr_t output_address() const { return on_device(out_); }
    std::uintptr_t done_address() const { return on_device(const_cast<std::uint32_t*>(done_)); }

    // The word the graph has set; the output as fp32.
    std::uint32_t call(cudaGraphExec_t graph, cudaStream_t stream, const std::vector<Source>& sources, float* output) {
        if (sources.size() != inputs_.size()) throw std::invalid_argument("as many sources as inputs");
        job_ = {graph, stream, &sources, output, cudaSuccess};
        if (thread_.joinable()) {
            const std::uint32_t turn = asked_.load(std::memory_order_relaxed) + 1;
            asked_.store(turn, std::memory_order_release);
            while (answered_.load(std::memory_order_acquire) != turn) relax();
        } else {
            run(job_);
        }
        check(job_.status, "the graph");
        const std::uint32_t done = *done_;
        if (done == 0) throw std::runtime_error("the graph ended without setting its word");
        return done;
    }

    // From here on a thread does the calls. core: where it stays, -1: anywhere. idle: a graph that does nothing, launched on
    // `stream` every `microseconds` without a call; nullptr: none.
    void stay_awake(int core, cudaGraphExec_t idle, cudaStream_t stream, double microseconds) {
        if (thread_.joinable()) throw std::runtime_error("already awake");
        if (core >= CPU_SETSIZE) throw std::invalid_argument("no such core");
        stop_.store(false);
        thread_ = std::thread([=] {
            cudaSetDevice(device_);
            const auto pause = std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double, std::micro>(microseconds));
            auto next = Clock::now() + pause;
            for (std::uint32_t seen = answered_.load(); !stop_.load(std::memory_order_relaxed); relax()) {
                const std::uint32_t turn = asked_.load(std::memory_order_acquire);
                if (turn != seen) {
                    run(job_);
                    answered_.store(seen = turn, std::memory_order_release);
                    next = Clock::now() + pause;
                } else if (idle != nullptr && Clock::now() > next) {
                    cudaGraphLaunch(idle, stream);
                    next = Clock::now() + pause;
                }
            }
        });
        if (core >= 0) {
            cpu_set_t only;
            CPU_ZERO(&only);
            CPU_SET(core, &only);
            if (pthread_setaffinity_np(thread_.native_handle(), sizeof only, &only) != 0) {
                sleep();
                throw std::invalid_argument("this process may not use core " + std::to_string(core));
            }
        }
    }
    void sleep() {
        if (!thread_.joinable()) return;
        stop_.store(true);
        thread_.join();
    }
    bool awake() const { return thread_.joinable(); }

private:
    using Clock = std::chrono::steady_clock;
    struct Job { cudaGraphExec_t graph; cudaStream_t stream; const std::vector<Source>* sources; float* output; cudaError_t status; };

    static void check(cudaError_t status, const char* what) {
        if (status != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
    static std::uintptr_t on_device(void* host) {
        void* address = nullptr;
        check(cudaHostGetDevicePointer(&address, host, 0), "the device's address of page-locked memory");
        return reinterpret_cast<std::uintptr_t>(address);
    }
    static void relax() {
#if defined(__x86_64__)
        _mm_pause();
#elif defined(__aarch64__)
        asm volatile("yield");
#endif
    }
    static void stores_leave() {                              // write-combined memory: before the graph can look
#if defined(__x86_64__)
        _mm_sfence();
#else
        std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
    }
    static std::uint16_t to_bf16(float x) {                   // to the nearest, ties to even
        std::uint32_t u;
        std::memcpy(&u, &x, 4);
        if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
        return static_cast<std::uint16_t>((u + (((u >> 16) & 1u) + 0x7fffu)) >> 16);
    }

    void run(Job& job) {
        *done_ = 0;
        for (std::size_t i = 0; i < inputs_.size(); ++i) {
            const Source& source = (*job.sources)[i];
            char* to = in_ + offsets_[i];
            if (!source.fp32) { std::memcpy(to, source.data, source.bytes); continue; }
            const auto* x = static_cast<const float*>(source.data);
            auto* values = reinterpret_cast<std::uint16_t*>(to);
            const std::size_t given = source.bytes / 4;
            for (std::size_t j = 0; j < given; ++j) values[j] = to_bf16(x[j]);
            std::memset(values + given, 0, inputs_[i].bytes - given * 2);
        }
        stores_leave();
        job.status = cudaGraphLaunch(job.graph, job.stream);
        if (job.status != cudaSuccess) return;
        // Now and then the stream is asked whether it still runs, so that a graph that fails does not leave the caller waiting.
        auto look = Clock::now() + std::chrono::milliseconds(50);
        for (; *done_ == 0; relax()) {
            if (Clock::now() < look) continue;
            const cudaError_t status = cudaStreamQuery(job.stream);
            if (status != cudaErrorNotReady) {
                if (*done_ == 0) { job.status = status; return; }
                break;
            }
            look = Clock::now() + std::chrono::milliseconds(1);
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        for (std::size_t j = 0; j < outputs_; ++j) {
            const std::uint32_t u = static_cast<std::uint32_t>(out_[j]) << 16;
            std::memcpy(job.output + j, &u, 4);
        }
    }

    std::vector<Input> inputs_;
    std::vector<std::size_t> offsets_;
    std::size_t outputs_;
    int device_ = 0;
    char* in_ = nullptr;
    std::uint16_t* out_ = nullptr;
    volatile std::uint32_t* done_ = nullptr;
    Job job_{};
    std::thread thread_;
    std::atomic<bool> stop_{false};
    alignas(64) std::atomic<std::uint32_t> asked_{0};         // the turn of the caller's last call, and of the last one done
    alignas(64) std::atomic<std::uint32_t> answered_{0};
};

}  // namespace flash_rt
