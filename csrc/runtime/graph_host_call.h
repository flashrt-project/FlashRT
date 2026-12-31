// Calls of a CUDA graph from host memory to host memory: the caller's arrays go into page-locked memory the graph reads, the
// graph is launched, and when its last kernel has set a word there, its output is handed back.
//
// All of it is one function, because a control loop sleeps between two calls. Behind a sleep the caches are cold and the core
// is slow, and what an interpreter does step by step takes several times as long as in a benchmark that never pauses.
// stay_awake() goes further, and helps what the caller does in front of the call as well: a thread of the lowest priority
// (SCHED_IDLE) keeps the caller's core busy between the calls. Whatever else wants to run there takes its place at once, the
// caller first of all, which so wakes up on a core at full speed.
//
// The input lies in write-combined memory: the CPU's stores pass its caches by, and the GPU's reads need not look into them.
// One call at a time; stay_awake() and sleep() from any thread. Linux only.
#pragma once

#include <cuda_runtime.h>
#include <pthread.h>
#include <sched.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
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

    // outputs: values the graph writes, BF16 or fp32. The inputs lie one behind the other, each at a multiple of 256 bytes.
    GraphHostCall(std::vector<Input> inputs, std::size_t outputs, bool bf16_outputs = true)
        : inputs_(std::move(inputs)), outputs_(outputs), bf16_outputs_(bf16_outputs) {
        check(cudaGetDevice(&device_), "asking for the device");
        std::size_t room = 0;
        for (const Input& input : inputs_) { offsets_.push_back(room); room += (input.bytes + 255) / 256 * 256; }
        void *in = nullptr, *out = nullptr;
        check(cudaHostAlloc(&in, room, cudaHostAllocWriteCombined), "allocating page-locked memory");
        in_ = static_cast<char*>(in);
        const std::size_t answer = (outputs_ * (bf16_outputs_ ? 2 : 4) + 255) / 256 * 256;
        const cudaError_t status = cudaHostAlloc(&out, answer + 256, cudaHostAllocDefault);
        if (status != cudaSuccess) cudaFreeHost(in);
        check(status, "allocating page-locked memory");
        out_ = static_cast<char*>(out);
        done_ = reinterpret_cast<volatile std::uint32_t*>(out_ + answer);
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
        const OnDevice here(device_);                         // the calling thread may be at work on another one
        const cudaError_t status = run(graph, stream, sources, output);
        core_.store(sched_getcpu(), std::memory_order_relaxed);
        check(status, "the graph");
        const std::uint32_t done = *done_;
        if (done == 0) throw std::runtime_error("the graph ended without setting its word");
        return done;
    }

    // Until sleep(), a thread keeps the core busy that the last call was made on, or this one before there is a call.
    void stay_awake() {
        const std::lock_guard<std::mutex> one(mutex_);
        if (thread_.joinable()) throw std::runtime_error("already awake");
        stop_.store(false);
        core_.store(sched_getcpu());
        thread_ = std::thread([this] {
            for (int here = -1; !stop_.load(std::memory_order_relaxed);) {
                const int core = core_.load(std::memory_order_relaxed);
                if (core != here) allow(pthread_self(), here = core);
                for (int i = 0; i < 20; ++i) relax();
                sched_yield();                                // so that it never takes a whole slice of a caller at work
            }
        });
        const sched_param none{};
        if (pthread_setschedparam(thread_.native_handle(), SCHED_IDLE, &none) != 0) {
            end();
            throw std::runtime_error("this process may not have a thread of the policy SCHED_IDLE");
        }
    }
    void sleep() {
        const std::lock_guard<std::mutex> one(mutex_);
        end();
    }
    bool awake() const {
        const std::lock_guard<std::mutex> one(mutex_);
        return thread_.joinable();
    }

private:
    using Clock = std::chrono::steady_clock;

    struct OnDevice {                                         // while it lives, that device is the thread's
        int before = 0;
        bool other = false;
        explicit OnDevice(int device) {
            check(cudaGetDevice(&before), "asking for the device");
            other = before != device;
            if (other) check(cudaSetDevice(device), "changing to the graph's device");
        }
        ~OnDevice() { if (other) cudaSetDevice(before); }
        OnDevice(const OnDevice&) = delete;
        OnDevice& operator=(const OnDevice&) = delete;
    };

    void end() {
        if (!thread_.joinable()) return;
        stop_.store(true);
        allow(thread_.native_handle(), -1);                   // it may wait long for its turn on a core that is in use
        thread_.join();
    }

    static void check(cudaError_t status, const char* what) {
        if (status != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
    static std::uintptr_t on_device(void* host) {
        void* address = nullptr;
        check(cudaHostGetDevicePointer(&address, host, 0), "the device's address of page-locked memory");
        return reinterpret_cast<std::uintptr_t>(address);
    }
    static void allow(pthread_t thread, int core) {           // -1: every core. Where it may not go, it stays where it is.
        cpu_set_t cores;
        CPU_ZERO(&cores);
        for (int i = 0; i < CPU_SETSIZE; ++i)
            if (core < 0 || i == core) CPU_SET(i, &cores);
        pthread_setaffinity_np(thread, sizeof cores, &cores);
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

    cudaError_t run(cudaGraphExec_t graph, cudaStream_t stream, const std::vector<Source>& sources, float* output) {
        *done_ = 0;
        for (std::size_t i = 0; i < inputs_.size(); ++i) {
            const Source& source = sources[i];
            char* to = in_ + offsets_[i];
            if (!source.fp32) { std::memcpy(to, source.data, source.bytes); continue; }
            const auto* x = static_cast<const float*>(source.data);
            auto* values = reinterpret_cast<std::uint16_t*>(to);
            const std::size_t given = source.bytes / 4;
            for (std::size_t j = 0; j < given; ++j) values[j] = to_bf16(x[j]);
            std::memset(values + given, 0, inputs_[i].bytes - given * 2);
        }
        stores_leave();
        const cudaError_t launched = cudaGraphLaunch(graph, stream);
        if (launched != cudaSuccess) return launched;
        // Now and then the stream is asked whether it still runs, so that a graph that fails does not leave the caller waiting.
        auto look = Clock::now() + std::chrono::milliseconds(50);
        for (; *done_ == 0; relax()) {
            if (Clock::now() < look) continue;
            const cudaError_t status = cudaStreamQuery(stream);
            if (status != cudaErrorNotReady) {
                if (*done_ == 0) return status;
                break;
            }
            look = Clock::now() + std::chrono::milliseconds(1);
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        if (!bf16_outputs_) { std::memcpy(output, out_, outputs_ * 4); return cudaSuccess; }
        const auto* values = reinterpret_cast<const std::uint16_t*>(out_);
        for (std::size_t j = 0; j < outputs_; ++j) {
            const std::uint32_t u = static_cast<std::uint32_t>(values[j]) << 16;
            std::memcpy(output + j, &u, 4);
        }
        return cudaSuccess;
    }

    std::vector<Input> inputs_;
    std::vector<std::size_t> offsets_;
    std::size_t outputs_;
    bool bf16_outputs_;
    int device_ = 0;
    char* in_ = nullptr;
    char* out_ = nullptr;
    volatile std::uint32_t* done_ = nullptr;
    mutable std::mutex mutex_;                                // of the thread
    std::thread thread_;
    std::atomic<bool> stop_{false};
    std::atomic<int> core_{0};                                // of the last call
};

}  // namespace flash_rt
