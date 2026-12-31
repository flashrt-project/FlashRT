// ================================================================
// FlashRT AMD -- pybind11 bindings for RDNA 3 / 3.5 / 4 BF16 kernels
//
// The Python-facing names include `_rdna` so a caller cannot accidentally
// route an RDNA implementation through a CDNA capability check. Like the
// existing AMD module, this keeps a raw-pointer ABI and never accepts tensors.
// Tensor dtype, shape, contiguity, device, and storage lifetime are validated
// by `flash_rt.amd.hardware.rdna35` before entering this module. The binding
// layer only converts integer device addresses/stream handles and forwards to
// HIP, keeping it independent of the PyTorch C++ ABI.
// ================================================================

#include <pybind11/pybind11.h>

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <string>
#include <string_view>

#include "gemm/hipblaslt_runner_rdna.h"

namespace py = pybind11;

// ── Raw-pointer conversion helpers ──

template <typename T> static T *typed_ptr(uintptr_t address) {
  return reinterpret_cast<T *>(address);
}

template <typename T> static const T *const_typed_ptr(uintptr_t address) {
  return reinterpret_cast<const T *>(address);
}

static hipStream_t to_stream(uintptr_t address) {
  return reinterpret_cast<hipStream_t>(address);
}

static void *to_ptr(uintptr_t address) {
  return reinterpret_cast<void *>(address);
}

// ── Kernel declarations ──
// Definitions live beside their CDNA counterparts under kernels/, attention/,
// and gemm/. RDNA targets build this surface independently of CDNA kernels.

void qkv_rope_rdna(const __hip_bfloat16 *qkv, const __hip_bfloat16 *rope_cos,
                   const __hip_bfloat16 *rope_sin, __hip_bfloat16 *q_out,
                   __hip_bfloat16 *k_out, __hip_bfloat16 *v_out, int rows,
                   int position_start, hipStream_t stream);

void gelu_rdna(const __hip_bfloat16 *input, __hip_bfloat16 *output, int size,
               hipStream_t stream);
void gelu_mul_rdna(const __hip_bfloat16 *gate, const __hip_bfloat16 *up,
                   __hip_bfloat16 *output, int size, hipStream_t stream);
void gelu_mul_merged_rdna(const __hip_bfloat16 *gate_up, __hip_bfloat16 *output,
                          int rows, int width, hipStream_t stream);
void silu_rdna(const __hip_bfloat16 *input, __hip_bfloat16 *output, int size,
               hipStream_t stream);
void residual_rdna(const __hip_bfloat16 *update, const __hip_bfloat16 *residual,
                   const __hip_bfloat16 *gate, __hip_bfloat16 *output, int size,
                   int width, hipStream_t stream);
void layer_norm_rdna(const __hip_bfloat16 *input, const __hip_bfloat16 *weight,
                     const __hip_bfloat16 *bias, __hip_bfloat16 *output,
                     int rows, int width, float epsilon, hipStream_t stream);
void rms_norm_rdna(const __hip_bfloat16 *input, __hip_bfloat16 *output,
                   int rows, int width, float epsilon, hipStream_t stream);
void adarms_rdna(const __hip_bfloat16 *input, const __hip_bfloat16 *modulation,
                 __hip_bfloat16 *output, int rows, int width, float epsilon,
                 hipStream_t stream);
void residual_rms_rdna(const __hip_bfloat16 *update,
                       const __hip_bfloat16 *residual,
                       __hip_bfloat16 *output_sum, __hip_bfloat16 *output_norm,
                       int rows, int width, float epsilon, hipStream_t stream);
void residual_adarms_rdna(const __hip_bfloat16 *update,
                          const __hip_bfloat16 *residual,
                          const __hip_bfloat16 *gate,
                          const __hip_bfloat16 *modulation,
                          __hip_bfloat16 *output_sum,
                          __hip_bfloat16 *output_norm, int rows, int width,
                          float epsilon, hipStream_t stream);
void attention_decoder_gqa_rdna(const __hip_bfloat16 *query,
                                const __hip_bfloat16 *key,
                                const __hip_bfloat16 *value,
                                __hip_bfloat16 *output, int query_rows,
                                int kv_rows, int query_heads, int head_dim,
                                int valid_prefix, int suffix_start, float scale,
                                hipStream_t stream);
void attention_decoder_gqa_splitkey_rdna(
    const __hip_bfloat16 *query, const __hip_bfloat16 *key,
    const __hip_bfloat16 *value, __hip_bfloat16 *output, int query_rows,
    int kv_rows, int query_heads, int head_dim, int valid_prefix,
    int suffix_start, float scale, int keys_per_iteration, hipStream_t stream);
#if defined(FLASHRT_AMD_RDNA3)
void pi05_encoder_geglu_rdna3_w7900d(__hip_bfloat16 *out, const __hip_bfloat16 *x,
                               const __hip_bfloat16 *packed, __hip_bfloat16 *scratch,
                               int rows, hipStream_t stream);
// gfx1100 WMMA row-tile decoder GQA (same raw-pointer ABI as the kernels
// above; the output may alias the query exactly).
void attention_decoder_gqa_wmma_rdna(const __hip_bfloat16 *query,
                                     const __hip_bfloat16 *key,
                                     const __hip_bfloat16 *value,
                                     __hip_bfloat16 *output, int query_rows,
                                     int kv_rows, int query_heads, int head_dim,
                                     int valid_prefix, int suffix_start,
                                     float scale, hipStream_t stream);
// Split-key variant: a partial kernel writes FP32 chunk states into a
// caller-owned workspace and a merge kernel on the same stream writes out.
// Explicit eager streams attach a completion event to the merge. The legacy
// default stream has device lifetime and can be queried at handoff instead.
// A rejected merge sets partial_accepted so its scratch is retired.
size_t attention_decoder_gqa_wmma_split_workspace_rdna();
void attention_decoder_gqa_wmma_split_rdna(
    const __hip_bfloat16 *query, const __hip_bfloat16 *key,
    const __hip_bfloat16 *value, __hip_bfloat16 *output, float *workspace,
    size_t workspace_floats, int query_rows, int kv_rows, int query_heads,
    int head_dim, int valid_prefix, int suffix_start, float scale,
    hipStream_t stream, hipEvent_t completion, bool &partial_accepted);

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <iterator>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace {

// Runs the enclosed HIP calls in relaxed capture mode: in the global mode, a
// potentially unsafe call (an allocation, a free, a query of another stream)
// while any stream of any thread is capturing would invalidate that capture.
class RelaxedCaptureMode {
public:
  RelaxedCaptureMode() { (void)hipThreadExchangeStreamCaptureMode(&mode_); }
  ~RelaxedCaptureMode() { (void)hipThreadExchangeStreamCaptureMode(&mode_); }
  RelaxedCaptureMode(const RelaxedCaptureMode &) = delete;
  RelaxedCaptureMode &operator=(const RelaxedCaptureMode &) = delete;

private:
  hipStreamCaptureMode mode_ = hipStreamCaptureModeRelaxed;
};

// Clears a handled status that HIP left as the thread's last error (for
// example hipErrorNotReady from a query), so no later launch check sees it.
void clear_status(hipError_t status) {
  if (status != hipSuccess && hipPeekAtLastError() == status) {
    (void)hipGetLastError();
  }
}

bool is_legacy_default(hipStream_t stream) {
  return stream == nullptr || stream == hipStreamLegacy;
}

// Scratch and completion state travel together when a workspace is recycled.
// Only eager merges on non-legacy streams record the setup-time event.
struct DecoderGqaBlock {
  float *data = nullptr;
  size_t bytes = 0;
  int device = -1;
  hipEvent_t completion = nullptr;
  hipStream_t eager_stream = nullptr;
  bool pending = false;
  bool tracked = true; // false when an accepted launch has no completion proof
};

// ── Workspace retirement and reclamation ──
// A released workspace (no backend and no graph holds it any more) is
// retired at once, without HIP calls, together with its completion state.
// The next workspace created on the device recycles retired memory, and the
// hand-over rule makes it wait for the memory's own last launch. A worker
// thread returns retired memory to HIP one block at a time, oldest first.
// hipFree waits for the whole device, so a stream parked on a device-side
// wait can hold the block being freed; the other retired blocks stay
// available for recycling meanwhile, so creating and destroying backends
// does not grow device memory. The worker runs in relaxed capture mode, so a
// free cannot invalidate a capture another thread has in progress.
class WorkspaceReclaimer {
public:
  static WorkspaceReclaimer &instance() {
    // Never destroyed: releases may arrive from HIP threads during exit.
    static WorkspaceReclaimer *reclaimer = new WorkspaceReclaimer;
    return *reclaimer;
  }

  // Starts the worker; called during workspace setup, where a failure
  // (for example a thread quota) makes the workspace unavailable instead of
  // reaching a destructor.
  void start() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!worker_started_) {
      std::thread([this] { run(); }).detach();
      worker_started_ = true;
    }
  }

  // Takes the most recently retired recyclable block of `device`, if any.
  bool recycle(int device, size_t bytes, DecoderGqaBlock *block) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto it = retired_.rbegin(); it != retired_.rend(); ++it) {
      if (it->device == device && it->bytes == bytes && it->tracked) {
        *block = *it;
        retired_.erase(std::next(it).base());
        return true;
      }
    }
    return false;
  }

  // Makes no HIP calls and does not throw, so it is safe in destructors and
  // inside HIP callbacks.
  void retire(const DecoderGqaBlock &block) noexcept {
    if (block.data == nullptr) {
      return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (exiting_) {
      return; // the process is exiting and takes its memory with it
    }
    try {
      retired_.push_back(block);
    } catch (...) {
      return; // out of host memory: the device memory is leaked
    }
    wake_.notify_all();
  }

  // Frees the retired blocks in the calling thread, waits for frees in
  // progress elsewhere, and returns the number of blocks still retired or
  // being freed.
  size_t drain() {
    for (;;) {
      DecoderGqaBlock block;
      {
        std::lock_guard<std::mutex> lock(mutex_);
        if (retired_.empty()) {
          break;
        }
        block = retired_.front();
        retired_.erase(retired_.begin());
        ++freeing_;
      }
      free_block(block);
      std::lock_guard<std::mutex> lock(mutex_);
      --freeing_;
      done_.notify_all(); // other drainers may be waiting for this block
    }
    std::unique_lock<std::mutex> lock(mutex_);
    done_.wait_for(lock, std::chrono::seconds(10),
                   [this] { return retired_.empty() && freeing_ == 0; });
    return retired_.size() + freeing_;
  }

  // Retired blocks not yet returned to HIP (including those being freed).
  size_t outstanding() {
    std::lock_guard<std::mutex> lock(mutex_);
    return retired_.size() + freeing_;
  }

  // Blocks allocated from HIP and not yet freed.
  static std::atomic<long long> &allocated() {
    static std::atomic<long long> count{0};
    return count;
  }

private:
  WorkspaceReclaimer() {
    // Runs before the HIP runtime (initialized earlier) is torn down.
    std::atexit([] { instance().stop(); });
  }

  void stop() {
    std::unique_lock<std::mutex> lock(mutex_);
    exiting_ = true;
    retired_.clear();
    wake_.notify_all();
    done_.wait_for(lock, std::chrono::seconds(5),
                   [this] { return freeing_ == 0; });
  }

  void run() {
    std::unique_lock<std::mutex> lock(mutex_);
    for (;;) {
      wake_.wait(lock, [this] { return exiting_ || !retired_.empty(); });
      if (exiting_) {
        return;
      }
      const DecoderGqaBlock block = retired_.front();
      retired_.erase(retired_.begin());
      ++freeing_;
      lock.unlock();
      free_block(block);
      lock.lock();
      --freeing_;
      done_.notify_all();
    }
  }

  static void free_block(const DecoderGqaBlock &block) {
    RelaxedCaptureMode relaxed;
    int previous = 0;
    (void)hipGetDevice(&previous);
    (void)hipSetDevice(block.device);
    if (block.completion != nullptr) {
      clear_status(hipEventDestroy(block.completion));
    }
    if (hipFree(block.data) == hipSuccess) {
      allocated().fetch_sub(1);
    } else {
      (void)hipGetLastError();
    }
    (void)hipSetDevice(previous);
  }

  std::mutex mutex_;
  std::condition_variable wake_;
  std::condition_variable done_;
  std::vector<DecoderGqaBlock> retired_;
  size_t freeing_ = 0;
  bool worker_started_ = false;
  bool exiting_ = false;
};

// ── Split-key decoder workspace ──
// Device scratch for the split-key decoder GQA. Ownership is shared between
// the Python backend that created it and every HIP graph that recorded a
// launch using it, so a graph may outlive the backend. Workspaces are created
// only during backend setup, outside capture. Once the last owner is gone
// the memory is retired (see WorkspaceReclaimer).
class DecoderGqaWorkspace {
public:
  // Both kernels initialize the scratch they consume. A fresh workspace
  // can serve its first stream (including a capture) immediately.
  explicit DecoderGqaWorkspace(size_t bytes) {
    WorkspaceReclaimer &reclaimer = WorkspaceReclaimer::instance();
    reclaimer.start();
    RelaxedCaptureMode relaxed;
    int device = -1;
    if (hipGetDevice(&device) != hipSuccess) {
      (void)hipGetLastError();
      throw std::runtime_error("DecoderGqaWorkspace: no current device");
    }
    if (!reclaimer.recycle(device, bytes, &block_)) {
      void *data = nullptr;
      if (hipMalloc(&data, bytes) != hipSuccess) {
        // The caller handles the failure (the backend falls back to the
        // shared kernel), so it must not stay pending for the next launch
        // check.
        (void)hipGetLastError();
        throw std::runtime_error("DecoderGqaWorkspace: hipMalloc failed");
      }
      WorkspaceReclaimer::allocated().fetch_add(1);
      block_.data = static_cast<float *>(data);
      block_.bytes = bytes;
      block_.device = device;
      const hipError_t status = hipEventCreateWithFlags(
          &block_.completion, hipEventDisableTiming | hipEventReleaseToDevice);
      if (status != hipSuccess) {
        clear_status(status);
        block_.tracked = false;
        reclaimer.retire(block_);
        throw std::runtime_error("DecoderGqaWorkspace: event creation failed");
      }
    }
    live().fetch_add(1);
  }

  // Backend setup: up to `count` workspaces for the current device, created
  // only while `stream` (the caller's current stream) is not capturing, so
  // that capacity is established outside capture; none if it is capturing or
  // its state cannot be read. Stops at the first failed allocation and
  // returns the workspaces created so far.
  static std::vector<std::shared_ptr<DecoderGqaWorkspace>>
  provision(int count, size_t bytes, hipStream_t stream) {
    std::vector<std::shared_ptr<DecoderGqaWorkspace>> pool;
    hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(stream, &status) != hipSuccess) {
      (void)hipGetLastError();
      return pool;
    }
    if (status != hipStreamCaptureStatusNone) {
      return pool;
    }
    for (int index = 0; index < count; ++index) {
      try {
        pool.push_back(std::make_shared<DecoderGqaWorkspace>(bytes));
      } catch (const std::exception &) {
        break;
      }
    }
    return pool;
  }
  DecoderGqaWorkspace(const DecoderGqaWorkspace &) = delete;
  DecoderGqaWorkspace &operator=(const DecoderGqaWorkspace &) = delete;
  ~DecoderGqaWorkspace() {
    WorkspaceReclaimer::instance().retire(block_);
    live().fetch_sub(1);
  }

  float *data() const { return block_.data; }
  size_t bytes() const { return block_.bytes; }

  // Query once at handoff. The event outlives any destroyable stream. The
  // device's legacy default stream itself has device lifetime; querying it
  // avoids a completion marker on every layer of the usual eager path.
  // Callers hold the split submission mutex.
  bool idle() {
    if (!block_.tracked) {
      return false;
    }
    if (block_.pending) {
      RelaxedCaptureMode relaxed;
      const hipError_t status = is_legacy_default(block_.eager_stream)
                                    ? query_default_stream()
                                    : hipEventQuery(block_.completion);
      if (status != hipSuccess) {
        clear_status(status);
        return false;
      }
      block_.pending = false;
    }
    return true;
  }

  // Capture state of a stream: the active capture sequence and its graph,
  // or id -1 when the stream is not capturing. `available` is false when
  // HIP cannot report the state or the capture was invalidated (launches on
  // the stream would fail); callers then use a kernel without a workspace.
  struct CaptureState {
    long long id = -1;
    hipGraph_t graph = nullptr;
    hipStream_t stream = nullptr;
    bool available = true;
  };

  static CaptureState capture_state(hipStream_t stream) {
    hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
    unsigned long long capture_id = 0;
    hipGraph_t graph = nullptr;
    CaptureState state;
    state.stream = stream;
    if (hipStreamGetCaptureInfo_v2(stream, &status, &capture_id, &graph) !=
        hipSuccess) {
      (void)hipGetLastError();
      state.available = false;
      return state;
    }
    if (status == hipStreamCaptureStatusActive) {
      state.id = static_cast<long long>(capture_id);
      state.graph = graph;
    } else if (status != hipStreamCaptureStatusNone) {
      state.available = false; // invalidated
    }
    return state;
  }

  // Raises unless the stream is still in capture state `id`. A change means
  // another host thread began or ended a capture on this stream while the
  // split pair was being submitted: the pair may have been divided between
  // eager execution and the capture, or recorded without the capture owning
  // its workspace. An active capture is therefore invalidated (querying a
  // capturing stream does that), so no graph can keep such a recording.
  //
  // The binding keeps the GIL from the first check to this one. A capture
  // begun from Python needs the GIL again before it can be ended (and in the
  // global and thread-local modes only the beginning thread may end it), so
  // such a capture cannot begin and end entirely inside the window: if it
  // began, it is still active here. Captures driven by native threads that
  // never take the GIL must not race with submissions to the same stream, as
  // for any multi-launch HIP operation.
  static void require_capture_state(hipStream_t stream, long long id) {
    const CaptureState state = capture_state(stream);
    if (state.available && state.id == id) {
      return;
    }
    throw std::runtime_error(
        "attention_decoder_gqa_wmma_split_rdna: the stream began or ended a "
        "capture during the launch (concurrent capture transitions on a stream "
        "that is being submitted to are not supported); any capture in "
        "progress was invalidated");
  }

  // Called while `stream` may be capturing: the captured graph takes a
  // reference that it drops only after it is destroyed and its launches
  // have completed. One reference per capture sequence suffices. Callers
  // hold the split submission mutex.
  static void retain_for_capture(
      const std::shared_ptr<DecoderGqaWorkspace> &workspace,
      hipStream_t stream) {
    workspace->require_device(stream);
    const CaptureState state = capture_state(stream);
    if (!state.available) {
      throw std::runtime_error(
          "DecoderGqaWorkspace: the stream's capture state is unavailable");
    }
    retain_for_capture(workspace, state);
  }

  static void retain_for_capture(
      const std::shared_ptr<DecoderGqaWorkspace> &workspace,
      const CaptureState &state) {
    if (state.id < 0) {
      return;
    }
    if (!workspace->usable_in(state, state.stream)) {
      throw std::runtime_error(
          "DecoderGqaWorkspace: the workspace is held by another graph or "
          "still in use by an eager launch");
    }
    if (workspace->retained_capture_ ==
        static_cast<unsigned long long>(state.id)) {
      return;
    }
    const unsigned long long capture_id =
        static_cast<unsigned long long>(state.id);
    hipGraph_t graph = state.graph;
    auto *owner = new GraphReference(workspace);
    hipUserObject_t object = nullptr;
    if (hipUserObjectCreate(
            &object, owner,
            [](void *pointer) { delete static_cast<GraphReference *>(pointer); },
            1, hipUserObjectNoDestructorSync) != hipSuccess) {
      delete owner;
      throw std::runtime_error("DecoderGqaWorkspace: user object failed");
    }
    if (hipGraphRetainUserObject(graph, object, 1, hipGraphUserObjectMove) !=
        hipSuccess) {
      (void)hipUserObjectRelease(object, 1);
      throw std::runtime_error("DecoderGqaWorkspace: graph retain failed");
    }
    workspace->retained_capture_ = capture_id;
    workspace->retained_stream_ = state.stream;
  }

  // Whether `stream` in `state` may use the workspace now. A workspace that
  // a graph holds may only be used by the capture sequence and stream that
  // recorded it; eager work or another capture would race with the graph's
  // launches, which the host does not order. Otherwise an eager launch on
  // the stream of the latest eager launch is ordered after it by the stream;
  // any other hand-over (another stream, or a capture, whose graph may be
  // launched anywhere) needs the latest eager launch to have finished with
  // the workspace (idle). Callers hold the split submission mutex.
  bool usable_in(const CaptureState &state, hipStream_t stream) {
    if (!block_.tracked) {
      return false; // quarantine also covers the graph that held this slot
    }
    if (graph_references_.load() != 0) {
      return state.id >= 0 &&
             static_cast<unsigned long long>(state.id) == retained_capture_ &&
             stream == retained_stream_;
    }
    if (state.id < 0 && block_.pending && stream == block_.eager_stream &&
        stream != hipStreamPerThread) {
      return true;
    }
    return idle();
  }

  // Query the permanent default stream on the device which owns the scratch.
  // A capture on a blocking stream can make this stream's state unavailable.
  // Do not query a stream for completion unless its state is known eager.
  hipError_t query_default_stream() const {
    int current = -1;
    hipError_t status = hipGetDevice(&current);
    if (status != hipSuccess) {
      return status;
    }
    if (current != block_.device) {
      status = hipSetDevice(block_.device);
      if (status != hipSuccess) {
        return status;
      }
    }
    const CaptureState state = capture_state(nullptr);
    status = state.available && state.id < 0 ? hipStreamQuery(nullptr)
                                             : hipErrorNotReady;
    if (current != block_.device && hipSetDevice(current) != hipSuccess) {
      (void)hipGetLastError();
      throw std::runtime_error("DecoderGqaWorkspace: could not restore device");
    }
    return status;
  }

  // Default handles resolve on the calling thread's current device. Every
  // explicit stream carries its own device, even if another one is current.
  void require_device(hipStream_t stream) const {
    hipDevice_t device = -1;
    const hipError_t status =
        is_legacy_default(stream) || stream == hipStreamPerThread
            ? hipGetDevice(&device)
            : hipStreamGetDevice(stream, &device);
    if (status != hipSuccess) {
      clear_status(status);
      throw std::invalid_argument(
          "attention_decoder_gqa_wmma_split_rdna: cannot determine stream device");
    }
    if (device != block_.device) {
      throw std::invalid_argument(
          "attention_decoder_gqa_wmma_split_rdna: the workspace belongs to "
          "another device than the stream");
    }
  }

  // Launches the split pair on `stream`, recording the completion of an
  // eager pair. Callers hold the split submission mutex and checked
  // usable_in.
  void launch(const __hip_bfloat16 *query, const __hip_bfloat16 *key,
              const __hip_bfloat16 *value, __hip_bfloat16 *output,
              int query_rows, int kv_rows, int query_heads, int head_dim,
              int valid_prefix, int suffix_start, float scale,
              hipStream_t stream, long long capture_id) {
    const bool eager = capture_id < 0;
    const hipEvent_t completion =
        eager && !is_legacy_default(stream) ? block_.completion : nullptr;
    bool partial_accepted = false;
    try {
      attention_decoder_gqa_wmma_split_rdna(
          query, key, value, output, block_.data, block_.bytes / sizeof(float),
          query_rows, kv_rows, query_heads, head_dim, valid_prefix,
          suffix_start, scale, stream, completion, partial_accepted);
      require_capture_state(stream, capture_id);
    } catch (...) {
      if (partial_accepted) {
        // A rejected merge, or a transition between eager and captured
        // submission, leaves the last use unproven. Only hipFree may
        // reclaim this scratch once all graph owners have released it.
        block_.tracked = false;
        // Even a rejected merge can leave an accepted partial in a graph.
        // That graph might not own the scratch if it started after preflight.
        if (capture_state(stream).id >= 0) {
          (void)hipStreamQuery(stream); // invalidate the incomplete recording
          (void)hipGetLastError();
        }
      }
      throw;
    }
    if (eager) {
      block_.eager_stream = stream;
      block_.pending = true;
    }
  }

  // Number of HIP graphs (or abandoned captures not yet destroyed) that
  // still hold this workspace. HIP releases a graph's reference only after
  // the graph is destroyed and its launches have finished, so a workspace
  // with no graph references and no active capture may be lent again.
  int graph_references() const { return graph_references_.load(); }

  static int live_count() { return live().load(); }

private:
  // A graph's share of the workspace; destroyed by the HIP user-object
  // destructor, so it must not call HIP.
  struct GraphReference {
    explicit GraphReference(std::shared_ptr<DecoderGqaWorkspace> owned)
        : workspace(std::move(owned)) {
      workspace->graph_references_.fetch_add(1);
    }
    ~GraphReference() { workspace->graph_references_.fetch_sub(1); }
    std::shared_ptr<DecoderGqaWorkspace> workspace;
  };

  static std::atomic<int> &live() {
    static std::atomic<int> count{0};
    return count;
  }

  DecoderGqaBlock block_;
  // Capture sequence that already holds a reference (none yet).
  unsigned long long retained_capture_ = ~0ull;
  hipStream_t retained_stream_ = nullptr;
  std::atomic<int> graph_references_{0};
};

// Serializes split-key submissions (check, retain, both launches, re-check).
std::mutex &split_submission_mutex() {
  static std::mutex *mutex = new std::mutex;
  return *mutex;
}

} // namespace
#endif
void attention_encoder_gqa_rdna(const __hip_bfloat16 *query,
                                const __hip_bfloat16 *key,
                                const __hip_bfloat16 *value,
                                __hip_bfloat16 *output, int query_rows,
                                int valid_kv_rows, int query_heads,
                                int head_dim, hipStream_t stream);
#if defined(FLASHRT_AMD_RDNA3)
void pi05_decoder_w7900d_rdna(const __hip_bfloat16 *input, const __hip_bfloat16 *packed,
                         __hip_bfloat16 *out, int rows, int columns, int inner,
                         hipStream_t stream);
#endif
void smallm_wmma_bf16_rdna(const __hip_bfloat16 *input,
                           const __hip_bfloat16 *weight_nt,
                           const __hip_bfloat16 *bias, __hip_bfloat16 *output,
                           int rows, int columns, int inner,
                           hipStream_t stream);
void smallm_wmma_bf16_residual_rdna(const __hip_bfloat16 *input,
                                    const __hip_bfloat16 *weight_nt,
                                    const __hip_bfloat16 *bias,
                                    __hip_bfloat16 *output, int rows,
                                    int columns, int inner, hipStream_t stream);

void moe_forward_rdna(const __hip_bfloat16 *input,
                      const __hip_bfloat16 *routing, const int *selected,
                      const __hip_bfloat16 *gate, const __hip_bfloat16 *up,
                      const __hip_bfloat16 *down, int *counts, int *rows,
                      int *slots, __hip_bfloat16 *intermediate,
                      float *routes_output, float *output, int tokens,
                      int hidden, int experts, int top_k, int width,
                      hipStream_t stream);
void moe_forward_packed_rdna(const __hip_bfloat16 *input,
                             const __hip_bfloat16 *routing, const int *selected,
                             const __hip_bfloat16 *gate_up,
                             const __hip_bfloat16 *down, int *counts, int *rows,
                             int *slots, __hip_bfloat16 *intermediate,
                             float *routes_output, float *output, int tokens,
                             int hidden, int experts, int top_k, int width,
                             hipStream_t stream);
void moe_topk_rdna(const float *logits, const float *bias,
                   __hip_bfloat16 *routing, int *selected, int rows,
                   int experts, int top_k, float scale, hipStream_t stream);
void moe_pack_compact_rdna(const __hip_bfloat16 *raw, unsigned char *blob,
                           const unsigned int *metadata, int tiles, bool gate,
                           hipStream_t stream);
void moe_forward_compact_rdna(
    const __hip_bfloat16 *input, const __hip_bfloat16 *routing,
    const int *selected, const unsigned char *gate_blob,
    const unsigned char *down_blob, const unsigned int *gate_metadata,
    const unsigned int *down_metadata, int *counts, int *rows, int *slots,
    __hip_bfloat16 *intermediate, float *routes_output, float *output,
    int tokens, int hidden, int experts, int top_k, int width,
    hipStream_t stream);

void q_norm_rope_pack_rdna(const __hip_bfloat16 *input,
                           const __hip_bfloat16 *weight, const float *cosine,
                           const float *sine, float *output, int rows,
                           int heads, int groups, float epsilon,
                           hipStream_t stream);
void k_norm_rope_cache_rdna(const __hip_bfloat16 *key,
                            const __hip_bfloat16 *value,
                            const __hip_bfloat16 *weight, const float *cosine,
                            const float *sine, const int64_t *row_map,
                            float *key_cache, float *value_cache, int prefix,
                            int heads, float epsilon, hipStream_t stream);
void residual_rms_router_rdna(const __hip_bfloat16 *update,
                              const __hip_bfloat16 *residual,
                              const __hip_bfloat16 *weight, const float *gamma,
                              const float *beta, __hip_bfloat16 *summed,
                              __hip_bfloat16 *output, float *router_input,
                              int rows, float epsilon, hipStream_t stream);
void rms_norm_affine_rdna(const __hip_bfloat16 *input,
                          const __hip_bfloat16 *weight, __hip_bfloat16 *output,
                          int rows, int width, float epsilon,
                          hipStream_t stream);
void ada_rms_norm_fp32_rdna(const __hip_bfloat16 *input,
                            const __hip_bfloat16 *weight, const float *gamma,
                            const float *beta, __hip_bfloat16 *output, int rows,
                            int width, float epsilon, hipStream_t stream);
void residual_rms_affine_rdna(const void *update,
                              const __hip_bfloat16 *residual,
                              const __hip_bfloat16 *shared,
                              const __hip_bfloat16 *weight, const float *gamma,
                              const float *beta, __hip_bfloat16 *summed,
                              __hip_bfloat16 *output, int rows, int width,
                              float epsilon, hipStream_t stream);
void rotate_half_rdna(const void *input, const void *cosine, const void *sine,
                      void *output, int rows, int heads, int dim,
                      int row_stride, int head_stride, int cosine_stride,
                      int sine_stride, bool input_fp32, bool coeff_fp32,
                      bool output_fp32, hipStream_t stream);
void silu_bf16_rdna(const __hip_bfloat16 *gate, const __hip_bfloat16 *up,
                    __hip_bfloat16 *output, int size, hipStream_t stream);
void attention_pack_kv_rdna(const float *key, const float *value,
                            const float *suffix_key,
                            const __hip_bfloat16 *suffix_value,
                            float *packed_key, float *packed_value,
                            int prefix_rows, int suffix_rows, int heads,
                            int kv_heads, int dim, int key_stride,
                            int value_stride, int suffix_key_stride,
                            int suffix_value_stride, hipStream_t stream);
void attention_softmax_fp32_rdna(const float *scores, const bool *mask,
                                 float *probs, int queries, int keys, int heads,
                                 float scale, hipStream_t stream);
void attention_store_bf16_rdna(const float *input, __hip_bfloat16 *output,
                               int queries, int heads, int dim,
                               hipStream_t stream);
void attention_pack_q_fp32_rdna(const float *input, float *output, int queries,
                                int heads, int groups, int dim,
                                int query_stride, hipStream_t stream);
void attention_rope_pack_fp32_rdna(
    const __hip_bfloat16 *query, const __hip_bfloat16 *key,
    const __hip_bfloat16 *value, const float *cosine, const float *sine,
    float *packed_query, float *packed_key, float *packed_value, int queries,
    int heads, int kv_heads, int dim, int query_stride, int key_stride,
    int value_stride, int cosine_stride, int sine_stride, hipStream_t stream);
void attention_softmax_gqa_fp32_rdna(const float *scores, const bool *mask,
                                     float *probs, int queries, int keys,
                                     int heads, int groups, float scale,
                                     hipStream_t stream);
void attention_store_gqa_bf16_rdna(const float *input, __hip_bfloat16 *output,
                                   int queries, int heads, int groups, int dim,
                                   hipStream_t stream);
void attention_softmax_bf16_rdna(const __hip_bfloat16 *scores,
                                 __hip_bfloat16 *probs, int queries, int keys,
                                 int heads, float scale, hipStream_t stream);
void attention_store_bshd_rdna(const __hip_bfloat16 *input,
                               __hip_bfloat16 *output, int queries, int heads,
                               int dim, hipStream_t stream);

PYBIND11_MODULE(flash_rt_amd_kernels, module) {
  module.doc() = "FlashRT AMD RDNA BF16 kernels (raw-pointer ABI)";

  // ── Runtime/build identity ──

  module.def("build_info", []() {
    py::dict info;
    info["platform"] = "hip";
    info["backend"] = "rdna";
    info["wave_size"] = 32;
#ifdef FLASHRT_AMD_GPU_ARCH
    constexpr std::string_view gpu_arch = FLASHRT_AMD_GPU_ARCH;
    static_assert(gpu_arch == "gfx1100" || gpu_arch == "gfx1151" ||
                      gpu_arch == "gfx1201",
                  "Unsupported RDNA build target");
    info["gpu_arch"] = std::string(gpu_arch);
    info["hardware"] = gpu_arch == "gfx1100" ? "amd_rdna3"
                       : gpu_arch == "gfx1151" ? "amd_rdna35"
                                               : "amd_rdna4";
#endif
    int runtime_version = 0;
    (void)hipRuntimeGetVersion(&runtime_version);
    info["hip_runtime_version"] = runtime_version;
    return info;
  });

  module.def("device_arch", []() {
    int device = 0;
    if (hipGetDevice(&device) != hipSuccess) {
      return std::string("none");
    }
    hipDeviceProp_t properties{};
    if (hipGetDeviceProperties(&properties, device) != hipSuccess) {
      return std::string("unknown");
    }
    return std::string(properties.gcnArchName);
  });

  // ── Stateful hipBLASLt runner ──

  py::class_<RdnaGemmRunner>(module, "RdnaGemmRunner")
      .def(py::init<>())
#if defined(FLASHRT_AMD_RDNA3)
      .def("prefer_bf16_nt", &RdnaGemmRunner::prefer_bf16_nt,
           py::arg("rows"), py::arg("columns"), py::arg("inner"),
           py::arg("tile"), py::arg("variant") = "")
#endif
      .def("enable_lazy_autotune", &RdnaGemmRunner::enable_lazy_autotune,
           py::arg("num_algorithms") = 16)
      .def("begin_bf16_nt_calibration",
           &RdnaGemmRunner::begin_bf16_nt_calibration, py::arg("rows"),
           py::arg("columns"), py::arg("inner"), py::arg("biased"),
           py::arg("num_algorithms") = 32)
      .def("end_bf16_nt_calibration", &RdnaGemmRunner::end_bf16_nt_calibration)
      .def("begin_fp32_gqa_pv_calibration",
           &RdnaGemmRunner::begin_fp32_gqa_pv_calibration,
           py::arg("num_algorithms") = 16)
      .def("end_fp32_gqa_pv_calibration",
           &RdnaGemmRunner::end_fp32_gqa_pv_calibration)
      .def(
          "bf16_bmm",
          [](RdnaGemmRunner &self, uintptr_t input, uintptr_t weight,
             uintptr_t output, int rows, int columns, int inner,
             int input_stride, int weight_stride, int output_stride,
             int input_batch_stride, int weight_batch_stride,
             int output_batch_stride, int batches, bool transposed,
             uintptr_t stream) {
            self.bf16_bmm(to_ptr(input), to_ptr(weight), to_ptr(output), rows,
                          columns, inner, input_stride, weight_stride,
                          output_stride, input_batch_stride,
                          weight_batch_stride, output_batch_stride, batches,
                          transposed, to_stream(stream));
          },
          py::arg("input"), py::arg("weight"), py::arg("output"),
          py::arg("rows"), py::arg("columns"), py::arg("inner"),
          py::arg("input_stride"), py::arg("weight_stride"),
          py::arg("output_stride"), py::arg("input_batch_stride"),
          py::arg("weight_batch_stride"), py::arg("output_batch_stride"),
          py::arg("batches"), py::arg("transposed"), py::arg("stream") = 0)
      .def(
          "fp32_bmm",
          [](RdnaGemmRunner &self, uintptr_t input, uintptr_t weight,
             uintptr_t output, int rows, int columns, int inner,
             int input_stride, int weight_stride, int output_stride,
             int input_batch_stride, int weight_batch_stride,
             int output_batch_stride, int batches, bool transposed,
             uintptr_t stream) {
            self.fp32_bmm(to_ptr(input), to_ptr(weight), to_ptr(output), rows,
                          columns, inner, input_stride, weight_stride,
                          output_stride, input_batch_stride,
                          weight_batch_stride, output_batch_stride, batches,
                          transposed,
                          to_stream(stream));
          },
          py::arg("input"), py::arg("weight"), py::arg("output"),
          py::arg("rows"), py::arg("columns"), py::arg("inner"),
          py::arg("input_stride"), py::arg("weight_stride"),
          py::arg("output_stride"), py::arg("input_batch_stride"),
          py::arg("weight_batch_stride"), py::arg("output_batch_stride"),
          py::arg("batches"), py::arg("transposed"), py::arg("stream") = 0)
      .def(
          "fp32_gqa_bmm",
          [](RdnaGemmRunner &self, uintptr_t input, uintptr_t weight,
             uintptr_t output, int queries, int keys, int dim, int heads,
             int kv_heads, int query_stride, bool transposed,
             uintptr_t stream) {
            self.fp32_gqa_bmm(to_ptr(input), to_ptr(weight), to_ptr(output),
                              queries, keys, dim, heads, kv_heads, query_stride,
                              transposed, to_stream(stream));
          },
          py::arg("input"), py::arg("weight"), py::arg("output"),
          py::arg("queries"), py::arg("keys"), py::arg("dim"), py::arg("heads"),
          py::arg("kv_heads"), py::arg("query_stride"), py::arg("transposed"),
          py::arg("stream") = 0)
      .def(
          "fp32_nt",
          [](RdnaGemmRunner &self, uintptr_t input, uintptr_t weight,
             uintptr_t output, int rows, int columns, int inner,
             int weight_stride, int output_stride, uintptr_t stream) {
            self.fp32_nt(to_ptr(input), to_ptr(weight), to_ptr(output), rows,
                         columns, inner, weight_stride, output_stride,
                         to_stream(stream));
          },
          py::arg("input"), py::arg("weight"), py::arg("output"),
          py::arg("rows"), py::arg("columns"), py::arg("inner"),
          py::arg("weight_stride"), py::arg("output_stride"),
          py::arg("stream") = 0)
      .def(
          "bf16_nt",
          [](RdnaGemmRunner &self, uintptr_t input, uintptr_t weight,
             uintptr_t output, uintptr_t bias, int rows, int columns, int inner,
             int weight_stride, int output_stride, uintptr_t stream) {
            self.bf16_nt(to_ptr(input), to_ptr(weight), to_ptr(output),
                         to_ptr(bias), rows, columns, inner, weight_stride,
                         output_stride, to_stream(stream));
          },
          py::arg("input"), py::arg("weight"), py::arg("output"),
          py::arg("bias"), py::arg("rows"), py::arg("columns"),
          py::arg("inner"), py::arg("weight_stride"), py::arg("output_stride"),
          py::arg("stream") = 0)
      .def(
          "bf16_nt_pair",
          [](RdnaGemmRunner &self, uintptr_t input, uintptr_t weight,
             uintptr_t output, int rows, int reference_rows, int columns,
             int inner, uintptr_t stream) {
            self.bf16_nt_pair(to_ptr(input), to_ptr(weight), to_ptr(output),
                              rows, reference_rows, columns, inner,
                              to_stream(stream));
          },
          py::arg("input"), py::arg("weight"), py::arg("output"),
          py::arg("rows"), py::arg("reference_rows"), py::arg("columns"),
          py::arg("inner"), py::arg("stream") = 0)
      .def(
          "fp32_gqa_bmm_rows",
          [](RdnaGemmRunner &self, uintptr_t input, uintptr_t weight,
             uintptr_t output, int queries, int reference_queries, int keys,
             int dim, int heads, int kv_heads, int query_stride,
             bool transposed, uintptr_t stream) {
            self.fp32_gqa_bmm_rows(to_ptr(input), to_ptr(weight),
                                   to_ptr(output), queries, reference_queries,
                                   keys, dim, heads, kv_heads, query_stride,
                                   transposed, to_stream(stream));
          },
          py::arg("input"), py::arg("weight"), py::arg("output"),
          py::arg("queries"), py::arg("reference_queries"), py::arg("keys"),
          py::arg("dim"), py::arg("heads"), py::arg("kv_heads"),
          py::arg("query_stride"), py::arg("transposed"), py::arg("stream") = 0)
      .def(
          "bf16_nt_rows",
          [](RdnaGemmRunner &self, uintptr_t input, uintptr_t weight,
             uintptr_t output, uintptr_t bias, int rows, int reference_rows,
             int columns, int inner, int weight_stride, int output_stride,
             uintptr_t stream) {
            self.bf16_nt_rows(to_ptr(input), to_ptr(weight), to_ptr(output),
                              to_ptr(bias), rows, reference_rows, columns,
                              inner, weight_stride, output_stride,
                              to_stream(stream));
          },
          py::arg("input"), py::arg("weight"), py::arg("output"),
          py::arg("bias"), py::arg("rows"), py::arg("reference_rows"),
          py::arg("columns"), py::arg("inner"), py::arg("weight_stride"),
          py::arg("output_stride"), py::arg("stream") = 0)
      .def(
          "bf16_nn",
          [](RdnaGemmRunner &self, uintptr_t input, uintptr_t weight,
             uintptr_t output, int rows, int columns, int inner,
             int weight_stride, int output_stride, uintptr_t stream) {
            self.bf16_nn(to_ptr(input), to_ptr(weight), to_ptr(output), rows,
                         columns, inner, weight_stride, output_stride,
                         to_stream(stream));
          },
          py::arg("input"), py::arg("weight"), py::arg("output"),
          py::arg("rows"), py::arg("columns"), py::arg("inner"),
          py::arg("weight_stride"), py::arg("output_stride"),
          py::arg("stream") = 0)
      .def(
          "bf16_nn_bias",
          [](RdnaGemmRunner &self, uintptr_t input, uintptr_t weight,
             uintptr_t output, uintptr_t bias, int rows, int columns, int inner,
             int weight_stride, int output_stride, uintptr_t stream) {
            self.bf16_nn_bias(to_ptr(input), to_ptr(weight), to_ptr(output),
                              to_ptr(bias), rows, columns, inner, weight_stride,
                              output_stride, to_stream(stream));
          },
          py::arg("input"), py::arg("weight"), py::arg("output"),
          py::arg("bias"), py::arg("rows"), py::arg("columns"),
          py::arg("inner"), py::arg("weight_stride"), py::arg("output_stride"),
          py::arg("stream") = 0)
      .def(
          "autotune_bf16_nn",
          [](RdnaGemmRunner &self, uintptr_t input, uintptr_t weight,
             uintptr_t output, int rows, int columns, int inner,
             int weight_stride, int output_stride, int num_algorithms,
             uintptr_t stream) {
            self.autotune_bf16_nn(to_ptr(input), to_ptr(weight), to_ptr(output),
                                  rows, columns, inner, weight_stride,
                                  output_stride, num_algorithms,
                                  to_stream(stream));
          },
          py::arg("input"), py::arg("weight"), py::arg("output"),
          py::arg("rows"), py::arg("columns"), py::arg("inner"),
          py::arg("weight_stride"), py::arg("output_stride"),
          py::arg("num_algorithms") = 16, py::arg("stream") = 0)
      .def(
          "autotune_bf16_nn_bias",
          [](RdnaGemmRunner &self, uintptr_t input, uintptr_t weight,
             uintptr_t output, uintptr_t bias, int rows, int columns, int inner,
             int weight_stride, int output_stride, int num_algorithms,
             uintptr_t stream) {
            self.autotune_bf16_nn_bias(
                to_ptr(input), to_ptr(weight), to_ptr(output), to_ptr(bias),
                rows, columns, inner, weight_stride, output_stride,
                num_algorithms, to_stream(stream));
          },
          py::arg("input"), py::arg("weight"), py::arg("output"),
          py::arg("bias"), py::arg("rows"), py::arg("columns"),
          py::arg("inner"), py::arg("weight_stride"), py::arg("output_stride"),
          py::arg("num_algorithms") = 16, py::arg("stream") = 0);

  // ── Stateless native kernels ──

  module.def("qkv_rope_rdna",
             [](uintptr_t q_out, uintptr_t k_out, uintptr_t v_out,
                uintptr_t qkv, uintptr_t rope_cos, uintptr_t rope_sin, int rows,
                int position_start, uintptr_t stream) {
               qkv_rope_rdna(const_typed_ptr<__hip_bfloat16>(qkv),
                             const_typed_ptr<__hip_bfloat16>(rope_cos),
                             const_typed_ptr<__hip_bfloat16>(rope_sin),
                             typed_ptr<__hip_bfloat16>(q_out),
                             typed_ptr<__hip_bfloat16>(k_out),
                             typed_ptr<__hip_bfloat16>(v_out), rows,
                             position_start, to_stream(stream));
             });

  module.def(
      "rotate_half_rdna",
      [](uintptr_t input, uintptr_t cosine, uintptr_t sine, uintptr_t output,
         int rows, int heads, int dim, int row_stride, int head_stride,
         int cosine_stride, int sine_stride, bool input_fp32, bool coeff_fp32,
         bool output_fp32, uintptr_t stream) {
        rotate_half_rdna(to_ptr(input), to_ptr(cosine), to_ptr(sine),
                         to_ptr(output), rows, heads, dim, row_stride,
                         head_stride, cosine_stride, sine_stride, input_fp32,
                         coeff_fp32, output_fp32, to_stream(stream));
      });

  module.def("layer_norm_rdna", [](uintptr_t output, uintptr_t input,
                                   uintptr_t weight, uintptr_t bias, int rows,
                                   int width, float epsilon, uintptr_t stream) {
    layer_norm_rdna(const_typed_ptr<__hip_bfloat16>(input),
                    const_typed_ptr<__hip_bfloat16>(weight),
                    const_typed_ptr<__hip_bfloat16>(bias),
                    typed_ptr<__hip_bfloat16>(output), rows, width, epsilon,
                    to_stream(stream));
  });

  module.def("rms_norm_rdna", [](uintptr_t output, uintptr_t input, int rows,
                                 int width, float epsilon, uintptr_t stream) {
    rms_norm_rdna(const_typed_ptr<__hip_bfloat16>(input),
                  typed_ptr<__hip_bfloat16>(output), rows, width, epsilon,
                  to_stream(stream));
  });

  module.def("rms_norm_affine_rdna",
             [](uintptr_t input, uintptr_t weight, uintptr_t output, int rows,
                int width, float epsilon, uintptr_t stream) {
               rms_norm_affine_rdna(const_typed_ptr<__hip_bfloat16>(input),
                                    const_typed_ptr<__hip_bfloat16>(weight),
                                    typed_ptr<__hip_bfloat16>(output), rows,
                                    width, epsilon, to_stream(stream));
             });

  module.def("adarms_rdna",
             [](uintptr_t output, uintptr_t input, uintptr_t modulation,
                int rows, int width, float epsilon, uintptr_t stream) {
               adarms_rdna(const_typed_ptr<__hip_bfloat16>(input),
                           const_typed_ptr<__hip_bfloat16>(modulation),
                           typed_ptr<__hip_bfloat16>(output), rows, width,
                           epsilon, to_stream(stream));
             });

  module.def("ada_rms_norm_fp32_rdna", [](uintptr_t input, uintptr_t weight,
                                          uintptr_t gamma, uintptr_t beta,
                                          uintptr_t output, int rows, int width,
                                          float epsilon, uintptr_t stream) {
    ada_rms_norm_fp32_rdna(
        const_typed_ptr<__hip_bfloat16>(input),
        const_typed_ptr<__hip_bfloat16>(weight), const_typed_ptr<float>(gamma),
        const_typed_ptr<float>(beta), typed_ptr<__hip_bfloat16>(output), rows,
        width, epsilon, to_stream(stream));
  });

  module.def("residual_rms_affine_rdna",
             [](uintptr_t update, uintptr_t residual, uintptr_t shared,
                uintptr_t weight, uintptr_t gamma, uintptr_t beta,
                uintptr_t summed, uintptr_t output, int rows, int width,
                float epsilon, uintptr_t stream) {
               residual_rms_affine_rdna(
                   to_ptr(update), const_typed_ptr<__hip_bfloat16>(residual),
                   const_typed_ptr<__hip_bfloat16>(shared),
                   const_typed_ptr<__hip_bfloat16>(weight),
                   const_typed_ptr<float>(gamma), const_typed_ptr<float>(beta),
                   typed_ptr<__hip_bfloat16>(summed),
                   typed_ptr<__hip_bfloat16>(output), rows, width, epsilon,
                   to_stream(stream));
             });

  module.def("q_norm_rope_pack_rdna",
             [](uintptr_t input, uintptr_t weight, uintptr_t cosine,
                uintptr_t sine, uintptr_t output, int rows, int heads,
                int groups, float epsilon, uintptr_t stream) {
               q_norm_rope_pack_rdna(const_typed_ptr<__hip_bfloat16>(input),
                                     const_typed_ptr<__hip_bfloat16>(weight),
                                     const_typed_ptr<float>(cosine),
                                     const_typed_ptr<float>(sine),
                                     typed_ptr<float>(output), rows, heads,
                                     groups, epsilon, to_stream(stream));
             });

  module.def("k_norm_rope_cache_rdna",
             [](uintptr_t key, uintptr_t value, uintptr_t weight,
                uintptr_t cosine, uintptr_t sine, uintptr_t row_map,
                uintptr_t key_cache, uintptr_t value_cache, int prefix,
                int heads, float epsilon, uintptr_t stream) {
               k_norm_rope_cache_rdna(
                   const_typed_ptr<__hip_bfloat16>(key),
                   const_typed_ptr<__hip_bfloat16>(value),
                   const_typed_ptr<__hip_bfloat16>(weight),
                   const_typed_ptr<float>(cosine), const_typed_ptr<float>(sine),
                   const_typed_ptr<int64_t>(row_map),
                   typed_ptr<float>(key_cache), typed_ptr<float>(value_cache),
                   prefix, heads, epsilon, to_stream(stream));
             });

  module.def(
      "residual_rms_router_rdna",
      [](uintptr_t update, uintptr_t residual, uintptr_t weight,
         uintptr_t gamma, uintptr_t beta, uintptr_t summed, uintptr_t output,
         uintptr_t router_input, int rows, float epsilon, uintptr_t stream) {
        residual_rms_router_rdna(
            const_typed_ptr<__hip_bfloat16>(update),
            const_typed_ptr<__hip_bfloat16>(residual),
            const_typed_ptr<__hip_bfloat16>(weight),
            const_typed_ptr<float>(gamma), const_typed_ptr<float>(beta),
            typed_ptr<__hip_bfloat16>(summed),
            typed_ptr<__hip_bfloat16>(output), typed_ptr<float>(router_input),
            rows, epsilon, to_stream(stream));
      });

  module.def("gelu_rdna", [](uintptr_t output, uintptr_t input, int size,
                             uintptr_t stream) {
    gelu_rdna(const_typed_ptr<__hip_bfloat16>(input),
              typed_ptr<__hip_bfloat16>(output), size, to_stream(stream));
  });

  module.def("gelu_mul_rdna", [](uintptr_t output, uintptr_t gate, uintptr_t up,
                                 int size, uintptr_t stream) {
    gelu_mul_rdna(const_typed_ptr<__hip_bfloat16>(gate),
                  const_typed_ptr<__hip_bfloat16>(up),
                  typed_ptr<__hip_bfloat16>(output), size, to_stream(stream));
  });

  module.def("gelu_mul_merged_rdna", [](uintptr_t output, uintptr_t gate_up,
                                        int rows, int width, uintptr_t stream) {
    gelu_mul_merged_rdna(const_typed_ptr<__hip_bfloat16>(gate_up),
                         typed_ptr<__hip_bfloat16>(output), rows, width,
                         to_stream(stream));
  });

  module.def("silu_rdna", [](uintptr_t output, uintptr_t input, int size,
                             uintptr_t stream) {
    silu_rdna(const_typed_ptr<__hip_bfloat16>(input),
              typed_ptr<__hip_bfloat16>(output), size, to_stream(stream));
  });

  module.def("silu_bf16_rdna", [](uintptr_t gate, uintptr_t up,
                                  uintptr_t output, int size,
                                  uintptr_t stream) {
    silu_bf16_rdna(const_typed_ptr<__hip_bfloat16>(gate),
                   const_typed_ptr<__hip_bfloat16>(up),
                   typed_ptr<__hip_bfloat16>(output), size, to_stream(stream));
  });

  module.def("residual_rdna", [](uintptr_t output, uintptr_t update,
                                 uintptr_t residual, uintptr_t gate, int size,
                                 int width, uintptr_t stream) {
    residual_rdna(const_typed_ptr<__hip_bfloat16>(update),
                  const_typed_ptr<__hip_bfloat16>(residual),
                  gate == 0 ? nullptr : const_typed_ptr<__hip_bfloat16>(gate),
                  typed_ptr<__hip_bfloat16>(output), size, width,
                  to_stream(stream));
  });

  module.def("residual_rms_rdna",
             [](uintptr_t output_sum, uintptr_t output_norm, uintptr_t update,
                uintptr_t residual, int rows, int width, float epsilon,
                uintptr_t stream) {
               residual_rms_rdna(const_typed_ptr<__hip_bfloat16>(update),
                                 const_typed_ptr<__hip_bfloat16>(residual),
                                 typed_ptr<__hip_bfloat16>(output_sum),
                                 typed_ptr<__hip_bfloat16>(output_norm), rows,
                                 width, epsilon, to_stream(stream));
             });

  module.def("residual_adarms_rdna",
             [](uintptr_t output_sum, uintptr_t output_norm, uintptr_t update,
                uintptr_t residual, uintptr_t gate, uintptr_t modulation,
                int rows, int width, float epsilon, uintptr_t stream) {
               residual_adarms_rdna(const_typed_ptr<__hip_bfloat16>(update),
                                    const_typed_ptr<__hip_bfloat16>(residual),
                                    const_typed_ptr<__hip_bfloat16>(gate),
                                    const_typed_ptr<__hip_bfloat16>(modulation),
                                    typed_ptr<__hip_bfloat16>(output_sum),
                                    typed_ptr<__hip_bfloat16>(output_norm),
                                    rows, width, epsilon, to_stream(stream));
             });

  // ── Attention kernels ──

  module.def(
      "attention_decoder_gqa_rdna",
      [](uintptr_t output, uintptr_t query, uintptr_t key, uintptr_t value,
         int query_rows, int kv_rows, int query_heads, int head_dim,
         int valid_prefix, int suffix_start, float scale, uintptr_t stream) {
        attention_decoder_gqa_rdna(
            const_typed_ptr<__hip_bfloat16>(query),
            const_typed_ptr<__hip_bfloat16>(key),
            const_typed_ptr<__hip_bfloat16>(value),
            typed_ptr<__hip_bfloat16>(output), query_rows, kv_rows, query_heads,
            head_dim, valid_prefix, suffix_start, scale, to_stream(stream));
      });

  module.def("attention_decoder_gqa_splitkey_rdna",
             [](uintptr_t output, uintptr_t query, uintptr_t key,
                uintptr_t value, int query_rows, int kv_rows, int query_heads,
                int head_dim, int valid_prefix, int suffix_start, float scale,
                int keys_per_iteration, uintptr_t stream) {
               attention_decoder_gqa_splitkey_rdna(
                   const_typed_ptr<__hip_bfloat16>(query),
                   const_typed_ptr<__hip_bfloat16>(key),
                   const_typed_ptr<__hip_bfloat16>(value),
                   typed_ptr<__hip_bfloat16>(output), query_rows, kv_rows,
                   query_heads, head_dim, valid_prefix, suffix_start, scale,
                   keys_per_iteration, to_stream(stream));
             });

#if defined(FLASHRT_AMD_RDNA3)
  // BF16 out[M,16384], X[M,2048], packed[1024,128,2,2,16,8],
  // scratch >= ceil(M/16)*16*4096 BF16 elements. All four buffers are disjoint.
  module.def("pi05_encoder_geglu_rdna3_w7900d",
             [](uintptr_t out, uintptr_t x, uintptr_t packed, uintptr_t scratch,
                int rows, uintptr_t stream) {
               pi05_encoder_geglu_rdna3_w7900d(
                   typed_ptr<__hip_bfloat16>(out), const_typed_ptr<__hip_bfloat16>(x),
                   const_typed_ptr<__hip_bfloat16>(packed), typed_ptr<__hip_bfloat16>(scratch),
                   rows, to_stream(stream));
             });

  module.def(
      "attention_decoder_gqa_wmma_rdna",
      [](uintptr_t output, uintptr_t query, uintptr_t key, uintptr_t value,
         int query_rows, int kv_rows, int query_heads, int head_dim,
         int valid_prefix, int suffix_start, float scale, uintptr_t stream) {
        attention_decoder_gqa_wmma_rdna(
            const_typed_ptr<__hip_bfloat16>(query),
            const_typed_ptr<__hip_bfloat16>(key),
            const_typed_ptr<__hip_bfloat16>(value),
            typed_ptr<__hip_bfloat16>(output), query_rows, kv_rows, query_heads,
            head_dim, valid_prefix, suffix_start, scale, to_stream(stream));
      },
      "Experimental comparison kernel, not used by runtime dispatch and not "
      "required: stateless single-dispatch gfx1100 WMMA decoder GQA.");

  py::class_<DecoderGqaWorkspace, std::shared_ptr<DecoderGqaWorkspace>>(
      module, "DecoderGqaWorkspaceRdna")
      .def(py::init([]() {
        return std::make_shared<DecoderGqaWorkspace>(
            attention_decoder_gqa_wmma_split_workspace_rdna() * sizeof(float));
      }))
      .def_property_readonly(
          "address",
          [](const DecoderGqaWorkspace &self) {
            return reinterpret_cast<uintptr_t>(self.data());
          })
      .def_property_readonly("bytes", &DecoderGqaWorkspace::bytes)
      .def_property_readonly("graph_references",
                             &DecoderGqaWorkspace::graph_references)
      // Nonblocking check of the last eager merge, if any.
      .def_property_readonly(
          "idle",
          [](DecoderGqaWorkspace &self) {
            std::lock_guard<std::mutex> submission(split_submission_mutex());
            return self.idle();
          })
      .def(
          "retain_for_capture",
          [](const std::shared_ptr<DecoderGqaWorkspace> &self,
             uintptr_t stream) {
            std::lock_guard<std::mutex> submission(split_submission_mutex());
            DecoderGqaWorkspace::retain_for_capture(self, to_stream(stream));
          })
      // Backend setup; see DecoderGqaWorkspace::provision.
      .def_static(
          "provision",
          [](int count, uintptr_t stream) {
            py::list pool;
            for (const auto &workspace : DecoderGqaWorkspace::provision(
                     count,
                     attention_decoder_gqa_wmma_split_workspace_rdna() *
                         sizeof(float),
                     to_stream(stream))) {
              pool.append(py::cast(workspace));
            }
            return pool;
          },
          py::arg("count"), py::arg("stream"))
      .def_static("live_count", &DecoderGqaWorkspace::live_count)
      // Device memory blocks allocated for workspaces and not yet freed
      // (live, retired or being freed).
      .def_static("allocated_count",
                  [] { return WorkspaceReclaimer::allocated().load(); })
      // Retired workspace memory not yet returned to HIP.
      .def_static("pending_frees",
                  [] { return WorkspaceReclaimer::instance().outstanding(); })
      // Returns retired workspace memory to HIP now; returns the number of
      // blocks still pending. hipFree synchronizes the device, which may wait
      // for work that another Python thread has yet to submit, so the GIL is
      // released meanwhile.
      .def_static("release_deferred",
                  [] { return WorkspaceReclaimer::instance().drain(); },
                  py::call_guard<py::gil_scoped_release>());

  // expected_capture: the stream state the caller claimed the workspace for,
  // the capture id from stream_capture_id_rdna or -1 for eager work. If the
  // stream has started or ended a capture since then, its capture state is
  // unavailable, or the workspace may not change hands yet (a graph holds
  // it, or its latest eager launch on another stream has not finished with
  // it; see DecoderGqaWorkspace::usable_in), nothing is recorded or launched
  // and the call returns False, so the caller can use a kernel that needs no
  // workspace. The default (-2) accepts any available state. Returns True
  // after launching both kernels. Raises if the stream and workspace belong
  // to different devices, if a launch fails (the merge is not submitted
  // after a failed partial launch), or if
  // the stream's capture state changes while they are submitted (see
  // require_capture_state).
  module.def(
      "attention_decoder_gqa_wmma_split_rdna",
      [](uintptr_t output, uintptr_t query, uintptr_t key, uintptr_t value,
         const std::shared_ptr<DecoderGqaWorkspace> &workspace, int query_rows,
         int kv_rows, int query_heads, int head_dim, int valid_prefix,
         int suffix_start, float scale, uintptr_t stream,
         long long expected_capture) {
        if (!workspace) {
          throw std::invalid_argument(
              "attention_decoder_gqa_wmma_split_rdna: workspace is required");
        }
        const hipStream_t hip_stream = to_stream(stream);
        std::lock_guard<std::mutex> submission(split_submission_mutex());
        workspace->require_device(hip_stream);
        const DecoderGqaWorkspace::CaptureState state =
            DecoderGqaWorkspace::capture_state(hip_stream);
        if (!state.available ||
            (expected_capture != -2 && state.id != expected_capture) ||
            !workspace->usable_in(state, hip_stream)) {
          return false;
        }
        // The graph being captured (if any) must own the workspace before
        // either kernel is recorded.
        DecoderGqaWorkspace::retain_for_capture(workspace, state);
        workspace->launch(const_typed_ptr<__hip_bfloat16>(query),
                          const_typed_ptr<__hip_bfloat16>(key),
                          const_typed_ptr<__hip_bfloat16>(value),
                          typed_ptr<__hip_bfloat16>(output), query_rows,
                          kv_rows, query_heads, head_dim, valid_prefix,
                          suffix_start, scale, hip_stream, state.id);
        return true;
      },
      py::arg("output"), py::arg("query"), py::arg("key"), py::arg("value"),
      py::arg("workspace").none(false), py::arg("query_rows"),
      py::arg("kv_rows"),
      py::arg("query_heads"), py::arg("head_dim"), py::arg("valid_prefix"),
      py::arg("suffix_start"), py::arg("scale"), py::arg("stream"),
      py::arg("expected_capture") = -2);

  // Identity of the active capture sequence on a stream, -1 when the stream
  // is not capturing, or -3 when its state is unavailable: HIP cannot report
  // it (the query error is not left pending) or the capture was invalidated.
  // Lets callers give each captured graph its own workspace without
  // allocating during capture, and use a kernel without one otherwise.
  module.def("stream_capture_id_rdna", [](uintptr_t stream) -> long long {
    const DecoderGqaWorkspace::CaptureState state =
        DecoderGqaWorkspace::capture_state(to_stream(stream));
    return state.available ? state.id : -3;
  });
#endif

  module.def("attention_encoder_gqa_rdna",
             [](uintptr_t output, uintptr_t query, uintptr_t key,
                uintptr_t value, int query_rows, int valid_kv_rows,
                int query_heads, int head_dim, uintptr_t stream) {
               attention_encoder_gqa_rdna(
                   const_typed_ptr<__hip_bfloat16>(query),
                   const_typed_ptr<__hip_bfloat16>(key),
                   const_typed_ptr<__hip_bfloat16>(value),
                   typed_ptr<__hip_bfloat16>(output), query_rows,
                   valid_kv_rows, query_heads, head_dim, to_stream(stream));
             });

  module.def("attention_softmax_bf16_rdna", [](uintptr_t scores,
                                               uintptr_t probs, int queries,
                                               int keys, int heads, float scale,
                                               uintptr_t stream) {
    attention_softmax_bf16_rdna(const_typed_ptr<__hip_bfloat16>(scores),
                                typed_ptr<__hip_bfloat16>(probs), queries, keys,
                                heads, scale, to_stream(stream));
  });
  module.def("attention_store_bshd_rdna", [](uintptr_t input, uintptr_t output,
                                             int queries, int heads, int dim,
                                             uintptr_t stream) {
    attention_store_bshd_rdna(const_typed_ptr<__hip_bfloat16>(input),
                              typed_ptr<__hip_bfloat16>(output), queries, heads,
                              dim, to_stream(stream));
  });
  module.def("attention_pack_kv_rdna",
             [](uintptr_t k, uintptr_t v, uintptr_t sk, uintptr_t sv,
                uintptr_t pk, uintptr_t pv, int prefix, int suffix, int heads,
                int kv_heads, int dim, int k_stride, int v_stride,
                int sk_stride, int sv_stride, uintptr_t stream) {
               attention_pack_kv_rdna(
                   const_typed_ptr<float>(k), const_typed_ptr<float>(v),
                   const_typed_ptr<float>(sk),
                   const_typed_ptr<__hip_bfloat16>(sv), typed_ptr<float>(pk),
                   typed_ptr<float>(pv), prefix, suffix, heads, kv_heads, dim,
                   k_stride, v_stride, sk_stride, sv_stride, to_stream(stream));
             });
  module.def("attention_softmax_fp32_rdna",
             [](uintptr_t scores, uintptr_t mask, uintptr_t probs, int queries,
                int keys, int heads, float scale, uintptr_t stream) {
               attention_softmax_fp32_rdna(
                   const_typed_ptr<float>(scores), const_typed_ptr<bool>(mask),
                   typed_ptr<float>(probs), queries, keys, heads, scale,
                   to_stream(stream));
             });
  module.def("attention_store_bf16_rdna", [](uintptr_t input, uintptr_t output,
                                             int queries, int heads, int dim,
                                             uintptr_t stream) {
    attention_store_bf16_rdna(const_typed_ptr<float>(input),
                              typed_ptr<__hip_bfloat16>(output), queries, heads,
                              dim, to_stream(stream));
  });

  module.def("attention_rope_pack_fp32_rdna",
             [](uintptr_t query, uintptr_t key, uintptr_t value,
                uintptr_t cosine, uintptr_t sine, uintptr_t packed_query,
                uintptr_t packed_key, uintptr_t packed_value, int queries,
                int heads, int kv_heads, int dim, int query_stride,
                int key_stride, int value_stride, int cosine_stride,
                int sine_stride, uintptr_t stream) {
               attention_rope_pack_fp32_rdna(
                   const_typed_ptr<__hip_bfloat16>(query),
                   const_typed_ptr<__hip_bfloat16>(key),
                   const_typed_ptr<__hip_bfloat16>(value),
                   const_typed_ptr<float>(cosine), const_typed_ptr<float>(sine),
                   typed_ptr<float>(packed_query), typed_ptr<float>(packed_key),
                   typed_ptr<float>(packed_value), queries, heads, kv_heads,
                   dim, query_stride, key_stride, value_stride, cosine_stride,
                   sine_stride, to_stream(stream));
             });
  module.def("attention_pack_q_fp32_rdna",
             [](uintptr_t input, uintptr_t output, int queries, int heads,
                int groups, int dim, int stride, uintptr_t stream) {
               attention_pack_q_fp32_rdna(
                   const_typed_ptr<float>(input), typed_ptr<float>(output),
                   queries, heads, groups, dim, stride, to_stream(stream));
             });
  module.def("attention_softmax_gqa_fp32_rdna",
             [](uintptr_t scores, uintptr_t mask, uintptr_t probs, int queries,
                int keys, int heads, int groups, float scale,
                uintptr_t stream) {
               attention_softmax_gqa_fp32_rdna(
                   const_typed_ptr<float>(scores), const_typed_ptr<bool>(mask),
                   typed_ptr<float>(probs), queries, keys, heads, groups, scale,
                   to_stream(stream));
             });
  module.def("attention_store_gqa_bf16_rdna",
             [](uintptr_t input, uintptr_t output, int queries, int heads,
                int groups, int dim, uintptr_t stream) {
               attention_store_gqa_bf16_rdna(const_typed_ptr<float>(input),
                                             typed_ptr<__hip_bfloat16>(output),
                                             queries, heads, groups, dim,
                                             to_stream(stream));
             });

  // ── Routed BF16 MoE ──

  module.def("moe_topk_rdna", [](uintptr_t logits, uintptr_t bias,
                                 uintptr_t routing, uintptr_t selected,
                                 int rows, int experts, int top_k, float scale,
                                 uintptr_t stream) {
    moe_topk_rdna(const_typed_ptr<float>(logits), const_typed_ptr<float>(bias),
                  typed_ptr<__hip_bfloat16>(routing), typed_ptr<int>(selected),
                  rows, experts, top_k, scale, to_stream(stream));
  });

  module.def("moe_forward_rdna",
             [](uintptr_t input, uintptr_t routing, uintptr_t selected,
                uintptr_t gate, uintptr_t up, uintptr_t down, uintptr_t counts,
                uintptr_t rows, uintptr_t slots, uintptr_t intermediate,
                uintptr_t routes_output, uintptr_t output, int tokens,
                int hidden, int experts, int top_k, int width,
                uintptr_t stream) {
               moe_forward_rdna(const_typed_ptr<__hip_bfloat16>(input),
                                const_typed_ptr<__hip_bfloat16>(routing),
                                const_typed_ptr<int>(selected),
                                const_typed_ptr<__hip_bfloat16>(gate),
                                const_typed_ptr<__hip_bfloat16>(up),
                                const_typed_ptr<__hip_bfloat16>(down),
                                typed_ptr<int>(counts), typed_ptr<int>(rows),
                                typed_ptr<int>(slots),
                                typed_ptr<__hip_bfloat16>(intermediate),
                                typed_ptr<float>(routes_output),
                                typed_ptr<float>(output), tokens, hidden,
                                experts, top_k, width, to_stream(stream));
             });

  module.def(
      "moe_forward_packed_rdna",
      [](uintptr_t input, uintptr_t routing, uintptr_t selected,
         uintptr_t gate_up, uintptr_t down, uintptr_t counts, uintptr_t rows,
         uintptr_t slots, uintptr_t intermediate, uintptr_t routes_output,
         uintptr_t output, int tokens, int hidden, int experts, int top_k,
         int width, uintptr_t stream) {
        moe_forward_packed_rdna(
            const_typed_ptr<__hip_bfloat16>(input),
            const_typed_ptr<__hip_bfloat16>(routing),
            const_typed_ptr<int>(selected),
            const_typed_ptr<__hip_bfloat16>(gate_up),
            const_typed_ptr<__hip_bfloat16>(down), typed_ptr<int>(counts),
            typed_ptr<int>(rows), typed_ptr<int>(slots),
            typed_ptr<__hip_bfloat16>(intermediate),
            typed_ptr<float>(routes_output), typed_ptr<float>(output), tokens,
            hidden, experts, top_k, width, to_stream(stream));
      });

  module.def("moe_pack_compact_rdna",
             [](uintptr_t raw, uintptr_t blob, uintptr_t metadata, int tiles,
                bool gate, uintptr_t stream) {
               moe_pack_compact_rdna(const_typed_ptr<__hip_bfloat16>(raw),
                                     typed_ptr<unsigned char>(blob),
                                     const_typed_ptr<unsigned int>(metadata),
                                     tiles, gate, to_stream(stream));
             });

  module.def(
      "moe_forward_compact_rdna",
      [](uintptr_t input, uintptr_t routing, uintptr_t selected,
         uintptr_t gate_blob, uintptr_t down_blob, uintptr_t gate_metadata,
         uintptr_t down_metadata, uintptr_t counts, uintptr_t rows,
         uintptr_t slots, uintptr_t intermediate, uintptr_t routes_output,
         uintptr_t output, int tokens, int hidden, int experts, int top_k,
         int width, uintptr_t stream) {
        moe_forward_compact_rdna(
            const_typed_ptr<__hip_bfloat16>(input),
            const_typed_ptr<__hip_bfloat16>(routing),
            const_typed_ptr<int>(selected),
            const_typed_ptr<unsigned char>(gate_blob),
            const_typed_ptr<unsigned char>(down_blob),
            const_typed_ptr<unsigned int>(gate_metadata),
            const_typed_ptr<unsigned int>(down_metadata),
            typed_ptr<int>(counts), typed_ptr<int>(rows), typed_ptr<int>(slots),
            typed_ptr<__hip_bfloat16>(intermediate),
            typed_ptr<float>(routes_output), typed_ptr<float>(output), tokens,
            hidden, experts, top_k, width, to_stream(stream));
      });

  // ── Small-M WMMA kernels ──

#if defined(FLASHRT_AMD_RDNA3)
  // BF16 X[10,K], packed W[N/16,K/16,16,16], Y[10,N].
  module.def("pi05_decoder_w7900d_rdna",
             [](uintptr_t output, uintptr_t input, uintptr_t packed,
                int rows, int columns, int inner, uintptr_t stream) {
               pi05_decoder_w7900d_rdna(
                   const_typed_ptr<__hip_bfloat16>(input),
                   const_typed_ptr<__hip_bfloat16>(packed),
                   typed_ptr<__hip_bfloat16>(output), rows, columns, inner,
                   to_stream(stream));
             });
#endif
  module.def("smallm_wmma_bf16_rdna", [](uintptr_t output, uintptr_t input,
                                         uintptr_t weight_nt, uintptr_t bias,
                                         int rows, int columns, int inner,
                                         uintptr_t stream) {
    smallm_wmma_bf16_rdna(const_typed_ptr<__hip_bfloat16>(input),
                          const_typed_ptr<__hip_bfloat16>(weight_nt),
                          bias == 0 ? nullptr
                                    : const_typed_ptr<__hip_bfloat16>(bias),
                          typed_ptr<__hip_bfloat16>(output), rows, columns,
                          inner, to_stream(stream));
  });

  module.def("smallm_wmma_bf16_residual_rdna",
             [](uintptr_t output, uintptr_t input, uintptr_t weight_nt,
                uintptr_t bias, int rows, int columns, int inner,
                uintptr_t stream) {
               smallm_wmma_bf16_residual_rdna(
                   const_typed_ptr<__hip_bfloat16>(input),
                   const_typed_ptr<__hip_bfloat16>(weight_nt),
                   bias == 0 ? nullptr : const_typed_ptr<__hip_bfloat16>(bias),
                   typed_ptr<__hip_bfloat16>(output), rows, columns, inner,
                   to_stream(stream));
             });
}
