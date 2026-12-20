// Model-local prefetch and attention for the two fixed Pi0.5 prefix lengths.
#include "pi05_schedule.cuh"
#include <cstdint>
#include <cstddef>

namespace flash_rt {
namespace fp4 {
namespace {

constexpr int kStreamMaxStages = 16;

__device__ __forceinline__ void sp_mbar_init(uint64_t* bar, unsigned count) {
  const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(bar));
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(count) : "memory");
}
__device__ __forceinline__ void sp_mbar_expect_tx(uint64_t* bar, unsigned bytes) {
  const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(bar));
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(bytes) : "memory");
}
// test_wait, not try_wait: an unfinished phase must not suspend the issuing thread.
__device__ __forceinline__ bool sp_mbar_test(uint64_t* bar, unsigned parity) {
  const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(bar));
  unsigned ok;
  asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
               : "=r"(ok) : "r"(a), "r"(parity) : "memory");
  return ok != 0u;
}
__device__ __forceinline__ void sp_bulk_g2s(void* dst, const void* src, unsigned bytes, uint64_t* bar) {
  const unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  const unsigned b = static_cast<unsigned>(__cvta_generic_to_shared(bar));
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(d), "l"(src), "r"(bytes), "r"(b) : "memory");
}
__device__ __forceinline__ int sp_ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

// One issuing thread per warp (T of them), each with its own stages / T ring slots and mbarriers; the chunks of
// every region are dealt round-robin over (CTA, thread), exactly as in the per-launch multi-thread pump. The
// ring state carries over from one unit to the next.
template<int Rows>
__global__ void __launch_bounds__(128) pi05_weight_stream(L2StreamUnits u, const int* progress, int gate_base,
                                                            int stages, unsigned chunk, int T,
                                                            unsigned long long spin_limit) {
  extern __shared__ __align__(1024) uint8_t smem_ring[];
  __shared__ __align__(8) uint64_t bars[kStreamMaxStages];
  if (threadIdx.x == 0) {
    for (int s = 0; s < stages; ++s) sp_mbar_init(&bars[s], 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if ((threadIdx.x & 31) != 0) return;
  const int t = static_cast<int>(threadIdx.x >> 5);
  if (t >= T) return;
  const int sp = stages / T;
  uint64_t* fb = bars + t * sp;
  uint8_t* ring = smem_ring + static_cast<size_t>(t) * sp * chunk;
  int s = 0; unsigned wraps = 0;
  const unsigned cstride = gridDim.x * static_cast<unsigned>(T) * chunk;
  const unsigned issuer = blockIdx.x * 4u + static_cast<unsigned>(t);
  for (int un = 0; un < u.nunits; ++un) {
    if (un > 0 && progress != nullptr) {
      const int lo = gate_base + un;
      unsigned long long spins = 0;
      bool open = false;
      while (!open) {
        open = sp_ld_acquire(progress) >= lo;
        if (!open) {
          if (++spins > spin_limit) break;   // the consumer never arrived: stop pumping rather than hang
          __nanosleep(64);
        }
      }
      if (!open) {

        break;
      }
    }
    const int rend = u.unit_begin[un + 1];
    for (int reg = u.unit_begin[un]; reg < rend; ++reg) {
      const uint8_t* base = static_cast<const uint8_t*>(u.ptr[reg]);
      const unsigned bytes = u.bytes[reg] & ~15u;
      const unsigned region = reg - static_cast<unsigned>(u.unit_begin[un]);
      // Three bits per region: cumulative 24 KiB chunk count modulo eight.
      const unsigned phase = static_cast<unsigned>(((0xbce751058ull) >> (3*region)) & 7ull);
      const unsigned first = (Rows == 0 ? issuer : ((issuer - phase - 3u*un) & 7u)) * chunk;
      for (unsigned off = first; off < bytes; off += cstride) {
        const unsigned n = (bytes - off < chunk) ? (bytes - off) : chunk;
        if (wraps > 0) { while (!sp_mbar_test(&fb[s], (wraps - 1) & 1u)) { } }
        sp_mbar_expect_tx(&fb[s], n);
        sp_bulk_g2s(ring + static_cast<size_t>(s) * chunk, base + off, n, &fb[s]);
        if (++s == sp) { s = 0; ++wraps; }
      }
    }
  }
  // drain: slots [s, sp) were last written in wrap (wraps - 1), slots [0, s) in wrap `wraps`
  if (wraps == 0) {
    for (int j = 0; j < s; ++j) { while (!sp_mbar_test(&fb[j], 0u)) { } }
  } else {
    for (int j = s; j < sp; ++j) { while (!sp_mbar_test(&fb[j], (wraps - 1) & 1u)) { } }
    for (int j = 0; j < s; ++j) { while (!sp_mbar_test(&fb[j], wraps & 1u)) { } }
  }
}


__global__ void pi05_progress(int* progress, int value) {
  if (threadIdx.x == 0)
    asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(progress), "r"(value) : "memory");
}
}  // namespace

int signal_step(int* progress, int value, cudaStream_t stream) {
  pi05_progress<<<1, 32, 0, stream>>>(progress, value);
  return int(cudaGetLastError());
}

int stream_weights(L2StreamUnits const& units, int* progress, int base, int rows, cudaStream_t stream) {
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim = {2, 1, 1};
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(2);
  cfg.blockDim = dim3(128);
  cfg.dynamicSmemBytes = 8 * 24576;
  cfg.stream = stream;
  cfg.attrs = &attr;
  // The two-view lead plan uses independent CTAs and unrotated stripes.
  cfg.numAttrs = rows == 526 ? 0 : 1;
  auto kernel = rows == 526 ? pi05_weight_stream<0> : pi05_weight_stream<782>;
  auto err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 200 * 1024);
  if (err != cudaSuccess) return int(err);
  return int(cudaLaunchKernelEx(&cfg, kernel, units, progress, base, 8, 24576u, 4, 100000ull));
}
}  // namespace fp4
}  // namespace flash_rt

#include <cublasLt.h>
#include "pi05_pdl.cuh"
#include <cuda_fp16.h>

namespace flash_rt::pi05 {
template<int Width>
__global__ void pi05_softmax(__half2* logits) {
  flashrt_pdl_wait_and_trigger();
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + threadIdx.x / 32;
  constexpr int packs = (Width + 63) / 64;
  float2 values[packs];
  float high = -1.e30f;
  #pragma unroll
  for (int p = 0; p < packs; ++p) {
    int col = p * 32 + lane;
    float2 v = col < Width / 2 ? __half22float2(logits[row * (Width / 2) + col])
                               : make_float2(-1.e30f, -1.e30f);
    high = fmaxf(high, fmaxf(v.x, v.y));
    values[p] = v;
  }
  #pragma unroll
  for (int i = 16; i; i >>= 1)
    high = fmaxf(high, __shfl_xor_sync(0xffffffff, high, i));
  float sum = 0.f;
  #pragma unroll
  for (int p = 0; p < packs; ++p) {
    float2& v = values[p];
    v.x = exp2f((v.x - high) * 1.4426950408889634f);
    v.y = exp2f((v.y - high) * 1.4426950408889634f);
    sum = (sum + v.x) + v.y;
  }
  #pragma unroll
  for (int i = 16; i; i >>= 1)
    sum += __shfl_xor_sync(0xffffffff, sum, i);
  float inv;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(sum + 1.e-8f));
  #pragma unroll
  for (int p = 0; p < packs; ++p) {
    int col = p * 32 + lane;
    if (col < Width / 2)
      logits[row * (Width / 2) + col] = __floats2half2_rn(values[p].x * inv, values[p].y * inv);
  }
}

// Each schedule owns its plans. No shared algorithm choice across contexts or models.
namespace {
// Measured inside the decoder graph alongside the prefetch CTAs. The
// heuristic order varies, so match configuration fields on an algorithm
// returned for these descriptors by the installed library.
bool preferred(const cublasLtMatmulAlgo_t& algo, int keys, bool qk) {
  struct Layout { int tile, custom; uint16_t cluster; };
  const Layout want = keys == 536
      ? (qk ? Layout{14, 0, 3} : Layout{12, 0, 4})     // 32x128 2x1, 32x64 4x1
      : (qk ? Layout{396, 3, 6} : Layout{313, 3, 8});  // 128x40 2x2, 64x24 1x4
  auto matches = [&](auto attr, auto expected) {
    decltype(expected) value{};
    size_t bytes = 0;
    return cublasLtMatmulAlgoConfigGetAttribute(&algo, attr, &value, sizeof(value), &bytes)
               == CUBLAS_STATUS_SUCCESS && bytes == sizeof(value) && value == expected;
  };
  return matches(CUBLASLT_ALGO_CONFIG_ID, 66) &&
         matches(CUBLASLT_ALGO_CONFIG_TILE_ID, want.tile) &&
         matches(CUBLASLT_ALGO_CONFIG_STAGES_ID, 35) &&
         matches(CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, want.custom) &&
         matches(CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, 0) &&
         matches(CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, want.cluster);
}

struct Product {
  cublasLtMatmulDesc_t desc{};
  cublasLtMatrixLayout_t a{}, b{}, c{};
  cublasLtMatmulAlgo_t algo{};
  bool ready = false;

  ~Product() {
    if (a) cublasLtMatrixLayoutDestroy(a);
    if (b) cublasLtMatrixLayoutDestroy(b);
    if (c) cublasLtMatrixLayoutDestroy(c);
    if (desc) cublasLtMatmulDescDestroy(desc);
  }

  int run(cublasLtHandle_t lt, bool qk, int keys, const void* x, const void* y,
          void* z, cudaStream_t stream) {
    const float alpha = qk ? 0.0625f : 1.f, zero = 0.f;
    auto execute = [&](const cublasLtMatmulAlgo_t& choice) {
      return cublasLtMatmul(lt, desc, &alpha, x, a, y, b, &zero, z, c, z, c,
                            &choice, nullptr, 0, stream);
    };
    if (!ready) {
      cudaStreamCaptureStatus status;
      if (cudaStreamIsCapturing(stream, &status) != cudaSuccess ||
          status != cudaStreamCaptureStatusNone || desc) return -20;
      auto op = qk ? CUBLAS_OP_T : CUBLAS_OP_N;
      const int m = qk ? keys : 256, k = qk ? 256 : keys;
      if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) ||
          cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op, sizeof(op)) ||
          cublasLtMatrixLayoutCreate(&a, CUDA_R_16F, 256, keys, 256) ||
          cublasLtMatrixLayoutCreate(&b, CUDA_R_16F, k, 80, k) ||
          cublasLtMatrixLayoutCreate(&c, CUDA_R_16F, m, 80, m)) return -21;
      cublasLtMatmulPreference_t pref{};
      if (cublasLtMatmulPreferenceCreate(&pref)) return -22;
      cublasLtMatmulHeuristicResult_t options[16]{};
      int count = 0;
      auto rc = cublasLtMatmulAlgoGetHeuristic(lt, desc, a, b, c, c, pref, 16, options, &count);
      cublasLtMatmulPreferenceDestroy(pref);
      if (rc || !count) return -23;
      for (int i = 0; i < count; ++i) {
        const auto& option = options[i];
        if (option.state != CUBLAS_STATUS_SUCCESS || option.workspaceSize ||
            !preferred(option.algo, keys, qk)) continue;
        const auto status = execute(option.algo);
        if (status != CUBLAS_STATUS_SUCCESS) return int(status);
        algo = option.algo;
        ready = true;
        return 0;
      }
      // Fallback for other library versions or alignments.
      // Prefer PV clusters of four CTAs, and at most four CTAs for QK.
      // A larger PV cluster can stall behind the resident prefetch pair.
      cudaEvent_t start{}, end{};
      if (cudaEventCreate(&start)) return -24;
      if (cudaEventCreate(&end)) { cudaEventDestroy(start); return -24; }
      float best = 1e30f;
      for (int pass = 0; pass < 2 && !ready; ++pass) {
        for (int i = 0; i < count; ++i) {
          const auto& candidate = options[i];
          if (candidate.state != CUBLAS_STATUS_SUCCESS || candidate.workspaceSize) continue;
          uint16_t shape = 0;
          size_t written = 0;
          cublasLtMatmulAlgoConfigGetAttribute(&candidate.algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID,
                                                &shape, sizeof(shape), &written);
          bool four = shape == 4 || shape == 6 || shape == 8;
          bool small = shape == 2 || shape == 3 || shape == 5 || shape == 17 || shape == 31;
          if (!pass && !(four || (qk && small))) continue;
          if (execute(candidate.algo) || cudaEventRecord(start, stream)) continue;
          // Only during setup. Both products overwrite their outputs with beta=0.
          bool valid = true;
          for (int r = 0; r < 48; ++r) {
            if (execute(candidate.algo)) { valid = false; break; }
          }
          float ms = 0;
          if (!valid || cudaEventRecord(end, stream) || cudaEventSynchronize(end) ||
              cudaEventElapsedTime(&ms, start, end)) continue;
          if (ms < best) { best = ms; algo = candidate.algo; ready = true; }
        }
      }
      cudaEventDestroy(start);
      cudaEventDestroy(end);
      if (!ready) return -25;
    }
    return int(execute(algo));
  }
};

struct Attention {
  cublasLtHandle_t lt{};
  Product qk, pv;
  int width{};
  ~Attention() { if (lt) cublasLtDestroy(lt); }
};
}  // namespace

void* new_attention() { return new Attention{}; }
void free_attention(void* p) { delete static_cast<Attention*>(p); }

int attention(void* handle, void* q, const void* k, const void* v, void* logits,
              int keys, cudaStream_t stream) {
  auto& plan = *static_cast<Attention*>(handle);
  if (!plan.lt) {
    if (cublasLtCreate(&plan.lt)) return -1;
    plan.width = keys;
  }
  if (plan.width != keys) return -2;
  // Both supported widths are already multiples of eight. No K/V padding reads.
  int rc = plan.qk.run(plan.lt, true, keys, k, q, logits, stream);
  if (rc) return rc;
  auto ptr = static_cast<__half2*>(logits);
  auto kernel = keys == 536 ? pi05_softmax<536> : pi05_softmax<792>;
  auto err = fp4::launch_maybe_pdl(kernel, dim3(20), dim3(128), 0, stream, ptr);
  if (err != cudaSuccess) return int(err);
  return plan.pv.run(plan.lt, false, keys, v, logits, q, stream);
}
}  // namespace flash_rt::pi05
