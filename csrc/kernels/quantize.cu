// ================================================================
// FlashRT — Quantization kernels (dtype-generic FP8, BF16-only NVFP4)
// FP8 dynamic/static, device-only, L2 prefetch, NVFP4 (SM120+)
// FP8 kernels support: __half (FP16), __nv_bfloat16 (BF16) input
// ================================================================

#include "quantize.cuh"
#include "kernel_policy.h"
#include "pdl_launch.cuh"
#include "common.cuh"
#include "norm.cuh"
#include "activation.cuh"


// ── FP8 Quantize ──
// Two-pass: 1) find abs max, 2) scale and convert

template<typename T>
__global__ void absmax_kernel(const T* __restrict__ x, float* max_val, int n) {
    using T2 = typename packed2<T>::type;
    extern __shared__ float shared[];
    const T2* x2 = reinterpret_cast<const T2*>(x);
    int n2 = n >> 1;
    float local_max = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n2; i += gridDim.x * blockDim.x) {
        T2 val = x2[i];
        local_max = fmaxf(local_max, fmaxf(fabsf(to_f32(val.x)), fabsf(to_f32(val.y))));
    }
    // Warp-level max reduction
    local_max = warp_reduce_max(local_max);
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    if (lane == 0) shared[warp_id] = local_max;
    __syncthreads();
    int num_warps = blockDim.x >> 5;
    local_max = (threadIdx.x < num_warps) ? shared[threadIdx.x] : 0.0f;
    if (warp_id == 0) local_max = warp_reduce_max(local_max);
    if (threadIdx.x == 0) atomicMax((int*)max_val, __float_as_int(local_max));
}

FVK_KERNEL_INSTANTIATE(__global__ void absmax_kernel<__half>(const __half*, float*, int))
FVK_KERNEL_INSTANTIATE(__global__ void absmax_kernel<__nv_bfloat16>(const __nv_bfloat16*, float*, int))

// Verbatim production quant_fp8_static_k: 4 elem/thread, packed uint32 store
__global__ void quantize_fp8_kernel(const __half* in, __nv_fp8_e4m3* out, const float* descale_ptr, int n) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i >= n) return;
    float inv_scale = 1.0f / fmaxf(*descale_ptr, 1e-12f);
    const __half2* in2 = reinterpret_cast<const __half2*>(in);
    __half2 vA = in2[i/2], vB = in2[i/2+1];
    float fv[4] = {__half2float(vA.x), __half2float(vA.y),
                   __half2float(vB.x), __half2float(vB.y)};
    __nv_fp8_e4m3 fp8_pack[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        fp8_pack[j] = __nv_fp8_e4m3(fminf(fmaxf(fv[j] * inv_scale, -448.f), 448.f));
    }
    *reinterpret_cast<uint32_t*>(out + i) = *reinterpret_cast<uint32_t*>(fp8_pack);
}

// Keep BF16 template for non-encoder paths
template<typename T>
__global__ void quantize_fp8_kernel_generic(const T* __restrict__ input,
                                     __nv_fp8_e4m3* __restrict__ output,
                                     const float* scale, int n) {
    using T2 = typename packed2<T>::type;
    const T2* in2 = reinterpret_cast<const T2*>(input);
    int n2 = n >> 1;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n2) {
        float inv_s = 1.0f / (*scale);
        T2 val = in2[idx];
        float v0 = to_f32(val.x) * inv_s, v1 = to_f32(val.y) * inv_s;
        output[2*idx]   = __nv_fp8_e4m3(fminf(fmaxf(v0, -448.0f), 448.0f));
        output[2*idx+1] = __nv_fp8_e4m3(fminf(fmaxf(v1, -448.0f), 448.0f));
    }
}

FVK_KERNEL_INSTANTIATE(__global__ void quantize_fp8_kernel_generic<__half>(const __half*, __nv_fp8_e4m3*, const float*, int))
FVK_KERNEL_INSTANTIATE(__global__ void quantize_fp8_kernel_generic<__nv_bfloat16>(const __nv_bfloat16*, __nv_fp8_e4m3*, const float*, int))

float quantize_fp8(const __nv_bfloat16* input, __nv_fp8_e4m3* output,
                   float* d_scale, int n, cudaStream_t stream) {
    float* d_max;
    cudaMalloc(&d_max, sizeof(float));
    cudaMemset(d_max, 0, sizeof(float));
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    if (blocks > 1024) blocks = 1024;
    absmax_kernel<__nv_bfloat16><<<blocks, threads, threads * sizeof(float), stream>>>(input, d_max, n);

    float h_max;
    cudaMemcpyAsync(&h_max, d_max, sizeof(float), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    float scale = h_max / 448.0f;
    if (scale < 1e-12f) scale = 1e-12f;
    cudaMemcpyAsync(d_scale, &scale, sizeof(float), cudaMemcpyHostToDevice, stream);

    int n2 = n >> 1;
    blocks = (n2 + threads - 1) / threads;
    quantize_fp8_kernel_generic<__nv_bfloat16><<<blocks, threads, 0, stream>>>(input, output, d_scale, n);

    cudaFree(d_max);
    return scale;
}

float quantize_fp8_fp16(const __half* input, __nv_fp8_e4m3* output,
                        float* d_scale, int n, cudaStream_t stream) {
    float* d_max;
    cudaMalloc(&d_max, sizeof(float));
    cudaMemset(d_max, 0, sizeof(float));
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    if (blocks > 1024) blocks = 1024;
    absmax_kernel<__half><<<blocks, threads, threads * sizeof(float), stream>>>(input, d_max, n);

    float h_max;
    cudaMemcpyAsync(&h_max, d_max, sizeof(float), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    float scale = h_max / 448.0f;
    if (scale < 1e-12f) scale = 1e-12f;
    cudaMemcpyAsync(d_scale, &scale, sizeof(float), cudaMemcpyHostToDevice, stream);

    int n2 = n >> 1;
    blocks = (n2 + threads - 1) / threads;
    quantize_fp8_kernel_generic<__half><<<blocks, threads, 0, stream>>>(input, output, d_scale, n);

    cudaFree(d_max);
    return scale;
}

// ── FP8 Quantize Device-Only (CUDA Graph compatible) ──
__global__ void compute_scale_kernel(const float* d_absmax, float* d_scale) {
    float amax = *d_absmax;
    float scale = amax / 448.0f;
    if (scale < 1e-12f) scale = 1e-12f;
    *d_scale = scale;
}

__global__ void fp8_accumulate_scale_max_kernel(const float* src_scale,
                                                float* dst_scale) {
    float scale = *src_scale;
    atomicMax(reinterpret_cast<int*>(dst_scale), __float_as_int(scale));
}

void fp8_accumulate_scale_max(const float* src_scale, float* dst_scale,
                              cudaStream_t stream) {
    fp8_accumulate_scale_max_kernel<<<1, 1, 0, stream>>>(src_scale, dst_scale);
}

// Static FP8 quantize: uses pre-computed scale on device (no absmax, no reduction)
void quantize_fp8_static(const __nv_bfloat16* input, __nv_fp8_e4m3* output,
                          const float* d_scale, int n, cudaStream_t stream) {
    int n2 = n >> 1;
    int threads = 256;
    int blocks = (n2 + threads - 1) / threads;
    quantize_fp8_kernel_generic<__nv_bfloat16><<<blocks, threads, 0, stream>>>(input, output, d_scale, n);
}

__global__ void dequantize_fp8_static_bf16_kernel(
        const __nv_fp8_e4m3* __restrict__ input,
        __nv_bfloat16* __restrict__ output,
        const float* __restrict__ scale,
        int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float s = *scale;
    for (int i = idx; i < n; i += gridDim.x * blockDim.x) {
        output[i] = __float2bfloat16(static_cast<float>(input[i]) * s);
    }
}

void dequantize_fp8_static_bf16(const __nv_fp8_e4m3* input,
                                __nv_bfloat16* output,
                                const float* d_scale, int n,
                                cudaStream_t stream) {
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    if (blocks > 4096) blocks = 4096;
    dequantize_fp8_static_bf16_kernel<<<blocks, threads, 0, stream>>>(
        input, output, d_scale, n);
}

__global__ void dequantize_fp8_static_bf16_2_kernel(
        const __nv_fp8_e4m3* __restrict__ in0,
        const __nv_fp8_e4m3* __restrict__ in1,
        __nv_bfloat16* __restrict__ out0,
        __nv_bfloat16* __restrict__ out1,
        const float* __restrict__ s0,
        const float* __restrict__ s1,
        int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float fs0 = *s0;
    float fs1 = *s1;
    for (int i = idx; i < n; i += gridDim.x * blockDim.x) {
        out0[i] = __float2bfloat16(static_cast<float>(in0[i]) * fs0);
        out1[i] = __float2bfloat16(static_cast<float>(in1[i]) * fs1);
    }
}

void dequantize_fp8_static_bf16_2(
        const __nv_fp8_e4m3* in0, const __nv_fp8_e4m3* in1,
        __nv_bfloat16* out0, __nv_bfloat16* out1,
        const float* s0, const float* s1,
        int n, cudaStream_t stream) {
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    if (blocks > 4096) blocks = 4096;
    dequantize_fp8_static_bf16_2_kernel<<<blocks, threads, 0, stream>>>(
        in0, in1, out0, out1, s0, s1, n);
}

__global__ void dequantize_fp8_static_bf16_6_kernel(
        const __nv_fp8_e4m3* __restrict__ in0,
        const __nv_fp8_e4m3* __restrict__ in1,
        const __nv_fp8_e4m3* __restrict__ in2,
        const __nv_fp8_e4m3* __restrict__ in3,
        const __nv_fp8_e4m3* __restrict__ in4,
        const __nv_fp8_e4m3* __restrict__ in5,
        __nv_bfloat16* __restrict__ out0,
        __nv_bfloat16* __restrict__ out1,
        __nv_bfloat16* __restrict__ out2,
        __nv_bfloat16* __restrict__ out3,
        __nv_bfloat16* __restrict__ out4,
        __nv_bfloat16* __restrict__ out5,
        const float* __restrict__ s0,
        const float* __restrict__ s1,
        const float* __restrict__ s2,
        const float* __restrict__ s3,
        const float* __restrict__ s4,
        const float* __restrict__ s5,
        int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float fs0 = *s0;
    float fs1 = *s1;
    float fs2 = *s2;
    float fs3 = *s3;
    float fs4 = *s4;
    float fs5 = *s5;
    for (int i = idx; i < n; i += gridDim.x * blockDim.x) {
        out0[i] = __float2bfloat16(static_cast<float>(in0[i]) * fs0);
        out1[i] = __float2bfloat16(static_cast<float>(in1[i]) * fs1);
        out2[i] = __float2bfloat16(static_cast<float>(in2[i]) * fs2);
        out3[i] = __float2bfloat16(static_cast<float>(in3[i]) * fs3);
        out4[i] = __float2bfloat16(static_cast<float>(in4[i]) * fs4);
        out5[i] = __float2bfloat16(static_cast<float>(in5[i]) * fs5);
    }
}

void dequantize_fp8_static_bf16_6(
        const __nv_fp8_e4m3* in0, const __nv_fp8_e4m3* in1,
        const __nv_fp8_e4m3* in2, const __nv_fp8_e4m3* in3,
        const __nv_fp8_e4m3* in4, const __nv_fp8_e4m3* in5,
        __nv_bfloat16* out0, __nv_bfloat16* out1,
        __nv_bfloat16* out2, __nv_bfloat16* out3,
        __nv_bfloat16* out4, __nv_bfloat16* out5,
        const float* s0, const float* s1, const float* s2,
        const float* s3, const float* s4, const float* s5,
        int n, cudaStream_t stream) {
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    if (blocks > 4096) blocks = 4096;
    dequantize_fp8_static_bf16_6_kernel<<<blocks, threads, 0, stream>>>(
        in0, in1, in2, in3, in4, in5,
        out0, out1, out2, out3, out4, out5,
        s0, s1, s2, s3, s4, s5, n);
}

void quantize_fp8_static_fp16(const __half* input, __nv_fp8_e4m3* output,
                               const float* d_scale, int n, cudaStream_t stream) {
    // 4 elem/thread, matching production quant_fp8_static_k
    int threads = 256;
    int blocks = (n / 4 + threads - 1) / threads;
    quantize_fp8_kernel<<<blocks, threads, 0, stream>>>(input, output, d_scale, n);
}

// ── L2 Weight Prefetch ──
// Issues PTX prefetch.global.L2 hints for weight data, pulling it into L2 cache.
// Runs before the next GEMM so weights are warm when cuBLASLt reads them.
// Lightweight: no compute, just address hints to memory controller.
__global__ void prefetch_l2_kernel(const char* __restrict__ data, int num_cachelines) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_cachelines) {
        const char* addr = data + idx * 128;  // L2 cacheline = 128 bytes
        asm volatile("prefetch.global.L2 [%0];" :: "l"(addr));
    }
}

void prefetch_l2(const void* data, size_t num_bytes, cudaStream_t stream) {
    int num_cachelines = (num_bytes + 127) / 128;
    int threads = 256;
    int blocks = (num_cachelines + threads - 1) / threads;
    if (blocks > 4096) blocks = 4096;
    prefetch_l2_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const char*>(data), num_cachelines);
}

// gate_residual_ada_norm_fp8 is defined in fusion.cu

void quantize_fp8_device(const __nv_bfloat16* input, __nv_fp8_e4m3* output,
                          float* d_scale, int n, cudaStream_t stream) {
    cudaMemsetAsync(d_scale, 0, sizeof(float), stream);

    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    if (blocks > 1024) blocks = 1024;
    absmax_kernel<__nv_bfloat16><<<blocks, threads, threads * sizeof(float), stream>>>(input, d_scale, n);

    compute_scale_kernel<<<1, 1, 0, stream>>>(d_scale, d_scale);

    int n2 = n >> 1;
    blocks = (n2 + threads - 1) / threads;
    quantize_fp8_kernel_generic<__nv_bfloat16><<<blocks, threads, 0, stream>>>(input, output, d_scale, n);
}

void quantize_fp8_device_fp16(const __half* input, __nv_fp8_e4m3* output,
                               float* d_scale, int n, cudaStream_t stream) {
    cudaMemsetAsync(d_scale, 0, sizeof(float), stream);

    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    if (blocks > 1024) blocks = 1024;
    absmax_kernel<__half><<<blocks, threads, threads * sizeof(float), stream>>>(input, d_scale, n);

    compute_scale_kernel<<<1, 1, 0, stream>>>(d_scale, d_scale);

    int n2 = n >> 1;
    blocks = (n2 + threads - 1) / threads;
    quantize_fp8_kernel_generic<__half><<<blocks, threads, 0, stream>>>(input, output, d_scale, n);
}

// NVFP4 conversion kernels — pure CUDA-cores, no SM-specific intrinsics.
// Compiled on every Blackwell target that participates in a block-scaled
// FP4 path. The kernel bodies were originally gated to ENABLE_NVFP4 (a
// SM120-only define) but are also needed by the Thor SM100 W4A16 path
// for the BF16 -> NVFP4 fused norm/quant + activation conversion.
#if defined(ENABLE_NVFP4) || defined(ENABLE_CUTLASS_SM100_NVFP4_W4A16)
// ================================================================
//  NVFP4 (E2M1) Quantization with per-16-block UE4M3 scale factors
//  For cuBLASLt block-scaled GEMM on Blackwell (sm_120)
//
//  Row-major data (rows, cols) is interpreted by cuBLASLt as
//  col-major (cols, rows) with ld=cols. Block scaling is per 16
//  contiguous elements along the leading dim (cols), i.e., within
//  each row of the original row-major data.
//
//  FP4 E2M1 values: ±{0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
//  UE4M3 (unsigned E4M3): scale factor per 16-element block
// ================================================================

// The element and scale-factor converters live in nvfp4_convert.cuh so the
// gated qwen3_5_moe grouped quantiser encodes the same wire format with the
// same code instead of a second copy. Definitions are unchanged.
#include "nvfp4_convert.cuh"

// UE8M0 conversion: 8-bit unsigned exponent, 0 mantissa bits, bias=127
// value = 2^(exp - 127), same as IEEE FP32 exponent extraction
// Used for MX-FP8/MX-FP4 scale factors (CUTLASS mx_float*_t types)
__device__ __forceinline__ uint8_t float_to_ue8m0_ceil(float v) {
    if (v <= 0.0f) return 0;  // zero/negative -> smallest
    uint32_t bits = __float_as_uint(v);
    uint8_t exp = (bits >> 23) & 0xFF;  // extract exponent byte
    uint32_t mant = bits & 0x7FFFFF;    // mantissa
    // Round up: if mantissa > 0 and not at max exponent, increment
    if (mant > 0 && exp < 0xFE) exp++;
    return exp;
}

__device__ __forceinline__ float ue8m0_to_float(uint8_t exp) {
    // Reconstruct as FP32: sign=0, exp=exp, mantissa=0
    uint32_t bits = (uint32_t)exp << 23;
    return __uint_as_float(bits);
}

// Quantize one row of BF16 data to NVFP4 with per-16-block UE4M3 scales
// Each thread block handles one row. 256 threads, each processes dim/256 elements.
// Two passes: (1) compute per-block amax, (2) quantize + pack.
__global__ void quantize_bf16_to_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ input,   // row-major (rows, cols)
    uint8_t* __restrict__ fp4_data,            // packed FP4, size = rows*cols/2
    uint8_t* __restrict__ scale_factors,        // UE4M3, row-major (rows, num_blocks)
    int cols, int num_blocks)
{
    int row = blockIdx.x;
    const __nv_bfloat16* row_in = input + (size_t)row * cols;
    uint8_t* row_fp4 = fp4_data + (size_t)row * cols / 2;
    uint8_t* row_sf = scale_factors + (size_t)row * num_blocks;

    // Shared memory: per-block amax values (max num_blocks)
    extern __shared__ float smem[];  // size = num_blocks floats

    // Pass 1: Compute per-16-block amax
    // Initialize shared memory
    for (int b = threadIdx.x; b < num_blocks; b += blockDim.x)
        smem[b] = 0.0f;
    __syncthreads();

    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float val = fabsf(__bfloat162float(row_in[i]));
        int blk = i >> 4;  // i / 16
        atomicMax((int*)&smem[blk], __float_as_int(val));  // works for positive floats
    }
    __syncthreads();

    // Pass 1.5: Convert amax to UE4M3 scale factors and store
    for (int b = threadIdx.x; b < num_blocks; b += blockDim.x) {
        float amax = __int_as_float(*(int*)&smem[b]);
        float scale = amax / 6.0f;  // max FP4 E2M1 = 6.0
        uint8_t ue_scale = float_to_ue4m3_ceil(scale);
        row_sf[b] = ue_scale;
        // Store decoded scale back for Pass 2
        smem[b] = ue4m3_to_float(ue_scale);
    }
    __syncthreads();

    // Pass 2: Quantize to FP4 and pack (2 values per byte)
    // Process pairs of elements
    int half_cols = cols >> 1;
    for (int p = threadIdx.x; p < half_cols; p += blockDim.x) {
        int i = p * 2;  // element index
        int blk = i >> 4;
        float scale = smem[blk];
        float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;

        float v0 = __bfloat162float(row_in[i]) * inv_scale;
        float v1 = __bfloat162float(row_in[i + 1]) * inv_scale;

        // Handle block boundary: i and i+1 might be in different blocks
        int blk1 = (i + 1) >> 4;
        if (blk1 != blk) {
            float scale1 = smem[blk1];
            float inv1 = (scale1 > 0.0f) ? (1.0f / scale1) : 0.0f;
            v1 = __bfloat162float(row_in[i + 1]) * inv1;
        }

        uint8_t fp4_lo = float_to_fp4_e2m1(v0);
        uint8_t fp4_hi = float_to_fp4_e2m1(v1);
        row_fp4[p] = (fp4_hi << 4) | (fp4_lo & 0x0F);
    }
}

void quantize_bf16_to_nvfp4(const __nv_bfloat16* input, uint8_t* fp4_data,
                              uint8_t* scale_factors, int rows, int cols,
                              cudaStream_t stream) {
    int num_blocks = (cols + 15) / 16;
    int threads = 256;
    int smem_size = num_blocks * sizeof(float);
    quantize_bf16_to_nvfp4_kernel<<<rows, threads, smem_size, stream>>>(
        input, fp4_data, scale_factors, cols, num_blocks);
}

// ── Swizzled variant: writes scale factors directly in cuBLASLt blocked layout ──
__global__ void quantize_bf16_to_nvfp4_swizzled_kernel(
    const __nv_bfloat16* __restrict__ input,
    uint8_t* __restrict__ fp4_data,
    uint8_t* __restrict__ scale_factors,  // swizzled output
    int cols, int num_blocks,
    int n_row_blocks, int n_col_blocks)  // padded block counts
{
    int row = blockIdx.x;
    const __nv_bfloat16* row_in = input + (size_t)row * cols;
    uint8_t* row_fp4 = fp4_data + (size_t)row * cols / 2;

    extern __shared__ float smem[];

    // Pass 1: Compute per-16-block amax
    for (int b = threadIdx.x; b < num_blocks; b += blockDim.x)
        smem[b] = 0.0f;
    __syncthreads();

    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float val = fabsf(__bfloat162float(row_in[i]));
        int blk = i >> 4;
        atomicMax((int*)&smem[blk], __float_as_int(val));
    }
    __syncthreads();

    // Pass 1.5: Convert amax to UE4M3 scales and write in swizzled layout
    int rb = row / 128;
    int ri = row % 128;
    for (int b = threadIdx.x; b < num_blocks; b += blockDim.x) {
        float amax = __int_as_float(*(int*)&smem[b]);
        float scale = amax / 6.0f;
        uint8_t ue_scale = float_to_ue4m3_ceil(scale);

        int cb = b / 4;
        int ci = b % 4;
        int out_idx = (rb * n_col_blocks + cb) * 512 + (ri % 32) * 16 + (ri / 32) * 4 + ci;
        scale_factors[out_idx] = ue_scale;

        smem[b] = ue4m3_to_float(ue_scale);
    }
    __syncthreads();

    // Pass 2: Quantize to FP4 and pack
    int half_cols = cols >> 1;
    for (int p = threadIdx.x; p < half_cols; p += blockDim.x) {
        int i = p * 2;
        int blk = i >> 4;
        float scale = smem[blk];
        float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;

        float v0 = __bfloat162float(row_in[i]) * inv_scale;
        float v1 = __bfloat162float(row_in[i + 1]) * inv_scale;

        int blk1 = (i + 1) >> 4;
        if (blk1 != blk) {
            float scale1 = smem[blk1];
            float inv1 = (scale1 > 0.0f) ? (1.0f / scale1) : 0.0f;
            v1 = __bfloat162float(row_in[i + 1]) * inv1;
        }

        uint8_t fp4_lo = float_to_fp4_e2m1(v0);
        uint8_t fp4_hi = float_to_fp4_e2m1(v1);
        row_fp4[p] = (fp4_hi << 4) | (fp4_lo & 0x0F);
    }
}

void quantize_bf16_to_nvfp4_swizzled(const __nv_bfloat16* input, uint8_t* fp4_data,
                                       uint8_t* scale_factors, int rows, int cols,
                                       cudaStream_t stream) {
    int num_blocks = (cols + 15) / 16;
    int n_row_blocks = (rows + 127) / 128;
    int n_col_blocks = (num_blocks + 3) / 4;
    int threads = 256;
    int smem_size = num_blocks * sizeof(float);
    quantize_bf16_to_nvfp4_swizzled_kernel<<<rows, threads, smem_size, stream>>>(
        input, fp4_data, scale_factors, cols, num_blocks, n_row_blocks, n_col_blocks);
}

// ── v2: same math, bit-identical, but (1) caches the row in smem via a register
// prefetch (pipelined loads, input read ONCE — no pass-2 re-read), (2) fuses the
// per-block amax→SF→pack into one atomic-free, single-sync pass, (3) branchless
// e2m1. MAXNPER=16 covers cols<=4096; wrapper falls back to v1 otherwise. ──
__global__ void quantize_bf16_to_nvfp4_swizzled_v2_kernel(
    const __nv_bfloat16* __restrict__ input,
    uint8_t* __restrict__ fp4_data,
    uint8_t* __restrict__ scale_factors,
    int cols, int num_blocks, int n_row_blocks, int n_col_blocks)
{
    const int row = blockIdx.x;
    const __nv_bfloat16* row_in = input + (size_t)row * cols;
    uint8_t* row_fp4 = fp4_data + (size_t)row * cols / 2;

    extern __shared__ __nv_bfloat16 cached[];   // cols bf16

    // Prefetch the row into registers (pipelined loads) then stage to smem so the
    // fused per-block pass reads contiguous blocks without re-touching HBM.
    constexpr int MAXNPER = 16;
    #pragma unroll
    for (int k = 0; k < MAXNPER; ++k) {
        int i = threadIdx.x + k * blockDim.x;
        if (i < cols) cached[i] = row_in[i];
    }
    __syncthreads();

    const int rb = row / 128;
    const int ri = row % 128;
    for (int b = threadIdx.x; b < num_blocks; b += blockDim.x) {
        const int base = b << 4;
        float vals[16];
        float amax = 0.f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            vals[j] = __bfloat162float(cached[base + j]);
            amax = fmaxf(amax, fabsf(vals[j]));
        }
        uint8_t ue_scale = float_to_ue4m3_ceil(amax / 6.0f);
        int cb = b / 4, ci = b % 4;
        int out_idx = (rb * n_col_blocks + cb) * 512
                      + (ri % 32) * 16 + (ri / 32) * 4 + ci;
        scale_factors[out_idx] = ue_scale;
        float fscale = ue4m3_to_float(ue_scale);
        float inv_scale = (fscale > 0.f) ? (1.f / fscale) : 0.f;
        uint8_t* blk_fp4 = row_fp4 + base / 2;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint8_t lo = float_to_fp4_e2m1_branchless(vals[2 * j]     * inv_scale);
            uint8_t hi = float_to_fp4_e2m1_branchless(vals[2 * j + 1] * inv_scale);
            blk_fp4[j] = (hi << 4) | (lo & 0x0F);
        }
    }
}

// ── v3: warp-per-row, register-cached ────────────────────────────────
// One warp per row, EPL = cols/32 contiguous elements per lane, so every
// 16-element quant block is owned by a single lane (its amax is lane-local)
// and the row is read once into registers. Same scale/pack math as v2.
template <int EPL>
__global__ void quantize_bf16_to_nvfp4_swizzled_v3_kernel(
    const __nv_bfloat16* __restrict__ input,
    uint8_t* __restrict__ fp4_data,
    uint8_t* __restrict__ scale_factors,
    int cols, int n_col_blocks, int rows)
{
    flash_rt::pdl::pdl_trigger();
    flash_rt::pdl::pdl_wait();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= rows) return;
    const int base0 = lane * EPL;
    const __nv_bfloat16* row_in = input + (size_t)row * cols;
    uint8_t* row_fp4 = fp4_data + (size_t)row * cols / 2;
    const int rb = row >> 7, ri = row & 127;

    uint4 raw[EPL / 8];
#pragma unroll
    for (int k = 0; k < EPL / 8; ++k)
        raw[k] = reinterpret_cast<const uint4*>(row_in + base0)[k];
    const __nv_bfloat16* v = reinterpret_cast<const __nv_bfloat16*>(raw);

#pragma unroll
    for (int b = 0; b < EPL / 16; ++b) {
        float vals[16];
        float amax = 0.f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            vals[j] = __bfloat162float(v[b * 16 + j]);
            amax = fmaxf(amax, fabsf(vals[j]));
        }
        const uint8_t ue = float_to_ue4m3_ceil(amax / 6.0f);
        const float fscale = ue4m3_to_float(ue);
        const float inv = (fscale > 0.f) ? (1.f / fscale) : 0.f;
        uint8_t pk[8];
#pragma unroll
        for (int j = 0; j < 8; ++j)
            pk[j] = float2_to_fp4_e2m1x2_exact(vals[2 * j] * inv, vals[2 * j + 1] * inv);
        *reinterpret_cast<uint2*>(row_fp4 + (base0 + b * 16) / 2) =
            *reinterpret_cast<const uint2*>(pk);
        const int blk = (base0 + b * 16) >> 4;
        const int cb = blk / 4, ci = blk % 4;
        scale_factors[(rb * n_col_blocks + cb) * 512 + (ri % 32) * 16
                      + (ri / 32) * 4 + ci] = ue;
    }
}

void quantize_bf16_to_nvfp4_swizzled_v2(const __nv_bfloat16* input, uint8_t* fp4_data,
                                        uint8_t* scale_factors, int rows, int cols,
                                        cudaStream_t stream) {
    int num_blocks = (cols + 15) / 16;
    int n_row_blocks = (rows + 127) / 128;
    int n_col_blocks = (num_blocks + 3) / 4;
    int threads = 256;
    // v3: one warp per row, row cached in registers, whole 16-element quant
    // blocks lane-local. Same amax/scale/pack math as v2 (bit-identical
    // output); the v2 path's single-CTA-per-row scalar loads cap it at
    // ~230 GB/s on the tower shapes. FLASHRT_QUANT_V3=0 forces v2 for A/B.
    // The environment override is immutable for the process; the model
    // policy stays live so a frontend can opt in before its first capture.
    static const int v3_env = [] {
        const char* e = std::getenv("FLASHRT_QUANT_V3");
        return e ? std::atoi(e) : -1;
    }();
    const bool use_v3 = v3_env >= 0 ? v3_env != 0
                                    : flash_rt::kernels::fast_producers();
    if (use_v3 && cols % 512 == 0 && cols <= 2048) {
        const int warps = 8;
        const int grid = (rows + warps - 1) / warps;
        if (cols == 1024) {
            flash_rt::pdl::launch(quantize_bf16_to_nvfp4_swizzled_v3_kernel<32>, dim3(grid),
                                  dim3(warps * 32), 0, stream, flash_rt::pdl::enabled(),
                                  input, fp4_data, scale_factors, cols, n_col_blocks, rows);
            return;
        }
        if (cols == 2048) {
            flash_rt::pdl::launch(quantize_bf16_to_nvfp4_swizzled_v3_kernel<64>, dim3(grid),
                                  dim3(warps * 32), 0, stream, flash_rt::pdl::enabled(),
                                  input, fp4_data, scale_factors, cols, n_col_blocks, rows);
            return;
        }
    }
    if (cols > 16 * threads) {  // prefetch covers cols<=16*threads; else fall back
        quantize_bf16_to_nvfp4_swizzled(input, fp4_data, scale_factors, rows, cols, stream);
        return;
    }
    size_t smem_size = (size_t)cols * sizeof(__nv_bfloat16);
    quantize_bf16_to_nvfp4_swizzled_v2_kernel<<<rows, threads, smem_size, stream>>>(
        input, fp4_data, scale_factors, cols, num_blocks, n_row_blocks, n_col_blocks);
}

__global__ void __launch_bounds__(256, 4)
quantize_bf16_to_nvfp4_swizzled_k14336_kernel(
    const __nv_bfloat16* __restrict__ input,
    uint8_t* __restrict__ fp4_data,
    uint8_t* __restrict__ scale_factors,
    int num_blocks,
    int n_col_blocks)
{
    extern __shared__ float smem[];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    constexpr int cols = 14336;
    const __nv_bfloat16* row_in = input + (size_t)row * cols;
    uint8_t* row_fp4 = fp4_data + (size_t)row * (cols / 2);

    constexpr int vec_bf16 = 8;
    constexpr int iter_stride = 256 * vec_bf16;
    #pragma unroll
    for (int it = 0; it < cols / iter_stride; ++it) {
        int col_base = it * iter_stride + tid * vec_bf16;
        uint4 v = *reinterpret_cast<const uint4*>(&row_in[col_base]);
        __nv_bfloat16* bf = reinterpret_cast<__nv_bfloat16*>(&v);
        float a = 0.0f;
        #pragma unroll
        for (int i = 0; i < vec_bf16; ++i) {
            a = fmaxf(a, fabsf(__bfloat162float(bf[i])));
        }
        float other = __shfl_xor_sync(0xffffffffu, a, 1);
        a = fmaxf(a, other);
        if ((tid & 1) == 0) {
            smem[it * 128 + (tid >> 1)] = a;
        }
    }
    __syncthreads();

    int rb = row >> 7;
    int ri = row & 0x7f;
    int ri_mod32 = ri & 31;
    int ri_div32 = ri >> 5;
    for (int b = tid; b < num_blocks; b += 256) {
        uint8_t ue_scale = float_to_ue4m3_ceil(smem[b] * (1.0f / 6.0f));
        int cb = b >> 2;
        int ci = b & 3;
        int out_idx = (rb * n_col_blocks + cb) * 512
                    + ri_mod32 * 16 + ri_div32 * 4 + ci;
        scale_factors[out_idx] = ue_scale;
        smem[b] = ue4m3_to_float(ue_scale);
    }
    __syncthreads();

    constexpr int half_cols = cols >> 1;
    constexpr int bytes_per_thread = 8;
    constexpr int pack_stride = 256 * bytes_per_thread;
    #pragma unroll
    for (int it = 0; it < (half_cols + pack_stride - 1) / pack_stride; ++it) {
        int byte_base = (it * 256 + tid) * bytes_per_thread;
        if (byte_base >= half_cols) break;
        int col_base = byte_base * 2;
        uint4 v01 = *reinterpret_cast<const uint4*>(&row_in[col_base]);
        uint4 v23 = *reinterpret_cast<const uint4*>(&row_in[col_base + 8]);
        __nv_bfloat16* bf01 = reinterpret_cast<__nv_bfloat16*>(&v01);
        __nv_bfloat16* bf23 = reinterpret_cast<__nv_bfloat16*>(&v23);
        uint8_t bytes[8];
        #pragma unroll
        for (int k = 0; k < bytes_per_thread; ++k) {
            int i = col_base + 2 * k;
            int blk = i >> 4;
            float scale = smem[blk];
            float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
            __nv_bfloat16 v0 = (k < 4) ? bf01[2 * k] : bf23[2 * (k - 4)];
            __nv_bfloat16 v1 = (k < 4) ? bf01[2 * k + 1] : bf23[2 * (k - 4) + 1];
            float f0 = __bfloat162float(v0) * inv_scale;
            int blk1 = (i + 1) >> 4;
            float inv1 = inv_scale;
            if (blk1 != blk) {
                float scale1 = smem[blk1];
                inv1 = (scale1 > 0.0f) ? (1.0f / scale1) : 0.0f;
            }
            float f1 = __bfloat162float(v1) * inv1;
            uint8_t lo = float_to_fp4_e2m1(f0);
            uint8_t hi = float_to_fp4_e2m1(f1);
            bytes[k] = (hi << 4) | (lo & 0x0f);
        }
        uint2 out;
        out.x = *reinterpret_cast<uint32_t*>(&bytes[0]);
        out.y = *reinterpret_cast<uint32_t*>(&bytes[4]);
        *reinterpret_cast<uint2*>(&row_fp4[byte_base]) = out;
    }
}

int quantize_bf16_to_nvfp4_swizzled_k14336(
    const __nv_bfloat16* input,
    uint8_t* fp4_data,
    uint8_t* scale_factors,
    int rows,
    int cols,
    cudaStream_t stream)
{
    if (cols != 14336) {
        return -1;
    }
    int num_blocks = cols / 16;
    int n_col_blocks = (num_blocks + 3) / 4;
    size_t smem_size = size_t(num_blocks) * sizeof(float);
    quantize_bf16_to_nvfp4_swizzled_k14336_kernel<<<
        rows, 256, smem_size, stream>>>(
            input, fp4_data, scale_factors, num_blocks, n_col_blocks);
    return 0;
}

__global__ void quantize_bf16_to_nvfp4_swizzled_clipped_kernel(
    const __nv_bfloat16* __restrict__ input,
    const float* __restrict__ clip_amax,
    uint8_t* __restrict__ fp4_data,
    uint8_t* __restrict__ scale_factors,
    int cols, int num_blocks,
    int n_row_blocks, int n_col_blocks)
{
    int row = blockIdx.x;
    const __nv_bfloat16* row_in = input + (size_t)row * cols;
    uint8_t* row_fp4 = fp4_data + (size_t)row * cols / 2;

    extern __shared__ float smem[];

    for (int b = threadIdx.x; b < num_blocks; b += blockDim.x)
        smem[b] = 0.0f;
    __syncthreads();

    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float val = fabsf(__bfloat162float(row_in[i]));
        int blk = i >> 4;
        atomicMax((int*)&smem[blk], __float_as_int(val));
    }
    __syncthreads();

    int rb = row / 128;
    int ri = row % 128;
    for (int b = threadIdx.x; b < num_blocks; b += blockDim.x) {
        float amax = __int_as_float(*(int*)&smem[b]);
        float cap = clip_amax[b];
        if (cap > 0.0f && isfinite(cap))
            amax = fminf(amax, cap);
        float scale = amax / 6.0f;
        uint8_t ue_scale = float_to_ue4m3_ceil(scale);

        int cb = b / 4;
        int ci = b % 4;
        int out_idx = (rb * n_col_blocks + cb) * 512
            + (ri % 32) * 16 + (ri / 32) * 4 + ci;
        scale_factors[out_idx] = ue_scale;

        smem[b] = ue4m3_to_float(ue_scale);
    }
    __syncthreads();

    int half_cols = cols >> 1;
    for (int p = threadIdx.x; p < half_cols; p += blockDim.x) {
        int i = p * 2;
        int blk = i >> 4;
        float scale = smem[blk];
        float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;

        float v0 = __bfloat162float(row_in[i]) * inv_scale;
        float v1 = __bfloat162float(row_in[i + 1]) * inv_scale;

        int blk1 = (i + 1) >> 4;
        if (blk1 != blk) {
            float scale1 = smem[blk1];
            float inv1 = (scale1 > 0.0f) ? (1.0f / scale1) : 0.0f;
            v1 = __bfloat162float(row_in[i + 1]) * inv1;
        }

        uint8_t fp4_lo = float_to_fp4_e2m1(v0);
        uint8_t fp4_hi = float_to_fp4_e2m1(v1);
        row_fp4[p] = (fp4_hi << 4) | (fp4_lo & 0x0F);
    }
}

void quantize_bf16_to_nvfp4_swizzled_clipped(
    const __nv_bfloat16* input,
    const float* clip_amax,
    uint8_t* fp4_data,
    uint8_t* scale_factors,
    int rows, int cols,
    cudaStream_t stream) {
    int num_blocks = (cols + 15) / 16;
    int n_row_blocks = (rows + 127) / 128;
    int n_col_blocks = (num_blocks + 3) / 4;
    int threads = 256;
    int smem_size = num_blocks * sizeof(float);
    quantize_bf16_to_nvfp4_swizzled_clipped_kernel<<<rows, threads, smem_size, stream>>>(
        input, clip_amax, fp4_data, scale_factors, cols, num_blocks,
        n_row_blocks, n_col_blocks);
}

__global__ void quantize_bf16_to_nvfp4_swizzled_static_groups_kernel(
    const __nv_bfloat16* __restrict__ input,
    const float* __restrict__ group_amax,
    uint8_t* __restrict__ fp4_data,
    uint8_t* __restrict__ scale_factors,
    int cols, int num_blocks,
    int n_row_blocks, int n_col_blocks)
{
    int row = blockIdx.x;
    const __nv_bfloat16* row_in = input + (size_t)row * cols;
    uint8_t* row_fp4 = fp4_data + (size_t)row * cols / 2;

    extern __shared__ float smem[];

    int rb = row / 128;
    int ri = row % 128;
    for (int b = threadIdx.x; b < num_blocks; b += blockDim.x) {
        float amax = group_amax[b];
        float scale = (amax > 0.0f && isfinite(amax)) ? (amax / 6.0f) : 0.0f;
        uint8_t ue_scale = float_to_ue4m3_ceil(scale);

        int cb = b / 4;
        int ci = b % 4;
        int out_idx = (rb * n_col_blocks + cb) * 512
            + (ri % 32) * 16 + (ri / 32) * 4 + ci;
        scale_factors[out_idx] = ue_scale;

        smem[b] = ue4m3_to_float(ue_scale);
    }
    __syncthreads();

    int half_cols = cols >> 1;
    for (int p = threadIdx.x; p < half_cols; p += blockDim.x) {
        int i = p * 2;
        int blk = i >> 4;
        float scale = smem[blk];
        float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;

        float v0 = __bfloat162float(row_in[i]) * inv_scale;
        float v1 = __bfloat162float(row_in[i + 1]) * inv_scale;

        int blk1 = (i + 1) >> 4;
        if (blk1 != blk) {
            float scale1 = smem[blk1];
            float inv1 = (scale1 > 0.0f) ? (1.0f / scale1) : 0.0f;
            v1 = __bfloat162float(row_in[i + 1]) * inv1;
        }

        uint8_t fp4_lo = float_to_fp4_e2m1(v0);
        uint8_t fp4_hi = float_to_fp4_e2m1(v1);
        row_fp4[p] = (fp4_hi << 4) | (fp4_lo & 0x0F);
    }
}

void quantize_bf16_to_nvfp4_swizzled_static_groups(
    const __nv_bfloat16* input,
    const float* group_amax,
    uint8_t* fp4_data,
    uint8_t* scale_factors,
    int rows, int cols,
    cudaStream_t stream) {
    int num_blocks = (cols + 15) / 16;
    int n_row_blocks = (rows + 127) / 128;
    int n_col_blocks = (num_blocks + 3) / 4;
    int threads = 256;
    int smem_size = num_blocks * sizeof(float);
    quantize_bf16_to_nvfp4_swizzled_static_groups_kernel<<<rows, threads, smem_size, stream>>>(
        input, group_amax, fp4_data, scale_factors, cols, num_blocks,
        n_row_blocks, n_col_blocks);
}

__global__ void quantize_bf16_to_nvfp4_swizzled_secondmax_kernel(
    const __nv_bfloat16* __restrict__ input,
    uint8_t* __restrict__ fp4_data,
    uint8_t* __restrict__ scale_factors,
    int cols, int num_blocks,
    int n_row_blocks, int n_col_blocks,
    float scale_mult)
{
    int row = blockIdx.x;
    const __nv_bfloat16* row_in = input + (size_t)row * cols;
    uint8_t* row_fp4 = fp4_data + (size_t)row * cols / 2;

    extern __shared__ float smem[];

    int rb = row / 128;
    int ri = row % 128;
    for (int b = threadIdx.x; b < num_blocks; b += blockDim.x) {
        float max1 = 0.0f;
        float max2 = 0.0f;
        int base = b << 4;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            float v = fabsf(__bfloat162float(row_in[base + j]));
            if (v > max1) {
                max2 = max1;
                max1 = v;
            } else if (v > max2) {
                max2 = v;
            }
        }
        float amax = (max2 > 0.0f ? max2 : max1) * scale_mult;
        float scale = amax / 6.0f;
        uint8_t ue_scale = float_to_ue4m3_ceil(scale);

        int cb = b / 4;
        int ci = b % 4;
        int out_idx = (rb * n_col_blocks + cb) * 512
            + (ri % 32) * 16 + (ri / 32) * 4 + ci;
        scale_factors[out_idx] = ue_scale;

        smem[b] = ue4m3_to_float(ue_scale);
    }
    __syncthreads();

    int half_cols = cols >> 1;
    for (int p = threadIdx.x; p < half_cols; p += blockDim.x) {
        int i = p * 2;
        int blk = i >> 4;
        float scale = smem[blk];
        float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;

        float v0 = __bfloat162float(row_in[i]) * inv_scale;
        float v1 = __bfloat162float(row_in[i + 1]) * inv_scale;

        int blk1 = (i + 1) >> 4;
        if (blk1 != blk) {
            float scale1 = smem[blk1];
            float inv1 = (scale1 > 0.0f) ? (1.0f / scale1) : 0.0f;
            v1 = __bfloat162float(row_in[i + 1]) * inv1;
        }

        uint8_t fp4_lo = float_to_fp4_e2m1(v0);
        uint8_t fp4_hi = float_to_fp4_e2m1(v1);
        row_fp4[p] = (fp4_hi << 4) | (fp4_lo & 0x0F);
    }
}

void quantize_bf16_to_nvfp4_swizzled_secondmax(
    const __nv_bfloat16* input,
    uint8_t* fp4_data,
    uint8_t* scale_factors,
    int rows, int cols,
    float scale_mult,
    cudaStream_t stream) {
    int num_blocks = (cols + 15) / 16;
    int n_row_blocks = (rows + 127) / 128;
    int n_col_blocks = (num_blocks + 3) / 4;
    int threads = 256;
    int smem_size = num_blocks * sizeof(float);
    quantize_bf16_to_nvfp4_swizzled_secondmax_kernel<<<rows, threads, smem_size, stream>>>(
        input, fp4_data, scale_factors, cols, num_blocks,
        n_row_blocks, n_col_blocks, scale_mult);
}

__global__ void quantize_bf16_to_nvfp4_swizzled_mse_kernel(
    const __nv_bfloat16* __restrict__ input,
    uint8_t* __restrict__ fp4_data,
    uint8_t* __restrict__ scale_factors,
    int cols, int num_blocks,
    int n_row_blocks, int n_col_blocks)
{
    int row = blockIdx.x;
    const __nv_bfloat16* row_in = input + (size_t)row * cols;
    uint8_t* row_fp4 = fp4_data + (size_t)row * cols / 2;

    extern __shared__ float smem[];

    int rb = row / 128;
    int ri = row % 128;
    for (int b = threadIdx.x; b < num_blocks; b += blockDim.x) {
        float vals[16];
        float amax = 0.0f;
        int base = b << 4;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            float v = __bfloat162float(row_in[base + j]);
            vals[j] = v;
            amax = fmaxf(amax, fabsf(v));
        }

        const float base_scale = amax / 6.0f;
        float best_err = 3.402823466e38F;
        uint8_t best_ue = 0;
        // Search a compact set around the amax scale. Factors below 1.0
        // deliberately allow rare outliers to saturate if that improves the
        // other values in the block.
        const float mults[9] = {0.375f, 0.5f, 0.625f, 0.75f, 0.875f,
                                1.0f, 1.125f, 1.25f, 1.5f};
        #pragma unroll
        for (int c = 0; c < 9; ++c) {
            uint8_t ue = float_to_ue4m3_ceil(base_scale * mults[c]);
            float s = ue4m3_to_float(ue);
            float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
            float err = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                uint8_t q = float_to_fp4_e2m1(vals[j] * inv);
                float r = fp4_e2m1_to_float(q) * s;
                float d = r - vals[j];
                err += d * d;
            }
            if (err < best_err) {
                best_err = err;
                best_ue = ue;
            }
        }

        int cb = b / 4;
        int ci = b % 4;
        int out_idx = (rb * n_col_blocks + cb) * 512
            + (ri % 32) * 16 + (ri / 32) * 4 + ci;
        scale_factors[out_idx] = best_ue;
        smem[b] = ue4m3_to_float(best_ue);
    }
    __syncthreads();

    int half_cols = cols >> 1;
    for (int p = threadIdx.x; p < half_cols; p += blockDim.x) {
        int i = p * 2;
        int blk = i >> 4;
        float scale = smem[blk];
        float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;

        float v0 = __bfloat162float(row_in[i]) * inv_scale;
        float v1 = __bfloat162float(row_in[i + 1]) * inv_scale;

        int blk1 = (i + 1) >> 4;
        if (blk1 != blk) {
            float scale1 = smem[blk1];
            float inv1 = (scale1 > 0.0f) ? (1.0f / scale1) : 0.0f;
            v1 = __bfloat162float(row_in[i + 1]) * inv1;
        }

        uint8_t fp4_lo = float_to_fp4_e2m1(v0);
        uint8_t fp4_hi = float_to_fp4_e2m1(v1);
        row_fp4[p] = (fp4_hi << 4) | (fp4_lo & 0x0F);
    }
}

void quantize_bf16_to_nvfp4_swizzled_mse(
    const __nv_bfloat16* input,
    uint8_t* fp4_data,
    uint8_t* scale_factors,
    int rows, int cols,
    cudaStream_t stream) {
    int num_blocks = (cols + 15) / 16;
    int n_row_blocks = (rows + 127) / 128;
    int n_col_blocks = (num_blocks + 3) / 4;
    int threads = 256;
    int smem_size = num_blocks * sizeof(float);
    quantize_bf16_to_nvfp4_swizzled_mse_kernel<<<rows, threads, smem_size, stream>>>(
        input, fp4_data, scale_factors, cols, num_blocks,
        n_row_blocks, n_col_blocks);
}

__global__ void awq_quant_bf16_to_nvfp4_swizzled_kernel(
    const __nv_bfloat16* __restrict__ input,
    const __nv_bfloat16* __restrict__ inv_s,
    uint8_t* __restrict__ fp4_data,
    uint8_t* __restrict__ scale_factors,
    int cols, int num_blocks,
    int n_row_blocks, int n_col_blocks)
{
    int row = blockIdx.x;
    const __nv_bfloat16* row_in = input + (size_t)row * cols;
    uint8_t* row_fp4 = fp4_data + (size_t)row * cols / 2;

    extern __shared__ float smem[];

    for (int b = threadIdx.x; b < num_blocks; b += blockDim.x)
        smem[b] = 0.0f;
    __syncthreads();

    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float val = __bfloat162float(row_in[i]) * __bfloat162float(inv_s[i]);
        int blk = i >> 4;
        atomicMax((int*)&smem[blk], __float_as_int(fabsf(val)));
    }
    __syncthreads();

    int rb = row / 128;
    int ri = row % 128;
    for (int b = threadIdx.x; b < num_blocks; b += blockDim.x) {
        float amax = __int_as_float(*(int*)&smem[b]);
        float scale = amax / 6.0f;
        uint8_t ue_scale = float_to_ue4m3_ceil(scale);

        int cb = b / 4;
        int ci = b % 4;
        int out_idx = (rb * n_col_blocks + cb) * 512 + (ri % 32) * 16 + (ri / 32) * 4 + ci;
        scale_factors[out_idx] = ue_scale;

        smem[b] = ue4m3_to_float(ue_scale);
    }
    __syncthreads();

    int half_cols = cols >> 1;
    for (int p = threadIdx.x; p < half_cols; p += blockDim.x) {
        int i = p * 2;
        int blk = i >> 4;
        float scale = smem[blk];
        float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;

        float v0 = __bfloat162float(row_in[i]) * __bfloat162float(inv_s[i]) * inv_scale;
        float v1 = __bfloat162float(row_in[i + 1]) * __bfloat162float(inv_s[i + 1]) * inv_scale;

        int blk1 = (i + 1) >> 4;
        if (blk1 != blk) {
            float scale1 = smem[blk1];
            float inv1 = (scale1 > 0.0f) ? (1.0f / scale1) : 0.0f;
            v1 = __bfloat162float(row_in[i + 1]) * __bfloat162float(inv_s[i + 1]) * inv1;
        }

        uint8_t fp4_lo = float_to_fp4_e2m1(v0);
        uint8_t fp4_hi = float_to_fp4_e2m1(v1);
        row_fp4[p] = (fp4_hi << 4) | (fp4_lo & 0x0F);
    }
}

void awq_quant_bf16_to_nvfp4_swizzled(
    const __nv_bfloat16* input,
    const __nv_bfloat16* inv_s,
    uint8_t* fp4_data,
    uint8_t* scale_factors,
    int rows, int cols,
    cudaStream_t stream) {
    int num_blocks = (cols + 15) / 16;
    int n_row_blocks = (rows + 127) / 128;
    int n_col_blocks = (num_blocks + 3) / 4;
    int threads = 256;
    int smem_size = num_blocks * sizeof(float);
    awq_quant_bf16_to_nvfp4_swizzled_kernel<<<rows, threads, smem_size, stream>>>(
        input, inv_s, fp4_data, scale_factors, cols, num_blocks,
        n_row_blocks, n_col_blocks);
}

__device__ __forceinline__ float gelu_tanh_nvfp4(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f
        * (x + 0.044715f * x * x * x)));
}

template <bool UseAwq>
__global__ void bias_gelu_quant_bf16_to_nvfp4_swizzled_kernel(
    const __nv_bfloat16* __restrict__ input,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ inv_s,
    uint8_t* __restrict__ fp4_data,
    uint8_t* __restrict__ scale_factors,
    int cols, int num_blocks,
    int n_row_blocks, int n_col_blocks)
{
    int row = blockIdx.x;
    const __nv_bfloat16* row_in = input + (size_t)row * cols;
    uint8_t* row_fp4 = fp4_data + (size_t)row * cols / 2;

    extern __shared__ float smem[];

    for (int b = threadIdx.x; b < num_blocks; b += blockDim.x)
        smem[b] = 0.0f;
    __syncthreads();

    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float v = __bfloat162float(row_in[i]) + __bfloat162float(bias[i]);
        v = gelu_tanh_nvfp4(v);
        if constexpr (UseAwq) {
            v *= __bfloat162float(inv_s[i]);
        }
        int blk = i >> 4;
        atomicMax((int*)&smem[blk], __float_as_int(fabsf(v)));
    }
    __syncthreads();

    int rb = row / 128;
    int ri = row % 128;
    for (int b = threadIdx.x; b < num_blocks; b += blockDim.x) {
        float amax = __int_as_float(*(int*)&smem[b]);
        float scale = amax / 6.0f;
        uint8_t ue_scale = float_to_ue4m3_ceil(scale);

        int cb = b / 4;
        int ci = b % 4;
        int out_idx = (rb * n_col_blocks + cb) * 512
            + (ri % 32) * 16 + (ri / 32) * 4 + ci;
        scale_factors[out_idx] = ue_scale;

        smem[b] = ue4m3_to_float(ue_scale);
    }
    __syncthreads();

    int half_cols = cols >> 1;
    for (int p = threadIdx.x; p < half_cols; p += blockDim.x) {
        int i = p * 2;
        int blk = i >> 4;
        float scale = smem[blk];
        float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;

        float v0 = __bfloat162float(row_in[i]) + __bfloat162float(bias[i]);
        v0 = gelu_tanh_nvfp4(v0);
        if constexpr (UseAwq) {
            v0 *= __bfloat162float(inv_s[i]);
        }
        v0 *= inv_scale;

        float v1 = __bfloat162float(row_in[i + 1])
            + __bfloat162float(bias[i + 1]);
        v1 = gelu_tanh_nvfp4(v1);
        if constexpr (UseAwq) {
            v1 *= __bfloat162float(inv_s[i + 1]);
        }

        int blk1 = (i + 1) >> 4;
        if (blk1 != blk) {
            float scale1 = smem[blk1];
            float inv1 = (scale1 > 0.0f) ? (1.0f / scale1) : 0.0f;
            v1 *= inv1;
        } else {
            v1 *= inv_scale;
        }

        uint8_t fp4_lo = float_to_fp4_e2m1(v0);
        uint8_t fp4_hi = float_to_fp4_e2m1(v1);
        row_fp4[p] = (fp4_hi << 4) | (fp4_lo & 0x0F);
    }
}

void bias_gelu_quant_bf16_to_nvfp4_swizzled(
    const __nv_bfloat16* input,
    const __nv_bfloat16* bias,
    uint8_t* fp4_data,
    uint8_t* scale_factors,
    int rows, int cols,
    cudaStream_t stream) {
    int num_blocks = (cols + 15) / 16;
    int n_row_blocks = (rows + 127) / 128;
    int n_col_blocks = (num_blocks + 3) / 4;
    int threads = 256;
    int smem_size = num_blocks * sizeof(float);
    bias_gelu_quant_bf16_to_nvfp4_swizzled_kernel<false>
        <<<rows, threads, smem_size, stream>>>(
            input, bias, nullptr, fp4_data, scale_factors, cols, num_blocks,
            n_row_blocks, n_col_blocks);
}

// Register-resident variant: one thread owns one 16-element scale block, so
// (a) each input element is read and GELU'd exactly once, (b) the per-block
// amax is a thread-local max with no shared-memory atomics, and (c) the fp4
// write is a contiguous 8-byte store. Bit-identical output to the atomic
// kernel above (same gelu/scale/rounding helpers). Requires cols % 8 == 0 and
// a 16-byte-aligned input base, which the ViT fc2 producer satisfies.
template <bool UseAwq, bool RoundBf16 = false>
__global__ void bias_gelu_quant_bf16_to_nvfp4_swizzled_v2_kernel(
    const __nv_bfloat16* __restrict__ input,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ inv_s,
    uint8_t* __restrict__ fp4_data,
    uint8_t* __restrict__ scale_factors,
    int rows, int cols, int num_blocks, int n_col_blocks)
{
    const long long g = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = (long long)rows * num_blocks;
    if (g >= total) return;
    const int row = (int)(g / num_blocks);
    const int b = (int)(g - (long long)row * num_blocks);

    const __nv_bfloat16* row_in = input + (size_t)row * cols + b * 16;
    const __nv_bfloat16* bia = bias + b * 16;

    float v[16];
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        float x = __bfloat162float(row_in[j]) + __bfloat162float(bia[j]);
        x = gelu_tanh_nvfp4(x);
        if constexpr (RoundBf16) {
            // Match the two-launch chain exactly: bias_gelu_inplace_bf16
            // stores the GELU result as bf16, and the standalone quantizer
            // consumes those rounded values. Round-trip through bf16 here
            // before amax/scale selection so the packed bytes are identical.
            x = __bfloat162float(__float2bfloat16(x));
        }
        if constexpr (UseAwq) {
            x *= __bfloat162float(inv_s[b * 16 + j]);
        }
        v[j] = x;
        amax = fmaxf(amax, fabsf(x));
    }

    const uint8_t ue_scale = float_to_ue4m3_ceil(amax / 6.0f);
    const float scale = ue4m3_to_float(ue_scale);
    const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;

    const int rb = row >> 7;
    const int ri = row & 127;
    const int cb = b >> 2;
    const int ci = b & 3;
    const int out_idx = (rb * n_col_blocks + cb) * 512
        + (ri & 31) * 16 + (ri >> 5) * 4 + ci;
    scale_factors[out_idx] = ue_scale;

    uint8_t* out = fp4_data + (size_t)row * (cols >> 1) + b * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint8_t lo = float_to_fp4_e2m1(v[2 * j] * inv_scale);
        uint8_t hi = float_to_fp4_e2m1(v[2 * j + 1] * inv_scale);
        out[j] = (uint8_t)((hi << 4) | (lo & 0x0Fu));
    }
}

void bias_gelu_quant_bf16_to_nvfp4_swizzled_v2(
    const __nv_bfloat16* input,
    const __nv_bfloat16* bias,
    uint8_t* fp4_data,
    uint8_t* scale_factors,
    int rows, int cols,
    cudaStream_t stream) {
    if (rows <= 0 || cols <= 0 || (cols & 7) != 0) {
        bias_gelu_quant_bf16_to_nvfp4_swizzled(
            input, bias, fp4_data, scale_factors, rows, cols, stream);
        return;
    }
    int num_blocks = (cols + 15) / 16;
    int n_col_blocks = (num_blocks + 3) / 4;
    long long total = (long long)rows * num_blocks;
    int threads = 256;
    int blocks = (int)((total + threads - 1) / threads);
    bias_gelu_quant_bf16_to_nvfp4_swizzled_v2_kernel<false>
        <<<blocks, threads, 0, stream>>>(
            input, bias, nullptr, fp4_data, scale_factors, rows, cols,
            num_blocks, n_col_blocks);
}

void bias_gelu_quant_bf16_to_nvfp4_swizzled_v2_bf16round(
    const __nv_bfloat16* input,
    const __nv_bfloat16* bias,
    uint8_t* fp4_data,
    uint8_t* scale_factors,
    int rows, int cols,
    cudaStream_t stream) {
    // Bit-identical to [bias_gelu_inplace_bf16 -> quantize_bf16_to_nvfp4_swizzled_v2]
    // while removing the intermediate bf16 store and its re-read. The caller
    // guarantees cols % 8 == 0 (the ViT fc2 shape); the rare fallback keeps
    // the fused fp32 path, which is correct but not byte-identical.
    if (rows <= 0 || cols <= 0 || (cols & 7) != 0) {
        bias_gelu_quant_bf16_to_nvfp4_swizzled(
            input, bias, fp4_data, scale_factors, rows, cols, stream);
        return;
    }
    int num_blocks = (cols + 15) / 16;
    int n_col_blocks = (num_blocks + 3) / 4;
    long long total = (long long)rows * num_blocks;
    int threads = 256;
    int blocks = (int)((total + threads - 1) / threads);
    bias_gelu_quant_bf16_to_nvfp4_swizzled_v2_kernel<false, true>
        <<<blocks, threads, 0, stream>>>(
            input, bias, nullptr, fp4_data, scale_factors, rows, cols,
            num_blocks, n_col_blocks);
}

__global__ void gather_bf16_cols_kernel(
    const __nv_bfloat16* __restrict__ input,
    const int* __restrict__ indices,
    __nv_bfloat16* __restrict__ output,
    int rows, int cols, int n_idx) {
    int row = blockIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows || j >= n_idx) return;
    int col = indices[j];
    output[(size_t)row * n_idx + j] = input[(size_t)row * cols + col];
}

void gather_bf16_cols(
    const __nv_bfloat16* input,
    const int* indices,
    __nv_bfloat16* output,
    int rows, int cols, int n_idx,
    cudaStream_t stream) {
    if (rows <= 0 || cols <= 0 || n_idx <= 0) return;
    dim3 block(256);
    dim3 grid((n_idx + block.x - 1) / block.x, rows);
    gather_bf16_cols_kernel<<<grid, block, 0, stream>>>(
        input, indices, output, rows, cols, n_idx);
}

__global__ void add_side_bias_gelu_gather_zero_quant_bf16_to_nvfp4_swizzled_kernel(
    const __nv_bfloat16* __restrict__ main,
    const __nv_bfloat16* __restrict__ side,
    const __nv_bfloat16* __restrict__ bias,
    const int* __restrict__ zero_gather_indices,
    __nv_bfloat16* __restrict__ side_out,
    uint8_t* __restrict__ fp4_data,
    uint8_t* __restrict__ scale_factors,
    int cols, int n_idx, int num_blocks,
    int n_row_blocks, int n_col_blocks)
{
    int row = blockIdx.x;
    const __nv_bfloat16* row_main = main + (size_t)row * cols;
    const __nv_bfloat16* row_side = side + (size_t)row * cols;
    uint8_t* row_fp4 = fp4_data + (size_t)row * cols / 2;

    extern __shared__ float smem[];
    float* amax = smem;
    unsigned char* zero_mask =
        reinterpret_cast<unsigned char*>(smem + num_blocks);

    for (int b = threadIdx.x; b < num_blocks; b += blockDim.x)
        amax[b] = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x)
        zero_mask[i] = 0;
    __syncthreads();

    for (int j = threadIdx.x; j < n_idx; j += blockDim.x) {
        int col = zero_gather_indices[j];
        float v = __bfloat162float(row_main[col])
                + __bfloat162float(row_side[col])
                + __bfloat162float(bias[col]);
        v = gelu_tanh_nvfp4(v);
        side_out[(size_t)row * n_idx + j] = __float2bfloat16(v);
        zero_mask[col] = 1;
    }
    __syncthreads();

    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float v = 0.0f;
        if (!zero_mask[i]) {
            v = __bfloat162float(row_main[i])
              + __bfloat162float(row_side[i])
              + __bfloat162float(bias[i]);
            v = gelu_tanh_nvfp4(v);
        }
        int blk = i >> 4;
        atomicMax((int*)&amax[blk], __float_as_int(fabsf(v)));
    }
    __syncthreads();

    int rb = row / 128;
    int ri = row % 128;
    for (int b = threadIdx.x; b < num_blocks; b += blockDim.x) {
        float block_amax = __int_as_float(*(int*)&amax[b]);
        float scale = block_amax / 6.0f;
        uint8_t ue_scale = float_to_ue4m3_ceil(scale);
        int cb = b / 4;
        int ci = b % 4;
        int out_idx = (rb * n_col_blocks + cb) * 512
            + (ri % 32) * 16 + (ri / 32) * 4 + ci;
        scale_factors[out_idx] = ue_scale;
        amax[b] = ue4m3_to_float(ue_scale);
    }
    __syncthreads();

    int half_cols = cols >> 1;
    for (int p = threadIdx.x; p < half_cols; p += blockDim.x) {
        int i = p * 2;
        int blk = i >> 4;
        float scale = amax[blk];
        float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;

        float v0 = 0.0f;
        if (!zero_mask[i]) {
            v0 = __bfloat162float(row_main[i])
               + __bfloat162float(row_side[i])
               + __bfloat162float(bias[i]);
            v0 = gelu_tanh_nvfp4(v0);
        }
        v0 *= inv_scale;

        int i1 = i + 1;
        int blk1 = i1 >> 4;
        float scale1 = (blk1 != blk) ? amax[blk1] : scale;
        float inv1 = (scale1 > 0.0f) ? (1.0f / scale1) : 0.0f;
        float v1 = 0.0f;
        if (!zero_mask[i1]) {
            v1 = __bfloat162float(row_main[i1])
               + __bfloat162float(row_side[i1])
               + __bfloat162float(bias[i1]);
            v1 = gelu_tanh_nvfp4(v1);
        }
        v1 *= inv1;

        uint8_t fp4_lo = float_to_fp4_e2m1(v0);
        uint8_t fp4_hi = float_to_fp4_e2m1(v1);
        row_fp4[p] = (fp4_hi << 4) | (fp4_lo & 0x0F);
    }
}

void add_side_bias_gelu_gather_zero_quant_bf16_to_nvfp4_swizzled(
    const __nv_bfloat16* main,
    const __nv_bfloat16* side,
    const __nv_bfloat16* bias,
    const int* zero_gather_indices,
    __nv_bfloat16* side_out,
    uint8_t* fp4_data,
    uint8_t* scale_factors,
    int rows, int cols, int n_idx,
    cudaStream_t stream) {
    if (rows <= 0 || cols <= 0 || n_idx <= 0) return;
    int num_blocks = (cols + 15) / 16;
    int n_row_blocks = (rows + 127) / 128;
    int n_col_blocks = (num_blocks + 3) / 4;
    int threads = 256;
    int smem_size = num_blocks * sizeof(float) + cols * sizeof(unsigned char);
    add_side_bias_gelu_gather_zero_quant_bf16_to_nvfp4_swizzled_kernel
        <<<rows, threads, smem_size, stream>>>(
            main, side, bias, zero_gather_indices, side_out,
            fp4_data, scale_factors, cols, n_idx, num_blocks,
            n_row_blocks, n_col_blocks);
}

void awq_bias_gelu_quant_bf16_to_nvfp4_swizzled(
    const __nv_bfloat16* input,
    const __nv_bfloat16* bias,
    const __nv_bfloat16* inv_s,
    uint8_t* fp4_data,
    uint8_t* scale_factors,
    int rows, int cols,
    cudaStream_t stream) {
    int num_blocks = (cols + 15) / 16;
    int n_row_blocks = (rows + 127) / 128;
    int n_col_blocks = (num_blocks + 3) / 4;
    int threads = 256;
    int smem_size = num_blocks * sizeof(float);
    bias_gelu_quant_bf16_to_nvfp4_swizzled_kernel<true>
        <<<rows, threads, smem_size, stream>>>(
            input, bias, inv_s, fp4_data, scale_factors, cols, num_blocks,
            n_row_blocks, n_col_blocks);
}

template <bool UseAwq>
__global__ void bias_gelu_quant_cached_bf16_to_nvfp4_swizzled_kernel(
    const __nv_bfloat16* __restrict__ input,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ inv_s,
    uint8_t* __restrict__ fp4_data,
    uint8_t* __restrict__ scale_factors,
    int cols, int num_blocks,
    int n_row_blocks, int n_col_blocks)
{
    int row = blockIdx.x;
    const __nv_bfloat16* row_in = input + (size_t)row * cols;
    uint8_t* row_fp4 = fp4_data + (size_t)row * cols / 2;

    extern __shared__ char smem_raw[];
    float* sf_smem = reinterpret_cast<float*>(smem_raw);
    __nv_bfloat16* gelu_smem = reinterpret_cast<__nv_bfloat16*>(
        sf_smem + num_blocks);

    for (int b = threadIdx.x; b < num_blocks; b += blockDim.x)
        sf_smem[b] = 0.0f;
    __syncthreads();

    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float v = __bfloat162float(row_in[i]) + __bfloat162float(bias[i]);
        v = gelu_tanh_nvfp4(v);
        __nv_bfloat16 vb = __float2bfloat16(v);
        gelu_smem[i] = vb;
        float qv = __bfloat162float(vb);
        if constexpr (UseAwq) {
            qv *= __bfloat162float(inv_s[i]);
        }
        int blk = i >> 4;
        atomicMax((int*)&sf_smem[blk], __float_as_int(fabsf(qv)));
    }
    __syncthreads();

    int rb = row / 128;
    int ri = row % 128;
    for (int b = threadIdx.x; b < num_blocks; b += blockDim.x) {
        float amax = sf_smem[b];
        float scale = amax / 6.0f;
        uint8_t ue_scale = float_to_ue4m3_ceil(scale);

        int cb = b / 4;
        int ci = b % 4;
        int out_idx = (rb * n_col_blocks + cb) * 512
            + (ri % 32) * 16 + (ri / 32) * 4 + ci;
        scale_factors[out_idx] = ue_scale;

        sf_smem[b] = ue4m3_to_float(ue_scale);
    }
    __syncthreads();

    int half_cols = cols >> 1;
    for (int p = threadIdx.x; p < half_cols; p += blockDim.x) {
        int i = p * 2;
        int blk = i >> 4;
        float scale = sf_smem[blk];
        float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;

        float v0 = __bfloat162float(gelu_smem[i]);
        float v1 = __bfloat162float(gelu_smem[i + 1]);
        if constexpr (UseAwq) {
            v0 *= __bfloat162float(inv_s[i]);
            v1 *= __bfloat162float(inv_s[i + 1]);
        }
        v0 *= inv_scale;

        int blk1 = (i + 1) >> 4;
        if (blk1 != blk) {
            float scale1 = sf_smem[blk1];
            float inv1 = (scale1 > 0.0f) ? (1.0f / scale1) : 0.0f;
            v1 *= inv1;
        } else {
            v1 *= inv_scale;
        }

        uint8_t fp4_lo = float_to_fp4_e2m1(v0);
        uint8_t fp4_hi = float_to_fp4_e2m1(v1);
        row_fp4[p] = (fp4_hi << 4) | (fp4_lo & 0x0F);
    }
}

void bias_gelu_quant_cached_bf16_to_nvfp4_swizzled(
    const __nv_bfloat16* input,
    const __nv_bfloat16* bias,
    uint8_t* fp4_data,
    uint8_t* scale_factors,
    int rows, int cols,
    cudaStream_t stream) {
    int num_blocks = (cols + 15) / 16;
    int n_row_blocks = (rows + 127) / 128;
    int n_col_blocks = (num_blocks + 3) / 4;
    int threads = 256;
    int smem_size = num_blocks * sizeof(float)
        + cols * sizeof(__nv_bfloat16);
    bias_gelu_quant_cached_bf16_to_nvfp4_swizzled_kernel<false>
        <<<rows, threads, smem_size, stream>>>(
            input, bias, nullptr, fp4_data, scale_factors, cols, num_blocks,
            n_row_blocks, n_col_blocks);
}

void awq_bias_gelu_quant_cached_bf16_to_nvfp4_swizzled(
    const __nv_bfloat16* input,
    const __nv_bfloat16* bias,
    const __nv_bfloat16* inv_s,
    uint8_t* fp4_data,
    uint8_t* scale_factors,
    int rows, int cols,
    cudaStream_t stream) {
    int num_blocks = (cols + 15) / 16;
    int n_row_blocks = (rows + 127) / 128;
    int n_col_blocks = (num_blocks + 3) / 4;
    int threads = 256;
    int smem_size = num_blocks * sizeof(float)
        + cols * sizeof(__nv_bfloat16);
    bias_gelu_quant_cached_bf16_to_nvfp4_swizzled_kernel<true>
        <<<rows, threads, smem_size, stream>>>(
            input, bias, inv_s, fp4_data, scale_factors, cols, num_blocks,
            n_row_blocks, n_col_blocks);
}

template <bool UseAwq>
__global__ void fp8_static_to_nvfp4_swizzled_kernel(
    const __nv_fp8_e4m3* __restrict__ input,
    const float* __restrict__ scale,
    const __nv_bfloat16* __restrict__ inv_s,
    uint8_t* __restrict__ fp4_data,
    uint8_t* __restrict__ scale_factors,
    int cols, int num_blocks,
    int n_row_blocks, int n_col_blocks)
{
    int row = blockIdx.x;
    const __nv_fp8_e4m3* row_in = input + (size_t)row * cols;
    uint8_t* row_fp4 = fp4_data + (size_t)row * cols / 2;
    const float fp8_scale = *scale;

    extern __shared__ float smem[];

    for (int b = threadIdx.x; b < num_blocks; b += blockDim.x)
        smem[b] = 0.0f;
    __syncthreads();

    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float v = float(row_in[i]) * fp8_scale;
        if constexpr (UseAwq) {
            v *= __bfloat162float(inv_s[i]);
        }
        int blk = i >> 4;
        atomicMax((int*)&smem[blk], __float_as_int(fabsf(v)));
    }
    __syncthreads();

    int rb = row / 128;
    int ri = row % 128;
    for (int b = threadIdx.x; b < num_blocks; b += blockDim.x) {
        float amax = __int_as_float(*(int*)&smem[b]);
        float scale_abs = amax / 6.0f;
        uint8_t ue_scale = float_to_ue4m3_ceil(scale_abs);

        int cb = b / 4;
        int ci = b % 4;
        int out_idx = (rb * n_col_blocks + cb) * 512
            + (ri % 32) * 16 + (ri / 32) * 4 + ci;
        scale_factors[out_idx] = ue_scale;

        smem[b] = ue4m3_to_float(ue_scale);
    }
    __syncthreads();

    int half_cols = cols >> 1;
    for (int p = threadIdx.x; p < half_cols; p += blockDim.x) {
        int i = p * 2;
        int blk = i >> 4;
        float block_scale = smem[blk];
        float inv_block = (block_scale > 0.0f) ? (1.0f / block_scale) : 0.0f;

        float v0 = float(row_in[i]) * fp8_scale;
        float v1 = float(row_in[i + 1]) * fp8_scale;
        if constexpr (UseAwq) {
            v0 *= __bfloat162float(inv_s[i]);
            v1 *= __bfloat162float(inv_s[i + 1]);
        }
        v0 *= inv_block;

        int blk1 = (i + 1) >> 4;
        if (blk1 != blk) {
            float scale1 = smem[blk1];
            float inv1 = (scale1 > 0.0f) ? (1.0f / scale1) : 0.0f;
            v1 *= inv1;
        } else {
            v1 *= inv_block;
        }

        uint8_t fp4_lo = float_to_fp4_e2m1(v0);
        uint8_t fp4_hi = float_to_fp4_e2m1(v1);
        row_fp4[p] = (fp4_hi << 4) | (fp4_lo & 0x0F);
    }
}

void fp8_static_to_nvfp4_swizzled(
    const __nv_fp8_e4m3* input,
    const float* scale,
    uint8_t* fp4_data,
    uint8_t* scale_factors,
    int rows, int cols,
    cudaStream_t stream) {
    int num_blocks = (cols + 15) / 16;
    int n_row_blocks = (rows + 127) / 128;
    int n_col_blocks = (num_blocks + 3) / 4;
    int threads = 256;
    int smem_size = num_blocks * sizeof(float);
    fp8_static_to_nvfp4_swizzled_kernel<false>
        <<<rows, threads, smem_size, stream>>>(
            input, scale, nullptr, fp4_data, scale_factors, cols, num_blocks,
            n_row_blocks, n_col_blocks);
}

void awq_fp8_static_to_nvfp4_swizzled(
    const __nv_fp8_e4m3* input,
    const float* scale,
    const __nv_bfloat16* inv_s,
    uint8_t* fp4_data,
    uint8_t* scale_factors,
    int rows, int cols,
    cudaStream_t stream) {
    int num_blocks = (cols + 15) / 16;
    int n_row_blocks = (rows + 127) / 128;
    int n_col_blocks = (num_blocks + 3) / 4;
    int threads = 256;
    int smem_size = num_blocks * sizeof(float);
    fp8_static_to_nvfp4_swizzled_kernel<true>
        <<<rows, threads, smem_size, stream>>>(
            input, scale, inv_s, fp4_data, scale_factors, cols, num_blocks,
            n_row_blocks, n_col_blocks);
}

// ================================================================
// FUSED: rms_norm(x) + nvfp4 swizzled-SF quant.
// Single kernel replaces (rms_norm_bf16 → quantize_bf16_to_nvfp4_swizzled).
// Reads input bf16 ONCE, writes packed FP4 + swizzled SF directly.
//
// Math (Qwen3.5 RMSNorm with (1+w) precomputed weight):
//   rms     = rsqrt( mean(x^2) + eps )
//   normed  = x * rms * weight                 (per-element)
//   then quantize 16-element blocks of `normed` to NVFP4 e2m1 + UE4M3 SF.
//
// Layout: shared memory holds normed BF16 row + per-block scale (UE4M3 →
// fp32). One thread block per row.
// ================================================================
__global__ void rms_norm_to_nvfp4_swizzled_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ rms_weight,    // (D,)
    uint8_t* __restrict__ packed,                    // (rows, D/2)
    uint8_t* __restrict__ sf_swz,
    int cols, int num_blocks, int n_col_blocks,
    float eps)
{
    const int row = blockIdx.x;
    const __nv_bfloat16* row_in = x + (size_t)row * cols;
    uint8_t* row_fp4 = packed + (size_t)row * cols / 2;

    // smem layout:
    //   [0 .. 31]                       warp-reduction scratch (block_reduce_sum)
    //   [32 .. 32+num_blocks-1]         per-16-element-block fp32 scales
    //   [32+num_blocks ..]              cols/2 bf16x2 packed normed values
    extern __shared__ float smem_dyn[];
    float* warp_red = smem_dyn;
    float* sf_smem = smem_dyn + 32;
    __nv_bfloat16* normed = reinterpret_cast<__nv_bfloat16*>(sf_smem + num_blocks);

    // ── Phase 1: sum of squares → RMS ──
    float local_ssq = 0.f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float v = __bfloat162float(row_in[i]);
        local_ssq += v * v;
    }
    float ssq = block_reduce_sum(local_ssq, warp_red);
    const float rms = rsqrtf(ssq / cols + eps);

    // ── Phase 2: produce normed values into smem (bf16) + per-block amax ──
    for (int b = threadIdx.x; b < num_blocks; b += blockDim.x)
        sf_smem[b] = 0.f;
    __syncthreads();

    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float xv = __bfloat162float(row_in[i]);
        float wv = __bfloat162float(rms_weight[i]);
        float n_fp32 = xv * rms * wv;
        __nv_bfloat16 nb = __float2bfloat16(n_fp32);
        normed[i] = nb;
        // amax over the bf16-rounded value (matches the unfused path
        // where rms_norm writes BF16 to global, then quantize reads
        // BF16 → fp32 → fabsf; bit-equivalent).
        float n_bf16 = __bfloat162float(nb);
        int blk = i >> 4;
        atomicMax((int*)&sf_smem[blk], __float_as_int(fabsf(n_bf16)));
    }
    __syncthreads();

    // ── Phase 3: per-block UE4M3 scale → swizzled SF write + dequant for pack ──
    int rb = row / 128;
    int ri = row % 128;
    for (int b = threadIdx.x; b < num_blocks; b += blockDim.x) {
        float amax = __int_as_float(*(int*)&sf_smem[b]);
        float scale = amax / 6.0f;
        uint8_t ue_scale = float_to_ue4m3_ceil(scale);

        int cb = b / 4;
        int ci = b % 4;
        int out_idx = (rb * n_col_blocks + cb) * 512
                      + (ri % 32) * 16 + (ri / 32) * 4 + ci;
        sf_swz[out_idx] = ue_scale;
        sf_smem[b] = ue4m3_to_float(ue_scale);
    }
    __syncthreads();

    // ── Phase 4: pack normed → FP4 e2m1 (2 per byte) ──
    int half_cols = cols >> 1;
    for (int p = threadIdx.x; p < half_cols; p += blockDim.x) {
        int i = p * 2;
        int blk = i >> 4;
        float scale = sf_smem[blk];
        float inv_scale = (scale > 0.f) ? (1.f / scale) : 0.f;

        float v0 = __bfloat162float(normed[i]) * inv_scale;
        float v1 = __bfloat162float(normed[i + 1]) * inv_scale;
        // Same-block always (16-element blocks, pairs are within block).
        uint8_t lo = float_to_fp4_e2m1(v0);
        uint8_t hi = float_to_fp4_e2m1(v1);
        row_fp4[p] = (hi << 4) | (lo & 0x0F);
    }
}

void rms_norm_to_nvfp4_swizzled_bf16(
    const __nv_bfloat16* x, const __nv_bfloat16* rms_weight,
    uint8_t* packed, uint8_t* sf_swz,
    int rows, int cols, float eps,
    cudaStream_t stream)
{
    int num_blocks = (cols + 15) / 16;
    int n_col_blocks = (num_blocks + 3) / 4;
    int threads = 256;
    // smem: 32 fp32 reduction scratch + num_blocks fp32 scales + cols bf16 normed
    size_t smem_size = 32 * sizeof(float)
                       + num_blocks * sizeof(float)
                       + cols * sizeof(__nv_bfloat16);
    rms_norm_to_nvfp4_swizzled_bf16_kernel<<<rows, threads, smem_size, stream>>>(
        x, rms_weight, packed, sf_swz, cols, num_blocks, n_col_blocks, eps);
}

// ── v2: same math, but the per-16-block amax is computed WITHOUT smem atomics.
// v1 does 4096 atomicMax into 256 smem addresses (16-way contention). Here phase 2
// only writes `normed`; a separate pass has each thread own whole 16-element blocks
// (grid-strided) and reduce them with fmaxf — order-independent so the amax (and
// thus the SF and the packed FP4) is BIT-IDENTICAL to v1. sf_smem holds plain
// floats (no int-reinterpret). ──
__global__ void rms_norm_to_nvfp4_swizzled_bf16_v2_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ rms_weight,
    uint8_t* __restrict__ packed,
    uint8_t* __restrict__ sf_swz,
    int cols, int num_blocks, int n_col_blocks,
    float eps)
{
    const int row = blockIdx.x;
    const __nv_bfloat16* row_in = x + (size_t)row * cols;
    uint8_t* row_fp4 = packed + (size_t)row * cols / 2;

    extern __shared__ float smem_dyn[];
    float* warp_red = smem_dyn;
    float* sf_smem = smem_dyn + 32;
    __nv_bfloat16* normed = reinterpret_cast<__nv_bfloat16*>(sf_smem + num_blocks);

    // ── Phase 1: prefetch the thread's row elements into registers (the
    // independent loads issue back-to-back = ONE memory latency instead of
    // one-per-grid-stride-iter), then sum of squares. The cached values are
    // reused in phase 2 so x is read only ONCE. MAXNPER=16 covers cols<=16*
    // blockDim (4096 at 256 threads — the prefill norm). ──
    constexpr int MAXNPER = 16;
    float xv[MAXNPER];
    #pragma unroll
    for (int k = 0; k < MAXNPER; ++k) {
        int i = threadIdx.x + k * blockDim.x;
        xv[k] = (i < cols) ? __bfloat162float(row_in[i]) : 0.f;
    }
    float local_ssq = 0.f;
    #pragma unroll
    for (int k = 0; k < MAXNPER; ++k)
        local_ssq += xv[k] * xv[k];
    float ssq = block_reduce_sum(local_ssq, warp_red);
    const float rms = rsqrtf(ssq / cols + eps);

    // ── Phase 2: normalize from the cached regs (NO x re-read), write normed ──
    #pragma unroll
    for (int k = 0; k < MAXNPER; ++k) {
        int i = threadIdx.x + k * blockDim.x;
        if (i < cols) {
            float wv = __bfloat162float(rms_weight[i]);
            normed[i] = __float2bfloat16(xv[k] * rms * wv);
        }
    }
    __syncthreads();

    // ── Phase 3 (FUSED amax → SF → pack, NO syncs): each thread owns whole
    // 16-element blocks. Reads its block's 16 normed once, computes the amax,
    // the UE4M3 swizzled SF, then packs the 8 FP4 output bytes — all locally,
    // so the two inter-phase __syncthreads of v1 are gone. Bit-identical
    // (same amax / ue4m3 ceil / e2m1 encode). ──
    const int rb = row / 128;
    const int ri = row % 128;
    for (int b = threadIdx.x; b < num_blocks; b += blockDim.x) {
        const int base = b << 4;
        float vals[16];
        float amax = 0.f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            vals[j] = __bfloat162float(normed[base + j]);
            amax = fmaxf(amax, fabsf(vals[j]));
        }
        float scale = amax / 6.0f;
        uint8_t ue_scale = float_to_ue4m3_ceil(scale);

        int cb = b / 4;
        int ci = b % 4;
        int out_idx = (rb * n_col_blocks + cb) * 512
                      + (ri % 32) * 16 + (ri / 32) * 4 + ci;
        sf_swz[out_idx] = ue_scale;

        float fscale = ue4m3_to_float(ue_scale);
        float inv_scale = (fscale > 0.f) ? (1.f / fscale) : 0.f;
        uint8_t* blk_fp4 = row_fp4 + base / 2;   // 8 bytes for this 16-block
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint8_t lo = float_to_fp4_e2m1_branchless(vals[2 * j]     * inv_scale);
            uint8_t hi = float_to_fp4_e2m1_branchless(vals[2 * j + 1] * inv_scale);
            blk_fp4[j] = (hi << 4) | (lo & 0x0F);
        }
    }
}

void rms_norm_to_nvfp4_swizzled_bf16_v2(
    const __nv_bfloat16* x, const __nv_bfloat16* rms_weight,
    uint8_t* packed, uint8_t* sf_swz,
    int rows, int cols, float eps,
    cudaStream_t stream)
{
    int num_blocks = (cols + 15) / 16;
    int n_col_blocks = (num_blocks + 3) / 4;
    int threads = 256;
    // The v2 kernel's register prefetch (MAXNPER=16) covers cols <= 16*threads.
    // Fall back to the scalar v1 for wider rows (keeps it correct/general).
    if (cols > 16 * threads) {
        rms_norm_to_nvfp4_swizzled_bf16(x, rms_weight, packed, sf_swz,
                                        rows, cols, eps, stream);
        return;
    }
    size_t smem_size = 32 * sizeof(float)
                       + num_blocks * sizeof(float)
                       + cols * sizeof(__nv_bfloat16);
    rms_norm_to_nvfp4_swizzled_bf16_v2_kernel<<<rows, threads, smem_size, stream>>>(
        x, rms_weight, packed, sf_swz, cols, num_blocks, n_col_blocks, eps);
}

// ── v3: vectorized memory pipeline (same math as v2) ──
// v2's phase-1 loads x one bf16 at a time: a warp transaction moves 64B =
// half a 128B line, capping the kernel at ~50% of HBM peak (measured 49%
// at the S=512 prefill norm). v3 loads x and the norm weight as uint4
// (8 x bf16) per thread and stores each 16-element block's 8 packed FP4
// bytes as one uint2, keeping every transaction full-width. The ssq
// accumulation regroups (contiguous 8-chunks per thread instead of
// column-strided singles), so the fp32 sum can differ from v2 in the
// last ulp — same trade the v3 norm+RoPE kernels made.
template <bool Exact>
__global__ void rms_norm_to_nvfp4_swizzled_bf16_v3_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ rms_weight,
    uint8_t* __restrict__ packed,
    uint8_t* __restrict__ sf_swz,
    int cols, int num_blocks, int n_col_blocks,
    float eps)
{
    const int row = blockIdx.x;
    const __nv_bfloat16* row_in = x + (size_t)row * cols;
    uint8_t* row_fp4 = packed + (size_t)row * cols / 2;

    extern __shared__ float smem_dyn[];
    float* warp_red = smem_dyn;
    __nv_bfloat16* normed = reinterpret_cast<__nv_bfloat16*>(warp_red + 32);
    flash_rt::pdl::pdl_trigger();
    flash_rt::pdl::pdl_wait();

    // ── Phase 1: uint4 (8 x bf16) row loads, sum of squares ──
    constexpr int VEC = 8;
    constexpr int MAXCHUNK = 2;                 // covers cols <= 2*8*blockDim
    const int n_chunks = cols / VEC;
    uint4 xr[MAXCHUNK];
    #pragma unroll
    for (int k = 0; k < MAXCHUNK; ++k) {
        int c = threadIdx.x + k * blockDim.x;
        if (c < n_chunks)
            xr[k] = reinterpret_cast<const uint4*>(row_in)[c];
    }
    float local_ssq = 0.f;
    #pragma unroll
    for (int k = 0; k < MAXCHUNK; ++k) {
        int c = threadIdx.x + k * blockDim.x;
        if (c < n_chunks) {
            const __nv_bfloat16* v = reinterpret_cast<const __nv_bfloat16*>(&xr[k]);
            #pragma unroll
            for (int j = 0; j < VEC; ++j) {
                float f = __bfloat162float(v[j]);
                local_ssq += f * f;
            }
        }
    }
    float ssq = block_reduce_sum(local_ssq, warp_red);
    const float rms = rsqrtf(ssq / cols + eps);

    // ── Phase 2: normalize from the cached regs (weight also uint4), stage
    // the normed row to smem with full uint4 stores ──
    #pragma unroll
    for (int k = 0; k < MAXCHUNK; ++k) {
        int c = threadIdx.x + k * blockDim.x;
        if (c < n_chunks) {
            uint4 wr = reinterpret_cast<const uint4*>(rms_weight)[c];
            const __nv_bfloat16* v = reinterpret_cast<const __nv_bfloat16*>(&xr[k]);
            const __nv_bfloat16* w = reinterpret_cast<const __nv_bfloat16*>(&wr);
            uint4 nr;
            __nv_bfloat16* n = reinterpret_cast<__nv_bfloat16*>(&nr);
            #pragma unroll
            for (int j = 0; j < VEC; ++j)
                n[j] = __float2bfloat16(
                    __bfloat162float(v[j]) * rms * __bfloat162float(w[j]));
            reinterpret_cast<uint4*>(normed)[c] = nr;
        }
    }
    __syncthreads();

    // ── Phase 3: fused amax → SF → pack (same as v2), 8-byte packed store ──
    const int rb = row / 128;
    const int ri = row % 128;
    for (int b = threadIdx.x; b < num_blocks; b += blockDim.x) {
        const int base = b << 4;
        float vals[16];
        float amax = 0.f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            vals[j] = __bfloat162float(normed[base + j]);
            amax = fmaxf(amax, fabsf(vals[j]));
        }
        float scale = amax / 6.0f;
        uint8_t ue_scale = float_to_ue4m3_ceil(scale);

        int cb = b / 4;
        int ci = b % 4;
        int out_idx = (rb * n_col_blocks + cb) * 512
                      + (ri % 32) * 16 + (ri / 32) * 4 + ci;
        sf_swz[out_idx] = ue_scale;

        float fscale = ue4m3_to_float(ue_scale);
        float inv_scale = (fscale > 0.f) ? (1.f / fscale) : 0.f;
        uint8_t pk[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if constexpr (Exact) {
                pk[j] = float2_to_fp4_e2m1x2_exact(
                    vals[2 * j] * inv_scale, vals[2 * j + 1] * inv_scale);
            } else {
                uint8_t lo = float_to_fp4_e2m1_branchless(vals[2 * j] * inv_scale);
                uint8_t hi = float_to_fp4_e2m1_branchless(vals[2 * j + 1] * inv_scale);
                pk[j] = (hi << 4) | (lo & 0x0F);
            }
        }
        *reinterpret_cast<uint2*>(row_fp4 + base / 2) =
            *reinterpret_cast<const uint2*>(pk);
    }
}

// ── v3, register-resident (bit-identical to the 256-thread kernel) ──
// The row stays in registers from load to pack (no smem staging, one
// barrier), and R warps serve a row (R = 8 is the v3 geometry; fewer warps
// trade per-thread work for residency, measured slower at 2048 columns).
// Real warp r plays the v3 warps w = r, r+R, ... (lane l of it the v3
// threads l + 32*w). Each owns the same 8-element
// chunks and forms the same per-thread partial sums; the shfl_down tree runs
// inside every virtual warp and the 8 warp sums go through block_reduce_sum's
// zero-padded second-level tree, so rms -- and with it every packed byte and
// scale -- matches v3 bit for bit. A 16-element block spans the chunks of an
// even/odd lane pair, which swap amax halves and each pack their own 4 bytes.
template <int R, int ROWS>
__global__ void __launch_bounds__(32 * R * ROWS)
rms_norm_to_nvfp4_swizzled_bf16_v3_rows_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ rms_weight,
    uint8_t* __restrict__ packed,
    uint8_t* __restrict__ sf_swz,
    int rows, int cols, int n_col_blocks, float eps)
{
    constexpr int VEC = 8;
    constexpr int NW = 8;                       // warps of the v3 CTA
    constexpr int PER = NW / R;                 // virtual warps per real warp
    __shared__ float wsum[ROWS][NW];
    const int lane = threadIdx.x & 31;
    const int r = (threadIdx.x >> 5) % R;
    const int lr = threadIdx.x / (32 * R);
    const int row = blockIdx.x * ROWS + lr;
    const int n_chunks = cols / VEC;            // <= 256
    flash_rt::pdl::pdl_trigger();
    // the norm weight is constant: fetch it before the dependency wait
    uint4 wr[PER];
    #pragma unroll
    for (int k = 0; k < PER; ++k) {
        const int c = lane + 32 * (r + R * k);
        if (c < n_chunks) wr[k] = reinterpret_cast<const uint4*>(rms_weight)[c];
    }
    flash_rt::pdl::pdl_wait();
    const bool live = row < rows;
    const __nv_bfloat16* row_in = x + (size_t)(live ? row : 0) * cols;

    uint4 xr[PER];
    #pragma unroll
    for (int k = 0; k < PER; ++k) {
        const int c = lane + 32 * (r + R * k);
        if (live && c < n_chunks) xr[k] = reinterpret_cast<const uint4*>(row_in)[c];
    }
    #pragma unroll
    for (int k = 0; k < PER; ++k) {
        float local_ssq = 0.f;
        const int c = lane + 32 * (r + R * k);
        if (live && c < n_chunks) {
            const __nv_bfloat16* v = reinterpret_cast<const __nv_bfloat16*>(&xr[k]);
            #pragma unroll
            for (int j = 0; j < VEC; ++j) {
                float f = __bfloat162float(v[j]);
                local_ssq += f * f;
            }
        }
        float val = local_ssq;                  // warp_reduce_sum
        val += __shfl_down_sync(0xffffffff, val, 16);
        val += __shfl_down_sync(0xffffffff, val, 8);
        val += __shfl_down_sync(0xffffffff, val, 4);
        val += __shfl_down_sync(0xffffffff, val, 2);
        val += __shfl_down_sync(0xffffffff, val, 1);
        if (lane == 0) wsum[lr][r + R * k] = val;
    }
    __syncthreads();
    if (!live) return;
    // second level on {s0..s7, 0, ...}: the +0 steps are exact, leaving
    // ((s0+s4)+(s2+s6)) + ((s1+s5)+(s3+s7)).
    const float* ws = wsum[lr];
    const float ssq = ((ws[0] + ws[4]) + (ws[2] + ws[6]))
                    + ((ws[1] + ws[5]) + (ws[3] + ws[7]));
    const float rms = rsqrtf(ssq / cols + eps);

    uint8_t* row_fp4 = packed + (size_t)row * cols / 2;
    const int rb = row / 128;
    const int ri = row % 128;
    const bool odd = lane & 1;
    #pragma unroll
    for (int k = 0; k < PER; ++k) {
        const int c = lane + 32 * (r + R * k);  // chunk; block b = c / 2
        if (32 * (r + R * k) >= n_chunks) break;  // warp-uniform
        const __nv_bfloat16* v = reinterpret_cast<const __nv_bfloat16*>(&xr[k]);
        const __nv_bfloat16* wt = reinterpret_cast<const __nv_bfloat16*>(&wr[k]);
        float vals[VEC];
        float amax = 0.f;
        #pragma unroll
        for (int j = 0; j < VEC; ++j) {
            const __nv_bfloat16 nb = __float2bfloat16(
                __bfloat162float(v[j]) * rms * __bfloat162float(wt[j]));
            vals[j] = __bfloat162float(nb);
            amax = fmaxf(amax, fabsf(vals[j]));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
        if (c >= n_chunks) continue;
        const float scale = amax / 6.0f;
        const uint8_t ue_scale = float_to_ue4m3_ceil(scale);
        const int b = c >> 1;
        if (!odd) {
            const int cb = b / 4;
            const int ci = b % 4;
            sf_swz[(rb * n_col_blocks + cb) * 512 + (ri % 32) * 16 + (ri / 32) * 4 + ci] =
                ue_scale;
        }
        const float fscale = ue4m3_to_float(ue_scale);
        const float inv_scale = (fscale > 0.f) ? (1.f / fscale) : 0.f;
        uint8_t pk[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            pk[j] = float2_to_fp4_e2m1x2_exact(vals[2 * j] * inv_scale, vals[2 * j + 1] * inv_scale);
        *reinterpret_cast<uint32_t*>(row_fp4 + c * 4) =
            *reinterpret_cast<const uint32_t*>(pk);
    }
}

template <int R, int ROWS>
static void launch_rms_rows(const __nv_bfloat16* x, const __nv_bfloat16* w, uint8_t* packed,
                            uint8_t* sf, int rows, int cols, int n_col_blocks, float eps,
                            cudaStream_t stream) {
    flash_rt::pdl::launch(rms_norm_to_nvfp4_swizzled_bf16_v3_rows_kernel<R, ROWS>,
                          dim3((rows + ROWS - 1) / ROWS), dim3(32 * R * ROWS), 0, stream,
                          flash_rt::pdl::enabled(),
                          x, w, packed, sf, rows, cols, n_col_blocks, eps);
}

void rms_norm_to_nvfp4_swizzled_bf16_v3(
    const __nv_bfloat16* x, const __nv_bfloat16* rms_weight,
    uint8_t* packed, uint8_t* sf_swz,
    int rows, int cols, float eps,
    cudaStream_t stream)
{
    int num_blocks = (cols + 15) / 16;
    int n_col_blocks = (num_blocks + 3) / 4;
    int threads = 256;
    // The vector path needs 16-element-aligned rows and its register budget
    // covers cols <= 8*2*threads. Fall back to v2 (which falls back to v1)
    // outside that envelope.
    if (cols % 16 != 0 || cols > 8 * 2 * threads) {
        rms_norm_to_nvfp4_swizzled_bf16_v2(x, rms_weight, packed, sf_swz,
                                           rows, cols, eps, stream);
        return;
    }
    // Rows the 256-thread kernel covers in a single chunk (cols <= 2048) take
    // its register-resident twin (no smem staging, the norm weight fetched
    // before the dependency wait): 3.70 vs 4.75 us at 256 x 2048, identical
    // bytes. FLASHRT_RMS_NVFP4_ROWS=0 keeps the staged kernel for A/B work.
    static const int rows_env = [] {
        const char* e = std::getenv("FLASHRT_RMS_NVFP4_ROWS");
        return e ? std::atoi(e) : -1;
    }();
    const bool rows_kernel = rows_env >= 0 ? rows_env != 0
                                           : flash_rt::kernels::fast_producers();
    if (rows_kernel && cols % 256 == 0 && cols <= 8 * threads) {
        launch_rms_rows<8, 1>(x, rms_weight, packed, sf_swz, rows, cols, n_col_blocks, eps,
                              stream);
        return;
    }
    size_t smem_size = 32 * sizeof(float) + cols * sizeof(__nv_bfloat16);
    // The exact encoder is a model-scoped precision choice (VLA opts in);
    // every other caller keeps the upstream branchless encoder.
    if (flash_rt::kernels::fast_producers()) {
        flash_rt::pdl::launch(rms_norm_to_nvfp4_swizzled_bf16_v3_kernel<true>,
                          dim3(rows), dim3(threads),
                          smem_size, stream, flash_rt::pdl::enabled(),
                          x, rms_weight, packed, sf_swz, cols, num_blocks, n_col_blocks, eps);
    } else {
        flash_rt::pdl::launch(rms_norm_to_nvfp4_swizzled_bf16_v3_kernel<false>,
                          dim3(rows), dim3(threads),
                          smem_size, stream, flash_rt::pdl::enabled(),
                          x, rms_weight, packed, sf_swz, cols, num_blocks, n_col_blocks, eps);
    }
}

// ================================================================
// FUSED: affine layer_norm(x, weight, bias) + nvfp4 swizzled-SF quant.
// Matches the unfused Motus cross path:
//   layer_norm(x, weight, bias) -> BF16 global
//   quantize_bf16_to_nvfp4_swizzled(normed)
// by rounding the normalized value through BF16 in registers before
// choosing NVFP4 block scales and packing.
// ================================================================
__global__ void layer_norm_to_nvfp4_swizzled_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias,
    uint8_t* __restrict__ packed,
    uint8_t* __restrict__ sf_swz,
    int cols, int num_blocks, int n_col_blocks,
    float eps)
{
    const int row = blockIdx.x;
    const __nv_bfloat16* row_in = x + (size_t)row * cols;
    uint8_t* row_fp4 = packed + (size_t)row * cols / 2;

    extern __shared__ float smem_dyn[];
    float* warp_red = smem_dyn;
    float* sf_smem = smem_dyn + 32;
    __nv_bfloat16* normed = reinterpret_cast<__nv_bfloat16*>(
        sf_smem + num_blocks);

    float local_sum = 0.f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        local_sum += __bfloat162float(row_in[i]);
    }
    float sum = block_reduce_sum(local_sum, warp_red);
    const float mean = sum / cols;

    float local_var = 0.f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float d = __bfloat162float(row_in[i]) - mean;
        local_var += d * d;
    }
    float var = block_reduce_sum(local_var, warp_red);
    const float inv_std = rsqrtf(var / cols + eps);

    // One thread per 16-element quant block: the block amax is a sequential
    // max over the thread's own 16 values (order-independent, so the result is
    // identical to the atomicMax form) and it needs no shared-memory atomics or
    // extra barrier -- the atomics made this kernel ~10x slower than its
    // bandwidth floor.
    for (int b = threadIdx.x; b < num_blocks; b += blockDim.x) {
        float amax = 0.f;
        const int i0 = b << 4;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int i = i0 + j;
            float xv = __bfloat162float(row_in[i]);
            float wv = __bfloat162float(weight[i]);
            float bv = __bfloat162float(bias[i]);
            float n_fp32 = (xv - mean) * inv_std * wv + bv;
            __nv_bfloat16 nb = __float2bfloat16(n_fp32);
            normed[i] = nb;
            amax = fmaxf(amax, fabsf(__bfloat162float(nb)));
        }
        sf_smem[b] = amax;
    }
    __syncthreads();

    int rb = row / 128;
    int ri = row % 128;
    for (int b = threadIdx.x; b < num_blocks; b += blockDim.x) {
        float amax = __int_as_float(*(int*)&sf_smem[b]);
        float scale = amax / 6.0f;
        uint8_t ue_scale = float_to_ue4m3_ceil(scale);
        int cb = b / 4;
        int ci = b % 4;
        int out_idx = (rb * n_col_blocks + cb) * 512
                      + (ri % 32) * 16 + (ri / 32) * 4 + ci;
        sf_swz[out_idx] = ue_scale;
        sf_smem[b] = ue4m3_to_float(ue_scale);
    }
    __syncthreads();

    int half_cols = cols >> 1;
    for (int p = threadIdx.x; p < half_cols; p += blockDim.x) {
        int i = p * 2;
        int blk = i >> 4;
        float scale = sf_smem[blk];
        float inv_scale = (scale > 0.f) ? (1.f / scale) : 0.f;
        float v0 = __bfloat162float(normed[i]) * inv_scale;
        float v1 = __bfloat162float(normed[i + 1]) * inv_scale;
        uint8_t lo = float_to_fp4_e2m1(v0);
        uint8_t hi = float_to_fp4_e2m1(v1);
        row_fp4[p] = (hi << 4) | (lo & 0x0F);
    }
}

// ── v2: same math, warp-per-128-column chunks ──────────────────────────
// One CTA per row, one warp per cols/nwarps chunk. The two LayerNorm
// reductions become warp shuffles plus one 8-partial fold (three barriers in
// total instead of six), each 16-element quant block is owned by one 4-lane
// group (amax via a 2-step shuffle, no shared-memory atomics), and the row is
// read once per pass from L2. Not bit-identical to v1: the reduction tree is
// different, so the mean/variance differ in the last ulp.
__global__ void layer_norm_to_nvfp4_swizzled_bf16_v2_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias,
    uint8_t* __restrict__ packed,
    uint8_t* __restrict__ sf_swz,
    int cols, int num_blocks, int n_col_blocks,
    float eps)
{
    const int row = blockIdx.x;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    const int chunk = cols / nwarps;                 // multiple of 128
    const int c0 = warp * chunk;
    const __nv_bfloat16* row_in = x + (size_t)row * cols;
    uint8_t* row_fp4 = packed + (size_t)row * cols / 2;

    extern __shared__ float smem_dyn[];
    float* part = smem_dyn;                          // [nwarps]
    float* sfs = smem_dyn + nwarps;                  // [num_blocks] scales
    __nv_bfloat16* normed = reinterpret_cast<__nv_bfloat16*>(sfs + num_blocks);

    float s = 0.f;
    for (int k = 0; k < chunk; k += 128) {
        const int base = c0 + k + lane * 4;
        const float4 raw = *reinterpret_cast<const float4*>(row_in + base);
        const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
        for (int j = 0; j < 4; ++j) s += __bfloat162float(h[j]);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
    if (lane == 0) part[warp] = s;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < nwarps) ? part[lane] : 0.f;
        for (int off = nwarps >> 1; off > 0; off >>= 1)
            t += __shfl_xor_sync(0xffffffffu, t, off);
        if (lane == 0) part[0] = t / (float)cols;
    }
    __syncthreads();
    const float mean = part[0];
    // `part` is reused below for the variance fold: every thread must have
    // read the mean before warp 0 overwrites part[0].
    __syncthreads();

    float v = 0.f;
    for (int k = 0; k < chunk; k += 128) {
        const int base = c0 + k + lane * 4;
        const float4 raw = *reinterpret_cast<const float4*>(row_in + base);
        const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float d = __bfloat162float(h[j]) - mean;
            v += d * d;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (lane == 0) part[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < nwarps) ? part[lane] : 0.f;
        for (int off = nwarps >> 1; off > 0; off >>= 1)
            t += __shfl_xor_sync(0xffffffffu, t, off);
        if (lane == 0) part[0] = rsqrtf(t / (float)cols + eps);
    }
    __syncthreads();
    const float inv_std = part[0];

    // normalize through bf16, per-16-block amax inside a 4-lane group
    for (int k = 0; k < chunk; k += 128) {
        const int base = c0 + k + lane * 4;
        float amax = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = base + j;
            const float xv = __bfloat162float(row_in[i]);
            const float wv = __bfloat162float(weight[i]);
            const float bv = __bfloat162float(bias[i]);
            const __nv_bfloat16 nb =
                __float2bfloat16((xv - mean) * inv_std * wv + bv);
            normed[i] = nb;
            amax = fmaxf(amax, fabsf(__bfloat162float(nb)));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        const uint8_t ue = float_to_ue4m3_ceil(amax / 6.0f);
        const float scale = (ue4m3_to_float(ue) > 0.f) ? ue4m3_to_float(ue) : 0.f;
        const int blk = (base >> 4);
        if ((lane & 3) == 0) {
            const int cb = blk / 4, ci = blk % 4;
            const int rb = row / 128, ri = row % 128;
            sf_swz[(rb * n_col_blocks + cb) * 512 + (ri % 32) * 16
                   + (ri / 32) * 4 + ci] = ue;
        }
        // pack this lane's 4 values with the group's scale
        const float inv = (scale > 0.f) ? (1.f / scale) : 0.f;
        const uint32_t two =
            (uint32_t)float2_to_fp4_e2m1x2_exact(__bfloat162float(normed[base + 0]) * inv,
                                                 __bfloat162float(normed[base + 1]) * inv) |
            ((uint32_t)float2_to_fp4_e2m1x2_exact(__bfloat162float(normed[base + 2]) * inv,
                                                  __bfloat162float(normed[base + 3]) * inv) << 8);
        *reinterpret_cast<uint16_t*>(row_fp4 + (base >> 1)) = (uint16_t)two;
    }
}

// ── v3: warp-per-row, register-cached ────────────────────────────────
// One warp per row, EPL = cols/32 contiguous elements per lane: the row is
// read once into registers, the mean/variance reductions are warp shuffles
// (no block barrier and no second pass over the row), and each lane owns
// whole 16-element quant blocks. The reduction tree differs from v2 in the
// last ulp (same trade v2 made against v1). Same scale/pack math as v2.
//
// RES: the row is first rebuilt as residual = residual + x_add + add_bias
// (fp32 sum in that order, one bf16 rounding -- the same math as the
// standalone residual_add_bias_bf16 kernel), written back, and normalized
// from those bf16 values, so the fused form is bit-identical to
// [residual_add_bias_bf16 -> layer_norm_to_nvfp4_swizzled_bf16].
// MERGE > 1: the operand is consumed as the spatially merged [rows/MERGE,
// MERGE*cols] matrix (same row-major bytes); only the block-scale swizzle
// coordinates change.
template <int EPL, bool RES = false, int MERGE = 1, bool Exact = false>
__global__ void layer_norm_to_nvfp4_swizzled_bf16_v3_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias,
    uint8_t* __restrict__ packed,
    uint8_t* __restrict__ sf_swz,
    int cols, int n_col_blocks, float eps, int rows,
    const __nv_bfloat16* __restrict__ x_add = nullptr,
    const __nv_bfloat16* __restrict__ add_bias = nullptr,
    __nv_bfloat16* res_out = nullptr)
{
    flash_rt::pdl::pdl_trigger();
    flash_rt::pdl::pdl_wait();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= rows) return;
    const int base0 = lane * EPL;
    const __nv_bfloat16* row_in = x + (size_t)row * cols;
    const __nv_bfloat16* wrow = weight + base0;
    const __nv_bfloat16* brow = bias + base0;
    uint8_t* row_fp4 = packed + (size_t)row * cols / 2;
    const int mrow = row / MERGE;
    const int rb = mrow >> 7, ri = mrow & 127;
    const int blk_off = (row % MERGE) * (cols >> 4);

    uint4 raw[EPL / 8];
#pragma unroll
    for (int k = 0; k < EPL / 8; ++k)
        raw[k] = reinterpret_cast<const uint4*>(row_in + base0)[k];
    if constexpr (RES) {
        const __nv_bfloat16* add_row = x_add + (size_t)row * cols + base0;
#pragma unroll
        for (int k = 0; k < EPL / 8; ++k) {
            const uint4 ar = reinterpret_cast<const uint4*>(add_row)[k];
            const uint4 br = reinterpret_cast<const uint4*>(add_bias + base0)[k];
            __nv_bfloat16* r = reinterpret_cast<__nv_bfloat16*>(&raw[k]);
            const __nv_bfloat16* a = reinterpret_cast<const __nv_bfloat16*>(&ar);
            const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&br);
#pragma unroll
            for (int j = 0; j < 8; ++j)
                r[j] = __float2bfloat16(__bfloat162float(r[j]) + __bfloat162float(a[j])
                                        + __bfloat162float(b[j]));
            reinterpret_cast<uint4*>(res_out + (size_t)row * cols + base0)[k] = raw[k];
        }
    }
    const __nv_bfloat16* v = reinterpret_cast<const __nv_bfloat16*>(raw);

    float s = 0.f;
#pragma unroll
    for (int i = 0; i < EPL; ++i) s += __bfloat162float(v[i]);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
    const float mean = s / (float)cols;

    float vr = 0.f;
#pragma unroll
    for (int i = 0; i < EPL; ++i) {
        const float d = __bfloat162float(v[i]) - mean;
        vr += d * d;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) vr += __shfl_xor_sync(0xffffffffu, vr, off);
    const float inv_std = rsqrtf(vr / (float)cols + eps);

#pragma unroll
    for (int b = 0; b < EPL / 16; ++b) {
        uint4 wr0 = reinterpret_cast<const uint4*>(wrow + b * 16)[0];
        uint4 wr1 = reinterpret_cast<const uint4*>(wrow + b * 16)[1];
        uint4 br0 = reinterpret_cast<const uint4*>(brow + b * 16)[0];
        uint4 br1 = reinterpret_cast<const uint4*>(brow + b * 16)[1];
        const __nv_bfloat16* w = reinterpret_cast<const __nv_bfloat16*>(&wr0);
        const __nv_bfloat16* w2 = reinterpret_cast<const __nv_bfloat16*>(&wr1);
        const __nv_bfloat16* bi = reinterpret_cast<const __nv_bfloat16*>(&br0);
        const __nv_bfloat16* bi2 = reinterpret_cast<const __nv_bfloat16*>(&br1);
        float vals[16];
        float amax = 0.f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float wv = (j < 8) ? __bfloat162float(w[j])
                                     : __bfloat162float(w2[j - 8]);
            const float bv = (j < 8) ? __bfloat162float(bi[j])
                                     : __bfloat162float(bi2[j - 8]);
            const __nv_bfloat16 nb = __float2bfloat16(
                (__bfloat162float(v[b * 16 + j]) - mean) * inv_std * wv + bv);
            vals[j] = __bfloat162float(nb);
            amax = fmaxf(amax, fabsf(vals[j]));
        }
        const uint8_t ue = float_to_ue4m3_ceil(amax / 6.0f);
        const float fscale = ue4m3_to_float(ue);
        const float inv = (fscale > 0.f) ? (1.f / fscale) : 0.f;
        uint8_t pk[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if constexpr (Exact) {
                pk[j] = float2_to_fp4_e2m1x2_exact(
                    vals[2 * j] * inv, vals[2 * j + 1] * inv);
            } else {
                uint8_t lo = float_to_fp4_e2m1_branchless(vals[2 * j] * inv);
                uint8_t hi = float_to_fp4_e2m1_branchless(vals[2 * j + 1] * inv);
                pk[j] = (hi << 4) | (lo & 0x0F);
            }
        }
        *reinterpret_cast<uint2*>(row_fp4 + (base0 + b * 16) / 2) =
            *reinterpret_cast<const uint2*>(pk);
        const int blk = blk_off + ((base0 + b * 16) >> 4);
        const int cb = blk / 4, ci = blk % 4;
        sf_swz[(rb * n_col_blocks * MERGE + cb) * 512 + (ri % 32) * 16
               + (ri / 32) * 4 + ci] = ue;
    }
}

int residual_add_bias_layer_norm_to_nvfp4_swizzled_bf16(
    __nv_bfloat16* residual,
    const __nv_bfloat16* x_add,
    const __nv_bfloat16* add_bias,
    const __nv_bfloat16* weight,
    const __nv_bfloat16* bias,
    uint8_t* packed,
    uint8_t* sf_swz,
    int rows, int cols, float eps,
    cudaStream_t stream, int merge)
{
    // the register-cached v3 body is instantiated for the 1024-wide tower rows
    if (cols != 1024 || rows <= 0 || (merge != 1 && merge != 4) || rows % merge)
        return static_cast<int>(cudaErrorInvalidValue);
    const int n_col_blocks = (cols / 16 + 3) / 4;
    const int warps = 8;
    const bool exact = flash_rt::kernels::fast_producers();
    auto kern = merge == 4
        ? (exact ? layer_norm_to_nvfp4_swizzled_bf16_v3_kernel<32, true, 4, true>
                 : layer_norm_to_nvfp4_swizzled_bf16_v3_kernel<32, true, 4, false>)
        : (exact ? layer_norm_to_nvfp4_swizzled_bf16_v3_kernel<32, true, 1, true>
                 : layer_norm_to_nvfp4_swizzled_bf16_v3_kernel<32, true, 1, false>);
    return static_cast<int>(flash_rt::pdl::launch(
        kern, dim3((rows + warps - 1) / warps),
        dim3(warps * 32), 0, stream, flash_rt::pdl::enabled(),
        static_cast<const __nv_bfloat16*>(residual), weight, bias, packed, sf_swz, cols,
        n_col_blocks, eps, rows, x_add, add_bias, residual));
}

void layer_norm_to_nvfp4_swizzled_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    const __nv_bfloat16* bias,
    uint8_t* packed,
    uint8_t* sf_swz,
    int rows, int cols, float eps,
    cudaStream_t stream)
{
    int num_blocks = (cols + 15) / 16;
    int n_col_blocks = (num_blocks + 3) / 4;
    int threads = 256;
    const int nwarps = threads / 32;
    static const int v3_env = [] {
        const char* e = std::getenv("FLASHRT_LN_QUANT_V3");
        return e ? std::atoi(e) : -1;
    }();
    const bool use_v3 = v3_env >= 0 ? v3_env != 0
                                    : flash_rt::kernels::fast_producers();
    // Measured at the production shapes: 1024 cols 7.19 -> 5.36 us; 2048 cols
    // regresses (7.06 -> 8.91 us, register pressure), so v3 takes only the
    // tower width and the wider rows keep the v2 chain.
    if (use_v3 && cols == 1024) {
        const int warps = 8;
        const int grid = (rows + warps - 1) / warps;
        if (use_v3) {
            flash_rt::pdl::launch(
                layer_norm_to_nvfp4_swizzled_bf16_v3_kernel<32, false, 1, true>,
                dim3(grid), dim3(warps * 32), 0, stream,
                flash_rt::pdl::enabled(), x, weight, bias, packed, sf_swz,
                cols, n_col_blocks, eps, rows,
                static_cast<const __nv_bfloat16*>(nullptr),
                static_cast<const __nv_bfloat16*>(nullptr),
                static_cast<__nv_bfloat16*>(nullptr));
        } else {
            flash_rt::pdl::launch(
                layer_norm_to_nvfp4_swizzled_bf16_v3_kernel<32, false, 1, false>,
                dim3(grid), dim3(warps * 32), 0, stream,
                flash_rt::pdl::enabled(), x, weight, bias, packed, sf_swz,
                cols, n_col_blocks, eps, rows,
                static_cast<const __nv_bfloat16*>(nullptr),
                static_cast<const __nv_bfloat16*>(nullptr),
                static_cast<__nv_bfloat16*>(nullptr));
        }
        return;
    }
    if (cols % (128 * nwarps) == 0) {
        // v2: warp-per-128-column chunks, three barriers, no atomics.
        size_t smem_v2 = (nwarps + num_blocks) * sizeof(float)
                         + cols * sizeof(__nv_bfloat16);
        layer_norm_to_nvfp4_swizzled_bf16_v2_kernel<<<rows, threads, smem_v2, stream>>>(
            x, weight, bias, packed, sf_swz, cols, num_blocks, n_col_blocks, eps);
        return;
    }
    size_t smem_size = 32 * sizeof(float)
                       + num_blocks * sizeof(float)
                       + cols * sizeof(__nv_bfloat16);
    layer_norm_to_nvfp4_swizzled_bf16_kernel<<<rows, threads, smem_size, stream>>>(
        x, weight, bias, packed, sf_swz, cols, num_blocks, n_col_blocks, eps);
}

// ================================================================
// FUSED: residual_add(h_in, attn_proj) -> h_post (bf16 written to
// global) -> rms_norm(h_post, weight) -> nvfp4 packed + swizzled SF.
// Replaces the (torch.add + rms_norm + quantize_bf16_to_nvfp4_swizzled)
// 3-launch sequence at every per-layer post-attn transition.
// Layout mirrors rms_norm_to_nvfp4_swizzled_bf16_kernel (same smem
// arrangement; same swizzle math).
// ================================================================
__global__ void residual_add_rms_norm_to_nvfp4_swizzled_bf16_kernel(
    const __nv_bfloat16* __restrict__ h_in,
    const __nv_bfloat16* __restrict__ attn_proj,
    __nv_bfloat16* __restrict__ h_post,
    const __nv_bfloat16* __restrict__ rms_weight,    // (D,) precomputed (1+w)
    uint8_t* __restrict__ packed,                    // (rows, cols/2)
    uint8_t* __restrict__ sf_swz,
    int cols, int num_blocks, int n_col_blocks,
    float eps)
{
    const int row = blockIdx.x;
    const __nv_bfloat16* row_h_in = h_in + (size_t)row * cols;
    const __nv_bfloat16* row_attn = attn_proj + (size_t)row * cols;
    __nv_bfloat16* row_h_post = h_post + (size_t)row * cols;
    uint8_t* row_fp4 = packed + (size_t)row * cols / 2;

    // smem: same layout as rms_norm_to_nvfp4_swizzled_bf16_kernel
    extern __shared__ float smem_dyn[];
    float* warp_red = smem_dyn;
    float* sf_smem = smem_dyn + 32;
    __nv_bfloat16* normed = reinterpret_cast<__nv_bfloat16*>(
        sf_smem + num_blocks);

    // ── Phase 1: residual sum + ssq, write h_post bf16 + accumulate ssq ──
    float local_ssq = 0.f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float a = __bfloat162float(row_h_in[i]);
        float b = __bfloat162float(row_attn[i]);
        float r_fp32 = a + b;
        // Write h_post in bf16 (downstream MLP residual reads this; the
        // round here matches the unfused torch.add bf16 output exactly).
        __nv_bfloat16 r_bf = __float2bfloat16(r_fp32);
        row_h_post[i] = r_bf;
        // ssq computed over bf16-rounded value (matches unfused path
        // where rms_norm reads bf16-rounded residual from global).
        float r_bf_fp32 = __bfloat162float(r_bf);
        local_ssq += r_bf_fp32 * r_bf_fp32;
    }
    float ssq = block_reduce_sum(local_ssq, warp_red);
    const float rms = rsqrtf(ssq / cols + eps);

    // ── Phase 2: produce normed (bf16) into smem + per-block amax ──
    for (int b = threadIdx.x; b < num_blocks; b += blockDim.x)
        sf_smem[b] = 0.f;
    __syncthreads();

    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        // Re-read the bf16 residual we just wrote (avoids holding fp32
        // sum in regs across the block-reduction).
        float xv = __bfloat162float(row_h_post[i]);
        float wv = __bfloat162float(rms_weight[i]);
        float n_fp32 = xv * rms * wv;
        __nv_bfloat16 nb = __float2bfloat16(n_fp32);
        normed[i] = nb;
        float n_bf16 = __bfloat162float(nb);
        int blk = i >> 4;
        atomicMax((int*)&sf_smem[blk], __float_as_int(fabsf(n_bf16)));
    }
    __syncthreads();

    // ── Phase 3: per-block UE4M3 SF + swizzled write ──
    int rb = row / 128;
    int ri = row % 128;
    for (int b = threadIdx.x; b < num_blocks; b += blockDim.x) {
        float amax = __int_as_float(*(int*)&sf_smem[b]);
        float scale = amax / 6.0f;
        uint8_t ue_scale = float_to_ue4m3_ceil(scale);

        int cb = b / 4;
        int ci = b % 4;
        int out_idx = (rb * n_col_blocks + cb) * 512
                      + (ri % 32) * 16 + (ri / 32) * 4 + ci;
        sf_swz[out_idx] = ue_scale;
        sf_smem[b] = ue4m3_to_float(ue_scale);
    }
    __syncthreads();

    // ── Phase 4: pack normed → FP4 e2m1 (2 per byte) ──
    int half_cols = cols >> 1;
    for (int p = threadIdx.x; p < half_cols; p += blockDim.x) {
        int i = p * 2;
        int blk = i >> 4;
        float scale = sf_smem[blk];
        float inv_scale = (scale > 0.f) ? (1.f / scale) : 0.f;

        float v0 = __bfloat162float(normed[i]) * inv_scale;
        float v1 = __bfloat162float(normed[i + 1]) * inv_scale;
        uint8_t lo = float_to_fp4_e2m1(v0);
        uint8_t hi = float_to_fp4_e2m1(v1);
        row_fp4[p] = (hi << 4) | (lo & 0x0F);
    }
}

void residual_add_rms_norm_to_nvfp4_swizzled_bf16(
    const __nv_bfloat16* h_in,
    const __nv_bfloat16* attn_proj,
    __nv_bfloat16* h_post,
    const __nv_bfloat16* rms_weight,
    uint8_t* packed, uint8_t* sf_swz,
    int rows, int cols, float eps,
    cudaStream_t stream)
{
    int num_blocks = (cols + 15) / 16;
    int n_col_blocks = (num_blocks + 3) / 4;
    int threads = 256;
    size_t smem_size = 32 * sizeof(float)
                       + num_blocks * sizeof(float)
                       + cols * sizeof(__nv_bfloat16);
    residual_add_rms_norm_to_nvfp4_swizzled_bf16_kernel
        <<<rows, threads, smem_size, stream>>>(
            h_in, attn_proj, h_post, rms_weight,
            packed, sf_swz, cols, num_blocks, n_col_blocks, eps);
}

// ── v2: same math, but (1) prefetches h_in+attn into registers (loads pipeline
// = one latency, not one-per-grid-stride-iter — the 1.67x lever), reusing them so
// phase 2 doesn't re-read; (2) fuses amax→SF→pack into one atomic-free, sync-free
// per-block pass; (3) branchless e2m1. Bit-identical to v1. MAXNPER=16 covers
// cols<=4096 (the prefill boundary norm); wrapper falls back to v1 otherwise. ──
__global__ void residual_add_rms_norm_to_nvfp4_swizzled_bf16_v2_kernel(
    const __nv_bfloat16* __restrict__ h_in,
    const __nv_bfloat16* __restrict__ attn_proj,
    __nv_bfloat16* __restrict__ h_post,
    const __nv_bfloat16* __restrict__ rms_weight,
    uint8_t* __restrict__ packed,
    uint8_t* __restrict__ sf_swz,
    int cols, int num_blocks, int n_col_blocks,
    float eps)
{
    const int row = blockIdx.x;
    const __nv_bfloat16* row_h_in = h_in + (size_t)row * cols;
    const __nv_bfloat16* row_attn = attn_proj + (size_t)row * cols;
    __nv_bfloat16* row_h_post = h_post + (size_t)row * cols;
    uint8_t* row_fp4 = packed + (size_t)row * cols / 2;

    extern __shared__ float smem_dyn[];
    float* warp_red = smem_dyn;
    float* sf_smem = smem_dyn + 32;
    __nv_bfloat16* normed = reinterpret_cast<__nv_bfloat16*>(sf_smem + num_blocks);

    // ── Phase 1: prefetch h_in+attn → regs, r=bf16(h_in+attn), write h_post, ssq ──
    constexpr int MAXNPER = 16;
    float rbf[MAXNPER];   // the bf16-rounded residual, kept for phase 2
    #pragma unroll
    for (int k = 0; k < MAXNPER; ++k) {
        int i = threadIdx.x + k * blockDim.x;
        if (i < cols) {
            float a = __bfloat162float(row_h_in[i]);
            float b = __bfloat162float(row_attn[i]);
            __nv_bfloat16 r_bf = __float2bfloat16(a + b);
            row_h_post[i] = r_bf;
            rbf[k] = __bfloat162float(r_bf);
        } else {
            rbf[k] = 0.f;
        }
    }
    float local_ssq = 0.f;
    #pragma unroll
    for (int k = 0; k < MAXNPER; ++k)
        local_ssq += rbf[k] * rbf[k];
    float ssq = block_reduce_sum(local_ssq, warp_red);
    const float rms = rsqrtf(ssq / cols + eps);

    // ── Phase 2: normalize from cached regs → normed smem (no re-read) ──
    #pragma unroll
    for (int k = 0; k < MAXNPER; ++k) {
        int i = threadIdx.x + k * blockDim.x;
        if (i < cols) {
            float wv = __bfloat162float(rms_weight[i]);
            normed[i] = __float2bfloat16(rbf[k] * rms * wv);
        }
    }
    __syncthreads();

    // ── Phase 3 (FUSED amax → SF → pack, atomic-free, sync-free) ──
    const int rb = row / 128;
    const int ri = row % 128;
    for (int b = threadIdx.x; b < num_blocks; b += blockDim.x) {
        const int base = b << 4;
        float vals[16];
        float amax = 0.f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            vals[j] = __bfloat162float(normed[base + j]);
            amax = fmaxf(amax, fabsf(vals[j]));
        }
        uint8_t ue_scale = float_to_ue4m3_ceil(amax / 6.0f);
        int cb = b / 4, ci = b % 4;
        int out_idx = (rb * n_col_blocks + cb) * 512
                      + (ri % 32) * 16 + (ri / 32) * 4 + ci;
        sf_swz[out_idx] = ue_scale;
        float fscale = ue4m3_to_float(ue_scale);
        float inv_scale = (fscale > 0.f) ? (1.f / fscale) : 0.f;
        uint8_t* blk_fp4 = row_fp4 + base / 2;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint8_t lo = float_to_fp4_e2m1_branchless(vals[2 * j]     * inv_scale);
            uint8_t hi = float_to_fp4_e2m1_branchless(vals[2 * j + 1] * inv_scale);
            blk_fp4[j] = (hi << 4) | (lo & 0x0F);
        }
    }
}

void residual_add_rms_norm_to_nvfp4_swizzled_bf16_v2(
    const __nv_bfloat16* h_in, const __nv_bfloat16* attn_proj,
    __nv_bfloat16* h_post, const __nv_bfloat16* rms_weight,
    uint8_t* packed, uint8_t* sf_swz,
    int rows, int cols, float eps,
    cudaStream_t stream)
{
    int num_blocks = (cols + 15) / 16;
    int n_col_blocks = (num_blocks + 3) / 4;
    int threads = 256;
    if (cols > 16 * threads) {  // prefetch covers cols<=16*threads; else fall back
        residual_add_rms_norm_to_nvfp4_swizzled_bf16(
            h_in, attn_proj, h_post, rms_weight, packed, sf_swz, rows, cols, eps, stream);
        return;
    }
    size_t smem_size = 32 * sizeof(float)
                       + num_blocks * sizeof(float)
                       + cols * sizeof(__nv_bfloat16);
    residual_add_rms_norm_to_nvfp4_swizzled_bf16_v2_kernel
        <<<rows, threads, smem_size, stream>>>(
            h_in, attn_proj, h_post, rms_weight,
            packed, sf_swz, cols, num_blocks, n_col_blocks, eps);
}

// ── v3: v1's memory structure (register-cached residual → no h_post global
// re-read; nothing else changes) but with a *dynamic* per-thread element count
// (eliminates v2's fixed MAXNPER=16 over-unroll, which is wasteful for the
// small cols=1024 denoise producer).  amax/pack phases are byte-for-byte the
// v1 phases, so v3 is bit-identical to v1 (verified).  `threads` is a runtime
// knob so the per-row parallelism can be tuned; falls back to v1 when the
// per-thread count would exceed MAXNPER. ──
__global__ void residual_add_rms_norm_to_nvfp4_swizzled_bf16_v3_kernel(
    const __nv_bfloat16* __restrict__ h_in,
    const __nv_bfloat16* __restrict__ attn_proj,
    __nv_bfloat16* __restrict__ h_post,
    const __nv_bfloat16* __restrict__ rms_weight,
    uint8_t* __restrict__ packed,
    uint8_t* __restrict__ sf_swz,
    int cols, int num_blocks, int n_col_blocks,
    float eps)
{
    const int row = blockIdx.x;
    const __nv_bfloat16* row_h_in = h_in + (size_t)row * cols;
    const __nv_bfloat16* row_attn = attn_proj + (size_t)row * cols;
    __nv_bfloat16* row_h_post = h_post + (size_t)row * cols;
    uint8_t* row_fp4 = packed + (size_t)row * cols / 2;

    extern __shared__ float smem_dyn[];
    float* warp_red = smem_dyn;
    float* sf_smem = smem_dyn + 32;
    __nv_bfloat16* normed = reinterpret_cast<__nv_bfloat16*>(
        sf_smem + num_blocks);

    constexpr int MAXNPER = 16;
    float rbf[MAXNPER];
    const int nper = (cols + blockDim.x - 1) / blockDim.x;

    // ── Phase 1: residual sum + ssq, write h_post, cache rounding in regs ──
    float local_ssq = 0.f;
    for (int k = 0; k < nper; ++k) {
        int i = threadIdx.x + k * blockDim.x;
        if (i < cols) {
            float a = __bfloat162float(row_h_in[i]);
            float b = __bfloat162float(row_attn[i]);
            __nv_bfloat16 r_bf = __float2bfloat16(a + b);
            row_h_post[i] = r_bf;
            rbf[k] = __bfloat162float(r_bf);
        } else {
            rbf[k] = 0.f;
        }
        local_ssq += rbf[k] * rbf[k];
    }
    float ssq = block_reduce_sum(local_ssq, warp_red);
    const float rms = rsqrtf(ssq / cols + eps);

    // ── Phase 2: normalize from cached regs → smem + per-block amax ──
    for (int b = threadIdx.x; b < num_blocks; b += blockDim.x)
        sf_smem[b] = 0.f;
    __syncthreads();

    for (int k = 0; k < nper; ++k) {
        int i = threadIdx.x + k * blockDim.x;
        if (i < cols) {
            float wv = __bfloat162float(rms_weight[i]);
            __nv_bfloat16 nb = __float2bfloat16(rbf[k] * rms * wv);
            normed[i] = nb;
            int blk = i >> 4;
            atomicMax((int*)&sf_smem[blk], __float_as_int(fabsf(__bfloat162float(nb))));
        }
    }
    __syncthreads();

    // ── Phase 3: per-block UE4M3 SF + swizzled write ──
    int rb = row / 128;
    int ri = row % 128;
    for (int b = threadIdx.x; b < num_blocks; b += blockDim.x) {
        float amax = __int_as_float(*(int*)&sf_smem[b]);
        float scale = amax / 6.0f;
        uint8_t ue_scale = float_to_ue4m3_ceil(scale);

        int cb = b / 4;
        int ci = b % 4;
        int out_idx = (rb * n_col_blocks + cb) * 512
                      + (ri % 32) * 16 + (ri / 32) * 4 + ci;
        sf_swz[out_idx] = ue_scale;
        sf_smem[b] = ue4m3_to_float(ue_scale);
    }
    __syncthreads();

    // ── Phase 4: pack normed → FP4 e2m1 (2 per byte) ──
    int half_cols = cols >> 1;
    for (int p = threadIdx.x; p < half_cols; p += blockDim.x) {
        int i = p * 2;
        int blk = i >> 4;
        float scale = sf_smem[blk];
        float inv_scale = (scale > 0.f) ? (1.f / scale) : 0.f;

        float v0 = __bfloat162float(normed[i]) * inv_scale;
        float v1 = __bfloat162float(normed[i + 1]) * inv_scale;
        uint8_t lo = float_to_fp4_e2m1(v0);
        uint8_t hi = float_to_fp4_e2m1(v1);
        row_fp4[p] = (hi << 4) | (lo & 0x0F);
    }
}

void residual_add_rms_norm_to_nvfp4_swizzled_bf16_v3(
    const __nv_bfloat16* h_in, const __nv_bfloat16* attn_proj,
    __nv_bfloat16* h_post, const __nv_bfloat16* rms_weight,
    uint8_t* packed, uint8_t* sf_swz,
    int rows, int cols, float eps, int threads,
    cudaStream_t stream)
{
    int num_blocks = (cols + 15) / 16;
    int n_col_blocks = (num_blocks + 3) / 4;
    if (threads < 128) threads = 128;
    if (threads > 1024) threads = 1024;
    if ((cols + threads - 1) / threads > 16) {
        residual_add_rms_norm_to_nvfp4_swizzled_bf16(
            h_in, attn_proj, h_post, rms_weight, packed, sf_swz,
            rows, cols, eps, stream);
        return;
    }
    size_t smem_size = 32 * sizeof(float)
                       + num_blocks * sizeof(float)
                       + cols * sizeof(__nv_bfloat16);
    residual_add_rms_norm_to_nvfp4_swizzled_bf16_v3_kernel
        <<<rows, threads, smem_size, stream>>>(
            h_in, attn_proj, h_post, rms_weight,
            packed, sf_swz, cols, num_blocks, n_col_blocks, eps);
}

// ================================================================
//  MX-FP8 Quantization with per-32-block UE8M0 scale factors
//  For CUTLASS block-scaled W4A8 GEMM on Blackwell (sm_120)
// ================================================================

__global__ void quantize_bf16_to_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ input,
    __nv_fp8_e4m3* __restrict__ fp8_data,
    uint8_t* __restrict__ sf_data,
    int rows, int cols,
    int n_k_blocks,
    int n_m_atoms,
    int n_k_atoms)
{
    int row = blockIdx.x;
    if (row >= rows) return;

    const __nv_bfloat16* row_in = input + (size_t)row * cols;
    __nv_fp8_e4m3* row_fp8 = fp8_data + (size_t)row * cols;

    int m_atom = row / 128;
    int m_local = row % 128;

    extern __shared__ float shared[];

    // Pass 1: compute per-32-block absmax
    for (int kb = threadIdx.x; kb < n_k_blocks; kb += blockDim.x) {
        int base = kb * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32 && (base + j) < cols; j++) {
            float v = fabsf(__bfloat162float(row_in[base + j]));
            amax = fmaxf(amax, v);
        }
        shared[kb] = amax;
    }
    __syncthreads();

    // Pass 2: quantize to FP8 and write scale factors
    for (int kb = threadIdx.x; kb < n_k_blocks; kb += blockDim.x) {
        float amax = shared[kb];
        float scale = amax / 448.0f;
        if (scale < 1e-12f) scale = 1e-12f;

        uint8_t ue8m0_scale = float_to_ue8m0_ceil(scale);

        int k_atom = kb / 4;
        int k_local = kb % 4;
        int sf_atom_offset = (m_atom * n_k_atoms + k_atom) * 512;
        int m_in_32 = m_local % 32;
        int m_group = m_local / 32;
        int sf_idx = sf_atom_offset + m_in_32 * 16 + m_group * 4 + k_local;
        sf_data[sf_idx] = ue8m0_scale;

        float actual_scale = ue8m0_to_float(ue8m0_scale);
        float actual_inv_scale = (actual_scale > 0.0f) ? (1.0f / actual_scale) : 0.0f;

        int base = kb * 32;
        for (int j = 0; j < 32 && (base + j) < cols; j++) {
            float v = __bfloat162float(row_in[base + j]) * actual_inv_scale;
            v = fmaxf(-448.0f, fminf(448.0f, v));
            row_fp8[base + j] = __nv_fp8_e4m3(v);
        }
    }
}

void quantize_bf16_to_mxfp8(const __nv_bfloat16* input, __nv_fp8_e4m3* fp8_data,
                              uint8_t* scale_factors, int rows, int cols,
                              cudaStream_t stream) {
    int n_k_blocks = (cols + 31) / 32;
    int n_m_atoms = (rows + 127) / 128;
    int n_k_atoms = (n_k_blocks + 3) / 4;

    int sf_total = n_m_atoms * n_k_atoms * 512;
    cudaMemsetAsync(scale_factors, 0, sf_total, stream);

    int threads = 256;
    int smem_size = n_k_blocks * sizeof(float);
    quantize_bf16_to_mxfp8_kernel<<<rows, threads, smem_size, stream>>>(
        input, fp8_data, scale_factors, rows, cols, n_k_blocks, n_m_atoms, n_k_atoms);
}

int get_mxfp8_sf_size(int rows, int cols) {
    int n_k_blocks = (cols + 31) / 32;
    int n_m_atoms = (rows + 127) / 128;
    int n_k_atoms = (n_k_blocks + 3) / 4;
    return n_m_atoms * n_k_atoms * 512;
}

// ================================================================
//  MX-FP4 Quantization for CUTLASS W4A8 weight
// ================================================================

__global__ void quantize_bf16_to_mxfp4_cutlass_kernel(
    const __nv_bfloat16* __restrict__ input,
    uint8_t* __restrict__ fp4_data,
    uint8_t* __restrict__ sf_data,
    int N, int K,
    int n_k_blocks,
    int n_n_atoms,
    int n_k_atoms)
{
    int row = blockIdx.x;
    if (row >= N) return;

    const __nv_bfloat16* row_in = input + (size_t)row * K;
    uint8_t* row_fp4 = fp4_data + (size_t)row * K / 2;

    int n_atom = row / 128;
    int n_local = row % 128;

    extern __shared__ float shared[];

    // Pass 1: compute per-16-block absmax
    for (int kb = threadIdx.x; kb < n_k_blocks; kb += blockDim.x) {
        int base = kb * 16;
        float amax = 0.0f;
        for (int j = 0; j < 16 && (base + j) < K; j++) {
            float v = fabsf(__bfloat162float(row_in[base + j]));
            amax = fmaxf(amax, v);
        }
        shared[kb] = amax;
    }
    __syncthreads();

    // Pass 2: quantize and write scale factors
    for (int kb = threadIdx.x; kb < n_k_blocks; kb += blockDim.x) {
        float amax = shared[kb];
        float scale = amax / 6.0f;
        if (scale < 1e-12f) scale = 1e-12f;
        float inv_scale = 1.0f / scale;

        uint8_t ue8m0_scale = float_to_ue8m0_ceil(scale);

        int k_atom = kb / 4;
        int k_local = kb % 4;
        int sf_atom_offset = (n_atom * n_k_atoms + k_atom) * 512;
        int n_in_32 = n_local % 32;
        int n_group = n_local / 32;
        int sf_idx = sf_atom_offset + n_in_32 * 16 + n_group * 4 + k_local;
        sf_data[sf_idx] = ue8m0_scale;

        float actual_scale = ue8m0_to_float(ue8m0_scale);
        float actual_inv_scale = (actual_scale > 0.0f) ? (1.0f / actual_scale) : 0.0f;

        int base = kb * 16;
        for (int j = 0; j < 16; j += 2) {
            int idx = base + j;
            if (idx + 1 >= K) break;
            float v0 = (idx < K) ? __bfloat162float(row_in[idx]) * actual_inv_scale : 0.0f;
            float v1 = (idx + 1 < K) ? __bfloat162float(row_in[idx + 1]) * actual_inv_scale : 0.0f;
            uint8_t fp4_lo = float_to_fp4_e2m1(v0);
            uint8_t fp4_hi = float_to_fp4_e2m1(v1);
            row_fp4[(idx) / 2] = (fp4_hi << 4) | (fp4_lo & 0x0F);
        }
    }
}

void quantize_bf16_to_mxfp4_cutlass(const __nv_bfloat16* input, uint8_t* fp4_data,
                                      uint8_t* scale_factors, int N, int K,
                                      cudaStream_t stream) {
    int n_k_blocks = (K + 15) / 16;
    int n_n_atoms = (N + 127) / 128;
    int n_k_atoms = (n_k_blocks + 3) / 4;

    int sf_total = n_n_atoms * n_k_atoms * 512;
    cudaMemsetAsync(scale_factors, 0, sf_total, stream);

    int threads = 256;
    int smem_size = n_k_blocks * sizeof(float);
    quantize_bf16_to_mxfp4_cutlass_kernel<<<N, threads, smem_size, stream>>>(
        input, fp4_data, scale_factors, N, K, n_k_blocks, n_n_atoms, n_k_atoms);
}

int get_mxfp4_sf_size(int N, int K) {
    int n_k_blocks = (K + 15) / 16;
    int n_n_atoms = (N + 127) / 128;
    int n_k_atoms = (n_k_blocks + 3) / 4;
    return n_n_atoms * n_k_atoms * 512;
}
#endif  // ENABLE_NVFP4


// ---- Public INT8 quantization helpers restored for API compatibility ----
__global__ void compute_scale_int8_kernel(const float* d_absmax, float* d_scale) {
    float amax = *d_absmax;
    float scale = amax / 127.0f;
    if (scale < 1e-12f) scale = 1e-12f;
    *d_scale = scale;
}

template<typename T>
__global__ void quantize_int8_kernel_generic(
    const T* __restrict__ input,
    int8_t* __restrict__ output,
    const float* __restrict__ scale,
    int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float inv_s = 1.0f / fmaxf(*scale, 1e-12f);
    float v = to_f32(input[idx]) * inv_s;
    int q = __float2int_rn(v);
    q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
    output[idx] = static_cast<int8_t>(q);
}

FVK_KERNEL_INSTANTIATE(__global__ void quantize_int8_kernel_generic<__nv_bfloat16>(
    const __nv_bfloat16*, int8_t*, const float*, int))

void quantize_int8_device(const __nv_bfloat16* input, int8_t* output,
                          float* d_scale, int n, cudaStream_t stream) {
    cudaMemsetAsync(d_scale, 0, sizeof(float), stream);

    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    if (blocks > 1024) blocks = 1024;
    absmax_kernel<__nv_bfloat16><<<blocks, threads, threads * sizeof(float), stream>>>(
        input, d_scale, n);

    compute_scale_int8_kernel<<<1, 1, 0, stream>>>(d_scale, d_scale);
    blocks = (n + threads - 1) / threads;
    quantize_int8_kernel_generic<__nv_bfloat16><<<blocks, threads, 0, stream>>>(
        input, output, d_scale, n);
}

// ── Static INT8 quantization (pre-calibrated scale, no amax reduction) ──
//
// Drop-in replacement for quantize_int8_device when d_scale has already
// been calibrated offline. Skips the 2-kernel amax+scale pass and runs
// only the element-wise quantize kernel → 1 launch vs 3.
// CUDA Graph compatible (all ops are pure device-side).
void quantize_int8_static(const __nv_bfloat16* input, int8_t* output,
                           const float* d_scale, int n, cudaStream_t stream) {
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    if (blocks > 65535) blocks = 65535;
    quantize_int8_kernel_generic<__nv_bfloat16><<<blocks, threads, 0, stream>>>(
        input, output, d_scale, n);
}

__global__ void quantize_int8_rowwise_kernel(
    const __nv_bfloat16* __restrict__ input,
    int8_t* __restrict__ output,
    float* __restrict__ scales,
    int rows, int cols)
{
    int row = blockIdx.x;
    if (row >= rows) return;

    const __nv_bfloat16* in_row = input + static_cast<size_t>(row) * cols;
    int8_t* out_row = output + static_cast<size_t>(row) * cols;

    float tmax = 0.0f;
    for (int j = threadIdx.x; j < cols; j += blockDim.x) {
        tmax = fmaxf(tmax, fabsf(__bfloat162float(in_row[j])));
    }

    for (int off = 16; off > 0; off >>= 1) {
        tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffff, tmax, off));
    }

    __shared__ float warp_max[8];
    int wid = threadIdx.x >> 5;
    int lid = threadIdx.x & 31;
    if (lid == 0) {
        warp_max[wid] = tmax;
    }
    __syncthreads();

    if (wid == 0) {
        tmax = (lid < (blockDim.x >> 5)) ? warp_max[lid] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffff, tmax, off));
        }
    }

    __shared__ float scale_s;
    if (threadIdx.x == 0) {
        float s = fmaxf(tmax / 127.0f, 1e-10f);
        scales[row] = s;
        scale_s = s;
    }
    __syncthreads();

    float inv_s = 1.0f / scale_s;
    for (int j = threadIdx.x; j < cols; j += blockDim.x) {
        float v = __bfloat162float(in_row[j]) * inv_s;
        int q = __float2int_rn(v);
        q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
        out_row[j] = static_cast<int8_t>(q);
    }
}

void quantize_int8_rowwise(const __nv_bfloat16* input, int8_t* output,
                           float* d_scales, int rows, int cols,
                           cudaStream_t stream) {
    int threads = (cols < 256) ? cols : 256;
    threads = ((threads + 31) / 32) * 32;
    if (threads < 32) threads = 32;
    quantize_int8_rowwise_kernel<<<rows, threads, 0, stream>>>(
        input, output, d_scales, rows, cols);
}

// ── Static per-row INT8 quantization (pre-calibrated scales, single-pass) ──
//
// Drop-in replacement for quantize_int8_rowwise when the per-row scale
// buffer has been pre-filled at calibration time. Skips the per-row
// amax reduction (warp shuffle + cross-warp shared-memory merge) and
// the second pass over global memory; reads each input element once,
// quantizes against the pre-computed scale, writes once.
//
// Memory traffic per row: 1 BF16 read (cols * 2 B) + 1 INT8 write
// (cols * 1 B) = 3*cols B  vs the dynamic version's 5*cols B.
// Compute per row: 1 fmax (clamp), 1 mul, 1 cvt — no warp shuffles.
//
// Calibration must guarantee the per-row scales bound the per-call
// activation magnitude (max over calibration samples). The frontend
// can either:
//   (a) freeze the dynamic per-row scales from one calibration call
//       (works when row N's distribution is stable across calls — true
//       for prompt rows, approximately true for vision rows on stable
//       camera setups), or
//   (b) fill all rows with a single per-tensor max scalar (loses some
//       per-row precision but trivially safe).
__global__ void quantize_int8_rowwise_static_kernel(
        const __nv_bfloat16* __restrict__ input,
        int8_t*  __restrict__ output,
        const float* __restrict__ scales,   // (rows,) — one scalar per row
        int rows, int cols)
{
    int row = blockIdx.x;
    if (row >= rows) return;

    const __nv_bfloat16* in_row = input + static_cast<size_t>(row) * cols;
    int8_t* out_row = output + static_cast<size_t>(row) * cols;

    // Read scale once per block via __ldg (treated as constant during
    // this kernel call). The 1e-12f floor mirrors the dynamic kernel
    // and guards against degenerate calibration values.
    float inv_s = 1.0f / fmaxf(__ldg(&scales[row]), 1e-12f);

    for (int j = threadIdx.x; j < cols; j += blockDim.x) {
        float v = __bfloat162float(in_row[j]) * inv_s;
        int q = __float2int_rn(v);
        q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
        out_row[j] = static_cast<int8_t>(q);
    }
}

void quantize_int8_rowwise_static(const __nv_bfloat16* input, int8_t* output,
                                   const float* d_scales, int rows, int cols,
                                   cudaStream_t stream) {
    int threads = (cols < 256) ? cols : 256;
    threads = ((threads + 31) / 32) * 32;
    if (threads < 32) threads = 32;
    quantize_int8_rowwise_static_kernel<<<rows, threads, 0, stream>>>(
        input, output, d_scales, rows, cols);
}

__global__ void dequant_int32_to_bf16_kernel(
    const int32_t* __restrict__ input,
    __nv_bfloat16* __restrict__ output,
    const float* __restrict__ d_act_scale,
    const float* __restrict__ d_weight_scale,
    int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float scale = (*d_act_scale) * (*d_weight_scale);
    output[idx] = __float2bfloat16(static_cast<float>(input[idx]) * scale);
}

void dequant_int32_to_bf16(const int32_t* input, __nv_bfloat16* output,
                           const float* d_act_scale, const float* d_weight_scale,
                           int n, cudaStream_t stream) {
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    dequant_int32_to_bf16_kernel<<<blocks, threads, 0, stream>>>(
        input, output, d_act_scale, d_weight_scale, n);
}

// ── Fused norm/activation + dynamic per-tensor FP8 quantize (FP16) ──
// The amax needed for the scale is measured inside the norm/activation
// kernel's own output-write pass instead of a separate absmax_kernel read
// pass over the output buffer. CUDA-Graph safe (all ops device-side).

// Fused RMSNorm + dynamic per-tensor FP8 quantize. Saves one full read of
// xn_out (Se*D elements) vs. rms_norm_fp16 + quantize_fp8_device_fp16
// called back-to-back. xn_out still holds the fp16 RMSNorm output
// (unchanged contract) in case a caller needs it.
void rms_norm_quantize_dynamic_fp8_fp16(const __half* x, const __half* weight,
                                         __half* xn_out, __nv_fp8_e4m3* fp8_out,
                                         float* d_scale, int seq_len, int dim,
                                         float eps, cudaStream_t stream) {
    cudaMemsetAsync(d_scale, 0, sizeof(float), stream);
    rms_norm_amax_fp16(x, weight, xn_out, d_scale, seq_len, dim, eps, stream);
    compute_scale_kernel<<<1, 1, 0, stream>>>(d_scale, d_scale);

    int n = seq_len * dim;
    int threads = 256;
    int n2 = n >> 1;
    int blocks = (n2 + threads - 1) / threads;
    quantize_fp8_kernel_generic<__half><<<blocks, threads, 0, stream>>>(xn_out, fp8_out, d_scale, n);
}

// Fused SwiGLU (GELU(gate)*up) + dynamic per-tensor FP8 quantize. Saves
// one full read of the Se*Dff intermediate vs. gate_geglu_fp16 +
// quantize_fp8_device_fp16 called back-to-back. h_out still holds the
// fp16 SwiGLU output (unchanged contract), e.g. for a caller that needs
// to clamp it instead of using this fused path on outlier-clamp layers.
void gate_geglu_quantize_dynamic_fp8_fp16(const __half* gate, const __half* up,
                                           __half* h_out, __nv_fp8_e4m3* fp8_out,
                                           float* d_scale, int n, cudaStream_t stream) {
    cudaMemsetAsync(d_scale, 0, sizeof(float), stream);
    gate_geglu_amax_fp16(gate, up, h_out, d_scale, n, stream);
    compute_scale_kernel<<<1, 1, 0, stream>>>(d_scale, d_scale);

    int threads = 256;
    int n2 = n >> 1;
    int blocks = (n2 + threads - 1) / threads;
    quantize_fp8_kernel_generic<__half><<<blocks, threads, 0, stream>>>(h_out, fp8_out, d_scale, n);
}

// Fused residual add (in-place, fp16-rounded) + RMSNorm + dynamic
// per-tensor FP8 quantize. Replaces residual_add_fp16 + rms_norm_fp16 +
// amax + quantize with one elementwise kernel (register-cached residual,
// amax folded into the xn write pass) plus the scale/quantize pass.
// xn_out still holds the fp16 RMSNorm output for callers that need it.
void residual_add_rms_norm_quantize_dynamic_fp8_fp16(
    __half* residual, const __half* x, const __half* weight,
    __half* xn_out, __nv_fp8_e4m3* fp8_out, float* d_scale,
    int seq_len, int dim, float eps, cudaStream_t stream) {
    cudaMemsetAsync(d_scale, 0, sizeof(float), stream);
    residual_add_rms_norm_amax_fp16(residual, x, weight, xn_out, d_scale,
                                    seq_len, dim, eps, stream);
    compute_scale_kernel<<<1, 1, 0, stream>>>(d_scale, d_scale);

    int n = seq_len * dim;
    int threads = 256;
    int n2 = n >> 1;
    int blocks = (n2 + threads - 1) / threads;
    quantize_fp8_kernel_generic<__half><<<blocks, threads, 0, stream>>>(xn_out, fp8_out, d_scale, n);
}

#ifdef FLASHRT_ENABLE_CHAMELEON
// ── FP16-input per-row INT8 quantization ──
// FP16 siblings of quantize_int8_rowwise (bf16). Skip the FP16→BF16 cast
// a FP16-backbone model on Orin SM87 would otherwise pay before the bf16
// kernel.
__global__ void quantize_int8_rowwise_fp16_kernel(
    const __half* __restrict__ input,
    int8_t* __restrict__ output,
    float* __restrict__ scales,
    int rows, int cols)
{
    int row = blockIdx.x;
    if (row >= rows) return;

    const __half* in_row = input + static_cast<size_t>(row) * cols;
    int8_t* out_row = output + static_cast<size_t>(row) * cols;

    float tmax = 0.0f;
    for (int j = threadIdx.x; j < cols; j += blockDim.x) {
        tmax = fmaxf(tmax, fabsf(to_f32(in_row[j])));
    }

    for (int off = 16; off > 0; off >>= 1) {
        tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffff, tmax, off));
    }

    __shared__ float warp_max[8];
    int wid = threadIdx.x >> 5;
    int lid = threadIdx.x & 31;
    if (lid == 0) {
        warp_max[wid] = tmax;
    }
    __syncthreads();

    if (wid == 0) {
        tmax = (lid < (blockDim.x >> 5)) ? warp_max[lid] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffff, tmax, off));
        }
    }

    __shared__ float scale_s;
    if (threadIdx.x == 0) {
        float s = fmaxf(tmax / 127.0f, 1e-10f);
        scales[row] = s;
        scale_s = s;
    }
    __syncthreads();

    float inv_s = 1.0f / scale_s;
    for (int j = threadIdx.x; j < cols; j += blockDim.x) {
        float v = to_f32(in_row[j]) * inv_s;
        int q = __float2int_rn(v);
        q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
        out_row[j] = static_cast<int8_t>(q);
    }
}

// Vectorized variant: 16B loads (8 elems) + the row cached in smem so
// the quant pass re-reads smem instead of DRAM (a >L2 row makes the
// scalar kernel's second global read pure DRAM traffic). Max-reduce is
// order-independent and the quant math elementwise → output is
// bit-identical to the scalar kernel. Requires cols % 8 == 0.
// smem = cols*2 B (22 KB at cols=11008; 7 blocks/SM on Orin's 164 KB).
__global__ void quantize_int8_rowwise_fp16_vec8_kernel(
    const __half* __restrict__ input,
    int8_t* __restrict__ output,
    float* __restrict__ scales,
    int rows, int cols)
{
    extern __shared__ char smem_raw[];
    uint4* srow = reinterpret_cast<uint4*>(smem_raw);

    int row = blockIdx.x;
    if (row >= rows) return;

    const uint4* in4 = reinterpret_cast<const uint4*>(
        input + static_cast<size_t>(row) * cols);
    uint2* out2 = reinterpret_cast<uint2*>(
        output + static_cast<size_t>(row) * cols);
    const int n8 = cols >> 3;

    float tmax = 0.0f;
    for (int j = threadIdx.x; j < n8; j += blockDim.x) {
        uint4 v = in4[j];
        srow[j] = v;
        const __half2* p = reinterpret_cast<const __half2*>(&v);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            tmax = fmaxf(tmax, fmaxf(fabsf(to_f32(p[k].x)),
                                     fabsf(to_f32(p[k].y))));
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffff, tmax, off));
    }
    __shared__ float warp_max[8];
    int wid = threadIdx.x >> 5;
    int lid = threadIdx.x & 31;
    if (lid == 0) warp_max[wid] = tmax;
    __syncthreads();
    if (wid == 0) {
        tmax = (lid < (blockDim.x >> 5)) ? warp_max[lid] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffff, tmax, off));
        }
    }
    __shared__ float scale_s;
    if (threadIdx.x == 0) {
        float s = fmaxf(tmax / 127.0f, 1e-10f);
        scales[row] = s;
        scale_s = s;
    }
    __syncthreads();

    float inv_s = 1.0f / scale_s;
    for (int j = threadIdx.x; j < n8; j += blockDim.x) {
        uint4 v = srow[j];
        const __half2* p = reinterpret_cast<const __half2*>(&v);
        uint2 o;
        int8_t* ob = reinterpret_cast<int8_t*>(&o);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float v0 = to_f32(p[k].x) * inv_s;
            float v1 = to_f32(p[k].y) * inv_s;
            int q0 = __float2int_rn(v0);
            int q1 = __float2int_rn(v1);
            q0 = (q0 < -127) ? -127 : ((q0 > 127) ? 127 : q0);
            q1 = (q1 < -127) ? -127 : ((q1 > 127) ? 127 : q1);
            ob[2 * k] = static_cast<int8_t>(q0);
            ob[2 * k + 1] = static_cast<int8_t>(q1);
        }
        out2[j] = o;
    }
}

void quantize_int8_rowwise_fp16(const __half* input, int8_t* output,
                                 float* d_scales, int rows, int cols,
                                 cudaStream_t stream) {
    if ((cols & 7) == 0) {
        int smem = cols * 2;
        quantize_int8_rowwise_fp16_vec8_kernel
            <<<rows, 256, smem, stream>>>(input, output, d_scales, rows, cols);
        return;
    }
    int threads = (cols < 256) ? cols : 256;
    threads = ((threads + 31) / 32) * 32;
    if (threads < 32) threads = 32;
    quantize_int8_rowwise_fp16_kernel<<<rows, threads, 0, stream>>>(
        input, output, d_scales, rows, cols);
}
#endif  // FLASHRT_ENABLE_CHAMELEON
