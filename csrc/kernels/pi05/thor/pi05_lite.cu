// Pi0.5 on SM110. The matrix products use the Thor CUTLASS kernels.
// Activations are row-major E2M1 pairs with one UE4M3 scale per 16 values.
// Keep the RMS divisor separate until after GEMM as in the fitted model.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cmath>
#include "../../fused_sm120/fused_nvfp4.cuh"
#include "pi05_pdl.cuh"

namespace flash_rt::fused::pi05::thor {

// Sm1xxBlockScaledConfig<16> uses 128-row by 64-column atoms, even
// for the ten-row expert. All K dimensions below are multiples of 64.
FUSED_FN unsigned sf_index(unsigned row, unsigned block, unsigned k) {
    return ((row / 128) * (k / 64) + block / 4) * 512 +
           (row % 32) * 16 + ((row / 32) % 4) * 4 + block % 4;
}

FUSED_FN float quad_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffff, v, 2));
}

FUSED_FN float warp_sum(float v) {
    #pragma unroll
    for (int d = 16; d; d >>= 1) v += __shfl_down_sync(0xffffffff, v, d);
    return v;
}

FUSED_FN float row_sum(float v) {
    __shared__ float sums[8];
    v = warp_sum(v);
    if (!(threadIdx.x & 31)) sums[threadIdx.x / 32] = v;
    __syncthreads();
    return warp_sum(threadIdx.x < 8 ? sums[threadIdx.x] : 0.f);
}

FUSED_FN float magnitude(float4 v) {
    return quad_max(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
}

FUSED_FN void pack(float4 v, uint16_t* pairs, uint8_t* sf, unsigned row, unsigned col, unsigned k) {
    const BlockScale s(magnitude(v));
    pairs[(row * k + col) / 4] = s.codes(v.x, v.y, v.z, v.w);
    if (col % 16 == 0) sf[sf_index(row, col / 16, k)] = s.code;
}

FUSED_FN float4 read4(const half* at) {
    const auto x = *reinterpret_cast<const uint2*>(at);
    const auto a = from_fp16(x.x), b = from_fp16(x.y);
    return {a.x, a.y, b.x, b.y};
}

FUSED_FN float4 read4(const float* at) {
    return *reinterpret_cast<const float4*>(at);
}

FUSED_FN void write4(half* at, float4 v) {
    *reinterpret_cast<uint2*>(at) = {to_fp16(v.x, v.y), to_fp16(v.z, v.w)};
}

FUSED_FN float4 scaled(float4 v, float g) { return {v.x*g, v.y*g, v.z*g, v.w*g}; }

FUSED_FN float4 product(float4 a, float4 b) {
    return {a.x*b.x, a.y*b.y, a.z*b.z, a.w*b.w};
}

FUSED_FN float4 plus(float4 a, float4 b) {
    return {a.x+b.x, a.y+b.y, a.z+b.z, a.w+b.w};
}

FUSED_FN float sum4(float4 a) { return (a.x + a.y) + (a.z + a.w); }

// Same 17 candidate block scales as quantize_nvfp4. Search in registers
// during loading. No weight quantization is done on a replay.
FUSED_FN float quant_error(float x, float unit, float by, float& code) {
    const float v = by > 0 ? fminf(fabsf(x / unit / by), 6.f) : 0.f;
    const float q = v < 2.f ? nearbyintf(v * 2.f) * .5f :
                    v < 4.f ? nearbyintf(v) : nearbyintf(v * .5f) * 2.f;
    code = x < 0 && by > 0 ? -q : q;
    float d = fabsf(x) - q * by * unit;
    return d * d;
}

FUSED_KERNEL(thor_weight, 256, const float* input, uint16_t* pairs, uint8_t* sf, float unit, uint32_t k) {
    const unsigned i = blockIdx.x * 256 + threadIdx.x, col = i * 4 % k;
    const float4 v = read4(input + 4 * i);
    const float largest = magnitude(v) / unit;
    float best = HUGE_VALF;
    uint16_t bits = 0;
    uint8_t scale = 0;
    #pragma unroll 1
    for (int t = 0; t < 17; ++t) {
        const float target = t < 16 ? static_cast<float>(6.0 - .15 * t) : 4.f;
        const auto s = __nv_fp8_e4m3(fminf(448.f, largest / target));
        const float by = float(s);
        float4 y;
        const float a = quant_error(v.x, unit, by, y.x) + quant_error(v.y, unit, by, y.y);
        const float b = quant_error(v.z, unit, by, y.z) + quant_error(v.w, unit, by, y.w);
        float e = a + b;
        e += __shfl_xor_sync(0xffffffff, e, 1);
        e += __shfl_xor_sync(0xffffffff, e, 2);
        if (e < best) {
            best = e;
            bits = e2m1_pair(y.x, y.y) | (e2m1_pair(y.z, y.w) << 8);
            scale = s.__x;
        }
    }
    pairs[i] = bits;
    if (col % 16 == 0) sf[sf_index(i * 4 / k, col / 16, k)] = scale;
}

// Interleave the two images in one GEMM. Pad each RGB patch to 608
// elements, a multiple of 32. Host pictures have a 256-byte aligned pitch.
FUSED_KERNEL(thor_patches, 256, const unsigned char* input, half* patches, uint32_t pitch) {
    const unsigned patch = blockIdx.x, row = patch % 256 / 16, col = patch % 16;
    const auto* img = input + patch / 256 * pitch;
    for (unsigned i = threadIdx.x; i < 608; i += 256) {
        const unsigned j = (row * 14 + i / 42) * 672 + col * 42 + i % 42;
        patches[patch * 608 + i] = __float2half(i < 588 ? (float(img[j]) - 127.5f) * (1.f / 127.5f) : 0.f);
    }
}

// One CTA per row. The patch embedding alone uses per-patch biases.
// The vision projection consumes the gathered RMS factors. Text starts
// at image_rows and keeps the original fully dense language positions.
FUSED_KERNEL(thor_residual, 256,
             const half* input, const float* bias, const float* norm, half* residual,
             uint16_t* output, uint8_t* sf, float* inv, float gain, uint32_t k,
             uint32_t add, uint32_t bias_stride, const float* projection_inv,
             const __nv_bfloat16* table, const uint32_t* tokens, uint32_t image_rows) {
    const unsigned row = blockIdx.x;
    const bool word = table && row >= image_rows;
    float sum = 0.f;
    for (unsigned col = threadIdx.x * 4; col < k; col += 1024) {
        const unsigned j = row * k + col;
        float4 r;
        if (word) {
            const auto* token = table + tokens[row - image_rows] * k + col;
            r = scaled({float(token[0]), float(token[1]), float(token[2]), float(token[3])}, sqrtf(2048.f));
        } else {
            r = read4(input + j);
            if (projection_inv) r = scaled(r, projection_inv[row]);
            if (bias) r = plus(r, read4(bias + row * bias_stride + col));
            if (add) r = plus(r, read4(residual + j));
        }
        sum += sum4(product(r, r));
        write4(residual + j, r);
        pack(scaled(product(r, read4(norm + col)), gain), output, sf, row, col, k);
    }
    sum = row_sum(sum);
    if (!threadIdx.x) inv[row] = rsqrtf(sum / k + 1.e-6f);
}

FUSED_KERNEL(thor_scores, 256, const half* residual, const float* directions, const float* inv, float* scores) {
    const unsigned row = blockIdx.x;
    float score = 0;
    for (unsigned col = threadIdx.x * 4; col < 1152; col += 1024)
        score += sum4(product(read4(residual + row * 1152 + col), read4(directions + row / 256 * 1152 + col)));
    score = row_sum(score);
    if (!threadIdx.x) scores[row] = score * inv[row];
}

FUSED_KERNEL(thor_gather, 128,
             const uint32_t* kept, const uint4* input, const uint8_t* sf, const float* inv,
             uint4* output, uint8_t* scales, float* out_inv) {
    const unsigned row = blockIdx.x, src = kept[row], tid = threadIdx.x;
    if (tid < 36) output[row * 36 + tid] = input[src * 36 + tid];
    if (tid < 72) scales[sf_index(row, tid, 1152)] = sf[sf_index(src, tid, 1152)];
    if (tid == 0) out_inv[row] = inv[src];
}

FUSED_KERNEL(thor_vision_qkv, 256, half* qkv, const float* inv, const float* shift) {
    const unsigned i = (blockIdx.x * 256 + threadIdx.x) * 4;
    write4(qkv + i, plus(scaled(read4(qkv + i), inv[i / 3456]), read4(shift + i % 3456)));
}

FUSED_KERNEL(thor_quant, 256, const half* input, uint16_t* output, uint8_t* sf, uint32_t k, float gain) {
    const unsigned row = blockIdx.x;
    for (unsigned col = threadIdx.x * 4; col < k; col += 1024)
        pack(scaled(read4(input + row*k + col), gain), output, sf, row, col, k);
}

// SigLIP uses GELU on one matrix. The expert concatenates Gate and Up.
// The language FFN handles its interleaved Gate/Up inside the GEMM.
FUSED_KERNEL(thor_activation, 256,
             const half* input, const float* shift, const float* inv, uint16_t* output, uint8_t* sf,
             float gain, uint32_t k, uint32_t gated) {
    flashrt_pdl_wait_and_trigger();
    const unsigned col = blockIdx.x * 1024 + threadIdx.x * 4, row = blockIdx.y;
    if (col >= k) return;
    const unsigned i = row * k * (1 + gated) + col;
    float4 v = scaled(read4(input + i), inv[row]);
    if (shift) v = plus(v, read4(shift + col));
    v = {gelu(v.x), gelu(v.y), gelu(v.z), gelu(v.w)};
    if (gated) {
        float4 u = scaled(read4(input + i + k), inv[row]);
        if (shift) u = plus(u, read4(shift + k + col));
        v = product(v, u);
    }
    pack(scaled(v, gain), output, sf, row, col, k);
}

// Checkpoint already interleaves the two coordinates of a rotary pair.
// The packed prefix looks up original patch and word positions. Expert
// rotations begin after all 512 patches plus the original text length.
FUSED_KERNEL(thor_qkv, 256,
             const half* input, const float* inv, const float* shift, const float2* rope,
             const uint32_t* kept, half* query, half* key, half* value, uint32_t kv_only) {
    flashrt_pdl_wait_and_trigger();
    const unsigned row = blockIdx.x;
    const unsigned pos = kept ? kept[row] : row;
    const unsigned first = kv_only ? 2048 : 0;
    // The expert has only ten rows. Split its five 512-column bands
    // across CTAs while keeping a single CTA per prefix row.
    for (unsigned c = first + 512 * blockIdx.y + threadIdx.x * 2; c < 2560; c += 512 * gridDim.y) {
        const unsigned j = row * (2560 - first) + (c - first);
        float2 x = __half22float2(*reinterpret_cast<const half2*>(input + j));
        x.x = fmaf(x.x, inv[row], shift ? shift[c] : 0.f);
        x.y = fmaf(x.y, inv[row], shift ? shift[c + 1] : 0.f);
        if (c < 2304) {
            const auto t = rope[pos * 128 + c % 256 / 2];
            x = {x.x * t.x - x.y * t.y, x.x * t.y + x.y * t.x};
        }
        half* out = c < 2048 ? query + row * 2048 + c :
                    (c < 2304 ? key : value) + row * 256 + c % 256;
        *reinterpret_cast<half2*>(out) = __floats2half2_rn(x.x, x.y);
    }
}

// The expert state and its final normalized features stay in FP32.
// The shared readout expects sum(r^2) in Q20 at byte eight of each
// 128-byte row. Only the final residual needs this extra store.
FUSED_FN void expert_norm(float4 r, float* residual, const float* norm, uint16_t* output,
                          uint8_t* sf, float* inv, long long* stats) {
    const unsigned row = blockIdx.x, col = threadIdx.x * 4;
    *reinterpret_cast<float4*>(residual + row * 1024 + col) = r;
    if (norm) pack(product(r, read4(norm + col)), output, sf, row, col, 1024);
    float sum = row_sum(sum4(product(r, r)));
    if (!threadIdx.x) {
        inv[row] = rsqrtf(sum / 1024.f + 1.e-6f);
        if (stats) stats[row * 16 + 1] = __float2ll_rn(sum * 1048576.f);
    }
}

FUSED_KERNEL(thor_encode, 256,
             const float* x, const float* weight, const float* bias, float* residual,
             const float* norm, uint16_t* output, uint8_t* sf, float* inv) {
    flashrt_pdl_wait_and_trigger();
    const unsigned col = threadIdx.x * 4;
    float4 r = read4(bias + col);
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        const float a = x[blockIdx.x * 32 + i];
        float4 w = read4(weight + i * 1024 + col);
        r = {fmaf(w.x, a, r.x), fmaf(w.y, a, r.y), fmaf(w.z, a, r.z), fmaf(w.w, a, r.w)};
    }
    expert_norm(r, residual, norm, output, sf, inv, nullptr);
}

FUSED_KERNEL(thor_gate, 256,
             const half* input, const float* gate, float* residual, const float* norm,
             uint16_t* output, uint8_t* sf, float* inv, long long* stats) {
    flashrt_pdl_wait_and_trigger();
    const unsigned col = threadIdx.x * 4, j = blockIdx.x * 1024 + col;
    const float4 r = plus(read4(residual + j), product(read4(input + j), read4(gate + col)));
    expert_norm(r, residual, norm, output, sf, inv, stats);
}

// Each warp projects one coordinate. For t=1, base is the original
// noise, so a branch can reuse the first expert output at its own dt.
FUSED_KERNEL(thor_decode, 256,
             const float* base, float* x, const float* residual, const float* inv,
             const float* norm, const __nv_bfloat16* weight, const float* bias, float dt) {
    flashrt_pdl_wait_and_trigger();
    const unsigned row = blockIdx.y, col = blockIdx.x * 8 + threadIdx.x / 32;
    float sum = 0;
    #pragma unroll
    for (unsigned i = threadIdx.x % 32; i < 1024; i += 32) {
        const float a = float(__float2bfloat16(residual[row * 1024 + i] * norm[i]));
        sum = fmaf(a, float(weight[col * 1024 + i]), sum);
    }
    sum = warp_sum(sum);
    if (!(threadIdx.x & 31)) {
        const unsigned j = row * 32 + col;
        x[j] = fmaf(dt, fmaf(sum, inv[row], bias[col]), base[j]);
    }
}

// The ten action rows share one KV head. Split their 80 queries into
// groups of sixteen and the keys into groups of 64. Each CTA computes
// one local softmax and its (unnormalized) weighted sum. This avoids
// cuBLAS scratch allocations in conditional graph bodies.
FUSED_FN void mma(float (&v)[4], uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t e, uint32_t f) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3])
                 : "r"(a), "r"(b), "r"(c), "r"(d), "r"(e), "r"(f));
}

FUSED_KERNEL(thor_attention, 256,
             const uint4* query, const uint4* key, const uint4* value, uint32_t length,
             float* partial, float2* stats) {
    flashrt_pdl_wait_and_trigger();
    __shared__ uint4 values[64][33];
    // Offset successive rows across banks for the four-lane MMA groups.
    __shared__ float2 scores[16][36];
    __shared__ uint32_t probs[16][36];
    const unsigned w = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned r = lane / 4, j = lane % 4;
    const unsigned first = blockIdx.x * 64, q0 = blockIdx.y * 16;
    const unsigned index = blockIdx.x * 80 + q0;

    #pragma unroll
    for (unsigned s = 0; s < 64; s += 8) {
        const unsigned i = first + s + w;
        const uint4* src = value + (i < length ? i : 0) * 32 + lane;
        const uint32_t dst = shared_address(&values[s + w][lane]);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(dst), "l"(src), "r"(i < length ? 16 : 0) : "memory");
    }
    copies16_in_end();

    // Four lanes read one 32-value run. Permute the contraction in
    // both operands identically so those reads are contiguous.
    const unsigned k = first + w * 8 + r;
    float qk[4] = {};
    #pragma unroll
    for (unsigned d = 0; d < 32; d += 4) {
        const uint4 a = query[(q0 + r) * 32 + d + j];
        const uint4 b = query[(q0 + r + 8) * 32 + d + j];
        const uint4 c = key[(k < length ? k : 0) * 32 + d + j];
        mma(qk, a.x, b.x, a.y, b.y, c.x, c.y);
        mma(qk, a.z, b.z, a.w, b.w, c.z, c.w);
    }
    constexpr float scale = 1.4426950408889634f / 16.f;
    const unsigned pair = w * 4 + j, pos = first + pair * 2;
    #pragma unroll
    for (unsigned h = 0; h < 2; ++h)
        scores[r + 8 * h][pair] = {pos < length ? qk[2*h] * scale : -HUGE_VALF,
                                    pos + 1 < length ? qk[2*h+1] * scale : -HUGE_VALF};
    __syncthreads();
    #pragma unroll
    for (unsigned row = w; row < 16; row += 8) {
        float2 s = scores[row][lane];
        float mx = fmaxf(s.x, s.y);
        #pragma unroll
        for (int delta = 16; delta; delta /= 2) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, delta));
        s = {exp2_approx(s.x - mx), exp2_approx(s.y - mx)};
        probs[row][lane] = to_fp16(s.x, s.y);
        const float total = warp_sum(s.x + s.y);
        if (lane == 0) stats[index + row] = {mx, total};
    }
    copies16_in_wait(0);
    __syncthreads();

    float sums[4][4] = {};
    #pragma unroll
    for (unsigned d = 0; d < 64; d += 16) {
        const unsigned p = d / 2 + j;
        const auto a = probs[r][p], b = probs[r + 8][p], c = probs[r][p+4], e = probs[r + 8][p+4];
        #pragma unroll
        for (unsigned v = 0; v < 4; v += 2) {
            uint32_t frag[4];
            load_matrices_transposed(frag, shared_address(&values[d + lane % 16][w*4 + v + lane/16]));
            mma(sums[v],   a, b, c, e, frag[0], frag[1]);
            mma(sums[v+1], a, b, c, e, frag[2], frag[3]);
        }
    }
    #pragma unroll
    for (unsigned v = 0; v < 4; ++v) {
        #pragma unroll
        for (unsigned h = 0; h < 2; ++h) {
            auto* dst = partial + (index + r + 8*h) * 256 + w*32 + v*8 + j*2;
            *reinterpret_cast<float2*>(dst) = {sums[v][2*h], sums[v][2*h+1]};
        }
    }
}

FUSED_KERNEL(thor_merge, 64,
             const float* partial, const float2* stats, uint32_t parts, float gain, uint16_t* output, uint8_t* sf) {
    flashrt_pdl_wait_and_trigger();
    const unsigned q = blockIdx.x, col = threadIdx.x * 4;
    float mx = -HUGE_VALF;
    for (unsigned p = 0; p < parts; ++p) mx = fmaxf(mx, stats[p*80 + q].x);
    float total = 0;
    float4 a = {};
    for (unsigned p = 0; p < parts; ++p) {
        const auto s = stats[p*80 + q];
        const float w = exp2_approx(s.x - mx);
        total = fmaf(w, s.y, total);
        const auto x = read4(partial + (p*80 + q) * 256 + col);
        a = {fmaf(w, x.x, a.x), fmaf(w, x.y, a.y), fmaf(w, x.z, a.z), fmaf(w, x.w, a.w)};
    }
    pack(scaled(a, gain / total), output, sf, q / 8, (q % 8) * 256 + col, 2048);
}

}  // namespace flash_rt::fused::pi05::thor
