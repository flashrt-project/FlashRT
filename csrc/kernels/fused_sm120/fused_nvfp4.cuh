// NVFP4: E2M1 numbers, a UE4M3 scale for 16 of them, and the tensor-core step on them.
#pragma once
#include "fused_ops.cuh"

namespace flash_rt {
namespace fused {

// ── Formats ─────────────────────────────────────────────────────────────
FUSED_FN uint32_t e2m1_pair(float lo, float hi) {
    uint32_t y;
    asm("{ .reg .b8 t;\n cvt.rn.satfinite.e2m1x2.f32 t, %1, %2;\n cvt.u32.u8 %0, t; }" : "=r"(y) : "f"(hi), "f"(lo));
    return y;
}
// The scale of 16 values: a sixth of the largest magnitude, rounded to UE4M3; and what the values are multiplied with
struct BlockScale {
    uint32_t code; float inverse;
    FUSED_FN explicit BlockScale(float largest) {
        const float scale = largest * 0.16666667163372039795f;
        uint16_t c, v;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(c) : "f"(0.f), "f"(scale));
        code = scale > 0.f ? (scale >= 448.f ? 0x7eu : c & 255u) : 0u;
        uint32_t w;
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(w) : "h"(static_cast<uint16_t>(code)));
        v = static_cast<uint16_t>(w);
        const float value = from_fp16(v);
        inverse = value > 0.f ? rcp_approx(value) : 0.f;
    }
    FUSED_FN uint32_t codes(float a, float b, float c, float d) const {        // of four values, 16 bits
        return e2m1_pair(a * inverse, b * inverse) | e2m1_pair(c * inverse, d * inverse) << 8;
    }
};

// ── The tensor-core step ────────────────────────────────────────────────
// sum (16 rows x 8 columns) += a . b over 64 of K. b_scale_of: which of a quad's four lanes has the weight's scale
FUSED_FN void mma_nvfp4(float (&sum)[4], const uint32_t (&a)[4], const uint32_t* b, uint32_t a_scale, uint32_t b_scale,
                        uint16_t b_scale_of) {
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%12, %12}, {%11}, {%12, %13};"
                 : "+f"(sum[0]), "+f"(sum[1]), "+f"(sum[2]), "+f"(sum[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(a_scale), "r"(b_scale),
                   "h"(uint16_t(0)), "h"(b_scale_of));
}

}  // namespace fused
}  // namespace flash_rt
