// SPDX-License-Identifier: Apache-2.0
//
// Vision-tower attention at head_dim 72 for the hybrid library: FlashRT's SM120 kernel for 16 heads of 72 (QK over
// 80 padded dims, P.V over the exact 72; FA2 pads the head to 96), compiled into this library unchanged, over the
// packed qkv rows [images * seqlen][3 * 16 * 72] (Q | K | V) of the tower.
#include "attention/molmo_vit_attn_bf16_sm120.cu"

// pdl: accepted for the library's calling convention (stream, pdl last); the kernel launches without it
extern "C" int frt_hy_vit_attn_hd72(const void* qkv, int ld, void* out, int ldo, int images, int seqlen, float scale,
                                    int f16pv, cudaStream_t s, int pdl) {
  (void)pdl;
  const auto* q = static_cast<const __nv_bfloat16*>(qkv);
  const int hd = 16 * 72;
  return f16pv ? flash_rt::attention::molmo_vit_attn_f16pv(q, q + hd, q + 2 * hd, out, images, seqlen, 16, 72, ld,
                                                            ldo, scale, s)
               : flash_rt::attention::molmo_vit_attn_bf16(q, q + hd, q + 2 * hd, out, images, seqlen, 16, 72, ld,
                                                           ldo, scale, s);
}
