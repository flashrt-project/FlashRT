// SPDX-License-Identifier: Apache-2.0
// Included in namespace pi05_mega_tiles after Fp4Gemm. Reuse the GEMM shared buffer only
// after the last cp.async group has drained and every warp has reached the CTA barrier.
#pragma once

// Pack two rows using just two shuffles in total. Each word x has
// four nibbles per row, ordered j=0,1,2,3 at original lane q. First,
// select low or high column pairs and interleave lanes q and q^2.
// The same operation places the adjacent columns at lane q^1.
__device__ __forceinline__ uint2 ge_pack2(unsigned x, int q) {
    const unsigned z=__shfl_xor_sync(0xffffffffu,x,2);
    const unsigned w=__byte_perm(x,z,(q&2)?0x3715:0x6240);
    const unsigned y=__shfl_xor_sync(0xffffffffu,w,1);
    const unsigned lo=(w & 0x0f0f0f0fu) | ((y<<4)&0xf0f0f0f0u);
    const unsigned hi=((w>>4)&0x0f0f0f0fu) | (y&0xf0f0f0f0u);
    return make_uint2(__byte_perm(lo,hi,0x5410),__byte_perm(lo,hi,0x7632));
}

template<int BM>
__device__ __forceinline__ void gemma_geglu_epilogue(
        const Fp4Gemm& g, float (&acc)[BM / 32][4][4],
        int m0, int n0, int wm0, int wn0, int lane, uint8_t* smem) {
    static_assert(BM == 128 || BM == 32);
    // Both tile types start on 128-row boundaries. A 32-row tail occupies
    // just the first four bytes of each 16-byte row of its 512-byte scale atom.
    constexpr int MI = BM / 32;
    const int tid = threadIdx.x, q = lane & 3, col = wn0 / 32;
    const float ag = *g.alpha, au = *g.alpha2, nc = *g.nc;
    const float ncsd = nc * cutlass::reciprocal_approximate_ftz<float>{}(6.0f);
    cutlass::epilogue::thread::GELU_taylor<float> gelu;
    cutlass::NumericConverter<cutlass::float_ue4m3_t, float> to_sf;
    cutlass::NumericConverter<float, cutlass::float_ue4m3_t> from_sf;
    uint8_t* sf = smem + BM * 32;
    // r = wm0 + 16*mi + (lane>>2) + 8*h. Its low three bits and
    // bank-half permutation are invariant across the row pair.
    const int rr = wm0 + (lane>>2);
    const int cc = (col*8 + (q&2)*2) ^ ((rr&4)<<2);
    uint8_t* vals0 = smem + rr*32 + cc;
    uint8_t* sf0 = sf + (rr&31)*16 + (rr>>5)*4 + col;
#pragma unroll
    for (int mi=0; mi<MI; ++mi) {
        unsigned pair = 0;
#pragma unroll
        for (int h=0; h<2; ++h) {
            float v[4];
#pragma unroll
            for (int j=0; j<4; ++j)
                v[j] = gelu(ag * acc[mi][j][h*2]) * (au * acc[mi][j][h*2+1]);
            // Values are FTZ products. Clear sign bits without a separate
            // FTZ add. The PTX max.NaN operation propagates NaNs on every edge.
            auto absmax = [](float x, float y) {
                float z;
                asm("{.reg .f32 a,b; abs.f32 a,%1; abs.f32 b,%2; max.NaN.f32 %0,a,b;}"
                    : "=f"(z) : "f"(x),"f"(y));
                return z;
            };
            cutlass::maximum<float,true> mx;
            float amax=mx(absmax(v[0], v[1]), absmax(v[2], v[3]));
            amax=mx(amax,__shfl_xor_sync(0xffffffffu,amax,1));
            amax=mx(amax,__shfl_xor_sync(0xffffffffu,amax,2));
            const cutlass::float_ue4m3_t sq = to_sf(amax * ncsd);
            float as = nc * cutlass::reciprocal_approximate_ftz<float>{}(from_sf(sq));
            as = cutlass::minimum_with_nan_propagation<float>{}(as, FLT_MAX);
            const unsigned x = e2m1x4(v[0]*as, v[1]*as, v[2]*as, v[3]*as);
            pair |= x << (h*16);
            if (!q) sf0[(mi&1)*256 + (mi>>1)*4 + h*128] = sq.storage;
        }
        const uint2 packed=ge_pack2(pair,q);
        if (!(q&1)) {
            *reinterpret_cast<uint32_t*>(vals0 + mi*512) = packed.x;
            *reinterpret_cast<uint32_t*>(vals0 + mi*512 + 256) = packed.y;
        }
    }
    __syncthreads();
    const int row=tid>>1, half=tid&1;
    auto* D=static_cast<uint8_t*>(g.D);
    if (row < BM && m0 + row < g.M)
        *reinterpret_cast<uint4*>(D + static_cast<size_t>(m0+row)*(g.N/4) + n0/4 + half*16) =
            *reinterpret_cast<uint4*>(smem + row*32 + (half*16 ^ ((row & 4)<<2)));
    uint8_t* dst=g.SFD + (static_cast<size_t>(m0>>7)*(g.N/128) + n0/128)*512;
    if (tid < 32) {
        if constexpr (BM==128) {
            if (m0+128<=g.M) {
                *reinterpret_cast<uint4*>(dst+tid*16) = *reinterpret_cast<uint4*>(sf+tid*16);
            } else {
#pragma unroll
                for (int j=0;j<4;++j) if (m0+tid+32*j<g.M)
                    *reinterpret_cast<uint32_t*>(dst+tid*16+j*4) = *reinterpret_cast<uint32_t*>(sf+tid*16+j*4);
            }
        } else if (m0+tid < g.M) {
            *reinterpret_cast<uint32_t*>(dst+tid*16) = *reinterpret_cast<uint32_t*>(sf+tid*16);
        }
    }
    // run_phase_unit ends with a CTA barrier before this storage is reused.
}
