// SPDX-License-Identifier: Apache-2.0
// 128x128 SigLIP Up tile. 4 x 4 MMA fragments per lane. Each lane
// owns two columns and two more eight columns later in each 16-value
// quantization group. The exported bias and scale operations match CUTLASS.
#pragma once
template<bool Staged>
__device__ __forceinline__ void ge_vis_epi(
    const Fp4Gemm& g, float (&acc)[4][4][4], int m0, int n0, int wm0, int wn0, uint8_t* smem) {
    const int tid=threadIdx.x, lane=tid&31, q=lane&3;
    const float alpha=*g.alpha,nc=*g.nc;
    const float ncsd=nc*cutlass::reciprocal_approximate_ftz<float>{}(6.0f);
    cutlass::epilogue::thread::GELU_taylor<float> gelu;
    cutlass::NumericConverter<cutlass::float_ue4m3_t,float> to_sf;
    cutlass::NumericConverter<float,cutlass::float_ue4m3_t> from_sf;
    const int r=wm0+(lane>>2);
    const int bx=(wn0>>1)^((r&6)<<3);
    uint8_t* D=static_cast<uint8_t*>(g.D);
    uint8_t* out0=smem+r*64+bx+(q&2)*2;
    uint8_t* sf0=smem+8192+(wn0>>6)*512+(r&31)*16+(r>>5)*4+((wn0>>4)&3);
#pragma unroll
    for(int j=0;j<4;j+=2) {
        const int c=n0+wn0+8*j+q*2;
        const float2 b0=bf2(*reinterpret_cast<const uint32_t*>(g.bias+c));
        const float2 b1=bf2(*reinterpret_cast<const uint32_t*>(g.bias+c+8));
#pragma unroll
        for(int mi=0;mi<4;++mi) {
            unsigned pair=0;
#pragma unroll
            for(int h=0;h<2;++h) {
                float v[4]={gelu(fmaf(alpha,acc[mi][j][2*h],b0.x)),gelu(fmaf(alpha,acc[mi][j][2*h+1],b0.y)),
                            gelu(fmaf(alpha,acc[mi][j+1][2*h],b1.x)),gelu(fmaf(alpha,acc[mi][j+1][2*h+1],b1.y))};
                auto absmax=[](float x,float y) {
                    float z;
                    asm("{.reg .f32 a,b; abs.f32 a,%1; abs.f32 b,%2; max.NaN.f32 %0,a,b;}"
                         : "=f"(z) : "f"(x),"f"(y));
                    return z;
                };
                cutlass::maximum<float,true> mx;
                float amax=mx(absmax(v[0],v[1]),absmax(v[2],v[3]));
                amax=mx(amax,__shfl_xor_sync(0xffffffffu,amax,1));
                amax=mx(amax,__shfl_xor_sync(0xffffffffu,amax,2));
                const auto sq=to_sf(amax*ncsd);
                float inv=nc*cutlass::reciprocal_approximate_ftz<float>{}(from_sf(sq));
                inv=cutlass::minimum_with_nan_propagation<float>{}(inv,FLT_MAX);
                const unsigned x=e2m1x4(v[0]*inv,v[1]*inv,v[2]*inv,v[3]*inv);
                if constexpr (Staged) {
                    pair |= x<<(16*h);
                    if(!q) sf0[(mi&1)*256+(mi>>1)*4+h*128+(j>>1)]=sq.storage;
                } else {
                    const int row=m0+r+mi*16+h*8;
                    D[row*2176+c/2]=static_cast<uint8_t>(x);
                    D[row*2176+c/2+4]=static_cast<uint8_t>(x>>8);
                    if(!q) {
                        const int block=c/16;
                        g.SFD[((row>>7)*68+(block>>2))*512+sf_off(row)+(block&3)]=sq.storage;
                    }
                }
            }
            if constexpr (Staged) {
                // Produce low 8 columns on q0 and high 8 on q2. Each
                // lane quad reorders two independent rows simultaneously.
                const unsigned z=__shfl_xor_sync(0xffffffffu,pair,2);
                const unsigned even=__byte_perm(pair,z,(q&2)?0x3715:0x6240);
                const unsigned odd=__shfl_xor_sync(0xffffffffu,even,1);
                if(!(q&1)) {
                    *reinterpret_cast<uint32_t*>(out0+mi*1024+j*4)=__byte_perm(even,odd,0x5140);
                    *reinterpret_cast<uint32_t*>(out0+mi*1024+j*4+512)=__byte_perm(even,odd,0x7362);
                }
            }
        }
    }
    if constexpr(Staged) {
        __syncthreads();
        const int row=tid>>2, offset=(tid&3)*16;
        const int src=row*64+(offset^((row&6)<<3));
        uint8_t* dst=D+(m0+row)*2176+n0/2+offset;
        *reinterpret_cast<uint4*>(dst)=*reinterpret_cast<const uint4*>(smem+src);
        *reinterpret_cast<uint4*>(dst+64*2176)=*reinterpret_cast<const uint4*>(smem+src+4096);
        if(tid<64) {
            uint8_t* sf=g.SFD+((m0>>7)*68+(n0>>6))*512;
            *reinterpret_cast<uint4*>(sf+tid*16)=*reinterpret_cast<const uint4*>(smem+8192+tid*16);
        }
    }
}
