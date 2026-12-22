// SPDX-License-Identifier: Apache-2.0
// One 128-row ticket covers adjacent 128-column interleaved GeGLU tiles.
// The two tiles consume a common A and SFA panel, including register reads.
#pragma once
__device__ __forceinline__ void gemma_gate_up_pair(const Fp4Gemm& g,int tm,int tn,uint8_t* smem) {
    constexpr unsigned ST = 27648;
    static_assert(3*ST<=P_SMEM);
    const int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
    const int wm=(warp>>2)*64, wn=(warp&3)*32;
    const int m0=tm*128, n0=tn*256;
    const int r=tid>>2, c=tid&3;
    const uint8_t* pa=g.A+(m0+r)*1024+c*16;
    const uint8_t* pb=g.B+(n0+r)*1024+c*16;
    const uint8_t* ps=(tid<64 ? g.SFA+tm*16384 : g.SFB+(2*tn+(tid>>7))*16384)+(tid&63)*16;
    const unsigned base=s_u32(smem);
    const unsigned sd=base+swz(r,c);
    const unsigned sf_dst=base+24576+tid*16;
    const unsigned sa=base+swz(wm+(lane&15),lane>>4);
    const unsigned sb=base+8192+swz(wn+(lane&7)+((lane>>4)<<3),(lane>>3)&1);
    const unsigned sfa=base+24576+sf_off(wm+(lane&1)*8+(lane>>2));
    const unsigned sfb=base+25600+sf_off(wn+(lane>>2));

    auto issue=[&](unsigned slot,const uint8_t* x,const uint8_t* w,const uint8_t* sf) {
        asm volatile("{.reg .pred sc;\n"
                     "setp.lt.u32 sc,%5,192;\n"
                     "cp.async.cg.shared.global [%0+8192],[%2],16;\n"
                     "cp.async.cg.shared.global [%0],[%1],16;\n"
                     "cp.async.cg.shared.global [%0+12288],[%2+65536],16;\n"
                     "cp.async.cg.shared.global [%0+16384],[%2+131072],16;\n"
                     "cp.async.cg.shared.global [%0+4096],[%1+65536],16;\n"
                     "cp.async.cg.shared.global [%0+20480],[%2+196608],16;\n"
                     "@sc cp.async.cg.shared.global [%3],[%4],16;\n"
                     "cp.async.commit_group;}" ::
                     "r"(sd+slot*ST),"l"(x),"l"(w),"r"(sf_dst+slot*ST),"l"(sf),"r"(tid):"memory");
    };
    struct Frag { uint32_t a[4][4],b[2][4][2],sf_a[4],sf_b[2][4]; };
    auto read=[&](Frag& f,unsigned slot,unsigned hi) {
        const unsigned a=(sa^(hi*32))+slot*ST, b=(sb^(hi*32))+slot*ST;
#pragma unroll
        for(int i=0;i<4;++i) {
            ldsm4(f.a[i][0],f.a[i][1],f.a[i][2],f.a[i][3],a+i*1024);
            f.sf_a[i]=lds32(sfa+slot*ST+hi*512+(i&1)*256+(i>>1)*4);
        }
#pragma unroll
        for(int u=0;u<2;++u) {
#pragma unroll
            for(int j=0;j<2;++j)
                ldsm4(f.b[u][2*j][0],f.b[u][2*j][1],f.b[u][2*j+1][0],f.b[u][2*j+1][1],b+u*8192+j*1024);
#pragma unroll
            for(int j=0;j<4;++j)
                f.sf_b[u][j]=lds32(sfb+slot*ST+hi*512+u*1024+j*128);
        }
    };
    float acc[2][4][4][4]={};
    auto compute=[&](const Frag& f) {
#pragma unroll
        for(int u=0;u<2;++u)
#pragma unroll
            for(int i=0;i<4;++i)
#pragma unroll
                for(int j=0;j<4;++j)
                    mma_nvf4(acc[u][i][j],f.a[i][0],f.a[i][1],f.a[i][2],f.a[i][3],
                        f.b[u][j][0],f.b[u][j][1],f.sf_a[i],f.sf_b[u][j]);
    };
    Frag lo,hi;
    issue(0,pa,pb,ps);
    issue(1,pa+64,pb+64,ps+1024);
    cp_wait<1>(); __syncthreads();
#if 1
    read(lo,0,0);
#endif
    pa+=128;pb+=128;ps+=2048;
    auto step=[&](unsigned k) {
        issue((k+2)%3,pa+k*64,pb+k*64,ps+k*1024);
#if 1
        read(hi,k,1); compute(lo);
        cp_wait<1>(); __syncthreads();
        read(lo,(k+1)%3,0); compute(hi);
#else
        read(lo,k,0); compute(lo);
        read(lo,k,1); compute(lo);
        cp_wait<1>(); __syncthreads();
#endif
    };
#pragma unroll 1
    for(int it=0;it<4;++it) {
#pragma unroll
        for(unsigned k=0;k<3;++k) step(k);
        pa+=192;pb+=192;ps+=3072;
    }
    step(0);step(1);
#if 1
    read(hi,2,1); compute(lo); cp_wait<0>(); __syncthreads();
    read(lo,0,0); compute(hi);
    read(hi,0,1); compute(lo);compute(hi);
#else
    read(lo,2,0);compute(lo);read(lo,2,1);compute(lo);
    cp_wait<0>(); __syncthreads();
    read(lo,0,0);compute(lo);read(lo,0,1);compute(lo);
#endif
    __syncthreads();
    Fp4Gemm full=g;
    full.M=m0+128;
    gemma_geglu_epilogue<128>(full,acc[0],m0,n0,wm,wn,lane,smem);
    gemma_geglu_epilogue<128>(full,acc[1],m0,n0+128,wm,wn,lane,smem+4608);
}
