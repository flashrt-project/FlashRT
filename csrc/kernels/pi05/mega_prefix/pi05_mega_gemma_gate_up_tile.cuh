// SPDX-License-Identifier: Apache-2.0
// Full 128 x 128 x K=2048 GeGLU tiles. Immediate shared offsets in a four-stage
// ring keep the shared operand addresses invariant across steady-state cycles.
#pragma once
__device__ __forceinline__ void gemma_gate_up_tile(const Fp4Gemm& g, int tm, int tn, uint8_t* smem) {
    constexpr unsigned ST=18432;
    static_assert(4*ST<=P_SMEM);
    const int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
    const int wm=(warp>>2)*64, wn=(warp&3)*32;
    const int m0=tm*128, n0=tn*128;
    const int r=tid>>2, c=tid&3;
    const uint8_t* pa=g.A+(m0+r)*1024+c*16;
    const uint8_t* pb=g.B+(n0+r)*1024+c*16;
    const uint8_t* ps=(tid<64 ? g.SFA+tm*16384 : g.SFB+tn*16384)+(tid&63)*16;
    const unsigned base=s_u32(smem);
    const unsigned sd=base+swz(r,c);
    const unsigned sf_dst=base+16384+(tid&127)*16;
    // The shared row swizzle repeats after eight rows. The lower and upper
    // K64 halves differ by one bit inside a naturally aligned 64-byte row.
    const unsigned sa=base+swz(wm+(lane&15),lane>>4);
    const unsigned sb=base+8192+swz(wn+(lane&7)+((lane>>4)<<3),(lane>>3)&1);
    const unsigned sfa=base+16384+sf_off(wm+(lane&1)*8+(lane>>2));
    const unsigned sfb=base+17408+sf_off(wn+(lane>>2));

    auto issue=[&](unsigned slot,const uint8_t* x,const uint8_t* w,const uint8_t* sf) {
        // One predicated instruction for the 128 lanes supplying the scales.
        // Rows r and r+64 occupy adjacent 4096-byte regions of a stage.
        asm volatile("{.reg .pred sc;\n"
                     "setp.lt.u32 sc,%5,128;\n"
                     "cp.async.cg.shared.global [%0+8192],[%2],16;\n"
                     "cp.async.cg.shared.global [%0],[%1],16;\n"
                     "cp.async.cg.shared.global [%0+12288],[%2+65536],16;\n"
                     "cp.async.cg.shared.global [%0+4096],[%1+65536],16;\n"
                     "@sc cp.async.cg.shared.global [%3],[%4],16;\n"
                     "cp.async.commit_group;}" ::
                     "r"(sd+slot*ST),"l"(x),"l"(w),"r"(sf_dst+slot*ST),"l"(sf),"r"(tid):"memory");
    };
    struct Frag { uint32_t a[4][4],b[4][2],sf_a[4],sf_b[4]; };
    auto read=[&](Frag& f,unsigned slot,unsigned hi) {
        const unsigned a=(sa^(hi*32))+slot*ST, b=(sb^(hi*32))+slot*ST;
#pragma unroll
        for(int i=0;i<4;++i)
            ldsm4(f.a[i][0],f.a[i][1],f.a[i][2],f.a[i][3],a+i*1024);
#pragma unroll
        for(int j=0;j<2;++j)
            ldsm4(f.b[2*j][0],f.b[2*j][1],f.b[2*j+1][0],f.b[2*j+1][1],b+j*1024);
#pragma unroll
        for(int i=0;i<4;++i) {
            f.sf_a[i]=lds32(sfa+slot*ST+hi*512+(i&1)*256+(i>>1)*4);
            f.sf_b[i]=lds32(sfb+slot*ST+hi*512+i*128);
        }
    };
    float acc[4][4][4]={};
    auto compute=[&](const Frag& f) {
#pragma unroll
        for(int i=0;i<4;++i)
#pragma unroll
            for(int j=0;j<4;++j)
                mma_nvf4(acc[i][j],f.a[i][0],f.a[i][1],f.a[i][2],f.a[i][3],
                         f.b[j][0],f.b[j][1],f.sf_a[i],f.sf_b[j]);
    };
    Frag lo,hi;
#pragma unroll
    for(int t=0;t<3;++t)
        issue(t,pa+t*64,pb+t*64,ps+t*1024);
    cp_wait<2>(); __syncthreads();
    read(lo,0,0);
    pa+=192; pb+=192; ps+=3072;
#pragma unroll 1
    for(int it=0;it<3;++it) {
#pragma unroll
        for(unsigned k=0;k<4;++k) {
            issue((k+3)&3,pa+k*64,pb+k*64,ps+k*1024);
            read(hi,k,1);
            compute(lo);
            cp_wait<2>(); __syncthreads();
            read(lo,(k+1)&3,0);
            compute(hi);
        }
        pa+=256; pb+=256; ps+=4096;
    }
    // K12 low is resident. The only remaining global copy is K15.
    issue(3,pa,pb,ps);
    read(hi,0,1); compute(lo); cp_wait<2>(); __syncthreads();
    read(lo,1,0); compute(hi);
    read(hi,1,1); compute(lo); cp_wait<1>(); __syncthreads();
    read(lo,2,0); compute(hi);
    read(hi,2,1); compute(lo); cp_wait<0>(); __syncthreads();
    read(lo,3,0); compute(hi);
    read(hi,3,1); compute(lo); compute(hi);
    __syncthreads();
    Fp4Gemm full=g;
    full.M=m0+128;
    gemma_geglu_epilogue<128>(full,acc,m0,n0,wm,wn,lane,smem);
}
