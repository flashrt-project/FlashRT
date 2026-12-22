// SPDX-License-Identifier: Apache-2.0
// Vectorized FP8 tile. Include inside namespace pi05_mega_tiles after defining P_SMEM.
template <int KIND>
__device__ __forceinline__ void mma_f8k(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    if (KIND == 0)
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    else
        asm volatile("mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// D[M,N] (BF16) = epi(A[M,K] FP8 x B[N,K]^T FP8). The K/V projection uses 32x64 tiles with four stages.
template <int KIND, int BN=64, bool ApplyRope=false, int BM=128, int WM=4, int ST=4>
__device__ __forceinline__ void fp8_tile(const uint8_t* A, const uint8_t* B, __nv_bfloat16* D, const float* sa, const float* sb,
                                         int M, int N, int K, int tm, int tn, int emode, uint8_t* smem,
                                         const __nv_bfloat16* rope=nullptr, __nv_bfloat16* kc=nullptr,
                                         __nv_bfloat16* vc=nullptr) {
    constexpr int WN = 8 / WM, MI = BM / WM / 16, NI = BN / WN / 8, STAGE = (BM + BN) * 64;
    static_assert(BM % (WM*16) == 0 && BN % (WN*16) == 0);
    static_assert(BM*BN % 2048 == 0 && ST*STAGE <= P_SMEM);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm0 = (warp / WN) * (BM / WM), wn0 = (warp % WN) * (BN / WN);
    const int m0 = tm * BM, n0 = tn * BN, KT = K / 64;
    const uint32_t sbase = s_u32(smem);
    const unsigned aoff=swz(wm0+(lane&15),lane>>4);
    const unsigned boff=swz(wn0+(lane&7)+((lane>>4)<<3),(lane>>3)&1);
    auto load = [&](int slot, int kt) {
        const uint32_t s_a = sbase + slot * STAGE, s_b = s_a + BM * 64;
        for (int id = tid; id < BM * 4; id += 256) {
            const int r = id >> 2, c = id & 3, gr = m0 + r;
            cpa16(s_a + swz(r, c), A + static_cast<size_t>(gr < M ? gr : 0) * K + kt * 64 + c * 16, gr < M);
        }
        for (int id = tid; id < BN * 4; id += 256) {
            const int r = id >> 2, c = id & 3;
            cpa16(s_b + swz(r, c), B + static_cast<size_t>(n0 + r) * K + kt * 64 + c * 16, true);
        }
    };
    float acc[MI][NI][4] = {};
    for (int s = 0; s < ST - 1; ++s) { if (s < KT) load(s, s); cp_commit(); }
#pragma unroll 4
    for (int kt = 0; kt < KT; ++kt) {
        cp_wait<ST - 2>();
        __syncthreads();
        if (kt + ST - 1 < KT) load((kt + ST - 1) % ST, kt + ST - 1);
        cp_commit();
        const uint32_t s_a = sbase + (kt % ST) * STAGE, s_b = s_a + BM * 64;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            uint32_t a[MI][4], b[NI][2];
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) ldsm4(a[mi][0], a[mi][1], a[mi][2], a[mi][3], s_a + (aoff ^ (s*32)) + mi*1024);
#pragma unroll
            for (int nj = 0; nj < NI / 2; ++nj)
                ldsm4(b[2 * nj][0], b[2 * nj][1], b[2 * nj + 1][0], b[2 * nj + 1][1],
                      s_b + (boff ^ (s*32)) + nj*1024);
#pragma unroll
            for (int mi = 0; mi < MI; ++mi)
#pragma unroll
                for (int j = 0; j < NI; ++j) mma_f8k<KIND>(acc[mi][j], a[mi], b[j][0], b[j][1]);
        }
    }
    cp_wait<0>();
    __syncthreads();
    const float A_ = *sa, B_ = *sb, AB = A_ * B_;
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int j = 0; j < NI; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = m0 + wm0 + mi * 16 + (lane >> 2) + h * 8, c = n0 + wn0 + j * 8 + (lane & 3) * 2;
                if (r >= M) continue;
                float v[2];
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const float x = acc[mi][j][2 * h + e];
                    v[e] = emode == 0 ? AB * x : emode == 1 ? (x * A_) * B_ : (x * B_) * A_;
                }
                // Each fragment owns a complete, aligned even/odd pair.
                // Round the FP8 projection to BF16 before applying RoPE,
                // exactly as if the full QKV tensor had been materialized.
                const uint32_t pair = pack_bf2(v[0], v[1]);
                // A warp covers eight lines of four consecutive pairs.
                // Four pairs of pitch padding keep the bank numbers distinct.
                reinterpret_cast<uint32_t*>(smem)[(r-m0)*(BN/2+4)+(c-n0)/2]=pair;
            }
    __syncthreads();
    constexpr int ld=BN/8+1;
    // One CTA covers a whole multiple of 8 even/odd pairs. A tile is
    // wholly within Q, K or V and cannot span a 256-wide head boundary.
#pragma unroll
    for (int idx=0;idx<BM*BN/8/256;++idx) {
        const int item=tid+idx*256, rr=item/(BN/8), vec=item%(BN/8);
        const int r=m0+rr,c=n0+vec*8;
        if (r>=M) continue;
        uint4 packed=reinterpret_cast<const uint4*>(smem)[rr*ld+vec];
        __nv_bfloat16* dst;
        if constexpr (ApplyRope) {
            if(n0<2304) {
                const uint4 trig=*reinterpret_cast<const uint4*>(rope+r*256+(c&255));
                uint32_t* pairs=reinterpret_cast<uint32_t*>(&packed);
                const uint32_t* cs=reinterpret_cast<const uint32_t*>(&trig);
#pragma unroll
                for(int k=0;k<4;k++) {
                    const auto q=bf2(pairs[k]),w=bf2(cs[k]);
                    pairs[k]=pack_bf2(q.x*w.x-q.y*w.y,q.y*w.x+q.x*w.y);
                }
                dst=n0<2048 ? D+r*2048+c : kc+r*256+(c-2048);
            } else dst=vc+r*256+(c-2304);
        } else dst=D+static_cast<size_t>(r)*N+c;
        *reinterpret_cast<uint4*>(dst)=packed;
    }
}
