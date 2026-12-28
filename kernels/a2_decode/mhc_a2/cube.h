#pragma once
#include "basic.h"
struct HcPreTilingData;
#include "hc_pre_cube_compute.h"

#ifndef MHC_TILE_M
#define MHC_TILE_M 64
#endif

namespace {
constexpr int TILE_M = MHC_TILE_M;
constexpr int SQ_PARTS = 20 * 256;

__aicore__ inline int sq_offset(int n) { return n*(OFF+K); }
__aicore__ inline int raw_offset(int n) { return sq_offset(n)+SQ_PARTS; }
__aicore__ inline int stat_offset(int n) { return raw_offset(n)+n*(H/2); }

// The installed header is used for comparison only. Keep the original
// x^2 and XW^T in separate L0C tiles and preserve the two precision modes.
__aicore__ inline void original_cube(GM_ADDR TMP, GM_ADDR W, int n, int bid=GetBlockIdx()) {
    const uint64_t t = bid, k = t*MIX_K;
    auto x = gm<float>(TMP)[n*OFF+k];
    HcPre::MmParams p{static_cast<uint64_t>(n),MIX_K,24,MIX_K,k,24,K,32,K,true,true};
    TPipe pipe;
    HcPre::HcCubeCompute<false> engine;
    engine.Init(x,gm<float>(W),&pipe);
    engine.WaitBL1Mte1ToMte2Flag();
    engine.CopyInB1(0,k,MIX_K,p);
    engine.ComputeDecode(x,x,gm<float>(TMP)[sq_offset(n)+t*256],gm<float>(TMP)[t*n*32],
                         p,false,false,0,0);
    engine.SetBL1Mte1ToMte2Flag();
    engine.End();
}

// On split projections, the first 64 KiB tile does not depend on X.
// It can reach L0B while AIVs are still rounding post and collapse.
__aicore__ inline void preload_b() {
    auto l1b=LocalTensor<float>(TPosition::B1,131072,32768);
    auto b=LocalTensor<float>(TPosition::B2,0,16384);
    LoadData2DParams ld{};
    ld.startIndex=0; ld.repeatTimes=128; ld.srcStride=1; ld.dstGap=0;
    fence<HardEvent::MTE2_MTE1>();
    LoadData(b,l1b,ld);
}

template<int STEPK, bool SEPARATE, int SQK=STEPK, bool PACK=false, bool PRELOAD=false>
__aicore__ inline void project(GM_ADDR TMP,int n, int bid=GetBlockIdx()) {
    static_assert(512%STEPK==0 && 1024%SQK==0);
    auto l1a=LocalTensor<float>(TPosition::A1,0,16384);
    auto l1b=LocalTensor<float>(TPosition::B1,131072,32768);
    auto a=LocalTensor<float>(TPosition::A2,0,16384);
    auto b=LocalTensor<float>(TPosition::B2,0,16384);
    auto c=LocalTensor<float>(TPosition::CO1,0,768);
    auto x=gm<float>(TMP)[n*OFF+bid*MIX_K];
    Nd2NzParams p{};
    p.ndNum=1; p.nValue=n; p.dValue=MIX_K; p.srcNdMatrixStride=1;
    p.srcDValue=K; p.dstNzC0Stride=16; p.dstNzNStride=1; p.dstNzMatrixStride=1;
    DataCopy(l1a,x,p);
    if constexpr(!SEPARATE) {
        p.dstNzC0Stride=32;
        DataCopy(l1b[24*8],x,p);
    }
    fence<HardEvent::MTE2_MTE1>();
    LoadData2DParams ld{};
    ld.startIndex=0; ld.repeatTimes=128; ld.srcStride=1; ld.dstGap=0;
    LoadData(a,l1a,ld);
    SetHF32TransMode(1);
    SetHF32Mode(1);
    #pragma unroll
    for(int i=0;i<2;++i) {
        if(i>0) fence<HardEvent::M_MTE1>();
        if(!PRELOAD || i>0) LoadData(b,l1b[i*16384],ld);
        fence<HardEvent::MTE1_M>();
        for(int j=0;j<512;j+=STEPK) {
            MmadParams mm;
            mm.m=16; mm.n=SEPARATE ? 24 : 32; mm.k=STEPK;
            mm.cmatrixInitVal=(i==0 && j==0);
            mm.cmatrixSource=false;
            mm.unitFlag=0;
            Mmad(c,a[i*8192+j*16],b[j*32],mm);
            if constexpr(STEPK<512) PipeBarrier<PIPE_M>();
        }
    }
    SetHF32Mode(0);
    if constexpr(SEPARATE) {
        fence<HardEvent::M_MTE1>();
        LoadData(b,l1a,ld);
        fence<HardEvent::MTE1_M>();
        for(int j=0;j<MIX_K;j+=SQK) {
            MmadParams mm;
            mm.m=16; mm.n=16; mm.k=SQK;
            mm.cmatrixInitVal=(j==0);
            mm.cmatrixSource=false;
            mm.unitFlag=0;
            Mmad(c[512],a[j*16],b[j*16],mm);
            if constexpr(SQK<512) PipeBarrier<PIPE_M>();
        }
    }
    fence<HardEvent::M_FIX>();
    DataCopyCO12DstParams out{};
    out.nSize=SEPARATE ? 24 : 32; out.mSize=n; out.quantPre=QuantMode_t::NoQuant;
    out.nz2ndEn=true; out.dstStride=32; out.srcStride=16;
    out.unitFlag=0;
    SetFixpipeNz2ndFlag(1,1,1);
    DataCopy(gm<float>(TMP)[bid*n*32],c,out);
    if constexpr(SEPARATE) {
        if constexpr(PACK) {
            // Only rows/columns 0..5 are consumed. Keep the row stride at
            // 32, so the vector stage can reduce both projections at once.
            out.nSize=8;
            DataCopy(gm<float>(TMP)[bid*n*32+24],c[512],out);
        } else {
            out.mSize=n; out.nSize=16; out.dstStride=16; out.nz2ndEn=false;
            DataCopy(gm<float>(TMP)[sq_offset(n)+bid*256],c[512],out);
        }
    }
}

// Tiled projection for M>6 (Stage 2). Mirrors project<512,true,1024,true,PRELOAD>
// exactly (same Mmad shapes/order, packed store) but with tile-local buffers:
//   XF   : token-major FP32 tile buffer, token*K + bid*MIX_K (+ row0*K)
//   PROJ : bid*TILE_M*32 + row*32 packed layout (24 logits + 8 packed sq cols)
// Weights for this bid's K-tile must already be resident in L1B (load_cube_w).
// PRELOAD=true only for the very first row-tile (first half preloaded in L0B).
template<bool PRELOAD=false>
__aicore__ inline void project_tile(GM_ADDR XF, GM_ADDR PROJ, GM_ADDR SQ, int tc, int row0, int bid=GetBlockIdx()) {
    // Sequential row-tile reuse of L0A/L0B/L1A on this core: drain the prior
    // call's M/MTE1/FIX work before overwriting L1A and reloading L0A/L0B
    // (otherwise L0A read/write conflict faults / stale tiles).
    PipeBarrier<PIPE_ALL>();
    const int rows = (tc - row0 < 16) ? (tc - row0) : 16;
    auto l1a=LocalTensor<float>(TPosition::A1,0,16384);
    auto l1b=LocalTensor<float>(TPosition::B1,131072,32768);
    auto a=LocalTensor<float>(TPosition::A2,0,16384);
    auto b=LocalTensor<float>(TPosition::B2,0,16384);
    auto c=LocalTensor<float>(TPosition::CO1,0,768);
    auto x=gm<float>(XF)[row0*K + bid*MIX_K];
    Nd2NzParams p{};
    p.ndNum=1; p.nValue=rows; p.dValue=MIX_K; p.srcNdMatrixStride=1;
    p.srcDValue=K; p.dstNzC0Stride=16; p.dstNzNStride=1; p.dstNzMatrixStride=1;
    DataCopy(l1a,x,p);
    fence<HardEvent::MTE2_MTE1>();
    LoadData2DParams ld{};
    ld.startIndex=0; ld.repeatTimes=128; ld.srcStride=1; ld.dstGap=0;
    LoadData(a,l1a,ld);
    SetHF32TransMode(1);
    SetHF32Mode(1);
    #pragma unroll
    for(int i=0;i<2;++i) {
        if(i>0) fence<HardEvent::M_MTE1>();
        if(!PRELOAD || i>0) LoadData(b,l1b[i*16384],ld);
        fence<HardEvent::MTE1_M>();
        MmadParams mm;
        mm.m=16; mm.n=24; mm.k=512;
        mm.cmatrixInitVal=(i==0);
        mm.cmatrixSource=false;
        mm.unitFlag=0;
        Mmad(c,a[i*8192],b,mm);
    }
    SetHF32Mode(0);
    fence<HardEvent::M_MTE1>();
    LoadData(b,l1a,ld);
    fence<HardEvent::MTE1_M>();
    {
        MmadParams mm;
        mm.m=16; mm.n=16; mm.k=1024;
        mm.cmatrixInitVal=true;
        mm.cmatrixSource=false;
        mm.unitFlag=0;
        Mmad(c[512],a,b,mm);
    }
    fence<HardEvent::M_FIX>();
    DataCopyCO12DstParams out{};
    out.nSize=24; out.mSize=rows; out.quantPre=QuantMode_t::NoQuant;
    out.nz2ndEn=true; out.dstStride=32; out.srcStride=16;
    out.unitFlag=0;
    SetFixpipeNz2ndFlag(1,1,1);
    DataCopy(gm<float>(PROJ)[bid*TILE_M*32 + row0*32],c,out);
    // Full 16-col sq block to SQ buffer (row stride 32 floats, same store
    // semantics as the proj store). finish_tile reads the diagonal
    // Gram[t][t] per bid; the M<=6 packed 8-col layout cannot hold diag t>=8.
    out.nSize=16;
    DataCopy(gm<float>(SQ)[bid*TILE_M*32 + row0*32],c[512],out);
}


// Double-buffered L1A row-tile pipeline for project_tile (P0a V5).
// L1A uses two 64 KiB banks [0, 65536) and [65536, 131072) right below L1B (131072).
// Prefetches row0+16 from GM into opposite L1A bank while AIC executes Mmad+Fixpipe.
// Identical Mmad shapes/order/HF32 mode -> 100% bitwise exact vs project_tile.
__aicore__ inline void issue_l1a_tile(GM_ADDR XF, int tc, int bid, int rt, int bank) {
    const int row0 = rt * 16;
    const int rows = (tc - row0 < 16) ? (tc - row0) : 16;
    auto l1a = LocalTensor<float>(TPosition::A1, bank * 65536u, 16384);
    auto x = gm<float>(XF)[row0 * K + bid * MIX_K];
    Nd2NzParams p{};
    p.ndNum = 1; p.nValue = rows; p.dValue = MIX_K; p.srcNdMatrixStride = 1;
    p.srcDValue = K; p.dstNzC0Stride = 16; p.dstNzNStride = 1; p.dstNzMatrixStride = 1;
    DataCopy(l1a, x, p);
    if (bank == 0) SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
    else SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
}

__aicore__ inline void project_tile_piped(GM_ADDR XF, GM_ADDR PROJ, GM_ADDR SQ, int tc,
                                          int bid, bool first_tile_preload) {
    auto l1b = LocalTensor<float>(TPosition::B1, 131072, 32768);
    auto a = LocalTensor<float>(TPosition::A2, 0, 16384);
    auto b = LocalTensor<float>(TPosition::B2, 0, 16384);
    auto c = LocalTensor<float>(TPosition::CO1, 0, 768);

    const int n_rt = (tc + 15) / 16;
    if (n_rt <= 0) return;

    LoadData2DParams ld{};
    ld.startIndex = 0; ld.repeatTimes = 128; ld.srcStride = 1; ld.dstGap = 0;

    // Ensure prior tile's M/MTE1/FIX work finished before touching L0A/L0B/L1A.
    PipeBarrier<PIPE_ALL>();
    issue_l1a_tile(XF, tc, bid, 0, 0);
    if (n_rt > 1) issue_l1a_tile(XF, tc, bid, 1, 1);

    for (int rt = 0; rt < n_rt; ++rt) {
        const int bank = rt & 1;
        const int row0 = rt * 16;
        const int rows = (tc - row0 < 16) ? (tc - row0) : 16;
        auto l1a = LocalTensor<float>(TPosition::A1, bank * 65536u, 16384);
        const bool preload = first_tile_preload && (rt == 0);

        if (rt > 0) {
            // Drain previous row-tile's FIX read of c & M read of L0A/L0B.
            fence<HardEvent::FIX_M>();
            fence<HardEvent::M_MTE1>();
        }
        if (bank == 0) WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        else WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);

        LoadData(a, l1a, ld);
        // After LoadData reads l1a into L0A (for both HF32 and sq reuse below!),
        // keep l1a intact until sq's LoadData(b, l1a, ld) finishes.
        SetHF32TransMode(1);
        SetHF32Mode(1);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (i > 0) fence<HardEvent::M_MTE1>();
            if (!preload || i > 0) LoadData(b, l1b[i * 16384], ld);
            fence<HardEvent::MTE1_M>();
            MmadParams mm;
            mm.m = 16; mm.n = 24; mm.k = 512;
            mm.cmatrixInitVal = (i == 0);
            mm.cmatrixSource = false;
            mm.unitFlag = 0;
            Mmad(c, a[i * 8192], b, mm);
        }
        SetHF32Mode(0);
        fence<HardEvent::M_MTE1>();
        LoadData(b, l1a, ld);
        // l1a is fully read by MTE1 now; release bank for rt+2 prefetch.
        if (rt + 2 < n_rt) {
            if (bank == 0) SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            else SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        }
        fence<HardEvent::MTE1_M>();
        {
            MmadParams mm;
            mm.m = 16; mm.n = 16; mm.k = 1024;
            mm.cmatrixInitVal = true;
            mm.cmatrixSource = false;
            mm.unitFlag = 0;
            Mmad(c[512], a, b, mm);
        }
        fence<HardEvent::M_FIX>();
        DataCopyCO12DstParams out{};
        out.nSize = 24; out.mSize = rows; out.quantPre = QuantMode_t::NoQuant;
        out.nz2ndEn = true; out.dstStride = 32; out.srcStride = 16;
        out.unitFlag = 0;
        SetFixpipeNz2ndFlag(1, 1, 1);
        DataCopy(gm<float>(PROJ)[bid * TILE_M * 32 + row0 * 32], c, out);
        out.nSize = 16;
        DataCopy(gm<float>(SQ)[bid * TILE_M * 32 + row0 * 32], c[512], out);
        if (rt + 2 < n_rt) {
            if (bank == 0) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            else WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
            issue_l1a_tile(XF, tc, bid, rt + 2, bank);
        }
    }
}

__aicore__ inline void cube_dispatch(GM_ADDR tmp, GM_ADDR w, int n, int projection, bool preload=false) {
    if(preload && projection==4) { project<512,true,1024,true,true>(tmp,n); return; }
    switch (projection) {
        case 0: project<512,false>(tmp,n); break;
        case 1: project<512,true>(tmp,n); break;
        case 2: project<32,false>(tmp,n); break;
        case 3: project<32,true>(tmp,n); break;
        case 4: project<512,true,1024,true>(tmp,n); break;
        case 5: project<512,true,512,true>(tmp,n); break;
        case 6: project<512,true,32>(tmp,n); break;
        default: original_cube(tmp,w,n);
    }
}
__aicore__ inline bool separate_square(int p) { return p==1 || p==3 || p==6 || p==7; }
}
