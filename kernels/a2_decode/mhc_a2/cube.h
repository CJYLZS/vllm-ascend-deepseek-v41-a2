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
template<uint32_t L1B_OFF = 131072u>
__aicore__ inline void load_cube_w_at(GM_ADDR W) {
    auto l1b=LocalTensor<float>(TPosition::B1,L1B_OFF,32768);
    Nd2NzParams p{};
    p.ndNum=1; p.nValue=24; p.dValue=MIX_K;
    p.srcNdMatrixStride=1; p.srcDValue=4*H;
    p.dstNzC0Stride=32; p.dstNzNStride=1; p.dstNzMatrixStride=1;
    DataCopy(l1b,gm<float>(W)[GetBlockIdx()*MIX_K],p);
}

template<uint32_t L1B_OFF = 131072u>
__aicore__ inline void preload_b_at() {
    auto l1b=LocalTensor<float>(TPosition::B1,L1B_OFF,32768);
    auto b=LocalTensor<float>(TPosition::B2,0,16384);
    LoadData2DParams ld{};
    ld.startIndex=0; ld.repeatTimes=128; ld.srcStride=1; ld.dstGap=0;
    fence<HardEvent::MTE2_MTE1>();
    LoadData(b,l1b,ld);
}

__aicore__ inline void preload_b() { preload_b_at<131072u>(); }

template<int STEPK, bool SEPARATE, int SQK=STEPK, bool PACK=false, bool PRELOAD=false, uint32_t L1B_OFF = 131072u>
__aicore__ inline void project(GM_ADDR TMP,int n, int bid=GetBlockIdx()) {
    static_assert(512%STEPK==0 && 1024%SQK==0);
    auto l1a=LocalTensor<float>(TPosition::A1,0,16384);
    auto l1b=LocalTensor<float>(TPosition::B1,L1B_OFF,32768);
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

// ---- R8 P0: Fused Router Gate (BF16 [n, 5120] x BF16 [384, 5120]^T -> FP32 [n, 384]) ----
// Runs on AIC 0..11 (32 columns/core). Zero extra HBM: reads ND gate weight directly
// via Nd2Nz into B1 [192 KiB, 512 KiB). Each 16x16 fractal in zN of [N, K] is already
// in (K/16, N/16, 16(N), 16(K)) order matching L0B nZ of [K, N] (ifTranspose=false).
constexpr int GATE_H = 5120;
constexpr int GATE_E = 384;
constexpr int GATE_W = 32;
constexpr int GATE_D = 512;
#ifndef MHC_GATE_L2_CACHE
#define MHC_GATE_L2_CACHE 1
#endif
constexpr uint32_t GATE_B1_OFF = 192u * 1024u;
constexpr int GATE_LO_K = 1024;
constexpr uint32_t GATE_HI_B1_OFF = GATE_B1_OFF + GATE_W * GATE_LO_K * sizeof(bfloat16_t);
static_assert(GATE_B1_OFF + GATE_W * GATE_H * sizeof(bfloat16_t) == 512u * 1024u);
static_assert(GATE_HI_B1_OFF == 256u * 1024u);

__aicore__ inline void gate_preload_w_range(GM_ADDR WG, int bid, uint32_t b1_off, int k0, int klen) {
    if (bid >= 12) return;
    auto b1 = LocalTensor<bfloat16_t>(TPosition::B1, b1_off, GATE_W * klen);
    auto src = gm<bfloat16_t>(WG)[bid * GATE_W * GATE_H + k0];
#if !MHC_GATE_L2_CACHE
    src.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
#endif
    Nd2NzParams p{};
    p.ndNum = 1;
    p.nValue = GATE_W;
    p.dValue = klen;
    p.srcNdMatrixStride = 0;
    p.srcDValue = GATE_H;
    p.dstNzC0Stride = GATE_W;
    p.dstNzNStride = 1;
    p.dstNzMatrixStride = 0;
    DataCopy(b1, src, p);
}

// V7 fast_q_gate: L1B is shifted to [64..192 KiB), disjoint from gate_b1 [192..512 KiB).
// Runs in Phase 1 concurrently with AIV post_collapse (no PipeBarrier needed before MTE2).
__aicore__ inline void gate_preload_w_full(GM_ADDR WG, int bid) {
    gate_preload_w_range(WG, bid, GATE_B1_OFF, 0, GATE_H);
}

// V7 tiled_q_gate: [256..512 KiB) is untouched by l1a [0..128 KiB) and l1b [128..256 KiB).
// Load the upper 80% (K=1024..5120, 256 KiB) in Phase 1 behind run_post_collapse_tiled.
__aicore__ inline void gate_preload_w_hi(GM_ADDR WG, int bid) {
    gate_preload_w_range(WG, bid, GATE_HI_B1_OFF, GATE_LO_K, GATE_H - GATE_LO_K);
}

// V7 tiled_q_gate: load remaining 20% (K=0..1024, 64 KiB) into [192..256 KiB) after last tile.
__aicore__ inline void gate_preload_w_lo(GM_ADDR WG, int bid) {
    if (bid >= 12) return;
    PipeBarrier<PIPE_ALL>();
    gate_preload_w_range(WG, bid, GATE_B1_OFF, 0, GATE_LO_K);
    fence<HardEvent::MTE2_MTE1>();
}

__aicore__ inline void gate_preload_w(GM_ADDR WG, int bid) {
    if (bid >= 12) return;
    PipeBarrier<PIPE_ALL>();
    gate_preload_w_range(WG, bid, GATE_B1_OFF, 0, GATE_H);
    fence<HardEvent::MTE2_MTE1>();
}

// Issue one [mr, GATE_KC] BF16 tile of Y into A1 bank (size 32*1024*2B = 64 KiB).
constexpr int GATE_KC = 1024;
constexpr int GATE_NCH = GATE_H / GATE_KC; // 5
static_assert(2 * 32 * GATE_KC * sizeof(bfloat16_t) <= GATE_B1_OFF);

__aicore__ inline void gate_issue_a1_32(GM_ADDR Y, int r0, int mr, int ch, int bank) {
    auto a1 = LocalTensor<bfloat16_t>(TPosition::A1, bank * 65536u, 32 * GATE_KC);
    Nd2NzParams py{};
    py.ndNum = 1;
    py.nValue = mr;
    py.dValue = GATE_KC;
    py.srcNdMatrixStride = 0;
    py.srcDValue = GATE_H;
    py.dstNzC0Stride = 32;
    py.dstNzNStride = 1;
    py.dstNzMatrixStride = 0;
    DataCopy(a1, gm<bfloat16_t>(Y)[r0 * GATE_H + ch * GATE_KC], py);
    SetFlag<HardEvent::MTE2_MTE1>(bank ? EVENT_ID1 : EVENT_ID0);
}

__aicore__ inline void gate_project(GM_ADDR Y, GM_ADDR LOGITS, int n, int bid) {
    if (bid >= 12) return;
    auto b1 = LocalTensor<bfloat16_t>(TPosition::B1, GATE_B1_OFF, GATE_W * GATE_H);
    auto b2 = LocalTensor<bfloat16_t>(TPosition::B2, 0, 2 * GATE_W * GATE_D);

    LoadData2DParams lb{};
    lb.startIndex = 0;
    lb.repeatTimes = (GATE_W * GATE_D) / 256;
    lb.srcStride = 1;
    lb.sid = 0;
    lb.dstGap = 0;
    lb.ifTranspose = false;
    lb.addrMode = 0;

    if (n <= 16) {
        // Fast single-tile path for M<=16 (M=6 decode): single A1 load, pipelined L0, no PIPE_M barrier.
        auto a1 = LocalTensor<bfloat16_t>(TPosition::A1, 0, 16 * GATE_H);
        auto a2 = LocalTensor<bfloat16_t>(TPosition::A2, 0, 2 * 16 * GATE_D);
        auto c = LocalTensor<float>(TPosition::CO1, 0, 16 * GATE_W);
        LoadData2DParams la{};
        la.startIndex = 0; la.repeatTimes = GATE_D / 16; la.srcStride = 1;
        la.sid = 0; la.dstGap = 0; la.ifTranspose = false; la.addrMode = 0;
        Nd2NzParams py{};
        py.ndNum = 1; py.nValue = n; py.dValue = GATE_H; py.srcNdMatrixStride = 0;
        py.srcDValue = GATE_H; py.dstNzC0Stride = 16; py.dstNzNStride = 1; py.dstNzMatrixStride = 0;
        DataCopy(a1, gm<bfloat16_t>(Y), py);
        fence<HardEvent::MTE2_MTE1>();
        SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
        for (int s = 0; s < GATE_H / GATE_D; ++s) {
            const int k = s * GATE_D;
            const int slot = s & 1;
            const auto ev = slot ? EVENT_ID1 : EVENT_ID0;
            WaitFlag<HardEvent::M_MTE1>(ev);
            LoadData(a2[slot * 16 * GATE_D], a1[k * 16], la);
            LoadData(b2[slot * GATE_W * GATE_D], b1[k * GATE_W], lb);
            SetFlag<HardEvent::MTE1_M>(ev);
            WaitFlag<HardEvent::MTE1_M>(ev);
            MmadParams mm{};
            mm.m = 16; mm.n = GATE_W; mm.k = GATE_D;
            mm.cmatrixInitVal = (s == 0); mm.cmatrixSource = false; mm.unitFlag = 0;
            Mmad(c, a2[slot * 16 * GATE_D], b2[slot * GATE_W * GATE_D], mm);
            PipeBarrier<PIPE_M>();
            SetFlag<HardEvent::M_MTE1>(ev);
        }
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
        fence<HardEvent::M_FIX>();
        DataCopyCO12DstParams out{};
        out.nSize = GATE_W; out.mSize = n; out.quantPre = QuantMode_t::NoQuant;
        out.nz2ndEn = true; out.dstStride = GATE_E; out.srcStride = 16; out.unitFlag = 0;
        SetFixpipeNz2ndFlag(1, 1, 1);
        DataCopy(gm<float>(LOGITS)[bid * GATE_W], c, out);
        return;
    }

    // Double-buffered A1 (2x64 KiB, M=32xK=1024), L0A/L0B (2x32x512), CO1 (2x32x32).
    auto a2 = LocalTensor<bfloat16_t>(TPosition::A2, 0, 2 * 32 * GATE_D);
    auto c_all = LocalTensor<float>(TPosition::CO1, 0, 2 * 32 * GATE_W);
    LoadData2DParams la{};
    la.startIndex = 0; la.repeatTimes = GATE_D / 16; la.srcStride = 2;
    la.sid = 0; la.dstGap = 0; la.ifTranspose = false; la.addrMode = 0;

    const int n_rb = (n + 31) / 32;
    const int total_t = n_rb * GATE_NCH;
    SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
    SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
    SetFlag<HardEvent::FIX_M>(EVENT_ID0);
    SetFlag<HardEvent::FIX_M>(EVENT_ID1);

    gate_issue_a1_32(Y, 0, (n < 32 ? n : 32), 0, 0);
    if (total_t > 1) {
        const int rb1 = 1 / GATE_NCH;
        const int ch1 = 1 % GATE_NCH;
        const int r01 = rb1 * 32;
        const int mr1 = (n - r01 < 32) ? (n - r01) : 32;
        gate_issue_a1_32(Y, r01, mr1, ch1, 1);
    }

    int l0_slot = 0;
    for (int t = 0; t < total_t; ++t) {
        const int rb = t / GATE_NCH;
        const int ch = t % GATE_NCH;
        const int r0 = rb * 32;
        const int mr = (n - r0 < 32) ? (n - r0) : 32;
        const int bank = t & 1;
        const auto ev_a = bank ? EVENT_ID1 : EVENT_ID0;
        const auto ev_r = (rb & 1) ? EVENT_ID1 : EVENT_ID0;
        auto a1 = LocalTensor<bfloat16_t>(TPosition::A1, bank * 65536u, 32 * GATE_KC);
        auto c = c_all[(rb & 1) * (32 * GATE_W)];

        WaitFlag<HardEvent::MTE2_MTE1>(ev_a);
        if (ch == 0) WaitFlag<HardEvent::FIX_M>(ev_r);
        for (int sub = 0; sub < 2; ++sub) {
            const int k_sub = sub * GATE_D;
            const int k_abs = ch * GATE_KC + k_sub;
            const auto ev_l = l0_slot ? EVENT_ID1 : EVENT_ID0;
            WaitFlag<HardEvent::M_MTE1>(ev_l);
            LoadData(a2[l0_slot * 32 * GATE_D], a1[k_sub * 32], la);
            LoadData(a2[l0_slot * 32 * GATE_D + 16 * GATE_D], a1[k_sub * 32 + 256], la);
            LoadData(b2[l0_slot * GATE_W * GATE_D], b1[k_abs * GATE_W], lb);
            SetFlag<HardEvent::MTE1_M>(ev_l);
            WaitFlag<HardEvent::MTE1_M>(ev_l);
            MmadParams mm{};
            mm.m = 32; mm.n = GATE_W; mm.k = GATE_D;
            mm.cmatrixInitVal = (ch == 0 && sub == 0);
            mm.cmatrixSource = false; mm.unitFlag = 0;
            Mmad(c, a2[l0_slot * 32 * GATE_D], b2[l0_slot * GATE_W * GATE_D], mm);
            PipeBarrier<PIPE_M>();
            SetFlag<HardEvent::M_MTE1>(ev_l);
            l0_slot ^= 1;
        }
        if (t + 2 < total_t) {
            SetFlag<HardEvent::MTE1_MTE2>(ev_a);
            WaitFlag<HardEvent::MTE1_MTE2>(ev_a);
            const int nt = t + 2;
            const int nrb = nt / GATE_NCH;
            const int nch = nt % GATE_NCH;
            const int nr0 = nrb * 32;
            const int nmr = (n - nr0 < 32) ? (n - nr0) : 32;
            gate_issue_a1_32(Y, nr0, nmr, nch, bank);
        }
        if (ch == GATE_NCH - 1) {
            SetFlag<HardEvent::M_FIX>(ev_r);
            WaitFlag<HardEvent::M_FIX>(ev_r);
            DataCopyCO12DstParams out{};
            out.nSize = GATE_W; out.mSize = mr; out.quantPre = QuantMode_t::NoQuant;
            out.nz2ndEn = true; out.dstStride = GATE_E; out.srcStride = 32; out.unitFlag = 0;
            SetFixpipeNz2ndFlag(1, 1, 1);
            DataCopy(gm<float>(LOGITS)[r0 * GATE_E + bid * GATE_W], c, out);
            SetFlag<HardEvent::FIX_M>(ev_r);
        }
    }
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
    WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
    WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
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
