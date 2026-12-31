#pragma once
#include "stages.h"
namespace {
__aicore__ inline void prepare_mixer(GM_ADDR SCALE,GM_ADDR BASE,int task) {
    auto base=ub<float>(6144,24);
    auto scale=ub<float>(6272,8);
    auto rm=ub<float>(6400,256);
    auto ind=ub<uint32_t>(9216,32);
    DataCopy(base,gm<float>(BASE),24);
    DataCopyPad(scale,gm<float>(SCALE),DataCopyExtParams{1,12,0,0,0},
                DataCopyPadExtParams<float>{false,0,0,0.f});
    if(task==0) {
        #pragma unroll
        for(int i=0;i<32;++i) ind.SetValue(i,4*((i/8)*4+i%4));
    } else {
        #pragma unroll
        for(int i=0;i<8;++i) ind.SetValue(i,4*((task-1)*4+i%4));
    }
    fence<HardEvent::S_V>();
    fence<HardEvent::MTE2_V>();
    Brcb(rm[128],scale,1,{1,8});
    Duplicate(rm[64],1.0f,32);
    vbar();
}
__aicore__ inline void prepare_gamma(GM_ADDR gamma) {
    auto gb=ub<B>(12288,H);
    auto gf=ub<float>(49152,H);
    DataCopy(gb,gm<B>(gamma),H);
    fence<HardEvent::MTE2_V>();
    Cast(gf,gb,RoundMode::CAST_NONE,H);
}
__aicore__ inline void col_norm_fast(LocalTensor<float> mm, LocalTensor<float> aa, float eps) {
    Add(aa[16],mm,mm[8],8);
    Add(aa[24],mm[16],mm[24],8);
    vbar();
    Add(aa[16],aa[16],aa[24],8); vbar();
    Adds(aa[16],aa[16],eps,8); vbar();
    Div(mm,mm,aa[16],32,1,BinaryRepeatParams{1,1,0,8,8,0}); vbar();
}
__aicore__ inline void finish(GM_ADDR TMP,GM_ADDR SCALE,GM_ADDR BASE,GM_ADDR PRE,
    GM_ADDR POST,GM_ADDR COMB,int n,float ne,float he,int iters,int id,bool split,bool specialize=false,bool prefetched=false) {
    int t=id%n, task=id/n;
    auto z=ub<float>(0,20*32);
    auto base=ub<float>(6144,24);
    auto scale=ub<float>(6272,8);
    auto rm=ub<float>(6400,256);
    auto m=ub<float>(8192,32);
    auto a=ub<float>(8448,128);
    auto ind=ub<uint32_t>(9216,32);
    if(split) {
        // Assemble the first 8 entries of each tile's t-th row of XX^T
        // after the 24 XW^T logits, to reduce both in a single vector Add.
        DataCopy(z,gm<float>(TMP)[t*32],DataCopyParams{20,3,static_cast<uint16_t>(n*4-3),1});
        DataCopy(z[24],gm<float>(TMP)[sq_offset(n)+t*16],DataCopyParams{20,1,31,3});
    } else {
        DataCopy(z,gm<float>(TMP)[t*32],DataCopyParams{20,4,static_cast<uint16_t>((n-1)*4),0});
    }
    if(!prefetched) prepare_mixer(SCALE,BASE,task);
    fence<HardEvent::MTE2_V>();
    #pragma unroll
    for(int k=0;k<10;++k) Add(z[k*32],z[k*32],z[(k+10)*32],32);
    vbar();
    #pragma unroll
    for(int k=0;k<5;++k) Add(z[k*32],z[k*32],z[(k+5)*32],32);
    vbar();
    Add(z[0],z[0],z[2*32],32);
    Add(z[32],z[32],z[3*32],32);
    vbar();
    Add(z[0],z[0],z[4*32],32);
    vbar();
    Add(z[0],z[0],z[32],32);
    vbar();
    Brcb(rm,z[24],1,{1,8});
    vbar();
    Muls(rm,rm[t*8],1.f/K,8); vbar();
    Adds(rm,rm,ne,8); vbar();
    Sqrt(rm,rm,8); vbar();
    Div(rm,rm[64],rm,8); vbar();
    const BinaryRepeatParams bc{1,1,0,8,8,0};
    if(task==0) {
        Mul(z[8],z[8],rm,16,1,bc); vbar();
        Mul(z[8],z[8],rm[144],16,1,bc); vbar();
        Add(z[8],z[8],base[8],16); vbar();
        Gather(m,z[8],ind,static_cast<uint32_t>(0),32); vbar();
        WholeReduceMax(a,m,4,4,1,1,1,ReduceOrder::ORDER_ONLY_VALUE); vbar();
        Brcb(a[32],a,1,{1,8}); vbar();
        Sub(m,m,a[32],32); vbar();
        Exp(m,m,32); vbar();
        row_norm<true>(m,a,he);
        col_norm_fast(m,a,he);
        if(specialize && iters==20) {
            #pragma unroll 4
            for(int i=1;i<20;++i) {
                row_norm<false>(m,a,he);
                col_norm_fast(m,a,he);
            }
        } else {
            for(int i=1;i<iters;++i) {
                row_norm<false>(m,a,he);
                col_norm_fast(m,a,he);
            }
        }
        fence<HardEvent::V_MTE3>();
        DataCopyPad(gm<float>(COMB)[t*16],m,DataCopyExtParams{4,16,0,0,0});
    } else {
        Mul(z,z,rm,8); vbar();
        Mul(z,z,rm[128+(task-1)*8],8); vbar();
        Add(z,z,base,8); vbar();
        Gather(m,z,ind,static_cast<uint32_t>(0),8); vbar();
        Muls(m,m,-1.f,8); vbar();
        Exp(m,m,8); vbar();
        Adds(m,m,1.f,8); vbar();
        Div(m,rm[64],m,8); vbar();
        if(task==1) Adds(m,m,he,8);
        else Muls(m,m,2.f,8);
        fence<HardEvent::V_MTE3>();
        DataCopyPad(gm<float>(task==1 ? PRE : POST)[t*4],m,DataCopyExtParams{1,16,0,0,0});
    }
}

// mode=0 CANN half-interval reduction and vector reciprocal
// mode=1 CANN half-interval reduction and scalar sqrt
// mode=2 legacy 80 lanes -> 10 -> 1 for diagnostics
// mode=3 vector reciprocal with scalar extraction for Muls
template<bool EMIT_QUANT=false>
__aicore__ inline void normalize(GM_ADDR X,GM_ADDR Y,GM_ADDR GAMMA,GM_ADDR STATS,
                                int t,float eps,int mode,bool prefetched=false,
                                GM_ADDR YQ=nullptr,GM_ADDR YS=nullptr) {
    auto yb=ub<B>(0,H);
    auto gb=ub<B>(12288,H);
    auto yf=ub<float>(24576,H);
    auto gf=ub<float>(49152,H);
    auto sq=ub<float>(73728,H);
    auto rm=ub<float>(98304,256);
    DataCopy(yb,gm<B>(X)[t*H],H);
    if(!prefetched) DataCopy(gb,gm<B>(GAMMA),H);
    fence<HardEvent::MTE2_V>();
    Cast(yf,yb,RoundMode::CAST_NONE,H);
    if(!prefetched) Cast(gf,gb,RoundMode::CAST_NONE,H);
    vbar();
    Mul(sq,yf,yf,H);
    Duplicate(rm[112],1.f,8); vbar();
    if(mode==2) {
        WholeReduceSum(rm,sq,64,80,1,1,8); vbar();
        WholeReduceSum(rm[80],rm,8,10,1,1,1); vbar();
        WholeReduceSum(rm[96],rm[80],10,1,1,1,1); vbar();
    } else {
        Add(sq,sq,sq[4096],1024); vbar();
        #pragma unroll
        for(int halfdim=2048;halfdim>=64;halfdim/=2) {
            Add(sq,sq,sq[halfdim],halfdim); vbar();
        }
        WholeReduceSum(rm[96],sq,64,1,0,1,0); vbar();
    }
    if(mode==1) {
        fence<HardEvent::V_S>();
        float inv=1/sqrt(rm.GetValue(96)*(1.f/H)+eps);
        Duplicate(rm[128],inv,8);
        Muls(yf,yf,inv,H); vbar();
    } else {
        Brcb(rm[128],rm[96],1,{1,8}); vbar();
        Muls(rm[128],rm[128],1.f/H,8); vbar();
        Adds(rm[128],rm[128],eps,8); vbar();
        Sqrt(rm[128],rm[128],8); vbar();
        Div(rm[128],rm[112],rm[128],8); vbar();
        if(mode==3) {
            fence<HardEvent::V_S>();
            Muls(yf,yf,rm.GetValue(128),H); vbar();
        } else {
            Mul(yf,yf,rm[128],64,80,BinaryRepeatParams{1,1,0,8,8,0}); vbar();
        }
    }
    Mul(yf,yf,gf,H); vbar();
    Cast(yb,yf,RoundMode::CAST_RINT,H);
    fence<HardEvent::V_MTE3>();
    DataCopy(gm<B>(Y)[t*H],yb,H);
    if(STATS!=nullptr) DataCopy(gm<float>(STATS)[t*8],rm[128],8);
    if constexpr(EMIT_QUANT) {
        // Re-read yb (already rounded to BF16) to match npu_dynamic_quant(y_bf16).
        // Pure RAR on yb overlaps DataCopy(Y, yb) above!
        auto yh = ub<half>(102400, H);
        auto yq = ub<int8_t>(114688, H);
        Cast(yf, yb, RoundMode::CAST_NONE, H); vbar();
        Abs(sq, yf, H); vbar();
        Max(sq, sq, sq[4096], 1024); vbar();
        #pragma unroll
        for(int halfdim=2048; halfdim>=64; halfdim/=2) {
            Max(sq, sq, sq[halfdim], halfdim); vbar();
        }
        WholeReduceMax(rm[96], sq, 64, 1, 0, 1, 0, ReduceOrder::ORDER_ONLY_VALUE); vbar();
        fence<HardEvent::V_S>();
        const float amax = rm.GetValue(96);
        const float scale = (amax > 0.f) ? (amax / 127.0f) : 1.0f;
        const float inv = (amax > 0.f) ? (127.0f / amax) : 0.0f;
        Muls(yf, yf, inv, H); vbar();
        Mins(yf, yf, 127.0f, H); vbar();
        Maxs(yf, yf, -127.0f, H); vbar();
        Cast(yh, yf, RoundMode::CAST_RINT, H); vbar();
        Cast(yq, yh, RoundMode::CAST_RINT, H);
        rm.SetValue(136, scale);
        fence<HardEvent::S_MTE3>();
        fence<HardEvent::V_MTE3>();
        DataCopy(gm<int8_t>(YQ)[t*H], yq, H);
        DataCopyPad(gm<float>(YS)[t], rm[136], DataCopyExtParams{1, 4, 0, 0, 0});
    }
}

// ---- Stage 2 tiled variants (M>6). Bodies mirror the M<=6 fast path exactly;
// only index mapping differs: GM outputs use t_global, tile tmp uses t_local.

template<int BANK>
__aicore__ inline void pc_issue_in(GM_ADDR X,GM_ADDR R,GM_ADDR PRE,GM_ADDR POST,GM_ADDR COMB,
    int tg,int lane) {
    constexpr int S = 5;
    constexpr int D = H/S;
    constexpr uint32_t BASE = BANK * 98304u;
    constexpr event_t EV = (BANK == 0) ? EVENT_ID0 : EVENT_ID1;
    const uint32_t xo = tg*H + lane*D, ro = tg*4*H + lane*D;
    const DataCopyParams rows{4, D/16, (H-D)/16, 0};
    auto coeff = ub<float>(BASE + 0, 32);
    auto raw = ub<B>(BASE + 2048, 6*D);
    DataCopyPad(coeff, gm<float>(PRE)[tg*4], DataCopyExtParams{1,16,0,0,0},
                DataCopyPadExtParams<float>{false,0,0,0.f});
    DataCopyPad(coeff[8], gm<float>(POST)[tg*4], DataCopyExtParams{1,16,0,0,0},
                DataCopyPadExtParams<float>{false,0,0,0.f});
    DataCopy(coeff[16],gm<float>(COMB)[tg*16],16);
    SetFlag<HardEvent::MTE2_S>(EV);
    DataCopy(raw,gm<B>(X)[xo],D);
    DataCopy(raw[D],gm<B>(R)[ro],rows);
    SetFlag<HardEvent::MTE2_V>(EV);
}

template<int BANK>
__aicore__ inline void pc_compute_out(GM_ADDR NEXT,GM_ADDR Y,GM_ADDR TMP,int tg,int tl,int lane) {
    constexpr int S = 5;
    constexpr int D = H/S;
    constexpr uint32_t BASE = BANK * 98304u;
    constexpr event_t EV = (BANK == 0) ? EVENT_ID0 : EVENT_ID1;
    const uint32_t xo = tg*H + lane*D, ro = tg*4*H + lane*D, rol = tl*4*H + lane*D;
    const BinaryRepeatParams bc{1,1,0,8,8,0};
    const DataCopyParams rows_out{4, D/16, 0, (H-D)/16};
    auto coeff = ub<float>(BASE + 0, 32);
    auto raw = ub<B>(BASE + 2048, 6*D);
    auto xf = ub<float>(BASE + 16384, 6*D);
    auto dst = ub<float>(BASE + 40960, 4*D);
    auto newr = ub<B>(BASE + 73728, 4*D);
    auto yf = ub<float>(BASE + 81920, D);
    auto yb = ub<B>(BASE + 86016, D);

    WaitFlag<HardEvent::MTE2_V>(EV);
    Cast(xf,raw,RoundMode::CAST_NONE,5*D);
    WaitFlag<HardEvent::MTE2_S>(EV);
    float c_pre[4], c_post[4], c_comb[16];
    #pragma unroll
    for(int i=0;i<4;++i) {
        c_pre[i] = coeff.GetValue(i);
        c_post[i] = coeff.GetValue(8 + i);
    }
    #pragma unroll
    for(int i=0;i<16;++i) {
        c_comb[i] = coeff.GetValue(16 + i);
    }
    SetFlag<HardEvent::S_MTE2>(EV);
    vbar();
    #pragma unroll
    for(int j=0;j<4;++j)
        Muls(dst[j*D],xf,c_post[j],D);
    vbar();
    #pragma unroll
    for(int i=0;i<4;++i) {
        #pragma unroll
        for(int j=0;j<4;++j)
            Axpy(dst[j*D],xf[(i+1)*D],c_comb[4*i+j],D);
        vbar();
    }
    Cast(newr,dst,RoundMode::CAST_RINT,4*D);
    SetFlag<HardEvent::V_MTE3>(EV);
    WaitFlag<HardEvent::V_MTE3>(EV);
    DataCopy(gm<B>(NEXT)[ro],newr,rows_out);
    // RAR on newr overlaps MTE3 store of NEXT above (no vbar needed).
    Cast(dst,newr,RoundMode::CAST_NONE,4*D);
    vbar();
    SetFlag<HardEvent::V_MTE3>(EV);
    WaitFlag<HardEvent::V_MTE3>(EV);
    DataCopy(gm<float>(TMP)[rol],dst,DataCopyParams{4,D/8,0,(H-D)/8});
    Muls(yf,dst,c_pre[0],D);
    #pragma unroll
    for(int i=1;i<4;++i) {
        vbar();
        Axpy(yf,dst[i*D],c_pre[i],D);
    }
    vbar();
    Cast(yb,yf,RoundMode::CAST_RINT,D);
    SetFlag<HardEvent::V_MTE3>(EV);
    WaitFlag<HardEvent::V_MTE3>(EV);
    DataCopy(gm<B>(Y)[xo],yb,D);
    SetFlag<HardEvent::MTE3_MTE2>(EV);
}

__aicore__ inline void run_post_collapse_tiled(GM_ADDR X,GM_ADDR R,GM_ADDR PRE,GM_ADDR POST,
    GM_ADDR COMB,GM_ADDR NEXT,GM_ADDR Y,GM_ADDR TMP,int t_base,int tc,int id) {
    const int total = 5 * tc;
    if (id >= total) return;
    const int cnt = (total - 1 - id) / 40 + 1;
    // Drain prior normalize/finish MTE3 reads from UB before Bank 0/1 MTE2 overwrites them.
    fence<HardEvent::MTE3_MTE2>();
    // Prologue: issue item 0 into bank 0
    {
        const int it0 = id;
        pc_issue_in<0>(X,R,PRE,POST,COMB,t_base + it0/5,it0%5);
    }
    bool pending0 = false, pending1 = false;
    for (int k = 0; k < cnt; ++k) {
        const int it = id + k * 40;
        const int tl = it / 5, tg = t_base + tl, lane = it % 5;
        const int bank = k & 1;
        // Prefetch next item into opposite bank before waiting on current bank
        if (k + 1 < cnt) {
            const int nit = it + 40;
            const int ntg = t_base + nit / 5, nlane = nit % 5;
            if (bank == 0) {
                if (pending1) { WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1); WaitFlag<HardEvent::S_MTE2>(EVENT_ID1); pending1 = false; }
                pc_issue_in<1>(X,R,PRE,POST,COMB,ntg,nlane);
            } else {
                if (pending0) { WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); WaitFlag<HardEvent::S_MTE2>(EVENT_ID0); pending0 = false; }
                pc_issue_in<0>(X,R,PRE,POST,COMB,ntg,nlane);
            }
        }
        if (bank == 0) {
            pc_compute_out<0>(NEXT,Y,TMP,tg,tl,lane);
            pending0 = true;
        } else {
            pc_compute_out<1>(NEXT,Y,TMP,tg,tl,lane);
            pending1 = true;
        }
    }
    if (pending0) { WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); WaitFlag<HardEvent::S_MTE2>(EVENT_ID0); }
    if (pending1) { WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1); WaitFlag<HardEvent::S_MTE2>(EVENT_ID1); }
}

__aicore__ inline void finish_tile(GM_ADDR TMP,GM_ADDR SQ,GM_ADDR SCALE,GM_ADDR BASE,GM_ADDR PRE,
    GM_ADDR POST,GM_ADDR COMB,int tc,int t0,float ne,float he,int iters,int task_local) {
    fence<HardEvent::MTE3_MTE2>();
    const int t = task_local % tc, task = task_local / tc, tg = t0 + t;
    auto z=ub<float>(0,20*32);
    auto base=ub<float>(6144,24);
    auto scale=ub<float>(6272,8);
    auto rm=ub<float>(6400,256);
    auto m=ub<float>(8192,32);
    auto a=ub<float>(8448,128);
    auto ind=ub<uint32_t>(9216,32);
    auto sqv=ub<float>(10240,20*32);
    DataCopy(z,gm<float>(TMP)[t*32],DataCopyParams{20,4,static_cast<uint16_t>((TILE_M-1)*4),0});
    prepare_mixer(SCALE,BASE,task);
    fence<HardEvent::MTE2_V>();
    #pragma unroll
    for(int i=1;i<20;++i) {
        Add(z,z,z[i*32],32);
        vbar();
    }
    // Sqnorm: sum Gram[t][t] over the 20 K-tiles with the same sequential
    // vector Add chain as the fast path (diag lives in the SQ buffer because
    // the packed proj layout only carries Gram cols 0..7). Scalar adds were
    // observed to drift 1 ULP vs the vector reduction.
    DataCopy(sqv[24],gm<float>(SQ)[t*32 + (t%16)],DataCopyParams{20,1,static_cast<uint16_t>(TILE_M*4-1),3});
    fence<HardEvent::MTE2_V>();
    #pragma unroll
    for(int i=1;i<20;++i) {
        Add(sqv,sqv,sqv[i*32],32);
        vbar();
    }
    Brcb(rm,sqv[24],1,{1,8});
    vbar();
    Muls(rm,rm[0],1.f/K,8); vbar();
    Adds(rm,rm,ne,8); vbar();
    Sqrt(rm,rm,8); vbar();
    Div(rm,rm[64],rm,8); vbar();
    const BinaryRepeatParams bc{1,1,0,8,8,0};
    if(task==0) {
        Mul(z[8],z[8],rm,16,1,bc); vbar();
        Mul(z[8],z[8],rm[144],16,1,bc); vbar();
        Add(z[8],z[8],base[8],16); vbar();
        Gather(m,z[8],ind,static_cast<uint32_t>(0),32); vbar();
        WholeReduceMax(a,m,4,4,1,1,1,ReduceOrder::ORDER_ONLY_VALUE); vbar();
        Brcb(a[32],a,1,{1,8}); vbar();
        Sub(m,m,a[32],32); vbar();
        Exp(m,m,32); vbar();
        row_norm<true>(m,a,he);
        col_norm(m,a,he);
        if(iters==20) {
            #pragma unroll 4
            for(int i=1;i<20;++i) {
                row_norm<false>(m,a,he);
                col_norm(m,a,he);
            }
        } else {
            for(int i=1;i<iters;++i) {
                row_norm<false>(m,a,he);
                col_norm(m,a,he);
            }
        }
        fence<HardEvent::V_MTE3>();
        DataCopyPad(gm<float>(COMB)[tg*16],m,DataCopyExtParams{4,16,0,0,0});
    } else {
        Mul(z,z,rm,8); vbar();
        Mul(z,z,rm[128+(task-1)*8],8); vbar();
        Add(z,z,base,8); vbar();
        Gather(m,z,ind,static_cast<uint32_t>(0),8); vbar();
        Muls(m,m,-1.f,8); vbar();
        Exp(m,m,8); vbar();
        Adds(m,m,1.f,8); vbar();
        Div(m,rm[64],m,8); vbar();
        if(task==1) Adds(m,m,he,8);
        else Muls(m,m,2.f,8);
        fence<HardEvent::V_MTE3>();
        DataCopyPad(gm<float>(task==1 ? PRE : POST)[tg*4],m,DataCopyExtParams{1,16,0,0,0});
    }
}

// Var1: merged per-token finish. Mixer constants (base/scale broadcast +
// all three gather index vectors) are built once per tile by the caller;
// z and sqv are loaded together and each reduced once (same left-to-right
// 20-tile Add order as finish_tile). Order is PRE -> POST -> COMB: PRE/POST
// gathers read untransformed z[8..28] and COMB mutates z[8..23], so PRE/POST
// must run first; z[0..8] is saved/restored between PRE and POST. COMB only
// touches z[8..], so it is unaffected by the earlier z[0..8] transforms.
__aicore__ inline void prepare_mixer_merged(GM_ADDR SCALE,GM_ADDR BASE) {
    fence<HardEvent::MTE3_MTE2>();
    auto base=ub<float>(6144,24);
    auto scale=ub<float>(6272,8);
    auto rm=ub<float>(6400,256);
    auto ind=ub<uint32_t>(9216,32);
    auto ind_pre=ub<uint32_t>(9344,8);
    auto ind_post=ub<uint32_t>(9376,8);
    DataCopy(base,gm<float>(BASE),24);
    DataCopyPad(scale,gm<float>(SCALE),DataCopyExtParams{1,12,0,0,0},
                DataCopyPadExtParams<float>{false,0,0,0.f});
    #pragma unroll
    for(int i=0;i<32;++i) ind.SetValue(i,4*((i/8)*4+i%4));
    #pragma unroll
    for(int i=0;i<8;++i) ind_pre.SetValue(i,4*(0*4+i%4));
    #pragma unroll
    for(int i=0;i<8;++i) ind_post.SetValue(i,4*((2-1)*4+i%4));
    fence<HardEvent::S_V>();
    fence<HardEvent::MTE2_V>();
    Brcb(rm[128],scale,1,{1,8});
    Duplicate(rm[64],1.0f,32);
    vbar();
}

__aicore__ inline void finish_tile_merged(GM_ADDR TMP,GM_ADDR SQ,GM_ADDR PRE,GM_ADDR POST,GM_ADDR COMB,
    int tc,int t0,float ne,float he,int iters,int t) {
    (void)tc;
    fence<HardEvent::MTE3_MTE2>();
    const int tg = t0 + t;
    auto z=ub<float>(0,20*32);
    auto base=ub<float>(6144,24);
    auto rm=ub<float>(6400,256);
    auto m=ub<float>(8192,32);
    auto m_pre=ub<float>(9600,32);
    auto m_post=ub<float>(9856,32);
    auto a=ub<float>(8448,128);
    auto ind=ub<uint32_t>(9216,32);
    auto ind_pre=ub<uint32_t>(9344,8);
    auto ind_post=ub<uint32_t>(9376,8);
    auto pbuf=ub<float>(9408,8);
    auto sqv=ub<float>(10240,20*32);
    DataCopy(z,gm<float>(TMP)[t*32],DataCopyParams{20,4,static_cast<uint16_t>((TILE_M-1)*4),0});
    DataCopy(sqv[24],gm<float>(SQ)[t*32 + (t%16)],DataCopyParams{20,1,static_cast<uint16_t>(TILE_M*4-1),3});
    fence<HardEvent::MTE2_V>();
    #pragma unroll
    for(int i=1;i<20;++i) {
        Add(z,z,z[i*32],32);
        Add(sqv,sqv,sqv[i*32],32);
        vbar();
    }
    Brcb(rm,sqv[24],1,{1,8});
    vbar();
    Muls(rm,rm[0],1.f/K,8); vbar();
    Adds(rm,rm,ne,8); vbar();
    Sqrt(rm,rm,8); vbar();
    Div(rm,rm[64],rm,8); vbar();
    const BinaryRepeatParams bc{1,1,0,8,8,0};
    // PRE (was task 1) first, in place on z[0..8] exactly as the separate
    // task did: its Gather also reads the *untransformed* z[8],z[12], so it
    // must run before COMB mutates z[8..]. Save z[0..8] for POST below.
    Muls(pbuf,z,1.f,8); vbar();
    Mul(z,z,rm,8); vbar();
    Mul(z,z,rm[128],8); vbar();
    Add(z,z,base,8); vbar();
    Gather(m_pre,z,ind_pre,static_cast<uint32_t>(0),8); vbar();
    Muls(m_pre,m_pre,-1.f,8); vbar();
    Exp(m_pre,m_pre,8); vbar();
    Adds(m_pre,m_pre,1.f,8); vbar();
    Div(m_pre,rm[64],m_pre,8); vbar();
    Adds(m_pre,m_pre,he,8);
    fence<HardEvent::V_MTE3>();
    DataCopyPad(gm<float>(PRE)[tg*4],m_pre,DataCopyExtParams{1,16,0,0,0});
    // POST (was task 2): restore z[0..8], transform in place (Gather reads
    // untransformed z[16],z[20],z[24],z[28], still intact at this point).
    Muls(z,pbuf,1.f,8); vbar();
    Mul(z,z,rm,8); vbar();
    Mul(z,z,rm[136],8); vbar();
    Add(z,z,base,8); vbar();
    Gather(m_post,z,ind_post,static_cast<uint32_t>(0),8); vbar();
    Muls(m_post,m_post,-1.f,8); vbar();
    Exp(m_post,m_post,8); vbar();
    Adds(m_post,m_post,1.f,8); vbar();
    Div(m_post,rm[64],m_post,8); vbar();
    Muls(m_post,m_post,2.f,8);
    fence<HardEvent::V_MTE3>();
    DataCopyPad(gm<float>(POST)[tg*4],m_post,DataCopyExtParams{1,16,0,0,0});
    // COMB (was task 0) last: it only reads/writes z[8..], so the POST
    // transform of z[0..8] above cannot affect it.
    Mul(z[8],z[8],rm,16,1,bc); vbar();
    Mul(z[8],z[8],rm[144],16,1,bc); vbar();
    Add(z[8],z[8],base[8],16); vbar();
    Gather(m,z[8],ind,static_cast<uint32_t>(0),32); vbar();
    WholeReduceMax(a,m,4,4,1,1,1,ReduceOrder::ORDER_ONLY_VALUE); vbar();
    Brcb(a[32],a,1,{1,8}); vbar();
    Sub(m,m,a[32],32); vbar();
    Exp(m,m,32); vbar();
    row_norm<true>(m,a,he);
    col_norm(m,a,he);
    if(iters==20) {
        #pragma unroll 4
        for(int i=1;i<20;++i) {
            row_norm<false>(m,a,he);
            col_norm(m,a,he);
        }
    } else {
        for(int i=1;i<iters;++i) {
            row_norm<false>(m,a,he);
            col_norm(m,a,he);
        }
    }
    fence<HardEvent::V_MTE3>();
    DataCopyPad(gm<float>(COMB)[tg*16],m,DataCopyExtParams{4,16,0,0,0});
}
}
