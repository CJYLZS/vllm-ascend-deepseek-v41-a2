#pragma once
#include "cube.h"
#include "vector.h"

#ifndef MHC_LARGE_TILE_M
#define MHC_LARGE_TILE_M 160
#endif

namespace {
constexpr int LARGE_TILE_M = MHC_LARGE_TILE_M;
static_assert(LARGE_TILE_M >= 16 && (LARGE_TILE_M % 16) == 0,
              "MHC_LARGE_TILE_M must be a positive multiple of 16");

// ---- Prologue: load & cast gamma ONCE into UB [0..20480) ----
__aicore__ inline void prepare_gamma_large(GM_ADDR gamma) {
    auto gf = ub<float>(0, H);
    auto gb = ub<B>(20480, H);
    DataCopy(gb, gm<B>(gamma), H);
    fence<HardEvent::MTE2_V>();
    Cast(gf, gb, RoundMode::CAST_NONE, H);
    PipeBarrier<PIPE_ALL>();
}

// ---- Double-buffered 5-chunk post_collapse keeping yb_full[5120] in UB ----
template<int BANK>
__aicore__ inline void large_pc_issue_in(GM_ADDR X, GM_ADDR R, int tg, int lane) {
    constexpr int D = H / 5;
    constexpr uint32_t BASE = 32768u + BANK * 65536u;
    constexpr event_t EV = (BANK == 0) ? EVENT_ID0 : EVENT_ID1;
    const uint32_t xo = static_cast<uint32_t>(tg) * H + lane * D;
    const uint32_t ro = static_cast<uint32_t>(tg) * 4 * H + lane * D;
    const DataCopyParams rows{4, D / 16, (H - D) / 16, 0};
    auto raw = ub<B>(BASE + 0, 5 * D);
    DataCopy(raw, gm<B>(X)[xo], D);
    DataCopy(raw[D], gm<B>(R)[ro], rows);
    SetFlag<HardEvent::MTE2_V>(EV);
}

template<int BANK>
__aicore__ inline void large_pc_compute_out(
    GM_ADDR NEXT, GM_ADDR XFP, LocalTensor<B>& yb_full,
    int tg, int tl, int lane,
    const float* c_pre, const float* c_post, const float* c_comb,
    bool need_wait_mte3_v, bool wait_norm_v) {
    constexpr int D = H / 5;
    constexpr uint32_t BASE = 32768u + BANK * 65536u;
    constexpr event_t EV = (BANK == 0) ? EVENT_ID0 : EVENT_ID1;
    const uint32_t ro = static_cast<uint32_t>(tg) * 4 * H + lane * D;
    const uint32_t rol = static_cast<uint32_t>(tl) * 4 * H + lane * D;
    const DataCopyParams rows_out{4, D / 16, 0, (H - D) / 16};
    auto raw  = ub<B>(BASE + 0, 5 * D);
    auto xf   = ub<float>(BASE + 10240, 5 * D);
    auto dst  = ub<float>(BASE + 30720, 4 * D);
    auto newr = ub<B>(BASE + 47104, 4 * D);
    auto yf   = ub<float>(BASE + 55296, D);

    WaitFlag<HardEvent::MTE2_V>(EV);
    if (need_wait_mte3_v) WaitFlag<HardEvent::MTE3_V>(EV);
    Cast(xf, raw, RoundMode::CAST_NONE, 5 * D);
    SetFlag<HardEvent::V_MTE2>(EV);
    vbar();
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        Muls(dst[j * D], xf, c_post[j], D);
    vbar();
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            Axpy(dst[j * D], xf[(i + 1) * D], c_comb[4 * i + j], D);
        vbar();
    }
    Cast(newr, dst, RoundMode::CAST_RINT, 4 * D);
    SetFlag<HardEvent::V_MTE3>(EV);
    WaitFlag<HardEvent::V_MTE3>(EV);
    DataCopy(gm<B>(NEXT)[ro], newr, rows_out);
    // RAR on newr overlaps MTE3 store of NEXT above
    Cast(dst, newr, RoundMode::CAST_NONE, 4 * D);
    vbar();
    SetFlag<HardEvent::V_MTE3>(EV);
    WaitFlag<HardEvent::V_MTE3>(EV);
    DataCopy(gm<float>(XFP)[rol], dst, DataCopyParams{4, D / 8, 0, (H - D) / 8});
    SetFlag<HardEvent::MTE3_V>(EV);
    SetFlag<HardEvent::MTE3_MTE2>(EV);
    // RAR on dst overlaps MTE3 store of XFP above
    Muls(yf, dst, c_pre[0], D);
    #pragma unroll
    for (int i = 1; i < 4; ++i) {
        vbar();
        Axpy(yf, dst[i * D], c_pre[i], D);
    }
    vbar();
    if (wait_norm_v) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    Cast(yb_full[lane * D], yf, RoundMode::CAST_RINT, D);
}

// ---- V2: RmsNorm + DQ in Bank 1 [98304..155648), overlapping Bank 0 lane=4 MTE3 & next token lane=0 ----
__aicore__ inline void normalize_in_ub_v2(
    LocalTensor<B>& yb, LocalTensor<float>& gf,
    GM_ADDR Y, GM_ADDR YQ, GM_ADDR YS, int tg, float eps) {
    auto yf = ub<float>(98304, H);
    auto sq = ub<float>(118784, H);
    auto yh = ub<half>(139264, H);
    auto yq = ub<int8_t>(149504, H);
    auto rm = ub<float>(154624, 256);

    Cast(yf, yb, RoundMode::CAST_NONE, H);
    vbar();
    Mul(sq, yf, yf, H);
    Duplicate(rm[112], 1.f, 8);
    vbar();
    Add(sq, sq, sq[4096], 1024); vbar();
    #pragma unroll
    for (int halfdim = 2048; halfdim >= 64; halfdim /= 2) {
        Add(sq, sq, sq[halfdim], halfdim); vbar();
    }
    WholeReduceSum(rm[96], sq, 64, 1, 0, 1, 0); vbar();
    Brcb(rm[128], rm[96], 1, {1, 8}); vbar();
    Muls(rm[128], rm[128], 1.f / H, 8); vbar();
    Adds(rm[128], rm[128], eps, 8); vbar();
    Sqrt(rm[128], rm[128], 8); vbar();
    Div(rm[128], rm[112], rm[128], 8); vbar();
    Mul(yf, yf, rm[128], 64, 80, BinaryRepeatParams{1, 1, 0, 8, 8, 0}); vbar();
    Mul(yf, yf, gf, H); vbar();
    Cast(yb, yf, RoundMode::CAST_RINT, H);
    fence<HardEvent::V_MTE3>();
    DataCopy(gm<B>(Y)[static_cast<uint32_t>(tg) * H], yb, H);
    // RAR on yb overlaps MTE3 store of Y above
    Cast(yf, yb, RoundMode::CAST_NONE, H); vbar();
    Abs(sq, yf, H); vbar();
    Max(sq, sq, sq[4096], 1024); vbar();
    #pragma unroll
    for (int halfdim = 2048; halfdim >= 64; halfdim /= 2) {
        Max(sq, sq, sq[halfdim], halfdim); vbar();
    }
    WholeReduceMax(rm[96], sq, 64, 1, 0, 1, 0, ReduceOrder::ORDER_ONLY_VALUE); vbar();
    fence<HardEvent::V_S>();
    const float amax = rm.GetValue(96);
    const float scale = (amax > 0.f) ? (amax / 127.0f) : 1.0f;
    const float inv   = (amax > 0.f) ? (127.0f / amax) : 0.0f;
    Muls(yf, yf, inv, H); vbar();
    Mins(yf, yf, 127.0f, H); vbar();
    Maxs(yf, yf, -127.0f, H); vbar();
    Cast(yh, yf, RoundMode::CAST_RINT, H); vbar();
    Cast(yq, yh, RoundMode::CAST_RINT, H);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
    rm.SetValue(136, scale);
    fence<HardEvent::S_MTE3>();
    fence<HardEvent::V_MTE3>();
    DataCopy(gm<int8_t>(YQ)[static_cast<uint32_t>(tg) * H], yq, H);
    DataCopyPad(gm<float>(YS)[tg], rm[136], DataCopyExtParams{1, 4, 0, 0, 0});
    SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
}

// ---- 1 AIV owns 1 complete token: overlapped HcPost + HcPre collapse + RmsNorm + DQ ----
__aicore__ inline void run_fused_token_tile(
    GM_ADDR X, GM_ADDR R, GM_ADDR PRE, GM_ADDR POST, GM_ADDR COMB,
    GM_ADDR NR, GM_ADDR Y, GM_ADDR YQ, GM_ADDR YS, GM_ADDR XFP,
    int t0, int tc, float ne, int id) {
    auto gf      = ub<float>(0, H);
    auto yb_full = ub<B>(20480, H);
    auto coeff   = ub<float>(30720, 32);

    bool pend_mte[2] = {false, false};
    bool pend_v[2]   = {false, false};
    bool pend_m3v[2] = {false, false};
    bool pend_norm_mte = false;
    bool pend_norm_v   = false;
    bool pend_norm_vm2 = false;

    for (int lt = id; lt < tc; lt += 40) {
        const int tg = t0 + lt;
        // Load PRE/POST/COMB ONCE per token
        DataCopyPad(coeff, gm<float>(PRE)[tg * 4], DataCopyExtParams{1, 16, 0, 0, 0},
                    DataCopyPadExtParams<float>{false, 0, 0, 0.f});
        DataCopyPad(coeff[8], gm<float>(POST)[tg * 4], DataCopyExtParams{1, 16, 0, 0, 0},
                    DataCopyPadExtParams<float>{false, 0, 0, 0.f});
        DataCopy(coeff[16], gm<float>(COMB)[tg * 16], 16);
        fence<HardEvent::MTE2_S>();
        float c_pre[4], c_post[4], c_comb[16];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            c_pre[i]  = coeff.GetValue(i);
            c_post[i] = coeff.GetValue(8 + i);
        }
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            c_comb[i] = coeff.GetValue(16 + i);
        }
        fence<HardEvent::S_MTE2>();

        // Ensure Bank 0 raw is free from prior token's lane=4 before issuing lane=0
        if (pend_mte[0]) { WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); pend_mte[0] = false; }
        if (pend_v[0])   { WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);    pend_v[0]   = false; }
        large_pc_issue_in<0>(X, R, tg, 0);

        for (int lane = 0; lane < 5; ++lane) {
            const int bank = lane & 1;
            const int nbank = bank ^ 1;
            const event_t nev = nbank ? EVENT_ID1 : EVENT_ID0;
            if (lane + 1 < 5) {
                if (nbank == 1) {
                    if (pend_norm_mte) { WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2); pend_norm_mte = false; }
                    if (pend_norm_vm2) { WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);    pend_norm_vm2 = false; }
                }
                if (pend_mte[nbank]) { WaitFlag<HardEvent::MTE3_MTE2>(nev); pend_mte[nbank] = false; }
                if (pend_v[nbank])   { WaitFlag<HardEvent::V_MTE2>(nev);    pend_v[nbank]   = false; }
                if (nbank == 0) large_pc_issue_in<0>(X, R, tg, lane + 1);
                else            large_pc_issue_in<1>(X, R, tg, lane + 1);
            }
            const bool wnorm_v = (lane == 0 && pend_norm_v);
            if (wnorm_v) pend_norm_v = false;
            if (bank == 0)
                large_pc_compute_out<0>(NR, XFP, yb_full, tg, lt, lane, c_pre, c_post, c_comb, pend_m3v[0], wnorm_v);
            else
                large_pc_compute_out<1>(NR, XFP, yb_full, tg, lt, lane, c_pre, c_post, c_comb, pend_m3v[1], wnorm_v);
            pend_m3v[bank] = true;
            pend_mte[bank] = true;
            pend_v[bank]   = true;
        }
        // Only drain Bank 1 (EVENT_ID1) before normalize_in_ub_v2 reuses Bank 1;
        // Bank 0 (lane=4 NR/XFP MTE3) stays in flight overlapping normalize_in_ub_v2!
        if (pend_mte[1]) { WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1); pend_mte[1] = false; }
        if (pend_v[1])   { WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);    pend_v[1]   = false; }
        if (pend_m3v[1]) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);    pend_m3v[1] = false; }
        vbar();

        normalize_in_ub_v2(yb_full, gf, Y, YQ, YS, tg, ne);
        pend_norm_mte = true;
        pend_norm_v   = true;
        pend_norm_vm2 = true;
    }

    if (pend_mte[0])   WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    if (pend_mte[1])   WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    if (pend_v[0])     WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    if (pend_v[1])     WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    if (pend_m3v[0])   WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    if (pend_m3v[1])   WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    if (pend_norm_mte) WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
    if (pend_norm_v)   WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    if (pend_norm_vm2) WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    PipeBarrier<PIPE_ALL>();
}

// ---- AIC Cube Tile writing directly into flat PROJ_ALL[20, n, 32] & SQ_ALL[20, n, 16] ----
__aicore__ inline void project_large_tile(
    GM_ADDR XF, GM_ADDR PROJ_ALL, GM_ADDR SQ_ALL,
    int t0, int tc, int n, int bid, bool first_tile_preload) {
    auto l1b = LocalTensor<float>(TPosition::B1, 131072, 32768);
    auto a = LocalTensor<float>(TPosition::A2, 0, 16384);
    auto b = LocalTensor<float>(TPosition::B2, 0, 16384);
    auto c = LocalTensor<float>(TPosition::CO1, 0, 768);

    const int n_rt = (tc + 15) / 16;
    if (n_rt <= 0) return;

    LoadData2DParams ld{};
    ld.startIndex = 0; ld.repeatTimes = 128; ld.srcStride = 1; ld.dstGap = 0;

    PipeBarrier<PIPE_ALL>();
    issue_l1a_tile(XF, tc, bid, 0, 0);
    if (n_rt > 1) issue_l1a_tile(XF, tc, bid, 1, 1);

    const uint64_t proj_base = static_cast<uint64_t>(bid) * n * 32;
    const uint64_t sq_base   = static_cast<uint64_t>(bid) * n * 16;

    for (int rt = 0; rt < n_rt; ++rt) {
        const int bank = rt & 1;
        const int row0 = rt * 16;
        const int rows = (tc - row0 < 16) ? (tc - row0) : 16;
        auto l1a = LocalTensor<float>(TPosition::A1, bank * 65536u, 16384);
        const bool preload = first_tile_preload && (rt == 0);

        if (rt > 0) {
            fence<HardEvent::FIX_M>();
            fence<HardEvent::M_MTE1>();
        }
        if (bank == 0) WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        else WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);

        LoadData(a, l1a, ld);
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
        DataCopy(gm<float>(PROJ_ALL)[proj_base + static_cast<uint64_t>(t0 + row0) * 32], c, out);
        out.nSize = 16; out.dstStride = 16;
        DataCopy(gm<float>(SQ_ALL)[sq_base + static_cast<uint64_t>(t0 + row0) * 16], c[512], out);
        if (rt + 2 < n_rt) {
            if (bank == 0) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            else WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
            issue_l1a_tile(XF, tc, bid, rt + 2, bank);
        }
    }
}

// ---- AIV Epilogue: 64-token SOA batched Sinkhorn & mix output ----
__aicore__ inline void finish_batched_soa(
    GM_ADDR PROJ_ALL, GM_ADDR SQ_ALL, GM_ADDR SCALE, GM_ADDR BASE,
    GM_ADDR NA, GM_ADDR NP, GM_ADDR NC,
    int n, float ne, float he, int iters, int id) {
    const int per = n / 40;
    const int rem = n % 40;
    const int t_start = id * per + (id < rem ? id : rem);
    const int t_cnt = per + (id < rem ? 1 : 0);
    if (t_cnt <= 0) return;

    PipeBarrier<PIPE_ALL>();
    auto z_sum    = ub<float>(0, 64 * 32);
    auto z_tmp    = ub<float>(8192, 64 * 32);
    auto sq_sum   = ub<float>(16384, 64 * 16);
    auto sq_tmp   = ub<float>(20480, 64 * 16);
    auto soa      = ub<float>(24576, 24 * 64);
    auto sq_diag  = ub<float>(30720, 64);
    auto rsqrt    = ub<float>(30976, 64);
    auto ones     = ub<float>(31232, 64);
    auto tmp0     = ub<float>(31488, 64);
    auto tmp1     = ub<float>(31744, 64);
    auto tmp2     = ub<float>(32000, 64);
    auto tmp3     = ub<float>(32256, 64);
    auto base     = ub<float>(32512, 24);
    auto scale    = ub<float>(32768, 8);
    auto out_buf  = ub<float>(33024, 64 * 16);
    auto idx_sq   = ub<uint32_t>(37120, 64);
    auto idx_col  = ub<uint32_t>(37376, 64);
    auto idx_tr4  = ub<uint32_t>(37632, 256);
    auto idx_tr16 = ub<uint32_t>(38656, 1024);

    DataCopy(base, gm<float>(BASE), 24);
    DataCopyPad(scale, gm<float>(SCALE), DataCopyExtParams{1, 12, 0, 0, 0},
                DataCopyPadExtParams<float>{false, 0, 0, 0.f});
    fence<HardEvent::MTE2_S>();
    float s0 = scale.GetValue(0);
    float s1 = scale.GetValue(1);
    float s2 = scale.GetValue(2);
    float bvals[24];
    #pragma unroll
    for (int j = 0; j < 24; ++j) bvals[j] = base.GetValue(j);
    Duplicate(ones, 1.0f, 64);
    for (int b = 0; b < 64; ++b) {
        #pragma unroll
        for (int c = 0; c < 4; ++c)
            idx_tr4.SetValue(b * 4 + c, static_cast<uint32_t>((c * 64 + b) * 4));
        #pragma unroll
        for (int j = 0; j < 16; ++j)
            idx_tr16.SetValue(b * 16 + j, static_cast<uint32_t>((j * 64 + b) * 4));
    }
    fence<HardEvent::S_V>();
    vbar();

    for (int bo = 0; bo < t_cnt; bo += 64) {
        const int tb = t_start + bo;
        const int B  = (t_cnt - bo < 64) ? (t_cnt - bo) : 64;
        const uint32_t stride_p = static_cast<uint32_t>(n) * 32u;
        const uint32_t stride_s = static_cast<uint32_t>(n) * 16u;

        DataCopy(z_sum, gm<float>(PROJ_ALL)[static_cast<uint64_t>(tb) * 32], B * 32);
        DataCopy(sq_sum, gm<float>(SQ_ALL)[static_cast<uint64_t>(tb) * 16], B * 16);
        fence<HardEvent::MTE2_V>();
        for (int k = 1; k < 20; ++k) {
            if (k > 1) fence<HardEvent::V_MTE2>();
            DataCopy(z_tmp, gm<float>(PROJ_ALL)[static_cast<uint64_t>(k) * stride_p + static_cast<uint64_t>(tb) * 32], B * 32);
            DataCopy(sq_tmp, gm<float>(SQ_ALL)[static_cast<uint64_t>(k) * stride_s + static_cast<uint64_t>(tb) * 16], B * 16);
            fence<HardEvent::MTE2_V>();
            Add(z_sum, z_sum, z_tmp, B * 32);
            Add(sq_sum, sq_sum, sq_tmp, B * 16);
            vbar();
        }

        for (int b = 0; b < 64; ++b) {
            const int br = (b < B) ? b : 0;
            idx_sq.SetValue(b, static_cast<uint32_t>((br * 16 + ((tb + br) & 15)) * 4));
            idx_col.SetValue(b, static_cast<uint32_t>(br * 128));
        }
        fence<HardEvent::S_V>();
        Gather(sq_diag, sq_sum, idx_sq, static_cast<uint32_t>(0), 64);
        #pragma unroll
        for (int c = 0; c < 24; ++c) {
            Gather(soa[c * 64], z_sum, idx_col, static_cast<uint32_t>(c * 4), 64);
        }
        vbar();

        Muls(rsqrt, sq_diag, 1.f / K, 64); vbar();
        Adds(rsqrt, rsqrt, ne, 64); vbar();
        Sqrt(rsqrt, rsqrt, 64); vbar();
        Div(rsqrt, ones, rsqrt, 64); vbar();

        #pragma unroll
        for (int c = 0; c < 4; ++c) { auto v = soa[c * 64]; Mul(v, v, rsqrt, 64); }
        vbar();
        #pragma unroll
        for (int c = 0; c < 4; ++c) { auto v = soa[c * 64]; Muls(v, v, -s0, 64); }
        vbar();
        #pragma unroll
        for (int c = 0; c < 4; ++c) { auto v = soa[c * 64]; Adds(v, v, -bvals[c], 64); }
        vbar();
        #pragma unroll
        for (int c = 0; c < 4; ++c) { auto v = soa[c * 64]; Exp(v, v, 64); }
        vbar();
        #pragma unroll
        for (int c = 0; c < 4; ++c) { auto v = soa[c * 64]; Adds(v, v, 1.0f, 64); }
        vbar();
        #pragma unroll
        for (int c = 0; c < 4; ++c) { auto v = soa[c * 64]; Div(v, ones, v, 64); }
        vbar();
        #pragma unroll
        for (int c = 0; c < 4; ++c) { auto v = soa[c * 64]; Adds(v, v, he, 64); }
        vbar();

        #pragma unroll
        for (int c = 0; c < 4; ++c) { auto v = soa[(4 + c) * 64]; Mul(v, v, rsqrt, 64); }
        vbar();
        #pragma unroll
        for (int c = 0; c < 4; ++c) { auto v = soa[(4 + c) * 64]; Muls(v, v, -s1, 64); }
        vbar();
        #pragma unroll
        for (int c = 0; c < 4; ++c) { auto v = soa[(4 + c) * 64]; Adds(v, v, -bvals[4 + c], 64); }
        vbar();
        #pragma unroll
        for (int c = 0; c < 4; ++c) { auto v = soa[(4 + c) * 64]; Exp(v, v, 64); }
        vbar();
        #pragma unroll
        for (int c = 0; c < 4; ++c) { auto v = soa[(4 + c) * 64]; Adds(v, v, 1.0f, 64); }
        vbar();
        #pragma unroll
        for (int c = 0; c < 4; ++c) { auto v = soa[(4 + c) * 64]; Div(v, ones, v, 64); }
        vbar();
        #pragma unroll
        for (int c = 0; c < 4; ++c) { auto v = soa[(4 + c) * 64]; Muls(v, v, 2.0f, 64); }
        vbar();

        #pragma unroll
        for (int j = 0; j < 16; ++j) { auto v = soa[(8 + j) * 64]; Mul(v, v, rsqrt, 64); }
        vbar();
        #pragma unroll
        for (int j = 0; j < 16; ++j) { auto v = soa[(8 + j) * 64]; Muls(v, v, s2, 64); }
        vbar();
        #pragma unroll
        for (int j = 0; j < 16; ++j) { auto v = soa[(8 + j) * 64]; Adds(v, v, bvals[8 + j], 64); }
        vbar();

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            auto tr = (r == 0) ? tmp0 : (r == 1) ? tmp1 : (r == 2) ? tmp2 : tmp3;
            Max(tr, soa[(8 + r * 4 + 0) * 64], soa[(8 + r * 4 + 1) * 64], 64);
            Max(z_tmp[r * 64], soa[(8 + r * 4 + 2) * 64], soa[(8 + r * 4 + 3) * 64], 64);
        }
        vbar();
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            auto tr = (r == 0) ? tmp0 : (r == 1) ? tmp1 : (r == 2) ? tmp2 : tmp3;
            Max(tr, tr, z_tmp[r * 64], 64);
        }
        vbar();
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            auto tr = (r == 0) ? tmp0 : (r == 1) ? tmp1 : (r == 2) ? tmp2 : tmp3;
            #pragma unroll
            for (int c = 0; c < 4; ++c) { auto mv = soa[(8 + r * 4 + c) * 64]; Sub(mv, mv, tr, 64); }
        }
        vbar();
        #pragma unroll
        for (int j = 0; j < 16; ++j) { auto mv = soa[(8 + j) * 64]; Exp(mv, mv, 64); }
        vbar();

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            auto tr = (r == 0) ? tmp0 : (r == 1) ? tmp1 : (r == 2) ? tmp2 : tmp3;
            Add(tr, soa[(8 + r * 4 + 0) * 64], soa[(8 + r * 4 + 1) * 64], 64);
            Add(z_tmp[r * 64], soa[(8 + r * 4 + 2) * 64], soa[(8 + r * 4 + 3) * 64], 64);
        }
        vbar();
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            auto tr = (r == 0) ? tmp0 : (r == 1) ? tmp1 : (r == 2) ? tmp2 : tmp3;
            Add(tr, tr, z_tmp[r * 64], 64);
        }
        vbar();
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            auto tr = (r == 0) ? tmp0 : (r == 1) ? tmp1 : (r == 2) ? tmp2 : tmp3;
            #pragma unroll
            for (int c = 0; c < 4; ++c) { auto mv = soa[(8 + r * 4 + c) * 64]; Div(mv, mv, tr, 64); }
        }
        vbar();
        #pragma unroll
        for (int j = 0; j < 16; ++j) { auto mv = soa[(8 + j) * 64]; Adds(mv, mv, he, 64); }
        vbar();
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            auto tc_buf = (c == 0) ? tmp0 : (c == 1) ? tmp1 : (c == 2) ? tmp2 : tmp3;
            Add(tc_buf, soa[(8 + 0 + c) * 64], soa[(8 + 4 + c) * 64], 64);
            Add(z_tmp[c * 64], soa[(8 + 8 + c) * 64], soa[(8 + 12 + c) * 64], 64);
        }
        vbar();
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            auto tc_buf = (c == 0) ? tmp0 : (c == 1) ? tmp1 : (c == 2) ? tmp2 : tmp3;
            Add(tc_buf, tc_buf, z_tmp[c * 64], 64);
        }
        vbar();
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            auto tc_buf = (c == 0) ? tmp0 : (c == 1) ? tmp1 : (c == 2) ? tmp2 : tmp3;
            Adds(tc_buf, tc_buf, he, 64);
        }
        vbar();
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            auto tc_buf = (c == 0) ? tmp0 : (c == 1) ? tmp1 : (c == 2) ? tmp2 : tmp3;
            #pragma unroll
            for (int r = 0; r < 4; ++r) { auto mv = soa[(8 + r * 4 + c) * 64]; Div(mv, mv, tc_buf, 64); }
        }
        vbar();

        for (int it = 1; it < iters; ++it) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                auto tr = (r == 0) ? tmp0 : (r == 1) ? tmp1 : (r == 2) ? tmp2 : tmp3;
                Add(tr, soa[(8 + r * 4 + 0) * 64], soa[(8 + r * 4 + 1) * 64], 64);
                Add(z_tmp[r * 64], soa[(8 + r * 4 + 2) * 64], soa[(8 + r * 4 + 3) * 64], 64);
            }
            vbar();
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                auto tr = (r == 0) ? tmp0 : (r == 1) ? tmp1 : (r == 2) ? tmp2 : tmp3;
                Add(tr, tr, z_tmp[r * 64], 64);
            }
            vbar();
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                auto tr = (r == 0) ? tmp0 : (r == 1) ? tmp1 : (r == 2) ? tmp2 : tmp3;
                Adds(tr, tr, he, 64);
            }
            vbar();
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                auto tr = (r == 0) ? tmp0 : (r == 1) ? tmp1 : (r == 2) ? tmp2 : tmp3;
                #pragma unroll
                for (int c = 0; c < 4; ++c) { auto mv = soa[(8 + r * 4 + c) * 64]; Div(mv, mv, tr, 64); }
            }
            vbar();
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                auto tc_buf = (c == 0) ? tmp0 : (c == 1) ? tmp1 : (c == 2) ? tmp2 : tmp3;
                Add(tc_buf, soa[(8 + 0 + c) * 64], soa[(8 + 4 + c) * 64], 64);
                Add(z_tmp[c * 64], soa[(8 + 8 + c) * 64], soa[(8 + 12 + c) * 64], 64);
            }
            vbar();
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                auto tc_buf = (c == 0) ? tmp0 : (c == 1) ? tmp1 : (c == 2) ? tmp2 : tmp3;
                Add(tc_buf, tc_buf, z_tmp[c * 64], 64);
            }
            vbar();
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                auto tc_buf = (c == 0) ? tmp0 : (c == 1) ? tmp1 : (c == 2) ? tmp2 : tmp3;
                Adds(tc_buf, tc_buf, he, 64);
            }
            vbar();
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                auto tc_buf = (c == 0) ? tmp0 : (c == 1) ? tmp1 : (c == 2) ? tmp2 : tmp3;
                #pragma unroll
                for (int r = 0; r < 4; ++r) { auto mv = soa[(8 + r * 4 + c) * 64]; Div(mv, mv, tc_buf, 64); }
            }
            vbar();
        }

        Gather(out_buf, soa[0], idx_tr4, static_cast<uint32_t>(0), 256);
        fence<HardEvent::V_MTE3>();
        DataCopyPad(gm<float>(NA)[tb * 4], out_buf, DataCopyExtParams{1, static_cast<uint32_t>(B * 16), 0, 0, 0});
        fence<HardEvent::MTE3_V>();

        Gather(out_buf, soa[4 * 64], idx_tr4, static_cast<uint32_t>(0), 256);
        fence<HardEvent::V_MTE3>();
        DataCopyPad(gm<float>(NP)[tb * 4], out_buf, DataCopyExtParams{1, static_cast<uint32_t>(B * 16), 0, 0, 0});
        fence<HardEvent::MTE3_V>();

        Gather(out_buf, soa[8 * 64], idx_tr16, static_cast<uint32_t>(0), 1024);
        fence<HardEvent::V_MTE3>();
        DataCopy(gm<float>(NC)[tb * 16], out_buf, B * 16);
        PipeBarrier<PIPE_ALL>();
    }
}
} // namespace
