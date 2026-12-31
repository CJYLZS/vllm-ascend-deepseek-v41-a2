#pragma once
#include "large_m.h"

namespace {

// Unified 1/2/3-token packed Sinkhorn finish with:
//   - Single 2D strided DataCopy for all 20 K-tiles (PROJ_ALL + SQ_ALL)
//   - 5-stage tree K-add (5 vbar vs 19 vbar)
//   - 48 scalar idx writes once per AIV (vs 1408 in SOA)
//   - Unified repeat=B (B=1,2,3 -> 32/64/96 floats) ONE Sinkhorn loop (cuts M=96 vbar in HALF!)
//   - Parallel pair-add col_norm (saves 20 vbar per pass)
//   - Early overlapped NA/NP stores before Sinkhorn
__aicore__ inline void finish_v8_pack3(
    GM_ADDR PROJ_ALL, GM_ADDR SQ_ALL, GM_ADDR SCALE, GM_ADDR BASE,
    GM_ADDR NA, GM_ADDR NP, GM_ADDR NC,
    int t_base, int t_cnt_total, int n, float ne, float he, int iters, int id) {

    const int per = t_cnt_total / 40;
    const int rem = t_cnt_total % 40;
    const int t_start = t_base + id * per + (id < rem ? id : rem);
    const int B = per + (id < rem ? 1 : 0);
    if (B <= 0) return;

    // UB layout (all 256B aligned, max ~24 KiB):
    //   z_all   [0..10240)       20*4*32 floats (max B=4)
    //   sq_all  [10240..15360)   20*4*16 floats (max B=4)
    //   z_sum   [16384..16896)   4*32 floats
    //   sq_sum  [17408..17664)   4*16 floats
    //   base    [18432..18528)   24 floats
    //   scale   [18688..18720)   8 floats
    //   rm      [18944..19968)   256 floats (rm[0..23] rsqrt, rm[64..95] ones, rm[128..151] scale)
    //   m       [20480..20992)   128 floats (up to 3 tokens x 32 floats = 96 floats)
    //   m_pre   [20992..21248)   64 floats (raw [0..23], packed [32..55])
    //   m_post  [21248..21504)   64 floats (raw [0..23], packed [32..55])
    //   a       [21504..22528)   256 floats (a[0..15] rowsum, a[16..95] colsum, a[32..159] brcb, a[160..191] z_save)
    //   ind     [22528..22656)   32 uint32
    //   ind_pre [22784..22816)   8 uint32
    //   ind_post[22912..22944)   8 uint32
    auto z_all    = ub<float>(0, 2560);
    auto sq_all   = ub<float>(10240, 1280);
    auto z_sum    = ub<float>(16384, 128);
    auto sq_sum   = ub<float>(17408, 64);
    auto base     = ub<float>(18432, 24);
    auto scale    = ub<float>(18688, 8);
    auto rm       = ub<float>(18944, 256);
    auto m        = ub<float>(20480, 128);
    auto m_pre    = ub<float>(20992, 64);
    auto m_post   = ub<float>(21248, 64);
    auto a        = ub<float>(21504, 256);
    auto ind      = ub<uint32_t>(22528, 32);
    auto ind_pre  = ub<uint32_t>(22784, 8);
    auto ind_post = ub<uint32_t>(22912, 8);

    // Issue ALL GM loads up front in ONE shot (B <= 3 for n <= 96!)
    DataCopyParams p_proj{20, static_cast<uint16_t>(B * 4), static_cast<uint16_t>((n - B) * 4), 0};
    DataCopyParams p_sq{20, static_cast<uint16_t>(B * 2), static_cast<uint16_t>((n - B) * 2), 0};
    DataCopy(z_all, gm<float>(PROJ_ALL)[static_cast<uint64_t>(t_start) * 32], p_proj);
    DataCopy(sq_all, gm<float>(SQ_ALL)[static_cast<uint64_t>(t_start) * 16], p_sq);
    DataCopy(base, gm<float>(BASE), 24);
    DataCopyPad(scale, gm<float>(SCALE), DataCopyExtParams{1, 12, 0, 0, 0},
                DataCopyPadExtParams<float>{false, 0, 0, 0.f});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    #pragma unroll
    for (int i = 0; i < 32; ++i) ind.SetValue(i, static_cast<uint32_t>(4 * ((i / 8) * 4 + i % 4)));
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        ind_pre.SetValue(i, static_cast<uint32_t>(4 * (i % 4)));
        ind_post.SetValue(i, static_cast<uint32_t>(4 * (4 + i % 4)));
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    Duplicate(rm[64], 1.0f, 32);

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Brcb(rm[128], scale, 1, {1, 8});

    const int bp = B * 32;
    const int bs = B * 16;
    #pragma unroll
    for (int k = 0; k < 10; ++k) {
        Add(z_all[k * bp], z_all[k * bp], z_all[(k + 10) * bp], bp);
        Add(sq_all[k * bs], sq_all[k * bs], sq_all[(k + 10) * bs], bs);
    }
    vbar();
    #pragma unroll
    for (int k = 0; k < 5; ++k) {
        Add(z_all[k * bp], z_all[k * bp], z_all[(k + 5) * bp], bp);
        Add(sq_all[k * bs], sq_all[k * bs], sq_all[(k + 5) * bs], bs);
    }
    vbar();
    Add(z_all[0], z_all[0], z_all[2 * bp], bp);
    Add(z_all[bp], z_all[bp], z_all[3 * bp], bp);
    Add(sq_all[0], sq_all[0], sq_all[2 * bs], bs);
    Add(sq_all[bs], sq_all[bs], sq_all[3 * bs], bs);
    vbar();
    Add(z_all[0], z_all[0], z_all[4 * bp], bp);
    Add(sq_all[0], sq_all[0], sq_all[4 * bs], bs);
    vbar();
    Add(z_sum, z_all[0], z_all[bp], bp);
    Add(sq_sum, sq_all[0], sq_all[bs], bs);
    vbar();

    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    fence<HardEvent::V_S>();
    for (int b = 0; b < B; ++b) {
        const float sqv = sq_sum.GetValue(b * 16 + ((t_start + b) & 15));
        const float rv = 1.0f / sqrt(sqv * (1.0f / K) + ne);
        Duplicate(rm[b * 8], rv, 8);
    }
    vbar();

    const BinaryRepeatParams bc{1, 1, 0, 8, 8, 0};
    const BinaryRepeatParams rp_tok{1, 1, 1, 4, 4, 4};
    const UnaryRepeatParams up_tok{1, 1, 4, 4};
    const BinaryRepeatParams rp_divcol{1, 1, 0, 4, 4, 4};

    // Save z_b[0..7] into a[160 + b*8]
    for (int b = 0; b < B; ++b) {
        Muls(a[160 + b * 8], z_sum[b * 32], 1.0f, 8);
    }
    vbar();

    // PRE/POST raw scale & bias for all B tokens at once (B*8 <= 24 floats)
    const int n8 = B * 8;
    Mul(m_pre[0], z_sum[0], rm[0], 8, B, BinaryRepeatParams{1, 1, 1, 1, 4, 1});
    Mul(m_post[0], a[160], rm[0], n8);
    vbar();
    Mul(m_pre[0], m_pre[0], rm[128], n8, 1, bc);
    Mul(m_post[0], m_post[0], rm[136], n8, 1, bc);
    // COMB prep (all B tokens in parallel!)
    for (int b = 0; b < B; ++b) {
        Mul(z_sum[b * 32 + 8], z_sum[b * 32 + 8], rm[b * 8], 16, 1, bc);
    }
    vbar();
    Add(m_pre[0], m_pre[0], base[0], 8, B, BinaryRepeatParams{1, 1, 0, 1, 1, 0});
    Add(m_post[0], m_post[0], base[0], 8, B, BinaryRepeatParams{1, 1, 0, 1, 1, 0});
    for (int b = 0; b < B; ++b) {
        Mul(z_sum[b * 32 + 8], z_sum[b * 32 + 8], rm[144], 16, 1, bc);
    }
    vbar();
    for (int b = 0; b < B; ++b) {
        Gather(m_pre[32 + b * 8], m_pre[b * 8], ind_pre, static_cast<uint32_t>(0), 8);
        Gather(m_post[32 + b * 8], m_post[b * 8], ind_post, static_cast<uint32_t>(0), 8);
        Add(z_sum[b * 32 + 8], z_sum[b * 32 + 8], base[8], 16);
    }
    vbar();
    Muls(m_pre[32], m_pre[32], -1.0f, n8);
    Muls(m_post[32], m_post[32], -1.0f, n8);
    for (int b = 0; b < B; ++b) {
        Gather(m[b * 32], z_sum[b * 32 + 8], ind, static_cast<uint32_t>(0), 32);
    }
    vbar();
    Exp(m_pre[32], m_pre[32], n8);
    Exp(m_post[32], m_post[32], n8);
    WholeReduceMax(a, m, 4, B * 4, 1, 1, 1, ReduceOrder::ORDER_ONLY_VALUE);
    vbar();
    Adds(m_pre[32], m_pre[32], 1.0f, n8);
    Adds(m_post[32], m_post[32], 1.0f, n8);
    Brcb(a[32], a, (B * 4 + 7) / 8, {1, 8});
    vbar();
    Div(m_pre[32], rm[64], m_pre[32], n8);
    Div(m_post[32], rm[64], m_post[32], n8);
    Sub(m, m, a[32], 32, B, rp_tok);
    vbar();
    Adds(m_pre[32], m_pre[32], he, n8);
    Muls(m_post[32], m_post[32], 2.0f, n8);
    Exp(m, m, 32, B, up_tok);
    // Launch NA and NP writes overlapped with entire Sinkhorn loop!
    fence<HardEvent::V_MTE3>();
    DataCopyPad(gm<float>(NA)[t_start * 4], m_pre[32], DataCopyExtParams{static_cast<uint16_t>(B), 16, 0, 0, 0});
    DataCopyPad(gm<float>(NP)[t_start * 4], m_post[32], DataCopyExtParams{static_cast<uint16_t>(B), 16, 0, 0, 0});
    vbar();

    const int brcb_rep = (B * 4 + 7) / 8;
    // First iter: row_norm<true> + parallel col_norm
    WholeReduceSum(a, m, 4, B * 4, 1, 1, 1); vbar();
    Brcb(a[32], a, brcb_rep, {1, 8}); vbar();
    Div(m, m, a[32], 32, B, rp_tok); vbar();
    Adds(m, m, he, 32, B, up_tok); vbar();
    Add(a[16], m[0], m[8], 8, B, rp_tok);
    Add(a[24], m[16], m[24], 8, B, rp_tok); vbar();
    Add(a[16], a[16], a[24], 8, B, rp_tok); vbar();
    Adds(a[16], a[16], he, 8, B, up_tok); vbar();
    Div(m, m, a[16], 32, B, rp_divcol); vbar();

    for (int it = 1; it < iters; ++it) {
        WholeReduceSum(a, m, 4, B * 4, 1, 1, 1); vbar();
        Adds(a, a, he, B * 4); vbar();
        Brcb(a[32], a, brcb_rep, {1, 8}); vbar();
        Div(m, m, a[32], 32, B, rp_tok); vbar();
        Add(a[16], m[0], m[8], 8, B, rp_tok);
        Add(a[24], m[16], m[24], 8, B, rp_tok); vbar();
        Add(a[16], a[16], a[24], 8, B, rp_tok); vbar();
        Adds(a[16], a[16], he, 8, B, up_tok); vbar();
        Div(m, m, a[16], 32, B, rp_divcol); vbar();
    }
    fence<HardEvent::V_MTE3>();
    DataCopyPad(gm<float>(NC)[t_start * 16], m, DataCopyExtParams{static_cast<uint16_t>(B * 4), 16, 0, 0, 0});
}

} // namespace
