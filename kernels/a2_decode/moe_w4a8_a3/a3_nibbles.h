#pragma once
#include "kernel_operator.h"
namespace lx_split {
using namespace AscendC;
constexpr uint32_t H = 5120;
constexpr uint32_t HUB = 98304;
// Each INT8 activation q becomes two signed INT4 values with
// q = 16*hi + lo + 8. The +8 is accounted for in the channel bias.
__aicore__ inline void split_row(const LocalTensor<int8_t>& q, const GlobalTensor<int8_t>& out, uint32_t k) {
    LocalTensor<int16_t> mask(TPosition::VECCALC, HUB, H / 2);
    LocalTensor<int16_t> low(TPosition::VECCALC, HUB + H, H / 2);
    LocalTensor<half> f(TPosition::VECCALC, HUB + 2 * H, H);
    LocalTensor<int8_t> packed(TPosition::VECCALC, HUB + 4 * H, H);
    Duplicate(mask, static_cast<int16_t>(0x0f0f), k / 2);
    Cast(f, q, RoundMode::CAST_NONE, k);
    PipeBarrier<PIPE_V>();
    And(low, q.ReinterpretCast<int16_t>(), mask, k / 2);
    Muls(f, f, static_cast<half>(0.0625f), k);
    PipeBarrier<PIPE_V>();
    Cast(packed.ReinterpretCast<int4b_t>(), f, RoundMode::CAST_FLOOR, k);
    PipeBarrier<PIPE_V>();
    Cast(f, low.ReinterpretCast<int8_t>(), RoundMode::CAST_NONE, k);
    PipeBarrier<PIPE_V>();
    Adds(f, f, static_cast<half>(-8.0f), k);
    PipeBarrier<PIPE_V>();
    Cast(packed[k / 2].ReinterpretCast<int4b_t>(), f, RoundMode::CAST_NONE, k);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(out, packed, k);
}

}  // namespace lx_split
