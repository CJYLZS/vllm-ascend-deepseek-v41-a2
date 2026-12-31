#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/FormatHelper.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <mutex>

extern "C" void lx_ep_pack_launch(
    void* stream, uint8_t* q, uint8_t* gl, uint8_t* out, uint8_t* info, uint8_t* meta,
    uint32_t max_rows, uint32_t experts, uint32_t k);

extern "C" void lx_stream_gemm_20_launch(
    void* stream, uint8_t* x, uint8_t* info, uint8_t* w,
    uint8_t* scale, uint8_t* y, uint32_t max_rows, uint32_t k,
    uint32_t n, uint32_t width, uint32_t experts, uint32_t schedule);

extern "C" void lx_ep_merge_launch(
    void* stream, uint8_t* raw, uint8_t* info, uint8_t* meta, uint8_t* bias,
    uint8_t* scales, uint8_t* out, uint8_t* ts, uint32_t n, uint32_t experts, uint32_t split);

namespace {
using Tensor = at::Tensor;
using Pair = std::tuple<Tensor, Tensor>;

struct DeviceWorkspace {
    int64_t cap = 0;
    Tensor packed;   // [cap, 5120] int8
    Tensor raw;      // [2*cap, 5120] float16
    Tensor info;     // [cap] int32
    Tensor meta;     // [8] int32
};

constexpr int kMaxDevices = 16;
DeviceWorkspace g_ws[kMaxDevices];
std::mutex g_ws_mu;

DeviceWorkspace& ensure_workspace(at::Device dev, int64_t rows) {
    int idx = dev.index();
    TORCH_CHECK(idx >= 0 && idx < kMaxDevices, "Invalid NPU device index: ", idx);
    auto& ws = g_ws[idx];
    if (ws.cap >= rows) return ws;
    std::lock_guard<std::mutex> lk(g_ws_mu);
    if (ws.cap >= rows) return ws;
    int64_t new_cap = std::max<int64_t>(rows, 1152);
    auto opts = at::TensorOptions().device(dev);
    ws.packed = at::empty({new_cap, 5120}, opts.dtype(at::kChar));
    ws.raw = at::empty({2 * new_cap, 5120}, opts.dtype(at::kHalf));
    ws.info = at::empty({new_cap}, opts.dtype(at::kInt));
    ws.meta = at::empty({8}, opts.dtype(at::kInt));
    ws.cap = new_cap;
    return ws;
}

void preallocate_workspace(int64_t device_index, int64_t max_rows) {
    at::Device dev(c10::DeviceType::PrivateUse1, static_cast<c10::DeviceIndex>(device_index));
    ensure_workspace(dev, max_rows);
}

inline uint8_t* ptr(const Tensor& t) {
    return static_cast<uint8_t*>(t.data_ptr());
}

auto stream_for(const Tensor& x) {
    auto s = c10_npu::getCurrentNPUStream();
    TORCH_CHECK(s.device_index() == x.device().index(), "Wrong current NPU");
    return s;
}

void check_up_tile(int64_t tile) {
    TORCH_CHECK(tile == 128 || tile == 192 || tile == 256 || tile == 384 || tile == 512 || tile == 768,
                "Unsupported up_tile: ", tile);
}

void check_down_tile(int64_t tile) {
    TORCH_CHECK(tile == 256 || tile == 512 || tile == 640 || tile == 1024,
                "Unsupported down_tile: ", tile);
}

Pair gmm1_act_quant(
    const Tensor& q, const Tensor& x_scale, const Tensor& group_list,
    const Tensor& w1, const Tensor& w1_scale, const Tensor& w1_bias,
    int64_t up_tile, int64_t up_sched) {
    const int64_t m = q.size(0);
    const int64_t k = q.size(1);
    const int64_t e = w1.size(0);
    const int64_t n = w1.size(2) * 8;
    TORCH_CHECK(k == 5120 && n == 4608, "gmm1 expects K=5120, N=4608, got ", k, "x", n);
    TORCH_CHECK(e > 0 && e <= 64, "Unsupported local experts: ", e);
    TORCH_CHECK(m > 0 && m <= 2048, "Unsupported max_rows: ", m);
    TORCH_CHECK(up_sched >= 0 && up_sched <= 7, "Invalid up_sched");
    check_up_tile(up_tile);
    TORCH_CHECK(q.scalar_type() == at::kChar && q.is_contiguous(), "q must be contiguous int8");
    TORCH_CHECK(x_scale.scalar_type() == at::kFloat && x_scale.is_contiguous() && x_scale.numel() == m, "x_scale mismatch");
    TORCH_CHECK(group_list.scalar_type() == at::kLong && group_list.is_contiguous() && group_list.numel() == e, "group_list mismatch");
    TORCH_CHECK(w1.scalar_type() == at::kInt && w1.is_contiguous() && !at_npu::native::FormatHelper::IsBaseFormatType(w1), "w1 must be NZ int32");
    TORCH_CHECK(w1_scale.scalar_type() == at::kLong && w1_scale.is_contiguous() && w1_scale.numel() == e * n, "w1_scale mismatch");
    TORCH_CHECK(w1_bias.scalar_type() == at::kFloat && w1_bias.is_contiguous() && w1_bias.numel() == e * n, "w1_bias mismatch");

    auto& ws = ensure_workspace(q.device(), m);
    auto mid_packed = at::empty({m, n / 2}, q.options().dtype(at::kChar));
    auto sm = at::empty({m}, q.options().dtype(at::kFloat));
    auto stream = stream_for(q);

    auto submit = [=,
        p_q = ptr(q), p_gl = ptr(group_list), p_xs = ptr(x_scale),
        p_w1 = ptr(w1), p_w1s = ptr(w1_scale), p_w1b = ptr(w1_bias),
        p_packed = ptr(ws.packed), p_raw = ptr(ws.raw), p_info = ptr(ws.info), p_meta = ptr(ws.meta),
        p_mid = ptr(mid_packed), p_sm = ptr(sm)]() -> int {
        void* st = stream.stream(false);
        lx_ep_pack_launch(st, p_q, p_gl, p_packed, p_info, p_meta, m, e, k);
        lx_stream_gemm_20_launch(st, p_packed, p_info, p_w1, p_w1s, p_raw, m, k, n, up_tile, e, up_sched);
        lx_ep_merge_launch(st, p_raw, p_info, p_meta, p_w1b, p_xs, p_mid, p_sm, n, e, 1);
        return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
    };
    at_npu::native::OpCommand::RunOpApiV2("LxMoeW4A8Gmm1", submit);
    return {mid_packed, sm};
}

Tensor gmm2(
    const Tensor& mid_packed, const Tensor& sm,
    const Tensor& w2, const Tensor& w2_scale, const Tensor& w2_bias,
    int64_t down_tile, int64_t down_sched) {
    const int64_t m = mid_packed.size(0);
    const int64_t k = mid_packed.size(1);
    const int64_t e = w2.size(0);
    const int64_t n = w2.size(2) * 8;
    TORCH_CHECK(k == 2304 && n == 5120, "gmm2 expects K=2304, N=5120, got ", k, "x", n);
    TORCH_CHECK(e > 0 && e <= 64, "Unsupported local experts: ", e);
    TORCH_CHECK(down_sched >= 0 && down_sched <= 7, "Invalid down_sched");
    check_down_tile(down_tile);
    TORCH_CHECK(mid_packed.scalar_type() == at::kChar && mid_packed.is_contiguous(), "mid_packed must be contiguous int8");
    TORCH_CHECK(sm.scalar_type() == at::kFloat && sm.is_contiguous() && sm.numel() == m, "sm mismatch");
    TORCH_CHECK(w2.scalar_type() == at::kInt && w2.is_contiguous() && !at_npu::native::FormatHelper::IsBaseFormatType(w2), "w2 must be NZ int32");
    TORCH_CHECK(w2_scale.scalar_type() == at::kLong && w2_scale.is_contiguous() && w2_scale.numel() == e * n, "w2_scale mismatch");
    TORCH_CHECK(w2_bias.scalar_type() == at::kFloat && w2_bias.is_contiguous() && w2_bias.numel() == e * n, "w2_bias mismatch");

    auto& ws = ensure_workspace(mid_packed.device(), m);
    auto out = at::empty({m, n}, mid_packed.options().dtype(at::kBFloat16));
    auto stream = stream_for(mid_packed);

    auto submit = [=,
        p_mid = ptr(mid_packed), p_sm = ptr(sm),
        p_w2 = ptr(w2), p_w2s = ptr(w2_scale), p_w2b = ptr(w2_bias),
        p_raw = ptr(ws.raw), p_info = ptr(ws.info), p_meta = ptr(ws.meta),
        p_out = ptr(out)]() -> int {
        void* st = stream.stream(false);
        lx_stream_gemm_20_launch(st, p_mid, p_info, p_w2, p_w2s, p_raw, m, k, n, down_tile, e, down_sched);
        lx_ep_merge_launch(st, p_raw, p_info, p_meta, p_w2b, p_sm, p_out, p_sm, n, e, 0);
        return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
    };
    at_npu::native::OpCommand::RunOpApiV2("LxMoeW4A8Gmm2", submit);
    return out;
}

Tensor ffn(
    const Tensor& q, const Tensor& x_scale, const Tensor& group_list,
    const Tensor& w1, const Tensor& w1_scale, const Tensor& w1_bias,
    const Tensor& w2, const Tensor& w2_scale, const Tensor& w2_bias,
    int64_t up_tile, int64_t up_sched, int64_t down_tile, int64_t down_sched) {
    const int64_t m = q.size(0);
    const int64_t e = w1.size(0);
    TORCH_CHECK(q.size(1) == 5120 && w1.size(2) * 8 == 4608, "w1 shape mismatch");
    TORCH_CHECK(w2.size(0) == e && w2.size(1) == 2304 && w2.size(2) * 8 == 5120, "w2 shape mismatch");
    TORCH_CHECK(e > 0 && e <= 64 && m > 0 && m <= 2048, "Invalid e/m");
    check_up_tile(up_tile);
    check_down_tile(down_tile);

    auto& ws = ensure_workspace(q.device(), m);
    // Reuse ws.packed (first m*2304 bytes) as mid_packed and ws.raw + sm
    auto sm = at::empty({m}, q.options().dtype(at::kFloat));
    auto out = at::empty({m, 5120}, q.options().dtype(at::kBFloat16));
    auto stream = stream_for(q);

    auto submit = [=,
        p_q = ptr(q), p_gl = ptr(group_list), p_xs = ptr(x_scale),
        p_w1 = ptr(w1), p_w1s = ptr(w1_scale), p_w1b = ptr(w1_bias),
        p_w2 = ptr(w2), p_w2s = ptr(w2_scale), p_w2b = ptr(w2_bias),
        p_packed = ptr(ws.packed), p_raw = ptr(ws.raw), p_info = ptr(ws.info), p_meta = ptr(ws.meta),
        p_sm = ptr(sm), p_out = ptr(out)]() -> int {
        void* st = stream.stream(false);
        lx_ep_pack_launch(st, p_q, p_gl, p_packed, p_info, p_meta, m, e, 5120);
        lx_stream_gemm_20_launch(st, p_packed, p_info, p_w1, p_w1s, p_raw, m, 5120, 4608, up_tile, e, up_sched);
        lx_ep_merge_launch(st, p_raw, p_info, p_meta, p_w1b, p_xs, p_packed, p_sm, 4608, e, 1);
        lx_stream_gemm_20_launch(st, p_packed, p_info, p_w2, p_w2s, p_raw, m, 2304, 5120, down_tile, e, down_sched);
        lx_ep_merge_launch(st, p_raw, p_info, p_meta, p_w2b, p_sm, p_out, p_sm, 5120, e, 0);
        return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
    };
    at_npu::native::OpCommand::RunOpApiV2("LxMoeW4A8Ffn", submit);
    return out;
}

}  // namespace

TORCH_LIBRARY(lx_moe_w4a8_a3, lib) {
    lib.def("preallocate_workspace(int device_index, int max_rows) -> ()");
    lib.def("gmm1_act_quant(Tensor q, Tensor x_scale, Tensor group_list, Tensor w1, Tensor w1_scale, Tensor w1_bias, int up_tile=256, int up_sched=2) -> (Tensor, Tensor)");
    lib.def("gmm2(Tensor mid_packed, Tensor sm, Tensor w2, Tensor w2_scale, Tensor w2_bias, int down_tile=512, int down_sched=4) -> Tensor");
    lib.def("ffn(Tensor q, Tensor x_scale, Tensor group_list, Tensor w1, Tensor w1_scale, Tensor w1_bias, Tensor w2, Tensor w2_scale, Tensor w2_bias, int up_tile=256, int up_sched=2, int down_tile=512, int down_sched=4) -> Tensor");
}

TORCH_LIBRARY_IMPL(lx_moe_w4a8_a3, PrivateUse1, lib) {
    lib.impl("gmm1_act_quant", TORCH_FN(gmm1_act_quant));
    lib.impl("gmm2", TORCH_FN(gmm2));
    lib.impl("ffn", TORCH_FN(ffn));
}

TORCH_LIBRARY_IMPL(lx_moe_w4a8_a3, CatchAll, lib) {
    lib.impl("preallocate_workspace", TORCH_FN(preallocate_workspace));
}
