#include <torch/library.h>
#include <ATen/ATen.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

using T = at::Tensor;
using U = uint8_t*;

extern "C" void hop8_a3_run(void* stream, U x, U y, U table, U state, int rank, int toks);
extern "C" void hop8_a3_add_run(void* stream, U x, U shared, U y, U table, U state, int rank, int toks);

namespace {
T hop8_reduce_out(const T& x, const T& table, T state, int64_t rank) {
    TORCH_CHECK(
        rank >= 0 && rank < 8 && x.dim() == 2 && x.size(0) >= 1 && x.size(0) <= 96 &&
        x.size(1) == 5120 && x.scalar_type() == at::kBFloat16 && x.is_contiguous(),
        "hop8_a3: invalid input tensor"
    );
    TORCH_CHECK(table.numel() == 16 && table.scalar_type() == at::kLong && table.is_contiguous());
    TORCH_CHECK(state.numel() >= 16384 && state.scalar_type() == at::kByte && state.is_contiguous());
    T y = at::empty_like(x);
    const int toks = static_cast<int>(x.size(0));
    U xp = reinterpret_cast<U>(x.data_ptr());
    U yp = reinterpret_cast<U>(y.data_ptr());
    U tp = reinterpret_cast<U>(table.data_ptr());
    U sp = reinterpret_cast<U>(state.data_ptr());
    void* stream = c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("hop8_a3_reduce_out").SetCustomHandler([=]() {
        hop8_a3_run(stream, xp, yp, tp, sp, static_cast<int>(rank), toks);
        return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
    });
    cmd.Run();
    return y;
}

void hop8_reduce_inplace(T x, const T& table, T state, int64_t rank) {
    TORCH_CHECK(
        rank >= 0 && rank < 8 && x.dim() == 2 && x.size(0) >= 1 && x.size(0) <= 96 &&
        x.size(1) == 5120 && x.scalar_type() == at::kBFloat16 && x.is_contiguous(),
        "hop8_a3: invalid inplace input tensor"
    );
    TORCH_CHECK(table.numel() == 16 && table.scalar_type() == at::kLong && table.is_contiguous());
    TORCH_CHECK(state.numel() >= 16384 && state.scalar_type() == at::kByte && state.is_contiguous());
    const int toks = static_cast<int>(x.size(0));
    U xp = reinterpret_cast<U>(x.data_ptr());
    U tp = reinterpret_cast<U>(table.data_ptr());
    U sp = reinterpret_cast<U>(state.data_ptr());
    void* stream = c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("hop8_a3_reduce_inplace").SetCustomHandler([=]() {
        hop8_a3_run(stream, xp, xp, tp, sp, static_cast<int>(rank), toks);
        return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
    });
    cmd.Run();
}

void hop8_add_reduce_inplace(T x, const T& shared, const T& table, T state, int64_t rank) {
    TORCH_CHECK(
        rank >= 0 && rank < 8 && x.dim() == 2 && x.size(0) >= 1 && x.size(0) <= 96 &&
        x.size(1) == 5120 && x.scalar_type() == at::kBFloat16 && x.is_contiguous(),
        "hop8_a3: invalid add_reduce x tensor"
    );
    TORCH_CHECK(
        shared.sizes() == x.sizes() && shared.scalar_type() == at::kBFloat16 && shared.is_contiguous(),
        "hop8_a3: invalid add_reduce shared tensor"
    );
    TORCH_CHECK(table.numel() == 16 && table.scalar_type() == at::kLong && table.is_contiguous());
    TORCH_CHECK(state.numel() >= 16384 && state.scalar_type() == at::kByte && state.is_contiguous());
    const int toks = static_cast<int>(x.size(0));
    U xp = reinterpret_cast<U>(x.data_ptr());
    U shp = reinterpret_cast<U>(shared.data_ptr());
    U tp = reinterpret_cast<U>(table.data_ptr());
    U sp = reinterpret_cast<U>(state.data_ptr());
    void* stream = c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("hop8_a3_add_reduce_inplace").SetCustomHandler([=]() {
        hop8_a3_add_run(stream, xp, shp, xp, tp, sp, static_cast<int>(rank), toks);
        return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
    });
    cmd.Run();
}
} // namespace

TORCH_LIBRARY(lxhop_a3, m) {
    m.def("reduce_out(Tensor x, Tensor table, Tensor(b!) state, int rank) -> Tensor");
    m.def("reduce_inplace(Tensor(a!) x, Tensor table, Tensor(b!) state, int rank) -> ()");
    m.def("add_reduce_inplace(Tensor(a!) x, Tensor shared, Tensor table, Tensor(b!) state, int rank) -> ()");
    m.impl("reduce_out", c10::DispatchKey::PrivateUse1, &hop8_reduce_out);
    m.impl("reduce_inplace", c10::DispatchKey::PrivateUse1, &hop8_reduce_inplace);
    m.impl("add_reduce_inplace", c10::DispatchKey::PrivateUse1, &hop8_add_reduce_inplace);
}
