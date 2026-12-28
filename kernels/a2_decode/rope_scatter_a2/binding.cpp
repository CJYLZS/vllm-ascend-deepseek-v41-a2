#include <torch/library.h>
#include <ATen/ATen.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

namespace {
using U = uint8_t*;
using T = at::Tensor;

extern "C" void lx_rope_scatter_launch(void*, U, U, U, U, U, int, int64_t, int64_t, int64_t, int64_t, int);
U ptr(const T& t) { return reinterpret_cast<U>(t.data_ptr()); }

void run_impl(const T& kv, const T& cos_t, const T& sin_t, const T& coords, T& cache) {
    TORCH_CHECK(kv.dim() == 2 && kv.scalar_type() == at::kBFloat16 && kv.size(1) == 512 && kv.stride(1) == 1);
    const int M = static_cast<int>(kv.size(0));
    TORCH_CHECK(M >= 1 && M <= 192, "M must be in [1, 192]");
    TORCH_CHECK(cos_t.stride(cos_t.dim() - 1) == 1 && sin_t.stride(sin_t.dim() - 1) == 1);
    TORCH_CHECK(coords.dim() == 2 && coords.size(0) >= M && coords.size(1) == 2 &&
                coords.scalar_type() == at::kInt && coords.stride(0) == 2 && coords.stride(1) == 1);
    TORCH_CHECK(cache.dim() == 3 && cache.scalar_type() == at::kBFloat16 && cache.size(2) == 512 &&
                cache.stride(1) == 512 && cache.stride(2) == 1);
    const int cos_is_f32 = (cos_t.scalar_type() == at::kFloat) ? 1 : 0;
    TORCH_CHECK(cos_t.scalar_type() == sin_t.scalar_type() &&
                (cos_t.scalar_type() == at::kBFloat16 || cos_t.scalar_type() == at::kFloat));
    const int64_t kv_s = kv.stride(0);
    const int64_t cs_s = cos_t.stride(0);
    const int64_t bk_s = cache.stride(0);
    const int64_t rw_s = cache.stride(1);
    U kvp = ptr(kv), cp = ptr(cos_t), sp = ptr(sin_t), cop = ptr(coords), cap = ptr(cache);
    auto stream = c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("lx_rope_scatter").SetCustomHandler([=]() -> int {
        lx_rope_scatter_launch(stream, kvp, cp, sp, cop, cap, M, kv_s, cs_s, bk_s, rw_s, cos_is_f32);
        return 0;
    });
    cmd.Run();
}
} // namespace

TORCH_LIBRARY(lxr_rope_scatter, m) {
    m.def("run(Tensor kv, Tensor cos, Tensor sin, Tensor coords, Tensor(a!) cache) -> ()");
    m.impl("run", c10::DispatchKey::PrivateUse1, &run_impl);
}
