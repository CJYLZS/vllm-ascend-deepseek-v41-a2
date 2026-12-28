#include <torch/library.h>
#include <ATen/ATen.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <optional>

namespace {
using U = uint8_t*;
using T = at::Tensor;

extern "C" void lx_w8a8_nz_bf16_launch(void*, U*, int, int, int, int, int, int, int);
extern "C" void lx_w8a8_nz_bf16_sd96_launch(void*, U*, int, int, int, int, int, int);
extern "C" void lx_w8a8_nz_i32_launch(void*, U, U, U, int, int, int, int);

U ptr(const T& t) { return reinterpret_cast<U>(t.data_ptr()); }

// Choose W (multiple of 32, <=256) to fit 20 AIC in 1 wave and stay within L1 (<= 480 KiB).
int pick_w(int Kdim, int Ndim) {
    int maxW = 256;
    while (maxW > 32 && Kdim * maxW > 409600) maxW /= 2;
    for (int w : {256, 128, 64, 32}) {
        if (w <= maxW && Ndim % w == 0 && (Ndim / w) <= 20) {
            // Prefer 1-wave tile count close to 20 AICs.
            if (Ndim / w >= 12 || w == 32) return w;
        }
    }
    for (int w : {64, 32, 128, 256}) {
        if (w <= maxW && Ndim % w == 0) return w;
    }
    TORCH_CHECK(false, "No valid W tile for K=", Kdim, " N=", Ndim);
}

T run_bf16_impl(const T& x_i8, const T& w_nz, const T& w_scale,
                const std::optional<T>& x_scale, const std::optional<T>& bias) {
    TORCH_CHECK(x_i8.dim() == 2 && x_i8.scalar_type() == at::kChar && x_i8.is_contiguous());
    TORCH_CHECK(w_nz.dim() == 2 && w_nz.scalar_type() == at::kChar);
    const int M = x_i8.size(0), Kdim = x_i8.size(1), Ndim = w_nz.size(1);
    TORCH_CHECK(M >= 1 && M <= 192, "M must be in [1, 192]");
    TORCH_CHECK(Kdim % 32 == 0 && Ndim % 32 == 0 && w_nz.size(0) == Kdim);
    TORCH_CHECK(w_scale.scalar_type() == at::kBFloat16 || w_scale.scalar_type() == at::kFloat);
    TORCH_CHECK(w_scale.numel() == Ndim && w_scale.is_contiguous());
    const bool hasPtk = x_scale.has_value();
    if (hasPtk) {
        TORCH_CHECK(x_scale->scalar_type() == at::kFloat && x_scale->numel() == M && x_scale->is_contiguous());
    }
    const bool hasBias = bias.has_value();
    if (hasBias) {
        TORCH_CHECK(bias->scalar_type() == at::kBFloat16 && bias->numel() == Ndim && bias->is_contiguous());
    }
    auto y = at::empty({M, Ndim}, w_nz.options().dtype(at::kBFloat16));
    auto raw = at::empty({M, Ndim}, w_nz.options().dtype(at::kInt));
    const int Wsel = pick_w(Kdim, Ndim);
    const int wsFp32 = (w_scale.scalar_type() == at::kFloat) ? 1 : 0;
    U xp = ptr(x_i8), wp = ptr(w_nz), wsp = ptr(w_scale);
    U xsp = hasPtk ? ptr(*x_scale) : nullptr;
    U bp = hasBias ? ptr(*bias) : nullptr;
    U rp = ptr(raw), yp = ptr(y);
    auto stream = c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    const bool useSd96 = (Kdim == 288 && Ndim == 5120 && M > 48 && M <= 192);
    cmd.Name(useSd96 ? "lx_w8a8_nz_bf16_sd96" : "lx_w8a8_nz_bf16").SetCustomHandler([=]() -> int {
        U args[7] = {xp, wp, wsp, xsp, bp, rp, yp};
        if (useSd96) {
            lx_w8a8_nz_bf16_sd96_launch(stream, args, M, Kdim, Ndim, wsFp32,
                                        hasPtk ? 1 : 0, hasBias ? 1 : 0);
        } else {
            lx_w8a8_nz_bf16_launch(stream, args, M, Kdim, Ndim, Wsel, wsFp32,
                                   hasPtk ? 1 : 0, hasBias ? 1 : 0);
        }
        return 0;
    });
    cmd.Run();
    return y;
}

T run_i32_impl(const T& x_i8, const T& w_nz) {
    TORCH_CHECK(x_i8.dim() == 2 && x_i8.scalar_type() == at::kChar && x_i8.is_contiguous());
    TORCH_CHECK(w_nz.dim() == 2 && w_nz.scalar_type() == at::kChar);
    const int M = x_i8.size(0), Kdim = x_i8.size(1), Ndim = w_nz.size(1);
    TORCH_CHECK(M >= 1 && M <= 192, "M must be in [1, 192]");
    TORCH_CHECK(Kdim % 32 == 0 && Ndim % 32 == 0 && w_nz.size(0) == Kdim);
    auto y = at::empty({M, Ndim}, w_nz.options().dtype(at::kInt));
    const int Wsel = pick_w(Kdim, Ndim);
    U xp = ptr(x_i8), wp = ptr(w_nz), yp = ptr(y);
    auto stream = c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("lx_w8a8_nz_i32").SetCustomHandler([=]() -> int {
        lx_w8a8_nz_i32_launch(stream, xp, wp, yp, M, Kdim, Ndim, Wsel);
        return 0;
    });
    cmd.Run();
    return y;
}
}  // namespace

TORCH_LIBRARY(lxr_w8a8_nz, m) {
    m.def("run_bf16(Tensor x_int8,Tensor w_nz,Tensor w_scale,Tensor? x_scale,Tensor? bias) -> Tensor");
    m.impl("run_bf16", c10::DispatchKey::PrivateUse1, &run_bf16_impl);
    m.def("run_i32(Tensor x_int8,Tensor w_nz) -> Tensor");
    m.impl("run_i32", c10::DispatchKey::PrivateUse1, &run_i32_impl);
}
