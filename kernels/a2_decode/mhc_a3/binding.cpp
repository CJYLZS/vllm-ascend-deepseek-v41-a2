#include <torch/library.h>
#include <ATen/ATen.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

using U = uint8_t*;
using T = at::Tensor;
extern "C" void launch_mhc910_exact(void*,int,U,U,U,U,U,U,U,U,U,U,U,U,U,U,U,float,float,int,int);
extern "C" void launch_mhc910_tiled(void*,int,U,U,U,U,U,U,U,U,U,U,U,U,U,U,U,float,float,int,int);
extern "C" void launch_mhc910_exact_q(void*,int,U,U,U,U,U,U,U,U,U,U,U,U,U,U,U,U,U,float,float,int,int);
extern "C" void launch_mhc910_tiled_q(void*,int,U,U,U,U,U,U,U,U,U,U,U,U,U,U,U,U,U,float,float,int,int);
extern "C" void launch_mhc910_exact_q_gate(void*,int,U,U,U,U,U,U,U,U,U,U,U,U,U,U,U,U,U,U,U,float,float,int,int);
extern "C" void launch_mhc910_tiled_q_gate(void*,int,U,U,U,U,U,U,U,U,U,U,U,U,U,U,U,U,U,U,U,float,float,int,int);
extern "C" void launch_mhc910_exact_gate(void*,int,U,U,U,U,U,U,U,U,U,U,U,U,U,U,U,U,U,float,float,int,int);
extern "C" void launch_mhc910_tiled_gate(void*,int,U,U,U,U,U,U,U,U,U,U,U,U,U,U,U,U,U,float,float,int,int);
#ifndef MHC_TILE_M
#define MHC_TILE_M 64
#endif
constexpr int64_t kTileM = MHC_TILE_M;
namespace {
U ptr(const T& t) { return reinterpret_cast<U>(t.data_ptr()); }
void check(const T& t,const T& ref,at::ScalarType dtype,at::IntArrayRef shape) {
    TORCH_CHECK(t.device()==ref.device() && t.scalar_type()==dtype && t.is_contiguous() &&
                t.sizes()==shape, "mhc910 expected contiguous ",shape," ",dtype,
                " on ",ref.device(),", got ", t.sizes()," ",t.dtype()," on ",t.device());
}
template<typename F>
void enqueue(const char* name,F fn) {
    auto s=c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name(name);
    cmd.SetCustomHandler([=]() -> int { fn(s); return 0; });
    cmd.Run();
}
std::tuple<T,T,T,T,T,T> forward(const T& x,const T& r,const T& pre,const T& post,const T& comb,
        const T& weight,const T& scale,const T& base,const T& gamma,double ne,double he,int64_t iters,int64_t mode) {
    int n=x.size(0);
    TORCH_CHECK(n>=1 && n<=4096,"mhc910 requires 1..4096 tokens");
    TORCH_CHECK(n<=6 || !(mode&32),"diag mode unsupported on tiled path");
    TORCH_CHECK(mode>=0 && mode<256,"invalid mode");
    TORCH_CHECK(iters>0 && iters<=64,"invalid Sinkhorn iteration count");
    check(x,x,at::kBFloat16,{n,5120});
    check(r,x,at::kBFloat16,{n,4,5120});
    check(pre,x,at::kFloat,{n,4});
    check(post,x,at::kFloat,{n,4});
    check(comb,x,at::kFloat,{n,4,4});
    check(weight,x,at::kFloat,{24,20480});
    check(scale,x,at::kFloat,{3});
    check(base,x,at::kFloat,{24});
    check(gamma,x,at::kBFloat16,{5120});
    auto nr=at::empty_like(r), y=at::empty_like(x);
    auto np=at::empty_like(post), nc=at::empty_like(comb), na=at::empty_like(pre);
    // M<=6: legacy whole-batch scratch (fast path untouched).
    // M>6: tile-local scratch proj TILE_M*640 + XF TILE_M*20480 (+margin).
    const int64_t scratch = (n<=6)
        ? n*(20480+20*32)+20*256+((mode&32) ? n*(2560+8) : 0)
        : 2*(kTileM*(20480+20*32)+20*kTileM*32)+20*256;
    auto tmp=at::empty({scratch},x.options().dtype(at::kFloat));
    U X=ptr(x),R=ptr(r),P=ptr(pre),B=ptr(post),C=ptr(comb),G=ptr(gamma),W=ptr(weight),S=ptr(scale),A=ptr(base);
    U NR=ptr(nr),Y=ptr(y),NP=ptr(np),NC=ptr(nc),NA=ptr(na),T0=ptr(tmp);
    enqueue(n<=6 ? "lxr_mhc910_exact" : "lxr_mhc910_tiled",[=](void* s) {
        if(n<=6) launch_mhc910_exact(s,n,X,R,P,B,C,W,S,A,G,NR,Y,NP,NC,NA,T0,ne,he,iters,mode);
        else launch_mhc910_tiled(s,n,X,R,P,B,C,W,S,A,G,NR,Y,NP,NC,NA,T0,ne,he,iters,mode);
    });
    return {nr,y,np,nc,na,tmp};
}

std::tuple<T,T,T,T,T,T,T,T> forward_q(const T& x,const T& r,const T& pre,const T& post,const T& comb,
        const T& weight,const T& scale,const T& base,const T& gamma,double ne,double he,int64_t iters,int64_t mode) {
    int n=x.size(0);
    TORCH_CHECK(n>=1 && n<=4096,"mhc910 requires 1..4096 tokens");
    TORCH_CHECK(n<=6 || !(mode&32),"diag mode unsupported on tiled path");
    TORCH_CHECK(mode>=0 && mode<256,"invalid mode");
    TORCH_CHECK(iters>0 && iters<=64,"invalid Sinkhorn iteration count");
    check(x,x,at::kBFloat16,{n,5120});
    check(r,x,at::kBFloat16,{n,4,5120});
    check(pre,x,at::kFloat,{n,4});
    check(post,x,at::kFloat,{n,4});
    check(comb,x,at::kFloat,{n,4,4});
    check(weight,x,at::kFloat,{24,20480});
    check(scale,x,at::kFloat,{3});
    check(base,x,at::kFloat,{24});
    check(gamma,x,at::kBFloat16,{5120});
    auto nr=at::empty_like(r), y=at::empty_like(x);
    auto yq=at::empty({n,5120},x.options().dtype(at::kChar));
    auto ys=at::empty({n},x.options().dtype(at::kFloat));
    auto np=at::empty_like(post), nc=at::empty_like(comb), na=at::empty_like(pre);
    const int64_t scratch = (n<=6)
        ? n*(20480+20*32)+20*256+((mode&32) ? n*(2560+8) : 0)
        : 2*(kTileM*(20480+20*32)+20*kTileM*32)+20*256;
    auto tmp=at::empty({scratch},x.options().dtype(at::kFloat));
    U X=ptr(x),R=ptr(r),P=ptr(pre),B=ptr(post),C=ptr(comb),G=ptr(gamma),W=ptr(weight),S=ptr(scale),A=ptr(base);
    U NR=ptr(nr),Y=ptr(y),YQ=ptr(yq),YS=ptr(ys),NP=ptr(np),NC=ptr(nc),NA=ptr(na),T0=ptr(tmp);
    enqueue(n<=6 ? "lxr_mhc910_exact_q" : "lxr_mhc910_tiled_q",[=](void* s) {
        if(n<=6) launch_mhc910_exact_q(s,n,X,R,P,B,C,W,S,A,G,NR,Y,YQ,YS,NP,NC,NA,T0,ne,he,iters,mode);
        else launch_mhc910_tiled_q(s,n,X,R,P,B,C,W,S,A,G,NR,Y,YQ,YS,NP,NC,NA,T0,ne,he,iters,mode);
    });
    return {nr,y,yq,ys,np,nc,na,tmp};
}

std::tuple<T,T,T,T,T,T,T,T,T> forward_q_gate(const T& x,const T& r,const T& pre,const T& post,const T& comb,
        const T& weight,const T& scale,const T& base,const T& gamma,const T& w_gate,double ne,double he,int64_t iters,int64_t mode) {
    int n=x.size(0);
    TORCH_CHECK(n>=1 && n<=4096,"mhc910 requires 1..4096 tokens");
    TORCH_CHECK(n<=6 || !(mode&32),"diag mode unsupported on tiled path");
    TORCH_CHECK(mode>=0 && mode<256,"invalid mode");
    TORCH_CHECK(iters>0 && iters<=64,"invalid Sinkhorn iteration count");
    check(x,x,at::kBFloat16,{n,5120});
    check(r,x,at::kBFloat16,{n,4,5120});
    check(pre,x,at::kFloat,{n,4});
    check(post,x,at::kFloat,{n,4});
    check(comb,x,at::kFloat,{n,4,4});
    check(weight,x,at::kFloat,{24,20480});
    check(scale,x,at::kFloat,{3});
    check(base,x,at::kFloat,{24});
    check(gamma,x,at::kBFloat16,{5120});
    check(w_gate,x,at::kBFloat16,{384,5120});
    auto nr=at::empty_like(r), y=at::empty_like(x);
    auto yq=at::empty({n,5120},x.options().dtype(at::kChar));
    auto ys=at::empty({n},x.options().dtype(at::kFloat));
    auto logits=at::empty({n,384},x.options().dtype(at::kFloat));
    auto np=at::empty_like(post), nc=at::empty_like(comb), na=at::empty_like(pre);
    const int64_t scratch = (n<=6)
        ? n*(20480+20*32)+20*256+((mode&32) ? n*(2560+8) : 0)
        : 2*(kTileM*(20480+20*32)+20*kTileM*32)+20*256;
    auto tmp=at::empty({scratch},x.options().dtype(at::kFloat));
    U X=ptr(x),R=ptr(r),P=ptr(pre),B=ptr(post),C=ptr(comb),G=ptr(gamma),W=ptr(weight),S=ptr(scale),A=ptr(base),WG=ptr(w_gate);
    U NR=ptr(nr),Y=ptr(y),YQ=ptr(yq),YS=ptr(ys),LG=ptr(logits),NP=ptr(np),NC=ptr(nc),NA=ptr(na),T0=ptr(tmp);
    enqueue(n<=6 ? "lxr_mhc910_exact_q_gate" : "lxr_mhc910_tiled_q_gate",[=](void* s) {
        if(n<=6) launch_mhc910_exact_q_gate(s,n,X,R,P,B,C,W,S,A,G,WG,NR,Y,YQ,YS,LG,NP,NC,NA,T0,ne,he,iters,mode);
        else launch_mhc910_tiled_q_gate(s,n,X,R,P,B,C,W,S,A,G,WG,NR,Y,YQ,YS,LG,NP,NC,NA,T0,ne,he,iters,mode);
    });
    return {nr,y,yq,ys,logits,np,nc,na,tmp};
}

std::tuple<T,T,T,T,T,T,T> forward_gate(const T& x,const T& r,const T& pre,const T& post,const T& comb,
        const T& weight,const T& scale,const T& base,const T& gamma,const T& w_gate,double ne,double he,int64_t iters,int64_t mode) {
    int n=x.size(0);
    TORCH_CHECK(n>=1 && n<=4096,"mhc910 requires 1..4096 tokens");
    TORCH_CHECK(n<=6 || !(mode&32),"diag mode unsupported on tiled path");
    TORCH_CHECK(mode>=0 && mode<256,"invalid mode");
    TORCH_CHECK(iters>0 && iters<=64,"invalid Sinkhorn iteration count");
    check(x,x,at::kBFloat16,{n,5120});
    check(r,x,at::kBFloat16,{n,4,5120});
    check(pre,x,at::kFloat,{n,4});
    check(post,x,at::kFloat,{n,4});
    check(comb,x,at::kFloat,{n,4,4});
    check(weight,x,at::kFloat,{24,20480});
    check(scale,x,at::kFloat,{3});
    check(base,x,at::kFloat,{24});
    check(gamma,x,at::kBFloat16,{5120});
    check(w_gate,x,at::kBFloat16,{384,5120});
    auto nr=at::empty_like(r), y=at::empty_like(x);
    auto logits=at::empty({n,384},x.options().dtype(at::kFloat));
    auto np=at::empty_like(post), nc=at::empty_like(comb), na=at::empty_like(pre);
    const int64_t scratch = (n<=6)
        ? n*(20480+20*32)+20*256+((mode&32) ? n*(2560+8) : 0)
        : 2*(kTileM*(20480+20*32)+20*kTileM*32)+20*256;
    auto tmp=at::empty({scratch},x.options().dtype(at::kFloat));
    U X=ptr(x),R=ptr(r),P=ptr(pre),B=ptr(post),C=ptr(comb),G=ptr(gamma),W=ptr(weight),S=ptr(scale),A=ptr(base),WG=ptr(w_gate);
    U NR=ptr(nr),Y=ptr(y),LG=ptr(logits),NP=ptr(np),NC=ptr(nc),NA=ptr(na),T0=ptr(tmp);
    enqueue(n<=6 ? "lxr_mhc910_exact_gate" : "lxr_mhc910_tiled_gate",[=](void* s) {
        if(n<=6) launch_mhc910_exact_gate(s,n,X,R,P,B,C,W,S,A,G,WG,NR,Y,LG,NP,NC,NA,T0,ne,he,iters,mode);
        else launch_mhc910_tiled_gate(s,n,X,R,P,B,C,W,S,A,G,WG,NR,Y,LG,NP,NC,NA,T0,ne,he,iters,mode);
    });
    return {nr,y,logits,np,nc,na,tmp};
}
}
TORCH_LIBRARY(lxr_mhc910_exact,m) {
    m.def("forward(Tensor x, Tensor r, Tensor pre, Tensor post, Tensor comb, Tensor weight, Tensor scale, Tensor base, Tensor gamma, float ne, float he, int iters, int mode) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
    m.impl("forward",c10::DispatchKey::PrivateUse1,&forward);
    m.def("forward_q(Tensor x, Tensor r, Tensor pre, Tensor post, Tensor comb, Tensor weight, Tensor scale, Tensor base, Tensor gamma, float ne, float he, int iters, int mode) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
    m.impl("forward_q",c10::DispatchKey::PrivateUse1,&forward_q);
    m.def("forward_q_gate(Tensor x, Tensor r, Tensor pre, Tensor post, Tensor comb, Tensor weight, Tensor scale, Tensor base, Tensor gamma, Tensor w_gate, float ne, float he, int iters, int mode) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
    m.impl("forward_q_gate",c10::DispatchKey::PrivateUse1,&forward_q_gate);
    m.def("forward_gate(Tensor x, Tensor r, Tensor pre, Tensor post, Tensor comb, Tensor weight, Tensor scale, Tensor base, Tensor gamma, Tensor w_gate, float ne, float he, int iters, int mode) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
    m.impl("forward_gate",c10::DispatchKey::PrivateUse1,&forward_gate);
}
