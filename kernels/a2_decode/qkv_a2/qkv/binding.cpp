#include <torch/library.h>
#include <ATen/ATen.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

namespace {
using U=uint8_t*;
using T=at::Tensor;
extern "C" void launch_qkv(void*,U,U,U,U,U,U,U,U,U,U,U,int,int,int,int,int,int,int,int64_t,int64_t,int);
U ptr(const T& t) {return reinterpret_cast<U>(t.data_ptr());}
std::tuple<T,T,T> run(const T& ab,const T& qg,const T& kg,const T& c,const T& s,
                      const T& lut,T cache,const T& xy,int64_t mode) {
    const int n=ab.size(0);
    TORCH_CHECK(n==5 || n==6);
    TORCH_CHECK(mode>=0 && mode<64 && (mode&56)!=56);
    for (const auto& x : {ab,qg,kg,cache}) {
        TORCH_CHECK(x.device()==ab.device() && x.scalar_type()==at::kBFloat16);
    }
    TORCH_CHECK(ab.dim()==2 && ab.size(1)==1792 && ab.is_contiguous());
    TORCH_CHECK(qg.is_contiguous() && qg.numel()==1280 && kg.is_contiguous() && kg.numel()==512);
    for (const auto& x : {c,s}) {
        TORCH_CHECK(x.device()==ab.device() && x.scalar_type()==at::kFloat && x.dim()>=2 &&
                    x.size(0)>=n && x.size(-1)==64 && x.stride(-1)==1 && x.stride(0)>=64 && x.stride(0)<=(1<<20));
    }
    TORCH_CHECK(lut.device()==ab.device() && lut.scalar_type()==at::kInt && lut.is_contiguous() && lut.numel()==128);
    TORCH_CHECK(xy.device()==ab.device() && (xy.scalar_type()==at::kInt || xy.scalar_type()==at::kLong) &&
                xy.dim()==2 && xy.size(0)>=n && xy.size(1)==2 && xy.stride(1)==1 && xy.stride(0)>=2 && xy.stride(0)<256);
    TORCH_CHECK(cache.dim()==4 && cache.size(2)==1 && cache.size(3)==512 && cache.stride(3)==1);
    auto bf=at::empty({n,1280},ab.options());
    auto qi=at::empty({n,1280},ab.options().dtype(at::kChar));
    auto scale=at::empty({n},ab.options().dtype(at::kFloat));
    U a=ptr(ab),q=ptr(qg),k=ptr(kg),cx=ptr(c),sx=ptr(s),l=ptr(lut),ca=ptr(cache),m=ptr(xy),
        b=ptr(bf),i=ptr(qi),f=ptr(scale);
    const int cs=c.stride(0),ss=s.stride(0),st=xy.stride(0),np=cache.size(0),block=cache.size(1),width=xy.element_size();
    const int64_t ps=cache.stride(0),rs=cache.stride(1);
    auto stream=c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("lxr_qkv_norm").SetCustomHandler([=]() -> int {
        launch_qkv(stream,a,q,k,cx,sx,l,ca,m,b,i,f,n,mode,cs,ss,st,np,block,ps,rs,width);
        return 0;
    });
    cmd.Run();
    return {bf,qi,scale};
}
}
TORCH_LIBRARY(lxr_qkv910,m) {
    m.def("run(Tensor ab,Tensor q_gamma,Tensor k_gamma,Tensor c,Tensor s,Tensor lut,Tensor(a!) cache,Tensor xy,int mode) -> (Tensor,Tensor,Tensor)");
    m.impl("run",c10::DispatchKey::PrivateUse1,&run);
}

namespace {
extern "C" void qb8(void*,int,int,int,int,U*);
T query_rope(const T& qi,const T& qs,const T& weights,const T& scales,const T& c,const T& s,
             const T& lut,int64_t mode) {
    TORCH_CHECK(mode>=0 && mode<12 && qi.dim()==2 && qi.size(1)==1280);
    const int n=qi.size(0);
    TORCH_CHECK(n>=1 && n<=128);
    for(const auto& x : {qi,qs,weights,scales,lut}) {
        TORCH_CHECK(x.device()==qi.device() && x.is_contiguous());
    }
    TORCH_CHECK(qi.scalar_type()==at::kChar && qs.scalar_type()==at::kFloat && qs.numel()==n);
    TORCH_CHECK(weights.scalar_type()==at::kChar && weights.dim()==2 &&
                weights.size(0)==8 && weights.size(1)==512*1280);
    TORCH_CHECK(scales.scalar_type()==at::kBFloat16 && scales.numel()==4096);
    TORCH_CHECK(lut.scalar_type()==at::kInt && lut.numel()==128);
    for (const auto& x : {c,s}) {
        TORCH_CHECK(x.device()==qi.device() && x.scalar_type()==at::kFloat && x.dim()>=2 &&
                    x.size(0)>=n && x.size(-1)==64 && x.stride(-1)==1 &&
                    x.stride(0)>=64 && x.stride(0)<=(1<<20));
    }
    auto raw=at::empty({n,4096},qi.options().dtype(at::kInt));
    auto y=at::empty({n,8,512},qi.options().dtype(at::kBFloat16));
    const int cs=c.stride(0),ss=s.stride(0);
    auto stream=c10_npu::getCurrentNPUStream().stream();
    U x=ptr(qi),w=ptr(weights),ws=ptr(scales),xs=ptr(qs),cx=ptr(c),sx=ptr(s),l=ptr(lut),
        buf=ptr(raw),out=ptr(y);
    at_npu::native::OpCommand cmd;
    cmd.Name("lxr_qb8").SetCustomHandler([=]() -> int {
        U args[]={x,w,ws,xs,cx,sx,l,buf,out};
        qb8(stream,n,cs,ss,mode,args);
        return 0;
    });
    cmd.Run();
    return y;
}
}
TORCH_LIBRARY_FRAGMENT(lxr_qkv910,m) {
    m.def("query_rope(Tensor qi,Tensor qs,Tensor weights,Tensor scales,Tensor c,Tensor s,Tensor lut,int mode) -> Tensor");
    m.impl("query_rope",c10::DispatchKey::PrivateUse1,&query_rope);
}
