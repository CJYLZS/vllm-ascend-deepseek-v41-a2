// Three queue submissions retain the shared-expert events from vLLM-Ascend.
// This operator never performs EP communication or modifies the expert map.
#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <torch_npu/csrc/framework/FormatHelper.h>

namespace {
using at::Tensor;
using Ptr = uint8_t*;
using U = uint32_t;
constexpr int H = 5120, I = 2304;
extern "C" void ep8_dispatch(void*,Ptr,Ptr,Ptr,Ptr,Ptr,Ptr,U,U,U);
extern "C" void lx_ep8_gemm_launch(void*,Ptr,Ptr,Ptr,Ptr,Ptr,U,U,U,U,U,U);
extern "C" void ep8_act(void*,Ptr,Ptr,Ptr,Ptr,Ptr,Ptr,U,U,U,U);
extern "C" void ep8_sum(void*,Ptr,Ptr,Ptr,Ptr,Ptr,Ptr,Ptr,U,U,U,Ptr);

Ptr ptr(const Tensor& a) { return static_cast<Ptr>(a.data_ptr()); }
Ptr arg(const Tensor& x,const Tensor& a,at::ScalarType type,at::IntArrayRef dims,bool nd=true) {
    TORCH_CHECK(a.device()==x.device() && a.is_contiguous() && a.scalar_type()==type);
    TORCH_CHECK(a.sizes()==dims && reinterpret_cast<uintptr_t>(a.data_ptr())%32==0);
    TORCH_CHECK(at_npu::native::FormatHelper::IsBaseFormatType(a)==nd);
    return ptr(a);
}
auto current(const Tensor& a) {
    auto s=c10_npu::getCurrentNPUStream();
    TORCH_CHECK(s.device_index()==a.device().index());
    return s.stream();
}

std::tuple<Tensor,Tensor,Tensor,Tensor> up(const Tensor& x,const Tensor& ids,
    const Tensor& w,const Tensor& sc,const Tensor& bias,
    int64_t first,int64_t block,int64_t sched) {
    int64_t e=w.size(0), k=e==48?6:3, t=x.size(0), m=t*k;
    TORCH_CHECK(t>=1 && t<=96, "ep20_mid supports 1<=T<=96");
    TORCH_CHECK((e==48 || e==16) && first>=0 && first<8*e && first%e==0);
    TORCH_CHECK(sched>=0 && sched<8 && (block==64 || block==128 || block==192 ||
                                       block==256 || block==384 || block==768));
    auto i=arg(x,x,at::kBFloat16,{t,H}), labels=arg(x,ids,at::kInt,{t,k});
    auto weight=arg(x,w,at::kInt,{e,H,2*I/8},false), scales=arg(x,sc,at::kLong,{e,2*I});
    auto b=arg(x,bias,at::kFloat,{e,2*I});
    auto idx=at::empty({m},ids.options()), tags=at::empty_like(idx);
    auto bits=at::empty({m,H},x.options().dtype(at::kChar));
    auto sx=at::empty({m},x.options().dtype(at::kFloat));
    auto raw=at::empty({2*m,2*I},x.options().dtype(at::kHalf));
    auto mid=at::empty({m,I},bits.options());
    auto sm=at::empty_like(sx);
    auto j=ptr(idx), p=ptr(tags), a=ptr(bits), z=ptr(sx), r=ptr(raw), q=ptr(mid), s=ptr(sm);
    auto stream=current(x);
    at_npu::native::OpCommand cmd;
    cmd.Name("lxr_ep8_up").SetCustomHandler([=](){
        ep8_dispatch(stream,i,labels,a,j,p,z,t,first,e);
        lx_ep8_gemm_launch(stream,a,p,weight,scales,r,m,H,2*I,block,e,sched);
        ep8_act(stream,r,p,b,z,q,s,2*I,e,m,1);
        return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
    });
    cmd.Run();
    return {mid,sm,idx,tags};
}

Tensor down(const Tensor& mid,const Tensor& tags,const Tensor& w,const Tensor& sc,
            int64_t block,int64_t sched) {
    int64_t e=w.size(0), k=e==48?6:3, m=mid.size(0);
    TORCH_CHECK(m>=k && m%k==0 && (m/k)<=96);
    TORCH_CHECK(e==48 || e==16);
    TORCH_CHECK(sched>=0 && sched<8 && (block==256 || block==512 || block==640 || block==1024));
    auto x=arg(mid,mid,at::kChar,{m,I}), p=arg(mid,tags,at::kInt,{m});
    auto weight=arg(mid,w,at::kInt,{e,I,H/8},false), scales=arg(mid,sc,at::kLong,{e,1,H});
    auto out=at::empty({2*m,H},mid.options().dtype(at::kHalf));
    auto y=ptr(out);
    auto stream=current(mid);
    at_npu::native::OpCommand cmd;
    cmd.Name("lxr_ep8_down").SetCustomHandler([=](){
        lx_ep8_gemm_launch(stream,x,p,weight,scales,y,m,I,H,block,e,sched);
        return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
    });
    cmd.Run();
    return out;
}

Tensor combine(const Tensor& raw,const Tensor& bias,const Tensor& scales,const Tensor& idx,
               const Tensor& tags,const Tensor& weights,int64_t split,const std::optional<Tensor>& extra) {
    int64_t e=bias.size(0), k=e==48?6:3, t=weights.size(0), m=t*k;
    TORCH_CHECK(t>=1 && t<=96);
    TORCH_CHECK((e==48 || e==16) && (split==4 || split==5 || split==8));
    auto x=arg(raw,raw,at::kHalf,{2*m,H}), b=arg(raw,bias,at::kFloat,{e,H});
    auto s=arg(raw,scales,at::kFloat,{m}), j=arg(raw,idx,at::kInt,{m});
    auto a=arg(raw,tags,at::kInt,{m}), p=arg(raw,weights,at::kFloat,{t,k});
    auto shared=extra ? arg(raw,*extra,at::kBFloat16,{t,H}) : nullptr;
    auto out=at::empty({t,H},raw.options().dtype(at::kBFloat16));
    auto y=ptr(out);
    auto stream=current(raw);
    at_npu::native::OpCommand cmd;
    cmd.Name("lxr_ep8_combine").SetCustomHandler([=](){
        ep8_sum(stream,x,b,s,j,a,p,y,t,e,split,shared);
        return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
    });
    cmd.Run();
    return out;
}
}

TORCH_LIBRARY(lxr_ep8,m) {
    m.def("up(Tensor x, Tensor ids, Tensor w, Tensor sc, Tensor bias, int first, int block, int sched) -> (Tensor, Tensor, Tensor, Tensor)");
    m.def("down(Tensor mid, Tensor tags, Tensor w, Tensor sc, int block, int sched) -> Tensor");
    m.def("combine(Tensor raw, Tensor bias, Tensor scales, Tensor idx, Tensor tags, Tensor weights, int split, Tensor? shared=None) -> Tensor");
    m.impl("up",c10::DispatchKey::PrivateUse1,&up);
    m.impl("down",c10::DispatchKey::PrivateUse1,&down);
    m.impl("combine",c10::DispatchKey::PrivateUse1,&combine);
}
