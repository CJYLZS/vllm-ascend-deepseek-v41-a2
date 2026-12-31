"""Generate A3 EP8 kernel sources: 20-core base grid (preserving 4 Cubes for parallel shared_experts)
+ stagger cross-expert NZ prefetch (W1 18x256, W2 20x256) for T=6."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "probes" / "w4a8"))
from ep8gen import activate, change, dispatch, stream  # noqa: E402


def stream_a3_stagger():
    s = stream(20)
    s = change(s, "cursor += 20;", "cursor += GetBlockNum();")
    s = change(s, "uint32_t task = 0, b_slot = 0, mm_slot = 0;", """uint32_t task = 0, b_slot = 0, mm_slot = 0;
    bool primed = false;""")
    s = change(s, "uint32_t col, uint32_t schedule) {", """uint32_t col, uint32_t schedule, uint32_t next_eid = 0xffffffffu) {""")
    s = change(s, "        read_b<K,W,SL>(base, phase, b_slot, schedule);", """        if (!primed) read_b<K,W,SL>(base, phase, b_slot, schedule);
        else {
            SetFlag<HardEvent::MTE2_MTE1>(2+side);
            WaitFlag<HardEvent::MTE2_MTE1>(2+side);
        }
        primed = false;""")
    s = change(s, "            auto bx = wb.Get<int8_t>()[b_slot*B_BYTES].ReinterpretCast<I4>();", """            if constexpr (W==256 || W==192) {
                if (part+1==count && next_eid!=0xffffffffu) {
                    uint64_t next_base=static_cast<uint64_t>(next_eid*N+col)*(K/2);
                    read_b<K,W,SL>(next_base,phase,b_slot^1,schedule);
                    primed = true;
                }
            }
            auto bx = wb.Get<int8_t>()[b_slot*B_BYTES].ReinterpretCast<I4>();""")
    s = change(s, "        uint32_t cursor = GetBlockIdx();", """        if constexpr (W==256 || W==192) {
            if (rows==36 && experts==48 && GetBlockNum()==cols) {
                uint32_t head=0;
                if constexpr (N==4608 || N==5120) {
                    for (uint32_t i=0; i<GetBlockIdx()/6; i++) {
                        uint32_t word=info.GetValue(head);
                        uint32_t step=word&255u;
                        if ((word>>8)>=experts || !step || head+step>=rows) { head=0; break; }
                        head+=step;
                    }
                    if (head && (info.GetValue(head)>>8)>=experts) head=0;
                }
                uint32_t row=head;
                uint32_t word=info.GetValue(row);
                for (uint32_t iter=0; iter<36; iter++) {
                    uint32_t eid=word>>8, size=word&255u;
                    if (eid>=experts || !size || row+size>rows) break;
                    uint32_t nxt=row+size;
                    uint32_t nv=nxt<rows?info.GetValue(nxt):0xffffffffu;
                    if ((nv>>8)>=experts && head && row>=head) {nxt=0;nv=info.GetValue(0);}
                    uint32_t nsize=nv&255u;
                    bool more=nxt!=head && (nv>>8)<experts && nsize && nxt+nsize<=rows;
                    for(uint32_t j=0; j<size; j+=8) {
                        uint32_t m=(size-j<8?size-j:8)*2;
                        uint32_t pre=j+8<size?eid:(more?(nv>>8):0xffffffffu);
                        product<K,N,W,SL,VK>(2*(row+j), m, eid, GetBlockIdx()*W, schedule, pre);
                    }
                    if(!more)break;
                    row=nxt;
                    word=nv;
                }
                return;
            }
        }
        uint32_t cursor = GetBlockIdx();""")
    s = change(s, "    if (k==5120 && n==4608) {", """    if (rows==36 && experts==48 && k==5120 && n==4608 && width==128 && (schedule==0 || schedule==6)) {
        lx_ep8_gemm<5120,4608,192,1024,256><<<24,nullptr,stream>>>(x,info,w,scale,y,rows,experts,0);
        return;
    }
    if (rows==36 && experts==48 && k==2304 && n==5120 && width==512 && schedule==4) {
        lx_ep8_gemm<2304,5120,256,1152,192><<<20,nullptr,stream>>>(x,info,w,scale,y,rows,experts,0);
        return;
    }
    if (k==5120 && n==4608) {""")
    return s


if __name__ == "__main__":
    out = HERE / "build"
    out.mkdir(exist_ok=True, parents=True)
    (out / "ep8_dispatch.asc").write_text(dispatch())
    (out / "ep8_stream.asc").write_text(stream_a3_stagger())
    (out / "ep8_activate.asc").write_text(activate())
    print("Generated ep8_a3 stagger20 sources in", out)
