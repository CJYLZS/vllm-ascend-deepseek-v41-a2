"""Prepare AllGather EP8 (TP1 per expert) variants without modifying the TP2 sources."""
from pathlib import Path
import argparse

base = Path(__file__).resolve().parent
src = base.parents[1] / 'moe'
out = base / 'tpbuild'
out.mkdir(exist_ok=True)


def change(text, needle, replacement, expected=1):
    if text.count(needle) != expected:
        raise ValueError(f'Check upstream kernel fragment {needle!r}')
    return text.replace(needle, replacement)


def dispatch():
    text = (src / 'a3_kernels.asc').read_text()
    # Only the prefix of the tag vector describes live pairs. All other lanes
    # have to be reset on every replay, including when an expert owns no row.
    old = '        write_prefix(idx[r], row, 1);\n'
    text = change(text, old, old+'''        if constexpr (Split) {
            uint32_t before = 0;
            for (uint32_t j = 0; j < r; ++j)
                before += static_cast<uint32_t>(static_cast<uint32_t>(labels.GetValue(j)) - first >= count);
            GlobalTensor<uint32_t> info;
            info.SetGlobalBuffer((__gm__ uint32_t*)groups_addr, N);
            write_prefix(info[N-1-before], row.ReinterpretCast<uint32_t>(), 1);
        }
''')
    # Pass the real EP rank offset to the sort. Lower and higher remote
    # expert IDs must both sort after all local IDs.
    text = text[:text.index('template<int T, int K>\n__aicore__ inline void combine_impl')]
    text += '''}
template<int K>
__global__ __aicore__ void lx_ep8_dispatch(
    GM_ADDR x, GM_ADDR ids, GM_ADDR q, GM_ADDR idx, GM_ADDR info, GM_ADDR scales,
    uint32_t T, uint32_t first, uint32_t e) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    dispatch_impl<K, true>(x, ids, q, idx, info, scales, T, first, e);
}
extern "C" void ep8_dispatch(void* s, uint8_t* x, uint8_t* ids, uint8_t* q, uint8_t* idx,
                              uint8_t* info, uint8_t* sx, uint32_t T, uint32_t first, uint32_t e) {
    if (e==48) lx_ep8_dispatch<6><<<T*6,nullptr,s>>>(x,ids,q,idx,info,sx,T,first,e);
    else       lx_ep8_dispatch<3><<<T*3,nullptr,s>>>(x,ids,q,idx,info,sx,T,first,e);
}
'''
    return text


def stream(cores=24):
    text = (src / 'a3_stream.asc').read_text()
    text = change(text, 'n==2304','n==4608')
    text = change(text, 'k==1152','k==2304')
    text = change(text, 'STREAM_LAUNCH(5120,2304,', 'STREAM_LAUNCH(5120,4608,',6)
    text = change(text, 'STREAM_LAUNCH(1152,5120,', 'STREAM_LAUNCH(2304,5120,',4)
    if cores==20:
        # The stride and the launch grid must agree, including when only
        # one local expert is active or a row group spans two tasks.
        text = change(text, 'cursor += 24;', 'cursor += 20;')
        text = change(text, '<<<24, nullptr, stream>>>', '<<<20, nullptr, stream>>>')
    elif cores!=24:
        raise ValueError('Expected 20 or 24 EP8 compute blocks')
    return text.replace('lx_stream_gemm', 'lx_ep8_gemm')


def activate():
    text = (src / 'a3_vector.asc').read_text()
    read = '    DataCopy(src, raw[2*row*n], 2*n);\n'
    skip = '    if (eid >= experts) return;\n'
    text = change(change(text, read, ''), skip, skip+read)
    return text.replace('lx_sparse_', 'lx_ep8_').replace('lx_pack_launch','ep8_pack').replace('lx_merge_launch','ep8_act')


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cores',type=int,choices=(20,24),default=24)
    cores=parser.parse_args().cores
    name='ep20' if cores==20 else 'ep8'
    for f in (dispatch, stream, activate):
        (out / (name+'_' + f.__name__ + '.asc')).write_text(f(cores) if f==stream else f())
