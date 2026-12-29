# A2 decode kernels

AscendC sources for the validated decode optimizations on Ascend 910B3 (A2, `dav-2201`).  Only the
build-required sources are vendored here, verbatim (no kernel-source edits);
benchmark/debug scripts, results and prebuilt `.so` files are **not** in git —
`start-server.sh` builds them on first use and caches them under
`$SRC_DIR/a2_decode_kernels/` (sha256 stamp `.build-hash`), mounted `:ro` at
`/workspace/a2_decode_kernels`.

| Dir | Kernel | Gate env (container) | Output `.so` |
| --- | --- | --- | --- |
| `mhc_a2/` | fused `HcPost+HcPre` (mode 204: `M<=96` single-pass packed Sinkhorn + 5-stage tree K-add + parallel `col_norm_fast`, Phase-1 `gate_preload_w` hiding, `M>96` pipelined `large_q_kernel` up to `M<=4096`), `prepare.py` slices `mhc910.asc` into `basic.h`/`stages.h` | `DSV41_OPT_MHC=1`, `DSV41_OPT_MHC_MAX_M=4096`, `DSV41_OPT_MHC_CAPTURE_MAX_M=96`, `DSV41_OPT_MHC_FUSE_DQ=1`, `DSV41_OPT_MHC_FUSE_GATE=1`, `DSV41_OPT_MHC_GATE_MAX_M=96` | `mhc_a2/mhc_a2.so` (+ `libmhc_a2_kernel.so`) |
| `ep8_a2/` | EP8 W4A8 NZ-direct MoE, 20-block grid ("ep20_mid", runtime `1<=T<=48`); `ep8gen.py --cores 20` generates `tpbuild/ep20_*.asc` from `moe/` | `DSV41_OPT_EP8_MOE=1`, `DSV41_OPT_EP8_MAX_T=48` | `ep8_a2/ep20_op.so` (+ `libep20.so`) |
| `qkv_a2/qkv/` | fused Q_B W8A8 quant-matmul + partial RoPE ("qb8", mode 6) | `DSV41_OPT_QB8=1`, `DSV41_OPT_QB8_MODE=6` | `qkv_a2/qkv910.so` (+ `libqkv910_kernel.so`) |
| `w8a8_nz/` | native `FRACTAL_NZ` (`zN`) zero-HBM W8A8 linear (`-DLX_KCHUNK=1024`, `run_bf16` + `run_i32`, dedicated `shared_down` `TM=96` path for `49<=M<=192`) | `DSV41_OPT_W8A8_NZ=1`, `DSV41_OPT_W8NZ_SD_MAX_M=192` | `w8a8_nz/lx_w8a8_nz.so` (+ `liblx_w8a8_nz_kernel.so`) |
| `rope_scatter_a2/` | 40-AIV fused interleave partial-RoPE + BF16 SWA KV cache scatter (`1<=M<=192`, BF16/FP32 cos/sin, `ACLGraph`-safe) | `DSV41_OPT_ROPE_SCATTER_A2=1`, `DSV41_OPT_ROPE_MAX_M=192` | `rope_scatter_a2/lx_rope_scatter.so` (+ `liblx_rope_scatter_kernel.so`) |

`wo8` (`qkv/wo8_binding.cpp`, `probes/w4a8/wogen.py`, `attention/`) is
intentionally excluded: qb8 mode 6 does not use it.

## Build (manual)

Inside the `v0.35.0rc1` image, with the vllm-ascend tree mounted at
`/vllm-workspace/vllm-ascend` (mhc needs `hc_pre_cube_compute.h` there):

```bash
bash kernels/a2_decode/build.sh /workspace/a2_decode_kernels_out
# A2_ONLY=mhc|ep20|qb8|w8a8_nz|rope_scatter bash kernels/a2_decode/build.sh <out>   # single kernel
```

`start-server.sh` does this automatically when `A2_ASCENDC_KERNELS=1`
(default) and the cached `.build-hash` mismatches the source hash.

Runtime `.so` lookup (`patches/0017-v41-a2-ascendc-decode-kernels.patch`): explicit `DSV41_OPT_{MHC,EP8,QB8,W8A8_NZ,ROPE_SCATTER_A2}_SO`
override, else `/workspace/a2_decode_kernels/<subdir>/<file>.so`, else the
legacy `/workspace/<kernel>_build/<file>.so` opbench mount. Missing `.so`
falls back cleanly to the native vllm-ascend ops.

## Attribution

Kernel ideas and the A3 reference implementations were adapted for A2
(910B3 / `dav-2201`) from the community `chiro2001/dsv41-910-latency`
project (MITNC-1.1), via a clean A2 adaptation (same numerics,
bitwise-validated on 910B3). Vendored sources keep their upstream form;
see `patches/MANIFEST.md` (`0017-v41-a2-ascendc-decode-kernels.patch`) for the integration notes.
