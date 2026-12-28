# 补丁来源与同步账本（`MANIFEST.md`）

按生命周期三层分类维护补丁来源与 `release ↔ main` 同步状态：

- **L1 `upstream-backport`**：从上游 `main` 或社区 PR 搬回旧 release；换新官方镜像时**整批删除**。
- **L2 `upstreamable`**：我方原创、准备或已提上游 PR 的通用优化；真相源在我方 `main` PR 分支。
- **L3 `local-only`**：强绑定特定芯片（A2 910B3）或当前镜像的本地适配；换镜像时人工 rebase 审查。

## 生效补丁（`vllm-ascend:v0.35.0rc1` 基座）

| Patch | 分类 | 关联 PR/Issue | 同步状态 | 备注 |
| --- | --- | --- | --- | --- |
| `patches/0001-envs-gates.patch` | `L3 local-only` | — | `n/a` | 本地环境变量开关门禁（上游 `L1#no-new-env-vars` 禁止直接合入） |
| `patches/0002-dsa-v41.patch` | `L2 upstreamable` (部分) | `vllm-ascend#27168` (OPEN) | `rebased-v0.35` | 已适配 `v0.35` `_packed_slot_replay_views`；`_sentinel()` 等已提 `#27168` |
| `patches/0004-model-opts.patch` | `L2 upstreamable` (部分) | `vllm-ascend#27171` (OPEN) | `rebased-v0.35` | `rope_dsv4.py` 1D `index_select` 已提 `#27171`；适配 `v0.35` `engram`/`indexer`/`model`/`token_dispatcher` |
| `patches/0005-packed-cache-slot-mapping-scalar.patch` | `L2 upstreamable` | `vllm-ascend#27170` (OPEN) | `rebased-v0.35` | `SLOTS_ARE_INT32` + `PAGE_LOG2` 位移优化，适配上游 `#25662` 批量接口 |
| `patches/0006-tp-shard-qli.patch` | `L3 local-only` | — | `rebased-v0.35` | A2 TP8 切分 QLI（修复 `lengths_local` 2D shape 兼容 `v0.35` `indexer.py`） |
| `patches/0007-breakable-piecewise-swa-replay.patch` | `L3 local-only` | 上游 `#24914`/`#26129` | `slimmed-v0.35` | 精简保留 Breakable ACLGraph 与 SWA replay 协同及 Engram 缓冲同步 |
| `patches/0008-static-kernel-fast-reload.patch` | `L2 upstreamable` (暂缓) | 计划 PR #6/#7/#9 | `rebased-v0.35` | 适配 `v0.35` `#23886` 原生 `static_kernel_compile_jobs` 与 `torch_npu` `_owned_install_pid`，保留 subreaper、算子级 SHA-256 缓存与预安装快照秒级快加载 |
| `patches/0009-dsa-v41-eager-single-stream-qkv.patch` | `L3 local-only` | — | `rebased-v0.35` | A2 eager 单流 QKV |
| `patches/0010-v41-compact-kv-slots.patch` | `L2 upstreamable` (部分) | `vllm-ascend#27187` (OPEN) | `rebased-v0.35` | `compressor_triton.py` 非连续 ring stride 已提 `#27187`；BF16 回退模式（`INT8_LONG_KV=0`）下生效（`4.66M / 8.88x @ 512K`） |
| `patches/0012-v41-batch-swa-dispatch.patch` | `L1/L2` (混合) | 上游 `#25662`/`#25588`, `#27170` | `rebased-v0.35` | 适配 `#25662`/`#25588` 与 `#23515` `batch_swa_slot_mapping` 协同 |
| `patches/0013-v41-int8-long-kv-pr23515.patch` | `L1 upstream-backport` | `vllm-ascend#23515` (OPEN, `f3db55e018`) | `backported-v0.35` | 上游 G64 INT8 长 KV 量化（`--kv-cache-dtype int8_swa_bf16`，`544 B/row`）+ `sparse_flash_mla_int8_kv` AscendC OPP 与 `torch_binding`；待 `#23515` 合入后退休 |
| `patches/0014-v41-int8-long-kv-mooncake.patch` | `L2 upstreamable` | 关联 `#23515` | `local-v0.35` | 放行 `AscendStoreConnector` 外部 KV 池与 `#23515` 共存，并在 `infer_group_cache_families` 追加 `_int8g64` 后缀隔离 BF16 池键 |
| `patches/0015-pr28032-hcpre-gmm-decode-opt.patch` | `L1 upstream-backport` | `vllm-ascend#28032` (OPEN) | `backported-v0.35` | 纯 AscendC 核优化 decode `HcPre`（L0A/L0B 宽 `tileK`）与 `A8W4 GMM`（单 slice 提前准备），与 `0013` 合并进自定义 OPP 并前置加载；待 `#28032` 合入上游后退休 |
| `patches/0016-v41-triton-rope-scatter.patch` | `L2 upstreamable` | — | `local-v0.35` | `M≤32` 门控 Triton 融合 `interleave partial-RoPE + BF16 SWA Paged KV Scatter`（兼容 `INT8_LONG_KV=1`，`NPUGraph` 零回退；L3 实测 `8K c=1 23.39→22.89 ms (-2.14%)`，高精度/并发/Prefill 无损） |
| `patches/0017-v41-a2-ascendc-mhc-fused.patch` | `L3 local-only` | — | `local-v0.35` | Round-2 `mhc_a2` + R3–R8 调优（V6b：`V5a` 双缓冲 `l1a` + `forward_q` 融合 `DynamicQuant` + `forward_q_gate` 融合 Router Gate BF16→FP32 + `AscendGateLinear.forward` 透传钩子；`DSV41_OPT_MHC=1`、`DSV41_OPT_MHC_MAX_M=96`、`DSV41_OPT_MHC_FUSE_DQ=1`、`DSV41_OPT_MHC_FUSE_GATE=1`、`DSV41_OPT_MHC_GATE_MAX_M=96`），`M=1..96` 与 `NPUGraph` 重放 100% 逐 bit 一致、`racecheck` 4/4 零竞态；M>门控/缺 `.so` 回退 vendor 链。内核源码 `kernels/a2_decode/mhc_a2/` |
| `patches/0018-v41-a2-ascendc-ep20-moe.patch` | `L3 local-only` | — | `local-v0.35` | Round-2 `ep20` + R4 `ep20_mid`：EP8 W4A8 NZ 直读 MoE（20-block grid，运行时 `1<=T<=48`、`N>64` 排序修复、UB `640`；`DSV41_OPT_EP8_MOE=1`、`DSV41_OPT_EP8_MAX_T=48`），载入时多 `T` bitwise 校验、严格回退；`.so` 搜 `/workspace/a2_decode_kernels/ep8_a2/`（`DSV41_OPT_EP8_SO` 覆盖）。内核源码 `kernels/a2_decode/ep8_a2/` |
| `patches/0019-v41-a2-ascendc-qb8-qproj.patch` | `L3 local-only` | — | `local-v0.35` | Round-2 `qb8` + R3 `1<=M<=128` 扩展：融合 Q_B W8A8 + partial-RoPE（mode 6；`DSV41_OPT_QB8=1`、`DSV41_OPT_QB8_MODE=6`、`DSV41_OPT_QB8_MAX_M=128`），非 {5,6} 走 tiled 路径、自检含 M=6/M=24 逐 bit，`qb8_rotary_skipped` 标记与 `0016` rope-scatter 共存（KV 分支不动），`.so` 搜 `/workspace/a2_decode_kernels/qkv_a2/`（`DSV41_OPT_QB8_SO` 覆盖）；含 `DSV41_OPT_ROPE_*` 兼容垫片（转发 `0016` 的 `VLLM_ASCEND_V41_TRITON_ROPE_*`）。内核源码 `kernels/a2_decode/qkv_a2/` |
| `patches/0020-v41-a2-ascendc-w8a8-nz.patch` | `L3 local-only` | — | `local-v0.35` | Round-4 `lx_w8a8_nz`：原位 `FRACTAL_NZ` (`zN`, format=29) 零显存 W8A8 线性核（`-DLX_KCHUNK=1024`，`run_bf16`/`run_i32` 双入口，5 生产形状 `wq_a/shared_gate_up/shared_down/indexer_wq_b M<=48`, `wkv M<=16`；`DSV41_OPT_W8A8_NZ=1`；同时挂载 `DSV41_OPT_MHC_FUSE_DQ=1` `_patched_dq` 透传钩子），`M>48` 快速早退，`.so` 搜 `/workspace/a2_decode_kernels/w8a8_nz/`（`DSV41_OPT_W8A8_NZ_SO` 覆盖）。内核源码 `kernels/a2_decode/w8a8_nz/` |
| `patches/0021-v41-moe-init-reuse-mhc-dq.patch` | `L2 upstreamable` | — | `local-v0.35` | Round-8 P1：`TokenDispatcherWithAllGather.token_dispatch` 复用 `0017` `mhc_a2` 已算出的 `(yq, ys)`（`torch_npu._lxr_mhc_dq_cache`），使 `npu_moe_init_routing_v2` 走原生 `quant_mode=-1` 免重复量化（`DSV41_OPT_MOE_INIT_REUSE_DQ=1`）；L3 `c16_8k` 实测 `MoeInitRoutingV3 24.36→17.14 us (-29.6%, -0.289 ms/step)`，零额外显存 |
| `patches/1001-mm-encoder-data-parallel.patch` | `L3 local-only` | — | `rebased-v0.35` | 多模态 encoder 数据并行开关 |
| `vllm-ttft-cpu-opt.patch` | `L2 upstreamable` | `vllm#75774` (OPEN) | `slimmed-v0.35` | `detokenizer.py` hunk 随上游 `#67153` 退休；保留 `validate_token_ids` C 级快路径与 `array('i')` 零拷贝 SHA-256 block hash |
| `vllm.patch` | `L3 local-only` | — | `rebased-v0.35` | `deepseek_v41_encoding.py` 控制 token 零宽空格逃逸与空 developer content 保护 |

> Round-2 打包说明：`0017`–`0019` 仅含经 L1+L2+L3 验证的 `mhc_a2`/`ep20`/`qb8` 钩子（自 opbench overlay 干净提取，`.so` 改搜 `/workspace/a2_decode_kernels/<kernel>/`，`start-server.sh` 按源码 sha256 在 `$SRC_DIR/a2_decode_kernels/` 编译缓存）；已否决实验 `WQ_WKV`/`META_ASYNC`/`QKV_FUSE`/`wo8` 未打包。内核思路 adapted 自 `chiro2001/dsv41-910-latency`（MITNC-1.1，clean A2 adaptation），见 `kernels/a2_decode/README.md`。

## 已退休补丁

| Patch | 退休原因 |
| --- | --- |
| `patches/0003-dsa-v1-o-proj-2d.patch` | 上游 `vllm-ascend#21782`（`8a26fe80a`）已内置单组 `wo_a` 2D matmul 派发 |
| `patches/0101-kvpool-mrv2-resume.patch` | 上游 `vllm-ascend#19567`（`1b06b6cc6`）已内置等价修复 |
| `patches/0011-v41-long-kv-int8.patch` | 在 `v0.35.0rc1` 分支中由上游方案 `0013`（`#23515` G64 INT8）+ `0014`（Mooncake 适配）替代，避免与上游长期分叉 |
| `vllm-1214.patch` | 核心能力（`DeepseekV41Renderer` `tokenize=True`、sentinel 控制 token 隔离）已进入 `vllm v0.35.0` 原生代码，空 developer content 由 `vllm.patch` 覆盖 |
| `vllm-ec.patch` | 上游 `vllm#65534` 已合入 `vllm v0.35.0` |
