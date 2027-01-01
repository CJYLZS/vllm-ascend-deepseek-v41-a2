# 补丁来源与同步账本（`MANIFEST.md`）

按生命周期三层分类维护补丁来源与 `release ↔ main` 同步状态：

- **L1 `upstream-backport`**：从上游 `main` 或社区 PR 搬回旧 release；换新官方镜像时**整批删除**。
- **L2 `upstreamable`**：我方原创、准备或已提上游 PR 的通用优化；真相源在我方 `main` PR 分支。
- **L3 `local-only`**：强绑定特定芯片（A2 910B3）或当前镜像的本地适配；换镜像时人工 rebase 审查。

## 生效补丁（`vllm-ascend:v0.35.0rc1` 基座）

补丁清单按硬件分层维护，共用 `patches/` 目录：

- `series.conf`：Ascend A2（910B3）默认完整清单。
- `series.a3.conf`：Ascend A3（910C / `9362`）多拓扑验证清单（含 `0018`/`0023`–`0028` 与 `vllm-fast-greedy-argmax.patch`；配套建树脚本 `scripts/prepare-a3-tree.sh`、一键多拓扑起服 `start-pd-a3.sh` + `pd/cluster.a3.env.example`，以及分场景实测 `docs/a3-pd-1p1d-ep16.md` / `docs/a3-pd-1p2d-ep8.md`）。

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
| `patches/0016-v41-triton-rope-scatter.patch` | `L2 upstreamable` | — | `local-v0.35` | `M≤32` 门控 Triton 融合 `interleave partial-RoPE + BF16 SWA Paged KV Scatter`（兼容 `INT8_LONG_KV=1`，`NPUGraph` 零回退；自带 `import os` 不再依赖 `0006`；L3 实测 `8K c=1 23.39→22.89 ms (-2.14%)`，高精度/并发/Prefill 无损） |
| `patches/0017-v41-a2-ascendc-decode-kernels.patch` | `L3 local-only` | — | `local-v0.35` | 由原 `0017`–`0021` 合并（无功能改动，输出树逐字节一致），涵盖 4 文件（`model.py`、`w4a8.py`、`dsa_v41.py`、`token_dispatcher.py`）与 `kernels/a2_decode/` 源码：**(1) `mhc_a2` V7b**（`V6b` 融合 `DynamicQuant` + Router Gate BF16→FP32 + Phase-1 零重叠预取 `gate_preload_w` + 默认 `MHC_GATE_L2_CACHE=1`，`M=1..96`/异常值/`NPUGraph` 逐位一致、`racecheck` 5/5 零竞态，L3 `8K c=16 39.25 ms / Util 64.4%`、`128K c=16 42.83 ms`；`DSV41_OPT_MHC=1`、`DSV41_OPT_MHC_MAX_M=4096`、`DSV41_OPT_MHC_CAPTURE_MAX_M=96`、`DSV41_OPT_MHC_FUSE_DQ=1`、`DSV41_OPT_MHC_FUSE_GATE=1`、`DSV41_OPT_MHC_GATE_MAX_M=96`、`DSV41_OPT_MHC_SO`；源码 `kernels/a2_decode/mhc_a2/`）；**(2) `ep20_mid`**（EP8 W4A8 NZ 直读 MoE，20-block grid，`1<=T<=48`、`N>64` 排序修复、UB `640`；`DSV41_OPT_EP8_MOE=1`、`DSV41_OPT_EP8_MAX_T=48`、`DSV41_OPT_EP8_SO`；源码 `kernels/a2_decode/ep8_a2/`）；**(3) `qb8`**（融合 Q_B W8A8 + partial-RoPE mode 6，`1<=M<=128`，含 `DSV41_OPT_ROPE_*` 兼容垫片转发 `0016`；`DSV41_OPT_QB8=1`、`DSV41_OPT_QB8_MODE=6`、`DSV41_OPT_QB8_MAX_M=128`、`DSV41_OPT_QB8_SO`；源码 `kernels/a2_decode/qkv_a2/`）；**(4) `lx_w8a8_nz`**（原位 `FRACTAL_NZ` `zN` 零显存 W8A8 线性核 `-DLX_KCHUNK=1024`，含 `shared_down` 专核 `sd96` `M=49..192` 与 `_patched_dq` 透传钩子；`DSV41_OPT_W8A8_NZ=1`、`DSV41_OPT_W8NZ_SD_MAX_M=192`、`DSV41_OPT_W8NZ_*`、`DSV41_OPT_W8A8_NZ_SO`；源码 `kernels/a2_decode/w8a8_nz/`）；**(5) `lx_rope_scatter`**（40-AIV AscendC 融合 `interleave partial-RoPE + BF16 SWA KV Scatter`，`1<=M<=192`、`ACLGraph` 安全，BF16/FP32 cos/sin 逐位一致、`racecheck` 零竞态，替代 `M<=192` 的 `InplacePartialRotaryMul + ScatterNdUpdateSk` / Triton 路径；`DSV41_OPT_ROPE_SCATTER_A2=1`、`DSV41_OPT_ROPE_MAX_M=192`、`DSV41_OPT_ROPE_SCATTER_A2_SO`；源码 `kernels/a2_decode/rope_scatter_a2/`）；**(6) `MoeInitRoutingV3` DQ 复用**（`TokenDispatcherWithAllGather.token_dispatch` 复用 `torch_npu._lxr_mhc_dq_cache` 走 `quant_mode=-1`；`DSV41_OPT_MOE_INIT_REUSE_DQ=1`；L3 `c16_8k 24.36→17.14 us`） |
| `patches/0018-v41-qli-v2-a2-opt.patch` | `L2 upstreamable` | — | `local-v0.35` | 优化 Ascend 910B `QuantLightningIndexerV2` 及 `Metadata` 核：(1) 移除 AIC `KeyNd2NzForPA` 冗余同页判断；(2) AIV `ProcessVec1` 向量化 `Adds` 拷贝、缩窄 `MergeSort` 宽度至 `min(topkWidth_, cuS2LenVecAlign)`、Block-0 跳过合并、阈值门控 `CompareScalar+GatherMask` 压缩并外提 `GetKeyScale+Cast`；(3) 经未用 `metadata[1022..1023]` 为长上下文（`maxS2 >= 16384`, `gSize=32`, `topk<=1024`）自适应切换 `s1BaseSize=8`（短序列保持 `4`），消除 MTP=5 (`q_len=6`) KV cache 重复读取（注：`s1BaseSize=8` 面向 `VLLM_ASCEND_V41_QLI_NO_CANDIDATE=1` / 非 consumer 模式；随 `0013+0015` 一并编入 `custom_opp_int8kv` OPP） |
| `patches/0019-v41-a2-async-device-metadata.patch` | `L2 upstreamable` | — | `local-v0.35` | 在 A2（`not uses_a5_packed_cache()`）上启用图外异步 `TargetDeviceMetadata(capture_producers=False)` 与 `torch.npu.ExternalEvent`（含防 `FULL` graph replay 二次 `wait` 死锁与缺任务 fail-fast 保护），并在 `replay_start is not None` 路径复用 `replay_smla_plans[replay_key]` 跨组去重 `SparseFlashMlaMetadataVllm`；受 `DSV41_OPT_ASYNC_DEV_META=1` / `DSV41_OPT_REPLAY_SMLA_DEDUP=1` 控制。纯 Decode 元数据 `NonOvlp` 由 `100%` 降至 `23.2%–25.1%`（`QLIMetadata` `2.0%–3.4%`），混合 P+D 突发 `smla/st` `8.70→4.00`、`wait -74%` |
| `patches/0020-v41-int8-long-kv-pd-mooncakev2.patch` | `L2 upstreamable` | 关联 `#23515` | `local-v0.35` | 在 `0014` 基础上放行 `MooncakeConnectorV2` 与 `int8_swa_bf16` 共存（支持 PD 分离 KV 传输） |
| `patches/0021-v41-int8-long-kv-multiconnector.patch` | `L2 upstreamable` | 关联 `#23515` | `local-v0.35` | 在 `0020` 基础上放行全部子连接器均为 `AscendStoreConnector`/`MooncakeConnectorV2` 的 `MultiConnector` 与 `int8_swa_bf16` 共存（A2/A3 通用） |
| `patches/0022-v41-wo-a-3d-nz-storage.patch` | `L2 upstreamable` | — | `local-v0.35` | 修复上游 `v0.35.0rc1` `ops/linear.py` 在 `weight_nz_mode=2` 下 3D `wo_a` 沿用旧 2D `NPUStorageDesc` 导致 `aclnnTransposeBatchMatMulWeightNz` 报 4D NZ 存储维度错误（改用 `layer.weight.data = weight`） |
| `patches/0023-v41-a3-triton-decode-opts.patch` | `L2 upstreamable` | — | `local-v0.35` | A3（910C）Decode 融合 Triton 优化包（仅入 `series.a3.conf`，9 文件 `+447/-37`）：(1) 单核融合 `kv_norm + partial RoPE + SWA write`（`dsv41_swa_cache.py`，`M<=96` rowwise / `M<=192` persistent）；(2) DSpark 贪心采样 BF16 NaN 融合清理（`dspark_nan_to_neginf.py`，`M<=32`）；(3) 融合 RoPE `cos/sin` 查表（`dsv41_rope_gather.py`，`M<=192`）；(4) 融合 C2 cache 长度与残差（`dsv41_cache_lengths.py`）；(5) 双层共享 Engram 历史哈希（`engram_hash.py` + `hash_state.py`，`M<=96`） |
| `patches/0024-v41-a3-async-device-metadata.patch` | `L2 upstreamable` | — | `local-v0.35` | **仅入 `series.a3.conf`**：A3 `FULL_DECODE_ONLY` 图外异步 `TargetDeviceMetadata(capture_producers=False)` + `torch.npu.ExternalEvent`（适配 `v0.35` `device_metadata.py`/`aclgraph_utils.py`/`model_runner.py`，受 `VLLM_ASCEND_V41_A3_ASYNC_METADATA=1` 门控，默认 0） |
| `patches/0025-v41-a3-ascendc-decode-kernels.patch` | `L3 local-only` | — | `local-v0.35` | **仅入 `series.a3.conf`**：面向 A3 `9362`（`20-AIC / 40-AIV, dav-2201`）的 Dynamo `fullgraph=True` 叶子 `direct_register_custom_op` 封装版 AscendC Decode 内核钩子（`mhc_a3` V8 BF16-Gate `forward_gate`、`qb8`、`lx_w8a8_nz:shared_down/indexer_wq_b`），含 `fused_moe.py` `_has_precomputed_router_logits()` 兼容 `v0.35` `is_internal_router=True` 消除 43 次 `MatMulV3` 路由计算（受 `DSV41_OPT_*` 门控，默认 0） |
| `patches/0026-v41-a3-round4-smla-dedup-and-moe-w4a8.patch` | `L3 local-only` | — | `local-v0.35` | **仅入 `series.a3.conf`**：A3 Round-4 增量优化：(1) `dsa_v41.py` 跨组 SMLA Replay 元数据去重（`DSV41_OPT_REPLAY_SMLA_DEDUP=1`）；(2) `w4a8.py` 接入 `moe_w4a8_a3` 20-AIC/40-AIV W4A8 MoE 流式 INT4 NZ 内核（`DSV41_OPT_MOE_W4A8_A3=1`，默认 `MAX_M=384`、`up=256:2`、`down=256:4`，高并发自动回退原生 CANN V2，且 `_moe_w4a8_a3_eligible` 使用 `getattr` 兼容 `ep20` 自检；源码 `kernels/a2_decode/moe_w4a8_a3/`） |
| `patches/0027-v41-a3-ep8-allgather-gate.patch` | `L3 local-only` | — | `local-v0.35` | **仅入 `series.a3.conf`**：在 `ascend_forward_context.py` 增加 `DSV41_OPT_EP8_FORCE_ALLGATHER=1` 门控（仅在 `DP=1 && EP=8` 时将 A3 MoE 通信路径由默认 `MC2` 切为 `AllGatherCommImpl`），使 `2×独立 TP8+EP8`（双机 1P2D）与单机 1P1D 可激活融合 `ep8_a3` / `ep20_mid` 核（`DSV41_OPT_EP8_MOE=1`）；`DP2×TP8+EP16` 与 Prefill 下默认 0 完全静默 |
| `patches/0028-v41-a3-hop8-ipc-allreduce-and-fuse-add.patch` | `L3 local-only` | — | `local-v0.35` | **仅入 `series.a3.conf`**：新增 8 路直写 IPC P2P BF16 AllReduce（`hop8_a3`，`DSV41_OPT_HOP8_AR=1`, `DSV41_OPT_HOP8_MAX_M=24`）及 MoE 尾部 `routed + shared` 融合归约（`DSV41_OPT_HOP8_FUSE_ADD=1`，消除 43 次 `ForeachAdd`），配套 `kernels/a2_decode/hop8_a3/` 与 `kernels/a2_decode/ep8_a3/`（`hybrid_full20`：`T=6` 跨专家 NZ 预取 `24×192/20×256`，`T>=12` 20 核留 4 Cube 供并行共享专家）；默认 0 完全静默 |
| `patches/0029-v41-pcp-decoder-tail-skip-pr28815.patch` | `L1 upstream-backport` | `vllm-ascend#28815` (OPEN) | `backported-v0.35` | 将 `--swa-bounded-replay` 非末块 chunk 跳过 decoder 层（`L21–L39`）扩展至 `PCP > 1`（纯 Python 单文件 `decoder_replay_state.py`，A2/A3 通用）；8 卡 A3 `PCP2×TP4+EP8 @ BAT=8192` 实测冷 Prefill 提速 `+3.6% ~ +7.7%`、`734K×C4` 提速 `+7.9%`，20K NIAH 精度无损 |
| `patches/1001-mm-encoder-data-parallel.patch` | `L3 local-only` | — | `rebased-v0.35` | 多模态 encoder 数据并行开关 |
| `vllm-fast-greedy-argmax.patch` | `L2 upstreamable` | — | `local-v0.35` | 仅在 `VLLM_ASCEND_V41_FAST_GREEDY_ARGMAX=1` 时跳过 `greedy_argmax` 对 129K 词表的 `isnan` 扫描，直接 `logits.argmax(dim=-1)` |
| `vllm-ttft-cpu-opt.patch` | `L2 upstreamable` | `vllm#75774` (OPEN) | `slimmed-v0.35` | `detokenizer.py` hunk 随上游 `#67153` 退休；保留 `validate_token_ids` C 级快路径与 `array('i')` 零拷贝 SHA-256 block hash |
| `vllm.patch` | `L3 local-only` | — | `rebased-v0.35` | `deepseek_v41_encoding.py` 控制 token 零宽空格逃逸与空 developer content 保护 |

> A2 decode 打包说明：`0017-v41-a2-ascendc-decode-kernels.patch` 由原 `0017`–`0021` 合并，仅含经 L1+L2+L3 验证的 `mhc_a2`/`ep20_mid`/`qb8`/`w8a8_nz`/`rope_scatter_a2`/DQ 复用钩子（`.so` 搜 `/workspace/a2_decode_kernels/<kernel>/`，`start-server.sh` 按源码 sha256 在 `$SRC_DIR/a2_decode_kernels/` 编译缓存）；已否决实验 `WQ_WKV`/`META_ASYNC`/`QKV_FUSE`/`wo8` 未打包。内核思路 adapted 自 `chiro2001/dsv41-910-latency`（MITNC-1.1，clean A2 adaptation），见 `kernels/a2_decode/README.md`。

## 已退休补丁（已从工作树删除，仅留 git 历史）

| Patch | 退休原因 |
| --- | --- |
| `patches/0003-dsa-v1-o-proj-2d.patch` | 上游 `vllm-ascend#21782`（`8a26fe80a`）已内置单组 `wo_a` 2D matmul 派发 |
| `patches/0101-kvpool-mrv2-resume.patch` | 上游 `vllm-ascend#19567`（`1b06b6cc6`）已内置等价修复 |
| `patches/0011-v41-long-kv-int8.patch` | 在 `v0.35.0rc1` 分支中由上游方案 `0013`（`#23515` G64 INT8）+ `0014`（Mooncake 适配）替代，避免与上游长期分叉 |
| `vllm-1214.patch` | 核心能力（`DeepseekV41Renderer` `tokenize=True`、sentinel 控制 token 隔离）已进入 `vllm v0.35.0` 原生代码，空 developer content 由 `vllm.patch` 覆盖 |
| `vllm-ec.patch` | 上游 `vllm#65534` 已合入 `vllm v0.35.0` |
