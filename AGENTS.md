# AGENTS.md — 交接、避坑与优化记录

面向接手本仓库的**人或 AI agent**。`README.md` 只讲「怎么部署与当前实测数据」，本文档讲「仓库内部机制、踩坑记录、以及**已经验证/否决过的优化路线**（避免重复试错）」。**动手前先读 §1 和 §5。**

- **当前主线基座（`main` / `v0340`）**：`vllm-ascend v0.34.0rc1`（`f76408ca5`）、`vllm v0.34.0`（`62d4bc3c7`）、CANN `9.3.0`、Python `3.12.13`、`memcache_hybrid 1.3.1`、Model Runner V2（上游已移除 MRV1）。
- **唯一配置源**：`base.conf`（镜像、镜像 ID、树目录 `tree-v0340/`、PGO 路径 `rc2/pgo/optim/pgo/`）。**禁止在脚本别处写死镜像名或 Python 版本号**（写死 Python 版本会让 PGO 静默失效，见 §6）。
- **分支策略**：一个分支对应一个基座（`main`/`v0340` 为当前主线；`v0320`、`v0300`、`v2`、`v1` 为历史归档，各自树目录与 PGO 分家，互不覆盖）。

---

## 1. 四条硬约束（违反会静默出错）

1. **补丁只能基于镜像内的源码树**，不能 `git clone` 上游再打。镜像内预编译的 `.so` / `vllm-rs` 被 `.gitignore` 排除，必须与镜像配对；`start-server.sh` 已做前置硬校验。
2. **改任何 patch 或 `series.conf` 必须触发重建树**。脚本通过**序列指纹**（`series.conf` + 各 patch md5 + `vllm.patch`）对比 `$SRC_DIR/.patches-applied` 决定是否重建。**不要改成“仅判断标记文件存在”**。
3. **6 个 gate 少传不会报错，只会静默掉性能**。它们默认全 `0`，在 import 期读取并固化进图，只能重启切换。`start-server.sh` 有两道防护（建树后校验 `envs.py` 定义、`WAIT=1` 校验 V2 标记），修改时勿削弱。
4. **`README.md` 只写现状，不写历史**。退役补丁、踩坑过程、已否决实验全部记在本文档，不塞进 `README.md`。

---

## 2. 仓库结构与补丁清单

| 路径 | 作用 |
|---|---|
| `README.md` | 部署指引 + 当前基座实测数据（用户向） |
| `AGENTS.md` | 本文件：内部机制、避坑指南、优化路线与否决记录 |
| `base.conf` / `base.sh` | 基座唯一配置源 + PGO 容器内 LIBDIR 实时探测 |
| `start-server.sh` | 唯一起服入口（`DRY_RUN=1` / `PREPARE_ONLY=1` / `FORCE=1` / `WAIT=1`） |
| `kv_offload.sh` | Memcache 外部 KV 池管理（默认 `KV_DRAM_GB=16`，整机 128 GiB） |
| `series.conf` / `patches/` / `vllm.patch` | 6 个 `vllm-ascend` 补丁（`0001`/`0002`/`0004`/`0005`/`0006`/`0007`）+ 1 个 `vllm` 补丁 |
| `bench/bench.py` | 标准无依赖压测脚本（基于 `/metrics` 引擎计数器统计 `itl_ms`、`A_spec`） |
| `tests/` | 单元测试（依赖外部 `_mock_deps`，仓库内不可直接跑） |

### 升级新基座的标准流程（三路复演）

不要用 `git apply --check` 估工量（上下文漂移会报大量假冲突）。用三路复演：

```bash
git init -q -b main . && cp -a <旧基座目标文件> . && git commit -m base_old && git tag base_old
<应用现有补丁> && git commit -m ours && git tag ours
git checkout base_old && cp -a <新基座同名文件> . && git commit -m base_new && git tag base_new
git checkout -b replay ours && git rebase base_new   # 真实冲突数
```

然后改 `base.conf` → 重生成补丁 → `PREPARE_ONLY=1` 建新树 → `DRY_RUN=1` 校验命令 → 起服验收。

---

## 3. `start-server.sh` 关键机制与退出码

- **`PASSTHRU_ENVS_STR`**：包含 **6 个 `VLLM_ASCEND_*` gate** + **`HCCL_OP_EXPANSION_MODE=AIV`** + **`VLLM_USE_BREAKABLE_CUDAGRAPH=1`**（共 8 条）。前 6 条受 `envs.py` 定义校验，`AIV` 与 `VLLM_USE_BREAKABLE_CUDAGRAPH`（上游运行时分段图开关，与 `0007` 和 `FULL_AND_PIECEWISE` 配套）不受校验——**改动时务必保留 `AIV`，否则静默慢 ~10%**。
- **`ALLOW_FOREIGN`**：默认放行 `deepseek-v4`（历史占位容器，勿动）。
- **`set -euo pipefail` 安全**：读取可能不存在的文件必须 `|| true` 兜底。
- **退出码**：`0`=`DRY_RUN` 正常结束；`1`=前置条件缺失/镜像或构建产物缺失/apply 失败；`2`=端口或 8 卡占用；`3`=gate 未定义或容器未创建；`4`=日志无 V2 worker 标记；`6`=KV MetaService 端口/就绪异常。

### 6 个保留 Gate（均为 import 期读取、重启生效）

```text
VLLM_ASCEND_V41_TRITON_SLOT_MAPPING   单 launch Triton 槽位映射
VLLM_ASCEND_ROPE_INDEX_SELECT         cos/sin 走 index_select
VLLM_ASCEND_V41_MOE_MASK_RANGE        连续 expert 区间比较
VLLM_ASCEND_V41_QLI_NO_CANDIDATE      每层走 mode 3，关掉两级候选
VLLM_ASCEND_V41_ENGRAM_WKV_TP         engram wkv 按输出维 TP 分片（每卡省 ~550 MB 换 KV）
VLLM_ASCEND_V41_TP_SHARD_QLI          decode 阶段按请求 TP 分片计算 QLI 并 AllGather（需 QLI_NO_CANDIDATE=1）
```

> 注：原 `VLLM_ASCEND_V41_O_PROJ_2D`（`0003`）已由 `v0.34.0rc1` 上游 `#21782` 内置（`M<=128` 自动走 2D matmul）；原 V1 的 6 个 `VLLM_ASCEND_DSPARK_*` 在 V2 不生效，已彻底移除。

---

## 4. 性能剖面基线（`v0.34.0rc1` + `1214`，`c=16`）

### 4.1 剖面采集口径

- 起服加 `PROFILER=1`（不改变图编译哈希），**profiled 窗口时延虚高，只看构成与占比，吞吐/时延以无插桩为准**。
- 用 `rc2/bench/probe_prof.py` 等 16 流全部首 token 到齐后再 `/start_profile`（避免混入 prefill）；trace 写宿主机 `/tmp`（504G tmpfs），在容器内离线调用 `torch_npu.profiler.profiler.analyse()` 解析 rank 0。
- V2 单步 marker 为 `_compute_slot_mappings_kernel`（仅取单一序列，勿混用两个相距 0.017 ms 的 marker）；V2 gap 归因用 `gap_attr.py`（`overlap.py` 仅适用 V1）。

### 4.2 算子级耗时版图（2026-12-16 AI002 实测，profiled step wall：8K 48.19 ms / 128K 49.00 ms）

| 类别 | 8K (ms / 占比) | 128K (ms / 占比) | 核心观察 |
|---|---:|---:|---|
| **MoE FFN**（routed + shared） | 17.63 (36.6%) | 13.47 (27.5%) | 最大计算桶（`GroupedMatmulSwiglu` + `GroupedMatmulWeightNz`） |
| **HcPre + HcPost + RmsNorm** | **7.48 (15.5%)** | **7.49 (15.3%)** | `HcPre` 3.48 (86 calls) + `HcPost` 1.68 (86 calls) + `RmsNorm` 2.31 (186 calls) |
| 其他 dense / RoPE / DynamicQuant / Engram | 9.24 (19.2%) | 9.28 (19.0%) | 分散在 224+ 次小 matmul 与量化 |
| **DSA Attention**（`SparseFlashMla` 等） | 5.91 (12.3%) | 6.04 (12.3%) | 不随上下文长度增长 |
| **Lightning Indexer / QLI** | 1.48 (3.1%) | **6.28 (12.8%)** | **唯一随上下文暴涨**：`VllmAscendQuantLightningIndexerV2`（8 calls）从 0.72 → **5.46 ms**（+4.74 ms） |
| **通信 HCCL**（88 AllReduce + 7 AllGather） | 5.15 (10.7%) | 4.98 (10.2%) | **通信与计算重叠 0.0%** |
| **DSpark Draft**（compute） | 4.13 (8.6%) | 4.13 (8.4%) | 3 层 draft，已进图（32/32） |
| **Device Gap / Host** | 1.55 (3.2%) | 1.47 (3.0%) | host-covered **0.0 ms（host 侧已无可削空间）** |

### 4.3 128K 关键认知（防止误归因）

- 无插桩下默认单线程 renderer（`--renderer-num-workers 1`）测得 `128K c=16` 比 `8K c=16` 慢 **+14.57 ms/步**（60.17 vs 45.60 ms），但**纯 decode 窗口实际只差 +1.81 ms/步**（49.27 vs 47.46 ms）。
- 残差 1 / 16 / 128 token 的 TTFT 几乎一致（0.82–0.89 s）；单发 0.88 s 由 **前端 131K tokenize (~0.44 s)** + **worker eager prefill host 派发 (~0.44 s，NPU 计算仅 54 ms，349 ms 为 rank 到达偏斜等 AllReduce)** 两半构成。
- 16 并发下默认单线程 tokenize 串行排队 6.3 s 导致请求错峰混批；开启 **`RENDERER_NUM_WORKERS=8`** 后，16 并发 tokenize 降到 1.34 s（−78.8%），`128K c=16` TTFT 从 4.48 s 降至 **2.16 s（−51.7%）**，整请求 ITL 从 60.17 ms 降至 **52.61 ms（−12.6%）**。

---

## 5. 已验证与已否决的优化路线（勿重复试错）

### 5.1 已采纳（默认开启）

| 项 | 收益 | 生效自证 / 约束 |
|---|---|---|
| 6 个 V4.1 gate + `0005` 标量化槽位映射 + `0006` TP8 QLI 分片 | 综合显著加速 + 每卡省 ~550 MB 显存；`0006` 令 128K c=8/c=16 ITL 再降 **−8.3%/−8.8%**、256K c=8 纯 decode 降 **−12.3%** | `docker inspect` 核对 6 个 `VLLM_ASCEND_*=1`（`TP_SHARD_QLI` 依赖 `QLI_NO_CANDIDATE=1`） |
| `HCCL_OP_EXPANSION_MODE=AIV` | 通信 −42%，每步 −10.8% | plog 8/8 rank 含 `aivMode[1]`；**与 `HCCL_DETERMINISTIC=true` 冲突** |
| `MULTISTREAM_SHARED_EXPERT=1` | 每步 −1.3% ~ −4.6% | 日志含 `Shared expert split computation validation passed`；与 `enable_fused_mc2!=0` 互斥 |
| PGO `libpython3.12.so.1.0` | 每步 −3.2% ~ −5.1% | 路径由 `base_pgo_dest` 探测，须与镜像 Python 小版本匹配（3.12.13） |
| `RENDERER_NUM_WORKERS=8` | 128K c=16 TTFT −51.7%、ITL −12.6%、吞吐 +27.1%；8K 无回归 | 启动参数含 `--renderer-num-workers 8`；已接近 token-id 绕过前端的下限，暂无需调至 16 |

### 5.2 已实测否决（不要再开）

| 开关 / 方向 | 测试基座 | 实测结果 | 否决原因 |
|---|---|---|---|
| `enable_flashcomm1=true` | v0.30/v0.32 | 每步 **+8% ~ +22%** | 砍掉非 TP 倍数 capture 桶，低并发拆通信净亏 |
| `VLLM_ASCEND_V41_QLI_NO_CANDIDATE=0` | `v0.34.0rc1` (2026-12-16) | 纯 decode `c=16`：8K **+4.47%**、128K **+5.33%**；TTFT 略升 | 即使在 128K 高并发下，mode 3 无候选仍全面胜出 |
| `enable_fused_mc2=2`（A2 MegaMoE，需 `HCCL_BUFFSIZE=600`） | `v0.34.0rc1` (2026-12-16) | 纯 decode `c=16`：8K **+15.6%**、128K **+19.8%**；bench `c=1/8/16` 全档 **+12% ~ +45%**；KV 容量 **−7.46%** | 默认 400 MiB CCL buffer 直接报错（要求 ≥534 MiB）；调大后固定开销过大且被迫关闭 shared-expert multistream |
| `SPEC_TOKENS=10` | rc2/v2 | 实测更差 | 仅用默认 `5`（需为 `n_predict=5` 整数倍） |

### 5.3 已盘点确认 A2/TP8/W4A8 不适用或收益见底（无需再试）

- **硬件/拓扑不适用**：`enable_fused_mc2=3`（shared-expert fusion，仅 A3/A5，A2 报 `NotImplementedError`）；`expert_offload_config`（仅 A5/TP1）；`finegrained_tp_config` 新字段（要求 TP1 或 GLM/Kimi）；`fp8_mode="native"`（当前权重为 `W4A8_DYNAMIC`）；`sparse_mla_shard_q` / `indexer_decode_cp` / `VLLM_USE_FUSED_MQA_TOPK` / `VLLM_SPARSE_INDEXER_MAX_DECODE_LOGITS_MB`（仅 CUDA/SM100/ROCm，vllm-ascend 无引用）。
- **阈值不触发 / 静默无效**：`quantized_all_reduce_config`（TP8 break-even 60 MiB，decode 单次载荷仅 0.94 MiB，降阈值净亏）；直接设 `attention_config.indexer_kv_dtype=int8/fp8`（对 V4.1 无效；源码实证 `cache_config.py:88-109` 与 `indexer.py:176-182` 在 A2 上默认已硬编码 Indexer K cache 为 INT8 + FP16 scale（C8），且 `aic-ascend910b-ops-info.json` 证实 `VllmAscendQuantLightningIndexerV2` 在 910B 上仅支持 `int8` Q/K；更低比特 MXFP4/C4 为 A5 专属硬件能力 `DSV41_PACKED_CACHE`，A2 无硬件算子）。
- **已见底 / 上限过低**：Python host 调度（host-covered gap = 0.0 ms）；EPLB（单机随机偏斜，上限 <4%）；DSpark draft `lm_head` 量化（上限 ~0.23 ms/步）。

### 5.4 后续候选方向（按 ROI 排序，基线见 `106.2:/tmp/base_v0340_r8/BASELINE_SUMMARY.md`）

- **基线快照（`v0.34.0rc1` + `RENDERER_NUM_WORKERS=8`）**：纯 decode `8K c=16` **47.26 ms**、`128K c=16` **47.82 ms**、`256K c=8` **41.65 ms**；128K residual prefill（16-token miss）TTFT `c=1` **883.2 ms**、`c=16` **2103.4 ms**。
1. **[已采纳 · `0007-breakable-piecewise-swa-replay.patch`] Breakable `PIECEWISE` ACLGraph + SWA Bounded Replay**：放弃 FX 拆分路线（此前 `splitting_ops` 路线会导致 SWA replay 被禁用、冷 131K 退化至 98.95 s 且 128K `c=16` decode 疑退化 +5.7%），改用上游运行时分段开关 `VLLM_USE_BREAKABLE_CUDAGRAPH=1` + `FULL_AND_PIECEWISE` + 7 个 prefill 桶 `[16,32,64,128,144,192,256]`，并在 `0007` 中完成 3 处适配：① `decoder_replay_layers.py` 在 `FULL_AND_PIECEWISE` + breakable 开启时保留 SWA bounded replay；② `model.py` 仅在 `CUDAGraphMode.FULL` 走 `captured_engram_inputs` 辅助流捕获，`PIECEWISE` 捕获绑固定缓冲区；③ `aclgraph_utils.py` 的 `ModelAclGraphManager.run_pw_graph` 在回放前调用 `prepare_engram()` 同步刷新。106.2 实测（`tree-v0340` 含 `0001..0007`）：`128K res=16 c=1` worker prefill span **479.9 → 249.7 ms（−48.0%）**、CPU ops `24,497 → 12,513`，命中全部 40 层 PIECEWISE 图（41 个 graph id）；`exp1a` `c=1` TTFT `res=1/16/128` 降至 **`0.684 / 0.717 / 0.721 s`**（6 桶 `[16..192]` 时 `res=128` 为 `0.950 s`，加 `256` 桶仅多扣 **109 tokens KV** 与 1 s 捕获）；热态后冷 131K（`cached=0`）恢复至 **`10.98 s`**（首条触发 Triton SWA kernel 编译时 98.45 s）；纯 decode **零回归**（`128K c=16` **`42.23 ms`** @ `A_spec=5.993`，`256K c=8` **`35.92 ms`** @ `A_spec=6.000`）；端到端 `8K/128K -> 1024` `c=1/4/8` TTFT 显著下降、ITL 持平略优。KV 容量由 `0006` 的 `3,587,508` 降至 `3,452,930` tokens（**−3.75%**，16.00 GiB）。剩余优化空间为 eager `dsa_v41_forward` 本体的 40 层 host 开销（约 211 ms）。
2. **[已采纳 · `0006-tp-shard-qli.patch`] TP8 Indexer QLI 按 Request 分片 + `AllGather`**：在 `dsa_v41.py`（`_build_qli_metadata`）与 `indexer.py`（`select_projected`）增加 `VLLM_ASCEND_V41_TP_SHARD_QLI=1`（需同时开启 `QLI_NO_CANDIDATE=1`），在 `num_reqs >= 2` 且等长 token 步（decode / FULL ACLGraph）按 request 分片执行 `npu_quant_lightning_indexer_v3` + `prepare_indexer_indices` 再 `tensor_model_parallel_all_gather`。实测正确性 100% 一致（`c=1/4/8/16` 全匹配）；rank0 `VllmAscendQuantLightningIndexerV2` 在 128K `c=16` 从 `5.47 → 1.04 ms`、256K `c=8` 从 `6.12 → 1.07 ms`（5.3×–5.7× 提速），8 层新增 `hcom_allGather_*` 总开销仅 `+0.10 ms`；端到端 `128K → 1024` `c=8/c=16` ITL 从 `41.62 / 52.61 ms` 降至 **`38.18 / 47.99 ms`（−8.3% / −8.8%）**，`256K c=8` 纯 decode 从 `41.65 → 36.53 ms`（**−12.3%**）。
3. **`HcPre` + `RmsNorm` AscendC 扩展融合（低优先级）**：已源码调研确认 `HcPost` 已融 residual、`HcPre` 为 CANN AscendC 算子（含 Cube matmul + 20 轮 Sinkhorn，**勿用 Triton 整算子重写**）；在 AscendC 内融合后续 `RmsNorm` 需重编译 custom op `.o`，decode 现实收益仅 **0.5~0.9 ms/步（1~2%）**。

---

## 6. 历史事故与常见排障

| 现象 / 事故 | 根因 | 处理 / 防护 |
|---|---|---|
| 改补丁未生效 | 旧判据只看 `.patches-applied` 存在 | 已改为序列指纹；强重建删 `$SRC_DIR/.patches-applied` |
| PGO `libpython3.12.so.1.0` | 每步 −3.2% ~ −5.1% | 路径由 `base_pgo_dest` 探测，须与镜像 Python 小版本匹配（3.12.13） |
| 换基座后 gate 静默失效或 `NameError` | 补丁借用上游内部辅助函数（如 `_strict_binary_env`），上游删掉后懒求值才爆 | 补丁自带 `_v41_binary_env()`，**不依赖上游非公开内部函数** |
| 换基座误报“缺构建产物” | 强校验了上游已删除的 `_rust_tool_parser.abi3.so` | 仅硬校验跨基座存在的 `.so` 与 `vllm-rs` |
| KV 池起得来但未接上 | 静默失效型；升级权重/镜像前未删旧 meta 容器 | 升级前 `docker rm -f <NAME>-mmc-meta`；核对 `grep -c 'Creating v1 connector'` = 8 |
| `TRITON_ASCEND_ARCH` 告警 | 0.32+ triton 已弃用该 env 并忽略 | 无害，勿再指望它生效 |
| 查真实代码版本 | `vllm_ascend/_version.py` 为构建期固化 | 用 `git -C $SRC_DIR/vllm-ascend log --oneline -1` |

---

## 7. 未验证边界

- 仅验证过 **单机 8 × Ascend 910B3（A2）TP8/EP8**；改 TP、多机、A3、PD 分离均未验证。
- `HCCL_OP_EXPANSION_MODE=AIV` 仅在单机 8 卡对称推理验证通过（3 个 8-rank 域下正常），其他拓扑勿直接照搬结论。
- 性能判据一律以**每步 `itl_ms`**（以及纯 decode 窗口）为准，不要用受 `A_spec` 采样波动影响 ±15% 的单次吞吐作唯一依据。
