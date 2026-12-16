# AGENTS.md — 交接、避坑与优化记录

面向接手本仓库的**人或 AI agent**。`README.md` 只讲「怎么部署与当前实测数据」，本文档讲「仓库内部机制、踩坑记录、以及**已经验证/否决过的优化路线**（避免重复试错）」。**动手前先读 §1 和 §5。**

- **当前主线基座（`main` / `v0340`）**：`vllm-ascend v0.34.0rc1`（`f76408ca5`）、`vllm v0.34.0`（`62d4bc3c7`）、CANN `9.3.0`、Python `3.12.13`、`memcache_hybrid 1.3.1`、Model Runner V2（上游已移除 MRV1）。
- **唯一配置源**：`base.conf`（镜像、镜像 ID、树目录 `tree-v0340/`、PGO 路径 `rc2/pgo/optim/pgo/`）。**禁止在脚本别处写死镜像名或 Python 版本号**（写死 Python 版本会让 PGO 静默失效，见 §6）。
- **分支策略**：一个分支对应一个基座（`main`/`v0340` 为当前主线；`v0320`、`v0300`、`v2`、`v1` 为历史归档，各自树目录与 PGO 分家，互不覆盖）。

---

## 1. 四条硬约束（违反会静默出错）

1. **补丁只能基于镜像内的源码树**，不能 `git clone` 上游再打。镜像内预编译的 `.so` / `vllm-rs` 被 `.gitignore` 排除，必须与镜像配对；`start-server.sh` 已做前置硬校验。
2. **改任何 patch 或 `series.conf` 必须触发重建树**。脚本通过**序列指纹**（`series.conf` + 各 patch md5 + `vllm.patch`）对比 `$SRC_DIR/.patches-applied` 决定是否重建。**不要改成“仅判断标记文件存在”**。
3. **5 个 gate 少传不会报错，只会静默掉性能**。它们默认全 `0`，在 import 期读取并固化进图，只能重启切换。`start-server.sh` 有两道防护（建树后校验 `envs.py` 定义、`WAIT=1` 校验 V2 标记），修改时勿削弱。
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
| `series.conf` / `patches/` / `vllm.patch` | 4 个 `vllm-ascend` 补丁（`0001`/`0002`/`0004`/`0005`）+ 1 个 `vllm` 补丁 |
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

- **`PASSTHRU_ENVS_STR`**：包含 **5 个 `VLLM_ASCEND_*` gate** + **`HCCL_OP_EXPANSION_MODE=AIV`**（共 6 条）。前 5 条受 `envs.py` 定义校验，`AIV` 不受校验——**改动时务必保留 `AIV`，否则静默慢 ~10%**。
- **`ALLOW_FOREIGN`**：默认放行 `deepseek-v4`（历史占位容器，勿动）。
- **`set -euo pipefail` 安全**：读取可能不存在的文件必须 `|| true` 兜底。
- **退出码**：`0`=`DRY_RUN` 正常结束；`1`=前置条件缺失/镜像或构建产物缺失/apply 失败；`2`=端口或 8 卡占用；`3`=gate 未定义或容器未创建；`4`=日志无 V2 worker 标记；`6`=KV MetaService 端口/就绪异常。

### 5 个保留 Gate（均为 import 期读取、重启生效）

```text
VLLM_ASCEND_V41_TRITON_SLOT_MAPPING   单 launch Triton 槽位映射
VLLM_ASCEND_ROPE_INDEX_SELECT         cos/sin 走 index_select
VLLM_ASCEND_V41_MOE_MASK_RANGE        连续 expert 区间比较
VLLM_ASCEND_V41_QLI_NO_CANDIDATE      每层走 mode 3，关掉两级候选
VLLM_ASCEND_V41_ENGRAM_WKV_TP         engram wkv 按输出维 TP 分片（每卡省 ~550 MB 换 KV）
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

- 无插桩下 `bench.py` 测得 `128K c=16` 比 `8K c=16` 慢 **+14.57 ms/步**（60.17 vs 45.60 ms），但**纯 decode 窗口（全流首 token 到齐后）实际只差 +1.81 ms/步**（49.27 vs 47.46 ms）。
- 其余约 **12.8 ms** 来自 **128K 每请求末尾 128-token prefix cache miss**（`cached_tokens=130944/131072`）：16 流错峰进入，残差 prefill 与 decode 混批，既把 TTFT 拖到单发 `0.88 s` / 16 并发中位 `4.56 s`，又拉高整请求 ITL。

---

## 5. 已验证与已否决的优化路线（勿重复试错）

### 5.1 已采纳（默认开启）

| 项 | 收益 | 生效自证 / 约束 |
|---|---|---|
| 5 个 V4.1 gate + `0005` 标量化槽位映射 | 综合显著加速 + 每卡省 ~550 MB 显存 | `docker inspect` 核对 5 个 `VLLM_ASCEND_*=1` |
| `HCCL_OP_EXPANSION_MODE=AIV` | 通信 −42%，每步 −10.8% | plog 8/8 rank 含 `aivMode[1]`；**与 `HCCL_DETERMINISTIC=true` 冲突** |
| `MULTISTREAM_SHARED_EXPERT=1` | 每步 −1.3% ~ −4.6% | 日志含 `Shared expert split computation validation passed`；与 `enable_fused_mc2!=0` 互斥 |
| PGO `libpython3.12.so.1.0` | 每步 −3.2% ~ −5.1% | 路径由 `base_pgo_dest` 探测，须与镜像 Python 小版本匹配（3.12.13） |

### 5.2 已实测否决（不要再开）

| 开关 / 方向 | 测试基座 | 实测结果 | 否决原因 |
|---|---|---|---|
| `enable_flashcomm1=true` | v0.30/v0.32 | 每步 **+8% ~ +22%** | 砍掉非 TP 倍数 capture 桶，低并发拆通信净亏 |
| `VLLM_ASCEND_V41_QLI_NO_CANDIDATE=0` | `v0.34.0rc1` (2026-12-16) | 纯 decode `c=16`：8K **+4.47%**、128K **+5.33%**；TTFT 略升 | 即使在 128K 高并发下，mode 3 无候选仍全面胜出 |
| `enable_fused_mc2=2`（A2 MegaMoE，需 `HCCL_BUFFSIZE=600`） | `v0.34.0rc1` (2026-12-16) | 纯 decode `c=16`：8K **+15.6%**、128K **+19.8%**；bench `c=1/8/16` 全档 **+12% ~ +45%**；KV 容量 **−7.46%** | 默认 400 MiB CCL buffer 直接报错（要求 ≥534 MiB）；调大后固定开销过大且被迫关闭 shared-expert multistream |
| `SPEC_TOKENS=10` | rc2/v2 | 实测更差 | 仅用默认 `5`（需为 `n_predict=5` 整数倍） |

### 5.3 已盘点确认 A2/TP8/W4A8 不适用或收益见底（无需再试）

- **硬件/拓扑不适用**：`enable_fused_mc2=3`（shared-expert fusion，仅 A3/A5，A2 报 `NotImplementedError`）；`expert_offload_config`（仅 A5/TP1）；`finegrained_tp_config` 新字段（要求 TP1 或 GLM/Kimi）；`fp8_mode="native"`（当前权重为 `W4A8_DYNAMIC`）；`sparse_mla_shard_q` / `indexer_decode_cp` / `VLLM_USE_FUSED_MQA_TOPK` / `VLLM_SPARSE_INDEXER_MAX_DECODE_LOGITS_MB`（仅 CUDA/SM100/ROCm，vllm-ascend 无引用）。
- **阈值不触发 / 静默无效**：`quantized_all_reduce_config`（TP8 break-even 60 MiB，decode 单次载荷仅 0.94 MiB，降阈值净亏）；直接设 `attention_config.indexer_kv_dtype=int8/fp8`（当前 indexer 投影为 `W8A8_DYNAMIC` 且 A2 无 `NATIVE_INT8_SPARSE`，layer 过滤匹配 0 层，静默 no-op，需补丁适配）。
- **已见底 / 上限过低**：Python host 调度（host-covered gap = 0.0 ms）；EPLB（单机随机偏斜，上限 <4%）；DSpark draft `lm_head` 量化（上限 ~0.23 ms/步）。

### 5.4 后续高优先级候选方向（待推进）

1. **128K 残差 Prefill / TTFT 定位与优化**：查清 99.9% cache hit 时末尾 128-token prefill 单发耗时 `0.88 s` / 16 并发 `4.56 s` 的根因（prefill Indexer vs Attention vs chunked-prefill 调度）。
2. **`HcPre` / `HcPost` + `RmsNorm` 融合**（共 7.48 ms/步，占 15.5%）：评估 Triton 融合 kernel 减少访存与 launch，全场景通用。
3. **A2 Indexer KV 低比特/带宽优化**（128K 占 5.46 ms，256K/512K 线性放大）：评估适配 `W8A8_DYNAMIC` 的 Indexer C8 缓存路径。

---

## 6. 历史事故与常见排障

| 现象 / 事故 | 根因 | 处理 / 防护 |
|---|---|---|
| 改补丁未生效 | 旧判据只看 `.patches-applied` 存在 | 已改为序列指纹；强重建删 `$SRC_DIR/.patches-applied` |
| PGO 静默失效（白丢 3~5%） | 容器内路径写死 python 小版本，docker 自动建空目录导致解释器仍加载自带库 | 已改为 `base_pgo_dest` 实时探测镜像内 `LIBDIR`；**凡带版本号的挂载禁止写死** |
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
