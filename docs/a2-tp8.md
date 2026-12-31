# A2 单机 8 卡 TP8/EP8 混跑部署与实测

在 **8 × Ascend 910B3（A2）** 单机上服务 `DeepSeek-V4.1-Flash-1214-w4a8-Ascend`（兼容 `1017` 权重），基于官方 **vllm-ascend v0.35.0rc1**（Model Runner V2）。

- **基座**：`vllm-ascend v0.35.0rc1`（`4ec488863`）、`vllm v0.35.0`（`4cc0dd4`）、CANN `9.3.0.P253`、Python `3.12.13`、`triton-ascend 3.6.0+dev20261215`、`memcache_hybrid 1.3.1`
- **唯一配置源**：本目录 `base.conf`（历史基座分支 `v0340` / `v0320` / `v0300` / `v2` / `v1` 各自保留）
- **Ascend A3（910C）参考**：基于 `v0.35.0rc1` 提供已验证补丁集与 PD 部署/实测记录，见 [`docs/a3-pd-1p1d-ep16.md`](a3-pd-1p1d-ep16.md)、[`docs/a3-pd-1p2d-ep8.md`](a3-pd-1p2d-ep8.md)、[`series.a3.conf`](../series.a3.conf) 与 [`scripts/prepare-a3-tree.sh`](../scripts/prepare-a3-tree.sh)

---

## 实测数据

- **硬件与基座**：单机 8 × 910B3（A2），TP8/EP8，`DeepSeek-V4.1-Flash-1214-w4a8-Ascend`，`temperature=0`，`max_model_len=524288`（**512K**）。
- **默认开启优化**：V2 runner + 6 个性能 gate + 共享专家多流 + PGO + `HCCL_OP_EXPANSION_MODE=AIV` + Breakable ACLGraph（`FULL_AND_PIECEWISE`，20 decode 桶 + 8 prefill 桶 + SWA bounded replay）+ `STATIC_KERNEL=1`（`0008` 快照快加载）+ `0013`（上游 `#23515` G64 INT8 长 KV）+ `0014`（Mooncake 外部 KV 池）+ `0015`（上游 `#28032` `HcPre`/`A8W4 GMM` 核优化）+ **`0016`（Triton 融合 partial-RoPE + SWA scatter）** + **`0017`（A2 AscendC 算子套件：融合 `HcPost+HcPre+DynamicQuant+Router Gate`［支持 `M≤4096` 分块流水及 `M≤96` 单 pass packed Sinkhorn / 树形归约］/ EP8 W4A8 MoE / `Q_B+RoPE` / `FRACTAL_NZ` W8A8 `sd96` / AscendC `rope_scatter_a2` / `MoeInitRoutingV3` 量化复用）** + **`0018`（`QuantLightningIndexerV2` A2 核优化）** + **`0019`（A2 图外异步 `TargetDeviceMetadata` + `replay_start` SMLA 元数据去重）** + `vllm-ttft-cpu-opt.patch`。
- **KV 容量与 HBM 余量**：默认锁定 `NUM_GPU_BLOCKS_OVERRIDE=68000`（**`6,423,708 tokens / 12.25x @ 512K`**，动态 profiling 约 `69,415` 块 / `6.56M tokens`，较裸 `v0.35` BF16 `3.70M` 提升 **+73.7%**），8 卡启动稳态 HBM 占用 **`61,057–61,123 / 65,536 MiB`**（余 **`~4.3–4.4 GiB`**；预分配 2 MiB 对齐静态 workspace 覆盖 `M≤4096`）；外部 KV 池 **128 GiB**（`16 GB/rank`）。设 `INT8_LONG_KV=0` 可回退 `0010` 无损 BF16（`4.66M / 8.88x @ 512K`）。

### Decode 稳态吞吐与时延（`512K` 上下文启动）

> 以下由 [`bench/bench.py`](../bench/bench.py) 实测（`reps=3` 取中位数，prefix cache 预热 / 共享前缀稳态 Decode，`ignore_eos=True`）。`每步 ITL` 为引擎单步耗时（`ITL_step`，ms/步）；为消除 MTP 接受率 `A_spec` 随采样内容的波动，单流与聚合吞吐统一按固定 **`A = 3 / 4 / 5`** 归一化：
> `TPS_stream(A) = 1000 × A / ITL_step`，`TPS_agg(A) = C × TPS_stream(A)`。

**短上下文问答（`8K → 1K`）**：

| 并发 `C` | 1 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|
| **每步 ITL (ms)** | **20.20** | **24.27** | **30.93** | **38.23** | **54.81** |
| 单流吞吐 (tok/s, `A=3/4/5`) | 148.5 / 198.0 / 247.5 | 123.6 / 164.8 / 206.0 | 97.0 / 129.3 / 161.7 | 78.5 / 104.6 / 130.8 | 54.7 / 73.0 / 91.2 |
| 聚合吞吐 (tok/s, `A=3/4/5`) | 149 / 198 / 248 | 494 / 659 / 824 | 776 / 1035 / 1293 | 1256 / 1674 / 2093 | 1752 / 2335 / 2919 |
| TTFT 中位数 (s) | 0.188 | 0.355 | 0.519 | 0.530 | 0.735 |

**Agent 多轮对话（`128K → 1K`）**：

| 并发 `C` | 1 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|
| **每步 ITL (ms)** | **19.82** | **24.96** | **32.25** | **41.74** | **60.29** |
| 单流吞吐 (tok/s, `A=3/4/5`) | 151.4 / 201.8 / 252.3 | 120.2 / 160.3 / 200.3 | 93.0 / 124.0 / 155.0 | 71.9 / 95.8 / 119.8 | 49.8 / 66.3 / 82.9 |
| 聚合吞吐 (tok/s, `A=3/4/5`) | 151 / 202 / 252 | 481 / 641 / 801 | 744 / 992 / 1240 | 1150 / 1533 / 1917 | 1592 / 2123 / 2654 |
| TTFT 中位数 (s) | 0.608 | 0.864 | 1.122 | 1.646 | 2.529 |

**长上下文编程（`256K → 1K`）**：

| 并发 `C` | 1 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|
| **每步 ITL (ms)** | **19.74** | **25.30** | **33.13** | **44.54** | **65.01** |
| 单流吞吐 (tok/s, `A=3/4/5`) | 152.0 / 202.6 / 253.3 | 118.6 / 158.1 / 197.6 | 90.6 / 120.7 / 150.9 | 67.4 / 89.8 / 112.3 | 46.1 / 61.5 / 76.9 |
| 聚合吞吐 (tok/s, `A=3/4/5`) | 152 / 203 / 253 | 474 / 632 / 791 | 724 / 966 / 1207 | 1078 / 1437 / 1796 | 1477 / 1969 / 2461 |
| TTFT 中位数 (s) | 1.125 | 1.501 | 1.949 | 2.473 | 3.757 |

```bash
# 复现命令（8K / 128K / 256K -> 1024）
python3 bench/bench.py --prompt-tokens 8192   --out-tokens 1024 --conc 1,4,8,16,32 --reps 3
python3 bench/bench.py --prompt-tokens 131072 --out-tokens 1024 --conc 1,4,8,16,32 --reps 3
python3 bench/bench.py --prompt-tokens 262144 --out-tokens 1024 --conc 1,4,8,16,32 --reps 3
```

### 冷启动 Prefill 速度（无 Prefix Cache 命中）

独立无重复 prompt（`cached=0`，`max_tokens=1`），8 × 910B3 算力上限约 **11–12K tok/s**：

| Prompt 长度 | 单流 `c=1` TTFT (s) | 单流 Prefill (tok/s) | 多并发峰值聚合 (tok/s) |
|---|---:|---:|---:|
| ~7K（6,866 tok） | 0.75 | 9,151 | **11,014**（`c=16`） |
| ~27K（27,262 tok） | 2.40 | 11,346 | **12,288**（`c=8`） |
| ~109K（109,065 tok） | 9.23 | 11,815 | **12,377**（`c=4`） |

### 长 KV 量化（`0013 #23515 G64 INT8`）真实任务精度评测

对比同基座 `BF16`（`INT8_LONG_KV=0`），`temperature=0`、相同题库与输出上限（`GSM8K 8K`、`LongCodeQA 16K`、`Multi-Needle 1K`）：

| 评测套件 | 规模 / 设置 | `INT8`（默认） | `BF16` 基线 | 对比 |
|---|---|---:|---:|---|
| **GSM8K** | 固定前 100 题（`openai/gsm8k` test） | **98 / 100（98.0%）** | 98 / 100（98.0%） | **+0.0 pp** |
| **LongCodeQA** | 30 题真实长代码仓问答（`32K / 64K / 128K` 各 10 题） | **23 / 30（76.7%）** | 24 / 30（80.0%） | -3.3 pp |
| **Multi-Needle** | 15 题（`16K / 64K / 128K` × 3 深度 + `64K / 128K` 3-key） | **15 / 15（100.0%）** | 15 / 15（100.0%） | **+0.0 pp**（15/15 全部命中） |

> 说明：所有新增自定义 AscendC decode 算子均通过边界形状及 `NPUGraph` 原地重放逐位一致性校验；`GSM8K` 与 `LongCodeQA` 的小幅差异源于动态并发批大小下的浮点归约非确定性。

---

## 1. 前置条件

| 项 | 要求 |
|---|---|
| 硬件 | 单机 8 × 910B3（A2），每卡 HBM 65536 MB |
| OS / 架构 | Linux `aarch64`，驱动 `25.5.6` |
| 镜像 | `quay.nju.edu.cn/ascend/vllm-ascend:v0.35.0rc1`（取值见 `base.conf`） |
| 权重 | `DeepSeek-V4.1-Flash-1214-w4a8-Ascend`（见 §1.1） |
| 工具 | `docker`、`tar`，`git` 或 `patch` 之一 |

### 1.1 重组 Engram 权重

下载权重后，**必须**在 `engram_int8/` 目录下执行重组脚本（运行时只认合并后的单文件 `.safetensors`）：

```bash
cd /path/to/DeepSeek-V4.1-Flash-1214-w4a8-Ascend/engram_int8
bash reassemble_engram_weights.sh   # 需额外 ~184 GiB；--check-only 仅校验，--delete-parts 重组后删分片
```

权重只需只读挂载，可放 NFS 多机共享；路径确定后尽量不改（编译缓存键包含模型路径）。

---

## 2. 快速开始

### 2.1 一键默认启动（全量优化 + 自动缓存复用）

```bash
export MODEL=/path/to/DeepSeek-V4.1-Flash-1214-w4a8-Ascend

MAXLEN=524288 bash start-server.sh               # 首次起服（建树、打补丁、编自定义 OPP 与静态算子）
MAXLEN=524288 FORCE=1 WAIT=1 bash start-server.sh # 后续重启（命中全套缓存，~5 min READY）
DRY_RUN=1 bash start-server.sh                    # 只打印 docker 命令，不起容器
PREPARE_ONLY=1 bash start-server.sh               # 仅建树与校验（不重启、不碰卡）
```

- 同机同 `NAME`（默认 `dsv41`）与相同参数重启时，自动复用 `tree-v0350`、`custom_opp_int8kv`、`vllm_ascend_C`、`triton`/`numba`/`pycache` 与 `static_kernel` 快照（约 **1 s** 快加载，总起服 **~5 min**）。
- 全新环境首次 `STATIC_KERNEL=1` 冷编译 48 个图桶约需 **38 min**（已默认并发限流与子进程回收，无僵尸进程）；默认 `NUM_GPU_BLOCKS_OVERRIDE=68000` 固定块数确保指纹稳定命中。
- 默认服务名 `DeepSeek-V4.1-Flash`，端口 `8000`。

### 2.2 进阶自定义（本地 SSD 缓存 / 外部 KV 池 / 多机共享仓库）

若仓库位于 NFS 或多机共享，建议将源码树与缓存重定向至各机本地 SSD，并按需开启外部 KV 池：

```bash
MODEL=/path/to/DeepSeek-V4.1-Flash-1214-w4a8-Ascend \
NAME=dsv41 \
MAXLEN=524288 \
KV_OFFLOAD=1 \
SRC_DIR=/var/cache/dsv41/tree-v0350 \
CACHE_DIR=/var/cache/dsv41/dsv41 \
PYCACHE_DIR=/var/cache/dsv41/dsv41/pycache \
NUM_GPU_BLOCKS_OVERRIDE=68000 \
FORCE=1 bash start-server.sh
```

---

## 3. 源码树机制

首次运行自动从镜像提取 `/vllm-workspace/{vllm-ascend,vllm}` 到 `$SRC_DIR`（默认 `tree-v0350/`），按 `series.conf` 打补丁并写入 `.patches-applied`；开启 `INT8_LONG_KV=1` 时按源码指纹增量构建单算子 OPP（`$SRC_DIR/custom_opp_int8kv`）与 `vllm_ascend_C` 绑定并缓存复用。

- 修改补丁或切换镜像 ID 自动触发重建；强制重建只需删除 `$SRC_DIR/.patches-applied`；已有自定义源码树可设 `SKIP_PREPARE=1`。

---

## 4. 常用参数

均可通过同名环境变量覆盖：

| 参数 | 默认 | 说明 |
|---|---|---|
| `TP` | `8` | 单机 8 卡全用，`--enable-expert-parallel` |
| `MAXLEN` | `1048576` | 上下文长度（线上推荐 **`524288`（512K）**；改动会使编译缓存失效） |
| `BAT` / `MAX_SEQS` | `4096` / `32` | `max_num_batched_tokens` 与最大并发序列数 |
| `GPU_UTIL` | `0.94` | HBM 显存利用率上限 |
| `RENDERER_NUM_WORKERS` | `8` | 前端多线程 tokenization worker 数 |
| `BLOCK` / `SPEC_TOKENS` | `128` / `5` | prefix cache 块粒度与 DSpark MTP 步长（需为 5 的整数倍） |
| `CUDAGRAPH_MODE` | `FULL_AND_PIECEWISE` | `FULL` 用于 decode，`PIECEWISE`（Breakable）用于短/残余 prefill；回退纯 decode 设 `FULL_DECODE_ONLY` |
| `PREFILL_CUDAGRAPH_SIZES` | `16,32,64,128,144,192,256,512` | Breakable `PIECEWISE` prefill 捕获桶 |
| `DECODE_CUDAGRAPH_REQ_SIZES` | `1..16,20,24,28,32` | 20 个 decode 请求数桶（含 `7,9,11,13,15` 奇数热区） |
| `STATIC_KERNEL` / `SUPER_KERNEL` | `1` / `0` | 静态算子编译优化（关闭 `super_kernel` 避免每图 ~8 min 不可缓存优化） |
| `INT8_LONG_KV` | `1` | 启用 `0013`（`#23515` G64 INT8 长 KV）+ `0014`（Mooncake 外部池）；设 `0` 回退 `0010` 无损 BF16 |
| `NUM_GPU_BLOCKS_OVERRIDE` | `68000` | `INT8_LONG_KV=1` 下默认固定 `68000` 块（余 `1.77–1.81 GiB` HBM），防动态 profiling 抖动失效静态核快照；设 `0` 或 `auto` 回退动态 |
| `SRC_DIR` / `CACHE_DIR` / `PYCACHE_DIR` | `tree-v0350` / `$LOG_DIR/cache` / `$LOG_DIR/run/pycache` | 源码树、编译缓存与 `.pyc` 宿主机目录（多机共享 NFS 时建议改到本地 SSD） |
| `TRITON_CACHE_DIR` / `NUMBA_CACHE_DIR` | `$CACHE_DIR/{triton,numba}` | Triton / Numba JIT 持久化缓存 |
| `STATIC_KERNEL_CACHE_DIR` / `STATIC_KERNEL_INSTALL_CACHE_DIR` | `$CACHE_DIR/static_kernel_{compile_outputs,install_cache}` | 静态算子 `.run` 缓存与预安装快照目录（`VLLM_ASCEND_STATIC_KERNEL_FAST_RELOAD=1`、`OP_CACHE=1`、`JOBS=96`） |
| `CUSTOM_OPP_INT8KV_DIR` | `$SRC_DIR/custom_opp_int8kv` | `0013` / `0015` 自定义 AscendC OPP 缓存目录 |
| `DSV41_OPT_ASYNC_DEV_META` | `1` | 启用 `0019` A2 图外异步 `TargetDeviceMetadata`（`ExternalEvent`），将注意力/索引 AICPU 元数据与首层 AICore 计算并行；设 `0` 回退同步串行 |
| `DSV41_OPT_REPLAY_SMLA_DEDUP` | `1` | 启用 `0019` A2 `replay_start` 跨组 SMLA 元数据去重（混合 P+D / 前缀命中场景显著降低重复计算与等待）；设 `0` 回退按组重复计算 |
| `A2_ASCENDC_KERNELS` | `1` | 启用 `0017` A2 AscendC decode 算子套件（首次自动编译并按 sha256 缓存至 `$SRC_DIR/a2_decode_kernels`）；设 `0` 一键回退原生算子，排查问题时亦可通过 `DSV41_OPT_{MHC,EP8_MOE,QB8,W8A8_NZ,ROPE_SCATTER_A2,MOE_INIT_REUSE_DQ}=0` 单独关闭任一算子（`DSV41_OPT_W8NZ_SD_MAX_M=48` 可将 `shared_down` 恢复至 `M<=48`，`DSV41_OPT_ROPE_MAX_M=32` 可收紧 RoPE+Scatter 门限） |
| `PGO_SO` / `PGO` | 开启 | PGO 版 `libpython3.12.so.1.0`（3.12.13），设 `PGO=0` 关闭 |
| `KV_OFFLOAD` / `KV_DRAM_GB` / `KV_HUGEPAGES` | `0` / `16` / `auto` | Memcache 外部 KV 池（默认每 rank 16 GB，整机 128 GiB；自动挂载 `/dev/hugepages`） |
| `MULTISTREAM_SHARED_EXPERT` | `1` | 共享专家多流（与 fused MC2 互斥） |
| `VLLM_TTFT_CPU_OPT_PATCH` | `1` | 启用 `vllm-ttft-cpu-opt.patch`（`validate_token_ids` 与 `array('i')` 零拷贝 block hash） |
| `MM_ENCODER_PARALLEL` / `MM_ENCODER_TP_MODE` | `1` / `data` | 启用 `1001` 视觉编码器 TP 数据并行 |
| `VLLM_ASCEND_V41_COMPACT_KV_SLOTS` | `1` | `INT8_LONG_KV=0` 时启用 `0010` 无损 Super-Slot 紧凑布局 |

内置 `--enable-prompt-tokens-details`，响应中返回 `cached_tokens` / `created_cache_tokens`。

> **A2 上不建议开启 CANN MegaMoe（`enable_fused_mc2=2`）**：实测需调高 `HCCL_BUFFSIZE=560`（少 `~473K` KV tokens），且各并发解码 ITL 均比默认 `ALLGATHER` 慢 `+3.9–9.0 ms/步`。请保持默认 `enable_fused_mc2=0` 与 `MULTISTREAM_SHARED_EXPERT=1`。

---

## 5. PGO、KV 外部池与静态算子缓存

- **PGO `libpython3.12.so.1.0`**（再降 ~3%–5% 每步时延，三种方式）：
  1. **下载预编译 Release Asset（推荐，aarch64 / openEuler 24.03 / Python 3.12.13）**：
     ```bash
     curl -LO https://github.com/CJYLZS/vllm-ascend-deepseek-v41-a2/releases/download/pgo-py3.12.13-aarch64/libpython3.12.so.1.0
     curl -LO https://github.com/CJYLZS/vllm-ascend-deepseek-v41-a2/releases/download/pgo-py3.12.13-aarch64/libpython3.12.so.1.0.sha256
     sha256sum -c libpython3.12.so.1.0.sha256
     PGO_SO=$PWD/libpython3.12.so.1.0 KV_OFFLOAD=1 MAXLEN=524288 bash start-server.sh
     ```
  2. **本地自编**：`bash pgo/build_scripts/00_ensure_pgo.sh`，产物位于 `pgo/optim/pgo/libpython3.12.so.1.0`。
  3. **跳过**：传 `PGO=0`。
- **KV 外部池（`KV_OFFLOAD=1`）**：基于 `AscendStoreConnector` + `memcache_hybrid 1.3.1`（`host_shm`），自动拉起 `*-mmc-meta`（端口 `5100/6100/8100`）；切换权重或升级镜像前需先 `docker rm -f <NAME>-mmc-meta`。大页默认 `KV_HUGEPAGES=auto`（宿主机有 `/dev/hugepages` 自动挂载，`HugePages_Free=0` 时自动回退 `/dev/shm`）。
- **静态算子缓存与跨机复用（`STATIC_KERNEL=1` + `0008`）**：
  - 同卡型（910B3）、驱动与镜像版本间可直接同步整个 `$CACHE_DIR`（目标机首启即命中 ~1s 快加载，~5 min READY），或仅同步 `$STATIC_KERNEL_CACHE_DIR` 下的 `static_kernel_cache/CANN-*.json` 与索引引用的 `.run`（约 **34 MB**，目标机首启约 7.5 min 自动生成本地快照）。每台机器须使用独立目录，勿多机并发写同一共享目录。

---

## 6. 6 个性能 Gate 与 AIV

默认由启动脚本自动透传为 `1`（import 期固化，需重启生效）：

```text
VLLM_ASCEND_V41_TRITON_SLOT_MAPPING   单 launch Triton 槽位映射
VLLM_ASCEND_ROPE_INDEX_SELECT         cos/sin 走 index_select
VLLM_ASCEND_V41_MOE_MASK_RANGE        连续 expert 区间比较
VLLM_ASCEND_V41_QLI_NO_CANDIDATE      每层走 mode 3，关闭两级候选
VLLM_ASCEND_V41_ENGRAM_WKV_TP         engram wkv 按输出维 TP 分片（每卡省 ~550 MB 换 KV）
VLLM_ASCEND_V41_TP_SHARD_QLI          decode 阶段按请求 TP 分片计算 QLI 并 AllGather
```

同时默认注入 `HCCL_OP_EXPANSION_MODE=AIV` 与 `VLLM_USE_BREAKABLE_CUDAGRAPH=1`。

---

## 7. 部署后验证

```bash
# 1) 探活
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8000/health   # 期望 200

# 2) 检查 gate 与 AIV 注入
docker inspect dsv41 --format '{{range .Config.Env}}{{println .}}{{end}}' | grep -E 'VLLM_ASCEND|HCCL_OP_EXPANSION_MODE'

# 3) 检查图捕获、0008 快照快加载与外部 KV 池
grep -E 'Capturing (CUDA|dspark CUDA) graphs.*100%|static_kernel fast-reload' <server.log> | tail -n 12
curl -s http://127.0.0.1:8100/metrics | grep '^memcache_total_capacity_bytes'
```

---

## 8. 补丁清单

A2 默认清单 [`series.conf`](../series.conf) 包含 **20 个 `vllm-ascend` 补丁**（另含可选 `1001`）+ **2 个 `vllm` 侧补丁**；A3 清单见 [`series.a3.conf`](../series.a3.conf)。详细分类与上游 PR 跟踪见 [patches/MANIFEST.md](../patches/MANIFEST.md)：

| 补丁 | 作用 |
|---|---|
| `0001-envs-gates.patch` | 定义 6 个 V4.1 性能 gate 环境变量 |
| `0002-dsa-v41.patch` | `dsa_v41.py`：配置缓存、`where(out=)` 原地写回、Triton 槽位映射、QLI no-candidate |
| `0004-model-opts.patch` | Engram wkv TP 分片、MoE mask-range、RoPE `index_select`、QLI 优化 |
| `0005-packed-cache-slot-mapping-scalar.patch` | 槽位映射 int32 + 移位/掩码，规避 A2 标量 64 位软除法 |
| `0006-tp-shard-qli.patch` | TP8 下 decode 按请求分片执行 QLI V3 并 AllGather |
| `0007-breakable-piecewise-swa-replay.patch` | 兼容 Breakable `FULL_AND_PIECEWISE` 与长 prefill SWA bounded replay |
| `0008-static-kernel-fast-reload.patch` | 静态算子预安装快照秒级快加载、`op_compiler` 并发限流与子进程回收、单算子 SHA-256 增量缓存 |
| `0009-dsa-v41-eager-single-stream-qkv.patch` | eager prefill 旁路 `_multistream_qkv`，降低 Host 下发与混批抖动 |
| `0010-v41-compact-kv-slots.patch` | 无损 Super-Slot 紧凑 KV 布局（`INT8_LONG_KV=0` 回退 BF16 时生效） |
| `0012-v41-batch-swa-dispatch.patch` | 适配 `v0.35` 上游批量 SWA 调度并与 `0013` 协同 |
| `0013-v41-int8-long-kv-pr23515.patch` | 上游 `#23515` G64 INT8 长 KV（`--kv-cache-dtype int8_swa_bf16`）与自定义 OPP |
| `0014-v41-int8-long-kv-mooncake.patch` | 放行 `AscendStoreConnector` 外部 KV 池与 `#23515` 共存并隔离缓存键 |
| `0015-pr28032-hcpre-gmm-decode-opt.patch` | 上游 `#28032` AscendC `HcPre` 与 `A8W4 GMM` decode 核优化 |
| `0016-v41-triton-rope-scatter.patch` | `M≤32` 门控 Triton 融合 `interleave partial-RoPE + BF16 SWA KV Scatter` |
| `0017-v41-a2-ascendc-decode-kernels.patch` | A2 AscendC 算子套件（融合 `HcPost+HcPre+DynamicQuant+Router Gate`［`M≤4096` 分块流水 + `M≤96` 单 pass packed Sinkhorn］、EP8 W4A8 MoE、`Q_B+RoPE`、`FRACTAL_NZ` W8A8 `sd96`、AscendC `rope_scatter_a2` 及 `MoeInitRoutingV3` 量化复用；源码 `kernels/a2_decode/`） |
| `0018-v41-qli-v2-a2-opt.patch` | `QuantLightningIndexerV2` A2 算子优化（AIV 向量化/缩窄排序与自适应 `s1BaseSize`） |
| `0019-v41-a2-async-device-metadata.patch` | A2 图外异步 `TargetDeviceMetadata`（`ExternalEvent`）与 `replay_start` 跨组 SMLA 元数据去重 |
| `0020-v41-int8-long-kv-pd-mooncakev2.patch` | 放行 `MooncakeConnectorV2` 与 `int8_swa_bf16` 共存（PD 分离 KV 传输） |
| `0021-v41-int8-long-kv-multiconnector.patch` | 放行 `AscendStoreConnector`/`MooncakeConnectorV2` `MultiConnector` 与 `int8_swa_bf16` 共存 |
| `0022-v41-wo-a-3d-nz-storage.patch` | 修复 `weight_nz_mode=2` 下 3D `wo_a` 沿用旧 2D `NPUStorageDesc` 导致的存储维度报错 |
| `0023-v41-a3-triton-decode-opts.patch` | **仅入 `series.a3.conf`**：A3（910C）Decode 融合 Triton 优化包（SWA cache / DSpark NaN / RoPE gather / C2 cache lengths / 双层 Engram hash） |
| `1001-mm-encoder-data-parallel.patch` | V4.1 视觉编码器 TP 数据并行（可选，`MM_ENCODER_PARALLEL=1`） |
| `vllm-ttft-cpu-opt.patch` | `validate_token_ids` C 级快路径与 `array('i')` 零拷贝 SHA-256 block hash |
| `vllm.patch` | `deepseek_v41_encoding.py`：控制 token 零宽空格逃逸与空 developer content 保护 |

> 注：原 `0003`、`0101`、`vllm-ec.patch`、`vllm-1214.patch` 已由上游内置，原 `0011` 由 `0013` + `0014` 替代；上述退役文件已从工作树移除（保留在 git 历史）。

---

## 9. 换基座（升级新镜像）

一个基座对应一条分支（修改 `base.conf` 的 `BASE_IMAGE`、`BASE_IMAGE_ID`、`BASE_TREE_DIR` 与 `BASE_PGO_SO_REL`，按 `AGENTS.md §2.4` 三路复演补丁，用 `PREPARE_ONLY=1` 建新树、`DRY_RUN=1` 校命令后起服验证）。

---

## 10. License

- 本仓库中的原创脚本（`start-server.sh`、`base.sh`、`kv_offload.sh`、`base.conf`、`pgo/build_scripts/`、`bench/`、`tests/` 等）、文档及原创补丁均采用 **[Apache License 2.0](../LICENSE)** 授权，允许用于内部测试、生产部署、修改及在保留版权与许可声明的前提下再分发。
- 补丁中包含的上游代码上下文及 `L1` 上游 backport（如 `0013`、`0015` 等，来源见 [patches/MANIFEST.md](../patches/MANIFEST.md)）保留上游 **vLLM** / **vLLM-Ascend** 原有的 **Apache-2.0** 版权与许可声明。
- GitHub Release（`pgo-py3.12.13-aarch64`）附带的预编译 `libpython3.12.so.1.0`（以及通过 `pgo/build_scripts/` 本地构建的同名产物）由上游 CPython 3.12.13 源码编译而来：构建脚本按本仓库 **Apache-2.0** 授权，编译产出的 CPython 二进制遵循上游 **[Python Software Foundation License Version 2 (PSF-2.0)](https://docs.python.org/3/license.html)**（允许内部测试、生产使用及在保留 CPython 许可声明的前提下再分发）。
