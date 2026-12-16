# vllm-ascend-deepseek-v41-a2

在 **8 × Ascend 910B3（A2）** 单机上服务 `DeepSeek-V4.1-Flash-1214-w4a8-Ascend`（兼容 `1017` 权重），
基于官方 **vllm-ascend v0.34.0rc1**（Model Runner V2，上游已移除 MRV1）。

- **基座**：`vllm-ascend v0.34.0rc1`（`f76408ca5`）、`vllm v0.34.0`（`62d4bc3c7`）、CANN `9.3.0`、Python `3.12.13`、`memcache_hybrid 1.3.1`
- **唯一配置源**：本目录的 `base.conf`（历史基座分支 `v0320` / `v0300` / `v2` / `v1` 各自保留）

## 实测数据

单机 8 × 910B3（A2），TP8/EP8，`DeepSeek-V4.1-Flash-1214-w4a8-Ascend`，`temperature=0`，
配置为 V2 runner + 6 个 gate + 共享专家多流 + PGO + `HCCL_OP_EXPANSION_MODE=AIV` + `VLLM_USE_BREAKABLE_CUDAGRAPH=1`（`FULL_AND_PIECEWISE`，7 个 prefill 桶 `[16..256]` + SWA bounded replay）+ `0005` 槽位映射标量化 + `0006` TP8 Indexer QLI 按请求分片 + `--renderer-num-workers 8`，
`max_model_len=524288`、KV 外部池 `16 GB/rank`（128 GiB/机）。

每步时延（`itl_ms`）取 3 次重复中位数；吞吐取同组最高值并附该次 `A_spec`（`A_spec` 随采样路径波动较大，性能判据以每步 `itl_ms` 为准）。

**8K prompt → 1024 输出**：

| 并发 | 1 | 4 | 8 | 16 |
|---|---|---|---|---|
| **每步 ITL (ms)** | **25.26** | **32.20** | **37.31** | **44.49** |
| 单流吞吐 (tok/s/流) | 190.9 | 135.9 | 80.5 | 66.5 |
| 聚合吞吐 (tok/s) | 190.9 | 543.6 | 644.0 | 1064.0 |
| A_spec | 5.02 | 4.72 | 3.87 | 4.04 |
| TTFT 中位数 (s) | **0.256** | **0.731** | **0.771** | **0.815** |

**128K prompt → 1024 输出**（prefix cache 预热）：

| 并发 | 1 | 4 | 8 | 16 |
|---|---|---|---|---|
| **每步 ITL (ms)** | **25.91** | **32.75** | **38.65** | **47.54** |
| 单流吞吐 (tok/s/流) | 114.8 | 95.7 | 75.0 | 59.1 |
| 聚合吞吐 (tok/s) | 114.8 | 382.7 | 600.4 | 945.2 |
| A_spec | 3.24 | 3.95 | 3.94 | 3.72 |
| TTFT 中位数 (s) | **0.774** | **1.429** | **1.801** | **2.126** |

- **HBM KV 容量**：**3,716,215 tokens**（并发 7.09x，单卡 KV 显存 17.22 GiB，`GPU_UTIL=0.94`，`block_size=128`，实测峰值 HBM 64,294 / 65,536 MB、余量约 1.21 GiB；若无需 prefill 进图，设 `CUDAGRAPH_MODE=FULL_DECODE_ONLY` 可多留约 135K KV tokens）
- **外部 KV 池**：8/8 rank 登记 **128 GiB**（`16 GB/rank`）
- **压测脚本**：[`bench/bench.py`](bench/bench.py)（纯标准库，基于 `/metrics` 引擎计数器统计真实 `itl_ms`、`A_spec` 与 `completion_tokens`，开启 `ignore_eos=True` 且每档并发先 32-token 预热 prefix cache 与图桶）：

```bash
# 8K -> 1024
python3 bench/bench.py --prompt-tokens 8192   --out-tokens 1024 --conc 1,4,8,16 --reps 3
# 128K -> 1024
python3 bench/bench.py --prompt-tokens 131072 --out-tokens 1024 --conc 1,4,8,16 --reps 3
```

---

## 1. 前置条件

| 项 | 要求 |
|---|---|
| 硬件 | 单机 8 × 910B3（A2），每卡 HBM 65536 MB |
| OS / 架构 | Linux `aarch64` |
| 驱动 | 25.5.6 |
| 镜像 | `quay.nju.edu.cn/ascend/vllm-ascend:v0.34.0rc1`（取值见 `base.conf`） |
| 权重 | `DeepSeek-V4.1-Flash-1214-w4a8-Ascend`（见 §1.1） |
| 工具 | `docker`、`tar`，`git` 或 `patch` 之一 |

### 1.1 获取与重组权重

下载权重后，**必须**在 `engram_int8/` 目录下执行重组脚本（两张 Engram 权重按 6 分片分发，运行时只认合并后的单文件 `.safetensors`）：

```bash
cd /path/to/DeepSeek-V4.1-Flash-1214-w4a8-Ascend/engram_int8
bash reassemble_engram_weights.sh
```

- 需额外约 **184 GiB** 磁盘空间；重复执行幂等安全，`--check-only` 只校验，`--delete-parts` 重组后删分片。
- 权重只需只读挂载，可放 NFS 多机共享；路径确定后尽量不要改动（编译缓存键包含模型路径）。

---

## 2. 快速开始

```bash
# 镜像默认取 base.conf 的 BASE_IMAGE（v0.34.0rc1）
export MODEL=/path/to/DeepSeek-V4.1-Flash-1214-w4a8-Ascend

bash start-server.sh                                          # 起服（首次自动建 tree-v0340 并打补丁）
FORCE=1 WAIT=1 bash start-server.sh                           # 重启 + 等 READY + 自检
DRY_RUN=1 bash start-server.sh                                # 只打印 docker 命令，不起容器

# 推荐线上配置：512K 上下文 + 16 GB/rank 外部 KV 池（整机 128 GiB）
KV_OFFLOAD=1 MAXLEN=524288 bash start-server.sh

# 仅建树与校验（不重启、不碰卡）
PREPARE_ONLY=1 bash start-server.sh
```

起服到 READY 约 **9~11 min**（含 32 条目标图 + 32 条 DSpark 草稿图捕获）。默认服务名 `DeepSeek-V4.1-Flash`，端口 `8000`，容器名 `dsv41`（`NAME` 可覆盖）。

```bash
docker stop dsv41
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8000/health
```

---

## 3. 源码树机制

首次运行会自动从镜像提取 `/vllm-workspace/{vllm-ascend,vllm}` 到 `tree-v0340/`（复用镜像内的 C++/Rust 构建产物），再按 `series.conf` 顺序应用补丁并写入 `.patches-applied`（记录序列指纹与镜像 ID）。

- 修改任意补丁或切换镜像 ID 时自动触发重建；强制重建只需删除 `$SRC_DIR/.patches-applied`。
- 已有自定义源码树时可设 `SKIP_PREPARE=1`。

---

## 4. 常用参数

均可用同名环境变量覆盖：

| 参数 | 默认 | 说明 |
|---|---|---|
| `TP` | 8 | 单机 8 卡全用，`--enable-expert-parallel` |
| `MAXLEN` | 1048576 | 线上常用 `524288`；改动会使编译缓存失效 |
| `BAT` | 4096 | `max_num_batched_tokens` |
| `MAX_SEQS` | 32 | 最大并发序列数 |
| `GPU_UTIL` | 0.94 | HBM 显存利用率上限（实测峰值 64,294 / 65,536 MB，留有约 1.21 GiB 余量） |
| `RENDERER_NUM_WORKERS` | 8 | 前端多线程 tokenization worker 数（长上下文高并发避免单线程排队） |
| `BLOCK` | 128 | prefix cache 块粒度 |
| `SPEC_TOKENS` | 5 | DSpark MTP 步长（需为 5 的整数倍，10 实测更差） |
| `CUDAGRAPH_MODE` | `FULL_AND_PIECEWISE` | `FULL` 用于 decode，`PIECEWISE`（Breakable）用于短/残余 prefill；回退纯 decode 可设 `FULL_DECODE_ONLY` |
| `PREFILL_CUDAGRAPH_SIZES` | `16,32,64,128,144,192,256` | Breakable `PIECEWISE` prefill 捕获桶（覆盖单块残差 prefill，超桶回退 eager + SWA replay） |
| `DECODE_CUDAGRAPH_REQ_SIZES` | `1..32` | `FULL_AND_PIECEWISE` 下的 32 个 decode 请求数桶 |
| `CUDAGRAPH_SIZES` | 34 桶 | `FULL_DECODE_ONLY` 等非 piecewise 模式兼容桶表（上游 27 桶 + 补 7 个 `6N`） |
| `PGO_SO` / `PGO` | 开启 | PGO 版 `libpython3.12.so.1.0`（3.12.13），设 `PGO=0` 关闭 |
| `KV_OFFLOAD` | 0 | 设 `1` 启用 Memcache 外部 KV 池（`KV_DRAM_GB` 控制每 rank DRAM GB 数，默认 16，整机 128 GiB） |
| `MULTISTREAM_SHARED_EXPERT` | 1 | 共享专家多流（与 fused MC2 互斥） |
| `PASSTHRU_ENVS_STR` | 6 gate + AIV + Breakable | 覆盖会整串替换；仅追加时请保留默认 6 个 gate、`HCCL_OP_EXPANSION_MODE=AIV` 与 `VLLM_USE_BREAKABLE_CUDAGRAPH=1` |

内置 `--enable-prompt-tokens-details`，在 API 响应中返回 `cached_tokens` / `created_cache_tokens`。

---

## 5. PGO 与 KV 外部池

- **PGO libpython**（官方镜像自带 Python 未启用 PGO/LTO，挂载 PGO+LTO 版 `libpython3.12.so.1.0` 可再降 ~3%–5% 每步时延；挂载落点由 `base_pgo_dest` 从镜像实时探测，外部用户提供三种方式）：
  1. **直接下载预编译 Release Asset（推荐，aarch64 / openEuler 24.03 / Python 3.12.13）**：
     ```bash
     curl -LO https://github.com/CJYLZS/vllm-ascend-deepseek-v41-a2/releases/download/pgo-py3.12.13-aarch64/libpython3.12.so.1.0
     curl -LO https://github.com/CJYLZS/vllm-ascend-deepseek-v41-a2/releases/download/pgo-py3.12.13-aarch64/libpython3.12.so.1.0.sha256
     sha256sum -c libpython3.12.so.1.0.sha256
     PGO_SO=$PWD/libpython3.12.so.1.0 KV_OFFLOAD=1 MAXLEN=524288 bash start-server.sh
     ```
  2. **基于当前镜像一键自编**（产物输出至 `pgo/optim/pgo/libpython3.12.so.1.0`，自动读取 `base.conf` 的 `BASE_IMAGE`，支持通过 `PGO_PYVER` 适配其他 Python 次版本）：
     ```bash
     bash pgo/build_scripts/00_ensure_pgo.sh
     PGO_SO=$PWD/pgo/optim/pgo/libpython3.12.so.1.0 KV_OFFLOAD=1 MAXLEN=524288 bash start-server.sh
     ```
  3. **跳过 PGO**：直接传 `PGO=0 bash start-server.sh` 即可正常起服。
- **KV 外部池（`KV_OFFLOAD=1`）**：使用 `AscendStoreConnector` + `memcache_hybrid 1.3.1`（`host_shm`），自动拉起配套 `*-mmc-meta` 容器（端口 `5100/6100/8100`）。
  - 切换权重或升级镜像版本重启前，需先清理旧 meta 容器：`docker rm -f <NAME>-mmc-meta`。
  - 验证命令：
    ```bash
    curl -s http://127.0.0.1:8100/metrics | grep '^memcache_total_capacity_bytes'
    ```

---

## 6. 6 个性能 Gate 与 AIV

以下 6 个环境变量默认全为 `0`，由启动脚本自动透传为 `1`（在 import 期读取并固化进图，只能重启生效）：

```text
VLLM_ASCEND_V41_TRITON_SLOT_MAPPING   单 launch Triton 槽位映射
VLLM_ASCEND_ROPE_INDEX_SELECT         cos/sin 走 index_select
VLLM_ASCEND_V41_MOE_MASK_RANGE        连续 expert 区间比较
VLLM_ASCEND_V41_QLI_NO_CANDIDATE      每层走 mode 3，关闭两级候选
VLLM_ASCEND_V41_ENGRAM_WKV_TP         engram wkv 按输出维 TP 分片（每卡省 ~550 MB 换 KV）
VLLM_ASCEND_V41_TP_SHARD_QLI          decode 阶段按请求 TP 分片计算 QLI 并 AllGather（需 QLI_NO_CANDIDATE=1）
```

同时默认注入 `HCCL_OP_EXPANSION_MODE=AIV`（单机对称 8 卡、非确定性模式有效；开启 `HCCL_DETERMINISTIC=true` 时会被压掉）与 `VLLM_USE_BREAKABLE_CUDAGRAPH=1`（开启 Breakable ACLGraph，使 `FULL_AND_PIECEWISE` 下不走 `torch.compile` 拆分并保持长 prefill 的 SWA bounded replay 生效）。

---

## 7. 部署后验证

```bash
# 1) 探活
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8000/health   # 期望 200

# 2) 检查 6 个 gate 与 AIV 注入
docker inspect dsv41 --format '{{range .Config.Env}}{{println .}}{{end}}' | grep -E 'VLLM_ASCEND|HCCL_OP_EXPANSION_MODE'

# 3) 校验 AIV 生效（8 个 rank 各 1 份 plog）
grep -rl 'aivMode\[1\]' runtime/$(hostname -s)/dsv41/logs/ascend_plog/log/run/plog/ | wc -l   # 期望 8

# 4) 检查图捕获与 KV 池（开启 KV_OFFLOAD=1 时）
grep -E 'Capturing (CUDA|dspark CUDA) graphs.*100%' <server.log> | tail -n 2
curl -s http://127.0.0.1:8100/metrics | grep '^memcache_total_capacity_bytes'
```

---

## 8. 补丁清单

`series.conf` 包含 **6 个 `vllm-ascend` 补丁 + 1 个 `vllm` 侧补丁**：

| 补丁 | 作用 |
|---|---|
| `0001-envs-gates.patch` | 在 `envs.py` 中自带 `_v41_binary_env()` 并定义上述 6 个 gate |
| `0002-dsa-v41.patch` | `attention/dsa_v41.py`：`_sentinel`/配置缓存、`where(out=)` 原地写回、Triton 槽位映射、QLI no-candidate、槽位链复用 |
| `0004-model-opts.patch` | `engram/layer.py`（wkv TP 分片）、`indexer.py`（QLI）、`model.py`（wkv 镜像）、`token_dispatcher.py`（mask-range）、`rope_dsv4.py`（index_select） |
| `0005-packed-cache-slot-mapping-scalar.patch` | `ops/triton/packed_cache_slot_mapping.py`：int32 + 移位/掩码规避 A2 标量 64 位软除法瓶颈 |
| `0006-tp-shard-qli.patch` | `attention/dsa_v41.py` + `models/deepseek_v41/indexer.py`：TP8 下按请求分片执行 QLI V3 并 AllGather 同步 `selected` 索引 |
| `0007-breakable-piecewise-swa-replay.patch` | `decoder_replay_layers.py` + `model.py` + `aclgraph_utils.py`：兼容 `VLLM_USE_BREAKABLE_CUDAGRAPH=1` 与 `FULL_AND_PIECEWISE`，保持 SWA bounded replay 生效并在回放前同步刷新 Engram 缓冲区 |
| `vllm.patch` | `vllm/tokenizers/deepseek_v41_encoding.py`：控制 token 逃逸防护 |

> 注：原 `0003-dsa-v1-o-proj-2d.patch` 已由上游 `#21782` 合入，在 `v0.34.0rc1` 中退役；原 `0101`（MRV2 抢占恢复修复）已由上游内置。

---

## 9. 换基座（升级新镜像）

一个基座对应一条分支（修改 `base.conf` 中的 `BASE_IMAGE`、`BASE_IMAGE_ID`、`BASE_TREE_DIR` 与 `BASE_PGO_SO_REL`，按 `AGENTS.md §2.4` 三路复演补丁，用 `PREPARE_ONLY=1` 建新树、`DRY_RUN=1` 校命令后起服验证）。
