# Ascend A3（910C / `9362`）双机 1P2D（`2×独立 TP8+EP8`）与单机 1P1D 部署与实测

基于 **8-Die 独立 Decode 实例（`TP8 + EP8, DP=1`）** 的两种 A3（`9362`，单机 16 Die × 64 GiB HBM）部署形态，基座镜像 `vllm-ascend:v0.35.0rc1`（`4ec488863`），使用补丁序列 [`series.a3.conf`](../series.a3.conf) 与 [`start-pd-a3.sh`](../start-pd-a3.sh)：
- **双机 1P2D（`A3_TOPOLOGY=2x_tp8_ep8`）**：Node 1 为 16-Die P（`DP4×PCP4`），Node 2 运行 2 个独立 8-Die D（`TP8+EP8, DP=1`）。
- **单机 1P1D（`A3_TOPOLOGY=single_node_1p1d`）**：单台 16-Die A3 拆分为 8-Die P（Dies `0..7`，`PCP2×TP4 + EP8`）+ 8-Die D（Dies `8..15`，`TP8+EP8, DP=1`）。

---

## 1. 实测数据（双机 1P2D `2×独立 TP8+EP8`，[`bench/bench_pd.py`](../bench/bench_pd.py)）

- **测试口径**：[`bench/bench_pd.py`](../bench/bench_pd.py)（`FILLER` prompt、`/tokenize` 校准、`temperature=0`、`ignore_eos=True`、`reps=3` 取中位数；汇总 2 个独立 D 实例 Prometheus `/metrics`）。
- **核心配置**：`max_model_len=1048576`（1M）、`KV_DTYPE=int8_swa_bf16`、DSpark `MTP=5`；
  - **P 节点（16 Die）**：`DP4×PCP4×TP1 + EP`、`--enforce-eager`、`max_num_batched_tokens=16384`、`P_GPU_UTIL=0.90`；
  - **D 节点（2 × 8 Die）**：2 个独立 `TP8 + EP8 (DP=1)` 实例、`FULL_DECODE_ONLY`（`cudagraph_capture_sizes=[6,12,24,48,96,192]`）+ `enable_static_kernel=true`、`D_GPU_UTIL=0.95`、`0027` `AllGatherCommImpl` + `ep8_a3`（`hybrid_full20`, `MAX_T=48`）+ `0028` `hop8_a3` 8 路直写 IPC P2P AllReduce 与 MoE Shared Add 融合（`MAX_M=24`）+ `rope_scatter_a2` + `mhc_a3` V8 (`fuse_dq + fuse_gate`) + `qb8` + `w8a8_nz` + `0018` QLI V2 + `0024` 异步元数据 + `0026` SMLA Replay 去重 + `fast_greedy_argmax`。
- **单 8-Die D 实例 KV 容量**：`Available KV cache memory: 14.57 GiB / Die`，`NPU KV cache size: 7,436,863 tokens`（单实例 `7.09×` 1M 上下文，双实例合计 `14.87M tokens` / `14.18×` 1M 上下文）。

### 1.1 Decode 稳态吞吐与时延（`1M` 上下文启动）

**短上下文问答（`8K → 1K`）**：

| 并发 `C` | 1 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|
| **每步 ITL (ms)** | **18.95** | **23.22** | **27.44** | **33.66** | **42.48** |
| 单流吞吐 (tok/s, `A=3/4/5`) | 158.3 / 211.1 / 263.8 | 129.2 / 172.3 / 215.3 | 109.3 / 145.8 / 182.2 | 89.1 / 118.8 / 148.6 | 70.6 / 94.2 / 117.7 |
| 聚合吞吐 (tok/s, `A=3/4/5`) | 158 / 211 / 264 | 517 / 689 / 861 | 875 / 1166 / 1458 | 1426 / 1901 / 2377 | **2260 / 3013 / 3766** |
| TTFT 中位数 (s) | 0.410 | 0.803 | 0.728 | 0.725 | 0.779 |

**Agent 多轮对话（`128K → 1K`）**：

| 并发 `C` | 1 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|
| **每步 ITL (ms)** | **19.32** | **24.24** | **29.09** | **36.17** | **47.80** |
| 单流吞吐 (tok/s, `A=3/4/5`) | 155.3 / 207.1 / 258.8 | 123.8 / 165.0 / 206.3 | 103.1 / 137.5 / 171.9 | 83.0 / 110.6 / 138.3 | 62.8 / 83.7 / 104.6 |
| 聚合吞吐 (tok/s, `A=3/4/5`) | 155 / 207 / 259 | 495 / 660 / 825 | 825 / 1100 / 1375 | 1327 / 1770 / 2212 | **2008 / 2678 / 3347** |
| TTFT 中位数 (s) | 0.368 | 0.592 | 0.728 | 0.740 | 0.989 |

**超长上下文（`256K → 1K`）**：

| 并发 `C` | 1 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|
| **每步 ITL (ms)** | **20.10** | **24.89** | **30.89** | **40.22** | **53.95** |
| 单流吞吐 (tok/s, `A=3/4/5`) | 149.3 / 199.0 / 248.8 | 120.5 / 160.7 / 200.8 | 97.1 / 129.5 / 161.9 | 74.6 / 99.5 / 124.3 | 55.6 / 74.1 / 92.7 |
| 聚合吞吐 (tok/s, `A=3/4/5`) | 149 / 199 / 249 | 482 / 643 / 803 | 777 / 1036 / 1295 | 1193 / 1591 / 1989 | **1780 / 2373 / 2966** |
| TTFT 中位数 (s) | 0.536 | 0.650 | 0.836 | 0.978 | 1.272 |

### 1.2 8-Die Prefill 节点实测（`single_node_1p1d` P 侧，`PCP2×TP4 + EP8`）

- **核心配置**：`max_model_len=1048576`（1M）、`KV_DTYPE=int8_swa_bf16`、DSpark `MTP=5`、`--enforce-eager`、`--swa-bounded-replay`、`--max-num-batched-tokens 8192`、`--long-prefill-token-threshold 4096`、`enable_fused_mc2=3`（MegaMoe）、补丁 `0029`（PR `#28815` `PCP>1` 非末块 Decoder 尾部跳过）；默认开启 `enable_shared_expert_dp=true`（激活 MegaMoe 共享专家融合；如需更高并发 KV 容量可设 `P_SHARED_EXPERT_DP=false`）。
- **冷 Prefill 实测**（`Cached=0, Err=0`，`P_GPU_UTIL=0.92`，生产建议 `0.91` 保留 `~2.9 GiB` HBM 裕量）：

| 场景 | `enable_shared_expert_dp=true`（默认） | `enable_shared_expert_dp=false`（大容量） |
|---|---:|---:|
| 可用 KV 显存 / Token 容量 | `5.91 GiB` / `2.29M`（`2.19×` 1M） | `8.36 GiB` / `3.25M`（`3.10×` 1M） |
| **8K**（`C=1`） | **`0.423s`**（`19.3K tok/s`） | `0.448s`（`18.2K tok/s`） |
| **32K**（`C=1`） | **`1.432s`**（`22.8K tok/s`） | `1.476s`（`22.2K tok/s`） |
| **64K**（`C=1`） | **`2.833s`**（`23.1K tok/s`） | `2.948s`（`22.2K tok/s`） |
| **128K**（`C=1`） | **`5.946s`**（`22.0K tok/s`） | `6.185s`（`21.2K tok/s`） |
| **256K**（`C=1`） | **`13.256s`**（`19.7K tok/s`） | `13.725s`（`19.1K tok/s`） |
| **70% 上下文高压（`734K` 冷请求）** | `C=3`: **`154.82s`**（`14,208 tok/s`，3/3 PASS） | `C=4`: **`211.83s`**（`13,846 tok/s`，4/4 PASS） |
| **压测峰值 HBM / 裕量** | `63.34 GB` / `2.19 GB`（`delta=+24 MB`） | `63.29 GB` / `2.25 GB`（`delta=+29 MB`） |

### 1.3 精度验证

| 评测项 | 结果 | 备注 |
|---|---|---|
| **GSM8K-100**（`c=16`） | **`98 / 100`** | 0 错误 / 0 乱码，`mean_accept_len = 4.15` |
| **NIAH**（`60K / 120K×2 / 240K`） | **`4 / 4 PASS`** | `240K TTFT 575.2 ms` |
| **JSON / Tool Calling / 中文逻辑 / SHA256 确定性** | **`4 / 4 PASS`** | 结构化输出、工具调用及确定性哈希一致 |

---

## 2. 启动命令

### 2.1 双机 1P2D（`A3_TOPOLOGY=2x_tp8_ep8`）

```bash
# pd/cluster.a3.env 中设置 A3_TOPOLOGY="2x_tp8_ep8"
# Node 1（P + Proxy）
bash start-pd-a3.sh prepare
bash start-pd-a3.sh p
bash start-pd-a3.sh proxy

# Node 2（D）
BUILD_KERNELS=1 bash start-pd-a3.sh prepare
bash start-pd-a3.sh d
```

### 2.2 单机 1P1D（`A3_TOPOLOGY=single_node_1p1d`）

```bash
# pd/cluster.a3.env 中设置 A3_TOPOLOGY="single_node_1p1d" 且 P_IP=D_IP=PROXY_IP
BUILD_KERNELS=1 bash start-pd-a3.sh prepare
bash start-pd-a3.sh p
bash start-pd-a3.sh d
bash start-pd-a3.sh proxy
```
