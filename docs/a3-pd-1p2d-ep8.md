# Ascend A3（910C / `9362`）双机 1P2D（`2×独立 TP8+EP8`）与单机 1P1D 部署与实测

基于 **8-Die 独立 Decode 实例（`TP8 + EP8, DP=1`）** 的两种 A3（`9362`，单机 16 Die × 64 GiB HBM）部署形态，基座镜像 `vllm-ascend:0.35.0rc2-a3-openeuler`（`vllm-ascend 1a362d602`，`vllm 4cc0dd4`，`CANN 9.3.0.P036`），使用补丁序列 [`series.a3.conf`](../series.a3.conf) 与 [`start-pd-a3.sh`](../start-pd-a3.sh)：
- **双机 1P2D（`A3_TOPOLOGY=2x_tp8_ep8`）**：Node 1 为 16-Die P（`DP4×PCP4`），Node 2 运行 2 个独立 8-Die D（`TP8+EP8, DP=1`）。
- **单机 1P1D（`A3_TOPOLOGY=single_node_1p1d`）**：单台 16-Die A3 拆分为 8-Die P（Dies `0..7`，`PCP2×TP4 + EP8`）+ 8-Die D（Dies `8..15`，`TP8+EP8, DP=1`）。

---

## 1. 实测数据（双机 1P2D `2×独立 TP8+EP8`，[`bench/bench_pd.py`](../bench/bench_pd.py)）

- **测试口径**：[`bench/bench_pd.py`](../bench/bench_pd.py)（`FILLER` prompt、`/tokenize` 校准、`temperature=0`、`ignore_eos=True`、`reps=3` 取中位数；汇总 2 个独立 D 实例 Prometheus `/metrics`）。
- **核心配置**：`max_model_len=1048576`（1M）、`KV_DTYPE=int8_swa_bf16`、DSpark `MTP=5`；
  - **P 节点（16 Die）**：`DP4×PCP4×TP1 + EP`、`--enforce-eager`、`max_num_batched_tokens=16384`、`P_GPU_UTIL=0.90`；
  - **D 节点（2 × 8 Die）**：2 个独立 `TP8 + EP8 (DP=1)` 实例、`FULL_DECODE_ONLY`（`cudagraph_capture_sizes=[6,12,24,48,96,192]`）+ `enable_static_kernel=true`、`D_GPU_UTIL=0.95`、`0027` `AllGatherCommImpl` + `ep8_a3`（`hybrid_full20`, `MAX_T=48`）+ `0028` `hop8_a3` 8 路直写 IPC P2P AllReduce 与 MoE Shared Add 融合（`MAX_M=24`）+ `rope_scatter_a2` + `mhc_a3` V8 (`fuse_dq + fuse_gate`) + `qb8` + `w8a8_nz` + `0018` QLI V2 + `0024` 异步元数据 + `0026` SMLA Replay 去重 + `fast_greedy_argmax`。
- **单 8-Die D 实例 KV 容量**：`Available KV cache memory: 17.04 GiB / Die`，`NPU KV cache size: 8,696,177 tokens`（单实例 `8.29×` 1M 上下文，双实例合计 `17.39M tokens` / `16.59×` 1M 上下文）。
- **16-Die P 节点 KV 容量**：`Available KV cache memory: 13.26 GiB / Die`，`NPU KV cache size: 4,104,944 tokens / DP`（每 DP `3.91×` 1M 上下文）。

### 1.1 Decode 稳态吞吐与时延（`1M` 上下文启动）

**短上下文问答（`8K → 1K`）**：

| 并发 `C` | 1 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|
| **每步 ITL (ms)** | **19.35** | **22.71** | **27.07** | **33.30** | **42.77** |
| 单流吞吐 (tok/s, `A=3/4/5`) | 155.1 / 206.8 / 258.4 | 132.1 / 176.2 / 220.2 | 110.8 / 147.8 / 184.7 | 90.1 / 120.1 / 150.1 | 70.1 / 93.5 / 116.9 |
| 聚合吞吐 (tok/s, `A=3/4/5`) | 155 / 207 / 258 | 528 / 705 / 881 | 887 / 1182 / 1478 | 1441 / 1922 / 2402 | **2244 / 2993 / 3741** |
| TTFT 中位数 (s) | 0.365 | 0.669 | 0.611 | 0.665 | 0.772 |

**Agent 多轮对话（`128K → 1K`）**：

| 并发 `C` | 1 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|
| **每步 ITL (ms)** | **19.76** | **24.03** | **29.59** | **36.64** | **48.24** |
| 单流吞吐 (tok/s, `A=3/4/5`) | 151.9 / 202.5 / 253.1 | 124.8 / 166.4 / 208.0 | 101.4 / 135.2 / 169.0 | 81.9 / 109.2 / 136.5 | 62.2 / 82.9 / 103.6 |
| 聚合吞吐 (tok/s, `A=3/4/5`) | 152 / 202 / 253 | 499 / 666 / 832 | 811 / 1081 / 1352 | 1310 / 1747 / 2184 | **1990 / 2653 / 3316** |
| TTFT 中位数 (s) | 0.440 | 0.470 | 0.754 | 0.820 | 0.956 |

**超长上下文（`256K → 1K`）**：

| 并发 `C` | 1 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|
| **每步 ITL (ms)** | **20.36** | **25.27** | **31.20** | **40.03** | **53.82** |
| 单流吞吐 (tok/s, `A=3/4/5`) | 147.4 / 196.5 / 245.6 | 118.7 / 158.3 / 197.9 | 96.2 / 128.2 / 160.3 | 74.9 / 99.9 / 124.9 | 55.7 / 74.3 / 92.9 |
| 聚合吞吐 (tok/s, `A=3/4/5`) | 147 / 197 / 246 | 475 / 633 / 792 | 769 / 1026 / 1282 | 1199 / 1599 / 1998 | **1784 / 2379 / 2973** |
| TTFT 中位数 (s) | 0.454 | 0.538 | 0.829 | 0.897 | 1.228 |

**16-Die Prefill 冷吞吐（`cached=0`，`out=1`，`DP4×PCP4`，`BAT=16384`）**：

| 上下文长度 | `C=1` TTFT / 吞吐 | 高并发聚合吞吐 |
|---|---:|---:|
| **~6K**（`6,872 tok`） | `0.438s`（`15.7K tok/s`） | `C=16`: **`65.3K tok/s`**（`1.683s`） |
| **~27K**（`27,268 tok`） | `1.079s`（`25.3K tok/s`） | `C=8`: **`70.7K tok/s`**（`3.085s`） |
| **~109K**（`109,071 tok`） | **`3.998s`**（`27.3K tok/s`） | `C=4`: **`72.4K tok/s`**（`6.030s`） |

### 1.2 8-Die Prefill 节点实测（`single_node_1p1d` P 侧，`PCP2×TP4 + EP8`）

- **核心配置**：`max_model_len=1048576`（1M）、`KV_DTYPE=int8_swa_bf16`、DSpark `MTP=5`、`--enforce-eager`、`--swa-bounded-replay`、`--max-num-batched-tokens 8192`、`--long-prefill-token-threshold 4096`、`enable_fused_mc2=3`（MegaMoe）、`enable_shared_expert_dp=true`、补丁 `0029`（PR `#28815` `PCP>1` 非末块 Decoder 尾部跳过）；`P_GPU_UTIL=0.91`。
- **冷 Prefill 实测**（`Cached=0, Err=0`，`v0.35.0rc2` / `CANN 9.3.0.P036`）：

| 场景 | `P_GPU_UTIL=0.91`（默认配置） |
|---|---:|
| 可用 KV 显存 / Token 容量 | **`6.63 GiB` / `2.57M`**（`2.46×` 1M） |
| **8K**（`C=1`） | **`0.404s`**（`20.3K tok/s`） |
| **32K**（`C=1`） | **`1.462s`**（`22.4K tok/s`） |
| **64K**（`C=1`） | **`2.884s`**（`22.7K tok/s`） |
| **128K**（`C=1`） | **`6.011s`**（`21.8K tok/s`） |
| **256K**（`C=1`） | **`13.346s`**（`19.6K tok/s`） |
| **70% 上下文高压（`734K` 冷请求）** | `C=3`: **`155.48s`**（`14,147 tok/s`，3/3 PASS） |
| **压测峰值 HBM / 裕量** | **`59.97 GB` / `4.03 GB`**（`delta=+30 MB`） |

### 1.3 精度验证

| 评测项 | 结果 | 备注 |
|---|---|---|
| **GSM8K-100**（`c=16`） | **`98 / 100`**（`98.0%`） | `trunc=0`，耗时 `13.4s` |
| **Multi-Needle**（`15` 题，长上下文） | **`15 / 15`**（`100.0%`） | 耗时 `21.7s` |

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
