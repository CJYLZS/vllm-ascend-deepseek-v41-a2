# Ascend A3（910C / `9362`）双机 1P1D（`DP2×TP8 + EP16`）部署与实测

在 **2 × Ascend 910C（`9362`，每机 16 Die × 64 GiB HBM，单 Die `20 AIC / 40 AIV`, `dav-2201`）** 上以 **`A3_TOPOLOGY=dp2_tp8_ep16`** 部署 `DeepSeek-V4.1-Flash-1214-w4a8-Ascend`（1 Prefill + 1 联合 Decode + Proxy），基座镜像 `vllm-ascend:v0.35.0rc1`（`4ec488863`），使用补丁序列 [`series.a3.conf`](../series.a3.conf) 与 [`start-pd-a3.sh`](../start-pd-a3.sh)。

---

## 1. 实测数据（[`bench/bench_pd.py`](../bench/bench_pd.py)）

- **测试口径**：[`bench/bench_pd.py`](../bench/bench_pd.py)（`FILLER` prompt、`/tokenize` 校准、`temperature=0`、`ignore_eos=True`、`reps=3` 取中位数；汇总 D 节点 `DP0 + DP1` 的 Prometheus `/metrics` 计算 `每步 ITL` 与 `A_spec`，按固定 `A = 3 / 4 / 5` 归一化单流与聚合吞吐）。
- **核心配置**：`max_model_len=1048576`（1M）、`KV_DTYPE=int8_swa_bf16`、DSpark `MTP=5`；
  - **P 节点（16 Die）**：`DP4×PCP4×TP1 + EP`、`--enforce-eager`、`max_num_batched_tokens=16384`、`P_GPU_UTIL=0.90`、`enable_fused_mc2=3`、`enable_shared_expert_dp=true`；
  - **D 节点（16 Die）**：`DP2×TP8 + EP16`、`FULL_DECODE_ONLY`（`cudagraph_capture_sizes=[6,12,24,48,96,192]`）+ `enable_static_kernel=true`、`D_GPU_UTIL=0.95`（单 Die 可用 KV **`32.12 GiB`**）、`mhc_a3` V8 + `qb8` + `w8a8_nz` + `moe_w4a8_a3 (MAX_M=384)` + `0018` QLI V2 + `0024` 异步元数据 + `0026` SMLA Replay 去重 + `fast_greedy_argmax`。

### 1.1 Decode 稳态吞吐与时延（`1M` 上下文启动）

**短上下文问答（`8K → 1K`）**：

| 并发 `C` | 1 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|
| **每步 ITL (ms)** | **21.51** | **24.35** | **27.77** | **33.08** | **41.18** |
| 单流吞吐 (tok/s, `A=3/4/5`) | 139.5 / 186.0 / 232.5 | 123.2 / 164.3 / 205.3 | 108.0 / 144.0 / 180.1 | 90.7 / 120.9 / 151.1 | 72.9 / 97.1 / 121.4 |
| 聚合吞吐 (tok/s, `A=3/4/5`) | 139 / 186 / 232 | 493 / 657 / 821 | 864 / 1152 / 1440 | 1451 / 1935 / 2418 | **2331 / 3108 / 3885** |
| TTFT 中位数 (s) | 0.364 | 0.533 | 0.722 | 0.742 | 0.878 |

**Agent 多轮对话（`128K → 1K`）**：

| 并发 `C` | 1 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|
| **每步 ITL (ms)** | **21.96** | **25.12** | **29.29** | **35.80** | **45.72** |
| 单流吞吐 (tok/s, `A=3/4/5`) | 136.6 / 182.1 / 227.7 | 119.4 / 159.2 / 199.0 | 102.4 / 136.6 / 170.7 | 83.8 / 111.7 / 139.7 | 65.6 / 87.5 / 109.4 |
| 聚合吞吐 (tok/s, `A=3/4/5`) | 137 / 182 / 228 | 478 / 637 / 796 | 819 / 1093 / 1366 | 1341 / 1788 / 2235 | **2100 / 2800 / 3500** |
| TTFT 中位数 (s) | 0.441 | 0.512 | 0.846 | 0.906 | 1.055 |

**长上下文编程（`256K → 1K`）**：

| 并发 `C` | 1 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|
| **每步 ITL (ms)** | **23.78** | **27.37** | **31.52** | **39.49** | **52.40** |
| 单流吞吐 (tok/s, `A=3/4/5`) | 126.1 / 168.2 / 210.2 | 109.6 / 146.1 / 182.7 | 95.2 / 126.9 / 158.6 | 76.0 / 101.3 / 126.6 | 57.2 / 76.3 / 95.4 |
| 聚合吞吐 (tok/s, `A=3/4/5`) | 126 / 168 / 210 | 438 / 585 / 731 | 761 / 1015 / 1269 | 1216 / 1621 / 2026 | **1832 / 2443 / 3053** |
| TTFT 中位数 (s) | 0.583 | 0.779 | 0.950 | 1.029 | 1.357 |

### 1.2 冷启动 Prefill 速度与高压显存（`cached=0`，`max_tokens=1`）

| Prompt 长度 | 单流 `c=1` TTFT (s) | 单流 Prefill (tok/s) | `c=4` TTFT (s) | 1P（`DP4×PCP4`）`c=4` 聚合 (tok/s) |
|---|---:|---:|---:|---:|
| `8K`（8,164 tok） | **0.488** | 16,720 | **0.653** | **49,825** |
| `32K`（32,739 tok） | **1.343** | 24,357 | **1.984** | **65,813** |
| `64K`（65,471 tok） | **2.484** | 26,338 | **3.779** | **69,213** |
| `128K`（130,927 tok） | **4.948** | 26,448 | **7.519** | **69,586** |
| `256K`（261,848 tok） | **10.378** | 25,218 | **15.507** | **67,481** |
| **`734K` 高压**（`733K × 4`） | — | — | **50.40**（4/4 PASS） | **58,193**（HBM 峰值 `61,709 MiB`，裕量 `3,827 MiB`） |

### 1.3 跨机 KV 传输、显存与精度验证

- **跨机 KV 传输（849 次统计）**：`DP0` `p50=22.47 ms / p95=74.70 ms`；`DP1` `p50=27.74 ms / p95=94.38 ms`。
- **压测后稳态 HBM（`65,536 MiB` / Die）**：P 节点 `60,449–60,813 MiB`（余 `~4.6–5.0 GiB`）；D 节点 `63,932–64,297 MiB`（余 `~1.2–1.6 GiB`）。

| 评测项 | 结果 | 备注 |
|---|---|---|
| **GSM8K-100**（`c=16`） | **`98 / 100`** | `1,399.3 tok/s`，0 错误 / 0 乱码，`mean_accept_len = 4.19 / 4.20` |
| **NIAH**（`60K / 120K×2 / 240K`） | **`4 / 4 PASS`** | `240K TTFT 565.4 ms` |
| **JSON / Tool Calling / 中文逻辑** | **`3 / 3 PASS`** | 结构化输出与工具调用正常 |

---

## 2. 部署步骤

```bash
# 复制模板并填写 IMAGE / MODEL / P_IP / D_IP / PROXY_IP / NIC_NAME，设置 A3_TOPOLOGY="dp2_tp8_ep16"
cp pd/cluster.a3.env.example pd/cluster.a3.env && vi pd/cluster.a3.env

# Node 1（P + Proxy）
bash start-pd-a3.sh prepare
bash start-pd-a3.sh p
bash start-pd-a3.sh proxy

# Node 2（D：BUILD_KERNELS=1 首次同步编译 AscendC Decode 内核）
BUILD_KERNELS=1 bash start-pd-a3.sh prepare
bash start-pd-a3.sh d

# 状态检查与停机
bash start-pd-a3.sh status
bash start-pd-a3.sh stop
```
