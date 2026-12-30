# A2（910B4）4 机 2P2D PD 分离部署与实测

在 **4 × 8 卡 Ascend 910B4（A2，64 GiB HBM）** 集群上基于 `MooncakeConnectorV2` + RoCE 光口部署 `DeepSeek-V4.1-Flash-1214-w4a8-Ascend`（2 Prefill + 2 Decode + Proxy），启用全套 A2 补丁（`0001–0022` 含 `0019` 异步元数据 + 5 套 AscendC 内核 + `PGO` + Decode 侧 `STATIC_KERNEL=1`）。

---

## 1. 实测数据（与单机 `bench/bench.py` 完全同口径）

- **测试口径**：[`bench/bench_pd.py`](../bench/bench_pd.py)（与 [`bench/bench.py`](../bench/bench.py) 完全相同的 `FILLER` prompt、`temperature=0`、`ignore_eos=True`、`reps=3` 取中位数；汇总 `D1 + D2` 的 Prometheus `/metrics` 指标计算 `每步 ITL` 与 `A_spec`，并按固定 **`A = 3 / 4 / 5`** 归一化单流与聚合吞吐）。
- **核心配置**：`max_model_len=524288`（512K）、`INT8_LONG_KV=1`（`int8_swa_bf16`）、`PGO=1`、`DSV41_OPT_ASYNC_DEV_META=1`；
  - **P1 / P2（Prefill）**：TP8/EP8、`--enforce-eager`、`STATIC_KERNEL=0`、`P_GPU_UTIL=0.88`、`P_NUM_GPU_BLOCKS_OVERRIDE=48000`（`~4.53M tokens` / 节点）；
  - **D1 / D2（Decode）**：TP8/EP8、`FULL_AND_PIECEWISE` ACLGraph + `STATIC_KERNEL=1`、`D_GPU_UTIL=0.92`、`D_NUM_GPU_BLOCKS_OVERRIDE=60000`（`~5.67M tokens` / 节点，2D 合计 `~11.3M tokens` / `21.6× @ 512K`）。

### 1.1 Decode 稳态吞吐与时延（`512K` 上下文启动）

**短上下文问答（`8K → 1K`）**：

| 并发 `C` | 1 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|
| **每步 ITL (ms)** | **20.94** | **22.13** | **25.51** | **32.80** | **41.29** |
| 单流吞吐 (tok/s, `A=3/4/5`) | 143.3 / 191.0 / 238.8 | 135.5 / 180.7 / 225.9 | 117.6 / 156.8 / 196.0 | 91.5 / 122.0 / 152.5 | 72.7 / 96.9 / 121.1 |
| 聚合吞吐 (tok/s, `A=3/4/5`) | 143 / 191 / 239 | 542 / 723 / 904 | 941 / 1254 / 1568 | 1464 / 1951 / 2439 | **2325 / 3100 / 3875** |
| TTFT 中位数 (s) | 0.442 | 0.973 | 0.905 | 1.313 | 1.324 |

**Agent 多轮对话（`128K → 1K`）**：

| 并发 `C` | 1 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|
| **每步 ITL (ms)** | **20.85** | **22.23** | **26.06** | **33.30** | **42.16** |
| 单流吞吐 (tok/s, `A=3/4/5`) | 143.9 / 191.8 / 239.8 | 135.0 / 180.0 / 225.0 | 115.1 / 153.5 / 191.9 | 90.1 / 120.1 / 150.1 | 71.2 / 94.9 / 118.6 |
| 聚合吞吐 (tok/s, `A=3/4/5`) | 144 / 192 / 240 | 540 / 720 / 900 | 921 / 1228 / 1535 | 1441 / 1922 / 2402 | **2277 / 3036 / 3795** |
| TTFT 中位数 (s) | 1.305 | 1.849 | 2.090 | 2.427 | 2.958 |

**长上下文编程（`256K → 1K`）**：

| 并发 `C` | 1 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|
| **每步 ITL (ms)** | **21.03** | **22.79** | **26.33** | **33.60** | **40.96** |
| 单流吞吐 (tok/s, `A=3/4/5`) | 142.7 / 190.2 / 237.8 | 131.6 / 175.5 / 219.4 | 113.9 / 151.9 / 189.9 | 89.3 / 119.1 / 148.8 | 73.2 / 97.6 / 122.1 |
| 聚合吞吐 (tok/s, `A=3/4/5`) | 143 / 190 / 238 | 526 / 702 / 877 | 911 / 1215 / 1519 | 1429 / 1905 / 2381 | **2344 / 3125 / 3906** |
| TTFT 中位数 (s) | 2.293 | 3.042 | 3.372 | 4.061 | 5.112 |

> 对比同口径单机 A2（[docs/a2-tp8.md](a2-tp8.md)）：`C=32` 档位 `每步 ITL` 在 `8K / 128K / 256K` 分别从 `54.81 / 60.29 / 65.01 ms` 降至 **`41.29 / 42.16 / 40.96 ms`**（**`-24.7%` / `-30.1%` / `-37.0%`**），`256K C=32` 聚合吞吐提升 **`+58.7%`**。

### 1.2 冷启动 Prefill 速度（无 Prefix Cache 命中，`cached=0`，`max_tokens=1`）

| Prompt 长度 | 单流 `c=1` TTFT (s) | 单流 Prefill (tok/s) | 2P 多并发聚合 (tok/s) |
|---|---:|---:|---:|
| ~7K（6,898 tok） | **0.664** | 10,386 | **24,390**（`c=16`） |
| ~27K（27,294 tok） | **2.081** | 13,116 | **19,796**（`c=8`） |
| ~109K（109,097 tok） | **8.327** | 13,102 | **27,673**（`c=4`） |

### 1.3 跨机 RoCE KV 传输与压测后 HBM 余量

- **跨机 KV 传输（全量 4,736 次传输统计，含 256K `C=32` 与 109K 冷 Prefill）**：
  - `D1`（2,488 次）：`min = 0.89 ms`、`p50 = 2.90 ms`、`p95 = 33.92 ms`
  - `D2`（2,248 次）：`min = 0.93 ms`、`p50 = 2.90 ms`、`p95 = 44.83 ms`
- **压测后 4 机稳态 HBM 占用（`65,536 MiB` 总量）**：
  - **P1 / P2**：`60,653–60,744 MiB`（余 **`~4.7 GiB`**；空载 `~58.2 GiB`，长文冷 Prefill 峰值激活约占 `+2.5 GiB`）
  - **D1 / D2**：`62,084–62,130 MiB`（余 **`~3.4 GiB`**，含 `STATIC_KERNEL=1` 与 48 个图桶）

> **关键调优经验**：Prefill 节点若套用单机默认的 `68000` 块，启动后仅余不足 `200 MiB` HBM，长文冷 Prefill 会触发 PyTorch NPU 分配器剧烈抖动（64K TTFT 退化至 `>100s`）。通过 `P_GPU_UTIL=0.88` + `P_NUM_GPU_BLOCKS_OVERRIDE=48000` 预留 `~4.7 GiB` 余量后，64K 冷 Prefill 恢复至 `~5.1s`（`>12.7K tok/s`）。

---

## 2. 架构与端口规划

| 节点 | 角色与容器名 | HTTP 端口 | Mooncake `kv_port` | 关键模式 |
|---|---|---:|---:|---|
| Node 1 (`P1_IP`) | Prefill `dsv41-p1` + Proxy `dsv41-pd-proxy` | `8101` / `8000` | `30001` | `--enforce-eager`, `STATIC_KERNEL=0` |
| Node 2 (`P2_IP`) | Prefill `dsv41-p2` | `8102` | `30002` | `--enforce-eager`, `STATIC_KERNEL=0` |
| Node 3 (`D1_IP`) | Decode `dsv41-d1` | `8201` | `30101` | `FULL_AND_PIECEWISE`, `STATIC_KERNEL=1` |
| Node 4 (`D2_IP`) | Decode `dsv41-d2` | `8202` | `30102` | `FULL_AND_PIECEWISE`, `STATIC_KERNEL=1` |

**需放通端口**：`8000`（对外 API）、`8101/8102/8201/8202`（Proxy ↔ 后端）、`30000–30200`（Mooncake `kv_port` 及相邻 RPC 端口）、`20000–28000`（ADXL 动态传输段，`kv_port` 严禁落在此段）。

---

## 3. 部署步骤

### 第 1 步：填写 `pd/cluster.env`

将仓库同步到 4 台机器后，复制模板并填写各节点 IP、业务网卡名、模型路径与本地缓存目录（检查 `df -h`，若 `/var` 分区较小请将 `RUNTIME_ROOT`/`SRC_DIR`/`CACHE_DIR` 指向大容量数据盘如 `/data/dsv41-pd/...`）：

```bash
cp pd/cluster.env.example pd/cluster.env
vi pd/cluster.env
```

### 第 2 步：部署前预检（每台节点）

```bash
bash pd/01_preflight.sh
# 可选：验证跨机 NPU RoCE 光口连通性
bash pd/01_preflight.sh --peer-npu-ip <PEER_NPU0_IP>
```

### 第 3 步：单机建树 + 多机分发（省 3× 编译时间）

4 台硬件/镜像/路径同构时，只需在 Node 1 建树编译一次，再 `tar` 同步源码树至另外 3 台（指纹 100% 命中，零重编）：

```bash
# 仅在 Node 1 执行
bash start-pd.sh prepare

# 将 repo 与 tree 同步至 Node 2/3/4（按实际路径调整）
for ip in "$P2_IP" "$D1_IP" "$D2_IP"; do
  tar -C /data/dsv41-pd -cf - repo tree | ssh "$ip" "tar -C /data/dsv41-pd -xf -"
done
```

> 若宿主机未安装 `git`/`patch`，可用镜像内自带的 `git` 做薄包装脚本加入 `PATH`（`docker run --rm -v <dir>:<dir> --entrypoint git <IMAGE> "$@"`）。

### 第 4 步：启动 P1 / P2 / D1 / D2 与 Proxy

建议先启动 `P1`、`P2` 与 `D1`；待 `D1` 首次完成 `STATIC_KERNEL=1` 编译并生成快载快照（`static_kernel_install_cache/`）后，直接将 `D1` 缓存同步到 `D2` 再起 `D2`（图捕获可从 `~34 min` 缩短至 **`~26–30 s`**）：

```bash
# Node 1（Prefill 1 + Proxy）
bash start-pd.sh p1
bash start-pd.sh proxy

# Node 2（Prefill 2）
bash start-pd.sh p2

# Node 3（Decode 1，首次冷编静态核并落盘快载快照）
bash start-pd.sh d1

# 待 D1 /health 返回 200 后，同步静态核缓存至 Node 4 再起 D2
ssh "$D1_IP" "tar -C $CACHE_DIR -cf - static_kernel_install_cache static_kernel_compile_outputs" \
  | ssh "$D2_IP" "tar -C $CACHE_DIR -xf -"
ssh "$D2_IP" "cd /path/to/repo && bash start-pd.sh d2"
```

### 第 5 步：冒烟验收与同口径压测

```bash
# 4 后端 /health + 非流式/流式/4并发 + KV 传输审计
bash pd/03_smoke_and_diag.sh

# 同口径 8K/128K/256K + 冷 Prefill 压测
python3 bench/bench_pd.py \
  --proxy-url "http://${PROXY_IP}:${PROXY_PORT}" \
  --tok-url "http://${P1_IP}:${P1_PORT}" \
  --decoder-urls "http://${D1_IP}:${D1_PORT},http://${D2_IP}:${D2_PORT}"
```

---

## 4. 可选：跨机共享 MemCache Host RAM KV 池（`MultiConnector`）

通过 `pd/cluster.env` 可按需开启跨机共享 Host RAM KV 池（`MooncakeConnectorV2` + `AscendStoreConnector/memcache` 组合，依赖 `0014` + `0020` + `0021` 补丁，默认关闭）：

```bash
# pd/cluster.env
PD_PULL_TRANSFER_MODE="batch"   # Decode 拉取模式：request（默认）或 batch
P_KV_OFFLOAD="1"                # 开启 P1/P2 跨机共享 MemCache 池（2P × 8 × 16 GiB = 256 GiB）
D_KV_OFFLOAD="0"                # 开启 D1/D2 回写（save_decode_cache=true）需驱动 HDK >= 26.1.0
KV_META_HOST="10.0.0.11"        # MetaService 所在节点 IP（由该节点自动拉起 dsv41-pd-mmc-meta）
KV_PROTOCOL="device_rdma"       # A2 跨机推荐 device_rdma（NPU RoCE）；备选 host_tcp
KV_DRAM_GB="16"                 # 每 rank Host RAM 容量（TP=8 时整机 128 GiB）
PD_SAVE_DECODE_CACHE="1"        # D_KV_OFFLOAD=1 时生效
```

- **4×8 910B4 实测验证**（`P_KV_OFFLOAD=1`、`device_rdma`、`16 GiB/rank`、`HDK 25.5.6`）：
  - `P1 + P2` 16 rank 零报错注册 **`256 GiB`** 共享 DRAM 池；
  - 跨机 PUT → GET 验证（`P1` 写入从未见过的 `16K` prompt → `P2` 直接拉取）：`P1` 冷算 `1.364s` → `P2` 跨机命中 **`16,000 / 16,048` tokens（100% 完整块）** 仅 **`0.412s`（`3.31×` 提速）**；Proxy 全链路续写 32 tokens **`0.861s`**。
  - **驱动要求**：`D_KV_OFFLOAD=1`（Decode 侧 `AscendStoreConnector` + `save_decode_cache=true`）在 A2/A3 上需要 **`HDK >= 26.1.0`**；低版本驱动仅开 `P_KV_OFFLOAD=1` 即可。

---

## 5. 常用运维与一键回退

```bash
bash start-pd.sh status        # 查看当前节点 PD 容器与 NPU HBM
bash start-pd.sh stop          # 停止 PD 容器并等待显存回落 <5 GiB
bash start-pd.sh standalone    # 紧急回退：在当前节点拉起单机 TP8 同构服务
bash pd/03_smoke_and_diag.sh --collect   # 故障时离线打包诊断日志
```
