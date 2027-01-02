# vllm-ascend-deepseek-v41-a2

在 **Ascend A2（8 × 910B3 / 910B4，64 GiB HBM）** 上部署与优化 `DeepSeek-V4.1-Flash-1214-w4a8-Ascend`（兼容 `1017` 权重）的独立补丁、启动脚本与基准测试仓库（Apache-2.0），基于官方 **vllm-ascend v0.35.0rc1**（Model Runner V2）。

- **基座镜像**：`quay.nju.edu.cn/ascend/vllm-ascend:v0.35.0rc1`（`vllm-ascend@4ec488863` / `vllm@4cc0dd4` / CANN `9.3.0.P253` / Python `3.12.13` / `triton-ascend 3.6.0+dev20261215`）
- **唯一配置源**：[`base.conf`](base.conf)（其他基座分支 `v0340` / `v0320` / `v0300` / `v2` / `v1` 各自保留）
- **核心优化**：G64 INT8 长 KV（`0013`）+ 5 套 A2 AscendC Decode 内核（`0017`）+ `QuantLightningIndexerV2` A2 核（`0018`）+ 图外异步 `TargetDeviceMetadata`（`0019`）+ Breakable ACLGraph & 静态核快载（`0007`/`0008`）+ PGO `libpython3.12` + `MooncakeConnectorV2` PD 分离（`0020`/`0021`）。

---

## 支持矩阵与文档导航

| 硬件 / 拓扑 | 部署模式 | 启动脚本 / 配置 | 核心实测亮点（`512K`, `DSpark MTP=5`, 静态核 + PGO） | 详细文档与实测 |
|---|---|---|---|---|
| **Ascend A2（910B3）单机 8 卡** | **单机 TP8/EP8 混跑** | `start-server.sh` | KV 容量 **`6.42M tokens`（`12.25× @ 512K`）**；`8K / 128K / 256K` 单流 ITL **`20.20 / 19.82 / 19.74 ms`**，`C=16` **`38.23 / 41.74 / 44.54 ms`**；`GSM8K 98%`、`Multi-Needle 15/15` | [docs/a2-tp8.md](docs/a2-tp8.md) |
| **Ascend A2（910B4）通用 `nPmD`** | **多机 `nPmD` PD 分离（含 4 机 `2P2D` 实测）** | `start-pd.sh` + `launcher/` + `pd/cluster.env.example` | **`256K C=32` ITL `40.96 ms`**，`A=3/4/5` 聚合 **`2344 / 3125 / 3906 tok/s`**；`PCP4×TP2` 冷 Prefill 聚合 **`35.0K tok/s`**（`109K c=4`）；跨机 RoCE KV `p50=2.90 ms`；支持 `1P1D/2P2D/3P5D/4P4D` | [docs/a2-pd-2p2d.md](docs/a2-pd-2p2d.md) |
| **Ascend A3（910C）2 机 32 芯** | **2 机 `1P1D`（`DP2×TP8+EP16`）** | `start-pd-a3.sh` + `pd/cluster.a3.env.example`（`dp2_tp8_ep16`） | `1M` 上下文，单 Die KV `32.12 GiB`；`8K / 128K` 单流 ITL **`21.51 / 21.96 ms`**，`8K C=32` **`41.18 ms`**（`A=3/4/5` 聚合 **`2331 / 3108 / 3885 tok/s`**）；1P 冷 Prefill 聚合 **`68.1K tok/s`**；`GSM8K 98/100`、`NIAH 4/4` | [docs/a3-pd-1p1d-ep16.md](docs/a3-pd-1p1d-ep16.md) |
| **Ascend A3（910C）2 机 / 单机** | **2 机 `1P2D`（`2×TP8+EP8`）** / **单机 `1P1D`** | `start-pd-a3.sh` + `launcher/` + `pd/cluster.a3.env.example`（`2x_tp8_ep8` / `single_node_1p1d`） | `v0.35.0rc2` `1M` 上下文，单 D 实例 KV `8.70M tok`（`17.04 GiB/Die`）；`8K / 128K / 256K` 单流 ITL **`19.35 / 19.76 / 20.36 ms`**，`8K C=4/8/32` **`22.71 / 27.07 / 42.77 ms`**；`GSM8K 98/100`、`Multi-Needle 15/15` | [docs/a3-pd-1p2d-ep8.md](docs/a3-pd-1p2d-ep8.md) |

---

## 公共前置步骤

### 1. 重组 Engram 权重

下载权重后，需在 `engram_int8/` 目录下执行重组脚本（运行时仅认合并后的单文件 `.safetensors`）：

```bash
cd /path/to/DeepSeek-V4.1-Flash-1214-w4a8-Ascend/engram_int8
bash reassemble_engram_weights.sh   # 需额外 ~184 GiB；--check-only 仅校验
```

### 2. 选择部署模式启动

- **A2 单机 TP8/EP8 混跑**（默认一键起服，含 PGO、外部 KV 池与完整参数说明）：见 [docs/a2-tp8.md](docs/a2-tp8.md)
  ```bash
  MODEL=/path/to/DeepSeek-V4.1-Flash-1214-w4a8-Ascend MAXLEN=524288 bash start-server.sh
  ```
- **A2 通用 `nPmD` PD 分离**（纯 Python 3.7+ 标准库 `launcher/` 编排，支持 `1P1D/2P2D/3P5D/4P4D`，含 `01_preflight.sh` 预检、静态核快载同步、`03_smoke_and_diag.sh` 验收与 `tests/ut/launcher` 回归单测）：见 [docs/a2-pd-2p2d.md](docs/a2-pd-2p2d.md)
  ```bash
  cp pd/cluster.env.example pd/cluster.env && vi pd/cluster.env
  bash start-pd.sh prepare
  bash start-pd.sh p1   # / p2..pN / d1..dM / auto / proxy
  ```
- **A3 PD 分离**（同样由纯 Python 3.7+ `launcher/` 驱动，支持 `dp2_tp8_ep16` / `2x_tp8_ep8` / `single_node_1p1d`）：见 [docs/a3-pd-1p1d-ep16.md](docs/a3-pd-1p1d-ep16.md) 与 [docs/a3-pd-1p2d-ep8.md](docs/a3-pd-1p2d-ep8.md)
  ```bash
  cp pd/cluster.a3.env.example pd/cluster.a3.env && vi pd/cluster.a3.env
  BUILD_KERNELS=1 bash start-pd-a3.sh prepare
  bash start-pd-a3.sh p   # / d / proxy
  ```

---

## 补丁清单

完整说明与上游来源见 [patches/MANIFEST.md](patches/MANIFEST.md)，A2 主线序列定义在 [`series.conf`](series.conf)：

| 补丁 | 核心内容 |
|---|---|
| `0001`–`0006` | Gate 开关、DSA V4.1 缓存/槽位/Engram/MoE/QLI TP 分片等基础优化 |
| `0007`–`0008` | Breakable `FULL_AND_PIECEWISE` SWA replay、静态核预安装快照秒级快加载与单算子缓存 |
| `0009`–`0012` | Eager 单流 QKV、无损 Super-Slot 紧凑布局（BF16 回退）、批量 SWA 调度 |
| `0013`–`0015` | 上游 `#23515` G64 INT8 长 KV（`int8_swa_bf16`）、Mooncake 外部池兼容、上游 `#28032` `HcPre`/`A8W4 GMM` |
| `0016`–`0018` | Triton 融合 partial-RoPE + SWA scatter、5 套 A2 AscendC Decode 内核（`kernels/a2_decode/`）、QLI V2 A2 算子优化 |
| `0019` | A2 图外异步 `TargetDeviceMetadata`（`ExternalEvent`）+ `replay_start` 跨组 SMLA 元数据去重（含静态核冷编兼容修复） |
| `0020`–`0022` | 放行 `int8_swa_bf16` 与 `MooncakeConnectorV2` / `MultiConnector` 共存、`wo_a` 3D `FRACTAL_NZ` storage 修复 |
| `0023`–`0029` | **仅入 `series.a3.conf`**：A3（910C）Triton Decode 融合包（`0023`）、`FULL_DECODE_ONLY` 异步元数据（`0024`）、A3 AscendC Decode 内核含 `mhc_a3` V8 BF16-Gate 融合（`0025`）、SMLA Replay 去重与 `moe_w4a8_a3` 20-AIC/40-AIV W4A8 MoE 流式 INT4 NZ 内核（`0026`）、EP8 `AllGather` 通信门控（`0027`）、8 路直写 IPC P2P BF16 AllReduce 与 MoE Shared Add 融合 `hop8_a3` 及混合核分配 `ep8_a3`（`0028`）、上游 `#28815` PCP decoder tail-skip（`0029`） |
| `1001` / `vllm*` | 视觉编码器 TP 数据并行（`1001`）、TTFT CPU 快路径（`vllm-ttft-cpu-opt.patch`）、控制 token 保护（`vllm.patch`）、贪心采样快路径（`vllm-fast-greedy-argmax.patch`） |

---

## License

- 本仓库中的原创脚本（`start-server.sh`、`start-pd.sh`、`start-pd-a3.sh`、`launcher/`、`pd/`、`base.conf`、`pgo/build_scripts/`、`bench/`、`tests/` 等）、文档及原创补丁均采用 **[Apache License 2.0](LICENSE)** 授权。
- 补丁中包含的上游代码上下文及 backport（见 [patches/MANIFEST.md](patches/MANIFEST.md)）保留上游 **vLLM** / **vLLM-Ascend** 的 **Apache-2.0** 版权与许可声明。
- 预编译或本地构建的 PGO `libpython3.12.so.1.0` 遵循上游 **[Python Software Foundation License Version 2 (PSF-2.0)](https://docs.python.org/3/license.html)**。
