# vllm-ascend-deepseek-v41-a2

在 **8 × Ascend 910B3（A2）** 单机上服务 `DeepSeek-V4.1-Flash-1214-w4a8-Ascend`（兼容 `1017` 权重），
基于官方 **vllm-ascend v0.34.0rc1**（Model Runner V2，上游已移除 MRV1）。

- **基座**：`vllm-ascend v0.34.0rc1`（`f76408ca5`）、`vllm v0.34.0`（`62d4bc3c7`）、CANN `9.3.0`、Python `3.12.13`、`memcache_hybrid 1.3.1`
- **唯一配置源**：本目录的 `base.conf`（历史基座分支 `v0320` / `v0300` / `v2` / `v1` 各自保留）

## 实测数据

单机 8 × 910B3（A2），TP8/EP8，`DeepSeek-V4.1-Flash-1214-w4a8-Ascend`，`temperature=0`，
配置为 V2 runner + 6 个 gate + 共享专家多流 + PGO + `HCCL_OP_EXPANSION_MODE=AIV` + `VLLM_USE_BREAKABLE_CUDAGRAPH=1`（`FULL_AND_PIECEWISE`，15 个 decode 桶 `[1,2,3,4,5,6,8,10,12,14,16,20,24,28,32]` + 8 个 prefill 桶 `[16..512]` + SWA bounded replay）+ `STATIC_KERNEL=1`（`enable_static_kernel=true`、`enable_super_kernel=false`）+ `0005` 槽位映射标量化 + `0006` TP8 Indexer QLI 按请求分片 + `--renderer-num-workers 8` + `0010` Super-Slot 紧凑打包 + `0011` 长 KV `nope448_int8` 量化 + `0012` 批量 SWA 下发 + `vllm-ttft-cpu-opt.patch`（`DecodeStream` 32-token 窗口 / `validate_token_ids` C 级快路径 / `array('i')` 零拷贝 SHA-256 block hash），
`max_model_len=1048576`、KV 外部池 `16 GB/rank`（128 GiB/机）。

每步时延（`itl_ms`）取 3 次重复中位数；吞吐取同组最高值并附该次 `A_spec`（`A_spec` 随采样路径波动较大，性能判据以每步 `itl_ms` 为准）。

**8K prompt → 1024 输出**：

| 并发 | 1 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|
| **每步 ITL (ms)** | **23.21** | **29.46** | **35.36** | **42.41** | **55.63** |
| BF16 基线 ITL (ms) | 23.15 | 29.44 | 34.28 | 41.50 | — |
| 单流吞吐 (tok/s/流) | 204.6 | 152.7 | 91.6 | 72.9 | 54.5 |
| 聚合吞吐 (tok/s) | 204.6 | 610.7 | 732.6 | 1167.1 | 1742.6 |
| A_spec | 4.88 | 4.85 | 4.03 | 3.98 | 4.17 |
| TTFT 中位数 (s) | **0.184** | **0.379** | **0.556** | **0.666** | **0.773** |

**128K prompt → 1024 输出**（prefix cache 预热）：

| 并发 | 1 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|
| **每步 ITL (ms)** | **23.81** | **29.91** | **36.11** | **45.58** | **61.30** |
| BF16 基线 ITL (ms) | 23.66 | 29.56 | 35.70 | 45.58 | — |
| 单流吞吐 (tok/s/流) | 144.7 | 124.4 | 84.4 | 57.0 | 42.4 |
| 聚合吞吐 (tok/s) | 144.7 | 497.5 | 675.1 | 911.6 | 1357.5 |
| A_spec | 3.78 | 4.57 | 4.16 | 3.83 | 3.71 |
| TTFT 中位数 (s) | **0.612** | **0.851** | **1.184** | **1.829** | **2.497** |

- **HBM KV 容量**：**7,369,491 tokens**（并发 **7.03x @ 1M**，单卡 KV 显存 17.22 GiB，`GPU_UTIL=0.94`，`block_size=128`；相对未量化原生 BF16 基线 `4,018,894 tokens / 3.83x` 提升 **+83.4%**，相对 `0010` 无损紧凑打包 `5.44M` 再提升 **+35.4%**；设 `VLLM_ASCEND_V41_LONG_KV_QUANT=none` 可回退 `0010` 无损 BF16）
- **外部 KV 池**：8/8 rank 登记 **128 GiB**（`16 GB/rank`）
- **压测脚本**：[`bench/bench.py`](bench/bench.py)（纯标准库，基于 `/metrics` 引擎计数器统计真实 `itl_ms`、`A_spec` 与 `completion_tokens`，开启 `ignore_eos=True` 且每档并发先 32-token 预热 prefix cache 与图桶）：

```bash
# 8K -> 1024
python3 bench/bench.py --prompt-tokens 8192   --out-tokens 1024 --conc 1,4,8,16,32 --reps 3
# 128K -> 1024
python3 bench/bench.py --prompt-tokens 131072 --out-tokens 1024 --conc 1,4,8,16,32 --reps 3
```

### 长 KV 量化（`0011 nope448_int8`）精度评测

对比 `BF16` 基线（`VLLM_ASCEND_V41_LONG_KV_QUANT=none`），开启 `0011`（`nope448_int8`，`fp16` 16 路重复 scale + SMLA 核内反量化，NPU KV 容量 **`7,369,273 tokens / 7.03x @ 1M`**）的 4 项评测结果：

| 评测套件 | 规模 / 设置 | 实测结果 | 相对 `BF16` 基线 |
|---|---|---|---|
| **长上下文 PPL & Logprob 漂移** | 16 篇长文，72,593 tokens（`pos≥256`: 68,513；`pos≥1024`: 56,225） | `ppl_all=1.9505`，`ppl_long_kv=1.8789`，`ppl_deep=1.8270` | **`-0.0227%`** / **`+0.0562%`** / **`+0.0646%`**（`mean_abs_dlogp_pos256=0.0259`，`p95=0.1250`，`p99=0.2540`，`max=1.5000`） |
| **Multi-Depth Single & Multi-Needle** | 16K / 64K / 124K × 10%/50%/90% 深度 + 64K/124K 3-key Multi-Needle | **`15/15`** 精确命中 | 全部命中（无回退） |
| **Long-Context BoolQ** | 20 例（>2K 干扰间隔） | **`20/20`** | 与 BF16 **100%** 一致 |
| **Long-CoT Math 推理** | 10 题 | **`10/10`** 正确 | 与 BF16 **`10/10`** 一致 |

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

### 2.1 一键默认启动（开箱全量优化 + 重启自动命中缓存）

默认参数已内置全套性能优化与持久化缓存（6 个 gate + `HCCL_OP_EXPANSION_MODE=AIV` + Breakable ACLGraph + `GPU_UTIL=0.94` + 1214/EC/mm-encoder + `STATIC_KERNEL=1` + `0008` 静态算子快照快加载 + Triton/Numba/vLLM/pycache 持久化挂载），无需额外开关：

```bash
# 镜像默认取 base.conf 的 BASE_IMAGE（v0.34.0rc1）
export MODEL=/path/to/DeepSeek-V4.1-Flash-1214-w4a8-Ascend

bash start-server.sh                                          # 首次起服（自动建 tree-v0340、打补丁并冷编译静态算子）
FORCE=1 WAIT=1 bash start-server.sh                           # 后续重启 + 等 READY + 自检（自动命中全部缓存，~5 min 就绪）
DRY_RUN=1 bash start-server.sh                                # 只打印 docker 命令，不起容器
PREPARE_ONLY=1 bash start-server.sh                           # 仅建树与校验（不重启、不碰卡）
```

- **默认缓存自动命中**：同一宿主机使用同一 `NAME`（默认 `dsv41`）和相同参数重启时，`tree-v0340`、`triton`/`numba`/`pycache`/`static_kernel_compile_outputs` 与 `static_kernel_install_cache` 均会自动挂载复用；重启约 **5 min** 到 READY，首条请求 **< 1 s**（注：全新环境首次开启 `STATIC_KERNEL=1` 冷编译静态算子约需 **35 min**（已默认启用并发限流与孤儿进程回收，无僵尸进程风险），完成后后续重启即享受快加载；若曾因动态显存 profiling 导致 KV block 数 ±1–2 波动而未命中快加载，可按下方 `NUM_GPU_BLOCKS_OVERRIDE` 固定）。
- 默认服务名 `DeepSeek-V4.1-Flash`，端口 `8000`，容器名 `dsv41`（`NAME` 可覆盖）。

### 2.2 进阶自定义（本地 SSD 缓存 / 外部 KV 池 / 多机共享仓库）

若补丁仓库或工作目录位于 NFS，或多台机器共享同一仓库目录，建议将源码树与缓存目录重定向到各机本地 SSD，避免导入/编译期 NFS I/O 与跨机滚动重启时的 `.nfs*` 文件占用冲突，并按需开启外部 KV 池：

```bash
MODEL=/path/to/DeepSeek-V4.1-Flash-1214-w4a8-Ascend \
NAME=dsv41 \
MAXLEN=524288 \
KV_OFFLOAD=1 \
SRC_DIR=/var/cache/dsv41/tree-v0340 \
CACHE_DIR=/var/cache/dsv41/dsv41 \
PYCACHE_DIR=/var/cache/dsv41/dsv41/pycache \
NUM_GPU_BLOCKS_OVERRIDE=67793 \
FORCE=1 bash start-server.sh
```

- 单独迁移某一类缓存时，还可按需覆盖 `TRITON_CACHE_DIR`、`NUMBA_CACHE_DIR`、`STATIC_KERNEL_CACHE_DIR`、`STATIC_KERNEL_INSTALL_CACHE_DIR`（完整列表见 §4）。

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
| `GPU_UTIL` | 0.94 | HBM 显存利用率上限（实测峰值 64,383 / 65,536 MB，留有约 1.15 GiB 余量） |
| `RENDERER_NUM_WORKERS` | 8 | 前端多线程 tokenization worker 数（长上下文高并发避免单线程排队） |
| `BLOCK` | 128 | prefix cache 块粒度 |
| `SPEC_TOKENS` | 5 | DSpark MTP 步长（需为 5 的整数倍，10 实测更差） |
| `CUDAGRAPH_MODE` | `FULL_AND_PIECEWISE` | `FULL` 用于 decode，`PIECEWISE`（Breakable）用于短/残余 prefill；回退纯 decode 可设 `FULL_DECODE_ONLY` |
| `PREFILL_CUDAGRAPH_SIZES` | `16,32,64,128,144,192,256,512` | Breakable `PIECEWISE` prefill 捕获桶（覆盖短/残余 prefill，超桶回退 eager + SWA replay） |
| `DECODE_CUDAGRAPH_REQ_SIZES` | `1,2,3,4,5,6,8,10,12,14,16,20,24,28,32` | `FULL_AND_PIECEWISE` 下的 15 个 decode 请求数桶（对齐上游 `decode_cudagraph_capture_grid(32)`） |
| `STATIC_KERNEL` | `1` | 静态算子编译优化（`enable_static_kernel=true`，首次冷编译，后续重启复用缓存） |
| `SUPER_KERNEL` | `0` | 显式关闭 `enable_super_kernel`（避免 `enable_static_kernel=true` 自动开启导致每个 FULL 图 ~8 分钟不可缓存优化） |
| `SRC_DIR` | `${BASE_TREE:-$HERE/tree}` | 打补丁后的源码树目录（本分支默认为 `tree-v0340`；NFS 共享仓库或多机并行重启时建议改到本地盘如 `/var/cache/dsv41/tree-v0340`） |
| `NUM_GPU_BLOCKS_OVERRIDE` | `67793` | 默认在 `nope448_int8` + `0010` 模式下固定 `67793` 块，消除 `GPU_UTIL` 动态 profiling 的 ±1–2 block 抖动导致的 `static_kernel` 缓存失效；设 `0` 或 `auto` 可回退动态 profiling，关闭 `nope448_int8` 时自动回退动态 profiling |
| `CACHE_DIR` | `$LOG_DIR/cache` | 编译与运行缓存根目录（含 `vllm_cache`、`kernel_meta`；建议指向本机 SSD 如 `/var/cache/dsv41/<name>`） |
| `PYCACHE_DIR` | `$LOG_DIR/run/pycache` | Python `.pyc` 缓存宿主机目录（挂载至 `/workspace/run/pycache`，放本地盘可缩短导入与热启动） |
| `TRITON_CACHE_DIR` | `$CACHE_DIR/triton` | Triton JIT 编译缓存宿主机目录（挂载至 `/root/.triton`，消除重启后首请求 JIT 编译卡顿） |
| `NUMBA_CACHE_DIR` | `$CACHE_DIR/numba` | Numba 编译缓存宿主机目录（挂载至 `/root/.cache/numba`） |
| `STATIC_KERNEL_CACHE_DIR` | `$CACHE_DIR/static_kernel_compile_outputs` | 静态算子编译缓存宿主机目录（挂载至容器 `/workspace/static_kernel_compile_outputs`，支持跨机同步复用） |
| `STATIC_KERNEL_INSTALL_CACHE_DIR` | `$CACHE_DIR/static_kernel_install_cache` | `static_kernel` 预安装快照缓存目录（挂载至 `/workspace/static_kernel_install_cache`，命中指纹后 0.8s 一次性加载） |
| `VLLM_ASCEND_STATIC_KERNEL_FAST_RELOAD` | `1`（环境变量） | 启用 `0008` 静态算子预安装快照快加载（设 `0` 可回退逐桶检查流程） |
| `VLLM_ASCEND_V41_COMPACT_KV_SLOTS` | `1`（环境变量） | 启用 `0010` 无损 Super-Slot KV 紧凑打包，消除 C2 对齐空洞，KV 容量 `4.02M → 5.44M`；设 `0` 回退原生布局 |
| `VLLM_ASCEND_V41_LONG_KV_QUANT` | `nope448_int8` | 启用 `0011` 长 KV NoPE-448 per-token 对称 `int8` + RoPE-64 BF16 量化压缩，KV 总容量进一步提升至 `7.37M` tokens（`7.03x @ 1M`）；设 `off` / `none` 回退 `0010` 无损 BF16 |
| `CUSTOM_OPP_DIR` | `$SRC_DIR/custom_opp_smla_kv8` | `0011` 自定义 `sparse_flash_mla` AscendC OPP 缓存目录；首次按镜像 ID 与算子源码指纹自动编译并落盘缓存，后续重启直接挂载复用 |
| `VLLM_ASCEND_STATIC_KERNEL_JOBS` | `96` | `op_compiler` 并发编译作业上限（配合 `TE_PARALLEL_COMPILER=1`、`CANN_KNOWLEDGE_BANK_PROCESS_NUM=1`、`MAX_COMPILE_CORE_NUMBER=1` 与 `PR_SET_CHILD_SUBREAPER` 抑制并发风暴与孤儿 `RouteServer` 僵尸，单桶冷编约提速 1.81×） |
| `VLLM_ASCEND_STATIC_KERNEL_OP_CACHE` | `1` | 按算子内容 SHA-256 的跨配置增量静态核缓存（落盘至 `$STATIC_KERNEL_CACHE_DIR/static_kernel_op_cache/`；修改 `BAT` 或图桶表触发桶级未命中时仅编译新增算子，设 `0` 关闭） |
| `CUDAGRAPH_SIZES` | 34 桶 | `FULL_DECODE_ONLY` 等非 piecewise 模式兼容桶表（上游 27 桶 + 补 7 个 `6N`） |
| `PGO_SO` / `PGO` | 开启 | PGO 版 `libpython3.12.so.1.0`（3.12.13），设 `PGO=0` 关闭 |
| `KV_OFFLOAD` | 0 | 设 `1` 启用 Memcache 外部 KV 池（`KV_DRAM_GB` 控制每 rank DRAM GB 数，默认 16，整机 128 GiB；`KV_HUGEPAGES=auto|1|0`，默认 `auto` 自动挂载宿主机 `/dev/hugepages`） |
| `MULTISTREAM_SHARED_EXPERT` | 1 | 共享专家多流（与 fused MC2 互斥） |
| `PASSTHRU_ENVS_STR` | 6 gate + AIV + Breakable | 覆盖会整串替换；仅追加时请保留默认 6 个 gate、`HCCL_OP_EXPANSION_MODE=AIV` 与 `VLLM_USE_BREAKABLE_CUDAGRAPH=1` |
| `VLLM_1214_PATCH` | `1` | 启用 `vllm-1214.patch`（`0` 回退原 `vllm.patch`） |
| `EC_PATCH` | `1` | 启用 `vllm-ec.patch` 并注入 encoder 缓存与计算预算环境变量 |
| `VLLM_TTFT_CPU_OPT_PATCH` | `1` | 启用 `vllm-ttft-cpu-opt.patch`（`DecodeStream` 32-token 后缀窗口、`validate_token_ids` C 级快路径、`array('i')` 零拷贝 SHA-256 block hash） |
| `ENCODER_CACHE_TOKENS` | `32768` | 控制 `encoder_cache_size`（缓解多模态 prefix-cache 场景调度卡死，仅 `EC_PATCH=1` 生效） |
| `ENCODER_COMPUTE_TOKENS` | `0` | 控制单步 `max_num_encoder_input_tokens`（`0` 表示沿用 `BAT`，保持 `0` 以防 profiling 显存/OOM 风险） |
| `MM_ENCODER_PARALLEL` | `1` | 启用 `1001-mm-encoder-data-parallel.patch` 视觉编码器 TP 数据并行 |
| `MM_ENCODER_TP_MODE` | `data` | 多模态编码器 TP 模式（`data` \| `weights`，仅 `MM_ENCODER_PARALLEL=1` 生效，透传 `--mm-encoder-tp-mode`） |

内置 `--enable-prompt-tokens-details`，在 API 响应中返回 `cached_tokens` / `created_cache_tokens`。

> **关于 CANN MegaMoe（`enable_fused_mc2=2`）的负收益记录**：在 Ascend 910B3（A2，`kfc` 后端，`DP2×TP4×EP8`）实测中，开启 CANN MegaMoe 需调高 `HCCL_BUFFSIZE=560`（KV 总容量少 `~473K` tokens），且 `8K/128K` 各并发解码 ITL 均比默认 `ALLGATHER` 慢 `+3.9–9.0 ms/步`（`bench_pd_mix` W1/W2 亦同步回退）。A2 上请保持默认 `enable_fused_mc2=0` 与 `MULTISTREAM_SHARED_EXPERT=1`，勿重复开启。

---

## 5. PGO、KV 外部池与静态算子缓存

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
  - 大页挂载（`KV_HUGEPAGES=auto|1|0`，默认 `auto`）：宿主机存在 `/dev/hugepages` 时自动追加 `-v /dev/hugepages:/dev/hugepages`，避免预留静态大页的机器因容器内不可见而回退 `/dev/shm` 导致 OOM；`HugePages_Free=0` 时 HYBM 会自动回退 `/dev/shm` 零回归。若宿主机仅剩少量大页（`0 < Free < KV_DRAM_GB × TP`），启动时会打印警告，可扩容大页或设 `KV_HUGEPAGES=0` 强制走 `/dev/shm`。
  - 切换权重或升级镜像版本重启前，需先清理旧 meta 容器：`docker rm -f <NAME>-mmc-meta`。
  - 验证命令：
    ```bash
    curl -s http://127.0.0.1:8100/metrics | grep '^memcache_total_capacity_bytes'
    ```
- **静态算子缓存与快照快加载（`STATIC_KERNEL=1` + `0008`）**：
  - **首次启动与常规重启**：首次冷启动对 38 张图（8 `PIECEWISE` + 15 `FULL` + 15 `dspark FULL`）执行静态算子编译，总耗时约 **35 分钟**（通过 `VLLM_ASCEND_STATIC_KERNEL_JOBS=96` + 单核 `TE_PARALLEL_COMPILER=1` + `PR_SET_CHILD_SUBREAPER` 包装抑制多卡进程风暴并保证编译期零僵尸）；产物持久化至 `$STATIC_KERNEL_CACHE_DIR`（`.run` 与 `$STATIC_KERNEL_CACHE_DIR/static_kernel_op_cache/` 单算子缓存，变更 `BAT` 或桶配置时仅增量编译 miss 算子），并在图捕获结束后自动向 `$STATIC_KERNEL_INSTALL_CACHE_DIR/sk_<fp>/` 保存预安装快照（含 CANN、卡型、模型/量化/并行度、图桶表、`NUM_GPU_BLOCKS` 等完整指纹）。
  - **后续重启秒级加载**：指纹一致时，8 个 rank 在图捕获前通过 `_aclnn_reselect_static_kernel_with_path` 约 **0.8 s** 一次性加载预安装快照，跳过 38 次逐桶 Gloo 同步与 `.run` 校验安装，`Graph capturing` 从 ~241 s 降至 **~22 s**，总起服耗时约 **5 分钟**。指纹任一项变化时自动回退增量/标准流程并生成新快照；设 `VLLM_ASCEND_STATIC_KERNEL_FAST_RELOAD=0` 可关闭快加载，`VLLM_ASCEND_STATIC_KERNEL_OP_CACHE=0` 可关闭单算子增量缓存，设 `STATIC_KERNEL=0` 可跳过静态算子编译。
  - **跨机器缓存复用**：相同卡型（910B3）、驱动与 CANN / 镜像版本间可直接复用。若目标机希望首启即达到 ~5 min 快启动，可直接同步整个 `$CACHE_DIR`（包含 `static_kernel_install_cache/`、`static_kernel_compile_outputs/`、`triton/`、`numba/`、`vllm_cache/`）；若只需跨机免重编、减小传输体积，也可仅导出 `static_kernel_cache/CANN-*.json` 与索引引用的 `.run` 文件（合计约 **34 MB**，目标机首启将自动基于它重装并生成本地快照，约 7.5 min）。注意因索引使用 `fcntl.flock` 文件锁，请复制到目标机**各自独立**的目录，不要多机并发写入同一共享目录：
    ```bash
    # 方式 A（完整同步，目标机首启即命中 fast-reload 与 Triton 缓存，~5 min 就绪）：
    # 源机：tar -cf cache.tar -C "$(dirname "$CACHE_DIR")" "$(basename "$CACHE_DIR")"
    # 目标机：mkdir -p "$(dirname "$DST_CACHE_DIR")" && tar -xf cache.tar -C "$(dirname "$DST_CACHE_DIR")"

    # 方式 B（轻量同步 ~34 MB，仅同步静态算子 .run 产物，目标机首启后自动生成 install snapshot）：
    python3 -c '
    import json, os, tarfile
    src = "/path/to/src/static_kernel_compile_outputs"
    d = json.load(open(f"{src}/static_kernel_cache/CANN-9.3.0_Ascend910B3.json"))
    with tarfile.open("sk_cache.tar.gz", "w:gz") as tf:
        tf.add(f"{src}/static_kernel_cache/CANN-9.3.0_Ascend910B3.json", arcname="static_kernel_cache/CANN-9.3.0_Ascend910B3.json")
        for v in set(d.values()):
            rel = v.replace("/workspace/static_kernel_compile_outputs/", "", 1)
            tf.add(f"{src}/{rel}", arcname=rel)
    '
    # 目标机：mkdir -p "$DST_SK_CACHE" && tar -xzf sk_cache.tar.gz -C "$DST_SK_CACHE"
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

# 4) 检查图捕获、0008 快照快加载与 KV 池（开启 KV_OFFLOAD=1 时）
grep -E 'Capturing (CUDA|dspark CUDA) graphs.*100%|static_kernel fast-reload' <server.log> | tail -n 12
curl -s http://127.0.0.1:8100/metrics | grep '^memcache_total_capacity_bytes'
```

---

## 8. 补丁清单

默认包含 **12 个 `vllm-ascend` 补丁（`series.conf` 11 个 + 可选 `1001`）+ 3 个 `vllm` 侧补丁（`vllm-1214.patch` + 可选 `vllm-ec.patch` + 可选 `vllm-ttft-cpu-opt.patch`）**：

| 补丁 | 作用 |
|---|---|
| `0001-envs-gates.patch` | 在 `envs.py` 中自带 `_v41_binary_env()` 并定义上述 6 个 gate |
| `0002-dsa-v41.patch` | `attention/dsa_v41.py`：`_sentinel`/配置缓存、`where(out=)` 原地写回、Triton 槽位映射、QLI no-candidate、槽位链复用 |
| `0004-model-opts.patch` | `engram/layer.py`（wkv TP 分片）、`indexer.py`（QLI）、`model.py`（wkv 镜像）、`token_dispatcher.py`（mask-range）、`rope_dsv4.py`（index_select） |
| `0005-packed-cache-slot-mapping-scalar.patch` | `ops/triton/packed_cache_slot_mapping.py`：int32 + 移位/掩码规避 A2 标量 64 位软除法瓶颈 |
| `0006-tp-shard-qli.patch` | `attention/dsa_v41.py` + `models/deepseek_v41/indexer.py`：TP8 下按请求分片执行 QLI V3 并 AllGather 同步 `selected` 索引 |
| `0007-breakable-piecewise-swa-replay.patch` | `decoder_replay_layers.py` + `model.py` + `aclgraph_utils.py`：兼容 `VLLM_USE_BREAKABLE_CUDAGRAPH=1` 与 `FULL_AND_PIECEWISE`，保持 SWA bounded replay 生效并在回放前同步刷新 Engram 缓冲区 |
| `0008-static-kernel-fast-reload.patch` | `compilation/static_kernel.py` + `worker/worker.py`：预安装快照指纹与 `_aclnn_reselect_static_kernel_with_path` 秒级快加载；限制 `op_compiler` 并发（`VLLM_ASCEND_STATIC_KERNEL_JOBS`）并注入 `PR_SET_CHILD_SUBREAPER` 回收孤儿 `RouteServer` 进程；按算子 SHA-256 缓存实现跨配置增量静态核编译（`VLLM_ASCEND_STATIC_KERNEL_OP_CACHE`） |
| `0009-dsa-v41-eager-single-stream-qkv.patch` | `attention/dsa_v41.py`：eager prefill 阶段旁路 `_multistream_qkv` 多流同步，降低 Host 下发开销并改善长 Prefill 期间混批 Decode 抖动 |
| `0010-v41-compact-kv-slots.patch` | `models/deepseek_v41/cache_config.py` + `ops/triton/compressor/compressor_triton.py`：Super-Slot 无损 KV 紧凑打包（`L2+L8` 合并进 1 个 Super-Slot、仅在兼容槽位做 SWA/State 别名并转置防冲突、Triton 压缩器支持非连续 `state_cache.stride(0)`），在零精度损失下将可用物理块提升 `+46.5%`（`34,184 → 50,076`）、NPU KV 总容量提升 `+35.4%`（`4.02M → 5.44M` tokens），由 `VLLM_ASCEND_V41_COMPACT_KV_SLOTS`（默认 `1`）控制 |
| `0011-v41-long-kv-int8.patch` | `cache_config.py` + `dsa_v41.py` + `pack_long_kv_int8.py` + `patch_attn_utils.py` + `utils.py` + `envs.py` + `static_kernel.py` + `csrc/attention/sparse_flash_mla`：长 KV `nope448_int8` 存储压缩（608B/head，tail 存储 16 路重复 `fp16` scale）、AscendC SMLA OPP 核内解量化（解耦 `inputBuff1`/`inputBuff2` 双缓冲、零 UB→UB `DataCopy`、全 16 行单块 `fp16` scale 向量反量化与提前 `V_MTE2` 释放）、融合 Triton 量化写缓存、C2 `common_v41_metadata` bundle 复用修复、同物理规格 SWA/State `AttentionGroup` 合并与 `0008` 快照指纹扩展；NPU KV 容量从 `5.44M → 7.37M` tokens（`7.03x @ 1M`，`num_blocks=67,793`），精度评测通过（`ppl_all -0.023%`、`ppl_long_kv +0.056%`、`ppl_deep +0.065%`，Needle `15/15`，BoolQ `20/20`，Math `10/10`），由 `VLLM_ASCEND_V41_LONG_KV_QUANT`（默认 `nope448_int8`）控制 |
| `0012-v41-batch-swa-dispatch.patch` | `packed_cache_slot_mapping.py` + `attn_utils.py` + `dspark_swa_indices.py` + `dsa_v1.py` + `dsa_v41.py`：2D 批量 SWA 槽位映射（20 target SWA 组与 2 draft SWA 组分别合并为单次 kernel launch）、持久 ACLGraph 缓冲区、Draft KV 组共享 `dspark_swa_indices` 与 `aclnnSparseFlashMlaMetadata`、Compressor state 组共享 metadata，消除 25-group Host 下发开销（对 `nope448_int8` 与 BF16 均生效） |
| `1001-mm-encoder-data-parallel.patch` | `vision.py` + `vl_model.py`：V4.1 视觉编码器 TP 数据并行（多图按 patch 数负载均衡分片编码，由 `MM_ENCODER_PARALLEL` 控制） |
| `vllm-1214.patch` | 默认启用（替代原 `vllm.patch`，由 `VLLM_1214_PATCH` 控制）：1214 官方 `_Prompt` 控制 token 边界编码、scheduler 延迟请求限频诊断日志、Ascend Triton `thinking_budget.py` `int32` 类型修复、`tokenize_prompt` 改用 `encode_batch` 释放 GIL 避免高并发长 prompt TTFT 退化 |
| `vllm-ec.patch` | 默认启用（由 `EC_PATCH` 控制）：`vllm/config/scheduler.py` 解耦 `encoder_cache_size` 与单步 compute 预算，缓解多模态 prefix-cache 场景调度卡死 |
| `vllm-ttft-cpu-opt.patch` | 默认启用（由 `VLLM_TTFT_CPU_OPT_PATCH` 控制）：`vllm/v1/engine/detokenizer.py`（`DecodeStream` 仅传 prompt 末尾 32 token，消除 128K 长上下文主线程 GIL 阻塞）、`vllm/renderers/base.py`（`validate_token_ids` 对 `array.array` 全 10 种整型 typecode `bBhHiIlLqQ` 走 C 级 min/max 快路径）、`vllm/v1/core/kv_cache_utils.py`（`array('i')` 零拷贝 `memoryview` + domain-separated SHA-256 快路径，降 `EngineCore` 请求入队哈希开销） |
| `vllm.patch` | `vllm/tokenizers/deepseek_v41_encoding.py`：控制 token 零宽空格逃逸防护（仅 `VLLM_1214_PATCH=0` 时回退使用） |

> 注：原 `0003-dsa-v1-o-proj-2d.patch` 已由上游 `#21782` 合入，在 `v0.34.0rc1` 中退役；原 `0101`（MRV2 抢占恢复修复）已由上游内置。

---

## 9. 换基座（升级新镜像）

一个基座对应一条分支（修改 `base.conf` 中的 `BASE_IMAGE`、`BASE_IMAGE_ID`、`BASE_TREE_DIR` 与 `BASE_PGO_SO_REL`，按 `AGENTS.md §2.4` 三路复演补丁，用 `PREPARE_ONLY=1` 建新树、`DRY_RUN=1` 校命令后起服验证）。

---

## 10. License

- 本仓库中的原创脚本（`start-server.sh`、`base.sh`、`kv_offload.sh`、`base.conf`、`pgo/build_scripts/`、`bench/`、`tests/` 等）、文档及原创补丁均采用 **[Apache License 2.0](LICENSE)** 授权，允许用于内部测试、生产部署、修改及在保留版权与许可声明的前提下再分发。
- 补丁中包含的上游代码上下文及 `L1` 上游 backport（如 `vllm-1214.patch`、`vllm-ec.patch` 等，来源见 [patches/MANIFEST.md](patches/MANIFEST.md)）保留上游 **vLLM** / **vLLM-Ascend** 原有的 **Apache-2.0** 版权与许可声明。
- GitHub Release（`pgo-py3.12.13-aarch64`）附带的预编译 `libpython3.12.so.1.0`（以及通过 `pgo/build_scripts/` 本地构建的同名产物）由上游 CPython 3.12.13 源码编译而来：构建脚本按本仓库 **Apache-2.0** 授权，编译产出的 CPython 二进制遵循上游 **[Python Software Foundation License Version 2 (PSF-2.0)](https://docs.python.org/3/license.html)**（允许内部测试、生产使用及在保留 CPython 许可声明的前提下再分发）。
