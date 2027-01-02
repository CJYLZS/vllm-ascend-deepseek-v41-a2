# AGENTS.md — 仓库约定、约束与避坑

面向接手本仓库的人或 AI Agent。`README.md` 与 `docs/` 只记录当前支持场景的现状、实测与部署方式；本文档记录仓库内部机制、硬约束与关键避坑。

- **当前主线基座（`main`）**：
  - A2：`vllm-ascend:v0.35.0rc1`（`vllm-ascend@4ec488863` / `vllm@4cc0dd4` / CANN `9.3.0.P253` / Python `3.12.13` / Model Runner V2）。
  - A3：`vllm-ascend:0.35.0rc2-a3-openeuler`（`vllm-ascend@1a362d602` / `vllm@4cc0dd4` / CANN `9.3.0.P036` / Model Runner V2）。
- **唯一配置源**：[`base.conf`](base.conf)（A2 镜像与目录）与 [`series.conf`](series.conf)（A2 补丁序列）/ [`series.a3.conf`](series.a3.conf)（A3 补丁序列），共用 `patches/` 与 `kernels/a2_decode/`。

---

## 1. 核心约束

1. **补丁只能基于镜像内源码树构建**：不得直接 `git clone` 上游仓库打补丁，镜像内预编译产物（`.so` / `vllm-rs`）必须与基座镜像配对。
2. **改补丁或序列必须触发重建树**：A2 由 `start-server.sh` / `start-pd.sh` 按序列指纹比对 `$SRC_DIR/.patches-applied` 自动重建；A3 由 `scripts/prepare-a3-tree.sh`（或 `start-pd-a3.sh prepare`）重建。
3. **环境变量门控默认为 `0`**：所有新增性能优化均须通过环境变量门控（import 期或初始化期读取），不同硬件与拓扑共用同一套补丁树、互不干扰。
4. **文档脱敏与只写现状**：`README.md` 与 `docs/` 严禁出现内部 IP、主机名、隧道端口或私有实验目录；文档只写各场景当前现状、实测与启动方式，不堆历史过程或冗长消融。
5. **性能判据**：Decode 性能对比以同口径 `bench/bench.py` / `bench/bench_pd.py` 的 **每步 `ITL_step`（ms）** 中位数为准，避免用受 `A_spec` 波动影响的单次吞吐作为唯一依据。

---

## 2. 仓库结构

| 路径 | 说明 |
|---|---|
| `base.conf` | A2 基座镜像、目录与 PGO 配置（由 `launcher/core/base_config.py` 解析） |
| `series.conf` / `series.a3.conf` | A2（910B3/910B4）与 A3（910C）补丁序列 |
| `patches/` / `patches/MANIFEST.md` | 补丁文件与来源/状态账本 |
| `kernels/a2_decode/` | AscendC Decode 内核源码（`dav-2201`，20-AIC / 40-AIV；仓内不存 `.so`） |
| `launcher/` | 纯 Python 3.7+ 标准库统一启动器（`core/` 通用引擎、`profiles/` 模型适配与预设、`pd_cli.py` / `a3_pd.py` / `server.py` / `prepare.py` / `preflight.py` / `smoke.py`） |
| `start-server.sh` | A2 单机 TP8/EP8 入口（薄包装 → `python3 -m launcher server`） |
| `start-pd.sh` / `pd/cluster.env.example` | A2 通用 `nPmD` PD 分离入口（薄包装 → `python3 -m launcher pd`） |
| `start-pd-a3.sh` / `pd/cluster.a3.env.example` | A3 多拓扑 PD 分离入口（`dp2_tp8_ep16` / `2x_tp8_ep8` / `single_node_1p1d`，薄包装 → `python3 -m launcher a3`） |
| `scripts/prepare-a3-tree.sh` | A3 补丁树构建入口（薄包装 → `python3 -m launcher prepare a3`） |
| `tests/ut/launcher/` | `launcher/` 纯离线回归单测（含 Python 3.7 AST 门禁） |
| `bench/` | 同口径单机（`bench.py`）与 PD（`bench_pd.py`）压测脚本 |
| `docs/` | 分场景实测与部署文档（`a2-tp8.md`、`a2-pd-2p2d.md`、`a3-pd-1p1d-ep16.md`、`a3-pd-1p2d-ep8.md`） |

### 升级基座镜像的标准流程（三路复演）

不要用 `git apply --check` 估工量，使用三路复演定位真实冲突：

```bash
git init -q -b main . && cp -a <旧基座目标文件> . && git commit -m base_old && git tag base_old
<应用现有补丁> && git commit -m ours && git tag ours
git checkout base_old && cp -a <新基座同名文件> . && git commit -m base_new && git tag base_new
git checkout -b replay ours && git rebase base_new
```

---

## 3. 关键避坑与已否决方向

### 通用 / A2
- **`HCCL_OP_EXPANSION_MODE=AIV`**：A2 与 A3 均需开启（与 `HCCL_DETERMINISTIC=true` 互斥）。
- **已否决开关（勿再开）**：`enable_flashcomm1=true`、`VLLM_ASCEND_V41_QLI_NO_CANDIDATE=0`、`SPEC_TOKENS=10`、A2 下 `enable_fused_mc2=2`、`w8a8_nz` 的 `DSV41_OPT_W8NZ_SGU_MAX_M>0`（与 shared-expert 辅流抢占 AIC）。
- **KV 池升级**：切换镜像或权重前需清理旧 `<NAME>-mmc-meta` 容器，防止旧元数据静默串用。
- **查真实源码提交**：`vllm_ascend/_version.py` 为构建期固化，查版本用 `git -C $SRC_DIR/vllm-ascend log --oneline -1`。

### Ascend A3（910C + CANN `9.3.0.P036` / `v0.35.0rc2`）
- **D 节点必须禁用 MegaMoe**：`enable_fused_mc2=0`、`enable_shared_expert_dp=false`、`multistream_dsv4_dsa_overlap=false`（`enable_fused_mc2=2/3` 在 W4A8 下会触发非确定性乱码）。
- **D 节点关闭 Engram 跨流重叠**：`multistream_engram_overlap=false`（避免 Layer 0 MoE 与 Engram AllGather 跨流死锁）。
- **Static Kernel 路径与缓存**：`enable_static_kernel: true` 位于 `--additional-config.ascend_compilation_config`，须 `unset VLLM_DISABLE_COMPILE_CACHE`；`2x_tp8_ep8` 双实例必须隔离各自的 `static_kernel_work` 目录。
- **`0023` 与 `0027` 配套**：启用 `0023` 时保持 `VLLM_ASCEND_V41_TRITON_ROPE_SCATTER=0`；`TP8+EP8 (DP=1)` 激活 `ep20_mid` 需同时开启 `DSV41_OPT_EP8_FORCE_ALLGATHER=1`（`0027`）与 `DSV41_OPT_EP8_MOE=1`。
