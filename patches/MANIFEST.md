# 补丁来源与同步账本（`MANIFEST.md`）

按生命周期三层分类维护补丁来源与 `release ↔ main` 同步状态：

- **L1 `upstream-backport`**：从上游 `main` 或社区 PR 搬回旧 release；换新官方镜像时**整批删除**。
- **L2 `upstreamable`**：我方原创、准备或已提上游 PR 的通用优化；真相源在我方 `main` PR 分支。
- **L3 `local-only`**：强绑定特定芯片（A2 910B3）或当前镜像的本地适配；换镜像时人工 rebase 审查。

## 生效补丁（`vllm-ascend:v0.34.0rc1` 基座）

| Patch | 分类 | 关联 PR/Issue | 同步状态 | 备注 |
| --- | --- | --- | --- | --- |
| `patches/0001-envs-gates.patch` | `L3 local-only` | — | `n/a` | 本地环境变量开关门禁（上游 `L1#no-new-env-vars` 禁止直接合入） |
| `patches/0002-dsa-v41.patch` | `L2 upstreamable` (部分) | `vllm-ascend#27168` (OPEN) | `drift` (低优 guard 未回写) | `_sentinel()` 缓存等已提 `#27168`；其余 A2 专属逻辑待 `v0.35` 结合 `#24482/#25588/#25663` 重评 |
| `patches/0004-model-opts.patch` | `L2 upstreamable` (部分) | `vllm-ascend#27171` (OPEN) | `synced` (`ef0179a`) | `rope_dsv4.py` 1D `index_select` 已提 `#27171` 并回写；`v0.35` 注意 `#23560/#25584` |
| `patches/0005-packed-cache-slot-mapping-scalar.patch` | `L2 upstreamable` | `vllm-ascend#27170` (OPEN) | `synced` (`ef0179a`) | `SLOTS_ARE_INT32` + `PAGE_LOG2` 位移优化；与 `0012` 叠改同一文件，升 `v0.35` 结合 `#25662` 重构 |
| `patches/0006-tp-shard-qli.patch` | `L3 local-only` | — | `n/a` | A2 TP8 切分 QLI；升 `v0.35` 结合 `#26070` 重评 |
| `patches/0007-breakable-piecewise-swa-replay.patch` | `L1/L3` (混合) | 上游 `#24914`/`#26129` | `retired-in-v0.35` (部分) | 升 `v0.35` 大幅精简或退休 |
| `patches/0008-static-kernel-fast-reload.patch` | `L2 upstreamable` (暂缓) | 计划 PR #6/#7/#9 | `pending` | 静态内核快加载；升 `v0.35` 需适配 `#23886` MRV2 hook 重构 |
| `patches/0009-dsa-v41-eager-single-stream-qkv.patch` | `L3 local-only` | — | `n/a` | A2 eager 单流 QKV |
| `patches/0010-v41-compact-kv-slots.patch` | `L2 upstreamable` (部分) | `vllm-ascend#27187` (OPEN) | `synced` (`ef0179a`) | `compressor_triton.py` 非连续 ring stride 已提 `#27187` 并回写；`cache_config.py` 待 `#23515` 落地后评估 |
| `patches/0011-v41-long-kv-int8.patch` | `L2/L3` (混合) | `vllm-ascend#27194` (OPEN), `#23515` (OPEN) | `drift` (C2 guard 低优未回写) | C2 bundle key 修复已提 `#27194`；`nope448_int8` SMLA 核待对比社区 `#23515`（G64 INT8） |
| `patches/0012-v41-batch-swa-dispatch.patch` | `L1/L2` (混合) | 上游 `#25662`/`#25588`, `#27170` | `synced` (`ef0179a`) | batched packed-cache 叠改在 `0005` 上；升 `v0.35` 随 `#25662`/`#25588` 大幅精简 |
| `patches/1001-mm-encoder-data-parallel.patch` | `L3 local-only` | — | `n/a` | 多模态 encoder 数据并行开关 |
| `vllm-1214.patch` | `L1 upstream-backport` | 上游 `vllm#68211/#68468/#74951/#66848` | `retired-in-v0.35` | 非原创 backport，升 `v0.35` 退休/精简 |
| `vllm-ec.patch` | `L1 upstream-backport` | 上游 `vllm#65534` (已合) | `retired-in-v0.35` | 非原创 backport，升 `v0.35` 直接删除 |
| `vllm-ttft-cpu-opt.patch` | `L1/L2` (混合) | `vllm#75774` (OPEN), `vllm#67153` (已合) | `synced` (`ef0179a`) | `renderers/base.py` 已提 `#75774` 并回写；`detokenizer.py` hunk 升 `v0.35` 随 `#67153` 删除 |
| `vllm.patch` | `L3 local-only` | — | `n/a` | `VLLM_1214_PATCH=0` 回退兼容补丁 |

## 已退休补丁

| Patch | 退休原因 |
| --- | --- |
| `patches/0003-dsa-v1-o-proj-2d.patch` | 上游 `vllm-ascend#21782`（`8a26fe80a`）已内置单组 `wo_a` 2D matmul 派发 |
| `patches/0101-kvpool-mrv2-resume.patch` | 上游 `vllm-ascend#19567`（`1b06b6cc6`）已内置等价修复 |
