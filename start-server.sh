#!/usr/bin/env bash
# =============================================================================
# start-server.sh —— 起 DeepSeek-V4.1-Flash（基座见 base.conf，本分支 = v0.35.0rc1）
# A3（910C）请使用 start-pd-a3.sh（见 docs/a3-pd-1p1d-ep16.md / docs/a3-pd-1p2d-ep8.md）部署。
#
# 单机 8 卡（Ascend 910B3 / A2）已验证配置。参数取自一次真实在跑的服务
# （docker inspect 逐项核对），不是从文档抄的。
#
#   MODEL=... bash start-server.sh                     # 镜像取 base.conf 的 BASE_IMAGE
#   IMAGE=... MODEL=... bash start-server.sh           # 覆盖基座镜像（自己负责重建树）
#   MODEL=... DRY_RUN=1 bash start-server.sh           # 只打印 docker 命令
#   MODEL=... WAIT=1 bash start-server.sh              # 前台等到 READY 并自检
#   MODEL=... FORCE=1 bash start-server.sh             # 先停旧容器
#   BAT=8192 bash start-server.sh                      # 任何值都可用同名 env 覆盖
#   KV_OFFLOAD=1 bash start-server.sh                  # 挂 KV 外部池（默认 2GB/卡）
#
# ★ 镜像名 / python 版本 / 树目录 / PGO 落点全部来自 base.conf + base.sh，本文件
#   **不再写死任何一个**。换基座 = 开新分支 + 改 base.conf，见 base.conf 头注释。
#
# 必填：MODEL（权重目录）。IMAGE 缺省取 base.conf 的 BASE_IMAGE。
# 停服务：docker stop "$NAME"    健康：curl -s -o /dev/null -w '%{http_code}\n' \
#                                      http://127.0.0.1:8000/health
# =============================================================================
set -euo pipefail

DEVICE="${DEVICE:-a2}"
case "${DEVICE,,}" in
  a2|910b|910b3|910b4|910b4-1) ;;
  a3|910c|9362)
    echo "FATAL: start-server.sh 仅面向单机 8 卡 A2（910B3）；A3（910C）请使用 start-pd-a3.sh（见 docs/a3-pd-1p1d-ep16.md / docs/a3-pd-1p2d-ep8.md）部署。" >&2
    exit 2 ;;
  *) echo "FATAL: DEVICE=$DEVICE（应为 a2；A3 请使用 start-pd-a3.sh）" >&2; exit 2 ;;
esac

HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"

# ---- 基座身份（唯一来源 base.conf）-----------------------------------------
# base.sh 只做"能算出就赋值"，缺 base.conf 时全部留空，下面的 ${IMAGE:?} 会兜住。
source "$HERE/base.sh"

# ---- 必填项 --------------------------------------------------------------
: "${IMAGE:=${BASE_IMAGE:-}}"
: "${IMAGE:?请用 IMAGE=<镜像> 指定（本分支 base.conf 的 BASE_IMAGE 未设置）}"
: "${MODEL:?请用 MODEL=<权重目录> 指定模型，目录下必须有 config.json}"
[[ -f "$MODEL/config.json" ]] || { echo "FATAL: $MODEL/config.json 不存在" >&2; exit 1; }

# base.conf 记的镜像 Id 与实际取到的不一致 ⇒ 同 tag 被重推过，或换错了镜像。
# 不致命（树的重建判据用的是实测 Id），但必须吵一声：文档里所有实测都挂在这个 Id 上。
if [ -n "${BASE_IMAGE_ID:-}" ] && [ "$IMAGE" = "${BASE_IMAGE:-}" ]; then
  _want_id=$(docker image inspect "$IMAGE" --format '{{.Id}}' 2>/dev/null || true)
  if [ -n "$_want_id" ] && [ "$_want_id" != "$BASE_IMAGE_ID" ]; then
    echo "[start] 警告：$IMAGE 的实际 Id 与 base.conf 记录的不一致" >&2
    echo "[start]       base.conf : $BASE_IMAGE_ID" >&2
    echo "[start]       实际镜像 : $_want_id" >&2
    echo "[start]       同 tag 被重推过？本分支的实测数据只对 base.conf 记的那个 Id 成立。" >&2
  fi
  unset _want_id
fi

# ---- 可调项（默认 = 已验证值）--------------------------------------------
PORT="${PORT:-8000}"
NAME="${NAME:-dsv41}"
SERVED_NAME="${SERVED_NAME:-DeepSeek-V4.1-Flash}"
TP="${TP:-8}"
MAXLEN="${MAXLEN:-1048576}"
BAT="${BAT:-4096}"
MAX_SEQS="${MAX_SEQS:-32}"
GPU_UTIL="${GPU_UTIL:-0.94}"
RENDERER_NUM_WORKERS="${RENDERER_NUM_WORKERS:-8}"
BLOCK="${BLOCK:-128}"
SPEC_TOKENS="${SPEC_TOKENS:-5}"
# ---- Optional 1214/EC/multimodal feature switches (for A/B troubleshooting) --
# 默认全开；任一功能出问题可单独关掉并重建树（start-server 会按指纹自动重建）。
VLLM_1214_PATCH="${VLLM_1214_PATCH:-0}"       # 已退休：v0.35 原生 sentinel tokenizer + renderer 已覆盖；保留变量仅为兼容（传 1 也不再应用）
EC_PATCH="${EC_PATCH:-0}"                     # 已退休：v0.35 原生 --encoder-cache-size 覆盖；保留变量仅为兼容（传 1 也不再应用补丁）
VLLM_TTFT_CPU_OPT_PATCH="${VLLM_TTFT_CPU_OPT_PATCH:-1}" # 1: 应用 vllm-ttft-cpu-opt.patch（DecodeStream 窗口 / validate_token_ids / block hash 快路径）; 0: 不应用
MM_ENCODER_PARALLEL="${MM_ENCODER_PARALLEL:-1}" # 1: 应用 1001 mm-encoder 数据并行补丁; 0: 不应用
MM_ENCODER_TP_MODE="${MM_ENCODER_TP_MODE:-data}" # data | weights（仅 MM_ENCODER_PARALLEL=1 时生效）
ENCODER_CACHE_TOKENS="${ENCODER_CACHE_TOKENS:-32768}"
ENCODER_COMPUTE_TOKENS="${ENCODER_COMPUTE_TOKENS:-0}"
for _v in VLLM_1214_PATCH EC_PATCH MM_ENCODER_PARALLEL VLLM_TTFT_CPU_OPT_PATCH; do
  case "${!_v}" in 0|1) ;; *) echo "FATAL: $_v=${!_v}（应为 0/1）" >&2; exit 2 ;; esac
done
case "$MM_ENCODER_TP_MODE" in data|weights) ;; *) echo "FATAL: MM_ENCODER_TP_MODE=$MM_ENCODER_TP_MODE（应为 data/weights）" >&2; exit 2 ;; esac
for _v in ENCODER_CACHE_TOKENS ENCODER_COMPUTE_TOKENS; do
  [[ "${!_v}" =~ ^[0-9]+$ ]] || { echo "FATAL: $_v=${!_v}（应为非负整数）" >&2; exit 2; }
done
unset _v
# shared expert 多流：1=开（默认，实测每步 −1.3~−4.6%），0=关。见下方 ADDL_JSON 注释。
MULTISTREAM_SHARED_EXPERT="${MULTISTREAM_SHARED_EXPERT:-1}"
case "$MULTISTREAM_SHARED_EXPERT" in
  1|true|True)   MULTISTREAM_SHARED_EXPERT=true ;;
  0|false|False) MULTISTREAM_SHARED_EXPERT=false ;;
  *) echo "FATAL: MULTISTREAM_SHARED_EXPERT=$MULTISTREAM_SHARED_EXPERT（应为 0/1）" >&2; exit 2 ;;
esac
# 静态算子编译：1=开（默认，8K/128K decode ITL 再降 3.2~8.6%），0=关。
# ★ enable_static_kernel=true 在 torch_npu 中会默认连带打开 enable_super_kernel=true，
#   而 SuperKernel 对每个 60 层 FULL decode 图需 ~8 min 且不跨重启缓存；故默认显式关闭 SUPER_KERNEL=0。
# ---- Optional PD disaggregation role (opt-in; default none = standalone) ---
# PD_ROLE=none | prefill | decode
PD_ROLE="${PD_ROLE:-none}"
case "$PD_ROLE" in
  none|prefill|decode) ;;
  *) echo "FATAL: PD_ROLE=$PD_ROLE（应为 none/prefill/decode）" >&2; exit 2 ;;
esac
if [ "$PD_ROLE" != "none" ]; then
  if [ "$PD_ROLE" = "prefill" ]; then
    STATIC_KERNEL="${STATIC_KERNEL:-0}"
  fi
fi
STATIC_KERNEL="${STATIC_KERNEL:-1}"
case "$STATIC_KERNEL" in
  1|true|True)   STATIC_KERNEL=true ;;
  0|false|False) STATIC_KERNEL=false ;;
  *) echo "FATAL: STATIC_KERNEL=$STATIC_KERNEL（应为 0/1）" >&2; exit 2 ;;
esac
SUPER_KERNEL="${SUPER_KERNEL:-0}"
case "$SUPER_KERNEL" in
  1|true|True)   SUPER_KERNEL=true ;;
  0|false|False) SUPER_KERNEL=false ;;
  *) echo "FATAL: SUPER_KERNEL=$SUPER_KERNEL（应为 0/1）" >&2; exit 2 ;;
esac
# 打补丁后的源码树放这里。★ 按分支分家（base.conf 的 BASE_TREE_DIR），
# 这样 rc2 基座的 tree/ 与本分支的 tree-v0300/ 能**并存**，A/B 随时切；
# 若两分支共用 tree/，切分支就原地重建、把另一份基座的树覆盖掉（旧树不可复现）。
SRC_DIR="${SRC_DIR:-${BASE_TREE:-$HERE/tree}}"
# PGO 版 libpython（见 README §5）。路径来自 base.conf 的 BASE_PGO_SO_REL；
# 落点由 base_pgo_dest 探测镜像决定，不再写死 python 版本号。
PGO_SO_EXPLICIT=0
[ -z "${PGO_SO:-}" ] || PGO_SO_EXPLICIT=1
PGO_SO="${PGO_SO:-}"
[ -n "$PGO_SO" ] || [ -z "${BASE_PGO_SO_REL:-}" ] || PGO_SO="$HERE/$BASE_PGO_SO_REL"
[ -z "$PGO_SO" ] || PGO_SO="$(readlink -m "$PGO_SO")"
if [ "${PGO:-1}" = "0" ]; then
  PGO_SO=""
fi
if [ -z "${LOG_DIR:-}" ]; then
  if [ -n "${RUNTIME_ROOT:-}" ]; then
    LOG_DIR="$(readlink -m "$RUNTIME_ROOT")/$(hostname -s)/$NAME"
  else
    LOG_DIR="$HERE/runtime/$(hostname -s)/$NAME"
  fi
fi
CACHE_DIR="${CACHE_DIR:-$LOG_DIR/cache}"
PYCACHE_DIR="${PYCACHE_DIR:-$LOG_DIR/run/pycache}"
TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$CACHE_DIR/triton}"
NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-$CACHE_DIR/numba}"
STATIC_KERNEL_CACHE_DIR="${STATIC_KERNEL_CACHE_DIR:-$CACHE_DIR/static_kernel_compile_outputs}"
STATIC_KERNEL_INSTALL_CACHE_DIR="${STATIC_KERNEL_INSTALL_CACHE_DIR:-$CACHE_DIR/static_kernel_install_cache}"
# Super-Slot 无损 KV 紧凑打包（0010，默认开）与长 KV int8 量化（0011，默认 nope448_int8）。
VLLM_ASCEND_V41_COMPACT_KV_SLOTS="${VLLM_ASCEND_V41_COMPACT_KV_SLOTS:-1}"
_has_0011=0
grep -q '^0011-' "$HERE/series.conf" 2>/dev/null && _has_0011=1
_default_kv_quant="none"
[ "$_has_0011" = "1" ] && _default_kv_quant="nope448_int8"
VLLM_ASCEND_V41_LONG_KV_QUANT="${VLLM_ASCEND_V41_LONG_KV_QUANT:-$_default_kv_quant}"
case "${VLLM_ASCEND_V41_LONG_KV_QUANT,,}" in
  ""|0|false|off|none|bf16) VLLM_ASCEND_V41_LONG_KV_QUANT="none" ;;
  nope448_int8) VLLM_ASCEND_V41_LONG_KV_QUANT="nope448_int8" ;;
  *) echo "FATAL: VLLM_ASCEND_V41_LONG_KV_QUANT=$VLLM_ASCEND_V41_LONG_KV_QUANT（应为 nope448_int8 或 off/none）" >&2; exit 2 ;;
esac
if [ "$_has_0011" = "0" ] && [ "$VLLM_ASCEND_V41_LONG_KV_QUANT" != "none" ]; then
  echo "[start] 注意：series.conf 未启用 0011，VLLM_ASCEND_V41_LONG_KV_QUANT=$VLLM_ASCEND_V41_LONG_KV_QUANT 强制回退 none（跳过 OPP 构建）" >&2
  VLLM_ASCEND_V41_LONG_KV_QUANT="none"
fi
CUSTOM_OPP_DIR="${CUSTOM_OPP_DIR:-$SRC_DIR/custom_opp_smla_kv8}"
# G64 INT8 long KV（0013 上游 #23515 + 0014 Mooncake 适配，默认开）：
# --kv-cache-dtype int8_swa_bf16；series 未启用 0013 时自动回退 0（树里无该代码，传参必炸）。
INT8_LONG_KV="${INT8_LONG_KV:-1}"
case "$INT8_LONG_KV" in
  0|1) ;;
  *) echo "FATAL: INT8_LONG_KV=$INT8_LONG_KV（应为 0/1）" >&2; exit 2 ;;
esac
if ! grep -q '^0013-' "$HERE/series.conf" 2>/dev/null; then
  if [ "$INT8_LONG_KV" = "1" ]; then
    echo "[start] 注意：series.conf 未启用 0013，INT8_LONG_KV 强制回退 0（不传 --kv-cache-dtype）" >&2
  fi
  INT8_LONG_KV="0"
fi
CUSTOM_OPP_INT8_DIR="${CUSTOM_OPP_INT8_DIR:-$SRC_DIR/custom_opp_int8kv}"
BINDING_FINGERPRINT_FILE="${BINDING_FINGERPRINT_FILE:-$SRC_DIR/.binding-fingerprint}"
# Round-2..8 A2 AscendC decode 内核（0017：mhc_a2 / ep20_mid / qb8 / w8a8_nz / DQ 复用，默认开）：
# 源码在 kernels/a2_decode/（仓内只留源码、无 .so），.so 按源码 sha256 缓存进
# $SRC_DIR/a2_decode_kernels/ 并以 :ro 挂载到 /workspace/a2_decode_kernels
# （同 custom_opp_int8kv 的指纹缓存模式）。关（A2_ASCENDC_KERNELS=0）时不挂载、
# 不传 DSV41_OPT_*，三钩子全部走原生算子回退。
A2_ASCENDC_KERNELS="${A2_ASCENDC_KERNELS:-1}"
case "$A2_ASCENDC_KERNELS" in
  0|1) ;;
  *) echo "FATAL: A2_ASCENDC_KERNELS=$A2_ASCENDC_KERNELS（应为 0/1）" >&2; exit 2 ;;
esac
A2_DECODE_KERNELS_DIR="${A2_DECODE_KERNELS_DIR:-$SRC_DIR/a2_decode_kernels}"
# 默认在 nope448_int8 + 0010 紧凑打包（默认模式）下固定 67793 块，消除动态 profiling ±1–2 block 抖动
# 导致的 static_kernel 快照未命中；传 NUM_GPU_BLOCKS_OVERRIDE=0 或 auto 可回退动态 profiling。
if [ "${NUM_GPU_BLOCKS_OVERRIDE+set}" != "set" ]; then
  if [ "$INT8_LONG_KV" = "1" ]; then
    # #23515 G64 INT8（256 KiB/块，512K 实测 profiling 69415 块、SK=0 余 1.45 GiB）；
    # 固定 68000 块（留 ~1.5 GiB SK=1 HBM 缓冲、容量 6.42M tokens / 12.25x），消除 ±1 块抖动导致 0008 快照未命中。
    NUM_GPU_BLOCKS_OVERRIDE="68000"
  elif [ "$VLLM_ASCEND_V41_LONG_KV_QUANT" = "nope448_int8" ] && [ "$VLLM_ASCEND_V41_COMPACT_KV_SLOTS" = "1" ]; then
    NUM_GPU_BLOCKS_OVERRIDE="67793"
  else
    NUM_GPU_BLOCKS_OVERRIDE=""
  fi
fi
case "${NUM_GPU_BLOCKS_OVERRIDE,,}" in
  ""|0|auto|off|none) NUM_GPU_BLOCKS_OVERRIDE="" ;;
  *) [[ "$NUM_GPU_BLOCKS_OVERRIDE" =~ ^[1-9][0-9]*$ ]] || { echo "FATAL: NUM_GPU_BLOCKS_OVERRIDE=$NUM_GPU_BLOCKS_OVERRIDE（应为正整数或 0/auto）" >&2; exit 2; } ;;
esac
IMAGE="$IMAGE"; export IMAGE MODEL

# ---- KV 外部池（可选；KV_OFFLOAD=1 才启用）--------------------------------
# 实现不在本文件，在 kv_offload.sh —— 与工作区根目录 start-server.sh 共用同一份，
# 免得像 GPU_UTIL 那回一样两处各写一遍再漂移。变量默认值也都在那里。
# 关掉时脚本行为与从前逐字一致：不建容器、不写 conf、不加任何 vllm 参数。
KV_CONF_DIR="${KV_CONF_DIR:-$LOG_DIR/kv}"   # 实例级 conf 目录，交给 kv_offload.sh
source "$HERE/kv_offload.sh"

# ACLGraph 模式与桶表（默认 FULL_AND_PIECEWISE + 7 桶 prefill + 15 桶 decode，配合 0007 + Breakable ACLGraph + STATIC_KERNEL=1）：
# - prefill 桶 [16..256] 覆盖单块残差 prefill（含 res=128 的 256-token 批），超桶或长 prefill 自动回退 eager + SWA bounded replay；
# - decode 按并发请求数捕获 15 桶（对齐上游 vLLM decode_cudagraph_capture_grid(32)，对应 15 个 FULL 图与 15 个 DSpark 6N 草稿图）；
# - 如需回退纯 decode 捕获并多留 ~135K KV tokens，可设 CUDAGRAPH_MODE=FULL_DECODE_ONLY。
CUDAGRAPH_MODE="${CUDAGRAPH_MODE:-FULL_AND_PIECEWISE}"
PREFILL_CUDAGRAPH_SIZES="${PREFILL_CUDAGRAPH_SIZES:-16,32,64,128,144,192,256,512}"
DECODE_CUDAGRAPH_REQ_SIZES="${DECODE_CUDAGRAPH_REQ_SIZES:-1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,20,24,28,32}"
# decode 兼容桶表（仅 CUDAGRAPH_MODE=FULL_DECODE_ONLY 等非 PIECEWISE 模式使用）：上游 27 桶 + 补 7 个 6N。
CUDAGRAPH_SIZES="${CUDAGRAPH_SIZES:-1,2,4,8,16,24,30,32,40,48,54,56,64,72,78,80,88,96,102,104,112,120,126,128,136,144,150,152,160,168,174,176,184,192}"

# 6 个 VLLM_ASCEND_* 开关（均在 import 期读取）+ HCCL AIV + VLLM_USE_BREAKABLE_CUDAGRAPH=1（vLLM 上游运行时分段图开关，与 0007/FULL_AND_PIECEWISE 配套）。
PASSTHRU_ENVS_STR="${PASSTHRU_ENVS_STR:-\
-e VLLM_ASCEND_V41_TRITON_SLOT_MAPPING=1 \
-e VLLM_ASCEND_ROPE_INDEX_SELECT=1 \
-e VLLM_ASCEND_V41_MOE_MASK_RANGE=1 \
-e VLLM_ASCEND_V41_QLI_NO_CANDIDATE=1 \
-e VLLM_ASCEND_V41_ENGRAM_WKV_TP=1 \
-e VLLM_ASCEND_V41_TP_SHARD_QLI=${VLLM_ASCEND_V41_TP_SHARD_QLI:-1} \
-e HCCL_OP_EXPANSION_MODE=AIV \
-e VLLM_USE_BREAKABLE_CUDAGRAPH=1}"

# 最后一行的 HCCL_OP_EXPANSION_MODE=AIV 不是 VLLM_ASCEND_* gate，不受下面那道
# "gate 必须在 envs.py 里有定义"的校验管（那道校验只抓 VLLM_ASCEND_..=1）。
# 它改的是 HCCL 集合通信的展开/执行位置（HOST → Vector Core），实测把通信从
# 10.394 降到 6.002 ms/步、每步 57.19 → 51.04 ms（−10.8%），零代码改动。
#   ⚠ 与 HCCL_DETERMINISTIC=true 冲突（确定性优先会压掉 AIV），当前非确定性。
#   ⚠ A2 官方文档说 AIV「不支持多通信域并行」，但本机实测 3 个 8-rank 域下
#     全局开启起得来、跑得对、有收益 ⇒ 不需要按域设。
#   ⚠ 回退：把这一行删掉即可。生效自证 = plog 里
#     `[HCCL_ENV] ... aivMode is [1]`（8/8 rank）。
#   ⚠ 会让 KV 容量少约 12k token（3.64M → 3.63M），仍 3.46x 并发，不影响可用。
# 全档实测（8K→512 六档、8K→1K 四档）见 README「实测数据」，那两张表就是带着这
# 一行测出来的 —— 删掉它就不再是 README 里那组数。

for t in docker tar; do
  command -v "$t" >/dev/null 2>&1 || { echo "FATAL: 缺命令 $t" >&2; exit 1; }
done
docker image inspect "$IMAGE" >/dev/null 2>&1 || { echo "FATAL: 本机没有镜像 $IMAGE（先 docker pull / docker load）" >&2; exit 1; }

mkdir -p "$LOG_DIR/logs/ascend_plog" "$LOG_DIR/logs/ascend_npulog" \
         "$LOG_DIR/run" "$PYCACHE_DIR" \
         "$CACHE_DIR/vllm_cache" "$CACHE_DIR/kernel_meta" \
         "$TRITON_CACHE_DIR" "$NUMBA_CACHE_DIR" \
         "$STATIC_KERNEL_CACHE_DIR" "$STATIC_KERNEL_INSTALL_CACHE_DIR"
LOG="$LOG_DIR/logs/server-$(date '+%Y%m%d-%H%M%S').log"

# ---- 已有一个吃 8 卡的容器就别重复起 -------------------------------------
# 只查 $NAME 是不够的：本机可能还跑着**另一个名字**的 8 卡容器（实测：工作区
# 那边是 dsv41-rc2，本脚本默认 NAME=dsv41）。那样 FORCE=1 停不掉它，于是两个
# 容器同时抢 8 张卡和 8000 端口 —— 起服会以各种奇怪方式失败（HBM 不够 /
# 端口占用 / HCCL 初始化超时），而且要好几分钟才发现。
#
# PREPARE_ONLY=1：只建/校验源码树，**不碰卡、不碰端口、不启容器**。
#   用途：换基座 / 改 series.conf 之后，先把新树建好并与旧树并存（A/B 随时切），
#   而不影响正在跑的服务。这条路上"有没有别的容器占着卡""端口占没占"
#   全都不相关 —— 以前只能靠 DRY_RUN=1 顺带跳过，但 DRY_RUN 也不写盘，
#   于是"建树"这件事根本没有一个正规入口。
PREPARE_ONLY="${PREPARE_ONLY:-0}"
case "$PREPARE_ONLY" in
  0|1) ;;
  *) echo "FATAL: PREPARE_ONLY=$PREPARE_ONLY（应为 0/1）" >&2; exit 2 ;;
esac
if [ "$PREPARE_ONLY" = "1" ]; then
  echo "[start] PREPARE_ONLY=1：只准备源码树 -> $SRC_DIR（不启容器、不动卡）"
else
# ALLOW_FOREIGN：本机常驻、与本服务无争用的容器白名单（空格分隔）。
#   deepseek-v4 是 2026-08 起的陈旧容器，只占着设备节点、不做推理（AGENTS.md
#   记为"与本工作区无关，别去动"），所以默认放行。真要连它一起管就置空。
ALLOW_FOREIGN="${ALLOW_FOREIGN-deepseek-v4}"
if [ -n "$(docker ps -q -f "name=^${NAME}$" 2>/dev/null || true)" ]; then
  if [ "${FORCE:-0}" = "1" ]; then
    echo "[start] FORCE=1 -> docker stop -t 30 $NAME"; docker stop -t 30 "$NAME" >/dev/null
  else
    echo "[start] 容器 $NAME 已在运行；要重启：FORCE=1 bash $0" >&2; exit 1
  fi
fi

# 本机上除了 $NAME 和白名单，还有没有别的容器占着 davinci 设备？
foreign_host=""
for c in $(docker ps --format '{{.Names}}' 2>/dev/null); do
  [ "$c" = "$NAME" ] && continue
  case " $ALLOW_FOREIGN " in *" $c "*) continue ;; esac
  if docker inspect -f '{{json .HostConfig.Devices}}' "$c" 2>/dev/null | grep -q '/dev/davinci0'; then
    foreign_host="$foreign_host $c"
  fi
done
if [ -n "$foreign_host" ]; then
  echo "FATAL: 本机还有别的容器占着 8 张卡:$foreign_host" >&2
  echo "       FORCE=1 只会停 $NAME，停不掉它们。同机只能有一个吃 8 卡的容器。" >&2
  echo "       先停掉：docker stop$foreign_host" >&2
  echo "       若其中某个确实与本服务无争用，加白名单：" >&2
  echo "         ALLOW_FOREIGN=\"\$ALLOW_FOREIGN <名字>\" bash $0" >&2
  echo "       只想建树、不动服务：PREPARE_ONLY=1 bash $0" >&2
  exit 2
fi
# 端口：走到这里说明 $NAME 不在跑，那么 $PORT 上如果有人在听就是外来的
if ss -ltn 2>/dev/null | grep -q ":${PORT} "; then
  echo "FATAL: 端口 ${PORT} 已被占用（且 $NAME 未在运行）" >&2
  echo "       查：ss -ltnp | grep :${PORT}" >&2
  echo "       换端口：PORT=8001 bash $0" >&2
  echo "       只想建树、不动服务：PREPARE_ONLY=1 bash $0" >&2
  exit 2
fi
fi   # PREPARE_ONLY

# ---- 源码树：首次从镜像里取出 stock 树，再打两个补丁 ----------------------
# 为什么要这一步：v25 的改动全在 Python 侧，但运行必需的 .so（C 扩展、CANN 算子、
# rust parser）在镜像里、且被 .gitignore 排除 ⇒ 打补丁的树必须**基于镜像自带的树**
# 才配对。从镜像里 tar 出来（排除编译中间产物）再 apply，大小约 0.6 GB。
# 序列指纹 = 基础镜像身份 + series.conf + 每个 patch 的内容哈希。
#
# ★ 镜像身份必须进指纹。镜像自带的树是"补丁的基版"，换镜像却不重建树 =
#   拿 0.30.0rc2 的代码去跑 0.31.0rc1（静默跑旧码）。旧实现只哈希 series.conf
#   与补丁，换 IMAGE 后指纹不变 ⇒ 静默复用旧树。
# 旧实现还只看 .patches-applied **文件是否存在**，改了补丁却不重建树 ⇒ 静默用旧树。
# 真实事故：v2 把补丁从 1788 行裁到 796 行，tree/ 里仍是 v1 的改动（941 行），
# 脚本照用不误。
image_identity() {
  docker image inspect "$IMAGE" --format '{{.Id}}' 2>/dev/null || echo "UNKNOWN-IMAGE"
}

series_list() {
  sed -e 's/#.*//' -e 's/[[:space:]]*$//' -e '/^$/d' "$HERE/series.conf"
  if [ "$MM_ENCODER_PARALLEL" = "1" ]; then
    printf '%s\n' "1001-mm-encoder-data-parallel.patch"
  fi
}

series_fingerprint() {
  local list
  list=$(series_list)
  {
    printf 'image=%s\n' "$(image_identity)"
    printf 'features=vllm_1214:%s,ec:%s,mm_parallel:%s,ttft_cpu_opt:%s\n' \
      "$VLLM_1214_PATCH" "$EC_PATCH" "$MM_ENCODER_PARALLEL" "$VLLM_TTFT_CPU_OPT_PATCH"
    printf '%s\n' "$list"
    local f
    for f in $list; do
      if [ -f "$HERE/patches/$f" ]; then
        (cd "$HERE" && md5sum "patches/$f")
      else
        echo "MISSING $f"
      fi
    done
    # vllm-1214.patch 已退休，恒走 vllm.patch
    (cd "$HERE" && md5sum "vllm.patch" 2>/dev/null)
    if [ "$VLLM_TTFT_CPU_OPT_PATCH" = "1" ]; then
      (cd "$HERE" && md5sum "vllm-ttft-cpu-opt.patch" 2>/dev/null)
    fi
  } | md5sum | cut -d' ' -f1
}

# 树的**实际**状态指纹：两棵树都是 git 仓库，让 git 算内容哈希。
# 比逐文件 md5 更准（能区分 改/新增/删除）也更省（0.35 s vs 3.8 s / 17.8k 文件）。
# 镜像里的树是 pristine（status 为空），所以打补丁后 status 恰好等于"补丁触及
# 的文件集"；任何**额外**的条目都说明树被手改过或带了残留。
# 真实事故：tree 里有 tests/ut/attention/test_dsa_v41_metadata_reuse.py，
# 镜像没有、任何补丁都不带，却静静躺在树里（?? 行）两个月没人发现。
tree_state_fingerprint() {
  local d
  for d in "$SRC_DIR/vllm-ascend" "$SRC_DIR/vllm"; do
    printf '== %s\n' "${d/#$SRC_DIR/}"      # 只留相对名，SRC_DIR 变了不算树变了
    if [ -e "$d/.git" ]; then
      git -C "$d" status --porcelain 2>/dev/null || echo "GIT-ERROR"
      # ⚠ 必须连**内容**一起哈希，不能只看 status：status 只说"哪个文件被改了"，
      #   不说"改成了什么"。补丁本来就改了那 9 个文件，再改一次它们的内容，
      #   status 一个字都不变（实测：改 dsa_v41.py 后 status 指纹仍为 90f94c51）。
      git -C "$d" diff 2>/dev/null || echo "GIT-DIFF-ERROR"
    else
      echo "NO-GIT"
    fi
  done | md5sum | cut -d' ' -f1
}

WANT_FP=$(series_fingerprint)
# 注意：脚本是 set -euo pipefail。`cat missing | head` 在 pipefail 下返回非 0
# 会让赋值失败并静默退出，所以用 `|| true` 兜住"标记文件不存在"这个正常情况。
HAVE_FP=$(sed -n '1p' "$SRC_DIR/.patches-applied" 2>/dev/null || true)
HAVE_STATE=$(sed -n '2p' "$SRC_DIR/.patches-applied" 2>/dev/null || true)

# 要么补丁/镜像变了（指纹不同），要么树的内容与"刚建好时"不一致（被手改/有残留）。
need_prepare=0
prepare_why=""
if [ "$WANT_FP" != "$HAVE_FP" ]; then
  need_prepare=1; prepare_why="补丁序列或基础镜像变了（期望 ${WANT_FP:0:12}，树上是 ${HAVE_FP:0:12}）"
elif [ -z "$HAVE_STATE" ]; then
  need_prepare=1; prepare_why="树里没有状态指纹（旧版本建的树，无法确认内容）"
else
  actual_state=$(tree_state_fingerprint)
  if [ "$actual_state" != "$HAVE_STATE" ]; then
    need_prepare=1
    prepare_why="树的内容与刚建好时不一致（被改过，或混进了不该有的文件）"
  fi
fi

if [ "${SKIP_PREPARE:-0}" = "1" ] && [ "$need_prepare" = "1" ]; then
  echo "[start] SKIP_PREPARE=1：跳过重建，但树的状态不对 —— $prepare_why" >&2
  echo "[start]   （你在手工调树的话这正是预期；否则去掉 SKIP_PREPARE 让它重建）" >&2
  need_prepare=0
fi

# ★ DRY_RUN 必须在**任何副作用之前**生效。这个脚本的 DRY_RUN 原本只拦截最后的
#   docker run，前面的 rm -rf / tar 解包 / 打补丁照样执行 —— 2026-10-28 实测把
#   tree/vllm-ascend 清空了（rm 因容器占着 .nfs* 文件而报错，其余全删掉）。
#   教训：凡是"只打印"的开关，必须在第一个写操作之前生效，不能只拦最后一步。
#   这里不直接退出 —— DRY_RUN 的用途就是预览 docker 命令，跳过后面的树相关校验
#   （DRY_RUN_SKIP_TREE=1）照样把它打印出来。
DRY_RUN_SKIP_TREE=0
if [ "${DRY_RUN:-0}" = "1" ] && [ "$need_prepare" = "1" ]; then
  echo "[start] DRY_RUN=1：树需要重建 —— $prepare_why" >&2
  echo "[start]   DRY_RUN 不动磁盘，跳过重建与树相关校验；下面打印的命令基于当前树。" >&2
  need_prepare=0
  DRY_RUN_SKIP_TREE=1
fi

if [ "$need_prepare" = "1" ]; then
  if [ -n "$HAVE_FP" ]; then
    echo "[start] 重建源码树 —— $prepare_why"
    echo "[start]   旧树里若有手改内容会被覆盖（tree/ 是产物，不是工作区）"
  else
    echo "[start] 准备源码树 -> $SRC_DIR（首次约 1 min，约 0.6 GB）"
  fi
  # 重建前必须清空两个子树：tar 解包是**覆盖**，不会删除旧树里多出来的文件。
  # 实测残留就是这么来的：tree 里曾有 tests/ut/attention/test_dsa_v41_metadata_reuse.py
  # （镜像没有、任何补丁都不带），一路跟着每次"重建"活了下来。
  # 删除前确认目标确实在 SRC_DIR 之下，且 SRC_DIR 是绝对路径且不像 / 。
  case "$SRC_DIR" in
    /|/mnt|/mnt/nfs|/mnt/nfs/services) echo "FATAL: 拒绝在 $SRC_DIR 下删树，SRC_DIR 太浅" >&2; exit 2 ;;
    /*) ;;
    *) echo "FATAL: SRC_DIR=$SRC_DIR 必须是绝对路径（重建要删旧树）" >&2; exit 2 ;;
  esac
  for sub in vllm-ascend vllm; do
    target="$SRC_DIR/$sub"
    case "$target" in
      "$SRC_DIR"/*) ;;
      *) echo "FATAL: 拒绝删除 $target（不在 $SRC_DIR 之下）" >&2; exit 2 ;;
    esac
    [ -e "$target" ] && { echo "[start]   清空旧 $sub"; rm -rf -- "$target"; }
  done
  rm -f "$BINDING_FINGERPRINT_FILE"
  mkdir -p "$SRC_DIR/vllm-ascend" "$SRC_DIR/vllm"
  docker run --rm --entrypoint tar "$IMAGE" -C /vllm-workspace -cf - \
      --exclude='vllm-ascend/csrc/build' --exclude='vllm-ascend/csrc/build_cache' \
      --exclude='vllm-ascend/csrc/build_out' --exclude='vllm-ascend/csrc/output' \
      --exclude='vllm/rust/target' vllm-ascend vllm \
    | tar -xf - -C "$SRC_DIR"

  if [ "$VLLM_1214_PATCH" = "1" ]; then
    echo "[start]   注意：VLLM_1214_PATCH=1 已无效（vllm-1214 退休），恒走 vllm.patch" >&2
  fi
  VLLM_PATCH_FILE="$HERE/vllm.patch"
  [ -f "$VLLM_PATCH_FILE" ] || { echo "FATAL: 缺补丁 $VLLM_PATCH_FILE" >&2; exit 1; }
  # 按 series.conf 顺序逐个应用（分层：0xxx 优化 / 1xxx KV offload）
  while read -r pf; do
    case "$pf" in ''|'#'*) continue ;; esac
    [ -f "$HERE/patches/$pf" ] || { echo "FATAL: series 里的 $pf 不存在" >&2; exit 1; }
    if command -v git >/dev/null 2>&1; then
      git -C "$SRC_DIR/vllm-ascend" apply "$HERE/patches/$pf" \
        || { echo "FATAL: git apply 失败 $pf（用 DRY_RUN=1 或手工检查）" >&2; exit 1; }
    else
      patch -p1 -d "$SRC_DIR/vllm-ascend" < "$HERE/patches/$pf" \
        || { echo "FATAL: patch 失败 $pf" >&2; exit 1; }
    fi
    echo "[start]   applied $pf"
  done < <(series_list)

  if command -v git >/dev/null 2>&1; then
    git -C "$SRC_DIR/vllm" apply "$VLLM_PATCH_FILE" || { echo "FATAL: git apply 失败 $VLLM_PATCH_FILE" >&2; exit 1; }
  else
    patch -p1 -d "$SRC_DIR/vllm" < "$VLLM_PATCH_FILE" || { echo "FATAL: patch 失败 $VLLM_PATCH_FILE" >&2; exit 1; }
  fi
  echo "[start]   applied $(basename "$VLLM_PATCH_FILE")"
  # vllm-ec.patch 已退休（v0.35 原生 --encoder-cache-size 已覆盖 CACHE 旋钮）：
  # EC_PATCH 仅保留兼容，不再应用补丁、不再注入 VLLM_ENCODER_* env。
  if [ "$EC_PATCH" = "1" ]; then
    echo "[start]   注意：EC_PATCH=1 已无效（vllm-ec 退休），encoder cache 走原生 --encoder-cache-size"
  fi
  if [ "$VLLM_TTFT_CPU_OPT_PATCH" = "1" ]; then
    [ -f "$HERE/vllm-ttft-cpu-opt.patch" ] || { echo "FATAL: 缺补丁 $HERE/vllm-ttft-cpu-opt.patch" >&2; exit 1; }
    if command -v git >/dev/null 2>&1; then
      git -C "$SRC_DIR/vllm" apply "$HERE/vllm-ttft-cpu-opt.patch" || { echo "FATAL: git apply 失败 vllm-ttft-cpu-opt.patch" >&2; exit 1; }
    else
      patch -p1 -d "$SRC_DIR/vllm" < "$HERE/vllm-ttft-cpu-opt.patch" || { echo "FATAL: patch 失败 vllm-ttft-cpu-opt.patch" >&2; exit 1; }
    fi
    echo "[start]   applied vllm-ttft-cpu-opt.patch"
  fi
  # 第 1 行 = 序列+镜像指纹（决定"该不该重建"）
  # 第 2 行 = 建好那一刻的 git 状态指纹（决定"建好之后有没有被动过"）
  # 第 3 行 = 建树用的镜像 Id（**明文**）：别的入口（工作区根 start-server.sh）要判断
  #          "这棵树是不是用本次要挂的镜像建的"。指纹第 1 行是哈希，外部拿不到镜像
  #          身份、只能自己再算一遍 —— 那就会像 GPU_UTIL 那回一样两处各写一遍再漂移。
  # 两行都要，只有第 1 行就发现不了"补丁没变但树被手改/混进残留"。
  {
    printf '%s\n' "$WANT_FP"
    tree_state_fingerprint
    printf '%s\n' "$(image_identity)"
  } > "$SRC_DIR/.patches-applied"
  echo "[start] 补丁已应用（fingerprint ${WANT_FP:0:12}，树状态 $(tree_state_fingerprint | cut -c1-12)）"
fi

# 构建产物硬校验：worktree / 复制树缺了直接 ImportError，别等 9 min 后才发现
# DRY_RUN 且树待重建时跳过（此时树还是旧的/空的，校验只会掩盖真正要打印的命令）
if [ "${DRY_RUN_SKIP_TREE:-0}" != "1" ]; then
for f in "$SRC_DIR/vllm-ascend/vllm_ascend/vllm_ascend_C.cpython-312-aarch64-linux-gnu.so" \
         "$SRC_DIR/vllm-ascend/vllm_ascend/libvllm_ascend_kernels.so"; do
  [ -f "$f" ] || { echo "FATAL: 缺构建产物 $f（应从镜像里取出，见 README §3）" >&2; exit 1; }
done
# rust 侧产物：vllm-rs（可执行文件）在所有基座都有，是这里唯一可硬校验的那一件。
# `_rust_tool_parser.abi3.so` 是 0.30 及更早的 Python 扩展，0.32 起上游已删除
# （全树无任何 import 引用，vllm/tools/build_rust.py 里只剩一行注释）——
# 把它写成必需项会让新基座在建树阶段就误报"缺构建产物"。
[ -f "$SRC_DIR/vllm/vllm/vllm-rs" ] || {
  echo "FATAL: 缺构建产物 $SRC_DIR/vllm/vllm/vllm-rs（应从镜像里取出，见 README §3）" >&2; exit 1; }
# PASSTHRU 里的每个 gate 必须都在**将要挂载那棵树**的 envs.py 里有定义，否则 vLLM 只打一行
# "Unknown vLLM environment variable"，服务照常起、收益全丢。这里前置拦。
missing=""
for g in $(printf '%s\n' "$PASSTHRU_ENVS_STR" | grep -oE 'VLLM_ASCEND_[A-Z0-9_]+=1' | sed 's/=1$//'); do
  grep -q "\"$g\"" "$SRC_DIR/vllm-ascend/vllm_ascend/envs.py" 2>/dev/null || missing="$missing $g"
done
if [ -n "$missing" ]; then
  echo "FATAL: 这些 gate 传了 =1，但 envs.py 里没有定义:$missing" >&2
  echo "       补丁没打成功？或 SRC_DIR 指向了未打补丁的树。" >&2
  exit 3
fi
fi   # DRY_RUN_SKIP_TREE

# ---- 自定义 OPP 算子缓存（0011 nope448_int8 SMLA 解量化核）----------------
OPP_MOUNTS=()
OPP_ENVS=(-e "VLLM_ASCEND_V41_LONG_KV_QUANT=${VLLM_ASCEND_V41_LONG_KV_QUANT}")
if [ "$VLLM_ASCEND_V41_LONG_KV_QUANT" = "nope448_int8" ]; then
  if [ -n "${VLLM_ASCEND_CUSTOM_OPP_OVERRIDE_PATH:-}" ]; then
    OPP_ENVS+=(-e "VLLM_ASCEND_CUSTOM_OPP_OVERRIDE_PATH=${VLLM_ASCEND_CUSTOM_OPP_OVERRIDE_PATH}")
  elif [ "${DRY_RUN_SKIP_TREE:-0}" != "1" ]; then
    want_opp_fp=$({
      printf 'image=%s\n' "$(image_identity)"
      (cd "$SRC_DIR/vllm-ascend/csrc/attention/sparse_flash_mla_vllm" && find . -type f | sort | xargs sha256sum)
    } | sha256sum | cut -d' ' -f1)
    if [ ! -f "$CUSTOM_OPP_DIR/.opp-fingerprint" ]        || [ "$(cat "$CUSTOM_OPP_DIR/.opp-fingerprint" 2>/dev/null || true)" != "$want_opp_fp" ]        || [ ! -d "$CUSTOM_OPP_DIR/vendors/custom_transformer/op_impl" ]; then
      if [ "${DRY_RUN:-0}" = "1" ]; then
        echo "[start] DRY_RUN=1：需要编译 0011 自定义 SMLA OPP -> $CUSTOM_OPP_DIR（跳过落盘）" >&2
      elif [ "${SKIP_OPP_BUILD:-0}" = "1" ]; then
        echo "[start] SKIP_OPP_BUILD=1：跳过 0011 自定义 SMLA OPP 编译（仅校验补丁树）" >&2
      else
        echo "[start] 编译 0011 自定义 SMLA OPP -> $CUSTOM_OPP_DIR（首次约 2~3 min，后续命中指纹复用）"
        mkdir -p "$CUSTOM_OPP_DIR"
        docker run --rm --privileged --entrypoint bash \
          -e CMAKE_BUILD_PARALLEL_LEVEL="${OPP_BUILD_JOBS:-64}" \
          -v "$SRC_DIR/vllm-ascend/csrc:/src_csrc:ro" \
          -v "$CUSTOM_OPP_DIR:/out:rw" \
          "$IMAGE" -lc '
            set -euo pipefail
            if [ -n "${ASCEND_HOME_PATH:-}" ] && [ -f "${ASCEND_HOME_PATH}/bin/setenv.bash" ]; then
              source "${ASCEND_HOME_PATH}/bin/setenv.bash" || true
            fi
            export PATH="${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}/aarch64-linux/bin:$PATH"
            rm -rf /tmp/smla_build
            mkdir -p /tmp/smla_build
            cp -a /src_csrc /tmp/smla_build/csrc
            cd /tmp/smla_build/csrc
            ./build.sh --pkg --soc=ascend910b --ops=sparse_flash_mla_vllm --vendor_name=custom
            rm -rf /out/vendors
            ./build_out/cann-ops-transformer-custom_linux-aarch64.run --install-path=/out
            chmod -R a+rX /out
          '
        printf '%s\n' "$want_opp_fp" > "$CUSTOM_OPP_DIR/.opp-fingerprint"
      fi
    else
      echo "[start] 复用已编译 SMLA OPP：$CUSTOM_OPP_DIR（${want_opp_fp:0:12}）"
    fi
    OPP_MOUNTS+=(-v "$CUSTOM_OPP_DIR:/workspace/custom_opp_smla_kv8:ro")
    OPP_ENVS+=(-e "VLLM_ASCEND_CUSTOM_OPP_OVERRIDE_PATH=/workspace/custom_opp_smla_kv8/vendors/custom_transformer")
  else
    OPP_MOUNTS+=(-v "$CUSTOM_OPP_DIR:/workspace/custom_opp_smla_kv8:ro")
    OPP_ENVS+=(-e "VLLM_ASCEND_CUSTOM_OPP_OVERRIDE_PATH=/workspace/custom_opp_smla_kv8/vendors/custom_transformer")
  fi
fi


# ---- G64 INT8 long KV OPP + vllm_ascend_C 绑定增量构建（0013，INT8_LONG_KV=1）---
# 只编 sparse_flash_mla_int8_kv 单算子与 _C_ascend 绑定模块；其余算子复用镜像自带
# _cann_ops_custom。外部 OPP 经 ASCEND_CUSTOM_OPP_PATH 挂载（aclNN 符号按路径顺序
# dlsym libcust_opapi.so，新符号只存在于外部包时自然命中；绝不覆盖 _cann_ops_custom，
# 其 libcust_opapi.so 是全算子共享库，单算子包覆盖会冲掉其余符号）。
if [ "$INT8_LONG_KV" = "1" ]; then
  INT8_BINDING_SO="$SRC_DIR/vllm-ascend/vllm_ascend/vllm_ascend_C.cpython-312-aarch64-linux-gnu.so"
  if [ "${DRY_RUN_SKIP_TREE:-0}" != "1" ]; then
    want_int8_opp_fp=$({
      printf 'image=%s\n' "$(image_identity)"
      (cd "$SRC_DIR/vllm-ascend/csrc/attention/sparse_flash_mla_int8_kv" && find . -type f | sort | xargs sha256sum) 2>/dev/null || printf 'missing\n'
      (cd "$SRC_DIR/vllm-ascend/csrc/moe/hc_pre" && find . -type f | sort | xargs sha256sum) 2>/dev/null || printf 'missing\n'
      (cd "$SRC_DIR/vllm-ascend/csrc/gmm/grouped_matmul_swiglu_quant_v2" && find . -type f | sort | xargs sha256sum) 2>/dev/null || printf 'missing\n'
      (cd "$SRC_DIR/vllm-ascend/csrc/attention/quant_lightning_indexer_v2" && find . -type f | sort | xargs sha256sum) 2>/dev/null || printf 'missing\n'
      (cd "$SRC_DIR/vllm-ascend/csrc/attention/quant_lightning_indexer_v2_metadata" && find . -type f | sort | xargs sha256sum) 2>/dev/null || printf 'missing\n'
    } | sha256sum | cut -d' ' -f1)
    if [ ! -f "$CUSTOM_OPP_INT8_DIR/.opp-fingerprint" ] \
       || [ "$(cat "$CUSTOM_OPP_INT8_DIR/.opp-fingerprint" 2>/dev/null || true)" != "$want_int8_opp_fp" ] \
       || [ ! -d "$CUSTOM_OPP_INT8_DIR/vendors/custom_transformer/op_impl" ]; then
      if [ "${DRY_RUN:-0}" = "1" ]; then
        echo "[start] DRY_RUN=1：需要编译 0013 INT8 OPP -> $CUSTOM_OPP_INT8_DIR（跳过落盘）" >&2
      elif [ "${SKIP_OPP_BUILD:-0}" = "1" ]; then
        echo "[start] SKIP_OPP_BUILD=1：跳过 0013 INT8 OPP 编译（仅校验补丁树）" >&2
      else
        echo "[start] 编译 0013+0015+0018 自定义 OPP（sparse_flash_mla_int8_kv;hc_pre;grouped_matmul_swiglu_quant_v2;quant_lightning_indexer_v2;quant_lightning_indexer_v2_metadata，首次约 3~6 min）-> $CUSTOM_OPP_INT8_DIR"
        mkdir -p "$CUSTOM_OPP_INT8_DIR"
        docker run --rm --privileged --entrypoint bash \
          -e CMAKE_BUILD_PARALLEL_LEVEL="${OPP_BUILD_JOBS:-64}" \
          -v "$SRC_DIR/vllm-ascend/csrc:/src_csrc:ro" \
          -v "$CUSTOM_OPP_INT8_DIR:/out:rw" \
          "$IMAGE" -lc '
            set -euo pipefail
            if [ -n "${ASCEND_HOME_PATH:-}" ] && [ -f "${ASCEND_HOME_PATH}/bin/setenv.bash" ]; then
              source "${ASCEND_HOME_PATH}/bin/setenv.bash" || true
            fi
            export PATH="${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}/aarch64-linux/bin:$PATH"
            rm -rf /tmp/int8_build
            mkdir -p /tmp/int8_build
            cp -a /src_csrc /tmp/int8_build/csrc
            cd /tmp/int8_build/csrc
            ./build.sh --pkg --soc=ascend910b --ops="sparse_flash_mla_int8_kv;hc_pre;grouped_matmul_swiglu_quant_v2;quant_lightning_indexer_v2;quant_lightning_indexer_v2_metadata" --vendor_name=custom
            rm -rf /out/vendors
            ./build_out/cann-ops-transformer-custom_linux-aarch64.run --install-path=/out
            chmod -R a+rX /out
          '
        printf '%s\n' "$want_int8_opp_fp" > "$CUSTOM_OPP_INT8_DIR/.opp-fingerprint"
      fi
    else
      echo "[start] 复用已编译 INT8 OPP：$CUSTOM_OPP_INT8_DIR（${want_int8_opp_fp:0:12}）"
    fi
    # ---- vllm_ascend_C 绑定：仅 cmake 编 vllm_ascend_C target（不跑 build_aclnn 全量）----
    want_binding_fp=$({
      printf 'image=%s\n' "$(image_identity)"
      sha256sum "$SRC_DIR/vllm-ascend/csrc/torch_binding.cpp" \
                "$SRC_DIR/vllm-ascend/csrc/torch_binding_meta.cpp" \
                "$SRC_DIR/vllm-ascend/csrc/attention/sparse_flash_mla_int8_kv/sparse_flash_mla_int8_kv_torch_adpt.h" 2>/dev/null || printf 'missing\n'
    } | sha256sum | cut -d' ' -f1)
    if [ ! -f "$INT8_BINDING_SO" ] || [ ! -f "$BINDING_FINGERPRINT_FILE" ] \
       || [ "$(cat "$BINDING_FINGERPRINT_FILE" 2>/dev/null || true)" != "$want_binding_fp" ]; then
      if [ "${DRY_RUN:-0}" = "1" ]; then
        echo "[start] DRY_RUN=1：需要重编 vllm_ascend_C 绑定（跳过落盘）" >&2
      elif [ "${SKIP_BINDING_BUILD:-0}" = "1" ]; then
        echo "[start] SKIP_BINDING_BUILD=1：跳过 vllm_ascend_C 绑定重编（注意：镜像自带 .so 无 int8 算子注册，仅调试用）" >&2
      else
        echo "[start] 重编 vllm_ascend_C 绑定（0013 torch_binding，首次约 3~10 min）"
        docker run --rm --privileged --entrypoint bash \
          -e BINDING_BUILD_JOBS="${BINDING_BUILD_JOBS:-16}" \
          -v "$SRC_DIR/vllm-ascend:/src_va:rw" \
          "$IMAGE" -lc '
            set -euo pipefail
            if [ -n "${ASCEND_HOME_PATH:-}" ] && [ -f "${ASCEND_HOME_PATH}/bin/setenv.bash" ]; then
              source "${ASCEND_HOME_PATH}/bin/setenv.bash" || true
            fi
            cd /src_va
            PYBIN=$(python3 -m pybind11 --cmakedir)
            TORCH_NPU_PATH=$(python3 -c "import os, torch_npu; print(os.path.dirname(torch_npu.__file__))")
            SOC_ARG="${SOC_VERSION:-ascend910b}"
            case "$SOC_ARG" in
              910b) SOC_ARG=ascend910b1 ;;
              910c) SOC_ARG=ascend910_9392 ;;
              310p) SOC_ARG=ascend310p1 ;;
            esac
            rm -rf /tmp/vllm_c_build
            cmake -S . -B /tmp/vllm_c_build \
              -DCMAKE_BUILD_TYPE=Release \
              -DCMAKE_INSTALL_PREFIX=/src_va/vllm_ascend \
              -DCMAKE_PREFIX_PATH="$PYBIN" \
              -DSOC_VERSION="$SOC_ARG" \
              -DTORCH_NPU_PATH="$TORCH_NPU_PATH" \
              -DASCEND_HOME_PATH="${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}" \
              -DPYTHON_EXECUTABLE="$(command -v python3)" \
              -DPYTHON_INCLUDE_PATH="$(python3 -c "import sysconfig; print(sysconfig.get_paths()[\"include\"])")" \
              -DFETCHCONTENT_BASE_DIR=/src_va/.deps \
              -DCMAKE_EXPORT_COMPILE_COMMANDS=OFF
            cmake --build /tmp/vllm_c_build --target vllm_ascend_C -j="${BINDING_BUILD_JOBS:-16}"
            cmake --install /tmp/vllm_c_build
          '
        printf '%s\n' "$want_binding_fp" > "$BINDING_FINGERPRINT_FILE"
      fi
    else
      echo "[start] 复用已编译 vllm_ascend_C 绑定（${want_binding_fp:0:12}）"
    fi
  fi
  OPP_MOUNTS+=(-v "$CUSTOM_OPP_INT8_DIR:/workspace/custom_opp_int8kv:ro")
  # 显式把镜像自带 _cann_ops_custom 排在 custom_opp_int8kv 之后：bootstrap_custom_op_env() 见其已在
  # 路径中便不再前置，从而让 0015（hc_pre / grouped_matmul_swiglu_quant_v2）与 0013 均优先生效，
  # 其余未重编自定义算子（如 hc_post / rms_norm_cast）自动回退到 _cann_ops_custom。
  OPP_ENVS+=(-e "ASCEND_CUSTOM_OPP_PATH=/workspace/custom_opp_int8kv/vendors/custom_transformer:/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer")
fi

# ---- Round-2..8 A2 decode 内核编译缓存 + 挂载（0017-v41-a2-ascendc-decode-kernels.patch，A2_ASCENDC_KERNELS=1）---
# .so 不进 git：按 kernels/a2_decode/ 源码 sha256（.build-hash）判断缓存新鲜度，
# 不一致或缺任一 .so 时用 $IMAGE 一次性容器编译（build.sh；mhc 头文件取自挂载的
# vllm-ascend 树），产物落 $A2_DECODE_KERNELS_DIR/{mhc_a2,ep8_a2,qkv_a2,w8a8_nz,rope_scatter_a2}/，再 :ro
# 挂到容器 /workspace/a2_decode_kernels。DRY_RUN 时只打印跳过信息（同 INT8 OPP
# 模式），挂载与 env 仍写进 RUN_ARGS 供预览；钩子对缺 .so 本就原生回退，安全。
A2_MOUNTS=()
A2_ENVS=()
if [ "$A2_ASCENDC_KERNELS" = "1" ]; then
  A2_KERNELS_SRC="$HERE/kernels/a2_decode"
  want_a2_hash=$({
    printf 'image=%s\n' "$(image_identity)"
    (cd "$A2_KERNELS_SRC" && find . -type f | sort | xargs sha256sum) 2>/dev/null || printf 'missing\n'
  } | sha256sum | cut -d' ' -f1)
  if [ ! -f "$A2_DECODE_KERNELS_DIR/.build-hash" ] \
     || [ "$(cat "$A2_DECODE_KERNELS_DIR/.build-hash" 2>/dev/null || true)" != "$want_a2_hash" ] \
     || [ ! -f "$A2_DECODE_KERNELS_DIR/mhc_a2/mhc_a2.so" ] \
     || [ ! -f "$A2_DECODE_KERNELS_DIR/ep8_a2/ep20_op.so" ] \
     || [ ! -f "$A2_DECODE_KERNELS_DIR/qkv_a2/qkv910.so" ] \
     || [ ! -f "$A2_DECODE_KERNELS_DIR/w8a8_nz/lx_w8a8_nz.so" ] \
     || [ ! -f "$A2_DECODE_KERNELS_DIR/rope_scatter_a2/lx_rope_scatter.so" ]; then
    if [ "${DRY_RUN:-0}" = "1" ]; then
      echo "[start] DRY_RUN=1：需要编译 A2 decode 内核（mhc_a2/ep20/qb8/w8a8_nz/rope_scatter）-> $A2_DECODE_KERNELS_DIR（跳过落盘）" >&2
    else
      echo "[start] 编译 A2 decode 内核（mhc_a2/ep20/qb8/w8a8_nz/rope_scatter，首次约 2~5 min）-> $A2_DECODE_KERNELS_DIR"
      mkdir -p "$A2_DECODE_KERNELS_DIR"
      docker run --rm --privileged --entrypoint bash \
        -v "$A2_KERNELS_SRC:/src_a2_decode:ro" \
        -v "$A2_DECODE_KERNELS_DIR:/out:rw" \
        -v "$SRC_DIR/vllm-ascend:/vllm-workspace/vllm-ascend:ro" \
        "$IMAGE" -lc 'bash /src_a2_decode/build.sh /out'
      printf '%s\n' "$want_a2_hash" > "$A2_DECODE_KERNELS_DIR/.build-hash"
    fi
  else
    echo "[start] 复用已编译 A2 decode 内核：$A2_DECODE_KERNELS_DIR（${want_a2_hash:0:12}）"
  fi
  A2_MOUNTS+=(-v "$A2_DECODE_KERNELS_DIR:/workspace/a2_decode_kernels:ro")
  # 已验证默认值（调用方同名环境变量可覆盖）；DSV41_OPT_ROPE_* 由 0017 中原 0019 垫片转发 0016。
  A2_ENVS+=(
    -e "DSV41_OPT_ROPE_SCATTER=${DSV41_OPT_ROPE_SCATTER:-1}"
    -e "DSV41_OPT_ROPE_MAX_M=${DSV41_OPT_ROPE_MAX_M:-192}"
    -e "DSV41_OPT_ROPE_SCATTER_A2=${DSV41_OPT_ROPE_SCATTER_A2:-1}"
    -e "DSV41_OPT_MHC=${DSV41_OPT_MHC:-1}"
    -e "DSV41_OPT_MHC_MAX_M=${DSV41_OPT_MHC_MAX_M:-4096}"
    -e "DSV41_OPT_MHC_CAPTURE_MAX_M=${DSV41_OPT_MHC_CAPTURE_MAX_M:-96}"
    -e "DSV41_OPT_MHC_FUSE_DQ=${DSV41_OPT_MHC_FUSE_DQ:-1}"
    -e "DSV41_OPT_MHC_FUSE_GATE=${DSV41_OPT_MHC_FUSE_GATE:-1}"
    -e "DSV41_OPT_MHC_GATE_MAX_M=${DSV41_OPT_MHC_GATE_MAX_M:-96}"
    -e "DSV41_OPT_MOE_INIT_REUSE_DQ=${DSV41_OPT_MOE_INIT_REUSE_DQ:-1}"
    -e "DSV41_OPT_EP8_MOE=${DSV41_OPT_EP8_MOE:-1}"
    -e "DSV41_OPT_EP8_MAX_T=${DSV41_OPT_EP8_MAX_T:-48}"
    -e "DSV41_OPT_QB8=${DSV41_OPT_QB8:-1}"
    -e "DSV41_OPT_QB8_MODE=${DSV41_OPT_QB8_MODE:-6}"
    -e "DSV41_OPT_QB8_MAX_M=${DSV41_OPT_QB8_MAX_M:-128}"
    -e "DSV41_OPT_W8A8_NZ=${DSV41_OPT_W8A8_NZ:-1}"
    -e "DSV41_OPT_W8NZ_SD_MAX_M=${DSV41_OPT_W8NZ_SD_MAX_M:-192}"
    -e "DSV41_OPT_ASYNC_DEV_META=${DSV41_OPT_ASYNC_DEV_META:-1}"
    -e "DSV41_OPT_REPLAY_SMLA_DEDUP=${DSV41_OPT_REPLAY_SMLA_DEDUP:-1}"
  )
  # 可选 .so 路径覆盖（仅调用方显式设置时传入；钩子把空值当未设置处理）。
  [ -z "${DSV41_OPT_MHC_SO:-}" ] || A2_ENVS+=(-e "DSV41_OPT_MHC_SO=$DSV41_OPT_MHC_SO")
  [ -z "${DSV41_OPT_EP8_SO:-}" ] || A2_ENVS+=(-e "DSV41_OPT_EP8_SO=$DSV41_OPT_EP8_SO")
  [ -z "${DSV41_OPT_QB8_SO:-}" ] || A2_ENVS+=(-e "DSV41_OPT_QB8_SO=$DSV41_OPT_QB8_SO")
  [ -z "${DSV41_OPT_W8A8_NZ_SO:-}" ] || A2_ENVS+=(-e "DSV41_OPT_W8A8_NZ_SO=$DSV41_OPT_W8A8_NZ_SO")
  [ -z "${DSV41_OPT_ROPE_SCATTER_A2_SO:-}" ] || A2_ENVS+=(-e "DSV41_OPT_ROPE_SCATTER_A2_SO=$DSV41_OPT_ROPE_SCATTER_A2_SO")
fi

PGO_MOUNTS=()
PGO_DEST_EFF=""          # 预置：PREPARE_ONLY 的收尾行会引用它（set -u）
if [ -n "$PGO_SO" ] && [ ! -f "$PGO_SO" ]; then
  if [ "$PGO_SO_EXPLICIT" = "1" ]; then
    echo "FATAL: PGO_SO=$PGO_SO 不存在" >&2; exit 1
  fi
  echo "[start] 未找到默认 PGO 产物（$PGO_SO），跳过 PGO；可参考 README §5 下载 Release 产物或自编（降 ~3-5% 时延）" >&2
  PGO_SO=""
fi
if [ -n "$PGO_SO" ]; then
  # ★ 落点必须**探测镜像**，不能写死 /usr/local/python3.12.13/…
  #   基座从 rc2 换到 v0.30.0 时 python 从 3.12.13 变成 3.12.16。路径写死旧版本时
  #   docker 会自动创建那个不存在的父目录、挂载"成功"、解释器根本不加载它
  #   ⇒ PGO 完全失效（值 −3.2~5.1%），而 docker inspect / 启动日志 / sys.version
  #   全都看不出异常。PGO_DEST=... 仍可显式覆盖（旧逃生阀，保留兼容）。
  PGO_DEST_EFF="$(base_pgo_dest "$IMAGE")"
  PGO_MOUNTS=(-v "$PGO_SO:$PGO_DEST_EFF:ro")
  echo "[start] pgo=1 $(md5sum "$PGO_SO" | cut -c1-12) -> $PGO_DEST_EFF"
  # 产物来源版本与镜像版本不一致时要说出来：能用（已实测），但那份收益是在
  # 旧版本上量的，新基座上没复核过。
  if [ -n "${BASE_PGO_ARTIFACT_PYVER:-}" ] && [ -n "${BASE_PYTHON_VER:-}" ] \
     && [ "$BASE_PGO_ARTIFACT_PYVER" != "$BASE_PYTHON_VER" ]; then
    echo "[start] 注意：PGO 产物编自 python ${BASE_PGO_ARTIFACT_PYVER}，镜像自带 ${BASE_PYTHON_VER}（跨版本挂载，已实测可用）" >&2
    echo "[start]       −3.2~5.1% 是在 ${BASE_PGO_ARTIFACT_PYVER} 上量的，新基座尚未复核。产物来源见 base.conf 注释" >&2
  fi
fi

# ---- KV 外部池（KV_OFFLOAD=1 才启用；实现在 kv_offload.sh）----------------
# 两件事：① 按挂载树校验"MRV2 抢占恢复会清 _preempted_req_ids"这行在不在
#           （正确性闸门，理由见 kv_offload.sh 里的注释）；
#         ② 写 conf + 起/复用 MetaService，填出 KV_ENVS/KV_MOUNTS/KV_ARGS 三个数组。
#
# ★ 本分支起这个闸门**由上游代码满足**，不再靠补丁：0101 已从 series.conf 退役，
#   因为上游 1b06b6cc6（PR #19567）已含等价修复，见 pool_scheduler.py:825。
#   闸门判据是"那行代码在不在"，不是"我们打没打过 0101"，所以它照样有意义：
#   换基座时若上游把这一行改掉，这里仍然会在起服前拦住。
kv_offload_require_tree_fix "$SRC_DIR/vllm-ascend"
kv_offload_setup
export KV_OFFLOAD

read -r -a PASSTHRU_ENVS <<< "$PASSTHRU_ENVS_STR"

case "$CUDAGRAPH_MODE" in
  FULL_AND_PIECEWISE|PIECEWISE)
    COMPILATION_JSON="{\"cudagraph_mode\":\"${CUDAGRAPH_MODE}\",\"prefill_cudagraph_capture_token_sizes\":[${PREFILL_CUDAGRAPH_SIZES}],\"decode_cudagraph_capture_request_sizes\":[${DECODE_CUDAGRAPH_REQ_SIZES}]}"
    ;;
  *)
    COMPILATION_JSON="{\"cudagraph_mode\":\"${CUDAGRAPH_MODE}\",\"cudagraph_capture_sizes\":[${CUDAGRAPH_SIZES}]}"
    ;;
esac
# shared expert 多流（MULTISTREAM_SHARED_EXPERT=1，默认开）：上游镜像自带实现
# （shared_experts.py，commit e28308c15，在镜像基线 8fde6d4e3 祖先链上），
# 我们只是打开配置项，不涉及任何补丁。实测 8K→1K 四档每步时延 −1.3~−4.6%，
# 生效自证 = 日志 `shared_experts.py:180` 的 "Shared expert split computation
# validation passed"。回退：MULTISTREAM_SHARED_EXPERT=0。
ADDL_JSON='{"enable_cpu_binding":true,"ascend_compilation_config":{"enable_npugraph_ex":false,"enable_static_kernel":'"${STATIC_KERNEL}"',"enable_super_kernel":'"${SUPER_KERNEL}"'},"multistream_overlap_shared_expert":'"${MULTISTREAM_SHARED_EXPERT}"'}'
SPEC_JSON="{\"method\":\"dspark\",\"num_speculative_tokens\":${SPEC_TOKENS},\"enforce_eager\":false}"
MTLOAD_JSON='{"enable_multithread_load":true,"num_threads":128}'

# jemalloc：路径必须探测（见 base.sh 的 base_jemalloc）。写死会在换基座后
# 从"生效"变成"静默回退 glibc malloc"，只在日志里留一行容易被当噪声的 ld.so 警告。
JEMALLOC_EFF="$(base_jemalloc "$IMAGE")"
[ -z "$JEMALLOC_EFF" ] || echo "[start] ld_preload=$JEMALLOC_EFF"

# encoder cache 走 v0.35 原生 CLI（--encoder-cache-size，ge=1）；0 = 不传（用上游默认派生）。
FEATURE_ENVS=()
ENCODER_ARGS=()
if [ "$ENCODER_CACHE_TOKENS" != "0" ]; then
  ENCODER_ARGS=(--encoder-cache-size "$ENCODER_CACHE_TOKENS")
fi
MM_ARGS=()
if [ "$MM_ENCODER_PARALLEL" = "1" ]; then
  MM_ARGS=(--mm-encoder-tp-mode "$MM_ENCODER_TP_MODE")
elif [ "$MM_ENCODER_TP_MODE" != "weights" ]; then
  echo "[start] WARN: MM_ENCODER_PARALLEL=0，忽略 MM_ENCODER_TP_MODE=$MM_ENCODER_TP_MODE" >&2
fi
EXTRA_KV_ARGS=()
KV_DTYPE_ARGS=()
if [ "$INT8_LONG_KV" = "1" ]; then
  KV_DTYPE_ARGS=(--kv-cache-dtype int8_swa_bf16)
fi
if [ -n "$NUM_GPU_BLOCKS_OVERRIDE" ]; then
  EXTRA_KV_ARGS=(--num-gpu-blocks-override "$NUM_GPU_BLOCKS_OVERRIDE")
fi

PD_ENVS=()
PD_ARGS=()
COMP_ARGS=(--compilation-config "$COMPILATION_JSON")
if [ "$PD_ROLE" != "none" ]; then
  PD_PREFILL_TP="${PD_PREFILL_TP:-$TP}"
  PD_DECODE_TP="${PD_DECODE_TP:-$TP}"
  PD_ENGINE_ID="${PD_ENGINE_ID:-$NAME}"
  PD_MC_TIMEOUT="${MC_TRANSFER_TIMEOUT:-120000}"
  PD_MC_CONN_TIMEOUT="${VLLM_MOONCAKE_CONNECTOR_TIMEOUT:-1800}"
  if [ "$PD_ROLE" = "prefill" ]; then
    PD_KV_PORT="${PD_KV_PORT:-30001}"
    PD_KV_ROLE="kv_producer"
    SPEC_JSON="{\"method\":\"dspark\",\"num_speculative_tokens\":${SPEC_TOKENS},\"enforce_eager\":true}"
    COMP_ARGS=(--enforce-eager)
  else
    PD_KV_PORT="${PD_KV_PORT:-30101}"
    PD_KV_ROLE="kv_consumer"
    SPEC_JSON="{\"method\":\"dspark\",\"num_speculative_tokens\":${SPEC_TOKENS},\"enforce_eager\":false}"
    # Decode role keeps proven FULL_AND_PIECEWISE.
    COMP_ARGS=(--compilation-config "$COMPILATION_JSON")
  fi
  [[ "$PD_KV_PORT" =~ ^[0-9]+$ ]] || { echo "FATAL: PD_KV_PORT=$PD_KV_PORT（应为整数）" >&2; exit 2; }
  if [ "$PD_KV_PORT" -ge 20000 ] && [ "$PD_KV_PORT" -lt 28000 ]; then
    echo "FATAL: PD_KV_PORT=$PD_KV_PORT 落在 ADXL 动态端口段 [20000, 28000)，请改为 30000+" >&2
    exit 2
  fi
  PD_ENVS+=(
    -e "MC_TRANSFER_TIMEOUT=$PD_MC_TIMEOUT"
    -e "VLLM_MOONCAKE_CONNECTOR_TIMEOUT=$PD_MC_CONN_TIMEOUT"
  )
  if [ -n "${PD_LOCAL_IP:-}" ]; then
    PD_ENVS+=(-e "HCCL_IF_IP=$PD_LOCAL_IP")
  fi
  if [ -n "${PD_NIC:-}" ]; then
    PD_ENVS+=(
      -e "GLOO_SOCKET_IFNAME=$PD_NIC"
      -e "TP_SOCKET_IFNAME=$PD_NIC"
      -e "HCCL_SOCKET_IFNAME=$PD_NIC"
    )
  fi
  PD_PULL_MODE="${PD_PULL_TRANSFER_MODE:-}"
  PD_MC_EXTRA="{\"prefill\":{\"dp_size\":1,\"tp_size\":${PD_PREFILL_TP}},\"decode\":{\"dp_size\":1,\"tp_size\":${PD_DECODE_TP}}"
  if [ -n "$PD_PULL_MODE" ]; then
    case "$PD_PULL_MODE" in
      batch|request) PD_MC_EXTRA="${PD_MC_EXTRA},\"pull_transfer_mode\":\"${PD_PULL_MODE}\"" ;;
      *) echo "FATAL: PD_PULL_TRANSFER_MODE=$PD_PULL_MODE（应为 batch/request）" >&2; exit 2 ;;
    esac
  fi
  PD_MC_EXTRA="${PD_MC_EXTRA}}"
  if [ "${KV_ACTIVE:-0}" = "1" ]; then
    # MultiConnector: MooncakeConnectorV2 (P->D) + AscendStoreConnector (shared MemCache pool)
    KV_ARGS=()
    if [ "$KV_PROTOCOL" = "device_rdma" ]; then
      PD_ENVS+=(-e "HCCL_INTRA_ROCE_ENABLE=${HCCL_INTRA_ROCE_ENABLE:-1}")
    fi
    if [ "$PD_ROLE" = "prefill" ]; then
      PD_LOOKUP_RPC="${PD_KV_LOOKUP_RPC_PORT:-0}"
      PD_STORE_EXTRA="{\"backend\":\"memcache\",\"lookup_rpc_port\":\"${PD_LOOKUP_RPC}\",\"use_layerwise\":false}"
    else
      PD_LOOKUP_RPC="${PD_KV_LOOKUP_RPC_PORT:-1}"
      PD_SAVE_DEC="${PD_SAVE_DECODE_CACHE:-1}"
      case "$PD_SAVE_DEC" in
        1|true|True)   PD_SAVE_DEC=true ;;
        0|false|False) PD_SAVE_DEC=false ;;
        *) echo "FATAL: PD_SAVE_DECODE_CACHE=$PD_SAVE_DEC（应为 0/1）" >&2; exit 2 ;;
      esac
      PD_STORE_EXTRA="{\"backend\":\"memcache\",\"lookup_rpc_port\":\"${PD_LOOKUP_RPC}\",\"save_decode_cache\":${PD_SAVE_DEC},\"use_layerwise\":false}"
    fi
    PD_KT_JSON="{\"kv_connector\":\"MultiConnector\",\"kv_role\":\"${PD_KV_ROLE}\",\"engine_id\":\"${PD_ENGINE_ID}\",\"kv_connector_extra_config\":{\"connectors\":[{\"kv_connector\":\"MooncakeConnectorV2\",\"kv_role\":\"${PD_KV_ROLE}\",\"kv_port\":\"${PD_KV_PORT}\",\"kv_connector_extra_config\":${PD_MC_EXTRA}},{\"kv_connector\":\"AscendStoreConnector\",\"kv_role\":\"${PD_KV_ROLE}\",\"kv_connector_extra_config\":${PD_STORE_EXTRA}}]}}"
    echo "[start] pd_role=$PD_ROLE MultiConnector(MooncakeV2:${PD_KV_PORT} + AscendStore/memcache lookup=${PD_LOOKUP_RPC}) engine_id=$PD_ENGINE_ID"
  else
    PD_KT_JSON="{\"kv_connector\":\"MooncakeConnectorV2\",\"kv_role\":\"${PD_KV_ROLE}\",\"kv_port\":\"${PD_KV_PORT}\",\"engine_id\":\"${PD_ENGINE_ID}\",\"kv_connector_extra_config\":${PD_MC_EXTRA}}"
    echo "[start] pd_role=$PD_ROLE kv_port=$PD_KV_PORT engine_id=$PD_ENGINE_ID prefill_tp=$PD_PREFILL_TP decode_tp=$PD_DECODE_TP"
  fi
  PD_ARGS=(--kv-transfer-config "$PD_KT_JSON")
fi

RUN_ARGS=(
  --name "$NAME" --privileged --network host --shm-size 512g
  --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc
  -e ASCEND_RT_VISIBLE_DEVICES="${DEVICES_SPEC:-0,1,2,3,4,5,6,7}"
  -e PYTHONPYCACHEPREFIX=/workspace/run/pycache
  -e TRITON_ASCEND_ARCH="${TRITON_ARCH:-Ascend910B1}"
  -e VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-3600}"
  -e TASK_QUEUE_ENABLE=1
  -e OMP_NUM_THREADS="${OMP_NUM_THREADS:-10}"
  -e LOCAL_WORLD_SIZE="$TP"
  -e TE_PARALLEL_COMPILER="${TE_PARALLEL_COMPILER:-1}"
  -e CANN_KNOWLEDGE_BANK_PROCESS_NUM="${CANN_KNOWLEDGE_BANK_PROCESS_NUM:-1}"
  -e MAX_COMPILE_CORE_NUMBER="${MAX_COMPILE_CORE_NUMBER:-1}"
  -e VLLM_ASCEND_STATIC_KERNEL_JOBS="${VLLM_ASCEND_STATIC_KERNEL_JOBS:-96}"
  -e VLLM_ASCEND_STATIC_KERNEL_OP_CACHE="${VLLM_ASCEND_STATIC_KERNEL_OP_CACHE:-1}"
  -e VLLM_ASCEND_V41_COMPACT_KV_SLOTS="${VLLM_ASCEND_V41_COMPACT_KV_SLOTS}"
  "${OPP_ENVS[@]}"
  "${A2_ENVS[@]}"
  ${JEMALLOC_EFF:+-e LD_PRELOAD=$JEMALLOC_EFF}
  "${PASSTHRU_ENVS[@]}"
  "${KV_ENVS[@]}"
  "${FEATURE_ENVS[@]}"
  "${PD_ENVS[@]}"
  "${OPP_MOUNTS[@]}"
  "${A2_MOUNTS[@]}"
  "${PGO_MOUNTS[@]}"
  -v /usr/local/dcmi:/usr/local/dcmi:ro
  -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro
  -v /usr/local/Ascend/driver/tools/hccn_tool:/usr/local/Ascend/driver/tools/hccn_tool:ro
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro
  -v /etc/hccn.conf:/etc/hccn.conf:ro
  -v /tmp:/tmp
  "${KV_MOUNTS[@]}"
  -v "$MODEL:$MODEL:ro"
  -v "$LOG_DIR/run:/workspace/run:rw"
  -v "$PYCACHE_DIR:/workspace/run/pycache:rw"
  -v "$LOG_DIR/logs:/workspace/logs:rw"
  -v "$LOG_DIR/logs/ascend_plog:/root/ascend:rw"
  -v "$LOG_DIR/logs/ascend_npulog:/var/log/npu:rw"
  -v "$STATIC_KERNEL_CACHE_DIR:/workspace/static_kernel_compile_outputs:rw"
  -v "$STATIC_KERNEL_INSTALL_CACHE_DIR:/workspace/static_kernel_install_cache:rw"
  -v "$CACHE_DIR/kernel_meta:/workspace/kernel_meta:rw"
  -v "$CACHE_DIR/vllm_cache:/root/.cache/vllm:rw"
  -v "$TRITON_CACHE_DIR:/root/.triton:rw"
  -v "$NUMBA_CACHE_DIR:/root/.cache/numba:rw"
  -v "$SRC_DIR/vllm-ascend:/vllm-workspace/vllm-ascend:${SRC_MOUNT_MODE:-ro}"
  -v "$SRC_DIR/vllm:/vllm-workspace/vllm:${SRC_MOUNT_MODE:-ro}"
  -w /workspace --entrypoint vllm "$IMAGE"
  serve "$MODEL"
  --served-model-name "$SERVED_NAME" --host 0.0.0.0 --port "$PORT"
  --tensor-parallel-size "$TP" --enable-expert-parallel
  --max-model-len "$MAXLEN" --max-num-batched-tokens "$BAT" --max-num-seqs "$MAX_SEQS"
  --gpu-memory-utilization "$GPU_UTIL" --block-size "$BLOCK" --renderer-num-workers "$RENDERER_NUM_WORKERS"
  --tokenizer-mode deepseek_v41 --reasoning-parser deepseek_v41
  --tool-call-parser deepseek_v41 --enable-auto-tool-choice --trust-remote-code
  --quantization ascend --safetensors-load-strategy lazy
  "${COMP_ARGS[@]}"
  --model-loader-extra-config "$MTLOAD_JSON"
  --additional-config "$ADDL_JSON"
  --speculative-config "$SPEC_JSON"
  --enable-prompt-tokens-details
  "${MM_ARGS[@]}"
  "${ENCODER_ARGS[@]}"
  "${KV_ARGS[@]}"
  "${KV_DTYPE_ARGS[@]}"
  "${EXTRA_KV_ARGS[@]}"
  "${PD_ARGS[@]}"
  "$@"     # 透传额外 vllm serve 参数，例如 KV offload：
           #   bash start-server.sh \
           #     --kv-transfer-config '{"kv_connector":"AscendStoreConnector",...}'
)

if [ "${DRY_RUN:-0}" = "1" ]; then
  printf 'docker run'; printf ' %q' "${RUN_ARGS[@]}"; echo
  echo "[start] DRY_RUN=1，未启动。log 将写入 $LOG"
  exit 0
fi

# ---- PREPARE_ONLY=1：树建好/校验完就收工 --------------------------------
# 放在这里而不是更早：上面的 gate 自检、PGO 落点探测、docker run 命令拼装都是
# "这棵树配不配这套参数"的校验，正是建完树之后最该跑的东西。到这一步为止
# **一次 docker run 都没发生**（RUN_ARGS 只是数组），卡和端口原封未动。
if [ "$PREPARE_ONLY" = "1" ]; then
  echo "[start] PREPARE_ONLY=1 完成：$SRC_DIR"
  echo "[start]   .patches-applied 前两行：$(sed -n '1p;2p' "$SRC_DIR/.patches-applied" | tr '\n' ' ')"
  echo "[start]   镜像：$IMAGE（$(image_identity)）"
  echo "[start]   features: vllm_1214_patch=$VLLM_1214_PATCH ec_patch=$EC_PATCH mm_encoder_parallel=$MM_ENCODER_PARALLEL mm_mode=$MM_ENCODER_TP_MODE"
  echo "[start]   树内 series 指纹与镜像 Id 已校验；gate 定义齐全；PGO 落点 ${PGO_DEST_EFF:-未启用}"
  echo "[start]   未启动容器。要起服：去掉 PREPARE_ONLY（会停/抢 8 卡，先确认没有别的服务在跑）"
  exit 0
fi

{
  echo "=============================================================="
  echo "[start] $(date '+%F %T %Z') host=$(hostname -s) image=$IMAGE model=$MODEL"
  echo "[start] bat=$BAT maxlen=$MAXLEN max_seqs=$MAX_SEQS util=$GPU_UTIL spec=$SPEC_TOKENS block=$BLOCK renderer_workers=$RENDERER_NUM_WORKERS"
  echo "[start] features= vllm_1214_patch=$VLLM_1214_PATCH ec_patch=$EC_PATCH mm_encoder_parallel=$MM_ENCODER_PARALLEL mm_mode=$MM_ENCODER_TP_MODE ec_cache=$ENCODER_CACHE_TOKENS ec_compute=$ENCODER_COMPUTE_TOKENS"
  echo "[start] src=$SRC_DIR"
  # 用 if/else 而不是 `[ ... ] && echo`：后者在本块里虽然不会被 set -e 打断
  # （&& 链里非末位的命令被豁免），但读起来像"可能静默退出"，改成显式分支。
  if [ "$KV_OFFLOAD" = "1" ]; then
    echo "[start] kv_offload=1 ${KV_DRAM_GB}GB/rank $KV_PROTOCOL meta=$KV_META_NAME"
  else
    echo "[start] kv_offload=0"
  fi
} > "$LOG"

echo "[start] 起服中（8 卡图捕获，实测约 9~11 min 到 READY）"
echo "[start] log=$LOG"
echo "[start] 跟踪：tail -f $LOG"
nohup docker run --rm "${RUN_ARGS[@]}" >> "$LOG" 2>&1 &
PID=$!
echo "$PID" > "$LOG_DIR/server.pid"

# ---- WAIT=1：等 READY，并硬校验 4 件"静默失效"的东西 ----------------------
if [ "${WAIT:-0}" = "1" ]; then
  # 宽限期不能省：上面是 nohup 后台 docker run 并立即返回，此时容器还没创建出来，
  # `docker ps` 查不到 —— 直接判"已退出"会把正常启动误报成失败（实测踩过）。
  T=0; GRACE=120; st=""
  while :; do
    st="$(docker ps -a --filter "name=^${NAME}$" --format '{{.Status}}' | head -1)"
    if [ -z "$st" ]; then
      (( T < GRACE )) || { echo "[start] FATAL: ${GRACE}s 内未见容器 $NAME，看 $LOG" >&2; exit 3; }
      sleep 5; T=$((T+5)); continue
    fi
    echo "$st" | grep -q '^Up' || { echo "[start] FATAL: 容器已退出（$st），看日志 $LOG" >&2; exit 3; }
    grep -q 'Application startup complete' "$LOG" 2>/dev/null && break
    (( T >= ${READY_TIMEOUT:-2700} )) && { echo "[start] FATAL: 超时未 READY" >&2; exit 1; }
    sleep 10; T=$((T+10))
    if (( T % 60 == 0 )); then echo "[start] ${T}s ..."; fi
  done
  echo "[start] READY after ${T}s"

  # V2 的判据与 V1 完全不同：V1 看 draft 进图（runtime_mode=FULL / [dspark-graph-capture]），
  # 那两条只在 V1 的 proposer 里打印，V2 下恒为 0 —— 照抄 V1 会把成功判成失败。
  n_v2=$(grep -c 'npu model runner v2 is in developing' "$LOG" || true)
  n_v1mark=$(grep -c 'runtime_mode=FULL\|\[dspark-graph-capture\]' "$LOG" || true)
  n_tgt=$(tr '\r' '\n' < "$LOG" | grep -oE 'Capturing CUDA graphs \(FULL\): +[0-9]+%[^|]*\| *[0-9]+/[0-9]+' | grep -oE '[0-9]+/[0-9]+$' | cut -d/ -f1 | sort -un | paste -sd, -)
  if [ "${BASE_MRV1_SUPPORTED:-1}" = "1" ]; then
    echo "[start] 校验：V2 worker 标记 ${n_v2}/${TP}，目标图 ${n_tgt:-<未找到>}"
    echo "[start]       V1-only 标记应为 0：${n_v1mark}"
    grep -oE 'NPU KV cache size: [0-9,]+ tokens' "$LOG" | tail -1 || true
    [ "$n_v2" -ge 1 ] || {
      echo "[start] FATAL: 日志里没有 V2 worker 标记，实际走的可能还是 V1" >&2
      echo "[start]   查：docker exec $NAME env | grep V2_MODEL_RUNNER" >&2; exit 4; }
    [ "$n_v2" -ge "$TP" ] || echo "[start] 警告：V2 标记只有 ${n_v2} 条，期望 ${TP}" >&2
    [ "$n_v1mark" -eq 0 ] || echo "[start] 警告：出现 ${n_v1mark} 条 V1 专属日志行" >&2
  else
    # v0.34 起 MRV1 已移除，V2 是唯一 worker；上游也不再打印旧 V2 worker 标记。
    echo "[start] 校验：本基座 MRV1 已移除（V2 为唯一 runner）；目标图 ${n_tgt:-<未找到>}"
    grep -oE 'NPU KV cache size: [0-9,]+ tokens' "$LOG" | tail -1 || true
    [ "$n_v1mark" -eq 0 ] || echo "[start] 警告：出现 ${n_v1mark} 条 V1-only 日志行" >&2
  fi

  # KV 池也是"静默失效"型：connector 名字打出来了但池没连上，服务照样起、
  # 只是每次都没命中，收益全丢。三条都要过才是真生效。
  if [ "$KV_OFFLOAD" = "1" ]; then
    n_conn=$(grep -c 'Creating v1 connector with name: AscendStoreConnector' "$LOG" || true)
    n_reg=$(grep -c 'RegisterBaseInfo.*register capacity' "$LOG" || true)
    d_hit=$(grep -c 'use_hybrid: True' "$LOG" || true)
    cap=$(curl -sf --max-time 3 "http://${KV_META_HOST:-127.0.0.1}:${KV_METRICS_PORT}/metrics" 2>/dev/null \
          | awk -F'[{} ]' '/^memcache_total_capacity_bytes/{s+=$NF} END{printf "%.1f", s/1073741824}')
    echo "[start] 校验：AscendStore connector ${n_conn}/${TP}，rank 登记 ${n_reg}，池容量 ${cap:-?} GiB"
    [ "$n_conn" -ge "$TP" ] || { echo "[start] FATAL: connector 只建了 ${n_conn} 个，期望 ${TP}" >&2; exit 7; }
    [ "$n_reg" -ge "$TP" ] || { echo "[start] FATAL: 只有 ${n_reg} 个 rank 登记到 meta，池没真正接上" >&2; exit 7; }
    [ "$d_hit" -ge "$TP" ] || echo "[start] 警告：use_hybrid 行只有 ${d_hit} 条，期望 ${TP}" >&2
  fi

  # prompt_tokens_details 也是静默失效型：没生效时 usage 里该字段恒为 null
  curl -s -X POST "http://127.0.0.1:${PORT}/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"$SERVED_NAME\",\"messages\":[{\"role\":\"user\",\"content\":\"ping\"}],\"max_tokens\":4}" \
    | grep -q prompt_tokens_details \
    && echo "[start] 校验：usage 里有 prompt_tokens_details" \
    || echo "[start] 警告：usage 里没有 prompt_tokens_details" >&2
fi
