#!/usr/bin/env bash
# =============================================================================
# prepare-a3-tree.sh —— 构建 Ascend A3（910C / 9362）补丁源码树
#
# 仅提取镜像内 /vllm-workspace/{vllm-ascend,vllm} 并应用 series.a3.conf、
# vllm.patch 及可选 vllm-ttft-cpu-opt.patch。不启动容器、不占用 NPU。
# 验证配置与实测数据见 docs/a3-pd-1p1d-ep16.md 与 docs/a3-pd-1p2d-ep8.md。
#
# 用法：
#   bash scripts/prepare-a3-tree.sh
#   SRC_DIR=/data/dsv41-a3/tree bash scripts/prepare-a3-tree.sh
#   IMAGE=<镜像> VLLM_TTFT_CPU_OPT_PATCH=1 FORCE=1 bash scripts/prepare-a3-tree.sh
# =============================================================================
set -euo pipefail

HERE="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
source "$HERE/base.sh"

: "${IMAGE:=${BASE_IMAGE:-}}"
: "${IMAGE:?请用 IMAGE=<镜像> 指定（base.conf 的 BASE_IMAGE 未设置）}"

SRC_DIR="${SRC_DIR:-$HERE/${BASE_TREE_DIR:-tree-v0350}-a3}"
SERIES_FILE="${SERIES_FILE:-$HERE/series.a3.conf}"
VLLM_TTFT_CPU_OPT_PATCH="${VLLM_TTFT_CPU_OPT_PATCH:-1}"
FORCE="${FORCE:-0}"

case "$VLLM_TTFT_CPU_OPT_PATCH" in
  0|1) ;;
  *) echo "FATAL: VLLM_TTFT_CPU_OPT_PATCH=$VLLM_TTFT_CPU_OPT_PATCH（应为 0/1）" >&2; exit 2 ;;
esac
case "$FORCE" in
  0|1) ;;
  *) echo "FATAL: FORCE=$FORCE（应为 0/1）" >&2; exit 2 ;;
esac
[[ -f "$SERIES_FILE" ]] || { echo "FATAL: 补丁清单不存在: $SERIES_FILE" >&2; exit 1; }

# 安全校验：禁止对浅层根目录执行 rm -rf
case "$SRC_DIR" in
  /|/tmp|/var|/home|/root|/opt|/data|/mnt|/mnt/*)
    echo "FATAL: 拒绝在 $SRC_DIR 下重建树，请指定更具体的子目录" >&2
    exit 2
    ;;
  /*) ;;
  *)
    echo "FATAL: SRC_DIR=$SRC_DIR 必须是绝对路径" >&2
    exit 2
    ;;
esac

if [ -n "${BASE_IMAGE_ID:-}" ] && [ "$IMAGE" = "${BASE_IMAGE:-}" ]; then
  _want_id=$(docker image inspect "$IMAGE" --format '{{.Id}}' 2>/dev/null || true)
  if [ -n "$_want_id" ] && [ "$_want_id" != "$BASE_IMAGE_ID" ]; then
    echo "[a3-tree] 警告：$IMAGE 的实际 Id 与 base.conf 记录不一致（$_want_id != $BASE_IMAGE_ID）" >&2
  fi
  unset _want_id
fi

image_identity() {
  docker image inspect "$IMAGE" --format '{{.Id}}' 2>/dev/null || echo "UNKNOWN-IMAGE"
}

series_list() {
  sed -e 's/#.*//' -e 's/[[:space:]]*$//' -e '/^$/d' "$SERIES_FILE"
}

series_fingerprint() {
  local list
  list=$(series_list)
  {
    printf 'target=a3\n'
    printf 'image=%s\n' "$(image_identity)"
    printf 'ttft_cpu_opt=%s\n' "$VLLM_TTFT_CPU_OPT_PATCH"
    printf '%s\n' "$list"
    local f
    for f in $list; do
      if [ -f "$HERE/patches/$f" ]; then
        (cd "$HERE" && md5sum "patches/$f")
      else
        echo "MISSING $f"
      fi
    done
    (cd "$HERE" && md5sum "vllm.patch" 2>/dev/null)
    if [ -f "$HERE/vllm-fast-greedy-argmax.patch" ]; then
      (cd "$HERE" && md5sum "vllm-fast-greedy-argmax.patch")
    fi
    if [ "$VLLM_TTFT_CPU_OPT_PATCH" = "1" ]; then
      (cd "$HERE" && md5sum "vllm-ttft-cpu-opt.patch" 2>/dev/null)
    fi
  } | md5sum | cut -d' ' -f1
}

FP_FILE="$SRC_DIR/.patches-applied"
WANT_FP=$(series_fingerprint)
HAVE_FP=$(sed -n '1p' "$FP_FILE" 2>/dev/null || true)

if [ "$FORCE" != "1" ] && [ -n "$HAVE_FP" ] && [ "$HAVE_FP" = "$WANT_FP" ] \
   && [ -d "$SRC_DIR/vllm-ascend" ] && [ -d "$SRC_DIR/vllm" ]; then
  echo "[a3-tree] 命中指纹缓存（${WANT_FP:0:12}），跳过重建：$SRC_DIR"
  echo "[a3-tree]   如需强制重建：FORCE=1 SRC_DIR=$SRC_DIR bash scripts/prepare-a3-tree.sh"
  exit 0
fi

echo "[a3-tree] 构建 A3 源码树 -> $SRC_DIR（镜像：$IMAGE）"
for sub in vllm-ascend vllm; do
  target="$SRC_DIR/$sub"
  case "$target" in
    "$SRC_DIR"/*) ;;
    *) echo "FATAL: 拒绝删除 $target（不在 $SRC_DIR 之下）" >&2; exit 2 ;;
  esac
  [ -e "$target" ] && { echo "[a3-tree]   清空旧 $sub"; rm -rf -- "$target"; }
done

mkdir -p "$SRC_DIR/vllm-ascend" "$SRC_DIR/vllm"
docker run --rm --entrypoint tar "$IMAGE" -C /vllm-workspace -cf - \
    --exclude='vllm-ascend/csrc/build' --exclude='vllm-ascend/csrc/build_cache' \
    --exclude='vllm-ascend/csrc/build_out' --exclude='vllm-ascend/csrc/output' \
    --exclude='vllm/rust/target' vllm-ascend vllm \
  | tar -xf - -C "$SRC_DIR"

apply_patch() {
  local repo_dir="$1"
  local patch_file="$2"
  local label="$3"
  if command -v git >/dev/null 2>&1; then
    git -C "$repo_dir" apply "$patch_file" \
      || { echo "FATAL: git apply 失败 $label" >&2; exit 1; }
  else
    patch -p1 -d "$repo_dir" < "$patch_file" \
      || { echo "FATAL: patch 失败 $label" >&2; exit 1; }
  fi
  echo "[a3-tree]   applied $label"
}

va_count=0
while read -r pf; do
  case "$pf" in ''|'#'*) continue ;; esac
  [ -f "$HERE/patches/$pf" ] || { echo "FATAL: 补丁不存在：$HERE/patches/$pf" >&2; exit 1; }
  apply_patch "$SRC_DIR/vllm-ascend" "$HERE/patches/$pf" "$pf"
  va_count=$((va_count + 1))
done < <(series_list)

VLLM_PATCH_FILE="$HERE/vllm.patch"
[ -f "$VLLM_PATCH_FILE" ] || { echo "FATAL: 缺补丁 $VLLM_PATCH_FILE" >&2; exit 1; }
apply_patch "$SRC_DIR/vllm" "$VLLM_PATCH_FILE" "vllm.patch"

vllm_count=1
if [ -f "$HERE/vllm-fast-greedy-argmax.patch" ]; then
  apply_patch "$SRC_DIR/vllm" "$HERE/vllm-fast-greedy-argmax.patch" "vllm-fast-greedy-argmax.patch"
  vllm_count=$((vllm_count + 1))
fi
if [ "$VLLM_TTFT_CPU_OPT_PATCH" = "1" ]; then
  TTFT_PATCH_FILE="$HERE/vllm-ttft-cpu-opt.patch"
  [ -f "$TTFT_PATCH_FILE" ] || { echo "FATAL: 缺补丁 $TTFT_PATCH_FILE" >&2; exit 1; }
  apply_patch "$SRC_DIR/vllm" "$TTFT_PATCH_FILE" "vllm-ttft-cpu-opt.patch"
  vllm_count=$((vllm_count + 1))
fi

{
  printf '%s\n' "$WANT_FP"
  printf 'target=a3\n'
  printf '%s\n' "$(image_identity)"
} > "$FP_FILE"

echo "[a3-tree] 完成：vllm-ascend=${va_count} 个补丁，vllm=${vllm_count} 个补丁（指纹 ${WANT_FP:0:12}）"
echo "[a3-tree] 启动容器时挂载："
echo "  -v $SRC_DIR/vllm-ascend:/vllm-workspace/vllm-ascend:ro \\"
echo "  -v $SRC_DIR/vllm:/vllm-workspace/vllm:ro"
echo "[a3-tree] 启动方式与实测数据见 docs/a3-pd-1p1d-ep16.md / docs/a3-pd-1p2d-ep8.md"
