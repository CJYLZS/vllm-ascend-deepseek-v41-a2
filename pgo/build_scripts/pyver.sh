#!/bin/bash
# =============================================================================
# pyver.sh —— PGO 构建链的 **Python 版本唯一来源**
#
#   source "$(dirname "$0")/pyver.sh"
#
# 为什么要有这一层：CPython 的次版本号（3.12.13 / 3.12.16 …）在六个构建脚本里
# 出现 50+ 次，而且全是"路径 + tarball 名 + prefix"这种**必须一致**的硬编码。
# 换基座镜像时 python 次版本会变（rc2 是 3.12.13，v0.30.0 是 3.12.16），
# 漏改任何一处都会得到一个"编出来了但挂不上/挂错了"的产物 —— 而且不报错。
#
# ★ 默认值保持 3.12.13：不设变量时，六个脚本的行为与改造前**逐字相同**
#   （现有产物 md5 68cfbe78… 就是这条默认路径编出来的）。
#
# 用法（以新镜像 v0.30.0 为例，它的 python 是 3.12.16）：
#   PGO_PYVER=3.12.16 PGO_FORCE=1 bash build_scripts/00_ensure_pgo.sh
#
# 变量：
#   PGO_PYVER   完整次版本号，如 3.12.13。**唯一需要改的那个**。
#   PGO_PYXY    主.次（3.12），用于 libpython3.12.so 这类文件名 —— 由上面推出。
#   PGO_PYDIR   镜像内安装前缀 /usr/local/python<PGO_PYVER>，由上面推出。
# =============================================================================

PGO_PYVER="${PGO_PYVER:-3.12.13}"
PGO_PYXY="${PGO_PYVER%.*}"
PGO_PYDIR="/usr/local/python${PGO_PYVER}"

case "$PGO_PYVER" in
  [0-9]*.[0-9]*.[0-9]*) ;;
  *) echo "[pyver] FATAL: PGO_PYVER=$PGO_PYVER 不是 x.y.z 形式" >&2; return 1 2>/dev/null || exit 1 ;;
esac

export PGO_PYVER PGO_PYXY PGO_PYDIR
