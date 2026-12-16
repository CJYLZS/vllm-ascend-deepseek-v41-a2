#!/bin/bash
# 下载 CPython 3.12.13 源码（容器内 /work/src）
# 主源：华为云镜像（国内快）；交叉校验源：阿里云镜像
# 期望 sha256（官方 3.12.13 tarball）在下载后由两镜像互相印证
#
# 环境变量：
#   PGO_FORCE=1     强制重新下载/解压（丢弃增量状态；日常续编**不要**用它）
#   INSECURE_TLS=1  给 curl 加 -k（跳过 TLS 证书校验）。**仅限内网自签证书/中间盒**，
#                   默认关、公网别开 —— 见 00_ensure_pgo.sh 头部同一段说明。
#                   注意：完整性仍由下面的**双源 sha256 交叉校验**保证，-k 只影响传输层。
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/pyver.sh"
cd /work/src

URL_HUAWEI="https://mirrors.huaweicloud.com/python/${PGO_PYVER}/Python-${PGO_PYVER}.tgz"
URL_ALIYUN="https://mirrors.aliyun.com/python-release/source/Python-${PGO_PYVER}.tgz"

# [TLS] 默认空 = 正常校验证书；只有显式 INSECURE_TLS=1 才降级。
CURL_TLS=""
[ "${INSECURE_TLS:-0}" = "1" ] && CURL_TLS="-k"

# [增量续编] 已有**可构建**的源码树就直接复用，否则每次跑 00_ensure_pgo.sh 都会
# rm -rf + 重新解压，把已编译的 .o / profile 数据全部作废（违背"尽量只编译一次"）。
# 判据取 Makefile + configure + pyconfig.h —— 后两者由 03_configure.sh 生成，
# 三者齐备即说明"已配置完成、可以继续 make"。
# 想彻底重编：PGO_FORCE=1（会让下面的解压分支重新展开源码树）。
if [ "${PGO_FORCE:-0}" != "1" ] \
   && [ -f cpython-${PGO_PYVER}/Makefile ] \
   && [ -f cpython-${PGO_PYVER}/configure ] \
   && [ -f cpython-${PGO_PYVER}/pyconfig.h ]; then
  echo "[0/4] 发现已配置的源码树 cpython-${PGO_PYVER}（Makefile+configure+pyconfig.h 齐备）"
  echo "      跳过下载/解压，保留增量状态（已编译的 .o 与 profile 数据不作废）"
  echo "      要彻底重编：PGO_FORCE=1 bash build_scripts/00_ensure_pgo.sh"
  exit 0
fi

# 之前 python.org 的残缺下载，直接丢弃（避免混淆）
rm -f Python-${PGO_PYVER}.tgz.part /work/src/Python-${PGO_PYVER}.tgz.tmp

echo "[1/4] 华为云下载（curl -C - 支持断点续传）"
for attempt in 1 2 3; do
    # shellcheck disable=SC2086  # $CURL_TLS 只在 INSECURE_TLS=1 时展开为 -k
    if curl $CURL_TLS -fSL -C - --retry 3 --retry-delay 2 --connect-timeout 15 \
            -o Python-${PGO_PYVER}.tgz "$URL_HUAWEI"; then
        break
    fi
    echo "  第 $attempt 次失败，重试 ..."
    sleep 2
done

echo "[2/4] 完整性校验"
ls -l Python-${PGO_PYVER}.tgz
SIZE=$(stat -c %s Python-${PGO_PYVER}.tgz)
echo "size_bytes=$SIZE"
# 期望 27262093 字节（华为云 Content-Length），容忍 0 差异
if [ "$SIZE" != "27262093" ]; then
    echo "!! 大小与镜像 Content-Length 不符，中止"
    exit 1
fi
tar -tzf Python-${PGO_PYVER}.tgz > /dev/null && echo "tar OK"

echo "[3/4] 交叉校验 sha256（阿里云同文件）"
# shellcheck disable=SC2086
curl $CURL_TLS -fSL -C - --retry 3 --connect-timeout 15 -o /tmp/Python-${PGO_PYVER}.aliyun.tgz "$URL_ALIYUN"
sha256sum Python-${PGO_PYVER}.tgz /tmp/Python-${PGO_PYVER}.aliyun.tgz | tee /work/logs/source_sha256.txt
if [ "$(sha256sum < Python-${PGO_PYVER}.tgz | cut -d' ' -f1)" != "$(sha256sum < /tmp/Python-${PGO_PYVER}.aliyun.tgz | cut -d' ' -f1)" ]; then
    echo "!! 两源 sha256 不一致，中止"
    exit 1
fi
echo "sha256 一致 -> OK"
rm -f /tmp/Python-${PGO_PYVER}.aliyun.tgz

echo "[4/4] 解压"
rm -rf cpython-${PGO_PYVER}
tar xzf Python-${PGO_PYVER}.tgz
mv Python-${PGO_PYVER} cpython-${PGO_PYVER}
ls -ld /work/src/cpython-${PGO_PYVER}
grep -E '^#define PY_(MAJOR|MINOR|MICRO)_VERSION|^#define PY_RELEASE_LEVEL|^#define PY_RELEASE_SERIAL' /work/src/cpython-${PGO_PYVER}/Include/patchlevel.h
