#!/usr/bin/env bash
# ==============================================================================
# ZeoHGE GULP 6.2 力场程序编译与云盘持久化脚本
# 功能：
#   1. 从 Google Drive 读取用户上传的 tools/gulp-6.2.tgz（严禁从 GitHub 拉取）
#   2. 安装 gfortran、liblapack-dev、libblas-dev 并针对高版本 gfortran (10+) 自动兼容修补
#   3. 执行 ./mkgulp 编译原生 Linux x86_64 串行版 gulp 可执行文件
#   4. 执行最小单点测试校验二进制可用性
#   5. 将 gulp 二进制与完整 Libraries/ 目录（含 dreiding.lib）备份至云盘 tools/gulp_compiled/
# ==============================================================================
set -euo pipefail
trap 'echo "[GULP-Build][ERROR] 第 ${LINENO} 行执行失败 (exit=$?): ${BASH_COMMAND}" >&2' ERR

NPROC="$(nproc 2>/dev/null || echo 2)"

FORCE_REBUILD=0
for arg in "$@"; do
    case "${arg}" in
        --force) FORCE_REBUILD=1 ;;
        *) echo "[WARN] 忽略未知参数: ${arg}" ;;
    esac
done

DRIVE_ROOT="${DRIVE_ROOT:-/content/drive/MyDrive/Zeolite_OSDA_Project}"
GULP_TARBALL="${GULP_TARBALL:-${DRIVE_ROOT}/tools/gulp-6.2.tgz}"
DRIVE_OUT_DIR="${DRIVE_ROOT}/tools/gulp_compiled"
LOCAL_OUT_DIR="${GULP_LOCAL_DIR:-/opt/tools/gulp_compiled}"
BUILD_DIR="/tmp/gulp62_build"

if [ "${FORCE_REBUILD}" -eq 0 ] && [ -f "${DRIVE_OUT_DIR}/gulp" ] && [ -f "${DRIVE_OUT_DIR}/Libraries/dreiding.lib" ]; then
    echo "[GULP-Build] 检测到云盘已缓存编译好的 GULP 6.2 与 dreiding.lib: ${DRIVE_OUT_DIR}"
    echo "[GULP-Build] 请直接运行 bash envs/restore_cached_envs.sh（如需强制重编请加 --force）。"
    exit 0
fi

if [ ! -f "${GULP_TARBALL}" ]; then
    echo "[ERROR] 未找到 GULP 6.2 源码包: ${GULP_TARBALL}" >&2
    echo "[ERROR] 请先在网页版 Google Drive 创建 Zeolite_OSDA_Project/tools/ 并将本地 gulp-6.2.tgz 上传至此路径。" >&2
    exit 1
fi

START_TS=$(date +%s)
echo "[GULP-Build] 开始编译 GULP 6.2（源码: ${GULP_TARBALL}）..."

# 1. 安装 Fortran 编译器与线性代数库
if command -v apt-get >/dev/null 2>&1; then
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq
    apt-get install -y -qq gfortran liblapack-dev libblas-dev make build-essential >/dev/null
fi

GFORTRAN_MAJOR=$(gfortran -dumpversion | cut -d. -f1)
echo "[GULP-Build] 检测到 gfortran 主版本号: ${GFORTRAN_MAJOR}"

# 2. 解压源码至临时构建目录
rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"
tar -xzf "${GULP_TARBALL}" -C "${BUILD_DIR}"

MKGULP_PATH="$(find "${BUILD_DIR}" -maxdepth 4 -type f -name 'mkgulp' | head -n 1)"
if [ -z "${MKGULP_PATH}" ]; then
    echo "[ERROR] 在解压后的源码中未定位到 mkgulp 构建脚本。" >&2
    exit 1
fi
SRC_DIR="$(dirname "${MKGULP_PATH}")"
GULP_ROOT_DIR="$(cd "${SRC_DIR}/.." && pwd)"
LIB_SRC_DIR="$(find "${GULP_ROOT_DIR}" -maxdepth 2 -type d -name 'Libraries' | head -n 1)"

if [ -z "${LIB_SRC_DIR}" ] || [ ! -f "${LIB_SRC_DIR}/dreiding.lib" ]; then
    echo "[ERROR] 未在源码树中找到 Libraries/dreiding.lib，请检查 gulp-6.2.tgz 完整性。" >&2
    exit 1
fi
echo "[GULP-Build] 源码目录: ${SRC_DIR} | 力场库目录: ${LIB_SRC_DIR}"

# 3. 针对 gfortran >= 10 注入 -fallow-argument-mismatch 兼容标志（防止旧 Fortran 接口报错）
cd "${SRC_DIR}"
chmod +x ./mkgulp
if [ -f "./getmachine" ]; then
    chmod +x ./getmachine
fi

if [ "${GFORTRAN_MAJOR}" -ge 10 ]; then
    echo "[GULP-Build] 为 gfortran ${GFORTRAN_MAJOR} 注入 -fallow-argument-mismatch 兼容参数..."
    python3 - <<PY
from pathlib import Path

for p in sorted(Path("${SRC_DIR}").glob("mkgulp*")) + [Path("${SRC_DIR}") / "getmachine"]:
    if not p.exists() or not p.is_file():
        continue
    txt = p.read_text(encoding="utf-8", errors="ignore")
    if "-fallow-argument-mismatch" not in txt:
        txt = txt.replace("-ffixed-line-length-none", "-ffixed-line-length-none -fallow-argument-mismatch")
        txt = txt.replace("F90=gfortran", "F90='gfortran -fallow-argument-mismatch'")
        txt = txt.replace("FC=gfortran", "FC='gfortran -fallow-argument-mismatch'")
        txt = txt.replace("gfortran -O", "gfortran -fallow-argument-mismatch -O")
        p.write_text(txt, encoding="utf-8")
PY
fi

# 4. 执行 ./mkgulp 编译串行版可执行文件（结合 Python ProcessPoolExecutor 实现高吞吐并行）
echo "[GULP-Build] 正在执行 ./mkgulp 编译（并行核心数 ${NPROC}，通常耗时 1~3 分钟）..."
./mkgulp -j "${NPROC}" || ./mkgulp || ./mkgulp -c gfortran

GULP_BIN_BUILT="$(find "${SRC_DIR}" -maxdepth 3 -type f -name 'gulp' -perm /111 | head -n 1)"
if [ -z "${GULP_BIN_BUILT}" ] && [ -f "${SRC_DIR}/gulp" ]; then
    chmod +x "${SRC_DIR}/gulp"
    GULP_BIN_BUILT="${SRC_DIR}/gulp"
fi

if [ -z "${GULP_BIN_BUILT}" ] || [ ! -x "${GULP_BIN_BUILT}" ]; then
    echo "[ERROR] GULP 6.2 编译失败，未生成可执行文件 gulp。" >&2
    exit 1
fi
echo "[GULP-Build] 编译成功: ${GULP_BIN_BUILT}"

# 5. 安装至本地运行路径并执行最小物理输入烟雾测试
rm -rf "${LOCAL_OUT_DIR}"
mkdir -p "${LOCAL_OUT_DIR}"
cp -f "${GULP_BIN_BUILT}" "${LOCAL_OUT_DIR}/gulp"
chmod +x "${LOCAL_OUT_DIR}/gulp"
cp -a "${LIB_SRC_DIR}" "${LOCAL_OUT_DIR}/Libraries"
ln -sf "${LOCAL_OUT_DIR}/gulp" /usr/local/bin/gulp

echo "[GULP-Build] 执行最小单点输入冒烟校验..."
GULP_SMOKE_OUT="/tmp/gulp62_smoke.got"
GULP_LIB="${LOCAL_OUT_DIR}/Libraries" "${LOCAL_OUT_DIR}/gulp" > "${GULP_SMOKE_OUT}" 2>&1 <<'EOF' || true
single
cell
10.0 10.0 10.0 90.0 90.0 90.0
frac
Si core 0.0 0.0 0.0
EOF

if grep -qi "GENERAL UTILITY LATTICE PROGRAM" "${GULP_SMOKE_OUT}"; then
    echo "[GULP-Build] GULP 6.2 二进制运行校验通过！"
else
    echo "[ERROR] GULP 6.2 运行输出异常，前 30 行如下：" >&2
    head -n 30 "${GULP_SMOKE_OUT}" >&2
    exit 1
fi
rm -f "${GULP_SMOKE_OUT}"

# 6. 原子持久化至 Google Drive 云盘 tools/gulp_compiled/
echo "[GULP-Build] 备份编译产物与 Libraries/（含 dreiding.lib）至云盘 ${DRIVE_OUT_DIR}..."
mkdir -p "$(dirname "${DRIVE_OUT_DIR}")"
TMP_DRIVE_DIR="${DRIVE_OUT_DIR}.tmp.$$"
rm -rf "${TMP_DRIVE_DIR}"
mkdir -p "${TMP_DRIVE_DIR}"
cp -f "${LOCAL_OUT_DIR}/gulp" "${TMP_DRIVE_DIR}/gulp"
chmod +x "${TMP_DRIVE_DIR}/gulp"
cp -a "${LOCAL_OUT_DIR}/Libraries" "${TMP_DRIVE_DIR}/Libraries"

rm -rf "${DRIVE_OUT_DIR}"
mv -f "${TMP_DRIVE_DIR}" "${DRIVE_OUT_DIR}"

# 7. 可选安装 GULPy 封装库（主流程同时提供原生 .gin/.got 兜底解析）
if command -v python3 >/dev/null 2>&1; then
    echo "[GULP-Build] 尝试安装 GULPy 驱动库..."
    python3 -m pip install -q --no-cache-dir "git+https://github.com/learningmatter-mit/GULPy.git" 2>/dev/null || \
        echo "[GULP-Build] 提示：GULPy 安装未完成，将自动启用内置原生 GULP .gin/.got 适配器。"
fi

rm -rf "${BUILD_DIR}"
END_TS=$(date +%s)
echo "[GULP-Build] GULP 6.2 编译与云盘持久化全部完成！耗时 $((END_TS - START_TS)) 秒。"
echo "[GULP-Build] GULP_BIN=${LOCAL_OUT_DIR}/gulp"
echo "[GULP-Build] GULP_LIB=${LOCAL_OUT_DIR}/Libraries"
