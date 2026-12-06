#!/usr/bin/env bash
# ==============================================================================
# ZeoHGE 独立 VOID + Voro++ + Zeo++ 隔离环境一键构建与云盘打包脚本
# 设计原则：
#   - 严禁将 VOID 及其旧版 C++/Cython/NetworkX 依赖混入 Colab 主 PyTorch 环境
#   - 下载单文件 micromamba，在 /opt/envs/void_env 创建独立 Python 3.8 环境
#   - 编译安装 Voro++ 0.4.6、Zeo++ 0.3（含高版本 GCC Makefile 兼容修正）及 learningmatter-mit/VOID
#   - 完成后原子打包至 /content/drive/MyDrive/Zeolite_OSDA_Project/envs/void_env_py38.tar.gz
# ==============================================================================
set -euo pipefail

FORCE_REBUILD=0
for arg in "$@"; do
    case "${arg}" in
        --force) FORCE_REBUILD=1 ;;
        *) echo "[WARN] 忽略未知参数: ${arg}" ;;
    esac
done

DRIVE_ROOT="${DRIVE_ROOT:-/content/drive/MyDrive/Zeolite_OSDA_Project}"
ENV_PREFIX="${VOID_ENV_DIR:-/opt/envs/void_env}"
TARGET_TAR="${DRIVE_ROOT}/envs/void_env_py38.tar.gz"
BUILD_DIR="/tmp/void_isolated_build"
MAMBA_BIN="/usr/local/bin/micromamba"
NPROC="$(nproc 2>/dev/null || echo 2)"

if [ "${FORCE_REBUILD}" -eq 0 ] && [ -f "${TARGET_TAR}" ]; then
    echo "[VOID-Build] 检测到云盘已存在缓存包: ${TARGET_TAR}"
    echo "[VOID-Build] 请直接运行 bash envs/restore_cached_envs.sh（如需强制重编请加 --force）。"
    exit 0
fi

START_TS=$(date +%s)
echo "[VOID-Build] 开始构建独立 VOID 隔离环境 (${ENV_PREFIX})..."

# 1. 安装基础编译工具链
if command -v apt-get >/dev/null 2>&1; then
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq
    apt-get install -y -qq \
        build-essential cmake git curl wget bzip2 ca-certificates \
        zlib1g-dev libffi-dev pkg-config >/dev/null
fi

# 2. 下载单文件 micromamba（无需修改 .bashrc 或重启 Shell）
if [ ! -x "${MAMBA_BIN}" ]; then
    echo "[VOID-Build] 下载单文件 micromamba 至 ${MAMBA_BIN}..."
    mkdir -p /usr/local/bin
    curl -Ls "https://micro.mamba.pm/api/micromamba/linux-64/latest" \
        | tar -xvj -C /usr/local/bin --strip-components=1 bin/micromamba
    chmod +x "${MAMBA_BIN}"
fi

# 3. 创建独立低版本 Python 3.8 环境（零 PyTorch 依赖，完全解耦）
rm -rf "${ENV_PREFIX}"
mkdir -p "$(dirname "${ENV_PREFIX}")"

echo "[VOID-Build] 使用 micromamba 创建 Python 3.8 隔离环境..."
"${MAMBA_BIN}" create -y -p "${ENV_PREFIX}" -c conda-forge --override-channels \
    python=3.8 \
    pip \
    setuptools=65.5.0 \
    wheel \
    cython=0.29.36 \
    numpy=1.22.4 \
    scipy=1.8.1 \
    pandas=1.5.3 \
    networkx=2.8.8 \
    scikit-learn=1.1.3 \
    pymatgen=2022.5.26 \
    ase=3.22.1 \
    rdkit \
    pyyaml \
    tqdm

export PATH="${ENV_PREFIX}/bin:${PATH}"
export CPATH="${ENV_PREFIX}/include:${CPATH:-}"
export LIBRARY_PATH="${ENV_PREFIX}/lib:${LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="${ENV_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"

# 4. 编译安装 Voro++ 0.4.6（启用 -fPIC 供后续 Zeo++ 静态/动态链接）
echo "[VOID-Build] 下载并编译 Voro++ 0.4.6..."
cd "${BUILD_DIR}"
if curl -fsSL "https://math.lbl.gov/voro++/download/source/voro++-0.4.6.tar.gz" -o voro++.tar.gz; then
    tar -xzf voro++.tar.gz
    VORO_SRC_DIR="$(find "${BUILD_DIR}" -maxdepth 1 -type d -name 'voro++*' | head -n 1)"
else
    echo "[VOID-Build] 主站下载失败，切换至 GitHub 镜像 chr1shr/voro..."
    git clone --depth 1 https://github.com/chr1shr/voro.git "${BUILD_DIR}/voro++-src"
    VORO_SRC_DIR="${BUILD_DIR}/voro++-src"
fi

cd "${VORO_SRC_DIR}"
sed -i 's|^PREFIX=.*|PREFIX='"${ENV_PREFIX}"'|' config.mk || true
sed -i 's|^CFLAGS=.*|CFLAGS=-Wall -ansi -pedantic -O3 -fPIC|' config.mk || true
make -j"${NPROC}"
make install PREFIX="${ENV_PREFIX}"

# 5. 编译安装 Zeo++ 0.3（含高版本 GCC 10/11/12+ Makefile 兼容修正）
echo "[VOID-Build] 下载并编译 Zeo++ 0.3（应用高版本 GCC 兼容补丁）..."
cd "${BUILD_DIR}"
if curl -fsSL "http://www.zeoplusplus.org/zeo++-0.3.tar.gz" -o zeo++.tar.gz; then
    tar -xzf zeo++.tar.gz
    ZEO_SRC_DIR="$(find "${BUILD_DIR}" -maxdepth 1 -type d -name 'zeo++*' | head -n 1)"
else
    echo "[VOID-Build] 主站下载失败，尝试从备用镜像拉取 Zeo++..."
    git clone --depth 1 https://github.com/zeoplusplus/zeo_plus_plus.git "${BUILD_DIR}/zeo++-0.3"
    ZEO_SRC_DIR="${BUILD_DIR}/zeo++-0.3"
fi

cd "${ZEO_SRC_DIR}"

# 若源码内置 voro++ 子目录，先对其启用 -fPIC 并编译，避免链接符号错位
if [ -d "${ZEO_SRC_DIR}/voro++/src" ]; then
    echo "[VOID-Build] 编译 Zeo++ 内置 voro++ 组件 (-fPIC)..."
    "${ENV_PREFIX}/bin/python" - <<'PY'
from pathlib import Path
for fname in ["voro++/config.mk", "voro++/src/Makefile"]:
    p = Path(fname)
    if p.exists():
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if "-fPIC" not in txt:
            txt = txt.replace("-O3", "-O3 -fPIC")
        txt = txt.replace("-ansi -pedantic", "-std=gnu++11 -fpermissive")
        p.write_text(txt, encoding="utf-8")
PY
    make -C "${ZEO_SRC_DIR}/voro++/src" -j"${NPROC}" CXX="g++" CFLAGS="-O3 -fPIC -std=gnu++11 -fpermissive"
fi

# 高版本 GCC (10/11/12+) Zeo++ Makefile 兼容修正：
#   - 强制使用 g++ 与 -std=gnu++11 -fpermissive -fPIC -O3
#   - 屏蔽旧代码窄化转换与过时声明告警错误
#   - 确保 -I${ENV_PREFIX}/include 与 -L${ENV_PREFIX}/lib 可用
"${ENV_PREFIX}/bin/python" - <<PY
from pathlib import Path
import re

mk = Path("${ZEO_SRC_DIR}/Makefile")
text = mk.read_text(encoding="utf-8", errors="ignore")

compat_flags = "-O3 -fPIC -std=gnu++11 -fpermissive -Wno-deprecated-declarations -Wno-narrowing -I${ENV_PREFIX}/include"
if re.search(r"^CC\s*=", text, flags=re.M):
    text = re.sub(r"^CC\s*=.*$", "CC = g++", text, flags=re.M)
if re.search(r"^CFLAGS\s*=", text, flags=re.M):
    text = re.sub(r"^CFLAGS\s*=.*$", f"CFLAGS = {compat_flags}", text, flags=re.M)
else:
    text = f"CFLAGS = {compat_flags}\n" + text

# 若 Zeo++ 不含内置 voro++，回退到已安装的 ${ENV_PREFIX} Voro++ 路径
if not Path("${ZEO_SRC_DIR}/voro++/src/libvoro++.a").exists():
    text = text.replace("-Ivoro++/src", "-I${ENV_PREFIX}/include/voro++")
    text = text.replace("-Lvoro++/src", "-L${ENV_PREFIX}/lib")

mk.write_text(text, encoding="utf-8")
print("[VOID-Build] 已完成 Zeo++ Makefile 高版本 GCC 兼容修补。")
PY

make -j"${NPROC}" network
install -m 755 "${ZEO_SRC_DIR}/network" "${ENV_PREFIX}/bin/network"
ln -sf "${ENV_PREFIX}/bin/network" "${ENV_PREFIX}/bin/zeo++"
echo "[VOID-Build] Zeo++ network 二进制已安装至 ${ENV_PREFIX}/bin/network"

# 6. 克隆并安装 learningmatter-mit/VOID
echo "[VOID-Build] 克隆并安装 learningmatter-mit/VOID..."
cd "${BUILD_DIR}"
git clone --depth 1 https://github.com/learningmatter-mit/VOID.git "${BUILD_DIR}/VOID"
cd "${BUILD_DIR}/VOID"

# 如存在 requirements.txt，先过滤掉 torch / 冲突版本并安装纯 Python 依赖
if [ -f "requirements.txt" ]; then
    grep -viE '^(torch|tensorflow|jax)' requirements.txt > /tmp/void_req_clean.txt || true
    "${ENV_PREFIX}/bin/pip" install -q --no-cache-dir -r /tmp/void_req_clean.txt || true
fi

"${ENV_PREFIX}/bin/pip" install -q --no-build-isolation --no-deps . || \
    "${ENV_PREFIX}/bin/pip" install -q --no-build-isolation .

# 7. 隔离环境自检（严禁包含 torch）
echo "[VOID-Build] 执行隔离环境自检..."
"${ENV_PREFIX}/bin/python" - <<'PY'
import sys, shutil
import numpy, scipy, networkx, pymatgen, ase
print("[VOID-Build] Python:", sys.version.split()[0])
print("[VOID-Build] numpy/pymatgen/networkx:", numpy.__version__, pymatgen.__version__, networkx.__version__)
print("[VOID-Build] Zeo++ network:", shutil.which("network"))
try:
    import void
    print("[VOID-Build] VOID 模块导入成功:", getattr(void, "__file__", "namespace"))
except Exception as exc:
    print("[WARN] VOID 顶层包名导入提示:", exc)
try:
    import torch  # noqa: F401
    raise RuntimeError("隔离环境内不应存在 torch！")
except ImportError:
    print("[VOID-Build] 确认隔离环境零 PyTorch 冲突。")
PY

# 清理编译缓存与临时目录以缩减打包体积
"${MAMBA_BIN}" clean -a -y >/dev/null 2>&1 || true
find "${ENV_PREFIX}" -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
find "${ENV_PREFIX}" -name "*.a" -path "*/test*" -delete 2>/dev/null || true
rm -rf "${BUILD_DIR}"

# 8. 原子打包至 Google Drive 云盘缓存目录
mkdir -p "$(dirname "${TARGET_TAR}")"
TMP_TAR="${TARGET_TAR}.tmp.$$"
echo "[VOID-Build] 正在打包 ${ENV_PREFIX} -> ${TARGET_TAR}..."
tar -czf "${TMP_TAR}" -C "$(dirname "${ENV_PREFIX}")" "$(basename "${ENV_PREFIX}")"
mv -f "${TMP_TAR}" "${TARGET_TAR}"

SIZE_MB=$(du -m "${TARGET_TAR}" | awk '{print $1}')
END_TS=$(date +%s)
echo "[VOID-Build] 构建与云盘持久化完成！压缩包大小: ${SIZE_MB} MB，总耗时: $((END_TS - START_TS)) 秒。"
