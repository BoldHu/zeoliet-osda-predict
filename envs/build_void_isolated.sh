#!/usr/bin/env bash
# ==============================================================================
# ZeoHGE 独立 VOID + Voro++ + Zeo++ 隔离环境一键构建与云盘打包脚本
# 设计原则：
#   - 严禁将 VOID 及其旧版 C++/Cython/NetworkX 依赖混入 Colab 主 PyTorch 环境
#   - 下载单文件 micromamba，在 /opt/envs/void_env 创建独立 Python 3.8 环境
#   - 通过 conda-forge 预编译 zeopp-lsmo + 源码编译 Voro++/Zeo++ Cython 封装 + learningmatter-mit/VOID
#   - 完成后原子打包至 /content/drive/MyDrive/Zeolite_OSDA_Project/envs/void_env_py38.tar.gz
# ==============================================================================
set -euo pipefail
trap 'echo "[VOID-Build][ERROR] 第 ${LINENO} 行执行失败 (exit=$?): ${BASH_COMMAND}" >&2' ERR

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
    echo "[VOID-Build] 安装系统编译依赖 (build-essential, cmake, git, bzip2)..."
    apt-get update -qq
    apt-get install -y -qq \
        build-essential cmake git curl wget bzip2 ca-certificates \
        zlib1g-dev libffi-dev pkg-config >/dev/null
fi

# 2. 下载单文件 micromamba（无需修改 .bashrc 或重启 Shell）
if [ ! -x "${MAMBA_BIN}" ]; then
    echo "[VOID-Build] 下载单文件 micromamba 至 ${MAMBA_BIN}..."
    mkdir -p /usr/local/bin
    if ! (curl -fsSL "https://micro.mamba.pm/api/micromamba/linux-64/latest" \
        | tar -xj -C /usr/local/bin --strip-components=1 bin/micromamba); then
        echo "[VOID-Build] micro.mamba.pm 下载失败，切换至 GitHub Releases 直链..."
        curl -fsSL "https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64" \
            -o "${MAMBA_BIN}"
    fi
    chmod +x "${MAMBA_BIN}"
fi
echo "[VOID-Build] micromamba 版本: $("${MAMBA_BIN}" --version)"

# 3. 创建独立低版本 Python 3.8 环境（采用可解兼容区间，避免过度死锁版本导致求解失败）
rm -rf "${ENV_PREFIX}"
mkdir -p "$(dirname "${ENV_PREFIX}")"

echo "[VOID-Build] 使用 micromamba 创建 Python 3.8 隔离环境..."
"${MAMBA_BIN}" create -y -p "${ENV_PREFIX}" -c conda-forge --override-channels \
    python=3.8 \
    pip \
    "setuptools<70" \
    wheel \
    "cython<3" \
    "numpy>=1.21,<1.25" \
    scipy \
    pandas \
    "networkx<3.2" \
    scikit-learn \
    pymatgen \
    ase \
    pyyaml \
    tqdm

# 3b. 优先从 conda-forge 安装预编译 zeopp-lsmo（内置 Voro++ 与 Zeo++ network 二进制）
echo "[VOID-Build] 从 conda-forge 安装预编译 zeopp-lsmo (Zeo++ network)..."
if "${MAMBA_BIN}" install -y -p "${ENV_PREFIX}" -c conda-forge --override-channels zeopp-lsmo; then
    echo "[VOID-Build] conda-forge zeopp-lsmo 安装成功。"
else
    echo "[VOID-Build] 提示：conda-forge zeopp-lsmo 暂不可用，后续将自动从源码编译 Voro++ 与 Zeo++。"
fi

# 3c. 安装 RDKit（优先 conda-forge，次选 pip wheel）
echo "[VOID-Build] 在隔离环境内安装 RDKit..."
if ! "${MAMBA_BIN}" install -y -p "${ENV_PREFIX}" -c conda-forge --override-channels rdkit; then
    echo "[VOID-Build] conda-forge rdkit 回退至 pip wheel..."
    "${ENV_PREFIX}/bin/pip" install -q --no-cache-dir rdkit || \
        "${ENV_PREFIX}/bin/pip" install -q --no-cache-dir rdkit-pypi || true
fi

export PATH="${ENV_PREFIX}/bin:${PATH}"
export CPATH="${ENV_PREFIX}/include:${CPATH:-}"
export LIBRARY_PATH="${ENV_PREFIX}/lib:${LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="${ENV_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"

# 4. 源码编译 Voro++（启用 -fPIC，供 Zeo++ C++ 库与 Cython 封装链接）
echo "[VOID-Build] 下载并编译 Voro++ (-fPIC)..."
cd "${BUILD_DIR}"
VORO_SRC_DIR=""
if git clone --depth 1 https://github.com/chr1shr/voro.git "${BUILD_DIR}/voro++-src"; then
    VORO_SRC_DIR="${BUILD_DIR}/voro++-src"
elif curl -fsSL "https://math.lbl.gov/voro++/download/source/voro++-0.4.6.tar.gz" -o voro++.tar.gz; then
    tar -xzf voro++.tar.gz
    VORO_SRC_DIR="$(find "${BUILD_DIR}" -maxdepth 1 -type d -name 'voro++*' | head -n 1)"
fi

if [ -n "${VORO_SRC_DIR}" ] && [ -d "${VORO_SRC_DIR}" ]; then
    cd "${VORO_SRC_DIR}"
    sed -i 's|^PREFIX=.*|PREFIX='"${ENV_PREFIX}"'|' config.mk || true
    sed -i 's|^CFLAGS=.*|CFLAGS=-Wall -O3 -fPIC -std=gnu++11|' config.mk || true
    if make -j"${NPROC}" CXX="g++" CFLAGS="-Wall -O3 -fPIC -std=gnu++11" && make install PREFIX="${ENV_PREFIX}"; then
        echo "[VOID-Build] Voro++ 源码编译安装完成。"
    else
        echo "[VOID-Build] 提示：Voro++ 源码编译遇到编译器差异，继续检测 zeopp-lsmo 预编译二进制..."
    fi
fi

# 5. 编译 Zeo++ network（如 conda-forge 未提供）及可选 Zeo++ Cython 封装 (pyzeo/zeo)
echo "[VOID-Build] 配置 Zeo++ network 与 Python Cython 接口..."
cd "${BUILD_DIR}"
ZEO_SRC_DIR=""
if git clone --depth 1 https://github.com/richardjgowers/zeoplusplus.git "${BUILD_DIR}/zeo++-src"; then
    ZEO_SRC_DIR="${BUILD_DIR}/zeo++-src"
elif git clone --depth 1 https://github.com/lsmo-epfl/zeopp-lsmo.git "${BUILD_DIR}/zeo++-src"; then
    ZEO_SRC_DIR="${BUILD_DIR}/zeo++-src"
elif curl -fsSL "http://www.zeoplusplus.org/zeo++-0.3.tar.gz" -o zeo++.tar.gz; then
    tar -xzf zeo++.tar.gz
    ZEO_SRC_DIR="$(find "${BUILD_DIR}" -maxdepth 1 -type d -name 'zeo++*' | head -n 1)"
fi

if [ -n "${ZEO_SRC_DIR}" ] && [ -d "${ZEO_SRC_DIR}" ]; then
    cd "${ZEO_SRC_DIR}"

    # 针对高版本 GCC (10/11/12/13+) 自动修补 Zeo++ Makefile
    if [ -f "${ZEO_SRC_DIR}/Makefile" ]; then
        "${ENV_PREFIX}/bin/python" - <<PY
from pathlib import Path
import re

mk = Path("${ZEO_SRC_DIR}/Makefile")
text = mk.read_text(encoding="utf-8", errors="ignore")
compat_flags = (
    "-O3 -fPIC -std=gnu++11 -fpermissive "
    "-Wno-deprecated-declarations -Wno-narrowing "
    "-I${ENV_PREFIX}/include -I${ENV_PREFIX}/include/voro++"
)
if re.search(r"^CC\s*=", text, flags=re.M):
    text = re.sub(r"^CC\s*=.*$", "CC = g++", text, flags=re.M)
if re.search(r"^CFLAGS\s*=", text, flags=re.M):
    text = re.sub(r"^CFLAGS\s*=.*$", f"CFLAGS = {compat_flags}", text, flags=re.M)
else:
    text = f"CFLAGS = {compat_flags}\n" + text

text = text.replace("-Ivoro++/src", "-I${ENV_PREFIX}/include/voro++")
text = text.replace("-Lvoro++/src", "-L${ENV_PREFIX}/lib")
mk.write_text(text, encoding="utf-8")
print("[VOID-Build] 已完成 Zeo++ Makefile 高版本 GCC 兼容修补。")
PY
    fi

    # 若尚未通过 zeopp-lsmo 获得 network 二进制，则源码编译安装 network
    if [ ! -x "${ENV_PREFIX}/bin/network" ]; then
        echo "[VOID-Build] 正在从源码编译 Zeo++ network..."
        if [ -d "${ZEO_SRC_DIR}/voro++/src" ]; then
            make -C "${ZEO_SRC_DIR}/voro++/src" -j"${NPROC}" CXX="g++" CFLAGS="-O3 -fPIC -std=gnu++11 -fpermissive" || true
        fi
        make -j"${NPROC}" network
        install -m 755 "${ZEO_SRC_DIR}/network" "${ENV_PREFIX}/bin/network"
    fi

    # 尝试编译 Zeo++ Cython Python 绑定（VOID VoronoiSampler 依赖，失败时自动尝试 pyzeo 兜底）
    if [ -d "${ZEO_SRC_DIR}/cython_wrapper" ]; then
        echo "[VOID-Build] 尝试编译 Zeo++ Cython 绑定..."
        (
            cd "${ZEO_SRC_DIR}"
            make -j"${NPROC}" libzeo++.a 2>/dev/null || make -j"${NPROC}" dylib 2>/dev/null || true
            cd "${ZEO_SRC_DIR}/cython_wrapper"
            if [ -f "setup_alt.py" ]; then
                "${ENV_PREFIX}/bin/python" setup_alt.py build_ext --inplace && \
                    "${ENV_PREFIX}/bin/python" setup_alt.py install || true
            elif [ -f "setup.py" ]; then
                "${ENV_PREFIX}/bin/pip" install -q --no-build-isolation --no-deps . || true
            fi
        ) || true
    fi
fi

if [ ! -x "${ENV_PREFIX}/bin/network" ]; then
    echo "[VOID-Build][ERROR] 未能安装 Zeo++ network 二进制（conda-forge 与源码编译均失败）。" >&2
    exit 1
fi
ln -sf "${ENV_PREFIX}/bin/network" "${ENV_PREFIX}/bin/zeo++"
echo "[VOID-Build] Zeo++ network 二进制已就绪: ${ENV_PREFIX}/bin/network"

# 若 Cython zeo 绑定尚未导入成功，尝试安装轻量 pyzeo 补充
if ! "${ENV_PREFIX}/bin/python" -c "import zeo" >/dev/null 2>&1; then
    "${ENV_PREFIX}/bin/pip" install -q --no-cache-dir pyzeo 2>/dev/null || true
fi

# 6. 克隆并安装 learningmatter-mit/VOID
echo "[VOID-Build] 克隆并安装 learningmatter-mit/VOID..."
VOID_SRC_DIR="${ENV_PREFIX}/src/VOID"
mkdir -p "$(dirname "${VOID_SRC_DIR}")"
rm -rf "${VOID_SRC_DIR}"
git clone --depth 1 https://github.com/learningmatter-mit/VOID.git "${VOID_SRC_DIR}"
cd "${VOID_SRC_DIR}"

# 过滤掉 torch / tensorflow / jax，仅安装纯 Python 轻量依赖
if [ -f "requirements.txt" ]; then
    grep -viE '^(torch|tensorflow|jax|zeo|voro)' requirements.txt > /tmp/void_req_clean.txt || true
    if [ -s /tmp/void_req_clean.txt ]; then
        "${ENV_PREFIX}/bin/pip" install -q --no-cache-dir -r /tmp/void_req_clean.txt || true
    fi
fi

if [ -f "setup.py" ] || [ -f "pyproject.toml" ]; then
    "${ENV_PREFIX}/bin/pip" install -q --no-build-isolation --no-deps . || \
        "${ENV_PREFIX}/bin/pip" install -q --no-build-isolation . || true
fi

# 若 VOID 仓库未通过 setup.py 注册至 site-packages，自动写入 .pth 确保 import void 可用
"${ENV_PREFIX}/bin/python" - <<PY
import site
from pathlib import Path

try:
    import void  # noqa: F401
except Exception:
    sp = Path(site.getsitepackages()[0])
    pth = sp / "zeohge_void_src.pth"
    pth.write_text("${VOID_SRC_DIR}\n", encoding="utf-8")
    print(f"[VOID-Build] 已注册 VOID 源码路径至 {pth}")
PY

# 7. 隔离环境自检（严禁包含 torch）
echo "[VOID-Build] 执行隔离环境自检..."
"${ENV_PREFIX}/bin/python" - <<'PY'
import sys, shutil
from importlib import metadata
import numpy, scipy, networkx, pymatgen, ase
import pymatgen.core as pmg_core

try:
    pmg_ver = getattr(pmg_core, "__version__", None) or metadata.version("pymatgen")
except Exception:
    pmg_ver = "installed"

print("[VOID-Build] Python:", sys.version.split()[0])
print("[VOID-Build] numpy/pymatgen/networkx:", numpy.__version__, pmg_ver, networkx.__version__)
print("[VOID-Build] Zeo++ network:", shutil.which("network"))
assert shutil.which("network") is not None, "未找到 Zeo++ network 可执行文件！"
try:
    import rdkit
    print("[VOID-Build] RDKit:", rdkit.__version__)
except Exception as exc:
    print("[WARN] RDKit 导入提示:", exc)
try:
    import void
    print("[VOID-Build] VOID 模块导入成功:", getattr(void, "__file__", "namespace"))
except Exception as exc:
    print("[WARN] VOID 顶层包名导入提示（将由 run_void_worker 兼容调用）:", exc)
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
