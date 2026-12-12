#!/usr/bin/env bash
# ==============================================================================
# ZeoHGE (HGE-Former) 主训练环境快速初始化脚本（Google Colab / Linux）
# 功能：
#   1. 保留 Colab 原生匹配 CUDA 的 PyTorch，快速安装 PyTorch Geometric 及依赖
#   2. 安装 pymatgen、ase、rdkit、lmdb、xgboost、umap-learn 等核心科学计算包
#   3. 安装开源中文字体 Noto Serif CJK SC 与 Liberation Serif，刷新 Matplotlib 字体缓存
#   4. 可编辑安装当前仓库包 zeohge (pip install --no-deps -e .)
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
FONT_DIR="${FONT_CACHE_DIR:-/usr/local/share/fonts/zeohge}"

echo "[ZeoHGE] 开始初始化主训练环境..."
START_TS=$(date +%s)

# 1. 检测现有 Python 与 PyTorch / CUDA 版本（不覆盖 Colab 原生 CUDA PyTorch）
PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
    echo "[ERROR] 未找到 ${PYTHON_BIN}，请确认 Python 环境正常。" >&2
    exit 1
fi

TORCH_INFO=$("${PYTHON_BIN}" - <<'PY'
try:
    import torch
    v = torch.__version__.split("+")[0]
    cuda = torch.version.cuda
    cuda_tag = "cu" + cuda.replace(".", "") if cuda else "cpu"
    print(f"{v}|{cuda_tag}|{torch.cuda.is_available()}")
except Exception:
    print("NONE|cpu|False")
PY
)
IFS="|" read -r TORCH_VER CUDA_TAG CUDA_AVAIL <<< "${TORCH_INFO}"
echo "[ZeoHGE] 检测到 PyTorch=${TORCH_VER}, CUDA_TAG=${CUDA_TAG}, GPU可用=${CUDA_AVAIL}"

if [ "${TORCH_VER}" = "NONE" ]; then
    echo "[ZeoHGE] 当前环境未预装 PyTorch，正在安装默认 PyTorch..."
    "${PYTHON_BIN}" -m pip install -q --upgrade pip
    "${PYTHON_BIN}" -m pip install -q torch
    TORCH_VER=$("${PYTHON_BIN}" -c "import torch; print(torch.__version__.split('+')[0])")
    CUDA_TAG=$("${PYTHON_BIN}" -c "import torch; c=torch.version.cuda; print('cu'+c.replace('.','') if c else 'cpu')")
fi

# 2. 安装 PyTorch Geometric 与核心化学/材料/绘图依赖
echo "[ZeoHGE] 安装 PyTorch Geometric 与核心依赖..."
"${PYTHON_BIN}" -m pip install -q \
    torch-geometric \
    pymatgen \
    ase \
    rdkit \
    lmdb \
    pyarrow \
    pyyaml \
    xgboost \
    umap-learn \
    scikit-learn \
    scipy \
    pandas \
    matplotlib \
    seaborn \
    openpyxl \
    tqdm \
    requests \
    nbformat

# 尝试安装与当前 PyTorch/CUDA 版本匹配的可选 PyG 加速扩展（不阻塞主流程）
PYG_WHEEL_URL="https://data.pyg.org/whl/torch-${TORCH_VER}+${CUDA_TAG}.html"
echo "[ZeoHGE] 尝试补充可选 PyG 加速轮子 (${PYG_WHEEL_URL})..."
if ! "${PYTHON_BIN}" -m pip install -q --no-cache-dir torch-scatter torch-sparse -f "${PYG_WHEEL_URL}" 2>/dev/null; then
    echo "[ZeoHGE] 提示：未匹配到预编译 torch-scatter/torch-sparse 轮子，PyG 2.4+ 将使用原生 PyTorch 算子运行。"
fi

# 3. 安装开源宋体 Noto Serif CJK SC 与 Times 兼容西文字体
echo "[ZeoHGE] 配置《中国科学：技术科学》出版级中英文字体（Noto Serif CJK SC）..."
mkdir -p "${FONT_DIR}"

if command -v apt-get >/dev/null 2>&1; then
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq || true
    apt-get install -y -qq fontconfig fonts-noto-cjk fonts-liberation >/dev/null 2>&1 || true
fi

# 直接确保独立简体思源宋体 OTF 存在（系统 fonts-noto-cjk 的 .ttc 集合文件会被 Matplotlib 仅索引至 0 号 JP 字面）
if [ ! -s "${FONT_DIR}/NotoSerifCJKsc-Regular.otf" ]; then
    echo "[ZeoHGE] 正在下载独立简体思源宋体 NotoSerifCJKsc OTF 至 ${FONT_DIR}..."
    NOTO_BASE="https://github.com/notofonts/noto-cjk/raw/main/Serif/OTF/SimplifiedChinese"
    curl -fsSL "${NOTO_BASE}/NotoSerifCJKsc-Regular.otf" -o "${FONT_DIR}/NotoSerifCJKsc-Regular.otf" || true
    curl -fsSL "${NOTO_BASE}/NotoSerifCJKsc-Bold.otf" -o "${FONT_DIR}/NotoSerifCJKsc-Bold.otf" || true
fi

if command -v fc-cache >/dev/null 2>&1; then
    fc-cache -f "${FONT_DIR}" >/dev/null 2>&1 || fc-cache -f >/dev/null 2>&1 || true
fi

# 清除 Matplotlib 旧字体缓存，确保立即识别新增字体
rm -f "${HOME}/.cache/matplotlib"/fontlist-*.json 2>/dev/null || true

# 4. 以可编辑模式安装当前 zeohge 包
if [ -f "${REPO_ROOT}/pyproject.toml" ]; then
    echo "[ZeoHGE] 可编辑安装本地 zeohge 包 (${REPO_ROOT})..."
    "${PYTHON_BIN}" -m pip install -q --no-deps --no-build-isolation -e "${REPO_ROOT}"
fi

# 5. 快速自检核心导入
"${PYTHON_BIN}" - <<'PY'
import torch, torch_geometric, pymatgen, ase, rdkit, lmdb, yaml, xgboost, matplotlib
print(
    f"[ZeoHGE] 导入校验通过: torch={torch.__version__}, "
    f"pyg={torch_geometric.__version__}, rdkit={rdkit.__version__}, "
    f"lmdb={lmdb.__version__}, mpl={matplotlib.__version__}"
)
PY

END_TS=$(date +%s)
echo "[ZeoHGE] 主环境初始化完成，耗时 $((END_TS - START_TS)) 秒。"
