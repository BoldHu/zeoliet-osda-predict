#!/usr/bin/env bash
# ==============================================================================
# ZeoHGE 新开 Colab 会话一键恢复脚本（目标耗时 <= 15 秒）
# 功能：
#   1. 检测云盘 envs/void_env_py38.tar.gz 并快速解压至 /opt/envs/void_env
#   2. 检测云盘 tools/gulp_compiled/ 并高速拷贝至本地 /opt/tools/gulp_compiled/
#   3. 恢复可执行权限、软链接 /usr/local/bin/gulp，并导出 GULP_LIB / VOID_PYTHON 环境变量
# ==============================================================================
set -euo pipefail

FORCE_RESTORE=0
for arg in "$@"; do
    case "${arg}" in
        --force) FORCE_RESTORE=1 ;;
        *) echo "[WARN] 忽略未知参数: ${arg}" ;;
    esac
done

DRIVE_ROOT="${DRIVE_ROOT:-/content/drive/MyDrive/Zeolite_OSDA_Project}"
VOID_TAR="${DRIVE_ROOT}/envs/void_env_py38.tar.gz"
VOID_ENV_DIR="${VOID_ENV_DIR:-/opt/envs/void_env}"

DRIVE_GULP_DIR="${DRIVE_ROOT}/tools/gulp_compiled"
LOCAL_GULP_DIR="${GULP_LOCAL_DIR:-/opt/tools/gulp_compiled}"

START_TS=$(date +%s)
echo "[Restore] 开始从 Google Drive 恢复预编译隔离环境 (${DRIVE_ROOT})..."

VOID_OK=0
GULP_OK=0

# 1. 恢复独立 VOID Python 3.8 环境 (/opt/envs/void_env)
if [ "${FORCE_RESTORE}" -eq 0 ] && [ -x "${VOID_ENV_DIR}/bin/python" ] && [ -x "${VOID_ENV_DIR}/bin/network" ]; then
    echo "[Restore] /opt/envs/void_env 已就绪，跳过重复解压。"
    VOID_OK=1
elif [ -f "${VOID_TAR}" ]; then
    echo "[Restore] 正在解压 ${VOID_TAR} -> ${VOID_ENV_DIR}..."
    rm -rf "${VOID_ENV_DIR}"
    mkdir -p "$(dirname "${VOID_ENV_DIR}")"
    if command -v pigz >/dev/null 2>&1; then
        tar -I pigz -xf "${VOID_TAR}" -C "$(dirname "${VOID_ENV_DIR}")"
    else
        tar -xzf "${VOID_TAR}" -C "$(dirname "${VOID_ENV_DIR}")"
    fi
    chmod +x "${VOID_ENV_DIR}/bin/"* 2>/dev/null || true
    if [ -x "${VOID_ENV_DIR}/bin/python" ]; then
        VOID_PY_VER=$("${VOID_ENV_DIR}/bin/python" --version 2>&1)
        echo "[Restore] VOID 隔离环境恢复成功: ${VOID_PY_VER}"
        VOID_OK=1
    else
        echo "[ERROR] 解压后未发现 ${VOID_ENV_DIR}/bin/python，请检查缓存包。" >&2
    fi
else
    echo "[WARN] 云盘尚未缓存 VOID 环境包 (${VOID_TAR})，首次请运行: bash envs/build_void_isolated.sh"
fi

# 2. 恢复 GULP 6.2 可执行程序与 Libraries/ 力场库
if [ "${FORCE_RESTORE}" -eq 0 ] && [ -x "${LOCAL_GULP_DIR}/gulp" ] && [ -f "${LOCAL_GULP_DIR}/Libraries/dreiding.lib" ]; then
    echo "[Restore] 本地 ${LOCAL_GULP_DIR} 已就绪，跳过重复拷贝。"
    GULP_OK=1
elif [ -f "${DRIVE_GULP_DIR}/gulp" ] && [ -d "${DRIVE_GULP_DIR}/Libraries" ]; then
    echo "[Restore] 正在拷贝云盘 GULP 6.2 与 Libraries/ -> ${LOCAL_GULP_DIR}..."
    rm -rf "${LOCAL_GULP_DIR}"
    mkdir -p "${LOCAL_GULP_DIR}"
    cp -f "${DRIVE_GULP_DIR}/gulp" "${LOCAL_GULP_DIR}/gulp"
    cp -a "${DRIVE_GULP_DIR}/Libraries" "${LOCAL_GULP_DIR}/Libraries"
    chmod +x "${LOCAL_GULP_DIR}/gulp"
    ln -sf "${LOCAL_GULP_DIR}/gulp" /usr/local/bin/gulp 2>/dev/null || true

    # GULP 运行依赖 libgfortran 与 LAPACK/BLAS 动态库；若新 Colab 实例缺失则快速补齐
    if ! ldd "${LOCAL_GULP_DIR}/gulp" 2>/dev/null | grep -q "not found"; then
        GULP_OK=1
    else
        echo "[Restore] 检测到缺失 Fortran 运行时共享库，正在快速补齐 libgfortran5/liblapack3..."
        if command -v apt-get >/dev/null 2>&1; then
            export DEBIAN_FRONTEND=noninteractive
            apt-get update -qq >/dev/null 2>&1 || true
            apt-get install -y -qq libgfortran5 liblapack3 libblas3 >/dev/null 2>&1 || true
        fi
        GULP_OK=1
    fi

    if [ ! -f "${LOCAL_GULP_DIR}/Libraries/dreiding.lib" ]; then
        echo "[WARN] 未检测到 ${LOCAL_GULP_DIR}/Libraries/dreiding.lib，请核查力场库文件。"
    else
        echo "[Restore] GULP 6.2 与 dreiding.lib 恢复成功: ${LOCAL_GULP_DIR}/gulp"
    fi
else
    echo "[WARN] 云盘尚未缓存 GULP 6.2 (${DRIVE_GULP_DIR})，首次请运行: bash envs/build_gulp62.sh"
fi

# 3. 写入环境变量配置供后续 Shell / Python 进程读取
ENV_EXPORT_FILE="/etc/profile.d/zeohge_env.sh"
if [ -w "/etc/profile.d" ] 2>/dev/null; then
    cat > "${ENV_EXPORT_FILE}" <<EOF
export VOID_ENV_DIR="${VOID_ENV_DIR}"
export VOID_PYTHON="${VOID_ENV_DIR}/bin/python"
export ZEO_NETWORK_BIN="${VOID_ENV_DIR}/bin/network"
export GULP_BIN="${LOCAL_GULP_DIR}/gulp"
export GULP_LIB="${LOCAL_GULP_DIR}/Libraries"
EOF
    chmod 644 "${ENV_EXPORT_FILE}"
fi

export VOID_ENV_DIR="${VOID_ENV_DIR}"
export VOID_PYTHON="${VOID_ENV_DIR}/bin/python"
export ZEO_NETWORK_BIN="${VOID_ENV_DIR}/bin/network"
export GULP_BIN="${LOCAL_GULP_DIR}/gulp"
export GULP_LIB="${LOCAL_GULP_DIR}/Libraries"

END_TS=$(date +%s)
ELAPSED=$((END_TS - START_TS))
echo "[Restore] 恢复流程结束（耗时 ${ELAPSED} 秒）| VOID=${VOID_OK} | GULP6.2=${GULP_OK}"
echo "[Restore] GULP_LIB=${GULP_LIB} | VOID_PYTHON=${VOID_PYTHON}"
