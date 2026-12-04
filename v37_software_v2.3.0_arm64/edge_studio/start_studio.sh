#!/usr/bin/env bash
# ======================================================================
# V37 Live Edge Studio 一键启停脚本
#   - 8081: v37_server (L3 AOT FPGA OpenAI REST/SSE 推理后端)
#   - 8080: studio_server.py (V37 Live Edge Studio 统一体验中心)
#
# 用法:
#   bash edge_studio/start_studio.sh [models_dir_or_model_v37p]
#   bash edge_studio/start_studio.sh stop
# ======================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SW_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

V37_SERVER_PORT="${V37_SERVER_PORT:-8081}"
STUDIO_PORT="${STUDIO_PORT:-8080}"

_kill_proc() {
    local pat="$1"
    sudo pkill -f "${pat}" 2>/dev/null || true
    for _ in $(seq 1 15); do
        if ! pgrep -f "${pat}" >/dev/null 2>&1; then
            return 0
        fi
        sleep 0.2
    done
    sudo pkill -9 -f "${pat}" 2>/dev/null || true
    sleep 0.3
}

stop_all() {
    echo "▶ 正在停止 V37 Live Edge Studio 全部服务..."
    _kill_proc "[/]v37_server"
    _kill_proc "[/]studio_server\\.py"
    sudo systemctl start fancontrol 2>/dev/null || true
    echo "✅ 已全部停止。"
}

if [ "${1:-}" = "stop" ] || [ "${1:-}" = "--stop" ]; then
    stop_all
    exit 0
fi

# 1. 自动探测 v37_server 可执行程序
SERVER_BIN="${V37_SERVER_BIN:-}"
if [ -z "${SERVER_BIN}" ]; then
    for cand in "${SW_ROOT}/bin/v37_server" "${SW_ROOT}/bin/arm64/v37_server"; do
        if [ -x "${cand}" ]; then
            SERVER_BIN="${cand}"
            break
        fi
    done
fi
if [ -z "${SERVER_BIN}" ] || [ ! -x "${SERVER_BIN}" ]; then
    echo "❌ 未找到可执行文件 v37_server（可通过 V37_SERVER_BIN 指定）。" >&2
    exit 1
fi

# 2. 解析模型目录与初始加载模型（优先选用板端本地高速目录 models_fast，其次 models）
DEFAULT_MODELS_DIR="${SW_ROOT}/models"
if [ -d "${SW_ROOT}/../models_fast" ]; then
    DEFAULT_MODELS_DIR="${SW_ROOT}/../models_fast"
fi
ARG_PATH="${1:-${V37_MODELS_DIR:-${DEFAULT_MODELS_DIR}}}"
MODELS_DIR=""
INIT_MODEL="${V37_MODEL_PATH:-}"

_pick_model_in_dir() {
    local dir="$1"
    shift
    local cand
    for cand in "$@"; do
        if [ -f "${dir}/${cand}" ]; then
            echo "${dir}/${cand}"
            return 0
        fi
    done
    return 1
}

if [ -f "${ARG_PATH}" ]; then
    INIT_MODEL="${ARG_PATH}"
    MODELS_DIR="$(cd "$(dirname "${ARG_PATH}")" && pwd)"
elif [ -d "${ARG_PATH}" ]; then
    MODELS_DIR="$(cd "${ARG_PATH}" && pwd)"
else
    echo "❌ 模型目录或文件不存在: ${ARG_PATH}" >&2
    echo "   用法: bash edge_studio/start_studio.sh /path/to/models" >&2
    exit 1
fi

BOOT_CONF=""
if [ -n "${MODELS_DIR}" ]; then
    if [ -f "${MODELS_DIR}/../resident_models.conf" ]; then
        BOOT_CONF="${MODELS_DIR}/../resident_models.conf"
    elif [ -f "${SCRIPT_DIR}/.resident_models.conf" ]; then
        BOOT_CONF="${SCRIPT_DIR}/.resident_models.conf"
    fi
fi

if [ -z "${INIT_MODEL}" ] && [ -n "${BOOT_CONF}" ]; then
    while IFS= read -r _line || [ -n "${_line}" ]; do
        _line="$(printf '%s' "${_line}" | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//')"
        case "${_line}" in
            ""|\#*) continue ;;
        esac
        _cand="${_line}"
        [ -f "${_cand}" ] || _cand="${MODELS_DIR}/${_line}"
        if [ -f "${_cand}" ]; then
            if [ -z "${INIT_MODEL}" ]; then
                INIT_MODEL="${_cand}"
            elif [ -z "${V37_PRELOAD_MODELS+x}" ]; then
                if [ -z "${PRELOAD_LIST:-}" ]; then
                    PRELOAD_LIST="${_cand}"
                else
                    PRELOAD_LIST="${PRELOAD_LIST}:${_cand}"
                fi
            fi
        fi
    done < "${BOOT_CONF}"
fi

if [ -z "${INIT_MODEL}" ] && [ -d "${MODELS_DIR}" ]; then
    INIT_MODEL=$(_pick_model_in_dir "${MODELS_DIR}" \
        bonsai-1.7b-mode4-16k.v37p bonsai-1.7b-v5-skewed.v37p \
        qwen3-0.6b-mode1-16k.v37p qwen3-0.6b-v5-mode1-64pe.v37p \
        falcon3-1b-v5-skew16k.v37p falcon3-1b-v5-skewed.v37p falcon-e-1b-3pass.v37p \
        bitnet-2b-v5-skew16k.v37p bitnet-2b-v5-skewed.v37p || true)
fi

if [ -z "${INIT_MODEL}" ] || [ ! -f "${INIT_MODEL}" ]; then
    echo "❌ 未在 ${MODELS_DIR} 找到兼容 4x64PE 的 .v37p 模型（需要 bitnet-2b / bonsai-1.7b / falcon3-1b / qwen3-0.6b）。" >&2
    exit 1
fi

if [ "${V37_PRELOAD_MODELS+x}" = "x" ]; then
    PRELOAD_LIST="${V37_PRELOAD_MODELS}"
elif [ -n "${BOOT_CONF}" ]; then
    PRELOAD_LIST="${PRELOAD_LIST:-}"
elif [ -r "/sys/class/u-dma-buf/udmabuf0/size" ]; then
    PRELOAD_LIST=""
    CMA_BYTES=$(cat /sys/class/u-dma-buf/udmabuf0/size 2>/dev/null || echo 0)
    CMA_MB=$(( CMA_BYTES / 1024 / 1024 ))
    if [ "${CMA_MB}" -ge 900 ]; then
        # 出厂默认开启 3 模型常驻 (Bonsai-1.7B + Qwen3-0.6B INT4 + BitNet-Embed-270M)：
        # 合计 CMA ~679 MB / 1600 MB，CPU 词表合计 ~714 MB <= 860 MB 预算，确保 100% 锁内存零读 SD 卡秒切。
        # 其余磁盘模型（Falcon3-1B / BitNet-2B）可在 Edge Studio Tab 6 模型配置页按需一键热载入。
        INIT_BASE="$(basename "${INIT_MODEL}")"
        q3_path=$(_pick_model_in_dir "${MODELS_DIR}" qwen3-0.6b-mode1-16k.v37p qwen3-0.6b-v5-mode1-64pe.v37p || true)
        bs_path=$(_pick_model_in_dir "${MODELS_DIR}" bonsai-1.7b-mode4-16k.v37p bonsai-1.7b-v5-skewed.v37p || true)
        em_path=$(_pick_model_in_dir "${MODELS_DIR}" bitnet-270m-mode6-16k.v37p bitnet-270m-v5-mode6.v37p || true)
        for cand_path in "${bs_path}" "${q3_path}" "${em_path}"; do
            if [ -n "${cand_path}" ] && [ "$(basename "${cand_path}")" != "${INIT_BASE}" ]; then
                if [ -z "${PRELOAD_LIST}" ]; then
                    PRELOAD_LIST="${cand_path}"
                else
                    PRELOAD_LIST="${PRELOAD_LIST}:${cand_path}"
                fi
            fi
        done
    fi
else
    PRELOAD_LIST=""
fi

LOG_DIR="/tmp/v37_studio_logs"
sudo mkdir -p "${LOG_DIR}"
sudo chmod 755 "${LOG_DIR}"

echo "=== [1/2] 启动 ${V37_SERVER_PORT} 端口 V37 FPGA 多模型常驻服务 (Primary=$(basename "${INIT_MODEL}")) ==="
_kill_proc "[/]v37_server"
_kill_proc "[/]studio_server\\.py"

HAL_DIAG_BIN=""
for cand in "${SW_ROOT}/bin/v37_hal_diag" "${SW_ROOT}/bin/arm64/v37_hal_diag" "${SW_ROOT}/third_party_sdk/hal/bin/arm64/v37_hal_diag"; do
    if [ -x "${cand}" ]; then
        HAL_DIAG_BIN="${cand}"
        break
    fi
done
if [ -n "${HAL_DIAG_BIN}" ]; then
    sudo bash -c "\"${HAL_DIAG_BIN}\" --json > \"${LOG_DIR}/hal_diag_cache.json\"" 2>/dev/null || true
    sudo chmod 644 "${LOG_DIR}/hal_diag_cache.json" 2>/dev/null || true
fi

SERVER_ENV_ARGS=(
    GOMP_SPINCOUNT="${GOMP_SPINCOUNT:-20000}"
    V37_SPEC_L0="${V37_SPEC_L0:-1}"
    V37_ASYNC_PIPELINE="${V37_ASYNC_PIPELINE:-1}"
    V37_PRELOAD_EMBD_RAM="${V37_PRELOAD_EMBD_RAM:-0}"
    V37_EMBD_RAM_RESERVE_MB="${V37_EMBD_RAM_RESERVE_MB:-512}"
    V37_PRELOAD_MODELS="${PRELOAD_LIST}"
)
if [ -n "${OMP_WAIT_POLICY:-}" ]; then
    SERVER_ENV_ARGS+=(OMP_WAIT_POLICY="${OMP_WAIT_POLICY}")
fi

(
    cd "${SW_ROOT}"
    sudo setsid -f env \
        "${SERVER_ENV_ARGS[@]}" \
        nice -n 0 \
        taskset -c 0-3 \
        bash -c "exec \"${SERVER_BIN}\" -m \"${INIT_MODEL}\" --host 0.0.0.0 --port \"${V37_SERVER_PORT}\" -t 4 -c \"${V37_SERVER_CTX_SIZE:-512}\" > \"${LOG_DIR}/v37_server.log\" 2>&1" \
        </dev/null >/dev/null 2>&1
)
sleep 2

echo "=== [2/2] 启动 ${STUDIO_PORT} 端口 V37 Live Edge Studio 服务 ==="
(
    cd "${SW_ROOT}"
    sudo setsid -f env \
        PYTHONNOUSERSITE=1 \
        OMP_NUM_THREADS=1 \
        OPENBLAS_NUM_THREADS=1 \
        V37_MODELS_DIR="${MODELS_DIR}" \
        V37_ACTIVE_MODEL="${INIT_MODEL}" \
        V37_SERVER_PORT="${V37_SERVER_PORT}" \
        V37_SERVER_BIN="${SERVER_BIN}" \
        nice -n 10 \
        bash -c "exec python3 -u \"${SCRIPT_DIR}/studio_server.py\" \"${STUDIO_PORT}\" > \"${LOG_DIR}/v37_studio.log\" 2>&1" \
        </dev/null >/dev/null 2>&1
)
sleep 1

IP_ADDR=$(hostname -I 2>/dev/null | awk '{print $1}')
IP_ADDR="${IP_ADDR:-127.0.0.1}"

echo "=== 当前服务进程与访问入口 ==="
ps aux | grep -E 'v37_server|studio_server\.py' | grep -v grep || true
echo "----------------------------------------------------------------------"
echo "  • V37 Live Edge Studio : http://${IP_ADDR}:${STUDIO_PORT}/"
echo "  • OpenAI API 健康探针  : http://${IP_ADDR}:${V37_SERVER_PORT}/health"
echo "  • 模型目录             : ${MODELS_DIR}"
echo "  • 运行日志             : ${LOG_DIR}/v37_studio.log, ${LOG_DIR}/v37_server.log"
echo "  • 一键停止命令         : bash edge_studio/start_studio.sh stop"
echo "======================================================================"
