#!/usr/bin/env bash
# ==============================================================================
# V37 KV260 冷开机硬件初始化与 Edge Studio 一键自启入口
# ------------------------------------------------------------------------------
# 功能:
#   1) 锁定 Cortex-A53 为 performance 调度器;
#   2) 探测并挂载 40-bit High-Mem CMA (/dev/udmabuf0 >= 1536MB + udmabuf1);
#   3) 若 FPGA 尚未配置或校验未通过，自动运行 v37_hw_setup + xmutil loadapp v37_kv260;
#   4) 赋权 /dev/uio* /dev/udmabuf* 并调用 start_studio.sh 拉起 8081/8080 常驻服务;
#   5) 就绪健康探针确认 8081 /health 与 8080 /api/models 均可响应。
#
# 用法:
#   sudo bash edge_studio/kv260_boot_init.sh [models_dir_or_model_v37p]
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SW_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

APP_NAME="${V37_XMUTIL_APP:-v37_kv260}"
STUDIO_PORT="${STUDIO_PORT:-8080}"
V37_SERVER_PORT="${V37_SERVER_PORT:-8081}"
CLK_MODE="${V37_CLK_MODE:-oc}"
FORCE_RELOAD="${V37_FORCE_RELOAD_FPGA:-0}"
case "${CLK_MODE}" in
    oc|nominal) ;;
    *) CLK_MODE="oc" ;;
esac

PASS_ARGS=()
for arg in "$@"; do
    case "${arg}" in
        --force-reload) FORCE_RELOAD=1 ;;
        *) PASS_ARGS+=("${arg}") ;;
    esac
done

find_hw_setup() {
    local cand
    for cand in \
        "${SW_ROOT}/bin/v37_hw_setup" \
        "${SW_ROOT}/bin/arm64/v37_hw_setup" \
        "${SW_ROOT}/third_party_sdk/hal/bin/arm64/v37_hw_setup"; do
        if [ -x "${cand}" ]; then
            echo "${cand}"
            return 0
        fi
    done
    return 1
}

HW_SETUP_BIN="$(find_hw_setup || true)"
if [ -z "${HW_SETUP_BIN}" ]; then
    echo "❌ 未找到可执行文件 v37_hw_setup，无法完成冷开机硬件初始化。" >&2
    exit 1
fi

echo "=== [BOOT-1/4] 设置 CPU 为 performance 性能模式 ==="
for gov in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
    if [ -w "${gov}" ]; then
        echo performance | sudo tee "${gov}" >/dev/null 2>&1 || true
    fi
done

echo "=== [BOOT-2/4] 检查并挂载 40-bit High-Mem udmabuf 物理显存池 ==="
load_udmabuf_bytes() {
    local sz_bytes="$1"
    local aux_arg="udmabuf1=67108864"
    local ko_path="/lib/modules/$(uname -r)/extra/u-dma-buf.ko"
    if [ ! -f "${ko_path}" ]; then
        ko_path="/usr/lib/modules/$(uname -r)/extra/u-dma-buf.ko"
    fi
    if [ -f "${ko_path}" ]; then
        if [ "${sz_bytes}" -ge 1610612736 ]; then
            sudo insmod "${ko_path}" dma_mask_bit=40 "udmabuf0=${sz_bytes}" "${aux_arg}" 2>/dev/null || \
            sudo insmod "${ko_path}" dma_mask_bit=40 "udmabuf0=${sz_bytes}"
        else
            sudo insmod "${ko_path}" dma_mask_bit=40 "udmabuf0=${sz_bytes}"
        fi
    else
        if [ "${sz_bytes}" -ge 1610612736 ]; then
            sudo modprobe u_dma_buf dma_mask_bit=40 "udmabuf0=${sz_bytes}" "${aux_arg}" 2>/dev/null || \
            sudo modprobe u_dma_buf dma_mask_bit=40 "udmabuf0=${sz_bytes}"
        else
            sudo modprobe u_dma_buf dma_mask_bit=40 "udmabuf0=${sz_bytes}"
        fi
    fi
    [ -d "/sys/class/u-dma-buf/udmabuf0" ]
}

NEED_UDMA_LOAD=1
if [ -r "/sys/class/u-dma-buf/udmabuf0/size" ]; then
    CUR_BYTES="$(cat /sys/class/u-dma-buf/udmabuf0/size 2>/dev/null || echo 0)"
    CUR_MB=$(( CUR_BYTES / 1024 / 1024 ))
    if [ "${CUR_MB}" -ge 1536 ]; then
        echo "✅ udmabuf0 已就绪 (${CUR_MB} MB)，直接复用。"
        NEED_UDMA_LOAD=0
    fi
fi

if [ "${NEED_UDMA_LOAD}" -eq 1 ]; then
    # Reloading u_dma_buf requires no active FPGA user processes holding /dev/udmabuf0
    sudo pkill -TERM -f "[/]studio_server\\.py" 2>/dev/null || true
    sleep 0.6
    sudo pkill -9 -f "[/]v37_server" 2>/dev/null || true
    sudo pkill -9 -f "[/]studio_server\\.py" 2>/dev/null || true
    sleep 0.4
    if lsmod | grep -q '^u_dma_buf'; then
        sudo rmmod u_dma_buf 2>/dev/null || true
    fi
    UDMA_OK=0
    for cand_mb in 1600 1536 1280 1024 650; do
        cand_bytes=$(( cand_mb * 1024 * 1024 ))
        if load_udmabuf_bytes "${cand_bytes}" 2>/dev/null; then
            echo "✅ udmabuf0 挂载成功: ${cand_mb} MB"
            UDMA_OK=1
            break
        fi
        sudo rmmod u_dma_buf 2>/dev/null || true
    done
    if [ "${UDMA_OK}" -ne 1 ]; then
        echo "❌ udmabuf0 物理显存池挂载失败。" >&2
        exit 1
    fi
fi

echo "=== [BOOT-3/4] 检查 FPGA 固件、PLL 时钟 (${CLK_MODE}) 与 6 端口队列状态 ==="
FPGA_STATE="$(cat /sys/class/fpga_manager/fpga0/state 2>/dev/null || echo unknown)"
XMUTIL_ACTIVE=0
if sudo xmutil listapps 2>/dev/null | grep -E "\b${APP_NAME}\b" | grep -qE "\b0,"; then
    XMUTIL_ACTIVE=1
fi
FW_BIT_PATH="/lib/firmware/xilinx/${APP_NAME}/${APP_NAME}.bit.bin"
STAMP_FILE="/run/v37_loaded_bitstream.sha256"
CUR_FW_SHA=""
LOADED_FW_SHA=""
if [ -f "${FW_BIT_PATH}" ] && command -v sha256sum >/dev/null 2>&1; then
    CUR_FW_SHA="$(sha256sum "${FW_BIT_PATH}" 2>/dev/null | awk '{print $1}')"
fi
if [ -r "${STAMP_FILE}" ]; then
    LOADED_FW_SHA="$(cat "${STAMP_FILE}" 2>/dev/null || true)"
fi

HASH_MATCH=0
if [ -n "${CUR_FW_SHA}" ] && [ "${CUR_FW_SHA}" = "${LOADED_FW_SHA}" ]; then
    HASH_MATCH=1
fi

HW_CHECK_OK=0
if [ "${FORCE_RELOAD}" -eq 0 ] && [ "${FPGA_STATE}" = "operating" ] && [ "${XMUTIL_ACTIVE}" -eq 1 ] && [ "${HASH_MATCH}" -eq 1 ]; then
    if sudo "${HW_SETUP_BIN}" check 0 "${CLK_MODE}" >/dev/null 2>&1; then
        HW_CHECK_OK=1
    fi
fi

if [ "${HW_CHECK_OK}" -eq 1 ]; then
    sudo "${HW_SETUP_BIN}" post 0 "${CLK_MODE}" >/dev/null 2>&1 || true
    echo "✅ FPGA 固件 (${APP_NAME}) 哈希与时钟 (${CLK_MODE})/6 端口配置均已验证就绪，跳过重刷。"
else
    echo "▶ 正在初始化并加载 FPGA 固件 (${APP_NAME}, clk=${CLK_MODE}, force=${FORCE_RELOAD})..."
    sudo pkill -TERM -f "[/]studio_server\\.py" 2>/dev/null || true
    sleep 0.6
    sudo pkill -9 -f "[/]v37_server" 2>/dev/null || true
    sudo pkill -9 -f "[/]studio_server\\.py" 2>/dev/null || true
    sleep 0.3
    sudo "${HW_SETUP_BIN}" pre 0 "${CLK_MODE}"
    sudo xmutil unloadapp 2>/dev/null || true
    sudo xmutil loadapp "${APP_NAME}"
    sudo "${HW_SETUP_BIN}" post 0 "${CLK_MODE}"
    sudo "${HW_SETUP_BIN}" check 0 "${CLK_MODE}"
    if [ -n "${CUR_FW_SHA}" ]; then
        printf '%s\n' "${CUR_FW_SHA}" | sudo tee "${STAMP_FILE}" >/dev/null 2>&1 || true
    fi
    echo "✅ FPGA 固件、时钟 (${CLK_MODE}) 与 6 端口队列初始化完成。"
fi

sudo chmod 666 /dev/uio* /dev/udmabuf* 2>/dev/null || true

echo "=== [BOOT-4/4] 启动 V37 多模型常驻推理与 Edge Studio 服务 ==="
bash "${SCRIPT_DIR}/start_studio.sh" ${PASS_ARGS[@]+"${PASS_ARGS[@]}"}

READY=0
for _ in $(seq 1 60); do
    if curl -sf "http://127.0.0.1:${V37_SERVER_PORT}/health" | grep -q '"status": "ok"'; then
        if curl -sf "http://127.0.0.1:${STUDIO_PORT}/api/models" >/dev/null 2>&1; then
            READY=1
            break
        fi
    fi
    sleep 1
done

if [ "${READY}" -ne 1 ]; then
    echo "❌ 超时：未能检测到 ${V37_SERVER_PORT}/${STUDIO_PORT} 就绪，请检查 /tmp/v37_studio_logs/。" >&2
    exit 1
fi

echo "🎉 KV260 V37 离线边缘平台已就绪 (http://0.0.0.0:${STUDIO_PORT}/)。"
