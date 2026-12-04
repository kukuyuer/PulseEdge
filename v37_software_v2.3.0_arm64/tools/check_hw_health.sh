#!/bin/bash
# ==============================================================================
# V37 Edge Accelerator Public Health Probe (Safe User-Space Edition)
# (tools/check_hw_health.sh)
# ==============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

find_hal_diag() {
    local cand
    for cand in \
        "${ROOT_DIR}/bin/v37_hal_diag" \
        "${ROOT_DIR}/bin/arm64/v37_hal_diag" \
        "${ROOT_DIR}/third_party_sdk/hal/bin/arm64/v37_hal_diag"; do
        if [ -x "${cand}" ]; then
            echo "${cand}"
            return 0
        fi
    done
    command -v v37_hal_diag 2>/dev/null || true
}

DIAG_BIN="$(find_hal_diag)"

if [ "${1:-}" = "--json" ]; then
    if [ -n "${DIAG_BIN}" ] && [ "$(uname -m)" = "aarch64" ]; then
        exec "${DIAG_BIN}" --json
    fi
    UDMA_MB=0
    [ -r /sys/class/u-dma-buf/udmabuf0/size ] && UDMA_MB=$(( $(cat /sys/class/u-dma-buf/udmabuf0/size) / 1024 / 1024 ))
    echo "{\"arch\":\"$(uname -m)\",\"udmabuf0_mb\":${UDMA_MB},\"hal_diag_found\":$([ -n "${DIAG_BIN}" ] && echo true || echo false)}"
    exit 0
fi

echo "=================================================================="
echo "  🩺 V37 FPGA 硬件环境与 HAL v2.3 运行状态自检 (Public Edition)"
echo "=================================================================="

echo "▶ [1] 平台架构与内核检查:"
uname -a

echo "▶ [2] 连续内存池节点探针:"
if [ -d "/sys/class/u-dma-buf/udmabuf0" ]; then
    echo "  ✅ 物理缓冲节点就绪"
    if [ -f /sys/class/u-dma-buf/udmabuf0/phys_addr ]; then
        echo "  • 物理基址: $(cat /sys/class/u-dma-buf/udmabuf0/phys_addr)"
    fi
    [ -f /sys/class/u-dma-buf/udmabuf0/size ] && echo "  • 缓冲池大小: $(( $(cat /sys/class/u-dma-buf/udmabuf0/size) / 1024 / 1024 )) MB"
else
    echo "  ⚠️ 当前未加载物理 CMA 缓冲节点 (可能运行在主机仿真/CPU 模式)"
fi

echo "▶ [3] L1 HAL 动态库与初始化工具完整性:"
HAL_FOUND=0
for lib in \
    "${ROOT_DIR}/lib/libv37_hal.so.2" \
    "${ROOT_DIR}/third_party_sdk/hal/lib/arm64/libv37_hal.so.2"; do
    if [ -e "${lib}" ]; then
        real_lib="$(readlink -f "${lib}" || echo "${lib}")"
        echo "  ✅ $(basename "${lib}") -> $(basename "${real_lib}") ($(stat -c%s "${real_lib}") Bytes)"
        HAL_FOUND=1
    fi
done
[ "${HAL_FOUND}" -eq 0 ] && echo "  ⚠️ 未检测到 libv37_hal.so.2 (请检查 lib/ 或运行 scripts/sync_deps.sh)"

for setup_bin in \
    "${ROOT_DIR}/bin/v37_hw_setup" \
    "${ROOT_DIR}/third_party_sdk/hal/bin/arm64/v37_hw_setup"; do
    if [ -x "${setup_bin}" ]; then
        echo "  ✅ $(basename "${setup_bin}") (${setup_bin}, $(stat -c%s "${setup_bin}") Bytes)"
        break
    fi
done

if [ -n "${DIAG_BIN}" ]; then
    echo "  ✅ v37_hal_diag (${DIAG_BIN}, $(stat -c%s "${DIAG_BIN}") Bytes)"
    if [ "$(uname -m)" = "aarch64" ]; then
        echo "▶ [3.1] HAL 硬件自检摘要 (v37_hal_diag):"
        if [ -e /dev/udmabuf0 ]; then
            "${DIAG_BIN}" --cma /dev/udmabuf0 || true
        else
            "${DIAG_BIN}" || true
        fi
    fi
fi

echo "▶ [4] 板卡传感器遥测 (PMIC / Temp):"
for h in /sys/class/hwmon/hwmon*; do
    name=$(cat "$h/name" 2>/dev/null || echo "")
    if [ "$name" = "ina260" ] && [ -f "$h/power1_input" ]; then
        pw=$(awk '{printf "%.2f W", $1/1000000}' "$h/power1_input")
        echo "  • 整板功耗 ($name): ${pw}"
    elif [ -f "$h/temp1_input" ]; then
        tp=$(awk '{printf "%.1f °C", $1/1000}' "$h/temp1_input")
        echo "  • 芯片温度 (${name:-hwmon}): ${tp}"
    fi
done

echo "=================================================================="
echo "🟢 基础运行环境检查完成！"
echo "=================================================================="
