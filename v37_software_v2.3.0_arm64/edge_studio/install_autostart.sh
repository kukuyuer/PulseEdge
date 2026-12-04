#!/usr/bin/env bash
# ==============================================================================
# V37 KV260 systemd 开机自启安装与管理脚本
# ------------------------------------------------------------------------------
# 用法:
#   sudo bash edge_studio/install_autostart.sh             # 安装并立即启动开机自启服务
#   sudo bash edge_studio/install_autostart.sh --status    # 查看服务与端口状态
#   sudo bash edge_studio/install_autostart.sh --uninstall # 卸载开机自启服务
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SW_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
SERVICE_NAME="v37-edge-studio.service"
SERVICE_PATH="/etc/systemd/system/${SERVICE_NAME}"

ACTION="install"
MODELS_ARG="${V37_MODELS_DIR:-}"
for arg in "$@"; do
    case "${arg}" in
        --uninstall) ACTION="uninstall" ;;
        --status)    ACTION="status" ;;
        --help|-h)
            echo "用法: sudo bash $0 [--uninstall|--status] [models_dir]"
            exit 0
            ;;
        *) MODELS_ARG="${arg}" ;;
    esac
done

if [ "${ACTION}" = "status" ]; then
    sudo systemctl status "${SERVICE_NAME}" --no-pager || true
    curl -s http://127.0.0.1:8081/health || true
    exit 0
fi

if [ "${ACTION}" = "uninstall" ]; then
    sudo systemctl stop "${SERVICE_NAME}" 2>/dev/null || true
    sudo systemctl disable "${SERVICE_NAME}" 2>/dev/null || true
    sudo rm -f "${SERVICE_PATH}"
    sudo systemctl daemon-reload
    echo "✅ 已卸载并清理 ${SERVICE_NAME}"
    exit 0
fi

chmod +x "${SCRIPT_DIR}/kv260_boot_init.sh" "${SCRIPT_DIR}/start_studio.sh"

EXEC_ARGS=""
if [ -n "${MODELS_ARG}" ]; then
    EXEC_ARGS=" \"${MODELS_ARG}\""
fi

cat <<EOF | sudo tee "${SERVICE_PATH}" >/dev/null
[Unit]
Description=V37 FPGA Offline Multi-Model Inference & Live Edge Studio
After=local-fs.target systemd-modules-load.service network.target
Wants=network.target

[Service]
Type=oneshot
RemainAfterExit=yes
TimeoutStartSec=180
WorkingDirectory=${SW_ROOT}
ExecStart=/bin/bash ${SCRIPT_DIR}/kv260_boot_init.sh${EXEC_ARGS}
ExecStop=/bin/bash ${SCRIPT_DIR}/start_studio.sh stop

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable "${SERVICE_NAME}"
sudo systemctl restart "${SERVICE_NAME}"
echo "✅ ${SERVICE_NAME} 已启用并启动成功（离线冷开机将自动就绪）。"
