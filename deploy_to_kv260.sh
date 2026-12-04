#!/usr/bin/env bash
# ==============================================================================
# V37 KV260 独立对外评估包 · 本地到远端一键部署与开机自启脚本
# ------------------------------------------------------------------------------
# 用法:
#   bash deploy_to_kv260.sh <user@kv260-ip> [选项]
# 选项:
#   --models-dir <dir>    指定本地 .v37p 模型目录（默认读取本包下的 ./models）
#   --lic <path/v37.lic>  指定下发到板卡的授权文件（不传则自动保留板卡原有 v37.lic）
#   --skip-models         跳过模型文件传输（板卡 models_fast/ 已有模型时适用）
#   --skip-firmware       跳过比特流与 DTBO 传输
#   --no-autostart        仅拷贝文件，不安装/启动 systemd 开机自启服务
#   -h, --help            显示帮助信息
# ==============================================================================
set -euo pipefail

KIT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_DIR_NAME="v37_software_v2.3.0_arm64"
PKG_SRC_DIR="${KIT_ROOT}/${PKG_DIR_NAME}"
FW_SRC_DIR="${KIT_ROOT}/firmware"
MODELS_DIR="${KIT_ROOT}/models"
LIC_FILE=""
if [ -f "${KIT_ROOT}/license/v37.lic" ]; then
    LIC_FILE="${KIT_ROOT}/license/v37.lic"
fi

SKIP_MODELS=0
SKIP_FIRMWARE=0
NO_AUTOSTART=0

if [ $# -lt 1 ] || [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
    sed -n '2,17p' "$0"
    exit 0
fi

TARGET_HOST="$1"
shift

while [ $# -gt 0 ]; do
    case "$1" in
        --models-dir)    MODELS_DIR="${2:?Missing models directory}"; shift 2 ;;
        --lic)           LIC_FILE="${2:?Missing license file}"; shift 2 ;;
        --skip-models)   SKIP_MODELS=1; shift ;;
        --skip-firmware) SKIP_FIRMWARE=1; shift ;;
        --no-autostart)  NO_AUTOSTART=1; shift ;;
        -h|--help)
            sed -n '2,17p' "$0"
            exit 0
            ;;
        *)
            echo "❌ 未知参数: $1" >&2
            exit 1
            ;;
    esac
done

REQUIRED_MODELS=(
    "falcon3-1b-v5-skew16k.v37p"
    "bonsai-1.7b-mode4-16k.v37p"
    "bitnet-2b-v5-skew16k.v37p"
    "qwen3-0.6b-mode1-16k.v37p"
    "bitnet-270m-mode6-16k.v37p"
)

echo "=================================================================="
echo "  🚀 V37 KV260 本地到远端一键部署 -> ${TARGET_HOST}"
echo "=================================================================="

[ -d "${PKG_SRC_DIR}" ] || { echo "❌ 缺少软件目录: ${PKG_SRC_DIR}" >&2; exit 1; }
[ -x "${PKG_SRC_DIR}/bin/v37_server" ] || { echo "❌ 软件包结构不完整，缺少 bin/v37_server" >&2; exit 1; }

if [ -n "${LIC_FILE}" ] && [ ! -f "${LIC_FILE}" ]; then
    echo "❌ 指定的授权文件不存在: ${LIC_FILE}" >&2
    exit 1
fi

echo "▶ [1/6] 本地校验评估包完整性与模型兼容性..."
if [ -f "${KIT_ROOT}/KIT_MANIFEST.sha256" ] && command -v sha256sum >/dev/null 2>&1; then
    (cd "${KIT_ROOT}" && sha256sum -c KIT_MANIFEST.sha256 >/dev/null)
    echo "  ✅ 交付包核心文件 SHA256 校验通过"
fi

MODEL_FILES=()
LOCAL_MODELS_BYTES=0
if [ "${SKIP_MODELS}" -eq 0 ]; then
    [ -d "${MODELS_DIR}" ] || { echo "❌ 模型目录不存在: ${MODELS_DIR}（若板端已有模型请加 --skip-models）" >&2; exit 1; }
    if [ -f "${MODELS_DIR}/MODELS_SHA256.txt" ] && command -v sha256sum >/dev/null 2>&1; then
        (cd "${MODELS_DIR}" && sha256sum -c MODELS_SHA256.txt >/dev/null)
        echo "  ✅ 模型权重 MODELS_SHA256.txt 校验通过"
    fi
    for mf in "${REQUIRED_MODELS[@]}"; do
        mp="${MODELS_DIR}/${mf}"
        if [ ! -f "${mp}" ]; then
            echo "❌ 缺少必需模型文件: ${mp}" >&2
            echo "   请确保 ${MODELS_DIR} 下包含全部 5 个模型，或使用 --models-dir <dir> / --skip-models。" >&2
            exit 1
        fi
        if command -v python3 >/dev/null 2>&1 && [ -f "${PKG_SRC_DIR}/tools/check_v37p_compat.py" ]; then
            python3 "${PKG_SRC_DIR}/tools/check_v37p_compat.py" \
                --offline --profile 4dma_4x64pe_unified_int4 --cma-mb 1600 "${mp}" >/dev/null
        fi
        fbytes=$(stat -c %s "${mp}" 2>/dev/null || stat -f %z "${mp}" 2>/dev/null || echo 0)
        LOCAL_MODELS_BYTES=$(( LOCAL_MODELS_BYTES + fbytes ))
        MODEL_FILES+=("${mp}")
        echo "  ✅ 模型就绪: ${mf} ($(du -sh "${mp}" | awk '{print $1}'))"
    done
else
    echo "  ⏭️  已指定 --skip-models，将复用板端 models_fast/ 内现有模型。"
fi
LOCAL_MODELS_MB=$(( (LOCAL_MODELS_BYTES + 1048575) / 1048576 ))

echo "▶ [2/6] 检查远端磁盘可用空间与部署前准备..."
ssh -o ConnectTimeout=10 "${TARGET_HOST}" \
    "PKG_DIR_NAME=${PKG_DIR_NAME} LOCAL_MODELS_MB=${LOCAL_MODELS_MB} SKIP_MODELS=${SKIP_MODELS} REQUIRED_MODELS_CSV=$(IFS=,; echo "${REQUIRED_MODELS[*]}") MIN_FREE_OVERRIDE=${V37_MIN_FREE_MB_OVERRIDE:-0} bash -s" <<'REOF'
set -euo pipefail
DEPLOY_BASE="${HOME}/v37_deploy"
mkdir -p "${DEPLOY_BASE}/models_fast"

EXISTING_BYTES=0
if [ "${SKIP_MODELS}" -eq 0 ]; then
    IFS=',' read -r -a _req_arr <<< "${REQUIRED_MODELS_CSV}"
    for mf in "${_req_arr[@]}"; do
        ep="${DEPLOY_BASE}/models_fast/${mf}"
        if [ -f "${ep}" ] && [ ! -L "${ep}" ]; then
            eb=$(stat -c %s "${ep}" 2>/dev/null || echo 0)
            EXISTING_BYTES=$(( EXISTING_BYTES + eb ))
        fi
    done
fi
EXISTING_MB=$(( EXISTING_BYTES / 1048576 ))
NET_MODEL_MB=0
if [ "${LOCAL_MODELS_MB}" -gt "${EXISTING_MB}" ]; then
    NET_MODEL_MB=$(( LOCAL_MODELS_MB - EXISTING_MB ))
fi

# 300 MB reserve covers firmware (~8 MB), ARM64 software tarball + unpacked tree (~200 MB), and runtime buffer
REQ_MB=$(( NET_MODEL_MB + 300 ))
if [ "${MIN_FREE_OVERRIDE}" -gt "${REQ_MB}" ]; then
    REQ_MB="${MIN_FREE_OVERRIDE}"
fi

AVAIL_MB=$(df -Pm "${DEPLOY_BASE}" | awk 'NR==2 {print $4}')
df -h "${DEPLOY_BASE}" | sed 's/^/  [DISK] /'
echo "  [SPACE] 本次待传输模型总计 ${LOCAL_MODELS_MB} MB（板端同名已有 ${EXISTING_MB} MB），预留软件与运行余量后至少需可用 ${REQ_MB} MB，当前可用 ${AVAIL_MB} MB。"

if [ "${AVAIL_MB}" -lt "${REQ_MB}" ]; then
    SHORTFALL_MB=$(( REQ_MB - AVAIL_MB ))
    echo "❌ 远端目标分区可用空间不足（还差约 ${SHORTFALL_MB} MB），部署已中止（未修改或删除板端任何文件）。" >&2
    echo "   请登录板卡手动清理空间后再重试：" >&2
    echo "   1) 检查 ${DEPLOY_BASE}/models_fast/ 是否存在不再使用的旧模型权重；" >&2
    echo "   2) 执行 df -h 与 du -sh ${HOME}/* 等命令检查占用并手动释放至少 ${SHORTFALL_MB} MB 可用空间。" >&2
    exit 1
fi
echo "  ✅ 磁盘空间检查通过"

if systemctl is-active --quiet v37-edge-studio.service 2>/dev/null; then
    sudo systemctl stop v37-edge-studio.service || true
fi
sudo pkill -TERM -f "[/]studio_server\\.py" 2>/dev/null || true
sleep 0.6
sudo pkill -9 -f "[/]v37_server" 2>/dev/null || true
sudo pkill -9 -f "[/]studio_server\\.py" 2>/dev/null || true
sleep 0.4

if [ -f "${DEPLOY_BASE}/${PKG_DIR_NAME}/v37.lic" ]; then
    cp -f "${DEPLOY_BASE}/${PKG_DIR_NAME}/v37.lic" "${DEPLOY_BASE}/v37.lic.keep"
fi
REOF

if [ "${SKIP_FIRMWARE}" -eq 0 ] && [ -f "${FW_SRC_DIR}/v37_kv260.bit.bin" ] && [ -f "${FW_SRC_DIR}/v37_kv260.dtbo" ]; then
    echo "▶ [3/6] 上传并安装 KV260 FPGA 固件与设备树覆盖 (/lib/firmware/xilinx/v37_kv260)..."
    scp -q "${FW_SRC_DIR}/v37_kv260.bit.bin" "${TARGET_HOST}:~/v37_deploy/.tmp_v37_kv260.bit.bin"
    scp -q "${FW_SRC_DIR}/v37_kv260.dtbo"    "${TARGET_HOST}:~/v37_deploy/.tmp_v37_kv260.dtbo"
    scp -q "${FW_SRC_DIR}/shell.json"        "${TARGET_HOST}:~/v37_deploy/.tmp_shell.json"
    ssh "${TARGET_HOST}" bash -s <<'FWEOF'
set -euo pipefail
DEPLOY_BASE="${HOME}/v37_deploy"
sudo mkdir -p /lib/firmware/xilinx/v37_kv260
sudo rm -f /tmp/v37_kv260.bit.bin /tmp/v37_kv260.dtbo
sudo mv -f "${DEPLOY_BASE}/.tmp_v37_kv260.bit.bin" /lib/firmware/xilinx/v37_kv260/v37_kv260.bit.bin
sudo mv -f "${DEPLOY_BASE}/.tmp_v37_kv260.dtbo"    /lib/firmware/xilinx/v37_kv260/v37_kv260.dtbo
sudo mv -f "${DEPLOY_BASE}/.tmp_shell.json"        /lib/firmware/xilinx/v37_kv260/shell.json
sudo rm -f /run/v37_loaded_bitstream.sha256
echo "  ✅ 固件安装完成: /lib/firmware/xilinx/v37_kv260/"
FWEOF
else
    echo "▶ [3/6] 跳过固件上传（已指定 --skip-firmware 或包内无固件，沿用板端现有固件）。"
fi

echo "▶ [4/6] 打包传输并解压 ARM64 软件包 (${PKG_DIR_NAME})..."
TMP_PKG_TAR="$(mktemp "/tmp/${PKG_DIR_NAME}.XXXXXX.tar.gz")"
trap 'rm -f "${TMP_PKG_TAR}"' EXIT
tar -C "${KIT_ROOT}" -czf "${TMP_PKG_TAR}" "${PKG_DIR_NAME}"
scp -q "${TMP_PKG_TAR}" "${TARGET_HOST}:~/v37_deploy/${PKG_DIR_NAME}.tar.gz"
if [ -n "${LIC_FILE}" ]; then
    scp -q "${LIC_FILE}" "${TARGET_HOST}:~/v37_deploy/.tmp_v37.lic"
fi

ssh "${TARGET_HOST}" "PKG_DIR_NAME=${PKG_DIR_NAME} HAS_NEW_LIC=$([ -n "${LIC_FILE}" ] && echo 1 || echo 0) bash -s" <<'PKGEOF'
set -euo pipefail
DEPLOY_BASE="${HOME}/v37_deploy"
PKG_DIR="${DEPLOY_BASE}/${PKG_DIR_NAME}"
rm -rf "${PKG_DIR}"
tar -xzf "${DEPLOY_BASE}/${PKG_DIR_NAME}.tar.gz" -C "${DEPLOY_BASE}"
rm -rf "${DEPLOY_BASE}/${PKG_DIR_NAME}.tar.gz" "${PKG_DIR}/models"
ln -sfn "${DEPLOY_BASE}/models_fast" "${PKG_DIR}/models"
if [ "${HAS_NEW_LIC}" -eq 1 ] && [ -f "${DEPLOY_BASE}/.tmp_v37.lic" ]; then
    mv -f "${DEPLOY_BASE}/.tmp_v37.lic" "${PKG_DIR}/v37.lic"
    chmod 600 "${PKG_DIR}/v37.lic"
    echo "  🔑 已部署指定授权文件: ${PKG_DIR}/v37.lic"
else
    for lic_cand in "${DEPLOY_BASE}/v37.lic.keep" "${DEPLOY_BASE}/v37.lic.bak" "${DEPLOY_BASE}/v37.lic.orig_bak"; do
        if [ -f "${lic_cand}" ]; then
            cp -f "${lic_cand}" "${PKG_DIR}/v37.lic"
            chmod 600 "${PKG_DIR}/v37.lic"
            echo "  🔑 已自动继承板端原授权文件: ${PKG_DIR}/v37.lic"
            break
        fi
    done
fi
if [ ! -f "${PKG_DIR}/v37.lic" ]; then
    echo "  ⚠️  提示: 板端未找到 v37.lic；若硬件初始化或服务需要授权，请通过 --lic <path> 重新下发。"
fi
PKGEOF

if [ "${SKIP_MODELS}" -eq 0 ]; then
    echo "▶ [5/6] 同步 5 款 .v37p 模型权重至 KV260 models_fast/..."
    if command -v rsync >/dev/null 2>&1 && ssh "${TARGET_HOST}" "command -v rsync >/dev/null 2>&1"; then
        rsync -avh --inplace --progress "${MODEL_FILES[@]}" "${TARGET_HOST}:~/v37_deploy/models_fast/"
    else
        scp "${MODEL_FILES[@]}" "${TARGET_HOST}:~/v37_deploy/models_fast/"
    fi
else
    echo "▶ [5/6] 跳过模型权重传输，校验板端现有模型..."
    ssh "${TARGET_HOST}" "ls -lh ~/v37_deploy/models_fast/*.v37p"
fi

if [ "${NO_AUTOSTART}" -eq 0 ]; then
    echo "▶ [6/6] 注册并启动 systemd 开机自启服务 (v37-edge-studio.service)..."
    ssh "${TARGET_HOST}" "PKG_DIR_NAME=${PKG_DIR_NAME} bash -s" <<'SVCEOF'
set -euo pipefail
PKG_DIR="${HOME}/v37_deploy/${PKG_DIR_NAME}"
sudo bash "${PKG_DIR}/edge_studio/install_autostart.sh" "${HOME}/v37_deploy/models_fast"
echo "=== 部署后磁盘空间 ==="
df -h /
echo "=== systemd 自启状态 ==="
systemctl is-enabled v37-edge-studio.service
systemctl is-active v37-edge-studio.service
echo "=== v37_server 健康检查 (:8081) ==="
for _ in $(seq 1 15); do
    if curl -fsS http://127.0.0.1:8081/health >/tmp/.v37_health.json 2>/dev/null; then
        cat /tmp/.v37_health.json
        echo ""
        rm -f /tmp/.v37_health.json
        break
    fi
    sleep 1
done
SVCEOF
else
    echo "▶ [6/6] 已指定 --no-autostart，跳过 systemd 注册与拉起。"
fi

BOARD_HOST_DISPLAY="${TARGET_HOST#*@}"
echo "=================================================================="
echo "🎉 V37 KV260 远端部署完成！"
echo "   • Web 体验中心 : http://${BOARD_HOST_DISPLAY}:8080/"
echo "   • OpenAI 接口  : http://${BOARD_HOST_DISPLAY}:8081/v1"
echo "   • 详尽接口文档 : ${KIT_ROOT}/docs/API_USAGE.md"
echo "=================================================================="
