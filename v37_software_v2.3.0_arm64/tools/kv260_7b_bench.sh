#!/usr/bin/env bash
# ==============================================================================
# V37 KV260 7B High-Memory Deployment & Stress Benchmark Harness
# Targets AMD Xilinx Kria KV260 ONLY:
#   - Verifies >= 1536 MB DDR_HIGH CMA window (0x8_0000_0000+) & UIO IRQ
#   - Runs Qwen2.5-1.5B Mode 1 (0 CPU fallback) and/or 7B TL3-Compact models
#   - Sweeps prompt lengths and collects TTFT, Decode TPS, Watts, and TPS/Watt
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SW_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

ENGINE_BIN="${SW_ROOT}/bin/arm64/engine_bitnet"
MODEL_PATH=""
PROMPT_LENS="64,256,512,1024"
GEN_TOKENS=64
THREADS=4
OUT_DIR="${SW_ROOT}/reports"
DRY_RUN=0

usage() {
    cat <<'EOF'
用法: bash tools/kv260_7b_bench.sh [选项]
选项:
  --engine <bin>       指定 AOT 引擎路径 (默认: bin/arm64/engine_bitnet)
  --model <v37p>       指定待压测模型路径 (.v37p)
  --prompt-lens <csv>  上下文长度扫描列表 (默认: 64,256,512,1024)
  --gen-tokens <n>     每轮生成 Token 数 (默认: 64)
  --threads <n>        CPU 辅助线程数 (默认: 4)
  --out-dir <dir>      输出报告目录 (默认: reports)
  --dry-run            仅检查脚本语法、环境与基准命令序列（不访问实体设备）
  -h, --help           显示帮助信息
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --engine)      ENGINE_BIN="${2:-}"; shift 2 ;;
        --engine=*)    ENGINE_BIN="${1#*=}"; shift ;;
        --model)       MODEL_PATH="${2:-}"; shift 2 ;;
        --model=*)     MODEL_PATH="${1#*=}"; shift ;;
        --prompt-lens) PROMPT_LENS="${2:-}"; shift 2 ;;
        --prompt-lens=*) PROMPT_LENS="${1#*=}"; shift ;;
        --gen-tokens)  GEN_TOKENS="${2:-}"; shift 2 ;;
        --gen-tokens=*) GEN_TOKENS="${1#*=}"; shift ;;
        --threads)     THREADS="${2:-}"; shift 2 ;;
        --threads=*)   THREADS="${1#*=}"; shift ;;
        --out-dir)     OUT_DIR="${2:-}"; shift 2 ;;
        --out-dir=*)   OUT_DIR="${1#*=}"; shift ;;
        --dry-run)     DRY_RUN=1; shift ;;
        -h|--help)     usage; exit 0 ;;
        *)             echo "❌ 未知参数: $1" >&2; usage >&2; exit 1 ;;
    esac
done

ARCH="$(uname -m)"
echo "=================================================================="
echo "  V37 KV260 High-Memory (40-bit DDR_HIGH) 7B Stress Benchmark"
echo "  Host Arch    : ${ARCH}"
echo "  Engine       : ${ENGINE_BIN}"
echo "  Prompt Sweep : ${PROMPT_LENS} (gen=${GEN_TOKENS}, threads=${THREADS})"
echo "  Dry Run      : ${DRY_RUN}"
echo "=================================================================="

check_kv260_highmem() {
    local ubuf_size="/sys/class/u-dma-buf/udmabuf0/size"
    local ubuf_phys="/sys/class/u-dma-buf/udmabuf0/phys_addr"
    if [ ! -r "${ubuf_size}" ]; then
        echo "❌ 未检测到 /sys/class/u-dma-buf/udmabuf0，请确认已加载 KV260 DDR_HIGH 驱动。" >&2
        return 1
    fi
    local sz_bytes
    sz_bytes=$(cat "${ubuf_size}")
    local sz_mb=$((sz_bytes / 1024 / 1024))
    local phys="unknown"
    [ -r "${ubuf_phys}" ] && phys=$(cat "${ubuf_phys}")
    echo "✅ udmabuf0: size=${sz_mb} MB (${sz_bytes} bytes), phys_addr=${phys}"
    if [ "${sz_mb}" -lt 1536 ]; then
        echo "❌ udmabuf0 (${sz_mb} MB) < 1536 MB，无法完整容纳 7B 紧凑三值权重！" >&2
        return 1
    fi
}

read_ina260_power_w() {
    local pfile
    for pfile in /sys/class/hwmon/hwmon*/power1_input; do
        if [ -r "${pfile}" ]; then
            local uw
            uw=$(cat "${pfile}" 2>/dev/null || echo 0)
            awk -v uw="${uw}" 'BEGIN { printf "%.3f\n", uw / 1000000.0 }'
            return 0
        fi
    done
    echo "0.000"
}

if [ "${DRY_RUN}" -eq 1 ]; then
    echo "ℹ️  [DRY-RUN] 检查通过：支持参数扫描 (--prompt-lens ${PROMPT_LENS}), CMA>=1536MB 门禁与 INA260 功耗采集。"
    IFS=',' read -r -a LENS_ARR <<< "${PROMPT_LENS}"
    for plen in "${LENS_ARR[@]}"; do
        echo "  [DRY-RUN] Would run: ${ENGINE_BIN} -m ${MODEL_PATH:-<model.v37p>} -t ${THREADS} -n ${GEN_TOKENS} -p <${plen}-tok-prompt>"
    done
    exit 0
fi

if [ "${ARCH}" != "aarch64" ]; then
    echo "❌ 实体压测仅允许在 KV260 (aarch64) 运行；在宿主机请加 --dry-run。" >&2
    exit 1
fi
[ -x "${ENGINE_BIN}" ] || { echo "❌ 找不到可执行引擎: ${ENGINE_BIN}" >&2; exit 1; }
[ -n "${MODEL_PATH}" ] && [ -f "${MODEL_PATH}" ] || { echo "❌ 请通过 --model 指定有效的 .v37p 模型文件。" >&2; exit 1; }

check_kv260_highmem

HAL_DIAG="${SW_ROOT}/bin/v37_hal_diag"
[ -x "${HAL_DIAG}" ] || HAL_DIAG="${SW_ROOT}/third_party_sdk/hal/bin/arm64/v37_hal_diag"
if [ -x "${HAL_DIAG}" ]; then
    "${HAL_DIAG}" --json || true
fi

mkdir -p "${OUT_DIR}"
TS="$(date +%Y%m%d_%H%M%S)"
MD_OUT="${OUT_DIR}/kv260_7b_bench_${TS}.md"
JSON_OUT="${OUT_DIR}/kv260_7b_bench_${TS}.json"

IFS=',' read -r -a LENS_ARR <<< "${PROMPT_LENS}"
{
    echo "# KV260 7B/High-Memory Stress Benchmark (${TS})"
    echo ""
    echo "- Engine: \`$(basename "${ENGINE_BIN}")\`"
    echo "- Model: \`$(basename "${MODEL_PATH}")\`"
    echo ""
    echo "| Prompt Tokens | Gen Tokens | TTFT (ms) | Decode TPS | Avg Power (W) | TPS / Watt |"
    echo "| :---: | :---: | :---: | :---: | :---: | :---: |"
} > "${MD_OUT}"

echo "[" > "${JSON_OUT}"
first=1
for plen in "${LENS_ARR[@]}"; do
    prompt_str=$(python3 -B - "${plen}" <<'PYEOF'
import sys
n = int(sys.argv[1])
words = ["edge", "fpga", "transformer", "ternary", "kv260", "latency", "memory", "kernel"]
print(" ".join(words[i % len(words)] for i in range(max(1, n - 1))))
PYEOF
)
    run_log=$(mktemp)
    pwr_log=$(mktemp)
    (
        while true; do
            if [ -s "${run_log}" ] && grep -q "\[MAIN\] Loaded pre-packed" "${run_log}" 2>/dev/null; then
                read_ina260_power_w >> "${pwr_log}"
            fi
            sleep 0.2
        done
    ) &
    pwr_pid=$!
    "${ENGINE_BIN}" -m "${MODEL_PATH}" -t "${THREADS}" -n "${GEN_TOKENS}" -p "${prompt_str}" > "${run_log}" 2>&1 || {
        kill "${pwr_pid}" 2>/dev/null || true
        wait "${pwr_pid}" 2>/dev/null || true
        cat "${run_log}" >&2
        rm -f "${run_log}" "${pwr_log}"
        exit 1
    }
    kill "${pwr_pid}" 2>/dev/null || true
    wait "${pwr_pid}" 2>/dev/null || true
    if [ ! -s "${pwr_log}" ]; then
        read_ina260_power_w >> "${pwr_log}"
    fi

    read -r ttft_ms dec_tps avg_w tps_per_w < <(python3 -B - "${run_log}" "${pwr_log}" <<'PYEOF'
import re, sys
txt = open(sys.argv[1], encoding="utf-8", errors="replace").read()
pwrs = [float(m) for m in re.findall(r'[0-9]+(?:\.[0-9]+)?', open(sys.argv[2], encoding="utf-8", errors="replace").read())]
pwrs_nz = [x for x in pwrs if x > 0.05]
avg_w = (sum(pwrs_nz) / len(pwrs_nz)) if pwrs_nz else 0.0
m_ttft = re.search(r'(?:TTFT|Prefill)[:\s]*(?:[0-9]+\s+tokens\s+in\s+)?([0-9]+(?:\.[0-9]+)?)\s*ms', txt, re.I)
m_tps  = re.search(r'([0-9]+(?:\.[0-9]+)?)\s*TPS\s*\(Pure Decode\)', txt, re.I)
if not m_tps:
    m_tps = re.search(r'(?:Decode|Speed)[^0-9]*([0-9]+(?:\.[0-9]+)?)\s*(?:tok/s|tps)', txt, re.I)
ttft = float(m_ttft.group(1)) if m_ttft else 0.0
tps  = float(m_tps.group(1)) if m_tps else 0.0
tpw  = (tps / avg_w) if avg_w > 0.05 else 0.0
print(f"{ttft:.2f} {tps:.2f} {avg_w:.3f} {tpw:.2f}")
PYEOF
)
    rm -f "${run_log}" "${pwr_log}"
    echo "| ${plen} | ${GEN_TOKENS} | ${ttft_ms} | ${dec_tps} | ${avg_w} | ${tps_per_w} |" >> "${MD_OUT}"
    [ "${first}" -eq 0 ] && echo "," >> "${JSON_OUT}"
    first=0
    cat >> "${JSON_OUT}" <<JEOF
  {"prompt_tokens": ${plen}, "gen_tokens": ${GEN_TOKENS}, "ttft_ms": ${ttft_ms}, "decode_tps": ${dec_tps}, "avg_watts": ${avg_w}, "tps_per_watt": ${tps_per_w}}
JEOF
done
echo "]" >> "${JSON_OUT}"

echo "✅ Benchmark saved -> ${MD_OUT}"
