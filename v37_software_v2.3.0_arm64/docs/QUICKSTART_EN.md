# PulseEdge — Cross-Platform Low-Bit FPGA Edge LLM & Heterogeneous AI Acceleration Engine

> 🌐 **Language / 语言**: **English** | **[简体中文](README.md)**

> **Run local LLMs at up to `43 TPS` on a `6 ~ 7.5 W` edge FPGA while leaving `50% ~ 72%` of CLB LUTs and `95%+` of DSP slices available for your custom user logic.**
>
> Full-stack physical hardware validation is completed on **AMD Kria KV260** (with an out-of-the-box evaluation kit provided here). The underlying compute core and memory architecture scale seamlessly to larger **AMD ZynqMP (`XCZU7EV` / `XCZU9EG`)** devices and domestic FPGAs (**Pango Micro `PG2T390H`** / **Fudan Micro `FMQL100TAI`**).

![PulseEdge NPU vs ARM CPU Live Comparison](docs/assets/pulseedge_npu_vs_cpu_live.gif)

*Figure 1: Live KV260 Edge Studio screen capture (`Qwen3-0.6B INT4`) — FPGA NPU finishes 64 tokens in **3.4 s** (**`30.41 tok/s`**, **`6.57 W`**, **`4.63 tok/J`**, **`5579.6 /s`** peak DMA IRQs), while the onboard quad-core ARM CPU is still stuck in prompt prefill after `18.7 s` (`0.29 tok/s`, `0 /s` IRQs), locking **`104.9×` decode speedup** and **`66.1×` energy-efficiency gain**.*

<details>
<summary>View `Falcon3-1B` (1.58-bit Ternary) side-by-side comparison screenshot (`40.5×` speedup @ `6.3 W`)</summary>

![PulseEdge NPU vs ARM CPU Falcon3-1B Live Comparison](docs/assets/demo_npu_vs_cpu.png)

*Full run comparison (`Falcon3-1B`) — **`40.5×` decode speedup** and **`29.6×` energy-efficiency gain** (`4.44` vs `0.15 tok/J`) over the onboard quad-core ARM CPU, measured at **`6.3 W`** total board power with **`2639.6 /s`** peak DMA interrupts vs **`0 /s`** on CPU.*

</details>

---

## Core Value Highlights (Why PulseEdge)

| Dimension | Measured Result | Engineering & Business Value |
| :--- | :--- | :--- |
| **Ultra-Low-Power Edge Compute** | **`6 ~ 7.5 W`** measured KV260 board power, **`40+ TPS`** on `Falcon3-1B`, **`~25 TPS`** on `BitNet-2B`, up to **`40.5×` speedup** & **`29.6×` efficiency** vs onboard 4-core ARM CPU | Eliminates discrete GPUs and bulky thermal modules; fits industrial terminals, mobile robotics, and air-gapped edge boxes |
| **Co-Processor Silicon Footprint** | Full-chip 6-port direct-attached PnR uses only **`2.88% ~ 4.49%` DSP** and **`27.64% ~ 49.58%` LUTs** (`300.03 MHz, TNS=0`) | Not a chip-hogging demo — **leaves `50% ~ 72%` LUTs and `95%+` DSPs** free for customer vision, motor control, and fieldbus IP |
| **Single-Bitstream Multi-Precision** | Zero FPGA re-flashing across **1.58-bit Ternary + 4-bit INT4 + Semantic Embedding**, **`< 2 ms`** multi-model hot switching in RAM | Concurrently serve chat, tool calling, and local RAG embeddings on one board; **`30.54 TPS`** dual-model concurrency with zero SD reads |
| **Cross-Platform & Drop-In APIs** | **`0-URAM` pure-BRAM** graceful degradation for multi-vendor FPGAs; native **OpenAI / ONNX / llama.cpp** compatibility | Zero code changes for existing AI applications; hardware architecture stays portable across FPGA families |

---

## System & Hardware Architecture

```mermaid
flowchart LR
    App["Applications: Offline Assistant / RAG / Sensor Anomaly Detection"] --> IF["Standard APIs: OpenAI HTTP/SSE :8081 / ORT EP / ggml / CLI"]
    IF --> ENG["PulseEdge Engine & HAL: 40-bit High-Mem CMA Pool (up to 2 GB) / <2 ms Hot Switch"]
    ENG --> DMA["6-Port 1:1 Direct DMA: Arbitration-Free (-2K+ LUT) / Linear 1->4ch Scaling"]
    DMA --> NPU["PulseEdge Unified Low-Bit Core (4x64 PE): Single-Bitstream Ternary + INT4 (<4.5% DSP)"]
```

---

## 1. KV260 Live Hardware Benchmarks (100% Physical Board)

> **Measurement Conditions**: AMD Kria KV260 (`xck26-sfvc784-2LV-c`), Ubuntu 22.04 ARM64, 6-Port 1:1 Direct DMA + `16 KB` Bank-Skew + 40-bit High-Mem CMA, **`6 ~ 7.5 W` total board inference power** (measured via onboard TI INA260), Vivado 2025.2 full-chip `300.03 MHz` sign-off (`TNS = 0`), plus 10-round zero-drift stress test at `300/375 MHz` (`MaxDiff = 0.0000`).

### 1.1 Decode Throughput (Bare-Metal CLI Peak vs 5-Model Resident SSE)

| Model | Quantization / Mode | Weight CMA | Single-Model CLI (`250/300` → `300/375 MHz`) | 5-Model Resident SSE | Typical Use Case |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Qwen2.5-0.5B** | INT4 (Mode 1) | Lightweight | `39.85` → **`43.01 TPS`** | — | Ultra-low-latency command parsing |
| **Falcon3-1B** | 1.58-bit Ternary (Mode 6) | `231.8 MB` | `38.13` → **`40.45 ~ 40.71 TPS`** | `29.73 TPS` | High-speed edge dialogue |
| **Qwen3-0.6B** | INT4 (Mode 1) | `259.0 MB` | `33.24` → **`35.87 TPS`** | `28.54 TPS` | Structured JSON & `tools` hardware control |
| **Bonsai-1.7B** | 1.58-bit Ternary (Mode 4) | `381.5 MB` | `24.56 ~ 26.88` → **`26.62 ~ 29.98 TPS`** | `22.15 TPS` | Balanced ternary reasoning |
| **BitNet-2B** | 1.58-bit Ternary (Mode 6) | `431.3 MB` | `23.64 ~ 24.10` → **`23.19 ~ 24.91 TPS`** | `19.70 TPS` | 2B-parameter local LLM |
| **Qwen2.5-1.5B** | INT4 (all 28/28 layers in CMA) | 40-bit pool | `14.37` → **`16.00 TPS`** | — | High-accuracy 1.5B INT4 |
| **BitNet-Embed-270M / 0.6B** | 1.58-bit Embedding (Mode 6) | `38.3 MB` (270M) | **`67.14` / `52.26 TPS`** | Resident ms-level | Local RAG semantic vector extraction |

*Note: 5-model resident SSE streaming numbers were measured at `300/375 MHz`, `1341.8 MB` CMA, and context length `-c 512`.*

- **Factory Default 3-Model RAM-Locked Residency**: Preloads `Bonsai-1.7B` + `Qwen3-0.6B (INT4)` + `BitNet-Embed-270M`, occupying **`678.8 / 1600.0 MB`** CMA and `714.2 MB <= 860 MB` CPU vocabulary cache budget — delivering **`< 2 ms` model switching and dual-model concurrency with zero SD-card reads**.
- **Dual-Model Concurrency**: `Falcon3-1B` + `Qwen3-0.6B (INT4)` executing concurrently reach **`30.54 TPS`** combined (`0 MB` CMA reload).
- **Multi-Channel DMA Scaling**: `BitNet-2B` scales linearly across `1 → 2 → 4` DMA channels from **`6.79 → 15.65 → 25.58 TPS`**.
- **Throughput Reporting & CPU Ablation**: Non-streaming calls (`stream: false`) include prompt prefill TTFT (`~550 ~ 990 ms`) in end-to-end latency. Measure pure decode throughput using `"stream": true` or `Decode TPS` in CLI logs. Set `DISABLE_V37=1` to disable FPGA acceleration and reproduce onboard 4-core ARM Cortex-A53 ablation baselines (see Section 4 of [docs/API_USAGE.md](docs/API_USAGE.md)).

![PulseEdge KV260 Benchmark, DMA Scaling & Vivado PPA Overview](docs/assets/benchmark_overview_1400x820.png)

![PulseEdge Dual-Model Concurrency & Live Hardware Oscilloscope](docs/assets/pulseedge_dual_model_scope_live.gif)

*Figure 2: Heterogeneous dual-model concurrency + live 4Hz hardware oscilloscope capture on KV260 — `Bonsai-1.7B` (2-bit Ternary, `17.44 tok/s`) and `Qwen3-0.6B` (4-bit INT4, `13.84 tok/s`) co-resident in the 1600 MB CMA pool deliver **`25.98 tok/s`** combined with **`130` token-level microcode switches (`<5μs`)**, **`0 MB`** weight reload, **`6.74 W`** board power, and **`4270 /s`** peak green IRQ bursts.*

<details>
<summary>View `Falcon3-1B + Qwen3-0.6B` dual-model concurrency screenshot (`27.82 tok/s` / `6.27 W`)</summary>

![PulseEdge Dual-Model Concurrent Inference](docs/assets/demo_dual_model_concurrency.jpg)

*Dual-model concurrency capture (`Falcon3-1B 1.58-bit Ternary` + `Qwen3-0.6B 4-bit INT4`) — **`27.82 tok/s`** combined with **`222` token-level microcode switches (`<5μs`)**, **`0 MB`** weight reload, **`6.27 W`** board power, and **`3288 /s`** peak DMA IRQs.*

</details>

---

## 2. FPGA Resource Utilization (PPA) & Multi-Platform Roadmap

### 2.1 KV260 Full-Chip 6-Port Direct-Attached PnR Results (Vivado 2025.2 @ `300.03 MHz`)

| Full-Chip Bitstream Profile | Capabilities / On-Chip Buffer | CLB LUTs (Used / Free) | CLB FFs (%) | BRAM Tiles (%) | URAM (%) | DSP48E2 (Used / Free) | Timing Sign-Off (`300.03 MHz`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Unified INT4 + Ternary** *(Default in kit)* | INT4 + Ternary<br>`1024/2048` | `58,066` (**49.58%** / **50.42%** free) | `51,258` (21.88%) | `91.5` (63.54%) | `4` (6.25%) | `56` (**4.49%** / **95.51%** free) | `WNS=0.000ns` · `TNS=0.000ns` |
| **Compact BRAM** | INT4 + Ternary<br>`512/1024` | `58,104` (**49.61%** / **50.39%** free) | `51,729` (22.08%) | `81.0` (**56.25%**) | `4` (6.25%) | `56` (**4.49%** / **95.51%** free) | `WNS=+0.030ns` · `TNS=0.000ns` |
| **7B Minimal Pure Ternary** | Pure Ternary<br>`1024/2048` | `32,373` (**27.64%** / **72.36%** free) | `35,274` (15.06%) | `91.5` (63.54%) | `4` (6.25%) | `36` (**2.88%** / **97.12%** free) | `WNS=+0.022ns` · `TNS=0.000ns` |

- **6-Port Arbitration-Free Gain**: Replacing shared AXI SmartConnect with 1:1 direct HP port connections saves **`2,033 ~ 2,201 LUTs`** and **`2,863 ~ 3,535 FFs`** while unlocking a **40-bit High-Mem 2 GB CMA pool** and dedicated bus isolation alongside hardware VCU video pipelines.
- **`0-URAM` Lossless Fallback**: For devices without UltraRAM, disabling URAM automatically maps `4` URAM blocks to `32` standard BRAM tiles with only a `5`-LUT delta (`25,842` vs `25,837`) and identical timing characteristics.
- **Whole-Chip Estimation Formula**:
  `Full-Chip FPGA Resources ≈ Compute Core OOC + 6-Port 40-bit DMA Shell (~6.5K LUTs / 11.6K FFs / 45 BRAM / 0 URAM / 0 DSP)`

**Unified INT4 + Ternary Profile (Default: 50.4% LUTs & 1,192 DSPs reserved for user IP)**

![KV260 Full-Chip Unified INT4+Ternary Resources](docs/assets/ppa_unified_int4.png)

**7B Minimal Pure Ternary Profile (72.4% LUTs & 1,212 DSPs reserved for user IP)**

![KV260 Full-Chip 7B Minimal Pure Ternary Resources](docs/assets/ppa_ternary_7b.png)

### 2.2 Multi-Platform / Cross-Vendor FPGA Resource & 7B/14B Throughput Roadmap

> **Hardware Validation Boundary Disclaimer**: Physical board verification is strictly limited to **AMD Kria KV260**. All projections below for higher-capacity AMD ZynqMP devices and domestic FPGAs are **offline EDA projection models** calibrated from Vivado 2025.2 OOC synthesized netlists (compute-core OOC figures; integrating the 6-port 40-bit DMA shell adds ~`6.5K LUT / 45 BRAM / 0 DSP`).

| Target Platform / Device | Validation Status | Core Config | LUT % | BRAM % | URAM | DSP % | Est. Fmax | Peak GOPS | Est. 7B TPS | Est. 14B TPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **AMD KV260 (`xck26`)** | Physical Board Verified | `4×64PE` Pure Ternary | `22.06%`<br>*(Full: 27.64%)* | `32.29%`<br>*(Full: 63.54%)* | `4 / 64` | `2.88%` | `261.1 MHz` *(OOC anchor; 375 MHz on board)* | `133.7` | `8.42` | N/A |
| **AMD XCZU7EV** | Offline EDA Projection | `8×64PE` Unified INT4 | `43.83%` | `17.31%` | `8 / 96` | `6.48%` | `261.1 MHz` | `267.4` | `17.31` | `8.55` |
| **AMD XCZU9EG** | Offline EDA Projection | `8×64PE` 0-URAM Pure BRAM | `36.85%` | `12.94%` | `0 / 0` | `4.44%` | `261.1 MHz` | `267.4` | `19.78` | `9.77` |
| **Pango Micro Titan-2 `PG2T390H`** | Offline EDA Projection | `4×64PE` Pure Ternary | `11.25%` | `16.35%` | `0 / 0` | `4.29%` | `185 MHz` | `94.7` | `6.07` | N/A |
| **Pango Micro Titan-2 `PG2T390H`** | Offline EDA Projection | `8×64PE` (28nm throughput) | `24.26%` | `24.58%` | `0 / 0` | `13.33%` | `175 MHz` | `179.2` | `10.01` | `4.94` |
| **Fudan Micro `FMQL100TAI`** | Offline EDA Projection | `8×64PE` Pure Ternary | `13.19%` | `16.03%` | `0 / 0` | `5.54%` | `220 MHz` | `225.3` | `13.46` | `6.65` |

---

## 3. 1-Click KV260 Deployment & Quickstart

This evaluation kit delivers ready-to-run deployment scripts, FPGA bitstream firmware, stripped ARM64 inference binaries/libraries, and standard ecosystem wrappers for **AMD Xilinx Kria KV260**.

> **Naming Note**: Directory names, binaries, shared libraries, and systemd unit names in this `v2.3.0` KV260 evaluation kit retain the `v37_*` compatibility prefix for seamless interoperability with existing firmware and scripts, and will unify under `pulseedge_*` in upcoming multi-board releases.

<details>
<summary>Expand KV260 Evaluation Kit Directory Structure</summary>

```text
v37_kv260_eval_kit_v2.3.0/
├── LICENSE                          # Three-tier split license (BSD-3-Clause + Evaluation EULA)
├── THIRD_PARTY_NOTICES.md           # Full MIT texts & upstream licenses (incl. Gemma/Falcon3/Bonsai)
├── README.md                        # Chinese README & quickstart
├── README_EN.md                     # English README & quickstart
├── docs/
│   ├── API_USAGE.md                 # OpenAI HTTP/SSE, ONNX EP, ggml & CLI API reference
│   └── assets/                      # Live KV260 benchmark & Vivado PnR screenshots
├── deploy_to_kv260.sh               # 1-click PC -> KV260 deployment & systemd setup script
├── firmware/
│   ├── v37_kv260.bit.bin            # KV260 unified accelerator bitstream (4-DMA 4x64PE INT4+Ternary)
│   ├── v37_kv260.dtbo               # High-Mem 40-bit device tree overlay
│   └── shell.json
├── models/
│   ├── MODELS_README.txt            # 5 standard .v37p models & CMA footprint table
│   └── (*.v37p weights; included in full bundle or downloaded from Release)
└── v37_software_v2.3.0_arm64/       # Stripped ARM64 binaries, shared libs, Edge Studio & public headers
    ├── bin/                         # v37_server, semantic_engine, engine_*, v37_hw_setup
    ├── lib/                         # libv37_hal.so*, libv37_ort_ep.so, libggml-v37.so, libllama*
    ├── include/                     # v37_hal.h, v37_ort_ep.h, ggml-backend-v37.h, v37_container_spec.h
    ├── ort_ep/python/               # v37_ort_session.py (Python ONNX EP wrapper)
    ├── edge_studio/                 # Live Edge Studio web dashboard & autostart scripts
    └── tools/                       # check_v37p_compat.py, check_hw_health.sh, kv260_7b_bench.sh
```

</details>

### 3.1 Prerequisites
1. **Host PC (Linux / macOS / WSL2)**: `ssh`, `scp`, `tar`, `python3` (`rsync` recommended for resumable model transfer), and SSH access (`sudo`) to the KV260 board.
2. **Target KV260 Board**: Ubuntu 22.04 ARM64. Full installation (including 5 `.v37p` models, firmware, and binaries) requires ~**3.8 GB** free disk space; software/UI-only upgrades (`--skip-models`) require ~**300 MB**. `deploy_to_kv260.sh` checks available space up front and aborts safely without modifying files if space is insufficient.
3. **Models & License**:
   - Place the `.v37p` weights in `./models/` (or download them from the GitHub Release / pass `--models-dir <dir>`).
   - If you have been issued a board-specific `v37.lic`, pass `--lic <path>` (existing board `v37.lic` files are automatically preserved across upgrades).

### 3.2 Run 1-Click Deployment

```bash
tar -xzf v37_kv260_eval_kit_v2.3.0.tar.gz
cd v37_kv260_eval_kit_v2.3.0

# Case A: Models placed in ./models/ with board license file
bash deploy_to_kv260.sh ubuntu@<kv260-ip> --lic /path/to/v37.lic

# Case B: Models located in a separate local directory
bash deploy_to_kv260.sh ubuntu@<kv260-ip> --models-dir /path/to/your_v37p_models --lic /path/to/v37.lic

# Case C: Board already has models & license; upgrade software and Web Studio only
bash deploy_to_kv260.sh ubuntu@<kv260-ip> --skip-models
```

### 3.3 Post-Deployment Usage & Service Management

Once deployed (and `~25–40s` after every reboot):

- **Live Edge Studio Web Dashboard**: `http://<kv260-ip>:8080/`
  - **Tab 1**: NPU vs ARM CPU live comparison & concurrent dual-model millisecond hot-switching;
  - **Tab 2**: USB 2K camera / sample video + microphone SPL + PWM thermal fan control + ONNX PatchTST closed-loop patrol;
  - **Tab 3**: Single-bitstream hot switching across 1.58-bit Ternary / Qwen3 INT4 / Embeddings & HAL board telemetry;
  - **Tab 4**: Natural-language `tools` hardware control demo & 30-second client snippets;
  - **Tab 5**: Vivado 2025.2 PPA breakdown & integration quick reference;
  - **Tab 6**: CMA residency & memory configurator (manual load/unload, real-time CMA & CPU vocabulary budget warnings, custom boot presets).
- **OpenAI-Compatible REST/SSE Endpoint**: `http://<kv260-ip>:8081/v1` (for standalone `v37_server` benchmarking or bare-metal CLI runs after stopping Edge Studio, see Sections 1.6 and 4 of [docs/API_USAGE.md](docs/API_USAGE.md)).

```bash
# Inspect service status and recent logs
sudo systemctl status v37-edge-studio.service
journalctl -u v37-edge-studio.service -n 80 --no-pager

# Restart or stop Edge Studio
sudo systemctl restart v37-edge-studio.service
sudo systemctl stop v37-edge-studio.service

# Query live server health & resident CMA slots
curl -s http://127.0.0.1:8081/health
```

---

## 4. Licensing & Third-Party Notices

This repository uses a **Three-Tier Split License** (see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for complete terms):

- **Integration Scripts, Public Headers, Python/Web Examples & Documentation (`Part 1`)**: Licensed under **`BSD-3-Clause`** (full verbatim text & disclaimer in [LICENSE](LICENSE)), with an explicit **Hardware & Patent Scope Exclusion** (no patent/architecture license to RTL, bitstreams, or precompiled engines).
- **FPGA Bitstreams, Device Trees, Precompiled Binaries/HAL Libraries & Demo Media (`Part 2`)**: Licensed under the **PulseEdge Evaluation-Only EULA** — free for internal, non-commercial evaluation and prototyping on supported hardware; reverse engineering, license bypass, and unauthorized commercial deployment or redistribution are strictly prohibited. Commercial inquiries: **jeremmymacaullay@sohu.com**.
- **Third-Party Libraries & Model Weights (`Part 3`)**: Bundled `llama.cpp / ggml`, `cpp-httplib`, and `nlohmann/json` are licensed under **MIT** (full text in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)). Externally hosted `.v37p` model weights remain subject to their respective upstream terms: **Apache-2.0** (Qwen3 / PrismML Bonsai), **MIT** (BitNet-2B / BitNet-Embed-270M), **TII Falcon-LLM License 2.0** (Falcon3-1B), and **Google Gemma Terms of Use** (BitNet-Embed-270M Gemma 3 backbone & tokenizer).
