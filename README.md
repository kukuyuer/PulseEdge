# PulseEdge — 跨平台低比特 FPGA 端侧大模型与异构 AI 加速引擎

> 🌐 **语言 / Language**: **简体中文** | **[English](README_EN.md)**

> **在 `6 ~ 7.5 W` 实际整板推理功耗的边缘 FPGA 上，以最高 `43 TPS` 运行本地大模型，同时为客户自研逻辑保留 `50% ~ 72%` 芯片逻辑（LUT）与 `95%+` DSP 乘法器。**
>
> 当前已完成实体板卡全栈验证的平台为 **AMD Kria KV260**（提供即拆即用评估交付包）；底层计算核心与存储架构支持向大容量 **AMD ZynqMP（`XCZU7EV` / `XCZU9EG`）** 及 **国产 FPGA（紫光同创 / 复旦微）** 平滑扩展。

![PulseEdge NPU vs ARM CPU 实时同屏对决](docs/assets/pulseedge_npu_vs_cpu_live.gif)

*图 1：KV260 实板 Edge Studio 实时录屏对决（`Qwen3-0.6B INT4`）—— FPGA NPU **3.4 秒完成 64 词输出**（解码 **`30.41 词/s`**、整板功耗 **`6.57 W`**、能效 **`4.63 tok/J`**、硬件中断峰值 **`5579.6 /s`**），而同板纯 4 核 ARM CPU 运行 `18.7 s` 仍卡在输入预填充（`0.29 词/s`、`0 /s` 中断），实测锁定 **`104.9×` 解码加速比**与 **`66.1×` 能效比提升**。*

<details>
<summary>查看 `Falcon3-1B`（1.58-bit 三值）同屏完整对照实测截图（`40.5×` 加速比 / `6.3 W`）</summary>

![PulseEdge NPU vs ARM CPU Falcon3-1B 同屏实测](docs/assets/demo_npu_vs_cpu.png)

*静态全量对决对照（`Falcon3-1B`）—— 相对同板纯 4 核 ARM CPU 实现 **`40.5×` 解码加速比** 与 **`29.6×` 能效比提升**（`4.44` vs `0.15 tok/J`），期间实测整板功耗 **`6.3 W`**，硬件中断峰值 **`2639.6 /s`** vs 纯 CPU **`0 /s`**。*

</details>

---

## 核心价值速览（为什么选择 PulseEdge）

| 核心维度 | 实测表现 | 对业务与工程的直接价值 |
| :--- | :--- | :--- |
| **极低功耗端侧算力** | KV260 整板实测推理功耗 **`6 ~ 7.5 W`**，`Falcon3-1B` 达 **`40+ TPS`**，`BitNet-2B` 达 **`~25 TPS`**，相对同板纯 4 核 ARM CPU 实测高达 **`40.5×` 加速比**与 **`29.6×` 能效比提升** | 无需独立 GPU 与庞大散热模组，可直接部署于工业终端、机器人本体与离线边缘设备 |
| **协处理器级极省芯片** | 全芯片 6 端口直连布局布线仅占 **`2.88% ~ 4.49%` DSP** 与 **`27.64% ~ 49.58%` LUT**（`300.03 MHz, TNS=0`） | 不是“占满整颗芯片的 Demo”——**留出 `50% ~ 72%` 逻辑与 `95%+` DSP** 给用户自研视觉、控制与总线 |
| **单比特流多精度热切换** | 免重刷 FPGA，同时支持 **1.58-bit 三值 + 4-bit INT4 + 语义 Embedding**，多模型锁内存 **`< 2 ms`** 切换 | 单板并发跑对话、工具调用与本地 RAG 向量检索，双模型并发 **`30.54 TPS`**、零读 SD 卡 |
| **跨平台与零改造接入** | 支持 **`0-URAM` 纯 BRAM** 无损退化，面向 ZynqMP 大容量及国产 FPGA 扩展；原生兼容 **OpenAI / ONNX / llama.cpp** | 既有业务软件零代码迁移；底层硬件架构可跨厂商器件复用 |

---

## 系统与硬件架构全景

```mermaid
flowchart LR
    App["上层应用: 对话助手 / RAG / 传感器异常检测"] --> IF["标准生态接口: OpenAI HTTP·SSE :8081 / ORT EP / ggml / CLI"]
    IF --> RT["PulseEdge 异构引擎与 HAL: 40-bit High-Mem CMA 显存池 最高2GB · 多模型毫秒热切"]
    RT --> DMA["6 端口 1:1 直连 DMA: 去仲裁省 2K+ LUT · 1→4 通道线性提速"]
    DMA --> NPU["PulseEdge 低比特统一计算核 4x64PE: 单比特流三值+INT4 · 仅占 <4.5% DSP"]
```

---

## 一、KV260 实板推理性能实测（100% 物理真机）

> **实测口径**：AMD Kria KV260（`xck26-sfvc784-2LV-c`）· Ubuntu 22.04 ARM64 · 6 端口 1:1 直连 DMA + `16 KB` Bank-Skew + 40-bit High-Mem CMA · **实际运行大模型推理整板功耗 `6 ~ 7.5 W`**（TI INA260 板载实测）· Vivado 2025.2 全芯片 `300.03 MHz` 时序签核（`TNS = 0`），并在实板 `300/375 MHz` 通过 10 轮零漂移压测（`MaxDiff = 0.0000`）。

### 1.1 代表模型纯解码吞吐（裸机 CLI 峰值 vs 多模型常驻 SSE）

| 模型 | 量化精度 / 模式 | 权重 CMA 占用 | 单模型 CLI（`250/300` → `300/375 MHz`） | 5 模型常驻 SSE 流式 | 典型场景 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Qwen2.5-0.5B** | INT4 (Mode 1) | 轻量 | `39.85` → **`43.01 TPS`** | — | 超低延迟轻量指令 |
| **Falcon3-1B** | 1.58-bit 三值 (Mode 6) | `231.8 MB` | `38.13` → **`40.45 ~ 40.71 TPS`** | `29.73 TPS` | 端侧高速主力对话 |
| **Qwen3-0.6B** | INT4 (Mode 1) | `259.0 MB` | `33.24` → **`35.87 TPS`** | `28.54 TPS` | 结构化 JSON / `tools` 控硬件 |
| **Bonsai-1.7B** | 1.58-bit 三值 (Mode 4) | `381.5 MB` | `24.56 ~ 26.88` → **`26.62 ~ 29.98 TPS`** | `22.15 TPS` | 三值紧凑逻辑主力 |
| **BitNet-2B** | 1.58-bit 三值 (Mode 6) | `431.3 MB` | `23.64 ~ 24.10` → **`23.19 ~ 24.91 TPS`** | `19.70 TPS` | 20 亿参数本地大模型 |
| **Qwen2.5-1.5B** | INT4 (全 28/28 层 CMA) | 40-bit 池 | `14.37` → **`16.00 TPS`** | — | 高精度 INT4 1.5B |
| **BitNet-Embed-270M / 0.6B** | 1.58-bit 向量 (Mode 6) | `38.3 MB` (270M) | **`67.14` / `52.26 TPS`** | 常驻毫秒响应 | 本地 RAG 语义向量提取 |

*注：5 模型常驻 SSE 流式实测条件为 `300/375 MHz` 超频档、`1341.8 MB` CMA、上下文 `-c 512`。*

- **出厂默认 3 模型锁内存常驻**：预载 `Bonsai-1.7B` + `Qwen3-0.6B (INT4)` + `BitNet-Embed-270M`，CMA 合计仅占 **`678.8 / 1600.0 MB`**，CPU 词表合计 `714.2 MB <= 860 MB` 安全预算，**切模与双模并发 `< 2 ms` 零读 SD 卡**。
- **双模型并发实测**：`Falcon3-1B` + `Qwen3-0.6B (INT4)` 并发推理合计 **`30.54 TPS`**（`0 MB` CMA 重载）。
- **多通道 DMA 线性扩展实测**：`BitNet-2B` 从 `1 → 2 → 4 DMA` 实测解码吞吐为 **`6.79 → 15.65 → 25.58 TPS`**。
- **吞吐口径与纯 CPU 对照说明**：非流式（`stream: false`）总耗时会把 Prompt Prefill 首字延迟（TTFT 约 `550 ~ 990 ms`）计入分母；评估纯解码吞吐请开启 `"stream": true` 或查看 CLI 日志 `Decode TPS`。支持通过环境变量 `DISABLE_V37=1` 一键关闭 NPU 加速，复现同板 4 核 ARM Cortex-A53 消融对照（命令见 [docs/API_USAGE.md](docs/API_USAGE.md) 第 4 节）。

![PulseEdge KV260 实板推理性能、DMA 线性扩展与芯片余量全景](docs/assets/benchmark_overview_1400x820.png)

![PulseEdge 一芯双脑异构并发与实时硬件示波器实录](docs/assets/pulseedge_dual_model_scope_live.gif)

*图 2：“一芯双脑”异构双模型并发与 4Hz 实时硬件示波器录屏 —— `Bonsai-1.7B`（2-bit 三值，`17.44 词/s`）与 `Qwen3-0.6B`（4-bit INT4，`13.84 词/s`）同驻 1600 MB CMA 池并发推理，合并吞吐 **`25.98 词/s`**，Token 级微码热切 **`130 次 (<5μs)`**、**`0 MB`** 权重重载，并发整板功耗 **`6.74 W`**、绿色中断脉冲峰值 **`4270 /s`**。*

<details>
<summary>查看 `Falcon3-1B + Qwen3-0.6B` 双模型并发实测截图（`27.82 词/s` / `6.27 W`）</summary>

![PulseEdge 一芯双脑双模型同屏并发推理实测](docs/assets/demo_dual_model_concurrency.jpg)

*双模型并发对照（`Falcon3-1B 1.58-bit 三值` + `Qwen3-0.6B 4-bit INT4`）—— 合并吞吐 **`27.82 词/s`**，Token 级微码热切 **`222 次 (<5μs)`**、**`0 MB`** 权重重载，并发整板功耗 **`6.27 W`**、中断峰值 **`3288 /s`**。*

</details>

---

## 二、FPGA 资源占用（PPA）与多平台扩展路线

### 2.1 KV260 全芯片 6 端口直连布局布线实测（Vivado 2025.2 @ `300.03 MHz`）

| 全芯片比特流档位 | 能力 / 片上缓冲 | CLB LUTs（占用 / 余量） | CLB FFs (%) | BRAM Tile (%) | URAM (%) | DSP48E2（占用 / 余量） | 时序签核（`300.03 MHz`） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **全兼容 INT4 + 三值版** *(当前评估包默认)* | INT4 + 三值<br>`1024/2048` | `58,066` (**49.58%** / 余 **50.42%**) | `51,258` (21.88%) | `91.5` (63.54%) | `4` (6.25%) | `56` (**4.49%** / 余 **95.51%**) | `WNS=0.000ns` · `TNS=0.000ns` |
| **省 BRAM 紧凑版** | INT4 + 三值<br>`512/1024` | `58,104` (**49.61%** / 余 **50.39%**) | `51,729` (22.08%) | `81.0` (**56.25%**) | `4` (6.25%) | `56` (**4.49%** / 余 **95.51%**) | `WNS=+0.030ns` · `TNS=0.000ns` |
| **7B 极简纯三值版** | 纯三值<br>`1024/2048` | `32,373` (**27.64%** / 余 **72.36%**) | `35,274` (15.06%) | `91.5` (63.54%) | `4` (6.25%) | `36` (**2.88%** / 余 **97.12%**) | `WNS=+0.022ns` · `TNS=0.000ns` |

- **6 端口 1:1 直连去仲裁红利**：去掉多路共享 SmartConnect 互联后，直接净省 **`2,033 ~ 2,201 LUT`** 与 **`2,863 ~ 3,535 FF`**，并支持 **40-bit High-Mem 2 GB 连续 CMA 显存池**；启用硬核视频编解码（VCU）时可隔离总线端口，保证视频流与 AI 互不抢占带宽。
- **0-URAM 无损退化**：针对不含 UltraRAM 的 FPGA 器件，关闭 URAM 后 `4` 块 URAM 自动等价映射为 `32` 块标准 BRAM，LUT 仅差 `5` 颗（`25,842 vs 25,837`），主频特性保持一致。
- **跨平台整片资源快速估算公式**：
  `整片 FPGA 资源估算 ≈ 计算核 OOC 实测 + 6 端口 40-bit DMA 壳体（约 6.5K LUT / 11.6K FF / 45 BRAM / 0 URAM / 0 DSP）`

**全芯片全兼容 INT4 + 三值版（当前评估包默认：LUT 余 50.4% / DSP 留给客户 1,192 颗）**

![KV260 全芯片全兼容 INT4+三值资源占用](docs/assets/ppa_unified_int4.png)

**全芯片 7B 极简纯三值版（LUT 余 72.4% / DSP 留给客户 1,212 颗）**

![KV260 全芯片 7B 极简纯三值资源占用](docs/assets/ppa_ternary_7b.png)

### 2.2 多平台 / 跨厂商 FPGA 资源与 7B/14B 吞吐推演路线

> **硬件验证边界声明**：当前物理实体板卡验证严格限定为 **AMD Kria KV260**；下表中其余大容量 AMD ZynqMP 及国产 FPGA 数据均为以 Vivado 2025.2 OOC 实测网表为物理锚点校准得到的**纯离线 EDA 推演模型**（均为计算核 OOC 口径；整片集成 6 端口 40-bit DMA 壳体时需按上式叠加约 `6.5K LUT / 45 BRAM / 0 DSP` 开销）。

| 目标平台 / 器件 | 验证状态 | 核心配置 | LUT 占用% | BRAM 占用% | URAM | DSP 占用% | 预估主频 | 峰值算力 (GOPS) | 7B 预估 TPS | 14B 预估 TPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **AMD KV260 (`xck26`)** | 物理实板已验证 | `4×64PE` 纯三值 | `22.06%`<br>*(全芯片 27.64%)* | `32.29%`<br>*(全芯片 63.54%)* | `4 / 64` | `2.88%` | `261.1 MHz` *(OOC 锚点；实板已跑通 375 MHz)* | `133.7` | `8.42` | N/A |
| **AMD XCZU7EV** | 离线 EDA 推演 | `8×64PE` Unified INT4 | `43.83%` | `17.31%` | `8 / 96` | `6.48%` | `261.1 MHz` | `267.4` | `17.31` | `8.55` |
| **AMD XCZU9EG** | 离线 EDA 推演 | `8×64PE` 0-URAM 纯 BRAM | `36.85%` | `12.94%` | `0 / 0` | `4.44%` | `261.1 MHz` | `267.4` | `19.78` | `9.77` |
| **紫光同创 Titan-2 `PG2T390H`** | 离线 EDA 推演 | `4×64PE` 纯三值 | `11.25%` | `16.35%` | `0 / 0` | `4.29%` | `185 MHz` | `94.7` | `6.07` | N/A |
| **紫光同创 Titan-2 `PG2T390H`** | 离线 EDA 推演 | `8×64PE` 28nm 吞吐补偿 | `24.26%` | `24.58%` | `0 / 0` | `13.33%` | `175 MHz` | `179.2` | `10.01` | `4.94` |
| **复旦微 `FMQL100TAI`** | 离线 EDA 推演 | `8×64PE` 纯三值 | `13.19%` | `16.03%` | `0 / 0` | `5.54%` | `220 MHz` | `225.3` | `13.46` | `6.65` |

---

## 三、KV260 评估包一键部署与快速体验

本交付包为 **AMD Xilinx Kria KV260** 提供即拆即用的本地一键部署脚本、FPGA 硬件加速比特流、已剥离调试符号的 ARM64 推理服务与生态插件（不含独立图运行时组件）。

> **命名说明**：当前 KV260 `v2.3.0` 评估交付包中的目录名、二进制、动态库与系统服务名沿用内部兼容前缀（`v37_*`），确保与既有固件及脚本 100% 兼容，后续多板卡大版本将统一为 `pulseedge_*` 命名。

<details>
<summary>展开查看当前 KV260 评估包目录结构</summary>

```text
v37_kv260_eval_kit_v2.3.0/
├── LICENSE                          # 三层分层许可协议（BSD-3-Clause + Evaluation EULA）
├── THIRD_PARTY_NOTICES.md           # 第三方开源库完整文本与 5 模型上游协议/Gemma/Falcon3 声明
├── README.md                        # 中文项目说明与快速使用指南
├── README_EN.md                     # English documentation & quickstart
├── docs/
│   ├── API_USAGE.md                 # 四大对外标准接口使用手册与代码范例
│   └── assets/                      # KV260 实板对决、并发与资源占用截图
├── deploy_to_kv260.sh               # 本地 PC -> 远端 KV260 一键部署与自启配置脚本
├── firmware/
│   ├── v37_kv260.bit.bin            # KV260 全能加速比特流 (4-DMA 4x64PE INT4+三值)
│   ├── v37_kv260.dtbo               # High-Mem 40-bit 设备树覆盖文件
│   └── shell.json
├── models/
│   ├── MODELS_README.txt            # 标准 5 模型文件名与 CMA 显存占用清单
│   └── (*.v37p 模型权重，可选随包自带)
└── v37_software_v2.3.0_arm64/       # ARM64 推理程序、动态库、Web Studio 与公共头文件
    ├── bin/                         # v37_server, semantic_engine, engine_*, v37_hw_setup
    ├── lib/                         # libv37_hal.so*, libv37_ort_ep.so, libggml-v37.so, libllama*
    ├── include/                     # v37_hal.h, v37_ort_ep.h, ggml-backend-v37.h, v37_container_spec.h
    ├── ort_ep/python/               # v37_ort_session.py (Python ONNX EP 封装)
    ├── edge_studio/                 # Live Edge Studio Web 体验中心与 systemd 自启脚本
    └── tools/                       # check_v37p_compat.py, check_hw_health.sh, kv260_7b_bench.sh
```

</details>

### 3.1 部署准备工作
1. **本地主机（Linux / macOS / WSL2）**：已安装 `ssh`、`scp`、`tar`、`python3`（建议安装 `rsync` 以加快断点续传大体积模型）；可 SSH 登录 KV260（支持 `sudo`）。
2. **KV260 板卡系统**：Ubuntu 22.04 ARM64。首次完整部署（含 5 款 `.v37p` 模型、固件与软件运行包）需在目标分区预留约 **3.8 GB** 可用空间；仅升级软件与界面（`--skip-models`）仅需约 **300 MB** 可用空间。部署脚本会自动检查目标分区剩余空间，若不足会给出提示并中止部署（不会改动或清理板端其他文件）。
3. **模型与授权文件**：
   - 若您取得的是随包自带模型的完整包，`models/` 目录下已包含 `.v37p` 文件；若为轻量包，请先准备 5 个 `.v37p` 模型所在目录（或从 Release 下载放入 `models/` 目录）。
   - 如已配发对应 KV260 板卡硬件指纹的授权文件 `v37.lic`，可通过 `--lic <path>` 一并下发（若板卡原目录已有有效 `v37.lic`，脚本会自动保留）。

### 3.2 一键执行部署

```bash
tar -xzf v37_kv260_eval_kit_v2.3.0.tar.gz
cd v37_kv260_eval_kit_v2.3.0

# 情况 A：模型已放在本包 models/ 目录下，并附加板卡授权文件
bash deploy_to_kv260.sh ubuntu@<kv260-ip> --lic /path/to/v37.lic

# 情况 B：模型放在本地其他目录
bash deploy_to_kv260.sh ubuntu@<kv260-ip> --models-dir /path/to/your_v37p_models --lic /path/to/v37.lic

# 情况 C：板卡上已有模型与授权，仅升级软件版本与 Web 页面
bash deploy_to_kv260.sh ubuntu@<kv260-ip> --skip-models
```

### 3.3 部署后快速使用与日常运维

部署成功后（以及今后 KV260 每次断电重启约 25~40 秒后）：

- **Web 可视化体验中心**：浏览器打开 `http://<kv260-ip>:8080/`
  - **Tab 1**：NPU vs ARM CPU 同屏对决与“一芯双脑”双模型毫秒级热切并发推理；
  - **Tab 2**：USB 2K 摄像头 / 样例视频 + 麦克风声压 + PWM 风扇温控 + ONNX PatchTST 异常检测闭环；
  - **Tab 3**：免重刷固件热切 1.58-bit 三值 / Qwen3 INT4 / 语义 Embedding 向量模型，查看 HAL 实机指纹；
  - **Tab 4**：自然语言 `tools` 控灯/风扇/变焦演示与 30 秒接入代码示例；
  - **Tab 5**：Vivado 2025.2 实测综合资源占用与对外接口速查；
  - **Tab 6**：模型驻留与内存配置（支持手动装载 / 卸载 CMA 模型、实时核验物理 CMA 与词表 RAM 预算预警、保存开机默认 3 模型/自定义组合）。
- **OpenAI 兼容推理端口**：`http://<kv260-ip>:8081/v1`（若需关闭 Edge Studio 单独加载任意模型压测 `v37_server` 或裸机 CLI 引擎，请见 [docs/API_USAGE.md](docs/API_USAGE.md) 第 1.6 与第 4 节）。

```bash
# 查看自启服务状态与日志
sudo systemctl status v37-edge-studio.service
journalctl -u v37-edge-studio.service -n 80 --no-pager

# 重启或暂停服务
sudo systemctl restart v37-edge-studio.service
sudo systemctl stop v37-edge-studio.service

# 手动查看板端健康状态
curl -s http://127.0.0.1:8081/health
```

---

## 四、许可协议与第三方声明

本仓库采用**三层分层许可（Split Licensing）**，详情见 [LICENSE](LICENSE) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)：

- **公开部署脚本、公共头文件、Python/Web 示例与文档（Part 1）**：采用 **BSD-3-Clause** 完整开源协议（明确排除底层硬件/微架构/比特流专利授权与商标背书）；
- **FPGA 比特流、设备树、预编译核心二进制/HAL 动态库与演示视频（Part 2）**：采用 **专有评估许可（Evaluation-Only EULA）**，免费开放用于内部非商业技术评估与原型验证，严禁逆向工程、绕过授权校验及未经书面授权的商业量产或二次分发；
- **第三方开源组件与上游模型权重（Part 3）**：随包 `llama.cpp / ggml`、`cpp-httplib`、`nlohmann/json` 遵循 MIT 协议（全文附于 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)），外置 `.v37p` 模型权重分别遵循 Apache-2.0（Qwen3 / Bonsai）、MIT（BitNet-2B / BitNet-Embed-270M）、**TII Falcon-LLM License 2.0**（Falcon3-1B）及 **Google Gemma Terms of Use**（BitNet-Embed-270M 骨架与词表）。
