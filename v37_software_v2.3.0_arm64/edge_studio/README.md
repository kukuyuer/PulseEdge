# V37 Live Edge Studio — 通用边缘 NPU 与物理外设协同体验中心

`edge_studio/` 是面向 AMD Xilinx Kria KV260 的 **100% 真硬件驱动** 边缘异构 NPU 展示平台。它直接调用 KV260 板载真实传感器与外设，让任何技术或非技术访客无需理解机器人行业术语，即可在 10 秒内亲眼看懂、实测体验 V37 低比特 NPU 与异构架构的四大优势：

1. **⚡ NPU vs 纯 ARM CPU 实时对决**：输入任意问题，同屏实时对比 `V37 FPGA NPU` 与 `DISABLE_V37=1` 纯 ARM 4 核 CPU 的实际吐字速度（TPS）、加速比（`Nx`）、TI INA260 实测整板功耗（`W`）、能效比（`Tokens/Joule`）及 `v37_dma_irq` 硬件中断心跳波峰。
2. **🎥 真·异构并发与物理外设交互**：直连 UGREEN 2K USB 摄像头（`/dev/video0`）、USB 麦克风实时声压计（ALSA）、可控 PWM 散热风扇（一键静音/全速 + 热保护自动兜底）、板载物理 LED 触发，以及通过纯 C11 ABI 调用真实 `libv37_ort_ep.so` 对 KV260 真实 4 通道传感器窗口执行 PatchTST 异常诊断。
3. **🔀 单比特流 · 三值 + INT4 模型热切换**：无需重烧 FPGA 比特流，在线展示 `v37_hal_diag --json` 实测硬件能力指纹（`4x64PE`、`UIO IRQ`、`CMA`），并支持热切换 `Falcon3-1B (Mode 6 TL3_COMPACT)`、`Bonsai-1.7B (Mode 4)`、`BitNet-2B (Mode 6)`、`Qwen3-0.6B (Mode 1 对称 INT4)` 及 `BitNet-Embed-270M (Mode 6 向量提取)`。
4. **🤖 自然语言控硬件 & 30 秒开发者接入**：通过 OpenAI `tools` 协议由本地 NPU 解析自然语言指令直接体检板卡或开关风扇/LED，同时提供零改动 `curl` / Python `openai` SDK 与 `libggml-v37.so` / `libv37_ort_ep.so` 集成示例。

## 快速启动与开机自启

前提：KV260 已完成 FPGA 硬件初始化（`udmabuf0` 与 `4x64PE` 比特流就绪）且部署目录下存在授权文件与兼容 `pe=64` 的 `.v37p` 模型目录。

```bash
# 启动 Live Edge Studio（传入包含 .v37p 模型的目录路径）
bash edge_studio/start_studio.sh /path/to/models

# 一键停止全部服务
bash edge_studio/start_studio.sh stop

# 注册为 KV260 systemd 开机自启（冷开机自动加载 CMA、比特流并拉起全部 5 个模型服务）
sudo bash edge_studio/install_autostart.sh
```

启动后在浏览器访问 `http://<board-ip>:8080/`（本地访问 `http://localhost:8080/`）。

## 性能模式与默认满速调度策略

`edge_studio/` 与 `kv260_boot_init.sh` 默认采用 **“核心 3 模型 100% 锁内存零读卡常驻 + 界面按需装卸”** 策略：
* **开机默认加载 3 款主力模型**：默认预载 **`Bonsai-1.7B`**（`381.5 MB CMA` / `592.5 MB` 词表）+ **`Qwen3-0.6B INT4`**（`259.0 MB CMA` / `121.7 MB` 词表）+ **`BitNet-Embed-270M`**（`38.3 MB CMA` / `0 MB` 词表预热），总 CMA 仅 `678.8 / 1600 MB`，CPU 词表合计 `714.2 MB <= 860 MB` 安全预算，全员常驻系统 RAM，切模与双模并发 **< 1 ms 零读 SD 卡**；其余磁盘模型（`Falcon3-1B`、`BitNet-2B`）可在 Web 界面 **`⚙️ 6. 模型驻留与内存配置`** 中一键载入/卸载（支持 CMA 与词表内存超限实时预警，并可保存为开机默认）；
* **PL 时钟与 6 端口队列锁定**：`kv260_boot_init.sh` 默认使用已验证的高性能档 `V37_CLK_MODE=oc`（可通过 `V37_CLK_MODE=nominal` 切换额定档），并通过固件 SHA256 比对与硬件自检防止在线更新误跳过重刷或遗留低频/半宽端口配置；
* **按需零开销外设采集**：`CameraStreamWorker` 仅在切入 Tab 2 浏览视频或触发巡检/控制时按需解码帧数据，无人看画面时完全阻塞挂起（0% CPU）；同时 `studio_server.py` 以 `nice -n 10` 运行并在无 SSE/前端连接时自动降低遥测与健康轮询频率；
* **短自旋 OpenMP + 第 0 层投机流水**：`v37_server` 默认使用短自旋策略 `GOMP_SPINCOUNT=20000`（消除 `GOMP_SPINCOUNT=0` + `PASSIVE` 造成的逐层内核唤醒开销，同时空闲后自动休眠降功耗），并在单请求串行推理时保持 `V37_SPEC_L0=1` 跨 Token 投机发射与整段 Prefill 流水；
* **多模型词表预算锁定 + `mincore` 预热**：`V37_PRELOAD_EMBD_RAM=0` 与 `-c 512` 避免同时锁定私有 RAM 触发 4 GB OOM；`v37_server` 自动在 `860 MB` 安全预算内保留多款常用模型 `LM_HEAD` 页常驻，切出预算上限时结合 `mincore` 与 `POSIX_FADV_DONTNEED` 淘汰冷模型并同步预热目标模型（评估吞吐请开启 SSE 流式 `stream: true` 排除首字 Prefill TTFT）。

如需临时切换为 **“单模型独享私有 RAM 极限模式”**，可通过环境变量覆盖启动：

```bash
# 单模型满速启动（禁用其余预热模型、锁定词表到私有 RAM、开启长自旋）
V37_PRELOAD_MODELS="" V37_PRELOAD_EMBD_RAM=1 OMP_WAIT_POLICY=ACTIVE GOMP_SPINCOUNT=300000 V37_SPEC_L0=1 \
    bash edge_studio/start_studio.sh /path/to/models/falcon3-1b-v5-skew16k.v37p
```

> **运维注意**：`v37_server` 常驻运行期间请勿在板端外部手动执行 `v37_hal_diag` 等独立 HAL 进程，以免触发底层 DMA 软复位导致 40-bit High-Mem 地址映射失效；硬件状态与 ORT EP 诊断请统一通过 Web/API（`:8080/api/hal_diag` 与 `:8080/api/ort_ep/run`）访问。
