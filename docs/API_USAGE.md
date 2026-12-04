# V37 对外标准接口使用说明（KV260 评估交付版）

本交付包提供 **4 类标准外部接口** 供上层业务与第三方框架直接集成（本交付形态已封装为独立软件与服务栈，不包含独立的图运行时组件或内部分层接口）：

1. **OpenAI 兼容 HTTP / SSE REST API（端口 `:8081`）**：零代码改动接入现有 LLM 应用、流式对话、结构化输出与工具调用；
2. **ONNX Runtime 执行提供器（`lib/libv37_ort_ep.so` + Python `V37OrtSession`）**：加速现有 `.onnx` 传感器/时序/视觉模型中的矩阵算子；
3. **`llama.cpp` / `ggml` 动态后端插件（`lib/libggml-v37.so`）**：供兼容 `ggml` 动态后端加载机制的 C/C++ 应用直接挂载；
4. **原生命令行（CLI）推理引擎（`bin/*`）与离线校验工具（`tools/check_v37p_compat.py`）**：适合批处理测试与单模型基准压测。

> **路径约定**：下文中的 `<PKG_DIR>` 在 KV260 板端默认部署路径为 `${HOME}/v37_deploy/v37_software_v2.3.0_arm64`，运行期环境变量建议预先设置：
> ```bash
> export PKG_DIR="${HOME}/v37_deploy/v37_software_v2.3.0_arm64"
> export LD_LIBRARY_PATH="${PKG_DIR}/lib:${LD_LIBRARY_PATH:-}"
> ```

---

## 接口一：OpenAI 兼容 HTTP / SSE 接口（`:8081`）

部署完成且开机自启服务运行后，`v37_server` 常驻监听 `0.0.0.0:8081`，同时支持局域网远端调用与板端本机调用。

### 1.1 服务健康与当前 CMA 常驻模型查询

```bash
# 查看硬件状态、当前激活模型及 CMA 池常驻模型列表
curl -s http://<kv260-ip>:8081/health | python3 -m json.tool

# 标准 OpenAI 模型列表接口
curl -s http://<kv260-ip>:8081/v1/models
```

### 1.2 毫秒级热切换激活模型与按需卸载（零重刷固件）

```bash
# 1) 在已加载至 CMA 的模型之间瞬时切换；若磁盘上的模型尚未入驻，传入 path 可无停机追加进 CMA
curl -s -X POST http://<kv260-ip>:8081/v1/models/switch \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3-0.6b-mode1-16k.v37p"}'

# 追加载入新模型但不切换当前对话默认主模型（preload_only=true）
curl -s -X POST http://<kv260-ip>:8081/v1/models/switch \
  -H "Content-Type: application/json" \
  -d '{"path":"'"${HOME}"'/v37_deploy/models_fast/falcon3-1b-v5-skew16k.v37p","preload_only":true}'

# 2) 动态卸载不再需要的模型，释放其 CMA 显存池空间与 CPU 词表页缓存
curl -s -X POST http://<kv260-ip>:8081/v1/models/unload \
  -H "Content-Type: application/json" \
  -d '{"model":"falcon3-1b-v5-skew16k.v37p"}'
```

### 1.3 流式 / 非流式对话补全（`curl` 与 OpenAI Python SDK）

```bash
# curl 流式 SSE 请求
curl -N http://<kv260-ip>:8081/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "bonsai-1.7b-mode4-16k.v37p",
    "messages": [
      {"role": "system", "content": "You are a concise industrial edge assistant."},
      {"role": "user", "content": "Give 3 short steps for transformer overheating alert."}
    ],
    "max_tokens": 96,
    "temperature": 0.2,
    "stream": true
  }'
```

Python `openai` 官方库零改造接入（只需把 `base_url` 指向 KV260 地址）：

```python
from openai import OpenAI

client = OpenAI(base_url="http://<kv260-ip>:8081/v1", api_key="v37-edge")

resp = client.chat.completions.create(
    model="falcon3-1b-v5-skew16k.v37p",
    messages=[{"role": "user", "content": "Summarize 3 benefits of local edge AI."}],
    max_tokens=64,
    stream=True,
)
for chunk in resp:
    delta = chunk.choices[0].delta.content
    if delta:
        print(delta, end="", flush=True)
print()
```

### 1.4 严格 JSON Schema 输出与 `tools` 工具调用

```bash
# 结构化 JSON 输出
curl -s http://<kv260-ip>:8081/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-0.6b-mode1-16k.v37p",
    "messages": [{"role": "user", "content": "Sensor reading 82C. Output status and fan_pct."}],
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "device_action",
        "schema": {
          "type": "object",
          "properties": {
            "status": {"type": "string"},
            "fan_pct": {"type": "integer"}
          },
          "required": ["status", "fan_pct"]
        }
      }
    },
    "max_tokens": 64
  }'

# OpenAI tools 工具调用
curl -s http://<kv260-ip>:8081/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-0.6b-mode1-16k.v37p",
    "messages": [{"role": "user", "content": "Set fan speed to 60 percent for 20 seconds."}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "set_fan_speed",
        "description": "Control PWM cooling fan speed",
        "parameters": {
          "type": "object",
          "properties": {
            "percent": {"type": "integer"},
            "duration_sec": {"type": "integer"}
          },
          "required": ["percent"]
        }
      }
    }],
    "max_tokens": 64
  }'
```

### 1.5 本地语义向量提取（`/v1/embeddings`）

```bash
curl -s http://<kv260-ip>:8081/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{
    "model": "bitnet-270m-mode6-16k.v37p",
    "input": ["Motor bearing temperature 79C", "Normal coolant pressure"]
  }' | python3 -m json.tool
```

### 1.6 关闭 Edge Studio 后独立启动 `v37_server` 加载任意模型与 OpenAI API 压测

如果您只把 KV260 当作纯 OpenAI 推理后端（无需 `:8080` Web 页面与外设遥测），或者希望独立加载磁盘上任意兼容 `pe=64` 的自定义 `.v37p` 模型测试**单模型私有 RAM 满速吞吐**，可按以下步骤操作：

```bash
# 1. 停止默认开机自启的 Edge Studio 全家桶（释放 CMA 与端口 :8081）
sudo systemctl stop v37-edge-studio.service

# 2. 独立启动 v37_server 加载任意 .v37p 模型（独享私有 RAM 词表 + 第0层投机流水，冲击最高 API 解码速度）
cd "${PKG_DIR}"
export LD_LIBRARY_PATH="${PKG_DIR}/lib:${LD_LIBRARY_PATH:-}"
sudo V37_PRELOAD_EMBD_RAM=1 V37_SPEC_L0=1 taskset -c 0-3 \
  ./bin/v37_server \
    -m /path/to/your_any_model.v37p \
    --host 0.0.0.0 --port 8081 -t 4 -c 2048

# （可选）也可通过 --preload 同时加载多个任意路径的 .v37p 模型（总 CMA 建议 <= 1550 MB）：
# sudo V37_PRELOAD_EMBD_RAM=0 V37_SPEC_L0=1 taskset -c 0-3 ./bin/v37_server \
#   -m /path/to/model_a.v37p --preload /path/to/model_b.v37p --host 0.0.0.0 --port 8081 -t 4 -c 512
```

在局域网任意开发机（或板端本机）执行 **OpenAI SSE 流式纯解码 TPS** 实测脚本：

```python
import json, time, urllib.request

URL = "http://<kv260-ip>:8081/v1/chat/completions"
payload = json.dumps({
    "model": "v37-local",
    "messages": [{"role": "user", "content": "Explain why deterministic latency matters in robotics in 3 points."}],
    "max_tokens": 96,
    "temperature": 0.0,
    "stream": True,
}).encode("utf-8")

req = urllib.request.Request(URL, data=payload, headers={"Content-Type": "application/json"})
t0 = time.perf_counter()
t_first = n_first = t_last = None
toks = 0
with urllib.request.urlopen(req, timeout=60) as resp:
    for raw in resp:
        ln = raw.decode("utf-8", errors="replace").strip()
        if not ln.startswith("data:") or ln[5:].strip() == "[DONE]":
            continue
        ck = json.loads(ln[5:].strip())
        piece = ck.get("choices", [{}])[0].get("delta", {}).get("content") or ""
        toks = max(toks, int(ck.get("v37_completion_tokens") or 0))
        if piece:
            now = time.perf_counter()
            if t_first is None:
                t_first, n_first = now, toks
            t_last = now
            print(piece, end="", flush=True)

ttft_ms = (t_first - t0) * 1000.0
dec_tps = (toks - n_first) / max(0.01, t_last - t_first)
print(f"\n[统计] 生成 {toks} tokens | 首字 TTFT={ttft_ms:.1f} ms | 纯解码 Decode TPS={dec_tps:.2f} tok/s")
```

测试完毕后如需恢复 Web 体验中心与开机默认自启服务：

```bash
sudo systemctl start v37-edge-studio.service
```

---

## 接口二：ONNX Runtime 执行提供器（`libv37_ort_ep.so` / `V37OrtSession`）

`libv37_ort_ep.so` 基于公开头文件 `include/v37_ort_ep.h` 提供图节点切分、权重 CMA 常驻与异构协同能力：线性/矩阵算子（`MatMul`/`Gemm`）卸载至 V37 FPGA 硬件，`RMSNorm`/`LayerNorm`/`SwiGLU` 等由 ARM NEON 与 ORT CPU EP 协同完成。

> **重要并发提醒**：KV260 主服务 `v37_server` 默认占用主 `udmabuf0` 设备。如果需要在 `v37_server` 运行期间并发测试 ONNX EP，请使用 `udmabuf1`（`cma_dev="/dev/udmabuf1"`）；若需独占 `udmabuf0` 全容量运行，请先执行 `sudo systemctl stop v37-edge-studio.service`。

### 2.1 Python `V37OrtSession` 快速调用

板端或目标环境中配置 `PYTHONPATH` 与 `LD_LIBRARY_PATH` 即可直接导入：

```python
import os
import sys
import numpy as np

pkg_dir = os.path.expanduser("~/v37_deploy/v37_software_v2.3.0_arm64")
sys.path.insert(0, os.path.join(pkg_dir, "ort_ep", "python"))

from v37_ort_session import V37OrtSession

sess = V37OrtSession(
    "your_model.onnx",
    lib_path=os.path.join(pkg_dir, "lib", "libv37_ort_ep.so"),
    cma_dev="/dev/udmabuf1",   # 若已停掉 v37_server，可传 "/dev/udmabuf0"
)
print("图切分统计:", sess.capability_summary)
outputs = sess.run(None, {"input": np.random.randn(1, 64, 128).astype(np.float32)})
print("硬件统计:", sess.get_stats())
sess.close()
```

### 2.2 C / C++ 直接集成（`include/v37_ort_ep.h`）

核心调用生命周期（详细字段定义请直接查阅 `include/v37_ort_ep.h`）：

```c
#include "v37_ort_ep.h"

v37_ort_ep_options_t opts = {0};
opts.struct_size        = sizeof(opts);
opts.cma_dev            = "/dev/udmabuf1";
opts.default_quant_mode = V37_ORT_QUANT_I4_SYM;
opts.max_cma_slots      = 256;

v37_ort_ep_t* ep = v37_ort_ep_create(&opts);
/* 1. 节点能力查询与划分: v37_ort_ep_get_capability(ep, nodes, n, use_v37_flags, &cap_summary)
 * 2. 权重预编译并常驻 CMA: v37_ort_ep_compile_linear(ep, key, w_fp32, M, K, quant_mode)
 * 3. 硬件加速推理执行:   v37_ort_ep_run_linear(ep, key, x_fp32, batch_tokens, y_fp32)
 * 4. 查询执行统计信息:   v37_ort_ep_get_stats(ep, &stats)
 */
v37_ort_ep_destroy(ep);
```

编译链接示例：

```bash
gcc -O2 -I"${PKG_DIR}/include" your_ort_app.c \
  -L"${PKG_DIR}/lib" -Wl,-rpath,"${PKG_DIR}/lib" -lv37_ort_ep -lv37_hal -lm \
  -o your_ort_app
```

---

## 接口三：`llama.cpp` / `ggml` 动态加速后端插件（`libggml-v37.so`）

`lib/libggml-v37.so` 导出标准 `ggml` 后端符号（`ggml_backend_init`、`ggml_backend_score`、`ggml_backend_v37_reg`），并随包附带 `include/ggml-backend-v37.h` 与配套动态库 `libggml.so*`、`libllama.so*`。

C/C++ 动态加载示例：

```c
#include "ggml-backend.h"
#include "ggml-backend-v37.h"

/* 方式 A: 通过 ggml 标准动态插件机制加载 */
ggml_backend_reg_t reg = ggml_backend_load("/path/to/lib/libggml-v37.so");

/* 方式 B: 直接链接 libggml-v37.so 并初始化 */
ggml_backend_t backend = ggml_backend_v37_init();
if (ggml_backend_is_v37(backend)) {
    /* 挂载到 ggml_backend_sched 使用 */
}
```

编译链接示例：

```bash
gcc -O2 -I"${PKG_DIR}/include" your_ggml_app.c \
  -L"${PKG_DIR}/lib" -Wl,-rpath,"${PKG_DIR}/lib" \
  -lggml-v37 -lggml -lggml-base -lv37_hal -o your_ggml_app
```

---

## 接口四：原生 CLI 裸机推理压测与离线工具

> **独占硬件提示**：原生 CLI 工具会直接打开底层 DMA 与 `/dev/udmabuf0`。运行前**必须先停止**后台常驻的 `Edge Studio / v37_server`（`sudo systemctl stop v37-edge-studio.service` 或 `bash ${PKG_DIR}/edge_studio/start_studio.sh stop`）；压测完成后执行 `sudo systemctl start v37-edge-studio.service` 即可恢复在线服务。

### 4.1 环境变量调优与常用命令行参数

* **推荐极限性能环境变量**：
  * `V37_PRELOAD_EMBD_RAM=1`：在板端剩余内存充裕时，将 `LM_HEAD` / 词表直接预载到私有 RAM 堆，彻底消除随机缺页停顿；
  * `V37_SPEC_L0=1`：开启跨 Token 第 0 层投机发射；
  * `OMP_WAIT_POLICY=ACTIVE GOMP_SPINCOUNT=300000 taskset -c 0-3`：绑核 Cortex-A53 0~3 并减少层间线程唤醒抖动。
* **核心 CLI 参数**：`-m <path.v37p>` 模型路径、`-p "<prompt>"` 输入提示词、`--chat` 启用对话模板、`-n <N>` 最大生成 token 数、`-t 4` CPU 线程数、`-c <ctx>` KV 上下文窗口长度。

### 4.2 各架构专属引擎 & 通用引擎实测命令

```bash
# 0. 先释放硬件独占权限并配置动态库路径
sudo systemctl stop v37-edge-studio.service
export PKG_DIR="${HOME}/v37_deploy/v37_software_v2.3.0_arm64"
export LD_LIBRARY_PATH="${PKG_DIR}/lib:${LD_LIBRARY_PATH:-}"
cd "${PKG_DIR}"

# 1. 通用全模式引擎（支持三值 Mode 4/5/6/7 + 对称/非对称 INT4 Mode 1/2/3）
sudo V37_PRELOAD_EMBD_RAM=1 V37_SPEC_L0=1 OMP_WAIT_POLICY=ACTIVE GOMP_SPINCOUNT=300000 taskset -c 0-3 \
  ./bin/semantic_engine \
    -m "${HOME}/v37_deploy/models_fast/qwen3-0.6b-mode1-16k.v37p" \
    --chat -p "List 3 deterministic latency benefits in robotics." \
    -n 64 -t 4 -c 512

# 2. 各架构专属 AOT 极速引擎（Bonsai-1.7B / Falcon3-1B / BitNet-2B）
sudo V37_PRELOAD_EMBD_RAM=1 V37_SPEC_L0=1 OMP_WAIT_POLICY=ACTIVE taskset -c 0-3 \
  ./bin/engine_bonsai  -m "${HOME}/v37_deploy/models_fast/bonsai-1.7b-mode4-16k.v37p"  --chat -p "Hello KV260" -n 64 -t 4
sudo V37_PRELOAD_EMBD_RAM=1 V37_SPEC_L0=1 OMP_WAIT_POLICY=ACTIVE taskset -c 0-3 \
  ./bin/engine_falcon3 -m "${HOME}/v37_deploy/models_fast/falcon3-1b-v5-skew16k.v37p" --chat -p "Hello KV260" -n 64 -t 4
sudo V37_PRELOAD_EMBD_RAM=1 V37_SPEC_L0=1 OMP_WAIT_POLICY=ACTIVE taskset -c 0-3 \
  ./bin/engine_bitnet  -m "${HOME}/v37_deploy/models_fast/bitnet-2b-v5-skew16k.v37p"   --chat -p "Hello BitNet" -n 64 -t 4

# 3. 纯 ARM CPU 对照消融压测（设置 DISABLE_V37=1 跳过 FPGA NPU）
sudo DISABLE_V37=1 taskset -c 0-3 \
  ./bin/engine_bonsai -m "${HOME}/v37_deploy/models_fast/bonsai-1.7b-mode4-16k.v37p" -p "Hello KV260" -n 16 -t 4

# 4. 本地文本向量提取引擎
./bin/engine_embed \
  -m "${HOME}/v37_deploy/models_fast/bitnet-270m-mode6-16k.v37p" \
  -p "Equipment temperature nominal"

# 5. 离线检查 .v37p 模型文件与 KV260 硬件档案兼容性（可在 PC 或 KV260 运行）
python3 ./tools/check_v37p_compat.py \
  --offline --profile 4dma_4x64pe_unified_int4 --cma-mb 1600 \
  "${HOME}/v37_deploy/models_fast/"*.v37p

# 6. 压测结束后恢复 Web 体验中心与 OpenAI API 服务
sudo systemctl start v37-edge-studio.service
```

> **如何看懂 CLI 压测指标**：运行结束日志会自动打印 `Prefill: X tokens in Y ms`（提示词预填充延迟 / TTFT）与 `Decode: N tokens in Z sec (Speed: XX.XX TPS)`（纯逐词解码吞吐率）。
