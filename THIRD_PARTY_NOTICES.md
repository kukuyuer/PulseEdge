# Third-Party Notices & Model Licenses (第三方开源组件与模型许可声明)

This document provides copyright attributions, full open-source license texts, FPGA target-device notices, and upstream model license obligations for third-party components distributed with or referenced by the PulseEdge KV260 Evaluation Kit.

---

## 1. Bundled & Compiled Third-Party Open-Source Libraries (MIT License)

### 1.1 \`llama.cpp\` & \`ggml\` (Dynamic Shared Libraries)
- **Distributed Files**: \`v37_software_v2.3.0_arm64/lib/libllama.so*\`, \`libllama-common.so*\`, \`libggml.so*\`, \`libggml-base.so*\`, \`libggml-cpu.so*\`
- **Upstream Project**: <https://github.com/ggml-org/llama.cpp>
- **Copyright**: Copyright (c) The ggml authors; Copyright (c) 2023-2026 The llama.cpp authors
- **License**: MIT License (\`SPDX-License-Identifier: MIT\`)

### 1.2 \`cpp-httplib\` v0.15.3 (Compiled into \`v37_server\`)
- **Upstream Project**: <https://github.com/yhirose/cpp-httplib>
- **Copyright**: Copyright (c) 2024 Yuji Hirose
- **License**: MIT License (\`SPDX-License-Identifier: MIT\`)

### 1.3 \`nlohmann/json\` v3.11.3 (Compiled into \`v37_server\`)
- **Upstream Project**: <https://github.com/nlohmann/json>
- **Copyright**: Copyright (c) 2013-2023 Niels Lohmann
- **License**: MIT License (\`SPDX-License-Identifier: MIT\`)

### Full Text of the MIT License

```text
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 2. FPGA Bitstream Target Device Notice (AMD / Xilinx IP)

`firmware/v37_kv260.bit.bin` and `firmware/v37_kv260.dtbo` were generated using vendor EDA toolchains and include synthesized AMD/Xilinx infrastructure IP cores (such as AXI DMA / Zynq UltraScale+ MPSoC PS-PL interconnect primitives). In addition to Part 2 of [LICENSE](LICENSE), users may load and execute these FPGA bitstream artifacts **solely on genuine AMD/Xilinx target devices** (e.g., Kria KV260 `xck26`) in compliance with applicable AMD/Xilinx End User License Terms.

---

## 3. Upstream Model Weights (`.v37p` Format Conversions)

Large `.v37p` model weights are excluded from Git tracking (`.gitignore`) and distributed separately via Release assets or model repositories. Repackaging weights into `.v37p` hardware execution containers does **not** alter or supersede any upstream model license. Users must comply with each model's upstream terms below:

| Model File | Upstream Source | Upstream License & Mandatory Terms |
| :--- | :--- | :--- |
| **`qwen3-0.6b-mode1-16k.v37p`** | `Qwen/Qwen3-0.6B` (Alibaba Cloud) | **Apache-2.0 License** (<https://www.apache.org/licenses/LICENSE-2.0>) |
| **`bonsai-1.7b-mode4-16k.v37p`** | `PrismML/Ternary-Bonsai-1.7B` | **Apache-2.0 License** (<https://www.apache.org/licenses/LICENSE-2.0>) |
| **`bitnet-2b-v5-skew16k.v37p`** | `microsoft/bitnet-b1.58-2B-4T` | **MIT License** |
| **`falcon3-1b-v5-skew16k.v37p`** | `tiiuae/Falcon3-1B-Instruct-1.58bit` (TII) | **TII Falcon-LLM License 2.0** *(proprietary model license + Acceptable Use Policy, NOT Apache-2.0)* |
| **`bitnet-270m-mode6-16k.v37p`** | `microsoft/bitnet-embedding-270m` *(Gemma 3 backbone & tokenizer)* | **MIT License** + **Google Gemma Terms of Use** *(mandatory downstream pass-through)* |

### Mandatory Upstream Notices for Derived Model Weights

1. **Falcon3 (`falcon3-1b-v5-skew16k.v37p`) — TII Falcon-LLM License 2.0**:
   - *"Built with Falcon3."* Model distribution and use remain subject to the **TII Falcon-LLM License 2.0** and its Acceptable Use Policy (<https://falconllm.tii.ae/falcon-terms-and-conditions.html>).
2. **BitNet-Embed-270M (`bitnet-270m-mode6-16k.v37p`) — Google Gemma Terms of Use**:
   - Although the `microsoft/bitnet-embedding-270m` weights carry the Microsoft MIT License, the model incorporates a `Gemma 3` architecture backbone and Google Gemma vocabulary/tokenizer. Accordingly:
   - *"Gemma is provided under and subject to the Gemma Terms of Use found at <https://ai.google.dev/gemma/terms>."* Use and redistribution of this model derivative must comply with the **Gemma Prohibited Use Policy** and Gemma Terms of Use.

---

## 4. Proprietary PulseEdge Acceleration Components

The PulseEdge-specific runtime plugins (`libggml-v37.so`), ONNX Runtime Execution Provider (`libv37_ort_ep.so`), HAL library (`libv37_hal.so*`), CLI engines (`bin/*`), and FPGA firmware (`firmware/*`) are proprietary deliverables **not** covered by MIT or Apache-2.0; they remain strictly governed by **Part 2 (`Evaluation-Only EULA`)** of [LICENSE](LICENSE).
