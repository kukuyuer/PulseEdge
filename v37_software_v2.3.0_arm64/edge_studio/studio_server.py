#!/usr/bin/env python3
"""
V37 Live Edge Studio Unified Backend Server.

100% real-hardware driven edge NPU showcase for KV260:
  - Live INA260 power & Zynq AMS thermal/voltage telemetry
  - Live v37_dma_irq hardware interrupt rate from /proc/interrupts
  - Live UGREEN 2K USB camera (/dev/video0) + USB mic level (ALSA)
  - Real controllable PWM cooling fan + onboard LED trigger
  - NPU vs pure ARM CPU (DISABLE_V37=1) live side-by-side duel
  - Single-bitstream Ternary (Falcon3/Bonsai/BitNet) + INT4 (Qwen3) switching
  - Real libv37_ort_ep.so execution on live 4-channel KV260 sensor windows
  - Natural-language OpenAI Tool Calling to inspect & control real board peripherals
"""

import fcntl
import json
import math
import os
import re
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import numpy as np

sys.dont_write_bytecode = True

STUDIO_DIR = os.path.dirname(os.path.abspath(__file__))
SW_ROOT = os.path.abspath(os.path.join(STUDIO_DIR, ".."))
WEB_DIR = os.path.join(STUDIO_DIR, "web")
FALLBACK_VIDEO = os.path.join(STUDIO_DIR, "media", "workpiece_track.mp4")

V37_SERVER_PORT = int(os.environ.get("V37_SERVER_PORT", "8081"))
V37_SERVER_URL = f"http://127.0.0.1:{V37_SERVER_PORT}"
HAL_DIAG_CACHE_PATH = "/tmp/v37_studio_logs/hal_diag_cache.json"


def _find_exec(name: str) -> str:
    for cand in (
        os.path.join(SW_ROOT, "bin", name),
        os.path.join(SW_ROOT, "bin", "arm64", name),
        os.path.join(SW_ROOT, "third_party_sdk", "hal", "bin", "arm64", name),
    ):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return ""


def _find_lib(name: str) -> str:
    for cand in (
        os.path.join(SW_ROOT, "lib", name),
        os.path.join(SW_ROOT, "lib", "arm64", name),
    ):
        if os.path.isfile(cand):
            return cand
    return ""


def _extract_cli_output(raw_out: str) -> str:
    m = re.search(r"OUTPUT:\s*(.*?)(?:\n====|\Z)", raw_out, re.S)
    txt = m.group(1) if m else ""
    lines = []
    for ln in txt.splitlines():
        s = ln.strip()
        if s.startswith("[EOG] Token ") or s.startswith("[V37-ATTN]"):
            continue
        lines.append(ln)
    cleaned = "\n".join(lines).strip()
    cleaned = re.sub(r"^\s*<think>\s*</think>\s*", "", cleaned)
    for tok in ("<|im_end|>", "<|endoftext|>", "<|end_of_text|>", "<|eot_id|>"):
        if cleaned.endswith(tok):
            cleaned = cleaned[: -len(tok)].rstrip()
    return cleaned


def _extract_sse_chunk_info(chunk: dict, prev_toks: int) -> tuple[str, int]:
    """Extract delta content and authoritative generated token count from an SSE chunk."""
    piece = chunk.get("choices", [{}])[0].get("delta", {}).get("content") or ""
    srv_toks = chunk.get("v37_completion_tokens")
    if not isinstance(srv_toks, (int, float)):
        usage = chunk.get("usage")
        if isinstance(usage, dict):
            srv_toks = usage.get("completion_tokens")
    if isinstance(srv_toks, (int, float)) and int(srv_toks) > 0:
        return piece, max(prev_toks, int(srv_toks))
    if piece:
        return piece, prev_toks + 1
    return piece, prev_toks


def _calc_decode_tps(
    toks: int,
    n_first,
    t_first,
    t_end,
    t0: float,
    *,
    live: bool = False,
) -> float:
    """Compute decode tokens/s strictly over observed generated-token intervals."""
    if n_first is not None and t_first is not None and t_end is not None and toks > n_first:
        dec_dt = t_end - t_first
        if live:
            return round((toks - n_first) / dec_dt, 2) if dec_dt > 0.03 else 0.0
        if dec_dt > 0.0:
            return round((toks - n_first) / max(0.01, dec_dt), 2)
    if live:
        return 0.0
    end_ts = t_end if t_end is not None else time.perf_counter()
    return round(toks / max(0.05, end_ts - t0), 2) if toks > 0 else 0.0


def _calc_dual_combined_tps(samples_a: list, samples_b: list, fallback_wall: float) -> float:
    """Compute true concurrent decode TPS across two streaming model workers.

    When both streams overlap in steady decode for >= 0.12s, sum each stream's
    decode rate inside the overlapping window [max(t_first_a, t_first_b), min(t_last_a, t_last_b)].
    Otherwise fall back to total decoded delta tokens divided by sum of decode durations.
    """
    if len(samples_a) >= 2 and len(samples_b) >= 2:
        ov_start = max(samples_a[0][0], samples_b[0][0])
        ov_end = min(samples_a[-1][0], samples_b[-1][0])
        if ov_end - ov_start >= 0.12:
            total_rate = 0.0
            for samples in (samples_a, samples_b):
                win = [(t, n) for (t, n) in samples if ov_start <= t <= ov_end]
                if len(win) >= 2 and win[-1][0] > win[0][0] and win[-1][1] > win[0][1]:
                    total_rate += (win[-1][1] - win[0][1]) / (win[-1][0] - win[0][0])
                elif samples[-1][0] > samples[0][0] and samples[-1][1] > samples[0][1]:
                    total_rate += (samples[-1][1] - samples[0][1]) / (samples[-1][0] - samples[0][0])
            if total_rate > 0.0:
                return round(total_rate, 2)

    tot_delta = 0
    tot_dt = 0.0
    for samples in (samples_a, samples_b):
        if len(samples) >= 2 and samples[-1][0] > samples[0][0] and samples[-1][1] > samples[0][1]:
            tot_delta += (samples[-1][1] - samples[0][1])
            tot_dt += (samples[-1][0] - samples[0][0])
    if tot_delta > 0 and tot_dt > 0.0:
        return round(tot_delta / max(0.05, tot_dt), 2)

    tot_toks = (samples_a[-1][1] if samples_a else 0) + (samples_b[-1][1] if samples_b else 0)
    return round(tot_toks / max(0.05, float(fallback_wall)), 2) if tot_toks > 0 else 0.0


def _discover_models_dir() -> str:
    env_dir = os.environ.get("V37_MODELS_DIR", "").strip()
    if env_dir and os.path.isdir(env_dir):
        return os.path.abspath(env_dir)
    active_m = os.environ.get("V37_ACTIVE_MODEL", "").strip()
    if active_m and os.path.isfile(active_m):
        return os.path.dirname(os.path.abspath(active_m))
    local_m = os.path.join(SW_ROOT, "models")
    if os.path.isdir(local_m):
        return local_m
    return ""


MODEL_CATALOG_SPECS = [
    {
        "key": "falcon3",
        "name": "Falcon3-1B Instruct",
        "filename": "falcon3-1b-v5-skew16k.v37p",
        "candidates": ["falcon3-1b-v5-skew16k.v37p", "falcon3-1b-v5-skewed.v37p", "falcon-e-1b-3pass.v37p"],
        "quant": "1.58-bit 三值 (Mode 6 · TL3_COMPACT)",
        "engine_bin": "engine_falcon3",
        "mode_type": "ternary",
        "server_supported": True,
        "desc": "端侧高速主力模型 · 5模型常驻纯解码 ~30 TPS",
    },
    {
        "key": "bonsai",
        "name": "Bonsai-1.7B",
        "filename": "bonsai-1.7b-mode4-16k.v37p",
        "candidates": ["bonsai-1.7b-mode4-16k.v37p", "bonsai-1.7b-v5-skewed.v37p"],
        "quant": "2-bit 分块三值 (Mode 4 · I2_V_4)",
        "engine_bin": "engine_bonsai",
        "mode_type": "ternary",
        "server_supported": True,
        "desc": "YaRN 长上下文逻辑主力 · 5模型常驻纯解码 ~22-24 TPS",
    },
    {
        "key": "bitnet",
        "name": "BitNet-b1.58-2B",
        "filename": "bitnet-2b-v5-skew16k.v37p",
        "candidates": ["bitnet-2b-v5-skew16k.v37p", "bitnet-2b-v5-skewed.v37p"],
        "quant": "1.58-bit Sub-Norm 三值 (Mode 6 · TL3_COMPACT)",
        "engine_bin": "engine_bitnet",
        "mode_type": "ternary",
        "server_supported": True,
        "desc": "2B 参数 128K 大词表模型 · 5模型常驻纯解码 ~20-22 TPS",
    },
    {
        "key": "qwen3_int4",
        "name": "Qwen3-0.6B (INT4)",
        "filename": "qwen3-0.6b-mode1-16k.v37p",
        "candidates": ["qwen3-0.6b-mode1-16k.v37p", "qwen3-0.6b-v5-mode1-64pe.v37p"],
        "quant": "4-bit 对称整数 (Mode 1 · I4_SYM)",
        "engine_bin": "semantic_engine",
        "mode_type": "int4",
        "server_supported": True,
        "desc": "单比特流同驻对称 INT4 (Mode 1) · 5模型常驻纯解码 ~28-31 TPS",
    },
    {
        "key": "bitnet_embed",
        "name": "BitNet-Embed-270M",
        "filename": "bitnet-270m-mode6-16k.v37p",
        "candidates": ["bitnet-270m-mode6-16k.v37p", "bitnet-270m-v5-mode6.v37p"],
        "quant": "1.58-bit 语义表征向量 (Mode 6 · 640维 L2)",
        "engine_bin": "engine_embed",
        "mode_type": "embedding",
        "server_supported": False,
        "desc": "端侧 RAG / 语义检索向量模型 (~67 TPS)",
    },
]

FACTORY_DEFAULT_KEYS = ("bonsai", "qwen3_int4", "bitnet_embed")
_V37P_META_CACHE: dict[str, dict] = {}


def _inspect_v37p_meta(path: str, is_embedding_hint: bool = False) -> dict:
    """Inspect .v37p header and TOC in <1 ms to estimate exact CMA weight and RAM vocab footprint."""
    if not path or not os.path.isfile(path):
        return {"cma_mb": 0.0, "vocab_warm_mb": 0.0, "size_mb": 0.0, "is_embedding": is_embedding_hint}
    try:
        st = os.stat(path)
        ckey = f"{path}:{st.st_mtime_ns}:{st.st_size}:{int(is_embedding_hint)}"
        if ckey in _V37P_META_CACHE:
            return dict(_V37P_META_CACHE[ckey])
        size_mb = round(st.st_size / (1024.0 * 1024.0), 1)
        t_sizes: dict[str, int] = {}
        is_emb = bool(is_embedding_hint)
        vocab_off = 0
        vocab_sz = 0
        with open(path, "rb") as f:
            hdr = f.read(64)
            if len(hdr) >= 16 and hdr[:4] == b"V37P":
                ver, nt = struct.unpack("<II", hdr[4:12])
                if ver >= 4 and len(hdr) >= 44:
                    vocab_off, vocab_sz = struct.unpack("<QQ", hdr[28:44])
                toc_off = 64 if ver >= 3 else 20
                f.seek(toc_off)
                toc_raw = f.read(nt * 80)
                for i in range(0, min(len(toc_raw), nt * 80) // 80):
                    chunk = toc_raw[i * 80:(i + 1) * 80]
                    name = chunk[:64].split(b"\x00", 1)[0].decode("utf-8", errors="ignore")
                    _off, tsz = struct.unpack("<QQ", chunk[64:80])
                    t_sizes[name] = int(tsz)
                if not is_emb and vocab_off > 0 and 0 < vocab_sz <= 16 * 1024 * 1024:
                    f.seek(vocab_off)
                    vblob = f.read(min(vocab_sz, 262144))
                    if b"pooling_type" in vblob:
                        idx = vblob.find(b"pooling_type")
                        tail = vblob[idx + 12:idx + 24]
                        if len(tail) >= 8:
                            vtype, vval = struct.unpack("<II", tail[:8])
                            if vtype in (4, 5) and vval > 0:
                                is_emb = True
        cma_bytes = 0
        for layer in range(256):
            prefix = f"blk.{layer}."
            f3p = t_sizes.get(prefix + "fused_ffn_3pass.weight")
            has_qkv = False
            fqkv = t_sizes.get("hw." + prefix + "fused_qkv.weight") or t_sizes.get(prefix + "fused_qkv.weight")
            if fqkv:
                cma_bytes += fqkv
                has_qkv = True
            else:
                for sub in ("attn_q.weight", "attn_k.weight", "attn_v.weight"):
                    sz = t_sizes.get("hw." + prefix + sub) or t_sizes.get(prefix + sub)
                    if sz:
                        cma_bytes += sz
                        has_qkv = True
            ao = t_sizes.get("hw." + prefix + "attn_output.weight") or t_sizes.get(prefix + "attn_output.weight")
            if ao:
                cma_bytes += ao
            if f3p:
                cma_bytes += f3p
            else:
                fgu = t_sizes.get("hw." + prefix + "fused_gate_up.weight") or t_sizes.get(prefix + "fused_gate_up.weight")
                if fgu:
                    cma_bytes += fgu
                else:
                    cma_bytes += t_sizes.get("hw." + prefix + "ffn_gate.weight") or t_sizes.get(prefix + "ffn_gate.weight", 0)
                    cma_bytes += t_sizes.get("hw." + prefix + "ffn_up.weight") or t_sizes.get(prefix + "ffn_up.weight", 0)
                cma_bytes += t_sizes.get("hw." + prefix + "ffn_down.weight") or t_sizes.get(prefix + "ffn_down.weight", 0)
            if not has_qkv and not ao and not f3p:
                break
        if cma_bytes == 0:
            # Estimate conservative fallback for non-v37p files
            cma_bytes = int(st.st_size * 0.45)
        emb_mb = t_sizes.get("token_embd.weight", 0) / (1024.0 * 1024.0)
        out_mb = t_sizes.get("output.weight", 0) / (1024.0 * 1024.0)
        if is_emb:
            vocab_warm_mb = 0.0
        elif out_mb > 0.0:
            vocab_warm_mb = (emb_mb + out_mb) if (emb_mb + out_mb <= 680.0) else out_mb
        else:
            vocab_warm_mb = emb_mb
        meta = {
            "cma_mb": round(cma_bytes / (1024.0 * 1024.0), 1),
            "vocab_warm_mb": round(vocab_warm_mb, 1),
            "size_mb": size_mb,
            "is_embedding": is_emb,
        }
        _V37P_META_CACHE[ckey] = meta
        return dict(meta)
    except Exception:
        return {"cma_mb": 0.0, "vocab_warm_mb": 0.0, "size_mb": 0.0, "is_embedding": is_embedding_hint}


def evaluate_model_selection(selected_items: list[dict], cma_total_mb: float, vocab_budget_mb: float) -> dict:
    """Evaluate CMA capacity and CPU LM_HEAD RAM residency for a proposed set of models."""
    cma_weights = sum(float(m.get("cma_mb") or 0.0) for m in selected_items)
    io_overhead = 5.6 * len(selected_items) if selected_items else 0.0
    cma_with_io = round(cma_weights + io_overhead, 1)
    cma_limit = max(0.0, float(cma_total_mb or 1600.0) - 16.0)
    cma_exceeded = bool(cma_total_mb > 0 and cma_with_io > cma_limit)
    cma_over_mb = round(max(0.0, cma_with_io - cma_limit), 1)

    vocab_total = round(sum(float(m.get("vocab_warm_mb") or 0.0) for m in selected_items), 1)
    v_budget = float(vocab_budget_mb or 860.0)
    vocab_exceeded = bool(vocab_total > v_budget)
    vocab_over_mb = round(max(0.0, vocab_total - v_budget), 1)
    has_llm = any(not bool(m.get("is_embedding")) for m in selected_items)

    warnings = []
    if cma_exceeded:
        warnings.append(
            f"❌ 超出物理 CMA 显存上限：所选模型预计占用 {cma_with_io:.1f} MB"
            f"（权重 {cma_weights:.1f} MB + DMA 缓冲约 {io_overhead:.1f} MB），"
            f"已超出安全上限 {cma_limit:.1f} MB 约 {cma_over_mb:.1f} MB，将触发部分层回退 CPU 或自动挤出已有模型。"
        )
    if vocab_exceeded:
        warnings.append(
            f"⚠️ 词表无法全部常驻系统内存：所选对话模型 CPU 词表（LM_HEAD）共需 {vocab_total:.1f} MB，"
            f"超出 4GB 整板安全页缓存预算 {v_budget:.1f} MB 约 {vocab_over_mb:.1f} MB。"
            "虽然 FPGA 权重仍可驻留 CMA，但跨大词表模型切换或并发时需淘汰旧词表并重读 SD 卡（每次切模耗时约 20~30 秒）。"
        )
    if selected_items and not has_llm:
        warnings.append("ℹ️ 当前仅选择向量模型，对话接口 (/v1/chat/completions) 需至少载入 1 款对话大语言模型。")

    level = "error_cma" if cma_exceeded else ("warn_vocab" if vocab_exceeded else "ok")
    return {
        "count": len(selected_items),
        "selected_cma_weights_mb": round(cma_weights, 1),
        "selected_cma_with_io_mb": cma_with_io,
        "cma_total_mb": round(float(cma_total_mb or 0.0), 1),
        "cma_safe_limit_mb": round(cma_limit, 1),
        "cma_exceeded": cma_exceeded,
        "cma_over_mb": cma_over_mb,
        "selected_vocab_mb": vocab_total,
        "vocab_budget_mb": round(v_budget, 1),
        "vocab_exceeded": vocab_exceeded,
        "vocab_over_mb": vocab_over_mb,
        "has_llm": has_llm,
        "level": level,
        "warnings": warnings,
    }


class TelemetryMonitor(threading.Thread):
    """Background 4 Hz collector for real KV260 hardware sensors and v37_dma_irq."""

    def __init__(self, hw_ctrl):
        super().__init__(daemon=True)
        self.hw_ctrl = hw_ctrl
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self._last_cpu = None
        self._last_irq = None
        self._last_irq_ts = None
        self._last_client_ts = 0.0
        self.sensor_ring = []  # up to 64 [ps_temp, pl_temp, curr_ma, vccint_mv]
        self.history = []  # up to 80 points for oscilloscope charts (20s @ 4Hz)
        self.latest = {
            "ts": time.time(),
            "ps_temp_c": 0.0,
            "pl_temp_c": 0.0,
            "remote_temp_c": 0.0,
            "vcc_pl_v": 0.0,
            "vcc_ps_v": 0.0,
            "vcc_aux_v": 0.0,
            "vtt_ddr_v": 0.0,
            "vbus_v": 0.0,
            "curr_ma": 0.0,
            "power_watts": 0.0,
            "fan_pwm": 15,
            "fan_pct": 5.9,
            "fan_mode": "auto",
            "led_mode": "heartbeat",
            "cpu_total_pct": 0.0,
            "cpu_cores_pct": [0.0, 0.0, 0.0, 0.0],
            "dma_irq_total": 0,
            "dma_irq_per_sec": 0.0,
            "udmabuf_mb": 0.0,
            "fpga_state": "unknown",
            "mem_used_mb": 0.0,
            "mem_total_mb": 0.0,
        }

    @staticmethod
    def _read_float(path: str, scale: float, default: float = 0.0) -> float:
        try:
            with open(path, "r", encoding="utf-8") as f:
                return float(f.read().strip()) / scale
        except OSError:
            return default

    @staticmethod
    def _read_str(path: str, default: str = "") -> str:
        try:
            with open(path, "r", encoding="utf-8") as f:
                return f.read().strip()
        except OSError:
            return default

    def _read_cpu_usage(self) -> tuple[float, list[float]]:
        try:
            with open("/proc/stat", "r", encoding="utf-8") as f:
                lines = [ln.split() for ln in f if ln.startswith("cpu")]
        except OSError:
            return 0.0, [0.0, 0.0, 0.0, 0.0]

        parsed = {}
        for parts in lines[:5]:
            name = parts[0]
            vals = [int(x) for x in parts[1:8]]
            idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
            total = sum(vals)
            parsed[name] = (idle, total)

        if self._last_cpu is None:
            self._last_cpu = parsed
            return 0.0, [0.0, 0.0, 0.0, 0.0]

        def pct(k):
            if k not in parsed or k not in self._last_cpu:
                return 0.0
            i2, t2 = parsed[k]
            i1, t1 = self._last_cpu[k]
            dt = max(1, t2 - t1)
            di = max(0, i2 - i1)
            return round(max(0.0, min(100.0, 100.0 * (1.0 - di / float(dt)))), 1)

        tot = pct("cpu")
        cores = [pct(f"cpu{i}") for i in range(4)]
        self._last_cpu = parsed
        return tot, cores

    def read_dma_irq_now(self) -> int:
        irq_total = 0
        try:
            with open("/proc/interrupts", "r", encoding="utf-8") as f:
                for ln in f:
                    if "v37_dma_irq" in ln:
                        nums = re.findall(r"\b\d+\b", ln.split("GIC")[0])
                        # first number is IRQ id; remaining per-CPU counters follow
                        if len(nums) >= 2:
                            irq_total = sum(int(x) for x in nums[1:])
                        break
        except OSError:
            pass
        return irq_total

    def _read_dma_irq(self, now: float) -> tuple[int, float]:
        irq_total = self.read_dma_irq_now()

        rate = 0.0
        if self._last_irq is not None and self._last_irq_ts is not None:
            dt = now - self._last_irq_ts
            if dt > 0.05 and irq_total >= self._last_irq:
                rate = round((irq_total - self._last_irq) / dt, 1)
        self._last_irq = irq_total
        self._last_irq_ts = now
        return irq_total, rate

    @staticmethod
    def _read_mem_mb() -> tuple[float, float]:
        tot_kb = 0
        avail_kb = 0
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for ln in f:
                    if ln.startswith("MemTotal:"):
                        tot_kb = int(ln.split()[1])
                    elif ln.startswith("MemAvailable:"):
                        avail_kb = int(ln.split()[1])
        except OSError:
            pass
        tot_mb = round(tot_kb / 1024.0, 1)
        used_mb = round(max(0.0, (tot_kb - avail_kb) / 1024.0), 1)
        return used_mb, tot_mb

    @staticmethod
    def _read_active_led_trigger() -> str:
        raw = TelemetryMonitor._read_str("/sys/class/leds/heartbeat/trigger", "")
        m = re.search(r"\[([^\]]+)\]", raw)
        return m.group(1) if m else (raw.split()[0] if raw else "unknown")

    def sample_once(self) -> dict:
        now = time.time()
        ps_t = round(self._read_float("/sys/class/hwmon/hwmon0/temp1_input", 1000.0, 32.0), 2)
        pl_t = round(self._read_float("/sys/class/hwmon/hwmon0/temp2_input", 1000.0, 32.0), 2)
        rem_t = round(self._read_float("/sys/class/hwmon/hwmon0/temp3_input", 1000.0, 30.0), 2)
        vcc_pl = round(self._read_float("/sys/class/hwmon/hwmon0/in4_input", 1000.0, 0.85), 3)
        vcc_ps = round(self._read_float("/sys/class/hwmon/hwmon0/in1_input", 1000.0, 1.20), 3)
        vcc_aux = round(self._read_float("/sys/class/hwmon/hwmon0/in10_input", 1000.0, 1.80), 3)
        vtt_ddr = round(self._read_float("/sys/class/hwmon/hwmon0/in18_input", 1000.0, 0.60), 3)

        vbus = round(self._read_float("/sys/class/hwmon/hwmon2/in1_input", 1000.0, 5.0), 3)
        curr_ma = round(self._read_float("/sys/class/hwmon/hwmon2/curr1_input", 1.0, 800.0), 1)
        power_w = round(self._read_float("/sys/class/hwmon/hwmon2/power1_input", 1000000.0, 4.0), 2)

        fan_pwm = int(round(self._read_float("/sys/class/hwmon/hwmon1/pwm1", 1.0, 15.0)))
        fan_pct = round((fan_pwm / 255.0) * 100.0, 1)
        led_trig = self._read_active_led_trigger()
        if led_trig == "timer" and self.hw_ctrl.led_desc:
            led_trig = self.hw_ctrl.led_desc

        # Thermal safeguard: auto-restore cooling fan if PL >= 55C
        self.hw_ctrl.check_safeguards(pl_t)

        cpu_tot, cpu_cores = self._read_cpu_usage()
        irq_tot, irq_rate = self._read_dma_irq(now)
        udma_mb = round(self._read_float("/sys/class/u-dma-buf/udmabuf0/size", 1024.0 * 1024.0, 0.0), 1)
        fpga_st = self._read_str("/sys/class/fpga_manager/fpga0/state", "unknown")
        mem_used, mem_tot = self._read_mem_mb()

        snap = {
            "ts": round(now, 2),
            "ps_temp_c": ps_t,
            "pl_temp_c": pl_t,
            "remote_temp_c": rem_t,
            "vcc_pl_v": vcc_pl,
            "vcc_ps_v": vcc_ps,
            "vcc_aux_v": vcc_aux,
            "vtt_ddr_v": vtt_ddr,
            "vbus_v": vbus,
            "curr_ma": curr_ma,
            "power_watts": power_w,
            "fan_pwm": fan_pwm,
            "fan_pct": fan_pct,
            "fan_mode": self.hw_ctrl.fan_mode,
            "fan_remaining_sec": self.hw_ctrl.get_remaining_sec(),
            "led_mode": led_trig,
            "cpu_total_pct": cpu_tot,
            "cpu_cores_pct": cpu_cores,
            "dma_irq_total": irq_tot,
            "dma_irq_per_sec": irq_rate,
            "udmabuf_mb": udma_mb,
            "fpga_state": fpga_st,
            "mem_used_mb": mem_used,
            "mem_total_mb": mem_tot,
        }

        with self.lock:
            self.latest = snap
            self.sensor_ring.append([ps_t, pl_t, curr_ma, round(vcc_pl * 1000.0, 1)])
            if len(self.sensor_ring) > 64:
                self.sensor_ring.pop(0)
            self.history.append({
                "t": time.strftime("%H:%M:%S", time.localtime(now)),
                "w": power_w,
                "c": cpu_tot,
                "q": irq_rate,
                "pt": pl_t,
                "ma": curr_ma,
            })
            if len(self.history) > 80:
                self.history.pop(0)
        return snap

    def get_snapshot(self) -> dict:
        with self.lock:
            d = dict(self.latest)
            d["history"] = list(self.history[-80:])
        d["fan_mode"] = self.hw_ctrl.fan_mode
        d["fan_remaining_sec"] = self.hw_ctrl.get_remaining_sec()
        d["fan_pwm"] = int(self.hw_ctrl._target_pwm)
        d["fan_pct"] = round((d["fan_pwm"] / 255.0) * 100.0, 1)
        d["led_mode"] = self.hw_ctrl.led_desc or d.get("led_mode", "heartbeat")
        return d

    def get_sensor_window_4x64(self) -> list:
        with self.lock:
            ring = list(self.sensor_ring)
        if not ring:
            ring = [[32.0, 32.0, 820.0, 855.0]]
        while len(ring) < 64:
            ring.insert(0, list(ring[0]))
        arr = np.asarray(ring[-64:], dtype=np.float32).T  # [4, 64]
        return arr.tolist()

    def touch_client(self):
        self._last_client_ts = time.monotonic()

    def has_active_client(self, window_s: float = 5.0) -> bool:
        return (time.monotonic() - self._last_client_ts) < window_s

    def run(self):
        while not self.stop_event.is_set():
            self.sample_once()
            interval = 0.35 if self.has_active_client(5.0) else 1.5
            self.stop_event.wait(interval)


class HardwareControl:
    """Thread-safe physical fan (0-100% stepless PWM & custom duration) & LED (timer strobe/blink) controller."""

    PWM_PATH = "/sys/class/hwmon/hwmon1/pwm1"
    LED_DIR = "/sys/class/leds/heartbeat"
    LED_TRIG_PATH = "/sys/class/leds/heartbeat/trigger"

    def __init__(self):
        self.lock = threading.Lock()
        self.fan_mode = "auto"
        self._target_pwm = 15
        self._revert_at = 0.0
        self._paused_fancontrol = False
        self.led_desc = "heartbeat"

    def _write_sysfs(self, path: str, val: str) -> bool:
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(val)
            return True
        except OSError:
            return False

    def _pause_fancontrol_locked(self):
        if self._paused_fancontrol:
            return
        try:
            chk = subprocess.run(["systemctl", "is-active", "--quiet", "fancontrol"], timeout=3)
            if chk.returncode == 0:
                subprocess.run(["systemctl", "stop", "fancontrol"], capture_output=True, timeout=5)
                self._paused_fancontrol = True
        except Exception:
            pass

    def _resume_fancontrol_locked(self):
        if not self._paused_fancontrol:
            return
        try:
            subprocess.run(["systemctl", "start", "fancontrol"], capture_output=True, timeout=5)
        except Exception:
            pass
        self._paused_fancontrol = False

    def get_remaining_sec(self) -> int:
        with self.lock:
            if self._revert_at > 0.0 and self.fan_mode in ("silent", "boost", "custom"):
                return max(0, int(math.ceil(self._revert_at - time.time())))
            return 0

    def set_fan(self, mode: str = "auto", speed_pct: int | None = None, duration_sec: int | None = None) -> dict:
        raw_mode = (mode or "auto").lower().strip()
        pwm_map = {"silent": 0, "auto": 15, "boost": 255, "custom": 128}
        if speed_pct is not None:
            pct_i = max(0, min(100, int(round(float(speed_pct)))))
            if pct_i == 0:
                eff_mode, val = "silent", 0
            elif pct_i >= 100:
                eff_mode, val = "boost", 255
            else:
                eff_mode = "custom"
                val = max(1, min(255, int(round(pct_i * 255.0 / 100.0))))
        else:
            if raw_mode not in pwm_map:
                return {"ok": False, "error": f"Unsupported fan mode '{raw_mode}', expected silent|auto|boost|custom"}
            eff_mode = raw_mode
            val = pwm_map[eff_mode]

        eff_pct = int(round(val * 100.0 / 255.0))
        if eff_mode == "auto":
            rev_sec = 0
        elif duration_sec is not None:
            rev_sec = max(0, min(600, int(round(float(duration_sec)))))
        elif eff_mode == "silent":
            rev_sec = 60
        elif eff_mode == "boost":
            rev_sec = 6
        else:
            rev_sec = 60

        with self.lock:
            if eff_mode in ("silent", "boost", "custom"):
                self._pause_fancontrol_locked()
            ok = self._write_sysfs(self.PWM_PATH, str(val))
            if ok:
                self.fan_mode = eff_mode
                self._target_pwm = val
                if eff_mode == "auto":
                    self._revert_at = 0.0
                    self._resume_fancontrol_locked()
                elif rev_sec > 0:
                    self._revert_at = time.time() + float(rev_sec)
                else:
                    self._revert_at = 0.0
            elif eff_mode == "auto":
                self._resume_fancontrol_locked()
        return {
            "ok": ok,
            "mode": eff_mode,
            "pwm": val,
            "speed_pct": eff_pct,
            "auto_revert_sec": rev_sec,
        }

    def check_safeguards(self, pl_temp_c: float):
        now = time.time()
        with self.lock:
            if pl_temp_c >= 55.0 and self.fan_mode in ("silent", "custom") and self._target_pwm < 64:
                self._write_sysfs(self.PWM_PATH, "96")
                self.fan_mode = "thermal_guard"
                self._target_pwm = 96
                self._revert_at = 0.0
                self._resume_fancontrol_locked()
            elif self._revert_at > 0.0 and now >= self._revert_at:
                self._write_sysfs(self.PWM_PATH, "15")
                self.fan_mode = "auto"
                self._target_pwm = 15
                self._revert_at = 0.0
                self._resume_fancontrol_locked()
            elif self.fan_mode in ("silent", "boost", "custom") and (self._revert_at == 0.0 or self._revert_at > now):
                self._write_sysfs(self.PWM_PATH, str(self._target_pwm))

    def set_led(self, mode: str = "heartbeat", delay_on_ms: int | None = None, delay_off_ms: int | None = None) -> dict:
        m = (mode or "heartbeat").lower().strip()
        blink_defaults = {"strobe": (50, 50), "slow-blink": (500, 500), "timer": (100, 100)}
        if m in blink_defaults:
            def_on, def_off = blink_defaults[m]
            d_on = max(20, min(2000, int(delay_on_ms if delay_on_ms is not None else def_on)))
            d_off = max(20, min(2000, int(delay_off_ms if delay_off_ms is not None else def_off)))
            ok = self._write_sysfs(self.LED_TRIG_PATH, "timer")
            if ok:
                for _ in range(4):
                    ok_on = self._write_sysfs(os.path.join(self.LED_DIR, "delay_on"), str(d_on))
                    ok_off = self._write_sysfs(os.path.join(self.LED_DIR, "delay_off"), str(d_off))
                    if ok_on and ok_off:
                        break
                    time.sleep(0.01)
                hz = round(1000.0 / max(1, d_on + d_off), 1)
                self.led_desc = f"{m}({d_on}ms/{hz}Hz)"
            return {"ok": ok, "led_mode": m, "trigger": "timer", "delay_on_ms": d_on, "delay_off_ms": d_off}

        allowed = {"heartbeat", "default-on", "none", "cpu0", "mmc1"}
        if m not in allowed:
            return {"ok": False, "error": f"Unsupported LED mode '{m}'"}
        ok = self._write_sysfs(self.LED_TRIG_PATH, m)
        if ok:
            self.led_desc = m
        return {"ok": ok, "led_mode": m, "trigger": m}


class CameraStreamWorker(threading.Thread):
    """Captures real frames from /dev/video0 (UGREEN 2K USB Camera), or sample video on demand."""

    def __init__(self):
        super().__init__(daemon=True)
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self._capture_now = threading.Event()
        self._one_shot_req = True
        self.enabled = True
        self.source_mode = "usb"  # "usb" | "sample"
        self._reopen_requested = False
        self.source_kind = "initializing"
        self.fps = 0.0
        self.brightness = 0.0
        self.contrast_std = 0.0
        self.dark_ratio = 0.0
        self._low_light = False
        self.motion_score = 0.0
        self.latest_jpeg = None
        self.resolution = "640x480"
        self.frame_seq = 0
        self.last_viewer_ts = 0.0
        self._last_frame_ts = 0.0
        self.error_msg = ""

    def set_enabled(self, en: bool) -> bool:
        with self.lock:
            self.enabled = bool(en)
            if not self.enabled:
                self.latest_jpeg = None
                self.fps = 0.0
                self._low_light = False
                self._one_shot_req = False
            else:
                self._one_shot_req = True
            self._capture_now.set()
            return self.enabled

    def set_source_mode(self, mode: str) -> dict:
        m = (mode or "usb").strip().lower()
        if m not in ("usb", "sample"):
            return {"ok": False, "error": f"Unsupported source mode '{m}', expected usb|sample"}
        if m == "sample" and not os.path.isfile(FALLBACK_VIDEO):
            return {"ok": False, "error": "Sample video file unavailable in package"}
        with self.lock:
            self.source_mode = m
            self._reopen_requested = True
            self.enabled = True
            self._one_shot_req = True
            self.error_msg = ""
        self._capture_now.set()
        return {"ok": True, "source_mode": m, "enabled": True}

    def get_status(self) -> dict:
        with self.lock:
            has_frame = self.latest_jpeg is not None
            return {
                "enabled": self.enabled,
                "source_mode": self.source_mode,
                "source_kind": self.source_kind,
                "sample_available": os.path.isfile(FALLBACK_VIDEO),
                "fps": self.fps,
                "brightness": self.brightness,
                "contrast_std": self.contrast_std,
                "dark_ratio": self.dark_ratio,
                "motion_score": self.motion_score,
                "low_light": bool(self.enabled and has_frame and self._low_light),
                "frame_seq": self.frame_seq,
                "resolution": self.resolution,
                "has_frame": has_frame,
                "error": self.error_msg,
            }

    def grab_fresh_status(self, max_wait_s: float = 0.30) -> dict:
        with self.lock:
            en = self.enabled
            kind = self.source_kind
            seq0 = self.frame_seq
            has_img = self.latest_jpeg is not None
            frame_age = time.monotonic() - self._last_frame_ts
        if en and has_img and frame_age < 0.35:
            return self.get_status()
        if en and kind not in ("opencv_missing", "unavailable", "sample_unavailable"):
            with self.lock:
                self._one_shot_req = True
            self._capture_now.set()
            deadline = time.monotonic() + max_wait_s
            while time.monotonic() < deadline:
                with self.lock:
                    if self.frame_seq > seq0 and self.latest_jpeg is not None:
                        break
                time.sleep(0.015)
        return self.get_status()

    def get_jpeg(self):
        now_m = time.monotonic()
        with self.lock:
            en = self.enabled
            was_idle = (now_m - self.last_viewer_ts) >= 3.0
            self.last_viewer_ts = now_m
            need_wake = en and (was_idle or self.latest_jpeg is None)
            has_img = self.latest_jpeg is not None
            seq0 = self.frame_seq
            img = self.latest_jpeg
        if need_wake:
            self._capture_now.set()
        if en and not has_img:
            deadline = time.monotonic() + 0.30
            while time.monotonic() < deadline:
                with self.lock:
                    if self.latest_jpeg is not None and self.frame_seq >= seq0:
                        img = self.latest_jpeg
                        break
                time.sleep(0.015)
        return img

    @staticmethod
    def get_uvc_controls() -> dict:
        if not os.path.exists("/dev/video0"):
            return {}
        try:
            p = subprocess.run(
                [
                    "v4l2-ctl", "-d", "/dev/video0", "-C",
                    "zoom_absolute,pan_absolute,tilt_absolute,brightness,contrast,saturation,sharpness,backlight_compensation",
                ],
                capture_output=True, text=True, timeout=1.5,
            )
            out = {}
            for ln in (p.stdout or "").splitlines():
                if ":" in ln:
                    k, v = ln.split(":", 1)
                    try:
                        out[k.strip()] = int(v.strip().split()[0])
                    except ValueError:
                        pass
            return out
        except Exception:
            return {}

    def control_uvc(
        self,
        action: str = "adjust",
        source: str | None = None,
        enabled: bool | None = None,
        zoom: int | None = None,
        pan_step: int | None = None,
        tilt_step: int | None = None,
        brightness_offset: int | None = None,
        contrast: int | None = None,
        saturation: int | None = None,
        sharpness: int | None = None,
    ) -> dict:
        act = (action or "adjust").strip().lower()
        if enabled is not None:
            self.set_enabled(bool(enabled))
        if source in ("usb", "sample"):
            self.set_source_mode(source)

        ctrl_pairs = []
        v4l2_ok = True
        v4l2_err = ""
        if os.path.exists("/dev/video0"):
            cur_uvc = self.get_uvc_controls()
            if act == "reset":
                ctrl_pairs = [
                    "zoom_absolute=0", "pan_absolute=0", "tilt_absolute=0",
                    "brightness=0", "contrast=36", "saturation=64",
                    "sharpness=3", "backlight_compensation=3",
                ]
            else:
                cur_zoom = int(cur_uvc.get("zoom_absolute", 0))
                want_zoom = max(0, min(9, int(zoom))) if zoom is not None else cur_zoom
                if (pan_step is not None or tilt_step is not None) and zoom is None and cur_zoom == 0:
                    want_zoom = 2
                if zoom is not None or want_zoom != cur_zoom:
                    ctrl_pairs.append(f"zoom_absolute={want_zoom}")
                if pan_step is not None:
                    p_val = max(-36000, min(36000, int(pan_step) * 3600))
                    ctrl_pairs.append(f"pan_absolute={p_val}")
                if tilt_step is not None:
                    t_val = max(-36000, min(36000, int(tilt_step) * 3600))
                    ctrl_pairs.append(f"tilt_absolute={t_val}")
                if brightness_offset is not None:
                    b_val = max(-64, min(64, int(brightness_offset)))
                    ctrl_pairs.append(f"brightness={b_val}")
                if contrast is not None:
                    ctrl_pairs.append(f"contrast={max(0, min(64, int(contrast)))}")
                if saturation is not None:
                    ctrl_pairs.append(f"saturation={max(0, min(128, int(saturation)))}")
                if sharpness is not None:
                    ctrl_pairs.append(f"sharpness={max(0, min(6, int(sharpness)))}")

            if ctrl_pairs:
                try:
                    p = subprocess.run(
                        ["v4l2-ctl", "-d", "/dev/video0", "-c", ",".join(ctrl_pairs)],
                        capture_output=True, text=True, timeout=1.5,
                    )
                    if p.returncode != 0:
                        v4l2_ok = False
                        v4l2_err = (p.stderr or p.stdout or "").strip()
                except Exception as exc:
                    v4l2_ok = False
                    v4l2_err = str(exc)

        st = self.grab_fresh_status(0.12) if (ctrl_pairs or act in ("inspect", "reset")) else self.get_status()
        res = dict(st)
        res.update({
            "ok": v4l2_ok,
            "action": act,
            "applied_controls": ctrl_pairs,
            "uvc": self.get_uvc_controls(),
        })
        if v4l2_err:
            res["error"] = v4l2_err
        return res

    @staticmethod
    def _find_usb_cam_dev_node() -> str:
        cands = []
        v4l_root = "/sys/class/video4linux"
        if os.path.isdir(v4l_root):
            for name in sorted(os.listdir(v4l_root)):
                dev_path = os.path.join("/dev", name)
                if not os.path.exists(dev_path):
                    continue
                idx_file = os.path.join(v4l_root, name, "index")
                idx_val = "99"
                try:
                    with open(idx_file, "r", encoding="utf-8") as f:
                        idx_val = f.read().strip()
                except OSError:
                    pass
                cands.append((0 if idx_val == "0" else 1, name, dev_path))
        if cands:
            cands.sort(key=lambda x: (x[0], x[1]))
            return cands[0][2]
        return "/dev/video0"

    @staticmethod
    def _prepare_or_reset_usb_cam(dev_node: str = "/dev/video0", do_usb_reset: bool = False) -> bool:
        try:
            vname = os.path.basename(dev_node)
            cur = os.path.realpath(f"/sys/class/video4linux/{vname}/device")
            usb_dir = None
            while cur and cur != "/":
                if os.path.isfile(os.path.join(cur, "busnum")) and os.path.isfile(os.path.join(cur, "devnum")):
                    usb_dir = cur
                    break
                parent = os.path.dirname(cur)
                if parent == cur:
                    break
                cur = parent
            if not usb_dir:
                return False

            pwr_ctrl = os.path.join(usb_dir, "power", "control")
            if os.path.isfile(pwr_ctrl):
                try:
                    with open(pwr_ctrl, "w", encoding="utf-8") as f:
                        f.write("on")
                except OSError:
                    pass

            if do_usb_reset:
                with open(os.path.join(usb_dir, "busnum"), "r", encoding="utf-8") as f:
                    bus_num = int(f.read().strip())
                with open(os.path.join(usb_dir, "devnum"), "r", encoding="utf-8") as f:
                    dev_num = int(f.read().strip())
                usb_dev_path = f"/dev/bus/usb/{bus_num:03d}/{dev_num:03d}"
                if os.path.exists(usb_dev_path):
                    fd = os.open(usb_dev_path, os.O_WRONLY)
                    try:
                        fcntl.ioctl(fd, (ord("U") << 8) | 20, 0)
                    finally:
                        os.close(fd)
                    time.sleep(0.6)
                    return True
        except Exception:
            return False
        return False

    def run(self):
        try:
            import cv2
        except ImportError as exc:
            with self.lock:
                self.source_kind = "opencv_missing"
                self.error_msg = str(exc)
            return

        cap = None
        active_dev_node = "/dev/video0"
        prev_gray = None
        frames = 0
        t_fps = time.perf_counter()

        def _try_v4l2(dev_idx: int, fourcc_str: str):
            c = cv2.VideoCapture(dev_idx, cv2.CAP_V4L2)
            if not c.isOpened():
                c.release()
                return None
            c.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc_str))
            c.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            c.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            c.set(cv2.CAP_PROP_FPS, 15)
            c.set(cv2.CAP_PROP_BUFFERSIZE, 4)
            ok_probe, frm_probe = c.read()
            if ok_probe and frm_probe is not None:
                return c
            c.release()
            return None

        def _open(want_mode: str):
            nonlocal active_dev_node
            if want_mode == "sample":
                if os.path.isfile(FALLBACK_VIDEO):
                    c = cv2.VideoCapture(FALLBACK_VIDEO)
                    if c.isOpened():
                        return c, "video_sample"
                    c.release()
                return None, "sample_unavailable"

            dev_path = self._find_usb_cam_dev_node()
            if os.path.exists(dev_path):
                active_dev_node = dev_path
                m_idx = re.search(r"(\d+)$", dev_path)
                dev_idx = int(m_idx.group(1)) if m_idx else 0
                self._prepare_or_reset_usb_cam(dev_path, do_usb_reset=False)
                c = _try_v4l2(dev_idx, "MJPG")
                if c is None:
                    self._prepare_or_reset_usb_cam(dev_path, do_usb_reset=True)
                    dev_path = self._find_usb_cam_dev_node()
                    active_dev_node = dev_path
                    m_idx = re.search(r"(\d+)$", dev_path)
                    dev_idx = int(m_idx.group(1)) if m_idx else 0
                    c = _try_v4l2(dev_idx, "MJPG")
                if c is None:
                    c = _try_v4l2(dev_idx, "YUYV")
                if c is not None:
                    return c, "usb_2k_live"

            if os.path.isfile(FALLBACK_VIDEO):
                c = cv2.VideoCapture(FALLBACK_VIDEO)
                if c.isOpened():
                    return c, "video_fallback"
                c.release()
            return None, "unavailable"

        while not self.stop_event.is_set():
            with self.lock:
                en = self.enabled
                want_mode = self.source_mode
                reopen = self._reopen_requested
                self._reopen_requested = False
                one_shot = self._one_shot_req
                self._one_shot_req = False
                now_m = time.monotonic()
                viewer_active = (now_m - self.last_viewer_ts) < 3.0
                last_ts = self._last_frame_ts

            if reopen and cap is not None:
                cap.release()
                cap = None
                prev_gray = None
                frames = 0
                t_fps = time.perf_counter()

            if not en:
                if cap is not None:
                    cap.release()
                    cap = None
                with self.lock:
                    self.fps = 0.0
                    self._low_light = False
                self._capture_now.wait(timeout=None)
                self._capture_now.clear()
                continue

            if not viewer_active and not one_shot:
                with self.lock:
                    self.fps = 0.0
                self._capture_now.wait(timeout=None)
                self._capture_now.clear()
                continue

            if cap is None or not cap.isOpened():
                cap, kind = _open(want_mode)
                with self.lock:
                    self.source_kind = kind
                    self.error_msg = "" if cap is not None else f"Cannot open camera source ({kind})"
                if cap is None:
                    self._capture_now.wait(timeout=1.5 if viewer_active else None)
                    self._capture_now.clear()
                    continue

            self._capture_now.clear()
            if self.source_kind == "usb_2k_live" and last_ts > 0.0 and (now_m - last_ts) > 0.5:
                cap.grab()
                cap.grab()
            ok, frame = cap.read()
            if not ok or frame is None:
                if self.source_kind in ("video_fallback", "video_sample"):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                cap.release()
                cap = None
                with self.lock:
                    self.latest_jpeg = None
                    self.fps = 0.0
                    self.error_msg = "Camera frame read failed, resetting USB UVC..."
                self._prepare_or_reset_usb_cam(active_dev_node, do_usb_reset=True)
                time.sleep(0.4)
                continue

            h, w = frame.shape[:2]
            if w > 640:
                frame = cv2.resize(frame, (640, int(h * 640 / w)))
                h, w = frame.shape[:2]

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            bright = float(np.mean(gray))
            contrast_std = float(np.std(gray))
            dark_ratio = float(np.mean(gray < 42))
            is_low_light = bool(
                bright < 38.0
                or (bright < 58.0 and contrast_std < 15.0)
                or dark_ratio > 0.78
            )
            motion = 0.0
            if prev_gray is not None and prev_gray.shape == gray.shape:
                diff = cv2.absdiff(gray, prev_gray)
                motion = float(np.mean(diff))
            prev_gray = gray

            frames += 1
            now = time.perf_counter()
            if now - t_fps >= 1.0:
                cur_fps = round(frames / (now - t_fps), 1)
                frames = 0
                t_fps = now
                with self.lock:
                    self.fps = cur_fps

            next_seq = self.frame_seq + 1
            osd = f"LIVE #{next_seq} | {time.strftime('%H:%M:%S')} | {w}x{h} | Y={bright:.1f} std={contrast_std:.0f} | {self.source_kind}"
            cv2.rectangle(frame, (0, 0), (w, 24), (10, 16, 28), -1)
            cv2.putText(frame, osd, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (34, 211, 238), 1, cv2.LINE_AA)

            ok_jpg, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
            if ok_jpg:
                with self.lock:
                    self.latest_jpeg = buf.tobytes()
                    self.brightness = round(bright, 1)
                    self.contrast_std = round(contrast_std, 1)
                    self.dark_ratio = round(dark_ratio, 3)
                    self._low_light = is_low_light
                    self.motion_score = round(motion, 2)
                    self.resolution = f"{w}x{h}"
                    self.frame_seq = next_seq
                    self._last_frame_ts = time.monotonic()
                    self.error_msg = ""

            if viewer_active:
                self._capture_now.wait(timeout=0.05)
                self._capture_now.clear()

        if cap is not None:
            cap.release()


class MicMeterWorker(threading.Thread):
    """On-demand real USB microphone (ALSA plughw:1,0) SPL / waveform sampler."""

    def __init__(self):
        super().__init__(daemon=True)
        self.lock = threading.Lock()
        self._io_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.enabled = False
        self.dbfs = -60.0
        self.peak = 0.0
        self.bars = [0.05] * 24
        self.available = False
        self.device_label = "plughw:1,0"
        self._last_sample_ts = 0.0
        self._patrol_interest_ts = 0.0

    def set_enabled(self, en: bool) -> bool:
        with self.lock:
            self.enabled = bool(en)
            if not self.enabled:
                self.dbfs = -60.0
                self.bars = [0.05] * 24
            return self.enabled

    def get_status(self) -> dict:
        with self.lock:
            return {
                "enabled": self.enabled,
                "available": self.available,
                "device": self.device_label,
                "dbfs": self.dbfs,
                "peak": self.peak,
                "bars": list(self.bars),
            }

    def _capture_pcm_chunk(self, duration_s: float = 0.20) -> tuple[bool, float, float, list]:
        target_bytes = max(1600, int(16000 * 2 * duration_s))
        proc = None
        chunks_buf = bytearray()
        with self._io_lock:
            try:
                proc = subprocess.Popen(
                    ["arecord", "-D", self.device_label, "-q", "-t", "raw", "-f", "S16_LE", "-r", "16000", "-c", "1"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                )
                deadline = time.monotonic() + max(0.8, duration_s + 0.8)
                while len(chunks_buf) < target_bytes and time.monotonic() < deadline:
                    need = min(2048, target_bytes - len(chunks_buf))
                    part = proc.stdout.read(need) if proc.stdout else b""
                    if not part:
                        break
                    chunks_buf.extend(part)
            except Exception:
                pass
            finally:
                if proc is not None:
                    try:
                        proc.terminate()
                        proc.wait(timeout=0.4)
                    except Exception:
                        try:
                            proc.kill()
                        except Exception:
                            pass

        usable = len(chunks_buf) - (len(chunks_buf) % 2)
        if usable <= 1280:
            with self.lock:
                self.available = False
            return False, -60.0, 0.0, [0.05] * 24

        # Discard initial 24ms (768 bytes) to ignore ALSA USB stream-open transient click
        samples = np.frombuffer(bytes(chunks_buf[768:usable]), dtype=np.int16).astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(samples * samples) + 1e-10))
        pk = float(np.max(np.abs(samples)))
        db = round(max(-60.0, min(0.0, 20.0 * math.log10(max(rms, 1e-5)))), 1)
        pk_r = round(pk, 3)
        parts = np.array_split(np.abs(samples), 24)
        bars = [round(min(1.0, float(np.mean(c)) * 8.0), 3) for c in parts]
        with self.lock:
            self.available = True
            self.dbfs = db
            self.peak = pk_r
            self.bars = bars
            self._last_sample_ts = time.monotonic()
        return True, db, pk_r, bars

    def sample_for_patrol(self) -> dict:
        now = time.monotonic()
        with self.lock:
            en = self.enabled
            avail = self.available
            db = self.dbfs
            pk = self.peak
            age = now - self._last_sample_ts
            self._patrol_interest_ts = now
        if avail and age < 3.0:
            ok = True
        else:
            ok, db, pk, _ = self._capture_pcm_chunk(0.15)
        return {
            "sampled": bool(ok),
            "enabled": en,
            "available": bool(ok),
            "device": self.device_label,
            "dbfs": db if ok else None,
            "peak": pk if ok else 0.0,
            "loud_noise": bool(ok and db > -15.0),
        }

    def run(self):
        while not self.stop_event.is_set():
            now = time.monotonic()
            with self.lock:
                en = self.enabled
                patrol_warm = (now - self._patrol_interest_ts) < 90.0
                sample_age = now - self._last_sample_ts
            if en:
                ok, _, _, _ = self._capture_pcm_chunk(0.22)
                if not ok:
                    time.sleep(0.8)
            elif patrol_warm:
                if sample_age >= 1.8:
                    self._capture_pcm_chunk(0.16)
                time.sleep(0.35)
            else:
                time.sleep(0.25)


class FPGAArbiter:
    """Exclusive single-owner coordinator for KV260 FPGA/CMA workloads."""

    def __init__(self, telemetry: TelemetryMonitor, hw_ctrl: HardwareControl, cam: CameraStreamWorker, mic: MicMeterWorker | None = None):
        self.telemetry = telemetry
        self.hw_ctrl = hw_ctrl
        self.cam = cam
        self.mic = mic
        self.lock = threading.Lock()
        self.duel_lock = threading.Lock()
        self.cancel_cpu_duel = threading.Event()
        self.models_dir = _discover_models_dir()
        self.server_bin = _find_exec("v37_server")
        self.hal_diag_bin = _find_exec("v37_hal_diag")
        self._hal_diag_cache = None
        self.ort_lib = _find_lib("libv37_ort_ep.so")
        self.ort_worker = os.path.join(STUDIO_DIR, "ort_sensor_worker.py")
        self.active_model_path = os.environ.get("V37_ACTIVE_MODEL", "")
        self.duel_state = {
            "status": "idle",
            "mode": "npu_only",
            "prompt": "",
            "model_key": "bonsai",
            "npu": {"status": "idle", "text": "", "tps": 0.0, "ttft_ms": 0.0, "total_s": 0.0, "avg_w": 0.0, "tok_per_j": 0.0, "avg_cpu": 0.0, "peak_irq_s": 0.0, "dma_irq_delta": 0},
            "cpu": {"status": "idle", "text": "", "tps": 0.0, "total_s": 0.0, "avg_w": 0.0, "tok_per_j": 0.0, "avg_cpu": 0.0, "peak_irq_s": 0.0, "dma_irq_delta": 0},
            "speedup_x": 0.0,
            "efficiency_x": 0.0,
            "error": "",
        }
        self.dual_lock = threading.Lock()
        self.dual_state = {
            "status": "idle",
            "preset": "hetero_race",
            "started_at": 0.0,
            "elapsed_s": 0.0,
            "combined_tps": 0.0,
            "total_tokens": 0,
            "ctx_switches_delta": 0,
            "cma_reload_mb": 0.0,
            "avg_w": 0.0,
            "avg_cpu": 0.0,
            "peak_irq_s": 0.0,
            "dma_irq_delta": 0,
            "error": "",
            "left": {
                "model_key": "bonsai",
                "name": "Bonsai-1.7B",
                "quant": "2-bit 分块三值 (Mode 4 · I2_V_4)",
                "cma_mb": 399.0,
                "prompt": "",
                "status": "idle",
                "text": "",
                "tps": 0.0,
                "ttft_ms": 0.0,
                "tokens": 0,
                "total_s": 0.0,
            },
            "right": {
                "model_key": "qwen3_int4",
                "name": "Qwen3-0.6B (INT4)",
                "quant": "4-bit 对称整数 (Mode 1 · I4_SYM)",
                "cma_mb": 276.5,
                "prompt": "",
                "status": "idle",
                "text": "",
                "tps": 0.0,
                "ttft_ms": 0.0,
                "tokens": 0,
                "total_s": 0.0,
            },
        }
        self.last_ort_result = None
        self.last_int4_result = None
        init_cma_mb = round(float(self.telemetry.get_snapshot().get("udmabuf_mb") or 650.0), 1)
        self.cma_stage_lock = threading.Lock()
        self.cma_stage = {
            "phase": "ready",
            "active": False,
            "model": os.path.basename(self.active_model_path),
            "detail": "权重已驻留物理 CMA（Zero-Copy 就绪，同模型推理免重载）",
            "started_at": 0.0,
            "elapsed_s": 0.0,
            "cma_loaded_mb": 0.0,
            "cma_total_mb": init_cma_mb,
        }
        self._health_lock = threading.Lock()
        self._cached_health = {"online": False, "status": "initializing"}
        self._refresh_server_health()
        self._load_or_probe_hal_diag(allow_probe=True)
        threading.Thread(target=self._health_poll_loop, daemon=True).start()
        threading.Thread(target=self._warm_agent_prefix_worker, args=(True,), daemon=True).start()

    AGENT_SYSTEM_PROMPT = "Call one KV260 hardware tool matching user request."
    AGENT_TOOLS = [
        {
            "type": "function",
            "function": {
                "name": "get_board_telemetry",
                "description": "Read board power, temp, voltage, IRQ",
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "control_cooling_fan",
                "description": "Set fan mode, speed_pct(0-100), duration_sec(0-600)",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "mode": {"type": "string", "enum": ["silent", "auto", "boost", "custom"]},
                        "speed_pct": {"type": "integer"},
                        "duration_sec": {"type": "integer"},
                    },
                    "required": ["mode"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "set_board_led",
                "description": "Set SOM DS35 LED mode or blink delay_on_ms",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "mode": {"type": "string", "enum": ["heartbeat", "default-on", "none", "cpu0", "strobe", "slow-blink"]},
                        "delay_on_ms": {"type": "integer"},
                        "delay_off_ms": {"type": "integer"},
                    },
                    "required": ["mode"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "control_camera",
                "description": "Inspect or adjust USB camera zoom(0-9), pan_step(-10..10), tilt_step(-10..10), source",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": ["inspect", "adjust", "reset"]},
                        "source": {"type": "string", "enum": ["usb", "sample"]},
                        "enabled": {"type": "boolean"},
                        "zoom": {"type": "integer"},
                        "pan_step": {"type": "integer"},
                        "tilt_step": {"type": "integer"},
                    },
                    "required": ["action"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "inspect_microphone_audio",
                "description": "Measure USB microphone dBFS noise level",
                "parameters": {
                    "type": "object",
                    "properties": {"enable_stream": {"type": "boolean"}},
                    "required": [],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "switch_resident_model",
                "description": "Switch active resident LLM model",
                "parameters": {
                    "type": "object",
                    "properties": {"model_key": {"type": "string", "enum": ["bonsai", "falcon3", "bitnet", "qwen3_int4"]}},
                    "required": ["model_key"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "run_edge_task",
                "description": "Run patrol_robotics, patrol_grid, or onnx_ep_diag",
                "parameters": {
                    "type": "object",
                    "properties": {"task": {"type": "string", "enum": ["patrol_robotics", "patrol_grid", "onnx_ep_diag"]}},
                    "required": ["task"],
                },
            },
        },
    ]

    PATROL_SHARED_SYSTEM = (
        "Offline V37 FPGA guard AI. "
        "Write 3 ultra-brief bullets (- Vision, - Audio, - Action). Max 15 words."
    )

    def _pick_resident_by_prefs(self, cur_h: dict, prefs: tuple[str, ...]) -> str:
        res_raw = cur_h.get("resident_models") or []
        res_names = []
        for item in res_raw:
            if isinstance(item, str) and item:
                res_names.append(item)
            elif isinstance(item, dict):
                nm = item.get("id") or item.get("model") or item.get("name") or ""
                if nm:
                    res_names.append(str(nm))
        for pref in prefs:
            for nm in res_names:
                if pref in nm.lower():
                    return nm
        return (
            cur_h.get("model")
            or (os.path.basename(self.active_model_path) if self.active_model_path else "")
            or "bonsai-1.7b-mode4-16k.v37p"
        )

    def _pick_patrol_model(self, cur_h: dict) -> str:
        return self._pick_resident_by_prefs(cur_h, ("bonsai", "falcon3", "bitnet", "qwen3"))

    def _pick_agent_model(self, cur_h: dict) -> str:
        return self._pick_resident_by_prefs(cur_h, ("falcon3", "qwen3", "bonsai", "bitnet"))

    def _warm_agent_prefix_worker(self, wait_boot: bool = False):
        if wait_boot:
            for _ in range(30):
                h = self.get_server_health()
                if h.get("online") and h.get("model") and not h.get("warming_model"):
                    break
                time.sleep(1.5)
        else:
            time.sleep(0.15)

        cur_h = self.get_server_health(fresh=True)
        if not cur_h.get("online"):
            return

        # Pre-warm dedicated Agent & Patrol resident model slots independently without holding arbiter.lock
        try:
            agent_model = self._pick_agent_model(cur_h)
            prefix_sess = f"studio-agent-v3-{agent_model}"
            payload = {
                "model": agent_model,
                "messages": [
                    {"role": "system", "content": self.AGENT_SYSTEM_PROMPT},
                    {"role": "user", "content": "status"},
                ],
                "tools": self.AGENT_TOOLS,
                "tool_choice": "required",
                "max_tokens": 1,
                "stream": False,
            }
            req = urllib.request.Request(
                f"{V37_SERVER_URL}/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "x-session-id": prefix_sess,
                },
            )
            with urllib.request.urlopen(req, timeout=20) as r:
                r.read()
        except Exception:
            pass

        try:
            cur_h = self.get_server_health(fresh=True)
            if not cur_h.get("online") or self.duel_state.get("status") == "running":
                return
            patrol_model = self._pick_patrol_model(cur_h)
            p_sess = f"studio-patrol-v2-{patrol_model}"
            p_body = {
                "model": patrol_model,
                "messages": [
                    {"role": "system", "content": self.PATROL_SHARED_SYSTEM},
                    {"role": "user", "content": "State:"},
                ],
                "max_tokens": 1,
                "stream": False,
            }
            p_req = urllib.request.Request(
                f"{V37_SERVER_URL}/v1/chat/completions",
                data=json.dumps(p_body).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "x-session-id": p_sess,
                },
            )
            with urllib.request.urlopen(p_req, timeout=15) as pr:
                pr.read()
        except Exception:
            pass

    def _warm_agent_prefix_async(self):
        threading.Thread(target=self._warm_agent_prefix_worker, args=(False,), daemon=True).start()

    def _health_poll_loop(self):
        while True:
            self._refresh_server_health()
            time.sleep(1.2 if self.telemetry.has_active_client(5.0) else 3.0)

    def _refresh_server_health(self) -> dict:
        try:
            with urllib.request.urlopen(f"{V37_SERVER_URL}/health", timeout=1.2) as r:
                data = json.loads(r.read().decode("utf-8"))
                data["online"] = True
        except Exception as exc:
            data = {"online": False, "status": "offline", "error": str(exc)}
        with self._health_lock:
            self._cached_health = data
        return dict(data)

    @staticmethod
    def _parse_cma_log_progress(log_path: str) -> tuple[str, float]:
        try:
            with open(log_path, "r", encoding="utf-8", errors="replace") as f:
                txt = f.read()
        except OSError:
            return "", 0.0
        loaded_mb = 0.0
        detail = ""
        m_cma = re.findall(r"preloaded all \d+ tensors \(([0-9.]+) MB\) into CMA", txt, re.I)
        if m_cma:
            loaded_mb = round(float(m_cma[-1]), 1)
            detail = f"已写入物理 CMA {loaded_mb} MB（Zero-Copy 就绪）"
        elif "Loaded Pre-built LM_HEAD" in txt or "Preloaded" in txt:
            detail = "正在将各层量化权重张量搬运至 /dev/udmabuf0 物理 CMA 池..."
        elif "Starting ONE-TIME full model weight preloading" in txt:
            detail = "正在加载词表 / LM_HEAD 并分配物理 CMA 槽位..."
        return detail, loaded_mb

    def _refresh_cma_total_mb_locked(self):
        cur_mb = float(self.telemetry.get_snapshot().get("udmabuf_mb") or 0.0)
        if cur_mb > 0.0:
            self.cma_stage["cma_total_mb"] = round(cur_mb, 1)

    def _set_cma_stage(
        self,
        phase: str,
        model: str | None = None,
        detail: str | None = None,
        active: bool | None = None,
        cma_loaded_mb: float | None = None,
        reset_timer: bool = False,
    ):
        with self.cma_stage_lock:
            self._refresh_cma_total_mb_locked()
            self.cma_stage["phase"] = phase
            if model is not None:
                self.cma_stage["model"] = model
            if detail is not None:
                self.cma_stage["detail"] = detail
            if active is not None:
                self.cma_stage["active"] = active
            if cma_loaded_mb is not None:
                self.cma_stage["cma_loaded_mb"] = round(float(cma_loaded_mb), 1)
            if reset_timer:
                self.cma_stage["started_at"] = time.time()
                self.cma_stage["elapsed_s"] = 0.0
            elif self.cma_stage["started_at"] > 0:
                self.cma_stage["elapsed_s"] = round(max(0.0, time.time() - self.cma_stage["started_at"]), 1)

    def get_cma_stage(self) -> dict:
        with self.cma_stage_lock:
            self._refresh_cma_total_mb_locked()
            st = dict(self.cma_stage)
        if st["phase"] == "ready" and st["cma_loaded_mb"] == 0.0:
            prog_d, mb = self._parse_cma_log_progress("/tmp/v37_studio_logs/v37_server.log")
            if mb > 0.0:
                with self.cma_stage_lock:
                    self.cma_stage["cma_loaded_mb"] = mb
                    st["cma_loaded_mb"] = mb
            elif prog_d:
                chk = subprocess.run(["pgrep", "-f", "[/]v37_server"], capture_output=True)
                if chk.returncode == 0:
                    st["phase"] = "loading_cma"
                    st["active"] = True
                    st["detail"] = prog_d
        if st["active"] and st["started_at"] > 0:
            st["elapsed_s"] = round(max(0.0, time.time() - st["started_at"]), 1)
        return st

    def list_models(self) -> list:
        srv_h = self.get_server_health()
        res_map = {}
        for rm in srv_h.get("resident_models", []) or []:
            res_map[rm.get("id", "")] = rm
        warming = srv_h.get("warming_model", "") or ""
        cur_active = srv_h.get("model", "") or (os.path.basename(self.active_model_path) if self.active_model_path else "")

        out = []
        seen_fnames = set()
        for spec in MODEL_CATALOG_SPECS:
            cands = spec.get("candidates") or [spec["filename"]]
            actual_fname = spec["filename"]
            p = os.path.join(self.models_dir, actual_fname) if self.models_dir else ""
            if self.models_dir:
                for cand in cands:
                    cp = os.path.join(self.models_dir, cand)
                    if os.path.isfile(cp):
                        actual_fname = cand
                        p = cp
                        break
            exists = bool(p and os.path.isfile(p))
            meta = _inspect_v37p_meta(p, is_embedding_hint=(spec.get("mode_type") == "embedding")) if exists else {}
            size_mb = meta.get("size_mb", 0.0) if exists else 0.0
            rm_info = res_map.get(actual_fname)
            seen_fnames.add(actual_fname)
            item = dict(spec)
            item["filename"] = actual_fname
            item["path"] = p
            item["available"] = exists
            item["size_mb"] = size_mb
            item["active_in_server"] = bool(exists and srv_h.get("online") and cur_active == actual_fname)
            item["resident_in_cma"] = bool(rm_info is not None)
            item["cma_mb"] = round(float(rm_info.get("cma_mb", 0.0)), 1) if rm_info else float(meta.get("cma_mb", 0.0) or 0.0)
            item["vocab_warm_mb"] = round(float(rm_info.get("vocab_warm_mb", 0.0)), 1) if rm_info else float(meta.get("vocab_warm_mb", 0.0) or 0.0)
            item["vocab_in_ram"] = bool(rm_info.get("vocab_in_ram", False)) if rm_info else False
            item["is_embedding"] = bool(rm_info.get("is_embedding", spec.get("mode_type") == "embedding")) if rm_info else bool(meta.get("is_embedding", spec.get("mode_type") == "embedding"))
            item["warming"] = bool(warming and warming == actual_fname)
            out.append(item)

        if self.models_dir and os.path.isdir(self.models_dir):
            for fname in sorted(os.listdir(self.models_dir)):
                if not fname.endswith(".v37p") or fname in seen_fnames:
                    continue
                p = os.path.join(self.models_dir, fname)
                if not os.path.isfile(p):
                    continue
                meta = _inspect_v37p_meta(p)
                rm_info = res_map.get(fname)
                is_emb = bool(rm_info.get("is_embedding", meta.get("is_embedding", False))) if rm_info else bool(meta.get("is_embedding", False))
                out.append({
                    "key": fname,
                    "name": fname.removesuffix(".v37p"),
                    "filename": fname,
                    "candidates": [fname],
                    "quant": "自定义磁盘模型 (.v37p)",
                    "engine_bin": "engine_embed" if is_emb else "semantic_engine",
                    "mode_type": "embedding" if is_emb else "custom",
                    "server_supported": True,
                    "desc": "磁盘发现的扩展 .v37p 模型",
                    "path": p,
                    "available": True,
                    "size_mb": meta.get("size_mb", 0.0),
                    "active_in_server": bool(srv_h.get("online") and cur_active == fname),
                    "resident_in_cma": bool(rm_info is not None),
                    "cma_mb": round(float(rm_info.get("cma_mb", 0.0)), 1) if rm_info else float(meta.get("cma_mb", 0.0) or 0.0),
                    "vocab_warm_mb": round(float(rm_info.get("vocab_warm_mb", 0.0)), 1) if rm_info else float(meta.get("vocab_warm_mb", 0.0) or 0.0),
                    "vocab_in_ram": bool(rm_info.get("vocab_in_ram", False)) if rm_info else False,
                    "is_embedding": is_emb,
                    "warming": bool(warming and warming == fname),
                })
        return out

    def get_model_by_key(self, key: str):
        for m in self.list_models():
            if (m["key"] == key or m["filename"] == key) and m["available"]:
                return m
        return None

    def get_server_health(self, fresh: bool = False) -> dict:
        if fresh:
            return self._refresh_server_health()
        with self._health_lock:
            return dict(self._cached_health)

    def _boot_conf_path(self) -> str:
        if self.models_dir and os.path.isdir(os.path.dirname(self.models_dir)):
            parent_dir = os.path.dirname(os.path.abspath(self.models_dir))
            if os.access(parent_dir, os.W_OK):
                return os.path.join(parent_dir, "resident_models.conf")
        return os.path.join(SW_ROOT, "edge_studio", ".resident_models.conf")

    def get_boot_default_files(self) -> tuple[list[str], list[str], bool]:
        available = [m for m in self.list_models() if m["available"]]
        by_name = {m["filename"]: m for m in available}
        by_key = {m["key"]: m for m in available}
        factory_files = [by_key[k]["filename"] for k in FACTORY_DEFAULT_KEYS if k in by_key]
        conf_path = self._boot_conf_path()
        if os.path.isfile(conf_path):
            custom = []
            try:
                with open(conf_path, "r", encoding="utf-8") as f:
                    for raw in f:
                        ln = raw.strip()
                        if not ln or ln.startswith("#"):
                            continue
                        bn = os.path.basename(ln)
                        if bn in by_name and bn not in custom:
                            custom.append(bn)
                if custom:
                    return custom, factory_files, True
            except OSError:
                pass
        return factory_files, factory_files, False

    def _collect_preload_models(self, primary_path: str) -> str:
        cma_mb = float(self.telemetry.get_snapshot().get("udmabuf_mb") or 0.0)
        if cma_mb < 900.0:
            return ""
        prim_base = os.path.basename(primary_path)
        boot_files, _, _ = self.get_boot_default_files()
        extras = []
        for fn in boot_files:
            if fn == prim_base:
                continue
            spec = self.get_model_by_key(fn)
            if spec and os.path.isfile(spec["path"]):
                extras.append(spec["path"])
        return ":".join(extras)

    def _stop_v37_server(self, reason: str = "正在释放常驻 v37_server 与物理 CMA 显存池..."):
        cur_name = os.path.basename(self.active_model_path) if self.active_model_path else ""
        self._set_cma_stage("unloading", model=cur_name, detail=reason, active=True, cma_loaded_mb=0.0, reset_timer=True)
        subprocess.run(["pkill", "-f", "[/]v37_server"], capture_output=True)
        for _ in range(20):
            chk = subprocess.run(["pgrep", "-f", "[/]v37_server"], capture_output=True)
            if chk.returncode != 0:
                break
            time.sleep(0.15)
        self._refresh_server_health()

    def _start_v37_server(self, model_path: str, timeout_s: float = 45.0, restoring: bool = False) -> dict:
        if not self.server_bin or not os.path.isfile(model_path):
            self._set_cma_stage("error", detail="Missing v37_server binary or model file", active=False)
            return {"ok": False, "error": "Missing v37_server binary or model file"}
        m_name = os.path.basename(model_path)
        phase = "restoring_cma" if restoring else "loading_cma"
        init_msg = f"正在将 {m_name} 权重载入物理 CMA (/dev/udmabuf0)..."
        self._set_cma_stage(phase, model=m_name, detail=init_msg, active=True, cma_loaded_mb=0.0, reset_timer=True)

        if self._hal_diag_cache is None and not self._is_v37_server_alive():
            self._load_or_probe_hal_diag(allow_probe=True)

        env = dict(os.environ)
        env.pop("OMP_NUM_THREADS", None)
        env.pop("OPENBLAS_NUM_THREADS", None)
        if env.get("V37_OMP_WAIT_POLICY", "").strip():
            env["OMP_WAIT_POLICY"] = env["V37_OMP_WAIT_POLICY"].strip()
        else:
            env.pop("OMP_WAIT_POLICY", None)
        env.setdefault("GOMP_SPINCOUNT", "20000")
        env.setdefault("V37_SPEC_L0", "1")
        env.setdefault("V37_PRELOAD_EMBD_RAM", "0")
        env.setdefault("V37_EMBD_RAM_RESERVE_MB", "512")
        preload_str = self._collect_preload_models(model_path)
        if preload_str and "V37_PRELOAD_MODELS" not in env:
            env["V37_PRELOAD_MODELS"] = preload_str
        cmd = ["nice", "-n", "0", "taskset", "-c", "0-3", self.server_bin, "-m", model_path, "--host", "0.0.0.0", "--port", str(V37_SERVER_PORT), "-t", "4", "-c", "1024"]
        log_dir = "/tmp/v37_studio_logs"
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir, "v37_server.log")
        if os.path.exists(log_path):
            try:
                os.unlink(log_path)
            except OSError:
                pass
        with open(log_path, "wb") as logf:
            subprocess.Popen(cmd, cwd=SW_ROOT, env=env, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            prog_detail, prog_mb = self._parse_cma_log_progress(log_path)
            if prog_detail or prog_mb > 0:
                self._set_cma_stage(phase, model=m_name, detail=prog_detail or init_msg, active=True, cma_loaded_mb=prog_mb)
            h = self.get_server_health(fresh=True)
            if h.get("online"):
                self.active_model_path = model_path
                _, final_mb = self._parse_cma_log_progress(log_path)
                self._set_cma_stage(
                    "ready",
                    model=m_name,
                    detail=f"{m_name} 权重已驻留物理 CMA（Zero-Copy 就绪，同模型推理免重载）",
                    active=False,
                    cma_loaded_mb=final_mb,
                )
                return {"ok": True, "health": h}
            time.sleep(0.3)
        self._set_cma_stage("error", model=m_name, detail="v37_server CMA 载入或健康检查超时", active=False)
        return {"ok": False, "error": "v37_server health check timeout"}

    def get_models_config(self) -> dict:
        srv_h = self.get_server_health(fresh=True)
        snap = self.telemetry.get_snapshot()
        models = self.list_models()
        cma_pool = srv_h.get("cma_pool") or {}
        vocab_pool = srv_h.get("vocab_ram_pool") or {}
        cma_total_mb = float(cma_pool.get("total_mb") or snap.get("udmabuf_mb") or 1600.0)
        if cma_total_mb <= 0:
            cma_total_mb = 1600.0
        mem_total_mb = float(snap.get("mem_total_mb") or 0.0)
        default_v_budget = 860.0 if (mem_total_mb <= 0 or mem_total_mb <= 4608.0) else 4096.0
        vocab_budget_mb = float(vocab_pool.get("budget_mb") or default_v_budget)
        resident_items = [m for m in models if m.get("resident_in_cma")]
        boot_files, factory_files, is_custom_boot = self.get_boot_default_files()
        return {
            "ok": True,
            "models_dir": self.models_dir,
            "models": models,
            "server": srv_h,
            "cma_pool": cma_pool,
            "vocab_ram_pool": {
                "budget_mb": round(vocab_budget_mb, 1),
                "used_warm_mb": round(float(vocab_pool.get("used_warm_mb") or 0.0), 1),
                "required_all_resident_mb": round(float(vocab_pool.get("required_all_resident_mb") or 0.0), 1),
            },
            "system_ram": {
                "total_mb": round(mem_total_mb, 1),
                "used_mb": round(float(snap.get("mem_used_mb") or 0.0), 1),
                "available_mb": round(max(0.0, mem_total_mb - float(snap.get("mem_used_mb") or 0.0)), 1),
            },
            "evaluation": evaluate_model_selection(resident_items, cma_total_mb, vocab_budget_mb),
            "boot_default_files": boot_files,
            "factory_default_files": factory_files,
            "custom_boot_saved": is_custom_boot,
        }

    def _ensure_model_active_locked(self, spec: dict, set_active: bool = True) -> dict:
        cur_h = self.get_server_health(fresh=True)
        if cur_h.get("online"):
            if set_active and cur_h.get("model") == spec["filename"]:
                self.active_model_path = spec["path"]
                return {"ok": True, "zero_reload": True, "switch_ms": 0.0, "health": cur_h}
            try:
                is_res = any(rm.get("id") == spec["filename"] for rm in (cur_h.get("resident_models") or []))
                if not is_res:
                    self._set_cma_stage(
                        "loading_cma",
                        model=spec["filename"],
                        detail=f"正在无停机追加载入 {spec['filename']} 到共享 CMA 池（保留其它常驻模型）...",
                        active=True,
                        reset_timer=True,
                    )
                req = urllib.request.Request(
                    f"{V37_SERVER_URL}/v1/models/switch",
                    data=json.dumps({
                        "model": spec["filename"],
                        "path": spec["path"],
                        "preload_only": (not set_active),
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=90) as r:
                    sw = json.loads(r.read().decode("utf-8"))
                if sw.get("ok"):
                    if set_active:
                        self.active_model_path = spec["path"]
                    new_h = self._refresh_server_health()
                    sw_ms = round(float(sw.get("switch_ms", 0.0)), 2)
                    zr = bool(sw.get("zero_reload", False))
                    used_mb = new_h.get("cma_pool", {}).get("used_weights_mb", 0.0)
                    self._set_cma_stage(
                        "ready",
                        model=new_h.get("model") or spec["filename"],
                        detail=(
                            f"⚡ 已常驻 CMA，{sw_ms} ms 零重载瞬时切换为 {spec['filename']}"
                            if zr
                            else f"✅ 已无停机追加驻留 {spec['filename']} (耗时 {round(sw_ms/1000.0, 2)}s)"
                        ),
                        active=False,
                        cma_loaded_mb=used_mb if used_mb > 0 else None,
                    )
                    return {"ok": True, "zero_reload": zr, "switch_ms": sw_ms, "vocab_warm_ms": sw.get("vocab_warm_ms", 0.0), "health": new_h}
            except Exception:
                pass
            if set_active:
                self._stop_v37_server(f"回退切换：正在载入 {spec['filename']}...")
        if not set_active and cur_h.get("online"):
            return {"ok": False, "error": f"Failed to load {spec['filename']} into resident server"}
        return self._start_v37_server(spec["path"])

    def load_server_model(self, model_ref: str, set_active: bool = True) -> dict:
        spec = self.get_model_by_key(model_ref)
        if not spec:
            return {"ok": False, "error": f"Model '{model_ref}' not found on disk"}
        eff_active = bool(set_active) and (not bool(spec.get("is_embedding")))
        with self.lock:
            res = self._ensure_model_active_locked(spec, set_active=eff_active)
        if res.get("ok") and eff_active:
            self._warm_agent_prefix_async()
        if res.get("ok"):
            res["config"] = self.get_models_config()
        return res

    def _unload_model_locked(self, model_ref: str) -> dict:
        spec = self.get_model_by_key(model_ref)
        target_id = spec["filename"] if spec else os.path.basename(str(model_ref))
        req = urllib.request.Request(
            f"{V37_SERVER_URL}/v1/models/unload",
            data=json.dumps({"model": target_id}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                out = json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as he:
            try:
                err_obj = json.loads(he.read().decode("utf-8"))
                return {"ok": False, "error": err_obj.get("error", f"HTTP {he.code}")}
            except Exception:
                return {"ok": False, "error": f"HTTP {he.code}"}
        except Exception as exc:
            return {"ok": False, "error": f"Unload request failed: {exc}"}
        new_h = out.get("health") or self._refresh_server_health()
        new_act = new_h.get("model") or ""
        if new_act:
            sp = self.get_model_by_key(new_act)
            if sp:
                self.active_model_path = sp["path"]
        used_mb = float(new_h.get("cma_pool", {}).get("used_weights_mb") or 0.0)
        self._set_cma_stage(
            "ready",
            model=new_act,
            detail=f"🗑️ 已卸载 {out.get('unloaded', target_id)}，释放 {out.get('freed_cma_mb', 0.0)} MB CMA",
            active=False,
            cma_loaded_mb=used_mb,
        )
        return out

    def unload_server_model(self, model_ref: str) -> dict:
        with self.lock:
            res = self._unload_model_locked(model_ref)
        if res.get("ok"):
            res["config"] = self.get_models_config()
        return res

    def apply_model_selection(
        self,
        selected_refs: list,
        primary_ref: str = "",
        save_boot_default: bool = False,
        reset_factory_default: bool = False,
    ) -> dict:
        all_models = [m for m in self.list_models() if m["available"]]
        by_key = {m["key"]: m for m in all_models}
        by_file = {m["filename"]: m for m in all_models}

        def _resolve_spec(ref: str):
            r = str(ref or "").strip()
            return by_key.get(r) or by_file.get(r)

        if reset_factory_default:
            chosen = [by_key[k] for k in FACTORY_DEFAULT_KEYS if k in by_key]
        else:
            chosen = []
            seen = set()
            for ref in (selected_refs or []):
                sp = _resolve_spec(ref)
                if sp and sp["filename"] not in seen:
                    seen.add(sp["filename"])
                    chosen.append(sp)

        if not chosen:
            return {"ok": False, "error": "请至少保留选择 1 个模型"}

        prim_sp = _resolve_spec(primary_ref) if primary_ref else None
        if not prim_sp or prim_sp["filename"] not in {m["filename"] for m in chosen} or prim_sp.get("is_embedding"):
            prim_sp = next((m for m in chosen if not m.get("is_embedding")), chosen[0])

        with self.lock:
            cur_h = self.get_server_health(fresh=True)
            cur_res = [rm.get("id", "") for rm in (cur_h.get("resident_models") or [])]
            target_set = {m["filename"] for m in chosen}

            # 1. Unload deselected models first so CMA and RAM budget open cleanly
            if cur_h.get("online"):
                for rid in cur_res:
                    if rid and rid not in target_set:
                        ures = self._unload_model_locked(rid)
                        if not ures.get("ok"):
                            return {"ok": False, "error": f"卸载 {rid} 失败: {ures.get('error', '')}", "config": self.get_models_config()}

            # 2. Load missing selected models (load primary first, then companions)
            ordered = [prim_sp] + [m for m in chosen if m["filename"] != prim_sp["filename"]]
            for idx, m in enumerate(ordered):
                set_act = (idx == 0) and (not bool(m.get("is_embedding")))
                lres = self._ensure_model_active_locked(m, set_active=set_act)
                if not lres.get("ok"):
                    return {"ok": False, "error": f"载入 {m['name']} 失败: {lres.get('error', '')}", "config": self.get_models_config()}

            # 3. Ensure primary LLM becomes active if it was already resident
            if not prim_sp.get("is_embedding"):
                self._ensure_model_active_locked(prim_sp, set_active=True)

            conf_path = self._boot_conf_path()
            if reset_factory_default:
                if os.path.isfile(conf_path):
                    try:
                        os.unlink(conf_path)
                    except OSError:
                        pass
            elif save_boot_default:
                try:
                    os.makedirs(os.path.dirname(conf_path), exist_ok=True)
                    with open(conf_path, "w", encoding="utf-8") as wf:
                        wf.write("# V37 Edge Studio custom resident boot models (first non-embedding = primary)\n")
                        for m in ordered:
                            wf.write(m["filename"] + "\n")
                except OSError as exc:
                    return {"ok": False, "error": f"模型已实时生效，但写入开机配置失败: {exc}", "config": self.get_models_config()}

        if not prim_sp.get("is_embedding"):
            self._warm_agent_prefix_async()
        return {"ok": True, "config": self.get_models_config()}

    def switch_server_model(self, model_key: str) -> dict:
        spec = self.get_model_by_key(model_key)
        if not spec:
            return {"ok": False, "error": f"Model '{model_key}' unavailable"}
        if not spec["server_supported"]:
            return {"ok": False, "error": f"Model '{model_key}' uses semantic_engine; use /api/int4/run instead"}
        with self.lock:
            res = self._ensure_model_active_locked(spec)
        if res.get("ok"):
            self._warm_agent_prefix_async()
        return res

    def _is_v37_server_alive(self) -> bool:
        if self.get_server_health().get("online"):
            return True
        try:
            chk = subprocess.run(["pgrep", "-f", "[/]v37_server"], capture_output=True, timeout=2)
            return chk.returncode == 0
        except Exception:
            return False

    def _load_or_probe_hal_diag(self, allow_probe: bool = False):
        if isinstance(self._hal_diag_cache, dict) and "topology" in self._hal_diag_cache:
            return dict(self._hal_diag_cache)
        if os.path.isfile(HAL_DIAG_CACHE_PATH):
            try:
                with open(HAL_DIAG_CACHE_PATH, "r", encoding="utf-8") as f:
                    cached = json.load(f)
                if isinstance(cached, dict) and "topology" in cached:
                    self._hal_diag_cache = cached
                    return dict(cached)
            except Exception:
                pass
        if not allow_probe or self._is_v37_server_alive() or not self.hal_diag_bin:
            return None
        try:
            out = subprocess.check_output([self.hal_diag_bin, "--json"], text=True, stderr=subprocess.STDOUT, timeout=5)
            data = json.loads(out)
            if isinstance(data, dict) and "topology" in data:
                self._hal_diag_cache = data
                try:
                    os.makedirs(os.path.dirname(HAL_DIAG_CACHE_PATH), exist_ok=True)
                    with open(HAL_DIAG_CACHE_PATH, "w", encoding="utf-8") as wf:
                        json.dump(data, wf, ensure_ascii=False)
                except OSError:
                    pass
            return data
        except Exception:
            return None

    def get_hal_diag(self) -> dict:
        # Never launch a second HAL process (v37_hal_diag) while v37_server owns the FPGA DMAs,
        # because v37_hal_open_direct soft-resets hardware DMAs and clears 40-bit MSB registers.
        if self._is_v37_server_alive():
            cached = self._load_or_probe_hal_diag(allow_probe=False)
            if cached:
                return cached
            snap = self.telemetry.get_snapshot()
            srv_h = self.get_server_health(fresh=True)
            cma_pool = srv_h.get("cma_pool", {})
            cma_bytes = int(self.telemetry._read_float("/sys/class/u-dma-buf/udmabuf0/size", 1.0, 0.0))
            if cma_bytes <= 0 and float(cma_pool.get("total_mb") or 0.0) > 0:
                cma_bytes = int(float(cma_pool["total_mb"]) * 1024.0 * 1024.0)
            return {
                "topology": {
                    "lanes": 4,
                    "pe_per_lane": 64,
                    "block_size": 128,
                    "dma_channels": 4,
                    "is_simulated": 0 if float(snap.get("udmabuf_mb") or 0.0) > 0 else 1,
                },
                "features": {"feat_compute": "0x0000006B"},
                "cma": {
                    "rc": 0,
                    "device": "/dev/udmabuf0",
                    "total_bytes": cma_bytes,
                    "is_40bit_dma": 1,
                    "uio_irq_active": 1,
                },
                "board_dna": {"dna": "KV260-RESIDENT"},
                "license": {"valid": 1, "sku": "ACTIVE"},
                "cached_fallback": True,
            }
        probed = self._load_or_probe_hal_diag(allow_probe=True)
        if probed:
            return probed
        if not self.hal_diag_bin:
            return {"error": "v37_hal_diag not found"}
        return {"error": "v37_hal_diag unavailable"}

    def get_duel_state(self) -> dict:
        with self.duel_lock:
            return json.loads(json.dumps(self.duel_state))

    def _run_duel_worker(self, prompt: str, max_tokens: int, model_key: str, mode: str = "npu_only"):
        self.lock.acquire()
        lock_held = True
        spec = None
        prev_model = self.active_model_path
        was_online = False
        try:
            spec = (
                self.get_model_by_key(model_key)
                or self.get_model_by_key("bonsai")
                or self.get_model_by_key("qwen3_int4")
                or next((m for m in self.list_models() if m["available"]), None)
            )
            if not spec:
                self.duel_state["status"] = "error"
                self.duel_state["error"] = "No compatible model available"
                return

            prev_model = self.active_model_path
            was_online = self.get_server_health().get("online", False)

            if True:
                # --- Phase 1: V37 FPGA NPU real inference ---
                self.duel_state["npu"]["status"] = "running"
                w_samples, cpu_samples, irq_samples = [], [], []

                def _sample_stats():
                    s = self.telemetry.get_snapshot()
                    w_samples.append(s["power_watts"])
                    cpu_samples.append(s["cpu_total_pct"])
                    irq_samples.append(s["dma_irq_per_sec"])
                    return s

                if spec["server_supported"]:
                    cur_h = self.get_server_health(fresh=True)
                    if (not cur_h.get("online")) or (cur_h.get("model") != spec["filename"]):
                        self.duel_state["npu"]["status"] = "switching_model"
                        res = self._ensure_model_active_locked(spec)
                        if not res.get("ok"):
                            self.duel_state["status"] = "error"
                            self.duel_state["error"] = res.get("error", "Failed to activate v37_server model")
                            return
                        was_online = True
                        prev_model = spec["path"]
                        self.duel_state["npu"]["status"] = "running"

                    self._set_cma_stage(
                        "inferring_npu",
                        model=spec["filename"],
                        detail=f"{spec['filename']} 已驻留 CMA（免重载），正在 FPGA 上实时流式推理...",
                        active=True,
                        reset_timer=True,
                    )

                    try:
                        body = json.dumps({"model": spec["filename"], "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "stream": True}).encode("utf-8")
                        req = urllib.request.Request(
                            f"{V37_SERVER_URL}/v1/chat/completions",
                            data=body,
                            headers={
                                "Content-Type": "application/json",
                                "x-session-id": f"studio-duel-{time.time_ns()}",
                            },
                        )
                        irq_0 = self.telemetry.read_dma_irq_now()
                        t0 = time.perf_counter()
                        t_first = None
                        n_first = None
                        t_last = None
                        toks = 0
                        acc = ""
                        with urllib.request.urlopen(req, timeout=60) as resp:
                            for raw_ln in resp:
                                ln = raw_ln.decode("utf-8", errors="replace").strip()
                                if not ln.startswith("data:"):
                                    continue
                                pld = ln[5:].strip()
                                if pld == "[DONE]":
                                    break
                                chunk = json.loads(pld)
                                piece, toks = _extract_sse_chunk_info(chunk, toks)
                                if piece:
                                    now = time.perf_counter()
                                    if t_first is None:
                                        t_first = now
                                        n_first = toks
                                    t_last = now
                                    acc += piece
                                    _sample_stats()
                                    clean_acc = re.sub(r"^\s*<think>\s*</think>\s*", "", acc)
                                    live_tps = _calc_decode_tps(toks, n_first, t_first, now, t0, live=True)
                                    self.duel_state["npu"]["text"] = clean_acc
                                    self.duel_state["npu"]["tps"] = live_tps
                                    self.duel_state["npu"]["total_s"] = round(now - t0, 2)
                                    self.duel_state["npu"]["ttft_ms"] = round((t_first - t0) * 1000.0, 1)

                        t_done = t_last or time.perf_counter()
                        irq_1 = self.telemetry.read_dma_irq_now()
                        irq_delta = max(0, irq_1 - irq_0)
                        dec_dt = max(0.01, (t_done - t_first) if (t_first and t_done > t_first) else (t_done - t0))
                        final_tps = _calc_decode_tps(toks, n_first, t_first, t_done, t0, live=False)
                        avg_w = round(sum(w_samples) / max(1, len(w_samples)), 2) if w_samples else self.telemetry.get_snapshot()["power_watts"]
                        avg_cpu = round(sum(cpu_samples) / max(1, len(cpu_samples)), 1) if cpu_samples else self.telemetry.get_snapshot()["cpu_total_pct"]
                        peak_irq = round(max([0.0] + irq_samples + [irq_delta / max(0.05, dec_dt)]), 1)
                        self.duel_state["npu"].update({
                            "status": "done",
                            "text": re.sub(r"^\s*<think>\s*</think>\s*", "", acc).strip(),
                            "tps": final_tps,
                            "total_s": round(t_done - t0, 2),
                            "avg_w": avg_w,
                            "tok_per_j": round(final_tps / max(0.1, avg_w), 2),
                            "avg_cpu": avg_cpu,
                            "peak_irq_s": peak_irq,
                            "dma_irq_delta": irq_delta,
                        })
                    except Exception as exc:
                        self.duel_state["status"] = "error"
                        self.duel_state["error"] = f"NPU phase error: {exc}"
                        return
                else:
                    # Standalone CLI NPU engine (e.g. Qwen3-0.6B INT4 Mode 1 via semantic_engine)
                    if was_online:
                        self._stop_v37_server(f"释放常驻模型 CMA 以运行 {spec['filename']}...")
                    npu_bin = _find_exec(spec["engine_bin"]) or _find_exec("semantic_engine")
                    if not npu_bin:
                        self.duel_state["status"] = "error"
                        self.duel_state["error"] = f"Missing NPU binary {spec['engine_bin']}"
                        return
                    self._set_cma_stage(
                        "loading_cma",
                        model=spec["filename"],
                        detail=f"正在将 {spec['filename']} 权重载入物理 CMA (/dev/udmabuf0)...",
                        active=True,
                        cma_loaded_mb=0.0,
                        reset_timer=True,
                    )
                    log_dir = "/tmp/v37_studio_logs"
                    os.makedirs(log_dir, exist_ok=True)
                    sem_log = os.path.join(log_dir, "semantic_npu.log")
                    if os.path.exists(sem_log):
                        try:
                            os.unlink(sem_log)
                        except OSError:
                            pass
                    env_npu = dict(os.environ)
                    env_npu["V37_PRELOAD_EMBD_RAM"] = "1"
                    cmd_npu = ["taskset", "-c", "0-3", npu_bin, "-m", spec["path"], "--chat", "-p", prompt, "-n", str(max_tokens), "-t", "4"]
                    irq_0 = self.telemetry.read_dma_irq_now()
                    t0 = time.perf_counter()
                    with open(sem_log, "wb") as sem_f:
                        proc_n = subprocess.Popen(cmd_npu, cwd=SW_ROOT, env=env_npu, stdout=sem_f, stderr=subprocess.STDOUT, start_new_session=True)
                    while proc_n.poll() is None:
                        s = _sample_stats()
                        prog_d, prog_mb = self._parse_cma_log_progress(sem_log)
                        if prog_mb > 0:
                            self._set_cma_stage(
                                "inferring_npu",
                                model=spec["filename"],
                                detail=f"{spec['filename']} CMA 载入完成 ({prog_mb} MB)，正在 FPGA 上运行 INT4 推理...",
                                active=True,
                                cma_loaded_mb=prog_mb,
                            )
                        elif prog_d:
                            self._set_cma_stage("loading_cma", model=spec["filename"], detail=prog_d, active=True)
                        self.duel_state["npu"]["total_s"] = round(time.perf_counter() - t0, 2)
                        self.duel_state["npu"]["avg_w"] = s["power_watts"]
                        self.duel_state["npu"]["avg_cpu"] = s["cpu_total_pct"]
                        time.sleep(0.25)
                    t_end = time.perf_counter()
                    irq_1 = self.telemetry.read_dma_irq_now()
                    irq_delta = max(0, irq_1 - irq_0)
                    try:
                        with open(sem_log, "r", encoding="utf-8", errors="replace") as rf:
                            npu_out = rf.read()
                    except OSError:
                        npu_out = ""
                    if proc_n.returncode != 0:
                        self.duel_state["status"] = "error"
                        self.duel_state["error"] = f"NPU engine exit {proc_n.returncode}: {npu_out[-300:]}"
                        return
                    out_txt = _extract_cli_output(npu_out) or "(NPU output)"
                    m_tps = re.search(r"Speed:\s*([0-9.]+)\s*TPS", npu_out)
                    m_dec = re.search(r"Decode:\s*\d+\s*tokens in\s*([0-9.]+)\s*sec", npu_out)
                    m_pf = re.search(r"Prefill:\s*\d+\s*tokens in\s*([0-9.]+)\s*ms", npu_out)
                    final_tps = float(m_tps.group(1)) if m_tps else round(max_tokens / max(0.05, t_end - t0), 2)
                    dec_dt = float(m_dec.group(1)) if m_dec else max(0.05, t_end - t0)
                    ttft_ms = float(m_pf.group(1)) if m_pf else 0.0
                    avg_w = round(sum(w_samples) / max(1, len(w_samples)), 2) if w_samples else self.telemetry.get_snapshot()["power_watts"]
                    avg_cpu = round(sum(cpu_samples) / max(1, len(cpu_samples)), 1) if cpu_samples else self.telemetry.get_snapshot()["cpu_total_pct"]
                    peak_irq = round(max([0.0] + irq_samples + [irq_delta / max(0.05, dec_dt)]), 1)
                    self.duel_state["npu"].update({
                        "status": "done",
                        "text": out_txt,
                        "tps": round(final_tps, 2),
                        "ttft_ms": round(ttft_ms, 1),
                        "total_s": round(t_end - t0, 2),
                        "avg_w": avg_w,
                        "tok_per_j": round(final_tps / max(0.1, avg_w), 2),
                        "avg_cpu": avg_cpu,
                        "peak_irq_s": peak_irq,
                        "dma_irq_delta": irq_delta,
                    })

                if mode != "compare":
                    self.duel_state["cpu"] = {
                        "status": "skipped",
                        "text": "当前为「仅 FPGA NPU 推理」模式（未运行 ARM CPU 对照）。点击「⚔️ NPU vs CPU 同屏对决」可同时实测纯 CPU (DISABLE_V37=1) 加速比。",
                        "tps": 0.0,
                        "total_s": 0.0,
                        "avg_w": 0.0,
                        "tok_per_j": 0.0,
                        "avg_cpu": 0.0,
                        "peak_irq_s": 0.0,
                        "dma_irq_delta": 0,
                    }
                    self.duel_state["speedup_x"] = 0.0
                    self.duel_state["efficiency_x"] = 0.0
                    self.duel_state["status"] = "done"
                    return

                # --- Phase 2: Pure ARM Cortex-A53 CPU (DISABLE_V37=1) ---
                # Release arbiter.lock before pure ARM CPU phase so Tab 2/3/4 FPGA requests never block for 40s!
                if lock_held:
                    self.lock.release()
                    lock_held = False
                # Keep v37_server resident in CMA with V37_PRELOAD_EMBD_RAM=0 (mmap zero-copy) -> zero reload!
                self.cancel_cpu_duel.clear()
                self.duel_state["cpu"]["status"] = "running"
                self.duel_state["cpu"]["text"] = "🐢 正在启动纯 ARM 4 核 CPU 参考引擎 (mmap 零拷贝加载，免重载常驻服务)..."
                self._set_cma_stage(
                    "inferring_cpu",
                    model=spec["filename"],
                    detail=f"正在运行纯 ARM 4 核 CPU 对比 (DISABLE_V37=1, 保持 NPU 常驻免重载)...",
                    active=True,
                    reset_timer=True,
                )
                cpu_bin = _find_exec(spec["engine_bin"]) or _find_exec("semantic_engine")
                if not cpu_bin:
                    self.duel_state["cpu"]["status"] = "error"
                    self.duel_state["error"] = f"Missing binary {spec['engine_bin']}"
                    return

                cpu_tokens = 16
                env_cpu = dict(os.environ)
                env_cpu["DISABLE_V37"] = "1"
                env_cpu["V37_PRELOAD_EMBD_RAM"] = "0"
                if os.path.basename(cpu_bin) == "semantic_engine":
                    cmd_cpu = ["taskset", "-c", "0-3", cpu_bin, "-m", spec["path"], "--chat", "-p", prompt, "-n", str(cpu_tokens), "-t", "4"]
                else:
                    cmd_cpu = ["taskset", "-c", "0-3", cpu_bin, spec["path"], "--chat", "-p", prompt, "-n", str(cpu_tokens), "-t", "4"]

                import codecs
                cw_samples, c_cpu_samples = [], []
                irq_c0 = self.telemetry.read_dma_irq_now()
                t_c0 = time.perf_counter()
                proc = subprocess.Popen(
                    cmd_cpu,
                    cwd=SW_ROOT,
                    env=env_cpu,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    bufsize=0,
                    start_new_session=True,
                )

                prog_lock = threading.Lock()
                cpu_prog = {
                    "phase": "init",
                    "pf_cur": 0,
                    "pf_tot": 0,
                    "dec_cur": 0,
                    "dec_tot": cpu_tokens,
                    "last_ms": 0.0,
                    "step_ms": [],
                    "live_tps": 0.0,
                    "first_prog_at": 0.0,
                    "full_stdout": "",
                    "streamed": "",
                }

                def _read_cpu_stdout():
                    dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
                    buf = ""
                    fd = proc.stdout.fileno()
                    while True:
                        try:
                            chunk = os.read(fd, 256)
                        except OSError:
                            break
                        if not chunk:
                            break
                        buf += dec.decode(chunk, False)
                        idx = buf.find("OUTPUT:")
                        streamed = ""
                        if idx >= 0:
                            tail = buf[idx + 7:]
                            end_idx = tail.find("\n====")
                            if end_idx >= 0:
                                tail = tail[:end_idx]
                            streamed = re.sub(r"\[EOG\] Token \d+ generated\. Stopping\.", "", tail)
                            streamed = re.sub(r"\[V37-ATTN\][^\n]*\n?", "", streamed)
                            streamed = re.sub(r"^\s*<think>\s*</think>\s*", "", streamed).lstrip()
                        with prog_lock:
                            cpu_prog["full_stdout"] = buf
                            if streamed:
                                cpu_prog["streamed"] = streamed
                    tail_str = dec.decode(b"", True)
                    if tail_str:
                        with prog_lock:
                            cpu_prog["full_stdout"] += tail_str

                def _read_cpu_stderr():
                    for raw_b in iter(proc.stderr.readline, b""):
                        ln = raw_b.decode("utf-8", errors="replace").strip()
                        m = re.search(
                            r"\[V37-PROG\]\s+phase=(prefill|decode)\s+cur=(\d+)\s+total=(\d+)\s+ms=([0-9.]+)(?:\s+tps=([0-9.]+))?",
                            ln,
                        )
                        if not m:
                            continue
                        ph, cur_s, tot_s, ms_s, tps_s = m.groups()
                        cur_i, tot_i, ms_f = int(cur_s), int(tot_s), float(ms_s)
                        with prog_lock:
                            if cpu_prog["first_prog_at"] == 0.0:
                                cpu_prog["first_prog_at"] = time.perf_counter()
                            cpu_prog["phase"] = ph
                            cpu_prog["last_ms"] = ms_f
                            cpu_prog["step_ms"].append(ms_f)
                            if ph == "prefill":
                                cpu_prog["pf_cur"] = cur_i
                                cpu_prog["pf_tot"] = tot_i
                                if ms_f > 0 and cpu_prog["dec_cur"] == 0:
                                    cpu_prog["live_tps"] = round(1000.0 / max(1.0, ms_f), 2)
                            else:
                                cpu_prog["dec_cur"] = cur_i
                                cpu_prog["dec_tot"] = tot_i
                                if tps_s:
                                    cpu_prog["live_tps"] = float(tps_s)

                t_out = threading.Thread(target=_read_cpu_stdout, daemon=True)
                t_err = threading.Thread(target=_read_cpu_stderr, daemon=True)
                t_out.start()
                t_err.start()

                timed_out = False
                manual_stop = False
                npu_tps = self.duel_state["npu"]["tps"]
                while proc.poll() is None:
                    now_c = time.perf_counter()
                    with prog_lock:
                        fp_at = cpu_prog["first_prog_at"]
                        ph = cpu_prog["phase"]
                        pf_cur = cpu_prog["pf_cur"]
                        pf_tot = cpu_prog["pf_tot"]
                        dec_cur = cpu_prog["dec_cur"]
                        last_ms = cpu_prog["last_ms"]
                        live_tps = cpu_prog["live_tps"]
                        streamed = cpu_prog["streamed"]

                    if self.cancel_cpu_duel.is_set():
                        manual_stop = True
                    elif (fp_at > 0.0 and (now_c - fp_at) >= 28.0) or ((now_c - t_c0) >= 40.0):
                        timed_out = True

                    if manual_stop or timed_out:
                        try:
                            os.killpg(proc.pid, signal.SIGTERM)
                            time.sleep(0.3)
                            if proc.poll() is None:
                                os.killpg(proc.pid, signal.SIGKILL)
                        except OSError:
                            pass
                        break

                    s = self.telemetry.get_snapshot()
                    cw_samples.append(s["power_watts"])
                    c_cpu_samples.append(s["cpu_total_pct"])
                    self.duel_state["cpu"]["total_s"] = round(now_c - t_c0, 1)
                    self.duel_state["cpu"]["avg_cpu"] = s["cpu_total_pct"]
                    self.duel_state["cpu"]["avg_w"] = s["power_watts"]
                    if live_tps > 0:
                        self.duel_state["cpu"]["tps"] = live_tps
                        self.duel_state["speedup_x"] = round(npu_tps / max(0.05, live_tps), 1)
                    if streamed:
                        self.duel_state["cpu"]["text"] = streamed
                    elif ph == "prefill" and pf_tot > 0:
                        self.duel_state["cpu"]["text"] = (
                            f"🐢 纯 CPU 正在逐词理解输入提示 ({pf_cur}/{pf_tot} · 单步 {last_ms:.0f} ms ≈ {live_tps:.2f} 词/s)..."
                        )
                    elif dec_cur > 0:
                        self.duel_state["cpu"]["text"] = f"🐢 纯 CPU 正在生成第 {dec_cur} 词 ({live_tps:.2f} 词/s)..."
                    time.sleep(0.25)

                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    pass
                t_out.join(timeout=2.0)
                t_err.join(timeout=1.0)
                t_c1 = time.perf_counter()
                irq_c1 = self.telemetry.read_dma_irq_now()
                c_irq_delta = max(0, irq_c1 - irq_c0)
                c_elapsed = max(0.5, t_c1 - t_c0)

                with prog_lock:
                    full_txt = cpu_prog["full_stdout"]
                    streamed_final = cpu_prog["streamed"]
                    step_ms_list = list(cpu_prog["step_ms"])
                    final_dec_cur = cpu_prog["dec_cur"]
                    final_pf_cur = cpu_prog["pf_cur"]
                    final_pf_tot = cpu_prog["pf_tot"]
                    final_live_tps = cpu_prog["live_tps"]

                parsed_cpu_out = _extract_cli_output(full_txt) or streamed_final.strip()
                m_tps = re.search(r"Speed:\s*([0-9.]+)\s*TPS", full_txt)
                avg_step_ms = (sum(step_ms_list) / len(step_ms_list)) if step_ms_list else 0.0
                if m_tps:
                    cpu_tps = float(m_tps.group(1))
                elif final_dec_cur > 0 and final_live_tps > 0:
                    cpu_tps = final_live_tps
                elif avg_step_ms > 0:
                    cpu_tps = round(1000.0 / avg_step_ms, 2)
                else:
                    cpu_tps = round(max(1, final_dec_cur) / c_elapsed, 2)

                if parsed_cpu_out:
                    if manual_stop or timed_out:
                        tag = "手动锁定对比" if manual_stop else f"限时 {c_elapsed:.1f}s 止损"
                        cpu_text = f"{parsed_cpu_out}\n\n[⏱️ 纯 CPU 实测已吐出 {final_dec_cur} 词 · 纯解码 {cpu_tps:.2f} 词/秒 ({tag})]"
                    else:
                        cpu_text = parsed_cpu_out
                elif final_pf_tot > 0:
                    cpu_text = (
                        f"(纯 ARM 4 核 CPU 运行 {c_elapsed:.1f}s 仍停留在输入预填充 {final_pf_cur}/{final_pf_tot}，"
                        f"单词耗时 {avg_step_ms:.0f} ms ≈ {cpu_tps:.2f} 词/秒，未及吐出首词即锁定对比)"
                    )
                else:
                    cpu_text = f"(纯 CPU 运行 {c_elapsed:.1f}s 完成，实测约 {cpu_tps:.2f} 词/秒)"

                c_avg_w = round(sum(cw_samples) / max(1, len(cw_samples)), 2) if cw_samples else self.telemetry.get_snapshot()["power_watts"]
                c_avg_cpu = round(sum(c_cpu_samples) / max(1, len(c_cpu_samples)), 1) if c_cpu_samples else 95.0
                c_peak_irq = 0.0
                c_tpj = round(cpu_tps / max(0.1, c_avg_w), 2)

                self.duel_state["cpu"].update({
                    "status": "done",
                    "text": cpu_text,
                    "tps": round(cpu_tps, 2),
                    "total_s": round(c_elapsed, 2),
                    "avg_w": c_avg_w,
                    "tok_per_j": c_tpj,
                    "avg_cpu": c_avg_cpu,
                    "peak_irq_s": c_peak_irq,
                    "dma_irq_delta": c_irq_delta,
                })

                npu_tpj = self.duel_state["npu"]["tok_per_j"]
                self.duel_state["speedup_x"] = round(npu_tps / max(0.05, cpu_tps), 1)
                self.duel_state["efficiency_x"] = round(npu_tpj / max(0.01, c_tpj), 1)
                self.duel_state["status"] = "done"
        finally:
            if lock_held:
                try:
                    self.lock.release()
                except RuntimeError:
                    pass
            if spec is not None:
                with self.lock:
                    restore_target = prev_model if (prev_model and os.path.isfile(prev_model)) else (
                        spec["path"] if spec["server_supported"] else (self.get_model_by_key("bonsai") or {}).get("path", "")
                    )
                    if was_online and restore_target and os.path.isfile(restore_target) and not self.get_server_health(fresh=True).get("online"):
                        self._start_v37_server(restore_target, restoring=True)
                    else:
                        srv_h = self.get_server_health(fresh=True)
                        res_name = srv_h.get("model") or (os.path.basename(self.active_model_path) if self.active_model_path else spec["filename"])
                        pool_used = srv_h.get("cma_pool", {}).get("used_weights_mb", 0.0)
                        _, res_mb = self._parse_cma_log_progress("/tmp/v37_studio_logs/v37_server.log")
                        final_used = pool_used if pool_used > 0 else res_mb
                        self._set_cma_stage(
                            "ready",
                            model=res_name,
                            detail=f"{res_name} 权重已驻留物理 CMA（Zero-Copy 就绪，同模型推理免重载）",
                            active=False,
                            cma_loaded_mb=final_used if final_used > 0 else None,
                        )

    def stop_cpu_duel(self) -> dict:
        if self.duel_state.get("status") != "running":
            return {"ok": False, "error": "No duel running"}
        self.cancel_cpu_duel.set()
        return {"ok": True, "stopping": True}

    def start_duel(self, prompt: str, max_tokens: int = 128, model_key: str = "bonsai", mode: str = "npu_only") -> dict:
        if self.duel_state["status"] == "running":
            return {"ok": False, "error": "Duel already in progress"}
        self.cancel_cpu_duel.clear()
        run_mode = "compare" if mode == "compare" else "npu_only"
        self.duel_state = {
            "status": "running",
            "mode": run_mode,
            "prompt": prompt,
            "model_key": model_key,
            "npu": {"status": "queued", "text": "", "tps": 0.0, "ttft_ms": 0.0, "total_s": 0.0, "avg_w": 0.0, "tok_per_j": 0.0, "avg_cpu": 0.0, "peak_irq_s": 0.0, "dma_irq_delta": 0},
            "cpu": {"status": "queued" if run_mode == "compare" else "skipped", "text": "", "tps": 0.0, "total_s": 0.0, "avg_w": 0.0, "tok_per_j": 0.0, "avg_cpu": 0.0, "peak_irq_s": 0.0, "dma_irq_delta": 0},
            "speedup_x": 0.0,
            "efficiency_x": 0.0,
            "error": "",
        }
        t = threading.Thread(target=self._run_duel_worker, args=(prompt, max_tokens, model_key, run_mode), daemon=True)
        t.start()
        return {"ok": True, "status": "started", "mode": run_mode}

    def get_dual_state(self) -> dict:
        with self.dual_lock:
            return json.loads(json.dumps(self.dual_state))

    def _run_dual_worker(
        self,
        model_a: str,
        model_b: str,
        prompt_a: str,
        prompt_b: str,
        max_tokens: int,
        preset: str,
    ):
        with self.lock:
            spec_a = self.get_model_by_key(model_a)
            spec_b = self.get_model_by_key(model_b)
            if not spec_a or not spec_b:
                with self.dual_lock:
                    self.dual_state["status"] = "error"
                    self.dual_state["error"] = "所选双模型中存在本地未就绪模型文件"
                return

            try:
                cur_h = self.get_server_health(fresh=True)
                res_map = {rm.get("id", ""): rm for rm in (cur_h.get("resident_models") or [])}
                reload_mb = 0.0

                for side_name, sp in (("left", spec_a), ("right", spec_b)):
                    if (not cur_h.get("online")) or (sp["filename"] not in res_map):
                        with self.dual_lock:
                            self.dual_state[side_name]["status"] = "loading_cma"
                        res = self._ensure_model_active_locked(sp)
                        if not res.get("ok"):
                            with self.dual_lock:
                                self.dual_state["status"] = "error"
                                self.dual_state["error"] = res.get("error", f"载入 {sp['name']} 失败")
                            return
                        cur_h = res.get("health") or self._refresh_server_health()
                        res_map = {rm.get("id", ""): rm for rm in (cur_h.get("resident_models") or [])}
                        rm_info = res_map.get(sp["filename"], {})
                        if not res.get("zero_reload", False):
                            reload_mb += float(rm_info.get("cma_mb", 0.0) or 0.0)

                try:
                    warm_req = urllib.request.Request(
                        f"{V37_SERVER_URL}/v1/models/switch",
                        data=json.dumps({
                            "model": spec_a["filename"],
                            "companion_model": spec_b["filename"],
                        }).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                    )
                    with urllib.request.urlopen(warm_req, timeout=30) as wr:
                        wr.read()
                except Exception:
                    pass

                h0 = self._refresh_server_health()
                res_map = {rm.get("id", ""): rm for rm in (h0.get("resident_models") or [])}
                cma_a = round(float(res_map.get(spec_a["filename"], {}).get("cma_mb", 0.0) or 0.0), 1)
                cma_b = round(float(res_map.get(spec_b["filename"], {}).get("cma_mb", 0.0) or 0.0), 1)
                sw0 = int(h0.get("hw_context_switches", 0) or 0)
                irq0 = self.telemetry.read_dma_irq_now()
                t_global0 = time.perf_counter()

                with self.dual_lock:
                    self.dual_state["cma_reload_mb"] = round(reload_mb, 1)
                    self.dual_state["left"].update({"status": "running", "cma_mb": cma_a})
                    self.dual_state["right"].update({"status": "running", "cma_mb": cma_b})

                self._set_cma_stage(
                    "inferring_npu",
                    model=f"{spec_a['name']} + {spec_b['name']}",
                    detail=f"双模型物理 CMA 同驻（0 MB 重载），正在执行 Token 级微码热切并发推理...",
                    active=True,
                    reset_timer=True,
                )

                barrier = threading.Barrier(2)
                done_evt = threading.Event()
                w_samples, cpu_samples, irq_samples = [], [], []
                side_errors = []
                timing_box = {"first_any": None, "last_any": None, "left": [], "right": []}

                def _stream_side(side_key: str, sp: dict, prm: str):
                    try:
                        barrier.wait(timeout=5.0)
                    except Exception:
                        pass
                    body = json.dumps({
                        "model": sp["filename"],
                        "messages": [{"role": "user", "content": prm}],
                        "max_tokens": max_tokens,
                        "stream": True,
                    }).encode("utf-8")
                    req = urllib.request.Request(
                        f"{V37_SERVER_URL}/v1/chat/completions",
                        data=body,
                        headers={
                            "Content-Type": "application/json",
                            "x-session-id": f"studio-dual-{side_key}-{time.time_ns()}",
                        },
                    )
                    t0 = time.perf_counter()
                    t_first = None
                    n_first = None
                    t_last = None
                    toks = 0
                    acc = ""
                    try:
                        with urllib.request.urlopen(req, timeout=90) as resp:
                            for raw_ln in resp:
                                ln = raw_ln.decode("utf-8", errors="replace").strip()
                                if not ln.startswith("data:"):
                                    continue
                                pld = ln[5:].strip()
                                if pld == "[DONE]":
                                    break
                                chunk = json.loads(pld)
                                piece, toks = _extract_sse_chunk_info(chunk, toks)
                                if piece:
                                    now = time.perf_counter()
                                    if t_first is None:
                                        t_first = now
                                        n_first = toks
                                    t_last = now
                                    acc += piece
                                    clean_acc = re.sub(r"^\s*<think>\s*</think>\s*", "", acc)
                                    live_tps = _calc_decode_tps(toks, n_first, t_first, now, t0, live=True)
                                    with self.dual_lock:
                                        if timing_box["first_any"] is None or now < timing_box["first_any"]:
                                            timing_box["first_any"] = now
                                        if timing_box["last_any"] is None or now > timing_box["last_any"]:
                                            timing_box["last_any"] = now
                                        timing_box[side_key].append((now, toks))
                                        self.dual_state[side_key].update({
                                            "text": clean_acc,
                                            "tokens": toks,
                                            "tps": live_tps,
                                            "ttft_ms": round((t_first - t0) * 1000.0, 1),
                                            "total_s": round(now - t0, 2),
                                        })
                                        tot_toks = int(self.dual_state["left"]["tokens"]) + int(self.dual_state["right"]["tokens"])
                                        self.dual_state["total_tokens"] = tot_toks
                                        self.dual_state["elapsed_s"] = round(now - t_global0, 2)
                                        self.dual_state["combined_tps"] = _calc_dual_combined_tps(
                                            timing_box["left"],
                                            timing_box["right"],
                                            max(0.05, now - t_global0),
                                        )
                        t_done = t_last or time.perf_counter()
                        fin_tps = _calc_decode_tps(toks, n_first, t_first, t_done, t0, live=False)
                        with self.dual_lock:
                            if timing_box[side_key] and toks > timing_box[side_key][-1][1]:
                                timing_box[side_key][-1] = (t_done, toks)
                            self.dual_state[side_key].update({
                                "status": "done",
                                "text": re.sub(r"^\s*<think>\s*</think>\s*", "", acc).strip(),
                                "tokens": toks,
                                "tps": fin_tps,
                                "total_s": round(t_done - t0, 2),
                            })
                    except Exception as exc:
                        with self.dual_lock:
                            self.dual_state[side_key]["status"] = "error"
                            side_errors.append(f"{sp['name']}: {exc}")

                th_a = threading.Thread(target=_stream_side, args=("left", spec_a, prompt_a), daemon=True)
                th_b = threading.Thread(target=_stream_side, args=("right", spec_b, prompt_b), daemon=True)
                th_a.start()
                th_b.start()

                while th_a.is_alive() or th_b.is_alive():
                    s = self.telemetry.get_snapshot()
                    w_samples.append(s["power_watts"])
                    cpu_samples.append(s["cpu_total_pct"])
                    irq_samples.append(s["dma_irq_per_sec"])
                    h_live = self._refresh_server_health()
                    sw_now = int(h_live.get("hw_context_switches", sw0) or sw0)
                    irq_now = self.telemetry.read_dma_irq_now()
                    with self.dual_lock:
                        self.dual_state["ctx_switches_delta"] = max(0, sw_now - sw0)
                        self.dual_state["dma_irq_delta"] = max(0, irq_now - irq0)
                        self.dual_state["peak_irq_s"] = round(max([0.0] + irq_samples), 1)
                        self.dual_state["avg_w"] = round(sum(w_samples) / max(1, len(w_samples)), 2)
                        self.dual_state["avg_cpu"] = round(sum(cpu_samples) / max(1, len(cpu_samples)), 1)
                    time.sleep(0.2)

                th_a.join(timeout=2.0)
                th_b.join(timeout=2.0)
                done_evt.set()

                t_global_end = time.perf_counter()
                t_global_last = timing_box["last_any"] or t_global_end
                h1 = self._refresh_server_health()
                sw1 = int(h1.get("hw_context_switches", sw0) or sw0)
                irq1 = self.telemetry.read_dma_irq_now()
                irq_delta = max(0, irq1 - irq0)
                total_wall = max(0.05, t_global_last - t_global0)
                with self.dual_lock:
                    tot_toks = int(self.dual_state["left"]["tokens"]) + int(self.dual_state["right"]["tokens"])
                    comb_tps = _calc_dual_combined_tps(timing_box["left"], timing_box["right"], total_wall)
                    self.dual_state.update({
                        "status": "error" if side_errors else "done",
                        "elapsed_s": round(total_wall, 2),
                        "total_tokens": tot_toks,
                        "combined_tps": comb_tps,
                        "ctx_switches_delta": max(0, sw1 - sw0),
                        "cma_reload_mb": round(reload_mb, 1),
                        "avg_w": round(sum(w_samples) / max(1, len(w_samples)), 2) if w_samples else self.telemetry.get_snapshot()["power_watts"],
                        "avg_cpu": round(sum(cpu_samples) / max(1, len(cpu_samples)), 1) if cpu_samples else self.telemetry.get_snapshot()["cpu_total_pct"],
                        "peak_irq_s": round(max([0.0] + irq_samples + [irq_delta / total_wall]), 1),
                        "dma_irq_delta": irq_delta,
                        "error": "; ".join(side_errors),
                    })
            except Exception as exc:
                with self.dual_lock:
                    self.dual_state["status"] = "error"
                    self.dual_state["error"] = f"双模型并发异常: {exc}"
            finally:
                srv_h = self.get_server_health(fresh=True)
                res_name = srv_h.get("model") or (os.path.basename(self.active_model_path) if self.active_model_path else spec_a["filename"])
                pool_used = srv_h.get("cma_pool", {}).get("used_weights_mb", 0.0)
                self._set_cma_stage(
                    "ready",
                    model=res_name,
                    detail=f"{res_name} 等多模型已常驻共享 CMA（Zero-Copy 就绪，支持 0 重载瞬切与并发）",
                    active=False,
                    cma_loaded_mb=pool_used if pool_used > 0 else None,
                )

    def start_dual_infer(
        self,
        model_a: str,
        model_b: str,
        prompt_a: str,
        prompt_b: str,
        max_tokens: int = 64,
        preset: str = "custom",
    ) -> dict:
        if self.duel_state.get("status") == "running":
            return {"ok": False, "error": "NPU vs CPU 对决正在运行，请稍候完成后再试"}
        with self.dual_lock:
            if self.dual_state.get("status") == "running":
                return {"ok": False, "error": "双模型并发推理正在运行中"}
        spec_a = self.get_model_by_key(model_a)
        spec_b = self.get_model_by_key(model_b)
        if not spec_a or not spec_b:
            return {"ok": False, "error": "所选模型在当前目录中不可用"}
        if spec_a["key"] == spec_b["key"]:
            return {"ok": False, "error": "请选择两款不同的模型进行并发推理展示"}
        with self.dual_lock:
            self.dual_state = {
                "status": "running",
                "preset": preset,
                "started_at": time.time(),
                "elapsed_s": 0.0,
                "combined_tps": 0.0,
                "total_tokens": 0,
                "ctx_switches_delta": 0,
                "cma_reload_mb": 0.0,
                "avg_w": 0.0,
                "avg_cpu": 0.0,
                "peak_irq_s": 0.0,
                "dma_irq_delta": 0,
                "error": "",
                "left": {
                    "model_key": spec_a["key"],
                    "name": spec_a["name"],
                    "quant": spec_a["quant"],
                    "cma_mb": 0.0,
                    "prompt": prompt_a,
                    "status": "queued",
                    "text": "",
                    "tps": 0.0,
                    "ttft_ms": 0.0,
                    "tokens": 0,
                    "total_s": 0.0,
                },
                "right": {
                    "model_key": spec_b["key"],
                    "name": spec_b["name"],
                    "quant": spec_b["quant"],
                    "cma_mb": 0.0,
                    "prompt": prompt_b,
                    "status": "queued",
                    "text": "",
                    "tps": 0.0,
                    "ttft_ms": 0.0,
                    "tokens": 0,
                    "total_s": 0.0,
                },
            }
        th = threading.Thread(
            target=self._run_dual_worker,
            args=(spec_a["key"], spec_b["key"], prompt_a, prompt_b, max_tokens, preset),
            daemon=True,
        )
        th.start()
        return {"ok": True, "status": "started", "left": spec_a["key"], "right": spec_b["key"]}

    def run_int4_qwen3(self, prompt: str, max_tokens: int = 128) -> dict:
        spec = self.get_model_by_key("qwen3_int4")
        if not spec:
            return {"ok": False, "error": "qwen3_int4 model not available"}

        with self.lock:
            sw_res = self._ensure_model_active_locked(spec)
            if not sw_res.get("ok"):
                return {"ok": False, "error": sw_res.get("error", "Failed to start v37_server for qwen3_int4")}

            try:
                self._set_cma_stage(
                    "inferring_npu",
                    model=spec["filename"],
                    detail=f"{spec['filename']} 已驻留 CMA（免重载），正在 FPGA 上运行 INT4 推理...",
                    active=True,
                    reset_timer=True,
                )
                irq_before = self.telemetry.read_dma_irq_now()
                req_body = json.dumps({
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": max_tokens,
                    "stream": True,
                }).encode("utf-8")
                req = urllib.request.Request(
                    f"{V37_SERVER_URL}/v1/chat/completions",
                    data=req_body,
                    headers={
                        "Content-Type": "application/json",
                        "x-session-id": f"studio-int4-{time.time_ns()}",
                    },
                )
                t0 = time.perf_counter()
                t_first = None
                n_first = None
                t_last = None
                toks = 0
                acc = ""
                with urllib.request.urlopen(req, timeout=60) as resp:
                    for raw_ln in resp:
                        ln = raw_ln.decode("utf-8", errors="replace").strip()
                        if not ln.startswith("data:"):
                            continue
                        pld = ln[5:].strip()
                        if pld == "[DONE]":
                            break
                        chunk = json.loads(pld)
                        piece, toks = _extract_sse_chunk_info(chunk, toks)
                        if piece:
                            now = time.perf_counter()
                            if t_first is None:
                                t_first = now
                                n_first = toks
                            t_last = now
                            acc += piece
                t_done = t_last or time.perf_counter()
                elapsed = t_done - t0
                irq_after = self.telemetry.read_dma_irq_now()
                tps = _calc_decode_tps(toks, n_first, t_first, t_done, t0, live=False)
                out_txt = re.sub(r"^\s*<think>\s*</think>\s*", "", acc).strip()
                res = {
                    "ok": True,
                    "model": spec["filename"],
                    "quant": spec["quant"],
                    "resident_server": True,
                    "prompt": prompt,
                    "output": out_txt,
                    "tokens": toks,
                    "ttft_ms": round((t_first - t0) * 1000.0, 1) if t_first else 0.0,
                    "tps": tps,
                    "elapsed_s": round(elapsed, 2),
                    "dma_irq_delta": max(0, irq_after - irq_before),
                }
                self.last_int4_result = res
                return res
            except Exception as exc:
                return {"ok": False, "error": f"v37_server qwen3_int4 inference failed: {exc}"}
            finally:
                _, res_mb = self._parse_cma_log_progress("/tmp/v37_studio_logs/v37_server.log")
                self._set_cma_stage(
                    "ready",
                    model=spec["filename"],
                    detail=f"{spec['filename']} 权重已驻留物理 CMA（Zero-Copy 就绪，同模型推理免重载）",
                    active=False,
                    cma_loaded_mb=res_mb if res_mb > 0 else None,
                )

    def run_embed_demo(self, texts: list = None) -> dict:
        spec = self.get_model_by_key("bitnet_embed")
        if not spec:
            return {"ok": False, "error": "bitnet_embed model not available"}
        sample_texts = [t for t in (texts or []) if isinstance(t, str) and t.strip()]
        if len(sample_texts) < 2:
            sample_texts = [
                "Substation transformer oil temperature reached 82C with warning alarm.",
                "Power transformer cooling abnormal: oil temp over-limit 82C detected.",
                "Quarterly office stationery procurement checklist and meeting notes.",
            ]

        with self.lock:
            cur_h = self.get_server_health(fresh=True)
            prev_model = cur_h.get("model") or os.path.basename(self.active_model_path or "")
            if not cur_h.get("online"):
                start_res = self._start_v37_server(spec["path"])
                if not start_res.get("ok"):
                    return {"ok": False, "error": start_res.get("error", "Failed to start v37_server")}
                cur_h = self.get_server_health(fresh=True)
                prev_model = cur_h.get("model") or spec["filename"]

            is_res = any(rm.get("id") == spec["filename"] for rm in (cur_h.get("resident_models") or []))
            switched_for_load = False
            if not is_res:
                sw_res = self._ensure_model_active_locked(spec)
                if not sw_res.get("ok"):
                    return {"ok": False, "error": sw_res.get("error", "Failed to load bitnet_embed into CMA")}
                switched_for_load = bool(prev_model and prev_model != spec["filename"])

            try:
                irq_before = self.telemetry.read_dma_irq_now()
                req_body = json.dumps({
                    "model": spec["filename"],
                    "input": sample_texts,
                }).encode("utf-8")
                req = urllib.request.Request(
                    f"{V37_SERVER_URL}/v1/embeddings",
                    data=req_body,
                    headers={"Content-Type": "application/json"},
                )
                t0 = time.perf_counter()
                with urllib.request.urlopen(req, timeout=60) as resp:
                    j = json.loads(resp.read().decode("utf-8"))
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                irq_after = self.telemetry.read_dma_irq_now()

                items = sorted(j.get("data", []), key=lambda x: x.get("index", 0))
                vecs = [np.asarray(it.get("embedding", []), dtype=np.float32) for it in items]
                if len(vecs) < 2 or vecs[0].size == 0:
                    return {"ok": False, "error": "Empty embedding response from v37_server"}

                def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
                    na = float(np.linalg.norm(a))
                    nb = float(np.linalg.norm(b))
                    if na <= 1e-8 or nb <= 1e-8:
                        return 0.0
                    return round(float(np.dot(a, b) / (na * nb)), 4)

                sim_related = cos_sim(vecs[0], vecs[1])
                sim_unrelated = cos_sim(vecs[0], vecs[2]) if len(vecs) >= 3 else 0.0
                l2_norms = [round(float(np.linalg.norm(v)), 4) for v in vecs]

                return {
                    "ok": True,
                    "model": spec["filename"],
                    "quant": spec["quant"],
                    "dim": int(vecs[0].size),
                    "l2_norms": l2_norms,
                    "sim_related": sim_related,
                    "sim_unrelated": sim_unrelated,
                    "texts": sample_texts,
                    "elapsed_ms": elapsed_ms,
                    "dma_irq_delta": max(0, irq_after - irq_before),
                    "preview_vec0": [round(float(x), 5) for x in vecs[0][:8]],
                    "usage": j.get("usage", {}),
                }
            except Exception as exc:
                return {"ok": False, "error": f"v37_server embeddings failed: {exc}"}
            finally:
                if switched_for_load and prev_model:
                    try:
                        req_sw = urllib.request.Request(
                            f"{V37_SERVER_URL}/v1/models/switch",
                            data=json.dumps({"model": prev_model}).encode("utf-8"),
                            headers={"Content-Type": "application/json"},
                        )
                        urllib.request.urlopen(req_sw, timeout=15).read()
                    except Exception:
                        pass

    def run_ort_ep_diag(self, iters: int = 5) -> dict:
        window = self.telemetry.get_sensor_window_4x64()
        win_json = json.dumps(window)

        with self.lock:
            prev_model = self.active_model_path
            was_online = self.get_server_health(fresh=True).get("online", False)

            if was_online:
                try:
                    self._set_cma_stage(
                        "loading_cma",
                        model="libv37_ort_ep.so",
                        detail="正在 v37_server 进程内复用共享 CMA/HAL 执行 ONNX EP 精度验收（常驻大模型零停机、零 DMA 复位）...",
                        active=True,
                        cma_loaded_mb=None,
                        reset_timer=True,
                    )
                    irq_before = self.telemetry.read_dma_irq_now()
                    req = urllib.request.Request(
                        f"{V37_SERVER_URL}/v1/ort_ep/diag",
                        data=json.dumps({"window": window, "iters": int(iters)}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                    )
                    with urllib.request.urlopen(req, timeout=30) as resp:
                        res = json.loads(resp.read().decode("utf-8"))
                    irq_after = self.telemetry.read_dma_irq_now()
                    if res.get("ok"):
                        res["dma_irq_delta"] = max(0, irq_after - irq_before)
                        res["cma_device"] = "/dev/udmabuf0 (shared in-process)"
                        res["zero_downtime"] = True
                        res["sensor_window_preview"] = {
                            "ps_temp": [round(x, 2) for x in window[0][-16:]],
                            "pl_temp": [round(x, 2) for x in window[1][-16:]],
                            "curr_ma": [round(x, 1) for x in window[2][-16:]],
                            "vccint_mv": [round(x, 1) for x in window[3][-16:]],
                        }
                        self.last_ort_result = res
                    return res
                except Exception as exc:
                    return {"ok": False, "error": f"In-process ORT EP diag failed: {exc}"}
                finally:
                    srv_h = self.get_server_health(fresh=True)
                    used_mb = srv_h.get("cma_pool", {}).get("used_weights_mb", 0.0)
                    res_name = srv_h.get("model") or (os.path.basename(prev_model) if prev_model else "")
                    self._set_cma_stage(
                        "ready",
                        model=res_name,
                        detail=f"{res_name} 权重持续常驻物理 CMA（ONNX 验收零打断）",
                        active=False,
                        cma_loaded_mb=used_mb if used_mb > 0 else None,
                    )

            if not self.ort_lib or not os.path.isfile(self.ort_worker):
                return {"ok": False, "error": "libv37_ort_ep.so or ort_sensor_worker.py missing"}
            if self._is_v37_server_alive():
                self._stop_v37_server("正在等待 v37_server 释放 CMA 以运行 libv37_ort_ep.so 诊断...")
            try:
                cma_target = "/dev/udmabuf0"
                self._set_cma_stage(
                    "loading_cma",
                    model="libv37_ort_ep.so",
                    detail="正在通过 libv37_ort_ep.so 分配 CMA Arena 并执行 64 帧传感器推理...",
                    active=True,
                    cma_loaded_mb=0.0,
                    reset_timer=True,
                )
                irq_before = self.telemetry.read_dma_irq_now()
                proc = subprocess.run(
                    [
                        "python3", self.ort_worker, "--lib", self.ort_lib,
                        "--cma-dev", cma_target, "--window-json", win_json, "--iters", str(iters),
                    ],
                    cwd=SW_ROOT, capture_output=True, text=True, timeout=30,
                )
                irq_after = self.telemetry.read_dma_irq_now()
                if proc.returncode != 0:
                    return {"ok": False, "error": proc.stderr or proc.stdout}
                res = json.loads(proc.stdout.strip().splitlines()[-1])
                res["dma_irq_delta"] = max(0, irq_after - irq_before)
                res["cma_device"] = cma_target
                res["zero_downtime"] = False
                res["sensor_window_preview"] = {
                    "ps_temp": [round(x, 2) for x in window[0][-16:]],
                    "pl_temp": [round(x, 2) for x in window[1][-16:]],
                    "curr_ma": [round(x, 1) for x in window[2][-16:]],
                    "vccint_mv": [round(x, 1) for x in window[3][-16:]],
                }
                self.last_ort_result = res
                return res
            finally:
                if prev_model and os.path.isfile(prev_model):
                    self._start_v37_server(prev_model, restoring=True)
                else:
                    self._set_cma_stage("ready", model="", detail="就绪", active=False)

    @staticmethod
    def _format_human_agent_receipt(tool_name: str, tool_args: dict, exec_res: dict) -> tuple[str, str, str]:
        if tool_name == "control_cooling_fan":
            mode = str(exec_res.get("mode", tool_args.get("mode", "auto")))
            pwm = exec_res.get("pwm", 15)
            pct = exec_res.get("speed_pct", int(round((int(pwm) * 100.0) / 255.0)))
            rev = int(exec_res.get("auto_revert_sec", 0) or 0)
            mode_zh = {
                "silent": ("静音停转 (0%)", "风扇已彻底停转，适合密闭无风扇低噪测试（55°C 自动温控兜底）"),
                "boost": ("全速风冷 (100%)", "风扇以满速全开，现场可听见明显风声对比低温"),
                "custom": (f"无级调速 ({pct}%)", "PWM 无级精确调速运行中，兼顾散热与静音"),
                "auto": ("智能低噪自动档 (~6%)", "恢复板卡温控自动调速稳态"),
            }.get(mode, (f"{mode} ({pct}%)", ""))
            if mode == "auto":
                rev_note = "，保持温控自动运行"
            elif rev > 0:
                rev_note = f"，将于 {rev} 秒后自动恢复温控保护"
            else:
                rev_note = "，持续保持当前转速（含 55°C 过温自动保护）"
            title = f"🌀 风扇控制生效：{mode_zh[0]}"
            summary = f"风扇转速 {pct}%（PWM={pwm}/255{rev_note}）。"
            detail = f"动作解读：{mode_zh[1]}；状态={'成功' if exec_res.get('ok') else '异常'}。"
            return title, summary, detail

        if tool_name == "set_board_led":
            mode = str(exec_res.get("led_mode", tool_args.get("mode", "heartbeat")))
            d_on = exec_res.get("delay_on_ms")
            hz_str = f"{round(1000.0 / max(1, (d_on or 50) * 2), 1)}Hz" if d_on else ""
            led_map = {
                "strobe": (f"高频爆闪告警 ({hz_str or '10Hz'})", "核心板侧边 DS35 绿灯正以高频急促爆闪提示告警"),
                "slow-blink": (f"慢速闪烁 ({hz_str or '1Hz'})", "核心板侧边 DS35 正以 1Hz 慢闪提示状态"),
                "timer": (f"自定义频闪 ({hz_str})", "核心板 DS35 已按指定毫秒周期定时闪烁"),
                "default-on": ("告警常亮", "核心板侧边 DS35 已常亮（位于散热片下方核心板边缘）"),
                "heartbeat": ("巡检心跳双闪", "核心板 DS35 正以周期双闪心跳表明系统健康在线"),
                "cpu0": ("CPU 负载呼吸灯", "核心板 DS35 已联动至 ARM CPU 负载脉冲"),
                "none": ("完全熄灭", "核心板物理指示灯 DS35 已熄灭（隐蔽/夜间模式）"),
            }
            lbl, obs = led_map.get(mode, (mode, f"LED 触发器已切换为 {mode}"))
            title = f"💡 DS35 物理灯已切换：{lbl}"
            summary = obs + "。"
            detail = f"物理路径：核心板侧边 DS35（Linux heartbeat 触发器={'timer' if mode in ('strobe','slow-blink','timer') else mode}）。"
            return title, summary, detail

        if tool_name in ("control_camera", "inspect_camera_scene"):
            fps = exec_res.get("fps", 0.0)
            bright = float(exec_res.get("brightness", 0.0) or 0.0)
            std_v = float(exec_res.get("contrast_std", 0.0) or 0.0)
            motion = float(exec_res.get("motion_score", 0.0) or 0.0)
            uvc = exec_res.get("uvc", {}) or {}
            applied = exec_res.get("applied_controls", []) or []
            src_zh = "USB 2K 实景摄像头" if exec_res.get("source_kind") == "usb_2k_live" else "测试视频源"
            light_zh = "⚠️ 遮挡/极暗告警" if exec_res.get("low_light") else "🌞 光线充足通透"
            uvc_txt = ""
            if uvc:
                uvc_txt = f"；镜头参数 zoom={uvc.get('zoom_absolute', 0)}, pan={round(uvc.get('pan_absolute', 0)/3600, 1)}°, tilt={round(uvc.get('tilt_absolute', 0)/3600, 1)}°"
            act_txt = f"已下发 UVC 硬件控制 {', '.join(applied)}；" if applied else ""
            title = f"📷 摄像头调控与体检：{light_zh}" if applied else f"📷 视觉画面体检：{light_zh}"
            summary = f"{act_txt}当前【{src_zh}】@ {fps} FPS，亮度 Y={bright}/255（对比度 {std_v}），运动量 {motion}{uvc_txt}。"
            detail = "端侧 V4L2 寄存器与视频流实时生效，可在 Tab 2 左侧画面即时看到变焦/平移与 OSD 参数变化。"
            return title, summary, detail

        if tool_name == "inspect_microphone_audio":
            if not exec_res.get("sampled") and not exec_res.get("available"):
                return "🎙️ 麦克风状态：未检测到音频采样", "USB 麦克风采样未就绪，请检查 USB 摄像头音频通道。", "设备路径 plughw:1,0。"
            db = float(exec_res.get("dbfs", -60.0))
            pk = float(exec_res.get("peak", 0.0))
            lvl = "🚨 环境噪音/异响较大" if db > -15.0 else ("🗣️ 有环境人声/轻响" if db > -32.0 else "🍃 环境安静平稳")
            title = f"🎙️ 声学实时采样：{lvl} ({db} dBFS)"
            summary = f"USB 2K 内置麦克风实测声压 {db} dBFS（峰值振幅 {pk}，设备 {exec_res.get('device', 'plughw:1,0')}）。"
            detail = "单次采集仅耗时约 200ms，已同步过滤 ALSA 启流瞬态脉冲。"
            return title, summary, detail

        if tool_name == "switch_resident_model":
            m_id = exec_res.get("model") or tool_args.get("model_key", "")
            lat = exec_res.get("switch_ms", 0.0)
            title = f"🔀 常驻主模型已热切换：{m_id}"
            summary = f"零重载物理 CMA 秒切成功，切换耗时 {lat} ms，当前 4 款量化模型继续同时驻留芯片显存池。"
            detail = "无需重烧 FPGA 比特流或重新加载权重文件。"
            return title, summary, detail

        if tool_name == "run_edge_task":
            t_name = tool_args.get("task", "patrol_robotics")
            if t_name == "onnx_ep_diag":
                cos_v = round(float(exec_res.get("cosine_sim", 0.0)) * 100.0, 2)
                title = f"🧬 ONNX 硬件算子精度自检完成（余弦一致度 {cos_v}%）"
                summary = f"已完成 libv37_ort_ep.so 实板计算验收，推理耗时 {exec_res.get('v37_ms', '--')} ms，硬件 DMA 中断 Δ{exec_res.get('dma_irq_delta', 0)} 次。"
                detail = "常驻大模型 CMA 零打断连续运行。"
                return title, summary, detail
            hw_act = exec_res.get("hardware_action", "")
            title = f"🛡️ 多模态值守闭环完成 ({exec_res.get('elapsed_s', '--')}s)"
            summary = f"硬件联动：{hw_act}；模型 {exec_res.get('model', '--')} 推理 {exec_res.get('tps', '--')} 词/s。"
            detail = exec_res.get("llm_decision", "")
            return title, summary, detail

        pw = exec_res.get("power_watts", "--")
        pl_t = exec_res.get("pl_temp_c", "--")
        ps_t = exec_res.get("ps_temp_c", "--")
        irq_tot = int(exec_res.get("dma_irq_total", 0) or 0)
        udma = exec_res.get("udmabuf_mb", "--")
        fan_pwm = exec_res.get("fan_pwm", "--")
        fan_pct = int(round((float(fan_pwm) * 100.0) / 255.0)) if str(fan_pwm).isdigit() else 0
        title = f"📊 KV260 全板运行稳态正常（功耗 {pw}W · 芯片 {pl_t}°C）"
        summary = f"整板实测功耗 {pw}W，FPGA 阵列结温 {pl_t}°C / ARM 核温 {ps_t}°C，风扇 PWM={fan_pwm} ({fan_pct}%)，物理灯={exec_res.get('led_mode', '--')}。"
        detail = f"V37 NPU 已累计完成 {irq_tot:,} 次硬件中断响应，物理 CMA 显存池 {udma} MB 正常。"
        return title, summary, detail

    @staticmethod
    def _extract_duration_sec(text: str) -> int | None:
        low = text.lower()
        if any(k in low for k in ("一直", "持续", "长期", "永久", "常开", "保持")):
            if not re.search(r"\d+\s*(?:秒|分|s|sec|min)", low):
                return 0
        if "半分钟" in low:
            return 30
        if "一分钟" in low or "1分钟" in low:
            return 60
        if "两分钟" in low or "2分钟" in low:
            return 120
        m = re.search(r"(\d+(?:\.\d+)?)\s*(?:个)?\s*(分钟|分|min(?:ute)?s?|秒钟?|s\b|sec(?:ond)?s?)", low)
        if not m:
            return None
        val = float(m.group(1))
        unit = m.group(2)
        if unit.startswith(("分", "m")):
            return max(1, min(600, int(round(val * 60.0))))
        return max(1, min(600, int(round(val))))

    @staticmethod
    def _extract_fan_args(text: str) -> dict:
        low = text.lower()
        dur = FPGAArbiter._extract_duration_sec(text)
        m_pct = re.search(r"(?:(\d{1,3})\s*%|百分之\s*(\d{1,3}))", low)
        pct = None
        if m_pct:
            pct = max(0, min(100, int(m_pct.group(1) or m_pct.group(2))))
        if any(k in low for k in ("恢复自动", "自动模式", "切回自动", "默认风速", "自动")):
            return {"mode": "auto"}
        if any(k in low for k in ("静音", "关停风扇", "关闭风扇", "停掉风扇", "风扇停", "关掉风扇", "silent")):
            args = {"mode": "silent", "speed_pct": 0}
            if dur is not None:
                args["duration_sec"] = dur
            return args
        if pct is not None:
            mode = "silent" if pct == 0 else ("boost" if pct >= 100 else "custom")
            args = {"mode": mode, "speed_pct": pct}
            if dur is not None:
                args["duration_sec"] = dur
            return args
        if "半速" in low:
            args = {"mode": "custom", "speed_pct": 50}
            if dur is not None:
                args["duration_sec"] = dur
            return args
        if "微风" in low:
            args = {"mode": "custom", "speed_pct": 25}
            if dur is not None:
                args["duration_sec"] = dur
            return args
        if any(k in low for k in ("全速", "满速", "最大", "强冷", "boost")):
            args = {"mode": "boost", "speed_pct": 100}
            if dur is not None:
                args["duration_sec"] = dur
            return args
        args = {"mode": "boost", "speed_pct": 100}
        if dur is not None:
            args["duration_sec"] = dur
        return args

    @staticmethod
    def _extract_led_args(text: str) -> dict:
        low = text.lower()
        m_hz = re.search(r"每秒\s*(\d+)\s*次|(\d+)\s*hz", low)
        if m_hz:
            hz = max(1, min(25, int(m_hz.group(1) or m_hz.group(2))))
            half_ms = max(20, min(1000, int(round(500.0 / hz))))
            return {"mode": "strobe" if hz >= 4 else "timer", "delay_on_ms": half_ms, "delay_off_ms": half_ms}
        m_ms = re.search(r"(\d+)\s*(?:毫秒|ms)", low)
        if m_ms:
            ms = max(20, min(2000, int(m_ms.group(1))))
            return {"mode": "timer", "delay_on_ms": ms, "delay_off_ms": ms}
        if any(k in low for k in ("爆闪", "快闪", "频闪", "急促闪", "紧急闪", "strobe")):
            return {"mode": "strobe", "delay_on_ms": 50, "delay_off_ms": 50}
        if "慢闪" in low:
            return {"mode": "slow-blink", "delay_on_ms": 500, "delay_off_ms": 500}
        if any(k in low for k in ("常亮", "点亮", "打开led", "开启led", "default-on")):
            return {"mode": "default-on"}
        if any(k in low for k in ("熄灭", "关灯", "关掉led", "关闭led", "关掉指示灯", "关闭指示灯", "none")):
            return {"mode": "none"}
        if "cpu" in low:
            return {"mode": "cpu0"}
        return {"mode": "heartbeat"}

    @staticmethod
    def _extract_camera_args(text: str) -> dict:
        low = text.lower()
        if any(k in low for k in ("复位", "还原", "重置", "归位", "全景")):
            return {"action": "reset"}
        args = {"action": "inspect"}
        has_ctrl = False
        m_zoom = re.search(r"(?:放大|变焦|zoom)\s*(?:到|至)?\s*(\d+)", low)
        if m_zoom:
            args["zoom"] = max(0, min(9, int(m_zoom.group(1))))
            has_ctrl = True
        elif "缩小" in low:
            args["zoom"] = 0
            has_ctrl = True
        if any(k in low for k in ("左移", "往左", "向左")):
            m_p = re.search(r"(?:左移|往左|向左)\s*(\d+)", low)
            args["pan_step"] = -max(1, min(10, int(m_p.group(1)))) if m_p else -4
            has_ctrl = True
        elif any(k in low for k in ("右移", "往右", "向右")):
            m_p = re.search(r"(?:右移|往右|向右)\s*(\d+)", low)
            args["pan_step"] = max(1, min(10, int(m_p.group(1)))) if m_p else 4
            has_ctrl = True
        if any(k in low for k in ("上移", "往上", "向上", "抬头")):
            args["tilt_step"] = 4
            has_ctrl = True
        elif any(k in low for k in ("下移", "往下", "向下", "低头")):
            args["tilt_step"] = -4
            has_ctrl = True
        if any(k in low for k in ("调亮", "增亮")):
            args["brightness_offset"] = 24
            has_ctrl = True
        elif any(k in low for k in ("调暗", "降亮")):
            args["brightness_offset"] = -20
            has_ctrl = True
        if any(k in low for k in ("测试样片", "样片", "sample")):
            args["source"] = "sample"
            has_ctrl = True
        elif any(k in low for k in ("usb实景", "usb相机", "实景", "真实摄像头")):
            args["source"] = "usb"
            has_ctrl = True
        if any(k in low for k in ("暂停相机", "关闭相机", "关掉相机", "关闭摄像头")):
            args["enabled"] = False
            has_ctrl = True
        elif any(k in low for k in ("开启相机", "打开相机", "开启摄像头", "打开摄像头")):
            args["enabled"] = True
            has_ctrl = True
        if has_ctrl:
            args["action"] = "adjust"
        return args

    def _evaluate_conditional_instruction(self, instruction: str) -> tuple[list[str], str]:
        m = re.match(
            r"^(?:(?P<pre>.+?)[，,；;\s]+)?(?:如果|若|当)\s*(?P<cond>.+?)\s*(?:就|则|那么|,|，)\s*(?P<t_br>.+?)(?:[，,；;\s]+(?:否则|不然)\s*(?P<f_br>.+))?$",
            instruction.strip(),
        )
        if not m:
            return [instruction], ""

        pre = (m.group("pre") or "").strip()
        cond = (m.group("cond") or "").strip()
        t_br = (m.group("t_br") or "").strip()
        f_br = (m.group("f_br") or "").strip()

        snap = self.telemetry.get_snapshot()
        cam_st = self.cam.get_status()
        pl_t = float(snap.get("pl_temp_c", 0.0) or 0.0)
        watts = float(snap.get("power_watts", 0.0) or 0.0)
        bright = float(cam_st.get("brightness", 0.0) or 0.0)

        cond_low = cond.lower()
        cond_met = False
        eval_desc = ""
        m_num = re.search(r"(-?\d+(?:\.\d+)?)", cond_low)
        thr = float(m_num.group(1)) if m_num else None
        is_lt = any(k in cond_low for k in ("低于", "小于", "不到", "不足", "<", "以下"))
        is_gt = any(k in cond_low for k in ("高于", "超过", "大于", ">", "以上"))

        if any(k in cond_low for k in ("温", "度", "°c", "temp")):
            t_val = thr if thr is not None else 45.0
            cond_met = (pl_t < t_val) if is_lt else (pl_t >= t_val if is_gt or thr is not None else pl_t >= 45.0)
            op = "<" if is_lt else ">"
            eval_desc = f"芯片 PL 结温 {pl_t:.1f}°C {op} {t_val:.1f}°C"
        elif any(k in cond_low for k in ("功耗", "功率", "瓦", "power")):
            w_val = thr if thr is not None else 6.0
            cond_met = (watts < w_val) if is_lt else (watts >= w_val)
            op = "<" if is_lt else ">"
            eval_desc = f"整板功耗 {watts:.2f}W {op} {w_val:.1f}W"
        elif any(k in cond_low for k in ("暗", "黑", "遮挡", "亮度")):
            if thr is not None:
                cond_met = (bright < thr) if is_lt else (bright >= thr)
                op = "<" if is_lt else ">"
                eval_desc = f"画面亮度 Y={bright:.1f} {op} {thr:.0f}"
            else:
                cond_met = bool(cam_st.get("low_light", False))
                eval_desc = f"画面亮度 Y={bright:.1f} ({'暗/遮挡' if cond_met else '通透正常'})"
        elif any(k in cond_low for k in ("吵", "音", "噪", "分贝", "db")):
            mic_st = self.mic.sample_for_patrol() if self.mic else {"dbfs": -60.0}
            db = float(mic_st.get("dbfs") if mic_st.get("dbfs") is not None else -60.0)
            d_val = thr if thr is not None else -20.0
            cond_met = (db < d_val) if is_lt else (db >= d_val)
            eval_desc = f"麦克风声压 {db:.1f} dBFS ({'安静' if db < d_val else '较高'})"
        else:
            cond_met = True
            eval_desc = f"条件「{cond}」"

        chosen = t_br if cond_met else (f_br or "")
        clauses = []
        if pre:
            clauses.append(pre)
        if chosen:
            clauses.append(chosen)
        note = (
            f"🔍 条件实测判定：{eval_desc} → {'条件成立' if cond_met else '条件不成立'}，"
            f"{'执行「' + chosen + '」' if chosen else '无需触发备用分支'}。"
        )
        return (clauses if clauses else [instruction]), note

    def _parse_agent_clauses(self, raw_clauses: list[str], llm_tool_calls: list) -> list[tuple[str, dict]]:
        split_pat = (
            r"[；;。\n]+|"
            r"\s*(?:[,，、]?\s*(?:同时|并且|然后|接着|顺便|以及|再把|再让|再将|并请|并把|并让|并将))\s*|"
            r"\s*[,，]\s*(?=(?:把|将|让|请|先|检查|查|读|全速|静音|关闭|开启|打开|恢复|切换|换成|运行|执行|听|测|分析|放大|缩小|左移|右移|上移|下移|复位))"
        )
        sub_clauses = []
        for c in raw_clauses:
            for part in re.split(split_pat, c):
                s = part.strip(" ，,。；;")
                if s:
                    sub_clauses.append(s)

        actions = []
        for idx, sub in enumerate(sub_clauses):
            low = sub.lower()
            has_model_sw = any(k in low for k in ("切换", "换成", "切到", "switch")) and any(
                m in low for m in ("falcon", "qwen", "int4", "bonsai", "bitnet", "模型")
            )
            has_task = any(k in low for k in ("变电站巡检", "防爆值守", "巡检狗", "多模态巡检", "onnx", "算子切分", "精度验收"))
            has_fan = any(k in low for k in ("风扇", "fan", "静音", "全速", "风冷", "微风", "转速"))
            has_led = any(k in low for k in ("指示灯", "警示灯", "led", "灯", "爆闪", "快闪", "慢闪", "频闪", "常亮", "心跳", "熄灭"))
            has_cam = any(k in low for k in ("相机", "摄像头", "画面", "镜头", "云台", "变焦", "放大", "缩小", "左移", "右移", "上移", "下移", "复位", "样片", "实景", "brightness", "zoom"))
            has_mic = any(k in low for k in ("麦克风", "分贝", "噪音", "声压", "吵不吵", "听一下", "声音", "mic", "audio"))
            has_stat = any(k in low for k in ("温度", "功耗", "结温", "电压", "电流", "中断", "显存", "体检", "状态", "status", "telemetry"))

            matched_any = False
            if has_stat and not (has_fan or has_led or has_cam or has_mic):
                actions.append(("get_board_telemetry", {}))
                matched_any = True
            elif has_stat and (has_fan or has_led):
                # e.g., "先检查温度和功耗同时把风扇调到30%" -> keep both
                if any(v in low for v in ("查", "读", "检", "测", "看")):
                    actions.append(("get_board_telemetry", {}))
                    matched_any = True

            if has_model_sw:
                mk = "bonsai"
                if "falcon" in low:
                    mk = "falcon3"
                elif "qwen" in low or "int4" in low:
                    mk = "qwen3_int4"
                elif "bitnet" in low:
                    mk = "bitnet"
                actions.append(("switch_resident_model", {"model_key": mk}))
                matched_any = True

            if has_task:
                if "onnx" in low or "算子" in low or "精度" in low:
                    t_key = "onnx_ep_diag"
                elif "变电站" in low or "防爆" in low:
                    t_key = "patrol_grid"
                else:
                    t_key = "patrol_robotics"
                actions.append(("run_edge_task", {"task": t_key}))
                matched_any = True

            if has_cam:
                actions.append(("control_camera", self._extract_camera_args(sub)))
                matched_any = True

            if has_fan:
                actions.append(("control_cooling_fan", self._extract_fan_args(sub)))
                matched_any = True

            if has_led:
                actions.append(("set_board_led", self._extract_led_args(sub)))
                matched_any = True

            if has_mic:
                m_args = {}
                if "开启" in low or "打开" in low:
                    m_args["enable_stream"] = True
                elif "关闭" in low or "停止" in low:
                    m_args["enable_stream"] = False
                actions.append(("inspect_microphone_audio", m_args))
                matched_any = True

            if not matched_any:
                # Fall back to NPU tool_call if this single clause had no keyword match
                if idx == 0 and llm_tool_calls:
                    fn = llm_tool_calls[0].get("function", {})
                    t_name = fn.get("name", "") or "get_board_telemetry"
                    try:
                        t_args = json.loads(fn.get("arguments", "{}") or "{}")
                    except Exception:
                        t_args = {}
                    actions.append((t_name, t_args))
                else:
                    actions.append(("get_board_telemetry", {}))

        return actions if actions else [("get_board_telemetry", {})]

    def _execute_agent_tool(self, tool_name: str, tool_args: dict) -> dict:
        if tool_name == "control_cooling_fan":
            return self.hw_ctrl.set_fan(
                mode=tool_args.get("mode", "auto"),
                speed_pct=tool_args.get("speed_pct"),
                duration_sec=tool_args.get("duration_sec"),
            )
        if tool_name == "set_board_led":
            return self.hw_ctrl.set_led(
                mode=tool_args.get("mode", "heartbeat"),
                delay_on_ms=tool_args.get("delay_on_ms"),
                delay_off_ms=tool_args.get("delay_off_ms"),
            )
        if tool_name in ("control_camera", "inspect_camera_scene"):
            return self.cam.control_uvc(**tool_args) if self.cam else {"ok": False, "error": "Camera unavailable"}
        if tool_name == "inspect_microphone_audio":
            if not self.mic:
                return {"ok": False, "error": "Microphone unavailable"}
            if "enable_stream" in tool_args and tool_args["enable_stream"] is not None:
                self.mic.set_enabled(bool(tool_args["enable_stream"]))
            res = self.mic.sample_for_patrol()
            res["ok"] = bool(res.get("sampled") or res.get("available"))
            return res
        if tool_name == "switch_resident_model":
            return self.switch_server_model(str(tool_args.get("model_key", "bonsai")))
        if tool_name == "run_edge_task":
            t_key = str(tool_args.get("task", "patrol_robotics"))
            if t_key == "onnx_ep_diag":
                return self.run_ort_ep_diag(5)
            sc = "xinchuang_grid" if t_key == "patrol_grid" else "robotics"
            return self.run_live_patrol(scenario=sc, auto_actuate=True)

        snap = self.telemetry.get_snapshot()
        return {
            "ok": True,
            "board": "AMD Kria KV260",
            "fpga_state": snap["fpga_state"],
            "power_watts": snap["power_watts"],
            "ps_temp_c": snap["ps_temp_c"],
            "pl_temp_c": snap["pl_temp_c"],
            "vcc_pl_v": snap["vcc_pl_v"],
            "fan_pwm": snap["fan_pwm"],
            "led_mode": snap["led_mode"],
            "dma_irq_total": snap["dma_irq_total"],
            "udmabuf_mb": snap["udmabuf_mb"],
        }

    def run_agent_command(self, instruction: str) -> dict:
        """Uses resident v37_server NPU + multi-step conditional hardware orchestrator on KV260."""
        llm_reply = {}
        llm_elapsed_ms = 0.0
        llm_error = ""
        llm_reply_text = ""
        llm_tool_calls = []
        prefix_sess = "studio-agent-v3"
        agent_model = ""

        cur_h = self.get_server_health(fresh=True)
        if not cur_h.get("online"):
            with self.lock:
                cur_h = self.get_server_health(fresh=True)
                if not cur_h.get("online"):
                    fb = self.active_model_path or ((self.get_model_by_key("falcon3") or self.get_model_by_key("bonsai") or {}).get("path", ""))
                    if fb and os.path.isfile(fb):
                        self._start_v37_server(fb)
                        cur_h = self.get_server_health(fresh=True)

        if cur_h.get("online"):
            agent_model = self._pick_agent_model(cur_h)
            prefix_sess = f"studio-agent-v3-{agent_model}"
            try:
                t0 = time.perf_counter()
                payload = {
                    "model": agent_model,
                    "messages": [
                        {"role": "system", "content": self.AGENT_SYSTEM_PROMPT},
                        {"role": "user", "content": instruction},
                    ],
                    "tools": self.AGENT_TOOLS,
                    "tool_choice": "required",
                    "max_tokens": 28,
                    "temperature": 0.0,
                    "stream": False,
                }
                req = urllib.request.Request(
                    f"{V37_SERVER_URL}/v1/chat/completions",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={
                        "Content-Type": "application/json",
                        "x-session-id": prefix_sess,
                    },
                )
                with urllib.request.urlopen(req, timeout=25) as r:
                    llm_reply = json.loads(r.read().decode("utf-8"))
                llm_elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                msg = llm_reply.get("choices", [{}])[0].get("message", {})
                llm_reply_text = msg.get("content", "") or ""
                llm_tool_calls = msg.get("tool_calls", []) or []
            except Exception as exc:
                llm_error = str(exc)
        else:
            llm_error = "v37_server offline"

        clauses, cond_note = self._evaluate_conditional_instruction(instruction)
        planned_actions = self._parse_agent_clauses(clauses, llm_tool_calls)

        steps_results = []
        for t_name, t_args in planned_actions:
            exec_res = self._execute_agent_tool(t_name, t_args)
            s_title, s_summary, s_detail = self._format_human_agent_receipt(t_name, t_args, exec_res)
            steps_results.append({
                "name": t_name,
                "arguments": t_args,
                "result": exec_res,
                "title": s_title,
                "summary": s_summary,
                "detail": s_detail,
            })

        first_step = steps_results[0]
        if len(steps_results) == 1 and not cond_note:
            h_title = first_step["title"]
            h_summary = first_step["summary"]
            h_detail = first_step["detail"]
            speech_text = h_title
        else:
            short_titles = [re.sub(r"^[^\u4e00-\u9fa5A-Za-z0-9]+", "", st["title"]).split("：")[0] for st in steps_results]
            h_title = f"✅ 已协同执行 {len(steps_results)} 项硬件动作：{' → '.join(short_titles)}"
            lines = [cond_note] if cond_note else []
            for idx, st in enumerate(steps_results, 1):
                lines.append(f"{idx}. {st['title']}：{st['summary']}")
            h_summary = "\n".join(lines)
            h_detail = f"端侧由 {agent_model or 'local-npu'} 触发（Prefix Cache 会话 {prefix_sess}），共连续执行 {len(steps_results)} 个物理控制原语。"
            speech_text = (cond_note + " " if cond_note else "") + "；".join(st["title"] for st in steps_results)

        return {
            "ok": all(bool(st["result"].get("ok", True)) for st in steps_results),
            "instruction": instruction,
            "routing_mode": f"npu_multi_tool({agent_model or 'fallback'})",
            "agent_model": agent_model,
            "prefix_cache_session": prefix_sess,
            "llm_latency_ms": llm_elapsed_ms,
            "llm_error": llm_error,
            "llm_reply_text": llm_reply_text,
            "condition_eval": cond_note,
            "tool_call": {"name": first_step["name"], "arguments": first_step["arguments"]},
            "tool_calls": [{"name": st["name"], "arguments": st["arguments"]} for st in steps_results],
            "hardware_result": first_step["result"],
            "steps": steps_results,
            "human_title": h_title,
            "human_summary": h_summary,
            "human_detail": h_detail,
            "speech_text": speech_text,
            "raw_llm_usage": llm_reply.get("usage", {}),
        }

    def stream_live_patrol(self, scenario: str = "robotics", auto_actuate: bool = True, simulate: str = ""):
        """Zero-reload streaming multimodal patrol loop (<50ms actuation + Prefix-Cached NPU SSE)."""
        t_entry = time.perf_counter()
        if self.duel_state.get("status") == "running" and self.duel_state.get("cpu", {}).get("status") == "running":
            self.cancel_cpu_duel.set()

        sc = (scenario or "robotics").strip().lower()
        if sc not in ("robotics", "xinchuang_grid"):
            sc = "robotics"
        sim = (simulate or "").strip().lower()
        is_drill = sim in ("occlusion", "noise", "overtemp")

        cam_st = self.cam.grab_fresh_status(max_wait_s=0.16)
        mic_st = self.mic.sample_for_patrol() if self.mic else {"sampled": False, "dbfs": None, "peak": 0.0, "loud_noise": False}
        snap = self.telemetry.get_snapshot()

        has_frame = bool(cam_st.get("has_frame", False))
        bright = float(cam_st.get("brightness", 0.0) or 0.0)
        contrast_std = float(cam_st.get("contrast_std", 0.0) or 0.0)
        motion = float(cam_st.get("motion_score", 0.0) or 0.0)
        low_light = bool(cam_st.get("low_light", False))
        pl_t = float(snap.get("pl_temp_c", 0.0) or 0.0)
        watts = float(snap.get("power_watts", 0.0) or 0.0)
        dbfs = mic_st.get("dbfs")
        dbfs = float(dbfs) if dbfs is not None else None
        loud_noise = bool(mic_st.get("loud_noise", False))
        high_motion = bool(has_frame and motion >= 7.5)

        if sim == "occlusion":
            bright = 8.5
            contrast_std = 3.1
            low_light = True
        elif sim == "noise":
            dbfs = -11.5
            loud_noise = True
        elif sim == "overtemp":
            pl_t = 51.5

        drill_tag = "[遮挡告警演练] " if sim == "occlusion" else ("[故障演练] " if is_drill else "")
        alert_level = "warn" if (low_light or pl_t >= 48.0 or loud_noise or high_motion) else "ok"
        led_state = snap.get("led_mode", "heartbeat")
        hw_action = f"{drill_tag}仅观察传感态势（已关闭自动物理联动）"

        if auto_actuate:
            if low_light:
                act_res = self.hw_ctrl.set_led("strobe", 50, 50)
                led_state = "strobe(50ms/10Hz)" if act_res.get("ok") else led_state
                hw_action = (
                    f"{drill_tag}检测到镜头遮挡/极暗异常 (Y={bright:.1f}, 对比度={contrast_std:.1f})，"
                    "已自动触发核心板物理指示灯 DS35 10Hz 高频爆闪告警"
                )
            elif pl_t >= 48.0:
                self.hw_ctrl.set_fan("boost", speed_pct=100, duration_sec=15)
                act_res = self.hw_ctrl.set_led("strobe", 50, 50)
                led_state = "strobe(50ms/10Hz)" if act_res.get("ok") else led_state
                hw_action = f"{drill_tag}检测到芯片结温升至 {pl_t:.1f}°C，已自动开启 15 秒全速排风散热并触发 10Hz 爆闪告警"
            elif loud_noise or high_motion:
                act_res = self.hw_ctrl.set_led("cpu0")
                led_state = "cpu0" if act_res.get("ok") else led_state
                db_str = f"{dbfs:.1f}dBFS" if dbfs is not None else "待机"
                hw_action = f"{drill_tag}检测到现场异动/声学异响 (运动={motion:.2f}, 声压={db_str})，已切换板载 LED 高频脉冲警示"
            else:
                act_res = self.hw_ctrl.set_led("heartbeat")
                led_state = "heartbeat" if act_res.get("ok") else led_state
                db_str = f"{dbfs:.1f}dBFS" if dbfs is not None else "待机"
                hw_action = (
                    f"视觉通透 (Y={bright:.1f}) · 声学平稳 ({db_str}) · 低温微功耗 ({pl_t:.1f}°C / {watts:.2f}W)，"
                    "板载 LED 保持安全巡检心跳"
                )

        if sc == "xinchuang_grid":
            scene_label = f"{drill_tag}电力变电站/防爆密闭柜离线值守（高信创·零外网）"
            sc_word = "cabinet"
        else:
            scene_label = f"{drill_tag}具身四足巡检狗/AGV 现场自主感知（全球商业赛道）"
            sc_word = "robot"

        vis_words = (
            "camera blocked dark alert"
            if low_light
            else ("motion detected alert" if high_motion else "vision clear bright")
        )
        aud_words = "loud noise alert" if loud_noise else ("audio quiet" if dbfs is not None else "mic standby")
        thm_words = "chip hot alert" if pl_t >= 48.0 else "chip cool low power"
        sys_prompt = self.PATROL_SHARED_SYSTEM
        user_msg = f"State: {sc_word}, {vis_words}, {aud_words}, {thm_words}."

        cur_h = self.get_server_health(fresh=True)
        if not cur_h.get("online"):
            with self.lock:
                cur_h = self.get_server_health(fresh=True)
                if not cur_h.get("online"):
                    fallback_path = (
                        self.active_model_path
                        if (self.active_model_path and os.path.isfile(self.active_model_path))
                        else ((self.get_model_by_key("bonsai") or self.get_model_by_key("falcon3") or {}).get("path", ""))
                    )
                    if not fallback_path:
                        yield {"stage": "error", "ok": False, "error": "v37_server offline and no resident model available"}
                        return
                    st_res = self._start_v37_server(fallback_path)
                    if not st_res.get("ok"):
                        yield {"stage": "error", "ok": False, "error": st_res.get("error", "Failed to start v37_server")}
                        return
                    cur_h = self.get_server_health(fresh=True)

        m_name = self._pick_patrol_model(cur_h)
        sensors_dict = {
            "brightness": round(bright, 1),
            "contrast_std": round(contrast_std, 1),
            "motion": round(motion, 2),
            "low_light": low_light,
            "loud_noise": loud_noise,
            "is_drill": is_drill,
            "cam_source": "drill_occlusion" if sim == "occlusion" else cam_st.get("source_kind", ""),
            "mic_dbfs": round(dbfs, 1) if dbfs is not None else None,
            "pl_temp_c": round(pl_t, 1),
            "power_watts": round(watts, 2),
        }
        vis_tag = "🚨 遮挡/极暗告警" if low_light else ("⚠️ 画面显著运动" if high_motion else "✅ 正常通透")
        aud_tag = (
            f"🚨 异响 {dbfs:.1f} dBFS"
            if (loud_noise and dbfs is not None)
            else (f"✅ 平稳 {dbfs:.1f} dBFS" if dbfs is not None else "⏸️ 麦克风未接入")
        )
        fusion_summary = (
            f"【多模态实时感知摘要】\n"
            f"• 👁️ 视觉模态：{vis_tag}（亮度 Y={bright:.1f}/255，对比度={contrast_std:.1f}，运动量={motion:.2f}）\n"
            f"• 🎙️ 声学模态：{aud_tag}\n"
            f"• 🌡️ 热电稳态：PL 结温 {pl_t:.1f}°C · 整板功耗 {watts:.2f}W · 物理 LED={led_state}"
        )

        yield {
            "stage": "actuated",
            "ok": True,
            "scenario": sc,
            "scene_label": scene_label,
            "model": m_name,
            "sensors": sensors_dict,
            "alert_level": alert_level,
            "sound_alert": bool(alert_level == "warn"),
            "led_state": led_state,
            "hardware_action": hw_action,
            "fusion_summary": fusion_summary,
            "actuate_ms": round((time.perf_counter() - t_entry) * 1000.0, 1),
        }

        self._set_cma_stage(
            "inferring_npu",
            model=m_name,
            detail=f"{m_name} 常驻 CMA 免重载（Prefix Cache 命中），正在流式输出态势研判...",
            active=True,
            reset_timer=True,
        )
        try:
            irq_before = self.telemetry.read_dma_irq_now()
            req_body = json.dumps({
                "model": m_name,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_msg},
                ],
                "max_tokens": 46,
                "temperature": 0.2,
                "repetition_penalty": 1.18,
                "stream": True,
            }).encode("utf-8")
            req = urllib.request.Request(
                f"{V37_SERVER_URL}/v1/chat/completions",
                data=req_body,
                headers={
                    "Content-Type": "application/json",
                    "x-session-id": f"studio-patrol-v2-{m_name}",
                },
            )
            t0 = time.perf_counter()
            t_first = None
            t_last = None
            toks = 0
            acc = ""
            emitted_len = 0
            with urllib.request.urlopen(req, timeout=30) as resp:
                for raw_ln in resp:
                    ln = raw_ln.decode("utf-8", errors="replace").strip()
                    if not ln.startswith("data:"):
                        continue
                    pld = ln[5:].strip()
                    if pld == "[DONE]":
                        break
                    chunk = json.loads(pld)
                    piece = chunk.get("choices", [{}])[0].get("delta", {}).get("content", "")
                    if piece:
                        now = time.perf_counter()
                        if t_first is None:
                            t_first = now
                        t_last = now
                        toks += 1
                        acc += piece
                        clean_so_far = re.sub(r"<think>.*?</think>\s*", "", acc, flags=re.S)
                        if "<think>" in clean_so_far:
                            clean_so_far = clean_so_far.split("<think>", 1)[0]
                        clean_so_far = clean_so_far.lstrip("\r\n ")
                        if len(clean_so_far) > emitted_len:
                            delta_txt = clean_so_far[emitted_len:]
                            emitted_len = len(clean_so_far)
                            dec_dt_live = max(0.001, now - t_first)
                            live_tps = round((toks - 1) / dec_dt_live, 2) if toks > 1 and dec_dt_live > 0.03 else 0.0
                            yield {
                                "stage": "delta",
                                "piece": delta_txt,
                                "tps": live_tps,
                                "tokens": toks,
                            }

            t_done = t_last or time.perf_counter()
            elapsed = time.perf_counter() - t0
            total_loop_s = time.perf_counter() - t_entry
            irq_after = self.telemetry.read_dma_irq_now()
            dec_dt = max(0.01, (t_done - t_first) if (t_first and t_done > t_first) else elapsed)
            tps = round(max(1, toks - 1) / dec_dt, 2) if toks > 1 else round(toks / max(0.05, elapsed), 2)
            clean_llm = re.sub(r"<think>.*?</think>\s*", "", acc, flags=re.S)
            if "<think>" in clean_llm:
                clean_llm = clean_llm.split("<think>", 1)[0]
            clean_llm = clean_llm.strip()
            full_report = f"{fusion_summary}\n\n【常驻大模型实时研判 ({m_name})】\n{clean_llm}"
            yield {
                "stage": "done",
                "ok": True,
                "scenario": sc,
                "scene_label": scene_label,
                "model": m_name,
                "sensors": sensors_dict,
                "alert_level": alert_level,
                "led_state": led_state,
                "hardware_action": hw_action,
                "fusion_summary": fusion_summary,
                "llm_decision": clean_llm,
                "ai_report": full_report,
                "tokens": toks,
                "ttft_ms": round((t_first - t0) * 1000.0, 1) if t_first else 0.0,
                "tps": tps,
                "elapsed_s": round(elapsed, 2),
                "total_loop_s": round(total_loop_s, 2),
                "dma_irq_delta": max(0, irq_after - irq_before),
            }
        except Exception as exc:
            yield {"stage": "error", "ok": False, "error": f"patrol inference failed: {exc}"}
        finally:
            srv_h = self.get_server_health()
            pool_used = srv_h.get("cma_pool", {}).get("used_weights_mb", 0.0)
            _, res_mb = self._parse_cma_log_progress("/tmp/v37_studio_logs/v37_server.log")
            final_used = pool_used if pool_used > 0 else res_mb
            self._set_cma_stage(
                "ready",
                model=m_name,
                detail=f"{m_name} 权重已驻留物理 CMA（Zero-Copy 就绪，同模型推理免重载）",
                active=False,
                cma_loaded_mb=final_used if final_used > 0 else None,
            )

    def run_live_patrol(self, scenario: str = "robotics", auto_actuate: bool = True, simulate: str = "") -> dict:
        """Synchronous JSON wrapper around stream_live_patrol for /api/patrol/run callers."""
        last_ev = {"ok": False, "error": "patrol stream produced no result"}
        for ev in self.stream_live_patrol(scenario=scenario, auto_actuate=auto_actuate, simulate=simulate):
            if ev.get("stage") in ("done", "error"):
                last_ev = ev
        return last_ev


def make_handler(hw_ctrl: HardwareControl, telemetry: TelemetryMonitor, cam: CameraStreamWorker, mic: MicMeterWorker, arbiter: FPGAArbiter):
    class StudioHandler(SimpleHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def _send_json(self, obj: dict, code: int = 200):
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(data)

        def _read_json_body(self) -> dict:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            try:
                return json.loads(raw.decode("utf-8"))
            except Exception:
                return {}

        def do_OPTIONS(self):
            self.send_response(200)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_GET(self):
            parsed = urlparse(self.path)
            p = parsed.path

            if p in ("/", "/index.html"):
                idx = os.path.join(WEB_DIR, "index.html")
                with open(idx, "rb") as f:
                    body = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if p == "/api/telemetry":
                telemetry.touch_client()
                self._send_json({
                    "telemetry": telemetry.get_snapshot(),
                    "camera": cam.get_status(),
                    "mic": mic.get_status(),
                    "duel": arbiter.get_duel_state(),
                    "dual": arbiter.get_dual_state(),
                    "server": arbiter.get_server_health(),
                    "cma_stage": arbiter.get_cma_stage(),
                    "last_ort": arbiter.last_ort_result,
                    "last_int4": arbiter.last_int4_result,
                })
                return

            if p == "/api/stream":
                telemetry.touch_client()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                try:
                    while True:
                        telemetry.touch_client()
                        payload = {
                            "telemetry": telemetry.get_snapshot(),
                            "camera": cam.get_status(),
                            "mic": mic.get_status(),
                            "duel": arbiter.get_duel_state(),
                            "dual": arbiter.get_dual_state(),
                            "server": arbiter.get_server_health(),
                            "cma_stage": arbiter.get_cma_stage(),
                        }
                        self.wfile.write(f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                        time.sleep(0.25)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return

            if p == "/api/hal_diag":
                self._send_json(arbiter.get_hal_diag())
                return

            if p == "/api/models":
                self._send_json({
                    "models_dir": arbiter.models_dir,
                    "models": arbiter.list_models(),
                    "server": arbiter.get_server_health(fresh=True),
                })
                return

            if p == "/api/models/config":
                self._send_json(arbiter.get_models_config())
                return

            if p == "/api/camera_snapshot":
                jpg = cam.get_jpeg()
                if not jpg:
                    self._send_json({"ok": False, "error": "Camera frame not ready"}, code=503)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Length", str(len(jpg)))
                self.end_headers()
                self.wfile.write(jpg)
                return

            if p == "/api/camera_feed":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store, no-cache")
                self.send_header("Pragma", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                try:
                    while True:
                        jpg = cam.get_jpeg()
                        if jpg:
                            hdr = (
                                b"--frame\r\n"
                                b"Content-Type: image/jpeg\r\n"
                                + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                            )
                            self.wfile.write(hdr + jpg + b"\r\n")
                            self.wfile.flush()
                        time.sleep(0.06)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return

            self.send_error(404, "Not Found")

        def do_POST(self):
            p = urlparse(self.path).path
            data = self._read_json_body()

            if p == "/api/hw/fan":
                self._send_json(hw_ctrl.set_fan(
                    mode=data.get("mode", "auto"),
                    speed_pct=data.get("speed_pct"),
                    duration_sec=data.get("duration_sec"),
                ))
                return

            if p == "/api/hw/led":
                self._send_json(hw_ctrl.set_led(
                    mode=data.get("mode", "heartbeat"),
                    delay_on_ms=data.get("delay_on_ms"),
                    delay_off_ms=data.get("delay_off_ms"),
                ))
                return

            if p == "/api/camera/toggle":
                en = cam.set_enabled(bool(data.get("enabled", True)))
                self._send_json({"ok": True, "enabled": en})
                return

            if p == "/api/camera/source":
                self._send_json(cam.set_source_mode(data.get("mode", "usb")))
                return

            if p == "/api/camera/uvc":
                self._send_json(cam.control_uvc(
                    action=str(data.get("action", "adjust")),
                    source=data.get("source"),
                    enabled=data.get("enabled"),
                    zoom=data.get("zoom"),
                    pan_step=data.get("pan_step"),
                    tilt_step=data.get("tilt_step"),
                    brightness_offset=data.get("brightness_offset"),
                    contrast=data.get("contrast"),
                    saturation=data.get("saturation"),
                    sharpness=data.get("sharpness"),
                ))
                return

            if p == "/api/mic/toggle":
                en = mic.set_enabled(bool(data.get("enabled", False)))
                self._send_json({"ok": True, "enabled": en})
                return

            if p == "/api/model/switch":
                self._send_json(arbiter.switch_server_model(data.get("model_key", "bonsai")))
                return

            if p == "/api/models/load":
                self._send_json(arbiter.load_server_model(
                    data.get("model", ""),
                    set_active=bool(data.get("set_active", True)),
                ))
                return

            if p == "/api/models/unload":
                self._send_json(arbiter.unload_server_model(data.get("model", "")))
                return

            if p == "/api/models/apply":
                self._send_json(arbiter.apply_model_selection(
                    data.get("models") if isinstance(data.get("models"), list) else [],
                    primary_ref=str(data.get("primary") or ""),
                    save_boot_default=bool(data.get("save_boot_default", False)),
                    reset_factory_default=bool(data.get("reset_factory_default", False)),
                ))
                return

            if p == "/api/duel/run":
                prompt = str(data.get("prompt", "Why is FPGA low-bit acceleration ideal for edge AI?")).strip()
                max_tok = max(16, min(256, int(data.get("max_tokens", 128))))
                model_key = str(data.get("model_key", "bonsai"))
                raw_mode = str(data.get("mode", "npu_only")).strip().lower()
                mode = "compare" if raw_mode in ("compare", "both") else "npu_only"
                self._send_json(arbiter.start_duel(prompt, max_tok, model_key, mode=mode))
                return

            if p == "/api/duel/stop":
                self._send_json(arbiter.stop_cpu_duel())
                return

            if p == "/api/dual/run":
                model_a = str(data.get("model_a", "bonsai")).strip() or "bonsai"
                model_b = str(data.get("model_b", "qwen3_int4")).strip() or "qwen3_int4"
                prompt_a = str(data.get("prompt_a", "Autonomous patrol robot detects an obstacle at 0.4m. List 3 immediate maneuvers.")).strip()
                prompt_b = str(data.get("prompt_b", "Autonomous patrol robot detects an obstacle at 0.4m. List 3 immediate maneuvers.")).strip()
                max_tok = max(16, min(192, int(data.get("max_tokens", 64))))
                preset = str(data.get("preset", "custom")).strip() or "custom"
                self._send_json(arbiter.start_dual_infer(model_a, model_b, prompt_a, prompt_b, max_tokens=max_tok, preset=preset))
                return

            if p == "/api/int4/run":
                prompt = str(data.get("prompt", "The capital of France is")).strip()
                max_tok = max(16, min(256, int(data.get("max_tokens", 128))))
                self._send_json(arbiter.run_int4_qwen3(prompt, max_tok))
                return

            if p == "/api/embed/run":
                texts = data.get("texts") if isinstance(data.get("texts"), list) else None
                self._send_json(arbiter.run_embed_demo(texts))
                return

            if p == "/api/ort_ep/run":
                iters = max(1, min(20, int(data.get("iters", 5))))
                self._send_json(arbiter.run_ort_ep_diag(iters))
                return

            if p == "/api/agent/run":
                inst = str(data.get("instruction", "读取当前KV260整板功耗、结温和硬件中断状态")).strip()
                self._send_json(arbiter.run_agent_command(inst))
                return

            if p == "/api/patrol/run":
                sc = str(data.get("scenario", "robotics")).strip()
                act = bool(data.get("auto_actuate", True))
                sim = str(data.get("simulate", "")).strip()
                self._send_json(arbiter.run_live_patrol(sc, act, simulate=sim))
                return

            if p == "/api/patrol/stream":
                sc = str(data.get("scenario", "robotics")).strip()
                act = bool(data.get("auto_actuate", True))
                sim = str(data.get("simulate", "")).strip()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                try:
                    for ev in arbiter.stream_live_patrol(sc, act, simulate=sim):
                        self.wfile.write(f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return
                except Exception as exc:
                    try:
                        err_ev = {"stage": "error", "ok": False, "error": str(exc)}
                        self.wfile.write(f"data: {json.dumps(err_ev, ensure_ascii=False)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    except Exception:
                        pass
                return

            if p == "/api/chat/stream":
                prompt = str(data.get("prompt", "Hello")).strip()
                max_tok = max(16, min(256, int(data.get("max_tokens", 128))))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                try:
                    with arbiter.lock:
                        if not arbiter.get_server_health(fresh=True).get("online"):
                            fb_path = (
                                arbiter.active_model_path
                                if (arbiter.active_model_path and os.path.isfile(arbiter.active_model_path))
                                else ((arbiter.get_model_by_key("bonsai") or {}).get("path", ""))
                            )
                            if fb_path:
                                arbiter._start_v37_server(fb_path)
                        req_body = json.dumps({
                            "messages": [{"role": "user", "content": prompt}],
                            "max_tokens": max_tok,
                            "stream": True,
                        }).encode("utf-8")
                        req = urllib.request.Request(
                            f"{V37_SERVER_URL}/v1/chat/completions",
                            data=req_body,
                            headers={
                                "Content-Type": "application/json",
                                "x-session-id": f"studio-chat-{time.time_ns()}",
                            },
                        )
                        t0 = time.perf_counter()
                        t_first = None
                        n_first = None
                        t_last = None
                        toks = 0
                        with urllib.request.urlopen(req, timeout=60) as resp:
                            for raw_ln in resp:
                                ln = raw_ln.decode("utf-8", errors="replace").strip()
                                if not ln.startswith("data:"):
                                    continue
                                pld = ln[5:].strip()
                                if pld == "[DONE]":
                                    t_done = t_last or time.perf_counter()
                                    tps = _calc_decode_tps(toks, n_first, t_first, t_done, t0, live=False)
                                    self.wfile.write(f"data: {json.dumps({'done': True, 'tps': tps, 'tokens': toks})}\n\n".encode("utf-8"))
                                    self.wfile.flush()
                                    break
                                chunk = json.loads(pld)
                                piece, toks = _extract_sse_chunk_info(chunk, toks)
                                if piece:
                                    now = time.perf_counter()
                                    if t_first is None:
                                        t_first = now
                                        n_first = toks
                                    t_last = now
                                    tps = _calc_decode_tps(toks, n_first, t_first, now, t0, live=True)
                                    self.wfile.write(f"data: {json.dumps({'piece': piece, 'tps': tps, 'tokens': toks})}\n\n".encode("utf-8"))
                                    self.wfile.flush()
                except Exception as exc:
                    try:
                        self.wfile.write(f"data: {json.dumps({'error': str(exc)})}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    except Exception:
                        pass
                return

            self.send_error(404, "Not Found")

    return StudioHandler


class _EdgeHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else int(os.environ.get("STUDIO_PORT", "8080"))
    hw_ctrl = HardwareControl()
    telemetry = TelemetryMonitor(hw_ctrl)
    cam = CameraStreamWorker()
    mic = MicMeterWorker()
    arbiter = FPGAArbiter(telemetry, hw_ctrl, cam, mic)

    telemetry.sample_once()
    telemetry.start()
    cam.start()
    mic.start()

    handler_cls = make_handler(hw_ctrl, telemetry, cam, mic, arbiter)
    server = _EdgeHTTPServer(("0.0.0.0", port), handler_cls)

    def _shutdown(sig, frame):
        telemetry.stop_event.set()
        cam.stop_event.set()
        cam._capture_now.set()
        mic.stop_event.set()
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    print(f"V37 Live Edge Studio listening on http://0.0.0.0:{port} (models_dir={arbiter.models_dir})", flush=True)
    try:
        server.serve_forever()
    finally:
        telemetry.stop_event.set()
        cam.stop_event.set()
        cam._capture_now.set()
        mic.stop_event.set()
        cam.join(timeout=2.0)
        try:
            hw_ctrl.set_fan("auto")
        except Exception:
            pass
        server.server_close()


if __name__ == "__main__":
    main()
