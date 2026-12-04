#!/usr/bin/env python3
"""
V37 ONNX Runtime Execution Provider (libv37_ort_ep.so) Real-Sensor Diagnostics Worker.

Uses ctypes against include/v37_ort_ep.h (pure C11 ABI) to compile and execute a
2-layer PatchTST-style linear encoder on real KV260 4-channel telemetry windows
[PS_temp_C, PL_temp_C, INA260_curr_mA, VCCINT_mV] across 64 samples, comparing
V37 FPGA INT4 hardware execution against an FP32 NumPy reference.
"""

import sys

sys.dont_write_bytecode = True

import argparse
import ctypes
import json
import os
import time
import numpy as np


class V37OrtEpOptions(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("cma_dev", ctypes.c_char_p),
        ("default_quant_mode", ctypes.c_uint32),
        ("max_cma_slots", ctypes.c_uint32),
        ("arena_bytes", ctypes.c_size_t),
        ("emu_exact_reference", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32 * 3),
    ]


class V37OrtEpStats(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("hal_lanes", ctypes.c_uint32),
        ("hal_pe_per_lane", ctypes.c_uint32),
        ("hal_is_simulated", ctypes.c_uint32),
        ("feat_compute", ctypes.c_uint32),
        ("feat_datapath", ctypes.c_uint32),
        ("active_slots", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
        ("slot_hits", ctypes.c_uint64),
        ("slot_misses", ctypes.c_uint64),
        ("slot_evictions", ctypes.c_uint64),
        ("hw_linear_calls", ctypes.c_uint64),
        ("neon_norm_calls", ctypes.c_uint64),
        ("neon_swiglu_calls", ctypes.c_uint64),
        ("neon_attn_calls", ctypes.c_uint64),
        ("cpu_fallback_calls", ctypes.c_uint64),
        ("arena_bytes", ctypes.c_uint64),
    ]


QUANT_I4_SYM = 1


def _load_window(window_arg: str | None) -> tuple[np.ndarray, str]:
    if not window_arg:
        t = np.linspace(0.0, 2.0 * np.pi, 64, dtype=np.float32)
        arr = np.stack([
            32.0 + 0.35 * np.sin(t),
            32.2 + 0.35 * np.sin(t + 0.3),
            850.0 + 40.0 * np.cos(2.0 * t),
            854.0 + 3.0 * np.sin(t),
        ], axis=0).astype(np.float32)
        return arr, "synthetic_default"

    if os.path.isfile(window_arg):
        with open(window_arg, "r", encoding="utf-8") as f:
            raw = json.load(f)
    else:
        raw = json.loads(window_arg)

    arr = np.asarray(raw, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] != 4:
        raise ValueError(f"Expected [4, N] sensor window, got shape {arr.shape}")
    if arr.shape[1] < 64:
        pad_n = 64 - arr.shape[1]
        arr = np.pad(arr, ((0, 0), (pad_n, 0)), mode="edge")
    elif arr.shape[1] > 64:
        arr = arr[:, -64:]
    return np.ascontiguousarray(arr, dtype=np.float32), "live_board_sensors"


def _np_layernorm(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * gamma + beta


def main() -> int:
    ap = argparse.ArgumentParser(description="Run real KV260 telemetry through libv37_ort_ep.so")
    ap.add_argument("--lib", required=True, help="Path to libv37_ort_ep.so")
    ap.add_argument("--cma-dev", default=None, help="Optional CMA device path")
    ap.add_argument("--window-json", default=None, help="JSON string or file containing [4, 64] sensor window")
    ap.add_argument("--iters", type=int, default=5, help="Timed ORT EP passes")
    args = ap.parse_args()

    window, window_src = _load_window(args.window_json)
    ps_temp_last = float(window[0, -1])
    pl_temp_last = float(window[1, -1])
    curr_last = float(window[2, -1])
    vccint_last = float(window[3, -1])

    # Normalize each channel around nominal operating baseline so quiet steady-state and spikes stay clear
    baselines = np.array([[32.0], [32.0], [820.0], [854.0]], dtype=np.float32)
    scales = np.array([[5.0], [5.0], [200.0], [20.0]], dtype=np.float32)
    norm_win = (window - baselines) / scales

    # Patchify [4, 64] -> 16 patches of 4*4=16 dims
    patches = norm_win.reshape(4, 16, 4).transpose(1, 0, 2).reshape(16, 16)
    rng = np.random.default_rng(20261124)
    w_proj = (rng.standard_normal((128, 16)).astype(np.float32)) * 0.25
    tokens_in = np.ascontiguousarray(patches @ w_proj.T, dtype=np.float32)  # [16, 128]

    d_model = 128
    ffn_dim = 256
    layers = []
    for _ in range(2):
        layers.append({
            "gamma": np.ones((d_model,), dtype=np.float32),
            "beta": np.zeros((d_model,), dtype=np.float32),
            "w_mix": np.ascontiguousarray(rng.standard_normal((d_model, d_model)).astype(np.float32) * 0.12),
            "w_up": np.ascontiguousarray(rng.standard_normal((ffn_dim, d_model)).astype(np.float32) * 0.12),
            "w_dn": np.ascontiguousarray(rng.standard_normal((d_model, ffn_dim)).astype(np.float32) * 0.12),
        })

    # Reference FP32 pass
    t_cpu0 = time.perf_counter()
    for _ in range(max(1, args.iters)):
        cur_ref = tokens_in.copy()
        for lyr in layers:
            ln = _np_layernorm(cur_ref, lyr["gamma"], lyr["beta"])
            mix = ln @ lyr["w_mix"].T
            up = np.maximum(0.0, mix @ lyr["w_up"].T)
            dn = up @ lyr["w_dn"].T
            cur_ref = cur_ref + dn
    cpu_ms = ((time.perf_counter() - t_cpu0) / max(1, args.iters)) * 1000.0

    lib = ctypes.CDLL(os.path.abspath(args.lib))
    lib.v37_ort_ep_get_abi_version.restype = ctypes.c_uint32
    lib.v37_ort_ep_create.argtypes = [ctypes.POINTER(V37OrtEpOptions)]
    lib.v37_ort_ep_create.restype = ctypes.c_void_p
    lib.v37_ort_ep_destroy.argtypes = [ctypes.c_void_p]
    lib.v37_ort_ep_destroy.restype = None
    lib.v37_ort_ep_compile_linear.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.v37_ort_ep_compile_linear.restype = ctypes.c_int
    lib.v37_ort_ep_run_linear.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.v37_ort_ep_run_linear.restype = ctypes.c_int
    lib.v37_ort_ep_run_layernorm.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_float,
    ]
    lib.v37_ort_ep_run_layernorm.restype = ctypes.c_int
    lib.v37_ort_ep_get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(V37OrtEpStats)]
    lib.v37_ort_ep_get_stats.restype = ctypes.c_int

    opts = V37OrtEpOptions()
    opts.struct_size = ctypes.sizeof(V37OrtEpOptions)
    opts.cma_dev = args.cma_dev.encode("utf-8") if args.cma_dev else None
    opts.default_quant_mode = QUANT_I4_SYM
    opts.max_cma_slots = 64
    opts.arena_bytes = 0
    opts.emu_exact_reference = 1

    ep = lib.v37_ort_ep_create(ctypes.byref(opts))
    if not ep:
        raise RuntimeError("v37_ort_ep_create returned NULL (check CMA device / permissions)")

    try:
        handles = []
        t_compile0 = time.perf_counter()
        for li, lyr in enumerate(layers):
            h_mix = ctypes.c_uint32(0)
            h_up = ctypes.c_uint32(0)
            h_dn = ctypes.c_uint32(0)
            rc = lib.v37_ort_ep_compile_linear(
                ep, f"l{li}.mix".encode(),
                lyr["w_mix"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                d_model, d_model, QUANT_I4_SYM, None, ctypes.byref(h_mix),
            )
            if rc != 0:
                raise RuntimeError(f"compile l{li}.mix failed: rc={rc}")
            rc = lib.v37_ort_ep_compile_linear(
                ep, f"l{li}.up".encode(),
                lyr["w_up"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ffn_dim, d_model, QUANT_I4_SYM, None, ctypes.byref(h_up),
            )
            if rc != 0:
                raise RuntimeError(f"compile l{li}.up failed: rc={rc}")
            rc = lib.v37_ort_ep_compile_linear(
                ep, f"l{li}.dn".encode(),
                lyr["w_dn"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                d_model, ffn_dim, QUANT_I4_SYM, None, ctypes.byref(h_dn),
            )
            if rc != 0:
                raise RuntimeError(f"compile l{li}.dn failed: rc={rc}")
            handles.append((h_mix.value, h_up.value, h_dn.value))
        compile_ms = (time.perf_counter() - t_compile0) * 1000.0

        ln_buf = np.zeros((16, d_model), dtype=np.float32)
        mix_buf = np.zeros((16, d_model), dtype=np.float32)
        up_buf = np.zeros((16, ffn_dim), dtype=np.float32)
        cur_ep = tokens_in.copy()

        t_ep0 = time.perf_counter()
        for _ in range(max(1, args.iters)):
            cur_ep = tokens_in.copy()
            for li, lyr in enumerate(layers):
                h_mix, h_up, h_dn = handles[li]
                rc = lib.v37_ort_ep_run_layernorm(
                    ep,
                    cur_ep.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    lyr["gamma"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    lyr["beta"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    ln_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    16, d_model, ctypes.c_float(1e-5),
                )
                if rc != 0:
                    raise RuntimeError(f"run_layernorm failed: rc={rc}")
                rc = lib.v37_ort_ep_run_linear(
                    ep, h_mix,
                    ln_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    16, None,
                    mix_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )
                if rc != 0:
                    raise RuntimeError(f"run_linear mix failed: rc={rc}")
                rc = lib.v37_ort_ep_run_linear(
                    ep, h_up,
                    mix_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    16, None,
                    up_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )
                if rc != 0:
                    raise RuntimeError(f"run_linear up failed: rc={rc}")
                np.maximum(up_buf, 0.0, out=up_buf)
                next_buf = np.zeros((16, d_model), dtype=np.float32)
                rc = lib.v37_ort_ep_run_linear(
                    ep, h_dn,
                    up_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    16, cur_ep.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    next_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )
                if rc != 0:
                    raise RuntimeError(f"run_linear dn failed: rc={rc}")
                cur_ep = next_buf
        v37_ms = ((time.perf_counter() - t_ep0) / max(1, args.iters)) * 1000.0

        stats = V37OrtEpStats()
        stats.struct_size = ctypes.sizeof(V37OrtEpStats)
        lib.v37_ort_ep_get_stats(ep, ctypes.byref(stats))

        a = cur_ep.reshape(-1)
        b = cur_ref.reshape(-1)
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        cos_sim = float(np.dot(a, b) / denom) if denom > 1e-12 else 1.0
        max_abs_diff = float(np.max(np.abs(a - b)))

        curr_std = float(np.std(window[2]))
        if pl_temp_last >= 55.0:
            health_state = "THERMAL_WARN"
            health_msg = f"PL 结温偏高 ({pl_temp_last:.1f}°C)，建议全速开启 PWM 风扇"
        elif curr_last >= 1100.0 or curr_std >= 120.0:
            health_state = "ELEVATED_LOAD"
            health_msg = f"检测到电流波动峰值 ({curr_last:.0f}mA, std={curr_std:.1f}mA)，NPU 处于高负载计算态"
        else:
            health_state = "HEALTHY"
            health_msg = f"全系统稳态运行 (PL {pl_temp_last:.1f}°C, 电流 {curr_last:.0f}mA, VCCINT {vccint_last:.0f}mV)"

        out = {
            "ok": True,
            "abi_version": hex(int(lib.v37_ort_ep_get_abi_version())),
            "window_source": window_src,
            "iters": int(args.iters),
            "compile_ms": round(compile_ms, 2),
            "v37_ms": round(v37_ms, 3),
            "cpu_ref_ms": round(cpu_ms, 3),
            "cosine_sim": round(cos_sim, 6),
            "max_abs_diff": round(max_abs_diff, 5),
            "health_state": health_state,
            "health_message": health_msg,
            "telemetry_snapshot": {
                "ps_temp_c": round(ps_temp_last, 2),
                "pl_temp_c": round(pl_temp_last, 2),
                "curr_ma": round(curr_last, 1),
                "vccint_mv": round(vccint_last, 1),
            },
            "stats": {
                "hal_lanes": int(stats.hal_lanes),
                "hal_pe_per_lane": int(stats.hal_pe_per_lane),
                "hal_is_simulated": int(stats.hal_is_simulated),
                "feat_compute": f"0x{stats.feat_compute:08X}",
                "active_slots": int(stats.active_slots),
                "hw_linear_calls": int(stats.hw_linear_calls),
                "neon_norm_calls": int(stats.neon_norm_calls),
                "cpu_fallback_calls": int(stats.cpu_fallback_calls),
                "arena_bytes": int(stats.arena_bytes),
            },
        }
        print(json.dumps(out, ensure_ascii=False))
        return 0
    finally:
        lib.v37_ort_ep_destroy(ep)


if __name__ == "__main__":
    raise SystemExit(main())
