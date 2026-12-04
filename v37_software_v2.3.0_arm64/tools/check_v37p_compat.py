#!/usr/bin/env python3
"""V37 .v37p Container Pre-Flight Compatibility Checker (Public Edition).

Pure Python stdlib tool inspecting only the public 64-byte .v37p header and file
size against local KV260 board state (udmabuf0 + v37_hal_diag) or explicit
--offline profile parameters. Contains zero MMIO/register/crypto details.
"""

import argparse
import json
import os
import platform
import shutil
import struct
import subprocess
import sys

HW_MAGIC = 0x56333748  # 'V37H'
HIGH_MEM_32BIT_LIMIT_MB = 650.0

MODE_META = {
    0: ("INT2", 1 << 7),
    1: ("I4_SYM", 1 << 3),
    2: ("U4_ASYM_A", 1 << 4),
    3: ("U4_ASYM_B", 1 << 5),
    4: ("I2_V_4", 1 << 2),
    5: ("I2_S", 1 << 1),
    6: ("TL3_COMPACT", 1 << 0),
    7: ("TL3", 1 << 6),
    8: ("INT8_DIRECT", 1 << 15),
    9: ("INT8_BLOCK", 1 << 15),
}

KV260_PROFILES = {
    "4dma_4x64pe": {
        "lanes": 4,
        "pe_per_lane": 64,
        "block_size": 128,
        "dma_channels": 4,
        "feat_compute": 0x000027FF,
        "desc": "Base Ternary + INT4 4-DMA 4x64PE (256 MACs)",
    },
    "4dma_4x64pe_unified_int4": {
        "lanes": 4,
        "pe_per_lane": 64,
        "block_size": 128,
        "dma_channels": 4,
        "feat_compute": 0x000027FF,
        "desc": "Unified INT4 + Ternary 4-DMA 4x64PE (doubled SRAM)",
    },
    "4dma_4x64pe_ternary_7b": {
        "lanes": 4,
        "pe_per_lane": 64,
        "block_size": 128,
        "dma_channels": 4,
        "feat_compute": 0x000027C7,
        "desc": "Pure Ternary 7B High-Memory 4-DMA 4x64PE",
    },
    "4dma_4x64pe_unified_int8": {
        "lanes": 4,
        "pe_per_lane": 64,
        "block_size": 128,
        "dma_channels": 4,
        "feat_compute": 0x0000A7FF,
        "desc": "Unified INT4 + Ternary + Ext-INT8 4-DMA 4x64PE",
    },
}


def parse_v37p_header(path: str) -> dict:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Container not found: {path}")
    file_bytes = os.path.getsize(path)
    if file_bytes < 64:
        raise ValueError(f"File too small ({file_bytes} B < 64 B header): {path}")

    with open(path, "rb") as f:
        hdr = f.read(64)

    magic = hdr[0:4].decode("ascii", errors="replace")
    if magic != "V37P":
        raise ValueError(f"Invalid magic {hdr[0:4]!r}; expected b'V37P'")

    version, n_tensors, pack_mode, n_ucode, ucode_off = struct.unpack_from("<IIIIQ", hdr, 4)

    info = {
        "path": os.path.abspath(path),
        "file_bytes": file_bytes,
        "file_mb": round(file_bytes / (1024.0 * 1024.0), 2),
        "magic": magic,
        "version": version,
        "n_tensors": n_tensors,
        "pack_mode": pack_mode,
        "pack_mode_name": MODE_META.get(pack_mode, (f"MODE_{pack_mode}", 0))[0],
        "n_ucode": n_ucode,
        "ucode_offset": ucode_off,
        "vocab_offset": 0,
        "vocab_bytes": 0,
        "weights_est_mb": round(file_bytes / (1024.0 * 1024.0), 2),
        "fingerprint": None,
        "bank_skew_stride": 0,
        "bank_skew_flags": 0,
    }

    if version >= 4:
        vocab_off, vocab_bytes = struct.unpack_from("<QQ", hdr, 28)
        lanes, pe, blk, dma_ch, is_pre, rsv0, rsv1, hw_magic = struct.unpack_from(
            "<BBHBBBBI", hdr, 44
        )
        info["vocab_offset"] = vocab_off
        info["vocab_bytes"] = vocab_bytes
        if 0 < vocab_bytes < file_bytes:
            info["weights_est_mb"] = round((file_bytes - vocab_bytes) / (1024.0 * 1024.0), 2)
        if hw_magic == HW_MAGIC:
            info["fingerprint"] = {
                "lanes": lanes,
                "pe_per_lane": pe,
                "block_size": blk,
                "dma_channels": dma_ch,
                "is_prescaled": bool(is_pre),
                "blk_sel_hint": rsv0,
                "emb_out_types": rsv1,
                "hw_magic": f"0x{hw_magic:08X}",
            }

    if version >= 5:
        stride, flags = struct.unpack_from("<II", hdr, 56)
        info["bank_skew_stride"] = stride
        info["bank_skew_flags"] = flags

    return info


def probe_live_board(script_dir: str) -> dict:
    board = {
        "source": "live",
        "arch": platform.machine(),
        "udmabuf0_mb": None,
        "profile": "4dma_4x64pe",
        "lanes": 4,
        "pe_per_lane": 64,
        "block_size": 128,
        "dma_channels": 4,
        "feat_compute": KV260_PROFILES["4dma_4x64pe"]["feat_compute"],
        "is_40bit_dma": False,
        "is_high_mem": False,
        "hal_diag_used": False,
    }

    ubuf_size = "/sys/class/u-dma-buf/udmabuf0/size"
    if os.path.isfile(ubuf_size):
        try:
            with open(ubuf_size, "r", encoding="utf-8") as f:
                sz_b = int(f.read().strip())
            board["udmabuf0_mb"] = round(sz_b / (1024.0 * 1024.0), 1)
        except OSError:
            pass

    repo_root = os.path.abspath(os.path.join(script_dir, ".."))
    diag_cands = [
        os.path.join(repo_root, "bin", "v37_hal_diag"),
        os.path.join(repo_root, "bin", "arm64", "v37_hal_diag"),
        os.path.join(repo_root, "third_party_sdk", "hal", "bin", "arm64", "v37_hal_diag"),
        shutil.which("v37_hal_diag") or "",
    ]
    diag_bin = next((c for c in diag_cands if c and os.path.isfile(c) and os.access(c, os.X_OK)), None)
    if diag_bin and platform.machine() == "aarch64":
        try:
            out = subprocess.check_output([diag_bin, "--json"], text=True, stderr=subprocess.DEVNULL, timeout=5)
            data = json.loads(out)
            topo = data.get("topology", {})
            feats = data.get("features", {})
            cma = data.get("cma", {})
            if topo and not topo.get("is_simulated", 0):
                board["lanes"] = int(topo.get("lanes", board["lanes"]))
                board["pe_per_lane"] = int(topo.get("pe_per_lane", board["pe_per_lane"]))
                board["block_size"] = int(topo.get("block_size", board["block_size"]))
                board["dma_channels"] = int(topo.get("dma_channels", board["dma_channels"]))
                fc_raw = feats.get("feat_compute", board["feat_compute"])
                board["feat_compute"] = int(fc_raw, 16) if isinstance(fc_raw, str) else int(fc_raw)
                board["hal_diag_used"] = True
                board["profile"] = "live_hal_caps"
            if cma and cma.get("rc", -1) == 0:
                board["is_40bit_dma"] = bool(cma.get("is_40bit_dma", 0))
                board["is_high_mem"] = bool(cma.get("is_high_mem", 0))
                if board["udmabuf0_mb"] is None and cma.get("total_bytes"):
                    board["udmabuf0_mb"] = round(float(cma["total_bytes"]) / (1024.0 * 1024.0), 1)
        except (OSError, subprocess.SubprocessError, ValueError, json.JSONDecodeError):
            pass

    if board["udmabuf0_mb"] is not None and board["udmabuf0_mb"] > HIGH_MEM_32BIT_LIMIT_MB:
        board["is_40bit_dma"] = True
        board["is_high_mem"] = True

    return board


def evaluate_compat(hdr: dict, target: dict) -> dict:
    errors = []
    warnings = []

    mode = hdr["pack_mode"]
    mode_name, req_bit = MODE_META.get(mode, (f"UNKNOWN({mode})", 0))
    if req_bit == 0:
        errors.append(f"Unknown pack_mode={mode}")
    elif (target["feat_compute"] & req_bit) == 0:
        errors.append(
            f"Quant mode {mode} ({mode_name}) unsupported by target feat_compute=0x{target['feat_compute']:08X}"
        )

    fp = hdr.get("fingerprint")
    if fp is None:
        warnings.append("Container has no embedded V37H topology fingerprint (legacy header); topology check skipped")
    else:
        diffs = []
        if fp["lanes"] != target["lanes"]:
            diffs.append(f"lanes {fp['lanes']} != {target['lanes']}")
        if fp["pe_per_lane"] != target["pe_per_lane"]:
            diffs.append(f"pe_per_lane {fp['pe_per_lane']} != {target['pe_per_lane']}")
        if fp["dma_channels"] != target["dma_channels"]:
            diffs.append(f"dma_channels {fp['dma_channels']} != {target['dma_channels']}")
        if fp["block_size"] > target["block_size"] and target["block_size"] > 0:
            diffs.append(f"block_size {fp['block_size']} > hw_max {target['block_size']}")
        if diffs:
            errors.append("4-dim topology mismatch: " + ", ".join(diffs))

    cma_mb = target.get("udmabuf0_mb")
    est_weight_mb = hdr["weights_est_mb"]
    if est_weight_mb > HIGH_MEM_32BIT_LIMIT_MB:
        if not target.get("is_40bit_dma", False):
            warnings.append(
                f"Estimated CMA weights ~{est_weight_mb:.1f} MB > 650 MB requires 40-bit High-Mem DDR_HIGH bitstream + DTBO"
            )
    if cma_mb is not None:
        if cma_mb < 64.0:
            errors.append(
                f"CMA pool {cma_mb:.1f} MB critically small (< 64 MB minimum)"
            )
        elif cma_mb < est_weight_mb + 16.0:
            warnings.append(
                f"Container payload ~{est_weight_mb:.1f} MB > CMA pool {cma_mb:.1f} MB (includes CPU-resident token_embd/output; ensure FPGA weights fit CMA)"
            )
    else:
        warnings.append("No active /sys/class/u-dma-buf/udmabuf0 detected; CMA capacity check skipped (use --cma-mb in offline mode)")

    return {
        "compatible": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Check .v37p compatibility against KV260 board / hardware profile")
    ap.add_argument("v37p", help="Path to .v37p weight container")
    ap.add_argument("--offline", action="store_true", help="Do not probe local board devices; use --profile and --cma-mb")
    ap.add_argument("--profile", choices=sorted(KV260_PROFILES.keys()), default="4dma_4x64pe", help="Target KV260 hardware profile in offline mode")
    ap.add_argument("--cma-mb", type=float, default=None, help="Simulated CMA pool size in MB (e.g. 640 or 2048)")
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    args = ap.parse_args()

    try:
        hdr = parse_v37p_header(args.v37p)
    except Exception as exc:
        if args.json:
            print(json.dumps({"compatible": False, "error": str(exc)}, ensure_ascii=False, indent=2))
        else:
            print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    if args.offline:
        prof = KV260_PROFILES[args.profile]
        cma_mb = args.cma_mb
        target = {
            "source": "offline",
            "profile": args.profile,
            "lanes": prof["lanes"],
            "pe_per_lane": prof["pe_per_lane"],
            "block_size": prof["block_size"],
            "dma_channels": prof["dma_channels"],
            "feat_compute": prof["feat_compute"],
            "udmabuf0_mb": cma_mb,
            "is_40bit_dma": bool(cma_mb is None or cma_mb > HIGH_MEM_32BIT_LIMIT_MB),
            "is_high_mem": bool(cma_mb is not None and cma_mb > HIGH_MEM_32BIT_LIMIT_MB),
        }
    else:
        target = probe_live_board(os.path.dirname(os.path.abspath(__file__)))
        if args.cma_mb is not None:
            target["udmabuf0_mb"] = args.cma_mb
            if args.cma_mb > HIGH_MEM_32BIT_LIMIT_MB:
                target["is_40bit_dma"] = True
                target["is_high_mem"] = True

    verdict = evaluate_compat(hdr, target)
    report = {"container": hdr, "target": target, "verdict": verdict}

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print("==================================================================")
        print("  V37 Container (.v37p) Compatibility Check")
        print("==================================================================")
        print(f"File       : {hdr['path']} ({hdr['file_mb']} MB, weights~{hdr['weights_est_mb']} MB)")
        print(f"Format     : v{hdr['version']} | tensors={hdr['n_tensors']} | ucode={hdr['n_ucode']} | mode={hdr['pack_mode']} ({hdr['pack_mode_name']})")
        if hdr["fingerprint"]:
            fp = hdr["fingerprint"]
            print(f"Topology   : lanes={fp['lanes']}, pe={fp['pe_per_lane']}, block={fp['block_size']}, dma={fp['dma_channels']} ({fp['hw_magic']})")
        else:
            print("Topology   : <none embedded>")
        print(f"Target     : {target['profile']} (source={target['source']}, feat_compute=0x{target['feat_compute']:08X}, cma_mb={target['udmabuf0_mb']})")
        for w in verdict["warnings"]:
            print(f"  [WARN] {w}")
        for e in verdict["errors"]:
            print(f"  [FAIL] {e}")
        print(f"Result     : {'COMPATIBLE' if verdict['compatible'] else 'INCOMPATIBLE'}")

    return 0 if verdict["compatible"] else 2


if __name__ == "__main__":
    sys.exit(main())
