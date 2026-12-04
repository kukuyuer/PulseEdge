#!/usr/bin/env python3
"""
V37 ONNX Runtime Execution Provider Python Bridge (V37OrtSession)
Partitions standard ONNX models via libv37_ort_ep.so v37_ort_ep_get_capability():
  - Partitioned Transformer Linear/Norm ops -> libv37_ort_ep.so (HAL v2.3 CMA + NEON)
  - Contiguous non-V37 subgraphs (Conv, Reshape, Softmax, frontend/head) -> ORT CPUExecutionProvider
Zero sensitive/internal identifiers; strictly binds to public v37_ort_ep.h ABI.
"""

import sys

sys.dont_write_bytecode = True

import ctypes
import os
import platform
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort


class _OrtEpOptions(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("cma_dev", ctypes.c_char_p),
        ("default_quant_mode", ctypes.c_uint32),
        ("max_cma_slots", ctypes.c_uint32),
        ("arena_bytes", ctypes.c_size_t),
        ("emu_exact_reference", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32 * 3),
    ]


class _OrtNodeDesc(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("op_kind", ctypes.c_uint32),
        ("quant_mode", ctypes.c_uint32),
        ("m_dim", ctypes.c_uint32),
        ("k_dim", ctypes.c_uint32),
        ("batch_tokens", ctypes.c_uint32),
        ("has_const_w", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
    ]


class _OrtCapSummary(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("total_nodes", ctypes.c_uint32),
        ("v37_nodes", ctypes.c_uint32),
        ("cpu_nodes", ctypes.c_uint32),
        ("linear_nodes", ctypes.c_uint32),
        ("norm_nodes", ctypes.c_uint32),
        ("swiglu_nodes", ctypes.c_uint32),
        ("attn_nodes", ctypes.c_uint32),
    ]


class _OrtEpStats(ctypes.Structure):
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


OP_MATMUL = 1
OP_GEMM = 2
OP_RMSNORM = 3
OP_LAYERNORM = 4
OP_SWIGLU = 5
OP_ATTENTION = 6
OP_CONV = 7
OP_OTHER = 99

QUANT_AUTO = 0
QUANT_I4_SYM = 1
QUANT_U4_ASYM_B = 3
QUANT_I2_S = 5
QUANT_TL3_COMPACT = 6
QUANT_INT8_BLOCK = 9


def _find_default_ort_ep_lib() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    sw_root = os.path.abspath(os.path.join(here, "..", ".."))
    mach = platform.machine().lower()
    if mach in ("aarch64", "arm64"):
        arch_dirs = ("arm64",)
    elif mach in ("x86_64", "amd64"):
        arch_dirs = ("x86_64",)
    else:
        arch_dirs = ("arm64", "x86_64")

    candidates = [os.environ.get("V37_ORT_EP_LIB", "")]
    for arch in arch_dirs:
        candidates.append(os.path.join(sw_root, "lib", arch, "libv37_ort_ep.so"))
    candidates.extend([
        os.path.join(sw_root, "lib", "libv37_ort_ep.so"),
        os.path.join(sw_root, "build", "libv37_ort_ep.so"),
    ])
    for p in candidates:
        if p and os.path.isfile(p):
            return p
    raise FileNotFoundError(
        f"Could not locate libv37_ort_ep.so for arch={mach}; set V37_ORT_EP_LIB."
    )


def _load_c_lib(lib_path: str) -> ctypes.CDLL:
    lib = ctypes.CDLL(lib_path)
    lib.v37_ort_ep_get_abi_version.restype = ctypes.c_uint32

    lib.v37_ort_ep_create.argtypes = [ctypes.POINTER(_OrtEpOptions)]
    lib.v37_ort_ep_create.restype = ctypes.c_void_p

    lib.v37_ort_ep_destroy.argtypes = [ctypes.c_void_p]
    lib.v37_ort_ep_destroy.restype = None

    lib.v37_ort_ep_get_capability.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_OrtNodeDesc),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(_OrtCapSummary),
    ]
    lib.v37_ort_ep_get_capability.restype = ctypes.c_int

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

    lib.v37_ort_ep_run_rmsnorm.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_float,
    ]
    lib.v37_ort_ep_run_rmsnorm.restype = ctypes.c_int

    lib.v37_ort_ep_get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(_OrtEpStats)]
    lib.v37_ort_ep_get_stats.restype = ctypes.c_int

    lib.v37_ort_ep_reset_stats.argtypes = [ctypes.c_void_p]
    lib.v37_ort_ep_reset_stats.restype = ctypes.c_int
    return lib


class V37OrtSession:
    """
    Hybrid ONNX Runtime Session backed by libv37_ort_ep.so + ORT CPUExecutionProvider.
    Uses v37_ort_ep_get_capability() at init to partition Transformer ops onto V37 HW/NEON
    and compiles contiguous fallback regions into ORT CPUExecutionProvider subgraphs.
    """

    def __init__(
        self,
        onnx_model_or_path,
        lib_path: Optional[str] = None,
        quant_mode: int = QUANT_I4_SYM,
        emu_exact_reference: bool = True,
    ):
        self.lib_path = lib_path or _find_default_ort_ep_lib()
        self.lib = _load_c_lib(self.lib_path)

        opts = _OrtEpOptions()
        opts.struct_size = ctypes.sizeof(_OrtEpOptions)
        opts.cma_dev = None
        opts.default_quant_mode = int(quant_mode)
        opts.max_cma_slots = 1024
        opts.arena_bytes = 4 * 1024 * 1024
        opts.emu_exact_reference = 1 if emu_exact_reference else 0

        self.ep = self.lib.v37_ort_ep_create(ctypes.byref(opts))
        if not self.ep:
            raise RuntimeError("v37_ort_ep_create() failed (check HAL ABI & runtime environment)")

        if isinstance(onnx_model_or_path, onnx.ModelProto):
            self.model = onnx_model_or_path
        else:
            self.model = onnx.load(onnx_model_or_path)

        self.quant_mode = int(quant_mode)
        self.initializers: Dict[str, np.ndarray] = {
            init.name: numpy_helper.to_array(init) for init in self.model.graph.initializer
        }
        self.input_names = [vi.name for vi in self.model.graph.input if vi.name not in self.initializers]
        self.output_names = [vo.name for vo in self.model.graph.output]
        self.opset_imports = list(self.model.opset_import)

        self._linear_specs: Dict[int, Dict] = {}
        self._norm_specs: Dict[int, Dict] = {}
        self._exec_plan: List[Tuple[str, object]] = []
        self.cap_summary = {}

        self._partition_and_compile()

    def close(self):
        if getattr(self, "ep", None):
            self.lib.v37_ort_ep_destroy(self.ep)
            self.ep = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def __del__(self):
        self.close()

    @staticmethod
    def _attr_map(node: onnx.NodeProto) -> Dict[str, object]:
        out = {}
        for a in node.attribute:
            if a.type == onnx.AttributeProto.INT:
                out[a.name] = a.i
            elif a.type == onnx.AttributeProto.FLOAT:
                out[a.name] = a.f
            elif a.type == onnx.AttributeProto.INTS:
                out[a.name] = list(a.ints)
        return out

    def _describe_nodes(self) -> Tuple[List[_OrtNodeDesc], Dict[int, Dict]]:
        descs: List[_OrtNodeDesc] = []
        meta: Dict[int, Dict] = {}
        nodes = list(self.model.graph.node)

        for idx, node in enumerate(nodes):
            d = _OrtNodeDesc()
            d.struct_size = ctypes.sizeof(_OrtNodeDesc)
            d.quant_mode = self.quant_mode
            attrs = self._attr_map(node)

            if node.op_type == "MatMul" and len(node.input) >= 2 and node.input[1] in self.initializers:
                w = np.asarray(self.initializers[node.input[1]], dtype=np.float32)
                if w.ndim == 2:
                    k_dim, m_dim = int(w.shape[0]), int(w.shape[1])
                    d.op_kind = OP_MATMUL
                    d.m_dim = m_dim
                    d.k_dim = k_dim
                    d.has_const_w = 1
                    meta[idx] = {
                        "kind": "linear",
                        "in_x": node.input[0],
                        "out_y": node.output[0],
                        "w_f32": np.ascontiguousarray(w.T, dtype=np.float32),
                        "bias_f32": None,
                        "m_dim": m_dim,
                        "k_dim": k_dim,
                    }
                else:
                    d.op_kind = OP_OTHER
            elif node.op_type == "Gemm" and len(node.input) >= 2 and node.input[1] in self.initializers:
                w = np.asarray(self.initializers[node.input[1]], dtype=np.float32)
                trans_a = int(attrs.get("transA", 0))
                trans_b = int(attrs.get("transB", 0))
                alpha = float(attrs.get("alpha", 1.0))
                beta = float(attrs.get("beta", 1.0))
                if w.ndim == 2 and trans_a == 0 and abs(alpha - 1.0) < 1e-6:
                    w_mk = w if trans_b == 1 else w.T
                    m_dim, k_dim = int(w_mk.shape[0]), int(w_mk.shape[1])
                    bias_arr = None
                    if len(node.input) >= 3 and node.input[2] in self.initializers:
                        b = np.asarray(self.initializers[node.input[2]], dtype=np.float32).reshape(-1)
                        if b.size == m_dim:
                            bias_arr = np.ascontiguousarray(b * beta, dtype=np.float32)
                    d.op_kind = OP_GEMM
                    d.m_dim = m_dim
                    d.k_dim = k_dim
                    d.has_const_w = 1
                    meta[idx] = {
                        "kind": "linear",
                        "in_x": node.input[0],
                        "out_y": node.output[0],
                        "w_f32": np.ascontiguousarray(w_mk, dtype=np.float32),
                        "bias_f32": bias_arr,
                        "m_dim": m_dim,
                        "k_dim": k_dim,
                    }
                else:
                    d.op_kind = OP_OTHER
            elif node.op_type in ("LayerNormalization", "RMSNormalization"):
                axis = int(attrs.get("axis", -1))
                eps = float(attrs.get("epsilon", 1e-5))
                if axis == -1 and len(node.input) >= 2 and node.input[1] in self.initializers:
                    gamma = np.asarray(self.initializers[node.input[1]], dtype=np.float32).reshape(-1)
                    beta = None
                    if len(node.input) >= 3 and node.input[2] in self.initializers:
                        beta = np.ascontiguousarray(self.initializers[node.input[2]], dtype=np.float32).reshape(-1)
                    d.op_kind = OP_RMSNORM if node.op_type == "RMSNormalization" else OP_LAYERNORM
                    d.k_dim = int(gamma.size)
                    meta[idx] = {
                        "kind": "rmsnorm" if node.op_type == "RMSNormalization" else "layernorm",
                        "in_x": node.input[0],
                        "out_y": node.output[0],
                        "gamma": np.ascontiguousarray(gamma, dtype=np.float32),
                        "beta": beta,
                        "dim": int(gamma.size),
                        "eps": eps,
                    }
                else:
                    d.op_kind = OP_OTHER
            elif node.op_type == "Conv":
                d.op_kind = OP_CONV
            else:
                d.op_kind = OP_OTHER

            descs.append(d)
        return descs, meta

    def _compile_cpu_subgraph(self, sub_nodes: List[onnx.NodeProto], future_needed: set) -> Dict:
        produced = {out for n in sub_nodes for out in n.output if out}
        consumed = [inp for n in sub_nodes for inp in n.input if inp]
        sub_in_names: List[str] = []
        sub_inits: List[onnx.TensorProto] = []

        # Collect static initializers used inside subgraph; dynamic tensors become subgraph inputs
        dyn_seen = set()
        for inp in consumed:
            if inp in self.initializers:
                if inp not in dyn_seen:
                    dyn_seen.add(inp)
                    sub_inits.append(numpy_helper.from_array(self.initializers[inp], name=inp))
            elif inp not in produced and inp not in dyn_seen:
                dyn_seen.add(inp)
                sub_in_names.append(inp)

        # Outputs are values produced in this segment needed later OR model outputs
        sub_out_names = [o for o in produced if o in future_needed or o in self.output_names]
        # Deduplicate preserving order
        sub_out_names = list(dict.fromkeys(sub_out_names))

        inputs_vi = [helper.make_tensor_value_info(n, TensorProto.FLOAT, None) for n in sub_in_names]
        outputs_vi = [helper.make_tensor_value_info(n, TensorProto.FLOAT, None) for n in sub_out_names]

        subgraph = helper.make_graph(
            sub_nodes,
            name="v37_ort_cpu_fallback_sub",
            inputs=inputs_vi,
            outputs=outputs_vi,
            initializer=sub_inits,
        )
        submodel = helper.make_model(subgraph, opset_imports=self.opset_imports, ir_version=self.model.ir_version)
        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, min(4, os.cpu_count() or 1))
        sess = ort.InferenceSession(submodel.SerializeToString(), sess_options=so, providers=["CPUExecutionProvider"])
        return {"sess": sess, "inputs": sub_in_names, "outputs": sub_out_names}

    def _partition_and_compile(self):
        nodes = list(self.model.graph.node)
        descs, meta = self._describe_nodes()
        n_nodes = len(descs)

        DescArr = (_OrtNodeDesc * max(1, n_nodes))(*descs) if n_nodes > 0 else (_OrtNodeDesc * 1)()
        sup_arr = (ctypes.c_uint8 * max(1, n_nodes))()
        summary = _OrtCapSummary()
        summary.struct_size = ctypes.sizeof(_OrtCapSummary)

        rc = self.lib.v37_ort_ep_get_capability(self.ep, DescArr, n_nodes, sup_arr, ctypes.byref(summary))
        if rc != 0:
            raise RuntimeError(f"v37_ort_ep_get_capability failed: rc={rc}")

        self.cap_summary = {
            "total_nodes": int(summary.total_nodes),
            "v37_nodes": int(summary.v37_nodes),
            "cpu_nodes": int(summary.cpu_nodes),
            "linear_nodes": int(summary.linear_nodes),
            "norm_nodes": int(summary.norm_nodes),
            "node_assignments": ["V37_EP" if sup_arr[i] else "CPU_EP" for i in range(n_nodes)],
        }

        # Precompute downstream tensor liveness for minimal subgraph outputs
        needed_after: List[set] = [set(self.output_names) for _ in range(n_nodes)]
        running_need = set(self.output_names)
        for i in range(n_nodes - 1, -1, -1):
            needed_after[i] = set(running_need)
            running_need.update(inp for inp in nodes[i].input if inp and inp not in self.initializers)

        cpu_batch: List[onnx.NodeProto] = []
        cpu_last_idx = -1

        def flush_cpu():
            nonlocal cpu_batch, cpu_last_idx
            if cpu_batch:
                sub = self._compile_cpu_subgraph(cpu_batch, needed_after[cpu_last_idx])
                self._exec_plan.append(("cpu_sub", sub))
                cpu_batch = []
                cpu_last_idx = -1

        for i, node in enumerate(nodes):
            if sup_arr[i]:
                flush_cpu()
                m = meta[i]
                if m["kind"] == "linear":
                    w = m["w_f32"]
                    b = m["bias_f32"]
                    handle = ctypes.c_uint32(0)
                    b_ptr = b.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if b is not None else None
                    key_bytes = f"{node.name or node.output[0]}_{i}".encode("utf-8")
                    crc = self.lib.v37_ort_ep_compile_linear(
                        self.ep,
                        key_bytes,
                        w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        ctypes.c_uint32(m["m_dim"]),
                        ctypes.c_uint32(m["k_dim"]),
                        ctypes.c_uint32(self.quant_mode),
                        b_ptr,
                        ctypes.byref(handle),
                    )
                    if crc != 0:
                        raise RuntimeError(f"v37_ort_ep_compile_linear failed on {node.name}: rc={crc}")
                    m["handle"] = int(handle.value)
                    self._exec_plan.append(("v37_linear", m))
                else:
                    self._exec_plan.append(("v37_norm", m))
            else:
                cpu_batch.append(node)
                cpu_last_idx = i
        flush_cpu()

    def run(self, feed_dict: Dict[str, np.ndarray]) -> List[np.ndarray]:
        env: Dict[str, np.ndarray] = {}
        for k, v in feed_dict.items():
            env[k] = np.ascontiguousarray(v, dtype=np.float32)

        for step_kind, payload in self._exec_plan:
            if step_kind == "cpu_sub":
                feeds = {name: env[name] for name in payload["inputs"]}
                outs = payload["sess"].run(payload["outputs"], feeds)
                for name, val in zip(payload["outputs"], outs):
                    env[name] = np.ascontiguousarray(val, dtype=np.float32)
            elif step_kind == "v37_linear":
                x = np.ascontiguousarray(env[payload["in_x"]], dtype=np.float32)
                orig_shape = x.shape
                k_dim = payload["k_dim"]
                m_dim = payload["m_dim"]
                batch_tokens = int(np.prod(orig_shape[:-1])) if len(orig_shape) > 1 else 1
                x_2d = x.reshape(batch_tokens, k_dim)
                y_2d = np.empty((batch_tokens, m_dim), dtype=np.float32)
                rc = self.lib.v37_ort_ep_run_linear(
                    self.ep,
                    ctypes.c_uint32(payload["handle"]),
                    x_2d.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    ctypes.c_uint32(batch_tokens),
                    None,
                    y_2d.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )
                if rc != 0:
                    raise RuntimeError(f"v37_ort_ep_run_linear failed: rc={rc}")
                out_shape = tuple(list(orig_shape[:-1]) + [m_dim])
                env[payload["out_y"]] = y_2d.reshape(out_shape)
            elif step_kind == "v37_norm":
                x = np.ascontiguousarray(env[payload["in_x"]], dtype=np.float32)
                dim = payload["dim"]
                rows = int(x.size // dim)
                out = np.empty_like(x, dtype=np.float32)
                g_ptr = payload["gamma"].ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                if payload["kind"] == "rmsnorm":
                    rc = self.lib.v37_ort_ep_run_rmsnorm(
                        self.ep,
                        x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        g_ptr,
                        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        ctypes.c_uint32(rows),
                        ctypes.c_uint32(dim),
                        ctypes.c_float(payload["eps"]),
                    )
                else:
                    b = payload["beta"]
                    b_ptr = b.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if b is not None else None
                    rc = self.lib.v37_ort_ep_run_layernorm(
                        self.ep,
                        x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        g_ptr,
                        b_ptr,
                        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        ctypes.c_uint32(rows),
                        ctypes.c_uint32(dim),
                        ctypes.c_float(payload["eps"]),
                    )
                if rc != 0:
                    raise RuntimeError(f"v37 norm kernel failed: rc={rc}")
                env[payload["out_y"]] = out

        return [env[o] for o in self.output_names]

    def get_stats(self) -> Dict[str, int]:
        st = _OrtEpStats()
        st.struct_size = ctypes.sizeof(_OrtEpStats)
        rc = self.lib.v37_ort_ep_get_stats(self.ep, ctypes.byref(st))
        if rc != 0:
            raise RuntimeError(f"v37_ort_ep_get_stats failed: rc={rc}")
        return {
            "hal_lanes": int(st.hal_lanes),
            "hal_pe_per_lane": int(st.hal_pe_per_lane),
            "hal_is_simulated": int(st.hal_is_simulated),
            "active_slots": int(st.active_slots),
            "slot_hits": int(st.slot_hits),
            "slot_misses": int(st.slot_misses),
            "slot_evictions": int(st.slot_evictions),
            "hw_linear_calls": int(st.hw_linear_calls),
            "neon_norm_calls": int(st.neon_norm_calls),
            "neon_swiglu_calls": int(st.neon_swiglu_calls),
            "neon_attn_calls": int(st.neon_attn_calls),
            "arena_bytes": int(st.arena_bytes),
        }
