/* Copyright (c) 2026 PulseEdge Project. All rights reserved. */
/* Commercial Licensing Contact: jeremmymacaullay@sohu.com */
/* SPDX-License-Identifier: BSD-3-Clause */
/* Note: Hardware RTL, bitstreams, and precompiled binaries are excluded and licensed under Part 2 Evaluation EULA. */

/* =============================================================================
 * Project Name : V37 ONNX Runtime Execution Provider (PUBLIC HEADER)
 * File Name    : v37_ort_ep.h
 * Description  : Pure C11 & C++17 Contract for libv37_ort_ep.so
 *                Provides ORT graph partitioning, CMA weight residency via
 *                L1 HAL v2.3, StaticTensorArena zero-alloc execution, and
 *                NEON Transformer kernels.
 * ============================================================================= */

#ifndef V37_ORT_EP_H
#define V37_ORT_EP_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#define V37_ORT_EP_API __attribute__((visibility("default")))
#else
#define V37_ORT_EP_API
#endif

#define V37_ORT_EP_ABI_MAJOR 1u
#define V37_ORT_EP_ABI_MINOR 0u
#define V37_ORT_EP_ABI_VERSION (((V37_ORT_EP_ABI_MAJOR) << 16) | (V37_ORT_EP_ABI_MINOR))

typedef enum {
    V37_ORT_OK                = 0,
    V37_ORT_ERR_INVALID_ARG   = -1,
    V37_ORT_ERR_HAL_INIT      = -2,
    V37_ORT_ERR_UNSUPPORTED   = -3,
    V37_ORT_ERR_CMA_OOM       = -4,
    V37_ORT_ERR_BAD_HANDLE    = -5,
    V37_ORT_ERR_EXEC_FAILED   = -6
} v37_ort_status_t;

typedef enum {
    V37_ORT_OP_MATMUL    = 1,
    V37_ORT_OP_GEMM      = 2,
    V37_ORT_OP_RMSNORM   = 3,
    V37_ORT_OP_LAYERNORM = 4,
    V37_ORT_OP_SWIGLU    = 5,
    V37_ORT_OP_ATTENTION = 6,
    V37_ORT_OP_CONV      = 7,
    V37_ORT_OP_OTHER     = 99
} v37_ort_op_kind_t;

typedef enum {
    V37_ORT_QUANT_AUTO        = 0,
    V37_ORT_QUANT_I4_SYM      = 1, /* Mode 1: Sym INT4 block-32 */
    V37_ORT_QUANT_U4_ASYM_B   = 3, /* Mode 3: Asym UINT4 block-32 */
    V37_ORT_QUANT_I2_S        = 5, /* Mode 5: BitNet I2_S 2-bit */
    V37_ORT_QUANT_TL3_COMPACT = 6, /* Mode 6: Compact 1.58-bit TL3 */
    V37_ORT_QUANT_INT8_BLOCK  = 9  /* Mode 9: Extended INT8 block-32 */
} v37_ort_quant_t;

typedef struct v37_ort_ep v37_ort_ep_t;

typedef struct {
    uint32_t    struct_size;         /* sizeof(v37_ort_ep_options_t) */
    const char* cma_dev;             /* NULL for default */
    uint32_t    default_quant_mode;  /* v37_ort_quant_t */
    uint32_t    max_cma_slots;       /* 0 => up to 1024 */
    size_t      arena_bytes;         /* 0 => default 4 MB StaticTensorArena */
    uint32_t    emu_exact_reference; /* When running under simulator (is_simulated=1), compute exact quantized ref output after HAL contract call */
    uint32_t    reserved[3];
} v37_ort_ep_options_t;

typedef struct {
    uint32_t struct_size;   /* sizeof(v37_ort_node_desc_t) */
    uint32_t op_kind;       /* v37_ort_op_kind_t */
    uint32_t quant_mode;    /* v37_ort_quant_t */
    uint32_t m_dim;         /* Output features (Linear M) or hidden dim */
    uint32_t k_dim;         /* Input features (Linear K) or hidden dim */
    uint32_t batch_tokens;  /* Sequence/batch length */
    uint32_t has_const_w;   /* 1 if static initializer weights exist */
    uint32_t flags;
} v37_ort_node_desc_t;

typedef struct {
    uint32_t struct_size;
    uint32_t total_nodes;
    uint32_t v37_nodes;
    uint32_t cpu_nodes;
    uint32_t linear_nodes;
    uint32_t norm_nodes;
    uint32_t swiglu_nodes;
    uint32_t attn_nodes;
} v37_ort_cap_summary_t;

typedef struct {
    uint32_t struct_size;
    uint32_t hal_lanes;
    uint32_t hal_pe_per_lane;
    uint32_t hal_is_simulated;
    uint32_t feat_compute;
    uint32_t feat_datapath;
    uint32_t active_slots;
    uint32_t reserved0;
    uint64_t slot_hits;
    uint64_t slot_misses;
    uint64_t slot_evictions;
    uint64_t hw_linear_calls;
    uint64_t neon_norm_calls;
    uint64_t neon_swiglu_calls;
    uint64_t neon_attn_calls;
    uint64_t cpu_fallback_calls;
    uint64_t arena_bytes;
} v37_ort_ep_stats_t;

V37_ORT_EP_API uint32_t      v37_ort_ep_get_abi_version(void);
V37_ORT_EP_API v37_ort_ep_t* v37_ort_ep_create(const v37_ort_ep_options_t* opts);
V37_ORT_EP_API void          v37_ort_ep_destroy(v37_ort_ep_t* ep);

/* ORT GetCapability() partitioning across a topological node list */
V37_ORT_EP_API int v37_ort_ep_get_capability(
    v37_ort_ep_t*               ep,
    const v37_ort_node_desc_t*  nodes,
    size_t                      n_nodes,
    uint8_t*                    out_supported,
    v37_ort_cap_summary_t*      out_summary);

/* Compile & pin FP32 weight tensor into V37 packed wire format inside CMA slot (LRU cached) */
V37_ORT_EP_API int v37_ort_ep_compile_linear(
    v37_ort_ep_t* ep,
    const char*   key,
    const float*  weight_f32, /* row-major [m_dim, k_dim] */
    uint32_t      m_dim,
    uint32_t      k_dim,
    uint32_t      quant_mode, /* v37_ort_quant_t */
    const float*  bias_f32,   /* nullable [m_dim] */
    uint32_t*     out_handle);

/* Run compiled linear layer for [batch_tokens, k_dim] -> [batch_tokens, m_dim] (+ optional residual) */
V37_ORT_EP_API int v37_ort_ep_run_linear(
    v37_ort_ep_t* ep,
    uint32_t      handle,
    const float*  x_f32,
    uint32_t      batch_tokens,
    const float*  residual_f32,
    float*        y_f32);

/* Transformer operator kernels backed by StaticTensorArena & ARM NEON */
V37_ORT_EP_API int v37_ort_ep_run_rmsnorm(
    v37_ort_ep_t* ep, const float* x_f32, const float* weight_f32,
    float* out_f32, uint32_t rows, uint32_t dim, float eps);

V37_ORT_EP_API int v37_ort_ep_run_layernorm(
    v37_ort_ep_t* ep, const float* x_f32, const float* weight_f32,
    const float* bias_f32, float* out_f32, uint32_t rows, uint32_t dim, float eps);

V37_ORT_EP_API int v37_ort_ep_run_swiglu(
    v37_ort_ep_t* ep, const float* gate_f32, const float* up_f32,
    float* out_f32, size_t n);

V37_ORT_EP_API int v37_ort_ep_run_attention_step(
    v37_ort_ep_t* ep,
    const float* q, const float* k_new, const float* v_new,
    float* k_cache, float* v_cache, float* out,
    uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t head_dim,
    uint32_t max_seq, uint32_t pos);

V37_ORT_EP_API int v37_ort_ep_get_stats(v37_ort_ep_t* ep, v37_ort_ep_stats_t* out_stats);
V37_ORT_EP_API int v37_ort_ep_reset_stats(v37_ort_ep_t* ep);

#ifdef __cplusplus
}
#endif

#endif /* V37_ORT_EP_H */
