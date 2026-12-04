/* Copyright (c) 2026 PulseEdge Project. All rights reserved. */
/* Commercial Licensing Contact: jeremmymacaullay@sohu.com */
/* SPDX-License-Identifier: BSD-3-Clause */
/* Note: Hardware RTL, bitstreams, and precompiled binaries are excluded and licensed under Part 2 Evaluation EULA. */

#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

// Backend API
GGML_API ggml_backend_t ggml_backend_v37_init(void);
GGML_API bool ggml_backend_is_v37(ggml_backend_t backend);
GGML_API ggml_backend_reg_t ggml_backend_v37_reg(void);
GGML_API ggml_backend_reg_t ggml_backend_v37_reg_debug(void);

// Buffer type API
GGML_API ggml_backend_buffer_type_t ggml_backend_v37_buffer_type(void);

// Helper to check if a buffer is a V37 buffer
GGML_API bool ggml_backend_buffer_is_v37(ggml_backend_buffer_t buffer);

typedef struct ggml_backend_v37_stats {
    uint32_t struct_size;
    uint32_t reserved;
    uint64_t slot_hits;
    uint64_t slot_misses;
    uint64_t slot_evictions;
    uint64_t active_slots;
    uint64_t hw_calls;
    uint64_t qkv_fused_calls;
    uint64_t ffn_fused_calls;
    uint64_t direct_cma_calls;
    uint64_t reuse_act_calls;
    uint64_t cpu_fallback_calls;
} ggml_backend_v37_stats_t;

typedef int (*ggml_backend_v37_get_stats_t)(ggml_backend_t backend, ggml_backend_v37_stats_t * out_stats);

#ifdef  __cplusplus
}
#endif
