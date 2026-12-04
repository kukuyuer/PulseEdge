/* Copyright (c) 2026 PulseEdge Project. All rights reserved. */
/* Commercial Licensing Contact: jeremmymacaullay@sohu.com */
/* SPDX-License-Identifier: BSD-3-Clause */
/* Note: Hardware RTL, bitstreams, and precompiled binaries are excluded and licensed under Part 2 Evaluation EULA. */

/* =============================================================================
 * Project Name : V37 Hardware Abstraction Layer SDK (PUBLIC HEADER)
 * File Name    : v37_hal.h
 * Description  : Pure C11 & C++17 Compatible Low-Level Driver Contract (ABI v2.3)
 *
 * Notice:
 *   This is the ONLY public interface exposed by closed-source libv37_hal.so.
 *   It contains zero hardware register addresses, DMA descriptors, or
 *   cryptographic details. Downstream L2 Runtime & L3 Applications must bind
 *   exclusively against this contract and verify ABI compatibility at startup.
 * ============================================================================= */

#ifndef V37_HAL_H
#define V37_HAL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#define V37_HAL_API __attribute__((visibility("default")))
#else
#define V37_HAL_API
#endif

/* ============================================================================
 * 1. Semantic ABI Versioning
 * ========================================================================== */
#define V37_HAL_ABI_MAJOR 2u
#define V37_HAL_ABI_MINOR 3u
#define V37_HAL_ABI_PACK(maj, min) \
    ((((uint32_t)(maj) & 0xFFFFu) << 16) | ((uint32_t)(min) & 0xFFFFu))
#define V37_HAL_ABI_VERSION V37_HAL_ABI_PACK(V37_HAL_ABI_MAJOR, V37_HAL_ABI_MINOR)

/* ============================================================================
 * 2. Standard Status & Error Codes (-1..-16 preserved cleanly from v2.2)
 * ========================================================================== */
/*
 * Fault & Recovery Contract:
 *   When execution fails with V37_HAL_ERR_EXEC_FAILED (-2) or V37_HAL_ERR_DMA_TIMEOUT (-10),
 *   the HAL automatically resets its in-flight HW/async state so callers do not need to close
 *   and reopen the session before issuing the next operation; v37_hal_get_last_status(handle)
 *   retains the error code until a subsequent operation completes.
 */
typedef enum {
    V37_HAL_OK                 = 0,
    V37_HAL_ERR_INVALID_ARG    = -1,
    V37_HAL_ERR_EXEC_FAILED    = -2,
    V37_HAL_ERR_SHORT_HEADER   = -3,
    V37_HAL_ERR_BAD_MAGIC      = -4,
    V37_HAL_ERR_BAD_TOC        = -5,
    V37_HAL_ERR_BAD_UCODE      = -6,
    V37_HAL_ERR_BAD_SCRM       = -7,
    V37_HAL_ERR_BAD_PAYLOAD    = -8,
    V37_HAL_ERR_ALIGN_128K     = -9,
    V37_HAL_ERR_DMA_TIMEOUT    = -10,
    V37_HAL_ERR_TRIAL_EXPIRED  = -11,
    V37_HAL_ERR_STAGE_OOB      = -12,
    V37_HAL_ERR_ABI_MISMATCH   = -13,
    V37_HAL_ERR_TOPO_MISMATCH  = -14,
    V37_HAL_ERR_UNSUPPORTED_OP = -15,
    V37_HAL_ERR_LICENSE_LIMIT  = -16,
    V37_HAL_ERR_CMA_OOM        = -17,
    V37_HAL_ERR_BUSY           = -18,
    V37_HAL_ERR_NO_JOB         = -19
} v37_hal_status_t;

/* ============================================================================
 * 3. Self-Describing Hardware Capability Bitmasks & Transformer Entitlements
 * ========================================================================== */
/* Compute & Quantization Capabilities (matches FPGA HW_FEAT_COMPUTE) */
#define V37_HAL_FEAT_COMPUTE_TL3_COMPACT  (1u << 0)
#define V37_HAL_FEAT_COMPUTE_I2_S         (1u << 1)
#define V37_HAL_FEAT_COMPUTE_I2_V_4       (1u << 2)
#define V37_HAL_FEAT_COMPUTE_I4_SYM       (1u << 3)
#define V37_HAL_FEAT_COMPUTE_U4_ASYM_A    (1u << 4)
#define V37_HAL_FEAT_COMPUTE_U4_ASYM_B    (1u << 5)
#define V37_HAL_FEAT_COMPUTE_TL3          (1u << 6)
#define V37_HAL_FEAT_COMPUTE_INT2         (1u << 7)
#define V37_HAL_FEAT_COMPUTE_DUAL_SCALE   (1u << 8)
#define V37_HAL_FEAT_COMPUTE_SILU         (1u << 9)
#define V37_HAL_FEAT_COMPUTE_SQRELU       (1u << 10)
#define V37_HAL_FEAT_COMPUTE_CONV2D       (1u << 11)
#define V37_HAL_FEAT_COMPUTE_MAXPOOL2D    (1u << 12)
#define V37_HAL_FEAT_COMPUTE_RES_FUSION   (1u << 13)
#define V37_HAL_FEAT_COMPUTE_DYN_QUANT    (1u << 14)
#define V37_HAL_FEAT_COMPUTE_EXT_INT8     (1u << 15)

/* Datapath & Memory Capabilities (matches FPGA HW_FEAT_DATAPATH) */
#define V37_HAL_FEAT_DATAPATH_3PASS       (1u << 0)
#define V37_HAL_FEAT_DATAPATH_CACHE       (1u << 1)
#define V37_HAL_FEAT_DATAPATH_MULTICH_DMA (1u << 2)
#define V37_HAL_FEAT_DATAPATH_BANK_SKEW   (1u << 3)
#define V37_HAL_FEAT_DATAPATH_CMA_STREAM  (1u << 4)
#define V37_HAL_FEAT_DATAPATH_UCODE_AUTO  (1u << 5)
#define V37_HAL_FEAT_DATAPATH_AUTO_TLAST  (1u << 6)
#define V37_HAL_FEAT_DATAPATH_UIO_IRQ     (1u << 7)
#define V37_HAL_FEAT_DATAPATH_VCU         (1u << 8)
#define V37_HAL_FEAT_DATAPATH_40BIT_DMA   (1u << 9)

/* Commercial Transformer SKU License Entitlement Feature Bits (v37.lic feature_mask) */
#define V37_HAL_LIC_FEAT_TERNARY          (1ULL << 0) /* Native 1.58-bit ternary modes (4/5/6/7) */
#define V37_HAL_LIC_FEAT_INT4_INT8        (1ULL << 1) /* INT4 / INT8 compatibility modes */
#define V37_HAL_LIC_FEAT_HIGH_MEM_64B     (1ULL << 2) /* >650MB high-address CMA weight pool */
#define V37_HAL_LIC_FEAT_ASYNC_3PASS      (1ULL << 3) /* Ping-Pong async & 3-Pass on-chip loop */
#define V37_HAL_LIC_FEAT_MULTI_MODEL      (1ULL << 4) /* Concurrent multi-model CMA residency */
#define V37_HAL_LIC_FEAT_CLOUD_SIGNED     (1ULL << 5) /* Cloud-signed production containers */
#define V37_HAL_LIC_FEAT_ALL              0x0000003FULL

/* ============================================================================
 * 4. Quantization Modes, Preload Flags & Launch Flags (ABI v2.3)
 * ========================================================================== */
typedef enum {
    V37_HAL_MODE_INT2        = 0,
    V37_HAL_MODE_I4_SYM      = 1,
    V37_HAL_MODE_U4_ASYM_A   = 2,
    V37_HAL_MODE_U4_ASYM_B   = 3,
    V37_HAL_MODE_I2_V_4      = 4,
    V37_HAL_MODE_I2_S        = 5,
    V37_HAL_MODE_TL3_COMPACT = 6,
    V37_HAL_MODE_TL3         = 7,
    V37_HAL_MODE_INT8_DIRECT = 8,
    V37_HAL_MODE_INT8_BLOCK  = 9
} v37_hal_mode_t;

#define V37_HAL_PRELOAD_RAW_PACKED   0u
#define V37_HAL_PRELOAD_GGUF_I2_S    (1u << 0)
#define V37_HAL_PRELOAD_NEGATE_SIGN  (1u << 1)

#define V37_HAL_LAUNCH_DEFAULT       0u
#define V37_HAL_LAUNCH_REUSE_ACT     (1u << 0)
#define V37_HAL_LAUNCH_DIRECT_CMA    (1u << 1)

/* ============================================================================
 * 5. Hardware Capability, CMA & Stage Introspection Descriptors
 * ========================================================================== */
typedef struct {
    uint32_t struct_size;    /* Caller must set sizeof(v37_hal_caps_t) */
    uint32_t arch_id;        /* Hardware architecture family (0x37 for V37) */
    uint32_t magic;          /* Hardware verification tag */
    uint32_t topoword;       /* Packed hardware topology descriptor */
    uint32_t lanes;          /* Decoded active compute lanes */
    uint32_t pe_per_lane;    /* Decoded PEs per lane */
    uint32_t block_size;     /* Decoded default block quantization size */
    uint32_t dma_channels;   /* Decoded physical weight DMA channels */
    uint32_t feat_compute;   /* Bitmask of V37_HAL_FEAT_COMPUTE_* */
    uint32_t feat_datapath;  /* Bitmask of V37_HAL_FEAT_DATAPATH_* */
    uint32_t mem_config;     /* Encoded on-chip SRAM configuration */
    uint32_t version_info;   /* RTL architecture version word */
    uint32_t is_simulated;   /* 1 if running on software emulator / fallback, 0 on HW */
    uint32_t reserved[4];
} v37_hal_caps_t;

typedef struct {
    uint32_t stage_idx;
    uint32_t act_in_bytes;
    uint32_t s2mm_out_bytes;
    uint32_t weight_ch_bytes;
    uint32_t weight_cma_off;
} v37_hal_stage_info_t;

typedef struct {
    uint32_t struct_size;      /* Caller must set sizeof(v37_hal_stage_info_ex_t) */
    uint32_t stage_idx;
    uint32_t act_in_bytes;
    uint32_t s2mm_out_bytes;
    uint64_t weight_ch_bytes;
    uint64_t weight_cma_off;
    uint32_t reserved[4];
} v37_hal_stage_info_ex_t;

typedef struct {
    uint32_t struct_size;      /* Caller must set sizeof(v37_hal_cma_info_t) */
    uint32_t is_40bit_dma;     /* 1 if hardware advertises >32-bit DMA addressing */
    uint32_t is_high_mem;      /* 1 if mapped contiguous pool extends above 4GB */
    uint32_t uio_irq_active;   /* 1 if interrupt-driven wait device is active */
    uint64_t total_bytes;      /* Total usable DMA-accessible CMA bytes */
    uint64_t free_bytes;       /* Remaining allocatable bytes in pool */
    uint64_t used_weight_bytes;/* Bytes currently held by active session weights */
    uint32_t max_slots;        /* Maximum direct weight slots per session */
    uint32_t reserved[3];
} v37_hal_cma_info_t;

typedef struct {
    uint32_t struct_size;      /* Caller must set sizeof(v37_hal_async_result_t) */
    uint32_t out_words;        /* Number of 32-bit output elements valid in data */
    int32_t  hw_bias;          /* Zero-point correction term required by post-scale */
    uint32_t io_slot;          /* Active Ping-Pong I/O buffer slot index (0 or 1) */
    const int32_t* data;       /* Zero-copy pointer to session CMA output slot */
    double   elapsed_ms;       /* Measured hardware/emulated execution duration */
    uint32_t reserved[2];
} v37_hal_async_result_t;

typedef struct {
    uint32_t struct_size;      /* Caller must set sizeof(v37_hal_entitlements_t) */
    uint32_t valid;            /* 1 if active license / POC trial is valid, 0 if invalid */
    uint32_t is_permanent;     /* 1 if permanent commercial license, 0 if trial/POC */
    uint32_t lic_ver;          /* 0=POC_TRIAL, 1=legacy v1, 2=commercial v2 */
    uint32_t uptime_limit_min; /* >0 if per-run trial uptime limit applies */
    uint32_t expire_yyyymmdd;  /* 0 if unlimited calendar lifetime, else YYYYMMDD */
    uint64_t feature_mask;     /* Bitmask of V37_HAL_LIC_FEAT_* */
    uint32_t allow_vcu;        /* 1 if VCU bitstream allowed, 0 if compute-only SKU */
    uint32_t vcu_max_ch;       /* Max VCU hardware channels, 0=unlimited */
    uint32_t vcu_max_res;      /* Max video height in px, 0=unlimited */
    uint32_t max_models;       /* Max concurrent resident CMA sessions, 0=unlimited */
    uint32_t max_cma_mb;       /* Max resident CMA weight pool in MB, 0=unlimited */
    uint32_t max_infer_hz;     /* Max whole-graph executions/sec, 0=unlimited */
    char     sku[32];          /* NUL-terminated SKU identifier */
    uint32_t reserved[4];
} v37_hal_entitlements_t;

/* ============================================================================
 * 6. ABI Version & Hardware Capability Probing APIs (v2.2+)
 * ========================================================================== */
V37_HAL_API uint32_t v37_hal_get_abi_version(void);
V37_HAL_API int      v37_hal_check_abi(uint32_t caller_abi_ver);

/* Probe hardware capabilities before loading any container (caller sets struct_size) */
V37_HAL_API int      v37_hal_probe_caps(v37_hal_caps_t* out_caps);

/* Query capabilities associated with an opened session handle */
V37_HAL_API int      v37_hal_get_caps(void* handle, v37_hal_caps_t* out_caps);

/* Query whether all bits in (compute_mask, datapath_mask) are supported (1=yes, 0=no, <0=err) */
V37_HAL_API int      v37_hal_supports_feature(void* handle, uint32_t compute_mask, uint32_t datapath_mask);

/* ============================================================================
 * 7. Zero-Copy CMA Container Session & Execution Primitives (v2.2+)
 * ========================================================================== */
V37_HAL_API void*          v37_hal_open(const char* model_path, const char* cma_dev);
V37_HAL_API void           v37_hal_close(void* handle);
V37_HAL_API int            v37_hal_get_last_status(void* handle);
V37_HAL_API int            v37_hal_num_stages(void* handle);
V37_HAL_API int            v37_hal_get_stage_info(void* handle, uint32_t stage_idx, v37_hal_stage_info_t* out_info);
V37_HAL_API uint8_t*       v37_hal_get_input_buffer(void* handle, size_t* out_capacity_bytes);
V37_HAL_API const int32_t* v37_hal_get_output_buffer(void* handle, size_t* out_capacity_words);

V37_HAL_API int            v37_hal_execute_graph_raw(void* handle, const uint8_t* act_in, size_t act_bytes,
                                         int32_t* raw_out_i32, size_t max_out_words, double* out_infer_ms);
V37_HAL_API int            v37_hal_execute_stage_raw(void* handle, uint32_t stage_idx, const uint8_t* act_in, size_t act_bytes,
                                         int32_t* raw_out_i32, size_t max_out_words, double* out_infer_ms);

V37_HAL_API int            v37_hal_verify_container(const char* path, int* out_tensors, int* out_align_errors,
                                        int* out_scrambled, int* out_mode);

V37_HAL_API int            v37_hal_query_board_dna(char* out_buf, size_t buf_len);
V37_HAL_API int            v37_hal_query_license_summary(char* out_buf, size_t buf_len);
V37_HAL_API int            v37_hal_query_entitlements(v37_hal_entitlements_t* out_ent);

/* ============================================================================
 * 8. High-Speed Direct Multi-Slot & Ping-Pong Async LLM Primitives (ABI v2.3)
 * ========================================================================== */
V37_HAL_API int            v37_hal_get_stage_info_ex(void* handle, uint32_t stage_idx, v37_hal_stage_info_ex_t* out_info);
V37_HAL_API int            v37_hal_get_cma_info(void* handle, v37_hal_cma_info_t* out_info);

/* Open a direct weight-slot session without requiring a static container graph */
V37_HAL_API void*          v37_hal_open_direct(const char* cma_dev);

/* Program hardware instruction sequence, token cycle reset & layout toggles */
V37_HAL_API int            v37_hal_load_microcode(void* handle, const uint32_t* ucode_words, uint32_t num_insts);
V37_HAL_API int            v37_hal_start_token(void* handle);
V37_HAL_API int            v37_hal_set_bank_skew(void* handle, int enable);
V37_HAL_API int            v37_hal_set_block_size_sel(void* handle, uint32_t blk_size_sel);

/* Session multi-slot CMA weight residency management */
V37_HAL_API int            v37_hal_slot_reset(void* handle);
V37_HAL_API int            v37_hal_slot_free(void* handle, uint32_t slot_id);
V37_HAL_API int            v37_hal_slot_preload(void* handle, uint32_t slot_id, const uint8_t* data, size_t size_bytes,
                                                uint32_t mode, uint32_t k_dim, uint32_t preload_flags);
V37_HAL_API int            v37_hal_slot_preload_fused_qkv(void* handle, uint32_t fused_slot_id,
                                                          const uint8_t* q_data, const uint8_t* k_data, const uint8_t* v_data,
                                                          uint32_t q_dim, uint32_t k_dim, uint32_t v_dim,
                                                          uint32_t hidden_dim, uint32_t mode);
V37_HAL_API int            v37_hal_slot_preload_fused_gate_up(void* handle, uint32_t fused_slot_id,
                                                              const uint8_t* gate_data, const uint8_t* up_data,
                                                              uint32_t ffn_dim, uint32_t hidden_dim, uint32_t mode);
V37_HAL_API int            v37_hal_slot_preload_fused_gate_up_slots(void* handle, uint32_t gate_slot_id, uint32_t up_slot_id,
                                                                    uint32_t fused_slot_id,
                                                                    uint32_t ffn_dim, uint32_t hidden_dim, uint32_t mode);
V37_HAL_API int            v37_hal_slot_is_loaded(void* handle, uint32_t slot_id);

/* Ping-Pong Zero-Copy I/O Slot Management (slot 0 / 1) */
V37_HAL_API int            v37_hal_set_active_io_slot(void* handle, uint32_t io_slot);
V37_HAL_API int            v37_hal_get_active_io_slot(void* handle);
V37_HAL_API int8_t*        v37_hal_get_io_input_buffer(void* handle, uint32_t io_slot, size_t* out_capacity_bytes);
V37_HAL_API const int32_t* v37_hal_get_io_output_buffer(void* handle, uint32_t io_slot, size_t* out_capacity_words);

/* Non-blocking async launch, completion poll, harvest & synchronous linear helper */
V37_HAL_API int            v37_hal_launch_linear_async(void* handle, const int8_t* x_int8, uint32_t slot_id,
                                                       uint32_t m_dim, uint32_t k_dim, uint32_t mode, uint32_t launch_flags);
V37_HAL_API int            v37_hal_launch_qkv_fused(void* handle, const int8_t* x_int8, uint32_t fused_slot_id,
                                                    uint32_t q_dim, uint32_t k_dim, uint32_t v_dim,
                                                    uint32_t hidden_dim, uint32_t mode, uint32_t launch_flags);
V37_HAL_API int            v37_hal_launch_ffn_3pass(void* handle, const int8_t* x_int8, uint32_t fused_3pass_slot_id,
                                                    uint32_t hidden_dim, uint32_t ffn_dim,
                                                    uint32_t mode, uint32_t launch_flags);
/* Non-blocking async completion check: returns 1 when done/idle or after fault recovery, 0 if still running, <0 on invalid arg. */
V37_HAL_API int            v37_hal_check_async_done(void* handle);
/* Harvests async job result and clears in-flight state; on -2 or -10 fault, session remains reusable for subsequent calls. */
V37_HAL_API int            v37_hal_wait_async(void* handle, v37_hal_async_result_t* out_result);
V37_HAL_API int            v37_hal_compute_linear_raw(void* handle, const int8_t* x_int8, uint32_t slot_id,
                                                      uint32_t m_dim, uint32_t k_dim, uint32_t mode, uint32_t launch_flags,
                                                      int32_t* out_i32, size_t max_out_words, int32_t* out_hw_bias);

#ifdef __cplusplus
}
#endif

#endif /* V37_HAL_H */
