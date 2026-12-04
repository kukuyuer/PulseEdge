/* Copyright (c) 2026 PulseEdge Project. All rights reserved. */
/* Commercial Licensing Contact: jeremmymacaullay@sohu.com */
/* SPDX-License-Identifier: BSD-3-Clause */
/* Note: Hardware RTL, bitstreams, and precompiled binaries are excluded and licensed under Part 2 Evaluation EULA. */

/* =============================================================================
 * Project Name : V37 Container Header Specification (PUBLIC CONTRACT HEADER)
 * File Name    : v37_container_spec.h
 * Description  : Pure C11 & C++17 Compatible 64-Byte Public .v37p Container
 *                Header & Hardware Topology Fingerprint Contract (Format v4/v5).
 *                Contains zero internal microcode bitfields or crypto secrets.
 * ============================================================================= */

#ifndef V37_CONTAINER_SPEC_H
#define V37_CONTAINER_SPEC_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define V37P_MAGIC_U32      0x50373356u /* Little-endian 'V37P' */
#define V37H_TOPO_MAGIC_U32 0x56333748u /* Topology fingerprint tag 'V37H' */
#define V37P_HEADER_BYTES   64u

#pragma pack(push, 1)

/* Embedded 12-byte hardware topology fingerprint inside 64-byte .v37p header (offset 44..55) */
typedef struct {
    uint8_t  lanes;          /* Active compute lanes (e.g. 4) */
    uint8_t  pe_per_lane;    /* PEs per lane (e.g. 64, 128) */
    uint16_t block_size;     /* Quantization block size (e.g. 128) */
    uint8_t  dma_channels;   /* Weight DMA channels (e.g. 1, 2, 4) */
    uint8_t  is_prescaled;   /* 1 if embedding/scales pre-folded offline */
    uint8_t  blk_sel_hint;   /* Block-size selector hint */
    uint8_t  emb_out_types;  /* Packed base tensor type hint */
    uint32_t hw_magic;       /* V37H_TOPO_MAGIC_U32 (0x56333748) when valid */
} v37p_hw_fingerprint_t;

/* Public 64-byte .v37p container file header (Format v4 / v5) */
typedef struct {
    char                  magic[4];         /* "V37P" */
    uint32_t              version;          /* Container format version (4 or 5) */
    uint32_t              n_tensors;        /* Number of tensor entries in TOC */
    uint32_t              pack_mode;        /* Primary quantization mode (0..9) */
    uint32_t              n_ucode_insts;    /* Opaque instruction count */
    uint64_t              ucode_offset;     /* Opaque instruction section offset */
    uint64_t              vocab_offset;     /* Embedded vocabulary section offset (v4+) */
    uint64_t              vocab_bytes;      /* Embedded vocabulary byte length (v4+) */
    v37p_hw_fingerprint_t fingerprint;      /* Hardware topology guard (v4+) */
    uint32_t              layout_stride;    /* Public alignment stride metadata (v5+) */
    uint32_t              layout_flags;     /* Public layout feature flags (v5+) */
} v37p_public_header_t;

#pragma pack(pop)

#ifdef __cplusplus
static_assert(sizeof(v37p_hw_fingerprint_t) == 12, "v37p_hw_fingerprint_t must be 12 bytes");
static_assert(sizeof(v37p_public_header_t) == 64, "v37p_public_header_t must be 64 bytes");
#else
_Static_assert(sizeof(v37p_hw_fingerprint_t) == 12, "v37p_hw_fingerprint_t must be 12 bytes");
_Static_assert(sizeof(v37p_public_header_t) == 64, "v37p_public_header_t must be 64 bytes");
#endif

#ifdef __cplusplus
}
#endif

#endif /* V37_CONTAINER_SPEC_H */
