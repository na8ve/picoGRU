/* ============================================================================
 * picoGRU — Bare-Metal Zero-Malloc ANSI C99 Runtime (Apache-2.0)
 *
 * Baseline portable scalar INT8 runtime for microcontrollers from 1 KB SRAM
 * (TI MSPM0C1104) up to 512 KB SRAM (STM32U585, ESP32-S3, Cortex-M, RISC-V).
 *
 * Supported model families (ABI v1):
 *   1. Byte-Level / Token Autoregressive LM (V=64..2048, tied embeddings,
 *      zero-logit-buffer streaming argmax & deterministic Top-K LFSR sampling)
 *   2. Intent / Protocol Sequence Classifier (discrete tokens + user-line p_max)
 *   3. Continuous Multi-Channel Sensor Streaming (T=1 ringless + L1 drift)
 *
 * Zero heap allocation, zero <math.h>, zero floating-point in the hot path,
 * provably bounded int16 Q13 recurrent state (|h| <= 32,512).
 *
 * For silicon-tuned SIMD/DSP/PIE/QS_MAC kernels, packed INT4 & mixed-precision
 * INT4/INT8, DMA ping-pong codegen, and hardware-aware QAT calibration, see
 * the commercial na8ve-SDK compiler.
 *
 * Usage:
 *   In exactly ONE .c file:
 *     #define PICOGRU_MCU_IMPLEMENTATION
 *     #include "picogru_mcu.h"
 *
 *   The model blob must start on a 4-byte boundary (n8_mgru_init_from_blob
 *   returns N8_MGRU_ERR_ALIGN otherwise): declare a model array as
 *     static const uint8_t blob[] __attribute__((aligned(4))) = { ... };
 *
 * Must-fail verification controls:
 *   -DMGRU_CTRL_ZERO_STATE=1   zero recurrent state every step
 *   -DMGRU_CTRL_NO_POOL=1      disable p_max pooling contribution
 *
 * SPDX-License-Identifier: Apache-2.0
 * ============================================================================ */
#ifndef PICOGRU_MCU_H
#define PICOGRU_MCU_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define N8_MGRU_ABI_VERSION          (1u)
#define N8_MGRU_MAGIC_0              ((uint8_t)'M')
#define N8_MGRU_MAGIC_1              ((uint8_t)'G')
#define N8_MGRU_MAGIC_2              ((uint8_t)'R')
#define N8_MGRU_MAGIC_3              ((uint8_t)'U')
#define N8_MGRU_HEADER_BYTES         (64u)
#define N8_MGRU_MAX_LAYERS           (6u)

/* Feature flags in 64-byte .mgru header */
#define N8_MGRU_FLAG_CONTINUOUS          (1u << 0)  /* Continuous Q5 sensor vector input */
#define N8_MGRU_FLAG_TOKEN_INPUT         (1u << 1)  /* Discrete vocab embedding lookup */
#define N8_MGRU_FLAG_MAX_POOL            (1u << 2)  /* uint8 Q5 ReLU(h_last) max-pooling */
#define N8_MGRU_FLAG_FUSED_WZH           (1u << 3)  /* Interleaved [2*d_h, d_in] Wz/Wh */
#define N8_MGRU_FLAG_LUT256              (1u << 4)  /* 256-entry Q8 sigmoid LUT (else 64) */
#define N8_MGRU_FLAG_DRIFT_HEAD          (1u << 5)  /* Optional normal-state L1 drift ref */
#define N8_MGRU_FLAG_XIP_FLASH           (1u << 6)  /* Const weights executed from Flash */
#define N8_MGRU_FLAG_UID_LOCKED          (1u << 7)  /* Encrypted MCU-UID envelope */
#define N8_MGRU_FLAG_AUTOREGRESSIVE_TIED (1u << 8)  /* Tied embedding byte/token LM head */
#define N8_MGRU_FLAG_PACKED_INT4         (1u << 9)  /* Pro-SDK packed INT4 layer weights */
#define N8_MGRU_FLAG_MIXED_INT4_INT8     (1u << 10) /* Pro-SDK mixed INT4/INT8 layers */
#define N8_MGRU_FLAG_QS_LUT_OPTIMIZED    (1u << 11) /* Pro-SDK Cortex-M0+ QS_MAC tuned */

typedef enum {
    N8_MGRU_OK               = 0,
    N8_MGRU_ERR_NULL         = -1,
    N8_MGRU_ERR_MAGIC        = -2,
    N8_MGRU_ERR_VERSION      = -3,
    N8_MGRU_ERR_CRC          = -4,
    N8_MGRU_ERR_SHAPE        = -5,
    N8_MGRU_ERR_BUFFER_SIZE  = -6,
    N8_MGRU_ERR_RANGE        = -7,
    N8_MGRU_ERR_PRO_FEATURE  = -8, /* Blob requires na8ve-SDK Pro silicon runtime (INT4/mixed) */
    N8_MGRU_ERR_ALIGN        = -9  /* Blob not 4-byte aligned: its int16/uint16 tables are read in place */
} n8_mgru_status_t;

/* Fixed 64-byte little-endian header */
typedef struct {
    uint8_t  magic[4];
    uint8_t  version;
    uint8_t  tier;
    uint16_t crc16;
    uint32_t payload_bytes;
    uint32_t flags;
    uint16_t vocab_size;
    uint16_t d_in;
    uint16_t d_h;
    uint8_t  num_layers;
    uint8_t  num_classes;
    uint16_t lut_entries;
    uint16_t sku_mask;
    uint32_t watermark_id;
    uint8_t  model_id[24];
    uint8_t  reserved[8];
} n8_mgru_blob_header_t;

typedef struct {
    uint16_t        d_in;
    uint16_t        d_h;
    const int8_t   *wz;
    const uint8_t  *mz;
    const uint8_t  *kz;
    const int16_t  *bz;
    const int8_t   *wh;
    const uint8_t  *mh;
    const uint8_t  *kh;
    const int16_t  *bh;
    const int8_t   *w_fused;
} n8_mgru_layer_t;

typedef struct {
    uint32_t        flags;
    uint16_t        vocab_size;
    uint16_t        d_in;
    uint16_t        d_h;
    uint8_t         num_layers;
    uint8_t         num_classes;
    uint16_t        lut_entries;
    const uint16_t *sig_lut;
    const int8_t   *embed_x0;
    const int16_t  *in_mean_q8;
    const int16_t  *in_inv_q8;
    n8_mgru_layer_t layers[N8_MGRU_MAX_LAYERS];
    const int8_t   *head_w;
    const uint8_t  *head_m;
    const int32_t  *head_b;
    const int16_t  *lm_bias;       /* Optional [vocab_size] int16 bias for tied LM head */
    const int16_t  *drift_ref_q5;
    uint32_t        watermark_id;
    const char     *model_id;
} n8_mgru_model_t;

typedef struct {
    int16_t  *h_state;             /* Caller buffer: num_layers * d_h int16 (Q13) */
    uint8_t  *p_max;               /* Caller buffer: d_h uint8 (Q5), NULL if unused */
    int8_t   *scratch_a;           /* Caller buffer: max(d_in, d_h) int8 */
    int8_t   *scratch_b;           /* Caller buffer: max(d_in, d_h) int8 */
    uint32_t  step_count;
    uint32_t  rng_state;           /* Optional LFSR/xorshift state for Top-K sampling */
    uint8_t   saturated;
} n8_mgru_state_t;

typedef struct {
    uint8_t  predicted_class;
    int32_t  winning_score;
    int32_t  runner_up_score;
    int32_t  margin;
    uint32_t drift_l1_q5;
    uint32_t state_checksum;
} n8_mgru_result_t;

typedef struct {
    uint16_t next_token;
    int32_t  best_logit;
    int32_t  second_logit;
    uint32_t state_checksum;
} n8_mgru_lm_result_t;

static inline size_t n8_mgru_state_i16_len(const n8_mgru_model_t *m) {
    return (size_t)m->num_layers * (size_t)m->d_h;
}

static inline size_t n8_mgru_scratch_i8_len(const n8_mgru_model_t *m) {
    return (m->d_in > m->d_h) ? (size_t)m->d_in : (size_t)m->d_h;
}

static inline size_t n8_mgru_runtime_sram_bytes(const n8_mgru_model_t *m) {
    size_t h_bytes = n8_mgru_state_i16_len(m) * sizeof(int16_t);
    size_t p_bytes = (m->flags & N8_MGRU_FLAG_MAX_POOL) ? (size_t)m->d_h : 0u;
    size_t s_bytes = 2u * n8_mgru_scratch_i8_len(m);
    return h_bytes + p_bytes + s_bytes + sizeof(n8_mgru_state_t);
}

/* Core integrity & initialization */
uint16_t         n8_mgru_crc16_modbus(const uint8_t *data, size_t len);
uint32_t         n8_mgru_fletcher32(const uint8_t *data, size_t len);
n8_mgru_status_t n8_mgru_parse_header(const uint8_t *blob, size_t blob_len, n8_mgru_blob_header_t *out_hdr);
n8_mgru_status_t n8_mgru_init_from_blob(const uint8_t *blob, size_t blob_len, n8_mgru_model_t *out_model);
n8_mgru_status_t n8_mgru_state_reset(const n8_mgru_model_t *m, n8_mgru_state_t *st);
uint32_t         n8_mgru_state_checksum(const n8_mgru_model_t *m, const n8_mgru_state_t *st);

/* Continuous sensor streaming */
n8_mgru_status_t n8_mgru_quantize_input_q8(const n8_mgru_model_t *m, const int32_t *sample_q8, int8_t *out_q5);
n8_mgru_status_t n8_mgru_step_continuous(const n8_mgru_model_t *m, n8_mgru_state_t *st, const int8_t *input_q5, uint8_t pool_enable);

/* Discrete token / byte stepping */
n8_mgru_status_t n8_mgru_step_token(const n8_mgru_model_t *m, n8_mgru_state_t *st, uint16_t token_id, uint8_t pool_enable);

/* Classification & drift readout */
n8_mgru_status_t n8_mgru_classify(const n8_mgru_model_t *m, const n8_mgru_state_t *st, int32_t *out_scores, n8_mgru_result_t *out_res);

/* Zero-logit-buffer autoregressive Byte/Token LM decoding (O(1) SRAM: 0 logit buffer) */
n8_mgru_status_t n8_mgru_lm_next_token(const n8_mgru_model_t *m, const n8_mgru_state_t *st, n8_mgru_lm_result_t *out_lm);
n8_mgru_status_t n8_mgru_lm_sample_topk(const n8_mgru_model_t *m, n8_mgru_state_t *st, uint8_t top_k, n8_mgru_lm_result_t *out_lm);

#ifdef __cplusplus
}
#endif

/* ============================================================================
 * Portable Scalar C99 Baseline Implementation
 * ============================================================================ */
#ifdef PICOGRU_MCU_IMPLEMENTATION

static inline int32_t n8_mgru_rsh(int32_t val, uint8_t shift) {
    if (shift == 0u) {
        return val;
    }
    int32_t half = (int32_t)((uint32_t)1u << (shift - 1u));
    int64_t sum = (int64_t)val + (int64_t)half;
    return (int32_t)(sum >> shift);
}

static inline int8_t n8_mgru_clamp_i8(int32_t v) {
    if (v > 127) { return 127; }
    if (v < -127) { return -127; }
    return (int8_t)v;
}

static inline int32_t n8_mgru_dot_i8_scalar(const int8_t *w, const int8_t *x, uint16_t len) {
    int32_t acc = 0;
    for (uint16_t i = 0u; i < len; ++i) {
        acc += (int32_t)w[i] * (int32_t)x[i];
    }
    return acc;
}

static inline int32_t n8_mgru_dot_i8_u8_scalar(const int8_t *w, const uint8_t *x, uint16_t len) {
    int32_t acc = 0;
    for (uint16_t i = 0u; i < len; ++i) {
        acc += (int32_t)w[i] * (int32_t)x[i];
    }
    return acc;
}

static inline uint16_t n8_mgru_read_u16le(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline uint32_t n8_mgru_read_u32le(const uint8_t *p) {
    return ((uint32_t)p[0]) | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline size_t n8_mgru_align4(size_t n) {
    return (n + 3u) & ~(size_t)3u;
}

static inline uint32_t n8_mgru_xorshift32(uint32_t *s) {
    uint32_t x = (*s == 0u) ? 0x6E38A5C3u : *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

uint16_t n8_mgru_crc16_modbus(const uint8_t *data, size_t len) {
    uint16_t crc = 0xFFFFu;
    for (size_t i = 0u; i < len; ++i) {
        crc ^= (uint16_t)data[i];
        for (uint8_t b = 0u; b < 8u; ++b) {
            if ((crc & 1u) != 0u) {
                crc = (uint16_t)((crc >> 1) ^ 0xA001u);
            } else {
                crc = (uint16_t)(crc >> 1);
            }
        }
    }
    return crc;
}

uint32_t n8_mgru_fletcher32(const uint8_t *data, size_t len) {
    uint32_t s1 = 0u;
    uint32_t s2 = 0u;
    for (size_t i = 0u; i < len; ++i) {
        s1 = (s1 + (uint32_t)data[i]);
        s2 = (s2 + s1);
    }
    return ((s2 << 16) ^ s1);
}

n8_mgru_status_t n8_mgru_parse_header(
    const uint8_t *blob,
    size_t blob_len,
    n8_mgru_blob_header_t *out_hdr)
{
    if (blob == NULL || out_hdr == NULL) {
        return N8_MGRU_ERR_NULL;
    }
    if (blob_len < N8_MGRU_HEADER_BYTES) {
        return N8_MGRU_ERR_BUFFER_SIZE;
    }
    if (blob[0] != N8_MGRU_MAGIC_0 || blob[1] != N8_MGRU_MAGIC_1 ||
        blob[2] != N8_MGRU_MAGIC_2 || blob[3] != N8_MGRU_MAGIC_3) {
        return N8_MGRU_ERR_MAGIC;
    }
    if (blob[4] != N8_MGRU_ABI_VERSION) {
        return N8_MGRU_ERR_VERSION;
    }
    memset(out_hdr, 0, sizeof(*out_hdr));
    memcpy(out_hdr->magic, blob, 4u);
    out_hdr->version       = blob[4];
    out_hdr->tier          = blob[5];
    out_hdr->crc16         = n8_mgru_read_u16le(blob + 6u);
    out_hdr->payload_bytes = n8_mgru_read_u32le(blob + 8u);
    out_hdr->flags         = n8_mgru_read_u32le(blob + 12u);
    out_hdr->vocab_size    = n8_mgru_read_u16le(blob + 16u);
    out_hdr->d_in          = n8_mgru_read_u16le(blob + 18u);
    out_hdr->d_h           = n8_mgru_read_u16le(blob + 20u);
    out_hdr->num_layers    = blob[22];
    out_hdr->num_classes   = blob[23];
    out_hdr->lut_entries   = n8_mgru_read_u16le(blob + 24u);
    out_hdr->sku_mask      = n8_mgru_read_u16le(blob + 26u);
    out_hdr->watermark_id  = n8_mgru_read_u32le(blob + 28u);
    memcpy(out_hdr->model_id, blob + 32u, 24u);
    memcpy(out_hdr->reserved, blob + 56u, 8u);

    if ((size_t)out_hdr->payload_bytes + N8_MGRU_HEADER_BYTES > blob_len) {
        return N8_MGRU_ERR_BUFFER_SIZE;
    }
    if (n8_mgru_crc16_modbus(blob + N8_MGRU_HEADER_BYTES, out_hdr->payload_bytes) != out_hdr->crc16) {
        return N8_MGRU_ERR_CRC;
    }
    if (out_hdr->num_layers == 0u || out_hdr->num_layers > N8_MGRU_MAX_LAYERS ||
        out_hdr->d_in == 0u || out_hdr->d_h == 0u ||
        (out_hdr->lut_entries != 64u && out_hdr->lut_entries != 256u)) {
        return N8_MGRU_ERR_SHAPE;
    }
    return N8_MGRU_OK;
}

n8_mgru_status_t n8_mgru_init_from_blob(
    const uint8_t *blob,
    size_t blob_len,
    n8_mgru_model_t *out_model)
{
    if (blob == NULL || out_model == NULL) {
        return N8_MGRU_ERR_NULL;
    }
    /* The model's int16/uint16 tables are read in place, and an unaligned halfword load
     * faults on Cortex-M0/M0+. Declare the array with __attribute__((aligned(4))). */
    if (((uintptr_t)(const void *)blob & 3u) != 0u) {
        return N8_MGRU_ERR_ALIGN;
    }
    n8_mgru_blob_header_t hdr;
    n8_mgru_status_t st = n8_mgru_parse_header(blob, blob_len, &hdr);
    if (st != N8_MGRU_OK) {
        return st;
    }
    /* Open baseline runtime is uniform INT8 scalar; INT4/mixed blobs require na8ve-SDK Pro */
    if ((hdr.flags & (N8_MGRU_FLAG_PACKED_INT4 | N8_MGRU_FLAG_MIXED_INT4_INT8)) != 0u) {
        return N8_MGRU_ERR_PRO_FEATURE;
    }

    memset(out_model, 0, sizeof(*out_model));
    out_model->flags        = hdr.flags;
    out_model->vocab_size   = hdr.vocab_size;
    out_model->d_in         = hdr.d_in;
    out_model->d_h          = hdr.d_h;
    out_model->num_layers   = hdr.num_layers;
    out_model->num_classes  = hdr.num_classes;
    out_model->lut_entries  = hdr.lut_entries;
    out_model->watermark_id = hdr.watermark_id;
    out_model->model_id     = (const char *)(blob + 32u);

    const uint8_t *p = blob + N8_MGRU_HEADER_BYTES;
    size_t off = 0u;
    size_t end = (size_t)hdr.payload_bytes;

    /* 1. Sigmoid Q8 LUT */
    size_t lut_sz = n8_mgru_align4((size_t)hdr.lut_entries * sizeof(uint16_t));
    if (off + lut_sz > end) { return N8_MGRU_ERR_BUFFER_SIZE; }
    out_model->sig_lut = (const uint16_t *)(const void *)(p + off);
    off += lut_sz;

    /* 2. Embedding table or continuous normalization stats */
    if ((hdr.flags & N8_MGRU_FLAG_TOKEN_INPUT) != 0u) {
        if (hdr.vocab_size == 0u) { return N8_MGRU_ERR_SHAPE; }
        size_t emb_sz = n8_mgru_align4((size_t)hdr.vocab_size * (size_t)hdr.d_in);
        if (off + emb_sz > end) { return N8_MGRU_ERR_BUFFER_SIZE; }
        out_model->embed_x0 = (const int8_t *)(p + off);
        off += emb_sz;
    } else {
        size_t stat_sz = n8_mgru_align4((size_t)hdr.d_in * sizeof(int16_t));
        if (off + 2u * stat_sz > end) { return N8_MGRU_ERR_BUFFER_SIZE; }
        out_model->in_mean_q8 = (const int16_t *)(const void *)(p + off); off += stat_sz;
        out_model->in_inv_q8  = (const int16_t *)(const void *)(p + off); off += stat_sz;
    }

    /* 3. Per-layer weights, scales, biases */
    for (uint8_t l = 0u; l < hdr.num_layers; ++l) {
        uint16_t l_in = (l == 0u) ? hdr.d_in : hdr.d_h;
        uint16_t l_h  = hdr.d_h;
        n8_mgru_layer_t *ly = &out_model->layers[l];
        ly->d_in = l_in;
        ly->d_h  = l_h;

        size_t m_sz = n8_mgru_align4((size_t)l_h);
        size_t b_sz = n8_mgru_align4((size_t)l_h * sizeof(int16_t));
        if ((hdr.flags & N8_MGRU_FLAG_FUSED_WZH) != 0u) {
            size_t wf_sz = n8_mgru_align4((size_t)2u * (size_t)l_h * (size_t)l_in);
            if (off + wf_sz + 4u * m_sz + 2u * b_sz > end) { return N8_MGRU_ERR_BUFFER_SIZE; }
            ly->w_fused = (const int8_t *)(p + off); off += wf_sz;
            ly->mz = p + off; off += m_sz;
            ly->kz = p + off; off += m_sz;
            ly->bz = (const int16_t *)(const void *)(p + off); off += b_sz;
            ly->mh = p + off; off += m_sz;
            ly->kh = p + off; off += m_sz;
            ly->bh = (const int16_t *)(const void *)(p + off); off += b_sz;
        } else {
            size_t w_sz = n8_mgru_align4((size_t)l_h * (size_t)l_in);
            if (off + 2u * w_sz + 4u * m_sz + 2u * b_sz > end) { return N8_MGRU_ERR_BUFFER_SIZE; }
            ly->wz = (const int8_t *)(p + off); off += w_sz;
            ly->mz = p + off; off += m_sz;
            ly->kz = p + off; off += m_sz;
            ly->bz = (const int16_t *)(const void *)(p + off); off += b_sz;
            ly->wh = (const int8_t *)(p + off); off += w_sz;
            ly->mh = p + off; off += m_sz;
            ly->kh = p + off; off += m_sz;
            ly->bh = (const int16_t *)(const void *)(p + off); off += b_sz;
        }
    }

    /* 4. Output head: tied autoregressive LM OR linear classifier */
    if ((hdr.flags & N8_MGRU_FLAG_AUTOREGRESSIVE_TIED) != 0u) {
        if ((hdr.flags & N8_MGRU_FLAG_TOKEN_INPUT) == 0u || hdr.d_in != hdr.d_h) {
            return N8_MGRU_ERR_SHAPE;
        }
        size_t lb_sz = n8_mgru_align4((size_t)hdr.vocab_size * sizeof(int16_t));
        if (off + lb_sz == end) {
            out_model->lm_bias = (const int16_t *)(const void *)(p + off);
            off += lb_sz;
        }
    } else {
        if (hdr.num_classes == 0u) { return N8_MGRU_ERR_SHAPE; }
        size_t hw_sz = n8_mgru_align4((size_t)hdr.num_classes * (size_t)hdr.d_h);
        size_t hm_sz = n8_mgru_align4((size_t)hdr.num_classes);
        size_t hb_sz = n8_mgru_align4((size_t)hdr.num_classes * sizeof(int32_t));
        if (off + hw_sz + hm_sz + hb_sz > end) { return N8_MGRU_ERR_BUFFER_SIZE; }
        out_model->head_w = (const int8_t *)(p + off); off += hw_sz;
        out_model->head_m = p + off; off += hm_sz;
        out_model->head_b = (const int32_t *)(const void *)(p + off); off += hb_sz;
    }

    /* 5. Optional normal-state drift centroid */
    if ((hdr.flags & N8_MGRU_FLAG_DRIFT_HEAD) != 0u) {
        size_t dr_sz = n8_mgru_align4((size_t)hdr.d_h * sizeof(int16_t));
        if (off + dr_sz > end) { return N8_MGRU_ERR_BUFFER_SIZE; }
        out_model->drift_ref_q5 = (const int16_t *)(const void *)(p + off);
        off += dr_sz;
    }

    return (off == end) ? N8_MGRU_OK : N8_MGRU_ERR_SHAPE;
}

n8_mgru_status_t n8_mgru_state_reset(const n8_mgru_model_t *m, n8_mgru_state_t *st) {
    if (m == NULL || st == NULL || st->h_state == NULL ||
        st->scratch_a == NULL || st->scratch_b == NULL) {
        return N8_MGRU_ERR_NULL;
    }
    memset(st->h_state, 0, n8_mgru_state_i16_len(m) * sizeof(int16_t));
    if (st->p_max != NULL && (m->flags & N8_MGRU_FLAG_MAX_POOL) != 0u) {
        memset(st->p_max, 0, (size_t)m->d_h);
    }
    st->step_count = 0u;
    st->saturated  = 0u;
    if (st->rng_state == 0u) {
        st->rng_state = 0x6E38A5C3u;
    }
    return N8_MGRU_OK;
}

n8_mgru_status_t n8_mgru_quantize_input_q8(
    const n8_mgru_model_t *m,
    const int32_t *sample_q8,
    int8_t *out_q5)
{
    if (m == NULL || sample_q8 == NULL || out_q5 == NULL) {
        return N8_MGRU_ERR_NULL;
    }
    for (uint16_t i = 0u; i < m->d_in; ++i) {
        int32_t centered = sample_q8[i] - (m->in_mean_q8 != NULL ? (int32_t)m->in_mean_q8[i] : 0);
        int32_t inv_std  = (m->in_inv_q8 != NULL) ? (int32_t)m->in_inv_q8[i] : 256;
        out_q5[i] = n8_mgru_clamp_i8(n8_mgru_rsh(centered * inv_std, 11u));
    }
    return N8_MGRU_OK;
}

static n8_mgru_status_t n8_mgru_run_layers(
    const n8_mgru_model_t *m,
    n8_mgru_state_t *st,
    const int8_t *u_in,
    uint8_t pool_enable)
{
    const int32_t lut_half = (int32_t)(m->lut_entries / 2u);
    const int32_t lut_max  = (int32_t)(m->lut_entries - 1u);
    const int8_t *cur_in   = u_in;

    for (uint8_t l = 0u; l < m->num_layers; ++l) {
        const n8_mgru_layer_t *ly = &m->layers[l];
        int16_t *h_vec = st->h_state + ((size_t)l * (size_t)m->d_h);
        int8_t  *u_out = ((l & 1u) == 0u) ? st->scratch_a : st->scratch_b;
        const uint8_t is_last = (uint8_t)(l + 1u == m->num_layers);

        for (uint16_t i = 0u; i < ly->d_h; ++i) {
            const int8_t *wz_row;
            const int8_t *wh_row;
            if (ly->w_fused != NULL) {
                wz_row = ly->w_fused + ((size_t)(2u * i) * (size_t)ly->d_in);
                wh_row = wz_row + ly->d_in;
            } else {
                wz_row = ly->wz + ((size_t)i * (size_t)ly->d_in);
                wh_row = ly->wh + ((size_t)i * (size_t)ly->d_in);
            }

            int32_t dot_z = n8_mgru_dot_i8_scalar(wz_row, cur_in, ly->d_in);
            int32_t pz    = n8_mgru_rsh(dot_z * (int32_t)ly->mz[i], ly->kz[i]) + (int32_t)ly->bz[i];
            int32_t k_idx = pz + lut_half;
            if (k_idx < 0)       { k_idx = 0; }
            if (k_idx > lut_max) { k_idx = lut_max; }
            int32_t z = (int32_t)m->sig_lut[k_idx];

            int32_t dot_h = n8_mgru_dot_i8_scalar(wh_row, cur_in, ly->d_in);
            int32_t ph    = n8_mgru_rsh(dot_h * (int32_t)ly->mh[i], ly->kh[i]) + (int32_t)ly->bh[i];
            int32_t ht    = (int32_t)n8_mgru_clamp_i8(ph);

#if defined(MGRU_CTRL_ZERO_STATE) && (MGRU_CTRL_ZERO_STATE == 1)
            int32_t h_prev = 0;
#else
            int32_t h_prev = (int32_t)h_vec[i];
#endif
            int32_t h_new = h_prev + n8_mgru_rsh(z * ((ht << 8) - h_prev), 8u);
            if (h_new > 32512)  { h_new = 32512;  st->saturated = 1u; }
            if (h_new < -32512) { h_new = -32512; st->saturated = 1u; }
            h_vec[i] = (int16_t)h_new;

            int8_t h_q5 = n8_mgru_clamp_i8(n8_mgru_rsh(h_new, 8u));
            u_out[i] = h_q5;

            if (is_last && pool_enable != 0u && st->p_max != NULL &&
                (m->flags & N8_MGRU_FLAG_MAX_POOL) != 0u) {
                uint8_t pos_v = (h_q5 > 0) ? (uint8_t)h_q5 : 0u;
                if (pos_v > st->p_max[i]) {
                    st->p_max[i] = pos_v;
                }
            }
        }
        cur_in = u_out;
    }

    st->step_count += 1u;
    return N8_MGRU_OK;
}

n8_mgru_status_t n8_mgru_step_continuous(
    const n8_mgru_model_t *m,
    n8_mgru_state_t *st,
    const int8_t *input_q5,
    uint8_t pool_enable)
{
    if (m == NULL || st == NULL || input_q5 == NULL) {
        return N8_MGRU_ERR_NULL;
    }
    return n8_mgru_run_layers(m, st, input_q5, pool_enable);
}

n8_mgru_status_t n8_mgru_step_token(
    const n8_mgru_model_t *m,
    n8_mgru_state_t *st,
    uint16_t token_id,
    uint8_t pool_enable)
{
    if (m == NULL || st == NULL || m->embed_x0 == NULL) {
        return N8_MGRU_ERR_NULL;
    }
    if (token_id >= m->vocab_size) {
        return N8_MGRU_ERR_RANGE;
    }
    const int8_t *x = m->embed_x0 + ((size_t)token_id * (size_t)m->d_in);
    return n8_mgru_run_layers(m, st, x, pool_enable);
}

uint32_t n8_mgru_state_checksum(const n8_mgru_model_t *m, const n8_mgru_state_t *st) {
    uint32_t s1 = 0u;
    uint32_t s2 = 0u;
    size_t h_elems = n8_mgru_state_i16_len(m);
    for (size_t i = 0u; i < h_elems; ++i) {
        uint16_t v = (uint16_t)st->h_state[i];
        s1 += (uint32_t)(v & 0xFFu);        s2 += s1;
        s1 += (uint32_t)((v >> 8) & 0xFFu); s2 += s1;
    }
    if (st->p_max != NULL && (m->flags & N8_MGRU_FLAG_MAX_POOL) != 0u) {
        for (uint16_t i = 0u; i < m->d_h; ++i) {
            s1 += (uint32_t)st->p_max[i]; s2 += s1;
        }
    }
    uint32_t pos = st->step_count;
    for (uint8_t b = 0u; b < 4u; ++b) {
        s1 += (uint32_t)((pos >> (8u * b)) & 0xFFu);
        s2 += s1;
    }
    return ((s2 << 16) ^ s1);
}

n8_mgru_status_t n8_mgru_classify(
    const n8_mgru_model_t *m,
    const n8_mgru_state_t *st,
    int32_t *out_scores,
    n8_mgru_result_t *out_res)
{
    if (m == NULL || st == NULL || out_res == NULL || m->head_w == NULL) {
        return N8_MGRU_ERR_NULL;
    }
    const int16_t *h_last = st->h_state + ((size_t)(m->num_layers - 1u) * (size_t)m->d_h);
    int8_t *h_q5 = st->scratch_a;
    uint32_t drift_l1 = 0u;

    for (uint16_t i = 0u; i < m->d_h; ++i) {
        h_q5[i] = n8_mgru_clamp_i8(n8_mgru_rsh((int32_t)h_last[i], 8u));
        if (m->drift_ref_q5 != NULL) {
            int32_t diff = (int32_t)h_q5[i] - (int32_t)m->drift_ref_q5[i];
            drift_l1 += (uint32_t)(diff < 0 ? -diff : diff);
        }
    }

#if defined(MGRU_CTRL_NO_POOL) && (MGRU_CTRL_NO_POOL == 1)
    const uint8_t use_pool = 0u;
#else
    const uint8_t use_pool = (uint8_t)((st->p_max != NULL) && ((m->flags & N8_MGRU_FLAG_MAX_POOL) != 0u));
#endif

    uint8_t best_c = 0u;
    int32_t best_sc = (int32_t)0x80000000;
    int32_t second_sc = (int32_t)0x80000000;

    for (uint8_t c = 0u; c < m->num_classes; ++c) {
        const int8_t *hw = m->head_w + ((size_t)c * (size_t)m->d_h);
        int32_t dot = n8_mgru_dot_i8_scalar(hw, h_q5, m->d_h);
        if (use_pool != 0u) {
            dot += n8_mgru_dot_i8_u8_scalar(hw, st->p_max, m->d_h);
        }
        int32_t sc = dot * (int32_t)m->head_m[c] + m->head_b[c];
        if (out_scores != NULL) {
            out_scores[c] = sc;
        }
        if (sc > best_sc) {
            second_sc = best_sc;
            best_sc = sc;
            best_c = c;
        } else if (sc > second_sc) {
            second_sc = sc;
        }
    }

    out_res->predicted_class = best_c;
    out_res->winning_score   = best_sc;
    out_res->runner_up_score = (m->num_classes > 1u) ? second_sc : best_sc;
    out_res->margin          = (m->num_classes > 1u) ? (best_sc - second_sc) : 0;
    out_res->drift_l1_q5     = drift_l1;
    out_res->state_checksum  = n8_mgru_state_checksum(m, st);
    return N8_MGRU_OK;
}

/* Zero-logit-buffer streaming argmax over tied embed_x0[0..vocab_size-1] */
n8_mgru_status_t n8_mgru_lm_next_token(
    const n8_mgru_model_t *m,
    const n8_mgru_state_t *st,
    n8_mgru_lm_result_t *out_lm)
{
    if (m == NULL || st == NULL || out_lm == NULL || m->embed_x0 == NULL) {
        return N8_MGRU_ERR_NULL;
    }
    if ((m->flags & N8_MGRU_FLAG_AUTOREGRESSIVE_TIED) == 0u || m->d_in != m->d_h) {
        return N8_MGRU_ERR_SHAPE;
    }
    const int16_t *h_last = st->h_state + ((size_t)(m->num_layers - 1u) * (size_t)m->d_h);
    int8_t *h_q5 = st->scratch_a;
    for (uint16_t i = 0u; i < m->d_h; ++i) {
        h_q5[i] = n8_mgru_clamp_i8(n8_mgru_rsh((int32_t)h_last[i], 8u));
    }

    uint16_t best_v = 0u;
    int32_t best_sc = (int32_t)0x80000000;
    int32_t second_sc = (int32_t)0x80000000;

    for (uint16_t v = 0u; v < m->vocab_size; ++v) {
        const int8_t *ev = m->embed_x0 + ((size_t)v * (size_t)m->d_h);
        int32_t sc = n8_mgru_dot_i8_scalar(ev, h_q5, m->d_h);
        if (m->lm_bias != NULL) {
            sc += (int32_t)m->lm_bias[v];
        }
        if (sc > best_sc) {
            second_sc = best_sc;
            best_sc = sc;
            best_v = v;
        } else if (sc > second_sc) {
            second_sc = sc;
        }
    }

    out_lm->next_token     = best_v;
    out_lm->best_logit     = best_sc;
    out_lm->second_logit   = (m->vocab_size > 1u) ? second_sc : best_sc;
    out_lm->state_checksum = n8_mgru_state_checksum(m, st);
    return N8_MGRU_OK;
}

/* Streaming Top-K sampling in O(K) stack bytes (K <= 8, 0 B logit array) */
n8_mgru_status_t n8_mgru_lm_sample_topk(
    const n8_mgru_model_t *m,
    n8_mgru_state_t *st,
    uint8_t top_k,
    n8_mgru_lm_result_t *out_lm)
{
    if (m == NULL || st == NULL || out_lm == NULL || m->embed_x0 == NULL) {
        return N8_MGRU_ERR_NULL;
    }
    if (top_k <= 1u) {
        return n8_mgru_lm_next_token(m, st, out_lm);
    }
    if (top_k > 8u) { top_k = 8u; }
    if ((m->flags & N8_MGRU_FLAG_AUTOREGRESSIVE_TIED) == 0u || m->d_in != m->d_h) {
        return N8_MGRU_ERR_SHAPE;
    }

    const int16_t *h_last = st->h_state + ((size_t)(m->num_layers - 1u) * (size_t)m->d_h);
    int8_t *h_q5 = st->scratch_a;
    for (uint16_t i = 0u; i < m->d_h; ++i) {
        h_q5[i] = n8_mgru_clamp_i8(n8_mgru_rsh((int32_t)h_last[i], 8u));
    }

    uint16_t top_v[8];
    int32_t  top_s[8];
    for (uint8_t k = 0u; k < top_k; ++k) {
        top_v[k] = 0u;
        top_s[k] = (int32_t)0x80000000;
    }

    for (uint16_t v = 0u; v < m->vocab_size; ++v) {
        const int8_t *ev = m->embed_x0 + ((size_t)v * (size_t)m->d_h);
        int32_t sc = n8_mgru_dot_i8_scalar(ev, h_q5, m->d_h);
        if (m->lm_bias != NULL) {
            sc += (int32_t)m->lm_bias[v];
        }
        if (sc > top_s[top_k - 1u]) {
            uint8_t pos = (uint8_t)(top_k - 1u);
            while (pos > 0u && sc > top_s[pos - 1u]) {
                top_s[pos] = top_s[pos - 1u];
                top_v[pos] = top_v[pos - 1u];
                pos -= 1u;
            }
            top_s[pos] = sc;
            top_v[pos] = v;
        }
    }

    /* Deterministic integer weighted selection over top_k candidates */
    int32_t min_s = top_s[top_k - 1u];
    uint32_t weights[8];
    uint32_t total_w = 0u;
    for (uint8_t k = 0u; k < top_k; ++k) {
        int32_t delta = top_s[k] - min_s;
        uint32_t w = (uint32_t)(delta > 0 ? delta : 0) + 1u;
        weights[k] = w;
        total_w += w;
    }
    uint32_t r = (total_w > 0u) ? (n8_mgru_xorshift32(&st->rng_state) % total_w) : 0u;
    uint8_t chosen = 0u;
    uint32_t acc = 0u;
    for (uint8_t k = 0u; k < top_k; ++k) {
        acc += weights[k];
        if (r < acc) { chosen = k; break; }
    }

    out_lm->next_token     = top_v[chosen];
    out_lm->best_logit     = top_s[0];
    out_lm->second_logit   = top_s[1];
    out_lm->state_checksum = n8_mgru_state_checksum(m, st);
    return N8_MGRU_OK;
}

#endif /* PICOGRU_MCU_IMPLEMENTATION */
#endif /* PICOGRU_MCU_H */
