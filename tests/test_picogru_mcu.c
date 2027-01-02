/* ============================================================================
 * picoGRU — Native ANSI C99 Unit Tests & Must-Fail Controls
 *
 * Build & run clean:
 *   cc -std=c99 -O2 -Wall -Wextra -Werror -Iinclude tests/test_picogru_mcu.c -o test_picogru_mcu
 *   ./test_picogru_mcu
 * Build & run must-fail control (zero_state):
 *   cc -std=c99 -O2 -DMGRU_CTRL_ZERO_STATE=1 -Iinclude tests/test_picogru_mcu.c -o test_ctrl
 *   ./test_ctrl   # MUST exit with rc=2!
 *
 * SPDX-License-Identifier: Apache-2.0
 * ============================================================================ */
#define PICOGRU_MCU_IMPLEMENTATION
#include <stdio.h>
#include <stdlib.h>

#include "picogru_mcu.h"

static void put_u16le(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static void put_u32le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

/* Build a minimal continuous classifier blob to test recurrent state memory */
static size_t build_continuous_blob(uint8_t *buf, size_t cap, uint32_t extra_flags) {
    memset(buf, 0, cap);
    uint8_t *p = buf + N8_MGRU_HEADER_BYTES;
    size_t off = 0u;

    /* 64-entry Q8 sigmoid LUT */
    for (uint16_t i = 0u; i < 64u; ++i) {
        put_u16le(p + off + 2u * i, (uint16_t)(i * 4u));
    }
    off += 128u;
    /* mean=0, inv=256 (1.0 in Q8) */
    off += 8u;
    for (size_t i = 0u; i < 4u; ++i) { put_u16le(p + off + 2u * i, 256u); }
    off += 8u;

    /* Fused layer [2*4, 4] = 32 B */
    int8_t *wf = (int8_t *)(p + off);
    for (size_t i = 0u; i < 4u; ++i) {
        wf[(2u * i) * 4u + i]      = 32;
        wf[(2u * i + 1u) * 4u + i] = 64;
    }
    off += 32u;
    for (size_t i = 0u; i < 4u; ++i) { p[off + i] = 16u; } off += 4u;
    for (size_t i = 0u; i < 4u; ++i) { p[off + i] = 9u; }  off += 4u;
    off += 8u; /* bz */
    for (size_t i = 0u; i < 4u; ++i) { p[off + i] = 32u; } off += 4u;
    for (size_t i = 0u; i < 4u; ++i) { p[off + i] = 8u; }  off += 4u;
    off += 8u; /* bh */

    /* Head [2, 4] */
    int8_t *hw = (int8_t *)(p + off);
    hw[0] = 64; hw[1] = 64; hw[2] = -64; hw[3] = -64;
    hw[4] = -64; hw[5] = -64; hw[6] = 64; hw[7] = 64;
    off += 8u;
    p[off + 0u] = 128u; p[off + 1u] = 128u; off += 4u;
    off += 8u; /* bH */
    off += 8u; /* drift_ref */

    uint16_t crc = n8_mgru_crc16_modbus(p, off);
    buf[0] = 'M'; buf[1] = 'G'; buf[2] = 'R'; buf[3] = 'U';
    buf[4] = N8_MGRU_ABI_VERSION; buf[5] = 5u;
    put_u16le(buf + 6u, crc);
    put_u32le(buf + 8u, (uint32_t)off);
    put_u32le(buf + 12u, N8_MGRU_FLAG_CONTINUOUS | N8_MGRU_FLAG_FUSED_WZH | N8_MGRU_FLAG_DRIFT_HEAD | extra_flags);
    put_u16le(buf + 16u, 0u);
    put_u16le(buf + 18u, 4u);
    put_u16le(buf + 20u, 4u);
    buf[22] = 1u; buf[23] = 2u;
    put_u16le(buf + 24u, 64u);
    memcpy(buf + 32u, "unit-cont", 10u);
    return N8_MGRU_HEADER_BYTES + off;
}

/* Build a minimal tied autoregressive byte-LM blob (V=8, d=4, L=1) */
static size_t build_byte_lm_blob(uint8_t *buf, size_t cap) {
    memset(buf, 0, cap);
    uint8_t *p = buf + N8_MGRU_HEADER_BYTES;
    size_t off = 0u;

    /* 64-entry LUT */
    for (uint16_t i = 0u; i < 64u; ++i) {
        put_u16le(p + off + 2u * i, (uint16_t)(i * 4u));
    }
    off += 128u;

    /* embed_x0[8][4] = 32 B: token 1 -> (+64, +64, 0, 0), token 2 -> (-64, 64, 64, 0) */
    int8_t *emb = (int8_t *)(p + off);
    emb[1 * 4 + 0] = 64;  emb[1 * 4 + 1] = 64;
    emb[2 * 4 + 0] = -64; emb[2 * 4 + 1] = 64; emb[2 * 4 + 2] = 64;
    emb[3 * 4 + 0] = 90;  emb[3 * 4 + 1] = 90; /* aligns strongly with token 1 state */
    off += 32u;

    /* Unfused layer 0: wz=0 (z=0.5), wh=identity*64 */
    off += 16u; /* wz */
    for (size_t i = 0u; i < 4u; ++i) { p[off + i] = 16u; } off += 4u;
    for (size_t i = 0u; i < 4u; ++i) { p[off + i] = 9u; }  off += 4u;
    off += 8u; /* bz */
    int8_t *wh = (int8_t *)(p + off);
    for (size_t i = 0u; i < 4u; ++i) { wh[i * 4u + i] = 64; }
    off += 16u;
    for (size_t i = 0u; i < 4u; ++i) { p[off + i] = 32u; } off += 4u;
    for (size_t i = 0u; i < 4u; ++i) { p[off + i] = 8u; }  off += 4u;
    off += 8u; /* bh */

    /* lm_bias[8] = 16 B (zeros) */
    off += 16u;

    uint16_t crc = n8_mgru_crc16_modbus(p, off);
    buf[0] = 'M'; buf[1] = 'G'; buf[2] = 'R'; buf[3] = 'U';
    buf[4] = N8_MGRU_ABI_VERSION; buf[5] = 5u;
    put_u16le(buf + 6u, crc);
    put_u32le(buf + 8u, (uint32_t)off);
    put_u32le(buf + 12u, N8_MGRU_FLAG_TOKEN_INPUT | N8_MGRU_FLAG_AUTOREGRESSIVE_TIED | N8_MGRU_FLAG_XIP_FLASH);
    put_u16le(buf + 16u, 8u);
    put_u16le(buf + 18u, 4u);
    put_u16le(buf + 20u, 4u);
    buf[22] = 1u; buf[23] = 0u;
    put_u16le(buf + 24u, 64u);
    memcpy(buf + 32u, "unit-byte-lm", 13u);
    return N8_MGRU_HEADER_BYTES + off;
}

int main(void) {
    static union { uint32_t align; uint8_t bytes[516]; } blob_buf;
    uint8_t *blob = blob_buf.bytes;
    const size_t blob_cap = 512u;
    size_t blen = build_continuous_blob(blob, blob_cap, 0u);

    /* 1. Recurrent state persistence test (caught by MGRU_CTRL_ZERO_STATE=1) */
    n8_mgru_model_t m;
    if (n8_mgru_init_from_blob(blob, blen, &m) != N8_MGRU_OK) {
        fprintf(stderr, "FAIL: init continuous blob\n");
        return 1;
    }
    int16_t h_buf[4];
    int8_t sa[4], sb[4];
    n8_mgru_state_t st = { h_buf, NULL, sa, sb, 0u, 0x12345678u, 0u };
    n8_mgru_state_reset(&m, &st);

    const int8_t impulse[4] = { 64, 64, -32, -32 };
    const int8_t zeros[4]   = { 0, 0, 0, 0 };
    n8_mgru_step_continuous(&m, &st, impulse, 0u);
    n8_mgru_step_continuous(&m, &st, zeros, 0u);

    n8_mgru_result_t res;
    n8_mgru_classify(&m, &st, NULL, &res);
    if (res.predicted_class != 0u || res.winning_score <= 0 || res.drift_l1_q5 == 0u) {
        fprintf(stderr, "FAIL: recurrent state did not persist (cls=%u sc=%d drift=%u)\n",
                res.predicted_class, res.winning_score, res.drift_l1_q5);
        return 2;
    }

    /* 2. Must-fail CRC tamper control */
    blob[N8_MGRU_HEADER_BYTES] ^= 0x01u;
    if (n8_mgru_init_from_blob(blob, blen, &m) != N8_MGRU_ERR_CRC) {
        fprintf(stderr, "FAIL: corrupted CRC not caught\n");
        return 3;
    }

    /* 3. Must-fail Pro INT4 feature rejection in open scalar runtime */
    blen = build_continuous_blob(blob, blob_cap, N8_MGRU_FLAG_PACKED_INT4);
    if (n8_mgru_init_from_blob(blob, blen, &m) != N8_MGRU_ERR_PRO_FEATURE) {
        fprintf(stderr, "FAIL: INT4 flag not rejected by open scalar header\n");
        return 4;
    }

    /* 3b. Must-fail alignment control: the same valid blob one byte off a 4-byte boundary */
    blen = build_continuous_blob(blob, blob_cap, 0u);
    memmove(blob + 1, blob, blen);
    if (n8_mgru_init_from_blob(blob + 1, blen, &m) != N8_MGRU_ERR_ALIGN) {
        fprintf(stderr, "FAIL: misaligned blob not rejected\n");
        return 8;
    }
    memmove(blob, blob + 1, blen);
    if (n8_mgru_init_from_blob(blob, blen, &m) != N8_MGRU_OK) {
        fprintf(stderr, "FAIL: the aligned copy of the same blob was refused\n");
        return 9;
    }

    /* 4. Zero-logit-buffer autoregressive Byte-LM test (greedy + Top-K LFSR) */
    blen = build_byte_lm_blob(blob, blob_cap);
    if (n8_mgru_init_from_blob(blob, blen, &m) != N8_MGRU_OK) {
        fprintf(stderr, "FAIL: init byte-LM blob\n");
        return 5;
    }
    n8_mgru_state_reset(&m, &st);
    n8_mgru_step_token(&m, &st, 1u, 0u);
    n8_mgru_lm_result_t lm;
    if (n8_mgru_lm_next_token(&m, &st, &lm) != N8_MGRU_OK || lm.next_token != 3u) {
        fprintf(stderr, "FAIL: streaming argmax expected token 3, got %u (logit=%d)\n",
                lm.next_token, lm.best_logit);
        return 6;
    }
    n8_mgru_lm_result_t lmk;
    if (n8_mgru_lm_sample_topk(&m, &st, 4u, &lmk) != N8_MGRU_OK || lmk.next_token >= 8u) {
        fprintf(stderr, "FAIL: Top-K streaming sample failed\n");
        return 7;
    }

    printf("PICOGRU_C99_TESTS_PASS (sram=%u B, lm_tok=%u, ck=%08x)\n",
           (unsigned)n8_mgru_runtime_sram_bytes(&m), lm.next_token, lm.state_checksum);
    return 0;
}
