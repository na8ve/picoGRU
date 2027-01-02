/* ============================================================================
 * Seeed XIAO ESP32-S3 (Dual Xtensa LX7 @ 240 MHz, XIP Flash) Reference
 *
 * Executes .mgru weights directly from XIP Flash `.rodata` leaving >300 KB
 * internal SRAM free. For ESP32-S3 vector SIMD, INT4, and full `idf_component`
 * packaging, use `na8ve-sdk compile --target esp32s3 --oem esp-idf`.
 *
 * SPDX-License-Identifier: Apache-2.0
 * ============================================================================ */
#define PICOGRU_MCU_IMPLEMENTATION
#include <stdio.h>
#include "picogru_mcu.h"

static int16_t g_h[4 * 160];
static uint8_t g_p[160];
static int8_t  g_sa[160], g_sb[160];

void esp32s3_picogru_demo(const uint8_t *xip_blob, size_t xip_len, const char *prompt) {
    n8_mgru_model_t model;
    n8_mgru_state_t st = { g_h, g_p, g_sa, g_sb, 0u, 0x6E38A5C3u, 0u };
    if (n8_mgru_init_from_blob(xip_blob, xip_len, &model) != N8_MGRU_OK) {
        printf("picogru: invalid blob\n");
        return;
    }
    n8_mgru_state_reset(&model, &st);
    for (const char *p = prompt; *p; ++p) {
        n8_mgru_step_token(&model, &st, (uint8_t)*p, 0u);
    }
    n8_mgru_lm_result_t out;
    if (n8_mgru_lm_next_token(&model, &st, &out) == N8_MGRU_OK) {
        printf("picogru: next=0x%02x ('%c') sram=%u B\n",
               out.next_token, (char)out.next_token, (unsigned)n8_mgru_runtime_sram_bytes(&model));
    }
}
