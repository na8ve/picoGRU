/* ============================================================================
 * STM32U585 (Arm Cortex-M33 @ 160 MHz, 2 MB Flash, 786 KB SRAM) Reference
 *
 * Baseline portable C99 streaming example. For Cortex-M33 `__SMLAD` SIMD
 * (`1.6 cyc/MAC`), LPBAM DMA ping-pong, and CMSIS-Pack / STM32CubeIDE project
 * export, use `na8ve-sdk compile --target stm32u585 --oem stm32cube`.
 *
 * SPDX-License-Identifier: Apache-2.0
 * ============================================================================ */
#define PICOGRU_MCU_IMPLEMENTATION
#include <stdint.h>
#include "picogru_mcu.h"

static int16_t         g_h[4 * 64];
static uint8_t         g_p[64];
static int8_t          g_sa[64], g_sb[64];
static n8_mgru_model_t g_model;
static n8_mgru_state_t g_state = { g_h, g_p, g_sa, g_sb, 0u, 0x6E38A5C3u, 0u };

n8_mgru_status_t stm32u5_init_model(const uint8_t *flash_blob, size_t len) {
    n8_mgru_status_t rc = n8_mgru_init_from_blob(flash_blob, len, &g_model);
    if (rc != N8_MGRU_OK) { return rc; }
    return n8_mgru_state_reset(&g_model, &g_state);
}

n8_mgru_status_t stm32u5_tick_sensor_q8(const int32_t *sample_q8, n8_mgru_result_t *out) {
    int8_t q5[32];
    n8_mgru_status_t rc = n8_mgru_quantize_input_q8(&g_model, sample_q8, q5);
    if (rc != N8_MGRU_OK) { return rc; }
    rc = n8_mgru_step_continuous(&g_model, &g_state, q5, 1u);
    if (rc != N8_MGRU_OK) { return rc; }
    return n8_mgru_classify(&g_model, &g_state, NULL, out);
}
