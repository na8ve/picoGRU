/* ============================================================================
 * picoGRU Host Quickstart — Run any .mgru model natively in ANSI C99
 *
 * Modes:
 *   ./pico_run lm     ../../models/pico-byte-lm-6k.mgru "CMD:TEMP>" 24
 *   ./pico_run intent ../../models/pico-intent-9k.mgru  "what does the iomux look like?"
 *   ./pico_run sensor ../../models/pico-sensor-4k.mgru
 *
 * SPDX-License-Identifier: Apache-2.0
 * ============================================================================ */
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 199309L
#endif
#define PICOGRU_MCU_IMPLEMENTATION
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
static uint64_t now_ns(void) {
    LARGE_INTEGER freq, cnt;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    return (uint64_t)((double)cnt.QuadPart * 1e9 / (double)freq.QuadPart);
}
#else
#include <time.h>
static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}
#endif

#include "picogru_mcu.h"

static const char V64_CHARS[] =
    "\x00\n !'()+,-.0123456789:;?abcdefghijklmnopqrstuvwxyz\"/@_<>=[]*%$#&";

static uint16_t encode_v64_byte(uint8_t ch) {
    if (ch >= 'A' && ch <= 'Z') { ch = (uint8_t)(ch + 32u); }
    for (uint16_t i = 1u; i < 64u; ++i) {
        if ((uint8_t)V64_CHARS[i] == ch) { return i; }
    }
    return 0u;
}

static uint8_t *load_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) { return NULL; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0) { fclose(f); return NULL; }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { fclose(f); return NULL; }
    *out_len = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    return buf;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <lm|intent|sensor> <model.mgru> [prompt] [gen_len]\n", argv[0]);
        return 1;
    }
    const char *mode = argv[1];
    size_t blen = 0u;
    uint8_t *blob = load_file(argv[2], &blen);
    if (!blob) { fprintf(stderr, "ERR: cannot open %s\n", argv[2]); return 2; }

    n8_mgru_model_t model;
    n8_mgru_status_t st_rc = n8_mgru_init_from_blob(blob, blen, &model);
    if (st_rc != N8_MGRU_OK) {
        fprintf(stderr, "ERR: init failed (status=%d)\n", (int)st_rc);
        free(blob);
        return 3;
    }

    static int16_t h_buf[N8_MGRU_MAX_LAYERS * 256];
    static uint8_t p_buf[256];
    static int8_t  sa[256], sb[256];
    n8_mgru_state_t st = { h_buf, p_buf, sa, sb, 0u, 0x6E38A5C3u, 0u };
    n8_mgru_state_reset(&model, &st);

    if (strcmp(mode, "lm") == 0) {
        const char *prompt = (argc >= 4) ? argv[3] : "CMD:TEMP>";
        int gen_len = (argc >= 5) ? atoi(argv[4]) : 24;
        uint8_t out_buf[256];
        int out_n = 0;
        unsigned tok_cnt = 0u;
        uint64_t t0 = now_ns();
        for (const char *p = prompt; *p; ++p) {
            n8_mgru_step_token(&model, &st, (uint8_t)*p, 0u);
            ++tok_cnt;
        }
        for (int i = 0; i < gen_len && out_n < 255; ++i) {
            n8_mgru_lm_result_t lm;
            if (n8_mgru_lm_next_token(&model, &st, &lm) != N8_MGRU_OK) { break; }
            uint8_t b = (uint8_t)(lm.next_token & 0xFFu);
            if (b == '\n' || b == '\0') { break; }
            out_buf[out_n++] = b;
            n8_mgru_step_token(&model, &st, b, 0u);
            ++tok_cnt;
        }
        uint64_t dt_ns = now_ns() - t0;
        if (dt_ns == 0u) { dt_ns = 1u; }
        out_buf[out_n] = '\0';
        printf("%s%s\n[sram=%u B blob=%u B ck=%08x toks=%u ns=%llu]\n",
               prompt, (const char *)out_buf,
               (unsigned)n8_mgru_runtime_sram_bytes(&model), (unsigned)blen,
               n8_mgru_state_checksum(&model, &st), tok_cnt, (unsigned long long)dt_ns);
    } else if (strcmp(mode, "intent") == 0) {
        const char *user = (argc >= 4) ? argv[3] : "what does the iomux look like?";
        size_t L = 0u;
        uint64_t t0 = now_ns();
        if (model.vocab_size == 64u) {
            char prompt[160];
            snprintf(prompt, sizeof(prompt), "you: %s\nbot: ", user);
            L = strlen(prompt);
            for (size_t t = 0u; t < L; ++t) {
                uint8_t pool_en = (t >= 5u && t + 6u <= L) ? 1u : 0u;
                n8_mgru_step_token(&model, &st, encode_v64_byte((uint8_t)prompt[t]), pool_en);
            }
        } else {
            L = strlen(user);
            for (size_t t = 0u; t < L; ++t) {
                uint8_t ch = (uint8_t)user[t];
                if (ch >= 'A' && ch <= 'Z') { ch = (uint8_t)(ch + 32u); }
                uint16_t tok = (uint16_t)(ch & 0x7Fu);
                if (tok >= model.vocab_size) { tok = 0u; }
                n8_mgru_step_token(&model, &st, tok, 1u);
            }
        }
        n8_mgru_result_t res;
        n8_mgru_classify(&model, &st, NULL, &res);
        uint64_t dt_ns = now_ns() - t0;
        if (dt_ns == 0u) { dt_ns = 1u; }
        printf("cid=%u score=%d margin=%d ck=%08x sram=%u toks=%u ns=%llu\n",
               res.predicted_class, res.winning_score, res.margin, res.state_checksum,
               (unsigned)n8_mgru_runtime_sram_bytes(&model), (unsigned)(L > 0u ? L : 1u),
               (unsigned long long)dt_ns);
    } else if (strcmp(mode, "sensor") == 0) {
        const char *scenario = (argc >= 4) ? argv[3] : "runaway";
        static const int32_t nominal_q8[6][6] = {
            { 934, 4608, 5632, 7936, 38, 3584 },
            { 936, 4480, 5504, 7962, 36, 3584 },
            { 933, 4736, 5683, 7987, 40, 3610 },
            { 935, 4557, 5606, 7962, 38, 3584 },
            { 934, 4659, 5581, 7987, 36, 3610 },
            { 935, 4608, 5632, 7962, 38, 3584 },
        };
        static const int32_t imbalance_q8[6][6] = {
            { 934, 22528, 5632, 7936, 38, 3584 },
            { 928, 24576, 5632, 7987, 40, 3584 },
            { 922, 26624, 5760, 8013, 42, 3610 },
            { 916, 28672, 5760, 8038, 44, 3610 },
            { 910, 30720, 5888, 8064, 44, 3635 },
            { 904, 32768, 5888, 8090, 46, 3635 },
        };
        static const int32_t aging_q8[6][6] = {
            { 888, 4608, 5632, 7936, 42,  8448 },
            { 888, 4736, 5632, 8192, 46,  8858 },
            { 886, 4736, 5683, 8448, 50,  9267 },
            { 886, 4864, 5683, 8704, 54,  9677 },
            { 884, 4864, 5734, 8960, 58, 10086 },
            { 884, 4992, 5734, 9216, 60, 10496 },
        };
        static const int32_t thermal_q8[6][6] = {
            { 934, 4608, 5632,  8192,   64, 3840 },
            { 922, 5120, 5888,  9472,  256, 4096 },
            { 909, 5632, 5888, 10752,  512, 4608 },
            { 896, 6400, 6144, 12544,  768, 5120 },
            { 880, 7168, 6144, 14080, 1024, 5632 },
            { 865, 7936, 6400, 15616, 1280, 6144 },
        };
        const int32_t (*seq)[6] = thermal_q8;
        if (strstr(scenario, "nom") != NULL || strstr(scenario, "25") != NULL || strstr(scenario, "base") != NULL) {
            seq = nominal_q8;
        } else if (strstr(scenario, "imb") != NULL || strstr(scenario, "delta") != NULL) {
            seq = imbalance_q8;
        } else if (strstr(scenario, "ag") != NULL || strstr(scenario, "esr") != NULL) {
            seq = aging_q8;
        }
        int32_t custom_q8[12][16];
        size_t custom_steps = 0u;
        if (strncmp(scenario, "raw:", 4) == 0) {
            const char *p = scenario + 4;
            while (*p && custom_steps < 12u) {
                size_t ci = 0u;
                for (size_t j = 0u; j < 16u; ++j) { custom_q8[custom_steps][j] = 0; }
                while (*p && *p != ';') {
                    char *endp = NULL;
                    long v = strtol(p, &endp, 10);
                    if (endp == p) { ++p; continue; }
                    if (ci < 16u) { custom_q8[custom_steps][ci++] = (int32_t)v; }
                    p = endp;
                    if (*p == ',') { ++p; }
                }
                if (ci > 0u) { ++custom_steps; }
                if (*p == ';') { ++p; }
            }
        }

        int8_t q5[16];
        n8_mgru_result_t res[12];
        size_t n_steps = (custom_steps > 0u) ? custom_steps : 6u;
        uint64_t t0 = now_ns();
        for (size_t t = 0u; t < n_steps; ++t) {
            const int32_t *row_ptr = (custom_steps > 0u) ? custom_q8[t] : seq[t];
            n8_mgru_quantize_input_q8(&model, row_ptr, q5);
            n8_mgru_step_continuous(&model, &st, q5, 1u);
            n8_mgru_classify(&model, &st, NULL, &res[t]);
        }
        uint64_t dt_ns = now_ns() - t0;
        if (dt_ns == 0u) { dt_ns = 1u; }
        for (size_t t = 0u; t < n_steps; ++t) {
            printf("t=%u cls=%u score=%d drift=%u ck=%08x ns=%llu\n",
                   (unsigned)t, res[t].predicted_class, res[t].winning_score,
                   res[t].drift_l1_q5, res[t].state_checksum, (unsigned long long)dt_ns);
        }
    } else {
        fprintf(stderr, "Unknown mode: %s\n", mode);
        free(blob);
        return 4;
    }

    free(blob);
    return 0;
}
