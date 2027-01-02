# `picoGRU` Pre-Trained Model Zoo (`Apache-2.0`)

All `.mgru` checkpoints below follow [`.mgru` ABI v1](../docs/MGRU-FORMAT-SPEC.md) with CRC-16/Modbus payload verification and zero-malloc XIP Flash execution via [`include/picogru_mcu.h`](../include/picogru_mcu.h).

| Model | Family | Dimensions | Format & Precision | Target Hardware |
| :--- | :--- | :--- | :--- | :--- |
| `pico-intent-9k.mgru` | Intent Classifier (`V=64`, `p_max`) | `L=2, d_emb=16, d_h=44, 43 cls` | `.mgru` v1, INT8 fused (`9,308 B`) | TI LP-MSPM0C1104 (*silicon verified 391/391*), STM32U585, ESP32-S3 |
| `pico-byte-gen-6k.mgru` | Byte-by-Byte English Generator (`V=256`, `5,120` w, `64 B` state) | `L=2, d=16`, tied embeddings | `.mgru` v1, INT8 tied (`6,464 B`) | TI LP-MSPM0C1104 (*silicon verified 6/6 exact, 100.4 tok/s scalar gen*), CH32V003, RP2040 |
| `pico-byte-lm-6k.mgru` | Byte-Level Protocol LM (`V=256`) | `L=2, d=16`, tied embeddings | `.mgru` v1, INT8 tied (`6,464 B`) | TI LP-MSPM0C1104 (`16 KB` / `1 KB`), WCH CH32V003, RP2040 |
| `pico-sensor-4k.mgru` | Continuous Telemetry (`T=1`, drift) | `L=2, d_in=6, d_h=16, 4 cls` | `.mgru` v1, INT8 fused (`1,676 B`) | Any Cortex-M / RISC-V / Xtensa MCU |

See each companion `*.meta.json` file for SHA-256 checksums, training metrics, and verified golden vectors.
