# Open-Core (`picoGRU`) vs. Commercial Pro (`na8ve-SDK`)

`picoGRU` provides everything an embedded engineer needs to evaluate, audit, and deploy uniform-INT8 scalar `picoGRU` models in minutes. **`na8ve-SDK`** is our closed-source, compiled native Rust Trainer, Hardware-Aware QAT Engine, Silicon BOM Optimizer, and OEM Compiler built for mass-production BOM and latency targets.

| Capability | `picoGRU` (Open-Source) | `na8ve-SDK` (Commercial Pro Binary) |
| :--- | :---: | :---: |
| `.mgru` ABI v1 binary format & pre-trained weights | Included (Apache-2.0) | Full Read/Write + Pro Extensions |
| Zero-malloc scalar INT8 C99 runtime (`picogru_mcu.h`) | Included (Apache-2.0) | Included + Silicon-Tuned Variants |
| Byte-Level LM, Intent (`p_max`), & Sensor Streaming (`T=1`) | Included | Included + Native Rust Fast Trainer |
| INT8 training & portable scalar C99 compile (`na8ve-sdk`, Evaluation) | Models up to `10 KB` | Unlimited model size |
| **Arm Cortex-M4/M33/M55 `__SMLAD` & Helium SIMD Kernels** | — | **Included (`2x–4x` faster)** |
| **ESP32-S3 Vector/XIP & Cortex-M0+ Quarter-Square `QS_MAC`** | — | **Included (`1.64x–3x` faster)** |
| **Packed INT4 & Sensitivity-Routed Mixed INT4/INT8** | — | **Included (`40–50%` smaller Flash BOM)** |
| **Hardware-Aware QAT Calibrated to Target Silicon** | — | **Included (bit-exact accumulator & LUT)** |
| **14-MCU Empirical Silicon DB & Automated BOM Optimizer** | — | **Included** |
| **DMA Ping-Pong Double-Buffering Harness** | — | **Included** |
| **On-Device MCU BPTT Training (`1 KB–512 KB` SRAM)** | Budget preview only | **Included (`FEAT_ON_DEVICE_TRAIN`, C99 + Flash persistence)** |
| **7 Turnkey OEM IDE Exporters** (STM32Cube, TI CCS, ESP-IDF, Arduino, MCUXpresso, Renesas e², Zephyr) | Basic 3 board demos | **1-Click Native IDE Projects + WCET Cert** |
| **Embedded Minimalist Local Studio UI (`127.0.0.1`)** | — | **Included (zero cloud, air-gapped)** |
| **AES-128-GCM MCU-UID Lock & Ed25519 Offline Licensing** | — | **Included** |
| **Air-Gapped CI/CD & Commercial Production Rights** | Evaluation: personal & non-commercial research use only ([terms](../LICENSE-SDK.txt)) | **Commercial License (Zero Phone-Home)** |
