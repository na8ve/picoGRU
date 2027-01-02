# Silicon Benchmarks & Verification Record

Every figure below is labeled with its exact source (*measured on silicon*, *measured on host*, *arithmetic*, or *datasheet*).

---

## 1. Silicon-Verified Flagship: `pico-intent-9k.mgru` on TI LP-MSPM0C1104

The released [`models/pico-intent-9k.mgru`](../models/pico-intent-9k.mgru) checkpoint is exported directly from our silicon-verified intent classifier (`L=2, d_emb=16, d_h=44, V=64, 43 classes, 8,415 learned params`) evaluated live on a **TI LP-MSPM0C1104** (Arm Cortex-M0+, `24 MHz`, `16 KB` Flash, `1 KB` SRAM, 32-cycle `MULS`, zero FPU):

| Metric | Value | Source |
| :--- | :--- | :--- |
| Model blob size (`.mgru` ABI v1) | **9,308 B** (`9,276 B` raw on-chip binary) | *measured* |
| Static SRAM / peak stack / **headroom** | **368 B** / **112 B** / **544 B free** (of `1,024 B`) | *measured on silicon* / *emulator* |
| Flash headroom (`16,384 B` total) | **1,998 B free** (code + Huffman + model = `14,386 B`) | *measured on silicon* |
| Live silicon parity vs. host C99 (`391` turns) | **391 / 391 (100.0% bit-exact)** | *measured on silicon* |
| Seen benchmark exact accuracy (`137` turns) | **137 / 137 (100.0%)** | *measured on silicon* |
| Held-out benchmark exact accuracy (`125` turns) | **64 / 125 (51.2%)** · sensor reads **79.3%** | *measured on silicon* |
| Blind unseen benchmark (`129` turns) | **62 / 129 (48.1%)** · template tier **66.3%** | *measured on silicon* |
| Multi-sensor distractor swaps (`37` swaps) | **32 / 37 right**, **0 distractors taken** | *measured on silicon* |
| Quarter-Square `QS_MAC` kernel speedup (Pro) | **26.00 cyc/MAC** vs **42.75 cyc/MAC** (`MULS`) = **1.64x** | *measured on silicon* |
| Full turn latency @ `24 MHz` (391-turn mean) | **254.47 ms** (`6.384 ms/byte` prefill, `10.46 ms` head) | *measured on silicon* |

---

## 2. Byte-Level Generative LM Memory & Speed Envelope

Using tied byte embeddings (`V=256`, `d_in = d_h`) and zero-logit-buffer streaming argmax (`0 B` logit array):

| Configuration | Params | INT8 Flash | Packed INT4 Flash (Pro SDK) | Runtime SRAM | MSPM0C1104 (`24 MHz` QS) | STM32U585 (`160 MHz` `__SMLAD`) | ESP32-S3 (`240 MHz` PIE) |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| `L=2, d=16` (`pico-byte-lm-6k`) | `5,120` | **~6.2 KB** | **~5.4 KB** *(layers)* / **~3.4 KB** *(all)* | **~168 B** | `~5.8 ms/B` (`~170 B/s`) | `~52 us/B` (`~19k B/s`) | `~32 us/B` (`~31k B/s`) |
| `L=2, d=24` | `8,448` | **~9.6 KB** | **~8.2 KB** *(layers)* / **~5.1 KB** *(all)* | **~216 B** | `~9.4 ms/B` (`~106 B/s`) | `~85 us/B` (`~11.7k B/s`) | `~52 us/B` (`~19k B/s`) |
| `L=2, d=32` | `12,288` | **~13.8 KB** | **~11.5 KB** *(layers)* / **~7.3 KB** *(all)* | **~264 B** | `~13.6 ms/B` (`~73 B/s`) | `~124 us/B` (`~8k B/s`) | `~75 us/B` (`~13k B/s`) |
| `L=3, d=64` | `40,960` | **~43 KB** | **~30 KB** *(layers)* | **~580 B** | *exceeds 16 KB Flash* | `~415 us/B` (`~2.4k B/s`) | `~248 us/B` (`~4k B/s`) |

*Figures in Section 2 are exact parameter/byte arithmetic combined with measured per-MAC silicon cycle profiles.*
