# picoGRU — Bare-Metal Language & Sequence Models for Microcontrollers

**Byte-level language, intent classification, and continuous sensor sequence models running inside 1 KB to 512 KB of SRAM — with zero `malloc`, zero `<math.h>`, zero FPU, and zero NPU.**

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![C99: Zero Malloc](https://img.shields.io/badge/C99-zero--malloc-green.svg)](include/picogru_mcu.h)
[![Silicon Verified](https://img.shields.io/badge/silicon-TI%20MSPM0C1104%20(1KB%20RAM)-orange.svg)](docs/BENCHMARKS.md)

---

## Why `picoGRU` on Microcontrollers?

Transformers require an $O(T)$ KV cache that blows past kilobyte-scale SRAM after a handful of tokens. Standard GRUs require dense hidden-to-hidden matrix multiplications ($U_z h_{t-1}, U_h h_{t-1}$) at every step.

**Minimal Gated Recurrent Units (`picoGRU`)** remove hidden-to-hidden matrix multiplies altogether:

$$z_t = \mathrm{sigmoid}(W_z x_t + b_z), \qquad \tilde{h}_t = W_h x_t + b_h, \qquad h_t = (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t$$

On bare-metal silicon, that gives four decisive advantages:
1. **Zero KV Cache ($O(d)$ State SRAM):** Persistent recurrent state is a single `int16` Q13 vector per layer — provably convex-bounded inside $[-32512, +32512]$ with **zero overflow, zero LayerNorm, zero `sqrt`, and zero divisions**.
2. **Zero-Logit-Buffer Byte-Level Decoding:** Storing 256 `int32` output logits requires 1,024 bytes (100% of a TI MSPM0C1104's SRAM). `picogru_mcu.h` projects tied embeddings `E[0..255]` **one byte at a time** in 8 bytes of registers, tracking exact `argmax` or Top-K LFSR candidates with **0 B logit RAM**.
3. **256-Entry / 64-Entry Flash Sigmoid LUTs:** Replaces `exp()` with a single table lookup (`uint16` Q8 in `[0, 256]`).
4. **Runs on $0.16 Silicon:** Verified bit-for-bit on a **TI LP-MSPM0C1104** (Arm Cortex-M0+, `16 KB` Flash, `1 KB` SRAM, `24 MHz`, no FPU) with **544 B of verified stack headroom**.

---

## Released Open-Source Models (`models/`)

All models are distributed in the self-describing, CRC-16/Modbus-verified [`.mgru` ABI v1 format](docs/MGRU-FORMAT-SPEC.md) under **Apache-2.0**:

| Model Checkpoint | Family | Architecture | `.mgru` Flash | Runtime SRAM | Verified Target Fit |
| :--- | :--- | :--- | ---: | ---: | :--- |
| **[`pico-intent-9k.mgru`](models/pico-intent-9k.meta.json)** | Intent / Command Classifier (`V=64`, `p_max`) | `L=2, d_emb=16, d_h=44, 43 cls` | **9,308 B** | **348 B** | **TI MSPM0C1104** (*silicon verified 391/391 exact*), STM32U585, ESP32-S3 |
| **[`pico-byte-gen-6k.mgru`](models/pico-byte-gen-6k.meta.json)** | Byte-by-Byte English Sentence Generator (`V=256`, tied, `5,120` w) | `L=2, d=16` (`64 B` state, `0 B` logit RAM) | **6,464 B** | **144 B** | **TI MSPM0C1104** (*silicon verified 6/6 exact, 100.4 tok/s scalar gen*), CH32V003, RP2040 |
| **[`pico-byte-lm-6k.mgru`](models/pico-byte-lm-6k.meta.json)** | Byte-Level Protocol LM (`V=256`, tied) | `L=2, d=16` (streaming argmax) | **6,464 B** | **168 B** | **TI MSPM0C1104** (`16 KB` / `1 KB`), CH32V003, RP2040, ESP32-S3 |
| **[`pico-sensor-4k.mgru`](models/pico-sensor-4k.meta.json)** | Continuous Telemetry Anomaly (`T=1`, drift) | `L=2, d_in=6, d_h=16, 4 cls` | **1,676 B** | **168 B** | Any MCU (`>= 4 KB` Flash / `>= 512 B` SRAM) |

---

## How To: Install and Launch the na8ve Studio CLI from Releases

**`na8ve Studio`** lets you explore every `.mgru` model, check Flash/SRAM board budgets, chat live with per-model seed prompts and `ms · tok/s` speed telemetry, parse your own training data with least-privilege folder permissions, compile C99 / OEM targets, and run the `-Werror` verification controls. It ships as two standalone executables on [Releases](https://github.com/na8ve/picoGRU/releases/latest):

| Executable | What it is |
| :--- | :--- |
| `na8ve-studio` | The Studio: a full-screen terminal UI, a slash-command console, and scriptable commands |
| `na8ve-sdk` | The SDK command line: `train`, `compile`, `bom`, `inspect`, `ondevice`, `license`, `upgrade` |

### 1. Install from Releases

The installer downloads the archive for your OS and CPU, **verifies its SHA-256 against the release's `SHA256SUMS`**, and installs both executables into `~/.na8ve/bin` (`%USERPROFILE%\.na8ve\bin` on Windows).

```powershell
# Windows (PowerShell); also adds %USERPROFILE%\.na8ve\bin to your user PATH
irm https://github.com/na8ve/picoGRU/releases/latest/download/install.ps1 | iex
```

```bash
# macOS / Linux
curl -fsSL https://github.com/na8ve/picoGRU/releases/latest/download/install.sh | bash

# If the installer says so, add the folder to your PATH (e.g. in ~/.bashrc or ~/.zshrc)
export PATH="$HOME/.na8ve/bin:$PATH"

# A specific version instead of the latest
curl -fsSL https://github.com/na8ve/picoGRU/releases/latest/download/install.sh | bash -s -- --version v1.0.5
```

**Prefer to download by hand?** From the [latest release](https://github.com/na8ve/picoGRU/releases/latest), take `na8ve-studio-<version>-<os>-<arch>` (`windows-x64.zip`, `linux-x64` / `linux-arm64` / `macos-x64` / `macos-arm64` `.tar.gz`) and `SHA256SUMS`. Then check the file and unpack it somewhere on your `PATH`:

```bash
sha256sum --ignore-missing -c SHA256SUMS                          # Linux  (macOS: shasum -a 256 -c SHA256SUMS --ignore-missing)
tar -xzf na8ve-studio-v1.0.5-linux-x64.tar.gz
```

```powershell
(Get-FileHash .\na8ve-studio-v1.0.5-windows-x64.zip -Algorithm SHA256).Hash   # compare with the line in SHA256SUMS
Expand-Archive .\na8ve-studio-v1.0.5-windows-x64.zip -DestinationPath .\na8ve-studio
```

Open a new terminal and check the install:

```bash
na8ve-studio --version
na8ve-sdk --help
```

### 2. Launch it inside a picoGRU workspace

Studio finds the models, examples and training demos in a cloned `picoGRU` folder (or the folder named by `NA8VE_WORKSPACE`):

```bash
git clone https://github.com/na8ve/picoGRU.git
cd picoGRU

na8ve-studio                 # the full-screen terminal UI (Ctrl+T switches dark / light)
na8ve-studio repl            # the slash-command console (switch live with /tui and /console)
```

### 3. Run commands from a script

Every workflow is also a plain command; add `--json` for machine-readable output:

```bash
na8ve-studio models                              # every .mgru checkpoint, its footprint and CRC-16 status
na8ve-studio inspect pico-intent-9k              # header, SHA-256 and MCU fit matrix
na8ve-studio run pico-byte-lm-6k "CMD:TEMP>"     # live pure-integer C99 inference
na8ve-studio train --task byte-lm --corpus training/demos/pico-byte-lm-6k/protocol_corpus.txt --id my-lm
na8ve-studio compile pico-byte-lm-6k --target mspm0c1104 --oem open-c99 --out build/lm6k   # portable C99 + CMake project
na8ve-studio bom --task intent --flash 16 --sram 1024
na8ve-studio boards                              # connected USB dev boards and installed OEM toolkits
na8ve-studio verify                              # C99 -Werror tests, golden parity and must-fail controls
na8ve-studio --help                              # every command and option
```

### 4. Pro features (optional)

Everything above is free for models up to 10 KB: INT8 training and the portable scalar C99 compile (`--oem open-c99`). What the free tier trains and compiles is for **personal and non-commercial research use only** ([terms](LICENSE-SDK.txt)); shipping it in a commercial product needs Pro or Enterprise. The one exception is the zoo: a free-tier compile of an unmodified model from `models/` is Apache-2.0 like the model, commercial use included (section 1(e)). The Pro SDK (INT4 / mixed-precision training and compiling, models over 10 KB, silicon-tuned SIMD kernels, OEM IDE exporters, the silicon BOM optimizer, on-device training export) unlocks with a licence from na8ve.com:

```bash
na8ve-sdk license status             # what this machine is licensed for
na8ve-sdk upgrade                    # buy na8ve SDK Pro ($20/month, up to 3 machines) in your browser
na8ve-sdk upgrade --plan enterprise-team   # Enterprise Team ($200/month, 10 seats, floating licences)
na8ve-sdk license refresh            # renew the licence on this machine
```

The licence is installed to `~/.na8ve/sdk/license.n8lic`, and both executables find it there. Only `upgrade` and `license refresh | manage | seats` go online; every other command runs offline.

### 5. Or use Studio in the browser

[**studio.na8ve.com**](https://studio.na8ve.com) runs Studio in Chrome or Edge with nothing to install: chat with the zoo models in your browser (the open C runtime, compiled to WebAssembly), export open C99 projects, and talk to a board over WebSerial. Sign in with a na8ve.com account for server-side training and compiling.

---

## Training Hub, Demo Datasets & Guide Modules (`training/`)

Ready-to-train demo datasets for every model family plus a 4-module hands-on guide live in [`training/`](training/README.md):

- **Demo Training Sub-Folders (`training/demos/`):** [`pico-byte-gen-6k/`](training/demos/pico-byte-gen-6k/README.md), [`pico-byte-lm-6k/`](training/demos/pico-byte-lm-6k/README.md), [`pico-intent-9k/`](training/demos/pico-intent-9k/README.md) (CSV, JSONL, and unlabeled practice `.txt`), and [`pico-sensor-4k/`](training/demos/pico-sensor-4k/README.md) (BMS 6-channel & motor vibration CSVs).
- **4-Module Guide (`training/guide/`):** [01 Foundations & Memory Budgets](training/guide/01-foundations-and-memory-budgets.md), [02 Byte-LM Models](training/guide/02-training-byte-lm-models.md), [03 Intent Models](training/guide/03-training-intent-models.md), [04 Sense Telemetry & Silicon Deployment](training/guide/04-training-sense-telemetry-models.md).

---

## 60-Second Quickstart (Host C99)

Zero external dependencies — just any ANSI C99 compiler (`cc`, `gcc`, or `clang`):

```bash
# 1. Build and run the C99 unit tests + must-fail verification controls
cc -std=c99 -O2 -Wall -Wextra -Werror -Iinclude tests/test_picogru_mcu.c -o build_test
./build_test

# 2. Verify the must-fail recurrent-state control catches a broken state update
cc -std=c99 -O2 -DMGRU_CTRL_ZERO_STATE=1 -Iinclude tests/test_picogru_mcu.c -o build_ctrl
./build_ctrl   # Exits non-zero (rc=2): proves state recurrence is load-bearing

# 3. Run all released .mgru models (Byte-LM, Intent, Telemetry) on host C99
make -C examples/host_quickstart run
```

### Minimal C99 Integration (Byte-Level LM in < 20 Lines)

```c
#define PICOGRU_MCU_IMPLEMENTATION
#include "picogru_mcu.h"

static int16_t h_buf[2 * 16];
static int8_t  scratch_a[16], scratch_b[16];

n8_mgru_model_t model;
n8_mgru_state_t st = { h_buf, NULL, scratch_a, scratch_b, 0, 0x12345678u, 0 };

n8_mgru_init_from_blob(model_blob, sizeof(model_blob), &model);
n8_mgru_state_reset(&model, &st);

/* Prefill prompt bytes */
const char *prompt = "CMD:TEMP>";
for (const char *p = prompt; *p; ++p) {
    n8_mgru_step_token(&model, &st, (uint8_t)*p, 0u);
}

/* Stream next bytes with 0 B logit buffer */
for (int i = 0; i < 24; ++i) {
    n8_mgru_lm_result_t out;
    n8_mgru_lm_next_token(&model, &st, &out);
    putchar((int)out.next_token);
    if (out.next_token == '\n') break;
    n8_mgru_step_token(&model, &st, out.next_token, 0u);
}
```

---

## Board Reference Examples (`examples/`)

| Board | Silicon | Memory Budget | Example Directory |
| :--- | :--- | :--- | :--- |
| **TI LP-MSPM0C1104** | Arm Cortex-M0+ @ 24 MHz | `16 KB` Flash / `1 KB` SRAM | [`examples/mspm0c1104/`](examples/mspm0c1104/) |
| **STM32U585 / UNO Q** | Arm Cortex-M33 @ 160 MHz | `2 MB` Flash / `786 KB` SRAM | [`examples/stm32u585/`](examples/stm32u585/) |
| **Seeed XIAO ESP32-S3** | Dual Xtensa LX7 @ 240 MHz | `8 MB` XIP Flash / `512 KB` SRAM | [`examples/esp32s3/`](examples/esp32s3/) |
| **Host C99 Runner** | x86_64 / ARM64 | Portable C99 reference | [`examples/host_quickstart/`](examples/host_quickstart/) |

---

## Repository Layout

```text
picoGRU/
  include/picogru_mcu.h         # Apache-2.0 zero-malloc scalar INT8 C99 runtime
  models/                      # Verified .mgru checkpoints & model cards
  examples/                    # TI MSPM0C1104, STM32U585, ESP32-S3, host quickstart
  tests/                       # C99 unit tests, model parity tests & must-fail controls
  docs/                        # .mgru ABI v1 spec, silicon benchmarks, Pro SDK matrix
  training/                    # Studio training guides & demo datasets
```
