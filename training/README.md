# `picoGRU` Training Hub & Guide

Welcome to the hands-on training center for **`picoGRU`** and **`na8ve Studio`** — everything you need to go from raw text, command logs, or sensor CSVs to bit-exact, zero-malloc ANSI C99 **picoGRU** checkpoints running on microcontrollers with as little as **16 KB Flash and 1 KB SRAM**.

---

## Quick Start in `na8ve Studio` (2 Minutes)

Install the standalone **`na8ve-studio` + `na8ve-sdk`** release binaries from [Releases](https://github.com/na8ve/picoGRU/releases), then run from your cloned `picoGRU` workspace:

```bash
na8ve-studio
```

1. Click the **`Train`** tab in **na8ve Studio**.
2. **Step ① (`Task & Source`):** Choose **Byte-LM**, **Intent**, or **Sense**, then click **`✦ Open Demo Training Data`** (or **`● Browse My Device for Data →`**).
3. **Step ② (`Browse Folders`):** `na8ve Studio` starts safely inside `training/demos/` (repo-only scope by default — accessing any folder outside the cloned `picoGRU` repo prompts for your explicit approval). Click any demo folder and select a training file.
4. **Step ③ (`Parse & Label`):** Review auto-detected columns/framing, toggle feature channels or interactively tag unlabeled lines, verify the green `✓ Ready` badge, and click **`Stage ... → Step ④`**.
5. **Step ④ (`Configure & Train`):** Adjust hidden width (`d`), depth (`L`), precision (`INT8` / `Mixed` / `INT4`), and target MCU while watching the live Flash & SRAM meters, then click **`● Start Hardware-Aware QAT Training`**.
6. Click **`Chat with Trained Model →`** to test your brand-new `.mgru` checkpoint live on the pure-integer C99 runtime, or **`Compile →`** to export auditable C99 / OEM IDE firmware!

---

## Demo Training Folders (`training/demos/`)

Each released model family has its own dedicated demo folder with ready-to-train data and a model-specific walkthrough:

| Demo Folder | Model Family | Demo Data Files | Target Silicon Fit |
| :--- | :--- | :--- | :--- |
| [`demos/pico-byte-gen-6k/`](demos/pico-byte-gen-6k/README.md) | **Byte-LM** (`V=256`, tied, `5,120` w) | `board_sentences_corpus.txt` (English Q&A) | TI LP-MSPM0C1104 (*silicon verified 6/6 exact*), CH32V003, RP2040 |
| [`demos/pico-byte-lm-6k/`](demos/pico-byte-lm-6k/README.md) | **Byte-LM** (`V=256`, tied) | `protocol_corpus.txt` | TI LP-MSPM0C1104 (`16 KB` / `1 KB`), RP2040, ESP32-S3 |
| [`demos/pico-intent-9k/`](demos/pico-intent-9k/README.md) | **Intent** (`p_max` classifier) | `launchpad_intents.csv`, `launchpad_intents.jsonl`, `raw_unlabeled_practice.txt` | TI LP-MSPM0C1104, STM32U585, ESP32-S3 |
| [`demos/pico-sensor-4k/`](demos/pico-sensor-4k/README.md) | **Sense** (Continuous `T=1`) | `bms_telemetry.csv` (6 ch / 4 cls), `motor_vibration_sense.csv` (4 ch / 3 cls) | Any MCU (`>= 4 KB` Flash / `>= 512 B` SRAM) |

---

## Structured Guide Modules (`training/guide/`)

Work through the four self-paced modules in order to master custom microcontroller AI engineering:

1. [**Module 01 — Foundations, `picoGRU` Math & Silicon Memory Budgets**](guide/01-foundations-and-memory-budgets.md)  
   *How `picoGRU` replaces heavy matrix gates with integer-friendly linear recurrences, how QAT aligns training with `include/picogru_mcu.h`, and how to budget Flash & SRAM before training.*
2. [**Module 02 — Curating Corpora & Training `Byte-LM` Models**](guide/02-training-byte-lm-models.md)  
   *Designing high-signal `PROMPT>REPLY` and protocol datasets, tuning framing/deduplication in Step ③, verifying streaming zero-logit-RAM generation, and diagnosing underfitting vs. memorization.*
3. [**Module 03 — Authoring, Balancing & Labeling `Intent` Models**](guide/03-training-intent-models.md)  
   *Structuring CSV/JSONL intent tables, using `na8ve Studio`'s interactive labeler on raw `.txt` logs, balancing class distributions, adding out-of-scope guardrails, and binding human-readable Chat replies.*
4. [**Module 04 — Multi-Channel `Sense` Telemetry, Z-Score Q8 & Silicon Deployment**](guide/04-training-sense-telemetry-models.md)  
   *Preparing real ADC/IMU/BMS/motor CSV streams, selecting feature channels (`d_in`), understanding Q8 normalization & L1 hidden-state drift, compiling to C99 / OEM IDEs, and running must-fail controls.*

---

## Folder Permissions & Security Model

Because **na8ve Studio** runs on your workstation as a local developer tool, it enforces **least-privilege folder access**:
- On launch, file browsing is **strictly confined to your cloned `picoGRU` repository** (starting in `training/demos/`).
- The CLI **never defaults to filesystem root (`C:\`, `/`) or home directory access**.
- Attempting to browse outside `picoGRU` triggers an explicit **`🔒 Folder Access Approval`** prompt (`Allow Session`, `Allow & Remember`, or `Deny`), and approved external paths can be audited or revoked anytime via **`🔒 Scope`** or `/permissions` / `/revoke`.
