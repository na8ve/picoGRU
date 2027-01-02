# Module 02: Curating Corpora & Training `Byte-LM` Models

**Duration:** ~20 minutes  
**Demo Files:** [`training/demos/pico-byte-lm-6k/protocol_corpus.txt`](../demos/pico-byte-lm-6k/protocol_corpus.txt) and [`training/demos/pico-byte-gen-6k/board_sentences_corpus.txt`](../demos/pico-byte-gen-6k/board_sentences_corpus.txt)

---

## 1. How `picoGRU` Byte-LM Works

A `picoGRU` Byte-LM operates directly on **raw bytes (`0..255`)** with **tied input/output embeddings** (`FLAG_AUTOREGRESSIVE_TIED`). No BPE tokenizer, no vocabulary dictionary in Flash, and no 256-entry `int32` logit array in SRAM — `n8_mgru_lm_next_token()` scores each byte `0..255` one at a time in a streaming `argmax` loop using `0 B` of logit RAM.

### Ideal `Byte-LM` Use Cases
- Deterministic serial / UART / AT command-to-response formatting (`CMD:TEMP>OK:24.5C`)
- Industrial telemetry status generators (`MODBUS:01:03>CRC=OK`, `BMS:WARN>ERR:HIGH_ESR`)
- Compact constrained autocomplete and structured field expansion on edge nodes

---

## 2. Authoring a High-Signal Corpus

### Format Best Practices
1. **Use an unambiguous delimiter** between prompt and response — `>` is canonical (`PROMPT>RESPONSE`, one per line):
   ```text
   CMD:TEMP>OK:22.8C
   CMD:PUMP:ON>ACK:PUMP_RUNNING
   CMD:VALVE:CLOSE>ACK:CLOSED_0%
   ```
2. **Keep lines concise (`10–48` bytes):** Tiny hidden widths (`d=16` or `d=32`) excel on crisp, consistent grammar patterns.
3. **Avoid accidental contradictions:** If two lines have the exact same prefix (`CMD:STAT>OK` and `CMD:STAT>ERR`), a deterministic argmax LM must average between them. Give distinct states distinct prefixes (`CMD:STAT:OK>`, `CMD:STAT:ERR>`).
4. **Match model width `d` to corpus size:**
   - `d = 16, L = 2` (`~6.4 KB` Flash): best for `6–20` distinct command/response rules (fits `16 KB` MCUs).
   - `d = 32, L = 2` (`~13.9 KB` Flash): best for `20–80` richer industrial protocol patterns.
   - `d = 48, L = 2` (`~24 KB` Flash): best for larger text domains on STM32 / ESP32-S3 / RP2040.

### Supported Input Files in `na8ve Studio`
- Plain `.txt`, `.md`, `.log` (single file or entire folder)
- `.csv` / `.tsv` (pick your Prompt & Reply columns in Step ③ -> `Prompt > Reply` mode!)
- `.jsonl` (pick your Prompt & Reply keys in Step ③!)

---

## 3. Guided Walkthrough in `na8ve Studio`

1. Open **`Train`** -> Step ① -> select **`Byte-LM`**.
2. Click **`✦ Open Demo Training Data`** (or click **`● Browse My Device for Data →`** and open `training/demos/pico-byte-lm-6k/protocol_corpus.txt`).
3. Verify the raw preview on the right shows `✓ COMPATIBLE`, then click **`Continue to Parse & Label →`**.
4. In Step ③ (**Parse Byte-LM Corpus**):
   - Select **`Prompt > Reply`** framing mode.
   - Keep **`Strip Comments (# / //)`** `● ON` and **`Deduplicate`** `● ON`.
   - Confirm the right card reports `✓ Ready for QAT` and lists auto-extracted Chat seed prompts.
   - Click **`Stage LM Corpus → Step ④`**.
5. In Step ④ (**Configure & Train**):
   - Pick `d=16`, `L=2`, `INT8`, `MSPM0C1104`.
   - Click **`Model ID`** and name it `my-proto-lm`.
   - Click **`● Start Hardware-Aware QAT Training`** (completes in `< 1 s` with `na8ve-SDK`!).
6. Click **`Chat with Trained Model →`**:
   - Your corpus's own `PROMPT>` prefixes automatically appear as clickable **Seed Prompt pills**!
   - Click each pill and verify the live C99 integer output, latency (`ms`), and throughput (`tok/s`).

---

## 4. Troubleshooting Checklist

| Symptom | Likely Cause | Fix |
| :--- | :--- | :--- |
| Repetitive or truncated completion | Corpus too large for `d=16` | Increase width to `d=24` or `d=32`, or split into fewer rules |
| Wrong reply for similar prefixes | Shared long prefix (`CMD:SENSOR:A>` vs `CMD:SENSOR:B>`) | Make prefixes distinct earlier (`TEMP>`, `HUM>`, `FLOW>`) |
| `Corpus must be at least 32 bytes` | File has only 1 short line or all lines start with `#` | Add at least 4–8 representative lines |

Proceed to [**Module 03 — Training `Intent` Models**](03-training-intent-models.md).
