# Demo Training Data — `pico-byte-lm-6k`

**Target Family:** `Byte-LM` (`L=2, d=16, V=256`, uniform INT8, `~6.4 KB` Flash, `168 B` SRAM)  
**Target Hardware:** TI LP-MSPM0C1104 (`16 KB` Flash / `1 KB` SRAM), WCH CH32V003, RP2040, Seeed XIAO ESP32-S3  
**Guide Reference:** [Module 02 — Training `Byte-LM` Models](../../guide/02-training-byte-lm-models.md)

## Included Demo File
- **`protocol_corpus.txt`**: Compact 16-line microcontroller UART/AT command-to-response protocol corpus (`PROMPT>RESPONSE` format) with `#` comments to demonstrate Step ③ comment stripping and pair extraction.

## Try It in `na8ve Studio`
1. Click **`Train`** -> Step ① -> select **`Byte-LM`**.
2. Click **`✦ Open Demo Training Data`** (or browse into `training/demos/pico-byte-lm-6k/protocol_corpus.txt`).
3. Click **`Continue to Parse & Label →`**, select **`Prompt > Reply`** mode, verify `✓ Ready for QAT`, and click **`Stage LM Corpus → Step ④`**.
4. Keep `d=16`, `L=2`, `INT8`, `MSPM0C1104`, name it `demo-lm-6k`, and click **`● Start Hardware-Aware QAT Training`**.
5. Click **`Chat with Trained Model →`** and test the auto-extracted seed prompts (`CMD:TEMP>`, `CMD:PUMP:ON>`, `CMD:PING>`, etc.)!
