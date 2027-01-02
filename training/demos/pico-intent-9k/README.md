# Demo Training Data — `pico-intent-9k`

**Target Family:** `Intent` (`p_max` temporal max-pooling natural-language classifier)  
**Target Hardware:** TI LP-MSPM0C1104 (`16 KB` Flash / `1 KB` SRAM), STM32U585, Seeed XIAO ESP32-S3  
**Guide Reference:** [Module 03 — Authoring, Balancing & Labeling `Intent` Models](../../guide/03-training-intent-models.md)

## Included Demo Files
1. **`launchpad_intents.csv`**: Clean, balanced 48-row / 8-class MCU assistant dataset with `text`, `label`, and `reply` columns (`greeting`, `identity`, `read_temp`, `read_humidity`, `led_on`, `led_off`, `memory_specs`, `out_of_scope`).
2. **`launchpad_intents.jsonl`**: Same 48-row dataset in JSON Lines format (`{"text": "...", "label": "...", "reply": "..."}`).
3. **`raw_unlabeled_practice.txt`**: 12 raw unlabeled utterances designed specifically to practice **`na8ve Studio` Step ③'s Interactive Row Labeler**!

## Try It in `na8ve Studio`
1. Click **`Train`** -> Step ① -> select **`Intent`** -> **`✦ Open Demo Training Data`**.
2. Pick **`launchpad_intents.csv`** (or **`launchpad_intents.jsonl`**) -> **`Continue to Parse & Label →`**.
3. Verify the mapped columns (`text`, `label`, `reply`) and balanced class gauges (`8 classes · 48 labeled`), then click **`Stage Intent JSONL → Step ④`**.
4. Pick `d=24`, `L=2`, `INT8`, name it `demo-intent`, and click **`● Start Hardware-Aware QAT Training`**.
5. Click **`Chat with Trained Model →`** and type `"hello there"`, `"turn on the led"`, `"how much flash?"`, or `"sing a song"` to see instant live C99 integer intent responses!
