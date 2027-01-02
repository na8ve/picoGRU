# Module 03: Authoring, Balancing & Labeling `Intent` Models

**Duration:** ~20 minutes  
**Demo Files:** [`training/demos/pico-intent-9k/launchpad_intents.csv`](../demos/pico-intent-9k/launchpad_intents.csv), [`launchpad_intents.jsonl`](../demos/pico-intent-9k/launchpad_intents.jsonl), and [`raw_unlabeled_practice.txt`](../demos/pico-intent-9k/raw_unlabeled_practice.txt)

---

## 1. How `picoGRU` Intent Classifiers Work

Unlike generative LMs, an **`Intent`** model reads a user's natural-language utterance byte-by-byte through a recurrent **picoGRU** encoder, applies **temporal max-pooling (`p_max`)** across the sequence so key words anywhere in the sentence are captured, and classifies the result into one of $C$ discrete classes (`cid = 0 .. C-1`) with a winning integer score and confidence margin.

In production firmware (like our silicon-verified `pico-intent-9k` on TI `LP-MSPM0C1104`), the MCU maps `cid` directly to:
- A deterministic **English reply string** (e.g. `cid=38` -> `"hello! i am this launchpad..."`), OR
- A policy-gated **hardware action** (e.g. `lights_on`, `fan_speed_high`, `emergency_stop`).

---

## 2. Dataset Design Rules for High Accuracy

1. **Provide `4–12` diverse phrasings per class:** Include formal, casual, short, and question phrasings for every intent:
   ```csv
   text,label,reply
   turn on the led,led_on,LED1 is now on.
   switch led1 on please,led_on,LED1 is now on.
   enable board light,led_on,LED1 is now on.
   led on,led_on,LED1 is now on.
   ```
2. **Keep classes balanced:** Watch the **Class Balance** thin gauges in Step ③. If one class has 30 examples and another has 2, the classifier will bias toward the majority class.
3. **Include an `out_of_scope` / `fallback` class:** Add 4–8 unrelated examples (`what is the capital of spain?`, `tell me a joke`, `order pizza`) mapped to an `out_of_scope` label so the MCU replies gracefully instead of triggering a false actuator command.
4. **Always verify class order:** `na8ve Studio` preserves **exact first-seen class order** matching the native trainer and writes `class_replies` into `<modelId>.meta.json` automatically.

---

## 3. Two Ways to Prepare Data in Step ③

### Path A: Pre-Labeled `.csv`, `.tsv`, or `.jsonl`
1. In **`Train`** -> Step ① -> choose **`Intent`** -> click **`✦ Open Demo Training Data`**.
2. Select `training/demos/pico-intent-9k/launchpad_intents.csv`.
3. In Step ③, confirm the auto-mapped columns:
   - **Text Column:** `text`
   - **Label Column:** `label`
   - **Optional Chat Reply Column:** `reply`
4. Inspect the **Class Balance** bars (`8 classes · 48 labeled`), click **`Stage Intent JSONL → Step ④`**, train, and click **`Chat with Trained Model →`**.

### Path B: Raw Unlabeled `.txt` (Interactive Row Labeler!)
Have raw serial logs or user transcripts with no labels yet?
1. Select `training/demos/pico-intent-9k/raw_unlabeled_practice.txt` in Step ②.
2. Advance to Step ③ (**Parse & Label Intents**). Notice the amber warning: `12 rows still unlabeled`.
3. Use the **Interactive Labeler** right inside the left card:
   - Click the **`Click to type new class label…`** input, type e.g. `led_on`, and press **`Enter`** (or click **`Tag ↵`**).
   - Once a class exists, it appears as a **1-click class pill** so you can tag the remaining rows in seconds!
   - Use **`◀`** and **`▶`** to review or fix any row.
4. As soon as you have `>= 2` classes and `>= 4` labeled rows, **`Stage Intent JSONL → Step ④`** lights up automatically!

*(Bonus: If you organize a folder with one `.txt` file per class — e.g. `led_on.txt`, `led_off.txt`, `temp.txt` — click **`✓ Use Folder`** in Step ② and toggle **`Use Filename as Class Label`** to `● ON` in Step ③!)*

Proceed to [**Module 04 — Multi-Channel `Sense` Telemetry & Silicon Deployment**](04-training-sense-telemetry-models.md).
