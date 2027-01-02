# Demo Training Data — `pico-sensor-4k`

**Target Family:** `Sense` (Continuous `T=1` multi-channel telemetry classifier + L1 drift anomaly head)  
**Target Hardware:** Any MCU (`>= 4 KB` Flash / `>= 512 B` SRAM — fits TI LP-MSPM0C1104, STM32U585, ESP32-S3)  
**Guide Reference:** [Module 04 — Multi-Channel `Sense` Telemetry & Silicon Deployment](../../guide/04-training-sense-telemetry-models.md)

## Included Demo Files
1. **`bms_telemetry.csv`**: 72-row, 6-channel, 4-class battery management pack log (`cell_v_min`, `cell_v_delta`, `pack_curr_a`, `cell_temp_c`, `dtemp_dt`, `esr_mohm` -> `normal`, `cell_imbalance`, `high_esr_aging`, `thermal_runaway_early`). Notice `normal` appears first so `class 0` sets the L1 hidden-state drift centroid!
2. **`motor_vibration_sense.csv`**: 60-row, 4-channel, 3-class industrial AC motor telemetry log (`current_a`, `vib_rms`, `temp_c`, `rpm_err` -> `normal`, `bearing_wear`, `motor_overload`) plus an intentional `timestamp_ms` column so you can practice toggling a non-physical channel **`○ OFF`** in Step ③!

## Try It in `na8ve Studio`
1. Click **`Train`** -> Step ① -> select **`Sense`** -> **`✦ Open Demo Training Data`**.
2. Pick **`bms_telemetry.csv`** (or **`motor_vibration_sense.csv`**) -> **`Continue to Parse & Label →`**.
3. In Step ③, toggle physical feature channels ON (and toggle `timestamp_ms` OFF if using `motor_vibration_sense.csv`), confirm `label` is selected, inspect the Z-score `min/mean/max` table, and click **`Stage Sensor CSV → Step ④`**.
4. Pick `d=16`, `L=2`, `INT8`, name it `demo-sense`, and click **`● Start Hardware-Aware QAT Training`**.
5. Click **`Chat with Trained Model →`** and click each auto-extracted live Q8 telemetry seed pill to watch real-time C99 classification and L1 drift bars!
