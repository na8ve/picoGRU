# Module 04: Multi-Channel `Sense` Telemetry, Z-Score Q8 & Silicon Deployment

**Duration:** ~25 minutes  
**Demo Files:** [`training/demos/pico-sensor-4k/bms_telemetry.csv`](../demos/pico-sensor-4k/bms_telemetry.csv) and [`motor_vibration_sense.csv`](../demos/pico-sensor-4k/motor_vibration_sense.csv)

---

## 1. How `picoGRU` Continuous `Sense` Models Work

Industrial and IoT microcontrollers sample continuous numeric channels every tick (`1 Hz` to `10 kHz`): battery cell voltages, motor currents, RMS vibration, temperature slope, or RS-485 bus jitter.

A **`Sense`** `picoGRU` model processes **one time step at a time (`T = 1`)** in pure integer math:
1. **On-chip Z-score quantization (`n8_mgru_quantize_input_q8`):** Each raw channel `x_i` (in Q8 fixed-point, i.e. `value * 256`) is normalized using stored per-channel `in_mean_q8` and `in_inv_q8` (`1 / std`) computed automatically during training — zero floating-point division on the MCU!
2. **Recurrent temporal state (`n8_mgru_step_continuous`):** Captures subtle multi-step trends (like slow thermal runaway or creeping ESR impedance) using `<= 200 B` of SRAM.
3. **Dual outputs (`n8_mgru_classify`):**
   - **Fault / state class (`predicted_class`)** with winning score & margin.
   - **L1 Hidden-State Drift (`drift_l1_q5`):** Measures Manhattan distance from the learned `normal` (`class 0`) hidden-state centroid — detecting **unseen anomalies** even if they don't match a known fault class!

---

## 2. Preparing Real Sensor CSVs

Your sensor log CSV should contain numeric columns plus a trailing (or selectable) string label column:

```csv
current_a,vib_rms,temp_c,rpm_err,label
4.12,1.10,38.1,2.0,normal
4.18,1.14,38.2,2.4,normal
...
4.65,4.30,52.0,6.1,bearing_wear
...
9.40,2.25,68.5,22.0,motor_overload
```

### Critical Best Practices
- **Exclude timestamps & sample IDs:** In Step ③, click any non-physical column (like `timestamp_ms`, `seq_id`, `device_id`) to toggle it **`○ OFF`** — otherwise the model will memorize time instead of physics!
- **Put `normal` first:** The trainer computes the L1 drift centroid from **`class 0` (the first label seen in your CSV)**. Always list `normal` / healthy baseline rows first!
- **Contiguous windows per class:** Because training slices sliding windows of length `T` (default `T = 12`, stride `T / 4`), keep at least `12–20` consecutive rows per state/fault block.
- **Multi-file folder option:** If your data logger saves `normal.csv`, `bearing_wear.csv`, and `overload.csv` as separate files in one directory, select the folder with **`✓ Use Folder`** in Step ② and click **`Filename`** as your Target Label Column in Step ③!

---

## 3. Guided Walkthrough: Train, Test in Chat, & Compile to Silicon

1. In **`Train`** -> Step ① -> choose **`Sense`** -> click **`✦ Open Demo Training Data`**.
2. Select `training/demos/pico-sensor-4k/motor_vibration_sense.csv` (or `bms_telemetry.csv`).
3. Click **`Continue to Parse & Label →`**.
4. In Step ③ (**Map Sensor Channels & Labels**):
   - Verify the 4 numeric channels (`✓ current_a`, `✓ vib_rms`, `✓ temp_c`, `✓ rpm_err`) are `● ON`.
   - Confirm **`label`** is selected as the Target Label Column and **`T=12`** window length is active.
   - Review the **Z-Score Input Channels (`min / mean / max`)** table and **Class Distribution** bars on the right.
   - Click **`Stage Sensor CSV → Step ④`**.
5. In Step ④:
   - Choose `d=16`, `L=2`, `INT8`, `MSPM0C1104`, name it `my-motor-sense`, and click **`● Start Hardware-Aware QAT Training`**.
6. Click **`Chat with Trained Model →`**:
   - `na8ve Studio` automatically extracts live Q8 telemetry test seeds for every class (`normal`, `bearing_wear`, `motor_overload`)!
   - Click each seed pill to watch real-time C99 integer classification, L1 drift bars, and `ms · tok/s` throughput!
7. Click **`Compile`** tab:
   - Select `my-motor-sense`, choose your Target MCU (`MSPM0C1104`, `STM32U585`, `ESP32-S3`) and Toolchain (`open-c99` for the free portable scalar C99 project, up to `10 KB`, or any of the 7 OEM IDEs with na8ve SDK Pro), keep **`Host cc -Werror Parity`** `● ON`, and click **`● Compile & Verify C99`**.
8. Click **`Verify`** tab -> **`● Run Full Suite`** to confirm all runtime unit tests and must-fail controls pass before flashing hardware!

---

## 4. Deploying on Your Own External Sensor Folder

When your real oscilloscope, PLC, or bench CSV logs live outside `picoGRU` (e.g. in `Documents/sensor_logs`):
1. Open **`Train`** -> Step ② (**Browse Folders**).
2. Click **`🔒 Documents`** (or click **`Path:`** and paste your folder path).
3. Review the **`🔒 Folder Access Approval`** prompt and click **`✓ Allow (Session)`** or **`✓ Allow & Remember`**.
4. Parse, train, verify, and click **`🔒 Scope`** anytime to revoke external folder access when finished.
