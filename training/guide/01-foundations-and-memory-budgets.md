# Module 01: Foundations, `picoGRU` Math & Silicon Memory Budgets

**Duration:** ~15 minutes  
**Prerequisites:** `picoGRU` cloned locally + standalone `na8ve-studio` & `na8ve-sdk` binaries installed

---

## 1. Why `picoGRU` Exists for Microcontrollers

Standard Transformers require quadratic attention matrices ($O(T^2)$) and multi-megabyte KV caches — impossible on a `$0.16` Arm Cortex-M0+ with `16 KB` Flash and `1 KB` SRAM. Even classic GRUs/LSTMs double parameter count with recurrent hidden-to-hidden matrices (`U_z`, `U_r`, `U_h`).

**`picoGRU`** is our microcontroller-native, minimal gated recurrent unit engineered specifically for **bare-metal integer silicon**:

1. **Input-only gating (no hidden-to-hidden matrix multiplies):**
   $$z_t = \text{LUT}_{\text{sigmoid}}(W_z x_t + b_z), \qquad \tilde{h}_t = \text{clip}(W_h x_t + b_h), \qquad h_t = (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t$$
2. **Constant $O(1)$ SRAM per step:** Only the current hidden vector `h[L][d_h]` (`int16_t` Q5.8) and two tiny scratch vectors persist in RAM. Whether you process 10 bytes or 10,000,000 sensor samples, SRAM usage never grows.
3. **Zero floating-point hardware required:** Every multiply-accumulate runs in integer arithmetic (`int8`/`int4` weights, `int32` accumulators, precomputed 64- or 256-entry sigmoid LUT) inside [`include/picogru_mcu.h`](../../include/picogru_mcu.h).
4. **Hardware-Aware Quantization-Aware Training (QAT):** During Stage 2 of training, weights, activations, and LUT lookups are rounded onto the exact same fixed-point grid executed by the C99 runtime — giving **bit-exact parity** between your laptop and physical silicon.

---

## 2. Picking the Right Model Family

| Family | Best For | Input | Output | Typical Footprint |
| :--- | :--- | :--- | :--- | :--- |
| **`Byte-LM`** | Protocol handlers (`AT`, `CMD:`, `Modbus`), concise text completions, embedded status formatting | Raw UTF-8 bytes (`V=256`) | Streaming next-byte tokens (zero logit RAM buffer!) | `6 KB – 14 KB` Flash · `144 – 264 B` SRAM |
| **`Intent`** | Voice-transcript commands, local serial assistants, FAQ/spec lookup, actuator triggers | Short ASCII text strings | Class ID `cid` + confidence score + margin + English reply | `4 KB – 12 KB` Flash · `160 – 368 B` SRAM |
| **`Sense`** | BMS thermal runaway, motor bearing wear, IMU gestures, RS-485 bus health, ADC anomaly alerts | Multi-channel numeric vectors (`d_in` channels) | Fault/state class ID + L1 hidden-state drift score | `1.5 KB – 5 KB` Flash · `120 – 200 B` SRAM |

---

## 3. Calculating Your Silicon Budget Before Training

Before training a custom model, check your target MCU's usable Flash and SRAM after firmware overhead:

- **Static Runtime SRAM (bytes):**
  $$\text{SRAM} \approx 2 \cdot L \cdot d_h + \text{pool} + 2 \cdot \max(d_{\text{in}}, d_h) + 44$$
  For `L = 2, d_h = 16`, total static SRAM is only **`168 bytes`** — leaving over `80%` of a `1 KB` Cortex-M0+ SRAM free for UART buffers and stack!
- **Flash Footprint (`.mgru` blob bytes):**
  - **Byte-LM (`V = 256`, tied embeddings):** `~64 + 512 + 256 * d_h + L * 2 * d_h^2 * bytes_per_weight + 512`
  - **Intent (`V = 128`, `d_in <= 16`):** `~64 + 512 + 128 * d_in + L * 2 * d_h^2 * bytes_per_weight + C * d_h`
  - **Sense (`d_in` numeric channels):** `~64 + 512 + L * 2 * d_h * d_in * bytes_per_weight + C * d_h`

> **Tip:** In `na8ve Studio`, Step ④ (**Configure & Train**) updates the Flash and SRAM gauges in real time as you click `d=16..48`, `L=1..3`, `INT8/Mixed/INT4`, and target MCU — always keep Flash below `85%` of available space.

---

## 4. Hands-On Exercise

1. Launch **`na8ve Studio`** (`na8ve-studio`).
2. In **`Explore`**, click each of the 4 released `.mgru` checkpoints (`pico-sensor-4k`, `pico-byte-gen-6k`, `pico-byte-lm-6k`, `pico-intent-9k`).
3. Click each of the 3 Target Silicon rows (`TI LP-MSPM0C1104`, `STM32U585`, `Seeed XIAO ESP32-S3`) and compare how `pico-intent-9k` (`9.1 KB`) fills most of the MSPM0C1104's `16 KB` Flash while `pico-sensor-4k` (`1.6 KB`) leaves room for your application.
4. Proceed to [**Module 02 — Training `Byte-LM` Models**](02-training-byte-lm-models.md).
