# `.mgru` Binary Container Specification (`ABI v1`)

Every model in `picoGRU` and `na8ve-SDK` uses a self-describing, little-endian, 4-byte-aligned binary blob designed for zero-copy Execute-In-Place (XIP) inference directly out of microcontroller `const` Flash.

**The blob itself must start on a 4-byte boundary.** The runtime reads its `int16`/`uint16` tables in place, and an unaligned halfword load faults on Cortex-M0/M0+, so `n8_mgru_init_from_blob` returns `N8_MGRU_ERR_ALIGN` (-9) for a misaligned pointer. Declare a model array as `static const uint8_t blob[] __attribute__((aligned(4))) = { ... };` (`na8ve-sdk compile` does), or load it into memory from `malloc`, which is always aligned enough.

---

## 1. 64-Byte Fixed Header (`0x00..0x3F`)

| Offset | Size | Type | Field | Description |
| :---: | :---: | :--- | :--- | :--- |
| `0` | 4 B | `char[4]` | `magic` | ASCII `"MGRU"` (`4D 47 52 55`) |
| `4` | 1 B | `uint8` | `version` | `1` (`N8_MGRU_ABI_VERSION`) |
| `5` | 1 B | `uint8` | `tier` | SRAM tier `1..5` (`500 KB`, `250 KB`, `100 KB`, `32 KB`, `10 KB`) |
| `6` | 2 B | `uint16 LE` | `crc16` | CRC-16/Modbus (`poly 0xA001`, `init 0xFFFF`) over payload `[64..64+payload_bytes)` |
| `8` | 4 B | `uint32 LE` | `payload_bytes` | Exact byte length of 4-byte-aligned payload |
| `12` | 4 B | `uint32 LE` | `flags` | Feature bitmask (see §2) |
| `16` | 2 B | `uint16 LE` | `vocab_size` | `0` for continuous sensors; `64..2048` for token/byte models |
| `18` | 2 B | `uint16 LE` | `d_in` | Input channels (continuous) or embedding width (token/byte) |
| `20` | 2 B | `uint16 LE` | `d_h` | Hidden width per recurrent layer |
| `22` | 1 B | `uint8` | `num_layers` | `1..6` |
| `23` | 1 B | `uint8` | `num_classes` | `1..255` for classifiers; `0` for autoregressive tied LM |
| `24` | 2 B | `uint16 LE` | `lut_entries` | `64` (Q2 gate input, step `0.25`) or `256` (Q4 gate input, step `0.0625`) |
| `26` | 2 B | `uint16 LE` | `sku_mask` | Target hardware compatibility mask |
| `28` | 4 B | `uint32 LE` | `watermark_id` | Build/audit identifier |
| `32` | 24 B | `char[24]` | `model_id` | NUL-padded ASCII identifier |
| `56` | 8 B | `uint8[8]` | `reserved` | `reserved[0]` = mixed-precision INT4 layer bitmask (Pro SDK); remaining bytes `0` |

---

## 2. Feature Flags (`flags`, Offset 12)

| Bit | Mask | Constant | Description |
| :---: | :---: | :--- | :--- |
| `0` | `0x0001` | `N8_MGRU_FLAG_CONTINUOUS` | Continuous Q5 sensor vector input |
| `1` | `0x0002` | `N8_MGRU_FLAG_TOKEN_INPUT` | Discrete vocabulary embedding table lookup |
| `2` | `0x0004` | `N8_MGRU_FLAG_MAX_POOL` | Track `uint8` Q5 `ReLU(h_last)` max-pooling (`p_max`) |
| `3` | `0x0008` | `N8_MGRU_FLAG_FUSED_WZH` | Interleaved `[2*d_h, d_in]` gate+candidate matrix |
| `4` | `0x0010` | `N8_MGRU_FLAG_LUT256` | 256-entry Q8 sigmoid LUT (unset = 64-entry) |
| `5` | `0x0020` | `N8_MGRU_FLAG_DRIFT_HEAD` | Trailing `drift_ref_q5[d_h]` (`int16 LE`) normal centroid |
| `6` | `0x0040` | `N8_MGRU_FLAG_XIP_FLASH` | Optimized for `const` XIP Flash execution |
| `7` | `0x0080` | `N8_MGRU_FLAG_UID_LOCKED` | Wrapped in AES-128-GCM MCU-UID envelope |
| `8` | `0x0100` | `N8_MGRU_FLAG_AUTOREGRESSIVE_TIED` | Tied embedding LM head (`d_in == d_h`, streaming argmax) |
| `9` | `0x0200` | `N8_MGRU_FLAG_PACKED_INT4` | Pro SDK packed INT4 (`[-7,+7]`, 2 weights/byte) |
| `10` | `0x0400` | `N8_MGRU_FLAG_MIXED_INT4_INT8` | Pro SDK per-layer INT4/INT8 bitmask in `reserved[0]` |
| `11` | `0x0800` | `N8_MGRU_FLAG_QS_LUT_OPTIMIZED` | Pro SDK Cortex-M0+ Quarter-Square `QS_MAC` calibration |

---

## 3. Payload Section Order (Every Section 4-Byte Padded)

1. **`sig_lut`**: `lut_entries × uint16 LE` (Q8 sigmoid values in `[0, 256]`)
2. **Input Block**:
   - If `TOKEN_INPUT`: `embed_x0[vocab_size × d_in]` (`int8` Q5, pre-LayerNorm)
   - Else (`CONTINUOUS`): `in_mean_q8[d_in]` (`int16 LE`) followed by `in_inv_q8[d_in]` (`int16 LE`)
3. **Recurrent Layers `l = 0 .. num_layers - 1`** (`l_in = d_in` if `l == 0` else `d_h`):
   - If `FUSED_WZH`: `w_fused[2 * d_h × l_in]` (`int8`, row `2i = Wz[i]`, row `2i+1 = Wh[i]`)
   - Else: `wz[d_h × l_in]`, then `mz[d_h]`, `kz[d_h]`, `bz[d_h]` (`int16 LE`), then `wh[d_h × l_in]`, `mh[d_h]`, `kh[d_h]`, `bh[d_h]` (`int16 LE`)
   - *(When `FUSED_WZH`, scale/bias order after `w_fused` is `mz, kz, bz, mh, kh, bh`.)*
   - *(When `PACKED_INT4` or layer bit set in `MIXED_INT4_INT8`, each row of length `l_in` packs `ceil(l_in / 2)` bytes: low signed nibble = even col, high signed nibble = odd col.)*
4. **Output Head**:
   - If `AUTOREGRESSIVE_TIED`: optional `lm_bias[vocab_size]` (`int16 LE`); output dot product reuses `embed_x0[v] · h_q5`
   - Else: `head_w[num_classes × d_h]` (`int8`), `head_m[num_classes]` (`uint8`), `head_b[num_classes]` (`int32 LE`)
5. **Optional Drift Centroid** (if `DRIFT_HEAD`): `drift_ref_q5[d_h]` (`int16 LE`)

---

## 4. Exact Integer Recurrence

For each layer `l` and hidden unit `i`:
```text
pz    = rsh(dot(Wz[i], u_in) * mz[i], kz[i]) + bz[i]
z     = sig_lut[clamp(pz + lut_entries/2, 0, lut_entries - 1)]     // uint16 Q8 in [0, 256]
ht    = clamp(rsh(dot(Wh[i], u_in) * mh[i], kh[i]) + bh[i], -127, 127)
h_new = h_prev + rsh(z * ((ht << 8) - h_prev), 8)                  // int16 Q13 in [-32512, +32512]
u_out = clamp(rsh(h_new, 8), -127, 127)                            // int8 Q5
```
where `rsh(v, k) = (k == 0) ? v : (v + (1 << (k - 1))) >> k`.
