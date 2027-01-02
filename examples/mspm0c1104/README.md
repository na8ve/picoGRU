# TI LP-MSPM0C1104 (`16 KB` Flash / `1 KB` SRAM)

1. Convert `models/pico-byte-lm-6k.mgru` or `models/pico-intent-9k.mgru` to a `const uint8_t` array with the free `na8ve-sdk` from [Releases](https://github.com/na8ve/picoGRU/releases/latest): `na8ve-sdk compile --model ../../models/pico-byte-lm-6k.mgru --target mspm0c1104 --oem cmake --out gen`, then add `gen/src/mgru_model.c` to your build (it defines `pico_byte_lm_6k_blob`, 4-byte aligned). For an unmodified zoo model the generated project is Apache-2.0 like the model ([terms](../../LICENSE-SDK.txt), section 1(e)).
2. Compile with `arm-none-eabi-gcc -std=c99 -Os -mcpu=cortex-m0plus -mthumb -I../../include`.
3. For **1.64x faster Quarter-Square `QS_MAC` (`26.0 cyc/MAC`)**, packed INT4 (`~3.4 KB` Flash), and a ready-to-import TI Code Composer Studio `.projectspec` + linker budget guard, compile with `na8ve-sdk compile --target mspm0c1104 --oem ti-ccs`.
