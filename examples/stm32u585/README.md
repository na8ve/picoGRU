# STM32U585 (Cortex-M33 @ 160 MHz)

Drop `include/picogru_mcu.h` into `Core/Inc/` and link your exported `mgru_model.c` in `Core/Src/`.
For `__SMLAD` DSP SIMD (`1.6 cyc/MAC`), packed INT4, and a turnkey STM32CubeIDE + CMSIS-Pack project, use `na8ve-sdk compile --target stm32u585 --oem stm32cube`.
