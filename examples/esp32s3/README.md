# Seeed XIAO ESP32-S3 (ESP-IDF v5.5)

Include `../../include/picogru_mcu.h` inside your ESP-IDF component and place exported `.mgru` arrays in `const` `.rodata` for zero-copy XIP Flash streaming.
For turnkey ESP-IDF `idf_component.yml` packaging, PIE vector optimization, and INT4 Flash reduction, use `na8ve-sdk compile --target esp32s3 --oem esp-idf`.
