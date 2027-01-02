# Contributing to `picoGRU`

Thank you for contributing to `picoGRU`!

## Guidelines
1. **Keep `include/picogru_mcu.h` strictly ANSI C99, zero-malloc, and zero-`<math.h>`.** Every change must compile cleanly under `cc -std=c99 -O2 -Wall -Wextra -Werror`.
2. **Every test must include a must-fail control.** A check that cannot fail when the underlying mechanism is broken does not prove correctness.
3. **Label every benchmark figure with its source:** *datasheet*, *arithmetic*, *measured on host*, or *measured on silicon* (naming the exact MCU part number, clock frequency, and compiler flags).
4. **Never commit signing keys, credentials, or proprietary vendor headers.**
5. **Licensing clarity:** Contributions to `include/`, `models/`, `examples/`, `docs/`, `tests/`, and `training/` are accepted under **Apache-2.0**.

## Running Verification Locally
```bash
cc -std=c99 -O2 -Wall -Wextra -Werror -Iinclude tests/test_picogru_mcu.c -o test_picogru_mcu
./test_picogru_mcu
cc -std=c99 -O2 -DMGRU_CTRL_ZERO_STATE=1 -Iinclude tests/test_picogru_mcu.c -o test_picogru_ctrl
./test_picogru_ctrl  # Must exit non-zero (rc=2)
python tests/test_models.py
```
