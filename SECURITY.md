# Security Policy

## Reporting a Vulnerability
Please report security issues—including memory-safety bugs in `include/picogru_mcu.h`, integer overflow edge cases, or malformed `.mgru` parser crashes—privately to `dev@na8ve.com`.

## Scope & Guarantees
- `include/picogru_mcu.h` enforces bounds checks on all `.mgru` header fields, payload offsets, and CRC-16/Modbus integrity before dereferencing any weight pointer.
- Recurrent state updates are mathematically bounded inside `[-32512, +32512]` (`int16` Q13) and guard against buffer overruns with zero dynamic allocation.
- Production deployments requiring cryptographic weight confidentiality or hardware UID binding should use the `MGEC` AES-128-GCM / `N8ML` Ed25519 envelope provided by `na8ve-SDK`.
