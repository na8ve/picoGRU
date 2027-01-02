#!/usr/bin/env python3
"""End-to-end verification of all released picoGRU .mgru checkpoints against host C99."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"


def run_cmd(cmd: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=str(cwd) if cwd else None, capture_output=True, text=True)


def main() -> int:
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not cc:
        print("FAIL: no C99 compiler found on PATH", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory(prefix="picogru_test_") as td:
        tmp = Path(td)
        # 1. C99 unit tests + must-fail zero-state control
        exe_unit = tmp / "test_picogru_mcu.exe"
        r = run_cmd([cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror",
                     f"-I{ROOT / 'include'}", str(ROOT / "tests" / "test_picogru_mcu.c"), "-o", str(exe_unit)])
        assert r.returncode == 0, f"C99 unit build failed: {r.stderr}"
        r = run_cmd([str(exe_unit)])
        assert r.returncode == 0 and "PICOGRU_C99_TESTS_PASS" in r.stdout, r.stdout + r.stderr
        print("[PASS] C99 runtime unit tests:", r.stdout.strip())

        exe_ctrl = tmp / "test_ctrl.exe"
        r = run_cmd([cc, "-std=c99", "-O2", "-DMGRU_CTRL_ZERO_STATE=1",
                     f"-I{ROOT / 'include'}", str(ROOT / "tests" / "test_picogru_mcu.c"), "-o", str(exe_ctrl)])
        assert r.returncode == 0, r.stderr
        r = run_cmd([str(exe_ctrl)])
        assert r.returncode == 2, f"Must-fail control should return 2, got {r.returncode}"
        print("[PASS] Must-fail MGRU_CTRL_ZERO_STATE=1 control rejected (rc=2)")

        # 2. Build host_quickstart runner
        runner = tmp / "pico_run.exe"
        r = run_cmd([cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror",
                     f"-I{ROOT / 'include'}", str(ROOT / "examples" / "host_quickstart" / "main.c"), "-o", str(runner)])
        assert r.returncode == 0, f"host_quickstart build failed: {r.stderr}"

        # 3. Verify pico-intent-9k.mgru bit-for-bit against all 16 silicon golden turns measured on the MSPM0C1104!
        meta_intent = json.loads((MODELS / "pico-intent-9k.meta.json").read_text(encoding="utf-8"))
        exact = 0
        for turn in meta_intent["golden_turns"]:
            r = run_cmd([str(runner), "intent", str(MODELS / "pico-intent-9k.mgru"), turn["you"]])
            assert r.returncode == 0, r.stderr
            toks = dict(kv.split("=") for kv in r.stdout.strip().split())
            assert int(toks["cid"]) == turn["cid"], f"cid mismatch on {turn['you']!r}"
            assert int(toks["score"]) == turn["score"], f"score mismatch on {turn['you']!r}"
            assert int(toks["ck"], 16) == turn["ck"], f"checksum mismatch on {turn['you']!r}"
            exact += 1
        print(f"[PASS] pico-intent-9k.mgru: {exact}/{len(meta_intent['golden_turns'])} silicon golden turns BIT-EXACT")

        # Must-fail control: MGRU_CTRL_NO_POOL=1 must break silicon parity
        runner_nopool = tmp / "pico_run_nopool.exe"
        r = run_cmd([cc, "-std=c99", "-O2", "-DMGRU_CTRL_NO_POOL=1",
                     f"-I{ROOT / 'include'}", str(ROOT / "examples" / "host_quickstart" / "main.c"), "-o", str(runner_nopool)])
        assert r.returncode == 0, r.stderr
        t0 = meta_intent["golden_turns"][0]
        r_np = run_cmd([str(runner_nopool), "intent", str(MODELS / "pico-intent-9k.mgru"), t0["you"]])
        toks_np = dict(kv.split("=") for kv in r_np.stdout.strip().split())
        assert int(toks_np["score"]) != t0["score"], "MGRU_CTRL_NO_POOL=1 control failed to diverge!"
        print("[PASS] Must-fail MGRU_CTRL_NO_POOL=1 control diverged as expected")

        # 4. Verify Byte-Level LMs (byte-gen-6k & 6k)
        for lm_name in ("pico-byte-gen-6k", "pico-byte-lm-6k"):
            meta = json.loads((MODELS / f"{lm_name}.meta.json").read_text(encoding="utf-8"))
            blob_path = MODELS / f"{lm_name}.mgru"
            hits = 0
            for item in meta["prompts"]:
                r = run_cmd([str(runner), "lm", str(blob_path), item["prompt"], "48"])
                assert r.returncode == 0, r.stderr
                first_line = r.stdout.splitlines()[0]
                completion = first_line[len(item["prompt"]):]
                if completion.startswith(item["expected_prefix"]):
                    hits += 1
            min_hits = len(meta["prompts"]) if lm_name == "pico-byte-gen-6k" else len(meta["prompts"]) - 1
            assert hits >= min_hits, f"{lm_name} low prompt hit rate: {hits}/{len(meta['prompts'])}"
            print(f"[PASS] {lm_name}.mgru ({blob_path.stat().st_size} B): {hits}/{len(meta['prompts'])} completions matched")

        # 5. Verify continuous sensor model (pico-sensor-4k.mgru)
        r = run_cmd([str(runner), "sensor", str(MODELS / "pico-sensor-4k.mgru")])
        assert r.returncode == 0 and "t=5 cls=3" in r.stdout, f"pico-sensor-4k thermal fault mismatch:\n{r.stdout}"
        print("[PASS] pico-sensor-4k.mgru: thermal runaway trajectory detected on C99 runtime")

        # 6. Must-fail control: tampered .mgru CRC rejected by host_quickstart
        tampered = tmp / "tampered.mgru"
        raw = bytearray((MODELS / "pico-byte-lm-6k.mgru").read_bytes())
        raw[70] ^= 0xFF
        tampered.write_bytes(bytes(raw))
        r = run_cmd([str(runner), "lm", str(tampered), "CMD:TEMP>", "8"])
        assert r.returncode != 0, "Tampered .mgru was not rejected!"
        print("[PASS] Must-fail tampered .mgru CRC control rejected (rc!=0)")

    print("ALL PICOGRU VERIFICATION CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
