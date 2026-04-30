from __future__ import annotations

import json
import sys
from pathlib import Path


def load_lock(lock_path: Path) -> dict:
    return json.loads(lock_path.read_text(encoding="utf-8"))


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    lock_path = root / "configs" / "runtime_lock.json"
    expected = load_lock(lock_path)

    actual = {"python": sys.version.split()[0]}

    try:
        import torch  # type: ignore

        actual["torch"] = torch.__version__
    except Exception as exc:
        print(f"[ERROR] Failed to import torch: {exc}")
        return 1

    try:
        import ultralytics  # type: ignore

        actual["ultralytics"] = ultralytics.__version__
        ultralytics_path = Path(ultralytics.__file__).resolve()
    except Exception as exc:
        print(f"[ERROR] Failed to import ultralytics: {exc}")
        return 1

    print("[INFO] Runtime version check")
    ok = True
    for key in ["python", "torch", "ultralytics"]:
        expected_value = expected.get(key, "")
        actual_value = actual.get(key, "")
        status = "OK" if actual_value == expected_value else "MISMATCH"
        print(f"[INFO] {key:<11} expected={expected_value} actual={actual_value} status={status}")
        ok = ok and (actual_value == expected_value)

    if not ok:
        print("[ERROR] Runtime versions do not match configs/runtime_lock.json.")
        print("[ERROR] Refusing to continue to avoid non-reproducible results.")
        return 1

    print(f"[INFO] ultralytics path: {ultralytics_path}")
    if "Desktop\\ultralytics-8.4.33" in str(ultralytics_path):
        print("[ERROR] Current Python environment is importing the modified ultralytics repo.")
        print("[ERROR] fall_project should use the standard packaged ultralytics, not the Siamese-modified repo.")
        print("[ERROR] Please reinstall ultralytics==8.4.33 in fall-yolov8 before running E1/E2.")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
