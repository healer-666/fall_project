from __future__ import annotations

import os
import platform
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_YOLO_CONFIG_DIR = PROJECT_ROOT
os.environ.setdefault("YOLO_CONFIG_DIR", str(DEFAULT_YOLO_CONFIG_DIR))


def check_import(package_name: str) -> tuple[bool, str]:
    try:
        module = __import__(package_name)
        version = getattr(module, "__version__", "unknown")
        return True, str(version)
    except Exception as exc:  # keep output beginner-friendly
        return False, str(exc)


def main() -> None:
    print("=== YOLOv8 Baseline Environment Check ===")
    print(f"Python version      : {sys.version.split()[0]}")
    print(f"Python executable   : {sys.executable}")
    print(f"Platform            : {platform.platform()}")
    print(f"YOLO config dir     : {os.environ['YOLO_CONFIG_DIR']}")

    torch_ok, torch_info = check_import("torch")
    if torch_ok:
        import torch

        print(f"torch installed     : yes ({torch_info})")
        print(f"CUDA available      : {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"CUDA device count   : {torch.cuda.device_count()}")
            print(f"Current CUDA device : {torch.cuda.get_device_name(0)}")
    else:
        print("torch installed     : no")
        print(f"torch error         : {torch_info}")
        print("CUDA available      : unknown (torch not installed)")

    ultra_ok, ultra_info = check_import("ultralytics")
    if ultra_ok:
        print(f"ultralytics installed: yes ({ultra_info})")
    else:
        print("ultralytics installed: no")
        print(f"ultralytics error    : {ultra_info}")


if __name__ == "__main__":
    main()
