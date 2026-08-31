#!/usr/bin/env python3
"""Sanity-check the Surya + Flask stack inside the container."""

from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

ROOT = Path(os.environ.get("SURYA_ROOT", "/workspace/vendor/Surya"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def check(label: str, fn) -> None:
    print(f"=== {label} ===")
    try:
        fn()
    except Exception:
        traceback.print_exc()


def main() -> int:
    check("python/torch", lambda: _torch())
    check("surya", lambda: _surya())
    check("flask", lambda: _flask())
    check("swpc", lambda: _swpc())
    return 0


def _torch() -> None:
    import torch

    print("torch", torch.__version__, "cuda", torch.version.cuda)
    print("cuda available", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("device", torch.cuda.get_device_name(0))
        print("bf16", torch.cuda.is_bf16_supported())


def _surya() -> None:
    from surya.models.helio_spectformer import HelioSpectFormer

    print("HelioSpectFormer", HelioSpectFormer)
    easy = ROOT / "easy_inference" / "run_easy_inference.py"
    print("easy_inference", easy, "exists" if easy.exists() else "MISSING")


def _flask() -> None:
    import flask

    print("flask", flask.__version__)


def _swpc() -> None:
    import swpc

    print("swpc module", swpc.__file__)


if __name__ == "__main__":
    raise SystemExit(main())
