#!/usr/bin/env python3
"""Measure Surya unified-memory use on DGX Spark (GB10)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("SURYA_ROOT", "/workspace/vendor/Surya"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def meminfo() -> dict[str, float]:
    info: dict[str, int] = {}
    with open("/proc/meminfo") as handle:
        for line in handle:
            key, value = line.split(":", 1)
            info[key] = int(value.strip().split()[0])  # kB
    used = info["MemTotal"] - info["MemAvailable"]
    return {
        "total_GiB": info["MemTotal"] / 1048576,
        "used_GiB": used / 1048576,
        "avail_GiB": info["MemAvailable"] / 1048576,
        "anon_GiB": info.get("AnonPages", 0) / 1048576,
        "cached_GiB": info.get("Cached", 0) / 1048576,
    }


def torch_mem() -> dict[str, float]:
    import torch

    if not torch.cuda.is_available():
        return {}
    torch.cuda.synchronize()
    return {
        "alloc_GiB": torch.cuda.memory_allocated() / 1024**3,
        "reserved_GiB": torch.cuda.memory_reserved() / 1024**3,
        "max_alloc_GiB": torch.cuda.max_memory_allocated() / 1024**3,
        "max_reserved_GiB": torch.cuda.max_memory_reserved() / 1024**3,
    }


def report(label: str, before: dict[str, float] | None = None) -> dict[str, float]:
    host = meminfo()
    gpu = torch_mem()
    print(f"\n=== {label} ===")
    print("host", {k: round(v, 2) for k, v in host.items()})
    if gpu:
        print("torch", {k: round(v, 2) for k, v in gpu.items()})
    if before is not None:
        delta = host["used_GiB"] - before["used_GiB"]
        print(f"host used delta vs baseline: {delta:+.2f} GiB")
    return host


def main() -> int:
    baseline = report("process start")
    import torch

    print("device", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    report("after import torch", baseline)

    from surya.models.helio_spectformer import HelioSpectFormer  # noqa: F401

    report("after import HelioSpectFormer", baseline)

    weights = Path("/workspace/data/surya-model/surya.366m.v1.pt")
    if weights.exists() and torch.cuda.is_available():
        print(f"loading {weights}…", flush=True)
        blob = torch.load(weights, map_location="cuda", weights_only=True)
        n = sum(v.numel() for v in blob.values() if torch.is_tensor(v))
        print(f"checkpoint tensors {n / 1e6:.1f} M values")
        report("after torch.load weights to cuda", baseline)
    else:
        print("weights not on disk yet — run a smoke forecast first")
    if torch.cuda.is_available():
        print("\n", torch.cuda.memory_summary())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
