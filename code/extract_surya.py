#!/usr/bin/env python3
"""prediction.nc → preview PNGs + result.json."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from surya_core import DISCLAIMER, OUTPUTS, find_prediction_nc

# Display names → candidate variable names in prediction.nc (Surya config uses these).
CHANNEL_CANDIDATES = {
    "aia_171": ("aia171", "AIA171", "aia_171"),
    "aia_193": ("aia193", "AIA193", "aia_193"),
    "aia_304": ("aia304", "AIA304", "aia_304"),
    "hmi_mag": ("hmi_m", "hmi_bz", "hmi", "hmi_mag"),
}

AIA_CMAPS = {
    "aia_171": "afmhot",
    "aia_193": "hot",
    "aia_304": "gist_heat",
}


def _decode_names(raw) -> list[str]:
    arr = np.asarray(raw)
    if arr.ndim == 2 and arr.dtype.kind == "S":
        return [
            b"".join(row.tolist()).decode("ascii", "ignore").strip("\x00").strip()
            for row in arr
        ]
    if arr.dtype.kind in {"S", "U", "O"}:
        out = []
        for row in arr:
            if isinstance(row, bytes):
                out.append(row.decode("ascii", "ignore").strip("\x00").strip())
            elif isinstance(row, str):
                out.append(row.strip("\x00").strip())
            else:
                chunk = np.asarray(row)
                if chunk.dtype.kind == "S":
                    out.append(
                        b"".join(chunk.ravel().tolist()).decode("ascii", "ignore").strip("\x00").strip()
                    )
                else:
                    out.append(str(row).strip("\x00").strip())
        return [n for n in out if n]
    if arr.ndim == 2:
        return [bytes(row).decode("ascii", "ignore").strip("\x00").strip() for row in arr]
    return [str(x) for x in arr.tolist()]


def _open_nc(path: Path):
    try:
        import h5netcdf

        return h5netcdf.File(path, "r")
    except ImportError:
        import netCDF4

        return netCDF4.Dataset(path)


def list_channels(nc) -> list[str]:
    skip = {
        "sample_id",
        "input_timestamps",
        "prediction_timestamps",
        "channel_names",
    }
    data_vars = [
        key
        for key in nc.variables
        if key not in skip and not key.startswith("gt_")
    ]
    named: list[str] = []
    if "channel_names" in nc.variables:
        named = _decode_names(nc.variables["channel_names"][...])
    # Prefer real netCDF variable names; channel_names is a char array.
    merged: list[str] = []
    for n in data_vars + named:
        if n and n not in merged and n not in skip:
            merged.append(n)
    return merged


def pick_channel(available: list[str], candidates: tuple[str, ...]) -> str | None:
    lower = {name.lower(): name for name in available}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    return None


def _frame(var, sample: int = 0, step: int = -1) -> np.ndarray:
    data = np.asarray(var)
    while data.ndim > 2:
        if data.shape[0] == 1:
            data = data[0]
        else:
            data = data[step if step >= 0 else -1]
    return np.asarray(data, dtype=np.float32)


def _downsample(frame: np.ndarray, max_side: int = 1024) -> np.ndarray:
    h, w = frame.shape[-2:]
    if max(h, w) <= max_side:
        return frame
    stride = int(np.ceil(max(h, w) / max_side))
    return frame[::stride, ::stride]


def _stretch_aia(frame: np.ndarray) -> np.ndarray:
    img = np.clip(np.asarray(frame, dtype=np.float64), 0, None)
    img = np.log10(img + 1.0)
    finite = img[np.isfinite(img)]
    if finite.size == 0:
        return np.zeros_like(img, dtype=np.float32)
    lo, hi = np.percentile(finite, (1.0, 99.5))
    if hi <= lo:
        hi = lo + 1e-6
    return np.clip((img - lo) / (hi - lo), 0, 1).astype(np.float32)


def _stretch_hmi(frame: np.ndarray) -> tuple[np.ndarray, float]:
    img = np.asarray(frame, dtype=np.float64)
    finite = img[np.isfinite(img)]
    vmax = float(np.percentile(np.abs(finite), 99.0)) if finite.size else 1.0
    vmax = max(vmax, 1e-6)
    return np.clip(img / vmax, -1, 1).astype(np.float32), vmax


def save_png(path: Path, frame: np.ndarray, kind: str, cmap: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.2, 5.2), dpi=110)
    if kind == "hmi":
        stretched, _ = _stretch_hmi(frame)
        ax.imshow(stretched, cmap="RdBu_r", origin="lower", vmin=-1, vmax=1)
    else:
        ax.imshow(_stretch_aia(frame), cmap=cmap, origin="lower", vmin=0, vmax=1)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout(pad=0.1)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.04, facecolor="#0c1116")
    plt.close(fig)


def extract_result(outdir: Path) -> dict:
    outdir = Path(outdir)
    meta_path = outdir / "run_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    pred_path = find_prediction_nc(outdir)
    if pred_path is None:
        raise FileNotFoundError(f"No prediction.nc under {outdir}")

    nc = _open_nc(pred_path)
    try:
        available = list_channels(nc)
        previews: dict[str, str] = {}
        resolved: dict[str, str] = {}
        nsteps = None
        for label, candidates in CHANNEL_CANDIDATES.items():
            name = pick_channel(available, candidates)
            if name is None or name not in nc.variables:
                name = next((c for c in candidates if c in nc.variables), None)
            if name is None or name not in nc.variables:
                continue
            resolved[label] = name
            frame = _downsample(_frame(nc.variables[name]))
            if not np.isfinite(frame).any():
                continue
            if nsteps is None:
                raw = np.asarray(nc.variables[name])
                nsteps = int(raw.shape[1]) if raw.ndim >= 4 else 1
            pred_png = outdir / f"{label}_pred.png"
            kind = "hmi" if label.startswith("hmi") else "aia"
            save_png(pred_png, frame, kind, AIA_CMAPS.get(label, "afmhot"))
            previews[label] = pred_png.name

            gt_name = f"gt_{name}"
            if gt_name in nc.variables:
                gt = np.asarray(nc.variables[gt_name])
                if np.isfinite(gt).any():
                    gt_frame = _downsample(_frame(nc.variables[gt_name]))
                    gt_png = outdir / f"{label}_gt.png"
                    save_png(gt_png, gt_frame, kind, AIA_CMAPS.get(label, "afmhot"))
                    previews[f"{label}_gt"] = gt_png.name

        timestamps = []
        if "prediction_timestamps" in nc.variables:
            raw_ts = nc.variables["prediction_timestamps"][...]
            try:
                timestamps = _decode_names(raw_ts.reshape(-1, raw_ts.shape[-1]))
            except Exception:  # noqa: BLE001
                timestamps = []

        result = {
            **meta,
            "model": meta.get("model") or "surya-1.0",
            "source": meta.get("source") or "nasa-ibm-ai4science/Surya-1.0",
            "prediction_nc": str(pred_path),
            "channels_in_file": available,
            "channels_resolved": resolved,
            "prediction_steps": nsteps,
            "prediction_timestamps": timestamps,
            "previews": previews,
            "disclaimer": meta.get("disclaimer") or DISCLAIMER,
        }
        (outdir / "result.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
        latest = OUTPUTS / "latest"
        latest.mkdir(parents=True, exist_ok=True)
        if outdir.resolve() != latest.resolve():
            (latest / "result.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
            for name in previews.values():
                src = outdir / name
                if src.exists():
                    (latest / name).write_bytes(src.read_bytes())
        return result
    finally:
        nc.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=str, default=None)
    args = parser.parse_args()
    outdir = Path(args.outdir) if args.outdir else OUTPUTS / "latest"
    result = extract_result(outdir)
    n = len(result.get("previews") or {})
    print(f"Wrote {outdir / 'result.json'} ({n} previews)")
    print("channels:", ", ".join(result.get("channels_in_file") or []) or "(none)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
