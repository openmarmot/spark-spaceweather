#!/usr/bin/env python3
"""Live SDO → Surya-format netCDF.

Public JSOC HTTP (no export email):

- AIA 1k synoptic NRT FITS, ~3-minute files under
  ``http://jsoc.stanford.edu/data/aia/synoptic/nrt/YYYY/MM/DD/HHH00/``
- HMI LOS magnetogram 1k NRT FITS under
  ``http://jsoc.stanford.edu/data/hmi/fits/YYYY/MM/DD/``

Frames are bilinear-upsampled to 4096² so Surya will load them. Vector HMI
(Bx/By/Bz) and Doppler are **not** on this HTTP tree; those channels are
written as zeros and flagged in metadata.

This is today's Sun, not nasa-surya-bench. It is also not full Surya L1.5.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

import numpy as np

ROOT = Path(__file__).resolve().parent
SDO_DIR = ROOT / "data" / "sdo"
FITS_CACHE = SDO_DIR / "fits"

AIA_WAVES = {
    "aia94": "0094",
    "aia131": "0131",
    "aia171": "0171",
    "aia193": "0193",
    "aia211": "0211",
    "aia304": "0304",
    "aia335": "0335",
    "aia1600": "1600",
}
HMI_ZERO = ("hmi_bx", "hmi_by", "hmi_bz", "hmi_v")
ALL_CHANNELS = list(AIA_WAVES) + ["hmi_m", *HMI_ZERO]
SIZE = 4096
UA = "SparkSpaceWeather/1.0 (local DGX Spark; JSOC NRT ingest)"
AIA_BASE = "http://jsoc.stanford.edu/data/aia/synoptic/nrt"
HMI_BASE = "http://jsoc.stanford.edu/data/hmi/fits"

LogFn = Callable[[str], None]


def _log(log: LogFn | None, msg: str) -> None:
    (log or print)(msg)


def _http_get(url: str, dest: Path | None = None, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    if dest is not None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    return data


def _http_ok(url: str, timeout: int = 20) -> bool:
    headers = {"User-Agent": UA, "Range": "bytes=0-0"}
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return 200 <= resp.status < 400
    except Exception:
        return False


def _parse_yyyymmdd_hhmm(stamp: str) -> datetime:
    return datetime.strptime(stamp, "%Y%m%d_%H%M")


def aia_url(when: datetime, wave: str) -> str:
    hour_dir = f"H{when.hour:02d}00"
    name = f"AIA{when.strftime('%Y%m%d')}_{when.strftime('%H%M')}00_{wave}.fits"
    return (
        f"{AIA_BASE}/{when.year}/{when.month:02d}/{when.day:02d}/"
        f"{hour_dir}/{name}"
    )


def hmi_url(when: datetime) -> str:
    name = f"hmi.M_720s_nrt.{when.strftime('%Y%m%d')}_{when.strftime('%H')}0000_TAI.fits"
    return f"{HMI_BASE}/{when.year}/{when.month:02d}/{when.day:02d}/{name}"


def latest_nrt_hour(log: LogFn | None = None) -> datetime:
    """Newest UTC hour that has AIA 171 + HMI LOS, plus the previous hour."""
    raw = _http_get(f"{AIA_BASE}/image_times.json")
    payload = json.loads(raw.decode())
    last = str(payload.get("last") or "")
    if not re.fullmatch(r"\d{8}_\d{6}", last) and not re.fullmatch(r"\d{8}_\d{4}", last):
        raise RuntimeError(f"Unexpected AIA NRT image_times.json last={last!r}")
    if len(last) == 15:  # YYYYMMDD_HHMMSS
        last = last[:13]  # YYYYMMDD_HHMM
    cursor = _parse_yyyymmdd_hhmm(last).replace(minute=0, second=0, microsecond=0)
    for _ in range(18):
        prev = cursor - timedelta(hours=1)
        if _http_ok(aia_url(cursor, "0171")) and _http_ok(aia_url(prev, "0171")):
            if _http_ok(hmi_url(cursor)) or _http_ok(hmi_url(prev)):
                _log(log, f"Live JSOC NRT hour {cursor.strftime('%Y-%m-%d %H:%M')} UTC")
                return cursor
        cursor -= timedelta(hours=1)
    raise RuntimeError("Could not find two consecutive AIA NRT hours on JSOC HTTP")


def _read_fits_image(path: Path) -> np.ndarray:
    from astropy.io import fits

    with fits.open(path, memmap=False) as hdul:
        for hdu in hdul:
            data = getattr(hdu, "data", None)
            if data is None:
                continue
            arr = np.asarray(data)
            if arr.ndim == 2 and arr.size > 16:
                return arr.astype(np.float32, copy=False)
    raise RuntimeError(f"No 2-D image HDU in {path}")


def _upsample(frame: np.ndarray, clip_min: float | None = None) -> np.ndarray:
    from skimage.transform import resize

    arr = np.nan_to_num(np.asarray(frame, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if clip_min is not None:
        arr = np.clip(arr, clip_min, None)
    if arr.shape == (SIZE, SIZE):
        return arr
    out = resize(
        arr,
        (SIZE, SIZE),
        order=1,
        preserve_range=True,
        anti_aliasing=True,
    )
    out = np.nan_to_num(np.asarray(out, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if clip_min is not None:
        out = np.clip(out, clip_min, None)
    return out


def _download(url: str, dest: Path, log: LogFn | None) -> Path:
    if dest.exists() and dest.stat().st_size > 10_000:
        _log(log, f"reuse {dest.name}")
        return dest
    _log(log, f"GET {url}")
    _http_get(url, dest=dest)
    return dest


def write_surya_nc(
    when: datetime,
    arrays: dict[str, np.ndarray],
    dest: Path,
    missing: list[str],
) -> Path:
    import h5netcdf

    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        dest.unlink()
    with h5netcdf.File(dest, "w") as nc:
        nc.dimensions = {"y": SIZE, "x": SIZE}
        nc.attrs["title"] = "Surya-format live SDO (JSOC NRT synoptic, upsampled)"
        nc.attrs["time_utc"] = when.strftime("%Y-%m-%dT%H:%M:%SZ")
        nc.attrs["source"] = "jsoc-nrt-synoptic"
        nc.attrs["missing_channels"] = ",".join(missing)
        nc.attrs["native_grid"] = "1024 upsampled to 4096"
        for name in ALL_CHANNELS:
            var = nc.create_variable(name, ("y", "x"), dtype="f4")
            var[:] = arrays[name]
    return dest


def _cube_has_nans(path: Path) -> bool:
    import h5netcdf

    with h5netcdf.File(path, "r") as nc:
        for name in ALL_CHANNELS:
            if name not in nc.variables:
                return True
            if not np.isfinite(np.asarray(nc.variables[name][...])).all():
                return True
    return False


def ingest_hour(when: datetime, log: LogFn | None = None, force: bool = False) -> Path:
    """Write ``data/sdo/YYYYMMDD_HHMM.nc`` for one UTC hour."""
    SDO_DIR.mkdir(parents=True, exist_ok=True)
    dest = SDO_DIR / f"{when.strftime('%Y%m%d_%H%M')}.nc"
    if dest.exists() and dest.stat().st_size > 1_000_000 and not force:
        if not _cube_has_nans(dest):
            _log(log, f"already have {dest.name}")
            return dest
        _log(log, f"rebuilding {dest.name} (NaNs in cube)")
        dest.unlink()

    arrays: dict[str, np.ndarray] = {}
    missing: list[str] = []
    hour_cache = FITS_CACHE / when.strftime("%Y%m%d_%H")
    hour_cache.mkdir(parents=True, exist_ok=True)

    for name, wave in AIA_WAVES.items():
        url = aia_url(when, wave)
        path = hour_cache / f"aia_{wave}.fits"
        try:
            _download(url, path, log)
            arrays[name] = _upsample(_read_fits_image(path), clip_min=0.0)
        except Exception as exc:  # noqa: BLE001
            _log(log, f"AIA {wave} failed: {exc!r}")
            arrays[name] = np.zeros((SIZE, SIZE), dtype=np.float32)
            missing.append(name)

    try:
        hpath = hour_cache / "hmi_m.fits"
        _download(hmi_url(when), hpath, log)
        arrays["hmi_m"] = _upsample(_read_fits_image(hpath), clip_min=None)
    except Exception as exc:  # noqa: BLE001
        _log(log, f"HMI M failed: {exc!r}")
        arrays["hmi_m"] = np.zeros((SIZE, SIZE), dtype=np.float32)
        missing.append("hmi_m")

    zeros = np.zeros((SIZE, SIZE), dtype=np.float32)
    for name in HMI_ZERO:
        arrays[name] = zeros
        missing.append(name)

    write_surya_nc(when, arrays, dest, missing)
    _log(log, f"Wrote {dest} missing={missing}")
    return dest


def ingest_live_window(
    lead_hours: int = 2,
    log: LogFn | None = None,
) -> dict:
    """Download t-60 and t=0 live hours. Returns init/start/end for easy inference."""
    init = latest_nrt_hour(log=log)
    prev = init - timedelta(hours=1)
    ingest_hour(prev, log=log)
    ingest_hour(init, log=log)
    start = prev
    end = init + timedelta(hours=int(lead_hours))
    return {
        "init": init,
        "start": start,
        "end": end,
        "source": "jsoc-nrt-synoptic",
        "native": "1024-upsampled-to-4096",
        "missing_channels": list(HMI_ZERO),
        "note": (
            "Live JSOC NRT synoptic AIA + HMI LOS, upsampled 1k→4096. "
            "Not nasa-surya-bench L1.5. Vector B and Doppler unavailable on HTTP NRT."
        ),
    }


def main() -> int:
    info = ingest_live_window(lead_hours=2)
    print(info)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
