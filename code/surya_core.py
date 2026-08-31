#!/usr/bin/env python3
"""Shared Surya easy-inference wrapper used by the CLI and the Flask app."""

from __future__ import annotations

import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

try:
    import yaml
except ImportError:  # pragma: no cover - installed in the container
    yaml = None

ROOT = Path(__file__).resolve().parent
SURYA_ROOT = Path(os.environ.get("SURYA_ROOT", str(ROOT / "vendor" / "Surya")))
DATA_DIR = ROOT / "data"
SDO_DIR = DATA_DIR / "sdo"
MODEL_DIR = DATA_DIR / "surya-model"
OUTPUTS = ROOT / "outputs"
LOCK_PATH = OUTPUTS / ".gpu.lock"

DISCLAIMER = (
    "Not an SWPC product. Surya forecasts solar-disk evolution. Live mode uses "
    "JSOC NRT synoptic AIA + HMI LOS (1k upsampled to 4096); vector B and Doppler "
    "are zeroed. Surya does not emit Kp, aurora probability, or CME arrival."
)
DISCLAIMER_BENCH = (
    "Not an SWPC product. This run used archive SDO from nasa-surya-bench "
    "(through 2024-12-31), not live JSOC. Surya does not emit Kp or aurora."
)

# Official easy-inference validation window. Files exist in nasa-surya-bench.
SMOKE_START = "2014-10-23 10:00:00"
SMOKE_END = "2014-10-23 12:00:00"
S3_BUCKET = "nasa-surya-bench"

# lead hours → autoregressive extra steps. prediction_steps = rollout_steps + 1.
HORIZONS = {
    1: {
        "hours": 1,
        "rollout_steps": 0,
        "label": "1 hour",
        "skill": "One-hour-ahead disk forecast. Closest to Surya's pretrain task.",
        "eta_s": 90,
    },
    2: {
        "hours": 2,
        "rollout_steps": 1,
        "label": "2 hours",
        "skill": "Recommended. Short autoregressive rollout; still on-disk.",
        "eta_s": 180,
    },
    6: {
        "hours": 6,
        "rollout_steps": 5,
        "label": "6 hours",
        "skill": "Medium solar-disk lead. Skill falls with each rollout step.",
        "eta_s": 420,
    },
    12: {
        "hours": 12,
        "rollout_steps": 11,
        "label": "12 hours",
        "skill": "Experimental. Treat as a scenario, not a flare/Kp forecast.",
        "eta_s": 780,
    },
}

LogFn = Callable[[str], None]


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _log(log: LogFn | None, msg: str) -> None:
    (log or print)(msg)


def parse_utc(value: str) -> datetime:
    text = value.strip().replace("T", " ").replace("Z", "")
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    raise ValueError(f"Expected YYYY-MM-DD HH:MM[:SS], got {value!r}")


def fmt_utc(value: datetime) -> str:
    return value.strftime("%Y-%m-%d %H:%M:%S")


def iso_z(value: datetime) -> str:
    return value.strftime("%Y-%m-%dT%H:%M:%SZ")


class GpuLock:
    """Exclusive lock so CLI and Flask cannot overlap on the GPU."""

    def __init__(self, path: Path = LOCK_PATH) -> None:
        self.path = path
        self._fh = None

    def __enter__(self) -> "GpuLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "a+", encoding="utf-8")
        try:
            fcntl.flock(self._fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                "Another Surya job is already using the GPU. "
                "Wait for it to finish, or stop the web worker."
            ) from exc
        self._fh.seek(0)
        self._fh.truncate()
        self._fh.write(f"{os.getpid()} {utc_now()}\n")
        self._fh.flush()
        return self

    def __exit__(self, *exc: object) -> None:
        if self._fh is not None:
            try:
                fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
            finally:
                self._fh.close()
                self._fh = None


def _aws(args: list[str], timeout: int = 120) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["aws", *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def list_s3_month(year: int, month: int) -> list[datetime]:
    prefix = f"{year}/{month:02d}/"
    result = _aws(["s3", "ls", f"s3://{S3_BUCKET}/{prefix}", "--no-sign-request"])
    if result.returncode != 0:
        return []
    found: list[datetime] = []
    for line in result.stdout.splitlines():
        parts = line.split()
        if len(parts) < 4:
            continue
        name = parts[-1]
        if not name.endswith(".nc"):
            continue
        stem = name[: -len(".nc")]
        try:
            found.append(datetime.strptime(stem, "%Y%m%d_%H%M"))
        except ValueError:
            continue
    return found


def latest_sdo_hour(log: LogFn | None = None) -> datetime:
    """Newest file in nasa-surya-bench. Archive currently ends 2024-12-31 (12-min files)."""
    cache = DATA_DIR / "sdo" / "latest_hour.json"
    if cache.exists():
        try:
            payload = json.loads(cache.read_text())
            cached_at = datetime.fromisoformat(payload["cached_utc"].replace("Z", "+00:00"))
            age = datetime.now(timezone.utc) - cached_at
            if age < timedelta(hours=6):
                return parse_utc(payload["hour_utc"])
        except (OSError, json.JSONDecodeError, KeyError, ValueError):
            pass

    years: list[int] = []
    listing = _aws(["s3", "ls", f"s3://{S3_BUCKET}/", "--no-sign-request"])
    if listing.returncode == 0:
        for line in listing.stdout.splitlines():
            parts = line.split()
            token = parts[-1].strip("/") if parts else ""
            if token.isdigit() and len(token) == 4:
                years.append(int(token))
    if not years:
        years = list(range(2024, 2013, -1))

    for year in sorted(years, reverse=True):
        for month in range(12, 0, -1):
            hours = list_s3_month(year, month)
            if hours:
                latest = max(hours)
                _log(log, f"Newest nasa-surya-bench hour: {fmt_utc(latest)} UTC")
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text(
                    json.dumps(
                        {
                            "hour_utc": fmt_utc(latest),
                            "cached_utc": utc_now(),
                            "source": f"s3://{S3_BUCKET}",
                        },
                        indent=2,
                    )
                    + "\n"
                )
                return latest
    raise RuntimeError(
        "Could not list nasa-surya-bench. Need the AWS CLI (`aws s3 ls --no-sign-request`)."
    )


def window_for(init: datetime, lead_hours: int) -> tuple[datetime, datetime, int]:
    """Input needs t-60 and t=0. Easy-inference also wants end past the last lead."""
    spec = HORIZONS.get(int(lead_hours))
    if spec is None:
        raise ValueError(f"lead_hours must be one of {sorted(HORIZONS)}")
    start = init - timedelta(hours=1)
    end = init + timedelta(hours=int(lead_hours))
    return start, end, int(spec["rollout_steps"])


def init_from_archive_end(latest: datetime, lead_hours: int) -> datetime:
    """Back the init time off the last bench file so start/end stay in-bucket.

    Easy inference lists every year/month between start and end and raises if
    `aws s3 ls` fails. There is no ``2025/`` prefix, so a 2 h lead from
    2024-12-31 23:48 would list ``2025/01/`` and abort. The model still steps
    60 minutes; the bench files themselves are 12-minute (``HHMM`` = 00/12/24/36/48).
    """
    return latest - timedelta(hours=int(lead_hours))


def _load_template() -> dict[str, Any]:
    template = SURYA_ROOT / "easy_inference" / "config_easy.yaml"
    if yaml is None:
        raise RuntimeError("PyYAML is required. Run ./docker_run.sh setup.")
    if template.exists():
        raw = yaml.safe_load(template.read_text())
        if isinstance(raw, dict) and "user" in raw and "advanced" in raw:
            return raw
    return {
        "user": {},
        "advanced": {
            "model_repo_id": "nasa-ibm-ai4science/Surya-1.0",
            "model_allow_patterns": ["config.yaml", "scalers.yaml", "surya.366m.v1.pt"],
            "s3_bucket": S3_BUCKET,
            "cadence_minutes": 60,
            "time_delta_input_minutes": [-60, 0],
            "time_delta_target_minutes": 60,
            "download_skip_existing": True,
            "download_verify_size": False,
            "download_match_tolerance_minutes": 0,
            "prune_validation_data_to_window": False,
            "num_workers": 0,
            "prefetch_factor": 2,
            "gt_prefetch_workers": 4,
            "disable_autocast": False,
            "enable_tf32": True,
            "enable_cudnn_benchmark": True,
            "cpu_threads": 0,
            "debug_mode": False,
            "prediction_dtype": "float32",
        },
    }


def write_easy_config(
    outdir: Path,
    start: datetime,
    end: datetime,
    rollout_steps: int,
) -> Path:
    cfg = _load_template()
    user = dict(cfg.get("user") or {})
    advanced = dict(cfg.get("advanced") or {})

    SDO_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    outdir.mkdir(parents=True, exist_ok=True)

    user.update(
        {
            "start_datetime": fmt_utc(start),
            "end_datetime": fmt_utc(end),
            "prompt_for_dates": False,
            "output_dir": str(outdir.resolve()),
            "rollout_steps": int(rollout_steps),
        }
    )
    advanced.update(
        {
            "foundation_config_path": str((MODEL_DIR / "config.yaml").resolve()),
            "scalers_path": str((MODEL_DIR / "scalers.yaml").resolve()),
            "weights_path": str((MODEL_DIR / "surya.366m.v1.pt").resolve()),
            "model_repo_id": "nasa-ibm-ai4science/Surya-1.0",
            "validation_data_dir": str(SDO_DIR.resolve()),
            "index_path": str((outdir / "index.csv").resolve()),
            "device": "cuda",
            "dtype": "bfloat16",
            "show_progress": True,
            "debug_mode": False,
            "debug_log_path": str((outdir / "inference_debug.txt").resolve()),
            "download_skip_existing": True,
            "s3_bucket": S3_BUCKET,
        }
    )
    path = outdir / "config_easy.yaml"
    path.write_text(yaml.safe_dump({"user": user, "advanced": advanced}, sort_keys=False))
    return path


def run_easy_inference(
    config_path: Path,
    skip_gt: bool,
    skip_download: bool = False,
    log: LogFn | None = None,
) -> None:
    script = SURYA_ROOT / "easy_inference" / "run_easy_inference.py"
    if not script.exists():
        raise RuntimeError(
            f"Surya easy_inference is missing at {script}. Run ./docker_run.sh setup."
        )
    cmd = [
        sys.executable,
        str(script),
        "--config-path",
        str(Path(config_path).resolve()),
        "--no-prompt",
    ]
    if skip_gt:
        cmd.append("--skip-gt")
    if skip_download:
        cmd.append("--skip-download")
    env = os.environ.copy()
    env["PYTHONPATH"] = (
        str(SURYA_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    ).rstrip(os.pathsep)
    env.setdefault("HF_HOME", str(Path.home() / ".cache" / "huggingface"))
    _log(log, "Launching Surya easy_inference (cuda / bfloat16)…")
    proc = subprocess.Popen(
        cmd,
        cwd=str(SURYA_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        _log(log, line.rstrip())
    code = proc.wait()
    if code != 0:
        raise RuntimeError(f"Surya easy_inference exited {code}")


def find_prediction_nc(outdir: Path) -> Path | None:
    direct = outdir / "prediction.nc"
    if direct.exists():
        return direct
    matches = sorted(outdir.rglob("prediction.nc"))
    return matches[0] if matches else None


def write_run_meta(outdir: Path, meta: dict[str, Any]) -> Path:
    path = outdir / "run_meta.json"
    path.write_text(json.dumps(meta, indent=2, default=str) + "\n")
    return path


def run_forecast_to_dir(
    outdir: Path,
    lead_hours: int = 2,
    start: datetime | None = None,
    end: datetime | None = None,
    smoke: bool = False,
    skip_gt: bool | None = None,
    source: str = "live",
    log: LogFn | None = None,
) -> dict[str, Any]:
    """Ingest SDO (live JSOC NRT or archive bench), run Surya, write prediction.nc."""
    outdir = Path(outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    try:
        import torch

        _log(
            log,
            f"cuda available? {torch.cuda.is_available()} "
            f"device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}",
        )
    except Exception as exc:  # noqa: BLE001
        _log(log, f"torch probe failed: {exc!r}")

    skip_download = False
    ingest_meta: dict[str, Any] = {}
    source = (source or "live").strip().lower()
    if smoke:
        source = "bench"

    if smoke or source == "bench":
        if smoke:
            start_dt = parse_utc(SMOKE_START)
            end_dt = parse_utc(SMOKE_END)
            rollout_steps = 0
            lead_hours = 1
            init = start_dt + timedelta(hours=1)
            if skip_gt is None:
                skip_gt = False
            _log(log, f"Smoke window {fmt_utc(start_dt)} → {fmt_utc(end_dt)} (canned bench hour)")
        elif start is not None and end is not None:
            start_dt, end_dt = start, end
            spec = HORIZONS.get(int(lead_hours), HORIZONS[2])
            rollout_steps = int(spec["rollout_steps"])
            archive_end = latest_sdo_hour(log=log)
            if end_dt > archive_end:
                _log(
                    log,
                    f"Clamping end {fmt_utc(end_dt)} to last bench file {fmt_utc(archive_end)}.",
                )
                end_dt = archive_end
            init = start_dt + timedelta(hours=1)
            if skip_gt is None:
                skip_gt = True
        else:
            archive_end = latest_sdo_hour(log=log)
            init = init_from_archive_end(archive_end, int(lead_hours))
            start_dt, end_dt, rollout_steps = window_for(init, int(lead_hours))
            if skip_gt is None:
                skip_gt = True
            _log(
                log,
                f"Archive SDO init {fmt_utc(init)} UTC  lead={lead_hours}h  "
                f"(nasa-surya-bench ends {fmt_utc(archive_end)})",
            )
        disclaimer = DISCLAIMER_BENCH
        sdo_source = f"s3://{S3_BUCKET} (archive SDO, not live JSOC)"
    else:
        from ingest_sdo import ingest_live_window

        spec = HORIZONS.get(int(lead_hours), HORIZONS[2])
        rollout_steps = int(spec["rollout_steps"])
        ingest_meta = ingest_live_window(lead_hours=int(lead_hours), log=log)
        init = ingest_meta["init"]
        start_dt = ingest_meta["start"]
        end_dt = ingest_meta["end"]
        skip_gt = True if skip_gt is None else skip_gt
        skip_download = True
        disclaimer = DISCLAIMER
        sdo_source = ingest_meta.get("note") or "jsoc-nrt-synoptic"
        _log(
            log,
            f"Live JSOC NRT init {fmt_utc(init)} UTC  lead={lead_hours}h  "
            f"(1k synoptic upsampled; vector HMI zeroed)",
        )

    t0 = time.time()
    config_path = write_easy_config(outdir, start_dt, end_dt, rollout_steps)
    _log(log, f"Wrote {config_path}")

    with GpuLock():
        run_easy_inference(
            config_path,
            skip_gt=bool(skip_gt),
            skip_download=skip_download,
            log=log,
        )

    pred = find_prediction_nc(outdir)
    if pred is None:
        raise RuntimeError(f"easy_inference finished but prediction.nc was not in {outdir}")

    latest = OUTPUTS / "latest"
    latest.mkdir(parents=True, exist_ok=True)
    dest = latest / "prediction.nc"
    if pred.resolve() != dest.resolve():
        shutil.copy2(pred, dest)

    elapsed = time.time() - t0
    meta = {
        "model": "surya-1.0",
        "source": "nasa-ibm-ai4science/Surya-1.0",
        "init_time_utc": iso_z(init),
        "start_utc": iso_z(start_dt),
        "end_utc": iso_z(end_dt),
        "lead_hours": int(lead_hours),
        "rollout_steps": int(rollout_steps),
        "device": "cuda",
        "dtype": "bfloat16",
        "seconds_total": round(elapsed, 1),
        "prediction_nc": str(pred),
        "sdo_source": sdo_source,
        "sdo_ingest": ingest_meta.get("source") or source,
        "skip_gt": bool(skip_gt),
        "disclaimer": disclaimer,
        "hostname": os.uname().nodename,
        "finished_utc": utc_now(),
        "downstream": {
            "flare": None,
            "solar_wind": None,
            "note": "v1 is zero-shot disk forecast only. Flare/wind heads are later.",
        },
    }
    write_run_meta(outdir, meta)
    write_run_meta(latest, meta)
    _log(log, f"Wrote {outdir / 'run_meta.json'} in {elapsed:.1f}s")
    return meta
