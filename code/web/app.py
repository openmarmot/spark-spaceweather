#!/usr/bin/env python3
"""Spark Space Weather — Flask UI in front of Surya on the DGX Spark."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, abort, jsonify, render_template, request, send_file

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from surya_core import HORIZONS, parse_utc  # noqa: E402
from swpc import fetch_swpc, read_cache  # noqa: E402

JOBS_DIR = ROOT / "outputs" / "jobs"
PORT = int(os.environ.get("SPARK_SPACEWEATHER_PORT", "8089"))

app = Flask(__name__, template_folder="templates", static_folder="static")

_jobs: dict[str, dict] = {}
_jobs_lock = threading.Lock()
_queue: list[str] = []
_cv = threading.Condition(_jobs_lock)
_worker_started = False
_model_state = "cold"
_swpc_cache: dict | None = None
_swpc_lock = threading.Lock()
_swpc_wake = threading.Event()
_last_swpc_client = 0.0
SWPC_IDLE_AFTER_S = 180
SWPC_LOOP_S = 30


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def persist(job: dict) -> None:
    path = JOBS_DIR / job["id"] / "job.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    slim = {k: v for k, v in job.items() if k != "result"}
    path.write_text(json.dumps(slim, indent=2, default=str) + "\n")


def public_job(job: dict) -> dict:
    out = {k: v for k, v in job.items() if k != "result"}
    out["has_result"] = job.get("result") is not None or job.get("status") == "done"
    return out


def log_job(job: dict, msg: str) -> None:
    line = f"{utc_now()}  {msg}"
    print(line, flush=True)
    job.setdefault("log", []).append(line)
    job["log"] = job["log"][-200:]
    job["updated_utc"] = utc_now()
    persist(job)


def run_one(job: dict) -> None:
    global _model_state
    from extract_surya import extract_result
    from surya_core import run_forecast_to_dir

    _model_state = "running"
    outdir = JOBS_DIR / job["id"]
    outdir.mkdir(parents=True, exist_ok=True)
    lead = int(job["lead_hours"])
    eta = HORIZONS.get(lead, {}).get("eta_s", lead * 90 + 40)
    t0 = time.time()
    stop = threading.Event()

    def ticker() -> None:
        while not stop.wait(1.0):
            elapsed = time.time() - t0
            job["progress"] = int(min(92, 5 + 87 * elapsed / max(eta, 1)))
            job["elapsed_s"] = int(elapsed)

    th = threading.Thread(target=ticker, daemon=True)
    th.start()
    try:
        job["status"] = "running"
        job["progress"] = 5
        start = parse_utc(job["start_utc"]) if job.get("start_utc") else None
        end = parse_utc(job["end_utc"]) if job.get("end_utc") else None
        source = "bench" if job.get("smoke") else (job.get("source") or "live")
        log_job(
            job,
            f"Surya disk forecast lead={lead}h source={source} "
            f"start={job.get('start_utc') or 'auto'}",
        )
        run_forecast_to_dir(
            outdir=outdir,
            lead_hours=lead,
            start=start,
            end=end,
            smoke=bool(job.get("smoke")),
            source=source,
            log=lambda m: log_job(job, str(m)),
        )
        job["status"] = "extracting"
        log_job(job, "Rendering AIA/HMI previews…")
        result = extract_result(outdir)
        job["result"] = result
        job["status"] = "done"
        job["progress"] = 100
        job["elapsed_s"] = int(time.time() - t0)
        job["init_time_utc"] = result.get("init_time_utc")
        _model_state = "ready"
        log_job(job, "Done")
        persist(job)
    finally:
        stop.set()


def worker_loop() -> None:
    global _model_state
    print("Spark Space Weather worker started", flush=True)
    while True:
        with _cv:
            while not _queue:
                _cv.wait()
            job_id = _queue.pop(0)
            job = _jobs.get(job_id)
        if job is None:
            continue
        try:
            run_one(job)
        except Exception as exc:  # noqa: BLE001
            job["status"] = "error"
            job["error"] = f"{type(exc).__name__}: {exc}"
            job["progress"] = 0
            _model_state = "error"
            log_job(job, job["error"])
            traceback.print_exc()
            persist(job)


def ensure_worker() -> None:
    global _worker_started
    with _jobs_lock:
        if _worker_started:
            return
        t = threading.Thread(target=worker_loop, name="surya-worker", daemon=True)
        t.start()
        _worker_started = True


def enqueue(job: dict) -> None:
    ensure_worker()
    with _cv:
        _jobs[job["id"]] = job
        _queue.append(job["id"])
        job["queue_position"] = len(_queue)
        _cv.notify()
    persist(job)


def load_jobs_from_disk() -> None:
    if not JOBS_DIR.exists():
        return
    for job_json in JOBS_DIR.glob("*/job.json"):
        try:
            data = json.loads(job_json.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if data.get("status") in {"queued", "running", "extracting"}:
            data["status"] = "error"
            data["error"] = "Interrupted by server restart"
            persist(data)
        result_path = job_json.parent / "result.json"
        if data.get("status") == "done" and result_path.exists():
            try:
                data["result"] = json.loads(result_path.read_text())
            except (OSError, json.JSONDecodeError):
                pass
        _jobs[data["id"]] = data


def _swpc_client_active() -> bool:
    last = _last_swpc_client
    return last > 0 and (time.monotonic() - last) < SWPC_IDLE_AFTER_S


def _note_swpc_client() -> None:
    global _last_swpc_client
    _last_swpc_client = time.monotonic()
    _swpc_wake.set()


def swpc_snapshot(force: bool = False, refresh: bool = False) -> dict:
    global _swpc_cache
    with _swpc_lock:
        have = _swpc_cache
        if have is None:
            have = read_cache()
            if have is not None:
                _swpc_cache = have
        if have is not None and not force and not refresh:
            return have
    try:
        data = fetch_swpc(force=force)
    except Exception as exc:  # noqa: BLE001
        with _swpc_lock:
            if _swpc_cache is None:
                _swpc_cache = {
                    "fetched_utc": utc_now(),
                    "errors": {"swpc": f"{type(exc).__name__}: {exc}"},
                    "disclaimer": "SWPC fetch failed.",
                }
            return _swpc_cache
    with _swpc_lock:
        _swpc_cache = data
        return data


def swpc_loop() -> None:
    while True:
        _swpc_wake.wait(timeout=SWPC_LOOP_S)
        _swpc_wake.clear()
        if not _swpc_client_active():
            continue
        try:
            swpc_snapshot(refresh=True)
        except Exception:
            traceback.print_exc()


@app.get("/")
@app.get("/j/<job_id>")
def index(job_id: str | None = None):
    return render_template("index.html")


@app.get("/api/health")
def health():
    busy = any(j.get("status") in {"queued", "running", "extracting"} for j in _jobs.values())
    return jsonify(
        {
            "ok": True,
            "service": "spark-spaceweather",
            "port": PORT,
            "model": {
                "name": "surya-1.0",
                "state": "running" if busy else _model_state,
                "note": (
                    "Surya 1.0 disk forecast. Default init is live JSOC NRT synoptic "
                    "(today's Sun, 1k upsampled). Smoke uses the 2014 bench archive. "
                    "SWPC on the right does not need the GPU."
                ),
            },
            "horizons": HORIZONS,
        }
    )


@app.get("/api/swpc")
def swpc_ep():
    _note_swpc_client()
    return jsonify(swpc_snapshot())


@app.post("/api/forecast")
def forecast():
    body = request.get_json(force=True, silent=True) or {}
    lead = int(body.get("lead_hours") or 2)
    if lead not in HORIZONS:
        return jsonify({"error": f"lead_hours must be one of {sorted(HORIZONS)}"}), 400
    spec = HORIZONS[lead]
    start = (body.get("start") or "").strip() or None
    end = (body.get("end") or "").strip() or None
    if (start is None) ^ (end is None):
        return jsonify({"error": "start and end must be given together"}), 400
    if start:
        try:
            parse_utc(start)
            parse_utc(end)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
    job_id = uuid.uuid4().hex[:12]
    job = {
        "id": job_id,
        "status": "queued",
        "progress": 0,
        "created_utc": utc_now(),
        "updated_utc": utc_now(),
        "lead_hours": lead,
        "nsteps": spec["rollout_steps"] + 1,
        "eta_s": spec["eta_s"],
        "skill": spec["skill"],
        "start_utc": start,
        "end_utc": end,
        "source": (body.get("source") or "live").strip().lower(),
        "smoke": bool(body.get("smoke")),
        "log": [],
        "error": None,
        "result": None,
    }
    enqueue(job)
    return jsonify(public_job(job)), 202


@app.get("/api/jobs")
def list_jobs():
    with _jobs_lock:
        items = [public_job(j) for j in _jobs.values()]
    items.sort(key=lambda j: j.get("created_utc") or "", reverse=True)
    return jsonify({"jobs": items[:20]})


@app.get("/api/jobs/<job_id>")
def get_job(job_id: str):
    job = _jobs.get(job_id)
    if job is None:
        path = JOBS_DIR / job_id / "job.json"
        if not path.exists():
            return jsonify({"error": "unknown job"}), 404
        job = json.loads(path.read_text())
    return jsonify(public_job(job))


@app.get("/api/jobs/<job_id>/result")
def get_result(job_id: str):
    job = _jobs.get(job_id)
    result = None
    if job and job.get("result") is not None:
        result = job["result"]
    else:
        path = JOBS_DIR / job_id / "result.json"
        if path.exists():
            result = json.loads(path.read_text())
    if result is None:
        return jsonify({"error": "result not ready"}), 404
    return jsonify(result)


def _safe_output_file(root: Path, name: str) -> Path:
    if "/" in name or name.startswith("."):
        abort(404)
    if not name.endswith((".png", ".json", ".nc", ".csv", ".txt", ".yaml")):
        abort(404)
    path = (root / name).resolve()
    base = root.resolve()
    if base not in path.parents and path != base:
        abort(404)
    if not path.exists():
        abort(404)
    return path


@app.get("/api/jobs/<job_id>/file/<path:name>")
def job_file(job_id: str, name: str):
    return send_file(_safe_output_file(JOBS_DIR / job_id, name))


@app.get("/api/latest/file/<path:name>")
def latest_file(name: str):
    return send_file(_safe_output_file(ROOT / "outputs" / "latest", name))


@app.get("/api/latest")
def latest():
    latest_path = ROOT / "outputs" / "latest" / "result.json"
    if latest_path.exists():
        return jsonify({"job": None, "result": json.loads(latest_path.read_text())})
    with _jobs_lock:
        done = [j for j in _jobs.values() if j.get("status") == "done"]
    done.sort(key=lambda j: j.get("updated_utc") or j.get("created_utc") or "", reverse=True)
    if not done:
        return jsonify({"error": "no completed forecast yet"}), 404
    job = done[0]
    result = job.get("result")
    if result is None:
        path = JOBS_DIR / job["id"] / "result.json"
        if path.exists():
            result = json.loads(path.read_text())
    if result is None:
        return jsonify({"error": "result not ready"}), 404
    return jsonify({"job": public_job(job), "result": result})


def main() -> None:
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    load_jobs_from_disk()
    ensure_worker()
    threading.Thread(target=swpc_loop, name="swpc-poll", daemon=True).start()
    print(f"Spark Space Weather listening on 0.0.0.0:{PORT}", flush=True)
    app.run(host="0.0.0.0", port=PORT, debug=False, use_reloader=False, threaded=True)


if __name__ == "__main__":
    main()
