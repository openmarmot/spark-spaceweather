#!/usr/bin/env python3
"""Fetch + cache NOAA SWPC and NASA DONKI products. UI works if Surya is cold."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
CACHE_PATH = ROOT / "outputs" / "swpc_cache.json"
UA = "SparkSpaceWeather/1.0 (local DGX Spark; research dashboard; not an SWPC product)"
TIMEOUT = 12.0
BACKOFF_MAX_S = 30 * 60

# Match origin cadence, not the UI poll. Realtime files update ~1 min;
# alerts/OVATION a few minutes; Enlil/F10.7/DONKI hours.
GROUPS: dict[str, dict[str, Any]] = {
    "realtime": {
        "ttl_s": 90,
        "swpc": ("kp_1m", "rtsw_mag", "rtsw_wind", "goes_xrays"),
    },
    "nowcast": {
        "ttl_s": 300,
        "swpc": ("scales", "kp", "kp_forecast", "ovation", "alerts"),
    },
    "slow": {
        "ttl_s": 900,
        "swpc": ("enlil", "f107", "forecast_text"),
    },
    "donki": {
        "ttl_s": 900,
        "swpc": (),
        "donki": True,
    },
}

DISCLAIMER = (
    "NOAA SWPC and NASA DONKI operational products. Not produced by Surya. "
    "This dashboard is not an SWPC product."
)

_fetch_lock = threading.Lock()
_backoff_until: dict[str, datetime] = {}
_fail_streak: dict[str, int] = {}

SWPC = {
    "scales": "https://services.swpc.noaa.gov/products/noaa-scales.json",
    "kp": "https://services.swpc.noaa.gov/products/noaa-planetary-k-index.json",
    "kp_forecast": "https://services.swpc.noaa.gov/products/noaa-planetary-k-index-forecast.json",
    "kp_1m": "https://services.swpc.noaa.gov/json/planetary_k_index_1m.json",
    "rtsw_mag": "https://services.swpc.noaa.gov/json/rtsw/rtsw_mag_1m.json",
    "rtsw_wind": "https://services.swpc.noaa.gov/json/rtsw/rtsw_wind_1m.json",
    "ovation": "https://services.swpc.noaa.gov/json/ovation_aurora_latest.json",
    "enlil": "https://services.swpc.noaa.gov/json/enlil_time_series.json",
    "f107": "https://services.swpc.noaa.gov/json/f107_cm_flux.json",
    "goes_xrays": "https://services.swpc.noaa.gov/json/goes/primary/xrays-6-hour.json",
    "alerts": "https://services.swpc.noaa.gov/products/alerts.json",
    "forecast_text": "https://services.swpc.noaa.gov/text/3-day-forecast.txt",
}

DONKI_BASE = "https://kauai.ccmc.gsfc.nasa.gov/DONKI/WS/get"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _get(url: str, timeout: float = TIMEOUT) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "*/*"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        ctype = resp.headers.get("Content-Type") or ""
        text = raw.decode("utf-8", "replace")
        if "json" in ctype or url.endswith(".json") or text[:1] in "{[":
            return json.loads(text)
        return text


def fetch_one(key: str, url: str) -> tuple[Any, str | None]:
    try:
        return _get(url), None
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError) as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _as_list(payload: Any) -> list:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("data", "items", "results"):
            if isinstance(payload.get(key), list):
                return payload[key]
    return []


def _num(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _active_rows(rows: list[dict], prefer: str = "SOLAR1") -> list[dict]:
    active = [r for r in rows if isinstance(r, dict) and r.get("active") is True]
    if not active:
        active = [r for r in rows if isinstance(r, dict)]
    preferred = [r for r in active if str(r.get("source") or "").upper() == prefer]
    return preferred or active


def goes_class(flux: float | None) -> str:
    if flux is None or flux <= 0:
        return "—"
    if flux < 1e-7:
        return f"A{flux / 1e-8:.1f}"
    if flux < 1e-6:
        return f"B{flux / 1e-7:.1f}"
    if flux < 1e-5:
        return f"C{flux / 1e-6:.1f}"
    if flux < 1e-4:
        return f"M{flux / 1e-5:.1f}"
    return f"X{flux / 1e-4:.1f}"


def _headline(message: str) -> str:
    lines = [ln.strip() for ln in (message or "").splitlines() if ln.strip()]
    for ln in lines:
        if ln.lower().startswith(("space weather message", "serial number", "issue time")):
            continue
        return ln[:180]
    return (message or "")[:180]


def _scales(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    current = raw.get("0") or {}
    yesterday = raw.get("-1") or {}
    days = []
    for key in ("1", "2", "3"):
        row = raw.get(key)
        if isinstance(row, dict):
            days.append(row)
    return {"current": current, "yesterday": yesterday, "forecast_days": days}


def _latest_kp(raw: Any) -> dict[str, Any] | None:
    rows = _as_list(raw)
    for row in reversed(rows):
        if not isinstance(row, dict):
            continue
        kp = _num(row.get("Kp") if "Kp" in row else row.get("kp"))
        if kp is None:
            continue
        return {
            "time_tag": row.get("time_tag"),
            "kp": kp,
            "a_running": _num(row.get("a_running")),
            "station_count": row.get("station_count"),
        }
    return None


def _kp_forecast(raw: Any) -> list[dict[str, Any]]:
    out = []
    for row in _as_list(raw):
        if not isinstance(row, dict):
            continue
        kp = _num(row.get("kp") if "kp" in row else row.get("Kp"))
        if kp is None:
            continue
        out.append(
            {
                "time_tag": row.get("time_tag"),
                "kp": kp,
                "observed": row.get("observed"),
                "noaa_scale": row.get("noaa_scale"),
            }
        )
    return out[-80:]


def _l1(mag_raw: Any, wind_raw: Any) -> dict[str, Any]:
    mag_rows = _active_rows(_as_list(mag_raw))
    wind_rows = _active_rows(_as_list(wind_raw))
    mag = mag_rows[0] if mag_rows else {}
    wind = wind_rows[0] if wind_rows else {}

    def series(rows: list[dict], key: str, n: int = 180) -> list[dict[str, Any]]:
        points = []
        for row in rows[: n * 2]:
            if not isinstance(row, dict):
                continue
            val = _num(row.get(key))
            if val is None:
                continue
            points.append({"t": row.get("time_tag"), "v": val})
            if len(points) >= n:
                break
        points.reverse()
        return points[::5] if len(points) > 80 else points

    speed = _num(wind.get("proton_speed"))
    density = _num(wind.get("proton_density"))
    bz = _num(mag.get("bz_gsm"))
    bt = _num(mag.get("bt"))
    return {
        "time_tag": wind.get("time_tag") or mag.get("time_tag"),
        "source": wind.get("source") or mag.get("source"),
        "speed_kms": speed,
        "density_cm3": density,
        "temperature_k": _num(wind.get("proton_temperature")),
        "bz_gsm_nt": bz,
        "bt_nt": bt,
        "speed_series": series(wind_rows, "proton_speed"),
        "density_series": series(wind_rows, "proton_density"),
        "bz_series": series(mag_rows, "bz_gsm"),
    }


def _goes(raw: Any) -> dict[str, Any]:
    long_ch = [
        r
        for r in _as_list(raw)
        if isinstance(r, dict) and str(r.get("energy") or "").startswith("0.1")
    ]
    series = []
    for row in long_ch[-240:]:
        flux = _num(row.get("flux"))
        if flux is None:
            continue
        series.append({"t": row.get("time_tag"), "flux": flux})
    latest = series[-1] if series else {}
    flux = latest.get("flux")
    return {
        "time_tag": latest.get("t"),
        "flux": flux,
        "xray_class": goes_class(flux if isinstance(flux, float) else None),
        "energy": "0.1-0.8nm",
        "series": series[::2] if len(series) > 120 else series,
    }


def _f107(raw: Any) -> dict[str, Any] | None:
    rows = [r for r in _as_list(raw) if isinstance(r, dict)]
    noon = [r for r in rows if str(r.get("reporting_schedule") or "") == "Noon"]
    pick = noon[0] if noon else (rows[0] if rows else None)
    if not pick:
        return None
    return {
        "time_tag": pick.get("time_tag"),
        "flux": _num(pick.get("flux")),
        "ninety_day_mean": _num(pick.get("ninety_day_mean")),
        "schedule": pick.get("reporting_schedule"),
    }


def _enlil(raw: Any) -> dict[str, Any]:
    rows = [r for r in _as_list(raw) if isinstance(r, dict)]
    rows = sorted(rows, key=lambda r: str(r.get("time_tag") or ""))
    if len(rows) > 400:
        step = max(1, len(rows) // 240)
        rows = rows[::step]
    series = []
    for row in rows:
        series.append(
            {
                "t": row.get("time_tag"),
                "speed": _num(row.get("v_r")),
                "density": _num(row.get("earth_particles_per_cm3")),
            }
        )
    last = series[-1] if series else {}
    return {
        "label": "NOAA WSA-ENLIL, not Surya",
        "latest_speed_kms": last.get("speed"),
        "latest_density_cm3": last.get("density"),
        "time_tag": last.get("t"),
        "series": series,
    }


def _ovation(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    coords = raw.get("coordinates") or []
    points = []
    for item in coords:
        if not isinstance(item, (list, tuple)) or len(item) < 3:
            continue
        lon, lat, val = item[0], item[1], item[2]
        try:
            lon_i, lat_i, val_f = int(lon), int(lat), float(val)
        except (TypeError, ValueError):
            continue
        if val_f < 3:
            continue
        if lon_i % 2 or lat_i % 2:
            continue
        points.append([lon_i, lat_i, round(val_f, 1)])
    return {
        "observation_time": raw.get("Observation Time"),
        "forecast_time": raw.get("Forecast Time"),
        "points": points,
        "note": "OVATION aurora nowcast, NOAA SWPC — not Surya.",
    }


def _alerts(raw: Any) -> list[dict[str, Any]]:
    out = []
    for row in _as_list(raw)[:12]:
        if not isinstance(row, dict):
            continue
        out.append(
            {
                "product_id": row.get("product_id"),
                "issue_datetime": row.get("issue_datetime"),
                "headline": _headline(str(row.get("message") or "")),
            }
        )
    return out


def _donki() -> tuple[dict[str, Any], dict[str, str]]:
    end = datetime.now(timezone.utc).date()
    start = end - timedelta(days=7)
    errors: dict[str, str] = {}
    out: dict[str, Any] = {}
    for kind in ("CME", "FLR", "GST"):
        url = f"{DONKI_BASE}/{kind}?startDate={start.isoformat()}&endDate={end.isoformat()}"
        payload, err = fetch_one(kind.lower(), url)
        if err:
            errors[f"donki_{kind.lower()}"] = err
            out[kind.lower()] = []
            continue
        rows = _as_list(payload)[:20]
        slim = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            if kind == "FLR":
                slim.append(
                    {
                        "id": row.get("flrID"),
                        "classType": row.get("classType"),
                        "peakTime": row.get("peakTime"),
                        "beginTime": row.get("beginTime"),
                        "sourceLocation": row.get("sourceLocation"),
                        "activeRegionNum": row.get("activeRegionNum"),
                        "link": row.get("link"),
                    }
                )
            elif kind == "CME":
                start_time = row.get("startTime")
                speed = None
                analyses = row.get("cmeAnalyses") or []
                if isinstance(analyses, list) and analyses and isinstance(analyses[0], dict):
                    speed = analyses[0].get("speed")
                    start_time = start_time or analyses[0].get("time21_5")
                slim.append(
                    {
                        "id": row.get("activityID") or row.get("catalog"),
                        "startTime": start_time,
                        "speed": speed,
                        "note": (row.get("note") or "")[:160],
                        "link": row.get("link"),
                    }
                )
            else:
                slim.append(
                    {
                        "id": row.get("gstID") or row.get("activityID"),
                        "startTime": row.get("startTime"),
                        "link": row.get("link"),
                    }
                )
        out[kind.lower()] = slim
    return out, errors


def _blank_summary() -> dict[str, Any]:
    return {
        "fetched_utc": None,
        "group_fetched_utc": {},
        "errors": {},
        "disclaimer": DISCLAIMER,
        "scales": {},
        "kp_now": None,
        "kp_forecast": [],
        "l1": {},
        "goes": {},
        "f107": None,
        "enlil": {},
        "ovation": {},
        "alerts": [],
        "forecast_text": None,
        "donki": {"cme": [], "flr": [], "gst": []},
    }


def _parse_stamp(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _group_error_keys(name: str) -> tuple[str, ...]:
    spec = GROUPS[name]
    keys = tuple(spec.get("swpc") or ())
    if spec.get("donki"):
        keys = keys + ("donki_cme", "donki_flr", "donki_gst")
    return keys


def _in_backoff(name: str) -> bool:
    until = _backoff_until.get(name)
    return until is not None and datetime.now(timezone.utc) < until


def _clear_backoff(name: str) -> None:
    _backoff_until.pop(name, None)
    _fail_streak.pop(name, None)


def _bump_backoff(name: str) -> None:
    n = _fail_streak.get(name, 0) + 1
    _fail_streak[name] = n
    delay = min(int(GROUPS[name]["ttl_s"]) * (2**n), BACKOFF_MAX_S)
    _backoff_until[name] = datetime.now(timezone.utc) + timedelta(seconds=delay)


def _summarize_group(name: str, raw: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if name == "realtime":
        if "rtsw_mag" in raw or "rtsw_wind" in raw:
            out["l1"] = _l1(raw.get("rtsw_mag"), raw.get("rtsw_wind"))
        if "goes_xrays" in raw:
            out["goes"] = _goes(raw.get("goes_xrays"))
    elif name == "nowcast":
        if "scales" in raw:
            out["scales"] = _scales(raw.get("scales"))
        if "kp" in raw:
            out["kp_now"] = _latest_kp(raw.get("kp"))
        if "kp_forecast" in raw:
            out["kp_forecast"] = _kp_forecast(raw.get("kp_forecast"))
        if "ovation" in raw:
            out["ovation"] = _ovation(raw.get("ovation"))
        if "alerts" in raw:
            out["alerts"] = _alerts(raw.get("alerts"))
    elif name == "slow":
        if "f107" in raw:
            out["f107"] = _f107(raw.get("f107"))
        if "enlil" in raw:
            out["enlil"] = _enlil(raw.get("enlil"))
        if "forecast_text" in raw:
            text = raw.get("forecast_text")
            out["forecast_text"] = text.strip()[:4000] if isinstance(text, str) else None
    return out


def _refresh_group(name: str) -> tuple[dict[str, Any], dict[str, str], bool]:
    spec = GROUPS[name]
    raw: dict[str, Any] = {}
    errors: dict[str, str] = {}
    ok = False
    for key in spec.get("swpc") or ():
        payload, err = fetch_one(key, SWPC[key])
        if err:
            errors[key] = err
        else:
            raw[key] = payload
            ok = True
    fields = _summarize_group(name, raw)
    if spec.get("donki"):
        donki, donki_err = _donki()
        errors.update(donki_err)
        if not donki_err:
            fields["donki"] = donki
            ok = True
        elif any(donki.get(k) for k in ("cme", "flr", "gst")):
            fields["donki"] = donki
            ok = True
    return fields, errors, ok


def read_cache() -> dict[str, Any] | None:
    if not CACHE_PATH.exists():
        return None
    try:
        cached = json.loads(CACHE_PATH.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(cached, dict) or "fetched_utc" not in cached:
        return None
    return cached


def _group_due(cache: dict[str, Any], name: str, force: bool) -> bool:
    if force:
        return True
    if _in_backoff(name):
        return False
    stamps = cache.get("group_fetched_utc")
    stamp = stamps.get(name) if isinstance(stamps, dict) else None
    if not stamp:
        # New group on an already-split cache: fetch it. Legacy single-TTL
        # caches have no per-group stamps — fall back to fetched_utc.
        if isinstance(stamps, dict) and stamps:
            return True
        stamp = cache.get("fetched_utc")
    fetched = _parse_stamp(stamp)
    if fetched is None:
        return True
    age = datetime.now(timezone.utc) - fetched
    return age >= timedelta(seconds=int(GROUPS[name]["ttl_s"]))


def fetch_swpc(force: bool = False) -> dict[str, Any]:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _fetch_lock:
        cached = read_cache() or _blank_summary()
        due = [name for name in GROUPS if _group_due(cached, name, force)]
        if not due:
            return cached

        summary = dict(cached)
        errors = dict(summary.get("errors") or {})
        group_fetched = dict(summary.get("group_fetched_utc") or {})
        summary["errors"] = errors
        summary["group_fetched_utc"] = group_fetched
        summary["disclaimer"] = DISCLAIMER

        for name in due:
            fields, group_err, ok = _refresh_group(name)
            for key in _group_error_keys(name):
                errors.pop(key, None)
            errors.update(group_err)
            if ok:
                summary.update(fields)
                group_fetched[name] = utc_now()
                _clear_backoff(name)
            else:
                _bump_backoff(name)

        stamps = [s for s in group_fetched.values() if isinstance(s, str)]
        if stamps:
            summary["fetched_utc"] = max(stamps)
        CACHE_PATH.write_text(json.dumps(summary, default=str) + "\n")
        return summary


def main() -> int:
    data = fetch_swpc(force=True)
    kp = (data.get("kp_now") or {}).get("kp")
    l1 = data.get("l1") or {}
    goes = data.get("goes") or {}
    print(f"Kp={kp}  Vsw={l1.get('speed_kms')}  Bz={l1.get('bz_gsm_nt')}  X-ray={goes.get('xray_class')}")
    if data.get("errors"):
        print("errors:", json.dumps(data["errors"], indent=2))
    print(f"cached {CACHE_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
