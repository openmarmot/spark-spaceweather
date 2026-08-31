#!/usr/bin/env python3
"""Non-interactive Surya disk forecast. Writes prediction.nc + run_meta.json."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from surya_core import HORIZONS, OUTPUTS, parse_utc, run_forecast_to_dir

ROOT = Path(__file__).resolve().parent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lead-hours",
        type=int,
        default=2,
        choices=sorted(HORIZONS),
        help="Autoregressive solar-disk lead. Default 2.",
    )
    parser.add_argument(
        "--start",
        type=str,
        default=None,
        help="UTC start of the SDO window, e.g. 2014-10-23 10:00:00.",
    )
    parser.add_argument(
        "--end",
        type=str,
        default=None,
        help="UTC end of the SDO window. Required with --start.",
    )
    parser.add_argument(
        "--source",
        choices=("live", "bench"),
        default="live",
        help="live = JSOC NRT synoptic (today's Sun). bench = nasa-surya-bench archive.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Canned 2014-10-23 1-hour run known to exist in nasa-surya-bench.",
    )
    parser.add_argument(
        "--skip-gt",
        action="store_true",
        help="Do not load ground-truth frames (faster; used for 'latest' archive hour).",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default=None,
        help="Output directory. Default: ./outputs/latest",
    )
    args = parser.parse_args()

    if (args.start is None) ^ (args.end is None):
        parser.error("--start and --end must be given together")

    outdir = Path(args.outdir) if args.outdir else OUTPUTS / "latest"
    start = parse_utc(args.start) if args.start else None
    end = parse_utc(args.end) if args.end else None
    meta = run_forecast_to_dir(
        outdir=outdir,
        lead_hours=args.lead_hours,
        start=start,
        end=end,
        smoke=args.smoke,
        skip_gt=True if args.skip_gt else None,
        source="bench" if args.smoke else args.source,
    )
    print(f"init {meta['init_time_utc']}  lead {meta['lead_hours']}h  {meta['seconds_total']}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
