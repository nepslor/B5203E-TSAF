"""Download archived weather *forecasts* for one or more locations from Open-Meteo.

Why forecasts and not observations?
At forecast time (11:30 on day D-1 in the EnergyBench setting) you only know a
weather *forecast* for day D, not what the weather will actually be. A model
trained on observed weather (or on reanalysis) learns from inputs that are more
accurate than anything it will get when it is used, and looks better in
backtests than it will be live.

Which forecast is fair?
This script uses Open-Meteo's Previous Model Runs API, which stores each
model's forecast at fixed lead times: the variable ``X_previous_dayN`` is the
value of X predicted N*24 hours before its valid time.

* ``--lead-day 2`` (default) is always issued before 11:30 on D-1 for every
  quarter-hour of D, so it is safe for the day-ahead task (slightly older than
  what EnergyBench models get: a conservative choice).
* ``--lead-day 1`` is NOT safe: for most hours of D it was issued after the
  11:30 cut-off, so it leaks information. The script refuses it unless you add
  ``--allow-leak`` (useful only to measure how much the leak would help).
* Do not use Open-Meteo's "Historical Forecast API" for training either: it
  stitches together the first hours of successive runs, i.e. very short lead
  times that you never have at 11:30 the day before.

Free for non-commercial use, fewer than 10,000 API calls a day, no key needed.
Archive: ICON-EU and GFS from about January 2024, ECMWF IFS 0.25 deg from about
March 2024 (some variables later). Hourly values.

Examples
--------
    # default point of a zone (see zones.py)
    python download_weather.py --zone BE --start 2024-03-01 --end 2026-11-29
    # your own points, e.g. two offshore wind sites and a city
    python download_weather.py --point northsea:51.6:2.9 --point brussels:50.85:4.35 \
        --start 2025-01-01 --end 2025-12-31 --name BE_custom
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import requests

from zones import get_zone

API = "https://previous-runs-api.open-meteo.com/v1/forecast"
HERE = Path(__file__).resolve().parent

DEFAULT_MODELS = ["icon_eu", "gfs_seamless", "ecmwf_ifs025"]
DEFAULT_VARIABLES = [
    "temperature_2m",          # load (heating/cooling), solar panel efficiency
    "cloud_cover",             # solar
    "shortwave_radiation",     # solar (global horizontal irradiance)
    "direct_normal_irradiance",
    "diffuse_radiation",
    "wind_speed_10m",
    "wind_speed_100m",         # wind power (hub height)
    "wind_direction_100m",
]


def parse_point(text: str) -> tuple[str, float, float]:
    try:
        name, lat, lon = text.split(":")
        return name, float(lat), float(lon)
    except ValueError:
        raise argparse.ArgumentTypeError(f"--point must be name:lat:lon, got {text!r}")


def year_chunks(start: str, end: str):
    """Split [start, end] (inclusive days) into calendar-year pieces."""
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    while s <= e:
        stop = min(e, pd.Timestamp(year=s.year, month=12, day=31))
        yield s.date().isoformat(), stop.date().isoformat()
        s = stop + pd.Timedelta(days=1)


def fetch(points, model: str, variables, lead_day: int, start: str, end: str) -> pd.DataFrame:
    """One model, all points, one date range -> columns '<point>.<model>.<variable>'."""
    hourly = [f"{v}_previous_day{lead_day}" for v in variables]
    params = {
        "latitude": ",".join(str(p[1]) for p in points),
        "longitude": ",".join(str(p[2]) for p in points),
        "hourly": ",".join(hourly),
        "models": model,
        "start_date": start,
        "end_date": end,
        "timezone": "UTC",
        "wind_speed_unit": "ms",
    }
    for attempt in range(4):
        try:
            r = requests.get(API, params=params, timeout=300)
        except (requests.ConnectionError, requests.Timeout) as e:
            print(f"  network error ({type(e).__name__}), retrying", file=sys.stderr)
            time.sleep(15 * (attempt + 1))
            continue
        if r.status_code == 429:  # rate limited: wait and retry
            time.sleep(60 * (attempt + 1))
            continue
        if not r.ok:
            raise RuntimeError(f"Open-Meteo {r.status_code}: {r.text[:300]}")
        break
    else:
        raise RuntimeError("Open-Meteo kept rate-limiting; try again later or download less at once")
    payload = r.json()
    payload = payload if isinstance(payload, list) else [payload]
    frames = []
    for (name, _, _), loc in zip(points, payload):
        h = loc["hourly"]
        df = pd.DataFrame({f"{name}.{model}.{v}": h[f"{v}_previous_day{lead_day}"] for v in variables},
                          index=pd.to_datetime(h["time"]).tz_localize("UTC"))
        frames.append(df)
    return pd.concat(frames, axis=1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zone", help="use the zone's default point (zones.py), e.g. BE")
    ap.add_argument("--point", action="append", type=parse_point, default=[],
                    help="name:lat:lon, repeatable (e.g. --point brussels:50.85:4.35)")
    ap.add_argument("--start", required=True, help="first day, YYYY-MM-DD (UTC)")
    ap.add_argument("--end", required=True, help="last day (inclusive), YYYY-MM-DD (UTC)")
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS), help=f"comma list (default {','.join(DEFAULT_MODELS)})")
    ap.add_argument("--variables", default=",".join(DEFAULT_VARIABLES), help="comma list of Open-Meteo hourly variables")
    ap.add_argument("--lead-day", type=int, default=2, help="forecast issued N days before valid time (default 2)")
    ap.add_argument("--allow-leak", action="store_true", help="permit --lead-day 0 or 1 (leaks future information)")
    ap.add_argument("--freq", default="1h", help="output grid: 1h (native) or 15min (linear interpolation)")
    ap.add_argument("--name", help="label for the output file (default: the zone or 'custom')")
    ap.add_argument("--out", help="output CSV (default data/weather_<name>_<start>_<end>.csv)")
    args = ap.parse_args(argv)

    points = list(args.point)
    if args.zone:
        points.insert(0, get_zone(args.zone)["default_point"])
    if not points:
        ap.error("give --zone and/or at least one --point")
    if args.lead_day < 2 and not args.allow_leak:
        ap.error("--lead-day below 2 uses forecasts issued after the 11:30 D-1 cut-off for most "
                 "hours of D (information leak). Add --allow-leak if that is really what you want.")
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    variables = [v.strip() for v in args.variables.split(",") if v.strip()]

    frames = []
    for model in models:
        parts = []
        for a, b in year_chunks(args.start, args.end):
            print(f"  {model:14s} {a} -> {b}", file=sys.stderr)
            parts.append(fetch(points, model, variables, args.lead_day, a, b))
        frames.append(pd.concat(parts))
    df = pd.concat(frames, axis=1)
    df = df.dropna(axis=1, how="all")  # a model may not archive every variable
    if args.freq != "1h":
        grid = pd.date_range(df.index[0], df.index[-1] + pd.Timedelta("1h"), freq=args.freq, inclusive="left")
        df = df.reindex(df.index.union(grid)).interpolate(method="time", limit_area="inside").reindex(grid)
    df.index.name = "time_utc"

    name = args.name or (get_zone(args.zone)["name"] if args.zone else "custom")
    out = Path(args.out) if args.out else HERE / "data" / f"weather_{name}_{args.start}_{args.end}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, float_format="%.3f")
    print(f"\nSaved {len(df)} rows x {df.shape[1]} columns to {out}", file=sys.stderr)
    print("Points: " + ", ".join(f"{n} ({la}, {lo})" for n, la, lo in points), file=sys.stderr)
    missing = df.isna().mean().sort_values(ascending=False)
    if missing.iloc[0] > 0:
        print("Share of missing hours (worst columns):", file=sys.stderr)
        print(missing.head(8).round(3).to_string(), file=sys.stderr)


if __name__ == "__main__":
    main()
