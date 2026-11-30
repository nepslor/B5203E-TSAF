"""Download day-ahead price, load, wind and solar generation for one bidding zone.

Sources
-------
* ``entsoe`` (default): ENTSO-E Transparency Platform, the source EnergyBench
  scores against. Needs a free API token: register on
  https://transparency.entsoe.eu, then ask for "Restful API access" (see the
  README). Pass it with ``--token`` or the ``ENTSOE_TOKEN`` environment variable.
    - price: day-ahead prices (document A44)
    - load:  actual total load (A65, process A16)
    - wind:  actual generation, onshore (B19) + offshore (B18) (A75, process A16)
    - solar: actual generation (B16) (A75, process A16)
* ``energycharts``: Energy-Charts API by Fraunhofer ISE (CC BY 4.0), no key.
  Prices for every zone; load/wind/solar per *country* (not available for DK1
  and DK2, and DE means Germany without Luxembourg).

Output: one CSV with a UTC timestamp index on a regular grid (15 min by default)
and one column per series: price [EUR/MWh], load, wind_onshore, wind_offshore,
wind, solar [MW]. Missing quarter-hours stay empty (NaN): check them before
modelling.

Examples
--------
    python download_targets.py --zone BE --start 2024-01-01 --end 2026-11-29
    python download_targets.py --zone DK1 --start 2025-01-01 --end 2025-12-31 --targets price,wind
    python download_targets.py --zone NL --start 2026-10-01 --end 2026-11-29 --source energycharts
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
import requests

from zones import TARGETS, get_zone

ENTSOE_URL = "https://web-api.tp.entsoe.eu/api"
EC_URL = "https://api.energy-charts.info"
HERE = Path(__file__).resolve().parent

PSR = {"wind_onshore": "B19", "wind_offshore": "B18", "solar": "B16"}
RESOLUTIONS = {"PT15M": "15min", "PT30M": "30min", "PT60M": "60min", "P1D": "1D"}


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def utc_range(start: str, end: str, tz: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Local calendar days [start, end] (both inclusive) as a UTC interval."""
    t0 = pd.Timestamp(start).tz_localize(tz).tz_convert("UTC")
    t1 = (pd.Timestamp(end) + pd.Timedelta(days=1)).tz_localize(tz).tz_convert("UTC")
    return t0, t1


def month_chunks(t0: pd.Timestamp, t1: pd.Timestamp):
    """Split [t0, t1) into pieces of at most one calendar month."""
    edges = [t0] + [e for e in pd.date_range(t0.normalize(), t1, freq="MS", tz="UTC") if t0 < e < t1] + [t1]
    return list(zip(edges[:-1], edges[1:]))


def to_grid(parts: list[pd.Series], freq: str, t0, t1) -> pd.Series:
    """Put series of mixed resolution on one regular grid.

    Coarser data (e.g. hourly) is held constant within its period, finer data is
    averaged. Where two resolutions overlap the finest one wins.
    """
    grid = pd.date_range(t0, t1, freq=freq, inclusive="left")
    out = pd.Series(index=grid, dtype=float)
    for s in sorted(parts, key=lambda s: getattr(s, "attrs", {}).get("res", pd.Timedelta("1h"))):
        s = s[~s.index.duplicated(keep="last")].sort_index()
        res = s.attrs.get("res", pd.Timedelta(freq))
        if res > pd.Timedelta(freq):  # upsample: repeat the value over its period
            idx = pd.date_range(s.index[0], s.index[-1] + res, freq=freq, inclusive="left")
            s = s.reindex(idx, method="ffill", limit=int(res / pd.Timedelta(freq)) - 1)
        elif res < pd.Timedelta(freq):
            s = s.resample(freq).mean()
        out = out.combine_first(s.reindex(grid))  # values already set (finer data) are kept
    return out


# --------------------------------------------------------------------------- #
# ENTSO-E
# --------------------------------------------------------------------------- #
def _strip_ns(root: ET.Element) -> ET.Element:
    for el in root.iter():
        el.tag = el.tag.split("}", 1)[-1]
    return root


def entsoe_get(params: dict, token: str, retries: int = 3) -> ET.Element | None:
    """One API call. Returns the parsed XML, or None when ENTSO-E has no data."""
    params = params | {"securityToken": token}
    for attempt in range(retries):
        try:
            r = requests.get(ENTSOE_URL, params=params, timeout=120)
        except (requests.ConnectionError, requests.Timeout) as e:
            print(f"  network error ({type(e).__name__}), retrying", file=sys.stderr)
            time.sleep(10 * (attempt + 1))
            continue
        if r.status_code == 401:
            raise SystemExit("ENTSO-E refused the token (401). Check ENTSOE_TOKEN.")
        if r.status_code in (429, 503) or r.status_code >= 500:
            time.sleep(5 * (attempt + 1))
            continue
        root = _strip_ns(ET.fromstring(r.content))
        if root.tag == "Acknowledgement_MarketDocument":
            reason = root.findtext(".//Reason/text") or ""
            if "No matching data" in reason or r.status_code == 200:
                return None
            raise RuntimeError(f"ENTSO-E error: {reason}")
        r.raise_for_status()
        return root
    raise RuntimeError(f"ENTSO-E kept failing for {params.get('documentType')}")


def parse_timeseries(root: ET.Element, value_tag: str, skip_consumption: bool = False) -> list[pd.Series]:
    """Turn every <TimeSeries><Period> into a pandas Series (one per resolution).

    ENTSO-E may omit repeated values (curve type A03): a missing position means
    "same as the previous one", so gaps between positions are forward-filled.
    """
    series = []
    for ts in root.iter("TimeSeries"):
        # A75 can carry generation (inBiddingZone) and consumption (outBiddingZone,
        # e.g. pumping) series; keep generation only.
        if skip_consumption and ts.find("outBiddingZone_Domain.mRID") is not None:
            continue
        curve = ts.findtext("curveType", "A01")
        for period in ts.iter("Period"):
            start = pd.Timestamp(period.findtext("timeInterval/start"))
            end = pd.Timestamp(period.findtext("timeInterval/end"))
            res = pd.Timedelta(RESOLUTIONS[period.findtext("resolution")])
            pts = {int(p.findtext("position")): float(p.findtext(value_tag)) for p in period.iter("Point")}
            n = int((end - start) / res)
            s = pd.Series(pts, dtype=float).reindex(range(1, n + 1))
            if curve == "A03":
                s = s.ffill()
            s.index = start + (s.index - 1) * res
            s.attrs["res"] = res
            series.append(s.dropna())
    return series


def entsoe_target(target: str, zone: dict, t0, t1, token: str, freq: str) -> dict[str, pd.Series]:
    eic = zone["eic"]
    jobs = {
        "price": [("price", {"documentType": "A44", "in_Domain": eic, "out_Domain": eic}, "price.amount", False)],
        "load": [("load", {"documentType": "A65", "processType": "A16", "outBiddingZone_Domain": eic}, "quantity", False)],
        "wind": [(name, {"documentType": "A75", "processType": "A16", "in_Domain": eic, "psrType": PSR[name]}, "quantity", True)
                 for name in ("wind_onshore", "wind_offshore")],
        "solar": [("solar", {"documentType": "A75", "processType": "A16", "in_Domain": eic, "psrType": PSR["solar"]}, "quantity", True)],
    }[target]
    out = {}
    for name, params, tag, skip_cons in jobs:
        parts = []
        for a, b in month_chunks(t0, t1):
            p = params | {"periodStart": a.strftime("%Y%m%d%H%M"), "periodEnd": b.strftime("%Y%m%d%H%M")}
            root = entsoe_get(p, token)
            if root is not None:
                parts += parse_timeseries(root, tag, skip_cons)
            print(f"  {name:14s} {a:%Y-%m}  {'ok' if root is not None else 'no data'}", file=sys.stderr)
        if parts:
            out[name] = to_grid(parts, freq, t0, t1)
    return out


# --------------------------------------------------------------------------- #
# Energy-Charts
# --------------------------------------------------------------------------- #
def ec_get(path: str, params: dict, retries: int = 6) -> dict | None:
    """One Energy-Charts call. The API rate-limits hard, so wait and retry on 429."""
    for attempt in range(retries):
        time.sleep(1.5)  # be polite: at most ~40 calls a minute
        try:
            r = requests.get(f"{EC_URL}/{path}", params=params, timeout=120)
        except (requests.ConnectionError, requests.Timeout) as e:
            print(f"  network error ({type(e).__name__}), retrying in {10 * (attempt + 1)} s", file=sys.stderr)
            time.sleep(10 * (attempt + 1))
            continue
        if r.status_code == 404:
            return None
        if r.status_code == 429:
            wait = int(r.headers.get("Retry-After", 0)) or 15 * (attempt + 1)
            print(f"  rate limited by Energy-Charts, waiting {wait} s", file=sys.stderr)
            time.sleep(wait)
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError("Energy-Charts kept rate-limiting; try again later or download less at once")


def _ec_series(unix_seconds, values) -> pd.Series:
    idx = pd.to_datetime(unix_seconds, unit="s", utc=True)
    s = pd.Series(values, index=idx, dtype=float)
    s.attrs["res"] = (idx[1] - idx[0]) if len(idx) > 1 else pd.Timedelta("1h")
    return s


EC_POWER_NAMES = {"load": ["Load"], "wind": ["Wind onshore", "Wind offshore"], "solar": ["Solar"]}
EC_COLUMNS = {"Load": "load", "Wind onshore": "wind_onshore", "Wind offshore": "wind_offshore", "Solar": "solar"}


def energycharts_targets(targets: list[str], zone: dict, t0, t1, freq: str) -> dict[str, pd.Series]:
    """Prices from /price; load, wind and solar from a single /public_power call per month."""
    out: dict[str, pd.Series] = {}
    chunks = month_chunks(t0, t1)

    if "price" in targets:
        parts = []
        for a, b in chunks:
            rng = {"start": a.isoformat(), "end": (b - pd.Timedelta(minutes=1)).isoformat()}
            j = ec_get("price", {"bzn": zone["ec_bzn"]} | rng)
            if j and j.get("price"):
                parts.append(_ec_series(j["unix_seconds"], j["price"]))
            print(f"  price          {a:%Y-%m}  {'ok' if j else 'no data'}", file=sys.stderr)
        if parts:
            out["price"] = to_grid(parts, freq, t0, t1)

    power = [t for t in targets if t in EC_POWER_NAMES]
    if power and not zone["ec_country"]:
        print(f"  Energy-Charts has no {', '.join(power)} for {zone['name']}; use --source entsoe", file=sys.stderr)
        return out
    if power:
        wanted = {n for t in power for n in EC_POWER_NAMES[t]}
        parts: dict[str, list[pd.Series]] = {n: [] for n in wanted}
        for a, b in chunks:
            rng = {"start": a.isoformat(), "end": (b - pd.Timedelta(minutes=1)).isoformat()}
            j = ec_get("public_power", {"country": zone["ec_country"]} | rng)
            for pt in (j or {}).get("production_types", []):
                if pt["name"] in parts:
                    parts[pt["name"]].append(_ec_series(j["unix_seconds"], pt["data"]))
            print(f"  {'+'.join(power):14s} {a:%Y-%m}  {'ok' if j else 'no data'}", file=sys.stderr)
        out |= {EC_COLUMNS[n]: to_grid(p, freq, t0, t1) for n, p in parts.items() if p}
    return out


# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zone", required=True, help="BE, NL, FR, DE_LU, DK1, DK2, CH, AT")
    ap.add_argument("--start", required=True, help="first local day, YYYY-MM-DD")
    ap.add_argument("--end", required=True, help="last local day (inclusive), YYYY-MM-DD")
    ap.add_argument("--targets", default=",".join(TARGETS), help="comma list of price,load,wind,solar")
    ap.add_argument("--source", choices=["entsoe", "energycharts"], default="entsoe")
    ap.add_argument("--token", default=os.environ.get("ENTSOE_TOKEN"), help="ENTSO-E token (default: $ENTSOE_TOKEN)")
    ap.add_argument("--freq", default="15min", help="output grid, e.g. 15min or 1h (default 15min)")
    ap.add_argument("--out", help="output CSV (default data/targets_<ZONE>_<start>_<end>.csv)")
    args = ap.parse_args(argv)

    zone = get_zone(args.zone)
    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    bad = set(targets) - set(TARGETS)
    if bad:
        ap.error(f"unknown targets {bad}")
    if args.source == "entsoe" and not args.token:
        ap.error("ENTSO-E needs a token: set ENTSOE_TOKEN or pass --token (or use --source energycharts)")

    t0, t1 = utc_range(args.start, args.end, zone["timezone"])
    print(f"{zone['name']}: {t0} -> {t1} (UTC) from {args.source}", file=sys.stderr)
    cols: dict[str, pd.Series] = {}
    if args.source == "entsoe":
        for target in targets:
            cols |= entsoe_target(target, zone, t0, t1, args.token, args.freq)
    else:
        cols = energycharts_targets(targets, zone, t0, t1, args.freq)
    parts = [cols[c] for c in ("wind_onshore", "wind_offshore") if c in cols]
    if parts:
        # total wind; a zone without offshore wind simply has no offshore column
        cols["wind"] = pd.concat(parts, axis=1).sum(axis=1, min_count=len(parts))

    if not cols:
        raise SystemExit("Nothing downloaded.")
    df = pd.DataFrame(cols)
    df.index.name = "time_utc"
    order = [c for c in ("price", "load", "wind_onshore", "wind_offshore", "wind", "solar") if c in df]
    df = df[order]

    out = Path(args.out) if args.out else HERE / "data" / f"targets_{zone['name']}_{args.start}_{args.end}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, float_format="%.3f")
    print(f"\nSaved {len(df)} rows x {df.shape[1]} columns to {out}", file=sys.stderr)
    print("Missing values per column:", file=sys.stderr)
    print(df.isna().sum().to_string(), file=sys.stderr)


if __name__ == "__main__":
    main()
