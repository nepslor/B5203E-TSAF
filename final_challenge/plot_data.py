"""Interactive HTML report of the downloaded targets and weather forecasts.

Makes one self-contained page with:
  1. the targets over time (zoom, pan, range slider; local time of the zone),
  2. the weather forecasts over time, one line per weather model,
  3. each target against its main weather driver (wind ~ wind speed at 100 m,
     solar ~ irradiance, load ~ temperature, price ~ wind generation),
  4. day x time-of-day heatmaps, to see daily and seasonal patterns and gaps.

Examples
--------
    python plot_data.py --targets data/targets_BE_2025-01-01_2025-12-31.csv \
                        --weather data/weather_BE_2025-01-01_2025-12-31.csv --zone BE
    python plot_data.py --targets data/targets_BE_2025-01-01_2025-12-31.csv --zone BE --offline
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from zones import get_zone

UNITS = {"price": "EUR/MWh", "load": "MW", "wind": "MW", "wind_onshore": "MW", "wind_offshore": "MW", "solar": "MW"}
UNITS_WX = {"temperature_2m": "°C", "cloud_cover": "%", "shortwave_radiation": "W/m²",
            "direct_normal_irradiance": "W/m²", "diffuse_radiation": "W/m²",
            "wind_speed_10m": "m/s", "wind_speed_100m": "m/s", "wind_direction_100m": "°"}
# target -> (weather variable, label) used in the scatter plots
DRIVERS = {"wind": "wind_speed_100m", "solar": "shortwave_radiation", "load": "temperature_2m"}
COLORS = ["#2a6fdb", "#e4572e", "#29a36a", "#8f5bd6", "#d4a017", "#17a2b8"]


def load_csv(path: str, tz: str) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    return df.tz_convert(tz)


def for_display(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Thin long series so the page stays small and fast.

    Up to 3 weeks: native resolution; up to 4 months: hourly means; longer:
    daily means. Use --from/--to to see a shorter window in full detail.
    """
    span = df.index[-1] - df.index[0]
    step = df.index.to_series().diff().median()
    if span <= pd.Timedelta(days=21):
        out, label = df, ""
    elif span <= pd.Timedelta(days=120):
        out, label = (df.resample("1h").mean(), "hourly means") if step < pd.Timedelta("1h") else (df, "")
    else:
        out, label = df.resample("1D").mean(), "daily means: use --from/--to for full detail"
    return out.round(2), label


def weather_mean(wx: pd.DataFrame, variable: str) -> pd.Series | None:
    """Average of one variable over every point and weather model."""
    cols = [c for c in wx.columns if c.split(".")[-1] == variable]
    return wx[cols].mean(axis=1) if cols else None


def fig_targets(df: pd.DataFrame, title: str) -> go.Figure:
    cols = list(df.columns)
    fig = make_subplots(rows=len(cols), cols=1, shared_xaxes=True, vertical_spacing=0.03,
                        subplot_titles=[f"{c} [{UNITS.get(c, '')}]" for c in cols])
    for i, c in enumerate(cols, 1):
        fig.add_trace(go.Scattergl(x=df.index, y=df[c], name=c, mode="lines",
                                   line=dict(width=1, color=COLORS[(i - 1) % len(COLORS)])), row=i, col=1)
    fig.update_layout(height=230 * len(cols) + 140, title=dict(text=title, y=0.995, yanchor="top"),
                      showlegend=False, hovermode="x unified", margin=dict(l=60, r=20, t=110, b=40))
    fig.update_xaxes(rangeslider=dict(visible=True, thickness=0.04), row=len(cols), col=1)
    fig.update_xaxes(rangeselector=dict(y=1.0, yanchor="bottom", x=1, xanchor="right", buttons=[
        dict(count=2, label="2d", step="day", stepmode="backward"),
        dict(count=7, label="1w", step="day", stepmode="backward"),
        dict(count=1, label="1m", step="month", stepmode="backward"),
        dict(count=6, label="6m", step="month", stepmode="backward"),
        dict(step="all", label="all")]), row=1, col=1)
    return fig


def fig_weather(wx: pd.DataFrame, title: str) -> go.Figure:
    variables = sorted({c.split(".")[-1] for c in wx.columns}, key=lambda v: list(UNITS_WX).index(v) if v in UNITS_WX else 99)
    points = sorted({c.split(".")[0] for c in wx.columns})
    models = sorted({c.split(".")[1] for c in wx.columns})
    fig = make_subplots(rows=len(variables), cols=1, shared_xaxes=True, vertical_spacing=0.025,
                        subplot_titles=[f"{v} [{UNITS_WX.get(v, '')}]" for v in variables])
    for i, v in enumerate(variables, 1):
        for j, m in enumerate(models):
            for k, p in enumerate(points):
                col = f"{p}.{m}.{v}"
                if col not in wx:
                    continue
                fig.add_trace(go.Scattergl(
                    x=wx.index, y=wx[col], mode="lines", name=f"{m}" + (f" @ {p}" if len(points) > 1 else ""),
                    legendgroup=f"{m}{p}", showlegend=(i == 1),
                    line=dict(width=1, color=COLORS[j % len(COLORS)], dash=["solid", "dot", "dash"][k % 3])),
                    row=i, col=1)
    fig.update_layout(height=200 * len(variables) + 120, title=title, hovermode="x unified",
                      legend=dict(orientation="h", y=1.02, yanchor="bottom"), margin=dict(l=60, r=20, t=100, b=40))
    return fig


def fig_drivers(df: pd.DataFrame, wx: pd.DataFrame | None, title: str) -> go.Figure | None:
    pairs = []
    hourly = df.resample("1h").mean()
    for target, var in DRIVERS.items():
        if target in hourly and wx is not None:
            x = weather_mean(wx, var)
            if x is not None:
                pairs.append((target, x.resample("1h").mean(), f"{var} [{UNITS_WX.get(var, '')}]"))
    if "price" in hourly and "wind" in hourly:
        pairs.append(("price", hourly["wind"], "wind generation [MW]"))
    if not pairs:
        return None
    ncols = min(2, len(pairs))
    nrows = int(np.ceil(len(pairs) / ncols))
    fig = make_subplots(rows=nrows, cols=ncols, horizontal_spacing=0.1, vertical_spacing=0.16,
                        subplot_titles=[f"{t} vs {x.split(' [')[0]}" for t, _, x in pairs])
    for i, (target, x, xlabel) in enumerate(pairs):
        r, c = i // ncols + 1, i % ncols + 1
        both = pd.concat([x.rename("x"), hourly[target].rename("y")], axis=1).dropna().round(2)
        if len(both) > 15000:  # a random sample shows the shape just as well
            both = both.sample(15000, random_state=0).sort_index()
        fig.add_trace(go.Scattergl(
            x=both["x"], y=both["y"], mode="markers", name=target,
            marker=dict(size=3, opacity=0.4, color=both.index.month, colorscale="Twilight", cmin=1, cmax=12,
                        showscale=(i == 0), colorbar=dict(title="month", len=0.5, y=1, yanchor="top")),
            text=both.index.strftime("%Y-%m-%d %H:%M"), hovertemplate="%{text}<br>x=%{x:.1f}<br>y=%{y:.1f}"),
            row=r, col=c)
        fig.update_xaxes(title_text=xlabel, row=r, col=c)
        fig.update_yaxes(title_text=f"{target} [{UNITS.get(target, '')}]", row=r, col=c)
    fig.update_layout(height=380 * nrows + 100, showlegend=False, margin=dict(l=70, r=20, t=100, b=60),
                      title=title + "<br><sup>hourly means; weather = mean over all points and weather models; "
                                    "colour = month</sup>")
    return fig


def fig_heatmaps(df: pd.DataFrame, title: str) -> go.Figure:
    cols = [c for c in ("price", "load", "wind", "solar") if c in df] or list(df.columns)
    fig = make_subplots(rows=1, cols=len(cols), horizontal_spacing=0.05, subplot_titles=cols)
    for i, c in enumerate(cols, 1):
        s = df[c]
        table = (s.to_frame("v").assign(day=s.index.date, tod=s.index.strftime("%H:%M"))
                 .pivot_table(index="day", columns="tod", values="v", aggfunc="mean"))
        fig.add_trace(go.Heatmap(z=table.values.round(1), x=table.columns, y=[str(d) for d in table.index],
                                 colorscale="Viridis", showscale=False,
                                 hovertemplate=f"{c}<br>%{{y}} %{{x}}<br>%{{z:.1f}}<extra></extra>"), row=1, col=i)
        fig.update_xaxes(title_text="time of day (local)", nticks=6, row=1, col=i)
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(height=max(450, min(1600, 3 * df.index.normalize().nunique())), title=title,
                      margin=dict(l=90, r=20, t=80, b=60))
    return fig


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--targets", required=True, help="CSV from download_targets.py")
    ap.add_argument("--weather", help="CSV from download_weather.py (optional)")
    ap.add_argument("--zone", default="BE", help="zone, for the local time zone of the plots (default BE)")
    ap.add_argument("--from", dest="date_from", help="plot only from this local day, YYYY-MM-DD")
    ap.add_argument("--to", dest="date_to", help="plot only up to this local day (inclusive), YYYY-MM-DD")
    ap.add_argument("--offline", action="store_true", help="embed plotly.js (~3.5 MB) so the page works without internet")
    ap.add_argument("--out", help="output HTML (default plots/<targets file name>.html)")
    args = ap.parse_args(argv)

    zone = get_zone(args.zone)
    tz = zone["timezone"]
    df = load_csv(args.targets, tz)
    wx = load_csv(args.weather, tz) if args.weather else None
    if args.date_from or args.date_to:
        lo = args.date_from or str(df.index[0].date())
        hi = (pd.Timestamp(args.date_to) + pd.Timedelta(days=1) - pd.Timedelta("1ns")).isoformat() if args.date_to else None
        df = df.loc[lo:hi]
        wx = wx.loc[lo:hi] if wx is not None else None
        if df.empty:
            raise SystemExit("No target data in the requested --from/--to window.")

    ts, label = for_display(df)
    figs = [fig_targets(ts, f"{zone['name']} targets, local time ({tz})" + (f", {label}" if label else ""))]
    if wx is not None:
        wts, wlabel = for_display(wx)
        figs.append(fig_weather(wts, f"Weather forecasts ({Path(args.weather).name})" + (f", {wlabel}" if wlabel else "")))
    drivers = fig_drivers(df, wx, "Targets against their weather drivers")
    if drivers is not None:
        figs.append(drivers)
    figs.append(fig_heatmaps(df, "Day x time of day (gaps show as blank)"))

    missing = df.isna().mean().mul(100).round(2)
    summary = df.describe().T.round(1).assign(**{"missing %": missing}).to_html(classes="tbl")

    js = True if args.offline else "cdn"
    body = "\n".join(f.to_html(full_html=False, include_plotlyjs=(js if i == 0 else False),
                               config={"displaylogo": False, "responsive": True})
                     for i, f in enumerate(figs))
    page = f"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{zone['name']} data report</title>
<style>body{{font-family:system-ui,sans-serif;margin:16px;max-width:1400px}}
.tbl{{border-collapse:collapse;font-size:13px}}.tbl td,.tbl th{{border:1px solid #ccc;padding:3px 8px;text-align:right}}</style>
</head><body>
<h1>{zone['name']}: downloaded data</h1>
<p>Targets: <code>{Path(args.targets).name}</code>, {df.index[0]:%Y-%m-%d} to {df.index[-1]:%Y-%m-%d}
{'<br>Weather: <code>' + Path(args.weather).name + '</code>' if args.weather else ''}</p>
<h2>Summary</h2>{summary}
{body}
</body></html>"""

    out = Path(args.out) if args.out else Path(__file__).resolve().parent / "plots" / (Path(args.targets).stem + ".html")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
