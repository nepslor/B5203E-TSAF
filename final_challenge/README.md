# Final challenge: data download

Scripts to download the data for a day-ahead electricity forecasting task in the
style of [EnergyBench](https://energybench.foretec.co): every day at **11:30** on
day D−1, forecast every quarter-hour (00:00–24:00 local time) of day D for

| target | unit | what it is |
|---|---|---|
| `price` | EUR/MWh | day-ahead market price |
| `load`  | MW | total electricity consumption |
| `wind`  | MW | wind generation, onshore + offshore |
| `solar` | MW | solar generation |

in a bidding zone: `BE`, `NL`, `FR`, `DE_LU`, `DK1`, `DK2` (the EnergyBench zones), plus `CH` and `AT`.

| script | does |
|---|---|
| `download_targets.py` | the four targets for one zone (ENTSO-E, or Energy-Charts without a key) |
| `download_weather.py` | archived weather **forecasts** for one or more locations (Open-Meteo, no key) |
| `plot_data.py` | one interactive HTML page with both |
| `zones.py` | zone codes, time zones and a default weather location per zone |

Requirements: `pandas`, `requests`, `plotly`, already in the course environment
(`uv sync` at the repository root) and in Google Colab.

## Quick start

```bash
cd final_challenge
export ENTSOE_TOKEN=...        # see "ENTSO-E token" below
python download_targets.py --zone BE --start 2024-03-01 --end 2026-11-29
python download_weather.py --zone BE --start 2024-03-01 --end 2026-11-29
python plot_data.py --zone BE \
    --targets data/targets_BE_2024-03-01_2026-11-29.csv \
    --weather data/weather_BE_2024-03-01_2026-11-29.csv
```

Files land in `data/` (CSV) and `plots/` (HTML); both folders are git-ignored.
Every script has `--help`.

## Targets: `download_targets.py`

```bash
python download_targets.py --zone DK1 --start 2025-01-01 --end 2025-12-31 --targets price,wind
python download_targets.py --zone NL --start 2026-10-01 --end 2026-11-29 --source energycharts
```

* `--start` / `--end` are **local** calendar days, both included.
* Output: a CSV with a **UTC** timestamp index on a 15-minute grid (`--freq 1h` for
  hourly) and columns `price, load, wind_onshore, wind_offshore, wind, solar`.
  Hourly source data is repeated over its four quarter-hours.
* Missing quarter-hours stay empty. The script prints how many there are per
  column: look at them before modelling.

### Sources

* **ENTSO-E Transparency Platform** (`--source entsoe`, default): the data EnergyBench
  scores against. Day-ahead prices (A44), actual total load (A65), actual generation
  per type (A75: wind onshore B19, offshore B18, solar B16).
* **Energy-Charts** by Fraunhofer ISE (`--source energycharts`, CC BY 4.0, no key):
  good for a quick start, with limits:
  * prices for every zone, identical to ENTSO-E;
  * load, wind and solar per *country*: none for DK1/DK2, `DE` is Germany without
    Luxembourg, and some countries (e.g. BE) are **hourly only**, so they differ from the
    15-minute values the benchmark scores (for BE solar, by up to a few hundred MW
    in single quarter-hours).

  Energy-Charts rate-limits hard: the script waits and retries, so long downloads are slow.

### ENTSO-E token (free)

From [ENTSO-E's guide](https://transparencyplatform.zendesk.com/hc/en-us/articles/12845911031188-How-to-get-security-token):

1. On <https://transparency.entsoe.eu> click "Sign In", then "Register", and
   confirm your account through the link sent by email.
2. Email `transparency@entsoe.eu` with **"RESTful API access"** in the subject line
   and your registered email address in the body. Access is granted within 3 working days.
3. After the confirmation email, log in, open "My Account" and generate a security token.
4. `export ENTSOE_TOKEN=<token>` (or pass `--token`). **Never commit it.**

Ask for the token early: you can work with Energy-Charts data while you wait.

## Weather forecasts: `download_weather.py`

```bash
# the zone's default point (zones.py)
python download_weather.py --zone BE --start 2024-03-01 --end 2026-11-29
# your own points: repeat --point name:lat:lon
python download_weather.py --point northsea:51.6:2.9 --point brussels:50.85:4.35 \
    --start 2025-01-01 --end 2025-12-31 --name BE_custom
```

* Columns are named `<point>.<model>.<variable>`, e.g. `brussels.icon_eu.wind_speed_100m`.
  Default weather models: `icon_eu` (DWD), `gfs_seamless` (NOAA), `ecmwf_ifs025` (ECMWF).
  Default variables: temperature, cloud cover, irradiance (global, direct, diffuse) and
  wind speed at 10 m and 100 m. Change them with `--models` and `--variables`.
* Hourly values, UTC; `--freq 15min` interpolates to quarter-hours.
* Archive starts around January–March 2024, depending on the model.
* Open-Meteo is free for non-commercial use under 10,000 API calls a day. The
  script asks for one year per call and all points in the same call.

### Use forecasts, and the right ones

At 11:30 on D−1 you only have a weather **forecast** for day D. Train on the
same kind of input you will have at forecast time:

* **Observed weather or reanalysis** (e.g. ERA5, Open-Meteo "Historical Weather"):
  more accurate than any forecast, so a model trained on it looks better in
  backtests than it will be in practice. Fine for exploration, not for the pipeline.
* **Open-Meteo "Historical Forecast API"**: stitches together the first hours of
  successive runs, i.e. lead times of a few hours. You never have those at 11:30 the day before.
* **This script** uses the "Previous Model Runs API": `X_previous_dayN` is the
  value of X forecast N×24 h before its valid time.
  * `--lead-day 2` (default) was always issued before 11:30 on D−1, for every hour of D: **safe**.
  * `--lead-day 1` was issued after the cut-off for most hours of D: **leaks information**.
    The script refuses it unless you add `--allow-leak` (e.g. to measure how much the leak flatters a model).

A single point is a rough proxy for a whole zone. Wind and solar depend on
where the turbines and panels are, load on where people live. Several
`--point`s (e.g. offshore wind areas, sunny regions, big cities) usually help.

## Plots: `plot_data.py`

```bash
python plot_data.py --zone BE --targets data/targets_BE_....csv --weather data/weather_BE_....csv
python plot_data.py --zone BE --targets data/targets_BE_....csv --offline   # works without internet
python plot_data.py --zone BE --targets data/targets_BE_....csv --from 2026-10-16 --to 2026-11-29  # one window in full detail
```

To keep the page small, long periods are thinned in the time plots: up to 3 weeks
at full resolution, up to 4 months as hourly means, longer as daily means (the
plot title says which). Use `--from` / `--to` to see a window in full detail.
The heatmaps always use every value.

One HTML page (open it in a browser) with:

1. a summary table: statistics and % missing per series;
2. the targets over time in local time, with zoom buttons (2 days to all) and a range slider;
3. the weather forecasts over time, one colour per weather model (click the legend to hide one);
4. each target against its main driver: wind vs wind speed at 100 m, solar vs
   irradiance, load vs temperature, price vs wind generation (colour = month);
5. day × time-of-day heatmaps, which show daily and seasonal patterns, clock changes and gaps.

Without `--offline`, the page loads plotly.js from a CDN, so it needs internet to display.

## Time-zone checklist

* All CSVs are in **UTC**; the plots convert to the zone's local time.
* The delivery day D runs from 00:00 to 24:00 **local** time, i.e. 23:00–23:00 UTC in
  winter and 22:00–22:00 UTC in summer.
* Clock-change days have 92 or 100 quarter-hours, not 96.
* At 11:30 on D−1 you know prices up to the end of D−1, and load, wind and
  solar up to about 10:30 on D−1 (one hour of publication delay).
