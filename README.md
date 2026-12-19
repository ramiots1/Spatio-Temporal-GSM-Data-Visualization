# Spatio-Temporal GSM Dashboard

**Report:** [REPORT_short.md](REPORT_short.md) · [PDF](REPORT.pdf) (short report, 14 pages plus cover and contents) ·
full technical report: [REPORT.md](REPORT.md)

Interactive Plotly Dash dashboard exposing sampling bias, temporal patterns and GSM dead zones from
event-triggered fleet telemetry.

## Setup
Python 3.11:
```
python -m venv .venv && .venv\Scripts\activate      # Windows (use source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt
```

## Getting the data
_TODO: download from the Kaggle Data tab and extract into `data/raw/` so files sit at
`data/raw/Rapports Signal GSM/<Month> <year>/Detailed Event Report DD-MM.csv`._

## Running the pipeline
Run from the repository root, in this order (about 42 minutes in total on the development machine, of which 12 for the ML steps; 8 GB RAM is enough):
```
python -m src.ingest       # inventory + parse all CSVs   -> raw_combined.parquet, coverage_calendar.parquet  (~5 min)
python -m src.preprocess   # clean, flag, H3 index        -> events.parquet, hotspots.parquet               (~19 min)
python -m src.aggregate    # dashboard tables             -> hourly, cells_r5..r9, daily, cell_daily_r7, segments, timeline_hourly, cell_hour_r7, anomalies (~35 s)
python -m src.time_stats   # partial days + event-duration stats per day / hour -> day_quality, duration_daily, duration_hourly (~8 s)
python -m src.ml_surges    # ML: weekday-aware outage surge days -> surges.parquet (~3 s)
python -m src.ml_anomaly   # ML: IsolationForest anomaly score of every event -> event_scores, anomaly_points, docs/anomaly_top20.md (~7 min)
python -m src.ml_explain   # ML: top-3 reasons of every top-1% anomaly score -> anomaly_explain (~1 min)
python -m src.ml_forecast  # ML: LightGBM next-day hotspot forecast per r6 cell + 7 days ahead, with its feature contributions -> forecast, forecast_metrics, forecast_contrib (~5 min)
python -m pytest           # unit tests
```
Or all steps in order: `python run_all.py` (`python run_all.py --from ml_surges` reruns only the ML steps).
`python -m src.eda` is optional: it regenerates `docs/eda_output.txt` and `docs/figures/`.

## Running the dashboard
```
python -m dashboard.app    # then open http://127.0.0.1:8050
```
It reads only the precomputed files in `data/processed/` (`cells_*`, `daily`, `timeline_hourly`, `cell_hour_r7`, `cell_daily_r7`, `anomalies`,
`segments`, `hotspots`, `day_quality`, `duration_*`, and the ML outputs) and is ready in about 5 s. The layout fits one 1366 x 768 screen (the demo projector).
Only the hexagon inspector also queries `data/processed/events.parquet` (DuckDB) when you click a hexagon.
The basemap (Carto, OpenStreetMap data) needs no API key but needs an internet connection. Place names are offline (`dashboard/geo.py`).

**Map.** Colour = one metric (sidebar "Metric"): total outage time (default), events, mean outage duration or events per active day,
7 inferno classes on a log scale clipped at the 99th percentile. Outlined hexagons are sparse (uncertain, not low); no hexagon = unknown.
"Advanced" holds the manual resolution (r5-r9; Auto keeps hexagons 14-37 px wide) and a bivariate events x duration view.
White dots are depots / stuck GPS (excluded), white rings are anomaly points. "Why are some areas empty?" in the header explains the gaps.

**Linked views.** Brush the timeline docked under the map (or the detail chart below, hourly under 3 days), pick days on the calendar,
or box-select weekday x hour cells: the map, KPIs, dead-zone list and the other charts follow. "Compare periods" colours each hexagon
by the change of its *share* of the period's events (teal = share fell, red-orange = rose), and aligns period B to A by weekday, so
fleet-activity and weekday-mix differences do not drive the picture.

**Time views (below the fold), built against exposure bias** (raw counts mostly follow how many vehicles drove): events per day with a
7-day mean that skips missing and partial days, and mean minutes per event with its p25-p75 band; stationary vs mobile as one period bar
plus weekly (or hour-of-day) share lines; a calendar of each day vs a typical day of the same weekday (diverging, centred at x1); weekday x
hour as each weekday's hourly shares (or mean minutes per event); and "Top dead zones over time", a horizon chart of each top cell's daily
events against its own median (click a row to show the cell). *Partial days* (a file with < 20% of a typical day's rows: holidays and the
December 2023 hole) are lightly hatched and left out of every baseline and comparison. Details: REPORT.md sections 3.4-3.12.

**Dead zones, layers, filters, inspector.** "Top dead zones" lists the 10 high-confidence r7 cells with the most outage time in the current
selection, named by nearest town, with a weekly sparkline; click one to fly there. The sidebar toggles hexagons / long mobile segments
(lines) / anomaly points and filters by segment class, duration class, anomalous events and sparse cells. Click a hexagon (or a white
depot dot) to open the inspector drawer: duration histogram, class breakdown, confidence, anomaly flags, a paginated event table and,
for a depot / stuck-GPS coordinate, an explanation. Below the fold: detail timeline, stationary vs mobile events, calendar, weekday x hour,
top dead zones over time.

![overview](docs/figures/dashboard_overview.png)
![layers](docs/figures/dashboard_layers.png)
![inspector](docs/figures/dashboard_inspector.png)
![depot](docs/figures/dashboard_depot.png)
![linked views](docs/figures/dashboard_linked.png)
![detail charts below the fold](docs/figures/dashboard_linked_below.png)
![period comparison](docs/figures/dashboard_compare.png)
![detail timeline](docs/figures/dashboard_time_detail.png)
![calendar vs typical day and weekday x hour shares](docs/figures/dashboard_time_calendar_heat.png)
![stationary vs mobile](docs/figures/dashboard_time_classes.png)
![top dead zones over time](docs/figures/dashboard_time_horizon.png)
![outage surges on the timeline (model estimate)](docs/figures/dashboard_surges.png)
![model anomaly scores](docs/figures/dashboard_anomaly_scores.png)
![anomaly score in the inspector](docs/figures/dashboard_anomaly_inspector.png)
![predicted hotspots (model estimate)](docs/figures/dashboard_forecast.png)
![forecast in the inspector](docs/figures/dashboard_forecast_inspector.png)

The inspector's forecast block ends with **"Why this forecast"**: the three largest LightGBM contributions (TreeSHAP) behind the
cell's prediction, a model explanation of the model estimate, not a cause of the drops.

**Report build.** `python docs/report/build_short.py` converts `REPORT_short.md` into `docs/report/report.tex`; compile it with
`tectonic docs/report/report.tex` or `pdflatex` (twice), or on Overleaf (standard packages only, figures from `docs/figures/`),
then move the resulting `docs/report/report.pdf` to `REPORT.pdf` at the repository root.

## Repository layout
`src/` · `notebooks/` · `dashboard/` · `docs/` · `data/` (gitignored) · `REPORT.md`
