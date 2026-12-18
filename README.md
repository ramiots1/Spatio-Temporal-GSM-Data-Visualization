# HAICK 2026 — Spatio-Temporal GSM Dashboard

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
Run from the repository root, in this order (about 25 minutes in total, 8 GB RAM is enough):
```
python -m src.ingest       # inventory + parse all CSVs   -> raw_combined.parquet, coverage_calendar.parquet  (~5 min)
python -m src.preprocess   # clean, flag, H3 index        -> events.parquet, hotspots.parquet               (~19 min)
python -m src.aggregate    # dashboard tables             -> hourly, cells_r5/r7/r9, daily, cell_daily_r7, segments, timeline_hourly, cell_hour_r7, anomalies (~35 s)
python -m pytest           # unit tests
```
`python -m src.eda` is optional: it regenerates `docs/eda_output.txt` and `docs/figures/`.

## Running the dashboard
```
python -m dashboard.app    # then open http://127.0.0.1:8050
```
It reads only the precomputed files in `data/processed/` (`cells_*`, `daily`, `timeline_hourly`, `cell_hour_r7`, `anomalies`, `segments`, `hotspots`) and is ready in about 5 s.
Only the hexagon inspector also queries `data/processed/events.parquet` (DuckDB) when you click a hexagon.
The basemap (Carto, OpenStreetMap data) needs no API key but needs an internet connection.

**Linked views.** Brush the timeline (full-history strip or the detail chart, hourly below 3 days), pick days on the calendar,
or box-select weekday x hour cells: the map, KPIs and the other charts follow. "Compare two periods" colours each hexagon
by the change of its *share* of the period's events (B vs A), so fleet-activity differences do not drive the picture.

**Layers, filters, inspector.** Toggle hexagons / long mobile segments (lines) / anomaly points, filter by segment class and duration
class, hide anomalous events or sparse cells. Click a hexagon (or a black depot dot) to open the inspector: duration histogram,
class breakdown, confidence, anomaly flags, a paginated event table and, for a depot / stuck-GPS coordinate, an explanation.
A chart under the timeline shows stationary vs mobile events over time (shares or counts).

![overview](docs/figures/dashboard_overview.png)
![layers](docs/figures/dashboard_layers.png)
![inspector](docs/figures/dashboard_inspector.png)
![depot](docs/figures/dashboard_depot.png)
![linked views](docs/figures/dashboard_linked.png)
![period comparison](docs/figures/dashboard_compare.png)

## Repository layout
`src/` · `notebooks/` · `dashboard/` · `docs/` · `data/` (gitignored) · `REPORT.md`
