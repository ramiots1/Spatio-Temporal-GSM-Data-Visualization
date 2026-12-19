# GSM Dead-Zone Explorer

**HAICK 2026 · Spatio-Temporal GSM Data Visualization · challenge proposed by ATS**

### Team Quantix

December 2026

Repository: https://github.com/ramiots1/Spatio-Temporal-GSM-Data-Visualization

PDF version: [REPORT.pdf](REPORT.pdf)

## 1. Brainstorming and exploration

### 1.1 The problem

A fleet of vehicles in Algeria logs an event each time its GSM signal drops below 30%, with the start and end time, the start and end position and the duration. There is no vehicle identifier, and nothing is logged while the signal is good. Two consequences drive every design choice of this dashboard. First, **an empty area is not a healthy area**: it means either good coverage or that no vehicle passed, and the data cannot tell which. Second, **raw counts measure exposure**: the number of events in a place or on a day is roughly (vehicles driving there) × (chance of a drop), and the first factor dominates. A Friday has about an eighth of a Sunday's events because fewer vehicles drive, not because the network improves. Our dashboard shows where and when this fleet loses signal, separates short drops on the move from long drops where vehicles stand still, says where the evidence is thin, and divides out exposure wherever two places or two periods are compared.

### 1.2 Initial observations

We first profiled every file before writing any view (`python -m src.eda`, log in `docs/eda_output.txt`; `REPORT.md` section 1).

All figures come from the pipeline output (full details in `REPORT.md`, sections 1 and 2).

| Item | Value |
| :- | :- |
| Period | 1 March 2023 to 30 March 2024 (396 calendar days) |
| Daily files | 334 days with a file; 62 without (all of October and November 2023, and 15 December 2023) |
| Partial days | 14 days with a file but less than 20% of a typical day of their weekday (7 public holidays, 7 days of the December 2023 collection hole) |
| Event rows | 16,113,835 (884 exact duplicates removed) |
| Analysis set | 16,022,313 events after removing duplicates and the 90,638 events of 11 depot or stuck-GPS coordinates; 16,005,748 of them located (99.90%) |
| Missing start position | 21.12% of rows; these events are placed at their end position and flagged |
| Duration | median 110 s, p95 727 s, mean 212 s; 51 events last 24 h or more |
| Weekly exposure | mean events per file: Friday 8,145, Saturday 22,596, other days 61,670 |
| Map cells (H3) | 2,039 occupied cells at r5 (about 8.5 km), 25,295 at r7 (about 1.2 km), 180,222 at r9 (about 174 m) |
| Event classes | stationary 35.8%, mobile under 5 min 30.0%, mobile 5 min or more 12.8%, unknown (no start position) 21.1%, anomalous 0.24% |

### 1.3 Hypotheses and what the data said

1. **Counts follow fleet activity, not the network.** Confirmed: mean events per file are 61,670 from Sunday to Thursday, 22,596 on Saturday and 8,145 on Friday, and public holidays fall to 6.1 to 18.5% of a typical day of their weekday. Consequence: every comparison in the dashboard divides exposure out (same-weekday baselines, shares, weekday alignment).
2. **Stationary or stuck coordinates behave differently from drops on the move.** Confirmed: 11 exact coordinates repeat 1,796 to 12,121 times with start equal to end in 98 to 100% of cases, on 54 to 305 days; they look like depots or a GPS repeating its last fix. Consequence: a depot rule (section 2.4) and a stationary class.
3. **Very long events are parked vehicles, not continuous outages.** Supported: 51 events last 24 h or more, 54.9% of them have no start position, and 4 of the 8 longest start at the same spot and last 13 to 32 days. Consequence: durations are split by clock hour and never read as one long outage of a road.
4. **A missing start position is informative.** Confirmed: it is missing for 6.3% of events under 1 min but 54.1% of events of 2 h or more. Consequence: such events are placed at their end position and flagged, not dropped, which would have removed the worst places first.

### 1.4 How we approached the "< 30%" data traps

| Trap | What we found | What we did |
| :- | :- | :- |
| Only drops are logged | no row means good signal or no vehicle | no hexagon is drawn where nothing was logged, and the legend says "no hexagon = unknown"; no colour means "healthy" |
| Missing days and months | 62 days without a file (October, November 2023, 15 December 2023); 14 partial days | shown as "no data" hatches, never as zero events; partial days left out of every baseline |
| Exposure bias | Friday has about an eighth of a Sunday's events | same-weekday baselines, shares instead of counts, weekday-aligned comparisons |
| Longitude first | 0 rows parse only when swapped | parse first number as longitude, swap and flag only if the swapped pair alone falls in Algeria (0 rows) |
| Dates | first field above 12 in 9,867,511 rows, second never | explicit day-first format; 0 failures |
| Midnight and multi-day | 2,500 events cross midnight, the longest lasts 765 h | each event is counted once at its start and its minutes are split by clock hour (section 2.3) |
| Duplicates across files | the start date equals the file date for every row | cross-file duplicates cannot occur; 884 exact duplicates inside files are flagged |
| Depot or stuck GPS | 11 coordinates, 90,638 events | excluded from cells, drawn as white dots with an explanation |
| Sparse evidence | 40.6% of r7 cells are sparse | sparse hexagons are outlines with no fill |
| French Excel files | `,` in 184 files, `;` in 150; BOM in 150 | delimiter, encoding, decimal separator and title rows detected per file (section 2.2) |

## 2. Data process and pipeline

### 2.1 Pipeline and tech stack

Only what the code imports or runs is listed (bounds from `requirements.txt`, tested version in parentheses; `jupyter` is listed there but unused). Python 3.11.

- **Data processing:** pandas ≥2.2 (2.2.3), pyarrow ≥15 (19.0.1) for Parquet, DuckDB ≥1.0 (2.0.1) for the large scans and group-bys, h3 ≥4.0 (4.5.1) for the hexagon index, NumPy ≥1.26 (1.26.4).
- **Dashboard:** Dash ≥2.17 and below 5 (4.5.2) with Plotly ≥5.24 (7.2.0); the maps are Plotly's MapLibre traces (`choroplethmap`, `scattermap`) on the Carto Dark Matter basemap with OpenStreetMap data (no API key). orjson ≥3.9 (3.11.5) is picked up by Plotly to serialise figures faster.
- **Machine learning:** scikit-learn ≥1.5 (1.6.0) for IsolationForest, LightGBM ≥4.3 (4.7.0) for the forecast and its explanations.
- **Figures and tests:** matplotlib ≥3.8 (3.11.1) for the static charts, pytest ≥8 (9.2.0) with 119 tests. Screenshots are taken with Playwright, a development tool that is not in `requirements.txt`.
- **Report:** LaTeX (article class), compiled with Tectonic; this PDF is generated from `REPORT_short.md`.


**Pipeline.** `python run_all.py` runs the steps in this order; each writes Parquet to `data/processed/`, and the dashboard reads only those files. Times are from a full run on an empty output folder (`REPORT.md` 4.6).

1. `ingest`: finds and parses the 334 daily CSV files (delimiter, encoding, title rows, DD/MM/YYYY dates). 496 s.
2. `preprocess`: cleans, flags anomalies, duplicates and depots, classifies each event, indexes it in H3 r5, r7 and r9. 1,248 s.
3. `aggregate`: builds the dashboard tables (cells per resolution, daily and hourly timelines, cell × day and cell × hour tables, segments). 57 s.
4. `time_stats`: partial days and duration statistics per day and per hour. About 8 s.
5. `ml_surges`: weekday-aware surge detection. 3 s.
6. `ml_anomaly`: IsolationForest score of every event. 413 s.
7. `ml_explain`: top 3 reasons of every top-1% anomaly score. 46 s.
8. `ml_forecast`: LightGBM next-day hotspot forecast and its feature contributions. 723 s in the last run (283 s before the contributions were added).

The full run took 2,500 s (41.7 min) before steps 4 and 7 were added. The dashboard then starts in about 5 s.

### 2.2 Cleaning

Nothing is deleted: every raw row stays in `events.parquet` with boolean `flag_*` columns, and each table states which flags it excludes. All thresholds live in `src/config.py`.

- **Files:** month and year from the French folder name, day from the file name; 334 files, 0 warnings. The header row is found by its first column name, so Excel title rows would be skipped (none of the 334 has any). The delimiter is detected per file (`,` in 184, `;` in 150), a decimal comma is looked for in `;` files (none uses one), and files are read as UTF-8 with a cp1252 fallback (all 334 decode as UTF-8).
- **Values:** dates with the explicit day-first format, durations as `H:MM:SS` with hours beyond 24, coordinates as "lon , lat" with a decimal comma or scientific notation accepted: 0 failures on any non-null value.
- **Location:** the start position if valid, else the end position, else none: 78.88% by start, 21.02% by end, 0.10% without location. `loc_source` keeps the choice visible in the map hover and the inspector.
- **Analysis set:** everything except the 884 duplicates and the 90,638 depot events, that is 16,022,313 events, 16,005,748 of them located.

### 2.3 Midnight and multi-day intervals

A file holds the events that start that day (the start date equals the file date for all 16,113,835 rows), so an event that runs past midnight is not repeated in the next file. Each event is **counted once, at its start hour**, and its duration (`TotalDuration`) is **split by clock hour** into `hourly.parquet` (17,058,882 rows, 1.0587 per event): a 23:50 to 00:20 event puts 10 minutes in the 23:00 hour and 20 minutes in the next day's 00:00 hour, and a 765-hour event adds minutes to every day it covers. Outage minutes per day or per hour therefore show when the signal was actually down. The 107 events that never closed count as events with no duration.

### 2.4 GPS anomaly rules and event classes

- **Anomaly rules** (rows of `events.parquet`): implied speed between start and end above 200 km/h, 38,997 (the speed has median 13.5 km/h, p99 107 and p99.9 11,048, so the tail is position jumps); coordinate outside Algeria, 12; end before start, 3; `TotalDuration` and end minus start more than 60 s apart, 2; (0, 0) coordinates, swapped coordinates and EventValue of 30% or more, 0 each. An event with any of them is **anomalous** (39,012, 0.24%): white rings on the map, removable everywhere with "Hide anomalous".
- **Event classes:** unknown if a position or the duration is missing; stationary if start and end are less than 250 m apart (the median displacement is 301 m, so 250 m tolerates GPS jitter); mobile under 5 min; mobile 5 min or more.
- **Depots and stuck GPS:** an exact coordinate (rounded to about 1 m) with at least 1,000 events on at least 30 distinct days and start equal to end in at least 90% of them. The 11 coordinates of section 1.3 qualify and no other coordinate reaches 1,000 events; their 90,638 events leave the analysis set.

### 2.5 Aggregation choices

- **H3 hexagons** instead of points or clusters: equal-area cells, no overplotting, and one hierarchy from r5 (about 8.5 km) to r9 (about 174 m), with r6 and r8 derived from each event's r9 cell. Every level sums to the same 16,005,748 located events. The map picks the finest level whose hexagons are at least 14 px wide on screen.
- **Confidence per cell:** high with at least 30 events on at least 10 distinct days, medium with 10 events on 3 days, otherwise sparse. Distinct days count more than events because, without a vehicle id, events of one day in one cell are probably one vehicle passing. At r7, 40.4% of cells are high, holding 99.2% of events, and 40.6% are sparse; at r9, 60.7% are sparse.
- **Tables for the linked views:** per hour (`timeline_hourly`), per cell and day (`cell_daily_r7`) and per cell, hour and class (`cell_hour_r7`, 8,876,179 rows), so any time, weekday-hour and class selection can be re-aggregated without touching the 16 million events. Hours of days without a file have no row at all, which is how "no data" stays distinct from "no events".
- **Partial days:** a day whose file has less than 20% of the median rows of its weekday (14 days); shown, but excluded from baselines and comparisons.

## 3. Graphical and UX choices

### 3.1 Encodings and chart types

| Question | Chart | Why this form |
| :- | :- | :- |
| Where are the drops? | H3 hexagon map, one metric at a time, 7 classes on a log scale | aggregates millions of events without overplotting; a log scale because cell values span several orders of magnitude (total outage 0.03 h to 8,182 h at r5) |
| Where does the signal stay silent on the road? | start to end line segments | shows the extent of long mobile drops, which a hexagon cannot |
| How does it change over time? | bars per day with a 7-day mean, and a line with a band for minutes per event | counts show activity; minutes per event does not scale with the fleet |
| Is a day unusual? | calendar heatmap against the same weekday's median | one cell per day reveals holes and holidays at a glance |
| When in the week? | weekday × hour heatmap of row shares | compares the shape of each day, not its volume |
| What kind of drop? | one 100% bar plus share lines per week or per hour | shares remove volume; lines make a few points of change visible |
| Did the worst cells change? | horizon chart, one row per cell | ten year-long series in 340 px, each against its own median |
| Period A against B | diverging map of the change in share | a uniform change in fleet volume gives zero everywhere |

### 3.2 Colour-blind-safe palettes and the bivariate scale

Every palette was checked by simulating protanopia, deuteranopia and tritanopia (Machado 2009 matrices) and measuring OKLab distances; the checks are unit tests, so a palette change that breaks them fails the build.

- **Sequential (map):** matplotlib inferno, perceptually uniform, with its near-black start cut so the lowest class stays visible on the dark basemap, and without blue (reads as "water" or "healthy") or grey (reads as "no data"). Brighter means more; neighbouring classes are at least 8.7 apart in every simulated vision.
- **Bivariate (map, "Advanced"):** events × mean duration on a 3 × 3 scale with tertile breaks of the log values per resolution. Events grow towards purple, duration towards orange, and lightness rises with both, so "brighter = worse" still holds; neighbouring classes are at least 9.5 apart in every simulated vision. It is kept as an option because two variables in one colour are harder to read than one metric.
- **Diverging (compare mode, calendar, horizon chart):** teal for better, a neutral dark grey middle, red-orange for worse, lightness rising away from the middle; at least 8.3 apart. Teal against red-orange separates on the blue-yellow axis that red-green colour blindness keeps.
- **Event classes:** three shades of one blue for the ordered movement classes, grey for unknown, red for anomalous; at least 9.9 apart for any pair.
- **Access:** native keyboard controls with a visible focus ring, two font weights, tabular numbers, motion off when the system asks for reduced motion.

### 3.3 Missing data against healthy coverage

The layout never lets absence look like good news. **No hexagon** means unknown, and the legend says so on every map. **An outline** means too little evidence (sparse). **A dark hatch** labelled "no data" marks days without a file on every timeline and in the calendar, off the colour scale; **a light hatch** marks partial days; **a dotted outline** marks days without a baseline. The KPI row states "62 without a file: no data, not 0 · 14 partial", and the "Why are some areas empty?" chip in the header explains all of this in one place. **White dots** mark depots so that they are not mistaken for dead zones.

### 3.4 Overview layout

![Overview of the dashboard](docs/figures/dashboard_overview.png)

*Figure 1. The demo screen at 1366 × 768: KPI row, filter sidebar, map, Top dead zones list and the timeline docked under the map. Look at the KPI "Days with data: 334 / 396, 62 without a file: no data, not 0 · 14 partial".*

Everything fits on one projector screen: KPIs, map, filters, ranked dead zones and the full history. One selection (time range, weekday and hour cells, event classes) drives every view; the detailed time views sit below the fold. **Honest-data choice:** the KPI row says how many days have no file and how many are partial before any chart is read.

### 3.5 Map: hexagons, one metric, uncertainty

![Map zoomed on the Algiers to Blida corridor](docs/figures/report/map_zoom.png)

*Figure 2. Map zoomed on the Koléa, Blida and Bouinan area (auto resolution r7, about 1.2 km). Look at the outlined hexagons (too few events to be trusted), the hover with the cell's confidence and its share of events positioned from their end point, and the hexagon size, which stays about the same on screen at every zoom. Depot dots are visible in Figure 1.*

Events are aggregated into H3 hexagons, so nothing is overplotted; the resolution follows the zoom (r5 to r9) so hexagons stay 14 to 37 px wide. Colour encodes one metric at a time (total outage time by default) on 7 inferno classes, log scale clipped at the 99th percentile. **Honest-data choices:** a hexagon with fewer than 10 events or 3 distinct days is an outline with no fill (a faint fill would read as "low"); depot and stuck-GPS coordinates are removed from the counts and drawn as white dots; where no event was logged nothing is drawn, and the legend says "no hexagon = unknown".

### 3.6 Long mobile segments layer

![Map layers: segments and anomaly points](docs/figures/report/layers.png)

*Figure 3. Layers "Long segments" and "Anomaly points (rules)" around Algiers. Look at the grey to white lines (start to end of drops of 5 min or more while moving) and the white rings, here one with its tooltip "speed_gt_max, implied speed 3,293 km/h".*

Each line joins the start and end of a drop of 5 min or more while moving: the road sections where tracking goes silent. Of the 2,057,786 such segments, a fixed random sample of at most 4,000 in view is drawn, on a neutral grey to white ramp that cannot be confused with the hexagon scale. **Honest-data choice:** the legend prints how many segments exist and how many are drawn, so line density is never read as real density.

### 3.7 Anomaly layer

Rule-based anomalies (implied speed above 200 km/h, positions outside Algeria, duration disagreeing with the timestamps) use **one marker style, a white ring**, never a colour of the scale (Figure 3). 38,860 of the 38,866 located anomalies are speed jumps, 96.5% of them between 17 and 24 December 2023, right after the collection hole. **Honest-data choice:** a ring marks where the GPS claimed to be, not a dead zone; "Hide anomalous" removes these events everywhere.

### 3.8 Inspector

![Inspector of the Bab Ezzouar cell](docs/figures/report/inspector.png)

*Figure 4. Inspector of the r7 cell of Bab Ezzouar, opened from the Top dead zones list. Look at the confidence line, the share of events positioned from their end point, and the duration histogram.*

Clicking a hexagon, a depot dot or a list row opens a drawer with the cell's numbers, confidence label, duration histogram, class breakdown, anomaly flags and a paginated event table, all following the current filters; for a depot it explains why it is excluded. **Honest-data choice:** counts reconcile exactly with the cell tables (unit tests), and the share of events positioned from their end point is shown.

### 3.9 Top dead zones and their history (horizon chart)

![Top dead zones over time](docs/figures/dashboard_time_horizon.png)

*Figure 5. Top dead zones over time: each row is one of the 10 high-confidence r7 cells with the most outage time; each day is the cell's events divided by its own median. Look at the regular teal stripes: they are Fridays and Saturdays.*

The Top dead zones list ranks high-confidence r7 cells (at least 30 events on 10 days) by total outage time, named by an offline nearest-town lookup. The horizon chart shows the daily history of the same cells against their own median (red-orange above, teal below, brighter beyond ×2 or ×0.5); clicking a row selects the cell on the map. **Honest-data choice:** the chart says what it shows: in every row Fridays and Saturdays sit at about ×0.25 to ×0.30 of the median, which is exposure, not better coverage.

### 3.10 Docked timeline and detail chart

![Detail timeline](docs/figures/dashboard_time_detail.png)

*Figure 6. Detail chart: events per day with a 7-day mean, and mean minutes per event with its p25 to p75 band. Look at the Oct to Nov gap (hatched "no data", the lines stop) and the light hatch on partial days.*

The strip under the map is always visible; brushing it sets the range, and the detail chart goes down to hourly bars for 72 hours or less. The top panel keeps events per day with a 7-day mean over usable days. The second panel shows **mean minutes per event** instead of outage minutes per day, which was just events × minutes per event and repeated the first panel (daily mean 3.27 to 8.43 min, median 3.54). **Honest-data choice:** days without a file are hatched "no data", never zero; partial days get a lighter hatch, and the rolling mean skips both.

### 3.11 Calendar "vs typical day"

![Calendar and weekday by hour](docs/figures/dashboard_time_calendar_heat.png)

*Figure 7. Left: calendar, each day against the median of the same weekday over the previous 6 weeks (teal = fewer events than usual, grey = typical, red-orange = more). Right: weekday × hour as each weekday's share of events per hour. Look at the Friday row, whose evening hours stand out once each row is normalised.*

Each day is its events divided by the median of the same weekday over the previous 6 weeks, on a diverging scale centred at ×1. This removes the weekend effect and slow drift: 278 days get a ratio, median 0.999, 90% of days between 0.75 and 1.19. **Honest-data choice:** missing days are dark cells with a grey diagonal (off the scale), partial days a dotted diagonal, and days without enough history are outlined "no baseline".

### 3.12 Weekday × hour

By default each cell is the share of that weekday's events in that hour, so each row sums to 100% (Figure 7, right). Sunday to Thursday peak at 10 and 11 h (11.4 to 11.6% each); Friday is a different day, with 49.0% of its events between 08 and 15 h and 31.5% between 17 and 21 h. A toggle shows mean minutes per event instead (3.4 to 3.5 min in working hours, 4.2 to 5.8 min between 02 and 06 h). **Honest-data choice:** the normalisation is explained in the "i" tooltip, and partial days are left out.

### 3.13 Stationary vs mobile

![Stationary vs mobile, weekly and by hour](docs/figures/dashboard_time_classes.png)
![Stationary vs mobile by hour of day](docs/figures/dashboard_time_classes_hour.png)

*Figure 8. Top: one bar for the selected period and weekly share lines per class. Bottom: the same shares by hour of day. Look at the night hours, where stationary drops fall and mobile drops rise.*

Classes come from start and end position and duration: stationary (less than 250 m apart), mobile under 5 min (tunnels, shadow zones), mobile 5 min or more, unknown (no start position) and anomalous. One bar for the period, weekly share lines and a "by hour of day" toggle use three shades of one blue for the ordered movement classes, grey for unknown, red for anomalous. The weekly stationary share stays between 32.2% and 38.8%; by hour it falls from 36.7% in the day to 17.5% at 05 h. **Honest-data choice:** shares remove fleet volume; a week needs 4 usable days or it is a gap.

### 3.14 Compare mode

![Compare mode](docs/figures/dashboard_compare.png)
![Compare overlay aligned by weekday](docs/figures/dashboard_time_compare.png)

*Figure 9. Top: compare mode, March 2023 (A) against March 2024 (B); each hexagon is coloured by the change of its share of the period's events. Bottom: A and B overlaid by day of period, with B aligned to A by weekday. Look at the weekend dips, which line up.*

Period B is aligned to A by weekday: it moves to the nearest day with A's start weekday and takes A's length. As picked, B (1 to 30 March 2024) held 10 Fridays and Saturdays against 8 in A, which alone made it look 12.2% quieter per day; aligned, the gap is -5.4%. Hexagons are coloured by log2 of their share in B over their share in A (teal = share fell, red-orange = rose, dark grey = same). **Honest-data choice:** shares cancel a uniform change in fleet volume, hexagons with fewer than 30 events in A and B are not coloured, and partial days are left out.

## 4. How each kind of event is handled and what ATS does next

| Kind of event | How we recognise it | What the dashboard does with it | What ATS does next |
| :- | :- | :- | :- |
| Stationary drop (35.8%) | start and end less than 250 m apart | counted in the hexagons; class filter; class shares per week and per hour | Treat the place as a candidate persistent dead zone (yard, client site, parking): confirm on the map and in the inspector, then ask the operator about coverage there or enable store-and-forward on vehicles that park there. |
| Brief mobile drop, under 5 min (30.0%) | moving, short | counted in the hexagons; class filter | Low priority: tunnels, cuttings and shadow zones on known roads. Expect delayed data, not lost data. |
| Long mobile drop, 5 min or more (12.8%) | moving, long | hexagons plus the start to end segment layer | Report the road sections to the GSM operator, and plan buffering for routes that cross them. |
| Unknown position (21.1%) | no start coordinate; placed at the end point | counted at the end point; share shown in the hover and the inspector | Check the trackers: the start is missing more often for long events (6.3% under 1 min, 54.1% for 2 h or more), so logging the last GPS fix at the moment of the drop would locate the worst places. |
| Anomalous (0.24%) | rules: implied speed above 200 km/h, position outside Algeria, swapped or zero coordinates, duration mismatch over 60 s, end before start | white rings; "Hide anomalous" removes them everywhere; model scores on top (section 5.2) | Audit the GPS of the trackers involved, starting with the week of 17 December 2023 (96.5% of the located anomalies). Not a coverage problem. |
| Depot or stuck GPS (90,638 events at 11 coordinates) | the same coordinate on at least 30 days, at least 1,000 events, start equals end in at least 90% | excluded from every count; white dots with an explanation in the inspector | Check the devices parked at these places and whether the depot itself lacks coverage. |
| Partial days (14) and missing days (62) | file below 20% of a typical day of its weekday; no file | hatched and labelled; excluded from every baseline, surge score and comparison | Complete the collection for the missing months and check the export on holidays. |
| Very long events (51 of 24 h or more) | duration | split by clock hour so the outage is counted on the days it covers | Mostly vehicles parked in a dead area (54.9% have no start position): treat as stationary. |

## 5. AI part

All models run offline in the pipeline and write Parquet; the dashboard only reads them. Every model output in the dashboard is labelled "model estimate", and every explanation below is labelled **"model explanation of the model estimate"**: it says which inputs moved the model, never what causes a network failure. The limit common to all three: the models learn where and when this fleet reports drops, which mixes network quality with where the vehicles drive.

### 5.1 Duration surges

**Question.** On which days was the total outage time abnormally high?

**Method.** For each day, the expected outage time is the median of the same weekday over the previous 6 weeks (at least 3 usable days), and the robust z-score is (actual minus expected) / (1.4826 × MAD). A surge is z above 3. Partial days are neither scored nor used as references. Only past days enter a baseline (tested).

**Results.** 278 of the 334 days with a file get an expectation, and 4 are surges:

| Date | Day | Outage h | Expected h | Above | z | Events (actual / expected) | Min per event (actual / expected) |
| :- | :- | -: | -: | -: | -: | -: | -: |
| 2023-09-09 | Sat | 1,725 | 1,276 | +35% | 4.7 | 25,751 / 19,810 | 4.0 / 3.9 |
| 2024-02-16 | Fri | 770 | 542 | +42% | 3.3 | 11,754 / 8,288 | 3.9 / 3.8 |
| 2023-06-16 | Fri | 621 | 502 | +24% | 3.2 | 8,993 / 7,532 | 4.1 / 4.0 |
| 2024-02-24 | Sat | 1,986 | 1,619 | +23% | 3.1 | 30,190 / 26,635 | 3.9 / 3.6 |

**Explainability.** A surge explains itself by a decomposition: outage time = events × minutes per event, and each factor gets its own z-score. The "driver" is the factor above z = 2 (or the larger one). On 9 September 2023, the +35% splits into +30.0% more events (z = 4.0) and +2.5% longer events (z = 0.3): the driver is "more events". All four surges are of this type, on Fridays or Saturdays. **How to read it:** a surge driven by "more events" means more vehicles were on the road on a weekend; only a "longer events" driver would point at the network.

![Surges on the timeline](docs/figures/report/surges.png)
![Surge tooltip](docs/figures/dashboard_surge_hover.png)

*Figure 10. Top: surges are pink triangles above the timeline; clicking one (here 9 September 2023) filters the map, KPIs and lists to that day. Bottom: the tooltip of the same surge. Look at its last line, the decomposition: "driver: more events (25,751 vs 19,810 events · 4.0 vs 3.9 min/event)".*

**ATS action.** Treat a "more events" surge as a fleet-activity signal (plan support for busy weekends); open the map on that day to see where the extra drops were. Escalate only a "longer events" surge to the operator.

**Limits.** Fleet-wide only, so a regional problem is diluted; the 6-week window absorbs slow deterioration.

### 5.2 Anomaly scoring

**Question.** Which events look unlike the others, beyond what the hand-written rules catch?

**Method.** Two IsolationForest models (200 trees, fixed seed), each trained on 500,000 random events: a spatial model with 11 features (log duration, log displacement, implied speed, duration mismatch, hour as sine and cosine, weekday, movement class, log events of the event's r7 cell) for the 12,709,568 events with both positions, and a non-spatial model with 5 features for the 3,403,276 others. The movement class is recomputed from displacement and duration, so the rule-based "anomalous" label never enters the model. The score is the percentile rank of the raw score within its model.

**Results.** 16.1% of the top 1% (25,931 of 161,128) also carry a rule flag, out of at most 24.2% possible, and 66.5% of the rule-flagged events are in the top 1%. The others are rare but plausible situations: long drops at highway speed, often at night (about a quarter of them start between 22:00 and 05:00, against 1.6% of all events).

![Anomaly score layer](docs/figures/report/anomaly_scores.png)

*Figure 11. Map layer "Anomaly scores (model)": the top-scored events coloured by score class, with the slider "show events with anomaly score above" and the card "Top 1% that rule-based flags also caught: 16.1%".*

**Explainability.** For each top-1% event, the step `ml_explain` lists the 3 features farthest from the typical event in robust z units (|x minus median| / (1.4826 × MAD), medians from the training sample). The first reason equals the stored main reason for 100% of the 161,128 events (checked). Main reasons in the top 1%: implied speed 105,269, duration 36,355, cell density 16,767, displacement 2,737. In the spatial model, 58.2% of the top events have a second reason beyond 3 robust deviations, so most are unusual on two counts at once; the most frequent pairs are implied speed with cell density (53,689) and implied speed with displacement (50,316).

![Main reasons in the top 1%](docs/figures/anomaly_reasons_top1.png)

*Figure 12. Main reason of the 161,128 events in the top 1% of anomaly scores. Look at implied speed: two thirds of the unusual events are unusual first because of the speed between start and end.*

Two worked examples (from `docs/anomaly_top20.md`):

- **Event 20231222008569** (22 December 2023, 23:27, spatial model, score rank 1.000000). It lasted 4 s, yet its start and end are 106 km apart: an implied speed of 95,368 km/h. Reasons: implied speed (+834 robust deviations, the cap of the scale), cell density (-5.2: its r7 cell has only 5 events in the whole history) and displacement (+3.5). In plain words: the position jumped; the speed rule also caught it.
- **Event 20230303000015** (3 March 2023, 00:10, spatial model, top 0.11%, no rule flag). A 9 min 25 s drop while driving, covering 14.9 km at 95 km/h, about 112 km south-west of El Meniaa. Reasons: implied speed (+5.5), cell density (-3.2: 141 events in its cell) and displacement (+2.3). In plain words: a plausible long drop on a quiet Saharan road at night, rare in this fleet's logs, which no rule describes.

**ATS action.** Use the rule-flagged events among the top scores as a GPS-quality work list for the trackers. Use the top-scored events without a rule flag to find quiet corridors where long drops happen at night: in the top 0.1%, 75.3% of the events whose main reason is implied speed carry no rule flag (8,475 of 11,259).

**Limits.** Unusual is not wrong; there is no ground truth, so the overlap with the rules shows only that the model recovers the known GPS errors.

### 5.3 Hotspot forecasting

**Question.** Tomorrow, in which r6 cells (about 3.2 km) will the fleet log the largest part of its drops?

**Method.** One row per (cell, day) for the 3,417 cells with at least 30 active days in the training period (99.2% of located events). The target is the cell's **share of the day's located events**, which removes fleet activity. Features use only days before the target day: share lags 1, 2 and 7, rolling means over 7 and 28 days, rolling variability, days since the last event, the two neighbour features, calendar flags (weekday, weekend, Ramadan, holiday) and a cell profile computed on training days only. LightGBM regressor (286 trees after early stopping), plus quantile models for a p10 to p90 band. Train 8 March 2023 to 3 January 2024, validation January 2024, test 1 February to 30 March 2024 (59 days, 201,603 cell-days).

**Results** (share in percentage points; precision@k is the mean daily overlap of the predicted and actual top k cells):

| | MAE | RMSE | precision@20 | precision@50 |
| :- | -: | -: | -: | -: |
| **LightGBM** | **0.0104** | **0.0409** | **0.795** | **0.869** |
| same weekday last week | 0.0118 | 0.0445 | 0.755 | 0.838 |
| 7-day rolling mean | 0.0120 | 0.0489 | 0.743 | 0.813 |

The model beats both baselines on every metric (MAE -12.0% against the better one). The p10 to p90 band holds the actual value on 84.0% of test cell-days (nominal 80%). The 7 days after the last file (31 March to 6 April 2024) are forecast recursively, so the far end of the week is less reliable.

![Predicted hotspots](docs/figures/report/forecast.png)

*Figure 13. Map layer "Predicted hotspots (model)" for one forecast day, with the "Model performance" card and the "Top 10 predicted hotspots, next 7 days" list. Pick the day with the pills in the sidebar.*

**Explainability.** Every test and forecast prediction is decomposed with LightGBM's built-in TreeSHAP (`predict(..., pred_contrib=True)`, no extra package): prediction = bias (the model's average output, 0.029%) + one contribution per feature, in percentage points of share. The decomposition is exact (largest gap 1.2e-14 pp on the test rows; a unit test checks it) and is saved to `forecast_contrib.parquet`.

**Global.** Over the 201,603 test predictions, the cell's size in the training period carries 39.5% of the total absolute contribution, yesterday's share 13.2%, the 7-day mean 13.0%, the share on the same weekday last week 8.0% and the 28-day mean 6.9%; the four calendar flags together carry 2.1%, because on the share scale weekends and holidays are already divided out. The contributions and the gain importance agree on the top four features. They differ on the neighbours' share yesterday, 5th by gain (5.5%) but 9th by contribution (2.1%), and on the 28-day mean, 8th by gain (3.7%) but 5th by contribution (6.9%): gain measures how much a feature improved the training splits, contributions how much it actually moves the predictions.

![Contributions and gain importance](docs/figures/forecast_contrib_global.png)

*Figure 14. Global explanation: mean absolute contribution per feature on the test period (left) next to LightGBM's gain importance (right). Look at where the two rankings agree and where they differ.*

**Local.** For each of the top 10 predicted hotspots, the contributions are averaged over the 7 forecast days (they add up, so the mean contributions plus the bias equal the mean prediction) and the three largest are written in plain words, as in the inspector's "Why this forecast". Example: 2 km west of Algiers, the mean predicted share of 3.66% is the average cell (0.029%) plus cell size in training, 463,620 events (+1.20 pp), plus share yesterday, 3.78% (+0.62 pp), plus 7-day mean share, 4.30% (+0.60 pp), plus the other 14 inputs (+1.20 pp).

| # | Cell | Mean predicted share | Three largest contributions (model explanation of the model estimate) |
| :- | :- | -: | :- |
| 1 | 2 km W of Algiers | 3.66% | cell size in training 463,620 events (+1.20 pp); share yesterday 3.78% (+0.62 pp); 7-day mean share 4.30% (+0.60 pp) |
| 2 | Bab Ezzouar | 2.62% | cell size in training 335,952 events (+1.03 pp); share yesterday 2.69% (+0.48 pp); 7-day mean share 2.94% (+0.45 pp) |
| 3 | 6 km SW of Bir Mourad Raïs | 2.02% | cell size in training 90,589 events (+0.74 pp); 7-day mean share 1.57% (+0.44 pp); share yesterday 1.96% (+0.44 pp) |
| 4 | 4 km SW of Kouba | 1.99% | cell size in training 175,390 events (+0.97 pp); 7-day mean share 2.20% (+0.50 pp); share yesterday 2.07% (+0.27 pp) |
| 5 | Hussein Dey | 1.98% | cell size in training 231,232 events (+0.91 pp); 7-day mean share 2.46% (+0.41 pp); share yesterday 2.09% (+0.35 pp) |
| 6 | 3 km NE of Illizi | 1.57% | cell size in training 74,875 events (+0.52 pp); neighbours' 7-day mean share 0.01% (+0.37 pp); 7-day mean share 1.02% (+0.25 pp) |
| 7 | Cheraga | 1.41% | cell size in training 153,148 events (+0.80 pp); 7-day mean share 1.46% (+0.17 pp); share same weekday last week 1.43% (+0.15 pp) |
| 8 | Oran | 1.28% | cell size in training 193,432 events (+0.74 pp); 7-day mean share 1.30% (+0.16 pp); share yesterday 1.30% (+0.16 pp) |
| 9 | 6 km E of Oran | 1.11% | cell size in training 163,784 events (+0.71 pp); share yesterday 1.09% (+0.13 pp); share same weekday last week 1.10% (+0.12 pp) |
| 10 | 12 km S of Constantine | 1.04% | cell size in training 112,265 events (+0.60 pp); share yesterday 1.00% (+0.10 pp); share same weekday last week 0.85% (+0.08 pp) |

Every row is led by the cell's size, then its recent shares: a busy cell stays busy, which is also why the model beats the baselines only modestly. The one different row is Illizi (6), a remote cell whose neighbours are almost silent (0.01% of the day's events), for which the model adds +0.37 pp. This describes what the model learned from the data, not a cause of the drops.

![Forecast in the inspector with its explanation](docs/figures/report/forecast_inspector.png)

*Figure 15. Inspector of the r6 cell 3 km north-east of Illizi: actual and predicted share with the p10 to p90 band, then "Why this forecast", the three largest contributions averaged over the next 7 days.*

**ATS action.** Use the weekly top 10 to schedule checks and operator tickets where drops will concentrate; read "Why this forecast" first: a forecast driven by the cell's size and recent history is routine, one driven by busy neighbours or yesterday's jump is worth a look.

**Limits.** "Hotspot" means where this fleet will log the most drops, which follows where it drives; one test window (February and March 2024, partly Ramadan); contributions explain the model, not the network.

## 6. Limits

- **No vehicle identifier and no record of good signal.** Exposure can be divided out by calendar and by share, but the number of vehicles that passed a place is unknown, so a dead zone ranking still favours busy roads.
- **Gaps.** October and November 2023 are missing, December 2023 has a collection hole, and holidays are partial; the dashboard marks them, but trends across the gap are weak.
- **Positions.** 21.1% of events have no start position and are placed at their end point; anomalous positions are concentrated in one week.
- **Filtered maps** stop at r7, because the per-hour table exists only at that resolution.
- **Models** learn this fleet's reporting, not network coverage, and their explanations describe the model only.

## 7. Appendix: how to run

```
pip install -r requirements.txt
python run_all.py            # all pipeline steps, writes data/processed/
python -m pytest             # tests
python -m dashboard.app      # then open http://127.0.0.1:8050
```

The raw CSV files go under `data/raw/Rapports Signal GSM/<month> <year>/` (see `README.md`).
