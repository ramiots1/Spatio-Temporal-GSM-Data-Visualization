# REPORT — HAICK 2026 GSM Spatio-Temporal Visualization

> Every claim here must be backed by computed output from the pipeline.

## 1. Exploration & hypotheses

All numbers below come from `python -m src.eda` (full log: `docs/eda_output.txt`, figures: `docs/figures/`).

**Volume and nulls**
- 16,113,835 event rows in 334 daily files (2023-03-01 -> 2024-03-30). Every row has the description "Signal GSM < 30%".
- `StartLongLat` is null in 21.12% of rows (3,403,186); `EndLongLat` in only 0.10% (16,862). Both null: 16,557 rows; start present but end null: 305.
- 106 rows have no end date/time, and 107 have no `TotalDuration` and no `EventValue`: events that never closed.
- `EventType` exists in only 2 files (0.79% of rows), so it is not usable.

**Dates and midnight**
- Dates are DD/MM/YYYY: the first field exceeds 12 in 9,867,511 rows, the second never does; 0 start dates fail to parse.
- The start date equals the file date for 100% of rows. A file therefore contains the events that *start* that day. Consequently an event can never be repeated in the next file.
- 2,500 events cross midnight (end date after start date). 44 span 2 or more midnights; the maximum is 32 days.
- Exact-duplicate events (same start, end, both coordinates, duration, value): 675 groups / 884 surplus rows (0.005%), all inside a single file, none across files.
- Events sharing only (start, end) timestamps are common (157,049 groups, 162,231 surplus rows): different vehicles do coincide, so timestamps alone must not be used to deduplicate.

**Durations**
- `TotalDuration` always matches HH:MM:SS (0 unparseable) and equals end - start exactly in 16,113,725 rows. 3 rows have end before start (e.g. 08/03/2023 16:19:54 -> 16:15:50, duration 00:04:04): data errors.
- Quantiles (s): p5 21, median 110, p75 254, p95 727, p99 1,410, p99.9 2,826; mean 212. Max 2,757,028 s (~31.9 days).
- 4,075 events last 0 s; 6,551 last >= 1 h; 51 last >= 24 h. Those 51 are not continuous outages: 54.9% have no start coordinate and none has start == end, and 4 of the 8 longest start at the same spot (0.2327 , 29.2568), lasting 13-32 days -> these look like a vehicle parked in a dead area.

**Coordinates**
- Longitude-first confirmed: 0 rows parse only when swapped; 12,710,642 start and 16,096,966 end coordinates are valid lon,lat. 0 unparseable.
- Robust extent (p0.1 - p99.9): lon -8.15 -> 9.58, lat 21.33 -> 37.01. Absolute extremes are far outside Algeria (start lon -32.31 -> 143.02, lat -26.31 -> 44.83). Outside a rough Algeria box: 10 start and 8 end coordinates (no (0,0) pair).
- Start missing is **not random**: 6.3% for events < 1 min, 25.7% for 1-5 min, 31.8% for 5-30 min, 38.0% for 0.5-2 h, 54.1% for >= 2 h. It is stable across months (20.4-22.5%) except December 2023 (17.1%).
- Hypothesis: the start position is missing when the GPS had no fix at the moment the signal dropped, which happens more for events that begin in the worst places (and last longest). Dropping rows without a start would therefore bias against long outages.
- 3.63% of rows with a start coordinate have start == end (461,753).

**Repeated coordinates**
- 7,749,308 distinct start strings, yet the top 100 cover only 0.54% of rows: coordinates are almost all unique.
- 11 coordinates stand out with 1,796-12,121 occurrences each and start == end in 98-100% of cases, seen on 54-305 different days. Median durations are 47-171 s. The Algiers point (3.26144 , 36.79319) is only the 7th (5,923 starts / 7,762 ends, 136 days), not the dominant one. These look like fixed places where the GPS is stuck or where vehicles park/stop (depots, terminals); they will inflate hexagon counts.
- A second group is not exact repeats but jitter around one spot (e.g. 3.18092 , 36.74208 and variants, 200-440 each, start != end): stationary vehicles, which is why aggregation by hexagon rather than exact coordinate is needed.

**Time patterns and fleet activity**
- Mean events per file: Mon 61,220, Tue 63,746, Wed 60,665, Thu 60,814, **Fri 8,145**, **Sat 22,596**, Sun 61,942. Fri+Sat average 15,445 vs 61,670 on other days (ratio 0.25; Friday 0.13, Saturday 0.37). The Fri/Sat dip is the dominant signal and is fleet activity, not network quality.
- Daily events range 14 -> 76,364 (median 60,395).
- Hour profile (start hour, share of day): on non-weekend days 10-11h peaks at ~11.4% each and 8-15h holds ~80% (80.3%); on Fri/Sat the profile is flatter, with more evening events (17-21h: 5.4% / 4.8% / 3.8% / 3.1% / 2.4% vs 3.4% / 2.2% / 1.5% / 1.1% / 0.8%) and a higher night share.
- **Data holes inside present months**: 2023-12-10 -> 12-14 have only 49, 14, 37, 79 and 128 events (raw rows), 2023-12-15 has no file, 2023-12-17 has 32,015 (about half of a normal day), and the two Saturdays around the hole are also almost empty (12-09: 1,376 and 12-16: 58 raw rows vs ~23,000 typical). The 2023-10 and 2023-11 folders do not exist. These days must be flagged "no / partial data", not shown as healthy.
- Other low non-weekend days (< 50% of the median): 2023-05-01, 06-28, 06-29, 07-05, 07-19, 09-28, 2024-01-01 (4,037 - 12,184 events): holidays or collection issues; to confirm during cleaning.
- The last file is 2024-03-30; whether 03-31 exists cannot be determined from the files.

**EventValue**
- Range 0 -> 29, mean 26.4; 0 rows >= 30 (no contradiction of the trigger), 107 nulls, 11,508 zeros. The distribution is piled against the threshold (29: 5.1M rows, 28: 3.3M, 27: 2.3M), i.e. it mostly records the value at the moment of the drop, not the depth of the outage. It stays out of the core views, as planned.

**Hypotheses to test next**
1. Event counts per hexagon must be normalized by fleet activity (events per active day, or per vehicle-pass proxy), otherwise the map mostly shows where the fleet drives.
2. Stationary/stuck coordinates (start == end, repeated across many days) behave differently from moving drops and should be separated.
3. Long durations (>= 1 h, and especially >= 24 h) are mostly stationary or parked vehicles, not network outages.
4. Missing start coordinates are informative (more frequent for long events), so imputing from the end point and flagging them is better than dropping them.

## 2. Data process & pipeline
### 2.1 Parsing & cleaning (delimiter, encoding, decimals, dates)
### 2.2 Midnight / multi-day events and cross-file duplicates
### 2.3 GPS anomaly rules
### 2.4 H3 resolutions & aggregation choices
`python -m src.aggregate` (about 30 s) reads `events.parquet` and writes the files the dashboard will use. Reconciliation checks run at the end of every run and all pass: hourly rows flagged as an event's start hour = 16,112,951 = non-duplicate events; hourly minutes 56,876,332.0 vs sum of durations 56,876,331.9 min; each cell table sums to the 16,005,748 located analysis events.

**Analysis set.** Cell, daily, cell-day and segment tables use events that are not duplicates (884 excluded) and not repeated-coordinate hotspots (90,638 further events excluded): 16,022,313 events, of which 16,005,748 have a location (99.90%). Hotspot events stay in `hourly.parquet` with `flag_hotspot`, and each cell reports `n_hotspot_events`, so depot / stuck-GPS cells can be drawn as such instead of looking like network dead zones (10 r7 cells contain hotspots).

**Resolutions.** Events are indexed at H3 r5 (avg edge ~8.5 km), r7 (~1.2 km) and r9 (~174 m); the three are one hierarchy. Occupied cells: 2,039 (r5), 25,295 (r7), 180,222 (r9). Cells absent from the tables have no data; they are not "no outage". Which resolution is shown at which zoom is a dashboard decision (section 3).

**Hour splitting** (`hourly.parquet`, 17,058,882 rows, 1.0587 rows per event). An event occupies [start, start + TotalDuration); one row is written per clock hour it touches, with `minutes_in_hour` (so a 23:50 -> 00:20 event gives 10 min in the 23:00 hour and 20 min in the 00:00 hour of the next day, and a 765-hour event gives 766 rows). `is_start_hour` is true for exactly one row per event, so counting events uses that row and summing minutes uses all rows. Events with no duration or a 0 s duration become one 0-minute row. TotalDuration is used rather than end - start because the two agree for all but 5 rows, and 107 events have no end. Unit tests cover midnight crossing, an event ending exactly on the hour, zero/missing duration, a 49-hour event and the duplicate/hotspot filters.

**Cell tables** (`cells_r5/r7/r9.parquet`; `h3` = hex string, `h3_int` = int64, `lat`/`lon` = cell centre): `event_count`, `outage_minutes` (total duration), `median_duration_s`, `p90_duration_s`, `distinct_active_days`, `first_seen`/`last_seen`, `share_<segment_class>` for the 5 classes, `anomaly_share` (any anomaly flag), `end_fallback_share` (events positioned by their end point because the start was missing), `n_hotspot_events` and `confidence`.

**Confidence thresholds** (`CONF_HIGH` = 30 events and 10 distinct days; `CONF_MEDIUM` = 10 events and 3 distinct days; otherwise `sparse`). Distinct days are required because events of the same day in the same cell are probably the same vehicle passing (assumption; there is no vehicle id), so days are the closer proxy for independent observations. Result:

| res | high | medium | sparse |
|---|---|---|---|
| r5 | 1,543 cells (75.7%), 100.0% of events | 231 (11.3%), 0.0% | 265 (13.0%), 0.0% |
| r7 | 10,220 (40.4%), 99.2% | 4,809 (19.0%), 0.5% | 10,266 (40.6%), 0.2% |
| r9 | 41,819 (23.2%), 94.8% | 29,041 (16.1%), 3.1% | 109,362 (60.7%), 2.1% |

Median cell: r7 has 17 events over 11 days; r9 has 5 events over 5 days. At r9 most cells are sparse (60.7%) while 94.8% of events sit in high-confidence cells, so r9 must show confidence explicitly.

**Other tables.** `cell_daily_r7.parquet` (1,166,308 rows): one row per (r7 cell, day with a file) that has events or spill-over outage minutes, with `n_events`, `outage_minutes` (hour-split, so attributed to the day the outage actually happened), `median_duration_s`, class counts and `share_of_day_events` (the cell's share of that day's located analysis events). It is sparse: a missing (cell, day) pair on a day with a file means no event, never "no data". `segments.parquet` (2,057,786 rows): start -> end coordinates, duration, displacement and speed of every `mobile_long` event (analysis set).

**Tables for the linked views** (`build_timeline_hourly`, `build_cell_hour`).
- `timeline_hourly.parquet` (8,016 rows = 24 x 334 days with a file): per clock hour, `n_events` (events counted at their *start* hour), `n_unlocated`, `n_anomalous`, one count per segment class (`n_stationary`, `n_mobile_brief`, `n_mobile_long`, `n_unknown`; the five classes sum to the 16,022,313 events), `outage_minutes` (time actually spent below 30% inside that hour, from the hour-split table). Hours with no event are explicit rows with 0; hours of the 62 days without a file have **no row**, which is how the dashboard tells "no events" from "no data". Reconciliation (printed by `src.aggregate`): events 16,022,313, unlocated 16,565 and outage minutes 56,572,123.1 equal the `daily` totals.
- `cell_hour_r7.parquet` (8,876,179 rows, 32 MB): per (r7 cell, start hour, class code) the number of events and the sum of their durations; the class code is `segment_class index x 6 + duration_class index` (30 codes, the sixth duration value is "no duration", 107 events). It is sorted by hour so that a time window is a contiguous slice. Its totals equal `cells_r7` (16,005,748 located events; 56,542,233 outage minutes). It lets the map be re-aggregated for any time range x weekday-hour x segment-class x duration-class selection without touching the 16 M event rows.
- `anomalies.parquet` (38,866 rows): the located events of `segment_class = anomalous` (the map layer) with the *first* rule that fired (priority order of `ANOMALY_POINT_FLAGS`) and `n_flags`. Primary rule: `speed_gt_max` 38,860, `outside_bbox` 4, `duration_mismatch` 1, `end_before_start` 1 (the other 8 anomalous events have no usable position, so they cannot be drawn). There is no equivalent table at r9 (it would be about 7x larger), so filtered maps are limited to r5/r7.

### 2.5 Missing days/months and fleet-activity normalization
- `coverage_calendar.parquet` has one row per day from 2023-03-01 to 2024-03-30 (396 days): 334 with a file, 62 without (all of October and November 2023, plus 2023-12-15).
- `daily.parquet` has the same 396 rows. For the 62 days without a file every measure (`n_events`, `outage_minutes`, located counts, ...) is NaN, not 0 (checked: 62 NaN). Outage minutes from long events that started earlier are attributed to the days they cover when those days have a file.
- `n_events_located` / `n_events_unlocated` / `located_share` (overall 99.90% located), `n_hotspot_events`, `n_duplicate_rows`, `n_anomalous_events`, `n_cells_r7` and `top_cell_share` (largest r7 cell's share of the day) are kept per day.
- Normalization for comparing periods: `activity_index` = the day's events / median events of the same weekday over all days with a file (1.0 = typical). Its median is 1.000; 15 days fall below 0.5: 2023-12-09 to 12-14 and 12-16 (14 to 1,376 events; the December collection hole) and 2023-04-22, 05-01, 06-28, 06-29, 07-05, 07-19, 09-28, 2024-01-01 (3,996 to 12,005 events; holidays or collection issues, not explained by the data). `cell_daily_r7.share_of_day_events` expresses each cell relative to the day's own volume, so comparisons between days do not just follow fleet activity. Both are descriptive normalizations of volume; they do not recover the vehicle count.
- Days with partial coverage (2023-12-09 to 12-14, 12-16 and 12-17) are included in these tables with their low counts; the dashboard has to mark them.

## 3. Graphical & UX choices

_Status: map, header, linked views, period comparison, layers and filters, the inspector and the stationary-vs-mobile chart are built (`dashboard/app.py`, `charts.py`, `query.py`, `inspector.py`)._

### 3.1 Encodings (frequency vs duration)
- **Marks.** H3 hexagons from the precomputed cell tables, so a hexagon holds many events and nothing is overplotted. Neighbouring hexagons are separated by a 0.4 px white outline.
- **Colour = two variables at once** (3x3 bivariate scale). Columns: number of events in the cell (lightness, light to dark). Rows: mean outage duration of its events (hue: blue = short, neutral = medium, orange = long). Both are classed into tertiles of their log10 value, computed per resolution over all drawn cells, so each class holds about a third of the cells and a few very busy cells (the busiest r5 cell holds 1,490,631 events, the median one 228) cannot flatten the rest of the scale. The class boundaries are printed in the legend, e.g. at r5: events <= 75 / 75-796 / > 796 and mean duration <= 3 min 37 s / 3 min 37 s-5 min 34 s / > 5 min 34 s.
- **Legend.** A 3x3 grid of swatches with both axes labelled, the numeric class boundaries of the current resolution, the confidence key and two non-colour keys (no hexagon = UNKNOWN; black dot = excluded depot/stuck-GPS point). It is redrawn when the resolution changes.
- **Resolution.** Auto by zoom (r5 below zoom 5.8, r7 up to 8.0, r9 beyond), or fixed r5 / r7 / r9. Only hexagons inside the viewport are sent for r7/r9; if a view would need more than 30,000 hexagons a coarser resolution is drawn instead and the status line says so.
- **Hover** shows the cell id, event count, outage hours, mean / median / p90 duration, distinct active days, confidence, the anomalous share and the share of events positioned from their end point.

### 3.2 Colorblind-safe palettes & bivariate scales
- The common Stevens purple-blue bivariate scale was tried first and rejected: its worst pair (#be64ac vs #5698b9) is only DeltaE 2.2 apart for a deuteranope (OKLab x 100, validator `--pairs all`). The palette used instead was found by a search over lightness / hue / chroma (blue, neutral, orange on the duration axis; lightness on the count axis); the pair blue-orange stays separable under red-green colour blindness.
- Safety check (simulated protanopia, deuteranopia, tritanopia, Machado matrices; tests `tests/test_dashboard_viz.py`). Minimum DeltaE between **neighbouring classes**: normal 5.5, protan 4.8, deutan 5.3, tritan 5.3. Minimum DeltaE between the **short and long** duration class in the same count column: 11.3 / 10.1 / 10.8 / 10.4. Lightness falls by more than 0.12 (OKLab L) per count step in every row, so the count axis does not depend on hue at all.
- Limits, stated plainly: neighbouring classes sit in the 6-8 "floor" band of the generic categorical rule and below it for protanopia (4.8), and an all-pairs test would fail (the pale corner classes are near-white by construction). The secondary encodings are the printed class boundaries, the hover values, and the faded rendering of low-confidence cells. The map is not meant to be read by colour alone.

### 3.3 Missing data vs healthy coverage
- A permanent amber banner above everything: "Only <30% signal events are logged. Empty areas are UNKNOWN (good coverage or no traffic), not healthy."
- No hexagon is drawn where no event was logged: the empty space around the fleet's roads is deliberately left as plain basemap (see `docs/figures/dashboard_overview.png`: the logged events trace the road network). The legend has a dashed empty swatch labelled "no hexagon = UNKNOWN, not healthy". No colour on the scale means "healthy".
- **Confidence by transparency:** high 88% opacity, medium 55%, sparse 22% (thresholds in section 2.4); legend entries show each level. Sparse cells are drawn first, so solid cells sit on top.
- **Unlocated events** are never silently dropped: the KPI row and a note under the map state "16,565 events (0.10%) have no location and are not on the map"; a second sentence states that another 3,368,262 events (21.0%) have no start coordinate and are drawn at their end point (hover shows the per-cell share).
- **Days without a file** are shown as "334 / 396 days with data" with the sub-line "62 days have no file (shown as no data, not 0)"; the daily table holds NaN, not 0, for them.
- Depot / stuck-GPS coordinates are excluded from cell counts and drawn as black dots so they cannot be mistaken for dead zones.
- **Start-up.** The dashboard loads about 16 MB of Parquet (cells and daily tables, no raw data): ready in about 5.5 s (HTTP responding at 6-7 s) on the development machine, measured over 3 runs. Hexagon outlines are built once per resolution in the background after start, so the first r5 view is immediate and a view of 10,000 hexagons is built in about 30 ms and serialised in about 60 ms.

### 3.4 Linked views and cross-filtering
One selection lives in a `dcc.Store` and every view reads it: a **time range** (hour precision) and a set of **weekday x hour cells**. The map, the KPI row, both timeline charts, the calendar and the weekday x hour grid are all recomputed from it (`dashboard/query.py`, numpy over the precomputed tables above; all five views update in about 60 ms, a first uncached filtered map in 0.1-1.6 s on the development machine, then cached).
- **Timeline.** A full-history strip (daily events) to brush a range, and a detail chart under it with two stacked panels, events and outage minutes, on one shared time axis (no dual axis). Brushing either chart sets the range; brushing the detail drills down. The detail is daily, and switches to **hourly bars when the range is <= 72 hours** (`TIMELINE_HOURLY_MAX_HOURS`), so the selection can go down to a single hour. Selections snap outward to whole days (or hours in hourly mode). Friday/Saturday bars are lighter: the weekend dip is shown, not hidden.
- **Missing data on the timelines.** Days (or hours) without a file are drawn as **hatched grey bars**, a separate trace named "no data" with its own tooltip ("no data (no file)"); gaps of 5 days or more also get a "no data" label (all of Oct-Nov 2023 reads as one labelled hatched block; 2023-12-15 is a single hatched bar).
- **Calendar heatmap.** Days x weeks, Sunday-first rows. Metric selectable: events, outage minutes, mean outage per event, or events relative to the typical day of the same weekday. The first and the last are fleet-volume measures; "mean outage per event" and "vs typical" are the ones that do not simply follow the fleet. Missing days are a separate flat grey layer (never on the colour scale) with the tooltip "no data: no file for this day (not zero events)" and a "no data" label on long gaps. A brushed range is outlined and the rest dimmed.
- **Weekday x hour.** Mean events per observed hour (sum divided by the number of hours with data in that cell, so missing days are not counted as zeros), or each hour's share of its weekday's events (removes the weekday volume difference so the intraday shape of Friday/Saturday can be compared with the other days). It is computed over the selected time range, and selecting cells (box or click, shift to add) filters the other views. Days with no data in a cell leave it blank.
- **Hours filter on the other views.** With a weekday-hour selection the timelines and calendar plot only the selected hours of each day, KPIs and the map count only events starting in those hours.
- **KPIs inside the selection.** Events, outage hours, % unlocated, % anomalous, days with data / days in range. A selection that contains no data at all says so ("No data in this selection ... unknown, not zero events") and the map draws nothing.
- **Confidence inside a selection.** The thresholds of section 2.4 are kept for events; the distinct-day threshold cannot exceed what the window offers, so it is capped at 30% (high) / 10% (medium) of the window's days with data (`WINDOW_CONF_DAYS_FRAC`). A 1-day window therefore asks for 30 events in the cell that day; short selections show many faded cells, which is the correct reading (thin evidence). Colour-class breaks are recomputed on the selection (the legend says so), hover shows count, outage hours, mean duration, active days and confidence (median/p90 are not available per window).
- **Limits.** Filtered maps are r5/r7 only (r9 request falls back to r7 with a note). Events are attributed to their start hour/cell; the timeline's outage minutes use the hour-split table, so for a one-hour window the outage minutes include events that started earlier while the event count does not.

### 3.5 Period comparison (A vs B)
- **Why shares.** Raw counts follow fleet activity: in the default comparison (March 2023 vs March 2024, 30 days with data each) there were 1,639,615 events in A and 1,435,689 in B, 12.2% fewer per day with data (54,654 vs 47,977), so almost every hexagon would look "better" in B for reasons that have nothing to do with coverage. Each hexagon is therefore coloured by its **share of its own period's located events** (cell events / all located events of the period; with the weekday-hour filter applied to both periods) and by `log2(shareB / shareA)`, binned into 7 classes (breaks at +/-0.5, +/-1, +/-2). A uniform change in fleet volume gives exactly 0 everywhere (unit test `test_compare_shares_are_normalised`). The legend and a (i) tooltip on the legend, the control bar and the map explain this.
- **Small counts.** `CMP_PSEUDO_EVENTS = 5` events are added to each side before the ratio, and hexagons with fewer than `CMP_MIN_EVENTS = 30` events in A+B are **not coloured** (counted in the status line: 653 of 1,769 hexagons at r5 for the default periods); they are unknown, not "unchanged".
- **Reading it.** Share is relative: a hexagon can gain share because the others lost events. It shows where the logged problem moved, not whether absolute coverage improved. The KPI row in this mode shows A and B side by side with the change, using per-day values (events and outage hours per day with data, mean outage per event) so unequal periods stay comparable; for the default periods the mean outage per event is 3.5 min in both (-0.1%). The weekday x hour grid shows the change in share of the period's events per cell (B - A, percentage points).
- **Choosing the periods.** Two date pickers, or brush a range on a timeline and press "A <- brushed range" / "B <- brushed range"; both periods are outlined on the timelines and the calendar.
- **Palette.** Diverging purple (share fell in B) - light grey (about the same) - green (share rose in B). ColorBrewer's PRGn failed our check for the pale middle classes (DeltaE 2.3 between neighbours under tritanopia), so the seven steps were found by search with lightness strictly rising to the grey middle class: minimum DeltaE between neighbouring classes 12.4 normal, 12.2 protan, 12.2 deutan, 12.2 tritan (test `test_diverging_palette_is_cvd_separable`), and the middle grey is at least 6 DeltaE away from the basemap. Purple/green is distinct from the orange/blue of the bivariate map, so the two modes are not confused.

### 3.6 Map layers and filters
- **Layers** (checkboxes): hexagons; *mobile_long* start -> end lines; anomaly points. They can be combined; with hexagons off only the other layers and the black depot dots remain.
- **Lines.** The 2,057,786 `mobile_long` segments are far too many to draw, so a fixed random sample of at most 4,000 of those inside the (padded) view is drawn, in neutral grey -> black by duration (5-10 / 10-20 / 20-30 / 30-60 / > 60 min). The legend prints how many exist in view and how many are drawn (in an Algiers-sized view: 437,371 in view, 4,000 drawn), so the density of the lines is never read as the real density. The sample is shuffled once with a fixed seed, so it stays stable while panning. A neutral ramp is deliberate: blue/orange already mean short/long on the hexagons and orange is the anomaly colour. The lines follow the time range, hours and duration-class filters.
- **Anomaly points** are coloured by the first rule that fired (categorical, Okabe-Ito based; minimum DeltaE between any two colours 9.6 over normal/protan/deutan/tritan, test `test_categorical_colours_cvd_safe`) and listed in the legend with their counts in view. Almost all are `speed_gt_max` (38,860 of 38,866 located), so the rarer rules get larger markers. They are placed at the event's position, which for a speed anomaly is the suspect one (median start-to-end displacement 337 km, section 2.3): a point shows *where the GPS claimed to be*, not a dead zone. 96.5% of them (37,507) start between 2023-12-17 and 2023-12-24, i.e. right after the December collection hole (section 2.5).
- **Filters.** Segment class (5), duration class (5 + "no duration"), "Hide anomalous" (removes the anomalous class from everything) and "Show sparse cells" (off removes the faded sparse hexagons; the status line then gives the number of hexagons actually drawn). Class filters are applied *before* aggregation: the hexagons are rebuilt from `cell_hour_r7` so counts, mean duration, colour breaks and confidence all describe only the events that pass the filter. The class filters also apply to the lines, the inspector and its event table, and in compare mode to both periods. KPIs, timelines and calendar always count every class (a tooltip next to the filters says so); the stationary-vs-mobile chart shows all classes by definition.
- **Limit.** Like the time filters, class-filtered hexagons are r5/r7 only (no per-cell-hour table exists at r9).

### 3.7 Inspector
Clicking a hexagon (any resolution) or a black depot dot opens the inspector under the map. It follows the current time range, weekday-hours and class filters (in compare mode: periods A and B together) and says so in a scope line.
- **Numbers**: events, outage hours, mean / median / p90 duration, distinct active days with first and last date, share of events positioned from their end point, and the cell's **confidence**: the full-history label with its counts, or, inside a selection, the label recomputed with the window thresholds of section 3.4.
- **Charts**: duration histogram (log axis, 4 bins per decade, dotted lines at the duration-class edges), segment-class breakdown (bars coloured as in the stationary-vs-mobile chart, tooltips explain each class) and the **anomaly flags** that fired on the cell's events with their meaning (flags are not exclusive).
- **Event table**: all events of the scope ordered by event id, 12 per page, server-side paging (`dash_table.DataTable`, `page_action="custom"`): the first page and the summary are computed by DuckDB on `events.parquet` when you click (about 1.5 s for a 97,536-event r7 cell, 0.2 s per further page on the development machine). Columns: event id, start, duration, segment class, duration class, start-to-end distance, implied speed, which coordinate positioned it (start or end) and the anomaly flags. Anomalous rows are tinted.
- **Depot explanation.** If the hexagon contains a repeated-coordinate hotspot a warning says so and gives, per coordinate: number of events, number of distinct days, the share with start = end, and the median outage, with the reasoning that a real dead zone does not return the identical coordinate to the metre, with the vehicle stationary, on that many days. Those events are excluded from the numbers on the panel, exactly as from the hexagon colour. Clicking the black dot itself opens the same explanation with that coordinate's own events (e.g. 2,692 events on 92 days, 99.9% start = end at (6.00764, 33.00792)).
- Counts reconcile with the cell tables: for a cell of the full history the inspector's event count, class counts and active days equal the row of `cells_r7` (tests `test_inspector_reconciles_with_cell_table`, `test_inspector_hotspot_explanation_data`).
- **Limit.** The inspector scans `events.parquet`, so it needs the file at run time (the map, KPIs and charts do not); without it clicking shows an error in the callback only.

### 3.8 Stationary vs mobile events over time
Stacked bars of the five segment classes over the selected range (daily, hourly for <= 72 h, hatched no-data days), as **shares** (default) or counts, following the time and weekday-hour selection. The share view removes fleet volume: a change there is a change in the *kind* of event, not in how many vehicles were out. Over the whole history the classes are stationary 35.8%, mobile brief 30.0%, mobile long 12.8%, unknown 21.1%, anomalous 0.24%. On the 324 days with more than 5,000 events the daily stationary share stays between 25.4% and 40.0% (median 35.6%) and shows no visible trend in the chart. The exceptions are the December collection hole (days with 14 to 1,376 events, where shares are meaningless) and the anomalous share, about 10% of the day's events on 2023-12-17 and 9% on 12-18 against a typical 0.1%, described in 3.6.

## 4. Predictive analytics
_TODO_
