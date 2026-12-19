# REPORT: HAICK 2026 GSM Spatio-Temporal Visualization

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
Two steps turn the 334 CSV files into one cleaned event table: `python -m src.ingest` (about 8 min) and
`python -m src.preprocess` (about 21 min). **Nothing is deleted**: every raw row stays in `events.parquet` and gets
boolean `flag_*` columns, and each downstream table states which flags it excludes. All thresholds are in `src/config.py`.

### 2.1 Parsing & cleaning (delimiter, encoding, decimals, dates)
- **Files.** The folder name gives the month and year (French month names, accents ignored), the file name the day.
  334 files, 0 warnings (no unparseable name, no name/folder mismatch, no two files for the same day). Missing days are
  listed in `coverage_calendar.parquet` (62 days, section 2.5).
- **Encoding.** Files are read as `utf-8-sig` with a `cp1252` fallback; all 334 decode as UTF-8 (150 of them start with
  a byte-order mark).
- **Header, delimiter, decimals.** The header row is found by its first column name (`EventDescription`), so Excel title
  rows would be skipped; none of the 334 files has any. The delimiter is detected per file from the header: `,` in 184
  files, `;` in 150. A decimal comma is looked for in `;` files; all 334 use a decimal point. Two schemas exist: 332 files
  with the 9 documented columns and 2 with an extra `EventType` (kept, unused).
- **Dates.** Parsed with the explicit format `%d/%m/%Y %H:%M:%S` (day first, confirmed in section 1): 0 start dates and
  0 non-null end dates fail. `TotalDuration` is parsed as `H:MM:SS` with hours allowed beyond 24 (0 failures).
- **Coordinates.** `"lon , lat"` strings are read first number first (longitude), accepting `,` or `;` between the
  numbers, a decimal comma and scientific notation (Excel writes e.g. `8E-05`): 0 non-null values fail. If a pair falls
  outside a rough Algeria box (lon -8.7 to 12.0, lat 19.0 to 37.2) but the swapped pair falls inside, it is swapped and
  flagged (0 rows needed it).
- **Location of an event.** The start position if valid, otherwise the end position, otherwise none: 12,710,639 rows
  (78.88%) by start, 3,386,631 (21.02%) by end, 16,565 (0.10%) without a location. Falling back to the end point keeps
  the long outages, whose start is missing far more often (section 1); `loc_source` records the choice, and the map
  hover and the inspector show the share positioned from the end point.
- **Derived fields.** Start-to-end displacement (haversine), implied speed (displacement / max(duration, 1 s)), H3 cells
  at r5, r7 and r9, duration class (< 1 min, 1-5 min, 5-30 min, 30 min-2 h, > 2 h) and segment class (section 2.3).
- **EventValue** is kept as a number but used nowhere in the core views (section 1); 0 rows reach 30%.

### 2.2 Midnight / multi-day events and cross-file duplicates
- **Which file holds an event.** The start date equals the file date for all 16,113,835 rows (0 exceptions, checked by
  `src.preprocess`): a file holds the events that *start* that day, and an event that continues after midnight is not
  repeated in the next file. Cross-file duplicates therefore cannot occur, and none was found.
- **Midnight and multi-day events.** 2,500 events cross midnight, 44 span three calendar days or more, the longest
  lasts 765 hours (about 32 days). Their duration is `TotalDuration`; it disagrees with end - start only in a handful of
  rows (flagged in section 2.3: 3 with the end before the start, 2 more than 60 s apart). For time charts the event is **split by clock hour**
  (`hourly.parquet`, section 2.4): its outage minutes go to the hours and days it actually covers, while it is counted
  once, at its start hour. A 765-hour event thus adds minutes to every day it spans but one event to its first day.
- **Open events.** 107 events have no end and no duration (`flag_open_event`): they count as events but have no
  duration, no hour split beyond their start hour and no duration class.
- **Duplicates.** A row is a duplicate when start, end, both coordinates, duration and EventValue are all identical to
  an earlier row (`flag_duplicate`, the first copy is kept): 884 rows (0.005%), all inside a single file. Timestamps alone
  are not enough: 162,231 rows share only their start and end times with another row, which is normal for a fleet in
  which different vehicles lose signal at the same moment (section 1).

### 2.3 GPS anomaly rules
Each rule is a flag; counts are rows of `events.parquet` (16,113,835).

| flag | rule | rows |
|---|---|---|
| `flag_speed_gt_max` | implied speed above 200 km/h (`MAX_SPEED_KMH`) | 38,997 |
| `flag_outside_bbox` | a coordinate outside Algeria and not fixable by swapping | 12 |
| `flag_end_before_start` | end timestamp before the start | 3 |
| `flag_duration_mismatch` | abs(TotalDuration - (end - start)) above 60 s | 2 |
| `flag_zero_coords` | a (0, 0) coordinate | 0 |
| `flag_swapped_latlon` | latitude first, fixed by swapping | 0 |
| `flag_value_ge_30` | EventValue of 30 or more (contradicts the trigger) | 0 |
| `flag_missing_coords` | start or end coordinate missing (informative, not an error) | 3,403,491 |
| `flag_no_location` | no usable coordinate at all | 16,565 |

- **Why 200 km/h.** Among events with both coordinates the implied speed has median 13.5 km/h, p90 52.5, p99 107 and
  p99.9 11,048 km/h. 200 km/h is above any plausible road speed, and the tail beyond it consists of position jumps of
  tens of kilometres in seconds (section 4.2 lists the most extreme). Durations shorter than 1 s are counted as 1 s.
- **Anomalous events.** An event with any of the first six flags gets `segment_class = anomalous`: 39,012 rows (0.24%).
  They stay in the counts (each cell reports its `anomaly_share`), are drawn as white rings on their own layer, and
  "Hide anomalous" removes them from every view (section 3.6).
- **Segment classes** (`segment_class`, priority order): anomalous; else `unknown` if displacement or duration is missing
  (3,403,489 rows, 21.12%); else `stationary` if start and end are less than 250 m apart (`STATIONARY_MAX_M`; 5,813,672,
  36.08%); else `mobile_brief` if the drop lasted less than 5 min (`MOBILE_BRIEF_MAX_S`; 4,799,814, 29.79%); else
  `mobile_long` (2,057,848, 12.77%). The median displacement is 301 m, so 250 m separates "did not move" from movement
  while tolerating GPS jitter. (Shares over the analysis set of section 2.4 differ slightly: 35.8 / 30.0 / 12.8 / 21.1 /
  0.24%.)
- **Repeated-coordinate hotspots (depots, stuck GPS).** A coordinate rounded to 5 decimals (about 1 m) is a hotspot when
  it has at least 1,000 events (`HOTSPOT_MIN_EVENTS`), is seen on at least 30 distinct days (`HOTSPOT_MIN_DAYS`) and has
  start and end less than 1 m apart in at least 90% of its events (`HOTSPOT_MIN_STUCK_SHARE`). 11 coordinates
  qualify, the same 11 stuck coordinates as in section 1 (2,692 to 15,080 events, 55 to 306 days, 99.3 to 100% stuck; no
  other coordinate reaches 1,000 events), 90,638 events in all (`flag_hotspot`, list in `hotspots.parquet`). A real
  dead zone does not return the same coordinate to the metre, with the vehicle not moving, on that many days. These
  events are excluded from the analysis set and drawn as white depot dots.
### 2.4 H3 resolutions & aggregation choices
`python -m src.aggregate` (about 30 s) reads `events.parquet` and writes the files the dashboard will use. Reconciliation checks run at the end of every run and all pass: hourly rows flagged as an event's start hour = 16,112,951 = non-duplicate events; hourly minutes 56,876,332.0 vs sum of durations 56,876,331.9 min; each cell table sums to the 16,005,748 located analysis events.

**Analysis set.** Cell, daily, cell-day and segment tables use events that are not duplicates (884 excluded) and not repeated-coordinate hotspots (90,638 further events excluded): 16,022,313 events, of which 16,005,748 have a location (99.90%). Hotspot events stay in `hourly.parquet` with `flag_hotspot`, and each cell reports `n_hotspot_events`, so depot / stuck-GPS cells can be drawn as such instead of looking like network dead zones (10 r7 cells contain hotspots).

**Resolutions.** Events are indexed at H3 r5 (avg edge ~8.5 km), r7 (~1.2 km) and r9 (~174 m); the three are one hierarchy. Occupied cells: 2,039 (r5), 25,295 (r7), 180,222 (r9). For the map's intermediate zoom levels, `src.aggregate` also derives r6 (7,842 cells) and r8 (70,007 cells) from each event's r9 parent. Cells absent from the tables have no data; they are not "no outage". Which resolution is shown at which zoom is a dashboard decision (section 3).

**Hour splitting** (`hourly.parquet`, 17,058,882 rows, 1.0587 rows per event). An event occupies [start, start + TotalDuration); one row is written per clock hour it touches, with `minutes_in_hour` (so a 23:50 -> 00:20 event gives 10 min in the 23:00 hour and 20 min in the 00:00 hour of the next day, and a 765-hour event gives 766 rows). `is_start_hour` is true for exactly one row per event, so counting events uses that row and summing minutes uses all rows. Events with no duration or a 0 s duration become one 0-minute row. TotalDuration is used rather than end - start because the two agree for all but 5 rows, and 107 events have no end. Unit tests cover midnight crossing, an event ending exactly on the hour, zero/missing duration, a 49-hour event and the duplicate/hotspot filters.

**Cell tables** (`cells_r5.parquet` ... `cells_r9.parquet`; `h3` = hex string, `h3_int` = int64, `lat`/`lon` = cell centre): `event_count`, `outage_minutes` (total duration), `median_duration_s`, `p90_duration_s`, `distinct_active_days`, `first_seen`/`last_seen`, `share_<segment_class>` for the 5 classes, `anomaly_share` (any anomaly flag), `end_fallback_share` (events positioned by their end point because the start was missing), `n_hotspot_events` and `confidence`.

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
- **Partial days** (`src/time_stats.py` -> `day_quality.parquet`): a day *with* a file whose raw rows are below
  `PARTIAL_DAY_FRAC` = 20% of the median raw rows of the same weekday (over the 334 days with a file). 14 days: the
  December collection hole (2023-12-09 to 12-14 and 12-16: 14 to 1,378 rows, 0.0-5.8% of a typical day) and 7 public
  holidays (2023-05-01, 06-28, 06-29, 07-05, 07-19, 09-28, 2024-01-01: 4,037 to 12,184 rows, 6.1-18.5%). They are the
  same 14 days as `activity_index` < 0.2. 2023-12-17 (about half a day) is not partial. A partial day is not "no data":
  it is drawn with a lighter hatch and its events still count in totals, but it is left out of every baseline (the
  7-day rolling mean, "vs typical day", surge detection, the weekday x hour averages) and of period comparisons, because
  one near-empty Wednesday would drag every "typical Wednesday" down.
- **Event durations per day / per hour** (`duration_daily.parquet`, 334 rows; `duration_hourly.parquet`, 7,910 rows):
  number of events with a duration, sum, mean and p25 / p50 / p75 of `TotalDuration`, by the day / clock hour of the
  event's start, same event set as the timelines. Quantiles cannot be summed from hourly totals, so they are computed
  from `events.parquet`. Reconciliation (printed by the step): 16,022,206 events = `daily.n_events` 16,022,313 minus the
  107 events without a duration. The step takes about 8 s and does not touch the outputs of `src.aggregate`.

## 3. Graphical & UX choices

_Status: built (`dashboard/app.py`, `charts.py`, `query.py`, `inspector.py`, `geo.py`, `viz.py`, `assets/style.css`). Screenshots in `docs/figures/`._

### 3.1 Encodings (one metric at a time)
- **Marks.** H3 hexagons from the precomputed cell tables, so a hexagon holds many events and nothing is overplotted. Neighbouring hexagons are separated by a 0.5 px near-black outline (#101010) on the dark basemap (Carto Dark Matter).
- **Colour = one metric**, chosen in the sidebar: **total outage time** (default: the sum of the cell's outage durations, i.e. events x mean duration, the quantity a dead zone costs), events, mean outage duration, or events per active day (events / distinct days with an event: separates a busy cell from a bad one). One legend at a time.
- **Scale.** 7 classes of equal width on a **log10** scale between the minimum and the **99th percentile** of the filled cells of the current resolution (the top class also holds everything above it, so a few extreme cells cannot compress the scale). The edges are computed on the whole table of the resolution, not on the cells in view, so colours do not change while panning; inside a time / hour / class selection they are recomputed on the selection. Example, total outage at r5: 0.03 h to >= 8,182 h; at r7: 0.02 h to >= 1,191 h. The legend prints the minimum and the clip value; its "?" popover lists all 7 class ranges.
- **Advanced: bivariate.** Events x mean duration on a 3x3 scale is kept as an option under "Advanced" (tertiles of log10 values per resolution, as before), with a lightness-ordered purple-orange palette (section 3.2).
- **Resolution.** Five levels of the same H3 hierarchy: r5 (~8.5 km), r6 (~3.2 km), r7 (~1.2 km), r8 (~461 m), r9 (~174 m); r6 and r8 are built from the r9 index of each event (7,842 and 70,007 occupied cells; every level sums to the same 16,005,748 located events). *Auto* picks the finest level whose hexagons are still at least 14 px wide on screen (`DASH_MIN_HEX_PX`). Zooming in therefore switches to smaller hexagons, which keeps them roughly the same size on screen (14-37 px), instead of enlarging the same few hexagons into large blobs. At latitude 33° this gives r5 up to zoom 7, r6 at 7.5-8.5, r7 at 9-9.5, r8 at 10-11 and r9 from 12. A fixed level can be chosen under "Advanced". Only hexagons inside the viewport are sent for r6-r9; if a view would need more than 30,000 hexagons a coarser resolution is drawn and the status chip says so.
- **Hover** shows the cell id, outage hours, event count, mean / median / p90 duration, distinct active days, confidence, the anomalous share and the share of events positioned from their end point.

### 3.2 Colour-blind-safe palettes
All palettes were checked by simulating protanopia, deuteranopia and tritanopia (Machado et al. 2009 matrices, severity 1) and measuring OKLab distance x 100 (DeltaE); the checks are unit tests (`tests/test_redesign.py`, `tests/test_dashboard_viz.py`, `tests/test_linked_views.py`, `tests/test_layers_inspector.py`), so a palette change that breaks them fails the build.

| Palette | Use | Min DeltaE between neighbouring classes: normal / protan / deutan / tritan |
|---|---|---|
| Sequential, 7 classes (`SEQ7`) | default map | 10.9 / 8.7 / 9.4 / 8.7 |
| Bivariate 3x3 (`PALETTE`) | "Advanced" map | 11.7 / 9.5 / 11.2 / 9.8 (purple-only vs orange-only classes: 12.6 / 12.4 / 12.8 / 9.5) |
| Diverging, 7 classes (`DIVERGING`) | compare mode, calendar "vs typical day", horizon chart | 9.5 / 9.5 / 9.4 / 8.3 (same step teal vs red-orange: 17.5 / 9.2 / 9.7 / 21.2) |
| Segment classes (`SEG_COLORS`) | stationary vs mobile, inspector | min over all pairs 9.9 in all four modes |

- **Sequential = matplotlib "inferno"**, perceptually uniform, sampled from t = 0.32 to 0.98. The near-black start of inferno is cut: on a dark basemap it would disappear, and the lowest class must still read as "a few events here", not as background. OKLab lightness of the 7 classes: 0.40, 0.49, 0.57, 0.66, 0.75, 0.85, 0.96 against 0.20 for the basemap land, so brighter = more and the ordering survives any colour-vision deficiency. The fill contains **no blue** (reads as "healthy / water") and **no grey** (reads as "no data"); a test checks every fill colour has OKLCH chroma >= 0.04 and a hue outside 200-265°.
- **Bivariate** (advanced): x = events grows towards purple, y = mean duration grows towards orange, and lightness rises with both (OKLab L from 0.36 for few/short to 0.80 for many/long), so "brighter = worse" still holds. Found by a random search in OKLCH maximising the minimum DeltaE over neighbours and over the mirror pairs (purple-only vs orange-only) in all four modes. The common Stevens purple-blue scale had been rejected earlier (worst pair DeltaE 2.2 for a deuteranope).
- **Diverging** (compare): teal = the cell's share of events fell in B (better), neutral dark grey (#363636, OKLCH chroma 0) = about the same, red-orange = rose (worse); lightness rises symmetrically from the middle, so a bigger change is a brighter hexagon. Teal vs red-orange separates on the blue-yellow axis that red-green colour blindness keeps (protan 9.2 between same-size changes of opposite sign).
- **Segment classes**: the three movement classes are ordered (stationary -> mobile < 5 min -> mobile >= 5 min), so
  they are three shades of one hue (OKLCH h = 265, lightness 0.48 / 0.66 / 0.85: more movement = brighter on the dark
  card), unknown is a neutral grey (#707070) and anomalous the same red as everywhere else (#ff6b4a). Found by a search
  over hue, lightness and chroma; the smallest DeltaE over all 10 pairs and the four modes is 9.9 (test
  `test_categorical_colours_cvd_safe`, plus `test_class_palette_is_one_hue_ordered`).
- Limits, stated plainly: the default 7-class scale meets the >= 8 target between neighbours in all four modes, but classes two steps apart are of course closer in hue than in a categorical palette; the printed class ranges, the hover values and the dead-zone list are the secondary encodings. The dataviz skill's categorical validator does not apply to a sequential ramp (its lightness band rejects any ramp, by design).

### 3.3 Missing data vs healthy coverage
- **"Why are some areas empty?"** An info chip in the header opens the explanation (it replaced the old full-width banner, which took a line of the projector screen): only drops below 30% are logged; no hexagon = unknown (good coverage or no vehicle passed), never healthy; outlined hexagons are uncertain; Oct-Nov 2023 and 15 Dec 2023 have no file; white dots are depots; and, recomputed for the current selection, "16,565 events (0.10%) have no location" plus "a further 3,368,262 events (21.0%) have no start coordinate and are drawn at their end point".
- No hexagon is drawn where no event was logged: the empty space around the fleet's roads is left as plain basemap. The one-line legend always carries "no hexagon = unknown", and no colour of the scale means "healthy".
- **Confidence: sparse = outline, not faded fill.** A fill, even a faint one, reads as a low value. Cells below the medium threshold (section 2.4) are drawn as a light outline with **no fill** ("uncertain"), medium cells with 62% fill opacity, high cells 90%. The legend key is "outline = sparse"; "Show sparse cells" (Data quality) removes them.
- **Days without a file**: the KPI "Days with data" shows "334 / 396" with "62 without a file: no data, not 0 · 14 partial"; the docked timeline shows them as a hatched "no data" band (section 3.4); the daily table holds NaN, not 0.
- **Partial days** (section 2.5) get a second, lighter hatch on every timeline and in the horizon chart, a dotted diagonal in the calendar, and a tooltip with the row count and its share of a typical day of that weekday. Three visual states therefore exist: no file (dark hatch), partial file (light hatch), data.
- Depot / stuck-GPS coordinates are excluded from cell counts and drawn as white dots so they cannot be mistaken for dead zones.
- **Start-up.** The dashboard loads about 16 MB of Parquet (cells and daily tables, no raw data) and is ready in about 5 s with warm disk caches on the development machine (12 s on the first start right after a full pipeline run, almost all of it importing Dash / pandas from a cold disk cache; reading our Parquet takes about 0.5 s and the ML outputs add about 0.1 s); hexagon outlines are built once per resolution in a background thread after start.

### 3.4 Linked views and cross-filtering
One selection lives in a `dcc.Store` and every view reads it: a **time range** (hour precision) and a set of **weekday x hour cells**. The map, the KPI row, both timeline charts, the calendar and the weekday x hour grid are all recomputed from it (`dashboard/query.py`, numpy over the precomputed tables above; all five views update in about 60 ms, a first uncached filtered map in 0.1-1.6 s on the development machine, then cached).
- **Timeline.** A full-history strip (daily events) is **docked under the map** and always visible: brushing it sets the range (it replaced the old time-range and hours pills; the current range and, when set, the weekday-hours appear as chips in its header with "Clear" buttons). Below the fold, a detail chart with two stacked panels on one shared time axis (no dual axis):
  - **Events per day** (bars) with a **7-day rolling mean** (`ROLLING_DAYS`): a trailing mean over the *usable* days of the window (a file and not partial), needing at least 4 of them (`ROLLING_MIN_DAYS`), otherwise the line has a gap. Missing days are skipped, never averaged in as zeros: the line stops at the Oct-Nov hole and through the December hole. With an hours selection only the selected weekdays count (and the minimum is scaled to them), otherwise every unselected weekday would enter the mean as a zero day. Over the full history the line exists on 323 of 396 days and runs between 40,706 and 63,262 events/day.
  - **Mean minutes per event** (line) with the **p25-p75 band** of event durations (from `duration_daily` / `duration_hourly`), which replaced "outage minutes per day". Minutes per day = events per day x minutes per event, so that panel mostly repeated the top one: it followed how many vehicles drove (exposure), not how long a drop lasts. Minutes per event does not depend on fleet size. On the usable days the daily mean is 3.27-8.43 min (median 3.54); the median daily band is 0.73-4.31 min, so durations are skewed (the mean sits near p75). With an hours selection the band is hidden for daily bars (quantiles exist for whole days and whole hours only, they cannot be re-aggregated).
  Brushing either chart sets the range; brushing the detail drills down. The detail is daily, and switches to **hourly bars when the range is <= 72 hours** (`TIMELINE_HOURLY_MAX_HOURS`), so the selection can go down to a single hour (then without the rolling mean, and with the band of each hour). Selections snap outward to whole days (or hours in hourly mode). Friday/Saturday bars are lighter: the weekend dip is shown, not hidden. Screenshot: `docs/figures/dashboard_time_detail.png`.
- **Missing data on the timelines.** Days (or hours) without a file are drawn as **hatched grey bars**, a separate trace named "no data" with its own tooltip ("no data (no file)"); gaps of 5 days or more also get a "no data" label (all of Oct-Nov 2023 reads as one labelled hatched block; 2023-12-15 is a single hatched bar). Partial days get a lighter, transparent hatch over their (small) bar, with the tooltip "partial day: N raw rows, x% of a typical <weekday> · left out of baselines and comparisons".
- **Calendar heatmap.** Days x weeks, Sunday-first rows. The **default metric is "vs typical day"**: the day's events divided by the median of the *same weekday* over the *previous 6 weeks* (`CAL_TYPICAL_WEEKS`; usable days only, at least 3 of them, else "no baseline"), the same past-only baseline as the surge step (it reuses `ml_surges.weekday_baseline`). It is drawn on the diverging palette of section 3.2, **centred at x1** on log2 of the ratio and saturating at x0.5 / x2: teal = fewer events than a typical day of that weekday, the dark neutral grey = typical, red-orange = more. Raw events per day mostly show how many vehicles drove (exposure): a Friday has about an eighth of a Sunday's events (8,145 vs 61,942 per file on average, section 1) whatever the network did. Dividing by the same weekday's recent median removes both the weekend effect and slow drift, so the colour says "unusual for this day of the week". 278 days have a ratio (the same 278 the surge step scores); 42 usable days have no baseline yet (the first 3 weeks and the weeks after the Oct-Nov gap, dotted outline). The median ratio is 0.999 and p5-p95 is 0.75-1.19; 18 days are at or below x0.8 and 8 at or above x1.25, and the six most extreme on each side are all Fridays or Saturdays (lowest Sat 22 Apr 2023 x0.26, the second day of Eid al-Fitr; highest Fri 15 Sep 2023 x1.50): weekend activity is the least regular. The other metrics (events, outage minutes, mean outage per event) stay available on the sequential scale (`docs/figures/dashboard_time_calendar_heat.png`, calendar and weekday x hour defaults). Missing days are dark cells with a grey diagonal ("no data: no file for this day (not zero events)", never on the colour scale, which matters because the diverging middle is itself a dark grey), partial days a light dotted diagonal, and long gaps a "no data" label. A brushed range is outlined and the rest dimmed.
- **Weekday x hour.** All 24 hours are labelled. The **default is each hour's share of that weekday's events** (mean events in the hour / mean events of the weekday, each row sums to 100%): Friday has about an eighth and Saturday about a third of a Sun-Thu day's events (section 1), so raw counts mostly showed exposure and hid the shape of the weekend. With the row normalisation the shapes can be compared: Sun-Thu peak at 10-11 h (11.4-11.6% of the day each) with 80.0-80.8% of events between 08 and 15 h, Saturday is close (73.6%), and Friday is a different day: 49.0% in 08-15 h, 31.5% in 17-21 h, a peak at 18 h (7.7%) and 10.4% between 22 and 05 h. The toggle **"Mean min / event"** shows the average duration of the events starting in each cell, also independent of fleet size: 3.4-3.5 min in working hours, 3.7-3.8 min in the evening and 4.2-5.8 min between 02 and 06 h; by weekday 3.5 min Sun-Thu, 3.78 Saturday, 4.04 Friday. The "i" explains the normalisation. Means are over the days with data in the selected range, partial days excluded (they would pull their weekday down); a cell without data is blank. Selecting cells (box or click, shift to add) filters the other views (`docs/figures/dashboard_time_heat_dur.png`: the minutes-per-event view).
- **Hours filter on the other views.** With a weekday-hour selection the timelines and calendar plot only the selected hours of each day, KPIs and the map count only events starting in those hours.
- **KPIs inside the selection.** Events and outage time, each with its share of the whole-history total ("9.1% of total" for a 33-day July-August brush), mean outage per event (with the whole-history 3.5 min next to it), % anomalous, days with data / days in range. With a segment- or duration-class filter on, events and outage come from the per-hour cell table and so count **located** events only (the card says so); for example only stationary events in that window: 509,652 events, 3.2% of the total. A selection that contains no data at all says so ("No data in this selection ... unknown, not zero events") and the map draws nothing.
- **Confidence inside a selection.** The thresholds of section 2.4 are kept for events; the distinct-day threshold cannot exceed what the window offers, so it is capped at 30% (high) / 10% (medium) of the window's days with data (`WINDOW_CONF_DAYS_FRAC`). A 1-day window therefore asks for 30 events in the cell that day; short selections show many outlined (sparse) cells, which is the correct reading (thin evidence). Colour-class breaks are recomputed on the selection (the legend says so), hover shows count, outage hours, mean duration, active days and confidence (median/p90 are not available per window).
- **Limits.** Filtered maps go down to r7 at most (r5-r7; an r8/r9 request falls back to r7 with a note). Events are attributed to their start hour/cell; outage minutes (KPI, calendar "Outage min") use the hour-split table, so for a one-hour window they include events that started earlier while the event count does not. Minutes per event in the detail chart and the weekday x hour grid use the full duration of the events *starting* in the bucket (`duration_*` tables), so they are not affected.

### 3.5 Period comparison (A vs B)
- **Period B is aligned to A by weekday, not by calendar date** (`CMP_ALIGN_WEEKDAY`). B's start moves to the nearest day with A's start weekday (at most 3 days; ties go earlier) and B takes A's length, so both periods contain exactly the same weekdays (test `test_period_b_is_aligned_to_a_by_weekday`); if that would leave the history it shifts by whole weeks. The sidebar says what was done ("B aligned to A by weekday: Wed 28 Feb 2024 -> Thu 28 Mar 2024 (picked Fri 01 Mar -> Sat 30 Mar)"), the timeline chips and the calendar outline show the aligned B, and the detail chart overlays A and B on "day k of the period", where day k of A and of B are the same weekday, so the weekend dips line up. Why: Friday and Saturday have far fewer vehicles. The default B as picked (Fri 1 - Sat 30 March 2024) holds 10 Friday/Saturday days against 8 in A (Wed 1 - Thu 30 March 2023), and that alone makes B look **12.2%** quieter per day (47,977 vs 54,654 events per day with data). Aligned, B (Wed 28 Feb - Thu 28 Mar 2024) has 51,686 events per day: **-5.4%**. More than half of the apparent drop was the weekday mix. Partial days are left out of both periods (KPIs, map shares, weekday x hour), so a holiday in one period does not count as a quiet day. Screenshots: `docs/figures/dashboard_compare.png` (map and KPIs with the aligned B) and `docs/figures/dashboard_time_compare.png` (the overlay).
- **Why shares.** Raw counts follow fleet activity: even after alignment B has 5.4% fewer events per day with data than A, so almost every hexagon would look "better" in B for reasons that have nothing to do with coverage. Each hexagon is therefore coloured by its **share of its own period's located events** (cell events / all located events of the period; with the weekday-hour filter applied to both periods) and by `log2(shareB / shareA)`, binned into 7 classes (breaks at +/-0.5, +/-1, +/-2). A uniform change in fleet volume gives exactly 0 everywhere (unit test `test_compare_shares_are_normalised`). The legend and a (i) tooltip on the legend, the control bar and the map explain this.
- **Small counts.** `CMP_PSEUDO_EVENTS = 5` events are added to each side before the ratio, and hexagons with fewer than `CMP_MIN_EVENTS = 30` events in A+B are **not coloured** (counted in the status line: 653 of 1,769 hexagons at r5 for the default periods); they are unknown, not "unchanged". The share map hardly depends on the alignment (546 hexagons beyond x1.4 either way with the aligned B, 555 with B as picked, same 653 not drawn), because shares already divide out the volume; the alignment matters for the per-day KPIs, the weekday x hour change grid and the detail overlay.
- **Reading it.** Share is relative: a hexagon can gain share because the others lost events. It shows where the logged problem moved, not whether absolute coverage improved. The KPI row in this mode shows A and B side by side with the change, using per-day values (events and outage hours per day with data, mean outage per event) so unequal periods stay comparable; for the default periods the mean outage per event is 3.5 min in both (-0.2%). The weekday x hour grid shows the change in share of the period's events per cell (B - A, percentage points).
- **Choosing the periods.** Two date pickers in the sidebar's "Compare periods" section (shown in compare mode), or brush a range on the timeline and press "A <- brushed range" / "B <- brushed range"; both periods are outlined on the timelines and the calendar.
- **Palette.** Diverging teal (share fell in B: better) - neutral dark grey (about the same) - red-orange (share rose: worse), section 3.2. ColorBrewer's PRGn had failed our check for its pale middle classes (DeltaE 2.3 between neighbours under tritanopia), and its pale middle would glow on a dark map; here the middle is dark and a bigger change is brighter. The legend reads "share fell · better" ... "rose · worse".

### 3.6 Map layers and filters
- **Layers** (sidebar): hexagons; *mobile_long* start -> end lines; anomaly points. They can be combined; with hexagons off only the other layers and the white depot dots remain.
- **Lines.** The 2,057,786 `mobile_long` segments are far too many to draw, so a fixed random sample of at most 4,000 of those inside the (padded) view is drawn, in neutral grey -> white by duration (5-10 / 10-20 / 20-30 / 30-60 / > 60 min; longer = brighter and thicker). The legend prints how many exist in view and how many are drawn (in an Algiers-sized view: 437,371 in view, 4,000 drawn), so the density of the lines is never read as the real density. The sample is shuffled once with a fixed seed, so it stays stable while panning. A neutral ramp is deliberate: the inferno fill already uses every warm hue, and lines are not hexagons. The lines follow the time range, hours and duration-class filters.
- **Anomaly points** use **one marker style, a white ring** (white disc with a dark core), never a colour of the fill scale, so an anomaly can never be read as a value (test `test_sparse_cells_are_outlines_and_anomalies_one_marker`). The rule that fired is in the hover and the legend's "?" popover lists the counts per rule in view; almost all are `speed_gt_max` (38,860 of 38,866 located), so colouring by rule carried almost no information. They are placed at the event's position, which for a speed anomaly is the suspect one (median start-to-end displacement 337 km, section 2.3): a point shows *where the GPS claimed to be*, not a dead zone. 96.5% of them (37,507) start between 2023-12-17 and 2023-12-24, i.e. right after the December collection hole (section 2.5).
- **Filters** (sidebar sections Segment class, Duration, Data quality). Segment class (5), duration class (5 + "no duration"), "Hide anomalous" (removes the anomalous class from everything) and "Show sparse cells" (off removes the outlined sparse hexagons; the status line then gives the number of hexagons actually drawn). Class filters are applied *before* aggregation: the hexagons are rebuilt from `cell_hour_r7` so counts, mean duration, colour breaks and confidence all describe only the events that pass the filter. The class filters also apply to the lines, the KPIs, the dead-zone list, the inspector and its event table, and in compare mode to both periods. Timelines and calendar always count every class (the sidebar says so); the stationary-vs-mobile chart shows all classes by definition.
- **Limit.** Like the time filters, class-filtered hexagons go down to r7 at most: r5, r6 and r7 are rebuilt from the r7 per-hour table, and an r8/r9 request falls back to r7 with a note.

### 3.7 Inspector
Clicking a hexagon (any resolution), a white depot dot or a row of the dead-zone list opens the inspector, a **drawer that slides in from the right** over the dead-zone panel (close button, or it stays and follows the filters). The inspected hexagon gets a white outline on the map. The title names the place with the offline geocoder (section 3.9). It follows the current time range, weekday-hours and class filters (in compare mode: periods A and B together) and says so in a scope line.
- **Numbers**: events, outage hours, mean / median / p90 duration, distinct active days with first and last date, share of events positioned from their end point, and the cell's **confidence**: the full-history label with its counts, or, inside a selection, the label recomputed with the window thresholds of section 3.4.
- **Charts**: duration histogram (log axis, 4 bins per decade, dotted lines at the duration-class edges), segment-class breakdown (bars coloured as in the stationary-vs-mobile chart, tooltips explain each class) and the **anomaly flags** that fired on the cell's events with their meaning (flags are not exclusive).
- **Event table**: all events of the scope ordered by event id, 12 per page, server-side paging (`dash_table.DataTable`, `page_action="custom"`): the first page and the summary are computed by DuckDB on `events.parquet` when you click (about 1.5 s for a 97,536-event r7 cell, 0.2 s per further page on the development machine). Columns: event id, start, duration, segment class, duration class, start-to-end distance, implied speed, which coordinate positioned it (start or end) and the anomaly flags. Anomalous rows are tinted.
- **Depot explanation.** If the hexagon contains a repeated-coordinate hotspot a warning says so and gives, per coordinate: number of events, number of distinct days, the share with start = end, and the median outage, with the reasoning that a real dead zone does not return the identical coordinate to the metre, with the vehicle stationary, on that many days. Those events are excluded from the numbers on the panel, exactly as from the hexagon colour. Clicking the white dot itself opens the same explanation with that coordinate's own events (e.g. 2,692 events on 92 days, 99.9% start = end at (6.00764, 33.00792)).
- Counts reconcile with the cell tables: for a cell of the full history the inspector's event count, class counts and active days equal the row of `cells_r7` (tests `test_inspector_reconciles_with_cell_table`, `test_inspector_hotspot_explanation_data`).
- **Limit.** The inspector scans `events.parquet`, so it needs the file at run time (the map, KPIs and charts do not); without it clicking shows an error in the callback only.

### 3.8 Stationary vs mobile events over time
The daily 100% stacked bars were replaced: with 334 thin bars of five colours, a change of a few points was invisible and every partial day made a full-height bar of meaningless shares. Now, following the time and weekday-hour selection (period B in compare mode):
- **(a) One horizontal 100% bar for the selected period**, labelled with each class's share. Whole history: stationary 35.8%, mobile < 5 min 30.0%, mobile >= 5 min 12.8%, unknown 21.1%, anomalous 0.24%.
- **(b) Weekly share lines**, one per class (Sunday-first weeks, like the calendar). A week needs at least 4 usable days (`CLASS_WEEK_MIN_DAYS`; missing and partial days skipped), otherwise it is a gap: 47 of the 57 weeks qualify. The stationary share stays between 32.2% and 38.8% per week, with no trend. The anomalous line shows the week of 17 Dec 2023 at 9.6% (the GPS-jump burst after the December hole, section 3.6). A range too short for two complete weeks switches to the hour-of-day view.
- **(c) Toggle "By hour of day"**: the share of each class by start hour over the selection. This shows what the daily bars hid: at night the mix changes. Stationary falls from 36.7% (10-15 h mean) to 17.5% at 05 h, while mobile < 5 min rises to 46.0% at 02 h and mobile >= 5 min to 21.5% at 04 h (12.3% in the day): night drops are mostly vehicles on the move (plausibly long-distance driving), day drops include many parked or slow vehicles.
- **Palette**: three shades of one blue for the ordered movement classes, grey = unknown, red = anomalous (section 3.2).
Shares remove fleet volume: a change in these lines is a change in the *kind* of event, not in how many vehicles drove. Screenshots: `docs/figures/dashboard_time_classes.png` (weekly) and `docs/figures/dashboard_time_classes_hour.png` (by hour of day).

### 3.9 Layout and the "Top dead zones" panel
- **One screen for the demo (1366 x 768).** Header (title, "Why are some areas empty?" chip, Explore / Compare switch), a compact KPI row, then the **full-height map** between a collapsible **filter sidebar** (sections Layers, Metric, Segment class, Duration, Data quality, Advanced; the ☰ button hides it and the map widens) and the **Top dead zones** panel, and the **docked timeline** under the map. Detail timeline, stationary vs mobile, calendar and weekday x hour follow below the fold. Checked in the browser at 1366 x 768 and at 1366 x 657 (the same screen with the browser's toolbars): the map is about 500 px and 390 px tall respectively (`docs/figures/dashboard_overview.png`).
- **Top dead zones.** The 10 r7 cells (~1.2 km) with the most outage time among **high-confidence** cells (>= 30 events on >= 10 distinct days; 10,220 of the 25,295 r7 cells), recomputed for the current time range, hours and class filters (compare mode ranks period B). Each row: rank, place name, events, active days, mean duration, total outage hours and a **sparkline** of weekly outage hours over the full history (DuckDB on `cell_daily_r7`; weeks without any file are hatched, so the Oct-Nov hole is visible in every row). Clicking a row **flies the map** to the cell (zoom 9.3, where auto resolution shows r7) and opens it in the inspector.
- **Names** come from an **offline** nearest-town lookup (`dashboard/geo.py`): a hand-made list of 90 places (the 58 wilaya capitals plus large towns and Algiers districts) with approximate centres, haversine distance and compass direction, e.g. "2 km W of Algiers" (within 2 km the town name alone). Road names would need a road network, which is not in the data, so rows are named by town only.
- **What the list shows, honestly.** Over the full history the list is Bab Ezzouar (5,923 h, 130,116 events on 329 days), Algiers centre (5,518 h), Oran (5,306 h), Béjaïa (5,112 h), Mohammadia, 2 km W of Algiers, Biskra, El Harrach, Sétif and Bir Mourad Raïs (4,360 h). Total outage follows traffic, so big-city cells rank first; the mean durations of these cells (2 min 15 s to 4 min 05 s) are ordinary. The panel's (i) says so and points to "Events per active day" and the inspector to separate busy from bad.
- **Basemap.** Carto Dark Matter (no API key) shows roads faintly and its own place labels once zoomed in; at national zoom (< 7) the dashboard adds labels for 24 major cities from the same offline list.

### 3.10 Interaction details and accessibility
- **Typography:** two font weights only (400 / 600, also enforced inside Plotly's SVG text), tabular numbers everywhere so KPI digits do not jump.
- **Keyboard:** every control is a native element (radio / checkbox inputs inside the pills, buttons, `<details>` for the sidebar sections and the popovers), with a visible amber focus ring; info icons are focusable and show their text on focus as well as on hover.
- **Loading states:** a thin animated bar on top of the map while a map update runs (it reads Dash's `data-dash-is-loading` attribute), and spinners in the dead-zone list and the inspector.
- **Transitions:** the sidebar and the inspector drawer slide (0.25-0.28 s); all motion is switched off when the OS asks for reduced motion.

### 3.11 Top dead zones over time (horizon chart)
A new card below the fold: one row per cell of the "Top dead zones" list (the 10 high-confidence r7 cells of section 3.9, same selection and filters, period B in compare mode), named by the nearest town of the offline list (road names would need a road network, which the data do not have). Each day is the cell's events divided by **the cell's own median daily events** (median over the usable days of the full history; a day with a file and no event counts as 0), as a **horizon chart**: log2 of the ratio is folded into 2 bands of one log2 unit per side (`HORIZON_BANDS`), all drawn upward from the row's baseline, red-orange = more events than usual for that cell, teal = fewer, the brighter band = beyond x2 (x1/2), saturating at x4 (x1/4). Ten rows of a year of days fit in 340 px, and each cell is compared with itself, so a busy Algiers cell and a smaller Biskra cell are on the same scale. Missing days are hatched, partial days lightly hatched (both left out of the median). Hovering a day gives the events, the cell's median and the ratio; **clicking a row flies the map to the cell and opens it in the inspector** (same path as the dead-zone list). Screenshots: `docs/figures/dashboard_time_horizon.png`, and `docs/figures/dashboard_time_horizon_click.png` after clicking the first row (Bab Ezzouar).

What it shows, honestly: the strongest pattern is fleet activity. In all ten cells Fridays and Saturdays sit at about x0.25-0.30 of the cell's median (median over those days), and 69.5-100% of them are below x1/2, while Sun-Thu days sit at x1.08-1.15 and never reach x2 (at most 0.4% of days, in one cell). Each cell's own median therefore removes the size of the cell but not the weekly rhythm of the fleet, which is why the Fri/Sat teal stripes appear in every row and the "i" says they mean fewer vehicles, not better coverage. A break in a row's pattern (a run of red-orange on working days, or a teal run that is not a weekend) is the signal to look for. A variant relative to each cell's same-weekday median would remove the stripes, as the calendar does fleet-wide; it was not implemented here because the brief asked for the cell's own median.

### 3.12 Why the time views changed: exposure bias
Every event is logged by a vehicle of one fleet, so the raw number of events in any time bucket is (number of vehicles driving) x (chance that one of them drops below 30%). The first factor, exposure, dominates: Friday has about an eighth of a Sunday's events and Saturday about a third, holidays and the December hole look like "perfect coverage", and two periods with a different number of weekend days differ by 12% for no network reason (section 3.5). The time views were therefore reworked so that each one either divides exposure out or says plainly that it does not:
- the detail chart keeps raw events per day (to show the activity, with a 7-day mean that skips missing and partial days) but its second panel is now **minutes per event**, which does not scale with the fleet;
- the calendar defaults to **"vs typical day"** (each day against the same weekday's recent median);
- the weekday x hour grid defaults to **each weekday's own hourly shares** and offers **minutes per event**;
- the stationary vs mobile view shows **shares** only, per week or per hour of day;
- compare mode aligns B to A **by weekday** and compares **shares**;
- **partial days** (holidays, near-empty files) are shown but never used as a reference in any baseline or comparison, and the surge step neither scores them nor uses them (section 4.1);
- the horizon chart compares each cell with **itself**, and states that its weekend stripes are exposure.
None of these normalisations recovers the actual number of vehicles (there is no vehicle id): they remove the known calendar and fleet-size effects, not unknown route changes.

## 4. Predictive analytics
All models run offline in the pipeline (`src/ml_*.py`, chained by `python run_all.py`) and write Parquet to
`data/processed/`; the dashboard only reads those files. Every model output in the UI is labelled **"model estimate"**
and has a "?" explanation. Thresholds and parameters are in `src/config.py`, seeds are fixed, splits are by time only,
and days without a file stay NaN everywhere (features, targets, baselines).

**The key limit, true for every model below:** the data are weak-signal events reported by one fleet. The models learn
where and when *this fleet reports* signal drops, which mixes network quality with where the vehicles drive, how many
are on the road and how their trackers behave. None of them measures true network coverage.

### 4.1 Duration surges (`src/ml_surges.py` -> `surges.parquet`)
**Question:** on which days was the total outage time abnormally high?

**Method.** Two daily series from `daily.parquet`: total outage minutes and event count (days without a file = NaN).
For each day the *expected* value is the median of the same weekday over the previous 6 weeks (d-7 ... d-42), ignoring
days without a file and requiring at least 3 valid values; otherwise the day gets no expectation. The spread is the MAD
of the same values, and robust z = (actual - expected) / (1.4826 x MAD), with the MAD floored at 5% of the median so a
flat history cannot give an infinite z. A day is a surge when z > 3. The same z is computed for the event count and
for minutes per event; the surge type is "more events", "longer events" or "both" depending on which of the two is above
z = 2 (if neither is, the larger one). Only past days enter a day's baseline (test `test_no_leakage_future_values_do_not_change_past_baseline`).

**Why weekday-aware.** Friday and Saturday have far fewer vehicles (section 2.5): a median Saturday has about a third of
a weekday's events. A baseline that mixed weekdays would mark every Sunday as a surge and every Friday as a drop. Only
the same weekday is a fair reference.

**Partial days.** Holidays and the near-empty files of 9-16 Dec 2023 (section 1) would poison the baseline: in a
first run, Saturday 23 Dec 2023 came out as a +1,386% "surge" (z = 13.6) only because its reference Saturdays were the
broken 9 and 16 Dec. The 14 **partial days** of section 2.5 (a file with fewer than 20% of the typical raw rows of its
weekday: 1 May, 28-29 Jun, 5 and 19 Jul, 28 Sep, 9-14 and 16 Dec 2023, 1 Jan 2024) are **neither used as reference
days nor scored**: a score on a near-empty file only says "this file is nearly empty". The flag is a screen on file
completeness, like `has_file`, computed by the same function as the dashboard's (`src.time_stats.day_quality`), not a
model input. (A first version only excluded these days as references and still scored them; the change is listed
under Result.)

**Result.** 334 days have a file; 14 are partial and 278 get an expectation (the other 42 lack 3 usable same-weekday
days in the previous 6 weeks: the first 3 weeks of data and the weeks after the Oct-Nov gap). **4 days are surges**, all
of type "more events":

| date | day | outage h | expected h | above | z | surge | events (actual / expected) | min per event (actual / expected) | type |
|---|---|---|---|---|---|---|---|---|---|
| 2023-09-09 | Sat | 1,725 | 1,276 | +35% | 4.7 | yes | 25,751 / 19,810 | 4.0 / 3.9 | more events |
| 2024-02-16 | Fri | 770 | 542 | +42% | 3.3 | yes | 11,754 / 8,288 | 3.9 / 3.8 | more events |
| 2023-06-16 | Fri | 621 | 502 | +24% | 3.2 | yes | 8,993 / 7,532 | 4.1 / 4.0 | more events |
| 2024-02-24 | Sat | 1,986 | 1,619 | +23% | 3.1 | yes | 30,190 / 26,635 | 3.9 / 3.6 | more events |
| 2023-05-06 | Sat | 1,426 | 1,155 | +23% | 2.9 | no | 22,856 / 19,657 | 3.7 / 3.6 | - |
| 2023-05-05 | Fri | 498 | 371 | +34% | 2.8 | no | 7,695 / 5,952 | 3.9 / 3.8 | - |
| 2023-06-02 | Fri | 580 | 480 | +21% | 2.8 | no | 8,397 / 7,141 | 4.1 / 3.9 | - |
| 2023-09-16 | Sat | 1,657 | 1,335 | +24% | 2.6 | no | 25,875 / 20,638 | 3.8 / 3.9 | - |
| 2023-09-15 | Fri | 728 | 508 | +43% | 2.5 | no | 10,044 / 6,687 | 4.3 / 4.4 | - |
| 2024-01-27 | Sat | 1,676 | 1,429 | +17% | 2.3 | no | 28,344 / 23,231 | 3.5 / 3.6 | - |

(The 10 highest z among the 278 scored days.)

**What changed when partial days were excluded from detection** (rerun of the surge step, compared with the previous
output): the 4 surges and their values are identical, and no other day's expectation or z changed (partial days were
already never a reference). 7 days are no longer scored: the 7 holidays that had a baseline (1 May, 28-29 Jun, 5 and
19 Jul, 28 Sep 2023, 1 Jan 2024, z between -12.5 and -10.6); the December partial days had no baseline anyway. Scored
days go from 285 to 278 and days with z < -3 from 15 to 8.

**Reading.** All ten are Fridays or Saturdays, and in all of them minutes per event stays within 0.3 min of normal: the
extra outage time comes from **more vehicles on the road on a weekend**, not from longer drops. Fleet-wide, minutes per
event is very stable (about 3.5-4.5 min). Its highest robust z is 4.8 (Fri 30 Jun 2023, the day after the Eid al-Adha
holidays of 28-29 Jun), a day whose *total* was below normal (z = -2.4), so it is not a surge in outage time. On the low side, 8
scored days have z < -3 (all Fridays or Saturdays, e.g. Sat 22 Apr 2023, z = -6.9, the second day of Eid al-Fitr); before
partial days were excluded there were 15, the other 7 being holidays.

**Dashboard.** Pink triangle markers above the timeline bars, with a legend key and a "?" popover in the timeline
header. The tooltip shows actual vs expected hours, % above, z and the driver. Clicking a marker sets the time filter
to that day, so the map, KPIs and dead-zone list show where it happened (`docs/figures/dashboard_surges.png`: 9 Sep 2023,
25,751 events, 1,725 h; `dashboard_surge_hover.png`: the tooltip).

**Limits.** (1) Fleet-wide only: a surge in one region is diluted by the national total. (2) Because the counts follow
fleet activity, a surge here mostly means "more driving", which the "driver" column makes explicit. (3) 49 days with a
file have no expectation. (4) The 6-week window adapts to slow seasonal change, but it also absorbs it: a gradual
deterioration over months would not show up as a surge.

### 4.2 Anomaly scoring (`src/ml_anomaly.py` -> `event_scores.parquet`, `anomaly_points.parquet`)
**Question:** which events look unlike the others, beyond what the hand-written rules (section 2.3) catch?

**Features (per event, no other event's time order involved).** log1p(duration), log1p(start->end displacement),
implied speed clipped at the training sample's p99.9 (12,450 km/h), |TotalDuration - (end - start)| in seconds, hour of
day as sin/cos, weekday, movement class one-hot, log1p(events in the event's r7 cell over the whole history). The
movement class is **recomputed** from displacement and duration (stationary < 250 m, brief < 5 min, long) instead of
read from `segment_class`, because `segment_class = "anomalous"` *is* the rule-based flag: feeding it to the model would
make the comparison with the rules circular (test `test_features_do_not_use_rule_based_class`). The duration mismatch is
non-zero for only 3 events: it is kept as asked, but it carries almost no information.

**Two models.** 12,709,568 events have both coordinates (spatial model, 11 features); 3,403,276 have one or none
(non-spatial model: duration, mismatch, hour, weekday). One model with imputed spatial values would learn that "no
coordinate" is itself rare, and every unlocated event would score high for that reason alone. Two models compare each
event with events that carry the same information. 107 events without a TotalDuration are not scored.

**Model.** IsolationForest (200 trees, `contamination="auto"`, `random_state=42`), each trained on 500,000 random
analysis-set events (no duplicates, no depot hotspots), then applied to all 16,112,844 scorable events in 1M-row
chunks (about 7 minutes in total). **Score rescaling:** the raw IsolationForest score s = 2^(-E[h]/c(n)) is in (0, 1),
but two forests on different feature spaces do not share a scale. In a first run on raw scores, the 5-feature model held
21% of the events but 44% of the top 1% (70,507 of 161,129), and the 20 highest scores were all 2-6 s events around
midnight. `anomaly_score` is therefore the **percentile rank of the raw score within the event's model** (0.99 = more
unusual than 99% of comparable events); the raw score is kept as `if_score`. "Top 1%" is 1% of each model:
127,096 spatial + 34,032 non-spatial events.

**Main reason.** For each event, the continuous feature farthest from the training median in robust z units
(|x - median| / (1.4826 MAD)), shown with its direction (for example "cell density ↑"). Among the top 1%: implied
speed 105,269, duration 36,355, cell density 16,767, displacement 2,737.

**Validation (no labels exist).**
- *Overlap with the rules:* 25,931 of the 161,128 top-1% events carry a rule-based flag: **16.1%**. The rules flag only
  39,012 events (0.24%), so at most 24.2% of the top 1% *could* be rule-flagged. Seen from the rules side, **66.5%** of
  the rule-flagged events are in the top 1%. Almost all rule-flagged events have both coordinates (38,998 of 39,012). In
  the spatial model alone, 25,931 of its 127,096 top events (20.4%) are rule-flagged, out of a possible 30.7%.
- *Top 20* (`docs/anomaly_top20.md`, each with its features and a generated one-line explanation): 16 are GPS jumps
  of 29-106 km in 4-14 s (22,000-95,000 km/h), all also caught by the speed rule. Many are on 20-24 Dec 2023, right
  after the December collection hole (section 3.6). The other 4 are 3-5 s non-spatial events late on Sunday evenings.
- *What the rules miss:* the 135,197 top-1% events without a rule flag are not errors but **rare situations**. In the
  spatial model they are long mobile drops at highway speed (median 14 km, 9 min, 96 km/h for the "implied speed"
  group). They happen at night far more often than usual: about a quarter of them start between 22:00 and 05:00 (24% to
  48% depending on the main reason), against 1.6% of all events. In the non-spatial model, 61% of them are at night. The model reports what is rare in this fleet's logs,
  and night driving is rare.
- *Score distribution* (`docs/figures/anomaly_score_dist.png`): raw score per model, with the rule-flagged events
  overlaid. In the spatial model the rule-flagged events sit almost entirely in the upper tail, which is the
  behaviour expected from a detector that sees speed and displacement.

**Dashboard.**
- **Map layer** "Anomaly scores (model)": top-scored located events coloured by score class (top 1% / 0.5% / 0.1% /
  0.01%). The palette is indigo -> aqua (`#5b4fd9 #3b8fe8 #22c3d6 #86f0e0`), deliberately outside the inferno map scale
  and the white of the rule-based rings. Adjacent classes are at least ΔE 11.4 apart under every colour-vision
  simulation, and every colour is at least 12.0 from every inferno class (`dashboard/viz.delta_e`).
- **Slider** "show events with anomaly score above": a native, keyboard-usable control.
- **Hover:** score, percentile, date and time, main reason with direction, duration, displacement and speed, and the
  rule flag if any.
- **Inspector:** mean and max score of the events in scope, how many are in the top 1% (Biskra: 259 of 68,078, 0.4%),
  and a score and main-reason column in the events table.
- **Sidebar card:** "Top 1% that rule-based flags also caught: 16.1%", with a "?" explanation.
- Per-cell `anomaly_score_mean` / `anomaly_score_max` are added to `cells_r5..r9.parquet`.
- Screenshots: `dashboard_anomaly_scores.png`, `dashboard_anomaly_inspector.png`.

**Limits.** (1) Unusual is not wrong: most of the top 1% are plausible events in rare conditions (night, long fast
drops, quiet cells). (2) The weekday is fed as a number 0-6, as asked; it is an ordinal stand-in for a categorical
variable. (3) Cell density uses the whole history: fine for describing the data, not for real-time detection. (4) No
ground truth: the overlap with the rules shows the model recovers the known GPS errors, nothing more.

### 4.3 Hotspot forecasting (`src/ml_forecast.py` -> `forecast.parquet`, `forecast_metrics.json`)
**Question:** tomorrow, in which cells will the fleet log the largest part of its signal drops?

**Table.** H3 r6 cells (~3.2 km), the parents of the r7 cells of `cell_daily_r7.parquet`. A cell enters the panel with
at least 30 active days **in the training period** (so the test period cannot decide who is in the panel): 3,417 of
7,842 cells, holding 99.2% of located events. One row per (cell, target day) for every day with a file; days without
a file are never a target and are NaN in every feature.

**Target.** The cell's **share of the day's located events** (in %). The share removes fleet activity: a Friday with
8,000 events and a Sunday with 68,000 are on the same scale, and a weekend can never look like a "cold" day everywhere.
Raw next-day events and outage minutes are kept for display; `predicted_events` = predicted share × the expected day
total (median of the same weekday over the last 6 weeks), labelled as an estimate.

**Features (all from days before the target day).** Share lags 1, 2, 7; rolling mean over 7 and 28 days and rolling
std over 7 days (NaN-aware, needing at least 3 and 7 days with a file); days since the cell's last event; weekday,
weekend (Fri/Sat), Ramadan (2023-03-23 -> 04-21, 2024-03-11 -> 04-09), Algerian public holidays. The holiday list is
in `src/config.py`; each date was checked against the data, where the weekday holidays have an activity index of
0.06-0.23. Two neighbour features: mean of the 6 neighbours (h3 `grid_disk` k=1) of lag 1 and of the 7-day mean, with a
never-seen neighbour counted as 0 on days with a file. A cell profile computed on **training days only**:
stationary share, mean duration, active days, log events. Leakage is tested: changing day t and every later day
leaves all features of day t unchanged (`test_features_never_look_at_the_target_day_or_later`).

**Model and split.**
- **Training:** 2023-03-08 -> 2024-01-03, 820,080 rows. The first week has no lag 7 and is skipped.
- **Validation:** 2024-01-04 -> 01-31 (95,676 rows), used for early stopping. The model is then refit on the whole
  training period with the best number of trees.
- **Test:** 2024-02-01 -> 2024-03-30 (59 days, 201,603 cell-days). Both baselines exist on every test row.
- **Models:** LightGBM regressor (learning rate 0.03, 63 leaves, seed 42; 286 trees after early stopping), plus two
  quantile models (alpha 0.1 and 0.9; 1,367 and 1,027 trees) for the p10-p90 band.

**Test results** (share in percentage points; precision@k = mean over days of |predicted top k ∩ actual top k| / k):

| | MAE | RMSE | precision@20 | precision@50 |
|---|---|---|---|---|
| **LightGBM** | **0.0104** | **0.0409** | **0.795** | **0.869** |
| same weekday last week | 0.0118 | 0.0445 | 0.755 | 0.838 |
| 7-day rolling mean | 0.0120 | 0.0489 | 0.743 | 0.813 |

The model beats both baselines on every metric: **MAE -12.0%** against the better baseline (same weekday last week),
on average 0.8 more of the day's 20 busiest cells found each day (0.795 vs 0.755 of 20). The gain is real but modest: a cell's recent
history already explains most of tomorrow. The p10-p90 band contains the actual value on 84.0% of test cell-days
(nominal 80%), so it is slightly too wide.

**Feature importance** (`docs/figures/forecast_feature_importance.png`, share of total gain): cell size in the training
period (`prof_log_events`) 30.9%, 7-day mean 20.2%, lag 1 14.2%, lag 7 6.8%, the two neighbour features 5.5% and 5.3%.
The calendar flags are almost unused (weekday 1.2%, weekend 0.3%, holiday 0.2%, Ramadan 0.0%): on the *share* scale,
weekends and holidays have already been divided out, which is the point of the target. Ramadan appears only once in the
training period (2023).

**Next 7 days (2024-03-31 -> 04-06), recursive.** One model, applied day by day: the predicted share of day 1 is
written into the history as if observed, and day 2 is predicted from it, and so on. Cells outside the panel keep their
last-28-day mean (they only matter as neighbours). The alternative, a direct strategy, would need one model per horizon
and shifted features. Recursion is simpler, but errors compound with the horizon, so the far end of the week is less
reliable. Predictions are not forced to sum to 100%: the daily sum over the panel is 99.8-105.5% in the forecast week,
against 99.1-99.7% for the actual shares in the last test days.

**Dashboard.**
- **Map layer** "Predicted hotspots (model)": replaces the hexagons with the r6 forecast of the day picked in the
  sidebar. Same inferno classes as the main map, on one log scale for the 7 days; sparse cells and cells outside the
  panel are not drawn ("no hexagon = not forecast").
- **"Model performance" card:** -12% MAE vs the best baseline, precision@20 0.79 (baseline 0.76), test period, and a
  "?" with the full table.
- **"Top 10 predicted hotspots, next 7 days":** mean predicted share, named by nearest town. Clicking a row flies to
  the cell and opens the inspector. The list is led by Algiers cells (2 km W of Algiers 3.66%, Bab Ezzouar 2.62%),
  then 3 km NE of Illizi (1.57%), Oran and near Constantine.
- **Inspector:** actual vs predicted share with the p10-p90 band over the test period and the forecast week, for the
  r6 cell containing the inspected hexagon.
- Screenshots: `dashboard_forecast.png`, `dashboard_forecast_inspector.png` (Illizi: the model follows the weekend
  peaks, when this remote cell's share of a smaller day rises).

**Limits.** (1) "Hotspot" means where *this fleet* will log the most drops. That follows where it drives (the top 10 is
mostly central Algiers), not where the network is weakest. Section 3.9's dead-zone ranking has the same caveat.
(2) One test window (Feb-Mar 2024), which includes part of Ramadan. (3) The October-November gap removes 2 months of
history, and the training period has only one Ramadan. (4) The 7-day forecast is recursive and has no actuals to check
it against.

### 4.4 Side fix found while building 4.3
Inspecting an r6 or r8 hexagon (the map's auto resolution at mid zooms) failed, because `events.parquet` stores only
r5/r7/r9 cells. The inspector now selects such a cell through its r9 children, exactly how `src/aggregate.py` derived
it (parent of the event's r9 cell). It returns the same count as the cell table (573,131 events for the busiest r6
cell; test `test_inspector_selects_derived_resolutions_through_children`).

### 4.5 Model explanations (`src/explain.py`, `src/ml_explain.py`, `src/ml_forecast.py`)
Every explanation is a **model explanation of the model estimate**: it says which inputs moved the model, never what
causes a network failure.

- **Surges** need no extra model: outage = events x minutes per event, and each factor has its own z-score (section 4.1).
  9 Sep 2023: +35.2% outage = +30.0% events (z = 4.0) and +2.5% minutes per event (z = 0.3). The other three surges:
  +41.8% / +2.3% (16 Feb 2024), +19.4% / +4.4% (16 Jun 2023), +13.3% / +8.6% (24 Feb 2024); all "more events".
- **Anomaly scores** (`python -m src.ml_explain` -> `anomaly_explain.parquet`, `anomaly_explain.json`,
  `docs/figures/anomaly_reasons_top1.png`; 46 s, no rescoring): for each of the 161,128 top-1% events, the 3 features
  farthest from the training median in robust z units. The medians come from the same seeded training sample as
  `src.ml_anomaly`; the first reason equals the stored main reason for 100% of the events (asserted). Main reasons:
  implied speed 105,269, duration 36,355, cell density 16,767, displacement 2,737. In the spatial model 58.2% of the top
  events have a second reason beyond 3 robust deviations (non-spatial model: 0%; its second explainable feature, the
  duration mismatch, is zero for all but 3 events). Most frequent pairs: implied speed + cell density 53,689, implied
  speed + displacement 50,316, duration + duration mismatch 34,032. In the top 0.1%, 75.3% of the events whose main
  reason is implied speed carry no rule flag (8,475 of 11,259); for the other main reasons none does.
- **Forecast** (`forecast_contrib.parquet`, 225,522 rows = every test and forecast row of `forecast.parquet`;
  `docs/figures/forecast_contrib_global.png`): LightGBM's built-in TreeSHAP (`predict(..., pred_contrib=True)`), one
  contribution per feature plus a bias of 0.029% (the model's average output), in percentage points of share. The sum
  equals the raw prediction to 1.2e-14 on the test rows (asserted in the step; `tests/test_explain.py` checks it on a toy
  model and on the saved file, where `predicted` = max(raw, 0)). Global, mean |contribution| on the 201,603 test rows:
  cell size in training 39.5% of the total, share yesterday 13.2%, 7-day mean 13.0%, same weekday last week 8.0%,
  28-day mean 6.9%, the four calendar flags together 2.1%. Gain importance agrees on the top four; it ranks the
  neighbours' share yesterday higher (5th, 5.5% of gain, vs 9th, 2.1% of contributions) and the 28-day mean lower (8th,
  3.7%, vs 5th, 6.9%). Local: the inspector's "Why this forecast" averages the contributions of a cell over the 7
  forecast days and prints the three largest; for the top 10 predicted hotspots the first is always the cell size
  (+0.52 to +1.20 pp), then recent shares; the exception is 3 km NE of Illizi, where a near-silent neighbourhood
  (neighbours' 7-day mean share 0.01%) adds +0.37 pp. Computing the contributions adds about 5 minutes to the step
  (723 s in that run, against 283 s); the forecast itself is unchanged (`forecast.parquet` identical to the previous run).

### 4.6 Reproducibility check
`python run_all.py` was run on an **empty** `data/processed/` (the previous outputs moved aside):

| step | time |
|---|---|
| ingest | 496 s |
| preprocess | 1,248 s |
| aggregate | 57 s |
| ml_surges | 3 s |
| ml_anomaly | 413 s |
| ml_forecast | 283 s |
| **total** | **2,500 s (41.7 min)** |

All 22 output files were rebuilt with the same row counts. 14 tables and both metrics JSON files are identical to the
previous run, including `surges`, `anomaly_points`, `forecast`, `anomaly_metrics.json` and `forecast_metrics.json`.
The anomaly scores of all 16,112,951 events are identical. `cells_r5..r9` differ only in row order (DuckDB groups in
parallel) and match to 1e-9 once sorted. The fixed seeds and time-based splits are enough to reproduce every number in
this section.

`src/ml_explain.py` (46 s) and the forecast contributions (section 4.5) were also added after this run.
`src/time_stats.py` (partial days and duration tables, section 2.5) was added after this run, between `aggregate` and
`ml_surges` in `run_all.py`; it takes about 8 s and is deterministic (a second run writes identical tables).

The dashboard was then started on the rebuilt files and is ready in 5.3 s (warm) / 12.3 s (first start after the run;
see 3.3). The **map error** "Cannot read properties of undefined (reading 'layers')", which appeared in some page loads,
was a resize: the KPI row and the timeline filled in about 4.9 s after the first paint, the map shrank from 664 to 499
px while MapLibre was still loading its style, and Plotly's redraw failed. The KPI row is now pre-filled with the
default cards, and the timeline's height is reserved, so the map keeps its size from the first frame. No error in 8
consecutive page loads (before the fix: 1 of 4 and 2 of 3 loads failed in two earlier tests).
