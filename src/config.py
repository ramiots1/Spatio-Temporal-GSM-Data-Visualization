"""Single source of truth for paths and thresholds. Never hard-code these elsewhere."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw" / "Rapports Signal GSM"
PROCESSED_DIR = ROOT / "data" / "processed"

# --- Ingestion -------------------------------------------------------------
# French month names (accent-stripped, lower-case) -> month number
FRENCH_MONTHS = {
    "janvier": 1, "fevrier": 2, "mars": 3, "avril": 4, "mai": 5, "juin": 6,
    "juillet": 7, "aout": 8, "septembre": 9, "octobre": 10, "novembre": 11, "decembre": 12,
}
HEADER_FIRST_COLUMN = "EventDescription"   # used to locate the header row (skips title rows)
ENCODINGS = ("utf-8-sig", "cp1252")        # tried in order
WEEKEND_DAYS = (4, 5)                      # Mon=0 -> Fri=4, Sat=5 (Algerian weekend)

# --- EDA -------------------------------------------------------------------
FIG_DIR = ROOT / "docs" / "figures"
ALGERIA_BBOX = (-8.7, 19.0, 12.0, 37.2)    # lon_min, lat_min, lon_max, lat_max (rough, for sanity checks)
SIGNAL_ANOMALY_MIN = 30                    # EventValue >= 30 contradicts the "< 30%" trigger

# --- Preprocessing (src/preprocess.py) ----------------------------------------
EARTH_RADIUS_M = 6_371_008.8
H3_RESOLUTIONS = (5, 7, 9)                 # ~8.5 km / ~1.2 km / ~174 m edge length
DATE_FORMAT = "%d/%m/%Y %H:%M:%S"          # confirmed DD/MM/YYYY by EDA (day field > 12 in 9.9M rows, month never)

# duration classes (seconds): <1min, 1-5min, 5-30min, 30min-2h, >2h
DURATION_CLASS_EDGES_S = (60, 300, 1800, 7200)
DURATION_CLASS_LABELS = ("<1min", "1-5min", "5-30min", "30min-2h", ">2h")

# segment classes
STATIONARY_MAX_M = 250                     # displacement below this = did not move
MOBILE_BRIEF_MAX_S = 300                   # moving and shorter than this = brief mobile drop

# anomaly rules
DURATION_MISMATCH_S = 60                   # |TotalDuration - (end - start)| above this is flagged
MAX_SPEED_KMH = 200                        # implied speed above this is flagged
MIN_DURATION_FOR_SPEED_S = 1               # duration floor when computing speed (avoids /0)
# a flagged event with any of these gets segment_class = "anomalous"
ANOMALOUS_FLAGS = ("flag_zero_coords", "flag_outside_bbox", "flag_swapped_latlon",
                   "flag_duration_mismatch", "flag_end_before_start", "flag_speed_gt_max")

# repeated-coordinate hotspot (depot / stuck GPS): an exact coordinate that is both very frequent and "stuck"
COORD_KEY_DECIMALS = 5                     # coordinates are compared rounded to this many decimals (~1 m)
HOTSPOT_MIN_EVENTS = 1000                  # EDA: 11 stuck coordinates have 1,796-12,121 events, next one has 438
HOTSPOT_MIN_DAYS = 30                      # seen on at least this many distinct days
HOTSPOT_STUCK_M = 1.0                      # start/end closer than this = "start == end"
HOTSPOT_MIN_STUCK_SHARE = 0.9              # share of its events with start == end

# --- Aggregation (src/aggregate.py) ---------------------------------------------
# Analysis set for cell/daily tables: duplicates and repeated-coordinate hotspots (stuck GPS / depots) are excluded;
# they stay in hourly.parquet (flag_hotspot) and are counted separately as n_hotspot_events per cell.
# Cell confidence: a cell is "high" if it has >= events AND >= distinct days, else "medium" likewise, else "sparse".
# Distinct days matter more than events: events of one day are mostly one vehicle passing (not independent).
CONF_HIGH = (30, 10)       # (min events, min distinct active days)
CONF_MEDIUM = (10, 3)
ANOMALY_ANY_FLAGS = ANOMALOUS_FLAGS + ("flag_value_ge_30",)   # "anomaly share" of a cell
SEGMENT_CLASSES = ("stationary", "mobile_brief", "mobile_long", "anomalous", "unknown")
CELL_DAILY_RES = 7                         # resolution of cell_daily_r7.parquet

# --- Dashboard (dashboard/app.py) ------------------------------------------------
DASH_BASEMAP = "carto-darkmatter"          # no API key needed (dark UI)
DASH_INIT_VIEW = (32.3, 3.0, 4.6)          # lat, lon, zoom: northern Algeria (where the fleet drives) down to In Salah
CELL_RESOLUTIONS = (5, 6, 7, 8, 9)         # cell tables for the map (r6/r8 derived from each event's r9 cell)
H3_EDGE_M = {5: 8544, 6: 3229, 7: 1220, 8: 461, 9: 174}   # average H3 hexagon edge length (m)
DASH_MIN_HEX_PX = 14                       # auto resolution: the finest one whose hexagons are still >= 14 px wide on screen,
                                           # so hexagons keep a near-constant screen size (14-37 px) while zooming
DASH_MAX_CELLS = 30_000                    # never draw more hexagons than this; fall back to a coarser resolution
DASH_VIEW_PADDING = 0.15                   # fraction added around the visible bounds when filtering cells
DASH_OPACITY = {"high": 0.9, "medium": 0.62}   # fill opacity; sparse cells get NO fill, only an outline ("uncertain", not "low")
DASH_SPARSE_OUTLINE = ("rgba(235,235,235,0.5)", 1.0)   # colour, width (px) of the sparse-cell outline
DASH_DEFAULT_METRIC = "outage"             # total outage time per cell (events x mean duration)
DASH_N_CLASSES = 7                         # sequential map classes, equal width on a log scale ...
DASH_CLIP_QUANTILE = 0.99                  # ... between the minimum and this quantile (the top class takes the rest)
DASH_CITY_LABEL_MAX_ZOOM = 7               # our major-city labels below this zoom; above it the basemap labels suffice
DASH_PORT = 8050

# --- "Top dead zones" panel ----------------------------------------------------------------------
TOP_DZ_N = 10                              # how many cells are listed
TOP_DZ_RES = 7                             # ranked at r7 (~1.2 km): a named place, not a whole district
TOP_DZ_CONFIDENCE = ("high",)              # only cells with enough events AND distinct days (CONF_HIGH) are ranked
TOP_DZ_FLY_ZOOM = 9.3                      # map zoom when flying to a listed cell (auto resolution then shows r7)

# --- Linked views / period comparison (dashboard/query.py, dashboard/charts.py) -------------------
TIMELINE_HOURLY_MAX_HOURS = 72             # a selected range of <= 3 days switches the timeline to hourly bars
GAP_LABEL_MIN_DAYS = 5                     # a run of missing days at least this long gets a "no data" label
# Cell confidence inside a SELECTED window: the day threshold cannot exceed what the window can offer, so it is
# capped at this fraction of the window's days that have data (events threshold unchanged): (high, medium)
WINDOW_CONF_DAYS_FRAC = (0.30, 0.10)
# Period comparison: each cell's SHARE of its period's located events, B vs A, as log2(shareB / shareA)
CMP_PSEUDO_EVENTS = 5                      # events added to each side before the ratio: tames tiny counts
CMP_MIN_EVENTS = 30                        # cells with fewer events (A + B) are not coloured: too little evidence
CMP_LOG2_BREAKS = (-2.0, -1.0, -0.5, 0.5, 1.0, 2.0)   # 7 classes: <= -2 ... > 2 (x4, x2, x1.4 ...)
CMP_DEFAULT_A = ("2023-03-01", "2023-03-30")          # March 2023 vs March 2024: same season, 30 days with data each
CMP_DEFAULT_B = ("2024-03-01", "2024-03-30")
# Period B is ALIGNED TO A BY WEEKDAY: its start moves to the nearest day with A's start weekday and it gets A's
# length, so both periods hold the same weekdays (Fri/Sat together have ~4x fewer events than Sun-Thu).
CMP_ALIGN_WEEKDAY = True

# --- Time views (src/time_stats.py, dashboard/charts.py) --------------------------------------------------------
# Partial day: a day WITH a file but fewer than this fraction of the typical raw rows of its weekday (median over the
# days with a file). Drawn with a light hatch; never used in a baseline (rolling mean, "vs typical day", surges) nor in
# period comparisons. 14 days: the December 2023 collection hole and 7 public holidays.
PARTIAL_DAY_FRAC = 0.2
ROLLING_DAYS = 7                           # detail timeline: trailing rolling mean of events/day ...
ROLLING_MIN_DAYS = 4                       # ... over the usable days (file, not partial) of the window; fewer = gap
CAL_TYPICAL_WEEKS = 6                      # calendar "vs typical day": median of the same weekday over the previous 6 weeks
CAL_TYPICAL_MIN = 3                        # ... with at least 3 usable days, otherwise "no baseline"
CAL_RATIO_CLIP_LOG2 = 1.0                  # colour scale saturates at x0.5 / x2
CLASS_WEEK_MIN_DAYS = 4                    # weekly class shares need >= 4 usable days in the week, else a gap
HORIZON_BANDS = 2                          # dead zones over time: 2 bands per side, 1 log2 unit each (x2, x4)

# --- Layers, filters, inspector (dashboard) -------------------------------------------------------
DURATION_CLASSES_ALL = DURATION_CLASS_LABELS + ("no duration",)       # 107 events have no TotalDuration
N_CLASS_CODES = len(SEGMENT_CLASSES) * len(DURATION_CLASSES_ALL)      # cell_hour_r7.cls = segment index * 6 + duration index
ANOMALY_POINT_FLAGS = ANOMALOUS_FLAGS                                 # priority order = which flag colours a point
MAX_SEGMENT_LINES = 4000                   # mobile_long lines drawn at once (random but fixed sample of those in view)
SEGMENT_BIN_EDGES_S = (600, 1200, 1800, 3600)   # line colour classes: 5-10 / 10-20 / 20-30 / 30-60 min / > 1 h
MAX_ANOMALY_POINTS = 6000                  # anomaly points drawn at once (fixed sample of those in view)
INSPECTOR_PAGE_SIZE = 12
HIST_BINS_PER_DECADE = 4                   # inspector duration histogram: log10 bins

# --- ML step C: duration surges (src/ml_surges.py) ---------------------------------------------------------------
SURGE_LOOKBACK_WEEKS = 6                   # expectation = median of the same weekday over the previous 6 weeks ...
SURGE_MIN_HISTORY = 3                      # ... with at least 3 of those days having a file (else: no expectation)
SURGE_MAD_SCALE = 1.4826                   # MAD -> sigma for normal data
SURGE_MAD_FLOOR_FRAC = 0.05                # MAD never below 5 % of the median (a flat history would give z = inf)
SURGE_Z = 3.0                              # robust z above this on outage minutes = surge
SURGE_TYPE_Z = 2.0                         # driver test: events and/or minutes-per-event robust z above this
# Partial days (PARTIAL_DAY_FRAC, above: holidays and the near-empty files of 9-16 Dec 2023) are neither scored nor
# used as reference days.

# --- ML step A: anomaly scoring (src/ml_anomaly.py) --------------------------------------------------------------
SEED = 42                                  # every random choice in the ML steps (samples, models)
ANOMALY_TRAIN_N = 500_000                  # IsolationForest training sample per model (random, fixed seed)
ANOMALY_TREES = 200
ANOMALY_SPEED_CLIP_Q = 0.999               # implied speed clipped at this quantile of the training sample
ANOMALY_TOP_FRAC = 0.01                    # "top 1 %" = the events with the highest scores (validation card + map layer pool)
ANOMALY_SLIDER_STEPS = (0.99, 0.995, 0.999, 0.9999)   # slider stops, as score percentiles (top 1 %, 0.5 %, 0.1 %, 0.01 %)
ANOMALY_MAX_POINTS = 6000                  # scored points drawn at once (fixed random sample of those in view)
ANOMALY_COLORS = ("#5b4fd9", "#3b8fe8", "#22c3d6", "#86f0e0")  # point colours by score class: indigo -> aqua (not inferno, not white)

# --- ML step B: hotspot forecasting (src/ml_forecast.py) ----------------------------------------------------------
FC_RES = 6                                 # forecast cells: H3 r6 (~3.2 km edge), built from cell_daily_r7
FC_MIN_ACTIVE_DAYS = 30                    # a cell enters the panel with >= 30 active days IN THE TRAINING PERIOD
FC_TRAIN_END = "2024-01-31"                # last target day of the training period
FC_VALID_START = "2024-01-04"              # early-stopping window = the last 4 weeks of the training period
FC_TEST_START = "2024-02-01"               # test = 2024-02-01 -> last date with a file
FC_HORIZON = 7                             # days forecast after the last date (recursive, see ml_forecast.py)
FC_ROLL_MIN = {7: 3, 28: 7}                # rolling windows need at least this many days WITH A FILE
FC_PREC_K = (20, 50)                       # precision@k of the daily top-k cells
FC_QUANTILES = (0.1, 0.9)
FC_LGB = {"n_estimators": 3000, "learning_rate": 0.03, "num_leaves": 63, "min_child_samples": 50, "subsample": 0.8,
          "subsample_freq": 1, "colsample_bytree": 0.8, "reg_lambda": 1.0}
FC_EARLY_STOP = 100
RAMADAN = (("2023-03-23", "2023-04-21"), ("2024-03-11", "2024-04-09"))
# Algerian public holidays in the data range; each one checked against the data (activity_index 0.06-0.23 on the
# weekdays among them). 2023-11-01 falls in the missing month; Yennayer 2024-01-12 is a Friday.
HOLIDAYS = ("2023-04-21", "2023-04-22", "2023-05-01", "2023-06-28", "2023-06-29", "2023-07-05", "2023-07-19",
            "2023-09-28", "2023-11-01", "2024-01-01", "2024-01-12")
TOP_FC_N = 10                              # "Top 10 predicted hotspots for next week"
