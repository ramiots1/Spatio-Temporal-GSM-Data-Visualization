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
DASH_INIT_VIEW = (29.5, 2.5, 4.9)          # lat, lon, zoom: whole of Algeria
CELL_RESOLUTIONS = (5, 6, 7, 8, 9)         # cell tables for the map (r6/r8 derived from each event's r9 cell)
H3_EDGE_M = {5: 8544, 6: 3229, 7: 1220, 8: 461, 9: 174}   # average H3 hexagon edge length (m)
DASH_MIN_HEX_PX = 14                       # auto resolution: the finest one whose hexagons are still >= 14 px wide on screen,
                                           # so hexagons keep a near-constant screen size (14-37 px) while zooming
DASH_MAX_CELLS = 30_000                    # never draw more hexagons than this; fall back to a coarser resolution
DASH_VIEW_PADDING = 0.15                   # fraction added around the visible bounds when filtering cells
DASH_OPACITY = {"high": 0.88, "medium": 0.55, "sparse": 0.22}   # sparse cells are faded
DASH_PORT = 8050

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

# --- Layers, filters, inspector (dashboard) -------------------------------------------------------
DURATION_CLASSES_ALL = DURATION_CLASS_LABELS + ("no duration",)       # 107 events have no TotalDuration
N_CLASS_CODES = len(SEGMENT_CLASSES) * len(DURATION_CLASSES_ALL)      # cell_hour_r7.cls = segment index * 6 + duration index
ANOMALY_POINT_FLAGS = ANOMALOUS_FLAGS                                 # priority order = which flag colours a point
MAX_SEGMENT_LINES = 4000                   # mobile_long lines drawn at once (random but fixed sample of those in view)
SEGMENT_BIN_EDGES_S = (600, 1200, 1800, 3600)   # line colour classes: 5-10 / 10-20 / 20-30 / 30-60 min / > 1 h
MAX_ANOMALY_POINTS = 6000                  # anomaly points drawn at once (fixed sample of those in view)
INSPECTOR_PAGE_SIZE = 12
HIST_BINS_PER_DECADE = 4                   # inspector duration histogram: log10 bins
