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
