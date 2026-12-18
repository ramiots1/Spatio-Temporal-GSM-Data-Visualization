"""Step 1 - inventory + parse every raw CSV into one table.  Run: python -m src.ingest

Outputs (data/processed/):
  raw_combined.parquet       all rows, all text columns kept as raw strings (EventValue -> float)
  coverage_calendar.parquet  one row per calendar day of the full range
"""
from __future__ import annotations

import calendar
import io
import re
import sys
import unicodedata
from collections import Counter
from datetime import date

import pandas as pd

from src import config as C

FILE_RE = re.compile(r"(\d{1,2})-(\d{1,2})(?:-(\d{4}))?\.csv$", re.IGNORECASE)
FOLDER_RE = re.compile(r"^\s*(\S+)\s+(\d{4})\s*$")
SEP = "=" * 78


def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c)).lower()


# --------------------------------------------------------------------------- 1. inventory
def inventory() -> tuple[pd.DataFrame, list[str]]:
    """One row per CSV with folder year/month and file day. Returns (df, warnings)."""
    rows, warns = [], []
    if not C.RAW_DIR.is_dir():
        sys.exit(f"Raw data folder not found: {C.RAW_DIR}\nSee README: put the Kaggle files there.")
    for folder in sorted(p for p in C.RAW_DIR.iterdir() if p.is_dir()):
        m = FOLDER_RE.match(folder.name)
        month = C.FRENCH_MONTHS.get(strip_accents(m.group(1))) if m else None
        if not m or month is None:
            warns.append(f"Folder ignored (cannot parse year/month): {folder.name!r}")
            continue
        year = int(m.group(2))
        for f in sorted(folder.glob("*.csv")):
            fm = FILE_RE.search(f.name)
            if not fm:
                warns.append(f"File ignored (cannot parse day): {folder.name}/{f.name}")
                continue
            day, fmonth = int(fm.group(1)), int(fm.group(2))
            fyear = int(fm.group(3)) if fm.group(3) else year
            if fmonth != month or fyear != year:
                warns.append(f"Name/folder mismatch: {folder.name}/{f.name} (folder {month:02d}/{year})")
            try:
                fdate = date(year, month, day)
            except ValueError:
                warns.append(f"Invalid date in file name: {folder.name}/{f.name}")
                continue
            rows.append({"path": f, "source_file": f"{folder.name}/{f.name}", "file_date": pd.Timestamp(fdate)})
    inv = pd.DataFrame(rows)
    dups = inv[inv.duplicated("file_date", keep=False)]
    for d, g in dups.groupby("file_date"):
        warns.append(f"Several files for {d.date()}: {list(g.source_file)}")
    return inv.sort_values("file_date").reset_index(drop=True), warns


def report_gaps(inv: pd.DataFrame) -> None:
    start, end = inv.file_date.min(), inv.file_date.max()
    have = set(inv.file_date)
    print(f"Files: {len(inv)} | range {start.date()} -> {end.date()}")
    months = pd.period_range(start, end, freq="M")
    print("\nPer month (files / days in month):")
    missing_months = []
    for p in months:
        n = sum(1 for d in have if d.year == p.year and d.month == p.month)
        dim = calendar.monthrange(p.year, p.month)[1]
        tag = "  <-- MISSING MONTH" if n == 0 else ("  <-- incomplete" if n < dim else "")
        if n == 0:
            missing_months.append(str(p))
        print(f"  {p}  {n:2d}/{dim}{tag}")
    full = pd.date_range(start, end, freq="D")
    missing_days = [d for d in full if d not in have and str(d.to_period("M")) not in missing_months]
    print(f"\nMissing months : {missing_months or 'none'}")
    print(f"Missing days inside present months ({len(missing_days)}): "
          f"{[str(d.date()) for d in missing_days] or 'none'}")


# --------------------------------------------------------------------------- 2. parsing
def read_text(path) -> tuple[str, str]:
    raw = path.read_bytes()
    for enc in C.ENCODINGS:
        try:
            return raw.decode(enc), enc + (" (BOM)" if raw[:3] == b"\xef\xbb\xbf" else "")
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Cannot decode {path}")


def detect(text: str) -> dict:
    """Locate header row (skip title rows) and infer delimiter + decimal separator."""
    lines = text.splitlines()
    hi = next((i for i, l in enumerate(lines) if l.lstrip("\ufeff").startswith(C.HEADER_FIRST_COLUMN)), None)
    if hi is None:
        raise ValueError("header row not found")
    header = lines[hi].lstrip("\ufeff")
    sep = ";" if header.count(";") > header.count(",") else ","
    decimal = "."
    if sep == ";":  # decimal comma only plausible with ';' files: look for ddd,dd in value-like fields
        sample = "\n".join(lines[hi + 1: hi + 200])
        if re.search(r";\d+,\d+;", sample):
            decimal = ","
    return {"skip": hi, "sep": sep, "decimal": decimal, "header": header.split(sep)}


def preview(inv: pd.DataFrame, n_files: int = 2, n_lines: int = 5) -> None:
    picks = [inv.iloc[0], inv.iloc[len(inv) // 2 if len(inv) > 2 else -1]]
    # also show one semicolon/BOM file if the first picks are comma files
    for _, r in list(inv.iterrows())[::-1]:
        if detect(read_text(r.path)[0])["sep"] == ";":
            picks[1] = r
            break
    print(f"\nFirst {n_lines} raw lines of {n_files} files:")
    for r in picks[:n_files]:
        text, enc = read_text(r.path)
        d = detect(text)
        print(f"\n--- {r.source_file}\n    encoding={enc} delimiter={d['sep']!r} decimal={d['decimal']!r} "
              f"title_rows_skipped={d['skip']}")
        for l in text.splitlines()[:n_lines]:
            print("    " + l[:150])


def parse_file(r) -> tuple[pd.DataFrame, dict]:
    text, enc = read_text(r.path)
    d = detect(text)
    df = pd.read_csv(io.StringIO(text), sep=d["sep"], skiprows=d["skip"], dtype=str,
                     keep_default_na=False, na_values=[""], skipinitialspace=False)
    df.columns = [c.strip().lstrip("\ufeff") for c in df.columns]
    info = {"file": r.source_file, "enc": enc, "sep": d["sep"], "decimal": d["decimal"],
            "cols": tuple(df.columns), "n": len(df)}
    df["source_file"] = r.source_file
    df["file_date"] = r.file_date
    return df, info


def to_float(s: pd.Series, decimal: str) -> pd.Series:
    s = s.str.strip()
    if decimal == ",":
        s = s.str.replace(",", ".", regex=False)
    return pd.to_numeric(s, errors="coerce")


# --------------------------------------------------------------------------- main
def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print(SEP + "\n1. INVENTORY\n" + SEP)
    inv, warns = inventory()
    report_gaps(inv)
    for w in warns:
        print("WARNING:", w)

    print("\n" + SEP + "\n2. FORMAT DETECTION\n" + SEP)
    preview(inv)

    print("\n" + SEP + "\n3. PARSING ALL FILES\n" + SEP)
    frames, infos = [], []
    for r in inv.itertuples():
        df, info = parse_file(r)
        df["EventValue"] = to_float(df["EventValue"], info["decimal"]) if "EventValue" in df else pd.NA
        frames.append(df)
        infos.append(info)
    info_df = pd.DataFrame(infos)
    print("Encodings :", dict(Counter(info_df.enc)))
    print("Delimiters:", dict(Counter(info_df.sep)))
    print("Decimal   :", dict(Counter(info_df.decimal)))

    schemas = Counter(info_df.cols)
    base = schemas.most_common(1)[0][0]
    print(f"\nColumn schemas found: {len(schemas)}")
    for cols, n in schemas.most_common():
        extra, lost = sorted(set(cols) - set(base)), sorted(set(base) - set(cols))
        print(f"  {n:3d} files  {'(reference)' if cols == base else f'extra={extra} missing={lost}'}")
        if cols != base:
            print("      e.g.", list(info_df[info_df.cols == cols].file[:3]))
    # Same set of columns in different order or with extra columns -> union, base order first
    order = list(base) + sorted({c for cols in schemas for c in cols} - set(base))
    all_df = pd.concat(frames, ignore_index=True)[order + ["source_file", "file_date"]]
    print(f"Combined columns: {list(all_df.columns)}")

    out = C.PROCESSED_DIR / "raw_combined.parquet"
    all_df.to_parquet(out, index=False)

    # consistency of content dates vs file date (dd/mm/yyyy assumed -- tested, not trusted)
    sd = pd.to_datetime(all_df.EventStartDate, format="%d/%m/%Y", errors="coerce")
    bad_fmt = int(sd.isna().sum())
    swap = pd.to_datetime(all_df.EventStartDate, format="%m/%d/%Y", errors="coerce")
    delta = (sd.dt.normalize() - all_df.file_date).dt.days
    print("\nDate sanity (EventStartDate parsed as DD/MM/YYYY):")
    print(f"  unparseable: {bad_fmt} | parseable as MM/DD only: {int((sd.isna() & swap.notna()).sum())}")
    print(f"  start date - file date (days): {delta.value_counts().sort_index().to_dict()}")

    # coverage calendar
    print("\n" + SEP + "\n4. COVERAGE CALENDAR\n" + SEP)
    rows_per_day = all_df.groupby("file_date").size()
    cal = pd.DataFrame({"date": pd.date_range(inv.file_date.min(), inv.file_date.max(), freq="D")})
    cal["n_rows"] = cal.date.map(rows_per_day).fillna(0).astype("int64")
    cal["has_file"] = cal.date.isin(inv.file_date)
    cal["weekday"] = cal.date.dt.dayofweek
    cal["weekday_name"] = cal.date.dt.day_name()
    cal["is_weekend"] = cal.weekday.isin(C.WEEKEND_DAYS)
    # no file => n_rows is NOT zero events, it is unknown
    cal["n_rows"] = cal.n_rows.where(cal.has_file, other=pd.NA).astype("Int64")
    cal.to_parquet(C.PROCESSED_DIR / "coverage_calendar.parquet", index=False)

    # ----------------------------------------------------------------- summary
    print(f"Calendar days: {len(cal)} | with file: {int(cal.has_file.sum())} | "
          f"no file: {int((~cal.has_file).sum())}")
    wk = cal[cal.has_file].groupby("weekday_name").n_rows.agg(["count", "mean", "median"]).round(0)
    wk = wk.reindex(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
    print("\nRows per file by weekday (confirms Fri/Sat dip?):")
    print(wk.to_string())
    we = cal[cal.has_file].groupby("is_weekend").n_rows.mean().round(0)
    print(f"\nMean rows/day  weekend(Fri,Sat)={we.get(True):.0f}  other={we.get(False):.0f}")
    empty = cal[cal.has_file & (cal.n_rows == 0)]
    print(f"Files with 0 data rows: {len(empty)}")

    print("\n" + SEP + "\nSUMMARY\n" + SEP)
    print(f"Files parsed     : {len(inv)}")
    print(f"Total rows       : {len(all_df):,}")
    print(f"StartLongLat null: {all_df.StartLongLat.isna().mean():.1%} | "
          f"EndLongLat null: {all_df.EndLongLat.isna().mean():.1%}")
    print(f"EventDescription : {all_df.EventDescription.value_counts().to_dict()}")
    print(f"Warnings         : {len(warns)}")
    print(f"Wrote {out.relative_to(C.ROOT)} ({out.stat().st_size/1e6:.1f} MB)")
    print(f"Wrote {(C.PROCESSED_DIR/'coverage_calendar.parquet').relative_to(C.ROOT)}")


if __name__ == "__main__":
    main()
