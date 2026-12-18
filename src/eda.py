"""Exploratory data analysis on raw_combined.parquet.  Run: python -m src.eda
Prints numbers (also saved to docs/eda_output.txt) and writes figures to docs/figures/."""
from __future__ import annotations

import sys

import duckdb
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src import config as C  # noqa: E402

pd.set_option("display.width", 220, "display.max_columns", 30, "display.float_format", lambda v: f"{v:,.2f}")


class Tee:
    def __init__(self, *s): self.s = s
    def write(self, x): [f.write(x) for f in self.s]
    def flush(self): [f.flush() for f in self.s]


def h(t): print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


def main() -> None:
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    log = open(C.ROOT / "docs" / "eda_output.txt", "w", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, log)
    con = duckdb.connect(str(C.PROCESSED_DIR / 'eda_cache.duckdb'))  # cache of parsed table (gitignored)
    con.execute("SET memory_limit='4GB'"); con.execute(f"SET temp_directory='{(C.ROOT/'data'/'processed'/'duck_tmp').as_posix()}'")
    q = lambda sql: con.execute(sql).df()
    src = str(C.PROCESSED_DIR / "raw_combined.parquet").replace("\\", "/")
    lon0, lat0, lon1, lat1 = C.ALGERIA_BBOX

    # one parsed working table (in memory)
    have = con.execute("SELECT count(*) FROM information_schema.tables WHERE table_name='ev'").fetchone()[0]
    if not have:
      con.execute(f"""
    CREATE TABLE ev AS SELECT *,
      try_strptime(EventStartDate||' '||EventStartTime, '%d/%m/%Y %H:%M:%S') AS st,
      try_strptime(EventEndDate||' '||EventEndTime,     '%d/%m/%Y %H:%M:%S') AS en,
      try_cast(split_part(TotalDuration,':',1) AS BIGINT)*3600
        + try_cast(split_part(TotalDuration,':',2) AS BIGINT)*60
        + try_cast(split_part(TotalDuration,':',3) AS BIGINT) AS dur_s,
      try_cast(trim(split_part(StartLongLat,',',1)) AS DOUBLE) AS s_a,
      try_cast(trim(split_part(StartLongLat,',',2)) AS DOUBLE) AS s_b,
      try_cast(trim(split_part(EndLongLat,',',1)) AS DOUBLE)   AS e_a,
      try_cast(trim(split_part(EndLongLat,',',2)) AS DOUBLE)   AS e_b
    FROM read_parquet('{src}')""")
      con.execute("ALTER TABLE ev ADD COLUMN span_s BIGINT")
      con.execute("UPDATE ev SET span_s = date_diff('second', st, en)")

    # ---------------------------------------------------------------- 1
    h("1. ROW COUNT AND NULLS")
    n = q("SELECT count(*) n FROM ev").n[0]
    print(f"rows: {n:,}")
    cols = q(f"DESCRIBE SELECT * FROM read_parquet('{src}')").column_name.tolist()
    nulls = q("SELECT " + ",".join(f'count(*)-count("{c}") AS "{c}"' for c in cols) + " FROM ev").T
    nulls.columns = ["nulls"]; nulls["pct"] = nulls.nulls / n * 100
    print(nulls.to_string())

    # ---------------------------------------------------------------- 2
    h("2. DATE FORMAT")
    print(q("""SELECT
      sum((try_cast(split_part(EventStartDate,'/',1) AS INT)>12)::INT) AS first_field_gt12,
      sum((try_cast(split_part(EventStartDate,'/',2) AS INT)>12)::INT) AS second_field_gt12,
      sum((st IS NULL)::INT) AS unparsed_start, sum((en IS NULL)::INT) AS unparsed_end FROM ev""").to_string(index=False))
    print("-> first field takes values >12 and second never does => DD/MM/YYYY confirmed.")
    print("\nstart date - file_date (days):")
    print(q("SELECT date_diff('day', file_date, date_trunc('day', st)) d, count(*) n FROM ev GROUP BY 1 ORDER BY 1").to_string(index=False))
    print("end date - file_date (days):")
    print(q("SELECT date_diff('day', file_date, date_trunc('day', en)) d, count(*) n FROM ev GROUP BY 1 ORDER BY 1").to_string(index=False))

    # ---------------------------------------------------------------- 3
    h("3. DUPLICATES")
    key = "st,en,StartLongLat,EndLongLat,TotalDuration,EventValue"
    print(q(f"""WITH g AS (SELECT {key}, count(*) c, count(DISTINCT source_file) nf FROM ev GROUP BY ALL HAVING count(*)>1)
      SELECT count(*) dup_groups, coalesce(sum(c-1),0) extra_rows,
             coalesce(sum(CASE WHEN nf>1 THEN c-1 END),0) extra_rows_across_files,
             coalesce(sum(CASE WHEN nf=1 THEN c-1 END),0) extra_rows_within_one_file FROM g""").to_string(index=False))
    print("same (start,end) timestamps, any coords (different vehicles can coincide):")
    print(q("""WITH g AS (SELECT st,en, count(*) c FROM ev GROUP BY ALL HAVING count(*)>1)
      SELECT count(*) groups, sum(c-1) extra_rows, max(c) max_group FROM g""").to_string(index=False))
    print("consecutive-file duplicates: impossible by construction when start date == file_date for every row "
          "(see section 2); confirmed by extra_rows_across_files above.")
    print("events ending at 23:59:59 / starting at 00:00:00 (possible midnight splits):")
    print(q("""SELECT sum((strftime(en,'%H:%M:%S')='23:59:59')::INT) end_2359_59,
                      sum((strftime(st,'%H:%M:%S')='00:00:00')::INT) start_0000_00 FROM ev""").to_string(index=False))

    # ---------------------------------------------------------------- 4
    h("4. TotalDuration")
    print(q("""SELECT sum((TotalDuration IS NULL)::INT) null_dur,
        sum((TotalDuration IS NOT NULL AND dur_s IS NULL)::INT) unparseable,
        sum((dur_s>=86400)::INT) ge_24h, sum((dur_s>=3600)::INT) ge_1h, sum((dur_s=0)::INT) zero,
        sum((dur_s<0)::INT) negative, max(dur_s) max_s FROM ev""").to_string(index=False))
    print("format check: any TotalDuration not matching ^\\d+:\\d\\d:\\d\\d$ ->",
          q("SELECT count(*) n FROM ev WHERE TotalDuration IS NOT NULL AND NOT regexp_matches(TotalDuration,'^\\d+:\\d\\d:\\d\\d$')").n[0])
    print("\ndur_s - (end-start) in seconds:")
    print(q("""SELECT CASE WHEN span_s IS NULL OR dur_s IS NULL THEN 'n/a'
        WHEN dur_s-span_s=0 THEN '0 (exact)' WHEN abs(dur_s-span_s)<=1 THEN '+-1s'
        WHEN abs(dur_s-span_s)<=60 THEN '2..60s' ELSE '>60s' END agreement, count(*) n
        FROM ev GROUP BY 1 ORDER BY 2 DESC""").to_string(index=False))
    print("end < start:", q("SELECT count(*) n FROM ev WHERE span_s<0").n[0])
    print("examples of disagreement >60s:")
    print(q("SELECT EventStartDate,EventStartTime,EventEndDate,EventEndTime,TotalDuration,dur_s-span_s diff_s FROM ev WHERE abs(dur_s-span_s)>60 LIMIT 6").to_string(index=False))

    # ---------------------------------------------------------------- 5
    h("5. COORDINATES: ORDER AND BOUNDING BOX")
    print(q("""SELECT
      sum((StartLongLat IS NOT NULL AND s_a IS NULL)::INT) start_unparseable,
      sum((EndLongLat IS NOT NULL AND e_a IS NULL)::INT) end_unparseable,
      sum((s_a BETWEEN -9 AND 12 AND s_b BETWEEN 18 AND 38)::INT) start_lonfirst_ok,
      sum((s_b BETWEEN -9 AND 12 AND s_a BETWEEN 18 AND 38)::INT) start_swapped_ok,
      sum((e_a BETWEEN -9 AND 12 AND e_b BETWEEN 18 AND 38)::INT) end_lonfirst_ok,
      sum((e_b BETWEEN -9 AND 12 AND e_a BETWEEN 18 AND 38)::INT) end_swapped_ok FROM ev""").T.to_string(header=False))
    bb = q("""SELECT 'start' k, min(s_a) lon_min,max(s_a) lon_max,min(s_b) lat_min,max(s_b) lat_max,
        quantile_cont(s_a,0.001) lon_p01,quantile_cont(s_a,0.999) lon_p999,
        quantile_cont(s_b,0.001) lat_p01,quantile_cont(s_b,0.999) lat_p999 FROM ev
      UNION ALL SELECT 'end', min(e_a),max(e_a),min(e_b),max(e_b),quantile_cont(e_a,0.001),
        quantile_cont(e_a,0.999),quantile_cont(e_b,0.001),quantile_cont(e_b,0.999) FROM ev""")
    print(bb.to_string(index=False))
    print(f"\noutside rough Algeria bbox {C.ALGERIA_BBOX}:")
    print(q(f"""SELECT sum((s_a IS NOT NULL AND NOT (s_a BETWEEN {lon0} AND {lon1} AND s_b BETWEEN {lat0} AND {lat1}))::INT) start_out,
        sum((e_a IS NOT NULL AND NOT (e_a BETWEEN {lon0} AND {lon1} AND e_b BETWEEN {lat0} AND {lat1}))::INT) end_out,
        sum(((s_a=0 AND s_b=0) OR (e_a=0 AND e_b=0))::INT) zero_zero FROM ev""").to_string(index=False))

    h("5b. MISSING START vs END COORDINATES")
    ct = q("""SELECT (StartLongLat IS NULL) start_null, (EndLongLat IS NULL) end_null, count(*) n,
        count(*)*100.0/sum(count(*)) OVER () pct FROM ev GROUP BY ALL ORDER BY 1,2""")
    print(ct.to_string(index=False))
    print("\nstart-null rate by month:")
    print(q("SELECT strftime(file_date,'%Y-%m') m, avg((StartLongLat IS NULL)::INT)*100 pct_start_null, count(*) n FROM ev GROUP BY 1 ORDER BY 1").to_string(index=False))
    print("start-null rate by duration bucket:")
    print(q("""SELECT CASE WHEN dur_s<60 THEN '<1m' WHEN dur_s<300 THEN '1-5m' WHEN dur_s<1800 THEN '5-30m'
        WHEN dur_s<7200 THEN '0.5-2h' ELSE '>=2h' END b, avg((StartLongLat IS NULL)::INT)*100 pct_start_null, count(*) n
        FROM ev GROUP BY 1 ORDER BY min(dur_s)""").to_string(index=False))

    # ---------------------------------------------------------------- 6
    h("6. TOP 20 REPEATED COORDINATES")
    for side, col in (("START", "StartLongLat"), ("END", "EndLongLat")):
        print(f"\n-- {side}")
        top = q(f"SELECT {col} c, count(*) n FROM ev WHERE {col} IS NOT NULL GROUP BY 1 ORDER BY n DESC LIMIT 20")
        lst = ",".join("'" + c + "'" for c in top.c)
        print(q(f"""SELECT {col} coord, count(*) n, round(count(*)*100.0/{int(n)},3) pct_all,
          round(median(dur_s)) med_dur_s, round(avg(dur_s)) mean_dur_s, round(quantile_cont(dur_s,0.9)) p90_dur_s,
          round(avg((StartLongLat=EndLongLat)::INT)*100,1) pct_start_eq_end,
          count(DISTINCT file_date) n_days
          FROM ev WHERE {col} IN ({lst}) GROUP BY 1 ORDER BY n DESC""").to_string(index=False))
    print("\nstart==end overall:", q("SELECT sum((StartLongLat=EndLongLat)::INT) n, avg((StartLongLat=EndLongLat)::INT)*100 pct FROM ev WHERE StartLongLat IS NOT NULL").to_string(index=False))
    print("distinct start coords:", q("SELECT count(DISTINCT StartLongLat) n FROM ev").n[0],
          "| share of rows in top-100 start coords:",
          round(q("SELECT sum(n) s FROM (SELECT count(*) n FROM ev WHERE StartLongLat IS NOT NULL GROUP BY StartLongLat ORDER BY n DESC LIMIT 100)").s[0] / n * 100, 2), "%")
    print("Algiers point 3.26144 , 36.79319 -> start:", q("SELECT count(*) n FROM ev WHERE StartLongLat='3.26144 , 36.79319'").n[0],
          " end:", q("SELECT count(*) n FROM ev WHERE EndLongLat='3.26144 , 36.79319'").n[0])

    # ---------------------------------------------------------------- 7
    h("7. DURATION QUANTILES")
    qs = [0.01, 0.05, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 0.999]
    qv = con.execute(f"SELECT quantile_cont(dur_s,{qs}) FROM ev").fetchone()[0]
    mm = q("SELECT max(dur_s) mx, avg(dur_s) mean FROM ev")
    print(pd.Series(dict(zip([f"p{p}" for p in qs], qv)) | {"max": mm.mx[0], "mean": mm["mean"][0]}, name="seconds").to_string())
    d = q("SELECT dur_s FROM ev WHERE dur_s>0 USING SAMPLE 2000000").dur_s.to_numpy()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(d, bins=np.logspace(0, np.log10(d.max() + 1), 80), color="#4C78A8")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("TotalDuration (s, log)"); ax.set_ylabel("events (log, 2M sample)")
    for s, l in ((60, "1 min"), (3600, "1 h"), (86400, "24 h")):
        ax.axvline(s, color="grey", ls=":"); ax.text(s, ax.get_ylim()[1], l, rotation=90, va="top", ha="right", fontsize=8)
    ax.set_title("Duration distribution (log-log)"); fig.tight_layout(); fig.savefig(C.FIG_DIR / "duration_hist.png", dpi=130); plt.close(fig)

    # ---------------------------------------------------------------- 8
    h("8. EVENTS PER DAY / WEEKDAY / HOUR")
    cal = pd.read_parquet(C.PROCESSED_DIR / "coverage_calendar.parquet")
    day = q("SELECT file_date date, count(*) n FROM ev GROUP BY 1")
    cal = cal.drop(columns="n_rows").merge(day, on="date", how="left")
    ev_days = cal[cal.has_file]
    print("events/day: min %d  median %d  max %d" % (ev_days.n.min(), ev_days.n.median(), ev_days.n.max()))
    print("lowest 5 days:\n", ev_days.nsmallest(5, "n")[["date", "weekday_name", "n"]].to_string(index=False))
    print("highest 5 days:\n", ev_days.nlargest(5, "n")[["date", "weekday_name", "n"]].to_string(index=False))
    wd = ev_days.groupby("weekday_name").n.agg(["count", "mean", "median"]).reindex(
        ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
    print(wd.to_string())
    wk, oth = ev_days[ev_days.is_weekend].n, ev_days[~ev_days.is_weekend].n
    print(f"mean/day weekend(Fri+Sat)={wk.mean():,.0f} other={oth.mean():,.0f} ratio={wk.mean()/oth.mean():.3f}")
    print(f"Friday/other={ev_days[ev_days.weekday==4].n.mean()/oth.mean():.3f}  Saturday/other={ev_days[ev_days.weekday==5].n.mean()/oth.mean():.3f}")
    print("\nDays that are not Fri/Sat but unusually low (< 50% of non-weekend median):")
    low = ev_days[(~ev_days.is_weekend) & (ev_days.n < 0.5 * oth.median())]
    print(low[["date", "weekday_name", "n"]].to_string(index=False) if len(low) else "none")
    hr = q("SELECT hour(st) h, (isodow(st) IN (5,6)) wkend, count(*) n FROM ev GROUP BY 1,2 ORDER BY 1,2")
    hp = hr.pivot(index="h", columns="wkend", values="n").rename(columns={False: "other_days", True: "fri_sat"})
    hp_share = hp / hp.sum() * 100
    print("\nshare of events by start hour (%):")
    print(hp_share.round(2).to_string())

    # figures
    fig, ax = plt.subplots(figsize=(12, 3.6))
    ax.bar(cal.date, cal.n.fillna(0), width=1, color=np.where(cal.is_weekend, "#E45756", "#4C78A8"))
    miss = cal[~cal.has_file]
    ax.bar(miss.date, [ax.get_ylim()[1]] * len(miss), width=1, color="none", edgecolor="grey", hatch="///", label="no file (no data)")
    ax.set_ylabel("events/day"); ax.set_title("Events per day (red = Fri/Sat, hatched = no file)"); ax.legend(loc="upper right")
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "events_per_day.png", dpi=130); plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
    axs[0].bar(wd.index.str[:3], wd["mean"], color=["#4C78A8"] * 4 + ["#E45756"] * 2 + ["#4C78A8"])
    axs[0].set_title("Mean events/day by weekday"); axs[1].plot(hp_share.index, hp_share.other_days, label="other days", color="#4C78A8")
    axs[1].plot(hp_share.index, hp_share.fri_sat, label="Fri+Sat", color="#E45756"); axs[1].set_title("Start-hour profile (% of day)")
    axs[1].set_xlabel("hour"); axs[1].legend(); fig.tight_layout(); fig.savefig(C.FIG_DIR / "weekday_hour.png", dpi=130); plt.close(fig)

    # ---------------------------------------------------------------- 9
    h("9. MIDNIGHT / MULTI-DAY EVENTS")
    print(q("""SELECT sum((date_trunc('day',en)>date_trunc('day',st))::INT) cross_midnight,
        sum((date_diff('day',date_trunc('day',st),date_trunc('day',en))>=2)::INT) spans_2plus_midnights,
        sum((dur_s>=86400)::INT) dur_ge_24h, sum((span_s>=86400)::INT) span_ge_24h,
        max(date_diff('day',date_trunc('day',st),date_trunc('day',en))) max_days_spanned FROM ev""").T.to_string(header=False))
    print("cross-midnight events by duration bucket:")
    print(q("""SELECT CASE WHEN dur_s<3600 THEN '<1h' WHEN dur_s<86400 THEN '1-24h' ELSE '>=24h' END b, count(*) n
        FROM ev WHERE date_trunc('day',en)>date_trunc('day',st) GROUP BY 1 ORDER BY min(dur_s)""").to_string(index=False))
    print("events >=24h: coordinate stats")
    print(q("""SELECT count(*) n, round(avg((StartLongLat IS NULL)::INT)*100,1) pct_start_null,
        round(avg((StartLongLat=EndLongLat)::INT)*100,1) pct_start_eq_end,
        count(DISTINCT EndLongLat) distinct_end_coords FROM ev WHERE dur_s>=86400""").to_string(index=False))
    print("top 8 longest events:")
    print(q("SELECT EventStartDate,EventStartTime,EventEndDate,TotalDuration,StartLongLat,EndLongLat FROM ev ORDER BY dur_s DESC NULLS LAST LIMIT 8").to_string(index=False))

    # ---------------------------------------------------------------- 10
    h("10. EventValue")
    print(q("""SELECT min(EventValue) min, max(EventValue) max, avg(EventValue) mean,
        sum((EventValue>={t})::INT) ge_threshold, sum((EventValue<0)::INT) negative, sum((EventValue=0)::INT) zero,
        sum((EventValue IS NULL)::INT) nulls FROM ev""".replace("{t}", str(C.SIGNAL_ANOMALY_MIN))).to_string(index=False))
    vc = q("SELECT floor(EventValue) v, count(*) n FROM ev GROUP BY 1 ORDER BY 1")
    print(vc.to_string(index=False))
    fig, ax = plt.subplots(figsize=(7, 3.5)); ax.bar(vc.v, vc.n, color="#4C78A8"); ax.set_yscale("log")
    ax.axvline(C.SIGNAL_ANOMALY_MIN, color="red", ls="--"); ax.set_xlabel("EventValue (%)"); ax.set_title("EventValue (log count)")
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "eventvalue.png", dpi=130); plt.close(fig)

    # coordinate density figure
    s = q("SELECT s_a lon, s_b lat FROM ev WHERE s_a IS NOT NULL USING SAMPLE 2000000")
    fig, ax = plt.subplots(figsize=(7, 6))
    hb = ax.hexbin(s.lon, s.lat, gridsize=120, bins="log", mincnt=1, cmap="viridis", extent=(-9, 12, 18, 38))
    ax.set_xlabel("lon"); ax.set_ylabel("lat"); ax.set_title("Start coordinates (2M sample, log count)"); fig.colorbar(hb)
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "coords_density.png", dpi=130); plt.close(fig)
    print("\nfigures ->", C.FIG_DIR)


if __name__ == "__main__":
    import traceback
    try:
        main()
    except BaseException:
        traceback.print_exc(file=sys.__stdout__)
        raise
