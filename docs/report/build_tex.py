"""Convert the full REPORT.md into docs/report/report_full.tex (the short report is build_short.py -> report.tex) (pdfLaTeX, figures from docs/figures/).

Usage:  python docs/report/build_tex.py
Then compile docs/report/report_full.tex with pdflatex (twice, for the table of contents).

The converter only handles the Markdown that REPORT.md uses: headings, paragraphs, bullet lists
(with indented continuation lines), pipe tables, a blockquote, **bold**, *italic*, `code`.
The text is copied, never rewritten, so every number stays the one computed by the pipeline.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "REPORT.md"
OUT = Path(__file__).resolve().parent / "report_full.tex"
FIG_DIR = ROOT / "docs" / "figures"

# Figures: file -> caption. Placed after the first block that mentions the file name,
# or after the first block containing one of the trigger strings below.
FIGURES = {
    "coords_density.png": "Start coordinates (2M-event sample, log count): the fleet's roads and the dense north.",
    "duration_hist.png": "Distribution of TotalDuration (log-log, 2M-event sample), with 1 min, 1 h and 24 h marks.",
    "events_per_day.png": "Events per day. Red: Friday/Saturday; hatched: no file (no data, not zero events).",
    "weekday_hour.png": "Mean events per day by weekday, and start-hour profile (Fri+Sat vs other days).",
    "eventvalue.png": "EventValue distribution (log count): piled against the 30\\% trigger.",
    "dashboard_linked.png": "Linked views: one time / weekday-hour selection drives the map, KPIs, timelines and calendar.",
    "dashboard_linked_below.png": "Views below the fold: detail timeline, calendar heatmap and weekday $\\times$ hour grid.",
    "dashboard_compare.png": "Period comparison (A vs B): hexagons coloured by the change in share of the period's events.",
    "dashboard_layers.png": "Map layers: mobile\\_long start$\\rightarrow$end lines and rule-based anomaly points.",
    "dashboard_inspector.png": "Hexagon inspector: numbers, duration histogram, segment classes, anomaly flags and event table.",
    "dashboard_depot.png": "Depot / stuck-GPS explanation in the inspector.",
    "dashboard_overview.png": "The demo screen at 1366 $\\times$ 768: KPI row, map, filter sidebar, Top dead zones and docked timeline.",
    "dashboard_surges.png": "Duration surges on the timeline (model estimate); here 9 Sep 2023 is selected.",
    "dashboard_surge_hover.png": "Surge tooltip: actual vs expected hours, \\% above, z and driver.",
    "anomaly_score_dist.png": "Raw IsolationForest score per model, with rule-flagged events overlaid.",
    "dashboard_anomaly_scores.png": "Map layer ``Anomaly scores (model)'' with the score slider.",
    "dashboard_anomaly_inspector.png": "Inspector with anomaly-score summary and score / main-reason columns.",
    "forecast_feature_importance.png": "LightGBM feature importance (share of total gain).",
    "dashboard_forecast.png": "Map layer ``Predicted hotspots (model)'' with the model performance card and top 10 list.",
    "dashboard_forecast_inspector.png": "Inspector: actual vs predicted share with the p10--p90 band (Illizi).",
    "dashboard_time_detail.png": "Detail timeline: events per day with a 7-day mean (missing and partial days skipped), and mean minutes per event with its p25--p75 band.",
    "dashboard_time_calendar_heat.png": "Calendar ``vs typical day'' (diverging, centred at $\\times$1) and weekday $\\times$ hour as each weekday's hourly shares.",
    "dashboard_time_heat_dur.png": "Weekday $\\times$ hour, mean minutes per event.",
    "dashboard_time_compare.png": "Compare mode: A and B overlaid by day of period, B aligned to A by weekday.",
    "dashboard_time_classes.png": "Stationary vs mobile: class mix of the period and weekly share lines.",
    "dashboard_time_classes_hour.png": "Stationary vs mobile by hour of day.",
    "dashboard_time_horizon.png": "Top dead zones over time: daily events relative to each cell's own median (horizon chart).",
    "dashboard_time_horizon_click.png": "After clicking the first horizon row: the map flies to Bab Ezzouar and the inspector opens.",
}
TRIGGERS = {
    "Longitude-first confirmed": ["coords_density.png"],
    "Quantiles (s): p5": ["duration_hist.png"],
    "Mean events per file: Mon": ["events_per_day.png", "weekday_hour.png"],
    "Range 0 -> 29, mean 26.4": ["eventvalue.png"],
    "One selection lives in a `dcc.Store`": ["dashboard_linked.png"],
    "**Calendar heatmap.**": ["dashboard_linked_below.png"],
    "**Why shares.**": ["dashboard_compare.png"],
    "**Layers** (sidebar)": ["dashboard_layers.png"],
    "Clicking a hexagon (any resolution)": ["dashboard_inspector.png"],
    "**Depot explanation.**": ["dashboard_depot.png"],
}

# Non-ASCII characters of REPORT.md -> LaTeX. Unknown ones stop the build (nothing slips through).
UNICODE = {
    "\u2014": "---", "\u2013": "--", "\u2192": r"$\rightarrow$", "\u2190": r"$\leftarrow$",
    "\u00d7": r"$\times$", "\u2265": r"$\geq$", "\u2264": r"$\leq$", "\u2191": r"$\uparrow$",
    "\u2193": r"$\downarrow$", "\u2229": r"$\cap$", "\u0394": r"$\Delta$", "\u00b0": r"\textdegree{}",
    "\u00b7": r"\textperiodcentered{}", "\u2630": r"$\equiv$", "\u00e9": r"\'e", "\u00ef": r'\"i',
    "\u00e8": r"\`e", "\u00e0": r"\`a", "\u2019": "'", "\u2018": "`", "\u201c": "``", "\u201d": "''",
    "\u2026": r"\ldots{}", "\u00a0": "~", "\u2248": r"$\approx$", "\u00b1": r"$\pm$",
}
ESC = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
       "{": r"\{", "}": r"\}", "~": r"$\sim$", "^": r"\textasciicircum{}", "|": r"\textbar{}",
       "<": r"\textless{}", ">": r"\textgreater{}"}
ARROWS = [("<->", "\x00LR\x00"), ("->", "\x00R\x00"), ("<-", "\x00L\x00"), (">=", "\x00GE\x00"),
          ("<=", "\x00LE\x00"), ("+/-", "\x00PM\x00")]
ARROWS_TEX = {"LR": r"$\leftrightarrow$", "R": r"$\rightarrow$", "L": r"$\leftarrow$",
              "GE": r"$\geq$", "LE": r"$\leq$", "PM": r"$\pm$"}


def esc(text: str) -> str:
    out = []
    for ch in text:
        if ch in ESC:
            out.append(ESC[ch])
        elif ord(ch) > 127:
            if ch not in UNICODE:
                sys.exit(f"unmapped character {ch!r} (U+{ord(ch):04X}) in REPORT.md")
            out.append(UNICODE[ch])
        else:
            out.append(ch)
    return "".join(out)


def code(text: str) -> str:
    """Inline code: monospace, breakable after _ . / so long identifiers do not overflow."""
    s = esc(text)
    for sep in (r"\_", ".", "/", "-"):
        s = s.replace(sep, sep + r"\allowbreak{}")
    return r"\texttt{" + s + "}"


def inline(text: str) -> str:
    """Markdown inline markup -> LaTeX. Code spans are protected first."""
    spans: list[str] = []

    def keep(tex: str) -> str:
        spans.append(tex)
        return f"\x01{len(spans) - 1}\x01"

    text = re.sub(r"`([^`]+)`", lambda m: keep(code(m.group(1))), text)
    for a, b in ARROWS:
        text = text.replace(a, b)
    text = text.replace("...", "\x00DOTS\x00")
    text = re.sub(r'"([^"\n]*)"', "\x00OQ\x00\\1\x00CQ\x00", text)
    text = re.sub(r"\*\*(.+?)\*\*", "\x00B\x00\\1\x00/B\x00", text)
    text = re.sub(r"(?<![\w*])\*(?!\s)([^*\n]+?)(?<!\s)\*(?![\w*])", "\x00I\x00\\1\x00/I\x00", text)
    text = esc(text)
    repl = {"DOTS": r"\ldots{}", "OQ": "``", "CQ": "''", "B": r"\textbf{", "/B": "}",
            "I": r"\emph{", "/I": "}", **ARROWS_TEX}
    text = re.sub(r"\x00([^\x00]+)\x00", lambda m: repl[m.group(1)], text)
    return re.sub(r"\x01(\d+)\x01", lambda m: spans[int(m.group(1))], text)


def plain(text: str) -> str:
    """Heading text for PDF bookmarks: no markup."""
    t = re.sub(r"[`*]", "", text)
    for a, b in ARROWS:
        t = t.replace(a, b)
    t = esc(t)
    return re.sub(r"\x00([^\x00]+)\x00", lambda m: {"R": "to", "L": "from"}.get(m.group(1), ""), t)


def heading(text: str) -> str:
    tex, pdf = inline(text), plain(text)
    return tex if tex == pdf else rf"\texorpdfstring{{{tex}}}{{{pdf}}}"


def table(rows: list[str]) -> str:
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    head, body = cells[0], [r for r in cells[2:]]
    n = len(head)
    head_tex = " & ".join(inline(c) for c in head) + r" \\"
    body_tex = "\n".join(" & ".join(inline(c) for c in r) + r" \\" for r in body)
    if n <= 4:
        cols = "l" + r">{\raggedright\arraybackslash}X" * (n - 1)
        tab = (rf"\begin{{tabularx}}{{\linewidth}}{{{cols}}}" "\n\\toprule\n" + head_tex
               + "\n\\midrule\n" + body_tex + "\n\\bottomrule\n\\end{tabularx}")
    else:
        tab = (r"\begin{adjustbox}{max width=\linewidth}" "\n" rf"\begin{{tabular}}{{{'l' * n}}}" "\n\\toprule\n"
               + head_tex + "\n\\midrule\n" + body_tex + "\n\\bottomrule\n\\end{tabular}\n\\end{adjustbox}")
    return "\\begin{center}\\small\n" + tab + "\n\\end{center}"


def figure(name: str) -> str:
    if not (FIG_DIR / name).exists():
        sys.exit(f"missing figure docs/figures/{name}")
    width = r"0.95\linewidth" if name.startswith("dashboard") or name == "events_per_day.png" else r"0.72\linewidth"
    return (r"\begin{figure}[htbp]" "\n\\centering\n"
            rf"\includegraphics[width={width},height=0.42\textheight,keepaspectratio]{{{name}}}" "\n"
            rf"\caption{{{FIGURES[name]}}}" "\n" rf"\label{{fig:{name[:-4]}}}" "\n\\end{figure}")


def itemize(items: list[list]) -> str:
    """Bullet list with one nesting level; a level-1 item that follows level-0 text continues that same \\item."""
    out, sub = ["\\begin{itemize}"], False
    for level, text in items:
        if level == 1 and not sub:
            out.append("\\begin{itemize}")
            sub = True
        elif level == 0 and sub:
            out.append("\\end{itemize}")
            sub = False
        out.append(r"\item " + inline(text))
    if sub:
        out.append("\\end{itemize}")
    out.append("\\end{itemize}")
    return "\n".join(out)


def blocks(lines: list[str]):
    """Yield (kind, payload) for: h1/h2/h3, quote, table, list, para, blank."""
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if not line:
            i += 1
            continue
        m = re.match(r"^(#{1,3}) (.*)$", line)
        if m:
            yield f"h{len(m.group(1))}", m.group(2)
            i += 1
        elif line.startswith(">"):
            yield "quote", line.lstrip("> ")
            i += 1
        elif line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append(lines[i].rstrip())
                i += 1
            yield "table", rows
        elif line.startswith("- "):
            items: list[list] = []                       # [level, text]; level 1 = "  - " sub-item
            while i < len(lines) and lines[i].strip():
                cur = lines[i].rstrip()
                if cur.startswith("- "):
                    items.append([0, cur[2:]])
                elif re.match(r"^ {2,4}- ", cur) and items:
                    items.append([1, cur.strip()[2:]])
                elif cur.startswith((" ", "\t")) and items:
                    items[-1][1] += " " + cur.strip()
                else:
                    break
                i += 1
            yield "list", items
        else:
            para = [line]
            i += 1
            while (i < len(lines) and lines[i].strip() and not re.match(r"^(#|>|\||- )", lines[i])):
                para.append(lines[i].rstrip())
                i += 1
            yield "para", " ".join(para)


PREAMBLE = r"""\documentclass[11pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage[margin=2.2cm]{geometry}
\usepackage{microtype}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{tabularx}
\usepackage{array}
\usepackage{adjustbox}
\usepackage{enumitem}
\usepackage{caption}
\usepackage{textcomp}
\usepackage{xcolor}
\usepackage[hidelinks]{hyperref}
\graphicspath{{../figures/}}
\setlist{itemsep=2pt,topsep=4pt}
\setlength{\parskip}{4pt}
\setlength{\parindent}{0pt}
\captionsetup{font=small,labelfont=bf}
\emergencystretch=2em
\newcommand{\todo}[1]{\textcolor{red!70!black}{\textit{[#1]}}}
"""


def convert(md: str) -> str:
    out: list[str] = []
    title = "Report"
    pending: list[str] = []          # figures waiting for the end of the current block
    placed: set[str] = set()
    last_heading: str | None = None  # to detect empty subsections
    body_since_heading = False

    def flush_empty(next_kind: str = "h2"):
        # a section that goes straight into its first subsection is not empty
        if (last_heading == "h3" or (last_heading == "h2" and next_kind == "h2")) and not body_since_heading:
            out.append(r"\todo{This section is still empty in REPORT.md.}")

    for kind, payload in blocks(md.splitlines()):
        if kind == "h1":
            title = payload.split("\u2014", 1)[-1].strip()
            continue
        if kind in ("h2", "h3"):
            flush_empty(kind)
            text = re.sub(r"^\d+(\.\d+)*\.?\s+", "", payload)
            cmd = "section" if kind == "h2" else "subsection"
            out.append(f"\n\\{cmd}{{{heading(text)}}}")
            last_heading, body_since_heading = kind, False
            continue
        body_since_heading = True
        raw = payload if isinstance(payload, str) else "\n".join(x if isinstance(x, str) else x[1] for x in payload)
        if kind == "quote":
            out.append(r"\begin{quote}\itshape " + inline(payload) + r"\end{quote}")
        elif kind == "table":
            out.append(table(payload))
        elif kind == "list":
            out.append(itemize(payload))
        else:
            m = re.fullmatch(r"\*\*([^*]+)\*\*", payload)
            if m:
                out.append(rf"\paragraph{{{inline(m.group(1))}}}\mbox{{}}\\[-2pt]")
            elif payload.startswith("_") and payload.endswith("_"):
                out.append(r"\emph{" + inline(payload[1:-1]) + "}")
            else:
                out.append(inline(payload))
        # figures for this block
        for trig, names in TRIGGERS.items():
            if trig in raw:
                pending += names
        pending += [n for n in FIGURES if n in raw]
        for n in pending:
            if n not in placed:
                out.append(figure(n))
                placed.add(n)
        pending = []
    flush_empty()

    missing = [n for n in FIGURES if n not in placed]
    if missing:
        sys.exit(f"figures never placed: {missing}")
    head = (PREAMBLE + "\n\\title{" + inline(title) + "}\n"
            "\\author{HAICK 2026 --- Spatio-Temporal GSM Data Visualization}\n\\date{\\today}\n\n"
            "\\begin{document}\n\\maketitle\n\\tableofcontents\n\\clearpage\n")
    return head + "\n\n".join(out) + "\n\n\\end{document}\n"


if __name__ == "__main__":
    OUT.write_text(convert(SRC.read_text(encoding="utf-8")), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")
