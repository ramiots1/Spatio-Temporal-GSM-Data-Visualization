"""Convert REPORT_short.md (repo root) into docs/report/report.tex, the same content as a PDF.

Usage:  python docs/report/build_short.py
Then:   tectonic docs/report/report.tex      (or: cd docs/report && pdflatex report.tex, twice, or Overleaf)

The Markdown file is the single source: the text is copied, never rewritten, so both formats say the same thing.
The converter handles only what REPORT_short.md uses:
  - a header block (title line "# ...", then subtitle, team, members, date and repository lines) -> text-only cover page,
    then a table of contents page;
  - "## N. Title" / "### N.M Title" headings (LaTeX numbers them itself; the numbers in the Markdown must match);
  - paragraphs, "- " bullet lists, "1. " numbered lists, pipe tables (-> xltabular, header repeated on every page);
  - figures: one or more consecutive image lines "![alt](docs/figures/x.png)" followed by a caption line
    "*Figure N. ...*" (N must count up from 1; LaTeX numbers its own captions the same way);
  - **bold**, *italic*, `code`, [text](url).
Style rules are enforced: an em dash, an en dash or "--" anywhere in the text stops the build.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "REPORT_short.md"
OUT = Path(__file__).resolve().parent / "report.tex"

UNICODE = {
    "\u2192": r"$\rightarrow$", "\u00d7": r"$\times$", "\u2265": r"$\geq$", "\u2264": r"$\leq$",
    "\u2191": r"$\uparrow$", "\u2193": r"$\downarrow$", "\u2212": r"$-$", "\u00b7": r"\textperiodcentered{}",
    "\u00e9": r"\'e", "\u00ef": r'\"i', "\u00e8": r"\`e", "\u00e0": r"\`a", "\u2019": "'", "\u2026": r"\ldots{}",
    "\u00a0": "~", "\u2248": r"$\approx$", "\u00b1": r"$\pm$", "\u2229": r"$\cap$", "\u0394": r"$\Delta$",
    "\u00b0": r"\textdegree{}",
}
FORBIDDEN = {"\u2014": "em dash", "\u2013": "en dash"}
ESC = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
       "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "|": r"\textbar{}",
       "<": r"\textless{}", ">": r"\textgreater{}"}
# figure width (fraction of \linewidth); default for screenshots 0.86
WIDTH = {"anomaly_reasons_top1.png": 0.58, "forecast_contrib_global.png": 0.78, "dashboard_surge_hover.png": 0.62,
         "report/surges.png": 0.62, "report/map_zoom.png": 0.56, "report/layers.png": 0.56, "report/inspector.png": 0.33,
         "report/forecast_inspector.png": 0.33, "report/anomaly_scores.png": 0.62, "report/forecast.png": 0.62}
DEFAULT_WIDTH = 0.6
STRIP_WIDTH = 0.92                     # wide, short dashboard strips (below-the-fold charts)


def fail(msg: str) -> None:
    sys.exit(f"build_short: {msg}")


def esc(text: str) -> str:
    out = []
    for ch in text:
        if ch in FORBIDDEN:
            fail(f"{FORBIDDEN[ch]} found in: {text[:80]!r}")
        if ch in ESC:
            out.append(ESC[ch])
        elif ord(ch) > 127:
            if ch not in UNICODE:
                fail(f"unmapped character {ch!r} (U+{ord(ch):04X})")
            out.append(UNICODE[ch])
        else:
            out.append(ch)
    return "".join(out)


def code(text: str) -> str:
    s = esc(text)
    for sep in (r"\_", ".", "/"):
        s = s.replace(sep, sep + r"\allowbreak{}")
    return r"\texttt{" + s + "}"


def inline(text: str) -> str:
    if "--" in re.sub(r"`[^`]*`", "", text):
        fail(f'"--" found in: {text[:80]!r}')
    spans: list[str] = []

    def keep(tex: str) -> str:
        spans.append(tex)
        return f"\x01{len(spans) - 1}\x01"

    text = re.sub(r"`([^`]+)`", lambda m: keep(code(m.group(1))), text)
    text = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", lambda m: keep(r"\href{" + m.group(2) + "}{" + esc(m.group(1)) + "}"), text)
    text = re.sub(r"(?<![\w(])(https?://\S+?)(?=[\s,;)]|$)", lambda m: keep(r"\url{" + m.group(1) + "}"), text)
    text = re.sub(r"(?<![\w.\-])-(?=\d)", "\x00MINUS\x00", text)          # a minus sign, not a hyphen
    text = text.replace("...", "\x00DOTS\x00")
    text = re.sub(r'"([^"\n]*)"', "\x00OQ\x00\\1\x00CQ\x00", text)
    text = re.sub(r"\*\*(.+?)\*\*", "\x00B\x00\\1\x00/B\x00", text)
    text = re.sub(r"(?<![\w*])\*(?!\s)([^*\n]+?)(?<!\s)\*(?![\w*])", "\x00I\x00\\1\x00/I\x00", text)
    text = esc(text)
    repl = {"DOTS": r"\ldots{}", "OQ": "``", "CQ": "''", "B": r"\textbf{", "/B": "}", "I": r"\emph{", "/I": "}",
            "MINUS": r"$-$"}
    text = re.sub(r"\x00([^\x00]+)\x00", lambda m: repl[m.group(1)], text)
    return re.sub(r"\x01(\d+)\x01", lambda m: spans[int(m.group(1))], text)


def plain(text: str) -> str:
    """Heading text for PDF bookmarks: no markup, no math."""
    return esc(re.sub(r"[`*]", "", text).replace("\u00d7", "x"))


def heading(text: str) -> str:
    tex, pdf = inline(text), plain(text)
    return tex if tex == pdf else rf"\texorpdfstring{{{tex}}}{{{pdf}}}"


NUM = re.compile(r"^[\s$\-+\u2212~]*[\d.,]+\s*(%|\\%|h|s|min|pp|km/h)?[\s*]*$")


def table(rows: list[str]) -> str:
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    head, body = cells[0], cells[2:]
    n = len(head)
    numeric = [all(NUM.match(r[j].replace("**", "")) for r in body if j < len(r) and r[j]) for j in range(n)]
    if all(numeric[1:]) and n > 1:
        xcols = [0]
    else:
        xcols = [j for j in range(n) if not numeric[j]] or [0]
    # X columns share the width in proportion to their mean text length (sqrt-damped), so long text gets room
    length = {j: (sum(len(r[j]) for r in body if j < len(r)) / max(len(body), 1)) ** 0.5 + 2 for j in xcols}
    tot = sum(length.values())
    spec = []
    for j in range(n):
        if j in xcols:
            w = len(xcols) * length[j] / tot
            spec.append(rf">{{\hsize={w:.3f}\hsize\raggedright\arraybackslash}}X")
        else:
            spec.append("r")
    head_tex = " & ".join(r"\textbf{" + inline(c.replace("**", "")) + "}" for c in head) + r" \\"
    body_tex = "\n".join(" & ".join(inline(c) for c in r) + r" \\" for r in body)
    size = "\\footnotesize" if n >= 4 else "\\small"
    return ("{" + size + "\\setlength{\\tabcolsep}{4pt}\n"
            rf"\begin{{xltabular}}{{\linewidth}}{{{''.join(spec)}}}" "\n\\toprule\n" + head_tex + "\n\\midrule\n\\endfirsthead\n"
            "\\toprule\n" + head_tex + "\n\\midrule\n\\endhead\n\\bottomrule\n\\endlastfoot\n" + body_tex
            + "\n\\end{xltabular}}")


def figure(images: list[tuple[str, str]], caption: str, place: str = "!htbp") -> str:
    parts = []
    for _alt, path in images:
        f = ROOT / path
        if not f.exists():
            fail(f"missing figure {path}")
        name = f.relative_to(ROOT / "docs" / "figures").as_posix()
        from struct import unpack
        with open(f, "rb") as fh:
            w, h = unpack(">II", fh.read(24)[16:24])
        width = WIDTH.get(name, STRIP_WIDTH if w / h > 3 else DEFAULT_WIDTH)
        parts.append(rf"\includegraphics[width={width}\linewidth]{{{name}}}")
    body = "\\\\[4pt]\n".join(parts)
    return ("\\begin{figure}[" + place + "]\n\\centering\n" + body + "\n" + rf"\caption{{{inline(caption)}}}" + "\n\\end{figure}")


def blocks(lines: list[str]):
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
        elif line.startswith("```"):
            i += 1
            code_lines = []
            while i < len(lines) and not lines[i].startswith("```"):
                code_lines.append(lines[i].rstrip())
                i += 1
            i += 1
            yield "code", code_lines
        elif line.startswith("!["):
            imgs = []
            while i < len(lines) and lines[i].startswith("!["):
                mm = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$", lines[i].strip())
                if not mm:
                    fail(f"bad image line {lines[i]!r}")
                imgs.append((mm.group(1), mm.group(2)))
                i += 1
            while i < len(lines) and not lines[i].strip():
                i += 1
            cap = lines[i].strip() if i < len(lines) else ""
            mm = re.match(r"^\*Figure (\d+)\. (.+)\*$", cap)
            if not mm:
                fail(f"image(s) {imgs} not followed by a '*Figure N. ...*' caption line")
            i += 1
            yield "figure", (int(mm.group(1)), imgs, mm.group(2))
        elif line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append(lines[i].rstrip())
                i += 1
            yield "table", rows
        elif re.match(r"^(- |\d+\. )", line):
            ordered = bool(re.match(r"^\d+\. ", line))
            items: list[str] = []
            pat = r"^\d+\. " if ordered else r"^- "
            while i < len(lines) and lines[i].strip():
                cur = lines[i].rstrip()
                if re.match(pat, cur):
                    items.append(re.sub(pat, "", cur))
                elif cur.startswith((" ", "\t")) and items:
                    items[-1] += " " + cur.strip()
                else:
                    break
                i += 1
            yield ("enum" if ordered else "list"), items
        else:
            para = [line]
            i += 1
            while i < len(lines) and lines[i].strip() and not re.match(r"^(#|\||- |\d+\. |!\[)", lines[i]):
                para.append(lines[i].rstrip())
                i += 1
            yield "para", " ".join(para)


PREAMBLE = r"""\documentclass[10pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[margin=2cm]{geometry}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{array}
\usepackage{xltabular}
\usepackage{enumitem}
\usepackage{float}
\usepackage[hidelinks]{hyperref}
\graphicspath{{../figures/}}
\setlist{itemsep=1pt,topsep=3pt,parsep=0pt}
\setlength{\parskip}{3pt}
\setlength{\parindent}{0pt}
\setlength{\textfloatsep}{8pt plus 2pt minus 2pt}
\setlength{\floatsep}{8pt plus 2pt minus 2pt}
\setlength{\intextsep}{8pt plus 2pt minus 2pt}
\renewcommand{\topfraction}{0.9}
\renewcommand{\bottomfraction}{0.8}
\renewcommand{\textfraction}{0.07}
\renewcommand{\floatpagefraction}{0.85}
\setcounter{topnumber}{3}
\setcounter{totalnumber}{4}
\emergencystretch=2em
\urlstyle{same}
"""


def cover(title: str, lines: list[str]) -> str:
    if len(lines) != 5:
        fail(f"header block must have 5 lines (subtitle, team, members, date, repository), found {len(lines)}: {lines}")
    sub, team, members, date, repo = lines
    team = re.sub(r"^Team:?\s*", "", team).replace("**", "")
    return ("\\pagenumbering{Alph}\n\\begin{titlepage}\n\\centering\n\\vspace*{5cm}\n"
            rf"{{\Huge\bfseries {inline(title)}\par}}" "\n\\vspace{0.8cm}\n"
            rf"{{\large {inline(sub.replace('**', ''))}\par}}" "\n\\vspace{2.2cm}\n"
            r"{\large Team\par}" "\n\\vspace{0.2cm}\n" rf"{{\fontsize{{34}}{{40}}\selectfont {inline(team)}\par}}" "\n\\vspace{1.2cm}\n"
            rf"{{\large {inline(members)}\par}}" "\n\\vfill\n"
            rf"{{\large {inline(date)}\par}}" "\n\\vspace{0.3cm}\n"
            rf"{{{inline(repo)}\par}}" "\n\\vspace*{1cm}\n\\end{titlepage}\n"
            "\\pagenumbering{roman}\n\\tableofcontents\n\\clearpage\n\\pagenumbering{arabic}\n")


def convert(md: str) -> str:
    lines = md.splitlines()
    title, header, k = None, [], 0
    for k, line in enumerate(lines):
        if line.startswith("# "):
            title = line[2:].strip()
        elif line.startswith("## "):
            break
        elif line.strip() and title is not None and not line.startswith("PDF version:"):
            header.append(re.sub(r"^#+\s*", "", line.strip()))
    if title is None:
        fail("no '# Title' line")
    out, fig_n = [], 0
    bl = list(blocks(lines[k:]))
    for idx, (kind, payload) in enumerate(bl):
        if kind in ("h2", "h3"):
            m = re.match(r"^((?:\d+\.)+\d*|\d+)\.?\s+(.*)$", payload)
            text = m.group(2) if m else payload
            star = "" if m else "*"
            cmd = "section" if kind == "h2" else "subsection"
            out.append(f"\n\\{cmd}{star}{{{heading(text)}}}" + ("" if m else f"\n\\addcontentsline{{toc}}{{{cmd}}}{{{plain(text)}}}"))
        elif kind == "figure":
            n, imgs, cap = payload
            fig_n += 1
            if n != fig_n:
                fail(f"figure numbers out of order: expected {fig_n}, found {n}")
            # a float still pending when a page-breaking xltabular starts overflows the page: pin such figures here
            nxt = next((kd for kd, _ in bl[idx + 1:] if kd in ("table", "h2", "h3")), None)
            out.append(figure(imgs, cap, "H" if nxt == "table" else "!htbp"))
        elif kind == "table":
            out.append(table(payload))
        elif kind == "code":
            for ln in payload:
                if any(ord(ch) > 127 for ch in ln):
                    fail(f"non-ASCII character in code block: {ln!r}")
            out.append("{\\small\n\\begin{verbatim}\n" + "\n".join(payload) + "\n\\end{verbatim}}")
        elif kind in ("list", "enum"):
            env = "enumerate" if kind == "enum" else "itemize"
            out.append(f"\\begin{{{env}}}\n" + "\n".join(r"\item " + inline(t) for t in payload) + f"\n\\end{{{env}}}")
        elif kind == "h1":
            fail("only one '# ' title line is allowed")
        else:
            out.append(inline(payload))
    return (PREAMBLE + "\n\\begin{document}\n" + cover(title, header) + "\n\n".join(out) + "\n\n\\end{document}\n")


if __name__ == "__main__":
    OUT.write_text(convert(SRC.read_text(encoding="utf-8")), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")
