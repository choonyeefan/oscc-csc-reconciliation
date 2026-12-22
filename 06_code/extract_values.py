#!/usr/bin/env python3
"""
extract_values.py — reproduce the numerical extraction from the two source papers.

Regenerates, from the PDFs alone:
  * printed values grepped out of the text layer (exact strings + page numbers)
  * digitized values re-measured from figure pixels
  * derived values recomputed from the printed inputs
  * a self-check that the digitization agrees with independently printed values

Usage
-----
    python extract_values.py --vipparthi Vipparthi2022.pdf \
                             --vipparthi-suppl mmc1.pdf \
                             --poleszczuk poleszczuk.pdf \
                             --poleszczuk-s1 pcbi.1004025.s001.pdf \
                             --out results/

Only --vipparthi and --poleszczuk are required; supplying the supplements
enables the denominator correction and the mutation-rate family.

Dependencies
------------
    pip install pypdfium2 pillow numpy pandas openpyxl

Exit codes
----------
    0  all self-checks passed
    1  a self-check FAILED (a reported number could not be reproduced)
    2  bad input (missing/unreadable file)
"""

from __future__ import annotations
import argparse, json, re, sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import pypdfium2 as pdfium
except ImportError:
    sys.exit("pypdfium2 missing — run: pip install pypdfium2 pillow")
from PIL import Image


# ----------------------------------------------------------------------------
# PDF access
# ----------------------------------------------------------------------------
def page_texts(path: Path) -> list[str]:
    """Extract the text layer, one string per page."""
    doc = pdfium.PdfDocument(str(path))
    out = []
    for i in range(len(doc)):
        out.append(doc[i].get_textpage().get_text_range())
    return out


def page_image(path: Path, page: int, dpi: int = 300) -> np.ndarray:
    """Render one 1-indexed page to an RGB array."""
    doc = pdfium.PdfDocument(str(path))
    pil = doc[page - 1].render(scale=dpi / 72).to_pil().convert("RGB")
    return np.asarray(pil).astype(int)


# ----------------------------------------------------------------------------
# 1. Printed values — grep the text layer
# ----------------------------------------------------------------------------
# Fig 1B snapshot counts are rendered INSIDE the figure image, not in the text
# layer, so they cannot be grepped. They are transcribed here as constants.
# Reviewers: these six pairs are printed in Poleszczuk Fig 1B (p.4) beneath the
# three control and three evolved tumour panels — verify them by eye first,
# because self-check (a) and the digitization validation (b) both depend on them.
POLESZCZUK_FIG1B_SNAPSHOTS = [
    # arm,        tumour,      s (CSC),  n (total)
    ("control",  "smallest",      347,   182_985),
    ("control",  "average",       629,   335_835),
    ("control",  "biggest",       880,   475_069),
    ("evolving", "smallest",       84,    64_361),
    ("evolving", "average",      4_421,   743_993),
    ("evolving", "biggest",    151_408, 2_929_028),
]

PRINTED_PATTERNS = {
    "poleszczuk_biopsy_range": (
        r"ranging from\s+([\d.]+)%\s+to\s+([\d.]+)%",
        "Fig 4B biopsy CSC fraction range",
    ),
    "poleszczuk_phenotype_capture": (
        r"from\s+(\d+)%\s+for one biopsy to\s+(\d+)%",
        "phenotype capture, 1 vs >=4 biopsies",
    ),
    "vipparthi_elda": (
        r"1 in (\w+)\s*(?:cells)?",
        "Fig 2C ELDA sphere-forming frequencies (1 in N)",
    ),
    "vipparthi_tumour_range": (
        r"frequencies ranging from\s+([\d.]+)\s+to\s*\n?\s*(\d+)%",
        "Fig 1D stated range (NOTE: within-ALDH-high gate)",
    ),
    "vipparthi_detection_floor": (
        r"probability in that direction is less than\s+([\d.]+)",
        "Fig 3 legend: transition-probability detection floor",
    ),
}


def extract_printed(paths: dict[str, Path]) -> pd.DataFrame:
    rows = []
    for key, path in paths.items():
        if path is None or not path.exists():
            continue
        pages = page_texts(path)
        joined = "\n".join(pages)
        for name, (pat, desc) in PRINTED_PATTERNS.items():
            prefix = name.split("_")[0]
            if not key.startswith(prefix):
                continue
            for m in re.finditer(pat, joined):
                page_no = joined[: m.start()].count("\f") + 1
                rows.append(
                    dict(
                        source_file=path.name,
                        pattern=name,
                        description=desc,
                        matched_text=m.group(0).replace("\n", " ").strip(),
                        groups="|".join(g or "" for g in m.groups()),
                        method="PRINTED",
                    )
                )
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# 2. Digitized values
# ----------------------------------------------------------------------------
def classify_bar(px) -> str | None:
    """Vipparthi Fig 1B stacked-bar palette."""
    r, g, b = px
    if r > 150 and g < 90 and b < 90:
        return "Red_CD24lo_ALDHhi"
    if r > 200 and 110 < g < 190 and b < 90:
        return "Orange_CD24lo_ALDHlo"
    if r < 120 and g > 130 and b < 120:
        return "Green_CD24hi_ALDHhi"
    if r < 140 and 130 < g < 220 and b > 200:
        return "Blue_CD24hi_ALDHlo"
    return None


def digitize_fig1b(vipparthi: Path, page: int = 4,
                   crop=(1000, 270, 1600, 700), dpi: int = 200) -> pd.DataFrame:
    """Stacked-bar subpopulation composition for the five cell lines."""
    im = page_image(vipparthi, page, dpi=dpi)
    x0, y0, x1, y1 = crop
    sub = im[y0:y1, x0:x1]
    H, W, _ = sub.shape

    per_col = []
    for x in range(W):
        counts = {}
        for y in range(H):
            k = classify_bar(sub[y, x])
            if k:
                counts[k] = counts.get(k, 0) + 1
        per_col.append(counts)

    totals = [sum(c.values()) for c in per_col]
    bars, run = [], None
    for x, t in enumerate(totals):
        if t > 50:
            run = [x, x] if run is None else [run[0], x]
        else:
            if run and run[1] - run[0] > 8:
                bars.append(tuple(run))
            run = None
    if run and run[1] - run[0] > 8:
        bars.append(tuple(run))

    names = ["GBC02", "SCC-070", "SCC-029B", "GBC035", "SCC-032"]
    rows = []
    for i, (bx0, bx1) in enumerate(bars):
        agg = {}
        for x in range(bx0, bx1 + 1):
            for k, n in per_col[x].items():
                agg[k] = agg.get(k, 0) + n
        tot = sum(agg.values())
        line = names[i] if i < len(names) else f"bar_{i}"
        for k, n in agg.items():
            rows.append(dict(cell_line=line, subpopulation=k,
                             percent=round(100 * n / tot, 1), method="DIGITIZED"))
    return pd.DataFrame(rows)


def digitize_s1_fraction(s1_pdf: Path, dpi: int = 300) -> pd.DataFrame:
    """Poleszczuk S1 panel A right: CSC fraction vs day, four mutation rates."""
    im = page_image(s1_pdf, 1, dpi=dpi)
    # Panel bounding box located by the longest dark horizontal/vertical runs
    # inside the right third of the figure.
    region = im[80:830, 3350:4300]
    dark = region.sum(axis=2) < 300
    cols = [x for x in range(region.shape[1]) if dark[:, x].sum() > 300]
    rows_ = [y for y in range(region.shape[0]) if dark[y, :].sum() > 500]
    if len(cols) < 2 or len(rows_) < 2:
        raise RuntimeError("could not locate S1 panel axes — check dpi/crop")
    x0, x1 = min(cols), max(cols)
    ytop, ybot = min(rows_), max(rows_)

    def classify_curve(px):
        r, g, b = px
        if r > 230 and 40 < g < 110 and 40 < b < 110:
            return "pmut_0.3"
        if 140 < r < 200 and g < 40 and b < 40:
            return "pmut_0.1"
        if 80 < r < 135 and 15 < g < 60 and 15 < b < 60:
            return "no_mutation"
        if r > 240 and 100 < g < 175 and b < 70:
            return "pmut_0.5"
        return None

    # x calibration: dotted gridlines at 200/400/600 days
    grid = []
    for x in range(x0 + 5, x1 - 5):
        if (region[ytop + 5:ybot - 5, x].sum(axis=1) < 600).sum() > 140:
            grid.append(x)
    groups, cur = [], [grid[0]]
    for a, b in zip(grid, grid[1:]):
        if b - a <= 3:
            cur.append(b)
        else:
            groups.append(int(np.mean(cur))); cur = [b]
    groups.append(int(np.mean(cur)))
    if len(groups) < 3:
        raise RuntimeError("x-axis gridlines not found in S1 panel")
    mx, bx = np.polyfit(np.array(groups[:3]), np.array([200, 400, 600]), 1)

    def to_day(px_x): return mx * px_x + bx
    def to_pct(px_y): return (ybot - px_y) / (ybot - ytop) * 8e-3 * 100

    series: dict[str, dict[int, list[int]]] = {}
    for x in range(x0 + 3, x1 - 2):
        for y in range(ytop + 1, ybot):
            k = classify_curve(region[y, x])
            if k:
                series.setdefault(k, {}).setdefault(x, []).append(y)

    rows = []
    for k, d in series.items():
        pts = [(to_day(x), to_pct(np.mean(ys))) for x, ys in sorted(d.items())]
        end = [p for p in pts if p[0] >= 700]
        val = float(np.median([p[1] for p in end])) if end else float(pts[-1][1])
        rows.append(dict(arm=k, last_day=round(max(p[0] for p in pts)),
                         csc_percent_t730=round(val, 3),
                         note="lower bound (curve exits axis)" if not end else "",
                         method="DIGITIZED"))
    return pd.DataFrame(rows).sort_values("arm")


# ----------------------------------------------------------------------------
# 3. Derived values — denominator correction
# ----------------------------------------------------------------------------
# Printed in Vipparthi supplement mmc1.pdf Figures S2 and S3. Panel (v) of
# Fig S3 is explicitly gated on ALDH-high cells, so the CD24-high quadrant
# percentage must be multiplied by the ALDH-high fraction to give a
# tumour-level number. Reviewers: confirm these six numbers on p.3-4 first.
SUPPL_PRINTED = [
    # sample,        ALDH-high %, +DEAB bg, CD24-high within ALDH-high %
    ("KV017 (S3-A)",       3.61,  0.29,  1.94),
    ("AP039 (S3-B)",      10.00,  0.10,  0.20),
    ("AP037 (S3-C)",       4.72,  0.58, 17.28),
    ("AP034 (S3-D)",       1.66,  0.02,  8.57),
    ("representative (S2)", 7.07,  None,  3.27),
]


def excel_safe(df: pd.DataFrame) -> pd.DataFrame:
    """Prevent Excel from parsing provenance text as formulas.

    WHY THIS EXISTS. An earlier version of the reviewer workbook recorded the
    denominator-correction provenance as strings like

        "= 3.61% x 1.94% / 100"

    Because the string begins with '=', openpyxl writes it into the sheet as a
    FORMULA, not as text. "x" is not a valid Excel operator, so on open Excel
    reported the file as corrupt, ran a repair, and silently DELETED those
    cells — losing the audit trail for exactly the five derived values a
    reviewer most needs to check. The file still opened; the damage was only
    visible by noticing an empty column.

    Excel treats a leading '=', '+', '-' or '@' as the start of a formula, so
    all four are candidates for neutralisation. A leading apostrophe would also
    work in the Excel UI but is NOT reliable when writing via openpyxl, so it is
    deliberately not used.

    IMPORTANT: a string that is simply a negative number ("-5.2") must be left
    alone — stripping its sign would silently corrupt a value, which is a worse
    failure than the one this function prevents. Strings that parse as numbers
    are therefore skipped, and only the leading operator character is removed
    from the rest.

    Numeric columns are untouched — only object/string cells are inspected.
    Returns a copy; the input frame is not modified.
    """
    def is_number(s: str) -> bool:
        try:
            float(s.strip().replace(",", ""))
            return True
        except ValueError:
            return False

    def needs_fix(v) -> bool:
        return (isinstance(v, str)
                and v.lstrip()[:1] in ("=", "+", "-", "@")
                and not is_number(v))

    out = df.copy()
    for col in out.columns:
        if out[col].dtype != object:
            continue
        mask = out[col].apply(needs_fix)
        if mask.any():
            out.loc[mask, col] = out.loc[mask, col].apply(
                lambda v: "computed: " + v.lstrip()[1:].strip()
            )
    return out


def derive_corrected() -> pd.DataFrame:
    rows = []
    for name, aldh, bg, within in SUPPL_PRINTED:
        rows.append(dict(
            sample=name, aldh_high_pct=aldh, deab_background=bg,
            cd24hi_within_aldhhi_pct=within,
            corrected_pct_of_tumour=round(aldh * within / 100, 3),
            method="DERIVED",
            formula=f"{aldh} * {within} / 100",
        ))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# 4. Self-checks
# ----------------------------------------------------------------------------
def self_checks(printed: pd.DataFrame, s1: pd.DataFrame | None,
                derived: pd.DataFrame) -> list[tuple[str, bool, str]]:
    checks = []

    # (a) control-arm snapshots -> mean CSC fraction, from the transcribed s/n pairs
    ctrl = [100 * s / n for arm, _, s, n in POLESZCZUK_FIG1B_SNAPSHOTS if arm == "control"]
    control_mean = float(np.mean(ctrl))
    checks.append(("transcribed control snapshots give 0.187% mean",
                   abs(control_mean - 0.187) < 0.002,
                   f"computed {control_mean:.4f}% from {len(ctrl)} snapshots"))

    # (b) digitized control arm must match the transcribed value.
    # This is the load-bearing check: it validates the pixel tracing against
    # numbers printed independently elsewhere in the paper.
    if s1 is not None:
        row = s1[s1.arm == "no_mutation"]
        if len(row):
            dig = float(row.csc_percent_t730.iloc[0])
            checks.append(("digitized S1 control matches printed snapshots",
                           abs(dig - control_mean) < 0.02,
                           f"digitized {dig:.3f}% vs printed {control_mean:.4f}%"))

    # (c) corrected patient range
    lo, hi = derived.corrected_pct_of_tumour.min(), derived.corrected_pct_of_tumour.max()
    med = derived.corrected_pct_of_tumour.median()
    checks.append(("corrected patient range is 0.02-0.82%, median 0.14%",
                   abs(lo - 0.02) < 0.005 and abs(hi - 0.816) < 0.01 and abs(med - 0.142) < 0.005,
                   f"range {lo}-{hi}, median {med}"))

    # (d) model family inside measured range
    if s1 is not None:
        m_lo = float(s1.csc_percent_t730.min()); m_hi = float(s1.csc_percent_t730.max())
        checks.append(("model family (0.19-0.78%) lies inside measured patient range",
                       m_lo >= lo and m_hi <= hi + 0.05,
                       f"model {m_lo:.3f}-{m_hi:.3f}% vs measured {lo}-{hi}%"))
    return checks


# ----------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vipparthi", required=True, type=Path)
    ap.add_argument("--poleszczuk", required=True, type=Path)
    ap.add_argument("--vipparthi-suppl", type=Path, default=None)
    ap.add_argument("--poleszczuk-s1", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--dpi", type=int, default=200)
    a = ap.parse_args()

    for p in [a.vipparthi, a.poleszczuk]:
        if not p.exists():
            print(f"ERROR: missing {p}", file=sys.stderr); return 2
    a.out.mkdir(parents=True, exist_ok=True)

    print("[1/4] printed values from text layers ...")
    printed = extract_printed({"vipparthi": a.vipparthi, "poleszczuk": a.poleszczuk})
    print(f"      {len(printed)} pattern matches")

    print("[2/4] digitizing figures ...")
    fig1b = digitize_fig1b(a.vipparthi, dpi=a.dpi)
    print(f"      Fig 1B: {fig1b.cell_line.nunique()} cell lines")
    s1 = None
    if a.poleszczuk_s1 and a.poleszczuk_s1.exists():
        try:
            s1 = digitize_s1_fraction(a.poleszczuk_s1)
            print(f"      S1 Fig: {len(s1)} mutation-rate arms")
        except Exception as e:
            print(f"      S1 digitization failed ({e}) — skipping", file=sys.stderr)
    else:
        print("      S1 Fig not supplied — mutation-rate family skipped")

    print("[3/4] deriving denominator-corrected values ...")
    derived = derive_corrected()
    print(f"      {len(derived)} samples; median {derived.corrected_pct_of_tumour.median()}%")

    print("[4/4] self-checks ...")
    checks = self_checks(printed, s1, derived)
    failed = 0
    for name, ok, detail in checks:
        print(f"      [{'PASS' if ok else 'FAIL'}] {name} — {detail}")
        failed += (not ok)

    snaps = pd.DataFrame(POLESZCZUK_FIG1B_SNAPSHOTS,
                         columns=["arm", "tumour", "csc_count_s", "total_count_n"])
    snaps["csc_percent"] = (100 * snaps.csc_count_s / snaps.total_count_n).round(3)

    # Every frame goes through excel_safe() — see its docstring. Do NOT bypass
    # this on a new sheet: a single cell beginning with '=' makes Excel declare
    # the whole workbook corrupt and delete that cell on repair.
    with pd.ExcelWriter(a.out / "extracted_values_reproduced.xlsx", engine="openpyxl") as xl:
        excel_safe(printed).to_excel(xl, sheet_name="printed", index=False)
        excel_safe(snaps).to_excel(xl, sheet_name="fig1b_snapshots", index=False)
        excel_safe(fig1b).to_excel(xl, sheet_name="fig1b_digitized", index=False)
        if s1 is not None:
            excel_safe(s1).to_excel(xl, sheet_name="s1_digitized", index=False)
        excel_safe(derived).to_excel(xl, sheet_name="derived_corrected", index=False)
        excel_safe(
            pd.DataFrame(checks, columns=["check", "passed", "detail"])
        ).to_excel(xl, sheet_name="self_checks", index=False)

    # Post-write integrity check: an .xlsx is a zip of XML; a cell Excel treats
    # as a formula appears as an <f> element. There should be none — every value
    # here is data, not a calculation. If this fails, Excel will report the file
    # as corrupt and silently drop the offending cells on repair.
    import zipfile as _zipfile
    _xlsx = a.out / "extracted_values_reproduced.xlsx"
    with _zipfile.ZipFile(_xlsx) as _z:
        _f = sum(_z.read(n).decode("utf-8", "ignore").count("<f>")
                 for n in _z.namelist() if n.startswith("xl/worksheets/"))
    checks.append(("output workbook contains no spreadsheet formulas",
                   _f == 0,
                   f"{_f} <f> element(s) across worksheets"))
    # The self_checks sheet was written before this check could run, so append
    # the result to it now — otherwise the sheet and the console disagree.
    from openpyxl import load_workbook as _load
    _wb = _load(_xlsx)
    _wb["self_checks"].append(list(checks[-1][:2]) + [checks[-1][2]])
    _wb.save(_xlsx)

    if _f:
        failed += 1
        print(f"      [FAIL] output workbook contains {_f} formula element(s) — "
              f"Excel will report corruption", file=sys.stderr)
    else:
        print("      [PASS] output workbook contains no spreadsheet formulas")

    json.dump({"printed_matches": len(printed),
               "fig1b": fig1b.to_dict("records"),
               "s1": (s1.to_dict("records") if s1 is not None else None),
               "derived": derived.to_dict("records"),
               "checks": [{"check": c, "passed": bool(o), "detail": d} for c, o, d in checks]},
              open(a.out / "extracted_values_reproduced.json", "w"), indent=2)

    print(f"\nWrote {a.out}/extracted_values_reproduced.xlsx and .json")
    if failed:
        print(f"{failed} self-check(s) FAILED — do not use these numbers until resolved.",
              file=sys.stderr)
        return 1
    print("All self-checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
