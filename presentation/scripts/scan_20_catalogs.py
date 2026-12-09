#!/usr/bin/env python
"""Slide 20 preparation: catalog coverage (2007-2026) and the 2010-12-12 catalog records.

Reads the normalized catalog cache used by the evaluation (read only):
  /home/dyoo12/cor2_evaluation/catalogs/{cactus,seeds,mvcc}
1. Coverage: every YYYYMMDD folder (any depth) that holds at least one csv file counts
   as a date with parsed records. Prints first/last date and number of dates per catalog
   and per year, and draws a monthly timeline (figures/20_catalog_coverage.png).
2. 2010-12-12: prints the header and all rows of every csv found for that date, so the
   overlay of catalog sectors on the RD can be built from the exact columns.
"""
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import pandas as pd

ROOT = Path("/home/dyoo12/cor2_evaluation/catalogs")
OUT = Path.home() / "stereo_cor2_presentation"
DAY = "20101212"
CATS = [("CACTus", "cactus"), ("SEEDS", "seeds"), ("MVCC", "mvcc")]
COLORS = {"CACTus": "#e08a00", "SEEDS": "#1f5fd1", "MVCC": "#22a33a"}


def dated_dirs(root):
    dates = set()
    for p in root.rglob("*.csv"):
        for part in p.parts:
            if re.fullmatch(r"(19|20)\d{6}", part):
                dates.add(part)
        m = re.search(r"((19|20)\d{6})", p.name)
        if m:
            dates.add(m.group(1))
    return sorted(dates)


def main():
    cover = {}
    for name, sub in CATS:
        d = dated_dirs(ROOT / sub)
        cover[name] = d
        per_year = defaultdict(int)
        for x in d:
            per_year[x[:4]] += 1
        print(f"{name}: {len(d)} dates, {d[0] if d else '-'} .. {d[-1] if d else '-'}")
        print("   per year:", dict(sorted(per_year.items())))
        print("   files:", sorted({p.name for p in (ROOT / sub).rglob('*.csv')})[:10])

    fig, ax = plt.subplots(figsize=(12, 2.8), dpi=150)
    for k, (name, _) in enumerate(CATS):
        months = sorted({x[:6] for x in cover[name]})
        y = len(CATS) - 1 - k
        for mth in months:
            yr, mo = int(mth[:4]), int(mth[4:])
            ax.add_patch(Rectangle((yr + (mo - 1) / 12, y + 0.15), 1 / 12, 0.7, color=COLORS[name], lw=0))
        ax.text(2006.8, y + 0.5, name, ha="right", va="center", fontsize=16, fontweight="bold", color=COLORS[name])
    ax.set_xlim(2007, 2027); ax.set_ylim(0, len(CATS))
    ax.set_yticks([]); ax.set_xticks(range(2007, 2028, 2))
    ax.tick_params(labelsize=13)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "figures/20_catalog_coverage.png", facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print("Saved", OUT / "figures/20_catalog_coverage.png")

    print("\n===== records for", DAY)
    for name, sub in CATS:
        for p in sorted((ROOT / sub).rglob("*.csv")):
            if DAY in str(p) or DAY[:6] in p.name:
                df = pd.read_csv(p)
                rows = df[df.astype(str).apply(lambda r: r.str.contains("2010-12-12|20101212").any(), axis=1)]
                print(f"--- {name}: {p}  ({len(df)} rows, {len(rows)} on {DAY})")
                print("    columns:", list(df.columns))
                with pd.option_context("display.width", 250, "display.max_columns", 30):
                    print(rows.head(40).to_string(index=False))
    print("=== COMPLETE ===")


if __name__ == "__main__":
    main()
