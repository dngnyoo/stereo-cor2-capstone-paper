#!/usr/bin/env python
"""Render slide 21: monthly availability of CACTus, SEEDS and MVCC used in the E12 evaluation.

Source (read only): ~/cor2_evaluation/e12/references/external_catalogs/reports/<cat>/monthly_inventory.csv
A month counts as available when the inventory marks it so. The column is detected and
printed: a status-like column (values such as AVAILABLE/OK/PARSED) or, failing that, a
positive record/file count. Expected month counts from the E12 collection notes
(CACTus 222, SEEDS 222, MVCC 91 of 239 months, 2007-01..2026-11) are printed beside the
counted ones; the script stops if they differ, so the timeline matches the evaluation.

Output: figures/20_catalog_coverage.png (timeline, gaps visible), manifests/21_catalog_coverage.json
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import pandas as pd

HOME = Path.home()
REP = HOME / "cor2_evaluation/e12/references/external_catalogs/reports"
OUT = HOME / "stereo_cor2_presentation"
CATS = [("CACTus", "cactus", 222), ("SEEDS", "seeds", 222), ("MVCC", "mvcc", 91)]
COLORS = {"CACTus": "#e08a00", "SEEDS": "#3b82f6", "MVCC": "#d946ef"}
GOOD = {"AVAILABLE", "OK", "PARSED", "PRESENT", "SUCCESS", "COMPLETE", "TRUE", "YES", "FETCHED", "REUSED"}


def month_key(df):
    for c in df.columns:
        if c.lower() in ("month", "source_month", "catalog_month", "yyyymm", "ym"):
            return df[c].astype(str).str.replace("-", "").str[:6]
    if {"year", "month"} <= {c.lower() for c in df.columns}:
        y = [c for c in df.columns if c.lower() == "year"][0]; m = [c for c in df.columns if c.lower() == "month"][0]
        return df[y].astype(int).astype(str) + df[m].astype(int).astype(str).str.zfill(2)
    raise SystemExit(f"no month column in {list(df.columns)}")


def available(df):
    for c in df.columns:
        if any(k in c.lower() for k in ("status", "available", "state")):
            v = df[c].astype(str).str.upper().str.strip()
            print(f"   using column '{c}', values: {dict(v.value_counts())}")
            return v.isin(GOOD), c
    for c in df.columns:
        if any(k in c.lower() for k in ("n_", "count", "records", "events", "files")) and pd.api.types.is_numeric_dtype(df[c]):
            print(f"   using column '{c}' > 0")
            return df[c] > 0, c
    raise SystemExit(f"no availability column in {list(df.columns)}")


def main():
    cover, meta = {}, {}
    for name, sub, expect in CATS:
        df = pd.read_csv(REP / sub / "monthly_inventory.csv")
        print(f"== {name}: {len(df)} rows, columns {list(df.columns)}")
        print(df.head(3).to_string(index=False))
        mk = month_key(df)
        ok, col = available(df)
        months = sorted(set(mk[ok & (mk >= "200701") & (mk <= "202611")]))
        gaps = []
        allm = [f"{y}{m:02d}" for y in range(2007, 2027) for m in range(1, 13) if f"{y}{m:02d}" <= "202611"]
        run = None
        for x in allm:
            if x not in months and min(months) <= x <= max(months):
                run = run or [x, x]; run[1] = x
            elif run:
                gaps.append(run); run = None
        if run:
            gaps.append(run)
        print(f"   available months {len(months)} (expected {expect}); first {months[0]}, last {months[-1]}")
        print(f"   gaps inside the span: {gaps}")
        assert len(months) == expect, (name, len(months), expect)
        cover[name] = months
        meta[name] = dict(column=col, months=len(months), first=months[0], last=months[-1], gaps=gaps)

    fig, ax = plt.subplots(figsize=(12, 2.9), dpi=150)
    for k, (name, _, _) in enumerate(CATS):
        y = len(CATS) - 1 - k
        for mth in cover[name]:
            yr, mo = int(mth[:4]), int(mth[4:])
            ax.add_patch(Rectangle((yr + (mo - 1) / 12, y + 0.15), 1 / 12, 0.7, color=COLORS[name], lw=0))
        ax.text(2006.7, y + 0.5, name, ha="right", va="center", fontsize=17, fontweight="bold", color=COLORS[name])
    ax.set_xlim(2007, 2027); ax.set_ylim(0, len(CATS))
    ax.set_yticks([]); ax.set_xticks(range(2007, 2028, 2)); ax.tick_params(labelsize=14)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    (OUT / "figures").mkdir(parents=True, exist_ok=True); (OUT / "manifests").mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "figures/20_catalog_coverage.png", facecolor="white", bbox_inches="tight"); plt.close(fig)
    (OUT / "manifests/21_catalog_coverage.json").write_text(json.dumps(meta, indent=2))
    print("=== COMPLETE ===")


if __name__ == "__main__":
    main()
