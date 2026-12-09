#!/usr/bin/env python
"""Render slide 21: day-by-day availability of CACTus, SEEDS and MVCC in the E12 evaluation.

Source (read only): ~/cor2_evaluation/e12/references/external_catalogs/common_catalog_001/daily_availability.csv
columns: date, month, cactus_monthly_status, seeds_monthly_status, mvcc_monthly_status,
         seeds_images, ..., e12_rd_pairs, ...
A day is available for a catalog when its monthly status is a success value; for SEEDS
the day must also report a positive image count (thesis Ch. 5). Status values are printed.
Check: days with RD pairs, CACTus and SEEDS available must equal the 6,524 dates of the
primary event comparison in thesis Ch. 6; otherwise the script stops.

Output: figures/20_catalog_coverage.png, manifests/21_catalog_coverage.json
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HOME = Path.home()
SRC = HOME / "cor2_evaluation/e12/references/external_catalogs/common_catalog_001/daily_availability.csv"
OUT = HOME / "stereo_cor2_presentation"
COLORS = {"CACTus": "#e08a00", "SEEDS": "#3b82f6", "MVCC": "#d946ef"}
PRIMARY_DATES = 6524
FAIL_WORDS = ("404", "MARKUP", "OUTSIDE", "ERROR", "MISSING", "FAIL", "EMPTY", "NAN", "NONE", "UNAVAILABLE")


def ok_status(s):
    v = s.astype(str).str.upper().str.strip()
    good = ~v.apply(lambda x: any(w in x for w in FAIL_WORDS)) & (v != "")
    return good, dict(v.value_counts())


def main():
    d = pd.read_csv(SRC)
    d["date"] = pd.to_datetime(d["date"])
    av, info = {}, {}
    for name, col in (("CACTus", "cactus_monthly_status"), ("SEEDS", "seeds_monthly_status"),
                      ("MVCC", "mvcc_monthly_status")):
        good, counts = ok_status(d[col])
        print(f"{name} status values: {counts}")
        if name == "SEEDS":
            good &= pd.to_numeric(d["seeds_images"], errors="coerce").fillna(0) > 0
        av[name] = good.to_numpy()
    rd = pd.to_numeric(d["e12_rd_pairs"], errors="coerce").fillna(0).to_numpy() > 0
    common = int((rd & av["CACTus"] & av["SEEDS"]).sum())
    print("days with RD + CACTus + SEEDS:", common, "(thesis:", PRIMARY_DATES, ")")
    assert common == PRIMARY_DATES, common

    for name, a in av.items():
        days = d["date"][a]
        months = sorted(set(d["month"].astype(str)[a]))
        info[name] = dict(days=int(a.sum()), months=len(months), first=str(days.min().date()),
                          last=str(days.max().date()))
        print(name, info[name])

    fig, ax = plt.subplots(figsize=(12, 2.9), dpi=150)
    x = d["date"].dt.year + (d["date"].dt.dayofyear - 1) / 365.25
    for k, name in enumerate(("CACTus", "SEEDS", "MVCC")):
        y = 2 - k
        a = av[name]
        edges = np.flatnonzero(np.diff(np.r_[0, a.astype(int), 0]))
        for s, e in zip(edges[::2], edges[1::2]):
            ax.barh(y + 0.5, x.iloc[e - 1] - x.iloc[s] + 1 / 365.25, left=x.iloc[s], height=0.7,
                    color=COLORS[name], lw=0)
        ax.text(2006.7, y + 0.5, name, ha="right", va="center", fontsize=17, fontweight="bold", color=COLORS[name])
    ax.set_xlim(2007, 2027); ax.set_ylim(0, 3)
    ax.set_yticks([]); ax.set_xticks(range(2007, 2028, 2)); ax.tick_params(labelsize=14)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    (OUT / "figures").mkdir(parents=True, exist_ok=True); (OUT / "manifests").mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "figures/20_catalog_coverage.png", facecolor="white", bbox_inches="tight"); plt.close(fig)
    (OUT / "manifests/21_catalog_coverage.json").write_text(json.dumps(dict(common_days=common, catalogs=info), indent=2))
    print("=== COMPLETE ===")


if __name__ == "__main__":
    main()
