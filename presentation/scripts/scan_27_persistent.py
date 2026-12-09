#!/usr/bin/env python
"""Slide 27, tracking failure 2022:3800: find the tables that explain why the track lived 8 days.

Read only. Prints
  * the columns of identity_evaluation_frames.csv and the first/last rows of 2022:3800
    (any column holding source track ids is shown),
  * every csv under the 2022 identity run's tracking / association / gate stages: path,
    rows, columns, and rows whose any id-like column holds one of those track ids
    (first 5 and last 5), so the per-frame track score terms (C, A, K, D), radii and gate
    decisions can be read off.
"""
import re
from pathlib import Path

import pandas as pd

HOME = Path.home()
FULL = HOME / "cor2_evaluation/e12/full_catalog_002"
RUN = HOME / "stereo_cor2_e12/runs/e12_2022_identity_002"
KEY = "2022:3800"


def main():
    fr = pd.read_csv(FULL / "boundary_reconciled/identity_evaluation_frames.csv", low_memory=False)
    print("evaluation_frames columns:", list(fr.columns))
    f = fr[fr.reconciled_lineage_key.eq(KEY)]
    with pd.option_context("display.width", 300, "display.max_columns", 60):
        print(f.head(3).to_string(index=False)); print(f.tail(3).to_string(index=False))
    ids = set()
    for c in f.columns:
        if re.search(r"track|family|lineage|event", c, re.I):
            for v in f[c].dropna().astype(str).unique()[:50]:
                ids.update(re.findall(r"\d+", v))
            print(f"  {c}: {f[c].dropna().astype(str).unique()[:10]}")
    ids = {i for i in ids if i != "2022"}
    print("candidate ids:", sorted(ids, key=int)[:40])

    for p in sorted((RUN / "stage_runs").rglob("*.csv")):
        if not re.search(r"0[3-6]_", str(p)):
            continue
        try:
            d = pd.read_csv(p, low_memory=False)
        except Exception as e:  # noqa: BLE001
            print("###", p, "unreadable", e); continue
        print(f"\n### {p.relative_to(RUN)}  rows {len(d)}")
        print("   columns:", list(d.columns))
        idc = [c for c in d.columns if re.search(r"track|family|event|owner|lineage", c, re.I)]
        if not idc or not ids:
            continue
        hit = d[d[idc].astype(str).apply(lambda s: s.str.fullmatch("|".join(sorted(ids)))).any(axis=1)]
        if len(hit):
            with pd.option_context("display.width", 300, "display.max_columns", 60):
                print(f"   {len(hit)} rows for the case ids (columns {idc}):")
                print(hit.head(5).to_string(index=False)); print(hit.tail(5).to_string(index=False))
    print("=== COMPLETE ===")


if __name__ == "__main__":
    main()
