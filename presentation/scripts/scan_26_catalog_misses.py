#!/usr/bin/env python
"""Slide 26: find our events that CACTus and SEEDS did not report, but that look like CMEs.

Read only. Two parts.
1. Why 2012:2983 has no event match: lists CACTus/SEEDS events within +-12 h of its first
   mask with time and CPA differences (match needs <= 120 min and <= 30 deg, one to one).
2. Candidates "catalogs missed, ours found" (E12 run without recovery):
   * no CACTus and no SEEDS event within +-6 h of our first mask, at any PA
     (so this is not a near miss of the 120 min / 30 deg rule);
   * both catalogs report at least one event within +-2 days (they were operating);
   * outward motion in our frames: >= 6 images, front gain >= 4 R_sun, front rises in
     >= 70 % of steps;
   ranked by front gain x rising fraction. For the top 12 it draws first / middle / last
   images (same style as slides 26-27) to figures/slide26/candidates/<key>.png for a visual
   check; nothing is claimed about them until they are looked at.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_26_cases as rc

EXT = rc.HOME / "cor2_evaluation/e12/references/external_catalogs"
TOPN = 12


def cdiff(a, b):
    d = abs(a - b) % 360
    return min(d, 360 - d)


def main():
    ev = pd.read_csv(EXT / "common_catalog_001/common_events_primary.csv", low_memory=False)
    ev["t"] = pd.to_datetime(ev.reference_time_utc, utc=True)
    cat = {c: ev[ev.catalog.eq(c) & ev.time_pa_evaluable.astype(str).str.lower().eq("true")].sort_values("t")
           for c in ("CACTus", "SEEDS")}
    ours = ev[ev.catalog.eq("E12_IDENTITY")].set_index("event_id")

    # 1. 2012:2983
    k = [e for e in ours.index if e.endswith("_FAM_T2983") and "2012" in e]
    print("2012:2983 record:", k)
    if k:
        o = ours.loc[k[0]]
        print(f"  ours: {o.t}  CPA {o.cpa_deg:.1f}  width {o.angular_width_deg:.1f}")
        for c, d in cat.items():
            near = d[(d.t - o.t).abs() <= pd.Timedelta(hours=12)]
            for r in near.itertuples():
                dt = (r.t - o.t).total_seconds() / 60
                print(f"  {c:7s} {r.event_id:22s} {r.t}  dt {dt:+6.0f} min  CPA {r.cpa_deg:6.1f}  dCPA {cdiff(r.cpa_deg, o.cpa_deg):5.1f}"
                      f"  {'eligible' if abs(dt) <= 120 and cdiff(r.cpa_deg, o.cpa_deg) <= 30 else ''}")

    # 2. candidates
    fr = pd.read_csv(rc.FULL / "boundary_reconciled/identity_evaluation_frames.csv")
    fr["stamp"] = rc.times(fr.timestamp)
    g = fr.sort_values("stamp").groupby("reconciled_lineage_key")
    stats = g.agg(n=("stamp", "size"), t0=("stamp", "first"), f0=("front_rsun", "first"),
                  fmax=("front_rsun", "max"), cpa=("cpa_deg", "median"), width=("angular_width_deg", "median"))
    stats["rising"] = g.front_rsun.apply(lambda s: float((np.diff(s.to_numpy()) > 0).mean()) if len(s) > 1 else 0.)
    stats["gain"] = stats.fmax - stats.f0
    s = stats[(stats.n >= 6) & (stats.gain >= 4) & (stats.rising >= 0.7)].copy()

    def nearest(c, t):
        d = cat[c]
        i = d.t.searchsorted(t)
        cand = d.t.iloc[max(i - 1, 0):i + 1]
        return float(np.min(np.abs((cand - t).dt.total_seconds()))) / 3600 if len(cand) else np.inf

    for c in cat:
        s[f"near_{c}_h"] = [nearest(c, t) for t in s.t0]
    s = s[(s.near_CACTus_h > 6) & (s.near_SEEDS_h > 6) & (s.near_CACTus_h <= 48) & (s.near_SEEDS_h <= 48)]
    s["rank"] = s.gain * s.rising
    s = s.sort_values("rank", ascending=False)
    print(f"\ncandidates (ours, no CACTus/SEEDS within 6 h, both operating within 2 d, outward): {len(s)}")
    with pd.option_context("display.width", 250, "display.float_format", "{:.2f}".format):
        print(s.head(30).to_string())

    out = rc.OUT / "figures/slide26/candidates"
    refs = pd.read_csv(rc.FULL / "global_alignment_001/reference_anchor_geometry.csv")
    anchors = pd.read_csv(rc.FULL / "global_anchors_001/eligible_rd_manifest.csv")
    anchors["stamp"] = rc.times(anchors.stamp)
    years = {}
    for key in s.index[:TOPN]:
        year, f, rows = rc.lineage_rows(fr, anchors, key)
        Y = years.setdefault(year, rc.Year(year))
        n = len(f)
        items = []
        for j in sorted(set(np.round(np.linspace(0, n - 1, 3)).astype(int))):
            items.append((int(rows.f_idx[j]), int(rows.pair_index[j]),
                          (f.cpa_deg[j], f.angular_width_deg[j], f.front_rsun[j])))
        rc.still(out / f"{key.replace(':', '_')}.png", Y, items, refs)
    print("=== COMPLETE ===")


if __name__ == "__main__":
    main()
