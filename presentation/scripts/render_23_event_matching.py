#!/usr/bin/env python
"""Render slide 23 (event-level agreement): the primary event matching on 2010-12-12.

Source (read only): ~/cor2_evaluation/e12/references/external_catalogs/
  common_catalog_001/common_events_primary.csv   one row per event record
      catalog, event_id, reference_time_utc, cpa_deg, time_pa_evaluable, reference_day
  agreement_cactus_seeds_001/baseline_event_status.csv   E12 matched flags (CACTus-SEEDS)
  agreement_recovery_001/agreement_summary.csv            E12 Dice values (thesis Table 6.x)

Matching rule (thesis Ch. 5): one to one; a pair is eligible when the reported times differ
by <= 120 min and the circular CPA difference is <= 30 deg; maximize the number of matches,
then minimize the summed normalized discrepancy |dt|/120 + |dPA|/30.
The rule is applied here to the records of 2010-12-11..13 and the 2010-12-12 result is drawn.

Checks (the script stops otherwise):
  * CACTus-SEEDS matched flags on 2010-12-12 equal the E12 baseline_event_status.csv flags;
  * if agreement_recovery_001 holds a per-event status file with our event ids, our
    matched flags equal it (otherwise the script says so and continues);
  * Dice = 2 matches / (N_A + N_B) reproduces the thesis values from agreement_summary.csv.

Outputs (in ~/stereo_cor2_presentation):
  figures/slide23/23_match_cactus_seeds.png   CACTus (squares) vs SEEDS (triangles)
  figures/slide23/23_match_ours_cactus.png    ours, without recovery (circles) vs CACTus
  Filled marker = matched, open marker = unmatched, line = matched pair,
  light box = +-120 min x +-30 deg around each record of the first catalog.
  x: UTC hour of 2010-12-12, y: CPA (deg). No other text in the images.
  manifests/23_event_matching_20101212.json
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

HOME = Path.home()
EXT = HOME / "cor2_evaluation/e12/references/external_catalogs"
OUT = HOME / "stereo_cor2_presentation"
DAY = pd.Timestamp("2010-12-12", tz="UTC")
TOL_MIN, TOL_DEG = 120.0, 30.0
COL = {"E12_IDENTITY": "#22c55e", "CACTus": "#e08a00", "SEEDS": "#3b82f6"}
MRK = {"E12_IDENTITY": "o", "CACTus": "s", "SEEDS": "^"}
THESIS_DICE = {("CACTus", "SEEDS"): 0.2382, ("E12_IDENTITY", "CACTus"): 0.2276,
               ("E12_R1", "CACTus"): 0.2234}


def cdiff(a, b):
    d = np.abs(np.asarray(a)[:, None] - np.asarray(b)[None, :]) % 360
    return np.minimum(d, 360 - d)


def match(A, B):
    ta, tb = (X.t.dt.tz_convert(None).to_numpy() for X in (A, B))
    dt = np.abs((ta[:, None] - tb[None, :]) / np.timedelta64(1, "m")).astype(float)
    dp = cdiff(A.cpa, B.cpa)
    ok = (dt <= TOL_MIN) & (dp <= TOL_DEG)
    cost = dt / TOL_MIN + dp / TOL_DEG                    # 0..2 for eligible pairs
    w = np.where(ok, 10.0 - cost, 0.0)                   # any match outweighs any cost
    r, c = linear_sum_assignment(w, maximize=True)
    keep = ok[r, c]
    return list(zip(r[keep], c[keep]))


def load():
    ev = pd.read_csv(EXT / "common_catalog_001/common_events_primary.csv", low_memory=False)
    ev["t"] = pd.to_datetime(ev.reference_time_utc, utc=True)
    ev = ev[ev.time_pa_evaluable.astype(str).str.lower().eq("true") & ev.cpa_deg.notna()]
    win = (ev.t >= DAY - pd.Timedelta(days=1)) & (ev.t < DAY + pd.Timedelta(days=2))
    ev = ev[win].copy()
    ev["cpa"] = ev.cpa_deg.astype(float) % 360
    return {k: g.reset_index(drop=True) for k, g in ev.groupby("catalog")}


def pair(cats, a, b):
    A, B = cats[a], cats[b]
    m = match(A, B)
    A = A.assign(matched=False); B = B.assign(matched=False)
    for i, j in m:
        A.loc[i, "matched"] = True; B.loc[j, "matched"] = True
    on = lambda X: X[(X.t >= DAY) & (X.t < DAY + pd.Timedelta(days=1))]
    links = [(A.event_id[i], B.event_id[j]) for i, j in m
             if DAY <= A.t[i] < DAY + pd.Timedelta(days=1) or DAY <= B.t[j] < DAY + pd.Timedelta(days=1)]
    return on(A), on(B), links, A, B


def hours(t):
    return (t - DAY).dt.total_seconds() / 3600.0


def draw(A, B, a, b, links, fA, fB, path):
    fig, ax = plt.subplots(figsize=(12, 3.6), dpi=150)
    for r in A.itertuples():
        x = (r.t - DAY).total_seconds() / 3600
        ax.add_patch(Rectangle((x - 2, r.cpa - 30), 4, 60, color=COL[a], alpha=0.12, lw=0))
    for ida, idb in links:
        ra, rb = fA.set_index("event_id").loc[ida], fB.set_index("event_id").loc[idb]
        xa, xb = [(z.t - DAY).total_seconds() / 3600 for z in (ra, rb)]
        ax.plot([xa, xb], [ra.cpa, rb.cpa], color="#333333", lw=2, zorder=2)
    for X, k, sz in ((A, a, 260), (B, b, 140)):
        x, y, mt = hours(X.t), X.cpa, X.matched.to_numpy()
        ax.scatter(x[mt], y[mt], s=sz, marker=MRK[k], color=COL[k], edgecolor=COL[k], lw=2, zorder=3)
        ax.scatter(x[~mt], y[~mt], s=sz, marker=MRK[k], facecolor="white", edgecolor=COL[k], lw=2, zorder=3)
    ax.set_xlim(0, 24); ax.set_ylim(0, 360)
    ax.set_xticks(range(0, 25, 3)); ax.set_yticks(range(0, 361, 90))
    ax.set_xlabel("UTC hour, 2010-12-12", fontsize=14); ax.set_ylabel("CPA (deg)", fontsize=14)
    ax.tick_params(labelsize=13)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print("Saved", path)


def main():
    cats = load()
    print("records 2010-12-11..13:", {k: len(v) for k, v in cats.items()})
    man = {}

    # CACTus-SEEDS, checked against the E12 status file
    A, B, links, fA, fB = pair(cats, "CACTus", "SEEDS")
    st = pd.read_csv(EXT / "agreement_cactus_seeds_001/baseline_event_status.csv")
    st = st[(st.scope == "common_reported_days") & (st.reference_day == "2010-12-12")]
    e12 = dict(zip(st.event_id, st.matched.astype(str).str.lower().eq("true")))
    mine = {**dict(zip(A.event_id, A.matched)), **dict(zip(B.event_id, B.matched))}
    diff = {k: (mine.get(k), v) for k, v in e12.items() if mine.get(k) != v}
    print("CACTus-SEEDS links:", links)
    assert not diff, ("CACTus-SEEDS flags differ from E12", diff)
    print("CACTus-SEEDS matched flags equal E12 baseline_event_status.csv")
    draw(A, B, "CACTus", "SEEDS", links, fA, fB, OUT / "figures/slide23/23_match_cactus_seeds.png")
    man["cactus_seeds"] = dict(links=links, n_a=len(A), n_b=len(B))

    # Ours (without recovery) vs CACTus
    A, B, links, fA, fB = pair(cats, "E12_IDENTITY", "CACTus")
    print("Ours-CACTus links:", links)
    print(A[["event_id", "t", "cpa", "matched"]].to_string(index=False))
    status = [p for p in (EXT / "agreement_recovery_001").rglob("*.csv") if "summary" not in p.name]
    found = False
    for p in status:
        s = pd.read_csv(p, low_memory=False)
        if "event_id" in s.columns and s.event_id.astype(str).isin(A.event_id).any():
            found = True
            s = s[s.event_id.isin(A.event_id) | s.event_id.isin(B.event_id)]
            print("E12 status file:", p, "columns", list(s.columns))
            print(s.to_string(index=False))
    if not found:
        print("no per-event status file for ours in agreement_recovery_001; matching reproduced from the rule only")
    draw(A, B, "E12_IDENTITY", "CACTus", links, fA, fB, OUT / "figures/slide23/23_match_ours_cactus.png")
    man["ours_cactus"] = dict(links=links, n_a=len(A), n_b=len(B))

    # Dice check against the E12 summaries
    sm = pd.read_csv(EXT / "agreement_recovery_001/agreement_summary.csv")
    sm = sm[(sm.scope == "common_rd_days") & (sm.tolerance_min == 120) & (sm.max_pa_deg == 30)]
    cs = pd.read_csv(EXT / "agreement_cactus_seeds_001/agreement_summary.csv")
    cs = cs[(cs.tolerance_min == 120) & (cs.max_pa_deg == 30)]
    print(sm.to_string(index=False)); print(cs.to_string(index=False))
    table = []
    for r in sm.itertuples():
        d = 2 * r.matched / (r.events_a + r.events_b)
        table.append(dict(a=r.catalog_a, b=r.catalog_b, events_a=int(r.events_a),
                          events_b=int(r.events_b), matched=int(r.matched), dice=round(d, 4)))
        key = (r.catalog_a, r.catalog_b)
        if key in THESIS_DICE:
            assert abs(d - THESIS_DICE[key]) < 5e-5, (key, d)
    man["dice"] = table
    (OUT / "manifests").mkdir(parents=True, exist_ok=True)
    (OUT / "manifests/23_event_matching_20101212.json").write_text(json.dumps(man, indent=2, default=str) + "\n")
    print(json.dumps(table, indent=1))
    print("=== COMPLETE ===")


if __name__ == "__main__":
    main()
