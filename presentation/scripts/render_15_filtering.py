#!/usr/bin/env python
"""Render slide 15: birth filter and size filter for the tracks of 2011-10-05.

Tracks are numbered T1, T2, ... in order of first appearance on the day, exactly as
on slide 14 (render_14_patch_tracking.py). Decisions are the pipeline's own:
  05_gates/data/tables/04_full_day_family_summary.csv   (family status, reason, members)
  03_tracking/data/tables/live_tracking_states.csv       (birth_r_min_px per track)
Left panel: each track's first observed patches (track color) on a blank disk with
  the 30 px birth radius (dashed). Tracks of rejected families are drawn faint.
Right panel: one row per family seen on the day, one column per image of the day;
  a cell is filled when the family has at least MIN_PATCHES observed patches.
Checks: the size-qualified count and longest consecutive run recomputed from the
ownership masks over each family's whole span must equal the saved table values;
birth_r_min_px <= 30 must agree with is_solar_root_anchor for every track drawn.

Outputs (in ~/stereo_cor2_presentation):
  figures/15_filter_birth_20111005.png, figures/15_filter_size_20111005.png
  manifests/15_filtering_20111005.json
"""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.collections import PatchCollection
from matplotlib.patches import Circle, Rectangle
import numpy as np
import pandas as pd

HOME = Path.home()
BASE = HOME / "stereo_cor2_scalability/runs/cpe_e09_2011_full_001/stage_runs"
PRE = BASE / "01_02_preprocessing_detection/01_preprocessing/data/acquisition/preprocessed"
G = BASE / "03_05_tracking_association_gates"
TRK = G / "03_tracking/data"
OUT = HOME / "stereo_cor2_presentation"
DATE = "2011-10-05"
BIRTH_R = 30.0
PALETTE = ["#e08a00", "#22a33a", "#b81662", "#1f5fd1", "#8c4bd6", "#00a3a3",
           "#c9a000", "#e0457b", "#5a7d00", "#7a4a1e"]
FAINT = 0.25
STROKE = [patheffects.withStroke(linewidth=3, foreground="white")]


def ids(s):
    return [int(x) for x in re.findall(r"\d+", str(s))]


def runs(flags):
    best = cur = 0
    for f in flags:
        cur = cur + 1 if f else 0
        best = max(best, cur)
    return best


def main():
    man = pd.read_csv(PRE / "01_rd_manifest.csv")
    t = pd.to_datetime(man["end_time"], format="ISO8601")
    pos = {int(p): i for i, p in enumerate(man["pair_index"])}
    day = np.flatnonzero(t.dt.strftime("%Y-%m-%d") == DATE)
    own = np.load(TRK / "arrays/track_ownership_masks.npy", mmap_mode="r")
    fam = pd.read_csv(G / "05_gates/data/tables/04_full_day_family_summary.csv")
    st = pd.read_csv(TRK / "tables/live_tracking_states.csv")
    min_p = int(fam["min_required_detected_patches"].iloc[0])
    min_run = int(fam["min_required_observed_pairs"].iloc[0])
    print("size rule:", min_p, "patches in", min_run, "consecutive images")

    order = []
    for i in day:
        o = np.asarray(own[i])
        for tid in np.unique(o[o > 0]):
            if int(tid) not in order:
                order.append(int(tid))
    short = {tid: n + 1 for n, tid in enumerate(order)}
    color = {tid: PALETTE[(short[tid] - 1) % len(PALETTE)] for tid in order}

    member = {}
    for _, r in fam.iterrows():
        for tid in ids(r["member_track_ids"]):
            member[tid] = r
    missing = [tid for tid in order if tid not in member]
    print("tracks without a family row:", missing)
    order = [tid for tid in order if tid in member]
    fams = []
    for tid in order:
        fid = member[tid]["family_id"]
        if fid not in [f["family_id"] for f in fams]:
            fams.append(member[tid])

    # verify size-gate numbers per family over its whole span
    out_f = []
    for r in fams:
        mt = ids(r["member_track_ids"])
        a, b = pos[int(r["first_pair_index"])], pos[int(r["last_pair_index"])]
        cnt = np.array([int(np.isin(np.asarray(own[i]), mt).sum()) for i in range(a, b + 1)])
        q = cnt >= min_p
        assert int(q.sum()) == int(r["n_size_qualified_pairs"]), (r["family_id"], int(q.sum()))
        assert runs(q) == int(r["longest_consecutive_size_qualified"]), (r["family_id"], runs(q))
        out_f.append(dict(family_id=str(r["family_id"]), status=str(r["status"]),
                          reason=str(r["rejection_reason"]), members=[f"T{short[x]}" for x in mt if x in short],
                          member_ids=mt, n_size_qualified=int(q.sum()), longest_run=runs(q)))

    # birth radius per track
    births = {}
    for tid in order:
        s = st[st.track_id == tid].sort_values("pair_index")
        b = float(s["birth_r_min_px"].dropna().iloc[0])
        anchor = bool(s["is_solar_root_anchor"].iloc[0])
        assert (b <= BIRTH_R) == anchor, (tid, b, anchor)
        first = None
        for p in s["pair_index"]:
            o = np.asarray(own[pos[int(p)]])
            if (o == tid).any():
                first = pos[int(p)]; break
        births[tid] = dict(r_min=b, anchor=anchor, first_index=first)

    kept = {tid: str(member[tid]["status"]).upper() in ("ADMITTED", "ACCEPTED", "KEPT", "PASS", "PASSED")
            for tid in order}
    print("family statuses:", sorted(set(str(r["status"]) for r in fams)))

    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    (OUT / "manifests").mkdir(parents=True, exist_ok=True)

    # birth panel
    fig = plt.figure(figsize=(6, 6), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.add_patch(Circle((128, 128), 124, facecolor="#e6e6e6", edgecolor="none"))
    ax.add_patch(Circle((128, 128), 20, facecolor="black", edgecolor="none"))
    ax.add_patch(Circle((128, 128), BIRTH_R, facecolor="none", edgecolor="#0e2841", lw=2.2, ls=(0, (4, 3))))
    for tid in order:
        i = births[tid]["first_index"]
        m = np.asarray(own[i]) == tid
        rr, cc = np.nonzero(m)
        al = 1.0 if kept[tid] else FAINT
        ax.add_collection(PatchCollection([Rectangle((c * 4, r * 4), 4, 4) for r, c in zip(rr, cc)],
                                          facecolor=color[tid], edgecolor="white", lw=0.3, alpha=al))
        yc, xc = rr * 4 + 2 - 128, cc * 4 + 2 - 128
        j = int(np.argmax(yc ** 2 + xc ** 2)); r = float(np.hypot(yc[j], xc[j])) or 1.0
        x = min(max(128 + xc[j] * (r + 12) / r, 10), 246); y = min(max(128 + yc[j] * (r + 12) / r, 8), 248)
        ax.text(x, y, f"T{short[tid]}", color=color[tid], alpha=al, fontsize=15, fontweight="bold",
                ha="center", va="center", path_effects=STROKE)
    ax.set_xlim(0, 256); ax.set_ylim(0, 256); ax.set_aspect("equal"); ax.axis("off")
    fig.savefig(OUT / "figures/15_filter_birth_20111005.png", facecolor="white"); plt.close(fig)

    # size panel
    n = len(day)
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(fams) + 0.9), dpi=150)
    for k, r in enumerate(fams):
        mt = ids(r["member_track_ids"])
        on = [int(np.isin(np.asarray(own[i]), mt).sum()) for i in day]
        ok = str(r["status"]).upper() in ("ADMITTED", "ACCEPTED", "KEPT", "PASS", "PASSED")
        c = color[[x for x in mt if x in short][0]]
        y = len(fams) - 1 - k
        for j, v in enumerate(on):
            fc = c if v >= min_p else ("#d9d9d9" if v > 0 else "white")
            ax.add_patch(Rectangle((j, y + 0.1), 0.92, 0.8, facecolor=fc, edgecolor="#bfbfbf", lw=0.4,
                                   alpha=1.0 if ok or v < min_p else 0.45))
        lab = " + ".join(f"T{short[x]}" for x in mt if x in short)
        ax.text(-0.6, y + 0.5, lab, ha="right", va="center", fontsize=14, fontweight="bold", color=c,
                alpha=1.0 if ok else 0.5)
    ax.set_xlim(-0.2, n + 0.2); ax.set_ylim(0, len(fams))
    hrs = [j for j in range(n) if t.iloc[day[j]].minute < 30 and t.iloc[day[j]].hour % 6 == 0]
    ax.set_xticks([j + 0.46 for j in hrs]); ax.set_xticklabels([t.iloc[day[j]].strftime("%H:%M") for j in hrs], fontsize=13)
    ax.set_yticks([]); [ax.spines[s].set_visible(False) for s in ("top", "right", "left")]
    fig.tight_layout()
    fig.savefig(OUT / "figures/15_filter_size_20111005.png", facecolor="white"); plt.close(fig)

    meta = dict(date=DATE, birth_radius_px=BIRTH_R, min_patches=min_p, min_consecutive=min_run,
                tracks={f"T{short[t_]}": dict(track_id=t_, color=color[t_], kept=kept[t_], **births[t_])
                        for t_ in order},
                families=out_f, checks="size counts and longest run recomputed = table; birth radius <= 30 "
                                       "agrees with is_solar_root_anchor")
    (OUT / "manifests/15_filtering_20111005.json").write_text(json.dumps(meta, indent=2, default=str))
    for f in out_f:
        print(f["family_id"], f["status"], f["reason"], f["members"], "qualified", f["n_size_qualified"],
              "longest", f["longest_run"])
    for t_ in order:
        print(f"T{short[t_]}", t_, "birth r_min=%.1f" % births[t_]["r_min"], "kept" if kept[t_] else "dropped")
    print("=== COMPLETE ===")


if __name__ == "__main__":
    main()
