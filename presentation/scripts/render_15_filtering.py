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

    # birth panel: one image of the day; tracked patches in track colors, untracked
    # tracking-input components (could not start a track) in gray
    from scipy.ndimage import label
    tin = np.load(TRK / "arrays/tracking_input_activation_p04.npy", mmap_mode="r")
    rd = np.load(PRE / "north_up_RD_DNs_per_second.npy", mmap_mode="r")
    val = np.load(PRE / "north_up_pair_valid_masks.npy", mmap_mode="r")
    yy, xx = np.mgrid[0:64, 0:64]
    rad = np.hypot(yy * 4 + 2 - 128, xx * 4 + 2 - 128)
    per_frame, violations = [], []
    for i in day:
        o = np.asarray(own[i]); un = (np.asarray(tin[i]) > 0) & (o == 0)
        lab, n = label(un, structure=np.ones((3, 3), int))
        rmins = [float(rad[lab == c].min()) for c in range(1, n + 1)]
        violations += [(int(i), r) for r in rmins if r <= BIRTH_R]
        per_frame.append((sum(r > BIRTH_R for r in rmins), int(i), rmins))
    print("untracked components with r_min <= 30 px:", violations)
    nbest, bi, brm = max(per_frame, key=lambda x: (x[0], -abs(x[1] - 10987)))
    print("birth example:", str(man.iloc[bi]["end_time"]), "untracked components:", nbest,
          "r_min:", [round(r, 1) for r in brm])
    cmap = plt.get_cmap("coolwarm").copy(); cmap.set_bad("black")
    fig = plt.figure(figsize=(6, 6), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1])
    v = np.asarray(val[bi], bool)
    ax.imshow(np.where(v, np.asarray(rd[bi], float), np.nan), cmap=cmap, vmin=-600, vmax=600,
              origin="lower", extent=(0, 256, 0, 256), interpolation="nearest")
    o = np.asarray(own[bi]); un = (np.asarray(tin[bi]) > 0) & (o == 0)
    rr, cc = np.nonzero(un)
    ax.add_collection(PatchCollection([Rectangle((c * 4, r * 4), 4, 4) for r, c in zip(rr, cc)],
                                      facecolor="#8a8a8a", edgecolor="white", lw=0.3))
    for tid in np.unique(o[o > 0]):
        tid = int(tid); m = o == tid; rr, cc = np.nonzero(m)
        ax.add_collection(PatchCollection([Rectangle((c * 4, r * 4), 4, 4) for r, c in zip(rr, cc)],
                                          facecolor=color[tid], edgecolor="white", lw=0.3))
        yc, xc = rr * 4 + 2 - 128, cc * 4 + 2 - 128
        j = int(np.argmax(yc ** 2 + xc ** 2)); r = float(np.hypot(yc[j], xc[j])) or 1.0
        x = min(max(128 + xc[j] * (r + 12) / r, 10), 246); y = min(max(128 + yc[j] * (r + 12) / r, 8), 248)
        ax.text(x, y, f"T{short[tid]}", color=color[tid], fontsize=15, fontweight="bold",
                ha="center", va="center", path_effects=STROKE)
    lab_u, n_u = label(un, structure=np.ones((3, 3), int))
    for c in range(1, n_u + 1):
        comp = lab_u == c
        rr, cc = np.nonzero(comp)
        rmin = float(rad[comp].min())
        yc, xc = rr * 4 + 2 - 128, cc * 4 + 2 - 128
        j = int(np.argmax(yc ** 2 + xc ** 2)); r = float(np.hypot(yc[j], xc[j])) or 1.0
        x = min(max(128 + xc[j] * (r + 10) / r, 40), 216); y = min(max(128 + yc[j] * (r + 10) / r, 8), 248)
        ax.text(x, y, f"distance {rmin:.0f} px:\nrejected", color="#d62728", fontsize=12, fontweight="bold",
                ha="left" if xc[j] >= 0 else "right", va="center", path_effects=STROKE)
    ax.add_patch(Circle((128, 128), BIRTH_R, facecolor="none", edgecolor="#0e2841", lw=2.4, ls=(0, (4, 3))))
    ax.set_xlim(0, 256); ax.set_ylim(0, 256); ax.set_aspect("equal"); ax.axis("off")
    fig.savefig(OUT / "figures/15_filter_birth_20111005.png", facecolor="white"); plt.close(fig)
    birth_example = dict(array_index=bi, end_time=str(man.iloc[bi]["end_time"]),
                         untracked_r_min=brm, violations_on_day=violations)

    # size panel: the image where the rejected family has the most patches, on the RD
    rej = [r for r in fams if str(r["status"]).upper() == "REJECTED"]
    assert rej, "no rejected family on the day"
    rf = rej[0]; rmt = ids(rf["member_track_ids"])
    counts = [(int(np.isin(np.asarray(own[i]), rmt).sum()), int(i)) for i in day]
    nmax, si = max(counts)
    print("size example:", str(man.iloc[si]["end_time"]), "rejected family patches:", nmax)
    fig = plt.figure(figsize=(6, 6), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1])
    v = np.asarray(val[si], bool)
    ax.imshow(np.where(v, np.asarray(rd[si], float), np.nan), cmap=cmap, vmin=-600, vmax=600,
              origin="lower", extent=(0, 256, 0, 256), interpolation="nearest")
    o = np.asarray(own[si])
    for tid in np.unique(o[o > 0]):
        tid = int(tid); m = o == tid; rr, cc = np.nonzero(m)
        ax.add_collection(PatchCollection([Rectangle((c * 4, r * 4), 4, 4) for r, c in zip(rr, cc)],
                                          facecolor=color[tid], edgecolor="white", lw=0.3))
        yc, xc = rr * 4 + 2 - 128, cc * 4 + 2 - 128
        j = int(np.argmax(yc ** 2 + xc ** 2)); r = float(np.hypot(yc[j], xc[j])) or 1.0
        x = min(max(128 + xc[j] * (r + 12) / r, 10), 246); y = min(max(128 + yc[j] * (r + 12) / r, 8), 248)
        if tid in rmt:
            fr = [f for f in out_f if f["family_id"] == str(rf["family_id"])][0]
            ax.text(x, y, f"T{short[tid]}  size {int(m.sum())}\n{fr['longest_run']} in a row: rejected",
                    color="#d62728", fontsize=12, fontweight="bold", ha="left" if xc[j] >= 0 else "right",
                    va="center", path_effects=STROKE)
        else:
            ax.text(x, y, f"T{short[tid]}", color=color[tid], fontsize=15, fontweight="bold",
                    ha="center", va="center", path_effects=STROKE)
    ax.set_xlim(0, 256); ax.set_ylim(0, 256); ax.set_aspect("equal"); ax.axis("off")
    fig.savefig(OUT / "figures/15_filter_size_20111005.png", facecolor="white"); plt.close(fig)
    size_example = dict(array_index=si, end_time=str(man.iloc[si]["end_time"]), rejected_family=str(rf["family_id"]),
                        patches=nmax)

    meta = dict(date=DATE, birth_radius_px=BIRTH_R, min_patches=min_p, min_consecutive=min_run,
                tracks={f"T{short[t_]}": dict(track_id=t_, color=color[t_], kept=kept[t_], **births[t_])
                        for t_ in order},
                birth_example=birth_example, size_example=size_example, families=out_f, checks="size counts and longest run recomputed = table; birth radius <= 30 "
                                       "agrees with is_solar_root_anchor; untracked components listed with r_min")
    (OUT / "manifests/15_filtering_20111005.json").write_text(json.dumps(meta, indent=2, default=str))
    for f in out_f:
        print(f["family_id"], f["status"], f["reason"], f["members"], "qualified", f["n_size_qualified"],
              "longest", f["longest_run"])
    for t_ in order:
        print(f"T{short[t_]}", t_, "birth r_min=%.1f" % births[t_]["r_min"], "kept" if kept[t_] else "dropped")
    print("=== COMPLETE ===")


if __name__ == "__main__":
    main()
