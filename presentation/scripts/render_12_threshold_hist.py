#!/usr/bin/env python
"""Render slide 12: why the 24-hour threshold uses the median and MAD.

For one target image (2011-10-05 04:54, pair 10988) this script
  1. replays the P16 patch scores of every image in the 24 hours before it
     (detection_replay.py, each image verified against the saved outputs),
  2. finds which pooling rule reproduces the saved T24_p16 of the target image
     (window end inclusive or exclusive, all images or VALID only); it stops if
     none matches, so the plotted threshold is the one the run used,
  3. draws the pooled score histogram with the median, the saved threshold
     median + 3 x 1.4826 x MAD, and, for comparison, mean + 3 x SD of the same pool.

Outputs (in ~/stereo_cor2_presentation):
  figures/12_threshold_hist_20111005.png
  manifests/12_threshold_hist_20111005.json
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import detection_replay as dr

HOME = Path.home()
BASE = HOME / "stereo_cor2_scalability/runs/cpe_e09_2011_full_001/stage_runs"
PRE = BASE / "01_02_preprocessing_detection/01_preprocessing/data/acquisition/preprocessed"
DET = BASE / "01_02_preprocessing_detection/02_detection/data"
OUT = HOME / "stereo_cor2_presentation"
NAME = "12_threshold_hist_20111005"
TARGET_INDEX, TARGET_PAIR = 10987, 10988
K, C = 3.0, 1.4826
TOL = 1e-6


def mad_threshold(x):
    m = float(np.median(x))
    return m + K * C * float(np.median(np.abs(x - m))), m


def main():
    man = pd.read_csv(PRE / "01_rd_manifest.csv")
    t = pd.to_datetime(man["end_time"], format="ISO8601")
    assert int(man.iloc[TARGET_INDEX]["pair_index"]) == TARGET_PAIR
    t0 = t.iloc[TARGET_INDEX]
    rd = np.load(PRE / "north_up_RD_DNs_per_second.npy", mmap_mode="r")
    val = np.load(PRE / "north_up_pair_valid_masks.npy", mmap_mode="r")
    raw = np.load(DET / "raw/patch_state_p04.npy", mmap_mode="r")
    fds = pd.read_csv(DET / "raw/frame_detection_summary.csv").set_index("pair_index")
    saved = float(fds.loc[TARGET_PAIR, "T24_p16"])

    win = np.flatnonzero((t >= t0 - pd.Timedelta(hours=24)) & (t <= t0))
    pool = {}
    for i in win:
        pair = int(man.iloc[i]["pair_index"]); row = fds.loc[pair]
        t24 = {16: float(row["T24_p16"]), 8: float(row["T24_p08"]), 4: float(row["T24_p04"])}
        r = dr.replay(rd[i], val[i], t24, score_mode=str(row["score_mode"]))
        if r is None:
            continue
        dr.verify(r, row, raw[i])
        pool[int(i)] = dict(scores=r["scores"][16][r["accepted"][16]], t=t.iloc[i], status=str(row["status"]))

    rules = {}
    for lo_open in (False, True):
        for hi_incl in (False, True):
            for valid_only in (False, True):
                xs = [p["scores"] for i, p in pool.items()
                      if (p["t"] > t0 - pd.Timedelta(hours=24) if lo_open else True)
                      and (p["t"] <= t0 if hi_incl else p["t"] < t0)
                      and (p["status"] == "VALID" or not valid_only)]
                if not xs:
                    continue
                x = np.concatenate(xs)
                thr, _ = mad_threshold(x)
                rules[(lo_open, hi_incl, valid_only)] = (abs(thr - saved), x)
    for k, (d, x) in sorted(rules.items(), key=lambda kv: kv[1][0]):
        print("start_open=%s end_inclusive=%s valid_only=%s  |T - saved| = %.3g  n=%d" % (*k, d, len(x)))
    best = min(rules, key=lambda k: rules[k][0])
    diff, x = rules[best]
    assert diff <= TOL, f"no pooling rule reproduces saved T24_p16={saved} (best diff {diff})"

    thr, med = mad_threshold(x)
    mean, sd = float(x.mean()), float(x.std())
    thr_sd = mean + K * sd

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 20})
    fig, ax = plt.subplots(figsize=(12, 5.6), dpi=150)
    bins = np.linspace(0, float(np.percentile(x, 99.9)) * 1.05, 70)
    ax.hist(x, bins=bins, color="#9aa7b8", edgecolor="white", linewidth=0.4)
    ax.set_yscale("log")
    top = ax.get_ylim()[1]
    for v, c, ls, lab in [(med, "#0e2841", "-", "median"),
                          (thr, "#d62728", "-", "median + 3 × 1.4826 × MAD"),
                          (thr_sd, "#1f4fbf", "--", "mean + 3 × SD")]:
        ax.axvline(v, color=c, ls=ls, lw=2.5)
        ax.text(v, top * 0.6, " " + lab, color=c, rotation=90, va="top", ha="right", fontsize=18)
    ax.set_xlabel("P16 patch score (95th percentile of |z| in the patch)")
    ax.set_ylabel("Number of patches")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    (OUT / "manifests").mkdir(parents=True, exist_ok=True)
    png = OUT / "figures" / f"{NAME}.png"
    fig.savefig(png, facecolor="white"); plt.close(fig)

    meta = dict(name=NAME, target=dict(array_index=TARGET_INDEX, pair_index=TARGET_PAIR, end_time=str(t0)),
                pooling_rule=dict(zip(("start_open", "end_inclusive", "valid_only"), best)),
                n_images=len(pool), n_patches=int(len(x)), saved_T24_p16=saved, replayed_T24_p16=thr,
                median=med, mean=mean, sd=sd, mean_plus_3sd=thr_sd,
                frac_above_mad_threshold=float((x > thr).mean()),
                frac_above_sd_threshold=float((x > thr_sd).mean()))
    (OUT / "manifests" / f"{NAME}.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    print("Saved", png)
    print("=== COMPLETE ===")


if __name__ == "__main__":
    main()
