#!/usr/bin/env python
"""Render slide 13: one accepted and two rejected images from 2011-11-21.

Each panel: RD (coolwarm +-600 DN/s, invalid black) with the preliminary P4
patches (red boxes) that the QC checks look at. No text in the images; the
decision, active fraction and Q go in slide text boxes from the manifest.

Choice (fixed rule, not by eye):
  VALID              -> the VALID image with the highest Q (clearly concentrated)
  GLOBAL_ACTIVATION  -> the image with the median active fraction among GLOBAL_ACTIVATION
  SPATIAL_QC         -> the image with the median Q among SPATIAL_QC
The preliminary P4 map is replayed with detection_replay.py and verified for every
image of the day (as in render_02_quality_control.py), or the script stops.

Outputs (in ~/stereo_cor2_presentation):
  figures/13_qc_{valid,global,spatial}_20111121.png
  manifests/13_qc_examples_20111121.json
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import detection_replay as dr

HOME = Path.home()
BASE = HOME / "stereo_cor2_scalability/runs/cpe_e09_2011_full_001/stage_runs"
PRE = BASE / "01_02_preprocessing_detection/01_preprocessing/data/acquisition/preprocessed"
DET = BASE / "01_02_preprocessing_detection/02_detection/data"
OUT = HOME / "stereo_cor2_presentation"
DATE = "2011-11-21"
EXPECTED = {"VALID": 21, "GLOBAL_ACTIVATION": 9, "SPATIAL_QC": 5}
VLIM = 600.0
PX, DPI = 600, 100
RED = "#d62728"
LW = 0.9
TAGS = {"VALID": "valid", "GLOBAL_ACTIVATION": "global", "SPATIAL_QC": "spatial"}


def boxes(mask):
    rr, cc = np.nonzero(mask)
    return PatchCollection([Rectangle((c * 4, r * 4), 4, 4) for r, c in zip(rr, cc)],
                           facecolor="none", edgecolor=RED, linewidth=LW)


def median_pick(df, col):
    s = df.sort_values([col, "end_time"]).reset_index(drop=True)
    return s.iloc[(len(s) - 1) // 2]


def main():
    man = pd.read_csv(PRE / "01_rd_manifest.csv")
    t = pd.to_datetime(man["end_time"], format="ISO8601")
    idx = np.flatnonzero(t.dt.strftime("%Y-%m-%d") == DATE)
    qcd = pd.read_csv(DET / "qc/normalized_qc_decisions.csv").set_index("pair_index")
    p16 = pd.read_csv(DET / "p16_spatial_diagnostics/p16_spatial_metrics.csv",
                      usecols=["pair_index", "active_fraction_pre_p04"]).set_index("pair_index")
    fds = pd.read_csv(DET / "raw/frame_detection_summary.csv").set_index("pair_index")
    rd = np.load(PRE / "north_up_RD_DNs_per_second.npy", mmap_mode="r")
    val = np.load(PRE / "north_up_pair_valid_masks.npy", mmap_mode="r")
    raw = np.load(DET / "raw/patch_state_p04.npy", mmap_mode="r")

    rows, maps = [], {}
    for i in idx:
        pair = int(man.iloc[i]["pair_index"]); row = fds.loc[pair]
        t24 = {16: float(row["T24_p16"]), 8: float(row["T24_p08"]), 4: float(row["T24_p04"])}
        r = dr.replay(rd[i], val[i], t24, score_mode=str(row["score_mode"]))
        dr.verify(r, row, raw[i])
        act = float(p16.loc[pair, "active_fraction_pre_p04"])
        assert abs(r["active_fraction_pre"] - act) < 1e-9
        maps[int(i)] = r["p04"]
        rows.append(dict(array_index=int(i), pair_index=pair, end_time=str(man.iloc[i]["end_time"]),
                         qc_status=str(qcd.loc[pair, "qc_status"]), active_fraction=act,
                         Q=float(qcd.loc[pair, "normalized_variance"]), n_p4=int(r["p04"].sum())))
    df = pd.DataFrame(rows)
    assert df["qc_status"].value_counts().to_dict() == EXPECTED

    pick = {"VALID": df[df.qc_status == "VALID"].sort_values("Q").iloc[-1],
            "GLOBAL_ACTIVATION": median_pick(df[df.qc_status == "GLOBAL_ACTIVATION"], "active_fraction"),
            "SPATIAL_QC": median_pick(df[df.qc_status == "SPATIAL_QC"], "Q")}

    cmap = plt.get_cmap("coolwarm").copy(); cmap.set_bad("black")
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    (OUT / "manifests").mkdir(parents=True, exist_ok=True)
    out = {}
    for status, p in pick.items():
        i = int(p["array_index"])
        img = np.where(np.asarray(val[i]), np.asarray(rd[i], float), np.nan)
        fig = plt.figure(figsize=(PX / DPI, PX / DPI), dpi=DPI)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(img, cmap=cmap, vmin=-VLIM, vmax=VLIM, origin="lower",
                  extent=(0, 256, 0, 256), interpolation="nearest")
        ax.add_collection(boxes(maps[i]))
        ax.set_xlim(0, 256); ax.set_ylim(0, 256); ax.axis("off")
        png = OUT / "figures" / f"13_qc_{TAGS[status]}_20111121.png"
        fig.savefig(png); plt.close(fig)
        out[status] = dict(p.to_dict(), file=png.name)
        q = "not evaluated" if status == "GLOBAL_ACTIVATION" else f"{p['Q']:.2f}"
        print(f"{status:18s} {p['end_time'][11:16]} active={p['active_fraction']:.0%} Q={q} -> {png.name}")

    meta = dict(date=DATE, rule="VALID: max Q; GLOBAL: median active fraction; SPATIAL: median Q",
                limits=dict(active_fraction=0.70, Q=1.5), rd_limits=[-VLIM, VLIM],
                note="Q is not evaluated for GLOBAL_ACTIVATION (global check first)",
                picks=out, day=rows)
    (OUT / "manifests" / "13_qc_examples_20111121.json").write_text(json.dumps(meta, indent=2, default=float))
    print("=== COMPLETE ===")


if __name__ == "__main__":
    main()
