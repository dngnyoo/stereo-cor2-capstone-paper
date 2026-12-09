#!/usr/bin/env python
"""Render slide 13: one accepted and two rejected images, with spatial-QC tile maps.

Row 1 (per example): RD (coolwarm +-600 DN/s, invalid black) with the preliminary
P4 patches (red boxes) and the 16 QC tiles (64 x 64 px, white grid).
Row 2: relative tile weight = tile excess / mean tile excess, from the pipeline's own
cme_pipeline.p16_spatial_diagnostics.spatial_metrics. The variance of these weights
is Q. Common color scale for the two evaluated examples; ineligible tiles gray.
No tile map for the global-activation example (Q is not evaluated there).
No text in the images; decisions and values go in slide text boxes.

Choice (fixed rule, not by eye):
  VALID              2011-11-21, the VALID image with the highest Q
  GLOBAL_ACTIVATION  2011-11-21, median active fraction among GLOBAL_ACTIVATION
  SPATIAL_QC         2011-11-08, lowest active fraction among SPATIAL_QC
                     (rejected for spread, not for covering the image)
Every image of both days is replayed and verified (detection_replay.py), and for
each example the recomputed Q must equal the saved normalized_variance.

Outputs (in ~/stereo_cor2_presentation):
  figures/13_qc_{valid,global,spatial}.png        RD + boxes + tile grid
  figures/13_qc_{valid,spatial}_tiles.png         relative tile weight
  manifests/13_qc_examples.json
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
from cme_pipeline.live_detection import _smooth_and_z, _scores
from cme_pipeline.p16_spatial_diagnostics import spatial_metrics

HOME = Path.home()
BASE = HOME / "stereo_cor2_scalability/runs/cpe_e09_2011_full_001/stage_runs"
PRE = BASE / "01_02_preprocessing_detection/01_preprocessing/data/acquisition/preprocessed"
DET = BASE / "01_02_preprocessing_detection/02_detection/data"
OUT = HOME / "stereo_cor2_presentation"
DAYS = {"VALID": "2011-11-21", "GLOBAL_ACTIVATION": "2011-11-21", "SPATIAL_QC": "2011-11-08"}
VLIM = 600.0
PX, DPI = 600, 100
RED = "#d62728"
LW = 0.9
TAGS = {"VALID": "valid", "GLOBAL_ACTIVATION": "global", "SPATIAL_QC": "spatial"}


def boxes(mask):
    rr, cc = np.nonzero(mask)
    return PatchCollection([Rectangle((c * 4, r * 4), 4, 4) for r, c in zip(rr, cc)],
                           facecolor="none", edgecolor=RED, linewidth=LW)


def square_axes():
    fig = plt.figure(figsize=(PX / DPI, PX / DPI), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    return fig, ax


def grid(ax, color, lw):
    for e in range(64, 256, 64):
        ax.axhline(e, color=color, lw=lw); ax.axvline(e, color=color, lw=lw)


def main():
    man = pd.read_csv(PRE / "01_rd_manifest.csv")
    t = pd.to_datetime(man["end_time"], format="ISO8601")
    qcd = pd.read_csv(DET / "qc/normalized_qc_decisions.csv").set_index("pair_index")
    p16 = pd.read_csv(DET / "p16_spatial_diagnostics/p16_spatial_metrics.csv",
                      usecols=["pair_index", "active_fraction_pre_p04"]).set_index("pair_index")
    fds = pd.read_csv(DET / "raw/frame_detection_summary.csv").set_index("pair_index")
    rd = np.load(PRE / "north_up_RD_DNs_per_second.npy", mmap_mode="r")
    val = np.load(PRE / "north_up_pair_valid_masks.npy", mmap_mode="r")
    raw = np.load(DET / "raw/patch_state_p04.npy", mmap_mode="r")

    rows, maps = [], {}
    for day in sorted(set(DAYS.values())):
        for i in np.flatnonzero(t.dt.strftime("%Y-%m-%d") == day):
            pair = int(man.iloc[i]["pair_index"]); row = fds.loc[pair]
            t24 = {16: float(row["T24_p16"]), 8: float(row["T24_p08"]), 4: float(row["T24_p04"])}
            r = dr.replay(rd[i], val[i], t24, score_mode=str(row["score_mode"]))
            dr.verify(r, row, raw[i])
            act = float(p16.loc[pair, "active_fraction_pre_p04"])
            assert abs(r["active_fraction_pre"] - act) < 1e-9
            maps[int(i)] = r["p04"]
            rows.append(dict(day=day, array_index=int(i), pair_index=pair, end_time=str(man.iloc[i]["end_time"]),
                             qc_status=str(qcd.loc[pair, "qc_status"]), active_fraction=act,
                             Q=float(qcd.loc[pair, "normalized_variance"]), n_p4=int(r["p04"].sum())))
    df = pd.DataFrame(rows)
    print(df.groupby(["day", "qc_status"]).size())

    def on(status):
        d = df[(df.day == DAYS[status]) & (df.qc_status == status)]
        assert len(d), status
        return d
    g = on("GLOBAL_ACTIVATION").sort_values(["active_fraction", "end_time"]).reset_index(drop=True)
    pick = {"VALID": on("VALID").sort_values("Q").iloc[-1],
            "GLOBAL_ACTIVATION": g.iloc[(len(g) - 1) // 2],
            "SPATIAL_QC": on("SPATIAL_QC").sort_values("active_fraction").iloc[0]}

    cmap = plt.get_cmap("coolwarm").copy(); cmap.set_bad("black")
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    (OUT / "manifests").mkdir(parents=True, exist_ok=True)
    out, rel = {}, {}
    for status, p in pick.items():
        i = int(p["array_index"]); pair = int(p["pair_index"])
        v = np.asarray(val[i], bool)
        img = np.where(v, np.asarray(rd[i], float), np.nan)
        fig, ax = square_axes()
        ax.imshow(img, cmap=cmap, vmin=-VLIM, vmax=VLIM, origin="lower",
                  extent=(0, 256, 0, 256), interpolation="nearest")
        ax.add_collection(boxes(maps[i]))
        grid(ax, "white", 1.6)
        ax.set_xlim(0, 256); ax.set_ylim(0, 256); ax.axis("off")
        png = OUT / "figures" / f"13_qc_{TAGS[status]}.png"
        fig.savefig(png); plt.close(fig)
        entry = dict(p.to_dict(), file=png.name)

        if status != "GLOBAL_ACTIVATION":
            z, _, _, _ = _smooth_and_z(np.asarray(rd[i], np.float64), v, denoiser="gaussian")
            score, eligible = _scores(z, v, 16, score_mode="abs")
            metrics, accepted, active, _, clipped = spatial_metrics(
                score, eligible, float(fds.loc[pair, "T24_p16"]), tile_size=4)
            q = float(metrics["p16_normalized_weighted_tile_variance"])
            assert abs(q - p["Q"]) <= 1e-9 * max(1, abs(q)), (q, p["Q"])
            tiles = np.full((4, 4), np.nan)
            for y in range(4):
                for x in range(4):
                    reg = np.s_[4 * y:4 * y + 4, 4 * x:4 * x + 4]
                    if accepted[reg].sum() >= 4:
                        tiles[y, x] = clipped[reg][accepted[reg]].mean()
            f = tiles[np.isfinite(tiles)]
            assert abs(np.var(f) / np.mean(f) ** 2 - q) <= 1e-9 * max(1, q)
            rel[status] = tiles / np.nanmean(tiles)
            entry.update(Q_recomputed=q, n_tiles=int(np.isfinite(tiles).sum()),
                         relative_tile_weight=[[None if not np.isfinite(a) else float(a) for a in r_]
                                               for r_ in rel[status]])
        out[status] = entry
        qtxt = "not evaluated" if status == "GLOBAL_ACTIVATION" else f"{p['Q']:.3f}"
        print(f"{status:18s} {p['end_time'][:16]} active={p['active_fraction']:.1%} Q={qtxt} -> {png.name}")

    vmax = max(float(np.nanmax(a)) for a in rel.values())
    cm = plt.get_cmap("YlOrBr").copy(); cm.set_bad("#bbbbbb")
    for status, a in rel.items():
        fig, ax = square_axes()
        ax.imshow(a, cmap=cm, vmin=0, vmax=vmax, origin="lower", extent=(0, 256, 0, 256),
                  interpolation="nearest")
        grid(ax, "white", 3)
        ax.set_xlim(0, 256); ax.set_ylim(0, 256); ax.axis("off")
        png = OUT / "figures" / f"13_qc_{TAGS[status]}_tiles.png"
        fig.savefig(png); plt.close(fig)
        out[status]["tiles_file"] = png.name

    meta = dict(days=DAYS, rule="VALID: max Q; GLOBAL: median active fraction; SPATIAL: lowest active fraction",
                limits=dict(active_fraction=0.70, Q=1.5), rd_limits=[-VLIM, VLIM],
                tile_color=dict(cmap="YlOrBr", vmin=0, vmax=vmax, ineligible="#bbbbbb"),
                note="Q is not evaluated for GLOBAL_ACTIVATION (global check first)",
                picks=out, days_table=rows)
    (OUT / "manifests" / "13_qc_examples.json").write_text(json.dumps(meta, indent=2, default=float))
    print("tile weight color max:", round(vmax, 2))
    print("=== COMPLETE ===")


if __name__ == "__main__":
    main()
