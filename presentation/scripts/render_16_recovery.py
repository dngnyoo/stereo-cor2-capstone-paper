#!/usr/bin/env python
"""Render slide 16: patch recovery for one CME on 2010-12-12 (still images).

Runs (December 2010 development month):
  baseline  ~/stereo_cor2_scalability/runs/cpe_e08_e04_full_001
  recovery  ~/stereo_cor2_cpe_recovery/runs/cpe_e10_r1_dec2010_001
One track at one image is shown (by default the largest recovery addition of the day;
override with --pair and --track). Three square crops around its search region, RD
coolwarm +-600 DN/s, everything outside the track's search PA range darkened:
  before : original owned patches (red)
  search : original patches and the search region (dashed)
  after  : original patches (red) and patches added by recovery (green)
No text in the images. The search bounds come from the saved r1_track_frames.csv and
are checked as in the thesis figure script (scripts/build_annual_recovery_figure.py):
patch counts of the gate, seeds and final mask must match the saved values, and every
added patch must lie inside the gate.

Outputs (in ~/stereo_cor2_presentation):
  figures/16_recovery_{before,search,after}.png
  manifests/16_recovery_20101212.json
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from cme_pipeline.utils.geometry import compute_wcs_rasters, circular_diff_deg

HOME = Path.home()
B = HOME / "stereo_cor2_scalability/runs/cpe_e08_e04_full_001"
R = HOME / "stereo_cor2_cpe_recovery/runs/cpe_e10_r1_dec2010_001"
OUT = HOME / "stereo_cor2_presentation"
DATE = "2010-12-12"
RED, GREEN = "#d62728", "#1fa03a"
SHADE = 0.6
MARGIN = 10


def unique(root, name):
    hits = sorted(root.rglob(name))
    if not hits:
        raise SystemExit(f"{name} not found under {root}")
    if len(hits) > 1:
        print(f"note: {len(hits)} copies of {name}, using {hits[0]}")
    return hits[0]


def boxes(ax, mask, color, fill):
    yy, xx = np.nonzero(mask)
    if len(xx):
        ax.add_collection(PatchCollection([Rectangle((x * 4, y * 4), 4, 4) for y, x in zip(yy, xx)],
                                          facecolor=color if fill else "none", edgecolor=color,
                                          linewidth=1.0 if fill else 1.6, alpha=0.75 if fill else 1.0,
                                          zorder=5))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pair", type=int)
    p.add_argument("--track", type=int)
    a = p.parse_args()
    abl = json.loads((R / "ablation_summary.json").read_text())
    assert Path(abl["baseline"]).resolve() == B.resolve(), abl["baseline"]

    m = pd.read_csv(unique(B, "01_rd_manifest.csv"))
    lookup = {int(x): i for i, x in enumerate(m.pair_index)}
    t_all = pd.to_datetime(m.end_time, format="ISO8601")
    rd = np.load(unique(B, "north_up_RD_DNs_per_second.npy"), mmap_mode="r")
    val = np.load(unique(B, "north_up_pair_valid_masks.npy"), mmap_mode="r")
    own_all = np.load(unique(B, "track_ownership_masks.npy"), mmap_mode="r")
    rec_all = np.load(unique(R, "recovery_ownership_masks.npy"), mmap_mode="r")
    rows = pd.read_csv(unique(R, "r1_track_frames.csv"))
    cfg = json.loads((R / "stage_runs/06_recovery/config_snapshot.json").read_text())["recovery"]

    rows["day"] = [t_all.iloc[lookup[int(x)]].strftime("%Y-%m-%d") for x in rows.pair_index]
    d = rows[rows.day == DATE].copy()
    d["added"] = d.n_final - d.n_seed
    print(d.sort_values("added", ascending=False)[["pair_index", "track_id", "n_seed", "n_final", "added", "n_roi"]]
          .head(12).to_string(index=False))
    if a.pair and a.track:
        row = d[(d.pair_index == a.pair) & (d.track_id == a.track)].iloc[0]
    else:
        row = d.sort_values(["added", "pair_index"], ascending=[False, True]).iloc[0]
    pair, t = int(row.pair_index), int(row.track_id)
    i = lookup[pair]
    print("chosen:", pair, str(t_all.iloc[i]), "track", t)

    own = np.asarray(own_all[i]); rec = np.asarray(rec_all[i])
    orig = own == t; final = rec == t; added = final & ~orig
    assert not (orig & ~final).any(), "seed lost"
    wcs = WCS(fits.Header.fromstring(unique(B, "target_wcs_header.txt").read_text(), sep="\n"))
    sx, sy = map(float, wcs.world_to_pixel_values(0., 0.))
    g = compute_wcs_rasters(wcs=wcs, center_xy=(sx, sy), patch_size=4)
    lo, hi = float(row.r_gate_min), float(row.r_gate_max)
    center, span = float(row.bg_c_pa), float(row.bg_span)
    assert np.isclose(lo, float(cfg["inner_radius_px"]))
    gate = (g["patch_rad"] >= lo) & (g["patch_rad"] <= hi) & \
           (np.abs(circular_diff_deg(g["patch_pa"], center)) <= span / 2)
    assert int(gate.sum()) == int(row.n_roi), (int(gate.sum()), int(row.n_roi))
    assert int(orig.sum()) == int(row.n_seed) and int(final.sum()) == int(row.n_final)
    assert not (added & ~gate).any(), "addition outside gate"

    diff = circular_diff_deg(g["pa_raster"], center)
    inside_pa = np.abs(diff) <= span / 2
    field = np.minimum.reduce([g["radius_raster"] - lo, hi - g["radius_raster"], span / 2 - np.abs(diff)])
    ys, xs = np.nonzero(field >= 0)
    for mk in (orig, final):
        yy, xx = np.nonzero(mk)
        ys = np.concatenate([ys, yy * 4, yy * 4 + 3]); xs = np.concatenate([xs, xx * 4, xx * 4 + 3])
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    side = max(xs.max() - xs.min(), ys.max() - ys.min()) + 2 * MARGIN
    side = min(side, 256)
    x0 = min(max(cx - side / 2, 0), 256 - side); y0 = min(max(cy - side / 2, 0), 256 - side)

    cmap = plt.get_cmap("coolwarm").copy(); cmap.set_bad("black")
    v = np.asarray(val[i], bool)
    img = np.where(v, np.asarray(rd[i], float), np.nan)
    shade = np.zeros((256, 256, 4)); shade[..., 3] = np.where(inside_pa, 0, SHADE)
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    (OUT / "manifests").mkdir(parents=True, exist_ok=True)
    for name in ("before", "search", "after"):
        fig = plt.figure(figsize=(6, 6), dpi=150)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(img, cmap=cmap, vmin=-600, vmax=600, origin="lower", extent=(0, 256, 0, 256),
                  interpolation="nearest")
        ax.imshow(shade, origin="lower", extent=(0, 256, 0, 256), interpolation="nearest", zorder=2)
        if name == "search":
            ax.contour(field, levels=[0], origin="lower", extent=(0, 256, 0, 256), colors=["#0e2841"],
                       linestyles="--", linewidths=2.2, zorder=6)
        if name == "after":
            boxes(ax, added, GREEN, True)
        boxes(ax, orig, RED, False)
        ax.set_xlim(x0, x0 + side); ax.set_ylim(y0, y0 + side); ax.axis("off")
        fig.savefig(OUT / f"figures/16_recovery_{name}.png", facecolor="white"); plt.close(fig)

    # "why recovery": the same crop without shading; RD alone, and the final pixel
    # masks of this track without and with recovery (outlines)
    expand = lambda mk: np.repeat(np.repeat(mk, 4, axis=0), 4, axis=1)
    bp = np.asarray(np.load(unique(B, "final_pixel_segmentation_union.npy"), mmap_mode="r")[i]).astype(bool)
    fp = np.asarray(np.load(unique(R, "final_pixel_segmentation_union.npy"), mmap_mode="r")[i]).astype(bool)
    seg_wo = bp & expand(orig); seg_w = fp & expand(final)
    assert not (seg_wo & ~seg_w).any(), "pixel mask shrank with recovery"
    for name, mk, col in (("rd", None, None), ("seg_without", seg_wo, RED), ("seg_with", seg_w, GREEN)):
        fig = plt.figure(figsize=(6, 6), dpi=150)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(img, cmap=cmap, vmin=-600, vmax=600, origin="lower", extent=(0, 256, 0, 256),
                  interpolation="nearest")
        if mk is not None and mk.any():
            ax.contour(mk.astype(float), levels=[0.5], origin="lower", extent=(0, 256, 0, 256),
                       colors=[col], linewidths=2.4, zorder=6)
        ax.set_xlim(x0, x0 + side); ax.set_ylim(y0, y0 + side); ax.axis("off")
        fig.savefig(OUT / f"figures/16_why_{name}.png", facecolor="white"); plt.close(fig)
    print("pixels without / with recovery:", int(seg_wo.sum()), int(seg_w.sum()))

    meta = dict(date=DATE, baseline=str(B), recovery=str(R), pair=pair, end_time=str(t_all.iloc[i]), track_id=t,
                n_seed=int(orig.sum()), n_added=int(added.sum()), n_final=int(final.sum()), n_gate=int(gate.sum()),
                pa_start=float(row.bg_pa_s), pa_end=float(row.bg_pa_e), pa_span=span,
                r_gate=[lo, hi], predicted_front=hi - float(cfg.get("radial_window_px", 13.35)),
                crop_xy_side=[float(x0), float(y0), float(side)], shade_alpha=SHADE,
                pixels_without=int(seg_wo.sum()), pixels_with=int(seg_w.sum()),
                config=cfg, checks="gate/seed/final counts = r1_track_frames.csv; added inside gate; seeds kept")
    (OUT / "manifests/16_recovery_20101212.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: meta[k] for k in ("pair", "end_time", "track_id", "n_seed", "n_added", "n_final",
                                           "pa_start", "pa_end", "r_gate")}, indent=1))
    print("=== COMPLETE ===")


if __name__ == "__main__":
    main()
