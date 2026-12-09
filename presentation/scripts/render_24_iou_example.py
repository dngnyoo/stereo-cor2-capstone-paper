#!/usr/bin/env python
"""Render slide 24 (spatial overlap): angular IoU and area IoU on one RD image.

Example: 2010-12-12 07:54 UTC (same image as slides 16-22), reference SEEDS.
--method identity (default): E12 run without recovery (e12_2010_identity_002), slide 24
--method r1: E12 run with recovery (e12_2010_r1_002), area figure only, slide 25
The computed IoUs must match E12 global_frame_scores.csv for this pair (else it stops).
Sources (read only), as in scripts/render_e12_qualitative_cases.py:
  e12/full_catalog_002/global_anchors_001/eligible_rd_manifest.csv   global pair index
  e12/full_catalog_002/boundary_reconciled/identity_evaluation_frames.csv
        our events at that image: cpa_deg, angular_width_deg, front_rsun
  e12/full_catalog_002/global_alignment_001/reference_anchor_geometry.csv
        reference events at that image: catalog, cpa, width, height
  e12/full_catalog_002/global_scores_001/  period summary (frame-weighted means);
        any per-frame score file there is printed for this pair
  RD, valid mask, WCS and rsun_px from the E12 2010 identity run (shared by r1).

Definitions (thesis Ch. 5):
  angular IoU : union of [cpa - w/2, cpa + w/2] over the events of each set, IoU of the
                two angle sets on the circle (computed here on a 0.01 deg grid).
  area IoU    : each event's sector from 2.7 R_sun to its front (ours: front_rsun,
                SEEDS: height), clipped at 15 R_sun; union per set; IoU of the regions.
                Computed here on the image pixels inside the field of view and printed
                next to any E12 per-frame value.
The thesis calls the second one "sector-envelope IoU"; on the slide it is "area IoU".

Outputs (in ~/stereo_cor2_presentation): no text in the images.
  figures/slide24/24_iou_angular.png  RD (coolwarm, +-600 DN/s as slides 16-22), our sectors (green) and SEEDS sectors (blue)
        drawn as two arcs outside the field; shared angles filled yellow across the field
  figures/slide24/24_iou_area.png     RD, our area (green outline), SEEDS area (blue
        outline), shared area filled yellow
  figures/slide25/25_area_{identity,r1}.png  area figure per method (slide 25)
  manifests/24_iou_20101212_{method}.json
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from cme_pipeline.utils.geometry import compute_wcs_rasters

HOME = Path.home()
E12 = HOME / "cor2_evaluation/e12"
FULL = E12 / "full_catalog_002"
RUNS = HOME / "stereo_cor2_e12/runs"
E12_NAME = {"identity": "Identity", "r1": "R1"}
OUT = HOME / "stereo_cor2_presentation"
T = pd.Timestamp("2010-12-12 07:54:24", tz="UTC")
REF = "SEEDS"
COL = {"ours": "#22c55e", "ref": "#3b82f6", "both": "#facc15"}
R_IN, R_OUT = 2.7, 15.0


def times(s):
    return pd.to_datetime(s, utc=True, format="mixed")


def arcset(sectors, step=0.01):
    a = np.arange(0, 360, step)
    on = np.zeros(a.size, bool)
    for cpa, w in sectors:
        on |= np.abs((a - cpa + 180) % 360 - 180) <= w / 2
    return a, on


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["identity", "r1"], default="identity",
                    help="identity: without recovery (slide 24); r1: with recovery (slide 25)")
    args = ap.parse_args()
    # RD, valid mask, WCS and rsun_px come from the identity run for both methods: the r1
    # run reuses its preprocessing/detection (as in scripts/render_e12_qualitative_cases.py)
    RUN = RUNS / "e12_2010_identity_002"
    an = pd.read_csv(FULL / "global_anchors_001/eligible_rd_manifest.csv")
    an["stamp"] = times(an.stamp)
    row = an[(an.stamp - T).abs() < pd.Timedelta(seconds=90)]
    assert len(row) == 1, row
    row = row.iloc[0]
    gid, fi = int(row.pair_index), int(row.f_idx)
    print("global pair", gid, "f_idx", fi, "run_year", row.run_year, "stamp", row.stamp)

    fr = pd.read_csv(FULL / f"boundary_reconciled/{args.method}_evaluation_frames.csv")
    fr["stamp"] = times(fr.timestamp)
    ours = fr[(fr.stamp - T).abs() < pd.Timedelta(seconds=90)]
    print("our events at this image:\n", ours[["reconciled_lineage_key", "cpa_deg", "angular_width_deg", "front_rsun"]].to_string(index=False))
    refs = pd.read_csv(FULL / "global_alignment_001/reference_anchor_geometry.csv")
    refs = refs[refs.pair_index.eq(gid)]
    print("reference events at this image:\n", refs.to_string(index=False))
    ref = refs[refs.catalog.eq(REF) & np.isfinite(refs.cpa) & np.isfinite(refs.width)]
    assert len(ours) and len(ref), "need both sets"

    # RD and geometry of the E12 identity run
    dm = RUN / "stage_runs/01_02_preprocessing_detection/02_detection/data/qc/detection_metadata.json"
    sci = Path(json.loads(dm.read_text())["input_dir"])
    raw = pd.read_csv(sci / "01_rd_manifest.csv")
    assert abs((times(raw.end_time.iloc[fi]) - T).total_seconds()) < 90, raw.end_time.iloc[fi]
    rd = np.asarray(np.load(sci / "north_up_RD_DNs_per_second.npy", mmap_mode="r")[fi], float)
    val = np.asarray(np.load(sci / "north_up_pair_valid_masks.npy", mmap_mode="r")[fi], bool)
    geo = pd.read_csv(RUN / "stage_runs/08_catalog/08_catalog/data/tables/observation_geometry.csv")
    rsun = float(geo.rsun_px.iloc[fi])
    wcs = WCS(fits.Header.fromstring((sci / "target_wcs_header.txt").read_text(), sep="\n"))
    sx, sy = map(float, wcs.world_to_pixel_values(0., 0.))
    ras = compute_wcs_rasters(wcs=wcs, center_xy=(sx, sy), patch_size=4)
    pa = np.asarray(ras["pa_raster"], float)
    rad = np.asarray(ras["radius_raster"], float) / rsun
    fov = val & (rad >= R_IN) & (rad <= R_OUT)
    # orientation used for the drawn arcs: north up, east left (PA 90 left of the Sun)
    yc, xc = int(round(sy)), int(round(sx))
    assert abs(pa[yc + 60, xc] % 360) < 5 or abs(pa[yc + 60, xc] % 360) > 355, pa[yc + 60, xc]
    assert abs(pa[yc, xc - 60] - 90) < 5, pa[yc, xc - 60]

    # angular IoU
    o_sec = list(zip(ours.cpa_deg, ours.angular_width_deg))
    r_sec = list(zip(ref.cpa, ref.width))
    a, oa = arcset(o_sec)
    _, ra = arcset(r_sec)
    ang_iou = (oa & ra).sum() / (oa | ra).sum()

    # area IoU on pixels
    def region(secs_fronts):
        m = np.zeros(pa.shape, bool)
        for cpa, w, front in secs_fronts:
            top = R_OUT if not np.isfinite(front) else min(front, R_OUT)
            m |= (np.abs((pa - cpa + 180) % 360 - 180) <= w / 2) & (rad >= R_IN) & (rad <= top)
        return m & fov
    o_reg = region(zip(ours.cpa_deg, ours.angular_width_deg, ours.front_rsun))
    r_reg = region(zip(ref.cpa, ref.width, ref.height))
    area_iou = (o_reg & r_reg).sum() / (o_reg | r_reg).sum()
    print(f"angular IoU {ang_iou:.4f}  (ours {oa.mean()*360:.1f} deg, {REF} {ra.mean()*360:.1f} deg, shared {(oa&ra).mean()*360:.1f} deg)")
    print(f"area IoU (pixels) {area_iou:.4f}  (ours {o_reg.sum()}, {REF} {r_reg.sum()}, shared {(o_reg&r_reg).sum()} px)")

    # E12 scores
    sc = FULL / "global_scores_001"
    for p in sorted(sc.glob("*.csv")):
        d = pd.read_csv(p, low_memory=False)
        print(f"--- {p.name}: {len(d)} rows, columns {list(d.columns)}")
        if "pair_index" in d.columns:
            z = d[d.pair_index.eq(gid)]
            with pd.option_context("display.width", 300, "display.max_columns", 40):
                print(z.to_string(index=False))
    s = pd.read_csv(sc / "period_frame_summary.csv")
    keep = s[s.metric.isin(["angular_iou", "region_iou", "cactus_liftoff_angular_iou"])]
    with pd.option_context("display.width", 300, "display.max_columns", 40):
        print(keep.to_string(index=False))

    gs = pd.read_csv(sc / "global_frame_scores.csv", usecols=["pair_index", "catalog_a", "catalog_b", "angular_iou", "region_iou"])
    e = gs[gs.pair_index.eq(gid) & gs.catalog_a.eq(E12_NAME[args.method]) & gs.catalog_b.eq(REF)]
    assert len(e) == 1, e
    e = e.iloc[0]
    print(f"E12 per-frame: angular {e.angular_iou:.4f}, area {e.region_iou:.4f}")
    assert abs(e.angular_iou - ang_iou) < 0.005 and abs(e.region_iou - area_iou) < 0.01, "differs from E12"

    # figures
    img = np.where(val, rd, np.nan)
    ext = (-sx / rsun, (rd.shape[1] - sx) / rsun, -sy / rsun, (rd.shape[0] - sy) / rsun)

    def base():
        fig, ax = plt.subplots(figsize=(6, 6), dpi=200)
        cmap = plt.get_cmap("coolwarm").copy(); cmap.set_bad("black")
        ax.imshow(img, origin="lower", cmap=cmap, vmin=-600, vmax=600, extent=ext)
        ax.set_xlim(-18, 18); ax.set_ylim(-18, 18); ax.set_aspect("equal"); ax.axis("off")
        fig.patch.set_facecolor("white")
        return fig, ax

    # PA is counterclockwise from north; screen angle = 90 + PA (north up, east left)
    def arc_wedges(ax, on, r0, r1, color, alpha):
        d = np.diff(np.r_[0, on.astype(int), 0])
        starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        for s0, e0 in zip(starts, ends):
            lo, hi = a[s0], a[e0 - 1]
            ax.add_patch(Wedge((0, 0), r1, 90 + lo, 90 + hi, width=r1 - r0, color=color, alpha=alpha, lw=0))

    if args.method == "identity":
      fig, ax = base()
      arc_wedges(ax, oa & ra, R_IN, R_OUT, COL["both"], 0.35)
      arc_wedges(ax, oa, 15.6, 16.6, COL["ours"], 1)
      arc_wedges(ax, ra, 16.9, 17.9, COL["ref"], 1)
      (OUT / "figures/slide24").mkdir(parents=True, exist_ok=True)
      fig.savefig(OUT / "figures/slide24/24_iou_angular.png", bbox_inches="tight", pad_inches=0.02)
      plt.close(fig)

    fig, ax = base()
    both = np.where(o_reg & r_reg, 1.0, np.nan)
    ax.imshow(both, origin="lower", cmap=matplotlib.colors.ListedColormap([COL["both"]]), alpha=0.55, extent=ext)
    for m, c in ((o_reg, COL["ours"]), (r_reg, COL["ref"])):
        ax.contour(m.astype(float), levels=[0.5], colors=[c], linewidths=2.2, origin="lower", extent=ext)
    for path in ([OUT / "figures/slide24/24_iou_area.png"] if args.method == "identity" else []) + \
            [OUT / f"figures/slide25/25_area_{args.method}.png"]:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
        print("Saved", path)
    plt.close(fig)

    man = dict(method=args.method, stamp=str(T), global_pair=gid, f_idx=fi, reference=REF,
               ours=ours[["reconciled_lineage_key", "cpa_deg", "angular_width_deg", "front_rsun"]].to_dict("records"),
               ref=ref[["catalog", "cpa", "width", "height"]].to_dict("records"),
               angular_iou=round(float(ang_iou), 4), area_iou_pixels=round(float(area_iou), 4))
    (OUT / "manifests").mkdir(parents=True, exist_ok=True)
    (OUT / f"manifests/24_iou_20101212_{args.method}.json").write_text(json.dumps(man, indent=2, default=str) + "\n")
    print(json.dumps(man, indent=1, default=str))
    print("=== COMPLETE ===")


if __name__ == "__main__":
    main()
