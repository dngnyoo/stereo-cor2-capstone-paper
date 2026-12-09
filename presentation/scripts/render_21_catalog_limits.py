#!/usr/bin/env python
"""Render slide 21 (catalog limitations): how each catalog reports the 2010-12-12 07:54 CME.

RD at 2010-12-12 07:54 UTC (pair 461, same image as slides 16-19), full 256 frame,
coverage limited to 2.7-15 R_sun. Each panel shades the angular sectors a source
reports as active at that time (no text in the images):
  ours   : final mask of the event (outline) and its CPA +- width/2 sector
  CACTus : events with onset <= t <= onset + liftoff duration (cactus_events.csv)
  SEEDS  : the frame row at t (seeds_frames.csv, PASTART..PAEND)
  MVCC   : the frame row at t (mvcc_frames.csv, CPA +- width/2)
PA is counterclockwise from solar north for all sources (pipeline WCS rasters).

Outputs (in ~/stereo_cor2_presentation):
  figures/21_limits_{ours,cactus,seeds[,mvcc]}.png, manifests/21_catalog_limits_20101212.json
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from cme_pipeline.utils.geometry import compute_wcs_rasters

HOME = Path.home()
OUT = HOME / "stereo_cor2_presentation"
SRC = json.loads((OUT / "manifests/16_recovery_20101212.json").read_text())
CAT19 = json.loads((OUT / "manifests/19_catalog_20101212.json").read_text())
B, R = Path(SRC["baseline"]), Path(SRC["recovery"])
ROOT = Path("/home/dyoo12/cor2_evaluation/catalogs")
T = pd.Timestamp("2010-12-12 07:54", tz="UTC")
COL = {"ours": "#22c55e", "cactus": "#e08a00", "seeds": "#3b82f6", "mvcc": "#d946ef"}


def first(root, name):
    hits = sorted(root.rglob(name)); assert hits, (root, name); return hits[0]


def sector_mask(pa, lo, hi):
    lo %= 360; hi %= 360
    return (pa >= lo) & (pa <= hi) if lo <= hi else (pa >= lo) | (pa <= hi)


def main():
    m = pd.read_csv(first(B, "01_rd_manifest.csv"))
    i = {int(p): k for k, p in enumerate(m.pair_index)}[int(SRC["pair"])]
    assert abs((pd.to_datetime(m.end_time.iloc[i], utc=True) - T).total_seconds()) < 120
    rd = np.asarray(np.load(first(B, "north_up_RD_DNs_per_second.npy"), mmap_mode="r")[i], float)
    val = np.asarray(np.load(first(B, "north_up_pair_valid_masks.npy"), mmap_mode="r")[i], bool)
    seg = np.asarray(np.load(first(R, "final_pixel_segmentation_union.npy"), mmap_mode="r")[i]).astype(bool)
    rec = np.asarray(np.load(first(R, "recovery_ownership_masks.npy"), mmap_mode="r")[i])
    geo = pd.read_csv(R / "stage_runs/08_catalog/08_catalog/data/tables/observation_geometry.csv").set_index("pair_index")
    rsun = float(geo.loc[int(SRC["pair"]), "rsun_px"])
    wcs = WCS(fits.Header.fromstring(first(B, "target_wcs_header.txt").read_text(), sep="\n"))
    sx, sy = map(float, wcs.world_to_pixel_values(0., 0.))
    g = compute_wcs_rasters(wcs=wcs, center_xy=(sx, sy), patch_size=4)
    pa, rad = g["pa_raster"], g["radius_raster"] / rsun
    ring = (rad >= 2.7) & (rad <= 15)
    expand = lambda mk: np.repeat(np.repeat(mk, 4, axis=0), 4, axis=1)
    members = [int(x) for x in str(CAT19["event"]["member_track_ids"]).strip("[]").split(",")]
    ours = seg & expand(np.isin(rec, members))

    sectors = {}
    cpa, wid = float(CAT19["event"]["cpa_deg"]), float(CAT19["event"]["angular_width_deg"])
    sectors["ours"] = [(cpa - wid / 2, cpa + wid / 2, CAT19["event"]["event_id"])]

    ce = pd.read_csv(ROOT / "cactus/normalized/20101212/cactus_events.csv")
    on = pd.to_datetime(ce.onset_utc, utc=True)
    act = ce[(on <= T) & (T <= on + pd.to_timedelta(ce.liftoff_duration_hours, unit="h"))]
    sectors["cactus"] = [(r.cpa_deg - r.angular_width_deg / 2, r.cpa_deg + r.angular_width_deg / 2,
                          r.catalog_event_id) for r in act.itertuples()]

    sf = pd.read_csv(ROOT / "seeds/20101212/seeds_frames.csv")
    st = pd.to_datetime(sf.DATE + " " + sf.TIME, format="%Y/%m/%d %H:%M:%S", utc=True)
    srow = sf[(st - T).abs() <= pd.Timedelta(seconds=60)]
    sectors["seeds"] = [(r.PASTART, r.PAEND, r.parent_event_id) for r in srow.itertuples()]

    mv_files = [p for p in (ROOT / "mvcc").rglob("*.csv") if "20101212" in str(p) or "201012" in p.name]
    print("MVCC files for the date:", [str(p) for p in mv_files])
    for p in mv_files:
        df = pd.read_csv(p); print("  ", p.name, list(df.columns)); print(df.head(10).to_string(index=False))

    mf = pd.read_csv(ROOT / "mvcc/normalized/20101212/mvcc_frames.csv")
    mt = pd.to_datetime(mf.timestamp_utc, utc=True)
    mrow = mf[(mt - T).abs() <= pd.Timedelta(seconds=60)]
    sectors["mvcc"] = [(r.cpa_deg - r.angular_width_deg / 2, r.cpa_deg + r.angular_width_deg / 2, r.catalog_event_id)
                       for r in mrow.itertuples()]
    print("MVCC widths of this event over time:",
          [(str(a)[11:16], w) for a, w in zip(mt[mf.catalog_event_id.isin(mrow.catalog_event_id)],
                                             mf.angular_width_deg[mf.catalog_event_id.isin(mrow.catalog_event_id)])])

    for k, v in sectors.items():
        print(k, [(round(a, 1) % 360, round(b, 1) % 360, n) for a, b, n in v])

    cmap = plt.get_cmap("coolwarm").copy(); cmap.set_bad("black")
    img = np.where(val, rd, np.nan)
    for name, secs in sectors.items():
        fig = plt.figure(figsize=(6, 6), dpi=150)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(img, cmap=cmap, vmin=-600, vmax=600, origin="lower", extent=(0, 256, 0, 256),
                  interpolation="nearest")
        for lo, hi, _ in secs:
            mk = ring & sector_mask(pa, lo, hi)
            rgba = np.zeros((256, 256, 4)); rgba[mk] = list(matplotlib.colors.to_rgb(COL[name])) + [0.28]
            ax.imshow(rgba, origin="lower", extent=(0, 256, 0, 256), interpolation="nearest", zorder=3)
            ax.contour(mk.astype(float), levels=[0.5], origin="lower", extent=(0, 256, 0, 256),
                       colors=[COL[name]], linewidths=2.6, zorder=4)
        if name == "ours":
            ax.contour(ours.astype(float), levels=[0.5], origin="lower", extent=(0, 256, 0, 256),
                       colors=["white"], linewidths=1.4, zorder=5)
        ax.set_xlim(0, 256); ax.set_ylim(0, 256); ax.axis("off")
        fig.savefig(OUT / f"figures/21_limits_{name}.png", facecolor="white"); plt.close(fig)

    meta = dict(time=str(T), pair=int(SRC["pair"]), rsun_px=rsun, ring_rsun=[2.7, 15],
                sectors={k: [dict(pa_start=float(a) % 360, pa_end=float(b) % 360, id=str(n)) for a, b, n in v]
                         for k, v in sectors.items()},
                mvcc_files=[str(p) for p in mv_files])
    (OUT / "manifests/21_catalog_limits_20101212.json").write_text(json.dumps(meta, indent=2))
    print("=== COMPLETE ===")


if __name__ == "__main__":
    main()
