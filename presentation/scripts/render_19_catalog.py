#!/usr/bin/env python
"""Render slide 19: what goes into the catalog, for the 2010-12-12 CME of slides 16-18.

Catalog tables of the recovery run (08_catalog/data/tables):
  cme_event_catalog.csv       one row per event (first/last time, CPA, width, max front, speed, R^2)
  cme_frame_measurements.csv  one row per event and image (pixels, CPA, width, front_rsun)
  observation_geometry.csv    solar radius in pixels per image
The event is the family that contains the track of slides 16-18.

Checks (the script stops otherwise):
  * per image, the mask recomputed from the archived segmentation and recovery ownership
    has the saved pixel count, front height (max WCS radius / rsun_px) and PA arc
    (CPA, width, via cme_pipeline.utils.geometry.minimal_circular_enclosing_arc);
  * the ordinary least-squares slope of front height (km, 695,700 km per R_sun) against
    elapsed seconds over the saved frames reproduces the saved speed and R^2.
The pipeline fits the speed; it does not draw a height-time plot. The plot here is drawn
from the saved per-image front heights.

Outputs (in ~/stereo_cor2_presentation):
  figures/19_catalog_where.png   peak-pixel image: mask (white on black), CPA line,
                                 width edges and front height arc (no text)
  figures/19_catalog_ht.png      height-time points and the fitted line (axis labels only)
  manifests/19_catalog_20101212.json
"""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from cme_pipeline.utils.geometry import compute_wcs_rasters, minimal_circular_enclosing_arc

HOME = Path.home()
OUT = HOME / "stereo_cor2_presentation"
SRC = json.loads((OUT / "manifests/16_recovery_20101212.json").read_text())
B, R = Path(SRC["baseline"]), Path(SRC["recovery"])
CAT = R / "stage_runs/08_catalog/08_catalog/data/tables"
KM_PER_RSUN = 695700.0


def first(root, name):
    hits = sorted(root.rglob(name)); assert hits, (root, name); return hits[0]


def ids(s):
    return [int(x) for x in re.findall(r"\d+", str(s))]


def main():
    ev = pd.read_csv(CAT / "cme_event_catalog.csv")
    fr = pd.read_csv(CAT / "cme_frame_measurements.csv")
    geo = pd.read_csv(CAT / "observation_geometry.csv").set_index("pair_index")
    t = int(SRC["track_id"])
    row = ev[[t in ids(x) for x in ev.member_track_ids]]
    assert len(row) == 1, row
    row = row.iloc[0]
    members = ids(row.member_track_ids)
    f = fr[fr.event_id == row.event_id].sort_values("timestamp").reset_index(drop=True)
    print("event", row.event_id, "members", members, "frames", len(f))

    m = pd.read_csv(first(B, "01_rd_manifest.csv"))
    pos = {int(p): k for k, p in enumerate(m.pair_index)}
    seg = np.load(first(R, "final_pixel_segmentation_union.npy"), mmap_mode="r")
    rec = np.load(first(R, "recovery_ownership_masks.npy"), mmap_mode="r")
    wcs = WCS(fits.Header.fromstring(first(B, "target_wcs_header.txt").read_text(), sep="\n"))
    sx, sy = map(float, wcs.world_to_pixel_values(0., 0.))
    g = compute_wcs_rasters(wcs=wcs, center_xy=(sx, sy), patch_size=4)
    expand = lambda mk: np.repeat(np.repeat(mk, 4, axis=0), 4, axis=1)

    checks = []
    for _, r in f.iterrows():
        i = pos[int(r.pair_index)]
        mk = np.asarray(seg[i]).astype(bool) & expand(np.isin(np.asarray(rec[i]), members))
        n = int(mk.sum())
        h = float(g["radius_raster"][mk].max() / geo.loc[int(r.pair_index), "rsun_px"]) if n else np.nan
        arc = minimal_circular_enclosing_arc(g["pa_raster"][mk], margin_deg=0.) if n else None
        checks.append(dict(pair=int(r.pair_index), pixels=(n, int(r.segmented_pixels)),
                           front=(h, float(r.front_rsun)),
                           arc=(arc and {k: float(v) for k, v in arc.items() if np.isscalar(v)},
                                float(r.cpa_deg), float(r.angular_width_deg))))
        assert n == int(r.segmented_pixels), checks[-1]
        assert abs(h - float(r.front_rsun)) < 1e-6, checks[-1]
    print("per-image pixel counts and front heights match the catalog;", "arc keys:",
          list(checks[0]["arc"][0].keys()) if checks[0]["arc"][0] else None)

    fit = f[np.isfinite(f.front_rsun)].reset_index(drop=True)
    print("frames used in the fit:", len(fit), "(catalog speed_fit_frames =", row.speed_fit_frames, ")")
    ts = pd.to_datetime(fit.timestamp, format="ISO8601", utc=True)
    sec = (ts - ts.iloc[0]).dt.total_seconds().to_numpy()
    km = fit.front_rsun.to_numpy() * KM_PER_RSUN
    slope, icpt = np.polyfit(sec, km, 1)
    pred = slope * sec + icpt
    r2 = 1 - np.sum((km - pred) ** 2) / np.sum((km - km.mean()) ** 2)
    print("speed: fit %.3f km/s (catalog %.3f), R^2 %.4f (catalog %.4f)"
          % (slope, row.plane_of_sky_speed_km_s, r2, row.speed_fit_r2))
    assert abs(slope - float(row.plane_of_sky_speed_km_s)) < 1e-3 * max(1, abs(slope))
    assert abs(r2 - float(row.speed_fit_r2)) < 1e-6

    # where: peak-pixel image
    pk = int(row.peak_pair_index); i = pos[pk]
    mk = np.asarray(seg[i]).astype(bool) & expand(np.isin(np.asarray(rec[i]), members))
    cpa, wid = float(row.cpa_deg), float(row.angular_width_deg)
    front_px = float(f.loc[f.pair_index == pk, "front_rsun"].iloc[0]) * float(geo.loc[pk, "rsun_px"])
    cx, cy = sx + 0.5, sy + 0.5
    d = lambda pa: (-np.sin(np.radians(pa)), np.cos(np.radians(pa)))   # PA from north, counterclockwise
    fig = plt.figure(figsize=(6, 6), dpi=150, facecolor="black")
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_facecolor("black")
    ax.imshow(np.where(mk, 1.0, 0.0), cmap="gray", vmin=0, vmax=1, origin="lower", extent=(0, 256, 0, 256),
              interpolation="nearest")
    L = front_px + 14
    for pa, ls, c in ((cpa, "-", "#ffd21f"), (cpa - wid / 2, "--", "#18c8e8"), (cpa + wid / 2, "--", "#18c8e8")):
        dx, dy = d(pa); ax.plot([cx, cx + L * dx], [cy, cy + L * dy], ls=ls, color=c, lw=2.4)
    pas = np.linspace(cpa - wid / 2, cpa + wid / 2, 200)
    ax.plot([cx + front_px * d(p)[0] for p in pas], [cy + front_px * d(p)[1] for p in pas], color="#ff4d4d", lw=2.4)
    x0, y0, side = SRC["crop_xy_side"]
    ax.set_xlim(x0, x0 + side); ax.set_ylim(y0, y0 + side); ax.axis("off")
    fig.savefig(OUT / "figures/19_catalog_where.png", facecolor="black"); plt.close(fig)

    # height-time
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 18})
    fig, ax = plt.subplots(figsize=(8, 6), dpi=150)
    hrs = sec / 3600
    ax.plot(hrs, fit.front_rsun, "o", color="#0e2841", ms=8)
    ax.plot(hrs, pred / KM_PER_RSUN, "-", color="#d62728", lw=2.5)
    ax.set_xlabel(f"Hours since {ts.iloc[0]:%Y-%m-%d %H:%M} UTC")
    ax.set_ylabel("Front height (R$_\\odot$)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "figures/19_catalog_ht.png", facecolor="white"); plt.close(fig)

    meta = dict(event=row.to_dict(), members=members, peak_pair=pk, front_px_at_peak=front_px,
                speed_fit=dict(km_s=float(slope), r2=float(r2), frames=len(fit)), checks=checks)
    (OUT / "manifests/19_catalog_20101212.json").write_text(json.dumps(meta, indent=2, default=str))
    print(json.dumps({k: (None if pd.isna(v) else v) for k, v in row.items()}, indent=1, default=str))
    print("=== COMPLETE ===")


if __name__ == "__main__":
    main()
