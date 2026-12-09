#!/usr/bin/env python
"""Render slide 18: pixel segmentation for the 2010-12-12 07:54 CME (still images).

Same CME, image, crop and PA shading as slides 16-17 (read from
manifests/16_recovery_20101212.json written by render_16_recovery.py).
Steps (thesis Ch. 4, island-first segmentation), replayed for the whole image:
  ROI     = valid pixels of the recovered patches with 22 <= r <= 122.5 px (WCS radius)
  core    = ROI & cached standardized RD > 0
  islands = remove 8-connected islands < 16 px
  holes   = fill enclosed holes of <= 16 px, then restrict to ROI again
The replayed global mask must equal the archived final_pixel_segmentation_union of the
recovery run exactly (hole connectivity 8, else 4, is chosen by that test), or the
script stops. Panels (this track only; no text in the images):
  1 recovered patches (red)     2 positive pixels (yellow)
  3 removed islands (gray), filled holes (cyan), kept (yellow)
  4 final mask: white on black, no RD
Outputs: figures/18_seg_{patches,positive,cleanup,final}.png, manifests/18_segmentation_20101212.json
"""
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
from scipy.ndimage import binary_fill_holes, gaussian_filter, label
from cme_pipeline.utils.geometry import compute_wcs_rasters, circular_diff_deg

HOME = Path.home()
OUT = HOME / "stereo_cor2_presentation"
SRC = json.loads((OUT / "manifests/16_recovery_20101212.json").read_text())
B, R = Path(SRC["baseline"]), Path(SRC["recovery"])
R_IN, R_OUT, MIN_ISLAND, MAX_HOLE = 22.0, 122.5, 16, 16
RED, YELLOW, CYAN, GRAY = "#d62728", "#ffd21f", "#18c8e8", "#8a8a8a"
SHADE = 0.6


def first(root, name):
    hits = sorted(root.rglob(name))
    assert hits, (root, name)
    return hits[0]


def overlay(ax, mask, color, alpha=0.85):
    rgba = np.zeros(mask.shape + (4,))
    rgba[mask] = list(matplotlib.colors.to_rgb(color)) + [alpha]
    ax.imshow(rgba, origin="lower", extent=(0, 256, 0, 256), interpolation="nearest", zorder=4)


def main():
    m = pd.read_csv(first(B, "01_rd_manifest.csv"))
    i = {int(p): k for k, p in enumerate(m.pair_index)}[int(SRC["pair"])]
    t = int(SRC["track_id"])
    rd = np.asarray(np.load(first(B, "north_up_RD_DNs_per_second.npy"), mmap_mode="r")[i], np.float32)
    valid = np.asarray(np.load(first(B, "north_up_pair_valid_masks.npy"), mmap_mode="r")[i], bool)
    rec = np.asarray(np.load(first(R, "recovery_ownership_masks.npy"), mmap_mode="r")[i])
    own = np.asarray(np.load(first(B, "track_ownership_masks.npy"), mmap_mode="r")[i])
    archived = np.asarray(np.load(first(R, "final_pixel_segmentation_union.npy"), mmap_mode="r")[i]).astype(bool)
    wcs = WCS(fits.Header.fromstring(first(B, "target_wcs_header.txt").read_text(), sep="\n"))
    sx, sy = map(float, wcs.world_to_pixel_values(0., 0.))
    g = compute_wcs_rasters(wcs=wcs, center_xy=(sx, sy), patch_size=4)
    expand = lambda mk: np.repeat(np.repeat(mk, 4, axis=0), 4, axis=1)

    # tracking-cache standardization (as in scripts/build_annual_recovery_figure.py)
    den = gaussian_filter(valid.astype(float), 1., mode="constant", cval=0.)
    num = gaussian_filter(np.where(valid, rd, 0.), 1., mode="constant", cval=0.)
    good = valid & (den > 0)
    smooth = np.full(rd.shape, np.nan, np.float32); smooth[good] = (num[good] / den[good]).astype(np.float32)
    v = smooth[good & np.isfinite(smooth)]
    z = np.zeros(rd.shape, np.float32)
    if v.size and float(v.std()) > 0:
        z[good] = (smooth[good] - float(v.mean())) / float(v.std())

    radius = g["radius_raster"]
    roi = expand(rec > 0) & valid & (radius >= R_IN) & (radius <= R_OUT)
    core = roi & (z > 0)
    lab, n = label(core, structure=np.ones((3, 3), int))
    sizes = np.bincount(lab.ravel())
    kept = core & (sizes[lab] >= MIN_ISLAND)
    removed = core & ~kept
    result = None
    for conn in (8, 4):
        holes = binary_fill_holes(kept) & ~kept
        hl, hn = label(holes, structure=np.ones((3, 3), int) if conn == 8 else None)
        hs = np.bincount(hl.ravel())
        small = holes & (hs[hl] <= MAX_HOLE)
        final = (kept | small) & roi
        print(f"hole connectivity {conn}: replay {int(final.sum())} px, archived {int(archived.sum())} px, "
              f"differ {int((final != archived).sum())}")
        if np.array_equal(final, archived):
            result = (conn, small, final); break
    assert result is not None, "replayed segmentation differs from archived"
    conn, filled, final = result

    tr = expand(rec == t)
    fam = final & tr
    print("this track: ROI", int((roi & tr).sum()), "positive", int((core & tr).sum()), "islands removed",
          int((removed & tr).sum()), "holes filled", int((filled & tr).sum()), "final", int(fam.sum()))

    cmap = plt.get_cmap("coolwarm").copy(); cmap.set_bad("black")
    img = np.where(valid, rd.astype(float), np.nan)
    inside = np.abs(circular_diff_deg(g["pa_raster"], (SRC["pa_start"] + SRC["pa_span"] / 2) % 360)) <= SRC["pa_span"] / 2
    shade = np.zeros((256, 256, 4)); shade[..., 3] = np.where(inside, 0, SHADE)
    x0, y0, side = SRC["crop_xy_side"]
    for name in ("patches", "positive", "cleanup", "final"):
        fig = plt.figure(figsize=(6, 6), dpi=150)
        ax = fig.add_axes([0, 0, 1, 1])
        if name == "final":
            ax.imshow(np.where(fam, 1.0, 0.0), cmap="gray", vmin=0, vmax=1, origin="lower",
                      extent=(0, 256, 0, 256), interpolation="nearest")
        else:
            ax.imshow(img, cmap=cmap, vmin=-600, vmax=600, origin="lower", extent=(0, 256, 0, 256),
                      interpolation="nearest")
            ax.imshow(shade, origin="lower", extent=(0, 256, 0, 256), interpolation="nearest", zorder=2)
            if name == "patches":
                yy, xx = np.nonzero(rec == t)
                ax.add_collection(PatchCollection([Rectangle((x * 4, y * 4), 4, 4) for y, x in zip(yy, xx)],
                                                  facecolor="none", edgecolor=RED, linewidth=1.2, zorder=5))
            elif name == "positive":
                overlay(ax, core & tr, YELLOW)
            else:
                overlay(ax, kept & tr, YELLOW)
                overlay(ax, removed & tr, GRAY, 1.0)
                overlay(ax, filled & tr, CYAN, 1.0)
        ax.set_xlim(x0, x0 + side); ax.set_ylim(y0, y0 + side); ax.axis("off")
        fig.savefig(OUT / f"figures/18_seg_{name}.png", facecolor="black" if name == "final" else "white")
        plt.close(fig)

    meta = dict(source=SRC, hole_connectivity=conn, replay_equals_archived=True,
                track=dict(roi=int((roi & tr).sum()), positive=int((core & tr).sum()),
                           islands_removed=int((removed & tr).sum()), holes_filled=int((filled & tr).sum()),
                           final=int(fam.sum())),
                image=dict(roi=int(roi.sum()), positive=int(core.sum()), islands_removed=int(removed.sum()),
                           holes_filled=int(filled.sum()), final=int(final.sum())))
    (OUT / "manifests/18_segmentation_20101212.json").write_text(json.dumps(meta, indent=2))
    print("=== COMPLETE ===")


if __name__ == "__main__":
    main()
