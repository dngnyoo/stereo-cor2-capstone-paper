#!/usr/bin/env python
"""Slide 7 images: the same CME in a Science (2048x2048) and a Beacon (256x256) image.

Both are calibrated with the run's calibrate_no_msb (native grid, no reprojection) and
divided by the same-type image taken closest to DT earlier, so the static corona cancels
and the moving CME shows. Gray map, fixed ratio range, invalid black. Saves, for each:
the full frame and a crop of the same sky region (fractions of the frame), no text.
Also prints the cadence of each image type on the day.
Run with PYTHONPATH=$HOME/stereo_cor2_scalability in the cor2-research env.
"""
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits

from cme_pipeline import north_up_preprocessing as nup

ROOT = Path("/data/STEREO_COR/STEREO-A")
DAY, TARGET, DT_MIN = "20111005", np.datetime64("2011-10-05T20:24"), 60
RATIO = (0.97, 1.12)
R_IN, R_OUT = 0.17, 0.97  # valid annulus as a fraction of the half-width (occulter and FOV edge black)
CROP = (0.10, 0.55, 0.05, 0.50)  # x0, x1, y0, y1 as fractions of the frame (origin lower-left)
OUT = Path.home() / "stereo_cor2_presentation/slide07"


def frames(folder, kind, nx):
    rows = []
    for f in sorted(glob.glob(str(ROOT / folder / DAY / f"*_{kind}*.fts"))):
        h = fits.getheader(f)
        if h.get("NAXIS1") == nx and str(h.get("POLAR")) in ("1001", "1001.0"):
            rows.append((np.datetime64(str(h["DATE-OBS"])[:19]), Path(f)))
    return rows


def draw(img, path, crop=None):
    cmap = plt.get_cmap("gray").copy(); cmap.set_bad("black")
    n = img.shape[0]
    if crop:
        x0, x1, y0, y1 = (int(round(c * n)) for c in crop)
        img = img[y0:y1, x0:x1]
    fig = plt.figure(figsize=(4, 4 * img.shape[0] / img.shape[1]), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off()
    ax.imshow(img, cmap=cmap, vmin=RATIO[0], vmax=RATIO[1], origin="lower", interpolation="nearest")
    fig.savefig(path); plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {}
    for name, folder, kind, nx in [("science", "science", "d4", 2048), ("beacon", "beacon", "d7", 256)]:
        rows = frames(folder, kind, nx)
        ts = np.array([t for t, _ in rows])
        steps = np.diff(ts).astype("timedelta64[s]").astype(float) / 60
        print(name, kind, nx, "n =", len(rows), "step min/median/max (min):",
              steps.min() if len(steps) else None, np.median(steps) if len(steps) else None,
              steps.max() if len(steps) else None)
        i = int(np.argmin(np.abs(ts - TARGET)))
        j = int(np.argmin(np.abs(ts - (ts[i] - np.timedelta64(DT_MIN, "m")))))
        a, _ = nup.calibrate_no_msb(rows[i][1]); b, _ = nup.calibrate_no_msb(rows[j][1])
        a = np.asarray(a, float); b = np.asarray(b, float)
        with np.errstate(all="ignore"):
            r = np.where((a > 0) & (b > 0), a / b, np.nan)
        n = r.shape[0]; yy, xx = np.mgrid[:n, :n]
        rr = np.hypot(xx - (n - 1) / 2, yy - (n - 1) / 2) / (n / 2)
        r[(rr < R_IN) | (rr > R_OUT)] = np.nan
        draw(r, OUT / f"07_{name}_ratio_full.png")
        draw(r, OUT / f"07_{name}_ratio_crop.png", CROP)
        meta[name] = dict(kind=kind, size=nx, n=len(rows), median_step_min=float(np.median(steps)),
                          image=str(rows[i][1]), time=str(ts[i]), previous=str(rows[j][1]),
                          previous_time=str(ts[j]), ratio_range=list(RATIO), crop=list(CROP), annulus=[R_IN, R_OUT])
    (OUT / "07_resolution.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=1))
    print("=== COMPLETE ===")


if __name__ == "__main__":
    main()
