#!/usr/bin/env python
"""Slide 7: Science vs Beacon COR2-A total-brightness (d7) images on one day.

1. Summarises the day's FITS files per archive folder: count, image size, file size,
   median time step, and a few header keywords (read-only).
2. Draws one Science and one Beacon image taken closest to TARGET, each calibrated with
   the run's own calibrate_no_msb (no reprojection), at its native pixel grid, with a
   log stretch between the 1st and 99.5th percentile of its own valid pixels.
   The two images are saved as separate PNGs (no text in them; labels go on the slide).
Run with PYTHONPATH=$HOME/stereo_cor2_scalability in the cor2-research env.
"""
import glob
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits

from cme_pipeline import north_up_preprocessing as nup

ROOT = Path("/data/STEREO_COR/STEREO-A")
DAY = "20111005"
TARGET = "2011-10-05T20:24"
OUT = Path.home() / "stereo_cor2_presentation/slide07"


def hdr_time(h):
    return str(h.get("DATE-OBS", h.get("DATE_OBS", "")))[:19]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary, pick = {}, {}
    for folder in sorted(p for p in ROOT.iterdir() if p.is_dir()):
        files = sorted(glob.glob(str(folder / DAY / "*.fts")) + glob.glob(str(folder / DAY / "*.fits")))
        if not files:
            continue
        rows = []
        for f in files:
            with fits.open(f) as hd:
                h = hd[0].header
                rows.append(dict(file=Path(f).name, t=hdr_time(h), nx=h.get("NAXIS1"), ny=h.get("NAXIS2"),
                                 bytes=Path(f).stat().st_size, exptime=h.get("EXPTIME"),
                                 polar=h.get("POLAR"), comp=h.get("COMPRESS", h.get("COMPFACT")),
                                 summed=h.get("SUMMED", h.get("IPSUM")), obsrvtry=h.get("OBSRVTRY"),
                                 detector=h.get("DETECTOR")))
        d7 = [r for r in rows if "d7" in r["file"]]
        ts = sorted(np.datetime64(r["t"]) for r in d7 if r["t"])
        dt = np.diff(ts).astype("timedelta64[s]").astype(float) / 60 if len(ts) > 1 else []
        summary[folder.name] = dict(
            n_files=len(rows), n_d7=len(d7),
            sizes=Counter(f"{r['nx']}x{r['ny']}" for r in d7).most_common(3),
            median_kb=float(np.median([r["bytes"] for r in d7]) / 1024) if d7 else None,
            median_step_min=float(np.median(dt)) if len(dt) else None,
            polar=Counter(str(r["polar"]) for r in d7).most_common(3),
            comp=Counter(str(r["comp"]) for r in d7).most_common(3),
            summed=Counter(str(r["summed"]) for r in d7).most_common(3),
            example=d7[0] if d7 else None)
        if d7:
            tgt = np.datetime64(TARGET)
            best = min((r for r in d7 if r["t"]), key=lambda r: abs(np.datetime64(r["t"]) - tgt))
            pick[folder.name] = (folder / DAY / best["file"], best)
    print(json.dumps(summary, indent=1, default=str))

    for name, (path, row) in pick.items():
        img, hdr = nup.calibrate_no_msb(Path(path))
        x = np.asarray(img, float)
        v = np.isfinite(x) & (x > 0)
        lo, hi = np.percentile(x[v], [1, 99.5])
        disp = np.where(v, np.log10(np.clip(x, lo, hi)), np.nan)
        cmap = plt.get_cmap("gray").copy(); cmap.set_bad("black")
        n = x.shape[1]
        fig = plt.figure(figsize=(4, 4), dpi=max(100, n // 4))
        ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off()
        ax.imshow(disp, cmap=cmap, origin="lower", interpolation="nearest")
        png = OUT / f"07_{name}_{row['t'].replace(':', '')}.png"
        fig.savefig(png); plt.close(fig)
        summary[name]["drawn"] = dict(file=str(path), time=row["t"], shape=list(x.shape), png=png.name)
        print("drew", name, row["t"], x.shape, png.name)
    (OUT / "07_science_vs_beacon.json").write_text(json.dumps(summary, indent=2, default=str))
    print("=== COMPLETE ===")


if __name__ == "__main__":
    main()
