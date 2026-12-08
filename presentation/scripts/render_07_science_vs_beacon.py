#!/usr/bin/env python
"""Slide 7: Science vs Beacon COR2-A total-brightness (d7) images on one day.

1. Summarises the day's FITS files per archive folder: count, image size, file size,
   median time step, and a few header keywords (read-only).
2. Lists every file kind (name suffix) in each folder, and also draws the largest-format
   image of the ins_data ("science") folder nearest TARGET (total brightness if any).
3. Draws a d7 availability timeline for the day (science = ins_data vs beacon).
4. Draws one Science and one Beacon image taken closest to TARGET, each calibrated with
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
    # every file type in the ins_data ("science") folder, and the largest image near TARGET
    allrows = {}
    for folder in sorted(p for p in ROOT.iterdir() if p.is_dir()):
        rows = []
        for f in sorted(glob.glob(str(folder / DAY / "*.fts"))):
            with fits.open(f) as hd:
                h = hd[0].header
                rows.append(dict(file=Path(f).name, t=hdr_time(h), nx=h.get("NAXIS1"), polar=h.get("POLAR"),
                                 kind=Path(f).name.split("_")[-1][:2]))
        allrows[folder.name] = rows
        summary.setdefault(folder.name, {})["by_kind"] = {
            k: dict(n=sum(r["kind"] == k for r in rows),
                    sizes=Counter(str(r["nx"]) for r in rows if r["kind"] == k).most_common(3),
                    polar=Counter(str(r["polar"]) for r in rows if r["kind"] == k).most_common(4))
            for k in sorted({r["kind"] for r in rows})}
    print(json.dumps(summary, indent=1, default=str))
    tgt = np.datetime64(TARGET)
    big = [r for r in allrows.get("science", []) if r["t"] and r["nx"] and r["nx"] > 256
           and str(r["polar"]) in ("1001.0", "1001")]
    if not big:
        big = [r for r in allrows.get("science", []) if r["t"] and r["nx"] and r["nx"] > 256]
    if big:
        nxmax = max(r["nx"] for r in big)
        best = min((r for r in big if r["nx"] == nxmax), key=lambda r: abs(np.datetime64(r["t"]) - tgt))
        pick["science_fullres"] = (ROOT / "science" / DAY / best["file"], best)
    # availability timeline of the d7 images used by the pipeline (no text: labels on the slide)
    fig, ax = plt.subplots(figsize=(10, 1.6), dpi=200)
    for y, name, col in [(1, "science", "#1f4e9c"), (0, "beacon", "#e08a00")]:
        ts = [np.datetime64(r["t"]) for r in allrows.get(name, []) if r["kind"] == "d7" and r["t"]]
        hrs = [(t - np.datetime64(DAY[:4] + "-" + DAY[4:6] + "-" + DAY[6:])) / np.timedelta64(1, "h") for t in ts]
        ax.vlines(hrs, y - 0.35, y + 0.35, color=col, lw=2)
    ax.set_xlim(0, 24); ax.set_ylim(-0.6, 1.6); ax.set_yticks([])
    ax.set_xticks(range(0, 25, 3)); ax.tick_params(labelsize=14)
    for sp in ("left", "right", "top"):
        ax.spines[sp].set_visible(False)
    fig.savefig(OUT / "07_availability_timeline.png", bbox_inches="tight", facecolor="white"); plt.close(fig)

    for name, (path, row) in pick.items():
        try:
            img, hdr = nup.calibrate_no_msb(Path(path))
        except Exception as e:  # e.g. a polarized full-res image the d7 calibration does not handle
            print("calibration failed for", name, path.name, repr(e)); img = fits.getdata(path).astype(float)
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
        summary.setdefault(name, {})["drawn"] = dict(file=str(path), time=row["t"], shape=list(x.shape), png=png.name)
        print("drew", name, row["t"], x.shape, png.name)
    (OUT / "07_science_vs_beacon.json").write_text(json.dumps(summary, indent=2, default=str))
    print("=== COMPLETE ===")


if __name__ == "__main__":
    main()
