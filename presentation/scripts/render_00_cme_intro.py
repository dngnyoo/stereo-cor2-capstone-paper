#!/usr/bin/env python
"""Render 00 CME intro animation (slide 2) for 2011-10-05 (presentation only).

No brightness images are saved by the run, so this script rebuilds the north-up
brightness images (DN/s) of one day from the FITS files listed in the RD manifest,
using the run's own preprocessing functions (cme_pipeline.north_up_preprocessing)
and the saved target WCS. Before drawing, every consecutive pair is verified: the
rebuilt validity mask must equal the saved one and the rebuilt difference must match
the saved RD, otherwise the script stops.

Display: brightness divided by the per-pixel median of the day's images, so the
static corona cancels and moving material stands out. Gray map, invalid = black.
Run with PYTHONPATH=$HOME/stereo_cor2_scalability.
"""
import hashlib
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from PIL import Image

from cme_pipeline import north_up_preprocessing as nup

HOME = Path.home()
BASE = HOME / "stereo_cor2_scalability/runs/cpe_e09_2011_full_001/stage_runs"
PRE = BASE / "01_02_preprocessing_detection/01_preprocessing/data/acquisition/preprocessed"
OUT = HOME / "stereo_cor2_presentation"
NAME = "00_cme_intro_20111005"

DATE = "2011-10-05"
SHAPE = (256, 256)
RATIO_RANGE = (0.97, 1.06)  # ~1st-99.5th percentile of the day (was 0.90-1.30)
DURATION_MS = 400
RD_ATOL = 1e-2  # DN/s; RD values are O(100-1000)
CONTACT_N = 8


def main():
    meta_path = PRE / "preprocessing_metadata.json"
    method = "legacy_no_msb"
    if meta_path.exists():
        meta_in = json.loads(meta_path.read_text())
        method = meta_in.get("calibration_method", method)
        assert tuple(meta_in.get("shape", SHAPE)) == SHAPE
    assert method == "legacy_no_msb", f"calibration_method={method}: this script supports legacy_no_msb only"
    hdr_txt = (PRE / "target_wcs_header.txt").read_text()
    target = WCS(fits.Header.fromstring(hdr_txt, sep="\n")).celestial

    man = pd.read_csv(PRE / "01_rd_manifest.csv")
    t = pd.to_datetime(man["end_time"], format="ISO8601")
    idx = np.flatnonzero(t.dt.strftime("%Y-%m-%d") == DATE)
    assert len(idx) > 1 and np.all(np.diff(idx) == 1), len(idx)
    rd = np.load(PRE / "north_up_RD_DNs_per_second.npy", mmap_mode="r")
    val = np.load(PRE / "north_up_pair_valid_masks.npy", mmap_mode="r")

    mask_data, mask_path, mask_sha = nup.load_cor2_mask(None)
    native_mask = nup.downsample_static_mask(mask_data, shape=SHAPE, threshold=.95)
    native_occ = nup.historical_central_occulter(native_mask)

    def north_up(src):
        image, hdr = nup.calibrate_no_msb(Path(src))
        sw = WCS(hdr).celestial
        img, _ = nup.reproject_historical(image, sw, target, order="bilinear")
        v, vf = nup.reproject_historical(native_mask.astype(float), sw, target, order="nearest-neighbor")
        o, of = nup.reproject_historical(native_occ.astype(float), sw, target, order="nearest-neighbor")
        occ = (np.nan_to_num(o) >= .5) & (of > 0)
        ok = (np.nan_to_num(v) >= .5) & (vf > 0) & np.isfinite(img) & ~occ
        return np.nan_to_num(img, nan=0.).astype(np.float32), ok, occ

    files = [man.iloc[idx[0]]["start_file"]] + [man.iloc[i]["end_file"] for i in idx]
    times = [man.iloc[idx[0]]["start_time"]] + [man.iloc[i]["end_time"] for i in idx]
    cache = {f: north_up(f) for f in dict.fromkeys(files)}

    checks = []
    for i in idx:
        b, vb, ob = cache[man.iloc[i]["start_file"]]
        a, va, oa = cache[man.iloc[i]["end_file"]]
        v = vb & va & ~(ob | oa)
        assert np.array_equal(v, np.asarray(val[i])), (int(i), int((v != np.asarray(val[i])).sum()))
        diff = float(np.max(np.abs((a - b)[v] - np.asarray(rd[i])[v])))
        assert diff <= RD_ATOL, (int(i), diff)
        checks.append(dict(array_index=int(i), max_abs_rd_diff=diff))

    imgs = np.stack([np.where(cache[f][1], cache[f][0], np.nan) for f in files])
    with np.errstate(all="ignore"):
        bg = np.nanmedian(imgs, axis=0)
        ratio = imgs / bg
    cmap = plt.get_cmap("gray").copy(); cmap.set_bad("black")

    frames = []
    for k in range(len(files)):
        fig = plt.figure(figsize=(5.2, 5.6), dpi=100, facecolor="white")
        ax = fig.add_axes([0.02, 0.02, 0.96, 0.88])
        ax.imshow(ratio[k], cmap=cmap, vmin=RATIO_RANGE[0], vmax=RATIO_RANGE[1], origin="lower",
                  extent=(0, 256, 0, 256), interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        ts = pd.Timestamp(times[k]).strftime("%Y-%m-%d %H:%M UTC")
        fig.text(0.5, 0.965, f"STEREO-A COR2   {ts}", ha="center", va="top", fontsize=12)
        buf = io.BytesIO(); fig.savefig(buf, format="png", facecolor="white"); plt.close(fig)
        frames.append(Image.open(buf).convert("RGB"))

    (OUT / "animations").mkdir(parents=True, exist_ok=True)
    (OUT / "manifests").mkdir(parents=True, exist_ok=True)
    gif = OUT / "animations" / f"{NAME}.gif"
    pal = [f.quantize(colors=256, method=Image.MEDIANCUT) for f in frames]
    pal[0].save(gif, save_all=True, append_images=pal[1:], duration=DURATION_MS, loop=0, optimize=False)

    contact = [int(round(x)) for x in np.linspace(0, len(frames) - 1, CONTACT_N)]
    w, h = frames[0].size
    sheet = Image.new("RGB", (w * 4, h * 2), "white")
    for k, j in enumerate(contact):
        sheet.paste(frames[j], ((k % 4) * w, (k // 4) * h))
    png = OUT / "animations" / f"{NAME}_contact.png"
    sheet.resize((w * 2, h), Image.LANCZOS).save(png)

    meta = dict(name=NAME, date=DATE, baseline=str(BASE), calibration_method=method,
                mask=str(mask_path), mask_sha256=mask_sha, files=files, times=times,
                display="brightness / per-pixel median of the day's images, gray, invalid black",
                ratio_range=list(RATIO_RANGE), duration_ms=DURATION_MS, full_frame=True,
                rd_verification=dict(atol=RD_ATOL, pairs=checks,
                                     max_abs_diff=max(c["max_abs_rd_diff"] for c in checks)),
                gif_sha256=hashlib.sha256(gif.read_bytes()).hexdigest(),
                gif_size=list(frames[0].size), frame_count=len(frames),
                contact_sheet=png.name, contact_indices=contact)
    (OUT / "manifests" / f"{NAME}.json").write_text(json.dumps(meta, indent=2))
    print("verified pairs:", len(checks), "max |RD diff| =", meta["rd_verification"]["max_abs_diff"])
    print("ratio percentiles 1/50/99:", np.nanpercentile(ratio, [1, 50, 99]).round(3))
    print("Saved", gif, gif.stat().st_size, "bytes", frames[0].size, len(frames), "frames")
    print("Saved", png)
    print("=== COMPLETE ===")


if __name__ == "__main__":
    main()
