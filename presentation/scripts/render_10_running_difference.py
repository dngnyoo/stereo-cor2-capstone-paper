#!/usr/bin/env python
"""Render slide 10: current - previous = running difference (gray) -> coolwarm.

Four panels in one strip, no text (labels and signs go in slide text boxes):
  1. current north-up brightness (DN/s, gray)
  2. previous north-up brightness (DN/s, gray)
  3. saved running difference, gray, fixed +-600 DN/s
  4. saved running difference, coolwarm, fixed +-600 DN/s
Invalid pixels are black in every panel.

Brightness is rebuilt from FITS with the run's own preprocessing functions and the
saved target WCS (as in render_00_cme_intro.py). Every pair of the day is checked
before drawing: rebuilt validity must equal the saved mask and the rebuilt
difference must match the saved RD, otherwise the script stops. The difference
panels show the saved RD array itself.

Outputs (in ~/stereo_cor2_presentation):
  animations/10_running_difference_20111005.gif   all pairs of the day
  figures/10_running_difference_20111005_static.png   one frame (largest P99 |RD|)
  animations/10_running_difference_20111005_contact.png
  manifests/10_running_difference_20111005.json
Run with PYTHONPATH=$HOME/stereo_cor2_scalability in cor2-research.
"""
import hashlib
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
NAME = "10_running_difference_20111005"

DATE = "2011-10-05"
SHAPE = (256, 256)
RD_LIM = 600.0          # DN/s, same fixed range as the other RD figures
BRIGHT_PCT = (2, 98)    # shared gray stretch for brightness over the whole day
UPSCALE = 2             # nearest-neighbour, 256 -> 512 px per panel
GAP = 84                # px between panels (signs go there on the slide)
DURATION_MS = 400
RD_ATOL = 1e-2
CONTACT_N = 8


def colorize(arr, valid, cmap, lo, hi):
    x = np.clip((arr - lo) / (hi - lo), 0, 1)
    rgb = (cmap(x)[..., :3] * 255).astype(np.uint8)
    rgb[~valid] = 0
    rgb = rgb[::-1]  # origin="lower"
    return np.repeat(np.repeat(rgb, UPSCALE, 0), UPSCALE, 1)


def main():
    meta_path = PRE / "preprocessing_metadata.json"
    method = "legacy_no_msb"
    if meta_path.exists():
        meta_in = json.loads(meta_path.read_text())
        method = meta_in.get("calibration_method", method)
        assert tuple(meta_in.get("shape", SHAPE)) == SHAPE
    assert method == "legacy_no_msb", method
    target = WCS(fits.Header.fromstring((PRE / "target_wcs_header.txt").read_text(), sep="\n")).celestial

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

    files = list(dict.fromkeys([man.iloc[i]["start_file"] for i in idx] + [man.iloc[i]["end_file"] for i in idx]))
    cache = {f: north_up(f) for f in files}

    checks = []
    for i in idx:
        b, vb, ob = cache[man.iloc[i]["start_file"]]
        a, va, oa = cache[man.iloc[i]["end_file"]]
        v = vb & va & ~(ob | oa)
        assert np.array_equal(v, np.asarray(val[i])), (int(i), int((v != np.asarray(val[i])).sum()))
        diff = float(np.max(np.abs((a - b)[v] - np.asarray(rd[i])[v])))
        assert diff <= RD_ATOL, (int(i), diff)
        checks.append(dict(array_index=int(i), max_abs_rd_diff=diff))

    allb = np.concatenate([cache[f][0][cache[f][1]] for f in files])
    blo, bhi = (float(x) for x in np.percentile(allb, BRIGHT_PCT))
    gray = plt.get_cmap("gray")
    cw = plt.get_cmap("coolwarm")

    frames, p99 = [], []
    for i in idx:
        a, va, _ = cache[man.iloc[i]["end_file"]]
        b, vb, _ = cache[man.iloc[i]["start_file"]]
        r = np.asarray(rd[i]); v = np.asarray(val[i], bool)
        panels = [colorize(a, va, gray, blo, bhi), colorize(b, vb, gray, blo, bhi),
                  colorize(r, v, gray, -RD_LIM, RD_LIM), colorize(r, v, cw, -RD_LIM, RD_LIM)]
        h = panels[0].shape[0]
        strip = np.full((h, 4 * h + 3 * GAP, 3), 255, np.uint8)
        for k, p in enumerate(panels):
            strip[:, k * (h + GAP):k * (h + GAP) + h] = p
        frames.append(Image.fromarray(strip))
        p99.append(float(np.percentile(np.abs(r[v]), 99)) if v.any() else 0.0)

    for sub in ("animations", "figures", "manifests"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    gif = OUT / "animations" / f"{NAME}.gif"
    pal = [f.quantize(colors=256, method=Image.MEDIANCUT) for f in frames]
    pal[0].save(gif, save_all=True, append_images=pal[1:], duration=DURATION_MS, loop=0, optimize=False)

    k_static = int(np.argmax(p99))
    static = OUT / "figures" / f"{NAME}_static.png"
    frames[k_static].save(static)

    contact = [int(round(x)) for x in np.linspace(0, len(frames) - 1, CONTACT_N)]
    w, h = frames[0].size
    sheet = Image.new("RGB", (w, h * CONTACT_N), "white")
    for k, j in enumerate(contact):
        sheet.paste(frames[j], (0, k * h))
    png = OUT / "animations" / f"{NAME}_contact.png"
    sheet.resize((w // 3, h * CONTACT_N // 3), Image.LANCZOS).save(png)

    times = [str(man.iloc[i]["end_time"]) for i in idx]
    meta = dict(name=NAME, date=DATE, baseline=str(BASE), calibration_method=method,
                mask=str(mask_path), mask_sha256=mask_sha,
                panels=["current brightness DN/s gray", "previous brightness DN/s gray",
                        "saved RD gray +-600", "saved RD coolwarm +-600"],
                brightness_range=[blo, bhi], brightness_percentiles=list(BRIGHT_PCT),
                rd_limit=RD_LIM, upscale=UPSCALE, gap_px=GAP, duration_ms=DURATION_MS,
                pair_end_times=times, array_indices=[int(i) for i in idx],
                static_frame=dict(index=k_static, end_time=times[k_static],
                                  array_index=int(idx[k_static]), p99_abs_rd=p99[k_static]),
                rd_verification=dict(atol=RD_ATOL, pairs=checks,
                                     max_abs_diff=max(c["max_abs_rd_diff"] for c in checks)),
                gif_sha256=hashlib.sha256(gif.read_bytes()).hexdigest(),
                gif_size=[w, h], frame_count=len(frames), contact_indices=contact)
    (OUT / "manifests" / f"{NAME}.json").write_text(json.dumps(meta, indent=2))
    print("verified pairs:", len(checks), "max |RD diff| =", meta["rd_verification"]["max_abs_diff"])
    print("brightness range:", round(blo, 1), round(bhi, 1))
    print("static frame:", times[k_static], "P99|RD| =", round(p99[k_static], 1))
    print("Saved", gif, gif.stat().st_size, "bytes", (w, h), len(frames), "frames")
    print("Saved", static, png)
    print("=== COMPLETE ===")


if __name__ == "__main__":
    main()
