#!/usr/bin/env python
"""Preview faint-CME candidates for slide 5 at the paper's fixed +-600 DN/s.

Candidates are the SEEDS-only windows of the paper's reference_only shortlist
(Figures/e12_qualitative_v2/reference_only_shortlist.csv, draft/full-period-capstone),
read from the annual E12 runs (~/stereo_cor2_e12/runs/e12_<year>_identity_002).
Each row: 5 images evenly spaced through the window. Read-only.
Writes ~/stereo_cor2_presentation/scan05/contact_faint_e12.png
"""
import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

HOME = Path.home()
RUNS = HOME / "stereo_cor2_e12/runs"
REL = "stage_runs/01_02_preprocessing_detection/01_preprocessing/data/acquisition/preprocessed"
OUT = HOME / "stereo_cor2_presentation/scan05"
CANDIDATES = [  # start, end (UTC) from reference_only_shortlist.csv
    ("2009-12-17 02:24", "2009-12-17 08:24"),
    ("2012-01-29 04:24", "2012-01-29 11:24"),
    ("2016-01-14 18:24", "2016-01-15 12:54"),
    ("2017-02-28 16:54", "2017-03-01 01:54"),
    ("2018-10-23 23:54", "2018-10-24 08:54"),
    ("2020-03-20 11:24", "2020-03-20 18:24"),
    ("2024-02-27 03:53", "2024-02-27 09:53"),
    ("2025-06-07 06:23", "2025-06-07 13:23"),
]
NPER = 5
VLIM = 600.0


def thumb(img, title):
    c = plt.get_cmap("coolwarm").copy(); c.set_bad("black")
    fig = plt.figure(figsize=(2.4, 2.65), dpi=100)
    ax = fig.add_axes([0, 0, 1, 0.9]); ax.set_axis_off()
    ax.imshow(img, cmap=c, vmin=-VLIM, vmax=VLIM, origin="lower", interpolation="nearest")
    fig.text(0.5, 0.97, title, ha="center", va="top", fontsize=8)
    buf = io.BytesIO(); fig.savefig(buf, format="png"); plt.close(fig)
    return Image.open(buf).convert("RGB")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for start, end in CANDIDATES:
        t0, t1 = pd.Timestamp(start), pd.Timestamp(end)
        run = RUNS / f"e12_{t0.year}_identity_002" / REL
        if not (run / "01_rd_manifest.csv").exists():
            print("missing run for", start); continue
        man = pd.read_csv(run / "01_rd_manifest.csv")
        t = pd.to_datetime(man["end_time"], format="ISO8601", utc=True).dt.tz_localize(None).dt.floor("min")
        sel = np.flatnonzero(((t >= t0) & (t <= t1)).values)
        if len(sel) == 0:
            print("no images in window", start); continue
        pick = sel[np.linspace(0, len(sel) - 1, NPER).round().astype(int)]
        rd = np.load(run / "north_up_RD_DNs_per_second.npy", mmap_mode="r")
        val = np.load(run / "north_up_pair_valid_masks.npy", mmap_mode="r")
        rows.append([thumb(np.where(np.asarray(val[i]), np.asarray(rd[i], float), np.nan),
                           f"{t.iloc[i]:%Y-%m-%d %H:%M}") for i in pick])
        print(start, "->", end, len(sel), "images")
    w, h = rows[0][0].size
    s = Image.new("RGB", (w * NPER, h * len(rows)), "white")
    for r, row in enumerate(rows):
        for k, im in enumerate(row):
            s.paste(im, (k * w, r * h))
    s.save(OUT / "contact_faint_e12.png")
    print("Saved", OUT / "contact_faint_e12.png")
    print("=== COMPLETE ===")


if __name__ == "__main__":
    main()
