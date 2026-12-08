#!/usr/bin/env python
"""Find slide 5 candidates in saved RD arrays (read-only, no replay).

1. Noise: for every RD image of every run found, a robust noise level
   sigma = 1.4826 * MAD(RD) over valid pixels (every 2nd pixel), and the share of valid
   pixels with |RD| > 600 DN/s. Days are ranked by their median sigma.
2. Faint CME: SEEDS-only windows from the paper's reference_only shortlist
   (2012-01-29, 2017-02-28), shown at the paper's fixed +-600 DN/s.

Writes ~/stereo_cor2_presentation/scan05/{noise_frames.csv, noise_days.csv, contact_noise.png,
contact_faint.png}. Nothing in the runs is changed.
"""
import glob
import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

HOME = Path.home()
REL = "stage_runs/01_02_preprocessing_detection/01_preprocessing/data/acquisition/preprocessed"
OUT = HOME / "stereo_cor2_presentation/scan05"
FAINT = [("2012-01-29 04:24", 8), ("2017-02-28 16:54", 8)]  # start, n frames (every 1h shown)
VLIM = 600.0


def cmap():
    c = plt.get_cmap("coolwarm").copy(); c.set_bad("black"); return c


def thumb(img, title):
    fig = plt.figure(figsize=(2.6, 2.85), dpi=100)
    ax = fig.add_axes([0, 0, 1, 0.9]); ax.set_axis_off()
    ax.imshow(img, cmap=cmap(), vmin=-VLIM, vmax=VLIM, origin="lower", interpolation="nearest")
    fig.text(0.5, 0.97, title, ha="center", va="top", fontsize=8)
    buf = io.BytesIO(); fig.savefig(buf, format="png"); plt.close(fig)
    return Image.open(buf).convert("RGB")


def sheet(thumbs, cols, path):
    w, h = thumbs[0].size
    rows = (len(thumbs) + cols - 1) // cols
    s = Image.new("RGB", (w * cols, h * rows), "white")
    for k, t in enumerate(thumbs):
        s.paste(t, ((k % cols) * w, (k // cols) * h))
    s.save(path)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pres = sorted(glob.glob(str(HOME / "stereo_cor2_scalability/runs/*" / REL)))
    print("runs found:"); [print("  ", Path(p).parents[5].name) for p in pres]
    runs = {}
    for p in pres:
        p = Path(p)
        if not (p / "north_up_RD_DNs_per_second.npy").exists():
            continue
        man = pd.read_csv(p / "01_rd_manifest.csv")
        man["t"] = pd.to_datetime(man["end_time"], format="ISO8601", utc=True).dt.tz_localize(None)
        runs[p.parents[5].name] = (p, man)

    rows = []
    for name, (p, man) in runs.items():
        rd = np.load(p / "north_up_RD_DNs_per_second.npy", mmap_mode="r")
        val = np.load(p / "north_up_pair_valid_masks.npy", mmap_mode="r")
        for i in range(len(man)):
            r = np.asarray(rd[i, ::2, ::2]); v = np.asarray(val[i, ::2, ::2])
            x = r[v]
            if x.size < 100:
                continue
            med = np.median(x)
            rows.append((name, i, man.at[i, "t"], 1.4826 * np.median(np.abs(x - med)),
                         float(np.mean(np.abs(x) > VLIM))))
        print("scanned", name, len(man))
    df = pd.DataFrame(rows, columns=["run", "array_index", "time", "sigma", "frac_over_600"])
    df.to_csv(OUT / "noise_frames.csv", index=False)
    df["day"] = df["time"].dt.strftime("%Y-%m-%d")
    days = (df.groupby(["run", "day"]).agg(n=("sigma", "size"), sigma_med=("sigma", "median"),
                                           over600_med=("frac_over_600", "median"))
              .reset_index().query("n >= 20").sort_values("sigma_med", ascending=False))
    days.to_csv(OUT / "noise_days.csv", index=False)
    print("\nall-frame sigma percentiles 50/90/99:", np.percentile(df["sigma"], [50, 90, 99]).round(1))
    print("\nnoisiest days:\n", days.head(15).to_string(index=False))

    thumbs = []
    for _, d in days.head(8).iterrows():
        p, man = runs[d["run"]]
        sub = df[(df.run == d["run"]) & (df.day == d["day"])].sort_values("sigma")
        i = int(sub.iloc[len(sub) // 2]["array_index"])
        rd = np.load(p / "north_up_RD_DNs_per_second.npy", mmap_mode="r")
        val = np.load(p / "north_up_pair_valid_masks.npy", mmap_mode="r")
        img = np.where(np.asarray(val[i]), np.asarray(rd[i], float), np.nan)
        thumbs.append(thumb(img, f"{man.at[i, 't']:%Y-%m-%d %H:%M}  sigma={d['sigma_med']:.0f}"))
    if thumbs:
        sheet(thumbs, 4, OUT / "contact_noise.png")

    thumbs = []
    for start, n in FAINT:
        t0 = pd.Timestamp(start)
        for name, (p, man) in runs.items():
            tm = man["t"].dt.floor("min")
            want = [t0 + pd.Timedelta(hours=k) for k in range(n)]
            idx = [np.flatnonzero(tm.values == np.datetime64(w)) for w in want]
            if not any(len(x) for x in idx):
                continue
            rd = np.load(p / "north_up_RD_DNs_per_second.npy", mmap_mode="r")
            val = np.load(p / "north_up_pair_valid_masks.npy", mmap_mode="r")
            for w, x in zip(want, idx):
                if len(x):
                    i = int(x[0])
                    thumbs.append(thumb(np.where(np.asarray(val[i]), np.asarray(rd[i], float), np.nan),
                                        f"{w:%Y-%m-%d %H:%M} ({name})"))
            break
        else:
            print("faint window not in any run:", start)
    if thumbs:
        sheet(thumbs, 8, OUT / "contact_faint.png")
    print("Saved in", OUT)
    print("=== COMPLETE ===")


if __name__ == "__main__":
    main()
