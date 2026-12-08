#!/usr/bin/env python
"""Render slide 11: hierarchical patch detection, detection stage only (no QC).

Five panels in one strip, no text (labels and arrows go in slide text boxes):
  1. RD (saved), coolwarm +-600 DN/s
  2. Gaussian-smoothed RD (sigma = 1 px), same colors
  3. P16 active patches (16 x 16 px) over the smoothed RD
  4. P8 active patches, only inside active P16
  5. P4 detection output (effective P4 threshold), only inside active P8
Invalid pixels are black.

The detector saves only the final P4 map, so the hierarchy is replayed with
detection_replay.py from the saved RD, validity mask and saved thresholds. Every
image is verified first: the replay must reproduce the saved active_fraction_pre,
and for VALID images the saved final P4 state exactly, or the script stops.
For non-VALID images (rejected later by QC) the saved P4 is -1, so only the
active fraction can be checked; QC itself is not shown here.

Outputs (in ~/stereo_cor2_presentation):
  animations/11_hierarchical_detection_20111005.gif
  figures/11_hierarchical_detection_20111005_static.png   (04:54, pair 10988)
  animations/11_hierarchical_detection_20111005_contact.png
  manifests/11_hierarchical_detection_20111005.json
Run from presentation/scripts or with it on PYTHONPATH (imports detection_replay).
"""
import hashlib
import io
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import detection_replay as dr

HOME = Path.home()
BASE = HOME / "stereo_cor2_scalability/runs/cpe_e09_2011_full_001/stage_runs"
PRE = BASE / "01_02_preprocessing_detection/01_preprocessing/data/acquisition/preprocessed"
DET = BASE / "01_02_preprocessing_detection/02_detection/data"
OUT = HOME / "stereo_cor2_presentation"
NAME = "11_hierarchical_detection_20111005"

DATE = "2011-10-05"
STATIC_INDEX, STATIC_PAIR = 10987, 10988   # 04:54 UTC, used on slides 8 and 10
VLIM = 600.0
PANEL, GAP, DPI = 400, 66, 100   # px
RED = "#d62728"
LW = {16: 1.6, 8: 1.1, 4: 0.6}
DURATION_MS = 400
CONTACT_N = 8


def boxes(mask, size):
    rr, cc = np.nonzero(mask)
    rects = [Rectangle((c * size, r * size), size, size) for r, c in zip(rr, cc)]
    return PatchCollection(rects, facecolor="none", edgecolor=RED, linewidth=LW[size])


def main():
    man = pd.read_csv(PRE / "01_rd_manifest.csv")
    assert man["pair_index"].is_unique
    t = pd.to_datetime(man["end_time"], format="ISO8601")
    idx = np.flatnonzero(t.dt.strftime("%Y-%m-%d") == DATE)
    assert len(idx) > 0 and t.iloc[idx].is_monotonic_increasing
    assert STATIC_INDEX in idx and int(man.iloc[STATIC_INDEX]["pair_index"]) == STATIC_PAIR

    rd = np.load(PRE / "north_up_RD_DNs_per_second.npy", mmap_mode="r")
    val = np.load(PRE / "north_up_pair_valid_masks.npy", mmap_mode="r")
    raw = np.load(DET / "raw/patch_state_p04.npy", mmap_mode="r")
    fds = pd.read_csv(DET / "raw/frame_detection_summary.csv").set_index("pair_index")
    assert len(fds) == len(man) == rd.shape[0] == val.shape[0] == raw.shape[0]

    cmap = plt.get_cmap("coolwarm").copy(); cmap.set_bad("black")
    W = 5 * PANEL + 4 * GAP
    frames, log, static_k = [], [], None
    for i in idx:
        pair = int(man.iloc[i]["pair_index"]); et = str(man.iloc[i]["end_time"])
        row = fds.loc[pair]
        assert pd.Timestamp(row["end_time"]) == pd.Timestamp(et)
        t24 = {16: float(row["T24_p16"]), 8: float(row["T24_p08"]), 4: float(row["T24_p04"])}
        r = dr.replay(rd[i], val[i], t24, score_mode=str(row["score_mode"]))
        dr.verify(r, row, raw[i])
        p4 = dr.final_p04(r, float(row["effective_threshold_p04"]))
        v = np.asarray(val[i], bool)
        img = np.where(v, np.asarray(rd[i], float), np.nan)
        sm = np.where(v, r["smoothed"], np.nan)
        log.append(dict(array_index=int(i), pair_index=pair, end_time=et, status=str(row["status"]),
                        verified_final_p4=str(row["status"]) == "VALID",
                        n_p16=int(r["p16"].sum()), n_p08=int(r["p08"].sum()), n_p04=int(p4.sum())))
        if i == STATIC_INDEX:
            static_k = len(frames)

        fig = plt.figure(figsize=(W / DPI, PANEL / DPI), dpi=DPI, facecolor="white")
        layers = [(img, None), (sm, None), (sm, (r["p16"], 16)), (sm, (r["p08"], 8)), (sm, (p4, 4))]
        for k, (bg, ov) in enumerate(layers):
            ax = fig.add_axes([k * (PANEL + GAP) / W, 0, PANEL / W, 1])
            ax.imshow(bg, cmap=cmap, vmin=-VLIM, vmax=VLIM, origin="lower",
                      extent=(0, 256, 0, 256), interpolation="nearest")
            if ov is not None:
                ax.add_collection(boxes(*ov))
            ax.set_xlim(0, 256); ax.set_ylim(0, 256); ax.axis("off")
        buf = io.BytesIO(); fig.savefig(buf, format="png", facecolor="white"); plt.close(fig)
        frames.append(Image.open(buf).convert("RGB"))

    for sub in ("animations", "figures", "manifests"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    gif = OUT / "animations" / f"{NAME}.gif"
    pal = [f.quantize(colors=256, method=Image.MEDIANCUT) for f in frames]
    pal[0].save(gif, save_all=True, append_images=pal[1:], duration=DURATION_MS, loop=0, optimize=False)
    static = OUT / "figures" / f"{NAME}_static.png"
    frames[static_k].save(static)

    contact = [int(round(x)) for x in np.linspace(0, len(frames) - 1, CONTACT_N)]
    w, h = frames[0].size
    sheet = Image.new("RGB", (w, h * CONTACT_N), "white")
    for k, j in enumerate(contact):
        sheet.paste(frames[j], (0, k * h))
    png = OUT / "animations" / f"{NAME}_contact.png"
    sheet.resize((w // 3, h * CONTACT_N // 3), Image.LANCZOS).save(png)

    meta = dict(name=NAME, date=DATE, baseline=str(BASE), rd_limits=[-VLIM, VLIM],
                panels=["RD", "smoothed RD (gaussian sigma=1)", "P16 over smoothed", "P8 over smoothed",
                        "final P4 (effective threshold) over smoothed"],
                note="replayed with detection_replay.py; verified active_fraction_pre for all, "
                     "final P4 equality for VALID images; QC not shown",
                static=dict(index=static_k, array_index=STATIC_INDEX, pair_index=STATIC_PAIR),
                gif_sha256=hashlib.sha256(gif.read_bytes()).hexdigest(), gif_size=[w, h],
                frame_count=len(frames), duration_ms=DURATION_MS, contact_indices=contact, frames=log)
    (OUT / "manifests" / f"{NAME}.json").write_text(json.dumps(meta, indent=2))
    for x in log:
        print(x["end_time"][11:16], f"{x['status']:18s} P16={x['n_p16']:3d} P8={x['n_p08']:4d} P4={x['n_p04']:4d}")
    print("verified:", len(log), "frames; final P4 equality on", sum(x["verified_final_p4"] for x in log))
    print("Saved", gif, gif.stat().st_size, "bytes", (w, h), len(frames), "frames")
    print("Saved", static, png)
    print("=== COMPLETE ===")


if __name__ == "__main__":
    main()
