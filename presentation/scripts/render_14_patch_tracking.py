#!/usr/bin/env python
"""Render slide 14: detected patches -> remove small groups -> linked over time.

Three panels on the RD (coolwarm +-600 DN/s, invalid black), 2011-10-05:
  1. QC-passed P4 patches (red)                 02_detection/data/qc/patch_state_p04.npy
  2. tracking input (red) and patches removed as small groups (gray)
                                                03_tracking/.../tracking_input_activation_p04.npy
  3. tracked patches colored by track, each track labeled T1, T2, ... in order of
     first appearance on the day (labels are the only text in the GIF)
                                                03_tracking/.../track_ownership_masks.npy
Checks before drawing (the script stops otherwise):
  tracking input is a subset of the QC P4 map; every removed 8-connected group has
  fewer than MIN_GROUP patches and every kept group has at least MIN_GROUP
  (rule in thesis Ch. 4); tracked patches are a subset of the tracking input.

Outputs (in ~/stereo_cor2_presentation):
  animations/14_patch_tracking_20111005.gif
  figures/14_patch_tracking_20111005_static.png   (04:54, pair 10988)
  animations/14_patch_tracking_20111005_contact.png
  manifests/14_patch_tracking_20111005.json
"""
import hashlib
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.collections import PatchCollection
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import label

HOME = Path.home()
BASE = HOME / "stereo_cor2_scalability/runs/cpe_e09_2011_full_001/stage_runs"
PRE = BASE / "01_02_preprocessing_detection/01_preprocessing/data/acquisition/preprocessed"
DET = BASE / "01_02_preprocessing_detection/02_detection/data"
TRK = BASE / "03_05_tracking_association_gates/03_tracking/data/arrays"
OUT = HOME / "stereo_cor2_presentation"
NAME = "14_patch_tracking_20111005"
DATE = "2011-10-05"
STATIC_INDEX, STATIC_PAIR = 10987, 10988
MIN_GROUP = 8
VLIM = 600.0
PANEL, GAP, DPI = 420, 70, 100
RED, GRAY = "#d62728", "#7f7f7f"
PALETTE = ["#e08a00", "#22a33a", "#b81662", "#1f5fd1", "#8c4bd6", "#00a3a3",
           "#c9a000", "#e0457b", "#5a7d00", "#7a4a1e"]
LW = 0.7
DURATION_MS = 500
CONTACT_N = 8
EIGHT = np.ones((3, 3), int)


def boxes(mask, color, lw=LW):
    rr, cc = np.nonzero(mask)
    return PatchCollection([Rectangle((c * 4, r * 4), 4, 4) for r, c in zip(rr, cc)],
                           facecolor="none", edgecolor=color, linewidth=lw)


def main():
    man = pd.read_csv(PRE / "01_rd_manifest.csv")
    t = pd.to_datetime(man["end_time"], format="ISO8601")
    idx = np.flatnonzero(t.dt.strftime("%Y-%m-%d") == DATE)
    assert int(man.iloc[STATIC_INDEX]["pair_index"]) == STATIC_PAIR and STATIC_INDEX in idx
    rd = np.load(PRE / "north_up_RD_DNs_per_second.npy", mmap_mode="r")
    val = np.load(PRE / "north_up_pair_valid_masks.npy", mmap_mode="r")
    qc = np.load(DET / "qc/patch_state_p04.npy", mmap_mode="r")
    tin = np.load(TRK / "tracking_input_activation_p04.npy", mmap_mode="r")
    own = np.load(TRK / "track_ownership_masks.npy", mmap_mode="r")
    for a in (qc, tin, own):
        assert a.shape == (len(man), 64, 64), a.shape

    # checks and per-day track numbering
    order, log = [], []
    for i in idx:
        q = np.asarray(qc[i]) == 1
        k = np.asarray(tin[i]) > 0
        o = np.asarray(own[i])
        assert not (k & ~q).any(), ("tracking input outside QC map", int(i))
        removed = q & ~k
        lab, n = label(q, structure=EIGHT)
        for c in range(1, n + 1):
            comp = lab == c
            size = int(comp.sum())
            if size < MIN_GROUP:
                assert not (comp & k).any(), ("small group kept", int(i), size)
            else:
                assert not (comp & removed).any(), ("large group removed", int(i), size)
        assert not ((o > 0) & ~k).any(), ("tracked patch outside input", int(i))
        for tid in np.unique(o[o > 0]):
            if int(tid) not in order:
                order.append(int(tid))
        log.append(dict(array_index=int(i), end_time=str(man.iloc[i]["end_time"]),
                        n_qc=int(q.sum()), n_input=int(k.sum()), n_removed=int(removed.sum()),
                        n_tracked=int((o > 0).sum()),
                        tracks=sorted(int(x) for x in np.unique(o[o > 0]))))
    short = {tid: n + 1 for n, tid in enumerate(order)}
    color = {tid: PALETTE[(short[tid] - 1) % len(PALETTE)] for tid in order}

    cmap = plt.get_cmap("coolwarm").copy(); cmap.set_bad("black")
    W = 3 * PANEL + 2 * GAP
    frames, static_k = [], None
    for i in idx:
        if i == STATIC_INDEX:
            static_k = len(frames)
        v = np.asarray(val[i], bool)
        img = np.where(v, np.asarray(rd[i], float), np.nan)
        q = np.asarray(qc[i]) == 1; k = np.asarray(tin[i]) > 0; o = np.asarray(own[i])
        fig = plt.figure(figsize=(W / DPI, PANEL / DPI), dpi=DPI, facecolor="white")
        axs = [fig.add_axes([j * (PANEL + GAP) / W, 0, PANEL / W, 1]) for j in range(3)]
        for ax in axs:
            ax.imshow(img, cmap=cmap, vmin=-VLIM, vmax=VLIM, origin="lower",
                      extent=(0, 256, 0, 256), interpolation="nearest")
            ax.set_xlim(0, 256); ax.set_ylim(0, 256); ax.axis("off")
        axs[0].add_collection(boxes(q, RED))
        axs[1].add_collection(boxes(k, RED))
        axs[1].add_collection(boxes(q & ~k, GRAY, 1.0))
        untracked = k & (o == 0)
        if untracked.any():
            axs[2].add_collection(boxes(untracked, GRAY, 1.0))
        for tid in np.unique(o[o > 0]):
            m = o == tid
            axs[2].add_collection(boxes(m, color[int(tid)], 1.0))
            rr, cc = np.nonzero(m)
            # label at the track's outermost patch, nudged outward from the Sun
            yc, xc = rr * 4 + 2 - 128, cc * 4 + 2 - 128
            j = int(np.argmax(yc ** 2 + xc ** 2))
            r = float(np.hypot(yc[j], xc[j])) or 1.0
            x = 128 + xc[j] * (r + 14) / r; y = 128 + yc[j] * (r + 14) / r
            x = min(max(x, 12), 244); y = min(max(y, 10), 246)
            axs[2].text(x, y, f"T{short[int(tid)]}", color=color[int(tid)], fontsize=15,
                        fontweight="bold", ha="center", va="center",
                        path_effects=[patheffects.withStroke(linewidth=3, foreground="white")])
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
    for n, j in enumerate(contact):
        sheet.paste(frames[j], (0, n * h))
    png = OUT / "animations" / f"{NAME}_contact.png"
    sheet.resize((w // 2, h * CONTACT_N // 2), Image.LANCZOS).save(png)

    meta = dict(name=NAME, date=DATE, baseline=str(BASE), min_group=MIN_GROUP, rd_limits=[-VLIM, VLIM],
                track_labels={f"T{short[t]}": dict(track_id=t, color=color[t]) for t in order},
                checks="input subset of QC; removed groups < 8 and kept groups >= 8 (8-connected); "
                       "tracked subset of input",
                static=dict(index=static_k, array_index=STATIC_INDEX, pair_index=STATIC_PAIR),
                gif_sha256=hashlib.sha256(gif.read_bytes()).hexdigest(), gif_size=[w, h],
                frame_count=len(frames), duration_ms=DURATION_MS, contact_indices=contact, frames=log)
    (OUT / "manifests" / f"{NAME}.json").write_text(json.dumps(meta, indent=2))
    for x in log:
        print(x["end_time"][11:16], f"qc={x['n_qc']:4d} input={x['n_input']:4d} removed={x['n_removed']:3d} "
              f"tracked={x['n_tracked']:4d}", " ".join(f"T{short[t]}" for t in x["tracks"]))
    print("tracks:", {f"T{short[t]}": t for t in order})
    print("Saved", gif, gif.stat().st_size, "bytes", (w, h), len(frames), "frames")
    print("Saved", static, png)
    print("=== COMPLETE ===")


if __name__ == "__main__":
    main()
