#!/usr/bin/env python
"""Render 03 Patch Detection animation for 2011-10-05 (presentation only).

Reads saved stage outputs only (no replay, no pipeline re-run):
  RD           : 01_preprocessing/.../north_up_RD_DNs_per_second.npy
  Validity     : 01_preprocessing/.../north_up_pair_valid_masks.npy
  Detected P4  : 02_detection/data/raw/patch_state_p04.npy
  QC P4        : 02_detection/data/qc/patch_state_p04.npy
  Tracking in  : 03_tracking/data/arrays/tracking_input_activation_p04.npy
  QC decision  : 02_detection/data/qc/normalized_qc_decisions.csv

Panels: (a) RD, (b) detected P4 patches (red),
        (c) tracking input (red) and patches removed as small groups (gray).
QC-rejected frames keep (b) and show no boxes in (c), labeled REJECTED BY QC (any qc_status other than VALID).
"""
import hashlib
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from PIL import Image

HOME = Path.home()
BASE = HOME / "stereo_cor2_scalability/runs/cpe_e09_2011_full_001/stage_runs"
PRE = BASE / "01_02_preprocessing_detection/01_preprocessing/data/acquisition/preprocessed"
DET = BASE / "01_02_preprocessing_detection/02_detection/data"
TRK = BASE / "03_05_tracking_association_gates/03_tracking/data"
OUT = HOME / "stereo_cor2_presentation"
NAME = "03_patch_detection_20111005"

DATE = "2011-10-05"
CHECK_INDEX, CHECK_PAIR, CHECK_TIME = 10987, 10988, "2011-10-05 04:54"
VMIN_RD, VMAX_RD = -600.0, 600.0
DURATION_MS = 500
RED, GRAY = "#d62728", "#8c8c8c"
BOX_LW = 0.58
PATCH = 4  # 64x64 grid -> 4x4-pixel blocks of the 256x256 RD
CONTACT_IDX = [0, 7, 13, 20, 27, 34, 40, 47]


def get_rd_cmap():
    # identical to cme_pipeline.stages.segmentation.visualization.get_rd_cmap (c3d09be)
    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad("black")
    return cmap


def boxes(mask, color):
    rr, cc = np.nonzero(mask)
    rects = [Rectangle((c * PATCH, r * PATCH), PATCH, PATCH) for r, c in zip(rr, cc)]
    return PatchCollection(rects, facecolor="none", edgecolor=color, linewidth=BOX_LW)


def main():
    man = pd.read_csv(PRE / "01_rd_manifest.csv")
    t = pd.to_datetime(man["end_time"], format="ISO8601")
    idx = np.flatnonzero(t.dt.strftime("%Y-%m-%d") == DATE)
    assert len(idx) == 48, len(idx)
    assert np.all(np.diff(idx) == 1)
    assert man["pair_index"].is_unique
    row = man.iloc[CHECK_INDEX]
    assert int(row["pair_index"]) == CHECK_PAIR and str(row["end_time"]).replace("T", " ").startswith(CHECK_TIME), row

    qcd = pd.read_csv(DET / "qc/normalized_qc_decisions.csv").set_index("pair_index")
    rd = np.load(PRE / "north_up_RD_DNs_per_second.npy", mmap_mode="r")
    val = np.load(PRE / "north_up_pair_valid_masks.npy", mmap_mode="r")
    raw = np.load(DET / "raw/patch_state_p04.npy", mmap_mode="r")
    qc = np.load(DET / "qc/patch_state_p04.npy", mmap_mode="r")
    tin = np.load(TRK / "arrays/tracking_input_activation_p04.npy", mmap_mode="r")
    n = len(man)
    for k, a in dict(rd=rd, val=val, raw=raw, qc=qc, tin=tin).items():
        assert a.shape[0] == n, (k, a.shape)
    assert len(qcd) == n

    cmap = get_rd_cmap()
    frames, log = [], []
    for j, i in enumerate(idx):
        pair = int(man.iloc[i]["pair_index"])
        status = str(qcd.loc[pair, "qc_status"])
        rejected = status != "VALID"  # e.g. SPATIAL_QC, GLOBAL_QC
        img = np.where(np.asarray(val[i]), np.asarray(rd[i], dtype=float), np.nan)
        det = np.asarray(raw[i]).astype(bool)
        keep = np.asarray(tin[i]).astype(bool)
        removed = np.asarray(qc[i]).astype(bool) & ~keep
        if rejected:
            keep, removed = np.zeros_like(keep), np.zeros_like(removed)
        log.append(dict(array_index=int(i), pair_index=pair, end_time=str(man.iloc[i]["end_time"]),
                        qc_status=status, n_detected=int(det.sum()),
                        n_tracking_input=int(keep.sum()), n_removed=int(removed.sum())))

        fig, axs = plt.subplots(1, 3, figsize=(12, 4.4), dpi=100, facecolor="white")
        for ax, lab in zip(axs, "abc"):
            ax.imshow(img, cmap=cmap, vmin=VMIN_RD, vmax=VMAX_RD, origin="lower",
                      extent=(0, 256, 0, 256), interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"({lab})", loc="left", fontsize=12)
        axs[1].add_collection(boxes(det, RED))
        if not rejected:
            axs[2].add_collection(boxes(removed, GRAY))
            axs[2].add_collection(boxes(keep, RED))
        else:
            axs[2].text(128, 128, "REJECTED BY QC", color="white", ha="center", va="center",
                        fontsize=15, weight="bold")
        ts = pd.Timestamp(man.iloc[i]["end_time"]).strftime("%Y-%m-%d %H:%M UTC")
        fig.suptitle(ts, fontsize=12)
        fig.tight_layout()
        buf = io.BytesIO(); fig.savefig(buf, format="png", facecolor="white"); plt.close(fig)
        frames.append(Image.open(buf).convert("RGB"))

    (OUT / "animations").mkdir(parents=True, exist_ok=True)
    (OUT / "manifests").mkdir(parents=True, exist_ok=True)
    gif = OUT / "animations" / f"{NAME}.gif"
    pal = [f.quantize(colors=256, method=Image.MEDIANCUT) for f in frames]
    pal[0].save(gif, save_all=True, append_images=pal[1:], duration=DURATION_MS, loop=0, optimize=False)

    w, h = frames[0].size
    sheet = Image.new("RGB", (w * 4, h * 2), "white")
    for k, j in enumerate(CONTACT_IDX):
        sheet.paste(frames[j], ((k % 4) * w, (k // 4) * h))
    sheet = sheet.resize((w * 4 // 2, h * 2 // 2), Image.LANCZOS)
    png = OUT / "animations" / f"{NAME}_contact.png"
    sheet.save(png)

    meta = dict(name=NAME, date=DATE, baseline=str(BASE), array_indices=[int(i) for i in idx],
                rd_limits=[VMIN_RD, VMAX_RD], rd_colormap="coolwarm (bad=black), pipeline c3d09be",
                full_frame=True, duration_ms=DURATION_MS, box_linewidth=BOX_LW,
                colors=dict(detected=RED, tracking_input=RED, removed_small_group=GRAY),
                panels={"a": "RD", "b": "detected P4 (raw/patch_state_p04)",
                        "c": "tracking input (red) + qc & ~tracking_input (gray)"},
                qc_rejected_display="(b) detected boxes kept, (c) no boxes + REJECTED BY QC",
                gif_sha256=hashlib.sha256(gif.read_bytes()).hexdigest(),
                gif_size=list(frames[0].size), frame_count=len(frames),
                contact_sheet=png.name, contact_indices=CONTACT_IDX, frames=log)
    (OUT / "manifests" / f"{NAME}.json").write_text(json.dumps(meta, indent=2))
    for r in log:
        print(r["array_index"], r["end_time"][11:16], r["qc_status"], r["n_detected"], r["n_tracking_input"], r["n_removed"])
    print("Saved", gif, gif.stat().st_size, "bytes", frames[0].size)
    print("Saved", png)
    print("=== COMPLETE ===")


if __name__ == "__main__":
    main()
