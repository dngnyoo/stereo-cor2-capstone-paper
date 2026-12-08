#!/usr/bin/env python
"""Render 02 Frame Quality Control animation for 2011-11-21 (presentation only).

Reads saved stage outputs only (no replay, no pipeline re-run):
  RD           : 01_preprocessing/.../north_up_RD_DNs_per_second.npy
  Validity     : 01_preprocessing/.../north_up_pair_valid_masks.npy
  Saved P4     : 02_detection/data/raw/patch_state_p04.npy (final P4; -1 when not VALID)
  Thresholds   : 02_detection/data/raw/frame_detection_summary.csv
                 (T24_p16/p08/p04, effective_threshold_p04, active_fraction_pre, status)
  QC decision  : 02_detection/data/qc/normalized_qc_decisions.csv
                 (qc_status, normalized_variance = Q)
  Activation   : 02_detection/data/p16_spatial_diagnostics/p16_spatial_metrics.csv
                 (active_fraction_pre_p04)

Panels: (a) RD, (b) preliminary P4 patches (red), i.e. the map the 70% check uses.
The detector does not save this map (and saves -1 for rejected images), so it is
replayed with detection_replay.py from the saved RD and thresholds. Every image is
verified first: the replay must reproduce the saved active_fraction_pre and, for VALID
images, the saved final P4 state exactly, or the script stops.
Header: ACCEPTED (green) or REJECTED with the failed check (red), the active
fraction (reject if >= 70%) and Q (reject if < 1.5). Q is shown as "not evaluated"
for GLOBAL_ACTIVATION frames, because the global check comes first.
Only images that exist for the day are shown; gaps are not filled.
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

import detection_replay as dr

HOME = Path.home()
BASE = HOME / "stereo_cor2_scalability/runs/cpe_e09_2011_full_001/stage_runs"
PRE = BASE / "01_02_preprocessing_detection/01_preprocessing/data/acquisition/preprocessed"
DET = BASE / "01_02_preprocessing_detection/02_detection/data"
OUT = HOME / "stereo_cor2_presentation"
NAME = "02_quality_control_20111121"

DATE = "2011-11-21"
EXPECTED = {"VALID": 21, "GLOBAL_ACTIVATION": 9, "SPATIAL_QC": 5}  # from the 2011 QC summary
GLOBAL_LIMIT, Q_LIMIT = 0.70, 1.5
VMIN_RD, VMAX_RD = -600.0, 600.0
DURATION_MS = 600
RED, GREEN = "#d62728", "#2ca02c"
BOX_LW = 0.58
PATCH = 4
LABEL = {"VALID": "ACCEPTED", "GLOBAL_ACTIVATION": "REJECTED: activity covers the image",
         "SPATIAL_QC": "REJECTED: activity spread evenly"}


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
    assert man["pair_index"].is_unique
    t = pd.to_datetime(man["end_time"], format="ISO8601")
    idx = np.flatnonzero(t.dt.strftime("%Y-%m-%d") == DATE)
    assert len(idx) > 0 and t.iloc[idx].is_monotonic_increasing

    qcd = pd.read_csv(DET / "qc/normalized_qc_decisions.csv").set_index("pair_index")
    p16 = pd.read_csv(DET / "p16_spatial_diagnostics/p16_spatial_metrics.csv",
                      usecols=["pair_index", "end_time", "active_fraction_pre_p04"]).set_index("pair_index")
    rd = np.load(PRE / "north_up_RD_DNs_per_second.npy", mmap_mode="r")
    val = np.load(PRE / "north_up_pair_valid_masks.npy", mmap_mode="r")
    raw = np.load(DET / "raw/patch_state_p04.npy", mmap_mode="r")
    fds = pd.read_csv(DET / "raw/frame_detection_summary.csv").set_index("pair_index")
    assert len(fds) == len(man)
    n = len(man)
    for k, a in dict(rd=rd, val=val, raw=raw).items():
        assert a.shape[0] == n, (k, a.shape)
    assert len(qcd) == n and len(p16) == n

    counts = qcd.loc[man.iloc[idx]["pair_index"], "qc_status"].value_counts().to_dict()
    assert counts == EXPECTED, counts

    cmap = get_rd_cmap()
    frames, log = [], []
    for i in idx:
        pair = int(man.iloc[i]["pair_index"])
        et = str(man.iloc[i]["end_time"])
        for src in (qcd, p16):
            assert pd.Timestamp(src.loc[pair, "end_time"]) == pd.Timestamp(et), (pair, src.loc[pair, "end_time"], et)
        status = str(qcd.loc[pair, "qc_status"])
        q = float(qcd.loc[pair, "normalized_variance"])
        act = float(p16.loc[pair, "active_fraction_pre_p04"])
        img = np.where(np.asarray(val[i]), np.asarray(rd[i], dtype=float), np.nan)
        row = fds.loc[pair]
        assert pd.Timestamp(row["end_time"]) == pd.Timestamp(et)
        t24 = {16: float(row["T24_p16"]), 8: float(row["T24_p08"]), 4: float(row["T24_p04"])}
        r = dr.replay(rd[i], val[i], t24, score_mode=str(row["score_mode"]))
        dr.verify(r, row, raw[i])
        assert abs(r["active_fraction_pre"] - act) < 1e-9, (pair, r["active_fraction_pre"], act)
        det = r["p04"]
        log.append(dict(array_index=int(i), pair_index=pair, end_time=et, qc_status=status,
                        active_fraction=act, Q=q, n_preliminary=int(det.sum())))

        fig, axs = plt.subplots(1, 2, figsize=(8.8, 5.0), dpi=100, facecolor="white")
        for ax, lab in zip(axs, "ab"):
            ax.imshow(img, cmap=cmap, vmin=VMIN_RD, vmax=VMAX_RD, origin="lower",
                      extent=(0, 256, 0, 256), interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"({lab})", loc="left", fontsize=12)
        axs[1].add_collection(boxes(det, RED))

        ts = pd.Timestamp(et).strftime("%Y-%m-%d %H:%M UTC")
        color = GREEN if status == "VALID" else RED
        qtxt = ("Q not evaluated (global check first)" if status == "GLOBAL_ACTIVATION"
                else f"Q = {q:.2f}   (reject if < {Q_LIMIT})")
        fig.text(0.5, 0.965, ts, ha="center", va="top", fontsize=12)
        fig.text(0.5, 0.915, LABEL.get(status, status), ha="center", va="top", fontsize=14,
                 weight="bold", color=color)
        fig.text(0.5, 0.04, f"Active P4 patches: {act:.0%}   (reject if ≥ {GLOBAL_LIMIT:.0%})"
                 f"      {qtxt}", ha="center", va="bottom", fontsize=11)
        fig.subplots_adjust(left=0.02, right=0.98, top=0.82, bottom=0.1, wspace=0.04)
        buf = io.BytesIO(); fig.savefig(buf, format="png", facecolor="white"); plt.close(fig)
        frames.append(Image.open(buf).convert("RGB"))

    (OUT / "animations").mkdir(parents=True, exist_ok=True)
    (OUT / "manifests").mkdir(parents=True, exist_ok=True)
    gif = OUT / "animations" / f"{NAME}.gif"
    pal = [f.quantize(colors=256, method=Image.MEDIANCUT) for f in frames]
    pal[0].save(gif, save_all=True, append_images=pal[1:], duration=DURATION_MS, loop=0, optimize=False)

    # contact sheet: first VALID, then rejections in time order, padded with VALID frames
    st = [r["qc_status"] for r in log]
    pick = [st.index("VALID")]
    pick += [k for k, s in enumerate(st) if s == "SPATIAL_QC"][:3]
    pick += [k for k, s in enumerate(st) if s == "GLOBAL_ACTIVATION"][:3]
    pick += [k for k, s in enumerate(st) if s == "VALID" and k not in pick][::-1]
    contact = sorted(dict.fromkeys(pick[:8]))
    w, h = frames[0].size
    sheet = Image.new("RGB", (w * 4, h * 2), "white")
    for k, j in enumerate(contact):
        sheet.paste(frames[j], ((k % 4) * w, (k // 4) * h))
    sheet = sheet.resize((w * 2, h), Image.LANCZOS)
    png = OUT / "animations" / f"{NAME}_contact.png"
    sheet.save(png)

    meta = dict(name=NAME, date=DATE, baseline=str(BASE), array_indices=[int(i) for i in idx],
                status_counts=counts, global_limit=GLOBAL_LIMIT, q_limit=Q_LIMIT,
                rd_limits=[VMIN_RD, VMAX_RD], rd_colormap="coolwarm (bad=black), pipeline c3d09be",
                full_frame=True, duration_ms=DURATION_MS, box_linewidth=BOX_LW,
                panels={"a": "RD", "b": "preliminary P4 (replayed, verified against saved outputs), red boxes"},
                header="qc_status label; active_fraction_pre_p04; Q = normalized_variance "
                       "(not evaluated for GLOBAL_ACTIVATION)",
                gif_sha256=hashlib.sha256(gif.read_bytes()).hexdigest(),
                gif_size=list(frames[0].size), frame_count=len(frames),
                contact_sheet=png.name, contact_indices=contact, frames=log)
    (OUT / "manifests" / f"{NAME}.json").write_text(json.dumps(meta, indent=2))
    for r in log:
        print(r["end_time"][11:16], f"{r['qc_status']:18s} act={r['active_fraction']:.3f} Q={r['Q']:.3f} n={r['n_preliminary']}")
    print("Saved", gif, gif.stat().st_size, "bytes", frames[0].size, len(frames), "frames")
    print("Saved", png)
    print("=== COMPLETE ===")


if __name__ == "__main__":
    main()
