#!/usr/bin/env python
"""Slide 5: three observation challenges, from saved 2011 RD images (no replay).

(a) faint CME   : 2020-03-20 12:24-18:24 UTC (SEEDS-only window of the paper's
                  reference_only shortlist; annual run e12_2020_identity_002)
(b) multiple CMEs: 13 consecutive images centered on 2010-12-12 07:54 UTC (several CMEs in one frame; run cpe_e08_e04_full_001)
(c) noise       : 2011-06-05 17:24-23:24 UTC (particle hits; noisiest day of 2011 by robust sigma, scan_05_candidates.py)

Each window is 13 consecutive 30-min RD images; the panels play in step by frame number.
Images only: labels and times go on the slide. RD shown as in the paper: coolwarm,
fixed -600..+600 DN/s, invalid black, full 256x256 frame.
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
from PIL import Image

HOME = Path.home()
BASE = HOME / "stereo_cor2_scalability/runs/cpe_e09_2011_full_001/stage_runs"
BASE_2010 = HOME / "stereo_cor2_scalability/runs/cpe_e08_e04_full_001/stage_runs"
E12_2020 = HOME / "stereo_cor2_e12/runs/e12_2020_identity_002/stage_runs"
PRE_REL = "01_02_preprocessing_detection/01_preprocessing/data/acquisition/preprocessed"
QC_REL = "01_02_preprocessing_detection/02_detection/data/qc/normalized_qc_decisions.csv"
OUT = HOME / "stereo_cor2_presentation"
NAME = "05_challenges"
WINDOWS = [("faint", "2020-03-20 12:24", E12_2020), ("multiple", "2010-12-12 07:54", BASE_2010),
           ("noise", "2011-06-05 17:24", BASE)]
N = 13
CENTERED = {"multiple"}  # window = N consecutive images centered on the given time
STEP = pd.Timedelta(minutes=30)
VMIN_RD, VMAX_RD = -600.0, 600.0
PANEL_PX, GAP = 400, 12
DURATION_MS = 500


def get_rd_cmap():
    # identical to cme_pipeline.stages.segmentation.visualization.get_rd_cmap (c3d09be)
    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad("black")
    return cmap


def panel(img, cmap):
    fig = plt.figure(figsize=(PANEL_PX / 100, PANEL_PX / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off()
    ax.imshow(img, cmap=cmap, vmin=VMIN_RD, vmax=VMAX_RD, origin="lower",
              extent=(0, 256, 0, 256), interpolation="nearest")
    buf = io.BytesIO(); fig.savefig(buf, format="png"); plt.close(fig)
    return Image.open(buf).convert("RGB")


def main():
    cmap = get_rd_cmap()
    cols, log = [], {}
    for key, start, base in WINDOWS:
        PRE = base / PRE_REL
        man = pd.read_csv(PRE / "01_rd_manifest.csv")
        assert man["pair_index"].is_unique
        t = pd.to_datetime(man["end_time"], format="ISO8601", utc=True).dt.tz_localize(None).dt.floor("min")
        qc_path = base / QC_REL
        qcd = (pd.read_csv(qc_path).set_index("pair_index")["qc_status"] if qc_path.exists()
               else pd.Series("n/a", index=man["pair_index"]))
        rd = np.load(PRE / "north_up_RD_DNs_per_second.npy", mmap_mode="r")
        val = np.load(PRE / "north_up_pair_valid_masks.npy", mmap_mode="r")
        assert rd.shape[0] == val.shape[0] == len(man) == len(qcd)
        if key in CENTERED:
            # N consecutive images of the run centered on the given time (cadence may vary)
            c = int(np.argmin(np.abs((t - pd.Timestamp(start)).dt.total_seconds().values)))
            assert abs((t.iloc[c] - pd.Timestamp(start)).total_seconds()) <= 120, (key, str(t.iloc[c]))
            # keep the window free of data gaps (> 45 min): slide it while it still holds the center image
            gap = np.diff(t.values).astype("timedelta64[m]").astype(int) > 45
            best = None
            for s0 in range(c - N + 1, c + 1):
                if s0 >= 0 and s0 + N <= len(man) and not gap[s0:s0 + N - 1].any():
                    if best is None or abs(s0 + N // 2 - c) < abs(best + N // 2 - c):
                        best = s0
            assert best is not None, (key, "no gap-free window around", str(t.iloc[c]))
            idx = list(range(best, best + N))
            print(key, "window", str(t.iloc[idx[0]]), "->", str(t.iloc[idx[-1]]))
        else:
            want = [pd.Timestamp(start) + k * STEP for k in range(N)]
            idx = []
            for w in want:
                hit = np.flatnonzero(t.values == np.datetime64(w))
                assert len(hit) == 1, (key, w, len(hit))
                idx.append(int(hit[0]))
        frames = [panel(np.where(np.asarray(val[i]), np.asarray(rd[i], dtype=float), np.nan), cmap) for i in idx]
        cols.append(frames)
        log[key] = [dict(run=str(base.parent.name), array_index=i, pair_index=int(man.iloc[i]["pair_index"]),
                         end_time=str(man.iloc[i]["end_time"]),
                         qc_status=str(qcd.loc[int(man.iloc[i]["pair_index"])])) for i in idx]

    W = 3 * PANEL_PX + 2 * GAP
    out = []
    for k in range(N):
        c = Image.new("RGB", (W, PANEL_PX), "white")
        for j in range(3):
            c.paste(cols[j][k], (j * (PANEL_PX + GAP), 0))
        out.append(c)
    (OUT / "animations").mkdir(parents=True, exist_ok=True)
    (OUT / "manifests").mkdir(parents=True, exist_ok=True)
    gif = OUT / "animations" / f"{NAME}.gif"
    pal = [f.quantize(colors=256, method=Image.MEDIANCUT) for f in out]
    pal[0].save(gif, save_all=True, append_images=pal[1:], duration=DURATION_MS, loop=0, optimize=False)
    sheet = Image.new("RGB", (W, PANEL_PX * 3), "white")
    for r, k in enumerate([0, N // 2, N - 1]):
        sheet.paste(out[k], (0, r * PANEL_PX))
    png = OUT / "animations" / f"{NAME}_contact.png"
    sheet.resize((W // 2, PANEL_PX * 3 // 2), Image.LANCZOS).save(png)
    meta = dict(name=NAME, windows={k: dict(start=s, run=str(b)) for k, s, b in WINDOWS}, frames_per_window=N,
                rd_limits=[VMIN_RD, VMAX_RD], rd_colormap="coolwarm (bad=black), pipeline c3d09be",
                full_frame=True, duration_ms=DURATION_MS, panels=log,
                gif_sha256=hashlib.sha256(gif.read_bytes()).hexdigest(),
                gif_size=list(out[0].size), frame_count=N, contact_sheet=png.name,
                contact_rows=[0, N // 2, N - 1])
    (OUT / "manifests" / f"{NAME}.json").write_text(json.dumps(meta, indent=2))
    for key, rows in log.items():
        print(key, rows[0]["end_time"][:16], "->", rows[-1]["end_time"][11:16],
              pd.Series([r["qc_status"] for r in rows]).value_counts().to_dict())
    print("Saved", gif, gif.stat().st_size, "bytes", out[0].size, N, "frames")
    print("Saved", png)
    print("=== COMPLETE ===")


if __name__ == "__main__":
    main()
