#!/usr/bin/env python
"""Slide 27, second check of the 2011-03-14 miss.  Read-only; nothing in the run changes.

E12 run without recovery (e12_2011_identity_002), images 2011-03-13 04:00 .. 2011-03-14 16:00.
1. Normalization.  The detector standardizes each smoothed image with its own mean and SD
   (detection_replay.smooth_and_z = live_detection._smooth_and_z). For each image of the
   missed run it prints the saved frame_z_std, the SD and a robust SD (1.4826 x MAD) of the
   smoothed image, and where the highest P16 patch lies (PA, R_sun, smoothed value).
2. What-if (not the pipeline): the same P16 scores with median / 1.4826 MAD standardization,
   and a 24 h threshold pooled the same way from those robust scores. First the script checks
   that its pooling reproduces the saved T24_p16 from the standard scores (else it stops).
   Pooling: accepted P16 scores of all images with t in [t0 - 24 h, t0).
3. Pre-tracking filter for 05:24 and 05:54 (the only images with in-sector P4 patches):
   8-connected groups of active P4 patches and their sizes (groups < 8 are removed).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import label
from cme_pipeline.utils.geometry import compute_wcs_rasters

sys.path.insert(0, str(Path(__file__).resolve().parent))
import detection_replay as dr

HOME = Path.home()
FULL = HOME / "cor2_evaluation/e12/full_catalog_002"
RUN = HOME / "stereo_cor2_e12/runs/e12_2011_identity_002"
DET = RUN / "stage_runs/01_02_preprocessing_detection/02_detection/data"
OUT = HOME / "stereo_cor2_presentation"
W0, W1 = pd.Timestamp("2011-03-13 04:00", tz="UTC"), pd.Timestamp("2011-03-14 16:00", tz="UTC")
M0, M1 = pd.Timestamp("2011-03-14 05:00", tz="UTC"), pd.Timestamp("2011-03-14 15:00", tz="UTC")
K, C = 3.0, 1.4826


def times(s):
    return pd.to_datetime(s, utc=True, format="mixed")


def thr(x):
    m = float(np.median(x)); return m + K * C * float(np.median(np.abs(x - m)))


def robust_z(rd, valid):
    _, sm = dr.smooth_and_z(rd, valid)
    v = sm[np.isfinite(sm)]
    med = float(np.median(v)); mad = C * float(np.median(np.abs(v - med)))
    z = (sm - med) / mad
    return z, sm, float(v.std()), mad


def main():
    sci = Path(json.loads((DET / "qc/detection_metadata.json").read_text())["input_dir"])
    raw = pd.read_csv(sci / "01_rd_manifest.csv"); raw["stamp"] = times(raw.end_time)
    rd = np.load(sci / "north_up_RD_DNs_per_second.npy", mmap_mode="r")
    val = np.load(sci / "north_up_pair_valid_masks.npy", mmap_mode="r")
    p4 = np.load(DET / "raw/patch_state_p04.npy", mmap_mode="r")
    fds = pd.read_csv(DET / "raw/frame_detection_summary.csv")
    geo = pd.read_csv(RUN / "stage_runs/08_catalog/08_catalog/data/tables/observation_geometry.csv")
    wcs = WCS(fits.Header.fromstring((sci / "target_wcs_header.txt").read_text(), sep="\n"))
    sx, sy = map(float, wcs.world_to_pixel_values(0., 0.))
    ras = compute_wcs_rasters(wcs=wcs, center_xy=(sx, sy), patch_size=4)
    pa, rp = np.asarray(ras["pa_raster"], float), np.asarray(ras["radius_raster"], float)
    anchors = pd.read_csv(FULL / "global_anchors_001/eligible_rd_manifest.csv")
    anchors = anchors[anchors.run_year.eq(2011)].set_index("f_idx")
    refs = pd.read_csv(FULL / "global_alignment_001/reference_anchor_geometry.csv")
    seeds = refs[refs.catalog.eq("SEEDS") & np.isfinite(refs.cpa) & np.isfinite(refs.width)]
    c16 = np.ix_(np.arange(8, 256, 16), np.arange(8, 256, 16))

    idx = np.flatnonzero((raw.stamp >= W0 - pd.Timedelta(hours=24)) & (raw.stamp < W1))
    std_sc, rob_sc, info = {}, {}, {}
    for i in idx:
        f = fds.iloc[i]
        t24 = {16: float(f.T24_p16), 8: float(f.T24_p08), 4: float(f.T24_p04)}
        r = dr.replay(rd[i], val[i], t24, score_mode=str(f.score_mode))
        if r is None:
            continue
        dr.verify(r, f, p4[i])
        std_sc[i] = r["scores"][16][r["accepted"][16]]
        z, sm, sd, mad = robust_z(rd[i], np.asarray(val[i], bool))
        s16, a16 = dr.scores(z, np.asarray(val[i], bool), 16, str(f.score_mode))
        rob_sc[i] = s16[a16]
        info[i] = dict(r=r, s16=s16, a16=a16, sm=sm, sd=sd, mad=mad)

    t = raw.stamp
    rows, rules_used = [], set()
    for i in [k for k in idx if W0 <= t.iloc[k] < W1 and k in info]:
        f = fds.iloc[i]; t0 = t.iloc[i]
        best = None
        for lo_open in (False, True):
            for valid_only in (False, True):
                pool = [k for k in std_sc
                        if (t.iloc[k] > t0 - pd.Timedelta(hours=24) if lo_open else t.iloc[k] >= t0 - pd.Timedelta(hours=24))
                        and t.iloc[k] < t0 and (fds.status.iloc[k] == "VALID" or not valid_only)]
                if pool and abs(thr(np.concatenate([std_sc[k] for k in pool])) - float(f.T24_p16)) < 1e-6:
                    best = pool; rules_used.add((lo_open, valid_only)); break
            if best is not None:
                break
        assert best is not None, ("no pooling rule reproduces saved T24_p16", str(t0))
        t24_rob = thr(np.concatenate([rob_sc[k] for k in best]))
        I = info[i]; rsun = float(geo.rsun_px.iloc[i])
        gid = int(anchors.pair_index[i]) if i in anchors.index else -1
        s = seeds[seeds.pair_index.eq(gid)]
        insec = np.zeros(pa.shape, bool)
        for e in s.itertuples():
            top = e.height if np.isfinite(e.height) else 15.
            insec |= (np.abs((pa - e.cpa + 180) % 360 - 180) <= e.width / 2) & (rp / rsun >= 2.7) & (rp / rsun <= min(top, 15.))
        sec16 = insec[c16]
        sc = np.where(I["r"]["accepted"][16], I["r"]["scores"][16], -np.inf)
        bi = np.unravel_index(np.argmax(sc), sc.shape)
        by, bx = bi[0] * 16 + 8, bi[1] * 16 + 8
        rob = np.where(I["a16"] & sec16, I["s16"], np.nan)
        rows.append(dict(stamp=t0.strftime("%m-%d %H:%M"), seeds=len(s) > 0,
                         z_std_saved=float(f.frame_z_std), sd=I["sd"], robust_sd=I["mad"], ratio=I["sd"] / I["mad"],
                         top_p16=float(sc[bi]), top_pa=float(pa[by, bx]), top_r=float(rp[by, bx] / rsun),
                         top_val=float(np.nanmax(I["sm"][by - 8:by + 8, bx - 8:bx + 8])),
                         T24=float(f.T24_p16), T24_robust=t24_rob,
                         sec_max_robust=float(np.nanmax(rob)) if np.isfinite(rob).any() else np.nan,
                         sec_n_above_robust=int(np.nansum(rob > t24_rob))))
    d = pd.DataFrame(rows)
    print("pooling rules that reproduced the saved T24_p16 (start_open, valid_only):", sorted(rules_used))
    with pd.option_context("display.width", 260, "display.max_rows", 200, "display.float_format", "{:.3f}".format):
        print(d.to_string(index=False))
    m = d.seeds & (d.stamp >= M0.strftime("%m-%d %H:%M")) & (d.stamp < M1.strftime("%m-%d %H:%M"))
    print("missed run: SD/robust SD median", round(float(d.ratio[m].median()), 2),
          "| images with robust in-sector P16 above robust T24:", int((d.sec_n_above_robust[m] > 0).sum()), "of", int(m.sum()))
    print("rest of window: SD/robust SD median", round(float(d.ratio[~m].median()), 2))

    for stamp in ("2011-03-14 05:24", "2011-03-14 05:54"):
        i = int(np.argmin(np.abs((t - pd.Timestamp(stamp, tz="UTC")).dt.total_seconds())))
        act = np.asarray(p4[i]).astype(int) == 1
        lab, n = label(act, structure=np.ones((3, 3)))
        sizes = sorted([int((lab == k).sum()) for k in range(1, n + 1)], reverse=True)
        print(stamp, "active P4:", int(act.sum()), "8-connected groups:", sizes, "-> kept (>= 8):", [s for s in sizes if s >= 8])
    d.to_csv(OUT / "manifests/27_missed_diagnosis_b.csv", index=False)
    print("=== COMPLETE ===")


if __name__ == "__main__":
    main()
