#!/usr/bin/env python
"""Why was the 2011-03-14 structure (slide 27) missed?  Read-only diagnosis.

E12 run without recovery (e12_2011_identity_002). For every image 2011-03-12 00:00 to
2011-03-15 00:00 UTC it prints
  status (detection QC), T24_p16, T24_p04, effective P4 threshold, active_fraction_pre,
  SEEDS sector at that image (if any),
  replayed P16 scores inside the SEEDS sector: max score and number of patches > T24_p16,
  saved final P4 patches: total active, active inside the SEEDS sector, and the smallest
  radius (px) of an active P4 patch inside the sector (birth gate is <= 30 px),
  whether our union mask is empty.
The replay (detection_replay.py) must reproduce the saved active_fraction_pre and, for
VALID images, the saved P4 state, or the script stops.
It also prints where each T24_p16 of the missed run falls among all 2011 images
(percentile) and draws T24_p16 and the max in-sector P16 score over time
(figures/slide27/27_missed_threshold.png; no text but axis labels).

Sector membership of a patch: its centre pixel's PA within CPA +- width/2 and radius
between 2.7 R_sun and the SEEDS height (15 R_sun if missing).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from cme_pipeline.core.run_layout import verify_stage
from cme_pipeline.utils.geometry import compute_wcs_rasters

sys.path.insert(0, str(Path(__file__).resolve().parent))
import detection_replay as dr

HOME = Path.home()
FULL = HOME / "cor2_evaluation/e12/full_catalog_002"
RUN = HOME / "stereo_cor2_e12/runs/e12_2011_identity_002"
DET = RUN / "stage_runs/01_02_preprocessing_detection/02_detection/data"
OUT = HOME / "stereo_cor2_presentation"
T0, T1 = pd.Timestamp("2011-03-12", tz="UTC"), pd.Timestamp("2011-03-15", tz="UTC")
MISSED = (pd.Timestamp("2011-03-14 00:00", tz="UTC"), pd.Timestamp("2011-03-15 00:00", tz="UTC"))


def times(s):
    return pd.to_datetime(s, utc=True, format="mixed")


def main():
    sci = Path(json.loads((DET / "qc/detection_metadata.json").read_text())["input_dir"])
    raw = pd.read_csv(sci / "01_rd_manifest.csv")
    raw["stamp"] = times(raw.end_time)
    rd = np.load(sci / "north_up_RD_DNs_per_second.npy", mmap_mode="r")
    val = np.load(sci / "north_up_pair_valid_masks.npy", mmap_mode="r")
    p4 = np.load(DET / "raw/patch_state_p04.npy", mmap_mode="r")
    fds = pd.read_csv(DET / "raw/frame_detection_summary.csv")
    print("frame_detection_summary columns:", list(fds.columns))
    assert np.array_equal(fds.pair_index.to_numpy(), raw.pair_index.to_numpy())
    seg = RUN / "stage_runs/07_segmentation"
    masks = np.load(seg / verify_stage(seg, "segmentation")["outputs"]["pixel_masks"]["path"], mmap_mode="r")
    geo = pd.read_csv(RUN / "stage_runs/08_catalog/08_catalog/data/tables/observation_geometry.csv")
    wcs = WCS(fits.Header.fromstring((sci / "target_wcs_header.txt").read_text(), sep="\n"))
    sx, sy = map(float, wcs.world_to_pixel_values(0., 0.))
    ras = compute_wcs_rasters(wcs=wcs, center_xy=(sx, sy), patch_size=4)
    pa = np.asarray(ras["pa_raster"], float)
    rp = np.asarray(ras["radius_raster"], float)

    anchors = pd.read_csv(FULL / "global_anchors_001/eligible_rd_manifest.csv")
    anchors = anchors[anchors.run_year.eq(2011)].set_index("f_idx")
    refs = pd.read_csv(FULL / "global_alignment_001/reference_anchor_geometry.csv")
    seeds = refs[refs.catalog.eq("SEEDS") & np.isfinite(refs.cpa) & np.isfinite(refs.width)]

    def centres(size):
        c = np.arange(size // 2, 256, size)
        return np.ix_(c, c)

    rows = []
    for i in np.flatnonzero((raw.stamp >= T0) & (raw.stamp < T1)):
        f = fds.iloc[i]
        rec = dict(i=int(i), stamp=raw.stamp.iloc[i], status=f.status, T24_p16=float(f.T24_p16),
                   T24_p04=float(f.T24_p04), eff_p04=float(f.effective_threshold_p04),
                   afrac=float(f.active_fraction_pre), mask_empty=not np.asarray(masks[i]).any())
        gid = int(anchors.pair_index.get(i, -1)) if i in anchors.index else -1
        rec["qc_eligible"] = gid >= 0
        s = seeds[seeds.pair_index.eq(gid)] if gid >= 0 else seeds.iloc[:0]
        rec["seeds"] = ";".join(f"{r.cpa:.0f}/{r.width:.0f}/{r.height:.1f}" for r in s.itertuples())
        rsun = float(geo.rsun_px.iloc[i])
        insec = np.zeros(pa.shape, bool)
        for r in s.itertuples():
            top = r.height if np.isfinite(r.height) else 15.
            insec |= (np.abs((pa - r.cpa + 180) % 360 - 180) <= r.width / 2) & (rp / rsun >= 2.7) & (rp / rsun <= min(top, 15.))
        t24 = {16: rec["T24_p16"], 8: float(f.T24_p08), 4: rec["T24_p04"]}
        rp_ = dr.replay(rd[i], val[i], t24, score_mode=str(f.score_mode))
        if rp_ is not None:
            dr.verify(rp_, f, p4[i])
            c16 = insec[centres(16)]
            sc = np.where(rp_["accepted"][16] & c16, rp_["scores"][16], np.nan)
            rec["max_p16_in_sector"] = float(np.nanmax(sc)) if np.isfinite(sc).any() else np.nan
            rec["n_p16_above_in_sector"] = int(np.nansum(sc > rec["T24_p16"]))
            rec["max_p16_all"] = float(np.nanmax(np.where(rp_["accepted"][16], rp_["scores"][16], np.nan)))
        st = np.asarray(p4[i]).astype(int)
        c4 = insec[centres(4)]
        act = st == 1
        rec["p4_active"] = int(act.sum())
        rec["p4_active_in_sector"] = int((act & c4).sum())
        rr = rp[centres(4)]
        rec["p4_min_r_px_in_sector"] = float(rr[act & c4].min()) if (act & c4).any() else np.nan
        rows.append(rec)

    d = pd.DataFrame(rows)
    with pd.option_context("display.width", 260, "display.max_rows", 200, "display.max_columns", 30,
                           "display.float_format", "{:.3f}".format):
        print(d.drop(columns=["i"]).to_string(index=False))

    # year context of T24_p16
    allt = fds.T24_p16.astype(float)
    m = (d.stamp >= MISSED[0]) & (d.stamp < MISSED[1]) & d.seeds.ne("") & d.mask_empty
    pct = [float((allt < v).mean() * 100) for v in d.T24_p16[m]]
    print(f"2011 T24_p16: median {allt.median():.3f}, p90 {allt.quantile(.9):.3f}, p99 {allt.quantile(.99):.3f}")
    print("missed images: T24_p16 percentile in 2011:", [round(p, 1) for p in pct])

    fig, ax = plt.subplots(figsize=(12, 4), dpi=150)
    h = (d.stamp - T0).dt.total_seconds() / 3600
    ax.axvspan(*(((x - T0).total_seconds() / 3600) for x in (d.stamp[m].min(), d.stamp[m].max())),
               color="#facc15", alpha=0.3, lw=0)
    ax.plot(h, d.T24_p16, color="#d62728", lw=2.5)
    if "max_p16_in_sector" in d:
        ax.scatter(h, d.max_p16_in_sector, s=30, color="#3b82f6", zorder=3)
    ax.scatter(h, d.max_p16_all, s=12, color="#999999", zorder=2)
    ax.set_xlim(0, 72); ax.set_xticks(range(0, 73, 12))
    ax.set_xticklabels(["03-12", "12:00", "03-13", "12:00", "03-14", "12:00", "03-15"])
    ax.set_ylabel("P16 score"); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    p = OUT / "figures/slide27/27_missed_threshold.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, facecolor="white"); plt.close(fig)
    d.to_csv(OUT / "manifests/27_missed_diagnosis.csv", index=False)
    print("Saved", p, "and manifests/27_missed_diagnosis.csv")
    print("=== COMPLETE ===")


if __name__ == "__main__":
    main()
