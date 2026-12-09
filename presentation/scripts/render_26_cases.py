#!/usr/bin/env python
"""Render slides 26-27 (qualitative cases) from archived E12 products; nothing is rerun.

Cases (thesis Ch. 6, Qualitative Evaluation), all from the runs without recovery:
  26 works   2023:880   matched to CACTus and SEEDS             -> GIF of all its frames
  26 works   2012:2983  no event match, but spatial agreement   -> 3 still panels
  27 fails   2011-03-14 missed: SEEDS geometry, no mask          -> 3 still panels
  27 fails   2022:3800  tracking: nearly stationary feature kept for days -> GIF (sampled),
             zoomed on its envelope, only our mask inside it, no reference sectors,
             date label in the corner (the only text; the point is the number of days)
  --only persistent re-renders just this GIF.
  --only lineage --key YEAR:TRACK draws a GIF of all frames of one lineage (slide 26).

Sources (read only), as in scripts/render_e12_qualitative_cases.py:
  ~/cor2_evaluation/e12/full_catalog_002/global_anchors_001/eligible_rd_manifest.csv
  ~/cor2_evaluation/e12/full_catalog_002/boundary_reconciled/{identity,r1}_evaluation_frames.csv
  ~/cor2_evaluation/e12/full_catalog_002/global_alignment_001/reference_anchor_geometry.csv
  ~/stereo_cor2_e12/runs/e12_{year}_{identity,r1}_002  (RD, valid mask, WCS, rsun_px, pixel masks)

Drawing (no text in the images): RD coolwarm +-600 DN/s (as slides 10-25), outside the
field black; our segmentation union mask: green outline; the case event's sector envelope
(CPA +- width/2, 2.7 R_sun to its front): white dashed; reference sectors: SEEDS blue,
MVCC magenta (to their reported height), CACTus orange dashed (to 15 R_sun).

Checks (the script stops otherwise): stamps of anchors, RD manifest and frames agree;
the 2011-03-14 run of missed observations is >= 15 consecutive QC-eligible images with
SEEDS geometry and empty masks in both configurations (thesis).

Outputs (in ~/stereo_cor2_presentation): figures/slide26/*, figures/slide27/*,
manifests/26_cases.json (the stamps drawn, for the slide labels).
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from astropy.io import fits
from astropy.wcs import WCS
from cme_pipeline.core.run_layout import verify_stage
from cme_pipeline.utils.geometry import compute_wcs_rasters

HOME = Path.home()
FULL = HOME / "cor2_evaluation/e12/full_catalog_002"
RUNS = HOME / "stereo_cor2_e12/runs"
OUT = HOME / "stereo_cor2_presentation"
REFCOL = {"SEEDS": "#3b82f6", "MVCC": "#d946ef", "CACTus": "#e08a00"}
OURS = "#22c55e"
GIF_MAX = 40


def times(s):
    return pd.to_datetime(s, utc=True, format="mixed")


class Year:
    def __init__(self, year):
        base = RUNS / f"e12_{year}_identity_002"
        dm = base / "stage_runs/01_02_preprocessing_detection/02_detection/data/qc/detection_metadata.json"
        sci = Path(json.loads(dm.read_text())["input_dir"])
        self.raw = pd.read_csv(sci / "01_rd_manifest.csv")
        self.raw["stamp"] = times(self.raw.end_time)
        self.rd = np.load(sci / "north_up_RD_DNs_per_second.npy", mmap_mode="r")
        self.valid = np.load(sci / "north_up_pair_valid_masks.npy", mmap_mode="r")
        wcs = WCS(fits.Header.fromstring((sci / "target_wcs_header.txt").read_text(), sep="\n"))
        self.sx, self.sy = map(float, wcs.world_to_pixel_values(0., 0.))
        ras = compute_wcs_rasters(wcs=wcs, center_xy=(self.sx, self.sy), patch_size=4)
        self.pa = np.asarray(ras["pa_raster"], float)
        self.rp = np.asarray(ras["radius_raster"], float)
        self.masks = {}
        for m in ("identity", "r1"):
            seg = RUNS / f"e12_{year}_{m}_002/stage_runs/07_segmentation"
            meta = verify_stage(seg, "segmentation")
            self.masks[m] = np.load(seg / meta["outputs"]["pixel_masks"]["path"], mmap_mode="r")
            assert self.masks[m].shape == self.rd.shape
        g = pd.read_csv(base / "stage_runs/08_catalog/08_catalog/data/tables/observation_geometry.csv")
        assert np.array_equal(g.pair_index, self.raw.pair_index)
        self.rsun = g.rsun_px.to_numpy(float)


def sector(Y, i, cpa, width, top):
    rad = Y.rp / Y.rsun[i]
    return (np.abs((Y.pa - cpa + 180) % 360 - 180) <= width / 2) & (rad >= 2.7) & (rad <= min(top, 15.0))


def panel(ax, Y, i, gid, refs, envelope=None, focus=False, box=None, label=None):
    cmap = plt.get_cmap("coolwarm").copy(); cmap.set_bad("black")
    img = np.where(Y.valid[i], Y.rd[i], np.nan)
    ax.imshow(img, origin="lower", cmap=cmap, vmin=-600, vmax=600)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    for e in ([] if focus else refs[refs.pair_index.eq(gid)].itertuples()):
        if not (np.isfinite(e.cpa) and np.isfinite(e.width)):
            continue
        top = 15.0 if e.catalog == "CACTus" or not np.isfinite(e.height) else e.height
        m = sector(Y, i, e.cpa, e.width, top)
        if m.any():
            ax.contour(m, levels=[.5], colors=[REFCOL.get(e.catalog, "white")], linewidths=2.2,
                       linestyles="dashed" if e.catalog == "CACTus" else "solid", origin="lower")
    if envelope is not None:
        m = sector(Y, i, *envelope)
        if m.any():
            ax.contour(m, levels=[.5], colors=["white"], linewidths=1.8, linestyles="dashed", origin="lower")
    mk = np.asarray(Y.masks["identity"][i], bool)
    if focus and envelope is not None:
        mk = mk & sector(Y, i, envelope[0], envelope[1] + 2, envelope[2] + 0.3)
    if mk.any():
        ax.contour(mk, levels=[.5], colors=[OURS], linewidths=2.0, origin="lower")
    if box is not None:
        x0, x1, y0, y1 = box
        ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
    if label:
        ax.text(0.03, 0.97, label, transform=ax.transAxes, ha="left", va="top", fontsize=20,
                color="white", fontweight="bold", bbox=dict(facecolor="black", alpha=0.55, lw=0, pad=3))


def lineage_rows(frames, anchors, key):
    f = frames[frames.reconciled_lineage_key.eq(key)].sort_values("stamp")
    year = int(key.split(":")[0])
    look = anchors[anchors.run_year.eq(year)].set_index("stamp")
    rows = look.loc[f.stamp]
    assert len(rows) == len(f) and rows.index.is_unique, key
    return year, f.reset_index(drop=True), rows.reset_index()


def still(path, Y, items, refs):
    fig, axs = plt.subplots(1, len(items), figsize=(4.2 * len(items), 4.2), dpi=150)
    for ax, (i, gid, env) in zip(np.atleast_1d(axs), items):
        panel(ax, Y, i, gid, refs, env)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1, wspace=0.03)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white"); plt.close(fig)
    print("Saved", path)


def gif(path, Y, items, refs, ms=450, focus=False, box=None, labels=None):
    frames = []
    for k, (i, gid, env) in enumerate(items):
        fig, ax = plt.subplots(figsize=(4.2, 4.2), dpi=130)
        panel(ax, Y, i, gid, refs, env, focus=focus, box=box, label=labels[k] if labels else None)
        fig.subplots_adjust(0, 0, 1, 1)
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
        plt.close(fig)
    path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=ms, loop=0)
    print("Saved", path, len(frames), "frames")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["all", "persistent", "lineage"], default="all")
    ap.add_argument("--key", help="with --only lineage: draw a GIF of all frames of this lineage, e.g. 2026:2638")
    args = ap.parse_args()
    anchors = pd.read_csv(FULL / "global_anchors_001/eligible_rd_manifest.csv")
    anchors["stamp"] = times(anchors.stamp)
    frames = pd.read_csv(FULL / "boundary_reconciled/identity_evaluation_frames.csv")
    frames["stamp"] = times(frames.timestamp)
    refs = pd.read_csv(FULL / "global_alignment_001/reference_anchor_geometry.csv")
    man = {}
    years = {}

    def Yr(y):
        if y not in years:
            years[y] = Year(y)
        return years[y]

    def items_for(key, idx):
        year, f, rows = lineage_rows(frames, anchors, key)
        Y = Yr(year)
        out = []
        for k in idx:
            i = int(rows.f_idx[k])
            assert Y.raw.stamp.iloc[i] == f.stamp[k], (key, k)
            out.append((i, int(rows.pair_index[k]), (f.cpa_deg[k], f.angular_width_deg[k], f.front_rsun[k])))
        print(key, "frames", len(f), f.stamp.iloc[0], "->", f.stamp.iloc[-1])
        return Y, f, out

    if args.only == "lineage":
        n = int(frames.reconciled_lineage_key.eq(args.key).sum())
        assert n, args.key
        Y, f, it = items_for(args.key, range(n))
        gif(OUT / f"figures/slide26/26_works_{args.key.replace(':', '_')}.gif", Y, it, refs)
        print(f[["stamp", "cpa_deg", "angular_width_deg", "front_rsun"]].to_string(index=False))
        print("=== COMPLETE ===")
        return
    if args.only == "all":
        others(frames, anchors, refs, man, Yr, items_for)

    # 27: 2022:3800 persistent track, GIF sampled to <= GIF_MAX frames, zoomed on the track's
    # envelope; only our mask inside the envelope; date label (days matter here)
    n = int(frames.reconciled_lineage_key.eq("2022:3800").sum())
    idx = sorted(set(np.round(np.linspace(0, n - 1, min(n, GIF_MAX))).astype(int)))
    Y, f, it = items_for("2022:3800", idx)
    env = np.zeros(Y.pa.shape, bool)
    for i, _, e in it:
        env |= sector(Y, i, *e)
    yy, xx = np.nonzero(env)
    cx, cy = (xx.min() + xx.max()) / 2, (yy.min() + yy.max()) / 2
    half = max(xx.max() - xx.min(), yy.max() - yy.min()) / 2 + 12
    box = (cx - half, cx + half, cy - half, cy + half)
    print("2022:3800 zoom box (px):", [round(v, 1) for v in box])
    labels = [f.stamp[k].strftime("%m-%d %H:%M") for k in idx]
    gif(OUT / "figures/slide27/27_fails_persistent_2022_3800.gif", Y, it, refs, ms=350,
        focus=True, box=box, labels=labels)
    man["2022:3800"] = dict(frames=n, drawn=[str(f.stamp[k]) for k in idx], zoom_box_px=[float(v) for v in box])

    mp = OUT / "manifests/26_cases.json"
    if args.only != "all" and mp.exists():
        man = {**json.loads(mp.read_text()), **man}
    (OUT / "manifests").mkdir(parents=True, exist_ok=True)
    mp.write_text(json.dumps(man, indent=1) + "\n")
    print("=== COMPLETE ===")


def others(frames, anchors, refs, man, Yr, items_for):
    # 26: 2023:880 GIF (all frames)
    Y, f, it = items_for("2023:880", range(len(frames[frames.reconciled_lineage_key.eq("2023:880")])))
    gif(OUT / "figures/slide26/26_works_2023_880.gif", Y, it, refs)
    man["2023:880"] = [str(s) for s in f.stamp]

    # 26: 2012:2983 three stills (first, middle, last)
    n = int(frames.reconciled_lineage_key.eq("2012:2983").sum())
    idx = sorted(set(np.round(np.linspace(0, n - 1, 3)).astype(int)))
    Y, f, it = items_for("2012:2983", idx)
    still(OUT / "figures/slide26/26_works_2012_2983.png", Y, it, refs)
    man["2012:2983"] = [str(f.stamp[k]) for k in idx]

    # 27: 2011-03-14 missed structure, three stills
    Y = Yr(2011)
    a = anchors[anchors.run_year.eq(2011) & (anchors.stamp.dt.strftime("%Y-%m-%d") == "2011-03-14")].sort_values("f_idx")
    seeds = set(refs[refs.catalog.eq("SEEDS") & np.isfinite(refs.cpa) & np.isfinite(refs.width)].pair_index)
    ok = [(int(r.f_idx), int(r.pair_index)) for r in a.itertuples()
          if r.pair_index in seeds and not np.asarray(Y.masks["identity"][int(r.f_idx)]).any()
          and not np.asarray(Y.masks["r1"][int(r.f_idx)]).any()]
    runs, cur = [], []
    pos = {int(r.f_idx): k for k, r in enumerate(a.itertuples())}
    for fi, gid in ok:
        if cur and pos[fi] != pos[cur[-1][0]] + 1:
            runs.append(cur); cur = []
        cur.append((fi, gid))
    if cur:
        runs.append(cur)
    best = max(runs, key=len)
    print("2011-03-14 longest missed run:", len(best), "images",
          Y.raw.stamp.iloc[best[0][0]], "->", Y.raw.stamp.iloc[best[-1][0]])
    assert len(best) >= 15, len(best)
    pick = [best[k] for k in np.round(np.linspace(0, len(best) - 1, 3)).astype(int)]
    still(OUT / "figures/slide27/27_fails_missed_20110314.png", Y, [(i, g, None) for i, g in pick], refs)
    man["2011-03-14"] = dict(run=len(best), drawn=[str(Y.raw.stamp.iloc[i]) for i, _ in pick])



if __name__ == "__main__":
    main()
