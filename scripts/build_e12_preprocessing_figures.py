"""Generate actual E12 preprocessing panels using the saved annual target WCS.

Run with the E12 research Python environment. No existing run is modified.
Only the two source FITS images are calibrated; stored RD and mask are checked.
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.wcs import WCS


REVISION = "a705fb81c9d9fc73cd912a41e2986162417bdfa1"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pipeline", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--date", default="2010-12-12")
    p.add_argument("--pair-index", type=int)
    a = p.parse_args()
    sys.path.insert(0, str(a.pipeline.resolve()))
    from cme_pipeline.secchi_idl import (
        trim_image, correct_sebip, get_biasmean, calibrate_no_msb, reduce_to_256,
    )
    from cme_pipeline.north_up_preprocessing import (
        load_cor2_mask, downsample_static_mask, historical_central_occulter,
        reproject_historical,
    )
    report = json.loads((a.run / "full_run_summary.json").read_text())
    if report["status"] != "COMPLETED" or report.get("source_revision") != REVISION:
        raise ValueError("Expected completed frozen E12 Identity run")
    # Ensure the live helper code is identical to the annual execution version.
    for name in ("secchi_idl.py", "north_up_preprocessing.py"):
        rel = "cme_pipeline/" + name
        expected = subprocess.check_output(
            ["git", "-C", str(a.pipeline), "show", REVISION + ":" + rel])
        if (a.pipeline / rel).read_bytes() != expected:
            raise ValueError("Helper differs from frozen revision: " + rel)

    dm = a.run / "stage_runs/01_02_preprocessing_detection/02_detection/data/qc/detection_metadata.json"
    science = Path(json.loads(dm.read_text())["input_dir"])
    with (science / "01_rd_manifest.csv").open() as f:
        rows = list(csv.DictReader(f))
    saved_rd = np.load(science / "north_up_RD_DNs_per_second.npy", mmap_mode="r")
    saved_valid = np.load(science / "north_up_pair_valid_masks.npy", mmap_mode="r")
    if saved_rd.shape != saved_valid.shape or len(rows) != len(saved_rd):
        raise ValueError("Saved RD and manifest shape mismatch")
    if a.pair_index is None:
        # Choose a high-contrast pair on the representative date, not a success claim.
        candidates = [i for i, r in enumerate(rows) if r["end_time"].startswith(a.date)]
        if not candidates:
            raise ValueError("No pairs on requested date")
        def contrast(i):
            v = np.asarray(saved_rd[i])[np.asarray(saved_valid[i], bool)]
            return float(np.percentile(np.abs(v), 99)) if len(v) else -1
        i = max(candidates, key=contrast)
    else:
        indices = [i for i, r in enumerate(rows) if int(r["pair_index"]) == a.pair_index]
        if len(indices) != 1:
            raise ValueError("Pair index not unique")
        i = indices[0]
    row = rows[i]
    target = WCS(fits.Header.fromstring(
        (science / "target_wcs_header.txt").read_text(), sep="\n"))
    mask, mask_path, mask_sha = load_cor2_mask()
    native_occ = historical_central_occulter(downsample_static_mask(mask))

    def stages(path):
        with fits.open(path, memmap=False) as hdul:
            raw = np.asarray(hdul[0].data, dtype=np.float32).copy()
            h = hdul[0].header.copy()
        trimmed, h = trim_image(raw.copy(), h)
        corrected = correct_sebip(trimmed.copy(), h)
        bias = get_biasmean(h)
        exp = float(h["EXPTIME"])
        calibrated = (corrected - bias) / exp
        official, oh = calibrate_no_msb(Path(path))
        np.testing.assert_allclose(calibrated, official, rtol=1e-6, atol=1e-6, equal_nan=True)
        reduced, rh, valid_native = reduce_to_256(official, oh, mask)
        source = WCS(rh).celestial
        aligned, _ = reproject_historical(reduced, source, target, order="bilinear")
        vm, vf = reproject_historical(valid_native.astype(float), source, target, order="nearest-neighbor")
        om, of = reproject_historical(native_occ.astype(float), source, target, order="nearest-neighbor")
        occ = (np.nan_to_num(om) >= .5) & (of > 0)
        valid = (np.nan_to_num(vm) >= .5) & (vf > 0) & np.isfinite(aligned) & ~occ
        aligned = np.nan_to_num(aligned, nan=0.).astype(np.float32)
        return dict(raw=raw, trimmed=trimmed, corrected=corrected,
                    calibrated=official, reduced=reduced, aligned=aligned, valid=valid, occ=occ)

    prev = stages(row["start_file"])
    cur = stages(row["end_file"])
    common = prev["valid"] & cur["valid"] & ~(prev["occ"] | cur["occ"])
    rd = np.zeros((256, 256), np.float32)
    rd[common] = cur["aligned"][common] - prev["aligned"][common]
    np.testing.assert_array_equal(common, saved_valid[i])
    np.testing.assert_allclose(rd, saved_rd[i], rtol=1e-6, atol=1e-6)
    err = float(np.max(np.abs(rd - saved_rd[i])))

    a.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.titlesize": 10})
    def show(ax, arr, title, unit=None, limits=None, mask_panel=False):
        data = np.asarray(arr)
        finite = data[np.isfinite(data)]
        if mask_panel:
            limits = (0, 1)
        elif limits is None:
            limits = tuple(np.percentile(finite, [2, 98]))
        if limits[0] == limits[1]:
            limits = (limits[0], limits[0]+1)
        im = ax.imshow(data, origin="lower", cmap="gray", interpolation="nearest",
                       vmin=limits[0], vmax=limits[1])
        ax.set_title(title + "\n" + str(data.shape[1]) + " x " + str(data.shape[0]))
        ax.set_xticks([]); ax.set_yticks([])
        if unit:
            cb = ax.figure.colorbar(im, ax=ax, fraction=.046, pad=.025)
            cb.set_label(unit, fontsize=8)
            cb.ax.tick_params(labelsize=7)

    fig, ax = plt.subplots(2, 3, figsize=(10, 7), constrained_layout=True)
    for panel, key, title, unit in zip(ax.flat,
        ("raw","trimmed","corrected","calibrated","reduced","aligned"),
        ("(a) Raw FITS","(b) Trimmed detector","(c) SEBIP corrected",
         "(d) Bias and exposure corrected","(e) Resolution standardized","(f) North-up aligned"),
        ("DN","DN","DN","DN/s","DN/s","DN/s")):
        show(panel, cur[key], title, unit)
    fig.suptitle("Detector preprocessing: " + row["end_time"][:19] + " UTC")
    fig.savefig(a.out / "e12_preprocessing_steps.pdf", bbox_inches="tight")
    fig.savefig(a.out / "e12_preprocessing_steps.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(2, 3, figsize=(10, 7), constrained_layout=True)
    v = np.concatenate([prev["aligned"][common], cur["aligned"][common]])
    lim = tuple(np.percentile(v, [2,98]))
    show(ax[0,0], np.where(common, prev["aligned"], np.nan), "(a) Previous aligned", "DN/s", lim)
    show(ax[0,1], np.where(common, cur["aligned"], np.nan), "(b) Current aligned", "DN/s", lim)
    span = max(float(np.percentile(np.abs(rd[common]), 99)), 1e-6)
    show(ax[0,2], np.where(common, rd, np.nan), "(c) Signed difference", "DN/s", (-span,span))
    show(ax[1,0], prev["valid"], "(d) Previous validity", mask_panel=True)
    show(ax[1,1], cur["valid"], "(e) Current validity", mask_panel=True)
    show(ax[1,2], common, "(f) Common validity", mask_panel=True)
    fig.suptitle(row["start_time"][:19] + " to " + row["end_time"][:19] + " UTC")
    fig.savefig(a.out / "e12_running_difference.pdf", bbox_inches="tight")
    fig.savefig(a.out / "e12_running_difference.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    provenance = dict(revision=REVISION, run=str(a.run), row=row, array_index=i,
        mask=str(mask_path), mask_sha256=mask_sha, max_absolute_rd_error=err,
        validity_exact=True, rd_allclose=True,
        raw_shape=list(cur["raw"].shape), trimmed_shape=list(cur["trimmed"].shape),
        reduced_shape=list(cur["reduced"].shape),
        selection="explicit index" if a.pair_index is not None else "highest P99 absolute RD on date",
        display="Independent 2nd-98th percentile intensity stretches in preprocessing; shared stretch in aligned pair; symmetric P99 absolute RD limits.")
    (a.out / "e12_preprocessing_provenance.json").write_text(json.dumps(provenance, indent=2)+"\n")
    print(json.dumps(provenance, indent=2))
    print("PREPROCESSING FIGURES: PASS")


if __name__ == "__main__":
    main()
