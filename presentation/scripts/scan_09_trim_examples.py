#!/usr/bin/env python
"""Find E12 observations where detector trimming actually removes pixels (slide 9).

Reads only FITS headers of the current (end) file of every pair in each annual
E12 run, and compares the stored array size (NAXIS1 x NAXIS2) with the detector
bounds (DSTART/DSTOP). Writes a summary by shape and a list of candidates.

With --render, the best candidate is drawn with the paper's own Figure 3.1 script
(scripts/build_e12_preprocessing_figures.py --annotated --pair-index ...), which
recomputes every step and checks the result against the saved RD and mask.
Nothing in the runs is modified.

Example:
  micromamba run -n cor2-research python presentation/scripts/scan_09_trim_examples.py --render
"""
import argparse
import csv
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from astropy.io import fits

HOME = Path.home()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=HOME / "stereo_cor2_e12/runs")
    p.add_argument("--pipeline", type=Path, default=HOME / "stereo_cor2_e12")
    p.add_argument("--out", type=Path, default=HOME / "stereo_cor2_presentation/slide09_trim")
    p.add_argument("--stride", type=int, default=1, help="read every n-th pair (1 = all)")
    p.add_argument("--render", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if not (a.pipeline / "cme_pipeline/secchi_idl.py").exists():
        sys.exit(f"cme_pipeline not found under {a.pipeline}; pass --pipeline")

    shapes = Counter()
    cands = []
    runs = sorted(a.runs.glob("e12_*_identity_002"))
    if not runs:
        sys.exit(f"no e12_*_identity_002 runs under {a.runs}")
    for run in runs:
        dm = run / "stage_runs/01_02_preprocessing_detection/02_detection/data/qc/detection_metadata.json"
        if not dm.exists():
            print("skip (no detection metadata):", run.name, flush=True)
            continue
        pre = Path(json.loads(dm.read_text())["input_dir"])
        rows = list(csv.DictReader((pre / "01_rd_manifest.csv").open()))
        valid = np.load(pre / "north_up_pair_valid_masks.npy", mmap_mode="r")
        n_crop = 0
        for j in range(0, len(rows), a.stride):
            r = rows[j]
            try:
                h = fits.getheader(r["end_file"])
                nx, ny = int(h["NAXIS1"]), int(h["NAXIS2"])
                w = int(h["DSTOP1"]) - int(h["DSTART1"]) + 1
                z = int(h["DSTOP2"]) - int(h["DSTART2"]) + 1
            except (OSError, KeyError, ValueError, TypeError):
                shapes[("unreadable",)] += 1
                continue
            shapes[(nx, ny, w, z)] += 1
            if (nx, ny) != (w, z):
                n_crop += 1
                cands.append(dict(run=str(run), year=run.name.split("_")[1],
                                  pair_index=int(r["pair_index"]), end_time=r["end_time"],
                                  end_file=r["end_file"], naxis=f"{nx}x{ny}", kept=f"{w}x{z}",
                                  removed=nx * ny - w * z,
                                  any_valid=bool(np.any(valid[j]))))
        print(f"{run.name}: pairs={len(rows)} trimmed={n_crop}", flush=True)

    with (a.out / "shape_summary.csv").open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["naxis1", "naxis2", "kept1", "kept2", "count"])
        for k, v in sorted(shapes.items(), key=lambda t: -t[1]):
            wr.writerow(list(k) + [""] * (4 - len(k)) + [v])
    with (a.out / "trim_candidates.csv").open("w", newline="") as f:
        if cands:
            wr = csv.DictWriter(f, fieldnames=list(cands[0]))
            wr.writeheader()
            wr.writerows(cands)
    print("shape summary (naxis1, naxis2, kept1, kept2): count")
    for k, v in sorted(shapes.items(), key=lambda t: -t[1]):
        print(" ", k, v)
    print("trimmed candidates:", len(cands))
    if not cands:
        print("NO TRIMMED OBSERVATION FOUND")
        return
    usable = [c for c in cands if c["any_valid"]]
    # Prefer a 512 kept area (the reduction case), then 2048; then a larger trim.
    key = lambda c: (c["kept"] == "512x512", c["kept"] == "2048x2048", c["removed"])
    best = max(usable or cands, key=key)
    print("best:", json.dumps(best))
    (a.out / "selected.json").write_text(json.dumps(best, indent=2) + "\n")
    if a.render:
        script = Path(__file__).resolve().parents[2] / "scripts/build_e12_preprocessing_figures.py"
        cmd = [sys.executable, str(script), "--pipeline", str(a.pipeline), "--run", best["run"],
               "--out", str(a.out), "--annotated", "--pair-index", str(best["pair_index"])]
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
