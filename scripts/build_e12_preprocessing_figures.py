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
from matplotlib.patches import Rectangle
from astropy import units as u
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
    p.add_argument("--annotated", action="store_true", help="Select a genuine trimmed/reduced observation and render Figure 3.1 only")
    p.add_argument("--scan-limit", type=int, default=200)
    a = p.parse_args()
    if a.scan_limit < 1: p.error("--scan-limit must be positive")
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
    if a.annotated and a.pair_index is None:
        # Prefer science files and sample across the year before reading headers.
        # File paths are an ordering hint, not proof of native resolution.
        from cme_pipeline.secchi_idl import parse_ip_operations
        from collections import Counter
        ranked = []
        science_indices = [j for j,r in enumerate(rows) if "science" in Path(r["end_file"]).parts]
        pool = science_indices or list(range(len(rows)))
        sample = np.unique(np.linspace(0,len(pool)-1,min(len(pool),a.scan_limit),dtype=int))
        print(f"Inspecting at most {len(sample)} FITS headers ({len(science_indices)} science pairs in run)",flush=True)
        for count,pos in enumerate(sample,1):
            j=pool[int(pos)]
            rec=rows[j]
            if count==1 or count%25==0:
                print(f"Header search {count}/{len(sample)}; qualifying candidates={len(ranked)}",flush=True)
            try:
                h = fits.getheader(rec["end_file"])
                nx,ny=int(h["NAXIS1"]),int(h["NAXIS2"])
                w=int(h["DSTOP1"])-int(h["DSTART1"])+1
                z=int(h["DSTOP2"])-int(h["DSTART2"])+1
                if w!=z or w not in (512,2048):
                    continue
                ops=Counter(parse_ip_operations(h["IP_00_19"]))
                crop=(nx!=w or ny!=z)
                h["IP_00_19"]="".join(f"{op:3d}" for op in parse_ip_operations(h["IP_00_19"]))
                bias=abs(get_biasmean(h))
                sebip=any(ops[k] for k in (1,2,16,17,50,53,82,83,84,85,86,87,88,118))
                if not np.any(saved_valid[j]):
                    continue
                score=(int(crop),int(bias>0),int(sebip),int(w==2048))
                ranked.append((score,j))
                if all(score[:3]):
                    break
            except (OSError,KeyError,ValueError,TypeError):
                continue
        if not ranked:
            raise ValueError("No qualifying high-resolution input in bounded sample; try another year or explicit pair")
        i=max(ranked,key=lambda t:(t[0],-t[1]))[1]
        print(f"Selected pair {rows[i]['pair_index']} at {rows[i]['end_time']}",flush=True)
    elif a.pair_index is None:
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
        bbox = [int(h["DSTART1"])-1,int(h["DSTART2"])-1,int(h["DSTOP1"]),int(h["DSTOP2"])]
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
                    calibrated=official, reduced=reduced, aligned=aligned, valid=valid, occ=occ,
                    bbox=bbox,bias=float(bias),exposure=exp,source_wcs=source,valid_native=valid_native,
                    calibrated_wcs=WCS(oh).celestial)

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

    if a.annotated:
        x0,y0,x1,y1=cur["bbox"]
        raw,trim,corr,cal,red,al=[cur[k] for k in ("raw","trimmed","corrected","calibrated","reduced","aligned")]
        k=cal.shape[0]//256
        if k not in (2,8):
            raise ValueError("Annotated example requires actual resolution reduction")
        def limits(a):
            q=np.percentile(a[np.isfinite(a)],[2,98])
            return (float(q[0]),float(max(q[1],q[0]+1e-6)))
        def north(w):
            # World offsets expressed in the WCS's actual angular unit.
            delta=(10*u.arcsec).to_value(u.Unit(w.wcs.cunit[1]))
            p0=np.asarray(w.world_to_pixel_values(0.,0.))
            p1=np.asarray(w.world_to_pixel_values(0.,delta))
            v=p1-p0
            return v/np.linalg.norm(v)
        def arrow(axis,v):
            start=np.array([.79,.75]); end=start+.15*v
            axis.annotate("",xy=end,xytext=start,xycoords="axes fraction",
                          arrowprops=dict(arrowstyle="-|>",color="#ffd54f",lw=1.7))
            axis.text(*end,"N",transform=axis.transAxes,color="#ffd54f",weight="bold",
                      ha="center",va="bottom",fontsize=9)
        fig,axes=plt.subplots(2,3,figsize=(10,7.4),layout="constrained")
        ax=axes.ravel()
        def image(axis,arr,title,unit,lim=None):
            lo,hi=limits(arr) if lim is None else lim
            im=axis.imshow(arr,origin="lower",cmap="gray",interpolation="nearest",vmin=lo,vmax=hi)
            axis.set(title=title,xticks=[],yticks=[])
            cb=fig.colorbar(im,ax=axis,shrink=.77,pad=.025)
            cb.set_label(unit,fontsize=8); cb.ax.tick_params(labelsize=7)
        shared=limits(trim)
        image(ax[0],raw,"(a) Raw detector image","DN",shared)
        ax[0].add_patch(Rectangle((x0-.5,y0-.5),x1-x0,y1-y0,fill=False,
                                 edgecolor="#ff5533",lw=1.8))
        ax[0].set_xlabel(f"{raw.shape[1]} × {raw.shape[0]} px | red: retained bounds",fontsize=8)
        image(ax[1],trim,"(b) Trimmed detector","DN",shared)
        removed=raw.size-trim.size
        ax[1].set_xlabel(f"{trim.shape[1]} × {trim.shape[0]} px | {removed:,} pixels removed",fontsize=8)
        image(ax[2],corr,"(c) SEBIP correction","DN")
        # Compare input/output DN at the same finite native pixels; a numerical
        # mapping is more informative than subtracting independently stretched images.
        good=np.isfinite(trim)&np.isfinite(corr)
        xx,yy=trim[good].ravel(),corr[good].ravel()
        order=np.argsort(xx)
        idx=order[np.linspace(0,len(order)-1,min(2000,len(order))).astype(int)]
        inset=ax[2].inset_axes([.48,.05,.47,.34])
        inset.plot(xx[idx],yy[idx],".",ms=1.3,color="#306e9e")
        mn,mx=float(xx[idx].min()),float(xx[idx].max())
        inset.plot([mn,mx],[mn,mx],"--",color=".5",lw=.6)
        inset.set(xlabel="Before (DN)",ylabel="After (DN)")
        inset.tick_params(labelsize=5);inset.xaxis.label.set_size(6);inset.yaxis.label.set_size(6)
        positive=good&(trim>0)
        ratio=float(np.median(corr[positive]/trim[positive])) if positive.any() else None
        ax[2].set_xlabel("Median after/before: "+(f"{ratio:.3g}×" if ratio is not None else "undefined"),fontsize=8)
        image(ax[3],cal,"(d) Bias and exposure correction","DN/s")
        ax[3].set_xlabel(f"Bias = {cur['bias']:.4g} DN; exposure = {cur['exposure']:.4g} s\n"
                         r"$I_{\rm cal}=(I_{\rm SEBIP}-b)/t_{\rm exp}$",fontsize=8)
        # Select a finite 8x8 reduced-pixel ROI with high local variation.
        from scipy.ndimage import uniform_filter
        n=8
        finite=np.asarray(cur["valid_native"],bool)&np.isfinite(red)
        safe=np.where(finite,red,0.).astype(float)
        score=uniform_filter(safe**2,size=n)-uniform_filter(safe,size=n)**2
        eligible=uniform_filter(finite.astype(float),size=n)>1-1e-10
        eligible[:n,:]=False;eligible[-n:,:]=False;eligible[:,:n]=False;eligible[:,-n:]=False
        if not eligible.any():raise ValueError("No valid resolution inset ROI")
        cy,cx=np.unravel_index(np.argmax(np.where(eligible,score,-np.inf)),score.shape)
        yy,xx=int(cy)-n//2,int(cx)-n//2
        # Both insets use per-native-pixel DN/s, dividing block sums by k²
        # solely for a comparable intensity display; the saved reduced data are sums.
        native_roi=cal[yy*k:(yy+n)*k,xx*k:(xx+n)*k]
        reduced_roi=red[yy:yy+n,xx:xx+n]/k**2
        roi_lim=limits(np.concatenate([native_roi.ravel(),reduced_roi.ravel()]))
        image(ax[4],red,"(e) Resolution reduction","DN/s")
        ax[4].add_patch(Rectangle((xx-.5,yy-.5),n,n,fill=False,edgecolor="#ffd54f",lw=1.5))
        for j,(data,title) in enumerate(((native_roi,"Native"),(reduced_roi,"Reduced / "+str(k*k)))):
            q=ax[4].inset_axes([.03+j*.35,.03,.32,.32])
            q.imshow(data,origin="lower",cmap="gray",interpolation="nearest",vmin=roi_lim[0],vmax=roi_lim[1])
            q.set(xticks=[],yticks=[]);q.set_title(title,fontsize=6,pad=2)
            for sp in q.spines.values():sp.set_color("#ffd54f")
        source_n=north(cur["source_wcs"]); target_n=north(target)
        arrow(ax[4],source_n)
        ax[4].set_xlabel(f"{cal.shape[0]}² → 256² px | {k}×{k} block sum",fontsize=8)
        image(ax[5],np.where(cur["valid"],al,np.nan),"(f) North-up alignment","DN/s",limits(red))
        arrow(ax[5],target_n)
        angle=float(np.degrees(np.arctan2(source_n[0],source_n[1])))
        ax[5].set_xlabel(f"Input north: {angle:+.2f}° from vertical\nWCS reprojection to north-up",fontsize=8)
        fig.suptitle("Detector preprocessing: "+row["end_time"][:19]+" UTC")
        for ext in ("pdf","png"):
            fig.savefig(a.out/f"e12_preprocessing_steps.{ext}",dpi=240,bbox_inches="tight")
        plt.close(fig)
        provenance=dict(revision=REVISION,run=str(a.run),row=row,array_index=i,
            mask=str(mask_path),mask_sha256=mask_sha,max_absolute_rd_error=err,
            validity_exact=True,rd_allclose=True,raw_shape=list(raw.shape),
            trimmed_shape=list(trim.shape),trim_bounds_zero_based_exclusive=cur["bbox"],
            removed_pixels=int(removed),bias_dn=cur["bias"],exposure_sec=cur["exposure"],
            sebip_median_ratio=ratio,block_factor=k,reduced_shape=list(red.shape),
            inset_roi_reduced_xywh=[xx,yy,n,n],input_north_vector=source_n.tolist(),
            target_north_vector=target_n.tolist(),input_north_angle_from_up_deg=angle,
            display="Raw/trim shared DN stretch; SEBIP mapping in actual DN; resolution insets share native-equivalent DN/s; reduced main panel retains block sums; reduced/aligned shared stretch.")
        (a.out/"e12_preprocessing_provenance.json").write_text(json.dumps(provenance,indent=2)+"\n")
        print(json.dumps(provenance,indent=2))
        print("FIGURE 3.1: PASS")
        return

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
