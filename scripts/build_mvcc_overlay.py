"""Replay saved profile comparisons, using the original research geometry and scores.
Run with the research checkout on PYTHONPATH. Never writes to research runs.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from cme_pipeline.standard_profile_validation import diagnostics, profile_settings
from cme_pipeline.standard_global_validation import settings_for
from scripts.inter_catalog_global_masks import binned_front, front_region
from scripts.inter_catalog_front_profile import profile
from cme_pipeline.utils.geometry import compute_wcs_rasters
from cme_pipeline.stages.segmentation.visualization import get_rd_cmap
from astropy.io import fits
from astropy.wcs import WCS

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    root=a.run/"stage_runs"
    val=root/"09_validation"
    pre=root/"01_02_preprocessing_detection/01_preprocessing/data/acquisition/preprocessed"
    hashes={}
    def source(path):
        with path.open("rb") as f:
            hashes[str(path.resolve())]=hashlib.file_digest(f,"sha256").hexdigest()
        return path
    def unique(folder,name):
        files=list(folder.rglob(name))
        if len(files)!=1:raise ValueError((name,files))
        return files[0]
    def read(path):return pd.read_csv(source(path))
    meta=json.loads(source(val/"run_manifest.json").read_text())
    cfg=json.loads(source(val/"config_snapshot.json").read_text())["validation"]
    settings=settings_for(cfg); prof=profile_settings(cfg)
    rmin,rmax=settings["rmin"],settings["rmax"]
    sources=meta["input_provenance"]["external_references"]
    refs=[];edges=[]
    for date,entry in sources.items():
        if not isinstance(entry,dict) or "MVCC" not in entry:continue
        info=entry["MVCC"]["mvcc_frames_csv"]
        f=source(Path(info["path"]))
        if hashes[str(f.resolve())]!=info["sha256"]:raise ValueError("Reference checksum mismatch")
        refs.append(pd.read_csv(f))
    for info in sources["MVCC_profile_edges"].values():
        f=source(Path(info["path"]))
        if hashes[str(f.resolve())]!=info["sha256"]:raise ValueError("Edge checksum mismatch")
        edges.append(pd.read_csv(f))
    ref=pd.concat(refs,ignore_index=True).drop_duplicates()
    edge=pd.concat(edges,ignore_index=True).drop_duplicates()
    for df in (ref,edge):df["stamp"]=pd.to_datetime(df.timestamp_utc,utc=True,format="mixed")
    score=read(unique(val,"global_profile_scores.csv"))
    glob=read(unique(val,"global_frame_scores.csv"))
    glob=glob.loc[glob.catalog_a.eq("Ours")&glob.catalog_b.eq("MVCC")].set_index("pair_index",verify_integrity=True)
    m=read(pre/"01_rd_manifest.csv")
    geom=read(unique(root/"08_catalog","observation_geometry.csv")).set_index("pair_index",verify_integrity=True)
    rd=np.load(source(pre/"north_up_RD_DNs_per_second.npy"),mmap_mode="r")
    valid=np.load(source(pre/"north_up_pair_valid_masks.npy"),mmap_mode="r")
    masks=np.load(source(root/"07_segmentation/07_segmentation/data/arrays/final_pixel_segmentation_union.npy"),mmap_mode="r")
    if rd.shape!=valid.shape or rd.shape!=masks.shape or rd.shape!=(len(m),256,256) or not m.pair_index.is_unique:
        raise ValueError("Array/manifest mismatch")
    positions=dict(zip(m.pair_index,range(len(m))))
    wcs=WCS(fits.Header.fromstring(source(pre/"target_wcs_header.txt").read_text(),sep="\n")).celestial
    center=wcs.world_to_pixel_values(0.,0.)
    ras=compute_wcs_rasters(wcs,center_xy=tuple(center))
    pa,radpx=ras["pa_raster"],ras["radius_raster"]
    # Select the strongest contrast between the two reported IoUs, subject
    # to actual shared angular support; also show the best global overlap.
    eligible=score.loc[score.bin_deg.eq(2)&score.status.eq("SCORED")&
        score.common_pa_region_iou.notna()&score.profile_region_iou.notna()&
        score.common_support_deg.ge(10)].copy()
    if len(eligible)<2:raise ValueError("Insufficient common-support examples")
    eligible["gap"]=eligible.common_pa_region_iou-eligible.profile_region_iou
    first=eligible.sort_values(["gap","pair_index"],ascending=[False,True]).iloc[0]
    second=eligible.loc[eligible.pair_index.ne(first.pair_index)].sort_values(
        ["profile_region_iou","pair_index"],ascending=[False,True]).iloc[0]
    selected=[("Large conditional/global gap",first),("High global overlap",second)]
    results=[]
    fig,axes=plt.subplots(2,3,figsize=(9,6.5))
    fig2,ax2=plt.subplots(2,1,figsize=(7,5.4),sharex=True)
    grid=np.arange(180)*2+1.
    for j,(title,row) in enumerate(selected):
        pair=int(row.pair_index);i=positions[pair]
        g=glob.loc[pair]; stamp=pd.Timestamp(g.stamp_b)
        if stamp!=pd.Timestamp(row.stamp_mvcc) or abs((stamp-pd.Timestamp(row.anchor_stamp)).total_seconds())>settings["frame_tolerance_sec"]:
            raise ValueError("Frozen alignment mismatch")
        if pd.to_datetime(m.iloc[i].end_time,utc=True)!=pd.to_datetime(row.anchor_stamp,utc=True):
            # Use UTC conversion for timestamps that already contain an offset.
            raise ValueError("Manifest timestamp mismatch")
        rsun=float(geom.loc[pair,"rsun_px"]);rad=radpx/rsun
        domain=valid[i].astype(bool)&np.isfinite(rd[i])&(rad>=rmin)&(rad<=rmax)
        actual=masks[i]&domain
        own=binned_front(pa,rad,actual,180)
        other=np.full(180,np.nan)
        aligned=ref.loc[ref.stamp.eq(stamp)]
        if len(aligned)!=int(g.events_b):raise ValueError("Frozen reference count mismatch")
        pts_all=[]
        for ev in aligned.itertuples():
            pts=edge.loc[edge.catalog_event_id.eq(ev.catalog_event_id)&edge.stamp.eq(stamp)]
            if pts.empty:raise ValueError("Missing aligned edge")
            h=pts.leading_edge_height.to_numpy(float)+int(prof["edge_height_origin"]=="surface")
            other=np.fmax(other,profile(pts.position_angle,h,grid,prof["max_gap_deg"]))
            pts_all.append((pts.position_angle.to_numpy(float),h))
        metrics=diagnostics(own,other,pa,rad,domain,rmin,prof["band_rsun"])
        for name,v in metrics.items():
            if name in row and not np.isclose(float(row[name]),float(v),rtol=1e-9,atol=1e-9,equal_nan=True):
                raise ValueError(f"Replay mismatch pair={pair} metric={name}: {v} != {row[name]}")
        aenv=front_region(own,pa,rad,rmin)&domain
        benv=front_region(other,pa,rad,rmin)&domain
        idx=np.floor((pa%360)*180/360).astype(int)
        common=np.isfinite(own)&np.isfinite(other)
        limit=float(np.percentile(np.abs(rd[i][domain]),99))
        if limit<=0:limit=1.
        for ax in axes[j]:
            ax.imshow(np.ma.masked_where(~domain,rd[i]),origin="lower",cmap=get_rd_cmap(),vmin=-limit,vmax=limit)
            ax.set_xticks([]);ax.set_yticks([])
        def overlay(ax,x,y=None):
            rgba=np.zeros((256,256,4))
            if y is None:rgba[x]=[.1,.8,.65,.65]
            else:
                rgba[x&~y]=[.1,.8,.65,.6]
                rgba[y&~x]=[.9,.25,.55,.6]
                rgba[x&y]=[1,.83,.15,.72]
            ax.imshow(rgba,origin="lower",interpolation="nearest")
        overlay(axes[j,0],actual)
        for angles,h in pts_all:
            q=np.deg2rad(angles)
            xx=center[0]-rsun*h*np.sin(q);yy=center[1]+rsun*h*np.cos(q)
            keep=(xx>=0)&(xx<=255)&(yy>=0)&(yy<=255)&(h>=rmin)&(h<=rmax)
            axes[j,0].scatter(xx[keep],yy[keep],s=3,c="#ff6da8",linewidths=0)
        axes[j,0].set_xlim(-.5,255.5);axes[j,0].set_ylim(-.5,255.5)
        overlay(axes[j,1],aenv,benv)
        overlay(axes[j,2],aenv&common[idx],benv&common[idx])
        axes[j,0].set_title(f"Pair {pair}: mask + HT points",fontsize=9)
        axes[j,1].set_title(f"Global IoU {metrics['profile_region_iou']:.3f}",fontsize=9)
        axes[j,2].set_title(f"Common-PA IoU {metrics['common_pa_region_iou']:.3f}",fontsize=9)
        axes[j,0].set_ylabel(title,fontsize=9)
        ax=ax2[j]
        ax.plot(grid,own,label="Proposed",color="#16856c",marker=".",ms=2)
        ax.plot(grid,other,label="MVCC",color="#b84477",marker=".",ms=2)
        ax.set(ylabel="Radius (solar radii)",title=f"Pair {pair}: {row.anchor_stamp}")
        ax.set_xlim(0,360);ax.legend(frameon=False,fontsize=8)
        results.append({"selection":title,"pair_index":pair,"anchor_stamp":str(row.anchor_stamp),
            "mvcc_stamp":str(stamp),"reference_ids":aligned.catalog_event_id.astype(str).tolist(),
            "rd_display_limit":limit,**{k:float(v) for k,v in metrics.items()}})
    handles=[Patch(color="#19ac8b",label="Proposed only / mask"),Patch(color="#e6408c",label="MVCC only"),
             Patch(color="#ffd526",label="Overlap"),Line2D([],[],marker=".",linestyle="none",color="#ff6da8",label="HT points")]
    fig.legend(handles=handles,loc="lower center",ncol=4,fontsize=8,frameon=False)
    fig.tight_layout(rect=(0,.06,1,1),h_pad=1.8)
    fig.savefig(a.out/"mvcc_profile_overlay.pdf",bbox_inches="tight",dpi=220);plt.close(fig)
    ax2[-1].set_xlabel("Position angle (degrees)")
    fig2.tight_layout();fig2.savefig(a.out/"mvcc_profile_curves.pdf",bbox_inches="tight");plt.close(fig2)
    report={"selection_rule":"2-degree scored frames with >=10 deg shared support; largest conditional minus global IoU, then highest global IoU among remaining frames; earliest pair breaks ties",
            "scope":"Global union, not event-level association; HT units Rsun/deg assumed; plotted HT coordinates use north-up small-angle radial approximation; scores use original WCS rasters",
            "cases":results,"source_sha256":hashes}
    (a.out/"mvcc_overlay_sources.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(results,indent=2,allow_nan=False))
if __name__=="__main__":
    main()
