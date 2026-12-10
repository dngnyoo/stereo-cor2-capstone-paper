"""Render screening contact sheets from archived E12 RD and global masks.
No calibration, detection, tracking, or segmentation is rerun.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.wcs import WCS
from cme_pipeline.core.run_layout import verify_stage
from cme_pipeline.utils.geometry import compute_wcs_rasters

p=argparse.ArgumentParser(description=__doc__)
for k in ("root","runs","shortlist","out"):p.add_argument("--"+k,type=Path,required=True)
a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=True)
full=a.root/"full_catalog_002"
def read(p):return pd.read_csv(p)
def times(s):return pd.to_datetime(s,utc=True,format="mixed")
anchors=read(full/"global_anchors_001/eligible_rd_manifest.csv")
anchors["stamp"]=times(anchors.stamp)
refs=read(full/"global_alignment_001/reference_anchor_geometry.csv")
pol=read(full/"global_alignment_001/reference_anchor_alignment.csv")
frames={m:read(full/f"boundary_reconciled/{m}_evaluation_frames.csv") for m in ("identity","r1")}
for f in frames.values():f["stamp"]=times(f.timestamp)
short=read(a.shortlist/"event_case_shortlist.csv")
cases=[]
for category in ["A_matched_both","B_no_eligible_counterpart","D_expansion","E_long_track_diagnostic"]:
    for row in short[short.category.eq(category)].head(6 if category!="E_long_track_diagnostic" else 2).itertuples():
        f=frames["identity"]
        f=f[f.reconciled_lineage_key.eq(row.reconciled_lineage_key)].sort_values("stamp")
        # For compact cases, sample the actual observed interval evenly.
        # For long tracks, sample early, middle and late observations.
        cases.append((category,row.reconciled_lineage_key,int(row.run_year),f.stamp.tolist()))
for row in read(a.shortlist/"reference_only_shortlist.csv").head(6).itertuples():
    z=anchors[anchors.pair_index.between(row.first_global_pair,row.last_global_pair)]
    cases.append(("C_reference_only",str(row.first_global_pair),int(row.run_year),z.stamp.tolist()))
records=[]
for year in sorted({c[2] for c in cases}):
    base=a.runs/f"e12_{year}_identity_002"
    report=json.loads((base/"full_run_summary.json").read_text())
    assert report["status"]=="COMPLETED"
    dm=base/"stage_runs/01_02_preprocessing_detection/02_detection/data/qc/detection_metadata.json"
    science=Path(json.loads(dm.read_text())["input_dir"])
    raw=read(science/"01_rd_manifest.csv")
    raw["stamp"]=times(raw.end_time)
    track=read(base/"stage_runs/03_05_tracking_association_gates/03_tracking/data/tables/live_observation_manifest.csv")
    assert np.array_equal(raw.pair_index,track.pair_index)
    assert raw.stamp.eq(times(track.end_time)).all()
    assert np.array_equal(track.f_idx,np.arange(len(track)))
    rd=np.load(science/"north_up_RD_DNs_per_second.npy",mmap_mode="r")
    valid=np.load(science/"north_up_pair_valid_masks.npy",mmap_mode="r")
    wcs=WCS(fits.Header.fromstring((science/"target_wcs_header.txt").read_text(),sep="\n"))
    sx,sy=wcs.world_to_pixel_values(0.,0.)
    ras=compute_wcs_rasters(wcs=wcs,center_xy=(sx,sy),patch_size=4)
    pa=np.asarray(ras["pa_raster"],float);rp=np.asarray(ras["radius_raster"],float)
    masks={};geo=None
    for method in frames:
        run=a.runs/f"e12_{year}_{method}_002"
        seg=run/"stage_runs/07_segmentation"
        meta=verify_stage(seg,"segmentation")
        masks[method]=np.load(seg/meta["outputs"]["pixel_masks"]["path"],mmap_mode="r")
        assert masks[method].shape==rd.shape==valid.shape
        assert masks[method].dtype==np.bool_
        g=read(run/"stage_runs/08_catalog/08_catalog/data/tables/observation_geometry.csv")
        assert np.array_equal(g.pair_index,raw.pair_index) and times(g.end_time).eq(raw.stamp).all()
        if geo is not None:assert np.array_equal(g.rsun_px,geo.rsun_px)
        geo=g
    lookup=anchors[anchors.run_year.eq(year)].set_index("stamp")
    for category,key,y,stamps in cases:
        if y!=year:continue
        indices=np.unique(np.round(np.linspace(0,len(stamps)-1,min(5,len(stamps)))).astype(int))
        selected=[stamps[i] for i in indices]
        rows=lookup.loc[selected]
        assert rows.index.is_unique
        ii=rows.f_idx.to_numpy(int)
        assert raw.stamp.iloc[ii].tolist()==selected
        vals=np.concatenate([np.abs(rd[i][valid[i].astype(bool)]) for i in ii])
        lim=max(float(np.percentile(vals,99)),1e-6)
        fig,axs=plt.subplots(len(ii),4,figsize=(10,2.5*len(ii)),squeeze=False,layout="constrained")
        for j,(i,(_,row)) in enumerate(zip(ii,rows.iterrows())):
            image=np.where(valid[i],rd[i],np.nan)
            rad=rp/float(geo.rsun_px.iloc[i])
            gid=int(row.pair_index)
            for ax in axs[j]:
                ax.imshow(image,origin="lower",cmap="gray",vmin=-lim,vmax=lim)
                ax.set_xticks([]);ax.set_yticks([])
            axs[j,0].set_ylabel(selected[j].strftime("%m-%d %H:%M UTC"))
            for col,m,color in [(1,"identity","lime"),(2,"r1","orange")]:
                mask=np.asarray(masks[m][i],bool)
                if mask.any() and not mask.all():axs[j,col].contour(mask,levels=[.5],colors=[color],linewidths=.65,origin="lower")
                # Target-event angular/radial envelope is distinct from union mask.
                if category!="C_reference_only":
                    ff=frames[m]
                    event=ff[ff.reconciled_lineage_key.eq(key)&ff.stamp.eq(selected[j])]
                    for e in event.itertuples():
                        sector=(np.abs((pa-e.cpa_deg+180)%360-180)<=e.angular_width_deg/2)&(rad>=2.7)&(rad<=e.front_rsun)
                        if sector.any() and not sector.all():axs[j,col].contour(sector,levels=[.5],colors=["cyan"],linewidths=.6,linestyles="dashed",origin="lower")
            rr=refs[refs.pair_index.eq(gid)]
            pp=pol[pol.pair_index.eq(gid)]
            for e in rr.itertuples():
                if not np.isfinite(e.cpa) or not np.isfinite(e.width):continue
                sector=(np.abs((pa-e.cpa+180)%360-180)<=e.width/2)&(rad>=2.7)&(rad<=15)
                if e.catalog!="CACTus" and np.isfinite(e.height):sector&=rad<=e.height
                color={"SEEDS":"magenta","MVCC":"cyan","CACTus":"yellow"}.get(e.catalog,"white")
                if sector.any() and not sector.all():axs[j,3].contour(sector,levels=[.5],colors=[color],linewidths=.65,origin="lower")
            records.append(dict(category=category,case=key,stamp=str(selected[j]),global_pair_index=gid,source_pair_index=int(row.source_pair_index),f_idx=int(i),rd_limit=lim,reference_policies={r.catalog:r.policy for r in pp.itertuples()}))
        for ax,title in zip(axs[0],["RD","Without recovery","With recovery","Reference sectors"]):ax.set_title(title)
        fig.suptitle(category+" | "+key+" | shared RD range +/- "+f"{lim:.2f}"+" DN/s",fontsize=11)
        name=category[0]+"_"+key.replace(":","_")
        fig.savefig(a.out/(name+".png"),dpi=150,bbox_inches="tight")
        fig.savefig(a.out/(name+".pdf"),bbox_inches="tight")
        plt.close(fig)
        print("Rendered",name,flush=True)
    del masks,rd,valid
(a.out/"contact_sheet_provenance.json").write_text(json.dumps(records,indent=2)+"\n")
print("QUALITATIVE CONTACT SHEETS: PASS")
