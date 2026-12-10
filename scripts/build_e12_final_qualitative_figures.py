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
from matplotlib.lines import Line2D
from astropy.io import fits
from astropy.wcs import WCS
from cme_pipeline.core.run_layout import verify_stage
from cme_pipeline.utils.geometry import compute_wcs_rasters
from cme_pipeline.stages.segmentation.visualization import get_rd_cmap,VMIN_RD,VMAX_RD

p=argparse.ArgumentParser(description=__doc__)
for k in ("root","runs","shortlist","out"):p.add_argument("--"+k,type=Path,required=True)
p.add_argument("--only",nargs="+",help="render only these case keys; their provenance records replace those in an existing contact_sheet_provenance.json in --out")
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
# Three reviewed observations per case, selected for illustrative morphology.
selection={
 "2023:880": [237174,237179,237184],
 "2012:2983": [88296,88301,88305],
 "2013:4222": [105483,105484,105487],
 "2024:1543": [255566,255569,255573],
 # Added after v05: outward-moving candidate with no CACTus or SEEDS event within 19 h.
 "2026:2638": [291897,291899,291901],
}
# Cases that are not in the review shortlist carry their category here.
category_override={"64856":"C_reference_only","2026:2638":"B_no_eligible_counterpart"}
review=read(a.shortlist/"event_case_shortlist.csv")
# Recover exact global anchor IDs for the other two cases from review provenance.
prov=json.loads((a.shortlist.parent/"e12_qualitative_review_v1/contact_sheet_provenance.json").read_text())
for key,positions in [("64856",[0,1,4]),("2022:3800",[1,2,4])]:
    entries=[x for x in prov if x["case"]==key]
    assert len(entries)==5
    selection[key]=[entries[i]["global_pair_index"] for i in positions]
cases=[]
for key,ids in selection.items():
    z=anchors.set_index("pair_index").loc[ids]
    assert len(z)==3 and z.run_year.nunique()==1
    if a.only and key not in a.only:continue
    category=category_override.get(key) or review.loc[review.reconciled_lineage_key.eq(key),"category"].iloc[0]
    cases.append((category,key,int(z.run_year.iloc[0]),z.stamp.tolist()))
records=[]
assert (VMIN_RD,VMAX_RD)==(-600,600)
rd_cmap=plt.get_cmap(get_rd_cmap()).copy()
rd_cmap.set_bad('black')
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
        lim=float(VMAX_RD)
        fig,axs=plt.subplots(len(ii),4,figsize=(10,3.05*len(ii)),squeeze=False,layout="constrained")
        for j,(i,(_,row)) in enumerate(zip(ii,rows.iterrows())):
            image=np.ma.masked_where(~np.asarray(valid[i],bool)|~np.isfinite(rd[i]),rd[i])
            rad=rp/float(geo.rsun_px.iloc[i])
            gid=int(row.pair_index)
            for ax in axs[j]:
                ax.imshow(image,origin="lower",cmap=rd_cmap,vmin=-lim,vmax=lim,interpolation="nearest")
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
                        if sector.any() and not sector.all():axs[j,col].contour(sector,levels=[.5],colors=["black"],linewidths=.9,linestyles="dashed",origin="lower")
            rr=refs[refs.pair_index.eq(gid)]
            pp=pol[pol.pair_index.eq(gid)]
            for e in rr.itertuples():
                if not np.isfinite(e.cpa) or not np.isfinite(e.width):continue
                sector=(np.abs((pa-e.cpa+180)%360-180)<=e.width/2)&(rad>=2.7)&(rad<=15)
                if e.catalog!="CACTus" and np.isfinite(e.height):sector&=rad<=e.height
                color={"SEEDS":"#7b2cbf","MVCC":"#8c510a","CACTus":"yellow"}.get(e.catalog,"white")
                if sector.any() and not sector.all():axs[j,3].contour(sector,levels=[.5],colors=[color],linewidths=.65,origin="lower")
            status=[]
            for ref in ["SEEDS","MVCC","CACTus"]:
                state=pp.loc[pp.catalog.eq(ref),"policy"]
                count=int(rr.catalog.eq(ref).sum())
                label="unknown" if state.empty or state.iloc[0]=="UNKNOWN" else (str(count)+" sector(s)" if count else "no aligned sector")
                status.append(ref+": "+label)
            axs[j,3].set_xlabel("\n".join(status),fontsize=7.5,linespacing=1.2,labelpad=4)
            records.append(dict(category=category,case=key,stamp=str(selected[j]),global_pair_index=gid,source_pair_index=int(row.source_pair_index),f_idx=int(i),rd_limit=lim,rd_limits=[-600,600],invalid_color="black",figure_style="unified_colors_v2",reference_policies={r.catalog:r.policy for r in pp.itertuples()}))
        for ax,title in zip(axs[0],["RD","Without recovery","With recovery","Reference sectors"]):ax.set_title(title)
        fig.suptitle(f"{year} | {key} | RD: −600 to +600 DN/s",fontsize=11)
        handles=[Line2D([0],[0],color=c,linestyle=ls,label=lab) for c,ls,lab in [("lime","-","Without recovery: union"),("orange","-","With recovery: union"),("black","--","Target envelope"),("#7b2cbf","-","SEEDS"),("#8c510a","-","MVCC"),("yellow","-","CACTus proxy")]]
        fig.legend(handles=handles,loc="outside lower center",ncol=3,fontsize=8,frameon=False)
        name=category[0]+"_"+key.replace(":","_")
        fig.savefig(a.out/(name+".png"),dpi=150,bbox_inches="tight")
        fig.savefig(a.out/(name+".pdf"),bbox_inches="tight")
        plt.close(fig)
        print("Rendered",name,flush=True)
    del masks,rd,valid
pf=a.out/"contact_sheet_provenance.json"
if a.only and pf.exists():records=[r for r in json.loads(pf.read_text()) if r["case"] not in a.only]+records
pf.write_text(json.dumps(records,indent=2)+"\n")
print("QUALITATIVE CONTACT SHEETS: PASS")
