"""Build empirical method figures from frozen E08 outputs, without rerunning research stages.
Only archived arrays are displayed; no inferred coarse activation or intermediate pixel cores.
"""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch, Rectangle
from matplotlib.collections import PatchCollection, LineCollection
from matplotlib import patheffects
from cme_pipeline.stages.segmentation.visualization import get_rd_cmap, VMIN_RD, VMAX_RD
from cme_pipeline.family_colors import track_color
from cme_pipeline.live_detection import _smooth_and_z, _scores, _pure_hierarchy
from cme_pipeline.p16_spatial_diagnostics import spatial_metrics
import numpy as np
import pandas as pd

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--pair",type=int,choices=[288,459],default=288)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    root=a.run/"stage_runs"
    pre=root/"01_02_preprocessing_detection/01_preprocessing/data/acquisition/preprocessed"
    det=root/"01_02_preprocessing_detection/02_detection/data"
    tr=root/"03_05_tracking_association_gates/03_tracking/data"
    rec=root/"06_recovery/06_recovery/data/arrays"
    seg=root/"07_segmentation/07_segmentation/data/arrays"
    paths={
        "rd":pre/"north_up_RD_DNs_per_second.npy",
        "valid":pre/"north_up_pair_valid_masks.npy",
        "manifest":pre/"01_rd_manifest.csv",
        "tracking_manifest":tr/"tables/live_observation_manifest.csv",
        "raw":det/"raw/patch_state_p04.npy",
        "raw_summary":det/"raw/frame_detection_summary.csv",
        "qc":det/"qc/patch_state_p04.npy",
        "input":tr/"arrays/tracking_input_activation_p04.npy",
        "labels":tr/"arrays/tracking_input_component_labels.npy",
        "owners":tr/"arrays/track_ownership_masks.npy",
        "admitted":rec/"recovered_patch_masks_pipeline_b_full_day.npy",
        "final":seg/"final_pixel_segmentation_union.npy",
        "scores":tr/"tables/normalized_candidate_scores.csv",
        "qc_metrics":det/"p16_spatial_diagnostics/p16_spatial_metrics.csv",
        "qc_decisions":det/"qc/normalized_qc_decisions.csv",
    }
    arrays={k:np.load(v,mmap_mode="r",allow_pickle=False) for k,v in paths.items() if v.suffix==".npy"}
    m=pd.read_csv(paths["manifest"])
    tm=pd.read_csv(paths["tracking_manifest"])
    if not m.pair_index.is_unique or not np.array_equal(m.pair_index,tm.pair_index):
        raise ValueError("Manifest order mismatch")
    index={int(pair):i for i,pair in enumerate(m.pair_index)}
    for k,v in arrays.items():
        side=256 if k in ("rd","valid","final") else 64
        if v.shape!=(len(m),side,side):
            raise ValueError((k,v.shape))
    def ts(i):
        return pd.to_datetime(m.iloc[i].end_time,utc=True).strftime("%Y-%m-%d %H:%M UTC")
    def expand(x):
        return np.repeat(np.repeat(x,4,axis=0),4,axis=1)
    summary=pd.read_csv(paths["raw_summary"])
    if not np.array_equal(summary.pair_index,m.pair_index):
        raise ValueError("Raw detection summary order mismatch")
    if not pd.to_datetime(summary.end_time,utc=True,format="mixed").eq(pd.to_datetime(m.end_time,utc=True,format="mixed")).all():
        raise ValueError("Raw detection timestamps differ")
    def replay(i):
        row=summary.iloc[i]
        if row.detector!="d4" or row.denoiser!="gaussian" or row.score_mode!="abs":
            raise ValueError("Unexpected detector configuration")
        rd=np.asarray(arrays["rd"][i],dtype=np.float64)
        valid=np.asarray(arrays["valid"][i],dtype=bool)
        z,_,mean,std=_smooth_and_z(rd,valid,denoiser="gaussian")
        if z is None: raise ValueError("Missing standardized image")
        np.testing.assert_allclose([mean,std],[row.frame_z_mean,row.frame_z_std],rtol=1e-9,atol=1e-9)
        scores={}; eligible={}
        for size in (16,8,4):
            scores[size],eligible[size]=_scores(z,valid,size,score_mode="abs")
        flat={size:eligible[size]&(scores[size]>float(row[f"T24_p{size:02d}"])) for size in (16,8,4)}
        pre=_pure_hierarchy(flat)
        fraction=float(pre[4].sum()/eligible[4].sum())
        np.testing.assert_allclose(fraction,row.active_fraction_pre,rtol=0,atol=1e-12)
        post=None
        if row.status=="VALID":
            post=eligible[4]&(scores[4]>float(row.effective_threshold_p04))&np.repeat(np.repeat(pre[8],2,axis=0),2,axis=1)
            if not np.array_equal(post,arrays["raw"][i]==1):
                raise ValueError("Replayed final activation differs from raw archived state")
        elif row.status=="GLOBAL_ACTIVATION":
            if fraction<.70 or not np.all(arrays["raw"][i]==-1):
                raise ValueError("Global rejection mismatch")
        else: raise ValueError("Unexpected raw status "+str(row.status))
        return pre,post,fraction
    def limit(indices):
        return float(VMAX_RD)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"pdf.fonttype":42})
    teal="#00FF66"; orange="#ff0000"; blue="#00e5ff"
    def boxes(ax,mask,color,grid=False):
        mask=np.asarray(mask,dtype=bool)
        size=256//mask.shape[0]
        if grid:
            edges=np.arange(0,257,size)
            lines=[[(x,0),(x,256)] for x in edges]+[[(0,y),(256,y)] for y in edges]
            ax.add_collection(LineCollection(lines,colors="black",linewidths=.12,alpha=.12,zorder=2))
        yy,xx=np.nonzero(mask)
        if len(xx):
            ax.add_collection(PatchCollection([Rectangle((x*size,y*size),size,size) for y,x in zip(yy,xx)],facecolor="none",edgecolor=color,linewidth=.58 if size==4 else .8,zorder=4))
    def track_labels(ax,owner,layers):
        for mask,color,_ in layers:
            mask=np.asarray(mask,dtype=bool)
            if mask.shape!=(64,64) or not mask.any():continue
            tids=np.unique(owner[mask]);tids=tids[tids>0]
            if len(tids)!=1:continue
            yy,xx=np.nonzero(mask)
            ax.text((xx.mean()+.5)*4,(yy.mean()+.5)*4,f"T{int(tids[0])}",color=color,fontsize=8,weight="bold",ha="center",va="center",zorder=9,path_effects=[patheffects.withStroke(linewidth=2,foreground="black")])
    def panel(ax,i,L,title,layers=(),tracks=False):
        rd=np.asarray(arrays["rd"][i],dtype=float)
        valid=arrays["valid"][i].astype(bool)&np.isfinite(rd)
        ax.imshow(np.ma.masked_where(~valid,rd),origin="lower",extent=(0,256,0,256),cmap=get_rd_cmap(),vmin=VMIN_RD,vmax=VMAX_RD,interpolation="nearest")
        grid_drawn=False
        for mask,color,alpha in layers:
            mask=np.asarray(mask,dtype=bool)
            if mask.shape==(256,256):
                if mask.any(): ax.contour(mask.astype(float),levels=[.5],origin="lower",extent=(0,256,0,256),colors=[color],linewidths=.8,zorder=5)
            else:
                boxes(ax,mask,color,grid=not grid_drawn)
                grid_drawn=True
        if tracks: track_labels(ax,arrays["owners"][i],layers)
        ax.set_title(title,fontsize=9,pad=5)
        ax.set(xlim=(0,256),ylim=(0,256),aspect="equal",xticks=[],yticks=[])
        for spine in ax.spines.values(): spine.set_visible(False)
    def save(fig,name):
        fig.savefig(a.out/(name+".pdf"),bbox_inches="tight",dpi=240,pad_inches=.05)
        plt.close(fig)
    audit={}
    # Frozen representative observation previously used in the paper.
    i=index[a.pair]; L=limit([i])
    raw=arrays["raw"][i]>0; qc=arrays["qc"][i]>0
    inp=arrays["input"][i]>0; own=arrays["owners"][i]
    admitted=arrays["admitted"][i].astype(bool); final=arrays["final"][i].astype(bool)
    if np.any(final & ~expand(admitted)):
        raise ValueError("Final pixels outside admitted patches")
    counts=[int(qc.sum()),int((own>0).sum()),int(admitted.sum()),int(final.sum())]
    if a.pair==459 and counts!=[160,158,158,1741]:
        raise ValueError(("Unexpected frozen benchmark counts",counts))
    if a.pair==288:
        if counts[3]!=1406 or np.any(final & ~expand((own==46)&admitted)):
            raise ValueError(("Selected candidate differs from reviewed T46 mask",counts))
    if np.any(admitted & ~(own>0)) or np.any((own>0)&~inp) or np.any(inp&~qc):
        raise ValueError("Unexpected stage support relationship")
    ids=[int(x) for x in np.unique(own) if x>0]
    cmap=plt.get_cmap("tab20")
    colors={tid:track_color(tid) for tid in ids}
    # Compact image-based pipeline overview; archived stages, no toy masks.
    fig,axes=plt.subplots(1,5,figsize=(10,2.65))
    specs=[
        ("(a) Running difference",[]),
        ("(b) Patch detection",[(qc,"red",.58)]),
        ("(c) Patch tracking",[(own==tid,colors[tid],.8) for tid in ids]),
        ("(d) Track filtering",[(admitted,"red",.58)]),
        ("(e) Pixel segmentation",[(final,teal,.8)]),
    ]
    for ax,(title,layers) in zip(axes,specs):panel(ax,i,L,title,layers,tracks="tracking" in title)
    fig.subplots_adjust(left=.01,right=.99,top=.84,bottom=.16,wspace=.05)
    fig.text(.5,.045,ts(i)+f"  |  Pair {a.pair}  |  RD range: +/- {L:.1f} DN/s",ha="center",fontsize=9)
    save(fig,"processing_pipeline")
    pre_maps,post,fraction=replay(i)
    fig,axes=plt.subplots(2,3,figsize=(7.5,5.2))
    specs=[("(a) RD",[]),("(b) P16",[(pre_maps[16],"red",1)]),("(c) P08",[(pre_maps[8],"red",1)]),("(d) Preliminary P04",[(pre_maps[4],"red",1)]),("(e) Final P04",[(post,"red",1)]),("(f) Tracking input",[(inp,"red",1)])]
    for ax,(title,layers) in zip(axes.flat,specs):panel(ax,i,L,title,layers)
    fig.subplots_adjust(top=.92,bottom=.11,wspace=.06,hspace=.15)
    fig.text(.5,.035,ts(i)+"  |  Red boxes: active patches  |  RD: -600 to +600 DN/s",ha="center",fontsize=8)
    save(fig,"observed_patch_detection")
    # Segmentation: show only archived admitted and final masks, not fabricated cores.
    fig,axes=plt.subplots(1,3,figsize=(7.2,2.65))
    for ax,title,layers in zip(axes,["(a) Running difference","(b) Filtered patches","(c) Final pixels"],[[],[(admitted,"red",.55)],[(final,teal,.85)]]):
        panel(ax,i,L,title,layers)
    fig.subplots_adjust(top=.85,bottom=.16,wspace=.06)
    fig.text(.5,.045,ts(i)+"  |  %d patches; %d final pixels"%(admitted.sum(),final.sum()),ha="center",fontsize=9)
    save(fig,"observed_pixel_segmentation")
    audit["representative"]={"pair":a.pair,"timestamp":ts(i),"counts":counts,"rd_limit":L,"tracking_input":int(inp.sum()),"final_track_ids":[int(t) for t in np.unique(own[admitted]) if t>0],"preliminary_active_fraction":fraction,"activation_counts":{str(k):int(v.sum()) for k,v in pre_maps.items()}}
    # Join actual QC decisions and metrics. Select median-ranked activity examples.
    q=pd.read_csv(paths["qc_metrics"]).merge(pd.read_csv(paths["qc_decisions"]),on="pair_index",validate="one_to_one",suffixes=("","_decision"))
    if not pd.to_datetime(q.end_time,utc=True,format="mixed").eq(pd.to_datetime(q.end_time_decision,utc=True,format="mixed")).all():
        raise ValueError("QC timestamps differ")
    q=q.loc[pd.to_datetime(q.end_time,utc=True,format="mixed").dt.strftime("%Y%m").eq("201012")].copy()
    if not np.allclose(q.p16_normalized_weighted_tile_variance,q.normalized_variance,equal_nan=True):
        raise ValueError("QC variance mismatch")
    def choose(rows,key):
        rows=rows.loc[np.isfinite(rows[key])].sort_values([key,"pair_index"])
        if rows.empty: raise ValueError("No QC examples: "+key)
        return rows.iloc[(len(rows)-1)//2]
    qc_examples=[
        ("Valid",q.loc[q.pair_index.eq(a.pair)&q.qc_status.eq("VALID")].iloc[0]),
        ("Global activation",choose(q.loc[q.original_status.eq("GLOBAL_ACTIVATION")],"p16_active_fraction")),
        ("Spatial QC rejection",choose(q.loc[q.original_status.eq("VALID") & q.normalized_variance.lt(1.5)],"normalized_variance")),
    ]
    indices=[index[int(r.pair_index)] for _,r in qc_examples]
    Lq=limit(indices)
    fig,axes=plt.subplots(3,3,figsize=(7.4,8.0))
    qa=[]; tile_maps=[]
    for j,((name,r),k) in enumerate(zip(qc_examples,indices)):
        pre_maps,post,fraction=replay(k)
        v=float(r.normalized_variance)
        panel(axes[0,j],k,Lq,name)
        axes[0,j].set_xlabel(ts(k),fontsize=8)
        panel(axes[1,j],k,Lq,"Preliminary P04",[(pre_maps[4],"red",1)])
        axes[1,j].set_xlabel("g = %.1f%% %s 70%%"%(100*fraction,">=" if j==1 else "<"),fontsize=8)
        z,_,_,_=_smooth_and_z(np.asarray(arrays["rd"][k],dtype=np.float64),np.asarray(arrays["valid"][k],dtype=bool),denoiser="gaussian")
        score,eligible=_scores(z,np.asarray(arrays["valid"][k],dtype=bool),16,score_mode="abs")
        metrics,accepted,active,_,clipped=spatial_metrics(score,eligible,float(summary.iloc[k].T24_p16),tile_size=4)
        np.testing.assert_allclose(metrics["p16_normalized_weighted_tile_variance"],v,rtol=1e-9,atol=1e-12)
        tiles=np.full((4,4),np.nan)
        for y in range(4):
            for x in range(4):
                region=np.s_[4*y:4*y+4,4*x:4*x+4]
                valid_tile=accepted[region]
                if valid_tile.sum()>=4: tiles[y,x]=clipped[region][valid_tile].mean()
        finite=tiles[np.isfinite(tiles)]
        np.testing.assert_allclose(np.var(finite)/np.mean(finite)**2,v,rtol=1e-9,atol=1e-12)
        tile_maps.append(tiles)
        qa.append({"pair":int(r.pair_index),"timestamp":ts(k),"status":str(r.qc_status),"variance":v,"preliminary_active_fraction":fraction,"preliminary_p04_count":int(pre_maps[4].sum()),"p16_count":int(active.sum()),"tile_means":[[float(t) if np.isfinite(t) else None for t in row] for row in tiles],"raw_active_patches":int((arrays["raw"][k]>0).sum())})
    # Relative tile means retain exactly the spatial QC statistic (variance
    # of mean-normalized tiles); compare the two evaluated cases on one scale.
    relative=[t/np.nanmean(t) for t in tile_maps]
    vmax=max(np.nanmax(relative[0]),np.nanmax(relative[2]))
    cm=plt.get_cmap("YlOrBr").copy();cm.set_bad("#cccccc")
    for j in (0,2):
        ax=axes[2,j]
        im=ax.imshow(relative[j],origin="lower",extent=(0,256,0,256),cmap=cm,vmin=0,vmax=vmax,interpolation="nearest")
        ax.set_title("Relative tile weight")
        ax.set(xticks=[],yticks=[],aspect="equal")
        for edge in range(0,257,64):
            ax.axhline(edge,color="white",lw=.7);ax.axvline(edge,color="white",lw=.7)
        ax.set(xlim=(0,256),ylim=(0,256))
        for y in range(4):
            for x in range(4):
                v=relative[j][y,x]
                if np.isfinite(v):
                    ax.text(32+64*x,32+64*y,f"{v:.1f}",ha="center",va="center",fontsize=8,color="white" if v>vmax*.65 else "black")
        ax.set_xlabel("Q = %.3f %s 1.5"%(qa[j]["variance"],">=" if j==0 else "<"),fontsize=8)
    axes[2,1].axis("off")
    axes[2,1].text(.5,.55,"Spatial QC not applied\n(already rejected)",ha="center",va="center",transform=axes[2,1].transAxes,fontsize=9)
    cax=fig.add_axes([.37,.065,.26,.016])
    fig.colorbar(im,cax=cax,orientation="horizontal",label="Tile excess / frame mean")
    fig.subplots_adjust(wspace=.08,hspace=.30,bottom=.14,top=.95)
    fig.text(.5,.01,"Red boxes: preliminary activation | RD: -600 to +600 DN/s | Gray tiles: ineligible",ha="center",fontsize=8)
    save(fig,"observed_frame_qc")
    audit["qc_examples"]=qa
    audit["qc_rd_limit"]=Lq
    audit["qc_selection"]=f"Valid representative pair {a.pair}; rejected examples retained from v2. Tile means verified against archived Q."
    # Require actual direct-overlap partition decisions and final assigned patches.
    scores=pd.read_csv(paths["scores"])
    selected=scores.loc[(scores.direct_overlap_patches>0)&scores.final_ownership_outcome.eq("PARTITIONED")]
    candidates=[]
    for (pair,cid),g in selected.groupby(["pair_index","component_id"]):
        pair=int(pair);cid=int(cid);k=index[pair]
        if k==0 or not ts(k).startswith("2010-12"): continue
        comp=arrays["labels"][k]==cid
        if not comp.any(): continue
        cur=arrays["owners"][k];prev=arrays["owners"][k-1]
        tids=sorted(int(t) for t in g.track_id.unique() if np.any(comp&(cur==int(t))) and np.any(comp&(prev==int(t))))
        if len(tids)!=2: continue
        # Verify direct contact in immediately preceding observation, and exclude other owners.
        if set(np.unique(cur[comp]))-set([0]+tids): continue
        n=[int(np.sum(comp&(cur==t))) for t in tids]
        candidates.append((min(n),sum(n),pair,cid,tids))
    if not candidates:
        raise ValueError("No verified two-track partition example; do not substitute a toy figure.")
    _,_,pair,cid,tids=sorted(candidates,key=lambda x:(-x[0],-x[1],x[2],x[3]))[0]
    k=index[pair];comp=arrays["labels"][k]==cid
    cur=arrays["owners"][k];prev=arrays["owners"][k-1]
    Lt=limit([k-1,k])
    fig,axes=plt.subplots(1,3,figsize=(7.4,3.0))
    cols=[track_color(t) for t in tids]
    panel(axes[0],k-1,Lt,"(a) Previous tracks",[(prev==t,c,.8) for t,c in zip(tids,cols)],tracks=False)
    panel(axes[1],k,Lt,"(b) Shared component",[(comp,"red",.7)])
    panel(axes[2],k,Lt,"(c) Final patch assignment",[(comp&(cur==t),c,.85) for t,c in zip(tids,cols)],tracks=False)
    yy,xx=np.nonzero(comp|np.isin(prev,tids))
    # Common square crop includes all prior and shared patches plus margin.
    side=min(256,max((xx.max()-xx.min()+1)*4,(yy.max()-yy.min()+1)*4)+32)
    x0=float(np.clip((xx.min()+xx.max()+1)*2-side/2,0,256-side))
    y0=float(np.clip((yy.min()+yy.max()+1)*2-side/2,0,256-side))
    for ax,j in zip(axes,[k-1,k,k]):
        ax.set(xlim=(x0,x0+side),ylim=(y0,y0+side))
        ax.set_xlabel(ts(j),fontsize=8)
    for ax,owner,region in [(axes[0],prev,np.ones_like(comp,bool)),(axes[2],cur,comp)]:
        for ordinal,(tid,color) in enumerate(zip(tids,cols)):
            yy,xx=np.nonzero((owner==tid)&region)
            ax.annotate(f"T{tid}",xy=((xx.mean()+.5)*4,(yy.mean()+.5)*4),
                        xycoords="data",xytext=(.05 if ordinal==0 else .95,.96),
                        textcoords="axes fraction",ha="left" if ordinal==0 else "right",va="top",
                        fontsize=8,weight="bold",color=color,
                        bbox=dict(facecolor="white",edgecolor=color,boxstyle="round,pad=.15"),
                        arrowprops=dict(arrowstyle="-",color=color,lw=.9),zorder=12)
    fig.legend(handles=[Patch(facecolor=c,label="Track %d"%t) for t,c in zip(tids,cols)],loc="lower center",ncol=2,frameon=False,bbox_to_anchor=(.5,.015))
    fig.subplots_adjust(top=.87,bottom=.23,wspace=.08)
    save(fig,"observed_patch_assignment")
    audit["assignment"]={"previous_pair":int(m.iloc[k-1].pair_index),"pair":pair,"timestamp":ts(k),"component_id":cid,"tracks":tids,"component_patches":int(comp.sum()),"assigned_patches":[int(np.sum(comp&(cur==t))) for t in tids],"rd_limit":Lt,"eligible_examples":len(candidates),"crop_xy_side":[x0,y0,float(side)]}
    sources={}
    for name,path in paths.items():
        with path.open("rb") as f: sources[name]={"path":str(path.resolve()),"sha256":hashlib.file_digest(f,"sha256").hexdigest()}
    audit["sources"]=sources
    audit["limitations"]=["P16/P08 and preliminary P04 replay use original detector helpers and saved thresholds; preliminary fractions and available final P04 masks are verified against archive.","Intermediate segmentation cores not rendered.","Assignment shows final stored ownership, not the intermediate partition before fragment removal."]
    (a.out/"empirical_method_figure_sources.json").write_text(json.dumps(audit,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in audit.items() if k!="sources"},indent=2,allow_nan=False))

if __name__=="__main__":
    main()
