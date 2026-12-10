"""Generate selected October 2011 figures from frozen E05/E07 arrays. No science stages are rerun."""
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
    p.add_argument("--upstream",type=Path,required=True)
    p.add_argument("--recovery",type=Path,required=True)
    p.add_argument("--segmentation",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--pair",type=int,default=1617)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    def unique(root,name,part=None):
        hits=[p for p in root.rglob(name) if part is None or part in p.parts]
        if len(hits)!=1: raise ValueError(f"Expected unique {name} ({part}): {hits}")
        return hits[0]
    u=a.upstream
    finals=sorted(a.segmentation.rglob("final_pixel_segmentation_union.npy"))
    if not finals: raise ValueError("Missing final segmentation")
    for p in finals[1:]:
        first=np.load(finals[0],mmap_mode="r")
        other=np.load(p,mmap_mode="r")
        if first.shape!=other.shape or not all(np.array_equal(x,y) for x,y in zip(first,other)):
            raise ValueError("Conflicting final unions")
    paths={
        "rd":unique(u,"north_up_RD_DNs_per_second.npy"),
        "valid":unique(u,"north_up_pair_valid_masks.npy"),
        "manifest":unique(u,"01_rd_manifest.csv"),
        "tracking_manifest":unique(u,"live_observation_manifest.csv"),
        "raw":unique(u,"patch_state_p04.npy","raw"),
        "raw_summary":unique(u,"frame_detection_summary.csv","raw"),
        "qc":unique(u,"patch_state_p04.npy","qc"),
        "input":unique(u,"tracking_input_activation_p04.npy"),
        "labels":unique(u,"tracking_input_component_labels.npy"),
        "owners":unique(u,"track_ownership_masks.npy"),
        "admitted":unique(a.recovery,"recovered_patch_masks_pipeline_b_full_day.npy"),
        "final":finals[0],
        "scores":unique(u,"normalized_candidate_scores.csv"),
        "qc_metrics":unique(u,"p16_spatial_metrics.csv"),
        "qc_decisions":unique(u,"normalized_qc_decisions.csv"),
    }
    arrays={k:np.load(v,mmap_mode="r",allow_pickle=False) for k,v in paths.items() if v.suffix==".npy"}
    m=pd.read_csv(paths["manifest"])
    tm=pd.read_csv(paths["tracking_manifest"])
    if not m.pair_index.is_unique or not np.array_equal(m.pair_index,tm.pair_index):
        raise ValueError("Manifest order mismatch")
    if not pd.to_datetime(m.end_time,utc=True,format="mixed").eq(pd.to_datetime(tm.end_time,utc=True,format="mixed")).all(): raise ValueError("Tracking timestamps differ")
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
    def boxes(ax,mask,color,grid=False,linewidth=None):
        mask=np.asarray(mask,dtype=bool)
        size=256//mask.shape[0]
        if grid:
            edges=np.arange(0,257,size)
            lines=[[(x,0),(x,256)] for x in edges]+[[(0,y),(256,y)] for y in edges]
            ax.add_collection(LineCollection(lines,colors="black",linewidths=.12,alpha=.12,zorder=2))
        yy,xx=np.nonzero(mask)
        if len(xx):
            ax.add_collection(PatchCollection([Rectangle((x*size,y*size),size,size) for y,x in zip(yy,xx)],facecolor="none",edgecolor=color,linewidth=linewidth if linewidth is not None else (.58 if size==4 else .8),zorder=4))
    def track_labels(ax,owner,layers):
        for mask,color,_ in layers:
            mask=np.asarray(mask,dtype=bool)
            if mask.shape!=(64,64) or not mask.any():continue
            tids=np.unique(owner[mask]);tids=tids[tids>0]
            if len(tids)!=1:continue
            yy,xx=np.nonzero(mask)
            cx,cy=(xx.mean()+.5)*4,(yy.mean()+.5)*4
            dx,dy=cx-128,cy-128
            norm=max(np.hypot(dx,dy),1.)
            tx,ty=np.clip([cx+48*dx/norm,cy+48*dy/norm],25,231)
            ax.annotate(f"T{int(tids[0])}",xy=(cx,cy),xytext=(tx,ty),color=color,fontsize=8,weight="bold",ha="center",va="center",zorder=9,arrowprops=dict(arrowstyle="-",color=color,lw=.85,shrinkA=3,shrinkB=3),path_effects=[patheffects.withStroke(linewidth=1.5,foreground="black")])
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
        fig.savefig(a.out/(name+".png"),bbox_inches="tight",dpi=180,pad_inches=.05)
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
    tids=(405,406)
    if a.pair==1617 and not ts(i).startswith("2011-10-05 04:54"): raise ValueError("Unexpected selected observation")
    for k in (i-1,i,i+1):
        for t in tids:
            pix=arrays["final"][k].astype(bool)&expand((arrays["owners"][k]==t)&arrays["admitted"][k].astype(bool))
            if pix.sum()<152: raise ValueError("Selected sequence differs from reviewed shortlist")
    if np.any(admitted & ~(own>0)) or np.any((own>0)&~inp) or np.any(inp&~qc):
        raise ValueError("Unexpected stage support relationship")
    ids=[int(x) for x in np.unique(own) if x>0]
    cmap=plt.get_cmap("tab20")
    colors={tid:track_color(tid) for tid in ids}
    # Compact image-based pipeline overview; archived stages, no toy masks.
    fig,axes=plt.subplots(2,3,figsize=(7.5,5.3))
    specs=[
        ("(a) Running difference",[]),
        ("(b) Patch detection",[(qc,"red",.58)]),
        ("(c) Patch tracking",[(own==tid,colors[tid],.8) for tid in ids]),
        ("(d) Track filtering",[(admitted,"red",.58)]),
        ("(e) Pixel segmentation",[(final&expand(own==tid),colors[tid],.8) for tid in ids]),
    ]
    for ax,(title,layers) in zip(axes.flat,specs):panel(ax,i,L,title,layers,tracks="tracking" in title)
    axes.flat[5].axis("off")
    axes.flat[5].text(.5,.5,"Catalog measurements\n\nExternal catalog comparison",ha="center",va="center",transform=axes.flat[5].transAxes)
    fig.subplots_adjust(left=.02,right=.98,top=.92,bottom=.11,wspace=.07,hspace=.15)
    fig.text(.5,.045,ts(i)+f"  |  Pair {a.pair}  |  RD range: +/- {L:.1f} DN/s",ha="center",fontsize=9)
    save(fig,"processing_pipeline")
    pre_maps,post,fraction=replay(i)
    fig,axes=plt.subplots(2,3,figsize=(7.5,5.2))
    specs=[("(a) RD",[]),("(b) P16",[(pre_maps[16],"red",1)]),("(c) P08",[(pre_maps[8],"red",1)]),("(d) Preliminary P04",[(pre_maps[4],"red",1)]),("(e) Final P04",[(post,"red",1)]),("(f) Tracking input",[(inp,"red",1)])]
    for ax,(title,layers) in zip(axes.flat,specs):
        panel(ax,i,L,title,layers)
        if layers:
            ax.set_xlabel(f"{np.count_nonzero(layers[0][0])} patches",fontsize=8)
    fig.subplots_adjust(top=.92,bottom=.13,wspace=.06,hspace=.30)
    fig.text(.5,.035,ts(i)+"  |  Red boxes: active patches  |  RD: -600 to +600 DN/s",ha="center",fontsize=8)
    save(fig,"observed_patch_detection")
    # Segmentation: show only archived admitted and final masks, not fabricated cores.
    fig,axes=plt.subplots(1,3,figsize=(7.2,2.65))
    for ax,title,layers in zip(axes,["(a) Running difference","(b) Filtered patches","(c) Final pixels"],[[],[(admitted,"red",.55)],[(final&expand(own==tid),colors[tid],.85) for tid in ids]]):
        panel(ax,i,L,title,layers)
    fig.subplots_adjust(top=.85,bottom=.16,wspace=.06)
    fig.text(.5,.045,ts(i)+"  |  %d patches; %d final pixels"%(admitted.sum(),final.sum()),ha="center",fontsize=9)
    save(fig,"observed_pixel_segmentation")
    audit["representative"]={"pair":a.pair,"timestamp":ts(i),"counts":counts,"rd_limit":L,"tracking_input":int(inp.sum()),"final_track_ids":[int(t) for t in np.unique(own[admitted]) if t>0],"preliminary_active_fraction":fraction,"activation_counts":{str(k):int(v.sum()) for k,v in pre_maps.items()}}
    # Join actual QC decisions and metrics. Select median-ranked activity examples.
    q=pd.read_csv(paths["qc_metrics"]).merge(pd.read_csv(paths["qc_decisions"]),on="pair_index",validate="one_to_one",suffixes=("","_decision"))
    if not pd.to_datetime(q.end_time,utc=True,format="mixed").eq(pd.to_datetime(q.end_time_decision,utc=True,format="mixed")).all():
        raise ValueError("QC timestamps differ")
    q=q.loc[pd.to_datetime(q.end_time,utc=True,format="mixed").dt.strftime("%Y%m").isin(["201109","201110","201111"])].copy()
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
        panel(axes[1,j],k,Lq,"")
        boxes(axes[1,j],pre_maps[4],"red",grid=False,linewidth=.22 if j==1 else .48)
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
        ax.set_title("")
        ax.set(xticks=[],yticks=[],aspect="equal")
        for edge in range(0,257,64):
            ax.axhline(edge,color="white",lw=.7);ax.axvline(edge,color="white",lw=.7)
        ax.set(xlim=(0,256),ylim=(0,256))
        for spine in ax.spines.values(): spine.set_visible(False)
        ax.set_xlabel(r"$Q$ = %.3f %s 1.5"%(qa[j]["variance"],"≥" if j==0 else "<"),fontsize=9)
    axes[2,1].axis("off")
    axes[2,1].text(.5,.55,"Not evaluated",ha="center",va="center",transform=axes[2,1].transAxes,fontsize=10,color="#555555")
    axes[2,1].text(.5,.45,"Early global rejection",ha="center",va="center",transform=axes[2,1].transAxes,fontsize=8,color="#555555")
    fig.subplots_adjust(left=.13,right=.985,wspace=.09,hspace=.30,bottom=.20,top=.94)
    for row,label in enumerate(("Running difference","Preliminary P04","Relative tile weight")):
        pos=axes[row,0].get_position()
        fig.text(.038,(pos.y0+pos.y1)/2,label,rotation=90,ha="center",va="center",fontsize=9,weight="medium")
    for j,(label,color) in enumerate((("ACCEPTED","#23744b"),("REJECTED","#a83232"),("REJECTED","#a83232"))):
        pos=axes[2,j].get_position()
        fig.text((pos.x0+pos.x1)/2,.147,label,ha="center",va="center",fontsize=9,weight="bold",color=color)
    cax=fig.add_axes([.38,.092,.35,.014])
    cb=fig.colorbar(im,cax=cax,orientation="horizontal")
    cb.set_label("Tile excess / frame mean",fontsize=8,labelpad=3)
    cb.ax.tick_params(labelsize=8,length=2)
    fig.text(.55,.015,"Red outlines: active P04 patches  |  RD: ±600 DN/s  |  Gray: ineligible tiles",ha="center",fontsize=8)
    save(fig,"observed_frame_qc")
    audit["qc_examples"]=qa
    audit["qc_rd_limit"]=Lq
    audit["qc_selection"]=f"Valid representative pair {a.pair}; rejected examples selected from the three-month evaluation. Tile means verified against archived Q."
    # Show actual temporal tracking; do not imply a shared-component contest.
    fig,axes=plt.subplots(3,3,figsize=(7.5,7.7))
    sequence=[]
    for row,k in enumerate((i-1,i,i+1)):
        owner=arrays["owners"][k]
        support=arrays["admitted"][k].astype(bool)
        final_k=arrays["final"][k].astype(bool)
        if np.any(final_k&~expand(support)) or np.any(support&~(owner>0)):
            raise ValueError("Sequence mask containment failed")
        panel(axes[row,0],k,L,"Running difference")
        panel(axes[row,1],k,L,"Tracked patches",[(owner==t,track_color(t),1) for t in tids],tracks=True)
        pixels=[final_k&expand((owner==t)&support) for t in tids]
        panel(axes[row,2],k,L,"Final pixels",[(p,track_color(t),1) for p,t in zip(pixels,tids)])
        axes[row,0].set_xlabel(ts(k),fontsize=8)
        axes[row,2].set_xlabel(" / ".join(f"T{t}: {p.sum()} px" for p,t in zip(pixels,tids)),fontsize=8)
        sequence.append({"pair":int(m.iloc[k].pair_index),"timestamp":ts(k),"tracks":[{"id":t,"patches":int((owner==t).sum()),"retained":int(((owner==t)&support).sum()),"pixels":int(p.sum())} for t,p in zip(tids,pixels)]})
    fig.legend(handles=[Patch(facecolor="none",edgecolor=track_color(t),label=f"T{t}") for t in tids],loc="lower center",ncol=2,frameon=False)
    fig.subplots_adjust(top=.95,bottom=.08,wspace=.08,hspace=.28)
    save(fig,"observed_patch_tracking")
    audit["tracking_sequence"]=sequence
    sources={}
    for name,path in paths.items():
        with path.open("rb") as f: sources[name]={"path":str(path.resolve()),"sha256":hashlib.file_digest(f,"sha256").hexdigest()}
    audit["sources"]=sources
    audit["limitations"]=["P16/P08 and preliminary P04 replay use original detector helpers and saved thresholds; preliminary fractions and available final P04 masks are verified against archive.","Intermediate segmentation cores not rendered.","Tracking sequence shows two observed identities; no claim of shared-component competition."]
    (a.out/"empirical_method_figure_sources.json").write_text(json.dumps(audit,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in audit.items() if k!="sources"},indent=2,allow_nan=False))

if __name__=="__main__":
    main()
