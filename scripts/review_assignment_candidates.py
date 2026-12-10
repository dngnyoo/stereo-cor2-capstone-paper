"""Rank and render every verified two-track shared-component case.
Use fixed RD +/-600 DN/s; rank by the weaker track's positive signal at
the previous and current frames. Prefer cases where both tracks survive
filtering and have final segmented pixels in the shared component.
No scientific data or decisions are modified.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.collections import PatchCollection
from matplotlib.patches import Rectangle
from cme_pipeline.stages.segmentation.visualization import get_rd_cmap
from cme_pipeline.family_colors import track_color

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    root=a.run/"stage_runs"
    pre=root/"01_02_preprocessing_detection/01_preprocessing/data/acquisition/preprocessed"
    tr=root/"03_05_tracking_association_gates/03_tracking/data"
    rec=root/"06_recovery/06_recovery/data/arrays"
    seg=root/"07_segmentation/07_segmentation/data/arrays"
    m=pd.read_csv(pre/"01_rd_manifest.csv")
    tm=pd.read_csv(tr/"tables/live_observation_manifest.csv")
    assert m.pair_index.is_unique and np.array_equal(m.pair_index,tm.pair_index)
    idx=dict(zip(m.pair_index.astype(int),range(len(m))))
    def load(path):return np.load(path,mmap_mode="r",allow_pickle=False)
    rd=load(pre/"north_up_RD_DNs_per_second.npy")
    valid=load(pre/"north_up_pair_valid_masks.npy")
    own=load(tr/"arrays/track_ownership_masks.npy")
    labels=load(tr/"arrays/tracking_input_component_labels.npy")
    admit=load(rec/"recovered_patch_masks_pipeline_b_full_day.npy")
    final=load(seg/"final_pixel_segmentation_union.npy")
    assert rd.shape==valid.shape==final.shape==(len(m),256,256)
    assert own.shape==labels.shape==admit.shape==(len(m),64,64)
    scores=pd.read_csv(tr/"tables/normalized_candidate_scores.csv")
    selected=scores.loc[(scores.direct_overlap_patches>0)&scores.final_ownership_outcome.eq("PARTITIONED")]
    def expand(x):return np.repeat(np.repeat(x,4,axis=0),4,axis=1)
    def positive_p95(i,mask):
        values=rd[i][expand(mask)&valid[i].astype(bool)&np.isfinite(rd[i])]
        return float(np.percentile(np.maximum(values,0),95)) if len(values) else 0.
    rows=[]
    for (pair,cid),g in selected.groupby(["pair_index","component_id"]):
        pair,cid=int(pair),int(cid);i=idx[pair]
        if i==0 or not str(m.iloc[i].end_time).startswith("2010-12"):continue
        comp=labels[i]==cid
        tids=sorted(int(t) for t in g.track_id.unique() if np.any(comp&(own[i]==int(t))) and np.any(comp&(own[i-1]==int(t))))
        if len(tids)!=2 or set(np.unique(own[i][comp]))-set([0]+tids):continue
        if set(tids)=={132,133}:continue
        row=dict(pair=pair,previous_pair=int(m.iloc[i-1].pair_index),stamp=str(m.iloc[i].end_time),component=cid,track_a=tids[0],track_b=tids[1],component_patches=int(comp.sum()))
        for suffix,t in zip(("a","b"),tids):
            cur=comp&(own[i]==t)
            prev=own[i-1]==t
            retained=cur&admit[i].astype(bool)
            pix=final[i].astype(bool)&expand(retained)
            row.update({f"assigned_{suffix}":int(cur.sum()),f"retained_{suffix}":int(retained.sum()),f"pixels_{suffix}":int(pix.sum()),f"rd_p95_prev_{suffix}":positive_p95(i-1,prev),f"rd_p95_current_{suffix}":positive_p95(i,cur)})
        row["both_segmented"]=min(row["pixels_a"],row["pixels_b"])>0
        row["weakest_signal"]=min(row[k] for k in ("rd_p95_prev_a","rd_p95_prev_b","rd_p95_current_a","rd_p95_current_b"))
        row["min_pixels"]=min(row["pixels_a"],row["pixels_b"])
        row["min_assigned"]=min(row["assigned_a"],row["assigned_b"])
        rows.append(row)
    if not rows:raise ValueError("No alternative verified partition cases in this run")
    d=pd.DataFrame(rows).sort_values(["both_segmented","weakest_signal","min_pixels","min_assigned","pair","component"],ascending=[False,False,False,False,True,True])
    d.to_csv(a.out/"ranked_candidates.csv",index=False)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"pdf.fonttype":42})
    with PdfPages(a.out/"assignment_candidates.pdf") as pdf:
        for _,r in d.iterrows():
            i=idx[int(r.pair)];comp=labels[i]==int(r.component);tids=[int(r.track_a),int(r.track_b)]
            fig,axes=plt.subplots(2,4,figsize=(11,6.2))
            # Full FOV in row 1; identical crop in row 2.
            yy,xx=np.nonzero(comp|np.isin(own[i-1],tids))
            side=min(256,max((xx.max()-xx.min()+1)*4,(yy.max()-yy.min()+1)*4)+32)
            x0=float(np.clip((xx.min()+xx.max()+1)*2-side/2,0,256-side))
            y0=float(np.clip((yy.min()+yy.max()+1)*2-side/2,0,256-side))
            for j in range(2):
                for ax,k,title in zip(axes[j],[i-1,i,i,i],["Previous tracks","Shared component","Patch assignment","Final pixels"]):
                    ax.imshow(np.ma.masked_where(~valid[k].astype(bool)|~np.isfinite(rd[k]),rd[k]),origin="lower",extent=(0,256,0,256),cmap=get_rd_cmap(),vmin=-600,vmax=600,interpolation="nearest")
                    ax.set(xlim=(0,256) if j==0 else (x0,x0+side),ylim=(0,256) if j==0 else (y0,y0+side),xticks=[],yticks=[],aspect="equal",title=title)
                def boxes(ax,mask,color):
                    yy,xx=np.nonzero(mask)
                    ax.add_collection(PatchCollection([Rectangle((4*x,4*y),4,4) for y,x in zip(yy,xx)],facecolor="none",edgecolor=color,linewidth=.65))
                boxes(axes[j,1],comp,"red")
                for t in tids:
                    color=track_color(t)
                    boxes(axes[j,0],own[i-1]==t,color)
                    boxes(axes[j,2],comp&(own[i]==t),color)
                    pix=final[i].astype(bool)&expand((own[i]==t)&admit[i].astype(bool))
                    if pix.any():axes[j,3].contour(pix.astype(float),levels=[.5],origin="lower",extent=(0,256,0,256),colors=[color],linewidths=1)
                axes[j,0].set_ylabel("Full FOV" if j==0 else "Common crop")
            fig.legend(handles=[Rectangle((0,0),1,1,fill=False,edgecolor=track_color(t),label=f"T{t}") for t in tids],loc="lower center",ncol=2,frameon=False)
            fig.suptitle(f"Pair {int(r.pair)} | {r.stamp[:16]} UTC | T{tids[0]} / T{tids[1]}\nWeaker positive RD P95: {r.weakest_signal:.1f} DN/s | Assigned: {int(r.assigned_a)}/{int(r.assigned_b)} | Shared-component final pixels: {int(r.pixels_a)}/{int(r.pixels_b)}",fontsize=11)
            fig.tight_layout(rect=(0,.04,1,.90))
            pdf.savefig(fig,dpi=220)
            plt.close(fig)
    print(d[["pair","track_a","track_b","both_segmented","weakest_signal","pixels_a","pixels_b"]].to_string(index=False))
if __name__=="__main__":main()
