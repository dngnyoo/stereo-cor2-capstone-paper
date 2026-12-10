"""Review candidate observations before choosing a paper illustration.
No scientific outputs are modified; external profile agreement is a screening
criterion, not pixel ground truth or proof of separate physical CMEs.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Rectangle
from matplotlib import patheffects
from cme_pipeline.stages.segmentation.visualization import get_rd_cmap, VMIN_RD, VMAX_RD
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
    admit=load(rec/"recovered_patch_masks_pipeline_b_full_day.npy")
    final=load(seg/"final_pixel_segmentation_union.npy")
    assert rd.shape==valid.shape==final.shape==(len(m),256,256)
    assert own.shape==admit.shape==(len(m),64,64)
    score=pd.read_csv(root/"09_validation/09_validation/data/tables/global_profile_scores.csv")
    score=score.loc[score.bin_deg.eq(2)&score.status.eq("SCORED")&score.profile_region_iou.notna()&score.common_pa_region_iou.notna()].copy()
    assert score.pair_index.is_unique
    score["day"]=score.pair_index.map(lambda k:str(m.iloc[idx[int(k)]].end_time)[:10])
    def expand(x):return np.repeat(np.repeat(x,4,axis=0),4,axis=1)
    records=[]
    for _,r in score.iterrows():
        k=int(r.pair_index);i=idx[k]
        mask=final[i].astype(bool);support=admit[i].astype(bool)
        if not mask.any():continue
        assert not np.any(mask&~expand(support))
        ids=[int(t) for t in np.unique(own[i][support]) if t>0]
        counts={t:int(np.sum(mask&expand((own[i]==t)&support))) for t in ids}
        counts={t:n for t,n in counts.items() if n>0}
        records.append(dict(pair=k,day=r.day,stamp=str(m.iloc[i].end_time),global_iou=float(r.profile_region_iou),common_iou=float(r.common_pa_region_iou),pixels=int(mask.sum()),tracks=len(counts),substantial_tracks=sum(n>=100 for n in counts.values()),track_pixels=str(counts)))
    d=pd.DataFrame(records).sort_values(["global_iou","pair"],ascending=[False,True])
    if d.empty:raise ValueError("No scored candidate masks")
    # Separate lists: good global profile agreement across distinct days,
    # and frames with multiple substantial surviving track-associated regions.
    groups=[("high_agreement",d.drop_duplicates("day").head(8)),
            ("multiple_tracks",d.loc[d.substantial_tracks>=2].drop_duplicates("day").head(8))]
    d.to_csv(a.out/"all_candidates.csv",index=False)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"pdf.fonttype":42})
    for name,rows in groups:
        rows.to_csv(a.out/(name+".csv"),index=False)
        if rows.empty:continue
        from matplotlib.backends.backend_pdf import PdfPages
        with PdfPages(a.out/(name+".pdf")) as pdf:
            for start in range(0,len(rows),2):
                subset=rows.iloc[start:start+2]
                fig,axes=plt.subplots(len(subset),4,figsize=(10,3.5*len(subset)),squeeze=False)
                for j,(_,r) in enumerate(subset.iterrows()):
                    i=idx[int(r.pair)];mask=final[i].astype(bool);support=admit[i].astype(bool)
                    titles=["RD","Filtered patches","Retained track IDs","Final pixels"]
                    for ax,title in zip(axes[j],titles):
                        ax.imshow(np.ma.masked_where(~valid[i].astype(bool)|~np.isfinite(rd[i]),rd[i]),origin="lower",extent=(0,256,0,256),cmap=get_rd_cmap(),vmin=VMIN_RD,vmax=VMAX_RD,interpolation="nearest")
                        ax.set(xlim=(0,256),ylim=(0,256),xticks=[],yticks=[],aspect="equal",title=title)
                    def boxes(ax,grid,color):
                        yy,xx=np.nonzero(grid)
                        ax.add_collection(PatchCollection([Rectangle((4*x,4*y),4,4) for y,x in zip(yy,xx)],facecolor="none",edgecolor=color,linewidth=.65))
                    boxes(axes[j,1],support,"red")
                    for t in np.unique(own[i][support]):
                        if t<=0:continue
                        g=(own[i]==t)&support
                        color=track_color(int(t))
                        boxes(axes[j,2],g,color)
                        yy,xx=np.nonzero(g)
                        axes[j,2].text((xx.mean()+.5)*4,(yy.mean()+.5)*4,f"T{t}",ha="center",va="center",color=color,weight="bold",path_effects=[patheffects.withStroke(linewidth=2,foreground="black")])
                    axes[j,3].contour(mask.astype(float),levels=[.5],origin="lower",extent=(0,256,0,256),colors=["#00FF66"],linewidths=.9)
                    axes[j,0].set_xlabel(f"Pair {r.pair} | {r.stamp[:16]} UTC")
                    axes[j,3].set_xlabel(f"Global IoU {r.global_iou:.3f} | {r.pixels} pixels")
                fig.tight_layout()
                pdf.savefig(fig,dpi=220,bbox_inches="tight")
                plt.close(fig)
        print(name,rows[["pair","stamp","global_iou","tracks","substantial_tracks"]].to_string(index=False))
if __name__=="__main__":main()
