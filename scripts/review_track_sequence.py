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
    qc=load(root/"01_02_preprocessing_detection/02_detection/data/qc/patch_state_p04.npy")
    assert qc.shape==own.shape
    tids=(132,133)
    def expand(x):return np.repeat(np.repeat(x,4,axis=0),4,axis=1)
    active=np.flatnonzero(np.isin(own,tids).any(axis=(1,2)))
    if not len(active):raise ValueError("No observed target tracks")
    indices=range(max(0,active[0]-1),min(len(m),active[-1]+2))
    records=[]
    for i in indices:
        row={"pair":int(m.iloc[i].pair_index),"stamp":str(m.iloc[i].end_time)}
        for t in tids:
            tracked=own[i]==t
            retained=tracked&admit[i].astype(bool)
            pixels=final[i].astype(bool)&expand(retained)
            row.update({f"T{t}_tracked":int(tracked.sum()),f"T{t}_retained":int(retained.sum()),f"T{t}_pixels":int(pixels.sum())})
        records.append(row)
    d=pd.DataFrame(records)
    d.to_csv(a.out/"track_sequence.csv",index=False)
    # Identity association and unchanged recovery permit restricting the
    # archived global segmentation to each retained track's patch support.
    # Export matching catalog rows for independent review.
    cat=pd.read_csv(root/"08_catalog/08_catalog/data/tables/cme_frame_measurements.csv")
    print("Catalog columns:",list(cat.columns))
    print(d.to_string(index=False))
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"pdf.fonttype":42})
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(a.out/"T132_T133_sequence.pdf") as pdf:
        for start in range(0,len(d),2):
            subset=d.iloc[start:start+2]
            fig,axes=plt.subplots(len(subset),5,figsize=(12,3.2*len(subset)),squeeze=False)
            for j,(_,r) in enumerate(subset.iterrows()):
                i=idx[int(r.pair)]
                for ax,title in zip(axes[j],["RD","Detected patches","Tracked patches","Filtered patches","Final pixels"]):
                    ax.imshow(np.ma.masked_where(~valid[i].astype(bool)|~np.isfinite(rd[i]),rd[i]),origin="lower",extent=(0,256,0,256),cmap=get_rd_cmap(),vmin=VMIN_RD,vmax=VMAX_RD,interpolation="nearest")
                    ax.set(xlim=(0,256),ylim=(0,256),xticks=[],yticks=[],aspect="equal",title=title)
                def boxes(ax,grid,color):
                    yy,xx=np.nonzero(grid)
                    ax.add_collection(PatchCollection([Rectangle((4*x,4*y),4,4) for y,x in zip(yy,xx)],facecolor="none",edgecolor=color,linewidth=.65))
                boxes(axes[j,1],qc[i]==1,"red")
                for t in tids:
                    color=track_color(t)
                    tracked=own[i]==t; retained=tracked&admit[i].astype(bool)
                    pixels=final[i].astype(bool)&expand(retained)
                    boxes(axes[j,2],tracked,color)
                    boxes(axes[j,3],retained,color)
                    if pixels.any():
                        axes[j,4].contour(pixels.astype(float),levels=[.5],origin="lower",extent=(0,256,0,256),colors=[color],linewidths=1)
                    for ax,g,scale in [(axes[j,2],tracked,4),(axes[j,3],retained,4),(axes[j,4],pixels,1)]:
                        if g.any():
                            yy,xx=np.nonzero(g)
                            ax.annotate(f"T{t}",xy=((xx.mean()+.5)*scale,(yy.mean()+.5)*scale),xytext=(.05 if t==132 else .95,.96),textcoords="axes fraction",ha="left" if t==132 else "right",va="top",color=color,weight="bold",bbox=dict(facecolor="white",edgecolor=color,pad=1),arrowprops=dict(arrowstyle="-",color=color,lw=.8))
                axes[j,0].set_xlabel(f"Pair {r.pair} | {r.stamp[:16]} UTC",fontsize=8)
                for ax,suffix in zip(axes[j,2:],["tracked","retained","pixels"]):
                    ax.set_xlabel(f"T132: {r['T132_'+suffix]} | T133: {r['T133_'+suffix]}",fontsize=8)
            fig.suptitle("T132 / T133 | RD: -600 to +600 DN/s | Only target tracks shown after detection",fontsize=10)
            fig.tight_layout(rect=(0,0,1,.94))
            pdf.savefig(fig,dpi=220,bbox_inches="tight")
            plt.close(fig)
    # Catalog evidence for target families; retain original rows without
    # assuming a particular event-id column naming convention.
    cols=[c for c in cat.columns if c in ("family_id","event_id","cme_id")]
    if cols:
        selected=np.zeros(len(cat),bool)
        for c in cols:
            selected|=cat[c].astype(str).str.contains(r"FAM_T(?:0*132|0*133)$",regex=True).to_numpy()
        cat.loc[selected].to_csv(a.out/"catalog_target_frames.csv",index=False)
if __name__=="__main__":main()
