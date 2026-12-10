"""Screen strong, persistent multi-track examples from frozen period outputs.
Accept separate roots for acquisition/tracking, recovery and segmentation.
Never rerun a science stage. Require unique archived files and manifest alignment.
"""
import argparse
from pathlib import Path
from itertools import combinations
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

def unique(root,name):
    hits=sorted(root.rglob(name))
    if len(hits)!=1:
        raise ValueError(f"Expected one {name} under {root}, found {hits}")
    return hits[0]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream",type=Path,required=True)
    p.add_argument("--recovery",type=Path,required=True)
    p.add_argument("--segmentation",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--top",type=int,default=12)
    p.add_argument("--tracks",type=int,nargs=2,default=None)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    def load(root,name):return np.load(unique(root,name),mmap_mode="r",allow_pickle=False)
    m=pd.read_csv(unique(a.upstream,"01_rd_manifest.csv"))
    tm=pd.read_csv(unique(a.upstream,"live_observation_manifest.csv"))
    assert m.pair_index.is_unique and np.array_equal(m.pair_index,tm.pair_index)
    assert pd.to_datetime(m.end_time,utc=True,format="mixed").eq(pd.to_datetime(tm.end_time,utc=True,format="mixed")).all()
    rd=load(a.upstream,"north_up_RD_DNs_per_second.npy")
    valid=load(a.upstream,"north_up_pair_valid_masks.npy")
    own=load(a.upstream,"track_ownership_masks.npy")
    admit=load(a.recovery,"recovered_patch_masks_pipeline_b_full_day.npy")
    # Final union may be saved twice; require identical logical arrays if so.
    hits=sorted(a.segmentation.rglob("final_pixel_segmentation_union.npy"))
    if not hits:raise ValueError("Final union missing")
    final=np.load(hits[0],mmap_mode="r",allow_pickle=False)
    for path in hits[1:]:
        other=np.load(path,mmap_mode="r",allow_pickle=False)
        assert other.shape==final.shape
        for j in range(len(final)):assert np.array_equal(other[j],final[j])
    assert rd.shape==valid.shape==final.shape==(len(m),256,256)
    assert own.shape==admit.shape==(len(m),64,64)
    def expand(x):return np.repeat(np.repeat(x,4,axis=0),4,axis=1)
    times=pd.to_datetime(m.end_time,utc=True,format="mixed")
    # Track masks inferred from identity association and unchanged recovery.
    # Check containment on every frame before using global masks.
    frames=[]
    for i in range(len(m)):
        support=admit[i].astype(bool);mask=final[i].astype(bool)
        if np.any(support&~(own[i]>0)) or np.any(mask&~expand(support)):
            raise ValueError(f"Stage support mismatch at index {i}")
        data={}
        for t in np.unique(own[i][support]):
            if t<=0:continue
            g=(own[i]==t)&support
            px=mask&expand(g)
            n=int(px.sum())
            if n<100:continue
            usable=expand(g)&valid[i].astype(bool)&np.isfinite(rd[i])
            values=rd[i][usable]
            if not len(values):continue
            data[int(t)]=(n,float(np.percentile(np.maximum(values,0),95)))
        frames.append(data)
    rows=[]
    for i in range(1,len(m)-1):
        if not (abs((times.iloc[i]-times.iloc[i-1]).total_seconds()-1800)<=2 and abs((times.iloc[i+1]-times.iloc[i]).total_seconds()-1800)<=2):continue
        common=set(frames[i-1])&set(frames[i])&set(frames[i+1])
        for t,u in combinations(sorted(common),2):
            vals=[frames[k][tid] for k in (i-1,i,i+1) for tid in (t,u)]
            rows.append(dict(index=i,pair=int(m.iloc[i].pair_index),stamp=str(m.iloc[i].end_time),day=times.iloc[i].strftime("%Y-%m-%d"),track_a=t,track_b=u,weakest_rd_p95=min(v[1] for v in vals),min_pixels=min(v[0] for v in vals)))
    if not rows:
        print("No two tracks both retain >=100 pixels over three consecutive nominal-cadence observations.")
        return
    d=pd.DataFrame(rows).sort_values(["weakest_rd_p95","min_pixels","pair"],ascending=[False,False,True])
    d.to_csv(a.out/"all_candidates.csv",index=False)
    if a.tracks is not None:
        t,u=sorted(a.tracks)
        d=d.loc[d.track_a.eq(t)&d.track_b.eq(u)]
        if d.empty:raise ValueError("Selected tracks have no qualifying consecutive sequence")
    chosen=d.drop_duplicates(["track_a","track_b"]).head(a.top)
    chosen.to_csv(a.out/"shortlist.csv",index=False)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"pdf.fonttype":42})
    with PdfPages(a.out/"multi_track_candidates.pdf") as pdf:
        for _,r in chosen.iterrows():
            i=int(r["index"]); tids=[int(r.track_a),int(r.track_b)]
            fig,axes=plt.subplots(3,3,figsize=(9,9))
            for row,k in enumerate((i-1,i,i+1)):
                for ax,title in zip(axes[row],["RD","Tracked patches","Final pixels"]):
                    ax.imshow(np.ma.masked_where(~valid[k].astype(bool)|~np.isfinite(rd[k]),rd[k]),origin="lower",extent=(0,256,0,256),cmap=get_rd_cmap(),vmin=-600,vmax=600,interpolation="nearest")
                    ax.set(xlim=(0,256),ylim=(0,256),aspect="equal",xticks=[],yticks=[],title=title)
                for tid in tids:
                    color=track_color(tid)
                    yy,xx=np.nonzero(own[k]==tid)
                    axes[row,1].add_collection(PatchCollection([Rectangle((4*x,4*y),4,4) for y,x in zip(yy,xx)],facecolor="none",edgecolor=color,linewidth=.65))
                    if len(xx):
                        axes[row,1].annotate(f"T{tid}",xy=((xx.mean()+.5)*4,(yy.mean()+.5)*4),xytext=(.04 if tid==tids[0] else .96,.96),textcoords="axes fraction",ha="left" if tid==tids[0] else "right",va="top",color=color,weight="bold",bbox=dict(facecolor="white",edgecolor=color,pad=1),arrowprops=dict(arrowstyle="-",color=color,lw=.8))
                    pix=final[k].astype(bool)&expand((own[k]==tid)&admit[k].astype(bool))
                    axes[row,2].contour(pix.astype(float),levels=[.5],origin="lower",extent=(0,256,0,256),colors=[color],linewidths=1)
                axes[row,0].set_xlabel(f"Pair {m.iloc[k].pair_index} | {times.iloc[k]:%Y-%m-%d %H:%M} UTC")
                axes[row,2].set_xlabel(" / ".join(f"T{t}: {frames[k][t][0]} px" for t in tids))
            fig.legend(handles=[Rectangle((0,0),1,1,fill=False,edgecolor=track_color(t),label=f"T{t}") for t in tids],loc="lower center",ncol=2,frameon=False)
            fig.suptitle(f"T{tids[0]} / T{tids[1]} | weaker positive RD P95: {r.weakest_rd_p95:.1f} DN/s\nThree consecutive observations | fixed RD +/-600 DN/s")
            fig.tight_layout(rect=(0,.04,1,.94))
            pdf.savefig(fig,dpi=200)
            fig.savefig(a.out/f"T{tids[0]}_T{tids[1]}_pair_{int(r.pair)}.png",dpi=180)
            plt.close(fig)
    print(chosen.to_string(index=False))
if __name__=="__main__":main()
