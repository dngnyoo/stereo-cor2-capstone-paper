"""Review actual R1 recovery masks; no scientific stage reruns."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Rectangle
from cme_pipeline.stages.segmentation.visualization import get_rd_cmap, VMIN_RD, VMAX_RD

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline",type=Path,required=True)
    p.add_argument("--r1",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--pair",type=int)
    p.add_argument("--timestamp",help="Exact UTC minute, e.g. 2011-10-05 04:54")
    a=p.parse_args()
    report=json.loads((a.r1/"ablation_summary.json").read_text())
    assert Path(report["baseline"]).resolve()==a.baseline.resolve()
    assert {"recovery","segmentation"}.issubset({step["stage"] for step in report["steps"]}), "Recovery and segmentation must be complete"
    def load(root,name):
        hits=sorted(root.rglob(name))
        if not hits: raise ValueError("Missing "+name)
        x=np.load(hits[0],mmap_mode="r",allow_pickle=False)
        for h in hits[1:]:
            y=np.load(h,mmap_mode="r",allow_pickle=False)
            if x.shape!=y.shape or not all(np.array_equal(i,j) for i,j in zip(x,y)):
                raise ValueError("Conflicting arrays: "+name)
        return x
    rd=load(a.baseline,"north_up_RD_DNs_per_second.npy")
    valid=load(a.baseline,"north_up_pair_valid_masks.npy")
    old=load(a.baseline,"recovered_patch_masks_pipeline_b_full_day.npy")
    new=load(a.r1,"recovered_patch_masks_pipeline_b_full_day.npy")
    op=load(a.baseline,"final_pixel_segmentation_union.npy")
    npix=load(a.r1,"final_pixel_segmentation_union.npy")
    manifests=list(a.baseline.rglob("01_rd_manifest.csv"))
    assert len(manifests)==1
    m=pd.read_csv(manifests[0])
    assert m.pair_index.is_unique
    assert all(len(x)==len(m) for x in (rd,valid,old,new,op,npix))
    assert rd.shape==valid.shape==op.shape==npix.shape==(len(m),256,256)
    assert old.shape==new.shape==(len(m),64,64)
    # Rank only evaluation frames with existing and newly recovered pixel signal.
    dates=pd.to_datetime(m.end_time,utc=True,format="mixed")
    a.out.mkdir(parents=True,exist_ok=True)
    if a.timestamp is not None:
        if a.pair is not None: raise ValueError("Use either timestamp or pair")
        target=pd.to_datetime(a.timestamp,utc=True).floor("min")
        hits=np.flatnonzero(dates.dt.floor("min").eq(target).to_numpy())
        if len(hits)!=1: raise ValueError(f"Expected one timestamp match, found {len(hits)}")
        i=int(hits[0])
        chosen={"pair":int(m.pair_index.iloc[i])}
        selection="Fixed timestamp selected before inspecting annual R1 output."
    else:
        rows=[]
        for i in range(len(m)):
            if dates.iloc[i].strftime("%Y%m")!="201012": continue
            b=op[i].astype(bool); n=npix[i].astype(bool)
            if np.any(b&~n) or np.any(old[i].astype(bool)&~new[i].astype(bool)):
                raise ValueError("Original support removed")
            added=n&~b
            if b.sum()<100 or added.sum()<100: continue
            signal=np.asarray(rd[i])[added & valid[i].astype(bool)]
            signal=signal[np.isfinite(signal)]
            if not len(signal):continue
            rows.append(dict(index=i,pair=int(m.pair_index.iloc[i]),timestamp=str(dates.iloc[i]),baseline_pixels=int(b.sum()),added_pixels=int(added.sum()),added_p95=float(np.percentile(signal,95))))
        if not rows:raise ValueError("No eligible recovery examples")
        ranked=pd.DataFrame(rows).sort_values(["added_p95","pair"],ascending=[False,True])
        ranked.to_csv(a.out/"recovery_shortlist.csv",index=False)
        chosen=ranked.iloc[0] if a.pair is None else ranked.loc[ranked.pair.eq(a.pair)].iloc[0]
        i=int(chosen["index"])
        selection="Highest positive RD P95 among December frames with at least 100 baseline and added pixels, or explicitly selected pair."
    b=old[i].astype(bool); n=new[i].astype(bool); bp=op[i].astype(bool); fp=npix[i].astype(bool)
    assert not np.any(b&~n) and not np.any(bp&~fp), "Original support removed at selected frame"
    expand=lambda x:np.repeat(np.repeat(x,4,axis=0),4,axis=1)
    assert not np.any(bp&~expand(b)) and not np.any(fp&~expand(n))
    img=np.ma.masked_where(~valid[i].astype(bool)|~np.isfinite(rd[i]),rd[i])
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"pdf.fonttype":42})
    fig,axs=plt.subplots(2,3,figsize=(7.5,5.3))
    def panel(ax,title,patches=(),pixels=(),note=""):
        ax.imshow(img,origin="lower",extent=(0,256,0,256),cmap=get_rd_cmap(),vmin=VMIN_RD,vmax=VMAX_RD,interpolation="nearest")
        for mask,color in patches:
            yy,xx=np.nonzero(mask)
            if len(xx): ax.add_collection(PatchCollection([Rectangle((x*4,y*4),4,4) for y,x in zip(yy,xx)],facecolor="none",edgecolor=color,linewidth=.55))
        for mask,color in pixels:
            if mask.any():ax.contour(mask.astype(float),levels=[.5],origin="lower",extent=(0,256,0,256),colors=[color],linewidths=.8)
        ax.set(xlim=(0,256),ylim=(0,256),aspect="equal",xticks=[],yticks=[])
        ax.set_title(title,pad=5)
        ax.set_xlabel(note,fontsize=8)
        for spine in ax.spines.values():spine.set_visible(False)
    red="#ff0000";green="#18bb27"
    panel(axs[0,0],"(a) Running difference")
    panel(axs[0,1],"(b) Filtered patches",[(b,red)],note=f"{b.sum()} patches")
    panel(axs[0,2],"(c) Added recovery patches",[(n&~b,green)],note=f"+{(n&~b).sum()} patches")
    panel(axs[1,0],"(d) Recovered patch support",[(b,red),(n&~b,green)],note=f"{n.sum()} patches")
    panel(axs[1,1],"(e) Without recovery",pixels=[(bp,red)],note=f"{bp.sum()} pixels")
    panel(axs[1,2],"(f) Recovered pixels",pixels=[(bp,red),(fp&~bp,green)],note=f"{fp.sum()} pixels (+{(fp&~bp).sum()})")
    fig.subplots_adjust(left=.02,right=.98,top=.93,bottom=.13,wspace=.07,hspace=.32)
    fig.text(.5,.045,f"{dates.iloc[i]:%Y-%m-%d %H:%M} UTC | Pair {int(chosen['pair'])} | Red: original; green: additions | RD: ±600 DN/s",ha="center",fontsize=8)
    for suffix in ("pdf","png"):fig.savefig(a.out/f"observed_recovery.{suffix}",bbox_inches="tight",dpi=240,pad_inches=.06)
    plt.close(fig)
    audit=dict(pair=int(chosen["pair"]),timestamp=str(dates.iloc[i]),baseline_patches=int(b.sum()),r1_patches=int(n.sum()),baseline_pixels=int(bp.sum()),r1_pixels=int(fp.sum()),baseline=str(a.baseline),r1=str(a.r1),selection=selection,limitations="Archived union masks only; no ROI or family-level attribution.")
    (a.out/"recovery_figure_sources.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(json.dumps(audit,indent=2))
if __name__=="__main__":main()
