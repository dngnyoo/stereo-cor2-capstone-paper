"""Rebuild only Figure 4.2 from the archived empirical_v7 benchmark.
No research stages are rerun; original detector helpers replay one frame.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Circle,Wedge
from matplotlib.collections import PatchCollection
from scipy.ndimage import label
from cme_pipeline.live_detection import _smooth_and_z,_scores,_pure_hierarchy,_outer_background_p95
from cme_pipeline.stages.segmentation.visualization import get_rd_cmap,VMIN_RD,VMAX_RD

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--audit",type=Path,default=Path("Figures/empirical_v7/empirical_method_figure_sources.json"))
    a=p.parse_args()
    source=json.loads(a.audit.read_text())
    rep=source["representative"]
    assert rep["pair"]==1617
    paths={k:Path(source["sources"][k]["path"]) for k in ("rd","valid","manifest","tracking_manifest","raw","raw_summary","qc","input")}
    arrays={k:np.load(v,mmap_mode="r",allow_pickle=False) for k,v in paths.items() if v.suffix==".npy"}
    m=pd.read_csv(paths["manifest"])
    tm=pd.read_csv(paths["tracking_manifest"])
    if not m.pair_index.is_unique or not np.array_equal(m.pair_index,tm.pair_index):
        raise ValueError("Manifest order mismatch")
    index={int(pair):i for i,pair in enumerate(m.pair_index)}
    for k,v in arrays.items():
        side=256 if k in ("rd","valid") else 64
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
        return pre,post,fraction,scores,eligible,row
    i=index[1617]
    assert ts(i)==rep["timestamp"]=="2011-10-05 04:54 UTC"
    pre,post,fraction,scores,eligible,row=replay(i)
    assert row.status=="VALID" and row.floor_mode_p04=="outer_p95"
    metadata=json.loads(paths["raw_summary"].with_name("detection_metadata.json").read_text())
    assert metadata["floor_mode"]=="outer_p95"
    assert float(metadata["outer_floor_inner_px"])==88
    assert float(metadata["outer_floor_outer_px"])==116
    assert float(metadata["absolute_p04_floor"])==.5
    yy,xx=np.indices((64,64),dtype=float)
    radius=np.hypot((xx+.5)*4-128,(yy+.5)*4-128)
    ring=eligible[4]&np.isfinite(scores[4])&(radius>=88)&(radius<=116)
    ring_lvl,n_ring=_outer_background_p95(scores[4],eligible[4],inner_radius_px=88,outer_radius_px=116,min_patches=3)
    assert n_ring==int(ring.sum())==int(row.floor_sample_count_p04)
    assert n_ring>=3
    np.testing.assert_allclose(ring_lvl,np.percentile(scores[4][ring],95),rtol=1e-10,atol=1e-12)
    np.testing.assert_allclose(ring_lvl,float(row.floor_p04),rtol=1e-9,atol=1e-12)
    t24=float(row.T24_p04); eff=float(row.effective_threshold_p04)
    np.testing.assert_allclose(eff,max(t24,ring_lvl,.5),rtol=1e-9,atol=1e-12)
    inp=arrays["input"][i]>0; qc=arrays["qc"][i]>0
    np.testing.assert_array_equal(qc,post)
    assert not np.any(post&~pre[4]) and not np.any(inp&~post)
    small=post&~inp
    labs,n=label(post,structure=np.ones((3,3),bool))
    sizes=np.bincount(labs.ravel())
    # Confirm that every removed group is an entire connected component.
    removed_ids=np.unique(labs[small])
    assert np.all(removed_ids>0)
    np.testing.assert_array_equal(small,np.isin(labs,removed_ids))
    counts=[int(pre[k].sum()) for k in (16,8,4)]
    assert counts==[14,40,124] and int(post.sum())==124 and int(inp.sum())==117 and int(small.sum())==7
    n_removed=int((pre[4]&~post).sum())
    assert (VMIN_RD,VMAX_RD)==(-600,600)
    rd=arrays["rd"][i]; valid=arrays["valid"][i].astype(bool)&np.isfinite(rd)
    img=np.ma.masked_where(~valid,rd)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"pdf.fonttype":42})
    fig,axes=plt.subplots(2,3,figsize=(7.5,5.9))
    ax=axes.ravel()
    red="#ff0000"; yellow="#ffcc00"; gray="#888888"
    def boxes(axis,mask,color,lw,zorder):
        size=256//mask.shape[0]
        y,x=np.nonzero(mask)
        if len(x):
            axis.add_collection(PatchCollection([Rectangle((j*size,k*size),size,size) for k,j in zip(y,x)],facecolor="none",edgecolor=color,linewidth=lw,zorder=zorder))
    specs=[("(a) RD",[]),("(b) P16",[(pre[16],red,.8,4)]),
           ("(c) P08",[(pre[8],red,.8,4)]),("(d) Preliminary P04",[(pre[4],red,.58,4)]),
           ("(e) Background ring",[(post,red,.75,5)]),
           ("(f) Tracking input",[(small,gray,.85,4),(inp,red,.65,5)])]
    for axis,(title,layers) in zip(ax,specs):
        axis.imshow(img,origin="lower",extent=(0,256,0,256),cmap=get_rd_cmap(),vmin=VMIN_RD,vmax=VMAX_RD,interpolation="nearest")
        for mask,color,lw,z in layers: boxes(axis,mask,color,lw,z)
        axis.set(title=title,xlim=(0,256),ylim=(0,256),aspect="equal",xticks=[],yticks=[])
        for spine in axis.spines.values(): spine.set_visible(False)
    for j,count in enumerate(counts,1): ax[j].set_xlabel(f"{count} patches",fontsize=8)
    # Show the geometric annulus, not individual eligible patch outlines.
    # Place translucent fill below the red detection boxes.
    ax[4].add_patch(Wedge((128,128),116,0,360,width=28,facecolor=yellow,
                          edgecolor="none",alpha=.13,zorder=2))
    for rad in (88,116):
        ax[4].add_patch(Circle((128,128),rad,fill=False,linestyle="--",linewidth=1.1,edgecolor=yellow,zorder=6))
    ax[4].set_xlabel(f"24-h: {t24:.2f} · ring: {ring_lvl:.2f} · min: 0.50\nthreshold = {eff:.2f} · {n_removed} removed",fontsize=8)
    ax[5].set_xlabel(f"{int(inp.sum())} patches ({int(small.sum())} removed)",fontsize=8)
    fig.subplots_adjust(left=.025,right=.975,top=.94,bottom=.17,wspace=.08,hspace=.32)
    fig.text(.5,.085,ts(i)+" | Pair 1617 | RD: −600 to +600 DN/s",ha="center",fontsize=8)
    fig.text(.5,.045,"Red: detected patches | Gray in (f): removed small groups",ha="center",fontsize=8)
    fig.text(.5,.018,"Yellow shading and dashed lines in (e): background ring, 88–116 px",ha="center",fontsize=8)
    a.out.mkdir(parents=True,exist_ok=True)
    for ext in ("pdf","png"): fig.savefig(a.out/f"observed_patch_detection.{ext}",bbox_inches="tight",dpi=240,pad_inches=.05)
    plt.close(fig)
    audit=dict(pair=1617,timestamp=ts(i),source_audit=str(a.audit),paths={k:str(v) for k,v in paths.items()},
        activation_counts=counts,final_p04=int(post.sum()),tracking_input=int(inp.sum()),floor_removed=n_removed,
        small_removed=int(small.sum()),removed_component_sizes=[int(sizes[j]) for j in removed_ids],
        t24=t24,ring_p95=ring_lvl,ring_eligible=n_ring,absolute_min=.5,effective_threshold=eff,
        ring_bounds_inclusive=[88,116],ring_display="geometric annulus, alpha 0.13; no individual patch outlines",threshold_verified=True,raw_mask_exact=True,qc_mask_exact=True)
    (a.out/"patch_detection_figure_audit.json").write_text(json.dumps(audit,indent=2,allow_nan=False)+"\n")
    print(json.dumps(audit,indent=2,allow_nan=False))
    print("FIGURE 4.2: PASS")
if __name__=="__main__":main()
