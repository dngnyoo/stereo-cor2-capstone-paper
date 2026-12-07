"""Figure 4.4: persistent tracked patch footprints, exact empirical_v7 sequence."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
from cme_pipeline.family_colors import track_color
from cme_pipeline.stages.segmentation.visualization import get_rd_cmap,VMIN_RD,VMAX_RD

def boundary(mask):
    """Exact exposed edges of owned 4x4 blocks, no contour interpolation."""
    segments=[]
    for y,x in zip(*np.nonzero(mask)):
        for dy,dx,p,q in [
            (-1,0,(x*4,y*4),((x+1)*4,y*4)),
            (1,0,(x*4,(y+1)*4),((x+1)*4,(y+1)*4)),
            (0,-1,(x*4,y*4),(x*4,(y+1)*4)),
            (0,1,((x+1)*4,y*4),((x+1)*4,(y+1)*4))]:
            j,k=y+dy,x+dx
            if not (0<=j<64 and 0<=k<64) or not mask[j,k]:
                segments.append((p,q))
    # Stitch collinear unit edges so dash patterns do not restart every pixel block.
    merged=[]
    for horizontal in (True,False):
        groups={}
        for p,q in segments:
            if (p[1]==q[1])!=horizontal:continue
            fixed=p[1] if horizontal else p[0]
            lo,hi=(p[0],q[0]) if horizontal else (p[1],q[1])
            groups.setdefault(fixed,[]).append((min(lo,hi),max(lo,hi)))
        for fixed, intervals in groups.items():
            runs=[]
            for lo,hi in sorted(intervals):
                if runs and runs[-1][1]==lo:runs[-1]=(runs[-1][0],hi)
                else:runs.append((lo,hi))
            for lo,hi in runs:
                merged.append(((lo,fixed),(hi,fixed)) if horizontal else ((fixed,lo),(fixed,hi)))
    return merged

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--audit",type=Path,default=Path("Figures/empirical_v7/empirical_method_figure_sources.json"))
    a=p.parse_args()
    src=json.loads(a.audit.read_text())
    seq=src["tracking_sequence"]
    assert [q["pair"] for q in seq]==[1616,1617,1618]
    paths={k:Path(src["sources"][k]["path"]) for k in ("manifest","tracking_manifest","rd","valid","owners")}
    m=pd.read_csv(paths["manifest"]); tm=pd.read_csv(paths["tracking_manifest"])
    assert m.pair_index.is_unique and np.array_equal(m.pair_index,tm.pair_index)
    times=pd.to_datetime(m.end_time,utc=True,format="mixed")
    assert times.eq(pd.to_datetime(tm.end_time,utc=True,format="mixed")).all()
    idx=[int(np.flatnonzero(m.pair_index.eq(q["pair"]))[0]) for q in seq]
    assert idx==list(range(idx[0],idx[0]+3))
    assert [times.iloc[i].strftime("%Y-%m-%d %H:%M UTC") for i in idx]==[q["timestamp"] for q in seq]
    arrays={k:np.load(paths[k],mmap_mode="r",allow_pickle=False) for k in ("rd","valid","owners")}
    for k,v in arrays.items():
        side=64 if k=="owners" else 256
        assert v.shape==(len(m),side,side)
    tids=[405,406]
    masks=[{t:np.asarray(arrays["owners"][i])==t for t in tids} for i in idx]
    for frame,q in zip(masks,seq):
        expected={t["id"]:t["patches"] for t in q["tracks"]}
        assert {t:int(frame[t].sum()) for t in tids}==expected
    union=np.logical_or.reduce([f[t] for f in masks for t in tids])
    yy,xx=np.nonzero(union)
    # Same square crop, with at least 140 px side and 12 px margin if possible.
    side=min(256,max(140,4*(max(xx.max()-xx.min(),yy.max()-yy.min())+1)+24))
    x0=float(np.clip((xx.min()+xx.max()+1)*2-side/2,0,256-side))
    y0=float(np.clip((yy.min()+yy.max()+1)*2-side/2,0,256-side))
    assert x0<=xx.min()*4 and x0+side>=(xx.max()+1)*4
    assert y0<=yy.min()*4 and y0+side>=(yy.max()+1)*4
    colors={t:track_color(t) for t in tids}
    # Mix each track hue with white for earlier observations.
    # Latest observation retains the original track color.
    white_mix=[.72,.36,0.]
    shades={t:[tuple((1-w)*np.asarray(to_rgb(colors[t]))+w) for w in white_mix] for t in tids}
    labels=["04:24","04:54","05:24"]
    assert (VMIN_RD,VMAX_RD)==(-600,600)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"pdf.fonttype":42})
    fig,axs=plt.subplots(2,2,figsize=(7.2,7.6))
    ax=axs.ravel()
    def setup(axis,title):
        axis.set(title=title,xlim=(x0,x0+side),ylim=(y0,y0+side),aspect="equal",xticks=[],yticks=[])
        for sp in axis.spines.values():sp.set_visible(False)
    def rd_background(axis,i):
        rd=np.asarray(arrays["rd"][i])
        valid=np.asarray(arrays["valid"][i],bool)&np.isfinite(rd)
        axis.imshow(np.ma.masked_where(~valid,rd),origin="lower",extent=(0,256,0,256),cmap=get_rd_cmap(),vmin=VMIN_RD,vmax=VMAX_RD,interpolation="nearest")
    from matplotlib.patches import Rectangle
    from matplotlib.collections import PatchCollection
    for j,i in enumerate(idx):
        rd_background(ax[j],i)
        for t in tids:
            y,x=np.nonzero(masks[j][t])
            ax[j].add_collection(PatchCollection([Rectangle((k*4,l*4),4,4) for l,k in zip(y,x)],facecolor="none",edgecolor=colors[t],linewidth=.8,zorder=4))
        setup(ax[j],f"({chr(97+j)}) {labels[j]} UTC")
        ax[j].set_xlabel(" | ".join(f"T{t}: {masks[j][t].sum()} patches" for t in tids),fontsize=8)
    # Identical RD background to panel (c), with no darkening layer.
    rd_background(ax[3],idx[-1])
    # Draw latest first, earliest last, so older footprints remain visible.
    # The footprints need not be nested; this is a display ordering only.
    for j in reversed(range(len(masks))):
        frame=masks[j]
        for t in tids:
            y,x=np.nonzero(frame[t])
            ax[3].add_collection(PatchCollection(
                [Rectangle((k*4,l*4),4,4) for l,k in zip(y,x)],
                facecolor=[shades[t][j]],edgecolor="none",alpha=.5,zorder=3+(2-j)))
    for j in reversed(range(len(masks))):
        for t in tids:
            ax[3].add_collection(LineCollection(boundary(masks[j][t]),
                colors=[shades[t][j]],linewidths=[2.0],linestyles="solid",zorder=7+(2-j)))
    setup(ax[3],"(d) Temporal footprint overlay")
    ax[3].set_xlabel("Background: 05:24 UTC RD",fontsize=8)
    fig.subplots_adjust(left=.04,right=.96,top=.94,bottom=.17,wspace=.10,hspace=.22)
    for row,t in enumerate(tids):
        handles=[Patch(facecolor=shades[t][j],edgecolor=shades[t][j],label=f"T{t} · {labels[j]} UTC") for j in range(3)]
        fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,.105-.05*row),ncol=3,frameon=False,fontsize=8)
    fig.text(.5,.025,"2011-10-05 | Common crop | RD: −600 to +600 DN/s",ha="center",fontsize=8)
    a.out.mkdir(parents=True,exist_ok=True)
    for ext in ("pdf","png"):
        fig.savefig(a.out/f"observed_patch_tracking.{ext}",dpi=240,bbox_inches="tight",pad_inches=.05)
    plt.close(fig)
    # Report radial progression separately from visual appearance (pixel-centre proxy).
    radial={}
    y,x=np.indices((64,64))
    r=np.hypot((x+.5)*4-128,(y+.5)*4-128)
    for t in tids:
        radial[str(t)]=[float(r[f[t]].max()) for f in masks]
    audit=dict(sequence=seq,source_paths={k:str(v) for k,v in paths.items()},counts_verified=True,
        crop_xy_side=[x0,y0,side],track_colors={str(t):colors[t] for t in tids},
        overlay_styles="solid, 2 pt; light-to-base track hue",overlay_background=seq[-1]["timestamp"],rd_limits=[-600,600],
        overlay_background_darkening=0.,overlay_fill_alpha=.5,overlay_white_mix=white_mix,
        overlay_shades={str(t):shades[t] for t in tids},overlay_overlap_policy="earliest fill on top; all time boundaries drawn above fills in reverse chronological order",
        max_patch_center_radius_px=radial,radial_note="Nominal image center (128,128); descriptive proxy, not WCS-derived kinematics.")
    (a.out/"patch_tracking_figure_audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(json.dumps(audit,indent=2))
    print("FIGURE 4.4: PASS")
if __name__=="__main__":main()
