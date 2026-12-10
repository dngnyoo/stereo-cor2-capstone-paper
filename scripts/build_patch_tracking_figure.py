"""Figure 4.4: persistent tracked patch footprints, annual benchmark sequence."""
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
from matplotlib import patheffects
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

def label_track(axis,t,mask,colors,occupied):
    """Locate an external label near an actual owned patch."""
    yy,xx=np.nonzero(mask)
    if not len(xx):return
    pts=np.column_stack(((xx+.5)*4,(yy+.5)*4))
    cy,cx=yy.mean(),xx.mean()
    centroid=np.array([(cx+.5)*4,(cy+.5)*4])
    # Candidate label centers clear all displayed structures and prior labels.
    oy,ox=np.nonzero(occupied)
    support=np.column_stack(((ox+.5)*4,(oy+.5)*4))
    candidates=np.array([(x,y) for y in range(14,243,4) for x in range(24,233,4)])
    delta=np.abs(candidates[:,None,:]-support[None,:,:])
    clear=~np.any((delta[:,:,0]<23)&(delta[:,:,1]<10),axis=1)
    placed=getattr(axis,"_track_label_positions",[])
    for p in placed:
        clear &= ~((np.abs(candidates[:,0]-p[0])<46)&(np.abs(candidates[:,1]-p[1])<18))
    if not clear.any():raise ValueError("No clear external track label position")
    candidates=candidates[clear]
    distances=np.linalg.norm(candidates[:,None,:]-pts[None,:,:],axis=2)
    cost=distances.min(axis=1)+.10*np.linalg.norm(candidates-centroid,axis=1)
    j=int(np.argmin(cost)); pos=candidates[j]; anchor=pts[int(np.argmin(distances[j]))]
    axis._track_label_positions=placed+[pos]
    axis.annotate(f"T{t}",xy=anchor,xytext=pos,ha="center",va="center",
                  fontsize=8.5,color=colors[t],weight="bold",
                  arrowprops=dict(arrowstyle="-",color=colors[t],lw=.9,shrinkA=3,shrinkB=0),
                  path_effects=[patheffects.withStroke(linewidth=2,foreground="black")],zorder=20)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--audit",type=Path,default=Path("Figures/annual_pipeline_v1/annual_figure_audit.json"))
    a=p.parse_args()
    src=json.loads(a.audit.read_text())
    assert src["pair"]==10988
    root=Path(src["baseline"])
    def unique(name):
        hits=list(root.rglob(name))
        if len(hits)!=1:raise ValueError((name,hits))
        return hits[0]
    paths={k:unique(v) for k,v in {"manifest":"01_rd_manifest.csv","tracking_manifest":"live_observation_manifest.csv","owners":"track_ownership_masks.npy"}.items()}
    m=pd.read_csv(paths["manifest"]); tm=pd.read_csv(paths["tracking_manifest"])
    assert m.pair_index.is_unique and np.array_equal(m.pair_index,tm.pair_index)
    times=pd.to_datetime(m.end_time,utc=True,format="mixed")
    assert times.eq(pd.to_datetime(tm.end_time,utc=True,format="mixed")).all()
    pairs=[10987,10988,10989]
    idx=[int(np.flatnonzero(m.pair_index.eq(p))[0]) for p in pairs]
    assert idx==list(range(idx[0],idx[0]+3))
    assert [times.iloc[i].strftime("%Y-%m-%d %H:%M") for i in idx]==["2011-10-05 04:24","2011-10-05 04:54","2011-10-05 05:24"]
    arrays={"owners":np.load(paths["owners"],mmap_mode="r",allow_pickle=False)}
    for k,name in (("rd","north_up_RD_DNs_per_second.npy"),("valid","north_up_pair_valid_masks.npy")):
        hits=sorted(root.rglob(name)); assert hits
        paths[k]=hits[0]
        arrays[k]=np.load(hits[0],mmap_mode="r",allow_pickle=False)
        for h in hits[1:]:
            other=np.load(h,mmap_mode="r",allow_pickle=False)
            assert other.shape==arrays[k].shape
            assert all(np.array_equal(other[i],arrays[k][i],equal_nan=True) for i in idx)
    assert arrays["owners"].shape==(len(m),64,64)
    assert all(arrays[k].shape==(len(m),256,256) for k in ("rd","valid"))
    tids=[int(t) for t in src["track_ids"]]
    assert set(tids)=={2872,2877,2878}
    assert set(np.unique(arrays["owners"][idx[1]]))-{0}==set(tids)
    assert int((arrays["owners"][idx[1]]>0).sum())==117
    masks=[{t:np.asarray(arrays["owners"][i])==t for t in tids} for i in idx]
    seq=[dict(pair=p,timestamp=times.iloc[i].strftime("%Y-%m-%d %H:%M UTC"),tracks=[dict(id=t,patches=int(f[t].sum())) for t in tids]) for p,i,f in zip(pairs,idx,masks)]
    x0,y0,side=0,0,256
    union=np.logical_or.reduce([f[t] for f in masks for t in tids])
    yy,xx=np.nonzero(union)
    crop_complete=bool(x0<=xx.min()*4 and x0+side>=(xx.max()+1)*4 and y0<=yy.min()*4 and y0+side>=(yy.max()+1)*4)
    print("Full frame contains all tracked patches:",crop_complete,flush=True)
    colors={2872:"#e08a00",2877:"#33b816",2878:"#b81662"}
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
        occupied=np.logical_or.reduce(list(masks[j].values()))
        for t in tids:
            label_track(ax[j],t,masks[j][t],colors,occupied)
        n={t:int(masks[j][t].sum()) for t in tids}
        ax[j].set_xlabel(f"T2872: {n[2872]} · T2877: {n[2877]}\nT2878: {n[2878]} patches",fontsize=8)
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
    for t in tids:
        label_track(ax[3],t,np.logical_or.reduce([f[t] for f in masks]),colors,union)
    ax[3].set_xlabel("Background: 05:24 UTC RD",fontsize=8)
    fig.subplots_adjust(left=.04,right=.96,top=.94,bottom=.22,wspace=.10,hspace=.32)
    for row,t in enumerate(tids):
        handles=[Patch(facecolor=shades[t][j],edgecolor=shades[t][j],label=f"T{t} · {labels[j]} UTC") for j in range(3)]
        fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,.155-.045*row),ncol=3,frameon=False,fontsize=8)
    fig.text(.5,.025,"2011-10-05 | Full frame | RD: −600 to +600 DN/s",ha="center",fontsize=8)
    a.out.mkdir(parents=True,exist_ok=True)
    for ext in ("pdf","png"):
        fig.savefig(a.out/f"observed_patch_tracking.{ext}",dpi=240,bbox_inches="tight",pad_inches=.05)
    plt.close(fig)
    # Report radial progression separately from visual appearance (pixel-centre proxy).
    radial={}
    y,x=np.indices((64,64))
    r=np.hypot((x+.5)*4-128,(y+.5)*4-128)
    for t in tids:
        radial[str(t)]=[float(r[f[t]].max()) if f[t].any() else None for f in masks]
    audit=dict(sequence=seq,source_paths={k:str(v) for k,v in paths.items()},counts_verified=True,crop_contains_all_tracked_patches=crop_complete,
        crop_xy_side=[x0,y0,side],track_colors={str(t):colors[t] for t in tids},
        overlay_styles="solid, 2 pt; light-to-base track hue",overlay_background=seq[-1]["timestamp"],rd_limits=[-600,600],
        overlay_background_darkening=0.,overlay_fill_alpha=.5,overlay_white_mix=white_mix,
        overlay_shades={str(t):shades[t] for t in tids},overlay_overlap_policy="earliest fill on top; all time boundaries drawn above fills in reverse chronological order",
        max_patch_center_radius_px=radial,radial_note="Nominal image center (128,128); descriptive proxy, not WCS-derived kinematics.")
    (a.out/"patch_tracking_figure_audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(json.dumps(audit,indent=2))
    print("FIGURE 4.4: PASS")
if __name__=="__main__":main()
