"""Annual fixed-observation pipeline and verified island-first intermediate figures."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Rectangle
from scipy.ndimage import gaussian_filter,label,binary_fill_holes
from astropy.io import fits
from astropy.wcs import WCS
from cme_pipeline.utils.geometry import compute_wcs_rasters
TRACK_COLORS={2877:'#33b816',2878:'#b81662',2872:'#e08a00'}
from cme_pipeline.stages.segmentation.visualization import get_rd_cmap,VMIN_RD,VMAX_RD

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline",type=Path,required=True)
    p.add_argument("--r1",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--timestamp",default="2011-10-05 04:54")
    a=p.parse_args()
    report=json.loads((a.r1/"ablation_summary.json").read_text())
    assert Path(report["baseline"]).resolve()==a.baseline.resolve()
    assert {"recovery","segmentation"}.issubset({s["stage"] for s in report["steps"]})
    for stage in ("06_recovery","07_segmentation"):
        root=a.r1/"stage_runs"/stage
        assert json.loads((root/"run_manifest.json").read_text())["stages"][stage[3:]]=="COMPLETED"
    def unique(root,name,part=None):
        hits=[h for h in root.rglob(name) if part is None or part in h.parts]
        if len(hits)!=1:raise ValueError((name,hits))
        return hits[0]
    m=pd.read_csv(unique(a.baseline,"01_rd_manifest.csv"))
    tm=pd.read_csv(unique(a.baseline,"live_observation_manifest.csv"))
    assert m.pair_index.is_unique and np.array_equal(m.pair_index,tm.pair_index)
    dates=pd.to_datetime(m.end_time,utc=True,format="mixed")
    assert dates.eq(pd.to_datetime(tm.end_time,utc=True,format="mixed")).all()
    hits=np.flatnonzero(dates.dt.floor("min").eq(pd.to_datetime(a.timestamp,utc=True).floor("min")))
    assert len(hits)==1
    i=int(hits[0]); pair=int(m.pair_index.iloc[i])
    def frame(root,name,side,part=None):
        hits=sorted(h for h in root.rglob(name) if part is None or part in h.parts)
        if not hits:raise ValueError("Missing "+name)
        frames=[]
        for path in hits:
            x=np.load(path,mmap_mode="r",allow_pickle=False)
            assert x.shape==(len(m),side,side),(name,x.shape)
            frames.append(np.array(x[i]))
        assert all(np.array_equal(frames[0],v,equal_nan=True) for v in frames[1:]),name
        return frames[0]
    rd=frame(a.baseline,"north_up_RD_DNs_per_second.npy",256)
    valid=frame(a.baseline,"north_up_pair_valid_masks.npy",256).astype(bool)
    detected=frame(a.baseline,"patch_state_p04.npy",64,"qc")>0
    owners=frame(a.baseline,"track_ownership_masks.npy",64)
    old=frame(a.baseline,"recovered_patch_masks_pipeline_b_full_day.npy",64).astype(bool)
    recovered=frame(a.r1,"recovered_patch_masks_pipeline_b_full_day.npy",64).astype(bool)
    recowners=frame(a.r1,"recovery_ownership_masks.npy",64)
    final=frame(a.r1,"final_pixel_segmentation_union.npy",256).astype(bool)
    assert np.array_equal(recowners>0,recovered)
    assert np.all(recowners[old]==owners[old])
    assert not np.any(old&~recovered) and not np.any(old&~(owners>0))
    assert not np.any((owners>0)&~detected)
    # Exact single-frame replay of live_tracking_input.py cache and segmentation stage.
    image=rd.astype(np.float32)
    num=gaussian_filter(np.where(valid,image,0.),1.,mode="constant",cval=0.)
    den=gaussian_filter(valid.astype(float),1.,mode="constant",cval=0.)
    smoothed=np.full(image.shape,np.nan,dtype=np.float32)
    good=valid&(den>0)
    smoothed[good]=(num[good]/den[good]).astype(np.float32)
    values=smoothed[good&np.isfinite(smoothed)]
    z=np.zeros(image.shape,dtype=np.float32)
    if values.size and float(values.std())>0:
        z[good]=(smoothed[good]-float(values.mean()))/float(values.std())
    wcs=WCS(fits.Header.fromstring(unique(a.baseline,"target_wcs_header.txt").read_text(),sep="\n"))
    sx,sy=wcs.world_to_pixel_values(0.,0.)
    radius=compute_wcs_rasters(wcs=wcs,center_xy=(sx,sy),patch_size=4)["radius_raster"]
    settings=json.loads((a.r1/"stage_runs/07_segmentation/config_snapshot.json").read_text())["segmentation"]
    expand=lambda x:np.kron(x,np.ones((4,4),bool))
    roi=expand(recovered)&good&(radius>=float(settings.get("occulter_r_min_px",22.)))&(radius<=float(settings.get("fov_r_max_px",122.5)))
    raw=roi&(z>0)
    struct=np.ones((3,3),bool)
    labs,n=label(raw,structure=struct)
    retained=np.zeros_like(raw)
    for k in range(1,n+1):
        q=labs==k
        if q.sum()>=int(settings.get("min_island_area_px",16)):retained|=q
    filled=retained.copy()
    holes=binary_fill_holes(retained)&~retained
    labs,n=label(holes,structure=struct)
    for k in range(1,n+1):
        q=labs==k
        if q.sum()<=int(settings.get("max_hole_fill_px",16)):filled|=q
    replay=filled&roi
    if not np.array_equal(replay,final):raise ValueError("Segmentation replay differs from archived mask")
    assert pair==10988 and set(np.unique(recowners))-{0}==set(TRACK_COLORS)
    assert [int(x.sum()) for x in (detected,owners>0,old,recovered,roi,raw,retained,final,final&~retained)]==[124,117,117,228,3607,2779,2770,2782,12]
    assert (VMIN_RD,VMAX_RD)==(-600,600)
    # Render only after exact replay verification.
    a.out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"pdf.fonttype":42})
    img=np.ma.masked_where(~valid|~np.isfinite(rd),rd)
    rd_cmap=plt.get_cmap(get_rd_cmap()).copy()
    rd_cmap.set_bad("black")
    def panel(ax,title,patches=(),pixels=(),note="",ownership=None):
        ax.imshow(img,origin="lower",extent=(0,256,0,256),cmap=rd_cmap,vmin=VMIN_RD,vmax=VMAX_RD,interpolation="nearest")
        if patches:
            for edge in range(0,257,4):
                ax.axhline(edge,color="black",lw=.12,alpha=.12);ax.axvline(edge,color="black",lw=.12,alpha=.12)
        for mask,color in patches:
            yy,xx=np.nonzero(mask)
            if len(xx):ax.add_collection(PatchCollection([Rectangle((x*4,y*4),4,4) for y,x in zip(yy,xx)],facecolor="none",edgecolor=color,linewidth=.9))
        for mask,color in pixels:
            if mask.any():ax.contour(mask.astype(float),levels=[.5],origin="lower",extent=(0,256,0,256),colors=[color],linewidths=.85)
        if ownership is not None:
            from matplotlib import patheffects
            for tid in np.unique(ownership):
                if tid<=0:continue
                yy,xx=np.nonzero(ownership==tid)
                cx,cy=(xx.mean()+.5)*4,(yy.mean()+.5)*4
                dx,dy=cx-128,cy-128
                norm=max(np.hypot(dx,dy),1.)
                tx,ty=np.clip([cx+48*dx/norm,cy+48*dy/norm],40,216)
                color=TRACK_COLORS[int(tid)]
                ax.annotate(f"T{tid}",xy=(cx,cy),xytext=(tx,ty),ha="center",va="center",color=color,weight="bold",fontsize=8,arrowprops=dict(arrowstyle="-",color=color,lw=.8),path_effects=[patheffects.withStroke(linewidth=1.5,foreground="black")])
        ax.set(xlim=(0,256),ylim=(0,256),aspect="equal",xticks=[],yticks=[])
        ax.set_title(title,pad=5);ax.set_xlabel(note,fontsize=8)
        for spine in ax.spines.values():spine.set_visible(False)
    def layers(o):return [(o==t,TRACK_COLORS[int(t)]) for t in np.unique(o) if t>0]
    def save(fig,name):
        fig.subplots_adjust(left=.02,right=.98,top=.93,bottom=.13,wspace=.08,hspace=.30)
        fig.text(.5,.035,f"{dates.iloc[i]:%Y-%m-%d %H:%M} UTC | RD: ±600 DN/s | Annual pair {pair}",ha="center",fontsize=8)
        for ext in ("pdf","png"):fig.savefig(a.out/f"{name}.{ext}",bbox_inches="tight",dpi=240,pad_inches=.05)
        plt.close(fig)
    red="#ff0000";yellow="#ffd400"
    fig,ax=plt.subplots(2,3,figsize=(7.5,5.5))
    panel(ax[0,0],"(a) Running difference")
    panel(ax[0,1],"(b) Patch detection",[(detected,red)],note=f"{detected.sum()} patches")
    panel(ax[0,2],"(c) Patch tracking",layers(owners),ownership=owners,note=f"{(owners>0).sum()} patches")
    panel(ax[1,0],"(d) Track filtering",layers(np.where(old,owners,0)),note=f"{old.sum()} patches")
    panel(ax[1,1],"(e) Patch recovery",layers(recowners),note=f"{recovered.sum()} patches")
    panel(ax[1,2],"(f) Pixel segmentation",pixels=[(final&expand(recowners==t),TRACK_COLORS[int(t)]) for t in np.unique(recowners) if t>0],note=f"{final.sum()} pixels")
    save(fig,"processing_pipeline")
    fig,ax=plt.subplots(2,3,figsize=(7.5,5.5))
    panel(ax[0,0],"(a) Running difference")
    panel(ax[0,1],"(b) Recovered patches",layers(recowners),note=f"{recovered.sum()} patches")
    panel(ax[0,2],"(c) Eligible pixel ROI",pixels=[(roi,"black")],note=f"{roi.sum()} pixels")
    panel(ax[1,0],"(d) Positive Z-score core",pixels=[(raw,"black")],note=f"{raw.sum()} pixels")
    panel(ax[1,1],"(e) Retained islands",pixels=[(retained,"black")],note=f"{retained.sum()} pixels")
    panel(ax[1,2],"(f) Final pixels",pixels=[(final&expand(recowners==t),TRACK_COLORS[int(t)]) for t in np.unique(recowners) if t>0]+[(final&~retained,yellow)],note=f"{final.sum()} pixels; +{(final&~retained).sum()} filled")
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([0],[0],color=TRACK_COLORS[t],lw=1.5,label=f"T{t}") for t in sorted(TRACK_COLORS)]+[Line2D([0],[0],color="black",lw=1.5,label="Union / positive core"),Line2D([0],[0],color=yellow,lw=1.5,label="Filled pixels (+12)")],loc="lower center",bbox_to_anchor=(.5,.065),ncol=5,fontsize=7,frameon=False)
    save(fig,"observed_pixel_segmentation")
    audit=dict(pair=pair,timestamp=str(dates.iloc[i]),baseline=str(a.baseline),r1=str(a.r1),detected=int(detected.sum()),tracked=int((owners>0).sum()),filtered=int(old.sum()),recovered=int(recovered.sum()),roi=int(roi.sum()),raw_core=int(raw.sum()),retained_islands=int(retained.sum()),final_pixels=int(final.sum()),filled_pixels=int((final&~retained).sum()),segmentation_replay_exact=True,track_colors=TRACK_COLORS,rd_limits=[-600,600],invalid_color="black",filled_pixel_color=yellow,figure_style="unified_colors_v2",track_ids=[int(t) for t in np.unique(recowners) if t>0],settings=settings)
    (a.out/"annual_figure_audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(json.dumps(audit,indent=2))
if __name__=="__main__":main()
