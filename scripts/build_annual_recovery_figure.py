"""Figure 4.5: annual R1 recovery, using saved exact search gates and masks."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Patch
from matplotlib.collections import PatchCollection
from matplotlib import patheffects
from scipy.ndimage import gaussian_filter
from astropy.io import fits
from astropy.wcs import WCS
from cme_pipeline.utils.geometry import compute_wcs_rasters,circular_diff_deg,minimal_circular_enclosing_arc
from cme_pipeline.stages.segmentation.visualization import get_rd_cmap,VMIN_RD,VMAX_RD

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
    b=Path(src["baseline"]); r=Path(src["r1"]); pair=10988
    assert src["pair"]==pair
    assert Path(json.loads((r/"ablation_summary.json").read_text())["baseline"]).resolve()==b.resolve()
    def unique(root,name):
        hits=sorted(root.rglob(name))
        if len(hits)!=1:raise ValueError((name,hits))
        return hits[0]
    m=pd.read_csv(unique(b,"01_rd_manifest.csv"))
    assert m.pair_index.is_unique
    lookup={int(p):i for i,p in enumerate(m.pair_index)}
    i=lookup[pair]
    stamp=pd.to_datetime(m.iloc[i].end_time,utc=True)
    assert stamp==pd.to_datetime(src["timestamp"],utc=True)
    def load(root,name,side):
        hits=sorted(root.rglob(name)); assert hits,name
        arr=np.load(hits[0],mmap_mode="r",allow_pickle=False)
        assert arr.shape==(len(m),side,side)
        for h in hits[1:]:
            other=np.load(h,mmap_mode="r",allow_pickle=False)
            assert arr.shape==other.shape and np.array_equal(arr[i],other[i],equal_nan=True),name
        return arr
    rd_all=load(b,"north_up_RD_DNs_per_second.npy",256)
    val_all=load(b,"north_up_pair_valid_masks.npy",256)
    owners_all=load(b,"track_ownership_masks.npy",64)
    rec_all=load(r,"recovery_ownership_masks.npy",64)
    old=load(b,"recovered_patch_masks_pipeline_b_full_day.npy",64)[i].astype(bool)
    new=load(r,"recovered_patch_masks_pipeline_b_full_day.npy",64)[i].astype(bool)
    bp=load(b,"final_pixel_segmentation_union.npy",256)[i].astype(bool)
    fp=load(r,"final_pixel_segmentation_union.npy",256)[i].astype(bool)
    own=owners_all[i]; rec=rec_all[i]
    expand=lambda mask:np.repeat(np.repeat(mask,4,axis=0),4,axis=1)
    assert np.array_equal(rec>0,new) and np.all(rec[old]==own[old])
    assert not np.any(old&~new) and not np.any(bp&~fp)
    assert not np.any(old&~(own>0)) and not np.any(bp&~expand(old)) and not np.any(fp&~expand(new))
    assert [int(x.sum()) for x in (old,new&~old,new,bp,fp)]==[117,111,228,1254,2782]
    tids=sorted(int(t) for t in np.unique(rec) if t>0)
    assert tids==src["track_ids"]==[2872,2877,2878]
    assert np.array_equal(old,own>0)
    # Saved diagnostics are the authoritative bounds, not guessed sectors.
    rows=pd.read_csv(unique(r,"r1_track_frames.csv"))
    current=rows.loc[rows.pair_index.eq(pair)]
    assert current.track_id.is_unique and set(current.track_id)==set(tids)
    assert current.f_idx.eq(i).all()
    wcs=WCS(fits.Header.fromstring(unique(b,"target_wcs_header.txt").read_text(),sep="\n"))
    sx,sy=map(float,wcs.world_to_pixel_values(0.,0.))
    g=compute_wcs_rasters(wcs=wcs,center_xy=(sx,sy),patch_size=4)
    pa,rad=g["patch_pa"],g["patch_rad"]
    # Tracking loader's exact usable-mask and Z calculation for one frame.
    def cache(k):
        image=np.asarray(rd_all[k],dtype=np.float32)
        valid=np.asarray(val_all[k],bool)
        den=gaussian_filter(valid.astype(float),1.,mode="constant",cval=0.)
        num=gaussian_filter(np.where(valid,image,0.),1.,mode="constant",cval=0.)
        good=valid&(den>0)
        smooth=np.full(image.shape,np.nan,dtype=np.float32)
        smooth[good]=(num[good]/den[good]).astype(np.float32)
        v=smooth[good&np.isfinite(smooth)]
        z=np.zeros(image.shape,dtype=np.float32)
        if v.size and float(v.std())>0:z[good]=(smooth[good]-float(v.mean()))/float(v.std())
        frac=valid.reshape(64,4,64,4).transpose(0,2,1,3).mean(axis=(2,3))
        return good,smooth,z,frac
    good,smooth,z,frac=cache(i)
    raw_summary=sorted(h for h in b.rglob("frame_detection_summary.csv") if "raw" in h.parts)
    assert len(raw_summary)==1,raw_summary
    th=pd.read_csv(raw_summary[0])
    assert th.pair_index.is_unique
    t24=float(th.loc[th.pair_index.eq(pair),"T24_p04"].iloc[0])
    with np.errstate(all="ignore"):
        global_mean=np.nanmean(z.reshape(64,4,64,4).transpose(0,2,1,3).reshape(64,64,16),axis=2)
    cfg=json.loads((r/"stage_runs/06_recovery/config_snapshot.json").read_text())["recovery"]
    assert float(cfg["inner_radius_px"])==16.326
    assert float(cfg.get("radial_window_px",13.35))==13.35
    assert float(cfg.get("pa_margin_deg",5.))==5.
    # Obtain original tracking states through saved stage output metadata.
    from cme_pipeline.core.run_layout import verify_stage
    tr_root=b/"stage_runs/03_05_tracking_association_gates"
    tr_meta=verify_stage(tr_root,"tracking")
    states=pd.read_csv(tr_root/tr_meta["outputs"]["track_states"]["path"])
    observed=states.loc[states.state.eq("OBSERVED")]
    info={}; gray=np.zeros((64,64),bool)
    for t in tids:
        row=current.loc[current.track_id.eq(t)].iloc[0]
        start,end,center,span=map(float,[row.bg_pa_s,row.bg_pa_e,row.bg_c_pa,row.bg_span])
        lo,hi=map(float,[row.r_gate_min,row.r_gate_max])
        assert np.isclose(lo,16.326)
        gate=(rad>=lo)&(rad<=hi)&(np.abs(circular_diff_deg(pa,center))<=span/2)
        orig=own==t; final=rec==t; added=final&~orig
        assert int(gate.sum())==int(row.n_roi)
        assert int(orig.sum())==int(row.n_seed) and int(final.sum())==int(row.n_final)
        assert not np.any(added&~gate)
        prev=rows.loc[(rows.track_id==t)&(rows.pair_index<pair)].sort_values("pair_index")
        prev_pair=None
        for previous in prev.iloc[::-1].itertuples():
            k=lookup[int(previous.pair_index)]
            support=expand(rec_all[k]==t)&cache(k)[0]
            if support.any():
                arc=minimal_circular_enclosing_arc(g["pa_raster"][support],margin_deg=0.)
                prev_pair=int(previous.pair_index)
                expected=[(arc["arc_start"]-5)%360,(arc["arc_end"]+5)%360]
                break
        hist=observed.loc[(observed.track_id==t)&(observed.pair_index<=pair)].sort_values("pair_index")
        assert not hist.empty and int(hist.iloc[-1].pair_index)==pair
        cur=hist.iloc[-1]
        if prev_pair is None:expected=[(float(cur.pa_min)-5)%360,(float(cur.pa_max)+5)%360]
        np.testing.assert_allclose(circular_diff_deg([start,end],expected),0,atol=1e-7)
        rf="radial_front" if "radial_front" in hist.columns else "front_radius"
        past=hist.iloc[:-1]
        if len(past)>=2:
            p0,p1=past.iloc[-2],past.iloc[-1]
            speed=(float(p1[rf])-float(p0[rf]))/max((int(p1.pair_index)-int(p0.pair_index))*.5,.1)
            predicted=float(p1[rf])+max(0.,speed)*(pair-int(p1.pair_index))*.5
        elif len(past):predicted=float(past.iloc[-1][rf])
        else:predicted=float(cur[rf])
        np.testing.assert_allclose(hi,predicted+13.35,atol=1e-7)
        # Exact foreign-ownership exclusion at the signal-qualified predicate.
        foreign=(own>0)&(own!=t)
        sector=(np.abs(circular_diff_deg(g["pa_raster"],center))<=span/2)&good
        v=smooth[sector&np.isfinite(smooth)]
        if len(v)>1:
            med=float(np.median(v)); mad=float(np.median(np.abs(v-med)))
            scale=1.4826*mad if mad>0 else float(np.std(v,ddof=1))
        else:med,scale=0.,1.
        zl=np.zeros_like(smooth); zl[sector]=(smooth[sector]-med)/max(scale,1e-4)
        blocks=np.where(good,np.abs(zl),np.nan).reshape(64,4,64,4).transpose(0,2,1,3).reshape(64,64,16)
        preforeign=gate&(frac>=.5)&(global_mean>0)&foreign
        excluded=np.zeros_like(gate)
        if preforeign.any():excluded[preforeign]=np.nanpercentile(blocks[preforeign],95,axis=1)>t24
        gray|=excluded
        info[t]=dict(original_patches=int(orig.sum()),added_patches=int(added.sum()),recovered_patches=int(final.sum()),
            original_pixels=int((bp&expand(orig)).sum()),recovered_pixels=int((fp&expand(final)).sum()),
            pa_start=start,pa_end=end,pa_span=span,pa_center=center,r_min=lo,r_max=hi,predicted_front=predicted,
            previous_recovered_pair=prev_pair,previous_tracked_pairs=[int(v) for v in past.pair_index.tail(2)],
            roi_patches=int(gate.sum()),foreign_owned_in_gate=int((gate&foreign).sum()),
            foreign_owned_signal_qualified=int(excluded.sum()),additions_inside_wedge=True)
    assert sum(q["original_pixels"] for q in info.values())==1254
    assert sum(q["recovered_pixels"] for q in info.values())==2782
    # Exact common crop; totals are full-frame counts, report any clipping.
    x0,y0,side=0,0,256
    crop=np.zeros((256,256),bool);crop[y0:y0+side,x0:x0+side]=True
    outside=dict(original_patches=int((old&~crop.reshape(64,4,64,4).transpose(0,2,1,3).all(axis=(2,3))).sum()),
                 recovered_patches=int((new&~crop.reshape(64,4,64,4).transpose(0,2,1,3).all(axis=(2,3))).sum()),
                 original_pixels=int((bp&~crop).sum()),recovered_pixels=int((fp&~crop).sum()))
    print("Support outside full frame:",outside,flush=True)
    colors={2872:"#e08a00",2877:"#33b816",2878:"#b81662"}
    assert (VMIN_RD,VMAX_RD)==(-600,600)
    img=np.ma.masked_where(~np.asarray(val_all[i],bool)|~np.isfinite(rd_all[i]),rd_all[i])
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"pdf.fonttype":42})
    fig,axs=plt.subplots(2,3,figsize=(10,7.1)); ax=axs.ravel()
    def boxes(axis,mask,color,fill=False):
        yy,xx=np.nonzero(mask)
        if len(xx):axis.add_collection(PatchCollection([Rectangle((x*4,y*4),4,4) for y,x in zip(yy,xx)],
            facecolor=color if fill else "none",edgecolor=color,linewidth=.55 if fill else 1.,
            alpha=.5 if fill else 1.,zorder=3 if fill else 5))
    def note(key,total):
        return " · ".join(f"T{t}: {info[t][key]}" for t in tids)+"\n"+total
    titles=["(a) RD","(b) Patches without recovery","(c) Recovery search region","(d) Patches with recovery",
            "(e) Segmentation without recovery","(f) Segmentation with recovery"]
    for axis,title in zip(ax,titles):
        axis.imshow(img,origin="lower",extent=(0,256,0,256),cmap=get_rd_cmap(),vmin=VMIN_RD,vmax=VMAX_RD,interpolation="nearest")
        axis.set(title=title,xlim=(x0,x0+side),ylim=(y0,y0+side),aspect="equal",xticks=[],yticks=[])
        for sp in axis.spines.values():sp.set_visible(False)
    for t in tids:
        q=info[t]; orig=own==t; final=rec==t; added=final&~orig; c=colors[t]
        boxes(ax[1],orig,c);label_track(ax[1],t,orig,colors,old)
        boxes(ax[2],added,c,True)
        boxes(ax[3],added,c,True);boxes(ax[3],orig,c);label_track(ax[3],t,final,colors,new)
        for axis,mask in ((ax[4],bp&expand(orig)),(ax[5],fp&expand(final))):
            if mask.any():axis.contour(mask.astype(float),levels=[.5],origin="lower",extent=(0,256,0,256),colors=[c],linewidths=1.1,zorder=5)
        # Draw boundaries from the actual WCS PA/radius fields (not approximate Euclidean angles).
        diff=circular_diff_deg(g["pa_raster"],q["pa_center"])
        # Boundary of the continuous sector sampled at pixel centers.
        field=np.minimum.reduce([g["radius_raster"]-q["r_min"],q["r_max"]-g["radius_raster"],q["pa_span"]/2-np.abs(diff)])
        ax[2].contour(field,levels=[0],origin="lower",extent=(0,256,0,256),colors=[c],linestyles="--",linewidths=1.4,zorder=6)
        # Place endpoint PA labels beside the visible portion of each radial edge.
        for angle in (q["pa_start"],q["pa_end"]):
            target_r=min(q["r_max"],max(q["r_min"],.75*q["r_max"]))
            yy,xx=np.indices((256,256))
            visible=(xx+.5>=x0+6)&(xx+.5<=x0+side-6)&(yy+.5>=y0+6)&(yy+.5<=y0+side-6)
            radial_ok=(g["radius_raster"]>=q["r_min"])&(g["radius_raster"]<=q["r_max"])
            loss=np.abs(circular_diff_deg(g["pa_raster"],angle))*2+np.abs(g["radius_raster"]-target_r)*.05
            if np.any(visible&radial_ok):
                y,x=np.unravel_index(np.argmin(np.where(visible&radial_ok,loss,np.inf)),loss.shape)
                if abs(float(circular_diff_deg(g["pa_raster"][y,x],angle)))<2:
                    ax[2].text(x+.5,y+.5,f"{angle:.0f}°",color=c,fontsize=7,weight="bold",
                               ha="center",va="center",zorder=11,path_effects=[patheffects.withStroke(linewidth=2,foreground="black")])
        label_track(ax[2],t,final,colors,new)
    if gray.any():boxes(ax[2],gray,"#888888")
    ax[0].set_xlabel(f"{stamp:%Y-%m-%d %H:%M} UTC",fontsize=8)
    ax[1].set_xlabel(note("original_patches","117 patches"),fontsize=8)
    ax[2].set_xlabel("\n".join(f"T{t}: PA {info[t]['pa_start']:.1f}°–{info[t]['pa_end']:.1f}°" for t in tids),fontsize=8)
    ax[3].set_xlabel(note("recovered_patches","228 patches (+111)"),fontsize=8)
    ax[4].set_xlabel(note("original_pixels","1,254 pixels"),fontsize=8)
    ax[5].set_xlabel(note("recovered_pixels","2,782 pixels (+1,528)"),fontsize=8)
    fig.subplots_adjust(left=.02,right=.98,top=.94,bottom=.19,wspace=.08,hspace=.38)
    fig.legend(handles=[Patch(facecolor=colors[t],label=f"T{t}") for t in tids],loc="lower center",bbox_to_anchor=(.5,.105),ncol=3,frameon=False)
    fig.text(.5,.08,"Solid: original patches | Light fill: added by recovery | Dashed: recovery search region (PA ±5°)",ha="center",fontsize=8)
    fig.text(.5,.05,("Gray: signal-qualified patches owned by other tracks | " if gray.any() else "")+"RD: −600 to +600 DN/s | Full-frame counts",ha="center",fontsize=8)
    fig.text(.5,.023,"PA: counterclockwise from solar north | Annual pair 10988 | Full frame",ha="center",fontsize=8)
    a.out.mkdir(parents=True,exist_ok=True)
    for ext in ("pdf","png"):fig.savefig(a.out/f"observed_recovery.{ext}",dpi=240,bbox_inches="tight",pad_inches=.05)
    plt.close(fig)
    audit=dict(pair=pair,timestamp=str(stamp),baseline=str(b),r1=str(r),counts_verified=True,original_patches=117,added_patches=111,recovered_patches=228,
        original_pixels=1254,recovered_pixels=2782,added_pixels=1528,tracks=info,additions_inside_wedge=True,
        foreign_owned_signal_qualified_unique=int(gray.sum()),crop_xy_side=[x0,y0,side],support_not_fully_inside_crop=outside,
        solar_center_wcs_pixel_xy=[sx,sy],solar_center_display_xy=[sx+.5,sy+.5],track_colors=colors,
        gate_source="saved r1_track_frames.csv; verified prior recovered support, radial prediction and patch gate counts",
        exclusion_note="Signal-qualified foreign original ownership before propagation; not a counterfactual count of connected recovery additions.")
    (a.out/"recovery_figure_audit.json").write_text(json.dumps(audit,indent=2,allow_nan=False)+"\n")
    print(json.dumps(audit,indent=2,allow_nan=False))
    print("FIGURE 4.5: PASS")
if __name__=="__main__":main()
