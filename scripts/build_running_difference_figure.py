"""Figure 3.2: four panels using the exact archived Chapter 4 benchmark RD."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.wcs import WCS
from cme_pipeline.north_up_preprocessing import (
    calibrate_no_msb,load_cor2_mask,downsample_static_mask,
    historical_central_occulter,reproject_historical,
)
from cme_pipeline.stages.segmentation.visualization import get_rd_cmap,VMIN_RD,VMAX_RD

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--audit",type=Path,default=Path("Figures/annual_pipeline_v1/annual_figure_audit.json"))
    a=p.parse_args()
    audit=json.loads(a.audit.read_text())
    assert a.baseline.resolve()==Path(audit["baseline"]).resolve()
    assert audit["pair"]==10988
    def unique(name):
        hits=list(a.baseline.rglob(name))
        if len(hits)!=1:raise ValueError((name,hits))
        return hits[0]
    manifest=unique("01_rd_manifest.csv")
    m=pd.read_csv(manifest)
    hits=np.flatnonzero(m.pair_index.eq(audit["pair"]))
    assert len(hits)==1
    i=int(hits[0]); row=m.iloc[i]
    actual_time=pd.to_datetime(row.end_time,utc=True)
    expected_time=pd.to_datetime(audit["timestamp"],utc=True)
    print(f"Pair {audit['pair']}: manifest={actual_time}, audit={expected_time}",flush=True)
    if actual_time != expected_time:
        raise ValueError(f"Observation timestamp mismatch: {actual_time} != {expected_time}")
    assert row.unit=="DN/s"
    def frame(name):
        hits=list(a.baseline.rglob(name))
        if not hits:raise FileNotFoundError(name)
        values=[]
        for path in hits:
            arr=np.load(path,mmap_mode="r",allow_pickle=False)
            assert arr.shape==(len(m),256,256)
            values.append(np.array(arr[i]))
        assert all(np.array_equal(values[0],x,equal_nan=True) for x in values[1:])
        return values[0]
    rd=frame("north_up_RD_DNs_per_second.npy")
    valid=frame("north_up_pair_valid_masks.npy").astype(bool)
    target=WCS(fits.Header.fromstring(unique("target_wcs_header.txt").read_text(),sep="\n"))
    mask,mask_path,mask_sha=load_cor2_mask()
    native=downsample_static_mask(mask)
    native_occ=historical_central_occulter(native)
    def replay(path):
        image,h=calibrate_no_msb(Path(path))
        assert image.shape==(256,256)
        source=WCS(h).celestial
        aligned,_=reproject_historical(image,source,target,order="bilinear")
        vm,vf=reproject_historical(native.astype(float),source,target,order="nearest-neighbor")
        om,of=reproject_historical(native_occ.astype(float),source,target,order="nearest-neighbor")
        occ=(np.nan_to_num(om)>=.5)&(of>0)
        v=(np.nan_to_num(vm)>=.5)&(vf>0)&np.isfinite(aligned)&~occ
        return np.nan_to_num(aligned,nan=0.).astype(np.float32),v,occ
    before,vb,ob=replay(row.start_file)
    after,va,oa=replay(row.end_file)
    common=vb&va&~(ob|oa)
    np.testing.assert_array_equal(common,valid)
    replay_rd=np.zeros_like(rd)
    replay_rd[common]=after[common]-before[common]
    np.testing.assert_allclose(replay_rd,rd,rtol=1e-6,atol=1e-6)
    assert (VMIN_RD,VMAX_RD)==(-600,600)
    err=float(np.max(np.abs(replay_rd-rd)))
    # Exact full range, not percentile clipping, for the scientific RD panel.
    span=max(float(np.max(np.abs(rd[valid]))),1e-6)
    lim=np.percentile(after[va],[2,98])
    if lim[0]==lim[1]:lim[1]+=1
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"pdf.fonttype":42})
    fig,axs=plt.subplots(2,2,figsize=(7.4,7.2),layout="constrained")
    ax=axs.ravel()
    def show(axis,data,title,cmap,low,high,unit=None):
        cmap=plt.get_cmap(cmap).copy()
        cmap.set_bad("black")
        im=axis.imshow(data,origin="lower",extent=(0,256,0,256),interpolation="nearest",cmap=cmap,vmin=low,vmax=high)
        axis.set(title=title,xticks=[],yticks=[],aspect="equal")
        if unit:
            cb=fig.colorbar(im,ax=axis,shrink=.79,pad=.025)
            cb.set_label(unit,fontsize=8)
            cb.ax.tick_params(labelsize=8)
    show(ax[0],np.ma.masked_where(~va,after),"(a) Current north-up image","gray",*lim,"DN/s")
    # Determine the actual north direction from the saved target WCS.
    center=np.asarray(target.world_to_pixel_values(0.,0.))
    north=np.asarray(target.world_to_pixel_values(0.,.01))-center
    north=north/np.linalg.norm(north)
    assert north[1]>.999 and abs(north[0])<.002
    ax[0].annotate("N",xy=(.86+.15*north[0],.70+.15*north[1]),xytext=(.86,.68),
                   xycoords="axes fraction",color="#ffd54f",ha="center",weight="bold",
                   arrowprops=dict(arrowstyle="->",color="#ffd54f",lw=1.6))
    show(ax[1],valid,"(b) Common validity mask","gray",0,1)
    def label_region(mask,text,xytext,target):
        yy,xx=np.nonzero(mask)
        if not len(xx):raise ValueError("No region for "+text)
        # Pick a real invalid pixel close to the requested label.
        tx,ty=target
        j=np.argmin((xx-tx)**2+(yy-ty)**2)
        ax[1].annotate(text,xy=(xx[j]+.5,yy[j]+.5),xytext=xytext,
                      ha="center",va="center",color="#ffd54f",fontsize=9,
                      bbox=dict(facecolor="#222222",alpha=.9,edgecolor="none",pad=3),
                      arrowprops=dict(arrowstyle="-|>",color="#ffd54f",lw=2.0,mutation_scale=15,shrinkA=4,shrinkB=0))
    occ=(ob|oa)&~valid
    label_region(occ,"Occulter",(190,125),(128,128))
    yy,xx=np.indices(valid.shape)
    outer=(~valid)&~occ&((xx<32)|(xx>223)|(yy<32)|(yy>223))
    label_region(outer,"Detector edge /\nunsupported field",(105,195),(15,240))
    ax[1].set_xlabel("White: valid   |   Black: excluded",fontsize=9)
    masked=np.ma.masked_where(~valid|~np.isfinite(rd),rd)
    show(ax[2],masked,"(c) Signed RD (full range)","gray",-span,span,"DN/s")
    show(ax[3],masked,"(d) RD display (±600 DN/s)",get_rd_cmap(),VMIN_RD,VMAX_RD,"DN/s")
    fig.suptitle(f"{pd.Timestamp(row.end_time):%Y-%m-%d %H:%M} UTC | Annual pair {audit['pair']}",fontsize=11)
    a.out.mkdir(parents=True,exist_ok=True)
    for ext in ("pdf","png"):
        fig.savefig(a.out/f"e12_running_difference.{ext}",dpi=240,bbox_inches="tight")
    plt.close(fig)
    provenance=dict(pair=int(audit["pair"]),timestamp=str(row.end_time),previous_timestamp=str(row.start_time),
        source_run=str(a.baseline),manifest=str(manifest),array_index=i,mask_path=str(mask_path),mask_sha256=mask_sha,
        rd_sha256=hashlib.sha256(rd.tobytes()).hexdigest(),valid_sha256=hashlib.sha256(valid.tobytes()).hexdigest(),
        replay_max_absolute_error=err,validity_exact=True,rd_allclose=True,north_vector=north.tolist(),
        current_display_limits=lim.tolist(),scientific_rd_limits=[-span,span],pipeline_rd_limits=[-600,600],figure_style="simplified_v3",invalid_display="black")
    (a.out/"running_difference_figure_audit.json").write_text(json.dumps(provenance,indent=2)+"\n")
    print(json.dumps(provenance,indent=2))
    print("FIGURE 3.2: PASS")
if __name__=="__main__":main()
