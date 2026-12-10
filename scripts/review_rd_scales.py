"""Read-only RD intensity diagnostics for the T132/T133 example.
Display limits never alter detection, ownership or segmentation.
"""
import argparse
from pathlib import Path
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
from cme_pipeline.live_detection import _smooth_and_z

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--pairs",type=int,nargs="+",default=[568,569,288])
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    root=a.run/"stage_runs"
    pre=root/"01_02_preprocessing_detection/01_preprocessing/data/acquisition/preprocessed"
    tr=root/"03_05_tracking_association_gates/03_tracking/data"
    m=pd.read_csv(pre/"01_rd_manifest.csv")
    tm=pd.read_csv(tr/"tables/live_observation_manifest.csv")
    assert m.pair_index.is_unique and np.array_equal(m.pair_index,tm.pair_index)
    idx=dict(zip(m.pair_index.astype(int),range(len(m))))
    def load(path):return np.load(path,mmap_mode="r",allow_pickle=False)
    rd=load(pre/"north_up_RD_DNs_per_second.npy")
    valid=load(pre/"north_up_pair_valid_masks.npy")
    own=load(tr/"arrays/track_ownership_masks.npy")
    assert rd.shape==valid.shape==(len(m),256,256)
    assert own.shape==(len(m),64,64)
    summary=pd.read_csv(root/"01_02_preprocessing_detection/02_detection/data/raw/frame_detection_summary.csv")
    assert np.array_equal(summary.pair_index,m.pair_index)
    records=[]
    def stats(x):
        if not len(x):return {"n":0,"std":np.nan,"abs_p95":np.nan,"abs_p99":np.nan,"abs_max":np.nan}
        return dict(n=len(x),std=float(np.std(x)),abs_p95=float(np.percentile(np.abs(x),95)),abs_p99=float(np.percentile(np.abs(x),99)),abs_max=float(np.max(np.abs(x))))
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"pdf.fonttype":42})
    with PdfPages(a.out/"RD_scale_comparison.pdf") as pdf:
        for pair in a.pairs:
            i=idx[pair]
            image=np.asarray(rd[i],dtype=np.float64)
            good=np.asarray(valid[i],dtype=bool)&np.isfinite(image)
            z,_,mu,sd=_smooth_and_z(image,good,denoiser="gaussian")
            if z is None:raise ValueError(f"Invalid standardized RD at pair {pair}")
            np.testing.assert_allclose([mu,sd],[summary.iloc[i].frame_z_mean,summary.iloc[i].frame_z_std],rtol=1e-9,atol=1e-9)
            tids=(46,) if pair==288 else (132,133)
            regions=[("Valid frame",good)]+[(f"T{t}",good&np.repeat(np.repeat(own[i]==t,4,axis=0),4,axis=1)) for t in tids]
            for name,region in regions:
                records.append(dict(pair=pair,stamp=m.iloc[i].end_time,region=name,**stats(image[region]),z_abs_p95=float(np.percentile(np.abs(z[region]),95)) if region.any() else np.nan))
            fig,axes=plt.subplots(2,5,figsize=(14,6.3))
            views=[(image,600,"RD +/-600"),(image,300,"RD +/-300"),(image,150,"RD +/-150"),(image,75,"RD +/-75"),(z,3,"Smoothed Z +/-3")]
            for j,(data,lim,title) in enumerate(views):
                for row in range(2):
                    ax=axes[row,j]
                    im=ax.imshow(np.ma.masked_where(~good|~np.isfinite(data),data),origin="lower",extent=(0,256,0,256),cmap=get_rd_cmap(),vmin=-lim,vmax=lim,interpolation="nearest")
                    ax.set(xlim=(0,256),ylim=(0,256),aspect="equal",xticks=[],yticks=[])
                    if row==0:ax.set_title(title)
                    else:
                        for t in tids:
                            yy,xx=np.nonzero(own[i]==t)
                            if not len(xx):continue
                            color=track_color(t)
                            ax.add_collection(PatchCollection([Rectangle((4*x,4*y),4,4) for y,x in zip(yy,xx)],facecolor="none",edgecolor=color,linewidth=.75))
                        fig.colorbar(im,ax=ax,orientation="horizontal",fraction=.045,pad=.06,label="Z-score" if j==4 else "DN/s")
            axes[0,0].set_ylabel("Signal only")
            axes[1,0].set_ylabel("Track patches")
            fig.suptitle(f"Pair {pair} | {m.iloc[i].end_time} UTC | same observation, different display limits")
            fig.legend(handles=[Rectangle((0,0),1,1,fill=False,edgecolor=track_color(t),label=f"T{t}") for t in tids],loc="lower center",ncol=len(tids),frameon=False)
            fig.tight_layout(rect=(0,.04,1,.94))
            pdf.savefig(fig,dpi=220)
            fig.savefig(a.out/f"pair_{pair}_RD_scales.png",dpi=160)
            plt.close(fig)
    d=pd.DataFrame(records)
    d.to_csv(a.out/"RD_signal_statistics.csv",index=False)
    print(d.to_string(index=False))
if __name__=="__main__":main()
