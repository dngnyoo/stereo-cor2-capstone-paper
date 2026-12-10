"""Read-only empirical panels from completed E08 artifacts."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    root=a.run/"stage_runs"
    pre=root/"01_02_preprocessing_detection/01_preprocessing/data/acquisition/preprocessed"
    det=root/"01_02_preprocessing_detection/02_detection/data/qc"
    tr=root/"03_05_tracking_association_gates/03_tracking/data"
    rec=root/"06_recovery/06_recovery/data/arrays"
    seg=root/"07_segmentation/07_segmentation/data/arrays"
    cat=root/"08_catalog/08_catalog/data/tables"
    paths={"rd":pre/"north_up_RD_DNs_per_second.npy",
           "valid":pre/"north_up_pair_valid_masks.npy",
           "detection":det/"patch_state_p04.npy",
           "tracking_input":tr/"arrays/tracking_input_activation_p04.npy",
           "ownership":tr/"arrays/track_ownership_masks.npy",
           "admitted":rec/"recovered_patch_masks_pipeline_b_full_day.npy",
           "segmentation":seg/"final_pixel_segmentation_union.npy",
           "manifest":pre/"01_rd_manifest.csv",
           "tracking_manifest":tr/"tables/live_observation_manifest.csv",
           "events":cat/"evaluation_event_catalog.csv",
           "frames":cat/"evaluation_frame_measurements.csv"}
    arrays={k:np.load(v,mmap_mode="r",allow_pickle=False) for k,v in paths.items() if v.suffix==".npy"}
    manifest=pd.read_csv(paths["manifest"])
    tracking=pd.read_csv(paths["tracking_manifest"])
    events=pd.read_csv(paths["events"])
    frames=pd.read_csv(paths["frames"])
    if not manifest.pair_index.is_unique or not tracking.pair_index.is_unique:
        raise ValueError("Duplicate pair indices")
    if not np.array_equal(manifest.pair_index,tracking.pair_index):
        raise ValueError("Manifest mismatch")
    n=len(manifest)
    for k,v in arrays.items():
        shape=(n,256,256) if k in ("rd","valid","segmentation") else (n,64,64)
        if v.shape!=shape: raise ValueError((k,v.shape,shape))
    idx={int(x):i for i,x in enumerate(manifest.pair_index)}
    # Select the largest segmented observation on Dec 12, a development
    # example, not a randomly selected independent validation case.
    date=pd.to_datetime(frames.timestamp,utc=True,format="mixed").dt.strftime("%Y%m%d")
    day=frames.loc[date.eq("20101212")].sort_values(
        ["segmented_pixels","pair_index","event_id"],ascending=[False,True,True])
    if day.empty: raise ValueError("No Dec 12 observations")
    chosen=day.iloc[0]
    event=chosen.event_id
    history=frames.loc[frames.event_id.eq(event)].sort_values("pair_index")
    selected=[int(history.iloc[0].pair_index),int(chosen.pair_index),int(history.iloc[-1].pair_index)]
    selected=list(dict.fromkeys(selected))
    # Stable colors for track IDs across all displayed observations.
    ids=sorted({int(x) for pair in selected for x in np.unique(arrays["ownership"][idx[pair]]) if x>0})
    cmap=plt.get_cmap("tab20")
    colors={x:cmap(j%20) for j,x in enumerate(ids)}
    def expand(m): return np.repeat(np.repeat(m,4,axis=0),4,axis=1)
    # One common symmetric RD display scale across the selected frames.
    values=np.concatenate([np.abs(arrays["rd"][idx[p]][arrays["valid"][idx[p]].astype(bool)]) for p in selected])
    values=values[np.isfinite(values)]
    limit=float(np.percentile(values,99)) if len(values) else 1.
    if limit<=0: limit=1.
    fig,axes=plt.subplots(len(selected),5,figsize=(10,2.25*len(selected)),squeeze=False)
    titles=["Running difference","QC P04 detection","Track ownership","Admitted ROI","Pixel segmentation"]
    audit=[]
    for row,pair in enumerate(selected):
        i=idx[pair]
        valid=arrays["valid"][i].astype(bool)
        rd=np.ma.masked_where(~valid,arrays["rd"][i])
        detected=arrays["detection"][i]>0
        own=arrays["ownership"][i]
        admitted=arrays["admitted"][i].astype(bool)
        final=arrays["segmentation"][i].astype(bool)
        # Explicitly check geometric containment of final mask in admitted ROI.
        if np.any(final & ~expand(admitted)): raise ValueError("Final mask outside admitted ROI")
        for j,ax in enumerate(axes[row]):
            ax.imshow(rd,origin="lower",cmap="gray",vmin=-limit,vmax=limit,interpolation="nearest")
            ax.set_xticks([]);ax.set_yticks([])
            if row==0: ax.set_title(titles[j],fontsize=9)
        for j,mask in [(1,expand(detected)),(3,expand(admitted)),(4,final)]:
            rgba=np.zeros((256,256,4),float)
            rgba[mask]=[0.1,0.8,0.65,0.55]
            axes[row,j].imshow(rgba,origin="lower",interpolation="nearest")
        rgba=np.zeros((256,256,4),float)
        for tid in ids:
            rgba[expand(own==tid)]=[*colors[tid][:3],.75]
        axes[row,2].imshow(rgba,origin="lower",interpolation="nearest")
        ts=str(manifest.iloc[i].end_time)
        axes[row,0].set_ylabel(f"Pair {pair}\n{ts[:10]}\n{ts[11:19]} UTC",fontsize=8)
        audit.append({"pair_index":pair,"timestamp":ts,"detection_patches":int(detected.sum()),
                      "owned_patches":int((own>0).sum()),"admitted_patches":int(admitted.sum()),
                      "segmented_pixels":int(final.sum())})
    fig.subplots_adjust(wspace=.05,hspace=.12,left=.10,right=.99,top=.91,bottom=.05)
    fig.savefig(a.out/"observed_pipeline_case.pdf",bbox_inches="tight",dpi=220)
    plt.close(fig)
    # Event-specific height-time series, no external reference or fitted values invented.
    t=pd.to_datetime(history.timestamp,utc=True,format="mixed")
    hours=(t-t.iloc[0]).dt.total_seconds()/3600
    fig,ax=plt.subplots(figsize=(6,3.3))
    ax.plot(hours,history.front_rsun,"o-",label="Observed mask front")
    ax.set(xlabel="Hours since first evaluation mask",ylabel="Front radius (solar radii)")
    ax.grid(alpha=.2);ax.legend(frameon=False)
    fig.savefig(a.out/"observed_height_time.pdf",bbox_inches="tight")
    plt.close(fig)
    hashes={}
    for k,v in paths.items():
        with v.open("rb") as f: hashes[k]={"path":str(v.resolve()),"sha256":hashlib.file_digest(f,"sha256").hexdigest()}
    report={"event_id":str(event),"selection":"Largest event-frame segmented pixel count on 2010-12-12; first, peak-on-date, last evaluation observations; global stage overlays",
            "rd_abs_percentile_99":limit,"frames":audit,"sources":hashes}
    (a.out/"observation_figure_sources.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="sources"},indent=2))

if __name__=="__main__":
    main()
