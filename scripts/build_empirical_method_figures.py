"""Build empirical method figures from frozen E08 outputs, without rerunning research stages.
Only archived arrays are displayed; no inferred coarse activation or intermediate pixel cores.
"""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    root=a.run/"stage_runs"
    pre=root/"01_02_preprocessing_detection/01_preprocessing/data/acquisition/preprocessed"
    det=root/"01_02_preprocessing_detection/02_detection/data"
    tr=root/"03_05_tracking_association_gates/03_tracking/data"
    rec=root/"06_recovery/06_recovery/data/arrays"
    seg=root/"07_segmentation/07_segmentation/data/arrays"
    paths={
        "rd":pre/"north_up_RD_DNs_per_second.npy",
        "valid":pre/"north_up_pair_valid_masks.npy",
        "manifest":pre/"01_rd_manifest.csv",
        "tracking_manifest":tr/"tables/live_observation_manifest.csv",
        "raw":det/"raw/patch_state_p04.npy",
        "qc":det/"qc/patch_state_p04.npy",
        "input":tr/"arrays/tracking_input_activation_p04.npy",
        "labels":tr/"arrays/tracking_input_component_labels.npy",
        "owners":tr/"arrays/track_ownership_masks.npy",
        "admitted":rec/"recovered_patch_masks_pipeline_b_full_day.npy",
        "final":seg/"final_pixel_segmentation_union.npy",
        "scores":tr/"tables/normalized_candidate_scores.csv",
        "qc_metrics":det/"p16_spatial_diagnostics/p16_spatial_metrics.csv",
        "qc_decisions":det/"qc/normalized_qc_decisions.csv",
    }
    arrays={k:np.load(v,mmap_mode="r",allow_pickle=False) for k,v in paths.items() if v.suffix==".npy"}
    m=pd.read_csv(paths["manifest"])
    tm=pd.read_csv(paths["tracking_manifest"])
    if not m.pair_index.is_unique or not np.array_equal(m.pair_index,tm.pair_index):
        raise ValueError("Manifest order mismatch")
    index={int(pair):i for i,pair in enumerate(m.pair_index)}
    for k,v in arrays.items():
        side=256 if k in ("rd","valid","final") else 64
        if v.shape!=(len(m),side,side):
            raise ValueError((k,v.shape))
    def ts(i):
        return pd.to_datetime(m.iloc[i].end_time,utc=True).strftime("%Y-%m-%d %H:%M UTC")
    def expand(x):
        return np.repeat(np.repeat(x,4,axis=0),4,axis=1)
    def limit(indices):
        values=np.concatenate([np.abs(arrays["rd"][i][arrays["valid"][i].astype(bool)]) for i in indices])
        values=values[np.isfinite(values)]
        if not len(values): raise ValueError("No finite valid RD values")
        return max(float(np.percentile(values,99)),1e-12)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"pdf.fonttype":42})
    teal="#32c6b5"; orange="#efb34c"; blue="#55a8ef"
    def panel(ax,i,L,title,layers=()):
        rd=np.ma.masked_where(~arrays["valid"][i].astype(bool),arrays["rd"][i])
        ax.imshow(rd,origin="lower",cmap="gray",vmin=-L,vmax=L,interpolation="nearest")
        rgba=np.zeros((256,256,4),dtype=np.float32)
        for mask,color,alpha in layers:
            mask=np.asarray(mask,dtype=bool)
            if mask.shape==(64,64): mask=expand(mask)
            if mask.shape!=(256,256): raise ValueError(mask.shape)
            rgba[mask]=[*to_rgb(color),alpha]
        ax.imshow(rgba,origin="lower",interpolation="nearest")
        ax.set_title(title,fontsize=9,pad=5)
        ax.set_xticks([]);ax.set_yticks([])
        for spine in ax.spines.values(): spine.set_visible(False)
    def save(fig,name):
        fig.savefig(a.out/(name+".pdf"),bbox_inches="tight",dpi=240,pad_inches=.05)
        plt.close(fig)
    audit={}
    # Frozen representative observation previously used in the paper.
    i=index[459]; L=limit([i])
    raw=arrays["raw"][i]>0; qc=arrays["qc"][i]>0
    inp=arrays["input"][i]>0; own=arrays["owners"][i]
    admitted=arrays["admitted"][i].astype(bool); final=arrays["final"][i].astype(bool)
    if np.any(final & ~expand(admitted)):
        raise ValueError("Final pixels outside admitted patches")
    counts=[int(qc.sum()),int((own>0).sum()),int(admitted.sum()),int(final.sum())]
    if counts!=[160,158,158,1741]:
        raise ValueError(("Unexpected frozen benchmark counts",counts))
    ids=[int(x) for x in np.unique(own) if x>0]
    cmap=plt.get_cmap("tab20")
    colors={tid:cmap(j%20)[:3] for j,tid in enumerate(ids)}
    # Compact image-based pipeline overview; archived stages, no toy masks.
    fig,axes=plt.subplots(1,5,figsize=(10,2.65))
    specs=[
        ("(a) Running difference",[]),
        ("(b) Patch detection",[(qc,teal,.58)]),
        ("(c) Patch tracking",[(own==tid,colors[tid],.8) for tid in ids]),
        ("(d) Track filtering",[(admitted,teal,.58)]),
        ("(e) Pixel segmentation",[(final,teal,.8)]),
    ]
    for ax,(title,layers) in zip(axes,specs):panel(ax,i,L,title,layers)
    fig.subplots_adjust(left=.01,right=.99,top=.84,bottom=.16,wspace=.05)
    fig.text(.5,.045,ts(i)+"  |  Pair 459  |  RD range: +/- %.1f DN/s"%L,ha="center",fontsize=9)
    save(fig,"processing_pipeline")
    # Detection figure does not claim P16/P08 outputs if not archived.
    fig,axes=plt.subplots(1,3,figsize=(7.2,2.65))
    for ax,title,layers in zip(axes,["(a) Running difference","(b) Detected P04 patches","(c) Tracking input"],[[],[(qc,teal,.62)],[(inp,teal,.62)]]):
        panel(ax,i,L,title,layers)
    fig.subplots_adjust(top=.85,bottom=.16,wspace=.06)
    fig.text(.5,.045,ts(i)+"  |  Detected: %d patches; tracking input: %d"%(qc.sum(),inp.sum()),ha="center",fontsize=9)
    save(fig,"observed_patch_detection")
    # Segmentation: show only archived admitted and final masks, not fabricated cores.
    fig,axes=plt.subplots(1,3,figsize=(7.2,2.65))
    for ax,title,layers in zip(axes,["(a) Running difference","(b) Filtered patches","(c) Final pixels"],[[],[(admitted,teal,.55)],[(final,teal,.85)]]):
        panel(ax,i,L,title,layers)
    fig.subplots_adjust(top=.85,bottom=.16,wspace=.06)
    fig.text(.5,.045,ts(i)+"  |  %d patches; %d final pixels"%(admitted.sum(),final.sum()),ha="center",fontsize=9)
    save(fig,"observed_pixel_segmentation")
    audit["representative"]={"pair":459,"timestamp":ts(i),"counts":counts,"rd_limit":L,"tracking_input":int(inp.sum())}
    # Join actual QC decisions and metrics. Select median-ranked activity examples.
    q=pd.read_csv(paths["qc_metrics"]).merge(pd.read_csv(paths["qc_decisions"]),on="pair_index",validate="one_to_one",suffixes=("","_decision"))
    if not pd.to_datetime(q.end_time,utc=True,format="mixed").eq(pd.to_datetime(q.end_time_decision,utc=True,format="mixed")).all():
        raise ValueError("QC timestamps differ")
    q=q.loc[pd.to_datetime(q.end_time,utc=True,format="mixed").dt.strftime("%Y%m").eq("201012")].copy()
    if not np.allclose(q.p16_normalized_weighted_tile_variance,q.normalized_variance,equal_nan=True):
        raise ValueError("QC variance mismatch")
    def choose(rows,key):
        rows=rows.loc[np.isfinite(rows[key])].sort_values([key,"pair_index"])
        if rows.empty: raise ValueError("No QC examples: "+key)
        return rows.iloc[(len(rows)-1)//2]
    qc_examples=[
        ("Valid",choose(q.loc[q.qc_status.eq("VALID")],"normalized_variance")),
        ("Global activation",choose(q.loc[q.original_status.eq("GLOBAL_ACTIVATION")],"p16_active_fraction")),
        ("Spatial QC rejection",choose(q.loc[q.original_status.eq("VALID") & q.normalized_variance.lt(1.5)],"normalized_variance")),
    ]
    indices=[index[int(r.pair_index)] for _,r in qc_examples]
    Lq=limit(indices)
    fig,axes=plt.subplots(2,3,figsize=(7.4,5.1))
    qa=[]
    for j,((name,r),k) in enumerate(zip(qc_examples,indices)):
        active=arrays["raw"][k]>0
        panel(axes[0,j],k,Lq,name)
        panel(axes[1,j],k,Lq,"Stored raw P04",[(active,teal if j==0 else orange,.65)])
        v=float(r.normalized_variance)
        msg="Q = %.2f"%v if np.isfinite(v) else "Q unavailable"
        axes[1,j].set_xlabel(ts(k)+"\n"+msg+"; %d active patches"%active.sum(),fontsize=8)
        qa.append({"pair":int(r.pair_index),"timestamp":ts(k),"status":str(r.qc_status),"original_status":str(r.original_status),"variance":v if np.isfinite(v) else None,"raw_active_patches":int(active.sum())})
    fig.subplots_adjust(wspace=.09,hspace=.18,bottom=.15,top=.94)
    fig.text(.5,.025,"Common RD range: +/- %.1f DN/s; stored raw state, not reconstructed pre-QC activation"%Lq,ha="center",fontsize=8)
    save(fig,"observed_frame_qc")
    audit["qc_examples"]=qa
    audit["qc_rd_limit"]=Lq
    # Require actual direct-overlap partition decisions and final assigned patches.
    scores=pd.read_csv(paths["scores"])
    selected=scores.loc[(scores.direct_overlap_patches>0)&scores.final_ownership_outcome.eq("PARTITIONED")]
    candidates=[]
    for (pair,cid),g in selected.groupby(["pair_index","component_id"]):
        pair=int(pair);cid=int(cid);k=index[pair]
        if k==0 or not ts(k).startswith("2010-12"): continue
        comp=arrays["labels"][k]==cid
        if not comp.any(): continue
        cur=arrays["owners"][k];prev=arrays["owners"][k-1]
        tids=sorted(int(t) for t in g.track_id.unique() if np.any(comp&(cur==int(t))) and np.any(comp&(prev==int(t))))
        if len(tids)!=2: continue
        # Verify direct contact in immediately preceding observation, and exclude other owners.
        if set(np.unique(cur[comp]))-set([0]+tids): continue
        n=[int(np.sum(comp&(cur==t))) for t in tids]
        candidates.append((min(n),sum(n),pair,cid,tids))
    if not candidates:
        raise ValueError("No verified two-track partition example; do not substitute a toy figure.")
    _,_,pair,cid,tids=sorted(candidates,key=lambda x:(-x[0],-x[1],x[2],x[3]))[0]
    k=index[pair];comp=arrays["labels"][k]==cid
    cur=arrays["owners"][k];prev=arrays["owners"][k-1]
    Lt=limit([k-1,k])
    fig,axes=plt.subplots(1,3,figsize=(7.4,3.0))
    cols=[blue,orange]
    panel(axes[0],k-1,Lt,"(a) Previous tracks",[(prev==t,c,.8) for t,c in zip(tids,cols)])
    panel(axes[1],k,Lt,"(b) Shared component",[(comp,"#eeeeee",.7)])
    panel(axes[2],k,Lt,"(c) Final patch assignment",[(comp&(cur==t),c,.85) for t,c in zip(tids,cols)])
    for ax,j in zip(axes,[k-1,k,k]): ax.set_xlabel(ts(j),fontsize=8)
    fig.legend(handles=[Patch(facecolor=c,label="Track %d"%t) for t,c in zip(tids,cols)],loc="lower center",ncol=2,frameon=False,bbox_to_anchor=(.5,.015))
    fig.subplots_adjust(top=.87,bottom=.23,wspace=.08)
    save(fig,"observed_patch_assignment")
    audit["assignment"]={"previous_pair":int(m.iloc[k-1].pair_index),"pair":pair,"timestamp":ts(k),"component_id":cid,"tracks":tids,"component_patches":int(comp.sum()),"assigned_patches":[int(np.sum(comp&(cur==t))) for t in tids],"rd_limit":Lt,"eligible_examples":len(candidates)}
    sources={}
    for name,path in paths.items():
        with path.open("rb") as f: sources[name]={"path":str(path.resolve()),"sha256":hashlib.file_digest(f,"sha256").hexdigest()}
    audit["sources"]=sources
    audit["limitations"]=["P16/P08 activation and intermediate segmentation cores not rendered because not loaded from verified archives.","QC raw arrays may contain sentinel states on rejected frames; raw positive counts are not necessarily preliminary global activation counts.","Assignment shows final stored ownership, not the intermediate partition before fragment removal."]
    (a.out/"empirical_method_figure_sources.json").write_text(json.dumps(audit,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in audit.items() if k!="sources"},indent=2,allow_nan=False))

if __name__=="__main__":
    main()
