"""Build result figures from completed runs; no changes to research artifacts."""
import argparse
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--e04",type=Path,required=True)
    p.add_argument("--e05",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    sources={}
    def read(root,name):
        paths=list(root.rglob(name))
        if len(paths)!=1: raise ValueError((name,paths))
        path=paths[0]
        with path.open("rb") as f: sources[str(path.resolve())]=hashlib.file_digest(f,"sha256").hexdigest()
        return pd.read_csv(path)
    def save(fig,name):
        fig.tight_layout()
        fig.savefig(a.out/(name+".pdf"),bbox_inches="tight")
        plt.close(fig)
    plt.rcParams.update({"font.size":10,"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
    q=read(a.e04,"p16_spatial_metrics.csv")
    d=read(a.e04,"normalized_qc_decisions.csv")
    q=q.merge(d,on="pair_index",validate="one_to_one",suffixes=("","_decision"))
    times=pd.to_datetime(q.end_time,utc=True,format="mixed")
    dt=pd.to_datetime(q.end_time_decision,utc=True,format="mixed")
    if not times.eq(dt).all(): raise ValueError("QC timestamps disagree")
    q=q.loc[times.dt.strftime("%Y%m").eq("201012")].copy()
    v=q.p16_normalized_weighted_tile_variance
    if not np.allclose(v,q.normalized_variance,equal_nan=True): raise ValueError("Variance mismatch")
    eligible=q.original_status.eq("VALID") & np.isfinite(v)
    reject=eligible & v.lt(1.5)
    print("QC status counts (December evaluation period):")
    print(q.groupby(["original_status","qc_status"]).size().to_string())
    print("Finite spatial QC eligible:",int(eligible.sum()),"below threshold:",int(reject.sum()))
    fig,axes=plt.subplots(2,1,figsize=(7,5.5))
    x=pd.to_datetime(q.end_time,utc=True,format="mixed")
    for mask,label,color in [(eligible&~reject,"At or above threshold","#377e9b"),(reject,"Below threshold","#b94a40")]:
        axes[0].scatter(x[mask],v[mask],s=7,label=label,color=color)
        axes[1].scatter(q.loc[mask,"p16_active_fraction"],v[mask],s=9,label=label,color=color,alpha=.7)
    for ax in axes:
        ax.axhline(1.5,color="black",linestyle="--",linewidth=1,label="QC threshold = 1.5")
        ax.set_ylabel("Normalized tile variance")
        ax.set_yscale("symlog",linthresh=.1)
    axes[0].legend(frameon=False,fontsize=8,ncol=2)
    axes[0].set_xlabel("Date (UTC)")
    axes[1].set_xlabel("P16 active fraction")
    save(fig,"spatial_qc_diagnostics")
    pairs=[("Ours","SEEDS"),("Ours","CACTus"),("Ours","MVCC_CORSET_morphology"),
           ("SEEDS","CACTus"),("SEEDS","MVCC_CORSET_morphology"),("CACTus","MVCC_CORSET_morphology")]
    labels=["Proposed–SEEDS","Proposed–CACTus","Proposed–MVCC","SEEDS–CACTus","SEEDS–MVCC","CACTus–MVCC"]
    policies=["time_only","time_pa","angular"]
    policy_names=["Time-only","Time–PA","Angular"]
    def get(df,left,right,policy):
        r=df.loc[df.catalog_a.eq(left)&df.catalog_b.eq(right)&df.policy.eq(policy)]
        if len(r)!=1 or r.iloc[0].status!="SCORED": raise ValueError((left,right,policy))
        return r.iloc[0]
    e04=read(a.e04,"subset_event_summary.csv")
    e05=read(a.e05,"subset_event_summary.csv")
    fig,axes=plt.subplots(2,1,figsize=(7,6.2),sharex=True)
    x=np.arange(len(pairs));w=.24
    for ax,df,title in zip(axes,[e04,e05],["December 2010","September–November 2011"]):
        for j,policy in enumerate(policies):
            ax.bar(x+(j-1)*w,[get(df,*pair,policy).agreement_dice for pair in pairs],w,label=policy_names[j])
        ax.set(title=title,ylabel="Event agreement Dice",ylim=(0,1))
    axes[0].legend(frameon=False,ncol=3,fontsize=9)
    axes[-1].set_xticks(x,labels,rotation=25,ha="right")
    save(fig,"event_matching_agreement")
    fig,ax=plt.subplots(figsize=(7,3.6))
    for i,(df,title) in enumerate([(e04,"December 2010"),(e05,"September–November 2011")]):
        rows=[get(df,*pair,"angular") for pair in pairs]
        bars=ax.bar(x+(i-.5)*.36,[r.mean_matched_iou for r in rows],.36,label=title)
        ax.bar_label(bars,labels=[str(int(r.matched)) for r in rows],fontsize=7,padding=2)
    ax.set_xticks(x,labels,rotation=25,ha="right")
    ax.set(ylabel="Mean matched angular IoU",ylim=(0,1.13))
    ax.legend(frameon=False,fontsize=9)
    save(fig,"matched_event_angular_iou")
    # Previously reported single-run resource observations. These are explicitly
    # transcribed from E04/E07/E08 benchmark records, not computed from the CSVs.
    resource={
        "source":"Previously recorded E04/E07/E08 resource observations; original resource logs require final verification",
        "E05_catalog":{"original_s":920.27,"optimized_s":188.87,"original_rss_gib":115.28,"optimized_rss_gib":4.94},
        "E05_validation":{"original_s":1009.24,"optimized_s":166.56,"original_rss_gib":115.45,"optimized_rss_gib":4.94},
        "E04_E08_full":{"original_s":1350.39,"optimized_s":977.86,"original_rss_gib":7.72,"optimized_rss_gib":2.93}}
    fig,axes=plt.subplots(1,2,figsize=(7,3.3))
    keys=["E05_catalog","E05_validation","E04_E08_full"]
    labels2=["3-month\nCatalog","3-month\nValidation","Dec. 2010\nEnd to end"]
    x2=np.arange(3)
    for ax,suffix,ylabel in zip(axes,["s","rss_gib"],["Wall time (s)","Peak RSS (GiB)"]):
        for i,k in enumerate(["original","optimized"]):
            ax.bar(x2+(i-.5)*.35,[resource[n][k+"_"+suffix] for n in keys],.35,label=k.capitalize())
        ax.set_xticks(x2,labels2,fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_yscale("log")
    axes[0].legend(frameon=False,fontsize=8)
    save(fig,"computational_efficiency")
    (a.out/"results_figure_sources.json").write_text(json.dumps({"csv_sha256":sources,"resource_transcription":resource,"spatial_qc_eligible":int(eligible.sum()),"spatial_qc_below_threshold":int(reject.sum())},indent=2)+"\n")
if __name__=="__main__":
    main()
