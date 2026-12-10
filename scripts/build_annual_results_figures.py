"""Create publication figures from archived annual and recovery evaluation CSVs."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--annual",type=Path,required=True)
    p.add_argument("--dec-baseline",type=Path,required=True)
    p.add_argument("--dec-r1",type=Path,required=True)
    p.add_argument("--annual-r1",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    hashes={}
    def path(root,name):
        hits=list(root.rglob(name))
        if len(hits)!=1:raise ValueError((name,hits))
        f=hits[0]
        with f.open("rb") as stream:hashes[str(f.resolve())]=hashlib.file_digest(stream,"sha256").hexdigest()
        return f
    def read(root,name):return pd.read_csv(path(root,name))
    def get(df,left,right,**keys):
        mask=df.catalog_a.eq(left)&df.catalog_b.eq(right)
        for k,v in keys.items():mask&=df[k].eq(v)
        rows=df.loc[mask]
        if len(rows)!=1:raise ValueError((left,right,keys,len(rows)))
        return rows.iloc[0]
    def save(fig,name):
        fig.tight_layout(pad=1.1)
        for ext in ("pdf","png"):fig.savefig(a.out/(name+"."+ext),bbox_inches="tight",dpi=220)
        plt.close(fig)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False,"axes.axisbelow":True})
    colors=["#28688d","#c47c31","#56866c"]
    mon=read(a.annual,"monthly_frame_summary.csv")
    fig,ax=plt.subplots(2,1,figsize=(7.2,5.1),sharex=True,gridspec_kw={"height_ratios":[1,1.5]})
    months=list(range(201101,201113))
    eligible=[]
    for m in months:
        vals=mon.loc[mon.month.eq(m),"eligible_rows"].unique()
        if len(vals)!=1:raise ValueError("Monthly denominators disagree")
        eligible.append(int(vals[0]))
    ax[0].bar(range(12),eligible,color="#8194a5",width=.66)
    ax[0].set(ylabel="Eligible RD pairs",ylim=(0,1600),title="(a) Observation coverage")
    for j,(c,metric) in enumerate([("SEEDS","angular_iou"),("CACTus","cactus_liftoff_angular_iou"),("MVCC","angular_iou")]):
        y=[get(mon,"Ours",c,bin_deg=0,metric=metric,month=m).frame_weighted_mean for m in months]
        ax[1].plot(range(12),y,marker="o",markersize=4,lw=1.6,color=colors[j],label=c)
    ax[1].set(ylabel="Angular IoU",ylim=(0,.35),title="(b) Monthly frame agreement",xlabel="2011")
    ax[1].set_xticks(range(12),"Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split())
    ax[1].legend(frameon=False,ncol=3,loc="upper left")
    for x in ax:x.grid(axis="y",alpha=.2)
    save(fig,"annual_monthly_agreement")
    ev=read(a.annual,"subset_event_summary.csv")
    pairs=[("Ours","SEEDS"),("Ours","CACTus"),("Ours","MVCC_CORSET_morphology"),("SEEDS","CACTus"),("SEEDS","MVCC_CORSET_morphology"),("CACTus","MVCC_CORSET_morphology")]
    names=["Proposed–SEEDS","Proposed–CACTus","Proposed–MVCC","SEEDS–CACTus","SEEDS–MVCC","CACTus–MVCC"]
    fig,ax=plt.subplots(figsize=(7.2,3.9))
    x=np.arange(len(pairs));w=.24
    for j,(policy,name) in enumerate([("time_only","Time-only"),("time_pa","Time–PA"),("angular","Angular")]):
        rows=[get(ev,*pair,policy=policy) for pair in pairs]
        assert all(r.status=="SCORED" for r in rows)
        ax.bar(x+(j-1)*w,[r.agreement_dice for r in rows],w,label=name,color=colors[j])
    ax.set_xticks(x,names,rotation=22,ha="right")
    ax.set(ylabel="Event agreement Dice",ylim=(0,.65))
    ax.legend(frameon=False,ncol=3)
    ax.grid(axis="y",alpha=.2)
    save(fig,"annual_event_matching")
    run=json.loads(path(a.annual,"full_run_summary.json").read_text())
    assert run["status"]=="COMPLETED"
    names=["Preprocessing & detection","Tracking, association & filtering","Identity recovery","Pixel segmentation","Catalog generation","Validation"]
    times=[g["elapsed_seconds"]/60 for g in run["execution_groups"]]
    assert len(times)==len(names)
    fig,ax=plt.subplots(figsize=(7.1,3.2))
    y=np.arange(len(names))
    bars=ax.barh(y,times,color="#577f99")
    ax.set_yticks(y,names)
    ax.invert_yaxis()
    ax.bar_label(bars,fmt="%.2f",padding=4,fontsize=9)
    ax.set(xlabel="Elapsed time (min)",xlim=(0,max(times)*1.17))
    ax.grid(axis="x",alpha=.2)
    save(fig,"annual_runtime")
    specs=[("SEEDS angular","SEEDS","angular_iou",0),("SEEDS region","SEEDS","region_iou",0),("CACTus angular","CACTus","cactus_liftoff_angular_iou",0),("MVCC angular","MVCC","angular_iou",0),("MVCC region","MVCC","region_iou",0),("Global profile","MVCC","profile_region_iou",2),("Common-PA","MVCC","common_pa_region_iou",2),("Front band","MVCC","front_band_iou",2)]
    comparisons=[("December 2010",a.dec_baseline,a.dec_r1)]
    if a.annual_r1:comparisons.append(("Calendar-year 2011",a.annual,a.annual_r1))
    for title,b,r in comparisons:
        old=read(b,"period_frame_summary.csv");new=read(r,"period_frame_summary.csv")
        assert set(old.eligible_rows)==set(new.eligible_rows)
        def vals(df,ss):return [get(df,"Ours",c,metric=m,bin_deg=d).frame_weighted_mean for _,c,m,d in ss]
        fig,ax=plt.subplots(1,2,figsize=(7.3,4.3),gridspec_kw={"width_ratios":[1.35,1]})
        x=np.arange(len(specs));w=.36
        for j,(df,name) in enumerate([(old,"Without recovery"),(new,"With recovery")]):
            ax[0].barh(x+(j-.5)*w,vals(df,specs),w,color=colors[j],label=name)
        ax[0].set_yticks(x,[s[0] for s in specs]);ax[0].invert_yaxis();ax[0].set(xlabel="IoU",xlim=(0,1),title="(a) Spatial agreement")
        es=[("MAE","MVCC","radial_mae",2),("RMSE","MVCC","radial_rmse",2),("Bias","MVCC","radial_bias",2)]
        for j,(df,name) in enumerate([(old,"Without recovery"),(new,"With recovery")]):
            ax[1].bar(np.arange(3)+(j-.5)*w,vals(df,es),w,color=colors[j],label=name)
        ax[1].set_xticks(range(3),[s[0] for s in es]);ax[1].set(ylabel="Solar radii",title="(b) Radial errors")
        ax[1].axhline(0,color="black",lw=.7)
        ax[0].legend(frameon=False,fontsize=8,loc="lower right")
        ax[0].grid(axis="x",alpha=.2);ax[1].grid(axis="y",alpha=.2)
        fig.suptitle(title,fontsize=10)
        save(fig,"recovery_ablation_"+("annual" if title.startswith("Calendar") else "december"))
    (a.out/"results_figure_audit.json").write_text(json.dumps({"source_sha256":hashes,"annual_r1_included":a.annual_r1 is not None,"aggregation":"Frame-weighted mean; scored populations may differ across comparisons."},indent=2)+"\n")
if __name__=="__main__":main()
