"""Publication figures from existing E12 CSVs; no upstream processing."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--root",type=Path,required=True)
p.add_argument("--out",type=Path,required=True)
a=p.parse_args()
full=a.root/"full_catalog_002"
out=a.out
out.mkdir(parents=True,exist_ok=True)
sources={}
def read(path):
    sources[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    return pd.read_csv(path)
q=read(full/"global_anchors_001/annual_qc_summary.csv").sort_values("year")
assert q.year.tolist()==list(range(2007,2027))
assert (q.all_rd==q.usable+q.excluded).all()
assert (q.all_rd.sum(),q.usable.sum())==(296807,289878)
cats={}; frames={}; counts={}; stats={}
years=q.year.to_numpy()
for m,n,f in [("identity",25416,230979),("r1",25470,249504)]:
    c=read(full/f"boundary_reconciled/{m}_catalog.csv")
    t=read(full/f"boundary_reconciled/{m}_evaluation_frames.csv")
    assert len(c)==n and c.reconciled_event_id.is_unique and len(t)==f
    assert not t.duplicated(["reconciled_event_id","timestamp"]).any()
    assert set(t.reconciled_event_id)==set(c.reconciled_event_id)
    y=pd.to_datetime(c.first_observed_time,utc=True,format="mixed").dt.year
    assert y.between(2007,2026).all()
    counts[m]=y.value_counts().reindex(years,fill_value=0).sort_index()
    cats[m]=c; frames[m]=t
    stats[m]=dict(events=len(c),evaluation_event_frames=len(t),
                  evaluation_pixel_observations=int(t.segmented_pixels.sum()),
                  catalog_history_pixel_observations=int(c.total_mask_pixels.sum()),
                  speed_quality={str(k):int(v) for k,v in c.speed_quality.value_counts().items()},
                  median_width_deg=float(c.angular_width_deg.median()),
                  median_duration_min=float(c.duration_min.median()))
s=read(full/"global_scores_001/period_frame_summary.csv")
annual=read(full/"global_scores_001/annual_frame_summary.csv")
profile=read(full/"global_profiles_001/profile_summary.csv")
ev=read(a.root/"references/external_catalogs/agreement_recovery_001/agreement_summary.csv")
ev=ev[(ev.scope=="common_rd_days") & (ev.tolerance_min==120) & (ev.max_pa_deg==30)]
assert len(ev)==5
def row(df,l,r,metric):
    z=df[((df.catalog_a==l)&(df.catalog_b==r))|((df.catalog_a==r)&(df.catalog_b==l))]
    z=z[z.metric==metric]
    if len(z)!=1: raise ValueError((l,r,metric,len(z)))
    return z.iloc[0]
def angular(l,r):
    return "cactus_liftoff_angular_iou" if "CACTus" in (l,r) else "angular_iou"
def val(l,r,metric):
    return float(row(s,l,r,metric).frame_weighted_mean)
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
colors=["#35628c","#d47a32"]
labels=["Without recovery","With recovery"]
def save(fig,name):
    fig.savefig(out/(name+".pdf"),bbox_inches="tight")
    fig.savefig(out/(name+".png"),dpi=180,bbox_inches="tight")
    plt.close(fig)
def timeaxis(ax):
    ax.set_xticks(years[::2]); ax.tick_params(axis="x",rotation=45)
    ax.set_xlim(2006.4,2026.6); ax.grid(axis="y",alpha=.22)
fig,ax=plt.subplots(figsize=(9,3.6),layout="constrained")
ax.bar(years,q.usable,color=colors[0],label="QC eligible")
ax.bar(years,q.excluded,bottom=q.usable,color="#b5b5b5",label="QC excluded")
ax.set_ylabel("RD pairs");timeaxis(ax);ax.legend(frameon=False,ncol=2)
save(fig,"e12_annual_coverage")
fig,ax=plt.subplots(figsize=(9,3.6),layout="constrained")
for m,col,lab,shift in zip(counts,colors,labels,[-.19,.19]):
    ax.bar(years+shift,counts[m].to_numpy(),width=.38,color=col,label=lab)
ax.set_ylabel("Candidate catalog records");timeaxis(ax);ax.legend(frameon=False)
save(fig,"e12_annual_events")
DISPLAY={"Identity":"Without rec.","R1":"With rec.","SEEDS":"SEEDS","CACTus":"CACTus","MVCC":"MVCC"}
ORDERS={"angular":["Identity","R1","SEEDS","CACTus","MVCC"],
        "region":["Identity","R1","SEEDS","MVCC","CACTus"]}  # CACTus has no area IoU: last row and column
fig,axs=plt.subplots(1,2,figsize=(10,4.5),layout="constrained")
for ax,metric,title in zip(axs,["angular","region"],["Angular IoU","Area IoU"]):
    names=ORDERS[metric];display=[DISPLAY[n] for n in names]
    mat=np.full((5,5),np.nan)
    for i,l in enumerate(names):
        for j,r in enumerate(names):
            if i==j or (metric=="region" and "CACTus" in (l,r)):continue
            mat[i,j]=val(l,r,angular(l,r) if metric=="angular" else "region_iou")
    im=ax.imshow(mat,vmin=0,vmax=.7,cmap="Blues")
    for i in range(5):
        for j in range(5):
            if np.isfinite(mat[i,j]):
                ax.text(j,i,f"{mat[i,j]:.3f}",ha="center",va="center",color="white" if mat[i,j]>.4 else "black")
            else:ax.text(j,i,"—",ha="center",va="center",color="gray")
    ax.set_xticks(range(5),display,rotation=45,ha="right")
    ax.set_yticks(range(5),display);ax.set_title(title)
fig.colorbar(im,ax=axs,shrink=.75,label="Frame-weighted mean")
save(fig,"e12_agreement_matrix")
fig,axs=plt.subplots(3,1,figsize=(9,7),sharex=True,layout="constrained")
for ax,ref in zip(axs,["SEEDS","CACTus","MVCC"]):
    for m,col,lab in zip(["Identity","R1"],colors,labels):
        z=annual[((annual.catalog_a==m)&(annual.catalog_b==ref))|((annual.catalog_a==ref)&(annual.catalog_b==m))]
        z=z[z.metric==angular(m,ref)].set_index("period")
        z.index=z.index.astype(int)
        ax.plot(years,z.frame_weighted_mean.reindex(years),marker="o",ms=3,color=col,label=lab)
    ax.set_ylabel(ref);ax.set_ylim(0,.32);timeaxis(ax)
axs[0].legend(frameon=False,ncol=2)
fig.supylabel("Angular IoU")
save(fig,"e12_annual_angular")
fig,axs=plt.subplots(1,2,figsize=(10,4),layout="constrained")
metrics=["events","evaluation_event_frames","evaluation_pixel_observations"]
base=np.array([stats["identity"][k] for k in metrics])
rec=np.array([stats["r1"][k] for k in metrics])
axs[0].bar(range(3),100*(rec/base-1),color=colors[1])
axs[0].set_xticks(range(3),["Events","Event-frames","Pixel-obs."],rotation=20)
axs[0].set_ylabel("Change with recovery (%)")
refs=[("SEEDS","angular_iou"),("CACTus","cactus_liftoff_angular_iou"),("MVCC","angular_iou"),("SEEDS","region_iou"),("MVCC","region_iou")]
x=np.arange(len(refs))
for m,col,lab,off in zip(["Identity","R1"],colors,labels,[-.18,.18]):
    axs[1].bar(x+off,[val(m,r,k) for r,k in refs],width=.36,color=col,label=lab)
axs[1].set_xticks(x,["SEEDS\nangular","CACTus\nangular","MVCC\nangular","SEEDS\nregion","MVCC\nregion"],rotation=20)
axs[1].set_ylabel("Frame-weighted IoU");axs[1].legend(frameon=False,fontsize=8)
save(fig,"e12_recovery_effects")
fig,axs=plt.subplots(2,3,figsize=(10,6),layout="constrained")
for ax,k,title in zip(axs.flat,["profile_region_iou","common_pa_region_iou","front_band_iou","radial_mae","radial_rmse","radial_bias"],["Global envelope IoU","Common-PA envelope IoU","Front-band IoU","Radial MAE","Radial RMSE","Radial bias"]):
    for m,col,lab in zip(["identity","r1"],colors,labels):
        z=profile[(profile.scope=="full")&(profile.method==m)&(profile.metric==k)].sort_values("bin_deg")
        assert z.bin_deg.tolist()==[1,2,4,8]
        ax.plot(z.bin_deg,z.frame_weighted_mean,"o-",color=col,label=lab)
    ax.set_title(title);ax.set_xticks([1,2,4,8]);ax.set_xlabel("PA bin (deg)")
    if k.startswith("radial"):ax.set_ylabel("Solar radii")
    if k=="radial_bias":ax.axhline(0,color="gray",lw=.8)
    ax.grid(alpha=.2)
axs[0,0].legend(frameon=False,fontsize=7)
save(fig,"e12_front_agreement")
annual_counts=pd.DataFrame({"year":years,"without_recovery":counts["identity"].to_numpy(),"with_recovery":counts["r1"].to_numpy()})
annual_counts.to_csv(out/"e12_annual_event_counts.csv",index=False)
summary=dict(qc={k:int(q[k].sum()) for k in ["all_rd","usable","excluded","warmup"]},
             catalog=stats,annual_events=annual_counts.to_dict("records"),
             event_agreement=ev.to_dict("records"),
             spatial_agreement=s.to_dict("records"),
             profile_1deg=profile[(profile.scope=="full")&(profile.bin_deg==1)].to_dict("records"),
             input_sha256=sources,
             policy="Annual candidates grouped by first observed UTC year; evaluation pixel observations sum evaluation-frame event rows, not catalog history. Pair-specific scored denominators. 2026 partial.")
(out/"e12_quantitative_summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
print(json.dumps({"qc":summary["qc"],"catalog":stats,"annual_events":summary["annual_events"]},indent=2))
print("E12 QUANTITATIVE FIGURES: PASS")
