"""Shortlist qualitative cases from saved E12 evidence; no pipeline rerun.
Candidate labels are screening criteria, not physical CME classifications.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--root",type=Path,required=True)
p.add_argument("--out",type=Path,required=True)
a=p.parse_args()
full=a.root/"full_catalog_002"
rec=full/"boundary_reconciled"
ext=a.root/"references/external_catalogs/agreement_recovery_001"
a.out.mkdir(parents=True,exist_ok=True)
def read(path,**kw): return pd.read_csv(path,**kw)
def times(s): return pd.to_datetime(s,utc=True,format="mixed")
l=read(ext/"baseline_lineage_status.csv")
l=l[l.scope.eq("common_rd_days")]
b=read(ext/"baseline_candidates.csv")
b=b[b.scope.eq("common_rd_days")]
c=read(rec/"identity_catalog.csv")
r=read(rec/"r1_catalog.csv")
assert c.reconciled_lineage_key.is_unique and r.reconciled_lineage_key.is_unique
f=read(rec/"identity_evaluation_frames.csv")
g=read(rec/"r1_evaluation_frames.csv")
key="reconciled_lineage_key"
s=c[[key,"reconciled_event_id","first_observed_time","last_observed_time","run_year","cpa_deg","angular_width_deg","max_front_rsun","plane_of_sky_speed_km_s","speed_quality","boundary_merged"]].copy()
s=s.merge(r[[key,"reconciled_event_id","angular_width_deg","max_front_rsun"]],on=key,suffixes=("_id","_r1"),validate="one_to_one")
for name,df in [("id",f),("r1",g)]:
    z=df.groupby(key).segmented_pixels.agg(["sum","size"]).rename(columns={"sum":"pixels_"+name,"size":"frames_"+name})
    s=s.merge(z,on=key,validate="one_to_one")
for ref in ["CACTus","SEEDS"]:
    z=l[l.reference.eq(ref)][[key,"identity_eligible","identity_match","r1_match"]].rename(columns={k:k+"_"+ref for k in ["identity_eligible","identity_match","r1_match"]})
    s=s.merge(z,on=key,validate="one_to_one")
    for method,tag in [("E12_IDENTITY","id"),("E12_R1","r1")]:
        z=b[b.catalog_a.eq(method)&b.catalog_b.eq(ref)]
        s["eligible_counterparts_"+tag+"_"+ref]=s["reconciled_event_id_"+tag].map(z.groupby("event_a").size()).fillna(0).astype(int)
s["pixel_ratio"]=s.pixels_r1/s.pixels_id
s["width_gain"]=s.angular_width_deg_r1-s.angular_width_deg_id
s["front_gain"]=s.max_front_rsun_r1-s.max_front_rsun_id
s["start"]=times(s.first_observed_time)
s["duration_hours"]=(times(s.last_observed_time)-s.start).dt.total_seconds()/3600
# Actual observed front progression, not extrapolated speed alone.
f["stamp"]=times(f.timestamp)
f=f.sort_values("stamp")
progress=f.groupby(key).front_rsun.agg(["first","last","min","max"])
s=s.merge(progress.rename(columns={"first":"first_front","last":"last_front","min":"min_front","max":"max_front"}),on=key,validate="one_to_one")
s["net_front_gain"]=s.last_front-s.first_front
# Use interior events with sufficient support; selection does not assert truth.
base=s[s.identity_eligible_CACTus.eq(True)&s.identity_eligible_SEEDS.eq(True)&
       s.frames_id.ge(4)&~s.boundary_merged.astype(str).str.lower().eq("true")&
       s.speed_quality.eq("EXPLORATORY")].copy()
def diverse(df,category,score,ascending=False):
    df=df.sort_values(score,ascending=ascending)
    df=df.assign(day=df.start.dt.strftime("%Y-%m-%d")).drop_duplicates("day").head(12)
    return df.assign(category=category)
both=base[base.identity_match_CACTus.notna()&base.identity_match_SEEDS.notna()]
none=base[(base.eligible_counterparts_id_CACTus==0)&(base.eligible_counterparts_id_SEEDS==0)&
          (base.eligible_counterparts_r1_CACTus==0)&(base.eligible_counterparts_r1_SEEDS==0)]
exp=base[base.width_gain.gt(15)&base.front_gain.gt(.5)]
compact=base.duration_hours.between(1.5,12)&base.frames_id.between(4,24)&base.net_front_gain.ge(2)
compact_ids=set(base.loc[compact,key])
short=pd.concat([diverse(both[both[key].isin(compact_ids)],"A_matched_both","net_front_gain"),
                 diverse(none[none[key].isin(compact_ids)],"B_no_eligible_counterpart","net_front_gain"),
                 diverse(exp[exp[key].isin(compact_ids)],"D_expansion","pixel_ratio"),
                 diverse(none[none.duration_hours.gt(24)],"E_long_track_diagnostic","duration_hours")],ignore_index=True)
short.to_csv(a.out/"event_case_shortlist.csv",index=False)
# Frame-level screening for reference-only observations: three successive
# QC-eligible half-hour anchors with SEEDS geometry but no own event geometry.
anchors=read(full/"global_anchors_001/eligible_rd_manifest.csv",usecols=["pair_index","stamp","run_year","source_pair_index","f_idx"])
anchors["stamp"]=times(anchors.stamp)
scores=read(full/"global_scores_001/global_frame_scores.csv",usecols=["pair_index","catalog_a","catalog_b","events_a","events_b","policy_b","status","angular_iou"])
z=scores[scores.catalog_a.eq("Identity")&scores.catalog_b.eq("SEEDS")&scores.status.eq("SCORED")&scores.events_a.eq(0)&scores.events_b.gt(0)&scores.policy_b.eq("ALIGNED")]
z=z.merge(anchors,on="pair_index",validate="one_to_one").sort_values("stamp")
z["group"]=(z.stamp.diff().dt.total_seconds().sub(1800).abs().gt(2)|z.run_year.ne(z.run_year.shift())|z.stamp.diff().isna()).cumsum()
runs=z.groupby("group").agg(start=("stamp","min"),end=("stamp","max"),frames=("pair_index","size"),first_global_pair=("pair_index","first"),last_global_pair=("pair_index","last"),run_year=("run_year","first"))
runs=runs[runs.frames.ge(3)].sort_values("frames",ascending=False)
runs=runs.assign(day=runs.start.dt.strftime("%Y-%m-%d")).drop_duplicates("day").head(12)
runs.to_csv(a.out/"reference_only_shortlist.csv",index=False)
print(short[["category",key,"first_observed_time","frames_id","frames_r1","pixel_ratio","width_gain","front_gain","identity_match_CACTus","identity_match_SEEDS"]].to_string(index=False))
print("\nREFERENCE-ONLY SCREENING\n",runs.to_string(index=False))
print("\nQUALITATIVE SHORTLIST: PASS")
