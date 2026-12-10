"""Build publication figures from explicitly supplied verified run products.

Run from any directory. Never modifies input runs. No synthetic observations.
"""
import argparse
from pathlib import Path
import hashlib
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--e04", type=Path, required=True, help="E08 full run root")
    p.add_argument("--e05", type=Path, required=True, help="E07 O5-A validation root")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    sources = {}
    def read(root, name):
        files = list(root.rglob(name))
        if len(files) != 1:
            raise ValueError(f"Expected one {name} in {root}: {files}")
        f = files[0]
        sources[str(f.resolve())] = hashlib.sha256(f.read_bytes()).hexdigest()
        return pd.read_csv(f)
    def save(fig, name):
        fig.savefig(a.out/(name+".pdf"), bbox_inches="tight")
        plt.close(fig)
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False})
    # Conceptual pipeline: no claim of observed imagery.
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.set(xlim=(0, 3), ylim=(0, 3)); ax.axis("off")
    labels = ["1  Preprocessing", "2  Detection + QC", "3  Tracking",
              "4  Association", "5  Gates", "6  Identity recovery",
              "7  Pixel segmentation", "8  Catalog", "9  Validation"]
    xy = [(0.5,2.5),(1.5,2.5),(2.5,2.5),(2.5,1.5),(1.5,1.5),
          (0.5,1.5),(0.5,0.5),(1.5,0.5),(2.5,0.5)]
    for i, ((x,y), label) in enumerate(zip(xy,labels)):
        ax.add_patch(FancyBboxPatch((x-.44,y-.22),.88,.44,boxstyle="round,pad=.02",
                     facecolor="white", edgecolor="black"))
        ax.text(x,y,label,ha="center",va="center",fontsize=9)
        if i:
            x0,y0=xy[i-1]
            dx,dy=x-x0,y-y0
            ax.annotate("", xy=(x-.47*dx,y-.25*dy),xytext=(x0+.47*dx,y0+.25*dy),
                        arrowprops={"arrowstyle":"->","lw":1.2})
    save(fig,"pipeline_architecture")
    e04=read(a.e04,"period_frame_summary.csv")
    e05=read(a.e05,"period_frame_summary.csv")
    names=[("Ours","SEEDS"),("Ours","CACTus"),("Ours","MVCC"),
           ("SEEDS","CACTus"),("SEEDS","MVCC"),("CACTus","MVCC")]
    def angular(df, pair):
        l,r=pair
        mask=((df.catalog_a.eq(l)&df.catalog_b.eq(r))|
              (df.catalog_a.eq(r)&df.catalog_b.eq(l)))
        metric="cactus_liftoff_angular_iou" if "CACTus" in pair else "angular_iou"
        rows=df[mask & df.metric.eq(metric)]
        if len(rows)!=1: raise ValueError((pair,metric,len(rows)))
        return rows.iloc[0]
    fig,ax=plt.subplots(figsize=(7,3.8))
    x=np.arange(len(names)); width=.36
    for i,(label,df) in enumerate([("December 2010",e04),("September–November 2011",e05)]):
        rows=[angular(df,pair) for pair in names]
        ax.bar(x+(i-.5)*width,[r.frame_weighted_mean for r in rows],width,label=label)
        for pair,r in zip(names,rows):
            print(label,pair,"IoU",r.frame_weighted_mean,"n",r.scored_rows)
    ax.set_xticks(x,["–".join(p).replace("Ours","Proposed") for p in names],rotation=27,ha="right")
    ax.set_ylabel("Frame-weighted angular IoU"); ax.set_ylim(0,1); ax.legend(frameon=False)
    save(fig,"global_angular_agreement")
    monthly=read(a.e05,"monthly_frame_summary.csv")
    fig,ax=plt.subplots(figsize=(6,3.2))
    for pair in names[:3]:
        vals=[(str(m),angular(g,pair).frame_weighted_mean) for m,g in monthly.groupby("month")]
        ax.plot([m for m,v in vals],[v for m,v in vals],marker="o",label=pair[1])
    ax.set_ylabel("Frame-weighted angular IoU"); ax.set_ylim(0,1); ax.legend(frameon=False)
    save(fig,"monthly_angular_agreement")
    fig,ax=plt.subplots(figsize=(6,3.2))
    metrics=["profile_region_iou","common_pa_region_iou","front_band_iou"]
    for i,(label,df) in enumerate([("December 2010",e04),("September–November 2011",e05)]):
        vals=[]
        for m in metrics:
            rows=df[df.catalog_a.eq("Ours") & df.catalog_b.eq("MVCC") & df.bin_deg.eq(2) & df.metric.eq(m)]
            if len(rows)!=1: raise ValueError((m,len(rows)))
            vals.append(rows.iloc[0].frame_weighted_mean)
        ax.bar(np.arange(3)+(i-.5)*width,vals,width,label=label)
    ax.set_xticks(range(3),["Global region","Common PA","Front band"])
    ax.set_ylim(0,1); ax.set_ylabel("IoU"); ax.legend(frameon=False)
    save(fig,"profile_agreement")
    (a.out/"figure_sources.json").write_text(json.dumps(sources,indent=2)+"\n")

if __name__=="__main__":
    main()
