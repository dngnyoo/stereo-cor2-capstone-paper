"""Conceptual method diagrams; no simulated data presented as observations."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
from scipy.ndimage import label, binary_fill_holes

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.size":10,"pdf.fonttype":42})
    def save(fig,name):
        fig.savefig(a.out/(name+".pdf"),bbox_inches="tight")
        plt.close(fig)
    # One parent patch, with illustrative child threshold outcomes.
    fig,axes=plt.subplots(1,3,figsize=(7,2.7))
    for ax,n,title,active in zip(axes,[1,2,4],["P16: parent","P08: children","P04: grandchildren"],
        [{(0,0)},{(0,0),(1,0)},{(0,0),(1,0),(2,0),(2,1),(3,1)}]):
        for y in range(n):
            for x in range(n):
                ax.add_patch(Rectangle((x,y),1,1,facecolor="#377e9b" if (x,y) in active else "#eeeeee",edgecolor="black"))
        ax.set(xlim=(0,n),ylim=(n,0),aspect="equal",title=title)
        ax.axis("off")
    fig.text(.5,.025,"Illustrative activation: a child requires its own threshold and an active parent.",ha="center",fontsize=9)
    fig.subplots_adjust(bottom=.16,wspace=.25)
    save(fig,"hierarchical_detection")
    # Decision order, rather than an invented time series.
    fig,ax=plt.subplots(figsize=(7,4.5));ax.set(xlim=(0,10),ylim=(0,8));ax.axis("off")
    nodes=[(5,7,"Prior 24 h raw scores\nMedian + 3 scaled MAD"),
           (5,5.5,"Preliminary P16 → P08 → P04 hierarchy"),
           (5,4,"Global activation fraction ≥ 0.70?"),
           (5,2.5,"P04 floor: max(temporal, outer P95, 0.5)"),
           (5,1,"P16 weighted tile variance < 1.5?")]
    for x,y,t in nodes:
        ax.add_patch(FancyBboxPatch((x-2.8,y-.43),5.6,.86,boxstyle="round,pad=.05",facecolor="#eaf2f6",edgecolor="#37586c"))
        ax.text(x,y,t,ha="center",va="center",fontsize=9)
    for (_,y,_),(_,yn,_) in zip(nodes,nodes[1:]):
        ax.annotate("",xy=(5,yn+.48),xytext=(5,y-.48),arrowprops={"arrowstyle":"->"})
    for y in [4,1]:
        ax.annotate("Reject",xy=(7.85,y),xytext=(9.4,y),ha="center",va="center",arrowprops={"arrowstyle":"<-","color":"#994438"},color="#994438")
    ax.text(5,.15,"Otherwise: usable detection (subject to other validity checks)",ha="center",fontsize=9)
    save(fig,"adaptive_threshold_qc")
    # Illustrative normalized angular partition for two direct-overlap claimants.
    pa=np.arange(12)*5+20
    centers=[35,60]; widths=[25,30]; scores=[.8,.6]
    costs=np.array([abs(pa-c)/(w*s) for c,w,s in zip(centers,widths,scores)])
    winner=np.argmin(costs,axis=0)
    fig,axes=plt.subplots(2,1,figsize=(7,3.7),gridspec_kw={"height_ratios":[3,1]},sharex=True)
    colors=["#377e9b","#b76b36"]
    for i in range(2):
        axes[0].plot(pa,costs[i],"o-",color=colors[i],label=f"Track {i+1}: CPA {centers[i]}°, width {widths[i]}°, score {scores[i]}")
    axes[0].set_ylabel("Partition cost");axes[0].legend(fontsize=8,frameon=False)
    for x,i in zip(pa,winner):
        axes[1].bar(x,1,width=4.7,color=colors[i])
    axes[1].set(yticks=[],xlabel="Patch position angle (degrees)",ylabel="Owner")
    fig.tight_layout()
    save(fig,"ownership_arbitration")
    # Toy mask with a small island and one interior hole. Actual operation order.
    roi=np.zeros((24,24),bool);roi[3:21,3:21]=True
    core=np.zeros_like(roi);core[6:16,7:17]=True;core[9:11,10:12]=False;core[18:20,4:6]=True
    lab,n=label(core,structure=np.ones((3,3),bool))
    retained=np.zeros_like(core)
    for i in range(1,n+1):
        m=lab==i
        if m.sum()>=16:retained|=m
    holes=binary_fill_holes(retained)&~retained
    lab,n=label(holes,structure=np.ones((3,3),bool))
    final=retained.copy()
    for i in range(1,n+1):
        m=lab==i
        if m.sum()<=16:final|=m
    final&=roi
    fig,axes=plt.subplots(1,4,figsize=(7,2.3))
    for ax,m,title in zip(axes,[roi,core,retained,final],["Admitted ROI","Positive core","Remove <16 px","Fill ≤16 px"]):
        ax.imshow(m,cmap="Greys",vmin=0,vmax=1,interpolation="nearest",origin="lower")
        ax.set_title(title,fontsize=9);ax.set_xticks([]);ax.set_yticks([])
    fig.text(.5,.03,"Toy Boolean masks; not COR2 observations.",ha="center",fontsize=9)
    fig.subplots_adjust(bottom=.15,wspace=.18)
    save(fig,"island_first_segmentation")

if __name__=="__main__":
    main()
