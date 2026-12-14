# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Anuprita Korde, Ashwini Dalvi, Sagar Korde, Abhijeet Pasi and Irfan Siddavatam
"""Build the paper's descriptive tables and figures from the per-draw results."""
from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ARMS = ["real","weighted","bootstrap","interpolation","cGAN","cGAN+projection","moment","moment+projection"]
LABELS = ["Real only","Class weights","Bootstrap","Interpolation","Plain cGAN","Plain + repair",
          "Moment cGAN","Moment + repair"]


def run(folder):
    sc=pd.read_csv(folder/"scores.csv")
    diag=pd.read_csv(folder/"diagnostics.csv")
    sen=pd.read_csv(folder/"repair_sensitivity.csv")
    ci=pd.read_csv(folder/"paired_intervals.csv")
    assert len(sc)==256 and not sc.duplicated(["arm","budget","model","seed"]).any()
    assert len(diag)==64 and len(sen)==144 and len(ci)==6
    assert np.isfinite(sc[["recall","fpr","ap01","threshold"]]).all().all()
    means=sc.groupby(["arm","model","budget"])[["recall","fpr","ap01"]].mean()
    means.to_csv(folder/"mean_scores.csv",lineterminator="\n")
    diag.groupby(["arm","budget"])[["ks","noninteger","bound_failure","unique_fraction"]].mean().to_csv(folder/"mean_diagnostics.csv",lineterminator="\n")
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9.5,"axes.spines.top":False,
                         "axes.spines.right":False,"savefig.dpi":280})
    fig, axes=plt.subplots(1,2,figsize=(7.2,2.9),sharey=True,layout="constrained")
    for ax,budget in zip(axes,[64,256]):
        block=sc[(sc.model=="HGB")&(sc.budget==budget)].pivot(index="seed",columns="arm",values="recall")
        for y,arm in enumerate(["moment+projection","moment","cGAN"]):
            effect=100*(block[arm]-block.bootstrap).values
            c=ci[(ci.budget==budget)&(ci.arm==arm)].iloc[0]
            ax.scatter(effect,y+np.linspace(-.14,.14,len(effect)),s=14,color="#627e93",zorder=3)
            ax.plot([100*c.lo,100*c.hi],[y+.28,y+.28],color="#172838",lw=2.0)
            ax.scatter([100*c["mean"]],[y+.28],marker="D",s=23,color="#172838")
        ax.axvline(0,color="#a04b25",linestyle="--",lw=1)
        ax.set_xlim(-21,2)
        ax.set_xticks([-20,-15,-10,-5,0])
        ax.grid(axis="x",color="#e2e4e6")
        ax.set_title(f"{budget} phishing labels",loc="left")
        ax.set_yticks([0,1,2],["Moment + repair","Moment cGAN","Plain cGAN"])
        ax.set_ylim(-.4,2.6)
    fig.supxlabel("Recall difference from bootstrap (percentage points)",fontsize=10)
    fig.savefig(folder/"paired_recall.png",bbox_inches="tight")
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(7.2,2.9),sharey=True,layout="constrained")
    ops=["","+clip","+round","+projection"]
    for ax,budget in zip(axes,[64,256]):
        stats=sen[sen.budget==budget].groupby("arm").recall.mean()*100
        for arm,color,symbol,label in [("cGAN","#386684","o","Plain cGAN"),("moment","#a65124","s","Moment cGAN")]:
            ax.plot(range(4),[stats[arm+op] for op in ops],marker=symbol,label=label,color=color,lw=1.7)
        ax.set_xticks(range(4),["Raw","Bounds","Round","Both"])
        ax.set_title(f"{budget} phishing labels",loc="left")
        ax.grid(axis="y",color="#e2e4e6")
        ax.set_ylim(60,87)
    axes[0].set_ylabel("Mean phishing recall (%)")
    axes[0].legend(frameon=False,loc="upper left",fontsize=8.5)
    fig.savefig(folder/"repair_recall.png",bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("results"))
    run(parser.parse_args().out)
