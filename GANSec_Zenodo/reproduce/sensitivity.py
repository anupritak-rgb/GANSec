# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Anuprita Korde, Ashwini Dalvi, Sagar Korde, Abhijeet Pasi and Irfan Siddavatam
"""Post hoc repair decomposition and paired uncertainty for held-out phishing domains."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from experiment import SEEDS, generate, group, project, read_data


def clip_bounds(a):
    a = np.maximum(0,a.copy())
    a[:,0] = np.maximum(1,a[:,0])
    a[:,1] = np.minimum(a[:,1],a[:,0])
    a[:,2] = np.minimum(a[:,2],a[:,1])
    a[:,3:] = np.minimum(a[:,3:],a[:,0:1])
    return a


def cluster_intervals(effects, counts, repetitions=2000):
    """Jointly resample the paired seed draws and the phishing-bearing domain groups."""
    rng = np.random.default_rng(602)
    values = np.empty((repetitions,effects.shape[1]))
    for i in range(repetitions):
        seeds = rng.integers(len(SEEDS),size=len(SEEDS))
        groups = rng.integers(len(counts),size=len(counts))
        values[i] = effects[seeds].mean(0)[:,groups].sum(1) / counts[groups].sum()
    return np.quantile(values,[.025,.975],axis=0)


def run(archive,out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    x,y,b,_ = read_data(archive)
    mask=(b>=80)&(y==1)
    frame = pd.read_csv(archive,usecols=["Domain"])
    domain_ids, group_names = pd.factorize(frame.loc[mask,"Domain"].map(group))
    counts=np.bincount(domain_ids)
    scores=pd.read_csv(out/"scores.csv").query("model=='HGB'").set_index(["seed","budget","arm"])
    rows, intervals=[],[]
    main_arms=["cGAN","moment","moment+projection"]
    for budget in (64,256):
        paired=[]
        for seed in SEEDS:
            draw=np.random.default_rng(seed)
            neg=draw.choice(np.flatnonzero((b<60)&(y==0)),4096,replace=False)
            pos=draw.choice(np.flatnonzero((b<60)&(y==1)),256,replace=False)[:budget]
            ids=np.r_[neg,pos]
            n=len(neg)-budget
            real=x[ids]
            arms={"bootstrap":x[pos[np.random.default_rng(seed).integers(budget,size=n)]]}
            for name,penalty in [("cGAN",0),("moment",10)]:
                raw=generate(real,y[ids],seed,penalty,n)
                arms.update({name:raw,name+"+round":np.rint(raw),name+"+clip":clip_bounds(raw),
                             name+"+projection":project(raw)})
            hits={}
            for arm,data in arms.items():
                model=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,l2_regularization=1,
                            early_stopping=False,random_state=seed)
                model.fit(np.log1p(np.vstack([real,data])),np.r_[y[ids],np.ones(n)])
                threshold=np.quantile(model.predict_proba(np.log1p(x[(b>=60)&(b<80)&(y==0)]))[:,1],
                                      .99,method="higher")
                pred=model.predict_proba(np.log1p(x[mask]))[:,1] > threshold
                hits[arm]=np.bincount(domain_ids,weights=pred,minlength=len(counts))
                recall=pred.mean()
                if (seed,budget,arm) in scores.index:
                    assert np.isclose(recall,scores.loc[(seed,budget,arm),"recall"],atol=1e-12)
                rows.append(dict(seed=seed,budget=budget,arm=arm,recall=recall))
            paired.append([hits[arm]-hits["bootstrap"] for arm in main_arms])
        effects=np.asarray(paired)
        ci=cluster_intervals(effects,counts)
        for j,arm in enumerate(main_arms):
            delta=effects[:,j,:].sum(axis=1)/counts.sum()
            intervals.append(dict(budget=budget,arm=arm,mean=delta.mean(),lo=ci[0,j],hi=ci[1,j],
                                  wins=int((delta>0).sum()),groups=len(group_names),bootstrap_draws=2000))
    pd.DataFrame(rows).to_csv(out/"repair_sensitivity.csv",index=False,lineterminator="\n")
    pd.DataFrame(intervals).to_csv(out/"paired_intervals.csv",index=False,lineterminator="\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,default=Path("cache/phiusiil.zip"))
    parser.add_argument("--out",type=Path,default=Path("results"))
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.archive,args.out)
