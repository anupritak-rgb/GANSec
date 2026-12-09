# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Anuprita Korde, Ashwini Dalvi, Sagar Korde, Abhijeet Pasi and Irfan Siddavatam
"""Reproduce the offline, aggregate-only PhiUSIIL augmentation study."""
import argparse
import hashlib
import ipaddress
import json
import platform
import sys
import time
import urllib.request
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
import tldextract
import torch
from scipy.stats import ks_2samp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch import nn

SOURCE = "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"
DIGEST = "0a639fd03aea6308c5b1c10c92aa23c2ce1505447a9137271865cd0badc9a59a"
FEATURES = ["URLLength", "DomainLength", "TLDLength", "NoOfSubDomain", "NoOfLettersInURL",
            "NoOfDegitsInURL", "NoOfEqualsInURL", "NoOfQMarkInURL", "NoOfAmpersandInURL",
            "NoOfOtherSpecialCharsInURL"]
SEEDS = [11, 23, 37, 41, 53, 67, 79, 97]
extract = tldextract.TLDExtract(suffix_list_urls=(), include_psl_private_domains=True, cache_dir=None)


@lru_cache(maxsize=None)
def group(host):
    host = host.lower().strip().rstrip(".")
    try:
        return str(ipaddress.ip_address(host))
    except ValueError:
        parts = extract(host)
        return parts.registered_domain or host


def bucket(key):
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") % 100


def read_data(path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(SOURCE, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("The source archive does not match the study version.")
    frame = pd.read_csv(path, usecols=FEATURES + ["Domain", "label"])
    if frame.isna().any().any() or set(frame.label) != {0, 1}:
        raise ValueError("Unexpected missing data or label encoding.")
    x = frame[FEATURES].to_numpy(dtype=float)
    y = (frame.label.to_numpy() == 0).astype(int)
    groups = frame.Domain.map(group)
    b = groups.map(bucket).to_numpy()
    splits = {}
    for name, mask in [("train", b < 60), ("calibration", (b >= 60) & (b < 80)), ("test", b >= 80)]:
        splits[name] = dict(rows=int(mask.sum()), phishing=int(y[mask].sum()),
                            groups=int(groups[mask].nunique()), legitimate=int(mask.sum()-y[mask].sum()))
    return x, y, b, splits


def network(n_in, n_out):
    return nn.Sequential(nn.Linear(n_in, 64), nn.LeakyReLU(0.2), nn.Linear(64, 64),
                         nn.LeakyReLU(0.2), nn.Linear(64, n_out))


def generate(x, y, seed, penalty, n):
    """Minimax logistic GAN in scaled log-count space with optional moment matching."""
    torch.manual_seed(seed)
    u = np.log1p(x)
    low = u.min(axis=0)
    span = np.maximum(u.max(axis=0) - low, 1e-6)
    data = torch.tensor((u-low)/span, dtype=torch.float32)
    pools = [torch.from_numpy(np.flatnonzero(y == c)) for c in range(2)]
    cond = torch.cat([torch.zeros(64, 1), torch.ones(64, 1)])
    generator = nn.Sequential(network(17, x.shape[1]), nn.Sigmoid())
    critic = network(x.shape[1]+1, 1)
    g_opt = torch.optim.Adam(generator.parameters(), lr=0.001, betas=(0.5, 0.99))
    d_opt = torch.optim.Adam(critic.parameters(), lr=0.001, betas=(0.5, 0.99))
    softplus = nn.functional.softplus
    for _ in range(350):
        idx = torch.cat([p[torch.randint(len(p), (64,))] for p in pools])
        real = data[idx]
        fake = generator(torch.cat([torch.randn(128,16), cond], dim=1))
        real_logit = critic(torch.cat([real, cond], dim=1))
        fake_logit = critic(torch.cat([fake.detach(), cond], dim=1))
        d_loss = softplus(-real_logit).mean() + softplus(fake_logit).mean()
        d_opt.zero_grad()
        d_loss.backward()
        d_opt.step()
        g_loss = softplus(-critic(torch.cat([fake, cond], dim=1))).mean()
        if penalty:
            rf = real.reshape(2,64,-1)
            ff = fake.reshape(2,64,-1)
            g_loss = g_loss + penalty * ((ff.mean(1)-rf.mean(1)).abs().mean()
                          + (ff.std(1,unbiased=False)-rf.std(1,unbiased=False)).abs().mean())
        g_opt.zero_grad()
        g_loss.backward()
        g_opt.step()
    with torch.no_grad():
        out = generator(torch.cat([torch.randn(n,16),torch.ones(n,1)], dim=1)).numpy()
    return np.expm1(low + out*span)


def project(x):
    # Enforce simple per-field bounds only. The diagnostics report precisely this set.
    a = np.rint(np.maximum(x,0))
    a[:,0] = np.maximum(a[:,0],1)
    a[:,1] = np.minimum(a[:,1],a[:,0])
    a[:,2] = np.minimum(a[:,2],a[:,1])
    a[:,3:] = np.minimum(a[:,3:],a[:,0:1])
    return a


def violations(x):
    return ((x[:,0] < 1) | (x < 0).any(1) | (x[:,1] > x[:,0]) |
            (x[:,2] > x[:,1]) | (x[:,3:] > x[:,0:1]).any(1))


def interpolate(minority, n, rng):
    u = StandardScaler().fit_transform(np.log1p(minority))
    near = NearestNeighbors(n_neighbors=5).fit(u).kneighbors(return_distance=False)
    i = rng.integers(len(minority),size=n)
    j = near[i,rng.integers(5,size=n)]
    return minority[i] + rng.uniform(size=(n,1))*(minority[j]-minority[i])


def evaluate(model, fit_x, fit_y, cal_neg, test_x, test_y, weights, seed):
    if model == "LR":
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000,random_state=seed))
        clf.fit(np.log1p(fit_x),fit_y,logisticregression__sample_weight=weights)
    else:
        clf = HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,l2_regularization=1,
                                             early_stopping=False,random_state=seed)
        clf.fit(np.log1p(fit_x),fit_y,sample_weight=weights)
    cal_score = clf.predict_proba(np.log1p(cal_neg))[:,1]
    threshold = np.quantile(cal_score,0.99,method="higher")
    score = clf.predict_proba(np.log1p(test_x))[:,1]
    pred = score > threshold
    prior_weights = np.where(test_y==1,.01/test_y.sum(),.99/(len(test_y)-test_y.sum()))
    return dict(threshold=threshold,recall=pred[test_y==1].mean(),fpr=pred[test_y==0].mean(),
                ap01=average_precision_score(test_y,score,sample_weight=prior_weights),
                cal_fpr=(cal_score>threshold).mean())


def run(archive, out):
    out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    x,y,b,splits = read_data(archive)
    target = x[(b>=80)&(y==1)]
    meta = dict(source=SOURCE,sha256=DIGEST,features=FEATURES,splits=splits,seeds=SEEDS,
                observed_bound_violation_rate=float(violations(x).mean()),python=sys.version,
                platform=platform.platform(),torch=torch.__version__,numpy=np.__version__,
                pandas=pd.__version__,sklearn=sklearn.__version__,scipy=scipy.__version__,
                tldextract=tldextract.__version__)
    (out/"design.json").write_text(json.dumps(meta,indent=2),encoding="utf8")
    diagnostics, rows = [], []
    for seed in SEEDS:
        draw = np.random.default_rng(seed)
        maj = draw.choice(np.flatnonzero((b<60)&(y==0)),4096,replace=False)
        pos = draw.choice(np.flatnonzero((b<60)&(y==1)),256,replace=False)
        for budget in (64,256):
            ids = np.r_[maj,pos[:budget]]
            real_x,real_y = x[ids],y[ids]
            minority = x[pos[:budget]]
            n = len(maj)-budget
            rng = np.random.default_rng(seed)
            arms = dict(real=None,weighted=None,bootstrap=minority[rng.integers(budget,size=n)],
                        interpolation=interpolate(minority,n,rng))
            for name,penalty in [("cGAN",0),("moment",10)]:
                start=time.perf_counter()
                raw=generate(real_x,real_y,seed,penalty,n)
                elapsed=time.perf_counter()-start
                arms[name]=raw
                arms[name+"+projection"]=project(raw)
                for arm in (name,name+"+projection"):
                    s=arms[arm]
                    distances=[ks_2samp(s[:,j],target[:,j],method="asymp").statistic for j in range(s.shape[1])]
                    diagnostics.append(dict(seed=seed,budget=budget,arm=arm,fit_generate_sec=elapsed,
                        ks=np.mean(distances),bound_failure=violations(s).mean(),
                        noninteger=(np.abs(s-np.rint(s))>1e-6).any(1).mean(),unique_fraction=len(np.unique(s,axis=0))/len(s)))
            for arm,s in arms.items():
                train_x=real_x if s is None else np.vstack([real_x,s])
                train_y=real_y if s is None else np.r_[real_y,np.ones(n,dtype=int)]
                weights=None
                if arm=="weighted":
                    counts=np.bincount(real_y)
                    weights=len(real_y)/(2*counts[real_y])
                for model in ("LR","HGB"):
                    result=evaluate(model,train_x,train_y,x[(b>=60)&(b<80)&(y==0)],
                                    x[b>=80],y[b>=80],weights,seed)
                    rows.append(dict(seed=seed,budget=budget,arm=arm,model=model,**result))
            print(f"Completed seed {seed}, budget {budget}",flush=True)
    pd.DataFrame(rows).to_csv(out/"scores.csv",index=False,lineterminator="\n")
    pd.DataFrame(diagnostics).to_csv(out/"diagnostics.csv",index=False,lineterminator="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,default=Path("cache/phiusiil.zip"))
    parser.add_argument("--out",type=Path,default=Path("results"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.archive,args.out)
