"""The full eight-arm study, run on coordinates recomputed from the released URLs.

Identical protocol to the primary study: the same domain-grouped partition, the
same per-seed draws, the same augmentation operators, detectors and calibration.
The only change is that the ten coordinates are recomputed from the released URL
strings under one rule applied to every record, instead of being read from the
archived columns. Recall is reported on the full test pool and on each phishing
provenance separately.
"""
import argparse, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment import FEATURES, SEEDS, bucket, generate, group, interpolate, project


def recompute(df):
    u = df.URL.astype(str)
    dom = df.Domain.astype(str)
    tld = df.TLD.astype(str)
    eq, qm, amp = u.str.count("="), u.str.count(r"\?"), u.str.count("&")
    nonaln = u.str.count(r"[^A-Za-z0-9]")
    return pd.DataFrame({
        "URLLength": u.str.len(),
        "DomainLength": dom.str.len(),
        "TLDLength": tld.str.len(),
        "NoOfSubDomain": (dom.str.count(r"\.") - tld.str.count(r"\.") - 1).clip(lower=0),
        "NoOfLettersInURL": u.str.count(r"[A-Za-z]"),
        "NoOfDegitsInURL": u.str.count(r"[0-9]"),
        "NoOfEqualsInURL": eq,
        "NoOfQMarkInURL": qm,
        "NoOfAmpersandInURL": amp,
        "NoOfOtherSpecialCharsInURL": nonaln - eq - qm - amp,
    })[FEATURES].to_numpy(float)


def fit(model, train_x, train_y, weights, seed):
    if model == "LR":
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed))
        clf.fit(np.log1p(train_x), train_y, logisticregression__sample_weight=weights)
    else:
        clf = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, l2_regularization=1,
                                             early_stopping=False, random_state=seed)
        clf.fit(np.log1p(train_x), train_y, sample_weight=weights)
    return clf


def run(archive, out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    df = pd.read_csv(archive, usecols=["URL", "Domain", "TLD", "FILENAME", "label"])
    x = recompute(df)
    y = (df.label.to_numpy() == 0).astype(int)
    b = df.Domain.map(group).map(bucket).to_numpy()
    other = df.FILENAME.astype(str).str.match(r"^[A-Za-z]").to_numpy()

    tr_neg = np.flatnonzero((b < 60) & (y == 0))
    tr_pos = np.flatnonzero((b < 60) & (y == 1))
    cal_neg = x[(b >= 60) & (b < 80) & (y == 0)]
    te_neg = x[(b >= 80) & (y == 0)]
    te_all = x[(b >= 80) & (y == 1)]
    te_unp = x[(b >= 80) & (y == 1) & ~other]
    te_oth = x[(b >= 80) & (y == 1) & other]
    print(f"train {len(tr_neg)}/{len(tr_pos)}  cal {len(cal_neg)}  test neg {len(te_neg)}  "
          f"pos full/unprefixed/other {len(te_all)}/{len(te_unp)}/{len(te_oth)}", flush=True)

    rows, t0 = [], time.time()
    for seed in SEEDS:
        draw = np.random.default_rng(seed)
        maj = draw.choice(tr_neg, 4096, replace=False)
        pos = draw.choice(tr_pos, 256, replace=False)
        for budget in (64, 256):
            ids = np.r_[maj, pos[:budget]]
            real_x, real_y = x[ids], y[ids]
            minority = x[pos[:budget]]
            n = len(maj) - budget
            rng = np.random.default_rng(seed)
            arms = dict(real=None, weighted=None,
                        bootstrap=minority[rng.integers(budget, size=n)],
                        interpolation=interpolate(minority, n, rng))
            for name, penalty in [("cGAN", 0), ("moment", 10)]:
                raw = generate(real_x, real_y, seed, penalty, n)
                arms[name] = raw
                arms[name + "+projection"] = project(raw)
            for arm, s in arms.items():
                train_x = real_x if s is None else np.vstack([real_x, s])
                train_y = real_y if s is None else np.r_[real_y, np.ones(n, dtype=int)]
                weights = None
                if arm == "weighted":
                    counts = np.bincount(real_y)
                    weights = len(real_y) / (2 * counts[real_y])
                for model in ("LR", "HGB"):
                    clf = fit(model, train_x, train_y, weights, seed)
                    tau = np.quantile(clf.predict_proba(np.log1p(cal_neg))[:, 1], 0.99, method="higher")
                    sc = lambda a: float((clf.predict_proba(np.log1p(a))[:, 1] > tau).mean())
                    rows.append(dict(seed=seed, budget=budget, arm=arm, model=model,
                                     recall=sc(te_all), recall_unprefixed=sc(te_unp),
                                     recall_other=sc(te_oth), fpr=sc(te_neg)))
            print(f"  seed {seed} budget {budget} done ({time.time()-t0:.0f}s)", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "allarms_recomputed.csv", index=False, lineterminator="\n")
    print("wrote", out / "allarms_recomputed.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    with threadpool_limits(limits=1):
        run(a.archive, a.out)
