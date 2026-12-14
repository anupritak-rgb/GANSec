"""Cross-source generalisation test.

Identical training, calibration and models as the primary study; only the
source of the TEST phishing records changes. PhiUSIIL assembles its phishing
class from several feeds, marked by an alphabetic prefix on FILENAME
(mw, oph, op, m2w, ...). We train on phishing from the unprefixed block
(source A) and score the same fitted detector twice: once against held-out
source-A phishing (matched), once against phishing from the other feeds
(shifted). Legitimate records are common to both conditions.
"""
import argparse, re, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment import FEATURES, SEEDS, bucket, generate, group, interpolate, project

PREFIXED = re.compile(r"^[A-Za-z]")
TRAIN_SOURCE = "A"


def load(archive):
    frame = pd.read_csv(archive, usecols=FEATURES + ["Domain", "label", "FILENAME"])
    x = frame[FEATURES].to_numpy(dtype=float)
    y = (frame.label.to_numpy() == 0).astype(int)
    b = frame.Domain.map(group).map(bucket).to_numpy()
    other_feed = frame.FILENAME.astype(str).str.match(PREFIXED).to_numpy()
    return x, y, b, other_feed


def endpoints(clf, cal_neg, test_neg, test_pos):
    cal = clf.predict_proba(np.log1p(cal_neg))[:, 1]
    tau = np.quantile(cal, 0.99, method="higher")
    neg = clf.predict_proba(np.log1p(test_neg))[:, 1]
    pos = clf.predict_proba(np.log1p(test_pos))[:, 1]
    score = np.r_[pos, neg]
    truth = np.r_[np.ones(len(pos), int), np.zeros(len(neg), int)]
    w = np.where(truth == 1, .01 / len(pos), .99 / len(neg))
    return dict(recall=(pos > tau).mean(), fpr=(neg > tau).mean(),
                ap01=average_precision_score(truth, score, sample_weight=w))


def run(archive, out, TRAIN_SOURCE="A"):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    x, y, b, other = load(archive)

    tr_neg = np.flatnonzero((b < 60) & (y == 0))
    if TRAIN_SOURCE == "A":
        tr_pos = np.flatnonzero((b < 60) & (y == 1) & ~other)   # source A only
    else:
        tr_pos = np.flatnonzero((b < 60) & (y == 1))            # all feeds, as the paper does
    cal_neg = x[(b >= 60) & (b < 80) & (y == 0)]
    te_neg = x[(b >= 80) & (y == 0)]
    te_pos_matched = x[(b >= 80) & (y == 1) & ~other]          # source A
    te_pos_shifted = x[(b >= 80) & (y == 1) & other]           # other feeds
    print(f"train legit {len(tr_neg)}, train phishing (source A) {len(tr_pos)}")
    print(f"calibration legit {len(cal_neg)}, test legit {len(te_neg)}")
    print(f"test phishing matched {len(te_pos_matched)}, shifted {len(te_pos_shifted)}", flush=True)

    rows = []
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
                    if model == "LR":
                        clf = make_pipeline(StandardScaler(),
                                            LogisticRegression(max_iter=1000, random_state=seed))
                        clf.fit(np.log1p(train_x), train_y,
                                logisticregression__sample_weight=weights)
                    else:
                        clf = HistGradientBoostingClassifier(
                            max_iter=100, max_leaf_nodes=15, l2_regularization=1,
                            early_stopping=False, random_state=seed)
                        clf.fit(np.log1p(train_x), train_y, sample_weight=weights)
                    for cond, tp in [("matched", te_pos_matched), ("shifted", te_pos_shifted)]:
                        rows.append(dict(seed=seed, budget=budget, arm=arm, model=model,
                                         condition=cond,
                                         **endpoints(clf, cal_neg, te_neg, tp)))
            print(f"seed {seed}, budget {budget} done", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "shift_scores.csv", index=False, lineterminator="\n")
    print("wrote", out / "shift_scores.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--train-source", choices=["A", "all"], default="A")
    a = ap.parse_args()
    TRAIN_SOURCE = a.train_source
    print("training phishing source:", TRAIN_SOURCE)
    with threadpool_limits(limits=1):
        run(a.archive, a.out, a.train_source)
