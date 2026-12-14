"""Recompute the ten coordinates from the released URL strings under one rule.

The archived counts are not reproducible from the released strings: URLLength is
one character short of the literal length for every legitimate record and for
part of the phishing class, and the letter and special-character counts appear
to be taken on a scheme-stripped string with a further off-by-one. Rather than
reverse-engineer that, this applies a single documented rule to every record and
asks whether the composition findings survive.
"""
import hashlib, ipaddress, re
from functools import lru_cache

import numpy as np
from pathlib import Path

import pandas as pd
import tldextract
from sklearn.ensemble import HistGradientBoostingClassifier

ARCH = ["URLLength", "DomainLength", "TLDLength", "NoOfSubDomain", "NoOfLettersInURL",
        "NoOfDegitsInURL", "NoOfEqualsInURL", "NoOfQMarkInURL", "NoOfAmpersandInURL",
        "NoOfOtherSpecialCharsInURL"]
SEEDS = [11, 23, 37, 41, 53, 67, 79, 97]
extract = tldextract.TLDExtract(suffix_list_urls=(), include_psl_private_domains=True, cache_dir=None)


@lru_cache(maxsize=None)
def group(h):
    h = h.lower().strip().rstrip(".")
    try:
        return str(ipaddress.ip_address(h))
    except ValueError:
        return extract(h).registered_domain or h


def bucket(k):
    return int.from_bytes(hashlib.sha256(k.encode()).digest()[:8], "big") % 100


def recompute(df):
    """One rule, applied identically to every record, on the released URL string."""
    u = df.URL.astype(str)
    dom = df.Domain.astype(str)
    tld = df.TLD.astype(str)
    nonaln = u.str.count(r"[^A-Za-z0-9]")
    eq, qm, amp = u.str.count("="), u.str.count(r"\?"), u.str.count("&")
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
    }).to_numpy(float)


def recall_halves(x, y, b, other, tag):
    tr_neg = np.flatnonzero((b < 60) & (y == 0)); tr_pos = np.flatnonzero((b < 60) & (y == 1))
    cal = x[(b >= 60) & (b < 80) & (y == 0)]
    te_neg = x[(b >= 80) & (y == 0)]
    hi = x[(b >= 80) & (y == 1) & ~other]      # unprefixed
    lo = x[(b >= 80) & (y == 1) & other]       # other feeds
    out = []
    for seed in SEEDS:
        dr = np.random.default_rng(seed)
        maj = dr.choice(tr_neg, 4096, replace=False)
        pos = dr.choice(tr_pos, 256, replace=False)
        for budget in (64, 256):
            ids = np.r_[maj, pos[:budget]]
            br = np.random.default_rng(seed)
            syn = x[pos[:budget]][br.integers(budget, size=4096 - budget)]
            tx = np.vstack([x[ids], syn]); ty = np.r_[y[ids], np.ones(4096 - budget, int)]
            clf = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15,
                                                 l2_regularization=1, early_stopping=False,
                                                 random_state=seed)
            clf.fit(np.log1p(tx), ty)
            tau = np.quantile(clf.predict_proba(np.log1p(cal))[:, 1], 0.99, method="higher")
            out.append(dict(features=tag, seed=seed, budget=budget,
                            unprefixed=float((clf.predict_proba(np.log1p(hi))[:, 1] > tau).mean()),
                            other=float((clf.predict_proba(np.log1p(lo))[:, 1] > tau).mean()),
                            fpr=float((clf.predict_proba(np.log1p(te_neg))[:, 1] > tau).mean())))
    return out


def main(archive, outdir):
    df = pd.read_csv(archive, usecols=["URL", "Domain", "TLD", "FILENAME", "label"] + ARCH)
    y = (df.label.to_numpy() == 0).astype(int)
    b = df.Domain.map(group).map(bucket).to_numpy()
    other = df.FILENAME.astype(str).str.match(r"^[A-Za-z]").to_numpy()
    xa = df[ARCH].to_numpy(float)
    xr = recompute(df)

    L, A, B = (y == 0), (y == 1) & ~other, (y == 1) & other
    print("separation from legitimate, in legitimate standard deviations")
    print(f"  {'coordinate':28s} {'archived A':>11s} {'archived B':>11s} {'recomp A':>10s} {'recomp B':>10s}")
    for j, name in enumerate(ARCH):
        row = []
        for x in (xa, xr):
            mu, sd = x[L, j].mean(), x[L, j].std()
            row += [abs(x[A, j].mean() - mu) / sd if sd else np.inf,
                    abs(x[B, j].mean() - mu) / sd if sd else np.inf]
        print(f"  {name:28s} {row[0]:11.2f} {row[1]:11.2f} {row[2]:10.2f} {row[3]:10.2f}")

    print()
    print("query characters on the recomputed features")
    qi = [ARCH.index(c) for c in ["NoOfEqualsInURL", "NoOfQMarkInURL", "NoOfAmpersandInURL"]]
    for tag, x in [("archived", xa), ("recomputed", xr)]:
        legit_any = (x[np.ix_(L, qi)] > 0).any(1).sum()
        phish_any = (x[np.ix_(y == 1, qi)] > 0).any(1).sum()
        print(f"  {tag:11s} legitimate with a query character: {int(legit_any):6d} / {int(L.sum())}"
              f"   phishing: {int(phish_any):6d} / {int((y==1).sum())}")

    print()
    rows = recall_halves(xa, y, b, other, "archived") + recall_halves(xr, y, b, other, "recomputed")
    r = pd.DataFrame(rows)
    out = r.groupby(["features", "budget"])[["unprefixed", "other", "fpr"]].mean() * 100
    print("bootstrap arm, boosted-tree recall (%) by half")
    print(out.round(1).to_string())
    outdir.mkdir(parents=True, exist_ok=True)
    r.to_csv(outdir / "recompute_scores.csv", index=False, lineterminator="\n")
    print("\nwrote", outdir / "recompute_scores.csv")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("."))
    a = ap.parse_args()
    main(a.archive, a.out)
