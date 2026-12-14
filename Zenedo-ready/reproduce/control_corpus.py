"""The three corpus diagnostics of Section 7.1, applied to a control corpus.

Each check asks only whether one corpus is internally consistent, so no pairing of
sources is involved and none of the objections to assembling a cross-corpus benchmark
applies. Writes control_corpus.csv with one row per diagnostic per corpus.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PHIUSIIL_FEATURES = ["URLLength", "NoOfEqualsInURL", "NoOfQMarkInURL", "NoOfAmpersandInURL",
                     "NoOfDegitsInURL", "NoOfLettersInURL", "NoOfOtherSpecialCharsInURL",
                     "DomainLength", "TLDLength", "NoOfSubDomain"]


def phiusiil(path):
    d = pd.read_csv(path, usecols=["URL", "FILENAME", "label"] + PHIUSIIL_FEATURES)
    u = d.URL.astype(str)
    agree = float((u.str.len() == d.URLLength).mean())
    qcols = ["NoOfEqualsInURL", "NoOfQMarkInURL", "NoOfAmpersandInURL"]
    legit = d.label == 1                                   # 1 is legitimate in this corpus
    anyq = (d[qcols] > 0).any(axis=1)
    sep = []
    for c in PHIUSIIL_FEATURES:
        L = d.loc[legit, c]
        sd = L.std()
        if sd:
            sep.append(abs(d.loc[~legit, c].mean() - L.mean()) / sd)
    return dict(corpus="PhiUSIIL", rows=len(d), legitimate=int(legit.sum()),
                feature_agreement=agree, urllength_agreement=agree,
                legit_with_query=int((anyq & legit).sum()),
                phish_with_query=int((anyq & ~legit).sum()),
                max_separation=float(max(sep)))


def control(path):
    d = pd.read_csv(path)
    u = d.url.astype(str)
    checks = {"length_url": u.str.len(), "nb_dots": u.str.count(r"\."),
              "nb_qm": u.str.count(r"\?"), "nb_eq": u.str.count("="),
              "nb_and": u.str.count("&"), "nb_slash": u.str.count("/"),
              "nb_hyphens": u.str.count("-"), "nb_at": u.str.count("@")}
    agree = float(min((v == d[k]).mean() for k, v in checks.items() if k in d))
    legit = d.status == "legitimate"
    anyq = (d[["nb_qm", "nb_eq", "nb_and"]] > 0).any(axis=1)
    sep = []
    for c in checks:
        if c in d:
            L = d.loc[legit, c]
            sd = L.std()
            if sd:
                sep.append(abs(d.loc[~legit, c].mean() - L.mean()) / sd)
    return dict(corpus="control", rows=len(d), legitimate=int(legit.sum()),
                feature_agreement=agree,
                urllength_agreement=float((u.str.len() == d.length_url).mean()),
                legit_with_query=int((anyq & legit).sum()),
                phish_with_query=int((anyq & ~legit).sum()),
                max_separation=float(max(sep)))


def main(phiusiil_path, control_path, out):
    rows = [phiusiil(phiusiil_path), control(control_path)]
    t = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "control_corpus.csv", index=False, lineterminator="\n")
    for r in rows:
        print(f"{r['corpus']:10s} rows {r['rows']:7d}  agreement {100*r['feature_agreement']:6.1f}%"
              f"  url length {100*r['urllength_agreement']:6.2f}%"
              f"  legit with query {r['legit_with_query']:5d}/{r['legitimate']}"
              f"  max separation {r['max_separation']:5.2f} SD")
    print("wrote", out / "control_corpus.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phiusiil", type=Path, required=True)
    ap.add_argument("--control", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    main(a.phiusiil, a.control, a.out)
