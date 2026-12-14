"""Summarise the CTGAN arm against the bootstrap and the tuned cGAN.

All three arms come from one run in one environment, so the paired contrasts
are internally consistent even though that environment is not the pinned one
used for the reproduction.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

src = Path(sys.argv[1] if len(sys.argv) > 1 else "ctgan_scores.csv")
d = pd.read_csv(src)
ARMS = ["bootstrap", "tuned_cGAN", "CTGAN"]

print(f"records: {len(d)}  (expected {8*2*3})")
print()
print("Mean boosted-tree recall (%) on the full test pool")
print(f"  {'arm':14s} {'64 labels':>11s} {'256 labels':>12s}")
m = d.groupby(["arm", "budget"]).recall.mean() * 100
for a in ARMS:
    print(f"  {a:14s} {m[(a, 64)]:11.1f} {m[(a, 256)]:12.1f}")

print()
print("Paired difference from the bootstrap (percentage points, draws won of eight)")
p = d.pivot_table(index=["seed", "budget"], columns="arm", values="recall")
for a in ["tuned_cGAN", "CTGAN"]:
    for b in (64, 256):
        s = p.xs(b, level="budget")
        diff = (s[a] - s["bootstrap"]) * 100
        print(f"  {a:12s} budget {b:3d}: {diff.mean():+6.2f}  "
              f"[{diff.min():+6.2f}, {diff.max():+6.2f}]  wins {int((diff > 0).sum())}/8")

print()
print("Head-to-head: CTGAN minus tuned cGAN")
for b in (64, 256):
    s = p.xs(b, level="budget")
    diff = (s["CTGAN"] - s["tuned_cGAN"]) * 100
    print(f"  budget {b:3d}: {diff.mean():+6.2f} pp, CTGAN wins {int((diff > 0).sum())}/8")

print()
print("Achieved false-positive rate (%), budget is 1%")
print((d.groupby(["arm", "budget"]).fpr.mean() * 100).round(3).to_string())

print()
print("Validity and fidelity of generated rows (generators only)")
g = d[d.arm != "bootstrap"].groupby(["arm", "budget"])[
    ["ks", "bound_failure", "noninteger", "unique_fraction"]].mean()
print(g.round(4).to_string())
print()
print("CTGAN rows violating the admissible set, as a percentage:")
for b in (64, 256):
    v = d[(d.arm == "CTGAN") & (d.budget == b)].bound_failure.mean() * 100
    print(f"  budget {b}: {v:.1f}%")
