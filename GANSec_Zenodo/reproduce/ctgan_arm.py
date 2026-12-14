"""CTGAN as a published baseline, against the minority bootstrap and the tuned cGAN.

All three arms run in one environment so that library differences cancel in the
paired contrasts. The protocol matches the primary study: the same domain-grouped
split, the same per-seed real draw, the same augmentation count, the same detector
and the same threshold calibrated to a 1% false-positive budget on held-out
legitimate records. CTGAN runs at its published defaults; it is not tuned.
"""
import argparse, hashlib, ipaddress, json, sys, time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import tldextract
from ctgan import CTGAN
from sklearn.ensemble import HistGradientBoostingClassifier
from torch import nn

FEATURES = ["URLLength", "DomainLength", "TLDLength", "NoOfSubDomain", "NoOfLettersInURL",
            "NoOfDegitsInURL", "NoOfEqualsInURL", "NoOfQMarkInURL", "NoOfAmpersandInURL",
            "NoOfOtherSpecialCharsInURL"]
SEEDS = [11, 23, 37, 41, 53, 67, 79, 97]
TUNED = dict(width=128, depth=3, lr=0.001, steps=2000, lam=1.0, batch=64, project=True)
extract = tldextract.TLDExtract(suffix_list_urls=(), include_psl_private_domains=True, cache_dir=None)


@lru_cache(maxsize=None)
def group(host):
    host = host.lower().strip().rstrip(".")
    try:
        return str(ipaddress.ip_address(host))
    except ValueError:
        return extract(host).registered_domain or host


def bucket(key):
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") % 100


def project(x):
    a = np.rint(np.maximum(x, 0))
    a[:, 0] = np.maximum(a[:, 0], 1)
    a[:, 1] = np.minimum(a[:, 1], a[:, 0])
    a[:, 2] = np.minimum(a[:, 2], a[:, 1])
    a[:, 3:] = np.minimum(a[:, 3:], a[:, 0:1])
    return a


def mlp(n_in, n_out, width, depth):
    layers, d = [], n_in
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.LeakyReLU(0.2)]
        d = width
    return nn.Sequential(*layers, nn.Linear(d, n_out))


def tuned_cgan(x, y, seed, n, cfg=TUNED):
    torch.manual_seed(seed)
    u = np.log1p(x); low = u.min(0); span = np.maximum(u.max(0) - low, 1e-6)
    data = torch.tensor((u - low) / span, dtype=torch.float32)
    pools = [torch.from_numpy(np.flatnonzero(y == c)) for c in range(2)]
    bs, w, dp = cfg["batch"], cfg["width"], cfg["depth"]
    cond = torch.cat([torch.zeros(bs, 1), torch.ones(bs, 1)])
    G = nn.Sequential(mlp(17, x.shape[1], w, dp), nn.Sigmoid())
    D = mlp(x.shape[1] + 1, 1, w, dp)
    go = torch.optim.Adam(G.parameters(), lr=cfg["lr"], betas=(0.5, 0.99))
    do = torch.optim.Adam(D.parameters(), lr=cfg["lr"], betas=(0.5, 0.99))
    sp = nn.functional.softplus
    for _ in range(cfg["steps"]):
        idx = torch.cat([p[torch.randint(len(p), (bs,))] for p in pools])
        real = data[idx]
        fake = G(torch.cat([torch.randn(2 * bs, 16), cond], 1))
        dl = sp(-D(torch.cat([real, cond], 1))).mean() + sp(D(torch.cat([fake.detach(), cond], 1))).mean()
        do.zero_grad(); dl.backward(); do.step()
        gl = sp(-D(torch.cat([fake, cond], 1))).mean()
        if cfg["lam"]:
            rf, ff = real.reshape(2, bs, -1), fake.reshape(2, bs, -1)
            gl = gl + cfg["lam"] * ((ff.mean(1) - rf.mean(1)).abs().mean()
                                    + (ff.std(1, unbiased=False) - rf.std(1, unbiased=False)).abs().mean())
        go.zero_grad(); gl.backward(); go.step()
    with torch.no_grad():
        out = G(torch.cat([torch.randn(n, 16), torch.ones(n, 1)], 1)).numpy()
    raw = np.expm1(low + out * span)
    return project(raw) if cfg["project"] else raw


def ctgan_arm(x, y, seed, n, epochs, threads=8):
    """CTGAN at published defaults, conditioned on the phishing label."""
    torch.set_num_threads(threads)          # CTGAN is not part of the bit-exact claim
    torch.manual_seed(seed); np.random.seed(seed)
    df = pd.DataFrame(x, columns=FEATURES)
    df["label"] = y.astype(int)
    model = CTGAN(epochs=epochs, cuda=False, verbose=False)
    model.set_random_state(seed)
    model.fit(df, discrete_columns=["label"])
    out = model.sample(n, condition_column="label", condition_value=1)
    torch.set_num_threads(1)
    return out[FEATURES].to_numpy(dtype=float)


def violations(a):
    return ((a[:, 0] < 1) | (a < 0).any(1) | (a[:, 1] > a[:, 0]) |
            (a[:, 2] > a[:, 1]) | (a[:, 3:] > a[:, 0:1]).any(1))


def diagnostics(syn, target):
    from scipy.stats import ks_2samp
    ks = float(np.mean([ks_2samp(syn[:, j], target[:, j], method="asymp").statistic
                        for j in range(syn.shape[1])]))
    return dict(ks=ks,
                bound_failure=float(violations(syn).mean()),
                noninteger=float((np.abs(syn - np.rint(syn)) > 1e-6).any(1).mean()),
                unique_fraction=float(len(np.unique(syn, axis=0)) / len(syn)))


def evaluate(train_x, train_y, cal_neg, te_pos, te_neg, seed):
    clf = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, l2_regularization=1,
                                         early_stopping=False, random_state=seed)
    clf.fit(np.log1p(train_x), train_y)
    tau = np.quantile(clf.predict_proba(np.log1p(cal_neg))[:, 1], 0.99, method="higher")
    return float((clf.predict_proba(np.log1p(te_pos))[:, 1] > tau).mean()), \
           float((clf.predict_proba(np.log1p(te_neg))[:, 1] > tau).mean())


def main(archive, out, epochs):
    torch.set_num_threads(1)
    f = pd.read_csv(archive, usecols=FEATURES + ["Domain", "label", "FILENAME"])
    x = f[FEATURES].to_numpy(float)
    y = (f.label.to_numpy() == 0).astype(int)
    b = f.Domain.map(group).map(bucket).to_numpy()
    tr_neg = np.flatnonzero((b < 60) & (y == 0)); tr_pos = np.flatnonzero((b < 60) & (y == 1))
    cal_neg = x[(b >= 60) & (b < 80) & (y == 0)]
    other = f.FILENAME.astype(str).str.match(r"^[A-Za-z]").to_numpy()
    te_pos = x[(b >= 80) & (y == 1)]; te_neg = x[(b >= 80) & (y == 0)]
    te_unpref = x[(b >= 80) & (y == 1) & ~other]
    te_other = x[(b >= 80) & (y == 1) & other]
    print(f"test halves: unprefixed {len(te_unpref)}, other feeds {len(te_other)}", flush=True)
    print(f"train {len(tr_neg)}/{len(tr_pos)}  cal {len(cal_neg)}  test {len(te_neg)}/{len(te_pos)}",
          f"| CTGAN epochs={epochs}", flush=True)

    rows, t0 = [], time.time()
    for seed in SEEDS:
        dr = np.random.default_rng(seed)
        maj = dr.choice(tr_neg, 4096, replace=False)
        pos = dr.choice(tr_pos, 256, replace=False)
        for budget in (64, 256):
            ids = np.r_[maj, pos[:budget]]
            rx, ry = x[ids], y[ids]
            n = 4096 - budget
            br = np.random.default_rng(seed)
            arms = {"bootstrap": x[pos[:budget]][br.integers(budget, size=n)],
                    "tuned_cGAN": tuned_cgan(rx, ry, seed, n),
                    "CTGAN": ctgan_arm(rx, ry, seed, n, epochs)}
            for arm, syn in arms.items():
                tx, ty = np.vstack([rx, syn]), np.r_[ry, np.ones(n, int)]
                r, fp = evaluate(tx, ty, cal_neg, te_pos, te_neg, seed)
                ru, _ = evaluate(tx, ty, cal_neg, te_unpref, te_neg, seed)
                ro, _ = evaluate(tx, ty, cal_neg, te_other, te_neg, seed)
                d = diagnostics(syn, te_pos) if arm != "bootstrap" else {}
                rows.append(dict(seed=seed, budget=budget, arm=arm, recall=r, fpr=fp,
                                 recall_unprefixed=ru, recall_other=ro, **d))
            print(f"  seed {seed} budget {budget} done ({time.time()-t0:.0f}s)", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "ctgan_scores.csv", index=False, lineterminator="\n")
    import ctgan as _c, sklearn
    (out / "ctgan_env.json").write_text(json.dumps(
        {"ctgan": _c.__version__, "torch": torch.__version__, "sklearn": sklearn.__version__,
         "numpy": np.__version__, "pandas": pd.__version__, "epochs": epochs}, indent=2), encoding="utf8")
    print("wrote", out / "ctgan_scores.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--config", type=Path, default=None,
                    help="tuned_config.json; defaults to the configuration embedded above")
    a = ap.parse_args()
    if a.config:
        import json

        loaded = json.loads(a.config.read_text())
        assert set(loaded) == set(TUNED), f"config keys differ: {sorted(set(loaded) ^ set(TUNED))}"
        TUNED.update(loaded)        # mutated in place, so the default argument sees it
    main(a.archive, a.out, a.epochs)
