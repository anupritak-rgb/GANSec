"""Tuned conditional generator baseline.

The primary study fixes one generator architecture. This searches over
architecture, optimisation and the moment penalty, selects on a validation
split carved from the training domains (never the test pool), and then
evaluates the selected configuration against the minority bootstrap on the
untouched test pool. The augmentation count is held fixed so that every arm
still trains on the same number of rows.
"""
import argparse, itertools, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment import FEATURES, SEEDS, bucket, group, project

SEARCH_SEEDS = SEEDS[:4]          # selection uses half the seeds
BUDGET = 256                      # the headline label budget


def mlp(n_in, n_out, width, depth):
    layers, d = [], n_in
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.LeakyReLU(0.2)]
        d = width
    return nn.Sequential(*layers, nn.Linear(d, n_out))


def generate(x, y, seed, cfg, n):
    torch.manual_seed(seed)
    u = np.log1p(x)
    low = u.min(axis=0)
    span = np.maximum(u.max(axis=0) - low, 1e-6)
    data = torch.tensor((u - low) / span, dtype=torch.float32)
    pools = [torch.from_numpy(np.flatnonzero(y == c)) for c in range(2)]
    bs, w, dp = cfg["batch"], cfg["width"], cfg["depth"]
    cond = torch.cat([torch.zeros(bs, 1), torch.ones(bs, 1)])
    G = nn.Sequential(mlp(17, x.shape[1], w, dp), nn.Sigmoid())
    D = mlp(x.shape[1] + 1, 1, w, dp)
    gopt = torch.optim.Adam(G.parameters(), lr=cfg["lr"], betas=(0.5, 0.99))
    dopt = torch.optim.Adam(D.parameters(), lr=cfg["lr"], betas=(0.5, 0.99))
    sp = nn.functional.softplus
    for _ in range(cfg["steps"]):
        idx = torch.cat([p[torch.randint(len(p), (bs,))] for p in pools])
        real = data[idx]
        fake = G(torch.cat([torch.randn(2 * bs, 16), cond], dim=1))
        d_loss = sp(-D(torch.cat([real, cond], 1))).mean() + sp(D(torch.cat([fake.detach(), cond], 1))).mean()
        dopt.zero_grad(); d_loss.backward(); dopt.step()
        g_loss = sp(-D(torch.cat([fake, cond], 1))).mean()
        if cfg["lam"]:
            rf, ff = real.reshape(2, bs, -1), fake.reshape(2, bs, -1)
            g_loss = g_loss + cfg["lam"] * ((ff.mean(1) - rf.mean(1)).abs().mean()
                                            + (ff.std(1, unbiased=False) - rf.std(1, unbiased=False)).abs().mean())
        gopt.zero_grad(); g_loss.backward(); gopt.step()
    with torch.no_grad():
        out = G(torch.cat([torch.randn(n, 16), torch.ones(n, 1)], dim=1)).numpy()
    raw = np.expm1(low + out * span)
    return project(raw) if cfg["project"] else raw


def recall_at_budget(train_x, train_y, cal_neg, pos, neg, seed):
    clf = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, l2_regularization=1,
                                         early_stopping=False, random_state=seed)
    clf.fit(np.log1p(train_x), train_y)
    tau = np.quantile(clf.predict_proba(np.log1p(cal_neg))[:, 1], 0.99, method="higher")
    return float((clf.predict_proba(np.log1p(pos))[:, 1] > tau).mean()), \
           float((clf.predict_proba(np.log1p(neg))[:, 1] > tau).mean())


def main(archive, out):
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    f = pd.read_csv(archive, usecols=FEATURES + ["Domain", "label"])
    x = f[FEATURES].to_numpy(float)
    y = (f.label.to_numpy() == 0).astype(int)
    b = f.Domain.map(group).map(bucket).to_numpy()

    fit_neg = np.flatnonzero((b < 48) & (y == 0)); fit_pos = np.flatnonzero((b < 48) & (y == 1))
    val_pos = x[(b >= 48) & (b < 60) & (y == 1)]; val_neg = x[(b >= 48) & (b < 60) & (y == 0)]
    tr_neg = np.flatnonzero((b < 60) & (y == 0)); tr_pos = np.flatnonzero((b < 60) & (y == 1))
    cal_neg = x[(b >= 60) & (b < 80) & (y == 0)]
    te_pos = x[(b >= 80) & (y == 1)]; te_neg = x[(b >= 80) & (y == 0)]
    print(f"fit {len(fit_neg)}/{len(fit_pos)}  val {len(val_neg)}/{len(val_pos)}  "
          f"train {len(tr_neg)}/{len(tr_pos)}  test {len(te_neg)}/{len(te_pos)}", flush=True)

    rng = np.random.default_rng(2024)
    grid = dict(width=[64, 128, 256], depth=[2, 3], lr=[3e-4, 1e-3, 3e-3],
                steps=[350, 1000, 2000], lam=[0, 1, 10], batch=[64, 128], project=[False, True])
    allcfg = [dict(zip(grid, v)) for v in itertools.product(*grid.values())]
    cfgs = [allcfg[i] for i in rng.choice(len(allcfg), 40, replace=False)]

    rows = []
    t0 = time.time()
    for ci, cfg in enumerate(cfgs, 1):
        rec = []
        for seed in SEARCH_SEEDS:
            dr = np.random.default_rng(seed)
            maj = dr.choice(fit_neg, 4096, replace=False)
            pos = dr.choice(fit_pos, BUDGET, replace=False)
            n = 4096 - BUDGET
            syn = generate(x[np.r_[maj, pos]], y[np.r_[maj, pos]], seed, cfg, n)
            tx = np.vstack([x[np.r_[maj, pos]], syn])
            ty = np.r_[y[np.r_[maj, pos]], np.ones(n, int)]
            r, _ = recall_at_budget(tx, ty, cal_neg, val_pos, val_neg, seed)
            rec.append(r)
        rows.append({**cfg, "val_recall": float(np.mean(rec))})
        print(f"[{ci:2d}/40] {cfg} val_recall={np.mean(rec):.4f}  ({time.time()-t0:.0f}s)", flush=True)

    tab = pd.DataFrame(rows).sort_values("val_recall", ascending=False)
    out.mkdir(parents=True, exist_ok=True)
    tab.to_csv(out / "tuning_search.csv", index=False, lineterminator="\n")
    best = {k: tab.iloc[0][k] for k in grid}
    best["width"] = int(best["width"]); best["depth"] = int(best["depth"])
    best["steps"] = int(best["steps"]); best["batch"] = int(best["batch"])
    best["lam"] = float(best["lam"]); best["lr"] = float(best["lr"]); best["project"] = bool(best["project"])
    print("\nselected:", best, "val_recall", round(tab.iloc[0].val_recall, 4), flush=True)

    final = []
    for seed in SEEDS:
        dr = np.random.default_rng(seed)
        maj = dr.choice(tr_neg, 4096, replace=False)
        pos = dr.choice(tr_pos, 256, replace=False)
        for budget in (64, 256):
            ids = np.r_[maj, pos[:budget]]
            n = 4096 - budget
            rx, ry = x[ids], y[ids]
            br = np.random.default_rng(seed)
            arms = {"bootstrap": x[pos[:budget]][br.integers(budget, size=n)],
                    "tuned_cGAN": generate(rx, ry, seed, best, n)}
            for arm, syn in arms.items():
                r, fp = recall_at_budget(np.vstack([rx, syn]), np.r_[ry, np.ones(n, int)],
                                         cal_neg, te_pos, te_neg, seed)
                final.append(dict(seed=seed, budget=budget, arm=arm, recall=r, fpr=fp))
        print(f"final seed {seed} done ({time.time()-t0:.0f}s)", flush=True)
    pd.DataFrame(final).to_csv(out / "tuned_final.csv", index=False, lineterminator="\n")
    (out / "tuned_config.json").write_text(json.dumps(best, indent=2), encoding="utf8")
    print("wrote", out / "tuned_final.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    with threadpool_limits(limits=1):
        main(a.archive, a.out)
