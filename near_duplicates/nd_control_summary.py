"""Inflation under near-duplicate group CV versus the random-group control (dataset unit, bootstrap 10,000)."""
import pathlib
import numpy as np, pandas as pd
HERE = pathlib.Path(__file__).resolve().parent
rng = np.random.default_rng(20261018)
def boot(x, B=10000):
    x = np.asarray(x); i = rng.integers(0, len(x), (B, len(x)))
    return x.mean(), np.quantile(x[i].mean(1), .025), np.quantile(x[i].mean(1), .975), int((x > 0).sum())
a = pd.read_csv(HERE / "results" / "nd_folds.csv"); c = pd.read_csv(HERE / "results" / "nd_control_folds.csv")
m = pd.concat([a[a.resampler.eq("none")], c]).groupby(["dataset", "scheme", "clf"])[["mcc", "auc"]].mean().reset_index()
def get(sch, clf): return m[(m.scheme == sch) & (m.clf == clf)].set_index("dataset")
print("== std - scheme, untreated ==")
for sch in ("ngroup05", "pgroup05", "ngroup10", "pgroup10"):
    for clf in ("LR", "RF", "LGBM"):
        s, t = get("std", clf), get(sch, clf); mu, lo, hi, n = boot((s.mcc - t.mcc).values)
        print(f"{sch} {clf:4s} dMCC={mu:+.3f} [{lo:+.3f},{hi:+.3f}] {n}/9 dAUC={(s.auc - t.auc).mean():+.3f}")
print("== random-group control - near-duplicate group (leakage net of grouping) ==")
for tau in ("05", "10"):
    for clf in ("LR", "RF", "LGBM"):
        s, t = get("pgroup" + tau, clf), get("ngroup" + tau, clf); mu, lo, hi, n = boot((s.mcc - t.mcc).values)
        print(f"tau=.{tau} {clf:4s} {mu:+.3f} [{lo:+.3f},{hi:+.3f}] {n}/9")
