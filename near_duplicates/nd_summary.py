"""Summaries of nd_folds.csv, using the paper's conventions (dataset = unit, bootstrap 95% CI, 10,000 resamples)."""
import pathlib
import numpy as np, pandas as pd
from scipy.stats import spearmanr

HERE = pathlib.Path(__file__).resolve().parent
df = pd.read_csv(HERE / "results" / "nd_folds.csv")
rng = np.random.default_rng(20261018)


def boot(x, B=10000):
    x = np.asarray(x); i = rng.integers(0, len(x), (B, len(x)))
    return x.mean(), np.quantile(x[i].mean(1), 0.025), np.quantile(x[i].mean(1), 0.975), int((x > 0).sum())


std = df[df.scheme.eq("std")]
fl = std.drop_duplicates(["dataset", "repeat", "fold"]).groupby("dataset")[
    ["share_e05", "share_e10", "share_c9999", "defshare_e05", "defshare_e10", "defshare_c9999", "nn_dist_median"]].mean()
print("== near-duplicate shares on cleaned data, standard folds (mean of 25 folds) ==")
print((fl * 100).round(1).to_string())
print("pooled over datasets (mean of dataset means):", (fl.mean() * 100).round(1).to_dict())
# pooled over all test rows
w = std.drop_duplicates(["dataset", "repeat", "fold"])
for k in ("e05", "e10", "c9999"):
    print(k, "row-weighted share", round(100 * (w[f"share_{k}"] * w.n_test).sum() / w.n_test.sum(), 1))

m = df.groupby(["dataset", "scheme", "clf", "resampler"])[["mcc", "auc", "gmean", "bacc"]].mean().reset_index()
print("\n== sanity: standard CV cleaned data, mean over datasets and learners (paper: none 0.289, SMOTE 0.327) ==")
print(m[m.scheme.eq("std")].groupby("resampler")[["mcc", "gmean", "auc"]].mean().round(3))

print("\n== inflation = std - near-dup group CV, untreated ==")
for sch in ("ngroup05", "ngroup10"):
    for clf in ("LR", "RF", "LGBM"):
        a = m[(m.scheme == "std") & (m.clf == clf) & (m.resampler == "none")].set_index("dataset")
        b = m[(m.scheme == sch) & (m.clf == clf) & (m.resampler == "none")].set_index("dataset")
        d = (a.mcc - b.mcc); da = (a.auc - b.auc)
        mu, lo, hi, npos = boot(d.values)
        print(f"{sch} {clf:4s} dMCC={mu:+.3f} [{lo:+.3f},{hi:+.3f}] pos={npos}/9  dAUC={da.mean():+.3f}  "
              f"max={d.idxmax()}:{d.max():+.3f} min={d.idxmin()}:{d.min():+.3f}")
    a = m[(m.scheme == "std") & (m.resampler == "none")].groupby("dataset").mcc.mean()
    b = m[(m.scheme == sch) & (m.resampler == "none")].groupby("dataset").mcc.mean()
    print(f"{sch} all-learner mean dMCC={(a - b).mean():+.3f} per dataset:", (a - b).round(3).to_dict())

print("\n== SMOTE gain over untreated (mean over learners, dataset unit) ==")
for sch in ("std", "ngroup05", "ngroup10"):
    x = m[m.scheme == sch].groupby(["dataset", "resampler"])[["mcc", "gmean", "auc"]].mean().unstack()
    for met in ("mcc", "gmean", "auc"):
        mu, lo, hi, npos = boot((x[met]["smote"] - x[met]["none"]).values)
        print(f"{sch:8s} {met:5s} {mu:+.3f} [{lo:+.3f},{hi:+.3f}] pos={npos}/9")

print("\n== near vs far test rows, standard CV, untreated (mean over datasets) ==")
for clf in ("LR", "RF", "LGBM"):
    s = std[(std.clf == clf) & (std.resampler == "none")].groupby("dataset")[
        ["mcc_near_e10", "mcc_far_e10", "bacc_near_e10", "bacc_far_e10", "mcc_near_e05", "mcc_far_e05"]].mean()
    print(clf, s.mean().round(3).to_dict())

print("\n== mechanism: Spearman of inflation (RF, tau=0.10) with near-dup shares ==")
a = m[(m.scheme == "std") & (m.clf == "RF") & (m.resampler == "none")].set_index("dataset").mcc
b = m[(m.scheme == "ngroup10") & (m.clf == "RF") & (m.resampler == "none")].set_index("dataset").mcc
infl = a - b
print("all-rows share rho=%.2f  defective share rho=%.2f" % (spearmanr(infl, fl.share_e10.loc[infl.index])[0],
                                                             spearmanr(infl, fl.defshare_e10.loc[infl.index])[0]))
fl.join(infl.rename("rf_infl10")).to_csv(HERE / "results" / "nd_by_dataset.csv")
