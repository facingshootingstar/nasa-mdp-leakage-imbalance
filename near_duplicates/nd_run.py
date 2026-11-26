"""Near-duplicate ("soft") leakage on cleaned NASA MDP data (Section 4.1 of the paper, exploratory).

Distance: Euclidean distance in log1p + standardized metric space divided by sqrt(#metrics),
i.e. the root-mean-square difference per metric in standard deviations. Scaler fitted on the training fold.
Cosine: cosine similarity of log1p metric vectors (scale-free).
A test row is a near-duplicate if its nearest training row is within tau (tau = 0.05, 0.10) or cos >= 0.9999.

Schemes
  std      : the shared 5x5 stratified folds of the paper (cleaned data)
  ngroup05 : 5x5 StratifiedGroupKFold, groups = connected components of the tau=0.05 graph on the full cleaned data
  ngroup10 : same with tau=0.10
Models: LR, RF, LGBM; untreated and SMOTE (paper settings).  Output: near_duplicates/results/nd_folds.csv
"""
import sys, pathlib, time, warnings
HERE = pathlib.Path(__file__).resolve().parent          # near_duplicates/
P1 = HERE.parent                                        # repository root
sys.path.insert(0, str(P1)); sys.path.insert(0, str(P1 / "experiments"))
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.sparse.csgraph import connected_components
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors, radius_neighbors_graph
from sklearn.model_selection import StratifiedGroupKFold
from core.data import load, DATASETS
from core.folds import get_folds
from core.models import SEED
from core.metrics import threshold_metrics, rank_metrics
from run_p1_extra import fit_predict

warnings.filterwarnings("ignore")
OUT = HERE / "results" / "nd_folds.csv"
CLFS = ["LR", "RF", "LGBM"]
RS = ["none", "smote"]


def nn_flags(X, tr, te):
    L = np.log1p(X)
    sc = StandardScaler().fit(L[tr])
    d = NearestNeighbors(n_neighbors=1).fit(sc.transform(L[tr])).kneighbors(sc.transform(L[te]))[0][:, 0]
    d = d / np.sqrt(X.shape[1])
    A = L[tr] / np.maximum(np.linalg.norm(L[tr], axis=1, keepdims=True), 1e-12)
    B = L[te] / np.maximum(np.linalg.norm(L[te], axis=1, keepdims=True), 1e-12)
    cmax = np.max(B @ A.T, axis=1)
    return {"e05": d <= 0.05, "e10": d <= 0.10, "c9999": cmax >= 0.9999}, d


def groups(X, tau):
    Z = StandardScaler().fit_transform(np.log1p(X)) / np.sqrt(X.shape[1])
    return connected_components(radius_neighbors_graph(Z, tau, include_self=False), directed=False)[1]


def run(ds, scheme, X, y, tr, te, rep, f):
    flags, d = nn_flags(X, tr, te)
    yte = y[te]
    base = {"dataset": ds, "scheme": scheme, "repeat": rep, "fold": f, "n_test": len(te),
            "pos_test": int(yte.sum()), "nn_dist_median": float(np.median(d))}
    for k, m in flags.items():
        base[f"share_{k}"] = m.mean()
        base[f"defshare_{k}"] = m[yte == 1].mean() if yte.sum() else np.nan
    rows = []
    for clf in CLFS:
        for rs in RS:
            p = fit_predict(clf, rs, X[tr], y[tr], X[te], rep)
            row = {**base, "clf": clf, "resampler": rs, **threshold_metrics(yte, p), **rank_metrics(yte, p)}
            if scheme == "std":
                for k in ("e05", "e10"):
                    for nm, msk in ((f"near_{k}", flags[k]), (f"far_{k}", ~flags[k])):
                        ok = msk.sum() > 0 and len(set(yte[msk])) > 1
                        tm = threshold_metrics(yte[msk], p[msk]) if ok else {}
                        row[f"mcc_{nm}"] = tm.get("mcc", np.nan); row[f"bacc_{nm}"] = tm.get("bacc", np.nan)
            rows.append(row)
    return rows


def main():
    jobs = []
    for ds in DATASETS:
        Xdf, y = load(ds, clean=True); X = Xdf.to_numpy()
        for tr, te, rep, f in get_folds(ds, y, "clean"):
            jobs.append((ds, "std", X, y, tr, te, rep, f))
        for scheme, tau in (("ngroup05", 0.05), ("ngroup10", 0.10)):
            g = groups(X, tau)
            for rep in range(5):
                sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + rep)
                for f, (tr, te) in enumerate(sgk.split(X, y, g)):
                    assert not set(g[tr]) & set(g[te])
                    jobs.append((ds, scheme, X, y, tr, te, rep, f))
    t0 = time.time()
    res = Parallel(n_jobs=-1, verbose=5)(delayed(run)(*j) for j in jobs)
    OUT.parent.mkdir(exist_ok=True)
    pd.DataFrame([r for rr in res for r in rr]).to_csv(OUT, index=False)
    print(f"done {len(jobs)} folds in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
