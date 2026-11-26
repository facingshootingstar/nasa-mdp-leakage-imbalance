"""Explore nearest-neighbour distances between test and training rows on cleaned data (standard folds)."""
import sys, pathlib
P1 = pathlib.Path(__file__).resolve().parents[1]  # repository root
sys.path.insert(0, str(P1))
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from core.data import load, DATASETS
from core.folds import get_folds

for ds in DATASETS + ["pc2", "mc2"]:
    X, y = load(ds, clean=True); X = np.log1p(X.to_numpy())
    tr, te, _, _ = get_folds(ds, y, "clean")[0] if ds in DATASETS else (None, None, 0, 0)
    if tr is None:
        from sklearn.model_selection import StratifiedKFold
        tr, te = next(StratifiedKFold(5, shuffle=True, random_state=0).split(X, y))
    sc = StandardScaler().fit(X[tr]); Ztr, Zte = sc.transform(X[tr]), sc.transform(X[te])
    d = NearestNeighbors(n_neighbors=1).fit(Ztr).kneighbors(Zte)[0][:, 0] / np.sqrt(X.shape[1])
    # cosine on log1p (non-negative) features
    A = X[tr] / np.maximum(np.linalg.norm(X[tr], axis=1, keepdims=True), 1e-12)
    B = X[te] / np.maximum(np.linalg.norm(X[te], axis=1, keepdims=True), 1e-12)
    cmax = np.max(B @ A.T, axis=1)
    q = np.quantile(d, [0.01, 0.05, 0.1, 0.25, 0.5])
    print(f"{ds:4s} n={len(y):5d} p={X.shape[1]} rms-dist q01..q50={np.round(q,3)} "
          f"share<=.05:{(d<=.05).mean():.3f} <=.10:{(d<=.10).mean():.3f} <=.20:{(d<=.20).mean():.3f} | "
          f"cos>=.999:{(cmax>=.999).mean():.3f} >=.9999:{(cmax>=.9999).mean():.3f}")
