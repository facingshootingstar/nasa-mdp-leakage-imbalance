"""Size of near-duplicate groups (connected components of the tau-radius graph) on cleaned data."""
import sys, pathlib
P1 = pathlib.Path(__file__).resolve().parents[1]  # repository root
sys.path.insert(0, str(P1))
import numpy as np
from scipy.sparse.csgraph import connected_components
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import radius_neighbors_graph
from core.data import load, DATASETS

for ds in DATASETS:
    X, y = load(ds, clean=True)
    Z = StandardScaler().fit_transform(np.log1p(X.to_numpy())) / np.sqrt(X.shape[1])
    for tau in (0.05, 0.10):
        G = radius_neighbors_graph(Z, tau, mode="connectivity", include_self=False)
        k, lab = connected_components(G, directed=False)
        sizes = np.bincount(lab)
        print(f"{ds:4s} tau={tau:.2f} groups={k:5d} largest={sizes.max():5d} ({sizes.max()/len(y):.3f}) "
              f"rows in multi-row groups={(sizes[lab] > 1).mean():.3f} def={y.sum()}")
