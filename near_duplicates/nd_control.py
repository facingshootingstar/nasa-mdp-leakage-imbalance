"""Control for near-duplicate group CV: same group-size distribution, random membership.

Component labels of the tau graph are permuted across rows, so folds are built by StratifiedGroupKFold with
the same group sizes but without near-duplicate structure. inflation_control = std - permuted-group CV.
If the near-duplicate inflation were an artefact of grouped fold construction, the control would show it too.
Output: near_duplicates/results/nd_control_folds.csv
"""
import sys, pathlib, warnings
HERE = pathlib.Path(__file__).resolve().parent          # near_duplicates/
P1 = HERE.parent                                        # repository root
sys.path.insert(0, str(P1)); sys.path.insert(0, str(P1 / "experiments")); sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedGroupKFold
from core.data import load, DATASETS
from core.models import SEED
from core.metrics import threshold_metrics, rank_metrics
from run_p1_extra import fit_predict
from nd_run import groups

warnings.filterwarnings("ignore")
OUT = HERE / "results" / "nd_control_folds.csv"


def run(ds, scheme, X, y, tr, te, rep, f):
    rows = []
    for clf in ("LR", "RF", "LGBM"):
        p = fit_predict(clf, "none", X[tr], y[tr], X[te], rep)
        rows.append({"dataset": ds, "scheme": scheme, "repeat": rep, "fold": f, "clf": clf, "resampler": "none",
                     **threshold_metrics(y[te], p), **rank_metrics(y[te], p)})
    return rows


def main():
    jobs = []
    for ds in DATASETS:
        Xdf, y = load(ds, clean=True); X = Xdf.to_numpy()
        for scheme, tau in (("pgroup05", 0.05), ("pgroup10", 0.10)):
            g = np.random.default_rng(SEED).permutation(groups(X, tau))
            for rep in range(5):
                sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + rep)
                for f, (tr, te) in enumerate(sgk.split(X, y, g)):
                    jobs.append((ds, scheme, X, y, tr, te, rep, f))
    res = Parallel(n_jobs=-1)(delayed(run)(*j) for j in jobs)
    pd.DataFrame([r for rr in res for r in rr]).to_csv(OUT, index=False)
    print("done", len(jobs))


if __name__ == "__main__":
    main()
