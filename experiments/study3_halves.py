"""Study 3: does the 'best model' replicate in a disjoint half? Also saves full-data out-of-fold scores."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from assurance.data import DATASETS, get
from assurance.pipeline import default_threshold, factories, holdout, oof_scores


def summarise(p, y, thr):
    s = np.sort(p[y == 1]); k = int(np.floor(0.05 * len(s) + 1e-9))
    return dict(acc=((p >= thr) == y).mean(), auc=roc_auc_score(y, p), spec95=(p[y == 0] < s[k]).mean())


def one(dname, r):
    d = get(dname); rows = []
    for h, idx in enumerate(holdout(d.y, d.groups, 0.5, 5000 + r)):
        g = None if d.groups is None else d.groups[idx]
        for m, f in factories().items():
            rows.append(dict(dataset=dname, rep=r, half=h, model=m, **summarise(
                oof_scores(f, d.X[idx], d.y[idx], g, 5, r), d.y[idx], default_threshold(m))))
    return rows


def full(dname, r):
    d = get(dname)
    return dname, r, {m: oof_scores(f, d.X, d.y, d.groups, 5, 9000 + r) for m, f in factories().items()}


if __name__ == "__main__":
    R = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    out = sys.argv[2] if len(sys.argv) > 2 else "results/assurance"
    t = time.time(); os.makedirs(out, exist_ok=True)
    res = Parallel(n_jobs=-1)(delayed(one)(d, r) for d in DATASETS for r in range(R))
    pd.DataFrame([x for q in res for x in q]).to_csv(f"{out}/study3_halves.csv.gz", index=False)
    q = Parallel(n_jobs=-1)(delayed(full)(d, r) for d in DATASETS for r in range(10))
    np.savez_compressed(f"{out}/study3_oof.npz", **{f"{d}|{r}|{m}": p for d, r, v in q for m, p in v.items()})
    print("study3", round(time.time() - t), "s")
