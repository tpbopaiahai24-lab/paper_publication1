"""Exploratory checks added after the protocol (see Deviations).
(a) tuning: hyperparameters tuned inside every fit. (b) shift: future cancers look more benign than development cancers."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from assurance.copula import CopulaPopulation
from assurance.data import DATASETS, get
from assurance.pipeline import calibration_scores, factories
from assurance.rules import select_threshold
M = 20000
TUNED = {"LR": lambda: GridSearchCV(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)), {"logisticregression__C": [.01, .1, 1, 10]}, scoring="roc_auc", cv=3),
         "SVM-RBF": lambda: GridSearchCV(make_pipeline(StandardScaler(), SVC()), {"svc__C": [1, 10], "svc__gamma": ["scale", .01]}, scoring="roc_auc", cv=3)}


def one(kind, dname, size, r):
    d = get(dname); pop = CopulaPopulation(d.X, d.y); big = np.random.default_rng(99)
    P, N = pop.draw(M, 1, big), pop.draw(M, 0, big)
    X, y = pop.sample(size, np.random.default_rng([r, size, DATASETS.index(dname)])); rows = []
    if kind == "tuning":
        for m, f in TUNED.items():
            cal = calibration_scores(f, X, y, None, np.vstack([P, N]), r)
            for src in ("split", "cross-fitted"):
                cp, st = cal[src]
                for rule in ("empirical", "assured"):
                    t = select_threshold(cp, .95, rule); rows.append(dict(kind=kind, dataset=dname, size=size, rep=r, model=m, source=src, rule=rule, shift=0., sens=(st[:M] >= t).mean(), spec=(st[M:] < t).mean()))
    else:
        gap = P.mean(0) - N.mean(0); shifts = (0., .05, .10, .20)
        XT = np.vstack([P - s * gap for s in shifts] + [N])
        cp, st = calibration_scores(factories()["LR"], X, y, None, XT, r)["cross-fitted"]
        for rule in ("empirical", "assured"):
            t = select_threshold(cp, .95, rule)
            for q, s in enumerate(shifts):
                rows.append(dict(kind=kind, dataset=dname, size=size, rep=r, model="LR", source="cross-fitted", rule=rule, shift=s, sens=(st[q * M:(q + 1) * M] >= t).mean(), spec=(st[-M:] < t).mean()))
    return rows


if __name__ == "__main__":
    R = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    out = sys.argv[2] if len(sys.argv) > 2 else "results/assurance"; t = time.time()
    jobs = [("tuning", d, 150, r) for d in DATASETS for r in range(R)] + [("shift", d, n, r) for d in DATASETS for n in (150, 600) for r in range(R)]
    res = pd.DataFrame([x for q in Parallel(n_jobs=-1)(delayed(one)(*j) for j in jobs) for x in q])
    res.to_csv(f"{out}/study5_robustness.csv.gz", index=False)
    res["fail"] = res.sens < .95
    res.groupby(["kind", "dataset", "size", "model", "source", "rule", "shift"])[["fail", "sens", "spec"]].mean().reset_index().to_csv(f"{out}/table_study5.csv", index=False)
    print("study5", round(time.time() - t), "s")
