"""Study 2: known-truth simulation. Population sensitivity/specificity from 20,000 + 20,000 fresh patients."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from assurance.copula import CopulaPopulation
from assurance.data import DATASETS, get
from assurance.pipeline import calibration_scores, factories
from assurance.rules import RULES, allowed_misses, select_threshold
SIZES, MODELS, TARGETS, M = (30, 60, 150, 300, 600, 1200), ("LR", "SVM-RBF", "RF"), (0.90, 0.95, 0.98), 20000


def one(dname, size, r):
    d = get(dname); pop = CopulaPopulation(d.X, d.y); fs = factories(rf_trees=100)
    big = np.random.default_rng(99)
    XT = np.vstack([pop.draw(M, 1, big), pop.draw(M, 0, big)])
    X, y = pop.sample(size, np.random.default_rng([r, size, DATASETS.index(dname)]))
    rows = []
    for m in MODELS:
        cal = calibration_scores(fs[m], X, y, None, XT, r)
        auc = roc_auc_score(np.r_[np.ones(M), np.zeros(M)], cal["cross-fitted"][1])
        for src, (cp, st) in cal.items():
            for s in TARGETS:
                for rule in RULES:
                    k = allowed_misses(len(cp), s, rule); t = select_threshold(cp, s, rule)
                    rows.append(dict(dataset=dname, size=size, rep=r, model=m, source=src, rule=rule, target=s,
                                     n_cal_pos=len(cp), k=-1 if k is None else k, feasible=k is not None, auc=auc,
                                     sens=(st[:M] >= t).mean(), spec=(st[M:] < t).mean()))
    return rows


if __name__ == "__main__":
    R = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    out = sys.argv[2] if len(sys.argv) > 2 else "results/assurance"
    t = time.time(); os.makedirs(out, exist_ok=True)
    res = Parallel(n_jobs=-1)(delayed(one)(d, n, r) for d in DATASETS for n in SIZES for r in range(R))
    pd.DataFrame([x for q in res for x in q]).to_csv(f"{out}/study2_simulation.csv.gz", index=False)
    print("study2", round(time.time() - t), "s")
