"""Study 1 for the repository's Keras DNN (fewer splits because each split needs 21 network fits)."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"; os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from assurance.data import DATASETS, get
from assurance.dnn import dnn_factory
from assurance.pipeline import calibration_scores, holdout
from assurance.rules import RULES, allowed_misses, select_threshold
from experiments.study1_real import TARGETS, record


def one(dname, r):
    d = get(dname); dev, te = holdout(d.y, d.groups, 0.25, 1000 + r)
    g = None if d.groups is None else d.groups[dev]
    cal = calibration_scores(dnn_factory, d.X[dev], d.y[dev], g, d.X[te], r)
    base = dict(dataset=dname, rep=r, model="DNN", auc=roc_auc_score(d.y[te], cal["cross-fitted"][1]))
    rows = [record(base, "none", "default", np.nan, 0, 0, 0.5, cal["cross-fitted"][1], d.y[te])]
    for src, (cp, st) in cal.items():
        for s in TARGETS:
            for rule in RULES:
                rows.append(record(base, src, rule, s, allowed_misses(len(cp), s, rule), len(cp),
                                   select_threshold(cp, s, rule), st, d.y[te]))
    return rows


if __name__ == "__main__":
    R = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    out = sys.argv[2] if len(sys.argv) > 2 else "results/assurance"
    t = time.time()
    res = Parallel(n_jobs=-1, verbose=5)(delayed(one)(d, r) for r in range(R) for d in DATASETS)
    pd.DataFrame([x for q in res for x in q]).to_csv(f"{out}/study1_dnn.csv.gz", index=False)
    print("study1 dnn", round(time.time() - t), "s")
