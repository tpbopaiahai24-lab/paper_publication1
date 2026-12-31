"""Study 1: 200 development/test splits per dataset; six models, three calibration designs, three rules."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from assurance.data import CBIS, DATASETS, get
from assurance.pipeline import calibration_scores, default_threshold, factories, holdout
from assurance.rules import RULES, allowed_misses, select_threshold
TARGETS = (0.90, 0.95, 0.98)


def record(base, src, rule, s, k, n, thr, st, yt):
    f = st >= thr
    return dict(base, source=src, rule=rule, target=s, n_cal_pos=n, k=-1 if k is None else k, feasible=k is not None,
                missed=int((~f & (yt == 1)).sum()), n_pos=int((yt == 1).sum()),
                false_alarms=int((f & (yt == 0)).sum()), n_neg=int((yt == 0).sum()))


def one(dname, r, models):
    d = get(dname); fs = factories(); rows = []
    dev, te = holdout(d.y, d.groups, 0.25, 1000 + r)
    g = None if d.groups is None else d.groups[dev]
    for m in models:
        cal = calibration_scores(fs[m], d.X[dev], d.y[dev], g, d.X[te], r)
        base = dict(dataset=dname, rep=r, model=m, auc=roc_auc_score(d.y[te], cal["cross-fitted"][1]))
        rows.append(record(base, "none", "default", np.nan, 0, 0, default_threshold(m), cal["cross-fitted"][1], d.y[te]))
        for src, (cp, st) in cal.items():
            for s in TARGETS:
                for rule in RULES:
                    rows.append(record(base, src, rule, s, allowed_misses(len(cp), s, rule), len(cp),
                                       select_threshold(cp, s, rule), st, d.y[te]))
    return rows


if __name__ == "__main__":
    R = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    out = sys.argv[2] if len(sys.argv) > 2 else "results/assurance"
    sets, name = (CBIS, "study9a_cbis") if "cbis" in sys.argv[3:] else (DATASETS, "study1_real")      # Study 9a: add "cbis"
    t = time.time(); os.makedirs(out, exist_ok=True)
    res = Parallel(n_jobs=-1)(delayed(one)(d, r, list(factories())) for d in sets for r in range(R))
    pd.DataFrame([x for q in res for x in q]).to_csv(f"{out}/{name}.csv.gz", index=False)
    print("study1", round(time.time() - t), "s")
