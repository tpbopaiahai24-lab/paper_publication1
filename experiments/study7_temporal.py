"""Study 7: original Wisconsin data, group 1 (January 1989) for development, later groups for testing."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from assurance.data import get
from assurance.pipeline import calibration_scores, factories
from assurance.rules import RULES, allowed_misses, select_threshold, shift_distance
SIZES = [367, 70, 31, 17, 48, 49, 31, 86]


def one(m, seed):
    d = get("original"); assert sum(SIZES) == len(d.y) and d.y[:367].sum() == 167      # 200B 167M in the .names file
    dev = np.arange(367); later = np.arange(367, len(d.y)); later = later[~np.isin(d.groups[later], d.groups[dev])]
    y = d.y[later]; cal = calibration_scores(factories()[m], d.X[dev], d.y[dev], d.groups[dev], d.X[later], seed); rows = []
    for src in ("resubstitution", "cross-fitted"):
        cp, st = cal[src]
        for rule, mg in [(q, 0.) for q in RULES] + [("assured", .02)]:
            t = select_threshold(cp, .95, rule, margin=mg)
            rows.append(dict(model=m, seed=seed, source=src, rule=rule, margin=mg, n_cal=len(cp), k=allowed_misses(len(cp), .95, rule, margin=mg),
                             n_test_pos=int(y.sum()), n_test_neg=int((y == 0).sum()), missed=int((st[y == 1] < t).sum()),
                             sens=(st[y == 1] >= t).mean(), spec=(st[y == 0] < t).mean(), D=shift_distance(cp, st[y == 1])))
    return rows


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "results/assurance"; t = time.time()
    res = pd.DataFrame([x for q in Parallel(n_jobs=-1)(delayed(one)(m, s) for m in factories() for s in range(50)) for x in q])
    res.to_csv(f"{out}/study7_temporal.csv.gz", index=False)
    res.groupby(["source", "rule", "margin", "model"])[["n_cal", "k", "n_test_pos", "n_test_neg", "missed", "sens", "spec", "D"]].mean().reset_index().to_csv(f"{out}/table_study7.csv", index=False)
    print("study7", round(time.time() - t), "s")
