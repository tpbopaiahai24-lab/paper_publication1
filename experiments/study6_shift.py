"""Study 6: a change in patients, known truth. (a) margin rule. (b) fixed model, threshold reset on local cancers."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from assurance.copula import CopulaPopulation
from assurance.data import DATASETS, get
from assurance.pipeline import calibration_scores, factories
from assurance.rules import select_threshold, shift_distance
M, SHIFTS, MARGINS, LOCAL = 20000, (0., .05, .10, .20), (0., .01, .02, .03, .04), (60, 100, 150, 300)


def one(dname, size, r):
    d = get(dname); pop = CopulaPopulation(d.X, d.y); big = np.random.default_rng(99)
    P, N = pop.draw(M, 1, big), pop.draw(M, 0, big); gap = P.mean(0) - N.mean(0)
    rng = np.random.default_rng([r, size, DATASETS.index(dname), 6]); X, y = pop.sample(size, rng)
    L = pop.draw(max(LOCAL), 1, rng)
    XT = np.vstack([P - s * gap for s in SHIFTS] + [N] + [L - s * gap for s in SHIFTS]); rows = []
    for m in ("LR", "RF"):
        cp, st = calibration_scores(factories(rf_trees=100)[m], X, y, None, XT, r)["cross-fitted"]
        pos = st[:len(SHIFTS) * M].reshape(len(SHIFTS), M); neg = st[len(SHIFTS) * M:(len(SHIFTS) + 1) * M]
        loc = st[(len(SHIFTS) + 1) * M:].reshape(len(SHIFTS), max(LOCAL))
        for q, s in enumerate(SHIFTS):
            D = shift_distance(pos[0], pos[q])
            for kind, vals in (("margin", MARGINS), ("local", LOCAL)):
                for v in vals:
                    t = select_threshold(cp, .95, margin=v) if kind == "margin" else select_threshold(loc[q, :v], .95)
                    rows.append(dict(dataset=dname, size=size, rep=r, model=m, shift=s, D=D, strategy=kind, value=v,
                                     sens=(pos[q] >= t).mean(), spec=(neg < t).mean(), feasible=np.isfinite(t)))
    return rows


if __name__ == "__main__":
    R = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    out = sys.argv[2] if len(sys.argv) > 2 else "results/assurance"; t = time.time()
    res = pd.DataFrame([x for q in Parallel(n_jobs=-1)(delayed(one)(d, n, r) for d in DATASETS for n in (300, 600) for r in range(R)) for x in q])
    res.to_csv(f"{out}/study6_shift.csv.gz", index=False); res["fail"] = res.sens < .95
    g = res.groupby(["dataset", "size", "model", "shift", "strategy", "value"])[["fail", "sens", "spec", "D", "feasible"]].mean().reset_index()
    g.to_csv(f"{out}/table_study6.csv", index=False); print("study6", round(time.time() - t), "s")
