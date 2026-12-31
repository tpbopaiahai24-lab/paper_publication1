"""Study 11: threshold from one cross-fitting or from the mean score of 10 repeats (known truth)."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from assurance.copula import CopulaPopulation
from assurance.data import DATASETS, get
from assurance.pipeline import factories, fit, oof_scores, score
from assurance.rules import select_threshold
M = 20000


def one(dname, size, r):
    d = get(dname); pop = CopulaPopulation(d.X, d.y); big = np.random.default_rng(99); XT = np.vstack([pop.draw(M, 1, big), pop.draw(M, 0, big)])
    X, y = pop.sample(size, np.random.default_rng([r, size, DATASETS.index(dname), 11])); rows = []
    for m in ("LR", "SVM-RBF"):
        f = factories()[m]; st = score(fit(f, X, y), XT); S = np.array([oof_scores(f, X, y, None, 5, 1000 * r + j) for j in range(20)])
        P, N = np.sort(st[:M]), np.sort(st[M:]); se = lambda t: 1 - np.searchsorted(P, t) / M; sp = lambda t: np.searchsorted(N, t) / M
        for rule in ("empirical", "assured"):
            a = [select_threshold(s[y == 1], .95, rule) for s in S[:10]]; b = [select_threshold(S[q].mean(0)[y == 1], .95, rule) for q in (slice(0, 10), slice(10, 20))]
            rows.append(dict(dataset=dname, size=size, rep=r, model=m, rule=rule, sens1=se(a[0]), spec1=sp(a[0]), sens10=se(b[0]), spec10=sp(b[0]),
                             spread1=np.mean(np.abs(np.diff([sp(t) for t in a]))), spread10=abs(sp(b[0]) - sp(b[1]))))
    return rows


if __name__ == "__main__":
    R = int(sys.argv[1]) if len(sys.argv) > 1 else 300; out = sys.argv[2] if len(sys.argv) > 2 else "results/assurance"; t = time.time()
    f = pd.DataFrame([x for q in Parallel(n_jobs=-1)(delayed(one)(d, n, r) for d in DATASETS for n in (150, 300) for r in range(R)) for x in q])
    f.to_csv(f"{out}/study11_repeated.csv.gz", index=False); f["fail1"], f["fail10"] = f.sens1 < .95, f.sens10 < .95
    f.groupby(["dataset", "size", "model", "rule"])[["fail1", "fail10", "sens1", "sens10", "spec1", "spec10", "spread1", "spread10"]].mean().reset_index().to_csv(f"{out}/table_study11.csv", index=False); print("study11", round(time.time() - t), "s")
