"""Study 15 (exploratory): refit on all data, or deploy the average of the fold models? 15a real splits; 15b known truth for the multilayer perceptron."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from assurance.copula import CopulaPopulation
from assurance.data import CBIS, DATASETS, get
from assurance.pipeline import factories, fit, holdout, score
from assurance.rules import allowed_misses, missed_distribution, select_threshold
SETS = DATASETS + CBIS; M = 20000


def both(f, X, y, g, seed, XT):
    """Out-of-fold scores (same folds as assurance.pipeline.oof_scores), test scores of the refitted model and of the average of the fold models."""
    cv = (StratifiedKFold if g is None else StratifiedGroupKFold)(5, shuffle=True, random_state=seed); s = np.empty(len(y)); A = []
    for tr, te in cv.split(X, y, g):
        m = fit(f, X[tr], y[tr]); s[te] = score(m, X[te]); A.append(score(m, XT))
    return s, score(fit(f, X, y), XT), np.mean(A, 0)


def real(d, r):
    q = get(d); dev, te = holdout(q.y, q.groups, .25, 1000 + r); g = None if q.groups is None else q.groups[dev]; yt = q.y[te]; rows = []
    for m, f in factories().items():
        s, a, b = both(f, q.X[dev], q.y[dev], g, r, q.X[te]); c = s[q.y[dev] == 1]; t = select_threshold(c, .95); k = allowed_misses(len(c), .95)
        for name, z in (("refitted", a), ("fold average", b)):
            miss = int((z[yt == 1] < t).sum()); n = int(yt.sum())
            rows.append(dict(dataset=d, rep=r, model=m, deployed=name, missed=miss / n, expected=(k + 1) / (len(c) + 1), short=miss > .05 * n + 1e-9, short_exp=float(missed_distribution(len(c), k, n).sf(np.floor(.05 * n + 1e-9))), spec=(z[yt == 0] < t).mean(), auc=roc_auc_score(yt, z)))
    return rows


def truth(d, r, size=300):
    q = get(d); pop = CopulaPopulation(q.X, q.y); big = np.random.default_rng(99); XT = np.vstack([pop.draw(M, 1, big), pop.draw(M, 0, big)])
    X, y = pop.sample(size, np.random.default_rng([r, size, SETS.index(d), 15])); f = factories()["MLP"]; s, a, b = both(f, X, y, None, r, XT); tr, ca = holdout(y, None, .4, r); h = fit(f, X[tr], y[tr]); out = []
    for name, cal, z in (("refitted", s[y == 1], a), ("fold average", s[y == 1], b), ("held-out", score(h, X[ca])[y[ca] == 1], score(h, XT))):
        t = select_threshold(cal, .95); out.append(dict(dataset=d, rep=r, deployed=name, sens=(z[:M] >= t).mean(), spec=(z[M:] < t).mean()))
    return out


if __name__ == "__main__":
    A, B = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (100, 150); O = sys.argv[3] if len(sys.argv) > 3 else "results/assurance"; t0 = time.time()
    f = pd.DataFrame([x for q in Parallel(n_jobs=-1)(delayed(real)(d, r) for d in SETS for r in range(A)) for x in q]); f.to_csv(f"{O}/study15a_deployment.csv.gz", index=False)
    f.groupby(["dataset", "model", "deployed"])[["missed", "expected", "short", "short_exp", "spec", "auc"]].mean().reset_index().to_csv(f"{O}/table_study15a.csv", index=False); print("15a", round(time.time() - t0), "s", flush=True)
    f = pd.DataFrame([x for q in Parallel(n_jobs=-1)(delayed(truth)(d, r) for d in SETS for r in range(B)) for x in q]); f.to_csv(f"{O}/study15b_truth.csv.gz", index=False); f["fail"] = f.sens < .95
    f.groupby(["dataset", "deployed"])[["fail", "sens", "spec"]].mean().reset_index().to_csv(f"{O}/table_study15b.csv", index=False); print("15b", round(time.time() - t0), "s")
