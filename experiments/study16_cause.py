"""Study 16: why the refitted network missed too many cancers (training length), and three ways to deploy a cross-fitted classifier."""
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
SETS = DATASETS + CBIS; F = factories(); M = 20000


def fixed(epochs):
    """The same network trained for a fixed number of passes over the data."""
    m = F["MLP"](); m[-1].set_params(max_iter=int(epochs), n_iter_no_change=10 ** 6); return m


def folds(f, X, y, g, seed, XT):
    """Out-of-fold scores (same folds as assurance.pipeline.oof_scores), scores of the five fold models for new patients, and their training lengths."""
    cv = (StratifiedKFold if g is None else StratifiedGroupKFold)(5, shuffle=True, random_state=seed); s = np.empty(len(y)); A = []; it = []
    for tr, te in cv.split(X, y, g):
        m = fit(f, X[tr], y[tr]); s[te] = score(m, X[te]); A.append(score(m, XT)); it.append(getattr(m[-1], "n_iter_", np.nan))
    return s, np.array(A), it


def versions(name, X, y, g, seed, XT):
    s, A, it = folds(F[name], X, y, g, seed, XT); full = fit(F[name], X, y); v = {"refitted": score(full, XT), "fold average": A.mean(0), "any fold": A.max(0)}; L = {}
    if name == "MLP":
        E = round(np.mean(it)); v["matched"] = score(fit(lambda: fixed(E), X, y), XT); L = dict(passes_folds=float(np.mean(it)), passes_refit=full[-1].n_iter_)
    return s[y == 1], v, L


def real(d, r, name):
    q = get(d); dev, te = holdout(q.y, q.groups, .25, 1000 + r); g = None if q.groups is None else q.groups[dev]; yt = q.y[te]; n = int(yt.sum())
    c, v, L = versions(name, q.X[dev], q.y[dev], g, r, q.X[te]); t = select_threshold(c, .95); k = allowed_misses(len(c), .95)
    return [dict(dataset=d, rep=r, model=name, deployed=a, missed=(z[yt == 1] < t).mean(), expected=(k + 1) / (len(c) + 1), short=(z[yt == 1] < t).sum() > .05 * n + 1e-9,
                 short_exp=float(missed_distribution(len(c), k, n).sf(np.floor(.05 * n + 1e-9))), spec=(z[yt == 0] < t).mean(), auc=roc_auc_score(yt, z), **L) for a, z in v.items()]


def truth(r, P=347, N=407):
    q = get("cbis-mass"); pop = CopulaPopulation(q.X, q.y); big = np.random.default_rng(99); XT = np.vstack([pop.draw(M, 1, big), pop.draw(M, 0, big)]); R = np.random.default_rng([r, 16])
    X = np.vstack([pop.draw(P, 1, R), pop.draw(N, 0, R)]); y = np.r_[np.ones(P, int), np.zeros(N, int)]; i = R.permutation(len(y)); X, y = X[i], y[i]
    c, v, L = versions("MLP", X, y, None, r, XT); t = select_threshold(c, .95)
    return [dict(rep=r, deployed=a, sens=(z[:M] >= t).mean(), spec=(z[M:] < t).mean(), **L) for a, z in v.items()]


def diagnose(d, r):
    """Splits 1 to 40 (r = 0 to 39): what differs between the refitted network and the fold networks."""
    q = get(d); dev, te = holdout(q.y, q.groups, .25, 1000 + r); X, y, g = q.X[dev], q.y[dev], q.groups[dev]; p = q.y[te] == 1; XT = q.X[te][p]
    s, A, it = folds(F["MLP"], X, y, g, r, XT); t = select_threshold(s[y == 1], .95); full = fit(F["MLP"], X, y); E = []
    for z in range(1, 6): m = F["MLP"](); m[-1].set_params(random_state=z); E.append(score(fit(lambda: m, X, y), XT))
    i = np.random.default_rng(r).permutation(len(y))[:int(.8 * len(y))]
    return dict(dataset=d, rep=r, refitted=(score(full, XT) < t).mean(), fold_average=(A.mean(0) < t).mean(), single_fold=(A < t).mean(), five_seeds=(np.mean(E, 0) < t).mean(), refitted_on_80_percent=(score(fit(F["MLP"], X[i], y[i]), XT) < t).mean(),
                expected=(allowed_misses(int(y.sum()), .95) + 1) / (y.sum() + 1), passes_folds=np.mean(it), passes_refit=full[-1].n_iter_)


if __name__ == "__main__":
    a, b, B, O = (int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]) if len(sys.argv) > 4 else (100, 200, 150, "results/assurance"); t0 = time.time(); run = lambda j: Parallel(n_jobs=-1)(j); say = lambda s: print(s, round(time.time() - t0), "s", flush=True)
    f = pd.DataFrame([x for q in run(delayed(real)(d, r, "MLP") for d in CBIS for r in range(a, b)) for x in q]); f.to_csv(f"{O}/study16a.csv.gz", index=False); f.groupby(["dataset", "deployed"]).mean(numeric_only=True).drop(columns="rep").reset_index().to_csv(f"{O}/table_study16a.csv", index=False); say("16a")
    f = pd.DataFrame([x for q in run(delayed(truth)(r) for r in range(B)) for x in q]); f["fail"] = f.sens < .95; f.to_csv(f"{O}/study16b.csv.gz", index=False); f.groupby("deployed").mean(numeric_only=True).drop(columns="rep").reset_index().to_csv(f"{O}/table_study16b.csv", index=False); say("16b")
    f = pd.DataFrame([x for q in run(delayed(real)(d, r, m) for d in SETS for m in F for r in range(a, b) if not (m == "MLP" and d in CBIS)) for x in q]); g = pd.read_csv(f"{O}/study16a.csv.gz"); f = pd.concat([f, g]); f = f[f.deployed != "matched"]; f.to_csv(f"{O}/study16c.csv.gz", index=False); f.groupby(["dataset", "model", "deployed"]).mean(numeric_only=True).drop(columns="rep").reset_index().to_csv(f"{O}/table_study16c.csv", index=False); say("16c")
    pd.DataFrame(run(delayed(diagnose)(d, r) for d in CBIS for r in range(min(40, b - a)))).to_csv(f"{O}/study16_diagnosis.csv", index=False); say("diagnosis")
