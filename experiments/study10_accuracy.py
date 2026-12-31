"""Study 10: can tuned, averaged or stacked models raise accuracy? Nested evaluation; five datasets; every model reported."""
import os, sys, time, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from assurance.data import CBIS, DATASETS, get
from assurance.rules import select_threshold
SETS = DATASETS + CBIS
imp = lambda: SimpleImputer(strategy="median", keep_empty_features=True)
BASE = {"LR tuned": (make_pipeline(imp(), StandardScaler(), LogisticRegression(max_iter=3000)), {"logisticregression__C": [.01, .03, .1, .3, 1, 3, 10]}),
        "SVM tuned": (make_pipeline(imp(), StandardScaler(), SVC()), {"svc__C": [.3, 1, 10], "svc__gamma": ["scale", .01, .003]}),
        "RF tuned": (make_pipeline(imp(), RandomForestClassifier(200, random_state=0)), {"randomforestclassifier__min_samples_leaf": [1, 4], "randomforestclassifier__max_features": ["sqrt", .5]}),
        "GB tuned": (make_pipeline(imp(), GradientBoostingClassifier(random_state=0, subsample=.7)), {"gradientboostingclassifier__max_depth": [1, 3], "gradientboostingclassifier__learning_rate": [.03, .1]})}
REF = make_pipeline(imp(), StandardScaler(), LogisticRegression(max_iter=3000))


def folds(k, y, g, seed): return list((StratifiedKFold if g is None else StratifiedGroupKFold)(k, shuffle=True, random_state=seed).split(y, y, g))
def raw(m, X): return m.predict_proba(X)[:, 1] if hasattr(m, "predict_proba") else m.decision_function(X)


def platt(s, y):
    """Turns any score into a probability with one logistic curve fitted on out-of-fold scores."""
    c = LogisticRegression(C=1e6, max_iter=1000).fit(s[:, None], y); return lambda z: c.predict_proba(z[:, None])[:, 1]


def one(dname, rep, k):
    warnings.simplefilter("ignore"); d = get(dname); tr, te = folds(5, d.y, d.groups, 500 + rep)[k]
    X, y, g = d.X[tr], d.y[tr], None if d.groups is None else d.groups[tr]; Xt, yt = d.X[te], d.y[te]; inner = folds(5, y, g, rep); oof, test = {}, {}
    for name, (p, grid) in {"LR fixed": (REF, None), **BASE}.items():
        best = clone(p) if grid is None else GridSearchCV(p, grid, scoring="roc_auc", cv=folds(3, y, g, 77 + rep)).fit(X, y).best_estimator_
        s = np.empty(len(y))
        for a, b in inner: s[b] = raw(clone(best).fit(X[a], y[a]), X[b])
        z = raw(best.fit(X, y), Xt)
        if name == "SVM tuned": c = platt(s, y); s, z = c(s), c(z)
        oof[name], test[name] = s, z
    B = list(BASE); S, Z = np.column_stack([oof[b] for b in B]), np.column_stack([test[b] for b in B])
    oof["Average of four"], test["Average of four"] = S.mean(1), Z.mean(1)
    lg = lambda v: np.log(np.clip(v, 1e-4, 1 - 1e-4) / (1 - np.clip(v, 1e-4, 1 - 1e-4))); meta = LogisticRegression(C=.1, max_iter=2000); s = np.empty(len(y))
    for a, b in inner: s[b] = clone(meta).fit(lg(S[a]), y[a]).predict_proba(lg(S[b]))[:, 1]
    oof["Stacked"], test["Stacked"] = s, clone(meta).fit(lg(S), y).predict_proba(lg(Z))[:, 1]
    out = []
    for m in oof:
        t = select_threshold(oof[m][y == 1], .95); z = test[m]
        out.append(dict(dataset=dname, rep=rep, fold=k, model=m, acc=((z >= .5) == yt).mean(), auc=roc_auc_score(yt, z), brier=brier_score_loss(yt, np.clip(z, 0, 1)),
                        sens=(z[yt == 1] >= t).mean(), spec=(z[yt == 0] < t).mean(), n_train=len(tr), n_test=len(te)))
    return out


if __name__ == "__main__":
    R = int(sys.argv[1]) if len(sys.argv) > 1 else 10; out = sys.argv[2] if len(sys.argv) > 2 else "results/assurance"; t = time.time()
    f = pd.DataFrame([x for q in Parallel(n_jobs=-1)(delayed(one)(d, r, k) for d in SETS for r in range(R) for k in range(5)) for x in q])
    f.to_csv(f"{out}/study10_accuracy.csv.gz", index=False); rows = []
    for d, g in f.groupby("dataset", sort=False):
        ref = g[g.model == "LR fixed"].set_index(["rep", "fold"])
        for m, h in g.groupby("model", sort=False):
            h = h.set_index(["rep", "fold"]).loc[ref.index]; row = dict(dataset=d, model=m, **{c: h[c].mean() for c in ("acc", "auc", "brier", "sens", "spec")})
            for c in ("acc", "auc", "spec"):
                x = (h[c] - ref[c]).to_numpy(); n = len(x); se = np.sqrt((1 / n + ref.n_test.mean() / ref.n_train.mean()) * x.var(ddof=1)); q = stats.t.ppf(.975, n - 1)
                row.update({f"d_{c}": x.mean(), f"d_{c}_lo": x.mean() - q * se, f"d_{c}_hi": x.mean() + q * se, f"p_{c}": 1. if se == 0 else 2 * stats.t.sf(abs(x.mean()) / se, n - 1)})
            rows.append(row)
    T = pd.DataFrame(rows)
    for c in ("acc", "auc", "spec"):
        T[f"holm_{c}"] = 1.
        for d in T.dataset.unique():
            i = T.index[(T.dataset == d) & (T.model != "LR fixed")]; p = T.loc[i, f"p_{c}"].sort_values(); T.loc[p.index, f"holm_{c}"] = np.minimum(1, np.maximum.accumulate(p.to_numpy() * np.arange(len(p), 0, -1)))
    T.to_csv(f"{out}/table_study10.csv", index=False); print("study10", round(time.time() - t), "s")
