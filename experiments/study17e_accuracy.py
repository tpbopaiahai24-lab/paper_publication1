"""Study 17e (exploratory): Study 10 repeated on the ultrasound data (BUS-BRA), with two fixed models that use only part of the predictors."""
import os, sys, time, types, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.base import clone
from assurance.rules import select_threshold
from experiments import study10_accuracy as S
from experiments.study17_busbra import Q, Reduce, load, patients


def with_components(p): return make_pipeline(p.steps[0][1], StandardScaler(), Reduce(random_state=0), *[s for n, s in p.steps[1:] if n != "standardscaler"])


class Take(StandardScaler):
    """Keeps the 14 measurements (first) or the 64 components (last)."""
    def __init__(self, part="plain"): super().__init__(); self.part = part
    def cut(self, X): return X[:, :Q] if self.part == "plain" else X[:, Q:]
    def fit(self, X, y=None, sample_weight=None): return super().fit(self.cut(X))
    def transform(self, X, copy=None): return super().transform(self.cut(X))
    def fit_transform(self, X, y=None): return self.fit(X).transform(X)


def one(P, L, rep, k):
    warnings.simplefilter("ignore"); S.get = lambda _: types.SimpleNamespace(X=P, y=L, groups=None); S.REF = with_components(REF); S.BASE = {n: (with_components(p), g) for n, (p, g) in BASE.items()}; out = S.one("busbra", rep, k)
    tr, te = S.folds(5, L, None, 500 + rep)[k]; inner = S.folds(5, L[tr], None, rep)
    for part, name in (("plain", "LR, measurements only"), ("deep", "LR, image network only")):
        m = make_pipeline(StandardScaler(), Reduce(random_state=0), Take(part), LogisticRegression(max_iter=3000)); s = np.empty(len(tr))
        for a, b in inner: s[b] = S.raw(clone(m).fit(P[tr][a], L[tr][a]), P[tr][b])
        z = S.raw(m.fit(P[tr], L[tr]), P[te]); y = L[te]; t = select_threshold(s[L[tr] == 1], .95)
        out.append(dict(dataset="busbra", rep=rep, fold=k, model=name, acc=((z >= .5) == y).mean(), auc=roc_auc_score(y, z), brier=brier_score_loss(y, z), sens=(z[y == 1] >= t).mean(), spec=(z[y == 0] < t).mean(), n_train=len(tr), n_test=len(te)))
    return out


BASE, REF = dict(S.BASE), S.REF
if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/busbra_features.npz"; R = int(sys.argv[2]) if len(sys.argv) > 2 else 10; O = sys.argv[3] if len(sys.argv) > 3 else "results/assurance"; t0 = time.time(); P, L, _ = patients(*load(path))
    f = pd.DataFrame([x for q in Parallel(n_jobs=-1)(delayed(one)(P, L, r, k) for r in range(R) for k in range(5)) for x in q]); f.to_csv(f"{O}/study17e_accuracy.csv.gz", index=False); ref = f[f.model == "LR fixed"].set_index(["rep", "fold"]); rows = []
    for m, h in f.groupby("model", sort=False):
        h = h.set_index(["rep", "fold"]).loc[ref.index]; row = dict(model=m, **{c: h[c].mean() for c in ("acc", "auc", "brier", "sens", "spec")})
        for c in ("acc", "auc", "spec"):
            x = (h[c] - ref[c]).to_numpy(); n = len(x); se = np.sqrt((1 / n + ref.n_test.mean() / ref.n_train.mean()) * x.var(ddof=1)); q = stats.t.ppf(.975, n - 1)
            row.update({f"d_{c}": x.mean(), f"d_{c}_lo": x.mean() - q * se, f"d_{c}_hi": x.mean() + q * se, f"p_{c}": 1. if se == 0 else 2 * stats.t.sf(abs(x.mean()) / se, n - 1)})
        rows.append(row)
    T = pd.DataFrame(rows)
    for c in ("acc", "auc", "spec"):
        i = T.index[T.model != "LR fixed"]; p = T.loc[i, f"p_{c}"].sort_values(); T[f"holm_{c}"] = 1.; T.loc[p.index, f"holm_{c}"] = np.minimum(1, np.maximum.accumulate(p.to_numpy() * np.arange(len(p), 0, -1)))
    T.to_csv(f"{O}/table_study17e.csv", index=False); print(T.round(3).to_string()); print("17e", round(time.time() - t0), "s")
