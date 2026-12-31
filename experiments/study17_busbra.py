"""Study 17 (planned before the data were available): BUS-BRA, breast ultrasound, Brazil. Needs busbra_features.npz made by data_kit/busbra_extract.py.
17a: repeated splits by patient, one record per patient (mean of the patient's images). 17b: patients against images: the threshold is set on the scores of m patients or on m images of m/2 patients.
17c: another scanner: classifier and threshold from all scanners but one, applied to the one left out. 17d: BI-RADS 4 or higher in the same patients (description only)."""
import json, os, sys, time, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from assurance.pipeline import factories, fit, holdout, score
from assurance.rules import RULES, allowed_misses, missed_distribution, select_threshold
from experiments.study16_cause import folds
Q = 14                                                                    # number of plain measurements


class Reduce(PCA):
    """Principal components of the network features only; the plain measurements pass unchanged."""
    def fit(self, X, y=None): self.n_components = min(64, X.shape[0] - 1, X.shape[1] - Q); super().fit(X[:, Q:]); return self
    def fit_transform(self, X, y=None): return self.fit(X).transform(X)
    def transform(self, X): return np.hstack([X[:, :Q], super().transform(X[:, Q:])])


def table(path):
    """One row per patient: scanner (the most frequent one) and highest BI-RADS category."""
    z = np.load(path); t = pd.DataFrame(z["table"], columns=[str(c).strip().lower() for c in z["columns"]]); t["birads"] = pd.to_numeric(t.birads)
    t["device"] = t.device.str.split("@").str[0].str.strip(); return t.groupby(t.case.astype(str)).agg(device=("device", lambda v: v.mode().iloc[0]), birads=("birads", "max"), scanners=("device", "nunique"))


def scanner(P, L, dev, d, m, r):
    """Everything is built on the other scanners; r changes only the folds."""
    warnings.simplefilter("ignore"); f = models()[m]; a, b = dev != d, dev == d; s, A, _ = folds(f, P[a], L[a], None, r, P[b]); full = score(fit(f, P[a], L[a]), P[b]); c = s[L[a] == 1]; y = L[b] == 1; rows = []
    for rule in ("empirical", "assured"):
        t = select_threshold(c, .95, rule); k = allowed_misses(len(c), .95, rule)
        for name, z in (("refitted", full), ("fold average", A.mean(0)), ("any fold", A.max(0))):
            rows.append(dict(scanner=d, cancers=int(y.sum()), benign=int((~y).sum()), model=m, rep=r, rule=rule, deployed=name, n_cal=len(c), auc=roc_auc_score(y, z), sens=(z[y] >= t).mean(), spec=(z[~y] < t).mean()))
    return rows


def models(): return {k: (lambda f=f: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Reduce(random_state=0), *[s for _, s in f().steps[1:]])) for k, f in factories().items()}


def load(path):
    z = np.load(path); t = pd.DataFrame(z["table"], columns=[str(c).strip().lower() for c in z["columns"]]); X = np.hstack([z["plain"].astype(float), z["deep"].astype(float)])
    y = t.pathology.str.lower().str.startswith("malig").to_numpy(int); assert t.pathology.str.lower().str[:5].isin(["malig", "benig"]).all(); return X, y, t.case.astype(str).to_numpy()


def patients(X, y, g):
    u, i = np.unique(g, return_inverse=True); n = np.bincount(i); P = np.stack([np.bincount(i, np.nan_to_num(X[:, j], nan=np.nanmedian(X[:, j]))) for j in range(X.shape[1])], 1) / n[:, None]
    L = np.bincount(i, y) / n; assert np.isin(L, (0, 1)).all(); return P, L.astype(int), u


def one(X, y, m, r):
    warnings.simplefilter("ignore"); f = models()[m]; dev, te = holdout(y, None, .25, 1000 + r); XD, yd, XT = X[dev], y[dev], X[te]; pos = y[te] == 1; n = int(pos.sum()); rows = []
    s, A, _ = folds(f, XD, yd, None, r, XT); full = fit(f, XD, yd); tr, ca = holdout(yd, None, .4, r); h = fit(f, XD[tr], yd[tr]); a = score(full, XT)
    for src, c, z in (("resubstitution", score(full, XD)[yd == 1], a), ("split", score(h, XD[ca])[yd[ca] == 1], score(h, XT)), ("cross-fitted", s[yd == 1], a), ("cross-fitted, fold average", s[yd == 1], A.mean(0)), ("cross-fitted, any fold", s[yd == 1], A.max(0))):
        for rule in RULES:
            t = select_threshold(c, .95, rule); k = allowed_misses(len(c), .95, rule)
            rows.append(dict(model=m, rep=r, source=src, rule=rule, n_cal=len(c), auc=roc_auc_score(y[te], z), acc=((z >= (0 if m == "SVM-RBF" else .5)) == pos).mean(), sens=(z[pos] >= t).mean(), spec=(z[~pos] < t).mean(), short=(z[pos] < t).sum() > .05 * n + 1e-9,
                             expected=1. if k is None else float(missed_distribution(len(c), k, n).sf(np.floor(.05 * n + 1e-9)))))
    return rows


def images(X, y, g, r, B=200, sizes=(60, 100, 150)):
    """Classifier fitted to half of the patients; thresholds set on m images from the other half."""
    P, L, u = patients(X, y, g); dev, te = holdout(L, None, .5, 1000 + r); d = np.isin(g, u[dev]); m = fit(models()["LR"], X[d], y[d]); s = pd.DataFrame(dict(g=g[~d], s=score(m, X[~d]))); s = s[y[~d] == 1]; R = np.random.default_rng(r); rows = []
    c = s.groupby("g").s.apply(list); two = [k for k in c.index if len(c[k]) >= 2]; every = list(c.index)
    for n in sizes:
        for name, pool, cnt in (("one image each", every, n), ("two images each", two, n // 2)):
            if len(pool) - cnt < 40: continue
            for _ in range(B):
                q = set(R.choice(pool, cnt, replace=False)); v = np.concatenate([R.choice(c[k], 1 if cnt == n else 2, replace=False) for k in q]); t = select_threshold(v, .95); z = np.array([R.choice(c[k]) for k in every if k not in q])
                rows.append(dict(rep=r, images=n, design=name, sens=(z >= t).mean(), short=(z < t).sum() > .05 * len(z) + 1e-9, expected=float(missed_distribution(n, allowed_misses(n, .95), len(z)).sf(np.floor(.05 * len(z) + 1e-9)))))
    return rows


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/busbra_features.npz"; R = int(sys.argv[2]) if len(sys.argv) > 2 else 200; O = sys.argv[3] if len(sys.argv) > 3 else "results/assurance"; t0 = time.time()
    X, y, g = load(path); P, L, u = patients(X, y, g); S = dict(images=len(y), patients=len(u), malignant_patients=int(L.sum())); print(S); json.dump(S, open(f"{O}/study17.json", "w"))
    f = pd.DataFrame([x for q in Parallel(n_jobs=-1)(delayed(one)(P, L, m, r) for m in models() for r in range(R)) for x in q]); f.to_csv(f"{O}/study17a_busbra.csv.gz", index=False); f.drop(columns="rep").groupby(["model", "source", "rule"]).mean().reset_index().to_csv(f"{O}/table_study17a.csv", index=False); print("17a", round(time.time() - t0), "s", flush=True)
    f = pd.DataFrame([x for q in Parallel(n_jobs=-1)(delayed(images)(X, y, g, r) for r in range(max(2, R // 10))) for x in q])
    if len(f): f.drop(columns="rep").groupby(["images", "design"]).mean().reset_index().to_csv(f"{O}/table_study17b.csv", index=False)
    print("17b", round(time.time() - t0), "s", flush=True)
    q = table(path).loc[u]; dev = q.device.to_numpy(); n = pd.Series(dev[L == 1]).value_counts(); print(pd.crosstab(dev, L)); use = [d for d in n.index if n[d] >= 40]
    f = pd.DataFrame([x for j in Parallel(n_jobs=-1)(delayed(scanner)(P, L, dev, d, m, r) for d in use for m in models() for r in range(20)) for x in j])
    if len(f): f.drop(columns="rep").groupby(["scanner", "model", "rule", "deployed"]).mean().reset_index().to_csv(f"{O}/table_study17c.csv", index=False)
    b = q.birads.to_numpy(); S["birads4"] = dict(sens=float((b[L == 1] >= 4).mean()), spec=float((b[L == 0] < 4).mean()), detected=int((b[L == 1] >= 4).sum()), spared=int((b[L == 0] < 4).sum())); S["patients_two_images"] = int((pd.Series(g).value_counts() == 2).sum()); json.dump(S, open(f"{O}/study17.json", "w"), indent=1); print(S); print("17c", round(time.time() - t0), "s")
