"""Study 13 (planned before the data were available): CMMD, China. Needs data/cmmd_features.npz made by data_kit/cmmd_extract.py.
One record per labelled breast: mean of its views. Frozen network features -> 64 principal components, plus 12 plain measurements and age."""
import json, os, sys, time, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from assurance.pipeline import calibration_scores, factories, holdout
from assurance.rules import RULES, allowed_misses, missed_distribution, select_threshold


def load(path):
    z = np.load(path); m = pd.DataFrame(z["meta"], columns=["patient", "side", "view", "uid"]); c = pd.DataFrame(z["clinical"], columns=[str(v).strip() for v in z["clinical_columns"]])
    col = lambda *k: next(v for v in c.columns if any(q in v.lower().replace(" ", "").replace("/", "") for q in k))
    pid = c[col("id1")].str.strip(); two = [v for v in c.columns if "id2" in v.lower().replace(" ", "")]
    if two:                                                   # TCIA stores ID2 as the patient ID wherever both are filled
        q = c[two[0]].str.strip(); pid = pid.where(q.str.lower().isin(["", "nan", "none"]), q)
    c = pd.DataFrame(dict(patient=pid, side=c[col("leftright")].str.strip().str.upper().str[:1], age=pd.to_numeric(c[col("age")], errors="coerce"), kind=c[col("abnormality")].str.strip().str.lower(), label=c[col("classification")].str.strip().str.lower()))
    c = c[c.label.isin(["benign", "malignant"])]; bad = c.groupby(["patient", "side"]).label.nunique(); c = c.set_index(["patient", "side"]).loc[bad[bad == 1].index].reset_index().drop_duplicates(["patient", "side"])
    F = pd.DataFrame(np.hstack([z["simple"], z["deep"].astype("float32")])); F["patient"], F["side"] = m.patient, m.side; F = F[~m.uid.duplicated()].groupby(["patient", "side"]).mean()
    c = c.set_index(["patient", "side"]); i = c.index.intersection(F.index); c, F = c.loc[i], F.loc[i]
    return np.column_stack([c.age.to_numpy(float), F.to_numpy(float)]), (c.label == "malignant").to_numpy(int), np.array([p for p, _ in i]), c.reset_index()


class Reduce(PCA):
    """Principal components of the network features only; age and the 12 plain measurements pass unchanged."""
    def fit(self, X, y=None): self.n_components = min(64, X.shape[0] - 1, X.shape[1] - 13); super().fit(X[:, 13:]); return self
    def fit_transform(self, X, y=None): return self.fit(X).transform(X)
    def transform(self, X): return np.hstack([X[:, :13], super().transform(X[:, 13:])])


def models(): return {k: (lambda f=f: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Reduce(random_state=0), *[s for _, s in f().steps[1:]])) for k, f in factories().items()}


def one(X, y, g, info, m, r):
    warnings.simplefilter("ignore"); dev, te = holdout(y, g, .25, 1000 + r); cal = calibration_scores(models()[m], X[dev], y[dev], g[dev], X[te], r); rows = []
    for src, (cp, st) in cal.items():
        for rule in RULES:
            t = select_threshold(cp, .95, rule); P, N = st[y[te] == 1], st[y[te] == 0]; k = allowed_misses(len(cp), .95, rule)
            row = dict(model=m, rep=r, source=src, rule=rule, n_cal=len(cp), auc=roc_auc_score(y[te], st), sens=(P >= t).mean(), spec=(N < t).mean(), expected=1. if k is None else missed_distribution(len(cp), k, len(P)).sf(np.floor(.05 * len(P) + 1e-9)))
            for name, q in (("under50", info.age.to_numpy()[te] < 50), ("from50", info.age.to_numpy()[te] >= 50), ("mass", info.kind.to_numpy()[te] == "mass"), ("calcification", info.kind.to_numpy()[te] == "calcification"), ("both", info.kind.to_numpy()[te] == "both")):
                a, b = st[q & (y[te] == 1)], st[q & (y[te] == 0)]; row["sens_" + name], row["spec_" + name] = (a >= t).mean() if len(a) else np.nan, (b < t).mean() if len(b) else np.nan
            rows.append(row)
    return rows


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/cmmd_features.npz"; R = int(sys.argv[2]) if len(sys.argv) > 2 else 200; out = sys.argv[3] if len(sys.argv) > 3 else "results/assurance"; t0 = time.time()
    X, y, g, info = load(path); print(len(y), "breasts,", int(y.sum()), "malignant,", len(set(g)), "patients"); json.dump(dict(breasts=len(y), malignant=int(y.sum()), patients=len(set(g))), open(f"{out}/study13.json", "w"))
    f = pd.DataFrame([x for q in Parallel(n_jobs=-1)(delayed(one)(X, y, g, info, m, r) for m in models() for r in range(R)) for x in q]); f["short"] = f.sens < .95 - 1e-12
    f.to_csv(f"{out}/study13_cmmd.csv.gz", index=False); f.drop(columns="rep").groupby(["model", "source", "rule"]).mean().reset_index().to_csv(f"{out}/table_study13.csv", index=False); print("study13", round(time.time() - t0), "s")
