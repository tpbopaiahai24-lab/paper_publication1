"""Tables for part 3 of the protocol: minimum numbers by convention, Study 9a, Study 12."""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from scipy import stats
from assurance.rules import missed_distribution
OUT = sys.argv[1] if len(sys.argv) > 1 else "results/assurance"


def first(f):
    n = 1
    while not f(n): n += 1
    return n


rows = []
for s in (.90, .95, .98):
    for conf, side in ((.95, "one-sided 95%"), (.975, "two-sided 95%")):
        z, d = stats.norm.ppf(conf), 1 - conf
        for name, f in (("Exact (Clopper-Pearson)", lambda n: s ** n <= d + 1e-15), ("Bayesian, uniform prior", lambda n: stats.beta.ppf(d, n + 1, 1) >= s), ("Wilson", lambda n: n / (n + z * z) >= s), ("Bayesian, Jeffreys prior", lambda n: stats.beta.ppf(d, n + .5, .5) >= s)):
            n = first(f); rows.append(dict(target=s, limit=side, method=name, n=n, real_risk=s ** n, promised=d))
pd.DataFrame(rows).to_csv(f"{OUT}/table_conventions.csv", index=False)

# Study 9a, same summary as Study 1
f = pd.read_csv(f"{OUT}/study9a_cbis.csv.gz"); f = f[f.source != "none"].copy(); f["sens"] = 1 - f.missed / f.n_pos; f["spec"] = 1 - f.false_alarms / f.n_neg; f["short"] = f.sens < f.target - 1e-12
key = f[["n_cal_pos", "k", "n_pos", "target"]].drop_duplicates()
key["short_exp"] = [0. if k < 0 else float(missed_distribution(int(n), int(k), int(m)).sf(np.floor(m * (1 - s) + 1e-9))) for n, k, m, s in key.itertuples(index=False)]
f = f.merge(key, on=["n_cal_pos", "k", "n_pos", "target"])
f.groupby(["dataset", "source", "rule", "target"])[["n_cal_pos", "sens", "spec", "short", "short_exp", "n_pos"]].mean().reset_index().to_csv(f"{OUT}/table_study9a.csv", index=False)
f.groupby(["dataset", "source", "rule", "target", "model"])[["n_cal_pos", "sens", "spec", "short", "short_exp", "auc"]].mean().reset_index().to_csv(f"{OUT}/table_study9a_by_model.csv", index=False)

# Study 12: consequences per 1,000 patients, logistic regression, 95% target
a = pd.read_csv(f"{OUT}/table_study1_by_model.csv"); b = pd.read_csv(f"{OUT}/table_study9a_by_model.csv"); c = ["dataset", "source", "rule", "target", "model", "sens", "spec"]; t = pd.concat([a[c], b[c]]); t = t[(t.model == "LR") & (t.target == .95)]; rows = []
for r in t.itertuples():
    for p in (.10, .20, .35):
        rows.append(dict(dataset=r.dataset, source=r.source, rule=r.rule, prevalence=p, sens=r.sens, spec=r.spec, missed=1000 * p * (1 - r.sens), benign_flagged=1000 * (1 - p) * (1 - r.spec), benign_spared=1000 * (1 - p) * r.spec, npv=(1 - p) * r.spec / max((1 - p) * r.spec + p * (1 - r.sens), 1e-12), ppv=p * r.sens / max(p * r.sens + (1 - p) * (1 - r.spec), 1e-12)))
pd.DataFrame(rows).to_csv(f"{OUT}/table_study12.csv", index=False); print("part 3 tables written")
