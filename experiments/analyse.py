"""Turns the raw study files into results/assurance/summary.json and CSV tables. Every number in the paper comes from here."""
import itertools, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from scipy import stats
from assurance.data import DATASETS, get, mammographic_frame
from assurance.pipeline import default_threshold
from assurance.rules import allowed_misses, assurance_probability, attainment_distribution, min_positives, missed_distribution
OUT = sys.argv[1] if len(sys.argv) > 1 else "results/assurance"
MODELS = ["LR", "SVM-RBF", "kNN", "RF", "GB", "MLP"]
S = {}


def load(f): return pd.read_csv(f"{OUT}/{f}")


# ------------------------------------------------------------------ theory
th = []
for s in (.90, .95, .98):
    for n in (30, 60, 100, 150, 200, 300, 500, 1000, 2000):
        row = dict(target=s, n=n)
        for r in ("empirical", "conformal", "assured"):
            k = allowed_misses(n, s, r)
            row.update({f"k_{r}": k, f"p_fail_{r}": None if k is None else 1 - assurance_probability(n, k, s),
                        f"mean_sens_{r}": None if k is None else attainment_distribution(n, k).mean(),
                        f"p5_sens_{r}": None if k is None else attainment_distribution(n, k).ppf(.05)})
        th.append(row)
pd.DataFrame(th).to_csv(f"{OUT}/table_theory.csv", index=False)
S["min_positives"] = {str(s): {str(c): [min_positives(s, 1 - c, k) for k in range(0, 6)] for c in (.80, .90, .95)} for s in (.90, .95, .98, .99)}
ns = np.arange(20, 2001)
S["theory_fail_range"] = {r: {str(s): [float(f(1 - assurance_probability(int(n), allowed_misses(int(n), s, r), s) for n in ns if allowed_misses(int(n), s, r) is not None)) for f in (min, max, lambda g: np.mean(list(g)))] for s in (.90, .95, .98)} for r in ("empirical", "conformal")}

# ------------------------------------------------------------------ study 1
a = load("study1_real.csv.gz")
if os.path.exists(f"{OUT}/study1_dnn.csv.gz"):
    a = pd.concat([a, load("study1_dnn.csv.gz")])
a["sens"] = 1 - a.missed / a.n_pos; a["spec"] = 1 - a.false_alarms / a.n_neg
c = a[a.rule != "default"].copy()
c["short"] = c.sens < c.target - 1e-12
keys = c[["n_cal_pos", "k", "n_pos", "target"]].drop_duplicates()
def pred(n, k, m, s):
    if k < 0: return 0.0, 0.0
    return float(missed_distribution(n, k, m).sf(np.floor(m * (1 - s) + 1e-9))), (k + 1) / (n + 1)
keys[["short_exp", "miss_exp"]] = [pred(*r) for r in keys.itertuples(index=False)]
c = c.merge(keys, on=["n_cal_pos", "k", "n_pos", "target"])
c["miss_rate"] = c.missed / c.n_pos
agg = dict(sens=("sens", "mean"), sens_sd=("sens", "std"), spec=("spec", "mean"), spec_sd=("spec", "std"), short=("short", "mean"),
           short_exp=("short_exp", "mean"), miss=("miss_rate", "mean"), miss_exp=("miss_exp", "mean"),
           feasible=("feasible", "mean"), n_cal=("n_cal_pos", "mean"), k=("k", "mean"))
c.groupby(["dataset", "source", "rule", "target", "model"]).agg(**agg).reset_index().to_csv(f"{OUT}/table_study1_by_model.csv", index=False)
six = c[c.model.isin(MODELS)]
six.groupby(["dataset", "source", "rule", "target"]).agg(**agg).reset_index().to_csv(f"{OUT}/table_study1.csv", index=False)
d0 = a[a.rule == "default"].groupby(["dataset", "model"]).agg(sens=("sens", "mean"), sens_sd=("sens", "std"), spec=("spec", "mean"), spec_sd=("spec", "std"), auc=("auc", "mean"), auc_sd=("auc", "std"), splits=("rep", "nunique")).reset_index()
d0.to_csv(f"{OUT}/table_default.csv", index=False)
# split-level uncertainty for six-model averages: average models within split first
u = six.groupby(["dataset", "source", "rule", "target", "rep"])[["sens", "spec", "short"]].mean().reset_index()
S["study1_splits"] = int(u.rep.nunique())
p = six.pivot_table(index=["dataset", "source", "target", "model", "rep"], columns="rule", values="k").reset_index()
S["same_k_empirical_conformal"] = p.assign(e=p.empirical == p.conformal).groupby(["dataset", "source", "target"]).e.mean().reset_index().to_dict("records")
# paired specificity cost, cross-fitted, assured minus empirical
v = six[six.source == "cross-fitted"].pivot_table(index=["dataset", "target", "rep", "model"], columns="rule", values="spec").reset_index()
v["cost"] = v.empirical - v.assured
S["spec_cost_assured"] = v.groupby(["dataset", "target"]).cost.agg(["mean", "std"]).reset_index().to_dict("records")

# paired model comparison of specificity once sensitivity is assured (cross-fitted, 95%); corrected resampled t-test, test/train = 1/3
from wdbc.evaluate import corrected_ci, corrected_ttest, holm_adjust
rows = []
z0 = c[(c.source == "cross-fitted") & (c.rule == "assured") & (c.target == .95)]
for d in DATASETS:
    w = z0[z0.dataset == d].pivot_table(index="rep", columns="model", values="spec")
    ps = []
    for m in [x for x in w.columns if x != "LR"]:
        g2 = w[["LR", m]].dropna()
        df, t, pv = corrected_ttest(g2["LR"], g2[m], 1 / 3)
        lo, hi = corrected_ci(g2["LR"] - g2[m], 1 / 3)
        rows.append(dict(dataset=d, model=m, splits=len(g2), diff=df, lo=lo, hi=hi, p=pv, lr_wins=float((g2["LR"] > g2[m]).mean()), ties=float((g2["LR"] == g2[m]).mean())))
        ps.append(pv)
    for r, h2 in zip(rows[-len(ps):], holm_adjust(ps)): r["p_holm"] = h2
pd.DataFrame(rows).to_csv(f"{OUT}/table_lr_vs_models.csv", index=False)

# ------------------------------------------------------------------ study 4: main-effect share of variation at the 95% target
def shares(df, y, factors):
    tot = ((df[y] - df[y].mean()) ** 2).sum()
    o = {f: float(((df.groupby(f)[y].transform("mean") - df[y].mean()) ** 2).sum() / tot) for f in factors}
    if {"rule", "source"} <= set(factors):
        o["threshold procedure (rule x source)"] = float(((df.groupby(["rule", "source"])[y].transform("mean") - df[y].mean()) ** 2).sum() / tot)
    return o
S["variance"] = {d: {y: shares(six[(six.dataset == d) & (six.target == .95)], y, ["model", "rule", "source", "rep"]) for y in ("sens", "spec")} for d in DATASETS}
q = six[(six.target == .95)]
S["ranges"] = {d: {"model_spec_range_crossfit_assured": float(np.ptp(g[(g.source == "cross-fitted") & (g.rule == "assured")].groupby("model").spec.mean())),
                   "rule_sens_range_crossfit": float(np.ptp(g[g.source == "cross-fitted"].groupby("rule").sens.mean())),
                   "model_sens_range_crossfit_assured": float(np.ptp(g[(g.source == "cross-fitted") & (g.rule == "assured")].groupby("model").sens.mean()))} for d, g in q.groupby("dataset")}

# ------------------------------------------------------------------ study 2
b = load("study2_simulation.csv.gz"); b["fail"] = b.sens < b.target
g = b.groupby(["dataset", "size", "model", "source", "rule", "target"])
t2 = g.agg(fail=("fail", "mean"), reps=("rep", "nunique"), sens=("sens", "mean"), spec=("spec", "mean"), auc=("auc", "mean"), n_cal=("n_cal_pos", "mean"), k=("k", "median"), feasible=("feasible", "mean")).reset_index()
t2["lo"], t2["hi"] = zip(*[stats.binomtest(int(round(f * n)), int(n)).proportion_ci(method="wilson") for f, n in zip(t2.fail, t2.reps)])
t2["theory"] = [np.nan if k < 0 else 1 - assurance_probability(int(round(n)), int(k), s) for n, k, s in zip(t2.n_cal, t2.k, t2.target)]
t2.to_csv(f"{OUT}/table_study2.csv", index=False)
b.groupby(["dataset", "size", "source", "rule", "target"]).agg(fail=("fail", "mean"), sens=("sens", "mean"), spec=("spec", "mean")).reset_index().to_csv(f"{OUT}/table_study2_pooled.csv", index=False)
S["sim_auc"] = b.groupby(["dataset", "model", "size"]).auc.mean().unstack().round(4).reset_index().to_dict("records")

# ------------------------------------------------------------------ study 3
h = load("study3_halves.csv.gz"); rows = []
for d in DATASETS:
    for m in ("acc", "auc", "spec95"):
        w = h[h.dataset == d].pivot_table(index=["rep", "half"], columns="model", values=m)[MODELS]
        A, B = w.xs(0, level="half"), w.xs(1, level="half")
        isw = lambda x: x.eq(x.max(axis=1), axis=0).div(x.eq(x.max(axis=1), axis=0).sum(axis=1), axis=0)
        wa, wb = isw(A), isw(B)                       # ties share the win
        pa, pb = wa.mean(), wb.mean()
        pick = wa.values * B.values
        regret = B.max(axis=1) - pick.sum(axis=1)
        rho = [stats.spearmanr(A.loc[r], B.loc[r])[0] for r in A.index]
        rows.append(dict(dataset=d, metric=m, agreement=float((wa * wb).sum(axis=1).mean()), chance=float((pa * pb).sum()),
                         top=str(((pa + pb) / 2).idxmax()), top_share=float(((pa + pb) / 2).max()),
                         regret=float(regret.mean()), lr_regret=float((B.max(axis=1) - B["LR"]).mean()),
                         gain_over_lr=float((pick.sum(axis=1) - B["LR"]).mean()), rho=float(np.nanmean(rho)),
                         **{f"win_{k}": float((pa[k] + pb[k]) / 2) for k in MODELS}))
pd.DataFrame(rows).to_csv(f"{OUT}/table_study3.csv", index=False)
z = np.load(f"{OUT}/study3_oof.npz"); rows = []
def mcnemar_n(p10, p01, power=.8, alpha=.05):
    """Connor (1987): number of pairs for a two-sided McNemar test."""
    dif, dis = abs(p10 - p01), p10 + p01
    if dif == 0: return np.inf
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    return (za * np.sqrt(dis) + zb * np.sqrt(dis - dif ** 2)) ** 2 / dif ** 2
for d in DATASETS:
    y = get(d).y; ok = {m: np.array([(z[f"{d}|{r}|{m}"] >= default_threshold(m)) == y for r in range(10)]) for m in MODELS}
    for m in MODELS: rows.append(dict(dataset=d, a=m, b="", acc_a=ok[m].mean()))
    for x, w in itertools.combinations(MODELS, 2):
        p10, p01 = (ok[x] & ~ok[w]).mean(), (~ok[x] & ok[w]).mean()
        rows.append(dict(dataset=d, a=x, b=w, acc_a=ok[x].mean(), acc_b=ok[w].mean(), diff=p10 - p01, disagree=p10 + p01, n_needed=mcnemar_n(p10, p01), n_have=len(y)))
pd.DataFrame(rows).to_csv(f"{OUT}/table_pairs.csv", index=False)

# ------------------------------------------------------------------ BI-RADS reader comparator
f = mammographic_frame(); f.loc[f.birads == 55, "birads"] = 5
S["birads"] = {f">={t}": dict(sens=float((f.birads[f.malignant == 1] >= t).mean()), spec=float((f.birads[f.malignant == 0] < t).mean())) for t in (3, 4, 5)}
json.dump(S, open(f"{OUT}/summary.json", "w"), indent=1, default=float)
print("analysis written to", OUT)
