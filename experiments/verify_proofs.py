"""Numerical check of every formal statement in Additional file 2, and the extra planning tables."""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from scipy import stats
from assurance.rules import allowed_misses, assurance_probability, attainment_distribution, min_positives, missed_distribution, shift_distance
R = np.random.default_rng(20261231); OUT = sys.argv[1] if len(sys.argv) > 1 else "results/assurance"; rows = []
def check(name, what, ok, detail): rows.append(dict(statement=name, check=what, passed=bool(ok), detail=detail)); print("PASS" if ok else "FAIL", name, "|", what, "|", detail)

# Proposition 1: 1 - F(T) ~ Beta(n-k, k+1); ties only help
worst = 1.
for n, k in ((60, 0), (100, 5), (159, 3), (300, 9)):
    u = np.sort(R.random((40000, n)), 1)[:, k]; worst = min(worst, stats.kstest(1 - u, attainment_distribution(n, k).cdf).pvalue)
check("1", "simulated sensitivity against the beta distribution, 4 settings of 40,000 runs", worst > .001, f"smallest Kolmogorov-Smirnov p = {worst:.3f}")
lev = 10; x = np.sort(R.integers(0, lev, (40000, 100)), 1)[:, 1]; sens = 1 - x / lev
check("1", "scores with ties (10 levels), assured rule, n = 100", (sens < .95).mean() <= .05, f"failure {100 * (sens < .95).mean():.2f}% (at most 5%)")
# Theorem 1: validity, optimality, minimum n, Clopper-Pearson
bad = 0; opt = 0; cp = 0
for s in (.8, .9, .95, .98, .99):
    for n in range(1, 1501):
        k = allowed_misses(n, s)
        if k is None: bad += s ** n <= .05; continue
        bad += assurance_probability(n, k, s) < .95 - 1e-12; opt += k + 1 < n and assurance_probability(n, k + 1, s) >= .95
        for j in (k, k + 1): cp += (stats.beta.ppf(.05, n - j, j + 1) >= s - 1e-12) != (j <= k) if j < n else 0
check("2", "validity for n = 1 to 1,500 and five targets", bad == 0, f"{bad} violations"); check("2", "one more miss always breaks the guarantee", opt == 0, f"{opt} exceptions"); check("2", "same decision as the exact lower limit", cp == 0, f"{cp} disagreements")
f = [(s, d) for s in (.8, .9, .95, .98, .99) for d in (.2, .1, .05, .01)]
check("2", "minimum number of cancers equals ceil(ln d / ln s)", all(min_positives(s, d) == math.ceil(math.log(d) / math.log(s)) for s, d in f), f"{len(f)} settings")
c = sum(int((R.random((20000, 59)).min(1) > .05).sum()) for _ in range(50)) / 1e6
check("2", "one million simulated studies of 59 cancers, none missed", abs(c - .95 ** 59) < .001, f"true sensitivity below 95% in {100 * c:.2f}% (theory {100 * .95 ** 59:.2f}%); 58 cancers would give {100 * .95 ** 58:.2f}%")
# Theorem 2: empirical and conformal rules
A = [(q, n) for q in (20, 10, 50) for n in range(q, 5001, q)]      # n(1-s) is a whole number
m = min(stats.binom.cdf(n // q, n, 1 / q) for q, n in A)
check("3", "failure of the empirical rule when n(1-s) is whole", m >= .5, f"smallest {100 * m:.2f}% over {len(A)} sizes")
lim = {r: max(abs(1 - assurance_probability(n, allowed_misses(n, .95, r), .95) - .5) for n in range(200000, 200041)) for r in ("empirical", "conformal")}
check("3", "failure tends to one half (n = 200,000)", max(lim.values()) < .01, ", ".join(f"{k} within {100 * v:.2f} points" for k, v in lim.items()))
be = max(abs(1 - assurance_probability(n, allowed_misses(n, .95, r), .95) - .5) * math.sqrt(n * .95 * .05) for n in range(20, 5001) for r in ("empirical", "conformal"))
check("3", "distance from one half shrinks as fast as stated", be <= 1.3, f"largest |failure - 1/2| x sqrt(ns(1-s)) = {be:.2f} (bound 1.3)")
d = {allowed_misses(n, .95, "empirical") - allowed_misses(n, .95, "conformal") for n in range(19, 20001)}
check("3", "empirical minus conformal misses is 0 or 1", d <= {0, 1}, f"values {sorted(d)}")
check("3", "conformal rule is right on average", all(attainment_distribution(n, allowed_misses(n, .95, 'conformal')).mean() >= .95 - 1e-9 for n in range(19, 5001)), "n = 19 to 5,000")
# Proposition 2: beta-binomial misses
n, k, mm = 159, 3, 53; u = np.sort(R.random((200000, n)), 1)[:, k]; obs = np.bincount(R.binomial(mm, u), minlength=mm + 1)[:12] / 200000; ex = missed_distribution(n, k, mm).pmf(np.arange(12))
check("4", "misses among 53 new cancers", abs(obs - ex).max() < .004, f"largest difference {abs(obs - ex).max():.4f}")
# Theorem 3: training scores
N = 2000; fails = 0
for r in range(200):
    xt = R.random(N); key = set(xt); new = R.random(500); cal = np.array([1. if v in key else 0. for v in xt]); t = np.sort(cal)[allowed_misses(N, .95)]; fails += np.mean([(1. if v in key else 0.) >= t for v in new]) < .95
check("5", "memorising classifier, 2,000 training cancers, assured rule", fails == 200, f"failed in {fails} of 200 runs; sensitivity 0 in new patients")
# Theorem 4: change in patients
ok = True; big = 0
for _ in range(300):
    a = R.normal(0, 1, 3000); b = R.normal(-R.random(), .5 + R.random(), 3000); D = shift_distance(a, b); g = np.concatenate([a, b]); a.sort(); b.sort()
    loss = (np.searchsorted(b, g, "left") - np.searchsorted(a, g, "left")) / 3000; ok &= loss.max() <= D + 1e-12; big = max(big, abs(loss.max() - D))
check("6", "loss of sensitivity never exceeds D, 300 random shifts", ok, f"bound reached to within {big:.4f}")
fr = []
for e in (.01, .02, .03, .04):
    n = min_positives(.95, margin=e); fr.append(np.mean([(1 - np.minimum(1, R.random((20000, n)).min(1) + e) < .95).mean() for _ in range(50)]))   # one million studies per margin
check("6", "worst shift of 1 to 4 points at the minimum number of cancers", max(fr) <= .0507, "failure " + ", ".join(f"{100 * v:.2f}%" for v in fr) + " (limit 5%, simulation error 0.02)")
# Theorem 5: cross-fitting bound
n, K, dl = 600, 5, .05; t = math.sqrt(math.log(K / dl) / (2 * (n // K))); viol = 0
for _ in range(20000):
    mu = R.normal(0, .02, K); z = R.normal(size=(K, n // K)) + mu[:, None]; k = 20; T = np.sort(z.ravel())[k]
    gam = max(0., 2 * stats.norm.cdf(max(mu) / 2) - 1)      # sup_t [F(t) - F_j(t)] for normal scores moved by mu_j
    viol += stats.norm.sf(T) < 1 - k / n - gam - t
check("7", "conservative cross-fitting bound, 20,000 runs", viol / 20000 <= dl, f"violated in {100 * viol / 20000:.2f}% (limit 5%); slack term {t:.3f}")
# Corollary 2: any-fold rule with fold models that differ widely
viol = worse = 0; Z = R.normal(size=20000); E = R.normal(size=(K, 20000))
for _ in range(2000):
    mu = R.normal(0, 1, K); w = R.random(K); z = w[:, None] * R.normal(size=(K, n // K)) + R.normal(size=(K, n // K)) + mu[:, None]; T = np.sort(z.ravel())[k]
    f = w[:, None] * Z + E + mu[:, None]; miss = (f.max(0) < T).mean(); viol += miss > k / n + t; worse += miss > (f < T).mean(1).mean() + 1e-12
check("9", "any-fold rule with very different fold models, 2,000 runs", viol / 2000 <= dl and worse == 0, f"bound violated in {100 * viol / 2000:.2f}% (limit 5%); misses above the fold average in {worse} runs")
# Proposition 3: several groups
ok = all(s ** math.ceil(math.log(.05 / G) / math.log(s)) * G <= .05 + 1e-12 for s in (.9, .95, .98) for G in range(1, 11))
check("8", "joint assurance in G groups", ok, "G = 1 to 10, three targets")
pd.DataFrame(rows).to_csv(f"{OUT}/table_proof_checks.csv", index=False)
# planning tables
def certify(s, p, power, d=.05):
    n = min_positives(s, d)
    ns = np.arange(n, 20001); ks = np.array([allowed_misses(int(v), s, delta=d) for v in ns[:4000]]); pw = stats.binom.cdf(ks, ns[:4000], 1 - p); bad = np.flatnonzero(pw < power)
    return int(ns[bad[-1] + 1]) if len(bad) and bad[-1] + 1 < 4000 else (n if not len(bad) else None)
pd.DataFrame([dict(target=s, true_sensitivity=p, n80=certify(s, p, .8), n90=certify(s, p, .9)) for s, ps in ((.90, (.93, .95, .97, .99)), (.95, (.97, .98, .99, .995))) for p in ps]).to_csv(f"{OUT}/table_certify.csv", index=False)
pd.DataFrame([dict(groups=G, **{f"n{int(100 * s)}": min_positives(s, .05 / G) for s in (.9, .95, .98)}) for G in (1, 2, 3, 4, 5, 10)]).to_csv(f"{OUT}/table_groups.csv", index=False)
pd.DataFrame([dict(target=s, margin=e, **{f"miss{k}": min_positives(s, .05, k, e) for k in (0, 1, 2)}) for s in (.90, .95) for e in (0, .01, .02, .03, .04, .05, .08)]).to_csv(f"{OUT}/table_margin.csv", index=False)
for t in ("certify", "groups", "margin"): print(pd.read_csv(f"{OUT}/table_{t}.csv").to_string(index=False))
sys.exit(not all(r["passed"] for r in rows))
