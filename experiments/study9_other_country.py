"""Study 9b-d: model and threshold from Germany tested in the United States (CBIS-DDSM masses) and back; local reset; counting images."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.metrics import roc_auc_score
from assurance.data import cbis_views, load_cbis, load_mammographic_shared
from assurance.pipeline import calibration_scores, factories, fit, score
from assurance.rules import RULES, allowed_misses, missed_distribution, select_threshold, shift_distance
SETS = {"no": ["shape", "margin"], "yes": ["shape", "margin", "birads"]}


def pair(birads, direction):
    a, b = load_mammographic_shared(birads == "yes"), load_cbis("mass", SETS[birads])
    return (a, b) if direction == "Germany to US" else (b, a)


def transport(birads, direction, m, seed):
    A, B = pair(birads, direction); rows = []
    cal = calibration_scores(factories()[m], A.X, A.y, A.groups, B.X, seed)
    for src in ("resubstitution", "cross-fitted"):
        cp, st = cal[src]; P, N = st[B.y == 1], st[B.y == 0]
        for rule, mg in [(r, 0.) for r in RULES] + [("assured", v) for v in (.01, .02, .03, .04)]:
            t = select_threshold(cp, .95, rule, margin=mg)
            rows.append(dict(birads=birads, direction=direction, model=m, seed=seed, source=src, rule=rule, margin=mg, n_cal=len(cp), n_pos=len(P), n_neg=len(N),
                             missed=int((P < t).sum()), sens=(P >= t).mean(), spec=(N < t).mean(), auc=roc_auc_score(B.y, st), D=shift_distance(cp, P), levels=len(np.unique(st))))
    return rows


def short_expected(n, k, m, s=.95):
    """Chance that fewer than s*m of m new cancers are found (beta-binomial)."""
    return 1. if k is None else float(missed_distribution(n, k, m).sf(np.floor(m * (1 - s) + 1e-9)))


def reset(birads, m, draws=2000):
    A, B = pair(birads, "Germany to US"); st = score(fit(factories()[m], A.X, A.y), B.X); rng, pick = np.random.default_rng(91), np.random.default_rng(93); rows = []
    pos = np.flatnonzero(B.y == 1); pat = B.groups[pos]; u = np.unique(pat); spec_scores = st[B.y == 0]
    first = [pos[pat == p] for p in u]
    for r in range(draws):
        o = rng.permutation(len(u))
        for n in (59, 100, 150, 200):
            c = np.array([st[rng.choice(first[i])] for i in o[:n]]); te = st[np.concatenate([first[i] for i in o[n:]])]; te1 = st[[pick.choice(first[i]) for i in o[n:]]]
            for rule in RULES:
                k = allowed_misses(n, .95, rule); t = select_threshold(c, .95, rule)
                rows.append((birads, m, r, n, rule, len(te), (te >= t).mean(), (spec_scores < t).mean(), short_expected(n, k, len(te)), (te1 >= t).mean(), short_expected(n, k, len(te1))))
    f = pd.DataFrame(rows, columns=["birads", "model", "draw", "n_local", "rule", "n_test", "sens", "spec", "expected", "sens1", "expected1"]); f["short"] = f.sens < .95 - 1e-12; f["short1"] = f.sens1 < .95 - 1e-12      # 1: one lesion per test patient
    g = f.groupby(["birads", "model", "n_local", "rule"])[["short", "expected", "sens", "spec", "n_test", "short1", "expected1", "sens1"]].mean().reset_index(); g["sens_p5"] = f.groupby(["birads", "model", "n_local", "rule"]).sens.quantile(.05).to_numpy()
    return g


def images(draws=4000):
    """Views as if independent. Model on single views from the German data; patients with two views of a malignant mass."""
    A = load_mammographic_shared(True); st_model = fit(factories()["LR"], A.X, A.y); v = cbis_views("mass"); v = v[v.y == 1].copy()
    v["s"] = score(st_model, v[["shape", "margin", "birads"]].to_numpy(float)); g = v.groupby("lesion").s.apply(list); own = v.groupby("lesion").patient_id.first()
    two = g[[len(x) == 2 for x in g]]; keep = ~own[two.index].duplicated(); two = np.array([list(x) for x in two[keep.to_numpy()]]); rng = np.random.default_rng(92); rows = []
    icc = np.corrcoef(two[:, 0], two[:, 1])[0, 1]
    for r in range(draws):
        o = rng.permutation(len(two))
        for m in (60, 100, 150):
            for how, idx, s in (("one view from each of m patients", o[:m], None), ("two views from each of m/2 patients", o[:m // 2], "both")):
                c = two[idx].ravel() if s else two[idx, rng.integers(0, 2, len(idx))]
                te = two[np.setdiff1d(o, idx)].ravel(); t = select_threshold(c, .95)
                rows.append((m, how, (te >= t).mean()))
    f = pd.DataFrame(rows, columns=["images", "design", "sens"]); f["short"] = f.sens < .95 - 1e-12
    g = f.groupby(["images", "design"])[["short", "sens"]].mean().reset_index(); g["patients"] = len(two); g["view_correlation"] = icc; return g


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "results/assurance"; t0 = time.time(); ms = list(factories())
    if "reset" not in sys.argv[2:]:                                  # add "reset" to repeat only Study 9c and 9d
     r = Parallel(n_jobs=-1)(delayed(transport)(b, d, m, s) for b in SETS for d in ("Germany to US", "US to Germany") for m in ms for s in range(50))
     f = pd.DataFrame([x for q in r for x in q]); f.to_csv(f"{out}/study9b_transport.csv.gz", index=False)
     f.groupby(["birads", "direction", "source", "rule", "margin", "model"])[["n_cal", "n_pos", "n_neg", "missed", "sens", "spec", "auc", "D", "levels"]].mean().reset_index().to_csv(f"{out}/table_study9b.csv", index=False)
    pd.concat(Parallel(n_jobs=-1)(delayed(reset)(b, m) for b in SETS for m in ms)).to_csv(f"{out}/table_study9c.csv", index=False)
    images().to_csv(f"{out}/table_study9d.csv", index=False); print("study9", round(time.time() - t0), "s")
