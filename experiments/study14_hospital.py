"""Study 14 (for data from the authors' own hospital). Fill data_kit/hospital_template.csv: one row per patient, no names or hospital numbers.
birads 1-6; shape 1 round, 2 oval, 3 lobular, 4 irregular; margin 1 circumscribed, 2 microlobulated, 3 obscured, 4 ill-defined, 5 spiculated;
density of the mass 1 high, 2 iso, 3 low, 4 fat-containing; malignant 1 or 0 from pathology. Leave unknown cells empty.
Usage: python experiments/study14_hospital.py my_hospital.csv"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from assurance.data import MAMMO_COLUMNS, mammographic_frame
from assurance.pipeline import factories, fit, oof_scores, score
from assurance.rules import RULES, allowed_misses, min_positives, select_threshold, shift_distance


def run(path):
    h = pd.read_csv(path); assert h.patient_code.is_unique, "one row per patient, please"; assert set(h.malignant.unique()) <= {0, 1}
    for c, hi in (("birads", 6), ("shape", 4), ("margin", 5), ("density", 4)): assert h[c].dropna().between(0, hi).all(), f"{c} has values outside its range"
    g = mammographic_frame(); cols = MAMMO_COLUMNS[1:5]; y = h.malignant.to_numpy(); n = int(y.sum()); rows = []; print(len(h), "patients,", n, "cancers;", "enough" if n >= 59 else f"at least {min_positives(.95) - n} more cancers needed", "to assure 95% locally")
    for m, f in factories().items():
        G, yg = g[cols].to_numpy(float), g.malignant.to_numpy(int); st = score(fit(f, G, yg), h[cols].to_numpy(float)); cp = oof_scores(f, G, yg)[yg == 1]
        for rule in RULES:
            t = select_threshold(cp, .95, rule); d = int((st[y == 1] >= t).sum()); k = allowed_misses(n, .95, rule) if n else None; u = select_threshold(st[y == 1], .95, rule) if n else np.nan
            rows.append(dict(model=m, rule=rule, auc=roc_auc_score(y, st), detected=d, cancers=n, sensitivity=d / n, lower95=stats.beta.ppf(.05, d, n - d + 1) if d else 0., specificity=(st[y == 0] < t).mean(), D=shift_distance(cp, st[y == 1]), reset_possible=k is not None, reset_specificity=(st[y == 0] < u).mean()))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    f = run(sys.argv[1]); f.to_csv("results/assurance/table_study14.csv", index=False); print(f.round(3).to_string(index=False))
