"""Study 8: summary of the audit of published studies (extraction sheet: data/study8_audit.csv)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from scipy import stats
from assurance.rules import assurance_probability
a = pd.read_csv("data/study8_audit.csv"); a = a[a.included == "yes"].copy()
b = a[a.n_cancers.notna() & a.detected.notna()].copy()
low = lambda n, d: stats.beta.ppf(.05, d, n - d + 1)
b["sens"] = b.detected / b.n_cancers; b["lower95"] = low(b.n_cancers, b.detected)
b["confidence_90"] = [assurance_probability(int(n), int(n - d), .90) if d else 0. for n, d in zip(b.n_cancers, b.detected)]
hi = b[b.sens >= .90]; t = pd.read_csv("data/study8_targets.csv"); t["sens"] = t.detected / t.n_cancers; t["lower95"] = low(t.n_cancers, t.detected); t["reached"] = t.sens >= t.target
out = "results/assurance"; b.to_csv(f"{out}/table_study8.csv", index=False); t.to_csv(f"{out}/table_study8_targets.csv", index=False)
n = a.n_cancers.dropna()
S = dict(included=len(a), full_text=int((a.source_read != "abstract only").sum()), n_reported=int(a.n_cancers.notna().sum()), n_reported_fulltext=int((a.n_cancers.notna() & (a.source_read != "abstract only")).sum()),
         n_ge59=int((n >= 59).sum()), n_median=float(n.median()), n_q1=float(n.quantile(.25)), n_q3=float(n.quantile(.75)), second_pass={k: int(v) for k, v in a.second_pass.value_counts().items()}, interval=int((a.interval_reported == "yes").sum()),
         threshold={k: int(v) for k, v in a.threshold.value_counts().items()}, evaluation={k: int(v) for k, v in a.evaluation.value_counts().items()},
         threshold_fulltext={k: int(v) for k, v in a[a.source_read != 'abstract only'].threshold.value_counts().items()}, computable=len(b), claims90=len(hi), claims90_reported=int((pd.concat([a.sensitivity_reported, b.sens], axis=1).max(axis=1) >= .90).sum()), claims90_supported=int((hi.lower95 >= .90).sum()), gap_median=float((b.sens - b.lower95).median()), claims90_lower_median=float(hi.lower95.median()))
json.dump(S, open(f"{out}/study8.json", "w"), indent=1); print(json.dumps(S, indent=1)); print(hi[["first_author", "n_cancers", "detected", "sens", "lower95"]].round(3).to_string()); print(t.round(3).to_string())
