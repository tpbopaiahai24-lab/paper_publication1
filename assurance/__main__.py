"""Command line tool.

python -m assurance plan --target 0.95                      how many cancers are needed
python -m assurance check --positives 100 --missed 5        what an observed sensitivity really assures
python -m assurance threshold scores.csv --target 0.95      threshold from a CSV with columns score,label (1 = cancer)
Add --margin 0.02 to plan or threshold to allow for a loss of up to 2 points in new patients.
"""
import argparse

from .rules import allowed_misses, assurance_probability, attainment_distribution, min_positives, select_threshold


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m assurance", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "check", "threshold"):
        q = sub.add_parser(name)
        q.add_argument("--target", type=float, default=.95); q.add_argument("--confidence", type=float, default=.95)
        if name != "check":
            q.add_argument("--margin", type=float, default=0.0, help="largest loss of sensitivity expected from a change in patients, e.g. 0.02")
        if name == "check":
            q.add_argument("--positives", type=int, required=True); q.add_argument("--missed", type=int, required=True)
        if name == "threshold":
            q.add_argument("csv"); q.add_argument("--rule", choices=("empirical", "conformal", "assured"), default="assured")
    a = p.parse_args(argv); d = 1 - a.confidence
    if getattr(a, "margin", 0) and a.target + a.margin >= 1 - 1e-12:
        p.error("target plus margin must stay below 1: no number of cancers can assure it")
    if a.cmd == "plan":
        print(f"Calibration cancers needed to assure sensitivity >= {a.target:.0%} with {a.confidence:.0%} confidence" + (f", allowing a loss of {a.margin:.1%}" if a.margin else ""))
        for k in range(6):
            print(f"  {k} missed allowed: {min_positives(a.target, d, k, a.margin)}")
    elif a.cmd == "check":
        if not 0 <= a.missed < a.positives:
            p.error("--missed must be at least 0 and less than --positives")
        dist = attainment_distribution(a.positives, a.missed)
        print(f"Observed sensitivity: {1 - a.missed / a.positives:.1%}")
        print(f"Confidence that true sensitivity is at least {a.target:.0%}: {assurance_probability(a.positives, a.missed, a.target):.1%}")
        print(f"True sensitivity is at least {dist.ppf(d):.1%} with {a.confidence:.0%} confidence")
    else:
        import pandas as pd
        f = pd.read_csv(a.csv); s = f.loc[f["label"] == 1, "score"].to_numpy(float); n = len(s)
        k = allowed_misses(n, a.target, a.rule, d, a.margin)
        if k is None:
            print(f"Not possible with {n} cancers. At least {min_positives(a.target, d, 0, a.margin)} are needed for the assured rule."); return
        t = select_threshold(s, a.target, a.rule, d, a.margin); neg = f.loc[f["label"] == 0, "score"]
        print(f"Flag a patient when score >= {t:.6g}  ({k} of {n} calibration cancers may be missed)")
        print(f"Confidence that true sensitivity is at least {a.target:.0%}: {assurance_probability(n, k, a.target):.1%}")
        if len(neg): print(f"Specificity in these data: {(neg < t).mean():.1%}")
    print(("Assumes that new patients lower sensitivity by no more than the margin." if getattr(a, "margin", 0) else "Assumes future patients resemble the calibration patients.") + " Research use only.")


if __name__ == "__main__":
    main()
