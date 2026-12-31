"""Draws the paper's figures from results/assurance/*.csv (run analyse.py first)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import logging; logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from scipy import stats
from assurance.rules import allowed_misses, assurance_probability, attainment_distribution
OUT = sys.argv[1] if len(sys.argv) > 1 else "results/assurance"
FIG = f"{OUT}/figures"; os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 9,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 8, "legend.frameon": False, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight", "axes.titlelocation": "left"})
COL = {"empirical": "#B5522B", "conformal": "#7A7A7A", "assured": "#1B5E8C"}
MK = {"empirical": "s", "conformal": "^", "assured": "o"}; LS = {"empirical": "-", "conformal": (0, (4, 2)), "assured": "-"}
NAME = {"empirical": "Empirical", "conformal": "Conformal", "assured": "Assured"}
DS = {"wdbc": "WDBC", "original": "Original Wisconsin", "mammographic": "Mammographic mass"}
SRC = {"resubstitution": "Training\nscores", "split": "Held-out\n40%", "cross-fitted": "Cross-\nfitted"}
FIGS = {}


def letter(ax, l, dx=-.16): ax.text(dx, 1.06, l, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom")
def save(fig, name): fig.savefig(f"{FIG}/{name}.png"); FIGS[name] = fig


def fig1():
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.9), layout="constrained")
    for r in ("empirical", "conformal", "assured"):
        ns = [n for n in range(20, 601) if allowed_misses(n, .95, r) is not None]
        ax[0].plot(ns, [100 * (1 - assurance_probability(n, allowed_misses(n, .95, r), .95)) for n in ns], color=COL[r], lw=1.3 if r != "conformal" else 1, ls=LS[r])
    ax[0].axvline(59, color="#444", lw=.7, ls=":"); ax[0].text(66, 84, "59: fewest cancers\nfor an assured rule", fontsize=7.5, color="#444", va="center")
    ax[0].set(xlabel="Cancers used to set the threshold", ylabel="Chance that true sensitivity\nis below 95% (%)", ylim=(-2, 92), xlim=(0, 610))
    for r, y in (("empirical", 60), ("conformal", 27), ("assured", 9)):
        ax[0].text(604, y, NAME[r], color=COL[r] if r != "conformal" else "#5A5A5A", ha="right", fontsize=8.5)
    x = np.linspace(.84, 1, 800)
    for r in ("empirical", "assured"):
        k = allowed_misses(100, .95, r); y = attainment_distribution(100, k).pdf(x)
        ax[1].plot(100 * x, y / 100, color=COL[r], lw=1.6, ls="-" if r == "empirical" else (0, (5, 1.5)))
        m = x < .95; ax[1].fill_between(100 * x[m], y[m] / 100, color=COL[r], alpha=.25, lw=0)
    ax[1].axvline(95, color="#444", lw=.7, ls=":")
    ax[1].text(91.9, .235, "Empirical\n(5 misses allowed)", color=COL["empirical"], ha="right", fontsize=8.5)
    ax[1].text(94.6, .32, "Assured\n(1 miss allowed)", color=COL["assured"], ha="right", fontsize=8.5)
    ax[1].set(xlabel="True sensitivity in new patients (%)", ylabel="Density", ylim=(0, None), xlim=(84, 100.2))
    letter(ax[0], "a"); letter(ax[1], "b"); save(fig, "fig1_theory")


def fig2():
    t = pd.read_csv(f"{OUT}/table_study1.csv"); t = t[t.target == .95]
    fig, axs = plt.subplots(2, 3, figsize=(7.0, 4.3), sharex=True, layout="constrained")
    for j, d in enumerate(DS):
        for i, y in enumerate(("sens", "spec")):
            ax = axs[i, j]
            for q, r in enumerate(("empirical", "conformal", "assured")):
                g = t[(t.dataset == d) & (t.rule == r)].set_index("source").loc[list(SRC)]
                ax.plot(np.arange(3) + (q - 1) * .2, 100 * g[y], MK[r], color=COL[r], ms=5.5, label=NAME[r])
            ax.set_xticks(range(3), SRC.values()); ax.set_xlim(-.45, 2.45); ax.grid(axis="y", alpha=.25, lw=.5)
            if i == 0: ax.axhline(95, color="#444", lw=.8, ls=":"); ax.set_ylim(85, 100.3); ax.set_title(DS[d])
            else: ax.set_ylim(0, 104)
            if j: ax.tick_params(labelleft=False)
    axs[0, 0].set_ylabel("Mean test sensitivity (%)"); axs[1, 0].set_ylabel("Mean test specificity (%)"); fig.supxlabel("Scores used to set the threshold", fontsize=9)
    h, l = axs[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="outside upper center", ncols=3)
    letter(axs[0, 0], "a", -.3); letter(axs[1, 0], "b", -.3); save(fig, "fig2_real")


def fig3():
    t = pd.read_csv(f"{OUT}/table_study2.csv"); t = t[t.target == .95]
    fig, axs = plt.subplots(2, 3, figsize=(7.0, 4.6), sharex=True, layout="constrained")
    series = [("resubstitution", "assured", "#8E6BA8", "D", ":", "Assured, training scores"), ("cross-fitted", "empirical", COL["empirical"], "s", "-", "Empirical, cross-fitted"),
              ("split", "assured", "#5BA3C6", "v", (0, (4, 2)), "Assured, held-out"), ("cross-fitted", "assured", COL["assured"], "o", "-", "Assured, cross-fitted")]
    for j, d in enumerate(DS):
        for i, y in enumerate(("fail", "spec")):
            ax = axs[i, j]
            for src, r, c, mk, ls, lab in series:
                g = t[(t.dataset == d) & (t.source == src) & (t.rule == r)].groupby("size")[y]
                m, lo, hi = g.mean(), g.min(), g.max()
                if i == 1 and src == "resubstitution": continue
                ax.fill_between(m.index, 100 * lo, 100 * hi, color=c, alpha=.15, lw=0); ax.plot(m.index, 100 * m, color=c, marker=mk, ms=4, lw=1.3, ls=ls, label=lab)
            ax.set_xscale("log"); ax.set_xticks([30, 60, 150, 300, 600, 1200], ["30", "60", "150", "300", "600", "1.2k"]); ax.minorticks_off(); ax.grid(axis="y", alpha=.25, lw=.5); ax.set_ylim(-3, 103)
            if i == 0: ax.axhline(5, color="#444", lw=.8, ls=":"); ax.set_title(DS[d])
            if j: ax.tick_params(labelleft=False)
    axs[0, 0].set_ylabel("Runs with true sensitivity\nbelow 95% (%)"); axs[1, 0].set_ylabel("True specificity (%)"); fig.supxlabel("Cancers in the development data (log scale)", fontsize=9)
    h, l = axs[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="outside upper center", ncols=2)
    letter(axs[0, 0], "a", -.32); letter(axs[1, 0], "b", -.32); save(fig, "fig3_simulation")


def fig4():
    t = pd.read_csv(f"{OUT}/table_lr_vs_models.csv"); order = ["SVM-RBF", "RF", "MLP", "GB", "kNN", "DNN"]
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.5), sharey=True, layout="constrained")
    for ax, d in zip(axs, DS):
        g = t[t.dataset == d].set_index("model").reindex([m for m in order if m in set(t.model)])
        y = np.arange(len(g))[::-1]
        ax.errorbar(100 * g["diff"], y, xerr=100 * np.vstack([g["diff"] - g.lo, g.hi - g["diff"]]), fmt="o", color=COL["assured"], ms=4.5, lw=1.2, capsize=2)
        ax.axvline(0, color="#444", lw=.8, ls=":"); ax.set_yticks(y, [{"SVM-RBF": "SVM", "DNN": "Deep network"}.get(m, m) for m in g.index]); ax.set_title(DS[d]); ax.grid(axis="x", alpha=.25, lw=.5); ax.margins(y=.12)
    fig.supxlabel("Specificity of logistic regression minus other model (points, corrected 95% CI)", fontsize=9)
    save(fig, "fig4_models")


def fig5():
    t = pd.read_csv(f"{OUT}/table_study3.csv"); p = pd.read_csv(f"{OUT}/table_pairs.csv"); p = p[p.b.notna() & (p.b != "")]
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.9), layout="constrained")
    mets = {"acc": "Accuracy", "auc": "ROC-AUC", "spec95": "Specificity at\n95% sensitivity"}; mk = {"wdbc": "o", "original": "s", "mammographic": "^"}; col = {"wdbc": "#1B5E8C", "original": "#B5522B", "mammographic": "#4C7A3D"}
    for q, d in enumerate(DS):
        g = t[t.dataset == d].set_index("metric").loc[list(mets)]; x = np.arange(3) + (q - 1) * .24
        ax[0].vlines(x, 100 * g.chance, 100 * g.agreement, color=col[d], lw=1); ax[0].plot(x, 100 * g.agreement, mk[d], color=col[d], ms=6, label=DS[d]); ax[0].plot(x, 100 * g.chance, "_", color="#444", ms=9, mew=1.5, label="Expected by chance" if q == 2 else None)
    ax[0].set_xticks(range(3), mets.values()); ax[0].set(ylabel="Halves that agree on\nthe best model (%)", ylim=(0, 105)); ax[0].grid(axis="y", alpha=.25, lw=.5)
    for q, d in enumerate(DS):
        g = p[p.dataset == d].sort_values("n_needed"); n = g.n_needed.clip(upper=1e6)
        ax[1].plot(n, np.full(len(g), 2 - q) + np.linspace(-.22, .22, len(g)), mk[d], color=col[d], ms=4.5); ax[1].plot([g.n_have.iloc[0]] * 2, [2 - q - .34, 2 - q + .34], color="#222", lw=2)
    ax[1].set_xscale("log"); ax[1].set_yticks([2, 1, 0], [s.replace(" ", "\n") for s in DS.values()]); ax[1].set_xticks([1e3, 1e4, 1e5, 1e6], ["1k", "10k", "100k", "1M or\nmore"]); ax[1].set_xlabel("Patients needed to separate two models (80% power)"); ax[1].grid(axis="x", alpha=.25, lw=.5)
    h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="outside upper center", ncols=4, columnspacing=1.2)
    letter(ax[0], "a", -.2); letter(ax[1], "b", -.24); save(fig, "fig5_ranking")


def fig6():
    """Change in patients: failure and specificity for the margin rule and for a threshold reset on local cancers."""
    t = pd.read_csv(f"{OUT}/table_study6.csv"); t = t[(t["size"] == 600) & (t.model == "LR")]; sty = {0.: ("#1B5E8C", "o", "No change"), .05: ("#7A7A7A", "s", "5% shift"), .10: ("#B5522B", "^", "10% shift")}
    X = [("margin", v) for v in (0, .01, .02, .03, .04)] + [("local", v) for v in (60, 100, 150, 300)]; x = [0, 1, 2, 3, 4, 5.6, 6.6, 7.6, 8.6]
    fig, axs = plt.subplots(2, 3, figsize=(7.0, 4.3), sharex=True, sharey="row", layout="constrained")
    for j, d in enumerate(DS):
        for s, (c, m, l) in sty.items():
            g = t[(t.dataset == d) & (t["shift"].round(3) == s)]; g = g.assign(value=g.value.round(3)).set_index(["strategy", "value"])
            for i, col in enumerate(("fail", "spec")):
                y = np.array([100 * g.loc[(k, round(float(v), 3)), col] for k, v in X])
                if i and s: continue
                for a, b in ((0, 5), (5, 9)): axs[i, j].plot(x[a:b], y[a:b], m + "-", color=c, ms=4, lw=1.2, label=l if (a, i, j) == (0, 0, 0) else None)
        axs[0, j].axhline(5, color="#444", lw=.8, ls=":"); axs[0, j].set_title(DS[d]); axs[1, j].set_xticks(x, ["0", "1", "2", "3", "4", "60", "100", "150", "300"])
        for i in (0, 1): axs[i, j].axvline(4.8, color="#CCC", lw=.8); axs[i, j].grid(axis="y", alpha=.25, lw=.5); axs[i, j].set_ylim(-4, 104)
        axs[1, j].text(2, -27, "Margin (points)", ha="center", fontsize=8, clip_on=False); axs[1, j].text(7.1, -27, "Local cancers", ha="center", fontsize=8, clip_on=False)
    axs[0, 0].set_ylabel("Runs with true sensitivity\nbelow 95% (%)"); axs[1, 0].set_ylabel("True specificity (%)"); axs[1, 0].set_xlabel(" \n", fontsize=8)
    h, l = axs[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="outside upper center", ncols=3)
    letter(axs[0, 0], "a", -.3); letter(axs[1, 0], "b", -.3); save(fig, "fig6_shift")


def fig7():
    """Audit of published studies."""
    b = pd.read_csv(f"{OUT}/table_study8.csv"); t = pd.read_csv(f"{OUT}/table_study8_targets.csv"); fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.1), layout="constrained", width_ratios=[1.35, 1])
    ok = (b.sens >= .9) & (b.lower95 >= .9); hi = (b.sens >= .9) & ~ok; lo = b.sens < .9
    for q, c, m, l in ((lo, "#9A9A9A", "o", "Below 90%"), (hi, "#B5522B", "s", "90% or more, limit below 90%"), (ok, "#1B5E8C", "^", "90% or more, limit at least 90%")):
        ax[0].errorbar(b.n_cancers[q], 100 * b.sens[q], yerr=[100 * (b.sens - b.lower95)[q], np.zeros(q.sum())], fmt=m, color=c, ms=4.5, lw=.9, label=l)
    ax[0].axvline(59, color="#444", lw=.8, ls=":"); ax[0].text(62, 14, "59 cancers", fontsize=8, color="#444"); ax[0].set_xscale("log"); ax[0].set_xticks([5, 10, 30, 100, 300, 1000], ["5", "10", "30", "100", "300", "1,000"]); ax[0].minorticks_off()
    ax[0].set(xlabel="Cancers in the evaluation set", ylabel="Reported sensitivity and\none-sided 95% lower limit (%)", ylim=(8, 103)); ax[0].grid(axis="y", alpha=.25, lw=.5); ax[0].legend(loc="lower left", fontsize=7, handletextpad=.3, bbox_to_anchor=(-.02, 1.0), ncols=1, labelspacing=.25)
    t = t.sort_values(["first_author", "test_set", "target"], ascending=[True, True, False]).reset_index(drop=True); y = np.arange(len(t))[::-1]
    ax[1].hlines(y, 100 * t.sens, 100 * t.target, color="#BBB", lw=1.4); ax[1].plot(100 * t.target, y, "|", color="#222", ms=9, mew=1.8, label="Target"); ax[1].plot(100 * t.sens, y, "o", color="#B5522B", ms=5, label="Reached in test patients")
    ax[1].set_yticks(y, [f"{a}, {s} ({n})" for a, s, n in zip(t.first_author, t.test_set, t.n_cancers)]); ax[1].tick_params(axis="y", labelsize=7); ax[1].set_xlabel("Sensitivity (%)"); ax[1].set_xlim(66, 102); ax[1].grid(axis="x", alpha=.25, lw=.5)
    ax[1].legend(loc="lower center", bbox_to_anchor=(.35, 1.0), ncols=2, fontsize=7.5, handletextpad=.2, columnspacing=.8)
    letter(ax[0], "a", -.2); letter(ax[1], "b", -.75); save(fig, "fig7_audit")


def fig8():
    """Two US datasets: repeated splits (Study 9a), same layout as Figure 2."""
    t = pd.read_csv(f"{OUT}/table_study9a.csv"); t = t[t.target == .95]; T = {"cbis-mass": "US masses (CBIS-DDSM)", "cbis-calc": "US calcifications (CBIS-DDSM)"}
    fig, axs = plt.subplots(2, 2, figsize=(5.6, 4.1), sharex=True, sharey="row", layout="constrained")
    for j, d in enumerate(T):
        for i, c in enumerate(("sens", "spec")):
            for q, r in enumerate(("empirical", "conformal", "assured")):
                g = t[(t.dataset == d) & (t.rule == r)].set_index("source").loc[list(SRC)]
                axs[i, j].plot(np.arange(3) + (q - 1) * .22, 100 * g[c], MK[r], color=COL[r], ms=5.5, label=NAME[r] if (i, j) == (0, 0) else None)
            axs[i, j].grid(axis="y", alpha=.25, lw=.5); axs[i, j].set_xticks(range(3), SRC.values())
        axs[0, j].set_title(T[d]); axs[0, j].axhline(95, color="#444", lw=.8, ls=":")
    axs[0, 0].set_ylabel("Mean test sensitivity (%)"); axs[1, 0].set_ylabel("Mean test specificity (%)"); axs[1, 0].set_ylim(-3, 103); fig.supxlabel("Scores used to set the threshold", fontsize=9)
    h, l = axs[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="outside upper center", ncols=3); letter(axs[0, 0], "a", -.2); letter(axs[1, 0], "b", -.2); save(fig, "fig8_us_splits")


def fig9():
    """Another country: transport of model and threshold, and local reset on real cancers."""
    t = pd.read_csv(f"{OUT}/table_study9b.csv"); t = t[(t.birads == "yes") & (t.source == "cross-fitted")]; c = pd.read_csv(f"{OUT}/table_study9c.csv"); c = c[c.birads == "yes"]
    ms = ["LR", "SVM-RBF", "kNN", "RF", "GB", "MLP"]; lab = ["LR", "SVM", "kNN", "RF", "GB", "MLP"]; fig, axs = plt.subplots(2, 3, figsize=(7.0, 4.4), layout="constrained")
    for j, d in enumerate(("Germany to US", "US to Germany")):
        for i, col in enumerate(("sens", "spec")):
            for q, r in enumerate(("empirical", "assured")):
                g = t[(t.direction == d) & (t.rule == r) & (t.margin == 0)].set_index("model").loc[ms]
                axs[i, j].plot(np.arange(6) + (q - .5) * .26, 100 * g[col], MK[r], color=COL[r], ms=5.5, label=NAME[r] + " rule" if (i, j) == (0, 0) else None)
            axs[i, j].set_xticks(range(6), lab, fontsize=7); axs[i, j].grid(axis="y", alpha=.25, lw=.5); axs[i, j].set_ylim((84, 101) if i == 0 else (-3, 103))
        axs[0, j].axhline(95, color="#444", lw=.8, ls=":"); axs[0, j].set_title(d)
    for r in ("empirical", "assured"):
        g = c[c.rule == r].groupby("n_local")[["short", "expected", "spec"]].mean(); x = np.arange(len(g))
        axs[0, 2].plot(x, 100 * g.short, MK[r] + "-", color=COL[r], ms=5, lw=1.2, label="Observed" if r == "assured" else None); axs[0, 2].plot(x, 100 * g.expected, "_", color="#222", ms=11, mew=1.6, label="Theory" if r == "assured" else None); axs[1, 2].plot(x, 100 * g.spec, MK[r] + "-", color=COL[r], ms=5, lw=1.2)
    for i in (0, 1): axs[i, 2].set_xticks(x, g.index); axs[i, 2].grid(axis="y", alpha=.25, lw=.5)
    axs[0, 2].set_title("Reset on US cancers"); axs[0, 2].set_ylim(-2, 75); axs[1, 2].set_ylim(-3, 103); axs[1, 2].set_xlabel("US cancers used"); axs[0, 2].set_ylabel("Draws below 95% (%)"); axs[1, 2].set_ylabel("Specificity (%)"); axs[0, 0].set_ylabel("Sensitivity (%)"); axs[1, 0].set_ylabel("Specificity (%)")
    h, l = axs[0, 0].get_legend_handles_labels(); h2, l2 = axs[0, 2].get_legend_handles_labels(); fig.legend(h + h2[1:], l + ["Theory (upper right panel)"], loc="outside upper center", ncols=3)
    for ax, z in ((axs[0, 0], "a"), (axs[0, 2], "b")): letter(ax, z, -.28)
    save(fig, "fig9_other_country")


def fig10():
    """Study 10: change in accuracy and in specificity against fixed logistic regression."""
    t = pd.read_csv(f"{OUT}/table_study10.csv"); N = {**DS, "cbis-mass": "US masses", "cbis-calc": "US calcifications"}; ms = [m for m in t.model.unique() if m != "LR fixed"]
    fig, axs = plt.subplots(2, 5, figsize=(7.2, 4.2), sharey=True, layout="constrained")
    for j, d in enumerate(N):
        g = t[t.dataset == d].set_index("model").loc[ms]; y = np.arange(len(ms))[::-1]
        for i, c in enumerate(("acc", "spec")):
            e = 100 * np.vstack([g[f"d_{c}"] - g[f"d_{c}_lo"], g[f"d_{c}_hi"] - g[f"d_{c}"]]); sig = (g[f"holm_{c}"] < .05).to_numpy()
            axs[i, j].errorbar(100 * g[f"d_{c}"], y, xerr=e, fmt="none", ecolor="#8AA9BF", lw=1.2); axs[i, j].plot(100 * g[f"d_{c}"][~sig], y[~sig], "o", mfc="white", mec=COL["assured"], ms=5); axs[i, j].plot(100 * g[f"d_{c}"][sig], y[sig], "o", color=COL["assured"], ms=5)
            axs[i, j].axvline(0, color="#444", lw=.8, ls=":"); axs[i, j].grid(axis="x", alpha=.25, lw=.5); axs[i, j].margins(y=.1)
        axs[0, j].set_title(N[d].replace("Original ", "Original\n").replace("Mammographic ", "Mammographic\n").replace("US ", "US\n") if d != "wdbc" else "WDBC\n", fontsize=8); axs[0, j].set_yticks(y, ms)
    axs[0, 2].set_xlabel("Change in accuracy (points)"); axs[1, 2].set_xlabel("Change in specificity at the assured 95% threshold (points)"); letter(axs[0, 0], "a", -.75); letter(axs[1, 0], "b", -.75); save(fig, "fig10_accuracy")


def fig11():
    """Study 17: breast ultrasound images from Brazil."""
    a = pd.read_csv(f"{OUT}/table_study17a.csv"); c = pd.read_csv(f"{OUT}/table_study17c.csv"); ms = ["LR", "SVM-RBF", "kNN", "RF", "GB", "MLP"]; lab = ["LR", "SVM", "kNN", "RF", "GB", "MLP"]
    fig, axs = plt.subplots(2, 3, figsize=(7.0, 4.5), layout="constrained", width_ratios=(1, 1.35, 1.35)); m = a.groupby(["source", "rule"])[["sens", "spec"]].mean()
    for i, col in enumerate(("sens", "spec")):
        for q, r in enumerate(("empirical", "conformal", "assured")):
            axs[i, 0].plot(np.arange(3) + (q - 1) * .22, [100 * m.loc[(k, r), col] for k in SRC], MK[r], color=COL[r], ms=5.5, label=NAME[r] + " rule" if i == 0 else None)
        axs[i, 0].set_xticks(range(3), SRC.values()); axs[i, 0].set_ylabel(("Sensitivity (%)", "Specificity (%)")[i])
    g = a[a.rule == "assured"]; D = (("cross-fitted", "Refitted model", "D", "#1B5E8C"), ("cross-fitted, fold average", "Average of folds", "o", "#4E8F6B"), ("cross-fitted, any fold", "Any fold", "v", "#8A6BA8"))
    for q, (k, n, mk, co) in enumerate(D):
        h = g[g.source == k].set_index("model").loc[ms]; axs[0, 1].plot(np.arange(6) + (q - 1) * .24, 100 * h.short, mk, color=co, ms=5, label=n); axs[1, 1].plot(np.arange(6) + (q - 1) * .24, 100 * h.spec, mk, color=co, ms=5)
    axs[0, 1].plot(range(6), 100 * g[g.source == "cross-fitted"].set_index("model").loc[ms].expected, "_", color="#222", ms=17, mew=1.4, label="Theory"); axs[0, 1].set_ylabel("Test sets below 95% (%)"); axs[1, 1].set_ylabel("Specificity (%)")
    c = c[(c.rule == "assured") & (c.deployed == "fold average")]
    for q, (d, mk) in enumerate(zip(sorted(c.scanner.unique()), ("P", "X", "^"))):
        h = c[c.scanner == d].set_index("model").loc[ms]
        for i, col in enumerate(("sens", "spec")): axs[i, 2].plot(np.arange(6) + (q - .5) * .26, 100 * h[col], mk, color=("#8A6500", "#444444", "#7A7A7A")[q], ms=6, label=f"Moved to {d}" if i == 0 else None)
    for i in (0, 1):
        for j in (1, 2): axs[i, j].set_xticks(range(6), lab, fontsize=7)
        for j in range(3): axs[i, j].grid(axis="y", alpha=.25, lw=.5)
        axs[1, i + 1].set_ylim(0, 100)
    axs[1, 0].set_ylim(0, 103); axs[0, 1].set_ylim(-1, 14); axs[0, 1].set_yticks(range(0, 15, 2)); axs[0, 2].set_ylim(94.6, 100.4); axs[0, 0].axhline(95, color="#444", lw=.8, ls=":"); axs[0, 2].axhline(95, color="#444", lw=.8, ls=":"); axs[0, 2].set_ylabel("Sensitivity (%)"); axs[1, 2].set_ylabel("Specificity (%)")
    axs[0, 0].set_title("Score source"); axs[0, 1].set_title("Assured rule, by classifier"); axs[0, 2].set_title("Another scanner")
    H = [ax.get_legend_handles_labels() for ax in axs[0]]; fig.legend([x for h, _ in H for x in h], [x for _, l in H for x in l], loc="outside upper center", ncols=5, fontsize=7.5, columnspacing=1.2, handletextpad=.4)
    for ax, z in zip(axs[0], "abc"): letter(ax, z, -.2)
    save(fig, "fig11_ultrasound")


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, fig9, fig10, fig11): f()
    print("figures written to", FIG)
