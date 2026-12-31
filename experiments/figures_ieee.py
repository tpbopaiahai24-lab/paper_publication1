"""The four figures of the journal version as vector files at their printed width (IEEE two columns, 7.16 in), so that text prints at 7.5 points or more."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from experiments import figures as F
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5})
OUT = sys.argv[1] if len(sys.argv) > 1 else "results/assurance/figures/ieee"; os.makedirs(OUT, exist_ok=True)
HEIGHT = {"fig1_theory": 2.15, "fig3_simulation": 3.5, "fig7_audit": 2.5, "fig9_other_country": 3.35}


def save(fig, name):
    F.FIGS[name] = fig
    if name in HEIGHT: fig.set_size_inches(7.16, HEIGHT[name]); fig.savefig(f"{OUT}/{name}.pdf", bbox_inches=None); fig.savefig(f"{OUT}/{name}.png", dpi=200, bbox_inches=None)


F.DS["mammographic"] = "German masses"; F.save = save
for f in (F.fig1, F.fig3, F.fig7, F.fig9): f()
