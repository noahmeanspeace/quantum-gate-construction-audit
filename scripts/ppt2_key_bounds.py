"""Plot the two analytic constraints at the uniform secret-bit gap."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np


def plot_bounds(output):
    eta = np.linspace(0, 0.4, 501)
    e = eta/2
    upper = np.sqrt(e*(1-e))+e
    lower = (1-eta)/2
    with plt.rc_context({"pdf.fonttype": 42, "font.size": 10}):
        fig, ax = plt.subplots(figsize=(6.5, 3.8), layout="constrained")
        ax.fill_between(eta, upper, lower, where=eta <= .2, color="#e8edf3", label="Incompatible bounds")
        ax.plot(eta, lower, color="#184f79", label=r"Privacy requires $f\geq(1-\eta)/2$")
        ax.plot(eta, upper, color="#973b24", linestyle="--",
                label=r"Coherence requires $f\leq\sqrt{(\eta/2)(1-\eta/2)}+\eta/2$")
        ax.scatter([.2], [.4], color="#222222", zorder=3)
        ax.annotate(r"$(1/5,\,2/5)$", (.2,.4), xytext=(-9,17), ha="right", textcoords="offset points")
        ax.set(xlim=(0,.4), ylim=(0,.65), xlabel=r"Unhalved ideal-bit trace-norm error $\eta$",
               ylabel=r"Integrated root fidelity $f$")
        ax.legend(loc="lower right", frameon=False, fontsize=8)
        ax.spines[["top","right"]].set_visible(False)
        for fmt in ("pdf","png"):
            fig.savefig(output.with_suffix("."+fmt), dpi=190)
        plt.close(fig)


if __name__ == "__main__":
    plot_bounds(Path(__file__).resolve().parents[1]/"results/ppt2_key_bounds")
