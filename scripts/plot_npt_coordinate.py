"""Plot exact orbit counts from the B evidence; labels use the (1448/23)^n scale."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(rows, output):
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.2), sharex=True, layout="constrained")
    for ax, row, color in zip(axes, rows, ("#305981", "#007565"), strict=True):
        n = row["n"]
        counts = row["unordered_by_minimum_scaled"]
        if sum(counts.values()) != row["unordered_pairs"]:
            raise ValueError("Incomplete coordinate projection distribution")
        labels = [f"{int(k)/23**n:.4f}" for k in counts]
        pct = 100*np.asarray(list(counts.values())) / row["unordered_pairs"]
        y = np.arange(len(labels))
        ax.hlines(y, 1e-5, pct, color=color, alpha=.45, linewidth=1.5)
        ax.scatter(pct, y, c=color, s=33, zorder=3)
        ax.set_yticks(y, labels)
        ax.set(xscale="log", xlim=(1e-5, 100), ylim=(-.6,len(y)-.4),
               title=f"{n} copies   ·   {row['unordered_pairs']:,} filter pairs")
        ax.set_xticks([1e-5, 1e-3, .1, 10, 100], ["0.00001", "0.001", "0.1", "10", "100"])
        ax.grid(axis="x", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="both", labelsize=9)
    fig.suptitle("Partial transpose after rank-two coordinate projections", fontsize=14)
    fig.supxlabel("Share of filter pairs (%)", fontsize=11)
    fig.supylabel(r"Smallest eigenvalue in units of $(23/1448)^n$", fontsize=11)
    for ext in ("pdf","png"):
        fig.savefig(output / f"npt_coordinate_spectrum.{ext}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    output = Path(__file__).resolve().parents[1] / "results"
    rows = json.loads((output/"npt_b_evidence.json").read_bytes())["full_alphabet_coordinate_PT"]
    plot(rows, output)
