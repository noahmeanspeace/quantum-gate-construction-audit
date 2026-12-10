"""Run from the audit directory with python -m scripts.search_copies."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.npt_copies import (copy_lower_bound, paired_frames, projected_pt_value,
                            projector_values)


def run_search():
    seed = 261134921
    rng = np.random.default_rng(seed)
    records = []
    summaries = []
    for n, letters in [(2, 8), (3, 3)]:
        dim = letters**n
        for rank in (1, 2):
            for trial in range(96):
                # Includes nearly coincident and orthogonal filters, aligned
                # Alice/Bob filters, and complex subspaces entangled across copies.
                angle = (0.03, 0.25, 0.75, np.pi/2)[trial % 4]
                a, ap = paired_frames(rng, dim, rank, angle)
                if (trial // 4) % 3 == 0:
                    b, bp = ap.conj(), a.conj()
                elif (trial // 4) % 3 == 1:
                    b, bp = a.copy(), ap.copy()
                else:
                    b, bp = paired_frames(rng, dim, rank, angle)
                k, p, ratio = projector_values((a, ap, b, bp), letters, n)
                if rank == 2:
                    x = (a @ b.conj().T) / np.sqrt(2)
                    pt = projected_pt_value(x, letters, n)
                else:
                    pt = None
                records.append(dict(n=n, letters=letters, rank=rank, trial=trial,
                                    angle=angle, ratio=ratio, k=k, p00=p[0],
                                    p01=p[1], p10=p[2], p11=p[3], pt=pt))
        subset = [r for r in records if r["n"] == n]
        summaries.append(dict(n=n, active_letters=letters, trials=len(subset),
                              max_ratio=max(r["ratio"] for r in subset),
                              exceeds_one=sum(r["ratio"] > 1+1e-12 for r in subset),
                              min_rank_two_pt=min(r["pt"] for r in subset if r["pt"] is not None),
                              exact_full_space_pt_lower_bound=str(copy_lower_bound(n))))
    return records, {"seed":seed, "state_scaling":"(1448/23)^n",
                     "absolute_detection_tolerance":1e-12, "runs":summaries}


def draw(records, dest):
    fig, ax = plt.subplots(figsize=(7.1, 4.2), layout="constrained")
    angles = sorted({r["angle"] for r in records})
    for n, marker in ((2, "o"), (3, "s")):
        values = [max(r["ratio"] for r in records if r["n"] == n and r["angle"] == angle)
                  for angle in angles]
        ax.plot(np.degrees(angles), values, marker=marker, label=f"{n} copies")
    ax.axhline(1, color="0.35", linestyle="--", linewidth=1, label="Eq. (4) upper bound")
    ax.set(xlabel="Principal angle between local filters (degrees)",
           ylabel="Largest sampled coherence / geometric mean",
           ylim=(-0.04, 1.09), xlim=(-2, 94))
    ax.legend(frameon=False)
    for ext in ("pdf", "png"):
        fig.savefig(dest / ("npt_projection_search."+ext), dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    dest = Path(__file__).resolve().parents[1] / "results"
    records, stats = run_search()
    with (dest / "npt_projection_search.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    (dest / "npt_projection_search.json").write_text(json.dumps(stats, indent=2)+"\n", encoding="utf-8")
    draw(records, dest)
    print(json.dumps(stats))
