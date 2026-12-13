"""Season-split decision value for the umbrella rule (Table IV, Fig. 4).

Reads b_evaluation/predictions.csv produced by run_b.py and reports, for the
validation (dry) and test (wet) blocks at h = 1, the total cost of four
policies under C = 2 (missed rainy day) and F = 1 (false alarm).

Drop this file into code/b_evaluation/ and run it from there:

    python season_value.py

It prints the numbers of Table IV and rewrites figures/decision_value.png.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

C, F = 2.0, 1.0
CUTOFF = 0.35
HERE = Path(__file__).resolve().parent
PRED = HERE / "predictions.csv"
FIG = HERE.parent / "d_figures" / "decision_value.png"

NAVY, TEAL, GREY, RUST = "#123f4e", "#0f7b6c", "#8d99a0", "#b4442f"


def load(path: Path) -> dict[str, list[dict]]:
    blocks: dict[str, list[dict]] = {}
    with path.open(newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            if int(float(row["h"])) != 1:
                continue
            blocks.setdefault(row["split"], []).append(
                {
                    "rain": int(float(row["rain"])),
                    "wet_today": int(float(row["wet_today"])),
                    "p_rf": float(row["p_RF"]),
                }
            )
    return {k: sorted(v, key=lambda r: (r["rain"], r["p_rf"])) for k, v in blocks.items()}


def cost(rows: list[dict], alerts: list[bool]) -> tuple[float, int, int, int]:
    miss = fa = 0
    for r, a in zip(rows, alerts):
        if a and not r["rain"]:
            fa += 1
        elif not a and r["rain"]:
            miss += 1
    return C * miss + F * fa, sum(alerts), miss, fa


def main() -> None:
    blocks = load(PRED)
    rows_out = {}
    for name, rows in blocks.items():
        n = len(rows)
        wet = sum(r["rain"] for r in rows)
        policies = {
            "always": [True] * n,
            "never": [False] * n,
            "persistence": [bool(r["wet_today"]) for r in rows],
            "forest_0.50": [r["p_rf"] > 0.50 for r in rows],
            "forest_0.35": [r["p_rf"] > CUTOFF for r in rows],
        }
        res = {k: cost(rows, v) for k, v in policies.items()}
        rows_out[name] = (n, wet, res)
        print(f"\n[{name}] n={n} wet={wet} ({wet / n:.1%})")
        print(f"{'policy':<14}{'alerts':>7}{'miss':>6}{'fa':>5}{'cost':>8}{'per100':>9}")
        for k, (tot, alerts, miss, fa) in res.items():
            print(f"{k:<14}{alerts:>7}{miss:>6}{fa:>5}{tot:>8.0f}{100 * tot / n:>9.1f}")

    # Figure 4: cost per 100 days, dry vs wet season.
    order = [("always", "Carry every day", GREY),
             ("persistence", "Follow today's rain\n(persistence)", RUST),
             ("forest_0.50", "RF, 50% cutoff", "#2f7f96"),
             ("forest_0.35", "RF, 35% cutoff", TEAL)]
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.9), dpi=320, sharey=True)
    for ax, (name, title) in zip(axes, [("val", "Dry season \u00b7 25% rain days"),
                                        ("test", "Wet season \u00b7 70% rain days")]):
        n, wet, res = rows_out[name]
        vals = [100 * res[k][0] / n for k, _, _ in order]
        labels = [lab for _, lab, _ in order][::-1]
        vals = vals[::-1]
        cols = [c for _, _, c in order][::-1]
        ax.barh(range(len(vals)), vals, color=cols, height=0.62, edgecolor="none")
        for i, v in enumerate(vals):
            ax.text(v + 1.2, i, f"{v:.0f}", va="center", fontsize=6.5, color="#2b2b2b")
        ax.set_yticks(range(len(vals)))
        ax.set_yticklabels(labels, fontsize=6.3)
        ax.set_title(title, fontsize=7.2, color="#2b2b2b", pad=4)
        ax.set_xlabel("cost per 100 days", fontsize=6.6)
        ax.set_xlim(0, 88)
        ax.tick_params(axis="x", labelsize=6.3)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="x", color="#e3e6e8", lw=0.5)
        ax.set_axisbelow(True)
    fig.tight_layout(pad=0.4, w_pad=0.8)
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, bbox_inches="tight", facecolor="white")
    print(f"\nwrote {FIG}")


if __name__ == "__main__":
    main()
