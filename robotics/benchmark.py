"""Benchmark swarm strategies under an identical crisis script.

Every strategy runs on the same 30 seeds (same world, same survivors). Each run
gets the same crises: an 8-cell incursion at tick 15 and a destroyed drone at
tick 30. Crisis randomness uses its own RNG stream, so the incursion lands on the
same cells and the same drone is lost regardless of strategy.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from swarm import SwarmController
from world import World

ROOT = Path(__file__).parent
OUT_DIR = ROOT / "outputs"

SEEDS = list(range(30))
MAX_TICKS = 400
INCURSION_TICK, INCURSION_CELLS = 15, 8
DESTROY_TICK = 30
HIGH_PRIORITY = 1.5

STRATEGIES = [
    ("risk_aware", "A* risk-aware"),
    ("naive", "Naive shortest path"),
    ("random", "Random assignment"),
]

# Dark theme; series colours validated for dark-mode lightness band + colour-blind separation.
BG, PANEL, TEXT, MUTED, GRID = "#0b0f1a", "#111827", "#d7e3f4", "#8b9bb4", "#24324a"
COLORS = {"risk_aware": "#12aec8", "naive": "#cc8f0a", "random": "#e8344f"}  # cyan, gold, red

METRICS = [  # column, table label, format
    ("rescued_pct", "Rescued %", "{:.1f}"),
    ("mission_time", "Mission time (ticks)", "{:.1f}"),
    ("distance", "Distance (cells)", "{:.1f}"),
    ("replans", "Replans", "{:.2f}"),
    ("risk_exposure", "Risk exposure (unstable cells)", "{:.1f}"),
    ("high_priority_time", f"High-priority rescue tick (p>{HIGH_PRIORITY})", "{:.1f}"),
]


def run_once(strategy: str, seed: int) -> dict:
    sw = SwarmController(World.random(seed=seed), seed=seed, strategy=strategy)
    while sw.tick < MAX_TICKS:
        if sw.tick == INCURSION_TICK:
            sw.crisis_incursion(n=INCURSION_CELLS)
        if sw.tick == DESTROY_TICK:
            sw.crisis_destroy_drone()
        sw.step()
        if sw.complete and sw.tick > DESTROY_TICK:
            break

    survivors = sw.world.survivors
    hp_ticks = [sw.rescue_ticks[s.id] for s in survivors
                if s.priority > HIGH_PRIORITY and s.id in sw.rescue_ticks]
    return {
        "strategy": strategy,
        "seed": seed,
        "rescued_pct": 100 * sw.stats["rescued"] / len(survivors),
        "mission_time": sw.tick,
        "distance": sw.stats["distance"],
        "replans": sw.stats["replans"],
        "risk_exposure": sw.stats["risk_exposure"],
        "high_priority_time": float(np.mean(hp_ticks)) if hp_ticks else math.nan,
        "high_priority_count": sum(s.priority > HIGH_PRIORITY for s in survivors),
        "completed": sw.complete,
    }


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    labels = dict(STRATEGIES)
    rows = []
    for key, _ in STRATEGIES:
        g = df[df["strategy"] == key]
        row = {"Strategy": labels[key]}
        for col, label, fmt in METRICS:
            vals = g[col].dropna()
            if vals.empty:
                row[label] = "n/a"
                continue
            cell = f"{fmt.format(vals.mean())} ± {fmt.format(vals.std(ddof=1) if len(vals) > 1 else 0)}"
            if len(vals) < len(g):
                cell += f"  (n={len(vals)})"
            row[label] = cell
        row["Timeouts"] = int((~g["completed"]).sum())
        rows.append(row)
    return pd.DataFrame(rows).set_index("Strategy")


def plot(df: pd.DataFrame, path: Path) -> None:
    panels = [
        ("rescued_pct", "Survivors rescued", "%"),
        ("mission_time", "Mission time", "ticks"),
        ("risk_exposure", "Risk exposure", "unstable cells entered"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.2))
    fig.patch.set_facecolor(BG)
    x = np.arange(len(STRATEGIES))

    for ax, (col, title, unit) in zip(axes, panels):
        ax.set_facecolor(PANEL)
        means = [df.loc[df.strategy == k, col].mean() for k, _ in STRATEGIES]
        stds = [df.loc[df.strategy == k, col].std(ddof=1) for k, _ in STRATEGIES]
        bars = ax.bar(
            x, means, width=0.68,
            color=[COLORS[k] for k, _ in STRATEGIES],
            edgecolor=PANEL, linewidth=2,  # surface gap between adjacent bars
            yerr=stds, error_kw={"ecolor": MUTED, "elinewidth": 1.2, "capsize": 4},
            zorder=3,
        )
        top = max(m + s for m, s in zip(means, stds))
        for b, m, s in zip(bars, means, stds):
            ax.text(b.get_x() + b.get_width() / 2, m + s + top * 0.03, f"{m:.1f}",
                    ha="center", va="bottom", color=TEXT, fontsize=10, fontweight="bold")
        ax.set_ylim(0, top * 1.15)
        ax.set_xticks(x, [label.replace(" ", "\n", 1) for _, label in STRATEGIES], color=TEXT, fontsize=9)
        ax.set_title(title, color=TEXT, fontsize=12, fontweight="bold", pad=10)
        ax.set_ylabel(unit, color=MUTED)
        ax.tick_params(axis="y", colors=MUTED)
        ax.tick_params(axis="x", length=0)
        ax.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
        for side, spine in ax.spines.items():
            spine.set_visible(side == "bottom")
            spine.set_color(GRID)

    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[k]) for k, _ in STRATEGIES]
    fig.legend(handles, [label for _, label in STRATEGIES], loc="upper center",
               bbox_to_anchor=(0.5, 0.905), ncol=3, frameon=False, labelcolor=TEXT, fontsize=10)
    fig.suptitle("IRON LEGION — Strategy Benchmark (30 simulations w/ crisis)",
                 color=TEXT, fontsize=15, fontweight="bold", y=0.985)
    fig.text(0.5, 0.925, f"Mean ± 1 SD across {len(SEEDS)} seeds · incursion (n={INCURSION_CELLS}) at tick "
             f"{INCURSION_TICK}, drone destroyed at tick {DESTROY_TICK}",
             ha="center", color=MUTED, fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    fig.savefig(path, dpi=150, facecolor=BG)
    plt.close(fig)


def main() -> None:
    rows = []
    for key, label in STRATEGIES:
        for seed in SEEDS:
            rows.append(run_once(key, seed))
        print(f"  ran {len(SEEDS)} simulations: {label}")
    df = pd.DataFrame(rows)

    OUT_DIR.mkdir(exist_ok=True)
    df.to_csv(OUT_DIR / "benchmark_results.csv", index=False)
    plot(df, OUT_DIR / "benchmark_chart.png")

    table = summarize(df)
    with pd.option_context("display.max_columns", None, "display.width", 250):
        print("\nResults (mean ± std):\n")
        print(table.T.to_string())
    print(f"\n(n=…) = runs where any survivor's priority exceeded {HIGH_PRIORITY}; other runs have none to time.")
    print(f"\nSaved {OUT_DIR.name}/benchmark_results.csv and {OUT_DIR.name}/benchmark_chart.png")


if __name__ == "__main__":
    import sys

    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    main()
