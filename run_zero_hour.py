"""Round 3 — Zero Hour, end to end: ML -> CV -> robotics, then BEFORE vs AFTER.

    python run_zero_hour.py                     # Wakanda collapses at tick 25, seed DEMO_SEED
    python run_zero_hour.py --sanctuary asgard --seed 7
    python run_zero_hour.py --skip-ml --skip-cv # robotics alone (local fallbacks)

Steps:
  1. ML  ml/sanctuary_collapse.py  post-collapse threat map + shelter suitability
  2. CV  cv/zero_hour.py           displaced population at the collapse edge + shelter density
  3. Robotics: three complete missions from the same seed, each run to the end:
       ORIGINAL       nothing collapses (same people counted)
       NO ADAPTATION  the sanctuary collapses, the swarm keeps its original plan
       ADAPTED        the sanctuary collapses, the swarm relocates, re-routes and pools supplies
Prints the comparison table and saves outputs/zero_hour_comparison.png (+ .json).
If ML or CV fails or is skipped, robotics falls back to its own local generation.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
ROBOTICS_DIR = os.path.join(ROOT_DIR, "robotics")
OUT_DIR = os.path.join(ROOT_DIR, "outputs")
ML_SCRIPT = os.path.join(ROOT_DIR, "ml", "sanctuary_collapse.py")
CV_SCRIPT = os.path.join(ROOT_DIR, "cv", "zero_hour.py")
CHART_PATH = os.path.join(OUT_DIR, "zero_hour_comparison.png")
DATA_PATH = os.path.join(OUT_DIR, "zero_hour_comparison.json")

SCENARIOS = [("before", "Before"), ("no_adaptation", "No adaptation"), ("adapted", "Adapted")]
# Validated categorical palette (same as robotics/benchmark.py): cyan, red, gold on dark.
COLORS = {"before": "#12aec8", "no_adaptation": "#e8344f", "adapted": "#cc8f0a"}
BG, PANEL, TEXT, MUTED, GRID = "#0b0f1a", "#111827", "#d7e3f4", "#8b9bb4", "#24324a"

ROWS = [
    ("safely_sheltered", "Safely sheltered", "people"),
    ("people_in_danger", "People in danger", "people"),
    ("overcrowding_pct", "Overcrowding", "%"),
    ("avg_route_len", "Avg route length", "cells"),
    ("critical_medical_coverage_pct", "Critical medical coverage", "%"),
    ("unmet_people", "Unmet people", "people"),
    ("unmet_resources", "Unmet supplies", "units"),
]


def banner(text: str) -> None:
    print(f"\n{'=' * 72}\n{text}\n{'=' * 72}", flush=True)


def run_step(label: str, script: str, args: list[str]) -> bool:
    """Run a module's script, streaming its output. Returns True on success."""
    if not os.path.isfile(script):
        print(f"[{label}] {os.path.relpath(script, ROOT_DIR)} not found — robotics will use local data")
        return False
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    try:
        r = subprocess.run([sys.executable, script, *args], env=env, timeout=180)
    except (OSError, subprocess.TimeoutExpired) as e:
        print(f"[{label}] could not run ({e}) — robotics will use local data")
        return False
    if r.returncode != 0:
        print(f"[{label}] exited with code {r.returncode} — robotics will use local data")
        return False
    return True


def plot(results: dict, sanctuary: str, seed: int, tick: int, path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    panels = [
        ("safely_sheltered", "Safely sheltered", "people"),
        ("people_in_danger", "People in danger", "people"),
        ("overcrowding_pct", "Overcrowding", "% of remaining capacity"),
        ("critical_medical_coverage_pct", "Critical medical coverage", "% of need"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(15, 5.2))
    fig.patch.set_facecolor(BG)
    x = np.arange(len(SCENARIOS))
    for ax, (key, title, unit) in zip(axes, panels):
        ax.set_facecolor(PANEL)
        vals = [results[k][key] for k, _ in SCENARIOS]
        bars = ax.bar(x, vals, width=0.68, color=[COLORS[k] for k, _ in SCENARIOS],
                      edgecolor=PANEL, linewidth=2, zorder=3)
        top = max(max(vals), 1)
        for b, v in zip(bars, vals):
            label = f"{v:g}%" if "%" in unit else f"{v:g}"
            ax.text(b.get_x() + b.get_width() / 2, v + top * 0.03, label,
                    ha="center", va="bottom", color=TEXT, fontsize=10, fontweight="bold")
        ax.set_ylim(0, top * 1.18)
        ax.set_xticks(x, [lbl.replace(" ", "\n", 1) for _, lbl in SCENARIOS], color=TEXT, fontsize=9)
        ax.set_title(title, color=TEXT, fontsize=12, fontweight="bold", pad=10)
        ax.set_ylabel(unit, color=MUTED)
        ax.tick_params(axis="y", colors=MUTED)
        ax.tick_params(axis="x", length=0)
        ax.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
        for side, spine in ax.spines.items():
            spine.set_visible(side == "bottom")
            spine.set_color(GRID)

    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[k]) for k, _ in SCENARIOS]
    fig.legend(handles, [lbl for _, lbl in SCENARIOS], loc="upper center", bbox_to_anchor=(0.5, 0.905),
               ncol=3, frameon=False, labelcolor=TEXT, fontsize=10)
    fig.suptitle(f"ZERO HOUR — {sanctuary.upper()} COLLAPSES: Before vs No adaptation vs Adapted",
                 color=TEXT, fontsize=15, fontweight="bold", y=0.985)
    total = results["adapted"]["people_total"]
    fig.text(0.5, 0.925, f"Three complete missions, seed {seed}, collapse at tick {tick} · "
             f"same {total} people in each (residents, delivered and in-flight survivors, survivors in the field)",
             ha="center", color=MUTED, fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    fig.savefig(path, dpi=150, facecolor=BG)
    plt.close(fig)


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    sys.path.insert(0, ROBOTICS_DIR)
    from config import DEMO_SEED, ZERO_HOUR_TICK  # robotics/config.py

    p = argparse.ArgumentParser(description="Zero Hour end to end: ML -> CV -> robotics comparison.")
    p.add_argument("--sanctuary", default="wakanda")
    p.add_argument("--seed", type=int, default=DEMO_SEED)
    p.add_argument("--tick", type=int, default=ZERO_HOUR_TICK, help="tick at which the sanctuary collapses")
    p.add_argument("--skip-ml", action="store_true")
    p.add_argument("--skip-cv", action="store_true")
    args = p.parse_args()

    banner("1/3  ML — post-collapse threat map + shelter suitability")
    if args.skip_ml:
        print("[ML] skipped — robotics will use its local collapse rule")
    else:
        run_step("ML", ML_SCRIPT, ["--sanctuary", args.sanctuary])

    banner("2/3  CV — displaced population + shelter density")
    if args.skip_cv:
        print("[CV] skipped — robotics will estimate the displaced population")
    else:
        run_step("CV", CV_SCRIPT, ["--sanctuary", args.sanctuary])

    banner(f"3/3  ROBOTICS — three missions, seed {args.seed}, collapse at tick {args.tick}")
    from swarm import run_zero_hour

    runs = {
        "before": dict(collapse=False),
        "no_adaptation": dict(adapt=False),
        "adapted": dict(adapt=True),
    }
    results, sims = {}, {}
    for key, kwargs in runs.items():
        sim = run_zero_hour(seed=args.seed, sanctuary_id=args.sanctuary, collapse_tick=args.tick, **kwargs)
        sims[key], results[key] = sim, sim.outcome()
        print(f"[ROBOTICS] {dict(SCENARIOS)[key]:<14} finished in {sim.tick} ticks, "
              f"{sim.stats['rescued']}/{sim.stats['total']} survivors delivered, {sim.stats['replans']} replans")

    adapted = sims["adapted"]
    print("\nAdapted mission — Zero Hour log:")
    for e in adapted.events:
        if e["tick"] >= args.tick and e["type"] in ("INTEL", "SAMPLE_DATA", "CRISIS", "RELOCATE", "REPLAN",
                                                     "UNSHELTERED", "SUPPLY", "UNMET", "ALERT"):
            print(f"  T{e['tick']:>3} {e['type']:<11} {e['msg']}")

    width = 28
    print(f"\n{'METRIC':<{width}} {'BEFORE':>10} {'NO ADAPT':>10} {'ADAPTED':>10}")
    print("-" * (width + 33))
    for key, label, unit in ROWS:
        vals = [results[k][key] for k, _ in SCENARIOS]
        suffix = "%" if unit == "%" else ""
        print(f"{label + ' (' + unit + ')':<{width}} " + " ".join(f"{v:>9g}{suffix or ' '}" for v in vals))
    print(f"\nPeople counted in every scenario: {results['adapted']['people_total']}")

    os.makedirs(OUT_DIR, exist_ok=True)
    plot(results, adapted.shelters[args.sanctuary]["name"], args.seed, args.tick, CHART_PATH)
    with open(DATA_PATH, "w", encoding="utf-8") as f:
        json.dump({"seed": args.seed, "sanctuary": args.sanctuary, "collapse_tick": args.tick,
                   "results": results, "projection_at_collapse": adapted.comparison,
                   "zero_hour": adapted.zero_hour}, f, indent=2)
    print(f"\nSaved {os.path.relpath(CHART_PATH, ROOT_DIR)} and {os.path.relpath(DATA_PATH, ROOT_DIR)}")


if __name__ == "__main__":
    main()
