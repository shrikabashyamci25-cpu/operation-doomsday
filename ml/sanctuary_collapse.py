"""Round 3 — Zero Hour: safety re-assessment after a sanctuary collapses.

Three parts:
  1. collapse_zone()          marks the collapsed sanctuary and its surroundings unsafe.
  2. A SANCTUARY SUITABILITY  random forest that rates each remaining shelter
     high / medium / low / unsuitable for taking in displaced civilians.
  3. predict_after_collapse() writes the post-collapse threat map and the shelter ratings
     for the robotics module to use.

Run (any folder):
    python ml/sanctuary_collapse.py                    # collapse Wakanda (trains the model if needed)
    python ml/sanctuary_collapse.py --sanctuary asgard
    python ml/sanctuary_collapse.py --retrain          # regenerate data and retrain first

Outputs (ml/outputs/):
    risk_map_after_collapse.json   {"x,y": "safe" | "unstable" | "collapsing"}  (same format as risk_map.json)
    sanctuary_suitability.json     [{"id", "suitability", "score", "confidence", ...}]
    collapse_meta.json             which sanctuary collapsed, where, and which base map was used
    suitability_importance.png     feature importance chart
Model: ml/models/suitability_model.joblib, data: ml/data/suitability_dataset.csv
"""

from __future__ import annotations

import json
import math
import os
import sys
from datetime import datetime, timezone

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)
if BASE_DIR not in sys.path:  # so predict_grid imports work from any folder
    sys.path.insert(0, BASE_DIR)

SANCTUARIES_PATH = os.path.join(ROOT_DIR, "shared", "sanctuaries.json")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
BASE_RISK_PATH = os.path.join(OUT_DIR, "risk_map.json")
BASE_DETAILS_PATH = os.path.join(OUT_DIR, "zone_details.json")
AFTER_RISK_PATH = os.path.join(OUT_DIR, "risk_map_after_collapse.json")
SUITABILITY_PATH = os.path.join(OUT_DIR, "sanctuary_suitability.json")
META_PATH = os.path.join(OUT_DIR, "collapse_meta.json")
IMPORTANCE_PATH = os.path.join(OUT_DIR, "suitability_importance.png")
MODEL_PATH = os.path.join(BASE_DIR, "models", "suitability_model.joblib")
DATA_PATH = os.path.join(BASE_DIR, "data", "suitability_dataset.csv")

GRID_W, GRID_H = 20, 15
DEFAULT_SEED = 7          # the seed behind ml/outputs/risk_map.json
COLLAPSE_RADIUS = 2       # cells within this distance collapse
SHOCKWAVE = 2             # the next 2 cells out become at least unstable
N_ROWS = 3000
LABEL_NOISE = 0.05
SEED = 42

FEATURES = [
    "capacity_remaining_ratio",
    "distance_to_collapse",
    "local_risk_score",
    "food_per_person",
    "energy_per_person",
    "medical_per_person",
    "path_risk",
]
CLASSES = ["high", "medium", "low", "unsuitable"]
CLASS_VALUE = {"high": 1.0, "medium": 0.66, "low": 0.33, "unsuitable": 0.0}
RISK_RANK = {"safe": 0, "unstable": 1, "collapsing": 2}

# Used when shared/sanctuaries.json is missing, so this module works on its own.
DEFAULT_SANCTUARIES = [
    {"id": "wakanda", "name": "Wakanda", "x": 19, "y": 7, "primary": True, "capacity": 40, "occupants": 25,
     "food": 120, "energy": 100, "medical": 60, "status": "active"},
    {"id": "asgard", "name": "New Asgard", "x": 0, "y": 7, "capacity": 15, "occupants": 0,
     "food": 40, "energy": 35, "medical": 20, "status": "active"},
    {"id": "kamartaj", "name": "Kamar-Taj", "x": 10, "y": 0, "capacity": 12, "occupants": 0,
     "food": 30, "energy": 30, "medical": 15, "status": "active"},
    {"id": "compound", "name": "Avengers Compound", "x": 10, "y": 14, "capacity": 10, "occupants": 0,
     "food": 25, "energy": 25, "medical": 12, "status": "active"},
]

# Dark sci-fi palette (matches train_model.py)
BG, PANEL, TEXT, GRID, CYAN, RED, GOLD = "#0b0f1a", "#111827", "#d7e3f4", "#24324a", "#3ee6ff", "#ff4d5e", "#ffc83d"


def log(msg: str) -> None:
    print(f"[ML] {msg}", flush=True)


# ------------------------------------------------------------------ inputs
def load_sanctuaries(path: str = SANCTUARIES_PATH) -> list[dict]:
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    log(f"{os.path.relpath(path, ROOT_DIR)} not found — using built-in sanctuary list")
    return [dict(s) for s in DEFAULT_SANCTUARIES]


def _center(sanctuary) -> tuple[int, int]:
    if isinstance(sanctuary, dict):
        return int(sanctuary["x"]), int(sanctuary["y"])
    x, y = sanctuary
    return int(x), int(y)


def _cells(risk_map: dict):
    for key in risk_map:
        x, y = (int(v) for v in key.split(","))
        yield key, x, y


# ------------------------------------------------------------------ 1. collapse
def collapse_zone(risk_map: dict, sanctuary, radius: int = COLLAPSE_RADIUS) -> dict:
    """Return a copy of risk_map with the sanctuary area collapsed.

    Cells within `radius` (Euclidean) of the sanctuary become "collapsing". Cells out to
    radius + 2 (the shockwave, cells 3–4 away for radius 2) become at least "unstable".
    `sanctuary` is a sanctuary dict with x/y or an (x, y) pair.
    """
    cx, cy = _center(sanctuary)
    out = dict(risk_map)
    for key, x, y in _cells(risk_map):
        d = math.hypot(x - cx, y - cy)
        if d <= radius:
            out[key] = "collapsing"
        elif d <= radius + SHOCKWAVE and RISK_RANK[out[key]] < RISK_RANK["unstable"]:
            out[key] = "unstable"
    return out


def collapse_scores(scores: dict, sanctuary, radius: int = COLLAPSE_RADIUS) -> dict:
    """Same collapse rule applied to numeric risk scores in [0, 1]."""
    cx, cy = _center(sanctuary)
    out = dict(scores)
    for key, x, y in _cells(scores):
        d = math.hypot(x - cx, y - cy)
        if d <= radius:
            out[key] = 1.0
        elif d <= radius + SHOCKWAVE:
            out[key] = max(out[key], 0.5)
    return out


# ------------------------------------------------------------------ 2. suitability model
def label_suitability(df: pd.DataFrame) -> pd.Series:
    """Rules first, then a weighted score for the three usable grades."""
    unsuitable = (
        (df["capacity_remaining_ratio"] <= 0) | (df["local_risk_score"] > 0.6)
        | (df["distance_to_collapse"] < 3) | (df["path_risk"] > 0.75)
    )
    score = (
        0.30 * df["capacity_remaining_ratio"].clip(0, 1)
        + 0.15 * (df["distance_to_collapse"] / 12).clip(0, 1)
        + 0.15 * (1 - df["local_risk_score"])
        + 0.12 * (df["food_per_person"] / 1.5).clip(0, 1)
        + 0.08 * (df["energy_per_person"] / 1.5).clip(0, 1)
        + 0.12 * (df["medical_per_person"] / 1.0).clip(0, 1)
        + 0.08 * (1 - df["path_risk"])
    )
    label = np.select([unsuitable, score >= 0.78, score >= 0.6], ["unsuitable", "high", "medium"], default="low")
    return pd.Series(label, index=df.index, name="suitability")


def generate_suitability_dataset(n_rows: int = N_ROWS, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "capacity_remaining_ratio": rng.uniform(-0.3, 1.0, n_rows),
        "distance_to_collapse": rng.uniform(0, 25, n_rows),
        "local_risk_score": rng.beta(1.6, 4.0, n_rows),
        "food_per_person": rng.uniform(0, 4, n_rows),
        "energy_per_person": rng.uniform(0, 4, n_rows),
        "medical_per_person": rng.uniform(0, 2.5, n_rows),
        "path_risk": rng.beta(1.6, 4.0, n_rows),
    }).round(3)
    labels = label_suitability(df)
    flip = rng.choice(df.index, size=int(round(LABEL_NOISE * n_rows)), replace=False)
    for k in flip:
        labels.at[k] = rng.choice([c for c in CLASSES if c != labels.at[k]])
    df["suitability"] = labels
    return df


def plot_importance(model: RandomForestClassifier, path: str) -> None:
    imp = pd.Series(model.feature_importances_, index=FEATURES).sort_values()
    rank = imp.rank(ascending=False)
    colors = [RED if r <= 2 else GOLD if r <= 4 else CYAN for r in rank]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)
    bars = ax.barh(imp.index, imp.values, color=colors)
    ax.bar_label(bars, fmt="%.3f", padding=4, color=TEXT, fontsize=9)
    ax.set_xlabel("Importance (mean decrease in impurity)", color=TEXT)
    ax.set_title("What makes a shelter suitable after Zero Hour", color=TEXT, pad=12, fontweight="bold")
    ax.tick_params(colors=TEXT)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xlim(0, imp.max() * 1.18)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=BG)
    plt.close(fig)


def train_suitability(verbose: bool = True) -> RandomForestClassifier:
    df = generate_suitability_dataset()
    os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    if verbose:
        counts = df["suitability"].value_counts().reindex(CLASSES)
        log("Suitability dataset: " + ", ".join(f"{c} {n} ({n / len(df):.0%})" for c, n in counts.items()))

    X, y = df[FEATURES], df["suitability"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    model = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=SEED, n_jobs=-1)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    log(f"Suitability model test accuracy: {accuracy_score(y_test, pred):.4f}")
    if verbose:
        print(classification_report(y_test, pred, labels=CLASSES, digits=3))

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    plot_importance(model, IMPORTANCE_PATH)
    log(f"Saved {os.path.relpath(MODEL_PATH, ROOT_DIR)} and {os.path.relpath(IMPORTANCE_PATH, ROOT_DIR)}")
    return model


def load_suitability_model(retrain: bool = False) -> RandomForestClassifier:
    if retrain or not os.path.isfile(MODEL_PATH):
        if not retrain:
            log("Suitability model not found — training it now")
        return train_suitability()
    return joblib.load(MODEL_PATH)


# ------------------------------------------------------------------ 3. predict after collapse
def _base_risk(seed: int) -> tuple[dict, dict, str]:
    """Pre-collapse (risk_map, risk_scores, source).

    Uses ml/outputs/risk_map.json when present. Risk scores come from the zone model's
    class probabilities when the seed reproduces that file; otherwise they're estimated
    from each zone's label and confidence. With no file, predicts a fresh map.
    """
    try:
        from predict_grid import predict_grid_with_risk
    except Exception as e:  # zone model or its dependencies unavailable
        predict_grid_with_risk = None
        log(f"zone model unavailable ({e})")

    saved = None
    if os.path.isfile(BASE_RISK_PATH):
        with open(BASE_RISK_PATH, encoding="utf-8") as f:
            saved = json.load(f)

    if predict_grid_with_risk is not None:
        try:
            risk_map, _, scores = predict_grid_with_risk(GRID_W, GRID_H, seed)
            if saved is None:
                return risk_map, scores, f"fresh zone-model prediction (seed {seed})"
            if risk_map == saved:
                return saved, scores, f"ml/outputs/risk_map.json + zone-model probabilities (seed {seed})"
        except FileNotFoundError as e:
            log(str(e))

    if saved is not None:
        details = {}
        if os.path.isfile(BASE_DETAILS_PATH):
            with open(BASE_DETAILS_PATH, encoding="utf-8") as f:
                details = json.load(f)
        scores = {}
        for key, risk in saved.items():
            conf = float(details.get(key, {}).get("confidence", 0.8))
            scores[key] = {"safe": 0.5 * (1 - conf), "unstable": 0.5, "collapsing": 0.5 + 0.5 * conf}[risk]
        return saved, scores, "ml/outputs/risk_map.json (scores estimated from label confidence)"

    log("No zone model and no saved risk map — starting from an all-safe map")
    risk_map = {f"{x},{y}": "safe" for y in range(GRID_H) for x in range(GRID_W)}
    return risk_map, {k: 0.0 for k in risk_map}, "all-safe fallback"


def _line(a: tuple[int, int], b: tuple[int, int]) -> list[tuple[int, int]]:
    """Grid cells on the straight line from a to b (Bresenham)."""
    (x0, y0), (x1, y1) = a, b
    dx, dy = abs(x1 - x0), -abs(y1 - y0)
    sx, sy = (1 if x0 < x1 else -1), (1 if y0 < y1 else -1)
    err, cells = dx + dy, []
    while True:
        cells.append((x0, y0))
        if (x0, y0) == (x1, y1):
            return cells
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x0 += sx
        if e2 <= dx:
            err += dx
            y0 += sy


def shelter_features(shelter: dict, center: tuple[int, int], scores: dict) -> dict:
    """Model features for one shelter after the collapse at `center`."""
    x, y = shelter["x"], shelter["y"]
    cap = max(1, int(shelter["capacity"]))
    near = [scores[f"{x + dx},{y + dy}"] for dx in (-1, 0, 1) for dy in (-1, 0, 1)
            if 0 <= x + dx < GRID_W and 0 <= y + dy < GRID_H]
    # Route risk: mean danger on the straight corridor from the collapse edge to the shelter.
    corridor = [c for c in _line(center, (x, y)) if math.hypot(c[0] - center[0], c[1] - center[1]) > COLLAPSE_RADIUS]
    path_risk = float(np.mean([scores[f"{cx},{cy}"] for cx, cy in corridor])) if corridor else 0.0
    return {
        "capacity_remaining_ratio": round((cap - int(shelter.get("occupants", 0))) / cap, 3),
        "distance_to_collapse": round(math.hypot(x - center[0], y - center[1]), 3),
        "local_risk_score": round(float(np.mean(near)), 3),
        # Supplies per person at full capacity.
        "food_per_person": round(shelter["food"] / cap, 3),
        "energy_per_person": round(shelter["energy"] / cap, 3),
        "medical_per_person": round(shelter["medical"] / cap, 3),
        "path_risk": round(path_risk, 3),
    }


def predict_after_collapse(collapsed_id: str = "wakanda", seed: int = DEFAULT_SEED, retrain: bool = False) -> dict:
    """Collapse a sanctuary, re-rate every shelter, and write the output files.

    Returns {"collapsed_id", "risk_map", "sanctuary_suitability", "meta"}.
    """
    sanctuaries = load_sanctuaries()
    collapsed = next((s for s in sanctuaries if s["id"] == collapsed_id), None)
    if collapsed is None:
        raise ValueError(f"unknown sanctuary {collapsed_id!r}; expected one of {[s['id'] for s in sanctuaries]}")
    center = _center(collapsed)

    base_map, base_scores, source = _base_risk(seed)
    log(f"Base threat map: {source}")
    after_map = collapse_zone(base_map, collapsed)
    after_scores = collapse_scores(base_scores, collapsed)
    degraded = sum(after_map[k] != base_map[k] for k in base_map)
    log(f"☢ {collapsed['name']} collapsed at {center}: {degraded} zones degraded "
        f"(radius {COLLAPSE_RADIUS} collapsing, out to {COLLAPSE_RADIUS + SHOCKWAVE} unstable)")

    model = load_suitability_model(retrain)
    classes = list(model.classes_)
    ratings = []
    for s in sanctuaries:
        feats = shelter_features(s, center, after_scores)
        if s["id"] == collapsed_id or s.get("status") == "collapsed":
            ratings.append({"id": s["id"], "name": s["name"], "suitability": "unsuitable", "score": 0.0,
                            "confidence": 1.0, "reason": "collapsed", "features": feats})
            continue
        proba = model.predict_proba(pd.DataFrame([feats])[FEATURES])[0]
        label = classes[int(np.argmax(proba))]
        score = sum(p * CLASS_VALUE[c] for p, c in zip(proba, classes))
        ratings.append({"id": s["id"], "name": s["name"], "suitability": label, "score": round(float(score), 3),
                        "confidence": round(float(proba.max()), 3), "features": feats})
    ratings.sort(key=lambda r: -r["score"])

    meta = {
        "collapsed_id": collapsed_id,
        "center": list(center),
        "radius": COLLAPSE_RADIUS,
        "shockwave": SHOCKWAVE,
        "base_map": source,
        "zones_degraded": degraded,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    for path, data in ((AFTER_RISK_PATH, after_map), (SUITABILITY_PATH, ratings), (META_PATH, meta)):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    log(f"Saved {os.path.relpath(AFTER_RISK_PATH, ROOT_DIR)}, {os.path.relpath(SUITABILITY_PATH, ROOT_DIR)}")
    return {"collapsed_id": collapsed_id, "risk_map": after_map, "sanctuary_suitability": ratings, "meta": meta}


if __name__ == "__main__":
    import argparse

    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    p = argparse.ArgumentParser(description="Zero Hour: re-assess safety after a sanctuary collapses.")
    p.add_argument("--sanctuary", default="wakanda", help="id of the sanctuary that collapses")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help="zone-model seed behind risk_map.json")
    p.add_argument("--retrain", action="store_true", help="regenerate the dataset and retrain the suitability model")
    args = p.parse_args()

    result = predict_after_collapse(args.sanctuary, args.seed, args.retrain)
    print()
    print(f"{'Shelter':<20} {'Suitability':<12} {'Score':>6} {'Conf':>6}")
    for r in result["sanctuary_suitability"]:
        print(f"{r['name']:<20} {r['suitability']:<12} {r['score']:>6.2f} {r['confidence']:>6.2f}")
