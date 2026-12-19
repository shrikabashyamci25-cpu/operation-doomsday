"""Predict a risk map for the rescue-drone grid with the trained zone classifier.

The output risk_map is in exactly the format World.load_risk_map() expects:
    {"x,y": "safe" | "unstable" | "collapsing"}
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
from scipy.ndimage import gaussian_filter

from generate_dataset import ACTIONS, FEATURES, features_from_hazard
from train_model import MODEL_PATH

ROOT = Path(__file__).parent
OUT_DIR = ROOT / "outputs"

KM_PER_CELL = 2.0          # grid scale used for distance_to_incursion_km
EPICENTRE_COUNT = (2, 3)   # inclusive range
EPICENTRE_SIGMA = (2.0, 4.0)  # spread of each incursion, in cells


@lru_cache(maxsize=1)
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"{MODEL_PATH} not found — run train_model.py first")
    return joblib.load(MODEL_PATH)


def hazard_field(grid_w: int, grid_h: int, rng: np.random.Generator):
    """Smooth hazard surface in [0, 1] from 2–3 incursion epicentres.

    Returns (hazard[h, w], distance_km[h, w], epicentres).
    """
    yy, xx = np.mgrid[0:grid_h, 0:grid_w]
    n = rng.integers(EPICENTRE_COUNT[0], EPICENTRE_COUNT[1] + 1)
    epicentres = [(int(rng.integers(0, grid_w)), int(rng.integers(0, grid_h))) for _ in range(n)]

    hazard = np.zeros((grid_h, grid_w))
    dist = np.full((grid_h, grid_w), np.inf)
    for ex, ey in epicentres:
        sigma = rng.uniform(*EPICENTRE_SIGMA)
        d2 = (xx - ex) ** 2 + (yy - ey) ** 2
        hazard = np.maximum(hazard, rng.uniform(0.85, 1.0) * np.exp(-d2 / (2 * sigma ** 2)))
        dist = np.minimum(dist, np.sqrt(d2))

    # Spatially smooth background noise: aftershocks, fires, old damage.
    background = gaussian_filter(rng.normal(0, 1, (grid_h, grid_w)), sigma=1.5)
    background = (background - background.min()) / (np.ptp(background) or 1)
    hazard = np.clip(hazard + 0.25 * background, 0, 1)
    return hazard, dist * KM_PER_CELL, epicentres


def predict_grid(grid_w: int = 20, grid_h: int = 15, seed: Optional[int] = None):
    """Generate sensor readings for every cell and classify them.

    Returns (risk_map, zone_details), both keyed by "x,y".
    """
    risk_map, zone_details, _ = predict_grid_with_risk(grid_w, grid_h, seed)
    return risk_map, zone_details


def risk_score_from_proba(proba: np.ndarray, classes) -> np.ndarray:
    """Expected danger in [0, 1] per row: P(unstable) * 0.5 + P(collapsing) * 1.0."""
    weight = {"safe": 0.0, "unstable": 0.5, "collapsing": 1.0}
    return proba @ np.array([weight[str(c)] for c in classes])


def predict_grid_with_risk(grid_w: int = 20, grid_h: int = 15, seed: Optional[int] = None):
    """Like predict_grid, plus {"x,y": risk_score} from the model's class probabilities."""
    rng = np.random.default_rng(seed)
    hazard, dist_km, _ = hazard_field(grid_w, grid_h, rng)

    # Row-major over (y, x) so row k is cell (k % w, k // w).
    X = features_from_hazard(hazard.ravel(), rng, distance_km=dist_km.ravel())[FEATURES]

    model = load_model()
    proba = model.predict_proba(X)
    scores = risk_score_from_proba(proba, model.classes_)
    labels = model.classes_[proba.argmax(axis=1)]
    confidence = proba.max(axis=1)

    risk_map: dict[str, str] = {}
    zone_details: dict[str, dict] = {}
    for k, status in enumerate(labels):
        key = f"{k % grid_w},{k // grid_w}"
        status = str(status)
        risk_map[key] = status
        zone_details[key] = {
            "status": status,
            "action": ACTIONS[status],
            "confidence": round(float(confidence[k]), 3),
            "shelter_capacity": int(X.at[k, "shelter_capacity"]),
            "population_density": int(X.at[k, "population_density"]),
        }
    risk_scores = {f"{k % grid_w},{k // grid_w}": round(float(v), 4) for k, v in enumerate(scores)}
    return risk_map, zone_details, risk_scores


def accommodation_zones(zone_details: dict[str, dict]) -> list[dict]:
    """Safe cells where civilians can be sent, largest shelter capacity first."""
    safe = [{"cell": key, **info} for key, info in zone_details.items() if info["status"] == "safe"]
    return sorted(safe, key=lambda z: (-z["shelter_capacity"], -z["confidence"]))


def save_outputs(risk_map: dict, zone_details: dict, out_dir: Path = OUT_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "risk_map.json").write_text(json.dumps(risk_map, indent=2))
    (out_dir / "zone_details.json").write_text(json.dumps(zone_details, indent=2))


def render_ascii(risk_map: dict, grid_w: int, grid_h: int) -> str:
    char = {"safe": ".", "unstable": "~", "collapsing": "#"}
    return "\n".join(
        " ".join(char[risk_map[f"{x},{y}"]] for x in range(grid_w)) for y in range(grid_h)
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Predict a disaster-zone risk map for the drone grid.")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--width", type=int, default=20)
    p.add_argument("--height", type=int, default=15)
    args = p.parse_args()

    risk_map, zone_details = predict_grid(args.width, args.height, args.seed)
    save_outputs(risk_map, zone_details)

    print(render_ascii(risk_map, args.width, args.height))
    print("'.' safe   '~' unstable   '#' collapsing\n")

    evacuate = sum(s != "safe" for s in risk_map.values())
    accommodate = len(risk_map) - evacuate
    print(f"Zones to EVACUATE: {evacuate} | Zones that can ACCOMMODATE: {accommodate}")

    top = accommodation_zones(zone_details)[:5]
    if top:
        print("\nTop shelters:")
        for z in top:
            print(f"  ({z['cell']:>5})  capacity {z['shelter_capacity']:>4}  confidence {z['confidence']:.2f}")
    print(f"\nSaved {OUT_DIR.name}/risk_map.json and {OUT_DIR.name}/zone_details.json")
