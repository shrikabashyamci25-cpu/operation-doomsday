"""Generate a synthetic disaster-zone dataset for the Avengers Protocol zone classifier.

Each row is a zone. A hidden "hazard" level in [0, 1] drives the correlated
environmental features (distortion and radiation rise with it, structural
integrity and distance to the incursion fall). Labels come from explicit
disaster rules, then 5% of labels are flipped so the model can't be perfect.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "zone_dataset.csv"

N_ROWS = 8000
SEED = 42
LABEL_NOISE = 0.05

FEATURES = [
    "reality_distortion",
    "structural_integrity",
    "temperature_c",
    "radiation_level",
    "air_quality_index",
    "population_density",
    "water_availability",
    "distance_to_incursion_km",
    "shelter_capacity",
]
CLASSES = ["safe", "unstable", "collapsing"]
ACTIONS = {"collapsing": "EVACUATE_NOW", "unstable": "EVACUATE", "safe": "ACCOMMODATE"}


def features_from_hazard(
    hazard: np.ndarray,
    rng: np.random.Generator,
    distance_km: np.ndarray | None = None,
) -> pd.DataFrame:
    """Build the feature table from a hazard level per zone (0 = calm, 1 = ground zero).

    `distance_km` overrides the hazard-derived distance (used for real grid geometry).
    """
    h = np.clip(np.asarray(hazard, dtype=float), 0, 1)
    n = h.size

    def noisy(base, sd, lo, hi):
        return np.clip(base + rng.normal(0, sd, n), lo, hi)

    if distance_km is None:
        distance_km = noisy(50 * (1 - h) ** 1.5, 4, 0, 50)
    else:
        distance_km = np.clip(np.asarray(distance_km, dtype=float) + rng.normal(0, 1, n), 0, 50)

    integrity = noisy(100 * (1 - h), 12, 0, 100)
    df = pd.DataFrame({
        "reality_distortion": noisy(100 * h, 10, 0, 100),
        "structural_integrity": integrity,
        "temperature_c": noisy(22 + 35 * h, 6, 10, 70),
        "radiation_level": noisy(48 * h ** 2, 4, 0, 50),
        "air_quality_index": noisy(50 + 380 * h ** 1.5, 45, 0, 500),
        # Population and water are only loosely tied to hazard: people live everywhere.
        "population_density": np.clip(rng.lognormal(6.3, 1.0, n), 0, 5000),
        "water_availability": noisy(85 - 55 * h, 15, 0, 100),
        "distance_to_incursion_km": distance_km,
        # Sound buildings can shelter more people.
        "shelter_capacity": np.clip(rng.uniform(0, 2000, n) * (integrity / 100) ** 0.7, 0, 2000),
    })
    return df.round(2)


def label_zones(df: pd.DataFrame) -> pd.Series:
    """Apply the disaster rules. Collapsing rules take precedence over unstable."""
    d = df["reality_distortion"]
    i = df["structural_integrity"]
    collapsing = (d > 75) | (i < 20) | (df["radiation_level"] > 35) | (df["distance_to_incursion_km"] < 3)
    unstable = (
        d.between(45, 75) | i.between(20, 50)
        | (df["air_quality_index"] > 300) | (df["temperature_c"] > 50)
    )
    return pd.Series(
        np.select([collapsing, unstable], ["collapsing", "unstable"], default="safe"),
        index=df.index, name="zone_status",
    )


def add_label_noise(labels: pd.Series, rate: float, rng: np.random.Generator) -> pd.Series:
    """Flip `rate` of labels to a different, randomly chosen class."""
    labels = labels.copy()
    idx = rng.choice(labels.index, size=int(round(rate * len(labels))), replace=False)
    for k in idx:
        others = [c for c in CLASSES if c != labels.at[k]]
        labels.at[k] = rng.choice(others)
    return labels


def generate(n_rows: int = N_ROWS, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    # Beta(2, 2.6) leans toward calmer zones, giving a reasonable class balance.
    hazard = rng.beta(2.0, 2.6, n_rows)
    df = features_from_hazard(hazard, rng)
    df["zone_status"] = add_label_noise(label_zones(df), LABEL_NOISE, rng)
    df["action"] = df["zone_status"].map(ACTIONS)
    return df


if __name__ == "__main__":
    df = generate()
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_PATH, index=False)

    print(f"Saved {len(df)} rows -> {DATA_PATH.relative_to(ROOT)}")
    print("\nClass balance:")
    counts = df["zone_status"].value_counts().reindex(CLASSES)
    for cls, n in counts.items():
        print(f"  {cls:<11} {ACTIONS[cls]:<13} {n:>5}  ({n / len(df):.1%})")
    print("\nFeature ranges:")
    print(df[FEATURES].describe().loc[["min", "mean", "max"]].T.round(1).to_string())
