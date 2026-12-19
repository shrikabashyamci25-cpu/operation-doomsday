"""
Reality Stability Predictor  (AI/ML module)
===========================================
Gives every grid zone a risk label: safe / unstable / collapsing.

Everything is driven by CONFIG, so for the "twist" you can:
  * add a new feature  -> add one entry to CONFIG["features"], retrain
  * change how strict the labels are -> edit CONFIG["thresholds"]
  * force a zone to collapse  -> world.force_collapse(zone_id)

Run `python risk_model.py` to train, print metrics, and save plots + model.
"""
import copy
import json
import os

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")  # no window needed, just save PNGs
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

LABELS = ["safe", "unstable", "collapsing"]  # index 0,1,2 = increasing danger

# ----------------------------------------------------------------------------
# SETTINGS  (nothing below this block should need editing for the twist)
# ----------------------------------------------------------------------------
CONFIG = {
    "seed": 42,
    "n_samples": 5000,
    "test_size": 0.2,
    "grid": {"rows": 15, "cols": 20},  # matches the robotics teammate's grid
    "noise_std": 0.02,  # randomness added to labels so accuracy isn't a fake 100%
    # danger score >= threshold -> that label
    "thresholds": {"unstable": 0.42, "collapsing": 0.58},
    # danger="high": bigger value = more dangerous.  danger="low": smaller = more dangerous
    # weights should add up to about 1.0
    "features": {
        "reality_distortion": {"low": 0, "high": 1, "weight": 0.28, "danger": "high"},
        "structural_integrity": {"low": 0, "high": 1, "weight": 0.28, "danger": "low"},
        "radiation": {"low": 0, "high": 1, "weight": 0.14, "danger": "high"},
        "temperature": {"low": 0, "high": 100, "weight": 0.12, "danger": "high"},
        "population_density": {"low": 0, "high": 1, "weight": 0.08, "danger": "high"},
        "time_since_incursion": {"low": 0, "high": 120, "weight": 0.10, "danger": "low"},
    },
    "model": {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 2},
    # how zones change each tick of the simulation
    "tick": {
        "step_frac": 0.02,  # random wobble per tick, as a fraction of each feature's range
        "spread_frac": 0.04,  # extra damage pushed onto neighbours of collapsing zones
        "spread_features": ["reality_distortion", "structural_integrity"],
        "time_step": 1.0,  # time_since_incursion grows by this each tick
    },
    "out_dir": os.path.join(os.path.dirname(os.path.abspath(__file__)), "output"),
}


def feature_names(cfg=CONFIG):
    return list(cfg["features"].keys())


# ----------------------------------------------------------------------------
# 1. FAKE DATA
# ----------------------------------------------------------------------------
def danger_score(df, cfg=CONFIG):
    """Weighted 0..1 'how dangerous' number from the raw features."""
    score = np.zeros(len(df))
    for name, f in cfg["features"].items():
        norm = (df[name].to_numpy() - f["low"]) / (f["high"] - f["low"])  # 0..1
        if f["danger"] == "low":
            norm = 1 - norm
        score += f["weight"] * norm
    return score


def score_to_label(score, cfg=CONFIG):
    t = cfg["thresholds"]
    labels = np.zeros(len(score), dtype=int)
    labels[score >= t["unstable"]] = 1
    labels[score >= t["collapsing"]] = 2
    return labels


def generate_dataset(cfg=CONFIG, n=None, seed=None):
    rng = np.random.default_rng(cfg["seed"] if seed is None else seed)
    n = n or cfg["n_samples"]
    data = {
        name: rng.uniform(f["low"], f["high"], n) for name, f in cfg["features"].items()
    }
    df = pd.DataFrame(data)
    noisy = danger_score(df, cfg) + rng.normal(0, cfg["noise_std"], n)
    df["risk"] = score_to_label(noisy, cfg)
    # hard rule: a zone with almost no structure left is always collapsing
    if "structural_integrity" in df:
        df.loc[df["structural_integrity"] < 0.05, "risk"] = 2
    return df


# ----------------------------------------------------------------------------
# 2. TRAIN + EVALUATE
# ----------------------------------------------------------------------------
def train(cfg=CONFIG, save=True, verbose=True):
    """Train the Random Forest. Returns (model, metrics dict)."""
    names = feature_names(cfg)
    df = generate_dataset(cfg)
    X, y = df[names], df["risk"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=cfg["test_size"], random_state=cfg["seed"], stratify=y
    )
    m = cfg["model"]
    model = RandomForestClassifier(
        n_estimators=m["n_estimators"],
        max_depth=m["max_depth"],
        min_samples_leaf=m["min_samples_leaf"],
        random_state=cfg["seed"],
        n_jobs=-1,
    ).fit(X_tr, y_tr)

    pred = model.predict(X_te)
    cm = confusion_matrix(y_te, pred, labels=[0, 1, 2])
    importance = dict(
        sorted(zip(names, model.feature_importances_), key=lambda kv: -kv[1])
    )
    metrics = {
        "accuracy": round(float(accuracy_score(y_te, pred)), 4),
        "train_rows": int(len(X_tr)),
        "test_rows": int(len(X_te)),
        "class_counts": {LABELS[i]: int((df["risk"] == i).sum()) for i in range(3)},
        "confusion_matrix": cm.tolist(),
        "feature_importance": {k: round(float(v), 4) for k, v in importance.items()},
    }

    if verbose:
        print(f"Rows: {len(df)}  (train {len(X_tr)}, test {len(X_te)})")
        print("Class counts:", metrics["class_counts"])
        print(f"\nAccuracy on unseen test data: {metrics['accuracy']*100:.1f}%\n")
        print(classification_report(y_te, pred, target_names=LABELS, digits=3))
        print("Confusion matrix (rows = truth, cols = predicted):")
        print(pd.DataFrame(cm, index=LABELS, columns=LABELS))
        print("\nFeature importance:")
        for k, v in importance.items():
            print(f"  {k:24s} {v:.3f}")

    if save:
        os.makedirs(cfg["out_dir"], exist_ok=True)
        joblib.dump({"model": model, "features": names}, os.path.join(cfg["out_dir"], "risk_model.joblib"))
        with open(os.path.join(cfg["out_dir"], "metrics.json"), "w") as fh:
            json.dump(metrics, fh, indent=2)
        _plot_confusion(cm, cfg["out_dir"])
        _plot_importance(importance, cfg["out_dir"])
        if verbose:
            print(f"\nSaved model, metrics.json and plots to {cfg['out_dir']}")
    return model, metrics


def _plot_confusion(cm, out_dir):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3), LABELS)
    ax.set_yticks(range(3), LABELS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "confusion_matrix.png"), dpi=150)
    plt.close(fig)


def _plot_importance(importance, out_dir):
    names, vals = list(importance.keys())[::-1], list(importance.values())[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.barh(names, vals, color="#2a9d8f")
    ax.set_xlabel("Importance")
    ax.set_title("Which features drive the risk prediction?")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "feature_importance.png"), dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
# 3. LIVE PREDICTION  (this is what your teammates use)
# ----------------------------------------------------------------------------
def load_model(cfg=CONFIG):
    return joblib.load(os.path.join(cfg["out_dir"], "risk_model.joblib"))


class ZoneWorld:
    """
    The grid of zones. Every tick the zone conditions change a little and the
    model re-predicts each zone's risk.

        world = ZoneWorld()
        world.tick()
        payload = world.to_json()      # give this to robotics / allocator / UI
    """

    def __init__(self, cfg=CONFIG, bundle=None, seed=None):
        self.cfg = cfg
        bundle = bundle or load_model(cfg)
        self.model, self.names = bundle["model"], bundle["features"]
        self.rows, self.cols = cfg["grid"]["rows"], cfg["grid"]["cols"]
        self.n = self.rows * self.cols
        self.rng = np.random.default_rng(cfg["seed"] if seed is None else seed)
        self.tick_no = 0
        self.forced = set()  # zones pinned to "collapsing" (incursion button)
        self.low = np.array([cfg["features"][k]["low"] for k in self.names], float)
        self.high = np.array([cfg["features"][k]["high"] for k in self.names], float)
        # start values: mostly calm, so the map begins mostly safe/unstable
        start = self.rng.beta(2, 3, (self.n, len(self.names)))
        for j, k in enumerate(self.names):  # make "bad direction" start low-ish
            if cfg["features"][k]["danger"] == "low":
                start[:, j] = 1 - start[:, j]
        self.values = self.low + start * (self.high - self.low)
        self.risk = np.zeros(self.n, dtype=int)
        self.proba = np.zeros((self.n, 3))
        self._predict()

    # --- helpers -----------------------------------------------------------
    def zone_id(self, r, c):
        return r * self.cols + c

    def _neighbours(self, zid):
        r, c = divmod(zid, self.cols)
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            rr, cc = r + dr, c + dc
            if 0 <= rr < self.rows and 0 <= cc < self.cols:
                yield self.zone_id(rr, cc)

    def _worst_value(self, j):
        k = self.names[j]
        return self.high[j] if self.cfg["features"][k]["danger"] == "high" else self.low[j]

    def _predict(self):
        df = pd.DataFrame(self.values, columns=self.names)
        proba = self.model.predict_proba(df)
        # model may have seen fewer than 3 classes in odd configs; pad to 3
        full = np.zeros((self.n, 3))
        for col, cls in enumerate(self.model.classes_):
            full[:, cls] = proba[:, col]
        self.proba = full
        self.risk = full.argmax(axis=1)
        for z in self.forced:  # forced zones stay collapsing
            self.risk[z] = 2
            self.proba[z] = [0, 0, 1]

    # --- simulation --------------------------------------------------------
    def tick(self):
        t = self.cfg["tick"]
        span = self.high - self.low
        # 1) random wobble on every feature
        self.values += self.rng.normal(0, t["step_frac"], self.values.shape) * span
        # 2) collapsing zones damage their neighbours
        for z in np.where(self.risk == 2)[0]:
            for nb in self._neighbours(int(z)):
                for fname in t["spread_features"]:
                    if fname in self.names:
                        j = self.names.index(fname)
                        direction = 1 if self._worst_value(j) == self.high[j] else -1
                        self.values[nb, j] += direction * t["spread_frac"] * span[j] * self.rng.random()
        # 3) time moves on
        if "time_since_incursion" in self.names:
            self.values[:, self.names.index("time_since_incursion")] += t["time_step"]
        self.values = np.clip(self.values, self.low, self.high)
        for z in self.forced:  # keep forced zones at worst-case values
            for j in range(len(self.names)):
                self.values[z, j] = self._worst_value(j)
        self.tick_no += 1
        self._predict()

    # --- twist hooks -------------------------------------------------------
    def force_collapse(self, zone_id=None):
        """'New incursion' button. Random zone if none given. Returns the zone id."""
        if zone_id is None:
            candidates = [z for z in range(self.n) if z not in self.forced]
            zone_id = int(self.rng.choice(candidates))
        self.forced.add(int(zone_id))
        for j in range(len(self.names)):
            self.values[zone_id, j] = self._worst_value(j)
        self._predict()
        return int(zone_id)

    def set_feature(self, zone_id, name, value):
        """Manually change one reading (e.g. the shift-click in the UI)."""
        self.values[zone_id, self.names.index(name)] = value
        self._predict()

    def reset_forced(self):
        self.forced.clear()

    # --- output ------------------------------------------------------------
    def to_json(self, include_features=False):
        zones = []
        for z in range(self.n):
            r, c = divmod(z, self.cols)
            item = {
                "zone_id": z,
                "row": r,
                "col": c,
                "risk": LABELS[self.risk[z]],
                "risk_level": int(self.risk[z]),  # 0 safe, 1 unstable, 2 collapsing
                "confidence": round(float(self.proba[z].max()), 3),
            }
            if include_features:
                item["features"] = {k: round(float(v), 3) for k, v in zip(self.names, self.values[z])}
            zones.append(item)
        summary = {LABELS[i]: int((self.risk == i).sum()) for i in range(3)}
        return {"tick": self.tick_no, "rows": self.rows, "cols": self.cols,
                "summary": summary, "zones": zones}


def predict_zones(feature_rows, cfg=CONFIG, bundle=None):
    """
    Stateless helper. Pass a list of dicts (one per zone) with the feature
    values; get back [{"zone_id":..., "risk":...}, ...].
    """
    bundle = bundle or load_model(cfg)
    df = pd.DataFrame(feature_rows)
    ids = df["zone_id"].tolist() if "zone_id" in df else list(range(len(df)))
    X = df[bundle["features"]]
    pred = bundle["model"].predict(X)
    return [{"zone_id": int(i), "risk": LABELS[int(p)]} for i, p in zip(ids, pred)]


if __name__ == "__main__":
    train()
