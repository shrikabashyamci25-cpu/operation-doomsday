"""Train the Avengers Protocol zone classifier and save evaluation charts."""

from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # render to files, no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from generate_dataset import CLASSES, DATA_PATH, FEATURES, generate

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "models" / "zone_model.joblib"
OUT_DIR = ROOT / "outputs"

# Dark sci-fi palette
BG = "#0b0f1a"
PANEL = "#111827"
TEXT = "#d7e3f4"
GRID = "#24324a"
CYAN = "#3ee6ff"
RED = "#ff4d5e"
GOLD = "#ffc83d"


def make_model() -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1)


def _style(ax, fig):
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=TEXT)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.title.set_color(TEXT)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)


def plot_confusion(cm: np.ndarray, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    _style(ax, fig)
    cmap = LinearSegmentedColormap.from_list("legion", [PANEL, "#155e75", CYAN])
    im = ax.imshow(cm, cmap=cmap)
    ax.set_xticks(range(len(CLASSES)), CLASSES)
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Zone classifier — confusion matrix", pad=12, fontweight="bold")

    row_tot = cm.sum(axis=1, keepdims=True)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            on_diag = i == j
            color = BG if cm[i, j] > cm.max() * 0.55 else (TEXT if on_diag else RED if cm[i, j] else GRID)
            ax.text(j, i, f"{cm[i, j]}\n{cm[i, j] / row_tot[i, 0]:.0%}",
                    ha="center", va="center", color=color, fontsize=11, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(colors=TEXT)
    cbar.outline.set_edgecolor(GRID)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=BG)
    plt.close(fig)


def plot_importance(model: RandomForestClassifier, path: Path) -> None:
    imp = pd.Series(model.feature_importances_, index=FEATURES).sort_values()
    # Rank colours: top 3 red, next 3 gold, rest cyan.
    rank = imp.rank(ascending=False)
    colors = [RED if r <= 3 else GOLD if r <= 6 else CYAN for r in rank]

    fig, ax = plt.subplots(figsize=(8, 5))
    _style(ax, fig)
    bars = ax.barh(imp.index, imp.values, color=colors)
    ax.bar_label(bars, fmt="%.3f", padding=4, color=TEXT, fontsize=9)
    ax.set_xlabel("Importance (mean decrease in impurity)")
    ax.set_title("What tells F.R.I.D.A.Y. a zone is failing", pad=12, fontweight="bold")
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xlim(0, imp.max() * 1.18)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=BG)
    plt.close(fig)


def main() -> None:
    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH)
    else:
        print(f"{DATA_PATH.name} not found — generating it.")
        df = generate()
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(DATA_PATH, index=False)

    X, y = df[FEATURES], df["zone_status"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    model = make_model()
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    print(f"Test accuracy: {accuracy_score(y_test, pred):.4f}\n")
    print(classification_report(y_test, pred, labels=CLASSES, digits=3))

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(make_model(), X, y, cv=cv, scoring="accuracy", n_jobs=-1)
    print(f"5-fold CV accuracy: {scores.mean():.4f} ± {scores.std():.4f}  ({', '.join(f'{s:.3f}' for s in scores)})")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_confusion(confusion_matrix(y_test, pred, labels=CLASSES), OUT_DIR / "confusion_matrix.png")
    plot_importance(model, OUT_DIR / "feature_importance.png")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    print(f"\nSaved {OUT_DIR.name}/confusion_matrix.png, {OUT_DIR.name}/feature_importance.png")
    print(f"Saved model -> {MODEL_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
