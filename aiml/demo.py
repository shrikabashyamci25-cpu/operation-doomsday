"""
Visual demo of the AI/ML module (no UI needed).
Runs the simulation, fires a 'new incursion' halfway, saves demo.gif + demo_filmstrip.png
Run:  python demo.py
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from PIL import Image

import risk_model as rm

OUT = rm.CONFIG["out_dir"]
os.makedirs(OUT, exist_ok=True)
CMAP = ListedColormap(["#1b3a4b", "#c9a227", "#b5222d"])  # safe, unstable, collapsing
TICKS = 24
INCURSION_AT = 12


def draw(world, title, forced_zone=None):
    fig, ax = plt.subplots(figsize=(7.2, 5.6), facecolor="#0a1120")
    ax.set_facecolor("#0a1120")
    grid = world.risk.reshape(world.rows, world.cols)
    ax.imshow(grid, cmap=CMAP, vmin=0, vmax=2)
    ax.set_xticks(np.arange(-0.5, world.cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, world.rows, 1), minor=True)
    ax.grid(which="minor", color="#0a1120", linewidth=0.8)
    ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
    if forced_zone is not None:
        r, c = divmod(forced_zone, world.cols)
        ax.add_patch(plt.Rectangle((c - .5, r - .5), 1, 1, fill=False, ec="#6ff", lw=2.5))
    s = world.to_json()["summary"]
    ax.set_title(f"{title}\nsafe {s['safe']}   unstable {s['unstable']}   collapsing {s['collapsing']}",
                 color="#9fe", fontsize=11, family="monospace")
    ax.legend(handles=[Patch(color="#1b3a4b", label="safe"), Patch(color="#c9a227", label="unstable"),
                       Patch(color="#b5222d", label="collapsing")],
              loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3, frameon=False,
              labelcolor="white", fontsize=9)
    fig.tight_layout()
    fig.canvas.draw()
    img = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3])
    plt.close(fig)
    return img


def main():
    if not os.path.exists(os.path.join(OUT, "risk_model.joblib")):
        rm.train(verbose=False)
    world = rm.ZoneWorld()
    frames, forced = [draw(world, "Tick 0")], None
    for t in range(1, TICKS + 1):
        note = ""
        if t == INCURSION_AT:
            forced = world.force_collapse()
            note = f"  <- NEW INCURSION (zone {forced})"
        world.tick()
        frames.append(draw(world, f"Tick {t}{note}", forced))
    frames[0].save(os.path.join(OUT, "demo.gif"), save_all=True, append_images=frames[1:],
                   duration=350, loop=0)
    # filmstrip of 4 key frames
    idx = [0, INCURSION_AT - 1, INCURSION_AT, TICKS]
    strip = Image.new("RGB", (frames[0].width * 2, frames[0].height * 2))
    for k, i in enumerate(idx):
        strip.paste(frames[i], ((k % 2) * frames[0].width, (k // 2) * frames[0].height))
    strip.save(os.path.join(OUT, "demo_filmstrip.png"))
    print("Saved demo.gif and demo_filmstrip.png in", OUT)


if __name__ == "__main__":
    main()
