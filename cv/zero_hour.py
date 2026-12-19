"""Round 3 — Zero Hour: count the displaced population of a collapsed sanctuary.

    python cv/zero_hour.py                       # Wakanda collapses
    python cv/zero_hour.py --sanctuary asgard

What it does:
  1. count_people(image) on every cv/sample_images/sanctuary_*.jpg. With no images, it
     draws synthetic crowd frames (labelled "SIMULATED FEED") so the demo always works.
  2. Groups the people it counted and places them at the edge of the collapse zone, with
     about 20% of groups critical (priority >= 2).
  3. Checks every remaining shelter for overcrowding: now, and if the displaced simply
     walked to the nearest shelter with nobody managing capacity.

Outputs (cv/outputs/):
    displaced_population.json   [{"x", "y", "priority", "group_size", "frame"}]
    displaced_meta.json         which sanctuary, how many people, which detector, simulated or not
    shelter_density.json        [{"id", "estimated_density", "status", ...}]
    annotated_*.png             every frame with a box around each person counted
    simulated_feed/*.png        the synthetic frames (only when there are no real images)

Detectors, best first:
  - YOLOv8n person detection, reused from "computer vision/inference.py", when its
    yolov8n.pt weights file is present (set CV_ALLOW_DOWNLOAD=1 to let ultralytics fetch it).
  - OpenCV HOG pedestrian detector, for real photos when YOLO is unavailable
    (HOG is not in the main OpenCV 5 package; then the blob counter is used).
  - Bright-blob counter, for the synthetic frames (they contain drawn figures, not photos).
"""

from __future__ import annotations

import glob
import importlib.util
import json
import math
import os
import random
import sys
from datetime import datetime, timezone

import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)
OUT_DIR = os.path.join(BASE_DIR, "outputs")
SIM_DIR = os.path.join(OUT_DIR, "simulated_feed")
SAMPLE_DIR = os.path.join(BASE_DIR, "sample_images")
SANCTUARIES_PATH = os.path.join(ROOT_DIR, "shared", "sanctuaries.json")
RECON_DIR = os.path.join(ROOT_DIR, "computer vision")          # teammate's YOLO recon app
YOLO_WEIGHTS = os.path.join(RECON_DIR, "yolov8n.pt")

DISPLACED_PATH = os.path.join(OUT_DIR, "displaced_population.json")
META_PATH = os.path.join(OUT_DIR, "displaced_meta.json")
DENSITY_PATH = os.path.join(OUT_DIR, "shelter_density.json")

GRID_W, GRID_H = 20, 15
COLLAPSE_RADIUS = 2            # same rule as ml/sanctuary_collapse.py
CRITICAL_SHARE = 0.20
SEED = 838
FRAMES = 3                     # simulated gate cameras
FRAME_W, FRAME_H = 640, 400
HEADER, FOOTER = 40, 30        # text bands, excluded from detection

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


def log(msg: str) -> None:
    print(f"[CV] {msg}", flush=True)


def rel(path: str) -> str:
    return os.path.relpath(path, ROOT_DIR).replace("\\", "/")


def load_sanctuaries() -> list[dict]:
    if os.path.isfile(SANCTUARIES_PATH):
        with open(SANCTUARIES_PATH, encoding="utf-8") as f:
            return json.load(f)
    log("shared/sanctuaries.json not found — using built-in sanctuary list")
    return [dict(s) for s in DEFAULT_SANCTUARIES]


# ------------------------------------------------------------------ detectors
_yolo_infer = None
_yolo_checked = False


def _load_yolo():
    """The teammate's infer() from "computer vision/inference.py", or None if unusable."""
    global _yolo_infer, _yolo_checked
    if _yolo_checked:
        return _yolo_infer
    _yolo_checked = True
    src = os.path.join(RECON_DIR, "inference.py")
    if not os.path.isfile(src):
        log("YOLO recon module not found — using OpenCV fallback")
        return None
    if not os.path.isfile(YOLO_WEIGHTS) and os.environ.get("CV_ALLOW_DOWNLOAD") != "1":
        log(f"{rel(YOLO_WEIGHTS)} not found (set CV_ALLOW_DOWNLOAD=1 to download it) — using OpenCV fallback")
        return None
    try:
        spec = importlib.util.spec_from_file_location("recon_inference", src)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _yolo_infer = module.infer
        log("Detector: YOLOv8n person detection (computer vision/inference.py)")
    except Exception as e:
        log(f"YOLO unavailable ({type(e).__name__}: {e}) — using OpenCV fallback")
    return _yolo_infer


def _detect_yolo(path: str):
    infer = _load_yolo()
    if infer is None:
        return None
    result = infer(path)
    return [(int(l), int(t), int(r - l), int(b - t)) for l, t, r, b, _c in result["boxes"]]


def _detect_hog(img: np.ndarray):
    if not hasattr(cv2, "HOGDescriptor"):  # removed from the main OpenCV 5 package
        if not getattr(_detect_hog, "warned", False):
            _detect_hog.warned = True
            log("OpenCV HOG detector not available in this OpenCV build — using the blob counter")
        return None
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    rects, _ = hog.detectMultiScale(img, winStride=(8, 8), padding=(8, 8), scale=1.05)
    return [tuple(int(v) for v in r) for r in rects]


def _detect_blobs(img: np.ndarray):
    """Bright figures on a dark, simulated feed. Header/footer text bands are ignored."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    roi = gray[HEADER:img.shape[0] - FOOTER]
    _, mask = cv2.threshold(roi, 120, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))  # join head + body
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if 80 <= cv2.contourArea(c) <= 2500 and h > w:  # upright, person-sized
            boxes.append((x, y + HEADER, w, h))
    return boxes


def count_people(image_path: str, detector: str = "auto") -> tuple[int, str]:
    """Count people in an image and save an annotated copy to cv/outputs/.

    detector: "auto" (YOLO, else HOG), "yolo", "hog" or "blob" (simulated frames).
    Returns (count, annotated_image_path).
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"cannot read image {image_path}")

    boxes, used = None, detector
    if detector in ("auto", "yolo"):
        boxes, used = _detect_yolo(image_path), "yolo"
    if boxes is None and detector in ("auto", "yolo", "hog"):
        boxes, used = _detect_hog(img), "hog"  # None if HOG isn't available
    if boxes is None:
        boxes, used = _detect_blobs(img), "blob"

    out = img.copy()
    for x, y, w, h in boxes:
        cv2.rectangle(out, (x, y), (x + w, y + h), (60, 60, 255), 2)
    label = f"PEOPLE: {len(boxes)}  [{used.upper()}]"
    cv2.rectangle(out, (out.shape[1] - 250, out.shape[0] - FOOTER + 4), (out.shape[1] - 6, out.shape[0] - 6), (20, 20, 20), -1)
    cv2.putText(out, label, (out.shape[1] - 244, out.shape[0] - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (90, 230, 255), 1, cv2.LINE_AA)

    os.makedirs(OUT_DIR, exist_ok=True)
    name = os.path.splitext(os.path.basename(image_path))[0]
    annotated = os.path.join(OUT_DIR, f"annotated_{name}.png")
    cv2.imwrite(annotated, out)
    count_people.last_detector = used
    count_people.last_boxes = boxes
    return len(boxes), annotated


count_people.last_detector = None
count_people.last_boxes = []


# ------------------------------------------------------------------ synthetic feed
def _draw_person(img, x, y, color, rng):
    """A thermal-style figure: head, torso, legs. (x, y) = top of the head."""
    cv2.circle(img, (x, y + 5), 5, color, -1, cv2.LINE_AA)
    cv2.rectangle(img, (x - 5, y + 11), (x + 5, y + 28), color, -1)
    stride = rng.randint(-3, 3)
    cv2.line(img, (x - 3, y + 28), (x - 4 + stride, y + 40), color, 3, cv2.LINE_AA)
    cv2.line(img, (x + 3, y + 28), (x + 4 - stride, y + 40), color, 3, cv2.LINE_AA)


def make_synthetic_frames(n_people: int, place: str, seed: int = SEED) -> list[tuple[str, int]]:
    """Draw n_people across FRAMES gate cameras. Returns [(path, people_drawn)]."""
    rng = random.Random(seed)
    os.makedirs(SIM_DIR, exist_ok=True)
    for old in glob.glob(os.path.join(SIM_DIR, "*.png")):
        os.remove(old)
    split = [n_people // FRAMES + (1 if i < n_people % FRAMES else 0) for i in range(FRAMES)]
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
    frames = []
    for k, n in enumerate(split, start=1):
        noise = np.random.default_rng(seed + k).integers(0, 28, (FRAME_H, FRAME_W, 1), dtype=np.uint8)
        img = np.concatenate([noise, noise, noise + 6], axis=2)   # dark, slightly warm static
        for _ in range(14):  # rubble: dim polygons, below the detection threshold
            cx, cy = rng.randint(0, FRAME_W), rng.randint(HEADER, FRAME_H - FOOTER)
            pts = np.array([[cx + rng.randint(-40, 40), cy + rng.randint(-20, 20)] for _ in range(5)], np.int32)
            shade = rng.randint(35, 70)
            cv2.fillPoly(img, [pts], (shade, shade, shade + 5))

        # Place figures on a jittered lattice so they never touch.
        slots = [(x, y) for y in range(HEADER + 12, FRAME_H - FOOTER - 48, 58) for x in range(30, FRAME_W - 30, 44)]
        for x, y in rng.sample(slots, n):
            heat = rng.randint(190, 255)
            _draw_person(img, x + rng.randint(-8, 8), y + rng.randint(-6, 6), (40, heat - 60, heat), rng)

        cv2.rectangle(img, (0, 0), (FRAME_W, HEADER - 6), (10, 10, 30), -1)
        cv2.putText(img, f"SIMULATED FEED // {place.upper()} GATE {k}", (10, 23),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 60, 255), 2, cv2.LINE_AA)
        cv2.putText(img, stamp, (FRAME_W - 190, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (140, 140, 160), 1, cv2.LINE_AA)
        path = os.path.join(SIM_DIR, f"sanctuary_sim_{k}.png")
        cv2.imwrite(path, img)
        frames.append((path, n))
    return frames


# ------------------------------------------------------------------ displaced groups
def edge_cells(center: tuple[int, int]) -> list[tuple[int, int]]:
    """In-bounds cells just outside the collapse radius, ordered by angle around it."""
    cx, cy = center
    cells = [(x, y) for y in range(GRID_H) for x in range(GRID_W)
             if COLLAPSE_RADIUS < math.hypot(x - cx, y - cy) <= COLLAPSE_RADIUS + 1.25]
    return sorted(cells, key=lambda c: math.atan2(c[1] - cy, c[0] - cx))


def group_people(per_frame: list[int], center: tuple[int, int], seed: int = SEED) -> list[dict]:
    """Split each frame's people into groups of 1–4 and place them along the collapse edge."""
    rng = random.Random(seed)
    edge = edge_cells(center)
    groups = []
    for k, n in enumerate(per_frame):
        # Each camera watches one stretch of the perimeter.
        sector = edge[k * len(edge) // max(1, len(per_frame)):(k + 1) * len(edge) // max(1, len(per_frame))] or edge
        left, i = n, 0
        while left > 0:
            size = min(left, rng.choice((1, 2, 2, 3, 3, 4)))
            x, y = sector[i % len(sector)]
            groups.append({"x": x, "y": y, "priority": 1.0, "group_size": size, "frame": k + 1})
            left -= size
            i += 1
    # About 20% of groups are critical (injured), chosen at random.
    n_critical = max(1, round(CRITICAL_SHARE * len(groups))) if groups else 0
    critical = set(rng.sample(range(len(groups)), n_critical))
    for i, g in enumerate(groups):
        g["priority"] = rng.choice((2.0, 3.0)) if i in critical else rng.choice((0.5, 1.0))
    return groups


def shelter_density(sanctuaries: list[dict], collapsed_id: str, groups: list[dict]) -> list[dict]:
    """Occupancy of every remaining shelter now, and if the displaced went to the nearest one unmanaged."""
    remaining = [s for s in sanctuaries if s["id"] != collapsed_id and s.get("status", "active") != "collapsed"]
    projected = {s["id"]: int(s.get("occupants", 0)) for s in remaining}
    for g in groups:
        if remaining:
            nearest = min(remaining, key=lambda s: math.hypot(s["x"] - g["x"], s["y"] - g["y"]))
            projected[nearest["id"]] += g["group_size"]

    def status(d):
        return "OVERCROWDED" if d > 1.0 else "NEAR CAPACITY" if d >= 0.85 else "OK"

    out = []
    for s in remaining:
        cap = max(1, int(s["capacity"]))
        now = int(s.get("occupants", 0)) / cap
        later = projected[s["id"]] / cap
        out.append({
            "id": s["id"], "name": s["name"], "capacity": s["capacity"], "occupants": s.get("occupants", 0),
            "estimated_density": round(now, 3), "status": status(now),
            "projected_occupants_unmanaged": projected[s["id"]],
            "projected_density_unmanaged": round(later, 3), "projected_status_unmanaged": status(later),
        })
    return out


# ------------------------------------------------------------------ pipeline
def run_zero_hour(collapsed_id: str = "wakanda", seed: int = SEED, people=None) -> dict:
    sanctuaries = load_sanctuaries()
    site = next((s for s in sanctuaries if s["id"] == collapsed_id), None)
    if site is None:
        raise ValueError(f"unknown sanctuary {collapsed_id!r}; expected one of {[s['id'] for s in sanctuaries]}")
    center = (int(site["x"]), int(site["y"]))

    images = sorted(glob.glob(os.path.join(SAMPLE_DIR, "sanctuary_*.jpg")))
    simulated = not images
    if simulated:
        n = int(site.get("occupants", 0)) if people is None else int(people)
        log(f"No cv/sample_images/sanctuary_*.jpg — generating a SIMULATED FEED of {n} people at {site['name']}")
        frames = make_synthetic_frames(n, site["name"], seed)
        detector = "blob"
    else:
        log(f"Scanning {len(images)} sanctuary image(s) from cv/sample_images/")
        frames = [(p, None) for p in images]
        detector = "auto"

    per_frame, detectors, annotated = [], set(), []
    for path, truth in frames:
        count, out = count_people(path, detector)
        per_frame.append(count)
        detectors.add(count_people.last_detector)
        annotated.append(rel(out))
        check = "" if truth is None else f" (drawn: {truth})"
        log(f"  {os.path.basename(path)}: {count} people{check} -> {rel(out)}")

    groups = group_people(per_frame, center, seed)
    total = sum(g["group_size"] for g in groups)
    critical = sum(g["group_size"] for g in groups if g["priority"] >= 2)
    log(f"Displaced population: {total} people in {len(groups)} groups, {critical} critical, "
        f"at the edge of the {site['name']} collapse zone")

    density = shelter_density(sanctuaries, collapsed_id, groups)
    for d in density:
        log(f"  {d['name']:<18} now {d['estimated_density']:.0%} ({d['status']}), "
            f"unmanaged {d['projected_density_unmanaged']:.0%} ({d['projected_status_unmanaged']})")

    meta = {
        "collapsed_id": collapsed_id, "center": list(center), "displaced_count": total,
        "groups": len(groups), "critical_people": critical, "simulated": simulated,
        "detector": sorted(detectors), "frames": annotated,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    for path, data in ((DISPLACED_PATH, groups), (META_PATH, meta), (DENSITY_PATH, density)):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    log(f"Saved {rel(DISPLACED_PATH)}, {rel(DENSITY_PATH)}")
    return {"displaced": groups, "meta": meta, "shelter_density": density}


if __name__ == "__main__":
    import argparse

    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    p = argparse.ArgumentParser(description="Zero Hour: count the displaced population of a collapsed sanctuary.")
    p.add_argument("--sanctuary", default="wakanda")
    p.add_argument("--people", type=int, default=None, help="people in the simulated feed (default: its occupants)")
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args()
    run_zero_hour(args.sanctuary, args.seed, args.people)
