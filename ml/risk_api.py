"""
Live risk API (port 5001) - drop-in compatible with robotics/integrations.py.

The drone code polls   POST /predict   {"grid_w": 20, "grid_h": 15}
and reads              {"risk_map": {"x,y": "safe" | "unstable" | "collapsing"}}
(x = column, y = row).

Unlike a one-shot random map, this keeps ONE persistent world that evolves:
every /predict call advances the simulation, so collapse spreads over time and
the drones have something real to replan around.

Run (from the ml/ folder):   python risk_api.py
NOTE: ml/api.py also uses port 5001 - run only ONE of them.

Extra endpoints (Doom panel / UI / judges):
  POST /predict          body optional {"grid_w","grid_h","seed","advance"(default true)}
  GET  /risk             current map, does NOT advance
  POST /tick             advance one tick
  POST /force_collapse   body optional {"zone_id": 12} or {"x": 3, "y": 4}
  POST /set_feature      {"zone_id": 5, "name": "radiation", "value": 0.9}
  POST /reset            optional {"seed": 7}
  GET  /metrics          accuracy, confusion matrix, feature importance
"""
import copy
import json
import os

from flask import Flask, jsonify, request
from flask_cors import CORS

import risk_model as rm

app = Flask(__name__)
CORS(app)

MAX_CELLS = 10_000

if not os.path.exists(os.path.join(rm.CONFIG["out_dir"], "risk_model.joblib")):
    rm.train(verbose=False)
_BUNDLE = rm.load_model()
_world = None


def get_world(grid_w=None, grid_h=None, seed=None, rebuild=False):
    """One shared world. Rebuilt only if the grid size changes, a seed is given, or asked."""
    global _world
    w = grid_w or rm.CONFIG["grid"]["cols"]
    h = grid_h or rm.CONFIG["grid"]["rows"]
    if rebuild or seed is not None or _world is None or (_world.cols, _world.rows) != (w, h):
        cfg = copy.deepcopy(rm.CONFIG)
        cfg["grid"] = {"rows": h, "cols": w}
        _world = rm.ZoneWorld(cfg, bundle=_BUNDLE, seed=seed)
    return _world


def payload(world, extra=None):
    """Robotics format (x,y keys) + my richer per-zone data."""
    data = world.to_json(include_features=True)
    risk_map, details = {}, {}
    for z in data["zones"]:
        key = f'{z["col"]},{z["row"]}'  # x = col, y = row
        risk_map[key] = z["risk"]
        details[key] = {
            "status": z["risk"],
            "risk_level": z["risk_level"],
            "confidence": z["confidence"],
            "population_density": z["features"].get("population_density"),
            "features": z["features"],
        }
    out = {"risk_map": risk_map, "zone_details": details, "tick": data["tick"],
           "rows": data["rows"], "cols": data["cols"], "summary": data["summary"]}
    if extra:
        out.update(extra)
    return out


@app.post("/predict")
def predict():
    body = request.get_json(silent=True) or {}
    if not isinstance(body, dict):
        return jsonify({"error": "expected a JSON object"}), 400
    try:
        grid_w = int(body.get("grid_w", 20))
        grid_h = int(body.get("grid_h", 15))
        seed = body.get("seed")
        seed = None if seed is None else int(seed)
    except (TypeError, ValueError):
        return jsonify({"error": "grid_w, grid_h and seed must be integers"}), 400
    if grid_w < 1 or grid_h < 1 or grid_w * grid_h > MAX_CELLS:
        return jsonify({"error": f"grid must be at least 1x1 and at most {MAX_CELLS} cells"}), 400
    world = get_world(grid_w, grid_h, seed)
    if body.get("advance", True):
        world.tick()
    return jsonify(payload(world))


@app.get("/risk")
def risk():
    return jsonify(payload(get_world()))


@app.post("/tick")
def tick():
    world = get_world()
    world.tick()
    return jsonify(payload(world))


@app.post("/force_collapse")
def force_collapse():
    world = get_world()
    b = request.get_json(silent=True) or {}
    zid = b.get("zone_id")
    if zid is None and "x" in b and "y" in b:
        zid = world.zone_id(int(b["y"]), int(b["x"]))
    forced = world.force_collapse(zid)
    r, c = divmod(forced, world.cols)
    return jsonify(payload(world, {"forced_zone": forced, "x": c, "y": r}))


@app.post("/set_feature")
def set_feature():
    world = get_world()
    b = request.get_json(force=True)
    world.set_feature(int(b["zone_id"]), b["name"], float(b["value"]))
    return jsonify(payload(world))


@app.post("/reset")
def reset():
    seed = (request.get_json(silent=True) or {}).get("seed")
    return jsonify(payload(get_world(seed=seed, rebuild=True)))


@app.get("/metrics")
def metrics():
    with open(os.path.join(rm.CONFIG["out_dir"], "metrics.json")) as fh:
        return jsonify(json.load(fh))


if __name__ == "__main__":
    app.run(port=5001, debug=False)
