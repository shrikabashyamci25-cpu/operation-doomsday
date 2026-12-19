"""
Tiny Flask API around the risk model.  Run:  python api.py   (port 5001)

GET  /risk                      -> current zones + risk (no tick)
POST /tick                      -> advance one tick, return zones
POST /force_collapse            -> body {"zone_id": 12} (optional) -> collapses that zone
POST /reset                     -> fresh world (optional body {"seed": 7})
POST /set_feature               -> body {"zone_id": 5, "name": "radiation", "value": 0.9}
GET  /metrics                   -> accuracy, confusion matrix, feature importance
"""
import json
import os

from flask import Flask, jsonify, request

import risk_model as rm

app = Flask(__name__)
if not os.path.exists(os.path.join(rm.CONFIG["out_dir"], "risk_model.joblib")):
    rm.train(verbose=False)
world = rm.ZoneWorld()


@app.after_request
def cors(resp):  # lets the HTML/JS front-end call this from another port
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return resp


@app.get("/risk")
def risk():
    return jsonify(world.to_json())


@app.post("/tick")
def tick():
    world.tick()
    return jsonify(world.to_json())


@app.post("/force_collapse")
def force_collapse():
    zid = (request.get_json(silent=True) or {}).get("zone_id")
    forced = world.force_collapse(zid)
    return jsonify({"forced_zone": forced, **world.to_json()})


@app.post("/set_feature")
def set_feature():
    b = request.get_json(force=True)
    world.set_feature(int(b["zone_id"]), b["name"], float(b["value"]))
    return jsonify(world.to_json())


@app.post("/reset")
def reset():
    global world
    seed = (request.get_json(silent=True) or {}).get("seed")
    world = rm.ZoneWorld(seed=seed)
    return jsonify(world.to_json())


@app.get("/metrics")
def metrics():
    with open(os.path.join(rm.CONFIG["out_dir"], "metrics.json")) as fh:
        return jsonify(json.load(fh))


if __name__ == "__main__":
    app.run(port=5001, debug=False)
