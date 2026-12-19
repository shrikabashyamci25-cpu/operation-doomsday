"""Flask API for the zone classifier (port 5001).

POST /predict   body (all optional): {"grid_w": 20, "grid_h": 15, "seed": 7}
             -> {"risk_map": {...}, "zone_details": {...}}
POST /collapse  body (optional): {"sanctuary_id": "wakanda"}
             -> {"risk_map": {...after collapse...}, "sanctuary_suitability": [...], "meta": {...}}
                and writes ml/outputs/risk_map_after_collapse.json + sanctuary_suitability.json
"""

from __future__ import annotations

from flask import Flask, jsonify, request
from flask_cors import CORS

from predict_grid import load_model, predict_grid

MAX_CELLS = 10_000

app = Flask(__name__)
CORS(app)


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

    risk_map, zone_details = predict_grid(grid_w, grid_h, seed)
    return jsonify({"risk_map": risk_map, "zone_details": zone_details})


@app.post("/collapse")
def collapse():
    """Round 3 — Zero Hour: collapse a sanctuary and re-rate the remaining shelters."""
    from sanctuary_collapse import predict_after_collapse

    body = request.get_json(silent=True) or {}
    if not isinstance(body, dict):
        return jsonify({"error": "expected a JSON object"}), 400
    sanctuary_id = body.get("sanctuary_id", "wakanda")
    if not isinstance(sanctuary_id, str):
        return jsonify({"error": "sanctuary_id must be a string"}), 400
    try:
        result = predict_after_collapse(sanctuary_id)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:  # always JSON, never an HTML error page
        return jsonify({"error": f"{type(e).__name__}: {e}"}), 500
    return jsonify({
        "risk_map": result["risk_map"],
        "sanctuary_suitability": result["sanctuary_suitability"],
        "meta": result["meta"],
    })


if __name__ == "__main__":
    load_model()  # fail fast if the model hasn't been trained
    app.run(port=5001, debug=True)
