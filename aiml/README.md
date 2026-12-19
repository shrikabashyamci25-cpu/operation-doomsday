# ML module: Reality Stability Predictor (live risk map)

Gives every grid zone a risk label: safe / unstable / collapsing.
Grid is 15 rows x 20 cols. Key format for drones: "x,y" (x = column, y = row).

## Run (from the ml/ folder)
    python -m pip install -r requirements.txt
    python risk_model.py      # trains the model, prints accuracy, saves plots
    python risk_api.py        # serves http://127.0.0.1:5001

NOTE: ml/api.py (older version) also uses port 5001. Run only ONE of them.

## What the drones use
    POST /predict   {"grid_w": 20, "grid_h": 15}
    -> {"risk_map": {"x,y": "safe|unstable|collapsing"}, "zone_details": {...}, "tick": n, "summary": {...}}
Each /predict call advances the simulation one tick, so collapse spreads over time.

## Doom panel / UI endpoints
    GET  /risk              current map (does not advance)
    POST /tick              advance one tick
    POST /force_collapse    optional {"zone_id": 12} or {"x": 3, "y": 4}  (new incursion)
    POST /set_feature       {"zone_id": 5, "name": "radiation", "value": 0.9}
    POST /reset             optional {"seed": 7}
    GET  /metrics           accuracy, confusion matrix, feature importance

## Twist hooks
- New threat type: add one entry to CONFIG["features"] in risk_model.py (lower other weights so they sum to ~1), then run risk_model.py again.
- New incursion: POST /force_collapse

## Results (for judges)
Accuracy 86.7% on unseen data. Errors only between neighbouring levels
(never safe <-> collapsing). Top features: structural_integrity, reality_distortion.
Run `python demo.py` to render output/demo.gif.
