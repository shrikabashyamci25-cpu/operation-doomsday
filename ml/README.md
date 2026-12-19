# AI/ML module: Reality Stability Predictor

Gives every grid zone a risk label: safe / unstable / collapsing.
Grid is 15 rows x 20 cols (change in CONFIG["grid"] in risk_model.py).
zone_id = row * 20 + col

## Setup (once)
    pip install -r requirements.txt
    python risk_model.py        # trains the model, prints accuracy

## Option A: call from Python (simplest)
    import risk_model as rm
    world = rm.ZoneWorld()
    world.tick()                 # one simulation step
    data = world.to_json()       # dict, see format below
    world.force_collapse()       # "new incursion" (random zone) or force_collapse(zone_id)

## Option B: call over HTTP
    python api.py                # runs on http://localhost:5001
    GET  /risk              current zones (no tick)
    POST /tick              advance one tick
    POST /force_collapse    optional body {"zone_id": 12}
    POST /set_feature       {"zone_id": 5, "name": "radiation", "value": 0.9}
    POST /reset             optional {"seed": 7}
    GET  /metrics           accuracy, confusion matrix, feature importance

## JSON format
    {"tick": 15, "rows": 15, "cols": 20,
     "summary": {"safe": 162, "unstable": 126, "collapsing": 12},
     "zones": [{"zone_id": 0, "row": 0, "col": 0,
                "risk": "safe", "risk_level": 0, "confidence": 0.69}, ...]}

risk_level: 0 = safe, 1 = unstable, 2 = collapsing

## Who uses what
- Robotics: treat risk_level == 2 as walls in A*. Re-plan whenever a zone becomes 2.
- Resources: use risk_level (0/1/2) as the severity factor.
- UI / CV: colour cells by risk; /metrics feeds the accuracy panel.

## Twist hooks
- New threat type: add one entry to CONFIG["features"] (and lower the other weights so all sum to ~1), then run risk_model.py again.
- New incursion: world.force_collapse()
