"""Flask server for the rescue-drone simulation viewer, plus integration hooks
for the ML (threat map) and CV (survivor detection) teammates.

See README_INTEGRATION.md for every endpoint and data format.
"""

from __future__ import annotations

import threading

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from werkzeug.exceptions import HTTPException

from config import (
    CV_SURVIVORS_PATH,
    DEMO_SEED,
    DEMO_TICK_MS,
    GRID_H,
    GRID_W,
    ML_API_URL,
    ML_RISK_PATH,
    RISK_REFRESH_TICKS,
    SAMPLE_RISK_PATH,
    SAMPLE_SURVIVORS_PATH,
    STATIC_DIR,
)
from integrations import MLFeed, display_path, read_json, resolve_path
from swarm import SwarmController
from world import World

# STATIC_DIR is absolute (built from BASE_DIR in config.py), so this works from any cwd.
app = Flask(__name__, static_folder=STATIC_DIR)
CORS(app)


# --------------------------------------------------------------- JSON errors
# Every route answers in JSON, even when it crashes, so the viewer shows the real
# message instead of failing on Flask's HTML error page ("Unexpected token '<'").
# These app-wide handlers act as a try/except around every route, including any added later.
@app.errorhandler(HTTPException)
def _http_error(e: HTTPException):
    return jsonify({"error": f"{e.code} {e.name}: {e.description}"}), e.code


@app.errorhandler(Exception)
def _unexpected_error(e: Exception):
    app.logger.exception("Unhandled error in %s %s", request.method, request.path)
    return jsonify({"error": f"{type(e).__name__}: {e}"}), 500

# Background poller for the ML API; the sim reads its cached map every RISK_REFRESH_TICKS.
ml_feed = MLFeed(ML_API_URL or None, GRID_W, GRID_H)


def make_sim(seed) -> SwarmController:
    return SwarmController(
        World.random(seed=seed),
        seed=seed,
        risk_provider=ml_feed.provider if ML_API_URL else None,
        risk_refresh_ticks=RISK_REFRESH_TICKS,
    )


sim = make_sim(42)
# The dev server handles requests on several threads; one lock keeps the sim consistent.
lock = threading.Lock()


@app.before_request
def _start_ml_feed():
    # Started on the first request, so Flask's reloader parent process never polls.
    ml_feed.start()


def _state(full_events: bool = False):
    """JSON response with the sim state. Caller holds the lock."""
    sim.ml_online = ml_feed.online if ML_API_URL else False
    data = sim.state(full_events=full_events)
    data["demo"]["tick_ms"] = DEMO_TICK_MS
    return jsonify(data)


def _bad_request(msg: str, code: int = 400):
    return jsonify({"error": msg}), code


# ------------------------------------------------------------------ core sim
@app.get("/")
def index():
    return send_from_directory(STATIC_DIR, "viewer.html")


@app.get("/state")
def state():
    with lock:
        return _state()


@app.get("/export_state")
def export_state():
    """Everything, including the full event log (not just the last 15)."""
    with lock:
        return _state(full_events=True)


@app.get("/metrics")
def metrics():
    with lock:
        return jsonify(sim.metrics())


@app.post("/step")
def step():
    with lock:
        sim.step()
        return _state()


@app.post("/reset")
def reset():
    global sim
    body = request.get_json(silent=True) or {}
    seed = body.get("seed", 42) if isinstance(body, dict) else 42
    try:
        seed = int(seed) if seed is not None else None
    except (TypeError, ValueError):
        return _bad_request("seed must be an integer")
    with lock:
        sim = make_sim(seed)
        sim.log("RESET", f"New world generated (seed {seed})")
        return _state()


@app.post("/demo")
def demo():
    """Reset to DEMO_SEED and install the scripted OPERATION LAST SANCTUARY demo."""
    global sim
    with lock:
        sim = make_sim(DEMO_SEED)
        sim.run_demo_script()
        return _state()


# type -> allowed param names (None = validated by the controller)
CRISES = {
    "destroy": {"drone_id"},
    "incursion": {"n"},
    "blackout": set(),
    "restore": set(),
    "wave": {"k"},
    "snap": set(),
    "custom": None,
}


@app.post("/crisis")
def crisis():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return _bad_request('expected JSON object {"type": ..., "params": {...}}')
    kind = body.get("type")
    params = body.get("params") or {}
    if kind not in CRISES:
        return _bad_request(f"unknown crisis type {kind!r}; expected one of {sorted(CRISES)}")
    if not isinstance(params, dict):
        return _bad_request("params must be an object")
    unknown = set(params) - CRISES[kind] if CRISES[kind] is not None else set()
    if unknown:
        return _bad_request(f"unknown params for {kind!r}: {sorted(unknown)}")

    with lock:
        try:
            if kind == "destroy":
                drone_id = params.get("drone_id")
                sim.crisis_destroy_drone(None if drone_id is None else int(drone_id))
            elif kind == "incursion":
                sim.crisis_incursion(int(params.get("n", 6)))
            elif kind == "blackout":
                sim.crisis_comms_blackout(on=True)
            elif kind == "restore":
                sim.crisis_comms_blackout(on=False)
            elif kind == "wave":
                sim.crisis_new_wave(int(params.get("k", 5)))
            elif kind == "snap":
                sim.crisis_snap()
            elif kind == "custom":
                sim.crisis_custom(params)
        except (TypeError, ValueError) as e:
            return _bad_request(str(e))
        return _state()


# ------------------------------------------------------- push data (JSON body)
@app.post("/load_risk")
def load_risk():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return _bad_request('expected JSON object {"x,y": "safe"|"unstable"|"collapsing"}')
    with lock:
        try:
            changed = sim.apply_risk_map(body)
        except ValueError as e:
            return _bad_request(str(e))
        sim.log("INTEL", f"Risk map received: {changed} zone(s) changed")
        return _state()


@app.post("/load_survivors")
def load_survivors():
    body = request.get_json(silent=True)
    if not isinstance(body, list):
        return _bad_request('expected JSON list [{"x":..,"y":..,"priority":..}]')
    with lock:
        return _apply_survivors(body, "request body")


def _apply_survivors(data, source: str):
    """Caller holds the lock."""
    try:
        sim.world.load_survivors(data)
    except (ValueError, KeyError, TypeError) as e:
        return _bad_request(f"bad survivor data in {source}: {e}")
    sim.log("INTEL", f"📷 Survivor scan loaded from {source}: {len(data)} survivor(s)")
    sim.on_world_changed(survivors_replaced=True)
    return _state()


# ------------------------------------------------------- pull data (files / ML API)
@app.post("/load_risk_file")
def load_risk_file():
    try:
        path, used_sample = resolve_path(ML_RISK_PATH, SAMPLE_RISK_PATH)
        risk_map = read_json(path)
    except FileNotFoundError as e:
        return _bad_request(f"risk map file: {e}", 404)
    except ValueError as e:
        return _bad_request(str(e))
    if not isinstance(risk_map, dict):
        return _bad_request(f'{display_path(path)} must be a JSON object {{"x,y": risk}}')
    with lock:
        if used_sample:
            sim.log("SAMPLE_DATA", f"📦 Using sample data — {display_path(ML_RISK_PATH)} not found")
        try:
            changed = sim.apply_risk_map(risk_map)
        except ValueError as e:
            return _bad_request(f"{display_path(path)}: {e}")
        sim.log("INTEL", f"🧠 Threat map loaded from {display_path(path)} ({changed} zones changed)")
        return _state()


@app.post("/load_survivors_file")
def load_survivors_file():
    try:
        path, used_sample = resolve_path(CV_SURVIVORS_PATH, SAMPLE_SURVIVORS_PATH)
        data = read_json(path)
    except FileNotFoundError as e:
        return _bad_request(f"survivors file: {e}", 404)
    except ValueError as e:
        return _bad_request(str(e))
    if not isinstance(data, list):
        return _bad_request(f'{display_path(path)} must be a JSON list [{{"x","y","priority"}}]')
    with lock:
        if used_sample:
            sim.log("SAMPLE_DATA", f"📦 Using sample data — {display_path(CV_SURVIVORS_PATH)} not found")
        return _apply_survivors(data, display_path(path))


@app.post("/refresh_risk")
def refresh_risk():
    """Fetch the live threat map from the ML API now. Offline -> keeps the current map."""
    ml_feed.poll_once()  # fresh fetch, outside the sim lock (may take up to the timeout)
    with lock:
        sim.refresh_risk(manual=True)
        return _state()


@app.get("/ml_status")
def ml_status():
    """Last known ML API status from the background poller (never blocks)."""
    return jsonify({
        "ml_online": bool(ml_feed.online) if ML_API_URL else False,
        "checked": ml_feed.online is not None,
        "ml_api_url": ML_API_URL or None,
        "error": ml_feed.error,
    })


if __name__ == "__main__":
    app.run(port=5000, debug=True)
