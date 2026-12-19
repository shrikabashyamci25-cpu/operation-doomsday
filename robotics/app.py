"""Flask server for the rescue-drone simulation viewer, plus integration hooks
for the ML (threat map) and CV (survivor detection) teammates.

See README_INTEGRATION.md for every endpoint and data format.
"""

from __future__ import annotations

import os
import time
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from werkzeug.exceptions import HTTPException

from config import (
    CV_SURVIVORS_PATH,
    CV_ZERO_HOUR_SCRIPT,
    INTEGRATION_RUN_TIMEOUT_S,
    ML_COLLAPSE_SCRIPT,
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
    UI_DIR,
    ZERO_HOUR_PRIMARY_FIRST,
    ZERO_HOUR_TICK,
)
from integrations import MLFeed, display_path, read_json, resolve_path
from swarm import SwarmController
from world import World, load_shelters

# STATIC_DIR is absolute (built from BASE_DIR in config.py), so this works from any cwd.
app = Flask(__name__, static_folder=STATIC_DIR)
CORS(app)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # uploads for live YOLO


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


def make_sim(seed, network: bool = False) -> SwarmController:
    return SwarmController(
        World.random(seed=seed),
        seed=seed,
        risk_provider=ml_feed.provider if ML_API_URL else None,
        risk_refresh_ticks=RISK_REFRESH_TICKS,
        network=network,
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


# ------------------------------------------------- Multiverse Command UI (ui/)
# The teammate's UI and its API run inside this server at /ui/. Her ui/app.py and
# ui/engine.py are loaded unchanged, so `python ui/app.py` (port 5055) still works too.
_ui_module = None
_ui_lock = threading.Lock()
BACK_LINK = (
    '<a href="/" style="position:fixed;right:16px;bottom:14px;z-index:999;font:600 11px/1 '
    "'Courier New',monospace;letter-spacing:.13em;color:#53e8f7;background:#03040acc;border:1px solid "
    '#53e8f766;padding:8px 12px;text-decoration:none">☢ ZERO HOUR SWARM ↗</a>'
)


def _ui():
    """Her ui/app.py as a module (imports engine.py, the aiml model and YOLO cache)."""
    global _ui_module
    with _ui_lock:
        if _ui_module is None:
            import importlib.util

            ui_root = os.path.dirname(UI_DIR)
            if ui_root not in sys.path:
                sys.path.insert(0, ui_root)
            spec = importlib.util.spec_from_file_location("multiverse_ui_app", os.path.join(ui_root, "app.py"))
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            _ui_module = module
    return _ui_module


@app.get("/ui")
def multiverse_ui_redirect():
    from flask import redirect
    return redirect("/ui/")


@app.get("/ui/")
def multiverse_ui():
    """Her index.html, plus a link back to the Zero Hour swarm viewer."""
    with open(os.path.join(UI_DIR, "index.html"), encoding="utf-8") as f:
        page = f.read()
    return page.replace("</body>", BACK_LINK + "</body>", 1), 200, {"Content-Type": "text/html; charset=utf-8"}


@app.get("/ui/api/catalog.json")
def multiverse_catalog():
    ui = _ui()
    return jsonify(ui.catalog(ui.FRAMES, True))


@app.get("/ui/api/photo/<int:i>.jpg")
def multiverse_photo(i):
    ui = _ui()
    if i >= len(ui.FRAMES):
        return _bad_request("Unknown image", 404)
    return send_from_directory(ui.PHOTOS, ui.FRAMES[i])


def _log_mission(result, label, started):
    """One readable line per request, for judges watching the terminal."""
    scan = result["scan"]
    total = (time.perf_counter() - started) * 1000
    n = len(scan["people"])
    if "inference_ms" in scan:
        print(f"[LIVE INFERENCE] Processed {label} in {scan['inference_ms']}ms - {n} people detected "
              f"(full mission {total:.0f}ms)", flush=True)
    else:
        print(f"[CACHED] Served {label} from cached YOLOv8n detections - {n} people "
              f"(mission {total:.0f}ms)", flush=True)
    return result


def _mission_or_error(make, label, live):
    started = time.perf_counter()
    if live:
        print(f"[LIVE INFERENCE] Running YOLOv8n on {label}...", flush=True)
    try:
        return jsonify(_log_mission(make(), label, started))
    except Exception as exc:
        app.logger.exception("Multiverse mission failed")
        print(f"[{'LIVE INFERENCE' if live else 'CACHED'}] FAILED on {label}: {exc}", flush=True)
        msg = ("Live inference failed. Check the YOLO installation and weights." if live
               else "Simulation failed. Check the server log.")
        return _bad_request(msg, 503)


@app.get("/ui/api/run/<int:i>.json")
def multiverse_run(i):
    """Cached playback (default) or ?live=1 for YOLOv8n on this frame. Same JSON either way."""
    ui = _ui()
    if i >= len(ui.FRAMES):
        return _bad_request("Unknown image", 404)
    live = request.args.get("live") == "1"
    return _mission_or_error(lambda: ui.run(ui.FRAMES[i], live), f"frame {i}", live)


UPLOAD_TYPES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


@app.post("/ui/api/detect")
def multiverse_detect():
    """Live YOLOv8n. Send multipart field 'image' (any photo), or JSON {"frame": i} for a stored
    frame. Returns the same JSON as /ui/api/run/<i>.json, so the frontend renders it unchanged."""
    ui = _ui()
    upload = request.files.get("image")
    if upload is None:
        body = request.get_json(silent=True) or {}
        i = body.get("frame")
        if not isinstance(i, int) or not 0 <= i < len(ui.FRAMES):
            return _bad_request("Send an image file as 'image', or JSON {\"frame\": <index>}.")
        return _mission_or_error(lambda: ui.run(ui.FRAMES[i], True), f"frame {i}", True)

    import tempfile
    from werkzeug.utils import secure_filename

    name = secure_filename(upload.filename or "") or "upload.jpg"
    ext = os.path.splitext(name)[1].lower()
    if ext not in UPLOAD_TYPES:
        return _bad_request(f"Unsupported image type '{ext or '?'}'. Use JPG, PNG, WEBP or BMP.")
    fd, path = tempfile.mkstemp(suffix=ext)
    os.close(fd)
    try:
        upload.save(path)
        import cv2
        if cv2.imread(path) is None:
            print(f"[LIVE INFERENCE] Rejected upload '{name}': not a readable image", flush=True)
            return _bad_request("That file is not a readable image.")
        return _mission_or_error(
            lambda: ui.mission(ui.detect_file(path, "upload/" + name)), f"upload '{name}'", True)
    finally:
        os.remove(path)


@app.get("/ui/<path:filename>")
def multiverse_static(filename):
    """style.css, space.js, mission.js, assets/*.webp, offline.html."""
    return send_from_directory(UI_DIR, filename)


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
    "sanctuary_collapse": {"sanctuary_id", "adapt"},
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
            elif kind == "sanctuary_collapse":
                adapt = params.get("adapt", True)
                if not isinstance(adapt, bool):
                    raise ValueError("adapt must be true or false")
                sim.crisis_sanctuary_collapse(str(params.get("sanctuary_id", "wakanda")), adapt=adapt)
        except (TypeError, ValueError) as e:
            return _bad_request(str(e))
        return _state()


# ------------------------------------------------------- Round 3: Zero Hour
def _run_module(label: str, script: str, args: list[str]) -> tuple[str, str]:
    """Run a teammate's script in its own process. Returns a (log type, message) pair.

    A separate process keeps their imports (sklearn, OpenCV) and any crash away from the
    sim. On any failure the sim falls back to its own local data.
    """
    name = os.path.relpath(script, os.path.dirname(os.path.dirname(script))).replace("\\", "/")
    if not os.path.isfile(script):
        return "SAMPLE_DATA", f"📦 {label}: {name} not found — the sim will use local data"
    try:
        r = subprocess.run(
            [sys.executable, script, *args], capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=INTEGRATION_RUN_TIMEOUT_S, env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
    except subprocess.TimeoutExpired:
        return "ML_OFFLINE", f"{label}: {name} timed out after {INTEGRATION_RUN_TIMEOUT_S}s — using local data"
    except OSError as e:
        return "ML_OFFLINE", f"{label}: could not start {name} ({e}) — using local data"
    for line in (r.stdout + r.stderr).splitlines():
        app.logger.info("%s | %s", label, line)
    if r.returncode != 0:
        last = ((r.stderr or r.stdout).strip().splitlines() or ["no output"])[-1][:160]
        return "ML_ERROR", f"{label}: {name} failed ({last}) — using local data"
    return "INTEL", f"✓ {label}: {name} finished"


@app.post("/zero_hour")
def zero_hour():
    """ZERO HOUR demo: run ML + CV for the collapse, reset to DEMO_SEED, fly
    ZERO_HOUR_TICK ticks, then collapse the sanctuary."""
    global sim
    body = request.get_json(silent=True) or {}
    if not isinstance(body, dict):
        return _bad_request('expected JSON object {"sanctuary_id": "wakanda"}')
    sanctuary_id = body.get("sanctuary_id", "wakanda")
    known = [s["id"] for s in load_shelters()]
    if sanctuary_id not in known:
        return _bad_request(f"unknown sanctuary {sanctuary_id!r}; expected one of {known}")

    # Outside the lock: the scripts take a few seconds and the viewer keeps polling meanwhile.
    with ThreadPoolExecutor(max_workers=2) as pool:
        ml = pool.submit(_run_module, "ML", ML_COLLAPSE_SCRIPT, ["--sanctuary", sanctuary_id])
        cv = pool.submit(_run_module, "CV", CV_ZERO_HOUR_SCRIPT, ["--sanctuary", sanctuary_id])
        integration_logs = [ml.result(), cv.result()]

    with lock:
        sim = make_sim(DEMO_SEED, network=not ZERO_HOUR_PRIMARY_FIRST)
        sim.log("DEMO", "🎬 ZERO HOUR — Iron Legion deployed, Wakanda receiving survivors")
        for kind, msg in integration_logs:
            sim.log(kind, msg)
        while sim.tick < ZERO_HOUR_TICK:
            sim.step()
        sim.crisis_sanctuary_collapse(sanctuary_id)
        return _state()


@app.get("/comparison")
def comparison():
    """BEFORE vs NO ADAPTATION vs ADAPTED, computed when the sanctuary collapsed."""
    with lock:
        if sim.comparison is None:
            return jsonify({"comparison": None, "message": "No sanctuary has collapsed yet"})
        return jsonify({"comparison": sim.comparison, "zero_hour": sim.zero_hour})


@app.get("/resources")
def resources():
    """Supply allocation per shelter, unmet needs, and shelter occupancy."""
    with lock:
        alloc = sim.allocate_resources()
        return jsonify({
            "resources": alloc,
            "unmet": sim.unmet_needs(alloc),
            "shelters": sim.state()["shelters"],
        })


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
    # No auto-reloader: loading YOLO/torch touches files and would restart the server mid-request.
    app.run(port=5000, debug=True, use_reloader=False)
