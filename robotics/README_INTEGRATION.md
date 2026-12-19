# Iron Legion Rescue Sim: Integration Guide

How to plug your module into the rescue-drone simulation. This guide is for the **ML** teammate (threat map), the **CV** teammate (survivor detection) and the **UI** teammate (reading the state).

- Sim server: `python app.py` → http://127.0.0.1:5000 (the viewer is at `/`)
- ML server: `cd ml && python api.py` → http://127.0.0.1:5001

The sim works with nothing plugged in. If your file or server isn't ready, it uses the sample data in `robotics/sample_data/` and logs `📦 Using sample data`.

Folder layout (all paths are built from `robotics/config.py`'s own location, so you can start the server from any folder):

```
operation-doomsday/
  robotics/   ← this sim (python robotics/app.py)
  ml/outputs/risk_map.json
  cv/outputs/survivors.json
  ui/
```

---

## 1. Grid basics

| | |
|---|---|
| Grid size | 20 × 15. `x` runs 0–19 left→right, `y` runs 0–14 top→bottom |
| Origin | `(0, 0)` is the top-left cell |
| Sanctuary (Wakanda) | `(19, 7)`, where drones start and deliver survivors |
| Risk levels | `"safe"`, `"unstable"` (drones avoid it, cost 5), `"collapsing"` (impassable) |

---

## 2. Formats you must output

### 2a. ML teammate: threat map

A JSON **object** that maps `"x,y"` to a risk level:

```json
{
  "0,0": "safe",
  "5,3": "collapsing",
  "12,7": "unstable"
}
```

Rules:
- Keys are `"x,y"`: two integers, a comma, no spaces, no brackets.
- Values must be exactly `"safe"`, `"unstable"` or `"collapsing"` (lowercase).
- You can send all 300 cells or only some. Cells you leave out keep their current risk.
- **The whole map is checked first.** If any entry is invalid (bad key, out of bounds, unknown risk), *nothing* is applied and the error names the bad entry.
- Any entry for the sanctuary `"19,7"` is ignored. Wakanda always stays safe (`PROTECT_SANCTUARY` in `config.py`).

**As a file:** save it to `operation-doomsday/ml/outputs/risk_map.json`. `ml/predict_grid.py` already does this.

**As a live API:** the sim sends `POST` to `ML_API_URL` (default `http://127.0.0.1:5001/predict`) with:

```json
{"grid_w": 20, "grid_h": 15}
```

Respond with either of these. Other keys, such as `zone_details`, are ignored.

```json
{"risk_map": {"0,0": "safe", "...": "..."}}
```
```json
{"0,0": "safe", "...": "..."}
```

Requirements: answer within **2 seconds**, with HTTP 200 and JSON. The sim polls about every 3 seconds in the background and applies your latest map every 20 ticks. If you're down, the sim logs `ML OFFLINE — using last known risk map` and keeps going.

### 2b. CV teammate: survivors

A JSON **list** of detections:

```json
[
  {"x": 4, "y": 13, "priority": 2.0},
  {"x": 15, "y": 5, "priority": 3.0},
  {"x": 10, "y": 6}
]
```

Rules:
- `x` and `y` are **required** integers inside the grid.
- `priority` is optional (default `1.0`), any positive number, and higher means more urgent. The sim generates `0.5` minor, `1.0` moderate, `2.0` injured and `3.0` critical; please use the same scale.
- Any other keys are ignored.
- **Each upload replaces the whole survivor list.** Survivors are renumbered `0, 1, 2…` in the order you send them, and drones heading to old survivors are re-dispatched.
- Survivors on collapsing cells are accepted, because drones can always enter their target cell.

**As a file:** save it to `operation-doomsday/cv/outputs/survivors.json`. Until that file exists, the sim uses `robotics/sample_data/survivors.json`.

---

## 3. Endpoints (sim server, port 5000)

Every endpoint that changes the sim returns the **full state** (section 5).
Errors always come back as JSON, `{"error": "message"}`: HTTP 400 for bad input, 404 for a missing file or unknown route, 500 for an unexpected crash (the message names the real exception).

### Simulation

| Method | Path | Body | Does |
|---|---|---|---|
| GET | `/` | – | Serves the viewer |
| GET | `/state` | – | Current state (last 15 events) |
| GET | `/export_state` | – | Current state with the **full** event log, for the UI teammate |
| GET | `/metrics` | – | Live metrics only (see `metrics` in section 5) |
| POST | `/step` | – | Advance one tick |
| POST | `/reset` | `{"seed": 7}` (optional, default 42) | New random world |
| POST | `/crisis` | `{"type": ..., "params": {...}}` | Trigger a crisis (below) |

| POST | `/demo` | – | Reset to `DEMO_SEED` and install the scripted demo (OPERATION LAST SANCTUARY) |

`/crisis` types: `destroy` (`{"drone_id": 2}` optional, otherwise a random drone), `incursion` (`{"n": 6}`), `blackout`, `restore`, `wave` (`{"k": 5}`), `snap`, and `custom`.

**Custom crisis** (`"type": "custom"`): every key is optional. The whole object is validated first, so one bad value changes nothing and returns a 400 that names it.

```json
{
  "message": "🛡 WAKANDA BREACHED — fall back!",
  "collapse_cells": [[12, 6], [12, 7]],
  "unstable_cells": [[3, 3]],
  "speed_multiplier": 0.5,
  "capacity": 2,
  "disable_drones": 1,
  "add_drones": 2,
  "blocked_sanctuary": true,
  "new_sanctuary": [10, 0],
  "survivors": [{"x": 3, "y": 2, "priority": 3}]
}
```

| Key | Effect |
|---|---|
| `speed_multiplier` | 0.25–4 × normal speed (0.5 = one cell every other tick) |
| `capacity` | 1–10 survivors per trip; a drone with room picks up the next survivor before heading home |
| `blocked_sanctuary` | `true` blocks all current sanctuaries, or `[x, y]` blocks one. There must be at least one left (add it with `new_sanctuary`) |
| `new_sanctuary` | `[x, y]` or a list of them. Drones deliver to the nearest reachable sanctuary, and returning drones re-route immediately |
| `survivors` | Added to the current survivors (not a replacement) |

### Data in: push (send JSON directly)

| Method | Path | Body |
|---|---|---|
| POST | `/load_risk` | Threat map object (2a) |
| POST | `/load_survivors` | Survivor list (2b) |

```bash
curl -X POST http://127.0.0.1:5000/load_risk -H "Content-Type: application/json" -d "{\"5,3\": \"collapsing\"}"
curl -X POST http://127.0.0.1:5000/load_survivors -H "Content-Type: application/json" -d "[{\"x\": 4, \"y\": 13, \"priority\": 2.0}]"
```

### Data in: pull (the sim reads your output)

| Method | Path | Reads |
|---|---|---|
| POST | `/load_risk_file` | `ML_RISK_PATH`, or `sample_data/risk_map.json` if that file doesn't exist |
| POST | `/load_survivors_file` | `CV_SURVIVORS_PATH`, or `sample_data/survivors.json` if that file doesn't exist |
| POST | `/refresh_risk` | Fetches from `ML_API_URL` now. If it's offline, the map is unchanged and an `ML_OFFLINE` event is logged |
| GET | `/ml_status` | `{"ml_online": true, "checked": true, "ml_api_url": "...", "error": null}` |

The mission log records which file was used, for example `🧠 Threat map loaded from ml/outputs/risk_map.json (138 zones changed)`.

---

## 4. Configuration (`config.py`)

Each setting can also be set as an environment variable with the same name. A relative path in an environment variable is taken relative to the `robotics/` folder.

| Setting | Default | Meaning |
|---|---|---|
| `ML_RISK_PATH` | `operation-doomsday/ml/outputs/risk_map.json` | Threat-map file for `/load_risk_file` |
| `CV_SURVIVORS_PATH` | `operation-doomsday/cv/outputs/survivors.json` | Survivor file for `/load_survivors_file` |
| `ML_API_URL` | `http://127.0.0.1:5001/predict` | Live threat-map API. Set to empty to disable |
| `CV_API_URL` | `None` | Reserved: no live CV feed yet |
| `RISK_REFRESH_TICKS` | `20` | Apply the latest live ML map every N ticks |
| `INTEGRATION_TIMEOUT_S` | `2.0` | Timeout for ML API calls |
| `PROTECT_SANCTUARY` | `True` | Ignore external risk for the sanctuary cell |

Windows example:

```powershell
$env:CV_SURVIVORS_PATH = "../cv/outputs/latest_scan.json"; python app.py
```

---

## 5. State JSON (for the UI teammate)

`GET /state`, `GET /export_state` and every POST that changes the sim return this:

```json
{
  "tick": 42,
  "zones":     [{"x": 0, "y": 0, "risk": "safe", "population": 31, "injured": 4}],
  "survivors": [{"id": 0, "x": 3, "y": 6, "priority": 2.0, "rescued": false, "delivered": false, "assigned_drone": 1}],
  "drones":    [{"id": 1, "name": "Iron Legion Mk-2", "x": 9, "y": 6,
                 "status": "en_route", "path": [[8, 6], [7, 6]], "carrying": 0, "target_survivor": 0}],
  "events":    [{"id": 57, "tick": 40, "type": "INTEL", "msg": "🧠 F.R.I.D.A.Y. updated threat map (12 zones changed)"}],
  "stats":     {"rescued": 4, "total": 10, "replans": 1, "distance": 133, "risk_exposure": 3},
  "metrics":   {"rescue_rate": 40.0, "rescued": 4, "total": 10, "avg_rescue_time": 18.5, "risk_exposure": 3,
                "active_drones": 4, "total_drones": 4, "mode": "CENTRAL", "strategy": "risk_aware"},
  "integrations": {"ml_online": true, "risk_refresh_ticks": 20},
  "mode": "CENTRAL",
  "comms_online": true,
  "complete": false,
  "sensor_radius": 5
}
```

| Field | Notes |
|---|---|
| `zones` | All 300 cells, row by row |
| `drones[].status` | `idle`, `en_route`, `returning` or `destroyed` |
| `drones[].path` | Remaining cells as `[x, y]` pairs, not including the drone's current cell |
| `survivors[].rescued` / `delivered` | `rescued`: picked up by a drone. `delivered`: safe in Wakanda. Draw a survivor on the ground only when both are `false`; while it's being carried, `assigned_drone` is the carrying drone |
| `survivors[].assigned_drone` | Drone id or `null` |
| `stats.rescued` / `stats.total` | Delivered survivors / all survivors, including new waves. Recomputed every response, so the rate never exceeds 100% |
| `stats.replans` | Times a drone's existing route was replaced: blocked path, incursion or Snap, retasked after a drone loss, or a threat-map update. Each one logs a `REPLAN` event |
| `events[].id` | Always increasing; use it to spot new events |
| `metrics.avg_rescue_time` | Average tick at which survivors were picked up; `null` until the first rescue |
| `integrations.ml_online` | `true`, `false`, or `null` before the first check |
| `mode` | `CENTRAL`, or `AUTONOMOUS` during a comms blackout |
| `complete` | `true` once no drone has anything left to do |
| `sanctuaries` | List of `[x, y]`; starts as `[[19, 7]]` |
| `params` | `{"speed": cells/tick, "capacity": survivors/trip}` |
| `demo` | `{"active": bool, "pending": [ticks still scripted], "tick_ms": 250}` |
| `report` | `null` until `complete`, then the mission report (rescued/total, mission_ticks, replans, risk_exposure, drones_lost, critical_saved/critical_total, outcome) |

### Event types

| Type | Meaning |
|---|---|
| `ASSIGN`, `RESCUE`, `DELIVERED` | Normal mission flow |
| `REPLAN`, `ABORT`, `STRANDED`, `UNREACHABLE` | Routing problems |
| `CRISIS`, `LOSS`, `ALERT`, `RESTORE` | Crisis system (DOOM PROTOCOL) |
| `INTEL` | External data applied (threat map / survivor scan) |
| `ML_OFFLINE`, `ML_ERROR` | ML API unreachable / sent an invalid map |
| `COMPLETE`, `FAILED`, `TIMEOUT`, `RESET`, `INFO` | Mission status |
