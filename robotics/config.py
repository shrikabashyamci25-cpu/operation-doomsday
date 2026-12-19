"""Simulation constants for the rescue-drone simulation."""

GRID_W = 20
GRID_H = 15
NUM_DRONES = 4
SANCTUARY = (19, 7)  # Wakanda safe zone
DRONE_SPEED = 1  # cells per tick
DRONE_CAPACITY = 3  # survivors per trip

# World generation parameters
UNSTABLE_RATIO = 0.15
COLLAPSING_RATIO = 0.08
NUM_SURVIVORS = 10

RISK_LEVELS = ("safe", "unstable", "collapsing")

# ---------------------------------------------------------------- integrations
# Every path is ABSOLUTE, built from this file's location, so the server works no
# matter which folder you start it from.
#   operation-doomsday/            <- ROOT_DIR
#     robotics/                    <- BASE_DIR (this file)
#     ml/outputs/risk_map.json     <- ML teammate
#     cv/outputs/survivors.json    <- CV teammate
import os as _os

BASE_DIR = _os.path.dirname(_os.path.abspath(__file__))
ROOT_DIR = _os.path.dirname(BASE_DIR)


def _path_setting(name: str, default: str) -> str:
    """Env var override (relative values are taken relative to BASE_DIR), else default."""
    value = _os.environ.get(name)
    return _os.path.abspath(_os.path.join(BASE_DIR, value)) if value else default


# Teammates' outputs. If a file is missing, the sim falls back to sample_data/.
ML_RISK_PATH = _path_setting("ML_RISK_PATH", _os.path.join(ROOT_DIR, "ml", "outputs", "risk_map.json"))
CV_SURVIVORS_PATH = _path_setting("CV_SURVIVORS_PATH", _os.path.join(ROOT_DIR, "cv", "outputs", "survivors.json"))

SAMPLE_RISK_PATH = _os.path.join(BASE_DIR, "sample_data", "risk_map.json")
SAMPLE_SURVIVORS_PATH = _os.path.join(BASE_DIR, "sample_data", "survivors.json")
STATIC_DIR = _os.path.join(BASE_DIR, "static")
UI_DIR = _os.path.join(ROOT_DIR, "ui", "dist")  # Multiverse Command UI (full app: python ui/app.py)

# ---------------------------------------------------------------- Round 3: Zero Hour
# Shared shelter network used by ml/, cv/ and robotics/ (falls back to a built-in copy).
SANCTUARIES_PATH = _path_setting("SANCTUARIES_PATH", _os.path.join(ROOT_DIR, "shared", "sanctuaries.json"))
# ML: post-collapse threat map + shelter suitability (ml/sanctuary_collapse.py)
ML_COLLAPSE_RISK_PATH = _os.path.join(ROOT_DIR, "ml", "outputs", "risk_map_after_collapse.json")
ML_COLLAPSE_META_PATH = _os.path.join(ROOT_DIR, "ml", "outputs", "collapse_meta.json")
ML_SUITABILITY_PATH = _os.path.join(ROOT_DIR, "ml", "outputs", "sanctuary_suitability.json")
ML_COLLAPSE_SCRIPT = _os.path.join(ROOT_DIR, "ml", "sanctuary_collapse.py")
# CV: displaced population at the collapse edge (cv/zero_hour.py)
CV_DISPLACED_PATH = _os.path.join(ROOT_DIR, "cv", "outputs", "displaced_population.json")
CV_DISPLACED_META_PATH = _os.path.join(ROOT_DIR, "cv", "outputs", "displaced_meta.json")
CV_ZERO_HOUR_SCRIPT = _os.path.join(ROOT_DIR, "cv", "zero_hour.py")

ZERO_HOUR_TICK = 25            # /zero_hour runs this many ticks before the collapse
# True: the ORIGINAL plan sends every rescue to the primary sanctuary (Wakanda) and the
# other shelters stand by; they become delivery points when it collapses.
# False: drones use every active shelter from the start (nearest with free capacity).
ZERO_HOUR_PRIMARY_FIRST = True
COLLAPSE_RADIUS = 2            # cells within this distance of the sanctuary collapse
COLLAPSE_SHOCKWAVE = 2         # the next 2 cells out become at least unstable
SALVAGE_RATE = 0.30            # share of the collapsed sanctuary's supplies recovered
FAIR_FLOOR = 0.50              # food/energy: everyone gets at least 50% before anyone gets more
CRITICAL_NEEDS_PRIORITY = 2.0  # priority >= this needs medical supplies (2 units)
CRITICAL_SHARE = 0.20          # share of displaced groups that are critical (local fallback)
INTEGRATION_RUN_TIMEOUT_S = 90  # /zero_hour: max time for each of the ML and CV scripts

ML_API_URL = _os.environ.get("ML_API_URL", "http://127.0.0.1:5001/predict")  # "" disables
CV_API_URL = _os.environ.get("CV_API_URL") or None  # reserved: no live CV feed yet

RISK_REFRESH_TICKS = 20        # auto-refresh the threat map from ML_API_URL every N ticks
INTEGRATION_TIMEOUT_S = 2.0
PROTECT_SANCTUARY = True       # external risk maps can never mark Wakanda unsafe
DRONE_STATUSES = ("idle", "en_route", "returning", "destroyed")

# ---------------------------------------------------------------- demo
# Chosen by searching seeds 0–299: the incursion forces a replan and survivors flee it,
# the destroyed drone drops its survivor and another drone is retasked, every survivor
# (incl. critical) is saved, and it finishes fastest of the top runs (163 ticks ≈ 41 s).
# The demo loads sample_data/ at T0, so the seed only shapes how the crises play out.
DEMO_SEED = 170
DEMO_TICK_MS = 250    # viewer step interval during the demo
