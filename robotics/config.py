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
