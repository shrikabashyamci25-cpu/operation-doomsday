"""Glue for teammates' modules: JSON files on disk and the ML model's HTTP API.

Network code lives here (not in swarm.py) so the simulation and benchmark stay
offline and deterministic.
"""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from typing import Optional, Union

from config import INTEGRATION_TIMEOUT_S, ROOT_DIR

PathLike = Union[str, os.PathLike]


class IntegrationError(Exception):
    """A teammate's module could not be reached or returned unusable data."""


def display_path(path: PathLike) -> str:
    """Short path for log messages, relative to the operation-doomsday folder."""
    full = os.path.abspath(path)
    try:
        rel = os.path.relpath(full, ROOT_DIR)
    except ValueError:  # different drive on Windows
        return full
    return full if rel.startswith("..") else rel.replace(os.sep, "/")


def resolve_path(primary: PathLike, fallback: Optional[PathLike] = None) -> tuple[str, bool]:
    """Return (path, used_fallback): primary if it exists, else fallback.

    Raises FileNotFoundError (naming both paths) if neither exists.
    """
    if os.path.isfile(primary):
        return os.path.abspath(primary), False
    if fallback is not None and os.path.isfile(fallback):
        return os.path.abspath(fallback), True
    tried = [display_path(primary)] + ([display_path(fallback)] if fallback else [])
    raise FileNotFoundError(f"no file found (tried: {', '.join(tried)})")


def read_json(path: PathLike):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(f"{display_path(path)} is not valid JSON: {e}") from None


def _extract_risk_map(payload) -> dict:
    """Accept {"risk_map": {...}} (ml/api.py) or a bare {"x,y": risk} object."""
    if isinstance(payload, dict) and isinstance(payload.get("risk_map"), dict):
        return payload["risk_map"]
    if isinstance(payload, dict) and payload and all(isinstance(k, str) and "," in k for k in payload):
        return payload
    raise IntegrationError("response has no risk_map object")


def fetch_risk_map(url: str, grid_w: int, grid_h: int, timeout: float = INTEGRATION_TIMEOUT_S) -> dict:
    """POST to the ML /predict endpoint and return its risk_map."""
    body = json.dumps({"grid_w": grid_w, "grid_h": grid_h}).encode()
    req = urllib.request.Request(url, data=body, method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.load(resp)
    except urllib.error.HTTPError as e:
        raise IntegrationError(f"ML API answered HTTP {e.code}") from None
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        reason = getattr(e, "reason", e)
        raise IntegrationError(f"ML API unreachable ({reason})") from None
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise IntegrationError("ML API returned invalid JSON") from None
    return _extract_risk_map(payload)


class MLFeed:
    """Polls the ML API in a background thread and keeps the latest threat map.

    The sim reads the cached map via provider(), so a slow or offline ML server
    never blocks a simulation tick (on Windows a refused localhost connection
    can take the full timeout).
    """

    def __init__(self, url: Optional[str], grid_w: int, grid_h: int, interval_s: float = 3.0) -> None:
        self.url = url
        self.grid_w, self.grid_h = grid_w, grid_h
        self.interval_s = interval_s
        self.online: Optional[bool] = None  # None until the first poll finishes
        self.error: Optional[str] = None
        self._latest: Optional[dict] = None
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None

    def poll_once(self) -> bool:
        """Fetch now (blocking, up to the timeout). Returns True on success."""
        if not self.url:
            with self._lock:
                self.online, self.error = False, "ML_API_URL not set"
            return False
        try:
            risk_map = fetch_risk_map(self.url, self.grid_w, self.grid_h)
        except IntegrationError as e:
            with self._lock:
                self.online, self.error = False, str(e)
            return False
        with self._lock:
            self._latest, self.online, self.error = risk_map, True, None
        return True

    def start(self) -> None:
        if self.url and self._thread is None:
            self._thread = threading.Thread(target=self._run, name="ml-feed", daemon=True)
            self._thread.start()

    def _run(self) -> None:
        while True:
            self.poll_once()
            time.sleep(self.interval_s)

    def provider(self) -> dict:
        """Latest threat map; raises IntegrationError while the ML API is offline."""
        with self._lock:
            if not self.online or self._latest is None:
                raise IntegrationError(self.error or "no threat map received yet")
            return dict(self._latest)

