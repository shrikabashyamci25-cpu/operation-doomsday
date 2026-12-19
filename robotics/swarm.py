"""Swarm controller: assigns Iron Legion drones to survivors and runs the simulation.

Includes the DOOM PROTOCOL crisis system (drone losses, incursions, comms blackout,
new survivor waves, and the Snap).
"""

from __future__ import annotations

import json
import math
import os
import random
from collections import deque
from typing import Callable, Optional

from config import (
    COLLAPSE_RADIUS,
    COLLAPSE_SHOCKWAVE,
    CRITICAL_SHARE,
    CV_DISPLACED_META_PATH,
    CV_DISPLACED_PATH,
    DEMO_SEED,
    DRONE_SPEED,
    ML_COLLAPSE_META_PATH,
    ML_COLLAPSE_RISK_PATH,
    ML_SUITABILITY_PATH,
    PROTECT_SANCTUARY,
    SALVAGE_RATE,
    SAMPLE_RISK_PATH,
    SAMPLE_SURVIVORS_PATH,
    SANCTUARY,
    ZERO_HOUR_PRIMARY_FIRST,
    ZERO_HOUR_TICK,
)
from models import Drone, Survivor
from pathfinding import NAIVE_COST, RISK_COST, astar, cell_cost, path_is_blocked
from relocation import (
    METRIC_BETTER,
    RESOURCES,
    SUITABILITY_RANK,
    allocate,
    collapse_cells,
    critical_count,
    demand_of,
    evaluate,
    group,
    headcount,
    nearest_shelter,
    relocate,
)
from world import World

# strategy -> (step-cost table, how drones choose survivors)
STRATEGIES = {
    "risk_aware": RISK_COST,   # default: avoid unstable cells, best priority/distance
    "naive": NAIVE_COST,       # shortest path, ignores risk; same choice rule
    "random": RISK_COST,       # risk-aware paths, but a random reachable survivor
}

Cell = tuple[int, int]

RECENT_EVENTS = 15
SENSOR_RADIUS = 5          # autonomous-mode vision radius (Euclidean, in cells)
SNAP_COLLAPSE_RATIO = 0.10
WAVE_PRIORITY = (1.0, 1.5)  # new-wave survivors (seeded survivors are 0.5/1.0/2.0/3.0)
CRITICAL_PRIORITY = 3.0     # "critical" survivors in the mission report
CUSTOM_CRISIS_KEYS = {
    "collapse_cells", "unstable_cells", "speed_multiplier", "capacity",
    "disable_drones", "add_drones", "blocked_sanctuary", "new_sanctuary",
    "survivors", "message",
}
NEIGHBORS4 = ((1, 0), (-1, 0), (0, 1), (0, -1))
NEIGHBORS8 = tuple((dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx, dy) != (0, 0))


def _short(drone: Drone) -> str:
    """'Iron Legion Mk-2' -> 'Mk-2'."""
    return drone.name.split()[-1]


def _read_json(path: str):
    """Parsed JSON file, or None if it's missing or unreadable (teammate output is optional)."""
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


class SwarmController:
    def __init__(
        self,
        world: World,
        seed: Optional[int] = None,
        strategy: str = "risk_aware",
        risk_provider: Optional[Callable[[], dict]] = None,
        risk_refresh_ticks: int = 0,
        network: bool = False,
    ) -> None:
        """risk_provider: optional callable returning a fresh {"x,y": risk} map (or raising
        if unavailable). If given with risk_refresh_ticks > 0, step() calls it every N ticks.

        network: deliver to every active shelter in shared/sanctuaries.json (nearest one with
        free capacity). Off by default: drones use Wakanda only, as before Round 3.
        """
        if strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy {strategy!r}; expected one of {sorted(STRATEGIES)}")
        self.world = world
        self.tick = 0
        self.events: list[dict] = []
        self._counters = {"replans": 0, "distance": 0, "risk_exposure": 0}
        self.comms_online = True
        self.mode = "CENTRAL"  # "CENTRAL" | "AUTONOMOUS"
        self.complete = False
        self.strategy = strategy
        self.rescue_ticks: dict[int, int] = {}  # survivor id -> tick picked up
        # self.rng drives crises; decisions get their own stream so a strategy that
        # consumes randomness (random assignment) still faces identical crises.
        self.rng = random.Random(seed)
        self._decision_rng = random.Random(None if seed is None else f"decide-{seed}")
        self._costs = STRATEGIES[strategy]

        # Adaptable mission parameters (changed by crisis_custom).
        self.sanctuaries: list[Cell] = [SANCTUARY]
        self.speed: float = float(DRONE_SPEED)  # cells per tick
        self.capacity: int = 1  # survivors per trip before heading home (see README)
        self._home: dict[int, Cell] = {}          # drone id -> sanctuary it's returning to
        self._move_budget: dict[int, float] = {}  # fractional movement carried between ticks

        # Shelter network (Round 3). Shelter dicts are shared with world.shelters.
        self.shelters: dict[str, dict] = {s["id"]: s for s in world.shelters}
        self._residents: dict[str, list[dict]] = {
            sid: ([group("resident", 1.0, s["occupants"], s["x"], s["y"])] if s["occupants"] else [])
            for sid, s in self.shelters.items()
        }
        self.network = False
        self.unsheltered: list[dict] = []   # people with no shelter place (capacity exhausted)
        self.in_danger: list[dict] = []     # people delivered into a collapsed sanctuary (no adaptation)
        self.zero_hour: Optional[dict] = None
        self.comparison: Optional[dict] = None
        self._locked: dict[Cell, str] = {}  # cells a collapse fixed; external maps can't clear them
        self._census_done = False
        self._census_source: Optional[str] = None
        self._census_count = 0
        self._census_rng = random.Random(None if seed is None else f"census-{seed}")
        self._drone_distance: dict[int, int] = {}
        self._pickup_distance: dict[int, int] = {}  # survivor id -> drone distance at pickup
        self._trips: list[int] = []                 # cells flown pickup -> delivery, after the census
        self._track_trips = False
        if network:
            self.enable_network(announce=False)

        # Scripted demo: tick -> action, run at the start of that tick.
        self.script: dict[int, Callable[[], None]] = {}
        self.demo_active = False

        self.risk_provider = risk_provider
        self.risk_refresh_ticks = risk_refresh_ticks
        self.ml_online: Optional[bool] = None  # None = not tried yet
        self._ml_offline_logged = False

        self._next_event_id = 0
        self._unreachable_logged: set[int] = set()
        self._stranded: set[int] = set()
        self._cargo: dict[int, list[int]] = {d.id: [] for d in world.drones}      # survivor ids aboard
        self._explored: dict[int, set[Cell]] = {d.id: set() for d in world.drones}
        self._explore_goal: dict[int, Cell] = {}
        for d in self._active_drones():
            self._sense(d)

    # ---------------------------------------------------------------- helpers
    def log(self, kind: str, msg: str) -> None:
        self.events.append({"id": self._next_event_id, "tick": self.tick, "type": kind, "msg": msg})
        self._next_event_id += 1

    # ---------------------------------------------------------------- stats
    def rescued_count(self) -> int:
        """Survivors safe in the sanctuary (picked up AND delivered)."""
        return sum(s.delivered for s in self.world.survivors)

    @property
    def stats(self) -> dict:
        """Live stats. rescued/total are computed from the survivor list every time,
        so new-wave survivors count in total and the rate can never exceed 100%."""
        return {"rescued": self.rescued_count(), "total": len(self.world.survivors), **self._counters}

    # ---------------------------------------------------------------- routing
    def _path(self, start: Cell, goal: Cell) -> list[Cell]:
        return astar(self.world, start, goal, self._costs)

    def _is_sanctuary(self, cell) -> bool:
        return tuple(cell) in self.sanctuaries

    def _best_home(self, pos: Cell, drone: Optional[Drone] = None) -> tuple[Optional[Cell], list[Cell]]:
        """Nearest reachable sanctuary by route cost: (sanctuary, path) or (None, []).

        Prefers shelters with free capacity for the drone's cargo. If every reachable
        shelter is full it still returns the nearest; the people then wait outside.
        """
        need = len(self._cargo.get(drone.id, [])) if drone else 0

        def has_room(home: Cell) -> bool:
            sh = self._shelter_at(home)
            return sh is None or need == 0 or self._free(sh, drone.id if drone else None) >= need

        if self._is_sanctuary(pos) and has_room(pos):
            return pos, []
        best_room: tuple[float, Optional[Cell], list[Cell]] = (float("inf"), None, [])
        best_any = best_room
        for home in self.sanctuaries:
            if home == pos:
                continue  # here already, but full
            path = self._path(pos, home)
            if path:
                cost = self._route_cost(path, home)
                if cost < best_any[0]:
                    best_any = (cost, home, path)
                if cost < best_room[0] and has_room(home):
                    best_room = (cost, home, path)
        best = best_room if best_room[1] is not None else best_any
        if best[1] is None and self._is_sanctuary(pos):
            return pos, []
        return best[1], best[2]

    def _send_home(self, drone: Drone, reason: str = "") -> bool:
        """Head for the nearest reachable sanctuary. With a reason, a changed route
        counts as a replan. Returns False if no sanctuary is reachable."""
        drone.status = "returning"
        drone.target_survivor = None
        self._explore_goal.pop(drone.id, None)
        home, path = self._best_home((drone.x, drone.y), drone)
        if home is None:
            self._home.pop(drone.id, None)
            drone.path = []
            return False
        self._home[drone.id] = home
        if reason:
            self._replace_path(drone, path, reason)
        else:
            drone.path = path
        return True

    def _chain_next_target(self, drone: Drone) -> bool:
        """With spare capacity, pick up another survivor before heading home."""
        start = (drone.x, drone.y)
        best: Optional[tuple[float, Survivor, list]] = None
        for s in self.world.survivors:
            if s.rescued:
                continue
            if self.mode == "AUTONOMOUS":
                if not self._can_see(drone, s):
                    continue
            elif s.assigned_drone is not None:
                continue
            path = self._path(start, (s.x, s.y))
            if not path:
                continue
            score = self._score(s, path)
            if best is None or score > best[0]:
                best = (score, s, path)
        if best is None:
            return False
        _, s, path = best
        s.assigned_drone = drone.id
        drone.target_survivor = s.id
        drone.status = "en_route"
        drone.path = path
        self.log("ASSIGN", f"{_short(drone)} has room for {self.capacity - drone.carrying} more — "
                           f"heading to survivor #{s.id}")
        return True

    def _route_cost(self, path: list[Cell], goal: Cell) -> float:
        total = 0.0
        for c in path:
            cost = cell_cost(self.world, c, goal, self._costs)
            if cost is None:
                return float("inf")
            total += cost
        return total

    def _replace_path(self, drone: Drone, new_path: list[Cell], reason: str) -> None:
        """Swap in a new route. Replacing a non-empty route counts as a replan."""
        old = drone.path
        drone.path = new_path
        if old and new_path != old and not self._is_exploring(drone):
            self._counters["replans"] += 1
            self.log("REPLAN", f"⚠ {_short(drone)} rerouting — {reason}")

    def _reroute_all(self, reason: str) -> None:
        """Re-plan every moving drone after the map changed (incursion, Snap, threat map).

        A route is replaced if it is now blocked, no longer ends at the goal (survivor
        moved), or a strictly cheaper route exists. Drones left with no route at all
        are handled by step() (abort / stranded).
        """
        for d in self._active_drones():
            if d.status not in ("en_route", "returning") or not d.path or self._is_exploring(d):
                continue
            goal = self._goal_of(d)
            if goal is None:
                continue
            new = self._path((d.x, d.y), goal)
            if not new:
                continue
            moved = d.path[-1] != goal
            stale = moved or path_is_blocked(self.world, d.path[:-1])
            if stale or self._route_cost(new, goal) < self._route_cost(d.path, goal):
                why = f"survivor #{d.target_survivor} moved" if moved else reason
                self._replace_path(d, new, why)

    def _retask_after_loss(self, freed: list[Survivor], lost: str) -> None:
        """Offer survivors orphaned by a destroyed drone to drones already en route.

        An en-route drone switches if the orphan scores better than its current target
        and no idle drone would serve the orphan as well. Its old target goes back to
        the pool. CENTRAL mode only (no comms in a blackout), never for random strategy.
        """
        if self.mode != "CENTRAL" or self.strategy == "random":
            return
        for s in freed:
            if s.rescued or s.assigned_drone is not None:
                continue
            target = (s.x, s.y)
            best_idle = max(
                (self._score(s, p) for d in self._active_drones() if d.status == "idle"
                 for p in [self._path((d.x, d.y), target)] if p or (d.x, d.y) == target),
                default=None,
            )
            best = None  # (gain, new_score, drone, path, current_target)
            for d in self._active_drones():
                if d.status != "en_route" or d.target_survivor is None or not d.path:
                    continue
                cur = self._survivor(d.target_survivor)
                path = self._path((d.x, d.y), target)
                if cur is None or not path:
                    continue
                new_score = self._score(s, path)
                gain = new_score - self._score(cur, d.path)
                if gain > 0 and (best is None or gain > best[0]):
                    best = (gain, new_score, d, path, cur)
            if best is None or (best_idle is not None and best_idle >= best[1]):
                continue  # an idle drone will pick it up in assign_targets
            _, _, d, path, cur = best
            cur.assigned_drone = None
            s.assigned_drone = d.id
            d.target_survivor = s.id
            self._replace_path(d, path, f"retasked to survivor #{s.id} ({lost})")

    def _score(self, s: Survivor, path: list[Cell]) -> float:
        """Higher is better. Random strategy ignores priority and distance."""
        if self.strategy == "random":
            return self._decision_rng.random()
        return s.priority / (len(path) + 1)

    def _survivor(self, sid: Optional[int]) -> Optional[Survivor]:
        return next((s for s in self.world.survivors if s.id == sid), None)

    def _active_drones(self) -> list[Drone]:
        return [d for d in self.world.drones if d.status != "destroyed"]

    def _is_exploring(self, drone: Drone) -> bool:
        return drone.status == "en_route" and drone.target_survivor is None

    def _goal_of(self, drone: Drone) -> Optional[Cell]:
        if drone.status == "en_route":
            if drone.target_survivor is None:
                return self._explore_goal.get(drone.id)
            s = self._survivor(drone.target_survivor)
            return (s.x, s.y) if s else None
        if drone.status == "returning":
            return self._home.get(drone.id) or self.sanctuaries[0]
        return None

    def _release_target(self, drone: Drone) -> None:
        s = self._survivor(drone.target_survivor)
        if s and s.assigned_drone == drone.id and not s.rescued:
            s.assigned_drone = None
        drone.target_survivor = None

    def _set_idle(self, drone: Drone) -> None:
        drone.status = "idle"
        drone.path = []
        drone.target_survivor = None
        self._explore_goal.pop(drone.id, None)

    def _sense(self, drone: Drone) -> None:
        """Mark every cell within SENSOR_RADIUS of the drone as explored by it."""
        seen = self._explored.setdefault(drone.id, set())
        r = SENSOR_RADIUS
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dx * dx + dy * dy <= r * r and self.world.in_bounds(drone.x + dx, drone.y + dy):
                    seen.add((drone.x + dx, drone.y + dy))

    def _can_see(self, drone: Drone, s: Survivor) -> bool:
        return (s.x - drone.x) ** 2 + (s.y - drone.y) ** 2 <= SENSOR_RADIUS ** 2

    def _world_disrupted(self) -> None:
        """Something changed the map or survivors: re-check reachability and completion."""
        self._unreachable_logged.clear()
        self.complete = False

    def on_world_changed(self, survivors_replaced: bool = False) -> None:
        """Call after external data (risk map / survivor list) changes the world.

        Re-evaluates reachability. If the survivor list was replaced, drones heading
        to old survivor ids are recalled to idle where they are and re-dispatched.
        """
        self._world_disrupted()
        if survivors_replaced:
            self.rescue_ticks.clear()
            for d in self._active_drones():
                # Cargo refers to the old survivor list, which no longer exists.
                self._cargo[d.id] = []
                d.carrying = 0
                if d.status == "en_route":
                    self._set_idle(d)
        self._assign()

    # ------------------------------------------------------- external intel
    def apply_risk_map(self, risk_map: dict) -> int:
        """Load an external {"x,y": risk} map. Returns zones changed. Raises ValueError if invalid.

        With PROTECT_SANCTUARY, any entry for the sanctuary cell is ignored.
        """
        if PROTECT_SANCTUARY:
            keys = {f"{x},{y}" for x, y in self.sanctuaries}
            risk_map = {k: v for k, v in risk_map.items() if str(k).replace(" ", "") not in keys}
        if self._locked:  # a collapsed sanctuary stays collapsed, whatever an older map says
            locked = {f"{x},{y}" for x, y in self._locked}
            risk_map = {k: v for k, v in risk_map.items() if str(k).replace(" ", "") not in locked}
        changed = self.world.load_risk_map(risk_map)
        if changed:
            self._reroute_all("threat map updated")
        self.on_world_changed()
        return changed

    def refresh_risk(self, manual: bool = False) -> bool:
        """Pull a fresh threat map from risk_provider. Returns True if applied.

        When the provider fails, the current map is kept. The OFFLINE event is logged
        on every manual attempt, but only once per outage for automatic refreshes.
        """
        if self.risk_provider is None:
            self.ml_online = False
            self.log("ML_OFFLINE", "ML OFFLINE — using last known risk map (no ML source configured)")
            return False
        try:
            risk_map = self.risk_provider()
        except Exception as e:  # provider contract: raise anything when unavailable
            self.ml_online = False
            if manual or not self._ml_offline_logged:
                self._ml_offline_logged = True
                self.log("ML_OFFLINE", f"ML OFFLINE — using last known risk map ({e})")
            return False

        self.ml_online = True
        self._ml_offline_logged = False
        try:
            changed = self.apply_risk_map(risk_map)
        except ValueError as e:
            self.log("ML_ERROR", f"ML sent an invalid threat map, ignored ({e})")
            return False
        self.log("INTEL", f"🧠 F.R.I.D.A.Y. updated threat map ({changed} zones changed)")
        return True

    # ------------------------------------------------------------- assignment
    def _assign(self) -> None:
        if self.mode == "AUTONOMOUS":
            self._autonomous_assign()
        else:
            self.assign_targets()

    def assign_targets(self) -> int:
        """CENTRAL mode: dispatch every idle drone to its best survivor. Returns # assigned."""
        assigned = 0
        for drone in self._active_drones():
            if drone.status != "idle" or drone.carrying >= self.capacity:
                continue

            start = (drone.x, drone.y)
            best: Optional[tuple[float, Survivor, list]] = None
            for s in self.world.survivors:
                if s.rescued or s.assigned_drone is not None:
                    continue
                path = self._path(start, (s.x, s.y))
                if not path and start != (s.x, s.y):
                    if s.id not in self._unreachable_logged:
                        self._unreachable_logged.add(s.id)
                        self.log("UNREACHABLE", f"Survivor #{s.id} at ({s.x},{s.y}) has no safe route")
                    continue
                score = self._score(s, path)
                if best is None or score > best[0]:
                    best = (score, s, path)

            if best is None:
                continue
            _, s, path = best
            s.assigned_drone = drone.id
            drone.target_survivor = s.id
            drone.path = path
            drone.status = "en_route"
            assigned += 1
            self.log("ASSIGN", f"{_short(drone)} dispatched to survivor #{s.id}")
        return assigned

    def _autonomous_assign(self) -> None:
        """AUTONOMOUS mode: each drone decides alone, using only what it can see.

        No global assignment: two drones may chase the same survivor. Whoever arrives
        second breaks off and looks again.
        """
        for drone in self._active_drones():
            if drone.status not in ("idle", "en_route") or drone.carrying >= self.capacity:
                continue
            if drone.status == "en_route" and drone.target_survivor is not None:
                continue  # committed to a survivor

            start = (drone.x, drone.y)
            best: Optional[tuple[float, Survivor, list]] = None
            for s in self.world.survivors:
                if s.rescued or not self._can_see(drone, s):
                    continue
                path = self._path(start, (s.x, s.y))
                if not path and start != (s.x, s.y):
                    continue
                score = self._score(s, path)
                if best is None or score > best[0]:
                    best = (score, s, path)

            if best is not None:
                _, s, path = best
                s.assigned_drone = drone.id
                drone.target_survivor = s.id
                drone.path = path
                drone.status = "en_route"
                self._explore_goal.pop(drone.id, None)
                self.log("ASSIGN", f"{_short(drone)} spotted survivor #{s.id} — engaging")
                continue

            # Nothing visible: keep exploring.
            goal = self._explore_goal.get(drone.id)
            if self._is_exploring(drone) and goal and goal not in self._explored[drone.id]:
                continue  # current frontier target still unexplored
            goal = self._nearest_unexplored(drone)
            path = self._path(start, goal) if goal else []
            if path:
                drone.status = "en_route"
                drone.target_survivor = None
                drone.path = path
                self._explore_goal[drone.id] = goal
                continue

            # Fully explored: head home (or wait there).
            self._explore_goal.pop(drone.id, None)
            if not self._is_sanctuary(start):
                home, path = self._best_home(start)
                if home is not None and path:
                    self._send_home(drone)
                    continue
            self._set_idle(drone)

    def _nearest_unexplored(self, drone: Drone) -> Optional[Cell]:
        """BFS over passable cells for the closest cell this drone hasn't seen.

        Ties are broken randomly so drones leaving the same spot fan out.
        """
        explored = self._explored[drone.id]
        start = (drone.x, drone.y)
        seen = {start}
        frontier = [start]
        while frontier:
            found = [c for c in frontier if c not in explored]
            if found:
                return self.rng.choice(found)
            nxt = []
            for cx, cy in frontier:
                for dx, dy in NEIGHBORS4:
                    c = (cx + dx, cy + dy)
                    if c in seen or not self.world.in_bounds(*c):
                        continue
                    seen.add(c)
                    if self.world.zone(*c).risk != "collapsing":
                        nxt.append(c)
            frontier = nxt
        return None

    # ------------------------------------------------------------------- tick
    def step(self) -> None:
        self.world.tick = self.tick
        self._run_due_script()
        if (self.risk_provider and self.risk_refresh_ticks > 0
                and self.tick > 0 and self.tick % self.risk_refresh_ticks == 0):
            self.refresh_risk()  # before moving, so drones replan around new threats this tick
        for drone in self._active_drones():
            if drone.status == "en_route" and drone.target_survivor is not None:
                s = self._survivor(drone.target_survivor)
                if s is None or s.rescued:
                    # Another drone got there first (autonomous mode) — break off.
                    self.log("INFO", f"{_short(drone)} target already rescued — breaking off")
                    self._set_idle(drone)
                    continue
            if drone.status == "idle":
                continue
            self._replan_if_needed(drone)
            self._move(drone)
            self._sense(drone)
            self._check_arrival(drone)

        self._assign()
        self.tick += 1
        self.world.tick = self.tick
        self._update_completion()

    def _replan_if_needed(self, drone: Drone) -> None:
        goal = self._goal_of(drone)
        if goal is None:
            if self._is_exploring(drone):
                self._set_idle(drone)
            return
        pos = (drone.x, drone.y)
        # The goal cell itself is always enterable (see pathfinding.cell_cost),
        # so only the cells before it can block the route. A path that no longer
        # ends at the goal (survivor evacuated by an incursion) is also stale.
        moved = bool(drone.path) and drone.path[-1] != goal
        blocked = path_is_blocked(self.world, drone.path[:-1])
        home_gone = drone.status == "returning" and not self._is_sanctuary(goal)
        if not (blocked or moved or home_gone or (not drone.path and pos != goal)):
            return

        exploring = self._is_exploring(drone)
        if drone.status == "returning":
            # Re-pick the nearest reachable sanctuary, not just the old one.
            home, new_path = self._best_home(pos, drone)
            if home is not None:
                self._home[drone.id] = goal = home
            moved = False
        else:
            new_path = self._path(pos, goal)

        if not new_path and pos != goal:
            if exploring:
                self._set_idle(drone)  # pick another frontier cell this tick
            elif drone.status == "en_route":
                sid = drone.target_survivor
                self._release_target(drone)
                self._send_home(drone, f"lost route to survivor #{sid}, returning to sanctuary")
            else:
                drone.path = []
                if drone.id not in self._stranded:
                    self._stranded.add(drone.id)
                    self.log("STRANDED", f"{_short(drone)} has no route to a sanctuary, holding position")
            return

        self._stranded.discard(drone.id)
        if home_gone:
            reason = "sanctuary lost, heading to nearest safe zone"
        elif moved:
            reason = f"survivor #{drone.target_survivor} moved"
        else:
            reason = "incursion on path"
        self._replace_path(drone, new_path, reason)

    def _move(self, drone: Drone) -> None:
        """Move along the path using a per-drone budget, so fractional speeds work
        (0.5 = one cell every other tick; 2.0 = two cells per tick)."""
        budget = self._move_budget.get(drone.id, 0.0) + self.speed
        steps = int(budget + 1e-9)
        moved = 0
        for _ in range(steps):
            if not drone.path:
                break
            drone.x, drone.y = drone.path.pop(0)
            moved += 1
            self._counters["distance"] += 1
            self._drone_distance[drone.id] = self._drone_distance.get(drone.id, 0) + 1
            if self.world.zone(drone.x, drone.y).risk == "unstable":
                self._counters["risk_exposure"] += 1
            if self._goal_of(drone) == (drone.x, drone.y):
                break  # stop at the goal even if speed allows more
        # Stopping early (goal / no path) forfeits leftover movement.
        self._move_budget[drone.id] = budget - moved if moved == steps else 0.0

    def _check_arrival(self, drone: Drone) -> None:
        pos = (drone.x, drone.y)
        if drone.status == "en_route":
            if drone.target_survivor is None:
                if pos == self._explore_goal.get(drone.id):
                    self._set_idle(drone)  # reached frontier; decide again in _assign
                return
            s = self._survivor(drone.target_survivor)
            if s and pos == (s.x, s.y) and not s.rescued:
                s.rescued = True
                s.assigned_drone = drone.id
                self.rescue_ticks[s.id] = self.tick
                self._pickup_distance[s.id] = self._drone_distance.get(drone.id, 0)
                drone.carrying += 1
                self._cargo.setdefault(drone.id, []).append(s.id)
                drone.target_survivor = None
                self.log("RESCUE", f"{_short(drone)} picked up survivor #{s.id} at ({s.x},{s.y})")
                if drone.carrying < self.capacity and self._chain_next_target(drone):
                    return
                self._send_home(drone)
        elif drone.status == "returning" and self._is_sanctuary(pos) and self._can_drop_here(drone, pos):
            delivered = []
            for sid in self._cargo.get(drone.id, []):
                s = self._survivor(sid)
                if s:
                    s.delivered = True
                    delivered.append(s)
            drone.carrying = 0
            self._cargo[drone.id] = []
            self._set_idle(drone)
            if delivered:
                ids = ", ".join(f"#{s.id}" for s in delivered)
                shelter = self._shelter_at(pos)
                if shelter is not None:
                    where = shelter["name"]
                else:
                    where = "Wakanda" if pos == SANCTUARY else f"safe zone ({pos[0]},{pos[1]})"
                self.log("DELIVERED", f"{_short(drone)} delivered survivor {ids} to {where}")
                self._admit(delivered, shelter, drone)

    def _can_drop_here(self, drone: Drone, pos: Cell) -> bool:
        """Deliver at the chosen shelter, or at one we fly over if everyone aboard fits.
        (Routes can cross another shelter's cell on the way.)"""
        if pos == self._home.get(drone.id):
            return True
        sh = self._shelter_at(pos)
        if sh is None:
            return True  # ad-hoc sanctuary with no capacity limit
        # Places promised to other incoming drones are not ours to take.
        return sh["status"] != "collapsed" and self._free(sh, drone.id) >= len(self._cargo.get(drone.id, []))

    def _admit(self, survivors: list[Survivor], shelter: Optional[dict], drone: Drone) -> None:
        """Give delivered survivors a place in the shelter, if it has room and still stands."""
        for s in survivors:
            flown = self._drone_distance.get(drone.id, 0)
            trip = flown - self._pickup_distance.pop(s.id, flown)
            if self._track_trips:
                self._trips.append(trip)
            if shelter is None:
                continue  # an ad-hoc sanctuary (custom crisis): no capacity limit
            g = group("survivor", s.priority, 1, shelter["x"], shelter["y"], survivor_id=s.id)
            if shelter["status"] == "collapsed":
                s.shelter = shelter["id"]
                self.in_danger.append(g)
                self.log("DANGER", f"☢ Survivor #{s.id} delivered into the collapsed {shelter['name']} zone")
            elif shelter["occupants"] < shelter["capacity"]:
                s.shelter = shelter["id"]
                self._house(shelter["id"], g)
            else:
                s.shelter = None
                self.unsheltered.append(g)
                self.log("UNSHELTERED", f"⚠ {shelter['name']} is full — survivor #{s.id} waiting outside (UNSHELTERED)")

    # --------------------------------------------------------------- crises
    def _destroy(self, drone: Drone) -> list[Survivor]:
        """Destroy a drone; drop its cargo back into the world. Returns dropped survivors."""
        self._release_target(drone)
        dropped = []
        for sid in self._cargo.get(drone.id, []):
            s = self._survivor(sid)
            if s:
                s.rescued = False
                s.delivered = False
                s.assigned_drone = None
                self.rescue_ticks.pop(s.id, None)
                s.x, s.y = drone.x, drone.y
                dropped.append(s)
        self._cargo[drone.id] = []
        drone.carrying = 0
        drone.path = []
        drone.status = "destroyed"
        self._explore_goal.pop(drone.id, None)
        self._home.pop(drone.id, None)
        self._stranded.discard(drone.id)
        return dropped

    def _nearest_open_cell(self, origin: Cell) -> Optional[Cell]:
        """Closest non-collapsing, non-sanctuary cell to origin (BFS, ignoring terrain)."""
        q = deque([origin])
        seen = {origin}
        while q:
            c = q.popleft()
            if not self._is_sanctuary(c) and self.world.zone(*c).risk != "collapsing":
                return c
            for dx, dy in NEIGHBORS4:
                n = (c[0] + dx, c[1] + dy)
                if n not in seen and self.world.in_bounds(*n):
                    seen.add(n)
                    q.append(n)
        return None

    def _evacuate(self, cells: set[Cell]) -> list[Survivor]:
        """Survivors caught in collapsed cells flee to safety and become urgent."""
        moved = []
        for s in self.world.survivors:
            if s.rescued or (s.x, s.y) not in cells:
                continue
            dest = self._nearest_open_cell((s.x, s.y))
            if dest is None:
                continue
            s.x, s.y = dest
            s.priority = round(s.priority * 2, 2)
            moved.append(s)
            self.log("ALERT", f"Survivor #{s.id} fled to ({s.x},{s.y}) — priority now {s.priority}")
        return moved

    def crisis_destroy_drone(self, drone_id: Optional[int] = None) -> Drone:
        active = self._active_drones()
        if drone_id is None:
            if not active:
                raise ValueError("no active drones left")
            drone = self.rng.choice(active)
        else:
            drone = next((d for d in self.world.drones if d.id == drone_id), None)
            if drone is None:
                raise ValueError(f"no drone with id {drone_id}")
            if drone.status == "destroyed":
                raise ValueError(f"{_short(drone)} is already destroyed")

        orphan = self._survivor(drone.target_survivor)
        dropped = self._destroy(drone)
        self.log("CRISIS", f"☠ {_short(drone)} DESTROYED — reassigning targets")
        for s in dropped:
            self.log("ALERT", f"Survivor #{s.id} dropped at ({s.x},{s.y})")
        self._retask_after_loss(([orphan] if orphan else []) + dropped, f"{_short(drone)} lost")
        self._world_disrupted()
        return drone

    def crisis_incursion(self, n: int = 6, center: Optional[Cell] = None) -> list[Cell]:
        """Collapse a blob of n cells around center (random if None)."""
        if n < 1:
            raise ValueError("n must be at least 1")
        if center is None:
            cells = [(z.x, z.y) for z in self.world.zones() if not self._is_sanctuary((z.x, z.y))]
            open_cells = [c for c in cells if self.world.zone(*c).risk != "collapsing"]
            center = self.rng.choice(open_cells or cells)
        else:
            center = (int(center[0]), int(center[1]))
            if not self.world.in_bounds(*center) or self._is_sanctuary(center):
                raise ValueError(f"incursion center {center} is out of bounds or a sanctuary")

        # Grow a compact blob outward from the center (8-neighbourhood).
        cluster = [center]
        seen = {center}
        frontier = deque([center])
        while frontier and len(cluster) < n:
            cx, cy = frontier.popleft()
            nbrs = list(NEIGHBORS8)
            self.rng.shuffle(nbrs)
            for dx, dy in nbrs:
                c = (cx + dx, cy + dy)
                if c in seen or not self.world.in_bounds(*c) or self._is_sanctuary(c):
                    continue
                seen.add(c)
                cluster.append(c)
                frontier.append(c)
                if len(cluster) >= n:
                    break

        for c in cluster:
            self.world.zone(*c).risk = "collapsing"
        self.log("CRISIS", f"🌀 NEW INCURSION at ({center[0]},{center[1]})")
        self._evacuate(set(cluster))
        self._reroute_all("incursion on path")
        self._world_disrupted()
        return cluster

    def crisis_comms_blackout(self, on: bool = True) -> None:
        if on and self.comms_online:
            self.comms_online = False
            self.mode = "AUTONOMOUS"
            self.log("CRISIS", "🛰 COMMS BLACKOUT — Iron Legion switching to autonomous mode")
        elif not on and not self.comms_online:
            self.comms_online = True
            self.mode = "CENTRAL"
            self._reconcile_assignments()
            self.log("RESTORE", "📡 Comms restored — central command back online")
        self._world_disrupted()

    def _reconcile_assignments(self) -> None:
        """After a blackout: one drone per survivor, explorers stand down."""
        claimed: dict[int, int] = {}
        for d in self._active_drones():
            if self._is_exploring(d):
                self._set_idle(d)
            elif d.status == "en_route":
                if d.target_survivor in claimed:
                    self._set_idle(d)  # duplicate chase; central will re-dispatch
                else:
                    claimed[d.target_survivor] = d.id
        for s in self.world.survivors:
            if not s.rescued:
                s.assigned_drone = claimed.get(s.id)

    def crisis_new_wave(self, k: int = 5) -> list[Survivor]:
        if k < 1:
            raise ValueError("k must be at least 1")
        occupied = {(s.x, s.y) for s in self.world.survivors if not s.rescued}
        cells = [
            (z.x, z.y) for z in self.world.zones()
            if z.risk == "safe" and not self._is_sanctuary((z.x, z.y)) and (z.x, z.y) not in occupied
        ]
        next_id = max((s.id for s in self.world.survivors), default=-1) + 1
        new = [
            Survivor(id=next_id + i, x=x, y=y, priority=round(self.rng.uniform(*WAVE_PRIORITY), 2))
            for i, (x, y) in enumerate(self.rng.sample(cells, min(k, len(cells))))
        ]
        self.world.survivors.extend(new)
        self.log("CRISIS", f"🆘 New distress signals detected — {len(new)} survivors")
        self._world_disrupted()
        return new

    def crisis_snap(self) -> list[Drone]:
        active = self._active_drones()
        victims = self.rng.sample(active, len(active) // 2)
        orphans = [s for d in victims for s in [self._survivor(d.target_survivor)] if s]
        dropped = [s for d in victims for s in self._destroy(d)]

        safe = [(z.x, z.y) for z in self.world.zones()
                if z.risk == "safe" and not self._is_sanctuary((z.x, z.y))]
        dust = self.rng.sample(safe, round(len(safe) * SNAP_COLLAPSE_RATIO))
        for c in dust:
            self.world.zone(*c).risk = "collapsing"

        self.log("CRISIS", "🫰 THE SNAP — half the Legion lost")
        for d in victims:
            self.log("LOSS", f"{_short(d)} turned to dust")
        for s in dropped:
            self.log("ALERT", f"Survivor #{s.id} dropped at ({s.x},{s.y})")
        self._evacuate(set(dust))
        self._reroute_all("the Snap collapsed its route")
        self._retask_after_loss(orphans + dropped, "drones lost to the Snap")
        self._world_disrupted()
        return victims

    # ------------------------------------------------------- custom crisis engine
    def _parse_cell(self, value, what: str) -> Cell:
        if not (isinstance(value, (list, tuple)) and len(value) == 2
                and all(isinstance(v, int) and not isinstance(v, bool) for v in value)):
            raise ValueError(f"{what}: expected [x, y] integers, got {value!r}")
        cell = (value[0], value[1])
        if not self.world.in_bounds(*cell):
            raise ValueError(f"{what}: {list(cell)} is outside the {self.world.width}x{self.world.height} grid")
        return cell

    def _parse_cells(self, value, what: str) -> list[Cell]:
        if value is None:
            return []
        if not isinstance(value, list):
            raise ValueError(f"{what}: expected a list of [x, y]")
        return [self._parse_cell(v, what) for v in value]

    @staticmethod
    def _parse_number(config: dict, key: str, kind, lo, hi):
        if key not in config:
            return None
        v = config[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or (kind is int and not float(v).is_integer()):
            raise ValueError(f"{key}: expected {'an integer' if kind is int else 'a number'}, got {v!r}")
        v = kind(v)
        if not lo <= v <= hi:
            raise ValueError(f"{key}: must be between {lo} and {hi}, got {v}")
        return v

    def _spawn_drone(self) -> Drone:
        new_id = max((d.id for d in self.world.drones), default=-1) + 1
        x, y = self.sanctuaries[0]
        drone = Drone(id=new_id, name=f"Iron Legion Mk-{new_id + 1}", x=x, y=y)
        self.world.drones.append(drone)
        self._cargo[drone.id] = []
        self._explored[drone.id] = set()
        self._sense(drone)
        return drone

    def crisis_custom(self, config: dict) -> dict:
        """Apply an arbitrary crisis described by a dict (the surprise-twist hook).

        Everything is validated before anything changes. Keys (all optional):
          collapse_cells / unstable_cells: [[x, y], ...]
          speed_multiplier: float, drone speed relative to normal (0.25–4)
          capacity: int, survivors a drone carries before heading home (1–10)
          disable_drones / add_drones: int
          blocked_sanctuary: true (all current sanctuaries) or [x, y] (one of them)
          new_sanctuary: [x, y] or [[x, y], ...]; drones deliver to the nearest reachable one
          survivors: [{"x", "y", "priority"}], added to the current survivors
          message: str, shown in the log and banner
        Returns a summary of what was applied.
        """
        if not isinstance(config, dict):
            raise ValueError("custom crisis must be a JSON object")
        unknown = set(config) - CUSTOM_CRISIS_KEYS
        if unknown:
            raise ValueError(f"unknown keys {sorted(unknown)}; allowed: {sorted(CUSTOM_CRISIS_KEYS)}")

        # ---- validate everything first
        collapse = self._parse_cells(config.get("collapse_cells"), "collapse_cells")
        unstable = self._parse_cells(config.get("unstable_cells"), "unstable_cells")
        speed_mult = self._parse_number(config, "speed_multiplier", float, 0.25, 4.0)
        capacity = self._parse_number(config, "capacity", int, 1, 10)
        disable = self._parse_number(config, "disable_drones", int, 0, 50) or 0
        add = self._parse_number(config, "add_drones", int, 0, 20) or 0

        new_sanct = config.get("new_sanctuary")
        if new_sanct is None:
            new_cells: list[Cell] = []
        elif isinstance(new_sanct, list) and new_sanct and isinstance(new_sanct[0], list):
            new_cells = self._parse_cells(new_sanct, "new_sanctuary")
        else:
            new_cells = [self._parse_cell(new_sanct, "new_sanctuary")]

        blocked = config.get("blocked_sanctuary", False)
        sanctuaries = list(self.sanctuaries)
        if blocked is True:
            sanctuaries = []
        elif blocked not in (False, None):
            cell = self._parse_cell(blocked, "blocked_sanctuary")
            if cell not in sanctuaries:
                raise ValueError(f"blocked_sanctuary: {list(cell)} is not a sanctuary")
            sanctuaries.remove(cell)
        for c in new_cells:
            if c not in sanctuaries:
                sanctuaries.append(c)
        if not sanctuaries:
            raise ValueError("blocking the sanctuary needs a new_sanctuary: drones must have somewhere to go")

        new_survivors = config.get("survivors") or []
        if not isinstance(new_survivors, list):
            raise ValueError("survivors: expected a list of {x, y, priority}")
        parsed_survivors = []
        for i, s in enumerate(new_survivors):
            if not isinstance(s, dict) or "x" not in s or "y" not in s:
                raise ValueError(f"survivors[{i}]: needs x and y")
            cell = self._parse_cell([s["x"], s["y"]], f"survivors[{i}]")
            pr = s.get("priority", 1.0)
            if isinstance(pr, bool) or not isinstance(pr, (int, float)) or pr <= 0:
                raise ValueError(f"survivors[{i}].priority must be a positive number")
            parsed_survivors.append((cell, float(pr)))

        message = config.get("message")
        if message is not None and not isinstance(message, str):
            raise ValueError("message must be a string")

        # ---- apply
        applied: dict = {}
        self.log("CRISIS", message or "⚠ CUSTOM CRISIS — conditions changed")

        if sanctuaries != self.sanctuaries:
            gone = [c for c in self.sanctuaries if c not in sanctuaries]
            self.sanctuaries = sanctuaries
            for c in sanctuaries:
                self.world.zone(*c).risk = "safe"
            applied["sanctuaries"] = [list(c) for c in sanctuaries]
            where = ", ".join(f"({x},{y})" for x, y in sanctuaries)
            note = f"; ({', '.join(f'{x},{y}' for x, y in gone)}) blocked" if gone else ""
            self.log("ALERT", f"🛡 Sanctuary now at {where}{note}")

        collapsed = [c for c in collapse if not self._is_sanctuary(c)]
        for c in collapsed:
            self.world.zone(*c).risk = "collapsing"
        shaky = [c for c in unstable if not self._is_sanctuary(c) and c not in collapsed]
        for c in shaky:
            self.world.zone(*c).risk = "unstable"
        if collapsed or shaky:
            applied["cells"] = {"collapsing": len(collapsed), "unstable": len(shaky)}
            self._evacuate(set(collapsed))

        if parsed_survivors:
            next_id = max((s.id for s in self.world.survivors), default=-1) + 1
            for i, ((x, y), pr) in enumerate(parsed_survivors):
                self.world.survivors.append(Survivor(id=next_id + i, x=x, y=y, priority=pr))
            applied["survivors_added"] = len(parsed_survivors)
            self.log("ALERT", f"🆘 {len(parsed_survivors)} new survivor(s) reported")

        freed: list[Survivor] = []
        if disable:
            active = self._active_drones()
            for d in self.rng.sample(active, min(disable, len(active))):
                orphan = self._survivor(d.target_survivor)
                freed += ([orphan] if orphan else []) + self._destroy(d)
                self.log("LOSS", f"{_short(d)} disabled")
            applied["drones_disabled"] = min(disable, len(active))

        for _ in range(add):
            d = self._spawn_drone()
            self.log("INFO", f"{_short(d)} joins the Legion at ({d.x},{d.y})")
        if add:
            applied["drones_added"] = add

        if speed_mult is not None:
            self.speed = DRONE_SPEED * speed_mult
            applied["speed"] = self.speed
            self.log("ALERT", f"Drone speed now {self.speed:g} cell(s)/tick")
        if capacity is not None:
            self.capacity = capacity
            applied["capacity"] = capacity
            self.log("ALERT", f"Drone capacity now {capacity} survivor(s) per trip")

        # Every returning drone re-picks the nearest reachable sanctuary.
        if "sanctuaries" in applied:
            for d in self._active_drones():
                if d.status == "returning":
                    self._send_home(d, "sanctuary moved")
        self._reroute_all("conditions changed")
        self._retask_after_loss(freed, "drones disabled")
        self._world_disrupted()
        return applied

    # ------------------------------------------------------------ shelter network
    def _shelter_at(self, cell) -> Optional[dict]:
        cell = tuple(cell)
        return next((s for s in self.shelters.values() if (s["x"], s["y"]) == cell), None)

    def _active_shelters(self) -> list[dict]:
        return [s for s in self.shelters.values() if s["status"] != "collapsed"]

    def _reserved(self, shelter: dict, exclude_drone: Optional[int] = None) -> int:
        """Places promised to survivors already aboard drones heading to this shelter."""
        cell = (shelter["x"], shelter["y"])
        return sum(len(self._cargo.get(d.id, [])) for d in self._active_drones()
                   if d.id != exclude_drone and d.status == "returning" and self._home.get(d.id) == cell)

    def _free(self, shelter: dict, exclude_drone: Optional[int] = None) -> int:
        return shelter["capacity"] - shelter["occupants"] - self._reserved(shelter, exclude_drone)

    def _house(self, sid: str, g: dict) -> None:
        self._residents[sid].append(g)
        self.shelters[sid]["occupants"] = headcount(self._residents[sid])

    def enable_network(self, announce: bool = True) -> list[str]:
        """Use every active shelter as a delivery point. Returns the names newly added."""
        added = []
        for s in self._active_shelters():
            cell = (s["x"], s["y"])
            self.world.zone(*cell).risk = "safe"
            if cell not in self.sanctuaries:
                self.sanctuaries.append(cell)
                added.append(s["name"])
        self.network = True
        if announce and added:
            self.log("INFO", "🛡 Relief shelters online: " + ", ".join(added))
        return added

    def allocate_resources(self) -> dict:
        """Supplies for everyone in an active shelter.

        Before Zero Hour every shelter uses its own stock. After an adapted collapse,
        supplies are pooled (+ SALVAGE_RATE of the lost sanctuary's stock), medical goes to
        critical people first, and food/energy are shared max-min fairly with a 50% floor.
        """
        active = self._active_shelters()
        groups = {s["id"]: self._residents[s["id"]] for s in active}
        stocks = {s["id"]: {r: s[r] for r in RESOURCES} for s in active}
        names = {s["id"]: s["name"] for s in active}
        if self.zero_hour and self.zero_hour["adapt"]:
            lost = [s for s in self.shelters.values() if s["status"] == "collapsed"]
            salvage = {r: SALVAGE_RATE * sum(s[r] for s in lost) for r in RESOURCES}
            out = allocate(groups, stocks, "pooled", salvage, names)
            out["salvage_rate"] = SALVAGE_RATE
            return out
        return allocate(groups, stocks, "local", None, names)

    def unmet_needs(self, alloc: Optional[dict] = None) -> dict:
        """People without a safe place, and supply shortfalls per shelter."""
        alloc = alloc or self.allocate_resources()
        shortfall = {}
        for sid, row in alloc["shelters"].items():
            gap = {r: round(row["demand"][r] - row["allocated"][r], 1) for r in RESOURCES
                   if row["demand"][r] - row["allocated"][r] > 0.05}
            if gap:
                shortfall[sid] = gap
        total = {r: round(sum(g.get(r, 0) for g in shortfall.values()), 1) for r in RESOURCES}
        overcrowded = [s["name"] for s in self._active_shelters() if s["occupants"] > s["capacity"]]
        out = {
            "unsheltered_people": headcount(self.unsheltered),
            "unsheltered_critical": critical_count(self.unsheltered),
            "unsheltered_needs": demand_of(self.unsheltered),
            "in_danger": headcount(self.in_danger),
            "overcrowded": overcrowded,
            "shortfall": shortfall,
            "total_shortfall": total,
        }
        out["any"] = bool(out["unsheltered_people"] or out["in_danger"] or overcrowded or any(total.values()))
        return out

    # ------------------------------------------------------------ Round 3: Zero Hour
    def _edge_cells(self, center: Cell) -> list[Cell]:
        """Cells just outside the collapse radius, ordered around it."""
        cx, cy = center
        cells = [(x, y) for y in range(self.world.height) for x in range(self.world.width)
                 if COLLAPSE_RADIUS < math.hypot(x - cx, y - cy) <= COLLAPSE_RADIUS + 1.25]
        return sorted(cells, key=lambda c: math.atan2(c[1] - cy, c[0] - cx)) or [center]

    def _census_groups(self, shelter: dict) -> tuple[list[dict], str]:
        """The shelter's own residents as displaced groups: from the CV feed if there is one
        for this sanctuary, otherwise generated at the collapse edge (~20% critical)."""
        data, meta = _read_json(CV_DISPLACED_PATH), _read_json(CV_DISPLACED_META_PATH)
        same_site = not isinstance(meta, dict) or meta.get("collapsed_id") in (None, shelter["id"])
        if isinstance(data, list) and data and same_site:
            try:
                groups = []
                for i, d in enumerate(data):
                    x, y, n = int(d["x"]), int(d["y"]), int(d["group_size"])
                    if not self.world.in_bounds(x, y) or n < 1:
                        raise ValueError(f"entry {i} at ({x},{y}) size {n}")
                    groups.append(group("displaced", float(d.get("priority", 1.0)), n, x, y, gid=i))
                return groups, "cv"
            except (KeyError, TypeError, ValueError) as e:
                self.log("CV_ERROR", f"CV displaced-population file ignored ({e})")

        base = headcount(g for g in self._residents[shelter["id"]] if g["kind"] == "resident")
        edge = self._edge_cells((shelter["x"], shelter["y"]))
        rng = self._census_rng
        groups, left, i = [], base, 0
        while left > 0:
            size = min(left, rng.choice((1, 2, 2, 3, 3, 4)))
            x, y = edge[(i * 3) % len(edge)]
            groups.append(group("displaced", 1.0, size, x, y, gid=i))
            left -= size
            i += 1
        if groups:
            critical = set(rng.sample(range(len(groups)), max(1, round(CRITICAL_SHARE * len(groups)))))
            for k, g in enumerate(groups):
                g["priority"] = rng.choice((2.0, 3.0)) if k in critical else rng.choice((0.5, 1.0))
        return groups, "local"

    def apply_census(self, sanctuary_id: str = "wakanda") -> int:
        """Replace a shelter's anonymous residents with the counted, triaged population.

        Same people in every scenario, so the before/after comparison is fair. Also starts
        recording delivery trip lengths. Returns the number of people counted.
        """
        sh = self.shelters.get(sanctuary_id)
        if sh is None:
            raise ValueError(f"unknown sanctuary {sanctuary_id!r}; expected one of {sorted(self.shelters)}")
        self._track_trips = True
        if self._census_done:
            return headcount(self._residents[sh["id"]])
        groups, source = self._census_groups(sh)
        registered = headcount(g for g in self._residents[sh["id"]] if g["kind"] == "resident")
        self._residents[sh["id"]] = [g for g in self._residents[sh["id"]] if g["kind"] != "resident"] + groups
        sh["occupants"] = headcount(self._residents[sh["id"]])
        n, crit = headcount(groups), critical_count(groups)
        self._census_done = True
        self._census_source = source
        self._census_count = n
        if source == "cv":
            note = f" (registry said {registered})" if n != registered else ""
            self.log("INTEL", f"📷 CV census at {sh['name']}: {n} people, {crit} critical{note}")
        else:
            self.log("SAMPLE_DATA", f"📦 Using sample data — no CV feed, estimated {n} people at {sh['name']} ({crit} critical)")
        return n

    def _collapse_area(self, shelter: dict) -> tuple[set, set, str]:
        """(collapsing cells, unstable cells, source). Local rule, plus ML's post-collapse
        assessment of the blast area when ml/outputs has one for this sanctuary."""
        center = (shelter["x"], shelter["y"])
        collapsing, unstable = collapse_cells(self.world.width, self.world.height, center,
                                              COLLAPSE_RADIUS, COLLAPSE_SHOCKWAVE)
        source = "local"
        ml, meta = _read_json(ML_COLLAPSE_RISK_PATH), _read_json(ML_COLLAPSE_META_PATH)
        if isinstance(ml, dict) and (not isinstance(meta, dict) or meta.get("collapsed_id") in (None, shelter["id"])):
            source = "ml"
            reach = COLLAPSE_RADIUS + COLLAPSE_SHOCKWAVE
            for key, risk in ml.items():
                try:
                    x, y = (int(v) for v in str(key).split(","))
                except ValueError:
                    continue
                if not self.world.in_bounds(x, y) or math.hypot(x - center[0], y - center[1]) > reach:
                    continue  # only the blast area: the rest of the map is the sim's own
                if risk == "collapsing":
                    collapsing.add((x, y))
                elif risk == "unstable":
                    unstable.add((x, y))
        keep = {(s["x"], s["y"]) for s in self._active_shelters() if s is not shelter}
        return collapsing - keep, unstable - keep - collapsing, source

    def _suitability(self, shelter: dict) -> Optional[dict]:
        """ML shelter ratings {id: label} for this collapse, or None."""
        data, meta = _read_json(ML_SUITABILITY_PATH), _read_json(ML_COLLAPSE_META_PATH)
        if not isinstance(data, list) or (isinstance(meta, dict) and meta.get("collapsed_id") not in (None, shelter["id"])):
            return None
        ratings = {r["id"]: r["suitability"] for r in data
                   if isinstance(r, dict) and r.get("id") in self.shelters and r.get("suitability") in SUITABILITY_RANK}
        return ratings or None

    def _escape_cell(self, origin: Cell) -> Optional[Cell]:
        """Closest open cell to origin that still has a route to an active sanctuary.
        Falls back to the closest open cell if none connects."""
        q, seen, fallback = deque([origin]), {origin}, None
        while q:
            c = q.popleft()
            if not self._is_sanctuary(c) and self.world.zone(*c).risk != "collapsing":
                if fallback is None:
                    fallback = c
                if any(self._path(c, home) for home in self.sanctuaries):
                    return c
            for dx, dy in NEIGHBORS4:
                n = (c[0] + dx, c[1] + dy)
                if n not in seen and self.world.in_bounds(*n):
                    seen.add(n)
                    q.append(n)
        return fallback

    def _plan_path(self, a: Cell, b: Cell) -> Optional[list]:
        if tuple(a) == tuple(b):
            return []
        return self._path(tuple(a), tuple(b)) or None

    def _on_the_move(self) -> tuple[list[tuple[Drone, dict]], list[dict]]:
        """Snapshot: (drones with cargo + their cargo as a group, survivors still in the field)."""
        in_flight = []
        for d in self._active_drones():
            cargo = [self._survivor(i) for i in self._cargo.get(d.id, [])]
            cargo = [c for c in cargo if c]
            if not cargo:
                continue
            home = self._home.get(d.id) if d.status == "returning" else self._best_home((d.x, d.y), d)[0]
            route = len(d.path) if d.status == "returning" else len(self._path((d.x, d.y), home) if home else [])
            in_flight.append((d, group("in_flight", max(c.priority for c in cargo), len(cargo), d.x, d.y,
                                       drone_id=d.id, fixed=True, home=home, route=route,
                                       survivor_ids=[c.id for c in cargo])))
        field = [group("field", s.priority, 1, s.x, s.y, survivor_id=s.id, fixed=True)
                 for s in self.world.survivors if not s.rescued]
        return in_flight, field

    def _scenario(self, shelters: list[dict], groups: dict, active: set, routes, unsheltered, in_danger, alloc) -> dict:
        return {
            "shelters": {s["id"]: {"capacity": s["capacity"], "active": s["id"] in active, "groups": groups[s["id"]]}
                         for s in shelters},
            "unsheltered": unsheltered, "in_danger": in_danger, "routes": routes, "allocation": alloc,
        }

    def _stocks(self, ids) -> dict:
        return {sid: {r: self.shelters[sid][r] for r in RESOURCES} for sid in ids}

    def _plan_original(self, residents: dict, in_flight, field):
        """ORIGINAL plan, scored on the intact map: everyone reaches the shelter they were headed for."""
        shelters = list(self.shelters.values())
        targets = [s for s in self._active_shelters() if (s["x"], s["y"]) in self.sanctuaries]
        groups = {sid: [dict(g) for g in gs] for sid, gs in residents.items()}
        routes, unsheltered = [], []
        for _d, u in in_flight:
            sh = self._shelter_at(u["home"]) if u["home"] else None
            if sh:
                groups[sh["id"]].append(u)
                routes.append((u["route"], u["count"]))
            else:
                unsheltered.append(u)
        free = {s["id"]: s["capacity"] - headcount(groups[s["id"]]) for s in targets}
        assigned, left = relocate(field, targets, free, self._plan_path)
        dest = {}
        for a in assigned:
            groups[a["shelter"]].append(dict(a["unit"], count=a["count"]))
            routes.append((len(a["path"]), a["count"]))
            dest[a["unit"]["survivor_id"]] = (a["shelter"], len(a["path"]))
        unsheltered += [dict(x["unit"], count=x["count"]) for x in left]
        active = {s["id"] for s in self._active_shelters()}
        alloc = allocate({sid: groups[sid] for sid in active}, self._stocks(active), "local")
        return self._scenario(shelters, groups, active, routes, unsheltered, [], alloc), dest

    def _plan_no_adaptation(self, lost: dict, residents: dict, in_flight, field, dest):
        """NO ADAPTATION: drones keep their old destinations (the lost sanctuary included),
        residents walk to the nearest shelter regardless of capacity, supplies stay local."""
        shelters = list(self.shelters.values())
        others = self._active_shelters()
        center = (lost["x"], lost["y"])
        groups = {sid: [dict(g) for g in gs] for sid, gs in residents.items()}
        groups[lost["id"]] = []
        routes, unsheltered, danger = [], [], []
        for g in residents[lost["id"]]:
            sid, path = nearest_shelter(g, others, self._plan_path)
            if sid is None:
                danger.append(g)
            else:
                groups[sid].append(dict(g))
                routes.append((len(path), g["count"]))
        for _d, u in in_flight:
            routes.append((u["route"], u["count"]))
            if u["home"] == center:
                danger.append(u)
            elif u["home"] and self._shelter_at(u["home"]):
                groups[self._shelter_at(u["home"])["id"]].append(u)
            else:
                unsheltered.append(u)
        for u in field:
            target = dest.get(u["survivor_id"])
            if target is None:
                unsheltered.append(u)
                continue
            routes.append((target[1], 1))
            if target[0] == lost["id"]:
                danger.append(u)
            else:
                groups[target[0]].append(u)
        active = {s["id"] for s in others}
        alloc = allocate({sid: groups[sid] for sid in active}, self._stocks(active), "local")
        return self._scenario(shelters, groups, active, routes, unsheltered, danger, alloc)

    def _plan_adapted(self, lost: dict, residents: dict, in_flight, field, rank):
        """ADAPTED: capacity-constrained relocation (critical first, shortest safe route, ML
        suitability), drones re-homed, pooled supplies with salvage and fair shares."""
        shelters = list(self.shelters.values())
        others = self._active_shelters()
        center = (lost["x"], lost["y"])
        groups = {sid: [dict(g) for g in gs] for sid, gs in residents.items()}
        groups[lost["id"]] = []
        units = [dict(g) for g in residents[lost["id"]]]
        heading_here = [u for _d, u in in_flight if u["home"] == center]
        free = {s["id"]: s["capacity"] - headcount(groups[s["id"]]) for s in others}
        routes, unsheltered = [], []
        for _d, u in in_flight:
            if u["home"] != center and u["home"] and self._shelter_at(u["home"]):
                sid = self._shelter_at(u["home"])["id"]
                groups[sid].append(u)
                free[sid] = free.get(sid, 0) - u["count"]
                routes.append((u["route"], u["count"]))
        assigned, left = relocate(units + heading_here, others, free, self._plan_path, rank)
        for a in assigned:
            groups[a["shelter"]].append(dict(a["unit"], count=a["count"]))
            routes.append((len(a["path"]), a["count"]))
        unsheltered += [dict(x["unit"], count=x["count"]) for x in left]
        f_assigned, f_left = relocate(field, others, free, self._plan_path)
        for a in f_assigned:
            groups[a["shelter"]].append(dict(a["unit"], count=a["count"]))
            routes.append((len(a["path"]), a["count"]))
        unsheltered += [dict(x["unit"], count=x["count"]) for x in f_left]
        active = {s["id"] for s in others}
        salvage = {r: SALVAGE_RATE * lost[r] for r in RESOURCES}
        alloc = allocate({sid: groups[sid] for sid in active}, self._stocks(active), "pooled", salvage)
        scenario = self._scenario(shelters, groups, active, routes, unsheltered, [], alloc)
        return scenario, assigned, left

    def crisis_sanctuary_collapse(self, sanctuary_id: str = "wakanda", adapt: bool = True) -> dict:
        """ZERO HOUR: a sanctuary collapses. Its people must be relocated to the shelters left.

        adapt=True (default): mark the area unsafe, relocate the displaced within capacity,
        re-route drones, pool and re-prioritise supplies, and compare BEFORE vs NO ADAPTATION
        vs ADAPTED (self.comparison).
        adapt=False: the swarm keeps its original plan (baseline for run_zero_hour.py).
        """
        sh = self.shelters.get(sanctuary_id)
        if sh is None:
            raise ValueError(f"unknown sanctuary {sanctuary_id!r}; expected one of {sorted(self.shelters)}")
        if sh["status"] == "collapsed":
            raise ValueError(f"{sh['name']} has already collapsed")
        if not [s for s in self._active_shelters() if s is not sh]:
            raise ValueError("no other shelter is left to relocate people to")
        sid, name, center = sh["id"], sh["name"], (sh["x"], sh["y"])

        # a) BEFORE: count the population, snapshot everyone on the move, score the original plan.
        self.apply_census(sid)
        residents = {k: [dict(g) for g in v] for k, v in self._residents.items()}
        in_flight, field = self._on_the_move()
        before, dest = self._plan_original(residents, in_flight, field) if adapt else (None, {})

        # b) The sanctuary falls.
        sh["status"] = "collapsed"
        self.log("CRISIS", f"☢ ZERO HOUR — {name.upper()} COLLAPSED")
        info = {"sanctuary_id": sid, "name": name, "center": list(center), "tick": self.tick, "adapt": adapt,
                "primary": bool(sh.get("primary")), "relocations": [], "suitability": None,
                "sources": {"ml_risk": False, "ml_suitability": False,
                            "cv_displaced": self._census_count if self._census_source == "cv" else None,
                            "cv_source": self._census_source},
                "displaced_total": headcount(residents[sid]) + sum(u["count"] for _d, u in in_flight if u["home"] == center)}
        self.zero_hour = info

        if not adapt:
            self.log("ALERT", "No adaptation: drones keep the original plan, residents scatter to the nearest shelter")
            for g in residents[sid]:
                target, _path = nearest_shelter(g, self._active_shelters(), self._plan_path)
                if target is None:
                    self.in_danger.append(g)
                else:
                    self._house(target, dict(g, x=self.shelters[target]["x"], y=self.shelters[target]["y"]))
            self._residents[sid] = []
            sh["occupants"] = 0
            return info

        collapsing, unstable, risk_source = self._collapse_area(sh)
        for c in collapsing:
            self.world.zone(*c).risk = "collapsing"
            self._locked[c] = "collapsing"
        for c in unstable:
            if self.world.zone(*c).risk == "safe":
                self.world.zone(*c).risk = "unstable"
            self._locked[c] = self.world.zone(*c).risk
        if center in self.sanctuaries:
            self.sanctuaries.remove(center)
        self.enable_network()
        info["sources"]["ml_risk"] = risk_source == "ml"
        # Drones caught in the blast area climb out to the nearest open cell first.
        flight_units = {d.id: u for d, u in in_flight}
        for d in self._active_drones():
            if self.world.zone(d.x, d.y).risk != "collapsing":
                continue
            exit_cell = self._escape_cell((d.x, d.y))
            if exit_cell is None:
                continue
            d.x, d.y = exit_cell
            self._sense(d)
            self.log("ALERT", f"🚁 {_short(d)} scrambles out of the {name} blast zone to ({d.x},{d.y})")
            if d.id in flight_units:
                flight_units[d.id]["x"], flight_units[d.id]["y"] = exit_cell
            goal = self._goal_of(d)
            if d.status == "en_route" and goal is not None:
                d.path = self._path(exit_cell, goal)
            elif d.status == "idle":
                d.path = []
        # Everyone inside the blast area first gets out to the nearest open cell.
        for g in residents[sid]:
            if self.world.zone(g["x"], g["y"]).risk == "collapsing":
                exit_cell = self._escape_cell((g["x"], g["y"]))
                if exit_cell is not None:
                    g["x"], g["y"] = exit_cell
        if risk_source == "ml":
            self.log("INTEL", f"🧠 ML post-collapse threat map applied: {len(collapsing)} zones collapsing, {len(unstable)} unstable")
        else:
            self.log("SAMPLE_DATA", f"📦 Using sample data — no ML collapse map, local rule: {len(collapsing)} zones collapsing")

        # c) + d) relocate the displaced within capacity.
        ratings = self._suitability(sh)
        rank = {k: SUITABILITY_RANK[v] for k, v in ratings.items()} if ratings else None
        info["suitability"] = ratings
        info["sources"]["ml_suitability"] = ratings is not None
        if ratings:
            order = ", ".join(f"{self.shelters[k]['name']} {v}" for k, v in sorted(ratings.items(), key=lambda kv: SUITABILITY_RANK[kv[1]]) if k != sid)
            self.log("INTEL", f"🧠 ML shelter suitability: {order}")
        else:
            self.log("SAMPLE_DATA", "📦 No ML suitability ratings — ranking shelters by route length")
        no_adapt = self._plan_no_adaptation(sh, residents, in_flight, field, dest)
        adapted, assigned, left = self._plan_adapted(sh, residents, in_flight, field, rank)

        self._residents[sid] = []
        sh["occupants"] = 0
        per_shelter: dict[str, list[int]] = {}
        drones = {d.id: d for d, _u in in_flight}
        for a in assigned:
            u, target = a["unit"], self.shelters[a["shelter"]]
            if u["kind"] == "in_flight":
                d = drones[u["drone_id"]]
                self._home[d.id] = (target["x"], target["y"])
                self._replace_path(d, list(a["path"]), f"{name} lost, delivering to {target['name']}")
                continue
            self._house(target["id"], dict(u, count=a["count"], x=target["x"], y=target["y"]))
            if u["kind"] == "survivor" and u.get("survivor_id") is not None:
                s = self._survivor(u["survivor_id"])
                if s:
                    s.shelter = target["id"]
            stats = per_shelter.setdefault(target["id"], [0, 0])
            stats[0] += a["count"]
            stats[1] += a["count"] if u["priority"] >= 2 else 0
            info["relocations"].append({"shelter": target["id"], "count": a["count"], "critical": u["priority"] >= 2,
                                        "from": [u["x"], u["y"]], "path": [list(c) for c in a["path"]]})
        for target_id, (n, crit) in per_shelter.items():
            extra = f", {crit} critical" if crit else ""
            self.log("RELOCATE", f"🚶 {n} civilians relocating to {self.shelters[target_id]['name']}{extra}")
        for x in left:
            u = x["unit"]
            if u["kind"] == "in_flight":
                d = drones[u["drone_id"]]
                self._send_home(d, f"{name} lost, no shelter space: heading to the nearest safe zone")
                continue
            self.unsheltered.append(dict(u, count=x["count"]))
            if u["kind"] == "survivor" and u.get("survivor_id") is not None:
                s = self._survivor(u["survivor_id"])
                if s:
                    s.shelter = None
        if left:
            n = sum(x["count"] for x in left if x["unit"]["kind"] != "in_flight")
            crit = sum(x["count"] for x in left if x["unit"]["kind"] != "in_flight" and x["unit"]["priority"] >= 2)
            if n:
                self.log("UNSHELTERED", f"⚠ No shelter space left for {n} civilians ({crit} critical) — UNSHELTERED")

        # e) every drone still flying to the lost sanctuary re-plans; survivors flee the blast.
        for d in self._active_drones():
            if d.status == "returning" and self._home.get(d.id) == center:
                self._send_home(d, f"{name} lost, heading to the nearest shelter with room")
        self._evacuate(collapsing)
        self._reroute_all(f"{name} collapse zone")

        # f) + g) supplies and unmet needs.
        alloc = self.allocate_resources()
        cov = alloc["totals"]["coverage"]
        self.log("SUPPLY", f"📦 Supply network pooled (+{int(SALVAGE_RATE * 100)}% salvaged from {name}): "
                           f"food {cov['food']:.0f}%, energy {cov['energy']:.0f}%, medical {cov['medical']:.0f}%")
        unmet = self.unmet_needs(alloc)
        if unmet["any"]:
            short = ", ".join(f"{r} {v:g}" for r, v in unmet["total_shortfall"].items() if v)
            self.log("UNMET", f"UNMET NEEDS: {unmet['unsheltered_people']} unsheltered"
                              + (f", shortfall {short}" if short else ""))

        # h) + i) compare the three plans.
        self.comparison = {
            "tick": self.tick,
            "sanctuary": name,
            "before": evaluate(before),
            "no_adaptation": evaluate(no_adapt),
            "adapted": evaluate(adapted),
            "better": METRIC_BETTER,
            "kind": "projection",
        }
        self._world_disrupted()
        return info

    def outcome(self) -> dict:
        """Metrics for what actually happened (use after the mission ends)."""
        shelters = list(self.shelters.values())
        groups = {s["id"]: list(self._residents[s["id"]]) for s in shelters}
        left_behind = [group("field", s.priority, 1, s.x, s.y, survivor_id=s.id)
                       for s in self.world.survivors if not s.delivered]
        routes = [(len(r["path"]), r["count"]) for r in (self.zero_hour or {}).get("relocations", [])]
        routes += [(t, 1) for t in self._trips]
        active = {s["id"] for s in self._active_shelters()}
        scenario = self._scenario(shelters, groups, active, routes, self.unsheltered + left_behind,
                                  self.in_danger, self.allocate_resources())
        return evaluate(scenario)

    # ------------------------------------------------------------ demo script
    def _busiest_path_cell(self) -> Optional[Cell]:
        """The cell most drone routes pass through (ties: middle of the longest route)."""
        counts: dict[Cell, int] = {}
        longest: list[Cell] = []
        for d in self._active_drones():
            route = [c for c in d.path[:-1] if not self._is_sanctuary(c)]
            for c in route:
                counts[c] = counts.get(c, 0) + 1
            if len(route) > len(longest):
                longest = route
        if not counts:
            return None
        top = max(counts.values())
        mid = longest[len(longest) // 2] if longest else None
        if mid is not None and counts.get(mid) == top:
            return mid
        return max(counts, key=lambda c: (counts[c], -abs(c[0] - (mid or c)[0]) - abs(c[1] - (mid or c)[1])))

    def _demo_open(self) -> None:
        with open(SAMPLE_RISK_PATH, encoding="utf-8") as f:
            risk_map = json.load(f)
        with open(SAMPLE_SURVIVORS_PATH, encoding="utf-8") as f:
            survivors = json.load(f)
        self.log("DEMO", "🎬 OPERATION LAST SANCTUARY — Iron Legion deployed")
        self.world.load_risk_map(risk_map)
        self.world.load_survivors(survivors)
        self.on_world_changed(survivors_replaced=True)

    def run_demo_script(self) -> None:
        """Install the scripted demo. Each action runs at the start of its tick."""
        self.demo_active = True
        self.script = {
            0: self._demo_open,
            15: lambda: self.crisis_incursion(n=8, center=self._busiest_path_cell()),
            30: self.crisis_destroy_drone,
            45: lambda: self.crisis_comms_blackout(True),
            60: lambda: self.crisis_comms_blackout(False),
            70: lambda: self.crisis_new_wave(k=4),
        }
        self._run_due_script()  # T0 happens now, so the opening map shows immediately

    def _run_due_script(self) -> None:
        action = self.script.pop(self.tick, None)
        if action is not None:
            action()

    # ------------------------------------------------------------------ state
    def state(self, full_events: bool = False) -> dict:
        """Full sim state. The event log is trimmed to the last 15 unless full_events."""
        self.world.tick = self.tick
        data = self.world.to_dict()
        data["tick"] = self.tick
        data["stats"] = dict(self.stats)
        data["events"] = list(self.events) if full_events else self.events[-RECENT_EVENTS:]
        data["mode"] = self.mode
        data["comms_online"] = self.comms_online
        data["complete"] = self.complete
        data["sensor_radius"] = SENSOR_RADIUS
        data["metrics"] = self.metrics()
        data["integrations"] = {
            "ml_online": self.ml_online,
            "risk_refresh_ticks": self.risk_refresh_ticks if self.risk_provider else None,
        }
        data["sanctuaries"] = [list(c) for c in self.sanctuaries]
        data["params"] = {"speed": self.speed, "capacity": self.capacity}
        data["demo"] = {"active": self.demo_active, "pending": sorted(self.script)}
        data["report"] = self.report() if self.complete else None
        # Round 3: shelter network, supplies, Zero Hour comparison.
        alloc = self.allocate_resources()
        data["shelters"] = [
            {**s, "reserved": self._reserved(s), "critical": critical_count(self._residents[s["id"]]),
             "in_use": (s["x"], s["y"]) in self.sanctuaries}
            for s in self.shelters.values()
        ]
        data["network"] = self.network
        data["zero_hour"] = self.zero_hour
        data["resources"] = alloc
        data["unmet"] = self.unmet_needs(alloc)
        data["comparison"] = self.comparison
        return data

    def report(self) -> dict:
        """Final MISSION REPORT numbers (shown as an overlay when the mission ends)."""
        survivors = self.world.survivors
        critical = [s for s in survivors if s.priority >= CRITICAL_PRIORITY]
        rescued = self.rescued_count()
        return {
            "outcome": "COMPLETE" if self._active_drones() else "FAILED",
            "rescued": rescued,
            "total": len(survivors),
            "rescue_rate": min(100.0, round(100 * rescued / len(survivors), 1)) if survivors else 0.0,
            "mission_ticks": self.tick,
            "replans": self._counters["replans"],
            "risk_exposure": self._counters["risk_exposure"],
            "drones_lost": sum(d.status == "destroyed" for d in self.world.drones),
            "drones_total": len(self.world.drones),
            "critical_saved": sum(s.delivered for s in critical),
            "critical_total": len(critical),
        }

    def metrics(self) -> dict:
        """Live mission metrics (served by GET /metrics and shown in the viewer)."""
        total = len(self.world.survivors)
        times = list(self.rescue_ticks.values())
        return {
            "rescue_rate": min(100.0, round(100 * self.rescued_count() / total, 1)) if total else 0.0,
            "rescued": self.rescued_count(),
            "total": total,
            "avg_rescue_time": round(sum(times) / len(times), 1) if times else None,
            "risk_exposure": self._counters["risk_exposure"],
            "active_drones": len(self._active_drones()),
            "total_drones": len(self.world.drones),
            "mode": self.mode,
            "strategy": self.strategy,
        }

    def is_done(self) -> bool:
        """No drone has anything left to do (or no drones are left)."""
        active = self._active_drones()
        if not active:
            return True
        # A stranded drone (walled in by collapse) can't act until the map changes.
        if any(d.status != "idle" and d.id not in self._stranded for d in active):
            return False
        if self.mode == "AUTONOMOUS":
            return True  # every drone looked, explored everything it can reach, and went home
        return all(
            s.rescued or s.assigned_drone is not None or s.id in self._unreachable_logged
            for s in self.world.survivors
        )

    def _update_completion(self) -> None:
        done = self.is_done()
        if done and not self.complete:
            left = sum(not s.delivered for s in self.world.survivors)
            if not self._active_drones():
                self.log("FAILED", f"☠ Iron Legion lost — {left} survivor(s) left behind")
            else:
                extra = f" — {left} survivor(s) unreachable" if left else ""
                self.log("COMPLETE", f"Mission complete in {self.tick} ticks{extra}")
        self.complete = done

    def run_until_done(self, max_ticks: int = 300) -> dict:
        while self.tick < max_ticks:
            self.step()
            if self.complete:
                break
        else:
            self.log("TIMEOUT", f"Stopped after {max_ticks} ticks")
        return self.state()


def run_zero_hour(seed: int = DEMO_SEED, adapt: bool = True, collapse: bool = True,
                  sanctuary_id: str = "wakanda", collapse_tick: int = ZERO_HOUR_TICK,
                  max_ticks: int = 400, primary_first: bool = ZERO_HOUR_PRIMARY_FIRST) -> SwarmController:
    """One complete Zero Hour mission.

    collapse=False is the ORIGINAL plan (same people counted, nothing collapses).
    adapt=False collapses the sanctuary but the swarm keeps its original plan.
    primary_first: before the collapse, every rescue goes to the primary sanctuary.
    """
    sim = SwarmController(World.random(seed=seed), seed=seed, network=not primary_first)
    while sim.tick < collapse_tick:
        sim.step()
    if collapse:
        sim.crisis_sanctuary_collapse(sanctuary_id, adapt=adapt)
    else:
        sim.apply_census(sanctuary_id)
    sim.run_until_done(max_ticks)
    return sim


if __name__ == "__main__":
    import sys

    try:  # Windows consoles may default to cp1252
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

    if "--zero-hour" in sys.argv:
        for label, kwargs in (("ORIGINAL", {"collapse": False}), ("NO ADAPTATION", {"adapt": False}),
                              ("ADAPTED", {"adapt": True})):
            sim = run_zero_hour(**kwargs)
            print(f"{label:<14} ticks={sim.tick:<4} {sim.outcome()}")
        sys.exit(0)

    demo_crises = "--doom" in sys.argv
    swarm = SwarmController(World.random(seed=42), seed=42)

    if demo_crises:
        script = {
            8: swarm.crisis_incursion,
            15: swarm.crisis_destroy_drone,
            22: swarm.crisis_comms_blackout,
            30: swarm.crisis_new_wave,
            55: lambda: swarm.crisis_comms_blackout(on=False),
            70: swarm.crisis_snap,
        }
        while swarm.tick < 300:
            if swarm.tick in script:
                script[swarm.tick]()
            swarm.step()
            if swarm.complete and swarm.tick > max(script):
                break
    else:
        swarm.run_until_done()

    for e in swarm.events:
        print(f"[t={e['tick']:>3}] {e['type']:<11} {e['msg']}")

    total = len(swarm.world.survivors)
    print()
    print(f"Ticks:    {swarm.tick}")
    print(f"Rescued:  {swarm.stats['rescued']}/{total}")
    print(f"Replans:  {swarm.stats['replans']}")
    print(f"Distance: {swarm.stats['distance']} cells")
    print(f"Mode:     {swarm.mode}")
