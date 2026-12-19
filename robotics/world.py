"""World state for the rescue-drone simulation."""

from __future__ import annotations

import json
import random as _random
from typing import Iterable, Optional

from config import (
    COLLAPSING_RATIO,
    GRID_H,
    GRID_W,
    NUM_DRONES,
    NUM_SURVIVORS,
    RISK_LEVELS,
    SANCTUARY,
    UNSTABLE_RATIO,
)
from models import Drone, Survivor, Zone

# Survivor triage levels: minor, moderate, injured, critical.
SURVIVOR_PRIORITIES = (0.5, 1.0, 2.0, 3.0)
SURVIVOR_PRIORITY_WEIGHTS = (0.3, 0.3, 0.25, 0.15)


class World:
    def __init__(self, width: int = GRID_W, height: int = GRID_H) -> None:
        self.width = width
        self.height = height
        self.tick = 0
        # grid[y][x]
        self.grid: list[list[Zone]] = [
            [Zone(x, y) for x in range(width)] for y in range(height)
        ]
        self.survivors: list[Survivor] = []
        self.drones: list[Drone] = []
        self.events: list[dict] = []

    # ------------------------------------------------------------------ helpers
    def in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height

    def zone(self, x: int, y: int) -> Zone:
        return self.grid[y][x]

    def zones(self) -> Iterable[Zone]:
        for row in self.grid:
            yield from row

    def log(self, kind: str, **data) -> None:
        self.events.append({"tick": self.tick, "type": kind, **data})

    def spawn_drones(self, n: int = NUM_DRONES) -> None:
        sx, sy = SANCTUARY
        self.drones = [
            Drone(id=i, name=f"Iron Legion Mk-{i + 1}", x=sx, y=sy) for i in range(n)
        ]

    # --------------------------------------------------------------- generation
    @classmethod
    def random(cls, seed: Optional[int] = None) -> "World":
        rng = _random.Random(seed)
        w = cls()

        # Assign risks; the sanctuary is always safe.
        cells = [(x, y) for y in range(w.height) for x in range(w.width) if (x, y) != SANCTUARY]
        rng.shuffle(cells)
        total = w.width * w.height
        n_collapsing = round(total * COLLAPSING_RATIO)
        n_unstable = round(total * UNSTABLE_RATIO)
        for x, y in cells[:n_collapsing]:
            w.zone(x, y).risk = "collapsing"
        for x, y in cells[n_collapsing:n_collapsing + n_unstable]:
            w.zone(x, y).risk = "unstable"

        # Populations / injuries.
        for z in w.zones():
            if (z.x, z.y) == SANCTUARY:
                continue
            z.population = rng.randint(0, 50)
            z.injured = rng.randint(0, z.population // 3) if z.population else 0

        # Survivors on non-collapsing, non-sanctuary cells.
        candidates = [
            (z.x, z.y) for z in w.zones()
            if z.risk != "collapsing" and (z.x, z.y) != SANCTUARY
        ]
        for i, (x, y) in enumerate(rng.sample(candidates, min(NUM_SURVIVORS, len(candidates)))):
            priority = rng.choices(SURVIVOR_PRIORITIES, weights=SURVIVOR_PRIORITY_WEIGHTS)[0]
            w.survivors.append(Survivor(id=i, x=x, y=y, priority=priority))

        w.spawn_drones()
        w.log("world_generated", seed=seed)
        return w

    # ------------------------------------------------------- external inputs
    def load_risk_map(self, risk_map: dict[str, str]) -> int:
        """Overwrite zone risks from {"x,y": "safe"|"unstable"|"collapsing"}.

        Returns the number of zones updated. Invalid keys/values raise ValueError,
        and the whole map is validated first, so a bad entry changes nothing.
        """
        parsed: list[tuple[int, int, str]] = []
        for key, risk in risk_map.items():
            try:
                x, y = (int(v) for v in key.split(","))
            except (ValueError, AttributeError):
                raise ValueError(f"bad risk-map key {key!r}; expected 'x,y'") from None
            if not self.in_bounds(x, y):
                raise ValueError(f"risk-map key {key!r} out of bounds")
            if risk not in RISK_LEVELS:
                raise ValueError(f"bad risk {risk!r} at {key}; expected one of {RISK_LEVELS}")
            parsed.append((x, y, risk))

        updated = 0
        for x, y, risk in parsed:
            if self.zone(x, y).risk != risk:
                self.zone(x, y).risk = risk
                updated += 1
        self.log("risk_map_loaded", entries=len(risk_map), changed=updated)
        return updated

    def load_survivors(self, survivors: list[dict]) -> None:
        """Replace survivors from [{"x": .., "y": .., "priority": ..}, ...]."""
        loaded: list[Survivor] = []
        for i, s in enumerate(survivors):
            x, y = int(s["x"]), int(s["y"])
            if not self.in_bounds(x, y):
                raise ValueError(f"survivor {i} at ({x},{y}) out of bounds")
            loaded.append(Survivor(id=i, x=x, y=y, priority=float(s.get("priority", 1.0))))
        self.survivors = loaded
        self.log("survivors_loaded", count=len(loaded))

    # ---------------------------------------------------------------- output
    def to_dict(self) -> dict:
        return {
            "tick": self.tick,
            "zones": [z.to_dict() for z in self.zones()],
            "survivors": [s.to_dict() for s in self.survivors],
            "drones": [d.to_dict() for d in self.drones],
            "events": list(self.events),
        }

    def to_json(self, **kwargs) -> str:
        return json.dumps(self.to_dict(), **kwargs)


if __name__ == "__main__":
    from collections import Counter

    world = World.random(seed=42)
    state = json.loads(world.to_json())

    risks = Counter(z["risk"] for z in state["zones"])
    print(f"Tick: {state['tick']}")
    print(f"Grid: {world.width}x{world.height} = {len(state['zones'])} zones")
    print("Risk breakdown:", dict(risks))
    print(f"Survivors ({len(state['survivors'])}):")
    for s in state["survivors"]:
        print(f"  #{s['id']:>2} at ({s['x']:>2},{s['y']:>2})  priority={s['priority']:.2f}")
    print(f"Drones ({len(state['drones'])}):")
    for d in state["drones"]:
        print(f"  {d['name']} at ({d['x']},{d['y']})  status={d['status']}")
    print("Events:", state["events"])
    print(f"JSON size: {len(world.to_json())} bytes")
