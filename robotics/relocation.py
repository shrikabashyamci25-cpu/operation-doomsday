"""Round 3 — Zero Hour planning rules: needs, relocation, fair supply allocation, metrics.

Pure functions with no simulation state, so the ORIGINAL plan, the NO-ADAPTATION plan
and the ADAPTED plan are all scored by exactly the same rules.

A "group" is a dict of people who move together:
    {"kind": "resident" | "displaced" | "survivor" | "in_flight" | "field",
     "priority": float, "count": int, "x": int, "y": int, ...}
"""

from __future__ import annotations

import math
from typing import Callable, Optional

from config import CRITICAL_NEEDS_PRIORITY, FAIR_FLOOR

Cell = tuple[int, int]
PathFn = Callable[[Cell, Cell], Optional[list]]  # returns a path, [] when start == goal, None if unreachable

RESOURCES = ("food", "energy", "medical")
SUITABILITY_RANK = {"high": 0, "medium": 1, "low": 2, "unsuitable": 3}


# ------------------------------------------------------------------ people
def is_critical(priority: float) -> bool:
    return priority >= CRITICAL_NEEDS_PRIORITY


def needs_for(priority: float) -> dict:
    """Per-person needs: 1 food, 1 energy, and 2 medical if critical."""
    return {"food": 1, "energy": 1, "medical": 2 if is_critical(priority) else 0}


def group(kind: str, priority: float, count: int, x: int, y: int, **extra) -> dict:
    return {"kind": kind, "priority": float(priority), "count": int(count), "x": int(x), "y": int(y), **extra}


def headcount(groups) -> int:
    return sum(g["count"] for g in groups)


def critical_count(groups) -> int:
    return sum(g["count"] for g in groups if is_critical(g["priority"]))


def demand_of(groups) -> dict:
    return {r: sum(g["count"] * needs_for(g["priority"])[r] for g in groups) for r in RESOURCES}


def collapse_cells(width: int, height: int, center: Cell, radius: int, shockwave: int):
    """(collapsing, unstable) cell sets: within radius, and out to radius + shockwave."""
    cx, cy = center
    collapsing, unstable = set(), set()
    for y in range(height):
        for x in range(width):
            d = math.hypot(x - cx, y - cy)
            if d <= radius:
                collapsing.add((x, y))
            elif d <= radius + shockwave:
                unstable.add((x, y))
    return collapsing, unstable


# ------------------------------------------------------------------ relocation
def _options(unit: dict, shelters: list[dict], path_fn: PathFn, rank: Optional[dict]):
    """Reachable shelters for a unit, best first: suitability class, then route length."""
    out = []
    for s in shelters:
        path = path_fn((unit["x"], unit["y"]), (s["x"], s["y"]))
        if path is None:
            continue
        out.append(((rank or {}).get(s["id"], 0), len(path), s["id"], path))
    return sorted(out, key=lambda o: o[:3])


def relocate(units: list[dict], shelters: list[dict], free: dict, path_fn: PathFn,
             rank: Optional[dict] = None, split: bool = True):
    """Capacity-constrained relocation. Critical groups first, then shortest safe route.

    units: groups with positions. A group with "fixed": True (a drone's cargo) is never split.
    free: shelter id -> free places; updated in place.
    rank: shelter id -> rank (lower is better), e.g. from ML suitability.
    Returns (assignments, unsheltered):
        assignments: [{"unit", "shelter", "count", "path"}]
        unsheltered: [{"unit", "count"}]
    """
    planned = []
    for u in units:
        opts = _options(u, shelters, path_fn, rank)
        nearest = min((o[1] for o in opts), default=math.inf)
        planned.append((not is_critical(u["priority"]), nearest, -u["priority"], u, opts))
    planned.sort(key=lambda p: p[:3])

    assignments, unsheltered = [], []
    for *_, u, opts in planned:
        left = u["count"]
        for _rank, _len, sid, path in opts:
            room = free.get(sid, 0)
            if room <= 0:
                continue
            if u.get("fixed") or not split:
                if room < left:
                    continue
                take = left
            else:
                take = min(left, room)
            free[sid] = room - take
            assignments.append({"unit": u, "shelter": sid, "count": take, "path": path})
            left -= take
            if left == 0:
                break
        if left:
            unsheltered.append({"unit": u, "count": left})
    return assignments, unsheltered


def nearest_shelter(unit: dict, shelters: list[dict], path_fn: PathFn):
    """(shelter id, path) of the closest reachable shelter, ignoring capacity, or (None, None)."""
    opts = _options(unit, shelters, path_fn, None)
    return (opts[0][2], opts[0][3]) if opts else (None, None)


# ------------------------------------------------------------------ supplies
def water_fill(items: list[tuple[int, float]], supply: float, floor: float = 0.0) -> list[float]:
    """Max-min fair split of `supply` among people.

    items: [(people, need per person)]. Each person first gets `floor` of their need
    (shared proportionally if even that is impossible); the rest is water-filled so
    nobody gets more until everyone below them is covered. Returns total per item.
    """
    demand = [c * n for c, n in items]
    if supply >= sum(demand) - 1e-9:
        return demand
    base = [d * floor for d in demand]
    if sum(base) >= supply:
        f = supply / sum(base) if sum(base) else 0.0
        return [b * f for b in base]
    remaining = supply - sum(base)
    rest = [(c, n * (1 - floor)) for c, n in items]
    people = sum(c for c, r in rest if r > 0)
    level, used = 0.0, 0.0
    for c, r in sorted((x for x in rest if x[1] > 0), key=lambda x: x[1]):
        cost = people * (r - level)
        if used + cost >= remaining:
            level += (remaining - used) / people
            break
        used += cost
        level = r
        people -= c
    return [b + c * min(r, level) for b, (c, r) in zip(base, rest)]


def allocate(shelter_groups: dict, stocks: dict, policy: str, salvage: Optional[dict] = None,
             names: Optional[dict] = None) -> dict:
    """Allocate supplies to the people in each active shelter.

    shelter_groups: id -> groups living there.  stocks: id -> {"food", "energy", "medical"}.
    policy "pooled" (ADAPTED): all stocks (+ salvage) form one pool; medical goes to critical
        people first, then food/energy are split max-min fairly with a FAIR_FLOOR minimum.
    policy "local" (ORIGINAL plan): every shelter uses only its own stock.
    """
    ids = list(shelter_groups)
    salvage = salvage or {r: 0 for r in RESOURCES}
    out = {"policy": policy, "salvaged": {r: round(salvage.get(r, 0), 1) for r in RESOURCES}, "shelters": {}}
    alloc = {sid: {r: 0.0 for r in RESOURCES} for sid in ids}

    def fill(scope_ids, supply, resource, floor):
        items, owners = [], []
        for sid in scope_ids:
            for g in shelter_groups[sid]:
                need = needs_for(g["priority"])[resource]
                if need:
                    items.append((g["count"], need))
                    owners.append(sid)
        for sid, a in zip(owners, water_fill(items, supply, floor)):
            alloc[sid][resource] += a

    if policy == "pooled":
        pool = {r: sum(stocks[sid][r] for sid in ids) + salvage.get(r, 0) for r in RESOURCES}
        fill(ids, pool["medical"], "medical", 0.0)          # critical people only need medical
        for r in ("food", "energy"):
            fill(ids, pool[r], r, FAIR_FLOOR)
        out["pool"] = {r: round(v, 1) for r, v in pool.items()}
    else:
        for sid in ids:
            for r in RESOURCES:
                fill([sid], stocks[sid][r], r, 0.0)
        out["pool"] = {r: round(sum(stocks[sid][r] for sid in ids), 1) for r in RESOURCES}

    tot_d = {r: 0.0 for r in RESOURCES}
    tot_a = {r: 0.0 for r in RESOURCES}
    for sid in ids:
        d = demand_of(shelter_groups[sid])
        row = {
            "name": (names or {}).get(sid, sid),
            "people": headcount(shelter_groups[sid]),
            "critical": critical_count(shelter_groups[sid]),
            "stock": {r: stocks[sid][r] for r in RESOURCES},
            "demand": d,
            "allocated": {r: round(alloc[sid][r], 1) for r in RESOURCES},
            "coverage": {r: (round(100 * alloc[sid][r] / d[r], 1) if d[r] else 100.0) for r in RESOURCES},
        }
        out["shelters"][sid] = row
        for r in RESOURCES:
            tot_d[r] += d[r]
            tot_a[r] += alloc[sid][r]
    out["totals"] = {
        "demand": tot_d,
        "allocated": {r: round(v, 1) for r, v in tot_a.items()},
        "coverage": {r: (round(100 * tot_a[r] / tot_d[r], 1) if tot_d[r] else 100.0) for r in RESOURCES},
    }
    out["reserve"] = {r: round(max(0.0, out["pool"][r] - tot_a[r]), 1) for r in RESOURCES}
    out["critical_medical"] = {"demand": tot_d["medical"], "allocated": round(tot_a["medical"], 1)}
    return out


# ------------------------------------------------------------------ metrics
def evaluate(scenario: dict) -> dict:
    """Score one plan. Every scenario covers the same people, so the numbers compare.

    scenario: {"shelters": {id: {"capacity", "active", "groups"}}, "unsheltered": [groups],
               "in_danger": [groups], "routes": [(cells, people)], "allocation": allocate(...)}
    """
    shelters = scenario["shelters"]
    active = {sid: s for sid, s in shelters.items() if s["active"]}
    dead = [g for s in shelters.values() if not s["active"] for g in s["groups"]]
    in_danger = list(scenario.get("in_danger", [])) + dead
    unsheltered = list(scenario.get("unsheltered", []))
    everyone = [g for s in shelters.values() for g in s["groups"]] + list(scenario.get("in_danger", [])) + unsheltered

    capacity = sum(s["capacity"] for s in active.values())
    occupants = {sid: headcount(s["groups"]) for sid, s in active.items()}
    safe = sum(min(occupants[sid], s["capacity"]) for sid, s in active.items())
    overflow = sum(max(0, occupants[sid] - s["capacity"]) for sid, s in active.items())

    routes = scenario.get("routes", [])
    moved = sum(c for _, c in routes)
    alloc = scenario["allocation"]
    need_all = demand_of(everyone)
    crit_need = need_all["medical"]
    unmet_res = sum(max(0.0, need_all[r] - alloc["totals"]["allocated"][r]) for r in RESOURCES)
    total = headcount(everyone)
    return {
        "people_total": total,
        "safely_sheltered": safe,
        "people_in_danger": headcount(in_danger),
        "overcrowding_pct": round(100 * overflow / capacity, 1) if capacity else 0.0,
        "avg_route_len": round(sum(l * c for l, c in routes) / moved, 1) if moved else 0.0,
        "critical_medical_coverage_pct": round(100 * alloc["critical_medical"]["allocated"] / crit_need, 1) if crit_need else 100.0,
        "unmet_people": total - safe,
        "unmet_resources": round(unmet_res, 1),
    }


# Direction of "better" for each metric (used to colour best/worst).
METRIC_BETTER = {
    "safely_sheltered": "high",
    "people_in_danger": "low",
    "overcrowding_pct": "low",
    "avg_route_len": "low",
    "critical_medical_coverage_pct": "high",
    "unmet_people": "low",
    "unmet_resources": "low",
}
