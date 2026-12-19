"""A* pathfinding over the rescue-drone World grid."""

from __future__ import annotations

import heapq
import itertools
from typing import Optional

from config import SANCTUARY
from world import World

Cell = tuple[int, int]

# Cost to ENTER a cell of the given risk. None = impassable.
RISK_COST: dict[str, Optional[int]] = {"safe": 1, "unstable": 5, "collapsing": None}
# Ignores risk except hard blocks: shortest path in steps.
NAIVE_COST: dict[str, Optional[int]] = {"safe": 1, "unstable": 1, "collapsing": None}

# Used only by path_risk_score so a blocked path still yields a finite, JSON-safe number.
COLLAPSING_SCORE = 100

DIRECTIONS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def _manhattan(a: Cell, b: Cell) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def cell_cost(
    world: World, cell: Cell, goal: Optional[Cell] = None, costs: Optional[dict] = None
) -> Optional[int]:
    """Cost to step into `cell`, or None if impassable. The goal is always enterable."""
    costs = costs or RISK_COST
    cost = costs[world.zone(*cell).risk]
    if cost is None and cell == goal:
        return costs["unstable"]
    return cost


def astar(world: World, start: Cell, goal: Cell, costs: Optional[dict] = None) -> list[Cell]:
    """Shortest risk-weighted path from start to goal, excluding start.

    `costs` maps risk -> step cost (None = blocked); defaults to RISK_COST.
    Returns [] if the goal is unreachable or start == goal.
    """
    start, goal = tuple(start), tuple(goal)
    if start == goal or not world.in_bounds(*goal):
        return []

    counter = itertools.count()  # tie-breaker so heapq never compares cells
    open_heap: list[tuple[int, int, Cell]] = [(_manhattan(start, goal), next(counter), start)]
    came_from: dict[Cell, Cell] = {}
    g_score: dict[Cell, int] = {start: 0}
    closed: set[Cell] = set()

    while open_heap:
        _, _, current = heapq.heappop(open_heap)
        if current == goal:
            path = [current]
            while path[-1] in came_from and came_from[path[-1]] != start:
                path.append(came_from[path[-1]])
            path.reverse()
            return path
        if current in closed:
            continue
        closed.add(current)

        cx, cy = current
        for dx, dy in DIRECTIONS:
            nxt = (cx + dx, cy + dy)
            if not world.in_bounds(*nxt) or nxt in closed:
                continue
            step = cell_cost(world, nxt, goal, costs)
            if step is None:
                continue
            tentative = g_score[current] + step
            if tentative < g_score.get(nxt, float("inf")):
                g_score[nxt] = tentative
                came_from[nxt] = current
                heapq.heappush(open_heap, (tentative + _manhattan(nxt, goal), next(counter), nxt))

    return []


def path_is_blocked(world: World, path: list[Cell]) -> bool:
    """True if any cell on the path is now collapsing."""
    return any(world.zone(x, y).risk == "collapsing" for x, y in path)


def path_risk_score(world: World, path: list[Cell]) -> int:
    """Sum of cell costs along the path (collapsing cells count as COLLAPSING_SCORE)."""
    total = 0
    for x, y in path:
        cost = RISK_COST[world.zone(x, y).risk]
        total += COLLAPSING_SCORE if cost is None else cost
    return total


def render_ascii(world: World, path: Optional[list[Cell]] = None) -> str:
    """'.' safe, '~' unstable, '#' collapsing, 'S' survivor, 'W' sanctuary, '*' path."""
    risk_char = {"safe": ".", "unstable": "~", "collapsing": "#"}
    on_path = set(path or [])
    survivors = {(s.x, s.y) for s in world.survivors if not s.rescued}
    lines = []
    for y in range(world.height):
        row = []
        for x in range(world.width):
            c = (x, y)
            if c == SANCTUARY:
                ch = "W"
            elif c in survivors:
                ch = "S"
            elif c in on_path:
                ch = "*"
            else:
                ch = risk_char[world.zone(x, y).risk]
            row.append(ch)
        lines.append(" ".join(row))
    return "\n".join(lines)


if __name__ == "__main__":
    import sys

    try:  # Windows consoles may default to cp1252, which can't print the warning sign
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

    world = World.random(seed=42)
    target = world.survivors[0]
    goal = (target.x, target.y)

    path = astar(world, SANCTUARY, goal)
    print(f"Route: Wakanda {SANCTUARY} -> survivor #{target.id} {goal}")
    print(f"Length: {len(path)}  Risk score: {path_risk_score(world, path)}")
    print(render_ascii(world, path))

    # Simulate an incursion: collapse 3 cells spread along the path (never the goal).
    interior = path[:-1]
    picks = [interior[len(interior) * k // 4] for k in (1, 2, 3)] if len(interior) >= 3 else interior
    for x, y in picks:
        world.zone(x, y).risk = "collapsing"
    world.log("incursion", cells=[list(c) for c in picks])

    print()
    print(f"Collapsed cells: {picks}")
    print(f"path_is_blocked: {path_is_blocked(world, path)}")
    if path_is_blocked(world, path):
        print("⚠ INCURSION DETECTED — REPLANNING ROUTE")
        new_path = astar(world, SANCTUARY, goal)
        if new_path:
            print(f"Length: {len(new_path)}  Risk score: {path_risk_score(world, new_path)}")
        else:
            print("No safe route — survivor unreachable.")
        print(render_ascii(world, new_path))
