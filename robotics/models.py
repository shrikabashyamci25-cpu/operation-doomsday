"""Data models for the rescue-drone simulation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional

from config import DRONE_STATUSES, RISK_LEVELS
from relocation import needs_for


@dataclass
class Zone:
    x: int
    y: int
    risk: str = "safe"  # "safe" | "unstable" | "collapsing"
    population: int = 0
    injured: int = 0

    def __post_init__(self) -> None:
        if self.risk not in RISK_LEVELS:
            raise ValueError(f"invalid risk {self.risk!r}; expected one of {RISK_LEVELS}")

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Survivor:
    id: int
    x: int
    y: int
    priority: float = 1.0
    rescued: bool = False      # picked up by a drone (may still be in the air)
    delivered: bool = False    # safe in the sanctuary
    assigned_drone: Optional[int] = None
    shelter: Optional[str] = None  # id of the shelter they were delivered to (None = outside / unsheltered)

    @property
    def needs(self) -> dict:
        """Supplies this person needs: food 1, energy 1, medical 2 if critical."""
        return needs_for(self.priority)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["needs"] = self.needs
        return d


@dataclass
class Drone:
    id: int
    name: str
    x: int
    y: int
    status: str = "idle"  # "idle" | "en_route" | "returning" | "destroyed"
    path: list[tuple[int, int]] = field(default_factory=list)
    carrying: int = 0
    target_survivor: Optional[int] = None

    def __post_init__(self) -> None:
        if self.status not in DRONE_STATUSES:
            raise ValueError(f"invalid status {self.status!r}; expected one of {DRONE_STATUSES}")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["path"] = [list(p) for p in self.path]  # JSON-friendly
        return d
