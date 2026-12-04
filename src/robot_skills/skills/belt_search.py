"""Search the belt when nothing is in view: an expanding zigzag around where the belt stands, looking as it goes.

    offsets = belt_search_offsets(step_mm=100, cap_mm=500)   # (100, -100, 200, -200, ..., 500, -500), from the start
    relative_moves(offsets)                                  # (100, -200, 300, -400, ..., 900, -1000): one per leg
    search = BeltSearch.plan(start_mm=belt.position_mm())    # the state the SearchBelt tree carries on a port
    search = search.advanced()                               # the next leg: search.target_mm, or search.over

WHY a zigzag that grows (Zach, 2026-12-04, verbatim: "if there's no items in view, it should run the conveyor belt
forward ... slowly until you maybe detect an item ... Actually, let's do it slightly different. First, go forward.
We'll kind of go backwards and forward in increasing amounts. So first go forward 100, and then go backwards 200. Go
forwards 200, backwards 400, forwards 300, backwards, like that. So you kind of, ideally you don't push anything off,
but you can kind of check both sides."). His intent is a search that covers both sides of where the belt stands
without running it far one way. Read here as OFFSETS from the start that alternate and grow by one step each turn:
+100, -100, +200, -200, ... (relative legs +100, -200, +300, -400, ...). His literal list ("forward 100, back 200,
forward 200, back 400, forward 300") repeats ground and drifts backwards; the offsets read keeps his numbers' shape
(each leg longer than the last, both sides) with no repeated pass. The cap is +/-500 mm from the start (his first
version's range, "+/-500 mm"); step and cap are settings (`step_mm`, `cap_mm`).

Sign: "forward" is the belt's normal feed, belt-net `move +N` (items toward the arm base's -y, measured 4x on
2026-11-16, memory belt-sign-and-items-in-view), which brings items from the far end into the overhead view.

WHY one continuous slow move per leg and not steps: belt-net steps of 5 mm or less move about half what was commanded
(same memory), and a slow continuous leg lets a streamed look see an item go by (`look_while_moving`).

WHY back to the start when nothing is found (default; `keep_position` leaves the belt where the last leg ended): the
last leg ends at -cap, so a search that gave up would leave every item `cap_mm` further back than it found them, and
the next search (the pick tree searches again after more empty looks) would start there and walk them on towards
the feed end - "ideally you don't push anything off". Back at the start, repeated searches never drift.

Pure: these are values and functions; the belt and the look are parts the cell wires in (`Belt`, `Look` below), and
the leaves of skills/trees/SearchBelt.xml are the only callers that touch them.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

STEP_MM = 100.0  # each turn reaches this much further out (Zach: "first go forward 100")
CAP_MM = 500.0  # never further than this from the start (his first version: "+/-500 mm")
SPEED_MM_S = 20.0  # "slowly": half the belt's 40 mm/s move speed, under its 50 mm/s cap (netbelt fake_belt.py)
ARRIVED_MM = 1.0  # a leg closer than this to its target is not moved (belt-net's BeltTimeout residual is ~1 mm)


def belt_search_offsets(step_mm: float = STEP_MM, cap_mm: float = CAP_MM) -> tuple[float, ...]:
    """The search's turnarounds as offsets from the start: +step, -step, +2 step, -2 step, ... out to +/-cap.

    A cap that is not a whole number of steps gets one last turn at exactly +/-cap, so the whole range is searched."""
    step_mm, cap_mm = float(step_mm), float(cap_mm)
    if not (step_mm > 0.0 and math.isfinite(step_mm)):
        raise ValueError(f"step_mm must be a positive number, got {step_mm}")
    if not (cap_mm >= step_mm and math.isfinite(cap_mm)):
        raise ValueError(f"cap_mm must be at least one step ({step_mm:g} mm), got {cap_mm}")
    turns = math.floor(cap_mm / step_mm + 1e-9)
    reaches = [step_mm * k for k in range(1, turns + 1)]
    if cap_mm - reaches[-1] > 1e-6:
        reaches.append(cap_mm)
    return tuple(offset for reach in reaches for offset in (reach, -reach))


def relative_moves(offsets_mm) -> tuple[float, ...]:
    """Each leg's move, from the start (offset 0) through every turnaround in order."""
    here, moves = 0.0, []
    for offset in offsets_mm:
        moves.append(float(offset) - here)
        here = float(offset)
    return tuple(moves)


@dataclass(frozen=True)
class BeltSearch:
    """The search in progress, as one value on the tree's `search` port. Every change is a new value.

    Positions are the belt's own (`Belt.position_mm()`); offsets and targets are from `start_mm`."""

    start_mm: float
    offsets_mm: tuple[float, ...]
    step_mm: float = STEP_MM
    cap_mm: float = CAP_MM
    speed_mm_s: float = SPEED_MM_S
    leg: int = 0  # legs begun so far; offsets_mm[leg - 1] is the current target
    target_mm: float | None = None  # the current leg's target, from the start
    position_mm: float | None = None  # where the belt was last read
    travelled_mm: float = 0.0  # belt travel read so far (sum of |moves|)
    furthest_mm: float = 0.0  # the largest |offset from the start| read so far
    refused: str = ""  # the belt refused or lost a move: the search is over

    @classmethod
    def plan(cls, start_mm: float, step_mm: float = STEP_MM, cap_mm: float = CAP_MM,
             speed_mm_s: float = SPEED_MM_S) -> BeltSearch:
        speed_mm_s = float(speed_mm_s)
        if not speed_mm_s > 0.0:
            raise ValueError(f"speed_mm_s must be positive, got {speed_mm_s}")
        return cls(start_mm=float(start_mm), offsets_mm=belt_search_offsets(step_mm, cap_mm), step_mm=float(step_mm),
                   cap_mm=float(cap_mm), speed_mm_s=speed_mm_s, position_mm=float(start_mm))

    @property
    def over(self) -> bool:
        """No leg left, or the belt refused one."""
        return bool(self.refused) or self.leg >= len(self.offsets_mm)

    def advanced(self) -> BeltSearch | None:
        """The next leg as the current target; None when every leg has been begun."""
        if self.over:
            return None
        return replace(self, leg=self.leg + 1, target_mm=self.offsets_mm[self.leg])

    def read(self, position_mm: float) -> BeltSearch:
        """The belt read at `position_mm`: the travel since the last read and the furthest offset are counted."""
        position_mm = float(position_mm)
        last = self.position_mm if self.position_mm is not None else self.start_mm
        return replace(self, position_mm=position_mm, travelled_mm=self.travelled_mm + abs(position_mm - last),
                       furthest_mm=max(self.furthest_mm, abs(position_mm - self.start_mm)))

    def within_cap(self, offset_mm: float) -> bool:
        return abs(float(offset_mm)) <= self.cap_mm + 1e-6

    def why_nothing(self) -> str:
        """The search's FAILURE reason."""
        if self.refused:
            return f"belt search stopped at {self.offset_text()}: {self.refused}"
        return f"belt searched +/-{self.cap_mm:g} mm, nothing in view"

    def offset_text(self) -> str:
        here = self.position_mm if self.position_mm is not None else self.start_mm
        return f"{here - self.start_mm:+.0f} mm from the start"


@dataclass(frozen=True)
class ItemsInView:
    """One look's answer: `found` is the cell's own rule (any graspable target in view and in reach)."""

    found: bool
    items: tuple[Mapping[str, Any], ...] = ()
    stamp: float = 0.0  # when the frame was taken, loop clock (IsFresh reads it)
    belt_mm: float | None = None  # the belt's position when the frame was taken, if the cell knows it
    detail: str = ""  # the look's own words (where its JSON is, why nothing counted)
    raw: Mapping[str, Any] = field(default_factory=dict)  # whatever else the look returned


class Belt(Protocol):
    """The conveyor as the search drives it: one continuous move at a time, never blocking.

    A sim belt (tasks/belt_search_cells.SimBelt) and belt-net (tasks/belt_search_cells.NetBelt) are both this."""

    def position_mm(self) -> float: ...  # the belt's own position
    def start(self, delta_mm: float, speed_mm_s: float) -> None: ...  # begin one continuous move; never blocks
    def status(self) -> str: ...  # "moving", "done", or "refused: <why>" / "uncertain: <why>"
    def stop(self) -> None: ...  # stop where it is (the leg's halt)


class Look(Protocol):
    """The stock look, bound to robot_bt's call shape: `submit()` -> a pending call with `poll()` -> Outcome(value=
    ItemsInView) or None, and `cancel()`. Where it runs (inline, a worker, a subprocess) is the cell's choice."""

    def submit(self, **inputs) -> Any: ...


__all__ = ["ARRIVED_MM", "CAP_MM", "SPEED_MM_S", "STEP_MM", "Belt", "BeltSearch", "ItemsInView", "Look",
           "belt_search_offsets", "relative_moves"]
