"""Where to touch a conveyor: a grid over the pick area plus both rails' tops and inner side faces, as touch-off Touches.

    plan = plan_conveyor_touches(nominal, reach=arm_reach, layout=TouchLayout(belt_grid=(4, 4), rail_stations=3))
    plan.touches          # the admitted Touches (belt first, then each rail's tops and side faces)
    plan.refused          # (name, surface, start_xyz_m, why) for every candidate the arm cannot touch
    spec = plan.spec(stop_residual_nm=..., safety=..., ...)   # a TouchOffSpec over the admitted touches

WHY many spots and the rails (Zach 2026-12-02, on the real homing that touched the belt 3 times: "You should have touched
more spots on the conveyor belt and you should have also touched the edges railings"): three points fit an exact plane that
nothing checks, and the rails are what the planner's footprint and the depth fit's yaw hang on. A grid gives the belt's
shape (crown across, sag along) and a residual; the rail tops give their height, the inner faces where the belt's edges and
its travel direction are (two stations on one rail already fix the yaw; sim2real fit/conveyor_model frees it then).

The conveyor's frame (belt coordinates as sim2real fit/conveyor_model: u along travel, v across positive to the LEFT of
travel, w up) comes from `nominal`, duck-typed so this skill imports only vocabulary:
- a drawing (sim2real ConveyorNominal or anything with `ref_xyz_m`, `travel_yaw_rad`, `rail_inner_m`,
  `rail_top_above_belt_m`, `rail_top_width_m`, `belt_length_m`): a level belt at the reference;
- a fitted model (anything with `origin()`, `rotation()`, `left_face_v_m`, `right_face_v_m`, `left_top_w_m`, `right_top_w_m`
  and `nominal`): today's belt where it was last measured, tilted as measured.

`reach(touch, travel_m)` is the arm's: it answers the Touch to fly (the same, or re-aimed into the directions the arm can
follow) or a string saying why the arm cannot (out of reach, off the drives' plane, past a joint limit). It is passed in,
never imported: the planner knows no arm.

Pure: numbers in, Touches out; nothing moves, nothing is read from disk.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .touch_off import Touch, TouchOffSpec

BELT, SURFACES = "belt", ("belt", "rail_left_top", "rail_left_side", "rail_right_top", "rail_right_side")


@dataclass(frozen=True)
class TouchLayout:
    """The plan's settings (metres). `pick_area_u_m`: the grid's span along travel, centred on the reference (None: 60 % of
    the belt's length); `pick_area_v_m`: its span across (v, positive left; None: face to face less `edge_margin_m`, the
    margin the grid keeps inside each rail face); `rail_stations`: touches per rail
    along travel, each a top AND a side touch; `rail_u_m`: their span along travel (None: the pick area's); `start_above_m`:
    a belt or rail-top touch starts this far above the surface it expects; `side_standoff_m`: a side touch starts this far
    inside the face it expects, at `side_height_m` over the belt (None: half the rail top's height); `travel_past_m`: the
    descent may go this far past the expected surface before it is a miss; `rails`: which rails to touch.
    Which part of the claw meets a rail's face is the arm's business: its `reach` holds the claw turned so that part leads
    (the bam_fb_v2 twin's jaws lean ~11 deg, so moving straight across, the rail's TOP EDGE met a jaw's slanted face 13 mm
    above its lowest corner and read the face 2.6 mm early; the cell's reach turns the claw 90 deg for a side touch)."""

    belt_grid: tuple[int, int] = (4, 4)
    pick_area_u_m: tuple[float, float] | None = None
    pick_area_v_m: tuple[float, float] | None = None
    edge_margin_m: float = 0.040
    rail_stations: int = 3
    rail_u_m: tuple[float, float] | None = None
    start_above_m: float = 0.020
    side_standoff_m: float = 0.012
    side_height_m: float | None = None
    travel_past_m: float = 0.008
    rails: tuple[str, ...] = ("left", "right")
    # WHY off by default (homing-fixes round 3, 2026-12-10): FeelConveyor's re-plan - retrying a touch that pressed unread, and
    # screening a read in under half its standoff - presses the surface again (up to retry_rounds more per touch) and re-presses
    # near what may be a genuine early contact (an unmodelled object, a belt higher than drawn). Only a cell that opts in gets it
    # (the sim cells); the real cell keeps main's single flight.
    replan_unread: bool = False
    retry_step_m: float = 0.03          # a touch that pressed without reading is retried nearby (retry_candidates; 0: never) ...
    retry_rounds: int = 3               # ... in up to this many more flights

    def __post_init__(self) -> None:
        if min(self.belt_grid) < 1 or self.rail_stations < 0:
            raise ValueError("a layout needs a grid of at least 1 x 1 and zero or more rail stations")
        if not (self.start_above_m > 0 and self.side_standoff_m > 0 and self.travel_past_m > 0):
            raise ValueError("starts and the travel past the surface must be positive")


@dataclass(frozen=True)
class ConveyorTouchPlan:
    touches: tuple[Touch, ...]
    refused: tuple[tuple[str, str, tuple[float, float, float], str], ...]
    travel_m: float
    layout: TouchLayout
    expected: dict = field(default_factory=dict)   # touch name -> the travel (m) at which the plan expects the surface

    def by_surface(self) -> dict[str, int]:
        out = dict.fromkeys(SURFACES, 0)
        for touch in self.touches:
            out[touch.surface] = out.get(touch.surface, 0) + 1
        return out

    def spec(self, **settings: Any) -> TouchOffSpec:
        """A TouchOffSpec over the admitted touches; `settings` are the arm's (trip lines, safety, speeds). Its travel guard
        is the plan's unless the settings give one."""
        if not self.touches:
            raise ValueError("no touch is reachable: nothing to fly")
        settings.setdefault("max_travel_m", self.travel_m)
        settings.setdefault("name", "conveyor touch-off")
        return TouchOffSpec(touches=self.touches, **settings)


class _Frame:
    """The belt frame: origin + rotation (columns u, v, w) and each rail's face and top, from a drawing or a fitted model."""

    def __init__(self, nominal: Any) -> None:
        model = nominal if hasattr(nominal, "rotation") and hasattr(nominal, "left_face_v_m") else None
        drawing = model.nominal if model is not None else nominal
        self.length = float(getattr(drawing, "belt_length_m", 1.0))
        self.top_width = float(drawing.rail_top_width_m)
        if model is not None:
            self.origin = [float(v) for v in model.origin()]
            R = model.rotation()
            self.R = [[float(R[i][j]) for j in range(3)] for i in range(3)]
            self.face = {"left": float(model.left_face_v_m), "right": float(model.right_face_v_m)}
            self.top = {"left": float(model.left_top_w_m), "right": float(model.right_top_w_m)}
        else:
            self.origin = [float(v) for v in drawing.ref_xyz_m]
            c, s = math.cos(drawing.travel_yaw_rad), math.sin(drawing.travel_yaw_rad)
            self.R = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
            inner = float(drawing.rail_inner_m)
            self.face = {"left": inner, "right": -inner}
            height = float(drawing.rail_top_above_belt_m)
            self.top = {"left": height, "right": height}

    def uvw(self, xyz) -> tuple[float, float, float]:
        d = [float(xyz[i]) - self.origin[i] for i in range(3)]
        return tuple(sum(self.R[i][k] * d[i] for i in range(3)) for k in range(3))

    def xyz(self, u: float, v: float, w: float) -> tuple[float, float, float]:
        return tuple(round(self.origin[i] + self.R[i][0] * u + self.R[i][1] * v + self.R[i][2] * w, 6) for i in range(3))

    def axis(self, k: int, sign: float = 1.0) -> tuple[float, float, float]:
        return tuple(round(sign * self.R[i][k], 9) for i in range(3))


def _span(lo: float, hi: float, n: int) -> list[float]:
    return [0.5 * (lo + hi)] if n == 1 else [lo + (hi - lo) * k / (n - 1) for k in range(n)]


def candidate_touches(nominal: Any, layout: TouchLayout = TouchLayout()) -> list[tuple[Touch, float]]:
    """Every touch the layout asks for, before the arm is asked: (Touch, the travel at which its surface is expected)."""
    f = _Frame(nominal)
    lay = layout
    half = 0.3 * f.length
    u_lo, u_hi = lay.pick_area_u_m or (-half, half)
    nu, nv = lay.belt_grid
    v_lo, v_hi = lay.pick_area_v_m or (f.face["right"] + lay.edge_margin_m, f.face["left"] - lay.edge_margin_m)
    down = (0.0, 0.0, -1.0)   # WHY base down, not the belt's normal: the controller's belt touch must move against its up
    #                           axis within 1 deg (touch_off), and the arm's reach may re-aim it into what its drives follow
    out: list[tuple[Touch, float]] = []
    k = 0
    for u in _span(u_lo, u_hi, nu):
        for v in _span(v_lo, v_hi, nv):
            out.append((Touch(f"b{k:02d}", f.xyz(u, v, lay.start_above_m), down, BELT), lay.start_above_m))
            k += 1
    r_lo, r_hi = lay.rail_u_m or (u_lo, u_hi)
    for side in lay.rails:
        sign = 1.0 if side == "left" else -1.0          # v is positive to the left
        face, top = f.face[side], f.top[side]
        side_w = lay.side_height_m if lay.side_height_m is not None else 0.5 * top
        for i, u in enumerate(_span(r_lo, r_hi, lay.rail_stations)):
            out.append((Touch(f"{side[0]}t{i}", f.xyz(u, face + sign * f.top_width / 2, top + lay.start_above_m), down,
                              f"rail_{side}_top"), lay.start_above_m))
        for i, u in enumerate(_span(r_lo, r_hi, lay.rail_stations)):
            # toward the face across the belt (+v for the left rail): the controller's sideways guarded move
            out.append((Touch(f"{side[0]}s{i}", f.xyz(u, face - sign * lay.side_standoff_m, side_w), f.axis(1, sign),
                              f"rail_{side}_side"), lay.side_standoff_m))
    return out


def plan_conveyor_touches(nominal: Any, reach: Callable[[Touch, float], Touch | str] | None = None,
                          layout: TouchLayout = TouchLayout()) -> ConveyorTouchPlan:
    """The layout's touches the arm can make, in order (belt grid, then each rail's tops, then its side faces)."""
    travel = max(layout.start_above_m, layout.side_standoff_m) + layout.travel_past_m
    admitted, refused, expected = [], [], {}
    for touch, at in candidate_touches(nominal, layout):
        verdict = touch if reach is None else reach(touch, travel)
        if isinstance(verdict, Touch):
            admitted.append(verdict)
            expected[verdict.name] = at
        else:
            refused.append((touch.name, touch.surface, touch.start_xyz_m, str(verdict)))
    return ConveyorTouchPlan(tuple(admitted), tuple(refused), travel, layout, expected)


def retry_candidates(nominal: Any, touch: Touch, layout: TouchLayout = TouchLayout()) -> list[Touch]:
    """Nearby touches on `touch`'s surface, in the order to try, named `<name>r<k>`: `retry_step_m` toward the reference along
    travel; a belt touch then across toward the belt's centre, then both; a side touch then `retry_step_m` / 5 higher on the
    face, then both; then two and three steps along travel. Built from the layout's own candidate (the arm's reach may have
    moved the flown start - a side touch starts back by how far the claw leads its corner - and asking it again would move it
    twice). Empty when `retry_step_m` is 0.

    WHY a nearby point, not more force (homing-fixes round 2, 2026-12-10): with touch_off's force ceiling restored the far conveyor
    touches of the sim's seed 23 stopped on press_timeout - friction held at those starts (up to 6.7 N against a 6 N breakaway)
    left the press short. max_force_n is a spec value (Zach's); another point on the same surface is a re-plan within it."""
    f = _Frame(nominal)
    step = float(layout.retry_step_m)
    if step <= 0:
        return []
    planned = {t.name: t for t, _ in candidate_touches(nominal, layout)}
    base = planned.get(touch.name, touch)
    u, v, w = f.uvw(base.start_xyz_m)
    du = -step if u > 0 else step
    moves = [(du, 0.0, 0.0)]
    if base.surface == BELT:
        dv = -step if v > 0 else step if v < 0 else 0.0
        moves += [(0.0, dv, 0.0), (du, dv, 0.0)]
    elif base.surface.endswith("_side"):
        moves += [(0.0, 0.0, step / 5), (du, 0.0, step / 5)]
    moves += [(2 * du, 0.0, 0.0), (3 * du, 0.0, 0.0)]
    return [Touch(f"{touch.name}r{k}", f.xyz(u + a, v + b, w + c), base.approach_dir, base.surface) for k, (a, b, c) in enumerate(moves)]


def retry_touches(nominal: Any, failed: Any, reach: Callable[[Touch, float], Touch | str] | None, travel_m: float,
                  layout: TouchLayout = TouchLayout(), tried: dict[str, int] | None = None
                  ) -> tuple[list[Touch], list[tuple[str, str, tuple, str]]]:
    """For each failed touch, the next of its `retry_candidates` the arm's `reach` admits, past the `tried` count already
    used for it (updated in place: name -> candidates consumed). Returns (admitted, refused: no candidate left)."""
    tried = {} if tried is None else tried
    admitted: list[Touch] = []
    refused: list[tuple[str, str, tuple, str]] = []
    for touch in failed:
        candidates = retry_candidates(nominal, touch, layout)
        why = []
        while tried.get(touch.name, 0) < len(candidates):
            candidate = candidates[tried.get(touch.name, 0)]
            tried[touch.name] = tried.get(touch.name, 0) + 1
            verdict = candidate if reach is None else reach(candidate, travel_m)
            if isinstance(verdict, Touch):
                admitted.append(verdict)
                break
            why.append(f"{candidate.name}: {verdict}")
        else:
            if candidates:
                refused.append((touch.name, touch.surface, touch.start_xyz_m,
                                "no nearby retry left the arm can make" + (": " + "; ".join(why) if why else "")))
    return admitted, refused


def layout_table(plan: ConveyorTouchPlan) -> list[dict[str, Any]]:
    """One row per candidate for a report: name, surface, start, approach, verdict ("ok" or why refused)."""
    rows = [{"name": t.name, "surface": t.surface, "start_xyz_m": list(t.start_xyz_m), "approach_dir": list(t.approach_dir),
             "verdict": "ok"} for t in plan.touches]
    rows += [{"name": name, "surface": surface, "start_xyz_m": list(xyz), "approach_dir": None, "verdict": why}
             for name, surface, xyz, why in plan.refused]
    return sorted(rows, key=lambda r: r["name"])


__all__ = ["BELT", "SURFACES", "ConveyorTouchPlan", "TouchLayout", "candidate_touches", "layout_table", "plan_conveyor_touches",
           "retry_candidates", "retry_touches"]
