"""Grade a hand-eye fit and decide whether it may be installed (CheckHandEye), and the two freshness rules of the
HandEyeCalibration subtree (IsHandEyeFresh, IsBeltFeltFresh).

    report = check_hand_eye(fit, plan, touches, belt_points_camera, gates=HandEyeGates(), now_s=now)
    report.passed, report.reasons      # every gate, in plain words
    report.stops                       # per stop: where, facing angle, the fit's and the left-out residual, px and mm
    report.belt                        # per touch: felt minus seen, mm; the plane deviation map

Two checks, because each sees what the other cannot (hand-eye box, analysis/residual-map-2026-12-02.md):
(a) the reprojection map: each stop's residual with that stop left out of the fit, in mm ACROSS the camera's line of
    sight at the marker; it is blind ALONG the line of sight (height);
(b) the belt: the belt the arm FEELS (touch-off points, through the arm's model) against the belt the camera SEES (its
    depth look, through the candidate camera), point by point; this is the error a camera-guided pick meets, height
    included, and it never enters the fit. The comparison is `felt_vs_seen.compare_felt_seen` (its own module).
A candidate is installed only when every gate passes (PromoteHandEye); the report is written either way.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

SCHEMA = "hand-eye-report/1"
DAY_S = 24 * 60 * 60


@dataclass(frozen=True)
class HandEyeGates:
    """What a candidate camera must meet to be installed."""

    min_stops_seen: int = 12            # stops where the camera saw the marker and the fit used it
    max_left_out_p95_mm: float = 1.0    # 95th percentile over the stops, each left out of the fit, across the line of sight
    min_touches: int = 3                # belt touches, not in a line
    belt_tolerance_mm: float = 1.0      # every touch: |felt - seen| within this

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class HandEyeReport:
    """The whole answer of one HandEyeCalibration run, as plain data (JSON via to_dict)."""

    stamp: float
    camera_pose: Mapping[str, Any]         # the candidate (PoseStamped dict); installed only when `passed`
    passed: bool
    reasons: tuple[str, ...]
    gates: Mapping[str, Mapping[str, Any]]
    stops: tuple[Mapping[str, Any], ...]
    unreached: tuple[Mapping[str, Any], ...] = ()
    coverage: Mapping[str, Any] = field(default_factory=dict)
    belt: Mapping[str, Any] | None = None
    fit: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return _plain({"schema": SCHEMA, **{name: getattr(self, name) for name in self.__dataclass_fields__}})


def _plain(value):
    """JSON data: numpy numbers and arrays to Python, tuples to lists, NaN kept as None."""
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, (np.floating, float)):
        return None if not math.isfinite(float(value)) else float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if hasattr(value, "to_dict") and not isinstance(value, type):
        return _plain(value.to_dict())
    return value


def _points(touches: Any) -> list[Mapping[str, Any]]:
    if touches is None:
        return []
    if isinstance(touches, Mapping):
        touches = touches.get("points", ())
    return [dict(point) for point in touches]


def _spread(points: Sequence[Mapping[str, Any]], min_m: float = 0.005) -> bool:
    """True when the points are not all in a line (their second spread across the belt exceeds `min_m`)."""
    if len(points) < 3:
        return False
    xyz = np.array([p["xyz_base_m"] for p in points], float)
    singular = np.linalg.svd(xyz - xyz.mean(axis=0), compute_uv=False)
    return bool(singular[1] / math.sqrt(len(points)) > min_m)


def _stamp_of(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, Mapping):
        header = value.get("header") or {}
        stamp = header.get("stamp") if isinstance(header, Mapping) else None
        return None if stamp is None else float(stamp)
    header = getattr(value, "header", None)
    return None if header is None else float(header.stamp)


def hand_eye_is_fresh(camera_pose: Any, check: Mapping[str, Any] | None, *, now_s: float,
                      max_age_s: float = DAY_S) -> bool:
    """IsHandEyeFresh: the installed camera pose is younger than `max_age_s` and the last check of THAT pose passed."""
    stamp = _stamp_of(camera_pose)
    if stamp is None or check is None or not check.get("passed"):
        return False
    if check.get("camera_pose_stamp") is None or float(check["camera_pose_stamp"]) != stamp:
        return False
    return 0.0 <= now_s - stamp <= max_age_s


def belt_felt_is_fresh(touches: Any, *, homed_at_s: float | None, now_s: float, max_age_s: float = DAY_S,
                       min_points: int = 3) -> bool:
    """IsBeltFeltFresh: at least `min_points` touches, not in a line, younger than `max_age_s` and made since the
    current homing (a touch is read through the joint encoders, so a new homing makes the old ones unknown)."""
    if homed_at_s is None:
        return False
    fresh = [p for p in _points(touches)
             if p.get("stamp") is not None and 0.0 <= now_s - float(p["stamp"]) <= max_age_s
             and float(p["stamp"]) >= float(homed_at_s)]
    return len(fresh) >= min_points and _spread(fresh)


def map_grid(workspace: Any, step_m: float = 0.01) -> np.ndarray:
    """The xy points of the belt deviation map: the workspace box at `step_m` (bounded, unlike every seen point)."""
    (x0, x1), (y0, y1) = workspace.x_m, workspace.y_m
    xs = np.linspace(x0, x1, max(2, round((x1 - x0) / step_m) + 1))
    ys = np.linspace(y0, y1, max(2, round((y1 - y0) / step_m) + 1))
    gx, gy = np.meshgrid(xs, ys)
    return np.column_stack([gx.ravel(), gy.ravel()])


def check_hand_eye(fit: Any, plan: Any, touches: Any, belt_points_camera: Any, *, gates: HandEyeGates = HandEyeGates(),
                   now_s: float, map_step_m: float = 0.01) -> HandEyeReport:
    """Every gate on one fit (hand_eye_fit.HandEyeFit): stops seen, the left-out residual map, the belt touches and the
    belt felt minus seen through the candidate camera. `plan`: the HandEyeStopPlan the stops came from (or None),
    `touches`: felt points [{name, xyz_base_m, stamp}] (or {"points": [...]}), `belt_points_camera`: the belt look's
    points in the camera frame ((M, 3), or None when there was no look). The belt's deviation map is read on the plan's
    workspace box every `map_step_m` (every seen point when there is no plan)."""
    plan_rows = {}
    if plan is not None:
        for stop in plan.stops:
            plan_rows[stop.name] = {"kind": stop.kind, "target_m": list(stop.target_m), "marker_m": list(stop.marker_m),
                                    "facing_deg": stop.facing_deg, "height_mm": stop.height_mm,
                                    "joints": dict(zip(stop.pose.joint_names, map(float, stop.pose.positions)))}
    stops = tuple({**{"kind": None, "target_m": None, "marker_m": None, "facing_deg": None, "height_mm": None},
                   **plan_rows.get(row["name"], {}), **row} for row in fit.rows)
    left_out = [row["left_out_mm"] for row in fit.rows if row.get("left_out_mm") is not None]
    p95 = float(np.percentile(left_out, 95)) if left_out else math.nan
    results: dict[str, dict] = {}
    reasons: list[str] = []

    def gate(name, value, limit, passed, words):
        results[name] = {"value": value, "limit": limit, "passed": bool(passed)}
        if not passed:
            reasons.append(words)

    seen = sum(1 for row in fit.rows if row.get("seen"))     # seen, not installed: a dropped stop was still seen
    gate("stops_seen", seen, gates.min_stops_seen, seen >= gates.min_stops_seen,
         f"the camera saw the marker at {seen} stops (need {gates.min_stops_seen})")
    gate("left_out_p95_mm", p95, gates.max_left_out_p95_mm,
         fit.converged and math.isfinite(p95) and p95 <= gates.max_left_out_p95_mm,
         "the fit did not converge" if not fit.converged else
         f"left out one stop at a time, 95 % of the stops are within {p95:.2f} mm (limit {gates.max_left_out_p95_mm:g} mm)")

    points = _points(touches)
    gate("belt_touches", len(points), gates.min_touches, len(points) >= gates.min_touches and _spread(points),
         f"belt: {len(points)} touches" + ("" if _spread(points) else ", in a line") + f" (need {gates.min_touches}, spread)")

    belt = None
    worst = math.nan
    belt_ok = False
    belt_words = "belt: no belt look from the camera"
    if belt_points_camera is not None and len(points):
        try:
            from robot_skills.skills.calibrate.felt_vs_seen import FeltPoint, SeenSurface, compare_felt_seen
        except ImportError as error:
            belt_words = f"belt: the felt-vs-seen comparison is not installed ({error})"
        else:
            camera = np.asarray(fit.camera, float)
            local = np.asarray(belt_points_camera, float)
            seen_base = local @ camera[:3, :3].T + camera[:3, 3]
            felt = [FeltPoint(name=str(p["name"]), xyz_base_m=tuple(float(v) for v in p["xyz_base_m"]),
                              stamp=float(p["stamp"])) for p in points]
            seen = SeenSurface(points_base_m=seen_base, plane=None, camera_pose_stamp=float(fit.stamp),
                               source="belt look through the candidate camera")
            grid = None if plan is None else map_grid(plan.workspace, map_step_m)
            belt = dict(compare_felt_seen(felt, seen, tolerance_mm=gates.belt_tolerance_mm, grid_xy_m=grid))
            rows = list(belt.get("points", ()))
            values = [abs(float(row["felt_minus_seen_mm"])) for row in rows
                      if row.get("felt_minus_seen_mm") is not None and math.isfinite(float(row["felt_minus_seen_mm"]))]
            worst = max(values) if values else math.nan
            belt_ok = len(rows) >= gates.min_touches and len(values) == len(rows) and all(row.get("within") for row in rows)
            out = [row for row in rows if not row.get("within")]
            belt_words = ("belt: felt minus seen " + ", ".join(
                f"{row.get('name', '?')} {float(row['felt_minus_seen_mm']):+.1f} mm" for row in out[:4])
                + f" (limit {gates.belt_tolerance_mm:g} mm)") if out else f"belt: only {len(values)} touches compared"
    gate("belt_felt_minus_seen_mm", worst, gates.belt_tolerance_mm, belt_ok, belt_words)

    fit_dict = fit.to_dict()
    for heavy in ("rows",):
        fit_dict.pop(heavy, None)
    return HandEyeReport(stamp=float(now_s), camera_pose=fit.camera_pose().to_dict(), passed=not reasons,
                         reasons=tuple(reasons), gates=results, stops=stops,
                         unreached=tuple(u.to_dict() for u in plan.unreached) if plan is not None else (),
                         coverage=plan.coverage() if plan is not None else {}, belt=_plain(belt), fit=fit_dict)


__all__ = ["HandEyeGates", "HandEyeReport", "belt_felt_is_fresh", "check_hand_eye", "hand_eye_is_fresh", "map_grid"]
