"""Find both claw stops and measure pads in an established joint frame."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .home_hardstops import HomeHardstops

if TYPE_CHECKING:
    from robot_models.results import ClawCalibration
    from robot_msgs.control import JointCommandSequence
    from robot_msgs.control.run import SequenceRun
    from robot_msgs.robot import RobotConfig


_SPAN_TOLERANCE_RAD = math.radians(0.5)
_BARE_STOP_TOLERANCE_RAD = 0.005  # first_grasp.py's closed seek tolerance
_SEARCH_MARGIN_RAD = math.radians(120 - 90)  # claw_jog.py's search beyond nominal travel
_CONTACT_EFFORT_FRACTION = 0.8  # claw_jog.py's contact torque fraction
_SEEK_GRACE_S = 5.0  # claw_jog.py's timeout beyond travel / speed


def _nominal_geometry(rd: Any) -> tuple[float, float, float]:
    calibration = getattr(rd, "claw_calibration", None)
    values = (getattr(calibration, "closed_stop_rad", None), getattr(calibration, "range", None),
              getattr(rd, "jaw_reach_m", None))
    if not getattr(calibration, "ok", False) or any(value is None for value in values):
        raise ValueError("claw stop find needs a nominal bare-close angle, span and jaw reach")
    bare_closed, span, reach = map(float, values)
    if not all(map(math.isfinite, (bare_closed, span, reach))) or min(span, reach) <= 0.0:
        raise ValueError("claw nominal geometry needs finite angles, positive span and positive jaw reach")
    return bare_closed, span, reach


@dataclass(frozen=True)
class HomeClawStops(HomeHardstops):
    """Probe a joint-driven claw whose increasing angle opens the jaws."""

    seek_speed_rad_s: float = math.radians(15.0)  # claw_jog.py's default output speed
    seek_effort_nm: float = 0.2  # claw_jog.py's default output torque

    @classmethod
    def fits(cls, description: Any, config: RobotConfig, parameters: Any = None) -> bool:
        if config is None or "joints" not in config.components or len(config.joints.names) != 1:
            return False
        try:
            _nominal_geometry(description)
        except (TypeError, ValueError):
            return False
        return True

    def __call__(self, rd: Any, config: RobotConfig, parameters: Any = None) -> JointCommandSequence:
        from robot_msgs.control import JointCommandSequence
        from robot_msgs.control.helpers import find_both_hardstops

        _, span, _ = _nominal_geometry(rd)
        if len(config.joints.names) != 1:
            raise ValueError("claw stop find needs a joint table for one jaw drive")
        joint, = config.joints.names
        speed, effort = self.seek_speed_rad_s, self.seek_effort_nm
        limits_of = getattr(rd, "joint_limits", None)
        limits = [limits_of((joint,))] if callable(limits_of) else []
        configured = config.components.get("limits")
        if configured is not None and joint in configured.joint_names:
            limits.append(configured.select((joint,)))
        for bound in limits:
            if bound.max_velocity is not None:
                speed = min(speed, float(bound.max_velocity[0]))
            if bound.max_effort is not None:
                effort = min(effort, float(bound.max_effort[0]))
        if not all(math.isfinite(value) and value > 0.0 for value in (speed, effort)):
            raise ValueError("claw seek requires finite positive speed and effort caps")

        # WHY keep both contacts in the input frame: the two-stop span rejects an item,
        # and the pad fit compares the surviving close against an independent bare reference.
        travel = span + _SEARCH_MARGIN_RAD
        steps = find_both_hardstops(
            joint, -1, speed, effort, travel, timeout=travel / speed + _SEEK_GRACE_S,
            span=span, span_tolerance=_SPAN_TOLERANCE_RAD,
            contact_effort=effort * _CONTACT_EFFORT_FRACTION, name=f"{joint} claw stop find",
        )
        return JointCommandSequence(name="claw contact span", steps=steps)


def identify_claw(rd: Any, run: SequenceRun) -> ClawCalibration:
    """Recover measured contacts and per-finger pad thickness from the aperture geometry."""
    from robot_models.results import ClawCalibration

    result = run.result
    if result is None or run.status != "done" or result.status != "done":
        return ClawCalibration(detail=getattr(result, "reason", "") or f"claw probe ended {run.status}")
    if len(result.hardstops) != 1:
        return ClawCalibration(detail="claw probe needs a single two-stop report")
    report, = result.hardstops.values()
    if report.refused:
        return ClawCalibration(detail=report.refused)
    try:
        bare_closed, nominal_span, reach = _nominal_geometry(rd)
    except (TypeError, ValueError) as error:
        return ClawCalibration(detail=str(error))
    if not (math.isfinite(report.mean) and math.isfinite(report.span) and report.span > 0.0
            and abs(report.span - nominal_span) <= _SPAN_TOLERANCE_RAD + 1e-12):
        return ClawCalibration(detail=f"{report.joint}: measured two-stop span does not match nominal geometry")

    closed = report.mean - report.span / 2
    opened = report.mean + report.span / 2
    offset = closed - bare_closed
    if not -_BARE_STOP_TOLERANCE_RAD <= offset <= math.pi / 2:
        return ClawCalibration(detail=f"{report.joint}: closed contact does not match the bare-close frame")

    # The bare gap at contact is the sum of the two pads. A small undershoot
    # inside the donor's encoder tolerance is consistent with a bare claw.
    pad_mm = 500 * reach * math.sin(max(0.0, offset))
    return ClawCalibration(
        ok=True, detail="both claw contacts measured in the input frame", pad_mm=pad_mm,
        range=report.span, closed_stop_rad=closed, open_stop_rad=opened,
        evidence={"joint": report.joint, "nominal_bare_closed_stop_rad": bare_closed},
    )


__all__ = ["HomeClawStops", "identify_claw"]
