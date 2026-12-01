"""Build a stock tracking-error abort guard for a joint trajectory."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from robot_msgs.control.primitives import FailWhen


# WHY start with the stock JTC path tolerance and one nominal 100 Hz tick:
# the caller can tighten both against its measured clean-follow error and clock.
# Source: JtcConfig in robot_diagnostics/stock/jtc.py.
_DEFAULT_PATH_TOLERANCE_RAD = 0.05
_DEFAULT_DWELL_S = 0.010


def tracking_fault(
    rd: Any,
    config: Any,
    joints: Sequence[str] | str,
    parameters: Mapping[str, float] | None = None,
) -> FailWhen:
    """Abort on sustained tracking error in any watched joint.

    Use ``path_tolerance_rad`` and ``tracking_dwell_s`` to configure a tape.
    The controller times each joint separately and names the joint on abort.
    """
    from robot_msgs.control.primitives import FailWhen, TrackingError

    settings = parameters or {}
    predicate = TrackingError(
        joints if isinstance(joints, str) else tuple(joints),
        max=settings.get("path_tolerance_rad", _DEFAULT_PATH_TOLERANCE_RAD),
        dwell=settings.get("tracking_dwell_s", _DEFAULT_DWELL_S),
    )
    return FailWhen(predicate, "tracking path tolerance exceeded")


__all__ = ["tracking_fault"]
