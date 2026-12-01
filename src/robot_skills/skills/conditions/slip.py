"""Build a joint-position guard for a claw that is holding an item."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from robot_msgs.control.primitives import FailWhen


# WHY this default: the lift donor's total-close guard trips at 0.6 mm
# (first_grasp.py, c9014aeb5). Near closure the stock claw twin's nominal
# 60 mm jaw reach gives a 0.01 rad small-angle equivalent.
_DEFAULT_SLIP_THRESHOLD_RAD = 0.0006 / 0.06


def slip_watch(rd, config, joint: str = "claw", parameters: Mapping[str, float] | None = None) -> FailWhen:
    """Watch either direction of motion from a Condition's first finite joint sample.

    Start the Condition after the claw has seated on the item. Supply the
    calibrated ``slip_threshold_rad`` for other jaw geometry or grip openings.
    """
    from robot_msgs.control.primitives import Drift, FailWhen

    threshold = _DEFAULT_SLIP_THRESHOLD_RAD
    if parameters is not None:
        threshold = parameters.get("slip_threshold_rad", threshold)
    return FailWhen(Drift(joint, threshold), f"{joint}: claw slip")
