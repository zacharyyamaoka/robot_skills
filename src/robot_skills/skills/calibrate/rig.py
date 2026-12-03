"""What a calibration tree is handed as its `robot`: the cell's parts, one field each, built once per cell and world (twin or real).

    rig = CalibrationRig(robot_copy=RobotCopy(rd, config, parameters), run=play, operator=FileOperator(folder))
    tree_controller(repo, "CalibrateAll", robot=rig, blackboard={...})

- `robot_copy`: the description the plans are made from (robot_msgs RobotCopy). A leaf plans from it; it never edits it.
- `run(sequence)`: plays one robot_msgs JointCommandSequence and returns its SequenceRun (`robot_msgs.control.run_sequence(hw, s)` on a
  real arm, a twin session in sim). The only way a leaf moves anything; skills stay pure (calibrate/base.py's WHY).
- `operator`: the person at the cell (skills/operator.py), asked by AskOperator.
- `clock` / `wait`: the cell's time. A twin's clock is simulated (runs and waits move it), so a 5-minute operator timeout passes in no
  wall time; a real rig's is the wall's.

The same shape as skill_leaf's driver (`robot_copy`, `run`), so IdentifyMassesRound and every other skill leaf runs on it unchanged.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass
class CalibrationRig:
    robot_copy: Any
    run: Callable[[Any], Any] | None
    operator: Any = None
    clock: Callable[[], float] = time.monotonic
    wait: Callable[[float], None] | None = None
    period_s: float = 0.02  # the control period the plans' command tapes are written at (the twin's 50 Hz host loop)

    def clock_s(self) -> float:
        return float(self.clock())

    def wait_s(self, seconds: float) -> None:
        (self.wait or time.sleep)(float(seconds))


__all__ = ["CalibrationRig"]
