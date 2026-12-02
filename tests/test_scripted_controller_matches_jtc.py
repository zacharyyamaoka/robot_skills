"""The scenarios' scripted controller against the real one on the sequence Recover leans on: run, abort, a submit from
rest, run on (robot_controllers `JointTrajectoryController`, contract amendment 8).

WHY (Zach, 2026-12-02, ruling R20: "if things trip, it shouldn't just, like, stop"; TWO_LOOPS.md critique 30): after
an abort the real controller takes exactly one form of submit, from rest on the next tick (`at_s=None`), and runs it
(joint_trajectory.py `submit`: "the one form taken after an abort"). A scripted controller that stayed aborted forever
would make every recovery scenario test a controller that does not exist. So the same sequence goes through both, and
after every tick they must agree on `status` and `active_name`; their answers to each submit must agree too.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("robot_bt", reason="the scripted cell lives with the tree scenarios (robot_skills[bt])")
pytest.importorskip("robot_controllers", reason="the real controller (robot_skills[contact])")
from robot_controllers.controllers.joint_trajectory import (  # noqa: E402
    JointTrajectoryConfig,
    JointTrajectoryController,
)
from robot_msgs.sensor import JointState  # noqa: E402
from test_bt_subtree_scenarios import ScriptedController, hold_at  # noqa: E402
from test_pick_bt_functions import JOINTS, rest_to_rest  # noqa: E402

DT = 0.01
START = (0.0, 0.0)


def measured(position) -> JointState:
    return JointState(name=JOINTS, position=np.array(position, dtype=float), velocity=np.zeros(len(JOINTS)))


class Pair:
    """The real controller and the scripted one, driven alike; every tick compared."""

    def __init__(self) -> None:
        self.real = JointTrajectoryController(hold_at(START), JointTrajectoryConfig(path_tolerance_rad=0.05))
        self.fake = ScriptedController(START)
        self.log: list[tuple] = []

    def submit(self, trajectory, name: str, at_s: float | None = None):
        real = self.real.submit(trajectory, at_s=at_s, name=name, measured=measured(self.on_path()))
        fake = self.fake.submit(trajectory, at_s=at_s, name=name, measured=measured(self.on_path()))
        assert (real.accepted, real.reason) == (fake.accepted, fake.reason), name
        return real

    def on_path(self) -> np.ndarray:
        return np.asarray(self.real.predicted_state(self.real.clock_s)[0])

    def tick(self, *, off_path: bool = False) -> None:
        state = measured(self.on_path() + (0.5 if off_path else 0.0))
        self.real.tick(state, DT)
        if off_path and self.real.status == "aborted":
            self.fake.aborted = True  # the scenarios' "abort" event: the real controller's path tolerance tripped
        self.fake.tick(state, DT)
        self.log.append((self.real.status, self.real.active_name, self.fake.status, self.fake.active_name))
        assert (self.real.status, self.real.active_name) == (self.fake.status, self.fake.active_name), self.log[-3:]


def test_after_an_abort_both_take_a_submit_from_rest_and_run_it():
    pair = Pair()
    pick, _ = rest_to_rest((("approach", 0.3, (0.4, 0.1)),), start=START)
    pair.submit(pick, "pick-1")
    for _ in range(10):
        pair.tick()
    assert pair.real.status == "running" and pair.real.active_name == "pick-1"
    pair.tick(off_path=True)  # the arm is far off the path: the controller aborts and holds
    assert pair.real.status == "aborted"
    for _ in range(3):
        pair.tick()
    # a timed start has no running clock to be timed on: both refuse it, and it changes nothing
    ready, _ = rest_to_rest((("return", 0.2, START),), start=tuple(pair.on_path()))
    refused = pair.submit(ready, "ready-late", at_s=pair.real.clock_s + 0.05)
    assert (refused.accepted, refused.reason) == (False, "aborted")
    pair.tick()
    # the one form taken after an abort: from rest, on the next tick
    assert pair.submit(ready, "ready-1").accepted
    pair.tick()
    assert (pair.real.status, pair.real.active_name) == ("running", "ready-1")
    for _ in range(25):
        pair.tick()
    assert (pair.real.status, pair.real.active_name) == ("done", "ready-1")
