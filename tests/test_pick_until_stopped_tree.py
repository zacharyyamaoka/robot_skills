"""PickUntilStopped (tasks/trees): EnsureHomed, then the PickLoop leaf under a ReactiveSequence whose StopRequested halts it.

Dry runs on robot_bt's simulated clock (mock durations). The sim proof with the real loop on the kinematic UR5e cell is
pick_loop_agent's tests/test_bt_pick_loop.py.
"""

from pathlib import Path

import pytest

pytest.importorskip("robot_bt")

from robot_behaviour_tree.engine import Simulator  # noqa: E402
from robot_behaviour_tree.repo import Repo  # noqa: E402

TREES = Path(__file__).resolve().parents[1] / "src" / "robot_skills"


def test_dry_run_homes_then_runs_the_loop_to_success():
    sim = Simulator(Repo.load(TREES), "PickUntilStopped", {"homed": True})
    assert sim.run() == "SUCCESS"
    assert sim.blackboard["pick_loop"] == "mock" and sim.clock_s == 60.0


def test_dry_run_homes_first_when_not_homed():
    sim = Simulator(Repo.load(TREES), "PickUntilStopped", {})
    assert sim.run() == "SUCCESS" and sim.blackboard["homed"] is True and sim.clock_s == 75.0


def test_a_requested_stop_fails_before_anything_moves():
    sim = Simulator(Repo.load(TREES), "PickUntilStopped", {"homed": True, "stop_requested": True})
    assert sim.run() == "FAILURE" and "pick_loop" not in sim.blackboard


class Robot:
    """A driver whose pick loop never ends on its own; the stop arrives after a few tree ticks."""

    def __init__(self, stop_after):
        self.t, self.stop_after, self.halts = 0.0, stop_after, 0

    def clock_s(self):
        return self.t

    def wait_s(self, seconds):
        self.t += seconds

    def home(self):
        return True

    def stop_requested(self):
        return self.t >= self.stop_after - 1e-9

    def pick_loop(self):
        robot = self

        class Skill:
            why = ""

            def tick(self):
                return "RUNNING"

            def halt(self):
                robot.halts += 1
                self.why = "cancelled: halted by the tree"

        return Skill()


def test_a_stop_mid_loop_halts_the_pick_loop_leaf():
    robot = Robot(stop_after=0.05)
    sim = Simulator(Repo.load(TREES), "PickUntilStopped", {"homed": True}, robot=robot)
    assert sim.run() == "FAILURE"
    assert robot.halts == 1 and sim.blackboard["pick_loop"].startswith("cancelled")
