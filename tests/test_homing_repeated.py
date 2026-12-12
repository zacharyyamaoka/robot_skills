"""HomingRepeated in EnsureHomed: a homing that moved clears the camera calibration, so the next camera script redoes
the hand-eye; a repeated (or first, or merely drifting) homing keeps it. Never blocks (Zach 2026-12-01)."""

import importlib.util
from pathlib import Path

import pytest
from bt_fakes import FakeArm

from robot_behaviour_tree import session as pf
from robot_behaviour_tree.session import load_state, save_state, with_blackboard
from robot_skills.tasks.preflight import preflight

LEAF = Path(__file__).resolve().parents[1] / "src" / "robot_skills" / "tasks" / "leaves" / "homing_repeated.py"
spec = importlib.util.spec_from_file_location("homing_repeated", LEAF)
leaf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(leaf)


class Homing:
    def __init__(self, verdict):
        self.verdict, self.asked = verdict, 0

    def homing_repeat_verdict(self):
        self.asked += 1
        return self.verdict


@pytest.mark.parametrize("verdict,status", [("pass", "SUCCESS"), ("warn", "SUCCESS"), ("not_run", "SUCCESS"),
                                            ("fail", "FAILURE")])
def test_robot_answers(verdict, status):
    board = {}
    robot = Homing(verdict)
    assert leaf.tick(board, {"robot": robot}) == status
    assert robot.asked == 1 and board["homing_repeat"] == verdict


def test_no_report_succeeds_and_a_scenario_may_set_it():
    assert leaf.tick({}, {}) == "SUCCESS"
    assert leaf.tick({"homing_repeat": "fail"}, {}) == "FAILURE"


class CameraArm(FakeArm):
    """Homes (after a power cycle), has a camera, and answers the homing comparison with `verdicts` in turn."""

    def __init__(self, verdicts):
        super().__init__(power_cycled=False)
        self.verdicts = list(verdicts)

    def homing_repeat_verdict(self):
        return self.verdicts.pop(0)

    def has_camera(self):
        return True

    def calibrate_camera(self):
        self.calls.append(("camera",))
        return "cam@1"

    def scan_scene(self):
        return "scan:1"

    def verify_collision_scene(self, scene_id):
        return True

    def is_faulted(self):
        return False

    def recover_to_ready(self):
        return True


@pytest.mark.parametrize("second,recalibrated", [("pass", False), ("warn", False), ("fail", True)])
def test_a_moved_homing_makes_the_next_camera_script_recalibrate(tmp_path, monkeypatch, second, recalibrated):
    monkeypatch.setattr(pf, "STATE_ROOT", tmp_path)
    arm = CameraArm(["not_run", second])
    with preflight(arm, "arm", uses=("camera",)) as run:
        assert run.ran.index("Home") < run.ran.index("CalibrateCamera")
    # WHY homed cleared by hand, not a power cycle: any re-homing will do, and a power cycle also drags in the scene rules
    save_state(with_blackboard(load_state("arm"), "PreflightCheck", homed=False), "arm", note="re-home")
    with preflight(arm, "arm", uses=("camera",)) as run:
        assert "Home" in run.ran
        assert ("CalibrateCamera" in run.ran) is recalibrated, run.ran
        if recalibrated:
            assert run.blackboard["camera_calibration_cleared"] == "homing moved: fail"
    assert [c for c in arm.calls if c == ("camera",)] == [("camera",)] * (2 if recalibrated else 1)
