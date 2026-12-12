"""BoardsKeptPowerSinceHoming in HandlePowerCycle: an adapter replug keeps `homed`; a reboot, a swapped board or no
evidence clears it, so the robot re-homes."""

import importlib.util
from pathlib import Path

import pytest
from bt_fakes import FakeArm

from robot_behaviour_tree import session as pf  # STATE_ROOT lives in the session
from robot_skills.tasks import preflight as tasks_preflight
from robot_skills.tasks.preflight import preflight

LEAF = Path(__file__).resolve().parents[1] / "src" / "robot_skills" / "tasks" / "leaves" / "boards_kept_power_since_homing.py"
spec = importlib.util.spec_from_file_location("boards_kept_power_since_homing", LEAF)
leaf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(leaf)


class Boards:
    def __init__(self, verdict):
        self.verdict, self.asked = verdict, 0

    def board_boot_verdict(self):
        self.asked += 1
        return self.verdict


@pytest.mark.parametrize("verdict,status", [("SAME_BOOT", "SUCCESS"), ("REBOOTED", "FAILURE"),
                                            ("DIFFERENT_BOARD", "FAILURE"), ("UNKNOWN", "FAILURE")])
def test_robot_answers(verdict, status):
    board = {"homed": True}
    robot = Boards(verdict)
    assert leaf.tick(board, {"robot": robot}) == status
    assert robot.asked == 1 and board["board_boot"] == verdict and "power_cycle_flag" not in board


def test_no_report_defers_to_the_flag():
    assert leaf.tick({}, {}) == "SUCCESS"
    assert leaf.tick({"board_boot": "REBOOTED"}, {}) == "FAILURE"


class BootArm(FakeArm):
    """A robot whose boards answer the boot check (an adapter replug = SAME_BOOT; a power cut = REBOOTED)."""

    def __init__(self, verdict):
        super().__init__(power_cycled=False)
        self.verdict = verdict

    def board_boot_verdict(self):
        return self.verdict


@pytest.mark.parametrize("verdict,rehomed", [("SAME_BOOT", False), ("REBOOTED", True), ("DIFFERENT_BOARD", True),
                                             ("UNKNOWN", True)])
def test_preflight_rehomes_only_when_a_board_lost_power(tmp_path, monkeypatch, verdict, rehomed):
    monkeypatch.setattr(pf, "STATE_ROOT", tmp_path)
    with preflight(BootArm("SAME_BOOT"), "arm") as run:
        assert "Home" in run.ran  # first launch: calibrate + home
    with preflight(BootArm(verdict), "arm") as run:
        assert ("Home" in run.ran) is rehomed, run.ran
