"""Power on: which routines run, decided by ONE pure callable (tasks/power_on.py), and PowerOn.xml reaching the same answer.

Four snapshots of the deployment folder (the functional-core review, 2026-12-03), each replayed twice:
  warm            re-plugged, the boards kept power, everything fresh             -> nothing moves (only the offline fit)
  cold            first plug-in after a power cycle, nothing recorded             -> home, hand-eye (+ belt), background, conveyor
  rehomed_same    power cycled, the re-homing lands on the same zero               -> home only: the hand-eye and the belt stay
  rehomed_moved   power cycled, the re-homing finds the zero moved (a slipped pin) -> home, hand-eye + belt, background, conveyor
First through `power_on_plan` alone (no tree). Then PowerOn.xml is ticked by robot_bt on the same snapshots with every
CONDITION real (BoardsKeptPowerSinceHoming, IsHomed, HomingRepeated, IsHandEyeFresh, IsBeltFeltFresh, IsCaptureValid) and
the motion/capture actions replaced by recorders, and the routines it ran must equal the callable's. The mutation test
shows the comparison can fail: a tree whose homing never moves the zero generation keeps a hand-eye the callable redoes.
"""

from __future__ import annotations

import dataclasses
import types
from pathlib import Path

import pytest

from robot_skills.tasks.power_on import (ACTION_OF, ROUTINES, PriorRecords, blackboard_from, board_boot_verdict, next_zero_generation,
                                         power_on_plan, utc_of_s, zero_generation_id)

SRC = Path(__file__).resolve().parents[1] / "src" / "robot_skills"
T0 = 1_796_212_800.0          # 2026-12-02 12:00Z
HOUR = 3600.0
CAM_1 = "cam-1796213000"


def _pose(stamp):
    return {"header": {"stamp": stamp, "frame_id": "base_link"},
            "pose": {"position": {"x": 0.0, "y": 0.0, "z": 0.6}, "orientation": {"x": 1.0, "y": 0.0, "z": 0.0, "w": 0.0}}}


def _capture(kind, stamp_s, valid_on):
    return {"kind": kind, "stamp_utc": utc_of_s(stamp_s), "valid_on": valid_on, "max_age_s": 86400.0, "path": "", "count": 1,
            "detail": "", "data": {}}


def _calibrated(boot_now: str) -> PriorRecords:
    """Everything done an hour ago on boot A, zero generation 1."""
    touches = {"points": [{"name": n, "xyz_base_m": xyz, "stamp": T0 + 60} for n, xyz in
                          (("a", [0.3, 0.0, 0.08]), ("b", [0.4, 0.0, 0.08]), ("c", [0.3, 0.1, 0.08]), ("d", [0.4, 0.1, 0.08]))],
               "stamp": T0 + 60}
    return PriorRecords(
        boot_id_now=boot_now,
        homing={"boot_id": "boot-A", "zero_generation": 1, "zero_since_s": T0},
        hand_eye={"camera_pose": _pose(T0 + 200), "check": {"passed": True, "camera_pose_stamp": T0 + 200, "stamp": T0 + 200,
                                                           "zero_generation": 1}},
        belt_touches=touches,
        background=_capture("background", T0 + 300, {"hand_eye": CAM_1}),
        touch_set=_capture("touch", T0 + 400, {"homed": "zero-1"}))


SNAPSHOTS = {
    # name: (records, the homing's repeat verdict if one runs, the zero generation after, the routines that must run)
    "warm": (_calibrated("boot-A"), None, 1, ("conveyor_fit",)),
    "cold": (PriorRecords(boot_id_now="boot-A"), "not_run", 1,
             ("home", "hand_eye", "belt_touches", "background", "conveyor_touch", "conveyor_fit")),
    "rehomed_same": (_calibrated("boot-B"), "pass", 1, ("home", "conveyor_fit")),
    "rehomed_moved": (_calibrated("boot-B"), "fail", 2,
                      ("home", "hand_eye", "belt_touches", "background", "conveyor_touch", "conveyor_fit")),
}
NOW = T0 + HOUR


@pytest.mark.parametrize("name", list(SNAPSHOTS))
def test_the_callable_decides_each_snapshot(name):
    records, verdict, generation, expected = SNAPSHOTS[name]
    assert next_zero_generation((records.homing or {}).get("zero_generation"), verdict or "pass") == generation
    plan = power_on_plan(records, homing_generation=generation, calibration_generation=CAM_1 if records.hand_eye else None,
                         now_s=NOW)
    assert plan.runs == expected, plan.why
    assert all(plan.why[r] for r in ("home", "hand_eye", "background", "conveyor_touch"))


def test_the_reasons_name_what_changed():
    records, _, _, _ = SNAPSHOTS["rehomed_moved"]
    plan = power_on_plan(records, homing_generation=2, calibration_generation=CAM_1, now_s=NOW)
    assert "power cycled" in plan.why["home"]
    assert "zero moved" in plan.why["hand_eye"]
    assert "zero-1, now zero-2" in plan.why["conveyor_touch"]
    kept = power_on_plan(SNAPSHOTS["rehomed_same"][0], homing_generation=1, calibration_generation=CAM_1, now_s=NOW)
    assert kept.why["hand_eye"] == "fresh, checked, on the arm's current zero"


def test_a_day_later_everything_is_redone_by_age():
    plan = power_on_plan(_calibrated("boot-A"), homing_generation=1, calibration_generation=CAM_1, now_s=T0 + 25 * HOUR)
    assert plan.runs == ("hand_eye", "belt_touches", "background", "conveyor_touch", "conveyor_fit")


# ------------------------------------------------------------------------------------------- the same through PowerOn.xml

class RecordingCell:
    """The robot the conditions ask (boards, homing verdict, capture context, clock); the zero generation mirrored the way
    the sim cell keeps it (next_zero_generation on the homing's verdict)."""

    def __init__(self, records: PriorRecords, verdict: str | None):
        self.records, self.verdict, self.t = records, verdict, NOW
        self.zero_generation = (records.homing or {}).get("zero_generation")
        self.camera = CAM_1 if records.hand_eye else None
        self.ran: list[str] = []

    def clock_s(self):
        return self.t

    def board_boot_verdict(self):
        return board_boot_verdict(self.records)

    def home(self):
        self.t += 60.0
        return True

    def homing_repeat_verdict(self):
        self.zero_generation = next_zero_generation(self.zero_generation, self.verdict)
        return self.verdict or "not_run"

    def calibration_context(self):
        return {"now_utc": utc_of_s(self.t), "homed": zero_generation_id(self.zero_generation), "hand_eye": self.camera}

    def save_hand_eye(self, report):
        self.camera = f"cam-{int(report['camera_pose']['header']['stamp'])}"


def _recorder(leaf_id, outputs):
    def tick(blackboard, params):
        robot = params["robot"]
        robot.ran.append(leaf_id)
        robot.t += 10.0
        made = outputs(robot, blackboard)
        return ("SUCCESS", made) if made else "SUCCESS"
    return types.SimpleNamespace(tick=tick)


def _passed_report(robot, _):
    return {"report": {"passed": True, "reasons": [], "camera_pose": _pose(robot.t), "stamp": robot.t, "gates": {}}}


FAKE_ACTIONS = {
    "TouchBelt": lambda r, _: {"touches": _calibrated("x").belt_touches | {"points": [
        p | {"stamp": r.t} for p in _calibrated("x").belt_touches["points"]]}},
    "PlanHandEyeStops": lambda r, _: {"plan": {"stops": [1]}},
    "CollectHandEye": lambda r, _: {"views": [1], "belt_look": {}},
    "FitHandEye": lambda r, _: {"fit": {}},
    "CheckHandEye": _passed_report,
    "CaptureBackground": lambda r, _: None,
    "NewestBackground": lambda r, _: {"background": _capture("background", r.t, {"hand_eye": r.camera})},
    "FeelConveyor": lambda r, _: {"touch_set": _capture("touch", r.t, {"homed": zero_generation_id(r.zero_generation)})},
    "FitConveyor": lambda r, _: {"conveyor": None},
}


def swap(repo, leaf_id, module):
    """Give leaf `leaf_id` another implementation (its ports and kind stay the repo's)."""
    repo.leaves[leaf_id] = dataclasses.replace(repo.leaves[leaf_id], module=module)


def tick_power_on(records: PriorRecords, verdict: str | None, *, repo_hook=None) -> tuple[tuple[str, ...], dict]:
    pytest.importorskip("robot_bt")
    from robot_behaviour_tree.engine import Simulator
    from robot_behaviour_tree.repo import Repo

    repo = Repo.load(SRC)
    for leaf_id, outputs in FAKE_ACTIONS.items():
        swap(repo, leaf_id, _recorder(leaf_id, outputs))
    if repo_hook:
        repo_hook(repo)
    cell = RecordingCell(records, verdict)
    original_home = repo.leaves["Home"].module

    def home_tick(blackboard, params):
        cell.ran.append("Home")
        return original_home.tick(blackboard, params)

    swap(repo, "Home", types.SimpleNamespace(tick=home_tick))
    sim = Simulator(repo, "PowerOn", blackboard_from(records), robot=cell)
    assert sim.run() == "SUCCESS", sim.blackboard.get("last_error")
    by_action = {action: routine for routine, action in ACTION_OF.items()}
    done = [by_action[a] for a in cell.ran if a in by_action]
    assert len(done) == len(set(done)), f"a routine ran twice: {done}"
    # in the routines' order (the tree touches the belt before it flies the hand-eye stops)
    return tuple(r for r in ROUTINES if r in done), dict(sim.blackboard)


@pytest.mark.parametrize("name", list(SNAPSHOTS))
def test_the_tree_reaches_the_callables_outcome(name):
    records, verdict, generation, expected = SNAPSHOTS[name]
    ran, board = tick_power_on(records, verdict)
    assert ran == expected
    assert board["zero_generation"] == generation


def test_the_comparison_can_fail_when_the_tree_ignores_a_moved_zero():
    records, verdict, _, expected = SNAPSHOTS["rehomed_moved"]

    def homing_never_moves(repo):   # the mutation: ClearCameraCalibration no longer starts a new zero generation
        swap(repo, "ClearCameraCalibration", types.SimpleNamespace(tick=lambda bb, p: "SUCCESS"))

    ran, _ = tick_power_on(records, verdict, repo_hook=homing_never_moves)
    assert ran != expected and "hand_eye" not in ran
