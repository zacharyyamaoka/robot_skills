"""The CalibrateConveyor subtree's logic on a scripted cell (milliseconds, no twin): what runs, what is skipped, and why.

- a first run captures the background, feels the conveyor (many spots + both rails' tops and side faces) and fits;
- a second run on the kept captures touches NOTHING (only the fit runs);
- a re-homed arm re-touches (the background holds); a moved camera re-captures the background (the touches hold);
- 25 h later both are captured again; the ChArUco sweep runs only when its setting is on, and is then kept while valid;
- the capture rule fails closed, the planner lays out the grid and both rails, and every contact carries its joints.

The proof against a hidden conveyor on the five-bar twin is tests/test_calibrate_conveyor_sim.py.
"""

from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path

import pytest

pytest.importorskip("robot_bt", reason="robot_bt ticks the tree (robot_skills[bt])")

from robot_skills.skills.calibrate.calibration_capture import CalibrationCapture, capture_stale_reason  # noqa: E402
from robot_skills.skills.calibrate.conveyor_calibration import ConveyorCalibration  # noqa: E402
from robot_skills.skills.calibrate.conveyor_touch_plan import (TouchLayout, candidate_touches,  # noqa: E402
                                                              plan_conveyor_touches)
from robot_skills.skills.calibrate.touch_off import SafetyTrip, Touch, contact_joints  # noqa: E402
from robot_skills.tasks.calibrate_conveyor import calibrate_conveyor, load_state, save_state  # noqa: E402

JOINTS = ("j1", "j2", "c1")
EPOCH = dt.datetime(2026, 12, 2, 12, 0, 0, tzinfo=dt.timezone.utc)


class Drawing:
    """A conveyor as drawn (sim2real ConveyorNominal's fields): belt top at (0.35, 0.04, 0.082), travel along +y."""

    ref_xyz_m = (0.35, 0.04, 0.082)
    travel_yaw_rad = math.pi / 2
    rail_inner_m = 0.225
    rail_top_above_belt_m = 0.025
    rail_top_width_m = 0.030
    belt_length_m = 0.90


class Status:
    def __init__(self, state, why=""):
        self.state, self.why = state, why


class Requests:
    def __init__(self, cell):
        self.cell, self.polls = cell, 0

    def start(self):
        return Status("building")

    def status(self):
        self.polls += 1
        if self.polls >= 2:
            self.cell.maps += 1
            return Status("done", "saved")
        return Status("building")

    def cancel(self):
        return Status("cancelled")


def fake_call(touch, contact_s=0.02):
    """A touch_off call as the controller writes it: one sample that read a contact `contact_s` into its travel."""
    d = touch.approach_dir
    start = touch.start_xyz_m
    s = [0.0, 0.01, 0.03, 0.025]                      # a press jitters back: the running maximum is the axis
    xyz = [[start[i] + v * d[i] for i in range(3)] for v in s]
    q = [[0.1 * v, 1.0 + v, -1.0 - 2 * v] for v in s]
    trace = {"t_s": [0.0, 1.0, 2.0, 3.0], "s_m": s, "s_cmd_m": [v + 0.001 for v in s], "xyz_m": xyz, "q_rad": q,
             "contact_s_m": contact_s, "contact_sigma_m": 2e-5, "joint_names": list(JOINTS)}
    return {"contact_s_m": contact_s, "samples": 1, "spread_m": 0.0, "contact_stiffness_n_m": 900.0,
            "out": {"stopped_by": "force", "traces": [trace]}}


class ScriptedCell:
    """Every call the subtree's leaves make, scripted; counts what ran."""

    joint_names = JOINTS
    name = "scripted conveyor cell"

    def __init__(self, unreachable=()):
        self.t = 0.0
        self.homed, self.hand_eye = "2026-12-02T08:00:00Z", "2026-12-01T20:00:00Z"
        self.maps = self.sweeps = self.touches = self.fits = 0
        self.unreachable = set(unreachable)
        self.sets = []

    def clock_s(self):
        self.t += 0.001
        return self.t

    def now_utc(self):
        return (EPOCH + dt.timedelta(seconds=self.t)).strftime("%Y-%m-%dT%H:%M:%SZ")

    def calibration_context(self):
        return {"now_utc": self.now_utc(), "homed": self.homed, "hand_eye": self.hand_eye}

    def background_requests(self):
        return Requests(self)

    def newest_background(self):
        return CalibrationCapture("background", self.now_utc(), {"hand_eye": self.hand_eye}, path=f"/maps/v{self.maps}")

    def charuco_cameras(self):
        return ("cam_a", "cam_b")

    def run_charuco_sweep(self, sequence):
        assert len(sequence.steps) > 0
        self.sweeps += 1
        return CalibrationCapture("charuco", self.now_utc(), {"hand_eye": self.hand_eye}, path="/charuco.json")

    def conveyor_nominal(self):
        return Drawing()

    def touch_layout(self):
        return TouchLayout(belt_grid=(4, 4), rail_stations=3)

    def touch_settings(self):
        safety = SafetyTrip(load_nm={"j2": 1.6, "c1": 1.6}, short_nm={"j2": 2.0, "c1": 1.8})
        return {"stop_residual_nm": {"j2": 0.35, "c1": 0.35}, "safety": safety}

    def touch_reach(self, touch, travel):
        return f"out of reach ({touch.name})" if touch.name in self.unreachable else touch

    def run_touch_off(self, spec):
        self.touches += len(spec.touches)
        return [fake_call(t) for t in spec.touches], [f"run_{t.name}" for t in spec.touches]

    def keep_touch_set(self, doc):
        self.sets.append(doc)
        return f"/touch_sets/{len(self.sets)}.json"

    def fit_conveyor(self, *, background=None, charuco=None, touch_set=None):
        self.fits += 1
        self.fitted_with = {"background": background, "charuco": charuco, "touch_set": touch_set}
        return ConveyorCalibration(ok=True, detail="scripted", record="/record/evidence.json",
                                   touches=dict(self.sets[-1]["by_surface"]) if self.sets else {},
                                   captures={k: CalibrationCapture.of(v).stamp_utc for k, v in self.fitted_with.items() if v})

    def advance(self, hours):
        self.t += hours * 3600.0


def test_a_first_run_captures_feels_and_fits_and_a_second_touches_nothing(tmp_path):
    cell = ScriptedCell()
    run = calibrate_conveyor(cell)
    assert run.result == "SUCCESS", run.last_error
    assert run.ran == ("CaptureBackground", "NewestBackground", "FeelConveyor", "FitConveyor")
    assert cell.touches == 16 + 2 * (3 + 3) and cell.sweeps == 0       # ChArUco is off by default
    assert run.conveyor.record == "/record/evidence.json"
    doc = cell.sets[-1]
    assert doc["by_surface"] == {"belt": 16, "rail_left_top": 3, "rail_left_side": 3, "rail_right_top": 3, "rail_right_side": 3}
    assert all(t["q_contact_rad"] and set(t["q_contact_rad"]) == set(JOINTS) for t in doc["touches"])   # EVERY contact
    state = tmp_path / "state.json"
    save_state(state, run)
    again = calibrate_conveyor(cell, load_state(state))
    assert again.result == "SUCCESS" and again.ran == ("FitConveyor",)
    assert cell.touches == 28 and cell.maps == 1                       # nothing re-touched, nothing re-captured
    assert again.why == {"background_why": "", "touch_why": ""}


def test_a_rehomed_arm_retouches_and_a_moved_camera_recaptures(tmp_path):
    cell = ScriptedCell()
    first = calibrate_conveyor(cell)
    cell.homed = "2026-12-02T13:00:00Z"                                 # a power cycle and a re-homing
    run = calibrate_conveyor(cell, first.to_dict())
    assert run.ran == ("FeelConveyor", "FitConveyor") and cell.touches == 56
    assert "re-home" not in run.why["touch_why"] and "homed" in run.why["touch_why"]
    cell.hand_eye = "2026-12-02T13:30:00Z"                              # the camera moved: a new hand-eye
    run = calibrate_conveyor(cell, run.to_dict())
    assert run.ran == ("CaptureBackground", "NewestBackground", "FitConveyor") and cell.touches == 56
    assert "hand_eye" in run.why["background_why"]


def test_an_expired_capture_is_captured_again(tmp_path):
    cell = ScriptedCell()
    first = calibrate_conveyor(cell)
    cell.advance(23.0)
    assert calibrate_conveyor(cell, first.to_dict()).ran == ("FitConveyor",)    # 23 h: still valid
    cell.advance(2.0)
    run = calibrate_conveyor(cell, first.to_dict())
    assert run.ran == ("CaptureBackground", "NewestBackground", "FeelConveyor", "FitConveyor")
    assert "h limit" in run.why["touch_why"]


def test_charuco_runs_only_when_on_and_is_kept_while_valid():
    cell = ScriptedCell()
    run = calibrate_conveyor(cell, use_charuco=True)
    assert run.ran == ("CaptureBackground", "NewestBackground", "CaptureCharucoSweep", "FeelConveyor", "FitConveyor")
    assert cell.fitted_with["charuco"] is not None
    again = calibrate_conveyor(cell, run.to_dict(), use_charuco=True)
    assert again.ran == ("FitConveyor",) and cell.sweeps == 1
    off = calibrate_conveyor(cell, run.to_dict())
    assert off.ran == ("FitConveyor",) and cell.fitted_with["charuco"] is None   # off: kept, but not fitted


def test_a_run_with_too_few_belt_contacts_fails_and_says_why():
    cell = ScriptedCell(unreachable={f"b{k:02d}" for k in range(14)})
    run = calibrate_conveyor(cell)
    assert run.result == "FAILURE" and "FitConveyor" not in run.ran and cell.fits == 0


def test_the_capture_rule_fails_closed():
    touch = CalibrationCapture("touch", "2026-12-02T11:43:14Z", {"homed": "H1"})
    assert touch.holds("2026-12-02T12:00:00Z", {"homed": "H1"})
    assert "homed" in touch.stale_reason("2026-12-02T12:00:00Z", {"homed": "H2"})
    assert "unknown" in touch.stale_reason("2026-12-02T12:00:00Z", {})
    assert "limit" in touch.stale_reason("2026-12-03T11:43:15Z", {"homed": "H1"})
    assert "clock" in touch.stale_reason("2026-12-02T11:00:00Z", {"homed": "H1"})
    assert "names no homed" in CalibrationCapture("touch", "2026-12-02T11:43:14Z").stale_reason("2026-12-02T12:00:00Z", {"homed": "H1"})
    assert capture_stale_reason(None, "2026-12-02T12:00:00Z", {}) == "never captured"
    assert CalibrationCapture.of(touch.to_dict()) == touch
    assert touch.valid_until_utc() == "2026-12-03T11:43:14Z"


def test_the_plan_lays_a_grid_over_the_pick_area_and_both_rails():
    layout = TouchLayout(belt_grid=(4, 4), rail_stations=3, side_height_m=0.016)
    cands = dict((t.name, (t, at)) for t, at in candidate_touches(Drawing(), layout))
    assert len(cands) == 28
    belt = [t for t, _ in cands.values() if t.surface == "belt"]
    xs = sorted({round(t.start_xyz_m[0], 6) for t in belt})
    assert xs[0] == pytest.approx(0.35 - 0.225 + 0.04) and xs[-1] == pytest.approx(0.35 + 0.225 - 0.04)
    assert all(t.start_xyz_m[2] == pytest.approx(0.082 + 0.020) and t.approach_dir == (0.0, 0.0, -1.0) for t in belt)
    # travel along +y: the left rail (v > 0) is at -x, its side touch moves toward it (-x), the right one toward +x
    ls0, rs0, lt0 = cands["ls0"][0], cands["rs0"][0], cands["lt0"][0]
    assert ls0.approach_dir[0] == pytest.approx(-1.0) and rs0.approach_dir[0] == pytest.approx(1.0)
    assert ls0.start_xyz_m[0] == pytest.approx(0.35 - 0.225 + 0.012) and ls0.start_xyz_m[2] == pytest.approx(0.082 + 0.016)
    assert lt0.start_xyz_m[0] == pytest.approx(0.35 - 0.225 - 0.015) and lt0.start_xyz_m[2] == pytest.approx(0.082 + 0.045)
    plan = plan_conveyor_touches(Drawing(), lambda t, travel: "too far" if t.name in ("b00", "rt2") else t, layout)
    assert len(plan.touches) == 26 and [r[0] for r in plan.refused] == ["b00", "rt2"] and plan.travel_m == pytest.approx(0.028)
    spec = plan.spec(stop_residual_nm={"j2": 0.35}, safety=SafetyTrip({"j2": 1.0}, {"j2": 1.0}))
    assert spec.max_travel_m == pytest.approx(0.028) and len(spec.touches) == 26


def test_a_fitted_model_frames_the_plan_where_the_belt_was_measured():
    class Model:   # sim2real ConveyorModel's shape: tilted 1 deg about travel, 5 mm higher, faces where measured
        nominal = Drawing()
        left_face_v_m, right_face_v_m, left_top_w_m, right_top_w_m = 0.230, -0.220, 0.010, 0.012

        def origin(self):
            return (0.35, 0.04, 0.087)

        def rotation(self):
            c, s = math.cos(math.radians(1.0)), math.sin(math.radians(1.0))
            return [[0.0, -c, s], [1.0, 0.0, 0.0], [0.0, s, c]]   # Rz(90 deg) Rx(1 deg)

    plan = plan_conveyor_touches(Model(), None, TouchLayout(belt_grid=(1, 1), rail_stations=1))
    by = {t.name: t for t in plan.touches}
    s, c = math.sin(math.radians(1.0)), math.cos(math.radians(1.0))
    # the grid's centre column sits between the measured faces (v 5 mm), the start 20 mm up the measured normal
    assert by["b00"].start_xyz_m[2] == pytest.approx(0.087 + s * 0.005 + c * 0.020, abs=1e-6)
    assert by["lt0"].start_xyz_m[0] == pytest.approx(0.35 - 0.230 * math.cos(math.radians(1)) - 0.015, abs=1e-3)


def test_contact_joints_reads_the_measured_axis_at_the_contact():
    t = Touch("b00", (0.3, 0.0, 0.1))
    trace = fake_call(t)["out"]["traces"][0]
    q = contact_joints(trace, 0.02, JOINTS)
    assert q == pytest.approx({"j1": 0.002, "j2": 1.02, "c1": -1.04})
    # past the deepest travel the running maximum holds the last value; the jittered sample back to 25 mm never re-crosses
    assert contact_joints(trace, 0.028, JOINTS)["j2"] == pytest.approx(1.028)
    with pytest.raises(ValueError):
        contact_joints({"s_m": [], "q_rad": []}, 0.0, JOINTS)


def test_a_belt_contact_grossly_off_the_others_is_rejected_not_fitted():
    """A free-air trip 9.6 mm over the belt (the sim's seed 7, 2026-12-02) is marked and left out; the rest are kept."""
    from robot_skills.tasks.conveyor_record import screen_belt_contacts

    tips = [(x, y, 0.08 + 0.001 * x + 0.0003 * (x * x)) for x in (0.2, 0.3, 0.4) for y in (-0.1, 0.0, 0.1)]
    touches = [{"name": f"b{i}", "surface": "belt", "q_contact_rad": {"j1": 0.0}, "tip_nominal_m": list(p)}
               for i, p in enumerate(tips)]
    touches.append({"name": "bad", "surface": "belt", "q_contact_rad": {"j1": 0.0}, "tip_nominal_m": [0.25, 0.05, 0.0896]})
    touches.append({"name": "rail", "surface": "rail_left_top", "q_contact_rad": {"j1": 0.0}, "tip_nominal_m": [0.3, 0.2, 0.11]})
    out = screen_belt_contacts({"touches": touches})
    rejected = [t["name"] for t in out["touches"] if t.get("rejected")]
    assert rejected == ["bad"], rejected
    assert " mm off the median plane" in next(t["rejected"] for t in out["touches"] if t["name"] == "bad")
    assert not any(t.get("rejected") for t in touches)            # a copy: the caller's set is untouched
    assert screen_belt_contacts({"touches": touches[:3] + touches[-2:-1]})["touches"][-1].get("rejected") is None  # < 4: no screen


# ---- setup-routines-fixes (2026-12-06): a touch set the fit cannot resolve is refused by name, then touched again once ----
# The power-on sim's seed 23 (setup-routines-sim run3): a row of press timeouts left the belt contacts at 3 stations along
# travel, a false rail-top trip 13 mm high at the fourth carried the tilt, and FitConveyor accepted tilt along 2.26 deg off.

class RefusingCell(ScriptedCell):
    """A cell whose fit refuses the first `refusals` touch sets (as conveyor_record.fit_and_record refuses a sparse one)."""

    def __init__(self, refusals):
        super().__init__()
        self.refusals = refusals

    def fit_conveyor(self, *, background=None, charuco=None, touch_set=None):
        result = super().fit_conveyor(background=background, charuco=charuco, touch_set=touch_set)
        if self.fits <= self.refusals:
            return ConveyorCalibration(ok=False, detail="refused: the belt contacts do not determine the belt's tilt along")
        return result


def test_a_refused_fit_touches_the_conveyor_again_once_and_fits():
    cell = RefusingCell(refusals=1)
    run = calibrate_conveyor(cell)
    assert run.result == "SUCCESS", run.last_error
    assert run.ran == ("CaptureBackground", "NewestBackground", "FeelConveyor", "FeelConveyor", "FitConveyor"), run.ran
    assert cell.fits == 2 and len(cell.sets) == 2
    assert run.captures["touch_set"]["path"] == "/touch_sets/2.json"     # the set kept is the one that fitted


def test_a_fit_refused_twice_stops_and_names_why():
    cell = RefusingCell(refusals=2)
    run = calibrate_conveyor(cell)
    assert run.result == "FAILURE" and cell.fits == 2 and len(cell.sets) == 2
    assert run.conveyor is not None and not run.conveyor.ok and run.conveyor.detail.startswith("refused:"), run.conveyor


def _belt_touch_set(truth, stations_y, xs=(0.2, 0.3, 0.4, 0.5), extra=()):
    tips = [(x, y, float(truth.surface_z(x, y))) for y in stations_y for x in xs] + list(extra)
    touches = [{"name": f"b{i:02d}", "surface": "belt", "approach_dir": [0.0, 0.0, -1.0], "q_contact_rad": {"j1": 0.0},
                "tip_nominal_m": list(p), "contact_sigma_m": 2e-6} for i, p in enumerate(tips)]
    return {"touches": touches, "joint_names": ["j1"]}


def test_the_fit_refuses_belt_contacts_that_cannot_see_the_tilt_along_travel():
    pytest.importorskip("sim2real.fit.conveyor_model", reason="sim2real's shared fitter")
    from sim2real.fit.conveyor_model import ConveyorModel, ConveyorNominal

    from robot_skills.tasks.conveyor_record import belt_fit_refusal

    nominal = ConveyorNominal(ref_xyz_m=(0.35, 0.04, 0.082), travel_yaw_rad=math.pi / 2, belt_width_m=0.45, rail_inner_m=0.225,
                              rail_top_above_belt_m=0.025, rail_top_width_m=0.030, idler_pitch_m=0.30, belt_length_m=0.90,
                              rail_edge_height_m=0.003)
    truth = ConveyorModel(nominal, height_m=3e-4, roll_rad=0.0084, pitch_rad=0.0016, crown_m=6e-4, sag_cos_m=-3.1e-4,
                          sag_sin_m=0.6e-4)
    seed23 = _belt_touch_set(truth, (-0.08, 0.033333, 0.146667))           # the fourth row (y 0.26) pressed unread
    why = belt_fit_refusal(seed23, nominal)
    assert why.startswith("refused:") and "tilt along" in why and "3 stations along travel" in why, why
    assert belt_fit_refusal(_belt_touch_set(truth, (-0.08, 0.033333, 0.146667, 0.26)), nominal) == ""
