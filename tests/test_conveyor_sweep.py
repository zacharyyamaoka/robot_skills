"""ChArUco conveyor sweep: a static HwCommandSequence played end-to-end by robot_msgs' run_hw_sequence on a simulated
belt + two cameras + corner-fraction detectors, recovering a HIDDEN camera spacing."""

import json
import math

import pytest

from robot_msgs.control import Capture, ConveyorCommand, Detector, Emit, HwCommandSequence, WaitFor, check, run_hw_sequence

from robot_skills.skills.calibrate.conveyor_sweep import (
    belt_positions, camera_spacing_m, charuco_conveyor_sweep_sequence,
)

# Hidden ground truth: camera axes along the belt (m from the board's start) and each view's half width.
AXES = {"cam_a": 0.31, "cam_b": 0.77}
HALF_VIEW_M = 0.06
ACCEL_M_S2 = 0.5  # the belt ramps to its commanded speed, so a stop lands a little past the trigger point


class Twin:
    """A belt on a sim clock: sleep() integrates its velocity (accel-limited); move/stop block and advance the clock."""

    def __init__(self):
        self.t = self.position = self.velocity = self.target_velocity = 0.0
        self.log = []

    def clock(self):
        return self.t

    def sleep(self, dt):
        step = ACCEL_M_S2 * dt
        self.velocity += max(-step, min(step, self.target_velocity - self.velocity))
        self.position += self.velocity * dt
        self.t += dt

    def convey(self, command):
        self.log.append(command.mode)
        if command.mode == "run":
            self.target_velocity = command.velocity
        else:  # stop and moves block: ramp down to rest on the sim clock
            self.target_velocity = 0.0
            while abs(self.velocity) > 1e-9:
                self.sleep(0.001)
            if command.mode != "stop":
                target = self.position + command.distance if command.mode == "move_by" else command.position
                self.t += abs(target - self.position) / command.speed
                self.position = target

    def signals(self):
        return {"position_m": self.position, "velocity_m_s": self.velocity}


class Camera:
    def __init__(self, twin, axis):
        self.twin, self.axis = twin, axis

    def capture(self):
        return {"stamp": self.twin.t, "offset_m": self.twin.position - self.axis}


def charuco_fraction(frame):
    """Stand-in for cv2.aruco.CharucoDetector.detectBoard: the share of inner corners inside the view."""
    visible = max(0.0, 1.0 - abs(frame["offset_m"]) / HALF_VIEW_M)
    return {"corner_fraction": visible, "centre_offset_m": abs(frame["offset_m"]) if visible else math.nan}


def bind(twin, axes=AXES):
    devices = {"belt": twin}
    for name, axis in axes.items():
        camera = Camera(twin, axis)
        devices[name] = camera
        devices[f"{name}_board"] = Detector(camera, charuco_fraction)
    return devices


def test_the_skill_is_a_pure_static_description():
    plan = charuco_conveyor_sweep_sequence(("cam_a", "cam_b"), burst=2, passes=2)
    assert check(plan) == []
    assert HwCommandSequence.from_dict(json.loads(json.dumps(plan.to_dict()))) == plan
    kinds = {type(step.message) for step in plan.steps}
    assert kinds == {ConveyorCommand, WaitFor, Capture, Emit}
    # forward a, b; back a; forward b; back a
    waits = [step.message.name for step in plan.steps if isinstance(step.message, WaitFor)]
    assert waits == ["cam_a@0", "cam_b@1", "cam_a@2", "cam_b@3", "cam_a@4"]
    runs = [step.message.velocity for step in plan.steps
            if isinstance(step.message, ConveyorCommand) and step.message.mode == "run"]
    assert runs == [0.04, 0.04, -0.04, 0.04, -0.04]
    assert plan.steps[-1].message.name == "captured"
    with pytest.raises(ValueError):
        charuco_conveyor_sweep_sequence(("cam_a", "cam_a"))


def test_sweep_runs_end_to_end_and_recovers_the_hidden_camera_spacing():
    twin = Twin()
    plan = charuco_conveyor_sweep_sequence(("cam_a", "cam_b"), burst=3, passes=2, centred_tol_m=0.003)
    recording = run_hw_sequence(bind(twin), plan, clock=twin.clock, sleep=twin.sleep)
    assert recording.status == "done", recording.reason
    assert len(recording.captures) == 5 * 3
    fired = [t for t in recording.triggers if t.outcome == "fired"]
    assert [t.name for t in fired] == ["cam_a@0", "cam_b@1", "cam_a@2", "cam_b@3", "cam_a@4"]
    assert all(t.signals[f"{t.name.split('@')[0]}_board/corner_fraction"] >= 0.9 for t in fired)
    assert sum(t.outcome == "emitted" for t in recording.triggers) == 5
    positions = belt_positions(recording)
    for camera, axis in AXES.items():
        # every frame of every burst was taken with the board within 4 mm of the camera axis, belt at rest
        assert all(abs(p - axis) < 0.004 for p in positions[camera]), (camera, positions[camera])
    assert all(record.signals["belt/velocity_m_s"] == 0.0 for record in recording.captures.values())
    spacing = camera_spacing_m(recording, ("cam_a", "cam_b"))[("cam_a", "cam_b")]
    assert spacing == pytest.approx(AXES["cam_b"] - AXES["cam_a"], abs=0.002)
    assert twin.log[-1] == "stop" and twin.velocity == 0.0


def test_a_missing_board_fails_the_leg_on_its_travel_budget_and_stops_the_belt():
    twin = Twin()
    plan = charuco_conveyor_sweep_sequence(("cam_a", "cam_b"), max_leg_travel_m=0.2, leg_timeout_s=60.0)
    recording = run_hw_sequence(bind(twin, {"cam_a": 5.0, "cam_b": 6.0}), plan, clock=twin.clock, sleep=twin.sleep)
    assert recording.status == "aborted"
    assert "cam_a@0" in recording.reason and "fail_when belt/position_m" in recording.reason
    assert recording.triggers[-1].outcome == "failed"
    assert twin.log[-1] == "stop" and twin.target_velocity == 0.0
    assert recording.captures == {}
