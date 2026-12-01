"""Device-free P5 claw homing and pad calibration on the stock contact twin.

    CAPMIG_DEPENDENCIES=/home/bam/worktrees/capmig/verification/wave3-c8 \
      bash /tmp/capmig-run-lane /home/bam/worktrees/capmig/P5 robot_skills tests/test_home_claw.py

The nominal copy supplies the bare-close geometry and jaw reach through the
same description fields as the grasp fixture. Its range is the 87.6° class
prior. Only the plant receives the actual stops, pads, item and small encoder
error. Contact starts within an independently established encoder frame.
Unknown whole turns, compliant pads and a real claw remain outside this test.
"""

from __future__ import annotations

import ast
import importlib.util
import inspect
import json
import math
from dataclasses import dataclass

import pytest

from purity import names_in
from twins import copy_for, open_twin


NOMINAL_BARE_CLOSE_RAD = 0.10
NOMINAL_SPAN_RAD = math.radians(87.6)
JAW_REACH_M = 0.060
TWIN = pytest.mark.skipif(importlib.util.find_spec("mujoco") is None, reason="MuJoCo claw twin unavailable")


@dataclass(frozen=True)
class ClawDescription:
    nominal: object
    claw_calibration: object
    jaw_reach_m: float = JAW_REACH_M

    def __getattr__(self, name):
        return getattr(self.nominal, name)


def _nominal_copy():
    from robot_models.results import ClawCalibration

    nominal, config = copy_for("claw")
    calibration = ClawCalibration(ok=True, range=NOMINAL_SPAN_RAD, closed_stop_rad=NOMINAL_BARE_CLOSE_RAD)
    return ClawDescription(nominal, calibration), config


def acceptance_plan():
    from robot_skills.skills.home.hardstops.claw import HomeClawStops

    description, config = _nominal_copy()
    return HomeClawStops()(description, config, {}), description


def _span_reducer(plan):
    from robot_msgs.control.primitives import Command, Reduce

    return next(
        step.reduce for step in plan.primitives
        if isinstance(step, Command) and isinstance(step.reduce, Reduce) and step.reduce.span is not None
    )


def test_claw_home_is_a_pure_deterministic_subclass_with_a_span_check():
    from robot_msgs.control import JointCommandSequence
    from robot_skills.skills.home.hardstops import claw as home_claw
    from robot_skills.skills.home.hardstops.joints import HomeHardstops

    assert issubclass(home_claw.HomeClawStops, HomeHardstops)
    source = inspect.getsource(home_claw)
    assert names_in(source) == ([], [])
    for node in ast.parse(source).body:
        if isinstance(node, ast.Import):
            assert all(alias.name.split(".")[0] != "robot_msgs" for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] != "robot_msgs"
    plan, _ = acceptance_plan()
    second, _ = acceptance_plan()
    assert isinstance(plan, JointCommandSequence)
    assert plan.joints == _nominal_copy()[1].joints.names
    assert json.dumps(plan.to_dict(), sort_keys=True).encode() == json.dumps(second.to_dict(), sort_keys=True).encode()
    assert _span_reducer(plan).joint == plan.joints[0]


class SensorOnly:
    simulated = True

    def __init__(self, hardware):
        self.hardware = hardware
        self.joint_names = hardware.joint_names
        self.period_s = hardware.period_s
        self.samples = []
        self.defines = []

    def read(self):
        state = self.hardware.read()
        self.samples.append(state.truth)
        return state.replace(truth=None)

    def write(self, command, defines):
        if defines:
            self.defines.append(dict(defines))
        return self.hardware.write(command, defines)


def _play(plan, world):
    from robot_msgs.control import run_sequence

    with open_twin("claw", world) as hardware:
        observer = SensorOnly(hardware)
        run = run_sequence(observer, plan, max_seconds=20.0)
    assert run.result is not None
    assert all(state.truth is None for state in run.states)
    return run, observer.samples, observer.defines


def _touch_truth(run, samples, plan):
    reduction = _span_reducer(plan)
    by_stamp = {sample.header.stamp: sample for sample in samples}
    groups = []
    for tag in (reduction.tag, reduction.other_tag):
        observations = run.result.records[tag]
        assert observations
        actual = [by_stamp[stamp] for stamp, joint, channel, _ in observations if joint == reduction.joint and channel == "position"]
        assert len(actual) == len(observations)
        assert all(abs(sample.stop_effort[0]) > 0.015 for sample in actual), "recorded touches must be under physical constraint"
        groups.append(sum(sample.position[0] for sample in actual) / len(actual))
    return sorted(groups)


@TWIN
@pytest.mark.parametrize(
    "bare_close,opened,pad_m,encoder_bias,start",
    [(0.0992, 1.6666, 0.00118, 0.0006, 0.71), (0.1013, 1.7082, 0.00228, -0.0005, 1.29)],
    ids=["thin-pads", "thick-pads"],
)
def test_homes_on_hidden_contacts_and_identifies_pad_thickness(bare_close, opened, pad_m, encoder_bias, start):
    from robot_models.results import ClawCalibration
    from robot_skills.skills.home.hardstops.claw import identify_claw
    from sim2real.hardware import ClawWorld

    plan, description = acceptance_plan()
    world = ClawWorld(closed_stop_rad=bare_close, open_stop_rad=opened, pad_offset_m=pad_m,
                      jaw_reach_m=JAW_REACH_M, start_rad=start, encoder_offset_rad=encoder_bias)
    run, samples, _ = _play(plan, world)
    assert run.status == "done", run.result.reason
    calibration = identify_claw(description, run)
    assert isinstance(calibration, ClawCalibration) and calibration.ok, calibration
    # WHY score on the jaw's aperture equation and raw mechanical observations:
    # the result must explain the physical contacts without reading their private geometry.
    closed = bare_close + math.asin(2 * pad_m / JAW_REACH_M)
    span = opened - closed
    closed_touch, open_touch = _touch_truth(run, samples, plan)
    assert abs(closed_touch - closed) < 0.005
    assert abs(open_touch - opened) < 0.005
    assert abs(math.degrees(span - NOMINAL_SPAN_RAD)) < 0.5
    closed_error = abs(calibration.closed_stop_rad - closed)
    span_error = abs(math.degrees(calibration.range - span))
    pad_error = abs(calibration.pad_mm - 1000 * pad_m)
    print(f"P5 close error {closed_error * 1000:.4f} mrad, span error {span_error:.4f}°, pad error {pad_error:.4f} mm")
    assert closed_error < 0.005
    assert span_error <= 0.5
    assert pad_error <= 0.2


@TWIN
def test_existing_span_check_refuses_the_repeatable_item_stop_before_defining():
    from robot_msgs.control.primitives import Command
    from robot_skills.skills.home.hardstops.claw import identify_claw
    from sim2real.hardware import ClawWorld

    plan, description = acceptance_plan()
    obstruction_m = 0.023
    world = ClawWorld(closed_stop_rad=0.0992, open_stop_rad=1.6666, pad_offset_m=0.00118,
                      item_width_m=obstruction_m, jaw_reach_m=JAW_REACH_M, start_rad=0.71)
    run, samples, defines = _play(plan, world)
    closed_touch, open_touch = _touch_truth(run, samples, plan)
    stopped_by_item = 0.0992 + math.asin((2 * 0.00118 + obstruction_m) / JAW_REACH_M)
    assert abs(closed_touch - stopped_by_item) < 0.005
    assert abs(open_touch - 1.6666) < 0.005
    assert run.result.status == "aborted"
    assert not defines
    reason = run.result.reason.lower()
    assert plan.joints[0] in reason
    assert any(marker in reason for marker in ("span", "false stop", "two stops")), reason
    assert not identify_claw(description, run).ok

    span_reducer = _span_reducer(plan)
    no_span = plan.replace(steps=tuple(
        step.replace(reduce=step.reduce.replace(span=None, span_tolerance=None))
        if isinstance(step, Command) and step.reduce == span_reducer else step
        for step in plan.primitives
    ))
    mutant, _, _ = _play(no_span, world)
    physical_shortfall = math.degrees(NOMINAL_SPAN_RAD - (open_touch - closed_touch))
    print(f"P5 obstruction shortened usable span {physical_shortfall:.3f}°; removing its check let the same physical run finish")
    assert physical_shortfall > 10.0
    assert mutant.status == "done"
