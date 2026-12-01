"""C5 device-free acceptance against two hidden 50/rev pendulum detents.

    BAM_LANE_NO_DEVICES=1 CAPMIG_DEPENDENCIES=/home/bam/worktrees/capmig/verification/wave3-base bash /tmp/capmig-run-lane /home/bam/worktrees/capmig/C5 robot_skills tests/test_detents.py

The rack twin applies a physical cogging load and direction-odd sliding
friction. The identifier sees only encoder, speed and requested effort.
The phase gate is 5% of one 7.2° period and the amplitude gate is 10%.
Deleting one direction exposes the friction ripple to the same gate.
"""

from __future__ import annotations

import importlib.util
import json
import math
from dataclasses import replace
from functools import cache
from pathlib import Path

import numpy as np
import pytest

from purity import names_in
from twins import copy_for, open_twin


CYCLES_PER_REV = 50
PERIOD_RAD = math.tau / CYCLES_PER_REV
PHASE_FRACTION_GATE = 0.05
AMPLITUDE_FRACTION_GATE = 0.10
MOVING_RAD_S = 0.01
TWIN = pytest.mark.skipif(importlib.util.find_spec("bam_rack_twin") is None, reason="requires the rack-twin runtime")


def acceptance_plan():
    """Rebuild the plan from nominal priors in each dispatcher process."""
    from robot_skills.skills.system_id.detents import detent_sweep_sequence

    rd, config = copy_for("pendulum")
    joint, = config.joints.names
    return detent_sweep_sequence(rd, config, joint), rd


def test_detent_sequence_is_pure_and_byte_identical():
    from robot_msgs.control import JointCommandSequence
    from robot_skills.skills.system_id import detents

    assert names_in(Path(detents.__file__).read_text()) == ([], [])
    first, _ = acceptance_plan()
    second, _ = acceptance_plan()
    assert isinstance(first, JointCommandSequence)
    assert first.joints == copy_for("pendulum")[1].joints.names
    assert json.dumps(first.to_dict(), separators=(",", ":")) == json.dumps(second.to_dict(), separators=(",", ":"))


class HiddenDetentLoad:
    """Apply the hidden torque in the stock rack twin's physical actuator seam."""

    def __init__(self, backend, *, phase_rad, amplitude_nm, sliding_phase_rad):
        self.backend = backend
        self.simulated = backend.simulated
        self.period_s = backend.period_s
        # The board still reports its own requested effort. The extra load
        # enters below the board at every physics step, just like rack ripple.
        servo, = backend._adapter._twins[backend.joint]
        stock_torque = servo.torque_model

        def physical_torque(requested, feedback, dt_s):
            position = feedback.position_rad
            velocity = feedback.velocity_rad_s
            detent = amplitude_nm * math.cos(CYCLES_PER_REV * (position - phase_rad))
            # WHY a direction-odd term at this order: an angle-dependent
            # sliding loss is indistinguishable from cogging on one pass.
            sliding = 0.18 * math.cos(CYCLES_PER_REV * (position - sliding_phase_rad))
            resistance = detent + sliding * math.tanh(velocity / 0.018)
            return stock_torque(requested, feedback, dt_s) - resistance

        servo.torque_model = physical_torque

    def read(self):
        return self.backend.read().replace(truth=None)

    def write(self, command, defines=None):
        return self.backend.write(command, defines)


def _record(sequence, hidden_phase, hidden_amplitude, sliding_phase):
    from robot_msgs.control import HardwareInterface, run_sequence

    _, config = copy_for("pendulum")
    with open_twin("pendulum") as rack:
        wrapped = HiddenDetentLoad(rack.backend, phase_rad=hidden_phase, amplitude_nm=hidden_amplitude,
                                   sliding_phase_rad=sliding_phase)
        with HardwareInterface(config.joints, backend=wrapped) as hw:
            return run_sequence(hw, sequence)


def _errors(phase_rad, amplitude_nm, hidden_phase_rad, hidden_amplitude_nm):
    phase_fraction = abs(math.remainder(phase_rad - hidden_phase_rad, PERIOD_RAD)) / PERIOD_RAD
    amplitude_fraction = abs(amplitude_nm - hidden_amplitude_nm) / hidden_amplitude_nm
    return phase_fraction, amplitude_fraction


def _positive_samples(run):
    return [state for state in run.states if float(state.velocity[0]) > MOVING_RAD_S]


def _one_direction_only(run):
    states = _positive_samples(run)
    times = {state.header.stamp for state in states}
    records = {
        tag: tuple(record for record in rows if record[0] in times)
        for tag, rows in run.result.records.items()
    }
    return replace(run, states=states, result=replace(run.result, records=records))


def _one_pass_projection(states):
    """Read the unknown harmonic of one physical pass using smooth drift terms."""
    position = np.array([state.position[0] for state in states])
    speed = np.array([state.velocity[0] for state in states])
    effort = np.array([state.effort[0] for state in states])
    angle = CYCLES_PER_REV * position
    baseline = np.polynomial.polynomial.polyvander(position, 3)
    design = np.column_stack((baseline, speed, np.cos(angle), np.sin(angle)))
    fit, *_ = np.linalg.lstsq(design, effort, rcond=None)
    cosine, sine = fit[-2:]
    return math.atan2(sine, cosine) / CYCLES_PER_REV, math.hypot(cosine, sine)


@pytest.fixture(scope="module", params=[
    pytest.param((1.37, 0.27, 3.17), id="world-a"),
    pytest.param((-2.22, 0.23, -0.42), id="world-b"),
])
def measured_world(request):
    return request.param


@cache
def _measured_world(hidden_phase_deg, hidden_amplitude, sliding_phase_deg):
    hidden_phase = math.radians(hidden_phase_deg)
    plan, rd = acceptance_plan()
    run = _record(plan, hidden_phase, hidden_amplitude, math.radians(sliding_phase_deg))
    assert run.status == "done", run.result.reason
    assert all(state.truth is None for state in run.states)
    return rd, run, hidden_phase, hidden_amplitude


@TWIN
def test_two_directions_recover_hidden_detent_phase_and_amplitude(measured_world):
    from robot_models.results import DetentMap
    from robot_skills.skills.system_id.detents import identify_detents

    rd, run, hidden_phase, hidden_amplitude = _measured_world(*measured_world)
    fit = identify_detents(rd, (run,))
    assert isinstance(fit, DetentMap) and fit.ok, fit
    assert fit.joint == run.states[0].name[0]
    assert fit.cycles_per_rev == CYCLES_PER_REV
    errors = _errors(fit.phase_rad, fit.amplitude_nm, hidden_phase, hidden_amplitude)
    print(f"detent hidden phase {math.degrees(hidden_phase):+.2f}°, phase error {100 * errors[0]:.4f}% of one "
          f"period; hidden amplitude {hidden_amplitude:.2f} N·m, amplitude error {100 * errors[1]:.4f}%")
    assert errors[0] <= PHASE_FRACTION_GATE
    assert errors[1] <= AMPLITUDE_FRACTION_GATE


@TWIN
def test_mutation_one_direction_exceeds_the_same_hidden_ruler(measured_world):
    from robot_skills.skills.system_id.detents import identify_detents

    rd, run, hidden_phase, hidden_amplitude = _measured_world(*measured_world)
    one_way = _one_direction_only(run)
    assert len(one_way.states) > 40
    assert any(float(state.velocity[0]) < -MOVING_RAD_S for state in run.states)
    phase, amplitude = _one_pass_projection(one_way.states)
    errors = _errors(phase, amplitude, hidden_phase, hidden_amplitude)
    print(f"one-direction mutation phase error {100 * errors[0]:.4f}% of one period; "
          f"amplitude error {100 * errors[1]:.4f}%")
    assert errors[0] > PHASE_FRACTION_GATE or errors[1] > AMPLITUDE_FRACTION_GATE

    estimate = identify_detents(rd, (one_way,))
    if estimate.ok:
        phase_error, amplitude_error = _errors(estimate.phase_rad, estimate.amplitude_nm, hidden_phase, hidden_amplitude)
        assert phase_error > PHASE_FRACTION_GATE or amplitude_error > AMPLITUDE_FRACTION_GATE
    else:
        assert estimate.detail
