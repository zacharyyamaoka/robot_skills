"""TuneGains reports the as-found controller's own stability gates (bench.as_found_gates), and says so in plain words when it keeps
an as-found that fails them (bench.kept_failing_note). Report only: the keep-vs-replace policy is Zach's call (contract §12).

The case is the CAN 11 rehearsal's (ruler A9): v1's detuned pendulum board (kp 63.66, kd 0.955) under the deployment envelope, which the
bench keeps because no gated candidate beats it by 10 %; on the given model it runs at zeta 0.16, under the 0.65 floor.
"""

from __future__ import annotations

import dataclasses
import math

import pytest

pidtuna = pytest.importorskip("pidtuna", reason="TuneGains wraps pidtuna (robot_skills[pid])")
from pidtuna import Envelope, Gains, Objective, PlantModel, Servo  # noqa: E402
from pidtuna.analytic import LoopModel, analytic_controller  # noqa: E402
from robot_skills.skills.tune_gains import bench  # noqa: E402

BOTTOM, ORIGIN, TRAVEL = 0.26, 0.263, 3.0452  # the CAN 11 deployment envelope about the bottom (ruler A9)
DETUNED = Gains.from_moteus(800.0, 12.0).scaled(0.5, 0.5)  # v1's as-found: half the deployment's kp and kd


def pendulum(loop: bool = True) -> Servo:
    """v1's given pendulum model (J 0.14, b 0.05, Coulomb 0.8, gravity 4.24 N.m) and its stated loop, at the CAN 11 origin."""
    model = PlantModel(inertia_kg_m2=0.14, viscous_nm_s_rad=0.05, coulomb_nm=0.8, gravity_sin_nm=4.24 * math.cos(BOTTOM),
                       gravity_cos_nm=-4.24 * math.sin(BOTTOM), source="given")
    model = dataclasses.replace(model, stiffness_nm_rad=model.gravity_stiffness_at(ORIGIN))
    stated = LoopModel(delay_s=0.0005, torque_bandwidth_hz=200.0, velocity_filter_hz=400.0, loop_hz=4000.0, velocity_noise_rad_s=0.0,
                       position_quantum_rad=2 * math.pi / 163840.0, torque_cap_nm=12.6, travel=TRAVEL, origin_rad=ORIGIN)
    return Servo(name="can11_hinge", gains=DETUNED, envelope=Envelope(travel_rad=TRAVEL, max_speed_rad_s=11.92, origin_rad=ORIGIN),
                 torque_limit_nm=12.6, priors=model, loop=stated if loop else None, feedforward=model.feedforward())


def test_the_detuned_as_found_fails_the_damping_floor_and_the_note_says_so():
    objective = Objective()
    gates = bench.as_found_gates(pendulum(), DETUNED, objective)
    assert gates["passes"] is False and gates["failing"] == ["damping floor"], gates
    assert gates["damping"] == pytest.approx(0.16, abs=0.01)  # (kd + b) / (2 sqrt((kp + k) J)) on the given model
    assert gates["gain_margin"] >= objective.gain_margin
    assert gates["band"] == [0.65, 1.0] and gates["min_gain_margin"] == 2.0
    note = bench.kept_failing_note("can11_hinge", gates, objective)
    assert note == "can11_hinge: kept as found although it fails the damping band (zeta 0.16 < 0.65): no gated candidate beat it by 10 %"


def test_a_controller_inside_the_gates_passes_and_gets_no_note():
    servo, objective = pendulum(), Objective()
    seed, _ = analytic_controller(servo.priors, servo.loop, objective)  # pidtuna's own pick on this model: inside every bound
    gates = bench.as_found_gates(servo, seed, objective)
    assert gates["passes"] is True and gates["failing"] == [], gates
    assert bench.kept_failing_note("can11_hinge", gates, objective) is None


def test_a_stiff_as_found_fails_the_gain_margin_and_an_overdamped_one_the_ceiling():
    servo, objective = pendulum(), Objective()
    stiff = Gains(kp=60000.0, kd=150.0)  # far past where the stated loop's delay and filters ring
    gates = bench.as_found_gates(servo, stiff, objective)
    assert "gain margin" in gates["failing"] and gates["gain_margin"] < objective.gain_margin, gates
    assert "the gain margin (" in bench.kept_failing_note("can11_hinge", gates, objective)
    sluggish = Gains(kp=20.0, kd=40.0)
    gates = bench.as_found_gates(servo, sluggish, objective)
    assert gates["failing"] == ["damping ceiling"], gates


def test_without_a_stated_loop_only_the_damping_is_judged():
    gates = bench.as_found_gates(pendulum(loop=False), DETUNED, Objective())
    assert gates["gain_margin"] is None and gates["gain_margin_judged"] is False
    assert gates["failing"] == ["damping floor"]
