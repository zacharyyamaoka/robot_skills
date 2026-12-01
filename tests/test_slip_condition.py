"""Device-free P7 ruler for an item slipping in the claw during a lift.

    CAPMIG_DEPENDENCIES=/home/bam/worktrees/capmig/verification/wave3-base BAM_LANE_NO_DEVICES=1 bash /tmp/capmig-run-lane /home/bam/worktrees/capmig/P7 robot_skills tests/test_slip_condition.py

The stock claw twin is one hinge and one item contact plane. During the
monitored lift window the fixture moves that surface to represent a narrower
section of the same item entering the jaws. The hinge is free to respond to
contact and gripping effort. The guard sees encoder samples alone.
"""

from __future__ import annotations

import importlib.util
import json
import math
import random
from pathlib import Path
from types import SimpleNamespace

import pytest

from purity import names_in
from twins import copy_for, open_twin


# The donor's 0.6 mm total-close check is about 0.011 rad near the fixture's grasp.
THRESHOLD_RAD = 0.011
SEATING_S = 0.45
LIFT_S = 0.30
twin = pytest.mark.skipif(importlib.util.find_spec("mujoco") is None, reason="the claw twin uses MuJoCo")


def _guard(description, config, joint):
    from robot_skills.skills.conditions.slip import slip_watch

    return slip_watch(description, config, joint=joint, parameters={"slip_threshold_rad": THRESHOLD_RAD})


def _plan(joint, guards):
    from robot_msgs.control import JointCommand, JointCommandSequence
    from robot_msgs.control.primitives import Command, Condition, Delay, Elapsed

    return JointCommandSequence(name="lift while gripping", joint_names=(joint,), steps=(
        Command((JointCommand.effort(joint, -0.20, max_effort=0.20),)),
        Delay(SEATING_S),
        Condition((Elapsed(duration=LIFT_S),), fail=guards, name="monitored lift"),
    ))


def acceptance_plan():
    """Nominal guarded plan for the dispatcher's separate-process comparison."""
    description, config = copy_for("claw")
    joint, = config.joints.names
    return _plan(joint, (_guard(description, config, joint),)), description


def test_slip_watch_is_a_pure_named_stock_drift_guard():
    from robot_msgs.control.primitives import Drift, FailWhen
    from robot_skills.skills.conditions import slip

    description, config = copy_for("claw")
    joint, = config.joints.names
    guard = _guard(description, config, joint)
    assert isinstance(guard, FailWhen)
    assert isinstance(guard.predicate, Drift)
    assert guard.predicate.joint == joint
    assert guard.predicate.max == pytest.approx(THRESHOLD_RAD)
    assert "slip" in guard.reason.casefold()
    repeated = _guard(description, config, joint)
    assert json.dumps(guard.to_dict(), sort_keys=True) == json.dumps(repeated.to_dict(), sort_keys=True)
    assert names_in(Path(slip.__file__).read_text()) == ([], [])


def _run(seed, slip_multiple, *, remove_guard=False):
    from robot_msgs.control import run_sequence
    from sim2real.hardware.claw_twin import ClawWorld

    plan, _ = acceptance_plan()
    if remove_guard:
        plan = plan.replace(steps=(*plan.primitives[:-1], plan.primitives[-1].replace(fail=())))
    rng = random.Random(seed)
    world = ClawWorld(closed_stop_rad=rng.uniform(-0.04, 0.04), pad_offset_m=rng.uniform(0.001, 0.003),
                      item_width_m=rng.uniform(0.016, 0.027), start_rad=0.66,
                      encoder_offset_rad=rng.uniform(-0.11, 0.11))
    shift_at = rng.randint(7, 14)
    lift_positions = []
    with open_twin("claw", world) as hw:
        backend = hw.backend
        model, data = backend.model, backend.data
        plane, tip = model.geom("item"), model.geom("tip")

        def on_tick(tick, _state):
            if not lift_positions and tick.log.get("step") != "monitored lift":
                return
            lift_positions.append(float(data.qpos[0]))
            if len(lift_positions) in (1, shift_at):
                assert any({contact.geom1, contact.geom2} == {tip.id, plane.id} for contact in data.contact)
                assert data.qfrc_constraint[0] > 0.10, "the claw must be pressing on the item"
            if len(lift_positions) == shift_at:
                surface_angle = world.contact_angle_rad - world.closed_stop_rad
                after = surface_angle - slip_multiple * THRESHOLD_RAD
                # WHY move the obstruction instead of the encoder: latency must include the actual jaw response.
                plane.pos[1] += world.jaw_reach_m * (math.sin(after) - math.sin(surface_angle))

        sensor_only = SimpleNamespace(joint_names=hw.joint_names, simulated=True, period_s=hw.period_s,
                                      read=lambda: hw.read().replace(truth=None), write=hw.write)
        run = run_sequence(sensor_only, plan, on_tick=on_tick)
    assert len(lift_positions) >= shift_at
    assert all(state.truth is None for state in run.states)
    return run, lift_positions, shift_at - 1


def _drift_after_shift(positions, shift_index):
    return tuple(positions[shift_index] - position for position in positions[shift_index:])


@twin
def test_double_threshold_slip_is_named_within_three_ticks():
    run, positions, shift_index = _run(204, 2.0)
    physical_drift = _drift_after_shift(positions, shift_index)
    observed_crossing = next((index for index, drift in enumerate(physical_drift) if drift > THRESHOLD_RAD), None)
    elapsed_ticks = len(physical_drift) - 1
    print(f"Double slip: threshold crossed at tick {observed_crossing}; result {run.result.status} at tick {elapsed_ticks}; "
          f"largest physical drift {math.degrees(max(physical_drift)):.5f}°")
    assert observed_crossing is not None
    assert run.result.status == "aborted" and "slip" in run.result.reason.casefold()
    assert elapsed_ticks <= 3


@twin
def test_half_threshold_slip_finishes_the_lift():
    run, positions, shift_index = _run(204, 0.5)
    physical_drift = _drift_after_shift(positions, shift_index)
    print(f"Half slip: physical drift {max(physical_drift) / THRESHOLD_RAD:.4f} × threshold; {run.status}")
    assert physical_drift[-1] == pytest.approx(0.5 * THRESHOLD_RAD, rel=0.10)
    assert max(physical_drift) < THRESHOLD_RAD
    assert run.status == "done"


@twin
def test_ten_clean_lifts_have_zero_false_aborts():
    aborts = 0
    maximum_deg = 0.0
    for seed in range(210, 220):
        run, positions, _ = _run(seed, 0.0)
        aborts += run.status != "done"
        maximum_deg = max(maximum_deg, math.degrees(max(positions) - min(positions)))
    print(f"Clean lifts: {aborts}/10 false aborts; maximum physical drift {maximum_deg:.6f}°")
    assert aborts == 0
    assert maximum_deg < math.degrees(THRESHOLD_RAD)


@twin
def test_guard_removal_finishes_despite_the_same_physical_slip():
    run, positions, shift_index = _run(204, 2.0, remove_guard=True)
    physical_drift = _drift_after_shift(positions, shift_index)
    print(f"Guard removal: {physical_drift[-1] / THRESHOLD_RAD:.4f} × threshold at completion; {run.status}")
    assert physical_drift[-1] == pytest.approx(2.0 * THRESHOLD_RAD, rel=0.10)
    assert run.status == "done"
