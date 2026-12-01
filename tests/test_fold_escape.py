"""Recover the F08 fold on the contact twin, with the simulator as the oracle.

Use the device-free command in tests/twins.py with this lane's source path
and tests/test_fold_escape.py as the pytest target. The start and gates come
from bam_ws c9014aeb5 (bam_fivebar_recovery/tests/test_home_1111.py,
bam_fivebar_recovery/home.py, and bam_rack_twin/hardware/fivebar_home.py).
"""

from __future__ import annotations

import json
import math
from dataclasses import replace

import pytest
from twins import copy_for, open_twin

from robot_msgs.control import Command, JointCommandSequence, run_sequence
from robot_skills.skills.recover import Recover


J2, C1 = "revolute_6", "revolute_7"
HOME_ERROR_DEG = 3.0
HOME_ELBOW_DEG = 5.0
FOLD_START_MARGIN = 0.01
HANDOFF_MARGIN = 0.03


def _f08_world():
    from sim2real.hardware.fullarm_twin import FullArmContactWorld
    from sim2real.sim.homing.fullarm_plant import ArmStart

    # WHY the equivalent positive crank turn: it places the full-arm CAD hinge
    # inside its own travel. The donor camera saw the other closure branch.
    start = ArmStart("F08 post-trip fold", 62.0, -174.25 + 360.0, knee=1)
    # The F08 home button already knew both drive frames. Begin at the recorded
    # rest before unpowered gravity can move it during simulator startup.
    return FullArmContactWorld(start=start, settle_s=0.0, encoder_offset={J2: 0.0, C1: 0.0})


def _skill_type():
    from robot_skills.skills.recover.five_bar.fold_escape import FoldEscape

    return FoldEscape


def _plan(description, config, observed_start):
    skill = _skill_type().configure(description, config, None)
    return skill(description, config, None, observed_start)


def acceptance_plan():
    """Provide the plan and description for the dispatcher's byte comparison."""
    description, config = copy_for("fullarm_contact")
    with open_twin("fullarm_contact", _f08_world()) as twin:
        observed_start = twin.read().joint_state()
    return _plan(description, config, observed_start), description


@pytest.mark.parametrize(
    ("copy_name", "fits"),
    (("fullarm_contact", True), ("ur5e", False), ("pendulum", False)),
)
def test_fold_escape_fits_fivebar_only(copy_name, fits):
    skill_type = _skill_type()
    description, config = copy_for(copy_name)
    assert issubclass(skill_type, Recover)
    assert skill_type.fits(description, config, None) is fits


def test_fold_escape_is_a_reproducible_joint_plan():
    first, _ = acceptance_plan()
    second, _ = acceptance_plan()
    assert isinstance(first, JointCommandSequence)
    assert json.dumps(first.to_dict()).encode() == json.dumps(second.to_dict()).encode()


def _branch(twin):
    from bam_fb_test_rig.gravity import CraigMap
    from bam_fivebar.kinematics import Pose, fold_margins
    from bam_fivebar.recovery import branch_of, kind_of
    from sim2real.sim.homing.fullarm_home import bench_real

    # WHY use simulated link geometry: motor angles alone can close on two
    # branches. CraigMap measures the passive elbow from the actual CAD pins.
    plant = twin.backend.plant
    j2, j3, c1 = CraigMap(plant.rig).craig(plant.sim.data.qpos)
    bench = bench_real()
    pose = Pose(j2=j2, j3=j3, c1=c1, c2=0.0)  # c2 is unused by the sign calculation
    branch = kind_of(branch_of(bench, pose)).value
    return branch, math.degrees(j3), fold_margins(bench, j2, j3, c1).minimum


def _verify_f08_start(twin):
    branch, elbow_deg, margin = _branch(twin)
    print(f"F08 start: {branch}, elbow {elbow_deg:+.3f}°, fold margin {margin:.6f}")
    assert branch == "knee_flipped"
    assert elbow_deg > HOME_ELBOW_DEG and 0.0 <= margin < FOLD_START_MARGIN


def test_contact_twin_starts_on_the_f08_fold():
    with open_twin("fullarm_contact", _f08_world()) as twin:
        _verify_f08_start(twin)


def _without_limp_settle(sequence):
    """Retain the recipe except for the interval that releases the crank."""
    primitives = sequence.primitives
    release_index = None
    for index, step in enumerate(primitives):
        if not isinstance(step, Command):
            continue
        for command in step.commands:
            if command.joint != C1:
                continue
            if command.mode in ("limp", "stop") and release_index is None:
                release_index = index
            elif release_index is not None and command.mode in ("position", "move_by", "hold", "follow"):
                return replace(sequence, steps=primitives[:release_index] + primitives[index:])
    pytest.fail("expected a crank release followed by a powered walk home")


def _run_recovery(twin, sequence, home):
    from sim2real.sim.homing.plant import PlantTrip

    first_powered_crank = None

    def see_tick(tick, _state):
        nonlocal first_powered_crank
        command = tick.command
        if first_powered_crank is None and C1 in command.name:
            index = command.name.index(C1)
            if math.isfinite(command.position[index]):
                first_powered_crank = _branch(twin)

    try:
        run = run_sequence(twin, sequence, max_seconds=150.0, on_tick=see_tick)
        status = run.status
    except PlantTrip as trip:
        status = str(trip)

    truth = twin.read().truth
    assert truth is not None
    targets = dict(zip(home.joint_names, home.positions, strict=True))
    errors_deg = {
        J2: math.degrees(truth.of(J2) - targets[J2]),
        C1: math.degrees(math.remainder(truth.of(C1) - targets[C1], math.tau)),
    }
    final_branch = _branch(twin)
    print(f"{sequence.name or 'FoldEscape'}: {status}, handoff {first_powered_crank}, "
          f"truth home errors J2 {errors_deg[J2]:+.3f}°, C1 {errors_deg[C1]:+.3f}°, "
          f"final branch/elbow/fold margin {final_branch}")
    return status, first_powered_crank, errors_deg, final_branch


def _require_recovered(result):
    status, handoff, errors_deg, final_branch = result
    working_assembly = ("working", "past_straight")
    assert handoff is not None, "the walk home never powered the crank"
    branch, _, margin = handoff
    assert branch in working_assembly and margin >= HANDOFF_MARGIN, (
        f"limp settle left the crank folded at powered handoff: {branch}, fold margin {margin:.6f}"
    )
    assert status == "done", status
    assert max(map(abs, errors_deg.values())) < HOME_ERROR_DEG, errors_deg
    branch, elbow_deg, _ = final_branch
    assert branch in working_assembly and abs(elbow_deg) < HOME_ELBOW_DEG, final_branch


def test_escape_ends_at_home_on_the_true_working_branch():
    description, config = copy_for("fullarm_contact")
    with open_twin("fullarm_contact", _f08_world()) as twin:
        observed_start = twin.read().joint_state()
        sequence = _plan(description, config, observed_start)
        _require_recovered(_run_recovery(twin, sequence, config["home"]))


def test_skipping_limp_settle_fails_the_same_physical_gate():
    sequence, _ = acceptance_plan()
    mutated = _without_limp_settle(sequence)
    _, config = copy_for("fullarm_contact")
    with open_twin("fullarm_contact", _f08_world()) as twin:
        result = _run_recovery(twin, mutated, config["home"])
    with pytest.raises(AssertionError, match="crank folded at powered handoff"):
        _require_recovered(result)
