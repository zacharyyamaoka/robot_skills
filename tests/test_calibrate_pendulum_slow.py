"""The SLOW calibration sweeps of the CAN 11 pendulum: the plan the real joint can run (2026-12-10, first real-board trial).

Run (device-free; the same env as tests/test_commission_trace.py):

    env -u VIRTUAL_ENV MUJOCO_GL=egl PYTHONPATH=/home/bam/robot_skills/src:/home/bam/sim2real/src:/home/bam/robot_diagnostics/src:/home/bam/bam_ws/src/core/mdp/agent/actor/trajectory_generation/bam_traj_gen/src uv run --isolated --no-project --with-requirements /home/bam/robot_skills/tests/homing_proof_requirements.txt python -m pytest -q -p no:cacheprovider /home/bam/robot_skills/tests/test_calibrate_pendulum_slow.py

WHY a second plan (Milestone 2 wave 3): `CalibratePendulum` sweeps +-14 deg at 0.8 to 1.2 rad/s on a 1500 N.m/rad PD. The real
joint limit-cycles at 700 N.m/rad and oscillates at 509; it is quiet at 254.6 N.m/rad / 6.257 N.m.s/rad in moves within +-10 deg
of the bottom at <= 10 deg/s. `SlowCalibratePendulum` is the same sequence inside that envelope.

The envelope is the ruler here and is frozen: +-10 deg of the bottom, <= 10 deg/s, gain <= 254.648 N.m/rad, cap <= 4 N.m.
The twin gates were stated before the first twin run: gravity moment within 5 % of the copy's hidden value, and the fitted
friction torque at 5 deg/s within 15 % of the copy's hidden LuGre steady-state friction at that speed.
WHY friction is judged at a speed and not as "Coulomb": the twin's friction changes over a Stribeck speed of 0.3 rad/s
(17 deg/s), so below 10 deg/s there is no Coulomb plateau to read; what a slow sweep can find, and what a slow move's
feed-forward needs, is the friction torque at those speeds.
"""

from __future__ import annotations

import importlib.util
import json
import math
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
EXAMPLE = HERE.parents[0] / "examples" / "commission_pendulum_twin.py"
DEG = math.pi / 180.0
# the real joint's proven-quiet envelope (rack_2026-12-10/m2_can11_config/README.md)
LIMIT_DEG, LIMIT_DEG_S, GAIN_NM_RAD, DAMPING_NM_S_RAD, CAP_NM = 10.0, 10.0, 254.648, 6.257, 4.0
SEEDS = (10, 11, 12)
TWIN_CAP_NM = 3.0            # the twin door's own cap (examples/commission_pendulum_twin.py EFFORT_CAP_NM), under the envelope's
GRAVITY_TOLERANCE = 0.05
FRICTION_TOLERANCE = 0.15
FRICTION_AT_DEG_S = 5.0


def example():
    spec = importlib.util.spec_from_file_location("commission_pendulum_twin", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tapes(sequence):
    """(step name, trajectory) of every follow step of a sequence."""
    out = []
    for step in sequence.primitives:
        for command in getattr(step, "commands", ()) or ():
            trajectory = getattr(command, "trajectory", None)
            if trajectory is not None:
                out.append((step.name, trajectory))
    return out


# ------------------------------------------------------------------------------------------------ pure, no twin


def test_the_default_plan_is_inside_the_real_joints_envelope():
    import numpy as np

    from robot_skills.skills.calibrate.pendulum_slow import SlowCalibratePendulum

    plan = SlowCalibratePendulum()
    zero = 0.2627
    sequence = plan("can11_hinge", zero_offset_rad=zero, period_s=0.01, start_rad=1.5 * DEG)
    found = tapes(sequence)
    assert len(found) == 1 + 4 * len(plan.speeds_rad_s)          # the approach, then pre / out / back / ret per speed
    for name, tape in found:
        joint = np.asarray(tape.positions)[:, 0] + zero          # joint = board + zero (sign +1)
        assert np.max(np.abs(joint)) <= LIMIT_DEG * DEG + 1e-9, name
        assert np.max(np.abs(tape.velocities)) <= LIMIT_DEG_S * DEG + 1e-9, name
        assert np.allclose(tape.stiffness, GAIN_NM_RAD) and np.allclose(tape.damping, DAMPING_NM_S_RAD), name
        assert np.max(tape.max_effort) <= CAP_NM, name
        assert tape.velocities[0, 0] == 0.0 and tape.velocities[-1, 0] == 0.0, name     # every tape starts and ends at rest
    assert max(plan.speeds_rad_s) <= LIMIT_DEG_S * DEG and len(plan.speeds_rad_s) >= 2


def test_the_plan_is_the_same_every_time_and_is_a_joint_command_sequence():
    from robot_msgs.control import JointCommandSequence

    from robot_skills.skills.calibrate.pendulum_slow import SlowCalibratePendulum

    plan = SlowCalibratePendulum()
    one = plan("can11_hinge", zero_offset_rad=0.3, period_s=0.01, start_rad=0.02)
    two = plan("can11_hinge", zero_offset_rad=0.3, period_s=0.01, start_rad=0.02)
    assert isinstance(one, JointCommandSequence)
    assert json.dumps(one.to_dict(), sort_keys=True) == json.dumps(two.to_dict(), sort_keys=True)


def test_a_sweep_leg_cruises_at_its_speed_over_the_whole_span_and_ramps_smoothly():
    import numpy as np

    from robot_skills.skills.calibrate.pendulum_slow import SlowCalibratePendulum

    plan = SlowCalibratePendulum()
    period = 0.01
    for speed in plan.speeds_rad_s:
        tape = plan.sweep_tape("can11_hinge", +1.0, speed, period, zero_offset_rad=0.0)
        t, q, v = np.asarray(tape.t), np.asarray(tape.positions)[:, 0], np.asarray(tape.velocities)[:, 0]
        start, end = plan.cruise_window(speed)
        cruise = (t >= start - 1e-9) & (t <= end + 1e-9)
        assert np.allclose(v[cruise], speed, atol=1e-9)                       # constant speed in the window the fit reads
        span = plan.span_deg * DEG
        assert q[cruise].max() >= span - speed * period and q[cruise].min() <= -span + (plan.cruise_skip * 2 * span) + speed * period
        # the ramps are minimum-jerk blends of the speed: no step in speed anywhere, and the acceleration is bounded
        assert np.max(np.abs(np.diff(v))) <= 1.875 * speed / plan.ramp_s(speed) * period + 1e-9
        assert q[0] == pytest.approx(-(plan.span_deg + plan.run_up_deg) * DEG) and q[-1] == pytest.approx((plan.span_deg + plan.run_up_deg) * DEG)


def test_a_plan_outside_the_envelope_is_refused():
    from robot_skills.skills.calibrate.pendulum_slow import SlowCalibratePendulum

    with pytest.raises(ValueError, match="envelope"):
        SlowCalibratePendulum(span_deg=9.0, run_up_deg=1.6)                      # 10.6 deg from the bottom
    with pytest.raises(ValueError, match="envelope"):
        SlowCalibratePendulum(speeds_deg_s=(5.0, 12.0))
    with pytest.raises(ValueError, match="envelope"):
        SlowCalibratePendulum(stiffness_nm_rad=509.3)
    with pytest.raises(ValueError, match="envelope"):
        SlowCalibratePendulum(max_effort_nm=4.5)
    with pytest.raises(ValueError, match="two speeds"):
        SlowCalibratePendulum(speeds_deg_s=(5.0,))


def test_the_fit_recovers_a_hidden_bottom_shift_and_per_direction_friction_from_made_up_legs():
    """Pure: legs made from a known curve (gravity 4.4 N.m, bottom 1.2 deg off the zero, friction 0.70 one way and 0.50 the
    other, viscous 0.3) give those values back; the shift and the asymmetry are reported as ONE offset, because a +-8 deg
    sweep cannot tell them apart (sin is a line there)."""
    import numpy as np

    from robot_skills.skills.calibrate.pendulum import SweepLeg
    from robot_skills.tasks.pendulum_slow_fit import fit_slow_sweep

    gravity, shift, up, down, viscous = 4.4, 1.2 * DEG, 0.70, 0.50, 0.3
    rng = np.random.default_rng(7)
    legs = []
    for index, speed in enumerate((3 * DEG, 5 * DEG, 8 * DEG)):
        for leg, sign in (("out", 1.0), ("back", -1.0)):
            angle = np.linspace(-6 * DEG, 6 * DEG, 240)[:: int(sign)]
            torque = gravity * np.sin(angle - shift) + (up if sign > 0 else -down) + viscous * sign * speed
            torque = torque + rng.normal(0.0, 0.02, len(angle))
            legs.append(SweepLeg(index, leg, sign * speed, sign * speed, tuple(np.arange(len(angle)) * 0.01 + (0 if sign > 0 else 10)),
                                 tuple(angle), tuple(torque)))
    fit = fit_slow_sweep(tuple(legs))
    assert fit.gravity_nm == pytest.approx(gravity, rel=0.02)
    assert fit.coulomb_nm == pytest.approx((up + down) / 2, abs=0.02)
    assert fit.viscous_nm_s_rad == pytest.approx(viscous, abs=0.15)
    # the offset torque at the zero: -G sin(shift) + (up - down) / 2
    assert fit.offset_nm == pytest.approx(-gravity * math.sin(shift) + (up - down) / 2, abs=0.01)
    assert fit.coulomb_positive_nm - fit.coulomb_negative_nm == pytest.approx(2 * fit.offset_nm, abs=1e-9)   # read as asymmetry
    assert fit.bottom_shift_rad == pytest.approx(-math.asin(fit.offset_nm / fit.gravity_nm), abs=1e-9)        # or as a bottom shift
    lo, hi = fit.gravity_ci95_nm
    assert lo < gravity < hi and hi - lo < 0.5
    assert fit.friction_at(5 * DEG) == pytest.approx((up + down) / 2 + viscous * 5 * DEG, abs=0.02)


# ------------------------------------------------------------------------------------------------ the twin


def hidden_friction_nm(twin, speed_rad_s: float) -> float:
    """The copy's hidden steady-state friction torque at `speed` (LuGre: g(v) + viscous v), board torque."""
    lugre = twin.twin.friction_lugre
    g = lugre.coulomb_nm + (lugre.static_nm - lugre.coulomb_nm) * math.exp(-((speed_rad_s / lugre.stribeck_speed_rad_s) ** 2))
    return g + float(twin.twin.damping_nm_s_rad) * speed_rad_s


def sweep_copy(seed: int) -> dict:
    """Home one twin copy through its door, run the slow sweeps on it, fit; what the fit found and the hidden values."""
    from sim2real import unit_record as u

    from robot_skills.skills.calibrate.pendulum import sweep_legs
    from robot_skills.skills.calibrate.pendulum_slow import SlowCalibratePendulum
    from robot_skills.tasks.commission import _frame, _joint_angle, home_unit
    from robot_skills.tasks.pendulum_slow_fit import fit_slow_sweep

    ex = example()
    twin = ex.TwinPendulum(seed)
    try:
        homed = home_unit(twin)
        zero, sign = _frame(twin)
        plan = SlowCalibratePendulum(max_effort_nm=TWIN_CAP_NM)
        period = float(twin.hardware.period_s)
        start = _joint_angle(twin, zero, sign)
        brought_in = abs(start) > LIMIT_DEG * DEG
        if brought_in:
            # WHY (seed 12 rests 10.7 deg off the bottom after homing, held there by friction): the plan refuses a start outside
            # the envelope, as it should; the caller brings the joint in first. Here: one slow minimum-jerk move, test-side.
            from robot_msgs.control import JointCommandSequence
            from robot_msgs.control.helpers import follow

            tape = plan.transfer_tape(ex.JOINT, start, 0.0, period, zero_offset_rad=zero, joint_sign=sign)
            twin.run(JointCommandSequence(name="bring the joint to the bottom", joint_names=(ex.JOINT,),
                                          steps=tuple(follow(tape, TWIN_CAP_NM, tolerance=DEG, timeout=float(tape.t[-1]) + 3.0))))
            start = _joint_angle(twin, zero, sign)
        sequence = plan(ex.JOINT, zero_offset_rad=zero, joint_sign=sign, period_s=period, start_rad=start)
        peak = {"angle": 0.0, "speed": 0.0}

        def watch(state, *_):
            peak["angle"] = max(peak["angle"], abs(float(state.position[0]) * sign + zero))
            peak["speed"] = max(peak["speed"], abs(float(state.velocity[0])))

        run = twin.run(sequence)
        for state in run.states:
            watch(state)
        legs = sweep_legs(plan, run, ex.JOINT, zero_offset_rad=zero, joint_sign=sign, band_share=plan.band_share)
        fit = fit_slow_sweep(legs)
        hidden = twin.true_values()
        speed = FRICTION_AT_DEG_S * DEG
        return {"seed": seed, "homed": list(homed), "status": run.status, "brought_in": brought_in,
                "gravity_nm": fit.gravity_nm, "hidden_gravity_nm": hidden[u.key(ex.JOINT, u.GRAVITY_MOMENT)] * ex.STANDARD_GRAVITY,
                "nominal_gravity_nm": twin.description["params"][u.key(ex.JOINT, u.GRAVITY_MOMENT)] * ex.STANDARD_GRAVITY,
                "friction_nm": fit.friction_at(speed), "hidden_friction_nm": hidden_friction_nm(twin, speed),
                "bottom_shift_deg": math.degrees(fit.bottom_shift_rad), "peak_angle_deg": math.degrees(peak["angle"]),
                "peak_speed_deg_s": math.degrees(peak["speed"]), "effort_breaches": twin.effort_breaches,
                "fit": fit.to_dict()}
    finally:
        twin.close()


@pytest.fixture(scope="module")
def copies():
    with ProcessPoolExecutor(max_workers=len(SEEDS), mp_context=multiprocessing.get_context("spawn")) as pool:
        return list(pool.map(sweep_copy, SEEDS))


def test_the_slow_sweeps_run_to_the_end_inside_the_envelope_on_every_copy(copies):
    for copy in copies:
        assert copy["homed"][0] is True, copy["homed"]
        assert copy["status"] == "done", copy
        assert copy["peak_angle_deg"] <= LIMIT_DEG + 0.5, copy          # the joint itself, not only the plan
        assert copy["peak_speed_deg_s"] <= LIMIT_DEG_S * 1.5, copy
        assert copy["effort_breaches"] == 0


def test_the_slow_sweeps_recover_the_hidden_gravity_and_low_speed_friction(copies):
    for copy in copies:
        assert abs(copy["gravity_nm"] - copy["hidden_gravity_nm"]) <= GRAVITY_TOLERANCE * copy["hidden_gravity_nm"], copy
        assert abs(copy["friction_nm"] - copy["hidden_friction_nm"]) <= FRICTION_TOLERANCE * copy["hidden_friction_nm"], copy
        assert abs(copy["bottom_shift_deg"]) <= 0.5, copy               # homed: the fitted bottom is the homed zero


def test_the_nominal_gravity_fails_the_same_check_on_every_copy(copies):
    for copy in copies:
        assert abs(copy["nominal_gravity_nm"] - copy["hidden_gravity_nm"]) > GRAVITY_TOLERANCE * copy["hidden_gravity_nm"], copy
