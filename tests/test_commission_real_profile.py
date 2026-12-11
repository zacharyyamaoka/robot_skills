"""The CommissionPendulum bring-up INSIDE the real CAN 11 joint's envelope (`REAL_CAN11`): same tree, real-safe steps.

Run (device-free; the same env as tests/test_commission_trace.py):

    env -u VIRTUAL_ENV MUJOCO_GL=egl PYTHONPATH=/home/bam/robot_skills/src:/home/bam/sim2real/src:/home/bam/robot_diagnostics/src:/home/bam/bam_ws/src/core/mdp/agent/actor/trajectory_generation/bam_traj_gen/src uv run --isolated --no-project --with-requirements /home/bam/robot_skills/tests/homing_proof_requirements.txt python -m pytest -q -p no:cacheprovider /home/bam/robot_skills/tests/test_commission_real_profile.py

WHY (Milestone 2 wave 4, 2026-12-11): the landed tree homes with releases from 20 and 28 deg, sweeps +-14 deg at up to 1.2 rad/s
on a 1500 N.m/rad PD and verifies at 1500 N.m/rad. The real CAN 11 joint limit-cycles at 700 N.m/rad and oscillates at 509; it
was proven quiet at 254.6 N.m/rad / 6.257 N.m.s/rad within +-10 deg of the bottom at <= 10 deg/s (2026-12-10 gain ladder), and
with gravity + plan-speed friction feed-forward it holds within 0.06 deg there (wave 3). A door that sets
`bring_up = REAL_CAN11` gets a bring-up made only of steps inside that envelope.

The gates, stated before the code (frozen; this file is the ruler):
- every command the bring-up sends, homing included, is inside the envelope: commanded stiffness <= 254.648 N.m/rad, commanded
  speed <= 10 deg/s, cap <= 4 N.m; every position target within 10.5 deg of the true bottom (10 deg + a homing probe's
  estimate error), and the joint itself never more than 11 deg from it;
- a cold start reaches READY with the same three actions as the landed tree; the homed zero within 0.1 deg of the hidden one;
  gravity within 5 % of the hidden value; the record holds gravity and Coulomb only (no viscous: wave 3's decision);
- the verify step's own verdict passes the ruler's gates (hold 0.1 deg, track 0.25 deg), read from `commission()`'s
  `said` (every action's own words, in order);
- a warm restart sends zero commands; and the check can fail: the same verify with the friction feed-forward off misses 0.1 deg
  on a copy whose friction is high.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import math
import multiprocessing
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
EXAMPLE = HERE.parents[0] / "examples" / "commission_pendulum_twin.py"
DEG = math.pi / 180.0
COLD = ["HomePendulum", "IdentifyPendulum", "VerifyPendulum"]
LIMIT_DEG, LIMIT_DEG_S, GAIN_NM_RAD, CAP_NM = 10.0, 10.0, 254.648, 4.0
TARGET_SLACK_DEG = 0.5      # a homing probe's estimate of the bottom is a nominal-gravity guess, off by up to this
JOINT_LIMIT_DEG = 11.0
ZERO_GATE_DEG = 0.1
GRAVITY_TOLERANCE = 0.05
# starts inside the real joint's friction band (asin(0.78 / 4.135) = 10.9 deg): where a limp joint can rest
STARTS_DEG = {20: 7.5, 21: -9.0, 22: 2.0}


def example():
    spec = importlib.util.spec_from_file_location("commission_pendulum_twin", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Watching:
    """The door's hardware, every command written looked at (what the bring-up SENT, before the twin follows it)."""

    def __init__(self, inner, twin):
        self.inner, self.twin = inner, twin
        self.worst = {"stiffness": 0.0, "speed": 0.0, "cap": 0.0, "target_deg": 0.0, "joint_deg": 0.0}

    @property
    def period_s(self):
        return self.inner.period_s

    @property
    def joint_names(self):
        return self.inner.joint_names

    @property
    def simulated(self):
        return True

    def read(self):
        state = self.inner.read()
        true = float(state.position[0]) + self.twin.zero        # the twin's joint angle from its true bottom
        self.worst["joint_deg"] = max(self.worst["joint_deg"], abs(math.degrees(true)))
        return state

    def write(self, command, defines=None):
        def first(name):
            values = getattr(command, name, None)
            if values is None or len(values) == 0:
                return math.nan
            return float(values[0])

        for name, key in (("stiffness", "stiffness"), ("max_effort", "cap")):
            value = first(name)
            if math.isfinite(value):
                self.worst[key] = max(self.worst[key], value)
        speed = first("velocity")
        if math.isfinite(speed):
            self.worst["speed"] = max(self.worst["speed"], abs(math.degrees(speed)))
        position = first("position")
        if math.isfinite(position):
            self.worst["target_deg"] = max(self.worst["target_deg"], abs(math.degrees(position + self.twin.zero)))
        return self.inner.write(command, defines)


def copy_run(seed: int) -> dict:
    """Cold start then warm restart of one twin copy with `bring_up = REAL_CAN11`, its start inside the friction band."""
    from sim2real import unit_record as u

    from robot_skills.tasks.commission import REAL_CAN11, commission

    ex = example()
    original = ex.hidden_values

    def near_the_bottom(s):
        values = original(s)
        return dataclasses.replace(values, start_rad=STARTS_DEG[seed] * DEG, reboot_start_rad=STARTS_DEG[seed] * DEG)

    ex.hidden_values = near_the_bottom
    twin = ex.TwinPendulum(seed)
    twin.bring_up = REAL_CAN11
    watching = Watching(twin.hardware, twin)
    twin.hardware = watching
    try:
        cold = commission(twin)
        worst = dict(watching.worst)
        state = u.read_state(twin.calibration_folder, twin.unit, twin.description_hash, now=twin.now(), boot_id_now=twin.boot_id)
        hidden = twin.true_values()
        out = {"seed": seed, "cold": cold, "worst": worst, "homed": state.homed, "calibrated": state.calibrated}
        if state.homed:
            zero = state.homed_record.joints[0].zero_offset_rad
            out["zero_error_deg"] = math.degrees(ex.wrap(zero - hidden[u.key(ex.JOINT, u.ENCODER_ZERO_OFFSET)]))
        if state.calibrated:
            values = state.calibration_record.values
            out["recorded"] = sorted(values)
            got = values[u.key(ex.JOINT, u.GRAVITY_MOMENT)].value
            true = hidden[u.key(ex.JOINT, u.GRAVITY_MOMENT)]
            out["gravity_error"] = (got - true) / true
        twin.warm_restart()
        writes = twin.writes
        warm = commission(twin)
        out["warm"], out["warm_writes"] = warm, twin.writes - writes
        return out
    finally:
        twin.close()


@pytest.fixture(scope="module")
def copies():
    with ProcessPoolExecutor(max_workers=len(STARTS_DEG), mp_context=multiprocessing.get_context("spawn")) as pool:
        return list(pool.map(copy_run, sorted(STARTS_DEG)))


# ------------------------------------------------------------------------------------------------ pure, no twin


def test_the_real_profile_is_made_of_steps_inside_the_envelope():
    from robot_skills.tasks.commission import REAL_CAN11, TWIN

    real = REAL_CAN11
    assert real is not TWIN
    assert real.home.agree_deg is None and real.home.bottom_reads_rad is None          # no releases, no define
    assert real.home.sweep_deg + TARGET_SLACK_DEG <= LIMIT_DEG + 1e-9
    assert real.home.speed_deg_s <= LIMIT_DEG_S and real.home.move_speed_deg_s <= LIMIT_DEG_S
    assert real.centre is not None and real.centre.probe_deg <= 2.0
    assert real.calibrate.stiffness_nm_rad <= GAIN_NM_RAD + 1e-9 and real.calibrate.max_effort_nm <= CAP_NM
    verify = real.verify
    assert verify.stiffness_nm_rad <= GAIN_NM_RAD + 1e-9 and verify.max_effort_nm <= CAP_NM
    assert max(abs(t) for t in verify.targets_deg) <= LIMIT_DEG
    assert real.friction_feedforward is True


def test_the_twin_default_is_unchanged():
    """A door without `bring_up` gets the landed tree's steps (ruler v2 scores those)."""
    from robot_skills.skills.calibrate.pendulum import CalibratePendulum
    from robot_skills.skills.calibrate.pendulum_verify import VerifyPendulum
    from robot_skills.tasks.commission import TWIN, bring_up_of

    assert bring_up_of(object()) is TWIN
    assert TWIN.centre is None and TWIN.friction_feedforward is False and TWIN.slow_fit is False
    assert TWIN.calibrate == CalibratePendulum() and TWIN.verify == VerifyPendulum()


def test_the_centre_probe_estimates_the_bottom_from_the_mean_of_up_and_down():
    """Pure: a probe run made up from a known curve (bottom 6 deg below the rest, gravity 4.2, friction 0.8) gives the bottom
    back within the nominal-gravity error."""
    from types import SimpleNamespace

    import numpy as np

    from robot_skills.skills.home.pendulum_centre import CENTRE_DOWN, CENTRE_UP, CentrePendulum

    centre = CentrePendulum()
    rest, bottom, gravity, friction = 0.30, 0.30 - 6 * DEG, 4.2, 0.8
    states, steps, t = [], [], 0.0
    for name, direction in ((CENTRE_UP, 1.0), (CENTRE_DOWN, -1.0)):
        steps.append((t, name))
        for q in np.linspace(rest - direction * centre.probe_deg * DEG, rest + direction * centre.probe_deg * DEG, 300):
            torque = gravity * math.sin(q - bottom) + direction * friction
            states.append(SimpleNamespace(name=("j",), position=[q], velocity=[direction * 0.02], effort=[torque],
                                          header=SimpleNamespace(stamp=t)))
            t += 0.01
    steps.append((t, "centre return"))
    states.append(SimpleNamespace(name=("j",), position=[rest], velocity=[0.0], effort=[0.0], header=SimpleNamespace(stamp=t)))
    run = SimpleNamespace(status="done", states=states, steps=steps)
    found = centre.estimate(run, "j", gravity_nm=gravity * 1.1)        # nominal gravity 10 % high
    assert found.ok, found.reason
    assert math.degrees(abs(found.bottom_rad - bottom)) < 0.7
    assert math.degrees(abs(found.rest_rad - rest)) < 0.05


def test_verify_can_judge_settled_on_position_spread():
    """The real board's per-tick speed is noise of sigma 0.33 deg/s (homing WHY): a joint dead still on position must read
    settled with `settle_measure="position"`, and a creeping one must not."""
    from types import SimpleNamespace

    import numpy as np

    from robot_skills.skills.calibrate.pendulum_verify import APPROACH, VerifyPendulum

    verify = VerifyPendulum(targets_deg=(0.0,), settle_measure="position", hold_window_s=1.0, dwell_s=2.0)
    rng = np.random.default_rng(3)

    def run_with(creep_rad_s):
        states = []
        for i in range(400):
            t = i * 0.01
            states.append(SimpleNamespace(name=("j",), position=[creep_rad_s * t], velocity=[float(rng.normal(0.0, 0.33 * DEG))],
                                          effort=[0.0], header=SimpleNamespace(stamp=t)))
        return SimpleNamespace(status="done", states=states, steps=[(0.0, f"{APPROACH} 0")])

    still = verify.judge(run_with(0.0), "j", zero_offset_rad=0.0)
    assert still.settled, still.reason
    assert not VerifyPendulum(targets_deg=(0.0,), hold_window_s=1.0, dwell_s=2.0).judge(run_with(0.0), "j", zero_offset_rad=0.0).settled
    assert not verify.judge(run_with(0.02), "j", zero_offset_rad=0.0).settled


# ------------------------------------------------------------------------------------------------ the twin


def test_a_cold_start_reaches_ready_with_the_same_three_actions(copies):
    for copy in copies:
        assert copy["cold"]["ready"] is True, copy
        assert copy["cold"]["actions"] == COLD, copy


def test_every_command_and_the_joint_stay_inside_the_envelope(copies):
    for copy in copies:
        worst = copy["worst"]
        assert worst["stiffness"] <= GAIN_NM_RAD + 1e-6, copy
        assert worst["speed"] <= LIMIT_DEG_S + 1e-6, copy
        assert worst["cap"] <= CAP_NM + 1e-9, copy
        assert worst["target_deg"] <= LIMIT_DEG + TARGET_SLACK_DEG, copy
        assert worst["joint_deg"] <= JOINT_LIMIT_DEG, copy


def test_the_zero_and_gravity_are_found_and_the_record_holds_gravity_and_coulomb_only(copies):
    for copy in copies:
        assert copy["homed"] and copy["calibrated"], copy
        assert abs(copy["zero_error_deg"]) <= ZERO_GATE_DEG, copy
        assert abs(copy["gravity_error"]) <= GRAVITY_TOLERANCE, copy
        assert copy["recorded"] == ["can11_hinge.coulomb_friction", "can11_hinge.gravity_moment"], copy


def test_the_verify_verdict_meets_the_rulers_gates(copies):
    for copy in copies:
        [reason] = [said for said in copy["cold"]["said"] if said.startswith("VerifyPendulum:")]
        hold = float(re.search(r"worst hold ([0-9.]+) deg", reason).group(1))
        track = float(re.search(r"worst tracking ([0-9.]+) deg", reason).group(1))
        assert hold <= 0.1 and track <= 0.25 and "NOT at rest" not in reason, reason


def test_a_warm_restart_sends_no_command(copies):
    for copy in copies:
        assert copy["warm"]["ready"] is True and copy["warm"]["actions"] == [], copy
        assert copy["warm_writes"] == 0, copy


def test_verify_without_friction_feedforward_misses_the_hold_gate():
    """It can fail: on a homed and calibrated copy whose friction is high, the real profile's verify with the friction term
    dropped stops short of its targets by more than 0.1 deg (friction / stiffness: about 0.8 / 254.6 = 0.18 deg)."""
    from robot_skills.tasks.commission import REAL_CAN11, commission, verify_unit

    ex = example()
    original = ex.hidden_values
    ex.hidden_values = lambda s: dataclasses.replace(original(s), start_rad=2.0 * DEG, friction_scale=1.3)
    twin = ex.TwinPendulum(23)
    twin.bring_up = REAL_CAN11
    try:
        assert commission(twin)["ready"] is True
        twin.bring_up = dataclasses.replace(REAL_CAN11, friction_feedforward=False)
        ok, reason = verify_unit(twin)
        assert not ok, reason
        assert "worst hold" in reason
    finally:
        twin.close()
