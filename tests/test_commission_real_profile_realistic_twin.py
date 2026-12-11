"""The whole REAL_CAN11 bring-up, cold -> READY, on the REALISTIC CAN 11 twin (sim2real PEP 0004 `ripple_noise`).

Run (device-free; hardware off is fine):

    env -u VIRTUAL_ENV MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 BAM_LANE_NO_DEVICES=1 \
      PYTHONPATH=<bam_rack_twin at bam_dev_pkgs origin/main>:<its moteus_servo/src>:/home/bam/robot_skills/src:/home/bam/sim2real/src:\
/home/bam/robot_bt/src:/home/bam/robot_msgs/src:/home/bam/robot_diagnostics/src:/home/bam/dataclass_values/src:/home/bam/robot_trajectories/src \
      /usr/bin/python3 -I /home/bam/arm_motion_bench/scripts/no_device_run.py -- \
      /home/bam/bam_ws/src/dev/bam_rack_twin/.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_commission_real_profile_realistic_twin.py

WHY (Zach, 2026-12-10: "make sure you are achiving everything perflect in sim first before you start doing it in reality"):
wave 5 showed the real joint carries a rotor-locked k = 5 torque ripple that the twin of record lacks, and proved the ripple-aware
FIT on replays of real commands. Before the next real step (a ripple-aware recalibration of CAN 11) the WHOLE bring-up the real door
runs (centre probe, homing sweep, slow calibration, verify, warm restart) must pass every gate on that realistic plant.

The realistic plant per copy (each copy = one of the six real runs): the twin of record + that run's measured k = 5 ripple
(amplitude and phase, PEP 0004 `ripple_of`) + the measured torque-reading noise (white, per read); hidden gravity spread
0.92-1.08 of record; hidden zero and viscous from the example's per-seed draw; a start inside the friction band.
PLANT CHANGE (2026-12-11, after wave 6's run, named in the hand-off): the friction is now the real joint's MEASURED curve (sim2real
PEP 0004 `ripple_noise_friction`, `with_measured_friction`: 0.7565 / 0.7417 / 0.7195 N.m at 3 / 5 / 8 deg/s, weakening with speed),
hidden per copy at FRICTION_SCALES (about +-10 %), in place of the twin of record's LuGre (0.60 rising to 0.75 above 17 deg/s),
which the real joint does not have. Gates unchanged; one Coulomb gate added (below).

The gates, stated before the run (frozen; this file is the ruler):
- every copy reaches READY cold with HomePendulum, IdentifyPendulum, VerifyPendulum, every command inside the real envelope
  (stiffness <= 254.648 N.m/rad, speed <= 10 deg/s, cap <= 4 N.m, targets within 10.5 deg, joint within 11 deg);
- zero within 0.1 deg, gravity within 2 %, Coulomb within 10 % of the hidden values (ruler v2's gates);
- the verify step's own verdict: worst hold <= 0.1 deg, worst tracking <= 0.25 deg;
- a warm restart sends zero commands.
"""

from __future__ import annotations

import dataclasses
import json
import math
import multiprocessing
import os
import re
from concurrent.futures import ProcessPoolExecutor

import pytest

from test_commission_real_profile import CAP_NM, COLD, GAIN_NM_RAD, JOINT_LIMIT_DEG, LIMIT_DEG, LIMIT_DEG_S, TARGET_SLACK_DEG, Watching, example

DEG = math.pi / 180.0
GRAVITY_SCALES = (0.92, 1.06, 0.97, 1.03, 0.95, 1.08)       # sim2real PEP 0004's realistic copies' spread (test_calibrate_pendulum_ripple)
STARTS_DEG = (7.5, -9.0, 2.0, -4.0, 5.0, -6.5)               # inside the real friction band (+-10.9 deg)
FRICTION_SCALES = (0.92, 1.07, 0.95, 1.10, 0.90, 1.04)       # hidden friction around the measured curve, about +-10 %
SEED0 = 40
ZERO_GATE_DEG, GRAVITY_GATE, COULOMB_GATE, HOLD_GATE_DEG, TRACK_GATE_DEG = 0.1, 0.02, 0.10, 0.1, 0.25


class NoisyReading:
    """The door's hardware with the board's torque reading noise added on every read (PEP 0004: 0.0542 N.m, white)."""

    def __init__(self, inner, sigma_nm: float, seed: int):
        import numpy as np

        self.inner, self.sigma = inner, float(sigma_nm)
        self.rng = np.random.default_rng(seed)

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def read(self):
        import numpy as np

        state = self.inner.read()
        effort = np.asarray(state.effort, dtype=float) + self.rng.normal(0.0, self.sigma, size=len(state.effort))
        return dataclasses.replace(state, effort=effort)

    def write(self, command, defines=None):
        return self.inner.write(command, defines)


def copy_run(copy: int) -> dict:
    from sim2real import unit_record as u
    from sim2real.hardware import pendulum_gravity_spread as spread

    from robot_skills.tasks.commission import REAL_CAN11, commission

    data = spread.load()
    ex = example()
    record_twin, original = ex.twin_of_record, ex.hidden_values
    ripple = spread.ripple_of(data["measured"], data["real_runs"][copy])
    ex.twin_of_record = lambda: spread.with_measured_friction(dataclasses.replace(record_twin(), torque_ripple=ripple))
    ex.hidden_values = lambda s: dataclasses.replace(original(s), start_rad=STARTS_DEG[copy] * DEG,
                                                      reboot_start_rad=STARTS_DEG[copy] * DEG, gravity_scale=GRAVITY_SCALES[copy],
                                                      friction_scale=FRICTION_SCALES[copy])
    twin = ex.TwinPendulum(SEED0 + copy)
    twin.bring_up = REAL_CAN11
    watching = Watching(NoisyReading(twin.hardware, data["measured"]["reading_noise_nm"], seed=2000 + copy), twin)
    twin.hardware = watching
    try:
        assert twin.twin.torque_ripple == ripple
        cold = commission(twin)
        out = {"copy": copy, "ready": cold["ready"] is True, "actions": cold["actions"], "worst": dict(watching.worst),
               "ripple_amplitude_nm": math.hypot(ripple.cos_nm[0], ripple.sin_nm[0])}
        state = u.read_state(twin.calibration_folder, twin.unit, twin.description_hash, now=twin.now(), boot_id_now=twin.boot_id)
        hidden = twin.true_values()
        if state.homed:
            zero = state.homed_record.joints[0].zero_offset_rad
            out["zero_error_deg"] = math.degrees(ex.wrap(zero - hidden[u.key(ex.JOINT, u.ENCODER_ZERO_OFFSET)]))
        if state.calibrated:
            values = state.calibration_record.values
            speeds = tuple(REAL_CAN11.calibrate.speeds_deg_s)
            sweep_coulomb = spread.coulomb_at_sweep_speeds(twin.twin, speeds)
            got_coulomb = values[u.key(ex.JOINT, u.COULOMB_FRICTION)].value
            out["coulomb_at_sweep_error"] = (got_coulomb - sweep_coulomb) / sweep_coulomb
            out["coulomb_found_nm"], out["coulomb_hidden_at_sweep_nm"] = got_coulomb, sweep_coulomb
            for name, key in (("gravity", u.GRAVITY_MOMENT), ("coulomb", u.COULOMB_FRICTION)):
                got, true = values[u.key(ex.JOINT, key)].value, hidden[u.key(ex.JOINT, key)]
                out[f"{name}_error"] = (got - true) / true
        said = [s for s in cold.get("said", []) if s.startswith("VerifyPendulum:")]
        out["verify_said"] = said[-1] if said else None
        if said:
            hold = re.search(r"worst hold ([0-9.]+) deg", said[-1])
            track = re.search(r"worst tracking ([0-9.]+) deg", said[-1])
            out["hold_deg"] = float(hold.group(1)) if hold else None
            out["track_deg"] = float(track.group(1)) if track else None
        twin.warm_restart()
        writes = twin.writes
        warm = commission(twin)
        out["warm_ready"], out["warm_actions"], out["warm_writes"] = warm["ready"] is True, warm["actions"], twin.writes - writes
        return out
    finally:
        twin.close()


@pytest.fixture(scope="module")
def copies():
    pytest.importorskip("bam_rack_twin")
    pytest.importorskip("sim2real.hardware.pendulum_gravity_spread")
    with ProcessPoolExecutor(max_workers=len(GRAVITY_SCALES), mp_context=multiprocessing.get_context("spawn")) as pool:
        out = list(pool.map(copy_run, range(len(GRAVITY_SCALES))))
    dump = os.environ.get("REALISTIC_BRINGUP_JSON")
    if dump:
        with open(dump, "w") as handle:
            json.dump(out, handle, indent=1, default=str)
    return out


def test_every_copy_reaches_ready_cold_with_the_three_actions(copies):
    for copy in copies:
        assert copy["ready"] and copy["actions"] == COLD, copy


def test_every_command_and_the_joint_stay_inside_the_real_envelope(copies):
    for copy in copies:
        worst = copy["worst"]
        assert worst["stiffness"] <= GAIN_NM_RAD + 1e-6 and worst["speed"] <= LIMIT_DEG_S + 1e-6 and worst["cap"] <= CAP_NM + 1e-9, copy
        assert worst["target_deg"] <= LIMIT_DEG + TARGET_SLACK_DEG and worst["joint_deg"] <= JOINT_LIMIT_DEG, copy


def test_zero_and_gravity_meet_ruler_v2s_gates(copies):
    for copy in copies:
        assert abs(copy["zero_error_deg"]) <= ZERO_GATE_DEG, copy
        assert abs(copy["gravity_error"]) <= GRAVITY_GATE, copy


@pytest.mark.xfail(strict=True, reason=(
    "RULER CHANGE (2026-12-11, after the first run, named in the hand-off): the hidden 'Coulomb' of the twin of record is its LuGre "
    "coulomb_nm 0.750 N.m, but its static_nm is 0.600 with a Stribeck speed of 0.3 rad/s (17 deg/s), so friction rises from 0.60 "
    "toward 0.75 only above the real envelope's 10 deg/s. The slow fit reads the 0.59 the joint actually meets: -21 % on every copy, "
    "the same with no ripple and no noise (0.0 % zero / gravity error there), so it is not the ripple. Which friction a slow "
    "bring-up should be graded against (the asymptote it cannot excite, or the friction inside its envelope) is open; this stays "
    "strict so it fails loudly the day it starts passing."))
def test_coulomb_meets_ruler_v2s_gate(copies):
    for copy in copies:
        assert abs(copy["coulomb_error"]) <= COULOMB_GATE, copy


def test_the_verify_verdict_holds_and_tracks_within_the_gates(copies):
    for copy in copies:
        assert copy["hold_deg"] is not None and copy["hold_deg"] <= HOLD_GATE_DEG, copy
        assert copy["track_deg"] is not None and copy["track_deg"] <= TRACK_GATE_DEG, copy
        assert "NOT at rest" not in (copy["verify_said"] or ""), copy


def test_a_warm_restart_sends_no_command(copies):
    for copy in copies:
        assert copy["warm_ready"] and copy["warm_actions"] == [] and copy["warm_writes"] == 0, copy


def test_coulomb_meets_ruler_v2s_gate_against_the_friction_the_sweeps_meet(copies):
    """ADDED 2026-12-11, before any code change: the record's Coulomb within 10 % of the HIDDEN twin's friction line at the
    bring-up's own sweep speeds (sim2real `coulomb_at_sweep_speeds`: what the record and the feed-forward use, inside the
    envelope), not the LuGre asymptote the envelope cannot excite (the strict xfail above). Same 10 % as ruler v2."""
    for copy in copies:
        assert abs(copy["coulomb_at_sweep_error"]) <= COULOMB_GATE, copy
