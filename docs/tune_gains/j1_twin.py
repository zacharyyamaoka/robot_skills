#!/usr/bin/env python3
"""J1's twin for TuneGains (bam_fb_v2 pan joint, CAN 11): the joint, its board loop and the park-return ring test, in pidtuna terms.

    uv run --project /home/bam/bam_ws/src/core/robot_skills --extra pid python /home/bam/bam_ws/src/core/robot_skills/docs/tune_gains/j1_twin.py

Every number is J1's record, a datasheet or the board's flash, cited beside it. Three are ASSUMED (no measurement exists) and say so:
the split of the drivetrain's Coulomb friction between the rotor and the output, the gear mesh damping, and the gravity preload of the
gear teeth at the park. The ring test is the park hold after a return at a chosen peak speed, logged at the board's rate so the
114 Hz line is visible, and decimated to 50 Hz for the real arm's trace detector.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, replace

import numpy as np

from pidtuna.analytic import LoopModel
from pidtuna.plants.servo_sim import Truth, simulate
from pidtuna.types import Controller, Envelope, Feedforward, Gains, PlantModel, Servo, Tape

ARCMIN = math.radians(1.0 / 60.0)

# ---- the board (CAN 11 flash: /archive/datasets/bam_rig/rack_2026-11-13/config_backups/can11-20261114T010551Z-before.cfg)
BOARD_KP_NM_RAD = 200.0 / math.tau  # servo.pid_position.kp 200 N.m/rev
BOARD_KD_NM_S_RAD = 4.0 / math.tau  # servo.pid_position.kd 4 N.m.s/rev
PLL_FILTER_HZ = 200.0  # motor_position.sources.0.pll_filter_hz (the rotor encoder, cpr 16384, rotor_to_output_ratio 0.1)
PID_DQ_HZ = 200.0  # servo.pid_dq_hz: the current loop's bandwidth (first order)
PWM_RATE_HZ = 30000.0  # servo.pwm_rate_hz: the control ISR rate
COUNTS_PER_OUTPUT_REV = 16384 * 10  # cpr 16384 on the rotor, 10:1
# ---- the deployment's per-command gains (bam_ws pin/next88 bam_rack_twin/hardware/j1_gains.py)
DEPLOYED_KP_SCALE, DEPLOYED_KD_SCALE = 14.0, 16.8
RELIEF_KP_SCALE, RELIEF_KD_SCALE = 14.0, 6.0  # the quick relief the arm's owner is flying (2026-12-08)
COMMAND_HZ = 50.0  # the pick program's exchange rate
# ---- the joint
MOTOR_SIDE_KG_M2 = 4.77e-3  # JMC 60ASM400 rotor + AD60 gearbox input behind 10:1 (vault: reflected-inertia-not-geometry)
ARM_SIDE_KG_M2 = 0.13  # the twin's J1 inertia (j1_gains.py WHY)
GEAR_STIFFNESS_NM_RAD = 13.0 / ARCMIN  # gear_backlash.spec AD064_10_TO_1: 13 N.m/arcmin (datasheet)
BACKLASH_RAD = 3.0 * ARCMIN  # the same datasheet: <= 3 arcmin
COULOMB_TOTAL_NM = 0.70  # bam_fb_v2.DRIVES J1 (the rack's same JMC 10:1); j1_gains.py's band 0.3-0.7
VISCOUS_TOTAL_NM_S_RAD = 0.08  # the same record
GRAVITY_AMPLITUDE_NM = 5.32  # j1_gains.J1_GRAVITY_A_NM: holding torque 5.32 sin(q - hang)
TORQUE_CAP_NM = 7.0  # the gains file's J1 cap (the prior lane's j1_buzz_stock_sim)
# ASSUMED (no measurement): the gear teeth's load at the park. j1_gains.py: law -2.11 N.m + hover refit +2.445 N.m = +0.34 N.m held there
PARK_PRELOAD_NM = 0.34
# ASSUMED: share of the drivetrain's Coulomb friction on the ROTOR side (motor bearings + seal + gearbox input); the rest is the output's
MOTOR_COULOMB_SHARE = 0.15
# ASSUMED: gear mesh damping as a fraction of critical for the mesh mode
GEAR_ZETA = 0.05

PAN_DEG = 22.0  # the real exposed returns: 14-25 deg swings
OUT_DEG_S = 10.0
DWELL_S = 1.0
HOLD_S = 6.0
FINE_HZ = 2000.0  # command / log rate for a run whose spectrum is read (the reference is the same smooth leg)


def j1_truth(*, motor_coulomb_share: float = MOTOR_COULOMB_SHARE, gear_zeta: float = GEAR_ZETA, backlash_rad: float = BACKLASH_RAD,
             gear_stiffness: float = GEAR_STIFFNESS_NM_RAD, preload_nm: float = PARK_PRELOAD_NM, pll_hz: float | None = PLL_FILTER_HZ,
             current_hz: float = PID_DQ_HZ, loop_hz: float = PWM_RATE_HZ, coulomb_total: float = COULOMB_TOTAL_NM) -> Truth:
    total = MOTOR_SIDE_KG_M2 + ARM_SIDE_KG_M2
    reduced = MOTOR_SIDE_KG_M2 * ARM_SIDE_KG_M2 / total
    hang = -math.asin(preload_nm / GRAVITY_AMPLITUDE_NM)  # park at q = 0: A sin(0 - hang) = preload
    return Truth(
        inertia_kg_m2=total,
        viscous_nm_s_rad=0.1 * VISCOUS_TOTAL_NM_S_RAD,
        coulomb_nm=motor_coulomb_share * coulomb_total,
        gravity_sin_nm=GRAVITY_AMPLITUDE_NM * math.cos(hang),
        gravity_cos_nm=-GRAVITY_AMPLITUDE_NM * math.sin(hang),
        torque_bandwidth_hz=current_hz,
        encoder_pll_hz=pll_hz,
        encoder_counts_per_output_rev=COUNTS_PER_OUTPUT_REV,
        measurement_delay_s=1.0 / loop_hz,
        loop_hz=loop_hz,
        gear_stiffness_nm_rad=gear_stiffness,
        gear_damping_nm_s_rad=2.0 * gear_zeta * math.sqrt(gear_stiffness * reduced),
        link_inertia_fraction=ARM_SIDE_KG_M2 / total,
        backlash_rad=backlash_rad,
        link_coulomb_nm=(1.0 - motor_coulomb_share) * coulomb_total,
        link_viscous_nm_s_rad=0.9 * VISCOUS_TOTAL_NM_S_RAD,
    )


def gravity_feedforward(truth: Truth) -> Feedforward:
    """The deployment's FF: the gravity law (here: exactly the twin's, so the hold differs from the truth only by friction)."""

    return Feedforward(gravity_sin_nm=truth.gravity_sin_nm, gravity_cos_nm=truth.gravity_cos_nm)


def j1_servo(command_hz: float, gains: Gains) -> Servo:
    envelope = Envelope(travel_rad=math.radians(PAN_DEG) + 0.1, max_speed_rad_s=math.radians(60.0), max_torque_nm=TORQUE_CAP_NM, origin_rad=0.0)
    return Servo(name="J1", gains=gains, envelope=envelope, torque_limit_nm=TORQUE_CAP_NM, command_rate_hz=command_hz, can_id=11)


def return_tape(peak_deg_s: float) -> Tape:
    """Out slowly by PAN_DEG, dwell, back to the park on a minimum-jerk leg peaking at ``peak_deg_s``, hold HOLD_S."""

    swing = math.radians(PAN_DEG)
    out_s = 1.875 * PAN_DEG / OUT_DEG_S
    back_s = 1.875 * PAN_DEG / peak_deg_s
    return Tape(name=f"park_return_{peak_deg_s:g}", kind="waypoints", legs=((-swing, out_s, DWELL_S), (0.0, back_s, HOLD_S)))


def hold_window(tape: Tape) -> tuple[float, float]:
    (_, out_s, dwell), (_, back_s, hold) = tape.legs
    start = out_s + dwell + back_s
    return start, start + hold


def gains_of(kp_scale: float, kd_scale: float) -> Gains:
    return Gains(BOARD_KP_NM_RAD * kp_scale, BOARD_KD_NM_S_RAD * kd_scale)


@dataclass
class RingResult:
    peak_deg_s: float
    ring: bool
    line_hz: float
    line_amp_deg: float
    pp_deg: float
    rest_error_deg: float
    detector_deg_s2: float
    reason: str
    freq: np.ndarray
    spectrum: np.ndarray


def spectrum_of(t: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = x - x.mean()
    window = np.hanning(len(x))
    amp = 2.0 * np.abs(np.fft.rfft(x * window)) / window.sum()
    return np.fft.rfftfreq(len(x), t[1] - t[0]), amp


RING_LINE_DEG = 2e-4  # a line of the rotor reading above this (deg at the output, 30-400 Hz) in the late hold = a sustained ring


def ring_test(kp_scale: float, kd_scale: float, peak_deg_s: float, truth: Truth | None = None, *, fine_hz: float = FINE_HZ) -> RingResult:
    """One return to the park and its hold. The ring is judged on the LAST 3 s of the hold (sustained, not the arrival's transient):
    its largest 30-400 Hz line in the board's position reading, and the 50 Hz trace detector (p95 |tick-to-tick speed change| / 0.02 s)."""

    truth = truth or j1_truth()
    gains = gains_of(kp_scale, kd_scale)
    tape = return_tape(peak_deg_s)
    trace = simulate(j1_servo(fine_hz, gains), truth, tape, Controller(gains, gravity_feedforward(truth)))
    start, end = hold_window(tape)
    late = (trace.t >= end - 3.0) & (trace.t <= end)
    hold = (trace.t >= start + 0.3) & (trace.t <= end)
    if late.sum() < 100:
        return RingResult(peak_deg_s, True, math.nan, math.nan, math.nan, math.nan, math.nan, trace.reason, np.zeros(1), np.zeros(1))
    q_deg = np.degrees(trace.q[late])
    freq, amp = spectrum_of(trace.t[late], q_deg)
    band = (freq >= 30.0) & (freq <= 400.0)
    line = int(np.argmax(np.where(band, amp, 0.0)))
    step = int(round(fine_hz / COMMAND_HZ))
    qd50 = np.degrees(trace.qd[hold][::step])
    detector = float(np.percentile(np.abs(np.diff(qd50)) / (1.0 / COMMAND_HZ), 95)) if len(qd50) > 3 else math.nan
    return RingResult(peak_deg_s, bool(amp[line] > RING_LINE_DEG), float(freq[line]), float(amp[line]), float(np.ptp(q_deg)),
                      float(np.median(np.degrees(trace.q[late] - trace.q_target[late]))), detector, trace.reason, freq, amp)


SPEEDS = (5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0)


def sweep(kp_scale: float, kd_scale: float, truth: Truth | None = None, speeds=SPEEDS) -> list[RingResult]:
    return [ring_test(kp_scale, kd_scale, v, truth) for v in speeds]


def print_sweep(label: str, rows: list[RingResult]) -> None:
    print(label)
    print("   peak deg/s  ring   line Hz   line deg    p-p deg   rest err deg   detector deg/s2")
    for r in rows:
        print(f"   {r.peak_deg_s:8.1f}   {'RING' if r.ring else ' -  '}   {r.line_hz:7.1f}   {r.line_amp_deg:8.5f}   {r.pp_deg:8.4f}   {r.rest_error_deg:+10.4f}   {r.detector_deg_s2:10.0f}   {r.reason}", flush=True)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "oracle"
    if what == "oracle":
        print_sweep("as deployed kp x14 / kd x16.8", sweep(DEPLOYED_KP_SCALE, DEPLOYED_KD_SCALE))
