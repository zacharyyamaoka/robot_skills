#!/usr/bin/env python3
"""W1's twin for TuneGains (bam_fb_v2 first wrist, CAN 14, GIM4305-10): the joint, its board loop, its load and the box's trip rule, in
pidtuna terms, plus a replay of the REAL moves (w1_legs.py) through it. Sim only.

    uv run --project /home/bam/bam_ws/src/core/robot_skills --extra pid python /home/bam/bam_ws/src/core/robot_skills/docs/tune_gains/w1_twin.py

Every number is W1's record, a datasheet or the board's flash, cited beside it; the friction and the load timing are IDENTIFIED from the
real moves' FIT half (w1_identify.py -> identified.json) and read from there. The joint is rigid: the GIM4305-10's planetary backlash is in
no record (ASSUMED none; the J1 lesson was a 114 Hz ring, W1's failure is a 50 Hz-scale lurch). Physics line for line pidtuna ServoSim's
rigid branch (``parity`` proves it), made steppable one 50 Hz command at a time like j1_bench.J1Board, with one addition ServoSim has no
slot for: an external torque per command (W1's real load, which moves with the five-bar's acceleration - not a sin / cos law).

The load (the torque W1 must give to hold its claw, board frame, + = the sense the box's feed-forward pushes):

    needed(t) = S(t) * (1 + gain * a_real(t) / g)

S is the static hold (the box's feed-forward at rest before and after the move, interpolated along W1's command: the box's measured-mass
model, which the load lane found 6.7 % off the real board's torque) and a_real the W1 pivot's upward acceleration as the real five-bar
gives it. The box SENDS ff = S (1 + a_box / g) + its Coulomb term (full_arm_pan W1_FF_DYNAMIC: a_box is the plan's own a_up on a line leg);
so a_box is read back out of the sent ff, and a_real is a_box ``delay`` ticks later (the five-bar lags its plan: the box's own words,
W1_FF_DYNAMIC_LEGS' WHY, "it lags it ~1 tick") times ``gain`` (the load lane: the real board meets 1.19-1.21 x the rigid-body term).
delay 0 / gain 1 = the feed-forward is exactly right, so anything the twin then does is friction and PD alone (the stiction hypothesis).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from pidtuna.plants.servo_sim import Truth, pll_gains
from pidtuna.types import Envelope, Gains, Servo

TAU = 2.0 * math.pi
G = 9.80665
HERE = Path(__file__).resolve().parent
OUT = Path("/home/bam/bam_ws/reports/media/tune-gains-w1-2026-12-08")
IDENTIFIED = HERE / "w1_identified.json"

# ---- the board (CAN 14 flash: /archive/datasets/bam_rig/rack_2026-11-22/config_backups/can14-20261122T162830Z-before.cfg)
BOARD_KP_NM_RAD = 75.0 / TAU  # servo.pid_position.kp 75 N.m/rev (the same in records/bam-fb-arm, summary.json gains.record_gains W1)
BOARD_KD_NM_S_RAD = 0.75 / TAU  # servo.pid_position.kd 0.75 N.m.s/rev
PLL_FILTER_HZ = 200.0  # motor_position.sources.0.pll_filter_hz (rotor encoder, cpr 16384, rotor_to_output_ratio 0.1)
PID_DQ_HZ = 200.0  # servo.pid_dq_hz
PWM_RATE_HZ = 30000.0  # servo.pwm_rate_hz
COUNTS_PER_OUTPUT_REV = 16384 * 10
TWIN_LOOP_HZ = 10000.0  # the twin's tick (the 200 Hz current loop and PLL resolved 50x); the board's 30 kHz only in the stated loop
# ---- the deployment's per-command gains (real_fullarm_set_gatedhold_step2.proposed.json sets.real_step1.wrist; summary.json gains.scales)
DEPLOYED_KP_SCALE, DEPLOYED_KD_SCALE = 2.0, 4.5067
COMMAND_HZ = 50.0
# ---- the drive: kt_out = MOTEUS_KT_KV / Kv / rotor_to_output (bam_rack_twin wrist_current.py: W1 Kv 157.474 -> 0.5252 N.m/A)
KT_OUT_NM_A = 0.5252
CEILING_UNSET_NM = 1.0  # full_arm.WRIST_CEILING_NM: the software cap with BAM_PICK_WRIST_CURRENT_A unset (the 2 A sessions)


def cap_nm(amps: float) -> float:
    """The cap a W1 command carries: kt x the board current with the env set (3 / 4 A), the unset 1.0 N.m at the board's own 2 A."""

    return CEILING_UNSET_NM if amps <= 2.0 else KT_OUT_NM_A * amps


# ---- the joint. Inertia: W1's axis in the twin's bundle (bam_rack_twin tests: 0.00435 kg.m^2 in test_wrist_gains, 0.00546 in the
# hover fixture of test_plan_clock_1115, rotor 1e-4 included) - their middle, and both ends in the ensemble
INERTIA_KG_M2 = 0.0050
INERTIA_ENSEMBLE = (0.00435, 0.0050, 0.00546)
# ---- the box's own W1 feed-forward terms (summary.json gains.coulomb W1; w1_seam_ramp COULOMB_SLEW_NM)
BOX_COULOMB_NM = 0.086
BOX_COULOMB_BAND_RAD_S = 0.05
BOX_COULOMB_SLEW_NM = 0.03
# ---- the box's trip (full_arm WRIST_STEP_TRIP_DEG and its step rule: the board itself moved > half the line away from its command)
STEP_LINE_DEG = 0.7


def identified() -> dict:
    return json.loads(IDENTIFIED.read_text()) if IDENTIFIED.exists() else {}


@dataclass(frozen=True)
class Friction:
    """Karnopp + Stribeck, pidtuna Truth's law: f(v) = sign(v) (coulomb + (static - coulomb) exp(-(v / stribeck)^2)) + viscous v."""

    coulomb_nm: float = 0.09
    static_nm: float = 0.16
    stribeck_rad_s: float = 0.2
    viscous_nm_s_rad: float = 0.0

    @staticmethod
    def of_record() -> "Friction":
        found = identified().get("friction")
        return Friction(**{k: found[k] for k in ("coulomb_nm", "static_nm", "stribeck_rad_s", "viscous_nm_s_rad")}) if found else Friction()


@dataclass(frozen=True)
class LoadModel:
    """a_real = gain x a_box through a 2nd-order response (``wn_rad_s``, ``zeta``; None = none), ``delay_ticks`` later (fractional:
    linear between rows). WHY the response: the box measured its five-bar following a plan as wn 20 rad/s, zeta 0.2 on joint legs
    (full_arm_pan W1_FF_SMOOTH_WN_RAD_S' WHY) - the same family is offered to the fit here, never assumed."""

    delay_ticks: float = 0.0
    gain: float = 1.0
    wn_rad_s: float | None = None
    zeta: float = 1.0

    @staticmethod
    def of_record() -> "LoadModel":
        found = identified().get("load")
        return LoadModel(**{k: found[k] for k in ("delay_ticks", "gain", "wn_rad_s", "zeta")}) if found else LoadModel()

    def label(self) -> str:
        shape = f"response wn {self.wn_rad_s:g} zeta {self.zeta:g}, " if self.wn_rad_s else ""
        return f"{shape}delay {self.delay_ticks:g} ticks, gain {self.gain:g}"


def responded(values: np.ndarray, wn_rad_s: float, zeta: float, period_s: float = 1.0 / COMMAND_HZ) -> np.ndarray:
    """``values`` (one per row) through a unit-gain 2nd-order response held over each row, from rest at the first (repick's
    five_bar_followed_heights, applied to the acceleration: the system is linear, so it commutes with the second difference)."""

    out = np.empty(len(values))
    y, v, substeps = float(values[0]), 0.0, 20
    dt = period_s / substeps
    for k, target in enumerate(values):
        for _ in range(substeps):
            v += (wn_rad_s * wn_rad_s * (float(target) - y) - 2.0 * zeta * wn_rad_s * v) * dt
            y += v * dt
        out[k] = y
    return out


def w1_truth(friction: Friction | None = None, *, inertia: float = INERTIA_KG_M2, loop_hz: float = TWIN_LOOP_HZ, hold_nm: float = 0.0) -> Truth:
    """W1 as a pidtuna Truth (rigid; a constant hold ``hold_nm`` as gravity_cos at q ~ 0): what the TuneGains bench and parity use."""

    friction = friction or Friction.of_record()
    return Truth(inertia_kg_m2=inertia, viscous_nm_s_rad=friction.viscous_nm_s_rad, coulomb_nm=friction.coulomb_nm, static_nm=friction.static_nm,
                 stribeck_speed_rad_s=friction.stribeck_rad_s, gravity_sin_nm=0.0, gravity_cos_nm=hold_nm, torque_bandwidth_hz=PID_DQ_HZ,
                 encoder_pll_hz=PLL_FILTER_HZ, encoder_counts_per_output_rev=COUNTS_PER_OUTPUT_REV, measurement_delay_s=1.0 / PWM_RATE_HZ,
                 loop_hz=loop_hz)


def gains_of(kp_scale: float, kd_scale: float) -> Gains:
    return Gains(BOARD_KP_NM_RAD * kp_scale, BOARD_KD_NM_S_RAD * kd_scale)


def w1_servo(gains: Gains, cap: float = CEILING_UNSET_NM) -> Servo:
    envelope = Envelope(travel_rad=math.radians(40.0), max_speed_rad_s=math.radians(120.0), max_torque_nm=cap, origin_rad=0.0)
    return Servo(name="W1", gains=gains, envelope=envelope, torque_limit_nm=cap, command_rate_hz=COMMAND_HZ, can_id=14)


# ---------------------------------------------------------------------------------------------------------------- the board


class W1Board:
    """ServoSim's rigid tick loop (PLL, measurement delay, counts, current-loop lag, Karnopp + Stribeck), steppable one command per
    ``step``, with an external torque ``load`` (needed hold: the joint feels -load) linear across the period. A command's reply is the
    reading on the tick it latched (moteus); ``state()`` is the reading at the end of the period (the next exchange's reply)."""

    def __init__(self, truth: Truth, *, initial_rad: float, hold_nm: float, period_s: float = 1.0 / COMMAND_HZ):
        self.truth = truth
        self.dt = 1.0 / truth.loop_hz
        self.period_s = period_s
        self.delay_ticks = int(round(truth.measurement_delay_s * truth.loop_hz))
        self.quantum = TAU / truth.encoder_counts_per_output_rev
        self.lag_alpha = 1.0 - math.exp(-TAU * truth.torque_bandwidth_hz * self.dt)
        self.pll_kp, self.pll_ki = pll_gains(truth.encoder_pll_hz)
        q0 = float(initial_rad)
        self.q, self.qd, self.tau = q0, 0.0, float(hold_nm)
        self.pll_q, self.pll_qd = q0, 0.0
        self.history = [q0] * (self.delay_ticks + 1)
        self.saturated_ticks = 0
        self.ticks = 0
        self.peak_request = 0.0

    def step(self, position: float, velocity: float, ff: float, kp: float, kd: float, cap: float, load0: float, load1: float,
             ticks: int | None = None) -> tuple[float, float, float]:
        t = self.truth
        dt, inertia, viscous, coulomb = self.dt, t.inertia_kg_m2, t.viscous_nm_s_rad, t.coulomb_nm
        static = coulomb if t.static_nm is None else t.static_nm
        excess = static - coulomb
        inv_vs2 = 1.0 / t.stribeck_speed_rad_s**2
        g_sin, g_cos = t.gravity_sin_nm, t.gravity_cos_nm
        quantum, pll_kp, pll_ki, lag = self.quantum, self.pll_kp, self.pll_ki, self.lag_alpha
        q, qd, tau, pll_q, pll_qd, history = self.q, self.qd, self.tau, self.pll_q, self.pll_qd, self.history
        control_q, control_qd = float(position), float(velocity)
        n = ticks or int(round(self.period_s / dt))
        reply = None
        saturated = 0
        peak = self.peak_request
        exp, copysign, sin, cos, floor = math.exp, math.copysign, math.sin, math.cos, math.floor
        for i in range(n):
            seen = floor(history[0] / quantum + 0.5) * quantum
            error = seen - pll_q
            pll_qd += dt * pll_ki * error
            pll_q += dt * (pll_qd + pll_kp * error)
            control_q += control_qd * dt
            request = -(kp * (pll_q - control_q) + kd * (pll_qd - control_qd)) + ff
            if request > cap:
                request, saturated = cap, saturated + 1
            elif request < -cap:
                request, saturated = -cap, saturated + 1
            if abs(request) > peak:
                peak = abs(request)
            if reply is None:
                reply = (pll_q, pll_qd, request)
            tau += lag * (request - tau)
            load = load0 + (load1 - load0) * (i / n)
            drive = tau - load - (g_sin * sin(q) + g_cos * cos(q))
            if qd == 0.0:
                qd_next = 0.0 if -static <= drive <= static else dt * (drive - copysign(static, drive)) / inertia
            else:
                speed = abs(qd)
                friction = coulomb + excess * exp(-speed * speed * inv_vs2) if excess else coulomb
                qd_next = qd + dt * (drive - copysign(friction, qd) - viscous * qd) / inertia
                if qd_next * qd <= 0.0:
                    qd_next = 0.0 if -static <= drive <= static else qd + dt * (drive - viscous * qd) / inertia
            qd = qd_next
            q += qd * dt
            history.append(q)
            del history[0]
        self.q, self.qd, self.tau, self.pll_q, self.pll_qd = q, qd, tau, pll_q, pll_qd
        self.saturated_ticks += saturated
        self.ticks += n
        self.peak_request = peak
        return reply

    def state(self) -> tuple[float, float]:
        return self.pll_q, self.pll_qd


# ---------------------------------------------------------------------------------------------------------------- a real move, prepared


@dataclass
class Move:
    """One real W1 move in board terms, ready to replay: per row the command (position, velocity), the box's sent ff and its parts."""

    id: str
    amps: float
    trip: str | None
    t: np.ndarray
    cmd: np.ndarray
    vel: np.ndarray
    ff: np.ndarray
    q: np.ndarray
    torque: np.ndarray
    hold: np.ndarray  # S: the static hold along the move
    coulomb: np.ndarray  # the box's sent Coulomb term
    a_box: np.ndarray  # the plan's a_up the box's ff carries (m/s^2)
    kp_scale: np.ndarray
    half: str = ""
    peak_cmd_deg_s: float = 0.0
    trip_row: int | None = None
    extra: dict = field(default_factory=dict)


def box_coulomb(vel: np.ndarray) -> np.ndarray:
    """The box's W1 Coulomb term as sent: 0.086 tanh(rate / 0.05), slewed 0.03 N.m a tick (BAM_PICK_W1_SEAM_RAMP on in every session)."""

    out, sent = np.zeros(len(vel)), 0.0
    for k, v in enumerate(vel):
        target = BOX_COULOMB_NM * math.tanh(float(v) / BOX_COULOMB_BAND_RAD_S)
        sent += max(-BOX_COULOMB_SLEW_NM, min(BOX_COULOMB_SLEW_NM, target - sent))
        out[k] = sent
    return out


def prepare(leg: dict) -> Move:
    t = np.asarray(leg["t"], float)
    cmd, vel, ff = (np.asarray(leg[k], float) for k in ("cmd", "vel", "ff"))
    vel = np.nan_to_num(vel)
    coulomb = box_coulomb(vel)
    # S at rest before (first rows) and after (the last rows: after the move, or the trip's hold), interpolated along the command
    pre = slice(0, max(3, leg["start_row"] - 1))
    end = leg["trip_row"] + 1 if leg["trip_row"] is not None else leg["end_row"] + 3
    post = slice(min(end, len(t) - 1), len(t))
    s0 = float(np.median(ff[pre] - coulomb[pre]))
    s1 = float(np.median(ff[post] - coulomb[post])) if len(t) - end >= 1 else s0
    c0, c1 = float(np.median(cmd[pre])), float(np.median(cmd[post])) if len(t) - end >= 1 else float(cmd[-1])
    hold = s0 + (s1 - s0) * np.clip((cmd - c0) / (c1 - c0), 0.0, 1.0) if abs(c1 - c0) > 1e-4 else np.full(len(t), s0)
    a_box = G * ((ff - coulomb) / np.where(np.abs(hold) > 0.05, hold, np.nan) - 1.0)
    a_box = np.nan_to_num(a_box)
    a_box[pre] = 0.0
    return Move(id=leg["id"], amps=leg["amps"], trip=leg["trip"], t=t, cmd=cmd, vel=vel, ff=ff, q=np.asarray(leg["q"], float),
                torque=np.asarray(leg["torque"], float), hold=hold, coulomb=coulomb, a_box=a_box, kp_scale=np.nan_to_num(np.asarray(leg["kp_scale"], float), nan=DEPLOYED_KP_SCALE),
                half=leg.get("half", ""), peak_cmd_deg_s=leg["peak_cmd_deg_s"], trip_row=leg["trip_row"],
                extra={"tilt": leg.get("tilt"), "session": leg["session"], "start_row": leg["start_row"], "end_row": leg["end_row"]})


def shifted(values: np.ndarray, delay_ticks: float) -> np.ndarray:
    """``values`` delay_ticks later (row k reads row k - delay; before the first row: the first row)."""

    rows = np.arange(len(values), dtype=float)
    return np.interp(rows - delay_ticks, rows, values)


def needed(move: Move, load: LoadModel) -> np.ndarray:
    a = responded(move.a_box, load.wn_rad_s, load.zeta) if load.wn_rad_s else move.a_box
    return move.hold * (1.0 + load.gain * shifted(a, load.delay_ticks) / G)


# ---------------------------------------------------------------------------------------------------------------- feed-forward variants


def ff_as_sent(move: Move) -> np.ndarray:
    return move.ff


def ff_with(move: Move, *, dynamic: str = "on", coulomb_nm: float | None = None, delay_ticks: float = 0.0) -> np.ndarray:
    """The ff the box WOULD send under a switch setting: ``dynamic`` "on" (W1_FF_DYNAMIC as flown), "off" (the static hold), or
    "lagged" (its load term read ``delay_ticks`` later: W1_FF_AWAY_LAG's mechanism); ``coulomb_nm`` the gains file's W1 Coulomb."""

    coulomb = move.coulomb if coulomb_nm is None else move.coulomb * (coulomb_nm / BOX_COULOMB_NM)
    if dynamic == "off":
        return move.hold + coulomb
    a = move.a_box if dynamic == "on" else shifted(move.a_box, delay_ticks)
    return move.hold * (1.0 + a / G) + coulomb


# ---------------------------------------------------------------------------------------------------------------- replay + the trip rule


@dataclass
class Replay:
    q: np.ndarray
    error_deg: np.ndarray
    step_deg: np.ndarray
    trip_row: int | None
    max_step_deg: float
    max_error_deg: float
    saturated_fraction: float
    peak_request_nm: float


def trip_of(q: np.ndarray, cmd: np.ndarray, start: int = 1) -> tuple[np.ndarray, np.ndarray, int | None]:
    """The box's step rule: |e_k - e_(k-1)| over 0.7 deg AND the board itself moved away from its command that tick (|e| grew)."""

    error = np.degrees(q - cmd)
    step = np.r_[0.0, np.diff(error)]
    for k in range(max(1, start), len(error)):
        if abs(step[k]) >= STEP_LINE_DEG and abs(error[k]) > abs(error[k - 1]):
            return error, step, k
    return error, step, None


def replay(move: Move, *, ff: np.ndarray, load: np.ndarray, kp_scale: float | np.ndarray | None = None, kd_scale: float = DEPLOYED_KD_SCALE,
           friction: Friction | None = None, inertia: float = INERTIA_KG_M2, cap: float | None = None, stop_at_trip: bool = True,
           loop_hz: float = TWIN_LOOP_HZ) -> Replay:
    """The move's command and ``ff`` through W1's twin against the ``load`` (needed hold per row). The board starts at the real first
    reading, settled on its hold; each row's command plays one period (the row's own dt) and the next row reads the end state."""

    truth = w1_truth(friction, inertia=inertia, loop_hz=loop_hz)
    cap = cap_nm(move.amps) if cap is None else cap
    kp_rows = move.kp_scale if kp_scale is None else np.broadcast_to(np.asarray(kp_scale, float), move.cmd.shape)
    board = W1Board(truth, initial_rad=float(move.q[0]), hold_nm=float(load[0]))
    # settle: 0.2 s on the first command, so the PLL and the current loop start where the real board is
    for _ in range(10):
        board.step(move.cmd[0], 0.0, ff[0], BOARD_KP_NM_RAD * kp_rows[0], BOARD_KD_NM_S_RAD * kd_scale, cap, load[0], load[0])
    q = np.empty(len(move.cmd))
    q[0] = board.state()[0]
    trip = None
    n = len(move.cmd)
    for k in range(n - 1):
        dt = float(move.t[k + 1] - move.t[k])
        ticks = max(1, int(round(dt * loop_hz)))
        board.step(move.cmd[k], move.vel[k], ff[k], BOARD_KP_NM_RAD * kp_rows[k], BOARD_KD_NM_S_RAD * kd_scale, cap, load[k], load[k + 1], ticks)
        q[k + 1] = board.state()[0]
        if stop_at_trip and trip is None:
            _, _, found = trip_of(q[: k + 2], move.cmd[: k + 2], start=k + 1)
            if found is not None:
                trip = found
                q = q[: k + 2]
                break
    error, step, trip = trip_of(q, move.cmd[: len(q)])
    return Replay(q=q, error_deg=error, step_deg=step, trip_row=trip, max_step_deg=float(np.max(np.abs(step))),
                  max_error_deg=float(np.max(np.abs(error))), saturated_fraction=board.saturated_ticks / max(board.ticks, 1),
                  peak_request_nm=board.peak_request)


# ---------------------------------------------------------------------------------------------------------------- speed scaling


def scaled(move: Move, peak_deg_s: float) -> Move:
    """The same path (command, static hold) flown so its command peaks at ``peak_deg_s``: time / s, velocities x s, the plan's
    acceleration (a_box) x s^2, resampled at the 50 Hz exchange."""

    s = peak_deg_s / max(move.peak_cmd_deg_s, 1e-6)
    lead = move.extra["start_row"]
    t0 = move.t[lead]
    t_new_src = np.r_[move.t[:lead + 1], t0 + (move.t[lead + 1:] - t0) / s]  # the rest before the move keeps its own clock
    end = t_new_src[-1]
    if move.trip_row is not None:  # a trip cut the real move short: its scaled copy runs 0.3 s past the cut (held still) to see the end
        end += 0.3
    t = np.arange(t_new_src[0], end, 1.0 / COMMAND_HZ)

    def at(values: np.ndarray) -> np.ndarray:
        return np.interp(t, t_new_src, values)

    vel = at(move.vel) * np.where(t > t0, s, 1.0)
    a_box = at(move.a_box) * s * s
    return Move(id=f"{move.id}x{peak_deg_s:g}", amps=move.amps, trip=None, t=t, cmd=at(move.cmd), vel=vel, ff=np.zeros(len(t)), q=at(move.q),
                torque=np.zeros(len(t)), hold=at(move.hold), coulomb=box_coulomb(vel), a_box=a_box, kp_scale=np.full(len(t), DEPLOYED_KP_SCALE),
                half=move.half, peak_cmd_deg_s=peak_deg_s, trip_row=None, extra=dict(move.extra))


# ---------------------------------------------------------------------------------------------------------------- parity


def parity() -> dict:
    """W1Board against pidtuna ServoSim.simulate on the same truth and tape (a waypoint swing under a constant hold): max |dq|."""

    import dataclasses  # noqa: PLC0415

    from pidtuna import tapes as tape_math  # noqa: PLC0415
    from pidtuna.plants.servo_sim import simulate  # noqa: PLC0415
    from pidtuna.types import Controller, Feedforward, Tape  # noqa: PLC0415

    hold = 0.43
    truth = w1_truth(Friction(0.09, 0.16, 0.2, 0.01), hold_nm=hold)
    gains = gains_of(DEPLOYED_KP_SCALE, DEPLOYED_KD_SCALE)
    tape = Tape(name="w1_parity", kind="waypoints", legs=((math.radians(10.0), 0.4, 0.3), (0.0, 0.3, 0.5)))
    servo = w1_servo(gains, 1.0)
    ff = Feedforward(gravity_cos_nm=hold)
    sim = simulate(dataclasses.replace(servo, envelope=dataclasses.replace(servo.envelope, origin_rad=0.0)), truth, tape, Controller(gains, ff))
    board = W1Board(truth, initial_rad=0.0, hold_nm=0.0)
    board.tau = 0.0
    for _ in range(int(round(0.3 * COMMAND_HZ))):
        board.step(0.0, 0.0, hold, gains.kp, gains.kd, 1.0, 0.0, 0.0)
    q_ref, qd_ref, _ = tape_math.render(tape, sim.t)
    replies = [board.step(q, qd, hold, gains.kp, gains.kd, 1.0, 0.0, 0.0)[0] for q, qd in zip(q_ref, qd_ref)]
    error = float(np.max(np.abs(np.asarray(replies) - sim.q)))
    print(f"parity: W1Board vs ServoSim, {len(replies)} commands, max |dq| {error:.3g} rad ({math.degrees(error) * 3600:.3g} arcsec)")
    return {"commands": len(replies), "max_abs_rad": error}


if __name__ == "__main__":
    parity()
