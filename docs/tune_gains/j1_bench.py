#!/usr/bin/env python3
"""TuneGains bench on J1's twin (bam_fb_v2 pan joint, CAN 11) THROUGH THE ROBOT INTERFACE, then the ring sweep - sim only.

    uv run --project /home/bam/bam_ws/src/core/robot_skills --extra pid python /home/bam/bam_ws/src/core/robot_skills/docs/tune_gains/j1_bench.py [parity|bench|all]

The robot is a robot_bt `SequenceRobot` over a robot_msgs `HardwareInterface` whose backend (``J1BoardBackend``) steps J1's twin
(docs/tune_gains/j1_twin.py: rotor + arm on the datasheet gearbox with its backlash, the board's encoder PLL and current loop, gravity,
friction split rotor / output) ONE 50 Hz COMMAND PERIOD PER WRITE, the board's STORED gains as settings and the deployment's per-command
scales (kp x14 / kd x16.8, contract §11 R4) in the targets file. The integral is off on every command (j1_gains.ILIMIT_SCALE 0), so the
board exposes no integral setting: the skill sees a PD board, which is what J1 runs.

``parity``: the backend against pidtuna ServoSim on the same truth and tape (it must be the same physics).
``bench``:  ``run_tune_gains(robot, stage="bench")`` (FF+FB, FB-only, FF-only), the A1-style gates on the twin, and the ring sweep of the
            as-found and the tuned gains. Writes RESULTS (json) for the report builder (build_j1_report.py).
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

os.environ.setdefault("PIDTUNA_WORKERS", "8")

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import j1_twin as twin  # noqa: E402
from dataclass_values import Value, plain  # noqa: E402
from pidtuna import Objective  # noqa: E402
from pidtuna.analytic import LoopModel, analytic_controller, deadband_margin, gain_margin  # noqa: E402
from pidtuna.gains import bandwidth_of  # noqa: E402
from pidtuna.plants.servo_sim import Truth, pll_gains, simulate  # noqa: E402
from pidtuna.types import Controller, Envelope, Gains, PlantModel, Servo  # noqa: E402
from robot_behaviour_tree.robot import SequenceRobot  # noqa: E402
from robot_msgs.control import HardwareInterface, JointTable, ServoState  # noqa: E402
from robot_msgs.control import Servo as TableServo  # noqa: E402
from robot_msgs.robot import RobotConfig, RobotCopy  # noqa: E402
from robot_msgs.std import Header  # noqa: E402

JOINT = "j1_pan"
KP_KEY, KD_KEY = f"{JOINT}.kp_nm_rad", f"{JOINT}.kd_nm_s_rad"
RUN = Path("/home/bam/bam_ws/reports/media/tune-gains-j1-2026-12-08")
RESULTS = RUN / "results.json"
TAU = 2.0 * math.pi

# The twin of record: the rotor carries 92 % of the drivetrain's Coulomb friction (ASSUMED; j1_twin), the park's tooth load +0.34 N.m
TWIN_OF_RECORD = dict(motor_coulomb_share=0.92, preload_nm=twin.PARK_PRELOAD_NM)
# The ensemble the ring gate is held on: every rotor share and park preload the evidence allows (the ring needs a light tooth load)
ENSEMBLE = [dict(motor_coulomb_share=share, preload_nm=preload) for share in (0.6, 0.7, 0.8, 0.85, 0.9, 0.92, 0.93, 0.95)
            for preload in (0.1, 0.2, 0.34, 0.5)]
# The rotor-side friction the DESCRIPTION states (the targets file's loop): the low end of that ensemble, 0.6 x 0.70 N.m - the friction a
# dead-band bound may count on is the least the rotor can have, never the twin's own
STATED_ROTOR_COULOMB_NM = 0.6 * twin.COULOMB_TOTAL_NM
PARK_ERROR_BOUND_DEG = 0.30  # Zach (relayed by the coordinator, 2026-12-08): softer is fine while the park error stays inside ~0.3 deg
# The real arm's park error, measured: the 11-13 ladder's hang-point rest (j1_gains.py WHY) x kp = the friction band the board holds
# against there (1.09-1.17 N.m at kp x5-x14); the twin's 0.70 N.m would read it 35 % low
REAL_PARK_BAND_NM = 1.17


# ---------------------------------------------------------------------------------------------------------------- the board


class J1Board:
    """ServoSim's two-mass + PLL tick loop, made steppable: one command latched and played per ``step`` (moteus: a command's reply is
    the measurement on the tick it latched). Same physics line for line as pidtuna.plants.servo_sim.simulate (``parity`` proves it)."""

    def __init__(self, truth: Truth, *, command_hz: float, initial_rad: float, kp: float, kd: float):
        self.truth = truth
        self.kp, self.kd = float(kp), float(kd)
        self.dt = 1.0 / truth.loop_hz
        self.ticks_per_command = int(round(truth.loop_hz / command_hz))
        self.period_s = 1.0 / command_hz
        self.delay_ticks = int(round(truth.measurement_delay_s * truth.loop_hz))
        self.quantum = TAU / truth.encoder_counts_per_output_rev
        self.lag_alpha = 1.0 - math.exp(-TAU * truth.torque_bandwidth_hz * self.dt)
        self.pll_kp, self.pll_ki = pll_gains(truth.encoder_pll_hz)
        total = truth.inertia_kg_m2
        self.link_inertia = total * truth.link_inertia_fraction
        self.motor_inertia = total - self.link_inertia
        q0 = float(initial_rad)
        g = truth.gravity_sin_nm * math.sin(q0) + truth.gravity_cos_nm * math.cos(q0)
        sag = g / truth.gear_stiffness_nm_rad
        half = truth.backlash_rad / 2.0
        self.q, self.qd, self.tau = q0, 0.0, 0.0
        self.q_link, self.qd_link = (q0 - sag - math.copysign(half, sag)) if sag else q0, 0.0
        self.pll_q, self.pll_qd = q0, 0.0
        self.history = deque([q0] * (self.delay_ticks + 1), maxlen=self.delay_ticks + 1)
        self.control_q = q0
        self.time_s = 0.0
        self.reply = (q0, 0.0, 0.0)
        self.reply_time_s = 0.0

    def step(self, position: float, velocity: float, ff: float, kp: float, kd: float, cap: float, limp: bool = False) -> tuple:
        t = self.truth
        dt, inertia, link_inertia = self.dt, self.motor_inertia, self.link_inertia
        static = coulomb = t.coulomb_nm
        viscous = t.viscous_nm_s_rad
        k, c, half = t.gear_stiffness_nm_rad, t.gear_damping_nm_s_rad, t.backlash_rad / 2.0
        link_coulomb, link_viscous = t.link_coulomb_nm, t.link_viscous_nm_s_rad
        g_sin, g_cos = t.gravity_sin_nm, t.gravity_cos_nm
        quantum, pll_kp, pll_ki, lag = self.quantum, self.pll_kp, self.pll_ki, self.lag_alpha
        q, qd, tau, q_link, qd_link = self.q, self.qd, self.tau, self.q_link, self.qd_link
        pll_q, pll_qd, history = self.pll_q, self.pll_qd, self.history
        control_q, control_qd = float(position), float(velocity)
        reply = None
        for _ in range(self.ticks_per_command):
            seen = history[0]
            seen = math.floor(seen / quantum + 0.5) * quantum
            error = seen - pll_q
            pll_qd += dt * pll_ki * error
            pll_q += dt * (pll_qd + pll_kp * error)
            control_q += control_qd * dt
            if limp:
                request = 0.0
            else:
                request = -(kp * (pll_q - control_q) + kd * (pll_qd - control_qd)) + ff
                request = -cap if request < -cap else cap if request > cap else request
            if reply is None:
                reply = (pll_q, pll_qd, request)
            tau += lag * (request - tau)
            deflection = q - q_link
            deflection = deflection - half if deflection > half else deflection + half if deflection < -half else 0.0
            spring = k * deflection + (c * (qd - qd_link) if deflection else 0.0)
            link_drive = spring - (g_sin * math.sin(q_link) + g_cos * math.cos(q_link))
            if qd_link == 0.0:
                qd_link = 0.0 if -link_coulomb <= link_drive <= link_coulomb else dt * (link_drive - math.copysign(link_coulomb, link_drive)) / link_inertia
            else:
                link_next = qd_link + dt * (link_drive - math.copysign(link_coulomb, qd_link) - link_viscous * qd_link) / link_inertia
                if link_next * qd_link <= 0.0:
                    link_next = 0.0 if -link_coulomb <= link_drive <= link_coulomb else qd_link + dt * (link_drive - link_viscous * qd_link) / link_inertia
                qd_link = link_next
            q_link += qd_link * dt
            drive = tau - spring
            if qd == 0.0:
                qd_next = 0.0 if -static <= drive <= static else dt * (drive - math.copysign(static, drive)) / inertia
            else:
                qd_next = qd + dt * (drive - math.copysign(coulomb, qd) - viscous * qd) / inertia
                if qd_next * qd <= 0.0:
                    qd_next = 0.0 if -static <= drive <= static else qd + dt * (drive - viscous * qd) / inertia
            qd = qd_next
            q += qd * dt
            history.append(q)
        self.q, self.qd, self.tau, self.q_link, self.qd_link = q, qd, tau, q_link, qd_link
        self.pll_q, self.pll_qd = pll_q, pll_qd
        self.reply, self.reply_time_s = reply, self.time_s
        self.time_s += self.period_s
        return reply


def _value(values: Any, index: int, default: float) -> float:
    if values is None:
        return default
    value = float(values[index])
    return default if math.isnan(value) else value


class J1BoardBackend:
    """robot_msgs HardwareBackend: one 50 Hz command period per write; the board's STORED gains as settings; a command that names no
    gain runs stored x the command path's scale (j1_gains: kp x14 / kd x16.8), one that names them runs them (effective)."""

    def __init__(self, config: "J1BoardConfig", key: str, joint: str):
        self.simulated = bool(config.simulated)
        self.period_s = 1.0 / twin.COMMAND_HZ
        self.key, self.joint = key, joint
        self.scale_kp, self.scale_kd = config.scale_kp, config.scale_kd
        self.board = J1Board(config.truth, command_hz=twin.COMMAND_HZ, initial_rad=0.0, kp=config.kp_nm_rad, kd=config.kd_nm_s_rad)
        self.writes = self.configures = self.sequence = 0

    def read(self) -> ServoState:
        position, velocity, effort = self.board.reply
        self.sequence += 1
        return ServoState(name=(self.key,), position=np.array([position]), velocity=np.array([velocity]), effort=np.array([effort]),
                          seq=self.sequence, header=Header(stamp=self.board.reply_time_s), truth=None)

    def write(self, command: Any, defines: Any = None) -> None:
        index = command.name.index(self.key)
        mode = "position" if command.mode is None else str(command.mode[index])
        position = float(command.position[index])
        velocity = _value(command.velocity, index, 0.0)
        cap = min(twin.TORQUE_CAP_NM, _value(command.max_effort, index, twin.TORQUE_CAP_NM))
        limp = mode != "position" or cap <= 0.0
        if not limp and math.isnan(position):
            limp = command.velocity is None or math.isnan(float(command.velocity[index]))
            position = self.board.reply[0]
        self.writes += 1
        self.board.step(position, velocity, _value(command.feedforward_effort, index, 0.0),
                        _value(command.stiffness, index, self.board.kp * self.scale_kp), _value(command.damping, index, self.board.kd * self.scale_kd),
                        cap, limp)

    def settings(self) -> dict[str, float]:
        return {KP_KEY: self.board.kp, KD_KEY: self.board.kd}

    def configure(self, **values: float) -> None:
        self.configures += 1
        for name, value in values.items():
            if name == KP_KEY:
                self.board.kp = float(value)
            elif name == KD_KEY:
                self.board.kd = float(value)
            else:
                raise ValueError(f"no setting {name!r} on J1's twin board")

    def close(self) -> None:
        pass


@dataclasses.dataclass(frozen=True)
class J1BoardConfig:
    kp_nm_rad: float
    kd_nm_s_rad: float
    truth: Truth
    scale_kp: float = twin.DEPLOYED_KP_SCALE
    scale_kd: float = twin.DEPLOYED_KD_SCALE
    simulated: bool = True

    def settings(self) -> dict[str, Any]:
        return {KP_KEY: Value(float(self.kp_nm_rad), "N.m/rad", low=0.0, source="CAN 11 servo.pid_position.kp 200 N.m/rev (stored)"),
                KD_KEY: Value(float(self.kd_nm_s_rad), "N.m.s/rad", low=0.0, source="CAN 11 servo.pid_position.kd 4 N.m.s/rev (stored)")}

    def build(self, rd: Any, config: Any, parameters: Any = None) -> J1BoardBackend:
        joint = config.joints.names[0]
        return J1BoardBackend(self, config.joints.key(joint), joint)


def make_robot(truth: Truth, scales: tuple[float, float] = (twin.DEPLOYED_KP_SCALE, twin.DEPLOYED_KD_SCALE)) -> tuple[Any, J1BoardBackend]:
    description = {"name": "bam_fb_v2 J1 (sim copy)", "joints": [JOINT], "board": "moteus r4.11, JMC 60ASM400 + 10:1 planetary"}
    table = JointTable(joints={JOINT: TableServo(can_id=11)})
    config = RobotConfig.for_hardware("bam_fb_v2_j1_sim", table)
    interface = HardwareInterface.from_robot_description(
        description, J1BoardConfig(kp_nm_rad=twin.BOARD_KP_NM_RAD, kd_nm_s_rad=twin.BOARD_KD_NM_S_RAD, truth=truth, scale_kp=scales[0], scale_kd=scales[1]),
        config=config)
    robot = SequenceRobot(RobotCopy(description, config, {"j1.inertia_kg_m2": twin.ARM_SIDE_KG_M2 + twin.MOTOR_SIDE_KG_M2}),
                          joints=interface, devices={"joints": interface})
    return robot, interface.backend


# ---------------------------------------------------------------------------------------------------------------- the given model


def given_model() -> PlantModel:
    """What the description knows of J1: the whole joint rigid (rotor + arm), its total friction, the gravity law; the park's spring."""

    truth = twin.j1_truth(**TWIN_OF_RECORD)
    model = PlantModel(inertia_kg_m2=truth.inertia_kg_m2, viscous_nm_s_rad=twin.VISCOUS_TOTAL_NM_S_RAD, coulomb_nm=twin.COULOMB_TOTAL_NM,
                       gravity_sin_nm=truth.gravity_sin_nm, gravity_cos_nm=truth.gravity_cos_nm, backlash_rad=twin.BACKLASH_RAD,
                       source="bam_fb_v2 J1: twin inertia 0.13 + rotor 4.77e-3 kg.m^2, DRIVES friction, j1_gains gravity law, AD064 backlash")
    return dataclasses.replace(model, stiffness_nm_rad=model.gravity_stiffness_at(0.0))


def stated_loop(model: PlantModel) -> LoopModel:
    """J1's board as flashed (can11-20261114T010551Z-before.cfg) and its gearbox (AD064 datasheet): the targets file's ``loop``."""

    return LoopModel(delay_s=1.0 / twin.PWM_RATE_HZ, torque_bandwidth_hz=twin.PID_DQ_HZ, loop_hz=twin.PWM_RATE_HZ, encoder_pll_hz=twin.PLL_FILTER_HZ,
                     velocity_noise_rad_s=0.0, position_quantum_rad=TAU / twin.COUNTS_PER_OUTPUT_REV, torque_cap_nm=twin.TORQUE_CAP_NM,
                     travel=math.radians(twin.PAN_DEG), origin_rad=0.0, gravity_load_nm=twin.PARK_PRELOAD_NM,
                     backlash_rad=twin.BACKLASH_RAD, rotor_coulomb_nm=STATED_ROTOR_COULOMB_NM)


def given_servo(*, loop: bool = True) -> Servo:
    model = given_model()
    envelope = Envelope(travel_rad=math.radians(twin.PAN_DEG), max_speed_rad_s=math.radians(40.0), origin_rad=0.0)
    return Servo(name=JOINT, gains=twin.gains_of(twin.DEPLOYED_KP_SCALE, twin.DEPLOYED_KD_SCALE), envelope=envelope, torque_limit_nm=twin.TORQUE_CAP_NM,
                 command_rate_hz=twin.COMMAND_HZ, can_id=11, priors=model, loop=stated_loop(model) if loop else None, feedforward=model.feedforward(),
                 part="moteus r4.11 + JMC 60ASM400 + AD064 10:1 (J1 twin)", gear_ratio=10.0)


# ---------------------------------------------------------------------------------------------------------------- J1's targets entry

TARGETS_FILE = HERE / "j1_targets.json"
# The joint's own policy (contract §11 R6), in its targets entry. WHY the soft band and the damping band in J1's keep gate: Zach, 2026-12-08,
# "use Tune gains to properly tune the gains ... right now just get a good PD to start", and (relayed by the coordinator) softer and less
# damped is fine "even if it's less accurate" while the park error stays inside ~0.3 deg (PARK_ERROR_BOUND_DEG, the hard limit).
JOINT_POLICY = {
    "objective": {"damping_ratio": 0.55},  # band 0.40-0.75 (pidtuna DAMPING_BAND_BELOW / ABOVE)
    "keep_gate": ["gain margin", "dead band", "damping band"],
    "why": ("Zach 2026-12-08: 'use Tune gains to properly tune the gains ... right now just get a good PD to start'; relayed: softer and "
            "less damped is fine 'even if it's less accurate', park error inside ~0.3 deg. So J1 tunes in the band 0.40-0.75 (not the "
            "contract-wide 0.65-1.00) and its keep gate includes the damping band. Loop: CAN 11 flash pll_filter_hz 200 / pid_dq_hz 200 "
            "(can11-20261114T010551Z-before.cfg); backlash AD064 datasheet 3 arcmin; rotor_coulomb_nm 0.42 = the low end of the twin "
            "ensemble's rotor share (0.6 x 0.70 N.m). command_gain_scale = the stock per-command scales (j1_gains kp x14 / kd x16.8)."),
}


def write_targets(path: Path, scales: tuple[float, float] = (twin.DEPLOYED_KP_SCALE, twin.DEPLOYED_KD_SCALE), policy: bool = True) -> Path:
    """J1's targets file: the given servo, the command path's scales and (``policy``) the joint's own objective / keep gate / why."""

    from robot_skills.skills import tune_gains  # noqa: PLC0415

    tune_gains.save_targets(path, [given_servo()], command_gain_scale={JOINT: {"kp": scales[0], "kd": scales[1]}})
    if policy:
        document = json.loads(Path(path).read_text())
        document["joints"][JOINT].update(JOINT_POLICY)
        Path(path).write_text(json.dumps(document, indent=1) + "\n")
    return Path(path)


# ---------------------------------------------------------------------------------------------------------------- checks


def parity() -> dict[str, Any]:
    """J1BoardBackend against ServoSim.simulate on the twin of record, one park return, the as-found gains (max |dq|, rad)."""

    truth = twin.j1_truth(**TWIN_OF_RECORD)
    gains = twin.gains_of(twin.DEPLOYED_KP_SCALE, twin.DEPLOYED_KD_SCALE)
    tape = twin.return_tape(20.0)
    servo = twin.j1_servo(twin.COMMAND_HZ, gains)
    sim = simulate(dataclasses.replace(servo, envelope=dataclasses.replace(servo.envelope, origin_rad=0.0)), truth, tape,
                   Controller(gains, twin.gravity_feedforward(truth)))
    from pidtuna import tapes as tape_math  # noqa: PLC0415

    board = J1Board(truth, command_hz=twin.COMMAND_HZ, initial_rad=0.0, kp=gains.kp, kd=gains.kd)
    ff = twin.gravity_feedforward(truth)
    for _ in range(int(round(0.3 * twin.COMMAND_HZ))):  # ServoSim's pre-roll: hold the origin 0.3 s
        board.step(0.0, 0.0, float(ff.torque(0.0, 0.0, 0.0)), gains.kp, gains.kd, twin.TORQUE_CAP_NM)
    q_ref, qd_ref, qdd_ref = tape_math.render(tape, sim.t)
    replies = []
    for q, qd, qdd in zip(q_ref, qd_ref, qdd_ref):
        replies.append(board.step(q, qd, float(ff.torque(q, qd, qdd)), gains.kp, gains.kd, twin.TORQUE_CAP_NM)[0])
    error = float(np.max(np.abs(np.asarray(replies) - sim.q)))
    print(f"parity: J1BoardBackend vs ServoSim, {len(replies)} commands, max |dq| {error:.3g} rad ({math.degrees(error) * 3600:.3g} arcsec)")
    return {"commands": len(replies), "max_abs_rad": error}


def gates_on_twin(gains: Gains, servo: Servo) -> dict[str, Any]:
    """A1's stability gates for ``gains`` on the twin's TRUE loop (now with the PLL) and true rigid model, plus the dead-band margin at
    the twin of record's rotor friction and at the stated (low) one."""

    truth = twin.j1_truth(**TWIN_OF_RECORD)
    model = given_model()
    loop = dataclasses.replace(stated_loop(model), rotor_coulomb_nm=truth.coulomb_nm)
    _, zeta = bandwidth_of(gains, model)
    return {"zeta": zeta, "gain_margin": gain_margin(model.inertia_kg_m2, model.viscous_nm_s_rad, gains, loop, model.stiffness_nm_rad),
            "gain_margin_rotor_alone": gain_margin(twin.MOTOR_SIDE_KG_M2, 0.0, gains, loop),
            "deadband_margin_twin": deadband_margin(gains, loop), "deadband_margin_stated": deadband_margin(gains, stated_loop(model))}


def ring_table(kp_scale: float, kd_scale: float, speeds=(10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0)) -> dict[str, Any]:
    """The twin of record per speed (spectrum kept), and the ensemble's ring count per speed."""

    from concurrent.futures import ProcessPoolExecutor  # noqa: PLC0415

    rows = []
    for speed in speeds:
        r = twin.ring_test(kp_scale, kd_scale, speed, twin.j1_truth(**TWIN_OF_RECORD))
        rows.append({"speed": speed, "ring": r.ring, "line_hz": r.line_hz, "line_deg": r.line_amp_deg, "pp_deg": r.pp_deg,
                     "rest_error_deg": r.rest_error_deg, "detector_deg_s2": r.detector_deg_s2})
    jobs = [(kp_scale, kd_scale, speed, member) for speed in speeds for member in ENSEMBLE]
    with ProcessPoolExecutor(max_workers=int(os.environ.get("PIDTUNA_WORKERS", "8"))) as pool:
        results = list(pool.map(_ensemble_job, jobs))
    per_speed = {speed: sum(1 for (s, ring, _) in results if s == speed and ring) for speed in speeds}
    worst_rest = max(abs(rest) for (_, _, rest) in results)
    return {"twin_of_record": rows, "ensemble_rings": per_speed, "ensemble_size": len(ENSEMBLE), "ensemble_worst_rest_deg": worst_rest}


def _ensemble_job(job: tuple) -> tuple[float, bool, float]:
    kp_scale, kd_scale, speed, member = job
    r = twin.ring_test(kp_scale, kd_scale, speed, twin.j1_truth(**member))
    return speed, bool(r.ring), (r.rest_error_deg if math.isfinite(r.rest_error_deg) else 0.0)


def spectrum(kp_scale: float, kd_scale: float, speed: float) -> dict[str, list[float]]:
    r = twin.ring_test(kp_scale, kd_scale, speed, twin.j1_truth(**TWIN_OF_RECORD))
    keep = (r.freq >= 5.0) & (r.freq <= 600.0)
    return {"hz": r.freq[keep].round(3).tolist(), "deg": r.spectrum[keep].tolist()}


def bench(objective: Objective, label: str, scales: tuple[float, float] = (twin.DEPLOYED_KP_SCALE, twin.DEPLOYED_KD_SCALE)) -> dict[str, Any]:
    """One bench from the board as found: stored 200 / 4 per rev x the per-command ``scales`` (what J1 runs now)."""
    from robot_skills.skills import tune_gains  # noqa: PLC0415

    RUN.mkdir(parents=True, exist_ok=True)
    folder = RUN / label
    folder.mkdir(exist_ok=True)
    servo = given_servo()
    targets = folder / "pid_targets.json"
    tune_gains.save_targets(targets, [servo], command_gain_scale={JOINT: {"kp": scales[0], "kd": scales[1]}})
    ledger = folder / "pid_tuning_ledger.jsonl"
    if ledger.exists():
        ledger.unlink()
    seed, seed_info = analytic_controller(servo.priors, servo.loop, objective)
    robot, backend = make_robot(twin.j1_truth(**TWIN_OF_RECORD), scales)
    started = time.perf_counter()
    run = tune_gains.run_tune_gains(robot, targets_path=targets, stage="bench", ledger_path=ledger, objective=objective, compare_feedforward=True,
                                    ff_only=True)
    seconds = time.perf_counter() - started
    report = run.report
    entry = report["joints"][JOINT]
    deployed = Gains(entry["deployed"]["kp"], entry["deployed"]["kd"])
    stored = {name: float(plain(value)) for name, value in robot.joints.settings().items()}
    out = {"label": label, "objective": dataclasses.asdict(objective), "result": str(run.result), "seconds": seconds, "commands": backend.writes,
           "configures": backend.configures, "seed": {"kp": seed.kp, "kd": seed.kd, "label": seed_info["label"]},
           "as_found": entry["as_found"], "deployed": entry["deployed"], "tuned": report.get("tuned"), "notes": report.get("notes"),
           "before": entry.get("before"), "after": entry.get("after"), "comparison": entry.get("comparison"),
           "board_stored_after": stored, "scales": {"kp": scales[0], "kd": scales[1]},
           "deployed_scales": {"kp": deployed.kp / twin.BOARD_KP_NM_RAD, "kd": deployed.kd / twin.BOARD_KD_NM_S_RAD},
           "report_result": report.get("result"), "last_error": run.state.blackboard.get("last_error"),
           "as_found_gates": entry.get("as_found_gates"), "kept_as_found": entry.get("kept_as_found"),
           "gates": gates_on_twin(deployed, servo)}
    print(json.dumps({k: out[k] for k in ("label", "result", "seconds", "commands", "seed", "as_found", "deployed", "deployed_scales", "gates")}, indent=1, default=str))
    return out


def bench_r5() -> dict[str, Any]:
    """The bench as the real run would be: the committed j1_targets.json (J1's own objective and keep gate), no run-wide objective, from
    the stock board (x14 / x16.8); then what it wrote: ring sweep, park error, gates."""

    from robot_skills.skills import tune_gains  # noqa: PLC0415

    folder = RUN / "r5"
    folder.mkdir(parents=True, exist_ok=True)
    ledger = folder / "pid_tuning_ledger.jsonl"
    if ledger.exists():
        ledger.unlink()
    robot, backend = make_robot(twin.j1_truth(**TWIN_OF_RECORD))
    started = time.perf_counter()
    run = tune_gains.run_tune_gains(robot, targets_path=TARGETS_FILE, stage="bench", ledger_path=ledger, compare_feedforward=True, ff_only=True)
    seconds = time.perf_counter() - started
    entry = run.report["joints"][JOINT]
    written = Gains(entry["deployed"]["kp"], entry["deployed"]["kd"])
    memory = dict(run.state.blackboard.get("pid_gains", {}).get(JOINT, {}))
    scales = {"kp": written.kp / twin.BOARD_KP_NM_RAD, "kd": written.kd / twin.BOARD_KD_NM_S_RAD}
    stored = {name: float(plain(value)) for name, value in robot.joints.settings().items()}
    out = {"result": str(run.result), "report_result": run.report.get("result"), "last_error": run.state.blackboard.get("last_error"),
           "seconds": seconds, "commands": backend.writes, "configures": backend.configures, "as_found": entry["as_found"],
           "kept_as_found": entry.get("kept_as_found"), "as_found_unsafe": memory.get("as_found_unsafe", entry.get("as_found_unsafe")),
           "as_found_gates": entry.get("as_found_gates"), "seed": entry.get("seed"), "deployed": entry["deployed"], "deployed_scales": scales,
           "board_stored_after": stored, "before": entry.get("before"), "after": entry.get("after"), "comparison": entry.get("comparison"),
           "notes": run.report.get("notes"), "memory": {k: v for k, v in memory.items() if k != "document"},
           "gates": gates_on_twin(written, given_servo()), "park_error_real_deg": math.degrees(REAL_PARK_BAND_NM / written.kp),
           "rings": ring_table(scales["kp"], scales["kd"]), "spectrum_20": spectrum(scales["kp"], scales["kd"], 20.0)}
    print("bench_r5", json.dumps({k: v for k, v in out.items() if k not in ("spectrum_20", "comparison", "notes")}, default=str)[:3000])
    return out


def main(what: str) -> None:
    results = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    if what in ("parity", "all"):
        results["parity"] = parity()
    if what in ("oracle", "all"):
        results["oracle"] = {"as_deployed": ring_table(14.0, 16.8), "relief_x6": ring_table(14.0, 6.0),
                             "gates_as_deployed": gates_on_twin(twin.gains_of(14.0, 16.8), given_servo()),
                             "spectrum_as_deployed_20": spectrum(14.0, 16.8, 20.0), "spectrum_as_deployed_6": spectrum(14.0, 16.8, 6.0)}
        print(json.dumps({k: v for k, v in results["oracle"].items() if not k.startswith("spectrum")}, indent=1, default=str))
    if what in ("bench", "all"):
        contract = Objective()  # A1's band 0.65-1.00
        soft = Objective(damping_ratio=0.55)  # band 0.40-0.75; Zach (relayed 2026-12-08): softer and less damped is fine
        relief = (twin.RELIEF_KP_SCALE, twin.RELIEF_KD_SCALE)
        # WHY two starts: from the stock x14 / x16.8 the tune keeps the board as found (its cost cannot see a 127 Hz ring aliased into
        # a 50 Hz log, and a keep is not gated on the stated loop's bounds: contract §11 R3 / §12, Zach's call); from the relief the arm
        # runs now (x14 / x6), the as found fails the damping band and the tune must deliver
        results["bench_contract"] = bench(contract, "contract_band")
        results["bench_soft"] = bench(soft, "soft_band")
        results["bench_contract_relief"] = bench(contract, "contract_band_from_relief", relief)
        results["bench_soft_relief"] = bench(soft, "soft_band_from_relief", relief)
    if what in ("rings", "all"):
        for key in ("bench_contract", "bench_soft", "bench_contract_relief", "bench_soft_relief"):
            if key in results and not results[key].get("kept_as_found"):
                scales = results[key]["deployed_scales"]
                results[key]["rings"] = ring_table(scales["kp"], scales["kd"])
                results[key]["spectrum_20"] = spectrum(scales["kp"], scales["kd"], 20.0)
                print(key, json.dumps(results[key]["rings"], default=str))
    if what in ("targets", "r5", "all"):
        write_targets(TARGETS_FILE)
        print("wrote", TARGETS_FILE)
    if what in ("r5", "all"):
        results["bench_r5"] = bench_r5()
    if what in ("seeds", "all"):
        # The analytic seeds of the stated loop (PLL + dead band) under each band: the gains the tune starts from, swept for rings
        servo = given_servo()
        for key, objective in (("seed_contract", Objective()), ("seed_soft", Objective(damping_ratio=0.55))):
            seed, info = analytic_controller(servo.priors, servo.loop, objective)
            scales = {"kp": seed.kp / twin.BOARD_KP_NM_RAD, "kd": seed.kd / twin.BOARD_KD_NM_S_RAD}
            results[key] = {"gains": {"kp": seed.kp, "kd": seed.kd}, "scales": scales, "label": info["label"], "gates": gates_on_twin(seed, servo),
                            "rings": ring_table(scales["kp"], scales["kd"]), "spectrum_20": spectrum(scales["kp"], scales["kd"], 20.0),
                            "park_error_real_deg": math.degrees(REAL_PARK_BAND_NM / seed.kp)}
            print(key, json.dumps({k: v for k, v in results[key].items() if k != "spectrum_20"}, default=str))
    RUN.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(results, indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
