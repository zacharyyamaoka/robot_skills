"""Acceptance ruler for the TuneGains skill on the simulated CAN 11 pendulum: docs/TUNE_GAINS_CONTRACT.md.

FROZEN 2026-12-02, written before the skill: the builder may not edit this file. Every test here is red until
`robot_skills.skills.tune_gains` and its trees exist; the reason must be that, never a broken ruler.

What it holds (Zach, 2026-12-02, "finish PID"): a behaviour-tree skill dropped onto a robot tunes kp and kd at the bench from the
model's analytic seed, keeps the model untouched, saves the result to memory, writes the board (backup, restore), compares FF only /
FB only / FF+FB, and improves the gains at deployment from the logs the robot already made, behind a canary.

How it measures: the robot is a `HardwareInterface` over `PendulumBoardBackend`, a per-command-period pendulum whose loop is pidtuna's
`ServoSim` rigid loop (same tape: within one encoder count), with a hidden TRUTH a little off the GIVEN model (contract §8). Every gate is
re-measured by the ruler itself: its own held-out tapes (seed 7), its own referee plant on the truth, pidtuna's oracle on that referee.
Nothing the skill reports about its own quality is trusted except where a test says so.

Runtime: the bench tree runs once per module (`bench` fixture, two tunes: FF on and FF off); the file should finish in <= 10 min here.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import random
import time
import zlib
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from dataclass_values import Value, plain
from robot_behaviour_tree.repo import Repo
from robot_behaviour_tree.robot import SequenceRobot
from robot_behaviour_tree.run import BehaviorTree
from robot_msgs.behavior import BTState
from robot_msgs.control import HardwareInterface, JointTable, ServoState
from robot_msgs.control import Servo as TableServo
from robot_msgs.robot import RobotConfig, RobotCopy
from robot_msgs.std import Header

# WHY one worker: pidtuna's ServoSim may open a process pool (the skill's deployed twin); a test keeps everything in-process
os.environ.setdefault("PIDTUNA_WORKERS", "1")

REPO = Path(__file__).resolve().parents[2] / "src" / "robot_skills"
TAU = 2.0 * math.pi

# ------------------------------------------------------------------------------------------------ the pendulum, given and true

JOINT = "can11_hinge"  # the twin's hinge name for CAN 11 (sim2real.hardware.pendulum.JOINT)
CAN_ID = 11
BOTTOM_RAD = 0.26  # the hanging bottom of record (pendulum_can11 config: bottom_board_rad 0.263)
ORIGIN_RAD = BOTTOM_RAD + 0.5  # WHY off the bottom: gravity loads the joint there (4.24 sin 0.5 = 2.0 N.m), as a working pose does
TRAVEL_RAD = 0.5
MAX_SPEED_RAD_S = 3.0
TORQUE_CAP_NM = 12.6  # the runner's cap ceiling for CAN 11 (pendulum_can11 config/hardware.py torque_cap_nm)
COMMAND_RATE_HZ = 100.0
DEPLOYMENT_MOTEUS_KP_KD = (800.0, 12.0)  # the board of record, N.m/rev and N.m.s/rev at the output (pendulum_can11 config/hardware.py)
DETUNE = 0.5  # the as-found board runs half the deployment's kp and kd: a detuned start the tune must climb out of

GIVEN_INERTIA_KG_M2 = 0.14  # CAN 11 station of record (sim2real pendulum_acceptance._can11: "the axis inertia of record")
GIVEN_VISCOUS_NM_S_RAD = 0.05
GIVEN_COULOMB_NM = 0.8
GIVEN_GRAVITY_NM = 4.24  # CAD: 1.99 kg x 9.81 x 0.217 m


@dataclass(frozen=True)
class PendulumTruth:
    """The hidden joint (output frame, SI): gravity torque gravity_nm sin(q - bottom_rad). The skill never sees this."""

    inertia_kg_m2: float = GIVEN_INERTIA_KG_M2 * 1.05  # +5 %
    viscous_nm_s_rad: float = GIVEN_VISCOUS_NM_S_RAD * 1.2
    coulomb_nm: float = GIVEN_COULOMB_NM * 1.2  # kinetic level
    static_nm: float = 1.2  # breakaway
    stribeck_speed_rad_s: float = 0.2
    gravity_nm: float = 4.41  # +4 %: the 2026-11-15 measurement read 4.42 where the CAD says 4.24
    bottom_rad: float = BOTTOM_RAD
    torque_bandwidth_hz: float = 200.0  # the rack's configured current loop (sim2real calibration.pid_tune TORQUE_BANDWIDTH_HZ)
    velocity_filter_hz: float = 400.0
    measurement_delay_s: float = 0.0005
    encoder_counts_per_output_rev: float = 163840.0  # 14-bit rotor encoder through 10:1
    velocity_noise_rad_s: float = 0.003  # NOT stated in the targets file (a description states no sensor noise)
    loop_hz: float = 4000.0
    torque_cap_nm: float = TORQUE_CAP_NM

    @property
    def gravity_sin_nm(self) -> float:
        return self.gravity_nm * math.cos(self.bottom_rad)

    @property
    def gravity_cos_nm(self) -> float:
        return -self.gravity_nm * math.sin(self.bottom_rad)


TRUTH = PendulumTruth()

# ------------------------------------------------------------------------------------------------ thresholds (contract §9)

COST_RATIO_MAX = 0.90  # WHY: Objective.min_improvement 0.10, the tuner's own bar for "better"
REGRET_MAX = 0.15  # pidtuna contract §5: single joint, against the search ideal on the truth
MIN_BENCH_COMMANDS = 3000  # WHY: identification alone is ~40 s of tape at 100 Hz (4000 commands); a private-twin tune sends none
SEED_REL_TOL = 1e-6
BOARD_REL_TOL = 1e-12
HELD_OUT_SEED = 7  # WHY 7: the tuner draws evaluation tapes from seeds 0 and 1; 7 is a set it never chose on
DEPLOYMENT_TAPE_SEED = 21
DEPLOYED_KD_SCALE = 0.5  # the deployment runs at kd x0.5 of the bench result: deliberately off
BAD_KP_SCALE, BAD_KD_SCALE = 0.35, 0.15  # the injected bad proposal: under-damped and soft (prototype: live cost 1.84x the logged)
CANARY_SHARE = 0.5  # pidtuna finetune: keep if the live cost is at least halfway to the prediction

KP_KEY, KD_KEY = f"{JOINT}.kp_nm_rad", f"{JOINT}.kd_nm_s_rad"  # contract §6: the board's gains as HardwareInterface settings

# ------------------------------------------------------------------------------------------------ the pendulum board (physics)


class PendulumBoard:
    """A moteus-style position loop on the hidden pendulum, advanced one command period per command.

    Per board tick (1 / loop_hz): the control position integrates the commanded velocity, the delayed and quantized encoder and
    the filtered, noisy velocity feed tau = -(kp (q_seen - q_ctrl) + kd (qd_seen - qd_ctrl)) + ff, clamped to the cap, behind a
    first-order current loop; the joint has gravity, viscous and stick-slip (Stribeck) friction, semi-implicit Euler. The same loop
    as pidtuna ServoSim's rigid branch, so pidtuna's oracle reads this plant as it reads its own.

    The reply to a command is the board's measurement on the tick that command latched (moteus answers a command with a query).
    """

    def __init__(self, truth: PendulumTruth, *, period_s: float, initial_rad: float, kp: float, kd: float, seed: int = 0):
        self.truth = truth
        self.period_s = float(period_s)
        self.kp, self.kd = float(kp), float(kd)
        self.dt_s = 1.0 / truth.loop_hz
        self.ticks_per_command = int(round(self.period_s * truth.loop_hz))
        delay_ticks = int(round(truth.measurement_delay_s * truth.loop_hz))
        self.quantum_rad = TAU / truth.encoder_counts_per_output_rev if truth.encoder_counts_per_output_rev else 0.0
        self.lag_alpha = 1.0 - math.exp(-TAU * truth.torque_bandwidth_hz * self.dt_s)
        self.filter_alpha = 1.0 - math.exp(-TAU * truth.velocity_filter_hz * self.dt_s)
        self.noise = random.Random(seed)
        self.position_rad, self.velocity_rad_s, self.applied_nm, self.filtered_rad_s = float(initial_rad), 0.0, 0.0, 0.0
        self.history = deque([float(initial_rad)] * (delay_ticks + 1), maxlen=delay_ticks + 1)
        self.seen_previous_rad = self._quantized(float(initial_rad))
        self.started = False
        self.time_s = 0.0
        self.reply = (self._quantized(float(initial_rad)), 0.0, 0.0)
        self.reply_time_s = 0.0

    def _quantized(self, value: float) -> float:
        return math.floor(value / self.quantum_rad + 0.5) * self.quantum_rad if self.quantum_rad else value

    def step(self, position_rad: float, velocity_rad_s: float, feedforward_nm: float, kp: float, kd: float, cap_nm: float,
             limp: bool = False) -> tuple[float, float, float]:
        """Latch one command and play one period; returns the reply (q, qd, tau requested) from the latch tick."""
        truth = self.truth
        dt_s, inertia, viscous = self.dt_s, truth.inertia_kg_m2, truth.viscous_nm_s_rad
        kinetic, static = truth.coulomb_nm, truth.static_nm
        stribeck_excess = static - kinetic
        inverse_stribeck_sq = 1.0 / truth.stribeck_speed_rad_s**2
        gravity_sin, gravity_cos, noise_rms = truth.gravity_sin_nm, truth.gravity_cos_nm, truth.velocity_noise_rad_s
        position, velocity, applied, filtered = self.position_rad, self.velocity_rad_s, self.applied_nm, self.filtered_rad_s
        seen_previous, history, quantum = self.seen_previous_rad, self.history, self.quantum_rad
        control_position, control_velocity = position_rad, velocity_rad_s
        reply = None
        for _tick in range(self.ticks_per_command):
            seen = history[0]
            if quantum:
                seen = math.floor(seen / quantum + 0.5) * quantum
            if self.started:
                filtered += self.filter_alpha * ((seen - seen_previous) / dt_s - filtered)
            self.started = True
            seen_previous = seen
            seen_velocity = filtered + (self.noise.gauss(0.0, noise_rms) if noise_rms else 0.0)
            control_position += control_velocity * dt_s
            if limp:
                requested = 0.0
            else:
                requested = -(kp * (seen - control_position) + kd * (seen_velocity - control_velocity)) + feedforward_nm
                requested = cap_nm if requested > cap_nm else -cap_nm if requested < -cap_nm else requested
            if reply is None:
                reply = (seen, seen_velocity, requested)
            applied += self.lag_alpha * (requested - applied)
            drive = applied - (gravity_sin * math.sin(position) + gravity_cos * math.cos(position))
            if velocity == 0.0:
                next_velocity = 0.0 if -static <= drive <= static else dt_s * (drive - math.copysign(static, drive)) / inertia
            else:
                speed = abs(velocity)
                friction = kinetic + stribeck_excess * math.exp(-speed * speed * inverse_stribeck_sq) if stribeck_excess else kinetic
                next_velocity = velocity + dt_s * (drive - math.copysign(friction, velocity) - viscous * velocity) / inertia
                if next_velocity * velocity <= 0.0:
                    # crossed zero: it sticks unless the drive breaks away again (Karnopp), as ServoSim
                    next_velocity = 0.0 if -static <= drive <= static else velocity + dt_s * (drive - viscous * velocity) / inertia
            velocity = next_velocity
            position += velocity * dt_s
            history.append(position)
        self.position_rad, self.velocity_rad_s, self.applied_nm, self.filtered_rad_s = position, velocity, applied, filtered
        self.seen_previous_rad = seen_previous
        self.reply, self.reply_time_s = reply, self.time_s
        self.time_s += self.period_s
        return reply


def _command_value(values: Any, index: int, default: float) -> float:
    """values[index], or `default` when the array is absent or NaN (robot_msgs ServoCommand: NaN = the board's default)."""
    if values is None:
        return default
    value = float(values[index])
    return default if math.isnan(value) else value


class PendulumBoardBackend:
    """A robot_msgs `HardwareBackend` for one pendulum joint: one command period per `write`, the reply on `read`, the board's
    kp / kd as settings (`configure` is a runtime write). It counts every command and every configure the skill sends.

    WHY no ground truth on read (even simulated): the skill must work from what a real board reports.
    """

    def __init__(self, config: PendulumBoardConfig, key: str, joint: str):
        self.simulated = bool(config.simulated)
        self.period_s = 1.0 / COMMAND_RATE_HZ
        self.key, self.joint = key, joint
        self.board = PendulumBoard(config.truth, period_s=self.period_s, initial_rad=config.initial_rad, kp=config.kp_nm_rad,
                                   kd=config.kd_nm_s_rad, seed=config.seed)
        self.writes = 0
        self.configures = 0
        self.configured: list[dict[str, float]] = []
        self.sequence = 0

    def read(self) -> ServoState:
        position, velocity, effort = self.board.reply
        self.sequence += 1
        return ServoState(name=(self.key,), position=np.array([position]), velocity=np.array([velocity]), effort=np.array([effort]),
                          seq=self.sequence, header=Header(stamp=self.board.reply_time_s), truth=None)

    def write(self, command: Any, defines: Any = None) -> None:
        if self.key not in command.name:
            raise ValueError(f"the pendulum board answers {self.key!r}, the command names {command.name}")
        index = command.name.index(self.key)
        mode = "position" if command.mode is None else str(command.mode[index])
        position = float(command.position[index])
        velocity = _command_value(command.velocity, index, 0.0)
        cap = min(TORQUE_CAP_NM, _command_value(command.max_effort, index, TORQUE_CAP_NM))
        limp = mode != "position" or cap <= 0.0
        if not limp and math.isnan(position):
            # velocity mode (robot_msgs: NaN position = no position target): the control position starts at the last reply
            limp = command.velocity is None or math.isnan(float(command.velocity[index]))
            position = self.board.reply[0]
        self.writes += 1
        self.board.step(position, velocity, _command_value(command.feedforward_effort, index, 0.0),
                        _command_value(command.stiffness, index, self.board.kp), _command_value(command.damping, index, self.board.kd),
                        cap, limp)

    def settings(self) -> dict[str, float]:
        return {f"{self.joint}.kp_nm_rad": self.board.kp, f"{self.joint}.kd_nm_s_rad": self.board.kd}

    def configure(self, **values: float) -> None:
        self.configures += 1
        self.configured.append(dict(values))
        for name, value in values.items():
            if name == f"{self.joint}.kp_nm_rad":
                self.board.kp = float(value)
            elif name == f"{self.joint}.kd_nm_s_rad":
                self.board.kd = float(value)
            else:
                raise ValueError(f"no setting {name!r} on the pendulum board")

    def close(self) -> None:
        pass


@dataclass(frozen=True)
class PendulumBoardConfig:
    """The `BackendConfig` that builds `PendulumBoardBackend` and declares its two settings (contract §6)."""

    kp_nm_rad: float
    kd_nm_s_rad: float
    simulated: bool = True
    seed: int = 0
    initial_rad: float = BOTTOM_RAD  # WHY the bottom: a board that has sent nothing yet hangs there, at rest
    truth: PendulumTruth = TRUTH

    def settings(self) -> dict[str, Any]:
        # WHY no upper bound: the ruler sets no cap on the gains; the analytic bounds and the live gates hold the tune (pidtuna amendment 3)
        return {KP_KEY: Value(float(self.kp_nm_rad), "N.m/rad", low=0.0, source="the sim board's position-loop kp at the output"),
                KD_KEY: Value(float(self.kd_nm_s_rad), "N.m.s/rad", low=0.0, source="the sim board's position-loop kd at the output")}

    def build(self, rd: Any, config: Any, parameters: Any = None) -> PendulumBoardBackend:
        joint = config.joints.names[0]
        return PendulumBoardBackend(self, config.joints.key(joint), joint)


@dataclass
class Rig:
    """One robot copy on one pendulum board: what a test hands the skill, and the backend it counts on."""

    robot: Any
    interface: HardwareInterface
    backend: PendulumBoardBackend
    description: dict
    parameters: dict | None


def make_rig(kp: float, kd: float, *, simulated: bool = True, seed: int = 0) -> Rig:
    # WHY a mutable description: the skill can reach it, so "untouched" is a real check (contract §1)
    description = {"name": "pendulum_can11 (sim copy)", "joints": [JOINT], "board": "moteus r4.11, 10:1 planetary"}
    parameters = {"can11.armature_kg_m2": GIVEN_INERTIA_KG_M2, "can11.gravity_nm": GIVEN_GRAVITY_NM}
    table = JointTable(joints={JOINT: TableServo(can_id=CAN_ID)})
    config = RobotConfig.for_hardware("pendulum_can11_sim" if simulated else "pendulum_can11_real_kind", table)
    interface = HardwareInterface.from_robot_description(
        description, PendulumBoardConfig(kp_nm_rad=kp, kd_nm_s_rad=kd, simulated=simulated, seed=seed), config=config)
    robot = SequenceRobot(RobotCopy(description, config, parameters), joints=interface, devices={"joints": interface})
    return Rig(robot=robot, interface=interface, backend=interface.backend, description=description, parameters=parameters)


def board_gains(rig: Rig) -> tuple[float, float]:
    """kp, kd as the board reports them through the HardwareInterface (the ruler's own read, not the skill's)."""
    settings = rig.interface.settings()
    return float(plain(settings[KP_KEY])), float(plain(settings[KD_KEY]))


# ------------------------------------------------------------------------------------------------ pidtuna-side yardsticks


def _pidtuna():
    import pidtuna  # noqa: PLC0415  WHY lazy: the skill is imported first in every test, so a red test names the skill

    return pidtuna


def deployment_gains():
    from pidtuna import Gains  # noqa: PLC0415

    return Gains.from_moteus(*DEPLOYMENT_MOTEUS_KP_KD)


def as_found_gains():
    return deployment_gains().scaled(DETUNE, DETUNE)


def given_model(inertia_kg_m2: float = GIVEN_INERTIA_KG_M2):
    """The calibrated model the skill is handed (contract §8), with gravity's spring at the origin (what the closed form subtracts)."""
    from pidtuna import PlantModel  # noqa: PLC0415

    model = PlantModel(inertia_kg_m2=inertia_kg_m2, viscous_nm_s_rad=GIVEN_VISCOUS_NM_S_RAD, coulomb_nm=GIVEN_COULOMB_NM,
                       gravity_sin_nm=GIVEN_GRAVITY_NM * math.cos(BOTTOM_RAD), gravity_cos_nm=-GIVEN_GRAVITY_NM * math.sin(BOTTOM_RAD),
                       source="CAN 11 station of record + CAD (the ruler's given model)")
    return dataclasses.replace(model, stiffness_nm_rad=model.gravity_stiffness_at(ORIGIN_RAD))


def stated_loop(model):
    """The board's loop as its configuration states it: the truth's configuration, no sensor noise (a description states none)."""
    from pidtuna.analytic import LoopModel  # noqa: PLC0415

    load = model.gravity_sin_nm * math.sin(ORIGIN_RAD) + model.gravity_cos_nm * math.cos(ORIGIN_RAD)
    return LoopModel(delay_s=TRUTH.measurement_delay_s, torque_bandwidth_hz=TRUTH.torque_bandwidth_hz, velocity_filter_hz=TRUTH.velocity_filter_hz,
                     loop_hz=TRUTH.loop_hz, velocity_noise_rad_s=0.0, position_quantum_rad=TAU / TRUTH.encoder_counts_per_output_rev,
                     torque_cap_nm=TORQUE_CAP_NM, travel=TRAVEL_RAD, gravity_load_nm=load, origin_rad=ORIGIN_RAD)


def given_servo(inertia_kg_m2: float = GIVEN_INERTIA_KG_M2):
    """The targets-file entry for the pendulum (contract §2). Its gains field is the as-found board's (the skill reads the board)."""
    from pidtuna import Envelope, Servo  # noqa: PLC0415

    model = given_model(inertia_kg_m2)
    return Servo(name=JOINT, gains=as_found_gains(), envelope=Envelope(travel_rad=TRAVEL_RAD, max_speed_rad_s=MAX_SPEED_RAD_S, origin_rad=ORIGIN_RAD),
                 torque_limit_nm=TORQUE_CAP_NM, command_rate_hz=COMMAND_RATE_HZ, can_id=CAN_ID, priors=model, loop=stated_loop(model),
                 feedforward=model.feedforward(), part="moteus r4.11 + 10:1 planetary (sim)")


def pidtuna_truth(truth: PendulumTruth):
    """The truth in pidtuna's terms, for its oracle (`oracle.true_model` / `true_loop` read `plant.truth`)."""
    from pidtuna.plants.servo_sim import Truth  # noqa: PLC0415

    return Truth(inertia_kg_m2=truth.inertia_kg_m2, viscous_nm_s_rad=truth.viscous_nm_s_rad, coulomb_nm=truth.coulomb_nm, static_nm=truth.static_nm,
                 stribeck_speed_rad_s=truth.stribeck_speed_rad_s, gravity_sin_nm=truth.gravity_sin_nm, gravity_cos_nm=truth.gravity_cos_nm,
                 torque_bandwidth_hz=truth.torque_bandwidth_hz, velocity_filter_hz=truth.velocity_filter_hz,
                 encoder_counts_per_output_rev=truth.encoder_counts_per_output_rev, measurement_delay_s=truth.measurement_delay_s,
                 velocity_noise_rad_s=truth.velocity_noise_rad_s, loop_hz=truth.loop_hz)


class RefereePlant:
    """The ruler's own pidtuna `Plant` on the truth: a fresh `PendulumBoard` per tape, 0.3 s held at the origin, then one command per
    tape row (pidtuna ServoSim's procedure). It knows its truth, so pidtuna's oracle grades on it. The skill never sees it."""

    torque_sample_phase = 0.0  # each row's torque is the one requested on the tick its command latched

    def __init__(self, servo: Any, truth: PendulumTruth = TRUTH, seed: int = 0):
        self.servo, self.pendulum, self.seed = servo, truth, seed
        self.truth = pidtuna_truth(truth)

    def with_seed(self, seed: int) -> RefereePlant:
        return RefereePlant(self.servo, self.pendulum, seed)

    def run(self, tape: Any, controller: Any) -> Any:
        from pidtuna import tapes as tape_math  # noqa: PLC0415
        from pidtuna.types import Trace  # noqa: PLC0415

        servo = self.servo
        origin = servo.envelope.origin_rad or 0.0
        rows = int(tape_math.duration_s(tape) * COMMAND_RATE_HZ + 1e-9) + 1
        times = np.arange(rows) / COMMAND_RATE_HZ
        relative, velocity_ref, acceleration_ref = tape_math.render(tape, times)
        position_ref = relative + origin
        feedforward = np.asarray(controller.feedforward.torque(position_ref, velocity_ref, acceleration_ref), float)
        hold_feedforward = float(controller.feedforward.torque(origin, 0.0, 0.0))
        gains = controller.gains
        board = PendulumBoard(self.pendulum, period_s=1.0 / COMMAND_RATE_HZ, initial_rad=origin, kp=gains.kp, kd=gains.kd,
                              seed=self.seed * 7919 + zlib.crc32(tape.name.encode()))
        for _ in range(int(round(0.3 * COMMAND_RATE_HZ))):
            board.step(origin, 0.0, hold_feedforward, gains.kp, gains.kd, TORQUE_CAP_NM)
        log = np.zeros((rows, 3))
        reason, logged = "complete", rows
        travel_limit, speed_limit = servo.envelope.travel_rad + 0.15, 1.5 * servo.envelope.max_speed_rad_s + 0.5  # ServoSim's abort rule
        for row in range(rows):
            log[row] = board.step(float(position_ref[row]), float(velocity_ref[row]), float(feedforward[row]), gains.kp, gains.kd, TORQUE_CAP_NM)
            if abs(board.position_rad - origin) > travel_limit or abs(board.velocity_rad_s) > speed_limit:
                reason, logged = ("travel" if abs(board.position_rad - origin) > travel_limit else "overspeed"), row + 1
                break
        return Trace(tape=tape, controller=controller, t=times[:logged], q=log[:logged, 0], qd=log[:logged, 1], tau_nm=log[:logged, 2],
                     q_target=position_ref[:logged], qd_target=velocity_ref[:logged], tau_ff_nm=feedforward[:logged],
                     torque_cap_nm=servo.torque_cap_nm, reason=reason, source="ruler referee (hidden truth)")


def held_out_tapes(servo: Any) -> list:
    from pidtuna import tapes as tape_math  # noqa: PLC0415

    return [tape_math.within_torque(tape, servo, servo.priors) for tape in tape_math.evaluation(servo, seed=HELD_OUT_SEED)]


def scores_on_truth(servo: Any, controllers: list, tapes: list, repeats: int) -> list:
    """Each controller's pidtuna Score on the truth over `tapes`, `repeats` noise seeds (pidtuna tune.evaluate)."""
    from pidtuna.tune import evaluate  # noqa: PLC0415

    return [result for result, _ in evaluate(RefereePlant(servo), controllers, tapes, repeats)]


def deployment_logs(servo: Any, gains: Any, *, seed: int) -> list:
    """What a deployment at `gains` (feed-forward on) logs over its repeated paths: pick-place and cycle tapes, twice each."""
    from pidtuna import tapes as tape_math  # noqa: PLC0415
    from pidtuna.types import Controller  # noqa: PLC0415

    tapes = [tape_math.within_torque(tape, servo, servo.priors)
             for tape in tape_math.evaluation(servo, seed=DEPLOYMENT_TAPE_SEED, classes=("pickplace", "cycle"))]
    controller = Controller(gains, servo.feedforward, label="deployment")
    return [RefereePlant(servo, seed=seed + repeat).run(tape, controller) for repeat in range(2) for tape in tapes]


def relative_cost(candidate: Any, reference: Any) -> float:
    """pidtuna's cost of `candidate` over the reference's own cost (1.0 = as good as the reference, lower is better)."""
    from pidtuna import Objective  # noqa: PLC0415
    from pidtuna.tune import cost  # noqa: PLC0415

    objective = Objective()
    return cost(candidate, reference, objective) / cost(reference, reference, objective)


# ------------------------------------------------------------------------------------------------ fingerprints, memory, ledgers


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def model_fingerprints(targets_path: Path, rig: Rig) -> dict[str, str]:
    """Everything that IS the model: the targets file's bytes, the copy's description and parameters (contract §1)."""
    canonical = lambda value: json.dumps(value, sort_keys=True, default=str).encode()  # noqa: E731
    return {"targets_file": _sha(Path(targets_path).read_bytes()), "description": _sha(canonical(rig.description)),
            "copy_description": _sha(canonical(dict(rig.robot.robot_copy.description))),
            "copy_parameters": _sha(canonical(dict(rig.robot.robot_copy.parameters or {})))}


def with_ledger_copy(state: BTState, folder: Path, name: str = "ledger.jsonl") -> tuple[BTState, Path]:
    """The same memory pointing at a private copy of its ledger, so a test counts only its own records."""
    source = Path(state.blackboard["pid_tuning_ledger"])
    copy = folder / name
    copy.write_bytes(source.read_bytes() if source.exists() else b"")
    blackboard = {key: value for key, value in state.blackboard.items()}
    blackboard["pid_tuning_ledger"] = str(copy)
    return BTState(tree_id=state.tree_id, blackboard=blackboard, tick=state.tick, clock_s=state.clock_s), copy


def ledger_records(path: Path) -> list:
    from pidtuna.tiers import Ledger  # noqa: PLC0415

    return Ledger(path).records()


def gains_of(entry: Any):
    from pidtuna import Gains  # noqa: PLC0415

    return Gains(kp=float(entry["kp"]), kd=float(entry["kd"]))


def utc_stamp(text: str) -> datetime:
    stamp = datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    assert stamp.utcoffset() == timedelta(0), f"stamp {text!r} is not UTC"
    return stamp


def equal_counting_nan(left: Any, right: Any) -> bool:
    """`==`, field for field through dataclasses, mappings, sequences and arrays, except that NaN equals NaN.

    WHY: pidtuna's PlantModel defaults `residual_nm` and `condition` to NaN, and from Python 3.13 a dataclass's `==` compares field by
    field, so `model == dataclasses.replace(model)` is False and no loader could pass a plain `==` (the builder found it, 2026-12-02).
    Still strict: a dropped, renamed or changed field, or a different type, is unequal.
    """
    if dataclasses.is_dataclass(left) and not isinstance(left, type):
        return type(left) is type(right) and all(
            equal_counting_nan(getattr(left, item.name), getattr(right, item.name)) for item in dataclasses.fields(left))
    if isinstance(left, dict):
        return isinstance(right, dict) and left.keys() == right.keys() and all(
            equal_counting_nan(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)):
        return type(left) is type(right) and len(left) == len(right) and all(
            equal_counting_nan(left_item, right_item) for left_item, right_item in zip(left, right))
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        return isinstance(left, np.ndarray) and isinstance(right, np.ndarray) and left.shape == right.shape and bool(
            np.array_equal(left, right, equal_nan=left.dtype.kind in "fc"))
    if isinstance(left, float) and isinstance(right, float) and math.isnan(left) and math.isnan(right):
        return True
    return bool(left == right)


# ------------------------------------------------------------------------------------------------ the one bench run


@dataclass
class BenchRun:
    state: BTState
    result: str
    rig: Rig
    servo: Any
    targets_path: Path
    ledger_path: Path
    fingerprints_before: dict
    fingerprints_after: dict
    writes: int
    configures: int
    seconds: float
    folder: Path
    notes: list = field(default_factory=list)

    @property
    def report(self) -> Any:
        return self.state.blackboard["pid_tuning_report"]

    @property
    def memory(self) -> Any:
        return self.state.blackboard["pid_gains"][JOINT]


@pytest.fixture(scope="module")
def bench(tmp_path_factory) -> BenchRun:
    """The TuneGains TREE (not the Python entry) ticked to done with stage "bench" on the as-found board: the drop-and-run path."""
    from robot_skills.skills import tune_gains  # today: ModuleNotFoundError, the skill does not exist yet

    folder = tmp_path_factory.mktemp("tune_gains_bench")
    servo = given_servo()
    targets_path = folder / "pid_targets.json"
    tune_gains.save_targets(targets_path, [servo])
    ledger_path = folder / "pid_tuning_ledger.jsonl"
    as_found = as_found_gains()
    rig = make_rig(as_found.kp, as_found.kd)
    before = model_fingerprints(targets_path, rig)
    tree = BehaviorTree(Repo.load(REPO), "TuneGains", robot=rig.robot)
    tree.set_state(BTState(tree_id="TuneGains", blackboard={"stage": "bench", "pid_targets_path": str(targets_path),
                                                            "pid_tuning_ledger": str(ledger_path)}))
    started = time.perf_counter()
    state = tree.run_until_done()
    seconds = time.perf_counter() - started
    return BenchRun(state=state, result=tree.result, rig=rig, servo=servo, targets_path=targets_path, ledger_path=ledger_path,
                    fingerprints_before=before, fingerprints_after=model_fingerprints(targets_path, rig), writes=rig.backend.writes,
                    configures=rig.backend.configures, seconds=seconds, folder=folder)


# ------------------------------------------------------------------------------------------------ A0: the trees and leaves exist


def test_a0_trees_and_leaves_are_in_the_repo():
    """Fails: a Python function with no tree (the skill must drop into a behaviour tree). Cheap; runs before the bench."""
    from robot_skills.skills import tune_gains  # noqa: F401  today: ModuleNotFoundError

    repo = Repo.load(REPO)
    for tree_id in ("TuneGains", "TuneGainsBench", "TuneGainsDeployed", "EnsureGainsTuned"):
        assert tree_id in repo.subtrees, f"tree {tree_id} missing from {REPO}"
    for leaf_id in ("IsGainsTuned", "IsBoardAtGains", "TuneOnTrajectories", "BackupBoardGains", "WriteBoardGains", "RecordTuning",
                    "IsCanaryPending", "ProposeFromLogs", "JudgeCanary", "StageIs"):
        assert leaf_id in repo.leaves, f"leaf {leaf_id} missing from {REPO}"
    xml = (REPO / "skills" / "trees" / "TuneGains.xml").read_text()
    assert "stage" in xml, "TuneGains takes its stage (bench | deployed) as an input"


# ------------------------------------------------------------------------------------------------ A1: bench on the pendulum


def test_a1_bench_tunes_the_pendulum_from_a_detuned_start(bench):
    """From 0.5x the deployment's kp/kd the bench tree must land near the best PD the rules allow on the hidden truth.

    Fails: "return the as-found gains" (cost ratio 1.0 > 0.90; no seed event); "deploy the analytic seed, no tuning" (fewer than
    MIN_BENCH_COMMANDS commands); "tune offline on a private twin" (same); "crank kp until it rings" (gain margin, damping, ringing);
    "start from the as-found gains, not the model" (first candidate is not the analytic seed).
    """
    from robot_skills.skills import tune_gains  # noqa: F401
    from pidtuna import Gains, Objective, TuningLog  # noqa: PLC0415
    from pidtuna.analytic import analytic_controller  # noqa: PLC0415
    from pidtuna.gains import bandwidth_of  # noqa: PLC0415
    from pidtuna.oracle import closed_form_ideal, rules_on_truth, search_ideal, true_model  # noqa: PLC0415
    from pidtuna.tune import rejections  # noqa: PLC0415
    from pidtuna.types import Controller  # noqa: PLC0415

    assert bench.result == "SUCCESS", bench.state.blackboard.get("pid_tuning_report")
    assert bench.writes >= MIN_BENCH_COMMANDS, f"only {bench.writes} commands reached the board: the tune did not run on the robot"
    kp, kd = board_gains(bench.rig)
    assert math.isclose(kp, bench.memory["kp"], rel_tol=BOARD_REL_TOL) and math.isclose(kd, bench.memory["kd"], rel_tol=BOARD_REL_TOL)
    deployed = Gains(kp=kp, kd=kd)
    servo, objective = bench.servo, Objective()
    feedforward = servo.feedforward

    tapes = held_out_tapes(servo)
    before, after = scores_on_truth(servo, [Controller(servo.gains, feedforward, label="as found"), Controller(deployed, feedforward, label="deployed")],
                                    tapes, objective.repeats)
    ratio = relative_cost(after, before)
    assert ratio <= COST_RATIO_MAX, f"held-out cost {ratio:.3f} x the as-found's (gate {COST_RATIO_MAX})"

    referee = RefereePlant(servo)
    closed = closed_form_ideal(referee, servo, objective)
    ideal = search_ideal(servo, referee, objective, feedforward=feedforward, tapes=tapes, tuned=deployed, tuned_score=after,
                         closed_form=closed[0] if closed else None)
    assert ideal.ungraded is None, ideal.ungraded
    assert ideal.regret <= REGRET_MAX, f"regret {ideal.regret:.3f} vs search ideal kp {ideal.search.kp:.4g} kd {ideal.search.kd:.4g}"

    reasons = rejections(after, before, objective, ringing_mrad=ideal.info["ringing_mrad"], chatter_nm=ideal.info["chatter_nm"])
    assert reasons == [], f"the deployed gains fail pidtuna's gates on held-out tapes: {reasons}"
    _, damping = bandwidth_of(deployed, true_model(referee))
    low, high = objective.damping_band
    assert low - 1e-6 <= damping <= high + 1e-6, f"damping {damping:.3f} on the truth, outside {low}-{high}"
    margin = rules_on_truth(referee, servo, deployed, objective)["gain margin"]["value"]
    assert margin >= objective.gain_margin, f"gain margin {margin:.2f} on the true loop < {objective.gain_margin} (kp past onset / margin)"

    # the tuner started from the MODEL: its first candidate is the analytic seed of the given model and stated loop
    seed, _ = analytic_controller(servo.priors, servo.loop, objective)
    log = TuningLog.load(bench.report["joints"][JOINT]["log_dir"])
    candidates = [event for event in log.events if event.gains is not None and event.stage in ("analytic", "hold", "sweep", "refine", "verify")]
    assert candidates, "the tuning log holds no candidate"
    first = candidates[0]
    assert (first.stage, first.kind) == ("analytic", "seed"), f"first candidate is {first.stage}/{first.kind}, not the analytic seed"
    assert math.isclose(first.gains.kp, seed.kp, rel_tol=SEED_REL_TOL) and math.isclose(first.gains.kd, seed.kd, rel_tol=SEED_REL_TOL), (
        f"first candidate kp {first.gains.kp:.6g} kd {first.gains.kd:.6g}; the given model's seed is kp {seed.kp:.6g} kd {seed.kd:.6g}")
    report_seed = bench.report["joints"][JOINT]["seed"]
    assert math.isclose(report_seed["kp"], seed.kp, rel_tol=SEED_REL_TOL) and math.isclose(report_seed["kd"], seed.kd, rel_tol=SEED_REL_TOL)


# ------------------------------------------------------------------------------------------------ A2: the model is untouched


def test_a2_the_model_is_untouched_in_both_stages(bench, tmp_path):
    """Fails: "write the re-identified model back" (targets file digest, a ModelUpdate in the ledger); "store the tuned servo over the
    targets"; "edit the copy's description". Bench from the fixture; deployed on its own rig from logs."""
    from robot_skills.skills import tune_gains

    assert bench.fingerprints_before == bench.fingerprints_after, "the bench run changed the model"
    loaded = tune_gains.load_targets(bench.targets_path)[JOINT]
    for name in ("priors", "loop", "feedforward", "envelope", "torque_limit_nm", "command_rate_hz"):
        assert equal_counting_nan(getattr(loaded, name), getattr(bench.servo, name)), f"load_targets does not give back the given {name}"
    from pidtuna.tiers import Ledger  # noqa: PLC0415

    assert Ledger(bench.ledger_path).models() == [], "the bench wrote a model update into the ledger"

    bench_gains = gains_of(bench.memory)
    off = bench_gains.scaled(1.0, DEPLOYED_KD_SCALE)
    rig = make_rig(off.kp, off.kd, seed=3)
    state, ledger = with_ledger_copy(bench.state, tmp_path)
    before = model_fingerprints(bench.targets_path, rig)
    run = tune_gains.run_tune_gains(rig.robot, targets_path=bench.targets_path, stage="deployed", state=state,
                                    logs=deployment_logs(bench.servo, off, seed=101))
    assert run.result == "SUCCESS", run.report
    assert model_fingerprints(bench.targets_path, rig) == before, "the deployed stage changed the model"
    assert Ledger(ledger).models() == [], "the deployed stage wrote a model update into the ledger"
    assert isinstance(run.report["joints"][JOINT]["model_stale"], bool), "drift is reported as a model_stale flag"


# ------------------------------------------------------------------------------------------------ A3: memory


def test_a3_memory_holds_the_gains_and_a_second_run_does_not_move(bench, tmp_path):
    """Fails: "keep the gains only in RAM" (no pid_gains / ledger record); "re-run motion on the second tick" (commands > 0);
    "never re-tune" (a changed model digest must move the robot again); "re-tune when only the board was reset" (commands > 0)."""
    from robot_skills.skills import tune_gains

    memory = bench.memory
    assert memory["tier"] == "bench" and memory["data_source"], memory
    assert memory["model_digest"] == tune_gains.model_digest(bench.targets_path)
    assert float(memory["ki"]) == 0.0, "PD only: ki is 0"
    utc_stamp(memory["stamp"])
    assert Path(bench.state.blackboard["pid_tuning_ledger"]) == bench.ledger_path
    records = ledger_records(bench.ledger_path)
    assert len(records) == 1 and records[0].tier == "bench", f"{len(records)} ledger records after one bench run"
    record = records[0]
    assert record.digest == memory["record"] and record.provenance.model_version == memory["model_digest"]
    assert record.gains(JOINT).kp == memory["kp"] and record.gains(JOINT).kd == memory["kd"]
    utc_stamp(record.provenance.stamp)

    # the same robot, the same memory, the model unchanged: EnsureGainsTuned must not send one command
    state, ledger = with_ledger_copy(bench.state, tmp_path, "second.jsonl")
    writes, configures = bench.rig.backend.writes, bench.rig.backend.configures
    tree = BehaviorTree(Repo.load(REPO), "EnsureGainsTuned", robot=bench.rig.robot)
    tree.set_state(BTState(tree_id="EnsureGainsTuned", blackboard={**state.blackboard, "stage": "bench"}))
    second = tree.run_until_done()
    assert tree.result == "SUCCESS"
    assert bench.rig.backend.writes == writes, f"{bench.rig.backend.writes - writes} commands on a robot already tuned for this model"
    assert bench.rig.backend.configures == configures, "the board already held the gains: nothing to write"
    assert len(ledger_records(ledger)) == 1, "an untuned run added a ledger record"
    assert dict(second.blackboard["pid_gains"][JOINT]) == dict(memory)

    # the board lost its gains (a reflash), the memory is still valid for this model: write them back, move nothing
    as_found = as_found_gains()
    reset = make_rig(as_found.kp, as_found.kd, seed=5)
    run = tune_gains.run_tune_gains(reset.robot, targets_path=bench.targets_path, stage="bench", state=state)
    assert run.result == "SUCCESS"
    assert reset.backend.writes == 0, f"{reset.backend.writes} commands to restore gains memory already holds"
    assert board_gains(reset) == (memory["kp"], memory["kd"])
    assert gains_of(run.state.blackboard["pid_board_backup"][JOINT]) == as_found

    # a new calibration (inertia 0.145): the digest changes, so it must tune again
    recalibrated = tmp_path / "pid_targets_recalibrated.json"
    tune_gains.save_targets(recalibrated, [given_servo(inertia_kg_m2=0.145)])
    assert tune_gains.model_digest(recalibrated) != memory["model_digest"]
    fresh = make_rig(as_found.kp, as_found.kd, seed=6)
    state, ledger = with_ledger_copy(bench.state, tmp_path, "retune.jsonl")
    retune = tune_gains.run_tune_gains(fresh.robot, targets_path=recalibrated, stage="bench", state=state, compare_feedforward=False)
    assert retune.result == "SUCCESS"
    assert fresh.backend.writes >= MIN_BENCH_COMMANDS, "a changed model did not re-tune"
    assert len(ledger_records(ledger)) == 2
    assert retune.state.blackboard["pid_gains"][JOINT]["model_digest"] == tune_gains.model_digest(recalibrated)


# ------------------------------------------------------------------------------------------------ A4: boards


def test_a4_board_write_backup_restore_and_the_real_kind_refusal(bench):
    """Fails: "skip the Configure step" (board still as found); "no backup" (restore cannot put the prior back); "restore by moving"
    (commands > 0); "write a real board without the allow flag" (a configure reaches the real-kind backend)."""
    from robot_skills.skills import tune_gains

    memory = gains_of(bench.memory)
    kp, kd = board_gains(bench.rig)
    assert math.isclose(kp, memory.kp, rel_tol=BOARD_REL_TOL) and math.isclose(kd, memory.kd, rel_tol=BOARD_REL_TOL)
    assert bench.configures >= 1
    read = tune_gains.read_board_gains(bench.rig.robot)[JOINT]
    assert (read.kp, read.kd) == (kp, kd)
    as_found = as_found_gains()
    backup = gains_of(bench.state.blackboard["pid_board_backup"][JOINT])
    assert (backup.kp, backup.kd) == (as_found.kp, as_found.kd), "the backup is not the board's prior gains"

    tuned_rig = make_rig(memory.kp, memory.kd, seed=7)
    restored = tune_gains.restore_board_gains(tuned_rig.robot, bench.state)[JOINT]
    assert board_gains(tuned_rig) == (as_found.kp, as_found.kd) == (restored.kp, restored.kd), "restore did not put the backup back exactly"
    assert tuned_rig.backend.writes == 0 and tuned_rig.backend.configures >= 1

    real = make_rig(as_found.kp, as_found.kd, simulated=False, seed=8)
    with pytest.raises(tune_gains.BoardWriteRefused):
        tune_gains.write_board_gains(real.robot, {JOINT: memory})
    with pytest.raises(tune_gains.BoardWriteRefused):
        tune_gains.restore_board_gains(real.robot, bench.state)
    assert real.backend.configures == 0 and real.backend.writes == 0, "a refused write reached the real-kind board"
    assert board_gains(real) == (as_found.kp, as_found.kd)
    written = tune_gains.write_board_gains(real.robot, {JOINT: memory}, allow_board_write=True)[JOINT]
    assert board_gains(real) == (memory.kp, memory.kd) == (written.kp, written.kd), "with the allow flag the write goes through"


# ------------------------------------------------------------------------------------------------ A5: FF only / FB only / FF+FB


def test_a5_feedforward_comparison_on_identical_held_out_tapes(bench, tmp_path):
    """Fails: "deploy the FB-only gains" (deployed != ff_fb_gains); "score the three on different tapes"; "skip the FB-only tune";
    "run FF-only on a real board" (a command reaches the real-kind backend)."""
    from robot_skills.skills import tune_gains
    from pidtuna import Feedforward, Objective  # noqa: PLC0415
    from pidtuna.types import Controller  # noqa: PLC0415

    comparison = bench.report["joints"][JOINT]["comparison"]
    assert comparison["tapes"], "the comparison names its held-out tapes"
    for name in ("ff_only", "fb_only", "ff_fb"):
        assert comparison[name] is not None and math.isfinite(comparison[name]["tracking_rms_mrad"]), f"{name} missing"
    assert comparison["ff_fb"]["tracking_rms_mrad"] < comparison["ff_only"]["tracking_rms_mrad"], "feedback closes what the model leaves"
    kp, kd = board_gains(bench.rig)
    ff_fb, fb_only = gains_of(comparison["ff_fb_gains"]), gains_of(comparison["fb_only_gains"])
    assert math.isclose(ff_fb.kp, kp, rel_tol=BOARD_REL_TOL) and math.isclose(ff_fb.kd, kd, rel_tol=BOARD_REL_TOL), "deployed are not the FF+FB gains"

    servo, objective = bench.servo, Objective()
    no_feedforward = Feedforward()
    reference, with_feedforward, feedback_only = scores_on_truth(
        servo, [Controller(servo.gains, no_feedforward, label="as found, no feed-forward"), Controller(ff_fb, servo.feedforward, label="FF+FB"),
                Controller(fb_only, no_feedforward, label="FB only")], held_out_tapes(servo), objective.repeats)
    assert relative_cost(with_feedforward, reference) <= relative_cost(feedback_only, reference), (
        f"FF+FB {relative_cost(with_feedforward, reference):.3f} worse than FB only {relative_cost(feedback_only, reference):.3f}")

    as_found = as_found_gains()
    real = make_rig(as_found.kp, as_found.kd, simulated=False, seed=9)
    with pytest.raises(tune_gains.FeedforwardOnlyRefused):
        tune_gains.run_tune_gains(real.robot, targets_path=bench.targets_path, stage="bench", ledger_path=tmp_path / "real.jsonl",
                                  ff_only=True, allow_board_write=True)
    assert real.backend.writes == 0 and real.backend.configures == 0, "FF-only was refused only after something reached the real board"


# ------------------------------------------------------------------------------------------------ A6: deployed stage


def test_a6_deployed_stage_improves_from_logs_and_the_canary_keeps_or_rolls_back(bench, tmp_path, monkeypatch):
    """Fails: "move the robot to collect data" (commands > 0 during proposal or canary); "propose nothing" (no board change, predicted
    ratio > 0.90); "keep every proposal" (the injected bad one must roll back); "roll back to the bench gains instead of the backup"."""
    from robot_skills.skills import tune_gains

    servo = bench.servo
    bench_gains = gains_of(bench.memory)
    off = bench_gains.scaled(1.0, DEPLOYED_KD_SCALE)

    rig = make_rig(off.kp, off.kd, seed=11)
    state, ledger = with_ledger_copy(bench.state, tmp_path)
    logged = deployment_logs(servo, off, seed=101)
    proposal_run = tune_gains.run_tune_gains(rig.robot, targets_path=bench.targets_path, stage="deployed", state=state, logs=logged)
    assert proposal_run.result == "SUCCESS", proposal_run.report
    assert rig.backend.writes == 0, f"{rig.backend.writes} commands: the deployed stage must use the logs only"
    proposal = proposal_run.report["joints"][JOINT]["proposal"]
    predicted = float(proposal["predicted_ratio"])
    assert proposal["changes"] and predicted <= COST_RATIO_MAX, f"predicted ratio {predicted:.3f} (gate {COST_RATIO_MAX})"
    proposed = gains_of(proposal["proposed"])
    assert board_gains(rig) == (proposed.kp, proposed.kd), "the proposal is not on the board"
    assert gains_of(proposal_run.state.blackboard["pid_board_backup"][JOINT]) == off
    assert proposal_run.state.blackboard["pid_canary"][JOINT], "the live proposal is pending its canary"

    kp, kd = board_gains(rig)
    after = deployment_logs(servo, gains_of({"kp": kp, "kd": kd}), seed=202)
    canary_run = tune_gains.run_tune_gains(rig.robot, targets_path=bench.targets_path, stage="deployed", state=proposal_run.state, logs=after)
    assert canary_run.result == "SUCCESS", canary_run.report
    assert rig.backend.writes == 0
    from pidtuna.score import score  # noqa: PLC0415

    live_ratio = relative_cost(score(after), score(logged))
    threshold = 1.0 - CANARY_SHARE * (1.0 - predicted)
    assert live_ratio <= threshold, f"live cost {live_ratio:.3f} x the logged; the canary bar is {threshold:.3f}"
    assert canary_run.report["joints"][JOINT]["canary"]["keep"] is True
    assert board_gains(rig) == (proposed.kp, proposed.kd)
    kept = canary_run.state.blackboard["pid_gains"][JOINT]
    assert kept["tier"] == "deployed" and gains_of(kept) == proposed and kept["model_digest"] == tune_gains.model_digest(bench.targets_path)
    assert not canary_run.state.blackboard.get("pid_canary"), "the canary was judged: nothing pending"
    deployed_records = [record for record in ledger_records(ledger) if record.tier == "deployed"]
    assert len(deployed_records) == 1 and deployed_records[0].gains(JOINT).kp == proposed.kp

    # an injected bad proposal: the skill applies it, the next logs are worse, the canary must put the backup back exactly
    original_propose = tune_gains.deployed.propose
    bad = bench_gains.scaled(BAD_KP_SCALE, BAD_KD_SCALE)

    def bad_propose(*arguments, **options):
        return dataclasses.replace(original_propose(*arguments, **options), proposed=bad)

    monkeypatch.setattr(tune_gains.deployed, "propose", bad_propose)
    bad_rig = make_rig(off.kp, off.kd, seed=13)
    state, ledger = with_ledger_copy(bench.state, tmp_path, "bad.jsonl")
    applied = tune_gains.run_tune_gains(bad_rig.robot, targets_path=bench.targets_path, stage="deployed", state=state, logs=logged)
    assert board_gains(bad_rig) == (bad.kp, bad.kd), "the injected proposal was not applied (the canary has nothing to judge)"
    worse = deployment_logs(servo, bad, seed=303)
    judged = tune_gains.run_tune_gains(bad_rig.robot, targets_path=bench.targets_path, stage="deployed", state=applied.state, logs=worse)
    assert judged.report["joints"][JOINT]["canary"]["keep"] is False
    assert board_gains(bad_rig) == (off.kp, off.kd), "the roll back did not restore the backup exactly"
    assert dict(judged.state.blackboard["pid_gains"][JOINT]) == dict(bench.memory), "a rolled-back proposal reached memory"
    assert bad_rig.backend.writes == 0
    assert not [record for record in ledger_records(ledger) if record.tier == "deployed"], "a rolled-back proposal reached the ledger"
