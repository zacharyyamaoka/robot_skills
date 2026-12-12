"""A8 of the TuneGains ruler: A1's bench gates per joint on a 2-DOF arm (docs/TUNE_GAINS_CONTRACT.md §9). Reported separately;
it may end FAIL honestly. FROZEN 2026-12-02, written before the skill: the builder may not edit this file.

The arm: pidtuna's RR arm (models/rr_arm.xml, plants/rr_arm_truths.py: upper arm 0.30 m / 1.5 kg, forearm 0.25 m / 0.8 kg plus a
0.2 kg flange, armature 0.08 / 0.03 kg.m2) swinging in a vertical plane, written here as a per-command-period two-link sim behind the
same kind of HardwareInterface as the pendulum (one board per joint, kp / kd as settings, every command counted). WHY not sim2real's
full-arm twin: its MuJoCo homing world states no per-joint truth, so no oracle could grade a tune on it; WHY not pidtuna's ArmSim: it
plays whole tapes, not one command per write. Coupling is real here: the mass matrix, Coriolis and gravity of both links act on each joint.

Given vs truth: the links' masses and inertias +5 % in the truth (armature as stated), friction x1.2, 0.002 rad/s velocity noise the
targets do not state. Friction is ServoSim's Karnopp stick-slip per joint (breakaway at the Coulomb level). Every board answers every
period (the bus queries each servo); a board not commanded keeps its last command, integrating its control position as moteus does.
Each joint is graded with its partner
holding home under the partner's DEPLOYED gains and feed-forward (the robot as it will run), against pidtuna's oracle on that joint's
effective truth: the true arm with the partner locked at home (the same convention as pidtuna ArmSim.true_joint_model), regret per
pidtuna contract amendment 2. How the skill holds the partner while it tunes is its own choice; only the result is graded.

Runtime: one bench run on two joints (FF on only, one repeat), then the ruler's oracle per joint; budget <= 10 min here.
"""

from __future__ import annotations

import dataclasses
import math
import random
import time
import zlib
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
from dataclass_values import Value, plain
from robot_behaviour_tree.robot import SequenceRobot
from robot_msgs.control import HardwareInterface, JointTable, ServoState
from robot_msgs.control import Servo as TableServo
from robot_msgs.robot import RobotConfig, RobotCopy
from robot_msgs.std import Header
from test_tune_gains_skill import BOARD_REL_TOL, COST_RATIO_MAX, MIN_BENCH_COMMANDS, REGRET_MAX, SEED_REL_TOL, TAU, relative_cost

ARM_JOINTS = ("shoulder", "elbow")
CAN_IDS = {"shoulder": 1, "elbow": 2}
HOME_RAD = {"shoulder": -0.5, "elbow": 1.0}  # pidtuna rr_arm HOME_RAD: both links off horizontal, gravity loads both joints
GRAVITY_M_S2 = 9.81
UPPER_LENGTH_M = 0.30
TORQUE_LIMIT_NM = {"shoulder": 40.0, "elbow": 20.0}
TRAVEL_RAD, MAX_SPEED_RAD_S = 0.4, 1.5
COMMAND_RATE_HZ = 100.0
AS_FOUND_WN_RAD_S, AS_FOUND_ZETA = 12.0, 0.5  # pidtuna rr_arm's factory gains: wn 12 rad/s, zeta 0.5 on the nominal inertia at home
HELD_OUT_SEED = 7
CLOSED_FORM_REGRET_MAX = 0.15  # pidtuna amendment 2: a joint passes within 15 % of the search ideal OR of the closed form on the truth


@dataclass(frozen=True)
class ArmTruth:
    """The two links (forearm and flange folded into one link: 1.0 kg, COM 0.146 m, 0.007004 kg.m2 about it) and the two boards."""

    upper_mass_kg: float = 1.5
    upper_com_m: float = 0.15
    upper_inertia_kg_m2: float = 0.0116
    fore_mass_kg: float = 1.0
    fore_com_m: float = 0.146
    fore_inertia_kg_m2: float = 0.007004
    armature_kg_m2: tuple[float, float] = (0.08, 0.03)
    coulomb_nm: tuple[float, float] = (1.2, 0.6)
    viscous_nm_s_rad: tuple[float, float] = (0.6, 0.25)
    torque_bandwidth_hz: float = 300.0
    velocity_filter_hz: float = 300.0
    measurement_delay_s: float = 0.0005
    encoder_counts_per_output_rev: float = 2.0**17
    velocity_noise_rad_s: float = 0.0
    loop_hz: float = 4000.0

    def scaled(self, *, links: float, friction: float, noise_rad_s: float) -> ArmTruth:
        return dataclasses.replace(self, upper_mass_kg=self.upper_mass_kg * links, upper_inertia_kg_m2=self.upper_inertia_kg_m2 * links,
                                   fore_mass_kg=self.fore_mass_kg * links, fore_inertia_kg_m2=self.fore_inertia_kg_m2 * links,
                                   coulomb_nm=tuple(value * friction for value in self.coulomb_nm),
                                   viscous_nm_s_rad=tuple(value * friction for value in self.viscous_nm_s_rad), velocity_noise_rad_s=noise_rad_s)

    def mass_matrix(self, elbow_rad: float) -> tuple[float, float, float]:
        coupling = self.fore_mass_kg * UPPER_LENGTH_M * self.fore_com_m * math.cos(elbow_rad)
        fore = self.fore_inertia_kg_m2 + self.fore_mass_kg * self.fore_com_m**2
        shoulder = (self.upper_inertia_kg_m2 + self.upper_mass_kg * self.upper_com_m**2 + fore + self.fore_mass_kg * UPPER_LENGTH_M**2
                    + 2.0 * coupling + self.armature_kg_m2[0])
        return shoulder, fore + coupling, fore + self.armature_kg_m2[1]

    def gravity_terms(self, joint: str) -> tuple[float, float]:
        """(gravity_sin_nm, gravity_cos_nm) of one joint with its partner held home, in pidtuna's convention (the torque the motor
        holds: g_s sin q + g_c cos q). Positive q lowers a link; the generalized gravity force on the shoulder is
        g [(m1 lc1 + m2 l1) cos q1 + m2 lc2 cos(q1 + q2)], on the elbow g m2 lc2 cos(q1 + q2)."""
        upper = GRAVITY_M_S2 * (self.upper_mass_kg * self.upper_com_m + self.fore_mass_kg * UPPER_LENGTH_M)
        fore = GRAVITY_M_S2 * self.fore_mass_kg * self.fore_com_m
        if joint == "shoulder":
            held = HOME_RAD["elbow"]
            return fore * math.sin(held), -(upper + fore * math.cos(held))
        held = HOME_RAD["shoulder"]
        return fore * math.sin(held), -fore * math.cos(held)

    def effective_inertia(self, joint: str) -> float:
        shoulder, _, elbow = self.mass_matrix(HOME_RAD["elbow"])
        return shoulder if joint == "shoulder" else elbow


GIVEN_ARM = ArmTruth()
TRUE_ARM = ArmTruth().scaled(links=1.05, friction=1.2, noise_rad_s=0.002)


class ArmBoard:
    """Two moteus-style position loops on the two-link arm, one command period per step (the pendulum board's loop per joint, then
    M(q) qdd = tau + G(q) - C(q, qd) - b qd - friction, semi-implicit Euler). A joint keeps its last latched command.

    Friction is pidtuna ServoSim's Karnopp stick-slip per joint (breakaway = the Coulomb level, as a `Truth` with `static_nm` None): a
    joint at rest stays stuck while the force friction must cancel to keep it still is within its Coulomb level, the partner's motion
    included through the mass matrix; a joint whose velocity crosses zero sticks for that tick. WHY not a smooth tanh: a 0.01 rad/s band is
    a 144 N.m.s/rad damper below a 0.19 rad/s velocity count, so with the quantized velocity the joints hunted across encoder counts at
    rest - torque chatter 14x what ServoSim gives on the same effective truth (1.40 vs 0.10 N.m at the shoulder's analytic seed), a
    limit the oracle's `Truth` (Karnopp at coulomb_nm) does not have, and it held stock pidtuna to half its bandwidth. With it, one joint
    held by its partner plays as ServoSim does on `effective_truth` (2026-12-02: the held-out cycle tapes within one encoder count,
    0.048 mrad; tracking RMS and stop p90 equal within 0.01 mrad; chatter within 6 %, a different noise draw).
    """

    def __init__(self, truth: ArmTruth, *, initial: dict[str, float], gains: dict[str, tuple[float, float]], seed: int = 0):
        self.truth = truth
        self.dt_s = 1.0 / truth.loop_hz
        self.ticks_per_command = int(round(truth.loop_hz / COMMAND_RATE_HZ))
        delay_ticks = int(round(truth.measurement_delay_s * truth.loop_hz))
        self.quantum_rad = TAU / truth.encoder_counts_per_output_rev
        self.lag_alpha = 1.0 - math.exp(-TAU * truth.torque_bandwidth_hz * self.dt_s)
        self.filter_alpha = 1.0 - math.exp(-TAU * truth.velocity_filter_hz * self.dt_s)
        self.noise = random.Random(seed)
        self.gains = {joint: [float(gains[joint][0]), float(gains[joint][1])] for joint in ARM_JOINTS}
        self.position = [float(initial[joint]) for joint in ARM_JOINTS]
        self.velocity = [0.0, 0.0]
        self.applied = [0.0, 0.0]
        self.filtered = [0.0, 0.0]
        self.history = [deque([value] * (delay_ticks + 1), maxlen=delay_ticks + 1) for value in self.position]
        self.seen_previous = [self._quantized(value) for value in self.position]
        self.started = False
        # powered and holding where it was enabled, under the board's own gains (no feed-forward): it sags a little under gravity
        self.latched = {joint: [self.position[index], 0.0, 0.0, None, None, TORQUE_LIMIT_NM[joint], False] for index, joint in enumerate(ARM_JOINTS)}
        self.reply = {joint: (self.seen_previous[index], 0.0, 0.0) for index, joint in enumerate(ARM_JOINTS)}
        self.time_s, self.reply_time_s = 0.0, 0.0

    def _quantized(self, value: float) -> float:
        return math.floor(value / self.quantum_rad + 0.5) * self.quantum_rad

    def _accelerations(self, drive: tuple[float, float], mass: tuple[tuple[float, float], tuple[float, float]]) -> list[float]:
        """Joint accelerations under Karnopp friction: sliding joints feel -(Fc sign(qd) + b qd); a joint at rest stays at rest while
        the hold it needs (its drive less the coupling of the sliding joint's acceleration) is within Fc, else it breaks away against Fc."""
        truth = self.truth
        sliding = [velocity != 0.0 for velocity in self.velocity]
        friction = [-(math.copysign(truth.coulomb_nm[index], self.velocity[index]) + truth.viscous_nm_s_rad[index] * self.velocity[index])
                    if sliding[index] else 0.0 for index in range(2)]
        accelerations = [0.0, 0.0]
        for _attempt in range(3):
            moving = [index for index in range(2) if sliding[index]]
            accelerations = [0.0, 0.0]
            if len(moving) == 2:
                determinant = mass[0][0] * mass[1][1] - mass[0][1] * mass[1][0]
                force = (drive[0] + friction[0], drive[1] + friction[1])
                accelerations = [(mass[1][1] * force[0] - mass[0][1] * force[1]) / determinant,
                                 (mass[0][0] * force[1] - mass[1][0] * force[0]) / determinant]
            elif len(moving) == 1:
                index = moving[0]
                accelerations[index] = (drive[index] + friction[index]) / mass[index][index]
            broke = False
            for index in range(2):
                if sliding[index]:
                    continue
                hold = drive[index] - sum(mass[index][other] * accelerations[other] for other in moving)
                if abs(hold) > truth.coulomb_nm[index]:
                    sliding[index], friction[index], broke = True, -math.copysign(truth.coulomb_nm[index], hold), True
            if not broke:
                break
        return accelerations

    def latch(self, joint: str, position: float, velocity: float, feedforward: float, kp: float | None, kd: float | None, cap: float, limp: bool) -> None:
        self.latched[joint] = [position, velocity, feedforward, kp, kd, cap, limp]

    def step(self) -> None:
        """Play one period; every joint replies from this period's first tick (the bus queries every servo each period)."""
        truth, dt_s = self.truth, self.dt_s
        upper_force = GRAVITY_M_S2 * (truth.upper_mass_kg * truth.upper_com_m + truth.fore_mass_kg * UPPER_LENGTH_M)
        fore_force = GRAVITY_M_S2 * truth.fore_mass_kg * truth.fore_com_m
        coriolis_gain = truth.fore_mass_kg * UPPER_LENGTH_M * truth.fore_com_m
        control = {joint: [self.latched[joint][0], self.latched[joint][1]] for joint in ARM_JOINTS}
        replies: dict[str, tuple[float, float, float]] = {}
        for _tick in range(self.ticks_per_command):
            requested = [0.0, 0.0]
            for index, joint in enumerate(ARM_JOINTS):
                seen = self._quantized(self.history[index][0])
                if self.started:
                    self.filtered[index] += self.filter_alpha * ((seen - self.seen_previous[index]) / dt_s - self.filtered[index])
                self.seen_previous[index] = seen
                seen_velocity = self.filtered[index] + (self.noise.gauss(0.0, truth.velocity_noise_rad_s) if truth.velocity_noise_rad_s else 0.0)
                _, _, feedforward, kp, kd, cap, limp = self.latched[joint]
                kp = self.gains[joint][0] if kp is None else kp
                kd = self.gains[joint][1] if kd is None else kd
                control[joint][0] += control[joint][1] * dt_s
                torque = 0.0 if limp else -(kp * (seen - control[joint][0]) + kd * (seen_velocity - control[joint][1])) + feedforward
                requested[index] = max(-cap, min(cap, torque))
                if joint not in replies:
                    replies[joint] = (seen, seen_velocity, requested[index])
            self.started = True
            shoulder, elbow = self.position
            shoulder_rate, elbow_rate = self.velocity
            mass_shoulder, mass_coupling, mass_elbow = truth.mass_matrix(elbow)
            coriolis = coriolis_gain * math.sin(elbow)
            reach = math.cos(shoulder + elbow)
            for index in range(2):
                self.applied[index] += self.lag_alpha * (requested[index] - self.applied[index])
            # every generalized force on each joint but friction: motor, gravity, Coriolis and centrifugal
            drive = (self.applied[0] + upper_force * math.cos(shoulder) + fore_force * reach
                     + coriolis * (2.0 * shoulder_rate * elbow_rate + elbow_rate * elbow_rate),
                     self.applied[1] + fore_force * reach - coriolis * shoulder_rate * shoulder_rate)
            accelerations = self._accelerations(drive, ((mass_shoulder, mass_coupling), (mass_coupling, mass_elbow)))
            for index in range(2):
                velocity = self.velocity[index]
                next_velocity = velocity + accelerations[index] * dt_s
                # crossed zero: it sticks this tick; the stuck test decides breakaway on the next one (Karnopp, as ServoSim)
                self.velocity[index] = 0.0 if velocity != 0.0 and next_velocity * velocity <= 0.0 else next_velocity
                self.position[index] += self.velocity[index] * dt_s
                self.history[index].append(self.position[index])
        for joint in ARM_JOINTS:
            self.latched[joint][0] = control[joint][0]  # moteus keeps integrating the control position until the next command
        self.reply.update(replies)
        self.reply_time_s = self.time_s
        self.time_s += 1.0 / COMMAND_RATE_HZ


def _command_value(values: Any, index: int, default: Any) -> Any:
    if values is None:
        return default
    value = float(values[index])
    return default if math.isnan(value) else value


class ArmBoardBackend:
    """A robot_msgs `HardwareBackend` for the arm: one period per `write` (a joint the command does not name keeps its last command),
    every joint's reply on `read`, each board's kp / kd as settings. Counts commands and configures; reports no ground truth."""

    def __init__(self, config: ArmBoardConfig, table: Any):
        self.simulated = bool(config.simulated)
        self.period_s = 1.0 / COMMAND_RATE_HZ
        self.keys = {joint: table.key(joint) for joint in ARM_JOINTS}
        self.joint_of = {key: joint for joint, key in self.keys.items()}
        self.board = ArmBoard(TRUE_ARM, initial=HOME_RAD, gains=dict(config.gains), seed=config.seed)
        self.writes = 0
        self.configures = 0
        self.sequence = 0
        self.moved = {joint: 0 for joint in ARM_JOINTS}
        self.last_target: dict[str, tuple | None] = {joint: None for joint in ARM_JOINTS}

    def read(self) -> ServoState:
        self.sequence += 1
        replies = [self.board.reply[joint] for joint in ARM_JOINTS]
        return ServoState(name=tuple(self.keys[joint] for joint in ARM_JOINTS), position=np.array([reply[0] for reply in replies]),
                          velocity=np.array([reply[1] for reply in replies]), effort=np.array([reply[2] for reply in replies]),
                          seq=self.sequence, header=Header(stamp=self.board.reply_time_s), truth=None)

    def write(self, command: Any, defines: Any = None) -> None:
        for index, key in enumerate(command.name):
            joint = self.joint_of[key]
            mode = "position" if command.mode is None else str(command.mode[index])
            position = float(command.position[index])
            velocity = _command_value(command.velocity, index, 0.0)
            cap = min(TORQUE_LIMIT_NM[joint], _command_value(command.max_effort, index, TORQUE_LIMIT_NM[joint]))
            limp = mode != "position" or cap <= 0.0
            if not limp and math.isnan(position):
                # velocity mode (robot_msgs: NaN position = no position target): the control position starts at the last reply
                limp = command.velocity is None or math.isnan(float(command.velocity[index]))
                position = self.board.reply[joint][0]
            # WHY "moved" per joint: a command names both joints when the partner holds, so a joint's share of the motion is the
            # commands that gave IT a new target; a holding partner (same target every period) earns none
            target = (position, velocity, limp)
            if target != self.last_target[joint]:
                self.moved[joint] += 1
            self.last_target[joint] = target
            self.board.latch(joint, position, velocity, _command_value(command.feedforward_effort, index, 0.0),
                             _command_value(command.stiffness, index, None), _command_value(command.damping, index, None), cap, limp)
        self.writes += 1
        self.board.step()

    def settings(self) -> dict[str, float]:
        out = {}
        for joint in ARM_JOINTS:
            out[f"{joint}.kp_nm_rad"], out[f"{joint}.kd_nm_s_rad"] = self.board.gains[joint]
        return out

    def configure(self, **values: float) -> None:
        self.configures += 1
        for name, value in values.items():
            joint, setting = name.split(".", 1)
            if joint not in ARM_JOINTS or setting not in ("kp_nm_rad", "kd_nm_s_rad"):
                raise ValueError(f"no setting {name!r} on the arm boards")
            self.board.gains[joint][0 if setting == "kp_nm_rad" else 1] = float(value)

    def close(self) -> None:
        pass


@dataclass(frozen=True)
class ArmBoardConfig:
    gains: tuple[tuple[str, tuple[float, float]], ...]
    simulated: bool = True
    seed: int = 0

    def settings(self) -> dict[str, Any]:
        gains = dict(self.gains)
        out = {}
        for joint in ARM_JOINTS:
            out[f"{joint}.kp_nm_rad"] = Value(float(gains[joint][0]), "N.m/rad", low=0.0, source="the sim board's kp at the output")
            out[f"{joint}.kd_nm_s_rad"] = Value(float(gains[joint][1]), "N.m.s/rad", low=0.0, source="the sim board's kd at the output")
        return out

    def build(self, rd: Any, config: Any, parameters: Any = None) -> ArmBoardBackend:
        return ArmBoardBackend(self, config.joints)


# ------------------------------------------------------------------------------------------------ pidtuna-side yardsticks


def given_joint_model(joint: str):
    from pidtuna import PlantModel  # noqa: PLC0415

    index = ARM_JOINTS.index(joint)
    gravity_sin, gravity_cos = GIVEN_ARM.gravity_terms(joint)
    model = PlantModel(inertia_kg_m2=GIVEN_ARM.effective_inertia(joint), viscous_nm_s_rad=GIVEN_ARM.viscous_nm_s_rad[index],
                       coulomb_nm=GIVEN_ARM.coulomb_nm[index], gravity_sin_nm=gravity_sin, gravity_cos_nm=gravity_cos,
                       source=f"rr_arm nominal links + datasheet armature ({joint}, partner at home)")
    return dataclasses.replace(model, stiffness_nm_rad=model.gravity_stiffness_at(HOME_RAD[joint]))


def as_found_arm_gains() -> dict:
    from pidtuna import Gains  # noqa: PLC0415

    three_figures = lambda value: float(f"{value:.3g}")  # noqa: E731  as rr_arm_truths rounds them
    return {joint: Gains(kp=three_figures(GIVEN_ARM.effective_inertia(joint) * AS_FOUND_WN_RAD_S**2),
                         kd=three_figures(2.0 * AS_FOUND_ZETA * AS_FOUND_WN_RAD_S * GIVEN_ARM.effective_inertia(joint))) for joint in ARM_JOINTS}


def arm_servos() -> list:
    from pidtuna import Envelope, Servo  # noqa: PLC0415
    from pidtuna.analytic import LoopModel  # noqa: PLC0415

    gains = as_found_arm_gains()
    servos = []
    for joint in ARM_JOINTS:
        model = given_joint_model(joint)
        origin = HOME_RAD[joint]
        load = model.gravity_sin_nm * math.sin(origin) + model.gravity_cos_nm * math.cos(origin)
        loop = LoopModel(delay_s=GIVEN_ARM.measurement_delay_s, torque_bandwidth_hz=GIVEN_ARM.torque_bandwidth_hz,
                         velocity_filter_hz=GIVEN_ARM.velocity_filter_hz, loop_hz=GIVEN_ARM.loop_hz, velocity_noise_rad_s=0.0,
                         position_quantum_rad=TAU / GIVEN_ARM.encoder_counts_per_output_rev, torque_cap_nm=TORQUE_LIMIT_NM[joint],
                         travel=TRAVEL_RAD, gravity_load_nm=load, origin_rad=origin)
        servos.append(Servo(name=joint, gains=gains[joint], envelope=Envelope(travel_rad=TRAVEL_RAD, max_speed_rad_s=MAX_SPEED_RAD_S, origin_rad=origin),
                            torque_limit_nm=TORQUE_LIMIT_NM[joint], command_rate_hz=COMMAND_RATE_HZ, can_id=CAN_IDS[joint], priors=model,
                            loop=loop, feedforward=model.feedforward(), rotor_inertia_kg_m2=GIVEN_ARM.armature_kg_m2[ARM_JOINTS.index(joint)]))
    return servos


def effective_truth(joint: str):
    """One joint of the TRUE arm with its partner held home, in pidtuna's terms: what its oracle grades against."""
    from pidtuna.plants.servo_sim import Truth  # noqa: PLC0415

    index = ARM_JOINTS.index(joint)
    gravity_sin, gravity_cos = TRUE_ARM.gravity_terms(joint)
    return Truth(inertia_kg_m2=TRUE_ARM.effective_inertia(joint), viscous_nm_s_rad=TRUE_ARM.viscous_nm_s_rad[index], coulomb_nm=TRUE_ARM.coulomb_nm[index],
                 gravity_sin_nm=gravity_sin, gravity_cos_nm=gravity_cos, torque_bandwidth_hz=TRUE_ARM.torque_bandwidth_hz,
                 velocity_filter_hz=TRUE_ARM.velocity_filter_hz, encoder_counts_per_output_rev=TRUE_ARM.encoder_counts_per_output_rev,
                 measurement_delay_s=TRUE_ARM.measurement_delay_s, velocity_noise_rad_s=TRUE_ARM.velocity_noise_rad_s, loop_hz=TRUE_ARM.loop_hz)


class ArmJointReferee:
    """The ruler's pidtuna `Plant` for one joint of the TRUE arm: a fresh arm per tape, both joints held home 0.5 s, then the joint plays
    the tape while its partner holds home under `partner_gains` (the partner's DEPLOYED gains: the robot as it will run) and its
    feed-forward. Knows its (effective) truth."""

    torque_sample_phase = 0.0

    def __init__(self, servo: Any, partner: Any, partner_gains: Any, seed: int = 0):
        self.servo, self.partner, self.partner_gains, self.seed = servo, partner, partner_gains, seed
        self.truth = effective_truth(servo.name)

    def with_seed(self, seed: int) -> ArmJointReferee:
        return ArmJointReferee(self.servo, self.partner, self.partner_gains, seed)

    def run(self, tape: Any, controller: Any) -> Any:
        from pidtuna import tapes as tape_math  # noqa: PLC0415
        from pidtuna.types import Trace  # noqa: PLC0415

        joint, partner = self.servo.name, self.partner.name
        origin, partner_origin = HOME_RAD[joint], HOME_RAD[partner]
        rows = int(tape_math.duration_s(tape) * COMMAND_RATE_HZ + 1e-9) + 1
        times = np.arange(rows) / COMMAND_RATE_HZ
        relative, velocity_ref, acceleration_ref = tape_math.render(tape, times)
        position_ref = relative + origin
        feedforward = np.asarray(controller.feedforward.torque(position_ref, velocity_ref, acceleration_ref), float)
        gains, partner_gains = controller.gains, self.partner_gains
        partner_hold = float(self.partner.feedforward.torque(partner_origin, 0.0, 0.0))
        board = ArmBoard(TRUE_ARM, initial=HOME_RAD, gains={joint: (gains.kp, gains.kd), partner: (partner_gains.kp, partner_gains.kd)},
                         seed=self.seed * 7919 + zlib.crc32(f"{joint}/{tape.name}".encode()))
        board.latch(partner, partner_origin, 0.0, partner_hold, partner_gains.kp, partner_gains.kd, TORQUE_LIMIT_NM[partner], False)
        hold = float(controller.feedforward.torque(origin, 0.0, 0.0))
        for _ in range(int(round(0.5 * COMMAND_RATE_HZ))):
            board.latch(joint, origin, 0.0, hold, gains.kp, gains.kd, TORQUE_LIMIT_NM[joint], False)
            board.step()
        log = np.zeros((rows, 3))
        reason, logged = "complete", rows
        index = ARM_JOINTS.index(joint)
        for row in range(rows):
            board.latch(joint, float(position_ref[row]), float(velocity_ref[row]), float(feedforward[row]), gains.kp, gains.kd, TORQUE_LIMIT_NM[joint], False)
            board.step()
            log[row] = board.reply[joint]
            travel_out = abs(board.position[index] - origin) > TRAVEL_RAD + 0.15  # ServoSim's abort rule, as the pendulum referee
            if travel_out or abs(board.velocity[index]) > 1.5 * MAX_SPEED_RAD_S + 0.5:
                reason, logged = ("travel" if travel_out else "overspeed"), row + 1
                break
        return Trace(tape=tape, controller=controller, t=times[:logged], q=log[:logged, 0], qd=log[:logged, 1], tau_nm=log[:logged, 2],
                     q_target=position_ref[:logged], qd_target=velocity_ref[:logged], tau_ff_nm=feedforward[:logged],
                     torque_cap_nm=self.servo.torque_cap_nm, reason=reason, source="ruler arm referee (hidden truth)")


@dataclass
class ArmRig:
    robot: Any
    interface: HardwareInterface
    backend: ArmBoardBackend


def make_arm_rig(gains: dict, *, seed: int = 0) -> ArmRig:
    table = JointTable(joints={joint: TableServo(can_id=CAN_IDS[joint]) for joint in ARM_JOINTS})
    config = RobotConfig.for_hardware("rr_arm_sim", table)
    description = {"name": "rr_arm (sim copy)", "joints": list(ARM_JOINTS)}
    board_config = ArmBoardConfig(gains=tuple((joint, (gains[joint].kp, gains[joint].kd)) for joint in ARM_JOINTS), seed=seed)
    interface = HardwareInterface.from_robot_description(description, board_config, config=config)
    robot = SequenceRobot(RobotCopy(description, config, None), joints=interface, devices={"joints": interface})
    return ArmRig(robot=robot, interface=interface, backend=interface.backend)


# ------------------------------------------------------------------------------------------------ the ruler's per-joint measurement


def measure_joint(servo: Any, partner: Any, deployed_by_joint: dict, objective: Any) -> tuple[dict[str, float], list[str]]:
    """A1's quality gates for one joint, measured by the ruler alone: its held-out tapes (seed 7), its referee on the TRUE arm with the
    partner holding home under ITS deployed gains, pidtuna's oracle on that referee. (numbers, problems); no problems = the joint passes.
    Module-level so a scratch reachability check can run the very same yardstick on stock pidtuna's gains."""
    from pidtuna import tapes as tape_math  # noqa: PLC0415
    from pidtuna.gains import bandwidth_of  # noqa: PLC0415
    from pidtuna.oracle import closed_form_ideal, rules_on_truth, search_ideal, true_model  # noqa: PLC0415
    from pidtuna.tune import evaluate, rejections  # noqa: PLC0415
    from pidtuna.types import Controller  # noqa: PLC0415

    deployed = deployed_by_joint[servo.name]
    referee = ArmJointReferee(servo, partner, deployed_by_joint[partner.name])
    tapes = [tape_math.within_torque(tape, servo, servo.priors) for tape in tape_math.evaluation(servo, seed=HELD_OUT_SEED)]
    (before, _), (after, _) = evaluate(referee, [Controller(servo.gains, servo.feedforward, label="as found"),
                                                 Controller(deployed, servo.feedforward, label="deployed")], tapes, objective.repeats)
    ratio = relative_cost(after, before)
    closed = closed_form_ideal(referee, servo, objective)
    ideal = search_ideal(servo, referee, objective, feedforward=servo.feedforward, tapes=tapes, tuned=deployed, tuned_score=after,
                         closed_form=closed[0] if closed else None)
    closed_regret = (ideal.tuned_cost / ideal.closed_form_cost - 1.0) if ideal.closed_form_cost else math.inf
    damping = bandwidth_of(deployed, true_model(referee))[1]
    margin = rules_on_truth(referee, servo, deployed, objective)["gain margin"]["value"]
    reasons = rejections(after, before, objective, ringing_mrad=ideal.info["ringing_mrad"], chatter_nm=ideal.info["chatter_nm"])
    measured = {"kp": deployed.kp, "kd": deployed.kd, "cost_ratio": ratio, "regret": ideal.regret, "closed_form_regret": closed_regret,
                "damping": damping, "gain_margin": margin, "search_kp": ideal.search.kp, "search_kd": ideal.search.kd,
                "closed_form_kp": closed[0].kp if closed else math.nan, "closed_form_kd": closed[0].kd if closed else math.nan}
    problems = []
    # "returns the as-found gains": ratio 1.0; "tunes one joint only": the other joint's ratio 1.0
    if ratio > COST_RATIO_MAX:
        problems.append(f"held-out cost {ratio:.3f} x the as-found's > {COST_RATIO_MAX}")
    if ideal.ungraded is not None:
        problems.append(f"ungraded: {ideal.ungraded}")
    elif not (ideal.regret <= REGRET_MAX or closed_regret <= CLOSED_FORM_REGRET_MAX):
        # "stops at a timid pick" / "tunes on the wrong joint's model". NOT "deploys the analytic seed untouched": on this arm the
        # linear range binds both joints, so the given model's seed already sits within 9 % of the search (measured 2026-12-02); the
        # motion and log gates in the test catch that stub, as A1's do on the pendulum
        problems.append(f"regret {ideal.regret:.3f} vs search and {closed_regret:.3f} vs the closed form (> {REGRET_MAX})")
    if reasons:
        # "cranks kp until it rings" / "tunes with the partner limp" (the held-out gates on the truth, partner holding)
        problems.append(f"held-out gates: {reasons}")
    low, high = objective.damping_band
    if not low - 1e-6 <= damping <= high + 1e-6:
        problems.append(f"damping {damping:.3f} on the truth, outside {low}-{high}")
    if margin < objective.gain_margin:
        problems.append(f"gain margin {margin:.2f} on the true loop < {objective.gain_margin}")
    return measured, problems


# ------------------------------------------------------------------------------------------------ A8


def test_a8_bench_gates_per_joint_on_a_two_joint_arm(tmp_path):
    """A1's gates for each joint of the coupled arm, one bench run through `run_tune_gains` (contract §5).

    Fails: everything A1 fails, per joint: "returns the as-found gains" (cost ratio 1.0, no seed event); "tunes one joint only" (the
    elbow's cost ratio 1.0, no elbow log, < MIN_BENCH_COMMANDS elbow commands); "tunes offline on a private twin" (< MIN_BENCH_COMMANDS
    commands per joint at the backend); "starts from the as-found gains, not the model" (first candidate is not the analytic seed);
    "writes the board but not memory" (board != memory); "cranks kp until it rings" (gain margin, damping, held-out gates)."""
    from robot_skills.skills import tune_gains  # today: ModuleNotFoundError, the skill does not exist yet
    from pidtuna import Gains, Objective, TuningLog  # noqa: PLC0415
    from pidtuna.analytic import analytic_controller  # noqa: PLC0415

    servos = {servo.name: servo for servo in arm_servos()}
    targets_path = tmp_path / "arm_targets.json"
    tune_gains.save_targets(targets_path, list(servos.values()))
    rig = make_arm_rig(as_found_arm_gains())
    objective = Objective(repeats=1)  # WHY one repeat: pidtuna's own arm objective (morphologies.ARM_OBJECTIVE), for runtime
    started = time.perf_counter()
    run = tune_gains.run_tune_gains(rig.robot, targets_path=targets_path, stage="bench", ledger_path=tmp_path / "ledger.jsonl",
                                    objective=objective, compare_feedforward=False)
    seconds = time.perf_counter() - started
    assert run.result == "SUCCESS", run.report

    settings = rig.interface.settings()
    deployed_by_joint = {joint: Gains(kp=float(plain(settings[f"{joint}.kp_nm_rad"])), kd=float(plain(settings[f"{joint}.kd_nm_s_rad"])))
                         for joint in ARM_JOINTS}
    failures: dict[str, list[str]] = {}
    measured: dict[str, dict[str, float]] = {}
    for joint, servo in servos.items():
        partner = servos[next(name for name in ARM_JOINTS if name != joint)]
        problems = failures.setdefault(joint, [])
        if rig.backend.moved[joint] < MIN_BENCH_COMMANDS:
            problems.append(f"only {rig.backend.moved[joint]} commands moved {joint} at the backend (< {MIN_BENCH_COMMANDS}): not tuned on the robot")
        deployed = deployed_by_joint[joint]
        memory = run.state.blackboard["pid_gains"].get(joint)
        if memory is None or not (math.isclose(deployed.kp, memory["kp"], rel_tol=BOARD_REL_TOL)
                                  and math.isclose(deployed.kd, memory["kd"], rel_tol=BOARD_REL_TOL)):
            problems.append(f"board {deployed} is not memory {memory}")
        measured[joint], quality = measure_joint(servo, partner, deployed_by_joint, objective)
        measured[joint]["moved_commands"] = rig.backend.moved[joint]
        problems += quality
        # the tuner started from the MODEL: its first candidate for this joint is the given model's analytic seed
        seed, _ = analytic_controller(servo.priors, servo.loop, objective)
        report = run.report["joints"].get(joint) or {}
        candidates = []
        if report.get("log_dir"):
            candidates = [event for event in TuningLog.load(report["log_dir"]).events if event.joint == joint and event.gains is not None
                          and event.stage in ("analytic", "hold", "sweep", "refine", "verify")]
        if not candidates or (candidates[0].stage, candidates[0].kind) != ("analytic", "seed") or not (
                math.isclose(candidates[0].gains.kp, seed.kp, rel_tol=SEED_REL_TOL) and math.isclose(candidates[0].gains.kd, seed.kd, rel_tol=SEED_REL_TOL)):
            problems.append("the first candidate in the log is not the given model's analytic seed")
        report_seed = report.get("seed") or {}
        if not (math.isclose(report_seed.get("kp", math.nan), seed.kp, rel_tol=SEED_REL_TOL)
                and math.isclose(report_seed.get("kd", math.nan), seed.kd, rel_tol=SEED_REL_TOL)):
            problems.append(f"the report's seed {report_seed} is not the given model's analytic seed {seed}")
    failures = {joint: problems for joint, problems in failures.items() if problems}
    assert not failures, f"A8 per-joint gates ({seconds:.0f} s, {rig.backend.writes} commands): {failures}; measured {measured}"
