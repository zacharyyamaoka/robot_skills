"""Acceptance ruler amendment v1.1 for TuneGains on REAL boards: docs/TUNE_GAINS_CONTRACT.md §11 (R1-R4), gates A9-A12.

FROZEN 2026-12-02, written before the fix (contract commit 8974b05): the builder may not edit this file. Each test is red against the
skill as it stood at that commit, for the reason its docstring names (an R1-R4 behaviour, never a broken ruler).

Why it exists (Zach, 2026-12-02: the CAN 11 dress rehearsal, docs/tune_gains/can11-rehearsal-2026-12-02.json): the v1 ruler's pendulum
has no integrator, a gentle envelope and no per-command gain scale, and the deployment's own twin broke the skill on all three:

- A9  (R1)  the bench on the v1 pendulum with the CAN 11 deployment envelope must finish (today: FAILURE at identification, the
            reference-tracking guard: docs/tune_gains/repro_tracking_abort.py).
- A10 (R2)  on a board that integrates, the controller scored is the controller written: PD candidates play with the integral off,
            the as-found reference with it on, and the board as written costs what the tune reported (within 5 %).
- A11 (R3)  a kept as-found is not written: every setting (kp, kd, ki, ilimit) reads back as found, memory says kept.
- A12 (R4)  the command path's gain scale: memory holds effective gains, the board stores effective / scale.

How it measures: the v1 ruler's own pendulum, truth, given model and referee (tests/acceptance/test_tune_gains_skill.py, imported
read-only as `base`), plus a moteus-style integral (`IntegratingPendulumBoard`: ki and ilimit as settings in SI, the integral clamped to
+-ilimit every board tick, exactly pidtuna ServoSim's `controller_tick`) and its referee. Every board count is the backend's own.

Runtime: four bench runs (A9 with the FB-only comparison, A10-A12 FF+FB only), each once per module; <= 12 min at PIDTUNA_WORKERS=2.
"""

from __future__ import annotations

import dataclasses
import json
import math
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import test_tune_gains_skill as base  # the v1 ruler (frozen), read-only: pendulum, truth, given servo, referee, yardsticks
from dataclass_values import Value, plain
from robot_behaviour_tree.robot import SequenceRobot
from robot_msgs.control import HardwareInterface, JointTable
from robot_msgs.control import Servo as TableServo
from robot_msgs.robot import RobotConfig, RobotCopy

JOINT = base.JOINT
TAU = base.TAU
KP_KEY, KD_KEY = base.KP_KEY, base.KD_KEY
# WHY these names: the CAN 11 twin's board states its integral so (can11-rehearsal-2026-12-02.json board_after), as robot_skills'
# board.py reads it; the contract names kp and kd's keys only (§6)
KI_KEY, ILIMIT_KEY = f"{JOINT}.ki_nm_rad_s", f"{JOINT}.ilimit_nm"

# ------------------------------------------------------------------------------------------------ thresholds and the real boards

# the CAN 11 deployment envelope (bam_ws src/deployments/pendulum_can11/config/hardware.py on origin/main; the rehearsal's servo)
CAN11_ORIGIN_RAD = 0.263  # bottom_board_rad
CAN11_TRAVEL_RAD = 3.0452  # window_board_rad (-3.0563, 3.3082) about the bottom
CAN11_MAX_SPEED_RAD_S = 683.0 * math.pi / 180.0  # 683 deg/s = 11.92 rad/s
# the CAN 11 board of record's integral (moteus servo.pid_position: ki 16000 N.m/(rev.s), ilimit 1.0 N.m; rehearsal board_pid).
# WHY undetuned: v1's as-found board is the deployment's kp and kd at half (a detuned start); a reflash of kp and kd leaves ki alone.
# WHY it matters here: on the ruler's truth (pidtuna ServoSim, held-out tapes seed 7) it halves the as-found stop p90 (9.2 -> 4.0
# mrad) and the analytic seed's (1.8 -> 0.42 mrad), so scoring with it on and writing it off misreports the written board 2.6x
# (A10 against today's skill: 0.397 measured vs 0.150 reported)
AS_FOUND_KI_NM_RAD_S = 16000.0 / TAU
AS_FOUND_ILIMIT_NM = 1.0
COST_AGREEMENT = 0.05  # R2: the board as written costs within 5 % of what the tune reported for the deployed gains
# WHY 0.99: R3's trigger is "no candidate beats the as-found by min_improvement"; a 99 % bar no PD meets on this pendulum (v1's
# prototype: the best ratio is ~0.18), so the keep is the tune's own verdict, forced by an honest caller objective, not a stub
KEEP_MIN_IMPROVEMENT = 0.99
COMMAND_GAIN_SCALE = {"kp": 2.0, "kd": 2.0}  # the CAN 11 runner sends kp_scale = kd_scale = 2.0 (contract §11 R4)
A9_COMPARE_FEEDFORWARD = True  # WHY the full bench: FB only and FF only (kp = kd = 0) on a 3 rad swing abort for sure: R1's hold


def _pidtuna_score_fields() -> list:
    from pidtuna import Score  # noqa: PLC0415

    return dataclasses.fields(Score)


# ------------------------------------------------------------------------------------------------ the integrating board (physics)


class IntegratingPendulumBoard(base.PendulumBoard):
    """v1's `PendulumBoard` with moteus' position-loop integral (fw pid.h, pidtuna ServoSim `controller_tick`): every board tick
    integral += ki error dt, held to +-ilimit (None: the cap), torque = -(kp error + kd error rate) - integral + ff, then the cap.

    The integral is board state: it persists from command to command (a moteus board in position mode), is clamped every tick (so
    ilimit 0 switches it off at once, whatever ki is) and clears when the loop stops (limp). `ki` and `ilimit` are read at each
    command, so a `configure` between tapes takes effect on the next one. `integral_peak_nm` is the largest |integral| the last
    command applied: the per-command evidence of whether the integral acted.
    """

    def __init__(self, truth: base.PendulumTruth, *, period_s: float, initial_rad: float, kp: float, kd: float, ki: float,
                 ilimit: float | None, seed: int = 0):
        super().__init__(truth, period_s=period_s, initial_rad=initial_rad, kp=kp, kd=kd, seed=seed)
        self.ki, self.ilimit = float(ki), None if ilimit is None else float(ilimit)
        self.integral_nm = 0.0
        self.integral_peak_nm = 0.0

    def step(self, position_rad: float, velocity_rad_s: float, feedforward_nm: float, kp: float, kd: float, cap_nm: float,
             limp: bool = False) -> tuple[float, float, float]:
        """Latch one command and play one period (v1's loop plus the integral); returns the reply from the latch tick."""
        truth = self.truth
        dt_s, inertia, viscous = self.dt_s, truth.inertia_kg_m2, truth.viscous_nm_s_rad
        kinetic, static = truth.coulomb_nm, truth.static_nm
        stribeck_excess = static - kinetic
        inverse_stribeck_sq = 1.0 / truth.stribeck_speed_rad_s**2
        gravity_sin, gravity_cos, noise_rms = truth.gravity_sin_nm, truth.gravity_cos_nm, truth.velocity_noise_rad_s
        position, velocity, applied, filtered = self.position_rad, self.velocity_rad_s, self.applied_nm, self.filtered_rad_s
        seen_previous, history, quantum = self.seen_previous_rad, self.history, self.quantum_rad
        control_position, control_velocity = position_rad, velocity_rad_s
        ki = self.ki
        limit = cap_nm if self.ilimit is None else self.ilimit
        integral, peak = self.integral_nm, 0.0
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
                requested, integral = 0.0, 0.0  # WHY: moteus clears the integral when its position loop is not running
            else:
                error = seen - control_position
                if ki:
                    integral += error * ki * dt_s
                integral = -limit if integral < -limit else limit if integral > limit else integral
                requested = -(kp * error + kd * (seen_velocity - control_velocity)) - integral + feedforward_nm
                requested = cap_nm if requested > cap_nm else -cap_nm if requested < -cap_nm else requested
            peak = abs(integral) if abs(integral) > peak else peak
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
                    next_velocity = 0.0 if -static <= drive <= static else velocity + dt_s * (drive - viscous * velocity) / inertia
            velocity = next_velocity
            position += velocity * dt_s
            history.append(position)
        self.position_rad, self.velocity_rad_s, self.applied_nm, self.filtered_rad_s = position, velocity, applied, filtered
        self.seen_previous_rad = seen_previous
        self.integral_nm, self.integral_peak_nm = integral, peak
        self.reply, self.reply_time_s = reply, self.time_s
        self.time_s += self.period_s
        return reply


class IntegratingBoardBackend(base.PendulumBoardBackend):
    """v1's backend on the integrating board: kp, kd, ki and ilimit as settings, every command and configure counted.

    `played[(kp, kd, ki, ilimit)] = [commands, commands on which the integral acted]` for every command that names its own kp and kd
    (the tapes; NaN gains = the board's own, an approach); ki and ilimit are the board's settings when that command played.
    `changes` lists every (setting, before, after) a configure changed."""

    def __init__(self, config: IntegratingBoardConfig, key: str, joint: str):
        super().__init__(config, key, joint)
        self.board = IntegratingPendulumBoard(config.truth, period_s=self.period_s, initial_rad=config.initial_rad, kp=config.kp_nm_rad,
                                              kd=config.kd_nm_s_rad, ki=config.ki_nm_rad_s, ilimit=config.ilimit_nm, seed=config.seed)
        self.played: dict[tuple[float, float, float, float | None], list[int]] = {}
        self.changes: list[tuple[str, float | None, float]] = []

    def write(self, command: Any, defines: Any = None) -> None:
        index = command.name.index(self.key) if self.key in command.name else None
        stiffness = math.nan if index is None or command.stiffness is None else float(command.stiffness[index])
        damping = math.nan if index is None or command.damping is None else float(command.damping[index])
        super().write(command, defines)
        if math.isfinite(stiffness) and math.isfinite(damping):
            entry = self.played.setdefault((stiffness, damping, self.board.ki, self.board.ilimit), [0, 0])
            entry[0] += 1
            entry[1] += int(self.board.integral_peak_nm > 0.0)

    def settings(self) -> dict[str, float]:
        return {KP_KEY: self.board.kp, KD_KEY: self.board.kd, KI_KEY: self.board.ki, ILIMIT_KEY: self.board.ilimit}

    def configure(self, **values: float) -> None:
        self.configures += 1
        self.configured.append(dict(values))
        before = self.settings()
        for name, value in values.items():
            if name == KP_KEY:
                self.board.kp = float(value)
            elif name == KD_KEY:
                self.board.kd = float(value)
            elif name == KI_KEY:
                self.board.ki = float(value)
            elif name == ILIMIT_KEY:
                self.board.ilimit = float(value)
            else:
                raise ValueError(f"no setting {name!r} on the integrating pendulum board")
            if before[name] != float(value):
                self.changes.append((name, before[name], float(value)))


@dataclass(frozen=True)
class IntegratingBoardConfig:
    """The `BackendConfig` that builds `IntegratingBoardBackend` and declares its four settings (SI at the output)."""

    kp_nm_rad: float
    kd_nm_s_rad: float
    ki_nm_rad_s: float
    ilimit_nm: float
    simulated: bool = True
    seed: int = 0
    initial_rad: float = base.BOTTOM_RAD
    truth: base.PendulumTruth = base.TRUTH

    def settings(self) -> dict[str, Any]:
        return {KP_KEY: Value(float(self.kp_nm_rad), "N.m/rad", low=0.0, source="the sim board's position-loop kp at the output"),
                KD_KEY: Value(float(self.kd_nm_s_rad), "N.m.s/rad", low=0.0, source="the sim board's position-loop kd at the output"),
                KI_KEY: Value(float(self.ki_nm_rad_s), "N.m/(rad.s)", low=0.0, source="the sim board's position-loop ki at the output"),
                ILIMIT_KEY: Value(float(self.ilimit_nm), "N.m", low=0.0, source="the sim board's integral limit (moteus ilimit)")}

    def build(self, rd: Any, config: Any, parameters: Any = None) -> IntegratingBoardBackend:
        joint = config.joints.names[0]
        return IntegratingBoardBackend(self, config.joints.key(joint), joint)


def make_integrating_rig(gains: Any, *, simulated: bool = True, seed: int = 0) -> base.Rig:
    """v1's `make_rig` on the integrating board (`gains` = pidtuna Gains with ki and ilimit)."""
    description = {"name": "pendulum_can11 (sim copy, integrating board)", "joints": [JOINT], "board": "moteus r4.11, 10:1 planetary"}
    parameters = {"can11.armature_kg_m2": base.GIVEN_INERTIA_KG_M2, "can11.gravity_nm": base.GIVEN_GRAVITY_NM}
    table = JointTable(joints={JOINT: TableServo(can_id=base.CAN_ID)})
    config = RobotConfig.for_hardware("pendulum_can11_sim" if simulated else "pendulum_can11_real_kind", table)
    interface = HardwareInterface.from_robot_description(
        description, IntegratingBoardConfig(kp_nm_rad=gains.kp, kd_nm_s_rad=gains.kd, ki_nm_rad_s=gains.ki, ilimit_nm=gains.ilimit,
                                            simulated=simulated, seed=seed), config=config)
    robot = SequenceRobot(RobotCopy(description, config, parameters), joints=interface, devices={"joints": interface})
    return base.Rig(robot=robot, interface=interface, backend=interface.backend, description=description, parameters=parameters)


def board_state(rig: base.Rig) -> dict[str, float | None]:
    """Every gain setting the board reports (the ruler's own read through the HardwareInterface, not the skill's)."""
    settings = rig.interface.settings()
    return {name: (None if settings[name] is None or plain(settings[name]) is None else float(plain(settings[name]))) for name in settings}


def integrating_as_found():
    """The integrating as-found board: v1's detuned kp and kd with the CAN 11 board of record's integral."""
    return dataclasses.replace(base.as_found_gains(), ki=AS_FOUND_KI_NM_RAD_S, ilimit=AS_FOUND_ILIMIT_NM)


class IntegratingReferee(base.RefereePlant):
    """v1's referee on the integrating board: a fresh board per tape (integral 0), 0.3 s held at the origin, one command per row, the
    controller's whole board state (kp, kd, ki, ilimit). pidtuna ServoSim's procedure, so pidtuna's cost reads it as its own."""

    def with_seed(self, seed: int) -> IntegratingReferee:
        return IntegratingReferee(self.servo, self.pendulum, seed)

    def run(self, tape: Any, controller: Any) -> Any:
        from pidtuna import tapes as tape_math  # noqa: PLC0415
        from pidtuna.types import Trace  # noqa: PLC0415

        servo, rate = self.servo, base.COMMAND_RATE_HZ
        origin = servo.envelope.origin_rad or 0.0
        rows = int(tape_math.duration_s(tape) * rate + 1e-9) + 1
        times = np.arange(rows) / rate
        relative, velocity_ref, acceleration_ref = tape_math.render(tape, times)
        position_ref = relative + origin
        feedforward = np.asarray(controller.feedforward.torque(position_ref, velocity_ref, acceleration_ref), float)
        hold_feedforward = float(controller.feedforward.torque(origin, 0.0, 0.0))
        gains = controller.gains
        board = IntegratingPendulumBoard(self.pendulum, period_s=1.0 / rate, initial_rad=origin, kp=gains.kp, kd=gains.kd, ki=gains.ki,
                                         ilimit=gains.ilimit, seed=self.seed * 7919 + zlib.crc32(tape.name.encode()))
        for _ in range(int(round(0.3 * rate))):
            board.step(origin, 0.0, hold_feedforward, gains.kp, gains.kd, base.TORQUE_CAP_NM)
        log = np.zeros((rows, 3))
        reason, logged = "complete", rows
        travel_limit, speed_limit = servo.envelope.travel_rad + 0.15, 1.5 * servo.envelope.max_speed_rad_s + 0.5  # ServoSim's abort rule
        for row in range(rows):
            log[row] = board.step(float(position_ref[row]), float(velocity_ref[row]), float(feedforward[row]), gains.kp, gains.kd,
                                  base.TORQUE_CAP_NM)
            if abs(board.position_rad - origin) > travel_limit or abs(board.velocity_rad_s) > speed_limit:
                reason, logged = ("travel" if abs(board.position_rad - origin) > travel_limit else "overspeed"), row + 1
                break
        return Trace(tape=tape, controller=controller, t=times[:logged], q=log[:logged, 0], qd=log[:logged, 1], tau_nm=log[:logged, 2],
                     q_target=position_ref[:logged], qd_target=velocity_ref[:logged], tau_ff_nm=feedforward[:logged],
                     torque_cap_nm=servo.torque_cap_nm, reason=reason, source="ruler referee, integrating board (hidden truth)")


# ------------------------------------------------------------------------------------------------ the CAN 11 envelope servo (A9)


def can11_envelope_servo():
    """v1's given servo with the CAN 11 deployment envelope (contract §11 R1). WHY the model and the stated loop move with it: a
    targets file states its loop at its own origin and travel (the rehearsal's servo does: loop travel 3.0452, origin 0.263), and the
    gravity spring the closed form subtracts is the one at that origin; the truth and every model term are v1's."""
    from pidtuna import Envelope  # noqa: PLC0415

    servo = base.given_servo()
    model = dataclasses.replace(servo.priors, stiffness_nm_rad=servo.priors.gravity_stiffness_at(CAN11_ORIGIN_RAD))
    load = model.gravity_sin_nm * math.sin(CAN11_ORIGIN_RAD) + model.gravity_cos_nm * math.cos(CAN11_ORIGIN_RAD)
    loop = dataclasses.replace(servo.loop, travel=CAN11_TRAVEL_RAD, gravity_load_nm=load, origin_rad=CAN11_ORIGIN_RAD)
    envelope = Envelope(travel_rad=CAN11_TRAVEL_RAD, max_speed_rad_s=CAN11_MAX_SPEED_RAD_S, origin_rad=CAN11_ORIGIN_RAD)
    return dataclasses.replace(servo, envelope=envelope, priors=model, loop=loop)


# ------------------------------------------------------------------------------------------------ report and log readers


def score_of(document: Any) -> Any:
    """A pidtuna Score from the report's `Score.as_dict()` (the skill stores non-finite floats as None: read back as NaN)."""
    from pidtuna import Score  # noqa: PLC0415

    values = {}
    for item in _pidtuna_score_fields():
        if item.name not in document:
            continue
        value = document[item.name]
        if item.name == "by_class":
            value = {key: math.nan if entry is None else entry for key, entry in dict(value or {}).items()}
        elif value is None and item.name != "complete":
            value = math.nan
        values[item.name] = value
    return Score(**values)


def reported_cost_ratio(entry: Any) -> float:
    """The cost the tune reported for its deployed gains: pidtuna's cost of `after` over `before`'s own (report, contract §4)."""
    assert entry.get("before") and entry.get("after"), f"the report gives no before / after score for {JOINT}: {sorted(entry)}"
    return base.relative_cost(score_of(entry["after"]), score_of(entry["before"]))


def tuning_log(entry: Any) -> Any:
    from pidtuna import TuningLog  # noqa: PLC0415

    assert entry.get("log_dir") and Path(entry["log_dir"]).is_dir(), f"the report names no tuning log (log_dir {entry.get('log_dir')!r})"
    return TuningLog.load(entry["log_dir"])


def held_out_tapes_played(entry: Any) -> list:
    """The held-out tapes the FF+FB tune verified on, exactly as played (eased by the identified model): from its own log's
    verify/before traces, in the report's `held_out_tapes` order."""
    log = tuning_log(entry)
    events = log.find(stage="verify", kind="before", joint=JOINT)
    assert events, "the tuning log holds no verify/before event: the tune did not reach its held-out check"
    played: dict[str, Any] = {}
    for trace in log.traces_of(events[-1]):
        played.setdefault(trace.tape.name, trace.tape)
    names = list(entry["held_out_tapes"])
    assert sorted(played) == sorted(names), f"report held_out_tapes {names}; the log's verify played {sorted(played)}"
    return [played[name] for name in names]


def delivered_gains(entry: Any) -> Any:
    """The gains the FF+FB tune delivered: its log's last tune/done event (pidtuna writes it as the tune returns)."""
    done = tuning_log(entry).find(stage="tune", kind="done", joint=JOINT)
    assert done, "the tuning log has no tune/done event: the FF+FB tune never finished"
    return done[-1].gains


# ------------------------------------------------------------------------------------------------ one bench run per board kind


@dataclass
class BoardRun:
    run: Any  # TuneGainsRun, or None when the entry raised
    error: BaseException | None
    rig: base.Rig
    servo: Any
    targets_path: Path
    ledger_path: Path
    found: Any  # pidtuna Gains as the board stood before the run (effective where a scale applies)
    found_settings: dict
    writes: int
    configures: int
    seconds: float
    folder: Path
    extra: dict = field(default_factory=dict)

    @property
    def state(self) -> Any:
        return self.run.state

    @property
    def report(self) -> Any:
        return self.run.report

    @property
    def entry(self) -> Any:
        return self.report["joints"][JOINT]

    @property
    def memory(self) -> Any:
        return self.state.blackboard["pid_gains"][JOINT]


def bench_run(folder: Path, rig: base.Rig, servo: Any, found: Any, *, targets_path: Path | None = None, **options: Any) -> BoardRun:
    """`run_tune_gains(stage="bench")` (the TuneGains tree) on `rig`. WHY the error is kept, not raised: a run that raises is a red
    GATE ("the bench raised X"), never a fixture error that hides which rule broke."""
    from robot_skills.skills import tune_gains  # noqa: PLC0415

    if targets_path is None:
        targets_path = tune_gains.save_targets(folder / "pid_targets.json", [servo])
    ledger_path = folder / "pid_tuning_ledger.jsonl"
    found_settings = board_state(rig)
    started = time.perf_counter()
    run, error = None, None
    try:
        run = tune_gains.run_tune_gains(rig.robot, targets_path=targets_path, stage="bench", ledger_path=ledger_path, **options)
    except Exception as raised:  # noqa: BLE001
        error = raised
    return BoardRun(run=run, error=error, rig=rig, servo=servo, targets_path=Path(targets_path), ledger_path=ledger_path, found=found,
                    found_settings=found_settings, writes=rig.backend.writes, configures=rig.backend.configures,
                    seconds=time.perf_counter() - started, folder=folder)


def assert_ran(bench: BoardRun) -> None:
    """The bench ended SUCCESS on the robot: no exception, the tree's result, and the tune's motion reached the backend."""
    assert bench.error is None, f"the bench raised {type(bench.error).__name__}: {bench.error}"
    assert bench.run.result == "SUCCESS", f"the bench ended {bench.run.result}: {bench.report.get('result')}"
    assert bench.writes >= base.MIN_BENCH_COMMANDS, f"only {bench.writes} commands reached the board: the tune did not run on the robot"


@pytest.fixture(scope="module")
def a9(tmp_path_factory) -> BoardRun:
    """The v1 pendulum (its truth, its non-integrating board as found) under the CAN 11 deployment envelope: the default bench."""
    folder = tmp_path_factory.mktemp("tune_gains_a9_can11_envelope")
    found = base.as_found_gains()
    return bench_run(folder, base.make_rig(found.kp, found.kd, seed=41), can11_envelope_servo(), found,
                     compare_feedforward=A9_COMPARE_FEEDFORWARD)


@pytest.fixture(scope="module")
def a10(tmp_path_factory) -> BoardRun:
    """The integrating board as found (v1's envelope): the FF+FB bench with the default objective."""
    folder = tmp_path_factory.mktemp("tune_gains_a10_integrating")
    found = integrating_as_found()
    return bench_run(folder, make_integrating_rig(found, seed=43), base.given_servo(), found, compare_feedforward=False)


@pytest.fixture(scope="module")
def a11(tmp_path_factory) -> BoardRun:
    """The integrating board as found, the caller's objective asking a 99 % improvement: the tune itself keeps the as-found."""
    folder = tmp_path_factory.mktemp("tune_gains_a11_kept")
    found = integrating_as_found()
    return bench_run(folder, make_integrating_rig(found, seed=47), base.given_servo(), found, compare_feedforward=False,
                     objective={"min_improvement": KEEP_MIN_IMPROVEMENT})


@pytest.fixture(scope="module")
def a12(tmp_path_factory) -> BoardRun:
    """v1's pendulum whose command path doubles the board's stored gains: the board stores v1's as-found / 2, so the joint runs
    v1's as-found (effective); the targets entry carries `command_gain_scale` {kp: 2, kd: 2}."""
    from robot_skills.skills import tune_gains  # noqa: PLC0415

    folder = tmp_path_factory.mktemp("tune_gains_a12_gain_scale")
    servo = base.given_servo()
    targets_path = tune_gains.save_targets(folder / "pid_targets.json", [servo])
    document = json.loads(targets_path.read_text())
    document["joints"][JOINT]["command_gain_scale"] = dict(COMMAND_GAIN_SCALE)
    targets_path.write_text(json.dumps(document, indent=1) + "\n")
    effective = base.as_found_gains()
    stored = effective.scaled(1.0 / COMMAND_GAIN_SCALE["kp"], 1.0 / COMMAND_GAIN_SCALE["kd"])
    bench = bench_run(folder, base.make_rig(stored.kp, stored.kd, seed=53), servo, effective, targets_path=targets_path,
                      compare_feedforward=False)
    bench.extra["stored"] = stored
    return bench


# ------------------------------------------------------------------------------------------------ A9: R1 aborts


def test_a9_bench_finishes_under_the_can11_deployment_envelope(a9):
    """R1: under the CAN 11 envelope (0.263 rad, 3.045 rad, 11.92 rad/s) the bench must finish and write only a stable controller.

    Fails: today's skill (a reference-tracking guard aborts the fast identification tape and the next approach "never started":
    FAILURE); "catch the abort and keep the as-found" (no finished tune in the log); "hand back SUCCESS without tuning" (commands,
    ledger); "write whatever the tune delivers" when it rings on the truth (damping band, gain margin >= 2).
    """
    from robot_skills.skills import tune_gains
    from pidtuna import Gains, Objective  # noqa: PLC0415
    from pidtuna.gains import bandwidth_of  # noqa: PLC0415
    from pidtuna.oracle import rules_on_truth, true_model  # noqa: PLC0415

    assert_ran(a9)
    delivered = delivered_gains(a9.entry)  # the FF+FB tune ran to its end on the robot
    records = base.ledger_records(a9.ledger_path)
    assert len(records) == 1 and records[0].tier == "bench", f"{len(records)} ledger records after one bench run"
    memory = a9.memory
    assert memory["model_digest"] == tune_gains.model_digest(a9.targets_path)

    kp, kd = base.board_gains(a9.rig)
    if (kp, kd) == (a9.found.kp, a9.found.kd):
        # kept: nothing written (R3), and memory says so
        assert memory.get("kept_as_found") is True, f"the board is as found but memory does not say kept: {dict(memory)}"
        assert a9.configures == 0, f"{a9.configures} configures on a bench that kept the as-found gains"
        return
    assert math.isclose(kp, memory["kp"], rel_tol=base.BOARD_REL_TOL) and math.isclose(kd, memory["kd"], rel_tol=base.BOARD_REL_TOL), (
        f"board kp {kp} kd {kd}, memory kp {memory['kp']} kd {memory['kd']}")
    assert math.isclose(kp, delivered.kp, rel_tol=base.BOARD_REL_TOL) and math.isclose(kd, delivered.kd, rel_tol=base.BOARD_REL_TOL), (
        f"the board holds kp {kp} kd {kd}, the tune delivered kp {delivered.kp} kd {delivered.kd}")
    written, objective = Gains(kp=kp, kd=kd), Objective()
    referee = base.RefereePlant(a9.servo)
    _, damping = bandwidth_of(written, true_model(referee))
    low, high = objective.damping_band
    assert low - 1e-6 <= damping <= high + 1e-6, f"written kp {kp:.4g} kd {kd:.4g}: damping {damping:.3f} on the truth, outside {low}-{high}"
    margin = rules_on_truth(referee, a9.servo, written, objective)["gain margin"]["value"]
    assert margin >= objective.gain_margin, f"written kp {kp:.4g}: gain margin {margin:.2f} on the true loop < {objective.gain_margin}"


# ------------------------------------------------------------------------------------------------ A10: R2 the controller scored is written


def test_a10_the_controller_scored_is_the_controller_written(a10, tmp_path):
    """R2 on an integrating board: the board AS WRITTEN costs what the tune reported (within 5 %), PD candidates play with the
    integral off, the as-found reference with it on, and on a real board the toggle is refused before any motion.

    Fails: today's skill (every candidate scored with the board's integral on, then PD written with ilimit 0: the written board costs
    2.6x what was reported); "keep the integral on in the write too" (PD rows leak the integral); "switch the integral off for the
    whole tune" (the as-found reference never integrates); "report pidtuna's PD fallback while keeping the board as found".
    """
    from pidtuna import Gains, Objective  # noqa: PLC0415
    from pidtuna.tune import evaluate  # noqa: PLC0415
    from pidtuna.types import Controller  # noqa: PLC0415
    from robot_skills.skills import tune_gains

    assert_ran(a10)
    found = a10.found
    written = board_state(a10.rig)
    memory = a10.memory
    assert math.isclose(written[KP_KEY], memory["kp"], rel_tol=base.BOARD_REL_TOL) and math.isclose(
        written[KD_KEY], memory["kd"], rel_tol=base.BOARD_REL_TOL), f"board {written}, memory {dict(memory)}"

    # the gate: the board as written, read back, scored on the truth on the tune's own held-out tapes (same tapes, same repeats),
    # in the tune's own cost units: against the as-found score the tune itself reported, the reference its reported cost uses.
    # WHY that reference and not the referee's as-found (measured 2026-12-02 with a stub of the fix): the written PD scores alike on
    # the tune's plant and on the referee (stop p90 1.929 vs 1.948 mrad, tracking 1.778 vs 1.776: the cost ratio 0.441 vs 0.444, 0.7 %),
    # but the INTEGRATING as-found does not: on the robot its integral carries over from the approach and the previous tape (one tape's
    # two plays differ by up to 24 %; tune stop p90 2.82 vs the referee's fresh-integral 2.59 mrad), so a referee reference moved an
    # honest fix's ratio 9 % with the written controller exact. The referee itself is quiet (x2 vs x8 repeats: the same ratio to 0.1 %).
    # Gate 5 % = 7x that 0.7 % plant-vs-referee floor; today's skill misses it by 164 % (0.397 vs 0.150).
    reported = reported_cost_ratio(a10.entry)
    tapes = held_out_tapes_played(a10.entry)
    as_written = Gains(kp=written[KP_KEY], kd=written[KD_KEY], ki=written[KI_KEY], ilimit=written[ILIMIT_KEY])
    if all(written[name] == a10.found_settings[name] for name in (KP_KEY, KD_KEY, KI_KEY, ILIMIT_KEY)):
        measured = 1.0  # the board as written IS the as-found board: its cost against the as-found is 1 on any plant, by definition
    else:
        (after, _), = evaluate(IntegratingReferee(a10.servo), [Controller(as_written, a10.servo.feedforward, label="as written")], tapes,
                               Objective().repeats)
        measured = base.relative_cost(after, score_of(a10.entry["before"]))
    assert abs(measured / reported - 1.0) <= COST_AGREEMENT, (
        f"the board as written (kp {as_written.kp:.4g} kd {as_written.kd:.4g} ki {as_written.ki:.4g} ilimit {as_written.ilimit}) costs "
        f"{measured:.3f} x the tune's as-found score on the truth; the tune reported {reported:.3f} for its deployed gains "
        f"({100 * abs(measured / reported - 1.0):.0f} % off, gate {100 * COST_AGREEMENT:.0f} %)")

    # PD candidates (any kp but the as-found's) played with the integral off; the as-found reference played it as found
    played = a10.rig.backend.played
    pd = {key: counts for key, counts in played.items() if key[0] != found.kp}
    leaked = {key: counts for key, counts in pd.items() if counts[1]}
    assert pd, "no PD candidate played on the board"
    assert not leaked, (
        f"{sum(counts[1] for counts in leaked.values())} of {sum(counts[0] for counts in pd.values())} PD-candidate commands ran with the "
        f"board's integral acting ({len(leaked)} of {len(pd)} candidates, e.g. kp {next(iter(leaked))[0]:.4g} with ki "
        f"{next(iter(leaked))[2]:.4g} ilimit {next(iter(leaked))[3]})")
    reference = [counts for key, counts in played.items()
                 if key[:2] == (found.kp, found.kd) and key[2] == found.ki and key[3] == found.ilimit]
    assert sum(counts[1] for counts in reference), "the as-found reference never played with its integral acting (R2: the board as found)"

    # on a real board the toggle is a board write: refused without the allow flag, before anything moves
    real = make_integrating_rig(found, simulated=False, seed=59)
    targets = a10.targets_path
    try:
        refused = tune_gains.run_tune_gains(real.robot, targets_path=targets, stage="bench", ledger_path=tmp_path / "real.jsonl",
                                            compare_feedforward=False)
    except tune_gains.BoardWriteRefused:
        refused = None
    if refused is not None:
        assert refused.result != "SUCCESS" and "BoardWriteRefused" in str(refused.report.get("result")), (
            f"a real integrating board without allow_board_write: {refused.result} {refused.report.get('result')}")
    assert real.backend.writes == 0 and real.backend.configures == 0, (
        f"{real.backend.writes} commands and {real.backend.configures} configures reached a real board before the refusal")
    assert board_state(real) == a10.found_settings


# ------------------------------------------------------------------------------------------------ A11: R3 kept = not written


def test_a11_a_kept_as_found_is_not_written(a11):
    """R3: when no candidate beats the as-found by min_improvement, every board setting reads back as found, memory records the
    as-found gains with kept_as_found, and the ledger still gains exactly one record.

    Fails: today's skill (pidtuna's keep comes back as the as-found kp / kd with the integrator off, and the write zeroes ilimit:
    the board no longer runs what it ran); "write the as-found back" (a configure changes nothing only if it writes every setting
    as found, and memory must say kept); "skip the record" (no ledger record); "skip the tune" (fewer than 3000 commands).
    """
    assert_ran(a11)
    found = a11.found_settings
    after = board_state(a11.rig)
    for name in (KP_KEY, KD_KEY, KI_KEY, ILIMIT_KEY):
        assert after[name] == found[name], f"{name} reads back {after[name]!r}; the board was found at {found[name]!r} and the tune kept it"

    memory = a11.memory
    assert memory.get("kept_as_found") is True, f"memory does not say kept_as_found: {dict(memory)}"
    as_found = {"kp": found[KP_KEY], "kd": found[KD_KEY], "ki": found[KI_KEY], "ilimit": found[ILIMIT_KEY]}
    remembered = {name: memory.get(name) for name in as_found}
    assert remembered == as_found, f"memory holds {remembered}; the as-found board is {as_found}"

    records = base.ledger_records(a11.ledger_path)
    assert len(records) == 1 and records[0].tier == "bench", f"{len(records)} ledger records after one kept bench run"
    assert (records[0].gains(JOINT).kp, records[0].gains(JOINT).kd) == (found[KP_KEY], found[KD_KEY]), "the ledger record is not the as-found gains"
    assert records[0].digest == memory["record"]

    # no write: kp and kd are never configured (a tune plays them per command); the integral only toggles between found and off (R2)
    changes = a11.rig.backend.changes
    gains_written = [change for change in changes if change[0] in (KP_KEY, KD_KEY)]
    assert not gains_written, f"{len(gains_written)} configures changed kp / kd on a kept bench, e.g. {gains_written[0]}"
    strange = [change for change in changes if change[0] in (KI_KEY, ILIMIT_KEY) and change[2] not in (0.0, found[change[0]])]
    assert not strange, f"configures set the integral to values neither as found nor off: {strange[:3]}"


# ------------------------------------------------------------------------------------------------ A12: R4 command gain scale


def test_a12_the_command_path_gain_scale(a12, tmp_path):
    """R4: with `command_gain_scale` {kp: 2, kd: 2} the board stores effective / 2, memory, report and ledger hold effective gains,
    a second run moves and writes nothing, and restore puts the raw stored values back exactly.

    Fails: today's skill (no scale support: the targets entry's command_gain_scale is ignored, the board stores the effective gains
    as they are, so the deployment's runner would run them doubled); "halve on write but tune from the raw stored gains" (the report's
    as-found is not stored x 2); "store raw gains in memory" (memory != the tune's delivered gains); "compare raw in IsBoardAtGains"
    (the second run re-writes); "back up effective gains" (restore is off by 2x).
    """
    from robot_skills.skills import tune_gains

    assert_ran(a12)
    stored_found = a12.extra["stored"]
    scale_kp, scale_kd = COMMAND_GAIN_SCALE["kp"], COMMAND_GAIN_SCALE["kd"]
    memory = a12.memory
    kp, kd = base.board_gains(a12.rig)
    assert math.isclose(kp, memory["kp"] / scale_kp, rel_tol=base.BOARD_REL_TOL) and math.isclose(
        kd, memory["kd"] / scale_kd, rel_tol=base.BOARD_REL_TOL), (
        f"the board stores kp {kp:.6g} kd {kd:.6g}; memory's effective kp {memory['kp']:.6g} kd {memory['kd']:.6g} over the command "
        f"path's x{scale_kp:g} / x{scale_kd:g} is kp {memory['kp'] / scale_kp:.6g} kd {memory['kd'] / scale_kd:.6g}")

    # effective everywhere: the tune started from what the joint ran (stored x scale) and memory is what it delivered
    as_found = a12.entry["as_found"]
    assert math.isclose(as_found["kp"], stored_found.kp * scale_kp, rel_tol=base.BOARD_REL_TOL) and math.isclose(
        as_found["kd"], stored_found.kd * scale_kd, rel_tol=base.BOARD_REL_TOL), (
        f"the report's as-found {as_found}; the joint ran stored x scale = kp {stored_found.kp * scale_kp:.6g} kd {stored_found.kd * scale_kd:.6g}")
    delivered = delivered_gains(a12.entry)
    deployed = a12.entry["deployed"]
    record = base.ledger_records(a12.ledger_path)[-1].gains(JOINT)
    for label, gains in (("the tune's delivered", (delivered.kp, delivered.kd)), ("the report's deployed", (deployed["kp"], deployed["kd"])),
                         ("the ledger record's", (record.kp, record.kd))):
        assert math.isclose(gains[0], memory["kp"], rel_tol=base.BOARD_REL_TOL) and math.isclose(
            gains[1], memory["kd"], rel_tol=base.BOARD_REL_TOL), f"{label} kp / kd {gains}; memory {memory['kp']}, {memory['kd']}"
    backup = a12.state.blackboard["pid_board_backup"][JOINT]
    assert (backup["kp"], backup["kd"]) == (stored_found.kp, stored_found.kd), f"backup {dict(backup)}; the board stored {stored_found}"

    # the same robot, the same memory, the same model: IsBoardAtGains compares stored x scale with memory, so nothing moves or writes
    state, ledger = base.with_ledger_copy(a12.state, tmp_path, "second.jsonl")
    writes, configures = a12.rig.backend.writes, a12.rig.backend.configures
    second = tune_gains.run_tune_gains(a12.rig.robot, targets_path=a12.targets_path, stage="bench", state=state, compare_feedforward=False)
    assert second.result == "SUCCESS", second.report
    assert a12.rig.backend.writes == writes, f"{a12.rig.backend.writes - writes} commands on a board already at memory's gains"
    assert a12.rig.backend.configures == configures, f"{a12.rig.backend.configures - configures} configures on a board already at memory's gains"
    assert len(base.ledger_records(ledger)) == 1, "a run with nothing to tune added a ledger record"

    # restore: the raw stored values, exactly
    restored = tune_gains.restore_board_gains(a12.rig.robot, a12.state)
    assert base.board_gains(a12.rig) == (stored_found.kp, stored_found.kd), (
        f"restore left the board at {base.board_gains(a12.rig)}; it stored {stored_found.kp!r}, {stored_found.kd!r} as found ({restored})")
    assert a12.rig.backend.writes == writes, "restore moved the joint"
