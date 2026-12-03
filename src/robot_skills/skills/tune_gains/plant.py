"""pidtuna's plant seam on the robot itself: every tape a tune plays is one JointCommandSequence through `robot.run(plan)`.

    plan = tape_plan(servo, tape, controller, start={"can11_hinge": 0.26}, period_s=0.01)   # pure: data in, a plan out
    trace = RobotPlant(robot, servo).run(tape, controller)                                   # plays it, returns a pidtuna Trace

The plan is one command tape (a robot_msgs `ServoCommandTrajectory`, played row for row by the JointCommandController): the LEAD, a
smooth approach from where the joint is to the tape's origin under the board's own gains and `PREROLL_S` held at the origin under the
controller on trial (pidtuna ServoSim's pre-roll: gravity and friction settle under it before t = 0); then the TAPE, one row per
command period, each row carrying its position, velocity, the feed-forward of the REFERENCE, the controller's kp and kd and the cap.
Every other joint of the robot holds its own origin on the same tapes (its feed-forward at rest, the gains `holds` names, else its
board's own).

WHY on the robot, not on a twin (Zach, 2026-12-02: "we can just drop and run on the robot"; contract §1): the same tree runs on a real
backend. A tune done offline on a private twin would tune the twin. Nothing here knows whether the backend is a simulator.

WHY only ServoSim's two aborts (contract §11 R1, the CAN 11 rehearsal: docs/tune_gains/repro_tracking_abort.py): a tape stops when the
joint leaves the ENVELOPE (more than `travel_rad` + pidtuna's travel margin from where the tape started, the origin) or breaks pidtuna's
overspeed rule, both checked by the runner every tick, so a runaway candidate on real hardware is stopped by the runner. v1 also
aborted on 0.15 rad from the REFERENCE, a stricter rule than any simulated tune applies: a fast identification tape that saturates
and lags (as it does on the CAN 11 envelope) was cut after 0.1 s. After any abort the plant holds the joint where it is until it is at
rest (`settle`) before the next approach: an approach planned from a moving joint starts wrong.

WHY the controller's whole board state (§11 R2): a tape plays the candidate's kp and kd per command AND its integral: a PD candidate
plays with the board's integral off, the as-found controller with the integral as found (`integral`, set by `configure` between tapes,
put back as found by `restore_integral`). Scoring PD with the board's integral on and then writing PD with it off reported the written
board 2.6x better than it was. On a real board that toggle is a board write: refused without `allow_board_write`, before any motion.

WHY the board's gains for the approach: they are what the joint already runs safely; a controller under trial plays only its own
pre-roll and tape.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import board as boards

# WHY 0.25 of the top speed: an approach is a positioning move, played as pidtuna's slowest tape class ("sweep": one move at 0.25 x
# the envelope's speed); it never goes faster than the tapes the joint is about to play
APPROACH_SPEED_SHARE = 0.25
APPROACH_MIN_S = 0.2  # a ramp of at least this long, so an approach from the origin itself is still a defined motion
LEAD_STEP, TAPE_STEP, SETTLE_STEP = "lead", "tape", "settle"
# "At rest" (R1's hold after an abort): the joint moved less than REST_SPEED_RAD_S x REST_DWELL_S over the last REST_DWELL_S, read on
# positions (robot_msgs Settled measure="position": immune to per-tick velocity noise on a real board). WHY 0.01 rad/s: robot_msgs'
# own "slower than" for a joint that has reached its target (Reached.speed's default). WHY 0.2 s: four times Reached's dwell, so a
# position span is read over enough counts to mean something
REST_SPEED_RAD_S = 0.01
REST_DWELL_S = 0.2
SETTLE_TIMEOUT_S = 10.0  # not at rest after this long under the board's own gains: the robot is not in a state to tune


@dataclass(frozen=True)
class Hold:
    """A partner joint held at `origin` while another joint plays a tape: its feed-forward at rest and its gains (None = the board's)."""

    origin: float
    feedforward_nm: float = 0.0
    max_effort: float | None = None
    kp: float | None = None
    kd: float | None = None


@dataclass(frozen=True)
class TapePlan:
    """A planned tape: the sequence, and where the tape's rows sit in what it writes (rows before `first_row` are the lead)."""

    sequence: Any  # robot_msgs JointCommandSequence
    joint: str
    first_row: int
    q_target: np.ndarray
    qd_target: np.ndarray
    tau_ff_nm: np.ndarray


def _render(servo: Any, tape: Any, controller: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from pidtuna import tapes as tape_math  # noqa: PLC0415

    rate = float(servo.command_rate_hz)
    rows = int(tape_math.duration_s(tape) * rate + 1e-9) + 1
    times = np.arange(rows) / rate
    relative, velocity, acceleration = tape_math.render(tape, times)
    position = relative + (servo.envelope.origin_rad or 0.0)
    feedforward = np.asarray(controller.feedforward.torque(position, velocity, acceleration), float)
    return position, np.asarray(velocity, float), feedforward


def _check_sendable(feedforward: Any) -> None:
    # WHY refused: these two terms are keyed to each REPLY (pidtuna servo_sim.cogging_command_nm / hold_command_nm), which a plan made
    # before the motion cannot carry; sending the tape without them would score a different controller than the one asked for
    if feedforward.hold_coulomb_nm or ((feedforward.ripple_cos_nm or feedforward.ripple_sin_nm) and feedforward.ripple_keyed_to != "firmware"):
        raise ValueError("a feed-forward keyed to the reply (hold friction, host cogging) cannot be planned ahead; "
                         "only reference-keyed terms (and firmware cogging) play through a command tape")


def _approach(start: float, origin: float, speed: float, period_s: float) -> np.ndarray:
    """Positions of a smoothstep ramp from `start` to `origin` at most `speed`, one per period (the last one AT the origin)."""
    distance = abs(origin - start)
    seconds = max(APPROACH_MIN_S, 1.5 * distance / speed)  # smoothstep's peak speed is 1.5 x its mean
    rows = max(1, int(math.ceil(seconds / period_s)))
    fraction = np.arange(1, rows + 1) / rows
    return start + (origin - start) * fraction * fraction * (3.0 - 2.0 * fraction)


def _follow(names: tuple[str, ...], channels: Mapping[str, list], rows: slice, period_s: float) -> tuple:
    from robot_msgs.control import JointCommand  # noqa: PLC0415
    from robot_msgs.trajectory import ServoCommandTrajectory  # noqa: PLC0415

    columns = {key: np.stack(values, axis=1)[rows] for key, values in channels.items()}
    count = len(next(iter(columns.values())))
    trajectory = ServoCommandTrajectory(joint_names=names, t=np.arange(count) * period_s, **columns)
    return tuple(JointCommand(joint=name, mode="follow", trajectory=trajectory) for name in names)


def tape_plan(servo: Any, tape: Any, controller: Any, *, start: Mapping[str, float], period_s: float,
              holds: Mapping[str, Hold] | None = None, joints: tuple[str, ...] | None = None) -> TapePlan:
    """The JointCommandSequence that plays `tape` under `controller` on `servo`'s joint, starting from the measured `start` positions.

    Pure: the same arguments give the same plan. `joints` is every joint the plan drives (default: the servo's and the holds');
    `holds` gives each other joint its origin, feed-forward and gains. The integral is not in the plan: it is a board setting
    (`RobotPlant.integral`)."""
    from pidtuna.plants.servo_sim import OVERSPEED_FACTOR, OVERSPEED_MARGIN_RAD_S, PREROLL_S, TRAVEL_MARGIN_RAD  # noqa: PLC0415
    from robot_msgs.control import Condition, FollowEnded, JointCommandSequence  # noqa: PLC0415
    from robot_msgs.control.primitives import Command, Delay, Drift, FailWhen  # noqa: PLC0415

    _check_sendable(controller.feedforward)
    holds = dict(holds or {})
    joint = servo.name
    names = tuple(joints) if joints is not None else (joint, *[name for name in holds if name != joint])
    missing = [name for name in names if name != joint and name not in holds]
    if missing:
        raise ValueError(f"no hold for {missing}: every joint the plan drives holds somewhere while {joint} plays")
    if abs(period_s * servo.command_rate_hz - 1.0) > 1e-6:
        raise ValueError(f"the robot's period {period_s} s is not the servo's command rate {servo.command_rate_hz} Hz")
    origin = servo.envelope.origin_rad or 0.0
    cap = float(servo.torque_cap_nm)
    position, velocity, feedforward = _render(servo, tape, controller)
    hold_nm = float(controller.feedforward.torque(origin, 0.0, 0.0))
    speed = APPROACH_SPEED_SHARE * servo.envelope.max_speed_rad_s
    approach = _approach(float(start[joint]), origin, speed, period_s)
    preroll = int(round(PREROLL_S / period_s))
    approach_rows, total = len(approach), len(approach) + preroll + len(position)
    first_row = approach_rows + preroll

    def column(values_approach, values_preroll, values_tape):
        return np.concatenate([np.broadcast_to(values_approach, (approach_rows,)), np.full(preroll, values_preroll),
                               np.broadcast_to(values_tape, (len(position),))]).astype(float)

    nan = math.nan
    channels: dict[str, list] = {"positions": [], "velocities": [], "feedforward_effort": [], "stiffness": [], "damping": [], "max_effort": []}
    for name in names:
        if name == joint:
            approach_velocity = np.gradient(approach, period_s) if approach_rows > 1 else np.zeros(1)
            approach_velocity[-1] = 0.0
            channels["positions"].append(column(approach, origin, position))
            channels["velocities"].append(column(approach_velocity, 0.0, velocity))
            channels["feedforward_effort"].append(column(np.asarray(controller.feedforward.torque(approach, 0.0, 0.0), float), hold_nm, feedforward))
            # NaN = the board's own gain (robot_msgs ServoCommand): the approach runs under the as-found board
            channels["stiffness"].append(column(nan, controller.gains.kp, controller.gains.kp))
            channels["damping"].append(column(nan, controller.gains.kd, controller.gains.kd))
            channels["max_effort"].append(np.full(total, cap))
        else:
            hold = holds[name]
            ramp = _approach(float(start[name]), hold.origin, speed, period_s)
            ramp = ramp[:total] if len(ramp) >= total else np.concatenate([ramp, np.full(total - len(ramp), hold.origin)])
            channels["positions"].append(ramp)
            channels["velocities"].append(np.zeros(total))
            channels["feedforward_effort"].append(np.full(total, float(hold.feedforward_nm)))
            channels["stiffness"].append(np.full(total, nan if hold.kp is None else float(hold.kp)))
            channels["damping"].append(np.full(total, nan if hold.kd is None else float(hold.kd)))
            channels["max_effort"].append(np.full(total, nan if hold.max_effort is None else float(hold.max_effort)))
    # R1: the envelope rule, measured from where the tape starts (the joint at its origin after the pre-roll), checked every tick.
    # WHY one follow and a Delay over the lead (not two follows): the controller plays one command tape row for row, so row k is the
    # k-th write; a second follow would take over on the tick the first one ends and drop its last row. The Delay ends on the tick that
    # writes the tape's first row, so the Drift's anchor is the joint where the tape starts.
    leave = FailWhen(Drift(joint, max=servo.envelope.travel_rad + TRAVEL_MARGIN_RAD),
                     f"{joint} left its envelope (travel {servo.envelope.travel_rad:g} + pidtuna's margin {TRAVEL_MARGIN_RAD:g})")
    sequence = JointCommandSequence(
        joint_names=names, name=f"{joint}: {tape.name} at kp {controller.gains.kp:.4g} kd {controller.gains.kd:.4g}",
        steps=(Command(_follow(names, channels, slice(0, total), period_s), name=LEAD_STEP),
               Delay(first_row * period_s, name=LEAD_STEP),
               Condition((FollowEnded(1e9),), fail=(leave,), name=TAPE_STEP)),
        # R1: pidtuna ServoSim's overspeed rule, aborted on by the runner (robot_msgs: a drive pushing the joint past it)
        max_speed=OVERSPEED_FACTOR * servo.envelope.max_speed_rad_s + OVERSPEED_MARGIN_RAD_S, guard_policy="abort")
    return TapePlan(sequence=sequence, joint=joint, first_row=first_row, q_target=position, qd_target=velocity, tau_ff_nm=feedforward)


def settle_plan(start: Mapping[str, float], feedforward: Mapping[str, float], caps: Mapping[str, float | None], *, period_s: float,
                joints: tuple[str, ...]) -> Any:
    """Hold every joint where it is (`start`, measured), under its board's own gains and its feed-forward at that pose, until all are
    at rest (R1: before the next approach after an abort). Pure."""
    from robot_msgs.control import Condition, JointCommandSequence, Settled  # noqa: PLC0415
    from robot_msgs.control.primitives import Command  # noqa: PLC0415

    rows = int(math.ceil(SETTLE_TIMEOUT_S / period_s)) + 1
    nan = math.nan
    channels = {"positions": [np.full(rows, float(start[name])) for name in joints], "velocities": [np.zeros(rows) for _ in joints],
                "feedforward_effort": [np.full(rows, float(feedforward.get(name, 0.0))) for name in joints],
                "stiffness": [np.full(rows, nan) for _ in joints], "damping": [np.full(rows, nan) for _ in joints],
                "max_effort": [np.full(rows, nan if caps.get(name) is None else float(caps[name])) for name in joints]}
    rest = Settled(joints=joints, speed=REST_SPEED_RAD_S, dwell=REST_DWELL_S, measure="position")
    return JointCommandSequence(joint_names=joints, name="hold until at rest",
                                steps=(Command(_follow(joints, channels, slice(0, rows), period_s), name=SETTLE_STEP),
                                       Condition((rest,), timeout=SETTLE_TIMEOUT_S, name=SETTLE_STEP)),
                                max_speed=None)


def trace_of(servo: Any, tape: Any, controller: Any, plan: TapePlan, run: Any, source: str = "robot") -> Any:
    """The pidtuna Trace of one played tape: row k's reply is the state read after row k's command (the board answers a command on
    the tick it latches). Rows after an abort are missing; the first row past pidtuna ServoSim's travel or overspeed rule ends the trace
    there, as the sim would have stopped."""
    from pidtuna.plants.servo_sim import OVERSPEED_FACTOR, OVERSPEED_MARGIN_RAD_S, TRAVEL_MARGIN_RAD  # noqa: PLC0415
    from pidtuna.types import Trace  # noqa: PLC0415

    states = list(run.states)
    column = states[0].name.index(plan.joint) if states else 0
    replies = states[1 + plan.first_row:]
    rows = min(len(plan.q_target), len(replies))
    q = np.array([float(state.position[column]) for state in replies[:rows]])
    qd = np.array([float(state.velocity[column]) if state.velocity is not None else math.nan for state in replies[:rows]])
    tau = np.array([float(state.effort[column]) if state.effort is not None else math.nan for state in replies[:rows]])
    reason = "complete" if run.status == "done" and rows == len(plan.q_target) else f"aborted: {getattr(run.result, 'reason', '') or run.status}"
    origin = servo.envelope.origin_rad or 0.0
    travel = servo.envelope.travel_rad + TRAVEL_MARGIN_RAD
    speed = OVERSPEED_FACTOR * servo.envelope.max_speed_rad_s + OVERSPEED_MARGIN_RAD_S
    beyond = np.nonzero((np.abs(q - origin) > travel) | (np.abs(qd) > speed) | ~np.isfinite(q))[0]
    if len(beyond):
        row = int(beyond[0])
        reason = "diverged" if not math.isfinite(q[row]) else "travel" if abs(q[row] - origin) > travel else "overspeed"
        rows = row
    rate = float(servo.command_rate_hz)
    return Trace(tape=tape, controller=controller, t=np.arange(rows) / rate, q=q[:rows], qd=qd[:rows], tau_nm=tau[:rows],
                 q_target=plan.q_target[:rows], qd_target=plan.qd_target[:rows], tau_ff_nm=plan.tau_ff_nm[:rows],
                 torque_cap_nm=float(servo.torque_cap_nm), reason=reason, source=source)


@dataclass
class RobotPlant:
    """A pidtuna `Plant` whose tapes play on `robot` (a robot_bt SequenceRobot: `robot.run(plan)`, `robot.joints`).

    `holds`: where every other joint of the robot waits while this one plays (contract: the robot moves only through `robot`).
    `found`: the joint's board as found (pidtuna Gains with its ki and ilimit): the integral each tape sets is toggled from it and put
    back to it (`restore_integral`); None leaves the integral alone. `allow_board_write`: a real board's integral may be toggled.
    `feedforward`: each joint's feed-forward at a pose, for the hold after an abort. `commands` counts every command sent; `runs` the
    tapes played; `aborts` the tapes that did not finish."""

    robot: Any
    servo: Any
    holds: Mapping[str, Hold] = field(default_factory=dict)
    found: Any = None
    allow_board_write: bool = False
    feedforward: Mapping[str, Any] = field(default_factory=dict)
    commands: int = 0
    runs: int = 0
    aborts: int = 0
    settles: int = 0

    # WHY 0: a moteus-style board answers each command with the torque it requested on the tick the command latched (the reply is
    # read right after the write), pidtuna ServoSim's convention for the same rows
    torque_sample_phase = 0.0

    def __post_init__(self) -> None:
        if self.found is not None and self.found.integrates and any(boards.integral_settings(self.robot, self.servo.name)):
            # R2: on a real board the integral toggle is a board write, refused before the first tape moves anything
            boards.check_write_allowed(self.robot, self.allow_board_write, "switching the board's integral per candidate (R2)")

    def _state(self) -> Any:
        return self.robot.joints.read()

    def integral(self, controller: Any) -> None:
        """Set the board's integral to the one `controller` states (on as found, or off for a PD candidate); configure only on a change."""
        if self.found is None:
            return
        joint = self.servo.name
        wanted = boards.integral_values(self.robot, joint, controller.gains, self.found)
        settings = self.robot.joints.settings()
        changed = {name: value for name, value in wanted.items() if boards._plain(settings[name]) != value}
        if changed:
            boards.check_write_allowed(self.robot, self.allow_board_write, "switching the board's integral per candidate (R2)")
            self.robot.joints.configure(**changed)

    def restore_integral(self) -> None:
        """Put the board's integral back as found (after the tune: the board as found until something is written)."""
        if self.found is not None:
            self.integral(_Found(self.found))

    def settle(self) -> None:
        """Hold every joint where it is until all are at rest (R1); RuntimeError when it does not come to rest."""
        state = self._state()
        names = tuple(self.robot.joints.joint_names)
        start = {name: float(state.position[index]) for index, name in enumerate(state.name)}
        feedforward = {name: float(model.torque(start[name], 0.0, 0.0)) for name, model in self.feedforward.items() if name in start}
        if self.servo.name not in feedforward:
            feedforward[self.servo.name] = float(self.servo.feedforward.torque(start[self.servo.name], 0.0, 0.0))
        caps = {name: hold.max_effort for name, hold in self.holds.items()}
        caps[self.servo.name] = float(self.servo.torque_cap_nm)
        run = self.robot.run(settle_plan(start, feedforward, caps, period_s=float(self.robot.joints.period_s), joints=names))
        self.commands += int(run.writes)
        self.settles += 1
        if run.status != "done":
            raise RuntimeError(f"{self.servo.name}: not at rest {SETTLE_TIMEOUT_S:g} s after an abort under the board's own gains "
                               f"({getattr(run.result, 'reason', '') or run.status}); the tune stops here")

    def _play(self, tape: Any, controller: Any) -> Any:
        state = self._state()
        start = {name: float(state.position[index]) for index, name in enumerate(state.name)}
        plan = tape_plan(self.servo, tape, controller, start=start, period_s=float(self.robot.joints.period_s),
                         holds=self.holds, joints=tuple(self.robot.joints.joint_names))
        run = self.robot.run(plan.sequence)
        self.commands += int(run.writes)
        trace = trace_of(self.servo, tape, controller, plan, run, source=f"robot:{getattr(self.robot.joints, 'backend_name', 'joints')}")
        if not trace.complete or run.status != "done":
            self.aborts += 1
            self.settle()  # R1: at rest before anything else is planned from this pose
        return trace

    def run(self, tape: Any, controller: Any) -> Any:
        self.integral(controller)
        trace = self._play(tape, controller)
        if not len(trace.t) and trace.reason.startswith("aborted"):
            # the lead itself was stopped: once more, from rest. WHY not raise if it stops again: a controller whose own pre-roll
            # breaks the overspeed rule is a candidate pidtuna must reject, as ServoSim's empty, incomplete trace makes it do
            trace = self._play(tape, controller)
        self.runs += 1
        return trace


@dataclass(frozen=True)
class _Found:
    gains: Any


__all__ = ["APPROACH_SPEED_SHARE", "Hold", "RobotPlant", "TapePlan", "settle_plan", "tape_plan", "trace_of"]
