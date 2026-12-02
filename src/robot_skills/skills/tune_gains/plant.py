"""pidtuna's plant seam on the robot itself: every tape a tune plays is one JointCommandSequence through `robot.run(plan)`.

    plan = tape_plan(servo, tape, controller, start={"can11_hinge": 0.26}, period_s=0.01)   # pure: data in, a plan out
    trace = RobotPlant(robot, servo).run(tape, controller)                                   # plays it, returns a pidtuna Trace

The plan is one command tape (a robot_msgs `ServoCommandTrajectory`, played row for row by the JointCommandController): a smooth
approach from where the joint is to the tape's origin under the board's own gains, `PREROLL_S` held at the origin under the controller
on trial (pidtuna ServoSim's pre-roll: gravity and friction settle under it before t = 0), then the tape, one row per command period,
each row carrying its position, velocity, the feed-forward of the REFERENCE, the controller's kp and kd and the cap. Every other joint
of the robot holds its own origin on the same tape (its feed-forward at rest, the gains `holds` names, else its board's own).

WHY on the robot, not on a twin (Zach, 2026-12-02: "we can just drop and run on the robot"; contract §1): the same tree runs on a real
backend. A tune done offline on a private twin would tune the twin. Nothing here knows whether the backend is a simulator.

WHY the board's gains for the approach: they are what the joint already runs safely; a controller under trial plays only its own
pre-roll and tape. WHY guards in the plan: the controller aborts the tape (and holds) when the joint leaves the reference by more than
pidtuna ServoSim's travel margin or exceeds its overspeed rule, the same two aborts a simulated tune applies, so a ringing candidate on
real hardware is stopped by the runner, not only scored badly afterwards.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# WHY 0.25 of the top speed: an approach is a positioning move, played as pidtuna's slowest tape class ("sweep": one move at 0.25 x
# the envelope's speed); it never goes faster than the tapes the joint is about to play
APPROACH_SPEED_SHARE = 0.25
APPROACH_MIN_S = 0.2  # a ramp of at least this long, so an approach from the origin itself is still a defined motion
TAPE_STEP = "tape"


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
    """A planned tape and where its rows sit in the command tape (rows before `first_row` are the approach and the pre-roll)."""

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


def tape_plan(servo: Any, tape: Any, controller: Any, *, start: Mapping[str, float], period_s: float,
              holds: Mapping[str, Hold] | None = None, joints: tuple[str, ...] | None = None) -> TapePlan:
    """The JointCommandSequence that plays `tape` under `controller` on `servo`'s joint, starting from the measured `start` positions.

    Pure: the same arguments give the same plan. `joints` is every joint the plan drives (default: the servo's and the holds');
    `holds` gives each other joint its origin, feed-forward and gains."""
    from pidtuna.plants.servo_sim import OVERSPEED_FACTOR, OVERSPEED_MARGIN_RAD_S, PREROLL_S, TRAVEL_MARGIN_RAD  # noqa: PLC0415
    from robot_msgs.control import Condition, FollowEnded, JointCommand, JointCommandSequence  # noqa: PLC0415
    from robot_msgs.control.primitives import Command, FailWhen, TrackingError  # noqa: PLC0415
    from robot_msgs.trajectory import ServoCommandTrajectory  # noqa: PLC0415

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
    channels = {"positions": [], "velocities": [], "feedforward_effort": [], "stiffness": [], "damping": [], "max_effort": []}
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
    trajectory = ServoCommandTrajectory(joint_names=names, t=np.arange(total) * period_s,
                                        **{key: np.stack(columns, axis=1) for key, columns in channels.items()})
    commands = tuple(JointCommand(joint=name, mode="follow", trajectory=trajectory) for name in names)
    leave = FailWhen(TrackingError((joint,), max=TRAVEL_MARGIN_RAD, dwell=0.0),
                     f"{joint} left its reference by more than {TRAVEL_MARGIN_RAD} (pidtuna's travel margin)")
    sequence = JointCommandSequence(
        joint_names=names, name=f"{joint}: {tape.name} at kp {controller.gains.kp:.4g} kd {controller.gains.kd:.4g}",
        steps=(Command(commands, name=TAPE_STEP), Condition((FollowEnded(1e9),), fail=(leave,), name=TAPE_STEP)),
        max_speed=OVERSPEED_FACTOR * servo.envelope.max_speed_rad_s + OVERSPEED_MARGIN_RAD_S, guard_policy="abort")
    return TapePlan(sequence=sequence, joint=joint, first_row=first_row, q_target=position, qd_target=velocity, tau_ff_nm=feedforward)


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
    `commands` counts every command the tapes sent; `runs` the tapes played."""

    robot: Any
    servo: Any
    holds: Mapping[str, Hold] = field(default_factory=dict)
    commands: int = 0
    runs: int = 0

    # WHY 0: a moteus-style board answers each command with the torque it requested on the tick the command latched (the reply is
    # read right after the write), pidtuna ServoSim's convention for the same rows
    torque_sample_phase = 0.0

    def _start(self) -> dict[str, float]:
        state = self.robot.joints.read()
        return {name: float(state.position[index]) for index, name in enumerate(state.name)}

    def run(self, tape: Any, controller: Any) -> Any:
        joints = tuple(self.robot.joints.joint_names)
        plan = tape_plan(self.servo, tape, controller, start=self._start(), period_s=float(self.robot.joints.period_s),
                         holds=self.holds, joints=joints)
        run = self.robot.run(plan.sequence)
        self.commands += int(run.writes)
        self.runs += 1
        trace = trace_of(self.servo, tape, controller, plan, run, source=f"robot:{getattr(self.robot.joints, 'backend_name', 'joints')}")
        if not len(trace.t) and trace.reason.startswith("aborted"):
            # WHY raise: no tape row was played (the approach itself was stopped), so there is nothing a score could mean
            raise RuntimeError(f"{self.servo.name}: {tape.name} never started: {trace.reason}")
        return trace


__all__ = ["APPROACH_SPEED_SHARE", "Hold", "RobotPlant", "TapePlan", "tape_plan", "trace_of"]
