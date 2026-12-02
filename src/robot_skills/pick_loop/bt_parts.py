"""The parts a cell wires into the pick trees, and the wiring table that names them.

The wiring table is name -> implementation, one line per part, built in one place per cell (Zach, 2026-12-02: devices
and functions reach leaves through one table per cell, not through a factory hidden behind the robot driver; swapping
sim for real, or one planner for another, is one line there and the trees do not change). A leaf names the parts it
uses (`USES = ("jtc",)`) and takes exactly those with `take_parts`.

Three kinds of part:
- devices a command leaf acts on: `jtc`, `camera`, `events`. Their Protocols are below.
- functions a forward-pass leaf calls: `detect`, `rank`, `build_waypoints`, `generate_trajectory`, `view_clear_time`,
  `plan_contingencies`, `plan_ready`. Each is bound to robot_bt's `Call` (submit / poll / cancel), which decides where
  the function runs; this module does not import it (robot_skills' core never imports the tree engine).
- what the owner loop keeps to itself: `hw`, `grasp_monitor`, `clock`. No leaf is given these: the loop publishes
  their readings on the blackboard before every tick.

WHY robot_controllers is imported under TYPE_CHECKING only: robot_skills' core depends on robot_msgs alone; the
controller's answers (`Submission`, `PredictedState`, `TrajectoryEvent`) are read by attribute.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

from .bt_types import Executing, JtcStatus, PickOutcome, PlanBundle, Reaction
from .loop import LoopEvent

if TYPE_CHECKING:
    from robot_controllers.controllers.joint_trajectory import PredictedState, Submission, TrajectoryEvent
    from robot_msgs.control import ServoCommand
    from robot_msgs.manipulation import GraspStatus
    from robot_msgs.sensor import JointState
    from robot_msgs.trajectory import JointTrajectory

DEVICE_PARTS = ("jtc", "camera", "events")
FUNCTION_PARTS = ("detect", "rank", "build_waypoints", "generate_trajectory", "view_clear_time", "plan_contingencies",
                  "plan_ready")
LOOP_PARTS = ("hw", "grasp_monitor", "clock")


class Jtc(Protocol):
    """The plain joint trajectory controller (robot_controllers `JointTrajectoryController`, contract amendment 8)."""

    status: str  # running | done | aborted
    clock_s: float  # the ACTIVE trajectory's clock
    time_remaining_s: float
    active_name: str
    pending: tuple[str, float | None] | None
    trajectory: JointTrajectory  # the active one: its joint_names are the controller's

    def submit(self, trajectory: JointTrajectory, *, at_s: float | None = None, name: str = "",
               measured: JointState | None = None) -> Submission: ...
    def cancel_pending(self) -> bool: ...
    def predicted_state(self, at_s: float) -> PredictedState: ...  # a query: (position, velocity, acceleration)
    def tick(self, state: JointState, dt: float) -> tuple[ServoCommand, Mapping[str, float]]: ...  # the loop only
    def drain_events(self) -> list[TrajectoryEvent]: ...  # the loop only


class Camera(Protocol):
    def trigger(self, stamp_s: float, tag: str) -> None: ...  # arms one tag; never blocks, never returns a frame
    def poll(self) -> list[Any]: ...  # every tagged frame since the last call, whatever its tag
    def service(self, now_s: float) -> None: ...  # the loop only: a streamed camera's due frame


class Events(Protocol):
    """Where the run's records go (`ledger.PickLedger`). An observer: it never raises, and nothing a tree decides
    on is read from it."""

    def emit(self, event: LoopEvent) -> None: ...
    def submitted(self, name: str, at_s: float | None, submission: Any, now_s: float | None = None) -> None: ...
    def decision(self, plan: PlanBundle, point: str, status: GraspStatus | None, reaction: Reaction | None,
                 submission: Any, outcome: PickOutcome | None, now_s: float) -> None: ...
    def loop(self, state: str, fields: Mapping[str, Any], now_s: float) -> None: ...
    def observe(self, now_s: float, jtc: JtcStatus, events: Sequence[Any], executing: Executing) -> None: ...  # the loop only


class GraspMonitor(Protocol):
    def update(self, state: JointState, command: ServoCommand | None, signals: Mapping[str, float],
               now_s: float) -> GraspStatus: ...


class Clock(Protocol):
    def now_s(self) -> float: ...


@dataclass(frozen=True)
class CellWiring:
    """One cell's wiring table: name -> implementation, one field per part.

    Built by ONE builder function per cell and world (kinematic, MuJoCo, twin, real), never inside a leaf or a loop.
    The tree engine is handed it as `robot=wiring` and reads its time from `clock_s()`."""

    hw: Any  # robot_msgs HardwareInterface (or a cell behind one adapter): the loop's read / write
    jtc: Jtc
    camera: Camera
    events: Events
    detect: Any  # detect(photo) -> Proposals
    rank: Any  # rank(proposals, start, history) -> tuple[RankedGrasp, ...]
    build_waypoints: Any  # build_waypoints(grasp, start) -> (PickWaypoints | None, PlanResult)
    generate_trajectory: Any  # generate_trajectory(waypoints, start, executing) -> (PlannedMotion | None, PlanResult)
    view_clear_time: Any  # view_clear_time(motion) -> motion with its view-clear time filled in
    plan_contingencies: Any  # plan_contingencies(plan, ranked, history, max_attempts, view_clear) -> PlanBundle
    plan_ready: Any  # plan_ready(start, executing) -> (ReadyMotion | None, PlanResult)
    grasp_monitor: GraspMonitor
    clock: Clock
    # Tree ID -> XML text of a cell's own file for it (the proposal source: RefreshProposals / PrepareProposals).
    trees: Mapping[str, str] = field(default_factory=dict)
    engine: str = "python"  # which tree controller ticks the trees: "python" (robot_bt) or "cpp" (BehaviorTree.CPP)

    def clock_s(self) -> float:
        return self.clock.now_s()


def take_parts(params: Mapping[str, Any], uses: Sequence[str]) -> tuple[Any, ...]:
    """The parts a leaf named in its `USES`, in that order, from the wiring table the engine hands every leaf.

    A leaf touches the table only through this, so what it can reach is what it declared. A part the table does not
    have is a wiring mistake and raises (the one kind of error a leaf raises for)."""
    wiring = params.get("robot")
    if wiring is None:
        raise LookupError(f"this leaf uses {tuple(uses)} but the tree was started without a wiring table (robot=)")
    missing = [name for name in uses if getattr(wiring, name, None) is None]
    if missing:
        raise LookupError(f"the wiring table {type(wiring).__name__} has no {missing}; this leaf uses {tuple(uses)}")
    return tuple(getattr(wiring, name) for name in uses)


def jtc_status(jtc: Jtc, *, dt_s: float, now_s: float) -> JtcStatus:
    """The controller's status as one value: what the loop publishes before a tree tick, so every condition in that
    tick sees the same instant."""
    return JtcStatus(
        status=str(jtc.status), clock_s=float(jtc.clock_s), active=str(jtc.active_name),
        time_remaining_s=float(jtc.time_remaining_s), pending=jtc.pending, dt_s=float(dt_s), stamp_s=float(now_s),
    )


__all__ = [
    "DEVICE_PARTS",
    "FUNCTION_PARTS",
    "LOOP_PARTS",
    "Camera",
    "CellWiring",
    "Clock",
    "Events",
    "GraspMonitor",
    "Jtc",
    "jtc_status",
    "take_parts",
]
