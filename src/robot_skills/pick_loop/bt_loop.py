"""The one control period every pick cell runs: `run_period`, and `hold_until_first_period` before the first one.

    wiring = build_wiring(world)                    # the cell's one builder: name -> implementation
    tree = tree_controller(repo, tree_id, engine=wiring.engine, robot=wiring, blackboard=root_keys)
    memory = hold_until_first_period(wiring, wiring.hw.read(), dt_s)
    while True:
        result = run_period(wiring, tree, dt_s=dt_s, memory=memory, stop_requested=stop_file.exists(),
                            stop_reason="stop_file")
        if result.finished:
            break

WHY one function here and not a loop per cell (Zach, 2026-12-02: one generic behaviour-tree controller, "wiring out
in the clear air"; ruling R15): three cells run the pick trees (pick_loop_agent's sim cells, bam_pick_worlds' rung
worlds, the five-bar rig). Three copies of the tick order would drift, and a drifted tick order is a sim-to-real gap
nobody can see. A cell's harness owns only time and its world: it calls `run_period` once per control period.

One period, in this order (Zach, 2026-12-02, decision D1: "one process, one thread, one fixed order per control
period"):

| Step | Call | Notes |
|---|---|---|
| 1 | `state = wiring.hw.read()` | not called when the cell passes `state=` (the rig reads at the end of the period before) |
| 2 | `wiring.camera.service(now)` | a streamed camera's due frame; left out when no camera is wired |
| 3 | `wiring.grasp_monitor.update(state, last command, signals, now)` | no monitor wired: no status, which reads as held |
| 4 | six writes to the tree's root blackboard | `LOOP_KEYS`: state, grasp_status, jtc, executing, stop_requested, stop_reason |
| 5 | `tree.tick_once()` | before the controller, so a trajectory a leaf submits now is commanded now |
| 6 | `command, _ = wiring.jtc.tick(state, dt_s)` | always, whatever the tree answered |
| 7 | `wiring.hw.write(command)` | a world that steps itself steps here |
| 8 | `wiring.events.observe(end of period, status after the tick, jtc.drain_events(), executing)` | the records' fold |

Once the tree is finished (its root answered SUCCESS or FAILURE, a leaf raised, or a write was refused) steps 4 and 5
are left out and the rest goes on: the controller finishes what it was given and holds.

Robot_skills' core imports neither the tree engine nor robot_controllers, so the tree controller is taken as it
comes: a `tick_once()` that answers the root's status, a `blackboard` that takes `blackboard[name] = value`, and
`halt()` when it has one. robot_bt's `Simulator` and its `PythonTreeController` fit as they are. The tree reads its
time from the wiring table it was built with (`robot=wiring`, so `wiring.clock_s()`): `tick_once()` gets no argument.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
from robot_msgs.trajectory import JointTrajectory

from .bt_functions import named_by
from .bt_parts import CellWiring, jtc_status

# The root blackboard entries this loop owns: written once each, in this order, before every tree tick.
LOOP_KEYS = ("state", "grasp_status", "jtc", "executing", "stop_requested", "stop_reason")
LEAF_ERROR = "leaf_error"  # the stop reason of a run a leaf's own exception ended (ledger.OUTCOME_OF: "failed")
WRITE_REFUSED = "write_refused"  # the stop reason of a refused write whose refusal names none
ABORTED = "aborted"  # the run ended on a controller that aborted, and no leaf error or refused write came first
NO_SIGNALS: Mapping[str, float] = MappingProxyType({})  # what the grasp monitor is given when the cell passes none


@dataclass(frozen=True)
class WriteRefusal:
    """What a cell's `hw.write` returns when it will not take a command (the rig's plant: a pose guard, a speed
    profile). Any answer whose `accepted` is False is read the same way; this is the type to return when the cell
    has none of its own.

    WHY data and not an exception (Zach, 2026-12-02: a refused submit is data, never an exception; ruling R15 says
    the same of a write): the period ends in order, the records are told, and the run ends with the reason on the
    result."""

    reason: str
    detail: str = ""
    accepted: bool = False


@dataclass
class LoopMemory:
    """What `run_period` remembers from one period to the next. The cell makes one per run and passes it in.

    WHY an object the cell owns (ruling R15: no hidden state): two cells in one process each have their own, and
    nothing in this module is shared between them."""

    last_command: Any = None  # the command handed to hw.write in the period before; None before the first write
    stop_requested: bool = False  # latched: once a stop was asked for it stays asked for
    stop_reason: str = ""  # the reason given with the first request
    root_status: str = "IDLE"  # the root's last answer; FAILURE once a leaf's exception ended the tree
    tree_finished: bool = False  # the tree is never ticked again
    error: str = ""  # the exception that ended the tree, as text
    ended_by: str = ""  # what ended the run when the tree's own end did not: leaf_error, a refusal's reason, aborted
    finished: bool = False  # the run is over: the tree is finished and the controller rests


@dataclass(frozen=True)
class PeriodResult:
    """What one control period did, for the cell's own loop."""

    root_status: str  # RUNNING | SUCCESS | FAILURE: the root's last answer (it stays once the tree is finished)
    tree_ticked: bool  # the tree was ticked in this period
    state: Any  # the measured state this period ran on
    command: Any  # the command handed to hw.write
    stop_reason: str  # "" while nothing asked the run to stop; else why (a fault's reason before a request's)
    finished: bool  # the run is over: stop calling
    error: str = ""  # a leaf's exception as text, from the period it happened in until the end
    write_refusal: Any = None  # what hw.write answered when it refused this period's command


def run_period(wiring: CellWiring, tree: Any, *, dt_s: float, memory: LoopMemory, state: Any = None,
               signals: Mapping[str, float] | None = None, stop_requested: bool = False,
               stop_reason: str = "") -> PeriodResult:
    """One control period of a pick cell (the module docstring's table). Call it once per period, always with the
    same `memory`.

    `state`: the measured state when the cell has already read it; `hw.read()` is then not called. Whatever it is
    (a JointState, or the HardwareInterface's joint-named ServoState) goes to the controller, the grasp monitor and
    the `state` entry as it is. `signals`: what the cell's grasp monitor reads besides the joints (a jaw width, the
    rig's claw stall). `stop_requested` / `stop_reason`: whatever the cell listens to (a stop file, a time limit);
    latched here, so the tree sees a stop from the period it is first asked for until the end.

    Time is the cell's: `wiring.clock.now_s()` is read once at the start (every reader of this period sees that
    instant) and once after the write, for the records. A clock that has not moved by then (the harness moves it
    after this call) reads as one period on, `now + dt_s`.

    The run is over (`finished`) once the tree is finished and the controller is done or aborted with nothing
    pending. A root that answers SUCCESS or FAILURE is not ticked again (the engine would start it afresh).

    Whose exception is whose (rulings R2 and R15, 2026-12-02):
    - out of the TREE tick, or a leaf's exception the engine turned into `last_error` on the blackboard: caught.
      The tree is halted and never ticked again, the controller is ticked and written every period until it rests,
      and the result carries the error with `finished` true from the period it rests in;
    - out of `hw.read()` or `hw.write()`: the cell's own (a world's tolerance fault, a bus trip). It passes through
      untouched; from `read()` nothing else has run in that period. The cell writes its own hold;
    - nothing else is caught, and never a BaseException.
    A write the cell's `hw` refuses as data (its answer has `accepted` False) ends the run in that period with the
    refusal's reason."""
    jtc = wiring.jtc
    if state is None:
        state = wiring.hw.read()
    now_s = wiring.clock.now_s()
    if wiring.camera is not None:
        wiring.camera.service(now_s)
    grasp_status = None
    if wiring.grasp_monitor is not None:
        grasp_status = wiring.grasp_monitor.update(state, memory.last_command,
                                                   NO_SIGNALS if signals is None else signals, now_s)
    if stop_requested and not memory.stop_requested:
        memory.stop_requested, memory.stop_reason = True, str(stop_reason)

    board = tree.blackboard
    fault = ""
    tree_ticked = not memory.tree_finished
    if tree_ticked:
        # WHY one snapshot before the tick (Zach, 2026-12-02, ruling R6: nothing reads from outside the blackboard):
        # every condition of this tick sees the same instant of the controller, whatever a leaf submits meanwhile.
        before = jtc_status(jtc, dt_s=dt_s, now_s=now_s)
        board["state"] = state
        board["grasp_status"] = grasp_status
        board["jtc"] = before
        # The segments the controller itself names, looked up in what the leaves left on the port: a submit or a
        # cancel made inside the last tick is on it, and a pending trajectory the controller dropped is gone.
        board["executing"] = named_by(before, board.get("executing"))
        board["stop_requested"] = memory.stop_requested
        board["stop_reason"] = memory.stop_reason
        error_before = board.get("last_error")
        try:
            memory.root_status = tree.tick_once()
        except Exception as error:  # noqa: BLE001 - whatever a tick raised, the arm still gets its command (R2)
            fault = _abandon_tree(memory, tree, f"{type(error).__name__}: {error}")
        else:
            error_after = board.get("last_error")
            if error_after is not None and error_after != error_before:
                # WHY this counts as the exception (ruling R2: "an exception never rides out of a tick silently"):
                # with a wiring table the engine fails a leaf that raises and writes the error here instead of
                # raising, so a root that absorbed the failure would go on over a programming error.
                fault = _abandon_tree(memory, tree, str(error_after))
            elif memory.root_status != "RUNNING":
                memory.tree_finished = True

    # WHY always, whatever the tree answered (Zach, 2026-12-02, decision D9: report and wait is safe by
    # construction): every trajectory handed to the controller ends at rest somewhere safe to hold, so ticking it
    # on is how the arm finishes and holds.
    command, _ = jtc.tick(state, dt_s)
    answer = wiring.hw.write(command)
    memory.last_command = command
    refusal = answer if answer is not None and getattr(answer, "accepted", True) is False else None

    end_s = wiring.clock.now_s()
    if not end_s > now_s:
        end_s = now_s + dt_s
    after = jtc_status(jtc, dt_s=dt_s, now_s=end_s)
    # WHY drained here and nowhere else: the events of this period (a refusal or a replacement made in the tree
    # tick, an activation or an end in the controller's) reach the records once. After the write, so a write that
    # raises leaves them in the controller.
    wiring.events.observe(end_s, after, jtc.drain_events(), board.get("executing"))

    if refusal is not None and not memory.tree_finished:
        memory.tree_finished = True
        _halt(memory, tree)
    if refusal is not None and not fault:
        fault = str(getattr(refusal, "reason", "") or WRITE_REFUSED)
    if fault and not memory.ended_by:
        memory.ended_by = fault
        fields = {"reason": fault, "error": memory.error}
        if refusal is not None:
            fields["detail"] = str(getattr(refusal, "detail", ""))
        wiring.events.loop("stop", fields, end_s)
    at_rest = after.status != "running" and after.pending is None
    if not memory.finished and (refusal is not None or (memory.tree_finished and at_rest)):
        memory.finished = True
        if memory.ended_by:
            wiring.events.loop("finished", {"reason": memory.ended_by, "error": memory.error}, end_s)
        elif after.status == "aborted":
            memory.ended_by = ABORTED  # the records' own fold has seen the abort in observe
    return PeriodResult(root_status=memory.root_status, tree_ticked=tree_ticked, state=state, command=command,
                        stop_reason=memory.ended_by or memory.stop_reason, finished=memory.finished,
                        error=memory.error, write_refusal=refusal)


def hold_until_first_period(wiring: CellWiring, state: Any, dt_s: float, *, name: str = "hold") -> LoopMemory:
    """Leave the controller done, holding the measured joints, before period 0; returns the run's `LoopMemory`.

    It hands the controller a ONE-sample trajectory at the measured joints (in the controller's own joint order) and
    ticks it once. Nothing is read from or written to `hw`. The events of that tick are dropped: they name only this
    hold, which no record is about. It raises when the controller refuses the hold or is not done after the tick.

    WHY (ruling R15; measured by the SPPM lane on the real controller, 2026-12-02): a controller is built on a
    trajectory and is `running` until it has been ticked through it, and a start from rest is refused `not_at_rest`
    unless it is `done`. Without this the first pick starts a period late and every command after it is shifted by
    one tick. One sample, because a one-sample trajectory is done on its first tick; a two-sample hold needs two."""
    jtc = wiring.jtc
    joint_names = tuple(jtc.trajectory.joint_names)
    measured = dict(zip(state.name, np.asarray(state.position, dtype=float), strict=True))
    missing = [joint for joint in joint_names if joint not in measured]
    if missing:
        raise LookupError(f"the measured state has no {missing}; the controller's joints are {joint_names}")
    positions = np.array([[measured[joint] for joint in joint_names]], dtype=float)
    hold = JointTrajectory(joint_names=joint_names, t=np.zeros(1), positions=positions,
                           velocities=np.zeros_like(positions))
    answer = jtc.submit(hold, at_s=None, name=name)
    if not answer.accepted:
        raise RuntimeError(f"the controller refused the start-up hold: {answer.reason}: {answer.detail}")
    jtc.tick(state, dt_s)
    jtc.drain_events()
    if jtc.status != "done" or jtc.pending is not None:
        raise RuntimeError(f"the controller is {jtc.status} after one tick on a one-sample hold (pending: "
                           f"{jtc.pending}); a start from rest would be refused")
    return LoopMemory()


def _abandon_tree(memory: LoopMemory, tree: Any, error: str) -> str:
    """A leaf's exception ended the tree: remember it, halt the tree, never tick it again. Returns the stop reason."""
    memory.error = memory.error or error
    memory.root_status = "FAILURE"
    memory.tree_finished = True
    _halt(memory, tree)
    return LEAF_ERROR


def _halt(memory: LoopMemory, tree: Any) -> None:
    """Halt a tree that will not be ticked again, when it can be halted.

    WHY: a leaf left RUNNING with nobody ticking it is a planner call or a camera request nobody watches; its halt
    cancels it. No leaf's halt touches the controller's active trajectory, so the arm still finishes at rest."""
    halt = getattr(tree, "halt", None)
    if not callable(halt):
        return
    try:
        halt()
    except Exception as error:  # noqa: BLE001 - the run is already ending; the controller must still be ticked
        text = f"halt: {type(error).__name__}: {error}"
        memory.error = f"{memory.error}; {text}" if memory.error else text


__all__ = [
    "ABORTED",
    "LEAF_ERROR",
    "LOOP_KEYS",
    "NO_SIGNALS",
    "WRITE_REFUSED",
    "LoopMemory",
    "PeriodResult",
    "WriteRefusal",
    "hold_until_first_period",
    "run_period",
]
