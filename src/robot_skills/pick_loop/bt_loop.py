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

import queue
import threading
import time
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np
from robot_msgs.trajectory import JointTrajectory

from .bt_functions import named_by, truthy
from .bt_handoff import ADDRESSED, ONE_SHOTS, down_key
from .bt_parts import CellWiring, jtc_status
from .bt_types import Answer, LoopFault, ReportedUp, SubmitAnswer

# The root blackboard entries this loop owns: written once each, in this order, before every tree tick.
LOOP_KEYS = ("state", "grasp_status", "jtc", "executing", "stop_requested", "stop_reason")
LEAF_ERROR = "leaf_error"  # the stop reason of a run a leaf's own exception ended (ledger.OUTCOME_OF: "failed")
WRITE_REFUSED = "write_refused"  # the stop reason of a refused write whose refusal names none
ABORTED = "aborted"  # the run ended on a controller that aborted, and no leaf error or refused write came first
NO_SIGNALS: Mapping[str, float] = MappingProxyType({})  # what the grasp monitor is given when the cell passes none
EXECUTE = ADDRESSED[0]  # the one addressed subtree that is not a one-shot: the open attempt the control loop owns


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
    planning: Any = None  # two loops on one thread: the PlanningResult of the planning tick run in this period
    writes_refused: bool = False  # two loops: the plant refused this period's write (true until one is taken)


def run_period(wiring: CellWiring, tree: Any, *, dt_s: float, memory: LoopMemory, state: Any = None,
               signals: Mapping[str, float] | None = None, stop_requested: bool = False,
               stop_reason: str = "", handoff: Any = None, planning: Any = None,
               stop_on_error: bool = False) -> PeriodResult:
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
    refusal's reason.

    `handoff` given: the CONTROL loop's period of the two loops (`run_control_period`, TWO_LOOPS.md 4.1): `tree` is
    ControlTree, `memory` a `ControlMemory`, `planning` a `SameThreadPlanning` on one thread (None on the rig, where
    thread planning calls `run_planning_period` itself). `handoff=None` is the period above, exactly as the committed
    tests define it; `planning` and `stop_on_error` are read only with a hand-off."""
    if handoff is not None:
        return run_control_period(wiring, tree, dt_s=dt_s, memory=memory, handoff=handoff, state=state,
                                  signals=signals, stop_requested=stop_requested, stop_reason=stop_reason,
                                  planning=planning, stop_on_error=stop_on_error)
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


# ================================================================================================ the two loops
# Zach, 2026-12-02 (ruling R18): "we do have like this very small behavior tree that we are running within the control
# loop ... But actually ... the higher level behavior trees are ticking at a slower rate"; and (ruling R20): "if things
# trip, it shouldn't just, like, stop ... the behavior tree just keeps on ticking". Contract TWO_LOOPS.md 3 and 4:
# thread control ticks ControlTree every period and is the only writer of the controller; thread planning ticks the
# pick tree; between them the hand-off's two latest-value records. Nothing here ends a run on a fault: only a stop, the
# pick count, an empty tray or a refused recovery do (the planning tree decides those), and `stop_on_error=True` (tests)
# turns a tree EXCEPTION into an end.

#: The most faults the up record carries (TWO_LOOPS.md 3.1); the most frames it carries.
MAX_FAULTS = 8
MAX_PHOTOS = 8
#: The most queued planning records the control period hands the ledger in one period (TWO_LOOPS.md 6, critique 12).
EVENTS_PER_PERIOD = 64
#: The most cleared fault ids the planning period hands down (twice the faults up can carry: none is ever re-offered).
MAX_CLEARED = 2 * MAX_FAULTS
PLANNING_STALLED = "planning_stalled"
CONTROL_TREE_ERROR = "control_tree_error"
PLANNING_TREE_ERROR = "planning_tree_error"


@dataclass
class ControlMemory:
    """What the control period remembers from one period to the next (one per run, the cell's). Every container in it
    is bounded: a period allocates nothing that grows with the length of the run."""

    period: int = 0  # control periods run so far: the next one's number
    last_command: Any = None
    stop_requested: bool = False  # latched, with its first reason: published up (the stop files are read here, P6)
    stop_reason: str = ""
    writes_refused: bool = False  # the plant refused the last write: true from the next period until one is taken
    execute: Any = None  # the current ExecuteGraspMotion Request: the open attempt this loop owns (TWO_LOOPS.md 3.3)
    execute_over: bool = True  # its subtree answered FAILURE (over) for it
    run_ids: dict = field(default_factory=dict)  # one-shot subtree -> the id last taken: run once per id
    answers: dict = field(default_factory=dict)  # subtree -> the newest Answer
    faults: list = field(default_factory=list)  # open control-side LoopFaults, oldest first, at most MAX_FAULTS
    fault_count: int = 0
    stalled: bool = False  # the newest down record is older than down_max_age_s
    trigger_tag: str = ""  # the last camera trigger armed from down: each tag once
    photos: deque = field(default_factory=lambda: deque(maxlen=MAX_PHOTOS))
    control_tree_errors: int = 0
    refused_handovers: int = 0  # timed submits refused in_the_past: data, never a stop (TWO_LOOPS.md 4.2)
    planning_events: Any = None  # ledger.QueuedEvents of a planning loop on another thread: drained here, 64 a period
    root_status: str = "RUNNING"  # ControlTree never answers; FAILURE once stop_on_error ended it
    tree_finished: bool = False  # only with stop_on_error: an exception ended the control tree
    error: str = ""
    ended_by: str = ""
    finished: bool = False


@dataclass
class PlanningMemory:
    """What the planning period remembers from one tick to the next (one per run)."""

    stop_requested: bool = False  # latched: up's stop, or a refused recovery
    stop_reason: str = ""
    cleared: tuple = ()  # fault ids the planning tree cleared: handed down, at most MAX_CLEARED
    faults: list = field(default_factory=list)  # open planning-side LoopFaults (planning_tree_error)
    fault_count: int = 0
    seen_answers: dict = field(default_factory=dict)  # subtree -> (id, status) the planning side last saw
    late_answers: int = 0  # control answers the planning tree read one period after they were given (TWO_LOOPS 7.1)
    ticks: int = 0
    errors: int = 0
    root_status: str = "IDLE"
    root_finished: bool = False  # the root answered: never ticked again (R15)
    error: str = ""
    finished: bool = False


@dataclass(frozen=True)
class PlanningResult:
    """What one planning period did. Wall and CPU time are here and never in the records (critique 11)."""

    root_status: str
    ticked: bool
    tick_wall_s: float
    tick_cpu_s: float
    stop_reason: str
    finished: bool
    error: str = ""
    down: Any = None  # the HandedDown this tick published


class SameThreadPlanning:
    """The planning loop on the control loop's own thread (sim, R18's "same thread"): `run_period` calls the planning
    period itself every `every_n`-th control period (periods 0, N, 2N, ...), right after it published up. At N = 1
    the control period takes the down record it just got; at N > 1 it takes it one period later, the rig's order
    (TWO_LOOPS.md 4.1, critiques 6 and 27: `down_delay_periods`)."""

    def __init__(self, wiring: Any, tree: Any, memory: PlanningMemory | None = None, *, every_n: int = 1,
                 lead_s: float | None = None, stop_on_error: bool = False) -> None:
        if int(every_n) < 1:
            raise ValueError(f"every_n is {every_n}: the planning loop ticks every N >= 1 control periods")
        self.wiring, self.tree = wiring, tree
        self.memory = PlanningMemory() if memory is None else memory
        self.every_n = int(every_n)
        self.down_delay_periods = 0 if self.every_n == 1 else 1
        self.lead_s = lead_s
        self.stop_on_error = stop_on_error
        self.last: PlanningResult | None = None

    def due(self, period: int) -> bool:
        return period % self.every_n == 0

    def planning_lead_s(self, dt_s: float) -> float:
        """TWO_LOOPS.md 5.1: 0 at N = 1 on one thread; T_p + T_c in sim at N > 1."""
        if self.lead_s is not None:
            return float(self.lead_s)
        return 0.0 if self.every_n == 1 else (self.every_n + 1) * float(dt_s)

    def run(self, up: Any, handoff: Any, dt_s: float) -> PlanningResult:
        self.last = run_planning_period(self.wiring, self.tree, memory=self.memory, up=up, handoff=handoff,
                                        lead_s=self.planning_lead_s(dt_s), stop_on_error=self.stop_on_error)
        return self.last


#: the planning thread's name (TWO_LOOPS.md: a loop is a thread name, the rate belongs to the thread)
PLANNING_THREAD_NAME = "planning"
LOCKSTEP, FREE_RUNNING = "lockstep", "free_running"


class ThreadPlanning(SameThreadPlanning):
    """The planning loop on a `threading.Thread` of its own, named "planning", ticking `run_planning_period` from the
    newest up record. Two modes:

    - `lockstep` (sim on a simulated clock, faster than real time): `run_period` hands the due tick (every `every_n`-th
      control period, as `SameThreadPlanning`) to the planning thread and WAITS for it before going on, so the control
      loop never advances its clock past a planning tick that is due. Deterministic: a re-run is byte-identical, and the
      records equal `SameThreadPlanning`'s at the same rates (the same calls in the same order; only the OS thread
      that runs the planning tick differs).
    - `free_running` (the honest real-time measurement): `start(handoff, dt_s)` runs the thread on its own at
      `rate_hz` of the wall clock, each tick as long as it takes; the control period never runs or waits for it
      (`due()` is always False: it only takes the newest down record). A tick that overruns its period starts the next
      one at once (no catch-up burst), and the overrun is counted.

    The planning side writes the ledger only through the cell's `ledger.QueuedEvents` (ControlMemory.planning_events,
    drained 64 a period on thread control): the cell builds that queue; this class owns only the thread.
    WHY (Zach, 2026-12-02, ruling R18: "the planning thing should actually be in like ... the planning loop ... and it
    may not be running at 100 hertz"; TWO_LOOPS.md 6): control stays the only writer of the controller, and a slow plan
    never stretches a control period. An exception out of the thread itself (never a tree's: run_planning_period
    handles those, R20) is kept and raised on thread control at its next `due()`."""

    def __init__(self, wiring: Any, tree: Any, memory: PlanningMemory | None = None, *, every_n: int = 1,
                 lead_s: float | None = None, stop_on_error: bool = False, mode: str = LOCKSTEP,
                 rate_hz: float | None = None, wall_clock=time.perf_counter) -> None:
        super().__init__(wiring, tree, memory, every_n=every_n, lead_s=lead_s, stop_on_error=stop_on_error)
        if mode not in (LOCKSTEP, FREE_RUNNING):
            raise ValueError(f"mode {mode!r} is not {LOCKSTEP!r} or {FREE_RUNNING!r}")
        if mode == FREE_RUNNING and not (rate_hz is not None and rate_hz > 0.0):
            raise ValueError("a free-running planning thread needs its own rate_hz > 0")
        self.mode, self.rate_hz, self.wall_clock = mode, rate_hz, wall_clock
        self.thread: threading.Thread | None = None
        self.crash: BaseException | None = None
        self.tick_walls_s: list[float] = []  # free-running: wall seconds of each tick (run_planning_period's own)
        self.tick_cpus_s: list[float] = []
        self.overruns = 0  # free-running: ticks that took longer than 1 / rate_hz
        self._jobs: queue.Queue = queue.Queue(maxsize=1)
        self._done: queue.Queue = queue.Queue(maxsize=1)
        self._stop = threading.Event()

    # ---- lockstep ----------------------------------------------------------------------------------------------------
    def due(self, period: int) -> bool:
        if self.crash is not None:
            raise RuntimeError(f"the planning thread died: {type(self.crash).__name__}: {self.crash}") from self.crash
        return self.mode == LOCKSTEP and super().due(period)

    def run(self, up: Any, handoff: Any, dt_s: float) -> PlanningResult:
        if self.mode != LOCKSTEP:
            raise RuntimeError("a free-running planning thread is never run by the control period")
        if self.thread is None:
            self._start(self._lockstep_loop)
        self._jobs.put((up, handoff, self.planning_lead_s(dt_s)))
        result, error = self._done.get()
        if error is not None:
            raise error
        self.last = result
        return result

    def _lockstep_loop(self) -> None:
        while True:
            job = self._jobs.get()
            if job is None:
                return
            up, handoff, lead_s = job
            try:
                result = run_planning_period(self.wiring, self.tree, memory=self.memory, up=up, handoff=handoff,
                                             lead_s=lead_s, stop_on_error=self.stop_on_error)
            except BaseException as error:  # noqa: BLE001 - handed back to thread control, raised there
                self._done.put((None, error))
            else:
                self._done.put((result, None))

    # ---- free-running ------------------------------------------------------------------------------------------------
    def start(self, handoff: Any, dt_s: float) -> None:
        """Free-running: start the thread on `handoff` (lockstep starts itself at its first due tick)."""
        if self.mode != FREE_RUNNING:
            raise RuntimeError("start() is the free-running mode's; lockstep starts at its first due tick")
        if self.thread is None:
            self._start(self._free_loop, handoff, float(dt_s))

    def _free_loop(self, handoff: Any, dt_s: float) -> None:
        period_s = 1.0 / float(self.rate_hz)
        lead_s = self.planning_lead_s(dt_s)
        next_s = self.wall_clock()
        try:
            while not self._stop.is_set() and not self.memory.finished:
                wait_s = next_s - self.wall_clock()
                if wait_s > 0.0 and self._stop.wait(wait_s):
                    return
                next_s += period_s
                up = handoff.up
                if up is None:
                    continue
                result = run_planning_period(self.wiring, self.tree, memory=self.memory, up=up, handoff=handoff,
                                             lead_s=lead_s, stop_on_error=self.stop_on_error)
                self.last = result
                if result.ticked:
                    self.tick_walls_s.append(result.tick_wall_s)
                    self.tick_cpus_s.append(result.tick_cpu_s)
                now_s = self.wall_clock()
                if now_s > next_s:
                    # WHY no catch-up: a late tick starts the next at once, never a burst of ticks on one up record
                    self.overruns += 1
                    next_s = now_s
        except BaseException as error:  # noqa: BLE001 - raised on thread control at its next due()
            self.crash = error

    # ---- both --------------------------------------------------------------------------------------------------------
    def _start(self, target, *arguments: Any) -> None:
        self.thread = threading.Thread(target=target, args=arguments, name=PLANNING_THREAD_NAME, daemon=True)
        self.thread.start()

    def stop(self, timeout_s: float = 10.0) -> None:
        """End the thread (after the tick it is in) and wait for it. Safe to call twice."""
        thread = self.thread
        if thread is None:
            return
        self._stop.set()
        if self.mode == LOCKSTEP:
            self._jobs.put(None)
        thread.join(timeout_s)
        if thread.is_alive():
            raise RuntimeError(f"the planning thread did not stop within {timeout_s} s")
        self.thread = None


def run_control_period(wiring: CellWiring, tree: Any, *, dt_s: float, memory: ControlMemory, handoff: Any,
                       state: Any = None, signals: Mapping[str, float] | None = None, stop_requested: bool = False,
                       stop_reason: str = "", planning: SameThreadPlanning | None = None,
                       stop_on_error: bool = False) -> PeriodResult:
    """One period of thread control (TWO_LOOPS.md 4.1), in this order:

    read -> camera service + poll -> grasp monitor -> loop keys (with `writes_refused`, the frozen prediction) ->
    publish up -> [one thread, when due: the planning period] -> take down (liveness, due rows, camera trigger) ->
    tick ControlTree -> keep answers -> `jtc.tick` -> `hw.write` (a refusal sets `writes_refused` and a fault) ->
    observe (at most 64 queued planning records).

    WHY up before the small tree's tick (Zach, 2026-12-02, ruling R18; TWO_LOOPS.md 4.1): on one thread the planning tick must see this period's
    measured state and the controller as it stands before this period's tick, which is what the unsplit tree saw.
    R20 (Zach, 2026-12-02): an exception out of ControlTree's tick is recorded (first traceback per distinct error,
    then a count), the tree is halted and reset and ticked again next period, and a `control_tree_error` fault goes up;
    with `stop_on_error=True` it ends the run instead. A refused write is never an end. An exception out of `hw.read`
    or `hw.write` passes through untouched (R15)."""
    jtc, period = wiring.jtc, memory.period
    if state is None:
        state = wiring.hw.read()
    now_s = wiring.clock.now_s()
    if wiring.camera is not None:
        wiring.camera.service(now_s)
        for frame in wiring.camera.poll() or ():
            memory.photos.append(frame)
    grasp_status = None
    if wiring.grasp_monitor is not None:
        grasp_status = wiring.grasp_monitor.update(state, memory.last_command,
                                                   NO_SIGNALS if signals is None else signals, now_s)
    if stop_requested and not memory.stop_requested:
        memory.stop_requested, memory.stop_reason = True, str(stop_reason)

    board = tree.blackboard
    before = jtc_status(jtc, dt_s=dt_s, now_s=now_s)
    executing = named_by(before, board.get("executing"))
    board["state"] = state
    board["grasp_status"] = grasp_status
    board["jtc"] = before
    board["executing"] = executing
    board["stop_requested"] = memory.stop_requested
    board["stop_reason"] = memory.stop_reason
    board["writes_refused"] = memory.writes_refused
    # WHY the trip wins (Zach, 2026-12-02, ruling R20; TWO_LOOPS.md 4.3): a trip on an aborted controller is still a trip; the attempt is scored
    # where the plant stopped taking writes
    board["fault_point"] = "tripped" if memory.writes_refused else "aborted"

    handoff.publish_up(_reported_up(memory, period, now_s, state, grasp_status, before, executing, board))

    planning_result = None
    if planning is not None and planning.due(period):
        if planning.down_delay_periods:
            down = handoff.take_down()  # N > 1: this tick's down is taken next period, the rig's order
            planning_result = planning.run(handoff.up, handoff, dt_s)
        else:
            planning_result = planning.run(handoff.up, handoff, dt_s)
            down = handoff.take_down()
    else:
        down = handoff.take_down()
    _take_down(wiring, memory, board, down, now_s)

    due_ids = _due_rows(memory, board)
    fault = ""
    if not memory.tree_finished:
        submission_before = board.get("submission")
        error_before = board.get("last_error")
        try:
            memory.root_status = tree.tick_once()
        except Exception as error:  # noqa: BLE001 - whatever a tick raised, the arm still gets its command (R2, R20)
            _keep_answers(memory, board, due_ids, period, submission_before)
            _fail_raised_rows(memory, due_ids, period)
            fault = _control_tree_error(wiring, memory, tree, error, None, now_s, stop_on_error)
        else:
            error_after = board.get("last_error")
            if error_after is not None and error_after != error_before:
                # the engine fails the raising leaf and ticks on: a row that answered keeps its answer (checker 3, D2)
                _keep_answers(memory, board, due_ids, period, submission_before)
                _fail_raised_rows(memory, due_ids, period)
                fault = _control_tree_error(wiring, memory, tree, None, str(error_after), now_s, stop_on_error)
            else:
                _keep_answers(memory, board, due_ids, period, submission_before)

    command, _ = jtc.tick(state, dt_s)
    answer = wiring.hw.write(command)
    memory.last_command = command
    refusal = answer if answer is not None and getattr(answer, "accepted", True) is False else None
    if refusal is not None and not memory.writes_refused:
        # one LoopFault per trip, from its first refused write (TWO_LOOPS.md 4.3)
        _open_fault(memory, "write_refused", str(getattr(refusal, "reason", "") or WRITE_REFUSED),
                    str(getattr(refusal, "detail", "")), now_s)
    memory.writes_refused = refusal is not None

    end_s = wiring.clock.now_s()
    if not end_s > now_s:
        end_s = now_s + dt_s
    after = jtc_status(jtc, dt_s=dt_s, now_s=end_s)
    wiring.events.observe(end_s, after, jtc.drain_events(), board.get("executing"))
    if memory.planning_events is not None:
        memory.planning_events.drain(EVENTS_PER_PERIOD)

    at_rest = after.status != "running" and after.pending is None
    if fault and not memory.ended_by:
        memory.ended_by = fault
        wiring.events.loop("stop", {"reason": fault, "error": memory.error}, end_s)
    planning_finished = planning is not None and planning.memory.finished
    if planning is not None and planning.memory.error and stop_on_error and not memory.ended_by:
        memory.ended_by, memory.error = LEAF_ERROR, planning.memory.error
    if not memory.finished and at_rest and (memory.tree_finished or planning_finished):
        memory.finished = True
        if memory.ended_by:
            wiring.events.loop("finished", {"reason": memory.ended_by, "error": memory.error}, end_s)
    memory.period = period + 1
    stop = memory.ended_by or (planning.memory.stop_reason if planning is not None else "") or memory.stop_reason
    return PeriodResult(root_status=memory.root_status, tree_ticked=not memory.tree_finished or bool(fault),
                        state=state, command=command, stop_reason=stop, finished=memory.finished,
                        error=memory.error, write_refusal=refusal, planning=planning_result,
                        writes_refused=memory.writes_refused)


def _reported_up(memory: ControlMemory, period: int, now_s: float, state: Any, grasp_status: Any, jtc: Any,
                 executing: Any, board: Any) -> ReportedUp:
    return ReportedUp(
        period=period, stamp_s=float(now_s), state=state, grasp_status=grasp_status, jtc=jtc, executing=executing,
        outcome=board.get("outcome"), attempt=board.get("attempt"), answers=memory.answers, faults=memory.faults,
        writes_refused=memory.writes_refused, stop_requested=memory.stop_requested, stop_reason=memory.stop_reason,
        photos=memory.photos, planning_stalled=memory.stalled)


def _open_fault(memory: ControlMemory, kind: str, reason: str, detail: str, now_s: float) -> None:
    memory.fault_count += 1
    memory.faults.append(LoopFault(kind=kind, reason=reason, detail=detail, stamp_s=float(now_s),
                                   id=f"control-{memory.fault_count}"))
    del memory.faults[:-MAX_FAULTS]


def _take_down(wiring: CellWiring, memory: ControlMemory, board: Any, down: Any, now_s: float) -> None:
    """Take the newest down record: liveness, the due rows and their handed-down ports, the camera trigger.

    WHY a one-shot is marked run HERE, before the tick (Zach, 2026-12-02, ruling R18; TWO_LOOPS.md 3.3, critique 9): a row that submitted and then
    raised is not run again. WHY a stalled planning loop takes nothing new (critique 2): a request planned from a
    record older than `down_max_age_s` was planned from an arm that is no longer there."""
    stalled = down is not None and now_s - float(down.stamp_s) > float(wiring.down_max_age_s)
    if stalled and not memory.stalled:
        _open_fault(memory, PLANNING_STALLED, PLANNING_STALLED,
                    f"down is {now_s - float(down.stamp_s):.3f} s old", now_s)
    memory.stalled = stalled
    for subtree in ONE_SHOTS:
        board[down_key(subtree, "due")] = False
    if down is None:
        board[down_key(EXECUTE, "stopping")] = memory.stalled
        return
    if down.cleared_faults:
        memory.faults[:] = [fault for fault in memory.faults if fault.id not in down.cleared_faults]
    request = down.execute
    if request is not None and not stalled and (memory.execute is None or request.id != memory.execute.id):
        memory.execute, memory.execute_over = request, False  # latest id wins (TWO_LOOPS.md 2.2)
        for port, value in request.inputs.items():
            if port != "stopping":  # written right below, as a bool only
                board[down_key(EXECUTE, port)] = value
    if memory.execute is not None:
        # WHY OR (Zach, 2026-12-02, ruling R18; TWO_LOOPS.md 3.3): `stopping` reaches the open attempt from the period the planning tick saw a
        # stop, while WindDown's cancel round trip runs; a stalled planning loop forces it
        board[down_key(EXECUTE, "stopping")] = (truthy(memory.execute.inputs.get("stopping"))
                                               or bool(down.stopping) or stalled)
    # WHY not while the plant refuses writes (Zach, 2026-12-02, ruling R20: "a stop request ends the run"; checker 3
    # of stage 2 r3, D1): ControlTree's trip guard keeps every row from ticking then, and a request marked run but
    # never ticked was spent unanswered; it stays in down and is taken once writes are taken again
    if not stalled and not memory.writes_refused:
        for request in down.one_shots:
            if memory.run_ids.get(request.subtree) == request.id:
                continue
            memory.run_ids[request.subtree] = request.id  # run once per id, marked before the tick
            board[down_key(request.subtree, "due")] = True
            for port, value in request.inputs.items():
                board[down_key(request.subtree, port)] = value
    trigger = down.camera_trigger
    if trigger is not None and trigger.tag != memory.trigger_tag and wiring.camera is not None:
        memory.trigger_tag = trigger.tag
        wiring.camera.trigger(trigger.stamp_s, trigger.tag)


def _due_rows(memory: ControlMemory, board: Any) -> dict:
    """subtree -> the request id its row runs for this period; clears every row's answer key."""
    due = {}
    execute_due = memory.execute is not None and not memory.execute_over
    board[down_key(EXECUTE, "due")] = execute_due
    if execute_due:
        due[EXECUTE] = memory.execute.id
    for subtree in ONE_SHOTS:
        if board.get(down_key(subtree, "due")):
            due[subtree] = memory.run_ids[subtree]
    # WHY removed, not set to "": the row's stock SetBlackboard must create the key itself. On BehaviorTree.CPP a key
    # an owner first writes as a string is untyped, and SetBlackboard then stores nothing there (robot_bt
    # cpp/CONFORMANCE.md D7; tests/test_control_period_typed_keys.py), so a one-shot's only answer was lost.
    for subtree in ADDRESSED:
        board.pop(down_key(subtree, "answer"), None)
    return due


def _keep_answers(memory: ControlMemory, board: Any, due: Mapping[str, str], period: int,
                  submission_before: Any) -> None:
    """What each due row answered, kept until that subtree's row runs again (TWO_LOOPS.md 3.3, critiques 1 and 16)."""
    submission = board.get("submission")
    fresh = None if submission is submission_before or submission is None else SubmitAnswer.of(submission)
    if fresh is not None and not fresh.accepted and fresh.reason == "in_the_past":
        memory.refused_handovers += 1
    for subtree, request_id in due.items():
        status = board.get(down_key(subtree, "answer"))
        if status not in ("SUCCESS", "FAILURE"):
            continue
        memory.answers[subtree] = Answer(subtree=subtree, id=request_id, status=status, period=period,
                                         submission=fresh)
        if subtree == EXECUTE and status == "FAILURE":
            memory.execute_over = True


def _fail_raised_rows(memory: ControlMemory, due: Mapping[str, str], period: int) -> None:
    """A tick that raised answers FAILURE every one-shot row due in it that gave no answer of its own: the row runs once per id (it is never run
    again), so without an answer its hand-down would wait for ever. ExecuteGraspMotion's open attempt is re-entered
    next period on its bundle instead (TWO_LOOPS.md 4.3).
    WHY (Zach, 2026-12-02, ruling R20: "You just deal with it, and then the behavior tree just keeps on ticking";
    checker 2 of stage 2 r3, D1): a stop in WindDown, or Recover's own move, waited on an answer that never came."""
    for subtree, request_id in due.items():
        if subtree in ONE_SHOTS and (memory.answers.get(subtree) is None or memory.answers[subtree].id != request_id):
            memory.answers[subtree] = Answer(subtree=subtree, id=request_id, status="FAILURE", period=period)


def _control_tree_error(wiring: CellWiring, memory: ControlMemory, tree: Any, error: BaseException | None,
                        text: str | None, now_s: float, stop_on_error: bool) -> str:
    """R20 on thread control: record (first traceback per distinct error, then a count), halt and reset, open a
    `control_tree_error` fault; the tree is ticked again next period. `stop_on_error`: end the tree instead (R2)."""
    message = text if error is None else f"{type(error).__name__}: {error}"
    memory.control_tree_errors += 1
    _record_error(wiring.events, "control", error, message, now_s)
    if stop_on_error:
        memory.error = memory.error or message
        memory.root_status = "FAILURE"
        memory.tree_finished = True
        _halt(memory, tree)
        return LEAF_ERROR
    _halt(memory, tree)
    tree.blackboard.pop("last_error", None)
    _open_fault(memory, CONTROL_TREE_ERROR, CONTROL_TREE_ERROR, message, now_s)
    return ""


def _record_error(events: Any, side: str, error: BaseException | None, message: str, now_s: float) -> None:
    record = getattr(events, "error", None)
    if callable(record):
        record(side, error, message, now_s)
    else:
        events.loop("error", {"side": side, "error": message}, now_s)


def run_planning_period(wiring: CellWiring, tree: Any, *, memory: PlanningMemory, up: ReportedUp | None, handoff: Any,
                        lead_s: float, stop_on_error: bool = False) -> PlanningResult:
    """One planning tick (TWO_LOOPS.md 4.2): no up -> no tick; read up ONCE -> write the keys of 2.3 (the stop latched
    from up; `recover_fault` = the oldest open fault not equal to `{cleared_fault}`) -> `handoff.begin(up)` -> tick
    (an exception: record, halt and reset, open a `planning_tree_error` fault) -> `recover_refused` latches a stop ->
    publish down (`stopping` = winding_down or recovering or a fault open) -> finished when the root answered and the
    controller rests.

    `tree` is the pick tree over `two_loops.planning_repo(...)`, built with the planning wiring (`jtc=None`,
    `camera=CameraProxy(handoff)`, `clock=UpClock(handoff)`): its clock is the up stamp, never the wall."""
    if up is None:
        return PlanningResult(root_status=memory.root_status, ticked=False, tick_wall_s=0.0, tick_cpu_s=0.0,
                              stop_reason=memory.stop_reason, finished=memory.finished, error=memory.error)
    board = tree.blackboard
    if up.stop_requested and not memory.stop_requested:
        memory.stop_requested, memory.stop_reason = True, str(up.stop_reason)
    cleared = board.get("cleared_fault")
    if cleared is not None and cleared.id not in memory.cleared:
        memory.cleared = (*memory.cleared, cleared.id)[-MAX_CLEARED:]
        memory.faults[:] = [fault for fault in memory.faults if fault.id != cleared.id]
    open_faults = [fault for fault in (*up.faults, *memory.faults) if fault.id not in memory.cleared]
    board["state"] = up.state
    board["grasp_status"] = up.grasp_status
    board["jtc"] = up.jtc
    board["executing"] = up.executing
    board["outcome"] = up.outcome
    board["attempt"] = up.attempt
    board["writes_refused"] = up.writes_refused
    board["stop_requested"] = memory.stop_requested
    board["stop_reason"] = memory.stop_reason
    board["recover_fault"] = open_faults[0] if open_faults else None
    board["planning_lead_s"] = float(lead_s)
    handoff.begin(up)

    ticked, wall_s, cpu_s, error_text = False, 0.0, 0.0, ""
    if not memory.root_finished:
        ticked = True
        memory.ticks += 1
        error_before = board.get("last_error")
        wall_start, cpu_start = time.perf_counter(), time.thread_time()
        try:
            memory.root_status = tree.tick_once()
        except Exception as error:  # noqa: BLE001 - R20: recorded, halted and reset, recovered from
            error_text = _planning_tree_error(wiring, memory, tree, error, None, up.stamp_s, stop_on_error)
        else:
            error_after = board.get("last_error")
            if error_after is not None and error_after != error_before:
                error_text = _planning_tree_error(wiring, memory, tree, None, str(error_after), up.stamp_s,
                                                  stop_on_error)
            elif memory.root_status != "RUNNING":
                memory.root_finished = True
        wall_s, cpu_s = time.perf_counter() - wall_start, time.thread_time() - cpu_start
        _count_late_answers(memory, up)

    refused = board.get("recover_refused")
    if refused and not memory.stop_requested:
        # WHY a stop and not an end here (Zach, 2026-12-02, ruling R20: a recovery the robot cannot do ends the run "with that reason"):
        # the root's own guard then winds the run down to rest
        memory.stop_requested, memory.stop_reason = True, str(refused)
    if refused and up.writes_refused and not memory.root_finished:
        # WHY the run ends here, where the plant holds the arm (the uptime brief, Zach 2026-12-03: "A fault that must not
        # be auto-recovered ... end the run with a clear reason. Never relax the plant's own guards"): the cell refused
        # to clear a stop its plant still latches (a real board fault, a bus gone, a board that will not cool, an arm a
        # rotor turn off READY), so no write is taken and WindDown's move to ready would wait for one forever. Nothing
        # moves until a human has looked. WindDown never runs, so the stop is recorded here, with the cell's reason
        _halt(memory, tree)
        memory.root_status, memory.root_finished = "FAILURE", True
        wiring.events.loop("stop", {"reason": str(refused)}, up.stamp_s)
    stopping =truthy(board.get("winding_down")) or truthy(board.get("recovering")) or bool(
        [fault for fault in (*up.faults, *memory.faults) if fault.id not in memory.cleared])
    down = handoff.publish_down(stopping=stopping, cleared_faults=memory.cleared)
    at_rest = up.jtc.status != "running" and up.jtc.pending is None
    if not memory.finished and memory.root_finished and at_rest:
        memory.finished = True
    return PlanningResult(root_status=memory.root_status, ticked=ticked, tick_wall_s=wall_s, tick_cpu_s=cpu_s,
                          stop_reason=memory.stop_reason, finished=memory.finished, error=error_text, down=down)


def _planning_tree_error(wiring: CellWiring, memory: PlanningMemory, tree: Any, error: BaseException | None,
                         text: str | None, now_s: float, stop_on_error: bool) -> str:
    message = text if error is None else f"{type(error).__name__}: {error}"
    memory.errors += 1
    _record_error(wiring.events, "planning", error, message, now_s)
    _halt(memory, tree)
    tree.blackboard.pop("last_error", None)
    if stop_on_error:
        memory.error = memory.error or message
        memory.root_status = "FAILURE"
        memory.root_finished = True
        memory.stop_requested, memory.stop_reason = True, memory.stop_reason or LEAF_ERROR
        return message
    # WHY a fault and not a stop (Zach, 2026-12-02, ruling R20; TWO_LOOPS.md 4.3, critique 20): `down.stopping` is true and the next tick's loop
    # body goes through Recover
    memory.fault_count += 1
    memory.faults.append(LoopFault(kind=PLANNING_TREE_ERROR, reason=PLANNING_TREE_ERROR, detail=message,
                                   stamp_s=float(now_s), id=f"planning-{memory.fault_count}"))
    del memory.faults[:-MAX_FAULTS]
    return message


def _count_late_answers(memory: PlanningMemory, up: ReportedUp) -> None:
    """A control answer this planning tick is the first to see: the planning step that follows it happens one period
    after the control tree gave it (TWO_LOOPS.md 7.1 E1, counted as `late_answers`)."""
    for subtree, answer in up.answers.items():
        seen = (answer.id, answer.status)
        if memory.seen_answers.get(subtree) != seen:
            memory.seen_answers[subtree] = seen
            memory.late_answers += 1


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
    "CONTROL_TREE_ERROR",
    "EVENTS_PER_PERIOD",
    "PLANNING_STALLED",
    "PLANNING_TREE_ERROR",
    "ControlMemory",
    "PlanningMemory",
    "PlanningResult",
    "SameThreadPlanning",
    "ThreadPlanning",
    "LOCKSTEP",
    "FREE_RUNNING",
    "PLANNING_THREAD_NAME",
    "run_control_period",
    "run_planning_period",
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
