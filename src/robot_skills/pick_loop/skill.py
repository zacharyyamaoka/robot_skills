"""PickLoopSkill: the whole pick loop as ONE stateful behaviour-tree action (start / poll / cancel).

    skill = PickLoopSkill(controller, planner, detector, camera, config, control_loop)
    skill.tick()   # 1st tick: on_start()   attaches a fresh PickLoop to the control loop -> RUNNING
    skill.tick()   # later:    on_running() polls it: RUNNING, SUCCESS (max_picks / tray empty) or FAILURE (aborted)
    skill.halt()   # the tree stopped it: on_halted() asks the control loop to cancel it; the arm still ends at ready

WHY (Zach, Dec 1 2026): "the pick loop should 100% be happening within our behavior tree ... the behavior tree is still
ticking on the outside, the pick loop is just running as a ticking ongoing process, and the behavior tree can cancel that
pick loop." So the tree sees one node, and the loop keeps its own fast clock.

WHY poll, not "N fast ticks per BT tick": PickLoop.tick must run every control period right after controller.tick, on the
thread that owns the controller (2 ms in pick_loop_agent), while a tree ticks every 10 ms at best (robot_bt's ROBOT_TICK_S,
BT.CPP's tickWhileRunning) and may stall in another branch. Stepping the arm from the tree would tie the arm's clock to the
tree's. So, as with CaptureBackground (the builder integrates the stream at frame rate; the skill only starts, polls and
cancels), a ControlLoop owns the fast clock: the skill attaches the loop's tick to it, reads `finished` / `outcome` on each
tree tick, and its cancel is posted to run between two control periods (`call_soon`), never from the tree's thread.

A halt returns at once (BT.CPP onHalted, a ROS action's cancel): the loop winds down on its own clock - a held object is
still placed, the arm ends at rest at ready - and detaches itself when finished. A new start while an older loop is still
winding down waits for it, so two loops never drive one controller.

Nothing here imports robot_controllers or a cell: every part is injected, as PickLoop's are.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from robot_msgs.sensor import JointState

from ..skills.stateful import FAILURE, RUNNING, SUCCESS, StatefulSkill
from .loop import LoopEvent, PickLoop, PickLoopConfig

FastTick = Callable[[float, JointState, Mapping[str, float]], bool]
"""(now_s, measured state, signals) -> stay attached? Called every control period, right after controller.tick."""


class ControlLoop(Protocol):
    """The fast loop that owns the controller (a deployment's control thread, pick_loop_agent's sim cell)."""

    def attach(self, on_tick: FastTick) -> None:
        """Call `on_tick` every control period after controller.tick, until it returns False."""

    def call_soon(self, action: Callable[[float], None]) -> None:
        """Run `action(now_s)` on the control thread before the next controller.tick (thread-safe)."""


_ANSWER = {"succeeded": SUCCESS, "aborted": FAILURE, "cancelled": FAILURE}


@dataclass(frozen=True)
class PickLoopSkill(StatefulSkill):
    controller: Any = field(compare=False, repr=False)  # a BranchingController (C1); never imported here
    planner: Any = field(compare=False, repr=False)
    detector: Any = field(compare=False, repr=False)
    camera: Any = field(compare=False, repr=False)
    config: PickLoopConfig = field(compare=False)
    control_loop: ControlLoop = field(compare=False, repr=False)
    sink: Callable[[LoopEvent], None] | None = field(default=None, compare=False, repr=False)
    # PickLoop(planning_executor=...): every plan off the control thread (None: inline, as before). WHY here too (Dec 1 2026, the
    # pilot five-bar's V1): the rig's plans take 0.3-2 s, so the loop the tree starts must plan on a worker, never in the fast tick.
    planning_executor: Any = field(default=None, compare=False, repr=False)

    @property
    def loop(self) -> PickLoop | None:
        """The loop of the current (or last) run: its picks, stats and events."""
        return self.__dict__.get("_loop")

    def on_start(self) -> str:
        previous = self.loop
        loop = PickLoop(self.controller, self.planner, self.detector, self.camera, self.config, sink=self.sink,
                        planning_executor=self.planning_executor)
        object.__setattr__(self, "_loop", loop)
        started = [False]

        def fast_tick(now_s: float, state: JointState, signals: Mapping[str, float]) -> bool:
            if previous is not None and not previous.finished:
                return True  # the last run is still winding down on this controller: start after it
            if not started[0]:
                if loop.finished:
                    return False  # cancelled before it ever started
                started[0] = True
                loop.start(now_s, state)
                return True
            loop.tick(now_s, state, signals)
            return not loop.finished

        self.control_loop.attach(fast_tick)
        self._set(RUNNING, "started")
        return RUNNING

    def on_running(self) -> str:
        loop = self.loop
        if loop is None or not loop.finished:
            return RUNNING
        self._set(self.status, f"{loop.outcome}: {loop.stop_reason or 'controller aborted'}; "
                               f"{loop.stats.get('successes', 0)} picked")
        return _ANSWER[loop.outcome]

    def on_halted(self) -> None:
        loop = self.loop
        if loop is not None:
            self.control_loop.call_soon(loop.cancel)
        self._set(self.status, "cancelled: halted by the tree")


__all__ = ["ControlLoop", "FastTick", "PickLoopSkill"]
