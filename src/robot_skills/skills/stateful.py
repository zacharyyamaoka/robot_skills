"""A STATEFUL skill: a self-contained action node that starts work, reports on it each tick and cancels it when halted.

    capture = CaptureBackground(requests)   # owns its request client; the tree never touches the builder
    capture.tick()   # 1st tick: on_start()   -> RUNNING | SUCCESS | FAILURE
    capture.tick()   # later:    on_running() -> RUNNING | SUCCESS | FAILURE
    capture.halt()   # the tree stopped it while RUNNING: on_halted() (cancel the request); back to IDLE

WHY (Zach, 2026-12-01): "I like it more if the skills are self contained ... the behaviour tree deals with the composition and
ordering". A skill whose work outlives one call (a capture that integrates a camera stream over seconds) owns its request: it
sends start, polls status on every tick and sends cancel when halted, exactly the goal / feedback / cancel shape of a ROS action.
The tree only composes skills; it never fires a request and later reads the outcome off the blackboard.

Prior art, followed rather than reinvented: BehaviorTree.CPP's StatefulActionNode (onStart / onRunning / onHalted, the same three
status strings robot_bt's engine uses) and its halt rule (onHalted is called only for a node that is RUNNING). robot_bt has no
stateful action base of its own (its leaves are synchronous ticks plus an optional module-level ``halt``), so the base lives here,
beside the pure ``Skill``: a pure skill returns a plan, a stateful skill returns a status.

Stdlib only, like skill.py: naming a stateful skill pulls in no control stack.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

IDLE, RUNNING, SUCCESS, FAILURE = "IDLE", "RUNNING", "SUCCESS", "FAILURE"
_ANSWERS = (RUNNING, SUCCESS, FAILURE)


class StatefulSkill(ABC):
    """Subclass it and write the three hooks. Implementations may be frozen dataclasses (their settings are fields, as with
    ``Skill``); the node's own status is runtime state kept outside the fields, so it never enters eq, repr or a logged config."""

    @abstractmethod
    def on_start(self) -> str:
        """Begin the work (send the request). RUNNING, or SUCCESS / FAILURE if it is already decided."""

    @abstractmethod
    def on_running(self) -> str:
        """Called on every tick while RUNNING: poll the work. RUNNING, SUCCESS or FAILURE."""

    @abstractmethod
    def on_halted(self) -> None:
        """The tree stopped this node while it was RUNNING: cancel the work. Not called for a node that already finished."""

    @property
    def status(self) -> str:
        return self.__dict__.get("_node_status", IDLE)

    @property
    def why(self) -> str:
        """The last reason the work reported (for the trace / blackboard)."""
        return self.__dict__.get("_node_why", "")

    def _set(self, status: str, why: str | None = None) -> None:
        # WHY object.__setattr__: runtime state on a possibly frozen dataclass, without making the settings mutable
        object.__setattr__(self, "_node_status", status)
        if why is not None:
            object.__setattr__(self, "_node_why", why)

    def tick(self) -> str:
        """One tick: on_start() unless RUNNING (a finished node starts afresh, as in BT.CPP), else on_running()."""
        result = self.on_running() if self.status == RUNNING else self.on_start()
        if result not in _ANSWERS:
            raise ValueError(f"{type(self).__name__} answered {result!r}; a tick answers RUNNING, SUCCESS or FAILURE")
        self._set(result)
        return result

    def halt(self) -> None:
        """Stop the node: on_halted() only if it is RUNNING, then IDLE."""
        if self.status == RUNNING:
            self.on_halted()
        self._set(IDLE)


__all__ = ["FAILURE", "IDLE", "RUNNING", "SUCCESS", "StatefulSkill"]
