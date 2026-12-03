"""The hand-off between the two loops: two latest-value records, `down` and `up`, each replaced whole, each with one
writing thread; and what the planning side of it needs (the hand-down leaves' shared code, a camera and a clock).

WHY (Zach, 2026-12-02, ruling R18: "the planning thing should actually be in like ... the planning loop ... higher up
on the stack, and it may not be running at 100 hertz. The idea was we do have like this very small behavior tree that
we are running within the control loop"; contract TWO_LOOPS.md 3.2): the control loop (thread `control`) ticks five
small subtrees with the controller; the planning loop (thread `planning`) ticks the pick tree, in which each of those
five call sites has a hand-down leaf for a body. Between them:

    planning:  begin(up) -> the tree stages requests -> publish_down(...)        (one up record read per tick)
    control:   publish_up(...) -> take_down() -> tick the five, answer by id      (one down record taken per period)

Each record is ONE immutable value assigned to ONE attribute, so a reader on the other thread reads it whole, never
torn: no queue, no lock held across a tick (rig RUNBOOK 4.5). The sim and the rig use this same object; only who calls
which side, and when, differs (TWO_LOOPS.md 6).

The words: a *request* is what one hand-down leaf stages in one planning tick; a *one-shot* is an addressed subtree
that commands once per request (all but ExecuteGraspMotion).
"""

from __future__ import annotations

from collections import deque
from typing import Any

from .bt_types import Answer, HandedDown, PhotoRequest, ReportedUp, Request

#: The subtrees the control loop ticks (TWO_LOOPS.md 1.1): ExecuteGraspMotion, then the four controller commands other
#: trees made, extracted verbatim. A down record lists the one-shots in this order.
ADDRESSED = ("ExecuteGraspMotion", "SubmitMotion", "TurnBack", "CancelQueuedPick", "SettleHand")
ONE_SHOTS = ADDRESSED[1:]
#: Ports of the five that the control loop publishes itself: they keep their names on both blackboards. Every other
#: port of one of the five is handed down, under `down_key(subtree, port)` on the control blackboard.
CONTROL_PORTS = ("jtc", "state", "grasp_status", "executing", "outcome", "attempt", "submission")
#: The number of frame tags a CameraProxy remembers having returned (up carries at most 8 frames).
SEEN_TAGS = 64


def down_key(subtree: str, port: str) -> str:
    """The control blackboard key of a handed-down port: `ExecuteGraspMotion_plan`. The ONE name rule: the control
    period writes these keys, ControlTree (tasks/two_loops/ControlTree.xml) remaps its call sites to them, and `two_loops.check` ties the two."""
    return f"{subtree}_{port}"


class Handoff:
    """The two records. Planning side: `begin`, `fresh_id`, `stage`, `stage_trigger`, `answer`, `publish_down`.
    Control side: `publish_up`, `take_down`. `down` is written by thread planning only, `up` by thread control only."""

    def __init__(self) -> None:
        self.down: HandedDown | None = None
        self.up: ReportedUp | None = None
        # The planning side's own state between `begin` and `publish_down` (thread planning only).
        self._snapshot: ReportedUp | None = None
        self._tick = 0
        self._ids = 0
        self._execute: Request | None = None
        self._one_shots: dict[str, Request] = {}
        self._trigger: PhotoRequest | None = None

    # ---- planning side ------------------------------------------------------------------------------------------------
    def begin(self, up: ReportedUp | None) -> None:
        """Start a planning tick on ONE up record: every key and answer of the tick comes from it."""
        self._snapshot = up
        self._tick += 1
        self._ids = 0
        self._execute, self._one_shots, self._trigger = None, {}, None

    @property
    def snapshot(self) -> ReportedUp | None:
        """The up record this planning tick read."""
        return self._snapshot

    @property
    def tick(self) -> int:
        """Planning ticks begun so far."""
        return self._tick

    def fresh_id(self, subtree: str) -> str:
        """A one-shot request id never used before: `<subtree>-<planning tick>-<n>`."""
        self._ids += 1
        return f"{subtree}-{self._tick}-{self._ids}"

    def stage(self, request: Request) -> None:
        """Hand `request` down with this tick's record. The newest ExecuteGraspMotion request wins (as the unsplit
        tree reacts to the newest `{plan}`); one request per one-shot subtree."""
        if request.subtree not in ADDRESSED:
            raise ValueError(f"{request.subtree!r} is not one of the subtrees the control loop ticks: {ADDRESSED}")
        if request.subtree == ADDRESSED[0]:
            self._execute = request
        else:
            self._one_shots[request.subtree] = request

    def stage_trigger(self, photo: PhotoRequest) -> None:
        """A photo the planning tree asked for: the control loop arms the camera with it."""
        self._trigger = photo

    def answer(self, subtree: str, request_id: str) -> Answer | None:
        """The answer the snapshot carries for this subtree's request `request_id`, or None (not answered yet)."""
        snapshot = self._snapshot
        found = None if snapshot is None else snapshot.answers.get(subtree)
        return found if found is not None and found.id == request_id else None

    def publish_down(self, *, stopping: bool, cleared_faults: tuple[str, ...] = ()) -> HandedDown:
        """This tick's down record, replacing the last one whole."""
        down = HandedDown(
            stamp_s=0.0 if self._snapshot is None else float(self._snapshot.stamp_s), tick=self._tick,
            execute=self._execute,
            one_shots=tuple(self._one_shots[name] for name in ONE_SHOTS if name in self._one_shots),
            stopping=bool(stopping), camera_trigger=self._trigger, cleared_faults=tuple(cleared_faults))
        self.down = down
        return down

    # ---- control side -------------------------------------------------------------------------------------------------
    def publish_up(self, up: ReportedUp) -> None:
        self.up = up

    def take_down(self) -> HandedDown | None:
        return self.down


class CameraProxy:
    """The planning wiring's `camera` (TWO_LOOPS.md 3.4, critique 5: the camera is the control thread's alone).

    `trigger` stages the photo on this tick's down record; `poll` returns the frames of the up snapshot it has not
    returned before. TriggerCamera and AwaitPhoto use it as they use a camera, unchanged."""

    def __init__(self, handoff: Handoff) -> None:
        self.handoff = handoff
        self._returned: deque[str] = deque(maxlen=SEEN_TAGS)

    def trigger(self, stamp_s: float, tag: str) -> None:
        self.handoff.stage_trigger(PhotoRequest(tag=tag, stamp_s=float(stamp_s)))

    def poll(self) -> list[Any]:
        snapshot = self.handoff.snapshot
        frames = []
        for frame in () if snapshot is None else snapshot.photos:
            tag = str(getattr(frame, "tag", ""))
            if tag not in self._returned:
                self._returned.append(tag)
                frames.append(frame)
        return frames

    def service(self, now_s: float) -> None:
        """The loop's part of a camera: the control period services the real one."""


class UpClock:
    """The planning wiring's `clock`: the stamp of the up record the tick read, never the wall (TWO_LOOPS.md 4.2)."""

    def __init__(self, handoff: Handoff) -> None:
        self.handoff = handoff

    def now_s(self) -> float:
        record = self.handoff.snapshot or self.handoff.up
        return 0.0 if record is None else float(record.stamp_s)


# ------------------------------------------------------------------------------------------------ the hand-down leaves


MEMORY_KEY = "request"  # the node-memory key of a one-shot's request (the engine empties it on a halt or a reset)


def hands_down(ports: dict) -> tuple[str, ...]:
    """The ports of a hand-down leaf that go down with its request (declared `"hands_down": True`)."""
    return tuple(name for name, port in ports.items() if port.get("hands_down"))


def names(executing, segment_name: str) -> bool:
    """`{executing}` names `segment_name` as its active or its pending segment."""
    return executing is not None and any(segment is not None and segment.name == segment_name
                                         for segment in (executing.active, executing.pending))


def hand_down_tick(params: dict, subtree: str, ports: dict, handoff: Handoff):
    """One planning tick of the body of an addressed call site (TWO_LOOPS.md 2.1).

    ExecuteGraspMotion: its request is the bundle id with the handed-down ports, staged on EVERY tick (the control loop
    ignores an id it holds, and owns the open attempt); RUNNING until the up record carries an answer for that id,
    then that answer, every tick. No plan: FAILURE at once, as the unsplit table fails with nothing to hand over.
    A one-shot: on its first tick a request with a fresh id kept in node memory, staged again every tick until the
    up record answers it (the control loop runs an id once), then that answer, once.

    WHY RUNNING until answered (TWO_LOOPS.md P2): the unsplit parent `ReactiveSequence(ExecuteGraspMotion,
    StillMoving)` is RUNNING on the hand-over tick because the submit updated `{executing}` in that tick; answering
    RUNNING keeps StillMoving from being asked before the up record's `{executing}` shows the new segment.

    ExecuteGraspMotion also writes `{handed_down}` every tick: the primary's name while it is staged and neither
    answered nor named by the up record's `{executing}`, else empty (ruling R24, dispatcher 2026-12-03: the
    look-ahead's ViewClearsAt treats it as a pending segment, as the unsplit tree's submit made it in the same tick)."""
    inputs = {name: params.get(name) for name in hands_down(ports)}
    if subtree == ADDRESSED[0]:
        plan = params.get("plan")
        if plan is None:
            return "FAILURE", {"handed_down": ""}
        request = Request(subtree, str(plan.id), inputs)
        handoff.stage(request)
        answered = handoff.answer(subtree, request.id)
        waiting = answered is None and not names(params.get("executing"), plan.primary.name)
        status = "RUNNING" if answered is None else "SUCCESS" if answered.status == "SUCCESS" else "FAILURE"
        return status, {"handed_down": plan.primary.name if waiting else ""}
    else:
        memory = params["memory"]
        request = memory.get(MEMORY_KEY)
        if request is None:
            request = memory[MEMORY_KEY] = Request(subtree, handoff.fresh_id(subtree), inputs)
    handoff.stage(request)
    answered = handoff.answer(subtree, request.id)
    if answered is None:
        return "RUNNING"
    return "SUCCESS" if answered.status == "SUCCESS" else "FAILURE"


def hand_down_halt(params: dict) -> None:
    """onHalted: forget the id. A request already in a published down record still runs on the control side; its
    late answer is never mirrored. Halting ExecuteGraspMotion's call site changes nothing there (TWO_LOOPS.md 3.3)."""
    params["memory"].pop(MEMORY_KEY, None)


__all__ = ["ADDRESSED", "CONTROL_PORTS", "CameraProxy", "Handoff", "ONE_SHOTS", "UpClock", "down_key",
           "hand_down_halt", "hand_down_tick", "hands_down", "names"]
