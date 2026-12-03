"""PickLedger: the records of a pick-tree run, in the hand-rolled loop's own shapes.

The pick trees do not keep the run's records; they hand what happened to this (the `events` part of the wiring
table). It turns that into what `PickLoop` used to expose, so everything that read the hand-rolled loop reads a tree
run unchanged (Zach, 2026-12-02: the frozen rulers keep reading the same observables): `picks` (one row per
attempt), `stats`, `finished`, `outcome`, `stop_reason`, and the `LoopEvent` lanes through `sink`.

Who calls what:

| Caller | Method | What the ledger makes of it |
|---|---|---|
| a traced part of the wiring table | `emit(event)` | passed to the sink; `camera/trigger` counts a snapshot, `detector/busy` / `idle` is remembered |
| the traced controller, after every `submit` | `submitted(name, at_s, answer)` | `loop/load` or `loop/splice` (and the two counts) for a plan's own segment; nothing counted for a reaction's; `planner/splice_refused` for a refusal |
| the RecordDecision leaf | `decision(plan, point, status, reaction, answer, outcome, now)` | the gripper lane, the regrasp / to-ready events, and the close of the open picks row |
| the RecordLoop leaf (and the owner loop, for a fault) | `loop(state, fields, now)` | `stop` latches the stop reason, `finished` the outcome |
| the owner loop, once per control period after the controller's tick | `observe(now, jtc, events, executing)` | opens a picks row when the controller activates a pick segment; the arm lane; idle, overlap and regrasp times; an abort |

Three properties the trees rely on:
- it only observes. Nothing a tree decides on is read from it: those counts are on ports (`PickHistory`, `PickOutcome`).
  A run can check the two against each other (`stats` attempts / successes / failures against the history);
- it never raises. A write that fails, a raising sink included, is counted in `write_errors` and dropped;
- a decision is recorded once per (bundle, point), however often it is reported.

Row and count rules are the hand-rolled loop's: `_enter` (loop.py:1386), `_close_attempt` (:1410), `_update_stats`
(:1455), `_track_arm_stage` (:1434), and the events of `_on_branch_taken` (:576) and `_score_release` (:597).
"""

from __future__ import annotations

import functools
import re
import traceback
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from .bt_functions import FAILED_STAGE, is_held, is_reaction_segment, stage_at, stop_reason_of
from .bt_types import Executing, JtcStatus, MotionSegment, PickOutcome, PlanBundle, Reaction
from .loop import DROP_AT_LIFT, LoopEvent

# How a finished run ended, by stop reason (loop.py `_OUTCOME`, plus the trees' two new endings). Any other reason is a
# stop somebody asked for: "cancelled".
OUTCOME_OF = {
    "cancelled": "cancelled",
    "max_picks": "succeeded",
    "tray_empty": "succeeded",
    "aborted": "aborted",
    "object_in_hand": "failed",
    "leaf_error": "failed",
}
COUNTS = ("attempts", "successes", "failures", "empty_carries", "regrasps", "snapshots", "loads", "splices",
          "towards", "resplices", "moving_picks", "cancelled")


def _never_raises(method: Callable) -> Callable:
    """A ledger write that fails is counted and dropped: a record must never stop a pick."""

    @functools.wraps(method)
    def call(self, *args, **kwargs):
        try:
            method(self, *args, **kwargs)
        except Exception as error:  # noqa: BLE001 - whatever went wrong, the caller is a control loop
            self._drop(method.__name__, error)

    return call


class PickLedger:
    def __init__(self, sink: Callable[[LoopEvent], None] | None = None, *, start_s: float = 0.0, max_picks: int = 0,
                 empty_looks_to_stop: int = 0, abort_ends_run: bool = True) -> None:
        """`sink` gets every `LoopEvent`. `max_picks` / `empty_looks_to_stop` are the cell's two natural ends (0 = no
        limit), used only to name the stop reason when a stop is reported without one.

        `abort_ends_run`: True for the single-tree run (DESIGN 4.2: an abort fails the root). A two-loop cell sets it
        False: WHY (Zach, 2026-12-02, ruling R20: "whenever there is a failure or something, that's fine. You just deal
        with it, and then the behavior tree just keeps on ticking") an abort there closes the open attempt
        (`decision(..., "aborted", ...)`) and Recover picks on; only the run's own "finished" ends it."""
        self.abort_ends_run = abort_ends_run
        self.errors: dict[str, int] = {}  # "<side> <type> <file>:<line>" -> how often; the first one's traceback is an event
        self._sink = sink
        self.max_picks = max_picks
        self.empty_looks_to_stop = empty_looks_to_stop
        self.picks: list[dict] = []
        self.stats: dict = {}
        self.write_errors = 0
        self.last_error = ""
        self._counts = dict.fromkeys(COUNTS, 0)
        self._refused: dict[str, int] = {}  # refused submits by reason
        self._row: dict | None = None  # the open picks row
        self._recorded: set[tuple[str, str]] = set()  # (bundle id, point) of every decision taken in
        self._submitted: dict[str, tuple[float | None, float]] = {}  # accepted, not yet active: name -> (at_s, when)
        self._segments: dict[str, MotionSegment] = {}  # the controller's segments as last seen on the executing port
        self._active: MotionSegment | None = None
        self._arm_stage: str | None = None
        self._detector_busy = False
        self._regrasp_started_s: float | None = None
        self._regrasp_times: list[float] = []
        self._bottlenecks: list[str] = []
        self._arm_idle_s = 0.0
        self._busy_in_motion_s = 0.0
        self._start_s = float(start_s)
        self._now_s = float(start_s)  # the loop time of the last observe: a submit reported without a time is stamped with it
        self._stop_reason: str | None = None
        self._outcome: str | None = None
        self._update_stats(self._now_s)

    # ------------------------------------------------------------------------------------------------ read

    @property
    def stopping(self) -> bool:
        return self._stop_reason is not None

    @property
    def stop_reason(self) -> str | None:
        return self._stop_reason

    @property
    def finished(self) -> bool:
        """Nothing more will move: a stop wound down to rest, or the controller aborted."""
        return self._outcome is not None

    @property
    def outcome(self) -> str | None:
        """None while running or winding down; then succeeded | cancelled | aborted | failed."""
        return self._outcome

    # ------------------------------------------------------------------------------------------------ write

    @_never_raises
    def emit(self, event: LoopEvent) -> None:
        """An event a traced part made (camera, detector, planner lanes): to the sink as it is."""
        if event.lane == "camera" and event.state == "trigger":
            self._counts["snapshots"] += 1
            self._update_stats(max(self._now_s, float(event.t_s)))
        elif event.lane == "detector" and event.state in ("busy", "idle"):
            self._detector_busy = event.state == "busy"
        self._send(event)

    @_never_raises
    def submitted(self, name: str, at_s: float | None, submission: Any, now_s: float | None = None) -> None:
        """The controller's answer to a submit of the segment `name` for `at_s` (None = from rest, the next tick).

        A plan's own segment counts as a load (from rest) or a splice (timed), as the hand-rolled loop counted them;
        a reaction's segment (a place, a re-attempt, a ready at a decision point) counts as neither, as its
        pre-armed branches did not."""
        now_s = self._now_s if now_s is None else float(now_s)
        if not getattr(submission, "accepted", False):
            reason = str(getattr(submission, "reason", "") or "refused")
            self._refused[reason] = self._refused.get(reason, 0) + 1
            self._event(now_s, "planner", "splice_refused", {"reason": reason, "segment": name,
                                                             "detail": str(getattr(submission, "detail", ""))})
            self._update_stats(now_s)
            return
        replaced = getattr(submission, "replaced", "")
        if replaced:
            self._submitted.pop(replaced, None)
        self._submitted[name] = (at_s, now_s)
        if is_reaction_segment(name):
            return
        if at_s is None:
            self._counts["loads"] += 1
            self._event(now_s, "loop", "load", {"segment": name})
        else:
            self._counts["splices"] += 1
            self._event(now_s, "loop", "splice", {"segment": name, "at_s": at_s})
        self._update_stats(now_s)

    @_never_raises
    def decision(self, plan: PlanBundle, point: str, status: Any, reaction: Reaction | None, submission: Any,
                 outcome: PickOutcome | None, now_s: float) -> None:
        """One decision point of a pick: the grasp verdict there (`status`), and the reaction the controller accepted
        (`reaction` with an accepted `submission`; anything else is no reaction).

        `plan` is the bundle on the leaf's port. After a miss that switched to a re-attempt that is already the
        re-attempt's bundle; the row the decision closes is the one that is open, whatever `plan` says."""
        took = reaction if reaction is not None and getattr(submission, "accepted", False) else None
        switched = took is not None and took.bundle is not None and took.bundle.id == plan.id
        key = (plan.id.rpartition("@")[0] if switched else plan.id, point)
        if key in self._recorded:
            return
        self._recorded.add(key)
        held = is_held(status)
        drops = plan.place == DROP_AT_LIFT
        if point in ("bottom", "top") and held:
            armed = next((reaction for reaction in plan.reactions if reaction.point == point and reaction.kind in ("reattempt", "ready")), None)
            if armed is not None:
                # WHY only when a contingency was armed here: the hand-rolled loop emitted "held" on a declined
                # branch (loop.py:556), and the rig's held-check count reads every such event at a top.
                branch = "regrasp" if armed.kind == "reattempt" else "ready"
                self._event(now_s, "gripper", "held", {"decision": f"{branch}@{point}"})
            if point == "top" and drops:
                # The held check at the top of the lift is the pick (drop-at-lift); the open that follows drops it.
                self._close_row(now_s, "success", None, drops, held_at_lift_top=True)
            elif point == "top" and took is None:
                # Held, and the controller took no place: the object stays in the jaw at the top. Neither a success
                # nor a grasp failure.
                self._event(now_s, "loop", "stranded", {"object_id": self._row["object_id"] if self._row else ""})
                if self._row is not None:
                    self._row["stranded"] = True
                # WHY open on two loops (Zach, 2026-12-02, ruling R20: "You just deal with it, and then the behavior
                # tree just keeps on ticking"): Recover places the object and `settled` closes the row a failure at
                # stage "fault"; on one tree the run ends `object_in_hand` and the row closes as it always did
                if self.abort_ends_run:
                    self._close_row(now_s, "cancelled", None, drops)
        elif point in ("bottom", "top"):
            self._event(now_s, "gripper", "empty", {"decision": point})
            self._close_row(now_s, "fail", FAILED_STAGE[point], drops,
                            held_at_lift_top=False if drops and point == "top" else None)
            if took is not None and took.kind == "reattempt":
                self._counts["regrasps"] += 1
                self._regrasp_started_s = now_s
                self._event(now_s, "loop", "regrasp", {"branch": f"regrasp@{point}", "object_id": took.segment.object_id})
            elif took is not None and took.kind == "ready":
                self._event(now_s, "loop", "to_ready", {"branch": f"ready@{point}"})
        elif point == "release":
            self._event(now_s, "gripper", "open", {"held_at_release": held})
            if drops:
                # Scored at the top decision; a row still open means there was none: the open at the top is the check.
                if self._row is not None:
                    self._close_row(now_s, "success" if held else "fail", None if held else "lift", drops,
                                    held_at_lift_top=held)
            elif held:
                self._close_row(now_s, "success", None, drops)
            else:
                self._counts["empty_carries"] += 1
                self._close_row(now_s, "fail", "carry", drops)
        elif point in ("cancel", "lost"):
            if self._row is not None and self._row["segment"] == plan.primary.name:
                self._close_row(now_s, "cancelled", None, drops)
        elif point in ("aborted", "tripped"):
            # R20 (TWO_LOOPS.md 4.3): the control loop closed the open attempt. Held after the bottom verdict: the
            # object is stranded in the jaw and the row stays open until Recover settles it; else a failure there.
            if self._row is not None and held and (plan.id, "bottom") in self._recorded:
                self._row["stranded"] = True
                self._event(now_s, "loop", "stranded", {"object_id": self._row["object_id"], "point": point})
            else:
                self._close_row(now_s, "fail", point, drops)
        elif point == "settled":
            # Recover placed what the stranded pick held: a failure at stage "fault" (score_attempt "settled")
            if self._row is not None:
                self._close_row(now_s, "fail", "fault", drops)
        self._update_stats(now_s)

    @_never_raises
    def loop(self, state: str, fields: Mapping[str, Any], now_s: float) -> None:
        """The loop's own state: "stop" latches why it is stopping, "finished" how it ended. `fields`: `reason` (what
        the loop was told; empty for a natural end), `picks_done`, `empty_looks`, `outcome` (the pick latch)."""
        fields = dict(fields or {})
        if state not in ("stop", "finished"):
            self._event(now_s, "loop", state, fields)
            return
        if self._stop_reason is None:
            self._stop_reason = stop_reason_of(
                fields.get("reason"), fields.get("picks_done"), fields.get("empty_looks"), fields.get("outcome"),
                max_picks=self.max_picks, empty_looks_to_stop=self.empty_looks_to_stop)
            self._event(now_s, "loop", "stop", {"reason": self._stop_reason,
                                                "segment": self._active.name if self._active else ""})
        if state == "finished" and self._outcome is None:
            self._outcome = OUTCOME_OF.get(self._stop_reason, "cancelled")
            self._event(now_s, "loop", "finished", {"outcome": self._outcome, "reason": self._stop_reason})
        self._update_stats(now_s)

    @_never_raises
    def observe(self, now_s: float, jtc: JtcStatus, events: Sequence[Any], executing: Executing | None) -> None:
        """Once per control period, after the controller's tick: its status then, the events it emitted in that tick
        (`drain_events()`), and the executing port. Commands nothing."""
        dt = max(now_s - self._now_s, 0.0)
        self._now_s = float(now_s)
        if jtc.status != "running":
            self._arm_idle_s += dt
        elif self._detector_busy:
            self._busy_in_motion_s += dt
        seen = {segment.name: segment for segment in ((executing.active, executing.pending) if executing else ())
                if segment is not None}
        for event in events or ():
            if event.kind == "activated":
                self._activated(event.name, seen.get(event.name) or self._segments.get(event.name), now_s)
            elif event.kind == "replaced":
                self._submitted.pop(event.name, None)
        if self._active is not None:
            seen.setdefault(self._active.name, self._active)
        self._segments = seen
        if jtc.status == "aborted" and self._outcome is None and self.abort_ends_run:
            self._stop_reason = self._stop_reason or "aborted"
            self._outcome = "aborted"
            self._event(now_s, "loop", "finished", {"outcome": self._outcome, "reason": self._stop_reason})
        self._track_arm_stage(now_s, jtc)
        self._update_stats(now_s)

    @_never_raises
    def error(self, side: str, error: BaseException | None, message: str, now_s: float) -> None:
        """An exception out of a tree tick on thread `side` (control | planning), caught by its period (R20). The
        first of each distinct error (type, file, line) goes out with its traceback; after that it is only counted.
        WHY (Zach, 2026-12-02, ruling R20; TWO_LOOPS.md 4.3, critique 10): a tree that raises every period would otherwise write a traceback every
        period."""
        key = _error_key(side, error, message)
        if key not in self.errors and len(self.errors) >= MAX_ERROR_KEYS:
            key = f"{side} {OTHER_ERRORS}"  # bounded: past the cap, the rest are only counted together
        first = key not in self.errors
        self.errors[key] = self.errors.get(key, 0) + 1
        if first:
            text = "".join(traceback.format_exception(error)) if error is not None else message
            self._event(now_s, "loop", "error", {"side": side, "error": message, "traceback": text})
        self._update_stats(now_s)

    # ------------------------------------------------------------------------------------------------ bookkeeping

    def _activated(self, name: str, segment: MotionSegment | None, now_s: float) -> None:
        known = self._submitted.pop(name, None)  # None: a segment whose submit the ledger was never told of
        at_s, submitted_s = known if known is not None else (None, now_s)
        # A start from rest began when it was handed over (the hand-rolled loop entered a load at once); a timed
        # start begins on the tick the controller switched.
        began_s = submitted_s if at_s is None else now_s
        if at_s is not None and not is_reaction_segment(name):
            self._event(now_s, "loop", "spliced", {"segment": name})
        self._active = segment
        self._arm_stage = None
        if segment is not None and segment.kind == "pick":
            self._open_row(segment, began_s)

    def _open_row(self, segment: MotionSegment, now_s: float) -> None:
        if self._row is not None:  # never by the trees' own flow: an attempt nobody closed is not left open for ever
            self._row["orphaned"] = True
            self._close_row(now_s, "cancelled", None, False)
        attempt = segment.attempt or 1
        if attempt == 1:
            self._bottlenecks.append(segment.bottleneck or "perception")
        self._counts["attempts"] += 1
        self._row = {
            "object_id": segment.object_id,
            "class_id": segment.class_id,
            "outcome": None,
            "attempt": attempt,
            "t_start": now_s,
            "t_end": None,
            "stage_failed": None,
            "segment": segment.name,
            "image_stamp_s": segment.image_stamp_s,
            "bottleneck": segment.bottleneck if attempt == 1 else None,
        }
        self._event(now_s, "pick", "attempt", {"object_id": segment.object_id, "attempt": attempt})

    def _close_row(self, now_s: float, outcome: str, stage_failed: str | None, drops: bool,
                   held_at_lift_top: bool | None = None) -> None:
        row = self._row
        if row is None:
            return
        self._row = None
        row.update(outcome=outcome, t_end=now_s, stage_failed=stage_failed)
        if drops:
            # WHY these two keys: SPPM ruler v2 counts a pick_putback cycle whose put-back is drop_at_lift by its
            # held-at-the-lift-top check (loop.py:1416-1419); a tree run writes the same.
            row.update(putback=DROP_AT_LIFT, held_at_lift_top=held_at_lift_top)
        self.picks.append(row)
        if outcome in ("success", "fail"):  # a cancelled attempt is neither
            self._counts["successes" if outcome == "success" else "failures"] += 1
        else:
            self._counts["cancelled"] += 1
        self._event(now_s, "pick", outcome, {key: row[key] for key in ("object_id", "attempt", "stage_failed")})

    def _track_arm_stage(self, now_s: float, jtc: JtcStatus) -> None:
        active = self._active if self._active is not None and self._active.name == jtc.active else None
        if jtc.status != "running":
            stage = "idle"
        elif active is not None and active.kind in ("pick", "place"):
            stage = stage_at(active.stages, float(jtc.clock_s))
        else:
            stage = "return"  # a ready segment, or one the ledger was never shown
        if stage == self._arm_stage:
            return
        self._arm_stage = stage
        self._event(now_s, "arm", stage, {"segment": jtc.active})
        if stage == "close":
            self._event(now_s, "gripper", "close")
            if self._regrasp_started_s is not None:
                self._regrasp_times.append(now_s - self._regrasp_started_s)
                self._regrasp_started_s = None

    def _update_stats(self, now_s: float) -> None:
        elapsed = max(now_s - self._start_s, 0.0)
        counts = self._counts
        picks_done = max(len(self._bottlenecks), 1)
        times = self._regrasp_times
        self.stats = {
            **counts,
            "regrasp_time_s": (sum(times) / len(times)) if times else None,
            "regrasp_times_s": list(times),
            "endpoint_shift_m": [],  # the refine mode's: no tree runs it
            "target_switches": 0,
            "arm_idle_s": self._arm_idle_s,
            "arm_idle_s_per_pick": self._arm_idle_s / picks_done,
            "detector_busy_during_motion_s": self._busy_in_motion_s,
            "bottleneck": list(self._bottlenecks),
            "elapsed_s": elapsed,
            "sppm": counts["successes"] / (elapsed / 60.0) if elapsed > 0.0 else 0.0,
            "success_rate": counts["successes"] / counts["attempts"] if counts["attempts"] else None,
            "refused_submits": dict(self._refused),
            "write_errors": self.write_errors,
            "errors": dict(self.errors),
        }

    def _event(self, t_s: float, lane: str, state: str, fields: Mapping[str, Any] | None = None) -> None:
        self._send(LoopEvent(t_s=t_s, lane=lane, state=state, fields=dict(fields or {})))

    def _send(self, event: LoopEvent) -> None:
        if self._sink is None:
            return
        try:
            self._sink(event)
        except Exception as error:  # noqa: BLE001 - a sink that raises loses its event, not the row being written
            self._drop("sink", error)

    def _drop(self, where: str, error: Exception) -> None:
        self.write_errors += 1
        self.last_error = f"{where}: {type(error).__name__}: {error}"
        self.stats["write_errors"] = self.write_errors


#: The distinct errors a ledger keeps a count for; past it, the rest are counted under OTHER_ERRORS.
MAX_ERROR_KEYS = 64
OTHER_ERRORS = "other errors"
_NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def _error_key(side: str, error: BaseException | None, message: str) -> str:
    """The identity of an error (TWO_LOOPS.md 4.3: type, file, line). An exception is keyed by its innermost cause,
    so two bugs an engine re-raises from one line stay two; an error known only as text (the engine's `last_error`)
    is keyed by that text with its numbers taken out, so one error whose message carries a changing value is one.
    WHY (Zach, 2026-12-02, ruling R20; checker 2 of stage 2 r3, D3): keyed by the raw text, such an error wrote a
    record and grew the table every period."""
    cause = error
    while cause is not None and cause.__cause__ is not None:  # `raise ... from`: the engine's wrapping
        cause = cause.__cause__
    if cause is not None and cause.__traceback__ is not None:
        frame = traceback.extract_tb(cause.__traceback__)[-1]
        return f"{side} {type(cause).__name__} {frame.filename}:{frame.lineno}"
    return f"{side} {_NUMBER.sub('#', message)}"


class QueuedEvents:
    """The planning loop's `events` part when it runs on its own thread (the rig): every call is queued, and thread
    control hands at most `limit` of them to the real ledger per period (`drain`), the rest the next period.

    WHY (Zach, 2026-12-02, ruling R18; TWO_LOOPS.md 6, critique 12): the ledger is written by one thread only, and a burst of planning records must
    not stretch one control period. The queue only ever holds what the planning loop wrote and control has not
    drained yet."""

    METHODS = ("emit", "submitted", "decision", "loop", "observe", "error")

    def __init__(self, target) -> None:
        self.target = target
        self._queue: deque = deque()
        for name in self.METHODS:
            setattr(self, name, functools.partial(self._put, name))

    def _put(self, name: str, *args, **kwargs) -> None:
        self._queue.append((name, args, kwargs))

    def __len__(self) -> int:
        return len(self._queue)

    def drain(self, limit: int = 64) -> int:
        """Hand at most `limit` queued calls to the target, oldest first. Returns how many were handed on."""
        count = 0
        while self._queue and count < limit:
            name, args, kwargs = self._queue.popleft()
            method = getattr(self.target, name, None)
            if callable(method):
                method(*args, **kwargs)
            count += 1
        return count


__all__ = ["OUTCOME_OF", "PickLedger", "QueuedEvents"]
