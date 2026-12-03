"""The ledger on the two loops' R20 paths (stage 2, test P12; contract TWO_LOOPS.md 4.3, 6 and 8):

- a row scored `aborted` / `tripped` (the control loop closed the open attempt) is closed with that stage, or left open
  as stranded when the hand held the object after the bottom verdict; `settled` (Recover placed it) closes it at stage
  `fault`;
- with `abort_ends_run=False` (a two-loop cell) a controller abort is not the end of the run;
- an exception out of a tree tick is recorded with its traceback the first time, then only counted (critique 10);
- `QueuedEvents` (the planning loop's records on the rig) hands the ledger at most 64 records per control period.

WHY (Zach, 2026-12-02, ruling R20): "whenever there is a failure or something, that's fine. You just deal with it,
and then the behavior tree just keeps on ticking"; and every failure is visible: the attempt record carries
`stage_failed` and a plain reason.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from robot_skills.pick_loop.bt_handoff import Handoff
from robot_skills.pick_loop.bt_types import Executing, JtcStatus
from robot_skills.pick_loop.ledger import PickLedger, QueuedEvents
from test_pick_bt_functions import EMPTY, HELD, bundle_for


def ledger(**options) -> tuple[PickLedger, list]:
    events: list = []
    return PickLedger(events.append, **options), events


def status(state: str = "running", active: str = "") -> JtcStatus:
    return JtcStatus(status=state, clock_s=0.0, active=active, time_remaining_s=0.0, pending=None, dt_s=0.002,
                     stamp_s=0.0)


def opened(records: PickLedger):
    """A ledger with the pick of `bundle_for()` active: its row is open."""
    plan = bundle_for()
    records.observe(1.0, status("running", plan.primary.name),
                    [SimpleNamespace(kind="activated", name=plan.primary.name)], Executing(active=plan.primary))
    assert records._row is not None
    return plan


@pytest.mark.parametrize("point", ["aborted", "tripped"])
def test_p12_an_open_attempt_closed_by_a_fault_is_a_failure_at_that_stage(point):
    records, events = ledger(abort_ends_run=False)
    plan = opened(records)
    records.decision(plan, point, EMPTY, None, None, None, 2.0)
    (row,) = records.picks
    assert (row["outcome"], row["stage_failed"]) == ("fail", point)
    assert records.stats["failures"] == 1
    records.decision(plan, point, EMPTY, None, None, None, 2.5)  # recorded once per (bundle, point)
    assert len(records.picks) == 1


def test_p12_a_held_object_after_the_bottom_verdict_is_stranded_then_settled_at_stage_fault():
    records, events = ledger(abort_ends_run=False)
    plan = opened(records)
    records.decision(plan, "bottom", HELD, None, None, None, 1.5)
    records.decision(plan, "aborted", HELD, None, None, None, 2.0)
    assert records.picks == [] and records._row["stranded"] is True
    assert [event.state for event in events if event.lane == "loop"] == ["stranded"]
    records.decision(plan, "settled", HELD, None, None, None, 3.0)
    (row,) = records.picks
    assert (row["outcome"], row["stage_failed"], row["stranded"]) == ("fail", "fault", True)


def test_p12_settled_without_an_open_row_records_nothing():
    records, _ = ledger(abort_ends_run=False)
    records.decision(bundle_for(), "settled", HELD, None, None, None, 3.0)
    assert records.picks == [] and records.write_errors == 0


def test_p12_on_two_loops_an_abort_is_not_the_end_of_the_run_and_on_one_tree_it_still_is():
    two_loops, _ = ledger(abort_ends_run=False)
    two_loops.observe(1.0, status("aborted"), [], Executing())
    assert not two_loops.finished and two_loops.stop_reason is None
    one_tree, _ = ledger()
    one_tree.observe(1.0, status("aborted"), [], Executing())
    assert one_tree.finished and one_tree.outcome == "aborted"


def raise_at_one_place(message: str):
    try:
        raise RuntimeError(message)
    except RuntimeError as error:
        return error


def test_p12_the_first_traceback_of_each_distinct_error_is_recorded_then_only_counted():
    records, events = ledger()
    for _ in range(5):
        records.error("control", raise_at_one_place("a row fell over"), "RuntimeError: a row fell over", 1.0)
    records.error("planning", raise_at_one_place("a planner fell over"), "RuntimeError: a planner fell over", 1.0)
    errors = [event for event in events if event.state == "error"]
    assert [event.fields["side"] for event in errors] == ["control", "planning"]
    assert "Traceback" in errors[0].fields["traceback"] and "raise_at_one_place" in errors[0].fields["traceback"]
    assert sorted(records.stats["errors"].values()) == [1, 5]
    records.error("control", None, "a leaf left last_error", 1.0)  # no exception object: keyed by its text
    assert len([event for event in events if event.state == "error"]) == 3


def test_p12_an_error_text_whose_numbers_change_every_period_is_one_error_counted():
    """TWO_LOOPS 4.3 (checker 2 of stage 2 r3, D3): an engine-caught leaf error reaches the ledger as text. Text that
    differs only in its numbers is the same error: one record, then a count, never a record and a key per period."""
    records, events = ledger()
    for period in range(500):
        records.error("control", None, f"PlanActive at ControlTree/Row: ValueError: joint 3 off by {period * 0.001:.3f}",
                      float(period))
    assert len([event for event in events if event.state == "error"]) == 1
    assert list(records.stats["errors"].values()) == [500]


def wrapped(cause: BaseException) -> BaseException:
    """`cause` re-raised from one line as another type, as an engine wraps a leaf's exception."""
    try:
        try:
            raise cause
        except BaseException as inner:
            raise LookupError(f"a leaf failed: {inner}") from inner
    except LookupError as outer:
        return outer


def raise_elsewhere(message: str):
    try:
        raise KeyError(message)
    except KeyError as error:
        return error


def test_p12_two_errors_wrapped_on_one_line_are_two_distinct_errors_by_their_cause():
    """TWO_LOOPS 4.3: distinct by (type, file, line) of the error itself; an exception wrapped by the engine is keyed by
    its cause, so two different bugs are never counted as one."""
    records, events = ledger()
    records.error("control", wrapped(raise_at_one_place("one")), "LookupError: one", 1.0)
    records.error("control", wrapped(raise_elsewhere("two")), "LookupError: two", 1.0)
    records.error("control", wrapped(raise_at_one_place("one again")), "LookupError: one again", 1.0)
    assert len([event for event in events if event.state == "error"]) == 2
    assert sorted(records.stats["errors"].values()) == [1, 2]


def test_p12_the_distinct_errors_kept_are_bounded():
    """A growing allocation in the period is a hazard (STAGE_2 phase 2): past 64 distinct errors the rest are only
    counted together."""
    records, events = ledger()
    names = [f"Leaf{chr(65 + first)}{chr(65 + second)}" for first in range(10) for second in range(10)]
    for name in names:
        records.error("control", None, f"{name}: RuntimeError: scripted", 1.0)
    assert len(records.stats["errors"]) <= 65 and sum(records.stats["errors"].values()) == 100
    assert len([event for event in events if event.state == "error"]) <= 65


def test_p12_queued_events_hand_the_ledger_at_most_64_per_control_period():
    """Through the control period itself: the planning loop's records wait in the queue, the period drains 64."""
    from robot_skills.pick_loop import bt_loop
    from test_pick_bt_loop import DT, Clock, FakeController, FakeHw, FakeTree, wiring_of

    records, events = ledger()
    queued = QueuedEvents(records)
    for number in range(150):
        queued.loop(f"note-{number}", {}, 0.0)
    assert records.stats["attempts"] == 0 and events == [] and len(queued) == 150
    log: list = []
    clock = Clock()
    wiring = wiring_of(hw=FakeHw(log, clock), jtc=FakeController(log), camera=None, events=records,
                       grasp_monitor=None, clock=clock)
    memory = bt_loop.ControlMemory(planning_events=queued)
    handoff = Handoff()
    drained = []
    for _ in range(3):
        bt_loop.run_period(wiring, FakeTree(log), dt_s=DT, memory=memory, handoff=handoff)
        drained.append(len([event for event in events if event.state.startswith("note-")]))
    assert drained == [64, 128, 150]
    assert [event.state for event in events if event.state.startswith("note-")] == [f"note-{number}" for number in range(150)]


def test_p12_queued_events_forward_every_part_of_the_events_protocol():
    calls = []

    class Target:
        def __getattr__(self, name):
            return lambda *args, **kwargs: calls.append(name)

    queued = QueuedEvents(Target())
    queued.emit(None)
    queued.submitted("a", None, None)
    queued.decision(None, "bottom", None, None, None, None, 0.0)
    queued.loop("stop", {}, 0.0)
    queued.error("planning", None, "x", 0.0)
    assert queued.drain(2) == 2 and calls == ["emit", "submitted"]
    assert queued.drain() == 3 and calls == ["emit", "submitted", "decision", "loop", "error"]


def test_p12_on_two_loops_a_place_refused_at_the_top_leaves_the_row_open_as_stranded_until_settled():
    """Held at the top with no place taken: on one tree the row closes `cancelled` (the run ends `object_in_hand`, as
    the hand-rolled loop did); on two loops Recover places the object, so the row stays open, stranded, and `settled`
    closes it a failure at stage `fault` (ruling R20: every failure is visible with its reason)."""
    for abort_ends_run, closed in ((True, ("cancelled", None)), (False, ("fail", "fault"))):
        records, events = ledger(abort_ends_run=abort_ends_run)
        plan = opened(records)
        records.decision(plan, "bottom", HELD, None, None, None, 1.5)
        records.decision(plan, "top", HELD, None, None, None, 2.0)
        assert [event.state for event in events if event.lane == "loop"] == ["stranded"]
        if not abort_ends_run:
            assert records.picks == [] and records._row["stranded"] is True
            records.decision(plan, "settled", HELD, None, None, None, 3.0)
        (row,) = records.picks
        assert (row["outcome"], row["stage_failed"], row["stranded"]) == (*closed, True)
