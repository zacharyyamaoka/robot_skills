"""PickLoop stopping: `cancel(now_s)` and the natural ends (max_picks, an empty tray), against test_pick_loop's fakes.

What a stop means (loop.py docstring, "Stopping"): no new pick and no new snapshot from the stop on; a place already in
hand finishes; an empty jaw at a decision point still ahead goes to ready, never to a regrasp or the bin; the loop is
`finished` once the arm is at rest at ready. The fake controller refuses a discontinuous splice, so every stop splice here
is continuous by construction.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from robot_msgs.trajectory import ConditionalJointTrajectory, TrajectoryBranch
from test_pick_loop import BIN, DT, READY, Cell, _unpack, items


def _arm_messages(controller):
    """test_pick_loop's FakeController.arm_branch takes its own branch type; the real one also takes a robot_msgs
    TrajectoryBranch (the loop's default). Unpack it the way the fake's load/splice already do."""
    arm = controller.arm_branch

    def arm_branch(branch):
        if isinstance(branch, TrajectoryBranch):
            carrier = ConditionalJointTrajectory(trajectory=branch.then.trajectory, branches=(branch,))
            branch = _unpack(carrier, (), ())[2][0]
        arm(branch)

    controller.arm_branch = arm_branch


def drive(cell, seconds, *, cancel_when=None, config=None):
    """test_pick_loop.Cell.run, plus a cancel the first time `cancel_when(cell)` is true (between two ticks)."""
    _arm_messages(cell.controller)
    if config:
        cell.loop.config = replace(cell.loop.config, **config)
    now = 0.0
    state = cell.controller.predicted_state(0.0)
    cell.loop.start(now, state)
    cell.cancelled_at = None
    while now < seconds:
        signals = cell.signals()
        cell.controller.tick(state, DT, signals)
        now = round(now + DT, 9)
        state = cell.controller.predicted_state(cell.controller.clock_s)
        cell.tcp_log.append((now, tuple(state.position)))
        cell.loop.tick(now, state, signals)
        if cancel_when is not None and cell.cancelled_at is None and cancel_when(cell):
            cell.cancelled_at = now
            cell.loop.cancel(now)
        if cell.loop.finished:
            break
    cell.end_s = now
    return cell


def at_rest_at_ready(cell):
    return cell.controller.status == "done" and cell.tcp() == pytest.approx(READY, abs=1e-6)


def after(cell, lane, state, t_s):
    return [e for e in cell.events if e.lane == lane and e.state == state and e.t_s > t_s + 1e-9]


def three():
    return items(a=dict(xyz=(0.0, 0.2, 0.0), score=0.9), b=dict(xyz=(-0.1, 0.25, 0.0), score=0.5),
                 c=dict(xyz=(0.1, 0.3, 0.0), score=0.3))


def test_cancel_mid_approach_turns_back_to_ready_with_nothing_in_hand():
    cell = drive(Cell(three()), 10.0, cancel_when=lambda c: c.arm_stage == "approach")
    assert cell.loop.finished and cell.loop.outcome == "cancelled"
    assert at_rest_at_ready(cell)
    assert [row["outcome"] for row in cell.loop.picks] == ["cancelled"]  # opened, never closed on anything
    assert cell.loop.stats["failures"] == 0 and cell.loop.stats["successes"] == 0
    assert not after(cell, "pick", "attempt", cell.cancelled_at), "no new pick after the cancel"
    assert not after(cell, "camera", "trigger", cell.cancelled_at), "no new snapshot after the cancel"
    assert not after(cell, "arm", "close", cell.cancelled_at), "the jaw never closed"
    assert cell.end_s - cell.cancelled_at < 1.0, "it turned back at once, not after the pick"


def test_cancel_mid_carry_places_the_held_object_then_goes_to_ready():
    # latency 0.2 s: the next pick is already spliced at the release end when the cancel lands mid-carry
    cell = Cell(three(), latency_s=0.2)
    drive(cell, 10.0, cancel_when=lambda c: c.arm_stage == "carry" and c.loop._pending_splice is not None)
    assert cell.cancelled_at is not None
    assert cell.loop.finished and cell.loop.outcome == "cancelled"
    assert at_rest_at_ready(cell)
    assert [(row["object_id"], row["outcome"]) for row in cell.loop.picks] == [("a", "success")]
    assert cell.empty_carry_ticks == 0
    assert not after(cell, "pick", "attempt", cell.cancelled_at)
    assert not after(cell, "camera", "trigger", cell.cancelled_at)
    # the pending pick of b was replaced by a ready plan from the same release end (at the bin)
    name, _, start = cell.controller.splice_log[-1]
    assert name.startswith("ready-") and start == pytest.approx(BIN, abs=1e-6)


def test_cancel_while_the_jaw_closes_sends_an_empty_jaw_to_ready_not_to_a_regrasp():
    # a misses once: the bottom decision reads empty; cancelled during the close, that goes to ready, not to b or the bin
    cell = Cell(items(a=dict(xyz=(0.0, 0.2, 0.0), score=0.9, misses=1), b=dict(xyz=(-0.1, 0.25, 0.0), score=0.5)))
    drive(cell, 10.0, cancel_when=lambda c: c.arm_stage == "close")
    assert cell.loop.finished and cell.loop.outcome == "cancelled"
    assert at_rest_at_ready(cell)
    assert cell.empty_carry_ticks == 0, "never an empty carry"
    assert cell.loop.stats["regrasps"] == 0
    assert [(row["object_id"], row["outcome"]) for row in cell.loop.picks] == [("a", "fail")]
    assert [e.fields.get("decision") for e in cell.events if e.lane == "gripper" and e.state == "empty"] == ["bottom"]


def test_cancel_while_waiting_at_ready_finishes_at_once():
    cell = drive(Cell(three(), latency_s=5.0), 10.0, cancel_when=lambda c: c.controller.status == "done")
    assert cell.loop.outcome == "cancelled" and cell.end_s == cell.cancelled_at
    assert not cell.loop.picks


def test_tray_empty_is_a_natural_end():
    cell = drive(Cell(items(a=dict(xyz=(0.0, 0.2, 0.0), score=0.9))), 20.0, config=dict(empty_detections_to_stop=2))
    assert cell.loop.finished and cell.loop.outcome == "succeeded" and cell.loop.stop_reason == "tray_empty"
    assert [row["outcome"] for row in cell.loop.picks] == ["success"]
    assert at_rest_at_ready(cell)


def test_max_picks_stops_after_that_many_successes():
    cell = drive(Cell(three(), latency_s=0.2), 20.0, config=dict(max_picks=2))
    assert cell.loop.outcome == "succeeded" and cell.loop.stop_reason == "max_picks"
    assert [row["outcome"] for row in cell.loop.picks] == ["success", "success"], "never started a third pick"
    assert at_rest_at_ready(cell)


def test_without_a_stop_the_loop_never_finishes():
    cell = drive(Cell(three()), 8.0)
    assert not cell.loop.finished and cell.loop.outcome is None and not cell.loop.stopping
    assert np.isclose(cell.end_s, 8.0)
