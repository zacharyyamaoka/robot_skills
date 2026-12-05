"""The pick trees' rules as pure functions (pick_loop/bt_functions.py), tested without a cell, a tree or a controller.

What is pinned here (pick stack redo, design build step 1, 2026-12-02):
- a pick motion cut into primary + place re-joins to the same motion sample for sample, and the primary ends at rest;
- `score_attempt`'s truth table: 6 decision points x held / empty x bin / drop x reaction accepted / refused / none;
- `start_on_the_move` and `start_from_rest` against the hand-rolled loop's own `_schedule_next_pick` (loop.py:677-702)
  on the same motion and the same controller clock: same switch time, same bottleneck, same start state;
- `tally` counts an outcome once and keeps the failed tries per object across a success;
- importing the new modules never imports robot_controllers.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import replace
import subprocess
import sys

import numpy as np
import pytest

from robot_msgs.geometry import Pose
from robot_msgs.manipulation import GraspPose, GraspStatus, PlanFailure, PlanResult
from robot_msgs.sensor import JointState
from robot_msgs.trajectory import JointTrajectory
from robot_skills.pick_loop import bt_functions as fn
from robot_skills.pick_loop.bt_types import (
    DECISION_POINTS,
    Executing,
    JtcStatus,
    PhotoRequest,
    PickHistory,
    PickOutcome,
    PlannedMotion,
    PlanTiming,
    Proposals,
    StartState,
    SubmitRefusal,
    SubmitRequest,
    duration_of,
    stamp_of,
)
from robot_skills.pick_loop.grasp_rank import GraspCandidate, RankedGrasp
from robot_skills.pick_loop.loop import DROP_AT_LIFT, PickLoop, PickLoopConfig, PickPlan, ReadyPlan, _Segment

JOINTS = ("j1", "j2")
SAMPLE_DT = 0.004
DT = 0.002  # the control period
HELD = GraspStatus(state="held", held=True, confidence=1.0, gap_fraction=0.4)
EMPTY = GraspStatus(state="empty", held=False, confidence=0.0, gap_fraction=0.0)
# One synthetic pick: knots the arm stops at, and the stage that leads to each (duration s).
BIN_LEGS = (("approach", 0.8, (0.5, 0.2)), ("descend", 0.4, (0.5, -0.1)), ("close", 0.4, (0.5, -0.1)),
            ("lift", 0.4, (0.5, 0.2)), ("carry", 1.0, (-0.6, 0.3)), ("release", 0.2, (-0.6, 0.3)),
            ("return", 0.8, (0.0, 0.0)))
DROP_LEGS = (*BIN_LEGS[:4], ("release", 0.2, (0.5, 0.2)), ("return", 0.8, (0.0, 0.0)))


def rest_to_rest(legs, start=(0.0, 0.0)) -> tuple[JointTrajectory, tuple[tuple[str, float, float], ...]]:
    """Smoothstep legs between knots, at rest at every knot, each knot exactly on a sample (as the planners sample)."""
    times, positions, velocities, accelerations, stages = [0.0], [np.array(start)], [np.zeros(2)], [np.zeros(2)], []
    offset = 0.0
    for stage, duration, target in legs:
        origin, target = positions[-1], np.array(target, dtype=float)
        steps = int(round(duration / SAMPLE_DT))
        for step in range(1, steps + 1):
            fraction = step / steps
            times.append(offset + duration * fraction)
            positions.append(origin + (target - origin) * (3 * fraction**2 - 2 * fraction**3))
            velocities.append((target - origin) * (6 * fraction - 6 * fraction**2) / duration)
            accelerations.append((target - origin) * (6 - 12 * fraction) / duration**2)
        velocities[-1] = np.zeros(2)
        stages.append((stage, offset, offset + duration))
        offset += duration
    trajectory = JointTrajectory(t=np.array(times), joint_names=JOINTS, positions=np.array(positions),
                                 velocities=np.array(velocities), accelerations=np.array(accelerations))
    return trajectory, tuple(stages)


def candidate(object_id="obj1", class_id="metal", seen_s=3.8, xyz=(0.4, 0.1, 0.02)) -> GraspCandidate:
    grasp = GraspPose(pose=Pose.from_matrix(np.eye(4)), width=0.04, object_id=object_id)
    return GraspCandidate(grasp=grasp, object_id=object_id, class_id=class_id, score=0.9, xyz=xyz, seen_s=seen_s)


def rest_start(stamp_s=4.15, bottleneck="perception", owner="ready-0", at_s=None) -> StartState:
    state = JointState(name=JOINTS, position=np.zeros(2), velocity=np.zeros(2))
    return StartState(state=state, accel=np.zeros(2), owner=owner, at_s=at_s, start_s=stamp_s, bottleneck=bottleneck,
                      stamp_s=stamp_s)


def motion_for(grasp, start, *, drop=False, view_clear_s=2.5) -> PlannedMotion:
    trajectory, stages = rest_to_rest(DROP_LEGS if drop else BIN_LEGS)
    spans = {name: (begin, end) for name, begin, end in stages}
    return PlannedMotion(
        trajectory=trajectory, stages=stages, grasp=grasp, place=DROP_AT_LIFT if drop else "metal",
        bottom_s=spans["close"][1], top_s=spans["lift"][1], release_s=spans["release"][0],
        release_end_s=spans["release"][1], view_clear_s=view_clear_s, valid_for=start)


def bundle_for(*, drop=False, start=None, grasp=None, parent=None, point=None):
    grasp = grasp or candidate()
    start = start or rest_start()
    bundle, result = fn.make_bundle(grasp, motion_for(grasp, start, drop=drop), start, parent=parent, point=point)
    assert result.ok and bundle is not None
    return bundle


def with_contingencies(bundle, *, reattempt=True):
    """The bundle with a re-attempt (or only a ready) pre-planned for an empty hand at the bottom and the top."""
    reactions = []
    for point in ("bottom", "top"):
        ready, _ = rest_to_rest((("return", 0.6, (0.0, 0.0)),), start=(0.5, 0.2))
        ready_reaction = fn.ready_reaction(bundle, point, ready)
        if reattempt:
            again = bundle_for(grasp=candidate("obj2", "plastic"), start=bundle.valid_for, parent=bundle, point=point,
                               drop=bundle.place == DROP_AT_LIFT)
            reactions.append(fn.reattempt_reaction(bundle, point, again, alternative=ready_reaction.segment))
        else:
            reactions.append(ready_reaction)
    return fn.with_reactions(bundle, reactions)


def status(state="running", clock_s=0.0, active="", pending=None, remaining=1.0, now_s=10.0, prediction=None,
           joint_names=JOINTS) -> JtcStatus:
    return JtcStatus(status=state, clock_s=clock_s, active=active, time_remaining_s=remaining, pending=pending,
                     dt_s=DT, stamp_s=now_s, prediction=prediction, joint_names=joint_names)


class Answer:  # what the controller's submit answers, read by attribute
    def __init__(self, accepted, reason=""):
        self.accepted, self.reason, self.detail, self.at_s, self.replaced = accepted, reason, "", None, ""


ACCEPTED, REFUSED = Answer(True), Answer(False, "in_the_past")


# ------------------------------------------------------------------------------------------------ the cut


@pytest.mark.parametrize("drop", [False, True], ids=["bin", "drop_at_lift"])
def test_primary_and_place_rejoin_to_the_motion_sample_for_sample_and_the_primary_ends_at_rest(drop):
    grasp, start = candidate(), rest_start()
    motion = motion_for(grasp, start, drop=drop)
    bundle, result = fn.make_bundle(grasp, motion, start)
    assert result.ok
    primary, place = bundle.primary.trajectory, bundle.place_segment.trajectory
    whole = motion.trajectory

    assert np.all(primary.velocities[-1] == 0.0)  # at rest at the top of the lift: safe to finish with nobody watching
    assert primary.t[-1] == pytest.approx(motion.top_s, abs=1e-12) and place.t[0] == 0.0
    assert len(primary) + len(place) - 1 == len(whole)  # the sample at the cut is in both
    for name in ("positions", "velocities", "accelerations"):
        rejoined = np.concatenate([getattr(primary, name), getattr(place, name)[1:]])
        assert np.array_equal(rejoined, getattr(whole, name)), name
    assert np.allclose(np.concatenate([primary.t, place.t[1:] + motion.top_s]), whole.t, rtol=0.0, atol=1e-12)
    assert np.array_equal(place.positions[0], primary.positions[-1])

    # the stage table and the trigger times move with the cut, each on its own segment's clock
    assert [name for name, _, _ in bundle.primary.stages] == ["approach", "descend", "close", "lift"]
    assert [name for name, _, _ in bundle.place_segment.stages] == (["release", "return"] if drop
                                                                     else ["carry", "release", "return"])
    assert bundle.primary.stages[-1][2] == pytest.approx(bundle.top_s)
    assert bundle.place_segment.release_s == pytest.approx(motion.release_s - motion.top_s)
    assert bundle.place_segment.release_end_s == pytest.approx(motion.release_end_s - motion.top_s)
    assert bundle.place_segment.view_clear_s == pytest.approx(motion.view_clear_s - motion.top_s)
    assert bundle.primary.view_clear_s is None and bundle.primary.ends_at == "lift_top"
    assert bundle.place_segment.ends_at == "ready"
    assert [(reaction.point, reaction.on, reaction.kind, reaction.at_s) for reaction in bundle.reactions] == [("top", ("held",), "place", bundle.top_s)]


def test_bundle_names_and_ids_are_a_pure_function_of_the_plan():
    root = bundle_for(start=rest_start(stamp_s=4.15, bottleneck="arm"))
    assert (root.id, root.primary.name, root.place_segment.name) == ("4150-obj1", "pick-4150", "place-4150")
    assert (root.attempt, root.primary.attempt, root.primary.bottleneck) == (1, 1, "arm")
    assert (root.primary.object_id, root.primary.class_id, root.primary.image_stamp_s) == ("obj1", "metal", 3.8)
    again = bundle_for(grasp=candidate("obj2", "plastic"), start=root.valid_for, parent=root, point="bottom")
    assert (again.id, again.primary.name, again.place_segment.name) == (
        "4150-obj1@bottom", "regrasp-4150@bottom", "place-4150@bottom")
    assert (again.attempt, again.primary.bottleneck, again.primary.class_id) == (2, None, "plastic")
    ready = fn.ready_reaction(root, "top", rest_to_rest((("return", 0.5, (0.0, 0.0)),), start=(0.5, 0.2))[0])
    assert (ready.segment.name, ready.at_s, ready.segment.image_stamp_s) == ("ready-4150@top", root.top_s, 3.8)
    assert fn.ready_motion(ready.segment.trajectory, rest_start(stamp_s=12.114)).segment.name == "ready-12114"
    assert [fn.is_reaction_segment(name) for name in ("pick-4150", "ready-12114", "place-4150", "regrasp-4150@bottom",
                                                "ready-4150@top")] == [False, False, True, True, True]
    assert (root.segment is root.primary, root.at_s, root.stamp_s) == (True, None, 4.15)


def test_a_pick_that_does_not_stop_at_the_top_is_refused_as_data():
    grasp, start = candidate(), rest_start()
    motion = motion_for(grasp, start)
    moving_top = PlannedMotion(**{**motion.__dict__, "top_s": motion.top_s + 0.2})  # mid-carry: the arm is moving
    bundle, result = fn.make_bundle(grasp, moving_top, start)
    assert bundle is None and result.failure is PlanFailure.TRAJECTORY_INFEASIBLE and result.stage == "lift"
    past_end = PlannedMotion(**{**motion.__dict__, "top_s": 99.0})
    bundle, result = fn.make_bundle(grasp, past_end, start)
    assert bundle is None and result.failure is PlanFailure.INVALID_MOTION_PLAN


def test_cut_between_two_samples_gets_an_interpolated_sample_on_both_sides():
    trajectory, _ = rest_to_rest(BIN_LEGS)
    head, tail = fn.cut_at(trajectory, 1.001)
    assert head.t[-1] == pytest.approx(1.001) and tail.t[0] == 0.0
    assert np.array_equal(head.positions[-1], tail.positions[0])
    assert len(head) + len(tail) - 2 == len(trajectory)
    assert duration_of(head) + duration_of(tail) == pytest.approx(duration_of(trajectory))
    for bad in (0.0, -1.0, duration_of(trajectory), 100.0):
        with pytest.raises(ValueError):
            fn.cut_at(trajectory, bad)


# ------------------------------------------------------------------------------------------------ score_attempt


def open_outcome(bundle) -> PickOutcome:
    return PickOutcome(bundle_id=bundle.id, result="pending", decided=((bundle.id, "start"),))


def expected_score(point, held, drop, reaction):
    """The design's table (DESIGN.md section 3, `ScoreAttempt`), written out: (result, the attempt scored at this
    decision as (verdict, stage_failed, held_at_lift_top) or None, whether the open attempt switched)."""
    if point == "start":
        return ("pending" if reaction == "accepted" else "refused"), None, reaction == "accepted"
    if point in ("cancel", "lost"):
        return "cancelled", None, False
    if point == "release":
        if drop:  # no top decision was made in this single step: the open at the top is the check
            return (("success", ("success", None, True), False) if held else ("fail", ("fail", "lift", False), False))
        return (("success", ("success", None, None), False) if held else ("fail", ("fail", "carry", None), False))
    if held and point == "bottom":
        return "pending", None, False
    if held:  # at the top
        scored = ("success", None, True) if drop else None
        return ("pending" if reaction == "accepted" else "stranded"), scored, False
    scored = ("fail", "close" if point == "bottom" else "lift", False if drop and point == "top" else None)
    return ("pending" if reaction == "accepted" else "fail"), scored, reaction == "accepted"


@pytest.mark.parametrize("point,held,drop,reaction", list(itertools.product(
    ("start", "bottom", "top", "release", "cancel", "lost"), (True, False), (False, True),
    ("accepted", "refused", "none"))))
def test_score_attempt_truth_table(point, held, drop, reaction):
    bundle = with_contingencies(bundle_for(drop=drop))
    grasp_status = HELD if held else EMPTY
    chosen = fn.reaction_for(bundle, point, grasp_status) if point in ("bottom", "top") else None
    submission = {"accepted": ACCEPTED, "refused": REFUSED, "none": None}[reaction]
    if reaction == "none":
        chosen = None
    before = None if point == "start" else open_outcome(bundle)
    open_attempt = None if point == "start" else bundle

    outcome, attempt = fn.score_attempt(bundle, point, grasp_status, chosen, submission, before, open_attempt, now_s=7.0)

    result, scored, switched = expected_score(point, held, drop, reaction)
    assert outcome.result == result
    assert (bundle.id, point) in outcome.decided and outcome.bundle_id == bundle.id
    got = [(scored.result, scored.stage_failed, scored.held_at_lift_top) for scored in outcome.attempts]
    assert got == ([scored] if scored is not None else [])
    if point == "start":
        assert attempt is (bundle if switched else None)
    elif switched:
        assert attempt is chosen.bundle and (chosen.bundle.id, "start") in outcome.decided
        assert outcome.attempts[-1].reaction == "reattempt"
    else:
        assert attempt is bundle
    for scored_attempt in outcome.attempts:
        assert (scored_attempt.segment, scored_attempt.object_id, scored_attempt.attempt, scored_attempt.t_s) == (
            bundle.primary.name, "obj1", 1, 7.0)
    # deciding the same point again changes nothing (the latch is the port value, not a node's memory)
    again, again_attempt = fn.score_attempt(bundle, point, grasp_status, chosen, submission, outcome, attempt, now_s=8.0)
    assert again == outcome and again_attempt is attempt


def test_a_whole_pick_scores_as_the_hand_rolled_loop_did():
    # held all the way to the bin
    bundle = with_contingencies(bundle_for())
    outcome, attempt = fn.score_attempt(bundle, "start", HELD, None, ACCEPTED, None, None, now_s=0.0)
    outcome, attempt = fn.score_attempt(attempt, "bottom", HELD, None, None, outcome, attempt, now_s=1.6)
    place = fn.reaction_for(attempt, "top", HELD)
    assert place.kind == "place"
    outcome, attempt = fn.score_attempt(attempt, "top", HELD, place, ACCEPTED, outcome, attempt, now_s=2.0)
    assert outcome.result == "pending" and outcome.attempts == ()
    outcome, attempt = fn.score_attempt(attempt, "release", HELD, None, None, outcome, attempt, now_s=3.0)
    assert (outcome.result, [scored.result for scored in outcome.attempts]) == ("success", ["success"])

    # missed at the bottom, the re-attempt is held: one fail, one success, under the root bundle's id
    outcome, attempt = fn.score_attempt(bundle, "start", HELD, None, ACCEPTED, None, None, now_s=10.0)
    again = fn.reaction_for(attempt, "bottom", EMPTY)
    outcome, attempt = fn.score_attempt(attempt, "bottom", EMPTY, again, ACCEPTED, outcome, attempt, now_s=11.6)
    assert attempt is again.bundle and outcome.result == "pending"
    assert fn.decided(outcome, attempt, "start") and not fn.decided(outcome, attempt, "bottom")
    outcome, attempt = fn.score_attempt(attempt, "bottom", HELD, None, None, outcome, attempt, now_s=13.2)
    outcome, attempt = fn.score_attempt(attempt, "top", HELD, fn.reaction_for(attempt, "top", HELD), ACCEPTED, outcome,
                                        attempt, now_s=13.6)
    outcome, attempt = fn.score_attempt(attempt, "release", HELD, None, None, outcome, attempt, now_s=14.6)
    assert outcome.bundle_id == bundle.id and outcome.result == "success"
    assert [(scored.object_id, scored.attempt, scored.result, scored.stage_failed, scored.reaction) for scored in outcome.attempts] == [
        ("obj1", 1, "fail", "close", "reattempt"), ("obj2", 2, "success", None, "")]

    # a ready reaction closes the pick; once closed, a later point only marks itself decided
    ready_only = with_contingencies(bundle_for(), reattempt=False)
    outcome, attempt = fn.score_attempt(ready_only, "start", HELD, None, ACCEPTED, None, None, now_s=20.0)
    ready = fn.reaction_for(attempt, "bottom", EMPTY)
    outcome, attempt = fn.score_attempt(attempt, "bottom", EMPTY, ready, ACCEPTED, outcome, attempt, now_s=21.6)
    assert (outcome.result, outcome.attempts[-1].reaction, attempt is ready_only) == ("fail", "ready", True)
    later, _ = fn.score_attempt(attempt, "top", EMPTY, None, None, outcome, attempt, now_s=22.0)
    assert later.attempts == outcome.attempts and later.result == "fail" and fn.decided(later, attempt, "top")

    # drop at lift: held at the top IS the pick; the open only ends it
    drop = bundle_for(drop=True)
    outcome, attempt = fn.score_attempt(drop, "start", HELD, None, ACCEPTED, None, None, now_s=30.0)
    outcome, attempt = fn.score_attempt(attempt, "top", HELD, fn.reaction_for(attempt, "top", HELD), ACCEPTED, outcome,
                                        attempt, now_s=32.0)
    assert outcome.result == "pending" and [scored.held_at_lift_top for scored in outcome.attempts] == [True]
    outcome, attempt = fn.score_attempt(attempt, "release", EMPTY, None, None, outcome, attempt, now_s=32.2)
    assert (outcome.result, len(outcome.attempts)) == ("success", 1)


def test_reaction_for_reads_the_verdict_and_answers_a_stop_with_the_ready_alternative():
    bundle = with_contingencies(bundle_for())
    assert fn.reaction_for(bundle, "top", HELD).kind == "place"
    assert fn.reaction_for(bundle, "bottom", HELD) is None  # nothing is planned for "held at the bottom": go on
    assert fn.reaction_for(bundle, "bottom", None) is None  # no verdict reads as held
    again = fn.reaction_for(bundle, "bottom", EMPTY)
    assert (again.kind, again.segment.name, again.at_s) == ("reattempt", "regrasp-4150@bottom", bundle.bottom_s)
    lost = GraspStatus(state="lost", held=False, confidence=0.0, gap_fraction=0.0)
    assert fn.reaction_for(bundle, "top", lost).kind == "reattempt"  # every grasp failure state selects it
    stopping = fn.reaction_for(bundle, "bottom", EMPTY, stopping="true")
    assert (stopping.kind, stopping.segment.name, stopping.at_s, stopping.bundle) == (
        "ready", "ready-4150@bottom", bundle.bottom_s, None)
    assert fn.reaction_for(bundle_for(), "bottom", EMPTY) is None  # no contingency planned: submit nothing
    assert fn.reaction_for(None, "bottom", EMPTY) is None


# ------------------------------------------------------------------------------------------------ tally


def test_tally_counts_an_outcome_once_and_keeps_tries_per_object_across_a_success():
    bundle = with_contingencies(bundle_for())
    outcome, attempt = fn.score_attempt(bundle, "start", HELD, None, ACCEPTED, None, None, now_s=10.0)
    assert fn.tally(None, None) == (PickHistory(), 0)
    assert fn.tally(outcome, PickHistory()) == (PickHistory(), 0)  # still pending: nothing to count
    outcome, attempt = fn.score_attempt(attempt, "bottom", EMPTY, fn.reaction_for(attempt, "bottom", EMPTY), ACCEPTED,
                                        outcome, attempt, now_s=11.6)
    outcome, attempt = fn.score_attempt(attempt, "release", HELD, None, None, outcome, attempt, now_s=14.6)

    history, picks_done = fn.tally(outcome, PickHistory())
    assert (history.successes, history.failures, history.attempts, picks_done) == (1, 1, 2, 1)
    assert history.failed == ()  # a success starts a new perception cycle
    assert dict(history.attempts_by_object) == {"obj1": 1}  # ... but the failed tries per object are never forgotten
    assert history.tallied == bundle.id
    assert fn.tally(outcome, history) == (history, 1)  # twice on one outcome: counted once

    # a miss with nothing accepted stays on the failed list; a miss answered by going to ready empties it
    plain = bundle_for(grasp=candidate("obj3"), start=rest_start(stamp_s=20.0))
    outcome, attempt = fn.score_attempt(plain, "start", HELD, None, ACCEPTED, None, None, now_s=20.0)
    outcome, attempt = fn.score_attempt(attempt, "bottom", EMPTY, None, None, outcome, attempt, now_s=21.6)
    history, picks_done = fn.tally(outcome, history)
    assert (history.failures, picks_done, [miss.object_id for miss in history.failed]) == (2, 1, ["obj3"])
    assert history.failed[0].xyz == plain.grasp.xyz and history.failed[0].t_s == 21.6
    ready_only = with_contingencies(bundle_for(grasp=candidate("obj4"), start=rest_start(stamp_s=30.0)), reattempt=False)
    outcome, attempt = fn.score_attempt(ready_only, "start", HELD, None, ACCEPTED, None, None, now_s=30.0)
    outcome, attempt = fn.score_attempt(attempt, "top", EMPTY, fn.reaction_for(attempt, "top", EMPTY), ACCEPTED, outcome,
                                        attempt, now_s=32.0)
    history, _ = fn.tally(outcome, history)
    assert history.failed == () and dict(history.attempts_by_object) == {"obj1": 1, "obj3": 1, "obj4": 1}

    # refused and cancelled picks count no attempt, and are still marked as counted
    refused, _ = fn.score_attempt(plain, "start", HELD, None, REFUSED, None, None, now_s=40.0)
    after, _ = fn.tally(refused, history)
    assert (after.attempts, after.tallied) == (history.attempts, plain.id)
    cancelled, _ = fn.score_attempt(bundle, "cancel", HELD, None, None, open_outcome(bundle), bundle, now_s=41.0)
    assert fn.tally(cancelled, after)[0].attempts == history.attempts



def test_tally_counts_an_unplaced_stranded_attempt_once_with_no_verdict():
    """R27 (dispatcher, 2026-12-03; independent check 1 of stage 4): a run that ends with the object in the hand and no
    place leaves the ledger with an attempt it opened and gave no verdict. `unplaced=True` (only Recover's
    NoPlaceForWhatIsHeld asks for it) counts that attempt once, neither a success nor a failure; a plain tally of a
    stranded outcome counts nothing, so no Tally ticked before Recover settles the hand can count it early."""
    from robot_skills.pick_loop.bt_types import PickOutcome

    stranded = PickOutcome(bundle_id="980-a", result="stranded")
    before = PickHistory(successes=2, failures=1, attempts=3, tallied="900-z", tallied_attempts=1)
    counts = lambda history: (history.attempts, history.successes, history.failures, history.unplaced)  # noqa: E731
    plain, picks_done = fn.tally(stranded, before)
    assert (counts(plain), picks_done) == ((3, 2, 1, 0), 2)  # not asked: nothing counted
    for earlier in (before, plain):  # asked, whether or not a plain tally saw the bundle first
        history, picks_done = fn.tally(stranded, earlier, unplaced=True)
        assert (counts(history), picks_done) == ((4, 2, 1, 1), 2)
        assert counts(fn.tally(stranded, history, unplaced=True)[0]) == (4, 2, 1, 1)  # asked twice: counted once
        assert counts(fn.tally(stranded, history)[0]) == (4, 2, 1, 1)


# ------------------------------------------------------------------------------------------------ where the next plan starts


class OracleController:
    """What the hand-rolled loop asks of its controller, playing one trajectory at a set clock."""

    def __init__(self, trajectory, clock_s, state="running"):
        self.trajectory, self.clock_s, self.time_s, self.status, self.active = trajectory, clock_s, clock_s, state, "x"
        self.splices, self.loads = [], []

    def predicted_state(self, at_s):
        point = self.trajectory.at(float(self.trajectory.t[0]) + at_s, extrapolate="clamp")
        return JointState(name=JOINTS, position=point.positions, velocity=point.velocities)

    def predicted_accel(self, at_s):
        return self.trajectory.at(float(self.trajectory.t[0]) + at_s, extrapolate="clamp").accelerations

    def splice(self, message, *, at_s, name):
        self.splices.append(at_s)

    def load(self, message, *, name):
        self.loads.append(name)

    def drain_events(self):
        return []


class OraclePlanner:
    def __init__(self, plan):
        self.plan, self.starts = plan, []

    def plan_pick(self, start, start_accel, grasp, place):
        self.starts.append((np.array(start.position), np.array(start.velocity), np.array(start_accel)))
        return self.plan

    def tcp_xyz(self, q):
        return (0.0, 0.0, 0.0)

    def reachable(self, grasp):
        return True


def hand_rolled(active_kind, plan, trajectory, clock_s, *, pipelined=True, state="running", now_s=10.0):
    """loop.py's own `_schedule_next_pick` on this motion at this clock: (how, at_s, bottleneck, the start it planned
    from) or None when it did not schedule."""
    controller, planner = OracleController(trajectory, clock_s, state), OraclePlanner(plan)
    config = PickLoopConfig(place_for_class={"": "metal"}, branches=False, pipelined=pipelined, splice_lead_s=0.05)
    loop = PickLoop(controller, planner, detector=None, camera=None, config=config)
    loop._active = _Segment(name="x", kind=active_kind, plan=plan if active_kind == "pick" else ReadyPlan(trajectory, None))
    loop._grasps = [plan.grasp]
    measured = JointState(name=JOINTS, position=np.full(2, 9.0), velocity=np.full(2, 9.0))  # never where a plan starts
    loop._schedule_next_pick(now_s, measured)
    if controller.splices:
        return "splice", controller.splices[0], loop._pending_splice.bottleneck, planner.starts[0]
    if controller.loads:
        return "load", None, loop._bottlenecks[-1], planner.starts[0]
    return None


def new_world(bundle, clock_s, *, state="running", now_s=10.0):
    """The same instant as the trees see it: the controller is on the primary before the top, on the place after."""
    on_primary = clock_s < bundle.top_s
    segment = bundle.primary if on_primary else bundle.place_segment
    local = clock_s if on_primary else clock_s - bundle.top_s
    jtc = status(state, clock_s=local, active=segment.name, remaining=max(segment.duration_s - local, 0.0), now_s=now_s)

    def predicted_state(at_s):
        point = segment.trajectory.at(at_s, extrapolate="clamp")
        return point.positions, point.velocities, point.accelerations

    return jtc, Executing(active=segment), predicted_state, (0.0 if on_primary else bundle.top_s)


@pytest.mark.parametrize("drop", [False, True], ids=["bin", "drop_at_lift"])
def test_start_on_the_move_reproduces_the_hand_rolled_schedule_at_every_clock(drop):
    grasp, start = candidate(), rest_start()
    motion = motion_for(grasp, start, drop=drop)
    bundle = bundle_for(drop=drop, grasp=grasp, start=start)
    plan = PickPlan(trajectory=motion.trajectory, grasp=grasp, stages=motion.stages, bottom_s=motion.bottom_s,
                    top_s=motion.top_s, release_s=motion.release_s, clear_view_s=None, place=motion.place)
    timing = PlanTiming((), assumed_s=0.0)  # sim: plans cost no loop time, the lead is the margin alone
    seen = {"arm": 0, "perception": 0, "wait": 0}
    for clock_s in np.arange(0.0, duration_of(motion.trajectory), 0.05):
        clock_s = float(clock_s) + 0.001  # never exactly on a stage boundary
        oracle = hand_rolled("pick", plan, motion.trajectory, clock_s)
        jtc, executing, predicted_state, offset = new_world(bundle, clock_s)
        got = fn.start_on_the_move(jtc, executing, timing, at="handover", lead_margin_s=0.05,
                                   predicted_state=predicted_state)
        # the baseline (not pipelined) never schedules on the move: at="never"
        assert hand_rolled("pick", plan, motion.trajectory, clock_s, pipelined=False) is None
        assert fn.start_on_the_move(jtc, executing, timing, at="never", predicted_state=predicted_state) is None
        if oracle is None:
            assert got is None, clock_s
            seen["wait"] += 1
            continue
        how, at_s, bottleneck, (position, velocity, accel) = oracle
        assert how == "splice" and got is not None, clock_s
        assert got.at_s + offset == pytest.approx(at_s, abs=1e-9)
        assert got.bottleneck == bottleneck
        assert np.allclose(got.state.position, position, atol=1e-9) and np.allclose(got.state.velocity, velocity, atol=1e-9)
        assert np.allclose(got.accel, accel, atol=1e-9)
        assert got.owner == jtc.active and got.stamp_s == 10.0
        assert got.start_s == pytest.approx(10.0 + (at_s - clock_s))  # loop.py:702
        seen[bottleneck] += 1
    assert min(seen.values()) > 0  # the sweep met every branch: wait, arm-bound and perception-bound


def test_start_on_the_move_on_a_ready_segment_and_start_from_rest_match_the_hand_rolled_loop():
    grasp = candidate()
    trajectory, stages = rest_to_rest((("return", 1.0, (0.0, 0.0)),), start=(0.5, 0.2))
    plan = PickPlan(trajectory=trajectory, grasp=grasp, stages=stages, bottom_s=0.0, top_s=0.0, release_s=0.0,
                    clear_view_s=None, place="metal")
    ready = fn.ready_motion(trajectory, rest_start()).segment

    def predicted_state(at_s):
        point = trajectory.at(at_s, extrapolate="clamp")
        return point.positions, point.velocities, point.accelerations

    for clock_s in (0.101, 0.501, 0.901, 0.949, 0.951, 0.999):
        oracle = hand_rolled("ready", plan, trajectory, clock_s)
        jtc = status("running", clock_s=clock_s, active=ready.name, remaining=1.0 - clock_s)
        got = fn.start_on_the_move(jtc, Executing(active=ready), None, at="handover", predicted_state=predicted_state)
        if oracle is None:
            assert got is None, clock_s  # the switch time is past the end: the arm stops first (loop.py:698)
            continue
        assert (got.at_s, got.bottleneck) == (pytest.approx(oracle[1]), oracle[2]) and oracle[2] == "perception"
        assert np.allclose(got.state.position, oracle[3][0], atol=1e-9)

    # at rest: the hand-rolled loop loads from the controller's hold, never from the measured arm (loop.py:677-682)
    oracle = hand_rolled("ready", plan, trajectory, 1.0, state="done")
    done = status("done", clock_s=1.0, active=ready.name, remaining=0.0)
    got = fn.start_from_rest(done, Executing(active=ready), predicted_state=predicted_state)
    assert oracle[0] == "load" and (got.at_s, got.bottleneck, got.owner) == (None, oracle[2], ready.name)
    assert np.array_equal(got.state.position, oracle[3][0]) and np.all(got.state.velocity == 0.0) and np.all(got.accel == 0.0)
    assert (got.start_s, got.stamp_s, got.state.name) == (10.0, 10.0, JOINTS)
    # ... and only then: not while running, not with a switch pending, never after an abort
    assert fn.start_from_rest(jtc, Executing(active=ready), predicted_state=predicted_state) is None
    assert fn.start_from_rest(status("aborted"), Executing(active=ready), predicted_state=predicted_state) is None
    pending = status("done", clock_s=1.0, active=ready.name, pending=("pick-1", None))
    assert fn.start_from_rest(pending, Executing(active=ready), predicted_state=predicted_state) is None
    assert fn.start_from_rest(done, Executing(active=ready, pending=ready), predicted_state=predicted_state) is None
    assert fn.start_on_the_move(done, Executing(active=ready), None, at="now", predicted_state=predicted_state) is None


def test_the_other_start_times_end_and_now_and_the_measured_lead():
    bundle = bundle_for()
    primary, place = bundle.primary, bundle.place_segment

    def on(segment):
        return lambda at_s: tuple(getattr(segment.trajectory.at(at_s, extrapolate="clamp"), name)
                                  for name in ("positions", "velocities", "accelerations"))

    # "end": the plan starts where the running segment ends, while more than the lead remains
    jtc = status("running", clock_s=0.5, active=place.name)
    got = fn.start_on_the_move(jtc, Executing(active=place), None, at="end", predicted_state=on(place))
    assert (got.at_s, got.bottleneck) == (pytest.approx(place.duration_s), "arm")
    assert np.all(got.state.velocity == 0.0) and np.array_equal(got.state.position, place.trajectory.positions[-1])
    late = status("running", clock_s=place.duration_s - 0.04, active=place.name)
    assert fn.start_on_the_move(late, Executing(active=place), None, at="end", predicted_state=on(place)) is None
    # "now": clock + lead on whatever runs, a pick included (a stop's turn-back), tested against the close stage
    jtc = status("running", clock_s=0.3, active=primary.name)
    got = fn.start_on_the_move(jtc, Executing(active=primary), None, at="now", predicted_state=on(primary))
    assert (got.at_s, got.bottleneck, got.owner) == (pytest.approx(0.35), "perception", primary.name)
    assert fn.starts_before(got, bundle, "close") and not fn.starts_before(got, bundle, "approach")
    assert fn.switch_time(jtc, Executing(active=primary), None, at="handover") is None  # never on a pick
    # the lead is the slowest recent plan plus the margin: a 2 s planner pushes the turn-back past the close
    slow = fn.note_latency(rest_start(stamp_s=8.0), PlanTiming((), assumed_s=0.5), now_s=10.0)
    assert slow.recent_s == (2.0,) and slow.lead_s(0.05) == pytest.approx(2.05)
    assert PlanTiming((), assumed_s=0.5).lead_s(0.05) == pytest.approx(0.55)
    assert fn.switch_time(jtc, Executing(active=primary), slow, at="now") is None  # past the primary's end
    on_place = status("running", clock_s=0.3, active=place.name)
    assert fn.switch_time(on_place, Executing(active=place), slow, at="handover") is None  # the arm stops first
    at_s, bottleneck = fn.switch_time(on_place, Executing(active=place), PlanTiming((1.0,)), at="handover")
    assert (at_s, bottleneck) == (pytest.approx(1.35), "perception")  # the plan, not the release end (1.2), binds
    assert fn.switch_time(on_place, Executing(active=place), None, at="handover") == (pytest.approx(1.2), "arm")
    timing = PlanTiming(window=3)
    for latency in (0.1, 0.4, 0.2, 0.3):
        timing = fn.note_latency(rest_start(stamp_s=10.0 - latency), timing, now_s=10.0)
    assert timing.recent_s == pytest.approx((0.4, 0.2, 0.3))  # the last `window`
    # nothing is scheduled over a pending switch, and an unknown policy is a programming error
    waiting = status("running", clock_s=0.3, active=place.name, pending=("pick-9", 1.4))
    assert fn.switch_time(waiting, Executing(active=place), None, at="now") is None
    assert fn.switch_time(jtc, Executing(active=primary, pending=place), None, at="now") is None
    with pytest.raises(ValueError):
        fn.switch_time(jtc, Executing(active=primary), None, at="soon")


def test_release_or_rest_blends_at_the_lift_top_or_waits_for_ready():
    """"release_or_rest" (Zach, 2026-12-05 11:21: "blend into it at the top of the lift. If it isn't ready by then, carrying on to READY
    is fine. No flying out and turning back"): the release end when the lead fits before it, else no start on the move at all."""
    bundle = bundle_for()
    primary, place = bundle.primary, bundle.place_segment
    on_place = status("running", clock_s=0.3, active=place.name)
    assert fn.switch_time(on_place, Executing(active=place), None, at="release_or_rest") == (pytest.approx(1.2), "arm")
    assert fn.switch_time(on_place, Executing(active=place), PlanTiming((1.0,)), at="release_or_rest") is None  # late: rest at READY
    jtc = status("running", clock_s=0.3, active=primary.name)
    assert fn.switch_time(jtc, Executing(active=primary), None, at="release_or_rest") is None  # never on a pick
    # handover, as before: the late plan splices into the return
    assert fn.switch_time(on_place, Executing(active=place), PlanTiming((1.0,)), at="handover") == (pytest.approx(1.35), "perception")


# ------------------------------------------------------------------------------------------------ the conditions


def test_decision_due_fires_on_the_tick_before_the_crossing_and_stays_due():
    bundle = bundle_for()
    primary, place = bundle.primary.name, bundle.place_segment.name
    bottom = bundle.bottom_s
    assert not fn.decision_due(bundle, "bottom", status(clock_s=bottom - 2 * DT - 1e-6, active=primary))
    assert fn.decision_due(bundle, "bottom", status(clock_s=bottom - DT, active=primary))  # the next step crosses it
    assert fn.decision_due(bundle, "bottom", status(clock_s=bottom + 0.5, active=primary))  # level, not edge
    assert not fn.decision_due(bundle, "bottom", status(clock_s=bottom - DT, active=primary), lead_ticks="0")
    assert fn.decision_due(bundle, "bottom", status(clock_s=bottom, active=primary), lead_ticks="0")
    assert not fn.decision_due(bundle, "bottom", status(clock_s=bottom, active=place))  # only on the owning segment
    assert fn.decision_due(bundle, "top", status(clock_s=bundle.top_s - DT, active=primary), lead_ticks=1)
    release = bundle.place_segment.release_s
    assert fn.decision_due(bundle, "release", status(clock_s=release, active=place), lead_ticks=0)
    assert not fn.decision_due(bundle, "release", status(clock_s=release, active=primary), lead_ticks=0)
    assert not fn.decision_due(bundle, "release", status(clock_s=release - DT, active=place), lead_ticks=0)
    assert not fn.decision_due(None, "bottom", status()) and not fn.decision_due(bundle, "bottom", None)
    assert not fn.decision_due(bundle, "start", status(active=primary))


def test_the_executing_port_follows_what_the_controller_names():
    bundle = bundle_for()
    primary, place = bundle.primary, bundle.place_segment
    executing = fn.after_submit(Executing(), primary)
    assert executing == Executing(active=None, pending=primary)
    executing = fn.named_by(status(active=primary.name), executing)  # the controller switched to it
    assert executing == Executing(active=primary, pending=None)
    executing = fn.after_submit(executing, place)
    assert fn.named_by(status(active=primary.name, pending=(place.name, 2.0)), executing) == Executing(primary, place)
    # a pending trajectory the controller dropped or replaced is gone from the port on the next tick
    assert fn.named_by(status(active=primary.name), executing) == Executing(active=primary, pending=None)
    assert fn.named_by(status(active="hold"), None) == Executing()
    assert fn.after_cancel(executing) == Executing(active=primary, pending=None)

    assert fn.plan_active(bundle, Executing(active=primary)) and fn.plan_active(bundle, Executing(pending=place))
    other = bundle_for(grasp=candidate("obj9"), start=rest_start(stamp_s=9.0))
    assert not fn.plan_active(other, Executing(active=primary, pending=place))
    assert not fn.plan_active(None, Executing(active=primary)) and not fn.plan_active(bundle, None)
    assert fn.cancels_pending(bundle, None, Executing(active=place, pending=primary))
    assert fn.cancels_pending(bundle, status(pending=(primary.name, 1.0)), Executing())
    assert not fn.cancels_pending(bundle, None, Executing(active=primary, pending=place))  # only its primary, by name

    assert fn.heading_to_ready(Executing(active=primary, pending=place)) and not fn.heading_to_ready(Executing(active=primary))
    assert fn.heading_to_ready(Executing(active=place)) and not fn.heading_to_ready(Executing())


def test_view_is_clear_is_the_segments_clear_time_or_done_at_ready():
    bundle = bundle_for()
    primary, place = bundle.primary, bundle.place_segment  # the place clears the view 0.5 s in
    assert not fn.view_is_clear(status(clock_s=0.4, active=place.name), Executing(active=place))
    assert fn.view_is_clear(status(clock_s=0.5, active=place.name), Executing(active=place))
    assert not fn.view_is_clear(status(clock_s=0.9, active=place.name), Executing(active=place, pending=primary))
    assert not fn.view_is_clear(status(clock_s=0.9, active=place.name, pending=("x", 1.0)), Executing(active=place))
    assert not fn.view_is_clear(status(clock_s=0.4, active=primary.name), Executing(active=primary))  # no clear time
    assert not fn.view_is_clear(status("done", clock_s=2.0, active=primary.name), Executing(active=primary))  # over the tray
    ready = fn.ready_motion(place.trajectory, rest_start()).segment
    assert not fn.view_is_clear(status("running", clock_s=0.5, active=ready.name), Executing(active=ready))
    assert fn.view_is_clear(status("done", clock_s=2.0, active=ready.name), Executing(active=ready))
    assert not fn.view_is_clear(status("done"), Executing()) and not fn.view_is_clear(None, None)


def test_proposals_are_unused_until_something_with_their_stamp_is_planned_or_spent():
    bundle = bundle_for()  # its grasp was seen at 3.8
    fresh = Proposals(stamp_s=5.0, tag="snapshot-5000", candidates=(candidate(seen_s=5.0),))
    used = Proposals(stamp_s=3.8, tag="snapshot-3800")
    nothing = Executing()
    assert fn.proposals_unused(fresh, None, None, nothing, now_s=6.0)
    assert not fn.proposals_unused(None, None, None, nothing, now_s=6.0)
    assert fn.proposals_unused(used, -math.inf, None, nothing, now_s=6.0)
    assert not fn.proposals_unused(used, None, bundle, nothing, now_s=6.0)  # a plan from them waits to be handed over
    assert not fn.proposals_unused(used, None, None, Executing(active=bundle.primary), now_s=6.0)  # ... or executes
    assert not fn.proposals_unused(used, None, None, Executing(pending=bundle.place_segment), now_s=6.0)
    assert fn.proposals_unused(fresh, 3.8, bundle, Executing(active=bundle.primary), now_s=6.0)  # a newer image
    assert not fn.proposals_unused(fresh, 5.0, None, nothing, now_s=6.0)  # tried and found unusable
    assert not fn.proposals_unused(fresh, None, None, nothing, max_age_s="0.5", now_s=6.0)  # too old for a belt
    assert fn.proposals_unused(fresh, None, None, nothing, max_age_s="inf", now_s=600.0)
    ready = fn.ready_motion(bundle.place_segment.trajectory, rest_start()).segment  # a start-up ready: no image
    assert fn.proposals_unused(used, None, None, Executing(active=ready), now_s=6.0)


def test_small_conditions_fail_on_unset_and_parse_port_text():
    assert fn.count_reached(8, "8") and fn.count_reached(7, 8, offset="1") and not fn.count_reached(7, 8)
    assert not fn.count_reached(100, 0) and not fn.count_reached(100, "-1") and not fn.count_reached(None, 3)
    request = PhotoRequest(tag="snapshot-1", stamp_s=4.0)
    assert fn.is_fresh(request, "1.5", now_s=5.4) and not fn.is_fresh(request, 1.5, now_s=5.5)  # strictly younger
    assert not fn.is_fresh(None, "inf", now_s=0.0) and not fn.is_fresh(object(), "inf", now_s=0.0)
    assert stamp_of(HELD) == 0.0 and stamp_of(bundle_for()) == 4.15

    class Frame:
        frame_stamp_s = 3.8

    assert stamp_of(Frame()) == 3.8
    assert fn.jtc_is(status("done"), "running,done") and not fn.jtc_is(status("aborted"), "running, done")
    assert not fn.jtc_is(None, "done")
    outcome = PickOutcome("b", "stranded")
    assert fn.outcome_is(outcome, "fail,stranded") and not fn.outcome_is(outcome, "pending") and not fn.outcome_is(None, "fail")
    assert not fn.decided(None, bundle_for(), "start") and not fn.decided(outcome, None, "start")
    no_ik = PlanResult(failure=PlanFailure.NO_IK_SOLUTION)
    assert fn.plan_failed_with(no_ik, "NO_IK_SOLUTION,INVALID_REQUEST") and fn.plan_failed_with(no_ik, "no_ik_solution")
    assert not fn.plan_failed_with(no_ik, "CRASH") and not fn.plan_failed_with(PlanResult(), "CRASH")
    assert not fn.plan_failed_with(None, "CRASH")
    assert fn.plan_failed_with(no_ik, [code.name for code in fn.GRASP_REFUSALS])
    assert [fn.truthy(value) for value in ("true", "True", "1", True, 1, "false", "", None, 0)] == [True] * 5 + [False] * 4
    assert fn.names("a, b,,c") == ("a", "b", "c") and fn.names(None) == ()
    assert fn.stop_reason_of("cancelled", 3, 0, None) == "cancelled"
    assert fn.stop_reason_of("", 3, 0, outcome) == "object_in_hand"
    assert fn.stop_reason_of("", 8, 1, None, max_picks=8, empty_looks_to_stop=3) == "max_picks"
    assert fn.stop_reason_of(None, 8, 3, None, max_picks=0, empty_looks_to_stop=3) == "tray_empty"
    assert fn.stop_reason_of(None, 8, 3, None) == "tray_empty" and fn.stop_reason_of(None, 8, 0, None) == "max_picks"


def test_next_ranked_walks_the_rows_the_filters_kept():
    best, unreachable, third, disallowed = (candidate(f"obj{index}", seen_s=3.8 + index) for index in range(4))
    ranked = (RankedGrasp(best, 2.0, {}), RankedGrasp(unreachable, 1.5, {}, rejected="unreachable (IK fails)"),
              RankedGrasp(third, 1.0, {}), RankedGrasp(disallowed, 0.5, {}, rejected="class not allowed"))
    assert fn.first_ranked(ranked) is best and fn.first_ranked(()) is None and fn.first_ranked(None) is None
    assert fn.next_ranked(ranked, best) is third and fn.next_ranked(ranked, third) is None
    assert fn.next_ranked(ranked, None) is best
    assert fn.next_ranked(ranked, candidate("obj0", seen_s=3.8)) is third  # found by value when it is not the same object
    assert fn.next_ranked(ranked, candidate("zzz")) is None
    assert fn.mark_spent(ranked, None) == pytest.approx(6.8) and fn.mark_spent(ranked, 9.0) == 9.0
    assert fn.mark_spent((), "-inf") == -math.inf


def test_submit_request_sends_a_timed_start_as_it_is_and_a_rest_start_only_at_rest():
    bundle = with_contingencies(bundle_for())
    place = fn.reaction_for(bundle, "top", HELD)
    running, done = status("running", active=bundle.primary.name), status("done", active=bundle.primary.name)
    nothing = Executing(active=bundle.primary)
    assert fn.submit_request(None, done, nothing) is None  # nothing was planned: nothing is sent
    # a timed reaction: checked by the controller against what it will command then, with no measured state
    assert fn.submit_request(place, running, nothing) == SubmitRequest(place.segment, bundle.top_s, with_measured=False)
    # the same reaction from rest (the top was missed): only once the controller holds, with the measured state
    assert fn.submit_request(place, done, nothing, from_rest="true") == SubmitRequest(place.segment, None, True)
    refusal = fn.submit_request(place, running, nothing, from_rest="true")
    assert isinstance(refusal, SubmitRefusal) and (refusal.accepted, refusal.reason) == (False, "not_at_rest")
    # a bundle planned from rest is never sent onto a running arm or over a pending switch
    assert fn.submit_request(bundle, done, Executing()) == SubmitRequest(bundle.primary, None, True)
    assert fn.submit_request(bundle, running, Executing()).reason == "not_at_rest"
    assert fn.submit_request(bundle, done, Executing(pending=place.segment)).reason == "not_at_rest"
    assert fn.submit_request(bundle, status("aborted"), Executing()).reason == "not_at_rest"
    # a bundle planned for a hand-over time carries that time
    timed = bundle_for(start=rest_start(owner="place-1", at_s=1.2))
    on_the_place = status("running", active="place-1")  # the segment the start was planned on (TWO_LOOPS.md 3.3)
    assert fn.submit_request(timed, on_the_place, nothing) == SubmitRequest(timed.primary, 1.2, False)
    ready = fn.ready_motion(place.segment.trajectory, rest_start())
    assert fn.submit_request(ready, done, Executing()) == SubmitRequest(ready.segment, None, True)


# ------------------------------------------------------------------------------------------------ the two-loop split


def test_the_controller_status_carries_one_frozen_prediction_that_never_decides_equality():
    """TWO_LOOPS 3.1 (critique 34): the control period calls `jtc.prediction()` ONCE and hands the value up on the
    snapshot; two snapshots of the same instant are equal whatever prediction object each carries."""

    class Prediction:
        def predicted_state(self, at_s):
            return np.zeros(2), np.zeros(2), np.zeros(2)

    one, other = status(prediction=Prediction()), status(prediction=Prediction())
    assert one == other and one.prediction is not other.prediction
    assert one.joint_names == JOINTS and status(joint_names=("a",)) != one
    assert JtcStatus(status="done", clock_s=0.0, active="", time_remaining_s=0.0, pending=None, dt_s=DT,
                     stamp_s=0.0).prediction is None  # a status built without one still builds
    assert {"aborted", "tripped", "settled"} <= set(DECISION_POINTS)


def test_the_published_status_carries_a_prediction_of_the_real_controller_never_the_controller_itself():
    """TWO_LOOPS P4 (critique 34): `jtc_status` over a real JointTrajectoryController. The planning thread asks
    `status.prediction` while the control thread ticks, submits to and cancels the controller, so the value must be
    the controller's answers at the instant the status was taken, bit for bit, and must not be the controller (whose
    state `tick` replaces: the torn read the split exists to remove)."""
    joint_trajectory = pytest.importorskip("robot_controllers.controllers.joint_trajectory",
                                           reason="the real controller (robot_skills[contact])")
    from robot_skills.pick_loop.bt_parts import jtc_status

    move, _ = rest_to_rest((("approach", 0.4, (0.3, 0.1)), ("lift", 0.3, (0.2, 0.3))))
    controller = joint_trajectory.JointTrajectoryController(
        move, joint_trajectory.JointTrajectoryConfig(path_tolerance_rad=1.0))

    def run(periods: int) -> None:
        for _ in range(periods):
            position = controller.predicted_state(controller.clock_s)[0]
            controller.tick(JointState(name=JOINTS, position=np.array(position), velocity=np.zeros(2)), DT)

    def answers(query) -> list[tuple[bytes, ...]]:
        return [tuple(np.ascontiguousarray(np.asarray(value, dtype=np.float64)).tobytes() for value in query(float(at_s)))
                for at_s in times]

    run(60)
    published = jtc_status(controller, dt_s=DT, now_s=10.0)
    assert published.prediction is not None and published.prediction is not controller
    assert not hasattr(published.prediction, "tick") and not hasattr(published.prediction, "submit")
    times = np.linspace(controller.clock_s - 0.1, controller.clock_s + 1.0, 200)
    before = answers(published.prediction.predicted_state)
    assert before == answers(controller.predicted_state)
    switch_s = controller.clock_s + 0.2
    back, _ = rest_to_rest((("return", 0.4, (0.0, 0.0)),), start=tuple(controller.predicted_state(switch_s)[0]))
    assert controller.submit(back, at_s=switch_s, name="back").accepted
    run(5)
    assert controller.cancel_pending()
    assert controller.submit(back, at_s=switch_s, name="back-again").accepted
    run(200)
    assert answers(controller.predicted_state) != before, "the controller moved on: the check can fail"
    assert answers(published.prediction.predicted_state) == before


def test_view_clear_at_s_is_the_loop_time_the_view_clears_and_agrees_with_view_is_clear_at_zero_lead():
    """TWO_LOOPS 3.4: `jtc.stamp_s + view_clear_s - jtc.clock_s` on the active segment, now when done at ready, None
    when a switch is pending (the arm is about to move again). At a lead of 0 it answers exactly what
    `view_is_clear` answers, so the unsplit tree's photo instant is unchanged."""
    bundle = bundle_for()
    primary, place = bundle.primary, bundle.place_segment  # the place clears the view 0.5 s in
    ready = fn.ready_motion(place.trajectory, rest_start()).segment
    cases = [
        (status(clock_s=0.4, active=place.name, now_s=20.0), Executing(active=place)),
        (status(clock_s=0.5, active=place.name, now_s=20.0), Executing(active=place)),
        (status(clock_s=0.9, active=place.name), Executing(active=place, pending=primary)),
        (status(clock_s=0.9, active=place.name, pending=("x", 1.0)), Executing(active=place)),
        (status(clock_s=0.4, active=primary.name), Executing(active=primary)),
        (status("done", clock_s=2.0, active=primary.name), Executing(active=primary)),
        (status("running", clock_s=0.5, active=ready.name), Executing(active=ready)),
        (status("done", clock_s=2.0, active=ready.name, now_s=12.5), Executing(active=ready)),
        (status("done"), Executing()), (None, None),
    ]
    for jtc, executing in cases:
        clear_at = fn.view_clear_at_s(jtc, executing)
        within = clear_at is not None and clear_at - jtc.stamp_s <= fn.CROSSING_TOLERANCE_S
        assert within == fn.view_is_clear(jtc, executing), (jtc, executing)
    assert fn.view_clear_at_s(*cases[0]) == pytest.approx(20.1)  # 0.1 s ahead on the loop clock
    assert fn.view_clear_at_s(*cases[1]) == pytest.approx(20.0)
    assert fn.view_clear_at_s(*cases[2]) is None and fn.view_clear_at_s(*cases[3]) is None
    assert fn.view_clear_at_s(*cases[4]) is None  # a pick has no clear time
    assert fn.view_clear_at_s(*cases[7]) == 12.5  # done at ready: clear now


def test_start_from_rest_after_an_abort_starts_from_the_abort_hold_only_when_asked():
    """TWO_LOOPS 4.4 (critique 35): Recover's ready move starts from the controller's hold after an abort (the JTC
    latched it at the measured pose); without `after_abort` an aborted controller is never a start."""
    asked = []

    def predicted_state(at_s):
        asked.append(at_s)
        return np.array([0.3, 0.1]), np.array([0.5, 0.5]), np.array([1.0, 1.0])

    aborted = status("aborted", clock_s=0.7, active="pick-1")
    assert fn.start_from_rest(aborted, Executing(), predicted_state=predicted_state, joint_names=JOINTS) is None
    start = fn.start_from_rest(aborted, Executing(), predicted_state=predicted_state, joint_names=JOINTS,
                               after_abort="true")
    assert start is not None and start.at_s is None and start.owner == "pick-1" and asked == [0.7]
    assert np.all(start.state.velocity == 0.0) and np.allclose(start.state.position, [0.3, 0.1])
    for not_a_rest in (status("running"), status("aborted", pending=("x", None)), status("done", pending=("x", 1.0))):
        assert fn.start_from_rest(not_a_rest, Executing(), predicted_state=predicted_state, joint_names=JOINTS,
                                  after_abort=True) is None
    assert fn.start_from_rest(status("done"), Executing(), predicted_state=predicted_state, joint_names=JOINTS,
                              after_abort=True) is not None  # a trip held the arm: done is a rest too


def test_submit_request_after_an_abort_and_the_owner_changed_refusal():
    """After an abort the controller takes only a from-rest submit with nothing pending (joint_trajectory.py: the
    one form taken after an abort); `after_abort` lets exactly that through. A timed start planned on another
    segment than the one now active is refused `owner_changed` (TWO_LOOPS 3.3, critique 8: the active clock restarts
    at every switch, so an old at_s could read as a future time)."""
    bundle = with_contingencies(bundle_for())
    ready = fn.ready_motion(bundle.place_segment.trajectory, rest_start(owner="pick-1"))
    aborted = status("aborted", active="pick-1")
    assert fn.submit_request(ready, aborted, Executing()).reason == "not_at_rest"
    assert fn.submit_request(ready, aborted, Executing(), from_rest=True, after_abort="true") == SubmitRequest(
        ready.segment, None, True)
    assert fn.submit_request(ready, status("aborted", pending=("x", None)), Executing(),
                             after_abort=True).reason == "not_at_rest"
    timed = bundle_for(start=rest_start(owner="place-1", at_s=1.2))
    assert fn.submit_request(timed, status("running", active="place-1"), Executing()) == SubmitRequest(
        timed.primary, 1.2, False)
    refusal = fn.submit_request(timed, status("running", active="ready-7"), Executing())
    assert isinstance(refusal, SubmitRefusal) and refusal.reason == "owner_changed" and refusal.at_s == 1.2
    assert "place-1" in refusal.detail and "ready-7" in refusal.detail
    # a reaction's time is on its bundle's own primary: it carries no start of its own to check
    place = fn.reaction_for(bundle, "top", HELD)
    assert fn.submit_request(place, status("running", active="other"), Executing()).at_s == bundle.top_s


def test_score_attempt_at_a_fault_closes_the_open_attempt_and_settled_closes_a_held_one():
    """TWO_LOOPS 4.3 / 8: an abort or a trip closes the open attempt: `stranded` when the hand holds what it closed
    on (the bottom verdict was held), else `fail` at that point. `settled` closes a stranded pick `fail` at stage
    `fault` once the hand is emptied. A closed outcome is only marked."""
    bundle = with_contingencies(bundle_for())
    for point in ("aborted", "tripped"):
        early, attempt = fn.score_attempt(bundle, point, HELD, None, None, open_outcome(bundle), bundle, now_s=1.0)
        assert early.result == "fail" and attempt is bundle and (bundle.id, point) in early.decided
        assert [(scored.result, scored.stage_failed) for scored in early.attempts] == [("fail", point)]
        held = replace(open_outcome(bundle), decided=(*open_outcome(bundle).decided, (bundle.id, "bottom")))
        stranded, _ = fn.score_attempt(bundle, point, HELD, None, None, held, bundle, now_s=1.8)
        assert stranded.result == "stranded" and stranded.attempts == ()
        empty, _ = fn.score_attempt(bundle, point, EMPTY, None, None, held, bundle, now_s=1.8)
        assert empty.result == "fail" and empty.attempts[-1].stage_failed == point
        closed = PickOutcome(bundle.id, "success", decided=((bundle.id, "start"),))
        marked, _ = fn.score_attempt(bundle, point, HELD, None, None, closed, bundle, now_s=2.0)
        assert marked.result == "success" and marked.attempts == () and (bundle.id, point) in marked.decided
    settled, attempt = fn.score_attempt(bundle, "settled", HELD, None, ACCEPTED, stranded, bundle, now_s=3.0)
    assert settled.result == "fail" and attempt is bundle
    assert [(scored.result, scored.stage_failed) for scored in settled.attempts] == [("fail", "fault")]
    again, _ = fn.score_attempt(bundle, "settled", HELD, None, ACCEPTED, settled, bundle, now_s=4.0)
    assert again == settled
    nothing_held, _ = fn.score_attempt(bundle, "settled", HELD, None, ACCEPTED, early, bundle, now_s=3.0)
    assert nothing_held.result == "fail" and nothing_held.attempts == early.attempts  # only marked
    history, picks = fn.tally(settled, PickHistory())
    assert (history.failures, history.successes, picks) == (1, 0, 0)


# ------------------------------------------------------------------------------------------------ layering


def test_importing_the_new_modules_leaves_robot_controllers_out():
    code = ("import sys; import robot_skills.pick_loop.bt_types, robot_skills.pick_loop.bt_functions, "
            "robot_skills.pick_loop.bt_parts, robot_skills.pick_loop.ledger; "
            "bad = [module for module in sys.modules if module.split('.')[0] in ('robot_controllers', 'robot_bt')]; "
            "print(bad); sys.exit(1 if bad else 0)")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    # the check can fail: the same probe sees the module once it is imported
    done = subprocess.run([sys.executable, "-c", "import robot_controllers; " + code], capture_output=True, text=True)
    assert done.returncode == 1 and "robot_controllers" in done.stdout


def test_a_pick_view_clear_time_goes_on_the_primary_and_the_default_keeps_the_primary_never_clear():
    """pick20 (Zach, 2026-12-03, "Build this as a proper behaviour tree we can integrate into our stack"): a cell whose
    camera masks the arm (the pick20 cell's depth render) looks while the arm flies to the grasp, so a pick's own
    look-ahead time reaches the primary; without one the primary carries none, as before."""
    grasp, start = candidate(), rest_start()
    motion = motion_for(grasp, start, drop=True)
    plain, _ = fn.make_bundle(grasp, motion, start)
    assert plain.primary.view_clear_s is None

    looking = PlannedMotion(**{**motion.__dict__, "pick_view_clear_s": 0.15})
    bundle, result = fn.make_bundle(grasp, looking, start)
    assert result.ok
    assert bundle.primary.view_clear_s == pytest.approx(0.15)
    assert bundle.place_segment.view_clear_s == plain.place_segment.view_clear_s  # the place is unchanged
