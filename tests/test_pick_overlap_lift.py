"""The overlap-lift switch ({overlap_lift}, default off): the next plan starts at the claw's close, and a flown top.

What is pinned here (pick20 five-bar sim finding, 2026-12-04: ~15 attempts/min, capped because the next pick was
planned only once the lift reached its top, where held was judged at rest):
- `start_at_the_close`: due only between the open attempt's bottom and top decisions, on the place's clock at the
  "handover" time, and the state is what the controller itself commands there once it runs the place;
- `start_gone`: a plan made at the close goes stale exactly when the top does not hand its place over;
- `make_bundle` with `fly_top`: a motion flying through the top is cut there with a stop tail (still refused without);
- the leaves `StartAtTheClose` and `StartGone` over those rules;
- PickLoopConcurrent with the switch on: the next plan is made while the arm lifts, a slow planner's run ends sooner,
  and a miss at the top drops the stale plan and picks on (one tree and the two-loop split). Off, the existing
  scenario and parity tests are the identity gate: they run with the entry unset.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from robot_msgs.manipulation import PlanFailure
from robot_msgs.sensor import JointState
from robot_skills.pick_loop import bt_functions as fn
from robot_skills.pick_loop.bt_types import Executing, PickOutcome, PlannedMotion, PlanTiming, ReadyMotion
from test_pick_bt_functions import (
    DT,
    JOINTS,
    bundle_for,
    candidate,
    motion_for,
    rest_start,
    status,
)


def opened(bundle, *points) -> PickOutcome:
    """The latch of `bundle` handed over and open, with `points` decided."""
    return PickOutcome(bundle_id=bundle.id, result="pending",
                       decided=((bundle.id, "start"), *((bundle.id, point) for point in points)))


def lifting(bundle, clock_s=None, **options):
    """The controller on `bundle`'s primary, between its bottom and top decisions."""
    clock_s = 0.5 * (bundle.bottom_s + bundle.top_s) if clock_s is None else clock_s
    return status(clock_s=clock_s, active=bundle.primary.name, remaining=bundle.primary.duration_s - clock_s, **options)


# ------------------------------------------------------------------------------------------------ the start at the close


def test_close_start_is_due_only_between_the_bottom_and_the_top_of_an_open_attempt():
    bundle = bundle_for(drop=True)
    timing = PlanTiming(assumed_s=0.0)
    on_pick = Executing(active=bundle.primary)
    assert fn.close_switch_time(lifting(bundle), on_pick, timing, bundle, opened(bundle)) is None  # before the close
    assert fn.close_switch_time(lifting(bundle), on_pick, timing, bundle, opened(bundle, "bottom", "top")) is None
    assert fn.close_switch_time(lifting(bundle), on_pick, timing, bundle,
                                replace(opened(bundle, "bottom"), result="fail")) is None  # a closed attempt
    assert fn.close_switch_time(lifting(bundle, pending=("x", 1.0)), on_pick, timing, bundle,
                                opened(bundle, "bottom")) is None  # a switch already pending
    assert fn.close_switch_time(lifting(bundle), on_pick, timing, None, opened(bundle, "bottom")) is None
    other = status(clock_s=0.1, active="ready-0")
    assert fn.close_switch_time(other, on_pick, timing, bundle, opened(bundle, "bottom")) is None  # not on its primary
    at_s, bottleneck = fn.close_switch_time(lifting(bundle), on_pick, timing, bundle, opened(bundle, "bottom"))
    assert at_s == pytest.approx(bundle.place_segment.release_end_s) and bottleneck == "arm"


def test_close_start_takes_the_plan_lead_on_the_place_clock_and_gives_up_past_the_place():
    bundle = bundle_for(drop=True)
    place = bundle.place_segment
    clock_s = 0.5 * (bundle.bottom_s + bundle.top_s)
    on_pick = Executing(active=bundle.primary)
    slow = PlanTiming(assumed_s=1.0)  # the plan outlasts the rest of the lift and the release: perception waits
    at_s, bottleneck = fn.close_switch_time(lifting(bundle), on_pick, slow, bundle, opened(bundle, "bottom"))
    assert at_s == pytest.approx(clock_s + 1.0 + 0.05 - bundle.top_s) and bottleneck == "perception"
    assert at_s > place.release_end_s
    too_slow = PlanTiming(assumed_s=50.0)
    assert fn.close_switch_time(lifting(bundle), on_pick, too_slow, bundle, opened(bundle, "bottom")) is None


def test_close_start_is_what_the_controller_commands_there_once_it_runs_the_place():
    """The oracle is robot_controllers' own JointTrajectoryController, switched from the primary to the place at the
    top as the reaction table does, then asked for the hand-over time."""
    controllers = pytest.importorskip("robot_controllers.controllers.joint_trajectory")
    bundle = bundle_for(drop=True)
    place = bundle.place_segment
    start = fn.start_at_the_close(lifting(bundle, now_s=20.0), Executing(active=bundle.primary), PlanTiming(),
                                  bundle, opened(bundle, "bottom"))
    assert start is not None and start.owner == place.name and start.at_s == pytest.approx(place.release_end_s)
    assert start.start_s == pytest.approx(20.0 + bundle.top_s - 0.5 * (bundle.bottom_s + bundle.top_s) + start.at_s)
    assert tuple(start.state.name) == JOINTS and start.stamp_s == 20.0

    controller = controllers.JointTrajectoryController(bundle.primary.trajectory)
    assert controller.submit(place.trajectory, at_s=bundle.top_s, name=place.name).accepted
    measured = np.zeros(2)
    while controller.active_name != place.name or controller.clock_s < 0.05:
        position = controller.predicted_state(controller.clock_s)[0]
        measured = np.array(position)
        controller.tick(JointState(name=JOINTS, position=measured, velocity=np.zeros(2)), DT)
    position, velocity, acceleration = controller.predicted_state(start.at_s)
    assert np.allclose(start.state.position, position, atol=1e-12)
    assert np.allclose(start.state.velocity, velocity, atol=1e-12)
    assert np.allclose(start.accel, acceleration, atol=1e-9)


def test_trajectory_state_at_holds_at_rest_from_the_end_on():
    bundle = bundle_for(drop=True)
    place = bundle.place_segment.trajectory
    position, velocity, acceleration = fn.trajectory_state_at(place, 99.0)
    assert np.array_equal(position, place.positions[-1]) and not velocity.any() and not acceleration.any()


# ------------------------------------------------------------------------------------------------ the stale start


def test_a_close_start_goes_stale_exactly_when_the_top_does_not_hand_its_place_over():
    bundle = bundle_for(drop=True)
    place = bundle.place_segment
    start = fn.start_at_the_close(lifting(bundle), Executing(active=bundle.primary), PlanTiming(), bundle,
                                  opened(bundle, "bottom"))
    nxt = bundle_for(drop=True, grasp=candidate("obj2"), start=start)
    assert nxt.valid_for.owner == place.name
    lifting_now = Executing(active=bundle.primary)
    assert not fn.start_gone(nxt, lifting_now, bundle, opened(bundle, "bottom"))  # the top is still ahead
    placing = Executing(active=place)
    assert not fn.start_gone(nxt, placing, bundle, opened(bundle, "bottom", "top"))  # held: the place runs
    assert not fn.start_gone(nxt, placing, bundle, replace(opened(bundle, "bottom", "top", "release"), result="success"))
    queued = Executing(active=bundle.primary, pending=place)
    assert not fn.start_gone(nxt, queued, bundle, opened(bundle, "bottom", "top"))  # the place handed over, queued
    missed = replace(opened(bundle, "bottom", "top"), result="fail")
    ready = fn.ready_segment(place.trajectory, "ready-x@top")
    assert fn.start_gone(nxt, Executing(active=ready), bundle, missed)  # a miss at the top: off to ready instead
    stranded = replace(opened(bundle, "bottom", "top"), result="stranded")
    assert fn.start_gone(nxt, lifting_now, bundle, stranded)  # held, but no place was handed over
    assert fn.start_gone(nxt, Executing(active=ready), None, None)
    from_rest = bundle_for(drop=True, grasp=candidate("obj3"), start=rest_start(owner=place.name))
    assert not fn.start_gone(from_rest, Executing(active=ready), bundle, missed)  # a start from rest never goes stale
    assert not fn.start_gone(None, Executing(active=ready), bundle, missed)


# ------------------------------------------------------------------------------------------------ the flown top


def flown(drop=True):
    """A pick whose top is mid-way through the release-free part of the motion: the arm is moving there."""
    grasp, start = candidate(), rest_start()
    motion = motion_for(grasp, start, drop=drop)
    stages = dict((name, (begin, end)) for name, begin, end in motion.stages)
    begin, end = stages["lift"]
    top_s = round((begin + 0.75 * (end - begin)) / 0.004) * 0.004  # on a sample, the arm still rising
    return grasp, start, replace(motion, top_s=top_s)


def test_a_flown_top_is_refused_without_the_switch_and_cut_with_a_stop_tail_with_it():
    grasp, start, motion = flown()
    bundle, result = fn.make_bundle(grasp, motion, start)
    assert bundle is None and result.failure is PlanFailure.TRAJECTORY_INFEASIBLE and result.stage == "lift"

    for flying in (fn.make_bundle(grasp, motion, start, fly_top=True), fn.make_bundle(grasp, replace(motion, fly_top=True), start)):
        bundle, result = flying
        assert result.ok and bundle is not None
        primary, place = bundle.primary.trajectory, bundle.place_segment.trajectory
        whole = motion.trajectory
        top_row = int(round(motion.top_s / 0.004))
        assert np.abs(whole.velocities[top_row]).max() > 0.1  # the motion really flies the top
        assert np.array_equal(primary.positions[: top_row + 1], whole.positions[: top_row + 1])  # bit for bit to the top
        assert np.all(primary.velocities[-1] == 0.0)  # the tail: still safe to finish with nobody watching
        assert primary.t[-1] == pytest.approx(motion.top_s + fn.FLY_TOP_TAIL_S, abs=1e-9)
        assert np.array_equal(place.positions[0], whole.positions[top_row])
        assert np.array_equal(place.velocities[0], whole.velocities[top_row])  # the place goes on at speed
        assert bundle.top_s == pytest.approx(motion.top_s)
        assert [(reaction.point, reaction.kind, reaction.at_s) for reaction in bundle.reactions] == [("top", "place", bundle.top_s)]
        assert bundle.place_segment.release_end_s == pytest.approx(motion.release_end_s - motion.top_s)


def test_a_top_at_rest_is_cut_the_same_with_the_switch_on():
    grasp, start = candidate(), rest_start()
    motion = motion_for(grasp, start, drop=True)
    off, _ = fn.make_bundle(grasp, motion, start)
    on, _ = fn.make_bundle(grasp, replace(motion, fly_top=True), start)
    for name in ("positions", "velocities", "accelerations"):
        assert np.array_equal(getattr(off.primary.trajectory, name), getattr(on.primary.trajectory, name))
        assert np.array_equal(getattr(off.place_segment.trajectory, name), getattr(on.place_segment.trajectory, name))


def test_planned_motion_flies_no_top_unless_its_cell_says_so():
    assert PlannedMotion.__dataclass_fields__["fly_top"].default is False


# ------------------------------------------------------------------------------------------------ the leaves


def test_the_leaves_wrap_the_rules():
    from test_pick_bt_leaves import tick, wiring

    bundle = bundle_for(drop=True)
    on_pick = Executing(active=bundle.primary)
    assert tick("StartAtTheClose", wiring(), jtc=lifting(bundle), executing=on_pick, plan_timing=PlanTiming(),
                attempt=bundle, outcome=opened(bundle)) == ("FAILURE", {})
    result, written = tick("StartAtTheClose", wiring(), jtc=lifting(bundle), executing=on_pick, plan_timing=PlanTiming(),
                           attempt=bundle, outcome=opened(bundle, "bottom"))
    assert result == "SUCCESS" and written["start"].owner == bundle.place_segment.name
    nxt = bundle_for(drop=True, grasp=candidate("obj2"), start=written["start"])
    missed = replace(opened(bundle, "bottom", "top"), result="fail")
    ready = Executing(active=fn.ready_segment(bundle.place_segment.trajectory, "ready-x@top"))
    assert tick("StartGone", wiring(), plan=nxt, executing=ready, attempt=bundle, outcome=missed) == ("SUCCESS", {})
    assert tick("StartGone", wiring(), plan=nxt, executing=on_pick, attempt=bundle,
                outcome=opened(bundle, "bottom")) == ("FAILURE", {})
    assert tick("StartGone", wiring(), executing=ready, attempt=bundle, outcome=missed) == ("FAILURE", {})


# ------------------------------------------------------------------------------------------------ the tree, switch on

# A planner slower than the place's run to the end of its release (1.2 s): the hand-over waits on the plan.
SLOW = {"latency_s": {"detect": 0.35, "generate_trajectory": 0.8, "plan_contingencies": 0.8}, "assumed_plan_s": 1.6}


def scenario(*, on: bool, tray=("a", "b", "c"), miss=None, cell=None, ticks=6000) -> dict:
    # max_picks 3: both runs end on the same count (the masked look can see the item in the hand, and the scripted
    # world lets a placed item be picked again; with the switch on or off alike)
    board = {"max_picks": 3, **({"overlap_lift": True} if on else {})}
    world = {"tray": list(tray), **({"miss": miss} if miss else {})}
    return {"tree": "PickLoopConcurrent", "ticks": ticks, "world": world, "cell": cell or SLOW, "blackboard": board}


@pytest.fixture(scope="module")
def tree_folder(tmp_path_factory):
    pytest.importorskip("robot_bt", reason="robot_bt loads and ticks the trees (robot_skills[bt])")
    from test_bt_subtree_scenarios import make_tree_folder

    return make_tree_folder(tmp_path_factory.mktemp("overlap_lift_trees"))


@pytest.fixture
def masked_camera(monkeypatch):
    """The scripted world's camera as pick20's: the arm's pixels are masked, so a photo may be taken while the arm
    flies to a grasp (`PlannedMotion.pick_view_clear_s`), as the five-bar sim does. Without it no proposals exist
    during a lift and there is nothing to plan at the close."""
    from test_bt_subtree_scenarios import World

    view_clear_time = World.view_clear_time

    def masked(self, motion):
        motion = view_clear_time(self, motion)
        return motion if isinstance(motion, ReadyMotion) else replace(motion, pick_view_clear_s=0.2)

    monkeypatch.setattr(World, "view_clear_time", masked)


def close_starts(run) -> list[int]:
    return [tick for tick, path, kind, answer, _ in run.leaf_log
            if run.leaf_ids.get(path) == "StartAtTheClose" and kind == "tick" and answer == "SUCCESS"]


def gone(run) -> list[int]:
    return [tick for tick, path, kind, answer, _ in run.leaf_log
            if run.leaf_ids.get(path) == "StartGone" and kind == "tick" and answer == "SUCCESS"]


def refusals(run) -> list:
    """Submits the controller refused, and primaries the tree itself refused to send (`submit_request`: a stale start
    is refused `owner_changed` before it reaches the controller)."""
    tree = [(tick, path) for tick, path, kind, answer, _ in run.leaf_log
            if run.leaf_ids.get(path) == "SubmitTrajectory" and "SubmitPrimary" in path and answer == "FAILURE"]
    return [submit for submit in run.controller.submits if submit[2] != "accepted"] + tree


def test_switch_off_never_ticks_a_close_leaf_and_on_plans_the_next_pick_while_the_arm_lifts(tree_folder, masked_camera):
    from test_bt_subtree_scenarios import check_always, run_scenario

    off = run_scenario(tree_folder, scenario(on=False))
    on = run_scenario(tree_folder, scenario(on=True))
    for run in (off, on):
        check_always(run)
        assert run.status == "SUCCESS" and len(run.world.placed) == 3 and not refusals(run)
    assert not close_starts(off) and not [p for _, p, *_ in off.leaf_log if off.leaf_ids.get(p) == "StartGone"]
    assert len(close_starts(on)) == 2  # picks 2 and 3: each planned from the place of the pick before it, at its close
    handed_over = {name: [at_s for segment, at_s, _ in run.controller.submits if segment.startswith("pick-")]
                   for name, run in (("off", off), ("on", on))}
    # the slow planner's wait moves into the lift: each next pick starts sooner on the place, by the lift it overlapped
    assert handed_over["off"][0] is None and handed_over["on"][0] is None
    assert all(late - early == pytest.approx(0.4) for late, early in zip(handed_over["off"][1:], handed_over["on"][1:])), handed_over
    assert len(on.statuses) < len(off.statuses), (len(on.statuses), len(off.statuses))


@pytest.mark.parametrize("max_attempts", [1, 2], ids=["ready_at_the_top", "regrasp_at_the_top"])
def test_a_miss_at_the_top_drops_the_stale_close_plan_and_the_run_picks_on(tree_folder, masked_camera, max_attempts):
    from test_bt_subtree_scenarios import check_always, run_scenario

    spec = scenario(on=True, miss={"a": ["top"]})
    spec["blackboard"]["max_attempts"] = max_attempts
    run = run_scenario(tree_folder, spec)
    check_always(run)
    assert run.status == "SUCCESS" and len(run.world.placed) == 3
    assert gone(run), "the plan made at a's close was never found stale"
    assert not refusals(run), refusals(run)  # the stale plan was never handed over (it would be refused owner_changed)
    history = run.board.get("history")
    assert history.failures == 1 and history.successes == 3


@pytest.mark.parametrize("every_n", [1, 5], ids=["N1", "N5"])
@pytest.mark.parametrize("miss", [None, {"b": ["top"]}], ids=["all_held", "b_missed_at_the_top"])
def test_the_two_loop_split_plans_at_the_close_too(tree_folder, masked_camera, every_n, miss):
    from test_two_loops_parity import run_split

    run = run_split(tree_folder, scenario(on=True, miss=miss), every_n=every_n)
    assert run.status == "SUCCESS" and len(run.world.placed) == 3
    assert not refusals(run), refusals(run)
    assert any(name.startswith("pick-") and at_s is not None for name, at_s, _ in run.controller.submits)
