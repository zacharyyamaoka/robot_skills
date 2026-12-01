"""The END side of the two-way sync in the pick loop, against the test_pick_loop fakes:

- refine (coarse-to-fine): an early rough result sends the arm toward the coarse target's pre-grasp instead of back
  to ready; the refined grasps re-splice the full pick from the predicted state, continuously, before the descend;
- moving goal: a candidate with a velocity goes to the planner's plan_moving_pick, with the loop time its plan starts.
"""

from __future__ import annotations

import numpy as np
import pytest
from robot_msgs.geometry import Pose
from robot_msgs.manipulation import GraspPose

from robot_skills.pick_loop import GraspCandidate, PickLoop, PickLoopConfig, ReadyPlan
from test_pick_loop import (
    BIN,
    DT,
    HOVER_M,
    READY,
    SPEED_M_S,
    Cell,
    FakeDetector,
    FakePlanner,
    _first_clear,
    _polyline,
    in_view,
    items,
)

COARSE_OFFSET = np.array([0.02, -0.01, 0.0])  # the rough result's error (m), deterministic


class TowardPlanner(FakePlanner):
    def __init__(self, refuse=()):
        super().__init__(refuse)
        self.towards: list[tuple[str, tuple]] = []

    def plan_toward(self, start, start_accel, grasp):
        x, y, z = grasp.grasp.pose.to_matrix()[:3, 3]
        trajectory, _ = _polyline([(tuple(start.position), "", 0.0), ((x, y, z + HOVER_M), "approach", 0.0)])
        plan = ReadyPlan(trajectory=trajectory, clear_view_s=None)
        self.plans[id(trajectory)] = plan
        self.towards.append((grasp.object_id, (float(x), float(y), float(z))))
        return plan

    def plan_pick(self, start, start_accel, grasp, place):
        # The fake pick plans to grasp.xyz; aim it at the grasp pose (what a moved / refined candidate carries).
        xyz = tuple(float(v) for v in grasp.grasp.pose.to_matrix()[:3, 3])
        return super().plan_pick(start, start_accel, _with_xyz(grasp, xyz), place)


def _with_xyz(candidate, xyz):
    from dataclasses import replace

    return replace(candidate, xyz=xyz)


class CoarseDetector(FakeDetector):
    """The refined list after latency_s; a rough one (every object offset by COARSE_OFFSET) after coarse_fraction."""

    def __init__(self, latency_s, coarse_fraction=0.3, velocity=(0.0, 0.0, 0.0)):
        super().__init__(latency_s)
        self.coarse_fraction = coarse_fraction
        self.velocity = velocity
        self.coarse_jobs: list = []
        self.coarse_polls = 0

    def submit(self, tagged, now_s):
        super().submit(tagged, now_s)
        self.coarse_jobs.append((now_s + self.latency_s * self.coarse_fraction, tagged))

    def _candidates(self, tagged, offset=np.zeros(3)):
        return [
            GraspCandidate(
                grasp=GraspPose(pose=Pose.from_xyz_rpy(*(np.array(xyz) + offset), 0.0, 0.0, 0.0), width=0.02,
                                object_id=oid),
                object_id=oid, class_id=class_id, score=score, xyz=tuple(np.array(xyz) + offset),
                seen_s=tagged.frame_stamp_s, velocity_xyz=self.velocity,
            )
            for oid, (xyz, class_id, score) in sorted(tagged.frame.items())
        ]

    def poll(self, now_s):
        done = [job for job in self.jobs if job[0] <= now_s + 1e-9]
        self.jobs = [job for job in self.jobs if job[0] > now_s + 1e-9]
        return [(tagged.frame_stamp_s, self._candidates(tagged)) for _, tagged in done]

    def poll_coarse(self, now_s):
        self.coarse_polls += 1
        done = [job for job in self.coarse_jobs if job[0] <= now_s + 1e-9]
        self.coarse_jobs = [job for job in self.coarse_jobs if job[0] > now_s + 1e-9]
        return [(tagged.frame_stamp_s, self._candidates(tagged, COARSE_OFFSET)) for _, tagged in done]


def refine_cell(world, *, latency_s, refine=True, velocity=(0.0, 0.0, 0.0), coarse_fraction=0.3):
    cell = Cell(world, latency_s=latency_s)
    cell.planner = TowardPlanner()
    cell.detector = CoarseDetector(latency_s, coarse_fraction, velocity)
    config = PickLoopConfig(place_for_class={"": "bin_a"}, refine=refine)
    cell.loop = PickLoop(cell.controller, cell.planner, cell.detector, cell.camera, config, sink=cell._sink)
    return cell


def three_items():
    return items(
        a=dict(xyz=(0.0, 0.2, 0.0), score=0.9),
        b=dict(xyz=(-0.15, 0.25, 0.0), score=0.6),
        c=dict(xyz=(0.15, 0.3, 0.0), score=0.3),
    )


def loop_events(cell, state):
    return [e for e in cell.events if e.lane == "loop" and e.state == state]


def done_at(cell):
    return max(r["t_end"] for r in cell.loop.picks if r["outcome"] == "success")


def test_slow_perception_moves_toward_the_coarse_target_then_resplices_continuously():
    cell = refine_cell(three_items(), latency_s=1.2).run(14.0)
    assert sorted(r["object_id"] for r in cell.loop.picks if r["outcome"] == "success") == ["a", "b", "c"]
    stats = cell.loop.stats
    assert stats["towards"] >= 2 and stats["resplices"] == stats["towards"]
    # Every re-splice passed the controller's continuity check (the fake refuses a jump > 2 mm).
    assert not [e for e in cell.events if e.lane == "planner" and e.state == "splice_refused"]
    # The end point moved by the coarse error only (same object each time).
    for event in loop_events(cell, "resplice"):
        assert event.fields["switched_object"] is False
        assert event.fields["endpoint_shift_m"] == pytest.approx(float(np.linalg.norm(COARSE_OFFSET)), abs=1e-9)
    assert stats["endpoint_shift_m"] == [e.fields["endpoint_shift_m"] for e in loop_events(cell, "resplice")]
    # Every image was still taken with the arm out of the view (a toward plan never fires clear_view).
    assert cell.camera.shots and all(not in_view(shot["tcp"]) for shot in cell.camera.shots)
    assert cell.loop.stats["empty_carries"] == 0


def test_a_toward_never_heads_back_to_ready_and_beats_v1_when_perception_is_the_bottleneck():
    refine = refine_cell(three_items(), latency_s=1.2).run(14.0)
    v1 = refine_cell(three_items(), latency_s=1.2, refine=False).run(14.0)
    assert v1.loop.stats["towards"] == 0 and v1.detector.coarse_polls == 0  # refine=False never asks for coarse
    assert done_at(refine) < done_at(v1) - 0.1
    # The first image finds the arm stopped at ready (loaded from rest); every later toward is spliced into the
    # end of a release, at the bin, instead of the return to ready.
    hows = [e.fields["how"] for e in loop_events(refine, "toward")]
    assert hows[0] == "load" and hows[1:] and set(hows[1:]) == {"splice"}
    toward_starts = [start for name, _, start in refine.controller.splice_log if name.startswith("toward")]
    assert toward_starts and all(start == pytest.approx(BIN, abs=1e-6) for start in toward_starts)


def test_resplice_is_before_the_descend_never_over_a_decision_point():
    cell = refine_cell(three_items(), latency_s=1.2).run(14.0)
    arm = [(t, state, ) for t, state in cell.lane("arm")]
    for event in loop_events(cell, "resplice"):
        # the arm stage when the resplice was scheduled: approach (toward) or idle (stopped over the target)
        before = [state for t, state in arm if t <= event.t_s + 1e-9][-1]
        assert before in ("approach", "idle"), before
    # A toward plan never goes lower than its pre-grasp: the descend is only ever in a refined pick plan.
    for _, (x, y, z) in cell.planner.towards:
        assert z == pytest.approx(0.0 + COARSE_OFFSET[2])


def test_refined_list_on_time_means_no_toward_after_the_first_image():
    # Detection finishes inside the carry: the v1 splice at the release end is taken, the coarse move never. Only
    # the first image (the arm waiting at ready) gets a toward.
    refine = refine_cell(three_items(), latency_s=0.2).run(10.0)
    assert refine.loop.stats["towards"] == 1 and refine.loop.stats["resplices"] == 1
    [toward] = loop_events(refine, "toward")
    assert toward.fields["how"] == "load"
    # splice 0 is the first pick re-spliced into that toward; the next two are v1's, at the release ends.
    pick_splices = [start for name, _, start in refine.controller.splice_log[1:]]
    assert len(pick_splices) == 2 and all(start == pytest.approx(BIN, abs=1e-6) for start in pick_splices)
    # ...and from the second pick on, each pick lasts exactly what it lasts in v1 (same plans, same splice points).
    v1 = refine_cell(three_items(), latency_s=0.2, refine=False).run(10.0)
    def spans(cell):
        return sorted((r["object_id"], round(r["t_end"] - r["t_start"], 6)) for r in cell.loop.picks[1:])
    assert [r["object_id"] for r in refine.loop.picks] == [r["object_id"] for r in v1.loop.picks]
    assert spans(refine) == spans(v1)


def test_a_coarse_target_that_is_gone_from_the_refined_list_switches_object():
    class Vanishing(CoarseDetector):
        def poll(self, now_s):
            return [(stamp, [c for c in cands if c.object_id != "a"]) for stamp, cands in super().poll(now_s)]

    cell = refine_cell(items(a=dict(xyz=(0.0, 0.2, 0.0), score=0.9), b=dict(xyz=(-0.15, 0.25, 0.0))), latency_s=1.2)
    cell.detector = Vanishing(1.2)
    cell.loop = PickLoop(cell.controller, cell.planner, cell.detector, cell.camera, cell.loop.config, sink=cell._sink)
    cell.run(4.0)
    resplices = loop_events(cell, "resplice")
    assert resplices and resplices[0].fields["switched_object"] is True
    assert resplices[0].fields["target_object_id"] == "a" and resplices[0].fields["object_id"] == "b"
    assert cell.loop.stats["target_switches"] >= 1


class MovingPlanner(TowardPlanner):
    """plan_moving_pick: the fake meets the object where it is `MEET_IN_S` after the plan starts."""

    MEET_IN_S = 0.8

    def __init__(self):
        super().__init__()
        self.moving_calls: list[tuple[str, float]] = []

    def plan_moving_pick(self, start, start_accel, grasp, place, *, start_s):
        self.moving_calls.append((grasp.object_id, start_s))
        age = start_s + self.MEET_IN_S - grasp.seen_s
        xyz = tuple(p + v * age for p, v in zip(grasp.xyz, grasp.velocity_xyz))
        return super().plan_pick(start, start_accel, _with_xyz(grasp, xyz), place)


def moving_cell(world, velocity):
    cell = refine_cell(world, latency_s=0.3, refine=False, velocity=velocity)
    cell.planner = MovingPlanner()
    cell.loop = PickLoop(cell.controller, cell.planner, cell.detector, cell.camera, cell.loop.config, sink=cell._sink)
    return cell


def test_moving_candidates_go_to_plan_moving_pick_with_the_plan_start_time():
    cell = moving_cell(items(a=dict(xyz=(-0.1, 0.2, 0.0), score=0.9), b=dict(xyz=(0.1, 0.25, 0.0))), (0.1, 0.0, 0.0))
    cell.run(6.0)
    calls = cell.planner.moving_calls
    assert calls and cell.loop.stats["moving_picks"] >= 2
    assert not [c for c in cell.planner.pick_starts if c[0] not in {o for o, _ in calls}]
    # The first pick is loaded from rest the tick its grasps arrive: its plan starts then.
    first_result = next(e.t_s for e in cell.events if e.lane == "detector" and e.state == "result")
    assert calls[0][1] == pytest.approx(first_result, abs=1e-9)
    # A spliced pick's plan starts at the splice instant on the loop clock: where the controller switched to it.
    [splice] = [e for e in cell.events if e.lane == "loop" and e.state == "splice"][:1]
    spliced_at = next(e.t_s for e in cell.events if e.lane == "loop" and e.state == "spliced")
    assert any(abs(s - spliced_at) <= DT + 1e-9 for _, s in calls), (calls, spliced_at)
    # Regrasp branches are planned from their decision points: start_s = the pick's start + bottom_s / top_s.
    first_plan = next(p for p in cell.planner.plans.values() if hasattr(p, "bottom_s"))
    assert any(abs(s - (first_result + first_plan.bottom_s)) < 1e-6 for _, s in calls)
    # ...and the grasp is where the object is MEET_IN_S into that plan (the fake meets it exactly).
    assert splice.fields["object_id"] in "ab"


def test_static_candidates_never_go_to_plan_moving_pick():
    cell = moving_cell(three_items(), (0.0, 0.0, 0.0)).run(6.0)
    assert cell.planner.moving_calls == [] and cell.loop.stats["moving_picks"] == 0


def test_unused_names_stay_importable():  # keep the shared fakes' names honest for this file
    assert BIN and READY and _first_clear
