"""select_grasps (the one pure grasp-policy function) and rank(), its thin wrapper.

The golden test holds rank() to the output the pre-refactor rank() wrote (tests/grasp_rank_cases.py's WHY); the rest
pin select_grasps' contract: every proposal back, ranked, each with its terms, total, verdict and (check_grasp_ik on)
the IK answer for that one grasp pose.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from grasp_rank_cases import cases, rows_json
from robot_skills.pick_loop.grasp_rank import rank

GOLDEN = Path(__file__).parent / "data" / "grasp_rank_golden.json"


def _run_cases() -> dict:
    out = {}
    for name, inputs, context, weights, calls in cases():
        rows = rank(inputs, context, weights)
        out[name] = {"rows": rows_json(rows, inputs), "calls": {key: list(value) for key, value in calls.items()}}
    return out


def test_rank_output_is_the_golden_one():
    got = _run_cases()
    if os.environ.get("GRASP_RANK_GOLDEN_WRITE"):
        GOLDEN.write_text(json.dumps(got, indent=1) + "\n")
    want = json.loads(GOLDEN.read_text())
    assert got.keys() == want.keys()
    for name in want:
        assert got[name]["calls"] == want[name]["calls"], name
        assert len(got[name]["rows"]) == len(want[name]["rows"]), name
        for g, w in zip(got[name]["rows"], want[name]["rows"], strict=True):
            assert (g["input"], g["object_id"], g["rejected"]) == (w["input"], w["object_id"], w["rejected"]), name
            assert g["total"] == w["total"], name  # bit for bit: the same floating-point operations in the same order
            assert g["terms"] == w["terms"], name


# ---------------------------------------------------------------------------------------------------- select_grasps' contract

import math  # noqa: E402

from robot_msgs.geometry import Pose  # noqa: E402
from robot_msgs.manipulation import GraspPose  # noqa: E402

from robot_skills.pick_loop.grasp_select import (  # noqa: E402
    FailedAttempt,
    GraspCandidate,
    GraspScene,
    IkFailure,
    IkResult,
    RobotState,
    SelectParams,
    select_grasps,
)
from robot_skills.pick_loop.grasp_rank import RankContext  # noqa: E402


def proposal(object_id, xyz=(0.0, 0.0, 0.0), yaw=0.0, **fields):
    grasp = GraspPose(pose=Pose.from_xyz_rpy(*xyz, 0.0, 0.0, yaw), width=0.03, object_id=object_id)
    values = {"class_id": "item", "score": 0.5, "seen_s": 0.0}
    values.update(fields)
    return GraspCandidate(grasp=grasp, object_id=object_id, xyz=xyz, **values)


class XReach:
    """A stand-in robot: reaches x < 0.3; its wrist turns yaw in [-100, 100] deg only. Records every pose asked."""

    def __init__(self):
        self.asked = []

    def ik(self, pose, *, seed=None):
        self.asked.append(pose)
        x, _, _ = pose.position
        yaw = math.atan2(*pose.to_matrix()[1::-1, 0])
        if x >= 0.3:
            return IkResult(ok=False, failure=IkFailure.OUT_OF_REACH, detail=f"x {x:.2f} m past 0.30 m")
        if abs(yaw) > math.radians(100.0):
            return IkResult(ok=False, failure=IkFailure.WRIST_YAW_WRAP, detail=f"W3 {math.degrees(yaw):.0f} deg")
        return IkResult(ok=True, joints=(x, yaw), joint_names=("x", "w3"))


STATE = RobotState(now_s=1.0, tcp_xyz=(0.0, 0.0, 0.3), joints=(0.0, 0.0))


def test_every_proposal_comes_back_ranked_with_one_chosen():
    props = [proposal("a", (0.1, 0.0, 0.0), score=0.9), proposal("b", (0.2, 0.0, 0.0), score=0.4),
             proposal("far", (0.5, 0.0, 0.0), score=1.0)]
    verdicts = select_grasps(props, STATE, XReach())
    assert [v.rank for v in verdicts] == [0, 1, 2]
    assert sorted(v.candidate.object_id for v in verdicts) == ["a", "b", "far"]
    assert [v.verdict for v in verdicts] == ["chosen", "eligible", "rejected"]
    best, _, far = verdicts
    assert best.candidate.object_id == "a" and best.detector_score == 0.9
    assert best.total == pytest.approx(sum(best.terms.values()))
    assert set(best.terms) == set(best.raw_terms) and best.terms["quality"] == pytest.approx(0.9)
    assert far.reject_kind == "ik" and far.ik.failure is IkFailure.OUT_OF_REACH
    assert "out of reach" in far.rejected and "past 0.30 m" in far.rejected


def test_ik_result_rides_on_every_verdict_and_off_means_no_ik():
    props = [proposal("a", (0.1, 0.0, 0.0)), proposal("far", (0.5, 0.0, 0.0))]
    kin = XReach()
    on = select_grasps(props, STATE, kin)
    assert all(v.ik is not None for v in on) and on[0].ik.joints == pytest.approx((0.1, 0.0))
    kin.asked.clear()
    off = select_grasps(props, STATE, kin, params=SelectParams(check_grasp_ik=False))
    assert kin.asked == [] and all(v.ik is None and v.rejected is None for v in off)
    assert select_grasps(props, STATE, None, params=SelectParams(check_grasp_ik=False))  # no robot needed with IK off
    with pytest.raises(ValueError):
        select_grasps(props, STATE, None)


def test_the_jaw_symmetric_twin_rescues_a_wrist_wrap_unless_asymmetric():
    props = [proposal("turned", (0.1, 0.0, 0.0), yaw=math.radians(150.0))]
    sym = select_grasps(props, STATE, XReach())
    assert sym[0].chosen and sym[0].ik.ok and sym[0].ik.flipped
    assert sym[0].ik.joints[1] == pytest.approx(math.radians(-30.0))
    asym = select_grasps(props, STATE, XReach(), params=SelectParams(symmetric_jaws=False))
    assert asym[0].verdict == "rejected" and asym[0].ik.failure is IkFailure.WRIST_YAW_WRAP


def test_both_orientations_failing_reports_the_proposed_pose_and_the_twin():
    props = [proposal("far", (0.6, 0.0, 0.0), yaw=math.radians(150.0))]
    verdict = select_grasps(props, STATE, XReach())[0]
    assert verdict.ik.failure is IkFailure.OUT_OF_REACH and not verdict.ik.flipped
    assert "yaw + 180 deg" in verdict.ik.detail


def test_min_gap_rejects_the_item_in_hand():
    props = [proposal("here", (0.05, 0.0, 0.0)), proposal("there", (0.25, 0.0, 0.0))]
    verdicts = select_grasps(props, STATE, XReach(), params=SelectParams(min_gap_m=0.12))
    by = {v.candidate.object_id: v for v in verdicts}
    assert by["here"].reject_kind == "near_start" and by["there"].chosen


def test_same_inputs_same_verdicts_and_nothing_kept():
    props = [proposal(f"o{i}", (0.03 * i, 0.01 * i, 0.0), score=0.1 * i, height_m=0.01 * i) for i in range(8)]
    scene = GraspScene(failed=(FailedAttempt((0.06, 0.02, 0.0), "o2", 0.5),), attempts_by_object={"o3": 1})
    first = select_grasps(props, STATE, XReach(), scene, SelectParams(choose=2))
    again = select_grasps(list(reversed(props)), STATE, XReach(), scene, SelectParams(choose=2))
    assert [(v.candidate.object_id, v.total, v.verdict) for v in first] == [(v.candidate.object_id, v.total, v.verdict) for v in again]
    assert sum(v.chosen for v in first) == 2


def test_a_kinematics_that_says_what_reachable_said_ranks_like_rank():
    """select_grasps with IK as the reach check == rank() with reachable(): same order, totals and terms."""
    _, inputs, context, weights, _ = next(case for case in cases() if case[0] == "belt_everything")

    class Same:
        def ik(self, pose, *, seed=None):
            ok = pose.position.x < 0.25
            return IkResult(ok=ok, failure=None if ok else IkFailure.OUT_OF_REACH)

    # the reach stand-in reads the object centre; these proposals' grasp poses sit at it, drift and all (static here)
    static = [GraspCandidate(**{**c.__dict__, "velocity_xyz": (0.0, 0.0, 0.0)}) for c in inputs]
    plain = RankContext(now_s=context.now_s, tcp_xyz=context.tcp_xyz, allowed_classes=context.allowed_classes,
                        class_priority=context.class_priority, failed=context.failed, attempts_by_object=context.attempts_by_object,
                        reachable=lambda c: c.xyz[0] < 0.25, downstream_axis=context.downstream_axis)
    old = rank(static, plain, weights)
    new = select_grasps(static, RobotState(now_s=context.now_s, tcp_xyz=context.tcp_xyz), Same(),
                        GraspScene(failed=context.failed, attempts_by_object=context.attempts_by_object,
                                   downstream_axis=context.downstream_axis),
                        SelectParams(weights=weights, allowed_classes=context.allowed_classes, class_priority=context.class_priority,
                                     symmetric_jaws=False))
    assert [r.candidate.object_id for r in old] == [v.candidate.object_id for v in new]
    assert [r.total for r in old] == [v.total for v in new]
    assert [r.rejected is None for r in old] == [v.rejected is None for v in new]


# ---------------------------------------------------------------------------------------------------- refused plans fed back
# WHY (coordinator, 2026-12-05: pick_loop_agent bd55452, the UR5e on select_grasps stalled on seed 5 with 4,448 identical
# "claw under scene top [transit]" refusals): the function keeps nothing, so a grasp whose plan the trajectory step refused
# came back first on every look. The refusal is now an INPUT (GraspScene.refused) and a matching proposal is rejected.

from robot_skills.pick_loop.grasp_select import RefusedPlan, grasp_yaw  # noqa: E402


def _loop(looks: int, feed_back: bool) -> list[str]:
    """A stand-in loop: each look ranks the same two proposals; the planner refuses A's path every time."""
    props = [proposal("A", (0.20, 0.0, 0.0), score=0.9), proposal("B", (0.10, 0.0, 0.0), score=0.5)]
    refused, chosen = [], []
    for k in range(looks):
        now = 1.0 + 0.2 * k
        verdicts = select_grasps(props, RobotState(now_s=now, tcp_xyz=(0.0, 0.0, 0.3)), XReach(),
                                 GraspScene(refused=tuple(refused) if feed_back else ()))
        best = next(v for v in verdicts if v.chosen).candidate
        chosen.append(best.object_id)
        if best.object_id == "A":  # the trajectory step refuses A's transit, every time
            refused.append(RefusedPlan(xyz=best.xyz, t_s=now, reason="collision: claw under scene top [transit]",
                                       yaw_rad=grasp_yaw(best.grasp.pose)))
    return chosen


def test_a_refused_plan_fed_back_lets_the_next_best_grasp_win():
    assert _loop(6, feed_back=False) == ["A"] * 6  # the stall, reproduced
    assert _loop(6, feed_back=True) == ["A", "B", "B", "B", "B", "B"]


def test_a_refusal_rejects_by_place_and_yaw_and_expires():
    props = [proposal("A", (0.20, 0.0, 0.0), score=0.9), proposal("B", (0.10, 0.0, 0.0), score=0.5)]
    state = RobotState(now_s=5.0, tcp_xyz=(0.0, 0.0, 0.3))
    near = RefusedPlan(xyz=(0.205, 0.0, 0.0), t_s=4.0, reason="collision [transit]", yaw_rad=math.pi)  # same jaw line (mod 180 deg)
    by = {v.candidate.object_id: v for v in select_grasps(props, state, XReach(), GraspScene(refused=(near,)))}
    assert by["A"].reject_kind == "refused" and "collision [transit]" in by["A"].rejected and by["B"].chosen
    turned = RefusedPlan(xyz=(0.20, 0.0, 0.0), t_s=4.0, yaw_rad=math.radians(90.0))  # another jaw line may plan
    old = RefusedPlan(xyz=(0.20, 0.0, 0.0), t_s=5.0 - SelectParams().refused_memory_s - 0.1)
    for refusal in (turned, old):
        verdicts = select_grasps(props, state, XReach(), GraspScene(refused=(refusal,)))
        assert verdicts[0].candidate.object_id == "A" and verdicts[0].chosen
    anyyaw = RefusedPlan(xyz=(0.20, 0.0, 0.0), t_s=4.0)  # yaw_rad None: every yaw at that spot
    assert select_grasps(props, state, XReach(), GraspScene(refused=(anyyaw,)))[0].candidate.object_id == "B"
