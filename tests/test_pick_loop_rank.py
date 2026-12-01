"""Grasp rerank (pick loop v1, contract C3 `grasp_rank`): every DESIGN.md term and hard filter.

Each term is tested by changing one candidate attribute and checking the ordering and the weighted
term value it produces; the filters by their logged reason; the whole by order-independence.
"""

from __future__ import annotations

import dataclasses
import math
import random

import pytest
from robot_msgs.geometry import Pose
from robot_msgs.manipulation import GraspPose

from robot_skills.pick_loop import FailedAttempt, GraspCandidate, RankContext, RankWeights, rank

TERM_KEYS = {
    "quality", "class_priority", "fifo", "top", "travel", "near_failure",
    "same_object", "staleness", "crowding", "time_margin",
}


def candidate(object_id, xyz=(0.0, 0.0, 0.0), **fields):
    grasp = GraspPose(pose=Pose.from_xyz_rpy(*xyz, 0.0, 0.0, 0.0), width=0.02, object_id=object_id)
    values = {"class_id": "bottle", "score": 0.5, "seen_s": 0.0}
    values.update(fields)
    return GraspCandidate(grasp=grasp, object_id=object_id, xyz=xyz, **values)


def order(rows):
    return [row.candidate.object_id for row in rows]


def by_id(rows):
    return {row.candidate.object_id: row for row in rows}


CONTEXT = RankContext(now_s=0.0, tcp_xyz=(0.0, 0.0, 0.0))


def only(term: str, value: float = 1.0) -> RankWeights:
    """Weights with every term off except `term` (so one term decides the order)."""
    zeros = {f.name: 0.0 for f in dataclasses.fields(RankWeights) if f.name not in ("near_failure_sigma_m", "time_margin_cap_s")}
    zeros[term] = value
    return RankWeights(**zeros)


def test_every_row_reports_all_weighted_terms_and_their_sum():
    rows = rank([candidate("a", score=0.8), candidate("b", (0.1, 0.0, 0.0))], CONTEXT)
    for row in rows:
        assert set(row.terms) == TERM_KEYS
        assert row.total == pytest.approx(sum(row.terms.values()))
        for value in row.terms.values():
            assert -1.0 - 1e-9 <= value <= 1.0 + 1e-9  # default weights are all <= 1


def test_quality_prefers_the_detector_score():
    rows = rank([candidate("low", score=0.2), candidate("high", score=0.9)], CONTEXT, only("quality"))
    assert order(rows) == ["high", "low"]
    assert by_id(rows)["high"].terms["quality"] == pytest.approx(0.9)


def test_class_priority_is_normalised_by_the_best_class():
    context = dataclasses.replace(CONTEXT, class_priority={"can": 4.0, "bottle": 1.0})
    rows = rank([candidate("b"), candidate("c", class_id="can")], context, only("class_priority"))
    assert order(rows) == ["c", "b"]
    assert by_id(rows)["c"].terms["class_priority"] == pytest.approx(1.0)
    assert by_id(rows)["b"].terms["class_priority"] == pytest.approx(0.25)


def test_fifo_prefers_the_item_furthest_downstream():
    context = dataclasses.replace(CONTEXT, downstream_axis=(0.0, 2.0, 0.0))  # not unit: normalised inside
    rows = rank([candidate("up", (0.0, -0.2, 0.0)), candidate("down", (0.0, 0.3, 0.0))], context, only("fifo"))
    assert order(rows) == ["down", "up"]
    assert by_id(rows)["down"].terms["fifo"] == pytest.approx(1.0)
    assert by_id(rows)["up"].terms["fifo"] == pytest.approx(0.0)


def test_top_of_pile_prefers_the_highest_item():
    rows = rank([candidate("under", height_m=0.02), candidate("over", height_m=0.10)], CONTEXT, only("top"))
    assert order(rows) == ["over", "under"]


def test_travel_prefers_short_moves_and_is_bounded():
    context = dataclasses.replace(CONTEXT, tcp_xyz=(0.5, 0.0, 0.0))
    rows = rank([candidate("far", (-0.5, 0.0, 0.0)), candidate("near", (0.4, 0.0, 0.0))], context, only("travel"))
    assert order(rows) == ["near", "far"]
    assert by_id(rows)["far"].terms["travel"] == pytest.approx(-1.0)
    assert -1.0 <= by_id(rows)["near"].terms["travel"] < 0.0


def test_near_failure_penalises_neighbours_of_the_last_miss_with_a_gaussian():
    weights = only("near_failure")
    context = dataclasses.replace(CONTEXT, failed=(FailedAttempt(xyz=(0.0, 0.0, 0.0), object_id="x", t_s=0.0),))
    sigma = weights.near_failure_sigma_m
    rows = by_id(rank([candidate("at", (0.0, 0.0, 0.0)), candidate("sigma", (sigma, 0.0, 0.0)), candidate("far", (1.0, 0.0, 0.0))], context, weights))
    assert rows["at"].terms["near_failure"] == pytest.approx(-1.0)
    assert rows["sigma"].terms["near_failure"] == pytest.approx(-math.exp(-0.5))
    assert rows["far"].terms["near_failure"] == pytest.approx(0.0, abs=1e-6)


def test_same_object_penalty_grows_with_attempts_and_saturates():
    context = dataclasses.replace(CONTEXT, attempts_by_object={"once": 1, "thrice": 3})
    rows = rank([candidate("thrice"), candidate("once"), candidate("fresh")], context, only("same_object"))
    assert order(rows) == ["fresh", "once", "thrice"]
    assert -1.0 <= by_id(rows)["thrice"].terms["same_object"] < by_id(rows)["once"].terms["same_object"] < 0.0


def test_staleness_grows_with_image_age_and_belt_speed():
    context = dataclasses.replace(CONTEXT, now_s=1.0)
    rows = rank(
        [
            candidate("fresh", seen_s=1.0),
            candidate("old", seen_s=0.0),
            candidate("old_moving", seen_s=0.0, velocity_xyz=(0.2, 0.0, 0.0)),
        ],
        context,
        only("staleness"),
    )
    assert order(rows) == ["fresh", "old", "old_moving"]
    assert by_id(rows)["fresh"].terms["staleness"] == pytest.approx(0.0)
    assert -1.0 <= by_id(rows)["old_moving"].terms["staleness"] < by_id(rows)["old"].terms["staleness"] < 0.0


def test_crowding_penalises_neighbours_inside_the_jaws():
    rows = rank([candidate("crowded", neighbours_in_jaws=2), candidate("alone")], CONTEXT, only("crowding"))
    assert order(rows) == ["alone", "crowded"]
    assert -1.0 <= by_id(rows)["crowded"].terms["crowding"] < 0.0


def belt(**fields):
    return dataclasses.replace(CONTEXT, exit_coordinate_m=1.0, arm_eta_s=lambda c: 1.0, **fields)


def test_time_margin_prefers_comfortable_margins_and_caps_them():
    weights = only("time_margin")
    rows = by_id(
        rank(
            [
                candidate("tight", (0.6, 0.0, 0.0), velocity_xyz=(0.2, 0.0, 0.0)),  # 2.0 s to exit, 1.0 s margin
                candidate("easy", (0.0, 0.0, 0.0), velocity_xyz=(0.2, 0.0, 0.0)),  # 5.0 s to exit, capped
            ],
            belt(),
            weights,
        )
    )
    assert rows["tight"].terms["time_margin"] == pytest.approx(1.0 / weights.time_margin_cap_s)
    assert rows["easy"].terms["time_margin"] == pytest.approx(1.0)


def test_time_margin_is_neutral_on_a_static_scene():
    rows = rank([candidate("a"), candidate("b", velocity_xyz=(0.2, 0.0, 0.0))], CONTEXT, only("time_margin"))
    assert all(row.terms["time_margin"] == 0.0 for row in rows)


def test_hard_filters_reject_with_reasons_and_sort_last():
    context = belt(
        allowed_classes=frozenset({"bottle"}),
        reachable=lambda c: c.object_id != "unreachable",
    )
    rows = rank(
        [
            candidate("wrong", class_id="glove", score=1.0),
            candidate("unreachable", score=1.0),
            candidate("leaving", (0.95, 0.0, 0.0), score=1.0, velocity_xyz=(0.5, 0.0, 0.0)),  # 0.1 s to exit < 1.0 s eta
            candidate("ok", score=0.1),
        ],
        context,
    )
    assert order(rows)[0] == "ok" and rows[0].rejected is None
    reasons = {row.candidate.object_id: row.rejected for row in rows[1:]}
    assert "class" in reasons["wrong"]
    assert "unreachable" in reasons["unreachable"]
    assert "leave" in reasons["leaving"]


def test_belt_items_are_judged_where_they_are_now_not_where_they_were_seen():
    context = belt(now_s=1.0)
    # Seen at 0.85 m, moving 0.2 m/s, 1 s ago: now at 1.05 m, past the exit.
    rows = rank([candidate("gone", (0.85, 0.0, 0.0), velocity_xyz=(0.2, 0.0, 0.0))], context)
    assert rows[0].rejected is not None


def test_ranking_is_deterministic_with_ties_broken_by_object_id():
    candidates = [candidate(name) for name in ("d", "b", "a", "c")]
    first = order(rank(candidates, CONTEXT))
    assert first == ["a", "b", "c", "d"]
    shuffled = candidates[:]
    random.Random(4).shuffle(shuffled)
    assert order(rank(shuffled, CONTEXT)) == first


def test_empty_input_gives_empty_ranking():
    assert rank([], CONTEXT) == []
