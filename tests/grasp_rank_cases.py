"""Seeded grasp-rank cases for the frozen-output test (tests/test_grasp_select.py).

WHY frozen JSON (2026-12-05, select_grasps): `rank()` became a thin wrapper over `select_grasps`; its output on these
cases was written by the PRE-refactor rank() (robot_skills 9b9110a) to tests/data/grasp_rank_golden.json, so the
wrapper has to reproduce the old floats, order, reasons and callback calls exactly. Regenerate only on purpose:
    GRASP_RANK_GOLDEN_WRITE=1 uv run pytest tests/test_grasp_select.py -k golden
"""

from __future__ import annotations

import math
import random

from robot_msgs.geometry import Pose
from robot_msgs.manipulation import GraspPose

from robot_skills.pick_loop.grasp_rank import FailedAttempt, GraspCandidate, RankContext, RankWeights

CLASSES = ("bottle", "can", "vial", "cup")


def candidates(seed: int, count: int, *, moving: bool = False) -> list[GraspCandidate]:
    rng = random.Random(seed)
    out = []
    for index in range(count):
        xyz = (rng.uniform(-0.3, 0.5), rng.uniform(-0.3, 0.3), rng.uniform(0.0, 0.05))
        yaw = rng.uniform(-math.pi, math.pi)
        object_id = f"o{index % max(1, count - 3)}"  # a few objects carry two grasps (ties on object_id)
        grasp = GraspPose(pose=Pose.from_xyz_rpy(*xyz, 0.0, 0.0, yaw), width=rng.uniform(0.01, 0.06), object_id=object_id)
        velocity = (rng.uniform(0.0, 0.2), rng.uniform(-0.01, 0.01), 0.0) if moving else (0.0, 0.0, 0.0)
        out.append(GraspCandidate(grasp=grasp, object_id=object_id, class_id=CLASSES[index % len(CLASSES)],
                                  score=round(rng.uniform(-0.2, 1.2), 3), xyz=xyz, seen_s=rng.uniform(0.0, 1.0),
                                  height_m=rng.uniform(0.0, 0.08), velocity_xyz=velocity, neighbours_in_jaws=rng.randint(0, 5)))
    return out


def reachable_by_x(limit: float):
    """A deterministic reach stand-in: x under ``limit``; records every call (the wrapper must ask the same ones)."""
    calls: list[str] = []

    def reachable(candidate: GraspCandidate) -> bool:
        calls.append(candidate.object_id)
        return candidate.xyz[0] < limit

    return reachable, calls


def eta_by_distance(speed: float):
    calls: list[str] = []

    def eta(candidate: GraspCandidate) -> float:
        calls.append(candidate.object_id)
        return math.dist(candidate.xyz, (0.0, 0.0, 0.3)) / speed

    return eta, calls


def cases():
    """(name, candidates, context, weights, call logs) for every case."""
    out = []
    out.append(("static_defaults", candidates(1, 12), RankContext(now_s=1.5, tcp_xyz=(0.1, 0.0, 0.3)), RankWeights(), {}))
    reach, reach_calls = reachable_by_x(0.25)
    eta, eta_calls = eta_by_distance(0.8)
    context = RankContext(
        now_s=2.0, tcp_xyz=(0.0, 0.1, 0.25), allowed_classes=frozenset({"bottle", "can", "vial"}),
        class_priority={"bottle": 2.0, "can": 1.0, "vial": 0.5},
        failed=(FailedAttempt(xyz=(0.1, 0.0, 0.02), object_id="o1", t_s=1.0), FailedAttempt(xyz=(-0.1, 0.1, 0.0), object_id="o4", t_s=1.5)),
        attempts_by_object={"o1": 2, "o4": 1, "o7": 3}, reachable=reach, downstream_axis=(1.0, 0.2, 0.0), exit_coordinate_m=0.45,
        arm_eta_s=eta)
    weights = RankWeights(quality=0.9, class_priority=0.4, fifo=0.6, top=0.2, travel=0.5, near_failure=1.2, near_failure_sigma_m=0.04,
                          same_object=0.8, staleness=0.3, crowding=0.25, time_margin=0.35, time_margin_cap_s=1.5)
    out.append(("belt_everything", candidates(2, 20, moving=True), context, weights, {"reachable": reach_calls, "arm_eta_s": eta_calls}))
    never, never_calls = reachable_by_x(-10.0)
    out.append(("all_unreachable", candidates(3, 8), RankContext(now_s=0.5, tcp_xyz=(0.0, 0.0, 0.2), reachable=never), RankWeights(),
                {"reachable": never_calls}))
    out.append(("empty", [], RankContext(now_s=0.0, tcp_xyz=(0.0, 0.0, 0.0)), RankWeights(), {}))
    out.append(("one", candidates(4, 1), RankContext(now_s=0.0, tcp_xyz=(0.0, 0.0, 0.0)), RankWeights(), {}))
    return out


def rows_json(rows, inputs) -> list[dict]:
    index_of = {id(c): i for i, c in enumerate(inputs)}
    return [{"input": index_of[id(row.candidate)], "object_id": row.candidate.object_id, "total": row.total,
             "terms": dict(row.terms), "rejected": row.rejected} for row in rows]
