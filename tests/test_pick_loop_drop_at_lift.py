"""PickLoopConfig.place="drop_at_lift": pick -> lift -> open at the top -> the next pick or ready (the SPPM goal's loop).

Against the same in-test fakes as test_pick_loop.py (C1 semantics, a Cartesian arm, a world that decides each grasp), with
a planner that honours the DROP_AT_LIFT place slot: the jaw opens at the top of the lift, no carry. What is held to:
- the held check at the top decision point is the pick (success there, `held_at_lift_top`), never the open;
- every plan the loop asks for is the drop slot, and no plan carries;
- regrasp branches and pipelining are unchanged (a miss regrasps from the bottom, the next pick is spliced);
- with branches off the open at the top is the check, and an empty open is a miss at the lift, never an empty carry.
"""

from __future__ import annotations

import pytest
from test_pick_loop import HOVER_M, READY, RELEASE_DWELL_S, Cell, FakePlanner, Item, PickPlan, _first_clear, _polyline

from robot_skills.pick_loop import DROP_AT_LIFT, PickLoop, PickLoopConfig


class DropPlanner(FakePlanner):
    """FakePlanner's pick, but the DROP_AT_LIFT slot opens at the top of the lift and heads for ready."""

    def __init__(self, refuse=()):
        super().__init__(refuse)
        self.places: list[str] = []

    def plan_pick(self, start, start_accel, grasp, place):
        self.places.append(place)
        if place != DROP_AT_LIFT:
            return super().plan_pick(start, start_accel, grasp, place)
        if grasp.object_id in self.refuse:
            return None
        x, y, z = grasp.xyz
        above = (x, y, z + HOVER_M)
        trajectory, stages = _polyline([
            (tuple(start.position), "", 0.0),
            (above, "approach", 0.0),
            ((x, y, z), "descend", 0.0),
            ((x, y, z), "close", 0.2),
            (above, "lift", 0.0),
            (above, "release", RELEASE_DWELL_S),
            (READY, "return", 0.0),
        ])
        times = {name: (t0, t1) for name, t0, t1 in stages}
        plan = PickPlan(
            trajectory=trajectory, grasp=grasp, stages=stages,
            bottom_s=times["close"][1], top_s=times["lift"][1], release_s=times["release"][0],
            clear_view_s=_first_clear(trajectory, times["lift"][1]), place=place,
        )
        self.plans[id(trajectory)] = plan
        return plan


def drop_cell(items, **switches) -> Cell:
    cell = Cell(items, **switches)
    cell.planner = DropPlanner()
    config = PickLoopConfig(place_for_class={"": "bin_a"}, place=DROP_AT_LIFT, pipelined=switches.get("pipelined", True),
                            branches=switches.get("branches", True))
    cell.loop = PickLoop(cell.controller, cell.planner, cell.detector, cell.camera, config, sink=cell._sink)
    return cell


def _items(misses=()):
    spots = [(-0.2, 0.1, 0.0), (0.0, 0.2, 0.0), (0.2, 0.05, 0.0)]
    return {f"o{i}": Item(xyz=xyz, misses=1 if f"o{i}" in misses else 0) for i, xyz in enumerate(spots)}


def test_every_pick_is_the_drop_slot_and_none_carries():
    cell = drop_cell(_items()).run(20.0)
    assert set(cell.planner.places) == {DROP_AT_LIFT}
    assert all("carry" not in [stage for stage, _, _ in plan.stages]
               for plan in cell.planner.plans.values() if isinstance(plan, PickPlan))
    successes = [row for row in cell.loop.picks if row["outcome"] == "success"]
    assert len(successes) == 3
    assert all(row["putback"] == DROP_AT_LIFT and row["held_at_lift_top"] is True for row in successes)
    assert cell.loop.stats["empty_carries"] == 0


def test_the_pick_is_scored_at_the_top_decision_not_at_the_open():
    cell = drop_cell(_items()).run(20.0)
    held = [event.t_s for event in cell.events if event.lane == "gripper" and event.state == "held"
            and event.fields.get("decision", "").endswith("@top")]
    opened = [event.t_s for event in cell.events if event.lane == "gripper" and event.state == "open"]
    successes = [row["t_end"] for row in cell.loop.picks if row["outcome"] == "success"]
    assert successes == held[: len(successes)], "each pick closes at its held check at the top"
    assert all(t_open >= t_pick for t_open, t_pick in zip(opened, successes, strict=False))


def test_a_miss_still_regrasps_and_the_next_pick_is_spliced():
    cell = drop_cell(_items(misses=("o0", "o1", "o2"))).run(30.0)
    stats = cell.loop.stats
    assert stats["regrasps"] >= 1, "an empty close switches to the pre-armed regrasp branch"
    assert stats["splices"] >= 1, "pipelining: the next pick is spliced at the end of the open dwell"
    failed = [row for row in cell.loop.picks if row["outcome"] == "fail"]
    assert failed and all(row["putback"] == DROP_AT_LIFT for row in failed)
    assert sum(row["outcome"] == "success" for row in cell.loop.picks) == 3


def test_without_branches_the_open_at_the_top_is_the_check_and_never_an_empty_carry():
    cell = drop_cell(_items(misses=("o1",)), branches=False, pipelined=False).run(30.0)
    rows = cell.loop.picks
    misses = [row for row in rows if row["outcome"] == "fail"]
    assert misses and all(row["stage_failed"] == "lift" and row["held_at_lift_top"] is False for row in misses)
    assert cell.loop.stats["empty_carries"] == 0
    assert sum(row["outcome"] == "success" for row in rows) == 3


def test_an_unknown_place_mode_is_refused():
    with pytest.raises(ValueError, match="place"):
        PickLoopConfig(place_for_class={}, place="drop_somewhere")
