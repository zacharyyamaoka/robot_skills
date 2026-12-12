"""Class -> bin sorting (pick_loop/sorting.py): the class SOURCE is a plain `item -> class` function on the detect part.

What is pinned (Zach's year-end plan, 2026-12-06: glass -> the left bin, recyclable -> the right bin, residue is never
picked and rides off; v1 classifies at random, seeded; v2 is a scanner lane's `item -> class` dropped in later):
- the class -> place mapping (PLACE_FOR_CLASS, PickLoopConfig.place_for_class's "" default);
- `sorting_detect(detect, None)` IS the cell's detect (the default path is today's, the same object);
- a sorted look puts each item's class on its proposal (GraspCandidate.class_id: the place target the planner's
  place_for_class reads) and leaves residue out of it, so a residue-only look is an EMPTY look (the pile-empty end);
- the seeded random classifier (v1) is deterministic per item key and order-independent;
- through the real trees (PickLoopConcurrent on the scripted world): residue is never ranked, never planned, never an
  attempt ({history} and the ledger agree, ruling R27), each placed item went to its class's bin, and the run ends
  when only residue is left.
"""

from __future__ import annotations

import pytest

from robot_skills.pick_loop import sorting
from robot_skills.pick_loop.bt_types import PickHistory, Proposals
from test_pick_bt_functions import candidate


class Photo:
    def __init__(self, names, stamp_s=9.9, tag="t"):
        self.frame, self.frame_stamp_s, self.tag = tuple(names), stamp_s, tag


def look(photo):
    return Proposals(stamp_s=photo.frame_stamp_s, tag=photo.tag,
                     candidates=tuple(candidate(name, class_id="item") for name in photo.frame), extras={"a": 1})


CLASSES = {"a": "glass", "b": "residue", "c": "recyclable"}


def by_name(item):
    return CLASSES[item.object_id]


# ------------------------------------------------------------------------------------------------ the mapping


def test_glass_goes_left_recyclable_right_and_anything_else_takes_the_default():
    assert sorting.place_for("glass") == "bin_left" == sorting.BIN_LEFT
    assert sorting.place_for("recyclable") == "bin_right" == sorting.BIN_RIGHT
    assert sorting.place_for("residue") == "" and sorting.place_for("item") == ""
    with_default = {**sorting.PLACE_FOR_CLASS, "": "drop_at_lift"}  # PickLoopConfig.place_for_class's "" key
    assert sorting.place_for("item", with_default) == "drop_at_lift"
    assert sorting.place_for("glass", with_default) == "bin_left"
    assert sorting.ITEM_CLASSES == ("glass", "recyclable", "residue") and sorting.SKIP_CLASSES == {"residue"}


# ------------------------------------------------------------------------------------------------ the look


def test_no_classifier_is_the_cells_own_detect_unchanged():
    assert sorting.sorting_detect(look, None) is look
    assert sorting.sort_proposals(look(Photo("abc")), None) == look(Photo("abc"))


def test_a_sorted_look_carries_each_items_class_and_leaves_residue_out():
    seen = []
    detect = sorting.sorting_detect(look, by_name, on_look=lambda kept, skipped, stamp_s: seen.append((kept, skipped, stamp_s)))
    proposals = detect(Photo("abc"))
    assert [(c.object_id, c.class_id) for c in proposals.candidates] == [("a", "glass"), ("c", "recyclable")]
    assert (proposals.stamp_s, proposals.tag, dict(proposals.extras)) == (9.9, "t", {"a": 1})
    ((kept, skipped, stamp_s),) = seen
    assert [c.object_id for c in kept] == ["a", "c"] and [(c.object_id, c.class_id) for c in skipped] == [("b", "residue")]
    assert stamp_s == 9.9
    # everything else on the proposal is the look's own
    original = look(Photo("a")).candidates[0]
    assert proposals.candidates[0].grasp == original.grasp and proposals.candidates[0].xyz == original.xyz


def test_a_look_with_only_residue_is_an_empty_look_through_the_detect_leaf():
    pytest.importorskip("robot_bt", reason="robot_bt ticks the leaf (robot_skills[bt])")
    from robot_behaviour_tree.call import InlineCall
    from test_pick_bt_leaves import Events, Frame, tick, wiring

    def residue_only(photo):
        return Proposals(stamp_s=photo.frame_stamp_s, tag=photo.tag, candidates=(candidate("b", class_id="item"),))

    table = wiring(detect=InlineCall(sorting.sorting_detect(residue_only, by_name)), events=Events())
    result, written = tick("DetectGrasps", table, photo=Frame("t", 9.9), empty_looks=2)
    assert result == "SUCCESS" and written["proposals"].candidates == () and written["empty_looks"] == 3
    unsorted = wiring(detect=InlineCall(residue_only), events=Events())
    result, written = tick("DetectGrasps", unsorted, photo=Frame("t", 9.9), empty_looks=2)
    assert written["empty_looks"] == 0  # without a classifier the same look has an item to pick: today's behaviour


# ------------------------------------------------------------------------------------------------ v1: random, seeded


def test_the_random_classifier_is_seeded_per_item_and_order_independent():
    keys = [candidate(f"obj{index}") for index in range(300)]
    first = sorting.random_classifier(7)
    again = sorting.random_classifier(7)
    classes = [first(item) for item in keys]
    assert classes == [again(item) for item in reversed(keys)][::-1]  # the same answer whatever order items come in
    assert set(classes) == set(sorting.ITEM_CLASSES)
    for name in sorting.ITEM_CLASSES:  # a fair three-way draw: each class 100 +- 35 of 300
        assert 65 <= classes.count(name) <= 135, (name, classes.count(name))
    assert classes != [sorting.random_classifier(8)(item) for item in keys]
    same_item = sorting.random_classifier(7, key=lambda item: "the one item")
    assert len({same_item(item) for item in keys}) == 1  # a key says which proposals are the same item
    only = sorting.random_classifier(7, classes=("glass", "recyclable"))
    assert {only(item) for item in keys} == {"glass", "recyclable"}


# ------------------------------------------------------------------------------------------------ the trees


@pytest.fixture(scope="module")
def tree_folder(tmp_path_factory):
    pytest.importorskip("robot_bt", reason="robot_bt loads and ticks the trees (robot_skills[bt])")
    from test_bt_subtree_scenarios import make_tree_folder

    return make_tree_folder(tmp_path_factory.mktemp("sorting_trees"))


@pytest.fixture
def sorted_world(monkeypatch):
    """The scripted world's look classified by `by_name`; every call the rank was given, recorded."""
    from test_bt_subtree_scenarios import World

    detect, rank = World.detect, World.rank
    ranked: list = []

    def sorted_detect(self, photo):
        return sorting.sorting_detect(lambda frame: detect(self, frame), by_name)(photo)

    def recorded_rank(self, proposals, start, history):
        ranked.append(tuple(c.object_id for c in proposals.candidates))
        return rank(self, proposals, start, history)

    monkeypatch.setattr(World, "detect", sorted_detect)
    monkeypatch.setattr(World, "rank", recorded_rank)
    return ranked


def test_residue_is_never_an_attempt_each_item_goes_to_its_bin_and_the_run_ends_when_only_residue_is_left(
        tree_folder, sorted_world):
    from test_bt_subtree_scenarios import check_always, run_scenario

    spec = {"tree": "PickLoopConcurrent", "ticks": 8000, "world": {"tray": ["a", "b", "c"]},
            "blackboard": {"max_picks": 10, "empty_looks_to_stop": 2}}
    run = run_scenario(tree_folder, spec)
    check_always(run)
    assert run.status == "SUCCESS"
    assert sorted(run.world.placed) == ["a", "c"] and run.world.tray == ["b"]  # residue rode on; nothing else left
    assert sorted_world and all("b" not in given for given in sorted_world)  # never ranked
    # the class rode from the look to the ledger's row (the place target the planner's place_for_class reads)
    rows = sorted((row["object_id"], row["class_id"], row["outcome"]) for row in run.world.ledger.picks)
    assert rows == [("a", "glass", "success"), ("c", "recyclable", "success")]
    assert [sorting.place_for(class_id) for _, class_id, _ in rows] == ["bin_left", "bin_right"]
    history: PickHistory = run.board.get("history")
    assert history.attempts == 2 == len(run.world.ledger.picks) and history.successes == 2  # R27: a skip is no attempt
    assert run.board.get("empty_looks") >= 2  # the pile-empty end: only residue was left to see
    places = {segment for segment, _, answer in run.controller.submits if answer == "accepted" and segment.startswith("place-")}
    assert places, "no place was ever submitted"


def test_the_same_tray_without_a_classifier_picks_every_item(tree_folder):
    from test_bt_subtree_scenarios import check_always, run_scenario

    spec = {"tree": "PickLoopConcurrent", "ticks": 8000, "world": {"tray": ["a", "b", "c"]},
            "blackboard": {"max_picks": 10, "empty_looks_to_stop": 2}}
    run = run_scenario(tree_folder, spec)
    check_always(run)
    assert sorted(run.world.placed) == ["a", "b", "c"] and run.board.get("history").attempts == 3


# ------------------------------------------------------------------------------------------------ v2: the scanner's words


def test_a_scanners_words_map_to_the_bins_and_anything_else_rides_off():
    """A stub with the scanner lane's signature and words (hyper_rgb scanstation.consumer.class_at -> "glass" | "recycling" |
    "unknown"), wrapped by a plain lambda the cell writes: recycling goes right, unknown and waste are never picked."""
    words = {"a": "glass", "b": "unknown", "c": "recycling", "d": "waste", "e": "Glass "}
    asked = []

    def class_at(detections, belt_position_mm, along_mm, across_mm, *, gate_mm=20.0, ambiguity_mm=8.0, commit=None):
        asked.append((detections, belt_position_mm, along_mm, across_mm))
        return words[detections]

    classify = lambda item: class_at(item.object_id, 1000.0, 1e3 * item.xyz[0], 1e3 * item.xyz[1])  # noqa: E731
    seen = []
    detect = sorting.sorting_detect(look, classify, on_look=lambda kept, skipped, stamp_s: seen.append(skipped))
    proposals = detect(Photo("abcde"))
    assert [(c.object_id, c.class_id) for c in proposals.candidates] == [("a", "glass"), ("c", "recyclable"), ("e", "glass")]
    assert [(c.object_id, c.class_id) for c in seen[0]] == [("b", "residue"), ("d", "residue")]
    assert [sorting.place_for(c.class_id) for c in proposals.candidates] == ["bin_left", "bin_right", "bin_left"]
    assert len(asked) == 5 and asked[0] == ("a", 1000.0, 400.0, 100.0)
    assert sorting.item_class("anything else") == "residue" and sorting.item_class("recyclable") == "recyclable"
