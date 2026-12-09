"""Class -> bin sorting for the pick trees: which items are picked, and where each one goes, from a plain `item -> class`
function on the cell's detect part.

    detect = sorting_detect(cell_detect, classify)      # the wiring table's `detect`; classify=None returns cell_detect itself
    classify = random_classifier(seed=7)                 # v1: a seeded random class per item
    place = place_for(grasp.class_id, place_for_class)   # glass -> "bin_left", recyclable -> "bin_right", else the "" default

glass goes to the left bin, recyclable to the right bin, and residue is never picked: it rides off the end, and the tree
picks another item.

WHY the classifier is a plain callable handed to the detect part (Zach's year-end plan, 2026-12-06: v1 is "indiscriminate",
a seeded random class; v2 is a scanner lane's `item -> class` function, dropped in later without editing this code or the
trees): the class is something the LOOK says about an item, so it rides on the proposal itself (`GraspCandidate.class_id`)
from the look to the place. The rank, the planner's `place_for_class` (PickLoopConfig.place_for_class; pick_loop_agent
bt_adapters.waypoints_with) and the ledger all read it there, and a re-attempt planned from the ranked list keeps it.
A residue item is left out of the look's proposals: it is never ranked or planned, so it is never an attempt (dispatcher
ruling R27: {history} counts every ledger-closed attempt, and a skip is not one). A look with only residue left is an
empty look, so {empty_looks_to_stop} ends the run when nothing pickable is left. The trees, their ports and their leaves
are unchanged: with no classifier the wiring table holds the cell's own detect.

The `item` a classifier gets is the look's `GraspCandidate` (object_id, xyz, height_m, the grasp, seen_s). A cell whose
object ids are per look (a heightmap detector's "stamp/rank") passes `key=` to say which proposals are the same item.
Its answer goes through `item_class`: "recycling" is recyclable, and anything that is not glass or recyclable is residue. The
scanner lane's function plugs in by a lambda the cell writes (no import of it here), e.g.

    classify = lambda item: class_at(detections(), belt_position_mm(), *along_across_mm(item))
"""

from __future__ import annotations

import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from types import MappingProxyType
from typing import Any

GLASS, RECYCLABLE, RESIDUE = "glass", "recyclable", "residue"
ITEM_CLASSES = (GLASS, RECYCLABLE, RESIDUE)
#: the classes that are never picked (they ride off the end of the belt)
SKIP_CLASSES = frozenset({RESIDUE})
BIN_LEFT, BIN_RIGHT = "bin_left", "bin_right"
#: class -> place, in PickLoopConfig.place_for_class's shape (a cell adds its "" default, e.g. DROP_AT_LIFT)
PLACE_FOR_CLASS: Mapping[str, str] = MappingProxyType({GLASS: BIN_LEFT, RECYCLABLE: BIN_RIGHT})
#: other words a classifier may answer with, as this module's classes. WHY (the scanner lane's function, hyper_rgb af56c69,
#: 2026-12-06: scanstation.consumer.class_at(...) -> "glass" | "recycling" | "unknown"): its words map here, and ANY answer that is
#: not glass or recyclable (unknown, waste, a typo) is residue - never picked, it rides off
CLASS_ALIASES: Mapping[str, str] = MappingProxyType({"recycling": RECYCLABLE, "unknown": RESIDUE, "waste": RESIDUE})

Classify = Callable[[Any], str]
#: on_look(kept, skipped, stamp_s): what a sorted look kept and left out (the cell's records; never read by a tree)
OnLook = Callable[[tuple, tuple, float], None]


def place_for(class_id: str, place_for_class: Mapping[str, str] = PLACE_FOR_CLASS, default: str = "") -> str:
    """The place of an item of `class_id`: its class's place, else the mapping's "" entry, else `default`
    (PickLoop._place_for's rule)."""
    return place_for_class.get(class_id, place_for_class.get("", default))


def item_class(label: Any) -> str:
    """A classifier's answer as one of ITEM_CLASSES: glass and recyclable as they are, CLASS_ALIASES mapped, anything else residue."""
    word = str(label).strip().lower()
    word = CLASS_ALIASES.get(word, word)
    return word if word in (GLASS, RECYCLABLE) else RESIDUE


def sort_proposals(proposals: Any, classify: Classify | None, *, skip: frozenset[str] | set[str] = SKIP_CLASSES,
                   on_look: OnLook | None = None) -> Any:
    """`proposals` with each candidate's `class_id` set to `classify(candidate)` and the `skip` classes left out; everything
    else on the look (stamp, tag, extras, each grasp) is the look's own. None or no classifier: `proposals` as they are."""
    if proposals is None or classify is None:
        return proposals
    kept, skipped = [], []
    for found in proposals.candidates:
        classed = replace(found, class_id=item_class(classify(found)))
        (skipped if classed.class_id in skip else kept).append(classed)
    if on_look is not None:
        on_look(tuple(kept), tuple(skipped), float(proposals.stamp_s))
    return replace(proposals, candidates=tuple(kept))


def sorting_detect(detect: Callable[[Any], Any], classify: Classify | None, *,
                   skip: frozenset[str] | set[str] = SKIP_CLASSES, on_look: OnLook | None = None) -> Callable[[Any], Any]:
    """The cell's `detect(photo)` with every look sorted (`sort_proposals`). `classify=None` returns `detect` itself, so a
    cell that does not sort runs exactly what it ran before."""
    if classify is None:
        return detect

    def detect_sorted(photo: Any) -> Any:
        return sort_proposals(detect(photo), classify, skip=skip, on_look=on_look)

    detect_sorted.__wrapped__ = detect  # type: ignore[attr-defined]
    return detect_sorted


def random_classifier(seed: int, classes: Sequence[str] = ITEM_CLASSES, *,
                      key: Callable[[Any], Any] | None = None) -> Classify:
    """v1 ("indiscriminate"): a class drawn uniformly from `classes` per item, seeded. The draw is a pure function of
    (seed, key(item)) - the same item gets the same class in every look and whatever order items come in. `key` defaults
    to the item's `object_id`."""
    choices = tuple(classes)
    if not choices:
        raise ValueError("random_classifier needs at least one class")
    key_of = key or (lambda item: item.object_id)

    def classify(item: Any) -> str:
        return random.Random(f"{int(seed)}/{key_of(item)}").choice(choices)

    return classify


__all__ = ["BIN_LEFT", "BIN_RIGHT", "CLASS_ALIASES", "GLASS", "ITEM_CLASSES", "item_class", "PLACE_FOR_CLASS", "RECYCLABLE", "RESIDUE", "SKIP_CLASSES",
           "place_for", "random_classifier", "sort_proposals", "sorting_detect"]
