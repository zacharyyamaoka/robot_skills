"""The control period writes the control tree's blackboard so that stock BehaviorTree.CPP keeps every value: one
Python type per key across periods (BT.CPP's blackboard is typed, robot_bt cpp/CONFORMANCE.md D7), and no answer key
pre-set before the tick. WHY: the control tree ticks on stock BehaviorTree.CPP (robot_bt_agent
feedback/2026-12-02-the-tree-engine-is-not-ours-to-hand-roll.md). Two things broke there and not on robot_bt's Python
engine:

- `{ExecuteGraspMotion_stopping}` was written once as the handed-down port's text ("false") and then as a bool: BT.CPP
  fixed the key as a string on the first write and refused the bool ("once declared, the type of a port shall not
  change").
- `{<subtree>_answer}` was pre-set to "" every period: an entry an owner creates with a string is untyped in BT.CPP, and
  stock SetBlackboard then parses its "SUCCESS" through that entry's (absent) converter and stores nothing, so the
  first answer of a one-shot row was lost and its hand-down waited for ever."""

from __future__ import annotations

from types import SimpleNamespace

from robot_skills.pick_loop import bt_loop
from robot_skills.pick_loop.bt_handoff import ADDRESSED, ONE_SHOTS, down_key
from robot_skills.pick_loop.bt_types import HandedDown, Request

EXECUTE = ADDRESSED[0]


class TypedBoard(dict):
    """A dict that remembers the Python type each key was first written with and refuses another (D7's rule)."""

    def __init__(self):
        super().__init__()
        self.kinds: dict[str, type] = {}

    def __setitem__(self, key, value):
        if value is not None:
            first = self.kinds.setdefault(key, type(value))
            assert first is type(value), f"{key}: written as {first.__name__}, then as {type(value).__name__}"
        super().__setitem__(key, value)


def _down(*, execute=None, one_shots=(), stopping=False) -> HandedDown:
    return HandedDown(stamp_s=0.0, tick=1, execute=execute, one_shots=tuple(one_shots), stopping=stopping,
                      camera_trigger=None, cleared_faults=())


def test_stopping_is_written_as_a_bool_only_even_when_its_port_handed_down_text():
    board, memory = TypedBoard(), bt_loop.ControlMemory()
    wiring = SimpleNamespace(down_max_age_s=float("inf"), camera=None)
    bt_loop._take_down(wiring, memory, board, None, 0.0)  # no down yet: stopping is the stall flag, a bool
    request = Request(EXECUTE, "bundle-1", {"plan": object(), "stopping": "false", "decision_lead_ticks": 1})
    bt_loop._take_down(wiring, memory, board, _down(execute=request), 0.002)
    assert board[down_key(EXECUTE, "stopping")] is False


def test_no_answer_key_is_pre_set_before_the_tick():
    board, memory = TypedBoard(), bt_loop.ControlMemory()
    for subtree in ADDRESSED:
        board[down_key(subtree, "answer")] = "SUCCESS"  # what the last period's rows answered
    bt_loop._due_rows(memory, board)
    assert not any(down_key(subtree, "answer") in board for subtree in ADDRESSED)
    assert ONE_SHOTS  # the rows the answers belong to
