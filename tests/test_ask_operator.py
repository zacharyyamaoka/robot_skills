"""AskOperator: a leaf that posts a prompt to the cell's operator part and answers RUNNING until a human replies, FAILURE "no answer in
5 min" when its `timeout_s` (default 300) passes (2026-12-02). Device-free and instant: the leaf's clock is the `now_s` it is ticked at.

Zach, Daily Note 2026-12-02: "If you need the user to be in the loop and help you do stuff than you should do that and there can be like 5
min timeout set where it fails if the user doesn't do it and you continue onto like other calibrations (just like prusa, it skips that and
moves onto the next thing)."

The ruler (written before the leaf; never edited to make it pass). The operator is a part of the cell, injected like the camera
(`robot.operator`): ScriptedOperator for tests, FileOperator and ConsoleOperator for a rig.

    env -u VIRTUAL_ENV PYTHONPATH=/home/bam/robot_skills/src:/home/bam/robot_msgs/src:/home/bam/robot_behaviour_tree/src /home/bam/sim2real/.venv/bin/python -m pytest -q -p no:cacheprovider /home/bam/robot_skills/tests/test_ask_operator.py
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("robot_bt", reason="robot_bt loads the leaf files (robot_skills[bt])")
from robot_behaviour_tree.repo import Repo  # noqa: E402

REPO = Path(__file__).resolve().parents[1] / "src" / "robot_skills"


@pytest.fixture(scope="module")
def leaf():
    return Repo.load(REPO).leaves["AskOperator"]


def _rig(operator):
    from robot_skills.skills.calibrate.rig import CalibrationRig

    return CalibrationRig(robot_copy=None, run=None, operator=operator)


def _tick(leaf, robot, now_s, memory, board, **ports):
    params = {"prompt": "Clamp the weighed mass in the claw, then type its mass in grams", "kind": "grams",
              "timeout_s": leaf.ports["timeout_s"]["default"], **ports, "now_s": now_s, "memory": memory, "_outputs": {}, "robot": robot}
    return leaf.tick(board, params)


def test_the_default_timeout_is_five_minutes(leaf):
    assert float(leaf.ports["timeout_s"]["default"]) == 300.0
    assert {"answer", "why"} <= {name for name, port in leaf.ports.items() if port.get("direction") == "output"}


def test_unanswered_it_runs_for_five_minutes_then_fails_with_the_reason_and_withdraws_the_prompt(leaf):
    from robot_skills.skills.operator import OperatorRule, ScriptedOperator

    operator = ScriptedOperator((OperatorRule(match="clamp", answer=None),))
    robot, memory, board = _rig(operator), {}, {}
    for now_s in (0.0, 1.0, 150.0, 299.9):
        assert _tick(leaf, robot, now_s, memory, board) == "RUNNING"
    assert _tick(leaf, robot, 300.0, memory, board) == "FAILURE"
    assert board["why"] == "no answer in 5 min"
    assert "answer" not in board
    assert len(operator.asked) == 1 and operator.asked[0][0] == 0.0
    assert [key for _, key in operator.withdrawn] == [operator.asked[0][1]]


def test_answered_it_succeeds_with_the_answer_once_the_human_replied_and_their_hands_act_once(leaf):
    from robot_skills.skills.operator import OperatorRule, ScriptedOperator

    clamped = []
    operator = ScriptedOperator((OperatorRule(match="clamp", answer="500", after_s=40.0, act=lambda: clamped.append(True)),))
    robot, memory, board = _rig(operator), {}, {}
    assert _tick(leaf, robot, 0.0, memory, board) == "RUNNING"
    assert _tick(leaf, robot, 39.0, memory, board) == "RUNNING"
    result = _tick(leaf, robot, 41.0, memory, board)
    assert result == "SUCCESS" and board["answer"] == "500" and clamped == [True]


def test_a_reply_that_is_not_a_mass_in_grams_fails_with_why(leaf):
    from robot_skills.skills.operator import OperatorRule, ScriptedOperator

    operator = ScriptedOperator((OperatorRule(match="clamp", answer="half a kilo", after_s=1.0),))
    robot, memory, board = _rig(operator), {}, {}
    assert _tick(leaf, robot, 0.0, memory, board) == "RUNNING"
    assert _tick(leaf, robot, 2.0, memory, board) == "FAILURE"
    assert "grams" in board["why"]


def test_a_halt_withdraws_the_prompt(leaf):
    from robot_skills.skills.operator import OperatorRule, ScriptedOperator

    operator = ScriptedOperator((OperatorRule(match="clamp", answer=None),))
    robot, memory, board = _rig(operator), {}, {}
    assert _tick(leaf, robot, 0.0, memory, board) == "RUNNING"
    leaf.module.halt(board, {"memory": memory, "robot": robot, "now_s": 5.0})
    assert [key for _, key in operator.withdrawn] == [operator.asked[0][1]]


def test_without_an_operator_part_it_fails_and_says_so(leaf):
    from robot_skills.skills.calibrate.rig import CalibrationRig

    board = {}
    assert _tick(leaf, CalibrationRig(robot_copy=None, run=None, operator=None), 0.0, {}, board) == "FAILURE"
    assert "operator" in board["why"]


def test_the_file_operator_is_answered_by_a_file_a_person_or_a_page_writes(tmp_path):
    import json

    from robot_skills.skills.operator import FileOperator

    operator = FileOperator(tmp_path)
    operator.ask("k1", "Remove the weight from the claw, then press Enter", 10.0)
    posted = json.loads((tmp_path / "prompt.json").read_text())
    assert posted["key"] == "k1" and "Remove the weight" in posted["prompt"]
    assert operator.answer("k1", 11.0) is None
    (tmp_path / "answer.json").write_text(json.dumps({"key": "k1", "answer": "done"}))
    assert operator.answer("k1", 12.0) == "done"
    operator.withdraw("k1", 13.0)
    assert not (tmp_path / "prompt.json").exists()
