"""The CaptureBackground leaf inside a real robot_bt tree, in real-time mode: ticked RUNNING until the builder is done, its
failure fails the tree, and a `now` swap halts it so the builder is cancelled (robot_bt's stateful-leaf support)."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

pytest.importorskip("robot_bt")

from robot_behaviour_tree.engine import Simulator  # noqa: E402
from robot_behaviour_tree.repo import Repo  # noqa: E402
from robot_behaviour_tree.swap import BehaviorTreeUpdate  # noqa: E402

from test_capture_background import Scripted  # noqa: E402

LEAF = Path(__file__).resolve().parents[1] / "src" / "robot_skills" / "skills" / "leaves" / "capture_background.py"
TREE = """<?xml version="1.0" encoding="UTF-8"?>
<root BTCPP_format="4"><BehaviorTree ID="{id}">{body}</BehaviorTree></root>
"""
NOOP = '''ID = "Noop"
KIND = "action"
PORTS = {}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    return "SUCCESS"
'''


def repo(root: Path) -> Repo:
    (root / "skills" / "leaves").mkdir(parents=True)
    (root / "skills" / "trees").mkdir(parents=True)
    shutil.copy(LEAF, root / "skills" / "leaves" / "capture_background.py")
    (root / "skills" / "leaves" / "noop.py").write_text(NOOP)
    (root / "skills" / "trees" / "Capture.xml").write_text(TREE.format(id="Capture", body="<CaptureBackground/>"))
    (root / "skills" / "trees" / "Other.xml").write_text(TREE.format(id="Other", body="<Noop/>"))
    return Repo.load(root)


class Robot:
    def __init__(self, client, on_status=None):
        self.client, self.t = client, 0.0
        if on_status:
            original = client.status

            def status():
                on_status(len(client.sent))
                return original()

            client.status = status

    def clock_s(self):
        self.t += 0.001
        return self.t

    def background_requests(self):
        return self.client


def test_the_tree_ticks_the_capture_until_the_builder_is_done(tmp_path):
    client = Scripted("building", "building", "building", "done")
    sim = Simulator(repo(tmp_path), "Capture", {}, robot=Robot(client))
    assert sim.run() == "SUCCESS"
    assert client.sent == ["start", "status", "status", "status"]
    assert sim.blackboard["background_capture"].startswith("done")


def test_a_refused_capture_fails_the_tree(tmp_path):
    client = Scripted("building", "refused")
    sim = Simulator(repo(tmp_path), "Capture", {}, robot=Robot(client))
    assert sim.run() == "FAILURE"
    assert "refused" in sim.blackboard["last_error"]


def test_a_now_swap_cancels_the_capture(tmp_path):
    loaded = repo(tmp_path)
    holder = {}
    client = Scripted("building")  # never finishes by itself

    def swap(sent):
        if sent == 2:
            holder["sim"].offer(BehaviorTreeUpdate(tree_id="Other", xml=(tmp_path / "skills" / "trees" / "Other.xml").read_text()))

    sim = Simulator(loaded, "Capture", {}, robot=Robot(client, on_status=swap))
    holder["sim"] = sim
    assert sim.run() == "SUCCESS" and sim.tree_id == "Other"
    assert client.sent[-1] == "cancel"
    assert sim.blackboard["background_capture"].startswith("cancelled")
