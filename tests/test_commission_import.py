"""The CommissionPendulum subtree loads and ticks in a fresh interpreter with no pick stack.

Run by the command in tests/test_commission_trace.py (docs/commission-pendulum.md). WHY (Milestone 2, 2026-12-10): the bring-up of
a robot that is only homed and calibrated must not need the grasp selector, robot_probe or the pick loop; tests/test_import_light.py
holds the same for homing and the older bring-up trees, with the same technique (both packages read as not installed, and any
reach for the pick stack is written down).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

PREAMBLE = r"""
import json, sys

NOT_INSTALLED = ("robot_grasp_selector", "robot_probe")
PICK_STACK = ("robot_grasp_selector", "robot_skills.pick_loop", "robot_skills.skills.pick_place", "robot_skills.pick_place")


def under(name, prefixes):
    return any(name == prefix or name.startswith(prefix + ".") for prefix in prefixes)


class NotInstalled:
    asked = []

    @classmethod
    def find_spec(cls, name, path=None, target=None):
        if under(name, PICK_STACK):
            cls.asked.append(name)
        if name.split(".")[0] in NOT_INSTALLED:
            raise ModuleNotFoundError(f"No module named {name.split('.')[0]!r}", name=name.split(".")[0])
        return None


sys.meta_path.insert(0, NotInstalled)


def report(**more):
    loaded = sorted(name for name in sys.modules if under(name, PICK_STACK))
    print("REPORT " + json.dumps({"asked": NotInstalled.asked, "loaded": loaded, **more}))
"""


def child(body: str) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(SRC), *filter(None, [env.get("PYTHONPATH")])])
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    done = subprocess.run([sys.executable, "-c", PREAMBLE + body], env=env, capture_output=True, text=True, timeout=300,
                          cwd=str(ROOT))
    assert done.returncode == 0, done.stderr[-4000:]
    lines = [line for line in done.stdout.splitlines() if line.startswith("REPORT ")]
    assert len(lines) == 1, done.stdout
    return json.loads(lines[0][len("REPORT "):])


def test_the_commission_subtree_loads_and_ticks_without_the_pick_stack(tmp_path):
    found = child(f"""
import importlib.util
from robot_behaviour_tree.repo import Repo
from robot_skills.tasks.commission import TREE, TREES, commission

repo = Repo.load(TREES)
spec = importlib.util.spec_from_file_location("commission_pendulum_twin", {str(ROOT / "examples" / "commission_pendulum_twin.py")!r})
example = importlib.util.module_from_spec(spec)
spec.loader.exec_module(example)
unit = example.RecordsOnlyUnit({str(tmp_path)!r})
out = commission(unit)
report(trees=sorted(t for t in repo.subtrees if t in (TREE, "CalibratePendulum")), ready=out["ready"], actions=out["actions"])
""")
    assert found["trees"] == ["CalibratePendulum", "CommissionPendulum"]
    assert found["ready"] is True and found["actions"] == []
    heavy = ("robot_grasp_selector", "robot_skills.pick_loop", "robot_skills.skills.pick_place")
    assert [name for name in found["asked"] + found["loaded"] if name.startswith(heavy)] == []
