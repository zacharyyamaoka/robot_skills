"""Bring-up imports stay light: homing, calibration and the bring-up trees load without the pick stack.

Runs in any env that has robot_msgs and robot_bt; the homing proof's one command runs it too (docs/homing-proof.md):

    env -u VIRTUAL_ENV PYTHONPATH=/home/bam/robot_skills/src uv run --isolated --no-project --with-requirements /home/bam/robot_skills/tests/homing_proof_requirements.txt python -m pytest -q -p no:cacheprovider /home/bam/robot_skills/tests/test_import_light.py

WHY (Milestone 2, 2026-12-10): a robot that is only being homed and calibrated (the CAN 11 pendulum) must not need the
grasp selector. Every check runs in a fresh interpreter in which `robot_grasp_selector` and `robot_probe` behave as
NOT INSTALLED (an import of either raises ModuleNotFoundError, whatever the env really holds), so the result is the same
in a full env and in a light one.

The offending import chain on origin/main c358421, pinned (reproduced 2026-12-10 in an env with robot_msgs only):

    Home.for_robot(description, config)                      tests/test_home_pendulum.py, examples/home_pendulum_twin.py
      -> Skill.for_robot                                     src/robot_skills/skills/skill.py:81
           importlib.import_module("robot_skills.pick_loop") (it walks EVERY top-level module of the package)
      -> src/robot_skills/pick_loop/__init__.py:9            from .grasp_rank import FailedAttempt, ...
      -> src/robot_skills/pick_loop/grasp_rank.py:9          from robot_grasp_selector.compat import ...
      -> ModuleNotFoundError: No module named 'robot_grasp_selector'

    and, once that is past, the same walk one line later (skill.py:84, pkgutil.walk_packages):
      -> src/robot_skills/skills/calibrate/probe_surfaces/__init__.py:19   from robot_probe.plan import ...
      -> ModuleNotFoundError: No module named 'robot_probe'

A plain `import robot_skills` did not fail, but it did load the pick skills (robot_skills.skills.pick_place.claw.cycle,
.claw.grasp, .claw.place, .hover, .inputs.grasp_pose, .inputs.sighting: src/robot_skills/__init__.py lines 20-31 of that
commit), which is the second thing held here: nothing under pick_place/ or pick_loop/ is loaded, or even asked for,
until a pick name is used. Every pick name still resolves from its old path (the last test).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"

# The child interpreter's first lines: the two packages read as not installed, and every import that reaches for the
# pick stack is written down (asked for is enough to fail: a swallowed ImportError must not hide a reach).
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
    """Run `body` after PREAMBLE in a fresh interpreter (this env, this checkout's src first); its report() as a dict."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(SRC), *filter(None, [env.get("PYTHONPATH")])])
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    done = subprocess.run([sys.executable, "-c", PREAMBLE + body], env=env, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-4000:]
    lines = [line for line in done.stdout.splitlines() if line.startswith("REPORT ")]
    assert len(lines) == 1, done.stdout
    return json.loads(lines[0][len("REPORT "):])


def test_the_package_and_its_home_and_calibrate_skills_import_without_the_pick_stack():
    found = child("""
import robot_skills
import robot_skills.skills.home, robot_skills.skills.home.pendulum, robot_skills.skills.home.hardstops.joints
import robot_skills.skills.calibrate, robot_skills.skills.calibrate.base, robot_skills.skills.calibrate.result
from robot_skills import Home, HomePendulumBottom, HomingResult, calibration_sequence, home_joints, homing_result, identify
report()
""")
    assert found == {"asked": [], "loaded": []}


def test_picking_the_home_skill_for_a_pendulum_never_reaches_for_the_pick_stack():
    """The chain in the module docstring: Home.for_robot is what a bring-up script calls, and it died in pick_loop."""
    found = child("""
from robot_msgs.control import JointTable, Servo
from robot_msgs.robot import RobotConfig
from robot_skills import Home, Recover


class Servo11:
    type = "integrated_servo"
    parameters = {"gravity_nm": 4.66, "frictionloss_nm": 0.75, "damping_nm_s_rad": 0.15}


class Pendulum:
    components = (Servo11(),)


config = RobotConfig.for_hardware("pendulum", JointTable(bus="b", joints={"hinge": Servo(can_id=11)}))
home = Home.for_robot(Pendulum(), config)
sequence = home(Pendulum(), config)
report(picked=type(home).__name__, primitives=len(sequence.primitives),
       home=[t.__name__ for t in Home.implementations()], recover=[t.__name__ for t in Recover.implementations()])
""")
    assert found["picked"] == "HomePendulumBottom" and found["primitives"] > 0
    # the walk still finds every implementation, in the pinned order (tests/test_layout_compat.py BASELINE_IMPLEMENTATIONS)
    assert found["home"] == ["HomePendulumBottom", "HomeHardstops", "HomeClawStops"]
    assert found["recover"] == ["FoldEscape", "ReturnToReady"]
    # WHY pick_place may load here and nowhere else: for_robot discovers implementations by walking every skill folder
    # (a lane adds a skill without editing exports, tests/test_scaffolding.py), and the pick SKILLS are plain modules
    # with no dependency. The pick LOOP and the grasp selector are never asked for.
    heavy = ("robot_grasp_selector", "robot_skills.pick_loop")
    assert [name for name in found["asked"] + found["loaded"] if name.startswith(heavy)] == []


def test_the_bring_up_tasks_and_their_trees_load_without_the_pick_stack():
    """tasks/ needs robot_bt (the `bt` extra; tests/homing_proof_requirements.txt lists it): a missing robot_bt fails here, it is not skipped."""
    found = child("""
import robot_skills.tasks
from robot_skills.tasks import bringup, preflight
from robot_behaviour_tree.repo import Repo

repo = Repo.load(preflight.TREES)
trees = sorted(tree for tree in ("Bringup", "BringupForTesting", "EnsureHomed", "EnsureCalibrated", "PreflightCheck")
               if tree in repo.subtrees)
report(trees=trees, leaves=len(repo.leaves))
""")
    assert found["trees"] == ["Bringup", "BringupForTesting", "EnsureCalibrated", "EnsureHomed", "PreflightCheck"]
    assert found["leaves"] > 50
    assert found["asked"] == [] and found["loaded"] == []


def test_a_missing_dependency_under_skills_is_named_when_no_implementation_fits():
    """Skipping a skill module whose own dependency is not installed must not be silent: when nothing fits, the error
    says which modules were left out and what they were missing."""
    found = child("""
from robot_skills import Home


class Nothing:
    components = ()
    name = "no such robot"


try:
    Home.for_robot(Nothing(), Nothing())
except LookupError as error:
    report(error=str(error))
""")
    assert "no Home implementation fits" in found["error"]
    assert "robot_probe" in found["error"] and "robot_skills.skills.calibrate.probe_surfaces" in found["error"]


def test_every_pick_name_still_resolves_from_the_package_and_from_its_old_path():
    """Laziness changes when a pick module loads, never whether a name works (the pick-loop sessions import these)."""
    found = child("""
import importlib, types
import robot_skills
from robot_skills import (aim_j2_detent, choose_spot, claw_cycle_sequence, grasp_pose_input, grasp_sequence, hover_sequence,
                          identify_bus_stops, identify_grasp, identify_hover, identify_release, place_sequence, sighting_from_look)
from robot_skills import claw_cycle, grasp, hover, inputs, pick_place, place

assert grasp is importlib.import_module("robot_skills.skills.pick_place.claw.grasp") is importlib.import_module("robot_skills.grasp")
assert grasp_sequence is grasp.grasp_sequence and identify_grasp is grasp.identify_grasp
assert hover is importlib.import_module("robot_skills.pick_place.hover") and hover_sequence is hover.hover_sequence
assert place_sequence is place.place_sequence and claw_cycle_sequence is claw_cycle.claw_cycle_sequence
assert inputs is importlib.import_module("robot_skills.skills.pick_place.inputs")
assert sighting_from_look is importlib.import_module("robot_skills.inputs.sighting").sighting_from_look
assert pick_place is importlib.import_module("robot_skills.skills.pick_place")
assert all(isinstance(m, types.ModuleType) for m in (claw_cycle, grasp, hover, inputs, pick_place, place))
missing = [name for name in robot_skills.__all__ if name not in dir(robot_skills)]
namespace = {}
exec("from robot_skills import *", namespace)
report(missing=missing, star=sorted(set(robot_skills.__all__) - set(namespace)))
""")
    assert found["missing"] == [] and found["star"] == []
    assert "robot_skills.skills.pick_place.claw.grasp" in found["loaded"]  # the ruler can fail: used, so loaded
