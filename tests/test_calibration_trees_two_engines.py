"""CalibrateAll (CalibrateKt, CalibrateFriction, IdentifyMasses) through robot_bt's Python engine and through stock BehaviorTree.CPP 4.9.1,
required to behave identically on every operator path (2026-12-02), the way tests/test_bt_trees_two_engines.py holds the pick trees.

How: each operator scenario is first run on the bam_fb_v2 twin with the REAL leaves (tests/calibration_twin.py), recording what every leaf
node answered on each tick and what it wrote. That record is replayed as scripted stand-ins in both engines (robot_bt.cpp_controller
`Scripted`, `tree_controller(engine=...)`), at the same clock per tick. A value that is an object in the real run (a plan, a recording, a
fit) is replayed as a small integer naming it. Compared, per tick: the root's answer, each leaf tick with the input values it read and its
answer, every halt, and the root blackboard. The Python replay is also compared with the real run, so "both engines agree" cannot mean
"both did nothing". Writes a leaf makes outside its ports (IdentifyMassesRound's direct blackboard writes) are not replayed in either.

The ruler (written before the leaves and trees; never edited to make them pass).

    env -u VIRTUAL_ENV MUJOCO_GL=egl PYTHONPATH=/home/bam/robot_skills/src:/home/bam/robot_msgs/src:/home/bam/robot_behaviour_tree/src:/home/bam/robot_models/src:/home/bam/sim2real/src:/home/bam/robot_controllers/src:/home/bam/bam_ws/src/dev/bam_cad_descriptions:/home/bam/bam_ws/src/core/bam_robot_descriptions/src /home/bam/bam_ws/src/dev/bam_rack_twin/.venv/bin/python -m pytest -q -s -p no:cacheprovider /home/bam/robot_skills/tests/test_calibration_trees_two_engines.py
"""

from __future__ import annotations

import importlib.util
import math
from dataclasses import dataclass, field

import pytest

pytestmark = pytest.mark.skipif(
    any(importlib.util.find_spec(name) is None for name in ("mujoco", "robot_controllers", "robot_bt", "sim2real")),
    reason="the scenarios are recorded on the bam_fb_v2 twin (tests/twins.py's runtime)",
)

from calibration_twin import REPO, SCENARIOS, run_wizard  # noqa: E402

NAMES = sorted(SCENARIOS)


def _cpp_missing() -> str:
    from robot_behaviour_tree.cpp_controller import CppStale, CppUnavailable, load_library

    try:
        load_library()
    except CppStale:
        raise
    except CppUnavailable as error:
        return str(error)
    return ""


needs_cpp = pytest.mark.skipif(bool(_cpp_missing()), reason=_cpp_missing() or "built")


class Tokens:
    """A number, a bool and text stay what they are; any other object becomes a small integer, the same one every time."""

    def __init__(self) -> None:
        self._seen: dict[int, tuple[object, int]] = {}

    def of(self, value):
        if value is None or isinstance(value, (bool, int, str)):
            return value
        if isinstance(value, float):
            return value if math.isfinite(value) else math.copysign(1e300, value)
        known = self._seen.get(id(value))
        if known is None:
            known = self._seen[id(value)] = (value, len(self._seen) + 1)
        return known[1]


@dataclass
class Recording:
    initial: dict
    times: list
    statuses: list
    scripts: dict
    leaf_ticks: list
    skipped: dict = field(default_factory=dict)


_RECORDINGS: dict[str, Recording] = {}


def recording(name: str, tmp_root) -> Recording:
    if name in _RECORDINGS:
        return _RECORDINGS[name]
    from robot_behaviour_tree.repo import Repo

    run = run_wizard(name, tmp_root)
    tokens = Tokens()
    leaves = Repo.load(REPO).leaves
    scripts: dict = {}
    skipped = {"none": 0, "inout": 0}
    for _, path, what, status, outputs in run.leaf_log:
        if what != "tick":
            continue
        ports = leaves[run.leaf_ids[path]].ports
        writes = {}
        for port, value in outputs.items():
            if value is None:
                skipped["none"] += 1
            elif ports[port].get("direction") == "inout":
                skipped["inout"] += 1
            else:
                writes[port] = tokens.of(value)
        scripts.setdefault(path, []).append((status, writes))
    _RECORDINGS[name] = Recording(
        initial={key: tokens.of(value) for key, value in run.initial.items() if value is not None}, times=list(run.times),
        statuses=list(run.statuses), scripts=scripts, leaf_ticks=[entry[:4] for entry in run.leaf_log], skipped=skipped)
    return _RECORDINGS[name]


def replay(record: Recording, engine: str):
    from robot_behaviour_tree.cpp_controller import Scripted, tree_controller

    scripted = Scripted.for_repo(REPO, record.scripts)
    controller = tree_controller(REPO, "CalibrateAll", engine=engine, scripted=scripted, blackboard=dict(record.initial))
    statuses, boards = [], []
    for now_s in record.times:
        statuses.append(controller.tick_once(now_s))
        boards.append({key: controller.blackboard[key] for key in sorted(controller.blackboard) if controller.blackboard[key] is not None})
    events = [(event.tick, event.path, event.what, event.status, event.t_s, event.inputs) for event in scripted.events]
    return statuses, events, boards


def first_difference(left, right, what):
    for index, (one, other) in enumerate(zip(left, right)):
        if one != other:
            return f"{what} differ at entry {index}: {one!r} != {other!r}"
    return "" if len(left) == len(right) else f"{what}: {len(left)} entries against {len(right)}"


@pytest.mark.parametrize("name", NAMES)
def test_the_replay_ticks_what_the_real_leaves_ticked(tmp_path_factory, name):
    record = recording(name, tmp_path_factory.getbasetemp() / "calibration")
    statuses, events, _ = replay(record, "python")
    assert statuses == record.statuses, first_difference(statuses, record.statuses, "root answers")
    replayed = [event[:4] for event in events]
    assert not first_difference(replayed, record.leaf_ticks, "leaf ticks and halts")
    assert record.skipped["inout"] == 0, "the calibration leaves write through output ports only"


@needs_cpp
@pytest.mark.parametrize("name", NAMES)
def test_both_tree_controllers_run_the_calibration_scenario_identically(tmp_path_factory, name):
    record = recording(name, tmp_path_factory.getbasetemp() / "calibration")
    python = replay(record, "python")
    cpp = replay(record, "cpp")
    assert python[0] == cpp[0], first_difference(python[0], cpp[0], "root answers")
    assert not first_difference(python[1], cpp[1], "leaf ticks and halts")
    assert not first_difference(python[2], cpp[2], "blackboards")
    assert python[0][-1] == "SUCCESS" and len(python[1]) > 20
