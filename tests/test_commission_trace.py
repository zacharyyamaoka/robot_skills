"""The CommissionPendulum bring-up tree takes exactly the steps a unit needs, and no others.

THE command (one line, device-free; docs/commission-pendulum.md says what it proves and how long it takes):

    env -u VIRTUAL_ENV MUJOCO_GL=egl PYTHONPATH=/home/bam/robot_skills/src:/home/bam/sim2real/src:/home/bam/robot_diagnostics/src:/home/bam/bam_ws/src/core/mdp/agent/actor/trajectory_generation/bam_traj_gen/src uv run --isolated --no-project --with-requirements /home/bam/robot_skills/tests/homing_proof_requirements.txt python -m pytest -q -p no:cacheprovider /home/bam/robot_skills/tests/test_commission_trace.py /home/bam/robot_skills/tests/test_commission_import.py /home/bam/robot_skills/tests/test_calibrate_pendulum_twin.py

The action leaves a tree ticks, per situation (Milestone 2's spec; commissioning_agent PEP 0001 scores the same on its ruler):

| situation | actions, in order |
|---|---|
| cold start, nothing on record | HomePendulum, IdentifyPendulum, VerifyPendulum |
| warm restart, records fresh | none, and zero motion commands |
| board reboot (new boot id) | HomePendulum |
| calibration stale, homing fresh | IdentifyPendulum, VerifyPendulum |
| silent bus | none: CheckComms stops the tree before anything moves |

The twin runs are on the CAN 11 rack twin of record with hidden values (examples/commission_pendulum_twin.py). The fast tests
use a unit with fresh records and no plant at all (`RecordsOnlyUnit`), and prove each skip condition is load-bearing: with
IsUnitHomed or IsUnitCalibrated deleted from the tree, a warm restart moves.
"""

from __future__ import annotations

import importlib.util
import json
import math
import shutil
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[0] / "src" / "robot_skills"
EXAMPLE = HERE.parents[0] / "examples" / "commission_pendulum_twin.py"
COLD = ["HomePendulum", "IdentifyPendulum", "VerifyPendulum"]
ZERO_GATE_DEG = 0.1


def example():
    spec = importlib.util.spec_from_file_location("commission_pendulum_twin", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pointer(folder: Path) -> dict:
    try:
        return json.loads((Path(folder) / "latest.json").read_text())
    except OSError:
        return {}


# ------------------------------------------------------------------------------------------------ fast: no plant


def test_warm_restart_with_fresh_records_takes_no_action_and_sends_no_command(tmp_path):
    from robot_skills.tasks.commission import commission

    unit = example().RecordsOnlyUnit(tmp_path)
    before = pointer(unit.calibration_folder)
    out = commission(unit)
    assert out["ready"] is True, out
    assert out["actions"] == []
    assert unit.writes == 0 and unit.runs == 0
    assert pointer(unit.calibration_folder) == before


def test_the_tree_shipped_is_the_one_that_runs():
    from robot_behaviour_tree.repo import Repo

    from robot_skills.tasks.commission import TREE, TREES

    repo = Repo.load(TREES)
    assert TREE == "CommissionPendulum"
    assert {"CommissionPendulum", "CalibratePendulum"} <= set(repo.subtrees)
    assert {"CheckComms", "CheckConfig", "IsUnitHomed", "IsUnitCalibrated", "HomePendulum", "IdentifyPendulum",
            "VerifyPendulum"} <= set(repo.leaves)


def mutant_repo(tmp_path: Path, file: str, old: str, new: str) -> Path:
    """A copy of robot_skills' tree folder with one line of one tree file changed."""
    root = tmp_path / "robot_skills"
    shutil.copytree(SRC, root, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    path = root / "tasks" / "trees" / file
    text = path.read_text()
    assert text.count(old) == 1, f"{file}: {old!r} is not in it exactly once"
    path.write_text(text.replace(old, new))
    return root


@pytest.mark.parametrize(("file", "condition", "action"), [
    ("CommissionPendulum.xml", "<IsUnitHomed/>", "HomePendulum"),
    ("CalibratePendulum.xml", "<IsUnitCalibrated/>", "IdentifyPendulum"),
])
def test_deleting_a_skip_condition_makes_a_warm_restart_move(tmp_path, file, condition, action):
    from robot_skills.tasks.commission import commission

    repo = mutant_repo(tmp_path, file, condition, "")
    unit = example().RecordsOnlyUnit(tmp_path / "unit")
    out = commission(unit, repo=repo)
    assert action in out["actions"], out
    assert out["ready"] is not True or unit.writes + unit.runs > 0
    # and the same unit with the shipped tree takes no action
    assert commission(unit)["actions"] == []


def test_a_unit_with_no_records_is_not_ready_without_moving_when_it_cannot_move(tmp_path):
    """Nothing on record and a unit that cannot move: the tree tries to home, fails, and says not ready (never ready)."""
    from robot_skills.tasks.commission import commission

    unit = example().RecordsOnlyUnit(tmp_path, calibrated=False, homed=False)
    out = commission(unit)
    assert out["ready"] is False
    assert out["actions"] == ["HomePendulum"]
    assert "HomePendulum" in out["reason"]


# ------------------------------------------------------------------------------------------------ the twin


def lifecycle(seed: int) -> dict:
    """Cold start, warm restart, board reboot on one twin copy: actions, writes, zero errors and the record pointers."""
    from sim2real import unit_record as u

    from robot_skills.tasks.commission import commission

    ex = example()
    twin = ex.TwinPendulum(seed)
    out = {"seed": seed, "calls": {}}
    try:
        for call in ("cold", "warm", "reboot"):
            if call == "warm":
                twin.warm_restart()
            elif call == "reboot":
                twin.reboot()
            writes, travel_from = twin.writes, twin.true_joint_rad()
            said = commission(twin)
            state = u.read_state(twin.calibration_folder, twin.unit, twin.description_hash, now=twin.now(), boot_id_now=twin.boot_id)
            hidden_zero = twin.true_values()[u.key(ex.JOINT, u.ENCODER_ZERO_OFFSET)]
            out["calls"][call] = {
                "ready": said["ready"], "reason": said["reason"], "actions": said["actions"], "writes": twin.writes - writes,
                "travel_deg": math.degrees(abs(twin.true_joint_rad() - travel_from)), "homed": state.homed,
                "calibrated": state.calibrated, "pointer": pointer(twin.calibration_folder),
                "zero_err_deg": (math.degrees(abs(ex.wrap(state.homed_record.joints[0].zero_offset_rad - hidden_zero)))
                                 if state.homed else None),
                "generation": state.homed_record.zero_generation if state.homed else None,
                "effort_breaches": twin.effort_breaches}
    finally:
        twin.close()
    return out


def stale_calibration(seed: int) -> dict:
    """Cold start, then the calibration ages out on the same boot: only the calibration and its check run."""
    from robot_skills.tasks.commission import commission

    twin = example().TwinPendulum(seed, max_calibration_age=timedelta(days=30))
    try:
        cold = commission(twin)
        homed_before = pointer(twin.calibration_folder).get("homed")
        twin.warm_restart(31 * 24 * 3600.0)
        writes = twin.writes
        stale = commission(twin)
        return {"cold": cold, "stale": stale, "writes": twin.writes - writes,
                "homed_kept": pointer(twin.calibration_folder).get("homed") == homed_before}
    finally:
        twin.close()


def silent_bus(seed: int) -> dict:
    from robot_skills.tasks.commission import commission

    twin = example().TwinPendulum(seed)
    try:
        twin.silent = True
        said = commission(twin)
        return {"said": said, "writes": twin.writes, "records": sorted(p.name for p in Path(twin.calibration_folder).glob("*.json"))}
    finally:
        twin.close()


@pytest.fixture(scope="module")
def twin_runs():
    """Every twin scenario once, side by side (independent runs, each in its own process)."""
    import multiprocessing

    jobs = {"lifecycle_0": (lifecycle, 0), "lifecycle_1": (lifecycle, 1), "stale": (stale_calibration, 2), "silent": (silent_bus, 3)}
    with ProcessPoolExecutor(max_workers=len(jobs), mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {name: pool.submit(fn, arg) for name, (fn, arg) in jobs.items()}
        return {name: future.result() for name, future in futures.items()}


@pytest.mark.parametrize("copy", ["lifecycle_0", "lifecycle_1"])
def test_cold_start_runs_every_step_and_leaves_a_unit_homed_and_calibrated(twin_runs, copy):
    cold = twin_runs[copy]["calls"]["cold"]
    assert cold["ready"] is True, cold
    assert cold["actions"] == COLD
    assert cold["homed"] and cold["calibrated"]
    assert cold["zero_err_deg"] <= ZERO_GATE_DEG
    assert cold["generation"] == 1
    assert cold["effort_breaches"] == 0


@pytest.mark.parametrize("copy", ["lifecycle_0", "lifecycle_1"])
def test_warm_restart_on_the_twin_is_ready_with_zero_motion_and_the_same_records(twin_runs, copy):
    calls = twin_runs[copy]["calls"]
    warm = calls["warm"]
    assert warm["ready"] is True, warm
    assert warm["actions"] == []
    assert warm["writes"] == 0 and warm["travel_deg"] == 0.0
    assert warm["pointer"] == calls["cold"]["pointer"]


@pytest.mark.parametrize("copy", ["lifecycle_0", "lifecycle_1"])
def test_board_reboot_re_homes_only_and_keeps_the_calibration(twin_runs, copy):
    calls = twin_runs[copy]["calls"]
    reboot = calls["reboot"]
    assert reboot["ready"] is True, reboot
    assert reboot["actions"] == ["HomePendulum"]
    assert reboot["zero_err_deg"] <= ZERO_GATE_DEG
    assert reboot["generation"] == calls["cold"]["generation"] + 1
    assert reboot["pointer"]["calibration"] == calls["cold"]["pointer"]["calibration"]
    assert reboot["effort_breaches"] == 0


def test_a_stale_calibration_runs_the_calibration_and_its_check_only(twin_runs):
    run = twin_runs["stale"]
    assert run["cold"]["ready"] is True and run["cold"]["actions"] == COLD
    assert run["stale"]["ready"] is True, run["stale"]
    assert run["stale"]["actions"] == ["IdentifyPendulum", "VerifyPendulum"]
    assert run["homed_kept"] is True and run["writes"] > 0


def test_a_silent_bus_stops_the_tree_before_anything_moves(twin_runs):
    run = twin_runs["silent"]
    assert run["said"]["ready"] is False
    assert run["said"]["actions"] == []
    assert run["writes"] == 0 and run["records"] == []
    assert "CheckComms" in run["said"]["reason"]
