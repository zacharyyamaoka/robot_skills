#!/usr/bin/env python3
"""TuneGains dress rehearsal on the CAN 11 pendulum DEPLOYMENT's own twin (can11-r18a), both stages, twin and recorded files only.

    python3 /home/bam/bam_ws/src/core/robot_skills/examples/tune_gains_can11.py all       # every phase below (~1.5-2 h on a loaded host)
    python3 /home/bam/bam_ws/src/core/robot_skills/examples/tune_gains_can11.py bench     # one phase: parity targets bench bench-contract
                                                                                           # score deployed media (each resumes from RUN)

Zach, 2026-12-02 ("finish PID"): the PD auto-tune as a behaviour-tree skill you drop onto a robot and run, at the BENCH and at
DEPLOYMENT. This file is as close to "drop it on the robot and run it" as the rule allows WITHOUT hardware (PID tuning runs on real
actuators only with Zach's word, Oct 25 / Nov 13): the robot is a robot_bt `SequenceRobot` over a robot_msgs `HardwareInterface` whose
backend steps the deployment's twin of record ONE COMMAND PERIOD PER WRITE, and the skill is called exactly as on the real robot.

Two runs, kept side by side. The first (robot_skills 1f4c2c4, contract v1) found the skill broken on a real board: its bench died in
identification on the deployment's envelope, and it scored PD candidates with the board's hold integral on and wrote them with it off
(docs/tune_gains/can11-rehearsal-2026-12-02.json, top level). The skill was fixed against that (contract v1.1 §11 R1-R4, robot_skills
33ac846); this file now drives the fixed skill and writes under ``post_fix_33ac846`` (that key, and RUN below).

The robot (``Can11TwinBoard``): sim2real's ``RackTwinBackend`` (sim2real.hardware.mujoco: "JointTwin.replay's per-row loop as read() /
write()") on the TwinParameters bam_rack_twin.pendulum_twin.replay_setup draws for a 2026-12-02 held-out run (twin can11-r18a, its
drive at the run's bus, the board config at the run, the run's k = 5 offset ripple), plus what that backend cannot say: the board's
STORED gains as settings (``can11_hinge.kp_nm_rad`` / ``kd_nm_s_rad`` / ``ki_nm_rad_s`` / ``ilimit_nm``, SI, contract §6), the runner's
per-command gain scale (kp_scale = kd_scale = 2.0: a command that names no gain runs stored x 2) and the runner's hold integral
(moteus ilimit_scale per command: 0 while the target moves, 1 while it stands still, bam_rack_twin.hardware.experiments IlimitSchedule).
``parity`` proves it: one real run's logged command stream through it, row by row, equals pendulum_twin.replay bit for bit.

WHY stored gains with a scale (contract §11 R4): the board stores 800 / 12 N.m/rev (127.3 N.m/rad, 1.91 N.m.s/rad); the runner's x2.0
makes the joint RUN 254.6 / 3.82. The targets entry says so (``command_gain_scale`` {kp: 2, kd: 2}), and the skill must store
effective / 2 when it writes: this rehearsal exercises that write path.

Phases (artifacts in RUN = reports/media/tune-gains-can11-2026-12-02/post_fix_33ac846/, gitignored):
  parity          the backend against pendulum_twin.replay on one 2026-12-02 run (bit equality), and its speed
  targets         the GIVEN model (``save_targets``): twin can11-r18a's own terms in board torque units, the board loop as the twin runs
                  it, the deployment's feed-forward as the runner sends it, the deployment's envelope, the runner's command gain scale.
                  Given model = twin: no hidden mismatch here (the acceptance ruler covered mismatch)
  bench           ``run_tune_gains(robot, stage="bench")`` from the as-found board (stored 800 / 12, x2.0 per command, ki 16000, ilimit
                  1.0) on the DEPLOYMENT's envelope (origin 0.263 rad, travel 3.045 rad, 683 deg/s), the tree traced (robot_bt trace.jsonl)
  bench-contract  the same on the contract's own CAN 11 envelope (docs/TUNE_GAINS_CONTRACT.md §8: bottom + 0.5 rad, 0.5 rad, 3 rad/s),
                  its own targets file
  score           per bench, the board AS LEFT (read back: stored x 2, its integral as read back) against what the tune reported: on
                  the tune's own held-out tapes (from its TuningLog, its repeats) the measured cost of the board as left against the
                  cost the report claims; then (i) as found with the hold integral as the runner sends it, (left) the board as left,
                  (iii) the tuned kp / kd with the as-found hold integral, on pidtuna evaluation tapes seed 7 (the tune chose on 0,
                  verified on 1, compared on 2) through the robot, and on the deployment's own held-out suite (each of the 35
                  2026-12-02 runs' logged command stream, per command, its own twin setup)
  deployed        ``run_tune_gains(robot, stage="deployed", logs=...)``: the 35 real 2026-12-02 held-out logs at 800 / 12
                  (real_logs_check.load_pendulum_logs -> pidtuna Traces on "samples" tapes -> deployed.save_logs), compared with
                  docs/tune_gains/real_logs_check.py's verdict
  media           plots, the robot_bt viewer of a bench trace, the tree SVGs, RUN/results.json, and the ``post_fix_33ac846`` block of
                  docs/tune_gains/can11-rehearsal-2026-12-02.json (the pre-fix top level is kept as it was)

Nothing here opens a device: BAM_LANE_NO_DEVICES=1, the backend is MuJoCo, the logs are files. It runs inside the pinned rack runner
tree's venv (bam_rack_twin + MuJoCo + sim2real) without writing into it (no bytecode), re-executing itself there as
docs/tune_gains/real_logs_check.py does, and never touches /archive/datasets/bam_rig/runtime/armhold-* trees.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent  # the real path (/home/bam/robot_skills is a symlink to it)
RUNNER_TREE = Path("/archive/datasets/bam_rig/rack_2026-11-30/runner_tree_bcfa5afe0")  # deployment config.hardware.Runner.tree
RUNNER_PY = RUNNER_TREE / "src/dev/bam_rack_twin/.venv/bin/python"
SOURCES = (Path("/home/bam/bam_ws/src/core/pidtuna/src"), Path("/home/bam/bam_ws/src/core/robot_behaviour_tree/src"), REPO / "src")


def _reexec_if_needed() -> None:
    """Re-run this file under the runner tree's venv when the twin's packages are not importable here (real_logs_check's technique)."""

    needed = ("numpy", "matplotlib", "bam_rack_twin", "mujoco", "sim2real")
    if all(importlib.util.find_spec(name) is not None for name in needed):
        return
    if os.environ.get("TUNE_GAINS_CAN11_REEXEC") or not RUNNER_PY.exists():
        missing = [name for name in needed if importlib.util.find_spec(name) is None]
        raise SystemExit(f"missing {missing} and no runner venv at {RUNNER_PY}")
    # WHY no bytecode: the venv's sources are the rack runner's pinned tree; a rehearsal must not write into it
    env = {**os.environ, "TUNE_GAINS_CAN11_REEXEC": "1", "BAM_LANE_NO_DEVICES": "1", "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop("VIRTUAL_ENV", None)
    os.execve(str(RUNNER_PY), [str(RUNNER_PY), str(Path(__file__).resolve()), *sys.argv[1:]], env)


if __name__ == "__main__":
    _reexec_if_needed()

os.environ.setdefault("BAM_LANE_NO_DEVICES", "1")  # WHY: belt and braces - nothing in this file may ever open a device
os.environ.setdefault("PIDTUNA_WORKERS", "2")  # the deployed stage's ServoSim twin; the host is memory-tight (2 at most)
for _source in reversed(SOURCES):
    if str(_source) not in sys.path:
        sys.path.insert(0, str(_source))

import argparse  # noqa: E402
import contextlib  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import types  # noqa: E402
from collections.abc import Mapping, Sequence  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

DEG = 180.0 / math.pi
TAU = 2.0 * math.pi
OUT = REPO / "reports" / "media" / "tune-gains-can11-2026-12-02"  # gitignored
KEY = REPO / "docs" / "tune_gains" / "can11-rehearsal-2026-12-02.json"  # the key numbers, committed
REAL_LOGS_KEY = REPO / "docs" / "tune_gains" / "results-2026-12-02.json"  # real_logs_check's committed numbers (its "stay")
SCENES = OUT / "scenes"
POST_KEY = "post_fix_33ac846"  # the fixed skill's run (contract v1.1 §11), beside the pre-fix one (the KEY file's top level)
SKILL_COMMIT = "33ac846"  # robot_skills: TuneGains v1.1; ``skill_check`` says whether the skill run here is that code
RUN = OUT / POST_KEY  # this run's artifacts (the pre-fix run's stay where they were, in OUT)
SKILL_PATHS = ("src/robot_skills/skills/tune_gains", "src/robot_skills/skills/leaves", "src/robot_skills/skills/trees",
               "src/robot_skills/tasks/trees")

JOINT = "can11_hinge"  # the twin's hinge name (sim2real.hardware.pendulum.JOINT; bam_rack_twin JOINT[11])
CAN_ID = 11
TWIN = "can11-r18a"  # the twin of record (deployment config.hardware.Runner.twin)
LATEST = Path("/archive/datasets/bam_rig/rack_2026-12-02/can11_heldout_1202")  # the 35 held-out runs at 800 / 12, 2026-12-02 20:22-20:56Z

# The deployment (bam_ws origin/main src/deployments/pendulum_can11/config/hardware.py; ``deployment_check`` re-reads it from origin/main)
BOARD = {"kp": 800.0, "kd": 12.0, "ki": 16000.0, "ilimit": 1.0}  # Controller: servo.pid_position.* as flashed 2026-11-30T09:22:59Z (per rev)
RUNNER_SCALES = (2.0, 2.0)  # kp_scale_cmd / kd_scale_cmd on every command (every 2026-12-02 log's args)
INTEGRAL_MOVING, INTEGRAL_HOLD = 0.0, 1.0  # ilimit_scale_cmd / ilimit_scale_hold (every 2026-12-02 log's args)
STILL_RAD_S = 1e-9  # the runner's "target stands still" (bam_rack_twin.hardware.experiments.STILL_RAD_S)
ORIGIN_RAD = 0.263  # Controller.bottom_board_rad: every CAN 11 plan's origin_rad since 11-18; the suite's tapes are written about it
WINDOW_BOARD_RAD = (-3.0563, 3.3082)  # Controller.window_board_rad (filmed gravity sweeps 2026-11-18)
TRAVEL_RAD = min(WINDOW_BOARD_RAD[1] - ORIGIN_RAD, ORIGIN_RAD - WINDOW_BOARD_RAD[0])  # pidtuna's travel is symmetric: the nearer edge
MAX_SPEED_RAD_S = 683.0 / DEG  # Limits.velocity: MEASURED 2026-11-30, 683 deg/s, complete, 0 faults
TORQUE_CAP_NM = 12.6  # Controller.torque_cap_nm = the runner's cap (datasheet 1.3 N.m x 10 x 0.97)
COMMAND_RATE_HZ = 100.0  # the runner's samples rate
COUNTS_PER_OUTPUT_REV = 16384.0 * 10.0  # the board's encoder at the output (real_logs_check.board_loop)
COMMAND_GAIN_SCALE = {"kp": RUNNER_SCALES[0], "kd": RUNNER_SCALES[1]}  # the targets entry's command_gain_scale (contract §11 R4)
# The bench runs, one targets file each (the deployed stage uses "deployment"'s: its envelope must cover the logs it replays):
#   deployment  the deployment's own envelope (above): what "drop it on the robot" states
#   contract    the contract's own CAN 11 envelope (docs/TUNE_GAINS_CONTRACT.md §8: origin = bottom + 0.5 rad, travel 0.5 rad, 3 rad/s)
BENCHES = {"deployment": ("bench", None),
           "contract": ("bench-contract", {"origin_rad": ORIGIN_RAD + 0.5, "travel_rad": 0.5, "max_speed_rad_s": 3.0})}
HELD_OUT_SEED = 7  # pidtuna evaluation tapes the tune never saw (it chose on 0, verified on 1; the skill compared on 2)


# ------------------------------------------------------------------------------------------------------------------- helpers
def _rlc():
    """docs/tune_gains/real_logs_check.py as a module (its loaders, its metrics); importing it never re-executes anything."""

    if "real_logs_check" in sys.modules:
        return sys.modules["real_logs_check"]
    spec = importlib.util.spec_from_file_location("real_logs_check", REPO / "docs" / "tune_gains" / "real_logs_check.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["real_logs_check"] = module
    spec.loader.exec_module(module)
    return module


def jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): jsonable(v) for k, v in value.items() if not str(k).startswith("_")}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, (np.floating, np.integer)):
        return jsonable(value.item())
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return jsonable(dataclasses.asdict(value))
    return value


def write_json(path: Path, value: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(value), indent=1) + "\n")
    return path


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text())


def reference_run() -> Path:
    """The run whose twin setup the bench robot is: the first 2026-12-02 held-out run (b1 s01), the latest board, bus and ripple."""

    return _rlc().latest_runs(False)[0]


def deployment_check() -> dict[str, Any]:
    """The deployment's config as bam_ws origin/main holds it, against the constants above (a mismatch is reported, never silently used)."""

    try:
        text = subprocess.run(["git", "-C", "/home/bam/bam_ws", "show", "origin/main:src/deployments/pendulum_can11/config/hardware.py"],
                              capture_output=True, text=True, check=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError) as error:
        return {"read": False, "error": repr(error)}
    module = types.ModuleType("pendulum_can11_config_hardware")
    sys.modules[module.__name__] = module  # WHY: dataclasses resolve their module while the class body runs
    try:
        exec(compile(text, "origin/main:src/deployments/pendulum_can11/config/hardware.py", "exec"), module.__dict__)  # noqa: S102
    finally:
        sys.modules.pop(module.__name__, None)
    controller, limits, runner = module.CONTROLLER, module.LIMITS, module.RUNNER
    found = {"kp": controller.kp, "kd": controller.kd, "ki": controller.ki, "ilimit": controller.ilimit, "bottom_board_rad": controller.bottom_board_rad,
             "window_board_rad": list(controller.window_board_rad), "torque_cap_nm": controller.torque_cap_nm, "velocity_rad_s": limits.velocity.value,
             "twin": runner.twin, "runner_tree": str(runner.tree)}
    used = {**BOARD, "bottom_board_rad": ORIGIN_RAD, "window_board_rad": list(WINDOW_BOARD_RAD), "torque_cap_nm": TORQUE_CAP_NM,
            "velocity_rad_s": MAX_SPEED_RAD_S, "twin": TWIN, "runner_tree": str(RUNNER_TREE)}
    differ = {k: (used[k], found[k]) for k in used if (abs(used[k] - found[k]) > 1e-9 if isinstance(used[k], float) else used[k] != found[k])}
    return {"read": True, "found": found, "differ": differ}


def skill_check() -> dict[str, Any]:
    """Whether the skill this process runs is robot_skills SKILL_COMMIT's (its tune_gains package, leaves and trees unchanged since)."""

    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=60).stdout.strip()
    changed = subprocess.run(["git", "-C", str(REPO), "diff", "--name-only", SKILL_COMMIT, "--", *SKILL_PATHS], capture_output=True, text=True,
                             timeout=60).stdout.split()
    last = subprocess.run(["git", "-C", str(REPO), "log", "-1", "--format=%h %s", "--", *SKILL_PATHS], capture_output=True, text=True,
                          timeout=60).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--", *SKILL_PATHS], capture_output=True, text=True, timeout=60).stdout.split("\n")
    return {"head": head, "skill_commit": SKILL_COMMIT, "skill_changed_since": changed, "same_skill": not changed,
            "skill_last_commit": last, "skill_uncommitted": [line for line in dirty if line.strip()]}


# ------------------------------------------------------------------------------------------------------- the robot (twin board)
def twin_setup(npz: str | Path):
    """(real run, its OutputRun, label, TwinParameters, bus_v): bam_rack_twin.pendulum_twin.replay_setup, the deployment's own twin setup."""

    from bam_rack_twin import pendulum_twin as pt

    return pt.replay_setup("can11", Path(npz), twin=TWIN)


@dataclass(frozen=True)
class Can11TwinBoard:
    """A robot_msgs BackendConfig: CAN 11's board on twin can11-r18a, one command period per write (module docstring).

    `twin` a bam_rack_twin TwinParameters; `pid` the flashed board (moteus_servo MoteusPidConfig, output frame, per rev): the twin's
    PID runs it, and each command's kp_scale / kd_scale / ilimit_scale are taken relative to it. The four settings are the board's
    STORED values, SI at the output; `command_scale` is the runner's per-command (kp, kd) scale: a command that names no gain runs
    stored x scale, a command that names one runs it as named (effective)."""

    twin: Any
    pid: Any
    kp_nm_rad: float
    kd_nm_s_rad: float
    ki_nm_rad_s: float
    ilimit_nm: float
    command_scale: tuple[float, float] = RUNNER_SCALES
    integral_moving: float = INTEGRAL_MOVING
    integral_hold: float = INTEGRAL_HOLD
    period_s: float = 1.0 / COMMAND_RATE_HZ
    cap_nm: float = TORQUE_CAP_NM
    initial_rad: float | None = None  # None: the twin's gravity bottom (a robot is found hanging there, at rest)
    clock: str = "steps"  # "stamps": a logged tape on its own clock (sim2real.hardware.tape.play)
    watchdog_s: float = 0.25  # the runner's watchdog_timeout (every 2026-12-02 log's semantics)
    scene_dir: str = str(SCENES)
    record_integral: bool = False

    def settings(self) -> dict[str, Any]:
        from dataclass_values import Value

        return {
            f"{JOINT}.kp_nm_rad": Value(float(self.kp_nm_rad), "N.m/rad", low=0.0, source="stored position-loop kp: servo.pid_position.kp / 2 pi"),
            f"{JOINT}.kd_nm_s_rad": Value(float(self.kd_nm_s_rad), "N.m.s/rad", low=0.0, source="stored position-loop kd: servo.pid_position.kd / 2 pi"),
            f"{JOINT}.ki_nm_rad_s": Value(float(self.ki_nm_rad_s), "N.m/(rad.s)", low=0.0, source="servo.pid_position.ki / 2 pi (flashed)"),
            # WHY high = the flashed ilimit: the runner's ilimit_scale lies in [0, 1] of servo.pid_position.ilimit (experiments.check_ilimit)
            f"{JOINT}.ilimit_nm": Value(float(self.ilimit_nm), "N.m", low=0.0, high=float(self.pid.ilimit),
                                        source="servo.pid_position.ilimit x the runner's integral share"),
        }

    def build(self, rd: Any, config: Any, parameters: Any = None) -> Can11Board:
        from sim2real.hardware.mujoco import MujocoConfig

        inner = MujocoConfig(period_s=self.period_s, initial_rad=self.initial_rad, integral_scale=0.0, watchdog_s=self.watchdog_s, pid=self.pid,
                             cap_nm=self.cap_nm, clock=self.clock, scene_dir=self.scene_dir).build(rd, config, self.twin)
        return Can11Board(inner, self, config.joints.names[0])


class Can11Board:
    """sim2real's RackTwinBackend plus the board's gain settings and the runner's hold integral (a robot_msgs HardwareBackend)."""

    simulated = True

    def __init__(self, inner: Any, config: Can11TwinBoard, joint: str) -> None:
        self.inner, self.config, self.joint = inner, config, joint
        self.period_s = float(inner.period_s)
        self.kp, self.kd = float(config.kp_nm_rad), float(config.kd_nm_s_rad)
        self.ki, self.ilimit = float(config.ki_nm_rad_s), float(config.ilimit_nm)
        self.writes = 0
        self.configures = 0
        self.configured: list[dict[str, float]] = []
        self.integral_rows: list[float] = []
        self.hold_writes = 0

    def read(self):
        return self.inner.read()

    @staticmethod
    def _still(command: Any) -> bool:
        """The runner's rule (IlimitSchedule): the target stands still when its position is finite and |qd_target| < 1e-9."""

        position = float(command.position[0])
        velocity = float(command.velocity[0]) if command.velocity is not None else math.nan
        return math.isfinite(position) and math.isfinite(velocity) and abs(velocity) < STILL_RAD_S

    def write(self, command: Any, defines: Mapping[str, float] | None = None) -> None:
        # WHY explicit gains on every command: the inner backend's "board default" is the flashed gain at scale 1; this board's default
        # is its stored kp / kd x the runner's per-command scale, so a NaN stiffness / damping is filled with that here
        scale_kp, scale_kd = self.config.command_scale
        stiffness = self.kp * scale_kp if command.stiffness is None or math.isnan(float(command.stiffness[0])) else float(command.stiffness[0])
        damping = self.kd * scale_kd if command.damping is None or math.isnan(float(command.damping[0])) else float(command.damping[0])
        command = dataclasses.replace(command, stiffness=np.array([stiffness]), damping=np.array([damping]))
        flashed = float(self.config.pid.ilimit)
        share = self.ilimit / flashed if flashed else 0.0
        still = self._still(command)
        scale = (self.config.integral_hold if still else self.config.integral_moving) * share
        self.hold_writes += int(still)
        if self.config.record_integral:
            self.integral_rows.append(scale)
        # WHY the inner config per write: RackTwinBackend reads its integral scale from its config at each write (one per run there);
        # the runner sends one per command
        self.inner.config = dataclasses.replace(self.inner.config, integral_scale=float(scale))
        self.inner.write(command, defines)
        self.writes += 1

    def advance(self, t: float) -> None:
        self.inner.advance(t)

    def settings(self) -> dict[str, float]:
        return {f"{self.joint}.kp_nm_rad": self.kp, f"{self.joint}.kd_nm_s_rad": self.kd, f"{self.joint}.ki_nm_rad_s": self.ki,
                f"{self.joint}.ilimit_nm": self.ilimit}

    def configure(self, **values: float) -> None:
        for name, value in values.items():
            if name == f"{self.joint}.kp_nm_rad":
                self.kp = float(value)
            elif name == f"{self.joint}.kd_nm_s_rad":
                self.kd = float(value)
            elif name == f"{self.joint}.ilimit_nm":
                self.ilimit = float(value)
            elif name == f"{self.joint}.ki_nm_rad_s":
                if float(value) != self.ki:
                    raise ValueError("ki is the flashed board's here (a new ki is a new PID config: rebuild the twin)")
            else:
                raise ValueError(f"no setting {name!r} on CAN 11's board")
        self.configures += 1
        self.configured.append({name: float(value) for name, value in values.items()})

    def meta(self) -> dict[str, Any]:
        return {**self.inner.meta(), "backend": "examples/tune_gains_can11.py Can11Board over sim2real.hardware.mujoco.RackTwinBackend",
                "board_settings": self.settings()}

    def close(self) -> None:
        self.inner.close()


def as_found(pid: Any = None) -> dict[str, Any]:
    """The board as the deployment runs it, SI at the output: STORED (the flashed registers / 2 pi), EFFECTIVE (stored x the runner's
    per-command scale: what the joint runs), and the integral (ki per rad, ilimit as flashed)."""

    board = BOARD if pid is None else {"kp": pid.kp, "kd": pid.kd, "ki": pid.ki, "ilimit": pid.ilimit}
    stored = {"kp": board["kp"] / TAU, "kd": board["kd"] / TAU}
    return {"stored": stored, "effective": {"kp": stored["kp"] * RUNNER_SCALES[0], "kd": stored["kd"] * RUNNER_SCALES[1]},
            "ki": board["ki"] / TAU, "ilimit": board["ilimit"]}


def board_kwargs(effective: Mapping[str, float]) -> dict[str, float]:
    """make_robot's board for a controller given in EFFECTIVE gains: stored = effective / the runner's scale, its ilimit."""

    return {"kp_stored": float(effective["kp"]) / RUNNER_SCALES[0], "kd_stored": float(effective["kd"]) / RUNNER_SCALES[1],
            "ilimit": float(effective["ilimit"])}


def make_robot(parameters: Any, pid: Any, *, kp_stored: float, kd_stored: float, ilimit: float, command_scale: tuple[float, float] = RUNNER_SCALES,
               clock: str = "steps", initial_rad: float | None = None, watchdog_s: float = 0.25, record_integral: bool = False):
    """(robot, interface): a robot_bt SequenceRobot over a robot_msgs HardwareInterface on Can11TwinBoard (the ruler's wiring pattern)."""

    from robot_behaviour_tree.robot import SequenceRobot
    from robot_msgs.control import HardwareInterface, JointTable
    from robot_msgs.control import Servo as TableServo
    from robot_msgs.robot import RobotConfig, RobotCopy

    board = Can11TwinBoard(twin=parameters, pid=pid, kp_nm_rad=kp_stored, kd_nm_s_rad=kd_stored, ki_nm_rad_s=float(pid.ki) / TAU, ilimit_nm=ilimit,
                           command_scale=tuple(float(value) for value in command_scale), clock=clock, initial_rad=initial_rad, watchdog_s=watchdog_s,
                           record_integral=record_integral)
    # WHY bus "sim": a simulated copy; the real copy's bus and device (sim2real.hardware.pendulum.ROBOT_CONFIG) are never named here
    config = RobotConfig.for_hardware("pendulum_can11_twin", JointTable(bus="sim", joints={JOINT: TableServo(can_id=CAN_ID)}))
    description = {"name": "pendulum_can11 (twin can11-r18a, sim copy)", "joints": [JOINT], "board": "moteus r4.11, 10:1 planetary",
                   "twin": str(parameters.version)}
    interface = HardwareInterface.from_robot_description(description, board, config=config)
    robot = SequenceRobot(RobotCopy(description, config, None), joints=interface, devices={"joints": interface})
    return robot, interface


def found_robot(parameters: Any, pid: Any):
    """The robot with its board as found: stored 800 / 12 (SI), x2.0 per command, ki 16000, ilimit 1.0."""

    found = as_found(pid)
    return make_robot(parameters, pid, kp_stored=found["stored"]["kp"], kd_stored=found["stored"]["kd"], ilimit=found["ilimit"])


# ---------------------------------------------------------------------------------------------------------------- the given model
def runner_feedforward(npz: str | Path):
    """The deployment's feed-forward as the runner sends it (the run's args): gravity G sin(q - bottom) + J qdd + Fc tanh(qd / band) + b qd
    on the reference. ``parity`` / ``targets`` check it against the run's logged ff_model_nm."""

    from pidtuna import Feedforward

    args = json.loads(Path(npz).with_suffix(".json").read_text())["args"]
    gravity, bottom = float(args["ff_gravity_nm"]), float(args["ff_gravity_bottom_rad"])
    return Feedforward(coulomb_nm=float(args["ff_coulomb_nm"]), band_rad_s=float(args["ff_band_rad_s"]), viscous_nm_s_rad=float(args["ff_viscous_nm_per_rad_s"]),
                       inertia_kg_m2=float(args["ff_inertia_kg_m2"]), gravity_sin_nm=gravity * math.cos(bottom), gravity_cos_nm=-gravity * math.sin(bottom)), args


def given_servo(parameters: Any, axis_inertia_kg_m2: float, pid: Any, feedforward: Any, *, envelope: Mapping[str, float] | None = None):
    """The targets-file entry for CAN 11 (contract §2): twin can11-r18a's own terms, the board loop as the twin runs it, the deployment's
    feed-forward and envelope. Its gains field is the as-found board's (the skill reads the board, never this)."""

    from bam_rack_twin.twin import MOTEUS_CONTROL_RATE_HZ
    from pidtuna import Envelope, Gains, PlantModel, Servo
    from pidtuna.analytic import LoopModel

    envelope = dict(envelope or {"origin_rad": ORIGIN_RAD, "travel_rad": TRAVEL_RAD, "max_speed_rad_s": MAX_SPEED_RAD_S})
    origin = float(envelope["origin_rad"])
    scale = float(parameters.torque_scale or 1.0)
    lugre = parameters.friction_lugre
    gravity, bottom = float(parameters.gravity_nm) / scale, float(parameters.gravity_bottom_rad)
    model = PlantModel(inertia_kg_m2=float(axis_inertia_kg_m2) / scale, viscous_nm_s_rad=float(parameters.damping_nm_s_rad) / scale,
                       coulomb_nm=float(lugre.coulomb_nm) / scale, gravity_sin_nm=gravity * math.cos(bottom), gravity_cos_nm=-gravity * math.sin(bottom),
                       source=f"twin {TWIN} ({parameters.version}), board torque units (each term / torque_scale {scale:g}): J = the MuJoCo axis "
                              f"inertia, b = its joint damping, Fc = its LuGre sliding level, gravity {gravity:.5g} N.m about its bottom {bottom:g} rad. "
                              "GIVEN = TWIN: no hidden mismatch (the acceptance ruler covered mismatch)")
    model = dataclasses.replace(model, stiffness_nm_rad=model.gravity_stiffness_at(origin))
    load = model.gravity_sin_nm * math.sin(origin) + model.gravity_cos_nm * math.cos(origin)
    # WHY 15 kHz: the twin's PD acts on the true velocity (encoder_pll_hz None); a LoopModel needs a finite filter, so "none" is stated
    # as the control loop's Nyquist. WHY the board's counts: the twin does not quantize; pidtuna reads the count only as a bound
    loop = LoopModel(delay_s=float(parameters.command_delay_s or 0.0), torque_bandwidth_hz=float(parameters.current_loop_hz),
                     velocity_filter_hz=MOTEUS_CONTROL_RATE_HZ / 2.0, loop_hz=MOTEUS_CONTROL_RATE_HZ, velocity_noise_rad_s=0.0,
                     position_quantum_rad=TAU / COUNTS_PER_OUTPUT_REV, torque_cap_nm=TORQUE_CAP_NM, travel=float(envelope["travel_rad"]),
                     gravity_load_nm=load, origin_rad=origin)
    found = as_found(pid)
    notes = (
        f"GIVEN MODEL = TWIN {TWIN} (rehearsal 2026-12-02): the priors and the loop are the twin's own terms; there is no hidden mismatch here "
        "(the acceptance ruler, tests/acceptance/test_tune_gains_skill.py, covered mismatch).",
        "Twin terms a PlantModel cannot carry (in the twin only): LuGre bristles (static "
        f"{lugre.static_nm:g} N.m, Stribeck {lugre.stribeck_speed_rad_s:g} rad/s, bristle damping {lugre.damping_nm_s_rad:g}), the k = 5 rotor "
        f"ripple (per run), the torque curve ({parameters.torque_curve}), the drive's current / voltage / power ceilings; torque_scale "
        f"{scale:g} is divided out (the model is in board torque).",
        "Board loop as the twin runs it: moteus PID at 30 kHz, no command delay, a 200 Hz current loop, no encoder PLL and no sensor noise "
        "(the real board runs a 200 Hz PLL and reads ~counts of noise: NOT in this model); velocity filter stated at 15 kHz = none below "
        "the loop's Nyquist; counts = the board's 16384 x 10 per output rev (a bound only: the twin does not quantize).",
        "Feed-forward = the deployment's as the runner sends it (every 2026-12-02 held-out command's ff_* args), NOT the twin's model.",
        f"Envelope: origin {origin:g} rad, travel {envelope['travel_rad']:.4g} rad, {envelope['max_speed_rad_s']:.4g} rad/s, cap {TORQUE_CAP_NM} N.m.",
        f"The runner multiplies the board's stored kp / kd by {RUNNER_SCALES[0]:g} / {RUNNER_SCALES[1]:g} on every command (command_gain_scale): "
        "gains here and in memory are effective; the board stores effective / scale.",
    )
    return Servo(name=JOINT, gains=Gains(kp=found["effective"]["kp"], kd=found["effective"]["kd"], ki=found["ki"], ilimit=found["ilimit"]),
                 envelope=Envelope(travel_rad=float(envelope["travel_rad"]), max_speed_rad_s=float(envelope["max_speed_rad_s"]), origin_rad=origin),
                 torque_limit_nm=TORQUE_CAP_NM, command_rate_hz=COMMAND_RATE_HZ, can_id=CAN_ID,
                 part="moteus r4.11 + JMC 60ASM200 + StepperOnline AD60-G10-D14 10:1 (twin can11-r18a)", priors=model, feedforward=feedforward,
                 notes=notes, loop=loop)


def build_targets(folder: Path, *, envelope: Mapping[str, float] | None = None) -> dict[str, Any]:
    """Write the targets file into `folder` (save_targets) and return what it was built from."""

    from robot_skills.skills import tune_gains

    npz = reference_run()
    real, run, label, parameters, bus_v = twin_setup(npz)
    pid = run.station.output_pid()
    feedforward, args = runner_feedforward(npz)
    robot, interface = found_robot(parameters, pid)
    axis_inertia = float(interface.backend.inner.twin.axis_inertia_kg_m2)
    interface.close()
    servo = given_servo(parameters, axis_inertia, pid, feedforward, envelope=envelope)
    path = folder / "pid_targets.json"
    # WHY via a fresh file and a rename only when it differs: another phase (deployed) may be reading the same targets file, and
    # save_targets truncates before it writes; a rerun that builds the same model leaves the file (and its digest) untouched
    fresh = tune_gains.save_targets(folder / "pid_targets.json.new", [servo], command_gain_scale={JOINT: COMMAND_GAIN_SCALE})
    if path.is_file() and path.read_bytes() == fresh.read_bytes():
        fresh.unlink()
    else:
        os.replace(fresh, path)
    loaded = tune_gains.load_targets(path)[JOINT]
    return {"path": str(path), "model_digest": tune_gains.model_digest(path), "reference_run": str(npz), "twin_label": label,
            "twin_version": parameters.version, "bus_v": bus_v, "board_pid": dataclasses.asdict(pid), "axis_inertia_kg_m2": axis_inertia,
            "torque_scale": parameters.torque_scale, "runner_ff_args": {k: v for k, v in args.items() if k.startswith("ff_")},
            "command_gain_scale": tune_gains.targets.load_gain_scales(path)[JOINT].as_dict(), "servo": tune_gains.targets.servo_document(loaded)}


# ---------------------------------------------------------------------------------------------------------------- phases
def phase_parity(npz: str | Path | None = None) -> dict[str, Any]:
    """One real run's logged command stream through the backend, per command on its own clock, against pendulum_twin.replay."""

    from bam_rack_twin import pendulum_twin as pt
    from bam_rack_twin import twin as rack
    from sim2real.hardware import tape

    npz = Path(npz or reference_run())
    real, run, label, parameters, bus_v = twin_setup(npz)
    pid = run.station.output_pid()
    played = pt.as_sent(run)
    semantics = real.semantics
    robot, interface = make_robot(parameters, pid, kp_stored=pid.kp / TAU, kd_stored=pid.kd / TAU, ilimit=pid.ilimit,
                                  command_scale=(semantics.kp_scale, semantics.kd_scale), clock="stamps", initial_rad=float(played.q[0]),
                                  watchdog_s=semantics.watchdog_timeout_s, record_integral=True)
    began = time.perf_counter()
    ours = tape.play(interface, played, pid=pid)
    seconds_ours = time.perf_counter() - began
    rows = np.asarray(interface.backend.integral_rows)
    interface.close()
    logged = np.asarray(rack.logged_ilimit_scale(played.run.arrays, semantics, rows=played.t.size))[: rows.size]
    began = time.perf_counter()
    theirs = pt.replay("can11", npz, twin=TWIN, scene_dir=SCENES)
    seconds_theirs = time.perf_counter() - began
    feedforward, _ = runner_feedforward(npz)
    with np.load(npz) as archive:
        ff_model = np.asarray(archive["ff_model_nm"], float)
        q_ref, qd_ref = np.asarray(archive["q_target"], float), np.asarray(archive["qd_target"], float)
        t = np.asarray(archive["t"], float)
    qdd = np.gradient(qd_ref, t)
    rebuilt = feedforward.torque(q_ref, 0.0 * qd_ref, qdd)  # gravity + inertia only: ff_model_nm's two terms
    finite = np.isfinite(ff_model)
    return {"run": str(npz), "twin_label": label, "rows": int(played.t.size), "sim_s": float(played.t[-1] - played.t[0]),
            "max_abs_dq_rad": float(np.max(np.abs(ours.q - theirs["q"]))), "max_abs_dqd_rad_s": float(np.max(np.abs(ours.qd - theirs["qd"]))),
            "max_abs_dtau_nm": float(np.max(np.abs(ours.tau - theirs["tau"]))),
            "integral_schedule_equals_logged": bool(np.array_equal(rows, logged)), "integral_values": sorted(set(rows.tolist())),
            "wall_s_per_sim_s": seconds_ours / float(played.t[-1] - played.t[0]), "seconds_ours": seconds_ours, "seconds_pt_replay": seconds_theirs,
            "runner_ff_check": {"what": "the targets' feed-forward (gravity + inertia terms) against the run's logged ff_model_nm; the inertia term "
                                        "uses a numerical qdd here, the runner its plan's analytic one",
                                "rms_nm": float(np.sqrt(np.mean((rebuilt[finite] - ff_model[finite]) ** 2))),
                                "max_nm": float(np.max(np.abs(rebuilt[finite] - ff_model[finite])))}}


@contextlib.contextmanager
def traced(path: Path):
    """Every BehaviorTree built inside writes its ticks to `path` (robot_bt's ``trace=``): run_tune_gains builds its tree in
    skills/leaves/_tune_gains_tree.py with no trace argument, so the engine class is wrapped here, in this process only. The skill is
    untouched."""

    import robot_behaviour_tree.run as engine

    original = engine.BehaviorTree

    class Traced(original):
        def __init__(self, repo, tree_id="Bringup", *, robot=None, trace=None):
            super().__init__(repo, tree_id, robot=robot, trace=trace if trace is not None else path)

    path.parent.mkdir(parents=True, exist_ok=True)
    engine.BehaviorTree = Traced
    try:
        yield path
    finally:
        engine.BehaviorTree = original


def phase_bench(variant: str = "deployment") -> dict[str, Any]:
    """run_tune_gains(stage="bench") on the twin robot from the as-found board: what it returns, the board's registers before and after
    (stored, and effective = stored x the command gain scale), every configure it sent, and the backend's own counts."""

    from robot_skills.skills import tune_gains

    name, envelope = BENCHES[variant]
    folder = RUN / name
    built = build_targets(folder, envelope=envelope)
    npz = Path(built["reference_run"])
    _, run, _, parameters, _ = twin_setup(npz)
    pid = run.station.output_pid()
    found = as_found(pid)
    robot, interface = found_robot(parameters, pid)
    board = interface.backend
    stored_before = {key: float(value) for key, value in board.settings().items()}
    targets_path = Path(built["path"])
    digest_before = tune_gains.model_digest(targets_path)
    bytes_before = targets_path.read_bytes()
    began = time.perf_counter()
    with traced(folder / "trace.jsonl"):
        result = tune_gains.run_tune_gains(robot, targets_path=targets_path, stage="bench", ledger_path=folder / "pid_tuning_ledger.jsonl")
    seconds = time.perf_counter() - began
    stored_after = {key: float(value) for key, value in board.settings().items()}
    scale = built["command_gain_scale"]
    effective_after = {"kp": stored_after[f"{JOINT}.kp_nm_rad"] * scale["kp"], "kd": stored_after[f"{JOINT}.kd_nm_s_rad"] * scale["kd"],
                       "ki": stored_after[f"{JOINT}.ki_nm_rad_s"], "ilimit": stored_after[f"{JOINT}.ilimit_nm"]}
    blackboard = dict(result.state.blackboard)
    memory = (blackboard.get("pid_gains") or {}).get(JOINT)
    joint = result.report.get("joints", {}).get(JOINT, {})
    gain_writes = [entry for entry in board.configured if any(key.endswith(("kp_nm_rad", "kd_nm_s_rad")) for key in entry)]
    integral_toggles = [entry for entry in board.configured if set(entry) == {f"{JOINT}.ilimit_nm"}]
    r4 = {"command_gain_scale": scale, "stored_before": stored_before, "stored_after": stored_after, "effective_after": effective_after,
          "memory": memory, "memory_is_stored_x_scale": bool(memory) and math.isclose(memory["kp"], effective_after["kp"], rel_tol=1e-9)
          and math.isclose(memory["kd"], effective_after["kd"], rel_tol=1e-9)}
    document = {"variant": variant, "skill": skill_check(), "seconds": seconds, "result": result.result, "report": result.report, "targets": built,
                "kept_as_found": joint.get("kept_as_found"), "board_as_found_at_end": stored_after == stored_before,
                "model_untouched": {"digest_before": digest_before, "digest_after": tune_gains.model_digest(targets_path),
                                    "bytes_equal": targets_path.read_bytes() == bytes_before},
                "board_after": stored_after, "r4": r4, "board_commands": board.writes, "board_hold_commands": board.hold_writes,
                "board_configures": board.configures, "board_gain_writes": gain_writes, "board_integral_toggles": len(integral_toggles),
                "board_configured_last": board.configured[-5:], "memory": {key: blackboard.get(key) for key in ("pid_gains", "pid_board_backup", "pid_tuning_ledger")},
                "trace": str(folder / "trace.jsonl"), "as_found": found}
    interface.close()
    write_json(folder / "bench.json", document)
    print(f"bench ({variant}): {result.result} in {seconds:.0f} s, {board.writes} commands, kept {joint.get('kept_as_found')}; as found "
          f"{joint.get('as_found')} -> {joint.get('deployed')}; board stored now {stored_after}", flush=True)
    return document


# ------------------------------------------------------------------------------------------------------------- scoring
CONTROLLER_WORDS = {"i": "as found: stored 800 / 12 x2.0 per command + the runner's hold integral (ilimit 1.0 at holds, ki 16000)",
                    "left": "the board AS LEFT by the bench: its registers read back (stored x 2.0), its integral as read back",
                    "iii": "the tune's reported kp / kd with the as-found hold integral on (ilimit 1.0 at holds)"}


def benches_done() -> dict[str, dict[str, Any]]:
    """{variant: bench.json} for every bench run that ended SUCCESS, in BENCHES' order."""

    out = {}
    for variant, (folder, _) in BENCHES.items():
        path = RUN / folder / "bench.json"
        if path.is_file():
            document = read_json(path)
            if document.get("result") == "SUCCESS":
                out[variant] = document
    return out


def controllers_of(bench: Mapping[str, Any], variant: str) -> dict[str, dict[str, float]]:
    """(i) as found, (left_<variant>) the board as the bench left it (read back), (iii_<variant>) the reported kp / kd + the hold
    integral. All EFFECTIVE gains (what the joint runs)."""

    found = bench["as_found"]
    left = bench["r4"]["effective_after"]
    tuned = bench["report"]["joints"][JOINT]["deployed"]
    return {"i": {"kp": found["effective"]["kp"], "kd": found["effective"]["kd"], "ilimit": found["ilimit"]},
            f"left_{variant}": {"kp": left["kp"], "kd": left["kd"], "ilimit": left["ilimit"]},
            f"iii_{variant}": {"kp": tuned["kp"], "kd": tuned["kd"], "ilimit": found["ilimit"]}}


def words(name: str) -> str:
    head, _, variant = name.partition("_")
    return CONTROLLER_WORDS.get(head, name) + (f" [bench {variant}]" if variant else "")


def _same(a: Mapping[str, float], b: Mapping[str, float]) -> bool:
    return all(math.isclose(float(a[key]), float(b[key]), rel_tol=1e-12, abs_tol=1e-15) for key in ("kp", "kd", "ilimit"))


def _unique(controllers: Mapping[str, Mapping[str, float]]) -> dict[str, str]:
    """{name: the name of the first controller identical to it} (an identical controller is played once)."""

    out: dict[str, str] = {}
    for name, gains in controllers.items():
        out[name] = next((other for other in out if out[other] == other and _same(controllers[other], gains)), name)
    return out


def _score_dict(score: Any) -> dict[str, Any]:
    return {"tracking_rms_deg": score.tracking_rms_mrad * DEG / 1000.0, "stop_p90_deg": score.stop_p90_mrad * DEG / 1000.0,
            "stop_max_deg": score.stop_max_mrad * DEG / 1000.0, "max_error_deg": score.max_error_mrad * DEG / 1000.0, "stops": score.stops,
            "ringing_deg": score.ringing_mrad * DEG / 1000.0, "chatter_nm": score.chatter_nm, "saturation": score.saturation,
            "complete": bool(score.complete)}


def play_on_robot(bench: Mapping[str, Any], gains: Mapping[str, float], tapes: Sequence[Any], repeats: int):
    """(pidtuna Score, traces): `tapes` played through a fresh twin robot whose board runs `gains` (effective kp / kd per command, the
    board's stored gains = effective / 2.0, its ilimit), the targets' feed-forward on. No integral toggle: the board runs as set."""

    from pidtuna.tune import evaluate
    from pidtuna.types import Controller, Gains
    from robot_skills.skills import tune_gains
    from robot_skills.skills.tune_gains.plant import RobotPlant

    servo = tune_gains.load_targets(bench["targets"]["path"])[JOINT]
    _, run, _, parameters, _ = twin_setup(Path(bench["targets"]["reference_run"]))
    pid = run.station.output_pid()
    robot, interface = make_robot(parameters, pid, **board_kwargs(gains))
    try:
        plant = RobotPlant(robot, servo.with_gains(Gains(kp=gains["kp"], kd=gains["kd"])))
        (score, traces), = evaluate(plant, [Controller(Gains(kp=gains["kp"], kd=gains["kd"]), servo.feedforward)], list(tapes), repeats)
        return score, traces, {"commands": interface.backend.writes, "hold_commands": interface.backend.hold_writes, "aborts": plant.aborts}
    finally:
        interface.close()


def claim_check(bench: Mapping[str, Any], variant: str) -> dict[str, Any]:
    """The board AS LEFT against what the tune reported, on the tune's own held-out tapes (its TuningLog's verify tapes, eased as it
    eased them, its repeats): the cost the report claims (its after vs its before) and the measured cost of the board as left (against
    the report's own before, A10's reference, and against the as-found measured here, fresh)."""

    from pidtuna import Objective, TuningLog
    from pidtuna.tune import cost
    from robot_skills.skills.tune_gains.memory import score_from

    joint = bench["report"]["joints"][JOINT]
    log = TuningLog.load(joint["log_dir"])
    before_event = log.find(stage="verify", kind="before", joint=JOINT)[0]
    tapes = list(dict.fromkeys(trace.tape for trace in log.traces_of(before_event)))
    objective = Objective()
    reported_before, reported_after = score_from(joint["before"]), score_from(joint["after"])
    reference = cost(reported_before, reported_before, objective)
    claimed = cost(reported_after, reported_before, objective) / reference
    controllers = controllers_of(bench, variant)
    measured, counts = {}, {}
    for name in ("i", f"left_{variant}"):
        began = time.perf_counter()
        measured[name], _, counts[name] = play_on_robot(bench, controllers[name], tapes, objective.repeats)
        counts[name]["seconds"] = time.perf_counter() - began
    left, found = measured[f"left_{variant}"], measured["i"]
    left_vs_reported = cost(left, reported_before, objective) / reference
    return {"tapes": [tape.name for tape in tapes], "repeats": objective.repeats, "kept_as_found": bench.get("kept_as_found"),
            "reported": {"deployed": joint["deployed"], "before": _score_dict(reported_before), "after": _score_dict(reported_after),
                         "claimed_cost_ratio": claimed},
            "read_back": controllers[f"left_{variant}"], "measured": {name: _score_dict(score) for name, score in measured.items()},
            "measured_left_vs_reported_before": left_vs_reported, "measured_left_vs_measured_i": cost(left, found, objective) / cost(found, found, objective),
            "measured_i_vs_reported_before": cost(found, reported_before, objective) / reference,
            "left_over_claim_minus_1": left_vs_reported / claimed - 1.0, "a10_gate": 0.05, "counts": counts}


def score_pidtuna_tapes(bench: Mapping[str, Any], variant: str) -> dict[str, Any]:
    """(i), (left), (iii) on pidtuna evaluation tapes seed 7 of this bench's envelope (eased to 80 % of the cap, as the skill's comparison
    does), each through a fresh twin robot. One repeat: the twin carries no noise. Identical controllers are played once."""

    from pidtuna import Objective
    from pidtuna import tapes as tape_math
    from pidtuna.tune import cost
    from robot_skills.skills import tune_gains

    servo = tune_gains.load_targets(bench["targets"]["path"])[JOINT]
    tapes = [tape_math.within_torque(tape, servo, servo.priors) for tape in tape_math.evaluation(servo, seed=HELD_OUT_SEED)]
    controllers = controllers_of(bench, variant)
    same = _unique(controllers)
    out: dict[str, Any] = {"tapes": [tape.name for tape in tapes], "seed": HELD_OUT_SEED, "repeats": 1, "envelope": bench["targets"]["servo"]["envelope"],
                           "controllers": {}}
    scores, traces_of = {}, {}
    for name, gains in controllers.items():
        if same[name] != name:
            scores[name], traces_of[name] = scores[same[name]], traces_of[same[name]]
            out["controllers"][name] = {**out["controllers"][same[name]], "same_as": same[name]}
            continue
        began = time.perf_counter()
        scores[name], traces_of[name], counts = play_on_robot(bench, gains, tapes, 1)
        out["controllers"][name] = {"gains": gains, "words": words(name), "score": _score_dict(scores[name]), **counts,
                                    "seconds": time.perf_counter() - began, "reasons": [trace.reason for trace in traces_of[name]]}
    objective = Objective()
    reference = cost(scores["i"], scores["i"], objective)
    for name in scores:
        out["controllers"][name]["cost_vs_i"] = cost(scores[name], scores["i"], objective) / reference
    np.savez_compressed(RUN / f"score_pidtuna_traces_{variant}.npz", **{f"{name}__{index}__{key}": np.asarray(getattr(trace, key))
                                                                         for name, traces in traces_of.items() for index, trace in enumerate(traces)
                                                                         for key in ("t", "q", "q_target", "tau_nm")})
    return out


def _suite_job(job: tuple[str, dict[str, dict[str, float]]]) -> dict[str, Any]:
    """One logged 2026-12-02 run's command stream through its own twin setup, once per controller (a worker; spawn)."""

    os.environ["BAM_LANE_NO_DEVICES"] = "1"
    from bam_rack_twin import pendulum_twin as pt
    from sim2real.hardware import tape

    npz, controllers = job
    real, run, label, parameters, bus_v = twin_setup(npz)
    pid = run.station.output_pid()
    played = pt.as_sent(run)
    semantics = real.semantics
    out = {"npz": npz, "label": label}
    for name, gains in controllers.items():
        robot, interface = make_robot(parameters, pid, **board_kwargs(gains), clock="stamps", initial_rad=float(played.q[0]),
                                      watchdog_s=semantics.watchdog_timeout_s)
        # WHY a stand-in pid: tape.commands sends stiffness = kp_scale x pid.kp / 2 pi; this one makes that the controller's kp exactly
        sent = types.SimpleNamespace(kp=gains["kp"] * TAU / semantics.kp_scale, kd=gains["kd"] * TAU / semantics.kd_scale)
        replay = tape.play(interface, played, pid=sent)
        out[name] = {"q": np.asarray(replay.q), "qd": np.asarray(replay.qd), "tau": np.asarray(replay.tau), "commands": interface.backend.writes}
        interface.close()
    return out


def score_suite(controllers: Mapping[str, Mapping[str, float]], workers: int) -> dict[str, Any]:
    """Each controller on the deployment's own held-out suite: the 35 2026-12-02 runs' logged command streams (targets, the runner's
    feed-forward, the hold schedule) per command through Can11TwinBoard, each on its own twin setup; scored as real_logs_check scores the
    real logs (pidtuna score, prelude excluded), beside the real logs themselves. Identical controllers are replayed once."""

    import multiprocessing

    from pidtuna import Objective
    from pidtuna.tune import cost

    rlc = _rlc()
    runs = rlc.latest_runs(False)
    logs = rlc.load_pendulum_logs(runs, group="heldout 2026-12-02", level="B")
    same = _unique(controllers)
    played = {name: dict(gains) for name, gains in controllers.items() if same[name] == name}
    jobs = [(str(path), played) for path in runs]
    began = time.perf_counter()
    with ProcessPoolExecutor(max_workers=max(1, workers), mp_context=multiprocessing.get_context("spawn")) as pool:
        results = list(pool.map(_suite_job, jobs))
    seconds = time.perf_counter() - began
    for result in results:
        for name in controllers:
            result[name] = result[same[name]]
    traces = {name: [rlc._trace(log, q=result[name]["q"], qd=result[name]["qd"], tau=result[name]["tau"], kp_si=controllers[name]["kp"],
                                kd_si=controllers[name]["kd"], label=name) for log, result in zip(logs, results)] for name in controllers}
    real = [rlc._trace(log, label="real") for log in logs]
    metric = {name: rlc.metrics(value) for name, value in traces.items()}
    metric["real"] = rlc.metrics(real)
    objective = Objective()
    reference = cost(metric["i"]["score"], metric["i"]["score"], objective)
    out = {"runs": [str(path) for path in runs], "tape_s": float(sum(log["t"][-1] - log["prelude_s"] for log in logs)), "seconds": seconds,
           "workers": workers, "replayed": list(played), "controllers": {}}
    for name, value in metric.items():
        out["controllers"][name] = {**{k: v for k, v in value.items() if k != "score"}, "cost_vs_i": cost(value["score"], metric["i"]["score"], objective) / reference,
                                    "gains": dict(controllers.get(name, {})), "same_as": same.get(name, name),
                                    "words": words(name) if name != "real" else "the real logs at 800 / 12"}
    keep = 0  # the first run (01_minjerk) for the error-vs-time plot
    np.savez_compressed(RUN / "score_suite_run0.npz", t=logs[keep]["t"], q_ref=logs[keep]["q_ref"], q_real=logs[keep]["q"],
                        prelude_s=logs[keep]["prelude_s"], **{f"q_{name}": results[keep][name]["q"] for name in controllers})
    return out


def phase_score(workers: int) -> dict[str, Any]:
    """Per bench that ended SUCCESS: the claim check, its seed-7 tapes; then every controller on the deployment's suite."""

    done = benches_done()
    if not done:
        raise SystemExit("no bench ended SUCCESS: nothing to score (see the bench folders' bench.json)")
    out: dict[str, Any] = {"benches": list(done), "claim_check": {}, "pidtuna_seed7": {}, "controllers": {}}
    suite: dict[str, dict[str, float]] = {}
    for variant, bench in done.items():
        controllers = controllers_of(bench, variant)
        suite.update(controllers)
        out["controllers"].update({name: {"gains": gains, "words": words(name)} for name, gains in controllers.items()})
        print(f"score: bench {variant}: the board as left on the tune's own held-out tapes ...", flush=True)
        out["claim_check"][variant] = claim_check(bench, variant)
        write_json(RUN / "score.json", out)
        print(f"score: bench {variant}: pidtuna seed-7 tapes through the robot ...", flush=True)
        out["pidtuna_seed7"][variant] = score_pidtuna_tapes(bench, variant)
        write_json(RUN / "score.json", out)
    print(f"score: the deployment's held-out suite ({len(suite)} controllers x 35 runs, {workers} workers) ...", flush=True)
    out["deployment_suite"] = score_suite(suite, workers)
    write_json(RUN / "score.json", out)
    for variant, block in out["claim_check"].items():
        print(f"  claim[{variant}]: kept {block['kept_as_found']}, claimed x{block['reported']['claimed_cost_ratio']:.3f}, measured board as left "
              f"x{block['measured_left_vs_reported_before']:.3f} of the reported before ({100 * block['left_over_claim_minus_1']:+.1f} %), "
              f"x{block['measured_left_vs_measured_i']:.3f} of the as-found measured here", flush=True)
    for name, value in out["deployment_suite"]["controllers"].items():
        print(f"  suite {name}: RMS {value['rms_deg']:.4f} deg, stop p90 {value['stop_p90_deg']:.4f} deg, cost vs i {value['cost_vs_i']:.3f}", flush=True)
    return out


# ------------------------------------------------------------------------------------------------------------------ deployed
def log_trace(log: Mapping[str, Any], servo: Any):
    """One real 2026-12-02 log as a pidtuna Trace a deployed twin can REPLAY: its tape is the logged reference as a "samples" tape
    (t, q - origin, qd per row; pidtuna.tapes.render's recorded-reference kind), from the end of the prelude (the move to the tape's
    start, which the runner does not score). The controller is the board as run: 800 / 12 x2.0 per command, ki and the hold integral."""

    from pidtuna.types import Controller, Gains, Tape, Trace

    keep = np.asarray(log["t"]) >= float(log["prelude_s"])
    t = np.asarray(log["t"], float)[keep]
    t = t - t[0]
    q_ref, qd_ref = np.asarray(log["q_ref"], float)[keep], np.asarray(log["qd_ref"], float)[keep]
    origin = float(servo.envelope.origin_rad or 0.0)
    legs = tuple((float(a), float(b - origin), float(c)) for a, b, c in zip(t, q_ref, qd_ref))
    tape = Tape(name=Path(log["source"]).parent.parent.parent.name.split("_")[-2] + "/" + Path(log["source"]).name.split("_")[0], kind="samples",
                legs=legs, motion_class="deployment")
    gains = log["gains"]
    controller = Controller(Gains(kp=gains["kp_si"], kd=gains["kd_si"], ki=gains["ki"] / TAU, ilimit=gains["ilimit"]), servo.feedforward,
                            label="deployed 800 / 12 (x2.0 per command), hold integral")
    return Trace(tape=tape, controller=controller, t=t, q=np.asarray(log["q"], float)[keep], qd=np.asarray(log["qd"], float)[keep],
                 tau_nm=np.asarray(log["tau"], float)[keep], q_target=q_ref, qd_target=qd_ref, tau_ff_nm=np.asarray(log["ff"], float)[keep],
                 torque_cap_nm=float(log["cap_nm"]), prelude_s=0.0, reason=str(log["reason"]), source=str(log["source"]))


def phase_deployed() -> dict[str, Any]:
    """run_tune_gains(stage="deployed") fed the 35 real logs at 800 / 12, the given model = can11-r18a (the deployment bench's targets
    file, its command gain scale included); the board found as the deployment runs it (stored 800 / 12, x2.0 per command, integral)."""

    from robot_skills.skills import tune_gains

    rlc = _rlc()
    folder = RUN / "deployed"
    targets_path = RUN / "bench" / "pid_targets.json"
    built = None
    if not targets_path.is_file():
        built = build_targets(RUN / "bench")
    servo = tune_gains.load_targets(targets_path)[JOINT]
    runs = rlc.latest_runs(False)
    logs = rlc.load_pendulum_logs(runs, group="heldout 2026-12-02", level="B")
    traces = [log_trace(log, servo) for log in logs]
    refused = [f"{trace.tape.name}: {why}" for trace in traces if (why := _fits(trace.tape, servo))]
    _, run, _, parameters, _ = twin_setup(reference_run())
    pid = run.station.output_pid()
    robot, interface = found_robot(parameters, pid)
    board = interface.backend
    stored_before = {key: float(value) for key, value in board.settings().items()}
    digest_before = tune_gains.model_digest(targets_path)
    began = time.perf_counter()
    with traced(folder / "trace.jsonl"):
        result = tune_gains.run_tune_gains(robot, targets_path=targets_path, stage="deployed", logs=traces,
                                           ledger_path=folder / "pid_tuning_ledger.jsonl")
    seconds = time.perf_counter() - began
    blackboard = dict(result.state.blackboard)
    stored_after = {key: float(value) for key, value in board.settings().items()}
    real_logs = read_json(REAL_LOGS_KEY)["case_1b_deployed_search"] if REAL_LOGS_KEY.is_file() else {}
    joint = result.report.get("joints", {}).get(JOINT, {})
    proposal = joint.get("proposal") or {}
    # WHY a second, direct call: the report keeps the proposal, not fine_tune's candidates; the leaf's own call (deployed.propose on the
    # board's gains, twin_of the given model) repeated outside the tree shows which candidate came closest and what refused it
    candidates = proposal_candidates(robot, targets_path, traces)
    best = min((row for row in candidates["rows"] if math.isfinite(row["cost_ratio"])), key=lambda row: row["cost_ratio"], default=None)
    stays = not proposal.get("changes")
    explanation = (f"{'stay' if stays else 'propose'}; real_logs_check: {str(real_logs.get('verdict', ''))[:160]}. The skill's cheapest fine_tune "
                   f"candidate: {best['label']} at x{best['cost_ratio']:.3f} of the deployed twin cost "
                   f"({'refused: ' + '; '.join(best['rejected']) if best['rejected'] else 'admissible'})" if best else "no finite candidate")
    document = {"skill": skill_check(), "seconds": seconds, "result": result.result, "report": result.report, "board_commands": board.writes,
                "board_configures": board.configures, "board_configured": board.configured, "stored_before": stored_before, "stored_after": stored_after,
                "logs": len(traces), "logs_outside_envelope": refused, "logs_folder": blackboard.get("pid_deployment_logs"),
                "canary": blackboard.get("pid_canary"), "backup": blackboard.get("pid_board_backup"),
                "model_untouched": {"digest_before": digest_before, "digest_after": tune_gains.model_digest(targets_path)},
                "targets_built_here": built, "integrating_board_notes": [note for note in result.report.get("notes", []) if "integrates" in note],
                "real_logs_check": {"verdict": real_logs.get("verdict"), "twin_fidelity": real_logs.get("twin_fidelity"),
                                    "deployed_si": real_logs.get("deployed_si"), "twin_deployed": real_logs.get("twin_deployed"),
                                    "real_deployed": real_logs.get("real_deployed")},
                "agrees_with_real_logs_check_stay": stays == str(real_logs.get("verdict", "")).startswith("stay"),
                "fine_tune_candidates": candidates, "explanation": explanation}
    interface.close()
    write_json(folder / "deployed.json", document)
    print(f"deployed: {result.result} in {seconds:.0f} s, {board.writes} commands; {result.report.get('result')}; proposal {proposal}; "
          f"notes {result.report.get('notes')}", flush=True)
    return document


def proposal_candidates(robot: Any, targets_path: Path, traces: Sequence[Any]) -> dict[str, Any]:
    """The ProposeFromLogs leaf's own call (steps.propose_from_logs), outside the tree: fine_tune's candidates with their cost ratio
    against the twin's deployed cost, their refusals, and the deployed controller's twin and logged scores."""

    from pidtuna import Objective
    from pidtuna.gains import bandwidth_of
    from pidtuna.tune import cost
    from robot_skills.skills import tune_gains
    from robot_skills.skills.tune_gains import board, deployed

    objective = Objective()
    targets = tune_gains.load_targets(targets_path)
    found = board.read_board_gains(robot, [JOINT], scale=tune_gains.targets.load_gain_scales(targets_path))[JOINT]
    servo = targets[JOINT].with_gains(found)
    began = time.perf_counter()
    proposal = deployed.propose(servo, found, traces, deployed.twin_of(targets[JOINT]), objective, feedforward=servo.feedforward)
    reference = cost(proposal.twin_deployed, proposal.twin_deployed, objective)
    rows = []
    for row in proposal.candidates:
        gains = row["gains"]
        rows.append({"label": row["label"], "kp": gains.kp, "kd": gains.kd, "ki": gains.ki, "ilimit": gains.ilimit, "cost_ratio": row["cost"] / reference,
                     "zeta_given_model": bandwidth_of(gains, servo.priors)[1], "rejected": list(row["rejected"]),
                     "tracking_rms_deg": row["score"].tracking_rms_mrad * DEG / 1000.0, "stop_p90_deg": row["score"].stop_p90_mrad * DEG / 1000.0})
    return {"seconds": time.perf_counter() - began, "bar_ratio": 1.0 - objective.min_improvement, "fidelity": proposal.fidelity,
            "changes": bool(proposal.changes), "notes": list(proposal.notes), "deployed_gains": dataclasses.asdict(found),
            "deployed_zeta_given_model": bandwidth_of(found, servo.priors)[1],
            "logged": _score_dict(proposal.logged), "twin_deployed": _score_dict(proposal.twin_deployed), "rows": rows,
            "identified_model": {k: v for k, v in dataclasses.asdict(proposal.model).items() if k not in ("ci95",)}}


def _fits(tape: Any, servo: Any) -> str | None:
    from pidtuna import tapes as tape_math

    return tape_math.fits(tape, servo)


# ---------------------------------------------------------------------------------------------------------------------- media
def phase_media() -> dict[str, Any]:
    """Plots (PNG), the robot_bt viewer of a bench trace and the tree SVGs, RUN/results.json and this run's block of the key file."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    made: dict[str, str] = {}
    benches = {variant: read_json(RUN / folder / "bench.json") for variant, (folder, _) in BENCHES.items() if (RUN / folder / "bench.json").is_file()}
    succeeded = {variant: doc for variant, doc in benches.items() if doc.get("result") == "SUCCESS"}
    score = read_json(RUN / "score.json") if (RUN / "score.json").is_file() else None
    deployed = read_json(RUN / "deployed" / "deployed.json") if (RUN / "deployed" / "deployed.json").is_file() else None
    parity = read_json(RUN / "parity.json") if (RUN / "parity.json").is_file() else None
    palette = {"real": "#1f2933", "i": "#7b8794", "left_deployment": "#2b6cb0", "left_contract": "#2f855a", "iii_deployment": "#d9822b",
               "iii_contract": "#c05621"}

    # 1. tracking error vs time on one run of the deployment's own held-out suite (b1/s01, 01_minjerk)
    if score is not None and (RUN / "score_suite_run0.npz").is_file():
        suite = np.load(RUN / "score_suite_run0.npz")
        rows = score["deployment_suite"]["controllers"]
        fig, ax = plt.subplots(figsize=(12, 4.6))
        t, prelude = suite["t"], float(suite["prelude_s"])
        window = t >= prelude
        ax.plot(t[window] - prelude, (suite["q_real"] - suite["q_ref"])[window] * DEG, lw=0.7, color=palette["real"], label="real log, 800 / 12 (2026-12-02)")
        drawn = set()
        for name in ("i", "left_deployment", "left_contract", "iii_contract", "iii_deployment"):
            if f"q_{name}" not in suite.files or rows.get(name, {}).get("same_as", name) in drawn:
                continue
            drawn.add(name)
            same = [other for other, row in rows.items() if row.get("same_as") == name and other != name]
            label = f"({name}{' = ' + ', '.join(same) if same else ''}) RMS {rows[name]['rms_deg']:.3f} / stop p90 {rows[name]['stop_p90_deg']:.4f} deg"
            ax.plot(t[window] - prelude, (suite[f"q_{name}"] - suite["q_ref"])[window] * DEG, lw=0.8, color=palette.get(name, "#999"), label=label)
        ax.set_ylabel("q - q_target (deg)")
        ax.set_xlabel("s from the tape's start")
        ax.set_title("Deployment held-out suite, run b1/s01 (01_minjerk, up to 165 deg), per command on twin can11-r18a: fixed skill (33ac846)",
                     fontsize=10, loc="left")
        ax.legend(fontsize=7, loc="upper right")
        fig.tight_layout()
        path = RUN / "tracking_error_vs_time.png"
        fig.savefig(path, dpi=110)
        plt.close(fig)
        made["tracking_error_vs_time"] = path.name

    # 2. each successful bench's candidates in kp / kd with their refine cost (its FF+FB TuningLog)
    if succeeded:
        from pidtuna import TuningLog

        fig, axes = plt.subplots(1, len(succeeded), figsize=(7.5 * len(succeeded), 6.2), squeeze=False)
        for ax, (variant, doc) in zip(axes[0], succeeded.items()):
            joint = doc["report"]["joints"][JOINT]
            log = TuningLog.load(joint["log_dir"])
            rows = log.find(stage="refine", kind="candidate")
            costs = [float((event.data or {}).get("cost", math.nan)) for event in rows]
            finite_costs = [value for value in costs if math.isfinite(value)]
            vmin, vmax = (min(finite_costs), max(finite_costs)) if finite_costs else (0.0, 1.0)
            for event, value in zip(rows, costs):
                rejected = bool((event.gates or {}).get("rejected"))
                ax.scatter(max(event.gains.kp, 1.0), max(event.gains.kd, 0.1), c=[value if math.isfinite(value) else vmax], cmap="viridis_r", vmin=vmin,
                           vmax=vmax, s=70, marker="X" if rejected else "o", edgecolors="k", linewidths=0.5)
            for event in log.find(stage="sweep", kind="rung"):
                ax.scatter(max(event.gains.kp, 1.0), max(event.gains.kd, 0.1), marker="|", s=80, c="#9aa5b1")
            seed, found, tuned = joint["seed"], joint["as_found"], joint["deployed"]
            left = doc["r4"]["effective_after"]
            ax.scatter(found["kp"], found["kd"], marker="*", s=260, c="#7b8794", edgecolors="k", label=f"as found {found['kp']:.4g} / {found['kd']:.4g}")
            ax.scatter(seed["kp"], seed["kd"], marker="D", s=90, facecolors="none", edgecolors="#c05621", linewidths=1.6,
                       label=f"analytic seed {seed['kp']:.4g} / {seed['kd']:.4g}")
            ax.scatter(tuned["kp"], tuned["kd"], marker="P", s=200, c="#2b6cb0", edgecolors="k",
                       label=f"reported {tuned['kp']:.4g} / {tuned['kd']:.4g} ({'kept as found' if doc.get('kept_as_found') else 'written'})")
            ax.scatter(left["kp"], left["kd"], marker="s", s=60, facecolors="none", edgecolors="#d9822b", linewidths=1.6,
                       label=f"board as left (stored x2) {left['kp']:.4g} / {left['kd']:.4g}, ilimit {left['ilimit']:g}")
            ax.scatter([], [], marker="|", c="#9aa5b1", label="sweep rungs")
            ax.scatter([], [], marker="X", c="w", edgecolors="k", label="refine candidate, rejected")
            ax.scatter([], [], marker="o", c="w", edgecolors="k", label="refine candidate, admissible")
            mappable = plt.cm.ScalarMappable(cmap="viridis_r", norm=plt.Normalize(vmin, vmax))
            fig.colorbar(mappable, ax=ax, label="refine cost vs as found (pidtuna cost; lower is better)")
            ax.set_xlabel("kp (N.m/rad at the output, effective)")
            ax.set_ylabel("kd (N.m.s/rad at the output, effective)")
            ax.set_xscale("log")
            ax.set_yscale("log")
            envelope = doc["targets"]["servo"]["envelope"]
            ax.set_title(f"TuneGains v1.1 bench '{variant}' (origin {envelope['origin_rad']:.3g} rad, travel {envelope['travel_rad']:.3g} rad, "
                         f"{envelope['max_speed_rad_s']:.3g} rad/s)\n{doc['board_commands']} commands, {doc['seconds'] / 60:.0f} min wall", fontsize=9)
            ax.legend(fontsize=7, loc="lower right")
        fig.tight_layout()
        path = RUN / "tune_candidates_kp_kd.png"
        fig.savefig(path, dpi=110)
        plt.close(fig)
        made["tune_candidates_kp_kd"] = path.name

    # 3. costs: claimed vs measured board as left, and every controller on the suite and on seed-7 tapes
    if score is not None:
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        ax = axes[0]
        rows = score["deployment_suite"]["controllers"]
        names = list(rows)
        x = np.arange(len(names))
        ax.bar(x - 0.2, [rows[n]["rms_deg"] for n in names], 0.36, color=[palette.get(n, "#999") for n in names], edgecolor="k", linewidth=0.4)
        ax.bar(x + 0.2, [rows[n]["stop_p90_deg"] for n in names], 0.36, color=[palette.get(n, "#999") for n in names], alpha=0.45, hatch="//",
               edgecolor="k", linewidth=0.4)
        for index, name in enumerate(names):
            ax.annotate(f"x{rows[name]['cost_vs_i']:.2f}", (index, rows[name]["rms_deg"]), ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x, names, rotation=20, fontsize=8)
        ax.set_yscale("log")
        ax.set_ylabel("deg (solid: tracking RMS; hatched: stop p90); label: cost vs (i)")
        ax.set_title("deployment held-out suite (35 runs, per command), fixed skill", fontsize=9)
        ax = axes[1]
        labels, claimed, measured = [], [], []
        for variant, block in score["claim_check"].items():
            labels.append(f"{variant}\n({'kept' if block['kept_as_found'] else 'written'})")
            claimed.append(block["reported"]["claimed_cost_ratio"])
            measured.append(block["measured_left_vs_reported_before"])
        x = np.arange(len(labels))
        ax.bar(x - 0.2, claimed, 0.36, color="#9aa5b1", label="the report's claim (after vs before)")
        ax.bar(x + 0.2, measured, 0.36, color="#2b6cb0", label="board as left, measured (vs the report's before)")
        ax.axhline(1.0, color="k", lw=0.6)
        ax.set_xticks(x, labels, fontsize=8)
        ax.set_ylabel("cost ratio on the tune's own held-out tapes")
        ax.set_title("claimed vs measured, each bench (A10's comparison)", fontsize=9)
        ax.legend(fontsize=8)
        fig.tight_layout()
        path = RUN / "scores.png"
        fig.savefig(path, dpi=110)
        plt.close(fig)
        made["scores"] = path.name

    # 4. the robot_bt viewer of a bench trace (the deployment envelope's when it succeeded) and the tree SVGs
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(str(source) for source in SOURCES)}
    commands = []
    viewed = next((doc for doc in (succeeded.get("deployment"), succeeded.get("contract")) if doc), None)
    if viewed is not None and Path(viewed["trace"]).is_file():
        commands.append(("viewer", [sys.executable, "-m", "robot_bt", "view", "--repo", str(REPO / "src" / "robot_skills"), "--tree", "TuneGains",
                                    "--record", viewed["trace"], "--out", str(RUN / "viewer.html")]))
    for tree in ("TuneGains", "TuneGainsBench", "TuneGainsDeployed"):
        commands.append((f"svg_{tree}", [sys.executable, "-m", "robot_bt", "svg", "--repo", str(REPO / "src" / "robot_skills"), "--tree", tree,
                                         "--out", str(RUN / f"{tree}.svg")]))
    tools = {}
    for name, command in commands:
        done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=600)
        tools[name] = {"command": " ".join(command), "returncode": done.returncode, "stderr": done.stderr[-2000:]}
        if done.returncode == 0:
            made[name] = Path(command[-1]).name

    results = {"schema": "robot_skills/tune-gains-can11-rehearsal/2", "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "script": str(Path(__file__).resolve()), "skill": skill_check(), "deployment_check": deployment_check(), "parity": parity,
               "benches": benches, "score": score, "deployed": deployed, "media": made, "tools": tools}
    write_json(RUN / "results.json", results)
    # WHY merged: the key file's top level is the pre-fix run (robot_skills 1f4c2c4, contract v1), kept as it was; this run goes beside it
    existing = read_json(KEY) if KEY.is_file() else {}
    merged = {key: value for key, value in existing.items() if key != POST_KEY}
    merged.setdefault("top_level_is", "the pre-fix run: robot_skills 1f4c2c4 (TuneGains contract v1), 2026-12-02; the fixed skill's run is under "
                                      f"{POST_KEY}")
    merged[POST_KEY] = key_numbers(results)
    write_json(KEY, merged)
    return results


def key_numbers(results: Mapping[str, Any]) -> dict[str, Any]:
    """This run's committed summary: every headline number with where it came from; RUN/results.json (gitignored) holds the rest."""

    def bench_key(doc):
        joint = doc["report"].get("joints", {}).get(JOINT) or {}
        out = {"result": doc["result"], "report_result": doc["report"].get("result"), "seconds": doc["seconds"], "commands": doc["board_commands"],
               "hold_commands": doc.get("board_hold_commands"), "configures": doc["board_configures"], "integral_toggles": doc.get("board_integral_toggles"),
               "gain_writes": doc.get("board_gain_writes"), "kept_as_found": doc.get("kept_as_found"), "board_as_found_at_end": doc.get("board_as_found_at_end"),
               "r4": doc.get("r4"), "model_untouched": doc["model_untouched"], "envelope": doc["targets"]["servo"]["envelope"],
               "targets_digest": doc["targets"]["model_digest"], "skill": doc.get("skill")}
        if not joint:
            return out
        comparison = joint.get("comparison") or {}
        out["best_pd_candidates"] = best_candidates(joint.get("log_dir"))
        out.update({"as_found": joint["as_found"], "as_found_integral": joint.get("as_found_integral"), "as_found_gates": joint.get("as_found_gates"),
                    "seed": joint["seed"], "deployed": joint["deployed"],
                    "aborts": joint.get("aborts"), "model_stale": joint.get("model_stale"), "drift": joint.get("drift"), "tune_notes": joint.get("tune_notes"),
                    "before": _deg_score(joint.get("before")), "after": _deg_score(joint.get("after")), "held_out_tapes": joint.get("held_out_tapes"),
                    "comparison": {"tapes": comparison.get("tapes"), "reference": comparison.get("reference"),
                                   **{k: _deg_score(comparison.get(k)) for k in ("reference_score", "ff_only", "fb_only", "ff_fb")},
                                   "cost_vs_reference": comparison.get("cost_vs_reference"), "fb_only_gains": comparison.get("fb_only_gains"),
                                   "ff_fb_gains": comparison.get("ff_fb_gains")}})
        return out

    benches, score, deployed = results.get("benches") or {}, results.get("score"), results.get("deployed")
    given = benches.get("deployment") or next(iter(benches.values()), None)
    out = {"schema": "robot_skills/tune-gains-can11-rehearsal-key/2", "written_utc": results["written_utc"], "script": results["script"],
           "skill": results.get("skill"), "full_results": str(RUN / "results.json"), "deployment_check": results["deployment_check"],
           "parity": results.get("parity"),
           "given_model": None if not given else {k: given["targets"][k] for k in ("model_digest", "reference_run", "twin_label", "twin_version", "bus_v",
                                                                                  "board_pid", "axis_inertia_kg_m2", "torque_scale", "runner_ff_args",
                                                                                  "command_gain_scale", "servo")},
           "benches": {variant: bench_key(doc) for variant, doc in benches.items()}}
    if score:
        out["score"] = {"controllers": score["controllers"], "benches": score.get("benches"), "claim_check": score.get("claim_check"),
                        "pidtuna_seed7": {variant: {"tapes": block["tapes"], "envelope": block["envelope"],
                                                    "controllers": {n: {k: v for k, v in c.items() if k != "reasons"} for n, c in block["controllers"].items()}}
                                          for variant, block in score["pidtuna_seed7"].items()},
                        "deployment_suite": score["deployment_suite"]}
    out["findings"] = findings(benches, score, deployed)
    if deployed:
        joint = deployed["report"].get("joints", {}).get(JOINT, {})
        candidates = deployed.get("fine_tune_candidates") or {}
        out["deployed"] = {"result": deployed["result"], "report_result": deployed["report"].get("result"), "report_notes": deployed["report"].get("notes"),
                           "seconds": deployed["seconds"], "commands": deployed["board_commands"], "configures": deployed["board_configures"],
                           "stored_before": deployed["stored_before"], "stored_after": deployed["stored_after"], "logs": deployed["logs"],
                           "logs_outside_envelope": deployed["logs_outside_envelope"], "proposal": joint.get("proposal"), "model_stale": joint.get("model_stale"),
                           "drift": joint.get("drift"), "canary": deployed.get("canary"), "model_untouched": deployed["model_untouched"],
                           "real_logs_check": deployed["real_logs_check"], "agrees_with_real_logs_check_stay": deployed["agrees_with_real_logs_check_stay"],
                           "explanation": deployed.get("explanation"),
                           "fine_tune_candidates": {k: candidates.get(k) for k in ("bar_ratio", "fidelity", "deployed_gains", "deployed_zeta_given_model",
                                                                                     "logged", "twin_deployed", "rows", "identified_model")}}
    return out


def best_candidates(log_dir: str | None, count: int = 3) -> list[dict[str, Any]]:
    """The tune's cheapest refine candidates (its FF+FB TuningLog): gains, refine cost (pidtuna cost; the as-found reference is 2.0),
    and why each was refused. WHY: on a keep the report's tuned gains are the as-found; these are what the PD candidates came to."""

    if not log_dir or not Path(log_dir).is_dir():
        return []
    from pidtuna import TuningLog

    log = TuningLog.load(log_dir)
    reference = next((float((event.data or {}).get("cost", math.nan)) for event in log.find(stage="refine", kind="reference")), math.nan)
    rows = sorted(log.find(stage="refine", kind="candidate"), key=lambda event: float((event.data or {}).get("cost", math.inf)))
    return [{"label": event.label, "kp": event.gains.kp, "kd": event.gains.kd, "ki": event.gains.ki, "ilimit": event.gains.ilimit,
             "refine_cost": float(event.data.get("cost")), "cost_vs_as_found": float(event.data.get("cost")) / reference,
             "rejected": list((event.gates or {}).get("rejected") or [])} for event in rows[:count]]


def findings(benches: Mapping[str, Any], score: Mapping[str, Any] | None, deployed: Mapping[str, Any] | None) -> list[str]:
    """The headline findings, each written from the numbers above (nothing here is typed in by hand)."""

    out = []
    claims = (score or {}).get("claim_check") or {}
    suite = ((score or {}).get("deployment_suite") or {}).get("controllers") or {}
    for variant, doc in benches.items():
        envelope = doc["targets"]["servo"]["envelope"]
        where = f"bench '{variant}' (origin {envelope['origin_rad']:.4g} rad, travel {envelope['travel_rad']:.4g} rad, {envelope['max_speed_rad_s']:.4g} rad/s)"
        joint = doc["report"].get("joints", {}).get(JOINT)
        if doc["result"] != "SUCCESS" or not joint:
            out.append(f"{where}: {doc['report'].get('result')} after {doc['board_commands']} commands")
            continue
        r4 = doc["r4"]
        stored = {k.split(".")[1]: v for k, v in r4["stored_after"].items()}
        line = (f"{where}: {doc['result']}, {doc['board_commands']} commands ({joint.get('aborts')} aborted tapes) in {doc['seconds'] / 60:.0f} min; "
                f"{'KEPT as found, nothing written' if doc.get('kept_as_found') else 'WRITTEN'}: reported kp {joint['deployed']['kp']:.4g} kd "
                f"{joint['deployed']['kd']:.4g}; board read back stored kp {stored['kp_nm_rad']:.4g} kd {stored['kd_nm_s_rad']:.4g} ki "
                f"{stored['ki_nm_rad_s']:.6g} ilimit {stored['ilimit_nm']:g} (effective x{r4['command_gain_scale']['kp']:g}: kp "
                f"{r4['effective_after']['kp']:.4g} kd {r4['effective_after']['kd']:.4g}); {doc['board_integral_toggles']} integral toggles, "
                f"{len(doc['board_gain_writes'])} gain writes; board as found at the end: {doc['board_as_found_at_end']}")
        claim = claims.get(variant)
        if claim:
            line += (f". On the tune's held-out tapes the report claims x{claim['reported']['claimed_cost_ratio']:.3f}; the board as left measures "
                     f"x{claim['measured_left_vs_reported_before']:.3f} of the report's before ({100 * claim['left_over_claim_minus_1']:+.1f} %, A10 gate 5 %)")
        best = best_candidates(joint.get("log_dir"), 1)
        if best:
            line += (f". Cheapest PD candidate (integral off): kp {best[0]['kp']:.4g} kd {best[0]['kd']:.4g} at x{best[0]['cost_vs_as_found']:.2f} of the "
                     f"as-found in the refine ({'; '.join(best[0]['rejected'][:2]) or 'admissible'})")
        out.append(line + f". Runs used skill {doc.get('skill', {}).get('head')}. Notes: " + " | ".join(note[:200] for note in joint.get("tune_notes") or []))
    if suite:
        out.append("deployment suite (35 runs, per command, cost vs (i)): " + "; ".join(
            f"({name}) RMS {row['rms_deg']:.4f} / stop p90 {row['stop_p90_deg']:.4f} deg x{row['cost_vs_i']:.3f}" for name, row in suite.items()))
    if deployed:
        joint = deployed["report"].get("joints", {}).get(JOINT, {})
        proposal = joint.get("proposal") or {}
        out.append(f"deployed: {deployed['report'].get('result')} ({deployed['board_commands']} commands, {deployed['board_configures']} configures); "
                   f"predicted ratio {proposal.get('predicted_ratio')}, fidelity {proposal.get('fidelity')}; agrees with real_logs_check's stay: "
                   f"{deployed['agrees_with_real_logs_check_stay']}; {deployed.get('explanation')}; the integrating-board note: "
                   + " | ".join(deployed.get("integrating_board_notes") or ["none"]))
    return out


def _deg_score(score: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not score:
        return None
    return {"tracking_rms_deg": score["tracking_rms_mrad"] * DEG / 1000.0, "stop_p90_deg": score["stop_p90_mrad"] * DEG / 1000.0,
            "max_error_deg": score["max_error_mrad"] * DEG / 1000.0, "ringing_deg": score["ringing_mrad"] * DEG / 1000.0,
            "chatter_nm": score["chatter_nm"], "saturation": score["saturation"], "stops": score["stops"], "complete": score["complete"]}


# ----------------------------------------------------------------------------------------------------------------------- main
PHASES = ("parity", "targets", "bench", "bench-contract", "score", "deployed", "media")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("phase", choices=(*PHASES, "all"))
    parser.add_argument("--workers", type=int, default=2, help="processes for the held-out suite replays (the host is memory-tight)")
    args = parser.parse_args(argv)
    RUN.mkdir(parents=True, exist_ok=True)
    phases = PHASES if args.phase == "all" else (args.phase,)
    began = time.perf_counter()
    for phase in phases:
        print(f"== {phase}", flush=True)
        if phase == "parity":
            result = phase_parity()
            write_json(RUN / "parity.json", result)
            print(f"parity: max |dq| {result['max_abs_dq_rad']:.3g} rad, |dtau| {result['max_abs_dtau_nm']:.3g} N.m, integral schedule = logged "
                  f"{result['integral_schedule_equals_logged']}, {result['wall_s_per_sim_s']:.2f} wall s per sim s", flush=True)
        elif phase == "targets":
            built = build_targets(RUN / "bench")
            print(f"targets: {built['path']} (model digest {built['model_digest']})", flush=True)
        elif phase == "bench":
            phase_bench("deployment")
        elif phase == "bench-contract":
            phase_bench("contract")
        elif phase == "score":
            phase_score(args.workers)
        elif phase == "deployed":
            phase_deployed()
        elif phase == "media":
            made = phase_media()["media"]
            print(f"media: {made}", flush=True)
    print(f"done in {time.perf_counter() - began:.0f} s; outputs in {RUN}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
