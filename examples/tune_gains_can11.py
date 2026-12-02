#!/usr/bin/env python3
"""TuneGains dress rehearsal on the CAN 11 pendulum DEPLOYMENT's own twin (can11-r18a), both stages, twin and recorded files only.

    python3 /home/bam/bam_ws/src/core/robot_skills/examples/tune_gains_can11.py all       # every phase below (~1-2 h on a loaded host)
    python3 /home/bam/bam_ws/src/core/robot_skills/examples/tune_gains_can11.py bench     # one phase: parity targets bench bench-contract
                                                                                           # bench-travel score deployed media (each resumes
                                                                                           # from OUT)

Zach, 2026-12-02 ("finish PID"): the PD auto-tune as a behaviour-tree skill you drop onto a robot and run, at the BENCH and at
DEPLOYMENT. This file is as close to "drop it on the robot and run it" as the rule allows WITHOUT hardware (PID tuning runs on real
actuators only with Zach's word, Oct 25 / Nov 13): the robot is a robot_bt `SequenceRobot` over a robot_msgs `HardwareInterface` whose
backend steps the deployment's twin of record ONE COMMAND PERIOD PER WRITE, and the skill is called exactly as on the real robot.

The robot (``Can11TwinBoard``): sim2real's ``RackTwinBackend`` (sim2real.hardware.mujoco: "JointTwin.replay's per-row loop as read() /
write()") on the TwinParameters bam_rack_twin.pendulum_twin.replay_setup draws for a 2026-12-02 held-out run (twin can11-r18a, its
drive at the run's bus, the board config at the run, the run's k = 5 offset ripple), plus the two things that backend cannot say: the
board's gains as settings (``can11_hinge.kp_nm_rad`` / ``kd_nm_s_rad`` / ``ki_nm_rad_s`` / ``ilimit_nm``, contract §6) and the runner's
hold integral (moteus ilimit_scale per command: 0 while the target moves, 1 while it stands still, bam_rack_twin.hardware.experiments
IlimitSchedule). ``parity`` proves it: one real run's logged command stream through it, row by row, equals pendulum_twin.replay bit for
bit (max |dq| 0).

WHY the board's gain settings are the EFFECTIVE gains (servo.pid_position.kp / 2 pi x the runner's per-command kp_scale 2.0): every
CAN 11 command since 2026-11-30 carries kp_scale / kd_scale 2.0, so a command that names no gain runs the flashed gains x2. A real
board backend must write kp_nm_rad x 2 pi / 2.0 into servo.pid_position.kp, or the runner's x2 doubles the tuned gains (a seam this
rehearsal names; it writes nothing real).

Phases:
  parity          the backend against pendulum_twin.replay on one 2026-12-02 run (bit equality), and its speed
  targets         the GIVEN model (``save_targets``): twin can11-r18a's own terms in board torque units, the board loop as the twin runs
                  it, the deployment's feed-forward as the runner sends it, the deployment's envelope. Given model = twin: no hidden
                  mismatch here (the acceptance ruler covered mismatch)
  bench           ``run_tune_gains(robot, stage="bench")`` from the as-found board (800 / 12 / ilimit 1.0, ki 16000, x2.0 per command),
                  the tree traced (robot_bt trace.jsonl)
  bench-contract  the same on the contract's own CAN 11 envelope (docs/TUNE_GAINS_CONTRACT.md §8: bottom + 0.5 rad, 0.5 rad, 3 rad/s),
                  its own targets file
  bench-travel    the deployment's travel at 5 rad/s (identification inside the 12.6 N.m cap), its own targets file. WHY three: on
                  the deployment's own envelope the bench ends FAILURE in its identification (docs/tune_gains/repro_tracking_abort.py:
                  "ident-fast" outruns the torque, the plan's 0.15 rad tracking guard aborts it, the next approach starts on a moving
                  joint and raises), so the two smaller envelopes show what the skill does when it gets past identification
  score           (i) as found with the hold integral as the runner sends it, (ii) TuneGains' output as the skill writes it (PD,
                  ilimit 0), (iii) TuneGains' kp / kd with the as-found hold integral on: on pidtuna evaluation tapes seed 7 (the tune
                  chose on 0, verified on 1, compared on 2) played through the robot, and on the deployment's own held-out suite (each of
                  the 35 2026-12-02 runs' logged command stream, per command, its own twin setup)
  deployed        ``run_tune_gains(robot, stage="deployed", logs=...)``: the 35 real 2026-12-02 held-out logs at 800 / 12
                  (real_logs_check.load_pendulum_logs -> pidtuna Traces on "samples" tapes -> deployed.save_logs), compared with
                  docs/tune_gains/real_logs_check.py's verdict
  media           plots, the robot_bt viewer of the bench trace, the tree SVGs, results.json, docs/tune_gains/can11-rehearsal-2026-12-02.json

Nothing here opens a device: BAM_LANE_NO_DEVICES=1, the backend is MuJoCo, the logs are files. It runs inside the pinned rack runner
tree's venv (bam_rack_twin + MuJoCo + sim2real) without writing into it (no bytecode), re-executing itself there as
docs/tune_gains/real_logs_check.py does, and never touches /archive/datasets/bam_rig/runtime/armhold-* trees. Outputs go to
reports/media/tune-gains-can11-2026-12-02/ (gitignored); the key numbers to docs/tune_gains/can11-rehearsal-2026-12-02.json.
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
SOURCES = (Path("/home/bam/bam_ws/src/core/pidtuna/src"), Path("/home/bam/bam_ws/src/core/robot_bt/src"), REPO / "src")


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
# The bench runs, one targets file each (the deployed stage uses "deployment"'s: its envelope must cover the logs it replays):
#   deployment  the deployment's own envelope (above): what "drop it on the robot" states
#   contract    the contract's own CAN 11 envelope (docs/TUNE_GAINS_CONTRACT.md §8: origin = bottom + 0.5 rad, travel 0.5 rad, 3 rad/s)
#   travel      the deployment's travel at 5 rad/s, the top speed at which pidtuna's identification moves fit the 12.6 N.m cap on this
#               joint (ident-fast: 1.64 v^2 / (0.24 travel) rad/s^2 x J + gravity + friction <= the cap): separates the deployment
#               envelope's two effects - the speed (identification outruns the torque) and the travel (pidtuna's linear-range bound)
BENCHES = {"deployment": ("bench", None),
           "contract": ("bench-contract", {"origin_rad": ORIGIN_RAD + 0.5, "travel_rad": 0.5, "max_speed_rad_s": 3.0}),
           "travel": ("bench-travel", {"origin_rad": ORIGIN_RAD, "travel_rad": TRAVEL_RAD, "max_speed_rad_s": 5.0})}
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


# ------------------------------------------------------------------------------------------------------- the robot (twin board)
def twin_setup(npz: str | Path):
    """(real run, its OutputRun, label, TwinParameters, bus_v): bam_rack_twin.pendulum_twin.replay_setup, the deployment's own twin setup."""

    from bam_rack_twin import pendulum_twin as pt

    return pt.replay_setup("can11", Path(npz), twin=TWIN)


@dataclass(frozen=True)
class Can11TwinBoard:
    """A robot_msgs BackendConfig: CAN 11's board on twin can11-r18a, one command period per write (module docstring).

    `twin` a bam_rack_twin TwinParameters; `pid` the flashed board (moteus_servo MoteusPidConfig, output frame, per rev): the twin's
    PID runs it, and each command's kp_scale / kd_scale / ilimit_scale are taken relative to it. The four settings are SI at the output;
    kp / kd are the EFFECTIVE gains a command that names none runs (the flashed gain x the runner's standing scale)."""

    twin: Any
    pid: Any
    kp_nm_rad: float
    kd_nm_s_rad: float
    ki_nm_rad_s: float
    ilimit_nm: float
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
            f"{JOINT}.kp_nm_rad": Value(float(self.kp_nm_rad), "N.m/rad", low=0.0,
                                        source="effective position-loop kp: servo.pid_position.kp / 2 pi x the runner's kp_scale 2.0"),
            f"{JOINT}.kd_nm_s_rad": Value(float(self.kd_nm_s_rad), "N.m.s/rad", low=0.0,
                                          source="effective position-loop kd: servo.pid_position.kd / 2 pi x the runner's kd_scale 2.0"),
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
        # is its kp / kd setting (the runner's x2 included), so a NaN stiffness / damping is filled with the setting here
        stiffness = self.kp if command.stiffness is None or math.isnan(float(command.stiffness[0])) else float(command.stiffness[0])
        damping = self.kd if command.damping is None or math.isnan(float(command.damping[0])) else float(command.damping[0])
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


def as_found_si(pid: Any = None) -> dict[str, float]:
    """The board as the deployment runs it, SI at the output: the flashed gains x the runner's per-command scales; ki per rad."""

    board = BOARD if pid is None else {"kp": pid.kp, "kd": pid.kd, "ki": pid.ki, "ilimit": pid.ilimit}
    return {"kp": board["kp"] * RUNNER_SCALES[0] / TAU, "kd": board["kd"] * RUNNER_SCALES[1] / TAU, "ki": board["ki"] / TAU, "ilimit": board["ilimit"]}


def make_robot(parameters: Any, pid: Any, *, kp: float, kd: float, ilimit: float, clock: str = "steps", initial_rad: float | None = None,
               watchdog_s: float = 0.25, record_integral: bool = False):
    """(robot, interface): a robot_bt SequenceRobot over a robot_msgs HardwareInterface on Can11TwinBoard (the ruler's wiring pattern)."""

    from robot_bt.robot import SequenceRobot
    from robot_msgs.control import HardwareInterface, JointTable
    from robot_msgs.control import Servo as TableServo
    from robot_msgs.robot import RobotConfig, RobotCopy

    board = Can11TwinBoard(twin=parameters, pid=pid, kp_nm_rad=kp, kd_nm_s_rad=kd, ki_nm_rad_s=float(pid.ki) / TAU, ilimit_nm=ilimit, clock=clock,
                           initial_rad=initial_rad, watchdog_s=watchdog_s, record_integral=record_integral)
    # WHY bus "sim": a simulated copy; the real copy's bus and device (sim2real.hardware.pendulum.ROBOT_CONFIG) are never named here
    config = RobotConfig.for_hardware("pendulum_can11_twin", JointTable(bus="sim", joints={JOINT: TableServo(can_id=CAN_ID)}))
    description = {"name": "pendulum_can11 (twin can11-r18a, sim copy)", "joints": [JOINT], "board": "moteus r4.11, 10:1 planetary",
                   "twin": str(parameters.version)}
    interface = HardwareInterface.from_robot_description(description, board, config=config)
    robot = SequenceRobot(RobotCopy(description, config, None), joints=interface, devices={"joints": interface})
    return robot, interface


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
    found = as_found_si(pid)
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
    )
    return Servo(name=JOINT, gains=Gains(kp=found["kp"], kd=found["kd"], ki=found["ki"], ilimit=found["ilimit"]),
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
    robot, interface = make_robot(parameters, pid, **_board_kwargs(as_found_si(pid)))
    axis_inertia = float(interface.backend.inner.twin.axis_inertia_kg_m2)
    interface.close()
    servo = given_servo(parameters, axis_inertia, pid, feedforward, envelope=envelope)
    path = folder / "pid_targets.json"
    # WHY via a fresh file and a rename only when it differs: another phase (deployed) may be reading the same targets file, and
    # save_targets truncates before it writes; a rerun that builds the same model leaves the file (and its digest) untouched
    fresh = tune_gains.save_targets(folder / "pid_targets.json.new", [servo])
    if path.is_file() and path.read_bytes() == fresh.read_bytes():
        fresh.unlink()
    else:
        os.replace(fresh, path)
    loaded = tune_gains.load_targets(path)[JOINT]
    return {"path": str(path), "model_digest": tune_gains.model_digest(path), "reference_run": str(npz), "twin_label": label,
            "twin_version": parameters.version, "bus_v": bus_v, "board_pid": dataclasses.asdict(pid), "axis_inertia_kg_m2": axis_inertia,
            "torque_scale": parameters.torque_scale, "runner_ff_args": {k: v for k, v in args.items() if k.startswith("ff_")},
            "servo": tune_gains.targets.servo_document(loaded)}


def _board_kwargs(gains: Mapping[str, float]) -> dict[str, float]:
    return {"kp": float(gains["kp"]), "kd": float(gains["kd"]), "ilimit": float(gains["ilimit"])}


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
    robot, interface = make_robot(parameters, pid, kp=pid.kp / TAU * semantics.kp_scale, kd=pid.kd / TAU * semantics.kd_scale, ilimit=pid.ilimit,
                                  clock="stamps", initial_rad=float(played.q[0]), watchdog_s=semantics.watchdog_timeout_s, record_integral=True)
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

    import robot_bt.run as engine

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
    """run_tune_gains(stage="bench") on the twin robot from the as-found board; everything it returns, and the backend's own counts."""

    from robot_skills.skills import tune_gains

    name, envelope = BENCHES[variant]
    folder = OUT / name
    built = build_targets(folder, envelope=envelope)
    npz = Path(built["reference_run"])
    real, run, label, parameters, bus_v = twin_setup(npz)
    pid = run.station.output_pid()
    found = as_found_si(pid)
    robot, interface = make_robot(parameters, pid, **_board_kwargs(found))
    board = interface.backend
    targets_path = Path(built["path"])
    digest_before = tune_gains.model_digest(targets_path)
    bytes_before = targets_path.read_bytes()
    began = time.perf_counter()
    with traced(folder / "trace.jsonl"):
        result = tune_gains.run_tune_gains(robot, targets_path=targets_path, stage="bench", ledger_path=folder / "pid_tuning_ledger.jsonl")
    seconds = time.perf_counter() - began
    settings = {name: float(value) for name, value in board.settings().items()}
    blackboard = dict(result.state.blackboard)
    document = {"variant": variant, "seconds": seconds, "result": result.result, "report": result.report, "targets": built,
                "model_untouched": {"digest_before": digest_before, "digest_after": tune_gains.model_digest(targets_path),
                                    "bytes_equal": targets_path.read_bytes() == bytes_before},
                "board_after": settings, "board_commands": board.writes, "board_hold_commands": board.hold_writes, "board_configures": board.configures,
                "board_configured": board.configured, "memory": {key: blackboard.get(key) for key in ("pid_gains", "pid_board_backup", "pid_tuning_ledger")},
                "trace": str(folder / "trace.jsonl"), "as_found_si": found}
    interface.close()
    write_json(folder / "bench.json", document)
    joint = result.report.get("joints", {}).get(JOINT, {})
    print(f"bench ({variant}): {result.result} in {seconds:.0f} s, {board.writes} commands; as found {joint.get('as_found')} -> "
          f"deployed {joint.get('deployed')}; board now {settings}", flush=True)
    return document


# ------------------------------------------------------------------------------------------------------------- scoring (i/ii/iii)
CONTROLLER_WORDS = {"i": "as found 800 / 12 (x2.0 per command) + the runner's hold integral (ilimit 1.0 at holds, ki 16000)",
                    "ii": "TuneGains as the skill writes it: tuned kp / kd, PD (ilimit 0)",
                    "iii": "TuneGains' kp / kd with the as-found hold integral left on (ilimit 1.0 at holds)"}


def benches_done() -> dict[str, dict[str, Any]]:
    """{variant: bench.json} for every bench run that ended SUCCESS, in BENCHES' order (the first is the primary)."""

    out = {}
    for variant, (folder, _) in BENCHES.items():
        path = OUT / folder / "bench.json"
        if path.is_file():
            document = read_json(path)
            if document.get("result") == "SUCCESS":
                out[variant] = document
    return out


def controllers_of(bench: Mapping[str, Any], variant: str) -> dict[str, dict[str, float]]:
    """(i) as found, (ii_<variant>) the skill's output as written (PD, ilimit 0), (iii_<variant>) its kp / kd with the hold integral."""

    found = bench["as_found_si"]
    tuned = bench["report"]["joints"][JOINT]["deployed"]
    return {"i": {"kp": found["kp"], "kd": found["kd"], "ilimit": found["ilimit"]},
            f"ii_{variant}": {"kp": tuned["kp"], "kd": tuned["kd"], "ilimit": 0.0},
            f"iii_{variant}": {"kp": tuned["kp"], "kd": tuned["kd"], "ilimit": found["ilimit"]}}


def words(name: str) -> str:
    head, _, variant = name.partition("_")
    return CONTROLLER_WORDS.get(head, name) + (f" [bench {variant}]" if variant else "")


def _score_dict(score: Any) -> dict[str, Any]:
    return {"tracking_rms_deg": score.tracking_rms_mrad * DEG / 1000.0, "stop_p90_deg": score.stop_p90_mrad * DEG / 1000.0,
            "stop_max_deg": score.stop_max_mrad * DEG / 1000.0, "max_error_deg": score.max_error_mrad * DEG / 1000.0, "stops": score.stops,
            "ringing_deg": score.ringing_mrad * DEG / 1000.0, "chatter_nm": score.chatter_nm, "saturation": score.saturation,
            "complete": bool(score.complete)}


def score_pidtuna_tapes(bench: Mapping[str, Any], variant: str) -> dict[str, Any]:
    """(i), (ii), (iii) on pidtuna evaluation tapes seed 7 of this bench's envelope (eased to 80 % of the cap, as the skill's comparison
    does), each played through the robot (a fresh twin robot per controller, its board set to that controller's kp / kd / ilimit). One
    repeat: the twin carries no noise, so a repeat replays the same rows."""

    from pidtuna import Objective
    from pidtuna import tapes as tape_math
    from pidtuna.tune import cost, evaluate
    from pidtuna.types import Controller, Gains
    from robot_skills.skills import tune_gains
    from robot_skills.skills.tune_gains.plant import RobotPlant

    servo = tune_gains.load_targets(bench["targets"]["path"])[JOINT]
    tapes = [tape_math.within_torque(tape, servo, servo.priors) for tape in tape_math.evaluation(servo, seed=HELD_OUT_SEED)]
    npz = Path(bench["targets"]["reference_run"])
    _, run, _, parameters, _ = twin_setup(npz)
    pid = run.station.output_pid()
    out: dict[str, Any] = {"tapes": [tape.name for tape in tapes], "seed": HELD_OUT_SEED, "repeats": 1, "envelope": bench["targets"]["servo"]["envelope"],
                           "controllers": {}}
    scores, traces_of = {}, {}
    for name, gains in controllers_of(bench, variant).items():
        robot, interface = make_robot(parameters, pid, **_board_kwargs(gains))
        plant = RobotPlant(robot, servo.with_gains(Gains(kp=gains["kp"], kd=gains["kd"])))
        began = time.perf_counter()
        (result, traces), = evaluate(plant, [Controller(Gains(kp=gains["kp"], kd=gains["kd"]), servo.feedforward, label=name)], tapes, 1)
        scores[name], traces_of[name] = result, traces
        out["controllers"][name] = {"gains": gains, "words": words(name), "score": _score_dict(result), "commands": interface.backend.writes,
                                    "hold_commands": interface.backend.hold_writes, "seconds": time.perf_counter() - began,
                                    "reasons": [trace.reason for trace in traces]}
        interface.close()
    objective = Objective()
    reference = cost(scores["i"], scores["i"], objective)
    for name in scores:
        out["controllers"][name]["cost_vs_i"] = cost(scores[name], scores["i"], objective) / reference
    np.savez_compressed(OUT / f"score_pidtuna_traces_{variant}.npz", **{f"{name}__{index}__{key}": np.asarray(getattr(trace, key))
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
        robot, interface = make_robot(parameters, pid, kp=gains["kp"], kd=gains["kd"], ilimit=gains["ilimit"], clock="stamps",
                                      initial_rad=float(played.q[0]), watchdog_s=semantics.watchdog_timeout_s)
        # WHY a stand-in pid: tape.commands sends stiffness = kp_scale x pid.kp / 2 pi; this one makes that the controller's kp exactly
        sent = types.SimpleNamespace(kp=gains["kp"] * TAU / semantics.kp_scale, kd=gains["kd"] * TAU / semantics.kd_scale)
        replay = tape.play(interface, played, pid=sent)
        out[name] = {"q": np.asarray(replay.q), "qd": np.asarray(replay.qd), "tau": np.asarray(replay.tau), "commands": interface.backend.writes}
        interface.close()
    return out


def score_suite(controllers: Mapping[str, Mapping[str, float]], workers: int) -> dict[str, Any]:
    """Each controller on the deployment's own held-out suite: the 35 2026-12-02 runs' logged command streams (targets, the runner's
    feed-forward, the hold schedule) per command through Can11TwinBoard, each on its own twin setup; scored as real_logs_check scores the
    real logs (pidtuna score, prelude excluded), beside the real logs themselves."""

    import multiprocessing

    from pidtuna import Objective
    from pidtuna.tune import cost

    rlc = _rlc()
    runs = rlc.latest_runs(False)
    logs = rlc.load_pendulum_logs(runs, group="heldout 2026-12-02", level="B")
    jobs = [(str(path), {name: dict(gains) for name, gains in controllers.items()}) for path in runs]
    began = time.perf_counter()
    with ProcessPoolExecutor(max_workers=max(1, workers), mp_context=multiprocessing.get_context("spawn")) as pool:
        results = list(pool.map(_suite_job, jobs))
    seconds = time.perf_counter() - began
    traces = {name: [rlc._trace(log, q=result[name]["q"], qd=result[name]["qd"], tau=result[name]["tau"], kp_si=controllers[name]["kp"],
                                kd_si=controllers[name]["kd"], label=name) for log, result in zip(logs, results)] for name in controllers}
    real = [rlc._trace(log, label="real") for log in logs]
    metric = {name: rlc.metrics(value) for name, value in traces.items()}
    metric["real"] = rlc.metrics(real)
    objective = Objective()
    first = next(iter(controllers))
    reference = cost(metric[first]["score"], metric[first]["score"], objective)
    out = {"runs": [str(path) for path in runs], "tape_s": float(sum(log["t"][-1] - log["prelude_s"] for log in logs)), "seconds": seconds,
           "workers": workers, "controllers": {}}
    for name, value in metric.items():
        out["controllers"][name] = {**{k: v for k, v in value.items() if k != "score"}, "cost_vs_first": cost(value["score"], metric[first]["score"], objective) / reference,
                                    "gains": dict(controllers.get(name, {})), "words": words(name) if name != "real" else "the real logs at 800 / 12"}
    keep = 0  # the first run (01_minjerk) for the error-vs-time plot
    np.savez_compressed(OUT / "score_suite_run0.npz", t=logs[keep]["t"], q_ref=logs[keep]["q_ref"], q_real=logs[keep]["q"],
                        prelude_s=logs[keep]["prelude_s"], **{f"q_{name}": results[keep][name]["q"] for name in controllers})
    per_run = []
    for log, result in zip(logs, results):
        row = {"run": log["source"], "real_rms_deg": rlc.metrics([rlc._trace(log)])["rms_deg"]}
        for name in controllers:
            row[f"{name}_rms_deg"] = rlc.metrics([rlc._trace(log, q=result[name]["q"], qd=result[name]["qd"], tau=result[name]["tau"])])["rms_deg"]
        per_run.append(row)
    out["per_run"] = per_run
    return out


def phase_score(workers: int) -> dict[str, Any]:
    """(i) / (ii) / (iii) for every bench that ended SUCCESS: its own pidtuna seed-7 tapes through the robot, and the deployment's suite."""

    done = benches_done()
    if not done:
        raise SystemExit("no bench ended SUCCESS: nothing to score (see bench*/bench.json)")
    out: dict[str, Any] = {"primary": next(iter(done)), "benches": list(done), "pidtuna_seed7": {}, "controllers": {}}
    suite: dict[str, dict[str, float]] = {}
    for variant, bench in done.items():
        controllers = controllers_of(bench, variant)
        suite.update(controllers)
        out["controllers"].update({name: {"gains": gains, "words": words(name)} for name, gains in controllers.items()})
        print(f"score: pidtuna seed-7 tapes of bench {variant} through the robot ...", flush=True)
        out["pidtuna_seed7"][variant] = score_pidtuna_tapes(bench, variant)
    print(f"score: the deployment's held-out suite ({len(suite)} controllers x 35 runs, {workers} workers) ...", flush=True)
    out["deployment_suite"] = score_suite(suite, workers)
    write_json(OUT / "score.json", out)
    for variant, block in out["pidtuna_seed7"].items():
        for name, value in block["controllers"].items():
            s = value["score"]
            print(f"  seed7[{variant}] {name}: RMS {s['tracking_rms_deg']:.4f} deg, stop p90 {s['stop_p90_deg']:.4f} deg, cost vs i "
                  f"{value['cost_vs_i']:.3f}", flush=True)
    for name, value in out["deployment_suite"]["controllers"].items():
        print(f"  suite {name}: RMS {value['rms_deg']:.4f} deg, stop p90 {value['stop_p90_deg']:.4f} deg, cost vs i {value['cost_vs_first']:.3f}",
              flush=True)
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
    """run_tune_gains(stage="deployed") fed the 35 real logs at 800 / 12, the given model = can11-r18a (the bench's targets file)."""

    from robot_skills.skills import tune_gains

    rlc = _rlc()
    folder = OUT / "deployed"
    targets_path = OUT / "bench" / "pid_targets.json"
    built = None
    if not targets_path.is_file():
        built = build_targets(OUT / "bench")
    servo = tune_gains.load_targets(targets_path)[JOINT]
    runs = rlc.latest_runs(False)
    logs = rlc.load_pendulum_logs(runs, group="heldout 2026-12-02", level="B")
    traces = [log_trace(log, servo) for log in logs]
    refused = [f"{trace.tape.name}: {why}" for trace in traces if (why := _fits(trace.tape, servo))]
    _, run, _, parameters, _ = twin_setup(reference_run())
    pid = run.station.output_pid()
    robot, interface = make_robot(parameters, pid, **_board_kwargs(as_found_si(pid)))
    board = interface.backend
    digest_before = tune_gains.model_digest(targets_path)
    began = time.perf_counter()
    with traced(folder / "trace.jsonl"):
        result = tune_gains.run_tune_gains(robot, targets_path=targets_path, stage="deployed", logs=traces,
                                           ledger_path=folder / "pid_tuning_ledger.jsonl")
    seconds = time.perf_counter() - began
    blackboard = dict(result.state.blackboard)
    settings = {name: float(value) for name, value in board.settings().items()}
    real_logs = read_json(REAL_LOGS_KEY)["case_1b_deployed_search"] if REAL_LOGS_KEY.is_file() else {}
    joint = result.report.get("joints", {}).get(JOINT, {})
    proposal = joint.get("proposal") or {}
    # WHY a second, direct call: the report keeps the proposal, not fine_tune's candidates; the leaf's own call (deployed.propose on the
    # board's gains, twin_of the given model) repeated outside the tree shows which candidate came closest and what refused it
    candidates = proposal_candidates(robot, targets_path, traces)
    best = min((row for row in candidates["rows"] if math.isfinite(row["cost_ratio"])), key=lambda row: row["cost_ratio"], default=None)
    rlc_best = (real_logs.get("gate_audit") or {}).get("beating_bar_ignoring_gates") or []
    explanation = (f"both stay. The skill (pidtuna fine_tune as written: its 3 x 3 (wn, zeta) trust region around the deployed gains, twin = a "
                   f"ServoSim of the GIVEN model) found no candidate under the {candidates['bar_ratio']:.2f} cost bar on the 35 logged tapes; "
                   f"its cheapest is {best['label']} at x{best['cost_ratio']:.3f} ({'refused: ' + '; '.join(best['rejected']) if best['rejected'] else 'admissible'}). "
                   f"real_logs_check (the MuJoCo twin can11-r18a per run, the hold-integral schedule as sent, the trust region plus the damping "
                   f"band's zetas): {str(real_logs.get('verdict', ''))[:220]}" if best else "no finite candidate")
    if rlc_best:
        explanation += f" (it lists {len(rlc_best)} under the bar ignoring gates)"
    document = {"seconds": seconds, "result": result.result, "report": result.report, "board_commands": board.writes, "board_configures": board.configures,
                "board_configured": board.configured, "board_after": settings, "logs": len(traces), "logs_outside_envelope": refused,
                "logs_folder": blackboard.get("pid_deployment_logs"), "canary": blackboard.get("pid_canary"), "backup": blackboard.get("pid_board_backup"),
                "model_untouched": {"digest_before": digest_before, "digest_after": tune_gains.model_digest(targets_path)},
                "targets_built_here": built,
                "real_logs_check": {"verdict": real_logs.get("verdict"), "twin_fidelity": real_logs.get("twin_fidelity"),
                                    "deployed_si": real_logs.get("deployed_si"), "twin_deployed": real_logs.get("twin_deployed"),
                                    "real_deployed": real_logs.get("real_deployed")},
                "agrees_with_real_logs_check_stay": (not proposal.get("changes")) == str(real_logs.get("verdict", "")).startswith("stay"),
                "fine_tune_candidates": candidates, "explanation": explanation}
    interface.close()
    write_json(folder / "deployed.json", document)
    print(f"deployed: {result.result} in {seconds:.0f} s, {board.writes} commands; proposal {proposal}; "
          f"real_logs_check: {str(real_logs.get('verdict'))[:80]}", flush=True)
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
    found = board.read_board_gains(robot, [JOINT])[JOINT]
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
    """Plots (PNG), the robot_bt viewer of the bench trace and the tree SVGs, results.json and the committed key numbers."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    made: dict[str, str] = {}
    benches = {variant: read_json(OUT / folder / "bench.json") for variant, (folder, _) in BENCHES.items() if (OUT / folder / "bench.json").is_file()}
    succeeded = {variant: doc for variant, doc in benches.items() if doc.get("result") == "SUCCESS"}
    score = read_json(OUT / "score.json") if (OUT / "score.json").is_file() else None
    deployed = read_json(OUT / "deployed" / "deployed.json") if (OUT / "deployed" / "deployed.json").is_file() else None
    parity = read_json(OUT / "parity.json") if (OUT / "parity.json").is_file() else None
    primary = (score or {}).get("primary") or next(iter(succeeded), None)
    palette = {"real": "#1f2933", "i": "#7b8794", "ii": "#2b6cb0", "iii": "#d9822b"}
    variant_shade = {"deployment": 1.0, "contract": 1.0, "travel": 0.55}

    def color(name: str) -> Any:
        head, _, variant = name.partition("_")
        base = matplotlib.colors.to_rgb(palette.get(head, "#999999"))
        if variant == "travel":
            return tuple(0.45 + 0.55 * value * variant_shade["travel"] for value in base)
        return base

    # 1. tracking error vs time: one run of the deployment's own held-out suite (b1/s01, 01_minjerk), and one pidtuna seed-7 tape
    if score is not None and primary and (OUT / "score_suite_run0.npz").is_file():
        suite = np.load(OUT / "score_suite_run0.npz")
        fig, axes = plt.subplots(2, 1, figsize=(12, 7.5))
        t, prelude = suite["t"], float(suite["prelude_s"])
        window = t >= prelude
        ax = axes[0]
        ax.plot(t[window] - prelude, (suite["q_real"] - suite["q_ref"])[window] * DEG, lw=0.7, color=palette["real"], label="real log, 800 / 12 (2026-12-02)")
        for name in ("i", f"ii_{primary}", f"iii_{primary}"):
            if f"q_{name}" in suite.files:
                ax.plot(t[window] - prelude, (suite[f"q_{name}"] - suite["q_ref"])[window] * DEG, lw=0.8, color=color(name), label=f"twin ({name}): {words(name)}")
        ax.set_ylabel("q - q_target (deg)")
        ax.set_xlabel("s from the tape's start")
        ax.set_title("Deployment held-out suite, run b1/s01 (01_minjerk, up to 165 deg): its logged command stream, per command, on twin can11-r18a",
                     fontsize=10, loc="left")
        ax.legend(fontsize=7, loc="upper right")
        ax = axes[1]
        path = OUT / f"score_pidtuna_traces_{primary}.npz"
        if path.is_file():
            traces = np.load(path)
            names = score["pidtuna_seed7"][primary]["tapes"]
            for name in ("i", f"ii_{primary}", f"iii_{primary}"):
                prefix = f"{name}__0__"
                if prefix + "t" in traces.files:
                    ax.plot(traces[prefix + "t"], (traces[prefix + "q"] - traces[prefix + "q_target"]) * DEG, lw=0.8, color=color(name), label=f"({name})")
            envelope = score["pidtuna_seed7"][primary]["envelope"]
            ax.set_title(f"pidtuna evaluation tape {names[0]} (seed {HELD_OUT_SEED}, never seen by the tune; bench {primary}'s envelope: origin "
                         f"{envelope['origin_rad']:.3g} rad, travel {envelope['travel_rad']:.3g} rad, {envelope['max_speed_rad_s']:.3g} rad/s), through the robot",
                         fontsize=9, loc="left")
        ax.set_ylabel("q - q_target (deg)")
        ax.set_xlabel("s from the tape's start")
        ax.legend(fontsize=8, loc="upper right")
        fig.tight_layout()
        path = OUT / "tracking_error_vs_time.png"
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
                ax.scatter(event.gains.kp, event.gains.kd, c=[value if math.isfinite(value) else vmax], cmap="viridis_r", vmin=vmin, vmax=vmax, s=70,
                           marker="X" if rejected else "o", edgecolors="k", linewidths=0.5)
            for event in log.find(stage="sweep", kind="rung"):
                ax.scatter(event.gains.kp, event.gains.kd, marker="|", s=80, c="#9aa5b1")
            seed, found, tuned = joint["seed"], joint["as_found"], joint["deployed"]
            ax.scatter(found["kp"], found["kd"], marker="*", s=260, c="#7b8794", edgecolors="k", label=f"as found {found['kp']:.4g} / {found['kd']:.4g}")
            ax.scatter(seed["kp"], seed["kd"], marker="D", s=90, facecolors="none", edgecolors="#c05621", linewidths=1.6,
                       label=f"analytic seed {seed['kp']:.4g} / {seed['kd']:.4g}")
            ax.scatter(tuned["kp"], tuned["kd"], marker="P", s=200, c="#2b6cb0", edgecolors="k", label=f"tuned (written) {tuned['kp']:.4g} / {tuned['kd']:.4g}")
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
            ax.set_title(f"TuneGains bench '{variant}' (origin {envelope['origin_rad']:.3g} rad, travel {envelope['travel_rad']:.3g} rad, "
                         f"{envelope['max_speed_rad_s']:.3g} rad/s)\n{doc['board_commands']} commands, {doc['seconds'] / 60:.0f} min wall", fontsize=9)
            ax.legend(fontsize=7, loc="lower right")
        fig.tight_layout()
        path = OUT / "tune_candidates_kp_kd.png"
        fig.savefig(path, dpi=110)
        plt.close(fig)
        made["tune_candidates_kp_kd"] = path.name

    # 3. scores: RMS and stop p90 (deg) per controller on the deployment's suite and the primary's seed-7 tapes; the skill's own FF/FB
    if score is not None and primary:
        fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
        panels = ((axes[0], score["deployment_suite"]["controllers"], "deployment held-out suite (35 runs, per command)"),
                  (axes[1], score["pidtuna_seed7"][primary]["controllers"], f"pidtuna seed-7 tapes, bench {primary}'s envelope (through the robot)"))
        for ax, rows, title in panels:
            names = list(rows)
            rms = [rows[n]["score"]["tracking_rms_deg"] if "score" in rows[n] else rows[n]["rms_deg"] for n in names]
            stop = [rows[n]["score"]["stop_p90_deg"] if "score" in rows[n] else rows[n]["stop_p90_deg"] for n in names]
            x = np.arange(len(names))
            ax.bar(x - 0.2, rms, 0.36, color=[color(n) for n in names], edgecolor="k", linewidth=0.4)
            ax.bar(x + 0.2, stop, 0.36, color=[color(n) for n in names], alpha=0.45, hatch="//", edgecolor="k", linewidth=0.4)
            ax.set_xticks(x, names, rotation=20, fontsize=8)
            ax.set_ylabel("deg (solid: tracking RMS; hatched: stop p90)")
            ax.set_yscale("log")
            ax.set_title(title, fontsize=9)
        ax = axes[2]
        comparison = succeeded[primary]["report"]["joints"][JOINT].get("comparison") or {}
        labels, rms, stop = [], [], []
        for name, label in (("reference_score", "as found,\nno FF"), ("ff_only", "FF only"), ("fb_only", "FB only"), ("ff_fb", "FF+FB")):
            value = comparison.get(name)
            if value:
                labels.append(label)
                rms.append(value["tracking_rms_mrad"] * DEG / 1000.0)
                stop.append(value["stop_p90_mrad"] * DEG / 1000.0)
        x = np.arange(len(labels))
        ax.bar(x - 0.2, rms, 0.36, color="#2b6cb0", label="tracking RMS")
        ax.bar(x + 0.2, stop, 0.36, color="#d9822b", label="stop p90")
        ax.set_xticks(x, labels, fontsize=8)
        ax.set_yscale("log")
        ax.set_ylabel("deg")
        ax.set_title(f"the skill's own comparison, bench {primary} (its report; seed-2 tapes)", fontsize=9)
        ax.legend(fontsize=8)
        fig.tight_layout()
        path = OUT / "scores.png"
        fig.savefig(path, dpi=110)
        plt.close(fig)
        made["scores"] = path.name

    # 4. the robot_bt viewer of the primary bench's trace and the tree SVGs (robot_bt's own CLI, this interpreter)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(str(source) for source in SOURCES)}
    commands = []
    if primary and Path(succeeded[primary]["trace"]).is_file():
        commands.append(("viewer", [sys.executable, "-m", "robot_bt", "view", "--repo", str(REPO / "src" / "robot_skills"), "--tree", "TuneGains",
                                    "--record", succeeded[primary]["trace"], "--out", str(OUT / "viewer.html")]))
    for tree in ("TuneGains", "TuneGainsBench", "TuneGainsDeployed"):
        commands.append((f"svg_{tree}", [sys.executable, "-m", "robot_bt", "svg", "--repo", str(REPO / "src" / "robot_skills"), "--tree", tree,
                                         "--out", str(OUT / f"{tree}.svg")]))
    tools = {}
    for name, command in commands:
        done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=600)
        tools[name] = {"command": " ".join(command), "returncode": done.returncode, "stderr": done.stderr[-2000:]}
        if done.returncode == 0:
            made[name] = Path(command[-1]).name

    results = {"schema": "robot_skills/tune-gains-can11-rehearsal/1", "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "script": str(Path(__file__).resolve()), "deployment_check": deployment_check(), "parity": parity, "benches": benches,
               "primary_bench": primary, "score": score, "deployed": deployed, "media": made, "tools": tools}
    write_json(OUT / "results.json", results)
    write_json(KEY, key_numbers(results))
    return results


def key_numbers(results: Mapping[str, Any]) -> dict[str, Any]:
    """The committed summary: every headline number with where it came from; results.json (gitignored) holds the rest."""

    def bench_key(doc):
        joint = doc["report"].get("joints", {}).get(JOINT) or {}
        out = {"result": doc["result"], "report_result": doc["report"].get("result"), "seconds": doc["seconds"], "commands": doc["board_commands"],
               "hold_commands": doc.get("board_hold_commands"), "configures": doc["board_configures"], "board_after": doc["board_after"],
               "model_untouched": doc["model_untouched"], "envelope": doc["targets"]["servo"]["envelope"], "targets_digest": doc["targets"]["model_digest"],
               "memory_pid_gains": (doc["memory"].get("pid_gains") or {}).get(JOINT)}
        if not joint:
            return out
        comparison = joint.get("comparison") or {}
        out.update({"as_found": joint["as_found"], "seed": joint["seed"], "deployed": joint["deployed"], "model_stale": joint.get("model_stale"),
                    "drift": joint.get("drift"), "tune_notes": joint.get("tune_notes"), "before": _deg_score(joint.get("before")),
                    "after": _deg_score(joint.get("after")), "held_out_tapes": joint.get("held_out_tapes"),
                    "comparison": {"tapes": comparison.get("tapes"), "reference": comparison.get("reference"),
                                   **{k: _deg_score(comparison.get(k)) for k in ("reference_score", "ff_only", "fb_only", "ff_fb")},
                                   "cost_vs_reference": comparison.get("cost_vs_reference"), "fb_only_gains": comparison.get("fb_only_gains"),
                                   "ff_fb_gains": comparison.get("ff_fb_gains")}})
        return out

    benches, score, deployed = results.get("benches") or {}, results.get("score"), results.get("deployed")
    given = benches.get("deployment") or next(iter(benches.values()), None)
    out = {"schema": "robot_skills/tune-gains-can11-rehearsal-key/1", "written_utc": results["written_utc"], "script": results["script"],
           "full_results": str(OUT / "results.json"), "deployment_check": results["deployment_check"], "parity": results.get("parity"),
           "given_model": None if not given else {k: given["targets"][k] for k in ("model_digest", "reference_run", "twin_label", "twin_version", "bus_v",
                                                                                  "board_pid", "axis_inertia_kg_m2", "torque_scale", "runner_ff_args", "servo")},
           "benches": {variant: bench_key(doc) for variant, doc in benches.items()}, "primary_bench": results.get("primary_bench")}
    if score:
        out["score"] = {"controllers": score["controllers"], "benches": score.get("benches"),
                        "pidtuna_seed7": {variant: {"tapes": block["tapes"], "envelope": block["envelope"],
                                                    "controllers": {n: {k: v for k, v in c.items() if k != "reasons"} for n, c in block["controllers"].items()}}
                                          for variant, block in score["pidtuna_seed7"].items()},
                        "deployment_suite": {k: v for k, v in score["deployment_suite"].items() if k != "per_run"}}
    out["findings"] = findings(benches, score, deployed)
    if deployed:
        joint = deployed["report"].get("joints", {}).get(JOINT, {})
        candidates = deployed.get("fine_tune_candidates") or {}
        out["deployed"] = {"result": deployed["result"], "report_result": deployed["report"].get("result"), "seconds": deployed["seconds"],
                           "commands": deployed["board_commands"], "configures": deployed["board_configures"], "board_after": deployed["board_after"],
                           "logs": deployed["logs"], "logs_outside_envelope": deployed["logs_outside_envelope"], "proposal": joint.get("proposal"),
                           "model_stale": joint.get("model_stale"), "drift": joint.get("drift"), "canary": deployed.get("canary"),
                           "model_untouched": deployed["model_untouched"], "real_logs_check": deployed["real_logs_check"],
                           "agrees_with_real_logs_check_stay": deployed["agrees_with_real_logs_check_stay"], "explanation": deployed.get("explanation"),
                           "fine_tune_candidates": {k: candidates.get(k) for k in ("bar_ratio", "fidelity", "deployed_gains", "deployed_zeta_given_model",
                                                                                     "logged", "twin_deployed", "rows", "identified_model")}}
    return out


def findings(benches: Mapping[str, Any], score: Mapping[str, Any] | None, deployed: Mapping[str, Any] | None) -> list[str]:
    """The headline findings, each written from the numbers above (nothing here is typed in by hand)."""

    out = []
    for variant, doc in benches.items():
        envelope = doc["targets"]["servo"]["envelope"]
        where = f"bench '{variant}' (origin {envelope['origin_rad']:.4g} rad, travel {envelope['travel_rad']:.4g} rad, {envelope['max_speed_rad_s']:.4g} rad/s)"
        joint = doc["report"].get("joints", {}).get(JOINT)
        if doc["result"] != "SUCCESS":
            out.append(f"{where}: {doc['report'].get('result')} after {doc['board_commands']} commands; minimal repro on the ruler's own robot: "
                       "docs/tune_gains/repro_tracking_abort.py")
            continue
        hold = doc.get("board_hold_commands")
        out.append(f"{where}: {doc['result']}, {doc['board_commands']} commands in {doc['seconds'] / 60:.0f} min; as found kp {joint['as_found']['kp']:.4g} "
                   f"kd {joint['as_found']['kd']:.4g} -> written kp {joint['deployed']['kp']:.4g} kd {joint['deployed']['kd']:.4g} ilimit 0. "
                   f"{hold} of those commands ran with the board's as-found hold integral on (ilimit {doc['as_found_si']['ilimit']:g} at holds): the "
                   "tune scored and verified its candidates with the integral, then wrote a controller without it. Its notes: "
                   + " | ".join(note[:240] for note in joint.get("tune_notes") or []))
    if score:
        primary = score.get("primary")
        suite, seed7 = score["deployment_suite"]["controllers"], (score.get("pidtuna_seed7") or {}).get(primary, {}).get("controllers", {})
        for name in (f"ii_{primary}", f"iii_{primary}"):
            if name in suite and name in seed7:
                out.append(f"({name}) {words(name)}: deployment suite RMS {suite[name]['rms_deg']:.4f} deg / stop p90 {suite[name]['stop_p90_deg']:.4f} deg, "
                           f"cost x{suite[name]['cost_vs_first']:.3f} of (i); pidtuna seed-7 RMS {seed7[name]['score']['tracking_rms_deg']:.4f} / stop p90 "
                           f"{seed7[name]['score']['stop_p90_deg']:.4f} deg, cost x{seed7[name]['cost_vs_i']:.3f} of (i). (i) on the suite: RMS "
                           f"{suite['i']['rms_deg']:.4f} / stop p90 {suite['i']['stop_p90_deg']:.4f} deg (real logs {suite['real']['rms_deg']:.4f} / "
                           f"{suite['real']['stop_p90_deg']:.4f})")
    if deployed:
        joint = deployed["report"].get("joints", {}).get(JOINT, {})
        out.append(f"deployed: {deployed['report'].get('result')} ({deployed['board_commands']} commands); {deployed.get('explanation')}")
        candidates = deployed.get("fine_tune_candidates") or {}
        found = candidates.get("deployed_gains") or {}
        same = [row for row in candidates.get("rows") or [] if found and math.isclose(row["kp"], found["kp"]) and math.isclose(row["kd"], found["kd"])]
        if same:
            out.append(f"why the skill's deployed stage stays: in fine_tune's twin the deployed controller keeps its integral (ki {found['ki']:.4g}, ilimit "
                       f"{found['ilimit']:g}, on at every row: ServoSim has no hold-only schedule) while every candidate is PD in the board's spelling "
                       f"(ilimit 0); the candidate with the deployed kp / kd themselves costs x{same[0]['cost_ratio']:.3f} (stop p90 "
                       f"{same[0]['stop_p90_deg']:.4f} deg vs the twin's deployed {candidates['twin_deployed']['stop_p90_deg']:.4f}). On a board that "
                       "integrates, the stage can propose only a PD that beats an integrating controller")
        out.append(f"model_stale {joint.get('model_stale')} with the given model = the twin by construction: pidtuna's re-identification is a false "
                   f"alarm here (drift {json.dumps({k: round(v, 3) for k, v in (joint.get('drift') or {}).get('terms', {}).items()})})")
    return out


def _deg_score(score: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not score:
        return None
    return {"tracking_rms_deg": score["tracking_rms_mrad"] * DEG / 1000.0, "stop_p90_deg": score["stop_p90_mrad"] * DEG / 1000.0,
            "max_error_deg": score["max_error_mrad"] * DEG / 1000.0, "ringing_deg": score["ringing_mrad"] * DEG / 1000.0,
            "chatter_nm": score["chatter_nm"], "saturation": score["saturation"], "stops": score["stops"], "complete": score["complete"]}


# ----------------------------------------------------------------------------------------------------------------------- main
PHASES = ("parity", "targets", "bench", "bench-contract", "bench-travel", "score", "deployed", "media")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("phase", choices=(*PHASES, "all"))
    parser.add_argument("--workers", type=int, default=2, help="processes for the held-out suite replays (the host is memory-tight)")
    args = parser.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    phases = PHASES if args.phase == "all" else (args.phase,)
    began = time.perf_counter()
    for phase in phases:
        print(f"== {phase}", flush=True)
        if phase == "parity":
            result = phase_parity()
            write_json(OUT / "parity.json", result)
            print(f"parity: max |dq| {result['max_abs_dq_rad']:.3g} rad, |dtau| {result['max_abs_dtau_nm']:.3g} N.m, integral schedule = logged "
                  f"{result['integral_schedule_equals_logged']}, {result['wall_s_per_sim_s']:.2f} wall s per sim s", flush=True)
        elif phase == "targets":
            built = build_targets(OUT / "bench")
            print(f"targets: {built['path']} (model digest {built['model_digest']})", flush=True)
        elif phase == "bench":
            phase_bench("deployment")
        elif phase in ("bench-contract", "bench-travel"):
            phase_bench(phase.split("-", 1)[1])
        elif phase == "score":
            phase_score(args.workers)
        elif phase == "deployed":
            phase_deployed()
        elif phase == "media":
            made = phase_media()["media"]
            print(f"media: {made}", flush=True)
    print(f"done in {time.perf_counter() - began:.0f} s; outputs in {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
