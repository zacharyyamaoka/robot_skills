"""Home the CAN 11 pendulum at its bottom: the Home type, and HomePendulumBottom proved on twins with a HIDDEN bottom.

THE command (one line, any shell; clean env, about 2 minutes, 0 skipped; docs/homing-proof.md says what it proves):

    env -u VIRTUAL_ENV MUJOCO_GL=egl PYTHONPATH=/home/bam/robot_skills/src:/home/bam/bam_ws/src/core/mdp/agent/actor/trajectory_generation/bam_traj_gen/src uv run --isolated --no-project --with-requirements /home/bam/robot_skills/tests/homing_proof_requirements.txt python -m pytest -q -s -p no:cacheprovider /home/bam/robot_skills/tests/test_home_pendulum.py /home/bam/robot_skills/tests/test_import_light.py

Device-free: the twin is sim2real's MuJoCo backend behind a robot_msgs HardwareInterface, and the run is robot_msgs.control's one
generic executor (run_sequence). WHY a hidden bottom (vault Settings/Memory/feedback_sim_ground_truth_first.md): prove the skill
recovers a ground truth it never sees before it runs on hardware. Each twin copy's bottom is moved to its own secret angle; the
skill is handed CAN 11's description priors and RobotConfig only, and every move it makes is relative.

WHY this file never skips (Milestone 2, 2026-12-10): the twin tests used to skip when bam_rack_twin was not installed, so the
proof read "8 skipped" in one env, failed in a second and ran past five minutes in a third. Now a missing twin stack FAILS
every twin test, naming the command above, the env is declared in tests/homing_proof_requirements.txt (no grasp selector, no
robot_probe: it is also the light env tests/test_import_light.py is about), and every twin run is played once, side by side
in worker processes (the runs are independent; one after another they took 5 min 46 s).

Held here:
- on each of the seeded twin copies (COPIES: its own hidden bottom and its own start inside the friction band) the found
  bottom is within 0.1 deg of the hidden one (twin of record: Coulomb 0.75 N.m against gravity 4.66 N.m);
- the define really moves the twin's frame (homing_agent idea I-008, "MuJoCo backend ignores defines"): the reading jumps
  by exactly the found zero while the true angle does not, the hidden bottom then reads 0, and after a move to +10 deg sent
  in the homed frame the reading is still the true angle from the hidden bottom. Mutant: a backend that drops defines fails it;
- a plain limp drop from one side lands more than 1 deg off (the contrast: limp-drop-only never passes the 0.1 deg gate);
- mutations: the up curve alone misses by more than 0.1 deg on every copy; with the cross-check dropped, a torque-sensing
  offset is homed (wrong), with it the sequence refuses, named; judged by per-tick velocity, the hang times out on real reads;
- the frictionless twin (every loss off) also homes within 0.1 deg (auto-configured without releases: they would never settle);
- the twin read like the real board (velocity noise, encoder counts; 1x and 2x) still homes within 0.1 deg;
- purity: no robot_skills module names a HardwareInterface, the Home modules import no backend, and the same inputs give a
  byte-identical sequence whose every powered command stays under the 3 N.m cap.
"""

from __future__ import annotations

import ast
import dataclasses
import importlib.util
import json
import math
import multiprocessing
import os
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pytest

COMMAND = ("env -u VIRTUAL_ENV MUJOCO_GL=egl PYTHONPATH=/home/bam/robot_skills/src:"
           "/home/bam/bam_ws/src/core/mdp/agent/actor/trajectory_generation/bam_traj_gen/src uv run --isolated --no-project "
           "--with-requirements /home/bam/robot_skills/tests/homing_proof_requirements.txt python -m pytest -q -s -p no:cacheprovider "
           "/home/bam/robot_skills/tests/test_home_pendulum.py /home/bam/robot_skills/tests/test_import_light.py")
TWIN_STACK = ("sim2real", "bam_rack_twin", "mujoco")  # what the twin runs need beyond robot_msgs

from robot_msgs.control import JointCommandSequence, JointTable, Servo, run_sequence  # noqa: E402
from robot_msgs.control.primitives import Command, ZeroCrossing  # noqa: E402
from robot_msgs.control.zero_crossing import sweep_zero  # noqa: E402
from robot_msgs.robot import RobotConfig  # noqa: E402

from robot_skills import Home, HomePendulumBottom, homing_result  # noqa: E402
from robot_skills.skills.home.pendulum import SWEEP_DOWN, SWEEP_UP  # noqa: E402

SRC = Path(__file__).resolve().parents[1] / "src" / "robot_skills"
DEG = math.pi / 180.0
SECRET = 3.7 * DEG  # the twin of record's hidden bottom in the single-copy runs; the skill never sees it
START = 5.0 * DEG  # where the pendulum hangs at the start, from its bottom: inside the friction band
CAP_NM = 3.0  # CAN 11's tape cap, under its 4 N.m board schedule (sim2real MujocoConfig.cap_nm)
GATE_DEG = 0.1  # the homing gate: found bottom within this of the hidden one


class SimpleServo:
    type = "integrated_servo"

    def __init__(self, **parameters):
        self.parameters = parameters


class SimpleDescription:
    def __init__(self, **parameters):
        self.components = (SimpleServo(**parameters),)


PENDULUM = RobotConfig.for_hardware("pendulum", JointTable(bus="b", joints={"hinge": Servo(can_id=11)}))
WITH_FRICTION = SimpleDescription(gravity_nm=4.66, frictionloss_nm=0.75, damping_nm_s_rad=0.15)


# ---------------------------------------------------------------------------------------------------- pure, no twin


def test_for_robot_picks_the_pendulum_and_configures_from_the_copy():
    home = Home.for_robot(WITH_FRICTION, PENDULUM)
    assert isinstance(home, HomePendulumBottom) and home.agree_deg == 0.5
    lossless = Home.for_robot(SimpleDescription(gravity_nm=4.66, frictionloss_nm=0.0, damping_nm_s_rad=0.0), PENDULUM)
    assert lossless.agree_deg is None and not lossless.hang
    with pytest.raises(LookupError, match="no Home implementation fits"):
        Home.for_robot(SimpleDescription(gravity_nm=0.0), PENDULUM)


def test_the_skill_returns_a_sequence_that_ends_by_defining_the_bottom():
    sequence = HomePendulumBottom()(WITH_FRICTION, PENDULUM)
    assert isinstance(sequence, JointCommandSequence)
    last = sequence.primitives[-1]
    assert isinstance(last, Command) and isinstance(last.reduce, ZeroCrossing)
    assert last.reduce.define == 0.0 and last.reduce.agree == pytest.approx(0.5 * DEG) and len(last.reduce.releases) == 4


def test_same_inputs_give_a_byte_identical_sequence_under_the_cap():
    def digest(skill):
        return json.dumps(skill(WITH_FRICTION, PENDULUM).to_dict(), sort_keys=True).encode()

    assert digest(HomePendulumBottom()) == digest(HomePendulumBottom())
    assert digest(HomePendulumBottom()) != digest(HomePendulumBottom(sweep_deg=18.0))
    caps = [c.max_effort for p in HomePendulumBottom()(WITH_FRICTION, PENDULUM).primitives if isinstance(p, Command)
            for c in p.commands if c.mode not in ("limp", "stop", "brake")]
    assert caps and max(caps) <= CAP_NM
    speeds = [c.speed for p in HomePendulumBottom()(WITH_FRICTION, PENDULUM).primitives if isinstance(p, Command)
              for c in p.commands if c.speed is not None]
    assert min(speeds) == pytest.approx(2.0 * DEG) and max(speeds) <= 5.0 * DEG + 1e-12


HARDWARE = {"HardwareInterface", "HardwareBackend", "BackendConfig", "HardwareDeployment"}
BACKENDS = {"sim2real", "bam_rack_twin", "bam_sim", "mujoco", "moteus", "moteus_servo", "like_keras"}
HOME_MODULES = ("skills/skill.py", "skills/home/base.py", "skills/home/pendulum.py", "skills/home/result.py")


def names_in(source: str) -> tuple[list[str], list[str]]:
    """(HardwareInterface-family names, backend modules imported) in `source`."""
    hardware, backends = [], []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            hardware += [a.name for a in node.names if "hardware_interface" in a.name]
            backends += [a.name for a in node.names if a.name.split(".")[0] in BACKENDS]
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            hardware += [f"{module}.{a.name}" for a in node.names if a.name in HARDWARE or "hardware_interface" in module]
            backends += [module] if module.split(".")[0] in BACKENDS else []
        elif isinstance(node, ast.Name) and node.id in HARDWARE:
            hardware.append(node.id)
        elif isinstance(node, ast.Attribute) and node.attr in HARDWARE:
            hardware.append(node.attr)
    return hardware, backends


def test_robot_skills_never_imports_a_hardware_interface_or_a_backend():
    hardware = {p.name: found for p in sorted(SRC.rglob("*.py")) if (found := names_in(p.read_text())[0])}
    assert hardware == {}
    backends = {name: found for name in HOME_MODULES if (found := names_in((SRC / name).read_text())[1])}
    assert backends == {}
    # the ruler can fail
    assert names_in("from robot_msgs.control import HardwareInterface\n")[0]
    assert names_in("def f():\n    from sim2real.hardware.mujoco import MujocoConfig\n")[1]


# ---------------------------------------------------------------------------------------------------- on the twin


def seeded_copies(count: int, seed: int = 20261210) -> tuple[tuple[float, float], ...]:
    """(hidden bottom deg, start from it deg) per twin copy. The first is the copy every earlier result was measured on
    (3.7, +5.0); the rest are drawn from `seed`: bottoms anywhere in +-30 deg, starts on either side inside the friction band
    (asin(0.75 / 4.66) = 9.3 deg, where a pendulum left alone can be found hanging)."""
    rng = random.Random(seed)
    drawn = [(round(rng.uniform(-30.0, 30.0), 3), round(rng.uniform(-8.0, 8.0), 3)) for _ in range(count - 1)]
    return ((3.7, 5.0), *drawn)


COPIES = seeded_copies(8)
MOVE_AFTER_DEG = 10.0  # the move sent after homing, in the homed frame (the frame check)
# WHY 3 deg and not the gate: a position hold sags. At 10 deg gravity is 4.66 sin(10 deg) = 0.81 N.m and friction can add up to
# 0.75 N.m, over the board's 31.8 N.m/rad that is up to 2.8 deg short (measured 1.26 deg on all eight copies). How far the hold
# sags is tracking, not homing; the frame itself is held to the gate by reading against truth.
HOLD_SAG_DEG = 3.0


def twin_of_record(secret: float, *, frictionless: bool = False):
    from bam_rack_twin import schedule  # noqa: PLC0415

    _label, twin = schedule.record_twin(11)
    twin = dataclasses.replace(twin, gravity_bottom_rad=secret)
    if frictionless:
        # like_keras examples/hw_backends description.nominal(): every loss and board non-ideality off
        twin = dataclasses.replace(twin, version=f"nominal-of-{twin.version}", frictionloss_nm=0.0, damping_nm_s_rad=0.0,
                                   friction_lugre=None, friction_solref=None, friction_solimp=None, command_delay_s=None,
                                   current_loop_hz=None, current_limit=None, torque_scale=None)
    return twin


class TorqueOffset:
    """Sabotage: the drive's torque reads `offset_nm` high (a torque-constant or current-offset error). Positions are honest."""

    def __init__(self, inner, offset_nm: float) -> None:
        self.inner, self.offset_nm = inner, offset_nm
        self.simulated, self.period_s = inner.simulated, inner.period_s

    def read(self):
        state = self.inner.read()
        return state.replace(effort=state.effort + self.offset_nm)

    def write(self, command, defines=None):
        return self.inner.write(command, defines)

    def close(self):
        self.inner.close()


class IgnoresDefines:
    """Sabotage (homing_agent idea I-008): a backend that takes a define and does nothing with it, as the MuJoCo backend once did."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.simulated, self.period_s = inner.simulated, inner.period_s

    def read(self):
        return self.inner.read()

    def write(self, command, defines=None):
        return self.inner.write(command, None)

    def close(self):
        self.inner.close()


# WHY (the first real run, CAN 11 2026-11-30 02:30Z, homing_agent run real1129a): what the real board's reads add to a twin's -
# measured on the 60 s limp hang, the pendulum dead still: per-tick velocity white noise of sigma 0.33 deg/s (lag-1 autocorrelation
# -0.02), positions in steps of one output count (2^-16 rev = 0.0055 deg). The clean twin settled; the board never did.
REAL_VELOCITY_SIGMA = 0.33 * DEG
REAL_POSITION_COUNT = 2.0 * math.pi / 65536.0


class RealReads:
    """The twin read the way CAN 11's board reports (REAL_* above): seeded velocity noise, positions quantized. Truth untouched."""

    def __init__(self, inner, *, sigma: float = REAL_VELOCITY_SIGMA, count: float = REAL_POSITION_COUNT, seed: int = 1129) -> None:
        import numpy as np  # noqa: PLC0415

        self.inner, self.sigma, self.count, self.rng = inner, sigma, count, np.random.default_rng(seed)
        self.simulated, self.period_s = inner.simulated, inner.period_s

    def read(self):
        state = self.inner.read()
        position = [round(float(q) / self.count) * self.count for q in state.position]
        velocity = [float(v) + float(self.rng.normal(0.0, self.sigma)) for v in state.velocity]
        return state.replace(position=position, velocity=velocity)

    def write(self, command, defines=None):
        return self.inner.write(command, defines)

    def close(self):
        self.inner.close()


def open_copy(secret: float, start: float, *, frictionless: bool = False, offset_nm: float = 0.0, real_reads: float = 0.0,
              ignore_defines: bool = False):
    """CAN 11's twin with its bottom at `secret`, hanging `start` from it. The caller uses it in a with block."""
    from bam_rack_twin.description import station_description  # noqa: PLC0415
    from robot_msgs.control import HardwareInterface  # noqa: PLC0415  WHY here: the test, never the skill, opens the twin
    from sim2real.hardware import pendulum  # noqa: PLC0415
    from sim2real.hardware.mujoco import MujocoConfig  # noqa: PLC0415

    # WHY no integrator on the frictionless twin: like_keras's nominal is "an ideal board", and with nothing to damp it the board's
    # integral term holds the lossless pendulum in a +-1.5 deg, 0.5 Hz limit cycle (measured 2026-11-28); PD only is also the rig's
    # rule for powered joints (bam_ws memory feedback-pd-controllers-only)
    board = MujocoConfig(initial_rad=secret + start, integral_scale=0.0 if frictionless else 1.0)
    hw = HardwareInterface.from_robot_description(station_description(11), board, config=pendulum.ROBOT_CONFIG,
                                                  parameters=twin_of_record(secret, frictionless=frictionless))
    if offset_nm:
        hw = HardwareInterface(pendulum.ROBOT_CONFIG.joints, backend=TorqueOffset(hw.backend, offset_nm))
    if real_reads:
        hw = HardwareInterface(pendulum.ROBOT_CONFIG.joints, backend=RealReads(hw.backend, sigma=real_reads * REAL_VELOCITY_SIGMA))
    if ignore_defines:
        hw = HardwareInterface(pendulum.ROBOT_CONFIG.joints, backend=IgnoresDefines(hw.backend))
    return hw


def copy(frictionless: bool = False):
    """What the skill is handed: CAN 11's description priors (never the twin's bottom) and its RobotConfig."""
    from bam_rack_twin.description import station_description  # noqa: PLC0415
    from sim2real.hardware import pendulum  # noqa: PLC0415

    rd = station_description(11)
    parameters = {"frictionloss_nm": 0.0, "damping_nm_s_rad": 0.0} if frictionless else None
    return rd, pendulum.ROBOT_CONFIG, parameters


def curves(run, joint_index: int = 0):
    """{step: [(position, effort)]} of the run, by the step log (what the controller sampled, read back from the states)."""
    marks = list(run.steps)
    out: dict[str, list] = {}
    for state in run.states:
        here = [name for t, name in marks if t <= float(state.header.stamp)]
        if here:
            out.setdefault(here[-1], []).append((float(state.position[joint_index]), float(state.effort[joint_index])))
    return out


def home_on_copy(secret_deg: float = 3.7, start_deg: float = 5.0, *, skill: str = "for_robot", frictionless: bool = False,
                 offset_nm: float = 0.0, real_reads: float = 0.0, ignore_defines: bool = False, move_after: bool = False) -> dict:
    """One worker's job: home one twin copy and return plain numbers (radians; the tests print degrees). `skill`: "for_robot"
    (what a bring-up script calls), "no_cross_check" or "velocity_settle" (the two mutants). `move_after`: once homed, send a
    move to +MOVE_AFTER_DEG in the homed frame on the same open twin."""
    from robot_msgs.control.helpers import move_to, wait_until  # noqa: PLC0415
    from robot_msgs.control.joint_command import Settled  # noqa: PLC0415

    secret, start = secret_deg * DEG, start_deg * DEG
    rd, config, parameters = copy(frictionless)
    home = {"for_robot": lambda: Home.for_robot(rd, config, parameters), "no_cross_check": lambda: HomePendulumBottom(agree_deg=None),
            "velocity_settle": lambda: HomePendulumBottom(settle_measure="velocity")}[skill]()
    joint = config.joints.names[0]
    defines: list[dict] = []
    out: dict = {"secret": secret, "skill": type(home).__name__, "agree_deg": home.agree_deg, "hang": home.hang}
    with open_copy(secret, start, frictionless=frictionless, offset_nm=offset_nm, real_reads=real_reads, ignore_defines=ignore_defines) as hw:
        run = run_sequence(hw, home(rd, config, parameters),
                           on_tick=lambda tick, _state: defines.append(dict(tick.defines)) if tick.defines else None)
        result = homing_result(run.result)
        zeros = run.result.zeros.get(joint) if run.result is not None else None
        before, after = run.states[-2], run.states[-1]  # the define is the sequence's last write: read before it, read after it
        out |= {
            "status": run.status, "reason": run.result.reason if run.result is not None else "", "homed": result.homed,
            "detail": result.detail, "zero": next(iter(result.zero.values())) if result.zero else None,
            "defines": [d[joint] for d in defines], "peak_effort": max(abs(float(s.effort[0])) for s in run.states),
            "defined": zeros.defined if zeros is not None else None,
            "releases_bottom": zeros.releases.get("bottom_rad") if zeros is not None and zeros.releases else None,
            "sweep_zero": zeros.zero if zeros is not None else None,
            "disagreement": zeros.disagreement if zeros is not None else None,
            "reading_before": float(before.position[0]), "reading_after": float(after.position[0]),
            "truth_before": float(before.truth.position[0]), "truth_after": float(after.truth.position[0]),
        }
        found = curves(run)
        if SWEEP_UP in found and SWEEP_DOWN in found:
            options = dict(trim_rad=3.0 * DEG, bin_rad=0.5 * DEG, saturated_nm=0.97 * CAP_NM, window_rad=8.0 * DEG)
            out["both_curves"] = sweep_zero(found[SWEEP_UP], found[SWEEP_DOWN], **options)["bottom_rad"]
            out["up_curve_only"] = sweep_zero(found[SWEEP_UP], found[SWEEP_UP], **options)["bottom_rad"]
        if move_after and result.homed:
            move = JointCommandSequence(name="move in the homed frame", steps=[
                move_to(joint, MOVE_AFTER_DEG * DEG, 5.0 * DEG, CAP_NM, tolerance=10.0 * DEG, name="move"),
                wait_until(Settled(joints=(joint,), speed=0.5 * DEG, dwell=0.5), timeout=20.0, name="still")])
            moved = run_sequence(hw, move)
            out |= {"move_status": moved.status, "moved_reading": float(moved.states[-1].position[0]),
                    "moved_truth": float(moved.states[-1].truth.position[0])}
    return out


def limp_drop(secret_deg: float = 3.7, start_deg: float = 5.0) -> dict:
    """The contrast: lift 30 deg, let go, call wherever it comes to rest the bottom."""
    from robot_msgs.control.helpers import hold, limp, move_by, wait_until  # noqa: PLC0415
    from robot_msgs.control.joint_command import Settled  # noqa: PLC0415

    _rd, config, _ = copy()
    joint = config.joints.names[0]
    rest = Settled(joints=(joint,), speed=0.05 * DEG, dwell=1.0)
    drop = JointCommandSequence(name="limp drop from +30 deg", steps=[
        limp(joint), wait_until(rest, timeout=60.0, name="hang"), hold(joint, CAP_NM),
        move_by(joint, 30.0 * DEG, 5.0 * DEG, CAP_NM, tolerance=10.0 * DEG, name="lift"),
        wait_until(Settled(joints=(joint,), speed=0.5 * DEG, dwell=0.3), timeout=20.0, name="still"),
        limp(joint), wait_until(rest, timeout=60.0, name="drop")])
    with open_copy(secret_deg * DEG, start_deg * DEG) as hw:
        run = run_sequence(hw, drop)
    return {"status": run.status, "reason": run.result.reason, "rest": float(run.states[-1].position[0]), "secret": secret_deg * DEG}


def play(job: tuple) -> dict:
    function, arguments = job
    return {"limp_drop": limp_drop, "home": home_on_copy}[function](**arguments)


OFFSET_NM = 0.3  # N.m: moves the sweep's zero by about asin(0.3 / 4.66) = 3.7 deg; no release sees it
JOBS: dict[str, tuple] = {
    **{f"copy {i}": ("home", dict(secret_deg=secret, start_deg=start, move_after=True)) for i, (secret, start) in enumerate(COPIES)},
    "defines ignored": ("home", dict(ignore_defines=True, move_after=True)),
    "limp drop": ("limp_drop", {}),
    "torque offset": ("home", dict(skill="for_robot", offset_nm=OFFSET_NM)),
    "torque offset, no cross-check": ("home", dict(skill="no_cross_check", offset_nm=OFFSET_NM)),
    "frictionless": ("home", dict(frictionless=True)),
    "real reads 1x": ("home", dict(real_reads=1.0)),
    "real reads 2x": ("home", dict(real_reads=2.0)),
    "real reads, velocity settle": ("home", dict(skill="velocity_settle", real_reads=1.0)),
}
BUDGET_S = 270.0  # every run, side by side, must be back inside this (the whole command stays under 5 minutes)


@pytest.fixture(scope="module")
def runs() -> dict[str, dict]:
    """Every twin run of this file, played once, each in its own process (spawned: a clean interpreter per twin)."""
    # WHY a failure and not a skip: a skipped proof reads as green. The twin stack is declared (tests/homing_proof_requirements.txt).
    # WHY here and not at import: the pure tests above still run anywhere, and a full-suite run is not cut short at collection.
    missing = [name for name in TWIN_STACK if importlib.util.find_spec(name) is None]
    if missing:
        pytest.fail(f"the pendulum homing proof needs {missing}, not installed here; it never skips. Run it in its env:\n    {COMMAND}",
                    pytrace=False)
    workers = min(len(JOBS), os.cpu_count() or 4)
    pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"))
    try:
        futures = {name: pool.submit(play, job) for name, job in JOBS.items()}
        return {name: future.result(timeout=BUDGET_S) for name, future in futures.items()}
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def report(label: str, value_deg: float) -> None:
    print(f"\n  {label}: {value_deg:+.4f} deg")


def frame_problems(run: dict) -> list[str]:
    """What is wrong with the twin's frame after homing; [] when the define really moved it (homing_agent idea I-008)."""
    problems = []
    if len(run["defines"]) != 1:
        return [f"{len(run['defines'])} defines sent, expected exactly one"]
    secret, zero = run["secret"], run["zero"]
    # a define is "your position is now `position`" (robot_msgs JointCommand.define), and run_sequence reads after each write
    if abs(run["reading_after"] - run["defines"][0]) > 1e-9:
        problems.append("the reading after the define is not what was defined")
    jump = (run["reading_after"] - run["reading_before"]) - (run["truth_after"] - run["truth_before"])
    if abs(jump + zero) > 1e-6:
        problems.append(f"the reading jumped {math.degrees(jump):+.4f} deg at the define, not minus the found zero {math.degrees(zero):+.4f}")
    if abs(math.degrees(run["reading_after"] - (run["truth_after"] - secret))) >= GATE_DEG:
        problems.append("after the define the hidden bottom does not read 0 within the gate")
    if run.get("move_status") != "done":
        problems.append(f"the move after homing ended {run.get('move_status')!r}")
    else:
        if abs(math.degrees(run["moved_reading"] - (run["moved_truth"] - secret))) >= GATE_DEG:
            problems.append("after a move in the homed frame the reading is not the true angle from the hidden bottom")
        if abs(math.degrees(run["moved_truth"] - secret) - MOVE_AFTER_DEG) >= HOLD_SAG_DEG:
            problems.append(f"a move to +{MOVE_AFTER_DEG:g} deg ended {math.degrees(run['moved_truth'] - secret):+.3f} deg from the hidden bottom")
    return problems


def test_the_copies_are_seeded_and_differ():
    assert COPIES == seeded_copies(8) and COPIES[0] == (3.7, 5.0)
    assert len({secret for secret, _ in COPIES}) == 8 and max(abs(start) for _, start in COPIES) <= 8.0
    assert min(secret for secret, _ in COPIES) < -5.0 and max(secret for secret, _ in COPIES) > 5.0  # both signs, well apart
    assert any(start < 0 for _, start in COPIES) and any(start > 0 for _, start in COPIES)  # hanging on either side


@pytest.mark.parametrize("index", range(len(COPIES)))
def test_found_bottom_is_within_a_tenth_of_a_degree_of_the_hidden_one_on_every_copy(runs, index):
    run = runs[f"copy {index}"]
    assert run["skill"] == "HomePendulumBottom" and run["status"] == "done" and run["homed"], run["detail"] or run["reason"]
    error = math.degrees(run["zero"] - run["secret"])
    report(f"copy {index} (hidden bottom {COPIES[index][0]:+.3f} deg, start {COPIES[index][1]:+.3f} deg from it): found - hidden", error)
    report(f"copy {index}: releases' bottom - hidden", math.degrees(run["releases_bottom"] - run["secret"]))
    assert abs(error) < GATE_DEG
    assert run["defined"] == 0.0 and run["peak_effort"] <= CAP_NM + 1e-9


@pytest.mark.parametrize("index", range(len(COPIES)))
def test_the_define_moves_the_twins_frame_on_every_copy(runs, index):
    """homing_agent idea I-008: the define is checked on the frame AFTER it (reads and a later command), not on the record."""
    run = runs[f"copy {index}"]
    report(f"copy {index}: reading - true angle from the hidden bottom, after the define",
           math.degrees(run["reading_after"] - (run["truth_after"] - run["secret"])))
    report(f"copy {index}: after a move to +{MOVE_AFTER_DEG:g} deg, true angle from the hidden bottom", math.degrees(run["moved_truth"] - run["secret"]))
    assert frame_problems(run) == []


def test_mutation_a_backend_that_ignores_defines_fails_the_frame_check(runs):
    """The ruler can fail: the sequence still reports homed (it sent its define), and only the frame check sees nothing moved."""
    run = runs["defines ignored"]
    assert run["homed"] and len(run["defines"]) == 1
    problems = frame_problems(run)
    report("MUTANT defines ignored: reading - true angle from the hidden bottom", math.degrees(run["reading_after"] - (run["truth_after"] - run["secret"])))
    assert "the reading after the define is not what was defined" in problems
    assert "after the define the hidden bottom does not read 0 within the gate" in problems


def test_a_plain_limp_drop_from_one_side_lands_more_than_a_degree_off(runs):
    run = runs["limp drop"]
    assert run["status"] == "done", run["reason"]
    error = math.degrees(run["rest"] - run["secret"])
    report("limp drop - hidden bottom (released from +30 deg)", error)
    assert abs(error) > 1.0 > GATE_DEG  # limp-drop-only never passes the gate


@pytest.mark.parametrize("index", range(len(COPIES)))
def test_mutation_the_up_curve_alone_misses_the_bottom_on_every_copy(runs, index):
    run = runs[f"copy {index}"]
    report(f"copy {index}: up and down curves, re-read - hidden", math.degrees(run["both_curves"] - run["secret"]))
    report(f"copy {index}: MUTANT up curve only - hidden", math.degrees(run["up_curve_only"] - run["secret"]))
    assert abs(math.degrees(run["both_curves"] - run["secret"])) < GATE_DEG
    assert abs(math.degrees(run["up_curve_only"] - run["secret"])) > GATE_DEG  # the hidden-bottom gate goes red without the down sweep


def test_the_cross_check_catches_a_torque_offset_and_dropping_it_does_not(runs):
    checked = runs["torque offset"]
    assert not checked["homed"] and "the releases put it" in checked["detail"], checked["detail"]
    report("sabotaged sweep - hidden (refused)", math.degrees(checked["sweep_zero"] - checked["secret"]))
    report("releases - sweep under sabotage", math.degrees(checked["disagreement"]))

    mutant = runs["torque offset, no cross-check"]
    error = math.degrees(mutant["zero"] - mutant["secret"]) if mutant["zero"] is not None else math.nan
    report("MUTANT no cross-check: homed with error", error)
    assert mutant["homed"] and abs(error) > 1.0  # uncaught: homed, and wrong


def test_the_frictionless_twin_also_homes(runs):
    run = runs["frictionless"]
    assert run["agree_deg"] is None and not run["hang"]  # lossless: nothing limp would ever settle
    assert run["homed"], run["detail"]
    error = math.degrees(run["zero"] - run["secret"])
    report("found - hidden bottom (frictionless twin)", error)
    assert abs(error) < GATE_DEG and len(run["defines"]) == 1


@pytest.mark.parametrize("noise", [1.0, 2.0])
def test_the_twin_read_like_the_real_board_still_homes_within_a_tenth(runs, noise):
    """Failure (a) of the first real run, reproduced on the twin: with the board's measured velocity noise (and 2x for margin)
    a per-tick-velocity settle never fires and the hang times out; the skill must still home within 0.1 deg of the hidden bottom."""
    run = runs[f"real reads {noise:g}x"]
    assert run["homed"], run["detail"]
    error = math.degrees(run["zero"] - run["secret"])
    report(f"found - hidden bottom (twin read like the real board, {noise:g}x noise)", error)
    assert abs(error) < GATE_DEG and len(run["defines"]) == 1


def test_mutation_a_per_tick_velocity_settle_times_out_on_real_reads(runs):
    """The ruler can fail: the same skill with its settles judged by per-tick velocity (the pre-2026-11-30 form) never leaves
    the hang on real-like reads, exactly as real1129a did."""
    run = runs["real reads, velocity settle"]
    assert run["status"] != "done" and "'hang' was not done" in run["reason"], run["reason"]
