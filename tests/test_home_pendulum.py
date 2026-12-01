"""Home the CAN 11 pendulum at its bottom: the Home type, and HomePendulumBottom proved on the twin against a HIDDEN bottom.

    env -u VIRTUAL_ENV MUJOCO_GL=egl PYTHONPATH=/home/bam/robot_skills/src:/home/bam/robot_msgs/src:/home/bam/sim2real/src /home/bam/bam_ws/src/dev/bam_rack_twin/.venv/bin/python -m pytest -q -s -p no:cacheprovider /home/bam/robot_skills/tests/test_home_pendulum.py

Device-free: the twin is sim2real's MuJoCo backend behind a robot_msgs HardwareInterface, and the run is robot_msgs.control's one
generic executor (run_sequence). WHY a hidden bottom (vault Settings/Memory/feedback_sim_ground_truth_first.md): prove the skill
recovers a ground truth it never sees before it runs on hardware. The twin's bottom is moved to SECRET; the skill is handed CAN 11's
description priors and RobotConfig only, and every move it makes is relative.

Held here:
- the found bottom is within 0.1 deg of SECRET on the twin of record (Coulomb 0.75 N.m against gravity 4.66 N.m);
- a plain limp drop from one side on the same twin lands more than 1 deg off (the contrast);
- mutations: the up curve alone misses by more than 0.1 deg; with the cross-check dropped, a torque-sensing offset is homed (wrong),
  with it the sequence refuses, named;
- the frictionless twin (every loss off) also homes within 0.1 deg (auto-configured without releases: they would never settle);
- purity: no robot_skills module names a HardwareInterface, the Home modules import no backend, and the same inputs give a
  byte-identical sequence whose every powered command stays under the 3 N.m cap.
"""

from __future__ import annotations

import ast
import dataclasses
import importlib.util
import json
import math
from pathlib import Path

import pytest

robot_msgs = pytest.importorskip("robot_msgs")
from robot_msgs.control import JointCommandSequence, JointTable, Servo, run_sequence  # noqa: E402
from robot_msgs.control.primitives import Command, ZeroCrossing  # noqa: E402
from robot_msgs.control.zero_crossing import sweep_zero  # noqa: E402
from robot_msgs.robot import RobotConfig  # noqa: E402

from robot_skills import Home, HomePendulumBottom, homing_result  # noqa: E402
from robot_skills.skills.home.pendulum import SWEEP_DOWN, SWEEP_UP  # noqa: E402

SRC = Path(__file__).resolve().parents[1] / "src" / "robot_skills"
DEG = math.pi / 180.0
SECRET = 3.7 * DEG  # the twin's bottom; the skill never sees it
START = 5.0 * DEG  # where the pendulum hangs at the start, from SECRET: inside the friction band
CAP_NM = 3.0  # CAN 11's tape cap, under its 4 N.m board schedule (sim2real MujocoConfig.cap_nm)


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

twin = pytest.mark.skipif(importlib.util.find_spec("bam_rack_twin") is None, reason="the pendulum twin's runtime is bam_rack_twin's venv")


def twin_of_record(*, frictionless: bool = False):
    from bam_rack_twin import schedule  # noqa: PLC0415

    _label, twin = schedule.record_twin(11)
    twin = dataclasses.replace(twin, gravity_bottom_rad=SECRET)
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


def run_on_twin(sequence, *, frictionless: bool = False, offset_nm: float = 0.0, real_reads: float = 0.0):
    """Run `sequence` on CAN 11's twin with its bottom at SECRET, hanging START from it. Returns (run, the defines sent)."""
    from bam_rack_twin.description import station_description  # noqa: PLC0415
    from robot_msgs.control import HardwareInterface  # noqa: PLC0415  WHY here: the test, never the skill, opens the twin
    from sim2real.hardware import pendulum  # noqa: PLC0415
    from sim2real.hardware.mujoco import MujocoConfig  # noqa: PLC0415

    # WHY no integrator on the frictionless twin: like_keras's nominal is "an ideal board", and with nothing to damp it the board's
    # integral term holds the lossless pendulum in a +-1.5 deg, 0.5 Hz limit cycle (measured 2026-11-28); PD only is also the rig's
    # rule for powered joints (bam_ws memory feedback-pd-controllers-only)
    board = MujocoConfig(initial_rad=SECRET + START, integral_scale=0.0 if frictionless else 1.0)
    hw = HardwareInterface.from_robot_description(station_description(11), board,
                                                  config=pendulum.ROBOT_CONFIG, parameters=twin_of_record(frictionless=frictionless))
    if offset_nm:
        hw = HardwareInterface(pendulum.ROBOT_CONFIG.joints, backend=TorqueOffset(hw.backend, offset_nm))
    if real_reads:
        hw = HardwareInterface(pendulum.ROBOT_CONFIG.joints, backend=RealReads(hw.backend, sigma=real_reads * REAL_VELOCITY_SIGMA))
    defines = []
    with hw:
        run = run_sequence(hw, sequence, on_tick=lambda tick, _state: defines.append(dict(tick.defines)) if tick.defines else None)
    return run, defines


def copy(frictionless: bool = False):
    """What the skill is handed: CAN 11's description priors (never the twin's bottom) and its RobotConfig."""
    from bam_rack_twin.description import station_description  # noqa: PLC0415
    from sim2real.hardware import pendulum  # noqa: PLC0415

    rd = station_description(11)
    parameters = {"frictionloss_nm": 0.0, "damping_nm_s_rad": 0.0} if frictionless else None
    return rd, pendulum.ROBOT_CONFIG, parameters


def report(label: str, value_deg: float) -> None:
    print(f"\n  {label}: {value_deg:+.4f} deg")


@pytest.fixture(scope="module")
def homed_on_record():
    rd, config, parameters = copy()
    run, defines = run_on_twin(Home.for_robot(rd, config, parameters)(rd, config, parameters))
    return run, defines


@twin
def test_found_bottom_is_within_a_tenth_of_a_degree_of_the_hidden_one(homed_on_record):
    run, defines = homed_on_record
    result = homing_result(run.result)
    assert result.homed, result.detail
    joint, (zero,) = next(iter(result.zero)), result.zero.values()
    error = math.degrees(zero - SECRET)
    report("found - secret bottom (twin of record)", error)
    zeros = run.result.zeros[joint]
    report("releases' bottom - secret", math.degrees(zeros.releases["bottom_rad"] - SECRET))
    assert abs(error) < 0.1
    # the sequence itself defined it: one define, so the bottom reads 0 from here on
    assert len(defines) == 1 and zeros.defined == 0.0
    # WHY in the defined frame (2026-11-28, H2 unblock): a define is "your position is now `position`" (robot_msgs
    # JointCommand.define) and run_sequence reads AFTER each write, so the last state already reads the new frame. The
    # first form, `define == final - zero`, held only on the pre-W0.7 twin, which ignored defines (plan §1 row 18).
    last = run.states[-1]
    final = float(last.position[0])
    assert final == pytest.approx(defines[0][joint], abs=1e-9)  # re-framed, once: reads exactly what was defined
    assert last.truth is not None
    report("reading - true angle from the secret bottom, after the define", math.degrees(final - (float(last.truth.position[0]) - SECRET)))
    assert abs(math.degrees(final - (float(last.truth.position[0]) - SECRET))) < 0.1  # the hidden bottom now reads 0
    peak = max(abs(float(s.effort[0])) for s in run.states)
    assert peak <= CAP_NM + 1e-9


@twin
def test_a_plain_limp_drop_from_one_side_lands_more_than_a_degree_off():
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
    run, _ = run_on_twin(drop)
    assert run.status == "done", run.result.reason
    error = math.degrees(float(run.states[-1].position[0]) - SECRET)
    report("limp drop - secret bottom (released from +30 deg)", error)
    assert abs(error) > 1.0


def curves(run, joint_index: int = 0):
    """{step: [(position, effort)]} of the run, by the step log (what the controller sampled, read back from the states)."""
    marks = list(run.steps)
    out: dict[str, list] = {}
    for state in run.states:
        here = [name for t, name in marks if t <= float(state.header.stamp)]
        if here:
            out.setdefault(here[-1], []).append((float(state.position[joint_index]), float(state.effort[joint_index])))
    return out


@twin
def test_mutation_the_up_curve_alone_misses_the_bottom(homed_on_record):
    run, _ = homed_on_record
    found = curves(run)
    options = dict(trim_rad=3.0 * DEG, bin_rad=0.5 * DEG, saturated_nm=0.97 * CAP_NM, window_rad=8.0 * DEG)
    both = sweep_zero(found[SWEEP_UP], found[SWEEP_DOWN], **options)
    up_only = sweep_zero(found[SWEEP_UP], found[SWEEP_UP], **options)
    report("up and down curves, re-read - secret", math.degrees(both["bottom_rad"] - SECRET))
    report("MUTANT up curve only - secret", math.degrees(up_only["bottom_rad"] - SECRET))
    assert abs(math.degrees(both["bottom_rad"] - SECRET)) < 0.1
    assert abs(math.degrees(up_only["bottom_rad"] - SECRET)) > 0.1  # the hidden-bottom gate goes red without the down sweep


@twin
def test_the_cross_check_catches_a_torque_offset_and_dropping_it_does_not():
    rd, config, parameters = copy()
    offset = 0.3  # N.m: moves the sweep's zero by about asin(0.3 / 4.66) = 3.7 deg; no release sees it
    checked, _ = run_on_twin(HomePendulumBottom()(rd, config, parameters), offset_nm=offset)
    result = homing_result(checked.result)
    assert not result.homed and "the releases put it" in result.detail, result.detail
    zeros = checked.result.zeros[config.joints.names[0]]
    report("sabotaged sweep - secret (refused)", math.degrees(zeros.zero - SECRET))
    report("releases - sweep under sabotage", math.degrees(zeros.disagreement))

    unchecked, _ = run_on_twin(HomePendulumBottom(agree_deg=None)(rd, config, parameters), offset_nm=offset)
    mutant = homing_result(unchecked.result)
    error = math.degrees(next(iter(mutant.zero.values())) - SECRET) if mutant.zero else math.nan
    report("MUTANT no cross-check: homed with error", error)
    assert mutant.homed and abs(error) > 1.0  # uncaught: homed, and wrong


@twin
def test_the_frictionless_twin_also_homes():
    rd, config, parameters = copy(frictionless=True)
    home = Home.for_robot(rd, config, parameters)
    assert home.agree_deg is None and not home.hang  # lossless: nothing limp would ever settle
    run, defines = run_on_twin(home(rd, config, parameters), frictionless=True)
    result = homing_result(run.result)
    assert result.homed, result.detail
    error = math.degrees(next(iter(result.zero.values())) - SECRET)
    report("found - secret bottom (frictionless twin)", error)
    assert abs(error) < 0.1 and len(defines) == 1


@twin
@pytest.mark.parametrize("noise", [1.0, 2.0])
def test_the_twin_read_like_the_real_board_still_homes_within_a_tenth(noise):
    """Failure (a) of the first real run, reproduced on the twin: with the board's measured velocity noise (and 2x for margin)
    a per-tick-velocity settle never fires and the hang times out; the skill must still home within 0.1 deg of the hidden bottom."""
    rd, config, parameters = copy()
    run, defines = run_on_twin(Home.for_robot(rd, config, parameters)(rd, config, parameters), real_reads=noise)
    result = homing_result(run.result)
    assert result.homed, result.detail
    error = math.degrees(next(iter(result.zero.values())) - SECRET)
    report(f"found - secret bottom (twin read like the real board, {noise:g}x noise)", error)
    assert abs(error) < 0.1 and len(defines) == 1


@twin
def test_mutation_a_per_tick_velocity_settle_times_out_on_real_reads():
    """The ruler can fail: the same skill with its settles judged by per-tick velocity (the pre-2026-11-30 form) never leaves
    the hang on real-like reads, exactly as real1129a did."""
    rd, config, parameters = copy()
    run, _ = run_on_twin(HomePendulumBottom(settle_measure="velocity")(rd, config, parameters), real_reads=1.0)
    assert run.status != "done" and "'hang' was not done" in run.result.reason, run.result.reason
