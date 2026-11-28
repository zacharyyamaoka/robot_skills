"""The calibration skills: pure functions. calibration_sequence is data out; identify fits recorded states; running is robot_msgs'.

    env -u VIRTUAL_ENV PYTHONPATH=/home/bam/robot_skills/src:/home/bam/robot_msgs/src:/home/bam/sim2real/src /home/bam/sim2real/.venv/bin/python -m pytest -q /home/bam/robot_skills/tests/test_calibrate.py

WHY (Zach, Daily Note 2026-11-28): "So all the skills become like these pure functional things, very lightweight. They don't need to
know about the hardware interface... This is a classic tiered architecture." Held here, with no hardware and no bus:
- no module of robot_skills names a HardwareInterface (AST), and importing it loads neither sim2real nor robot_msgs;
- states recorded by the one generic executor (robot_msgs.control.run_sequence) on sim2real's analytical pendulum fit to typed,
  recovered parameters through identify, and a wrong world fails the score;
- the same sequence runs on two backends through that executor, only the BackendConfig changed;
- calibration_sequence is deterministic (byte-identical; the tracer's sequences when its runtime is here).
"""

from __future__ import annotations

import ast
import dataclasses
import math
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

try:
    import numpy as np
    from robot_msgs.control import (Condition, FollowEnded, HardwareInterface, JointCommand, JointCommandSequence, JointTable, Servo,
                                    ServoCommand, run_sequence)
    from robot_msgs.control.primitives import Command
    from robot_msgs.robot import RobotConfig
    from robot_msgs.std import Header
    from robot_msgs.trajectory import ServoCommandTrajectory
except (ModuleNotFoundError, ImportError) as missing:  # pragma: no cover - the skills themselves need neither
    raise unittest.SkipTest(f"the calibrate tests record runs through robot_msgs' run_sequence: {missing}") from missing

try:
    from sim2real.hardware import AnalyticalConfig, KinematicConfig
except ModuleNotFoundError:  # pragma: no cover
    AnalyticalConfig = KinematicConfig = None

from robot_skills import CalibrationResult, identify

SRC = Path(__file__).resolve().parents[1] / "src"
JOINT = "hinge"
CONFIG = RobotConfig.for_hardware("bench", JointTable(bus="sim", joints={JOINT: Servo(can_id=1)}))
HIDDEN = {"armature_kg_m2": 0.02, "damping_nm_s_rad": 0.05, "gravity_nm": 0.30, "gravity_bottom_rad": 0.0, "frictionloss_nm": 0.0}
PID = SimpleNamespace(kp=2.0 * math.pi * 2.0, kd=2.0 * math.pi * 0.05)  # per rev, as a moteus board's (the backend divides by 2 pi)
PERIOD = 0.01


@dataclasses.dataclass(frozen=True)
class PendulumParameters:
    armature_kg_m2: float
    damping_nm_s_rad: float
    gravity_nm: float


@dataclasses.dataclass(frozen=True)
class Tracking:
    rms_rad: float


def tape_sequence(name: str, commands) -> JointCommandSequence:
    trajectory = ServoCommandTrajectory.from_servo_commands(commands)
    return JointCommandSequence(joint_names=(JOINT,), name=name,
                                steps=(Command((JointCommand(joint=JOINT, mode="follow", trajectory=trajectory),)), Condition((FollowEnded(1e9),))))


def torque_sequences() -> tuple[JointCommandSequence, ...]:
    """Two feed-forward chirps (zero gains: the torque is the command), the excitation a pendulum regression needs."""
    out = []
    for name, amplitude in (("chirp-small", 0.08), ("chirp-large", 0.16)):
        t = np.arange(400) * PERIOD
        tau = amplitude * np.sin(2 * math.pi * (0.5 + 1.5 * t / t[-1]) * t)
        out.append(tape_sequence(name, [ServoCommand(name=(JOINT,), position=np.zeros(1), velocity=np.zeros(1), feedforward_effort=np.array([u]),
                                                     stiffness=np.zeros(1), damping=np.zeros(1), max_effort=np.array([4.0]),
                                                     header=Header(stamp=float(s))) for s, u in zip(t, tau)]))
    return tuple(out)


def sine_sequence() -> JointCommandSequence:
    t = np.arange(200) * PERIOD
    return tape_sequence("sine", [ServoCommand(name=(JOINT,), position=np.array([0.2 * math.sin(2 * math.pi * s)]), velocity=np.zeros(1),
                                               max_effort=np.array([4.0]), header=Header(stamp=float(s))) for s in t])


def record(backend, sequences, parameters=HIDDEN) -> dict:
    """The executor's side, not a skill: each sequence on a fresh HardwareInterface through robot_msgs' run_sequence."""
    out = {}
    for sequence in sequences:
        with HardwareInterface.from_robot_description(None, backend, config=CONFIG, parameters=parameters) as hw:
            run = run_sequence(hw, sequence)
        assert run.status == "done", run.result
        out[sequence.name] = run.states
    return out


def fit_pendulum(records) -> PendulumParameters:
    """Test oracle: I q'' + b q' + G sin q = tau by least squares on each period's mid-point (the RK4 holds tau over a period)."""
    rows, rhs = [], []
    for states in records.values():
        q = np.array([s.position[0] for s in states])
        qd = np.array([s.velocity[0] for s in states])
        tau = np.array([s.effort[0] for s in states])
        qdd = np.diff(qd) / PERIOD
        qm, qdm = 0.5 * (q[1:] + q[:-1]), 0.5 * (qd[1:] + qd[:-1])
        rows.append(np.column_stack([qdd, qdm, np.sin(qm)]))
        rhs.append(tau[1:])  # the torque applied over period k is what read k+1 reports
    (inertia, damping, gravity), *_ = np.linalg.lstsq(np.vstack(rows), np.concatenate(rhs), rcond=None)
    return PendulumParameters(float(inertia), float(damping), float(gravity))


def within(parameters: PendulumParameters, truth: dict, rel: float = 0.05) -> dict:
    return {name: math.isclose(getattr(parameters, name), truth[name], rel_tol=rel) for name in ("armature_kg_m2", "damping_nm_s_rad", "gravity_nm")}


def score_pendulum(parameters: PendulumParameters, records) -> dict:
    checks = within(parameters, HIDDEN)
    return {"checks": checks, "passed": all(checks.values())}


def fit_tracking(records) -> Tracking:
    target = np.asarray(sine_sequence().primitives[0].commands[0].trajectory.positions)[:, 0]
    errors = [float(states[k + 1].position[0]) - float(target[k]) for states in records.values() for k in range(len(target))]
    return Tracking(math.sqrt(sum(e * e for e in errors) / len(errors)))


@unittest.skipIf(AnalyticalConfig is None, "sim2real's analytical and kinematic backends are not importable here")
class IdentifyRecordedRuns(unittest.TestCase):
    def test_states_from_the_analytical_pendulum_fit_to_typed_recovered_parameters(self):
        runs = record(AnalyticalConfig(period_s=PERIOD, initial_rad=0.0, pid=PID), torque_sequences())
        result = identify(None, runs, fit=fit_pendulum, score=score_pendulum)
        self.assertIsInstance(result, CalibrationResult)
        self.assertIsInstance(result.parameters, PendulumParameters)
        self.assertTrue(result.ok, (result.parameters, result.score))
        self.assertEqual(result.evidence["runs"], ("chirp-small", "chirp-large"))
        self.assertEqual(result.evidence["states"]["chirp-small"], 401)  # one read before the first write, one after each

    def test_the_ruler_can_fail_a_wrong_world(self):
        # WHY: a score that passes everything proves nothing; the same fit on a heavier pendulum must fail it
        heavy = {**HIDDEN, "armature_kg_m2": 0.03}
        runs = record(AnalyticalConfig(period_s=PERIOD, initial_rad=0.0, pid=PID), torque_sequences(), parameters=heavy)
        result = identify(None, runs, fit=fit_pendulum, score=score_pendulum)
        self.assertTrue(within(result.parameters, heavy)["armature_kg_m2"])  # it recovered the heavier world ...
        self.assertFalse(result.ok)                                           # ... which is not the ruler's

    def test_the_same_sequence_on_two_backends_through_the_generic_executor(self):
        sequence = sine_sequence()
        kinematic = identify(None, record(KinematicConfig(period_s=PERIOD), [sequence]), fit=fit_tracking, score=lambda p, r: p.rms_rad < 1e-9)
        analytical = identify(None, record(AnalyticalConfig(period_s=PERIOD, initial_rad=0.0, pid=PID), [sequence]), fit=fit_tracking,
                              score=lambda p, r: p.rms_rad < 1e-9)
        self.assertEqual(kinematic.parameters.rms_rad, 0.0)    # a perfect tracker
        self.assertGreater(analytical.parameters.rms_rad, 1e-4)  # a plant with inertia lags its target
        self.assertTrue(kinematic.ok)
        self.assertFalse(analytical.ok)


class IdentifyIsPure(unittest.TestCase):
    def test_sensors_shape_what_the_fit_reads_and_unscored_is_never_ok(self):
        seen = []
        result = identify(None, {"a": [1, 2], "b": [3]}, fit=lambda records: seen.append(records) or len(records),
                          sensors=lambda runs: {name: [x * 10 for x in states] for name, states in runs.items()})
        self.assertEqual(seen, [{"a": [10, 20], "b": [30]}])
        self.assertEqual(result.parameters, 2)
        self.assertIsNone(result.score)
        self.assertFalse(result.ok)
        self.assertEqual(result.evidence["sensors"], "modelled (a simulated world's)")

    def test_fit_is_required_and_runs_must_exist(self):
        with self.assertRaises(TypeError):
            identify(None, {"a": [1]})
        with self.assertRaises(ValueError):
            identify(None, {}, fit=len)


class NoHardwareInterfaceInRobotSkills(unittest.TestCase):
    def test_no_module_names_a_hardware_interface(self):
        """AST: no import of robot_msgs' hardware_interface module, and no name or attribute HardwareInterface / HardwareBackend /
        BackendConfig, in any robot_skills module. Held red on a planted violation below."""
        offenders = {path.name: found for path in sorted((SRC / "robot_skills").rglob("*.py")) if (found := hardware_names(path.read_text()))}
        self.assertEqual(offenders, {})
        self.assertTrue(hardware_names("from robot_msgs.control import HardwareInterface\n"))
        self.assertTrue(hardware_names("import robot_msgs.control.hardware_interface as h\n"))
        self.assertTrue(hardware_names("def f(x):\n    return x.HardwareBackend\n"))

    def test_importing_and_identifying_loads_neither_sim2real_nor_robot_msgs(self):
        code = ("import sys, robot_skills; from robot_skills import identify; identify(None, {'r': [1, 2]}, fit=len); "
                "bad = sorted(m for m in sys.modules if m.split('.')[0] in ('sim2real', 'robot_msgs', 'numpy')); assert not bad, bad")
        done = subprocess.run([sys.executable, "-c", code], env={"PYTHONPATH": str(SRC)}, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)


HARDWARE = {"HardwareInterface", "HardwareBackend", "BackendConfig", "HardwareDeployment"}


def hardware_names(source: str) -> list[str]:
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found += [a.name for a in node.names if "hardware_interface" in a.name]
        elif isinstance(node, ast.ImportFrom):
            found += [f"{node.module}.{a.name}" for a in node.names if a.name in HARDWARE or "hardware_interface" in (node.module or "")]
        elif isinstance(node, ast.Name) and node.id in HARDWARE:
            found.append(node.id)
        elif isinstance(node, ast.Attribute) and node.attr in HARDWARE:
            found.append(node.attr)
    return found


def tracer_available() -> bool:
    try:
        import bam_rack_twin  # noqa: F401, PLC0415
        import sim2real.examples  # noqa: F401, PLC0415
    except ModuleNotFoundError:
        return False
    return True


@unittest.skipUnless(tracer_available(), "the pendulum tracer's runtime (bam_rack_twin's venv) is not here")
class CalibrationSequenceIsDeterministic(unittest.TestCase):
    def test_the_same_description_gives_byte_identical_sequences(self):
        import hashlib  # noqa: PLC0415
        import json  # noqa: PLC0415

        import sim2real  # noqa: PLC0415

        from robot_skills import calibration_sequence  # noqa: PLC0415

        twin = sim2real.examples.pendulum_can11()

        def digest():
            return hashlib.sha256(b"".join(json.dumps(s.to_dict(), sort_keys=True).encode() for s in calibration_sequence(twin.description))).hexdigest()

        first = digest()
        self.assertEqual(first, digest())


if __name__ == "__main__":
    unittest.main()
