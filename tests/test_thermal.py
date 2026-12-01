"""Device-free C9 identification and cutoff on a synthetic two-node thermal plant.

Run in the dispatcher environment documented in tests/twins.py:

    env BAM_LANE_NO_DEVICES=1 CAPMIG_DEPENDENCIES=/home/bam/worktrees/capmig/verification/wave3-base bash /tmp/capmig-run-lane /home/bam/worktrees/capmig/C9 robot_skills tests/test_thermal.py

The fit sees a tuple of (stamped ServoCommands, SequenceRun) pairs in joint
coordinates. The synthetic drive applies the recorded d-axis current exactly
and reports winding temperature on ServoState.temperature. The public nominal
description supplies resistance_line_to_line and max_winding_c. Winding-to-
ambient DC resistance and the dominant thermal pole are scored from the
hidden network. No measured-current or sensor semantics are inferred for a
real drive.
"""

from __future__ import annotations

import ast
import math
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from purity import names_in


JOINT = "thermal_test_axis"
PERIOD_S = 0.1
START_POSITION_RAD = 0.35
RESISTANCE_LINE_TO_LINE_OHM = 1.6
MAX_WINDING_C = 80.0  # HW/thermal.py's winding ceiling at bff6c090c.


def _nominal_copy():
    from robot_msgs.control import JointTable, Servo
    from robot_msgs.robot import RobotConfig

    description = SimpleNamespace(
        name="synthetic motor",
        resistance_line_to_line=RESISTANCE_LINE_TO_LINE_OHM,
        max_winding_c=MAX_WINDING_C,
    )
    config = RobotConfig.for_hardware("thermal twin", JointTable(joints={JOINT: Servo(can_id=1)}))
    return description, config


def acceptance_plan():
    """Build the nominal plan for dispatcher byte comparison."""
    from robot_skills.skills.system_id.thermal import thermal_sequence

    description, config = _nominal_copy()
    return thermal_sequence(description, config, JOINT), description


def _is_temperature_guard(failure):
    from robot_msgs.control.primitives import Above

    predicate = failure.predicate
    return isinstance(predicate, Above) and predicate.joint == JOINT and predicate.channel == "temperature"


def _temperature_guards(plan):
    from robot_msgs.control.primitives import Condition

    return tuple(
        failure for primitive in plan.primitives if isinstance(primitive, Condition)
        for failure in primitive.fail if _is_temperature_guard(failure)
    )


def test_plan_is_pure_repeatable_and_carries_a_named_temperature_cutoff():
    from robot_msgs.control import JointCommandSequence
    from robot_msgs.control.primitives import Command
    from robot_skills.skills.system_id import thermal

    source = Path(thermal.__file__).read_text()
    assert names_in(source) == ([], [])
    for node in ast.parse(source).body:
        if isinstance(node, ast.Import):
            assert all(alias.name.split(".")[0] != "robot_msgs" for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] != "robot_msgs"
    first, _ = acceptance_plan()
    second, _ = acceptance_plan()
    assert isinstance(first, JointCommandSequence)
    assert first.joints == (JOINT,)
    assert first.to_dict() == second.to_dict()
    assert any(
        command.mode == "heat" and command.joint == JOINT
        for step in first.primitives if isinstance(step, Command) for command in step.commands
    )
    guards = _temperature_guards(first)
    assert guards, "the joint's heating must carry an explicit temperature FailWhen"
    assert all(guard.reason.strip() and guard.predicate.limit <= MAX_WINDING_C for guard in guards)


@dataclass(frozen=True)
class _ThermalWorld:
    winding_to_case_k_per_w: float
    case_to_air_k_per_w: float
    winding_j_per_k: float
    case_j_per_k: float

    def derivatives(self, winding_rise, case_rise, power_w):
        conducted_w = (winding_rise - case_rise) / self.winding_to_case_k_per_w
        vented_w = case_rise / self.case_to_air_k_per_w
        return (power_w - conducted_w) / self.winding_j_per_k, (conducted_w - vented_w) / self.case_j_per_k

    def steady_resistance(self):
        return self.winding_to_case_k_per_w + self.case_to_air_k_per_w

    def dominant_time_constant(self):
        internal = 1.0 / self.winding_to_case_k_per_w
        winding_rate = internal / self.winding_j_per_k
        case_rate = (internal + 1.0 / self.case_to_air_k_per_w) / self.case_j_per_k
        cross = internal**2 / (self.winding_j_per_k * self.case_j_per_k)
        slow_rate = (winding_rate + case_rate - math.sqrt((winding_rate - case_rate)**2 + 4 * cross)) / 2
        return 1.0 / slow_rate


COMPACT = _ThermalWorld(1.1, 2.7, 2.5, 10.0)
INSULATED = _ThermalWorld(1.8, 4.0, 3.2, 11.0)


class _ThermalAdapter:
    """Synthetic winding and case around the stock kinematic backend."""

    simulated = True
    supports_heat = True

    def __init__(self, kinematic, world, ambient_c):
        self.kinematic = kinematic
        self.period_s = kinematic.period_s
        self.world = world
        self.ambient_c = ambient_c
        self.rise = (0.0, 0.0)
        self.currents = []

    def read(self):
        return self.kinematic.read().replace(temperature=[self.ambient_c + self.rise[0]], truth=None)

    def write(self, command, defines=None):
        self.kinematic.write(command, defines)
        requested = command.d_axis_current
        current = float(requested[0]) if requested is not None and math.isfinite(requested[0]) else 0.0
        if current:
            assert command.mode == ("stop",), "heat current is only applied at standstill"
        self.currents.append(current)
        # WHY the factor: phase resistance is half the line-to-line value. d-axis
        # current is a phase amplitude, so the three-phase loss is 1.5 R_phase I².
        power = 0.75 * RESISTANCE_LINE_TO_LINE_OHM * current**2
        winding, case = self.rise
        step = self.period_s
        first = self.world.derivatives(winding, case, power)
        second = self.world.derivatives(winding + step * first[0] / 2, case + step * first[1] / 2, power)
        third = self.world.derivatives(winding + step * second[0] / 2, case + step * second[1] / 2, power)
        fourth = self.world.derivatives(winding + step * third[0], case + step * third[1], power)
        self.rise = tuple(
            initial + step * (start + 2 * mid1 + 2 * mid2 + end) / 6
            for initial, start, mid1, mid2, end in zip(self.rise, first, second, third, fourth, strict=True)
        )

    def close(self):
        self.kinematic.close()


def _play(plan, world, ambient_c):
    from robot_msgs.control import HardwareInterface, run_sequence
    from sim2real.hardware import KinematicConfig

    description, config = _nominal_copy()
    kin = KinematicConfig(period_s=PERIOD_S, initial_rad=START_POSITION_RAD).build(description, config)
    backend = _ThermalAdapter(kin, world, ambient_c)
    commands = []

    def record(tick, _state):
        assert not tick.defines, "a thermal experiment does not change the joint frame"
        commands.append(tick.command)

    with HardwareInterface(config.joints, backend=backend) as hardware:
        run = run_sequence(hardware, plan, max_seconds=900.0, on_tick=record)
        # Read the applied-current history in context. Closing the wrapper must
        # not supply the cutoff that the plan or controller was supposed to do.
        assert len(run.states) == len(commands) + 1
        assert [command.header.stamp for command in commands] == [
            state.header.stamp for state in run.states[:-1]
        ]
        assert backend.currents and backend.currents[-1] == 0.0, "the thermal sequence left heat active"
        assert all(float(state.position[0]) == START_POSITION_RAD for state in run.states)
        assert all(state.truth is None for state in run.states)
        applied = tuple(backend.currents)
    return (tuple(commands), run), applied


@pytest.mark.parametrize(("hidden", "ambient_c"), [(COMPACT, 22.0), (INSULATED, 25.5)],
                         ids=["compact", "insulated"])
def test_fit_recovers_two_hidden_thermal_worlds(hidden, ambient_c):
    from robot_models.results import ThermalModel
    from robot_skills.skills.system_id.thermal import identify_thermal

    plan, description = acceptance_plan()
    record, applied = _play(plan, hidden, ambient_c)
    _, run = record
    assert run.status == "done", run.result.reason
    assert max(applied) > 0
    temperatures = [float(state.temperature[0]) for state in run.states]
    assert max(temperatures) > temperatures[0], "the commanded heat must warm the physical twin"
    model = identify_thermal(description, (record,))
    assert isinstance(model, ThermalModel)
    assert model.ok, model.detail
    for measured, actual, unit in (
        (model.thermal_resistance_k_per_w, hidden.steady_resistance(), "K/W"),
        (model.thermal_time_constant_s, hidden.dominant_time_constant(), "s"),
    ):
        assert measured is not None and math.isfinite(measured) and measured > 0
        error = abs(measured - actual) / actual
        print(f"Hidden {actual:.5f} {unit}, fitted {measured:.5f} {unit}, relative error {error:.3%}")
        assert error <= 0.10


def test_active_heat_aborts_by_name_and_guard_removal_fails_same_ruler():
    from robot_msgs.control.primitives import Condition

    plan, _ = acceptance_plan()
    guards = _temperature_guards(plan)
    assert guards
    cutoff = min(guard.predicate.limit for guard in guards)
    names = {guard.reason for guard in guards if guard.predicate.limit == cutoff}
    ambient_c = cutoff - 0.10

    def require_cutoff(run, applied):
        assert max(applied) > 0, "the hot world must heat past the cutoff during execution"
        temperatures = [float(state.temperature[0]) for state in run.states]
        crossed = next(index for index, reading in enumerate(temperatures) if reading > cutoff)
        assert run.status == "fault", "the hot world did not fault at the cutoff"
        assert any(name in run.result.reason for name in names), run.result.reason
        assert all(current == 0.0 for current in applied[crossed:]), "current continued after the sensed cutoff"
        print(f"Winding crossed {cutoff:.2f} °C at {run.states[crossed].header.stamp:.2f} s, "
              f"at {temperatures[crossed]:.4f} °C. {run.result.reason}")

    (_, run), applied = _play(plan, INSULATED, ambient_c)
    require_cutoff(run, applied)

    mutant = plan.replace(steps=tuple(
        step.replace(fail=tuple(failure for failure in step.fail if not _is_temperature_guard(failure)))
        if isinstance(step, Condition) else step for step in plan.primitives
    ))
    (_, unguarded), mutant_current = _play(mutant, INSULATED, ambient_c)
    assert unguarded.status == "done", unguarded.result.reason
    peak = max(float(state.temperature[0]) for state in unguarded.states)
    assert any(float(state.temperature[0]) > cutoff and current > 0.0
               for state, current in zip(unguarded.states, mutant_current))
    with pytest.raises(AssertionError, match="hot world did not fault at the cutoff"):
        require_cutoff(unguarded, mutant_current)
    print(f"Removing only the temperature guard reached {peak:.4f} °C without a fault")
