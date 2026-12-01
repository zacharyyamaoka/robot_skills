"""A load from rest starts where the controller holds the arm, never where the arm is measured.

WHY (Dec 1 2026, pick_loop_agent's five-bar MuJoCo drop-at-lift run, seed 1): a pick that ends at rest at ready is held by
the controller at the plan's last point, while a PD-servoed arm under gravity sags a few mrad below it. The next pick,
loaded from the measured state, made the commanded position jump by that sag in one tick (6.78 mrad on joint 1 from rest:
a 3.4 rad/s velocity jump, above every joint limit the planner commands) - the splice-continuity gate's miss. The command
stream must stay continuous across a load exactly as across a splice.

Against test_pick_loop.py's fakes, with a plant whose measured state sits a fixed offset from the command (the sag).
"""

from __future__ import annotations

import numpy as np
import pytest
from test_pick_loop import DT, JOINTS, READY, Cell, items
from test_pick_loop_drop_at_lift import _items, drop_cell

from robot_msgs.sensor import JointState

SAG = np.array([0.0, 0.0, -0.006])  # measured - commanded while the arm holds still (a gravity sag)


def _run_sagging(cell: Cell, seconds: float) -> list[float]:
    """Cell.run with the measured state = the commanded hold + SAG; returns every load's jump from the held command."""
    controller = cell.controller
    jumps: list[float] = []
    load = controller.load

    def checked_load(trajectory, **kwargs):
        if controller.status == "done":
            held = controller.predicted_state(controller.clock_s).position
            first = (trajectory.trajectory if hasattr(trajectory, "trajectory") else trajectory).positions[0]
            jumps.append(float(np.max(np.abs(np.asarray(first) - held))))
        return load(trajectory, **kwargs)

    controller.load = checked_load
    now = 0.0

    def measured():
        commanded = controller.predicted_state(controller.clock_s)
        return JointState(name=JOINTS, position=np.asarray(commanded.position) + SAG, velocity=commanded.velocity)

    state = measured()
    cell.loop.start(now, state)
    while now < seconds:
        signals = cell.signals()
        controller.tick(state, DT, signals)
        now = round(now + DT, 9)
        state = measured()
        cell.loop.tick(now, state, signals)
    return jumps


@pytest.mark.parametrize("build", [
    pytest.param(lambda: Cell(items(a=dict(xyz=(0.0, 0.2, 0.0)), b=dict(xyz=(-0.1, 0.25, 0.0))), pipelined=False),
                 id="baseline"),
    pytest.param(lambda: drop_cell(_items(), pipelined=False), id="drop_at_lift"),
])
def test_a_load_from_rest_starts_at_the_held_command_not_the_measured_sag(build):
    cell = build()
    jumps = _run_sagging(cell, 25.0)
    assert jumps, "no load from rest happened: the test exercises nothing"
    assert max(jumps) < 1e-9, f"the command jumped {max(jumps) * 1e3:.2f} mm/mrad at a load from rest"
    assert cell.loop.stats["successes"] >= 2


def test_a_load_from_idle_still_starts_where_the_arm_is_measured():
    """Idle (nothing loaded yet) or aborted, the controller holds the measured arm: the plan starts there."""
    cell = Cell(items(a=dict(xyz=(0.0, 0.2, 0.0))), pipelined=False)
    _run_sagging(cell, 0.01)
    first = cell.controller.load_log[0][1]
    assert np.allclose(first, np.asarray(READY) + SAG)
