"""PickLoopSkill: the pick loop as one stateful action, its fast ticks driven by a ControlLoop (here test_pick_loop's fake
cell, one control period per step) and the tree's ticks polling it."""

from __future__ import annotations

from dataclasses import replace

import pytest

from robot_skills.pick_loop import PickLoopSkill
from robot_skills.skills.stateful import FAILURE, IDLE, RUNNING, SUCCESS
from test_pick_loop import DT, READY, Cell, items
from test_pick_loop_cancel import _arm_messages


class FakeControlLoop:
    """One control period per step(): queued actions, controller.tick, then every attached fast tick."""

    def __init__(self, cell):
        self.cell, self.now = cell, 0.0
        self.state = cell.controller.predicted_state(0.0)
        self.ticks, self.soon = [], []
        _arm_messages(cell.controller)

    def attach(self, on_tick):
        self.ticks.append(on_tick)

    def call_soon(self, action):
        self.soon.append(action)

    def step(self, periods=1):
        for _ in range(periods):
            for action in self.soon:
                action(self.now)
            self.soon = []
            signals = self.cell.signals()
            self.cell.controller.tick(self.state, DT, signals)
            self.now = round(self.now + DT, 9)
            self.state = self.cell.controller.predicted_state(self.cell.controller.clock_s)
            self.ticks = [tick for tick in self.ticks if tick(self.now, self.state, signals)]


def skill_for(cell, **config):
    control = FakeControlLoop(cell)
    loop = cell.loop  # the Cell's own loop is only used for its parts and config
    skill = PickLoopSkill(cell.controller, loop.planner, loop.detector, loop.camera, replace(loop.config, **config),
                          control, sink=cell._sink)
    return skill, control


def run_tree_ticks(skill, control, *, periods_per_tick=5, max_s=30.0, stop_when=None):
    """A minimal tree: tick the node every `periods_per_tick` control periods; halt it once `stop_when()` holds."""
    status = skill.tick()
    while control.now < max_s:
        control.step(periods_per_tick)
        if stop_when is not None and stop_when():
            skill.halt()
            return "HALTED"
        status = skill.tick()
        if status != RUNNING:
            return status
    return status


def test_natural_end_answers_success():
    cell = Cell(items(a=dict(xyz=(0.0, 0.2, 0.0), score=0.9), b=dict(xyz=(-0.1, 0.25, 0.0))))
    skill, control = skill_for(cell, empty_detections_to_stop=2)
    assert run_tree_ticks(skill, control) == SUCCESS
    assert skill.loop.outcome == "succeeded" and skill.loop.stats["successes"] == 2
    assert "succeeded" in skill.why and control.ticks == [], "the fast tick detached itself"


def test_halt_cancels_and_the_loop_winds_down_on_its_own_clock():
    cell = Cell(items(a=dict(xyz=(0.0, 0.2, 0.0), score=0.9), b=dict(xyz=(-0.1, 0.25, 0.0))))
    skill, control = skill_for(cell)
    assert run_tree_ticks(skill, control, stop_when=lambda: cell.arm_stage == "carry") == "HALTED"
    assert skill.status == IDLE and not skill.loop.finished, "halt returns at once"
    halted_at = control.now
    while control.ticks and control.now < 20.0:
        control.step()
    assert skill.loop.outcome == "cancelled" and control.ticks == []
    assert cell.controller.status == "done" and cell.tcp() == pytest.approx(READY, abs=1e-6)
    assert [row["outcome"] for row in skill.loop.picks] == ["success"], "the held object was placed"
    assert not [e for e in cell.events if e.lane == "pick" and e.state == "attempt" and e.t_s > halted_at]


def test_a_restart_waits_for_the_last_run_to_wind_down():
    cell = Cell(items(a=dict(xyz=(0.0, 0.2, 0.0), score=0.9), b=dict(xyz=(-0.1, 0.25, 0.0))))
    skill, control = skill_for(cell, empty_detections_to_stop=2)
    run_tree_ticks(skill, control, stop_when=lambda: cell.arm_stage == "carry")
    first = skill.loop
    assert skill.tick() == RUNNING  # restarted at once by the tree
    control.step(5)
    assert not first.finished and skill.loop is not first and skill.loop._active is None, "not started yet"
    assert run_tree_ticks(skill, control) == SUCCESS
    assert first.outcome == "cancelled" and skill.loop.outcome == "succeeded"


def test_an_aborted_controller_fails_the_node():
    cell = Cell(items(a=dict(xyz=(0.0, 0.2, 0.0), score=0.9)))
    skill, control = skill_for(cell)
    skill.tick()
    control.step(50)
    cell.controller.status = "aborted"
    control.step()
    assert skill.tick() == FAILURE and skill.loop.outcome == "aborted"


def test_the_tree_started_loop_plans_on_the_injected_executor():
    # Dec 1 2026 (the pilot five-bar's V1): the loop the tree starts must plan off the control thread, as PickLoop(planning_executor=)
    from test_pick_loop_async import LoopClockExecutor

    cell = Cell(items(a=dict(xyz=(0.0, 0.2, 0.0), score=0.9)))
    control = FakeControlLoop(cell)
    loop = cell.loop
    executor = LoopClockExecutor(latency_s=0.05)
    skill = PickLoopSkill(cell.controller, loop.planner, loop.detector, loop.camera, replace(loop.config, empty_detections_to_stop=2),
                          control, sink=cell._sink, planning_executor=executor)
    status = skill.tick()
    while control.now < 30.0 and status == RUNNING:
        executor.now_s = control.now
        control.step(5)
        status = skill.tick()
    assert status == SUCCESS
    assert executor.submitted >= 1 and skill.loop.stats["plan_jobs"] == executor.submitted
