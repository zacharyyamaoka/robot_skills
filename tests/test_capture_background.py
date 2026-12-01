"""CaptureBackground, the first stateful skill: start / tick / halt with BT.CPP StatefulActionNode semantics.

The first tests pin the node semantics against a scripted request client; the rest drive the real world-model builder
(bam_ws bam_belt_background, a dev dependency) on a synthetic moving belt, the way a deployment would: the camera loop feeds
the builder every frame and the tree ticks the skill at its own, slower rate.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from robot_skills.skills.calibrate.belt_background import CaptureBackground
from robot_skills.skills.stateful import FAILURE, IDLE, RUNNING, SUCCESS, StatefulSkill


class Scripted:
    """A request client whose status walks through ``states``; records the verbs it was sent."""

    def __init__(self, *states):
        self.states, self.sent = list(states), []

    def _reply(self):
        return SimpleNamespace(state=self.states[0], why=f"step {len(self.sent)}")

    def start(self):
        self.sent.append("start")
        return self._reply()

    def status(self):
        self.sent.append("status")
        if len(self.states) > 1:
            self.states.pop(0)
        return self._reply()

    def cancel(self):
        self.sent.append("cancel")
        self.states = ["cancelled"]
        return self._reply()


def test_start_then_poll_until_done():
    client = Scripted("building", "building", "done")
    skill = CaptureBackground(client)
    assert isinstance(skill, StatefulSkill) and skill.status == IDLE
    assert [skill.tick() for _ in range(3)] == [RUNNING, RUNNING, SUCCESS]
    assert client.sent == ["start", "status", "status"]
    assert "done" in skill.why


def test_refused_is_failure_with_the_builders_why():
    skill = CaptureBackground(Scripted("building", "refused"))
    assert [skill.tick(), skill.tick()] == [RUNNING, FAILURE]
    assert skill.why.startswith("refused")


def test_halt_cancels_only_a_running_node_and_a_finished_node_starts_afresh():
    client = Scripted("building")
    skill = CaptureBackground(client)
    skill.tick()
    skill.halt()
    assert client.sent == ["start", "cancel"] and skill.status == IDLE
    done = Scripted("done")
    finished = CaptureBackground(done)
    assert finished.tick() == SUCCESS
    finished.halt()  # BT.CPP: onHalted is for RUNNING nodes only
    assert done.sent == ["start"]
    assert finished.tick() == SUCCESS and done.sent == ["start", "start"]


def test_settings_stay_frozen_and_status_is_not_a_field():
    skill = CaptureBackground(Scripted("building"))
    skill.tick()
    with pytest.raises(AttributeError):
        skill.requests = None
    assert "_node_status" not in repr(skill)


# ---- against the real world-model builder ------------------------------------------------------------------------------------
belt_background = pytest.importorskip("bam_belt_background")
np = pytest.importorskip("numpy")

H, W, FPS, TREE_HZ = 120, 200, 15.0, 5.0


def frames(seconds, *, parked=False, seed=0):
    """A tilted belt at ~0.61 m with items 15-30 mm tall riding along u at 40 px/s (or parked), D435-like noise and holes."""
    rng = np.random.default_rng(seed)
    vs, us = np.mgrid[0:H, 0:W]
    belt = 0.61 + 0.012 * us / W
    items = [(rng.uniform(0, W), rng.uniform(15, H - 15), rng.uniform(10, 18), rng.uniform(0.015, 0.03)) for _ in range(12)]
    for index in range(int(seconds * FPS)):
        depth = belt.copy()
        for u0, v0, radius, tall in items:
            u = (u0 + (0.0 if parked else 40.0 * index / FPS)) % W
            depth[((us - u) ** 2 + (vs - v0) ** 2) <= radius ** 2] -= tall
        depth = depth + rng.normal(0, 0.0012, depth.shape)
        depth[rng.random(depth.shape) < 0.02] = 0.0
        yield depth, index / FPS


def drive(skill, builder, stream, *, halt_at_s=None):
    """The deployment's two loops in one: the camera feeds the builder every frame, the tree ticks the skill at TREE_HZ."""
    every = int(FPS / TREE_HZ)
    answer = None
    for index, (depth, now) in enumerate(stream):
        builder.feed(depth, None, now)
        if halt_at_s is not None and now >= halt_at_s:
            skill.halt()
            return IDLE
        if index % every == 0:
            answer = skill.tick()
            if answer != RUNNING:
                return answer
    return answer


def make(tmp_path, **config):
    store = belt_background.BackgroundStore(tmp_path)
    builder = belt_background.BackgroundBuilder(belt_background.BuilderConfig(**config), store)
    clock = {"now": 0.0}
    requests = belt_background.InProcessBackgroundRequests(builder, clock=lambda: clock["now"])
    return CaptureBackground(requests), builder, store


def test_ticks_to_success_on_a_moving_belt(tmp_path):
    skill, builder, store = make(tmp_path)
    assert drive(skill, builder, frames(20.0)) == SUCCESS
    assert store.versions() == [1] and store.latest().coverage >= 0.95


def test_fails_when_the_builder_refuses_a_parked_item(tmp_path):
    skill, builder, store = make(tmp_path, timeout_s=4.0)
    assert drive(skill, builder, frames(6.0, parked=True)) == FAILURE
    assert "parked" in skill.why and store.latest() is None


def test_halt_cancels_the_builder_and_saves_nothing(tmp_path):
    skill, builder, store = make(tmp_path)
    assert drive(skill, builder, frames(20.0), halt_at_s=1.0) == IDLE
    assert builder.status().state == "cancelled" and store.versions() == []
