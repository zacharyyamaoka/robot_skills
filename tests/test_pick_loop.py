"""Pick loop v1 (contract C3 `loop.PickLoop`) against in-test fakes of C1, C2, a planner and a detector.

The fakes are small on purpose:
- `FakeController` implements the C1 branching-JTC semantics on piecewise-linear trajectories
  (load, splice with a continuity check, branches evaluated at their decision time, triggers fired
  from the segment clock, nested branches, done), and takes the C6 robot_msgs
  `ConditionalJointTrajectory` message (the loop's default) as the real controller does;
- the "arm" is Cartesian (joint q *is* the TCP xyz), so straight joint lines are straight tool paths
  and "out of the camera's view" is a box test;
- the world decides grasp outcomes per object (`misses` = how many tries come back empty) and the
  only thing the loop sees is the jaw-width signal and controller events.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pytest
from robot_msgs.geometry import Pose
from robot_msgs.manipulation import GraspPose
from robot_msgs.sensor import JointState
from robot_msgs.trajectory import ConditionalJointTrajectory, JointTrajectory, SignalCondition

from purity import names_in
from robot_skills.pick_loop import GraspCandidate, PickLoop, PickLoopConfig, PickPlan, ReadyPlan

JOINTS = ("x", "y", "z")
READY = (0.0, -0.5, 0.4)
BIN = (0.6, -0.5, 0.3)
SPEED_M_S = 1.0
HOVER_M = 0.1
CLOSE_DWELL_S = 0.2
RELEASE_DWELL_S = 0.2
HELD_WIDTH_M = 0.03
OPEN_WIDTH_M = 0.08
DT = 0.01


def in_view(xyz) -> bool:
    """The camera's pick region: the arm blocks the image when the TCP is in this box."""
    return -0.35 <= xyz[0] <= 0.35 and xyz[1] >= -0.15


# ------------------------------------------------------------------ fake C1 controller


@dataclass(frozen=True)
class FakeTrigger:
    at_s: float
    name: str
    payload: Any = field(default_factory=dict)


@dataclass(frozen=True)
class FakeBranch:
    name: str
    at_s: float
    guard: Any
    trajectory: JointTrajectory
    triggers: tuple = ()
    branches: tuple = ()


@dataclass(frozen=True)
class FakeEvent:
    kind: str
    name: str
    time_s: float
    clock_s: float
    segment: str
    payload: Any = field(default_factory=dict)


class SpliceError(ValueError):
    pass


def _unpack(trajectory, triggers, branches):
    """A C6 message becomes the fake's own triggers and branches (its condition is the guard), as the real
    branching JTC unpacks it; a plain trajectory with factory-made objects passes through."""
    if not isinstance(trajectory, ConditionalJointTrajectory):
        return trajectory, tuple(triggers), tuple(branches)

    def branch(message_branch):
        then = message_branch.then
        _, inner_triggers, inner_branches = _unpack(then, (), ())
        return FakeBranch(
            message_branch.name,
            message_branch.at_s,
            lambda state, signals, condition=message_branch.condition: condition.holds(signals),
            then.trajectory,
            inner_triggers,
            inner_branches,
        )

    return (
        trajectory.trajectory,
        (*(FakeTrigger(t.at_s, t.name, dict(t.payload)) for t in trajectory.triggers), *triggers),
        (*(branch(b) for b in trajectory.branches), *branches),
    )


class _Seg:
    def __init__(self, name, trajectory, triggers, branches):
        self.name = name
        self.trajectory = trajectory
        self.triggers = sorted(triggers, key=lambda t: t.at_s)
        self.branches = sorted(branches, key=lambda b: b.at_s)
        self.duration = float(trajectory.t[-1] - trajectory.t[0])

    def position(self, clock_s):
        t = self.trajectory.t
        return np.array([np.interp(t[0] + clock_s, t, self.trajectory.positions[:, j]) for j in range(len(JOINTS))])


class FakeController:
    def __init__(self, start_xyz):
        self.status = "idle"
        self.time_s = 0.0
        self.clock_s = 0.0
        self.active = ""
        self.segment: _Seg | None = None
        self._hold = np.array(start_xyz, dtype=float)
        self._pending = None
        self._events: list[FakeEvent] = []
        self.splice_log: list[tuple[str, float, tuple]] = []  # (segment, at_s, start xyz)
        self.load_log: list[tuple[str, tuple]] = []
        self.inputs: list = []  # what load / splice were handed, as handed

    def _event(self, kind, name, payload=None):
        self._events.append(FakeEvent(kind, name, self.time_s, self.clock_s, self.active, payload or {}))

    def _enter(self, seg, clock_s):
        self.segment, self.active, self.clock_s, self.status = seg, seg.name, clock_s, "running"

    def load(self, trajectory, *, name="primary", triggers=(), branches=()):
        self.inputs.append(trajectory)
        trajectory, triggers, branches = _unpack(trajectory, triggers, branches)
        self._pending = None
        self._enter(_Seg(name, trajectory, triggers, branches), 0.0)
        self.load_log.append((name, tuple(round(float(v), 6) for v in trajectory.positions[0])))
        self._event("load", name)

    def splice(self, trajectory, *, at_s, name, triggers=(), branches=()):
        self.inputs.append(trajectory)
        trajectory, triggers, branches = _unpack(trajectory, triggers, branches)
        if at_s < self.clock_s:
            raise SpliceError(f"splice at {at_s} is in the past (clock {self.clock_s})")
        gap = np.max(np.abs(self.predicted_state(at_s).position - trajectory.positions[0]))
        if gap > 2e-3:
            raise SpliceError(f"splice jumps {gap:.4f} rad")
        self._pending = (at_s, _Seg(name, trajectory, triggers, branches))
        self.splice_log.append((name, at_s, tuple(round(float(v), 6) for v in trajectory.positions[0])))

    def predicted_state(self, at_s):
        position = self._hold if self.segment is None else self.segment.position(min(max(at_s, 0.0), self.segment.duration))
        return JointState(name=JOINTS, position=position, velocity=np.zeros(len(JOINTS)))

    def predicted_accel(self, at_s):
        return np.zeros(len(JOINTS))

    def arm_branch(self, branch):
        self.segment.branches = sorted([*self.segment.branches, branch], key=lambda b: b.at_s)

    def disarm(self, name):
        before = len(self.segment.branches)
        self.segment.branches = [b for b in self.segment.branches if b.name != name]
        return len(self.segment.branches) != before

    def tick(self, state, dt, signals=None):
        signals = signals or {}
        if self.status != "running":
            return None, {}
        self.time_s += dt
        self.clock_s += dt
        if self._pending is not None and self._pending[0] <= self.clock_s:
            at_s, seg = self._pending
            self._pending = None
            dropped = [t.name for t in self.segment.triggers if t.at_s > at_s]
            self._enter(seg, self.clock_s - at_s)
            self._event("splice", seg.name, {"dropped": dropped})
        crossed = [b for b in self.segment.branches if b.at_s <= self.clock_s]
        if crossed:
            self.segment.branches = [b for b in self.segment.branches if b.at_s > self.clock_s]
            taken = False
            for branch in crossed:
                if not taken and branch.guard(state, signals):
                    taken = True
                    self._enter(_Seg(branch.name, branch.trajectory, branch.triggers, branch.branches), self.clock_s - branch.at_s)
                    self._event("branch_taken", branch.name)
                else:
                    self._event("branch_declined", branch.name)
        fired = [t for t in self.segment.triggers if t.at_s <= self.clock_s]
        self.segment.triggers = [t for t in self.segment.triggers if t.at_s > self.clock_s]
        for trigger in fired:
            self._event("trigger", trigger.name, trigger.payload)
        if self.clock_s >= self.segment.duration:
            self.clock_s = self.segment.duration
            self.status = "done"
            self._event("done", self.active)
        return None, {}

    def drain_events(self):
        events, self._events = self._events, []
        return events


# ------------------------------------------------------------------ fake planner


def _polyline(waypoints):
    """[(xyz, stage, dwell_s)] -> (JointTrajectory, stages). Constant speed lines, dwells hold."""
    times, points, stages = [0.0], [np.array(waypoints[0][0], dtype=float)], []
    for xyz, stage, dwell in waypoints[1:]:
        target = np.array(xyz, dtype=float)
        start = times[-1]
        duration = dwell if dwell else max(np.linalg.norm(target - points[-1]) / SPEED_M_S, 0.05)
        times.append(start + duration)
        points.append(target)
        stages.append((stage, start, start + duration))
    trajectory = JointTrajectory(t=np.array(times), joint_names=JOINTS, positions=np.array(points))
    return trajectory, tuple(stages)


def _first_clear(trajectory, after_s):
    probe = after_s
    while probe <= trajectory.t[-1] + 1e-9:
        xyz = [np.interp(probe, trajectory.t, trajectory.positions[:, j]) for j in range(3)]
        if not in_view(xyz):
            return probe
        probe += 0.005
    return None


class FakePlanner:
    def __init__(self, refuse=()):
        self.refuse = set(refuse)
        self.plans: dict[int, PickPlan | ReadyPlan] = {}
        self.pick_starts: list[tuple[str, tuple]] = []

    def plan_pick(self, start, start_accel, grasp, place):
        if grasp.object_id in self.refuse:
            return None
        x, y, z = grasp.xyz
        above = (x, y, z + HOVER_M)
        trajectory, stages = _polyline([
            (tuple(start.position), "", 0.0),
            (above, "approach", 0.0),
            ((x, y, z), "descend", 0.0),
            ((x, y, z), "close", CLOSE_DWELL_S),
            (above, "lift", 0.0),
            (BIN, "carry", 0.0),
            (BIN, "release", RELEASE_DWELL_S),
            (READY, "return", 0.0),
        ])
        times = {name: (t0, t1) for name, t0, t1 in stages}
        plan = PickPlan(
            trajectory=trajectory, grasp=grasp, stages=stages,
            bottom_s=times["close"][1], top_s=times["lift"][1], release_s=times["release"][0],
            clear_view_s=_first_clear(trajectory, times["lift"][1]), place=place,
        )
        self.plans[id(trajectory)] = plan
        self.pick_starts.append((grasp.object_id, tuple(round(float(v), 6) for v in start.position)))
        return plan

    def plan_ready(self, start, start_accel):
        trajectory, _ = _polyline([(tuple(start.position), "", 0.0), (READY, "return", 0.0)])
        plan = ReadyPlan(trajectory=trajectory, clear_view_s=_first_clear(trajectory, 0.0))
        self.plans[id(trajectory)] = plan
        return plan

    def tcp_xyz(self, q):
        return tuple(float(v) for v in q[:3])

    def reachable(self, grasp):
        return True


# ------------------------------------------------------------------ fake world, camera, detector


@dataclass
class Item:
    xyz: tuple
    class_id: str = "bottle"
    score: float = 0.5
    misses: int = 0  # how many grasps on it come back empty before one holds
    gone: bool = False


@dataclass(frozen=True)
class FakeTaggedFrame:
    tag: str
    frame: Any
    frame_stamp_s: float
    stale: bool = False


class FakeCamera:
    """On-demand style: the trigger captures the scene and the arm position at once."""

    def __init__(self, cell):
        self.cell = cell
        self.shots: list[dict] = []
        self._ready: list[FakeTaggedFrame] = []

    def trigger(self, stamp_s, tag):
        visible = {oid: item for oid, item in self.cell.items.items() if not item.gone}
        scene = {oid: (item.xyz, item.class_id, item.score) for oid, item in visible.items()}
        self.shots.append({"t": stamp_s, "tag": tag, "tcp": self.cell.tcp(), "stage": self.cell.arm_stage})
        self._ready.append(FakeTaggedFrame(tag, scene, stamp_s))
        return None

    def poll(self):
        ready, self._ready = self._ready, []
        return ready


class FakeDetector:
    def __init__(self, latency_s):
        self.latency_s = latency_s
        self.jobs: list[tuple[float, FakeTaggedFrame]] = []
        self.busy_intervals: list[tuple[float, float]] = []

    @property
    def busy(self):
        return bool(self.jobs)

    def submit(self, tagged, now_s):
        self.jobs.append((now_s + self.latency_s, tagged))
        self.busy_intervals.append((now_s, now_s + self.latency_s))

    def poll(self, now_s):
        done = [job for job in self.jobs if job[0] <= now_s + 1e-9]
        self.jobs = [job for job in self.jobs if job[0] > now_s + 1e-9]
        results = []
        for _, tagged in done:
            candidates = [
                GraspCandidate(
                    grasp=GraspPose(pose=Pose.from_xyz_rpy(*xyz, 0.0, 0.0, 0.0), width=0.02, object_id=oid),
                    object_id=oid, class_id=class_id, score=score, xyz=xyz, seen_s=tagged.frame_stamp_s,
                )
                for oid, (xyz, class_id, score) in sorted(tagged.frame.items())
            ]
            results.append((tagged.frame_stamp_s, candidates))
        return results


class Cell:
    def __init__(
        self, items, *, latency_s=0.3, refuse=(), pipelined=True, branches=True, max_attempts=2, factories=False
    ):
        self.items = items
        self.controller = FakeController(READY)
        self.planner = FakePlanner(refuse)
        self.camera = FakeCamera(self)
        self.detector = FakeDetector(latency_s)
        self.events = []
        self.arm_stage = "idle"
        self.outcome_by_segment: dict[int, bool] = {}
        self.empty_carry_ticks = 0
        self.tcp_log: list[tuple[float, tuple]] = []
        config = PickLoopConfig(
            place_for_class={"": "bin_a"}, pipelined=pipelined, branches=branches, max_attempts=max_attempts
        )
        # factories=True is the C3 path a harness that still passes make_trigger/make_branch keeps using.
        made = dict(make_trigger=FakeTrigger, make_branch=FakeBranch) if factories else {}
        self.loop = PickLoop(
            self.controller, self.planner, self.detector, self.camera, config, sink=self._sink, **made
        )

    def _sink(self, event):
        self.events.append(event)
        if event.lane == "arm":
            self.arm_stage = event.state

    def tcp(self):
        return tuple(float(v) for v in self.controller.predicted_state(self.controller.clock_s).position)

    def _stage_and_plan(self):
        seg = self.controller.segment
        plan = None if seg is None else self.planner.plans.get(id(seg.trajectory))
        if not isinstance(plan, PickPlan) or self.controller.status != "running":
            return None, None, seg
        clock = self.controller.clock_s
        stage = next((name for name, t0, t1 in reversed(plan.stages) if clock + 1e-9 >= t0), plan.stages[0][0])
        return stage, plan, seg

    def signals(self):
        stage, plan, seg = self._stage_and_plan()
        if stage not in ("close", "lift", "carry", "release"):
            return {"gripper_width_m": OPEN_WIDTH_M}
        item = self.items[plan.grasp.object_id]
        if id(seg) not in self.outcome_by_segment:  # the world decides once per attempt, at the close
            held = item.misses == 0 and not item.gone
            item.misses = max(item.misses - 1, 0)
            self.outcome_by_segment[id(seg)] = held
        held = self.outcome_by_segment[id(seg)]
        if held and stage != "close":
            item.gone = True  # lifted out of the scene
        if stage == "carry" and not held:
            self.empty_carry_ticks += 1
        return {"gripper_width_m": HELD_WIDTH_M if held else 0.0}

    def run(self, seconds):
        now = 0.0
        state = self.controller.predicted_state(0.0)
        self.loop.start(now, state)
        while now < seconds:
            signals = self.signals()
            self.controller.tick(state, DT, signals)
            now = round(now + DT, 9)
            state = self.controller.predicted_state(self.controller.clock_s)
            self.tcp_log.append((now, tuple(state.position)))
            self.loop.tick(now, state, signals)
        return self

    # views over the run
    def lane(self, lane):
        return [(e.t_s, e.state) for e in self.events if e.lane == lane]

    def controller_events(self):
        return [e for e in self.events if e.lane == "loop"]


def items(**specs):
    return {oid: Item(**spec) for oid, spec in specs.items()}


# ------------------------------------------------------------------ tests


def test_first_image_after_clear_view_is_taken_while_carrying():
    cell = Cell(items(a=dict(xyz=(0.0, 0.2, 0.0), score=0.9), b=dict(xyz=(-0.1, 0.25, 0.0), score=0.5))).run(6.0)
    first_pick = next(row for row in cell.loop.picks if row["outcome"] == "success")
    shots_during_pick = [s for s in cell.camera.shots if first_pick["t_start"] < s["t"] < first_pick["t_end"]]
    assert shots_during_pick, "no snapshot during the first pick"
    shot = shots_during_pick[0]
    assert shot["stage"] == "carry"
    assert not in_view(shot["tcp"]), "the arm was still in the image"
    # ...and it is the FIRST instant out of view: one control period earlier the arm was still in it.
    earlier = [xyz for t, xyz in cell.tcp_log if t <= shot["t"] - 2 * DT][-1]
    assert in_view(earlier)


def test_detection_overlaps_the_carry():
    cell = Cell(items(a=dict(xyz=(0.0, 0.2, 0.0), score=0.9), b=dict(xyz=(-0.1, 0.25, 0.0)))).run(6.0)
    carries = _intervals(cell.lane("arm"), "carry")
    overlap = sum(
        max(0.0, min(c1, d1) - max(c0, d0)) for c0, c1 in carries for d0, d1 in cell.detector.busy_intervals
    )
    assert overlap > 0.1
    assert cell.loop.stats["detector_busy_during_motion_s"] > 0.1


def test_next_pick_is_spliced_at_the_end_of_release_without_visiting_ready():
    cell = Cell(items(a=dict(xyz=(0.0, 0.2, 0.0), score=0.9), b=dict(xyz=(-0.1, 0.25, 0.0))), latency_s=0.2).run(6.0)
    successes = [row for row in cell.loop.picks if row["outcome"] == "success"]
    assert [row["object_id"] for row in successes] == ["a", "b"]
    arm = [state for _, state in cell.lane("arm")]
    first_release = arm.index("release")
    assert arm[first_release + 1] == "approach", arm  # no return, no idle between the picks
    # The second pick is spliced where the first release ends: at the bin, never at ready.
    assert len(cell.controller.splice_log) == 1
    assert cell.controller.splice_log[0][2] == pytest.approx(BIN, abs=1e-6)
    assert successes[1]["bottleneck"] == "arm"
    assert successes[0]["bottleneck"] == "perception"  # the first pick waits for the first image


def test_slow_detection_splices_into_the_return_from_the_predicted_state():
    # Results land ~0.1 s after the release ends: the arm is on its way back to ready.
    cell = Cell(items(a=dict(xyz=(0.0, 0.2, 0.0), score=0.9), b=dict(xyz=(-0.1, 0.25, 0.0))), latency_s=0.9).run(8.0)
    successes = [row for row in cell.loop.picks if row["outcome"] == "success"]
    assert [row["object_id"] for row in successes] == ["a", "b"]
    assert successes[1]["bottleneck"] == "perception"
    [(name, at_s, start)] = cell.controller.splice_log
    assert start != pytest.approx(BIN, abs=1e-3) and start != pytest.approx(READY, abs=1e-3)  # mid-return
    # Spliced splice_lead_s ahead of the clock at the tick the results arrived, from the predicted state there.
    result_t = [e.t_s for e in cell.events if e.lane == "detector" and e.state == "result"][1]
    splice_t = next(e.t_s for e in cell.events if e.lane == "loop" and e.state == "spliced")
    assert splice_t - result_t == pytest.approx(cell.loop.config.splice_lead_s, abs=DT + 1e-6)
    arm = [state for _, state in cell.lane("arm")]
    assert "idle" not in arm[arm.index("release"):arm.index("approach", arm.index("release"))]


@pytest.mark.parametrize("factories", [False, True], ids=["message", "factories"])
def test_empty_at_bottom_takes_the_regrasp_branch_and_never_carries_an_empty_hand(factories):
    cell = Cell(
        items(a=dict(xyz=(0.0, 0.2, 0.0), score=0.9, misses=1), b=dict(xyz=(-0.2, 0.25, 0.0), score=0.5)),
        factories=factories,
    ).run(6.0)
    rows = cell.loop.picks
    assert rows[0] | {} and (rows[0]["object_id"], rows[0]["outcome"], rows[0]["attempt"], rows[0]["stage_failed"]) == (
        "a", "fail", 1, "close"
    )
    assert (rows[1]["object_id"], rows[1]["outcome"], rows[1]["attempt"]) == ("b", "success", 2)
    assert [s for _, s in cell.lane("loop") if s == "regrasp"] == ["regrasp"]
    assert cell.empty_carry_ticks == 0
    stats = cell.loop.stats
    assert stats["empty_carries"] == 0 and stats["regrasps"] == 1
    assert stats["regrasp_time_s"] is not None and 0.0 < stats["regrasp_time_s"] < 1.0
    # The regrasp was planned from the bottom state of the failed attempt (pre-armed, not replanned at failure).
    assert ("b", (0.0, 0.2, 0.0)) in cell.planner.pick_starts


def test_empty_at_top_takes_the_top_regrasp_branch():
    class SlipAtLift(Cell):
        def signals(self):
            stage, plan, seg = self._stage_and_plan()
            if plan is not None and plan.grasp.object_id == "a" and stage in ("close", "lift", "carry", "release"):
                clock = self.controller.clock_s
                # Held through the close (bottom passes), lost before the top.
                return {"gripper_width_m": HELD_WIDTH_M if clock < plan.bottom_s + 0.03 else 0.0}
            return super().signals()

    cell = SlipAtLift(items(a=dict(xyz=(0.0, 0.2, 0.0), score=0.9), b=dict(xyz=(-0.2, 0.25, 0.0)))).run(6.0)
    taken = [e.fields.get("branch") for e in cell.events if e.lane == "loop" and e.state == "regrasp"]
    assert taken == ["regrasp@top"]
    assert cell.loop.picks[0]["stage_failed"] == "lift"
    assert cell.loop.stats["empty_carries"] == 0


def test_two_failures_go_to_ready_then_take_a_new_snapshot():
    cell = Cell(items(a=dict(xyz=(0.0, 0.2, 0.0), score=0.9, misses=1), b=dict(xyz=(-0.2, 0.25, 0.0), misses=1))).run(10.0)
    loop_states = [s for _, s in cell.lane("loop")]
    assert "regrasp" in loop_states and "to_ready" in loop_states
    to_ready_t = next(e.t_s for e in cell.events if e.lane == "loop" and e.state == "to_ready")
    later_shots = [s for s in cell.camera.shots if s["t"] > to_ready_t]
    assert later_shots, "no fresh image after the ready branch"
    assert not in_view(later_shots[0]["tcp"])
    rows = cell.loop.picks
    assert [(r["object_id"], r["outcome"], r["attempt"]) for r in rows[:2]] == [("a", "fail", 1), ("b", "fail", 2)]
    assert {r["object_id"] for r in rows if r["outcome"] == "success"} == {"a", "b"}  # the fresh cycle clears both
    assert cell.loop.stats["empty_carries"] == 0 and cell.empty_carry_ticks == 0


def test_a_refused_plan_moves_on_to_the_next_candidate():
    cell = Cell(items(a=dict(xyz=(0.0, 0.2, 0.0), score=0.9), b=dict(xyz=(-0.2, 0.25, 0.0))), refuse={"a"}).run(4.0)
    assert cell.loop.picks[0]["object_id"] == "b"
    assert any(e.lane == "planner" and e.state == "refused" for e in cell.events)


def test_baseline_waits_at_ready_and_carries_an_empty_hand():
    world = dict(a=dict(xyz=(0.0, 0.2, 0.0), score=0.9, misses=1), b=dict(xyz=(-0.2, 0.25, 0.0)))
    baseline = Cell(items(**world), pipelined=False, branches=False).run(10.0)
    v1 = Cell(items(**world)).run(10.0)

    assert baseline.loop.stats["empty_carries"] == 1 and baseline.empty_carry_ticks > 0
    assert baseline.loop.picks[0]["stage_failed"] == "carry"
    assert v1.loop.stats["empty_carries"] == 0
    # Every baseline snapshot is taken with the arm stopped at ready.
    for shot in baseline.camera.shots:
        assert shot["stage"] == "idle" and shot["tcp"] == pytest.approx(READY)
    # Every baseline pick starts from ready; no splices.
    assert all(start == pytest.approx(READY) for _, start in baseline.planner.pick_starts)
    assert baseline.controller.splice_log == []
    # ...so the pipelined loop clears the same world sooner, with less idle arm time per pick.
    def done_at(cell):
        return max(r["t_end"] for r in cell.loop.picks if r["outcome"] == "success")
    assert len([r for r in v1.loop.picks if r["outcome"] == "success"]) == 2
    assert done_at(v1) < done_at(baseline)
    def idle_until_done(cell):
        end = done_at(cell)
        return sum(max(0.0, min(t1, end) - t0) for t0, t1 in _intervals(cell.lane("arm") + [(1e9, "")], "idle"))
    assert idle_until_done(v1) < idle_until_done(baseline)


def test_lanes_and_stats_are_reported():
    cell = Cell(items(a=dict(xyz=(0.0, 0.2, 0.0), score=0.9), b=dict(xyz=(-0.1, 0.25, 0.0)))).run(6.0)
    lanes = {e.lane for e in cell.events}
    assert {"arm", "gripper", "camera", "detector", "planner", "loop", "pick"} <= lanes
    assert {"approach", "descend", "close", "lift", "carry", "release", "return", "idle"} <= {s for _, s in cell.lane("arm")}
    stats = cell.loop.stats
    for key in ("attempts", "successes", "failures", "empty_carries", "regrasps", "regrasp_time_s",
                "arm_idle_s", "detector_busy_during_motion_s", "bottleneck"):
        assert key in stats
    assert stats["successes"] == 2 and stats["attempts"] == 2
    assert stats["bottleneck"] == ["perception", "arm"]
    for row in cell.loop.picks:
        assert {"object_id", "class_id", "outcome", "attempt", "t_start", "t_end", "stage_failed"} <= set(row)
        assert row["t_start"] < row["t_end"]


def test_loop_module_imports_robot_msgs_only():
    import inspect

    import robot_skills.pick_loop.grasp_rank as grasp_rank
    import robot_skills.pick_loop.loop as loop

    import robot_skills.pick_loop.grasp_select as grasp_select

    for module in (loop, grasp_rank, grasp_select):
        source = inspect.getsource(module)
        assert names_in(source) == ([], [])
        assert "robot_controllers" not in source.replace("never imports robot_controllers", "")
        assert "robot_models" not in source


def _intervals(lane_states, state):
    out = []
    for (t0, s0), (t1, _) in zip(lane_states, lane_states[1:]):
        if s0 == state:
            out.append((t0, t1))
    return out


# ------------------------------------------------------------------ C6: the plan is a robot_msgs message


def test_by_default_the_controller_gets_conditional_joint_trajectory_messages():
    cell = Cell(
        items(a=dict(xyz=(0.0, 0.2, 0.0), score=0.9, misses=1), b=dict(xyz=(-0.2, 0.25, 0.0), score=0.5))
    ).run(6.0)
    messages = cell.controller.inputs
    assert messages and all(isinstance(message, ConditionalJointTrajectory) for message in messages)
    pick = next(message for message in messages if message.branches)
    config = cell.loop.config
    empty_hand = SignalCondition(config.empty_signal, "<", config.empty_below)
    assert [branch.name for branch in pick.branches] == ["regrasp@bottom", "regrasp@top"]
    assert all(branch.condition == empty_hand for branch in pick.branches)
    # the regrasp carries its own second-failure decision points: ready@bottom / ready@top
    assert pick.branch_names() == (
        "regrasp@bottom", "ready@bottom", "ready@top", "regrasp@top", "ready@bottom", "ready@top"
    )
    assert {trigger.name for trigger in pick.triggers} == {"clear_view", "release"}
    pick.validate()  # every branch starts at its owner's state at its decision point
    # data, not callables: the plan crosses a process boundary and comes back equal
    assert ConditionalJointTrajectory.from_dict(pick.to_dict()) == pick
    # and any outcome flattens to a plain trajectory the basic JTC can run
    assert isinstance(pick.flatten(["regrasp@bottom"]), JointTrajectory)
    assert pick.nominal() is pick.trajectory


def test_the_factory_path_hands_over_plain_trajectories_and_factory_objects():
    cell = Cell(items(a=dict(xyz=(0.0, 0.2, 0.0), score=0.9, misses=1), b=dict(xyz=(-0.2, 0.25, 0.0))), factories=True)
    cell.run(6.0)
    assert cell.controller.inputs and all(type(item) is JointTrajectory for item in cell.controller.inputs)
    assert [row["outcome"] for row in cell.loop.picks][:2] == ["fail", "success"]


def test_one_factory_without_the_other_is_refused():
    cell = Cell(items())
    with pytest.raises(TypeError, match="make_trigger and make_branch"):
        PickLoop(
            cell.controller, cell.planner, cell.detector, cell.camera, cell.loop.config, make_branch=FakeBranch
        )
