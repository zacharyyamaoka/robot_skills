"""Guarded touch-off: a pure description of the touches (TouchOffSpec) run by one controller (TouchOffController).

    spec = TouchOffSpec(touches=(Touch("t000", (0.205, 0.0, 0.090)),), stop_residual_nm={"revolute_6": 0.5, "revolute_7": 0.5},
                        safety=SafetyTrip(load_nm={"revolute_6": 1.598, "revolute_7": 1.619}, ...), samples=3)
    controller = TouchOffController(rd, spec, joint_names)
    while not controller.done:                       # one call per bus exchange (the twin's write/read, or the JTC's tick)
        command = controller.step(t_s, positions, efforts)    # joint -> position, joint -> feed-forward (N.m)
    controller.calls                                  # every touch's samples, in the shape bam-touch-record/1's writer reads

WHY a description plus a controller (Zach, 2026-12-01, relayed by the Bed Level coordinator): the routine is "a pure
description" - which touches, where, which way, how fast, how many samples - and a guarded-move controller executes it,
so the same spec runs on the twin and on the real arm (there the five-bar owner's JTC / HeldBus exchange calls `step`).

TWO JOBS, TWO DETECTORS (Zach, 2026-12-01: the collision detector "is kind of tuned for just like crashing into things
... push in and out a bit more slowly and maybe repeat the measurement, it's almost like a homing thing ... don't
sacrifice the accuracy of the touch points"):

- SafetyTrip, always armed: the rig's crash-tuned per-drive detector, unchanged in kind - the causal mean of (measured
  torque - the feed-forward sent) over a long window (0.5 s, LOAD_NM) and a short one (34 ms, SHORT_LOAD_NM), each over
  its per-drive level (bam_rack_twin fullarm_jtc; the values are the caller's, cited there). It stops the touch as a
  failure ("safety"); its trigger instant is never used as the contact.
- The measurement, homing style (Klipper's probe samples / samples_tolerance; a CNC double touch): a fast approach to a
  few mm above the seed, a slow descent, a per-drive trip on the residual TARED in free air while descending
  (`stop_residual_nm`), then the contact read from the press ramp - the zero-force intercept of measured travel on the
  estimated normal force (`contact_travel`; sim2real's conveyor_belt.contact_height idea, the Prusa MK4 load cell) -
  then back off `retract_m` and repeat until `samples` agree within `samples_tolerance_m` (else retry, as Klipper's
  samples_tolerance_retries). The touch's contact is the samples' median; their spread is reported.

The tare starts once the drives have broken away (measured travel >= `tare_after_m`): on a PD + FF servo the command
leads the tool by the friction's worth before it moves, and that ramp is not a contact. The command never leads the
measured tool by more than `max_lead_m` (on a PD servo the push is the gain times that lead), and measured travel past
`max_travel_m` is a miss. The normal force is J^T-based: the watched drives' tared residual through the nominal tool
Jacobian.

No hardware import: the robot copy `rd` supplies inverse_kinematics(xyz, seed=...) -> joint mapping,
tool_position(joint mapping) -> xyz and gravity_effort(joint mapping) -> joint mapping (the belt_plane copy's API).
Angles are radians inside (SI).
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

SPEC_SCHEMA = "bam-touch-off-spec/1"


@dataclass(frozen=True)
class Touch:
    """One proposed touch. `start_xyz_m` is the commanded tool point the guarded move starts from (a few mm above the
    surface's seed), `approach_dir` the unit direction it moves along (base frame; (0, 0, -1) = straight down)."""

    name: str
    start_xyz_m: tuple[float, float, float]
    approach_dir: tuple[float, float, float] = (0.0, 0.0, -1.0)
    surface: str = "belt"


@dataclass(frozen=True)
class SafetyTrip:
    """The crash-tuned guard: per drive, the causal mean of (measured - feed-forward sent) over `window_s` above
    `load_nm`, or over `short_s` above `short_nm`. Empty mappings disarm nothing silently: the controller refuses a spec
    whose watched drives have no safety level."""

    load_nm: Mapping[str, float]
    short_nm: Mapping[str, float]
    window_s: float = 0.5
    short_s: float = 0.034


@dataclass(frozen=True)
class TouchOffSpec:
    """The whole routine as data (JSON via to_dict / from_dict). Nothing here moves anything."""

    touches: tuple[Touch, ...]
    stop_residual_nm: Mapping[str, float]          # watched drive -> measurement trip on its tared residual (N.m)
    safety: SafetyTrip
    speed_m_s: float = 0.002                        # the slow final descent
    repeat_speed_m_s: float | None = None           # later samples (None: the same; a CNC's slower second pass)
    samples: int = 1
    samples_tolerance_m: float = 0.0003
    samples_tolerance_retries: int = 1
    retract_m: float = 0.006                        # back off this far above the last contact between samples (it must
                                                    # cover the breakaway lurch and the tare: 3 mm tared on the belt, twin)
    max_travel_m: float = 0.015                     # a miss: measured travel past this from the start
    max_lead_m: float = 0.020                       # the command never leads the measured tool by more (absolute bound)
    push_lead_m: float = 0.008                      # ... nor, once tared, by more than the free-air lead plus this (the
                                                    # push bound: on a PD + FF drive the push is the gain times the extra lead)
    dwell_ticks: int = 2                            # consecutive exchanges over the measurement trip
    filter_ticks: int = 5                           # the measurement trip judges the residual's causal mean over these
    sample_timeout_s: float = 20.0                  # a sample that neither trips nor travels out in this long: "timeout"
    stall_fraction: float | None = 0.3              # the trip also needs the tool stalled: measured speed over the filter
                                                    # window under this fraction of the commanded speed (None: residual only)
    max_step_s: float = 0.05                        # an exchange gap longer than this is a lapse: the command advances by
                                                    # at most this much time, and the tare and the trip skip lapse_hold_s
    lapse_hold_s: float = 0.1
    capture_hold_s: float = 0.0                     # hold still at the contact this long after each trip, for a camera
                                                    # (the hand-eye campaign: 1.5 s settle); a "capture" event marks it
    tare_after_m: float = 0.0005                    # the tare starts once the tool has moved this far (broken away)
    tare_s: float = 0.5                             # free-air residual tare, while descending at speed
    settle_s: float = 0.4                           # hold at the start before descending
    approach_speed_m_s: float = 0.02                # the fast approach between touches (Cartesian, through travel_z_m)
    travel_z_m: float | None = None                 # cross between touches at this height (None: the higher end)
    stop_hold_s: float = 0.2                        # after a trip: hold where measured, still logging
    lift_speed_m_s: float = 0.01                    # retracts and the lift back to the start
    measure: bool = True                            # False: only the safety trip stops a descent (the comparison)
    name: str = "touch-off"

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["schema"] = SPEC_SCHEMA
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TouchOffSpec:
        data = dict(data)
        if data.pop("schema", SPEC_SCHEMA) != SPEC_SCHEMA:
            raise ValueError(f"not a {SPEC_SCHEMA} spec")
        data["touches"] = tuple(Touch(**{**t, "start_xyz_m": tuple(t["start_xyz_m"]),
                                         "approach_dir": tuple(t["approach_dir"])}) for t in data["touches"])
        data["safety"] = SafetyTrip(**data["safety"])
        return cls(**data)


@dataclass(frozen=True)
class TouchCommand:
    """What the controller asks of the drives this exchange: joint -> position (rad) and joint -> feed-forward (N.m)."""

    position: Mapping[str, float]
    feedforward: Mapping[str, float]
    phase: str
    touch: str | None


def _unit(v) -> tuple[float, float, float]:
    n = math.sqrt(sum(float(x) ** 2 for x in v))
    if not n > 0:
        raise ValueError("an approach direction needs a length")
    return tuple(float(x) / n for x in v)


def _dot(a, b) -> float:
    return sum(float(x) * float(y) for x, y in zip(a, b, strict=True))


def _median(values: Sequence[float]) -> float:
    s = sorted(values)
    n = len(s)
    return 0.5 * (s[(n - 1) // 2] + s[n // 2]) if n else math.nan


def normal_force(rd, positions: Mapping[str, float], delta_nm: Mapping[str, float], normal: Sequence[float],
                 step_rad: float = 1e-6) -> float:
    """The force along `normal` (N, + = pushing the tool back along it) that explains the watched drives' torque change
    `delta_nm` through the nominal tool Jacobian: J^T F = -delta, F the least-norm solution in the drives' span."""
    import numpy as np

    joints = list(delta_nm)
    base = np.asarray(rd.tool_position(positions), float)
    J = np.empty((3, len(joints)))
    for col, joint in enumerate(joints):
        moved = dict(positions)
        moved[joint] = float(moved[joint]) + step_rad
        J[:, col] = (np.asarray(rd.tool_position(moved), float) - base) / step_rad
    force = -np.linalg.pinv(J.T) @ np.array([float(delta_nm[j]) for j in joints])
    return float(np.dot(force, np.asarray(normal, float)))


def contact_travel(trace: Mapping[str, Any], low_sigma: float = 2.0, low_n: float = 0.3, tail_s: float = 0.3,
                   with_sigma: bool = False):
    """The measured travel (m, from the touch's start) at first contact: the zero-force intercept of travel on the normal
    force over the loaded samples (from the last sample under baseline + max(low_n, low_sigma x free-air noise) up to the
    trip). with_sigma: also the intercept's standard error (m), from the fit's residuals. Raises RuntimeError when the
    sample has no readable contact."""
    import numpy as np

    if trace.get("stopped_by") != "force":
        raise RuntimeError(f"no contact: the sample stopped by {trace.get('stopped_by')}")
    f = np.asarray(trace["force_n"], float)
    s = np.asarray(trace["s_m"], float)
    tared = np.asarray(trace["tared"], bool)
    # WHY select on a smoothed force but fit the raw one: the loaded samples are found where the press clears the noise
    # (a centred 5-sample mean, after the fact), the line is fitted on the raw readings so the smoothing adds no lag
    k = 5
    smooth = np.convolve(np.pad(f, (k // 2, k // 2), mode="edge"), np.ones(k) / k, mode="valid")
    free = smooth[tared]
    if len(free) < 5:
        # a repeat tared with the last sample's tare: the force is tared already (baseline 0); the free-air noise is
        # read off this descent's first samples, before the trip's last third
        free = smooth[: max(5, int(trace["trip_index"]) // 2)]
        if len(free) < 5:
            raise RuntimeError("the sample has too short a free-air stretch")
        baseline = 0.0
    else:
        baseline = float(np.median(free))
    noise = 1.4826 * float(np.median(np.abs(free - baseline)))
    low = baseline + max(low_n, low_sigma * noise)
    trip = int(trace["trip_index"])
    head = smooth[: trip + 1]
    below = np.flatnonzero(head < low)
    start = int(below[-1]) + 1 if len(below) else 0
    # WHY back to the last free-air sample: a ramp of 2-3 exchanges is all a stiff contact gives at 50 Hz; one sample
    # on the baseline anchors the intercept
    sel = np.arange(max(0, start - 1), trip + 1)
    if len(sel) < 3:
        # WHY a fixed tail when the ramp hides in the noise: on a soft (PD) servo against a stiff surface the press is a
        # slow ramp at constant travel, and a noisy drive (0.17 N.m) can keep it under 2 sigma until the trip; the last
        # tail_s of exchanges before the trip are the press either way (the trip is judged on a 5-exchange mean)
        t = np.asarray(trace["t_s"], float)
        sel = np.flatnonzero((t >= t[trip] - tail_s) & (np.arange(len(t)) <= trip))
        if len(sel) < 3:
            raise RuntimeError("too few loaded samples before the trip (a false trip?)")
    slope, intercept = np.polyfit(f[sel], s[sel], 1)
    value = float(intercept + slope * baseline)
    if not with_sigma:
        return value
    x = f[sel] - baseline
    resid = s[sel] - (intercept + slope * f[sel])
    dof = max(1, len(sel) - 2)
    sxx = float(np.sum((x - x.mean()) ** 2))
    var = float(np.sum(resid ** 2)) / dof * (1.0 / len(sel) + (x.mean() ** 2) / sxx if sxx > 0 else 1.0)
    # WHY a floor of one encoder count at the tool (~2 um): a flat plateau fits to zero residual, never to zero doubt
    return value, max(math.sqrt(var), 2e-6)


class _Window:
    """A causal mean over the last `seconds` of (t, value) per drive."""

    def __init__(self, seconds: float) -> None:
        self.seconds, self.rows = float(seconds), deque()

    def add(self, t: float, value: float) -> float:
        self.rows.append((t, value))
        while self.rows and self.rows[0][0] < t - self.seconds + 1e-9:
            self.rows.popleft()
        return sum(v for _, v in self.rows) / len(self.rows)


@dataclass
class _Leg:
    points: list
    speed: float
    t0: float
    hold_s: float = 0.0


class TouchOffController:
    """Executes a TouchOffSpec, one exchange per `step`. After `done`, `calls` holds one entry per touch in the shape
    solutions/_stock/touch_record.py's writer reads ({start_xyz_m, direction, speed_m_s, stop_force_n, max_travel_m,
    retract_m, out: {stopped_by, traces: [one per sample]}, contact_s_m, spread_m}) and `events` the phase changes.
    `log(path, values, t)` / `event(kind, **fields)` (optional) feed a recorder (data_recorder.runs' run.log / run.event)."""

    def __init__(self, rd, spec: TouchOffSpec, joint_names: Sequence[str],
                 log: Callable[[str, Mapping[str, Any], float], None] | None = None,
                 event: Callable[..., None] | None = None) -> None:
        self.rd, self.spec, self.joint_names = rd, spec, tuple(joint_names)
        self.watch = tuple(spec.stop_residual_nm)
        missing = set(self.watch) - set(self.joint_names)
        if missing:
            raise ValueError(f"watched drives {sorted(missing)} are not joints of this arm")
        unguarded = [j for j in self.watch if j not in spec.safety.load_nm or j not in spec.safety.short_nm]
        if unguarded:
            raise ValueError(f"the safety trip must be armed on every watched drive; none for {unguarded}")
        self.guarded = tuple(sorted(set(spec.safety.load_nm) & set(self.joint_names)))
        self._log, self._event = log, event
        self.calls: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []
        self._queue = list(spec.touches)
        self._phase = "idle"
        self._touch: Touch | None = None
        self._seed: dict[str, float] | None = None
        self._sent_ff: dict[str, float] | None = None
        self._long = {j: _Window(spec.safety.window_s) for j in self.guarded}
        self._short = {j: _Window(spec.safety.short_s) for j in self.guarded}
        self.safety_tripped: dict[str, Any] | None = None
        self._samples: list[dict[str, Any]] | None = None
        self.done = False

    # -- helpers -------------------------------------------------------------------------------------------------------
    def _ik(self, xyz) -> dict[str, float]:
        q = self.rd.inverse_kinematics(tuple(float(v) for v in xyz), seed=self._seed)
        self._seed = dict(q)
        return dict(q)

    def _emit(self, kind: str, t: float, **fields) -> None:
        row = {"t_s": t, "kind": kind, "touch": None if self._touch is None else self._touch.name, **fields}
        self.events.append(row)
        if self._event is not None:
            self._event(kind, **{k: v for k, v in row.items() if k != "kind"})

    def _command(self, q: Mapping[str, float], phase: str) -> TouchCommand:
        ff = self.rd.gravity_effort(q)
        self._sent_ff = {j: float(ff[j]) for j in self.joint_names}
        return TouchCommand(position={j: float(q[j]) for j in self.joint_names}, feedforward=dict(self._sent_ff),
                            phase=phase, touch=None if self._touch is None else self._touch.name)

    def _safety(self, t: float, efforts) -> str | None:
        """The crash guard on (measured - feed-forward sent): a reason when it trips, else None."""
        if self._sent_ff is None:
            return None
        # WHY skip the first reply after the first command: a reply carries the torque the board ran on the PREVIOUS
        # exchange's command (fullarm_jtc SHORT_LAG_IDS), so the first one is not yet an answer to what was sent
        self._replies = getattr(self, "_replies", 0) + 1
        if self._replies < 2:
            return None
        spec = self.spec.safety
        for j in self.guarded:
            gap = float(efforts[j]) - self._sent_ff[j]
            long_mean, short_mean = self._long[j].add(t, gap), self._short[j].add(t, gap)
            if abs(long_mean) > spec.load_nm[j]:
                return f"{j} {spec.window_s:.3f} s mean {long_mean:+.3f} N.m over {spec.load_nm[j]:.3f}"
            if abs(short_mean) > spec.short_nm.get(j, math.inf):
                return f"{j} {spec.short_s:.3f} s mean {short_mean:+.3f} N.m over {spec.short_nm[j]:.3f}"
        return None

    # -- the law -------------------------------------------------------------------------------------------------------
    def step(self, t: float, positions: Mapping[str, float], efforts: Mapping[str, float]) -> TouchCommand | None:
        """One exchange: the measured joints (rad) and torques (N.m) at t (s) in, this exchange's command out (None when
        the spec is finished or the safety trip held the arm: hold where you are)."""
        if self.done:
            return None
        positions = {j: float(positions[j]) for j in self.joint_names}
        here = [float(v) for v in self.rd.tool_position(positions)]
        if self._seed is None:
            self._seed = dict(positions)
        reason = self._safety(t, efforts)
        if reason is not None:
            self.safety_tripped = {"t_s": t, "reason": reason, "phase": self._phase, "positions": positions}
            self._emit("safety_trip", t, reason=reason, phase=self._phase)
            if self._phase in ("descend", "hold", "retract") and self._samples is not None:
                if self._phase in ("descend", "hold"):
                    if self._trip_index is None and self._trace["t_s"]:
                        self._trip_index = len(self._trace["t_s"]) - 1   # the safety trip's instant (the comparison's estimate)
                    self._close_sample(t, positions, here, efforts, "safety")
                self.done = True
                self._finish_touch(t)
            self.done = True
            self._phase = "safety"
            return None
        if self._phase == "idle":
            self._emit("start", t, spec=self.spec.to_dict())
            self._next_touch(t, here)
            if self.done:
                return None
        if self._phase in ("approach", "lift"):
            point, over = self._leg_point(t)
            if not over:
                return self._command(self._ik(point), self._phase)
            if self._phase == "lift":
                self._next_touch(t, here)
                if self.done:
                    return None
                return self._command(self._ik(self._leg_point(t)[0]), self._phase)
            self._begin_touch(t)
        return self._descent(t, here, positions, efforts)

    def _next_touch(self, t: float, here) -> None:
        spec = self.spec
        self._samples = None
        if not self._queue:
            self.done = True
            self._phase = "done"
            self._emit("done", t)
            self._touch = None
            return
        self._touch = touch = self._queue.pop(0)
        start = [float(v) for v in touch.start_xyz_m]
        tz = spec.travel_z_m if spec.travel_z_m is not None else max(here[2], start[2])
        pts = [list(here), [here[0], here[1], tz], [start[0], start[1], tz], start]
        self._leg = _Leg(points=pts, speed=spec.approach_speed_m_s, t0=t, hold_s=spec.settle_s)
        self._phase = "approach"
        self._emit("approach", t, start_xyz_m=start)

    def _leg_point(self, t: float):
        leg = self._leg
        lengths = [math.dist(a, b) for a, b in zip(leg.points, leg.points[1:])]
        dist = (t - leg.t0) * leg.speed
        total = sum(lengths)
        if dist >= total:
            return leg.points[-1], t - leg.t0 - total / leg.speed >= leg.hold_s
        for (a, b), length in zip(zip(leg.points, leg.points[1:]), lengths):
            if dist <= length and length > 0:
                u = dist / length
                return [a[i] + u * (b[i] - a[i]) for i in range(3)], False
            dist -= length
        return leg.points[-1], False

    def _begin_touch(self, t) -> None:
        touch, spec = self._touch, self.spec
        self._dir = _unit(touch.approach_dir)
        self._start = [float(v) for v in touch.start_xyz_m]
        self._samples: list[dict[str, Any]] | None = []
        self._contacts: list[float] = []
        self._retries = 0
        self._s_cmd = 0.0
        self._begin_sample(t, 0.0)

    def _begin_sample(self, t, s_from) -> None:
        spec = self.spec
        self._prev_baseline = getattr(self, "_baseline", None) if self._samples else None
        self._prev_lead_free = getattr(self, "_lead_free", None) if self._samples else None
        self._lead_free = None
        self._tare_lead: list[float] = []
        first = not self._samples
        self._speed = spec.speed_m_s if first or spec.repeat_speed_m_s is None else spec.repeat_speed_m_s
        self._t_last = t
        self._s_from = s_from
        self._tare: dict[str, list[float]] = {j: [] for j in self.watch}
        self._tare_t0: float | None = None
        self._baseline: dict[str, float] | None = None
        self._over = 0
        self._recent: deque = deque(maxlen=64)
        self._s_hist: deque = deque(maxlen=6)
        self._broke = False
        self._t_sample = t
        self._trip_index: int | None = None
        self._stopped_by: str | None = None
        self._hold_q: dict[str, float] | None = None
        self._trace = {k: [] for k in ("t_s", "s_m", "s_cmd_m", "z_m", "xyz_m", "q_rad", "q_cmd_rad", "effort_nm",
                                         "residual_nm", "delta_nm", "force_n", "tared")}
        self._phase = "descend"
        self._emit("descend", t, sample=len(self._samples), speed_m_s=self._speed, s_from_m=s_from)

    def _record(self, t, s_meas, here, positions, q_cmd, efforts, residual, delta, force, tared_now) -> None:
        tr = self._trace
        tr["t_s"].append(t)
        tr["s_m"].append(s_meas)
        tr["s_cmd_m"].append(self._s_cmd)
        tr["z_m"].append(here[2])
        tr["xyz_m"].append(list(here))
        tr["q_rad"].append([positions[j] for j in self.joint_names])
        tr["q_cmd_rad"].append([float(q_cmd[j]) for j in self.joint_names])
        tr["effort_nm"].append([float(efforts[j]) for j in self.joint_names])
        tr["residual_nm"].append([residual[j] for j in self.watch])
        tr["delta_nm"].append([delta[j] for j in self.watch])
        tr["force_n"].append(force)
        tr["tared"].append(tared_now)
        if self._log is not None:
            name, sample = self._touch.name, len(self._samples)
            self._log("/touch/joints/command", {"names": list(self.joint_names), "position": tr["q_cmd_rad"][-1]}, t)
            self._log("/touch/joints/measured", {"names": list(self.joint_names), "position": tr["q_rad"][-1],
                                                 "effort": tr["effort_nm"][-1]}, t)
            self._log("/touch/residual", {"touch": name, "sample": sample, "names": list(self.watch),
                                          "residual_nm": tr["residual_nm"][-1], "delta_nm": tr["delta_nm"][-1],
                                          "threshold_nm": [self.spec.stop_residual_nm[j] for j in self.watch],
                                          "tared": tared_now}, t)
            self._log("/touch/force_normal", {"touch": name, "sample": sample, "force_n": force, "s_m": s_meas,
                                              "s_cmd_m": self._s_cmd, "z_m": here[2], "phase": self._phase}, t)

    def _descent(self, t, here, positions, efforts) -> TouchCommand:
        spec = self.spec
        dt = max(0.0, t - self._t_last)
        self._t_last = t
        # WHY a lapse rule (the five-bar owner's review, 2026-12-01; the rig's exchange has stalled 268-593 ms): after a gap
        # the command must not jump by speed x gap, and the torque of the exchanges around a stall is not a contact
        if dt > spec.max_step_s:
            self._lapse_until = t + spec.lapse_hold_s
            self._emit("lapse", t, gap_s=dt)
            dt = spec.max_step_s
        lapsed = t < getattr(self, "_lapse_until", -math.inf)
        s_meas = _dot([here[i] - self._start[i] for i in range(3)], self._dir)
        model = self.rd.gravity_effort(positions)
        residual = {j: float(efforts[j]) - float(model[j]) for j in self.watch}
        tared_now = False
        if self._phase == "descend":
            moved = s_meas - self._s_from >= spec.tare_after_m
            self._s_hist.append((t, s_meas))
            t5, s5 = self._s_hist[0]
            speed_now = (s_meas - s5) / (t - t5) if t > t5 else math.inf
            # WHY break away at the approach speed: a PD + FF drive does not move until the command leads it by the
            # friction's worth (~7 mm on the twin's J2 / C1), which at the slow speed alone is seconds of standing still;
            # once the tool moves, the command advances at the slow speed with that lead kept
            rate = self._speed if (moved or self._broke) else max(self._speed, spec.approach_speed_m_s)
            self._broke = self._broke or moved
            # WHY the push bound is relative to the free-air lead (the owner's review; a repeat in the cogging twin tared with
            # a 10 mm friction lead and an absolute 12 mm bound left 2 mm to push with: no trip in 20 s): friction takes the
            # tare's lead, the belt gets only what is added to it
            cap = spec.max_lead_m if self._lead_free is None else min(spec.max_lead_m, self._lead_free + spec.push_lead_m)
            self._s_cmd = min(self._s_cmd + rate * dt, s_meas + cap)
            # WHY wait for the speed to settle: after breakaway the tool catches up on the friction lead (a lurch); a
            # tare taken then reads the catch-up, not the steady free-air residual
            if moved and self._tare_t0 is None and speed_now <= 1.5 * self._speed:
                self._tare_t0 = t
            if self._tare_t0 is not None and self._baseline is None and not lapsed:
                if t - self._tare_t0 < spec.tare_s:
                    for j in self.watch:
                        self._tare[j].append(residual[j])
                    self._tare_lead.append(self._s_cmd - s_meas)
                    tared_now = True
                else:
                    self._baseline = {j: _median(v) for j, v in self._tare.items()}
                    self._lead_free = _median(self._tare_lead)
                    self._emit("tared", t, baseline_nm=dict(self._baseline), s_m=s_meas, lead_free_m=self._lead_free)
            # WHY fall back to the last sample's tare: a repeat whose tare would run into the surface it just found
            # (within 1 mm of the last contact) is tared with the previous descent's, taken the same way
            if (self._baseline is None and self._prev_baseline is not None and self._contacts
                    and s_meas >= self._contacts[-1] - 0.001):
                self._baseline = dict(self._prev_baseline)
                self._lead_free = self._prev_lead_free
                self._emit("tared", t, baseline_nm=dict(self._baseline), s_m=s_meas, reused=True)
        base = self._baseline or {j: (_median(v) if v else residual[j]) for j, v in self._tare.items()}
        delta = {j: residual[j] - base[j] for j in self.watch}
        self._recent.append(delta)
        recent = list(self._recent)[-max(1, spec.filter_ticks):]
        smooth = {j: sum(d[j] for d in recent) / len(recent) for j in self.watch}
        force = normal_force(self.rd, positions, delta, [-v for v in self._dir])
        if self._phase == "descend":
            # WHY a stall gate (the owner's review: J2 cogging is +-0.45 N.m, C1 +-0.23, against a 0.35 trip): the tare
            # removes the ripple's value where it was taken, and the ripple's period at the tool (~7 deg of J2, ~55 mm) is
            # long against a touch, but what a contact does and a ripple never does is STOP the tool while the command runs
            # on. The trip needs both: the tared residual over the line and the tool stalled.
            stalled = spec.stall_fraction is None or speed_now < spec.stall_fraction * self._speed
            over = (spec.measure and self._baseline is not None and not lapsed and stalled
                    and any(abs(smooth[j]) > spec.stop_residual_nm[j] for j in self.watch))
            self._over = self._over + 1 if over else 0
            stop = ("force" if self._over >= spec.dwell_ticks else "travel" if s_meas >= spec.max_travel_m
                    else "timeout" if t - self._t_sample > spec.sample_timeout_s else None)
            if stop is not None:
                self._stopped_by, self._trip_index = stop, len(self._trace["t_s"])
                self._hold_q = dict(positions)
                self._phase, self._t_stop = "hold", t
                self._emit("trip", t, stopped_by=stop, delta_nm=dict(delta), force_n=force, s_m=s_meas)
        if self._phase == "descend":
            q_cmd = self._ik([self._start[i] + self._s_cmd * self._dir[i] for i in range(3)])
        elif self._phase == "hold":
            q_cmd = self._hold_q
        else:   # retract: the command backs off at lift speed until the MEASURED tool is at the retract point (a PD servo
            # lags by friction), never leading it by more than max_lead_m
            if s_meas > self._retract_to:
                self._s_cmd = max(self._s_cmd - spec.lift_speed_m_s * dt, s_meas - spec.max_lead_m)
            q_cmd = self._ik([self._start[i] + self._s_cmd * self._dir[i] for i in range(3)])
        if self._phase in ("descend", "hold"):
            self._record(t, s_meas, here, positions, q_cmd, efforts, residual, delta, force, tared_now)
        if (self._phase == "hold" and spec.capture_hold_s > 0 and self._stopped_by == "force"
                and not getattr(self, "_captured", False) and t - self._t_stop >= spec.stop_hold_s):
            self._captured = True
            self._emit("capture", t, hold_s=spec.capture_hold_s, sample=len(self._samples))
        if self._phase == "hold" and t - self._t_stop >= spec.stop_hold_s + (
                spec.capture_hold_s if self._stopped_by == "force" else 0.0):
            self._captured = False
            self._close_sample(t, positions, here, efforts, self._stopped_by)
            again = self._decide_next(t)
            if again:
                self._phase = "retract"
                self._t_retract = t
                self._s_cmd = s_meas
            else:
                self._finish_touch(t)
                return self._command(self._hold_q, "hold")
        # the next sample starts once the command is back and the tool has followed it (or 3 s: a PD servo lags by friction)
        if self._phase == "retract" and (s_meas <= self._retract_to or t - self._t_retract > spec.sample_timeout_s):
            self._begin_sample(t, s_meas)
        return self._command(q_cmd, self._phase)

    def _close_sample(self, t, positions, here, efforts, stopped_by) -> None:
        import numpy as np

        tr = {k: np.asarray(v, bool if k == "tared" else float) for k, v in self._trace.items()}
        tr["stopped_by"] = stopped_by
        tr["trip_index"] = self._trip_index
        tr["watch"] = list(self.watch)
        tr["joint_names"] = list(self.joint_names)
        tr["speed_m_s"] = self._speed
        contact = None
        if stopped_by == "force":
            try:
                contact, tr["contact_sigma_m"] = contact_travel(tr, with_sigma=True)
            except RuntimeError as error:
                self._emit("no_contact", t, reason=str(error))
        tr["contact_s_m"] = contact
        tr["trip_s_m"] = None if self._trip_index is None else float(tr["s_m"][self._trip_index])
        tr["contact_index"] = (None if contact is None or len(tr["s_m"]) == 0
                               else int(np.argmin(np.abs(tr["s_m"][: self._trip_index + 1] - contact))))
        self._samples.append(tr)
        if contact is not None:
            self._contacts.append(contact)
        self._emit("sample_done", t, sample=len(self._samples) - 1, stopped_by=stopped_by, contact_s_m=contact)

    def _decide_next(self, t) -> bool:
        """Another sample? Klipper's rule: `samples` readable contacts; when their range exceeds the tolerance, start the
        set again up to `samples_tolerance_retries` times."""
        spec = self.spec
        last = self._samples[-1]
        if last["contact_s_m"] is None:
            return False
        if len(self._contacts) >= spec.samples:
            spread = max(self._contacts) - min(self._contacts)
            if spread > spec.samples_tolerance_m and self._retries < spec.samples_tolerance_retries:
                self._retries += 1
                self._emit("samples_retry", t, spread_m=spread)
                self._contacts = []
            else:
                return False
        self._retract_to = last["contact_s_m"] - spec.retract_m
        return True

    def _finish_touch(self, t) -> None:
        spec, touch = self.spec, self._touch
        contacts = self._contacts
        good = len(contacts) >= 1 and (self.safety_tripped is None)
        contact = _median(contacts) if good else None
        spread = (max(contacts) - min(contacts)) if len(contacts) > 1 else (0.0 if contacts else None)
        stopped = self._samples[-1]["stopped_by"] if self._samples else "safety"
        self.calls.append({"i": len(self.calls), "name": touch.name, "surface": touch.surface,
                           "start_xyz_m": list(self._start), "direction": list(self._dir), "speed_m_s": spec.speed_m_s,
                           "stop_residual_nm": dict(spec.stop_residual_nm), "stop_force_n": float("nan"),
                           "max_travel_m": spec.max_travel_m, "retract_m": spec.retract_m, "samples": len(contacts),
                           "contact_s_m": contact, "spread_m": spread, "retries": self._retries,
                           "out": {"stopped_by": stopped, "traces": list(self._samples)}})
        self._emit("touch_done", t, contact_s_m=contact, spread_m=spread, samples=len(contacts))
        if not self.done:
            here = [self._start[i] + self._s_cmd * self._dir[i] for i in range(3)]
            self._leg = _Leg(points=[here, list(self._start)], speed=spec.lift_speed_m_s, t0=t, hold_s=0.2)
            self._phase = "lift"


def run_touch_off(hw, rd, spec: TouchOffSpec, *, effort_filter: Callable[[Sequence[float]], Sequence[float]] | None = None,
                  log=None, event=None, max_s: float = 600.0, on_tick=None) -> TouchOffController:
    """Run a spec on anything with read() -> ServoState, write(ServoCommand) and joint_names (the robot_msgs hardware
    interface of a twin or a deployment). `effort_filter(effort)` stands in for what the bus delivers (a twin harness
    adds the measured torque noise and the one-exchange lag here). On a safety trip the last command is held."""
    import numpy as np
    from robot_msgs.control import ServoCommand

    names = tuple(hw.joint_names)
    controller = TouchOffController(rd, spec, names, log=log, event=event)
    state = hw.read()
    t0 = float(state.header.stamp)
    command = None
    while True:
        effort = np.asarray(state.effort, float)
        if effort_filter is not None:
            effort = np.asarray(effort_filter(effort), float)
        t = float(state.header.stamp) - t0
        command = controller.step(t, dict(zip(names, state.position)), dict(zip(names, effort))) or command
        if on_tick is not None:
            on_tick(t, state, controller)
        if controller.done or t > max_s or command is None:
            break
        hw.write(ServoCommand(name=names, position=np.array([command.position[j] for j in names]),
                              feedforward_effort=np.array([command.feedforward[j] for j in names])))
        state = hw.read()
    return controller


__all__ = ["SPEC_SCHEMA", "SafetyTrip", "Touch", "TouchCommand", "TouchOffController", "TouchOffSpec", "contact_travel",
           "normal_force", "run_touch_off"]
