"""Guarded touch-off: a pure description of the touches (TouchOffSpec) run by one controller (TouchOffController).

    spec = TouchOffSpec(touches=(Touch("t000", (0.205, 0.0, 0.102)),), stop_residual_nm={"revolute_6": 0.35, "revolute_7": 0.35},
                        ungated_stop_nm={"revolute_6": 1.0, "revolute_7": 0.55}, safety=SafetyTrip(...),
                        servo_stiffness_n_m=930.0, samples=3)
    controller = TouchOffController(rd, spec, joint_names)    # builds every touch's path table up front (no IK in a tick)
    while not controller.done:                       # one call per bus exchange (the twin's write/read, or the JTC's tick)
        command = controller.step(t_s, positions, efforts)    # joint -> position, joint -> feed-forward (N.m)
    controller.calls                                  # every touch's samples, in the shape bam-touch-record/1's writer reads

WHY a description plus a controller (Zach, 2026-12-01, relayed by the Bed Level coordinator): the routine is "a pure
description" - which touches, where, which way, how fast, how many samples - and a guarded-move controller executes it,
so the same spec runs on the twin and on the real arm (there the five-bar owner's fullarm_touch calls `step` from inside
fullarm_jtc's exchange).

TWO JOBS, TWO DETECTORS (Zach, 2026-12-01: the collision detector "is kind of tuned for just like crashing into things
... push in and out a bit more slowly and maybe repeat the measurement, it's almost like a homing thing ... don't
sacrifice the accuracy of the touch points"):

- SafetyTrip, always armed: the rig's crash-tuned per-drive detector, unchanged in kind - the causal mean of (measured
  torque - the feed-forward sent) over a long window (0.5 s, LOAD_NM) and a short one (34 ms, SHORT_LOAD_NM), each over
  its per-drive level (bam_rack_twin fullarm_jtc; the values are the caller's, cited there). It ends the run holding the
  MEASURED pose with `follow=True` (the runner's enter_follow); its trigger instant is never used as the contact.
- The measurement, homing style (Klipper's probe samples / samples_tolerance; a CNC double touch): a fast approach to a
  few mm above the seed, a slow descent, a trip on the residual (measured torque minus the feed-forward actually sent)
  TARED in free air while descending, then the contact read from the press ramp - the zero-force intercept of measured
  travel on the estimated normal force (`contact_travel`; sim2real's conveyor_belt.contact_height idea) - then back off
  and repeat until `samples` agree within `samples_tolerance_m`. The touch's contact is the samples' median.
  Two trip lines (the five-bar owner's review, 2026-12-01): `stop_residual_nm` gated by a stall (the tool stopped while
  the command runs on: a contact does that, the J2 / C1 cogging ripple never does), and `ungated_stop_nm` above the
  ripple's peak-to-peak, for a surface soft enough that the tool never stalls.

Force bounds, in newtons when `servo_stiffness_n_m` (the vertical stiffness of the PD at the runner's gains) is given:
the command NEVER leads the tool by more than `max_force_n` / k (an absolute ceiling, `lead_bound`). Under that ceiling each
before the tool breaks away the command leads it by at most `breakaway_force_n` / k at `breakaway_speed_m_s`, absolute (a
tool that has not moved may be blocked by a surface: homing-fixes round 2, 2026-12-10); once tared, the push sits ABOVE the
free-air lead (the lead friction and the gravity model's gap take when nothing is touched): the tared free-air lead plus
`push_force_n` / k; the approach and lift legs by at most `leg_force_n` / k. On a PD +
FF drive the push is the gain times the lead friction does not take. WHY above the free-air lead (setup-routines-fixes, the
conveyor sim's seed 23, 2026-12-06): with the push counted from zero the bam_fb_v2 twin's far touches rode 4.4 mm of free-air
lead into a 4.7 mm max bound and the press never reached the trip, so friction's lead must not eat the push. (Its breakaway
half - crediting the start's 3.9 mm hold - was taken back in round 2: a breakaway the friction exceeds is a spec to raise.) WHY the absolute ceiling stays (homing-fixes, the adversarial review, 2026-12-09): touch_off runs on the
real arm (TouchBelt, FeelConveyor, robot_probe) and a start blocked by a surface reads its hold as 'free-air lead'; crediting
that lead on top of max let the command lead by (leg + max) / k - twice the spec at the defaults. A safety ceiling only
tightens without Zach's sign-off: when friction's lead plus the trip needs more than max_force_n / k, the touch stops on the
press timeout and says so - raising max_force_n is his call.

No IK in a tick: every touch's straight path is tabled at construction (`table_step_m`) with its joints, feed-forward,
tool point and Jacobian per node; a tick interpolates. Legs between touches are joint-space moves between table ends.

No hardware import: the robot copy `rd` supplies inverse_kinematics(xyz, seed=...) -> joint mapping,
tool_position(joint mapping) -> xyz and gravity_effort(joint mapping) -> joint mapping (the belt_plane copy's API).
Angles are radians inside (SI).
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

SPEC_SCHEMA = "bam-touch-off-spec/1"


@dataclass(frozen=True)
class Touch:
    """One proposed touch. `start_xyz_m` is the commanded tool point the guarded move starts from (above the surface's
    seed), `approach_dir` the unit direction it moves along (base frame; (0, 0, -1) = straight down in a z-up frame).
    `via_xyz_m`: tool points the leg INTO this touch passes through first, each a joint-space move (none: one move
    straight to the touch's lifted top). WHY (the touch-scene planner, 2026-12-01): a leg from one face of a post to the
    next, or past another post, cuts through the post; vias take it around."""

    name: str
    start_xyz_m: tuple[float, float, float]
    approach_dir: tuple[float, float, float] = (0.0, 0.0, -1.0)
    surface: str = "belt"
    via_xyz_m: tuple[tuple[float, float, float], ...] = ()


@dataclass(frozen=True)
class SafetyTrip:
    """The crash-tuned guard: per drive, the causal mean of (measured - feed-forward sent) over `window_s` above
    `load_nm`, or over `short_s` above `short_nm`. The controller refuses a spec whose watched drives have no level."""

    load_nm: Mapping[str, float]
    short_nm: Mapping[str, float]
    window_s: float = 0.5
    short_s: float = 0.034


@dataclass(frozen=True)
class TouchOffSpec:
    """The whole routine as data (JSON via to_dict / from_dict). Nothing here moves anything."""

    touches: tuple[Touch, ...]
    stop_residual_nm: Mapping[str, float]          # watched drive -> stall-gated measurement trip (tared residual, N.m)
    safety: SafetyTrip
    ungated_stop_nm: Mapping[str, float] | None = None   # trip without the stall gate (above the cogging ripple)
    up_axis: tuple[float, float, float] = (0.0, 0.0, 1.0)   # the frame's up; a belt touch must go against it
    speed_m_s: float = 0.002                        # the slow final descent
    repeat_speed_m_s: float | None = None           # later samples (None: the same)
    samples: int = 1
    samples_tolerance_m: float = 0.0003
    samples_tolerance_retries: int = 1
    retract_m: float = 0.008                        # back off this far above the last contact between samples (the
                                                    # repeat needs breakaway + tare_s + tare_gap_s of steady descent)
    max_travel_m: float = 0.030                     # a miss: measured travel past this from the start
    servo_stiffness_n_m: float | None = None        # vertical PD stiffness at the runner's gains: bounds become newtons
    push_force_n: float = 4.0                       # once tared: lead <= free-air lead + push_force_n / k. WHY 4, not
                                                    # 2.5: through the five-bar's J the trip's 0.35 N.m on J2 / C1 needs
                                                    # ~2.7 N at the tool (~0.13 N.m per N), so a 2.5 N push could not
                                                    # reach it; seed 4 at kp x5 pressed 5 s without a trip (twin)
    max_force_n: float = 6.0                        # lead <= max_force_n / k, always
    breakaway_force_n: float = 6.0                  # before the tare: lead <= breakaway_force_n / k. It must exceed the
                                                    # friction's lead or the tool never moves: the cogging twin at kp x2.5
                                                    # lagged 6.5 mm in free air (4 N / 0.81 N/mm = 4.9 mm never broke away)
    leg_force_n: float = 6.0                        # at the top of a lift the tool may trail the command by leg_force_n / k
    leg_residual_nm: float = 1.5                    # approach / lift / retract legs advance only while every watched
                                                    # drive spends under this (measured - sent; above friction + ripple)
    push_lead_m: float = 0.008                      # the same bounds in metres, used when servo_stiffness_n_m is None
    max_lead_m: float = 0.020
    breakaway_lead_m: float = 0.004
    leg_lead_m: float = 0.010
    breakaway_speed_m_s: float = 0.005              # the command's speed until the tool breaks away
    dwell_ticks: int = 2                            # consecutive exchanges over a trip line
    filter_ticks: int = 5                           # the trips judge the residual's causal mean over these
    stall_fraction: float | None = 0.3              # stalled: measured speed under this fraction of the commanded one
    tare_after_m: float = 0.0005                    # the tare starts once the tool has moved this far (broken away)
    tare_s: float = 0.8                             # the running tare's window, while descending at speed ...
    tare_gap_s: float = 0.3                         # ... ending this long before now
    tare_drift_nm_per_m: float = 50.0               # the running tare moves at most this much per metre of travel
    settle_s: float = 0.4                           # hold at the start before descending
    approach_speed_m_s: float = 0.02                # the fast approach (Cartesian speed of a leg's end points)
    travel_z_m: float | None = None                 # cross between touches this far above the start (None: retract + 4 mm)
    stop_hold_s: float = 0.2                        # after a trip: hold where measured, still logging
    capture_hold_s: float = 0.0                     # hold still on the contact this long for a camera; a "capture" event
    lift_speed_m_s: float = 0.01                    # retracts and the lift back to the start
    press_timeout_s: float = 5.0                    # pressing (stalled, or at the lead bound) this long without a trip:
                                                    # stop, lift, and abort the run if abort_on_press_timeout ([ba1256])
    abort_on_press_timeout: bool = True
    sample_timeout_s: float = 60.0                  # a sample that neither trips nor travels out in this long (20 mm
                                                    # at 1 mm/s is 20 s of free air before the surface)
    max_step_s: float = 0.05                        # an exchange gap longer than this is a lapse
    lapse_hold_s: float = 0.1                       # ... after which the tare and the trips skip this long
    table_step_m: float = 0.00025                   # the path table's node spacing
    measure: bool = True                            # False: only the safety trip stops a descent (the comparison)
    name: str = "touch-off"

    def lead(self, kind: str) -> float:
        """The lead bound (m) of `kind` (push, max, breakaway, leg): newtons over the servo stiffness when known."""
        if self.servo_stiffness_n_m:
            return getattr(self, f"{kind}_force_n") / self.servo_stiffness_n_m
        return getattr(self, f"{kind}_lead_m")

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
                                         "approach_dir": tuple(t["approach_dir"]),
                                         "via_xyz_m": tuple(tuple(v) for v in t.get("via_xyz_m", ()))})
                                for t in data["touches"])
        data["safety"] = SafetyTrip(**data["safety"])
        data["up_axis"] = tuple(data["up_axis"])
        return cls(**data)


@dataclass(frozen=True)
class TouchCommand:
    """What the controller asks of the drives this exchange: joint -> position (rad) and joint -> feed-forward (N.m).
    `follow`: the safety trip fired; the runner holds this (measured) pose and enters its gravity follower."""

    position: Mapping[str, float]
    feedforward: Mapping[str, float]
    phase: str
    touch: str | None
    follow: bool = False


def _unit(v) -> tuple[float, float, float]:
    n = math.sqrt(sum(float(x) ** 2 for x in v))
    if not n > 0:
        raise ValueError("a direction needs a length")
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
    return _force_from(J, [float(delta_nm[j]) for j in joints], normal)


def _force_from(J_watch, delta, normal) -> float:
    import numpy as np

    force = -np.linalg.pinv(np.asarray(J_watch, float).T) @ np.asarray(delta, float)
    return float(np.dot(force, np.asarray(normal, float)))


def contact_travel(trace: Mapping[str, Any], low_sigma: float = 2.0, low_n: float = 0.3, tail_s: float = 0.3,
                   with_sigma: bool = False):
    """The measured travel (m, from the touch's start) at first contact: the zero-force intercept of travel on the normal
    force over the loaded samples (from the last sample under baseline + max(low_n, low_sigma x free-air noise) up to the
    trip). with_sigma: returns (travel, the intercept's standard error (m), the press ramp's stiffness (N/m, inf when the
    travel did not move under load)). Raises RuntimeError when the sample has no readable contact."""
    import numpy as np

    if trace.get("stopped_by") != "force":
        raise RuntimeError(f"no contact: the sample stopped by {trace.get('stopped_by')}")
    f = np.asarray(trace["force_n"], float)
    s = np.asarray(trace["s_m"], float)
    tared = np.asarray(trace["tared"], bool)
    trip = int(trace["trip_index"])
    # WHY select on a smoothed force but fit the raw one: the loaded samples are found where the press clears the noise
    # (a centred 5-sample mean, after the fact), the line is fitted on the raw readings so the smoothing adds no lag.
    # WHY smooth only up to the trip (UR5e post touches, 2026-12-01): after the trip the hold drops the push, the force
    # reads -18 N there, and a centred mean over it pulled the trip's own samples under the line, so the selection fell
    # back to the 0.3 s tail of free-air travel and read the contact 0.2-0.6 mm early on a hard surface
    k = 5
    smooth = np.convolve(np.pad(f[: trip + 1], (k // 2, k // 2), mode="edge"), np.ones(k) / k, mode="valid")
    free = smooth[tared[: trip + 1]]
    if len(free) < 5:
        # a repeat tared with the last sample's tare: the force is tared already (baseline 0); the free-air noise is
        # read off this descent's first samples
        free = smooth[: max(5, int(trace["trip_index"]) // 2)]
        if len(free) < 5:
            raise RuntimeError("the sample has too short a free-air stretch")
        baseline = 0.0
    else:
        baseline = float(np.median(free))
    noise = 1.4826 * float(np.median(np.abs(free - baseline)))
    low = baseline + max(low_n, low_sigma * noise)
    head = smooth
    below = np.flatnonzero(head < low)
    start = int(below[-1]) + 1 if len(below) else 0
    sel = np.arange(max(0, start - 1), trip + 1)
    if len(sel) < 3:
        # WHY a fixed tail when the ramp hides in the noise: on a soft (PD) servo against a stiff surface the press is a
        # slow ramp at constant travel; the last tail_s of exchanges before the trip are the press either way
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
    stiffness = 1.0 / slope if slope > 0 else math.inf
    # WHY a floor of one encoder count at the tool (~2 um): a flat plateau fits to zero residual, never to zero doubt
    return value, max(math.sqrt(var), 2e-6), float(stiffness)


def lead_bound(spec: TouchOffSpec, free_lead_m: float, *, tared: bool, broke: bool) -> float:
    """How far a descent's command may lead the tool (m): never more than `max_force_n` / k; before the tool has moved, at most
    `breakaway_force_n` / k (no free-air credit); once tared, the free-air lead (credited at most the leg bound) plus the push.

    WHY min(max, ...) (homing-fixes, 2026-12-09): the spec's "lead <= max_force_n / k, always" is the real arm's force
    ceiling. The relative bounds (the module's WHY) only decide how much of it friction may take; they never raise it."""
    if not broke:
        # WHY no free-air credit before breakaway (homing-fixes round 2, 2026-12-10): a tool that has not moved yet may be held
        # by friction OR blocked by a surface, and the controller cannot tell which; crediting the start's hold lead let a
        # blocked tool be pushed with (leg + breakaway) / k - 13 mm against a 4 mm breakaway on TouchBelt's metres fallback.
        # Origin/main's absolute breakaway / k stands (and never above max / k).
        return min(spec.lead("max"), spec.lead("breakaway"))
    free = min(max(0.0, float(free_lead_m)), spec.lead("leg"))
    return min(spec.lead("max"), free + (spec.lead("push") if tared else spec.lead("max")))


def contact_joints(trace: Mapping[str, Any], contact_s: float, joint_names: Sequence[str] | None = None) -> dict[str, float]:
    """The joints MEASURED when the tool met the surface: each joint's measured angle interpolated at `contact_s` on the
    sample's measured travel axis (`s_m`, made monotone by its running maximum: a press's 20-300 um jitter never re-crosses).

    WHY (Zach, 2026-12-02: the belt "in joint space as well, to avoid any cartesian issues"): a contact stored as measured
    joints replays exactly whatever the arm's kinematic error; `contact_s` is on the measured axis (contact_travel reads it
    there), so this is the joint vector at the contact instant, not at the trip and not at the command. The runner's
    W1-onset points left it empty (bam_ws fullarm_touch point_fields, 2026-12-02): every contact carries it here."""
    import numpy as np

    s = np.maximum.accumulate(np.asarray(trace["s_m"], float))
    q = np.asarray(trace["q_rad"], float)
    names = list(joint_names if joint_names is not None else trace.get("joint_names") or range(q.shape[1]))
    if len(s) == 0 or q.ndim != 2 or q.shape[0] != len(s):
        raise ValueError("a contact's joints need the sample's measured travel and joints, one row per exchange")
    return {str(j): float(np.interp(float(contact_s), s, q[:, c])) for c, j in enumerate(names[: q.shape[1]])}


class _Window:
    """A causal mean over the last `seconds` of (t, value)."""

    def __init__(self, seconds: float) -> None:
        self.seconds, self.rows = float(seconds), deque()

    def add(self, t: float, value: float) -> float:
        self.rows.append((t, value))
        while self.rows and self.rows[0][0] < t - self.seconds + 1e-9:
            self.rows.popleft()
        return sum(v for _, v in self.rows) / len(self.rows)


class _Table:
    """A touch's straight path, tabled once: per node s (m along the approach from the start; negative = above it) the
    joints, the feed-forward, the tool point and the tool Jacobian of the drives. A tick interpolates (no IK)."""

    def __init__(self, rd, names, start, direction, s_min, s_max, step, s_reach: float | None = None):
        """`s_reach`: past this the table may end early where the copy's IK gives out (the command's room to lead the tool
        beyond the travel guard); up to it every node must solve."""
        import numpy as np

        self.names, self.dir = tuple(names), np.asarray(direction, float)
        self.start = np.asarray(start, float)
        n = int(math.ceil((s_max - s_min) / step)) + 1
        self.s = np.linspace(s_min, s_max, n)
        q0 = rd.inverse_kinematics(tuple(self.start), seed=None)
        rows = {}
        for order in (np.flatnonzero(self.s >= 0), np.flatnonzero(self.s < 0)[::-1]):   # walk out from the start (continuation)
            seed = dict(q0)
            for i in order:
                try:
                    q = rd.inverse_kinematics(tuple(self.start + self.s[i] * self.dir), seed=seed)
                except ValueError:
                    if s_reach is None or self.s[i] <= s_reach:
                        raise
                    break                 # the lead room beyond the travel guard ends where the arm's reach does
                rows[int(i)] = q
                seed = q
        n = 1 + max(rows)
        self.s = self.s[:n]
        self.q = np.array([[float(rows[i][j]) for j in self.names] for i in range(n)])
        self.ff = np.array([[float(g[j]) for j in self.names] for g in (rd.gravity_effort(rows[i]) for i in range(n))])
        self.p = np.array([np.asarray(rd.tool_position(rows[i]), float) for i in range(n)])
        self.J = np.empty((n, 3, len(self.names)))
        for i in range(n):
            for c, j in enumerate(self.names):
                moved = dict(rows[i])
                moved[j] = float(moved[j]) + 1e-6
                self.J[i, :, c] = (np.asarray(rd.tool_position(moved), float) - self.p[i]) / 1e-6

    def at(self, s: float):
        """(q, ff, p, J) at s, linearly between nodes, clamped to the table."""
        import numpy as np

        s = float(min(max(s, self.s[0]), self.s[-1]))
        i = int(min(np.searchsorted(self.s, s, side="right") - 1, len(self.s) - 2))
        u = (s - self.s[i]) / (self.s[i + 1] - self.s[i])
        lerp = lambda a: a[i] + u * (a[i + 1] - a[i])  # noqa: E731
        return lerp(self.q), lerp(self.ff), lerp(self.p), lerp(self.J)

    def locate(self, q_meas, s_guess: float):
        """The measured tool's travel s and point, from the measured joints: two first-order steps through the table's
        Jacobian from s_guess (exact to second order in the joint offset; the offset is at most a lead bound)."""
        import numpy as np

        s = float(s_guess)
        for _ in range(2):
            q, _ff, p, J = self.at(s)
            here = p + J @ (q_meas - q)
            s = s + float(np.dot(here - p, self.dir))
        q, _ff, p, J = self.at(s)
        return s, p + J @ (q_meas - q)


@dataclass
class _JointLeg:
    """A joint-space move from q_from to q_to over `duration_s`; progress only advances while the drives follow."""

    q_from: Any
    q_to: Any
    ff_from: Any
    ff_to: Any
    duration_s: float
    u: float = 0.0


class TouchOffController:
    """Executes a TouchOffSpec, one exchange per `step`. After `done`, `calls` holds one entry per touch in the shape
    solutions/_stock/touch_record.py's writer reads ({start_xyz_m, direction, speed_m_s, stop_force_n, max_travel_m,
    retract_m, out: {stopped_by, traces: [one per sample]}, contact_s_m, spread_m}) and `events` the phase changes.
    `log(path, values, t)` / `event(kind, **fields)` (optional) feed a recorder (data_recorder.runs' run.log / run.event)."""

    def __init__(self, rd, spec: TouchOffSpec, joint_names: Sequence[str],
                 log: Callable[[str, Mapping[str, Any], float], None] | None = None,
                 event: Callable[..., None] | None = None) -> None:
        import numpy as np

        self.rd, self.spec, self.joint_names = rd, spec, tuple(joint_names)
        self.watch = tuple(spec.stop_residual_nm)
        missing = set(self.watch) - set(self.joint_names)
        if missing:
            raise ValueError(f"watched drives {sorted(missing)} are not joints of this arm")
        unguarded = [j for j in self.watch if j not in spec.safety.load_nm or j not in spec.safety.short_nm]
        if unguarded:
            raise ValueError(f"the safety trip must be armed on every watched drive; none for {unguarded}")
        if spec.ungated_stop_nm is not None and set(spec.ungated_stop_nm) != set(self.watch):
            raise ValueError("ungated_stop_nm must name the same drives as stop_residual_nm")
        up = _unit(spec.up_axis)
        for touch in spec.touches:
            d = _unit(touch.approach_dir)
            # WHY check the frame (the owner's review): the rig's belt frame is y-down; a z-up direction sent there
            # would move the tool sideways along the belt
            if touch.surface == "belt" and _dot(d, up) > -math.cos(math.radians(1.0)):
                raise ValueError(f"{touch.name}: a belt touch must move against up_axis {up}, not along {d}")
        self.guarded = tuple(sorted(set(spec.safety.load_nm) & set(self.joint_names)))
        self._wi = [self.joint_names.index(j) for j in self.watch]
        self._log, self._event = log, event
        self.calls: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []
        above = -(spec.travel_z_m if spec.travel_z_m is not None else spec.retract_m + 0.004)
        # WHY the table runs past the travel guard by the most the command may lead the tool (setup-routines-fixes, the power-on
        # sim's seed 23 b13, 2026-12-06): a belt 20 mm into a 28 mm travel needed the command past the table's old end at
        # max_travel + 3 mm, which froze it and the press added nothing. The lead never exceeds max_force_n / k (lead_bound),
        # so the table reaches that far past the guard; beyond max_travel + 3 mm it ends early only where the copy's IK does.
        reach = spec.max_travel_m + 0.003
        self._tables = {t.name: _Table(rd, self.joint_names, t.start_xyz_m, _unit(t.approach_dir), above,
                                       reach + spec.lead("max"), spec.table_step_m, s_reach=reach)
                        for t in spec.touches}
        # the vias' joints, solved here (no IK in a tick), each seeded from the next point along the leg (back from the top)
        self._vias: dict[str, list[tuple[Any, Any]]] = {}
        for t in spec.touches:
            seed = dict(zip(self.joint_names, self._tables[t.name].q[0]))
            chain = []
            for via in reversed(t.via_xyz_m):
                q = rd.inverse_kinematics(tuple(float(v) for v in via), seed=seed)
                chain.append((np.array([float(q[j]) for j in self.joint_names]),
                              np.array([float(rd.gravity_effort(q)[j]) for j in self.joint_names])))
                seed = q
            self._vias[t.name] = chain[::-1]
        self._queue = list(spec.touches)
        self._legs: list[_JointLeg] = []
        self._phase = "idle"
        self._touch: Touch | None = None
        self._samples: list[dict[str, Any]] | None = None
        self._sent_ff = None                  # the feed-forward of the last command, joint order (np array)
        self._long = {j: _Window(spec.safety.window_s) for j in self.guarded}
        self._short = {j: _Window(spec.safety.short_s) for j in self.guarded}
        self._replies = 0
        self._t_last: float | None = None
        self._lapse_until = -math.inf
        self.safety_tripped: dict[str, Any] | None = None
        self.done = False
        self._np = np

    # -- helpers -------------------------------------------------------------------------------------------------------
    def _emit(self, kind: str, t: float, **fields) -> None:
        row = {"t_s": t, "kind": kind, "touch": None if self._touch is None else self._touch.name, **fields}
        self.events.append(row)
        if self._event is not None:
            self._event(kind, **{k: v for k, v in row.items() if k != "kind"})

    def _command(self, q, ff, phase: str, follow: bool = False) -> TouchCommand:
        self._sent_ff = self._np.asarray(ff, float).copy()
        return TouchCommand(position=dict(zip(self.joint_names, (float(v) for v in q))),
                            feedforward=dict(zip(self.joint_names, (float(v) for v in ff))), phase=phase,
                            touch=None if self._touch is None else self._touch.name, follow=follow)

    def _safety(self, t: float, effort) -> str | None:
        """The crash guard on (measured - feed-forward sent): a reason when it trips, else None."""
        if self._sent_ff is None:
            return None
        # WHY skip the first reply after the first command: a reply carries the torque the board ran on the PREVIOUS
        # exchange's command (fullarm_jtc SHORT_LAG_IDS), so the first one is not yet an answer to what was sent
        self._replies += 1
        if self._replies < 2:
            return None
        spec = self.spec.safety
        for j in self.guarded:
            gap = float(effort[self.joint_names.index(j)]) - float(self._sent_ff[self.joint_names.index(j)])
            long_mean, short_mean = self._long[j].add(t, gap), self._short[j].add(t, gap)
            if abs(long_mean) > spec.load_nm[j]:
                return f"{j} {spec.window_s:.3f} s mean {long_mean:+.3f} N.m over {spec.load_nm[j]:.3f}"
            if abs(short_mean) > spec.short_nm.get(j, math.inf):
                return f"{j} {spec.short_s:.3f} s mean {short_mean:+.3f} N.m over {spec.short_nm[j]:.3f}"
        return None

    # -- the law -------------------------------------------------------------------------------------------------------
    def step(self, t: float, positions: Mapping[str, float], efforts: Mapping[str, float]) -> TouchCommand | None:
        """One exchange: the measured joints (rad) and torques (N.m) at t (s) in, this exchange's command out (None when
        the spec is finished: hold where you are). A safety trip returns one last command holding the MEASURED pose with
        follow=True."""
        np = self._np
        if self.done:
            return None
        q_meas = np.array([float(positions[j]) for j in self.joint_names])
        effort = np.array([float(efforts[j]) for j in self.joint_names])
        dt = 0.0 if self._t_last is None else max(0.0, t - self._t_last)
        self._t_last = t
        # WHY a lapse rule (the five-bar owner's review; the rig's exchange has stalled 268-593 ms): after a gap the
        # command must not jump by speed x gap, and the torque of the exchanges around a stall is not a contact
        if dt > self.spec.max_step_s:
            self._lapse_until = t + self.spec.lapse_hold_s
            self._emit("lapse", t, gap_s=dt)
            dt = self.spec.max_step_s
        self._dt = dt
        reason = self._safety(t, effort)
        if reason is not None:
            self.safety_tripped = {"t_s": t, "reason": reason, "phase": self._phase,
                                   "positions": dict(zip(self.joint_names, q_meas.tolist()))}
            self._emit("safety_trip", t, reason=reason, phase=self._phase)
            if self._phase in ("descend", "hold"):
                if self._trip_index is None and self._trace["t_s"]:
                    self._trip_index = len(self._trace["t_s"]) - 1   # the safety trip's instant (the comparison's estimate)
                    self._stop_index = self._trip_index
                self._close_sample(t, "safety")
            if self._samples is not None and self._phase in ("descend", "hold", "retract"):
                self.done = True
                self._finish_touch(t, None)
            self.done = True
            self._phase = "safety"
            ff = self._sent_ff if self._sent_ff is not None else np.zeros(len(self.joint_names))
            return self._command(q_meas, ff, "safety", follow=True)
        if self._phase == "idle":
            self._emit("start", t, spec=self.spec.to_dict())
            self._next_touch(t, q_meas)
            if self.done:
                return None
        if self._phase == "approach":
            return self._approach(t, q_meas, effort)
        if self._phase == "lift":
            return self._lift(t, q_meas, effort)
        return self._descent(t, q_meas, effort)

    # approach: a joint-space leg to the table's top, then down the table to the start, then the settle hold
    def _next_touch(self, t, q_meas) -> None:
        np = self._np
        self._samples = None
        if not self._queue:
            self.done = True
            self._phase = "done"
            self._emit("done", t)
            self._touch = None
            return
        self._touch = touch = self._queue.pop(0)
        self._table = tab = self._tables[touch.name]
        q_top, ff_top, p_top, _ = tab.at(tab.s[0])
        here = np.asarray(self.rd.tool_position(dict(zip(self.joint_names, q_meas))), float)  # once per leg, not per tick
        ff_here = self._sent_ff if self._sent_ff is not None else ff_top
        points = [(q_meas.copy(), np.asarray(ff_here, float), here)]
        points += [(q, ff, np.asarray(self.rd.tool_position(dict(zip(self.joint_names, q))), float))
                   for q, ff in self._vias.get(touch.name, ())]
        points.append((q_top, ff_top, p_top))
        self._legs = [_JointLeg(a[0], b[0], a[1], b[1], max(float(np.linalg.norm(b[2] - a[2])) / self.spec.approach_speed_m_s,
                                                              0.2)) for a, b in zip(points, points[1:])]
        self._leg = self._legs.pop(0)
        self._s_cmd = float(tab.s[0])
        self._settle_from = None
        self._phase = "approach"
        self._emit("approach", t, start_xyz_m=list(touch.start_xyz_m))

    def _leg_ok(self, effort) -> bool:
        """May a leg advance? Only while every watched drive's (measured - feed-forward sent) is under leg_residual_nm.
        WHY a torque bound, not a lead (the cogging twin at kp x2.5): friction plus the JMC ripple make a free-air joint lag
        of ~18 mrad, more than any lead bound tight enough to matter; the torque the drive is spending is the push."""
        if effort is None or self._sent_ff is None:
            return True
        return all(abs(float(effort[i]) - float(self._sent_ff[i])) < self.spec.leg_residual_nm for i in self._wi)

    def _approach(self, t, q_meas, effort=None) -> TouchCommand:
        np, spec, tab, leg = self._np, self.spec, self._table, self._leg
        if leg.u >= 1.0 and self._legs:
            self._leg = leg = self._legs.pop(0)
        if leg.u < 1.0:
            q_cmd = leg.q_from + leg.u * (leg.q_to - leg.q_from)
            # WHY bound the legs' lead too (the owner's review), on the drives that push (the watched ones): the wrists'
            # soft gains lag by degrees in free air and would stall the leg for nothing
            if self._leg_ok(effort):
                leg.u = min(1.0, leg.u + self._dt / leg.duration_s)
            q_cmd = leg.q_from + leg.u * (leg.q_to - leg.q_from)
            ff = leg.ff_from + leg.u * (leg.ff_to - leg.ff_from)
            return self._command(q_cmd, ff, "approach")
        s_meas, _ = tab.locate(q_meas, self._s_cmd)
        if self._s_cmd < 0.0:
            if self._leg_ok(effort):
                self._s_cmd = min(0.0, self._s_cmd + spec.approach_speed_m_s * self._dt)
            q, ff, _, _ = tab.at(self._s_cmd)
            return self._command(q, ff, "approach")
        if self._settle_from is None:
            self._settle_from = t
        if t - self._settle_from >= spec.settle_s:
            self._begin_touch(t, s_meas)
            return self._descent(t, q_meas, None)
        q, ff, _, _ = tab.at(0.0)
        return self._command(q, ff, "approach")

    def _lift(self, t, q_meas, effort=None) -> TouchCommand:
        spec, tab = self.spec, self._table
        s_meas, _ = tab.locate(q_meas, self._s_cmd)
        if self._s_cmd > self._lift_to:
            if self._leg_ok(effort):
                self._s_cmd = max(self._lift_to, self._s_cmd - spec.lift_speed_m_s * self._dt)
            self._t_top = t
        elif s_meas <= self._lift_to + spec.lead("leg") or t - self._t_top > 2.0:
            # at the table's top the tool trails the command by what friction takes (at most the leg bound)
            self._next_touch(t, q_meas)
            if self.done:
                return None
            return self._approach(t, q_meas, effort)
        q, ff, _, _ = tab.at(self._s_cmd)
        return self._command(q, ff, "lift")

    def _begin_touch(self, t, s_meas: float = 0.0) -> None:
        self._dir = _unit(self._touch.approach_dir)
        self._start = [float(v) for v in self._touch.start_xyz_m]
        self._samples = []
        self._contacts: list[float] = []
        self._retries = 0
        self._s_cmd = 0.0
        self._baseline = None
        self._lead_free = None
        # WHY from the measured travel: at the end of the approach the tool trails the command by the friction's lead
        # the free-air lead before any tare: what the tool trails its command by, held still at the start (the approach came
        # down the table, so friction holds it above); at most the leg bound (a start blocked by a surface is not free air)
        self._free_lead = min(self.spec.lead("leg"), max(0.0, -float(s_meas)))
        self._begin_sample(t, min(0.0, float(s_meas)))

    def _begin_sample(self, t, s_from) -> None:
        spec = self.spec
        first = not self._samples
        self._lead_free = None
        self._pool: deque = deque()
        self._settled = False
        self._tared_emitted = False
        self._last_smooth: dict[str, float] = {}
        self._speed = spec.speed_m_s if first or spec.repeat_speed_m_s is None else spec.repeat_speed_m_s
        self._s_from = s_from
        self._baseline: dict[str, float] | None = None
        self._over = 0
        self._over_ungated = 0
        self._press_since: float | None = None
        self._recent: deque = deque(maxlen=64)
        self._s_hist: deque = deque(maxlen=6)
        self._broke = False
        self._t_sample = t
        self._trip_index: int | None = None
        self._stop_index: int | None = None
        self._stopped_by: str | None = None
        self._hold_q = None
        self._captured = False
        self._trace = {k: [] for k in ("t_s", "s_m", "s_cmd_m", "z_m", "xyz_m", "q_rad", "q_cmd_rad", "effort_nm",
                                         "residual_nm", "delta_nm", "force_n", "tared")}
        self._phase = "descend"
        self._emit("descend", t, sample=len(self._samples), speed_m_s=self._speed, s_from_m=s_from)

    def _record(self, t, s_meas, here, q_meas, q_cmd, effort, residual, delta, force, tared_now) -> None:
        tr = self._trace
        tr["t_s"].append(t)
        tr["s_m"].append(s_meas)
        tr["s_cmd_m"].append(self._s_cmd)
        tr["z_m"].append(float(here[2]))
        tr["xyz_m"].append([float(v) for v in here])
        tr["q_rad"].append([float(v) for v in q_meas])
        tr["q_cmd_rad"].append([float(v) for v in q_cmd])
        tr["effort_nm"].append([float(v) for v in effort])
        tr["residual_nm"].append([residual[j] for j in self.watch])
        tr["delta_nm"].append([delta[j] for j in self.watch])
        tr["force_n"].append(force)
        tr["tared"].append(tared_now)
        if self._log is not None:
            name, sample, spec = self._touch.name, len(self._samples), self.spec
            self._log("/touch/joints/command", {"names": list(self.joint_names), "position": tr["q_cmd_rad"][-1]}, t)
            self._log("/touch/joints/measured", {"names": list(self.joint_names), "position": tr["q_rad"][-1],
                                                 "effort": tr["effort_nm"][-1]}, t)
            self._log("/touch/residual", {"touch": name, "sample": sample, "names": list(self.watch),
                                          "residual_nm": tr["residual_nm"][-1], "delta_nm": tr["delta_nm"][-1],
                                          "threshold_nm": [spec.stop_residual_nm[j] for j in self.watch],
                                          "ungated_threshold_nm": [None if spec.ungated_stop_nm is None
                                                                   else spec.ungated_stop_nm[j] for j in self.watch],
                                          "tared": tared_now}, t)
            self._log("/touch/force_normal", {"touch": name, "sample": sample, "force_n": force, "s_m": s_meas,
                                              "s_cmd_m": self._s_cmd, "z_m": float(here[2]), "phase": self._phase}, t)

    def _descent(self, t, q_meas, effort) -> TouchCommand:
        np, spec, tab = self._np, self.spec, self._table
        dt = self._dt
        lapsed = t < self._lapse_until
        s_meas, here = tab.locate(q_meas, self._s_cmd)
        if effort is None:      # the first tick of a touch: no reading judged yet
            q, ff, _, _ = tab.at(self._s_cmd)
            return self._command(q, ff, "descend")
        # WHY the feed-forward actually sent, not a model at the measured pose (the owner's review): the PD answers what
        # was sent, and the safety trip judges the same gap
        sent = self._sent_ff if self._sent_ff is not None else tab.at(self._s_cmd)[1]
        residual = {j: float(effort[i]) - float(sent[i]) for j, i in zip(self.watch, self._wi)}
        tared_now = False
        speed_now = math.inf
        if self._phase == "descend":
            moved = s_meas - self._s_from >= spec.tare_after_m
            self._s_hist.append((t, s_meas))
            t5, s5 = self._s_hist[0]
            speed_now = (s_meas - s5) / (t - t5) if t > t5 else math.inf
            # WHY break away slowly and with a small lead (the owner's review: 20 mm of lead at 20 mm/s is ~18 N if the
            # tool is blocked at the start): until the tool moves, the command creeps at breakaway_speed_m_s and leads by
            # at most the breakaway bound
            # under the max_force_n / k ceiling every bound is relative to the free-air lead (the module's WHY): friction and the model's gap take that
            # lead, the surface only what is added to it. Before this sample's tare: the last tare's lead, else the start's
            # hold lead; once tared: this descent's own
            free = self._free_lead if self._lead_free is None else self._lead_free
            if moved or self._broke:
                self._broke = True
                rate = self._speed
            else:
                rate = max(self._speed, spec.breakaway_speed_m_s)
            cap = lead_bound(spec, free, tared=self._lead_free is not None, broke=self._broke)
            self._s_cmd = min(self._s_cmd + rate * dt, s_meas + cap, float(tab.s[-1]))
            settled_now = moved and speed_now <= 1.5 * self._speed and not lapsed
            self._settled = self._settled or settled_now
            # A RUNNING tare (the cogging twin at the runner's gains, 2026-12-01): over a 20 mm descent the J2 residual
            # drifted ~0.6 N.m (the gravity model's gap and the JMC ripple along the path), and a repeat's friction state
            # after a retract differs from the first descent's by ~0.5 N.m, so neither a tare taken once at the top nor
            # one reused from the last sample holds. The baseline is the median residual over [t - gap - tare_s, t - gap]
            # of the exchanges where the tool moved steadily (broken away, at speed, not stalled). A stiff contact stalls
            # the tool, which freezes it; a soft one is held back by the drift cap below.
            stalled_now = spec.stall_fraction is not None and speed_now < spec.stall_fraction * self._speed
            if self._settled and not lapsed and not stalled_now:
                self._pool.append((t, dict(residual), self._s_cmd - s_meas))
                tared_now = True
            while self._pool and self._pool[0][0] < t - spec.tare_gap_s - spec.tare_s - 1.0:
                self._pool.popleft()
            window = [row for row in self._pool if t - spec.tare_gap_s - spec.tare_s <= row[0] <= t - spec.tare_gap_s]
            if len(window) >= max(5, int(0.5 * spec.tare_s / max(dt, 1e-3))):
                fresh = {j: _median([row[1][j] for row in window]) for j in self.watch}
                if self._baseline is None:
                    self._baseline = fresh
                else:
                    # WHY a drift cap: a surface softer than the servo loads the drives slowly while the tool still moves,
                    # and an unbounded running tare would follow that ramp forever (no trip); the path's own drift is
                    # ~0.04 N.m per mm (J2, twin), a press on a soft belt 0.07-0.2 N.m per mm
                    step = spec.tare_drift_nm_per_m * abs(s_meas - self._s_baseline)
                    self._baseline = {j: self._baseline[j] + max(-step, min(step, fresh[j] - self._baseline[j]))
                                      for j in self.watch}
                self._s_baseline = s_meas
                self._lead_free = self._free_lead = min(spec.lead("leg"), _median([row[2] for row in window]))
                if not self._tared_emitted:
                    self._tared_emitted = True
                    self._emit("tared", t, baseline_nm=dict(self._baseline), s_m=s_meas, lead_free_m=self._lead_free)
        base = self._baseline or dict(residual)
        delta = {j: residual[j] - base[j] for j in self.watch}
        self._recent.append(delta)
        recent = list(self._recent)[-max(1, spec.filter_ticks):]
        smooth = {j: sum(d[j] for d in recent) / len(recent) for j in self.watch}
        self._last_smooth = smooth
        _, _, _, J = tab.at(s_meas)
        force = _force_from(J[:, self._wi], [delta[j] for j in self.watch], [-v for v in self._dir])
        if self._phase == "descend":
            # WHY only once broken away downward: after a retract the friction pushes the other way until the tool moves
            # down again, and a reused tare taken going down would read that as a press
            judged = spec.measure and self._baseline is not None and not lapsed and self._broke
            # the stall-gated line: a contact stops the tool while the command runs on; the ripple never does
            stalled = spec.stall_fraction is None or speed_now < spec.stall_fraction * self._speed
            over = judged and stalled and any(abs(smooth[j]) > spec.stop_residual_nm[j] for j in self.watch)
            # the ungated line, above the ripple's peak-to-peak: a surface softer than the servo never stalls the tool
            over_ungated = judged and spec.ungated_stop_nm is not None and any(
                abs(smooth[j]) > spec.ungated_stop_nm[j] for j in self.watch)
            self._over = self._over + 1 if over else 0
            self._over_ungated = self._over_ungated + 1 if over_ungated else 0
            # the press timeout ([ba1256], 2026-12-01: "capped short, default 5 s, then lift and abort"): the clock runs
            # while the drives are pressing without a trip - the tool stalled, or the command held at its lead bound - so
            # a touch that cannot read (a start already on the surface, a surface the lines never see) lifts after
            # press_timeout_s instead of holding its bounded push for the whole sample
            # (at the lead bound counts only before breakaway - a tool blocked from the start; once moving, a command at
            # its bound is friction's lead, not a press: seed 4 at kp x5 in the twin rode it in free air for 5 s)
            pressing = (spec.stall_fraction is not None and speed_now < spec.stall_fraction * self._speed) or (
                not self._broke and self._s_cmd - s_meas >= cap - 1e-5)
            self._press_since = (self._press_since if self._press_since is not None else t) if pressing else None
            stop = ("force" if max(self._over, self._over_ungated) >= spec.dwell_ticks
                    else "travel" if s_meas >= spec.max_travel_m
                    else "press_timeout" if (self._press_since is not None and t - self._press_since >= spec.press_timeout_s)
                    else "timeout" if t - self._t_sample > spec.sample_timeout_s else None)
            if stop is not None:
                # WHY trip_index only for a force stop (the viewer lane): a timeout or a miss has a stop, not a trip
                self._stopped_by = stop
                self._stop_index = len(self._trace["t_s"])
                self._trip_index = self._stop_index if stop == "force" else None
                self._hold_q = q_meas.copy()
                self._hold_ff = tab.at(s_meas)[1]
                self._s_cmd = s_meas          # WHY: every later move starts from the measured tool, never the command
                self._phase, self._t_stop = "hold", t
                line = "ungated" if self._over_ungated >= spec.dwell_ticks else "stall-gated"
                self._emit("trip", t, stopped_by=stop, line=line if stop == "force" else None, delta_nm=dict(delta),
                           force_n=force, s_m=s_meas)
        if self._phase == "descend":
            q_cmd, ff, _, _ = tab.at(self._s_cmd)
        elif self._phase == "hold":
            q_cmd, ff = self._hold_q, self._hold_ff
        else:   # retract: the command backs off at lift speed until the MEASURED tool is at the retract point, never
            # leading it by more than the leg bound
            # (the command may go above the retract point by up to the leg bound: friction keeps the tool that far behind)
            if s_meas > self._retract_to and self._leg_ok(effort):
                self._s_cmd = max(float(tab.s[0]), self._s_cmd - spec.lift_speed_m_s * dt)
            q_cmd, ff, _, _ = tab.at(self._s_cmd)
        if self._phase in ("descend", "hold"):
            self._record(t, s_meas, here, q_meas, q_cmd, effort, residual, delta, force, tared_now)
        if (self._phase == "hold" and spec.capture_hold_s > 0 and self._stopped_by == "force"
                and not self._captured and t - self._t_stop >= spec.stop_hold_s):
            self._captured = True
            self._emit("capture", t, hold_s=spec.capture_hold_s, sample=len(self._samples))
        if self._phase == "hold" and t - self._t_stop >= spec.stop_hold_s + (
                spec.capture_hold_s if self._stopped_by == "force" else 0.0):
            self._close_sample(t, self._stopped_by)
            if self._decide_next(t):
                self._phase = "retract"
                self._t_retract = t
                self._s_cmd = s_meas
            else:
                self._finish_touch(t, s_meas)
                return self._command(self._hold_q, self._hold_ff, "hold")
        if self._phase == "retract" and (s_meas <= self._retract_to or t - self._t_retract > spec.sample_timeout_s):
            self._begin_sample(t, s_meas)
            self._s_cmd = s_meas      # the next descent's command starts at the tool, not above it
        return self._command(q_cmd, ff, self._phase)

    def _close_sample(self, t, stopped_by) -> None:
        np = self._np
        tr = {k: np.asarray(v, bool if k == "tared" else float) for k, v in self._trace.items()}
        tr["stopped_by"] = stopped_by
        tr["trip_index"] = self._trip_index
        tr["stop_index"] = self._stop_index if self._stop_index is not None else self._trip_index
        tr["start_xyz_m"] = list(self._start)
        tr["watch"] = list(self.watch)
        tr["joint_names"] = list(self.joint_names)
        tr["speed_m_s"] = self._speed
        contact = None
        tr["contact_sigma_m"] = tr["contact_stiffness_n_m"] = None
        if stopped_by == "force":
            try:
                contact, tr["contact_sigma_m"], tr["contact_stiffness_n_m"] = contact_travel(tr, with_sigma=True)
            except RuntimeError as error:
                self._emit("no_contact", t, reason=str(error))
        tr["contact_s_m"] = contact
        tr["trip_s_m"] = None if self._trip_index is None or not len(tr["s_m"]) else float(tr["s_m"][self._trip_index])
        tr["contact_index"] = (None if contact is None or len(tr["s_m"]) == 0
                               else int(np.argmin(np.abs(tr["s_m"][: self._trip_index + 1] - contact))))
        self._samples.append(tr)
        if contact is not None:
            self._contacts.append(contact)
        self._emit("sample_done", t, sample=len(self._samples) - 1, stopped_by=stopped_by, contact_s_m=contact,
                   stiffness_n_m=tr["contact_stiffness_n_m"])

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

    def _finish_touch(self, t, s_meas) -> None:
        spec, touch = self.spec, self._touch
        contacts = self._contacts
        good = len(contacts) >= 1 and self.safety_tripped is None
        contact = _median(contacts) if good else None
        spread = (max(contacts) - min(contacts)) if len(contacts) > 1 else (0.0 if contacts else None)
        stopped = self._samples[-1]["stopped_by"] if self._samples else "safety"
        stiff = [s["contact_stiffness_n_m"] for s in self._samples if s.get("contact_stiffness_n_m") is not None]
        # the joints at THIS touch's contact: the last sample that read one, interpolated at the touch's contact (the median)
        # on its measured travel (contact_joints' WHY); None only for a touch with no contact
        read = [s for s in self._samples if s.get("contact_s_m") is not None]
        contact_q = (contact_joints(read[-1], contact, self.joint_names) if contact is not None and read else None)
        self.calls.append({"i": len(self.calls), "name": touch.name, "surface": touch.surface,
                           "start_xyz_m": list(self._start), "direction": list(self._dir), "speed_m_s": spec.speed_m_s,
                           "stop_residual_nm": dict(spec.stop_residual_nm), "stop_force_n": float("nan"),
                           "max_travel_m": spec.max_travel_m, "retract_m": spec.retract_m, "samples": len(contacts),
                           "contact_s_m": contact, "spread_m": spread, "retries": self._retries,
                           "contact_stiffness_n_m": _median(stiff) if stiff else None,
                           "contact_q_rad": contact_q,
                           "out": {"stopped_by": stopped, "traces": list(self._samples)}})
        self._emit("touch_done", t, contact_s_m=contact, spread_m=spread, samples=len(contacts))
        if stopped == "press_timeout" and spec.abort_on_press_timeout and self._queue:
            self._emit("abort", t, reason="press_timeout", skipped=[q.name for q in self._queue])
            self._queue.clear()       # lift from the measured travel, then done
        if not self.done:
            # WHY from the MEASURED travel (the owner's review: a lift from the last command sat 6.4 mm below the tool and
            # pressed the belt again, ~6 N on the rig)
            self._s_cmd = float(s_meas)
            self._lift_to = float(self._table.s[0])
            self._t_lift = t
            self._phase = "lift"


def run_touch_off(hw, rd, spec: TouchOffSpec, *, effort_filter: Callable[[Sequence[float]], Sequence[float]] | None = None,
                  log=None, event=None, max_s: float = 600.0, on_tick=None, controller=None) -> TouchOffController:
    """Run a spec on anything with read() -> ServoState, write(ServoCommand) and joint_names (the robot_msgs hardware
    interface of a twin or a deployment). `effort_filter(effort)` stands in for what the bus delivers (a twin harness
    adds the measured torque noise and the one-exchange lag here). A safety trip's command (the measured pose) is sent
    once; the caller's runner then follows."""
    import numpy as np
    from robot_msgs.control import ServoCommand

    names = tuple(hw.joint_names)
    controller = controller or TouchOffController(rd, spec, names, log=log, event=event)
    state = hw.read()
    t0 = float(state.header.stamp)
    command = None
    while True:
        effort = np.asarray(state.effort, float)
        if effort_filter is not None:
            effort = np.asarray(effort_filter(effort), float)
        t = float(state.header.stamp) - t0
        new = controller.step(t, dict(zip(names, state.position)), dict(zip(names, effort)))
        command = new or command
        if on_tick is not None:
            on_tick(t, state, controller)
        if command is None or t > max_s or (controller.done and not (new is not None and new.follow)):
            break
        hw.write(ServoCommand(name=names, position=np.array([command.position[j] for j in names]),
                              feedforward_effort=np.array([command.feedforward[j] for j in names])))
        if command.follow:
            break
        state = hw.read()
    return controller


__all__ = ["SPEC_SCHEMA", "SafetyTrip", "Touch", "TouchCommand", "TouchOffController", "TouchOffSpec", "contact_joints",
           "contact_travel", "normal_force", "run_touch_off"]
