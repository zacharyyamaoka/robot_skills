"""Follow a surface at a set force and name a surface step where it ends: a pure description (FollowSurfaceSpec) run by
one driver (FollowSurface) on robot_controllers' force admittance controller.

    controller = CartesianAdmittanceController(None, CartesianAdmittanceConfig(kinematics=..., feedforward=...))
    skill = FollowSurface(FollowSurfaceSpec(start_xyz_m=..., end_xyz_m=..., normal=(0, 0, 1)), controller)
    while skill.status == "running":           # one call per bus exchange
        skill.observe_wrench(ft_reading)       # the tool's external wrench, tool frame, raw
        command, _ = skill.tick(joint_state, dt)
    skill.events                                # surface_contact, surface_step (edge, surface height), path_end, ...

Zach, 2026-12-01: *"drag your hand along the surface like a spring"*, keep a set normal force rather than a position,
and *"surface step detection"*: smooth surface is fine, a step (it ends, or drops away: a jump in height and a loss of
force) is a named event after which it stops chasing the surface down. Then, the same day: *"the impedance/admittance
force controller is a separate, general thing many tasks can use; follow surface is one particular skill that uses it"*
- so the law is robot_controllers' `force_admittance_controller`, and this skill owns everything about surfaces: the
approach, the landing, the slide, the surface model, the step, the bounded drop, the optional re-check.

The skill, phase by phase (`PHASES`):

- **tare**: hold the start pose (lifted `approach_height_m` off the surface along the normal) while the controller tares
  the F/T.
- **approach**: position-controlled along -normal at `approach_speed_m_s` until the force along the normal passes
  `contact_force_n` (`surface_contact`).
- **follow**: the path from start to end in time (minimum-jerk at `speed_m_s`), force `force_n` along the normal, the
  surface model's slope fed forward, never commanded below the fitted surface minus `max_drop_m` (WHY: "stops chasing the
  surface downward", bounded even before the step is named). Contact lost -> the admittance moves in at its clip (the
  search speed). Every tick feeds `SurfaceStepDetector`.
- **step**: `surface_step` with the edge; then hold: stop sliding, lift to `retract_m` above the last surface height.
- **re-check** (`recheck=True`, off by default; Zach: "back up over that area and re-traverse it slower"): after the first
  step, lift, go back `recheck_backup_m` before the named edge, land again and slide over it at
  `speed_m_s * recheck_speed_fraction`; the second step's edge is the answer (the first is kept in `events`).

The normal comes from the plane (`normal`), or with `normal_source="force"` it is refined in contact from the measured
force with its component along the travel (friction) removed, starting from `normal` as the approach direction.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import numpy as np
from robot_msgs.sensor import JointState

PHASES: tuple[str, ...] = ("tare", "approach", "follow", "step_hold", "end_hold", "abort_hold", "recheck_lift",
                           "recheck_back", "recheck_approach", "recheck_follow")
PHASE_CODE = {name: index for index, name in enumerate(PHASES)}


@dataclass(frozen=True)
class SurfaceEvent:
    """A named event: `surface_contact`, `surface_step` (kind `down` or `up`), `path_end`, `force_limit`,
    `recheck_no_step`. `time_s` is the skill's time (the sum of dt since construction)."""

    name: str
    time_s: float
    payload: dict[str, Any] = field(default_factory=dict)


# ── the step detector (pure numpy; also usable alone on a recorded trace) ───────────────────────────────────────


@dataclass(frozen=True)
class StepDetectorConfig:
    force_n: float = 10.0  # N: the set normal force the trace is pressed at
    window_m: float = 0.03  # m: travel over which the running surface line is fitted
    min_points: int = 15  # good-contact samples needed before the fit is trusted
    step_tolerance_m: float = 0.003  # m: height off the fitted surface that counts as a step (with the force condition)
    loss_fraction: float = 0.3  # force below this fraction of the set force counts as lost contact
    rise_fraction: float = 2.5  # force above this fraction of the set force counts as a step up
    good_band: tuple[float, float] = (0.5, 2.0)  # force band (of the set force) a sample must be in to enter the fit
    debounce_s: float = 0.01  # s: how long both conditions must hold before the step is named
    tip_extent_m: float = 0.0  # m: the tool's contact half-length along the travel (edge = last good contact + this)


class SurfaceStepDetector:
    """A running surface model along one travel coordinate s, and the step rule.

    Model: least-squares line h = a + b·s of the contact height over the last `window_m` of travel, good-contact samples
    only; a level (b = 0) until the window spans half its length. Step down: force < loss_fraction·f_set AND
    h < line - tolerance, for debounce_s. Step up: force > rise_fraction·f_set AND h > line + tolerance. The edge is
    the last good contact's s (+ tip_extent_m). `update(t, s, h, f)` returns the event once."""

    def __init__(self, config: StepDetectorConfig | None = None) -> None:
        self.config = config or StepDetectorConfig()
        self._window: deque[tuple[float, float]] = deque()
        self._sums = np.zeros(5)  # n, Σs, Σh, Σs², Σsh
        self._since: float | None = None
        self._last_good: tuple[float, float, float] | None = None  # (t, s, h)
        self.event: SurfaceEvent | None = None
        self.last_residual_m = math.nan

    def rearm(self) -> None:
        """Name the next step too, keeping the surface line (a re-check slides over the same surface again)."""
        self.event = None
        self._since = None

    def fit(self) -> tuple[float, float] | None:
        n, ss, sh, sss, ssh = self._sums
        if n < self.config.min_points:
            return None
        spread = abs(self._window[-1][0] - self._window[0][0])
        # WHY a level until the window spans half its length: a slope fitted over a few mm (the landing) is noise,
        # and fed forward it drove the tool into the surface at 2x the set force (measured 2026-12-01)
        if spread < 0.5 * self.config.window_m:
            return float(sh / n), 0.0
        slope = (n * ssh - ss * sh) / (n * sss - ss * ss)
        return float((sh - slope * ss) / n), float(slope)

    def predict(self, s: float) -> float | None:
        line = self.fit()
        return None if line is None else line[0] + line[1] * s

    @property
    def slope(self) -> float:
        line = self.fit()
        return 0.0 if line is None else line[1]

    def _add(self, s: float, h: float) -> None:
        self._window.append((s, h))
        self._sums += (1.0, s, h, s * s, s * h)
        while self._window and abs(s - self._window[0][0]) > self.config.window_m:
            old_s, old_h = self._window.popleft()
            self._sums -= (1.0, old_s, old_h, old_s * old_s, old_s * old_h)

    def update(self, t: float, s: float, h: float, f: float) -> SurfaceEvent | None:
        if self.event is not None:
            return None
        c = self.config
        predicted = self.predict(s)
        good = c.good_band[0] * c.force_n <= f <= c.good_band[1] * c.force_n
        self.last_residual_m = math.nan if predicted is None else h - predicted
        kind = None
        if predicted is not None:
            residual = h - predicted
            if f < c.loss_fraction * c.force_n and residual < -c.step_tolerance_m:
                kind = "down"
            elif f > c.rise_fraction * c.force_n and residual > c.step_tolerance_m:
                kind = "up"
        if kind is None:
            self._since = None
            if good:
                self._add(s, h)
                self._last_good = (t, s, h)
            return None
        if self._since is None:
            self._since = t
        if t - self._since + 1e-12 < c.debounce_s:
            return None
        last_t, last_s, last_h = self._last_good if self._last_good is not None else (t, s, h)
        direction = 1.0 if s >= last_s else -1.0
        surface_h = self.predict(last_s)
        surface_h = last_h if surface_h is None else surface_h
        self.event = SurfaceEvent("surface_step", t, {
            "kind": kind,
            # WHY the last good contact plus the tip's half-length: with the tool held level, contact is lost when the
            # trailing edge of its pad leaves the surface (or the leading edge meets a wall)
            "edge_s_m": last_s + direction * c.tip_extent_m, "last_contact_s_m": last_s, "last_contact_t_s": last_t,
            "surface_height_m": float(surface_h), "height_jump_m": float(h - surface_h), "detected_s_m": s,
            "force_n": f})
        return self.event


# ── the spec and the driver ──────────────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class FollowSurfaceSpec:
    """A pure description of one surface follow. Points are on the surface (contact points), world frame, m; `normal`
    points out of the surface. `tool_rotation` (3×3 rows) defaults to z into the surface and x along the travel."""

    start_xyz_m: tuple[float, float, float]
    end_xyz_m: tuple[float, float, float]
    normal: tuple[float, float, float] = (0.0, 0.0, 1.0)
    normal_source: Literal["spec", "force"] = "spec"
    tool_rotation: tuple[tuple[float, ...], ...] | None = None
    force_n: float = 10.0
    speed_m_s: float = 0.05
    approach_height_m: float = 0.02
    approach_speed_m_s: float = 0.02
    contact_force_n: float = 3.0
    search_speed_m_s: float = 0.01
    max_drop_m: float = 0.006
    retract_m: float = 0.01
    max_slope: float = 0.3
    lift_speed_m_s: float = 0.03
    detector: StepDetectorConfig = StepDetectorConfig()
    recheck: bool = False
    recheck_backup_m: float = 0.03
    recheck_speed_fraction: float = 0.25

    def __post_init__(self) -> None:
        n = np.asarray(self.normal, float)
        if n.shape != (3,) or np.linalg.norm(n) < 1e-9:
            raise ValueError(f"normal must be a non-zero 3-vector, got {self.normal!r}")
        object.__setattr__(self, "normal", tuple(float(v) for v in n / np.linalg.norm(n)))
        if self.detector.force_n != self.force_n:
            object.__setattr__(self, "detector", replace(self.detector, force_n=float(self.force_n)))
        if not 0.0 < self.recheck_speed_fraction <= 1.0:
            raise ValueError("recheck_speed_fraction must be in (0, 1]")
        if self.normal_source not in ("spec", "force"):
            raise ValueError("normal_source is 'spec' or 'force'")

    @property
    def n(self) -> np.ndarray:
        return np.asarray(self.normal, float)

    @property
    def travel(self) -> np.ndarray:
        d = np.asarray(self.end_xyz_m, float) - np.asarray(self.start_xyz_m, float)
        d = d - self.n * float(self.n @ d)
        return d / np.linalg.norm(d)

    @property
    def length_m(self) -> float:
        return float((np.asarray(self.end_xyz_m, float) - np.asarray(self.start_xyz_m, float)) @ self.travel)

    def rotation(self) -> np.ndarray:
        if self.tool_rotation is not None:
            return np.asarray(self.tool_rotation, float)
        x, z = self.travel, -self.n
        return np.column_stack([x, np.cross(z, x), z])


def _min_jerk(s0: float, s1: float, speed: float) -> tuple[float, Any]:
    duration = max(abs(s1 - s0) / speed, 0.05)

    def sample(t: float) -> tuple[float, float]:
        w = min(max(t / duration, 0.0), 1.0)
        blend = 10 * w**3 - 15 * w**4 + 6 * w**5
        rate = (30 * w**2 - 60 * w**3 + 30 * w**4) / duration if 0.0 < w < 1.0 else 0.0
        return s0 + blend * (s1 - s0), rate * (s1 - s0)

    return duration, sample


class FollowSurface:
    """Runs a FollowSurfaceSpec on a force admittance controller (robot_controllers `CartesianAdmittanceController`,
    built without a trajectory and with the arm's kinematics). The driver protocol of the bench and of a deployment's
    loop: `observe_wrench`, `tick(state, dt) -> (ServoCommand, {})`, `status`, `message`, `events`, `diagnostics()`."""

    def __init__(self, spec: FollowSurfaceSpec, controller: Any) -> None:
        # WHY the controller passed in and not built here: the deployment owns the arm's models (kinematics, gravity)
        self.spec = spec
        self.controller = controller
        self.status = "running"
        self.message = ""
        self.phase = "tare"
        self.events: list[SurfaceEvent] = []
        self.detector = SurfaceStepDetector(spec.detector)
        self._time = 0.0
        self._n = spec.n.copy()
        self._u = spec.travel
        self._p0 = np.asarray(spec.start_xyz_m, float)
        self._rotation = spec.rotation()
        self._lifted0 = self._p0 + self._n * spec.approach_height_m
        self._clock = 0.0
        self._leg: tuple[float, Any] | None = None  # (duration, sample) of the current slide
        self._approach_from: np.ndarray | None = None
        self._hold: np.ndarray | None = None
        self._move: tuple[np.ndarray, np.ndarray] | None = None  # (from, to) of a position move
        self._first_step: SurfaceEvent | None = None
        self._last: dict[str, float] = {}

    # ── the driver protocol ──
    def observe_wrench(self, wrench: Any) -> None:
        self.controller.observe_wrench(wrench)

    def diagnostics(self) -> dict[str, float | str]:
        return {**self._last, "phase_name": self.phase, "status_message": self.message}

    def _event(self, name: str, **payload: Any) -> SurfaceEvent:
        event = SurfaceEvent(name, self._time, dict(payload))
        self.events.append(event)
        return event

    def _point(self, s: float, h: float) -> np.ndarray:
        """The world point at travel s and height h (both along the spec's frame through start)."""
        return self._p0 + self._u * s + self._n * (h - float(self._n @ self._p0))

    def _position_move(self, target: np.ndarray, speed: float, state: Any, dt: float, done_phase: str | None):
        """A straight position-controlled move toward `target`; returns the setpoint and whether it arrived."""
        from robot_controllers.controllers.cartesian_admittance import AdmittanceSetpoint

        if self._move is None or not np.allclose(self._move[1], target):
            p_now, _ = self.controller.tool_pose(np.asarray(state.position, float))
            self._move = (p_now, target.copy())
            self._clock = 0.0
        start, end = self._move
        distance = float(np.linalg.norm(end - start))
        duration = max(distance / speed, 0.05)
        w = min(self._clock / duration, 1.0)
        position = start + (end - start) * w
        velocity = (end - start) / duration if w < 1.0 else np.zeros(3)
        return AdmittanceSetpoint(position, velocity, self._rotation), w >= 1.0

    def tick(self, state: JointState, dt: float):
        from robot_controllers.controllers.cartesian_admittance import AdmittanceSetpoint

        spec, ctrl = self.spec, self.controller
        self._time += dt
        self._clock += dt
        q = np.asarray(state.position, float)
        p, _ = ctrl.tool_pose(q)
        n = self._n
        force = ctrl.force_along(n)
        h = float(n @ p)
        s = float(self._u @ (p - self._p0))
        if ctrl.status == "aborted" and self.phase not in ("abort_hold",):
            self._event("force_limit", force_n=force, height_m=h)
            self._hold = p + n * spec.retract_m
            self.phase, self.status = "abort_hold", "aborted"
            self.message = ctrl.message
        setpoint = None
        if self.phase == "tare":
            setpoint = AdmittanceSetpoint(self._lifted0, np.zeros(3), self._rotation)
            if ctrl.tared:
                self.phase, self._clock = "approach", 0.0
                self._approach_from = self._lifted0
        elif self.phase in ("approach", "recheck_approach"):
            distance = spec.approach_height_m + 0.03  # WHY a guard: a missing surface stops 30 mm past where it should be
            setpoint = AdmittanceSetpoint(self._approach_from - n * min(spec.approach_speed_m_s * self._clock, distance),
                                          -n * spec.approach_speed_m_s, self._rotation)
            if force >= spec.contact_force_n:
                self._event("surface_contact", height_m=h, force_n=force, s_m=s)
                slow = spec.recheck_speed_fraction if self.phase == "recheck_approach" else 1.0
                end_s = spec.length_m
                self._leg = _min_jerk(s, end_s, spec.speed_m_s * slow)
                self.phase = "recheck_follow" if self.phase == "recheck_approach" else "follow"
                self._clock = 0.0
                setpoint = None
            elif spec.approach_speed_m_s * self._clock > distance:
                self._event("no_surface", height_m=h)
                self._hold, self.phase, self.status = self._approach_from.copy(), "end_hold", "done"
                self.message = "no surface within the approach guard"
        if self.phase in ("follow", "recheck_follow"):
            duration, sample = self._leg
            s_ref, v_ref = sample(self._clock)
            if spec.normal_source == "force" and force > 0.5 * spec.force_n:
                world = ctrl.world_force
                lateral = world - self._u * float(self._u @ world)  # WHY drop the travel component: that is friction
                if np.linalg.norm(lateral) > 1e-6:
                    estimate = lateral / np.linalg.norm(lateral)
                    self._n = n = (n + 0.02 * (estimate - n)) / np.linalg.norm(n + 0.02 * (estimate - n))
                    self._u = self._u - n * float(n @ self._u)
                    self._u /= np.linalg.norm(self._u)
            event = self.detector.update(self._time, s, h, force)
            slope = min(max(self.detector.slope, -spec.max_slope), spec.max_slope)
            surface = self.detector.predict(s)
            floor = None if surface is None else surface - spec.max_drop_m
            target = self._point(s_ref, h)
            velocity = self._u * v_ref + n * slope * v_ref
            setpoint = AdmittanceSetpoint(target, velocity, self._rotation, axis=n, force_n=spec.force_n,
                                          floor_m=floor, max_approach_speed_m_s=spec.search_speed_m_s)
            if event is not None:
                pl = event.payload
                pl["edge_xyz_m"] = tuple(float(v) for v in self._point(pl["edge_s_m"], pl["surface_height_m"]))
                pl["recheck"] = self.phase == "recheck_follow"
                self.events.append(event)
                if spec.recheck and self.phase == "follow":
                    self._first_step = event
                    self.phase, self._clock = "recheck_lift", 0.0
                    self._hold = self._point(s, pl["surface_height_m"] + spec.retract_m)
                else:
                    self._finish_step(event, s)
                setpoint = None
            elif self._clock >= duration:
                if self.phase == "recheck_follow":
                    self._event("recheck_no_step", s_m=s)
                    self.message = "the re-check slid past without a step; keeping the first edge"
                else:
                    self._event("path_end", height_m=h, s_m=s)
                    self.message = "path ended; lifted and holding"
                self._hold, self.phase, self.status = p + n * spec.retract_m, "end_hold", "done"
                setpoint = None
        if self.phase == "recheck_lift":
            setpoint, arrived = self._position_move(self._hold, spec.lift_speed_m_s, state, dt, None)
            if arrived:
                edge = self._first_step.payload
                back = edge["edge_s_m"] - spec.recheck_backup_m
                self._hold = self._point(back, edge["surface_height_m"] + spec.approach_height_m)
                self.phase, self._move = "recheck_back", None
        elif self.phase == "recheck_back":
            setpoint, arrived = self._position_move(self._hold, spec.speed_m_s, state, dt, None)
            if arrived:
                self.detector.rearm()
                self._approach_from = self._hold.copy()
                self.phase, self._clock, self._move = "recheck_approach", 0.0, None
        if self.phase in ("step_hold", "end_hold", "abort_hold") and setpoint is None:
            setpoint, _ = self._position_move(self._hold, spec.lift_speed_m_s, state, dt, None)
        if setpoint is None:  # a phase just changed: hold where the reference is this tick
            setpoint = AdmittanceSetpoint(p, np.zeros(3), self._rotation)
        command, _ = ctrl.command(state, dt, setpoint)
        fit = self.detector.predict(s)
        self._last = {"phase": float(PHASE_CODE[self.phase]), "force_n": force, "height_m": h, "s_m": s,
                      "surface_fit_m": math.nan if fit is None else fit, "residual_m": self.detector.last_residual_m,
                      "slope": self.detector.slope}
        return command, {}

    def _finish_step(self, event: SurfaceEvent, s: float) -> None:
        pl = event.payload
        self._hold = self._point(s, pl["surface_height_m"] + self.spec.retract_m)
        self.phase, self.status = "step_hold", "done"
        self._move = None
        self.message = (f"surface step ({pl['kind']}) at s = {pl['edge_s_m'] * 1e3:.1f} mm"
                        + (" (re-checked)" if pl.get("recheck") else "")
                        + f"; holding {self.spec.retract_m * 1e3:.0f} mm above the last surface")

    @property
    def edge(self) -> SurfaceEvent | None:
        """The answer: the last surface_step (the re-check's when there was one)."""
        steps = [e for e in self.events if e.name == "surface_step"]
        return steps[-1] if steps else None


__all__ = ["PHASES", "SurfaceEvent", "StepDetectorConfig", "SurfaceStepDetector", "FollowSurfaceSpec", "FollowSurface"]
