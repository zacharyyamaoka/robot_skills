"""Where to stop the hand for hand-eye calibration: face-on stops over a workspace box (PlanHandEyeStops).

    plan = plan_hand_eye_stops(arm, mount, camera_pose, HandEyeWorkspace(...), intrinsics=camera_info)
    plan.stops        # joint NamedPose stops, each with how straight the marker faces the camera
    plan.unreached    # the grid points the arm cannot reach face-on, with the best facing it found there
    sequence = hand_eye_stop_sequence(description, plan, "overhead", park=ready)   # move, settle, capture; a belt look

WHY face-on (Zach, 2026-12-02): "we shouldn't have the hand down. The hand should be positioned so that the marker is
as visible as possible to the camera. Try to be straight on." With the hand straight down, marker #20 is edge-on to the
overhead camera (hand-eye box, analysis/residual-map-2026-12-02.md), so the stops near the belt gave no reading at all.
WHY a grid and random fill (same note): "a rectangular workspace that you want to cover at set points with the marker
on the hand set at an angle where it can see" plus "you can randomly sample". The grid covers the box Zach picks at
every height; the random stops fill between them and tilt the marker up to `random_tilt_deg` off straight-on, so the
marker is seen from more than one direction (that is what lets a fit tell the camera from the marker's mount).

The arm comes in as functions (the layer rule: robot_skills never imports an arm package): `HandEyeArm.tool_frames`
is base-from-tool for many joint rows at once (the tool is the link the marker is mounted on), `floor_points` the
points that must stay `claw_floor_m` over the belt (the claw), `problems` the deployment's own admission of a pose
(cell walls, self-collision, the arm hiding the marker). The solver is damped least squares on those functions alone:
the marker's centre on the target, its face along the line to the camera, the claw over the floor, the joints inside
their limits. A grid point no seed solves within `max_miss_m` and `max_facing_deg` is reported, never dropped quietly.

Moving between stops is checked too: each leg is the move the sequence commands (every joint at the same speed until
it arrives), sampled, and a leg that would take the claw under the floor gets a stop straight above its destination
first (kind "via", a face-on stop like the others).

Every stop is entered from ONE side per joint: the sequence first moves to the stop's `approach` (each joint
`APPROACH_RAD` short of the stop, on the arm's `approach_side`, default `APPROACH_SIDE`), then into the stop. WHY (lane
seed31, 2026-12-10): the setup-routines sim's seed 31 refused its hand-eye on "belt: felt minus seen belt3 +1.0 mm
(limit 1 mm)"; refitting its captures with the hidden truth handed back piece by piece showed the 3-arcmin backlash at
the stops was the cause (camera 0.66 mm off -> 0.08 mm when the backlash is known; the joint zeros barely mattered):
each stop was entered from whichever side the previous one lay, so each carried its own +-half-gap and the camera
absorbed their scatter. Entered one way (ISO 230-2's unidirectional approach) every stop sits in the same backlash
state, a constant offset the fit absorbs like a joint zero. An approach that would leave the joint limits or take the
claw under the floor is dropped for that stop (it is then entered directly, as before), never forced.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from robot_skills.skills.calibrate import hand_eye

SCHEMA = "hand-eye-stops/1"
POSITION_SIGMA_M = 0.002    # the solver's weight on the marker's centre: 2 mm
FACING_SIGMA = 0.02         # ... and on its face's direction (a unit-vector difference; 0.02 ~ 1.1 deg)
POINT_FIRST_FACING_SIGMA = 0.5  # the second try at a point no face-on pose reaches: the point first, facing as it can
FLOOR_SIGMA_M = 0.001
FLOOR_MARGIN_M = 0.003      # aim 3 mm over the floor so the solution keeps it
SOLVER_ITERATIONS = 60
SEEDS_PER_TARGET = 4
VIA_RAISE_M = (0.08, 0.16)  # a leg that would dip under the floor: try a face-on stop this far above its destination
# the one-way approach (module docstring): 0.5 deg is 10x the ruler's 3-arcmin gap, a few mm at the claw
APPROACH_RAD = math.radians(0.5)
# every joint enters every stop moving toward + (its gap taken up on that side). WHY + (lane seed31, 2026-12-10): on the
# setup-routines sim, seeds 7 11 23 31 37, the worst belt felt minus seen was 0.24-0.41 mm entered toward +, 0.46-0.80 mm
# toward -, 0.72-1.02 mm entered from either side as before; the camera 0.09-0.61 mm off (+) against 0.66-1.24 mm (before)
APPROACH_SIDE = 1.0
APPROACH_SHARES = (1.0, 0.5, 0.25)  # a stop too near a limit or the floor tries a shorter approach (0.125 deg: 2.5x the gap)


@dataclass(frozen=True)
class HandEyeWorkspace:
    """The box the stops cover, in the robot's base frame: x and y ranges, the marker's heights over the belt plane,
    the grid step, how many random stops fill it, and the belt the claw must keep `claw_floor_m` over.

    Defaults: the belt pick region of bam_fb_v2 (base x -490..-190 mm, y -70..+60 mm, the hand-eye box's
    analysis/belt-hover-poses.json) and the stock runner's belt floor (15 mm, so the same plan can fly on the real arm).
    """

    x_m: tuple[float, float] = (-0.490, -0.190)
    y_m: tuple[float, float] = (-0.070, 0.060)
    heights_m: tuple[float, ...] = (0.06, 0.12, 0.18)
    grid_step_m: float = 0.075
    random_stops: int = 10
    seed: int = 0
    belt_point_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    belt_normal_up: tuple[float, float, float] = (0.0, 0.0, 1.0)
    claw_floor_m: float = 0.015
    max_facing_deg: float = 40.0     # a stop's marker faces the camera at least this straight, or it is not a stop
    max_miss_m: float = 0.005        # ... and its centre lands this close to the point asked for
    random_tilt_deg: float = 30.0    # random stops tilt the marker up to this off straight-on
    margin_px: float = 20.0          # the marker's corners stay this far inside the camera's picture

    def to_dict(self) -> dict:
        return {key: list(value) if isinstance(value, tuple) else value for key, value in asdict(self).items()}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> HandEyeWorkspace:
        known = {name: data[name] for name in cls.__dataclass_fields__ if name in data}
        return cls(**{k: tuple(v) if isinstance(v, (list, tuple)) else v for k, v in known.items()})

    def normal(self) -> np.ndarray:
        n = np.asarray(self.belt_normal_up, float)
        return n / np.linalg.norm(n)

    def height(self, points) -> np.ndarray:
        """Height of base-frame point(s) over the belt plane, m."""
        return (np.asarray(points, float) - np.asarray(self.belt_point_m, float)) @ self.normal()

    def point(self, x: float, y: float, height: float) -> np.ndarray:
        """The base-frame point at (x, y) that sits `height` over the belt plane."""
        p0, n = np.asarray(self.belt_point_m, float), self.normal()
        z = p0[2] + (height - n[0] * (x - p0[0]) - n[1] * (y - p0[1])) / n[2]
        return np.array([x, y, z])

    def grid(self) -> list[tuple[str, np.ndarray]]:
        """The grid targets, highest layer first, each layer swept back and forth (a short path)."""
        def axis(span):
            count = max(1, round((span[1] - span[0]) / self.grid_step_m)) + 1
            return np.linspace(span[0], span[1], count)

        xs, ys = axis(self.x_m), axis(self.y_m)
        out = []
        for layer, height in enumerate(sorted(self.heights_m, reverse=True)):
            for row, y in enumerate(ys if layer % 2 == 0 else ys[::-1]):
                for x in (xs if row % 2 == 0 else xs[::-1]):
                    out.append((f"g{len(out):02d}", self.point(float(x), float(y), float(height))))
        return out


@dataclass(frozen=True)
class HandEyeArm:
    """What the planner needs from the robot, as functions (rows of joint positions in, arrays out).

    - `tool_frames(Q)`: (N, J) -> (N, 4, 4) base-from-tool, the tool being the link the marker is mounted on; NaN
      rows where the pose does not exist (a five-bar that cannot close).
    - `floor_points(Q)`: (N, J) -> (N, K, 3) base-frame points that must stay `claw_floor_m` over the belt.
    - `problems(q)`: (J,) -> list of reasons the deployment refuses this pose (cell, self-collision, the arm hiding the
      marker); empty when it is fine. Called on solutions only.
    - `seeds`: joint positions the solver starts from (READY, poses flown before).
    - `approach_side`: per joint, the side (+1 or -1) every stop is entered moving toward (module docstring); None: every
      joint `APPROACH_SIDE`. A deployment names it when its belt touches press with the gears the other way.
    """

    joint_names: tuple[str, ...]
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    tool_frames: Callable[[np.ndarray], np.ndarray]
    floor_points: Callable[[np.ndarray], np.ndarray] | None = None
    problems: Callable[[np.ndarray], Sequence[str]] | None = None
    seeds: tuple[tuple[float, ...], ...] = ()
    approach_side: tuple[float, ...] | None = None


@dataclass(frozen=True)
class HandEyeStop:
    """One stop: the joint pose, where the grid (or the random draw) asked for the marker, where the model puts it,
    how straight it faces the camera (0 deg = straight on), its height and the claw's lowest point over the belt."""

    name: str
    kind: str  # "grid", "random" or "via"
    target_m: tuple[float, float, float]
    pose: Any  # robot_msgs NamedPose
    marker_m: tuple[float, float, float]
    miss_mm: float
    facing_deg: float
    height_mm: float
    floor_mm: float
    pixel: tuple[float, float] | None = None  # the marker's centre in the camera's picture, through the prior camera
    approach: tuple[float, ...] | None = None  # joints flown just before the stop (one side per joint), None: direct

    def to_dict(self) -> dict:
        return {"name": self.name, "kind": self.kind, "target_m": list(self.target_m), "pose": self.pose.to_dict(),
                "marker_m": list(self.marker_m), "miss_mm": self.miss_mm, "facing_deg": self.facing_deg,
                "height_mm": self.height_mm, "floor_mm": self.floor_mm,
                "pixel": None if self.pixel is None else list(self.pixel),
                "approach": None if self.approach is None else list(self.approach)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> HandEyeStop:
        from robot_msgs.manipulation import NamedPose

        pose = data["pose"]  # a dict, or already the message (a skill leaf restores tagged messages on the board)
        return cls(name=data["name"], kind=data["kind"], target_m=tuple(data["target_m"]),
                   pose=pose if isinstance(pose, NamedPose) else NamedPose.from_dict(pose),
                   marker_m=tuple(data["marker_m"]), miss_mm=data["miss_mm"],
                   facing_deg=data["facing_deg"], height_mm=data["height_mm"], floor_mm=data["floor_mm"],
                   pixel=None if data.get("pixel") is None else tuple(data["pixel"]),
                   approach=None if data.get("approach") is None else tuple(float(v) for v in data["approach"]))


@dataclass(frozen=True)
class Unreached:
    """A point the arm could not reach face-on: why, and the straightest facing any solution reached there."""

    name: str
    kind: str
    target_m: tuple[float, float, float]
    best_facing_deg: float | None
    best_miss_mm: float | None
    why: str

    def to_dict(self) -> dict:
        return {**asdict(self), "target_m": list(self.target_m)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Unreached:
        return cls(**{**data, "target_m": tuple(data["target_m"])})


@dataclass(frozen=True)
class HandEyeStopPlan:
    """The stops in flying order, the points not reached, the box, and the camera position the stops face."""

    stops: tuple[HandEyeStop, ...]
    unreached: tuple[Unreached, ...]
    workspace: HandEyeWorkspace
    camera_m: tuple[float, float, float]
    marker_id: int = 20
    joint_names: tuple[str, ...] = ()

    def coverage(self) -> dict:
        grid = [s for s in self.stops if s.kind == "grid"]
        missed = [u for u in self.unreached if u.kind == "grid"]
        layers = {}
        for height in self.workspace.heights_m:
            def at(item):
                return abs(float(self.workspace.height(item.target_m)) - height) < 1e-6
            layers[f"{1e3 * height:g} mm"] = {"reached": sum(map(at, grid)), "asked": sum(map(at, grid)) +
                                              sum(map(at, missed))}
        facing = [s.facing_deg for s in self.stops]
        return {"grid_asked": len(grid) + len(missed), "grid_reached": len(grid), "layers": layers,
                "random": sum(s.kind == "random" for s in self.stops), "via": sum(s.kind == "via" for s in self.stops),
                "facing_deg_median": float(np.median(facing)) if facing else None,
                "facing_deg_worst": float(max(facing)) if facing else None}

    def to_dict(self) -> dict:
        return {"schema": SCHEMA, "stops": [s.to_dict() for s in self.stops],
                "unreached": [u.to_dict() for u in self.unreached], "workspace": self.workspace.to_dict(),
                "camera_m": list(self.camera_m), "marker_id": self.marker_id, "joint_names": list(self.joint_names),
                "coverage": self.coverage()}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> HandEyeStopPlan:
        return cls(stops=tuple(HandEyeStop.from_dict(s) for s in data["stops"]),
                   unreached=tuple(Unreached.from_dict(u) for u in data["unreached"]),
                   workspace=HandEyeWorkspace.from_dict(data["workspace"]), camera_m=tuple(data["camera_m"]),
                   marker_id=int(data.get("marker_id", 20)), joint_names=tuple(data.get("joint_names", ())))


# ------------------------------------------------------------------------------------------------ helpers


def matrix_of(value: Any) -> np.ndarray:
    """A 4x4 from a 4x4, a robot_msgs Pose / PoseStamped, a FiducialMount (its pose) or a dict of one."""
    if isinstance(value, Mapping):
        from robot_msgs import from_dict

        value = from_dict(value)
    for name in ("pose",):  # PoseStamped.pose, FiducialMount.pose
        inner = getattr(value, name, None)
        if inner is not None and hasattr(inner, "to_matrix"):
            value = inner
    if hasattr(value, "to_matrix"):
        return np.asarray(value.to_matrix(), float)
    out = np.asarray(value, float)
    if out.shape != (4, 4):
        raise ValueError(f"expected a 4x4 pose, got shape {out.shape}")
    return out


def mount_of(rd: Any, marker_id: int = 20) -> Any:
    """The hand marker's FiducialMount from the description's `fiducials` (the one with `marker_id`)."""
    for mount in getattr(rd, "fiducials", ()) or ():
        if int(mount.id) == int(marker_id):
            return mount
    raise ValueError(f"the description mounts no marker #{marker_id} on the arm")


def camera_prior_of(rd: Any, installed: Any = None) -> np.ndarray:
    """Where the camera is believed to be: the installed pose when there is one, else the description's prior (CAD)."""
    if installed is not None:
        return matrix_of(installed)
    prior = getattr(rd, "camera_prior", None)
    if prior is None:
        raise ValueError("no camera pose installed and the description gives no camera_prior")
    return matrix_of(prior)


def _rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * (k @ k)


def _facing_deg(marker: np.ndarray, camera_m: np.ndarray) -> float:
    to_camera = camera_m - marker[:3, 3]
    cosine = float(marker[:3, 2] @ to_camera / np.linalg.norm(to_camera))
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def _corners_px(marker: np.ndarray, camera: np.ndarray, k: np.ndarray, length: float) -> np.ndarray | None:
    from robot_msgs.fiducial import marker_object_points

    points = np.asarray(marker_object_points(length)) @ marker[:3, :3].T + marker[:3, 3]
    inverse = np.linalg.inv(camera)
    local = points @ inverse[:3, :3].T + inverse[:3, 3]
    if np.any(local[:, 2] <= 0.05):
        return None
    return local[:, :2] / local[:, 2:3] * np.array([k[0, 0], k[1, 1]]) + k[:2, 2]


class _Solver:
    """Damped least squares on the injected functions: centre on target, face along `view`, claw over the floor."""

    def __init__(self, arm: HandEyeArm, mount: np.ndarray, workspace: HandEyeWorkspace):
        self.arm, self.mount, self.workspace = arm, mount, workspace
        self.lower, self.upper = np.asarray(arm.lower, float), np.asarray(arm.upper, float)

    def markers(self, q: np.ndarray) -> np.ndarray:
        return np.asarray(self.arm.tool_frames(np.atleast_2d(q)), float) @ self.mount

    def floor(self, q: np.ndarray) -> np.ndarray:
        """Lowest floor point over the belt per row (inf with no floor points)."""
        if self.arm.floor_points is None:
            return np.full(len(np.atleast_2d(q)), np.inf)
        points = np.asarray(self.arm.floor_points(np.atleast_2d(q)), float)
        return self.workspace.height(points).min(axis=1)

    def residual(self, q: np.ndarray, target: np.ndarray, view: np.ndarray,
                 facing_sigma: float = FACING_SIGMA) -> np.ndarray:
        q = np.atleast_2d(q)
        marker = self.markers(q)
        parts = [(marker[:, :3, 3] - target) / POSITION_SIGMA_M, (marker[:, :3, 2] - view) / facing_sigma]
        if self.arm.floor_points is not None:
            short = self.workspace.claw_floor_m + FLOOR_MARGIN_M - self.floor(q)
            parts.append(np.maximum(short, 0.0)[:, None] / FLOOR_SIGMA_M)
        return np.concatenate(parts, axis=1)

    def solve(self, seed: np.ndarray, target: np.ndarray, view: np.ndarray,
              facing_sigma: float = FACING_SIGMA) -> tuple[np.ndarray, float]:
        q = np.clip(np.asarray(seed, float), self.lower, self.upper)
        r = self.residual(q, target, view, facing_sigma)[0]
        cost = float(r @ r) if np.all(np.isfinite(r)) else math.inf
        if not math.isfinite(cost):
            return q, cost
        damping = 1e-3
        eps = 1e-6
        joints = len(q)
        for _ in range(SOLVER_ITERATIONS):
            # forward differences, stepping inward at an upper limit
            steps = np.where(q + eps > self.upper, -eps, eps)
            rows = np.vstack([q, q + np.diag(steps)])
            residuals = self.residual(rows, target, view, facing_sigma)
            jacobian = ((residuals[1:] - residuals[0]) / steps[:, None]).T
            jacobian = np.where(np.isfinite(jacobian), jacobian, 0.0)
            gradient = jacobian.T @ r
            normal = jacobian.T @ jacobian
            improved = False
            for _ in range(8):
                step = np.linalg.solve(normal + damping * (np.diag(np.diag(normal)) + 1e-9 * np.eye(joints)), -gradient)
                candidate = np.clip(q + step, self.lower, self.upper)
                rc = self.residual(candidate, target, view, facing_sigma)[0]
                candidate_cost = float(rc @ rc) if np.all(np.isfinite(rc)) else math.inf
                if candidate_cost < cost:
                    improved = cost - candidate_cost > 1e-12 * max(cost, 1.0)
                    q, r, cost = candidate, rc, candidate_cost
                    damping = max(damping / 3.0, 1e-9)
                    break
                damping *= 4.0
            if not improved or cost < 1e-10:
                break
        return q, cost


def _leg(q0: np.ndarray, q1: np.ndarray, speeds: np.ndarray, samples: int = 24) -> np.ndarray:
    """The commanded move from q0 to q1: every joint at its own speed until it arrives (hand_eye's JointCommand.to)."""
    delta = q1 - q0
    duration = float(np.max(np.abs(delta) / speeds)) if np.any(delta) else 0.0
    t = np.linspace(0.0, duration, samples)[:, None]
    return q0 + np.sign(delta) * np.minimum(np.abs(delta), speeds * t)


def _speeds(joints: int, speed: float | Sequence[float]) -> np.ndarray:
    return np.broadcast_to(np.asarray(speed, float), (joints,)).astype(float)


# ------------------------------------------------------------------------------------------------ the planner


def plan_hand_eye_stops(arm: HandEyeArm, mount: Any, camera_pose: Any, workspace: HandEyeWorkspace, *,
                        intrinsics: Any = None, marker_length: float | None = None, park: Sequence[float] | None = None,
                        speed: float | Sequence[float] = hand_eye.MOVE_SPEED, marker_id: int = 20) -> HandEyeStopPlan:
    """Face-on stops over `workspace`: its grid at every height, then `random_stops` random ones, in flying order.

    `mount`: the marker's FiducialMount (or tool-from-marker 4x4; then `marker_length`); `camera_pose`: base-from-camera
    (a prior is enough: CAD or the last installed pose); `intrinsics`: a CameraInfo, to keep the marker in the picture.
    `park`: where the arm starts and ends (its legs are checked too). Deterministic for a given `workspace.seed`.
    """
    from robot_msgs.manipulation import NamedPose

    mount_matrix = matrix_of(mount)
    length = marker_length if marker_length is not None else float(getattr(mount, "marker_length", 0.0) or 0.0)
    camera = matrix_of(camera_pose)
    camera_m = camera[:3, 3]
    k = None if intrinsics is None else np.asarray(intrinsics.k, float)
    size = None if intrinsics is None else (float(intrinsics.width), float(intrinsics.height))
    solver = _Solver(arm, mount_matrix, workspace)
    joints = len(arm.joint_names)
    speeds = _speeds(joints, speed)
    rng = np.random.default_rng(workspace.seed)
    solved: list[np.ndarray] = []
    seeds = [np.asarray(s, float) for s in arm.seeds]
    if park is not None:
        seeds.append(np.asarray(park, float))
    if not seeds:
        seeds.append(0.5 * (solver.lower + solver.upper))

    def attempt(name, kind, target, view, near=None):
        """Solve from the nearest seeds. Of the solutions that keep every rule, the one closest in joint space to
        `near` (the stop flown before it: a short move keeps the claw where it was), else the lowest cost. When none
        does, solve again putting the point first (the facing weighted POINT_FIRST_FACING_SIGMA): a pose there that
        keeps every rule is a stop too (it faces less straight); else None and why not, with the straightest facing
        reached among the solutions that put the marker on the point (else the nearest miss) and that solution's
        reasons. WHY the second try (Zach, 2026-12-02: report "the best facing you got there"): the face-first solve
        trades the point away to keep the face straight, so its miss says nothing about how straight the marker can
        face ON the point."""
        pool = seeds + solved[-3:]
        poses = solver.markers(np.vstack(pool))[:, :3, 3]
        distance = np.where(np.all(np.isfinite(poses), axis=1), np.linalg.norm(poses - target, axis=1), np.inf)
        order = list(np.argsort(distance, kind="stable")[:SEEDS_PER_TARGET])
        if solved:
            order = [len(pool) - 1] + [i for i in order if i != len(pool) - 1][:SEEDS_PER_TARGET - 1]
        tried: list[tuple[float, float, str]] = []
        accepted: list[HandEyeStop] = []
        for sigma in (FACING_SIGMA, POINT_FIRST_FACING_SIGMA):
            if accepted:
                break
            results = sorted((solver.solve(pool[i], target, view, sigma) for i in order), key=lambda item: item[1])
            judge(results, name, kind, target, tried, accepted)
        if accepted:
            if near is not None:
                accepted.sort(key=lambda stop: float(np.max(np.abs(np.asarray(stop.pose.positions) - near))))
            return accepted[0], None
        on_point = [t for t in tried if t[0] <= workspace.max_miss_m]
        best = min(on_point, key=lambda t: t[1]) if on_point else (min(tried) if tried else None)
        return None, Unreached(name=name, kind=kind, target_m=tuple(float(v) for v in target),
                               best_facing_deg=None if best is None else round(best[1], 2),
                               best_miss_mm=None if best is None else round(1e3 * best[0], 2),
                               why=best[2] if best is not None else "no seed reached a pose that exists")

    def judge(results, name, kind, target, tried, accepted):
        """Each solution: a stop when it keeps every rule, else a (miss, facing, why) row in `tried`."""
        for q, cost in results:
            marker = solver.markers(q)[0]
            if not math.isfinite(cost) or not np.all(np.isfinite(marker)):
                continue
            facing = _facing_deg(marker, camera_m)
            floor = float(solver.floor(q)[0])
            miss = float(np.linalg.norm(marker[:3, 3] - target))
            reasons = []
            if miss > workspace.max_miss_m:
                reasons.append(f"the marker lands {1e3 * miss:.1f} mm from the point (limit {1e3 * workspace.max_miss_m:g})")
            if facing > workspace.max_facing_deg:
                reasons.append(f"the marker faces the camera only within {facing:.0f} deg (limit {workspace.max_facing_deg:g})")
            if floor < workspace.claw_floor_m - 1e-6:
                reasons.append(f"the claw is {1e3 * floor:.1f} mm over the belt (floor {1e3 * workspace.claw_floor_m:g})")
            pixel = None
            if k is not None and length > 0:
                corners = _corners_px(marker, camera, k, length)
                margin = workspace.margin_px
                if corners is None or np.any(corners < margin) or np.any(corners[:, 0] > size[0] - margin) \
                        or np.any(corners[:, 1] > size[1] - margin):
                    reasons.append("the marker is outside the camera's picture")
                else:
                    pixel = tuple(float(v) for v in corners.mean(axis=0))
            if not reasons and arm.problems is not None:
                reasons.extend(str(p) for p in arm.problems(q))
            if reasons:
                tried.append((miss, facing, "; ".join(reasons)))
                continue
            pose = NamedPose(name=name, group="hand_eye", joint_names=tuple(arm.joint_names),
                             positions=tuple(float(v) for v in q))
            accepted.append(HandEyeStop(
                name=name, kind=kind, target_m=tuple(float(v) for v in target), pose=pose,
                marker_m=tuple(float(v) for v in marker[:3, 3]), miss_mm=round(1e3 * miss, 4),
                facing_deg=round(facing, 4), height_mm=round(1e3 * float(workspace.height(marker[:3, 3])), 3),
                floor_mm=round(1e3 * floor, 3) if math.isfinite(floor) else 1e9, pixel=pixel))

    def straight_view(target):
        to_camera = camera_m - target
        return to_camera / np.linalg.norm(to_camera)

    stops: list[HandEyeStop] = []
    unreached: list[Unreached] = []
    for name, target in workspace.grid():
        near = solved[-1] if solved else (None if park is None else np.asarray(park, float))
        stop, missed = attempt(name, "grid", target, straight_view(target), near)
        if stop is not None:
            stops.append(stop)
            solved.append(np.asarray(stop.pose.positions, float))
        else:
            unreached.append(missed)

    tries = 0
    heights = (min(workspace.heights_m), max(workspace.heights_m))
    random: list[HandEyeStop] = []
    while len(random) < workspace.random_stops and tries < 6 * max(workspace.random_stops, 1):
        tries += 1
        target = workspace.point(float(rng.uniform(*workspace.x_m)), float(rng.uniform(*workspace.y_m)),
                                 float(rng.uniform(*heights)))
        view = straight_view(target)
        tilt = math.radians(float(rng.uniform(0.0, workspace.random_tilt_deg)))
        axis = np.cross(view, rng.normal(size=3))
        view = _rotation(axis, tilt) @ view
        stop, _ = attempt(f"r{len(random):02d}", "random", target, view, solved[-1] if solved else None)
        if stop is not None:
            random.append(stop)
            solved.append(np.asarray(stop.pose.positions, float))
    # random stops in nearest-neighbour order (largest joint move) from the last grid stop
    current = np.asarray(stops[-1].pose.positions, float) if stops else (np.asarray(park, float) if park is not None else None)
    left = list(random)
    while left:
        pick = 0 if current is None else int(np.argmin([np.max(np.abs(np.asarray(s.pose.positions) - current)) for s in left]))
        stops.append(left.pop(pick))
        current = np.asarray(stops[-1].pose.positions, float)

    # the legs: a leg that would take the claw under the floor gets a face-on stop straight above its destination first
    flown: list[HandEyeStop] = []
    previous = None if park is None else np.asarray(park, float)
    vias = 0

    def leg_floor(q0, q1):
        return float(solver.floor(_leg(q0, q1, speeds)).min())

    for stop in stops:
        q = np.asarray(stop.pose.positions, float)
        if previous is not None and leg_floor(previous, q) < workspace.claw_floor_m:
            entered = False
            for raise_m in VIA_RAISE_M:
                above = np.asarray(stop.target_m, float) + raise_m * workspace.normal()
                via, _ = attempt(f"via{vias:02d}", "via", above, straight_view(above), q)
                if via is None:
                    continue
                qv = np.asarray(via.pose.positions, float)
                if leg_floor(previous, qv) >= workspace.claw_floor_m and leg_floor(qv, q) >= workspace.claw_floor_m:
                    flown.append(via)
                    vias += 1
                    entered = True
                    break
            if not entered:
                unreached.append(Unreached(stop.name, stop.kind, stop.target_m, stop.facing_deg, stop.miss_mm,
                                           "no move into it keeps the claw over the belt"))
                continue
        flown.append(stop)
        previous = q
    # the leg home: back to park (where the belt look is taken), through a face-on stop above the last one if it dips
    while park is not None and flown and leg_floor(previous, np.asarray(park, float)) < workspace.claw_floor_m:
        last = flown[-1]
        home = np.asarray(park, float)
        left = None
        for raise_m in VIA_RAISE_M:
            above = np.asarray(last.target_m, float) + raise_m * workspace.normal()
            via, _ = attempt(f"via{vias:02d}", "via", above, straight_view(above), previous)
            if via is None:
                continue
            qv = np.asarray(via.pose.positions, float)
            if leg_floor(previous, qv) >= workspace.claw_floor_m and leg_floor(qv, home) >= workspace.claw_floor_m:
                left = via
                break
        if left is not None:
            flown.append(left)
            vias += 1
            break
        # no way home from the last stop: drop it and try from the one before
        dropped = flown.pop()
        unreached.append(Unreached(dropped.name, dropped.kind, dropped.target_m, dropped.facing_deg, dropped.miss_mm,
                                   "no move from it back to park keeps the claw over the belt"))
        previous = np.asarray(flown[-1].pose.positions, float) if flown else home
    flown = _with_approaches(flown, park, arm, leg_floor, workspace)
    return HandEyeStopPlan(stops=tuple(flown), unreached=tuple(unreached), workspace=workspace,
                           camera_m=tuple(float(v) for v in camera_m), marker_id=marker_id,
                           joint_names=tuple(arm.joint_names))


def _with_approaches(stops: list[HandEyeStop], park: Sequence[float] | None, arm: HandEyeArm,
                     leg_floor: Callable[[np.ndarray, np.ndarray], float], workspace: HandEyeWorkspace) -> list[HandEyeStop]:
    """Each stop with its one-way approach (module docstring): `APPROACH_RAD` (or the first shorter share that fits) short
    of it on the arm's approach side (`APPROACH_SIDE` unless the arm names one), kept only when it is inside the joint
    limits and both legs (from the previous stop or park, and into the stop) keep the claw over the floor; otherwise the
    stop is entered directly, as the plan already checked."""
    from dataclasses import replace

    lower, upper = np.asarray(arm.lower, float), np.asarray(arm.upper, float)
    side = np.full(len(lower), APPROACH_SIDE) if arm.approach_side is None else np.sign(np.asarray(arm.approach_side, float))
    if side.shape != lower.shape or not np.all(np.abs(side) == 1.0):
        raise ValueError(f"approach_side: one +1 or -1 per joint, not {arm.approach_side!r}")
    previous = None if park is None else np.asarray(park, float)
    out = []
    for stop in stops:
        q = np.asarray(stop.pose.positions, float)
        kept = None
        for share in APPROACH_SHARES:
            approach = q - side * APPROACH_RAD * share
            if not (np.all(approach >= lower) and np.all(approach <= upper)):
                continue
            if previous is not None and not leg_floor(previous, approach) >= workspace.claw_floor_m:
                continue
            if leg_floor(approach, q) >= workspace.claw_floor_m:
                kept = tuple(float(v) for v in approach)
                break
        out.append(replace(stop, approach=kept))
        previous = q
    return out


def stop_path_floor_m(arm: HandEyeArm, plan: HandEyeStopPlan, park: Sequence[float] | None, workspace: HandEyeWorkspace,
                      *, speed: float | Sequence[float] = hand_eye.MOVE_SPEED) -> float:
    """The claw's lowest point over the belt, m, along every commanded move of the plan (park, the stops, park)."""
    solver = _Solver(arm, np.eye(4), workspace)
    speeds = _speeds(len(arm.joint_names), speed)
    path = [] if park is None else [np.asarray(park, float)]
    for stop in plan.stops:
        if stop.approach is not None:
            path.append(np.asarray(stop.approach, float))
        path.append(np.asarray(stop.pose.positions, float))
    if park is not None:
        path.append(np.asarray(park, float))
    lowest = math.inf
    for q0, q1 in zip(path, path[1:]):
        lowest = min(lowest, float(solver.floor(_leg(q0, q1, speeds)).min()))
    return lowest


def belt_touch_points(workspace: HandEyeWorkspace, *, inset: float = 0.15, start_over_m: float = 0.020) -> tuple:
    """The belt touches TouchBelt asks for: the workspace box's four corners, pulled `inset` of the way in, each a
    straight-down touch-off (robot_skills calibrate.touch_off.Touch) starting `start_over_m` over the belt prior.
    Four, not three: three fix a plane with no spare point to check it (hand-eye box, residual-map-2026-12-02.md)."""
    from robot_skills.skills.calibrate.touch_off import Touch

    (x0, x1), (y0, y1) = workspace.x_m, workspace.y_m
    dx, dy = inset * (x1 - x0), inset * (y1 - y0)
    corners = ((x0 + dx, y0 + dy), (x1 - dx, y0 + dy), (x1 - dx, y1 - dy), (x0 + dx, y1 - dy))
    down = tuple(float(v) for v in -workspace.normal())
    return tuple(Touch(name=f"belt{i}", start_xyz_m=tuple(float(v) for v in workspace.point(x, y, start_over_m)),
                       approach_dir=down, surface="belt") for i, (x, y) in enumerate(corners))


# ------------------------------------------------------------------------------------------------ the sequence


def hand_eye_stop_sequence(rd: Any, plan: HandEyeStopPlan, camera: str, *, park: Any = None,
                           belt_look: bool = True) -> Any:
    """The plan as one robot_msgs HwCommandSequence: per stop a settled move then a capture tagged with the stop's name
    (hand_eye_sequence's step pair, `hand_eye.settle_steps`), then back to `park` and one capture of the empty belt
    (tag "belt") for the belt check. `park` (a joint NamedPose) is also where it starts."""
    from robot_msgs.control import HwCommandSequence, check

    if camera == "arm":
        raise ValueError("the camera address must differ from the arm address")
    if not plan.stops:
        raise ValueError("a hand-eye plan with no stops")
    joints = tuple(plan.stops[0].pose.joint_names)
    limits = rd.joint_limits().select(joints)
    speeds, efforts = hand_eye.move_speeds(limits)
    steps = []
    previous = None
    if park is not None:
        if tuple(park.joint_names) != joints:
            park = park.replace(joint_names=joints, positions=tuple(
                dict(zip(park.joint_names, park.positions, strict=True))[j] for j in joints))
        lower = np.asarray(limits.min_position, float) if limits.min_position is not None else None
        upper = np.asarray(limits.max_position, float) if limits.max_position is not None else None
        start = None
        if lower is not None and upper is not None:
            # WHY a worst-case start: the arm may begin anywhere inside its limits, so the first move's settle
            # timeout must allow the longest move to park (hand_eye_sequence's first stop allows none)
            target = np.asarray(park.positions, float)
            start = dict(zip(joints, np.where(np.abs(target - lower) > np.abs(target - upper), lower, upper)))
        steps += hand_eye.settle_steps("park", dict(zip(joints, park.positions, strict=True)), start, joints, speeds,
                                       efforts)
        previous = dict(zip(joints, park.positions, strict=True))
    for stop in plan.stops:
        positions = dict(zip(stop.pose.joint_names, stop.pose.positions, strict=True))
        tolerance = None if stop.pose.tolerance is None else tuple(zip(stop.pose.joint_names, stop.pose.tolerance))
        if stop.approach is not None:   # the one-way approach (module docstring): no picture there
            approach = dict(zip(stop.pose.joint_names, stop.approach, strict=True))
            steps += hand_eye.settle_steps(f"{stop.name} approach", approach, previous, joints, speeds, efforts)
            previous = approach
        steps += hand_eye.settle_steps(stop.name, positions, previous, joints, speeds, efforts, tolerance, camera=camera)
        previous = positions
    if belt_look:
        if park is None:
            raise ValueError("the belt look needs a park pose that clears the camera's view of the belt")
        steps += hand_eye.settle_steps("belt", dict(zip(joints, park.positions, strict=True)), previous, joints, speeds,
                                       efforts, camera=camera)
    sequence = HwCommandSequence({"arm": "joints", camera: "camera"}, tuple(steps), name="Hand-eye, face-on stops")
    problems = check(sequence, rd)
    if problems:
        raise ValueError(f"inadmissible hand-eye plan: {problems}")
    return sequence


__all__ = ["HandEyeArm", "HandEyeStop", "HandEyeStopPlan", "HandEyeWorkspace", "Unreached", "belt_touch_points",
           "camera_prior_of", "hand_eye_stop_sequence", "matrix_of", "mount_of", "plan_hand_eye_stops",
           "stop_path_floor_m"]
