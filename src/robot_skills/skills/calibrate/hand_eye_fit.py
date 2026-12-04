"""Fit the overhead camera (and the hand marker's mount) on every stop, and grade each stop left out (FitHandEye).

    seen = observations_from_recording(description, recording, plan=plan)   # what CollectHandEye captured
    fit = fit_hand_eye(seen.views, intrinsics=camera_info, mount=marker_mount, camera_prior=prior_pose)
    fit.camera        # base-from-camera: the pose that gets installed (all stops, less any the grade flags)
    fit.rows          # per stop: the fit's residual and the residual with that stop left out, px and mm
    fit.dropped       # the stops the second pass left out of the installed fit (usually none)

WHY fit on all stops (Zach, 2026-12-02: "is it better to fit on the poses or not? I feel it's better to fit on them,
no need for hold out ... I prefer to overfit to reality and just make sure we have examples that cover the
distribution"): the installed camera uses every stop. Leaving one stop out at a time is kept only as the grade, because
a refit costs compute, not arm time. The independent check that never enters the fit is the belt touch-off
(hand_eye_report.check_hand_eye).

WHY a second pass that drops flagged stops (the box's sim proof, Dec 2, hand_eye_calibration_agent
analysis/hand-eye-subtree-2026-12-02.md): over 8 hidden truths on the bam_fb_v2 twin, the worst belt pick place was
0.64 mm off fitted on all 38 stops and 0.47 mm refitted without the stops whose left-out error was over 3x the median
(medians): better on 5 of 8, the same on the 3 where nothing was flagged, never worse. The cause was mostly one stop
where the arm itself was 1.2 mm off: the arm's model is held fixed, so a stop it
gets wrong moves the camera. So the first pass still fits on all and grades each stop left out; then, if a few stops
(at most a quarter) are over `drop_over_median` x the median left-out error, it refits once without them. More than a
quarter flagged means the model is wrong, not one stop: nothing is dropped and the gates judge it. The grade (each
row's left-out error) stays the first pass's, so a dropped stop still shows how far off it was.

The fit: the camera's six numbers and the marker mount's six, damped Gauss-Newton on the marker's four corners at every
stop (pixels, Huber-weighted so one bad detection cannot drag the rest), with the mount held near its CAD value by a
prior (1 mm, 0.5 deg). The arm's kinematics are not fitted (a joint zero is the kinematic calibration's; J1's zero is
not observable from hand-eye data at all, hand-eye box analysis/residual-map-2026-12-02.md).

Per stop, the residual is the mean of the four corners' (predicted - detected) pixel vectors, and its size in mm is
|px| x depth / f: the error ACROSS the camera's line of sight at the marker. It cannot see error ALONG the line of
sight (height, mostly), which is why the belt check exists. numpy only.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from robot_skills.skills.calibrate.hand_eye_stops import matrix_of

SCHEMA = "hand-eye-fit/1"
MOUNT_SIGMA_M = 0.001        # the marker mount's prior: 1 mm, 0.5 deg off CAD (the hand-eye box's #20 prior)
MOUNT_SIGMA_DEG = 0.5
CAMERA_SIGMA_M = 0.2         # the camera prior only keeps the problem well posed: 200 mm, 20 deg
CAMERA_SIGMA_DEG = 20.0
PIXEL_SIGMA_PX = 0.5
HUBER_PX = 2.0
ITERATIONS = 60
DROP_OVER_MEDIAN = 3.0       # a stop is flagged when its left-out error is over 3x the median (the report's own rule)
MAX_DROP_FRACTION = 0.25     # flag more than this and the model is wrong, not a stop: drop nothing
MIN_STOPS_KEPT = 6
LEFT_OUT_ITERATIONS = 25


@dataclass(frozen=True)
class HandEyeView:
    """One stop as the fit reads it: base-from-tool on the model at the measured joints, and the marker's four corners
    in the picture (OpenCV order, px), or None when the camera did not see it."""

    name: str
    stamp: float
    tool_pose: Any  # (4, 4)
    corners_px: Any = None  # (4, 2) or None
    joints: Mapping[str, float] | None = None

    def to_dict(self) -> dict:
        return {"name": self.name, "stamp": float(self.stamp), "tool_pose": np.asarray(self.tool_pose, float).tolist(),
                "corners_px": None if self.corners_px is None else np.asarray(self.corners_px, float).tolist(),
                "joints": None if self.joints is None else {k: float(v) for k, v in self.joints.items()}}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> HandEyeView:
        return cls(name=data["name"], stamp=float(data["stamp"]), tool_pose=np.asarray(data["tool_pose"], float),
                   corners_px=None if data.get("corners_px") is None else np.asarray(data["corners_px"], float),
                   joints=data.get("joints"))


@dataclass(frozen=True)
class HandEyeFit:
    """The camera fitted on every stop, the mount it fitted with it, and one row per stop."""

    camera: Any            # (4, 4) base-from-camera
    mount: Any             # (4, 4) tool-from-marker, fitted
    mount_prior: Any       # (4, 4) tool-from-marker, CAD
    k: Any                 # (3, 3) intrinsics
    stamp: float           # the newest capture
    rows: tuple[dict, ...]
    stops_used: int
    fit_rms_px: float
    converged: bool
    iterations: int
    base_frame: str = "base_link"
    marker_length: float = 0.0
    dropped: tuple[str, ...] = ()   # seen stops the second pass left out of the installed fit

    def camera_pose(self) -> Any:
        from robot_msgs.geometry import Pose, PoseStamped
        from robot_msgs.std import Header

        return PoseStamped(pose=Pose.from_matrix(np.asarray(self.camera, float)),
                           header=Header(stamp=float(self.stamp), frame_id=self.base_frame))

    def mount_change(self) -> tuple[float, float]:
        """How far the fit moved the marker off its CAD mount: (mm, deg)."""
        change = np.linalg.inv(np.asarray(self.mount_prior, float)) @ np.asarray(self.mount, float)
        return float(1e3 * np.linalg.norm(change[:3, 3])), _angle_deg(change[:3, :3])

    def to_dict(self) -> dict:
        mm, deg = self.mount_change()
        return {"schema": SCHEMA, "camera_pose": self.camera_pose().to_dict(),
                "camera": np.asarray(self.camera, float).tolist(), "mount": np.asarray(self.mount, float).tolist(),
                "mount_prior": np.asarray(self.mount_prior, float).tolist(), "k": np.asarray(self.k, float).tolist(),
                "stamp": float(self.stamp), "rows": [dict(row) for row in self.rows], "stops_used": self.stops_used,
                "fit_rms_px": self.fit_rms_px, "converged": self.converged, "iterations": self.iterations,
                "base_frame": self.base_frame, "marker_length": self.marker_length, "dropped": list(self.dropped),
                "mount_change_mm": round(mm, 4), "mount_change_deg": round(deg, 4)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> HandEyeFit:
        return cls(camera=np.asarray(data["camera"], float), mount=np.asarray(data["mount"], float),
                   mount_prior=np.asarray(data["mount_prior"], float), k=np.asarray(data["k"], float),
                   stamp=float(data["stamp"]), rows=tuple(dict(row) for row in data["rows"]),
                   stops_used=int(data["stops_used"]), fit_rms_px=data["fit_rms_px"], converged=bool(data["converged"]),
                   iterations=int(data["iterations"]), base_frame=data.get("base_frame", "base_link"),
                   marker_length=float(data.get("marker_length", 0.0)),
                   dropped=tuple(data.get("dropped", ())))


def _angle_deg(rotation: np.ndarray) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(rotation)) - 1.0) / 2.0))))


def _small(v: np.ndarray) -> np.ndarray:
    """4x4 from a rotation vector (first three) and a translation (last three)."""
    out = np.eye(4)
    angle = float(np.linalg.norm(v[:3]))
    if angle > 0:
        axis = v[:3] / angle
        k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        out[:3, :3] = np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * (k @ k)
    out[:3, 3] = v[3:6]
    return out


class _Problem:
    """Pixels of every seen stop's corners as a function of the 12 numbers (camera 6, mount 6)."""

    def __init__(self, tools, pixels, k, camera0, mount0, corners, sigmas):
        self.tools, self.pixels, self.k = tools, pixels, k
        self.camera0, self.mount0, self.corners = camera0, mount0, corners
        self.sigmas = sigmas  # 12 prior sigmas, in the parameters' own units

    def project(self, x: np.ndarray, tools: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(V, 4, 2) pixels and (V,) depth of the marker centre, for `tools` (default: the fitted stops)."""
        tools = self.tools if tools is None else tools
        camera = self.camera0 @ _small(x[:6])
        marker = tools @ (self.mount0 @ _small(x[6:]))
        inverse = np.linalg.inv(camera)
        in_camera = inverse[None] @ marker
        points = np.einsum("vij,kj->vki", in_camera[:, :3, :3], self.corners) + in_camera[:, None, :3, 3]
        pixels = points[..., :2] / points[..., 2:3] * np.array([self.k[0, 0], self.k[1, 1]]) + self.k[:2, 2]
        return pixels, in_camera[:, 2, 3]

    def residual(self, x: np.ndarray, weights: np.ndarray, keep: np.ndarray) -> np.ndarray:
        pixels, _ = self.project(x)
        r = ((pixels - self.pixels) / PIXEL_SIGMA_PX * np.sqrt(weights)[..., None])[keep].ravel()
        return np.concatenate([r, x / self.sigmas])

    def solve(self, x0: np.ndarray, keep: np.ndarray, iterations: int) -> tuple[np.ndarray, bool, int]:
        x = x0.copy()
        weights = np.ones(self.pixels.shape[:2])
        converged, used = False, 0
        for _ in range(3):  # Huber by reweighting: corners further than HUBER_PX count less
            damping = 1e-4
            r = self.residual(x, weights, keep)
            cost = float(r @ r)
            for used in range(1, iterations + 1):
                eps = 1e-7
                jacobian = np.empty((len(r), 12))
                for j in range(12):
                    step = np.zeros(12)
                    step[j] = eps
                    jacobian[:, j] = (self.residual(x + step, weights, keep) - r) / eps
                gradient, normal = jacobian.T @ r, jacobian.T @ jacobian
                accepted = False
                for _ in range(10):
                    delta = np.linalg.solve(normal + damping * np.diag(np.diag(normal) + 1e-12), -gradient)
                    rc = self.residual(x + delta, weights, keep)
                    if np.all(np.isfinite(rc)) and float(rc @ rc) <= cost:
                        x, r, cost = x + delta, rc, float(rc @ rc)
                        damping = max(damping / 5.0, 1e-12)
                        accepted = True
                        break
                    damping *= 5.0
                if not accepted or float(np.linalg.norm(delta)) < 1e-10:
                    converged = math.isfinite(cost)
                    break
            pixels, _ = self.project(x)
            size = np.linalg.norm(pixels - self.pixels, axis=2)
            weights = np.where(size <= HUBER_PX, 1.0, HUBER_PX / np.maximum(size, 1e-12))
        return x, converged, used


def fit_hand_eye(views: Sequence[HandEyeView], *, intrinsics: Any, mount: Any, camera_prior: Any,
                 marker_length: float | None = None, base_frame: str = "base_link",
                 mount_sigma_m: float = MOUNT_SIGMA_M, mount_sigma_deg: float = MOUNT_SIGMA_DEG,
                 left_out: bool = True, drop_over_median: float | None = DROP_OVER_MEDIAN) -> HandEyeFit:
    """Fit the camera and the marker mount on every stop where the marker was seen; then refit once per stop with that
    stop left out and predict it; then, unless `drop_over_median` is None, refit once without the few stops whose
    left-out error is over that many times the median (see the module's WHY). `intrinsics`: a CameraInfo (or a 3x3 K), rectified; `mount`: the marker's
    FiducialMount (its CAD pose is the prior); `camera_prior`: base-from-camera to start from (CAD or the last pose)."""
    from robot_msgs.fiducial import marker_object_points

    k = np.asarray(getattr(intrinsics, "k", intrinsics), float)
    length = marker_length if marker_length is not None else float(mount.marker_length)
    mount0 = matrix_of(mount)
    camera0 = matrix_of(camera_prior)
    corners = np.asarray(marker_object_points(length), float)
    seen = [i for i, view in enumerate(views) if view.corners_px is not None]
    tools = np.array([np.asarray(view.tool_pose, float) for view in views])
    pixels = np.array([np.asarray(view.corners_px, float) if view.corners_px is not None else np.zeros((4, 2))
                       for view in views])
    sigmas = np.array([math.radians(CAMERA_SIGMA_DEG)] * 3 + [CAMERA_SIGMA_M] * 3
                      + [math.radians(mount_sigma_deg)] * 3 + [mount_sigma_m] * 3)
    problem = _Problem(tools, pixels, k, camera0, mount0, corners, sigmas)
    stamp = max((float(views[i].stamp) for i in seen), default=0.0)
    keep_all = np.zeros(len(views), bool)
    keep_all[seen] = True
    if len(seen) < 3:
        rows = tuple(_row(view, False, None, None, None, None, None, k) for view in views)
        return HandEyeFit(camera=camera0, mount=mount0, mount_prior=mount0, k=k, stamp=stamp, rows=rows, stops_used=0,
                          fit_rms_px=math.nan, converged=False, iterations=0, base_frame=base_frame,
                          marker_length=length)
    x, converged, iterations = problem.solve(np.zeros(12), keep_all, ITERATIONS)
    left_out_px: dict[int, np.ndarray] = {}
    if left_out:
        for i in seen:
            keep = keep_all.copy()
            keep[i] = False
            x_out, _, _ = problem.solve(x, keep, LEFT_OUT_ITERATIONS)
            left_out_px[i] = problem.project(x_out, tools[i:i + 1])[0][0]
    first_depth = problem.project(x)[1]
    flagged = _flagged(left_out_px, pixels, first_depth, 0.5 * (k[0, 0] + k[1, 1]), drop_over_median, len(seen))
    keep_installed = keep_all.copy()
    keep_installed[list(flagged)] = False
    if flagged:
        x, converged, extra = problem.solve(x, keep_installed, ITERATIONS)
        iterations += extra
    fitted, depth = problem.project(x)
    f = 0.5 * (k[0, 0] + k[1, 1])
    rows = []
    for i, view in enumerate(views):
        if not keep_all[i]:
            rows.append(_row(view, False, None, None, None, None, None, k))
            continue
        row = _row(view, True, fitted[i], left_out_px.get(i), float(depth[i]), pixels[i], f, k)
        if row["left_out_px"] is not None:      # the grade is the first pass's: its depth too
            row["left_out_mm"] = row["left_out_px"] * float(first_depth[i]) / f * 1e3
        rows.append({**row, "used": bool(keep_installed[i]), "flagged": i in flagged})
    corner_error = np.linalg.norm(fitted[keep_installed] - pixels[keep_installed], axis=2)
    return HandEyeFit(camera=camera0 @ _small(x[:6]), mount=mount0 @ _small(x[6:]), mount_prior=mount0, k=k,
                      stamp=stamp, rows=tuple(rows), stops_used=int(keep_installed.sum()),
                      fit_rms_px=float(np.sqrt(np.mean(corner_error ** 2))), converged=converged,
                      iterations=iterations, base_frame=base_frame, marker_length=length,
                      dropped=tuple(views[i].name for i in sorted(flagged)))


def _flagged(left_out_px: Mapping[int, np.ndarray], pixels: np.ndarray, depth: np.ndarray, f: float,
             factor: float | None, n_seen: int) -> set[int]:
    """The stops whose left-out error in mm (the row's left_out_mm: |mean corner vector| x depth / f) is over `factor`
    x the median: none when off, when more than a quarter would go (the model is wrong, not a stop), or when fewer than
    MIN_STOPS_KEPT would stay."""
    if not factor or len(left_out_px) < 3:
        return set()
    size = {i: float(np.linalg.norm((np.asarray(p) - pixels[i]).mean(axis=0))) * float(depth[i]) / f
            for i, p in left_out_px.items()}
    median = float(np.median(list(size.values())))
    flagged = {i for i, value in size.items() if value > factor * median}
    if len(flagged) > MAX_DROP_FRACTION * n_seen or n_seen - len(flagged) < MIN_STOPS_KEPT:
        return set()
    return flagged


def _row(view, seen, fitted, left_out, depth, detected, f, k) -> dict:
    row = {"name": view.name, "seen": bool(seen), "used": False, "flagged": False, "stamp": float(view.stamp),
           "depth_m": depth,
           "fit_px": None, "fit_mm": None, "left_out_px": None, "left_out_mm": None,
           "fit_corners_px": None, "left_out_corners_px": None,
           "detected_px": None if detected is None else np.asarray(detected, float).tolist()}
    if not seen:
        return row
    fit_vector = (np.asarray(fitted) - detected).mean(axis=0)
    row.update(fit_px=float(np.linalg.norm(fit_vector)), fit_corners_px=np.asarray(fitted, float).tolist())
    row["fit_mm"] = row["fit_px"] * depth / f * 1e3
    if left_out is not None:
        out_vector = (np.asarray(left_out) - detected).mean(axis=0)
        row.update(left_out_px=float(np.linalg.norm(out_vector)), left_out_corners_px=np.asarray(left_out, float).tolist())
        row["left_out_mm"] = row["left_out_px"] * depth / f * 1e3
    return row


def thin_points(points: Any, limit: int) -> np.ndarray:
    """At most `limit` finite points, one per voxel (2 mm, grown until they fit), in their original order: a belt look
    small enough to keep on the blackboard and in a report, still dense enough for a local plane per touch."""
    points = np.asarray(points, float).reshape(-1, 3)
    points = points[np.isfinite(points).all(axis=1)]
    voxel = 0.002
    while len(points) > limit:
        _, first = np.unique(np.floor(points / voxel).astype(np.int64), axis=0, return_index=True)
        if len(first) <= limit:
            return points[np.sort(first)]
        voxel *= 1.5
    return points


def views_from_recording(rd: Any, recording: Any, *, marker_id: int = 20, belt_tag: str = "belt",
                         names: Sequence[str] | None = None) -> tuple[list[HandEyeView], Any]:
    """CollectHandEye's recording as the fit's views (every capture but the belt look, in capture order) and the belt
    look's points in the camera frame ((M, 3) or None). `rd.tool_pose(joint_state)` is base-from-tool at the measured
    joints; a capture whose picture has no detection of `marker_id` is a view with no corners."""
    views, belt = [], None
    for tag, capture in recording.captures.items():
        if tag == belt_tag:
            belt = np.asarray(getattr(capture.frame, "points", capture.frame), float)
            continue
        if names is not None and tag not in names:
            continue
        state = capture.joint_state
        if state is None:
            raise ValueError(f"{tag}: the capture carries no measured joints")
        corners = None
        for detection in getattr(capture.frame, "detections", ()) or ():
            if int(detection.id) == int(marker_id):
                corners = np.asarray(detection.corners, float).reshape(4, 2)
        joints = {str(name): float(value) for name, value in zip(state.name, state.position, strict=True)}
        views.append(HandEyeView(name=tag, stamp=float(capture.stamp), tool_pose=matrix_of(rd.tool_pose(state)),
                                 corners_px=corners, joints=joints))
    return views, belt


MAX_BELT_POINTS = 20000      # CollectHandEye's default: small enough for the blackboard and a report


@dataclass(frozen=True)
class HandEyeObservations:
    """Everything a hand-eye fit and its belt check read from one CollectHandEye recording.

    `views`: per stop, the measured joints, base-from-tool on the model at them and the marker's corners (or None).
    `belt_points_camera_m`: the parked camera's belt look, camera frame, thinned ((M, 3) or None).
    `stamp`: the newest capture's stamp (None for an empty recording).
    `commanded`: per stop, the joints the plan asked for, when the plan was given: kept to report how far short the
    arm stopped, never fed to the fit."""

    views: tuple[HandEyeView, ...]
    belt_points_camera_m: Any = None
    stamp: float | None = None
    commanded: Mapping[str, Mapping[str, float]] | None = None

    @property
    def belt_look(self) -> dict | None:
        if self.belt_points_camera_m is None:
            return None
        return {"points_camera_m": np.asarray(self.belt_points_camera_m, float).tolist(),
                "stamp": None if self.stamp is None else float(self.stamp)}

    def to_dict(self) -> dict:
        """CollectHandEye's blackboard outputs: {"views": [...], "belt_look": {points_camera_m, stamp} | None}."""
        return {"views": [view.to_dict() for view in self.views], "belt_look": self.belt_look}


def observations_from_recording(rd: Any, recording: Any, *, marker_id: int = 20, belt_tag: str = "belt",
                                max_belt_points: int = MAX_BELT_POINTS, names: Sequence[str] | None = None,
                                plan: Any = None) -> HandEyeObservations:
    """One CollectHandEye recording as hand-eye observations: the one path from a recording to what the fit reads,
    shared by the BT leaf and any offline refit or replay, so the two cannot drift apart.

    WHY the measured joints (Zach, 2026-12-03): a hand-eye fit uses where the arm ACTUALLY is, the encoders at the
    exposure, never the planned target. The arm stops a fraction of a degree short of a target (stiction), and a
    fit on the plan would move the camera to explain it. `plan` (a HandEyeStopPlan) only fills `commanded`."""
    views, belt = views_from_recording(rd, recording, marker_id=marker_id, belt_tag=belt_tag, names=names)
    stamp = max((float(capture.stamp) for capture in recording.captures.values()), default=None)
    commanded = None
    if plan is not None:
        commanded = {stop.name: {str(j): float(v) for j, v in zip(stop.pose.joint_names, stop.pose.positions,
                                                                   strict=True)}
                     for stop in plan.stops}
    return HandEyeObservations(views=tuple(views),
                               belt_points_camera_m=None if belt is None else thin_points(belt, int(max_belt_points)),
                               stamp=stamp, commanded=commanded)


__all__ = ["HandEyeFit", "HandEyeObservations", "HandEyeView", "fit_hand_eye", "observations_from_recording",
           "thin_points", "views_from_recording"]
