"""Fit a conveyor's captures with the one shared fitter and write them as ONE bam-calibration-evidence/1 record folder.

    result = fit_and_record(out_dir, nominal=ConveyorNominal(...), touch_set=..., background=..., charuco=None,
                            kinematics=arm, cell="bam_fb_v2 ...", frame="base_link", sim=True)
    result.record   # <out_dir>/evidence.json  (robot_dashboards' belt_fit reads it)

What the folder holds (the frozen shape of bed_level_calibration_agent site/data/calibration-evidence/fivebar-real-1202,
robot_dashboards docs/calibration-evidence.md; every key that record has, plus additive ones):
- evidence.json: the cad drawing, one source per capture (depth from the background map, charuco when it was swept,
  touch), each with its raw points and the shared fitter's belt (`fit`, bam-conveyor-fit/1);
- belt_joint_space.json (bam-belt-joint-space/1): the joints MEASURED at EVERY contact and the belt as a keep-out on them
  (sim2real fit/belt_keepout); arm_poses.json (bam-arm-poses/1): every link at every contact;
- cad_belt.urdf, fit_<source>.urdf; depth_mm.png, background.png, depth_points_base.npy; touches.json (the touch set).

WHY the record is the result (Zach 2026-12-02: "what we get out is like result that we can load into the viser viewer"): every
belt viewer already reads this shape, so the subtree's output opens in them as it is. The fit never reads the truth: a sim
cell may hand `extra` (its truth block) to be copied into evidence.json after the fit.

The fitter is sim2real's (fit/conveyor_model, fit/belt_keepout): a task composes skills and their tools; skills/ never imports
it (tests/test_layers.py).
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from robot_skills.skills.calibrate.calibration_capture import CalibrationCapture, utc_of
from robot_skills.skills.calibrate.conveyor_calibration import ConveyorCalibration

MM, DEG = 1e-3, math.pi / 180
TOUCH_SET_SCHEMA = "bam-conveyor-touch-set/1"
# the depth source's budget, as the real and the sim records cite it (bed level ruler v2: depth plane 3.2-4.2 mm p95 hover
# miss, s31; depth rails 9.5 mm worst face; D435 ~2.8 mm per pixel at 0.62 m; the hand-eye's error inside it)
DEPTH_SIGMA = {"height_m": 2.0 * MM, "tilt_across_rad": 0.30 * DEG, "tilt_along_rad": 0.30 * DEG, "yaw_rad": 0.80 * DEG,
               "rail_left_m": 4.0 * MM, "rail_right_m": 4.0 * MM}
DEPTH_WHY = ("bed level ruler v2: depth-camera plane 3.2-4.2 mm p95 hover miss (s31), depth rails 9.5 mm worst face; D435 sigma "
             "~2.8 mm/pixel at 0.62 m; includes the hand-eye's error")
CHARUCO_SIGMA = {"height_m": 1.0 * MM, "tilt_across_rad": 0.40 * DEG, "tilt_along_rad": 0.40 * DEG, "yaw_rad": 0.37 * DEG}
CHARUCO_WHY = ("charuco_board_accuracy_agent: 0.6 mm as printed on Dibond at 0.75 m, plus the hand-eye's error; tilts 0.40 deg (a "
               "single view reads 0.3-0.5 deg); direction from the jog 0.37 deg (bed level ruler v2 s32)")
ARM_REACH_M = 0.5        # the scale the arm's kinematic error varies over (the sim record's touch sigma model)
FRAME_NOTES = {"touch": "the arm's COMMANDED chart: nominal forward kinematics of the joints MEASURED at contact",
               "depth": "the record's frame through the hand-eye ESTIMATE (the physical belt plus the hand-eye's error)",
               "charuco": "the record's frame through the hand-eye ESTIMATE (board corners by PnP, the belt one board thickness under)"}


class ArmKinematics(Protocol):
    """What the record needs of the arm, all nominal FK (the chart the touches are in)."""

    joint_names: Sequence[str]
    links: Sequence[str]                                   # the links arm_poses.json draws
    meshes: Mapping[str, str]                              # link -> mesh path, relative to the record folder

    def claw_points(self, q: Mapping[str, float]) -> np.ndarray: ...       # the claw's hull points (n, 3)
    def link_poses(self, q: Mapping[str, float]) -> list[list[float]]: ...  # [x, y, z, qx, qy, qz, qw] per link
    # optional: contact_point(q, approach, below_z) -> the claw's leading point under a rail's top (a side touch's contact)


def _round(values, digits: int = 7) -> list:
    return np.round(np.asarray(values, float), digits).tolist()


def _labels(surface: str, approach) -> str:
    if surface in ("belt", "rail_left_top", "rail_right_top", "rail_left_side", "rail_right_side"):
        return surface
    d = np.asarray(approach, float)
    return f"{surface}_{'top' if abs(d[2]) > 0.5 else 'side'}"


def _nominal_dict(nominal) -> dict[str, Any]:
    return {"ref_xyz_m": [float(v) for v in nominal.ref_xyz_m], "travel_yaw_rad": float(nominal.travel_yaw_rad),
            "half_width_m": float(nominal.rail_inner_m), "rail_top_above_belt_m": float(nominal.rail_top_above_belt_m),
            "rail_top_width_m": float(nominal.rail_top_width_m), "belt_length_m": float(nominal.belt_length_m),
            "idler_pitch_m": nominal.idler_pitch_m}


# ------------------------------------------------------------------------------------------------------------ touch

#: a belt contact this far off the median plane of the others is not a contact (2.5 mm: above any crown + sag + tilt-curvature
#: a real belt shows over the pick area, ~1.5 mm, and below the free-air stall trips seen, 4-10 mm)
GROSS_BELT_M = 2.5 * MM


def screen_belt_contacts(touch_set: Mapping[str, Any], gross_m: float = GROSS_BELT_M) -> dict[str, Any]:
    """The touch set with every belt contact that is GROSSLY off the others marked `rejected` (why, in one line): a copy.

    The plane is the least-median-of-squares plane through the belt contacts (every triple tried; the one whose median squared
    distance is least), so one bad contact cannot bend it; a contact more than `gross_m` from it is marked and left out of the
    fit, the keep-out and the arm poses, and stays listed in touches.json and the record's raw `rejected`.

    WHY (the CalibrateConveyor sim, seed 7, 2026-12-02): one press stalled in free air 9.6 mm over the belt and tripped as a
    contact (stopped_by "force"); with it the fit's crown came out -0.40 mm for a true +1.13 mm and the hover miss tripled, while
    the other 12 belt contacts sat within 0.15 mm of the truth. The detector's false trips are the touch lane's to fix; the fit
    must not trust one contact against all the others whatever the detector does (the real kit saw the same stalls on 12-02).
    Needs 4+ belt contacts (with 3 a plane fits any of them exactly)."""
    import copy
    import itertools

    doc = copy.deepcopy(dict(touch_set))
    doc["touches"] = [dict(t) for t in doc["touches"]]
    belt = [t for t in doc["touches"] if t["surface"] == "belt" and t.get("q_contact_rad") and t.get("tip_nominal_m")]
    for t in belt:
        t.pop("rejected", None)
    if len(belt) < 4:
        return doc
    P = np.array([t["tip_nominal_m"] for t in belt], float)
    best = None
    for i, j, k in itertools.combinations(range(len(P)), 3):
        n = np.cross(P[j] - P[i], P[k] - P[i])
        if np.linalg.norm(n) < 1e-9:
            continue
        n = n / np.linalg.norm(n)
        med = float(np.median(((P - P[i]) @ n) ** 2))
        if best is None or med < best[0]:
            best = (med, n, P[i])
    if best is None:
        return doc
    _, n, p0 = best
    dist = np.abs((P - p0) @ n)
    for t, d in zip(belt, dist):
        if d > gross_m:
            t["rejected"] = (f"{d / MM:.2f} mm off the median plane of the other belt contacts (> {gross_m / MM:g} mm): "
                             "not a belt contact (a free-air trip?)")
    return doc


#: the belt contacts must pin the belt's tilts: their 1-sigma from REFERENCE_CONTACT_SIGMA_M per contact (geometry alone) at most
#: this. WHY 0.013 deg: 3 sigma of tilt over the touched patch's ~0.15 m half-length is 0.10 mm, bed level ruler v2's hover
#: target; a full 4 x 4 grid reads 0.003-0.005 deg, the seed-23 set with a row missing 0.37 deg (setup-routines-fixes, 2026-12-06)
MAX_TILT_SIGMA_DEG = 0.013
REFERENCE_CONTACT_SIGMA_M = 30e-6     # a touch's read noise as sim2real's conveyor tests draw it (the judgement is geometric)
STATION_GAP_M = 0.02                  # contacts closer than this along travel are one station


def belt_fit_refusal(touch_set: Mapping[str, Any], nominal) -> str:
    """"" when the belt contacts alone determine the belt the fit frees, else why not, beginning "refused:".

    Fits the belt contacts alone (labels "belt", every contact at REFERENCE_CONTACT_SIGMA_M) with sim2real's fitter and reads
    each tilt's 1-sigma from that noise through the full inverse (fit.extra["sigma_stated"]: infinite along a direction the
    contacts cannot see). WHY the belt contacts alone (setup-routines-fixes, the power-on sim's seed 23, 2026-12-06): a row of
    press timeouts left the belt contacts at 3 stations along travel, which cannot separate the tilt along travel from the
    idler sag; one rail-top contact - a false trip 13 mm over the rail - then carried the tilt (its leverage 1.0), and the fit
    returned tilt along 2.26 deg off at a stated sigma of 0.016 deg. Rail tops ride on the belt; they must not be what sets it."""
    from sim2real.fit.conveyor_model import ConveyorModel, fit_conveyor

    belt = [t for t in touch_set["touches"] if t.get("surface") == "belt" and t.get("q_contact_rad") and t.get("tip_nominal_m")
            and not t.get("rejected")]
    if len(belt) < 3:
        return f"refused: only {len(belt)} belt contacts (a belt needs 3)"
    P = np.array([t["tip_nominal_m"] for t in belt], float)
    fit = fit_conveyor(P, nominal, labels=["belt"] * len(P), sigma_m=REFERENCE_CONTACT_SIGMA_M)
    u = np.sort(ConveyorModel(nominal).to_uvw(P)[:, 0])
    stations = 1 + int(np.sum(np.diff(u) > STATION_GAP_M))
    if "sigma_stated" not in fit.extra:     # fail closed: a fitter that cannot say how well it is determined is never trusted
        return ("refused: sim2real's fit_conveyor reports no determination (fit.extra['sigma_stated']; sim2real "
                "claude/setup-routines-fixes-local or later)")
    stated = fit.extra["sigma_stated"]
    bad = [(name, math.degrees(stated[key])) for name, key in (("tilt along", "pitch_rad"), ("tilt across", "roll_rad"))
           if key in stated and not math.degrees(stated[key]) <= MAX_TILT_SIGMA_DEG]
    if not bad:
        return ""
    words = ", ".join(f"{name} 1-sigma {sigma:.3f} deg" for name, sigma in bad)
    return (f"refused: the belt contacts do not determine the belt's {' or '.join(n for n, _ in bad)} ({words} from "
            f"{REFERENCE_CONTACT_SIGMA_M / MM * 1e3:.0f} um contacts, over {MAX_TILT_SIGMA_DEG} deg): {len(belt)} belt contacts at "
            f"{stations} stations along travel, fitting {', '.join(fit.free)}; least-seen combination {fit.extra.get('weakest')}. "
            "Touch the belt again over the whole pick area")


def touch_source(out: Path, touch_set: Mapping[str, Any], nominal, kinematics: ArmKinematics, *, arm_kinematics_m: float,
                 label: str, sim_kind: str):
    """The touch source: every contact's probe point (nominal FK of its measured joints), labelled by surface, fitted."""
    from sim2real.fit.conveyor_model import fit_conveyor

    rows = [dict(t) for t in touch_set["touches"] if t.get("q_contact_rad") and not t.get("rejected")]
    if sum(1 for t in rows if t["surface"] == "belt") < 3:
        raise ValueError(f"only {sum(1 for t in rows if t['surface'] == 'belt')} belt contacts: a belt needs 3")
    names = list(touch_set["joint_names"])
    labels = np.array([_labels(t["surface"], t["approach_dir"]) for t in rows], dtype=object)
    sigma = np.array([max(float(t.get("contact_sigma_m") or 3e-5), 1e-5) for t in rows])
    side = np.array([lab.endswith("_side") for lab in labels])
    if side.any() and callable(getattr(kinematics, "contact_point", None)):
        # WHICH part of the claw met a rail's face depends on the rail's height (a leaning jaw meets the face at the rail's top
        # edge): fit the belt and the rail tops first, then read each side contact as the claw's leading point under that
        # rail's top at the joints measured at contact (ArmKinematics.contact_point), then fit everything
        first = fit_conveyor(np.array([t["tip_nominal_m"] for t in rows], float)[~side], nominal, labels=labels[~side],
                             sigma_m=sigma[~side], frame="base_link_commanded")
        for t, lab in zip(rows, labels):
            if not lab.endswith("_side"):
                continue
            rail = lab.split("_")[1]
            u = float(first.model.to_uvw(np.asarray(t["tip_nominal_m"], float))[0])
            face = getattr(first.model, f"{rail}_face_v_m")
            top = first.model.from_uvw([u, face, getattr(first.model, f"{rail}_top_w_m")])
            q = {j: float(t["q_contact_rad"][j]) for j in names}
            t["probe_nominal_m"] = list(t["tip_nominal_m"])
            t["tip_nominal_m"] = [float(v) for v in kinematics.contact_point(q, t["approach_dir"], float(top[2]))]
            t["tip_from"] = (f"the claw's leading point under the {rail} rail's top ({1e3 * float(top[2]):.2f} mm z, from the "
                             "belt + rail-top fit) at the joints measured at contact")
    pts = np.array([t["tip_nominal_m"] for t in rows], float)
    fit = fit_conveyor(pts, nominal, labels=labels, sigma_m=sigma, frame="base_link_commanded")
    rec = fit.record("touch", frame_note=FRAME_NOTES["touch"] + f" ({len(rows)} contacts)", max_inline_points=len(pts))
    (out / "fit_touch.urdf").write_text(fit.model.to_urdf(name="conveyor_fit_touch", frame="base_link"))
    rec["urdf"] = "fit_touch.urdf"
    # each estimate's sigma: the detector's (each touch's intercept sigma through the fit's covariance) and the arm's
    # kinematic error beside it (0 on a twin that is its own nominal model; the real arm's 2.8 mm static at the tool)
    sig = fit.sigma
    detector = {"height_m": sig.get("height_m", 0.0), "tilt_across_rad": sig.get("roll_rad", 0.0),
                "tilt_along_rad": sig.get("pitch_rad", 0.0), "yaw_rad": sig.get("yaw_rad", 0.0),
                "rail_left_m": sig.get("left_face_v_m", 0.0), "rail_right_m": sig.get("right_face_v_m", 0.0)}
    slope = math.atan(arm_kinematics_m / ARM_REACH_M)
    kin = {"height_m": arm_kinematics_m, "tilt_across_rad": slope, "tilt_along_rad": slope, "yaw_rad": slope,
           "rail_left_m": arm_kinematics_m, "rail_right_m": arm_kinematics_m}
    estimates = {k: {"value": float(v), "sigma": float(math.hypot(detector[k], kin[k])),
                     "sigma_parts": {"detector": float(detector[k]), "arm_kinematics": float(kin[k])}}
                 for k, v in rec["evidence_quantities"].items()}
    raw_touches = []
    for t, p in zip(rows, pts):
        raw_touches.append({
            "id": t["name"], "surface": t["surface"], "approach_dir": _round(t["approach_dir"], 9),
            "start_xyz_m": _round(t["start_xyz_m"]), "tip_nominal_m": _round(p),
            "q_contact": [float(t["q_contact_rad"][j]) for j in names], "joint_names": names,
            "contact_sigma_m": float(t.get("contact_sigma_m") or 3e-5), "read": t.get("read", "press-ramp intercept"),
            "run_id": t.get("run", ""), "trace": t.get("trace", "s0"), "contact_s_m": t.get("contact_s_m"),
            "stopped_by": t.get("stopped_by"), "samples": t.get("samples"), "sim_kind": t.get("sim_kind", sim_kind),
            **({"probe_nominal_m": _round(t["probe_nominal_m"]), "tip_from": t["tip_from"]} if t.get("tip_from") else {})})
    raw = {"touches": raw_touches, "arm": "arm_poses.json", "joint_space": "belt_joint_space.json",
           "touch_set": "touches.json", "routine": {"probe_tip_radius_m": 0.0},
           "no_contact": [{"id": t["name"], "surface": t["surface"], "start_xyz_m": t["start_xyz_m"],
                           "stopped_by": t.get("stopped_by")} for t in touch_set["touches"] if not t.get("q_contact_rad")],
           "refused": list(touch_set.get("refused", [])),
           "rejected": [{"id": t["name"], "surface": t["surface"], "tip_nominal_m": t.get("tip_nominal_m"), "why": t["rejected"]}
                        for t in touch_set["touches"] if t.get("rejected")]}
    by = {}
    for t in rows:
        by[t["surface"]] = by.get(t["surface"], 0) + 1
    source = {"id": "touch", "label": label, "through": ["arm_kinematics", "touch_detector"], "estimates": estimates,
              "why_sigma": ("detector: each touch's own press-ramp intercept sigma through the shared fitter's covariance; arm "
                            f"kinematics: {arm_kinematics_m / MM:g} mm at the tool, its slope that over {ARM_REACH_M:g} m"),
              "raw": raw, "fit": rec}
    return source, fit, rows, by


# ------------------------------------------------------------------------------------------------------------ depth

def depth_points(background: Mapping[str, Any]) -> tuple[np.ndarray, dict, np.ndarray, np.ndarray | None]:
    """The background map's pixels in the record frame through the hand-eye estimate: (points, camera_info, depth_m, colour)."""
    with np.load(background["map"], allow_pickle=False) as z:
        d = np.asarray(z["depth_m"], float)
        colour = np.asarray(z["colour"]) if z["colour"].size else None
    K = np.asarray(background["K"], float)
    T = np.asarray(background["T_base_camera"], float)
    H, W = d.shape
    v, u = np.mgrid[0:H, 0:W]
    ok = d > 0
    cam = np.stack([(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d], -1)[ok]
    P = cam @ T[:3, :3].T + T[:3, 3]
    return P, {"size": [int(W), int(H)], "K": K.round(4).tolist()}, d, colour


def depth_source(out: Path, background: Mapping[str, Any], nominal):
    import cv2  # noqa: PLC0415
    from sim2real.fit.conveyor_model import fit_conveyor

    P, info, d, colour = depth_points(background)
    sub = P[:: max(1, len(P) // 40000)]
    fit = fit_conveyor(sub, nominal, labels=None, sigma_m=float(background.get("sigma_m", 0.8e-3)),
                       frame="base_link_via_hand_eye")
    np.save(out / "depth_points_base.npy", sub.astype(np.float32))
    cv2.imwrite(str(out / "depth_mm.png"), np.clip(d * 1000, 0, 65535).astype(np.uint16))
    picture = colour if colour is not None else np.clip((d - d[d > 0].min()) / max(1e-6, np.ptp(d[d > 0])) * 255, 0, 255)
    cv2.imwrite(str(out / "background.png"), np.asarray(picture).astype(np.uint8))
    rec = fit.record("depth", frame_note=FRAME_NOTES["depth"], points_file="depth_points_base.npy")
    (out / "fit_depth.urdf").write_text(fit.model.to_urdf(name="conveyor_fit_depth", frame="base_link"))
    rec["urdf"] = "fit_depth.urdf"
    # the rail edges the fit put between belt and rail top: [x, y, z, side] at a few stations, for the viewers' edge layer
    edges = []
    for side in ("left", "right"):
        face = getattr(fit.model, f"{side}_face_v_m")
        for u in np.linspace(-0.3, 0.3, 7) * nominal.belt_length_m:
            xyz = fit.model.from_uvw([u, face, float(fit.model.belt_w(u, face))])
            edges.append([*map(float, xyz), side])
    T = np.asarray(background["T_base_camera"], float)
    source = {"id": "depth", "label": background.get("label", "Depth camera"), "through": ["hand_eye", "depth_intrinsics"],
              "estimates": {k: {"value": float(v), "sigma": DEPTH_SIGMA[k]} for k, v in rec["evidence_quantities"].items()
                            if k in DEPTH_SIGMA},
              "why_sigma": DEPTH_WHY, "camera_pose": {"translation_m": T[:3, 3].tolist(), "rotation": T[:3, :3].tolist()},
              "camera_pose_label": background.get("hand_eye_label", "hand-eye estimate"),
              "raw": {"depth_mm": "depth_mm.png", "background": "background.png", "points_base": "depth_points_base.npy",
                      "camera_info": info, "edges_m": edges, "map": str(background["map"]),
                      "map_version": background.get("version"), "map_utc": background.get("utc")},
              "fit": rec}
    return source, fit


# ------------------------------------------------------------------------------------------------------------ charuco

def charuco_source(out: Path, charuco: Mapping[str, Any], nominal):
    from sim2real.fit.conveyor_model import fit_board_corners

    frames = charuco["frames"]
    board = fit_board_corners([{"ids": f["ids"], "xyz": f["corners_base_m"]} for f in frames],
                              thickness_m=float(charuco["board_thickness_m"]), frame="base_link_via_hand_eye",
                              edge_margin_m=float(charuco.get("square_m", 0.04)))
    rec = board.record("charuco", nominal, frame_note=FRAME_NOTES["charuco"])
    est = {k: {"value": float(v), "sigma": CHARUCO_SIGMA[k]} for k, v in rec["evidence_quantities"].items() if k in CHARUCO_SIGMA}
    first, last = frames[0], frames[-1]
    raw = {"frames": [{"jog_m": f["jog_m"], "corners_base_m": _round(f["corners_base_m"], 6), "ids": list(f["ids"]),
                       "origin_base_m": f.get("origin_base_m"), "outline_base_m": f.get("outline_base_m"),
                       "picture": f.get("picture")} for f in frames],
           "board_size_m": charuco.get("board_size_m"), "board_thickness_m": charuco["board_thickness_m"],
           "corners_base_m": _round(first["corners_base_m"], 6), "corners_seen": len(first["ids"]),
           "jog_m": float(last["jog_m"]) - float(first["jog_m"]), "board_origin_base_m": first.get("origin_base_m"),
           "board_jogged_origin_base_m": last.get("origin_base_m")}
    return {"id": "charuco", "label": "ChArUco board", "through": ["hand_eye", "board_view"], "estimates": est,
            "why_sigma": CHARUCO_WHY, "raw": raw, "fit": rec}, board


# ------------------------------------------------------------------------------------------------------------ joint space

def joint_space_document(keep, rows: Sequence[Mapping[str, Any]], kinematics: ArmKinematics, *, what: str, fk_note: str,
                         joint_roles: Mapping[str, str] | None, touch_fit) -> dict[str, Any]:
    """bam-belt-joint-space/1, every key of tools/real_belt_joint_space.py's file (sim-only values where it has none)."""
    names = list(kinematics.joint_names)
    n, d = keep.normal, keep.d_m
    model = touch_fit.model
    touches = []
    for t in rows:
        if t["surface"] != "belt":
            continue
        q = {j: float(t["q_contact_rad"][j]) for j in names}
        hull = np.asarray(kinematics.claw_points(q), float)
        low = hull[np.argsort(hull @ n)[:32]]
        touching = hull[int(np.argmin(hull @ n))]
        start, direction = np.asarray(t["start_xyz_m"], float), np.asarray(t["approach_dir"], float)
        direction = direction / np.linalg.norm(direction)
        line = start + float(t["contact_s_m"]) * direction
        cmd = start + float(t.get("s_cmd_at_contact_m", t["contact_s_m"])) * direction
        probe = np.asarray(t["tip_nominal_m"], float)
        q0 = t.get("q_start_rad") or q
        hull0 = np.asarray(kinematics.claw_points({j: float(q0[j]) for j in names}), float)
        touches.append({
            "touch": t["name"], "route_stop": t.get("route_stop"), "run": t.get("run", ""), "points_file": "touches.json",
            "trace": t.get("trace", "s0"), "samples_in_trace": t.get("samples_in_trace"), "read": t.get("read"),
            "why": t.get("why", ""), "contact_s_m": float(t["contact_s_m"]), "t_contact_s": t.get("t_contact_s"),
            "q_contact_rad": q, "q_contact_deg": {j: round(math.degrees(v), 4) for j, v in q.items()},
            "claw_from": t.get("claw_from", "the touch's measured joints"),
            "vertex": t.get("vertex", {"link": "probe", "index": 0, "local_m": None, "fk_vs_recorded_max_m": 0.0}),
            "start_xyz_m": start.tolist(), "approach_dir": direction.tolist(), "fk_measured_vertex_m": probe.tolist(),
            "line_point_m": line.tolist(), "commanded_point_m": cmd.tolist(),
            "s_cmd_at_contact_m": float(t.get("s_cmd_at_contact_m", t["contact_s_m"])),
            "lag_along_line_m": float(t.get("s_cmd_at_contact_m", t["contact_s_m"])) - float(t["contact_s_m"]),
            "offset_from_line_m": (probe - line).tolist(), "fk_minus_commanded_m": (probe - cmd).tolist(),
            "plane_file_point_m": probe.tolist(),
            "start": {"q_rad": {j: float(q0[j]) for j in names}, "s_m": t.get("s_start_m"), "t_s": t.get("t_start_s"),
                      "claw_low_points_m": np.round(hull0[np.argsort(hull0 @ n)[:32]], 7).tolist(),
                      "clearance_m": float(np.min(hull0 @ n) - d),
                      "expected_clearance_from_travel_m": (None if t.get("s_start_m") is None else
                                                           float((float(t["contact_s_m"]) - float(t["s_start_m"]))
                                                                 * abs(float(n @ direction))))},
            "touching_hull_point": {"link": "claw", "index": int(np.argmin(hull @ n)), "xyz_m": touching.tolist()},
            "claw_low_points_m": np.round(low, 7).tolist(), "clearance_at_contact_m": float(np.min(hull @ n) - d),
            "clearance_at_contact_model_m": keep.clearance_of_points(hull),
            "height_vs_line_plane_m": float(model.surface_z(touching[0], touching[1]) - touching[2])})
    centre = np.mean([t["touching_hull_point"]["xyz_m"] for t in touches], axis=0)
    ref = np.asarray(model.nominal.ref_xyz_m, float)
    plane = model.plane()
    a, b, c, dd = (float(v) for v in plane.coef)
    line_z = lambda x, y: -(a * x + b * y + dd) / c  # noqa: E731  (the touch fit's tangent plane at the reference)
    keepout = keep.keepout_dict(under_xy=ref[:2])
    keepout["caveat"] = (f"{len(touches)} belt contacts, {len(touches) - 3} degrees of freedom left over the plane; the "
                         "surface model (crown + sag) is the keep-out, the plane its least-squares stand-in")
    return {
        "schema": "bam-belt-joint-space/1", "stamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "made_by": "robot_skills tasks/conveyor_record.py (the CalibrateConveyor subtree)", "what": what,
        "frame": "base_link (z up)", "joint_order": names, "joint_roles": dict(joint_roles or {}),
        "fk": {"model": fk_note}, "keepout": keepout,
        "line_plane": {"what": "the touch fit's tangent plane at the reference (bam-conveyor-fit/1 plane_coef), z = a x + b y + c",
                       "a": -a / c, "b": -b / c, "c": -dd / c, "z_at_under_c1_m": line_z(*ref[:2]),
                       "z_at_patch_centre_m": line_z(centre[0], centre[1])},
        "measured_minus_line_plane_m": {"at_patch_centre": float((keep.d_m - n[0] * centre[0] - n[1] * centre[1]) / n[2]
                                                                 - line_z(centre[0], centre[1])),
                                        "at_under_c1": float((keep.d_m - n[0] * ref[0] - n[1] * ref[1]) / n[2] - line_z(*ref[:2]))},
        "touches": touches, "links": list(kinematics.links),
        "every_contact": [{"touch": t["name"], "surface": t["surface"], "q_contact_rad": dict(t["q_contact_rad"])} for t in rows],
        "inputs_sha256": {}}


# ------------------------------------------------------------------------------------------------------------ the record

def fit_and_record(out_dir, *, nominal, touch_set: Mapping[str, Any], kinematics: ArmKinematics,
                   background: Mapping[str, Any] | None = None, charuco: Mapping[str, Any] | None = None,
                   captures: Mapping[str, CalibrationCapture] | None = None, cell: str = "", frame: str = "base_link",
                   sim: bool = False, scenario: str = "", arm_kinematics_m: float = 0.0, joint_roles=None,
                   fk_note: str = "the arm's nominal FK", sim_kind: str = "", extra: Mapping[str, Any] | None = None
                   ) -> ConveyorCalibration:
    """Fit every capture given and write the record folder. Returns the subtree's result (ok False with why, never raises
    for a fit that cannot be made: a record with what could be fitted is still written)."""
    from robot_models.results import BeltPlane
    from sim2real.fit.belt_keepout import fit_belt_keepout
    from sim2real.fit.conveyor_model import ConveyorModel

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    touch_set = screen_belt_contacts(touch_set)
    (out / "touches.json").write_text(json.dumps(touch_set, indent=1, default=float) + "\n")
    refusal = belt_fit_refusal(touch_set, nominal)
    if refusal:     # never a silent wrong plane: the tree touches again or stops on this (CalibrateConveyor.xml)
        return ConveyorCalibration(ok=False, detail=refusal, captures={k: c.stamp_utc for k, c in (captures or {}).items()})
    sources, problems = [], []
    if background is not None:
        try:
            sources.append(depth_source(out, background, nominal)[0])
        except Exception as error:  # noqa: BLE001 - one source failing never hides the others
            problems.append(f"depth: {error}")
    if charuco is not None:
        try:
            sources.append(charuco_source(out, charuco, nominal)[0])
        except Exception as error:  # noqa: BLE001
            problems.append(f"charuco: {error}")
    try:
        touch, fit, rows, by = touch_source(
            out, touch_set, nominal, kinematics, arm_kinematics_m=arm_kinematics_m, sim_kind=sim_kind,
            label=f"Touch-off ({len(touch_set['touches'])} touches: "
                  + ", ".join(f"{v} {k}" for k, v in sorted(touch_set.get('by_surface', {}).items())) + ")")
    except Exception as error:  # noqa: BLE001 - no belt from the touches: the result says why, the tree fails on ok=False
        return ConveyorCalibration(ok=False, detail=f"touch: {error}" + (f"; {'; '.join(problems)}" if problems else ""),
                                   captures={k: c.stamp_utc for k, c in (captures or {}).items()})
    sources.append(touch)
    names = list(kinematics.joint_names)
    belt_rows = [t for t in rows if t["surface"] == "belt"]
    keep = fit_belt_keepout({t["name"]: {j: float(t["q_contact_rad"][j]) for j in names} for t in belt_rows},
                            kinematics.claw_points, joint_order=names, surface=fit.model)
    js = joint_space_document(keep, rows, kinematics, what=f"{cell}: the belt contacts as MEASURED JOINTS and the belt as a "
                              "joint-space keep-out in the arm's own chart", fk_note=fk_note, joint_roles=joint_roles,
                              touch_fit=fit)
    (out / "belt_joint_space.json").write_text(json.dumps(js, indent=1) + "\n")
    poses = {"schema": "bam-arm-poses/1",
             "what": "the arm's link poses [x, y, z, qx, qy, qz, qw] (m, record frame; nominal FK) at the joints MEASURED at each contact",
             "links": list(kinematics.links), "meshes": dict(kinematics.meshes),
             "touches": {t["name"]: kinematics.link_poses({j: float(t["q_contact_rad"][j]) for j in names}) for t in rows},
             "runs": {}}
    (out / "arm_poses.json").write_text(json.dumps(poses, separators=(",", ":")) + "\n")
    (out / "cad_belt.urdf").write_text(ConveyorModel(nominal).to_urdf(name="conveyor_cad", frame="base_link"))
    record = {"schema": "bam-calibration-evidence/1", "cell": cell, "stamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "frame": frame, "sim": bool(sim), "scenario": scenario, "cad": {**_nominal_dict(nominal), "belt_urdf": "cad_belt.urdf"},
              "sources": sources,
              "comparison": {"what": "belt top z (record frame, m) under each belt contact: the touch fit vs the depth fit",
                             "rows": _comparison(rows, fit, sources)},
              "provenance": {"made_by": "robot_skills tasks/conveyor_record.py (the CalibrateConveyor subtree)",
                             "joint_space": "belt_joint_space.json", "touch_set": "touches.json",
                             "captures": {k: c.to_dict() for k, c in (captures or {}).items()}, "problems": problems}}
    if extra:
        record.update(dict(extra))
    (out / "evidence.json").write_text(json.dumps(record, indent=1, default=float) + "\n")
    stamps = {k: c.stamp_utc for k, c in (captures or {}).items()}
    until = [c.valid_until_utc() for c in (captures or {}).values()]
    model = fit.model
    belt_res = fit.per_label().get("belt", {})
    rails_seen = [k for k in ("left_face_v_m", "right_face_v_m", "left_top_w_m", "right_top_w_m") if k in fit.free]
    ok = len(belt_rows) >= 3      # touch_source refused fewer; a camera source that failed is named in detail
    detail = (f"{len(belt_rows)} belt contacts + {len(rows) - len(belt_rows)} rail contacts fitted (free: {', '.join(fit.free)}); "
              f"rails seen: {', '.join(rails_seen) or 'none'}" + (f"; problems: {'; '.join(problems)}" if problems else ""))
    return ConveyorCalibration(
        ok=ok, detail=detail, record=str(out / "evidence.json"), joint_space=str(out / "belt_joint_space.json"),
        belt=BeltPlane(plane=model.plane(), frame_id="base_link_commanded", residual_rms_m=belt_res.get("rms_m"), ok=ok,
                       detail="the touch fit's tangent plane at the conveyor's reference point"),
        fit={"params": model.params(), "derived": model.derived(), "evidence_quantities": fit.observed_quantities(),
             "rails_at_ref": model.rails_at(float(model.nominal.ref_xyz_m[0])), "free": list(fit.free),
             "sigma": dict(fit.sigma), "per_label": fit.per_label()},
        touches=by, captures=stamps, valid_until_utc=min(until, key=utc_of) if until else "")


def _comparison(rows, fit, sources) -> list[dict[str, Any]]:
    depth = next((s for s in sources if s["id"] == "depth"), None)
    depth_model = None
    if depth is not None:
        from sim2real.fit.conveyor_model import ConveyorModel

        depth_model = ConveyorModel.from_dict({"nominal": depth["fit"]["nominal"], "params": depth["fit"]["params"]})
    out = []
    for t in rows:
        if t["surface"] != "belt":
            continue
        x, y = (float(v) for v in t["tip_nominal_m"][:2])
        row = {"at": t["name"], "xy_m": [x, y], "touch_measured_joints_z_m": float(t["tip_nominal_m"][2]),
               "touch_fit_z_m": float(fit.model.surface_z(x, y))}
        if depth_model is not None:
            row["depth_fit_z_m"] = float(depth_model.surface_z(x, y))
        out.append(row)
    return out


__all__ = ["ARM_REACH_M", "DEPTH_SIGMA", "GROSS_BELT_M", "TOUCH_SET_SCHEMA", "ArmKinematics", "belt_fit_refusal", "depth_points", "fit_and_record",
           "joint_space_document", "screen_belt_contacts"]
