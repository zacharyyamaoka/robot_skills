"""The CalibrateConveyor subtree on the bam_fb_v2 twin over a HIDDEN conveyor: the sim cell (the tree's robot) and its proof.

    /usr/bin/python3 -I /home/bam/arm_motion_bench/scripts/no_device_run.py -- /home/bam/robot_skills/examples/conveyor_cell_sim.sh --seed 7 --out <record folder> [--again]

The cell is a robot for robot_bt's engine with exactly the calls the subtree's leaves make (robot_skills.tasks.calibrate_conveyor);
the real cell offers the same calls over the touch kit. Sim and real differ only below those calls:

- the hidden conveyor (HiddenConveyor, drawn per seed): sim2real's conveyor model with a height offset, both tilts, a yaw,
  a crown, a sag between idlers and both rails moved (faces and tops) from CAD. The tree is told only CAD (`conveyor_nominal`);
- touch: every planned touch is robot_skills' TouchOffController on sim2real's full-arm MuJoCo contact twin of bam_fb_v2
  (FullArmContactTwinConfig: the closed five-bar, the wrist, the claw's collision primitives, the fitted JMC cogging on J2 / C1),
  at the runner's gains, with the measured J2 / C1 torque noise, the board's 0.01 N.m step and the one-exchange torque lag,
  at 50 Hz (bed_level_calibration_agent tools/fivebar_touch_sim.py's harness, re-made here so the cell needs no box). One twin
  world per touch: its one contact geom is the TRUE local surface that touch meets - the belt's tangent plane under it (the
  crown and sag read locally), the rail top's plane, or the true rail block for a side-face touch;
- background: a D435-class camera ray-cast through its TRUE pose onto the true conveyor (exact belt, faces and tops;
  sim2real tests/test_conveyor_model_fit.py's cast), D400 noise, 1 mm units, holes, fed frame by frame to the REAL builder
  (bam_belt_background's BackgroundBuilder through InProcessBackgroundRequests, what CaptureBackground drives on the rig); the
  map's pixels reach the arm through a hand-eye ESTIMATE a few mm off;
- ChArUco (off by default): a 7 x 5 board's inner corners on the true belt at five jogs, through the hand-eye estimate, with
  PnP-like noise.

The proof (`score`): the record's touch fit against the hidden truth (height, tilts, yaw, crown, sag, each rail's face and
top) and the joint keep-out's hover miss (bed level ruler v2's objective: hover the claw 2 mm over the belt by the keep-out at
points over the pick area, read the TRUE clearance). tests/test_calibrate_conveyor_sim.py holds the thresholds.

Runs with the full-arm twin's Python (robot_skills tests/twins.py's recipe), plus bam_belt_background on PYTHONPATH.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

MM, DEG = 1e-3, math.pi / 180
JOINTS = ("revolute_3", "revolute_6", "revolute_7", "revolute_11", "revolute_14", "revolute_17", "revolute_5")
JOINT_ROLES = {"revolute_3": "J1", "revolute_6": "J2", "revolute_7": "C1", "revolute_11": "W1", "revolute_14": "W2",
               "revolute_17": "W3", "revolute_5": "claw"}
# The probe home (robot_skills tests/test_belt_plane.py _FullArmProbe.home): the claw's orientation every touch holds
HOME = (-0.035, 1.1666, 1.8350, 1.20, 1.40, 0.18, 0.05)
# the cell as drawn, in the twin's world frame (sim2real fullarm_plant: belt centre x 0.35 / y 0.04, 0.45 m between the rails,
# travel along +y; robot_skills test_belt_plane's belt top z 0.082); rails as the bed level box's sim records draw them
CAD = dict(ref_xyz_m=(0.35, 0.04, 0.082), travel_yaw_rad=math.pi / 2, belt_width_m=0.45, rail_inner_m=0.225,
           rail_top_above_belt_m=0.025, rail_top_width_m=0.030, idler_pitch_m=0.30, belt_length_m=0.90, rail_edge_height_m=0.003)
LINKS = ("base_link", "shoulder", "l1", "l2", "hard_stop", "hard_stop_2", "hard_stop_3", "moving_finger", "c1", "c2")
CLAW_BODIES = ("hard_stop_3", "moving_finger")
PROBE_GEOM = "prim_hard_stop_3_1"            # the fixed jaw's box: its lower corner is the claw's lowest belt-colliding point
EPOCH_UTC = dt.datetime(2026, 12, 2, 12, 0, 0, tzinfo=dt.timezone.utc)
# ---- the touch harness (tools/fivebar_touch_sim.py, the touch-driver lane's measured values; cited there) ----
NOISE_NM = {"revolute_6": (0.087, 0.119), "revolute_7": (0.075, 0.096)}   # per-exchange torque sigma (median, p90), measured
LAGGED = ("revolute_3", "revolute_6", "revolute_7")                         # fullarm_jtc SHORT_LAG_IDS: replies one exchange late
QUANT_NM = 0.01
MOVE_KP_SCALE, MOVE_KD_SCALE = 2.5, 4.0                                     # the runner's J2 / C1 gains on the boards' record gains
MOVING_MULT = ((1.0, 1.0), (2.0, 1.5))
UNGATED_NM = {"revolute_6": 1.0, "revolute_7": 0.55}
WATCH = ("revolute_6", "revolute_7")
CAN = {"revolute_3": 11, "revolute_6": 12, "revolute_7": 13, "revolute_11": 14, "revolute_14": 15, "revolute_17": 16}
LOAD_NM_SLOW = {11: 3.139, 12: 1.598, 13: 1.619, 14: 0.164, 15: 0.145, 16: 0.129}
SHORT_LOAD_NM = {11: 7.263, 12: 1.954, 13: 1.798, 14: 0.821, 15: 1.284, 16: 0.236}
MESHES = {n: f"../fivebar-cell-rails/arm_links/{n}.glb" for n in LINKS}   # the bed level box's arm CAD (private), beside the record


# =============================================================================================================== the truth

@dataclass(frozen=True)
class HiddenConveyor:
    """The world the tree is not told: the conveyor's true model (sim2real fit/conveyor_model params, deltas from CAD for the
    pose, absolute for the shape and rails), the camera's true mounting error and the hand-eye estimate's error."""

    seed: int
    params: dict
    camera_error: dict
    hand_eye_error: dict

    def model(self):
        from sim2real.fit.conveyor_model import ConveyorModel

        return ConveyorModel(nominal(), **self.params)


def nominal():
    from sim2real.fit.conveyor_model import ConveyorNominal

    return ConveyorNominal(**CAD)


def draw_world(seed: int) -> HiddenConveyor:
    """A conveyor moved from CAD by what a real install does: ~+-3 mm, ~+-0.5 deg, a crown and an idler sag, rails off by mm."""
    rng = np.random.default_rng([seed, 2026_12_02])
    phase = rng.uniform(0, 2 * np.pi)
    sag = rng.uniform(0.3, 0.8) * MM
    params = {"height_m": rng.uniform(-3, 3) * MM, "roll_rad": rng.uniform(-0.5, 0.5) * DEG,
              "pitch_rad": rng.uniform(-0.5, 0.5) * DEG, "yaw_rad": rng.uniform(-0.6, 0.6) * DEG,
              "crown_m": rng.uniform(0.6, 1.2) * MM, "sag_cos_m": sag * math.cos(phase), "sag_sin_m": sag * math.sin(phase),
              "left_face_v_m": CAD["rail_inner_m"] + rng.uniform(-2.5, 2.5) * MM,
              "right_face_v_m": -CAD["rail_inner_m"] + rng.uniform(-2.5, 2.5) * MM,
              "left_top_w_m": rng.uniform(22, 28) * MM, "right_top_w_m": rng.uniform(22, 28) * MM}
    camera = {"xyz_m": tuple(rng.uniform(-5, 5, 3) * MM), "rpy_rad": tuple(rng.uniform(-0.8, 0.8, 3) * DEG)}
    hand_eye = {"xyz_m": (0.5 * MM, -0.4 * MM, 5.0 * MM), "rpy_rad": (-0.15 * DEG, -0.20 * DEG, -0.15 * DEG)}
    return HiddenConveyor(seed, {k: float(v) for k, v in params.items()}, camera, hand_eye)


def _rot(rpy) -> np.ndarray:
    r, p, y = rpy
    cz, sz, cy, sy, cx, sx = math.cos(y), math.sin(y), math.cos(p), math.sin(p), math.cos(r), math.sin(r)
    return (np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1.0]]) @ np.array([[cy, 0, sy], [0, 1.0, 0], [-sy, 0, cy]])
            @ np.array([[1.0, 0, 0], [0, cx, -sx], [0, sx, cx]]))


def _perturb(T, err) -> np.ndarray:
    out = T.copy()
    out[:3, :3] = T[:3, :3] @ _rot(err["rpy_rad"])
    out[:3, 3] = T[:3, 3] + np.asarray(err["xyz_m"])
    return out


def _look_down(eye, x_axis) -> np.ndarray:
    T = np.eye(4)
    z = np.array([0, 0, -1.0])
    x = np.asarray(x_axis, float) - z * (np.asarray(x_axis) @ z)
    x /= np.linalg.norm(x)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, np.cross(z, x), z, eye
    return T


# =============================================================================================================== the arm

class FivebarNominal:
    """The nominal bam_fb_v2 copy the controller, the planner's reach and the record are given: CAD FK of one claw vertex,
    point IK on the working branch with the claw's home orientation held, the nominal gravity torques, the claw's
    belt-colliding hull (every box corner and cylinder rim of the claw's bodies that can touch the belt) and every link's pose.
    The vertex is the probe corner (the claw's lowest belt-colliding point); a side touch holds the claw turned (claw_lead).
    (robot_skills tests/test_belt_plane.py _FullArmProbe and the bed level box's FivebarCopy, with a choosable vertex.)"""

    def __init__(self, home=HOME, vertex: tuple[str, tuple] | None = None, yaw_deg: float = 0.0) -> None:
        from robot_controllers.bench.fivebar import _Chain
        from sim2real.sim.homing import fullarm_plant as stock

        self.joint_names = stock.JOINTS
        self.home = tuple(home)
        self._model = stock.build_rig().model
        self._chain = _Chain(self._model)
        self._claw = int(self._model.joint(stock.CLAW).qposadr[0])
        m = self._model
        belt = m.geom(stock.BELT).id
        bodies = {m.body(b).id for b in CLAW_BODIES}
        self._hull_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies and m.geom_type[g] in (5, 6) and bool(
            (m.geom_contype[g] & m.geom_conaffinity[belt]) or (m.geom_conaffinity[g] & m.geom_contype[belt]))]
        self._ranges = np.array([m.jnt_range[m.joint(n).id] for n in self.joint_names])
        if vertex is None:
            g = m.geom(PROBE_GEOM).id
            self._close(np.array(self.home))
            R = self._chain.data.geom_xmat[g].reshape(3, 3)
            vertex = (PROBE_GEOM, tuple(float(v) for v in np.sign(-R[2]) * m.geom_size[g]))
        self.vertex = (vertex[0], tuple(vertex[1]))
        self._vg = m.geom(self.vertex[0]).id
        self._vlocal = np.asarray(self.vertex[1], float)
        self._orientation = self._point_and_orientation(np.array(self.home))[1]
        if yaw_deg:   # hold the claw turned about the vertical (a side touch: claw_lead's WHY)
            from scipy.spatial.transform import Rotation

            self._orientation = Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix() @ self._orientation

    def _close(self, angles) -> None:
        self._chain.qpos0[self._claw] = angles[-1]
        self._chain.close(angles[:-1])

    def _point_and_orientation(self, angles):
        self._close(angles)
        data = self._chain.data
        R = data.geom_xmat[self._vg].reshape(3, 3).copy()
        return data.geom_xpos[self._vg] + R @ self._vlocal, R

    def _angles(self, joints) -> np.ndarray:
        return np.array([joints[n] for n in self.joint_names])

    def tool_position(self, joints):
        return self._point_and_orientation(self._angles(joints))[0]

    def gravity_effort(self, joints):
        import mujoco

        self.tool_position(joints)
        data = self._chain.data
        mujoco.mj_forward(self._model, data)
        arm = self._chain.selection().T @ data.qfrc_bias
        return dict(zip(self.joint_names, (*arm, data.qfrc_bias[self._claw]), strict=True))

    def inverse_kinematics(self, point, seed=None):
        from scipy.optimize import least_squares
        from scipy.spatial.transform import Rotation

        point = np.asarray(point, float)

        def residual(drives):
            position, orientation = self._point_and_orientation(np.r_[drives, self.home[-1]])
            return np.r_[position - point, 0.1 * Rotation.from_matrix(self._orientation.T @ orientation).as_rotvec()]

        initial = self.home[:-1] if seed is None else [seed[n] for n in self.joint_names[:-1]]
        sol = least_squares(residual, initial, xtol=3e-12, ftol=3e-12, gtol=3e-12)
        if np.linalg.norm(sol.fun) > 1e-7:
            raise ValueError(f"the claw vertex cannot reach {tuple(np.round(point, 4))}")
        return dict(zip(self.joint_names, (*sol.x, self.home[-1]), strict=True))

    def within_limits(self, joints, margin_rad: float = 3 * DEG) -> str:
        q = self._angles(joints)
        for name, v, (lo, hi) in zip(self.joint_names, q, self._ranges):
            if name == self.joint_names[-1]:
                continue      # the claw: held where it is (closed at home), never moved by a touch
            if not lo + margin_rad <= v <= hi - margin_rad:
                return f"{JOINT_ROLES[name]} {math.degrees(v):+.1f} deg outside [{math.degrees(lo):+.1f}, {math.degrees(hi):+.1f}] - 3 deg"
        return ""

    def claw_points(self, joints) -> np.ndarray:
        self._close(self._angles(joints))
        data, m = self._chain.data, self._model
        signs = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], float)
        ang = np.linspace(0, 2 * np.pi, 36, endpoint=False)
        out = []
        for g in self._hull_geoms:
            R, size = data.geom_xmat[g].reshape(3, 3), m.geom_size[g]
            if m.geom_type[g] == 6:
                local = signs * size
            else:   # a cylinder: its two rims (its extreme points)
                local = np.vstack([np.stack([size[0] * np.cos(ang), size[0] * np.sin(ang), np.full_like(ang, z)], -1)
                                   for z in (-size[1], size[1])])
            out.append(data.geom_xpos[g] + local @ R.T)
        return np.vstack(out)

    def claw_edges(self, joints) -> np.ndarray:
        """The claw's belt-colliding primitives as straight edges (n, 2, 3): every box edge, and each cylinder as 72 lines
        along its side (its rims' points joined)."""
        self._close(self._angles(joints))
        data, m = self._chain.data, self._model
        out = []
        for g in self._hull_geoms:
            R, size, c = data.geom_xmat[g].reshape(3, 3), m.geom_size[g], data.geom_xpos[g]
            if m.geom_type[g] == 6:
                for a in (-1, 1):
                    for b in (-1, 1):
                        for k in range(3):
                            lo, hi = np.zeros(3), np.zeros(3)
                            lo[k], hi[k] = -1.0, 1.0
                            lo[(k + 1) % 3] = hi[(k + 1) % 3] = a
                            lo[(k + 2) % 3] = hi[(k + 2) % 3] = b
                            out.append([c + R @ (lo * size), c + R @ (hi * size)])
            else:
                for ang in np.linspace(0, 2 * np.pi, 72, endpoint=False):
                    x, y = size[0] * np.cos(ang), size[0] * np.sin(ang)
                    out.append([c + R @ np.array([x, y, -size[1]]), c + R @ np.array([x, y, size[1]])])
        return np.asarray(out)

    def support_below(self, joints, direction, below_z: float) -> np.ndarray:
        """The claw's point furthest along `direction` (horizontal part) of everything at or under `below_z`: every edge
        clipped at that height, exactly (a slanted jaw's support under a rail's top is where its edge crosses the top)."""
        E = self.claw_edges(joints)
        d = np.array([direction[0], direction[1], 0.0], float)
        d /= np.linalg.norm(d)
        a, b = E[:, 0], E[:, 1]
        pts = [a[a[:, 2] <= below_z], b[b[:, 2] <= below_z]]
        cross = (a[:, 2] - below_z) * (b[:, 2] - below_z) < 0
        f = (below_z - a[cross, 2]) / (b[cross, 2] - a[cross, 2])
        pts.append(a[cross] + f[:, None] * (b[cross] - a[cross]))
        P = np.vstack(pts)
        if not len(P):
            raise ValueError(f"no part of the claw is under {below_z:.4f} m")
        return P[int(np.argmax(P @ d))]

    def contact_point(self, joints, approach, below_z: float) -> np.ndarray:
        """Where a sideways touch along `approach` met a rail whose top is at `below_z`: the claw's point furthest along the
        approach of those under the rail's top, at the joints measured at contact (the first point of the rigid claw to enter
        the rail block). WHY: the jaws lean (claw_lead), so the corner that leads a downward touch is not what meets a face;
        which edge did depends on the rail's height, which the rail-top touches measure."""
        return self.support_below(joints, approach, below_z)

    def link_poses(self, joints) -> list[list[float]]:
        self._close(self._angles(joints))
        data, m = self._chain.data, self._model
        rows = []
        for name in LINKS:
            b = m.body(name).id
            w, x, y, z = (float(v) for v in data.xquat[b])
            rows.append([*(round(float(v), 6) for v in data.xpos[b]), round(x, 6), round(y, 6), round(z, 6), round(w, 6)])
        return rows

    # the record's kinematics protocol (robot_skills tasks/conveyor_record.ArmKinematics)
    @property
    def links(self):
        return LINKS

    @property
    def meshes(self):
        return MESHES


def claw_lead(rd: FivebarNominal, q, approach, band_m: float) -> float:
    """How far (m) the claw reaches past its probe corner, horizontally toward a face it approaches along `approach`, over
    the claw's edges within `band_m` of its lowest point (the part low enough to meet a rail). WHY (found on this twin,
    2026-12-02): the jaws lean ~11 deg and no turn of the claw makes its lowest corner lead sideways (8-40 mm of lead at
    every yaw, measured on the box edges); moved straight across, the rail's TOP EDGE met a jaw's slanted face 13 mm up and
    read the face 2.6 mm early. So a side touch starts this much further back, and the record reads WHICH edge touched from
    the measured rail top (FivebarNominal.contact_point)."""
    low = float(np.min(rd.claw_edges(q)[..., 2]))
    point = rd.support_below(q, approach, low + band_m)
    flat = np.array([approach[0], approach[1], 0.0], float)
    flat /= np.linalg.norm(flat)
    return float((point - np.asarray(rd.tool_position(q))) @ flat)


# =============================================================================================================== the touch twin

def safety_trip():
    from robot_skills.skills.calibrate.touch_off import SafetyTrip

    # the rig's levels (bam_ws fullarm_jtc LOAD_NM_SLOW / SHORT_LOAD_NM); the wrists' long level x2 IN THE TWIN ONLY (its wrist
    # friction model leaves ~0.17 N.m on W1 while the five-bar retracts; tools/fivebar_touch_sim.py's WHY)
    return SafetyTrip(load_nm={j: LOAD_NM_SLOW[c] * (2.0 if c >= 14 else 1.0) for j, c in CAN.items()},
                      short_nm={j: SHORT_LOAD_NM[c] for j, c in CAN.items()})


# W1 watched too, at the rig's own W1 levels (bam_ws memory belt-touch-window, 2026-12-02: the real kit's belt homing read every
# point on W1's onset - a "soft stop" at 0.15 N.m when the tool never stalled, the contact detector at 0.393 N.m). WHY
# (setup-routines-fixes, the power-on sim's seed 23, 2026-12-06): on a side touch the claw meets the rail face and the soft wrist
# yields - the commanded extra lead went into W1 (0.2 -> 1.0 deg) while J2 / C1's lead did not grow, so a touch watching J2 / C1
# alone pressed the face unread until the press timeout (rs0, rs1, rt1 on both flights).
W1_STOP_NM, W1_UNGATED_NM = 0.15, 0.393


def touch_settings() -> dict:
    """The touch-driver lane's default touch (bed level eab93c7, [ba1256]'s review): one sample, 2 mm/s, trip at 0.35 N.m on
    J2 / C1 plus the ungated line, W1 at the rig's levels, a 4 N push, the 5 s press timeout."""
    return {"stop_residual_nm": {**dict.fromkeys(WATCH, 0.35), "revolute_11": W1_STOP_NM},
            "ungated_stop_nm": {**UNGATED_NM, "revolute_11": W1_UNGATED_NM}, "safety": safety_trip(),
            "speed_m_s": 0.002, "samples": 1, "push_force_n": 4.0, "max_force_n": 6.0, "stall_fraction": 0.3}


def _open_contact_twin(world):
    """sim2real's full-arm contact twin of bam_fb_v2 as a robot_msgs HardwareInterface (robot_skills tests/twins.py's recipe)."""
    from bam_cad_descriptions.registry import find
    from robot_msgs.control import HardwareInterface, JointTable, Servo
    from robot_msgs.robot import RobotConfig
    from sim2real.hardware import FullArmContactTwinConfig
    from sim2real.hardware.fivebar_twin import BAM_JOINT_ROLES

    record = find("bam_fb_v2")
    record.root(fetch=False)
    description = record.robot_description()
    table = JointTable(joints={j: Servo(can_id=record.roles[r.upper()]) for j, r in BAM_JOINT_ROLES.items()})
    return HardwareInterface.from_robot_description(description, FullArmContactTwinConfig(world),
                                                    config=RobotConfig.for_hardware(description.name, table))


class _FiftyHz:
    """The twin at the real exchange's rate: each write held for two 10 ms twin ticks."""

    def __init__(self, hw):
        self.hw, self.joint_names, self.period_s = hw, hw.joint_names, 2 * hw.period_s

    def read(self):
        return self.hw.read()

    def write(self, command):
        self.hw.write(command)
        self.hw.read()
        self.hw.write(command)


def contact_geom(truth, touch: dict) -> dict:
    """The one contact geom of this touch's twin world (pos, quat as wxyz, half size), from the TRUTH: a box whose top face is
    the true belt's tangent plane under the touch, the true rail top's plane, or the true rail block (a side touch)."""
    R = truth.rotation()
    start = np.asarray(touch["start_xyz_m"], float)
    u, v, _ = truth.to_uvw(start)
    surface = touch["surface"]
    if surface == "belt":
        x, y = start[:2]
        h = 1e-4
        z = float(truth.surface_z(x, y))
        gx = (float(truth.surface_z(x + h, y)) - float(truth.surface_z(x - h, y))) / (2 * h)
        gy = (float(truth.surface_z(x, y + h)) - float(truth.surface_z(x, y - h))) / (2 * h)
        n = np.array([-gx, -gy, 1.0])
        n /= np.linalg.norm(n)
        top = np.array([x, y, z])
    elif surface.endswith("_top"):
        side = surface.split("_")[1]
        n = R[:, 2]
        top = truth.from_uvw([u, v, getattr(truth, f"{side}_top_w_m")])
    else:
        side = surface.split("_")[1]
        face, w_top = getattr(truth, f"{side}_face_v_m"), getattr(truth, f"{side}_top_w_m")
        width = truth.nominal.rail_top_width_m
        s = 1.0 if side == "left" else -1.0
        centre = truth.from_uvw([u, face + s * width / 2, (w_top - 0.020) / 2])
        return {"pos": centre.tolist(), "R": R.tolist(), "half": [0.10, width / 2, (w_top + 0.020) / 2]}
    x_axis = R[:, 0] - n * (R[:, 0] @ n)
    x_axis /= np.linalg.norm(x_axis)
    Rb = np.stack([x_axis, np.cross(n, x_axis), n], 1)
    half = [0.10, 0.10, 0.05]
    return {"pos": (top - n * half[2]).tolist(), "R": Rb.tolist(), "half": half}


def servo_stiffness_n_m(rd, q, kp_nm_per_rev, direction) -> float:
    """The tool's stiffness ALONG the approach from the J2 / C1 PD gains at q: d^T pinv(J)^T Kq pinv(J) d (the bed level box's
    vertical one, servo_stiffness_n_m, generalised to a sideways touch)."""
    base = np.asarray(rd.tool_position(q), float)
    J = np.zeros((3, 2))
    for c, j in enumerate(WATCH):
        m = dict(q)
        m[j] += 1e-6
        J[:, c] = (np.asarray(rd.tool_position(m), float) - base) / 1e-6
    Kq = np.diag([kp_nm_per_rev[j] / (2 * math.pi) for j in WATCH])
    Jp = np.linalg.pinv(J)
    d = np.asarray(direction, float)
    return float(d @ (Jp.T @ Kq @ Jp) @ d)


def _touch_job(job: dict) -> dict:
    """One touch on its own contact-twin world (a worker process): the controller's call, its events, the truth's contact."""
    import mujoco
    from robot_skills.skills.calibrate.touch_off import Touch, TouchOffSpec, run_touch_off
    from sim2real.hardware import FullArmContactWorld
    from sim2real.sim.homing import fullarm_plant as stock

    touch = Touch(**{**job["touch"], "start_xyz_m": tuple(job["touch"]["start_xyz_m"]),
                     "approach_dir": tuple(job["touch"]["approach_dir"]), "via_xyz_m": ()})
    rd = FivebarNominal(HOME, None, float((job["vertex"] or {}).get("yaw_deg", 0.0)))
    q0 = np.array([rd.inverse_kinematics(touch.start_xyz_m)[n] for n in JOINTS])
    rd = FivebarNominal(tuple(q0))              # hold the start's orientation (the probe corner) through the touch
    j1, j2, c1, w1, w2, w3, claw = np.degrees(q0)
    # the stock ArmStart's conventions (tools/fivebar_touch_sim.py run_one)
    start = stock.ArmStart("touch start", j2 + 90.0, c1 + 137.45861811322, (w1, w2, w3), claw, knee=-1, j1_deg=j1)
    world = FullArmContactWorld(start=start, belt_top_m=None, start_held=True, settle_s=0.0, cogging=True,
                                encoder_offset=dict.fromkeys(JOINTS, 0.0))
    rng = np.random.default_rng([job["seed"], 7])
    noise = {j: float(rng.uniform(m, 1.5 * p90)) for j, (m, p90) in NOISE_NM.items()}
    moving = int(rng.integers(0, 2))
    solref = float(np.exp(rng.uniform(np.log(0.002), np.log(0.02))))
    lag = {"prev": None}
    idx = {j: JOINTS.index(j) for j in JOINTS}

    def effort_filter(effort):
        effort = np.array(effort, float)
        prev, lag["prev"] = lag["prev"], effort.copy()
        if prev is not None:
            for j in LAGGED:
                effort[idx[j]] = prev[idx[j]]
        for j, sigma in noise.items():
            effort[idx[j]] += sigma * rng.standard_normal()
        return np.round(effort / QUANT_NM) * QUANT_NM

    truth = {"t": [], "contact": [], "force": []}
    with _open_contact_twin(world) as hw:
        plant = hw.backend.plant
        model = plant.rig.model
        g = model.geom(stock.BELT).id
        geom = job["geom"]
        model.geom_size[g] = geom["half"]
        model.geom_pos[g] = geom["pos"]
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, np.asarray(geom["R"], float).ravel())
        model.geom_quat[g] = quat
        model.geom_sameframe[g] = mujoco.mjtSameFrame.mjSAMEFRAME_NONE
        model.geom_solref[g] = (solref, 1.0)
        # WHY bypass the midphase: the compiled static tree bounds the stock belt pose and can drop pairs after a move
        model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_MIDPHASE)
        mujoco.mj_forward(model, plant.sim.data)
        kp = {}
        for role, joint in (("J2", "revolute_6"), ("C1", "revolute_7")):
            state = plant.sim.states[role]
            cfg = state.drive.config
            state.drive = replace(state.drive, config=replace(cfg, kp=cfg.kp * MOVE_KP_SCALE * MOVING_MULT[moving][0],
                                                             kd=cfg.kd * MOVE_KD_SCALE * MOVING_MULT[moving][1]))
            kp[joint] = cfg.kp * MOVE_KP_SCALE * MOVING_MULT[moving][0]
        stiffness = servo_stiffness_n_m(rd, dict(zip(JOINTS, q0)), kp, touch.approach_dir)
        spec = TouchOffSpec(touches=(touch,), **{**job["settings"], "safety": safety_trip()},
                            servo_stiffness_n_m=stiffness, max_travel_m=job["travel_m"])

        data = plant.sim.data

        def on_tick(t, state, controller):
            truth["t"].append(t)
            touching = [k for k in range(data.ncon) if g in (data.contact[k].geom1, data.contact[k].geom2)]
            truth["contact"].append(bool(touching))
            if touching and "first" not in truth:      # the truth's first contact: which arm geom, where (the oracle's view)
                c = data.contact[touching[0]]
                other = c.geom2 if c.geom1 == g else c.geom1
                R = data.geom_xmat[other].reshape(3, 3)
                signs = np.array([[a, b, cc] for a in (-1, 1) for b in (-1, 1) for cc in (-1, 1)], float)
                truth["first"] = {"t_s": t, "geom": model.geom(other).name, "pos": [float(v) for v in c.pos], "dist": float(c.dist),
                                  "tool": [float(v) for v in rd.tool_position(dict(zip(JOINTS, state.position)))],
                                  "corners": (data.geom_xpos[other] + (signs * model.geom_size[other]) @ R.T).round(5).tolist()}

        wall = time.time()
        controller = run_touch_off(_FiftyHz(hw), rd, spec, effort_filter=effort_filter, on_tick=on_tick, max_s=240.0)
    call = controller.calls[0] if controller.calls else None
    t, contact = np.asarray(truth["t"]), np.asarray(truth["contact"])
    first = float(t[np.argmax(contact)]) if contact.any() else None
    return {"name": touch.name, "call": call, "events": [e for e in controller.events if e["kind"] != "start"][:200],
            "safety": controller.safety_tripped and {k: v for k, v in controller.safety_tripped.items() if k != "positions"},
            "wall_s": time.time() - wall, "sim_s": float(t[-1]) if len(t) else 0.0, "first_contact_t_s": first,
            "stiffness_n_m": stiffness, "noise_nm": noise, "solref_s": solref, "vertex": job["vertex"],
            "truth_first_contact": truth.get("first")}


# =============================================================================================================== the camera

def raycast(truth, o, dirs) -> np.ndarray:
    """Range along each ray to the truth's first surface: the crowned, sagging belt between the faces, each rail's vertical
    inner face and flat top, else the floor. Exact per surface in belt coordinates (sim2real tests/test_conveyor_model_fit.py's
    cast: a heightfield ray-march puts face pixels on the wrong side of the face)."""
    n = truth.nominal
    R = truth.rotation()
    ob = (np.asarray(o, float) - truth.origin()) @ R
    db = dirs @ R
    best = np.full(dirs.shape[:-1], np.inf)
    t = -ob[2] / db[..., 2]
    for _ in range(6):
        p = ob + db * t[..., None]
        t = (truth.belt_w(p[..., 0], p[..., 1]) - ob[2]) / db[..., 2]
    p = ob + db * t[..., None]
    on = (p[..., 1] < truth.left_face_v_m) & (p[..., 1] > truth.right_face_v_m) & (t > 0) & (np.abs(p[..., 0]) < n.belt_length_m / 2)
    best = np.where(on, t, best)
    for face, top, sgn in ((truth.left_face_v_m, truth.left_top_w_m, 1), (truth.right_face_v_m, truth.right_top_w_m, -1)):
        t = (top - ob[2]) / db[..., 2]
        p = ob + db * t[..., None]
        on = (sgn * (p[..., 1] - face) >= 0) & (sgn * (p[..., 1] - face) <= n.rail_top_width_m) & (t > 0) & (
            np.abs(p[..., 0]) < n.belt_length_m / 2)
        best = np.where(on & (t < best), t, best)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (face - ob[1]) / db[..., 1]
        p = ob + db * t[..., None]
        on = (p[..., 2] <= top) & (p[..., 2] >= truth.belt_w(p[..., 0], face)) & (t > 0) & np.isfinite(t)
        best = np.where(on & (t < best), t, best)
    floor = (truth.origin()[2] - 0.20 - o[2]) / dirs[..., 2]
    return np.where(np.isfinite(best), best, floor)


class SimCamera:
    """The overhead D435 (424 x 240 depth, 87 deg): TRUE pose = CAD + the world's mounting error; the cell's hand-eye ESTIMATE
    = true + the world's hand-eye error (5 mm, 0.25 deg: what a real one is off by)."""

    SIZE, HFOV_DEG, ABOVE_M = (424, 240), 87.0, 0.62

    def __init__(self, world: HiddenConveyor) -> None:
        w, h = self.SIZE
        f = (w / 2) / math.tan(math.radians(self.HFOV_DEG) / 2)
        self.K = np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1.0]])
        ref = np.asarray(CAD["ref_xyz_m"], float)
        travel = np.array([math.cos(CAD["travel_yaw_rad"]), math.sin(CAD["travel_yaw_rad"]), 0.0])
        self.T_cad = _look_down(ref + np.array([0, 0, self.ABOVE_M]), travel)
        self.T_true = _perturb(self.T_cad, world.camera_error)
        self.T_estimate = _perturb(self.T_true, world.hand_eye_error)
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        self._rays_c = np.stack([(u - self.K[0, 2]) / self.K[0, 0], (v - self.K[1, 2]) / self.K[1, 1], np.ones_like(u, float)], -1)
        self.optical_z = raycast(world.model(), self.T_true[:3, 3], self._rays_c @ self.T_true[:3, :3].T)
        cad = world.model().__class__(nominal())
        cad_hit = self.T_cad[:3, 3] + (self._rays_c @ self.T_cad[:3, :3].T) * raycast(
            cad, self.T_cad[:3, 3], self._rays_c @ self.T_cad[:3, :3].T)[..., None]
        uvw = cad.to_uvw(cad_hit.reshape(-1, 3)).reshape(h, w, 3)
        # the builder's belt mask: CAD's belt, 15 mm inside each drawn rail (what the rig's mask is: the belt as drawn)
        self.belt_mask = (np.abs(uvw[..., 1]) < CAD["rail_inner_m"] - 0.015) & (np.abs(uvw[..., 0]) < 0.4)
        self._kind = np.where(self.belt_mask, 60, 180).astype(np.uint8)

    def frame(self, rng) -> tuple[np.ndarray, np.ndarray]:
        """One depth frame (m; 0 = hole) and its grey picture: D400 sigma = 0.08 z^2 / (f b), a +1 mm range bias, 1 mm units, 2 % holes."""
        z = self.optical_z
        sigma = 0.08 * z ** 2 / (self.K[0, 0] * 0.050)
        d = np.round((z + 0.001 + rng.standard_normal(z.shape) * sigma) / MM) * MM
        d[rng.random(z.shape) < 0.02] = 0.0
        grey = np.clip(self._kind + rng.normal(0, 3, z.shape), 0, 255).astype(np.uint8)
        return d, grey


class _FedRequests:
    """The REAL builder's request client, fed by the sim camera: every status() poll feeds `per_poll` frames 0.2 s apart on
    the stream's own clock (what the live camera does between two polls of the tree)."""

    def __init__(self, cell: SimConveyorCell, per_poll: int = 4) -> None:
        from bam_belt_background.builder import BackgroundBuilder, BuilderConfig
        from bam_belt_background.requests import InProcessBackgroundRequests
        from bam_belt_background.store import BackgroundStore

        self.cell, self.per_poll, self.t = cell, per_poll, 0.0
        self.builder = BackgroundBuilder(BuilderConfig(), BackgroundStore(cell.dir / "background"), belt_mask=cell.camera.belt_mask)
        self.inner = InProcessBackgroundRequests(self.builder, clock=lambda: self.t)
        self.rng = np.random.default_rng([cell.world.seed, 11, cell.backgrounds])

    def start(self):
        return self.inner.start()

    def status(self):
        status = self.builder.status()
        for _ in range(self.per_poll):
            if status.state != "building":
                break
            self.t += 0.2
            depth, grey = self.cell.camera.frame(self.rng)
            status = self.builder.feed(depth, np.repeat(grey[..., None], 3, axis=2), self.t)
        return status

    def cancel(self):
        return self.inner.cancel()


# =============================================================================================================== the cell

class SimConveyorCell:
    """bam_fb_v2 over a hidden conveyor: the robot the CalibrateConveyor subtree runs on in sim (module docstring)."""

    name = "bam_fb_v2 twin over a hidden conveyor"

    def __init__(self, seed: int = 7, *, workdir: str | Path, record_dir: str | Path | None = None, workers: int | None = None,
                 layout=None) -> None:
        from robot_skills.skills.calibrate.conveyor_touch_plan import TouchLayout

        self.world = draw_world(seed)
        self.dir = Path(workdir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.record_dir = Path(record_dir) if record_dir else self.dir / "record"
        self.workers = workers or max(1, min(12, (os.cpu_count() or 2) - 2))
        self.camera = SimCamera(self.world)
        self.joint_names = JOINTS
        # WHY this pick area (u -0.12..+0.22 along travel, v +-0.15 across: x 0.20-0.50, y -0.08-+0.26): where this twin's touch
        # detector reads (seed 7's first run, 2026-12-02: the default touch - 0.35 N.m, 2 mm/s, a 4 N push, 5 s press timeout,
        # proven by the bed level box on x 0.18-0.23 only - stalled in free air or pressed unread at the far rows, y -0.23 and
        # +0.31, and at x 0.165 / 0.535; two of those stalls tripped as false contacts). The detector's tuning across the whole
        # belt is the touch lane's; this run is the subtree's proof, so it stays where the detector holds.
        self.layout = layout or TouchLayout(belt_grid=(4, 4), pick_area_u_m=(-0.12, 0.22), pick_area_v_m=(-0.15, 0.15),
                                            rail_stations=3, rail_u_m=(-0.12, 0.22), side_height_m=0.014,
                                            replan_unread=True)   # the sim cell opts in (TouchLayout.replan_unread's WHY)
        self._offset_s, self._t0 = 0.0, time.monotonic()
        self.homed_stamp = self.now_utc()
        self.hand_eye_stamp = self.now_utc()
        self.backgrounds = 0
        self.touches_flown = 0
        self.touch_runs: list[dict] = []
        self._vertices: dict[str, Any] = {}
        self._rd = None

    # ---- the clock and the context (calibration_capture's rule reads these) ----
    def clock_s(self) -> float:
        return self._offset_s + (time.monotonic() - self._t0)

    def now_utc(self) -> str:
        return (EPOCH_UTC + dt.timedelta(seconds=self.clock_s())).strftime("%Y-%m-%dT%H:%M:%SZ")

    def calibration_context(self) -> dict:
        return {"now_utc": self.now_utc(), "homed": self.homed_stamp, "hand_eye": self.hand_eye_stamp}

    def advance(self, seconds: float) -> None:
        """Time passes (an idle cell)."""
        self._offset_s += float(seconds)

    def rehome(self) -> None:
        """A power cycle and a re-homing: every joint zero may have moved, so a touch set from before says nothing."""
        self.advance(60.0)
        self.homed_stamp = self.now_utc()

    def move_camera(self) -> None:
        self.advance(60.0)
        self.hand_eye_stamp = self.now_utc()

    # ---- background ----
    def background_requests(self):
        self.backgrounds += 1
        return _FedRequests(self)

    def newest_background(self):
        from bam_belt_background.store import BackgroundStore
        from robot_skills.skills.calibrate.calibration_capture import CalibrationCapture

        store = BackgroundStore(self.dir / "background")
        versions = store.versions()
        if not versions:
            return None
        m = store.load(versions[-1])
        return CalibrationCapture("background", stamp_utc=self.now_utc(), valid_on={"hand_eye": self.hand_eye_stamp},
                                  path=str(store.path(versions[-1])), count=1,
                                  detail=f"background v{m.version:04d}, coverage {m.coverage:.3f}",
                                  data={"map": str(store.path(versions[-1])), "version": int(m.version), "utc": m.utc,
                                        "K": self.camera.K.tolist(), "T_base_camera": self.camera.T_estimate.tolist(),
                                        "hand_eye_label": f"the cell's hand-eye estimate ({self.hand_eye_stamp})",
                                        "sigma_m": 0.8e-3, "label": "Depth camera (sim D435, the real background builder)"})

    # ---- ChArUco (off by default) ----
    def charuco_cameras(self):
        return ("cam_a",)

    def run_charuco_sweep(self, sequence):
        """The sweep, simulated at its outcome: a 7 x 5 board (40 mm squares, 3 mm thick) lying on the TRUE belt at five jogs
        along travel, its 24 inner corners seen through the hand-eye estimate with 0.3 mm of PnP-like noise. The sequence's
        devices are not played (no belt or detector twin here); its shape is what the real cell plays."""
        from robot_skills.skills.calibrate.calibration_capture import CalibrationCapture

        truth = self.world.model()
        rng = np.random.default_rng([self.world.seed, 13])
        delta = self.camera.T_estimate @ np.linalg.inv(self.camera.T_true)   # true base -> base through the estimate
        frames = []
        ids = [i for i in range(24)]
        for jog in (-0.20, -0.10, 0.0, 0.10, 0.20):
            local = np.array([[0.04 * (1 + i % 6) - 0.14, 0.04 * (1 + i // 6) - 0.10] for i in ids])
            uv = local + np.array([jog, 0.0])
            w_centre = float(truth.belt_w(jog, 0.0))     # a rigid board rests on the crown
            p = truth.from_uvw(np.c_[uv, np.full(len(uv), w_centre + 0.003)])
            p = p @ delta[:3, :3].T + delta[:3, 3] + rng.normal(0, 0.3 * MM, p.shape)
            frames.append({"jog_m": jog, "ids": ids, "corners_base_m": p.tolist()})
        path = self.dir / f"charuco_{self.now_utc().replace(':', '')}.json"
        doc = {"frames": frames, "board_thickness_m": 0.003, "board_size_m": [0.28, 0.20], "square_m": 0.04}
        path.write_text(json.dumps(doc) + "\n")
        return CalibrationCapture("charuco", stamp_utc=self.now_utc(), valid_on={"hand_eye": self.hand_eye_stamp}, path=str(path),
                                  count=len(frames), detail=f"{len(frames)} jogs x {len(ids)} corners", data={"file": str(path)})

    # ---- touch ----
    def conveyor_nominal(self):
        return nominal()          # CAD only: the hidden truth is never handed to the tree

    def touch_layout(self):
        return self.layout

    def touch_settings(self) -> dict:
        s = touch_settings()
        s.pop("safety")
        return {**s, "safety": safety_trip()}

    def _nominal_arm(self, vertex=None) -> FivebarNominal:
        return FivebarNominal(HOME, vertex)

    def touch_reach(self, touch, travel_m: float):
        """The arm's verdict on one planned touch: the probe corner reaches the start and the end of the travel inside the joint
        ranges (3 deg margin, the claw held). A side touch starts further back by how far the claw leads its corner toward the
        face below the drawn rail top (+3 mm), so the claw's leading edge, not the corner, is the planned standoff away; its
        lowest point stays over the drawn belt."""
        from dataclasses import replace as _replace

        start = np.asarray(touch.start_xyz_m, float)
        d = np.asarray(touch.approach_dir, float)
        rd = FivebarNominal(HOME)
        try:
            q0 = rd.inverse_kinematics(start)
            if touch.surface.endswith("_side"):
                band = CAD["ref_xyz_m"][2] + CAD["rail_top_above_belt_m"] + 0.003 - float(np.min(rd.claw_points(q0)[:, 2]))
                lead = claw_lead(rd, q0, d, band)
                start = start - lead * d
                touch = _replace(touch, start_xyz_m=tuple(round(float(v), 6) for v in start))
                q0 = rd.inverse_kinematics(start, seed=q0)
            q1 = rd.inverse_kinematics(start + travel_m * d, seed=q0)
        except ValueError as error:
            return f"out of reach: {error}"
        limit = rd.within_limits(q0) or rd.within_limits(q1)
        if limit:
            return limit
        low = float(np.min(rd.claw_points(q0)[:, 2])) - CAD["ref_xyz_m"][2]
        if touch.surface.endswith("_side") and low < 0.003:
            return f"the claw's lowest point {1e3 * low:.1f} mm over the drawn belt at the start (< 3)"
        self._vertices[touch.name] = {"yaw_deg": 0.0}
        return touch

    def run_touch_off(self, spec):
        """Each touch on its own contact-twin world, in parallel (one process each): (calls, run names)."""
        truth = self.world.model()
        settings = {k: v for k, v in spec.to_dict().items() if k not in ("touches", "schema", "safety", "servo_stiffness_n_m",
                                                                          "max_travel_m", "up_axis")}
        jobs = [{"touch": {"name": t.name, "start_xyz_m": list(t.start_xyz_m), "approach_dir": list(t.approach_dir),
                           "surface": t.surface},
                 "vertex": self._vertices.get(t.name), "geom": contact_geom(truth, {"start_xyz_m": t.start_xyz_m, "surface": t.surface}),
                 "seed": self.world.seed * 1000 + self.touches_flown + k, "settings": settings, "travel_m": spec.max_travel_m}
                for k, t in enumerate(spec.touches)]
        # WHY + touches_flown (setup-routines-fixes, 2026-12-06): a second flight (CalibrateConveyor's touch-again after a refused
        # fit) draws its own noise, friction and belt softness, as a real second touch would; the first flight's seeds are unchanged
        self.touches_flown += len(jobs)
        with ProcessPoolExecutor(self.workers, max_tasks_per_child=1) as pool:
            results = list(pool.map(_touch_job, jobs))
        self.touch_runs.extend(results)
        stamp = self.now_utc().replace(":", "")
        runs = [f"sim_{stamp}_{r['name']}" for r in results]
        (self.dir / f"touch_runs_{stamp}.json").write_text(json.dumps(
            [{k: v for k, v in r.items() if k != "call"} for r in results], default=float) + "\n")
        return [r["call"] for r in results], runs

    def keep_touch_set(self, document) -> Path:
        path = self.dir / f"touch_set_{self.now_utc().replace(':', '')}.json"
        path.write_text(json.dumps(document, default=float) + "\n")
        return path

    # ---- fit ----
    def fit_conveyor(self, *, background=None, charuco=None, touch_set=None):
        from robot_skills.skills.calibrate.calibration_capture import CalibrationCapture
        from robot_skills.tasks.conveyor_record import fit_and_record

        caps = {k: CalibrationCapture.of(v) for k, v in (("background", background), ("charuco", charuco), ("touch", touch_set))}
        caps = {k: v for k, v in caps.items() if v is not None}
        touch_doc = json.loads(Path(caps["touch"].path).read_text())
        bg = dict(caps["background"].data) if "background" in caps else None
        ch = json.loads(Path(caps["charuco"].path).read_text()) if "charuco" in caps else None
        self._rd = self._rd or FivebarNominal(HOME)
        truth = self.world.model()
        (self.record_dir).mkdir(parents=True, exist_ok=True)
        (self.record_dir / "truth_belt.urdf").write_text(truth.to_urdf(name="conveyor_truth", frame="base_link"))
        extra = {"truth": {"quantities": truth.evidence_quantities(), "params": truth.params(), "derived": truth.derived(),
                           "belt_urdf": "truth_belt.urdf",
                           "surface": {"what": "the true belt top on a grid (rows along travel, columns across)",
                                       "xyz_m": np.round(truth.surface_grid(15, 11), 6).tolist()},
                           "rail_top_above_belt_m": {"left": truth.derived()["left_top_above_belt_m"],
                                                     "right": truth.derived()["right_top_above_belt_m"]},
                           "camera_pose": {"translation_m": self.camera.T_true[:3, 3].tolist(),
                                           "rotation": self.camera.T_true[:3, :3].tolist()},
                           "what": f"sim only, seed {self.world.seed}: written beside the fit, never read by it"}}
        return fit_and_record(self.record_dir, nominal=nominal(), touch_set=touch_doc, kinematics=self._rd, background=bg,
                              charuco=ch, captures=caps, cell=self.name, frame="base_link", sim=True,
                              scenario=f"hidden conveyor seed {self.world.seed}: {_truth_words(self.world)}",
                              arm_kinematics_m=0.0, joint_roles=JOINT_ROLES,
                              fk_note="the twin's nominal CAD FK (examples/conveyor_cell_sim.py FivebarNominal: sim2real fullarm_plant's "
                                      "model, the closed five-bar by robot_controllers' chain; claw hull = its belt-colliding primitives)",
                              sim_kind="contact twin (robot_skills touch_off on the bam_fb_v2 full-arm MuJoCo twin, the true local surface)",
                              extra=extra)


def _truth_words(world: HiddenConveyor) -> str:
    p = world.params
    return (f"height {p['height_m'] / MM:+.2f} mm, roll {p['roll_rad'] / DEG:+.3f} deg, pitch {p['pitch_rad'] / DEG:+.3f} deg, "
            f"yaw {p['yaw_rad'] / DEG:+.3f} deg, crown {p['crown_m'] / MM:.2f} mm, sag {math.hypot(p['sag_cos_m'], p['sag_sin_m']) / MM:.2f} mm, "
            f"faces {(p['left_face_v_m'] - CAD['rail_inner_m']) / MM:+.2f} / {(p['right_face_v_m'] + CAD['rail_inner_m']) / MM:+.2f} mm, "
            f"tops {p['left_top_w_m'] / MM:.1f} / {p['right_top_w_m'] / MM:.1f} mm")


# =============================================================================================================== the proof

def _face_at_ref(model, side: str) -> tuple[float, float]:
    """Where a rail's inner face (at its edge height) and its top cross the CAD across-line through the reference: (the
    across coordinate in CAD's belt frame, m; the top's z, m). Frame-independent, so a fit and the truth compare directly."""
    cad = model.__class__(nominal())
    face, top = getattr(model, f"{side}_face_v_m"), getattr(model, f"{side}_top_w_m")
    s = 1.0 if side == "left" else -1.0

    def cad_u(u):
        return cad.to_uvw(model.from_uvw([u, face, float(model.belt_w(u, face)) + model.nominal.rail_edge_height_m]))[0]

    u0, u1 = -0.1, 0.1
    a, b = cad_u(u0), cad_u(u1)
    u = u0 + (0 - a) * (u1 - u0) / (b - a)
    face_cad = cad.to_uvw(model.from_uvw([u, face, float(model.belt_w(u, face)) + model.nominal.rail_edge_height_m]))
    top_xyz = model.from_uvw([u, face + s * model.nominal.rail_top_width_m / 2, top])
    return float(face_cad[1]), float(top_xyz[2])


def hidden_truth_table(world: HiddenConveyor, fit_params: dict) -> list[dict]:
    """The touch fit vs the truth, quantity by quantity (mm and deg; error = fit - truth)."""
    from sim2real.fit.conveyor_model import ConveyorModel

    truth = world.model()
    fit = ConveyorModel(nominal(), **fit_params)
    dt_, df = truth.derived(), fit.derived()
    rows = [("belt height at the reference", "mm", dt_["height_at_ref_m"] / MM, df["height_at_ref_m"] / MM),
            ("belt tilt across (left up)", "deg", dt_["tilt_left_rad"] / DEG, df["tilt_left_rad"] / DEG),
            ("belt tilt along", "deg", dt_["tilt_along_rad"] / DEG, df["tilt_along_rad"] / DEG),
            ("travel direction (yaw)", "deg", dt_["yaw_rad"] / DEG, df["yaw_rad"] / DEG),
            ("crown", "mm", dt_["crown_m"] / MM, df["crown_m"] / MM),
            ("idler sag amplitude", "mm", dt_["sag_amplitude_m"] / MM, df["sag_amplitude_m"] / MM)]
    for side in ("left", "right"):
        tf, tt = _face_at_ref(truth, side)
        ff, ft = _face_at_ref(fit, side)
        rows.append((f"{side} rail inner face (across, at the reference)", "mm", tf / MM, ff / MM))
        rows.append((f"{side} rail top (z, at the reference)", "mm", tt / MM, ft / MM))
    return [{"quantity": q, "unit": u, "truth": t, "recovered": r, "error": r - t} for q, u, t, r in rows]


def hover_miss(world: HiddenConveyor, joint_space_file, *, clearance_m: float = 0.002, grid=(5, 5), rd=None) -> dict:
    """Bed level ruler v2's objective on this cell: hover the claw `clearance_m` over the belt BY THE JOINT KEEP-OUT at a grid of
    commanded points over the touched belt patch (the claw's home orientation, the commanded vertical), then read the TRUE
    clearance of the claw's hull over the true belt. The twin's arm is its own nominal model, so the miss is the keep-out's."""
    from sim2real.fit.belt_keepout import load

    keep = load(joint_space_file)
    truth = world.model()
    rd = rd or FivebarNominal(HOME)
    contacts = np.array([rd.tool_position(q) for q in keep.contacts.values()])
    xs = np.linspace(contacts[:, 0].min(), contacts[:, 0].max(), grid[0])
    ys = np.linspace(contacts[:, 1].min(), contacts[:, 1].max(), grid[1])
    rows, skipped = [], 0
    for x in xs:
        for y in ys:
            z = float(truth.nominal.ref_xyz_m[2]) + clearance_m + 0.003
            try:
                q = rd.inverse_kinematics((x, y, z))
                for _ in range(4):
                    c = keep.clearance(q, rd.claw_points)
                    if abs(c - clearance_m) < 1e-7:
                        break
                    z -= c - clearance_m
                    q = rd.inverse_kinematics((x, y, z), seed=q)
            except ValueError:
                skipped += 1        # a corner of the touched patch's box the claw cannot hover at (out of reach): not scored
                continue
            hull = rd.claw_points(q)
            true_c = float(np.min(hull[:, 2] - truth.surface_z(hull[:, 0], hull[:, 1])))
            rows.append({"x": float(x), "y": float(y), "planned_m": float(keep.clearance(q, rd.claw_points)), "true_m": true_c,
                         "miss_m": abs(true_c - clearance_m)})
    misses = np.array([r["miss_m"] for r in rows])
    return {"p95_mm": float(np.percentile(misses, 95)) / MM, "max_mm": float(misses.max()) / MM, "points": len(rows), "rows": rows,
            "clearance_mm": clearance_m / MM, "skipped_out_of_reach": skipped}


def score(world: HiddenConveyor, conveyor) -> dict:
    table = hidden_truth_table(world, conveyor.fit["params"])
    hover = hover_miss(world, conveyor.joint_space)
    return {"table": table, "hover": hover, "touches": dict(conveyor.touches), "free": conveyor.fit["free"]}


def print_score(result: dict) -> None:
    print(f"{'quantity':52} {'truth':>10} {'recovered':>10} {'error':>9}")
    for r in result["table"]:
        print(f"{r['quantity']:52} {r['truth']:+10.3f} {r['recovered']:+10.3f} {r['error']:+9.3f} {r['unit']}")
    h = result["hover"]
    print(f"joint keep-out hover miss ({h['clearance_mm']:g} mm hover, {h['points']} points): p95 {h['p95_mm']:.3f} mm, max {h['max_mm']:.3f} mm")
    print(f"touches by surface: {result['touches']}; fitted: {', '.join(result['free'])}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run the CalibrateConveyor subtree on the bam_fb_v2 twin over a hidden conveyor.")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", required=True, help="the record folder (bam-calibration-evidence/1)")
    ap.add_argument("--work", default=None, help="the cell's own files: background maps, touch sets, state (default <out>.work)")
    ap.add_argument("--charuco", action="store_true", help="sweep a ChArUco board too (off by default)")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--again", action="store_true", help="then run the subtree a second time on the kept captures")
    a = ap.parse_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from robot_skills.tasks.calibrate_conveyor import calibrate_conveyor, load_state, save_state

    out = Path(a.out).resolve()
    work = Path(a.work).resolve() if a.work else out.with_name(out.name + ".work")
    cell = SimConveyorCell(a.seed, workdir=work, record_dir=out, workers=a.workers)
    state_path = work / "state.json"
    wall = time.time()
    run = calibrate_conveyor(cell, load_state(state_path), use_charuco=a.charuco, trace=work / "trace_run1.jsonl")
    save_state(state_path, run)
    print(f"run 1: {run.result} in {time.time() - wall:.0f} s; ran {list(run.ran)}; touches flown {cell.touches_flown}")
    if run.conveyor is None or not run.conveyor.ok:     # a refused fit has a result that says why, and no record to score
        print("no result:", run.last_error or (run.conveyor.detail if run.conveyor is not None else ""))
        (work / "score.json").write_text(json.dumps({"seed": a.seed, "result": run.result, "ran": list(run.ran),
                                                     "detail": run.conveyor.detail if run.conveyor is not None else run.last_error},
                                                    indent=1) + "\n")
        return 1
    print(f"record: {run.conveyor.record}")
    result = score(cell.world, run.conveyor)
    print_score(result)
    (work / "score.json").write_text(json.dumps({"seed": a.seed, **result, "ran": list(run.ran)}, indent=1, default=float) + "\n")
    if a.again:
        flown = cell.touches_flown
        run2 = calibrate_conveyor(cell, load_state(state_path), use_charuco=a.charuco, trace=work / "trace_run2.jsonl")
        save_state(state_path, run2)
        print(f"run 2: {run2.result}; ran {list(run2.ran)}; touches flown {cell.touches_flown - flown}")
    return 0 if run.result == "SUCCESS" else 1


if __name__ == "__main__":
    sys.exit(main())
