"""Each arm's IK for ONE grasp pose, as select_grasps' `Kinematics` protocol: ``ik(pose, seed=...) -> IkResult``.

WHY here, in an example, and not in robot_skills' package (Zach, 2026-12-05: "each robot implements its own skills, the only thing
that differs is FK/IK"): these are adapters onto each arm's OWN code, which lives with the arm; robot_skills never imports a robot.
They belong in the arm's package (the five-bar's next to its planner in pick_loop_agent / bam_rack_twin, the UR's in bam_pick_worlds)
once someone owns that move; until then the viewer and the census import them from here.

* `FivebarKinematics` (bam_fb_v2): the planner's own single-pose IK, ``repick.RepickPlanner.pose`` (full_arm_pan.solve at the open
  claw, then ``RepickLimits.problems``: J1's range - the look's run's, set by pick_loop_agent's sim_envelope.widen_j1 (the sim
  mount: J1 at its CAD stops +-89.98 deg) - the five-bar's envelope and fold, W1-W3, the claw cap, the bundle's
  self-collision rules) on the deployment's bench. Its refusal words are mapped to an `IkFailure`; the joints come back as bam_fb_v2
  URDF joints (BundleOracle.urdf_q), so the viewer poses the light URDF. Needs the rack venv (bam_rack_twin, bam_fivebar).
* `Ur5eKinematics` (UR5e + 2F-85, pick20's cell): robot_reach's closed-form UR5e IK (all 8 branches) through the cell's measured mount
  and tool0 -> pinch, then the cell's own rules (bam_pick_worlds fast_loop.cell.ik_on_branch): each joint moved by whole turns into
  the model's range less 10 deg, the pick branch only, the one nearest the seed. numpy + robot_reach only.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

import numpy as np

from robot_skills.pick_loop.grasp_select import IkFailure, IkResult

TAU = 2.0 * math.pi

#: J1's physical stops: the Fusion export's +-89.98 deg (bam_fb_test_rig interim.py CAD_STOPS_DEG; pick_loop_agent
#: sim_envelope.J1_CAD_STOPS_RAD, sim_physical's J1 position limit). WHY the default (Zach, 2026-12-05, fb-99174468: "J1 should be
#: allowed to move between the physical limits"): PEP 0048's [-30, 0] deg pan range rejected 41 % of the five-bar's grasps; a look
#: that names no range is judged at the stops, never at that old software range. Pinned by tests/test_fivebar_j1_physical_limits.py.
FIVEBAR_J1_STOPS_RAD = (math.radians(-89.98), math.radians(89.98))


def _matrix(pose) -> np.ndarray:
    return np.asarray(pose.to_matrix() if hasattr(pose, "to_matrix") else pose, float)


# ---------------------------------------------------------------------------------------------------- the five-bar


def fivebar_failure(why: str) -> IkFailure:
    """The planner's refusal words -> the failure mode (repick.RepickPlanner.pose / full_arm_pan.RepickLimits.problems)."""
    text = why.strip()
    if "does not reach" in text:
        return IkFailure.OUT_OF_REACH
    if text.startswith("W3 "):
        return IkFailure.WRIST_YAW_WRAP  # the wrist's yaw joint past its stops: the yaw it must turn to wraps past the range
    # the bundle's rules ("self-collision possible") and bam_fivebar's admit region, whose edge is two links meeting ("(j2, c1) ... is
    # outside the valid region: collision l1_tube x j2_drive"): both are the arm hitting itself
    if "self-collision" in text or "collision" in text:
        return IkFailure.COLLISION
    if re.match(r"^(J1|W1|W2|j2|j3|fold margin|claw|J2|C1)\b", text) or "outside [" in text or " past " in text or "valid region" in text:
        return IkFailure.JOINT_LIMIT
    return IkFailure.NO_SOLUTION


class FivebarKinematics:
    """bam_fb_v2's IK at one grasp pose (module docstring). Build once; ~2 s and ~0.3 GB (the bundle's cached CAD numbers)."""

    robot = "bam_fivebar"

    def __init__(self, j1_range_rad: Sequence[float] | None = None) -> None:
        """``j1_range_rad``: J1's range the look's run planned with (the look's ``kinematics.j1_range_rad``); None = J1's physical
        stops (``FIVEBAR_J1_STOPS_RAD``), never bam_rack_twin's PEP 0048 [-30, 0] deg.
        WHY through pick_loop_agent's widen_j1 (sim_envelope; the coordinator, 2026-12-05: "take its physical limits"): the sim mount's
        J1 at its CAD stops is that repo's switch, and it sets both the planner's range and the bench model's - the same as a run."""
        if j1_range_rad is None:
            j1_range_rad = FIVEBAR_J1_STOPS_RAD
        from pick_loop_agent.sim_envelope import widen_j1

        widen_j1(float(j1_range_rad[0]), float(j1_range_rad[1]))
        from bam_rack_twin.hardware import full_arm as fa
        from bam_rack_twin.hardware import full_arm_pan as fp
        from bam_rack_twin.hardware import repick as rp
        from bam_rack_twin.hardware.cad_model_cache import cached_cad_five_bar
        from bam_rack_twin.hardware.fivebar_homed import ladder_bench
        from bam_rack_twin.hardware.fivebar_run import bench_real

        # the donor exactly as pick_loop_agent RigPickPlanner.build makes it (the motion bench, pan, claw yaw 0, the bundle's rules)
        motion = ladder_bench(bench_real())
        self.limits = fp.RepickLimits(motion, "pan", 0, fp.self_collision_rules())
        self.planner = rp.RepickPlanner(motion, self.limits)
        self.fp, self.rp = fp, rp
        record = fa.description_record()
        self.oracle = fa.BundleOracle(record, cad=cached_cad_five_bar(record))
        self.joint_names = (self.oracle.j1, self.oracle.j2, self.oracle.l2_hinge, self.oracle.c1, self.oracle.c2_hinge,
                            self.oracle.w1, self.oracle.w2, self.oracle.w3, self.oracle.claw)
        self.theta = float(self.planner.theta_open)

    def psi_of(self, T: np.ndarray) -> float:
        """The planner's claw yaw for a grasp frame (open along its x: fivebar_request.grasp_frame; heightmap_pick.psi_of_yaw)."""
        yaw = math.atan2(T[1, 0], T[0, 0])
        axis = self.fp.B2P @ np.array((math.cos(yaw), math.sin(yaw), 0.0))
        return float(self.fp.psi_of_direction((axis[0], axis[2])))

    def ik(self, pose, *, seed: Sequence[float] | None = None) -> IkResult:
        T = _matrix(pose)
        tcp_plane = self.fp.base_to_plane(T[:3, 3])
        try:
            solved = self.planner.pose(tcp_plane, self.psi_of(T), self.theta)
        except self.rp.PlanRefused as refusal:
            why = str(refusal)
            return IkResult(ok=False, failure=fivebar_failure(why), detail=why)
        q = self.oracle.urdf_q(solved.tree, tuple(float(v) for v in solved.w), claw=float(solved.theta))
        q[self.oracle.j1] = float(solved.j1)  # urdf_q leaves J1 at 0; the URDF's J1 turns as the plane's (sign checked: hard_stop_3 lands on the TCP)
        return IkResult(ok=True, joints=tuple(float(q[n]) for n in self.joint_names), joint_names=self.joint_names,
                        detail=f"J1 {math.degrees(solved.j1):.1f} deg, W3 {math.degrees(float(solved.w[2])):.1f} deg")

    def drawing_joints(self, state: dict) -> tuple[tuple[str, ...], tuple[float, ...]]:
        """A recorded state's joints (the deployment's j1, j2, c1, w1, w2, w3, claw) as URDF joints: pick_loop_agent
        RigPickPlanner.pose_of_joints' mapping (the five-bar closed by bam_fivebar's forward_pose from the two drives)."""
        from bam_fivebar.kinematics import forward_pose

        q = dict(zip(state["joint_names"], state["joints"]))
        o = self.oracle
        e = o.export_tree
        pose = forward_pose(self.planner.bench, e[0] + o.sign[o.j2] * q["j2"], e[2] + o.sign[o.c1] * q["c1"])
        if pose is None:
            return (), ()
        urdf = o.urdf_q((pose.j2, pose.j3, pose.c1, pose.c2), (q["w1"], q["w2"], q["w3"]), claw=q["claw"])
        urdf[o.j1] = q["j1"]
        return self.joint_names, tuple(float(urdf[n]) for n in self.joint_names)


# ---------------------------------------------------------------------------------------------------- the UR5e


def _same_branch(q: np.ndarray, ref: np.ndarray) -> bool:
    """fast_loop.cell.same_branch: elbow and wrist-2 on the reference's side, shoulder pan and lift within a quarter turn."""
    for i in (2, 4):
        if np.sign(math.sin(q[i])) != np.sign(math.sin(ref[i])):
            return False
    wrap = lambda a: (a + math.pi) % TAU - math.pi  # noqa: E731
    return abs(wrap(q[0] - ref[0])) < math.pi / 2 and abs(wrap(q[1] - ref[1])) < math.pi / 2


def _into_window(q: np.ndarray, seed: np.ndarray, window: np.ndarray) -> np.ndarray | None:
    """fast_loop.cell._into_range: each joint by whole turns to the value nearest the seed inside the window; None if one has none."""
    out = np.array(q, float)
    for j in range(6):
        lo, hi = window[j]
        options = [out[j] + TAU * k for k in range(-2, 3) if lo <= out[j] + TAU * k <= hi]
        if not options:
            return None
        out[j] = min(options, key=lambda c: abs(c - seed[j]))
    return out


class Ur5eKinematics:
    """The pick20 UR5e + 2F-85 (module docstring); its constants are the look's ``kinematics`` block (the extractor read them off the cell)."""

    robot = "ur5e_robotiq"

    def __init__(self, constants: dict) -> None:
        from robot_reach.robots import ur5e

        self.arm = ur5e()
        self.frames_of = self.arm.meta["frames"]
        self.world_from_dh = np.asarray(constants["world_from_dh_base"], float)
        self.tool0_from_tcp = np.asarray(constants["tool0_from_tcp"], float)
        self.window = np.asarray(constants["joint_window_rad"], float)
        self.branch = np.asarray(constants["branch_ref"], float)
        self.joint_names = tuple(constants["joint_names"])

    def tcp(self, q) -> np.ndarray:
        return self.world_from_dh @ self.arm.fk(np.asarray(q, float)[None, :6])[0] @ self.tool0_from_tcp

    def drawing_joints(self, state: dict) -> tuple[tuple[str, ...], tuple[float, ...]]:
        return self.joint_names, tuple(float(v) for v in state["joints"][:6])

    def ik(self, pose, *, seed: Sequence[float] | None = None) -> IkResult:
        T = _matrix(pose)
        seed_q = np.asarray(seed if seed else self.branch, float)[:6]
        target = np.linalg.inv(self.world_from_dh) @ T @ np.linalg.inv(self.tool0_from_tcp)
        q8, code = self.arm.ik(target[None])
        solved = [q for q, c in zip(q8[0], code[0]) if int(c) == 0]
        if not solved:
            reach = float(np.linalg.norm(target[:3, 3]))
            return IkResult(ok=False, failure=IkFailure.OUT_OF_REACH, detail=f"no closed-form solution ({1e3 * reach:.0f} mm from the base)")
        windowed = [w for w in (_into_window(q, seed_q, self.window) for q in solved) if w is not None]
        if not windowed:
            return IkResult(ok=False, failure=IkFailure.JOINT_LIMIT, detail=f"{len(solved)} solutions, none inside the joint window")
        on_branch = [w for w in windowed if _same_branch(w, self.branch)]
        if not on_branch:
            return IkResult(ok=False, failure=IkFailure.NO_SOLUTION,
                            detail=f"{len(windowed)} solutions in the window, none on the cell's pick branch")
        best = min(on_branch, key=lambda w: float(np.max(np.abs(w - seed_q))))
        return IkResult(ok=True, joints=tuple(float(v) for v in best), joint_names=self.joint_names,
                        detail=f"{len(on_branch)} of {len(solved)} solutions on the pick branch")


def kinematics_for(doc: dict, cache: dict | None = None):
    """The look's arm's kinematics (one per arm and constants, kept in ``cache``)."""
    cache = {} if cache is None else cache
    robot = doc["robot"]
    if robot == "bam_fivebar":
        j1 = (doc.get("kinematics") or {}).get("j1_range_rad") or FIVEBAR_J1_STOPS_RAD
        key = (robot, tuple(round(float(v), 9) for v in j1))
        if key not in cache:
            # WHY one range per process: widen_j1 sets module-level limits; a folder mixing two mounts would judge both by the last
            if any(k[0] == robot and k != key for k in cache if isinstance(k, tuple)):
                raise ValueError("five-bar looks with different J1 ranges in one process: load one mount's looks at a time")
            cache[key] = FivebarKinematics(j1)
    elif robot == "ur5e_robotiq":
        key = (robot, repr(doc["kinematics"]["world_from_dh_base"]), repr(doc["kinematics"]["tool0_from_tcp"]))
        if key not in cache:
            cache[key] = Ur5eKinematics(doc["kinematics"])
    else:
        raise ValueError(f"no kinematics for robot {robot!r}")
    return cache[key]
