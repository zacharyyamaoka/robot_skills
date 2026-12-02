"""The touch-scene scenario on the UR5e contact twin: two posts near the arm at HIDDEN true poses, a scene description
that has them a little off, a plan of perpendicular touches on the seeded faces, the guarded touch-off run through
real MuJoCo contact, and the fit of the posts to the touched points.

The twin is sim2real's Ur5eTwinConfig over robot_controllers' stock UR5e bench (MuJoCo, moteus board model per joint),
with the contact pair tests/test_collision_condition.py set up: a massless probe sphere at the tool site and world
geoms; here the geoms are the two posts at their TRUE poses. Nothing true reaches the planner or the fitter: they read
the seeded CollisionScene and the controller's calls only (the scenario returns the truth beside them for the oracle).

Run it (prints the error table):
    <the twins.py stack> tests/touch_scene_sim.py
"""

from __future__ import annotations

import dataclasses
import math
from types import SimpleNamespace
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

PROBE_RADIUS_M = 0.010
SHOULDER_XYZ_M = (0.0, 0.0, 0.163)           # the UR5e's shoulder (bench model): where the arm reaches from
POST_SIZE_M = (0.08, 0.08, 1.20)              # an 80 x 80 mm aluminium extrusion post, 1.2 m tall (a guard post), on the floor
WATCH = ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint")
# WHY 2^20 counts, not the bench's moteus 2^14: a real UR5e repeats to +-0.03 mm (datasheet); 2^14 counts is 0.38 mrad,
# 0.27 mm at the post's 0.7 m reach, an order coarser than the arm it models. The 2^14 run is kept as a sensitivity row
# in the report (touch_off's contact intercept then falls back on its free-air tail and reads ~0.5 mm early).
ENCODER_COUNTS = 2**20
# WHY a linear stiff contact (solref < 0 = stiffness, damping; solimp flat): a steel/aluminium post on a bolted base
# is ~100 N/mm at the touch; MuJoCo's default soft contact ramps its impedance with depth and bends the press ramp
POST_SOLREF = (-1.0e5, -300.0)
POST_SOLIMP = (0.99, 0.99, 0.001, 0.5, 2.0)


def _pose(x, y, yaw_deg, roll_deg=0.0, pitch_deg=0.0, z=POST_SIZE_M[2] / 2):
    from robot_msgs.geometry import Pose

    return Pose.from_xyz_rpy(x, y, z, math.radians(roll_deg), math.radians(pitch_deg), math.radians(yaw_deg))


def posts_scene(poses: Mapping[str, Any], name: str):
    from robot_msgs.geometry import Pose
    from robot_msgs.manipulation.collision_scene import CollisionElement, CollisionScene
    from robot_msgs.shape import SolidPrimitive

    from robot_msgs.shape import Plane

    floor = CollisionElement(id="floor", source="scene", planes=(Plane.from_point_normal((0, 0, 0), (0, 0, 1)),),
                             plane_poses=(Pose(),), label="floor")
    return CollisionScene(name=name, why="touch-scene scenario", elements=(floor, *(
        CollisionElement(id=k, source="scene", pose=p, primitives=(SolidPrimitive.box(*POST_SIZE_M),),
                         primitive_poses=(Pose(),), label="post") for k, p in poses.items())))


# The hidden truth and the seed the planner is told (a few mm to ~2 cm off, plus a small rotation)
TRUTH = {"post_a": _pose(-0.600, 0.300, 1.5, roll_deg=0.3), "post_b": _pose(-0.620, -0.380, -2.0, pitch_deg=-0.25)}
SEED = {"post_a": _pose(-0.612, 0.286, 0.0), "post_b": _pose(-0.602, -0.371, 0.0)}


class Ur5eCopy:
    """The robot copy touch_off and the planner ask: tool_position, inverse_kinematics (position-only damped least
    squares from the seed, the null space pulled back to the seed so a path table stays on one branch), gravity_effort.
    Kinematics are robot_controllers' bench (the same model the twin runs, nominal)."""

    def __init__(self) -> None:
        from robot_controllers.bench.ur5e import UR5E_JOINTS, Ur5eFeedforward, tool_position

        self.joint_names = UR5E_JOINTS
        self._fk = tool_position
        self._gravity = Ur5eFeedforward("gravity")

    def _q(self, q):
        return np.array([q[n] for n in self.joint_names], float) if isinstance(q, Mapping) else np.asarray(q, float)

    def tool_position(self, q):
        return self._fk(self._q(q))

    def gravity_effort(self, q):
        a = self._q(q)
        return dict(zip(self.joint_names, self._gravity(a, np.zeros(6), np.zeros(6)), strict=True))

    def inverse_kinematics(self, xyz, seed=None):
        from robot_controllers.bench.ur5e import UR5E_HOME_Q

        q = self._q(UR5E_HOME_Q if seed is None else seed).copy()
        q0, target = q.copy(), np.asarray(xyz, float)
        for _ in range(100):
            p = self._fk(q)
            e = target - p
            if np.linalg.norm(e) < 1e-8:
                break
            J = np.empty((3, 6))
            for i in range(6):
                d = q.copy()
                d[i] += 1e-6
                J[:, i] = (self._fk(d) - p) / 1e-6
            step = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(3), e)
            step += (np.eye(6) - np.linalg.pinv(J) @ J) @ (0.1 * (q0 - q))
            q = q + step
        if np.linalg.norm(target - self._fk(q)) > 1e-6:
            raise ValueError(f"unreachable: {np.round(target, 4).tolist()}")
        return dict(zip(self.joint_names, (float(v) for v in q), strict=True))


def guard() -> dict[str, Any]:
    """The UR5e's touch guard: stall-gated 0.5 N.m on the shoulder and elbow drives (above the free-air ripple of the
    twin's dry friction after the tare), the always-armed safety trip at the stock UR5e collision levels
    (skills.conditions.collision), the five-bar owner's 4 N push / 5 s press timeout defaults (touch_off), 5 mm/s final
    approach, two samples."""
    from robot_skills.skills.calibrate.touch_off import SafetyTrip
    from robot_skills.skills.conditions.collision import _UR5E_COLLISION_NM

    level = {j: float(_UR5E_COLLISION_NM[j]) for j in WATCH}
    return dict(stop_residual_nm=dict.fromkeys(WATCH, 0.5), safety=SafetyTrip(load_nm=level, short_nm=level),
                speed_m_s=0.005, samples=1, approach_speed_m_s=0.05, push_lead_m=0.002, max_lead_m=0.004, breakaway_lead_m=0.003,
                leg_lead_m=0.010, leg_residual_nm=20.0)


def model_factory(true_scene, ghosts: Sequence[tuple[Any, tuple[float, float, float, float]]] = ()) -> Callable:
    """The twin's MuJoCo model: the bench UR5e, a probe sphere at the tool, the true scene's boxes as contact geoms;
    `ghosts` (scene, rgba) add visual-only boxes (the seed, the refit) for rendering."""
    import mujoco
    from robot_controllers.bench.ur5e import MODEL_PATH, TOOL_SITE
    from robot_msgs.shape import SolidPrimitive

    def boxes(scene):
        for element in scene.elements:
            for shape, frame in element.shapes():
                if isinstance(shape, SolidPrimitive) and shape.type == SolidPrimitive.BOX:
                    q = _quat(frame[:3, :3])
                    yield element.id, frame[:3, 3], q, np.asarray(shape.dimensions, float) / 2

    def build(payload, truth):
        spec = mujoco.MjSpec.from_file(str(MODEL_PATH))
        tool = spec.site(TOOL_SITE)
        tool.parent.add_geom(name="probe", type=mujoco.mjtGeom.mjGEOM_SPHERE, pos=tool.pos,
                             size=(PROBE_RADIUS_M, 0, 0), contype=1, conaffinity=2, mass=0, rgba=(0.95, 0.75, 0.1, 1))
        spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=(2, 2, 0.01), contype=0,
                                conaffinity=0, rgba=(0.82, 0.83, 0.85, 1))
        for name, pos, quat, half in boxes(true_scene):
            spec.worldbody.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, quat=quat, size=half,
                                    contype=2, conaffinity=1, solref=POST_SOLREF, solimp=POST_SOLIMP,
                                    rgba=(0.55, 0.57, 0.6, 1))
        for k, (scene, rgba) in enumerate(ghosts):
            for name, pos, quat, half in boxes(scene):
                spec.worldbody.add_geom(name=f"ghost{k}_{name}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, quat=quat,
                                        size=half, contype=0, conaffinity=0, rgba=rgba)
        model = spec.compile()
        model.dof_armature[:] = truth.armature_kg_m2
        model.dof_damping[:] = truth.damping_nm_s_rad
        model.dof_frictionloss[:] = truth.frictionloss_nm
        return model

    return build


def _quat(R) -> tuple[float, float, float, float]:
    from robot_msgs.geometry import Quaternion

    q = Quaternion.from_matrix(R)
    return (float(q.w), float(q.x), float(q.y), float(q.z))


def run_scenario(truth: Mapping[str, Any] = TRUTH, seed: Mapping[str, Any] = SEED, *, touch_truth: Mapping[str, Any] | None = None,
                 encoder_counts: int = ENCODER_COUNTS, on_tick: Callable | None = None, ghosts=(), rows: int = 2,
                 cols: int = 2, height_band_m=(0.22, 0.48), max_s: float = 900.0) -> dict[str, Any]:
    """Plan on `seed`, run on the twin built from `touch_truth` (default `truth`), fit. Returns plan, controller, result,
    fit, the physical contact log [(t, phase, geom)], and the scenes."""
    from robot_controllers.bench.ur5e import UR5E_HOME_Q, ur5e_board_config
    from robot_skills.skills.calibrate.touch_off import run_touch_off
    from robot_skills.skills.calibrate.touch_scene import plan_touch_scene, touch_scene_result
    from sim2real.fit.scene_objects import fit_scene_objects
    from sim2real.hardware import Ur5eWorld
    from twins import open_twin

    seeded = posts_scene(seed, "posts (seeded)")
    true_scene = posts_scene(truth, "posts (truth)")
    physical = posts_scene(touch_truth or truth, "posts (in the twin)")
    rd = Ur5eCopy()
    start_xyz = rd.tool_position(UR5E_HOME_Q)
    plan = plan_touch_scene(seeded, tuple(seed), probe_radius_m=PROBE_RADIUS_M, rd=rd, base_xyz_m=SHOULDER_XYZ_M,
                            start_xyz_m=start_xyz, rows=rows, cols=cols, height_band_m=height_band_m)
    spec = plan.spec(**guard())
    # WHY one twin session per object, the next starting where the last left the arm (at rest at its final lifted
    # top): the bench plant logs every 4 kHz step, ~0.8 GB per 180 s of sim; a whole run in one session (~2.4 GB) was
    # killed by the host's memory guard. The touches, their order and the vias are the plan's, unchanged.
    groups: dict[str, list] = {}
    for touch in spec.touches:
        groups.setdefault(touch.surface, []).append(touch)
    contacts: list[tuple[float, str, str]] = []
    calls, events, safety = [], [], None
    q_start = dict(zip(rd.joint_names, UR5E_HOME_Q, strict=True))
    offset = 0.0
    for touches in groups.values():
        world = Ur5eWorld(start_q=q_start, seed=0, model_factory=model_factory(physical, ghosts),
                          board_config=dataclasses.replace(ur5e_board_config(), encoder_counts_per_rev=encoder_counts))
        with open_twin("ur5e", world) as hw:
            plant = hw.backend.plant
            names = {i: plant._model.geom(i).name for i in range(plant._model.ngeom)}

            def tick(t, state, controller, plant=plant, names=names, offset=offset):
                data = plant._data
                for i in range(data.ncon):
                    c = data.contact[i]
                    if c.dist < 0:
                        other = names[c.geom1] if names[c.geom1] != "probe" else names[c.geom2]
                        contacts.append((float(t) + offset, controller._phase, other))
                if on_tick is not None:
                    on_tick(t + offset, state, controller, plant)

            part = run_touch_off(hw, rd, dataclasses.replace(spec, touches=tuple(touches)), max_s=max_s, on_tick=tick)
            last = hw.read()
            q_start = dict(zip(hw.joint_names, (float(v) for v in last.position), strict=True))
        calls += [dict(c, i=len(calls) + k) for k, c in enumerate(part.calls)]
        events += [dict(e, t_s=e["t_s"] + offset) for e in part.events]
        offset = events[-1]["t_s"] if events else offset
        safety = safety or part.safety_tripped
        if part.safety_tripped is not None or any(e["kind"] == "abort" for e in part.events):
            break
    controller = SimpleNamespace(calls=calls, events=events, safety_tripped=safety)
    result = touch_scene_result(plan, controller.calls, controller.events)
    fit = fit_scene_objects(seeded, result.for_fit(), element_ids=tuple(seed))
    return {"plan": plan, "spec": spec, "controller": controller, "result": result, "fit": fit, "contacts": contacts,
            "seeded": seeded, "truth": true_scene, "rd": rd}


def pose_errors(pose, truth) -> dict[str, float]:
    """Position error at the object's origin (m, scene frame) and its rotation error split into yaw (about z, deg) and
    tilt (of the post's axis, deg)."""
    Tf, Tt = pose.to_matrix(), truth.to_matrix()
    dp = Tf[:3, 3] - Tt[:3, 3]
    Rd = Tf[:3, :3] @ Tt[:3, :3].T
    yaw = math.degrees(math.atan2(Rd[1, 0] - Rd[0, 1], Rd[0, 0] + Rd[1, 1]))
    tilt = math.degrees(math.acos(float(np.clip(Tf[:3, 2] @ Tt[:3, 2], -1, 1))))
    return {"x": float(dp[0]), "y": float(dp[1]), "z": float(dp[2]), "xy": float(math.hypot(dp[0], dp[1])),
            "yaw_deg": yaw, "tilt_deg": tilt}


def assert_refit_close(fit, truth: Mapping[str, Any], seed: Mapping[str, Any], *, max_xy_m: float = 0.001,
                       max_yaw_deg: float = 0.5, max_tilt_deg: float = 0.5, min_seed_error_m: float = 0.005) -> dict:
    """THE GATE (committed, the oracle the scenario is held to): every seeded object was off by >= 5 mm, and its refit
    is within 1 mm (x, y), 0.5 deg yaw and 0.5 deg tilt of the hidden truth, from a fit that calls itself ok. Returns the
    error table."""
    table = {}
    for name in truth:
        before = pose_errors(seed[name], truth[name])
        assert before["xy"] >= min_seed_error_m, f"{name}: the seed is only {before['xy'] * 1e3:.2f} mm off: no test"
        obj = fit.objects.get(name)
        assert obj is not None, f"{name}: not fitted"
        assert obj.ok, f"{name}: fit not ok: {obj.why}"
        after = pose_errors(obj.fitted_pose, truth[name])
        table[name] = {"seed": before, "refit": after, "unobserved": obj.unobserved, "points": obj.points,
                       "rms_m": obj.rms_m, "interval": dict(obj.interval), "dropped": dict(obj.dropped)}
        assert after["xy"] < max_xy_m, f"{name}: refit {after['xy'] * 1e3:.3f} mm from truth (seed {before['xy'] * 1e3:.1f})"
        assert abs(after["yaw_deg"]) < max_yaw_deg, f"{name}: refit yaw {after['yaw_deg']:.3f} deg off"
        assert after["tilt_deg"] < max_tilt_deg, f"{name}: refit tilt {after['tilt_deg']:.3f} deg off"
    return table


if __name__ == "__main__":
    import time

    t0 = time.time()
    out = run_scenario()
    plan, result = out["plan"], out["result"]
    print(f"{len(plan.touches)} touches planned in {len(out['controller'].calls)} run, wall {time.time() - t0:.1f} s")
    for s in plan.skipped:
        print("skipped", s)
    print("unobserved", dict(plan.unobserved), "legs clear", all(leg.clear for leg in plan.legs))
    print("missed", result.missed, "failed", dict(result.failed))
    phases = sorted({(p, g) for _, p, g in out["contacts"]})
    print("contact phases", phases)
    for name, obj in out["fit"].objects.items():
        print(name, "ok", obj.ok, obj.why, "rms mm", round(obj.rms_m * 1e3, 4), "dropped", dict(obj.dropped))
        print("  seed ", {k: round(v * (1e3 if k in "xyz" or k == "xy" else 1), 3) for k, v in pose_errors(SEED[name], TRUTH[name]).items()})
        print("  refit", {k: round(v * (1e3 if k in "xyz" or k == "xy" else 1), 3) for k, v in pose_errors(obj.fitted_pose, TRUTH[name]).items()})
