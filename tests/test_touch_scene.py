"""Touch the collision scene (skills/calibrate/touch_scene.py): plan perpendicular touches on a seeded CollisionScene,
run them with touch_off's guarded press, refit the objects (sim2real.fit.scene_objects) to the touched points.

Device-free (milliseconds): the planner's face choice, skips and unobserved DOF, its routed legs, the result's points
and free space, the verifier hook. The twin test (the UR5e contact twin, ~90 s; skipped without its stack) runs the whole
scenario of tests/touch_scene_sim.py: two 80 mm posts at HIDDEN poses, a seed 18-20 mm and 1.5-2 deg off, real MuJoCo
contact through TouchOffController, and the committed gate `assert_refit_close` (refit within 1 mm / 0.5 deg of the
truth). The gate is mutation-tested: no touches, or touches relabelled onto the other post, must fail it.

    <the twins.py stack, see tests/twins.py> -m pytest -q -s tests/test_touch_scene.py
"""

from __future__ import annotations

import json
import math
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from purity import names_in

SHOULDER = (0.0, 0.0, 0.163)


class _ReachSphere:
    """A robot copy that reaches every point within `radius` of its shoulder (and raises past it)."""

    def __init__(self, radius=0.95):
        self.radius = radius

    def inverse_kinematics(self, xyz, seed=None):
        if math.dist(xyz, SHOULDER) > self.radius:
            raise ValueError("out of reach")
        return {"x": xyz[0], "y": xyz[1], "z": xyz[2]}


def _scene(poses, size=(0.08, 0.08, 1.2), floor=True):
    from robot_msgs.geometry import Pose
    from robot_msgs.manipulation.collision_scene import CollisionElement, CollisionScene
    from robot_msgs.shape import Plane, SolidPrimitive

    elements = [CollisionElement(id=k, source="scene", pose=p, primitives=(SolidPrimitive.box(*size),),
                                 primitive_poses=(Pose(),)) for k, p in poses.items()]
    if floor:
        elements.insert(0, CollisionElement(id="floor", source="scene", planes=(Plane.from_point_normal((0, 0, 0), (0, 0, 1)),),
                                            plane_poses=(Pose(),)))
    return CollisionScene(name="posts", elements=tuple(elements))


def _posts(z=0.6):
    from robot_msgs.geometry import Pose

    return {"post_a": Pose.from_xyz_rpy(-0.612, 0.286, z, 0, 0, 0), "post_b": Pose.from_xyz_rpy(-0.602, -0.371, z, 0, 0, 0)}


def _plan(scene=None, **kw):
    from robot_skills.skills.calibrate.touch_scene import plan_touch_scene

    scene = scene or _scene(_posts())
    kw.setdefault("rd", _ReachSphere())
    return plan_touch_scene(scene, ("post_a", "post_b"), probe_radius_m=0.010, base_xyz_m=SHOULDER,
                            start_xyz_m=(-0.62, -0.134, 0.366), height_band_m=(0.22, 0.48), **kw)


def test_touch_scene_is_pure():
    from robot_skills.skills.calibrate import touch_scene

    assert names_in(Path(touch_scene.__file__).read_text(encoding="utf-8")) == ([], [])


def test_side_touches_are_perpendicular_cover_three_faces_and_report_z_unobserved():
    plan = _plan()
    assert plan.ok, [leg for leg in plan.legs if not leg.clear]
    for touch, target in zip(plan.touches, plan.targets, strict=True):
        assert np.allclose(touch.approach_dir, -np.asarray(target.normal)), "a touch approaches along the face normal"
        gap = np.dot(np.asarray(touch.start_xyz_m) - np.asarray(target.seed_point), target.normal)
        assert gap == pytest.approx(plan.standoff_m + target.probe_radius_m)
        assert 0.22 - 1e-9 <= target.seed_point[2] <= 0.48 + 1e-9
    faces = {(t.element, t.face) for t in plan.targets}
    assert {("post_a", "p0:+x"), ("post_a", "p0:+y"), ("post_a", "p0:-y"), ("post_b", "p0:+x"), ("post_b", "p0:+y")} <= faces
    skipped = {(s.element, s.face): s.reason for s in plan.skipped}
    assert skipped[("post_a", "p0:-x")].startswith("occluded")          # the back: the arm would reach through the post
    assert skipped[("post_a", "p0:+z")].startswith("unreachable")        # the top of a 1.2 m post
    assert "in_collision: the approach meets floor" in skipped[("post_a", "p0:-z")]
    assert plan.unobserved == {"post_a": ("z",), "post_b": ("z",)}
    # the plan is data: JSON both ways, and the spec it makes round-trips with its vias
    from robot_skills.skills.calibrate.touch_off import SafetyTrip, TouchOffSpec

    json.dumps(plan.to_dict())
    spec = plan.spec(stop_residual_nm={"j": 0.5}, safety=SafetyTrip(load_nm={"j": 30.0}, short_nm={"j": 30.0}))
    assert spec.travel_z_m == plan.travel_m and spec.max_travel_m == plan.max_travel_m
    assert TouchOffSpec.from_dict(json.loads(json.dumps(spec.to_dict()))) == spec


def test_every_leg_is_routed_around_the_posts():
    from robot_skills.skills.calibrate.touch_scene import _blocking

    plan = _plan()
    routed = [leg for leg in plan.legs if leg.via]
    assert routed, "a walk round a post and the move between posts need vias"
    scene = _scene(_posts())
    tops = {t.name: np.asarray(t.start_xyz_m) - np.asarray(t.approach_dir) * plan.travel_m for t in plan.touches}
    tops["start"] = np.array([-0.62, -0.134, 0.366])
    for leg in plan.legs:
        chain = [tops[leg.frm], *map(np.asarray, leg.via), tops[leg.to]]
        assert all(not _blocking(scene, a, b, 0.010 + 0.020) for a, b in zip(chain, chain[1:])), leg
    # the mutation: without the vias some leg cuts a post
    assert any(_blocking(scene, tops[leg.frm], tops[leg.to], 0.030) for leg in routed)


def test_a_reachable_top_makes_z_observed():
    plan = _plan(_scene(_posts(z=0.3), size=(0.08, 0.08, 0.6)))
    assert any(t.face == "p0:+z" for t in plan.targets)
    assert plan.unobserved == {"post_a": (), "post_b": ()}


def test_a_standoff_inside_the_uncertainty_is_refused():
    with pytest.raises(ValueError, match="must exceed the seed uncertainty"):
        _plan(standoff_m=0.010, seed_uncertainty_m=0.020)


def test_the_result_reads_contacts_misses_and_failures():
    from robot_skills.skills.calibrate.touch_scene import touch_scene_result

    plan = _plan()
    t0, t1, t2 = plan.touches[:3]
    calls = [
        {"name": t0.name, "start_xyz_m": list(t0.start_xyz_m), "direction": list(t0.approach_dir), "contact_s_m": 0.031,
         "spread_m": 0.0, "samples": 1, "max_travel_m": plan.max_travel_m,
         "out": {"stopped_by": "force", "traces": [{"contact_sigma_m": 2e-5}]}},
        {"name": t1.name, "start_xyz_m": list(t1.start_xyz_m), "direction": list(t1.approach_dir), "contact_s_m": None,
         "max_travel_m": plan.max_travel_m, "out": {"stopped_by": "travel", "traces": []}},
        {"name": t2.name, "start_xyz_m": list(t2.start_xyz_m), "direction": list(t2.approach_dir), "contact_s_m": None,
         "max_travel_m": plan.max_travel_m, "out": {"stopped_by": "press_timeout", "traces": []}},
    ]
    result = touch_scene_result(plan, calls, [{"kind": "abort"}])
    (point,) = result.points
    expect = np.asarray(t0.start_xyz_m) + np.asarray(t0.approach_dir) * 0.031
    assert np.allclose(point.center_xyz_m, expect) and point.sigma_m == 2e-5
    assert np.allclose(point.surface_xyz_m, expect + np.asarray(t0.approach_dir) * 0.010)
    assert result.missed == (t1.name,) and result.failed[t2.name] == "press_timeout" and result.aborted
    assert {f.kind for f in result.free} == {"approach", "miss"}
    assert len([n for n, why in result.failed.items() if why == "not run"]) == len(plan.touches) - 3
    assert result.for_fit()[0]["face"] == plan.targets[0].face


def test_the_verifier_accepts_only_the_touched_revision():
    from robot_skills.skills.calibrate.touch_scene import scene_id, scene_verifier
    from robot_skills.skills.leaves import verify_collision_scene as leaf

    scene = _scene(_posts())
    moved = scene.with_element(scene.element("post_a").moved(scene.element("post_b").pose))
    robot = type("Robot", (), {"verify_collision_scene": staticmethod(scene_verifier(scene, ok=True))})()
    for candidate, expected in ((scene_id(scene), "SUCCESS"), (scene_id(moved), "FAILURE")):
        board = {"homed": True}
        assert leaf.tick(board, {"scene_id": candidate, "robot": robot}) == expected
        assert (board.get("verified_collision_scene") == candidate) is (expected == "SUCCESS")
    assert scene_verifier(scene, ok=False)(scene_id(scene)) is False


# ── the twin ────────────────────────────────────────────────────────────────────────────────────────────────────────

twin = pytest.mark.skipif(
    any(find_spec(name) is None for name in ("mujoco", "sim2real", "robot_controllers", "bam_cad_descriptions")),
    reason="the UR5e contact twin's stack is not importable here (tests/twins.py)",
)


@pytest.fixture(scope="module")
def scenario():
    from touch_scene_sim import run_scenario

    return run_scenario()


@twin
def test_touching_two_posts_on_the_twin_refits_them_to_the_hidden_truth(scenario):
    from touch_scene_sim import SEED, TRUTH, assert_refit_close

    plan, result, controller = scenario["plan"], scenario["result"], scenario["controller"]
    assert controller.safety_tripped is None, controller.safety_tripped
    assert len(result.points) == len(plan.touches) and not result.missed and not result.failed
    # real contact, and only where a touch presses: never on a leg
    phases = {phase for _, phase, geom in scenario["contacts"]}
    assert {g for *_, g in scenario["contacts"]} == {"post_a", "post_b"}
    assert phases <= {"descend", "hold", "retract", "lift"}, phases
    table = assert_refit_close(scenario["fit"], TRUTH, SEED)
    for name, row in table.items():
        print(f"{name}: seed {row['seed']['xy'] * 1e3:.2f} mm / {row['seed']['yaw_deg']:+.2f} deg -> refit "
              f"{row['refit']['xy'] * 1e3:.4f} mm / {row['refit']['yaw_deg']:+.4f} deg, tilt {row['refit']['tilt_deg']:.4f} deg, "
              f"{row['points']} points, rms {row['rms_m'] * 1e6:.1f} um, unobserved {row['unobserved']}")
        assert row["unobserved"] == ("z",)
    # the touched scene is the verified revision; the seed is not
    from robot_skills.skills.calibrate.touch_scene import scene_id, scene_verifier

    verify = scene_verifier(scenario["fit"].scene, scenario["fit"].ok)
    assert verify(scene_id(scenario["fit"].scene)) and not verify(scene_id(scenario["seeded"]))


@twin
def test_the_gate_fails_without_touches(scenario):
    from sim2real.fit.scene_objects import fit_scene_objects
    from touch_scene_sim import SEED, TRUTH, assert_refit_close

    fit = fit_scene_objects(scenario["seeded"], [], element_ids=tuple(SEED))
    with pytest.raises(AssertionError, match="fit not ok"):
        assert_refit_close(fit, TRUTH, SEED)


@twin
def test_the_gate_fails_on_touches_of_the_wrong_object(scenario):
    from sim2real.fit.scene_objects import fit_scene_objects
    from touch_scene_sim import SEED, TRUTH, assert_refit_close

    swap = {"post_a": "post_b", "post_b": "post_a"}
    wrong = [dict(p, element=swap[p["element"]]) for p in scenario["result"].for_fit()]
    fit = fit_scene_objects(scenario["seeded"], wrong, element_ids=tuple(SEED))
    with pytest.raises(AssertionError):
        assert_refit_close(fit, TRUTH, SEED)
    # and with the fit's own guard off, the truth check alone still fails (it is not the ok flag doing the work)
    loose = fit_scene_objects(scenario["seeded"], wrong, element_ids=tuple(SEED), max_shift_m=10.0, max_rms_m=10.0,
                              edge_tolerance_m=10.0, max_rotation_deg=180.0)
    with pytest.raises(AssertionError, match="from truth|yaw|tilt"):
        assert_refit_close(loose, TRUTH, SEED)
