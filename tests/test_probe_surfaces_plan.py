"""Probe surfaces, stage 1 PLAN (skills/calibrate/probe_surfaces): the ACCEPTANCE tests of the types, the tap layout
and the planner. Frozen before the code (2026-12-02): the implementer turns them green and never edits this file or
tests/probe_surfaces_cases.py. If a gate cannot pass, the deliverable is a FAIL report with the numbers.

Every expected answer comes from a hidden ground truth worked out here, never from the code under test or its helpers:
the scenes are hand-built (tests/probe_surfaces_cases.py), a face's plane is computed from the element pose and the
box dimensions (`box_face`), clearances by a brute-force point-to-box distance (`clearance`), the unobserved pose DOF
by hand from d(distance)/d(pose) = [n, (p - origin) x n]. Thresholds are set here, a priori. Where a gate could be
passed by doing nothing, a line beside it proves the ruler can fail.

Device-free and fast (seconds):

    env -u VIRTUAL_ENV PYTHONPATH=/home/bam/robot_skills_probe_wt/src:/home/bam/robot_skills_probe_wt/tests /home/bam/bam_ws/src/core/sim2real/.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_probe_surfaces_plan.py

How these tests read the contract where it leaves room (each is also said in the test it applies to):

- A count "with a factor pair" means rows and cols both >= 2 (4, 6, 9, 16, 32 …): on a face with width a grid is never
  one line, as three taps never are. The other counts (the contract's 5, 7, 11) are the ones with no such pair.
- A face narrower than twice its inset is probed on its centreline (its inset rectangle has no width), not skipped:
  the contract's skip reasons have none for "too narrow", and tap_layout has the no-width rule for exactly this.
- A swipe's legs arrive above its start and leave above its end, at the tap's lift (standoff + radius + travel).
- No element is exempt from a leg's clearance, not even the two the leg connects (see the leg test).
"""

from __future__ import annotations

import copy
import dataclasses
import itertools
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from probe_surfaces_cases import (BASE, CAGE, CELL_START, DEFAULT_INSET_M, PAD_M, PROBE_RADIUS_M, REASONS,
                                  SEED_UNCERTAINTY_M, ProbeArm, ReachSphere, box, box_face, cage, cell, cell_surfaces,
                                  element_of, floor, hand_built_plan, least_clearance, leg_polyline, pipe, plate, rail,
                                  scene, table, two_pads)
from purity import names_in
from robot_skills.skills.calibrate.probe_surfaces import (Follow, ProbeSurfacesPlan, ProbeSwipe, ProbeTap, Surface, Taps,
                                                          plan_probe_surfaces, tap_layout)
from robot_skills.skills.calibrate.touch_scene import Leg

SRC = Path(__file__).resolve().parents[1] / "src"


# ── the types (complete in the contract phase: these pass before any planner exists) ───────────────────────────────


def test_taps_takes_a_whole_count_or_a_whole_grid():
    """Taps is any whole count >= 1, or a rows x cols grid given whole; anything else is refused."""
    assert Taps().count == 9 and Taps().points == 9 and Taps(3).points == 3
    assert Taps(count=9, rows=4, cols=8).points == 32, "with a grid the count is ignored"
    for bad in (dict(count=0), dict(count=-3), dict(count=2.5), dict(count=True), dict(count="9"), dict(rows=3),
                dict(cols=3), dict(rows=0, cols=3), dict(rows=2, cols=1.5)):
        with pytest.raises(ValueError):
            Taps(**bad)
    for taps in (Taps(16), Taps(rows=2, cols=3)):
        assert Taps.from_dict(json.loads(json.dumps(taps.to_dict()))) == taps


def test_follow_refuses_values_that_cannot_be_run():
    """Follow needs at least one line, a positive spacing, force and speed, and "long" or "short"."""
    for bad in (dict(lines=0), dict(lines=1.5), dict(spacing_m=0.0), dict(force_n=-1.0), dict(speed_m_s=0.0),
                dict(spacing_m=float("nan")), dict(along="diagonal")):
        with pytest.raises(ValueError):
            Follow(**bad)
    follow = Follow(lines=3, spacing_m=0.005, force_n=8.0, speed_m_s=0.02, along="short")
    assert Follow.from_dict(json.loads(json.dumps(follow.to_dict()))) == follow
    assert Follow() == Follow(lines=2, spacing_m=0.010, force_n=10.0, speed_m_s=0.05, along="long")


def test_a_surface_names_its_face_and_round_trips_with_either_probe_type():
    """Surface.key is "<element>:<face>" as written; the default is every face, nine taps; JSON keeps the probe type."""
    assert Surface("belt") == Surface("belt", "*", Taps(9), None) and Surface("belt", "+z").key == "belt:+z"
    assert Surface("post_a", "p1:side@90").key == "post_a:p1:side@90"
    for surface in (Surface("belt", "+z", Taps(16), inset_m=0.03), Surface("rail", "-x", Follow(lines=1)),
                    Surface("post", probe=Taps(rows=2, cols=5))):
        assert Surface.from_dict(json.loads(json.dumps(surface.to_dict()))) == surface
    for bad in (dict(element=""), dict(element="belt", face=""), dict(element="belt", probe="taps"),
                dict(element="belt", inset_m=-0.01)):
        with pytest.raises(ValueError):
            Surface(**bad)


def _tap(**changes):
    fields = dict(name="belt/p0:+z/0", surface="belt:p0:+z", element="belt", face="p0:+z", start_xyz_m=(0.5, 0.0, 0.035),
                  approach=(0.0, 0.0, -1.0), seed_point_xyz_m=(0.5, 0.0, 0.0), normal=(0.0, 0.0, 1.0))
    return ProbeTap(**{**fields, **changes})


def test_a_tap_must_be_perpendicular_and_named_for_its_face():
    """A ProbeTap starts off its seed point along the outward normal and approaches against it; anything else is refused."""
    tap = _tap(start_xyz_m=[0.5, 0.0, 0.035], via_xyz_m=[[0.4, 0.1, 0.2]], joints=[0.1, 0.2])
    assert tap.start_xyz_m == (0.5, 0.0, 0.035) and tap.via_xyz_m == ((0.4, 0.1, 0.2),) and tap.joints == (0.1, 0.2)
    assert ProbeTap.from_dict(json.loads(json.dumps(tap.to_dict()))) == tap
    assert _tap().joints is None and _tap().via_xyz_m == ()
    for bad in (dict(approach=(0.0, 0.0, -2.0)),             # not a unit vector
                dict(approach=(0.0, 0.0, 1.0)),              # along the normal, not against it
                dict(approach=(1.0, 0.0, 0.0)),              # sideways
                dict(normal=(0.0, 0.0, 0.5)),
                dict(start_xyz_m=(0.6, 0.0, 0.035)),         # not off the seed point along the normal
                dict(start_xyz_m=(0.5, 0.0, -0.035)),        # behind the face
                dict(surface="belt:+z"),                     # not the resolved key
                dict(face="+z", surface="belt:+z"),          # no primitive index
                dict(element="rail"),                        # the key names another element
                dict(name=""), dict(joints=[]), dict(start_xyz_m=(0.5, 0.0))):
        with pytest.raises(ValueError):
            _tap(**bad)


def _swipe(**changes):
    fields = dict(name="rail/p0:+z/s0", surface="rail:p0:+z", element="rail", face="p0:+z", start_xyz_m=(0.8, -0.3, 0.1),
                  end_xyz_m=(0.8, 0.3, 0.1), normal=(0.0, 0.0, 1.0), spacing_m=0.01, force_n=10.0, speed_m_s=0.05)
    return ProbeSwipe(**{**fields, **changes})


def test_a_swipe_must_lie_in_its_face_and_have_a_length():
    """A ProbeSwipe is a straight slide in its face's plane; no length, off the plane or a bad value is refused."""
    swipe = _swipe(via_xyz_m=[[0.7, -0.3, 0.2]])
    assert swipe.length_m == pytest.approx(0.6) and swipe.direction == pytest.approx((0.0, 1.0, 0.0))
    assert swipe.approach == (0.0, 0.0, -1.0)
    assert ProbeSwipe.from_dict(json.loads(json.dumps(swipe.to_dict()))) == swipe
    for bad in (dict(end_xyz_m=(0.8, -0.3, 0.1)),            # no length
                dict(end_xyz_m=(0.8, 0.3, 0.2)),             # climbs off the face
                dict(normal=(0.0, 0.0, 3.0)), dict(spacing_m=0.0), dict(force_n=0.0), dict(speed_m_s=-0.1),
                dict(surface="rail:+z"), dict(name="")):
        with pytest.raises(ValueError):
            _swipe(**bad)


def test_a_hand_built_plan_equals_its_json_round_trip():
    """A plan is data: to_dict is JSON-native under schema bam-probe-surfaces-plan/1 and from_dict gives an equal plan."""
    for plan in (hand_built_plan(), hand_built_plan(joints=False)):
        data = plan.to_dict()
        assert data["schema"] == "bam-probe-surfaces-plan/1"
        assert json.loads(json.dumps(data)) == data
        assert ProbeSurfacesPlan.from_dict(json.loads(json.dumps(data))) == plan
    with pytest.raises(ValueError, match="schema"):
        ProbeSurfacesPlan.from_dict({**data, "schema": "bam-touch-scene/1"})


def test_a_plan_is_ok_only_with_something_planned_and_every_leg_clear():
    """An empty plan is never ok, and one blocked leg makes a full plan not ok."""
    plan = hand_built_plan()
    assert plan.ok
    assert not dataclasses.replace(plan, taps=(), swipes=(), order=(), legs=()).ok      # every input missing
    blocked = dataclasses.replace(plan.legs[-1], clear=False, blocked_by="rail")
    assert not dataclasses.replace(plan, legs=(*plan.legs[:-1], blocked)).ok


def test_plan_lookups_raise_keyerror_and_an_inconsistent_plan_is_refused():
    """tap() / swipe() find a probe by name or raise KeyError; a plan whose parts disagree cannot be built."""
    plan = hand_built_plan()
    assert plan.tap("belt/p0:+z/1") is plan.taps[1] and plan.swipe("rail/p0:+z/s0") is plan.swipes[0]
    for lookup, name in ((plan.tap, "rail/p0:+z/s0"), (plan.tap, "nope"), (plan.swipe, "belt/p0:+z/0")):
        with pytest.raises(KeyError):
            lookup(name)
    for bad in (dict(order=plan.order[:-1]),                  # a probe missing from the order
                dict(order=(*plan.order, "ghost")),           # a name the plan does not have
                dict(taps=(*plan.taps, plan.taps[0])),        # a name twice
                dict(probe_radius_m=0.0), dict(standoff_m=-0.01),
                dict(joint_names=("j1",)),                    # the taps carry three joint angles
                dict(unobserved={"belt": ("height",)}),       # not a pose DOF
                dict(legs=(Leg("belt/p0:+z/0", "ghost", True),))):
        with pytest.raises(ValueError):
            dataclasses.replace(plan, **bad)


def _assert_poses(plan):
    poses = plan.poses()
    assert list(poses) == list(plan.order)
    taps = {tap.name: tap for tap in plan.taps}
    for name, pose in poses.items():
        probe = taps[name] if name in taps else plan.swipe(name)
        frame = pose.to_matrix()
        assert np.allclose(frame[:3, 3], probe.start_xyz_m, atol=1e-12), name
        assert np.allclose(frame[:3, 2], probe.approach, atol=1e-9), f"{name}: the tool's +Z is along the approach"
        assert np.allclose(frame[:3, :3].T @ frame[:3, :3], np.eye(3), atol=1e-9), name
        assert np.linalg.det(frame[:3, :3]) == pytest.approx(1.0), name


def test_poses_are_one_per_probe_in_order_with_the_tool_z_along_the_approach():
    """plan.poses() answers "what are all the poses you are gonna go to": a Pose per probe, at its start, tool +Z along the approach."""
    plan = hand_built_plan()
    _assert_poses(plan)
    swipe = plan.swipes[0]
    assert np.allclose(plan.poses()[swipe.name].to_matrix()[:3, 0], swipe.direction), "a swipe's tool +X is its travel"
    assert plan.poses().keys() == hand_built_plan().poses().keys()
    backwards = dataclasses.replace(plan, order=tuple(reversed(plan.order)), legs=())
    assert list(backwards.poses()) == list(reversed(plan.order))


def test_the_module_tree_imports_no_backend():
    """No file of probe_surfaces imports a twin, a simulator or a hardware interface (tests/purity.py's ruler)."""
    from robot_skills.skills.calibrate import probe_surfaces

    files = sorted(Path(probe_surfaces.__file__).parent.rglob("*.py"))
    assert {"taps.py", "follow.py", "surface.py", "probe_tap.py", "probe_swipe.py", "plan.py", "probe_contact.py",
            "contacts.py", "layout.py", "__init__.py"} <= {path.name for path in files}
    for path in files:
        assert names_in(path.read_text(encoding="utf-8")) == ([], []), path.name
    assert names_in("from sim2real.fit import scene_objects\n") == ([], ["sim2real.fit"]), "the ruler can fail"


def test_the_public_names_come_from_the_package_root_without_loading_early():
    """`from robot_skills import plan_probe_surfaces, Surface, Taps` works, and `import robot_skills` alone loads neither numpy nor the planner."""
    import robot_skills
    from robot_skills.skills.calibrate import probe_surfaces

    public = [name for name in probe_surfaces.__all__ if not name.isupper()]
    assert {"Taps", "Follow", "Surface", "ProbeTap", "ProbeSwipe", "ProbeSurfacesPlan", "plan_probe_surfaces",
            "tap_layout", "ProbeContact", "ProbeContacts", "probe_contacts", "rederive_contacts"} == set(public)
    for name in public:
        assert getattr(robot_skills, name) is getattr(probe_surfaces, name), name
    with pytest.raises(AttributeError):
        robot_skills.no_such_skill  # noqa: B018
    code = ("import sys, robot_skills; "
            "early = sorted(m for m in sys.modules if m.split('.')[0] == 'numpy' or 'probe_surfaces' in m); "
            "assert not early, early; "
            "from robot_skills import plan_probe_surfaces, Surface, Taps; "
            "assert 'robot_skills.skills.calibrate.probe_surfaces' in sys.modules")
    # the fresh interpreter gets this one's import path (numpy and robot_msgs may live on PYTHONPATH or in site-packages)
    path = os.pathsep.join(entry for entry in (str(SRC), *sys.path) if entry)
    done = subprocess.run([sys.executable, "-c", code], env={"PYTHONPATH": path}, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


# ── tap_layout: the 3x / 9x / 16x / 32x rule ───────────────────────────────────────────────────────────────────────

COUNTS = (1, 2, 3, 4, 5, 7, 9, 16, 32)
RECTANGLES = ((0.20, 0.20), (0.30, 0.10), (0.10, 0.30), (0.50, 0.01))      # (half_u, half_v): square, 3:1, 1:3, 50:1


def _triangle_area(points) -> float:
    (ax, ay), (bx, by), (cx, cy) = points
    return abs((bx - ax) * (cy - ay) - (cx - ax) * (by - ay)) / 2


def _grid_shape(points) -> tuple[int, int]:
    """(points along u, points along v) of a FULL grid that is evenly spaced and centred on the rectangle; asserts it is one."""
    array = np.round(np.asarray(points, float), 9)
    along_u, along_v = np.unique(array[:, 0]), np.unique(array[:, 1])
    assert len(points) == len(along_u) * len(along_v), "not a grid: some row or column is not full"
    assert {tuple(p) for p in array.tolist()} == {(u, v) for u in along_u.tolist() for v in along_v.tolist()}
    for values in (along_u, along_v):
        assert np.allclose(np.diff(values), np.diff(values)[:1], atol=1e-9), "not evenly spaced"
        assert abs(values[0] + values[-1]) <= 1e-9, "not centred on the face"
    return len(along_u), len(along_v)


@pytest.mark.parametrize("half", RECTANGLES)
@pytest.mark.parametrize("count", COUNTS)
def test_tap_layout_returns_exactly_count_points_inside_the_rectangle(count, half):
    """Any count gives exactly that many distinct (u, v) points, every one inside the rectangle, the same every call."""
    points = tap_layout(count, *half)
    assert isinstance(points, list) and len(points) == count and all(len(point) == 2 for point in points)
    array = np.asarray(points, float)
    assert np.all(np.abs(array[:, 0]) <= half[0] + 1e-12) and np.all(np.abs(array[:, 1]) <= half[1] + 1e-12)
    assert len({(round(u, 9), round(v, 9)) for u, v in points}) == count, "two taps on the same spot"
    assert tap_layout(count, *half) == points


def test_one_tap_is_the_centre_of_the_face():
    """A single tap lands in the middle of the rectangle."""
    for half in RECTANGLES:
        assert tap_layout(1, *half) == [pytest.approx((0.0, 0.0), abs=1e-12)]


@pytest.mark.parametrize("half", ((0.20, 0.20), (0.30, 0.10), (0.10, 0.30)))
@pytest.mark.parametrize("count", (2, 3, 4, 5, 7, 9, 11, 16, 32))
def test_tap_layout_spreads_the_taps_over_the_face(count, half):
    """Taps are spread, not bunched: no two closer than half the even spacing sqrt(area / count), and from 4 taps on
    they span at least 45 % of the face both ways."""
    array = np.asarray(tap_layout(count, *half), float)
    even_spacing = math.sqrt(4 * half[0] * half[1] / count)
    closest = min(math.dist(a, b) for a, b in itertools.combinations(array.tolist(), 2))
    assert closest >= 0.5 * even_spacing, f"two taps {closest * 1e3:.1f} mm apart; even spacing is {even_spacing * 1e3:.1f} mm"
    if count >= 4:
        span = np.ptp(array, axis=0)
        assert span[0] >= 0.45 * 2 * half[0] and span[1] >= 0.45 * 2 * half[1], span


@pytest.mark.parametrize("half", RECTANGLES)
def test_three_taps_on_a_face_with_width_are_a_triangle(half):
    """Three taps are never in a line on a 2-D face: their triangle covers at least a tenth of the rectangle."""
    assert _triangle_area(tap_layout(3, *half)) >= 0.10 * 4 * half[0] * half[1]
    assert _triangle_area([(-half[0], 0.0), (0.0, 0.0), (half[0], 0.0)]) == 0.0, "the ruler can fail: three in a line"


@pytest.mark.parametrize(("count", "half_u", "half_v", "shape"), (
    (4, 0.20, 0.20, (2, 2)), (9, 0.20, 0.20, (3, 3)), (16, 0.20, 0.20, (4, 4)),      # squares on a square
    (9, 0.50, 0.02, (3, 3)),                                                        # 9 is 3 x 3 on any face with width
    (6, 0.30, 0.20, (3, 2)), (6, 0.20, 0.30, (2, 3)),
    (16, 0.40, 0.10, (8, 2)), (16, 0.10, 0.40, (2, 8)),                             # the grid follows the face's shape
    (32, 0.40, 0.20, (8, 4)), (32, 0.20, 0.40, (4, 8)),
))
def test_a_count_with_a_factor_pair_is_the_grid_nearest_the_face_shape(count, half_u, half_v, shape):
    """9 on a square is 3 x 3; 16 on a 4:1 face is 8 x 2; a factor pair has both numbers >= 2, so a grid is never a line."""
    assert _grid_shape(tap_layout(count, half_u, half_v)) == shape
    with pytest.raises(AssertionError):                                             # the ruler can fail: 8 of 9 is no grid
        _grid_shape(tap_layout(count, half_u, half_v)[:-1])


@pytest.mark.parametrize("half", RECTANGLES)
@pytest.mark.parametrize("count", (5, 7, 11, 13))
def test_a_count_without_a_grid_is_still_not_collinear(count, half):
    """5, 7, 11, 13 taps on a face with width are never all in one line: some three of them cover at least a twentieth of it."""
    points = tap_layout(count, *half)
    assert len(points) == count
    widest = max(_triangle_area(triple) for triple in itertools.combinations(points, 3))
    assert widest >= 0.05 * 4 * half[0] * half[1]


@pytest.mark.parametrize("count", (1, 2, 3, 5, 9, 16))
def test_a_rectangle_with_no_width_gives_count_points_in_one_line(count):
    """With half_v = 0 the taps are one evenly spaced, centred line along u (three taps too): exactly count of them."""
    points = tap_layout(count, 0.30, 0.0)
    assert len(points) == count
    along = np.sort([point[0] for point in points])
    assert all(abs(point[1]) <= 1e-12 for point in points) and np.all(np.abs(along) <= 0.30 + 1e-12)
    if count == 1:
        assert abs(along[0]) <= 1e-12
    else:
        steps = np.diff(along)
        assert np.all(steps > 0) and np.allclose(steps, steps[0], atol=1e-9), "distinct and evenly spaced"
        assert abs(along[0] + along[-1]) <= 1e-9 and along[-1] - along[0] >= 0.45 * 0.60


# ── the planner ────────────────────────────────────────────────────────────────────────────────────────────────────


def _plan(scene_, surfaces, **options):
    options.setdefault("probe_radius_m", PROBE_RADIUS_M)
    options.setdefault("base_xyz_m", BASE)
    return plan_probe_surfaces(scene_, surfaces, **options)


def _taps_on(plan, surface):
    return [tap for tap in plan.taps if tap.surface == surface]


def _dropped(plan, element, face) -> int:
    return sum(skip.points for skip in plan.skipped if (skip.element, skip.face) == (element, face))


def _reasons(plan, element, face) -> list[str]:
    return [skip.reason for skip in plan.skipped if (skip.element, skip.face) == (element, face)]


def _run_order(plan) -> list:
    probes = {probe.name: probe for probe in (*plan.taps, *plan.swipes)}
    return [probes[name] for name in plan.order]


def test_nothing_asked_plans_nothing_and_is_not_ok():
    """With no surface selected the plan is empty and not ok (the gate's first test: every input missing)."""
    plan = _plan(scene(table()), ())
    assert plan.taps == () and plan.swipes == () and plan.order == () and plan.legs == () and not plan.ok


@pytest.mark.parametrize("count", (1, 3, 9, 16, 32))
def test_taps_plan_exactly_n_perpendicular_touches_inside_the_inset(count):
    """Taps(n) on a big tilted face plans exactly n taps: every seed point on the nominal face inside the inset, every
    start standoff + radius off it along the outward normal, approaching against the normal."""
    scene_ = scene(table(rpy=(0.03, -0.02, 0.5)), floor())
    plan = _plan(scene_, (Surface("table", "+z", Taps(count)),))
    face = box_face(scene_, "table", "p0:+z")
    assert len(plan.taps) == count and not plan.swipes and not plan.skipped
    assert sorted(plan.order) == sorted(tap.name for tap in plan.taps) and len(set(plan.order)) == count
    assert len({tap.seed_point_xyz_m for tap in plan.taps}) == count, "two taps aim at the same point"
    for tap in plan.taps:
        assert (tap.element, tap.face, tap.surface) == ("table", "p0:+z", "table:p0:+z")
        assert re.fullmatch(r"table/p0:\+z/\d+", tap.name), tap.name
        assert face.holds(tap.seed_point_xyz_m, DEFAULT_INSET_M), tap.seed_point_xyz_m
        assert np.allclose(tap.normal, face.normal, atol=1e-12) and np.allclose(tap.approach, -face.normal, atol=1e-12)
        start = np.asarray(tap.seed_point_xyz_m) + face.normal * (plan.standoff_m + PROBE_RADIUS_M)
        assert np.allclose(tap.start_xyz_m, start, atol=1e-12)
        assert tap.joints is None
    # the numbers stage 2 runs on: the start is outside the seed uncertainty, and a face that far the other way is still met
    assert plan.standoff_m > SEED_UNCERTAINTY_M and plan.max_travel_m >= plan.standoff_m + SEED_UNCERTAINTY_M
    assert (plan.probe_radius_m, plan.travel_m, plan.frame_id, plan.joint_names) == (PROBE_RADIUS_M, 0.030, "world", ())
    assert plan.scene_digest == scene_.digest() and plan.surfaces == (Surface("table", "+z", Taps(count)),)
    # the ruler can fail: a point 1 mm off the face, or in the inset's margin, is not held
    assert not face.holds(face.center + face.normal * 0.001, DEFAULT_INSET_M)
    assert not face.holds(face.center + face.axes[0] * (face.half[0] - DEFAULT_INSET_M / 2), DEFAULT_INSET_M)


def test_an_explicit_grid_plans_rows_times_cols_taps():
    """Taps(rows=2, cols=5) plans a 2 x 5 grid (10 taps) and ignores its count."""
    scene_ = scene(table())
    plan = _plan(scene_, (Surface("table", "+z", Taps(count=9, rows=2, cols=5)),))
    face = box_face(scene_, "table", "p0:+z")
    assert len(plan.taps) == 10
    coordinates = np.round([face.coordinates(tap.seed_point_xyz_m)[1:] for tap in plan.taps], 9)
    assert sorted((len(np.unique(coordinates[:, 0])), len(np.unique(coordinates[:, 1])))) == [2, 5]


def test_a_standoff_follows_the_caller_and_one_inside_the_uncertainty_is_refused():
    """standoff_m moves every start; a standoff the seed uncertainty could swallow (the start may begin inside the
    object: touch_scene's rule) or a probe with no radius raises ValueError."""
    scene_ = scene(table())
    plan = _plan(scene_, (Surface("table", "+z", Taps(4)),), standoff_m=0.040)
    assert plan.standoff_m == 0.040
    for tap in plan.taps:
        gap = (np.asarray(tap.start_xyz_m) - np.asarray(tap.seed_point_xyz_m)) @ np.asarray(tap.normal)
        assert gap == pytest.approx(0.040 + PROBE_RADIUS_M)
    with pytest.raises(ValueError):
        _plan(scene_, (Surface("table", "+z"),), standoff_m=0.010, seed_uncertainty_m=0.020)
    with pytest.raises(ValueError):
        plan_probe_surfaces(scene_, (Surface("table", "+z"),), probe_radius_m=0.0)


def test_the_inset_comes_from_the_surface_then_the_plan_then_the_default():
    """Surface.inset_m wins over the planner's inset_m, which wins over probe radius + half the seed uncertainty."""
    scene_ = scene(table())
    face = box_face(scene_, "table", "p0:+z")

    def spans(surface_inset, plan_inset, expected):
        plan = _plan(scene_, (Surface("table", "+z", Taps(16), inset_m=surface_inset),), inset_m=plan_inset)
        assert len(plan.taps) == 16
        assert all(face.holds(tap.seed_point_xyz_m, expected) for tap in plan.taps), (surface_inset, plan_inset)
        return np.ptp([face.coordinates(tap.seed_point_xyz_m)[1:] for tap in plan.taps], axis=0)

    default = spans(None, None, DEFAULT_INSET_M)
    from_plan = spans(None, 0.05, 0.05)
    from_surface = spans(0.10, 0.05, 0.10)
    # a wider margin pulls the taps in: the ruler tells the three insets apart
    assert np.all(default > from_plan + 1e-6) and np.all(from_plan > from_surface + 1e-6)


def test_a_face_is_picked_by_name_with_or_without_its_primitive():
    """"+z" is primitive 0's top, "p1:+z" primitive 1's, "side@180" a cylinder's side station; each tap lands on the face named."""
    scene_ = scene(two_pads(), pipe())
    plan = _plan(scene_, (Surface("frame", "+z", Taps(4)), Surface("frame", "p1:+z", Taps(4)),
                          Surface("frame", "p0:-x", Taps(2)), Surface("pipe", "side@180", Taps(4))))
    assert not plan.skipped
    for face_name, count in (("p0:+z", 4), ("p1:+z", 4), ("p0:-x", 2)):
        face = box_face(scene_, "frame", face_name)
        taps = _taps_on(plan, f"frame:{face_name}")
        assert len(taps) == count, face_name
        for tap in taps:
            assert (tap.element, tap.face) == ("frame", face_name) and tap.name.startswith(f"frame/{face_name}/")
            assert face.holds(tap.seed_point_xyz_m, DEFAULT_INSET_M) and np.allclose(tap.normal, face.normal, atol=1e-12)
    # the ruler can fail: the two pads' tops are 0.10 m apart in height, so a tap on p1 is not on p0's top
    assert not box_face(scene_, "frame", "p0:+z").holds(_taps_on(plan, "frame:p1:+z")[0].seed_point_xyz_m, DEFAULT_INSET_M)
    # the pipe (axis z, radius 0.04, height 0.60, at x = 0.50): its station at 180 deg faces the arm, outward normal -x
    side = _taps_on(plan, "pipe:p0:side@180")
    assert len(side) == 4 and len({tap.seed_point_xyz_m[2] for tap in side}) == 4
    for tap in side:
        assert (tap.element, tap.face) == ("pipe", "p0:side@180")
        assert np.allclose(tap.normal, (-1.0, 0.0, 0.0), atol=1e-12)
        assert np.allclose(tap.seed_point_xyz_m[:2], (0.50 - 0.04, 0.0), atol=1e-12)
        assert abs(tap.seed_point_xyz_m[2]) <= 0.30 - DEFAULT_INSET_M + 1e-9
        start = np.asarray(tap.seed_point_xyz_m) + np.array([-1.0, 0.0, 0.0]) * (plan.standoff_m + PROBE_RADIUS_M)
        assert np.allclose(tap.start_xyz_m, start, atol=1e-12)


def test_star_picks_every_face_and_drops_nothing_silently():
    """"*" probes all six faces of a box, each with the probe asked for: every face is tapped or says why not, and every point is accounted for."""
    scene_ = scene(table())
    plan = _plan(scene_, (Surface("table", "*", Taps(4)),))
    faces = {f"p0:{sign}{axis}" for sign in "+-" for axis in "xyz"}
    planned = {tap.face for tap in plan.taps}
    assert planned | {skip.face for skip in plan.skipped if skip.element == "table"} == faces
    assert "p0:+z" in planned, "the top of a table in front of the arm"
    for face_name in sorted(faces):
        taps = _taps_on(plan, f"table:{face_name}")
        assert len(taps) + _dropped(plan, "table", face_name) == 4, f"{face_name}: 4 points asked"
        face = box_face(scene_, "table", face_name)
        for tap in taps:
            assert face.holds(tap.seed_point_xyz_m, DEFAULT_INSET_M) and np.allclose(tap.normal, face.normal, atol=1e-12)
    for skip in plan.skipped:
        assert skip.reason.split(":")[0] in REASONS and skip.points >= 1, skip


def test_an_unknown_face_or_element_raises_keyerror():
    """A face the element does not have raises KeyError naming the faces it does have; so does an element the scene does not have."""
    scene_ = scene(table(), pipe())
    with pytest.raises(KeyError) as error:
        _plan(scene_, (Surface("table", "+w"),))
    assert "+z" in str(error.value) and "-x" in str(error.value)
    for face in ("p1:+z", "side@90", "top"):
        with pytest.raises(KeyError):
            _plan(scene_, (Surface("table", face),))
    with pytest.raises(KeyError) as error:
        _plan(scene_, (Surface("pipe", "+x"),))
    assert "side@" in str(error.value)
    with pytest.raises(KeyError, match="ghost"):
        _plan(scene_, (Surface("ghost", "+z"),))


def test_a_narrow_face_is_tapped_along_its_centreline_and_says_what_that_leaves_unobserved():
    """A rail top narrower than twice the inset gets its taps in one line down the middle, and the plan reports the
    rotation about that line unobserved. By hand, rows [n, (p - origin) x n]: taps (0, y, h) with n = +z give
    [0, 0, 1, y, 0, 0], which sees z and roll and nothing else."""
    scene_ = scene(rail())
    plan = _plan(scene_, (Surface("rail", "+z", Taps(5)),))
    face = box_face(scene_, "rail", "p0:+z")           # axes: x (half 0.015, narrower than the 0.020 inset), y (half 0.40)
    assert len(plan.taps) == 5 and not plan.skipped
    across = [face.coordinates(tap.seed_point_xyz_m)[1] for tap in plan.taps]
    along = [face.coordinates(tap.seed_point_xyz_m)[2] for tap in plan.taps]
    assert all(face.holds(tap.seed_point_xyz_m, DEFAULT_INSET_M) for tap in plan.taps)
    assert max(abs(v) for v in across) <= 1e-9 and len({round(v, 9) for v in along}) == 5
    assert plan.unobserved == {"rail": ("x", "y", "pitch", "yaw")}
    # the same closed form on other faces: three taps in a triangle see the plane; one tap sees only its height; a
    # cylinder's side station (n = -x, taps (-r, 0, z)) gives [-1, 0, 0, 0, -z, 0]: x and pitch
    assert _plan(scene(table()), (Surface("table", "+z", Taps(3)),)).unobserved == {"table": ("x", "y", "yaw")}
    assert _plan(scene(table()), (Surface("table", "+z", Taps(1)),)).unobserved == {"table": ("x", "y", "roll", "pitch", "yaw")}
    assert _plan(scene(pipe()), (Surface("pipe", "side@180", Taps(4)),)).unobserved == {"pipe": ("y", "z", "roll", "yaw")}


def test_probing_a_second_face_observes_more():
    """The table's top sees z, roll, pitch; its -x face adds x and yaw: only y is left unobserved, per element."""
    scene_ = scene(table(), box("unprobed", (0.55, 0.90, -0.125), (0.20, 0.20, 0.05)))
    plan = _plan(scene_, (Surface("table", "+z", Taps(4)), Surface("table", "-x", Taps(3))))
    assert len(_taps_on(plan, "table:p0:+z")) == 4 and len(_taps_on(plan, "table:p0:-x")) == 3
    assert plan.unobserved == {"table": ("y",)}


def test_an_out_of_reach_face_is_skipped_with_its_reason_and_count():
    """A face the robot copy cannot reach is not planned: it is in `skipped` as unreachable with all its points; without a robot it is planned."""
    scene_ = scene(table(), box("far", (2.0, 0.0, -0.125), (0.20, 0.20, 0.05)))
    surfaces = (Surface("table", "+z", Taps(4)), Surface("far", "+z", Taps(4)))
    plan = _plan(scene_, surfaces, robot=ReachSphere(1.3))
    assert len(_taps_on(plan, "table:p0:+z")) == 4 and _taps_on(plan, "far:p0:+z") == []
    assert _dropped(plan, "far", "p0:+z") == 4 and _reasons(plan, "far", "p0:+z")
    assert all(reason.startswith("unreachable") for reason in _reasons(plan, "far", "p0:+z"))
    assert plan.ok, "the reachable face is still planned"
    assert len(_taps_on(_plan(scene_, surfaces), "far:p0:+z")) == 4, "the control: reach is what dropped them"


def test_a_half_reachable_face_keeps_what_it_reaches_and_counts_the_rest():
    """On a 2 m table reaching past the arm's 1.3 m, the taps within reach are kept and the rest are counted as unreachable: kept + dropped = asked."""
    scene_ = scene(box("long", (1.30, 0.0, -0.125), (2.00, 0.20, 0.05)))
    plan = _plan(scene_, (Surface("long", "+z", Taps(9)),), robot=ReachSphere(1.3))
    kept = _taps_on(plan, "long:p0:+z")
    assert len(kept) >= 1 and _dropped(plan, "long", "p0:+z") >= 1
    assert len(kept) + _dropped(plan, "long", "p0:+z") == 9
    assert all(math.dist(tap.start_xyz_m, BASE) <= 1.3 for tap in kept)
    assert all(reason.startswith("unreachable") for reason in _reasons(plan, "long", "p0:+z"))


def test_a_covered_face_is_in_collision_and_names_what_is_in_the_way():
    """A lid 4 cm above the table top blocks every approach: nothing is planned, the skip says in_collision and names the lid, and the plan is not ok."""
    scene_ = scene(table(), box("lid", (0.55, 0.0, -0.05), (0.40, 0.80, 0.02)))
    plan = _plan(scene_, (Surface("table", "+z", Taps(9)),))
    assert plan.taps == () and _dropped(plan, "table", "p0:+z") == 9 and not plan.ok
    reasons = _reasons(plan, "table", "p0:+z")
    assert reasons and all(reason.startswith("in_collision") and "lid" in reason for reason in reasons)


def test_the_back_of_a_post_is_occluded():
    """The face of a post that looks away from the arm is reached through the post: skipped as occluded; the face that looks at the arm is tapped."""
    scene_ = scene(box("post", (0.60, 0.0, 0.0), (0.08, 0.08, 0.80)))
    plan = _plan(scene_, (Surface("post", "-x", Taps(4)), Surface("post", "+x", Taps(4))))
    assert len(_taps_on(plan, "post:p0:-x")) == 4 and _taps_on(plan, "post:p0:+x") == []
    assert _dropped(plan, "post", "p0:+x") == 4
    assert all(reason.startswith("occluded") for reason in _reasons(plan, "post", "p0:+x"))


def test_follow_plans_its_lines_along_the_long_axis():
    """Follow(lines=2) plans two swipes on the face, each along its long axis from inset to inset, spread across the short axis, carrying the spacing, force and speed asked."""
    scene_ = scene(table())
    plan = _plan(scene_, (Surface("table", "+z", Follow(lines=2, spacing_m=0.005, force_n=8.0, speed_m_s=0.03)),))
    face = box_face(scene_, "table", "p0:+z")
    usable_long, usable_short = 2 * (max(face.half) - DEFAULT_INSET_M), 2 * (min(face.half) - DEFAULT_INSET_M)
    assert plan.taps == () and sorted(swipe.name for swipe in plan.swipes) == ["table/p0:+z/s0", "table/p0:+z/s1"]
    assert sorted(plan.order) == ["table/p0:+z/s0", "table/p0:+z/s1"] and plan.ok
    across = []
    for swipe in plan.swipes:
        assert (swipe.element, swipe.face, swipe.surface) == ("table", "p0:+z", "table:p0:+z")
        assert face.holds(swipe.start_xyz_m, DEFAULT_INSET_M) and face.holds(swipe.end_xyz_m, DEFAULT_INSET_M)
        assert np.allclose(swipe.normal, face.normal, atol=1e-12)
        travel = np.asarray(swipe.end_xyz_m) - np.asarray(swipe.start_xyz_m)
        assert abs(travel @ face.long) == pytest.approx(np.linalg.norm(travel)), "along the long axis"
        assert np.linalg.norm(travel) >= 0.9 * usable_long
        assert (swipe.spacing_m, swipe.force_n, swipe.speed_m_s) == (0.005, 8.0, 0.03)
        across.append(float((np.asarray(swipe.start_xyz_m) - face.center) @ face.short))
    assert abs(across[0] - across[1]) >= 0.45 * usable_short, "the two lines are spread across the short axis"
    assert plan.unobserved == {"table": ("x", "y", "yaw")}, "two lines see the plane, like three taps"


def test_follow_along_the_short_axis_and_on_a_face_too_narrow_for_its_lines():
    """along="short" slides across the face, the lines spread along its length; a rail top narrower than twice the inset gets one line down its middle whatever `lines` asks."""
    scene_ = scene(table())
    plan = _plan(scene_, (Surface("table", "+z", Follow(lines=3, along="short")),))
    face = box_face(scene_, "table", "p0:+z")
    usable_long, usable_short = 2 * (max(face.half) - DEFAULT_INSET_M), 2 * (min(face.half) - DEFAULT_INSET_M)
    assert sorted(swipe.name for swipe in plan.swipes) == [f"table/p0:+z/s{line}" for line in range(3)]
    stations = []
    for swipe in plan.swipes:
        travel = np.asarray(swipe.end_xyz_m) - np.asarray(swipe.start_xyz_m)
        assert abs(travel @ face.short) == pytest.approx(np.linalg.norm(travel)), "along the short axis"
        assert np.linalg.norm(travel) >= 0.9 * usable_short
        assert face.holds(swipe.start_xyz_m, DEFAULT_INSET_M) and face.holds(swipe.end_xyz_m, DEFAULT_INSET_M)
        stations.append(round(float((np.asarray(swipe.start_xyz_m) - face.center) @ face.long), 9))
    assert len(set(stations)) == 3 and max(stations) - min(stations) >= 0.45 * usable_long

    scene_ = scene(rail())
    plan = _plan(scene_, (Surface("rail", "+z", Follow(lines=3)),))
    face = box_face(scene_, "rail", "p0:+z")
    assert [swipe.name for swipe in plan.swipes] == ["rail/p0:+z/s0"] and plan.order == ("rail/p0:+z/s0",)
    (swipe,) = plan.swipes
    travel = np.asarray(swipe.end_xyz_m) - np.asarray(swipe.start_xyz_m)
    assert abs(travel @ face.long) == pytest.approx(np.linalg.norm(travel))
    assert np.linalg.norm(travel) >= 0.9 * 2 * (max(face.half) - DEFAULT_INSET_M)
    for end in (swipe.start_xyz_m, swipe.end_xyz_m):
        assert face.holds(end, DEFAULT_INSET_M) and abs((np.asarray(end) - face.center) @ face.short) <= 1e-9
    assert plan.unobserved == {"rail": ("x", "y", "pitch", "yaw")}, "one line, like taps in a line"


def test_joints_are_filled_with_a_robot_and_absent_without():
    """Without a robot every tap's joints are None and joint_names is empty; with one, each tap carries the joints at its start, in joint_names order."""
    scene_ = scene(table())
    surfaces = (Surface("table", "+z", Taps(4)),)
    bare = _plan(scene_, surfaces)
    assert bare.joint_names == () and all(tap.joints is None for tap in bare.taps)
    plan = _plan(scene_, surfaces, robot=ReachSphere())
    assert plan.joint_names == ("x", "y", "z") and len(plan.taps) == 4
    for tap in plan.taps:
        assert tap.joints == pytest.approx(tap.start_xyz_m), "this copy's joints ARE the point: the start's"
    assert {tap.seed_point_xyz_m for tap in plan.taps} == {tap.seed_point_xyz_m for tap in bare.taps}


def test_the_planner_prefers_probe_joints_when_the_copy_has_it():
    """A copy with probe_joints is asked that (with the approach) instead of inverse_kinematics: the taps carry its six
    joints, and a pose it refuses is unreachable even though the position-only IK would accept it."""
    scene_ = scene(table())
    surfaces = (Surface("table", "+z", Taps(4)), Surface("table", "-x", Taps(2)))
    control = _plan(scene_, surfaces, robot=ReachSphere())
    assert len(_taps_on(control, "table:p0:+z")) == 4 and len(_taps_on(control, "table:p0:-x")) == 2

    arm = ProbeArm()
    plan = _plan(scene_, surfaces, robot=arm)
    assert plan.joint_names == ("x", "y", "z", "ax", "ay", "az") and len(plan.taps) == 6
    for tap in plan.taps:
        assert tap.joints == pytest.approx((*tap.start_xyz_m, *tap.approach)), "asked at the start, with the approach"
        assert any(np.allclose(xyz, tap.start_xyz_m) and np.allclose(approach, tap.approach) for xyz, approach in arm.asked)

    sideways_refused = ProbeArm(refuse=lambda xyz, approach: approach[2] > -0.5)
    plan = _plan(scene_, surfaces, robot=sideways_refused)
    assert len(_taps_on(plan, "table:p0:+z")) == 4 and _taps_on(plan, "table:p0:-x") == []
    assert _dropped(plan, "table", "p0:-x") == 2
    assert all(reason.startswith("unreachable") for reason in _reasons(plan, "table", "p0:-x"))


def test_surfaces_run_in_the_order_given_and_a_face_is_walked_serpentine():
    """The probes run surface by surface in the order asked, and the 16 taps of a face are walked so every step goes to a neighbouring grid point."""
    bar = box("bar", (0.55, 0.40, -0.10), (0.40, 0.03, 0.10))
    scene_ = scene(plate(), bar)
    plan = _plan(scene_, (Surface("plate", "+z", Taps(16)), Surface("bar", "+z", Follow(lines=1)),
                          Surface("plate", "-x", Taps(2))))
    run = _run_order(plan)
    assert len(run) == 16 + 1 + 2 and not plan.skipped
    assert [surface for surface, _ in itertools.groupby(probe.surface for probe in run)] == \
        ["plate:p0:+z", "bar:p0:+z", "plate:p0:-x"]
    assert [(leg.frm, leg.to) for leg in plan.legs] == list(zip(plan.order, plan.order[1:])), "one leg per move"

    face = box_face(scene_, "plate", "p0:+z")
    coordinates = np.round([face.coordinates(tap.seed_point_xyz_m)[1:] for tap in run[:16]], 9)
    cells = [(int(np.searchsorted(np.unique(coordinates[:, 0]), u)), int(np.searchsorted(np.unique(coordinates[:, 1]), v)))
             for u, v in coordinates]
    assert sorted(cells) == [(i, j) for i in range(4) for j in range(4)], "16 taps on a square are a 4 x 4 grid"
    steps = [abs(a[0] - b[0]) + abs(a[1] - b[1]) for a, b in zip(cells, cells[1:])]
    assert steps == [1] * 15, f"a serpentine walk only ever steps to a neighbour: {steps}"
    raster = [(i, j) for j in range(4) for i in range(4)]         # the ruler can fail: row by row jumps back each row
    assert max(abs(a[0] - b[0]) + abs(a[1] - b[1]) for a, b in zip(raster, raster[1:])) > 1


def test_every_clear_leg_keeps_probe_radius_plus_seed_uncertainty_from_every_element():
    """Brute force, independent of the planner: every leg's polyline (previous lifted top, its vias, next lifted top),
    sampled every 2 mm, stays at least probe radius + seed uncertainty (30 mm) from every element's solid.

    Exempt elements: NONE, not even the two a leg connects. A lifted top sits standoff + radius + travel off its own
    nominal face, which is always more than radius + uncertainty (the standoff exceeds the uncertainty), so the ends
    of a leg already keep the clearance from their own element; and a leg that walks round a corner of the element it
    is probing must not graze it, because that element may be off by the whole seed uncertainty too.

    The scene (probe_surfaces_cases.cell) has three moves with an element squarely between their ends, so the gate
    can fail: their straight chords pass THROUGH a rail."""
    scene_ = cell()
    plan = _plan(scene_, cell_surfaces(), robot=ReachSphere(), start_xyz_m=CELL_START)
    assert len(plan.taps) == 9 + 4 + 3 + 3 and len(plan.swipes) == 1 and not plan.skipped
    assert [(leg.frm, leg.to) for leg in plan.legs] == list(zip(("start", *plan.order), plan.order))
    assert plan.ok, [leg for leg in plan.legs if not leg.clear]
    probes = {probe.name: probe for probe in (*plan.taps, *plan.swipes)}
    for leg in plan.legs:
        assert probes[leg.to].via_xyz_m == leg.via, "a probe carries the vias of the leg that brings the probe to it"
        least, nearest = least_clearance(scene_, leg_polyline(plan, leg, CELL_START))
        assert least >= PAD_M - 1e-9, f"leg {leg.frm} -> {leg.to} comes within {least * 1e3:.1f} mm of {nearest}"

    between = {("start", "belt"): "rail_near", ("rail_far", "post"): "rail_far", ("post", "rail_near"): "rail_far"}
    found = set()
    for leg in plan.legs:
        ends = (element_of(plan, leg.frm), element_of(plan, leg.to))
        if ends in between:
            found.add(ends)
            least, nearest = least_clearance(scene_, leg_polyline(plan, leg, CELL_START, with_vias=False))
            assert (least, nearest) == (0.0, between[ends]), f"{ends}: the straight chord passes through {between[ends]}"
            assert leg.via and leg.clear, f"{ends}: routed round {between[ends]}"
    assert found == set(between)


def test_a_leg_nothing_clears_makes_the_plan_not_ok():
    """A block inside a closed cage cannot be reached from a block outside: that leg is not clear, names what blocks
    it, and the plan is not ok. With the roof off the same leg goes up and over the wall and the plan is ok."""
    surfaces = (Surface("outer", "+z", Taps(1)), Surface("inner", "+z", Taps(1)))
    closed_scene = cage(roof=True)
    closed = _plan(closed_scene, surfaces)
    assert [tap.element for tap in _run_order(closed)] == ["outer", "inner"], "both blocks are tapped: only the leg is blocked"
    (leg,) = closed.legs
    assert not leg.clear and leg.blocked_by in CAGE and not closed.ok
    least, nearest = least_clearance(closed_scene, leg_polyline(closed, leg, with_vias=False))
    assert least == 0.0 and nearest in CAGE, "the straight chord passes through a wall"

    open_scene = cage(roof=False)
    opened = _plan(open_scene, surfaces)
    (leg,) = opened.legs
    assert leg.clear and leg.via and opened.ok
    assert max(via[2] for via in leg.via) >= 0.22 + PAD_M - 1e-9, "over the wall (its top is at z = 0.22): the only way in"
    least, nearest = least_clearance(open_scene, leg_polyline(opened, leg))
    assert least >= PAD_M - 1e-9, f"comes within {least * 1e3:.1f} mm of {nearest}"


def test_the_plan_is_deterministic_and_leaves_its_inputs_alone():
    """Two calls with the same inputs give equal plans and equal to_dict(); the scene and the surfaces are untouched."""
    scene_ = cell()
    surfaces = list(cell_surfaces())
    before = (scene_.digest(), scene_.to_dict(), copy.deepcopy(surfaces))
    first = _plan(scene_, surfaces, robot=ReachSphere(), start_xyz_m=CELL_START)
    second = _plan(cell(), tuple(cell_surfaces()), robot=ReachSphere(), start_xyz_m=list(CELL_START))
    assert first.to_dict() == second.to_dict() and first == second
    assert (scene_.digest(), scene_.to_dict(), surfaces) == before
    assert first.surfaces == tuple(surfaces)


def test_a_planned_plan_equals_its_json_round_trip():
    """Whatever the planner returns — joints, vias, a swipe, skips, a blocked leg — survives json.dumps / from_dict unchanged."""
    plans = (_plan(cell(), cell_surfaces(), robot=ReachSphere(), start_xyz_m=CELL_START),
             _plan(cage(roof=True), (Surface("outer", "+z", Taps(1)), Surface("inner", "+z", Taps(1)))),
             _plan(scene(table()), (Surface("table", "*", Taps(4)),)))
    for plan in plans:
        data = plan.to_dict()
        assert json.loads(json.dumps(data)) == data
        assert ProbeSurfacesPlan.from_dict(json.loads(json.dumps(data))) == plan


def test_planned_poses_are_one_per_probe_with_the_tool_z_along_the_approach():
    """For a planned cell, plan.poses() has one Pose per item of plan.order, at its start, tool +Z along its approach."""
    _assert_poses(_plan(cell(), cell_surfaces(), robot=ReachSphere(), start_xyz_m=CELL_START))


# ── what stage 2 executes (on the hand-built plan: no planner needed) ──────────────────────────────────────────────


def test_tap_spec_runs_the_taps_in_order():
    """plan.tap_spec(**guard) is a TouchOffSpec with one Touch per tap in plan.order (same name, start, approach,
    vias), the plan's lift and miss distance, and the caller's guard on top."""
    from robot_skills.skills.calibrate.touch_off import SafetyTrip, TouchOffSpec

    plan = hand_built_plan()
    guard = dict(stop_residual_nm={"j1": 0.5}, safety=SafetyTrip(load_nm={"j1": 30.0}, short_nm={"j1": 30.0}),
                 samples=3, speed_m_s=0.005)
    spec = plan.tap_spec(**guard)
    assert isinstance(spec, TouchOffSpec)
    taps = [probe for probe in _run_order(plan) if isinstance(probe, ProbeTap)]
    assert [touch.name for touch in spec.touches] == [tap.name for tap in taps], "the taps in order; a swipe is no touch"
    for touch, tap in zip(spec.touches, taps, strict=True):
        assert touch.start_xyz_m == tap.start_xyz_m and touch.approach_dir == tap.approach
        assert touch.via_xyz_m == tap.via_xyz_m
    assert spec.travel_z_m == plan.travel_m and spec.max_travel_m == plan.max_travel_m
    assert (spec.samples, spec.speed_m_s, spec.stop_residual_nm) == (3, 0.005, {"j1": 0.5})
    assert plan.tap_spec(**guard, max_travel_m=0.040).max_travel_m == 0.040, "the caller's guard wins"
    assert TouchOffSpec.from_dict(json.loads(json.dumps(spec.to_dict()))) == spec
    backwards = dataclasses.replace(plan, order=tuple(reversed(plan.order)), legs=())
    assert [touch.name for touch in backwards.tap_spec(**guard).touches] == [tap.name for tap in reversed(taps)]


def test_swipe_specs_describe_each_slide():
    """plan.swipe_specs() is one FollowSurfaceSpec per swipe in plan.order: its two surface points, the face normal, the force and the speed."""
    from robot_skills.skills.contact.follow_surface import FollowSurfaceSpec

    plan = hand_built_plan()
    extra = ProbeSwipe(name="belt/p0:+z/s0", surface="belt:p0:+z", element="belt", face="p0:+z",
                       start_xyz_m=(0.45, -0.30, -0.10), end_xyz_m=(0.65, -0.30, -0.10), normal=(0.0, 0.0, 1.0),
                       spacing_m=0.02, force_n=6.0, speed_m_s=0.02)
    plan = dataclasses.replace(plan, swipes=(*plan.swipes, extra), order=(extra.name, *plan.order))
    specs = plan.swipe_specs()
    swipes = [probe for probe in _run_order(plan) if isinstance(probe, ProbeSwipe)]
    assert [swipe.name for swipe in swipes] == ["belt/p0:+z/s0", "rail/p0:+z/s0"] and len(specs) == 2
    for spec, swipe in zip(specs, swipes, strict=True):
        assert isinstance(spec, FollowSurfaceSpec)
        assert tuple(spec.start_xyz_m) == swipe.start_xyz_m and tuple(spec.end_xyz_m) == swipe.end_xyz_m
        assert tuple(spec.normal) == swipe.normal
        assert (spec.force_n, spec.speed_m_s) == (swipe.force_n, swipe.speed_m_s)
