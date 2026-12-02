"""Acceptance for the follow_surface skill on the UR5e + 2F-85 MuJoCo bench (robot_controllers bench/surface.py).

Frozen 2026-12-01 before tuning:
- SF1-SF4 are the gates first frozen in robot_controllers (tests/test_surface_acceptance.py there, 731c7ec), moved here
  with the step logic (CONTRACT amendment 7 there); SF5 (the vertical wall) is new.
- The angle suite: a plane at each orientation, with an edge (the step is named within 5 mm, the drop bounded) and
  without (no step), plus the orientations the UR5e cannot do, asserted as such with their reason.
- The re-check: on, it names two steps and the second (the answer) is within the same 5 mm. Whether it is BETTER is
  measured, not gated (docs/follow_surface_study.py).
"""

from __future__ import annotations

import pytest

pytest.importorskip("mujoco")
pytest.importorskip("robot_controllers.bench.surface")

from follow_surface_bench import driver  # noqa: E402
from robot_controllers.bench import surface as S  # noqa: E402
from robot_controllers.bench.types import Gate  # noqa: E402

KEEPS_CONTACT = (
    Gate("contact_fraction_pct", ">=", 99.0, "the tool left the surface while it should have been sliding on it"),
    Gate("force_peak_n", "<=", 25.0, "an impact or a press well above the 10 N set force"),
    Gate("aborted", "==", 0, "the force limit tripped"),
)
NAMES_THE_EDGE = (
    Gate("steps_named", "==", 1, "it slid off the surface without naming the step"),
    Gate("edge_error_mm", "<=", 5.0, "the named edge is not where the surface ends"),
    Gate("drop_below_surface_mm", "<=", 8.0, "it chased the surface down past the bounded drop"),
)
RUNGS = {
    "SF1.TableSlide": ("table_slide", KEEPS_CONTACT + (
        Gate("force_rms_error_n", "<=", 3.0, "the normal force wandered off its 10 N set point"),
        Gate("slide_distance_mm", ">=", 240.0, "it did not slide the 250 mm path"),
        Gate("steps_named", "==", 0, "it named a step on a flat belt"))),
    "SF2.TableEdge": ("table_edge", KEEPS_CONTACT + NAMES_THE_EDGE),
    "SF3.ColumnEdge": ("column_edge", KEEPS_CONTACT + NAMES_THE_EDGE),
    "SF4.GentleSlope": ("slope", KEEPS_CONTACT + (
        Gate("force_rms_error_n", "<=", 3.0, "the normal force wandered off its set point on the ramp"),
        Gate("slide_distance_mm", ">=", 240.0, "it did not slide the ramp"),
        Gate("steps_named", "==", 0, "a smooth 4° ramp was named a step (false positive)"))),
    "SF5.VerticalWallEdge": ("vertical_wall", KEEPS_CONTACT + NAMES_THE_EDGE),
}

# (name, degrees about x, degrees about y): n = Ry(b) Rx(a) (0, 0, 1)
ANGLES = (
    ("horizontal", 0, 0), ("x+20", 20, 0), ("x-20", -20, 0), ("y-20", 0, -20), ("y+20", 0, 20), ("x+45", 45, 0),
    ("y-45", 0, -45), ("y+45", 0, 45), ("x+30_y-30", 30, -30), ("steep_y-70", 0, -70),
    ("vertical_facing_robot", 0, -90), ("vertical_side_x+90", 90, 0), ("vertical_side_x-90", -90, 0),
    ("overhang_y-135", 0, -135), ("ceiling", 180, 0),
)
# Out of the UR5e's reach in this cell, and why (asserted, never skipped silently): a vertical face looking away from
# the robot at x = 0.45 m - to press on it the arm must reach around the slab, and every IK solution's links pass
# through it (arm_hits_scene).
INFEASIBLE = {"vertical_facing_away": (0, 90, "passes through the slab")}
# WHY added after the suite's first run (2026-12-01; the only expectation changed, no gate): the ceiling's no-edge slab
# runs 0.24 m, and at the slide's end every IK solution puts the forearm through it; the ceiling WITH an edge (a 0.12 m
# slab) is reachable and passes. Asserted infeasible here, with its reason, rather than dropped.
INFEASIBLE_LAYOUTS = {("ceiling", False): "end: the arm passes through the slab"}


def _failures(metrics, gates):
    from robot_controllers.bench.types import judge

    return [f"{g.label}: got {metrics.get(g.metric)}" for g in gates if not judge(g, metrics.get(g.metric)).passed]


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("rung", list(RUNGS), ids=str)
def test_every_surface_rung_passes_its_gates(rung, seed):
    scene, gates = RUNGS[rung]
    metrics = S.surface_metrics(S.run_surface(S.SCENES[scene], driver_factory=driver(), seed=seed))
    failed = _failures(metrics, gates)
    assert not failed, f"{rung} seed {seed}: " + "; ".join(failed)


@pytest.mark.parametrize("edge", [True, False], ids=["edge", "no_edge"])
@pytest.mark.parametrize("case", ANGLES, ids=lambda c: c[0])
def test_a_plane_at_every_angle(case, edge):
    name, about_x, about_y = case
    scene = S.plane_scene(name, about_x, about_y, edge=edge)
    feasible, why = S.ik_feasible(S.scene_model(scene), scene)
    if (name, edge) in INFEASIBLE_LAYOUTS:
        assert not feasible and INFEASIBLE_LAYOUTS[(name, edge)] in why, why
        return
    assert feasible, f"{name}: expected reachable, got: {why}"
    metrics = S.surface_metrics(S.run_surface(scene, driver_factory=driver()))
    gates = KEEPS_CONTACT + (NAMES_THE_EDGE if edge else (Gate("steps_named", "==", 0, "a step on a whole plane"),))
    failed = _failures(metrics, gates)
    assert not failed, f"{name} ({'edge' if edge else 'no edge'}): " + "; ".join(failed)


@pytest.mark.parametrize("name", list(INFEASIBLE))
def test_these_orientations_are_out_of_reach_and_say_why(name):
    about_x, about_y, reason = INFEASIBLE[name]
    scene = S.plane_scene(name, about_x, about_y)
    feasible, why = S.ik_feasible(S.scene_model(scene), scene)
    assert not feasible and reason in why, why


@pytest.mark.parametrize("scene", ["table_edge", "vertical_wall"])
def test_the_recheck_names_a_second_step_and_it_is_the_answer(scene):
    log = S.run_surface(S.SCENES[scene], driver_factory=driver(recheck=True))
    steps = [e for e in log.events if e.name == "surface_step"]
    assert len(steps) == 2 and steps[1].payload["recheck"], [e.name for e in log.events]
    metrics = S.surface_metrics(log)
    assert metrics["edge_error_mm"] <= 5.0 and metrics["drop_below_surface_mm"] <= 8.0, metrics
