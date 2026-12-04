"""ProbeSurfacesPlan and plan_probe_surfaces: stage 1 of probing surfaces, PLAN, as robot_skills runs it.

    plan = plan_probe_surfaces(scene, (Surface("belt", "+z", Taps(9)), Surface("rail_far", "-x", Follow(lines=2))),
                               probe_radius_m=0.010, robot=copy)
    print(plan.describe(branch=copy))  # the ordered taps and slides (robot_probe)
    run_touch_off(hw, copy, plan.tap_spec(**guard))        # stage 2 is the caller's: running is never the skill's job
    follow_surface(..., plan.swipe_specs())

MOVED (2026-12-04): the planner and the plan type are robot_probe's (robot_probe.plan.plan), the stable home of the
surface-probing API (Zach, 2026-12-04: "make this a stable sub assembly ... add this as a package to robot-sdk").
What stays here is what only robot_skills can build, because the types are its own controllers' specs: `tap_spec`
(a TouchOffSpec for TouchOffController) and `swipe_specs` (FollowSurfaceSpec for FollowSurface). robot_probe is a
leaf and may not import robot_skills, so this ProbeSurfacesPlan subclasses robot_probe's and adds the two;
`plan_probe_surfaces` here returns it. Everything else (fields, checks, JSON, poses, describe) is robot_probe's.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

from robot_probe.plan.plan import (MISS_MARGIN_M, PLAN_SCHEMA, START, STANDOFF_MARGIN_M,  # noqa: F401  (re-exported)
                                   _tool_pose)
from robot_probe.plan.plan import ProbeSurfacesPlan as _ProbeSurfacesPlan
from robot_probe.plan.plan import plan_probe_surfaces as _plan_probe_surfaces

if TYPE_CHECKING:
    from collections.abc import Sequence

    from robot_msgs.manipulation.collision_scene import CollisionScene
    from robot_probe.plan.surface import Surface

    from ...contact.follow_surface import FollowSurfaceSpec
    from ..touch_off import TouchOffSpec


class ProbeSurfacesPlan(_ProbeSurfacesPlan):
    """robot_probe's ProbeSurfacesPlan, plus the specs robot_skills' controllers run (see the module docstring)."""

    def tap_spec(self, **guard: Any) -> TouchOffSpec:
        """The TouchOffSpec that runs this plan's taps with run_touch_off, as TouchScenePlan.spec does: one Touch per
        tap in `order` (name, start_xyz_m, approach_dir = approach, via_xyz_m, surface = the tap's element), the
        plan's lift (`travel_z_m` = travel_m) and miss distance (`max_travel_m`) unless the caller's `guard` sets
        them, and the caller's guard (stop_residual_nm, safety, speeds, samples …: the arm's values). Swipes are not
        in it (see `swipe_specs`).

        A tap's vias are those of the move from the probe BEFORE it in `order` (its entry in `legs`). In a plan of
        taps alone, run whole and in order, every move is the one that was routed. Where a swipe comes between two
        taps the move into the second was routed from the swipe's end: run the swipe there (the taps before it, the
        swipe, the taps after it), or the arm is not where that move starts.

        Acceptance: tests/test_probe_surfaces_plan.py::test_tap_spec_runs_the_taps_in_order."""
        from ..touch_off import Touch, TouchOffSpec

        taps = {tap.name: tap for tap in self.taps}
        # WHY surface = the element (as touch_scene): a runner groups its sessions by it, one per scene object
        touches = tuple(Touch(name=name, start_xyz_m=taps[name].start_xyz_m, approach_dir=taps[name].approach,
                              surface=taps[name].element, via_xyz_m=taps[name].via_xyz_m)
                        for name in self.order if name in taps)
        guard.setdefault("travel_z_m", self.travel_m)
        guard.setdefault("max_travel_m", self.max_travel_m)
        guard.setdefault("name", "probe-surfaces")
        return TouchOffSpec(touches=touches, **guard)

    def swipe_specs(self) -> tuple[FollowSurfaceSpec, ...]:
        """One FollowSurfaceSpec per swipe, in `order`: its start and end surface points, the face normal, the set
        force and the speed (skills/contact/follow_surface.py runs each), approaching from where a tap would start.

        Acceptance: tests/test_probe_surfaces_plan.py::test_swipe_specs_describe_each_slide."""
        from ...contact.follow_surface import FollowSurfaceSpec

        swipes = {swipe.name: swipe for swipe in self.swipes}
        # WHY the approach height is the plan's, not FollowSurfaceSpec's 20 mm: the plan starts every probe further
        # off the nominal face than the face may be wrong by (standoff > seed uncertainty). A slide that began
        # nearer than that could begin inside the surface it is looking for.
        return tuple(FollowSurfaceSpec(start_xyz_m=swipes[name].start_xyz_m, end_xyz_m=swipes[name].end_xyz_m,
                                       normal=swipes[name].normal, force_n=swipes[name].force_n,
                                       speed_m_s=swipes[name].speed_m_s,
                                       approach_height_m=self.standoff_m + self.probe_radius_m)
                     for name in self.order if name in swipes)

    @classmethod
    def of(cls, plan: _ProbeSurfacesPlan) -> ProbeSurfacesPlan:
        """robot_probe's plan as this one (the same fields): e.g. a plan from robot_probe.run or a saved result."""
        return plan if type(plan) is cls else cls(**{f.name: getattr(plan, f.name) for f in dataclasses.fields(plan)})


def plan_probe_surfaces(scene: CollisionScene, surfaces: Sequence[Surface], **options: Any) -> ProbeSurfacesPlan:
    """robot_probe.plan_probe_surfaces (same arguments, same plan), as robot_skills' ProbeSurfacesPlan."""
    return ProbeSurfacesPlan.of(_plan_probe_surfaces(scene, surfaces, **options))


plan_probe_surfaces.__doc__ = (plan_probe_surfaces.__doc__ or "") + "\n\n" + (_plan_probe_surfaces.__doc__ or "")

__all__ = ["PLAN_SCHEMA", "START", "ProbeSurfacesPlan", "plan_probe_surfaces"]
