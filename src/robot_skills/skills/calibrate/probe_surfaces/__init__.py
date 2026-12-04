"""Probe surfaces: one way to touch any surface of the scene, in three stages that never mix.

    1. PLAN     plan_probe_surfaces(scene, surfaces, probe_radius_m=...) -> ProbeSurfacesPlan      (pure)
    2. EXECUTE  any Callable[[ProbeSurfacesPlan], ProbeContacts]: the geometric sim, the MuJoCo twin, the real arm
                (never the skill's job; `probe_contacts` turns a touch_off / follow_surface run into the record;
                `plan.tap_spec(**guard)` / `plan.swipe_specs()` are what TouchOffController / FollowSurface run)
    3. FIT      robot_probe.fit reads `ProbeContacts.for_fit()`: planes, the whole CAD model, single parts

MOVED (2026-12-04) to robot_probe, the surface-probing package (Zach, 2026-12-04: "make this a stable sub assembly ...
add this as a package to robot-sdk"; "really it's a more general skill that could be used to home all sorts of
things"). Every name here is robot_probe.plan's, except ProbeSurfacesPlan / plan_probe_surfaces (plan.py), which add
the TouchOffSpec and FollowSurfaceSpec builders only robot_skills can make. The other modules of this folder are
robot_probe's under their old names. WHY (Zach, 2026-12-02): "we want it to be quite pure and functional ... We have a
robot we have a scene. You can then select like any surfaces in the scene. Then you can kinda select the probe type,
whether touching (3x, 9x, 16x, 32x etc) or like continuous following ... it basically gets all these points on all of
the surfaces."
"""

from robot_probe.plan import (CONTACTS_SCHEMA, Follow, ProbeContact, ProbeContacts, ProbeSwipe, ProbeTap, Surface,
                              Taps, probe_contacts, rederive_contacts, tap_layout)

from .plan import PLAN_SCHEMA, ProbeSurfacesPlan, plan_probe_surfaces

__all__ = [
    "CONTACTS_SCHEMA",
    "PLAN_SCHEMA",
    "Follow",
    "ProbeContact",
    "ProbeContacts",
    "ProbeSurfacesPlan",
    "ProbeSwipe",
    "ProbeTap",
    "Surface",
    "Taps",
    "plan_probe_surfaces",
    "probe_contacts",
    "rederive_contacts",
    "tap_layout",
]
