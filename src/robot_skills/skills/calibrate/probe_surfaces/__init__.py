"""Probe surfaces: one way to touch any surface of the scene, in three stages that never mix.

    1. PLAN     plan_probe_surfaces(scene, surfaces, probe_radius_m=...) -> ProbeSurfacesPlan      (here, pure)
    2. EXECUTE  any Callable[[ProbeSurfacesPlan], ProbeContacts]: the geometric sim, the MuJoCo twin, the real arm
                (never the skill's job; `probe_contacts` turns a touch_off / follow_surface run into the record)
    3. FIT      sim2real.fit reads `ProbeContacts.for_fit()`: planes, the whole CAD model, single parts

WHY (Zach, 2026-12-02): "we want it to be quite pure and functional … We have a robot we have a scene. You can then
select like any surfaces in the scene. Then you can kinda select the probe type, whether touching (3x, 9x, 16x, 32x
etc) or like continuous following … it basically gets all these points on all of the surfaces."

One type per file. It grows from touch_scene.py (which stays as it is) and reuses its faces, skips, legs and
observability by import.
"""

from .contacts import CONTACTS_SCHEMA, ProbeContacts, probe_contacts, rederive_contacts
from .follow import Follow
from .layout import tap_layout
from .plan import PLAN_SCHEMA, ProbeSurfacesPlan, plan_probe_surfaces
from .probe_contact import ProbeContact
from .probe_swipe import ProbeSwipe
from .probe_tap import ProbeTap
from .surface import Surface
from .taps import Taps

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
