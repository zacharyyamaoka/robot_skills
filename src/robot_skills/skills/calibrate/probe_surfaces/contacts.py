"""ProbeContacts, probe_contacts and rederive_contacts: what a probing run measured, as one record.

    controller = run_touch_off(hw, copy, plan.tap_spec(**guard))             # stage 2: the caller's
    contacts = probe_contacts(plan, controller.calls, kinematics="ur5e-nominal", executor="ur5e-mujoco-twin")
    contacts.for_fit()                # plain records the fit stage reads (it never imports robot_skills)
    rederive_contacts(contacts, better_arm.tool_position, kinematics="ur5e-calibrated")   # same touches, new model

An executor is any `Callable[[ProbeSurfacesPlan], ProbeContacts]`: the geometric sim builds a ProbeContacts
directly; a runner that drives touch_off / follow_surface turns its records into one with `probe_contacts`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ..touch_scene import FreeSegment
from ._values import names, number, text, xyz
from .plan import ProbeSurfacesPlan
from .probe_contact import ProbeContact

CONTACTS_SCHEMA = "bam-probe-contacts/1"
NOT_RUN = "not run"      # `failed[name]` of a planned probe the runner never reached
FIT_KEYS = ("touch", "surface", "element", "face", "how", "center_xyz_m", "approach", "probe_radius_m", "sigma_m")


@dataclass(frozen=True)
class ProbeContacts:
    """Every contact of one run, plus what did not produce one. Nothing planned goes missing: a planned probe is in
    `contacts`, in `missed` (ran its whole travel and met nothing) or in `failed` (name -> what stopped it; a probe
    the runner never reached is "not run").

    - `free`: touch_scene.FreeSegment — space the probe swept without contact (an approach, or a miss's whole travel).
    - `joint_names`: the order of every contact's `joints`. `kinematics`: the kinematic model `center_xyz_m` was
      derived through (a name or a digest). `executor`: "geometric" | "ur5e-mujoco-twin" | "real:<robot>".
    - `aborted`: the run stopped early (an abort or a safety trip)."""

    contacts: tuple[ProbeContact, ...]
    missed: tuple[str, ...] = ()
    failed: Mapping[str, str] = field(default_factory=dict)
    free: tuple[FreeSegment, ...] = ()
    joint_names: tuple[str, ...] = ()
    kinematics: str = ""
    frame_id: str = "world"
    executor: str = ""
    aborted: bool = False

    def __post_init__(self) -> None:
        put = object.__setattr__
        contacts = tuple(self.contacts)
        if any(not isinstance(contact, ProbeContact) for contact in contacts):
            raise ValueError("ProbeContacts.contacts must all be ProbeContact")
        put(self, "contacts", contacts)
        put(self, "missed", names(self.missed, "ProbeContacts.missed"))
        put(self, "failed", {text(name, "ProbeContacts.failed key"): str(why) for name, why in dict(self.failed).items()})
        free = tuple(self.free)
        if any(not isinstance(segment, FreeSegment) for segment in free):
            raise ValueError("ProbeContacts.free must all be touch_scene.FreeSegment")
        # touch_scene's record carries no checks of its own: store it plain, so the record equals its JSON round trip
        put(self, "free", tuple(FreeSegment(text(s.touch, "FreeSegment.touch"), xyz(s.a, "FreeSegment.a"),
                                            xyz(s.b, "FreeSegment.b"), number(s.radius_m, "FreeSegment.radius_m"),
                                            str(s.kind)) for s in free))
        put(self, "joint_names", names(self.joint_names, "ProbeContacts.joint_names"))
        for label in ("kinematics", "executor"):
            if not isinstance(getattr(self, label), str):
                raise ValueError(f"ProbeContacts.{label} must be a string, got {getattr(self, label)!r}")
        text(self.frame_id, "ProbeContacts.frame_id")
        put(self, "aborted", bool(self.aborted))

        seen = [contact.name for contact in self.contacts]
        twice = sorted({name for name in seen if seen.count(name) > 1})
        if twice:
            raise ValueError(f"ProbeContacts: contact names must be unique, repeated: {twice}")
        for contact in self.contacts:
            if contact.joints is not None and len(contact.joints) != len(self.joint_names):
                raise ValueError(f"ProbeContacts: contact {contact.name!r} has {len(contact.joints)} joint angles for "
                                 f"joint_names {self.joint_names}")

    def for_surface(self, surface: str) -> tuple[ProbeContact, ...]:
        """The contacts on one resolved face key ("<element>:p<i>:<face>"), in the order they were made."""
        return tuple(contact for contact in self.contacts if contact.surface == surface)

    @property
    def surfaces(self) -> tuple[str, ...]:
        """The resolved face keys that have contacts, in first-seen order."""
        return tuple(dict.fromkeys(contact.surface for contact in self.contacts))

    def for_fit(self) -> list[dict[str, Any]]:
        """The contacts as plain records, one dict per contact with exactly `FIT_KEYS`. These are
        touch_scene_result(...).for_fit()'s keys plus `surface`, `how` and `approach`, so the existing
        fit_scene_objects reads them unchanged and the fit stage never imports robot_skills."""
        return [{"touch": c.name, "surface": c.surface, "element": c.element, "face": c.face, "how": c.how,
                 "center_xyz_m": list(c.center_xyz_m), "approach": list(c.approach),
                 "probe_radius_m": c.probe_radius_m, "sigma_m": c.sigma_m} for c in self.contacts]

    def to_dict(self) -> dict[str, Any]:
        """JSON-native (lists, dicts, numbers, strings): `json.loads(json.dumps(d)) == d`."""
        return {"schema": CONTACTS_SCHEMA, "frame_id": self.frame_id, "executor": self.executor,
                "kinematics": self.kinematics, "aborted": self.aborted, "joint_names": list(self.joint_names),
                "contacts": [contact.to_dict() for contact in self.contacts], "missed": list(self.missed),
                "failed": dict(self.failed),
                "free": [{"touch": s.touch, "a": list(s.a), "b": list(s.b), "radius_m": s.radius_m, "kind": s.kind}
                         for s in self.free]}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ProbeContacts:
        if data.get("schema") != CONTACTS_SCHEMA:
            raise ValueError(f"not a {CONTACTS_SCHEMA} record: schema {data.get('schema')!r}")
        return cls(contacts=tuple(ProbeContact.from_dict(c) for c in data["contacts"]),
                   missed=tuple(data.get("missed", ())), failed=dict(data.get("failed", {})),
                   free=tuple(FreeSegment(s["touch"], tuple(s["a"]), tuple(s["b"]), s["radius_m"], s["kind"])
                              for s in data.get("free", ())),
                   joint_names=tuple(data.get("joint_names", ())), kinematics=data.get("kinematics", ""),
                   frame_id=data.get("frame_id", "world"), executor=data.get("executor", ""),
                   aborted=data.get("aborted", False))


def probe_contacts(plan: ProbeSurfacesPlan, calls: Sequence[Mapping[str, Any]],
                   swipes: Sequence[Mapping[str, Any]] = (), events: Sequence[Mapping[str, Any]] = (), *,
                   kinematics: str = "", executor: str = "") -> ProbeContacts:
    """Runner records -> contacts.

    `calls`: TouchOffController.calls, one per tap that ran (as touch_scene_result reads them: name, start_xyz_m,
    direction, contact_s_m, spread_m, samples, max_travel_m, out.stopped_by, out.traces[]). A call with a
    `contact_s_m` is a contact: centre = start + direction x contact_s_m, `travel_m` = contact_s_m, `sigma_m` = the
    median of its traces' contact_sigma_m, and the joints at contact = q_rad[contact_index] of the trace whose
    contact_s_m is nearest the call's (the median sample: the one the centre was read from). A call stopped by
    "travel" is a miss; any other stop is in `failed` with its reason; a planned probe with no record is "not run".
    Each contact and each miss also leaves its FreeSegment, as touch_scene_result does.

    `swipes`: one mapping per swipe that ran:
    {"name": <swipe name>, "points_xyz_m": [[x, y, z], …] probe centres while in contact,
     "joints": [[…], …] | None, "events": […]}; point k becomes the contact "<swipe name>/<k>", how "follow".

    `events`: the runner's events; an "abort" or a "safety_trip" marks the run aborted. A record naming a probe the
    plan does not have raises KeyError.

    Acceptance: tests/test_probe_contacts.py (the implementer never edits it)."""
    raise NotImplementedError("contacts: probe_contacts — TouchOffController.calls and swipe records -> ProbeContacts")


def rederive_contacts(contacts: ProbeContacts, tool_position: Callable[[Sequence[float]], Sequence[float]], *,
                      kinematics: str) -> ProbeContacts:
    """The same touches seen through another kinematic model: every contact that carries joints gets
    center_xyz_m = tool_position(joints); a contact without joints is left as it is. The result is a new
    ProbeContacts stamped with `kinematics`; the input is not changed.

    WHY: joint angles are the record, xyz is a view (a better arm model refits every surface with no new touch).

    Acceptance: tests/test_probe_contacts.py (the implementer never edits it)."""
    raise NotImplementedError("contacts: rederive_contacts — center_xyz_m = tool_position(joints) for every contact with joints")


__all__ = ["CONTACTS_SCHEMA", "FIT_KEYS", "NOT_RUN", "ProbeContacts", "probe_contacts", "rederive_contacts"]
