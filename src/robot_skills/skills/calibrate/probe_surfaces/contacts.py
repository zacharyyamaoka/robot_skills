"""ProbeContacts, probe_contacts and rederive_contacts: what a probing run measured, as one record.

    controller = run_touch_off(hw, copy, plan.tap_spec(**guard))             # stage 2: the caller's
    contacts = probe_contacts(plan, controller.calls, kinematics="ur5e-nominal", executor="ur5e-mujoco-twin")
    contacts.for_fit()                # plain records the fit stage reads (it never imports robot_skills)
    rederive_contacts(contacts, better_arm.tool_position, kinematics="ur5e-calibrated")   # same touches, new model

An executor is any `Callable[[ProbeSurfacesPlan], ProbeContacts]`: the geometric sim builds a ProbeContacts
directly; a runner that drives touch_off / follow_surface turns its records into one with `probe_contacts`.
"""

from __future__ import annotations

import dataclasses
import statistics
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ..touch_scene import FreeSegment
from ._values import names, number, text, unit, xyz
from .plan import ProbeSurfacesPlan
from .probe_contact import ProbeContact

CONTACTS_SCHEMA = "bam-probe-contacts/1"
NOT_RUN = "not run"      # `failed[name]` of a planned probe the runner never reached
NO_CONTACT = "no contact"    # `failed[name]` of a swipe that ran and recorded no point
ABORTS = ("abort", "safety_trip")     # the event kinds that end a run early (touch_off's)

# One contact's joint angles as its record gave them: (the joint names the row came with, the angles). The names are
# None when the row came without any: it is then already in the record's order.
_Row = tuple[Sequence[str] | None, list[float]]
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
     "joints": [[…], …] | None, "events": […]}; point k becomes the contact "<swipe name>/<k>", how "follow". A swipe
    that ran and recorded no point is in `failed` as "no contact". Its own "events" are the runner's to read.

    `events`: the runner's events; an "abort" or a "safety_trip" marks the run aborted. A record naming a probe the
    plan does not have raises KeyError; two records for one probe raise ValueError.

    Joints are paired with joint NAMES, never by position: a trace's row goes with that trace's `joint_names`. The
    record's `joint_names` are the plan's when it has them (the order the planner's copy of the arm uses, so its
    `tool_position` reads a contact's joints as they are; a joint the plan does not name is left out), else those of
    the first row that names its own. A swipe's rows are in the record's order unless the swipe names its own under
    "joint_names". The contact's `approach` and centre are the RUN's (the call's direction and start), on the
    PLANNED face.

    Acceptance: tests/test_probe_contacts.py (the implementer never edits it)."""
    radius = plan.probe_radius_m
    found: list[tuple[dict[str, Any], _Row | None]] = []     # each contact's fields, and its joints as recorded
    free: list[FreeSegment] = []
    missed: list[str] = []
    failed: dict[str, str] = {}
    seen: set[str] = set()

    for call in calls:
        tap = _planned(plan.tap, call["name"], "tap", seen)
        start, direction = xyz(call["start_xyz_m"], "call start_xyz_m"), unit(call["direction"], "call direction")
        lifted_top = _along(start, direction, -plan.travel_m)
        travel, stopped_by = call.get("contact_s_m"), call["out"]["stopped_by"]
        if travel is not None:
            center = _along(start, direction, float(travel))
            sigmas = [trace["contact_sigma_m"] for trace in call["out"]["traces"]
                      if trace.get("contact_sigma_m") is not None]
            found.append((dict(name=tap.name, surface=tap.surface, element=tap.element, face=tap.face, how="tap",
                               center_xyz_m=center, approach=direction, probe_radius_m=radius, travel_m=float(travel),
                               sigma_m=float(statistics.median(sigmas)) if sigmas else None,
                               spread_m=call.get("spread_m"), samples=int(call.get("samples", 0))),
                          _row_at_contact(call)))
            free.append(FreeSegment(tap.name, lifted_top, center, radius, "approach"))
        elif stopped_by == "travel":
            missed.append(tap.name)
            free.append(FreeSegment(tap.name, lifted_top, _along(start, direction, float(call["max_travel_m"])),
                                    radius, "miss"))
        else:
            failed[tap.name] = str(stopped_by)

    for record in swipes:
        swipe = _planned(plan.swipe, record["name"], "swipe", seen)
        centers, rows = list(record["points_xyz_m"]), record.get("joints")
        if rows is not None and len(rows) != len(centers):
            raise ValueError(f"probe_contacts: swipe {swipe.name!r} has {len(centers)} points and {len(rows)} rows "
                             "of joints")
        if not centers:
            failed[swipe.name] = NO_CONTACT
        for index, center in enumerate(centers):
            row = None if rows is None else (record.get("joint_names"), [float(angle) for angle in rows[index]])
            found.append((dict(name=f"{swipe.name}/{index}", surface=swipe.surface, element=swipe.element,
                               face=swipe.face, how="follow", center_xyz_m=center, approach=swipe.approach,
                               probe_radius_m=radius), row))

    failed.update({name: NOT_RUN for name in plan.order if name not in seen})
    joint_names = _record_joint_names(plan, [row for _, row in found])
    return ProbeContacts(
        contacts=tuple(ProbeContact(**fields, joints=_in_record_order(row, joint_names, fields["name"]))
                       for fields, row in found),
        missed=tuple(missed), failed=failed, free=tuple(free), joint_names=joint_names, kinematics=kinematics,
        frame_id=plan.frame_id, executor=executor,
        aborted=any(event.get("kind") in ABORTS for event in events))


def rederive_contacts(contacts: ProbeContacts, tool_position: Callable[[Sequence[float]], Sequence[float]], *,
                      kinematics: str) -> ProbeContacts:
    """The same touches seen through another kinematic model: every contact that carries joints gets
    center_xyz_m = tool_position(joints); a contact without joints is left as it is. The result is a new
    ProbeContacts stamped with `kinematics`; the input is not changed.

    `tool_position` takes the joint angles in `contacts.joint_names` order and returns the probe-sphere centre in
    the scene frame. `free` is left as it was recorded: a free segment carries no joints to re-derive it from.

    WHY: joint angles are the record, xyz is a view (a better arm model refits every surface with no new touch).

    Acceptance: tests/test_probe_contacts.py (the implementer never edits it)."""
    seen_again = tuple(contact if contact.joints is None
                       else dataclasses.replace(contact, center_xyz_m=xyz(tool_position(contact.joints),
                                                                         f"tool_position for {contact.name!r}"))
                       for contact in contacts.contacts)
    return dataclasses.replace(contacts, contacts=seen_again, kinematics=kinematics)


def _planned(lookup: Callable[[str], Any], name: str, kind: str, seen: set[str]) -> Any:
    """The planned tap or swipe a record is for, noted in `seen`. KeyError when the plan has none of that name (a
    record is never filed under a guess); ValueError when the probe already has a record."""
    try:
        probe = lookup(name)
    except KeyError:
        raise KeyError(f"probe_contacts: the plan has no {kind} {name!r}") from None
    if name in seen:
        raise ValueError(f"probe_contacts: two records for {name!r}")
    seen.add(name)
    return probe


def _along(start_xyz_m: Sequence[float], direction: Sequence[float], distance_m: float) -> tuple[float, float, float]:
    """The point `distance_m` from the start along the direction."""
    moved = tuple(point + step * distance_m for point, step in zip(start_xyz_m, direction, strict=True))
    return moved  # type: ignore[return-value]


def _row_at_contact(call: Mapping[str, Any]) -> _Row | None:
    """The joint angles of the sample the call's contact was read from: row `contact_index` of q_rad in the trace
    whose contact_s_m is nearest the call's, with that trace's joint names. None when no trace carries them (an
    older record)."""
    readable = [trace for trace in call["out"]["traces"]
                if all(trace.get(key) is not None for key in ("q_rad", "contact_index", "contact_s_m"))]
    if not readable:
        return None
    sample = min(readable, key=lambda trace: abs(float(trace["contact_s_m"]) - float(call["contact_s_m"])))
    return sample.get("joint_names"), [float(angle) for angle in sample["q_rad"][int(sample["contact_index"])]]


def _record_joint_names(plan: ProbeSurfacesPlan, rows: Sequence[_Row | None]) -> tuple[str, ...]:
    """The order the record stores joints in: the plan's, else the names of the first row that names its own."""
    if plan.joint_names:
        return plan.joint_names
    return next((tuple(row[0]) for row in rows if row is not None and row[0]), ())


def _in_record_order(row: _Row | None, joint_names: Sequence[str], contact: str) -> tuple[float, ...] | None:
    """One contact's joint angles in the record's order: paired by name when the row came with names."""
    if row is None:
        return None
    names_given, angles = row
    row_names = tuple(names_given) if names_given else tuple(joint_names)
    if not row_names or len(row_names) != len(angles):
        raise ValueError(f"probe_contacts: contact {contact!r} has {len(angles)} joint angles for the joints "
                         f"{list(row_names)}")
    by_name = dict(zip(row_names, angles, strict=True))
    missing = [name for name in joint_names if name not in by_name]
    if missing:
        raise ValueError(f"probe_contacts: contact {contact!r} has no angle for {missing} "
                         f"(its joints: {list(by_name)})")
    return tuple(by_name[name] for name in joint_names)


__all__ = ["CONTACTS_SCHEMA", "FIT_KEYS", "NOT_RUN", "ProbeContacts", "probe_contacts", "rederive_contacts"]
