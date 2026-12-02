"""Probe surfaces, the contact record (skills/calibrate/probe_surfaces/contacts.py): the ACCEPTANCE tests of
ProbeContact / ProbeContacts, probe_contacts and rederive_contacts. Frozen before the code (2026-12-02): the
implementer turns them green and never edits this file or tests/probe_surfaces_cases.py.

The runner records are written by hand in the shape TouchOffController writes them (touch_off.py `_close_sample` /
`_finish_touch`: name, start_xyz_m, direction, contact_s_m, spread_m, samples, max_travel_m, out.stopped_by,
out.traces[].q_rad / contact_index / contact_s_m / contact_sigma_m / joint_names), against a plan written by hand
(probe_surfaces_cases.hand_built_plan: no planner is involved). Every expected answer is closed form: a contact's
centre is start + direction x contact_s_m, its joints are one named row of a trace, a re-derived centre is a fake
`tool_position` whose formula is in the test.

Device-free and fast (milliseconds):

    env -u VIRTUAL_ENV PYTHONPATH=/home/bam/robot_skills_probe_wt/src:/home/bam/robot_skills_probe_wt/tests /home/bam/bam_ws/src/core/sim2real/.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_probe_contacts.py

How these tests read the contract where it leaves room (each is also said in the test it applies to):

- With repeated samples the joints come from the trace whose contact_s_m is nearest the call's (the median sample,
  the one the centre was read from), and sigma_m is the median of the traces' sigmas (as touch_scene_result).
- Joint angles are paired with joint NAMES, never by position: a trace carries its own joint_names, and they need not
  be in the plan's order.
- A planned swipe with no record is "not run", like a planned tap with no call.
"""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest

from probe_surfaces_cases import HAND_JOINTS, PROBE_RADIUS_M, hand_built_plan
from robot_skills.skills.calibrate.probe_surfaces import (ProbeContact, ProbeContacts, probe_contacts,
                                                          rederive_contacts)
from robot_skills.skills.calibrate.touch_scene import FreeSegment, TouchedPoint, TouchSceneResult

FIT_KEYS = {"touch", "surface", "element", "face", "how", "center_xyz_m", "approach", "probe_radius_m", "sigma_m"}


# ── hand-written records ───────────────────────────────────────────────────────────────────────────────────────────


def _trace(contact_s_m, q_at_contact, *, sigma=2e-5, joint_names=HAND_JOINTS, contact_index=3, ticks=6, arrays=False):
    """One sample's trace as TouchOffController closes it. Row `contact_index` of q_rad is `q_at_contact`; every
    other row differs, so reading the wrong tick gives the wrong joints."""
    q_rad = [[q + 0.01 * (tick - contact_index) * (joint + 1) for joint, q in enumerate(q_at_contact)] for tick in range(ticks)]
    s_m = [contact_s_m + 0.0005 * (tick - contact_index) for tick in range(ticks)]
    return {"stopped_by": "force", "q_rad": np.asarray(q_rad) if arrays else q_rad, "s_m": np.asarray(s_m) if arrays else s_m,
            "contact_index": contact_index, "contact_s_m": contact_s_m, "contact_sigma_m": sigma,
            "contact_stiffness_n_m": 9.0e4, "trip_index": ticks - 2, "stop_index": ticks - 1,
            "joint_names": list(joint_names), "watch": [joint_names[0]], "speed_m_s": 0.005}


def _no_contact_trace(stopped_by, joint_names=HAND_JOINTS):
    return {"stopped_by": stopped_by, "q_rad": [[0.0] * len(joint_names)] * 4, "s_m": [0.0, 0.01, 0.02, 0.03],
            "contact_index": None, "contact_s_m": None, "contact_sigma_m": None, "contact_stiffness_n_m": None,
            "trip_index": None, "stop_index": None, "joint_names": list(joint_names), "watch": [joint_names[0]],
            "speed_m_s": 0.005}


def _call(plan, tap, contact_s_m, traces, *, stopped_by="force", spread_m=0.0, index=0):
    """One entry of TouchOffController.calls for `tap`."""
    samples = len([trace for trace in traces if trace.get("contact_s_m") is not None]) if contact_s_m is not None else 0
    return {"i": index, "name": tap.name, "surface": tap.element, "start_xyz_m": list(tap.start_xyz_m),
            "direction": list(tap.approach), "speed_m_s": 0.005, "stop_residual_nm": {"j1": 0.5},
            "stop_force_n": float("nan"), "max_travel_m": plan.max_travel_m, "retract_m": 0.008, "samples": samples,
            "contact_s_m": contact_s_m, "spread_m": spread_m if contact_s_m is not None else None, "retries": 0,
            "contact_stiffness_n_m": None, "out": {"stopped_by": stopped_by, "traces": list(traces)}}


def _center(tap, travel_m):
    """The oracle: the probe centre at contact is the start plus the measured travel along the direction."""
    return np.asarray(tap.start_xyz_m) + np.asarray(tap.approach) * travel_m


def _assert_center(contact, expected):
    assert np.allclose(contact.center_xyz_m, expected, atol=1e-9), (contact.center_xyz_m, tuple(expected))


def _named(contacts):
    return {contact.name: contact for contact in contacts.contacts}


def _joints(contacts, contact):
    """A contact's joints by NAME (the record's joint_names order is the record's own business)."""
    return dict(zip(contacts.joint_names, contact.joints, strict=True))


# ── the types (complete in the contract phase: these pass before probe_contacts exists) ────────────────────────────


def _contact(**changes):
    fields = dict(name="belt/p0:+z/0", surface="belt:p0:+z", element="belt", face="p0:+z", how="tap",
                  center_xyz_m=(0.45, -0.20, -0.0898), approach=(0.0, 0.0, -1.0), probe_radius_m=PROBE_RADIUS_M)
    return ProbeContact(**{**fields, **changes})


def _hand_contacts():
    """Five contacts written by hand, interleaved across three faces: taps on the belt top (with joints) and on the
    rail's -x face (no joints), two follow contacts on the rail top; one miss; an approach and a miss segment."""
    belt_0 = _contact(joints=(0.10, -1.20, 1.50), travel_m=0.0248, sigma_m=2e-5, spread_m=0.0, samples=1)
    rail_x = _contact(name="rail/p0:-x/0", surface="rail:p0:-x", element="rail", face="p0:-x",
                      center_xyz_m=(0.7935, 0.10, 0.0287), approach=(0.6, 0.0, -0.8), travel_m=0.0241, samples=1)
    belt_1 = _contact(name="belt/p0:+z/1", center_xyz_m=(0.65, -0.20, -0.0903), joints=(0.30, -1.10, 1.40),
                      travel_m=0.0253, sigma_m=4e-5, spread_m=0.0001, samples=3)
    follow = [_contact(name=f"rail/p0:+z/s0/{k}", surface="rail:p0:+z", element="rail", face="p0:+z", how="follow",
                       center_xyz_m=(0.82, -0.30 + 0.01 * k, 0.1100 + 0.0002 * k), joints=(0.4 + 0.01 * k, -0.9, 1.1))
              for k in range(2)]
    free = (FreeSegment("belt/p0:+z/0", (0.45, -0.20, -0.035), (0.45, -0.20, -0.0898), PROBE_RADIUS_M, "approach"),
            FreeSegment("belt/p0:+z/2", (0.55, 0.20, -0.035), (0.55, 0.20, -0.120), PROBE_RADIUS_M, "miss"))
    return ProbeContacts(contacts=(belt_0, rail_x, belt_1, *follow), missed=("belt/p0:+z/2",), failed={}, free=free,
                         joint_names=HAND_JOINTS, kinematics="ur5e-nominal", frame_id="world", executor="geometric")


def test_a_contact_says_how_it_was_made_and_which_way_it_pressed():
    """A ProbeContact is a "tap" or a "follow" contact with a unit approach and a positive radius; anything else is refused."""
    contact = _contact(center_xyz_m=[0.45, -0.20, -0.0898], joints=[0.1, -1.2, 1.5], travel_m=0.0248, sigma_m=2e-5,
                       spread_m=0.0, samples=3)
    assert contact.center_xyz_m == (0.45, -0.20, -0.0898) and contact.joints == (0.1, -1.2, 1.5)
    assert contact.surface_xyz_m == pytest.approx((0.45, -0.20, -0.0998)), "the centre plus one radius along the approach"
    assert ProbeContact.from_dict(json.loads(json.dumps(contact.to_dict()))) == contact
    assert _contact().joints is None and _contact().samples == 0 and _contact(how="follow").how == "follow"
    for bad in (dict(how="swipe"), dict(how=""), dict(approach=(0.0, 0.0, -3.0)), dict(approach=(0.0, 0.0, 0.0)),
                dict(probe_radius_m=0.0), dict(surface="belt:+z"), dict(element="rail"), dict(samples=-1),
                dict(sigma_m=-1e-5), dict(center_xyz_m=(0.4, 0.2)), dict(joints=[]), dict(name="")):
        with pytest.raises(ValueError):
            _contact(**bad)


def test_contacts_group_by_surface_in_first_seen_order():
    """`surfaces` lists the probed faces in the order they were first touched; for_surface gives one face's contacts in order."""
    contacts = _hand_contacts()
    assert contacts.surfaces == ("belt:p0:+z", "rail:p0:-x", "rail:p0:+z")
    assert [c.name for c in contacts.for_surface("belt:p0:+z")] == ["belt/p0:+z/0", "belt/p0:+z/1"]
    assert [c.name for c in contacts.for_surface("rail:p0:+z")] == ["rail/p0:+z/s0/0", "rail/p0:+z/s0/1"]
    assert contacts.for_surface("post:p0:+z") == ()
    assert ProbeContacts(contacts=()).surfaces == () and ProbeContacts(contacts=()).for_fit() == []


def test_for_fit_records_carry_exactly_the_contract_keys():
    """for_fit() is one plain dict per contact with exactly the contract's nine keys: touch_scene_result's keys
    (what the existing scene fit reads) plus surface, how and approach."""
    contacts = _hand_contacts()
    records = contacts.for_fit()
    assert len(records) == len(contacts.contacts) and all(set(record) == FIT_KEYS for record in records)
    assert json.loads(json.dumps(records)) == records, "plain lists, strings and numbers"
    for record, contact in zip(records, contacts.contacts, strict=True):
        assert record["touch"] == contact.name and record["how"] == contact.how
        assert (record["surface"], record["element"], record["face"]) == (contact.surface, contact.element, contact.face)
        assert record["center_xyz_m"] == list(contact.center_xyz_m) and record["approach"] == list(contact.approach)
        assert (record["probe_radius_m"], record["sigma_m"]) == (contact.probe_radius_m, contact.sigma_m)
    # what today's fit reads: the keys of touch_scene_result(...).for_fit(), built here from touch_scene's own record
    point = TouchedPoint("post_a/p0:+x/0", "post_a", "p0:+x", (0.1, 0.2, 0.3), (0.11, 0.2, 0.3), PROBE_RADIUS_M, 2e-5)
    (existing,) = TouchSceneResult((point,), (), ()).for_fit()
    assert set(existing) <= FIT_KEYS and FIT_KEYS - set(existing) == {"surface", "how", "approach"}
    assert {key: type(existing[key]) for key in existing} == {key: type(records[0][key]) for key in existing}


def test_hand_built_contacts_equal_their_json_round_trip():
    """A ProbeContacts is data: to_dict is JSON-native under schema bam-probe-contacts/1 and from_dict gives an equal record."""
    contacts = _hand_contacts()
    data = contacts.to_dict()
    assert data["schema"] == "bam-probe-contacts/1" and json.loads(json.dumps(data)) == data
    assert ProbeContacts.from_dict(json.loads(json.dumps(data))) == contacts
    aborted = dataclasses.replace(contacts, failed={"rail/p0:-x/1": "press_timeout"}, aborted=True, executor="real:ur5e")
    assert ProbeContacts.from_dict(json.loads(json.dumps(aborted.to_dict()))) == aborted
    with pytest.raises(ValueError, match="schema"):
        ProbeContacts.from_dict({**data, "schema": "bam-probe-surfaces-plan/1"})


def test_contacts_refuse_a_name_twice_and_joints_without_their_names():
    """A contact name appears once, and joint angles are only kept with joint_names of the same length."""
    contacts = _hand_contacts()
    for bad in (dict(contacts=(*contacts.contacts, contacts.contacts[0])),     # a name twice
                dict(joint_names=()), dict(joint_names=("j1", "j2")),          # three joint angles per contact
                dict(missed="belt/p0:+z/2"),                                   # a string is not a list of names
                dict(free=(("belt/p0:+z/0", (0, 0, 0), (0, 0, 1)),)),          # not a FreeSegment
                dict(contacts=({"name": "belt/p0:+z/0"},))):
        with pytest.raises(ValueError):
            dataclasses.replace(contacts, **bad)


# ── probe_contacts: runner records -> contacts ─────────────────────────────────────────────────────────────────────


def test_no_records_means_no_contacts_and_every_planned_probe_not_run():
    """With every input missing there is nothing to fit: no contact, and each planned tap and swipe is "not run"."""
    plan = hand_built_plan()
    contacts = probe_contacts(plan, [])
    assert contacts.contacts == () and contacts.missed == () and contacts.for_fit() == [] and contacts.surfaces == ()
    assert contacts.failed == {name: "not run" for name in plan.order}
    assert not contacts.aborted and contacts.frame_id == plan.frame_id


def test_a_tap_contact_is_the_start_plus_the_measured_travel_along_its_direction():
    """A call with a contact_s_m gives one tap contact: centre = start + direction x contact_s_m, on the planned face,
    with the call's travel, spread, samples and sigma, and the run's kinematics and executor stamped."""
    plan = hand_built_plan()
    belt, rail = plan.taps[0], plan.taps[3]            # rail: a tilted face, direction (0.6, 0, -0.8)
    calls = [_call(plan, belt, 0.0248, [_trace(0.0248, (0.10, -1.20, 1.50), sigma=2e-5)]),
             _call(plan, rail, 0.0312, [_trace(0.0312, (0.12, -0.90, 1.10), sigma=3e-5)], index=1)]
    contacts = probe_contacts(plan, calls, kinematics="ur5e-nominal", executor="ur5e-mujoco-twin")
    assert [contact.name for contact in contacts.contacts] == [belt.name, rail.name]
    assert (contacts.kinematics, contacts.executor, contacts.frame_id) == ("ur5e-nominal", "ur5e-mujoco-twin", "world")
    assert contacts.missed == () and not contacts.aborted
    for tap, travel, sigma in ((belt, 0.0248, 2e-5), (rail, 0.0312, 3e-5)):
        contact = _named(contacts)[tap.name]
        _assert_center(contact, _center(tap, travel))
        assert (contact.surface, contact.element, contact.face, contact.how) == (tap.surface, tap.element, tap.face, "tap")
        assert contact.approach == tap.approach and contact.probe_radius_m == plan.probe_radius_m
        assert contact.travel_m == pytest.approx(travel) and contact.sigma_m == pytest.approx(sigma)
        assert (contact.spread_m, contact.samples) == (0.0, 1)
    assert np.allclose(_named(contacts)[rail.name].center_xyz_m, (0.779 + 0.6 * 0.0312, 0.10, 0.048 - 0.8 * 0.0312))
    # the ruler can fail: 1 mm more travel is a centre 1 mm further on, and the two taps are not interchangeable
    shifted = probe_contacts(plan, [_call(plan, belt, 0.0258, [_trace(0.0258, (0.10, -1.20, 1.50))])])
    with pytest.raises(AssertionError):
        _assert_center(shifted.contacts[0], _center(belt, 0.0248))
    with pytest.raises(AssertionError):
        _assert_center(_named(contacts)[belt.name], _center(rail, 0.0312))


def test_the_joints_are_the_trace_row_at_its_contact_index_paired_by_name():
    """The joints at contact are q_rad[contact_index] of the tap's trace (numpy rows or JSON lists), paired with the
    trace's own joint_names — which need not be in the plan's order; a record with no q_rad has no joints."""
    plan = hand_built_plan()
    first, second, third = plan.taps[:3]
    calls = [_call(plan, first, 0.0248, [_trace(0.0248, (1.50, 0.10, -1.20), joint_names=("j3", "j1", "j2"), arrays=True)]),
             _call(plan, second, 0.0253, [_trace(0.0253, (1.40, 0.30, -1.10), joint_names=("j3", "j1", "j2"), contact_index=1)], index=1),
             _call(plan, third, 0.0260, [{"contact_sigma_m": 2e-5}], index=2)]        # an older record: no q_rad at all
    contacts = probe_contacts(plan, calls)
    assert sorted(contacts.joint_names) == sorted(HAND_JOINTS)
    assert _joints(contacts, _named(contacts)[first.name]) == pytest.approx({"j1": 0.10, "j2": -1.20, "j3": 1.50})
    assert _joints(contacts, _named(contacts)[second.name]) == pytest.approx({"j1": 0.30, "j2": -1.10, "j3": 1.40})
    assert _named(contacts)[third.name].joints is None
    _assert_center(_named(contacts)[third.name], _center(third, 0.0260))
    # a plan made without a robot has no joint names of its own: the trace's are the record's
    bare = hand_built_plan(joints=False)
    contacts = probe_contacts(bare, [_call(bare, bare.taps[0], 0.0248, [_trace(0.0248, (0.7, 0.8, 0.9), joint_names=("a", "b", "c"))])])
    assert _joints(contacts, contacts.contacts[0]) == pytest.approx({"a": 0.7, "b": 0.8, "c": 0.9})


def test_with_repeated_samples_the_joints_are_the_median_samples():
    """With three samples the centre is the call's (median) contact_s_m, the joints are those of the sample it was read
    from — wherever that trace sits in the list — and sigma_m is the median of the samples' sigmas."""
    plan = hand_built_plan()
    first, second = plan.taps[:2]
    calls = [_call(plan, first, 0.02480, spread_m=0.0008, traces=[                    # the median sample is LAST
                 _trace(0.02450, (9.0, 9.0, 9.0), sigma=2e-5), _trace(0.02530, (8.0, 8.0, 8.0), sigma=9e-5),
                 _trace(0.02480, (0.10, -1.20, 1.50), sigma=4e-5, contact_index=2)]),
             _call(plan, second, 0.03110, spread_m=0.0005, index=1, traces=[          # the median sample is FIRST
                 _trace(0.03110, (0.30, -1.10, 1.40), sigma=7e-5), _trace(0.03090, (9.0, 9.0, 9.0), sigma=1e-5),
                 _trace(0.03140, (8.0, 8.0, 8.0), sigma=3e-5)])]
    contacts = probe_contacts(plan, calls)
    one, two = _named(contacts)[first.name], _named(contacts)[second.name]
    _assert_center(one, _center(first, 0.02480))
    _assert_center(two, _center(second, 0.03110))
    assert _joints(contacts, one) == pytest.approx({"j1": 0.10, "j2": -1.20, "j3": 1.50})
    assert _joints(contacts, two) == pytest.approx({"j1": 0.30, "j2": -1.10, "j3": 1.40})
    assert (one.samples, one.spread_m, two.samples, two.spread_m) == (3, 0.0008, 3, 0.0005)
    assert one.sigma_m == pytest.approx(4e-5) and two.sigma_m == pytest.approx(3e-5)


def test_a_tap_that_travels_out_is_a_miss_and_any_other_stop_is_a_failure():
    """stopped_by "travel" is a miss; another stop is in `failed` with its reason; a planned probe with no record is
    "not run"; contacts and misses leave the space they swept; an abort event marks the run aborted."""
    plan = hand_built_plan()
    hit, miss, stuck, never = plan.taps
    swipe = plan.swipes[0]
    calls = [_call(plan, hit, 0.0248, [_trace(0.0248, (0.10, -1.20, 1.50))]),
             _call(plan, miss, None, [_no_contact_trace("travel")], stopped_by="travel", index=1),
             _call(plan, stuck, None, [_no_contact_trace("press_timeout")], stopped_by="press_timeout", index=2)]
    contacts = probe_contacts(plan, calls, events=[{"kind": "trip"}, {"kind": "abort", "reason": "press_timeout"}])
    assert [contact.name for contact in contacts.contacts] == [hit.name]
    assert contacts.missed == (miss.name,)
    assert contacts.failed == {stuck.name: "press_timeout", never.name: "not run", swipe.name: "not run"}
    assert contacts.aborted
    assert not probe_contacts(plan, calls).aborted and not probe_contacts(plan, calls, events=[{"kind": "trip"}]).aborted
    assert probe_contacts(plan, calls, events=[{"kind": "safety_trip"}]).aborted
    # free space, as touch_scene_result: from the lifted top to the contact, or to the end of a miss's travel
    free = {segment.touch: segment for segment in contacts.free}
    assert set(free) == {hit.name, miss.name}
    for tap, kind, end in ((hit, "approach", _center(hit, 0.0248)), (miss, "miss", _center(miss, plan.max_travel_m))):
        segment = free[tap.name]
        assert segment.kind == kind and segment.radius_m == plan.probe_radius_m
        assert np.allclose(segment.a, _center(tap, -plan.travel_m), atol=1e-9), "from the lifted top"
        assert np.allclose(segment.b, end, atol=1e-9)
    # nothing planned goes missing: every probe is a contact, a miss or a failure
    assert {c.name for c in contacts.contacts} | set(contacts.missed) | set(contacts.failed) == set(plan.order)


def test_swipe_records_become_follow_contacts_named_by_index():
    """A swipe record's points become contacts "<swipe>/<k>", how "follow", on the swipe's face, pressing against its
    normal, each with its row of joints (in the plan's joint order) when the record has them."""
    plan = hand_built_plan()
    swipe = plan.swipes[0]
    points = [[0.82, -0.30 + 0.01 * k, 0.1100 + 0.0002 * k] for k in range(5)]
    rows = [[0.40 + 0.01 * k, -0.90, 1.10 - 0.02 * k] for k in range(5)]
    contacts = probe_contacts(plan, [], swipes=[{"name": swipe.name, "points_xyz_m": points, "joints": rows, "events": []}],
                              executor="geometric")
    assert [contact.name for contact in contacts.contacts] == [f"{swipe.name}/{k}" for k in range(5)]
    assert [contact.name for contact in contacts.for_surface("rail:p0:+z")] == [f"{swipe.name}/{k}" for k in range(5)]
    for k, contact in enumerate(contacts.contacts):
        assert (contact.how, contact.surface, contact.element, contact.face) == ("follow", swipe.surface, "rail", "p0:+z")
        assert np.allclose(contact.center_xyz_m, points[k], atol=1e-12) and contact.approach == (0.0, 0.0, -1.0)
        assert contact.probe_radius_m == plan.probe_radius_m
        assert _joints(contacts, contact) == pytest.approx(dict(zip(HAND_JOINTS, rows[k])))
    assert contacts.failed == {tap.name: "not run" for tap in plan.taps}, "the swipe ran; the taps did not"
    assert contacts.executor == "geometric"
    without = probe_contacts(plan, [], swipes=[{"name": swipe.name, "points_xyz_m": points, "joints": None, "events": []}])
    assert len(without.contacts) == 5 and all(contact.joints is None for contact in without.contacts)


def test_a_record_of_a_probe_the_plan_does_not_have_raises_keyerror():
    """A call or a swipe record naming something that was never planned is refused, not filed under a guess."""
    plan = hand_built_plan()
    ghost = dataclasses.replace(plan.taps[0], name="belt/p0:+z/99")
    with pytest.raises(KeyError):
        probe_contacts(plan, [_call(plan, ghost, 0.0248, [_trace(0.0248, (0.1, 0.2, 0.3))])])
    with pytest.raises(KeyError):
        probe_contacts(plan, [], swipes=[{"name": "rail/p0:+z/s7", "points_xyz_m": [[0.8, 0.0, 0.11]], "joints": None, "events": []}])


def test_built_contacts_feed_the_fit_and_equal_their_json_round_trip():
    """What probe_contacts builds from taps and a swipe gives fit records with exactly the contract's keys, and survives json.dumps / from_dict unchanged."""
    plan = hand_built_plan()
    swipe = plan.swipes[0]
    calls = [_call(plan, tap, 0.0240 + 0.0004 * index, [_trace(0.0240 + 0.0004 * index, (0.1 * index, -1.0, 1.2), arrays=True)],
                   index=index) for index, tap in enumerate(plan.taps[:3])]
    calls.append(_call(plan, plan.taps[3], None, [_no_contact_trace("travel")], stopped_by="travel", index=3))
    record = {"name": swipe.name, "points_xyz_m": [[0.82, -0.30 + 0.01 * k, 0.11] for k in range(4)],
              "joints": [[0.4 + 0.01 * k, -0.9, 1.1] for k in range(4)], "events": []}
    contacts = probe_contacts(plan, calls, swipes=[record], kinematics="ur5e-nominal", executor="ur5e-mujoco-twin")
    records = contacts.for_fit()
    assert len(records) == 3 + 4 and all(set(entry) == FIT_KEYS for entry in records)
    assert {entry["how"] for entry in records} == {"tap", "follow"}
    for entry in records:
        contact = _named(contacts)[entry["touch"]]
        assert entry["center_xyz_m"] == list(contact.center_xyz_m) and entry["probe_radius_m"] == PROBE_RADIUS_M
    for tap, entry in zip(plan.taps[:3], (e for e in records if e["how"] == "tap"), strict=True):
        assert (entry["touch"], entry["element"], entry["face"], entry["surface"]) == (tap.name, tap.element, tap.face, tap.surface)
    data = contacts.to_dict()
    assert json.loads(json.dumps(data)) == data
    assert ProbeContacts.from_dict(json.loads(json.dumps(data))) == contacts


# ── rederive_contacts: the same touches through another kinematic model ────────────────────────────────────────────


def _other_arm(joints):
    """A stand-in kinematic model with a formula the test can check: tool point = (j1 + 0.1, j2 - 0.2, 2 x j3)."""
    return [joints[0] + 0.1, joints[1] - 0.2, 2.0 * joints[2]]


def test_rederive_replaces_xyz_from_the_joints_and_leaves_the_rest():
    """rederive_contacts gives every contact that carries joints the centre tool_position(joints), leaves a contact
    without joints exactly as it was, stamps the new kinematics, and returns a new record without touching the old one."""
    contacts = _hand_contacts()
    before = contacts.to_dict()
    again = rederive_contacts(contacts, _other_arm, kinematics="ur5e-calibrated-2026-12-02")
    assert again is not contacts and contacts.to_dict() == before, "the input is not changed"
    assert again.kinematics == "ur5e-calibrated-2026-12-02" and contacts.kinematics == "ur5e-nominal"
    assert [contact.name for contact in again.contacts] == [contact.name for contact in contacts.contacts]
    moved = 0
    for old, new in zip(contacts.contacts, again.contacts, strict=True):
        if old.joints is None:
            assert new == old, "no joints: nothing to re-derive from"
            continue
        moved += 1
        expected = (old.joints[0] + 0.1, old.joints[1] - 0.2, 2.0 * old.joints[2])
        assert new.center_xyz_m == pytest.approx(expected, abs=1e-12)
        assert dataclasses.replace(new, center_xyz_m=old.center_xyz_m) == old, "only the centre changes"
    assert moved == 4 and sum(contact.joints is None for contact in contacts.contacts) == 1
    for label in ("missed", "failed", "free", "joint_names", "frame_id", "executor", "aborted"):
        assert getattr(again, label) == getattr(contacts, label), label
    assert ProbeContacts.from_dict(json.loads(json.dumps(again.to_dict()))) == again


def test_rederive_through_a_model_that_agrees_changes_only_the_stamp():
    """Re-deriving through a model that returns each contact's own centre gives the same contacts under the new name;
    and with no contacts there is nothing to re-derive (the gate's first test)."""
    contacts = _hand_contacts()
    centre_of = {contact.joints: contact.center_xyz_m for contact in contacts.contacts if contact.joints is not None}
    same = rederive_contacts(contacts, lambda joints: centre_of[tuple(joints)], kinematics="same-model")
    assert same.contacts == contacts.contacts and same.kinematics == "same-model"
    empty = rederive_contacts(ProbeContacts(contacts=()), _other_arm, kinematics="any")
    assert empty.contacts == () and empty.kinematics == "any" and empty.for_fit() == []
