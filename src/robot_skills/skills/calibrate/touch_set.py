"""A touch set: what a touch-off run measured, one row per touch, with the joints MEASURED at every contact.

    doc = touch_set_document(spec, calls, joint_names=JOINTS, refused=plan.refused, runs=run_ids)
    doc["touches"][k]["q_contact_rad"]     # every contact's joints (never None for a contact)
    doc["touches"][k]["tip_nominal_m"]     # the touched vertex at contact: the trace's nominal FK, interpolated

WHY a row per touch with its joints (Zach 2026-12-02: the belt "in joint space as well"; the subtree brief: "Record the joints
measured at EVERY contact"): the record's joint keep-out (sim2real fit/belt_keepout) is fitted from these, and the real
runner's W1-onset points left them empty. Every field is read off the controller's own calls (touch_off.TouchOffController):
`contact_s_m` is on the MEASURED travel axis, so the contact instant, the joints, the vertex and the command there are all
interpolated on that axis of the sample the contact was read on (the last one that read it).

Pure: calls in, a JSON-ready dict out.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .touch_off import TouchOffSpec, contact_joints

SCHEMA = "bam-conveyor-touch-set/1"


def _at(trace: Mapping[str, Any], contact_s: float, key: str):
    import numpy as np

    s = np.maximum.accumulate(np.asarray(trace["s_m"], float))
    values = np.asarray(trace[key], float)
    if values.ndim == 1:
        return float(np.interp(contact_s, s, values))
    return [float(np.interp(contact_s, s, values[:, c])) for c in range(values.shape[1])]


def touch_row(touch, call: Mapping[str, Any] | None, joint_names: Sequence[str], run: str = "") -> dict[str, Any]:
    """One touch's row: its plan, how it stopped, and at a contact its joints, vertex, command and instant."""
    row = {"name": touch.name, "surface": touch.surface, "start_xyz_m": [float(v) for v in touch.start_xyz_m],
           "approach_dir": [float(v) for v in touch.approach_dir], "run": run, "contact_s_m": None, "q_contact_rad": None}
    if call is None:
        row["stopped_by"] = "not run"
        return row
    traces = call["out"]["traces"]
    row.update(stopped_by=call["out"]["stopped_by"], samples=call.get("samples"), spread_m=call.get("spread_m"),
               contact_stiffness_n_m=call.get("contact_stiffness_n_m"))
    contact = call.get("contact_s_m")
    read = [k for k, tr in enumerate(traces) if tr.get("contact_s_m") is not None]
    if contact is None or not read:
        return row
    k = read[-1]
    trace = traces[k]
    q = call.get("contact_q_rad") or contact_joints(trace, contact, joint_names)
    sig = [tr.get("contact_sigma_m") for tr in traces if tr.get("contact_sigma_m") is not None]
    row.update(contact_s_m=float(contact), q_contact_rad={j: float(q[j]) for j in joint_names}, trace=f"s{k}",
               samples_in_trace=len(trace["t_s"]), read="press-ramp intercept (touch_off.contact_travel)",
               tip_nominal_m=_at(trace, contact, "xyz_m"), t_contact_s=_at(trace, contact, "t_s"),
               s_cmd_at_contact_m=_at(trace, contact, "s_cmd_m"),
               q_start_rad=dict(zip(joint_names, (float(v) for v in trace["q_rad"][0]))),
               s_start_m=float(trace["s_m"][0]), t_start_s=float(trace["t_s"][0]),
               contact_sigma_m=float(max(sig)) if sig else None)
    return row


def touch_set_document(spec: TouchOffSpec, calls: Sequence[Mapping[str, Any] | None], *, joint_names: Sequence[str],
                       refused: Sequence[Sequence[Any]] = (), runs: Sequence[str] | None = None,
                       stamp_utc: str = "", where: str = "") -> dict[str, Any]:
    """The set: one row per planned touch (calls[i] is touch i's controller call, None if it never ran)."""
    if len(calls) != len(spec.touches):
        raise ValueError(f"{len(calls)} calls for {len(spec.touches)} touches")
    rows = [touch_row(t, c, joint_names, (runs[i] if runs else "")) for i, (t, c) in enumerate(zip(spec.touches, calls))]
    by: dict[str, int] = {}
    for r in rows:
        if r["q_contact_rad"]:
            by[r["surface"]] = by.get(r["surface"], 0) + 1
    return {"schema": SCHEMA, "stamp_utc": stamp_utc, "where": where, "joint_names": list(joint_names),
            "spec": spec.to_dict(), "touches": rows, "by_surface": by,
            "refused": [{"name": r[0], "surface": r[1], "start_xyz_m": list(r[2]), "why": r[3]} for r in refused]}


__all__ = ["SCHEMA", "touch_row", "touch_set_document"]
