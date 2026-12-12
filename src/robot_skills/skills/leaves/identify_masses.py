"""Collect one mass-identification round and publish the masses it resolved.

Supply `mass_follow_up_poses` to improve coverage in a second round. If
omitted, the follow-up repeats the initial poses to recover missing samples.

`kt`: CalibrateKt's current result (the wizard's `kt_result`, what PromoteCalibration made current: {"path", "status": "PROPOSED", ...}).
Its file's per-drive `kt_scale` (true torque / the board's) multiplies the board's torque before the fit, so the masses are physical
(ladder step 4 of "Identifying the Arm's Dynamics", 2026-12-02: masses on the Kt the wizard just found). Only the drives CalibrateKt
identified carry a scale; every other reads 1. WHY only a PROPOSED result: its scales are not installed on the boards yet, so the board's
torque still needs them; an installed one is already in the board's torque and is not applied twice. Empty (no Kt run, or it was
skipped): the board's torque as it reads.
"""

ID = "IdentifyMassesRound"
KIND = "action"
PORTS = {
    "follow_up": {"type": "bool", "default": "false", "description": "Only run if the first round left missing masses."},
    "kt": {"type": "", "description": "CalibrateKt's current result (kt_result): its PROPOSED kt_scale per drive turns the board's "
                                      "torque into N.m; empty: the board's torque as it reads"},
}
MOCK_DURATION_S = 0.0
_NEEDS_FOLLOW_UP = "mass_fit_needs_follow_up"
INPUTS = ("poses", "mass_follow_up_poses", "mass_parameters", _NEEDS_FOLLOW_UP)
OUTPUTS = ("mass_parameters", _NEEDS_FOLLOW_UP)
# the evidence a first-moment fit's prediction reads (mass_id.predict_gravity) and its labels: kept at the top of a merged result
_CARRIED = ("first_moments_kg_m", "com_m", "mass_source", "first_moment_source")


def _kt_scales(result):
    """({joint: kt_scale}, what was used) from CalibrateKt's current result; ({}, why) when there is none to apply."""
    import json
    import math
    from collections.abc import Mapping
    from pathlib import Path

    if not isinstance(result, Mapping) or not result:
        return {}, {"applied": False, "why": "no Kt result: the board's torque as it reads"}
    if str(result.get("status") or "") != "PROPOSED":
        return {}, {"applied": False, "why": f"Kt result status {result.get('status')!r}: not a proposal the boards still lack"}
    try:
        proposal = json.loads(Path(str(result["path"])).read_text())
    except (KeyError, OSError, ValueError) as error:
        return {}, {"applied": False, "why": f"the Kt result's file could not be read ({error})"}
    scales = {}
    for joint, drive in (proposal.get("drives") or {}).items():
        value = drive.get("kt_scale") if isinstance(drive, Mapping) else None
        if isinstance(value, (int, float)) and math.isfinite(value) and value > 0:
            scales[str(joint)] = float(value)
    return scales, {"applied": bool(scales), "path": str(result["path"]), "kt_scale": scales,
                    "not_identified": sorted(proposal.get("not_identified") or {})}


def tick(blackboard, params):
    from robot_behaviour_tree.skill_leaf import skill_leaf
    from robot_models.results import MassParameters
    from robot_skills.skills.system_id import mass_id

    follow_up = str(params.get("follow_up", False)).lower() == "true"
    needs_follow_up = blackboard.pop(_NEEDS_FOLLOW_UP, False) is True
    if params.get("robot") is None or (follow_up and not needs_follow_up):
        return "FAILURE"

    poses = blackboard.get("poses")
    prior = None
    if follow_up:
        poses = blackboard.get("mass_follow_up_poses", poses)
        raw_prior = blackboard.get("mass_parameters")
        if raw_prior is None:
            return "FAILURE"
        prior = MassParameters.from_dict(raw_prior)
        if not prior.missing:
            return "FAILURE"
    if poses is None or not len(poses):
        return "FAILURE"

    scales, kt_used = _kt_scales(params.get("kt"))
    completed = False

    def identify(description, recording):
        nonlocal completed
        completed = recording.status == "done"
        if not completed:
            return MassParameters(detail=f"mass recording ended {recording.status}")
        # WHY the keyword only with scales: a fit that takes none (an older identify) still works on the board's torque
        return mass_id.identify_masses(description, (recording,), **({"torque_scale": scales} if scales else {}))

    collect = skill_leaf(mass_id.mass_id_sequence, identify, writes={"fit": None})
    staged = {"poses": poses}
    collect.tick(staged, params)
    if not completed:
        return "FAILURE"
    fit = MassParameters.from_dict(staged["fit"])
    fit = MassParameters(ok=fit.ok, detail=fit.detail, masses_kg=fit.masses_kg, missing=fit.missing,
                         evidence={**fit.evidence, "kt": kt_used})
    if prior is not None and fit.missing:
        # WHY preserve the first round's separately observable terms: the
        # follow-up can visit poses that only excite the still-missing links.
        found = {**prior.masses_kg, **fit.masses_kg}
        missing = tuple(key for key in dict.fromkeys((*prior.missing, *fit.missing)) if key not in found)
        # WHY carry the first-moment evidence up: predict_gravity reads it at the top, the follow-up's over the first round's
        carried = {key: {**dict(prior.evidence.get(key) or {}), **dict(fit.evidence.get(key) or {})}
                   for key in _CARRIED if key in prior.evidence or key in fit.evidence}
        fit = MassParameters(ok=bool(found), masses_kg=found, missing=missing,
                             detail="some masses need more evidence" if missing else "all masses fitted across both rounds",
                             evidence={**carried, "first_round": prior.evidence, "follow_up": fit.evidence})

    blackboard["mass_parameters"] = fit.to_dict()
    if fit.missing and not follow_up:
        blackboard[_NEEDS_FOLLOW_UP] = True
    return "SUCCESS" if fit.ok and not fit.missing else "FAILURE"
