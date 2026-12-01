"""Collect one mass-identification round and publish the masses it resolved.

Supply `mass_follow_up_poses` to improve coverage in a second round. If
omitted, the follow-up repeats the initial poses to recover missing samples.
"""

ID = "IdentifyMassesRound"
KIND = "action"
PORTS = {
    "follow_up": {"type": "bool", "default": "false", "description": "Only run if the first round left missing masses."},
}
MOCK_DURATION_S = 0.0
_NEEDS_FOLLOW_UP = "mass_fit_needs_follow_up"
INPUTS = ("poses", "mass_follow_up_poses", "mass_parameters", _NEEDS_FOLLOW_UP)
OUTPUTS = ("mass_parameters", _NEEDS_FOLLOW_UP)


def tick(blackboard, params):
    from robot_bt.skill_leaf import skill_leaf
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

    completed = False

    def identify(description, recording):
        nonlocal completed
        completed = recording.status == "done"
        if not completed:
            return MassParameters(detail=f"mass recording ended {recording.status}")
        return mass_id.identify_masses(description, (recording,))

    collect = skill_leaf(mass_id.mass_id_sequence, identify, writes={"fit": None})
    staged = {"poses": poses}
    collect.tick(staged, params)
    if not completed:
        return "FAILURE"
    fit = MassParameters.from_dict(staged["fit"])
    if prior is not None and fit.missing:
        # WHY preserve the first round's separately observable terms: the
        # follow-up can visit poses that only excite the still-missing links.
        found = {**prior.masses_kg, **fit.masses_kg}
        missing = tuple(key for key in dict.fromkeys((*prior.missing, *fit.missing)) if key not in found)
        fit = MassParameters(ok=bool(found), masses_kg=found, missing=missing,
                             detail="some masses need more evidence" if missing else "all masses fitted across both rounds",
                             evidence={"first_round": prior.evidence, "follow_up": fit.evidence})

    blackboard["mass_parameters"] = fit.to_dict()
    if fit.missing and not follow_up:
        blackboard[_NEEDS_FOLLOW_UP] = True
    return "SUCCESS" if fit.ok and not fit.missing else "FAILURE"
