"""Choose the grasp to try: `rank(proposals, start, history)` -> the ranked list, and its first row the rank did not
reject.

A forward pass behind the `rank` part: the first tick hands the inputs over, later ticks poll, a halt cancels.
SUCCESS with the ranked list and the chosen grasp on their ports. FAILURE when no row can be chosen (no grasps, all
rejected, or the call failed): the proposals are then marked spent by their image stamp, so the next entry takes a
fresh look instead of ranking the same list again.

WHY the chosen grasp is written once here and not re-chosen while the arm moves (Zach, 2026-12-02: the chosen grasp
is latched; flickering detections cannot swap it mid-motion).
"""

ID = "ChooseGrasp"
KIND = "action"
USES = ("rank", "events")
PORTS = {
    "proposals": {"type": "Proposals", "description": "the grasps the last image gave"},
    "start": {"type": "StartState", "description": "where and when the next trajectory starts"},
    "history": {"type": "PickHistory", "description": "the counts the trees decide on; the rank's memory of misses"},
    "ranked": {"type": "RankedGrasps", "direction": "output", "description": "the ranked list, best first"},
    "grasp": {"type": "GraspCandidate", "direction": "output", "description": "the first row not rejected"},
    "spent_stamp": {"type": "double", "direction": "inout", "argument": False,
                    "description": "set to the proposals' image stamp when no row can be chosen"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    import math

    from robot_skills.pick_loop import bt_functions as rules
    from robot_skills.skills.leaves._forward_pass import PENDING, poll

    proposals = params.get("proposals")
    if proposals is None and PENDING not in params["memory"]:
        return "FAILURE"
    outcome = poll(params, USES, ID, proposals=proposals, start=params.get("start"), history=params.get("history"))
    if outcome is None:
        return "RUNNING"
    ranked = () if outcome.error or outcome.value is None else tuple(outcome.value)
    grasp = rules.first_ranked(ranked)
    if grasp is None:
        spent = rules.number(params.get("spent_stamp"), -math.inf)
        if proposals is not None:
            spent = max(spent, float(proposals.stamp_s))
        return "FAILURE", {"spent_stamp": spent}
    return "SUCCESS", {"ranked": ranked, "grasp": grasp}


def halt(blackboard, params):
    from robot_skills.skills.leaves._forward_pass import cancel

    cancel(params, USES, ID)
