"""Look up the bundle's pre-planned answer to the grasp verdict at a decision point.

SUCCESS with the reaction on its port when somebody planned one for this verdict ("held" at the top: the place; an
empty hand: a re-attempt or a trajectory to ready); FAILURE when nobody did. With `stopping` true a re-attempt is
answered by the ready trajectory planned beside it. A lookup: it reads no clock and writes no latch.

WHY (Zach, 2026-12-02: "if grasp_missed_reattempt_traj (You can check if someone has given you a traj for this
yet) - send this to JTC ... otherwise, just wait until you get another trajectory"): the reaction table only ever
sends what was planned ahead; with nothing planned it sends nothing, and the level above decides.
"""

ID = "ReactionFor"
KIND = "action"
REACTIVE = True
USES = ()
PORTS = {
    "plan": {"type": "PlanBundle", "description": "the pick bundle"},
    "point": {"type": "string", "description": "bottom or top"},
    "grasp_status": {"type": "GraspStatus", "description": "the grasp monitor's verdict of this period"},
    "stopping": {"type": "bool", "default": "false",
                 "description": "true: a re-attempt is answered by its ready alternative"},
    "reaction": {"type": "Reaction", "direction": "output",
                 "description": "the pre-planned trajectory for this verdict"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.pick_loop import bt_functions as rules

    reaction = rules.reaction_for(params.get("plan"), params.get("point"), params.get("grasp_status"),
                                  params.get("stopping"))
    if reaction is None:
        return "FAILURE"
    return "SUCCESS", {"reaction": reaction}
