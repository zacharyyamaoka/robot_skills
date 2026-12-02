"""Are there grasp proposals nobody has used yet?

They exist, are younger than `max_age_s`, and their image is newer than `spent_stamp` (tried and found unusable),
than the image of a plan waiting to be handed over, and than that of every segment the controller holds.

WHY stamps and not "take" (Zach, 2026-12-02: the keep-fresh loops are coupled only by stamped ports): `proposals`
has one writer, its source. A plan that is dropped hands its proposals back without any code, because nothing
carrying their stamp is executing.
"""

ID = "ProposalsUnused"
KIND = "condition"
USES = ()
PORTS = {
    "proposals": {"type": "Proposals", "description": "the grasps the last image gave"},
    "spent_stamp": {"type": "double", "description": "image stamp up to which proposals were tried and found unusable"},
    "pending_plan": {"type": "PlanBundle", "description": "a plan made but not yet handed over"},
    "executing": {"type": "Executing", "description": "the segments the controller names as active and pending"},
    "max_age_s": {"type": "double", "default": "inf", "description": "proposals older than this are not used"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.pick_loop import bt_functions as rules

    unused = rules.proposals_unused(params.get("proposals"), params.get("spent_stamp"), params.get("pending_plan"),
                                    params.get("executing"), max_age_s=params.get("max_age_s"),
                                    now_s=params["now_s"])
    return "SUCCESS" if unused else "FAILURE"
