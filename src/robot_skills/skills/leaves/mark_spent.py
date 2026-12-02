"""Mark a ranked list's proposals as tried and found unusable: `spent_stamp` moves up to their image stamp.

The proposals themselves stay where their one writer put them; `ProposalsUnused` then answers no, and the next look
is taken. Always SUCCESS.
"""

ID = "MarkSpent"
KIND = "action"
REACTIVE = True
USES = ()
PORTS = {
    "ranked": {"type": "RankedGrasps", "description": "the ranked list no plan could be made from"},
    "spent_stamp": {"type": "double", "direction": "inout",
                    "description": "image stamp up to which proposals were tried and found unusable"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.pick_loop import bt_functions as rules

    return "SUCCESS", {"spent_stamp": float(rules.mark_spent(params.get("ranked"), params.get("spent_stamp")))}
