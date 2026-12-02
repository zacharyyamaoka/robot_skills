"""Take the next ranked grasp: the next row the rank did not reject after the one on the `grasp` port.

FAILURE (the port keeps its grasp) when the list has no further row.
"""

ID = "NextRanked"
KIND = "action"
REACTIVE = True
USES = ()
PORTS = {
    "ranked": {"type": "RankedGrasps", "description": "the ranked list, best first"},
    "grasp": {"type": "GraspCandidate", "direction": "inout",
              "description": "the grasp just refused; replaced by the next row"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.pick_loop import bt_functions as rules

    following = rules.next_ranked(params.get("ranked"), params.get("grasp"))
    if following is None:
        return "FAILURE"
    return "SUCCESS", {"grasp": following}
