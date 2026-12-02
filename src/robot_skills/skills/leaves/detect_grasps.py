"""Detect grasps in a photo: `detect(photo)` -> the grasp proposals that image gave.

A forward pass behind the `detect` part of the wiring table: the first tick hands the photo over, later ticks poll,
a halt cancels. SUCCESS with the proposals on their port; "no grasps" is an empty list, never a failure, and it
counts one more empty look (a list with grasps sets the count back to 0). FAILURE when there is no photo or the
call failed. Either way the photo is taken once the call is over, so a look is never run twice on one photo; a halt
leaves it, and the look starts again on the same photo while it is still fresh.

WHY this leaf takes its input (`"takes": True`; ruling R7, 2026-12-02): the photo lives in an entry of the tree that
called the proposal source, which the stock UnsetBlackboard cannot clear from in here.
"""

ID = "DetectGrasps"
KIND = "action"
USES = ("detect", "events")
PORTS = {
    "photo": {"type": "TaggedFrame", "direction": "inout", "takes": True,
              "description": "the tagged frame to look at; taken once the look is over"},
    "proposals": {"type": "Proposals", "direction": "output", "description": "the grasps that image gave"},
    "empty_looks": {"type": "int", "direction": "inout", "argument": False,
                    "description": "looks in a row that found no grasp"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.pick_loop import bt_functions as rules
    from robot_skills.skills.leaves._forward_pass import PENDING, poll

    photo = params.get("photo")
    if photo is None and PENDING not in params["memory"]:
        return "FAILURE"
    outcome = poll(params, USES, ID, photo=photo)
    if outcome is None:
        return "RUNNING"
    proposals = outcome.value
    if outcome.error or proposals is None:
        return "FAILURE", {"photo": None}
    looks = 0 if proposals.candidates else int(rules.number(params.get("empty_looks"), 0.0)) + 1
    return "SUCCESS", {"proposals": proposals, "empty_looks": looks, "photo": None}


def halt(blackboard, params):
    from robot_skills.skills.leaves._forward_pass import cancel

    cancel(params, USES, ID)
