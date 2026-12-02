"""Wait for the photo that was asked for: one poll of the camera per tick, RUNNING until the frame with the
request's tag arrives.

SUCCESS: the frame goes to `photo` and the request is taken (its port is cleared), so nobody waits for it again.
FAILURE: no request, or the request is `max_wait_s` old (the tag stays on its port; being that old it is not awaited
again, and the next look triggers a new one). A frame with another tag is dropped: its scene is superseded.

WHY this leaf takes its input (`"takes": True`; ruling R7, 2026-12-02: a port that takes a value says so): the
request lives in an entry of the tree that called the proposal source, two subtrees up, and the stock
UnsetBlackboard only clears a tree's own entries. Everything else in the pick trees is cleared by that stock node.
"""

ID = "AwaitPhoto"
KIND = "action"
USES = ("camera",)
PORTS = {
    "photo_tag": {"type": "PhotoRequest", "direction": "inout", "takes": True,
                  "description": "the photo asked for; taken when its frame arrives"},
    "max_wait_s": {"type": "double", "default": "1.5", "description": "a request this old is given up"},
    "photo": {"type": "TaggedFrame", "direction": "output", "description": "the tagged frame"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.pick_loop import bt_functions as rules
    from robot_skills.pick_loop.bt_parts import take_parts

    request = params.get("photo_tag")
    if request is None:
        return "FAILURE"
    (camera,) = take_parts(params, USES)
    for tagged in camera.poll() or ():
        if tagged.tag == request.tag:
            return "SUCCESS", {"photo": tagged, "photo_tag": None}
    waited_s = float(params["now_s"]) - float(request.stamp_s)
    return "FAILURE" if waited_s >= rules.number(params.get("max_wait_s"), 1.5) else "RUNNING"
