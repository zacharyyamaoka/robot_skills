"""Trigger the camera: arm one tagged photo and put the request (its tag and the trigger time) on a port.

One command on one device. It never blocks and never returns a frame: the frame is captured at the trigger on the
camera's own side, and `AwaitPhoto` collects it by its tag. The tag is `snapshot-<trigger time in ms>`. With `at_s`
(the loop time the view clears, from ViewClearsAt) the trigger is stamped then, or now if that is already past:
the camera captures the first frame at or after the stamp.

WHY a trigger and not a read (Zach, 2026-12-02: "the most accurate thing is like the JTC sending a trigger to the
camera when it knows its passing a certain point"): the tree triggers on the tick the arm leaves the view, and the
photo's own stamp says when it was really taken. WHY `at_s` (TWO_LOOPS.md 3.4): a planning loop slower than the
control loop arms the photo ahead, for the instant the arm leaves the view.
"""

ID = "TriggerCamera"
KIND = "action"
REACTIVE = True
USES = ("camera",)
PORTS = {
    "at_s": {"type": "double", "description": "the loop time to capture at; unset or past: now"},
    "photo_tag": {"type": "PhotoRequest", "direction": "output",
                  "description": "the photo asked for: its tag and the trigger time"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.pick_loop.bt_parts import take_parts
    from robot_skills.pick_loop.bt_types import PhotoRequest

    from robot_skills.pick_loop import bt_functions as rules

    (camera,) = take_parts(params, USES)
    now_s = float(params["now_s"])
    at_s = params.get("at_s")
    stamp_s = now_s if at_s in (None, "") or float(at_s) <= now_s + rules.CROSSING_TOLERANCE_S else float(at_s)
    tag = f"snapshot-{int(round(stamp_s * 1000.0))}"
    camera.trigger(stamp_s, tag)
    return "SUCCESS", {"photo_tag": PhotoRequest(tag=tag, stamp_s=stamp_s)}
