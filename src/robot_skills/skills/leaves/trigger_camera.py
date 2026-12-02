"""Trigger the camera: arm one tagged photo and put the request (its tag and the trigger time) on a port.

One command on one device. It never blocks and never returns a frame: the frame is captured at the trigger on the
camera's own side, and `AwaitPhoto` collects it by its tag. The tag is `snapshot-<trigger time in ms>`.

WHY a trigger and not a read (Zach, 2026-12-02: "the most accurate thing is like the JTC sending a trigger to the
camera when it knows its passing a certain point"): the tree triggers on the tick the arm leaves the view, and the
photo's own stamp says when it was really taken.
"""

ID = "TriggerCamera"
KIND = "action"
REACTIVE = True
USES = ("camera",)
PORTS = {
    "photo_tag": {"type": "PhotoRequest", "direction": "output",
                  "description": "the photo asked for: its tag and the trigger time"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.pick_loop.bt_parts import take_parts
    from robot_skills.pick_loop.bt_types import PhotoRequest

    (camera,) = take_parts(params, USES)
    now_s = float(params["now_s"])
    tag = f"snapshot-{int(round(now_s * 1000.0))}"
    camera.trigger(now_s, tag)
    return "SUCCESS", {"photo_tag": PhotoRequest(tag=tag, stamp_s=now_s)}
