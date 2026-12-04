"""The background map the camera's builder saved last, as a calibration capture on `background`.

After CaptureBackground (which only owns the builder's request: start, poll, cancel) this reads what it saved:
`robot.newest_background()` -> a CalibrationCapture (kind "background": the map's file and UTC, the camera's intrinsics and
the hand-eye it was captured under). FAILURE when the camera has no map.

WHY a second leaf and not more in CaptureBackground: that leaf is the stateful skill's face, shared with the pick loop; what a
calibration needs to know about the map (where it is, under which camera pose) is a read of the store, not of the request.
"""

ID = "NewestBackground"
KIND = "action"
USES = ("camera",)
PORTS = {"background": {"type": "CalibrationCapture", "direction": "output", "description": "the newest saved map"}}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    robot = params.get("robot")
    if robot is None:
        return "SUCCESS", {"background": None}
    capture = robot.newest_background()
    if capture is None:
        return "FAILURE"
    return "SUCCESS", {"background": capture}
