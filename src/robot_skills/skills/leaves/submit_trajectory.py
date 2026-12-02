"""Hand one trajectory to the joint trajectory controller. One command on one device; the answer is data.

`motion` is a pick bundle (its primary is sent), a ready motion or a reaction. A motion with a start time is sent
for that time on the controller's active clock; the controller checks it for continuity against what it will be
commanding then. A motion planned from rest (or any motion with `from_rest`) is sent to start on the next tick, with
the measured joints, and ONLY when the controller is done with nothing pending (or, with `after_abort`, holds after
an abort with nothing pending: Recover's moves). A timed motion planned on another segment than the active one is
refused `owner_changed`. SUCCESS when the controller accepted it: `executing` then names it as pending. FAILURE with
the refusal on `submission` otherwise, and nothing is sent when there is no motion or the arm is not at rest for a
start from rest. It never cancels what it submitted: every trajectory handed over ends at rest somewhere safe.
`submission` always holds a SubmitAnswer (one type per key, TWO_LOOPS.md P3).

WHY refused here for a start from rest on a running arm (Zach, 2026-12-02: a refused submit is data, never an
exception): the controller skips its continuity check for "the next tick", so it would command a position step.
"""

ID = "SubmitTrajectory"
KIND = "action"
REACTIVE = True
USES = ("jtc",)
PORTS = {
    "motion": {"type": "", "description": "a pick bundle, a ready motion or a reaction"},
    "jtc": {"type": "JtcStatus", "description": "the controller's status as the loop published it before this tick"},
    "state": {"type": "JointState", "description": "measured joints of this period"},
    "from_rest": {"type": "bool", "default": "false",
                  "description": "true: start from the controller's hold on the next tick, whatever the motion's own start time"},
    "after_abort": {"type": "bool", "default": "false",
                    "description": "true: a start from rest may also go to a controller holding after an abort"},
    "executing": {"type": "Executing", "direction": "inout",
                  "description": "the segments the controller names as active and pending"},
    "submission": {"type": "Submission", "direction": "output",
                   "description": "the controller's answer, or why nothing was sent"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.pick_loop import bt_functions as rules
    from robot_skills.pick_loop.bt_parts import take_parts
    from robot_skills.pick_loop.bt_types import SubmitAnswer, SubmitRefusal

    executing = params.get("executing")
    request = rules.submit_request(params.get("motion"), params.get("jtc"), executing, params.get("from_rest"),
                                   params.get("after_abort"))
    if request is None:
        request = SubmitRefusal(reason="no_motion", detail="nothing to submit: the motion port is unset")
    if isinstance(request, SubmitRefusal):
        return "FAILURE", {"submission": SubmitAnswer.of(request)}
    (controller,) = take_parts(params, USES)
    measured = params.get("state") if request.with_measured else None
    answer = SubmitAnswer.of(controller.submit(request.segment.trajectory, at_s=request.at_s,
                                               name=request.segment.name, measured=measured))
    if not answer.accepted:
        return "FAILURE", {"submission": answer}
    return "SUCCESS", {"submission": answer, "executing": rules.after_submit(executing, request.segment)}
