"""Score one decision point of a pick and write the latch: the only writer of `outcome` and `attempt`.

Marks (bundle, point) decided, and by point: `start` opens the outcome (or closes it "refused" when the controller
did not accept the primary); `bottom` / `top` with a held grasp carry on (held at the top with no place accepted:
"stranded"), with an empty hand score a failed attempt and either switch `attempt` to the accepted re-attempt or
close the pick "fail"; `release` closes it "success" or as an empty carry; `cancel` and `lost` close it
"cancelled". A reaction counts only when the controller accepted its submit. Scoring a point twice changes nothing.
Always SUCCESS (FAILURE only with no bundle on its port).

WHY one scorer and a port latch (Zach, 2026-12-02: the fast subtree is a mini behaviour tree, "what matters is the
description of intent"): which decision points are done and how the pick ended is a value on a port, so the table
around it remembers nothing and a halt on any tick loses nothing.
"""

ID = "ScoreAttempt"
KIND = "action"
REACTIVE = True
USES = ()
PORTS = {
    "plan": {"type": "PlanBundle", "description": "the bundle this decision point belongs to"},
    "point": {"type": "string", "description": "start, bottom, top, release, cancel or lost"},
    "grasp_status": {"type": "GraspStatus", "description": "the grasp monitor's verdict of this period"},
    "reaction": {"type": "Reaction", "description": "the reaction submitted at this point, if any"},
    "submission": {"type": "Submission", "description": "the controller's answer to this point's submit"},
    "outcome": {"type": "PickOutcome", "direction": "inout",
                "description": "the latch: which bundle is open, which points are decided, how it ended"},
    "attempt": {"type": "PlanBundle", "direction": "inout",
                "description": "the bundle of the attempt now open: the plan, or the re-attempt a row switched to"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.pick_loop import bt_functions as rules

    plan = params.get("plan")
    if plan is None:
        return "FAILURE"
    outcome, attempt = rules.score_attempt(plan, params.get("point"), params.get("grasp_status"),
                                           params.get("reaction"), params.get("submission"), params.get("outcome"),
                                           params.get("attempt"), now_s=params["now_s"])
    written = {"outcome": outcome}
    if attempt is not None:  # a primary that was refused opens no attempt: the port keeps what it had
        written["attempt"] = attempt
    return "SUCCESS", written
