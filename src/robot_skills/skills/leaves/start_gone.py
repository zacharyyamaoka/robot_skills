"""Does this plan start on a segment the arm will no longer run?

SUCCESS for a timed start whose owner is neither the controller's active nor pending segment, nor the open attempt's
place while that attempt's top is undecided. A start from rest, or no plan, is never gone.

WHY (the overlap-lift switch, default off): a plan made at the claw's close (`StartAtTheClose`) starts on the place a
held top hands over. A miss at the top switches to the ready or a re-attempt, so that start is never run; the tree
drops the plan and plans again on the move, with the miss counted in {history}.
"""

ID = "StartGone"
KIND = "condition"
USES = ()
PORTS = {
    "plan": {"type": "PlanBundle", "description": "a plan made but not yet handed over"},
    "executing": {"type": "Executing", "description": "the segments the controller names as active and pending"},
    "attempt": {"type": "PlanBundle", "description": "the bundle of the attempt now open"},
    "outcome": {"type": "PickOutcome", "description": "the latch: which points of the open attempt are decided"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.pick_loop import bt_functions as rules

    gone = rules.start_gone(params.get("plan"), params.get("executing"), params.get("attempt"), params.get("outcome"))
    return "SUCCESS" if gone else "FAILURE"
