"""Is this value there and younger than `max_age_s`? Strictly younger; unset, or a value with no stamp, fails.

Every value of the pick trees that can go stale carries its own stamp (a photo's capture time, a start's loop time,
a plan's start), so this one condition serves all of them. With no `max_age_s` it only asks "is it there".

WHY this is also the trees' deadline (Zach, 2026-12-02, rulings R1 and R11: no Timeout and no RateController in the
pick trees; a deadline is a condition on a stamp): as a guard in front of a call in a ReactiveSequence it is
re-checked every tick, and the tick it fails halts the call. It counts on the loop clock in both tree controllers,
where BehaviorTree.CPP's Timeout counts wall time on its own thread.
"""

ID = "IsFresh"
KIND = "condition"
USES = ()
PORTS = {
    "value": {"type": "", "description": "anything that carries a stamp"},
    "max_age_s": {"type": "double", "default": "inf", "description": "younger than this, in seconds"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.pick_loop import bt_functions as rules

    fresh = rules.is_fresh(params.get("value"), params.get("max_age_s"), now_s=params["now_s"])
    return "SUCCESS" if fresh else "FAILURE"
