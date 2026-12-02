"""Note how long this plan took on the loop clock: now minus the loop time its start was fixed, kept with the last
few in `plan_timing`.

That is the lead `StartOnTheMove` plans ahead by (the slowest recent plan), measured in the unit start times are in.
Always SUCCESS.
"""

ID = "NoteLatency"
KIND = "action"
REACTIVE = True
USES = ()
PORTS = {
    "start": {"type": "StartState", "description": "the start the finished plan was made from"},
    "plan_timing": {"type": "PlanTiming", "direction": "inout", "description": "recent plan latencies: the lead"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.pick_loop import bt_functions as rules

    timing = rules.note_latency(params.get("start"), params.get("plan_timing"), now_s=params["now_s"])
    return "SUCCESS", {"plan_timing": timing}
