"""Log a recovery as one event: `{event}` on the `loop` lane, with the fault it recovered from and how long the arm
went without a command taken (from the fault's stamp to now). Always SUCCESS.

The fields: `fault_id`, `kind`, `reason`, `detail` (the plant's words), `tripped_at_s` (the fault's stamp: the end of
the first period whose write was refused) and `no_command_s` (now minus that: from the trip until the recovery is
confirmed, writes taken again and the arm held; the boards' own gap ends up to one planning period sooner). On the
loop clock.

WHY an event and not a failure (Zach, 2026-12-03, Daily Note "Add auto recovery": "it can happen basically like very
fast. Its important to just log it as an even in this case basically. And in the diaginstics I would see that like
how there wasn't a command sent for a bit"): a reset watchdog is not a stop and not a failed pick; it is a line in the
run's events, with the gap it left.
"""

ID = "RecordRecovery"
KIND = "action"
REACTIVE = True  # answers in the tick it is ticked: one event, then SUCCESS
USES = ("events",)
PORTS = {
    "event": {"type": "string", "description": "the event's name on the loop lane, e.g. watchdog_reset"},
    "fault": {"type": "LoopFault", "description": "the fault recovered from (Recover's {cleared_fault})"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.pick_loop.bt_parts import take_parts
    from robot_skills.pick_loop.loop import LoopEvent

    (events,) = take_parts(params, USES)
    fault, now_s = params.get("fault"), float(params["now_s"])
    fields = {"fault_id": "", "kind": "", "reason": "", "detail": "", "tripped_at_s": None, "no_command_s": None}
    if fault is not None:
        stamp_s = float(fault.stamp_s)
        fields.update(fault_id=str(fault.id), kind=str(fault.kind), reason=str(fault.reason), detail=str(fault.detail),
                      tripped_at_s=stamp_s, no_command_s=round(now_s - stamp_s, 6))
    events.emit(LoopEvent(t_s=now_s, lane="loop", state=str(params.get("event") or "recovered"), fields=fields))
    return "SUCCESS"
