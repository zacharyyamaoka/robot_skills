"""What every forward-pass leaf of the pick trees does around its one function. Not a leaf: the loader skips `_*`.

    outcome = poll(params, USES, ID, photo=photo)    # first tick: submit; every tick: poll; None while it runs
    cancel(params, USES, ID)                         # from the leaf's halt

A forward-pass leaf names two parts of the cell's wiring table: the function it calls and `events`
(`USES = ("detect", "events")`). The function part is bound to robot_bt's call shape (`submit(**inputs)` -> a pending
call with `poll()` and `cancel()`), so the leaf never knows where the function runs.

WHY one shape for every such leaf (Zach, 2026-12-02: "seamless run those leafs within the same process OR async";
"each component is just like Functional core with a component wrapper"): there is one leaf per function, never a
sync copy and an async copy; moving a function off the tick is one line in the wiring table. The call in flight is
kept in the node's own memory (`params["memory"]`), which the engine empties when the node is halted or reset, so
nothing here outlives a tick outside the engine.

WHY the leaf reports its own timing: a slow rank or plan must be visible per call. Each finished (or cancelled) call
is one event on the `call` lane of the `events` part: which leaf, which part, where it ran, when it was submitted and
when its answer was there, both on the loop clock.
"""

PENDING = "pending"  # the node-memory key of the call in flight
LANE = "call"


def poll(params, uses, leaf_id, **inputs):
    """One tick of a forward-pass leaf: submit on the first, poll on every one. None while the function runs; its
    Outcome on the tick the answer is there (an inline function: the tick it was submitted)."""
    from robot_skills.pick_loop.bt_parts import take_parts

    function, events = take_parts(params, uses)
    memory = params["memory"]
    pending = memory.get(PENDING)
    if pending is None:
        # the port values go over as they are: no copy, no JSON (a photo travels by reference)
        pending = memory[PENDING] = function.submit(**inputs)
    outcome = pending.poll()
    if outcome is None:
        return None
    del memory[PENDING]
    _report(events, uses[0], leaf_id, function, outcome, params["now_s"])
    return outcome


def cancel(params, uses, leaf_id):
    """The leaf's halt: cancel the call in flight (a result that turns up later is dropped, never delivered)."""
    pending = params["memory"].pop(PENDING, None)
    if pending is None:
        return
    pending.cancel()
    outcome = pending.poll()  # a cancelled call answers at once
    if outcome is not None:
        from robot_skills.pick_loop.bt_parts import take_parts

        function, events = take_parts(params, uses)
        _report(events, uses[0], leaf_id, function, outcome, params["now_s"])


def planned(outcome):
    """A planning function's answer as (value or None, PlanResult): its own refusal as it is, and a call that
    failed (the function raised, a worker was stopped) as PlanResult(CRASH) with the call's error text."""
    from robot_msgs.manipulation import PlanFailure, PlanResult

    if outcome.error:
        return None, PlanResult(failure=PlanFailure.CRASH, message=outcome.error)
    answer = outcome.value
    if not isinstance(answer, tuple) or len(answer) != 2 or not isinstance(answer[1], PlanResult):
        return None, PlanResult(failure=PlanFailure.CRASH,
                                message=f"expected (value or None, PlanResult), got {type(answer).__name__}")
    return answer


def _report(events, part, leaf_id, function, outcome, now_s):
    from robot_skills.pick_loop.loop import LoopEvent

    started_s, finished_s = float(outcome.started_s), float(outcome.finished_s)
    events.emit(LoopEvent(t_s=float(now_s), lane=LANE, state=part, fields={
        "leaf": leaf_id, "where": str(getattr(function, "where", "")), "started_s": started_s,
        "finished_s": finished_s, "took_s": finished_s - started_s, "error": str(outcome.error or "")}))
