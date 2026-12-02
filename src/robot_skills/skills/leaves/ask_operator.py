"""Ask the person at the cell to do something with their hands, and wait for their reply: RUNNING until they answer, FAILURE "no answer
in 5 min" once `timeout_s` (default 300) has passed, the prompt then taken down.

The person is a part of the cell, handed in like the camera (`robot.operator`, skills/operator.py): a ScriptedOperator in a twin or a
test, a FileOperator (a prompt.json a page or a phone answers) or a ConsoleOperator on a rig. The leaf posts the prompt on its first
tick and polls for the reply on every tick after, on the tree's own clock (`now_s`), so a twin's simulated 5 minutes pass in no wall
time and a halt (`halt`) takes the prompt down.

`kind`: "done" takes any reply (the person pressed Enter); "grams" needs a positive number of grams (the weighed mass), anything else
fails with why. SUCCESS writes the reply (stripped) to `answer`; FAILURE writes the reason to `why`.

Zach, Daily Note 2026-12-02: "If you need the user to be in the loop and help you do stuff than you should do that and there can be like
5 min timeout set where it fails if the user doesn't do it and you continue onto like other calibrations (just like prusa, it skips that
and moves onto the next thing)." The skip is the tree's (CalibrateAll records the step "skipped: no answer in 5 min" and runs the next).
"""

ID = "AskOperator"
KIND = "action"
PORTS = {
    "prompt": {"type": "string", "description": "what the person is asked to do, in one sentence"},
    "kind": {"type": "string", "default": "done", "description": "done: any reply; grams: a positive mass in grams"},
    "timeout_s": {"type": "double", "default": "300", "description": "fail with 'no answer in 5 min' after this long"},
    "answer": {"type": "string", "direction": "output", "description": "the person's reply"},
    "why": {"type": "string", "direction": "output", "description": "why it failed: no answer in time, a reply that is not grams"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    import zlib

    from robot_skills.skills.operator import no_answer_reason

    prompt = str(params.get("prompt") or "")
    operator = getattr(params.get("robot"), "operator", None)
    if operator is None:
        return "FAILURE", {"why": f"no operator part on this cell (robot.operator) to ask: {prompt}"}
    memory = params["memory"]
    now_s = float(params["now_s"])
    timeout_s = float(params.get("timeout_s") or 300.0)
    if "key" not in memory:
        # WHY the time and the prompt in the key: a later prompt (a re-run, the next step) is never answered by this one's reply
        memory["key"] = f"ask-{now_s:.3f}-{zlib.crc32(prompt.encode()):08x}"
        memory["asked_s"] = now_s
        operator.ask(memory["key"], prompt, now_s)
    key = memory["key"]
    reply = operator.answer(key, now_s)
    if reply is None:
        if now_s - memory["asked_s"] < timeout_s:
            return "RUNNING"
        operator.withdraw(key, now_s)
        memory.clear()
        return "FAILURE", {"why": no_answer_reason(timeout_s)}
    operator.withdraw(key, now_s)
    memory.clear()
    reply = str(reply).strip()
    if str(params.get("kind") or "done") == "grams":
        try:
            grams = float(reply)
        except ValueError:
            grams = float("nan")
        if not grams > 0.0 or grams == float("inf"):
            return "FAILURE", {"why": f"the reply {reply!r} is not a positive mass in grams"}
    return "SUCCESS", {"answer": reply}


def halt(blackboard, params):
    """Take the prompt down: nobody should answer a question the tree no longer waits for."""
    memory = params.get("memory") or {}
    operator = getattr(params.get("robot"), "operator", None)
    if operator is not None and "key" in memory:
        operator.withdraw(memory["key"], params.get("now_s"))
    memory.clear()
