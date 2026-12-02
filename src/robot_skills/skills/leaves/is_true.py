"""Is this flag set? SUCCESS when the value is present and truthy ("true", True, 1); a False flag, the text "false"
and an absent value all fail.

WHY its own leaf (TWO_LOOPS.md 1.2, critique 36: a presence test passes on a False flag): the two loops pass their
flags (`{writes_refused}`, `{<subtree>_due}`, `{recover_refused}`) as plain values, and a row must read False as no.
"""

ID = "IsTrue"
KIND = "condition"
USES = ()
PORTS = {
    "value": {"type": "", "description": "the flag: true, 1 or True pass; anything else, or no value, fails"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.pick_loop import bt_functions as rules

    return "SUCCESS" if rules.truthy(params.get("value")) else "FAILURE"
