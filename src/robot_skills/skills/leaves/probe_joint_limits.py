"""Run the joint-limit ladder, retaining the last observable envelope.

The driver stages each probe from a clear, settled pose and supplies applied
effort in its records. A trip is a tree failure and prevents later pulses.
"""

ID = "ProbeJointLimitsLadder"
KIND = "action"
MOCK_DURATION_S = 0.0
INPUTS = ("joint", "rungs")
OUTPUTS = ("joint_limits_report", "joint_limit_rung_report", "joint_limit_last_completed_rung")


def tick(blackboard, params):
    from robot_behaviour_tree.skill_leaf import skill_leaf
    from robot_models.results import JointLimitsReport
    from robot_skills.skills.system_id import limit_probe

    for output in OUTPUTS:
        blackboard.pop(output, None)
    joint = blackboard.get("joint")
    rungs = blackboard.get("rungs")
    if rungs is None:
        rungs = limit_probe.PROBE_RUNGS
    try:
        if not isinstance(joint, str) or not joint or not isinstance(rungs, (list, tuple)) or not rungs:
            raise ValueError("joint limit probe needs a named joint and a nonempty rung list")
        fractions = [limit_probe.rung_fraction(rung) for rung in rungs]
        if any(right <= left for left, right in zip(fractions, fractions[1:])):
            raise ValueError("joint limit probe rungs must increase in effort")
    except ValueError as error:
        blackboard["joint_limit_rung_report"] = JointLimitsReport(detail=str(error)).to_dict()
        return "FAILURE"
    if params.get("robot") is None:
        blackboard["joint_limit_last_completed_rung"] = rungs[-1]
        return "SUCCESS"

    completed = False

    def identify(description, recording):
        nonlocal completed
        completed = recording.status == "done"
        fit = limit_probe.identify_limits(description, (recording,))
        if completed:
            return fit
        result = getattr(recording, "result", None)
        reason = getattr(result, "reason", None) or getattr(recording, "reason", recording.status)
        # WHY keep a tripped pulse's fit for diagnosis but never advance on it.
        return fit.replace(evidence={**fit.evidence, "run_status": recording.status, "terminal_reason": reason})

    collect = skill_leaf(limit_probe.limit_probe_sequence, identify, writes={"fit": None})
    # WHY iterate in this BT action: the engine has no data-driven repeat node.
    # Each tick below is one stock skill leaf call with a pure plan and fit.
    for rung in rungs:
        staged = {"joint": joint, "rung": rung}
        collect.tick(staged, params)
        fit = JointLimitsReport.from_dict(staged["fit"])
        blackboard["joint_limit_rung_report"] = fit.to_dict()
        if not completed:
            return "FAILURE"
        blackboard["joint_limit_last_completed_rung"] = rung
        # WHY advance through safely completed but unobservable rungs: their
        # lower requests may never reach physical saturation.
        if fit.ok:
            blackboard["joint_limits_report"] = fit.to_dict()
    return "SUCCESS" if "joint_limits_report" in blackboard else "FAILURE"
