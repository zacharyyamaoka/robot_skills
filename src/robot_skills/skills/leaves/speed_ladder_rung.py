"""Advance through ordered warm-up rungs and retain the last clear speed."""

ID = "SpeedLadderRung"
KIND = "action"
MOCK_DURATION_S = 0.0
INPUTS = ("tape", "speeds")
OUTPUTS = ("last_good_speed", "speed_ladder_report")


def tick(blackboard, params):
    from robot_behaviour_tree.skill_leaf import skill_leaf
    from robot_models.results import TrackingReport
    from robot_skills.skills.verify.speed_ladder import identify_rung, speed_ladder_sequences, speed_scales

    for output in OUTPUTS:
        blackboard.pop(output, None)
    tape = blackboard.get("tape")
    requested = blackboard.get("speeds")
    try:
        if tape is None or not isinstance(requested, (list, tuple)):
            raise ValueError("speed ladder needs a tape and a list of speeds")
        speeds = speed_scales(requested)
    except ValueError as error:
        blackboard["speed_ladder_report"] = TrackingReport(detail=str(error)).to_dict()
        return "FAILURE"
    if params.get("robot") is None:
        blackboard["last_good_speed"] = speeds[-1]
        return "SUCCESS"

    def plan_rung(rd, config, tape, speed):
        plan, = speed_ladder_sequences(rd, config, tape, (speed,))
        return plan

    execute_rung = skill_leaf(plan_rung, identify_rung, writes={"speed_ladder_report": None})
    # WHY iterate here: the stock tree has no data-driven iterator. The leaf
    # chooses the next rung from the prior verdict and each plan owns its guard.
    for speed in speeds:
        stage = {"tape": tape, "speed": speed}
        try:
            status = execute_rung.tick(stage, params)
        except ValueError as error:
            blackboard["speed_ladder_report"] = TrackingReport(detail=str(error), speed_scale=speed).to_dict()
            return "FAILURE"
        report = TrackingReport.from_dict(stage["speed_ladder_report"])
        blackboard["speed_ladder_report"] = report.to_dict()
        if status != "SUCCESS":
            return "FAILURE"
        if report.speed_scale != speed:
            blackboard["speed_ladder_report"] = report.replace(
                ok=False, detail=f"expected a recording for {speed:g}×, got {report.speed_scale!r}",
            ).to_dict()
            return "FAILURE"
        blackboard["last_good_speed"] = speed
    return "SUCCESS"
