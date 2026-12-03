"""Record one wizard step's outcome (passed / skipped: why / failed: why) in CalibrateAll's summary and rewrite its file, then empty `why`
so the next step starts without this one's reason. Always SUCCESS: a step that failed is recorded, and the wizard moves on (Zach, Daily
Note 2026-12-02: "just like prusa, it skips that and moves onto the next thing").
"""

ID = "RecordStep"
KIND = "action"
PORTS = {
    "step": {"type": "string", "description": "the step's name (its subtree's ID)"},
    "outcome": {"type": "string", "description": "the step's outcome; empty reads as failed"},
    "summary": {"type": "CalibrationSummary", "description": "the wizard's summary so far"},
    "recorded": {"type": "CalibrationSummary", "direction": "output", "description": "the summary with this step added"},
    "why": {"type": "string", "direction": "output", "description": "emptied for the next step"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.skills.calibrate.run_folder import step_outcome, write_json

    summary = dict(params.get("summary") or {})
    outcome = str(params.get("outcome") or "") or step_outcome("")
    # WHY a new summary, not the old one appended to: a value on the blackboard is never changed in place (robot_bt D14)
    recorded = {**summary, "steps": [*summary.get("steps", ()), {"step": str(params.get("step") or ""), "outcome": outcome}]}
    if recorded.get("path"):
        write_json(recorded["path"], recorded)
    return "SUCCESS", {"recorded": recorded, "why": ""}
