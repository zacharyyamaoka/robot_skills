"""Record a result: one pidtuna TierRecord appended to the ledger (tier, model digest, data source, UTC stamp) and memory's `pid_gains`
updated to match it. `tier` bench records the bench's result; deployed records the canary that was kept, and clears it.

Never a model update: the ledger gets tier records only (the calibrated model is read-only).
"""

ID = "RecordTuning"
KIND = "action"
PORTS = {
    "tier": {"type": "string", "description": "bench | deployed"},
    "pid_targets_path": {"type": "", "default": "{pid_targets_path}", "description": "the targets file: its digest is the record's model version"},
    "pid_tuned": {"type": "", "default": "{pid_tuned}", "description": "tier bench: the result to record"},
    "pid_deployment_logs": {"type": "", "default": "{pid_deployment_logs}", "description": "tier deployed: the logs the canary was judged on"},
    "pid_canary": {"type": "", "direction": "inout", "default": "{pid_canary}", "description": "tier deployed: the kept proposal; cleared"},
    "pid_gains": {"type": "", "direction": "inout", "default": "{pid_gains}", "description": "memory: the gains per joint, updated"},
    "pid_tuning_ledger": {"type": "", "direction": "inout", "default": "{pid_tuning_ledger}", "description": "the ledger (JSON lines), created if missing"},
    "pid_tuning_report": {"type": "", "direction": "inout", "default": "{pid_tuning_report}", "description": "this run's report"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    from robot_skills.skills.tune_gains import steps

    return steps.record_tuning(params)
