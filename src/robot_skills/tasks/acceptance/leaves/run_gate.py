"""Run one Deployment Acceptance Test gate and record its status on the blackboard.

Writes `gates[gate_id] = {status, evidence, duration_s, measurements}` (status: pass | fail | partial | not_run). The tree wraps it
in ForceSuccess so every gate of a stage records; `IsStageGreen` then decides whether the run goes on.

Mock (no robot): passes, taking `budget_s` on the simulated clock, unless `gate_id` is in the blackboard's
`inject_fail` list (then it fails). A mock pass proves the tree, not the robot.
Real (a robot): calls `robot.run_gate(gate_id)` -> {"status", "evidence", optional "measurements": [{"name",
"value", "unit", "low", "high", "outcome"}]} (optional "duration_s", else the robot's
`clock_s()` delta). A driver without `run_gate`, or a gate with
`has_check="false"` (nothing proves it yet), records not_run: never a pass.
`fail_reason` set: records the gate as failed at once (the bringup stage's PreflightCheck failed before it), or not_run when
the driver says it refused to move (`robot.motion_refused`, a read-only driver: nothing was measured). A cell's own
CellPreflightCheck is read-only, so its failure is always a fail (docs/peps/0001).
"""

ID = "RunGate"
KIND = "action"
PORTS = {
    "gate_id": {"direction": "input", "type": "string", "default": "", "description": "The gate to run"},
    "budget_s": {"direction": "input", "type": "double", "default": "0", "description": "How long it may take, s"},
    "has_check": {"direction": "input", "type": "bool", "default": "true",
                  "description": "false: nothing proves this gate yet; a robot run records not_run"},
    "fail_reason": {"direction": "input", "type": "string", "default": "",
                    "description": "Set: record the gate as failed with this reason, without running it"},
}
MOCK_DURATION_S = 0.0
STATUSES = ("pass", "fail", "partial", "not_run")


def mock_duration_s(params):
    if params.get("fail_reason"):
        return 0.0
    return float(params.get("budget_s") or 0.0)


def _record(blackboard, gate_id, status, evidence, duration_s, measurements=()):
    gates = dict(blackboard.get("gates") or {})
    gates[gate_id] = {"status": status, "evidence": evidence, "duration_s": round(float(duration_s), 6),
                      "measurements": [dict(m) for m in measurements or ()]}
    blackboard["gates"] = gates
    return "SUCCESS" if status == "pass" else "FAILURE"


def tick(blackboard, params):
    gate_id = params.get("gate_id") or ""
    robot = params.get("robot")
    if params.get("fail_reason"):
        # WHY not_run when the driver refused (2026-12-02, a rack `--ladder` run read S3 FAIL with nothing measured): a read-only
        # driver (one that never moves the robot) cannot home, so PreflightCheck fails without the robot being tried; the driver
        # says so in `motion_refused`, and "not measured" is not_run. A driver that tried and failed is still a fail.
        # WHY only the arm's PreflightCheck (docs/peps/0001): motion_refused says the driver will not MOVE; a cell's own
        # preflight is read-only (supply, identity, interlock), so its failure is a measured fail, never excused
        motion = params["fail_reason"].startswith("PreflightCheck")
        refused = str(getattr(robot, "motion_refused", "") or "") if robot is not None and motion else ""
        if refused:
            return _record(blackboard, gate_id, "not_run", {"reason": f"{params['fail_reason']}: {refused}"}, 0.0)
        return _record(blackboard, gate_id, "fail",
                       {"reason": params["fail_reason"], "last_error": blackboard.get("last_error")}, 0.0)
    if robot is None:
        injected = gate_id in (blackboard.get("inject_fail") or [])
        return _record(blackboard, gate_id, "fail" if injected else "pass",
                       {"mock": True, "injected": injected}, mock_duration_s(params))
    if str(params.get("has_check", "true")).lower() == "false":
        return _record(blackboard, gate_id, "not_run", {"reason": "no check proves this gate yet"}, 0.0)
    run_gate = getattr(robot, "run_gate", None)
    if not callable(run_gate):
        return _record(blackboard, gate_id, "not_run", {"reason": "the robot driver has no run_gate()"}, 0.0)
    clock = getattr(robot, "clock_s", None)
    start = float(clock()) if callable(clock) else float(params.get("now_s") or 0.0)
    answer = {}
    try:
        answer = run_gate(gate_id) or {}
        status = answer.get("status")
        evidence = dict(answer.get("evidence") or {})
        if status not in STATUSES:
            evidence["error"] = f"run_gate returned status {status!r}"
            status = "fail"
    except Exception as error:  # noqa: BLE001 - a driver error is a failed gate, with its reason
        status, evidence = "fail", {"error": f"{type(error).__name__}: {error}"}
    # WHY the driver's own duration first: leaves import nothing (no wall clock here); else the robot's clock
    duration = answer.get("duration_s") if isinstance(answer, dict) else None
    if duration is None:
        duration = (float(clock()) - start) if callable(clock) else 0.0
    measurements = answer.get("measurements") if isinstance(answer, dict) else None
    return _record(blackboard, gate_id, status, evidence, duration, measurements)
