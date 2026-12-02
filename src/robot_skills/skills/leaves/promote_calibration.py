"""Promote a calibration that passed its check: write the PROPOSED result (`<run_dir>/<routine>.proposed.json`: what was found, per drive,
and how to install it) and the run's report (`report.json`, outcome "passed"), and make the result the routine's current one
(`result_key`, e.g. kt_result: {"path", "status": "PROPOSED", ...}) so the next IsCalibrationFresh sees it.

Never a board's configuration, never the live description: installing found values is a separate, reviewed step (the brief, 2026-12-02).
`note`: what the outcome adds (MarkPayloadUnknown's "payload_unknown: ..."), so a pass with a loose end still reads "passed; ...".

WHY the result goes to the blackboard by name (`result_key`, as SetBlackboard's output_key) and not through an output port: the wizard
seeds `kt_result` / `friction_result` with "" (no earlier result), which stock BehaviorTree.CPP's typed blackboard then holds as text and
refuses an object written over it (robot_bt cpp/CONFORMANCE.md D7); IdentifyMassesRound writes `mass_parameters` the same way.
"""

ID = "PromoteCalibration"
KIND = "action"
PORTS = {
    "routine": {"type": "string", "description": "kt or friction: names the proposed file"},
    "run_dir": {"type": "string", "description": "this run's folder"},
    "plan": {"type": "", "description": "the routine's plan"},
    "fit": {"type": "", "description": "the routine's fit (its drives are what is proposed)"},
    "check": {"type": "Check", "description": "the check that passed"},
    "note": {"type": "string", "description": "what the outcome adds, if anything"},
    "result_key": {"type": "string", "description": "the blackboard entry that holds the routine's current result"},
    "outcome": {"type": "string", "direction": "output", "description": "passed (and the note)"},
}
MOCK_DURATION_S = 0.0

#: how each routine's values are installed, said in the proposed file (nothing here installs them)
INSTALL = {
    "kt": "multiply each drive's torque constant (moteus motor torque / torque scale) by kt_scale; re-run CalibrateKt to confirm 1.0",
    "friction": "set each drive's feed-forward friction (sim2real feedforward: coulomb_nm + load_coeff |tau|, viscous_nm_s_rad) in the "
                "board's own torque units",
}


def tick(blackboard, params):
    import time
    from pathlib import Path

    from robot_skills.skills.calibrate.run_folder import propose, report

    routine, run_dir, fit, check = str(params.get("routine") or ""), params.get("run_dir"), params.get("fit"), params.get("check")
    if not routine or not run_dir or fit is None or not (check or {}).get("passed"):
        return "FAILURE"
    def unidentified(values) -> bool:
        return isinstance(values, dict) and "kt_scale" in values and values["kt_scale"] is None

    drives = {joint: values for joint, values in fit["drives"].items() if not unidentified(values)}
    # WHY named, not dropped (the Codex goal audit, 2026-12-02): a reader of the proposal must tell "not identified: no pose loads it"
    # from "never asked about", and must never find a scale for a drive that has none
    not_identified = {joint: str(values.get("why") or "") for joint, values in fit["drives"].items() if unidentified(values)}
    path = propose(run_dir, routine, {"run_dir": str(run_dir), "units": fit.get("units", ""), "drives": drives,
                                      "not_identified": not_identified, "install": INSTALL.get(routine, ""), "check": check})
    note = str(params.get("note") or "").strip()
    outcome = "passed" + (f"; {note}" if note else "")
    report(run_dir, routine, outcome, proposed=str(path), fit=fit, check=check, plan=params.get("plan"))
    key = str(params.get("result_key") or f"{routine}_result")
    blackboard[key] = {"path": str(Path(path)), "status": "PROPOSED", "routine": routine,
                       "created_unix_s": time.time(), "outcome": outcome}
    return "SUCCESS", {"outcome": outcome}
