"""Start a calibration wizard (CalibrateAll): its summary, `{"path": <calibration_dir>/calibrate-all-<UTC stamp>.json, "steps": []}`,
written once now and again after every step (RecordStep), and no reason carried in from before (`why` emptied).
"""

ID = "BeginCalibration"
KIND = "action"
PORTS = {
    "calibration_dir": {"type": "string", "description": "the folder every calibration run is written under"},
    "summary": {"type": "CalibrationSummary", "direction": "output", "description": "{path, steps: []}"},
    "why": {"type": "string", "direction": "output", "description": "emptied: each step starts without a reason"},
}
MOCK_DURATION_S = 0.0


def tick(blackboard, params):
    import time
    from pathlib import Path

    from robot_skills.skills.calibrate.run_folder import write_json

    folder = Path(params.get("calibration_dir") or "~/.local/share/robot_skills/calibration").expanduser()
    stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime()) + f"{time.time() % 1:.6f}"[1:].replace(".", "_")
    summary = {"path": str(folder / f"calibrate-all-{stamp}Z.json"), "steps": []}
    write_json(summary["path"], summary)
    return "SUCCESS", {"summary": summary, "why": ""}
