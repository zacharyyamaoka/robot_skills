"""What each TuneGains leaf does, as a plain function of its ports (`params`): the leaf files in skills/leaves/ only call these.

Every function takes the leaf's resolved ports (robot_bt hands `params["robot"]` with them) and returns a verdict, or a status and the
output ports it writes. None of them imports robot_bt, so the skill's logic runs and tests without a tree engine.

WHY the board-write refusal sits in front of the tune (contract §6): a real robot without `pid_allow_board_write` is refused BEFORE it
moves, not after a bench run whose result could never be written.
"""

from __future__ import annotations

import math
import uuid
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import bench, board, deployed
from .memory import (ALLOW, BACKUP, CANARY, COMPARE, FF_ONLY, GAINS, JOINTS, LEDGER, LOGS, OBJECTIVE, PROPOSAL, REPORT, TARGETS, TUNED,
                     finite, flag, gains_dict, joint_report, objective_of, report_of, thawed)
from .record import record_tier
from .targets import load_gain_scales, load_policies, load_targets, model_digest

BOARD_MATCH_REL = 1e-9  # IsBoardAtGains: the board reads back memory's kp and kd this close (contract §3)
LEDGER_NAME = "pid_tuning_ledger.jsonl"


def _robot(params: Mapping[str, Any]) -> Any:
    robot = params.get("robot")
    if robot is None or getattr(robot, "joints", None) is None:
        raise ValueError("TuneGains drives a robot with a joint interface (robot.joints); none was given")
    return robot


def _targets(params: Mapping[str, Any]) -> tuple[dict[str, Any], str, str]:
    path = params.get(TARGETS)
    if not path:
        raise ValueError(f"{TARGETS} names no targets file: there is no model to tune from")
    return load_targets(path), model_digest(path), str(path)


def _scales(params: Mapping[str, Any]) -> dict[str, Any]:
    """{joint: board.GainScale}: the command path's multiplier on each board's stored gains (contract §11 R4; 1.0 when unstated)."""
    return load_gain_scales(params[TARGETS])


def ledger_of(params: Mapping[str, Any]) -> str:
    """The ledger path: `pid_tuning_ledger`, else a ledger beside the targets file (created when the first record is added)."""
    ledger = params.get(LEDGER)
    return str(ledger) if ledger else str(Path(params[TARGETS]).with_name(LEDGER_NAME))


def run_folder(root: str | Path) -> Path:
    """A new folder under `root`, named by the UTC time and a short random tag (two runs in one second do not collide)."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path(root) / f"{stamp}-{uuid.uuid4().hex[:6]}"


def _scope(params: Mapping[str, Any], targets: Mapping[str, Any]) -> list[str]:
    return bench.joints_in_scope(targets, params.get("robot"), params.get(JOINTS))


def is_gains_tuned(params: Mapping[str, Any]) -> bool:
    """Memory holds gains for every joint in scope, each tuned for THIS model (its digest)."""
    path = params.get(TARGETS)
    if not path or not Path(path).is_file():
        return False
    targets, digest = load_targets(path), model_digest(path)
    scope = _scope(params, targets)
    memory = params.get(GAINS) or {}
    return bool(scope) and all(isinstance(memory.get(joint), Mapping) and memory[joint].get("model_digest") == digest for joint in scope)


def is_board_at_gains(params: Mapping[str, Any]) -> bool:
    """Every board in scope runs memory's controller: stored kp and kd x the command gain scale within rel 1e-9 of memory's
    (EFFECTIVE, §11 R4), and the integral memory records (on as found, or off)."""
    robot = params.get("robot")
    if robot is None or not params.get(TARGETS):
        return False
    targets = load_targets(params[TARGETS])
    scope = _scope(params, targets)
    memory = params.get(GAINS) or {}
    if not scope or any(not isinstance(memory.get(joint), Mapping) for joint in scope):
        return False
    read = board.read_board_gains(robot, scope, scale=_scales(params))
    return all(board.runs(read[joint], memory[joint], BOARD_MATCH_REL) for joint in scope)


def tune_on_trajectories(params: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    """The bench tune (bench.tune_bench) on the robot; writes `pid_tuned` and the report, not the board and not memory."""
    robot = _robot(params)
    board.check_write_allowed(robot, flag(params.get(ALLOW), False), "the bench's gain write")
    ff_only = params.get(FF_ONLY)
    ff_only = None if ff_only is None else flag(ff_only, False)
    compare = flag(params.get(COMPARE), True)
    if compare or ff_only:
        bench.ff_only_scored(robot, ff_only)  # WHY here too: refused before the first tape, not after the tunes
    targets, digest, _ = _targets(params)
    log_root = run_folder(Path(ledger_of(params)).parent / "pid_tuning_logs")
    tuned, joints, notes = bench.tune_bench(robot, targets, objective=objective_of(params.get(OBJECTIVE)), compare_feedforward=compare,
                                            ff_only=ff_only, joints=params.get(JOINTS), log_root=log_root, scales=_scales(params),
                                            allow_board_write=flag(params.get(ALLOW), False), policies=load_policies(params[TARGETS]))
    report = report_of(params, "bench")
    for joint, entry in joints.items():
        joint_report(report, joint).update(entry)
    report["notes"] += notes
    report["model_digest"] = digest
    picks = ", ".join("%s kp %.5g kd %.5g%s" % (joint, entry["kp"], entry["kd"], " (kept as found)" if entry["kept_as_found"] else "")
                      for joint, entry in tuned.items())
    report["result"] = f"tuned on trajectories: {picks}"
    return "SUCCESS", {TUNED: tuned, REPORT: finite(report)}


def backup_board_gains(params: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    """Read the boards' gains now into `pid_board_backup` (the joints in scope; other joints' backups are kept)."""
    robot = _robot(params)
    targets, _, _ = _targets(params)
    backup = thawed(params.get(BACKUP) or {})
    backup.update(board.backup_of(robot, _scope(params, targets)))
    return "SUCCESS", {BACKUP: backup}


def _canary_entry(entry: Mapping[str, Any], digest: str, integral: bool) -> dict[str, Any]:
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    # WHY the written integral: a proposal is PD (pidtuna fine_tune's candidates are board-spelled PD), so on a board with an integral
    # the board then RUNS ki 0 / ilimit 0, and memory must say so when the canary keeps it (contract §11 R3)
    return {"proposed": entry["proposed"], "deployed": entry["deployed"], "predicted_ratio": entry["predicted_ratio"],
            "logged": entry["logged"], "stamp": stamp, "twin_deployed": entry["twin_deployed"], "twin_proposed": entry["twin_proposed"],
            "fidelity": entry["fidelity"], "model_digest": digest, "ki": 0.0, "ilimit": 0.0 if integral else None}


def write_board_gains(params: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    """Write the gains `source` names: tuned (`pid_tuned`), memory (`pid_gains`), proposal (`pid_proposal`, its changed joints; a canary
    is then pending) or backup (`pid_board_backup`, exactly: the canary's roll back, which clears it)."""
    robot = _robot(params)
    source = str(params.get("source") or "").strip()
    allow = flag(params.get(ALLOW), False)
    targets, digest, _ = _targets(params)
    scales = _scales(params)
    stage = "deployed" if source in ("proposal", "backup") else "bench"
    report = report_of(params, stage)
    outputs: dict[str, Any] = {}
    if source == "backup":
        backup = thawed(params.get(BACKUP) or {})
        canary = params.get(CANARY) or {}
        joints = [joint for joint in canary if joint in backup] or list(backup)
        read = board.write_backup(robot, {joint: backup[joint] for joint in joints}, allow_board_write=allow)
        for joint in joints:
            joint_report(report, joint)["after_write"] = gains_dict(read[joint])
        report["result"] = f"rolled back to the backup: {', '.join(joints)}"
        outputs[CANARY] = {}
    else:
        if source == "tuned":
            tuned = dict(params.get(TUNED) or {})
            # WHY skip a keep (contract §11 R3): the board as found won; writing it back would still be a write. Nothing is configured
            kept = [joint for joint, entry in tuned.items() if entry.get("kept_as_found")]
            chosen = {joint: entry for joint, entry in tuned.items() if joint not in kept}
            for joint in kept:
                joint_report(report, joint)["after_write"] = "kept as found: not written"
            if not chosen:
                report["result"] = f"kept as found, nothing written: {', '.join(kept)}"
                return "SUCCESS", {REPORT: finite(report)}
        elif source == "memory":
            memory = params.get(GAINS) or {}
            chosen = {joint: memory[joint] for joint in _scope(params, targets) if joint in memory}
        elif source == "proposal":
            chosen = {joint: entry["proposed"] for joint, entry in (params.get(PROPOSAL) or {}).items() if entry.get("changes")}
        else:
            raise ValueError(f"WriteBoardGains: source {source!r} is not tuned, memory, proposal or backup")
        if not chosen:
            raise ValueError(f"WriteBoardGains: no {source} gains to write")
        read = board.write_board_gains(robot, chosen, allow_board_write=allow, scale=scales)
        for joint in chosen:
            joint_report(report, joint)["after_write"] = gains_dict(read[joint])
        if source == "proposal":
            proposals = params.get(PROPOSAL) or {}
            outputs[CANARY] = {joint: _canary_entry(proposals[joint], digest, any(board.integral_settings(robot, joint))) for joint in chosen}
            report["result"] = f"proposal applied, canary pending: {', '.join(chosen)}"
        elif source == "memory":
            report["result"] = f"the board did not hold memory's gains; written back from memory: {', '.join(chosen)}"
        else:
            report["result"] = f"tuned gains written to the board: {', '.join(chosen)}"
    outputs[REPORT] = finite(report)
    return "SUCCESS", outputs


def record_tuning(params: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    """Append one ledger record and update memory: tier bench (`pid_tuned`) or deployed (the kept canary, which it then clears)."""
    from pidtuna import Gains, config  # noqa: PLC0415

    tier = str(params.get("tier") or "").strip()
    _, digest, _ = _targets(params)
    ledger = ledger_of(params)
    memory = params.get(GAINS) or {}
    report = report_of(params, "bench" if tier == "bench" else "deployed")
    outputs: dict[str, Any] = {}
    if tier == "bench":
        tuned = params.get(TUNED) or {}
        if not tuned:
            raise ValueError("RecordTuning(bench): nothing was tuned (pid_tuned is empty)")
        documents = {joint: entry["document"] for joint, entry in tuned.items()}
        sources = sorted({entry["data_source"] for entry in tuned.values()})
        updated, record = record_tier(ledger, "bench", documents, tuned, model_version=digest, data_source="; ".join(sources),
                                      memory=memory)
    elif tier == "deployed":
        canary = params.get(CANARY) or {}
        if not canary:
            raise ValueError("RecordTuning(deployed): no canary was kept (pid_canary is empty)")
        documents, gains = {}, {}
        for joint, entry in canary.items():
            proposed, before = entry["proposed"], entry["deployed"]
            documents[joint] = finite({"joint": joint, "changes": True, "tuned": config.gains_dict(Gains(kp=proposed["kp"], kd=proposed["kd"])),
                                       "as_found": config.gains_dict(Gains(kp=before["kp"], kd=before["kd"])),
                                       "predicted_ratio": entry["predicted_ratio"], "fidelity": entry.get("fidelity"),
                                       "logged": entry.get("logged"), "canary": entry.get("verdict")})
            gains[joint] = {"kp": proposed["kp"], "kd": proposed["kd"], "ki": entry.get("ki", 0.0), "ilimit": entry.get("ilimit"),
                            "kept_as_found": False}
        verdicts = [entry.get("verdict") or {} for entry in canary.values()]
        source = (f"deployment logs ({params.get(LOGS)}): canary live ratio "
                  + ", ".join(f"{verdict.get('ratio', math.nan):.3f} <= {verdict.get('threshold', math.nan):.3f}" for verdict in verdicts))
        parents = [str(memory[joint]["record"]) for joint in canary if isinstance(memory.get(joint), Mapping) and memory[joint].get("record")]
        updated, record = record_tier(ledger, "deployed", documents, gains, model_version=digest, data_source=source,
                                      parent=parents[0] if parents else None, memory=memory)
        outputs[CANARY] = {}
    else:
        raise ValueError(f"RecordTuning: tier {tier!r} is not bench or deployed")
    report["tuned"] = True
    report["record"] = record
    report["result"] = f"recorded ({tier}, ledger record {record})"
    outputs.update({GAINS: updated, LEDGER: ledger, REPORT: finite(report)})
    return "SUCCESS", outputs


def is_canary_pending(params: Mapping[str, Any]) -> bool:
    return bool(params.get(CANARY))


def _logs(params: Mapping[str, Any]) -> dict[str, list[Any]]:
    folder = params.get(LOGS)
    if not folder or not Path(folder).is_dir():
        raise ValueError(f"the deployed stage reads the robot's logs from {LOGS}; it names no folder ({folder!r})")
    return deployed.load_logs(folder)


def propose_from_logs(params: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    """Per joint with logs: pidtuna fine_tune through `deployed.propose` (looked up now), against the gains the board runs."""
    robot = _robot(params)
    targets, digest, _ = _targets(params)
    logs = _logs(params)
    scope = [joint for joint in _scope(params, targets) if logs.get(joint)]
    if not scope:
        raise ValueError(f"the logs name no joint in scope ({sorted(logs)} vs {_scope(params, targets)})")
    objective = objective_of(params.get(OBJECTIVE))
    found = board.read_board_gains(robot, scope, scale=_scales(params))
    report = report_of(params, "deployed")
    proposals = {}
    for joint in scope:
        servo = targets[joint].with_gains(found[joint])
        # WHY the module attribute, looked up here (contract §5): whoever runs the tree may replace `deployed.propose`
        proposal = deployed.propose(servo, found[joint], logs[joint], deployed.twin_of(targets[joint]), objective,
                                    feedforward=servo.feedforward)
        entry = deployed.proposal_entry(proposal)
        proposals[joint] = entry
        changes, stale, terms = bench.model_drift(targets[joint].priors, proposal.model)
        joint_report(report, joint).update({
            "as_found": gains_dict(found[joint]), "deployed": gains_dict(found[joint]), "model_stale": stale,
            "drift": {"terms": changes, "outside_95": terms},
            "proposal": {key: entry[key] for key in ("proposed", "deployed", "predicted_ratio", "fidelity", "changes", "notes")},
            "logs": len(logs[joint])})
        if found[joint].integrates:
            # WHY said, not gated (contract §10, the CAN 11 rehearsal): the twin plays PD candidates against logs the board made with its
            # integral on; it cannot reproduce them, so "stay" here means "this stage cannot judge an integrating board", not "tuned"
            report["notes"].append(f"{joint}: the board integrates (ki {found[joint].ki:.6g}, ilimit {found[joint].ilimit}); the deployed "
                                   f"stage's PD twin cannot reproduce logs made with the integral on (fidelity {entry['fidelity']}), so "
                                   "its proposal is no evidence either way: a stay here is not a verdict on the gains")
    changed = [joint for joint, entry in proposals.items() if entry["changes"]]
    report["model_digest"] = digest
    report["result"] = f"proposal from the logs: {', '.join(changed)}" if changed else "the logs propose no change: the gains stay"
    return "SUCCESS", {PROPOSAL: proposals, "changes": bool(changed), REPORT: finite(report)}


def judge_canary(params: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    """pidtuna `Proposal.canary` on the logs made since the proposal went in. One verdict for the whole change: every joint keeps,
    or the tree rolls every joint back (WHY: the proposal went in as one change, so a partial keep would run a combination no canary
    judged)."""
    targets, _, _ = _targets(params)
    canary = thawed(params.get(CANARY) or {})
    if not canary:
        raise ValueError("JudgeCanary: no canary is pending")
    logs = _logs(params)
    missing = [joint for joint in canary if not logs.get(joint)]
    if missing:
        raise ValueError(f"JudgeCanary: no logs since the proposal for {missing}: nothing to judge it on")
    objective = objective_of(params.get(OBJECTIVE))
    report = report_of(params, "deployed")
    keep = True
    for joint, entry in canary.items():
        verdict = deployed.canary_of(targets[joint], entry).canary(logs[joint], objective)
        judged = finite({"keep": bool(verdict["keep"]), "ratio": verdict["ratio"], "threshold": verdict["threshold"]})
        entry["verdict"] = judged
        keep = keep and judged["keep"]
        joint_report(report, joint).update({"canary": judged, "logs": len(logs[joint])})
    report["result"] = "canary kept" if keep else "canary failed: rolling back"
    return "SUCCESS", {CANARY: canary, "keep": keep, REPORT: finite(report)}


__all__ = ["backup_board_gains", "is_board_at_gains", "is_canary_pending", "is_gains_tuned", "judge_canary", "ledger_of",
           "propose_from_logs", "record_tuning", "run_folder", "tune_on_trajectories", "write_board_gains"]
