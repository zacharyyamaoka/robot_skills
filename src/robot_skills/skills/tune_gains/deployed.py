"""The deployed stage: better gains from the motion the robot already made, applied behind a canary. Moves nothing.

    proposal = propose(servo, deployed_gains, logs, twin_of(servo), objective, feedforward=servo.feedforward)   # pidtuna fine_tune
    verdict = canary_of(servo, pid_canary[joint]).canary(next_logs, objective)                                  # keep or roll back

1. propose   pidtuna `finetune.fine_tune` on the deployment's logs: score them, re-identify the joint (drift only), check a twin
             reproduces the logs, search a small (wn, zeta) trust region around the deployed gains on the LOGGED tapes.
2. apply     the tree backs the board up and writes the proposal (a canary is then pending in memory).
3. canary    on the next logs, pidtuna `Proposal.canary`: keep if the live cost is at least halfway to the prediction; the tree then
             records the gains (tier "deployed"), else puts the backup back exactly.

WHY the twin is the GIVEN model (Zach, 2026-12-02: kinematics and inertia are calibrated; the tuner may not touch the model; contract
§5): `twin_of(servo)` ignores the identified model it is handed and plays a pidtuna ServoSim of the targets file's priors on its stated
loop. A re-identification is reported as drift (`model_stale`), never written anywhere.
WHY a canary (pidtuna finetune's rule): a deployed robot never wanders the gain space; it sees one checked step, and a step the live
logs do not confirm goes back.

`propose` is looked up on this module when the ProposeFromLogs leaf ticks, so a test (or a deployment) can replace it.

Logs travel to the tree as a folder (`pid_deployment_logs`): pidtuna's TuningLog format, one "logs" event per joint holding its traces
(`save_logs` / `load_logs`).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .memory import finite, gains_dict, gains_from, score_dict, score_from

LOGS_STAGE, LOGS_KIND = "deployed", "logs"


def twin_of(servo: Any) -> Callable[[Any], Any]:
    """`fine_tune`'s twin: whatever model it identified, a pidtuna ServoSim of the GIVEN priors on the servo's stated loop."""
    from pidtuna.plants.servo_sim import Truth, from_model  # noqa: PLC0415

    if servo.priors is None:
        raise ValueError(f"{servo.name}: the targets file states no model (priors): there is no twin to check a proposal on")
    loop = servo.loop
    if loop is None:
        template = Truth(inertia_kg_m2=servo.priors.inertia_kg_m2, viscous_nm_s_rad=0.0, coulomb_nm=0.0, linear=servo.linear)
    else:
        unit = 1.0 if servo.linear else 2.0 * math.pi
        counts = unit / loop.position_quantum_rad if loop.position_quantum_rad else 0.0
        template = Truth(inertia_kg_m2=servo.priors.inertia_kg_m2, viscous_nm_s_rad=0.0, coulomb_nm=0.0, torque_bandwidth_hz=loop.torque_bandwidth_hz,
                         velocity_filter_hz=loop.velocity_filter_hz, encoder_counts_per_output_rev=counts, measurement_delay_s=loop.delay_s,
                         velocity_noise_rad_s=loop.velocity_noise_rad_s, loop_hz=loop.loop_hz, linear=servo.linear)
    plant = from_model(servo, servo.priors, template=template)

    def twin(_identified: Any) -> Any:
        # WHY the identified model is ignored (contract §5): the model is calibrated and read-only; what the logs say is drift only
        return plant

    return twin


def propose(servo: Any, deployed_gains: Any, logs: Sequence[Any], twin: Callable[[Any], Any], objective: Any, *, feedforward: Any) -> Any:
    """A checked, small kp/kd proposal for a deployed joint from its own logs: pidtuna `finetune.fine_tune`, nothing added."""
    from pidtuna.finetune import fine_tune  # noqa: PLC0415

    return fine_tune(servo.with_gains(deployed_gains), deployed_gains, list(logs), twin, objective, feedforward=feedforward,
                     commissioning=servo.priors)


def proposal_entry(proposal: Any) -> dict[str, Any]:
    """The report's `proposal` and the memory a pending canary needs to be judged later (contract §4)."""
    return finite({"proposed": gains_dict(proposal.proposed), "deployed": gains_dict(proposal.deployed),
                   "predicted_ratio": proposal.predicted_gain, "fidelity": proposal.fidelity, "changes": bool(proposal.changes),
                   "notes": list(proposal.notes), "logged": score_dict(proposal.logged), "twin_deployed": score_dict(proposal.twin_deployed),
                   "twin_proposed": score_dict(proposal.twin_proposed)})


def canary_of(servo: Any, entry: Mapping[str, Any]) -> Any:
    """The pidtuna Proposal a pending canary stands for, rebuilt from memory, so `Proposal.canary` judges it exactly as pidtuna does."""
    from pidtuna.finetune import Proposal  # noqa: PLC0415

    deployed = gains_from(entry["deployed"])
    return Proposal(servo=servo.with_gains(deployed), deployed=deployed, proposed=gains_from(entry["proposed"]),
                    logged=score_from(entry["logged"]), twin_deployed=score_from(entry["twin_deployed"]),
                    twin_proposed=score_from(entry["twin_proposed"]), model=servo.priors, drift={},
                    fidelity=math.nan if entry.get("fidelity") is None else float(entry["fidelity"]))


def save_logs(folder: str | Path, logs: Mapping[str, Sequence[Any]]) -> Path:
    """Write {joint: [pidtuna Trace]} as a TuningLog folder the deployed leaves read (`pid_deployment_logs`)."""
    from pidtuna import TuningLog  # noqa: PLC0415

    record = TuningLog()
    for joint, traces in logs.items():
        traces = list(traces)
        record.record(LOGS_STAGE, joint, LOGS_KIND, f"{len(traces)} deployment traces", traces=traces)
    return record.save(Path(folder))


def load_logs(folder: str | Path) -> dict[str, list[Any]]:
    """{joint: [pidtuna Trace]} from a `save_logs` folder."""
    from pidtuna import TuningLog  # noqa: PLC0415

    record = TuningLog.load(Path(folder))
    out: dict[str, list[Any]] = {}
    for event in record.find(stage=LOGS_STAGE, kind=LOGS_KIND):
        out.setdefault(event.joint, []).extend(record.traces_of(event))
    return out


__all__ = ["canary_of", "load_logs", "propose", "proposal_entry", "save_logs", "twin_of"]
