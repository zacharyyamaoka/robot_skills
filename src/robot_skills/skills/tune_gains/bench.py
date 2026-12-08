"""The bench stage: per joint, the analytic seed from the GIVEN model, then pidtuna's `tune` on trajectories the robot plays.

    tuned, joints = tune_bench(robot, targets, objective=Objective(), compare_feedforward=True, ff_only=None, log_root=folder)

Per joint (in the targets file's order):

1. as found   the board's kp and kd, read back (never the file's).
2. seed       `pidtuna.analytic.analytic_controller(priors, loop, objective)[0]`: the model's closed form, the tune's first candidate.
3. FF+FB      `pidtuna.tune(servo, RobotPlant(robot, servo), objective, feedforward=servo.feedforward, seed=seed)`: these gains deploy.
4. FB only    the same with `feedforward=None` (when `compare_feedforward`).
5. compare    FF+FB, FB only and FF only (kp = kd = 0, feed-forward on; on a simulated backend only) on the SAME held-out tapes, each
              against one common reference: the as-found gains with no feed-forward.

WHY this order (Zach, 2026-12-02: "start from the model, compute the analytic seed, then tune on trajectories"; "it does the best it
can with whatever feed-forward is running, so FF only / FB only / FF+FB can be compared"). WHY the given model is never written: the
tune identifies J and b only to map its bandwidth to gains; what it identified is reported as drift and nothing else (contract §1).
WHY PD only: pidtuna returns kp and kd with ki 0 (in the board's spelling, ilimit 0 on a board whose ki is set); nothing here adds an
integrator.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from . import board as boards
from .memory import finite, gains_dict, objective_dict, score_dict
from .plant import Hold, RobotPlant
from .targets import KEEP_GATE_DEFAULT

# WHY 2: the tuner chooses on seed 0 and verifies on seed 1 (pidtuna tune: held_out_seed=1); the comparison uses tapes it never saw
COMPARISON_SEED = 2
TUNE_HELD_OUT_SEED = 1
REFERENCE = "as found, no feed-forward"


def joints_in_scope(targets: Mapping[str, Any], robot: Any = None, wanted: Any = None) -> list[str]:
    """The joints a run covers: the targets file's, in its order, that the robot drives (when there is one), and `wanted` if given."""
    names = list(targets)
    if robot is not None and getattr(robot, "joints", None) is not None:
        driven = set(robot.joints.joint_names)
        names = [name for name in names if name in driven]
    if wanted is not None:
        wanted = [wanted] if isinstance(wanted, str) else list(wanted)
        unknown = sorted(set(wanted) - set(targets))
        if unknown:
            raise ValueError(f"pid_joints {unknown} are not in the targets file ({sorted(targets)})")
        names = [name for name in names if name in wanted]
    return names


def ff_only_scored(robot: Any, ff_only: Any) -> bool:
    """Whether FF only (kp = kd = 0) is played: on a simulated backend unless `ff_only` is False; never on a real one.

    WHY never on a real board (contract §7): with no feedback the joint is held by nothing but its friction; `ff_only=True` there
    raises `FeedforwardOnlyRefused` before anything moves."""
    if ff_only is True and not boards.simulated(robot):
        raise boards.FeedforwardOnlyRefused("FF only (kp = kd = 0) runs on a simulated backend only; nothing moved")
    return boards.simulated(robot) if ff_only is None else bool(ff_only)


def seed_of(servo: Any, objective: Any) -> Any:
    """The analytic seed of the GIVEN model and stated loop (contract §3: the tune's first candidate)."""
    from pidtuna.analytic import LoopModel, analytic_controller  # noqa: PLC0415

    if servo.priors is None:
        raise ValueError(f"{servo.name}: the targets file states no model (priors): there is no analytic seed to start from")
    seed, _ = analytic_controller(servo.priors, servo.loop if servo.loop is not None else LoopModel(), objective)
    return seed


def holds_for(joint: str, targets: Mapping[str, Any], robot: Any, tuned: Mapping[str, Any], start: Mapping[str, float]) -> dict[str, Hold]:
    """Where every other joint waits while `joint` plays: its origin (a joint the file does not name: where it was at the start), its
    feed-forward at rest, and the gains tuned for it earlier in this run (else its board's own)."""
    holds = {}
    for name in robot.joints.joint_names:
        if name == joint:
            continue
        servo = targets.get(name)
        if servo is None:
            holds[name] = Hold(origin=float(start[name]))
            continue
        origin = servo.envelope.origin_rad or 0.0
        gains = tuned.get(name)
        holds[name] = Hold(origin=origin, feedforward_nm=float(servo.feedforward.torque(origin, 0.0, 0.0)), max_effort=servo.torque_cap_nm,
                           kp=None if gains is None else gains.kp, kd=None if gains is None else gains.kd)
    return holds


def model_drift(given: Any, identified: Any) -> tuple[dict[str, float | None], bool, list[str]]:
    """How the model identified from motion differs from the given one: (drift per term, stale, the terms whose 95 % interval excludes
    the given value). Reported only: nothing here writes a model (contract §1)."""
    from pidtuna.identify import drift  # noqa: PLC0415

    if given is None or identified is None or not str(identified.source).startswith("identified"):
        return {}, False, []
    changes = finite(drift(given, identified))
    terms = [name for name, (low, high) in dict(identified.ci95).items()
             if hasattr(given, name) and not (low <= getattr(given, name) <= high)]
    return changes, bool(terms), terms


def _no_feedforward(servo: Any) -> Any:
    from pidtuna import Feedforward  # noqa: PLC0415

    return Feedforward(linear=servo.linear)


def comparison_tapes(servo: Any) -> list:
    from pidtuna import tapes as tape_math  # noqa: PLC0415

    return [tape_math.within_torque(tape, servo, servo.priors) for tape in tape_math.evaluation(servo, seed=COMPARISON_SEED)]


def compare(plant: Any, servo: Any, objective: Any, ff_fb: Any, fb_only: Any, *, ff_only: bool) -> dict[str, Any]:
    """FF+FB, FB only and FF only on the same held-out tapes, plus the common reference (contract §7), each cost against it."""
    from pidtuna import Gains  # noqa: PLC0415
    from pidtuna.tune import cost, evaluate  # noqa: PLC0415
    from pidtuna.types import Controller  # noqa: PLC0415

    tapes = comparison_tapes(servo)
    none = _no_feedforward(servo)
    controllers = {"reference": Controller(servo.gains, none, label=REFERENCE), "ff_fb": Controller(ff_fb, servo.feedforward, label="FF+FB"),
                   "fb_only": Controller(fb_only, none, label="FB only")}
    if ff_only:
        controllers["ff_only"] = Controller(Gains(kp=0.0, kd=0.0), servo.feedforward, label="FF only")
    results = dict(zip(controllers, (result for result, _ in evaluate(plant, list(controllers.values()), tapes, objective.repeats))))
    reference = results["reference"]
    costs = {name: cost(result, reference, objective) / cost(reference, reference, objective) for name, result in results.items() if name != "reference"}
    return {"tapes": [tape.name for tape in tapes], "reference": REFERENCE, "reference_score": score_dict(reference),
            "ff_only": score_dict(results.get("ff_only")), "fb_only": score_dict(results["fb_only"]), "ff_fb": score_dict(results["ff_fb"]),
            "fb_only_gains": gains_dict(fb_only), "ff_fb_gains": gains_dict(ff_fb), "cost_vs_reference": finite(costs),
            "repeats": objective.repeats}


def _document(tuning: Any, servo: Any, gains: Any) -> dict[str, Any]:
    """The joint's gains document for the ledger (pidtuna `config.joint_document`), its gains written exactly (the document rounds)."""
    from pidtuna import config  # noqa: PLC0415

    document = config.joint_document(tuning, servo)
    document["tuned"], document["as_found"] = config.gains_dict(gains), config.gains_dict(servo.gains)
    return finite(document)


def as_found_gates(servo: Any, gains: Any, objective: Any) -> dict[str, Any]:
    """The as-found controller's own stability gates, the two every candidate must pass (contract §9's A1 gates; pidtuna's oracle
    rules "damping floor/ceiling" and "gain margin"), judged on the GIVEN model (`servo.priors`) and the stated loop (`servo.loop`), the
    way pidtuna judges a candidate before it plays: {damping, gain_margin, band, min_gain_margin, passes, failing}.

    WHY reported, never acted on (coordinator, 2026-12-02; the keep-vs-replace policy is Zach's call, coupled to contract §12): a keep
    (R3) changes nothing on the board, so when the as-found itself fails these gates the report must say the robot runs a controller no
    candidate would have been allowed to be. The loop model is PD: an as-found integral is not in it."""
    from pidtuna.analytic import deadband_margin, gain_margin  # noqa: PLC0415
    from pidtuna.gains import bandwidth_of  # noqa: PLC0415

    model, loop = servo.priors, servo.loop
    low, high = objective.damping_band
    _, damping = bandwidth_of(gains, model)
    margin = None if loop is None else gain_margin(model.inertia_kg_m2, model.viscous_nm_s_rad, gains, loop, model.stiffness_nm_rad)
    # contract §11 R5: inside the gears' backlash the board drives the rotor alone (inf when the loop states no rotor friction / backlash)
    deadband = None if loop is None else deadband_margin(gains, loop)
    failing = []
    if not low - 1e-6 <= damping:
        failing.append("damping floor")
    if not damping <= high + 1e-6:
        failing.append("damping ceiling")
    if margin is not None and margin < objective.gain_margin:
        failing.append("gain margin")
    if deadband is not None and deadband < 1.0:
        failing.append("dead band")
    return finite({"damping": damping, "gain_margin": margin, "deadband_margin": deadband, "band": [low, high], "min_gain_margin": objective.gain_margin,
                   "passes": not failing, "failing": failing, "judged_on": "the given model (targets priors) and the stated loop; PD terms only",
                   "gain_margin_judged": margin is not None})


def kept_failing_note(joint: str, gates: Mapping[str, Any], objective: Any) -> str | None:
    """The plain words for a keep whose as-found fails its own gates (None when it passes)."""
    if gates["passes"]:
        return None
    low, high = gates["band"]
    reasons = []
    if "damping floor" in gates["failing"]:
        reasons.append(f"the damping band (zeta {gates['damping']:.2f} < {low:.2f})")
    if "damping ceiling" in gates["failing"]:
        reasons.append(f"the damping band (zeta {gates['damping']:.2f} > {high:.2f})")
    if "gain margin" in gates["failing"]:
        reasons.append(f"the gain margin ({gates['gain_margin']:.2f} < {gates['min_gain_margin']:.2f})")
    if "dead band" in gates["failing"]:
        reasons.append(f"the dead band bound ({gates['deadband_margin']:.2f} < 1)")
    return (f"{joint}: kept as found although it fails {' and '.join(reasons)}: no gated candidate beat it by "
            f"{100 * objective.min_improvement:.0f} %")


GATE_FAILURES = {"gain margin": ("gain margin",), "dead band": ("dead band",), "damping band": ("damping floor", "damping ceiling")}


def unsafe_bounds(gates: Mapping[str, Any], keep_gate: Any) -> list[str]:
    """Contract §11 R5: the keep-gate bounds (the joint's `keep_gate`, default gain margin + dead band) the as-found fails; [] = it may
    be kept. WHY the damping band only where a joint opts in: A11's frozen as-found runs at damping 0.16 and its ruler requires a keep."""
    return [bound for bound in keep_gate if any(name in gates["failing"] for name in GATE_FAILURES[bound])]


def joint_objective(objective: Any, policy: Mapping[str, Any] | None) -> Any:
    """The run's objective with the joint's own fields over it (contract §11 R6: the targets entry's `objective`)."""
    stated = (policy or {}).get("objective") or {}
    if not stated:
        return objective
    from .memory import objective_dict, objective_of  # noqa: PLC0415

    return objective_of({**objective_dict(objective), **dict(stated)})


def as_found_won(tuning: Any, joint: str) -> bool:
    """Whether the board AS FOUND won the held-out comparison (contract §11 R3 and its clarification): pidtuna kept the as-found gains
    and the controller it delivered did not itself pass the held-out gate. WHY not pidtuna's `kept_as_found` alone: pidtuna also sets it
    when its integral-off fallback (the as-found kp and kd, PD) beat the integrating as-found; that is a PD the board does not run yet, a
    write. When nothing passed, pidtuna hands back that fallback anyway; then the board as found is what won, and nothing is written."""
    if not tuning.verdicts.get(joint, {}).get("kept_as_found"):
        return False
    delivered = tuning.gains[joint]
    finals = [event for event in tuning.log.find(stage="verify", kind="final", joint=joint) if event.gains == delivered]
    return not any(not event.gates.get("rejected") and event.gates.get("beats_as_found") for event in finals)


KEPT_TUNER_LABEL = "tuner, about its PD candidate (rejected; the board was kept as found, integral included, nothing written)"


def tuner_notes(notes: Any, *, kept: bool) -> list[str]:
    """pidtuna's own tune notes, labelled as the tuner's view of the PD it would output.

    WHY (CAN 11 dress rehearsal, 2026-12-02): on a keep the board stays as found, integral included, yet pidtuna's fallback note said
    the as-found kp and kd "come back with the integrator off (ilimit 0)" - true of its rejected PD candidate, false of the board
    (read back ilimit 1.0). A report never describes a rejected candidate as the controller left on the board."""
    label = KEPT_TUNER_LABEL if kept else "tuner"
    return [f"{label}: {note}" for note in notes]


def tune_bench(robot: Any, targets: Mapping[str, Any], *, objective: Any, compare_feedforward: bool = True, ff_only: Any = None,
               joints: Any = None, log_root: str | Path, scales: Mapping[str, Any] | None = None,
               allow_board_write: bool = False, policies: Mapping[str, Mapping[str, Any]] | None = None
               ) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], list[str]]:
    """Tune every joint in scope on the robot. Returns (pid_tuned entries, report entries, notes); writes no gain and no memory.

    Gains are EFFECTIVE throughout (what the joint runs: stored x `scales`, contract §11 R4). The board's integral is switched per
    candidate while the tapes play (R2) and put back as found before this returns, whatever happened."""
    from pidtuna import tune  # noqa: PLC0415

    scope = joints_in_scope(targets, robot, joints)
    if not scope:
        raise ValueError("no joint of the targets file is driven by this robot: nothing to tune")
    with_ff_only = ff_only_scored(robot, ff_only) if compare_feedforward else False
    found = boards.read_board_gains(robot, scope, scale=scales)
    for joint in scope:
        if found[joint].integrates and any(boards.integral_settings(robot, joint)):
            # R2: the per-candidate integral toggle is a board write; on a real board it needs the flag, refused before any motion
            boards.check_write_allowed(robot, allow_board_write, f"switching {joint}'s integral per candidate (R2)")
    state = robot.joints.read()
    start = {name: float(state.position[index]) for index, name in enumerate(state.name)}
    feedforward = {name: servo.feedforward for name, servo in targets.items()}
    tuned_gains: dict[str, Any] = {}
    tuned: dict[str, dict[str, Any]] = {}
    report: dict[str, dict[str, Any]] = {}
    notes: list[str] = []
    backend = getattr(robot.joints, "backend_name", "joints")
    kind = "simulated" if boards.simulated(robot) else "real"
    for joint in scope:
        # WHY the board's gains, not the file's (contract §2): the as-found gains are what the joint runs now
        policy = (policies or {}).get(joint) or {}
        objective_here = joint_objective(objective, policy)
        servo = targets[joint].with_gains(found[joint])
        seed = seed_of(servo, objective_here)
        gates = as_found_gates(servo, found[joint], objective_here)
        unsafe = unsafe_bounds(gates, policy.get("keep_gate") or KEEP_GATE_DEFAULT)
        # contract §11 R5: an as-found that fails the keep gate is no reference to keep: the tune is referenced to the analytic seed
        # (it passes every bound by construction) and whatever it delivers is written, the seed itself when nothing beats it
        reference = servo.with_gains(seed) if unsafe else servo
        plant = RobotPlant(robot, reference, holds=holds_for(joint, targets, robot, tuned_gains, start), found=found[joint],
                           allow_board_write=allow_board_write, feedforward=feedforward)
        try:
            ff_fb = tune(reference, plant, objective_here, feedforward=servo.feedforward, seed=seed, oracle=False)
            won = as_found_won(ff_fb, joint)
            kept = won and not unsafe
            # R3: a keep is the board as found, integral included; anything else is the PD the tune scored (integral off)
            gains = found[joint] if kept else (seed if won else ff_fb.gains[joint])
            before = ff_fb.before.get(joint)
            after = before if won else ff_fb.after.get(joint)  # WHY: when the reference won, it runs; its own score is the after
            log_dir = ff_fb.log.save(Path(log_root) / joint / "ff_fb")
            fb_gains, comparison = None, None
            if compare_feedforward:
                fb = tune(reference, plant, objective_here, feedforward=None, seed=seed, oracle=False)
                fb_gains = (seed if unsafe else found[joint]) if as_found_won(fb, joint) else fb.gains[joint]
                fb.log.save(Path(log_root) / joint / "fb_only")
                comparison = compare(plant, servo, objective_here, gains, fb_gains, ff_only=with_ff_only)
        finally:
            plant.restore_integral()
        changes, stale, stale_terms = model_drift(servo.priors, ff_fb.models.get(joint))
        source = f"bench: {plant.commands} commands over {plant.runs} tapes on {backend} ({kind})"
        if unsafe:
            source += f"; as_found_unsafe: {', '.join(unsafe)}"
        if kept:
            # memory records the controller the board RUNS (§11): the as-found kp, kd, ki and ilimit
            entry = {"kp": float(gains.kp), "kd": float(gains.kd), "ki": float(gains.ki), "ilimit": gains.ilimit, "kept_as_found": True}
            notes.append(f"{joint}: the board as found won the held-out comparison: kept, nothing written")
            failing = kept_failing_note(joint, gates, objective_here)
            if failing:
                notes.append(failing)
        else:
            # a written PD runs with no integral: ki 0, and ilimit 0 on a board that has an integral (§1, §11)
            integral = any(boards.integral_settings(robot, joint))
            entry = {"kp": float(gains.kp), "kd": float(gains.kd), "ki": 0.0, "ilimit": 0.0 if integral else None, "kept_as_found": False}
            if unsafe:
                entry["as_found_unsafe"] = ", ".join(unsafe)
                number = lambda value: float(value) if isinstance(value, (int, float)) else float("nan")  # noqa: E731
                measured = (f"dead band margin {number(gates.get('deadband_margin')):.2f}, gain margin {number(gates.get('gain_margin')):.2f}, "
                            f"damping {gates['damping']:.2f} in band {gates['band'][0]:g}-{gates['band'][1]:g}")
                notes.append(f"{joint}: the board as found fails the keep gate on {', '.join(unsafe)} ({measured}), so it is not kept (contract "
                             f"§11 R5): the tune was referenced to the analytic seed and its result is written "
                             f"({'the seed itself' if won else 'a tuned candidate'})")
        entry.update(data_source=source, document={**_document(ff_fb, servo, gains), "kept_as_found": kept})
        tuned[joint] = entry
        tuned_gains[joint] = gains
        report[joint] = {"as_found": gains_dict(found[joint]), "as_found_integral": {"ki": found[joint].ki, "ilimit": found[joint].ilimit},
                         "as_found_gates": gates, "as_found_unsafe": ", ".join(unsafe) or None, "keep_gate": list(policy.get("keep_gate") or KEEP_GATE_DEFAULT),
                         "objective": objective_dict(objective_here), "seed": gains_dict(seed), "deployed": gains_dict(gains), "kept_as_found": kept,
                         "before": score_dict(before), "after": score_dict(after),
                         "held_out_tapes": held_out_names(servo), "log_dir": str(log_dir), "comparison": comparison,
                         "model_stale": stale, "drift": {"terms": changes, "outside_95": stale_terms}, "proposal": None, "canary": None,
                         "commands": plant.commands, "aborts": plant.aborts, "tune_notes": tuner_notes(ff_fb.notes, kept=kept)}
        notes += [f"{joint}: {note}" for note in tuner_notes(ff_fb.notes, kept=kept)]
    return tuned, report, notes


def held_out_names(servo: Any) -> list[str]:
    from pidtuna import tapes as tape_math  # noqa: PLC0415

    return [tape.name for tape in tape_math.evaluation(servo, seed=TUNE_HELD_OUT_SEED)]


__all__ = ["COMPARISON_SEED", "REFERENCE", "as_found_gates", "as_found_won", "compare", "comparison_tapes", "ff_only_scored", "held_out_names", "holds_for", "kept_failing_note",
           "joints_in_scope", "model_drift", "seed_of", "tune_bench"]
