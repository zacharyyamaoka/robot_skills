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
from .memory import finite, gains_dict, score_dict
from .plant import Hold, RobotPlant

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


def tune_bench(robot: Any, targets: Mapping[str, Any], *, objective: Any, compare_feedforward: bool = True, ff_only: Any = None,
               joints: Any = None, log_root: str | Path) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], list[str]]:
    """Tune every joint in scope on the robot. Returns (pid_tuned entries, report entries, notes); writes no board and no memory."""
    from pidtuna import tune  # noqa: PLC0415

    scope = joints_in_scope(targets, robot, joints)
    if not scope:
        raise ValueError("no joint of the targets file is driven by this robot: nothing to tune")
    with_ff_only = ff_only_scored(robot, ff_only) if compare_feedforward else False
    found = boards.read_board_gains(robot, scope)
    state = robot.joints.read()
    start = {name: float(state.position[index]) for index, name in enumerate(state.name)}
    tuned_gains: dict[str, Any] = {}
    tuned: dict[str, dict[str, Any]] = {}
    report: dict[str, dict[str, Any]] = {}
    notes: list[str] = []
    backend = getattr(robot.joints, "backend_name", "joints")
    kind = "simulated" if boards.simulated(robot) else "real"
    for joint in scope:
        # WHY the board's gains, not the file's (contract §2): the as-found gains are what the joint runs now
        servo = targets[joint].with_gains(found[joint])
        seed = seed_of(servo, objective)
        plant = RobotPlant(robot, servo, holds=holds_for(joint, targets, robot, tuned_gains, start))
        ff_fb = tune(servo, plant, objective, feedforward=servo.feedforward, seed=seed, oracle=False)
        gains = ff_fb.gains[joint]
        log_dir = ff_fb.log.save(Path(log_root) / joint / "ff_fb")
        fb_gains, comparison = None, None
        if compare_feedforward:
            fb = tune(servo, plant, objective, feedforward=None, seed=seed, oracle=False)
            fb_gains = fb.gains[joint]
            fb.log.save(Path(log_root) / joint / "fb_only")
            comparison = compare(plant, servo, objective, gains, fb_gains, ff_only=with_ff_only)
        changes, stale, stale_terms = model_drift(servo.priors, ff_fb.models.get(joint))
        source = f"bench: {plant.commands} commands over {plant.runs} tapes on {backend} ({kind})"
        integrating = found[joint].integrates
        tuned[joint] = {"kp": float(gains.kp), "kd": float(gains.kd), "ki": 0.0, "ilimit": 0.0 if integrating else None,
                        "data_source": source, "document": _document(ff_fb, servo, gains)}
        tuned_gains[joint] = gains
        report[joint] = {"as_found": gains_dict(found[joint]), "seed": gains_dict(seed), "deployed": gains_dict(gains),
                         "before": score_dict(ff_fb.before.get(joint)), "after": score_dict(ff_fb.after.get(joint)),
                         "held_out_tapes": held_out_names(servo), "log_dir": str(log_dir), "comparison": comparison,
                         "model_stale": stale, "drift": {"terms": changes, "outside_95": stale_terms}, "proposal": None, "canary": None,
                         "commands": plant.commands, "tune_notes": list(ff_fb.notes)}
        notes += [f"{joint}: {note}" for note in ff_fb.notes]
    return tuned, report, notes


def held_out_names(servo: Any) -> list[str]:
    from pidtuna import tapes as tape_math  # noqa: PLC0415

    return [tape.name for tape in tape_math.evaluation(servo, seed=TUNE_HELD_OUT_SEED)]


__all__ = ["COMPARISON_SEED", "REFERENCE", "compare", "comparison_tapes", "ff_only_scored", "held_out_names", "holds_for",
           "joints_in_scope", "model_drift", "seed_of", "tune_bench"]
