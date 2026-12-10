"""Bring a 1-DOF pendulum unit (the CAN 11 pendulum) up to READY: the CommissionPendulum behaviour tree and the steps it runs.

    from robot_skills.tasks.commission import commission
    out = commission(unit)          # {"ready": bool, "reason": str, "actions": [the action leaves that ran, in order]}

The tree (tasks/trees/CommissionPendulum.xml, on robot_bt's stock BehaviorTree.CPP engine), each step skipping itself when its
record is fresh:

    CheckComms -> CheckConfig -> (IsUnitHomed or HomePendulum) -> CalibratePendulum: (IsUnitCalibrated or IdentifyPendulum, VerifyPendulum)

`unit` is the door to one unit, duck-typed (commissioning_agent's ruler v2 `Robot` is one; examples/commission_pendulum_twin.py
`TwinPendulum` is another): `hardware` (`read()`, `write(command)`, `period_s`, `joint_names`), `read()`, `run(plan)` (plays a
robot_msgs JointCommandSequence), `description` (`joint`, `params`: the nominal parameter set, `standard_gravity_m_s2`),
`unit`, `description_hash`, `calibration_folder`, `boot_id`, `now()`, and optionally `plant_s` and `max_calibration_age`.

What a bring-up leaves behind is sim2real PEP 0002's per-unit records, written and read only through `sim2real.unit_record`:
a HomedRecord (the joint's zero for this boot) and a CalibrationRecord (gravity moment, Coulomb and viscous friction).

WHY the steps skip on records and not on blackboard flags (Milestone 2, 2026-12-10): the records outlive the process, so a warm
restart of the bring-up reads them and moves nothing, and a board reboot (a new boot id) makes only the homed record stale.
WHY the zero is never defined on the board: the zero lives in the homed record (`joint = sign x board + zero`), so the board's
frame means the same thing before and after a bring-up (PEP 0002; ruler v2's door refuses a define).
WHY Verify runs only after a calibration: it checks the fitted values in use; a re-home on a reboot changes no value.
"""

from __future__ import annotations

import math
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

TREES = Path(__file__).resolve().parents[1]  # robot_skills' layered tree folder (skills/ tasks/ missions/)
TREE = "CommissionPendulum"

# WHY 2.0 deg and not the skill's 0.5 deg default (CAN 11 twin of record with hidden values, 2026-12-10): the releases' swing
# model drifts from the truth as friction and damping drop, always the same way, while the sweep stays right to 0.0001 deg.
# Measured disagreements: +0.62 deg (Coulomb -34 %), +0.81 deg (Coulomb -40 %, viscous -60 %, start -30 deg), +1.37 deg
# (ruler v2 held-out copy: Coulomb -39 %, viscous -57 %), which a 1.0 deg gate refused as a bad homing. The price: a
# torque-sensing offset is refused from about 0.21 N.m (a 0.3 N.m offset homes 2.82 deg off, docs/homing-proof.md), not from
# about 0.05 N.m. The fix that keeps both is a release model that knows the friction (robot_msgs zero_crossing.release_zero).
HOME_AGREE_DEG = 2.0


# ------------------------------------------------------------------------------------------------ the driver


class PendulumBringUp:
    """What the tree's leaves are handed as `params["robot"]`: the unit's door, plus the log of the actions that ran.

    `home()`, `calibrate()` and `execute_joint_trajectory()` are robot_bt's driver protocol (robot_bt.robot); the commission
    tree's own leaves call `home_unit` / `identify_unit` / `verify_unit` on `door` instead."""

    def __init__(self, door: Any):
        self.door = door
        self.actions: list[str] = []
        self.last_error = ""
        self.why: list[str] = []   # every check that said no, in order: why each action ran
        self.identified: dict[str, float] | None = None   # IdentifyPendulum's values, recorded once VerifyPendulum passes

    def clock_s(self) -> float:
        return float(getattr(self.door, "plant_s", 0.0) or 0.0)

    def home(self) -> bool:
        return home_unit(self.door)[0]

    def calibrate(self) -> bool:
        return identify_unit(self.door)[0]

    def execute_joint_trajectory(self, name: str, time_factor: float = 1.0) -> bool:
        return False   # a bring-up plays no named trajectories


def commission(door: Any, *, repo: str | Path | None = None, tree: str = TREE, engine: str | None = None,
               trace: str | Path | None = None) -> dict:
    """Tick the bring-up tree on `door` to the end. Ready only when the tree succeeds."""
    from robot_bt.run import BehaviorTree  # noqa: PLC0415

    driver = PendulumBringUp(door)
    bt = BehaviorTree(TREES if repo is None else repo, tree, robot=driver, trace=trace, engine=engine)
    bt.run_until_done()
    ready = bt.result == "SUCCESS"
    because = f" ({'; '.join(driver.why)})" if driver.why else ""
    reason = ("ready: " + (", ".join(driver.actions) + " ran" + because if driver.actions else "every record fresh, nothing to do")
              if ready else f"not ready: {driver.last_error or bt.result}{because}")
    return {"ready": ready, "reason": reason, "actions": list(driver.actions)}


# ------------------------------------------------------------------------------------------------ records


def _u():
    from sim2real import unit_record  # noqa: PLC0415

    return unit_record


def joint_of(door: Any) -> str:
    return str(door.description["joint"])


def nominal_of(door: Any) -> dict[str, float]:
    return dict(door.description["params"])


def standard_gravity(door: Any) -> float:
    return float(door.description.get("standard_gravity_m_s2", 9.80665))


def unit_state(door: Any):
    """The unit's records as sim2real's one reader judges them now (this unit, description, boot and time)."""
    return _u().read_state(door.calibration_folder, door.unit, door.description_hash, now=door.now(), boot_id_now=door.boot_id,
                           max_calibration_age=getattr(door, "max_calibration_age", None))


def _stamp(door: Any) -> str:
    return door.now().strftime("%Y-%m-%dT%H:%M:%SZ")


def _run_id(kind: str, door: Any) -> str:
    return f"commission-{kind}-{door.now().strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"


def _frame(door: Any) -> tuple[float, float]:
    """(zero offset, joint sign) of the fresh homed record, over the description's sign."""
    u = _u()
    state = unit_state(door)
    if not state.homed:
        raise LookupError(f"no fresh homed record: {state.homing.reason}")
    params = state.params(nominal_of(door))
    joint = joint_of(door)
    return float(params[u.key(joint, u.ENCODER_ZERO_OFFSET)]), float(params.get(u.key(joint, u.JOINT_SIGN), 1.0))


def _joint_angle(door: Any, zero: float, sign: float) -> float:
    state = door.read()
    return sign * float(state.position[list(state.name).index(joint_of(door))]) + zero


# ------------------------------------------------------------------------------------------------ the checks (no motion)


def check_comms(door: Any) -> tuple[bool, str]:
    """One reply from the board: this joint, with a finite position, speed and torque. Reads only; never commands.
    WHY a thin check of its own: robot_diagnostics has no one-reply comms check (its sample-rate check needs a stream,
    and a read that moves nothing advances no plant clock)."""
    joint = joint_of(door)
    try:
        state = door.hardware.read()
    except Exception as error:  # noqa: BLE001  (any failure to read is "no comms", named)
        return False, f"CheckComms: no reply from the board ({type(error).__name__}: {error})"
    names = list(getattr(state, "name", None) or ())
    if joint not in names:
        return False, f"CheckComms: the reply names {names}, not {joint!r}"
    i = names.index(joint)
    for field in ("position", "velocity", "effort"):
        values = getattr(state, field, None)
        value = float(values[i]) if values is not None and len(values) > i else math.nan
        if not math.isfinite(value):
            return False, f"CheckComms: the reply's {field} is {value!r}"
    return True, "CheckComms: the board answers"


def check_config(door: Any) -> tuple[bool, str]:
    """What the hardware reports against the description of record, with robot_diagnostics' stock agreement check (mode
    "mismatches", none allowed): the joint names, the reply's joint, a positive control period and a stated effort cap."""
    from robot_diagnostics import FAIL, Limits, evaluate  # noqa: PLC0415
    from robot_diagnostics.stock.truthfulness import AgreementConfig, Pair  # noqa: PLC0415

    joint = joint_of(door)
    state = door.hardware.read()
    period = float(getattr(door.hardware, "period_s", math.nan))
    pairs = [Pair(tuple(door.hardware.joint_names), (joint,), "joint_names"),
             Pair(tuple(getattr(state, "name", ()) or ()), (joint,), "reply_joint"),
             Pair(math.isfinite(period) and period > 0.0, True, "period_positive"),
             Pair(_u().key(joint, _u().GRAVITY_MOMENT) in door.description.get("params", {}), True, "gravity_in_description")]
    result = evaluate("stock.agreement", AgreementConfig(mode="mismatches", limits=Limits.at_most(0)), pairs, subject=joint)
    if result.verdict == FAIL or (result.value or 0) > 0:
        return False, f"CheckConfig: {result.message}"
    return True, f"CheckConfig: {result.message}"


# ------------------------------------------------------------------------------------------------ the steps


def home_unit(door: Any) -> tuple[bool, str]:
    """Find the joint's bottom with robot_skills' HomePendulumBottom (no define), and write it as a HomedRecord for this boot:
    `zero_offset = -bottom` (the bottom reads joint angle 0), `zero_generation` one more than the last record's."""
    from robot_skills.skills.home.pendulum import HomePendulumBottom  # noqa: PLC0415

    u = _u()
    joint = joint_of(door)
    config = SimpleNamespace(name=f"{door.description.get('robot', 'pendulum')}", joints=SimpleNamespace(names=(joint,)))
    skill = HomePendulumBottom(bottom_reads_rad=None, agree_deg=HOME_AGREE_DEG)
    run = door.run(skill(None, config, None))
    result = getattr(run, "result", None)
    zeros = dict(getattr(result, "zeros", None) or {})
    if getattr(run, "status", None) != "done" or joint not in zeros:
        return False, f"HomePendulum: the homing ended {getattr(run, 'status', None)}: {getattr(result, 'reason', '')}"
    report = zeros[joint]
    if getattr(report, "refused", "") or not math.isfinite(float(report.zero)):
        return False, f"HomePendulum: the homing refused: {report.refused}"
    last = u.load_latest(door.calibration_folder, u.HomedRecord).record
    generation = (last.zero_generation + 1) if last is not None and last.unit == door.unit else 1
    # the spread is how far the releases' bottom sat from the sweep's: how well the zero repeated, never its error
    spread = abs(float(getattr(report, "disagreement", math.nan)))
    record = u.HomedRecord(
        unit=door.unit, description_hash=door.description_hash, boot_id=door.boot_id, zero_generation=generation,
        homed_utc=_stamp(door),
        joints=(u.HomedJoint(joint, -float(report.zero), spread if math.isfinite(spread) else 0.0,
                             "HomePendulumBottom: the zero of the mean of a slow up and down sweep, cross-checked by releases", 1),),
        source_run=_run_id("home", door))
    u.write(door.calibration_folder, record)
    return True, f"HomePendulum: bottom at {math.degrees(float(report.zero)):+.3f} deg on the board, zero generation {generation}"


def fit_pendulum(legs, standard_gravity_m_s2: float) -> dict[str, float]:
    """Gravity moment (kg.m), Coulomb (N.m) and viscous (N.m.s/rad) friction from the sweep legs, with sim2real's bench
    feed-forward estimator (sim2real.fit.feedforward): one regressor column, sin(joint angle), plus Coulomb and viscous.
    Each pass (one speed, out and back) is one run; each row carries its leg's mean speed (pendulum.sweep_legs' WHY)."""
    import numpy as np  # noqa: PLC0415
    from robot_msgs.trajectory import JointTrajectory  # noqa: PLC0415
    from sim2real.fit import feedforward  # noqa: PLC0415

    measured = {}
    for index in sorted({leg.pass_index for leg in legs}):
        mine = [leg for leg in legs if leg.pass_index == index]
        t = np.concatenate([np.asarray(leg.t_s) for leg in mine])
        order = np.argsort(t, kind="stable")
        angle = np.concatenate([np.asarray(leg.angle_rad) for leg in mine])[order]
        effort = np.concatenate([np.asarray(leg.effort_nm) for leg in mine])[order]
        speed = np.concatenate([np.full(len(leg.t_s), leg.speed_rad_s) for leg in mine])[order]
        t = t[order]
        n = len(t)
        measured[f"pass {index}"] = JointTrajectory(t=t - t[0], joint_names=("joint",), positions=angle.reshape(n, 1),
                                                    velocities=speed.reshape(n, 1), accelerations=np.zeros((n, 1)),
                                                    effort=effort.reshape(n, 1))
    fit = feedforward.fit(measured, lambda q: np.sin(np.asarray(q, float))[..., None])
    return {"gravity_moment": float(fit.theta[0]) / standard_gravity_m_s2, "coulomb_friction": float(fit.coulomb[0]),
            "viscous_friction": float(fit.damping[0])}


def identify_values(door: Any) -> tuple[bool, str, dict[str, float] | None]:
    """Sweep the joint through its bottom at three speeds each way (skills/calibrate/pendulum.py) and fit gravity and friction
    (fit_pendulum). Writes nothing. Needs a fresh homed record (the gravity term is in joint angles)."""
    from robot_skills.skills.calibrate.pendulum import CalibratePendulum, sweep_legs  # noqa: PLC0415

    joint = joint_of(door)
    try:
        zero, sign = _frame(door)
    except LookupError as error:
        return False, f"IdentifyPendulum: {error}", None
    plan = CalibratePendulum()
    run = door.run(plan(joint, zero_offset_rad=zero, joint_sign=sign, period_s=float(door.hardware.period_s),
                        start_rad=_joint_angle(door, zero, sign)))
    if getattr(run, "status", None) != "done":
        reason = getattr(getattr(run, "result", None), "reason", "")
        return False, f"IdentifyPendulum: the sweeps ended {getattr(run, 'status', None)}: {reason}", None
    try:
        values = fit_pendulum(sweep_legs(plan, run, joint, zero_offset_rad=zero, joint_sign=sign), standard_gravity(door))
    except ValueError as error:
        return False, f"IdentifyPendulum: {error}", None
    bad = [name for name, value in values.items() if not (math.isfinite(value) and value > 0.0)]
    if bad:
        return False, f"IdentifyPendulum: the fit gave a non-physical {bad}: {values}", None
    g = values["gravity_moment"] * standard_gravity(door)
    return True, (f"IdentifyPendulum: gravity {g:.3f} N.m at horizontal, Coulomb {values['coulomb_friction']:.3f} N.m, "
                  f"viscous {values['viscous_friction']:.3f} N.m.s/rad"), values


def write_calibration(door: Any, values: dict[str, float]) -> Path:
    """The fitted values as this unit's CalibrationRecord (only names the description has; SI)."""
    u = _u()
    joint = joint_of(door)
    source, day = _run_id("calibrate", door), door.now().strftime("%Y-%m-%d")
    record = u.CalibrationRecord(
        unit=door.unit, description_hash=door.description_hash, created_utc=_stamp(door),
        values={u.key(joint, name): u.FittedValue(value, u.UNITS[name], "identified", source, day) for name, value in values.items()},
        source_run=source, note="constant-speed sweeps through the bottom, both ways, three speeds; sim2real.fit.feedforward")
    return u.write(door.calibration_folder, record)


def identify_unit(door: Any) -> tuple[bool, str]:
    """identify_values, then write them as the unit's CalibrationRecord (a script's one call; the tree writes only after
    VerifyPendulum passes, see verify_unit)."""
    ok, reason, values = identify_values(door)
    if ok:
        write_calibration(door, values)
    return ok, reason


def verify_unit(door: Any, values: dict[str, float] | None = None) -> tuple[bool, str]:
    """Hold and track with PD + gravity feed-forward (skills/calibrate/pendulum_verify.py), judged from the encoder.

    `values` None: check the unit's records as they stand. `values` given (just identified, not yet recorded): check those,
    and write them as the CalibrationRecord only when the check passes. WHY (a failed check must not leave a fresh record
    behind): the next warm restart would skip the calibration and say ready on values that failed in use."""
    from robot_skills.skills.calibrate.pendulum_verify import VerifyPendulum  # noqa: PLC0415

    u = _u()
    joint = joint_of(door)
    state = unit_state(door)
    if not state.homed or (values is None and not state.calibrated):
        return False, f"VerifyPendulum: records not fresh (homed: {state.homing.reason}; calibration: {state.calibration.reason})"
    params = state.params(nominal_of(door))
    zero = float(params[u.key(joint, u.ENCODER_ZERO_OFFSET)])
    sign = float(params.get(u.key(joint, u.JOINT_SIGN), 1.0))
    moment = values["gravity_moment"] if values is not None else float(params[u.key(joint, u.GRAVITY_MOMENT)])
    verify = VerifyPendulum()
    start = _joint_angle(door, zero, sign)
    run = door.run(verify(joint, zero_offset_rad=zero, gravity_nm=moment * standard_gravity(door), period_s=float(door.hardware.period_s),
                          joint_sign=sign, start_rad=start))
    verdict = verify.judge(run, joint, zero_offset_rad=zero, joint_sign=sign, start_rad=start)
    if verdict.passed and values is not None:
        write_calibration(door, values)
    return verdict.passed, f"VerifyPendulum: {verdict.reason}"


__all__ = ["HOME_AGREE_DEG", "PendulumBringUp", "TREE", "TREES", "check_comms", "check_config", "commission", "fit_pendulum",
           "home_unit", "identify_unit", "identify_values", "unit_state", "verify_unit", "write_calibration"]
