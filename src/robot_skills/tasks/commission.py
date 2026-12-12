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

import dataclasses
import math
import uuid
from dataclasses import dataclass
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
DEG = math.pi / 180.0


# ------------------------------------------------------------------------------------------------ which steps


@dataclass(frozen=True)
class BringUp:
    """Which homing, calibration and check a bring-up runs: the tree is the same, its steps' settings are these.

    - `centre`: a `CentrePendulum` probe run before homing (None: none). `home`: the `HomePendulumBottom` (None: the landed one,
      releases cross-checked within HOME_AGREE_DEG). `probe_agree_deg`: how far the homing's zero may sit from the probe's
      estimate (a sanity check: the estimate leans on the nominal gravity).
    - `calibrate`: the sweep plan (`CalibratePendulum` or `SlowCalibratePendulum`). `slow_fit`: fit with
      tasks/pendulum_slow_fit.py and record gravity + Coulomb only (WHY: the real joint's net viscous slope is negative below
      8 deg/s, a Stribeck effect a model must not carry above it; wave 3's record decision). `slow_fit_ripple_per_rad`: a
      rotor ripple's wavenumbers the slow fit reads beside gravity (fit_slow_sweep's `ripple_per_rad`; none by default).
    - `verify`: the `VerifyPendulum`. `friction_feedforward`: feed the recorded Coulomb friction forward on the plan's speed.
    - every cap is also held under the door's own `description["effort_cap_nm"]` (a door's cap is never raised)."""

    name: str = "landed"
    centre: Any = None
    home: Any = None
    probe_agree_deg: float = 3.0
    calibrate: Any = None
    slow_fit: bool = False
    slow_fit_ripple_per_rad: tuple[float, ...] = ()
    home_ripple_per_rad: tuple[float, ...] = ()
    # WHY (2026-12-11, the realistic-twin bring-up on the real joint's measured friction): the probe's estimate can sit 2-3 deg off
    # the bottom, so its +-8.5 deg sweep, after following lag and trim, leaves the bottom near the covered edge; the stock zero
    # crossing's refinement window then shrinks to +-2 deg, under the 7.2 deg rotor ripple, and the line runs off (copy 5: 153 deg).
    # `home_recentre_edge_deg`: when the sweep's own sine estimate is within this of the covered edge (or the sweep refused),
    # move there and sweep once more (None: never).
    home_recentre_edge_deg: float | None = None
    verify: Any = None
    friction_feedforward: bool = False

    def __post_init__(self) -> None:
        from robot_skills.skills.calibrate.pendulum import CalibratePendulum  # noqa: PLC0415
        from robot_skills.skills.calibrate.pendulum_verify import VerifyPendulum  # noqa: PLC0415

        if self.calibrate is None:
            object.__setattr__(self, "calibrate", CalibratePendulum())
        if self.verify is None:
            object.__setattr__(self, "verify", VerifyPendulum())


def _real_can11() -> BringUp:
    """The real CAN 11 joint's bring-up: every step inside its proven-quiet envelope (+-10 deg of the bottom, <= 10 deg/s,
    <= 254.648 N.m/rad with 6.257 N.m.s/rad, a 4 N.m cap; the 2026-12-10 gain ladder and wave 3's friction run).

    WHY each setting (Milestone 2 wave 4, 2026-12-11):
    - homing: no releases (a limp release from inside the envelope never swings: the friction band is 10.9 deg) and no define
      (the zero lives in the homed record); a +-1.5 deg probe about the rest first, so the sweep is +-8.5 deg about the
      estimated bottom instead of +-20 deg about the rest. The board's own gains hold it (the session's 254.6 N.m/rad).
    - calibration: SlowCalibratePendulum (+-9.6 deg, 3 / 5 / 8 deg/s), fit_slow_sweep, gravity + Coulomb recorded. The fit
      reads the joint's rotor ripple at 5 cycles per rotor turn beside gravity (2026-12-11, sim2real PEP 0004): without it six
      real calibrations spread 7.1 %; with it 1.2 %, and on the twin that reproduces the real spread it finds gravity within 2 %.
    - verify: -8, +8, 0 deg; 16 deg in 3.2 s peaks at 9.4 deg/s (minimum jerk: 1.875 x the mean); the approach at most
      5 deg/s mean; holds judged over their last second, at rest by position spread; gravity + Coulomb fed forward."""
    from robot_skills.skills.calibrate.pendulum_slow import (  # noqa: PLC0415
        ENVELOPE_CAP_NM, ENVELOPE_STIFFNESS_NM_RAD, SlowCalibratePendulum)
    from robot_skills.skills.calibrate.pendulum_verify import VerifyPendulum  # noqa: PLC0415
    from robot_skills.skills.home.pendulum import HomePendulumBottom  # noqa: PLC0415
    from robot_skills.skills.home.pendulum_centre import CentrePendulum  # noqa: PLC0415

    return BringUp(
        name="real CAN 11 envelope",
        # WHY the envelope's PD on the probe and not the board's own: the probe reads gravity from the torque the PD needs, so the
        # joint must follow it; a soft board PD (the twin of record's) lets a joint resting in its friction band stay stuck
        centre=CentrePendulum(probe_deg=1.5, speed_deg_s=1.0, move_speed_deg_s=3.0, max_effort_nm=ENVELOPE_CAP_NM,
                              stiffness_nm_rad=ENVELOPE_STIFFNESS_NM_RAD, damping_nm_s_rad=6.257),
        home=HomePendulumBottom(hang=False, sweep_deg=8.5, speed_deg_s=2.0, move_speed_deg_s=5.0, max_effort_nm=ENVELOPE_CAP_NM,
                                agree_deg=None, bottom_reads_rad=None, track_deg=3.0, trim_deg=2.0),
        calibrate=SlowCalibratePendulum(max_effort_nm=ENVELOPE_CAP_NM),
        slow_fit=True,
        # WHY 50: 5 cycles per rotor turn on the 10:1 joint is 50 per output turn, i.e. 50 rad per output rad (PEP 0004's period scan)
        slow_fit_ripple_per_rad=(50.0,),
        # WHY the homing reads the same ripple (2026-12-11, the realistic-twin bring-up test): without it the sweep's zero crossing
        # was 0.14-0.41 deg off the hidden bottom on 3 of 6 copies; the ripple is a torque at the crossing a line reads as gravity
        home_ripple_per_rad=(50.0,),
        home_recentre_edge_deg=3.0,
        verify=VerifyPendulum(targets_deg=(-8.0, 8.0, 0.0), move_s=3.2, dwell_s=2.5, hold_window_s=1.0, approach_rad_s=5.0 * DEG,
                              stiffness_nm_rad=ENVELOPE_STIFFNESS_NM_RAD, damping_nm_s_rad=6.257, max_effort_nm=ENVELOPE_CAP_NM,
                              settle_measure="position"),
        friction_feedforward=True,
    )


TWIN = BringUp()
REAL_CAN11 = _real_can11()


def bring_up_of(door: Any) -> BringUp:
    """The door's `bring_up` (a door opts in; ruler v2's door and the twin example do not), else the landed steps."""
    chosen = getattr(door, "bring_up", None)
    return chosen if isinstance(chosen, BringUp) else TWIN


def _capped(plan: Any, door: Any) -> Any:
    """`plan` with its max_effort_nm held under the door's own cap (description["effort_cap_nm"]), never raised."""
    cap = float(getattr(door, "description", {}).get("effort_cap_nm", math.inf))
    if hasattr(plan, "max_effort_nm") and math.isfinite(cap) and plan.max_effort_nm > cap:
        return dataclasses.replace(plan, max_effort_nm=cap)
    return plan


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
        self.said: list[str] = []  # every action's own words, in order (its verdict numbers)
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
    from robot_behaviour_tree.run import BehaviorTree  # noqa: PLC0415

    driver = PendulumBringUp(door)
    bt = BehaviorTree(TREES if repo is None else repo, tree, robot=driver, trace=trace, engine=engine)
    bt.run_until_done()
    ready = bt.result == "SUCCESS"
    because = f" ({'; '.join(driver.why)})" if driver.why else ""
    reason = ("ready: " + (", ".join(driver.actions) + " ran" + because if driver.actions else "every record fresh, nothing to do")
              if ready else f"not ready: {driver.last_error or bt.result}{because}")
    return {"ready": ready, "reason": reason, "actions": list(driver.actions), "said": list(driver.said)}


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
    settings = bring_up_of(door)
    config = SimpleNamespace(name=f"{door.description.get('robot', 'pendulum')}", joints=SimpleNamespace(names=(joint,)))
    probe = None
    if settings.centre is not None:
        probe = centre_unit(door, settings)
        if not probe.ok:
            return False, f"HomePendulum: the centre probe refused: {probe.reason}"
    skill = _capped(settings.home if settings.home is not None else HomePendulumBottom(bottom_reads_rad=None, agree_deg=HOME_AGREE_DEG),
                    door)
    run = door.run(skill(None, config, None))
    result = getattr(run, "result", None)
    zeros = dict(getattr(result, "zeros", None) or {})
    recentre = sweep_off_centre(zeros.get(joint), settings.home_recentre_edge_deg) if settings.centre is not None else None
    if recentre is not None:
        here = float(door.read().position[0])
        moved = door.run(_move_to(door, joint, recentre - here, settings))
        if getattr(moved, "status", None) != "done":
            return False, f"HomePendulum: the move to the sweep's estimate ended {getattr(moved, 'status', None)}"
        run = door.run(skill(None, config, None))
        result = getattr(run, "result", None)
        zeros = dict(getattr(result, "zeros", None) or {})
    if getattr(run, "status", None) != "done" or joint not in zeros:
        return False, f"HomePendulum: the homing ended {getattr(run, 'status', None)}: {getattr(result, 'reason', '')}"
    report = zeros[joint]
    if getattr(report, "refused", "") or not math.isfinite(float(report.zero)):
        return False, f"HomePendulum: the homing refused: {report.refused}"
    bottom = float(report.zero)
    if settings.home_ripple_per_rad:
        from robot_skills.skills.home.pendulum import ripple_aware_bottom  # noqa: PLC0415

        refined = ripple_aware_bottom(run, joint, settings.home_ripple_per_rad, near_rad=bottom,
                                      trim_rad=float(getattr(skill, "trim_deg", 2.0)) * DEG)
        if not math.isfinite(refined) or abs(refined - bottom) > float(getattr(skill, "zero_window_deg", 8.0)) * DEG:
            return False, (f"HomePendulum: the ripple-aware bottom fit failed ({math.degrees(refined):+.3f} deg against the zero "
                           f"crossing's {math.degrees(bottom):+.3f} deg)")
        bottom = refined
    disagreement = abs(float(getattr(report, "disagreement", math.nan)))
    if probe is not None:
        # WHY the probe's estimate as the cross-check when there are no releases: it is an independent reading of the same
        # bottom (a gravity torque at the rest, against the sweep's zero crossing); a large gap says one of them is wrong
        disagreement = abs(bottom - probe.bottom_rad)
        if math.degrees(disagreement) > settings.probe_agree_deg:
            return False, (f"HomePendulum: the sweep's bottom {math.degrees(bottom):+.3f} deg and the probe's "
                           f"{math.degrees(probe.bottom_rad):+.3f} deg disagree by more than {settings.probe_agree_deg:g} deg")
    last = u.load_latest(door.calibration_folder, u.HomedRecord).record
    generation = (last.zero_generation + 1) if last is not None and last.unit == door.unit else 1
    # the spread is how far the releases' bottom sat from the sweep's: how well the zero repeated, never its error
    spread = disagreement
    record = u.HomedRecord(
        unit=door.unit, description_hash=door.description_hash, boot_id=door.boot_id, zero_generation=generation,
        homed_utc=_stamp(door),
        joints=(u.HomedJoint(joint, -bottom, spread if math.isfinite(spread) else 0.0,
                             "HomePendulumBottom: the zero of the mean of a slow up and down sweep, cross-checked by "
                             + ("a probe of the gravity torque at the rest" if probe is not None else "releases"), 1),),
        source_run=_run_id("home", door))
    u.write(door.calibration_folder, record)
    probed = f"; the probe {probe.reason}, {math.degrees(disagreement):.2f} deg from the sweep's" if probe is not None else ""
    return True, f"HomePendulum: bottom at {math.degrees(bottom):+.3f} deg on the board, zero generation {generation}{probed}"


def sweep_off_centre(report: Any, edge_deg: float | None) -> float | None:
    """Where to re-run a homing sweep (board rad), or None: the sweep's own sine estimate of the bottom when it sits within
    `edge_deg` of the covered angles' edge, or the sweep refused with that estimate still inside them (BringUp's WHY)."""
    if edge_deg is None or report is None:
        return None
    sweep = dict(getattr(report, "sweep", None) or {})
    sine, covered = sweep.get("sine_bottom_rad"), sweep.get("covered_deg")
    if sine is None or covered is None or not math.isfinite(float(sine)):
        return None
    lo, hi = (float(c) * DEG for c in covered)
    sine = float(sine)
    if not lo < sine < hi:
        return None
    near_edge = min(sine - lo, hi - sine) < float(edge_deg) * DEG
    return sine if (near_edge or bool(getattr(report, "refused", ""))) else None


def _move_to(door: Any, joint: str, distance: float, settings: BringUp):
    from robot_msgs.control import JointCommandSequence  # noqa: PLC0415
    from robot_msgs.control.helpers import move_by, step  # noqa: PLC0415

    centre = _capped(settings.centre, door)
    return JointCommandSequence(name=f"home {joint}: to the sweep's estimate", steps=[step(
        "Move to the sweep's estimated bottom", move_by(joint, distance, centre.move_speed_deg_s * DEG, centre.max_effort_nm,
                                                        stiffness=centre.stiffness_nm_rad, damping=centre.damping_nm_s_rad,
                                                        tolerance=centre.track_deg * DEG, name="recentre"))])


def centre_unit(door: Any, settings: BringUp):
    """Run the centre probe, then move the joint to the estimated bottom (the homing sweep then runs about it). Board frame."""
    from robot_msgs.control import JointCommandSequence  # noqa: PLC0415
    from robot_msgs.control.helpers import move_by, step  # noqa: PLC0415

    u = _u()
    joint = joint_of(door)
    centre = _capped(settings.centre, door)
    gravity = float(nominal_of(door)[u.key(joint, u.GRAVITY_MOMENT)]) * standard_gravity(door)
    found = centre.estimate(door.run(centre(joint)), joint, gravity_nm=gravity)
    if not found.ok:
        return found
    here = float(door.read().position[0])
    distance = found.bottom_rad - here
    if abs(distance) > DEG * 0.05:
        moved = door.run(JointCommandSequence(name=f"centre {joint}: to the estimated bottom", steps=[step(
            "Move to the estimated bottom", move_by(joint, distance, centre.move_speed_deg_s * DEG, centre.max_effort_nm,
                                                    stiffness=centre.stiffness_nm_rad, damping=centre.damping_nm_s_rad,
                                                    tolerance=centre.track_deg * DEG, name="centre to bottom"))]))
        if getattr(moved, "status", None) != "done":
            return dataclasses.replace(found, ok=False, reason=f"the move to the estimated bottom ended {getattr(moved, 'status', None)}")
    return found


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
    settings = bring_up_of(door)
    try:
        zero, sign = _frame(door)
    except LookupError as error:
        return False, f"IdentifyPendulum: {error}", None
    plan = _capped(settings.calibrate if settings.calibrate is not None else CalibratePendulum(), door)
    try:
        sequence = plan(joint, zero_offset_rad=zero, joint_sign=sign, period_s=float(door.hardware.period_s),
                        start_rad=_joint_angle(door, zero, sign))
    except ValueError as error:   # a slow plan refuses a start outside its envelope, named
        return False, f"IdentifyPendulum: {error}", None
    run = door.run(sequence)
    if getattr(run, "status", None) != "done":
        reason = getattr(getattr(run, "result", None), "reason", "")
        return False, f"IdentifyPendulum: the sweeps ended {getattr(run, 'status', None)}: {reason}", None
    try:
        if settings.slow_fit:
            from robot_skills.tasks.pendulum_slow_fit import fit_slow_sweep  # noqa: PLC0415

            legs = sweep_legs(plan, run, joint, zero_offset_rad=zero, joint_sign=sign, band_share=plan.band_share)
            fit = fit_slow_sweep(legs, ripple_per_rad=settings.slow_fit_ripple_per_rad)
            # WHY gravity and Coulomb only (BringUp.slow_fit's WHY): the net viscous slope is not a model value
            values = {"gravity_moment": fit.gravity_nm / standard_gravity(door), "coulomb_friction": fit.coulomb_nm}
            try:
                door.last_fit = fit   # the full fit (intervals, offset, slope) for a caller's report; a frozen door keeps none
            except AttributeError:
                pass
        else:
            values = fit_pendulum(sweep_legs(plan, run, joint, zero_offset_rad=zero, joint_sign=sign), standard_gravity(door))
    except ValueError as error:
        return False, f"IdentifyPendulum: {error}", None
    bad = [name for name, value in values.items() if not (math.isfinite(value) and value > 0.0)]
    if bad:
        return False, f"IdentifyPendulum: the fit gave a non-physical {bad}: {values}", None
    g = values["gravity_moment"] * standard_gravity(door)
    viscous = (f", viscous {values['viscous_friction']:.3f} N.m.s/rad" if "viscous_friction" in values
               else " (viscous not recorded: slow sweeps)")
    return True, f"IdentifyPendulum: gravity {g:.3f} N.m at horizontal, Coulomb {values['coulomb_friction']:.3f} N.m{viscous}", values


def write_calibration(door: Any, values: dict[str, float]) -> Path:
    """The fitted values as this unit's CalibrationRecord (only names the description has; SI)."""
    u = _u()
    joint = joint_of(door)
    source, day = _run_id("calibrate", door), door.now().strftime("%Y-%m-%d")
    record = u.CalibrationRecord(
        unit=door.unit, description_hash=door.description_hash, created_utc=_stamp(door),
        values={u.key(joint, name): u.FittedValue(value, u.UNITS[name], "identified", source, day) for name, value in values.items()},
        source_run=source,
        note=("constant-speed sweeps through the bottom, both ways, three speeds; sim2real.fit.feedforward" if "viscous_friction" in values
              else "slow constant-speed sweeps inside the real joint's envelope (SlowCalibratePendulum, tasks.pendulum_slow_fit); "
                   "gravity + Coulomb only: the net viscous slope below 8 deg/s is negative (Stribeck), never a model value"))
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
    settings = bring_up_of(door)
    verify = _capped(settings.verify if settings.verify is not None else VerifyPendulum(), door)
    coulomb = 0.0
    if settings.friction_feedforward:
        coulomb = values["coulomb_friction"] if values is not None else float(params[u.key(joint, u.COULOMB_FRICTION)])
    start = _joint_angle(door, zero, sign)
    run = door.run(verify(joint, zero_offset_rad=zero, gravity_nm=moment * standard_gravity(door), period_s=float(door.hardware.period_s),
                          joint_sign=sign, start_rad=start, coulomb_nm=coulomb))
    verdict = verify.judge(run, joint, zero_offset_rad=zero, joint_sign=sign, start_rad=start)
    if verdict.passed and values is not None:
        write_calibration(door, values)
    return verdict.passed, f"VerifyPendulum: {verdict.reason}"


__all__ = ["BringUp", "HOME_AGREE_DEG", "PendulumBringUp", "REAL_CAN11", "TREE", "TREES", "TWIN", "bring_up_of", "centre_unit", "check_comms", "check_config", "commission", "fit_pendulum",
           "home_unit", "identify_unit", "identify_values", "unit_state", "verify_unit", "write_calibration"]
