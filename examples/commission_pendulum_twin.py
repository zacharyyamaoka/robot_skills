"""Bring the CAN 11 pendulum up on its TWIN with the CommissionPendulum tree: cold start, warm restart, board reboot.

    env -u VIRTUAL_ENV MUJOCO_GL=egl PYTHONPATH=/home/bam/robot_skills/src:/home/bam/bam_ws/src/core/mdp/agent/actor/trajectory_generation/bam_traj_gen/src uv run --isolated --no-project --with-requirements /home/bam/robot_skills/tests/homing_proof_requirements.txt python /home/bam/robot_skills/examples/commission_pendulum_twin.py

Device-free: the plant is sim2real's MuJoCo rack twin of record for CAN 11 (bam_rack_twin `record_twin(11)`) behind a robot_msgs
hardware interface, board integrator off, 3 N.m cap. One copy hides its encoder zero, its gravity load and its Coulomb and
viscous friction, each drawn outside its own tolerance of nominal (the same bands as commissioning_agent PEP 0001 section 5),
and the bring-up sees the copy only through `TwinPendulum`'s door members: `hardware` (read / write), `read()`, `run(plan)`,
`description`, `unit`, `description_hash`, `calibration_folder`, `boot_id`, `now()`. It leaves sim2real PEP 0002's records
in the calibration folder; the script then compares them with the hidden values.

This file is also the fixture of robot_skills' own bring-up tests (tests/test_commission_trace.py,
tests/test_calibrate_pendulum_twin.py). WHY its own twin door and not commissioning_agent's ruler: robot_skills never imports
a box's ruler; the ruler scores the same tree through its own door (commissioning_agent solutions/s7-commission-tree).
"""

# WHY no `from __future__ import annotations`: the tests load this file by path (not as an installed module), and a
# dataclass with string annotations looks its module up in sys.modules, where a file loaded by path is not.

import dataclasses
import math
import secrets
import shutil
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

JOINT = "can11_hinge"
STANDARD_GRAVITY = 9.80665
EFFORT_CAP_NM = 3.0
CLOCK_START = datetime(2026, 12, 10, 12, 0, 0, tzinfo=timezone.utc)
# the bands each hidden value is drawn from (|value - nominal| / nominal, either sign), as commissioning_agent PEP 0001
ZERO_DEG = (5.0, 150.0)
START_DEG = 30.0
GRAVITY_REL = (0.05, 0.20)
FRICTION_REL = (0.15, 0.40)
VISCOUS_REL = (0.30, 0.60)


@dataclass(frozen=True)
class HiddenValues:
    """One copy's hidden values. Only the twin and the tests read them; the bring-up never does."""

    seed: int
    zero_rad: float
    reboot_zero_rad: float
    start_rad: float
    reboot_start_rad: float
    gravity_scale: float
    friction_scale: float
    viscous_scale: float


def wrap(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


def hidden_values(seed: int) -> HiddenValues:
    """Every hidden value of copy `seed`, each outside its own tolerance of nominal."""
    import numpy as np  # noqa: PLC0415

    rng = np.random.default_rng([20261210, int(seed)])

    def off(band: tuple[float, float]) -> float:
        return float(rng.uniform(*band)) * (1.0 if rng.random() < 0.5 else -1.0)

    zero, reboot_zero = math.radians(off(ZERO_DEG)), math.radians(off(ZERO_DEG))
    if abs(wrap(reboot_zero - zero)) < math.radians(5.0):
        reboot_zero = wrap(reboot_zero + math.radians(10.0))
    return HiddenValues(seed=int(seed), zero_rad=zero, reboot_zero_rad=reboot_zero,
                        start_rad=math.radians(float(rng.uniform(-START_DEG, START_DEG))),
                        reboot_start_rad=math.radians(float(rng.uniform(-START_DEG, START_DEG))),
                        gravity_scale=1.0 + off(GRAVITY_REL), friction_scale=1.0 + off(FRICTION_REL), viscous_scale=1.0 + off(VISCOUS_REL))


def twin_of_record():
    from bam_rack_twin import schedule  # noqa: PLC0415

    return schedule.record_twin(11)[1]


def nominal_params(twin) -> dict[str, float]:
    """The description's parameter set (record keys `<joint>.<name>`, SI), before any bring-up."""
    from sim2real import unit_record as u  # noqa: PLC0415

    return {u.key(JOINT, u.ENCODER_ZERO_OFFSET): 0.0, u.key(JOINT, u.JOINT_SIGN): 1.0,
            u.key(JOINT, u.GRAVITY_MOMENT): float(twin.gravity_nm) / STANDARD_GRAVITY,
            u.key(JOINT, u.COULOMB_FRICTION): float(twin.friction_lugre.coulomb_nm),
            u.key(JOINT, u.VISCOUS_FRICTION): float(twin.damping_nm_s_rad), u.key(JOINT, u.ARMATURE): float(twin.armature_kg_m2),
            u.key(JOINT, u.BACKLASH): 0.0, u.key(JOINT, u.KT_SCALE): 1.0}


class CountingHardware:
    """read / write / period_s / joint_names of one boot, every write counted; `silent` = a bus that never answers."""

    def __init__(self, twin: "TwinPendulum"):
        self._twin = twin
        self.simulated = True

    @property
    def period_s(self) -> float:
        return float(getattr(self._twin.hw, "period_s", 0.01))

    @property
    def joint_names(self) -> tuple[str, ...]:
        return (JOINT,)

    def read(self):
        if self._twin.silent:
            raise TimeoutError("no reply from the board (a silent bus)")
        state = self._twin.hw.read()
        return dataclasses.replace(state, truth=None) if getattr(state, "truth", None) is not None else state

    def write(self, command, defines=None):
        self._twin.writes += 1
        if self._twin.silent:
            raise TimeoutError("no reply from the board (a silent bus)")
        if defines:
            raise RuntimeError("this door never redefines the board's frame: the zero lives in the homed record")
        for name in ("max_effort", "feedforward_effort"):
            for value in list(getattr(command, name, None) or []):
                if math.isfinite(float(value)) and abs(float(value)) > EFFORT_CAP_NM + 1e-9:
                    self._twin.effort_breaches += 1
                    raise RuntimeError(f"{name} {float(value):.3f} N.m is over the {EFFORT_CAP_NM} N.m cap")
        return self._twin.hw.write(command)


class TwinPendulum:
    """One CAN 11 pendulum unit on the twin of record, with hidden values (the bring-up's door, plus test-only members).

    Door: `hardware`, `read()`, `run(plan)`, `description`, `unit`, `description_hash`, `calibration_folder`, `boot_id`,
    `now()`, `plant_s`, and `max_calibration_age` (None: a calibration never ages out).
    Test only: `hidden`, `writes`, `true_joint_rad()`, `true_values()`, `warm_restart(gap_s)`, `reboot()`, `silent`."""

    def __init__(self, seed: int, folder: str | Path | None = None, *, max_calibration_age: timedelta | None = None):
        from sim2real import unit_record as u  # noqa: PLC0415

        self.hidden = hidden_values(seed)
        self.base = twin_of_record()
        lugre = self.base.friction_lugre
        self.twin = dataclasses.replace(
            self.base, gravity_nm=self.base.gravity_nm * self.hidden.gravity_scale,
            damping_nm_s_rad=self.base.damping_nm_s_rad * self.hidden.viscous_scale,
            friction_lugre=dataclasses.replace(lugre, static_nm=lugre.static_nm * self.hidden.friction_scale,
                                               coulomb_nm=lugre.coulomb_nm * self.hidden.friction_scale))
        self.bottom = float(self.twin.gravity_bottom_rad)
        nominal = nominal_params(self.base)
        self.description_hash = u.params_hash(nominal)
        self.description = {"robot": "pendulum_can11", "joint": JOINT, "params": nominal, "standard_gravity_m_s2": STANDARD_GRAVITY,
                            "effort_cap_nm": EFFORT_CAP_NM}
        nonce = secrets.token_hex(10)
        self.unit = u.UnitIdentity(unit_id=f"twin:can11.{nonce[:12]}", board_uuid_prefix=nonce[12:20],
                                   part_ids=("mjbots-moteus-n1", "ad60-g10-planetary", "can11-link"))
        self._own_folder = folder is None
        self.hardware_folder = Path(tempfile.mkdtemp(prefix="commission-twin-")) if folder is None else Path(folder)
        self.calibration_folder = u.calibration_dir(self.hardware_folder)
        self.max_calibration_age = max_calibration_age
        self.silent = False
        self.writes = 0
        self.effort_breaches = 0
        self.boots = 0
        self.wall_s = 0.0
        self.plant_before_s = 0.0
        self.hw = None
        self.hardware = CountingHardware(self)
        self._open(self.hidden.zero_rad, self.hidden.start_rad)

    # ------------------------------------------------------------------ the plant
    def _open(self, zero: float, start: float) -> None:
        from robot_msgs.control import HardwareInterface  # noqa: PLC0415
        from sim2real.hardware import MujocoConfig, pendulum  # noqa: PLC0415

        offset = zero + self.bottom
        # WHY integral_scale 0 (Zach, 2026-11-13): the arm runs PD + feed-forward only, never an integrator.
        self.hw = HardwareInterface.from_robot_description(
            None, MujocoConfig(initial_rad=self.bottom + start - offset, frame_offset_rad=offset, integral_scale=0.0,
                               cap_nm=EFFORT_CAP_NM),
            config=pendulum.ROBOT_CONFIG, parameters=self.twin)
        self.hw.__enter__()
        self.zero = float(zero)
        self.boots += 1
        self.boot_id = f"boot-{secrets.token_hex(4)}-{self.boots}"
        self._t0 = self._stamp()

    def _stamp(self) -> float:
        state = self.hw.read()
        return float(state.header.stamp) if state.header is not None and state.header.stamp is not None else 0.0

    @property
    def plant_s(self) -> float:
        return self.plant_before_s + max(0.0, self._stamp() - self._t0)

    def now(self) -> datetime:
        return CLOCK_START + timedelta(seconds=self.wall_s + self.plant_s)

    def read(self):
        return self.hardware.read()

    def run(self, plan, *, max_seconds: float | None = None, on_tick=None):
        from robot_msgs.control import run_sequence  # noqa: PLC0415

        return run_sequence(self.hardware, plan, max_seconds=max_seconds, on_tick=on_tick)

    # ------------------------------------------------------------------ test only
    def true_joint_rad(self) -> float:
        return float(self.hw.read().position[0]) + self.zero

    def true_values(self) -> dict[str, float]:
        """The record keys with this copy's hidden values (the zero of the current boot)."""
        from sim2real import unit_record as u  # noqa: PLC0415

        out = nominal_params(self.base)
        out[u.key(JOINT, u.ENCODER_ZERO_OFFSET)] = self.zero
        out[u.key(JOINT, u.GRAVITY_MOMENT)] *= self.hidden.gravity_scale
        out[u.key(JOINT, u.COULOMB_FRICTION)] *= self.hidden.friction_scale
        out[u.key(JOINT, u.VISCOUS_FRICTION)] *= self.hidden.viscous_scale
        return out

    def warm_restart(self, gap_s: float = 600.0) -> None:
        """The bring-up's process restarts later on the same boot: only the wall clock moves."""
        self.wall_s += float(gap_s)

    def reboot(self, gap_s: float = 3600.0) -> None:
        """The boards lose power: a new boot id, a new hidden zero, the arm at rest near the bottom again."""
        self.wall_s += float(gap_s)
        self.plant_before_s = self.plant_s
        self.close_hw()
        self._open(self.hidden.reboot_zero_rad, self.hidden.reboot_start_rad)

    def close_hw(self) -> None:
        try:
            self.hw.__exit__(None, None, None)
        except Exception:  # noqa: BLE001
            pass

    def close(self) -> None:
        self.close_hw()
        if self._own_folder:
            shutil.rmtree(self.hardware_folder, ignore_errors=True)


class RecordsOnlyUnit:
    """A unit with no plant at all, whose records are already fresh: what a warm restart sees, in milliseconds.

    `read()` answers a resting joint; every `write` and `run` is counted and refused (there is nothing to move). The tests use
    it to show which steps a tree takes when nothing needs doing, and that deleting a skip condition makes it move."""

    def __init__(self, folder: str | Path, *, calibrated: bool = True, homed: bool = True):
        from types import SimpleNamespace  # noqa: PLC0415

        from sim2real import unit_record as u  # noqa: PLC0415

        nominal = {u.key(JOINT, u.ENCODER_ZERO_OFFSET): 0.0, u.key(JOINT, u.JOINT_SIGN): 1.0, u.key(JOINT, u.GRAVITY_MOMENT): 0.475,
                   u.key(JOINT, u.COULOMB_FRICTION): 0.75, u.key(JOINT, u.VISCOUS_FRICTION): 0.15}
        self.description = {"robot": "pendulum_can11", "joint": JOINT, "params": nominal, "standard_gravity_m_s2": STANDARD_GRAVITY,
                            "effort_cap_nm": EFFORT_CAP_NM}
        self.description_hash = u.params_hash(nominal)
        self.unit = u.UnitIdentity(unit_id="twin:can11.records-only", board_uuid_prefix="0000beef", part_ids=("mjbots-moteus-n1",))
        self.calibration_folder = u.calibration_dir(Path(folder))
        self.boot_id = "boot-records-only"
        self.max_calibration_age = None
        self.writes = 0
        self.runs = 0
        unit = self

        class Hardware:
            period_s = 0.01
            joint_names = (JOINT,)
            simulated = True

            def read(self):
                return SimpleNamespace(name=(JOINT,), position=[0.25], velocity=[0.0], effort=[0.0], header=SimpleNamespace(stamp=1.0))

            def write(self, command, defines=None):
                unit.writes += 1
                raise RuntimeError("a records-only unit has nothing to move")

        self.hardware = Hardware()
        stamp = self.now().strftime("%Y-%m-%dT%H:%M:%SZ")
        if calibrated:
            u.write(self.calibration_folder, u.CalibrationRecord(
                unit=self.unit, description_hash=self.description_hash, created_utc=stamp,
                values={u.key(JOINT, name): u.FittedValue(value, u.UNITS[name], "identified", "records-only", stamp[:10])
                        for name, value in ((u.GRAVITY_MOMENT, 0.5), (u.COULOMB_FRICTION, 0.7), (u.VISCOUS_FRICTION, 0.12))},
                source_run="records-only"))
        if homed:
            u.write(self.calibration_folder, u.HomedRecord(
                unit=self.unit, description_hash=self.description_hash, boot_id=self.boot_id, zero_generation=1, homed_utc=stamp,
                joints=(u.HomedJoint(JOINT, -0.25, 0.0, "records-only", 1),), source_run="records-only"))

    def now(self) -> datetime:
        return CLOCK_START

    @property
    def plant_s(self) -> float:
        return 0.0

    def read(self):
        return self.hardware.read()

    def run(self, plan, **_):
        self.runs += 1
        raise RuntimeError("a records-only unit has nothing to move")


# ------------------------------------------------------------------ the demo


def main(seed: int = 0) -> int:
    from sim2real import unit_record as u  # noqa: PLC0415

    from robot_skills.tasks.commission import commission  # noqa: PLC0415

    twin = TwinPendulum(seed)
    worst = 0
    try:
        for call in ("cold", "warm", "reboot"):
            if call == "warm":
                twin.warm_restart()
            elif call == "reboot":
                twin.reboot()
            writes = twin.writes
            out = commission(twin)
            state = u.read_state(twin.calibration_folder, twin.unit, twin.description_hash, now=twin.now(), boot_id_now=twin.boot_id)
            print(f"{call:6s} ready={out['ready']} actions={out['actions']} writes={twin.writes - writes}: {out['reason']}")
            if not out["ready"]:
                worst = 1
                continue
            hidden = twin.true_values()
            zero = state.homed_record.joints[0].zero_offset_rad
            print(f"       zero {math.degrees(wrap(zero - hidden[u.key(JOINT, u.ENCODER_ZERO_OFFSET)])):+.4f} deg from the hidden one")
            for name in (u.GRAVITY_MOMENT, u.COULOMB_FRICTION, u.VISCOUS_FRICTION):
                got, true = state.calibration_record.values[u.key(JOINT, name)].value, hidden[u.key(JOINT, name)]
                print(f"       {name:17s} {got:.4f} vs hidden {true:.4f} ({100 * (got - true) / true:+.1f} %)")
    finally:
        twin.close()
    return worst


if __name__ == "__main__":
    raise SystemExit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 0))
