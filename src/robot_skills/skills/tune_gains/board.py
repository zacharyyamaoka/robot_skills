"""The board's gains: read, written and restored as settings of the robot's joint `HardwareInterface` (contract §6, §11).

    read_board_gains(robot, scale={joint: GainScale(2, 2)})          # {joint: Gains}: EFFECTIVE kp, kd (stored x scale), ki, ilimit
    write_board_gains(robot, {joint: gains}, allow_board_write=...)   # configure (stored = effective / scale), then read back
    restore_board_gains(robot, state, allow_board_write=...)          # memory's pid_board_backup (raw stored values), exactly

A joint's gains are the settings "<joint>.kp_nm_rad" and "<joint>.kd_nm_s_rad" (SI at the output); its integral, where the board
states one, "<joint>.ki_nm_rad_s" and "<joint>.ilimit_nm".

WHY refused before anything (Zach, 2026-12-02, "drop and run on the robot"; contract §6): on a backend that is not simulated, every
write (tuned, memory, proposal, restore, and the tune's own integral toggle, §11 R2) raises `BoardWriteRefused` unless the caller
passed `allow_board_write`, and it raises before any configure reaches the board. A simulated backend's board is a model.

WHY the gain scale (contract §11 R4, the CAN 11 rehearsal): a deployment's command path may multiply the board's stored gains (the
CAN 11 runner sends kp_scale = kd_scale = 2.0), so what the joint RUNS is stored x scale. Everything the skill reasons about, remembers
and records is that effective gain; only the board's own registers hold effective / scale, and a backup holds the raw registers.

WHY a write carries the integral it is given (§11 R3): a PD gain (ki 0) switches the board's integral off (ilimit 0 where the board has
one, pidtuna's board_spelling, else ki 0), and gains that carry ki / ilimit write them, so the board runs exactly the controller the
tune scored. WHY no motion here: a gain write is a configuration, not a command.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

KP, KD, KI, ILIMIT = "kp_nm_rad", "kd_nm_s_rad", "ki_nm_rad_s", "ilimit_nm"
READ_BACK_REL = 1e-12  # a write that does not read back this close is refused as not done


class BoardWriteRefused(RuntimeError):
    """A gain write to a board that is not simulated, without `allow_board_write`: nothing was configured."""


class FeedforwardOnlyRefused(RuntimeError):
    """FF-only (kp = kd = 0) asked of a board that is not simulated: nothing moved."""


@dataclass(frozen=True)
class GainScale:
    """The factor a deployment's command path multiplies a board's STORED kp and kd by (contract §11 R4): effective = stored x scale."""

    kp: float = 1.0
    kd: float = 1.0

    def __post_init__(self) -> None:
        for name in ("kp", "kd"):
            value = float(getattr(self, name))
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"command_gain_scale.{name} must be finite and > 0, got {value!r}")
            object.__setattr__(self, name, value)

    @classmethod
    def of(cls, value: Any) -> GainScale:
        if value is None:
            return cls()
        if isinstance(value, GainScale):
            return value
        if isinstance(value, Mapping):
            return cls(kp=float(value.get("kp", 1.0)), kd=float(value.get("kd", 1.0)))
        return cls(kp=float(value.kp), kd=float(value.kd))

    @property
    def unit(self) -> bool:
        return self.kp == 1.0 and self.kd == 1.0

    def as_dict(self) -> dict[str, float]:
        return {"kp": self.kp, "kd": self.kd}


def scale_of(scale: Mapping[str, Any] | None, joint: str) -> GainScale:
    return GainScale.of((scale or {}).get(joint))


def interface(robot: Any) -> Any:
    joints = getattr(robot, "joints", None)
    if joints is None:
        raise ValueError("the robot has no joint interface (robot.joints): no board to read or write")
    return joints


def simulated(robot: Any) -> bool:
    """Whether the robot's joint backend is simulated (a real one, or one that does not say, counts as real)."""
    return bool(getattr(interface(robot), "simulated", False))


def check_write_allowed(robot: Any, allow_board_write: bool, what: str = "a gain write") -> None:
    """Raise `BoardWriteRefused` for a real board without the allow flag (contract §6), before anything is sent."""
    if not simulated(robot) and not allow_board_write:
        raise BoardWriteRefused(f"{what} to a real board needs allow_board_write=True (pid_allow_board_write); nothing was written")


def _plain(value: Any) -> float | None:
    from dataclass_values import plain  # noqa: PLC0415  WHY lazy: robot_msgs' dependency, as settings() returns its Values

    value = plain(value)
    return None if value is None else float(value)


def board_joints(robot: Any) -> tuple[str, ...]:
    """The joints whose board states kp and kd as settings."""
    settings = interface(robot).settings()
    return tuple(joint for joint in interface(robot).joint_names if f"{joint}.{KP}" in settings and f"{joint}.{KD}" in settings)


def read_stored(robot: Any, joints: Any = None) -> dict[str, Any]:
    """{joint: pidtuna Gains} exactly as the boards' registers hold them (kp, kd; ki and ilimit where the board states them)."""
    from pidtuna import Gains  # noqa: PLC0415

    settings = interface(robot).settings()
    names = board_joints(robot) if joints is None else tuple(joints)
    out = {}
    for joint in names:
        if f"{joint}.{KP}" not in settings or f"{joint}.{KD}" not in settings:
            raise KeyError(f"the board of {joint!r} states no {joint}.{KP} / {joint}.{KD} setting")
        ki = (_plain(settings[f"{joint}.{KI}"]) or 0.0) if f"{joint}.{KI}" in settings else 0.0
        ilimit = _plain(settings[f"{joint}.{ILIMIT}"]) if f"{joint}.{ILIMIT}" in settings else None
        out[joint] = Gains(kp=_plain(settings[f"{joint}.{KP}"]), kd=_plain(settings[f"{joint}.{KD}"]), ki=ki, ilimit=ilimit)
    return out


def read_board_gains(robot: Any, joints: Any = None, *, scale: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """{joint: pidtuna Gains} the joints RUN now: kp and kd stored x the command path's scale (§11 R4), ki and ilimit as stored."""
    return {joint: _effective(gains, scale_of(scale, joint)) for joint, gains in read_stored(robot, joints).items()}


def _effective(stored: Any, scale: GainScale) -> Any:
    return stored if scale.unit else replace(stored, kp=stored.kp * scale.kp, kd=stored.kd * scale.kd)


def integral_settings(robot: Any, joint: str) -> tuple[bool, bool]:
    """(has ki, has ilimit): which integral settings the joint's board states."""
    settings = interface(robot).settings()
    return f"{joint}.{KI}" in settings, f"{joint}.{ILIMIT}" in settings


def integral_values(robot: Any, joint: str, gains: Any, found: Any) -> dict[str, float]:
    """The integral settings that make `joint`'s board run `gains`' integral: as `gains` state it when they integrate (ki set, ilimit
    not 0), else off. `found` is the board as found (its ki stays where it was while ilimit switches the integral, as moteus does).

    WHY ilimit 0 rather than ki 0 where the board has both (Zach, 2026-12-02: PD only, no integrator): moteus holds the integral to
    +-ilimit, so ilimit 0 switches it off whatever ki is, the same controller pidtuna's `board_spelling` describes; and switching it
    back is putting ilimit back, never re-tuning ki."""
    has_ki, has_ilimit = integral_settings(robot, joint)
    if not has_ki:
        return {}  # WHY: a board that states no ki cannot say whether it integrates; its integral is left as found
    ki, ilimit = float(getattr(gains, "ki", 0.0) or 0.0), getattr(gains, "ilimit", None)
    integrates = bool(ki) and ilimit != 0.0
    values: dict[str, float] = {}
    if has_ilimit and found.ki:
        # an integrating board: ilimit switches the integral, ki stays as found unless the gains name another
        values[f"{joint}.{ILIMIT}"] = (float(ilimit) if ilimit is not None else float(found.ilimit or 0.0)) if integrates else 0.0
        if integrates and ki != found.ki:
            values[f"{joint}.{KI}"] = ki
    else:
        # no ilimit setting, or ki 0 as found: ki itself switches it
        values[f"{joint}.{KI}"] = ki if integrates else 0.0
        if has_ilimit and integrates and ilimit is not None:
            values[f"{joint}.{ILIMIT}"] = float(ilimit)
    return values


def _gains_of(entry: Any) -> Any:
    from pidtuna import Gains  # noqa: PLC0415

    if isinstance(entry, Mapping):
        ilimit = entry.get("ilimit")
        return Gains(kp=float(entry["kp"]), kd=float(entry["kd"]), ki=float(entry.get("ki") or 0.0), ilimit=None if ilimit is None else float(ilimit))
    return entry


def write_board_gains(robot: Any, gains_by_joint: Mapping[str, Any], *, allow_board_write: bool = False,
                      scale: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Write each joint's EFFECTIVE kp and kd (stored = effective / its command gain scale) and the integral the gains carry (a PD
    gain: the integral off), then read them back; {joint: Gains as the joint now runs them}.

    Refused (`BoardWriteRefused`) on a real board without `allow_board_write`, before any configure. A value that does not read back
    within 1e-12 raises RuntimeError."""
    check_write_allowed(robot, allow_board_write)
    hardware = interface(robot)
    found = read_stored(robot, list(gains_by_joint))
    wanted: dict[str, Any] = {}
    values: dict[str, float] = {}
    for joint, entry in gains_by_joint.items():
        gains = _gains_of(entry)
        if not (math.isfinite(gains.kp) and math.isfinite(gains.kd) and gains.kp >= 0.0 and gains.kd >= 0.0):
            raise ValueError(f"{joint}: kp {gains.kp!r} kd {gains.kd!r} is not a PD a board can run")
        joint_scale = scale_of(scale, joint)
        wanted[joint] = gains
        values[f"{joint}.{KP}"], values[f"{joint}.{KD}"] = gains.kp / joint_scale.kp, gains.kd / joint_scale.kd
        values.update(integral_values(robot, joint, gains, found[joint]))
    if values:
        hardware.configure(**values)
    read = read_board_gains(robot, list(gains_by_joint), scale=scale)
    for joint, gains in wanted.items():
        if not (math.isclose(read[joint].kp, gains.kp, rel_tol=READ_BACK_REL) and math.isclose(read[joint].kd, gains.kd, rel_tol=READ_BACK_REL)):
            raise RuntimeError(f"{joint}: wrote kp {gains.kp!r} kd {gains.kd!r}, the board reads back kp {read[joint].kp!r} kd {read[joint].kd!r}")
    return read


def runs(read: Any, gains: Any, rel_tol: float) -> bool:
    """Whether a board read back (`read`, effective) runs `gains`: kp and kd within `rel_tol`, and the same integral (on with the same
    ki and ilimit, or off). WHY the integral too: memory records the controller the board RUNS (contract §11 R3)."""
    gains = _gains_of(gains)
    if not (math.isclose(read.kp, gains.kp, rel_tol=rel_tol) and math.isclose(read.kd, gains.kd, rel_tol=rel_tol)):
        return False
    if read.integrates != gains.integrates:
        return False
    return not read.integrates or (math.isclose(read.ki, gains.ki, rel_tol=rel_tol) and read.ilimit == gains.ilimit)


def backup_of(robot: Any, joints: Any) -> dict[str, dict[str, float]]:
    """The board's registers now, as memory's `pid_board_backup` holds them: RAW stored values ({joint: {kp, kd}}, plus ki / ilimit
    where the board states them), so a restore puts back exactly what was there whatever the command path's scale."""
    out = {}
    settings = interface(robot).settings()
    for joint, gains in read_stored(robot, joints).items():
        entry = {"kp": gains.kp, "kd": gains.kd}
        if f"{joint}.{KI}" in settings:
            entry["ki"] = gains.ki
        if f"{joint}.{ILIMIT}" in settings:
            entry["ilimit"] = gains.ilimit
        out[joint] = entry
    return out


def write_backup(robot: Any, backup: Mapping[str, Mapping[str, Any]], *, allow_board_write: bool = False) -> dict[str, Any]:
    """Put `backup` ({joint: {kp, kd[, ki, ilimit]}}, raw registers) back on the boards exactly, and read the registers back."""
    check_write_allowed(robot, allow_board_write, "a restore")
    if not backup:
        raise ValueError("there is no board backup to restore (pid_board_backup is empty)")
    settings = interface(robot).settings()
    values: dict[str, float] = {}
    for joint, entry in backup.items():
        values[f"{joint}.{KP}"], values[f"{joint}.{KD}"] = float(entry["kp"]), float(entry["kd"])
        for key, name in (("ki", KI), ("ilimit", ILIMIT)):
            if entry.get(key) is not None and f"{joint}.{name}" in settings:
                values[f"{joint}.{name}"] = float(entry[key])
    interface(robot).configure(**values)
    read = read_stored(robot, list(backup))
    for joint, entry in backup.items():
        if (read[joint].kp, read[joint].kd) != (float(entry["kp"]), float(entry["kd"])):
            raise RuntimeError(f"{joint}: restored kp {entry['kp']!r} kd {entry['kd']!r}, the board reads back {read[joint].kp!r} {read[joint].kd!r}")
    return read


def restore_board_gains(robot: Any, state: Any, *, allow_board_write: bool = False) -> dict[str, Any]:
    """Write memory's `pid_board_backup` (the board's registers right before the skill's latest write) back exactly; {joint: Gains
    as stored}. `state` is a robot_msgs BTState (or anything with a `blackboard`, or the blackboard itself). Moves nothing."""
    blackboard = getattr(state, "blackboard", state)
    backup = blackboard.get("pid_board_backup") if blackboard is not None else None
    return write_backup(robot, dict(backup or {}), allow_board_write=allow_board_write)


__all__ = ["BoardWriteRefused", "FeedforwardOnlyRefused", "GainScale", "backup_of", "board_joints", "check_write_allowed", "integral_settings",
           "integral_values", "read_board_gains", "read_stored", "restore_board_gains", "runs", "scale_of", "simulated", "write_backup",
           "write_board_gains"]
