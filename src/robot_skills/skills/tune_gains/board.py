"""The board's gains: read, written and restored as settings of the robot's joint `HardwareInterface` (contract §6).

    read_board_gains(robot)                                  # {joint: Gains}, read back from robot.joints.settings()
    write_board_gains(robot, {joint: gains}, allow_board_write=...)   # configure, then read back
    restore_board_gains(robot, state, allow_board_write=...)          # memory's pid_board_backup, exactly

A joint's gains are the settings "<joint>.kp_nm_rad" and "<joint>.kd_nm_s_rad" (SI at the output). A board that also exposes
"<joint>.ki_nm_rad_s" and "<joint>.ilimit_nm" is written integrator-free: ilimit 0 where ki is set (pidtuna's board_spelling), else ki 0.

WHY refused before anything (Zach, 2026-12-02, "drop and run on the robot"; contract §6): on a backend that is not simulated, every
write (tuned, memory, proposal, restore) raises `BoardWriteRefused` unless the caller passed `allow_board_write`, and it raises before
any configure reaches the board. A simulated backend's board is a model, so it needs no flag.

WHY no motion here: a gain write is a configuration, not a command. Nothing in this module sends a joint command.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

KP, KD, KI, ILIMIT = "kp_nm_rad", "kd_nm_s_rad", "ki_nm_rad_s", "ilimit_nm"
READ_BACK_REL = 1e-12  # a write that does not read back this close is refused as not done


class BoardWriteRefused(RuntimeError):
    """A gain write to a board that is not simulated, without `allow_board_write`: nothing was configured."""


class FeedforwardOnlyRefused(RuntimeError):
    """FF-only (kp = kd = 0) asked of a board that is not simulated: nothing moved."""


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


def _plain(value: Any) -> float:
    from dataclass_values import plain  # noqa: PLC0415  WHY lazy: robot_msgs' dependency, as settings() returns its Values

    return float(plain(value))


def board_joints(robot: Any) -> tuple[str, ...]:
    """The joints whose board states kp and kd as settings."""
    settings = interface(robot).settings()
    return tuple(joint for joint in interface(robot).joint_names if f"{joint}.{KP}" in settings and f"{joint}.{KD}" in settings)


def read_board_gains(robot: Any, joints: Any = None) -> dict[str, Any]:
    """{joint: pidtuna Gains} as the boards report them now (kp, kd; ki and ilimit where the board states them)."""
    from pidtuna import Gains  # noqa: PLC0415

    settings = interface(robot).settings()
    names = board_joints(robot) if joints is None else tuple(joints)
    out = {}
    for joint in names:
        if f"{joint}.{KP}" not in settings or f"{joint}.{KD}" not in settings:
            raise KeyError(f"the board of {joint!r} states no {joint}.{KP} / {joint}.{KD} setting")
        ki = _plain(settings[f"{joint}.{KI}"]) if f"{joint}.{KI}" in settings else 0.0
        ilimit = _plain(settings[f"{joint}.{ILIMIT}"]) if f"{joint}.{ILIMIT}" in settings else None
        out[joint] = Gains(kp=_plain(settings[f"{joint}.{KP}"]), kd=_plain(settings[f"{joint}.{KD}"]), ki=ki, ilimit=ilimit)
    return out


def pd_values(robot: Any, joint: str, kp: float, kd: float) -> dict[str, float]:
    """The settings that make `joint`'s board run kp, kd and no integrator.

    WHY ilimit 0 rather than ki 0 where the board has both (Zach, 2026-12-02: PD only, no integrator): moteus holds the integral to
    +-ilimit, so ilimit 0 switches it off whatever ki is, the same controller pidtuna's `board_spelling` sends."""
    settings = interface(robot).settings()
    values = {f"{joint}.{KP}": float(kp), f"{joint}.{KD}": float(kd)}
    has_ki, has_ilimit = f"{joint}.{KI}" in settings, f"{joint}.{ILIMIT}" in settings
    if has_ki and _plain(settings[f"{joint}.{KI}"]) != 0.0:
        if has_ilimit:
            values[f"{joint}.{ILIMIT}"] = 0.0
        else:
            values[f"{joint}.{KI}"] = 0.0
    return values


def _gains_of(entry: Any) -> tuple[float, float]:
    if isinstance(entry, Mapping):
        return float(entry["kp"]), float(entry["kd"])
    return float(entry.kp), float(entry.kd)


def write_board_gains(robot: Any, gains_by_joint: Mapping[str, Any], *, allow_board_write: bool = False) -> dict[str, Any]:
    """Write each joint's kp and kd (PD only), then read them back; {joint: Gains as read back}.

    Refused (`BoardWriteRefused`) on a real board without `allow_board_write`, before any configure. A value that does not read back
    within 1e-12 raises RuntimeError."""
    check_write_allowed(robot, allow_board_write)
    hardware = interface(robot)
    values: dict[str, float] = {}
    for joint, entry in gains_by_joint.items():
        kp, kd = _gains_of(entry)
        if not (math.isfinite(kp) and math.isfinite(kd) and kp >= 0.0 and kd >= 0.0):
            raise ValueError(f"{joint}: kp {kp!r} kd {kd!r} is not a PD a board can run")
        values.update(pd_values(robot, joint, kp, kd))
    if values:
        hardware.configure(**values)
    read = read_board_gains(robot, list(gains_by_joint))
    for joint, entry in gains_by_joint.items():
        kp, kd = _gains_of(entry)
        if not (math.isclose(read[joint].kp, kp, rel_tol=READ_BACK_REL) and math.isclose(read[joint].kd, kd, rel_tol=READ_BACK_REL)):
            raise RuntimeError(f"{joint}: wrote kp {kp!r} kd {kd!r}, the board reads back kp {read[joint].kp!r} kd {read[joint].kd!r}")
    return read


def backup_of(robot: Any, joints: Any) -> dict[str, dict[str, float]]:
    """The board's gains now, as memory's `pid_board_backup` holds them ({joint: {kp, kd}}, plus ki / ilimit where stated)."""
    out = {}
    for joint, gains in read_board_gains(robot, joints).items():
        entry = {"kp": gains.kp, "kd": gains.kd}
        settings = interface(robot).settings()
        if f"{joint}.{KI}" in settings:
            entry["ki"] = gains.ki
        if f"{joint}.{ILIMIT}" in settings:
            entry["ilimit"] = gains.ilimit
        out[joint] = entry
    return out


def write_backup(robot: Any, backup: Mapping[str, Mapping[str, Any]], *, allow_board_write: bool = False) -> dict[str, Any]:
    """Put `backup` ({joint: {kp, kd[, ki, ilimit]}}) back on the boards exactly, and read it back."""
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
    read = read_board_gains(robot, list(backup))
    for joint, entry in backup.items():
        if (read[joint].kp, read[joint].kd) != (float(entry["kp"]), float(entry["kd"])):
            raise RuntimeError(f"{joint}: restored kp {entry['kp']!r} kd {entry['kd']!r}, the board reads back {read[joint].kp!r} {read[joint].kd!r}")
    return read


def restore_board_gains(robot: Any, state: Any, *, allow_board_write: bool = False) -> dict[str, Any]:
    """Write memory's `pid_board_backup` (the board's gains right before the skill's latest write) back exactly; {joint: Gains}.

    `state` is a robot_msgs BTState (or anything with a `blackboard`, or the blackboard itself). Moves nothing."""
    blackboard = getattr(state, "blackboard", state)
    backup = blackboard.get("pid_board_backup") if blackboard is not None else None
    return write_backup(robot, dict(backup or {}), allow_board_write=allow_board_write)


__all__ = ["BoardWriteRefused", "FeedforwardOnlyRefused", "backup_of", "board_joints", "check_write_allowed", "pd_values",
           "read_board_gains", "restore_board_gains", "simulated", "write_backup", "write_board_gains"]
