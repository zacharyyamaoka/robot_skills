"""The targets file: the calibrated model the PD tune is handed, one pidtuna `Servo` per joint (contract §2).

    save_targets(path, [servo, ...], command_gain_scale={joint: {"kp": 2.0, "kd": 2.0}})   # schema "robot_skills/pid-targets-1"
    load_targets(path)[joint] == servo    # field for field
    load_gain_scales(path)[joint]         # the command path's GainScale (contract §11 R4; 1.0 when the entry states none)
    load_policies(path)[joint]            # the joint's objective / keep_gate / why (contract §11 R6; defaults when unstated)
    model_digest(path)                    # first 16 hex of sha256 of the file's canonical JSON

WHY read-only (Zach, 2026-12-02: kinematics and inertia are already calibrated, so the tuner may NOT touch the model, only the PD
parameters): nothing in the skill writes this file. Its digest is the `model_version` of every ledger record and the `model_digest` in
memory, so a new calibration (a new file) is what makes the bench tune again, and a re-identification is only ever reported as drift.

WHY the whole Servo, gains included: the round trip is exact (`load_targets(p)[j] == servo`), but the skill never reads those gains;
the as-found gains always come from the board (`board.read_board_gains`).

WHY `command_gain_scale` beside the Servo (contract §11 R4): a deployment's command path may multiply the board's stored gains (the
CAN 11 runner: kp and kd x 2.0); pidtuna's Servo has no field for it, so an entry carries it as its own key, {kp, kd}, written only when
it is not 1.0. It is part of the file, so it is part of the model digest: a new command path re-tunes.

JSON has no NaN or infinity, so a non-finite float is written as {"float": "nan" | "inf" | "-inf"}; NaN comes back as `math.nan`
itself, the object pidtuna's dataclass defaults hold. (On Python >= 3.13 a dataclass compares its fields with ==, so a PlantModel with a
NaN field never equals a copy of itself, however exact the copy; field for field, every value is the one saved.)
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import types
import typing
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

SCHEMA = "robot_skills/pid-targets-1"
SCALE_KEY = "command_gain_scale"  # an entry's optional {kp, kd}: the command path's multiplier on the board's stored gains
# contract §11 R6: an entry's own policy - `objective` (pidtuna Objective fields over the run's pid_objective), `keep_gate` (the bounds a
# kept as-found must pass, R5) and `why` (whose words set them)
OBJECTIVE_KEY, KEEP_GATE_KEY, WHY_KEY = "objective", "keep_gate", "why"
KEEP_GATE_DEFAULT = ("gain margin", "dead band")
KEEP_GATE_BOUNDS = ("gain margin", "dead band", "damping band")


def _encode(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {field.name: _encode(getattr(value, field.name)) for field in dataclasses.fields(value)}
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float) or hasattr(value, "item"):
        number = float(value)
        if math.isnan(number):
            return {"float": "nan"}
        if math.isinf(number):
            return {"float": "inf" if number > 0 else "-inf"}
        return number
    if isinstance(value, Mapping):
        return {str(key): _encode(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_encode(item) for item in value]
    raise TypeError(f"a targets file holds numbers, text and pidtuna dataclasses, not {type(value).__name__}")


def _number(value: Any) -> Any:
    if isinstance(value, Mapping) and set(value) == {"float"}:
        return math.nan if value["float"] == "nan" else float(value["float"])
    return value


def _decode(kind: Any, value: Any) -> Any:
    """`value` (JSON) as the annotated `kind` of a pidtuna dataclass field."""
    value = _number(value)
    if value is None:
        return None
    origin = typing.get_origin(kind)
    if origin is typing.Union or origin is types.UnionType:
        options = [option for option in typing.get_args(kind) if option is not type(None)]
        return _decode(options[0], value) if len(options) == 1 else value
    if dataclasses.is_dataclass(kind):
        return _dataclass(kind, value)
    if origin is tuple:
        return tuple(_decode(Any, item) if isinstance(item, list) else _number(item) for item in value)
    if origin in (Mapping, dict) or kind in (dict, Mapping):
        return {key: tuple(_number(item) for item in entry) if isinstance(entry, list) else _number(entry) for key, entry in value.items()}
    if kind is Any and isinstance(value, list):
        return tuple(_decode(Any, item) for item in value)
    if kind is float:
        return float(value)
    return value


def _dataclass(kind: type, document: Mapping[str, Any]) -> Any:
    hints = typing.get_type_hints(kind)
    values = {}
    for field in dataclasses.fields(kind):
        if field.name in document:
            values[field.name] = _decode(hints.get(field.name, Any), document[field.name])
    return kind(**values)


def _servo_type() -> type:
    from pidtuna import Servo  # noqa: PLC0415

    return Servo


def _loop_type() -> type:
    from pidtuna.analytic import LoopModel  # noqa: PLC0415

    return LoopModel


def servo_document(servo: Any) -> dict[str, Any]:
    """One joint's entry: every field of the pidtuna `Servo`, the stated loop (an `analytic.LoopModel`) under "loop"."""
    return _encode(servo)


def servo_from_document(document: Mapping[str, Any]) -> Any:
    servo_type, loop_type = _servo_type(), _loop_type()
    loop = document.get("loop")
    # WHY by hand: Servo.loop is annotated Any (pidtuna keeps analytic out of types), so its type is not in the hints
    servo = _dataclass(servo_type, {key: value for key, value in document.items() if key != "loop"})
    return dataclasses.replace(servo, loop=None if loop is None else _dataclass(loop_type, loop))


def save_targets(path: str | Path, servos: Iterable[Any] | Mapping[str, Any], *, command_gain_scale: Mapping[str, Any] | None = None,
                 policy: Mapping[str, Mapping[str, Any]] | None = None) -> Path:
    """Write the targets file: one pidtuna `Servo` per joint (a list, or a mapping joint -> Servo), keyed by `Servo.name`, each
    joint's `command_gain_scale` ({joint: {kp, kd}} or GainScale) where it is not 1.0, and each joint's `policy` ({joint: {objective,
    keep_gate, why}}, contract §11 R6) where given."""
    from .board import GainScale  # noqa: PLC0415

    items = list(servos.values()) if isinstance(servos, Mapping) else list(servos)
    names = [servo.name for servo in items]
    if len(set(names)) != len(names):
        raise ValueError(f"one entry per joint: {names}")
    unknown = sorted(set(command_gain_scale or {}) - set(names))
    if unknown:
        raise ValueError(f"command_gain_scale names {unknown}, which are not joints of the file ({names})")
    document = {"schema": SCHEMA, "joints": {servo.name: servo_document(servo) for servo in items}}
    for joint, value in (command_gain_scale or {}).items():
        scale = GainScale.of(value)
        if not scale.unit:
            document["joints"][joint][SCALE_KEY] = scale.as_dict()
    for joint, entry in (policy or {}).items():
        if joint not in names:
            raise ValueError(f"policy names {joint!r}, which is not a joint of the file ({names})")
        document["joints"][joint].update(_policy_document(joint, entry))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # WHY not sorted: the joints keep the order they were given in (a bench tunes them in that order)
    path.write_text(json.dumps(document, indent=1) + "\n")
    return path


def load_targets(path: str | Path) -> dict[str, Any]:
    """{joint: pidtuna Servo}, in the file's order. Read-only: the skill never writes this file."""
    document = json.loads(Path(path).read_text())
    if document.get("schema") != SCHEMA:
        raise ValueError(f"{path}: not a {SCHEMA} file (schema {document.get('schema')!r})")
    return {joint: servo_from_document(entry) for joint, entry in document["joints"].items()}


def load_gain_scales(path: str | Path) -> dict[str, Any]:
    """{joint: board.GainScale}: what the deployment's command path multiplies each board's stored kp and kd by (1.0 when unstated)."""
    from .board import GainScale  # noqa: PLC0415

    document = json.loads(Path(path).read_text())
    if document.get("schema") != SCHEMA:
        raise ValueError(f"{path}: not a {SCHEMA} file (schema {document.get('schema')!r})")
    return {joint: GainScale.of(entry.get(SCALE_KEY)) for joint, entry in document["joints"].items()}


def _policy_document(joint: str, entry: Mapping[str, Any]) -> dict[str, Any]:
    unknown = sorted(set(entry) - {OBJECTIVE_KEY, KEEP_GATE_KEY, WHY_KEY})
    if unknown:
        raise ValueError(f"{joint}: {unknown} are not policy keys ({OBJECTIVE_KEY}, {KEEP_GATE_KEY}, {WHY_KEY})")
    gate = entry.get(KEEP_GATE_KEY)
    if gate is not None and not set(gate) <= set(KEEP_GATE_BOUNDS):
        raise ValueError(f"{joint}: keep_gate {list(gate)} names a bound that is not one of {list(KEEP_GATE_BOUNDS)}")
    return {key: (list(value) if key == KEEP_GATE_KEY else value) for key, value in entry.items()}


def load_policies(path: str | Path) -> dict[str, dict[str, Any]]:
    """{joint: {objective: dict | None, keep_gate: tuple, why: str | None}} (contract §11 R6; the defaults when the entry states none)."""
    document = json.loads(Path(path).read_text())
    if document.get("schema") != SCHEMA:
        raise ValueError(f"{path}: not a {SCHEMA} file (schema {document.get('schema')!r})")
    out = {}
    for joint, entry in document["joints"].items():
        stated = _policy_document(joint, {key: entry[key] for key in (OBJECTIVE_KEY, KEEP_GATE_KEY, WHY_KEY) if key in entry})
        out[joint] = {"objective": stated.get(OBJECTIVE_KEY), "keep_gate": tuple(stated.get(KEEP_GATE_KEY) or KEEP_GATE_DEFAULT),
                      "why": stated.get(WHY_KEY)}
    return out


def model_digest(path: str | Path) -> str:
    """The model's version: first 16 hex of sha256 of the file's canonical JSON (sorted keys, no spaces)."""
    canonical = json.dumps(json.loads(Path(path).read_text()), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


__all__ = ["KEEP_GATE_BOUNDS", "KEEP_GATE_DEFAULT", "SCALE_KEY", "SCHEMA", "load_gain_scales", "load_policies", "load_targets", "model_digest", "save_targets", "servo_document", "servo_from_document"]
