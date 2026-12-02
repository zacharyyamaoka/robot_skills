"""The targets file: the calibrated model the PD tune is handed, one pidtuna `Servo` per joint (contract §2).

    save_targets(path, [servo, ...])      # schema "robot_skills/pid-targets-1"
    load_targets(path)[joint] == servo    # field for field
    model_digest(path)                    # first 16 hex of sha256 of the file's canonical JSON

WHY read-only (Zach, 2026-12-02: kinematics and inertia are already calibrated, so the tuner may NOT touch the model, only the PD
parameters): nothing in the skill writes this file. Its digest is the `model_version` of every ledger record and the `model_digest` in
memory, so a new calibration (a new file) is what makes the bench tune again, and a re-identification is only ever reported as drift.

WHY the whole Servo, gains included: the round trip is exact (`load_targets(p)[j] == servo`), but the skill never reads those gains;
the as-found gains always come from the board (`board.read_board_gains`).

JSON has no NaN or infinity, so a non-finite float is written as {"float": "nan" | "inf" | "-inf"}; NaN comes back as `math.nan`
itself, the object pidtuna's dataclass defaults hold, so a default NaN field still compares equal after the round trip.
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


def save_targets(path: str | Path, servos: Iterable[Any] | Mapping[str, Any]) -> Path:
    """Write the targets file: one pidtuna `Servo` per joint (a list, or a mapping joint -> Servo), keyed by `Servo.name`."""
    items = list(servos.values()) if isinstance(servos, Mapping) else list(servos)
    names = [servo.name for servo in items]
    if len(set(names)) != len(names):
        raise ValueError(f"one entry per joint: {names}")
    document = {"schema": SCHEMA, "joints": {servo.name: servo_document(servo) for servo in items}}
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


def model_digest(path: str | Path) -> str:
    """The model's version: first 16 hex of sha256 of the file's canonical JSON (sorted keys, no spaces)."""
    canonical = json.dumps(json.loads(Path(path).read_text()), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


__all__ = ["SCHEMA", "load_targets", "model_digest", "save_targets", "servo_document", "servo_from_document"]
