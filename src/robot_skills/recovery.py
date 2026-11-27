"""Recover to the deployment's Ready state using its configured executor."""

from collections.abc import Callable, Mapping
from types import MappingProxyType

from .recovery_result import RecoveryResult


def recover_to_ready(execute: Callable[[], Mapping[str, object]]) -> RecoveryResult:
    """Run a recovery executor once and surface its terminal result and evidence.

    The executor owns motion and validation. Its report must contain a nonempty
    string under `result` and use `READY` when it verifies its Ready criterion.
    Execution errors propagate so the deployment can apply its own fault policy.
    """
    evidence = dict(execute())
    detail = evidence.get("result")
    if not isinstance(detail, str) or not detail.strip():
        raise ValueError("Recovery executor must report a nonempty 'result' string")

    # WHY: A nonempty result also covers refusals and partial runs. Only the
    # executor's explicit Ready result can let a caller proceed.
    return RecoveryResult(detail == "READY", detail, MappingProxyType(evidence))
