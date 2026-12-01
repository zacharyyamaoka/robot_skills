"""CaptureBackground: capture the empty-belt background map as a stateful skill (start / tick / halt).

The work is world_model's: a background builder that integrates the live depth stream at frame rate (bam_ws
``bam_belt_background.BackgroundBuilder``) and saves each finished map as a new version. This skill only owns the request:

- on start it sends ``start()``; on every tick it reads ``status()``: building -> RUNNING, done -> SUCCESS, refused / cancelled
  -> FAILURE (the builder's ``why`` is kept on ``self.why``);
- halted while RUNNING it sends ``cancel()``, so nothing is saved.

WHY a request client and not the builder: the client is three verbs over plain data (``start``, ``status``, ``cancel``, each
returning an object with ``.state`` and ``.why``). v1 is an in-process call (``bam_belt_background.InProcessBackgroundRequests``);
a like_keras component can stand behind the same three verbs later without this skill changing. Nothing here imports the
builder, numpy or a camera (tests/test_layers.py: a skill imports vocabulary only).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from ..stateful import FAILURE, RUNNING, SUCCESS, StatefulSkill


class BackgroundRequests(Protocol):
    """What CaptureBackground talks to. Each verb returns the builder's status: ``.state`` in {"idle", "building", "done",
    "refused", "cancelled"} and ``.why``."""

    def start(self) -> Any: ...
    def status(self) -> Any: ...
    def cancel(self) -> Any: ...


_ANSWER = {"building": RUNNING, "done": SUCCESS}


@dataclass(frozen=True)
class CaptureBackground(StatefulSkill):
    requests: BackgroundRequests = field(compare=False, repr=False)

    def _answer(self, reply: Any) -> str:
        state = getattr(reply, "state", None)
        why = getattr(reply, "why", "") or ""
        self._set(self.status, f"{state}: {why}" if why else str(state))
        return _ANSWER.get(state, FAILURE)

    def on_start(self) -> str:
        return self._answer(self.requests.start())

    def on_running(self) -> str:
        return self._answer(self.requests.status())

    def on_halted(self) -> None:
        self._answer(self.requests.cancel())


__all__ = ["BackgroundRequests", "CaptureBackground"]
