"""The operator: a person at the cell a skill can ask to do something with their hands (clamp a weighed mass, remove it), as one part of
the cell, injected like the camera (`robot.operator`), never found by a leaf.

    operator.ask(key, prompt, now_s)      # post the prompt; never blocks
    operator.answer(key, now_s)           # their reply (text), or None while unanswered
    operator.withdraw(key, now_s)         # take the prompt down (answered, timed out or halted)

Three implementations:
- `ScriptedOperator`: tests and twins. Rules say which prompt is answered what, after how long on the caller's clock, and what the
  person's hands do when they answer (`act`: clamp the weight in a simulated claw). A rule with `answer=None` never answers.
- `FileOperator`: a rig. The prompt is `<folder>/prompt.json`; anything that writes `<folder>/answer.json` ({"key", "answer"}) answers it:
  a person with an editor, a page, a phone. WHY files: no server to keep up, and the prompt survives the process that asked.
- `ConsoleOperator`: a rig run from a terminal; the prompt is printed and a line typed on stdin answers it (read on a daemon thread).

WHY a part and not a blocking input() (Zach, Daily Note 2026-12-02: "there can be like 5 min timeout set where it fails if the user
doesn't do it and you continue onto like other calibrations (just like prusa...)"): the leaf that asks (`AskOperator`) answers RUNNING
while it waits, so the tree keeps its clock, its timeout and its halt; the same tree waits on a person, a script or a page.
"""

from __future__ import annotations

import json
import sys
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


def no_answer_reason(timeout_s: float) -> str:
    """What a prompt nobody answered within `timeout_s` reads as: "no answer in 5 min" for the default 300 s."""
    minutes = float(timeout_s) / 60.0
    return f"no answer in {minutes:g} min" if minutes >= 1.0 else f"no answer in {float(timeout_s):g} s"


NO_ANSWER = "no answer in"  # every no_answer_reason starts so (a calibration step it stopped is "skipped", not "failed")


class Operator(Protocol):
    def ask(self, key: str, prompt: str, now_s: float) -> None: ...
    def answer(self, key: str, now_s: float) -> str | None: ...
    def withdraw(self, key: str, now_s: float | None = None) -> None: ...


@dataclass(frozen=True)
class OperatorRule:
    """A scripted person: a prompt containing `match` (any case) is answered `answer` `after_s` seconds after it was asked, on the
    caller's clock, and `act()` runs once at that moment (what their hands do). `answer=None`: never answered."""

    match: str
    answer: str | None
    after_s: float = 5.0
    act: Callable[[], None] | None = None


class ScriptedOperator:
    """Answers by its rules (`OperatorRule`); a prompt no rule matches is never answered. Keeps what happened: `asked` (now_s, key,
    prompt), `answered` (now_s, key, answer), `withdrawn` (now_s, key)."""

    def __init__(self, rules: Sequence[OperatorRule] = ()):
        self.rules = tuple(rules)
        self.asked: list[tuple[float, str, str]] = []
        self.answered: list[tuple[float, str, str]] = []
        self.withdrawn: list[tuple[float | None, str]] = []
        self._open: dict[str, tuple[float, OperatorRule | None]] = {}
        self._done: dict[str, str] = {}

    def ask(self, key: str, prompt: str, now_s: float) -> None:
        rule = next((rule for rule in self.rules if rule.match.lower() in prompt.lower()), None)
        self._open[key] = (float(now_s), rule)
        self.asked.append((float(now_s), key, prompt))

    def answer(self, key: str, now_s: float) -> str | None:
        if key in self._done:
            return self._done[key]
        asked_s, rule = self._open.get(key, (None, None))
        if rule is None or rule.answer is None or float(now_s) < asked_s + rule.after_s:
            return None
        if rule.act is not None:
            rule.act()
        self._done[key] = rule.answer
        self.answered.append((float(now_s), key, rule.answer))
        return rule.answer

    def withdraw(self, key: str, now_s: float | None = None) -> None:
        if self._open.pop(key, None) is not None:
            self.withdrawn.append((None if now_s is None else float(now_s), key))


class FileOperator:
    """A prompt in `<folder>/prompt.json` ({"key", "prompt", "asked_s"}); answered by `<folder>/answer.json` ({"key", "answer"}) for that
    key. Withdrawing removes the prompt (and a stale answer)."""

    def __init__(self, folder: str | Path):
        self.folder = Path(folder)

    def ask(self, key: str, prompt: str, now_s: float) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / "answer.json").unlink(missing_ok=True)
        temporary = self.folder / "prompt.json.tmp"
        temporary.write_text(json.dumps({"key": key, "prompt": prompt, "asked_s": float(now_s)}, indent=1) + "\n")
        temporary.replace(self.folder / "prompt.json")

    def answer(self, key: str, now_s: float) -> str | None:
        path = self.folder / "answer.json"
        try:
            reply = json.loads(path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return None
        return str(reply.get("answer", "")) if reply.get("key") == key else None

    def withdraw(self, key: str, now_s: float | None = None) -> None:
        prompt = self.folder / "prompt.json"
        try:
            if json.loads(prompt.read_text()).get("key") == key:
                prompt.unlink()
                (self.folder / "answer.json").unlink(missing_ok=True)
        except (FileNotFoundError, json.JSONDecodeError):
            pass


class ConsoleOperator:
    """The prompt on stdout; the next line typed on stdin answers the open prompt (a daemon thread reads it, so nothing blocks)."""

    def __init__(self, stream_in=None, stream_out=None):
        self._in = stream_in or sys.stdin
        self._out = stream_out or sys.stdout
        self._lines: list[str] = []
        self._key: str | None = None
        self._lock = threading.Lock()
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def _read(self) -> None:
        for line in self._in:
            with self._lock:
                self._lines.append(line.rstrip("\n"))

    def ask(self, key: str, prompt: str, now_s: float) -> None:
        with self._lock:
            self._key, self._lines = key, []
        print(f"\n[operator] {prompt}\n> ", end="", file=self._out, flush=True)

    def answer(self, key: str, now_s: float) -> str | None:
        with self._lock:
            return self._lines[0] if key == self._key and self._lines else None

    def withdraw(self, key: str, now_s: float | None = None) -> None:
        with self._lock:
            if self._key == key:
                self._key = None


__all__ = ["NO_ANSWER", "ConsoleOperator", "FileOperator", "Operator", "OperatorRule", "ScriptedOperator", "no_answer_reason"]
