"""The result of one acceptance test: per-gate status, the verdict rule, and the frozen `robot_acceptance/1` file.

Contract (frozen, shared with Deployment DB, which reads it with the stdlib only):
`${ROBOT_ACCEPTANCE:-~/.local/share/robot_acceptance}/<deployment_id>/<UTC stamp>.json` (history, never overwritten)
plus `latest.json` (same content). Stamp format as robot_bt.preflight: `%Y-%m-%dT%H-%M-%S.%fZ`. The optional
top-level `"model"` key names the typed model; a reader treats a missing key as the rung's base model.

Verdict (bam_rack_twin's vocabulary): gate status is pass | fail | partial | not_run, and not_run is never a pass.
red if any gate (own or child) fails; green if every gate passes and none is stale; else amber. A facility, or a first
install at a site (`first_install`), is green only with a human sign-off in `accepted_by` (Google PRR style).

Additive, optional keys on top of the frozen contract (readers that do not know them ignore them):
- top level: "model" (typed model), "verdict_reason" (why not green, plain words; absent when green), "unit" ({"firmware", "config_hash", "station", "serial"}, each knowable value or
  null; null when nothing is known), "accepted_by" (who signed), "first_install" (true only), "only" (a partial run's
  gate selection; every other tree gate is not_run);
- per gate: "measurements" ([{"name", "value", "unit", "low", "high", "outcome"}], OpenHTF's model: the number, not
  only the colour) and "stale" (true when a stored pass is older than the gate's valid_for_s: amber, never green).

mode "mock" means the tree was ticked on robot_bt's simulated clock with mocked gates: it proves the TREE (order,
stage stops, fault injection, budgets), never the robot. Deployment DB shows it as "tree checked in mock, not run on
the robot". mode "twin" (additive, 2026-12-02): the robot's own driver ran every gate on a simulated plant (sim2real
pendulum_acceptance); it proves the driver and the gates' evaluators, never the robot, and is saved under its own root.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

SCHEMA = "robot_acceptance/1"
STAMP_FORMAT = "%Y-%m-%dT%H-%M-%S.%fZ"
STATUSES = ("pass", "fail", "partial", "not_run")
VERDICTS = ("green", "amber", "red")
MODES = ("mock", "real", "twin")  # twin: a robot driver on a simulated plant (sim first): never the robot


def root() -> Path:
    """$ROBOT_ACCEPTANCE, else ~/.local/share/robot_acceptance (read at call time, so tests can move it)."""
    return Path(os.environ.get("ROBOT_ACCEPTANCE") or "~/.local/share/robot_acceptance").expanduser()


def latest_path(deployment_id: str) -> Path:
    return root() / deployment_id / "latest.json"


@dataclass(frozen=True)
class GateResult:
    id: str
    subject: str
    title: str
    stage: str
    status: str
    evidence: dict = field(default_factory=dict)
    duration_s: float = 0.0
    budget_s: float = 0.0
    measurements: tuple = ()  # ({"name", "value", "unit", "low", "high", "outcome"}, ...)
    stale: bool = False

    def __post_init__(self):
        if self.status not in STATUSES:
            raise ValueError(f"{self.id}: status {self.status!r} not in {STATUSES}")

    def to_json(self) -> dict:
        return {"id": self.id, "subject": self.subject, "title": self.title, "stage": self.stage,
                "status": self.status, "evidence": self.evidence, "duration_s": self.duration_s,
                "budget_s": self.budget_s,
                **({"measurements": [dict(m) for m in self.measurements]} if self.measurements else {}),
                **({"stale": True} if self.stale else {})}

    @classmethod
    def from_json(cls, data: dict) -> "GateResult":
        return cls(data["id"], data["subject"], data["title"], data["stage"], data["status"],
                   dict(data.get("evidence") or {}), float(data.get("duration_s") or 0.0),
                   float(data.get("budget_s") or 0.0), tuple(dict(m) for m in data.get("measurements") or ()),
                   bool(data.get("stale", False)))


def verdict_of(statuses, stale=()) -> str:
    """red if any fail; green if all pass (and there is at least one) and none is stale; else amber."""
    statuses = list(statuses)
    if "fail" in statuses:
        return "red"
    if statuses and all(s == "pass" for s in statuses) and not any(stale):
        return "green"
    return "amber"


UNIT_KEYS = ("firmware", "config_hash", "station", "serial")


@dataclass(frozen=True)
class ChildResult:
    deployment: str
    rung: str
    verdict: str

    def to_json(self) -> dict:
        return {"deployment": self.deployment, "rung": self.rung, "verdict": self.verdict}


@dataclass(frozen=True)
class AcceptanceResult:
    deployment: str
    rung: str
    mode: str
    gates: tuple[GateResult, ...]
    duration_s: float
    budget_s: float
    stamp: str = ""
    model: str | None = None
    children: tuple[ChildResult, ...] = ()
    injected: tuple[str, ...] = ()
    unit: dict | None = None  # {"firmware", "config_hash", "station", "serial"}: what is knowable, else null
    accepted_by: str | None = None  # the human sign-off
    first_install: bool = False  # the first install at a site: needs accepted_by to be green
    only: tuple[str, ...] = ()  # a partial run's selection (run_acceptance_test only=): every other tree gate is not_run

    @property
    def needs_sign_off(self) -> bool:
        return self.rung == "facility" or self.first_install

    @property
    def verdict(self) -> str:
        verdict = verdict_of([g.status for g in self.gates], [g.stale for g in self.gates])
        if verdict == "green" and self.needs_sign_off and not self.accepted_by:
            return "amber"  # WHY: nobody signed; a facility is never accepted by a machine alone
        return verdict

    @property
    def verdict_reason(self) -> str | None:
        """Why the verdict is not green, in plain words (None when green). WHY (Zach's North Shore file read amber with
        0 fail, 0 partial, 0 not_run): an amber must say what keeps it from green."""
        if self.verdict == "green":
            return None
        reasons = []
        failed = [g.id for g in self.gates if g.status == "fail"]
        if failed:
            reasons.append(f"{len(failed)} failed: {', '.join(failed[:8])}{' ...' if len(failed) > 8 else ''}")
        for status in ("partial", "not_run"):
            n = sum(1 for g in self.gates if g.status == status)
            if n:
                empty = sum(1 for g in self.gates if g.status == status
                            and "slot is empty" in str(g.evidence.get("reason", "")))
                reasons.append(f"{n} {status.replace('_', ' ')}" + (f" ({empty} of them in empty slots)" if empty else ""))
        stale = [g.id for g in self.gates if g.stale]
        if stale:
            reasons.append(f"{len(stale)} stale (older than valid_for_s): {', '.join(stale[:8])}")
        if self.needs_sign_off and not self.accepted_by:
            reasons.append("no human sign-off (accepted_by)" + (": a facility needs one" if self.rung == "facility"
                                                                 else ": a first install needs one"))
        if not self.gates:
            reasons.append("no gates")
        return "; ".join(reasons)

    @property
    def counts(self) -> dict[str, int]:
        return {s: sum(1 for g in self.gates if g.status == s) for s in STATUSES}

    def gate(self, gate_id: str) -> GateResult:
        return next(g for g in self.gates if g.id == gate_id)

    def to_json(self) -> dict:
        out = {"schema": SCHEMA, "deployment": self.deployment, "rung": self.rung}
        if self.model is not None:
            out["model"] = self.model
        out.update({"stamp": self.stamp, "mode": self.mode, "verdict": self.verdict,
                    "duration_s": self.duration_s, "budget_s": self.budget_s, "counts": self.counts,
                    "gates": [g.to_json() for g in self.gates], "children": [c.to_json() for c in self.children],
                    "injected": list(self.injected),
                    "unit": None if self.unit is None else {k: self.unit.get(k) for k in UNIT_KEYS}})
        if self.verdict_reason:
            out["verdict_reason"] = self.verdict_reason
        if self.accepted_by:
            out["accepted_by"] = self.accepted_by
        if self.first_install:
            out["first_install"] = True
        if self.only:
            out["only"] = list(self.only)
        return out

    @classmethod
    def from_json(cls, data: dict) -> "AcceptanceResult":
        if data.get("schema") != SCHEMA:
            raise ValueError(f"not a {SCHEMA} file: schema {data.get('schema')!r}")
        return cls(deployment=data["deployment"], rung=data["rung"], mode=data["mode"],
                   gates=tuple(GateResult.from_json(g) for g in data["gates"]),
                   duration_s=float(data["duration_s"]), budget_s=float(data["budget_s"]), stamp=data["stamp"],
                   model=data.get("model"),
                   children=tuple(ChildResult(c["deployment"], c["rung"], c["verdict"]) for c in data.get("children", [])),
                   injected=tuple(data.get("injected", [])), unit=data.get("unit"),
                   accepted_by=data.get("accepted_by"), first_install=bool(data.get("first_install", False)),
                   only=tuple(data.get("only", ())))

    def save(self) -> Path:
        """Stamp and write `<root>/<deployment>/<stamp>.json` (history) and `latest.json`. Returns the stamped path."""
        stamp = self.stamp or now_stamp()
        folder = root() / self.deployment
        folder.mkdir(parents=True, exist_ok=True)
        text = json.dumps({**self.to_json(), "stamp": stamp}, indent=2, default=str) + "\n"
        stamped = folder / f"{stamp}.json"
        stamped.write_text(text)
        (folder / "latest.json").write_text(text)
        return stamped


def now_stamp() -> str:
    return datetime.fromtimestamp(time.time(), UTC).strftime(STAMP_FORMAT)


def load_latest(deployment_id: str) -> AcceptanceResult | None:
    path = latest_path(deployment_id)
    if not path.exists():
        return None
    return AcceptanceResult.from_json(json.loads(path.read_text()))


__all__ = ["AcceptanceResult", "ChildResult", "GateResult", "MODES", "SCHEMA", "STAMP_FORMAT", "STATUSES", "UNIT_KEYS",
           "VERDICTS",
           "latest_path", "load_latest", "now_stamp", "root", "verdict_of"]
