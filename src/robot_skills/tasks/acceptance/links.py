"""Linked deployments, read from Deployment DB's one stdlib file: slots, the unit in each slot, a unit's results.

WHY read by path (no import of deployment_db): deployment_db's package pulls in MuJoCo and like_keras; its
`links.py` is stdlib only so this reads the one source of slots and installs (`installs.jsonl`) without a copy.
`$DEPLOYMENT_DB_LINKS` names the file; else the bam_ws checkout's. Missing: no slots are known, and a child's isolated
gates fall back to the child deployment's own stored result.

Evidence follows the unit (zach_brain "Linked Deployments — Five Proposals ... (2026-11-30)", Proposal 3): a bigger
deployment reads a slot's isolated gates from the newest stored result whose `unit.serial` is the unit installed in
that slot now. Zach: "if we test the things in isolation, which I would consider like a temporary deployment almost":
the bench run of pendulum_can11 is that temporary deployment, and its file carries the unit's serial.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

from .result import AcceptanceResult, root

DEFAULT = Path("/home/bam/bam_ws/src/dev/deployment-db/src/deployment_db/links.py")


def links_path() -> Path:
    return Path(os.environ.get("DEPLOYMENT_DB_LINKS") or DEFAULT)


@lru_cache(maxsize=4)
def _load(path: str):
    spec = importlib.util.spec_from_file_location("deployment_db_links", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # WHY: dataclasses look their module up while the class is built
    spec.loader.exec_module(module)
    return module


def module():
    """Deployment DB's links module, or None when it is not on this machine."""
    path = links_path()
    return _load(str(path)) if path.is_file() else None


def slots_of(parent: str) -> tuple:
    links = module()
    return links.slots_of(parent) if links else ()


def drives_of(parent: str, slot: str) -> dict:
    """The slot's own drives {joint: CAN id} (Deployment DB `Slot.drives`); {} when unknown or not said."""
    links = module()
    found = links.slot(parent, slot) if links else None
    return dict(getattr(found, "drives", ()) or ()) if found else {}


def unit_in(parent: str, slot: str):
    links = module()
    return links.unit_in(parent, slot) if links else None


def unit_of(deployment: str) -> str | None:
    links = module()
    return links.unit_of(deployment) if links else None


def latest_for_unit(serial: str, mode: str | None = None) -> AcceptanceResult | None:
    """The newest stored result (any deployment: the bench, the rack) whose unit.serial is `serial` (and, given, whose
    mode is `mode`: a real run reads only real results)."""
    best = None
    for path in root().glob("**/latest.json"):
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if (data.get("unit") or {}).get("serial") != serial:
            continue
        if mode is not None and data.get("mode") != mode:
            continue
        if best is None or data.get("stamp", "") > best.get("stamp", ""):
            best = data
    return AcceptanceResult.from_json(best) if best else None


__all__ = ["drives_of", "latest_for_unit", "links_path", "module", "slots_of", "unit_in", "unit_of"]
