"""Shared by the three cell-preflight leaves (CheckCellSupply, CheckCellIdentity, CheckCellInterlock): ask the driver once
per leaf what a cell's own controller says, fail closed on anything missing. Not a leaf (no ID)."""


def ask(blackboard, params):
    """(status dict, None) or (None, why): `robot.cell_preflight(cell)` -> {supply_v, supply_min_v, supply_max_v,
    identity_ok, interlock}. A driver without it, or one that raises (a controller that answers nothing), is a no."""
    cell = params.get("cell") or ""
    robot = params.get("robot")
    preflight = getattr(robot, "cell_preflight", None)
    if not callable(preflight):
        return None, f"cell {cell!r}: the driver has no cell_preflight()"
    try:
        status = preflight(cell)
    except Exception as error:  # noqa: BLE001 - a controller that does not answer fails its preflight, with the reason
        return None, f"cell {cell!r}: {type(error).__name__}: {error}"
    if not isinstance(status, dict):
        return None, f"cell {cell!r}: cell_preflight answered {status!r}"
    return status, None


def judged(blackboard, params, check: str, ok: bool, why: str):
    cell = params.get("cell") or ""
    seen = dict(blackboard.get("cell_preflight") or {})
    seen[cell] = {**dict(seen.get(cell) or {}), check: {"ok": ok, "why": why}}
    blackboard["cell_preflight"] = seen
    if not ok:
        blackboard["last_error"] = f"{check}: {why}"
    return "SUCCESS" if ok else "FAILURE"
