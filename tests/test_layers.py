"""Imports only point downward inside robot_skills: missions -> tasks -> skills -> vocabulary (robot_msgs, robot_models).

WHY (Zach, 2026-12-01, reports/skills-tasks-missions-layout-2026-11-30.html, Proposal A): robot_skills is where the robot's
behaviour is composed ("robot skills then yes do import a lot from other packages... its where we kinda compose everything
and I think that's ok and good!"), and one guard keeps that from turning into a ball of mud:

- skills/ (and every other module outside tasks/ and missions/, the package root included) never imports tasks/,
  missions/ or robot_bt, so a homing agent can use a skill without a behaviour-tree engine. The one exception is a
  skill's BT face, `skills/leaves/`, which may use robot_bt's leaf adapters (robot_bt.skill_leaf).
- tasks/ may import skills/ and robot_bt, never missions/.
- missions/ may import anything below it.

A skill also never imports an outer package (a twin, a comms layer, a deployment): its plans are robot_msgs types.
AST only: nothing is imported, so lazy imports inside functions count too.
"""

from __future__ import annotations

import ast
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "robot_skills"
NAME = "robot_skills"
# Outer packages a skill must not reach for (robot_bt is checked separately, with the skills/leaves exception).
OUTER = ("like_keras", "sim2real", "deployment_db", "hardware_interface", "dora")
# WHY each exception: pre-existing, lazy, and named in the module's own WHY comment. Add to it only with a reason.
KNOWN = {
    # calibration_sequence asks sim2real for its excitation runs, imported only when called (calibrate/base.py:41)
    ("skills/calibrate/base.py", "sim2real.calibration.sequence"),
    ("calibrate/base.py", "sim2real.calibration.sequence"),  # the same file before the skills/ move
    # CalibrateKt / CalibrateFriction (2026-12-02): the fits are sim2real's (the brief: "Fitting math lives in sim2real, imported lazily;
    # never re-implement it in robot_skills"), imported inside identify_kt / identify_friction / check_friction only when called
    ("skills/system_id/kt_scale.py", "sim2real.fit"),
    ("skills/system_id/friction_id.py", "sim2real.fit"),
    ("skills/system_id/friction_id.py", "sim2real.metrics.actuator"),
}


def layer_of(rel: Path) -> str:
    """The layer a file under src/robot_skills is in: tasks, missions, or skills (everything else)."""
    return rel.parts[0] if rel.parts[0] in ("tasks", "missions") else "skills"


def imports_of(path: Path, root: Path = PACKAGE) -> list[tuple[int, str]]:
    """Every module `path` imports (absolute dotted names; relative imports resolved against its package)."""
    rel = path.relative_to(root)
    package = [NAME, *rel.parent.parts]  # the file's own package, as a dotted path
    found: list[tuple[int, str]] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
        if isinstance(node, ast.Import):
            found.extend((node.lineno, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package[: len(package) - (node.level - 1)] if node.level > 1 else package
                module = ".".join([*base, *([node.module] if node.module else [])])
            else:
                module = node.module or ""
            # `from robot_skills import tasks` imports robot_skills.tasks: check each name as a submodule too
            found.append((node.lineno, module))
            found.extend((node.lineno, f"{module}.{alias.name}") for alias in node.names if alias.name != "*")
    return found


def _under(module: str, prefix: str) -> bool:
    return module == prefix or module.startswith(prefix + ".")


def _known(rel: Path, module: str) -> bool:
    return any(rel.as_posix() == file and _under(module, allowed) for file, allowed in KNOWN)


def violations(root: Path = PACKAGE) -> list[str]:
    """file:line: what it imports, and why that points upward. Empty when every import points down."""
    problems = []
    for path in sorted(root.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(root)
        layer = layer_of(rel)
        is_skill_leaf = rel.parts[:2] == ("skills", "leaves")
        for line, module in imports_of(path, root):
            where = f"{rel.as_posix()}:{line}: imports {module}"
            if layer == "skills":
                if _under(module, f"{NAME}.tasks") or _under(module, f"{NAME}.missions"):
                    problems.append(f"{where} (a skill never imports a task or a mission)")
                elif _under(module, "robot_bt") and not is_skill_leaf:
                    problems.append(f"{where} (only skills/leaves/, a skill's BT face, may import robot_bt)")
                elif any(_under(module, outer) for outer in OUTER) and not _known(rel, module):
                    problems.append(f"{where} (a skill imports only vocabulary: robot_msgs, robot_models)")
            elif layer == "tasks" and _under(module, f"{NAME}.missions"):
                problems.append(f"{where} (a task never imports a mission)")
    return problems


def test_imports_point_downward():
    assert violations() == []


def test_the_checker_sees_an_upward_import(tmp_path):
    """The ruler goes red: a skill importing a task, a lazy robot_bt import outside skills/leaves, a task importing a
    mission (relative and absolute), while the allowed directions stay green."""
    root = tmp_path / NAME
    files = {
        "skills/home/bad.py": "from robot_skills.tasks.preflight import preflight\n",
        "skills/home/lazy.py": "def f():\n    import robot_bt.run\n",
        "skills/home/outer.py": "def f():\n    from sim2real.twin import Twin\n",
        "tasks/bad.py": "from ..missions import shift\n",
        "tasks/ok.py": "from robot_behaviour_tree.run import BehaviorTree\nfrom ..skills.home import base\n",
        "skills/leaves/ok.py": "def tick(b, p):\n    from robot_behaviour_tree.skill_leaf import skill_leaf\n",
        "missions/ok.py": "from robot_skills.tasks import preflight\n",
        "pick_loop/bad.py": "from robot_skills import tasks\n",
    }
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    flagged = sorted({problem.split(":")[0] for problem in violations(root)})
    assert flagged == ["pick_loop/bad.py", "skills/home/bad.py", "skills/home/lazy.py", "skills/home/outer.py",
                       "tasks/bad.py"]
