"""Build the pick-loop behaviour-tree report: the system diagram, every tree's drawing, and one self-contained page.

    python3 /home/bam/robot_skills/docs/pick_loop_bt_report.py
    python3 /home/bam/robot_skills/docs/pick_loop_bt_report.py --trees <tree folder> --results <run folder>

Standard library only; runs from any folder. What it writes (every path is an argument):

- the system diagram as SVG and as a JSON Canvas file, both from ONE data structure (`system_diagram`), so the picture
  in the report and the canvas in Obsidian cannot drift;
- each tree as SVG, drawn by robot_bt's stock renderer (`python3 -m robot_bt svg`), never by hand;
- the page, with the diagram and the trees inline.

WHY the diagram is data first (Zach, 2026-12-02: "make a system diagram that shows the new design ... make sure to
draw groups ... what loop hz different parts of the system are running at"): every box, group, line and rate below is
a row, each line has a kind that the legend defines, and the two outputs are two prints of those rows.

Numbers on the picture are read at build time from where they were measured or set (`read_facts`); a number that has
no source yet prints as "not measured yet", never as an estimate.
"""

from __future__ import annotations

import argparse
import ast
import decimal
import difflib
import hashlib
import html
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from urllib.parse import quote

REPORT_DATE = "2026-12-02"
ROBOT_SKILLS = Path("/home/bam/robot_skills")
ROBOT_BT = Path("/home/bam/robot_bt")
ROBOT_CONTROLLERS = Path("/home/bam/robot_controllers")
PICK_LOOP_AGENT = Path("/home/bam/pick_loop_agent")
DEFAULT_TREES = ROBOT_SKILLS / "src" / "robot_skills"
DEFAULT_RESULTS = Path("/archive/datasets/pick_bt")
DEFAULT_PAGE = ROBOT_SKILLS / "reports" / f"pick-loop-bt-{REPORT_DATE}.html"
DEFAULT_MEDIA = ROBOT_SKILLS / "reports" / "media" / "pick-loop-bt"
DEFAULT_CANVAS = Path(f"/home/bam/zach_brain/Projects/BAM Robotics/Notes/Pick Loop — System Diagram ({REPORT_DATE}).canvas")
DEFAULT_SVG_COPY = Path(f"/home/bam/zach_brain/Sources/Images/Pick Loop — System Diagram ({REPORT_DATE}).svg")
INLINE_MEDIA_LIMIT = 256 * 1024  # a page inlining this many bytes of data URIs belongs in reports/media/ (gitignored)
PREVIEW_LIMIT = 1_200_000  # the desktop preview's ceiling for a text page, on disk

ROOTS = ("PickLoopSequential", "PickLoopContingent", "PickLoopConcurrent")
SHARED = ("GetGrasp", "PlanGraspMotion", "ExecuteGraspMotion", "GoToReady", "WindDown", "RefreshProposals",
          "PrepareProposals")
STOCK_NODES = frozenset({
    "Sequence", "Fallback", "ReactiveSequence", "ReactiveFallback", "Parallel", "Inverter", "ForceSuccess",
    "ForceFailure", "RetryUntilSuccessful", "KeepRunningUntilFailure", "Timeout", "SubTree", "Repeat", "RecoveryNode",
    "RateController", "SetBlackboard", "UnsetBlackboard", "WasEntryUpdated", "SkipUnlessUpdated", "WaitValueUpdate",
    "SequenceWithMemory", "AlwaysSuccess", "AlwaysFailure",
})
NOT_MEASURED = "not measured yet"
E = html.escape

# Which named part of the wiring table each leaf uses, from the design's leaf table. Used only for a leaf whose file
# does not say so itself (`USES = (...)`): a landed leaf's own declaration wins.
DESIGN_USES = {
    "SubmitTrajectory": "jtc", "CancelPending": "jtc", "TriggerCamera": "camera", "AwaitPhoto": "camera",
    "RecordDecision": "events", "RecordLoop": "events", "DetectGrasps": "detect", "ChooseGrasp": "rank",
    "BuildWaypoints": "build_waypoints", "GenerateJointTrajectory": "generate_trajectory",
    "ViewClearTime": "view_clear_time", "PlanContingencies": "plan_contingencies", "PlanReady": "plan_ready",
}
FUNCTION_GIST = {  # name -> what goes in and what comes out, in plain words
    "detect": "photo → grasp proposals",
    "rank": "proposals → ranked grasps",
    "build_waypoints": "grasp → waypoints",
    "generate_trajectory": "waypoints → joint trajectory",
    "view_clear_time": "trajectory → when the arm leaves the view",
    "plan_contingencies": "plan → plan + reactions planned ahead",
    "plan_ready": "start state → trajectory to ready",
}


# ---------------------------------------------------------------------------------------------------------------------
# Facts: every number and status the picture prints, read from its source at build time
# ---------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Fact:
    value: str  # as printed
    source: str  # the file (and line or key) it was read from
    kind: str  # "measured" | "read from code" | "design ruling" | "missing"


def _first_match(path: Path, pattern: str) -> tuple[re.Match | None, int]:
    """The first regex match in a file and its line number (0 when the file or the match is missing)."""
    if not path.exists():
        return None, 0
    for number, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
        match = re.search(pattern, line)
        if match:
            return match, number
    return None, 0


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=False)


def short_sha(repo: Path) -> str:
    return _git(repo, "rev-parse", "--short", "HEAD").stdout.strip() or "?"


def period_text(period_s: float) -> tuple[str, str]:
    """(milliseconds, hertz) of a control period, as printed."""
    return f"{period_s * 1000:g} ms", f"{1 / period_s:g} Hz"


def one_decimal(value: float) -> str:
    """13.85 -> "13.9": rounded half up from the digits as written, not from the binary float."""
    return str(decimal.Decimal(repr(value)).quantize(decimal.Decimal("0.1"), rounding=decimal.ROUND_HALF_UP))


def read_bench() -> dict:
    """robot_bt cpp/BENCH.md: median and p99 microseconds of one tree tick, per stand-in tree and engine."""
    path = ROBOT_BT / "cpp" / "BENCH.md"
    rows: dict[tuple[str, str], tuple[float, float]] = {}
    conditions = ""
    if path.exists():
        text = path.read_text()
        block = text.split("<!-- bench:begin -->")[-1].split("<!-- bench:end -->")[0]
        for line in block.splitlines():
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            if len(cells) == 4 and re.fullmatch(r"[\d.]+", cells[2]):
                rows[(cells[0], cells[1])] = (float(cells[2]), float(cells[3]))
            elif line.strip() and not line.startswith("|"):
                conditions = line.strip()
    return {"rows": rows, "conditions": conditions, "source": str(path)}


def read_facts() -> dict[str, Fact]:
    facts: dict[str, Fact] = {}

    sim_file = PICK_LOOP_AGENT / "src" / "pick_loop_agent" / "bt_cell.py"
    match, line = _first_match(sim_file, r"^CONTROL_DT\s*=\s*([\d.]+)")
    if match:
        ms, hz = period_text(float(match.group(1)))
        facts["sim_period"] = Fact(ms, f"{sim_file}:{line} (CONTROL_DT)", "read from code")
        facts["sim_rate"] = Fact(hz, f"{sim_file}:{line} (CONTROL_DT)", "read from code")

    rig_runs = sorted((PICK_LOOP_AGENT / "results" / "e5_dry").glob("*/summary.json"))
    rig_file = PICK_LOOP_AGENT.parent / "bam_ws/src/dev/bam_fivebar/bam_fivebar/plant.py"
    if rig_runs:
        period_s = json.loads(rig_runs[-1].read_text()).get("control_tick", {}).get("period_s")
        if period_s:
            ms, hz = period_text(float(period_s))
            source = f"{rig_runs[-1]} (control_tick.period_s: the rig loop's own record of a run on the twin)"
            facts["rig_period"] = Fact(ms, source, "measured")
            facts["rig_rate"] = Fact(hz, source, "measured")
    if "rig_period" not in facts:
        match, line = _first_match(rig_file, r"control_period_s: float = ([\d.]+)")
        if match:
            ms, hz = period_text(float(match.group(1)))
            facts["rig_period"] = Fact(ms, f"{rig_file}:{line}", "read from code")
            facts["rig_rate"] = Fact(hz, f"{rig_file}:{line}", "read from code")

    camera_file = PICK_LOOP_AGENT / "src" / "pick_loop_agent" / "harness.py"
    match, line = _first_match(camera_file, r"camera_hz: float = ([\d.]+)")
    if match:
        facts["sim_camera"] = Fact(f"{float(match.group(1)):g} Hz", f"{camera_file}:{line} (camera_hz)", "read from code")

    bench = read_bench()
    for key, tree, engine in (
        ("tick_12_python", "execute-and-monitor, 12 nodes", "python"),
        ("tick_12_cpp", "execute-and-monitor, 12 nodes", "cpp in process"),
        ("tick_12_cpp_from_python", "execute-and-monitor, 12 nodes", "cpp via ctypes"),
        ("tick_30_python", "30 nodes, one RUNNING action", "python"),
        ("tick_30_cpp", "30 nodes, one RUNNING action", "cpp in process"),
        ("tick_30_cpp_from_python", "30 nodes, one RUNNING action", "cpp via ctypes"),
    ):
        if (tree, engine) in bench["rows"]:
            median, p99 = bench["rows"][(tree, engine)]
            facts[key] = Fact(f"{one_decimal(median)} µs", f"{bench['source']} ({tree}; {engine}; median {median:g}, p99 {p99:g} µs)", "measured")
    version = re.search(r"BehaviorTree\.CPP (\d+\.\d+\.\d+)", bench["conditions"])
    if version:
        facts["btcpp_version"] = Fact(version.group(1), bench["source"], "measured")
    facts["bench_conditions"] = Fact(bench["conditions"] or "?", bench["source"], "measured")

    conformance = ROBOT_BT / "cpp" / "CONFORMANCE.md"
    match, line = _first_match(conformance, r"in (\d+) of (\d+) cases")
    if match:
        facts["conformance"] = Fact(f"{match.group(1)} of {match.group(2)}", f"{conformance}:{line}", "measured")

    # WHY degrees beside the code's radians: angles shown to Zach are in degrees; code and data stay SI.
    tolerance_rad, tolerance_rad_s = 2e-3, 2e-2
    ruling = "ruling R3 of the design session (continuity_tol_rad=2e-3, continuity_tol_rad_s=2e-2, blend_s=0.0); no cell file sets it yet"
    facts["continuity_position"] = Fact(f"{math.degrees(tolerance_rad):.3f}°", ruling, "design ruling")
    facts["continuity_velocity"] = Fact(f"{math.degrees(tolerance_rad_s):.2f}°/s", ruling, "design ruling")
    parts_file = ROBOT_SKILLS / "src/robot_skills/pick_loop/bt_parts.py"
    match, line = _first_match(parts_file, r'"planning":\s*([\d.]+)')
    planning_rate_hz = float(match.group(1)) if match else 20.0
    planning_source = (f"{parts_file}:{line} (the wiring table's mapping thread -> Hz)" if match else
                       'ruling R18 of the design session (the wiring table\'s mapping thread -> Hz, {"control": 100, "planning": 20}); '
                       "the wiring table's type has no such mapping yet")
    planning_kind = "read from code" if match else "design ruling"
    facts["planning_rate"] = Fact(f"{planning_rate_hz:g} Hz", planning_source, planning_kind)
    facts["planning_period"] = Fact(f"{1000 / planning_rate_hz:g} ms", planning_source + "; 1 / rate", planning_kind)
    if "sim_rate" in facts:
        every = float(facts["sim_rate"].value.split()[0]) / planning_rate_hz
        facts["sim_every_nth"] = Fact(f"every {every:g}th", "arithmetic: the sim cells' control rate divided by the planning thread's rate", "arithmetic")
    facts["board_rate"] = Fact("1 kHz and up", "the design's layer table and Zach's note (\"FOC Board to Motor - +1000 hz\"); not measured here", "design ruling")
    return facts


def printed(facts: dict[str, Fact], key: str) -> str:
    return facts[key].value if key in facts else NOT_MEASURED


def read_status() -> dict[str, bool]:
    """What is on disk right now, so the picture never claims more than exists."""
    def has(path: Path, needle: str) -> bool:
        return path.exists() and needle in path.read_text(errors="replace")

    def any_file(root: Path, needle: str) -> bool:
        return any(needle in path.read_text(errors="replace") for path in root.rglob("*.py")) if root.exists() else False

    skills_src = ROBOT_SKILLS / "src" / "robot_skills"
    cells_src = PICK_LOOP_AGENT / "src" / "pick_loop_agent"
    host_leaves = _git(ROBOT_BT, "merge-base", "--is-ancestor", "cpp/host-leaves", "main").returncode == 0

    def committed(pattern: str) -> bool:
        return bool(_git(ROBOT_SKILLS, "ls-files", "--", pattern).stdout.strip())

    return {
        "leaves_committed": committed("src/robot_skills/skills/leaves/submit_trajectory.py"),
        "trees_committed": committed("src/robot_skills/tasks/trees/PickLoopSequential.xml"),
        "jtc_submit": has(ROBOT_CONTROLLERS / "src/robot_controllers/controllers/joint_trajectory.py", "def submit("),
        "call": has(ROBOT_BT / "src/robot_bt/call.py", "class WorkerCall"),
        "engine_switch": has(ROBOT_BT / "src/robot_bt/cpp_controller.py", "def tree_controller("),
        "host_leaves": host_leaves,
        "parts": has(skills_src / "pick_loop/bt_parts.py", "class CellWiring"),
        "leaves": any(skills_src.rglob("leaves/submit_trajectory.py")),
        "trees": any(skills_src.rglob("trees/PickLoopSequential.xml")),
        "cell_wiring": any_file(cells_src, "CellWiring("),
        "loop": any_file(cells_src, "tree_controller(") or any_file(cells_src, ".tick_once("),
        # the two-loop split (ruling R18): the control period, the planning period beside it, the planning rate
        "control_period": has(skills_src / "pick_loop/bt_loop.py", "def run_period("),
        "planning_period": bool(re.search(r"def \w*plan\w*\(", (skills_src / "pick_loop/bt_loop.py").read_text(errors="replace")))
        if (skills_src / "pick_loop/bt_loop.py").exists() else False,
        "thread_rates": has(skills_src / "pick_loop/bt_parts.py", '"planning"'),
    }


def read_wiring_names() -> dict[str, tuple[str, ...]]:
    """The names in the wiring table, from robot_skills' own `bt_parts.py` (the landed type), by kind."""
    path = ROBOT_SKILLS / "src/robot_skills/pick_loop/bt_parts.py"
    names = {"DEVICE_PARTS": ("jtc", "camera", "events"),
             "FUNCTION_PARTS": tuple(FUNCTION_GIST),
             "LOOP_PARTS": ("hw", "grasp_monitor", "clock")}
    source = "the design (bt_parts.py not found)"
    if path.exists():
        for statement in ast.parse(path.read_text()).body:
            if (isinstance(statement, ast.Assign) and isinstance(statement.targets[0], ast.Name)
                    and statement.targets[0].id in names):
                names[statement.targets[0].id] = tuple(ast.literal_eval(statement.value))
        source = str(path)
    return {"devices": names["DEVICE_PARTS"], "functions": names["FUNCTION_PARTS"], "loop": names["LOOP_PARTS"],
            "source": (source,)}


# ---------------------------------------------------------------------------------------------------------------------
# Trees: read the XML, draw with the stock renderer, derive the wires with the stock derivation
# ---------------------------------------------------------------------------------------------------------------------


@dataclass
class TreeFile:
    id: str
    path: Path
    body: ET.Element  # the <BehaviorTree> element


def find_trees(folder: Path) -> dict[str, TreeFile]:
    trees: dict[str, TreeFile] = {}
    for path in sorted(folder.rglob("*.xml")):
        if any(part in (".venv", "node_modules", "__pycache__") for part in path.parts):
            continue
        try:
            root = ET.parse(path).getroot()
        except ET.ParseError:
            continue
        for body in root.iter("BehaviorTree"):
            trees.setdefault(body.get("ID", ""), TreeFile(body.get("ID", ""), path, body))
    return trees


def nodes_of(body: ET.Element) -> list[ET.Element]:
    return [node for child in body for node in child.iter()]


def count_nodes(trees: dict[str, TreeFile], tree_id: str, *, inlined: bool, seen: tuple[str, ...] = ()) -> int:
    """Nodes in a tree; `inlined` adds every called subtree's nodes (the SubTree node itself counts too)."""
    total = 0
    for node in nodes_of(trees[tree_id].body):
        total += 1
        called = node.get("ID", "")
        if inlined and node.tag == "SubTree" and called in trees and called not in seen:
            total += count_nodes(trees, called, inlined=True, seen=seen + (tree_id,))
    return total


def calls_of(trees: dict[str, TreeFile], tree_id: str, *, deep: bool, seen: tuple[str, ...] = ()) -> list[str]:
    """Subtree IDs a tree calls, in first-call order; `deep` follows the calls."""
    called: list[str] = []
    for node in nodes_of(trees[tree_id].body):
        if node.tag == "SubTree":
            target = node.get("ID", "")
            if target not in called:
                called.append(target)
            if deep and target in trees and target not in seen:
                called += [inner for inner in calls_of(trees, target, deep=True, seen=seen + (tree_id,)) if inner not in called]
    return called


def literal_settings(trees: dict[str, TreeFile], tree_id: str) -> dict[str, dict[str, str]]:
    """What a root passes as a literal (not a `{key}`) to each subtree or leaf: the settings that tell roots apart."""
    settings: dict[str, dict[str, str]] = {}
    for node in nodes_of(trees[tree_id].body):
        if node.tag in STOCK_NODES and node.tag != "SubTree":
            continue
        target = node.get("ID", node.tag)
        for name, value in node.attrib.items():
            if name not in ("ID", "name") and not name.startswith("_") and not value.startswith("{"):
                settings.setdefault(target, {})[name] = value
    return settings


def port_as_written(trees: dict[str, TreeFile], tree_id: str, target: str, port: str) -> str:
    """What a tree writes on one port of a subtree or leaf it calls ("" when it writes nothing there)."""
    for node in nodes_of(trees[tree_id].body):
        if node.get("ID", node.tag) == target and port in node.attrib:
            return node.get(port, "")
    return ""


def call_site(trees: dict[str, TreeFile], tree_id: str, target: str) -> str:
    """How a tree calls a subtree, as `Parent(child, child)`, read from the file."""
    for parent in nodes_of(trees[tree_id].body):
        children = [child.get("ID") if child.tag == "SubTree" else child.get("name", child.tag) for child in parent]
        if any(child.tag == "SubTree" and child.get("ID") == target for child in parent):
            return f"{parent.tag}({', '.join(children)})"
    return ""


GLYPHS = {"Sequence": "→", "ReactiveSequence": "⇉", "Fallback": "?", "ReactiveFallback": "⁇", "Parallel": "∥",
          "Inverter": "!", "ForceSuccess": "✓", "ForceFailure": "✗", "RetryUntilSuccessful": "↻",
          "KeepRunningUntilFailure": "∞", "SubTree": "⧉"}  # the same marks robot_bt's drawing uses


def outline(body: ET.Element) -> list[tuple[int, str]]:
    """A tree as indented lines of names: (depth, text). The text source of the side-by-side comparison."""
    rows: list[tuple[int, str]] = []

    def walk(node: ET.Element, depth: int) -> None:
        literals = " ".join(f"{name}={value}" for name, value in node.attrib.items()
                            if name not in ("ID", "name") and not name.startswith("_") and not value.startswith("{"))
        if node.tag == "SubTree":
            text = f"{GLYPHS['SubTree']} {node.get('ID')}"
        elif node.tag in STOCK_NODES:
            text = f"{GLYPHS.get(node.tag, node.tag)} {node.get('name', '') or node.tag}".strip()
            if node.tag not in GLYPHS and node.get("name"):
                text = f"{node.tag} {node.get('name')}"
        else:
            text = node.tag + (f" · {node.get('name')}" if node.get("name") else "")
        rows.append((depth, f"{text} {literals}".strip()))
        for child in node:
            walk(child, depth + 1)

    for top in body:
        walk(top, 0)
    return rows


def stub_repo(tree_folder: Path, trees: dict[str, TreeFile], scratch: Path) -> Path:
    """A flat robot_bt tree folder (leaves/ + subtrees/) for a folder that holds only XML.

    The stock renderer loads leaves beside the trees. Design drafts come as bare XML, so each leaf their own
    `<TreeNodesModel>` declares gets a do-nothing file with the declared ports; nothing about a tree is changed."""
    repo = scratch / "stub_repo"
    (repo / "leaves").mkdir(parents=True)
    (repo / "subtrees").mkdir()
    models: dict[str, tuple[str, dict]] = {}
    reactive: set[str] = set()
    for path in sorted({tree.path for tree in trees.values()}):
        root = ET.parse(path).getroot()
        shutil.copy(path, repo / "subtrees" / path.name)
        for model in root.iter("TreeNodesModel"):
            for leaf in model:
                if leaf.tag in ("Condition", "Action"):
                    ports = {port.get("name"): {"direction": port.tag.split("_")[0], "type": port.get("type", ""),
                                                "default": port.get("default", ""), "description": (port.text or "").strip()}
                             for port in leaf}
                    models[leaf.get("ID")] = (leaf.tag.lower(), ports)
        for body in root.iter("BehaviorTree"):
            for top in body:
                if top.get("_profile") == "reactive":  # an action under the reactive profile must answer in its tick
                    reactive.update(node.tag for node in top.iter())
    for leaf_id, (kind, ports) in models.items():
        stem = re.sub(r"(?<!^)(?=[A-Z])", "_", leaf_id).lower()
        (repo / "leaves" / f"{stem}.py").write_text(
            f'"""Stand-in for {leaf_id}, made only so the stock renderer can load the tree."""\n'
            f"ID = {leaf_id!r}\nKIND = {kind!r}\nPORTS = {ports!r}\nMOCK_DURATION_S = 0.0\n"
            f"REACTIVE = {leaf_id in reactive}\n\n\ndef tick(blackboard, params):\n    return \"SUCCESS\"\n")
    return repo


def robot_bt(*args: str) -> subprocess.CompletedProcess:
    """Run one of robot_bt's own command lines, without writing bytecode into its repo."""
    environment = dict(os.environ, PYTHONPATH=str(ROBOT_BT / "src"), PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([sys.executable, "-B", "-m", *args], capture_output=True, text=True, env=environment, check=False)


def draw_tree(repo: Path, tree_id: str, collapse: tuple[str, ...]) -> str:
    """The tree as SVG from the stock renderer (`python3 -m robot_bt svg`)."""
    command = ["robot_bt", "svg", "--repo", str(repo), "--tree", tree_id, "--out", "-"]
    if collapse:
        command += ["--collapse", *collapse]
    done = robot_bt(*command)
    if done.returncode != 0 or "<svg" not in done.stdout:
        return f'<p class="m">robot_bt could not draw {E(tree_id)}: {E(done.stderr.strip()[-400:])}</p>'
    return done.stdout[done.stdout.index("<svg"):]


def leaf_uses(repo: Path) -> tuple[dict[str, tuple[str, ...]], dict[str, str], str]:
    """Leaf ID -> the named parts it uses, leaf ID -> its kind, and where that was read.

    A leaf file's own `USES = (...)` wins; a leaf that does not say (a design draft's stand-in) gets the design's table."""
    uses: dict[str, tuple[str, ...]] = {leaf: (part,) for leaf, part in DESIGN_USES.items()}
    kinds: dict[str, str] = {}
    declared = 0
    for path in repo.rglob("leaves/*.py"):
        try:
            module = ast.parse(path.read_text(errors="replace"))
        except SyntaxError:
            continue
        values = {}
        for statement in module.body:
            if isinstance(statement, ast.Assign) and isinstance(statement.targets[0], ast.Name) \
                    and statement.targets[0].id in ("ID", "KIND", "USES"):
                try:
                    values[statement.targets[0].id] = ast.literal_eval(statement.value)
                except ValueError:
                    pass
        if "ID" not in values:
            continue
        kinds[values["ID"]] = values.get("KIND", "action")
        if "USES" in values:
            uses[values["ID"]] = tuple(values["USES"])
            declared += 1
    source = (f"each leaf file's own USES ({declared} leaf files declare it)" if declared
              else "the design's leaf table (no leaf file declares USES yet)")
    return uses, kinds, source


def derive_wires(repo: Path, tree_id: str, uses: dict[str, tuple[str, ...]], kinds: dict[str, str], scratch: Path) -> dict:
    """The wires a tree implies, from robot_bt.wiring (the stock derivation; this builder draws none of them).

    The derivation wants one part per leaf: the first name a leaf uses (a second one, `events`, is its record)."""
    components: dict[str, list[str]] = {}
    for leaf_id, parts in sorted(uses.items()):
        if parts:
            components.setdefault(parts[0], []).append(leaf_id)
    in_tree = sorted(leaf_id for leaf_id, kind in kinds.items() if kind == "action" and not uses.get(leaf_id))
    bindings = {"components": components, "in_tree": in_tree,
                "inputs": {"jtc": "jtc.status", "state": "hw.state", "grasp_status": "grasp_monitor.status"}}
    out = scratch / "wiring"
    out.mkdir(exist_ok=True)
    (out / "bindings.json").write_text(json.dumps(bindings))
    done = robot_bt("robot_bt.wiring", "--repo", str(repo), "--tree", tree_id, "--bindings", str(out / "bindings.json"),
                    "--out", str(out))
    record_file = out / f"{tree_id}.wiring.json"
    if done.returncode != 0 or not record_file.exists():
        return {"error": (done.stderr or done.stdout).strip()[-400:]}
    record = json.loads(record_file.read_text())
    return {"direct": [(wire["src"], wire["dst"]) for wire in record["wires"] if wire["carries"] == "direct"],
            "inputs": [(wire["src"], wire["dst"]) for wire in record["wires"] if wire["carries"] == "input"],
            "components": len(record["components"]), "wires": len(record["wires"]),
            "problems": [f'{problem.get("code", "?")}: {problem.get("message", problem.get("detail", ""))}'.strip(": ")
                         for problem in record["problems"]],
            "summary": done.stdout.strip().splitlines()[0] if done.stdout.strip() else ""}


# ---------------------------------------------------------------------------------------------------------------------
# The system diagram as data: nodes (groups and boxes), lines, and the legend that defines both
# ---------------------------------------------------------------------------------------------------------------------

# kind -> (what the colour means, light fill, light stroke, dark fill, dark stroke, canvas colour)
GROUP_KINDS = {
    "process": ("one process (rig: two threads; sim cell: one)", "#fbfbfc", "#9aa3b2", "#19191c", "#6b7482", "#9aa3b2"),
    "loop": ("a loop: a thread with its own rate", "#f1f3f6", "#3f4856", "#202227", "#aab3c2", "#3f4856"),
    "tree": ("a behaviour tree: a description being ticked", "#e3f3e6", "#2e7d32", "#182a1b", "#63b56a", "#2e7d32"),
    "controller": ("a controller that commands hardware", "#e2ecfb", "#3566b8", "#172640", "#6f9ee8", "#3566b8"),
    "device": ("hardware and devices", "#f3eee2", "#8f7d52", "#2a261c", "#bba873", "#8f7d52"),
    "function": ("a plain function (a forward pass)", "#eee8fa", "#6f52b5", "#241d39", "#a58cea", "#6f52b5"),
    "startup": ("a file or table read once at start-up", "#ffffff", "#7b8494", "#1a1b1f", "#8a93a1", "#7b8494"),
}
# kind -> (what the line means, colour variable, stroke width, dash pattern, canvas colour)
LINE_KINDS = {
    "handoff": ("the hand-off between the two loops (latest value)", "--line-handoff", 3.2, "", "#0b7285"),
    "value": ("a named value through a port (blackboard)", "--line-value", 1.7, "", "#2f6fd0"),
    "later": ("asked now, answered on a later tick (polled)", "--line-later", 1.7, "6 4", "#6f52b5"),
    "command": ("a command done within the tick (submit, record)", "--ink", 3.0, "", ""),
    "servo": ("servo command down, measured state up", "--ink", 1.3, "", ""),
    "startup": ("read once at start-up", "--line-quiet", 1.5, "2 4", "#7b8494"),
    "tree": ("one tree: a subtree under the tree that calls it", "--line-quiet", 1.2, "", "#7b8494"),
}
PART_MARK = "◆"  # on a box: this is a named part, and the wiring table says which implementation is behind the name


@dataclass(frozen=True)
class Node:
    """A group (it contains others) or a box. Coordinates are SVG pixels at 100 %."""

    id: str
    kind: str  # a GROUP_KINDS key
    x: float
    y: float
    w: float
    h: float
    title: str = ""
    lines: tuple[str, ...] = ()
    rate: str = ""  # how often this part does work, printed in a pill at its top right
    is_group: bool = False
    steps: tuple[int, ...] = ()  # its place(s) in the period's order, drawn as numbered badges
    not_built: bool = False  # dashed outline
    chip: bool = False  # a one-line label box, text centred
    code_title: bool = False  # the title is a code name
    aside: str = ""  # printed quietly at the right of the title line
    bare: bool = False  # no frame: a heading and lines in ink, beside the line or box they explain
    align: str = "start"  # a bare note's text hangs from its left edge ("start") or its right edge ("end")


@dataclass(frozen=True)
class Line:
    id: str
    kind: str  # a LINE_KINDS key
    source: str  # Node id
    target: str  # Node id
    points: tuple[tuple[float, float], ...]  # the path, source to target
    label: str = ""
    label_at: tuple[float, float] = (0.0, 0.0)
    label_anchor: str = "start"
    both_ways: bool = False
    upright: bool = False  # the label runs up the page, beside a vertical line
    joins: tuple[tuple[float, float], ...] = ()  # where another source joins this line
    arrow: bool = True  # False: a stub that joins another line, which carries the arrowhead
    sides: tuple[str, str] = ("bottom", "top")  # for the canvas: which side it leaves and enters


@dataclass(frozen=True)
class Diagram:
    width: float
    height: float
    title: str
    subtitle: str
    nodes: tuple[Node, ...]
    lines: tuple[Line, ...]
    legend: Node  # where the legend goes; its rows come from GROUP_KINDS and LINE_KINDS
    function_rows: tuple[tuple[str, str, str], ...] = field(default=())  # (name, what it does, time per call)
    state: str = ""  # what is on disk and what has been run, when it was drawn
    built: str = ""  # when it was built, and how to read top to bottom


def commands_outside_execute(trees: dict[str, TreeFile]) -> dict[str, int]:
    """Tree ID -> how many of its own nodes submit to or cancel on the controller, ExecuteGraspMotion left out.

    Ruling R18 makes the small tree the only writer of the controller, so each of these is a node the split still has
    to move behind the hand-off."""
    found: dict[str, int] = {}
    for tree_id, tree in trees.items():
        if tree_id == "ExecuteGraspMotion":
            continue
        count = sum(node.tag in ("SubmitTrajectory", "CancelPending") for node in nodes_of(tree.body))
        if count:
            found[tree_id] = count
    return found


def small_tree_file(trees: dict[str, TreeFile]) -> str:
    """The ID of a tree that is only a guard around ExecuteGraspMotion (the control loop's tree), or "" if none is on disk."""
    for tree_id, tree in sorted(trees.items()):
        own = nodes_of(tree.body)
        if tree_id not in ROOTS and tree_id not in SHARED and len(own) <= 8 \
                and any(node.tag == "SubTree" and node.get("ID") == "ExecuteGraspMotion" for node in own):
            return tree_id
    return ""


def system_diagram(facts: dict[str, Fact], status: dict[str, bool], names: dict, trees: dict[str, TreeFile],
                   tree_source: str, function_times: dict[str, str]) -> Diagram:
    """The whole picture as rows. Top to bottom is slow to fast: start-up, the planning loop, the control loop, the board.

    WHY two loops (Zach, 2026-12-02, on the first diagram: "the planning thing should actually be in like, we can call
    it the planning loop ... higher up on the stack, and it may not be running at 100 hertz ... we do have like this
    very small behavior tree that we are running within the control loop"): the pick tree is ticked by the planning
    loop at its own slower rate; only the small tree (a controller-healthy guard and ExecuteGraspMotion) is ticked in
    the control loop, and it is the only writer of the controller."""
    rig = f"{printed(facts, 'rig_period')} on the rig ({printed(facts, 'rig_rate')})"
    sim = f"{printed(facts, 'sim_period')} in the sim cells ({printed(facts, 'sim_rate')})"
    control_rates = f"every control period: {printed(facts, 'rig_rate')} rig · {printed(facts, 'sim_rate')} sim"
    planning_rate = printed(facts, "planning_rate")
    counts = {root: (count_nodes(trees, root, inlined=False), count_nodes(trees, root, inlined=True))
              for root in ROOTS if root in trees}
    used_by = {shared: [root.removeprefix("PickLoop") for root in ROOTS
                        if root in trees and shared in calls_of(trees, root, deep=False)] for shared in SHARED}
    execute_nodes = count_nodes(trees, "ExecuteGraspMotion", inlined=True) if "ExecuteGraspMotion" in trees else 0

    def callers(shared: str) -> str:
        roots = used_by.get(shared, [])
        if len(roots) == len(counts):
            return "all three roots"
        return ", ".join(roots) if roots else "no root directly"

    get_grasp_note = f"Called by: {callers('GetGrasp')}."
    if "Concurrent" not in used_by.get("GetGrasp", []) and "PickLoopConcurrent" in trees:
        get_grasp_note += " Concurrent runs the same leaves as two keep-fresh loops instead."
    stray = commands_outside_execute(trees)
    stray_note = (f"Tree files today: {sum(stray.values())} submit or cancel nodes still sit on this side "
                  f"({', '.join(sorted(stray))}); the split has to move each one behind the hand-off."
                  if stray else "Tree files today: no submit or cancel node sits on this side.")
    small_tree = small_tree_file(trees)
    split_on_disk = status["control_period"] and status["planning_period"]

    # Rows of the layout, top to bottom (y), and the two columns (x). Everything below is placed from these.
    band_y, band_h = 72, 182
    process_w = 850
    process_y = band_y + band_h + 30
    loop_x, loop_w = 14, process_w - 28
    inner_x, inner_w = 56, 768  # inside a loop; in the control loop the rail that carries readings up runs left of it
    box_x, box_w = inner_x + 12, inner_w - 24
    planning_y = process_y + 36
    root_y = planning_y + 103
    guards_y = root_y + 116
    get_y, plan_y, stand_in_y = guards_y + 64, guards_y + 164, guards_y + 264
    root_bottom = stand_in_y + 64 + 12
    planning_bottom = root_bottom + 12
    control_y = planning_bottom + 164  # the gap between the loops holds the hand-off and its caption
    board_y = control_y + 110
    small_y = board_y + 71 + 26
    execute_y, execute_h = small_y + 87, 176
    small_bottom = execute_y + execute_h + 12
    jtc_y = small_bottom + 32
    monitors_y, monitors_w, monitors_h = jtc_y + 96 + 26, 286, 88
    hw_y = monitors_y + monitors_h + 30
    control_bottom = hw_y + 104 + 14
    process_bottom = control_bottom + 14
    plant_y = process_bottom + 30
    side_x, side_w = 940, 380  # beside the loops: what the planning loop calls, the legend, the records
    camera_y, functions_y = band_y + band_h + 30, band_y + band_h + 130
    legend_y, legend_h = planning_bottom + 16 + 72 + 20, 362
    records_y = execute_y + 40
    rail_x = 36
    middle_x = 440
    control_steps = (("hw.read", 90), ("monitors", 102), ("take hand-down", 140), ("small tree", 110), ("jtc.tick", 94),
                     ("hw.write", 98), ("publish up", 110))
    step_gap = (inner_w - sum(width for _, width in control_steps)) / (len(control_steps) - 1)
    step_left = [inner_x + sum(width + step_gap for _, width in control_steps[:index]) for index in range(len(control_steps))]
    down_x = step_left[2] + control_steps[2][1] / 2  # the hand-off comes down over step 3, "take hand-down"
    up_x = step_left[6] + control_steps[6][1] / 2  # and goes back up from over step 7, "publish up"

    nodes: list[Node] = []
    add = nodes.append

    # --- start-up: one description, and the table that places it -----------------------------------------------------
    address_written = any(node.get("ID") == "ExecuteGraspMotion" and "_thread" in node.attrib
                          for tree in trees.values() for node in nodes_of(tree.body))
    add(Node("description", "startup", 0, band_y, process_w, band_h, "One description: the tree files expand to one tree", (
        "BehaviorTree.CPP v4 XML. One root is chosen per run:",
        "PickLoopSequential · PickLoopContingent · PickLoopConcurrent",
        "The cut between the two loops is the ExecuteGraspMotion",
        "subtree: it remembers nothing, answers on every tick, and talks",
        "to the rest only through {plan} {start} {outcome} {attempt}.",
        f"Tree files: {tree_source}.",
    ), rate="read once per run", is_group=True))
    mini = {"root": (570, band_y + 36, 130, "PickLoop root"), "get": (440, band_y + 86, 86, "GetGrasp"),
            "plan": (538, band_y + 86, 134, "PlanGraspMotion"), "execute": (692, band_y + 86, 146, "ExecuteGraspMotion")}
    for key, (x, y, width, text) in mini.items():
        add(Node(f"mini_{key}", "tree", x, y, width, 26, text, chip=True, code_title=True))
    add(Node("mini_planning", "tree", 440, band_y + 116, 232, 34, "", ('runs on thread "planning"',
                                                                      f"({planning_rate} to start)")))
    add(Node("mini_control", "tree", 692, band_y + 116, 146, 34, "", ('runs on thread "control"',
                                                                     f"({printed(facts, 'rig_rate')} on the rig)")))
    # WHY this exact line (Zach, 2026-12-02: "the behavior tree is basically actually where we do wiring ... you can
    # always override it later"): the tree MAY say where a subtree runs; the cell's table has the last word.
    add(Node("address_line", "startup", 12, band_y + 154, process_w - 24, 22, "", (
        'A call site may carry the address (<SubTree ID="ExecuteGraspMotion" _thread="control" .../>); the cell\'s table overrides it.'
        + (" Written in today's files." if address_written else " Not written in today's files."),
    ), bare=True))
    add(Node("wiring_table", "startup", side_x, band_y, side_w, band_h, f"{PART_MARK} Wiring table: one per cell", (
        "name → implementation, built in one place per cell",
        f"devices: {' · '.join(names['devices'])}",
        f"the loops' own: {' · '.join(names['loop'])}",
        f"functions: the {len(names['functions'])} listed below, each behind a Call",
        "thread → Hz, written once (the rate belongs to the thread):",
        f'{{"control": {printed(facts, "rig_rate").split()[0]}, "planning": {planning_rate.split()[0]}}} on the rig',
        "address: which subtree runs on which thread",
        "On disk: its type " + ("yes" if status["parts"] else "no") + "; the thread rates "
        + ("yes" if status["thread_rates"] else "not yet") + "; the cell files "
        + ("yes." if status["cell_wiring"] else "not yet."),
    ), rate="once per run"))

    # --- one process, two loops ---------------------------------------------------------------------------------------
    add(Node("process", "process", 0, process_y, process_w, process_bottom - process_y,
             'Process "main": two threads on the rig, one thread in a sim cell', (),
             is_group=True, not_built=not split_on_disk))

    # --- the planning loop: slower, and it never touches the controller ------------------------------------------------
    add(Node("planning_loop", "loop", loop_x, planning_y, loop_w, planning_bottom - planning_y,
             "Planning loop: ticks the pick tree", (
        f"Its rate belongs to its thread and is written once, in the wiring table's mapping thread → Hz ({planning_rate} to start).",
        (f"A sim cell ticks it every Nth control period on the one thread ({printed(facts, 'sim_rate')} ÷ {planning_rate} = "
        f"{printed(facts, 'sim_every_nth')}), so a run repeats exactly. It never touches the controller."),
        stray_note,
        "Above it, a mode layer (which tree runs): not built.",
    ), rate=f'thread "planning" · {planning_rate} to start', is_group=True, not_built=not status["planning_period"]))
    add(Node("root", "tree", inner_x, root_y, inner_w, root_bottom - root_y, "PickLoop root: one of three trees, same leaves", (),
             rate="ticked by the planning thread", is_group=True))
    captions = {
        "PickLoopSequential": ("look, plan, move:", "one thing at a time"),
        "PickLoopContingent": ("photo taken on the way; the next plan", "starts where this trajectory ends"),
        "PickLoopConcurrent": ("three keep-fresh loops (proposals, next", "plan, execution); splice at hand-over"),
    }
    for index, root in enumerate(ROOTS):
        x = box_x + index * 253
        add(Node(f"root_{root}", "tree", x, root_y + 34, 238, 28, root, chip=True, code_title=True))
        own, inlined = counts.get(root, (0, 0))
        add(Node(f"caption_{root}", "tree", x, root_y + 64, 238, 46, "", captions[root]
                 + (f"{own} nodes · {inlined} with its subtrees" if own else "tree file not found",)))
    add(Node("guards", "tree", box_x, guards_y, box_w, 50, "Guards, re-checked on every planning tick", (
        "controller healthy · no stop requested · picks left · tray not empty · nothing stranded in the jaw",
    ), rate="every planning tick"))
    add(Node("get_grasp", "tree", box_x, get_y, box_w, 78, "GetGrasp", (
        "Unused proposals? If not: get fresh ones (this cell: wait for a clear view, trigger the camera, detect).",
        "Then where the arm will start from, then rank. Writes {grasp} {start} {ranked}. A wait costs one check per tick.",
        get_grasp_note,
    ), rate="does work once per pick", code_title=True))
    add(Node("plan_grasp_motion", "tree", box_x, plan_y, box_w, 78, "PlanGraspMotion", (
        "Waypoints → joint trajectory → the time the arm leaves the camera view → a bundle that ends at rest at the lift top.",
        "Then the reactions to an empty hand, planned ahead (a re-attempt, or ready). A refusal is a value: next ranked grasp.",
        f"Writes {{plan}}. Called by: {callers('PlanGraspMotion')}.",
    ), rate="does work once per pick", code_title=True))
    add(Node("stand_in", "tree", box_x, stand_in_y, box_w, 64, "ExecuteGraspMotion, as the planning loop sees it", (
        "One node here: a subtree as a leaf that runs on the faster tree. It hands the bundle down and reads {outcome} when it comes back up.",
        "What stands in for the subtree in this loop: " + ("on disk." if status["planning_period"] else "not on disk yet (being built)."),
    ), rate="one node", not_built=not status["planning_period"]))

    # --- the hand-off, in the gap between the loops ---------------------------------------------------------------------
    lead = ""
    if "planning_period" in facts and "rig_period" in facts:
        lead = f" (rig: {facts['planning_period'].value} + {facts['rig_period'].value})"
    add(Node("handoff_down_note", "loop", down_x - 12 - 290, planning_bottom + 14, 290, 78, "handed down, through ports", (
        "a bundle: the trajectory with its future",
        "start time, the reactions planned ahead,",
        "the decision times",
        "a cancel by name · stopping",
    ), bare=True, align="end"))
    add(Node("handoff_up_note", "loop", up_x - 12 - 260, planning_bottom + 14, 260, 48, "published up, each value stamped", (
        "outcome · attempt · executing ·",
        "controller status · grasp status · state",
    ), bare=True, align="end"))
    add(Node("handoff_note", "loop", down_x + 16, planning_bottom + 76, 410, 80, "Why the slower loop loses no precision", (
        "A trajectory carries its own start time and its reactions are",
        "planned ahead, so the control loop still reacts within one control",
        "period. A bundle comes down one planning period plus one control",
        f"period early{lead}.",
    ), bare=True))
    # WHY these words (Zach, 2026-12-02, picking "address"): where something runs is computer / process / thread, and
    # what a wire crosses is read back as "same thread", "across threads", "across processes" or "across computers".
    add(Node("address_note", "startup", side_x, planning_bottom + 16, side_w, 72,
             "Where the two loops run: computer / process / thread", (
        'rig: two threads of process "main" → hand-off across threads',
        "sim cell: one thread ticks both loops → same thread",
    )))

    # --- the control loop: fast, one thread, never waits ----------------------------------------------------------------
    add(Node("control_loop", "loop", loop_x, control_y, loop_w, control_bottom - control_y, "Control loop: never waits", (),
             rate=f'thread "control" · {rig} · {sim}', is_group=True, not_built=not status["control_period"]))
    for index, (step, width) in enumerate(control_steps):
        add(Node(f"step{index + 1}", "loop", step_left[index], control_y + 36, width, 28, step, steps=(index + 1,), chip=True))
    add(Node("order_note", "loop", inner_x, control_y + 70, inner_w, 34, "", (
        "The small tree ticks before the controller, so a trajectory submitted in a period is used in that period.",
        "It is the only writer of the controller: every submit and every cancel comes from it. The records' fold closes the period.",
    )))
    add(Node("blackboard", "startup", inner_x, board_y, inner_w, 71, "Control blackboard: named values, each carrying its own stamp", (
        "taken at step 3, from the planning loop: the bundle {plan} · a cancel by name · stopping",
        "written here every period: state · grasp_status · jtc · executing; by the small tree: outcome · attempt · submission",
        "published up at step 7: outcome · attempt · executing · jtc status · grasp_status · state",
    ), rate="rewritten every period", steps=(3, 7)))
    add(Node("small_tree", "tree", inner_x, small_y, inner_w, small_bottom - small_y,
             "The small tree: a guard, then ExecuteGraspMotion", (
        "A controller-healthy guard stands in front of the subtree. Its own file: "
        + (f"{small_tree}.xml, on disk." if small_tree else "not on disk yet."),
        ("Ticked by engine \"python\" (robot_bt's own, frozen) or \"cpp\" (stock BehaviorTree.CPP "
        f"{printed(facts, 'btcpp_version')}), set in the wiring table."),
        (f"One tick, measured on stand-in trees: 12 nodes: {printed(facts, 'tick_12_python')} Python, {printed(facts, 'tick_12_cpp')} C++ · "
        f"30 nodes: {printed(facts, 'tick_30_python')}, {printed(facts, 'tick_30_cpp')}. This tree: "
        f"{function_times.get('tree_tick', NOT_MEASURED)}."),
    ), rate=control_rates, is_group=True, steps=(4,), not_built=not small_tree))
    add(Node("execute", "tree", box_x, execute_y, box_w, execute_h, "ExecuteGraspMotion: remembers nothing", (
        "Its state lives elsewhere: the controller holds the trajectory and its clock; {outcome} and {attempt} are port values."
        + (f" {execute_nodes} nodes." if execute_nodes else ""),
    ), rate="read top to bottom on every control tick", is_group=True))
    cells = (
        ("1  Controller healthy?", ("aborted: over, at once",)),
        ("2  Primary handed over?", ("if not: SubmitTrajectory,", "once per bundle")),
        ("3  Decision rows", ("bottom · top · release:", "due now, and a reaction", "was planned for this grasp",
                              "status? Submit it for that", "time. Else submit nothing.")),
        ("4  Still open?", ("yes: read me again next tick", "no: over, {outcome} goes up")),
    )
    for index, (title, lines) in enumerate(cells):
        add(Node(f"execute_{index + 1}", "tree", box_x + 12 + index * 182, execute_y + 54, 174, 110, title, lines))

    add(Node("jtc", "controller", inner_x, jtc_y, inner_w, 96, f"{PART_MARK} JointTrajectoryController: plain, plans nothing", (
        "submit(trajectory, at_s): the switch happens exactly at at_s on the active trajectory's clock, with no blend.",
        (f"It checks continuity against what it will be commanding then ({printed(facts, 'continuity_position')}, "
        f"{printed(facts, 'continuity_velocity')}). A refusal is an answer, not an exception."),
        "tick(state, dt): one servo command per period. Every trajectory ends at rest; it then holds and reports done.",
        "submit, cancel_pending, predicted_state: " + ("on main (robot_controllers)." if status["jtc_submit"] else "not on main."),
    ), rate=control_rates, is_group=True, steps=(5,)))
    add(Node("monitors", "device", inner_x, monitors_y, monitors_w, monitors_h, f"{PART_MARK} Monitors", (
        "Today: the grasp monitor (state and",
        "signals in, grasp status out). Collision",
        "and the like: later, not built.",
    ), rate="every period", steps=(2,)))
    add(Node("hw", "device", inner_x, hw_y, inner_w, 104, f"{PART_MARK} HardwareInterface: read() → state · write(command)", (),
             rate="every period", is_group=True, steps=(1, 6)))
    backend_w = (inner_w - 24 - 32) / 3
    backend_x = [inner_x + 12 + index * (backend_w + 16) for index in range(3)]
    for index, backend in enumerate(("real arm, over CAN", "MuJoCo cell", "kinematic cell")):
        add(Node(f"hw_{index}", "device", backend_x[index], hw_y + 36, backend_w, 28, backend, chip=True))
    add(Node("hw_note", "device", inner_x + 12, hw_y + 68, inner_w - 24, 30, "", (
        "Which world it drives (its backend=) is one line in the wiring table; no tree and no controller changes.",)))

    # --- below the loops: the plant, outside the process and on its own clock --------------------------------------------
    plants = (
        ("moteus boards → motors", (f"control loop on the board: {printed(facts, 'board_rate')}", "(the design's table; not measured)")),
        ("MuJoCo physics", ("servos track the command",)),
        ("no dynamics", ("joint positions = the command",)),
    )
    for index, (title, lines) in enumerate(plants):
        add(Node(f"plant_{index}", "device", backend_x[index], plant_y, backend_w, 62, title, lines))
    add(Node("plant_note", "device", inner_x + 12, plant_y + 66, inner_w - 24, 24, "", (
        "The plant: outside the process, on its own clock.",)))

    # --- beside the planning loop: what its leaves call ------------------------------------------------------------------
    add(Node("camera", "device", side_x, camera_y, side_w, 84, f"{PART_MARK} camera: on its own thread", (
        "TriggerCamera arms a tag. The frame is captured on the",
        "camera's thread and arrives on a later tick (AwaitPhoto polls).",
        f"Sim cells: a {printed(facts, 'sim_camera')} stream. Rig: frame timing {NOT_MEASURED}.",
    ), rate="per photo"))
    add(Node("functions", "function", side_x, functions_y, side_w, 440, f"{PART_MARK} Function parts", (
        "Called from the planning thread's leaves only. Plain functions:",
        "values in, a value out, no device. Each sits behind a Call:",
        "submit, then poll on every tick, cancel on a halt. Where each",
        "one runs is its address in the wiring table.",
    ), rate="per call: ms to s, not a rate", is_group=True))
    function_rows = tuple((name, FUNCTION_GIST.get(name, ""), function_times.get(name, NOT_MEASURED))
                          for name in names["functions"])
    for index, (name, gist, time_per_call) in enumerate(function_rows):
        add(Node(f"function_{name}", "function", side_x + 12, functions_y + 96 + index * 48, side_w - 24, 43, name,
                 (gist,), code_title=True, aside=f"per call: {time_per_call}"))
    legend = Node("legend", "startup", side_x, legend_y, side_w, legend_h, "Legend")
    add(Node("records", "device", side_x, records_y, side_w, 86, f"{PART_MARK} events: the run's records", (
        "Written by RecordDecision (drawn) and RecordLoop, and by",
        "every function call, which reports its own timing here.",
        "It only observes: no tree decides on what it holds.",
    ), rate="per decision, per call"))

    # --- lines -----------------------------------------------------------------------------------------------------
    box_right, gutter_x = box_x + box_w, 895
    lines: list[Line] = []
    root_x, root_y_mini, root_w, _ = mini["root"]
    for key in ("get", "plan", "execute"):
        x, y, width, _ = mini[key]
        lines.append(Line(f"mini_{key}", "tree", "mini_root", f"mini_{key}",
                          ((root_x + root_w / 2, root_y_mini + 26), (root_x + root_w / 2, root_y_mini + 38),
                           (x + width / 2, root_y_mini + 38), (x + width / 2, y)), arrow=False))
    lines += [
        Line("files_to_process", "startup", "description", "process", ((207, band_y + band_h), (207, process_y)),
             "read once at start-up", (215, process_y - 11)),
        Line("table_to_process", "startup", "wiring_table", "process",
             ((side_x + 60, band_y + band_h), (side_x + 60, band_y + band_h + 15), (642, band_y + band_h + 15), (642, process_y))),
        Line("grasp_to_plan", "value", "get_grasp", "plan_grasp_motion", ((middle_x, get_y + 78), (middle_x, plan_y)),
             "{grasp} {start} {ranked}", (middle_x + 8, plan_y - 7)),
        Line("plan_to_stand_in", "value", "plan_grasp_motion", "stand_in", ((middle_x, plan_y + 78), (middle_x, stand_in_y)),
             "{plan}: the bundle", (middle_x + 8, stand_in_y - 7)),
        # the hand-off: the only two lines between the loops. Nothing here reaches the controller.
        # WHY the sides: on a canvas the two hand-off edges leave by opposite sides, so they never lie on each other.
        Line("handoff_down", "handoff", "stand_in", "control_loop", ((down_x, stand_in_y + 64), (down_x, control_y)),
             sides=("left", "left")),
        Line("handoff_up", "handoff", "control_loop", "root", ((up_x, control_y), (up_x, root_bottom)),
             sides=("right", "right")),
        Line("board_to_tree", "value", "blackboard", "small_tree", ((middle_x, board_y + 71), (middle_x, small_y)),
             "this tick's inputs", (middle_x + 8, small_y - 9)),
        Line("submit", "command", "execute", "jtc", ((middle_x, execute_y + execute_h), (middle_x, jtc_y)),
             "submit(trajectory, at_s)", (middle_x + 12, jtc_y - 11)),
        Line("submit_answer", "value", "jtc", "execute", ((middle_x - 40, jtc_y), (middle_x - 40, execute_y + execute_h)),
             "answer: accepted or refused, as a value, in the same tick", (middle_x - 50, jtc_y - 11), "end",
             sides=("top", "bottom")),
        Line("command_down", "servo", "jtc", "hw", ((middle_x + 20, jtc_y + 96), (middle_x + 20, hw_y)),
             "servo command", (middle_x + 28, hw_y - 12)),
        Line("state_up", "servo", "hw", "jtc", ((middle_x - 20, hw_y), (middle_x - 20, jtc_y + 96)),
             "measured state", (middle_x - 28, hw_y - 12), "end", sides=("top", "bottom")),
        Line("state_to_monitors", "servo", "hw", "monitors",
             ((inner_x + monitors_w / 2, hw_y), (inner_x + monitors_w / 2, monitors_y + monitors_h)),
             "measured state, signals", (inner_x + monitors_w / 2 - 8, hw_y - 12), "end", sides=("top", "bottom")),
        Line("readings_up", "value", "hw", "blackboard",
             ((inner_x, hw_y + 52), (rail_x, hw_y + 52), (rail_x, board_y + 36), (inner_x, board_y + 36)),
             "written to the control blackboard every period: state · grasp_status · jtc status · executing",
             (rail_x - 9, (board_y + hw_y) / 2 + 30), "middle", upright=True,
             joins=((rail_x, monitors_y + 44), (rail_x, jtc_y + 48)), sides=("left", "left")),
        Line("monitors_join", "value", "monitors", "blackboard", ((inner_x, monitors_y + 44), (rail_x, monitors_y + 44)),
             arrow=False, sides=("left", "left")),
        Line("jtc_join", "value", "jtc", "blackboard", ((inner_x, jtc_y + 48), (rail_x, jtc_y + 48)),
             arrow=False, sides=("left", "left")),
        Line("to_camera", "later", "get_grasp", "camera",
             ((box_right, get_y + 16), (gutter_x, get_y + 16), (gutter_x, camera_y + 42), (side_x, camera_y + 42)),
             both_ways=True, sides=("right", "left")),
        Line("grasp_to_functions", "later", "get_grasp", "functions", ((box_right, get_y + 56), (side_x, get_y + 56)),
             both_ways=True, sides=("right", "left")),
        Line("plan_to_functions", "later", "plan_grasp_motion", "functions", ((box_right, plan_y + 39), (side_x, plan_y + 39)),
             both_ways=True, sides=("right", "left")),
        Line("to_records", "command", "execute", "records", ((box_right, records_y + 43), (side_x, records_y + 43)),
             sides=("right", "left")),
    ]
    for index in range(3):
        x = backend_x[index] + backend_w / 2
        lines.append(Line(f"plant_{index}", "servo", "hw", f"plant_{index}", ((x, hw_y + 104), (x, plant_y)),
                          "command down · state up" if index == 0 else "", (x + 8, plant_y - 9), both_ways=True))

    on_disk = [what for what, landed in (("the leaves", status["leaves"]), ("the tree files", status["trees"]),
                                         ("the controller's submit", status["jtc_submit"])) if landed]
    waiting = [what for what, landed in (
        ("the control loop's function", status["control_period"]),
        ("the planning loop's", status["planning_period"]), ("the thread rates", status["thread_rates"]),
        ("the small tree's file", bool(small_tree)), ("the cell files", status["cell_wiring"])) if not landed]
    measured = "yes" if function_times else "not yet"
    state = (f"On disk: {', '.join(on_disk) if on_disk else 'nothing'}. Not on disk yet (dashed): "
             f"{', '.join(waiting) if waiting else 'nothing'}. Timing recorded: {measured}.")
    return Diagram(1320, plant_y + 62 + 28 + 16, "Pick loop: a planning loop over a control loop, one tree description",
                   "Redrawn after Zach's correction, 2026-12-02: planning moved out of the control loop.",
                   tuple(nodes), tuple(lines), legend, function_rows, state,
                   f"system diagram · built {date.today().isoformat()} · slow at the top, fast at the bottom")


# ---------------------------------------------------------------------------------------------------------------------
# Output 1: SVG
# ---------------------------------------------------------------------------------------------------------------------

DIAGRAM_LIGHT = {"--paper": "#ffffff", "--ink": "#1c2330", "--quiet": "#5a6372", "--card": "#ffffff",
                 "--line-quiet": "#7b8494", "--line-value": "#2f6fd0", "--line-later": "#6f52b5",
                 "--line-handoff": "#0b7285", "--pill": "#1c2330", "--pill-ink": "#ffffff"}
DIAGRAM_DARK = {"--paper": "#16171a", "--ink": "#e7e9ed", "--quiet": "#a7afbb", "--card": "#1f2125",
                "--line-quiet": "#8a93a1", "--line-value": "#7fb0ff", "--line-later": "#b39cf0",
                "--line-handoff": "#4fc3d9", "--pill": "#e7e9ed", "--pill-ink": "#16171a"}


def _variables(dark: bool) -> str:
    base = DIAGRAM_DARK if dark else DIAGRAM_LIGHT
    kinds = "".join(f"--{kind}-fill:{row[3 if dark else 1]};--{kind}-edge:{row[4 if dark else 2]};"
                    for kind, row in GROUP_KINDS.items())
    return "".join(f"{name}:{value};" for name, value in base.items()) + kinds


def diagram_css(selector: str = "svg.system-diagram") -> str:
    """The diagram's own colours, light and dark. `selector` is the diagram's root."""
    return (f"{selector}{{{_variables(False)}}}"
            f"@media (prefers-color-scheme:dark){{{selector}{{{_variables(True)}}}}}"
            f':root[data-theme="light"] {selector}{{{_variables(False)}}}'
            f':root[data-theme="dark"] {selector}{{{_variables(True)}}}'
            f"{selector} text{{font-family:system-ui,-apple-system,'Segoe UI',sans-serif;fill:var(--ink)}}"
            f"{selector} .code{{font-family:ui-monospace,'DejaVu Sans Mono',Menlo,monospace}}"
            f"{selector} .quiet{{fill:var(--quiet)}}")


def _arrow_marker(kind: str, colour: str, width: float) -> str:
    size = 9 if width < 2.5 else 6
    return (f'<marker id="head-{kind}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="{size}" markerHeight="{size}" '
            f'orient="auto-start-reverse" markerUnits="userSpaceOnUse"><path d="M0,1 L10,5 L0,9 z" fill="var({colour})"/></marker>'
            if width < 2.5 else
            f'<marker id="head-{kind}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="13" markerHeight="13" '
            f'orient="auto-start-reverse" markerUnits="userSpaceOnUse"><path d="M0,1 L10,5 L0,9 z" fill="var({colour})"/></marker>')


def _line_svg(line: Line) -> str:
    meaning, colour, width, dash, _ = LINE_KINDS[line.kind]
    path = "M" + " L".join(f"{x:g},{y:g}" for x, y in line.points)
    dashes = f' stroke-dasharray="{dash}"' if dash else ""
    start = f' marker-start="url(#head-{line.kind})"' if line.both_ways else ""
    end = f' marker-end="url(#head-{line.kind})"' if line.arrow else ""
    out = [(f'<path d="{path}" fill="none" stroke="var({colour})" stroke-width="{width}"{dashes}{start}{end} '
           f'stroke-linejoin="round"><title>{E(meaning)}</title></path>')]
    out += [f'<circle cx="{x:g}" cy="{y:g}" r="3.2" fill="var({colour})"/>' for x, y in line.joins]
    if line.label:
        x, y = line.label_at
        turn = f' transform="rotate(-90 {x:g} {y:g})"' if line.upright else ""
        out.append(f'<text x="{x:g}" y="{y:g}" font-size="11.5" text-anchor="{line.label_anchor}" class="quiet line-label"'
                   f'{turn} data-line="{line.id}">{E(line.label)}</text>')
    return "".join(out)


def _badges(node: Node) -> tuple[str, float]:
    """Numbered circles for a node's place in the period's order, and how far they push its title right."""
    out = []
    for index, step in enumerate(node.steps):
        cx = node.x + 17 + index * 22
        cy = node.y + (14 if node.chip else 17)
        out.append(f'<circle cx="{cx:g}" cy="{cy:g}" r="9" fill="var(--pill)"/>'
                   f'<text x="{cx:g}" y="{cy + 4:g}" font-size="11.5" font-weight="700" text-anchor="middle" '
                   f'style="fill:var(--pill-ink)">{step}</text>')
    return "".join(out), (len(node.steps) * 22 + 2 if node.steps else 0)


def _node_svg(node: Node) -> str:
    fill, edge = f"var(--{node.kind}-fill)", f"var(--{node.kind}-edge)"
    out: list[str] = []
    if node.bare:
        x = node.x + (node.w if node.align == "end" else 0)
        rows = ([(node.title, ' font-weight="700"')] if node.title else []) + [(line, "") for line in node.lines]
        return "".join(f'<text x="{x:g}" y="{node.y + 12 + index * 15:g}" font-size="12" text-anchor="{node.align}"{weight} '
                       f'data-in="{node.id}">{E(text)}</text>' for index, (text, weight) in enumerate(rows))
    has_frame = bool(node.title) or node.is_group
    if has_frame:
        dash = ' stroke-dasharray="6 4"' if node.not_built else ""
        if node.is_group:
            paint = f'fill="{fill}" fill-opacity="0.55" stroke="{edge}" stroke-width="1.6"'
        elif node.chip:
            paint = f'fill="var(--card)" stroke="{edge}" stroke-width="1.4"'
        else:
            paint = f'fill="var(--card)" stroke="{edge}" stroke-width="1.2"'
        out.append(f'<rect id="node-{node.id}" x="{node.x:g}" y="{node.y:g}" width="{node.w:g}" height="{node.h:g}" '
                   f'rx="{14 if node.chip else 7}" {paint}{dash}/>')
    badges, shift = _badges(node)
    out.append(badges)
    title_class = ' class="code"' if node.code_title else ""
    if node.chip:
        anchor, x = ("start", node.x + 8 + shift) if shift else ("middle", node.x + node.w / 2)
        out.append(f'<text x="{x:g}" y="{node.y + 18.5:g}" font-size="12" font-weight="600" text-anchor="{anchor}"'
                   f'{title_class} data-in="{node.id}">{E(node.title)}</text>')
        return "".join(out)
    text_y = node.y + 4
    if node.title:
        size = 14 if node.is_group else 13
        text_y = node.y + (22 if node.is_group else 20)
        out.append(f'<text x="{node.x + 12 + shift:g}" y="{text_y:g}" font-size="{size}" font-weight="700"{title_class} '
                   f'data-in="{node.id}">{E(node.title)}</text>')
    if node.aside:
        out.append(f'<text x="{node.x + node.w - 12:g}" y="{text_y:g}" font-size="11.5" text-anchor="end" class="quiet" '
                   f'data-in="{node.id}">{E(node.aside)}</text>')
    if node.rate:
        width = len(node.rate) * 6.15 + 18
        pill_x = node.x + node.w - width - 8
        out.append(f'<rect x="{pill_x:g}" y="{node.y + 7:g}" width="{width:g}" height="20" rx="10" fill="var(--pill)"/>'
                   f'<text x="{pill_x + width / 2:g}" y="{node.y + 21:g}" font-size="11.5" font-weight="600" text-anchor="middle" '
                   f'style="fill:var(--pill-ink)" data-in="{node.id}" data-pill="1">{E(node.rate)}</text>')
    centred = not has_frame and node.id.startswith(("caption_", "mini_"))
    for index, line in enumerate(node.lines):
        y = text_y + (17 if node.title else 12) + index * 15
        anchor, x = ("middle", node.x + node.w / 2) if centred else ("start", node.x + (12 if has_frame else 0))
        quiet = "" if has_frame else ' class="quiet"'  # a note with no frame of its own is printed quieter
        out.append(f'<text x="{x:g}" y="{y:g}" font-size="11.5" text-anchor="{anchor}"{quiet} '
                   f'data-in="{node.id}">{E(line)}</text>')
    return "".join(out)


def _legend_svg(legend: Node) -> str:
    out = [(f'<rect id="node-legend" x="{legend.x:g}" y="{legend.y:g}" width="{legend.w:g}" height="{legend.h:g}" rx="7" '
           f'fill="var(--card)" stroke="var(--startup-edge)" stroke-width="1.2"/>'),
           f'<text x="{legend.x + 12:g}" y="{legend.y + 20:g}" font-size="13" font-weight="700" data-in="legend">Legend: what each line and colour means</text>']
    y = legend.y + 40
    for kind, (meaning, colour, width, dash, _) in LINE_KINDS.items():
        dashes = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(f'<path d="M{legend.x + 12:g},{y - 4:g} H{legend.x + 54:g}" stroke="var({colour})" stroke-width="{width}"{dashes} '
                   f'marker-end="url(#head-{kind})" fill="none"/>'
                   f'<text x="{legend.x + 64:g}" y="{y:g}" font-size="11.5" data-in="legend">{E(meaning)}</text>')
        y += 17
    y += 5
    for kind, (meaning, *_rest) in GROUP_KINDS.items():
        out.append(f'<rect x="{legend.x + 12:g}" y="{y - 11:g}" width="42" height="13" rx="3" fill="var(--{kind}-fill)" '
                   f'stroke="var(--{kind}-edge)" stroke-width="1.3"/>'
                   f'<text x="{legend.x + 64:g}" y="{y:g}" font-size="11.5" data-in="legend">{E(meaning)}</text>')
        y += 17
    y += 5
    marks = (
        (f'<text x="{legend.x + 33:g}" y="{{y}}" font-size="13" text-anchor="middle">{PART_MARK}</text>',
         "a named part: the wiring table binds its name"),
        (f'<rect x="{legend.x + 12:g}" y="{{top}}" width="42" height="13" rx="3" fill="none" stroke="var(--quiet)" stroke-dasharray="6 4"/>',
         "dashed outline: designed, not on disk yet"),
        (f'<rect x="{legend.x + 12:g}" y="{{top}}" width="42" height="14" rx="7" fill="var(--pill)"/>',
         "pill: how often this part does work"),
        (f'<circle cx="{legend.x + 33:g}" cy="{{mid}}" r="8" fill="var(--pill)"/>',
         "numbered dot: its place in the control period"),
    )
    for shape, meaning in marks:
        out.append(shape.format(y=y, top=y - 11, mid=y - 4)
                   + f'<text x="{legend.x + 64:g}" y="{y:g}" font-size="11.5" data-in="legend">{E(meaning)}</text>')
        y += 17
    return "".join(out)


def diagram_to_svg(diagram: Diagram, *, standalone: bool) -> str:
    """The diagram as SVG. `standalone` carries its own colours and background; inline, the page's CSS supplies them."""
    width, height = diagram.width, diagram.height
    out = [(f'<svg xmlns="http://www.w3.org/2000/svg" class="system-diagram" viewBox="-6 0 {width + 12:g} {height:g}" '
           f'width="{width + 12:g}" height="{height:g}" role="img" aria-label="{E(diagram.title)}">')]
    if standalone:
        out.append(f"<style>{diagram_css()}</style>")
        out.append(f'<rect x="-6" y="0" width="{width + 12:g}" height="{height:g}" fill="var(--paper)"/>')
    out.append("<defs>" + "".join(_arrow_marker(kind, row[1], row[2]) for kind, row in LINE_KINDS.items()) + "</defs>")
    out.append(f'<text x="0" y="24" font-size="17" font-weight="700">{E(diagram.title)}</text>'
               f'<text x="{width:g}" y="24" font-size="12" text-anchor="end" class="quiet">{E(diagram.built)}</text>'
               f'<text x="0" y="43" font-size="12.5" font-weight="600">{E(diagram.subtitle)}</text>'
               f'<text x="0" y="60" font-size="12" class="quiet">{E(diagram.state)}</text>')
    out += [_node_svg(node) for node in diagram.nodes if node.is_group]
    out += [_node_svg(node) for node in diagram.nodes if not node.is_group]
    out.append(_legend_svg(diagram.legend))
    out += [_line_svg(line) for line in diagram.lines]
    out.append("</svg>")
    return "".join(out)


# ---------------------------------------------------------------------------------------------------------------------
# Output 2: JSON Canvas (the same rows, for Obsidian)
# ---------------------------------------------------------------------------------------------------------------------

CANVAS_SCALE_X, CANVAS_SCALE_Y = 1.7, 2.6  # canvas text is larger than the SVG's, so the same layout needs more room
CANVAS_SIDES = ("top", "right", "bottom", "left")


def canvas_id(name: str) -> str:
    """A stable 16-character hex id, so a rebuild changes only what changed."""
    return hashlib.sha1(name.encode()).hexdigest()[:16]


GROUP_LABEL_ROOM, EDGE_LABEL_ROOM, CARD_LINE, CARD_PAD = 44, 50, 26, 30  # canvas pixels


def _canvas_rows(diagram: Diagram):
    """SVG y -> canvas y. A canvas draws a group's label above the group and an edge's label on the edge, so the same
    rows need extra room in three places: above every group, under the top of a group whose SVG header had no notes,
    and in every gap a labelled vertical line crosses."""
    extra: dict[float, float] = {}
    for node in diagram.nodes:
        if node.is_group:
            extra[node.y - 0.5] = max(extra.get(node.y - 0.5, 0), GROUP_LABEL_ROOM)
            if not node.lines:
                extra[node.y + 0.5] = max(extra.get(node.y + 0.5, 0), CARD_PAD + 2 * CARD_LINE + 12)
    for line in diagram.lines:
        (x0, y0), (x1, y1) = line.points[0], line.points[-1]
        if line.label and len(line.points) == 2 and x0 == x1:
            extra[min(y0, y1) + 0.5] = max(extra.get(min(y0, y1) + 0.5, 0), EDGE_LABEL_ROOM)

    def canvas_y(y: float) -> int:
        return round((y * CANVAS_SCALE_Y + sum(room for threshold, room in extra.items() if threshold < y)) / 10.0) * 10

    return canvas_y


def _canvas_box(node: Node, canvas_y) -> dict:
    def tens(value: float) -> int:
        return round(value / 10.0) * 10
    top = canvas_y(node.y)
    return {"x": tens(node.x * CANVAS_SCALE_X), "y": top, "width": max(tens(node.w * CANVAS_SCALE_X), 60),
            "height": max(canvas_y(node.y + node.h) - top, 40)}


def diagram_to_canvas(diagram: Diagram, links: tuple[str, ...]) -> dict:
    canvas_y = _canvas_rows(diagram)
    nodes: list[dict] = []
    for node in diagram.nodes:
        steps = "".join(f"({step}) " for step in node.steps)
        colour = GROUP_KINDS[node.kind][5]
        box = _canvas_box(node, canvas_y)
        if node.is_group:
            # the label is the short name; the whole title, the rate and the notes are a card inside, under the label
            nodes.append({"id": canvas_id(node.id), "type": "group", **box, "label": steps + node.title.split(":")[0],
                          "color": colour})
            card = [f"**{node.title}**", f"*{node.rate}*" if node.rate else "", *node.lines]
            card = [row for row in card if row]
            header_bottom = node.y + 26 + 15 * len(node.lines)
            beside = [other.x for other in diagram.nodes if other is not node and node.x + 100 < other.x < node.x + node.w
                      and node.y < other.y < header_bottom]
            width = (min(beside) - node.x) * CANVAS_SCALE_X - 50 if beside else box["width"] - 40
            nodes.append({"id": canvas_id(node.id + "/notes"), "type": "text", "x": box["x"] + 20, "y": box["y"] + 20,
                          "width": round(width / 10.0) * 10, "height": CARD_PAD + CARD_LINE * len(card), "text": "\n".join(card)})
            continue
        title = f"**{steps}{node.title}**" if node.title else ""
        rate = f"*{node.rate}*" if node.rate else ""
        built = "*designed, not built*" if node.not_built else ""
        text = "\n".join(part for part in (title, rate, built, *node.lines, node.aside) if part)
        nodes.append({"id": canvas_id(node.id), "type": "text", **box, "text": text, "color": colour})
    legend_rows = ["**Legend: what each line and colour means**", "", "Lines (the label on a line starts with its kind):"]
    legend_rows += [f"- **{kind}**: {row[0]}" for kind, row in LINE_KINDS.items()]
    colour_words = {"process": "pale grey", "loop": "grey", "tree": "green", "controller": "blue", "device": "sand",
                    "function": "violet", "startup": "light grey"}
    legend_rows += ["", "Group and card colours:"] + [f"- {colour_words[kind]}: {row[0]}" for kind, row in GROUP_KINDS.items()]
    legend_rows += ["", f"{PART_MARK} a named part: the wiring table binds its name to an implementation",
                    "*in italics*: how often that part does work", "(n) its place in the period's order"]
    nodes.append({"id": canvas_id("legend"), "type": "text", **_canvas_box(diagram.legend, canvas_y), "text": "\n".join(legend_rows)})
    title_box = {"x": 0, "y": canvas_y(0) - 120, "width": int(diagram.width * CANVAS_SCALE_X), "height": 260}
    nodes.append({"id": canvas_id("title"), "type": "text", **title_box,
                  "text": f"# {diagram.title}\n**{diagram.subtitle}**\n{diagram.built}\n{diagram.state}\n\n" + "\n".join(links)})
    def words(line: Line) -> str:
        if line.kind == "tree":
            return ""  # the cards name the subtrees; the line only says "is part of"
        return f"{line.kind}: {line.label}" if line.label else line.kind

    edges = []
    answered: set[str] = set()  # a line drawn as the return half of another edge
    for line in diagram.lines:
        if line.id in answered:
            continue
        # WHY one edge for a there-and-back pair: a canvas puts each edge's label at its middle, so two edges between
        # the same two cards print their labels on top of each other.
        back = next((other for other in diagram.lines if other.source == line.target and other.target == line.source
                     and other.id not in answered and other.id != line.id), None)
        colour = LINE_KINDS[line.kind][4]
        edge = {"id": canvas_id("line/" + line.id), "fromNode": canvas_id(line.source), "fromSide": line.sides[0],
                "fromEnd": "arrow" if line.both_ways or back else "none", "toNode": canvas_id(line.target),
                "toSide": line.sides[1], "toEnd": "arrow"}
        label = words(line)
        if back:
            answered.add(back.id)
            label = f"there: {words(line)} · back: {words(back)}"
        if label:
            edge["label"] = label
        if colour:
            edge["color"] = colour
        edges.append(edge)
    return {"nodes": nodes, "edges": edges}


def validate_canvas(canvas: dict) -> list[str]:
    """The json-canvas skill's checklist, as a list of what is wrong (empty when it is right)."""
    wrong: list[str] = []
    ids = [item.get("id") for item in canvas.get("nodes", []) + canvas.get("edges", [])]
    wrong += [f"duplicate id {name}" for name in sorted({name for name in ids if ids.count(name) > 1})]
    wrong += [f"id {name!r} is not 16 lowercase hex characters" for name in ids if not re.fullmatch(r"[0-9a-f]{16}", str(name))]
    node_ids = {node["id"] for node in canvas.get("nodes", [])}
    required = {"text": "text", "file": "file", "link": "url", "group": None}
    for node in canvas.get("nodes", []):
        if node.get("type") not in required:
            wrong.append(f"node {node.get('id')}: type {node.get('type')!r}")
            continue
        wrong += [f"node {node['id']}: {name} is not an integer" for name in ("x", "y", "width", "height")
                  if not isinstance(node.get(name), int)]
        if required[node["type"]] and required[node["type"]] not in node:
            wrong.append(f"node {node['id']}: a {node['type']} node needs {required[node['type']]!r}")
        if "\\n" in node.get("text", ""):
            wrong.append(f"node {node['id']}: a literal backslash-n in its text")
        if "color" in node and not re.fullmatch(r"[1-6]|#[0-9a-fA-F]{6}", node["color"]):
            wrong.append(f"node {node['id']}: color {node['color']!r}")
    for edge in canvas.get("edges", []):
        wrong += [f"edge {edge.get('id')}: {end} {edge.get(end)!r} is not a node" for end in ("fromNode", "toNode")
                  if edge.get(end) not in node_ids]
        wrong += [f"edge {edge['id']}: {side} {edge[side]!r}" for side in ("fromSide", "toSide")
                  if side in edge and edge[side] not in CANVAS_SIDES]
        wrong += [f"edge {edge['id']}: {end} {edge[end]!r}" for end in ("fromEnd", "toEnd")
                  if end in edge and edge[end] not in ("none", "arrow")]
        if "color" in edge and not re.fullmatch(r"[1-6]|#[0-9a-fA-F]{6}", edge["color"]):
            wrong.append(f"edge {edge['id']}: color {edge['color']!r}")
    json.loads(json.dumps(canvas))  # it is JSON
    return wrong


# ---------------------------------------------------------------------------------------------------------------------
# Results: only what a run folder holds. Nothing here is typed in.
# ---------------------------------------------------------------------------------------------------------------------


def _timing_words(record: object) -> str:
    """One timing record as words. Units are read from the key (`_us`, `_ms`, `_s`); an unknown shape says so."""
    if isinstance(record, (int, float)):
        return f"{record:g} (unit not stated in the file)"
    if not isinstance(record, dict):
        return "recorded, in a shape this builder does not read yet"
    found = {}
    for label, stems in (("median", ("median", "p50")), ("p99", ("p99",))):
        for stem in stems:
            for unit, shown in (("us", "µs"), ("ms", "ms"), ("s", "s")):
                if f"{stem}_{unit}" in record and label not in found:
                    found[label] = f"{record[f'{stem}_{unit}']:.3g} {shown}"
    if "median" not in found:
        return "recorded, in a shape this builder does not read yet"
    count = record.get("n", record.get("count"))
    return found["median"] + (f" median, {found['p99']} p99" if "p99" in found else " median") + (f", n={count}" if count else "")


def read_results(folder: Path | None) -> dict:
    """Timing files of the newest run under `folder`: forward_pass_times.json and tree_tick.json."""
    times: dict[str, str] = {}
    sources: dict[str, str] = {}
    if folder and folder.exists():
        for name in ("forward_pass_times.json", "tree_tick.json"):
            found = sorted((path for pattern in (name, f"*/{name}", f"*/*/{name}", f"*/*/*/{name}")
                            for path in folder.glob(pattern)), key=lambda path: path.stat().st_mtime)
            if not found:
                continue
            sources[name] = str(found[-1])
            try:
                data = json.loads(found[-1].read_text())
            except (OSError, ValueError):
                continue
            if name == "tree_tick.json":
                times["tree_tick"] = _timing_words(data)
            elif isinstance(data, dict):
                times.update({part: _timing_words(record) for part, record in data.items()})
    return {"times": times, "sources": sources, "folder": str(folder) if folder else ""}


# ---------------------------------------------------------------------------------------------------------------------
# The page
# ---------------------------------------------------------------------------------------------------------------------

PAGE_CSS = """
:root{--bg:#fff;--ink:#1c2330;--muted:#5a6372;--line:#dfe2e7;--code:#f4f5f7;--card:#f7f8fa;--accent:#2f6fd0;
--hold:#fff8e6;--holdb:#c9a23a;--mark:#e8f0fd}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#16171a;--ink:#e7e9ed;--muted:#a7afbb;
--line:#33373e;--code:#22252a;--card:#1d1f23;--accent:#7fb0ff;--hold:#2b2616;--holdb:#b8963a;--mark:#1b2740}}
:root[data-theme="dark"]{--bg:#16171a;--ink:#e7e9ed;--muted:#a7afbb;--line:#33373e;--code:#22252a;--card:#1d1f23;
--accent:#7fb0ff;--hold:#2b2616;--holdb:#b8963a;--mark:#1b2740}
*{box-sizing:border-box}
body{font:15px/1.55 system-ui,-apple-system,'Segoe UI',sans-serif;max-width:1364px;margin:0 auto;padding:28px 16px 80px;
color:var(--ink);background:var(--bg)}
h1{font-size:1.7em;margin:0 0 .15em} h2{font-size:1.25em;margin:2.6em 0 .5em;padding-bottom:.25em;border-bottom:1px solid var(--line)}
h3{font-size:1.02em;margin:1.6em 0 .4em}
p,ul,ol{max-width:900px} li{margin:.25em 0}
a{color:var(--accent)}
code{background:var(--code);padding:1px 4px;border-radius:3px;font-size:.9em}
pre{background:var(--code);padding:10px 12px;border-radius:6px;overflow-x:auto;font-size:12.5px;line-height:1.45;max-height:420px}
.m{color:var(--muted);font-size:13px}
.verdict{font-size:1.12em;border-left:4px solid var(--ink);padding:10px 16px;background:var(--card);max-width:none}
.placeholder{border:1px dashed var(--holdb);border-left:4px solid var(--holdb);background:var(--hold);padding:10px 16px;
border-radius:4px;max-width:none}
.placeholder b:first-child{letter-spacing:.02em}
.fig{margin:.8em 0;overflow-x:auto}
svg.system-diagram{display:block;max-width:100%;height:auto;background:var(--bg)}
.tree-frame{background:#fff;border:1px solid var(--line);border-radius:6px;padding:10px;overflow:auto;max-height:640px}
.tree-frame svg{display:block}
table{border-collapse:collapse;font-size:13.5px;display:block;overflow-x:auto;max-width:100%}
th,td{border-top:1px solid var(--line);padding:6px 10px;text-align:left;vertical-align:top}
th{font-weight:600;white-space:nowrap} td.n{white-space:nowrap;font-variant-numeric:tabular-nums}
table.wide{display:table;width:100%} table.wide td:first-child,table.wide th:first-child{font-weight:600;min-width:150px}
table.wide td{overflow-wrap:anywhere} .scroll{overflow-x:auto}
details{margin:.5em 0} summary{cursor:pointer}
.outlines{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;margin:.8em 0}
.outline{border:1px solid var(--line);border-radius:6px;padding:8px 0;overflow-x:auto;font:12px/1.5 ui-monospace,'DejaVu Sans Mono',Menlo,monospace;white-space:nowrap}
.outline-title{font-family:system-ui,sans-serif;padding:0 8px 6px;border-bottom:1px solid var(--line);margin-bottom:6px;white-space:normal}
.outline .differs{background:var(--mark);box-shadow:inset 3px 0 0 var(--accent)}
@media (max-width:900px){.outlines{grid-template-columns:1fr}}
details.note{margin-top:1em} details.note textarea{width:100%;max-width:900px;min-height:70px;font:inherit;padding:8px;
border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--ink)}
button{font:inherit;padding:6px 12px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--ink);cursor:pointer}
#feedback-out{width:100%;max-width:900px;min-height:120px;font:13px/1.4 ui-monospace,monospace;display:none;margin-top:8px;
padding:8px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--ink)}
"""

FEEDBACK_JS = """
(function(){
  var out=document.getElementById('feedback-out');
  document.getElementById('feedback-copy').addEventListener('click',function(){
    var parts=['# Feedback on '+document.body.dataset.report,''];
    document.querySelectorAll('details.note textarea').forEach(function(box){
      if(box.value.trim()){parts.push('## '+box.dataset.section,'',box.value.trim(),'');}
    });
    if(parts.length===2){parts.push('(no notes written)');}
    out.value=parts.join('\\n'); out.style.display='block'; out.focus(); out.select();
    try{navigator.clipboard.writeText(out.value).then(function(){},function(){});}catch(error){}
  });
})();
"""

ROW_WORDS = {
    "bottom": ("the jaw has closed at the bottom of the pick",
               ("Empty hand: the re-attempt planned ahead (or, while stopping, the move to ready), to start exactly at the "
               "decision time. Held: nothing; the pick goes on."),
               "Nothing is submitted. The arm lifts, stops at the lift top, and the failure is reported once the controller holds.",
               "The submit is refused as \"in the past\" and nothing is sent: the same as no reaction."),
    "top": ("the arm reaches the lift top, where the primary trajectory ends at rest",
            "Held: the place. Empty hand: the re-attempt or the move to ready.",
            "Nothing is submitted. The arm holds at the lift top; a held object with no place is reported as stranded.",
            "Still valid: the arm is at rest there, so the row submits the same reaction from rest. It costs the late ticks only."),
    "release": ("the jaw has opened over the place",
                "Nothing is submitted in this row: it only scores the pick (success when the object was still held).",
                "The same: it only scores.",
                "Scored late by those ticks."),
}

DESIGN_CELLS = (
    "UR5e + Robotiq, kinematic", "UR5e + Robotiq, MuJoCo", "Five-bar + claw, kinematic or MuJoCo",
    "Rig twin (twin_items)", "Rig, real arm",
)
DESIGN_WIRING = (  # (name, kind, what is behind it in each cell above); one entry spans every cell when it is the same
    ("hw", "the loop's own", ("CellHardware(KinematicCell): joint positions = the command", "CellHardware(MujocoCell): real physics",
                              "hwi_cell(...): a robot_msgs HardwareInterface inside, kinematic or MuJoCo",
                              "CellHardware(TwinItemsRig), from open_rig(\"twin_items\")", "open_rig(\"real\"): the pilot arm over CAN")),
    ("jtc", "device", ("JointTrajectoryController (robot_controllers), continuity checks on, no blend; start tolerance set per cell",)),
    ("camera", "device", ("TriggeredCamera over a 15 Hz StreamCamera of the cell's render", "the same", "the same",
                          "RigCamera over the twin's render thread", "RigCamera over RealGrabber (the D435)")),
    ("events", "device", ("PickLedger: the hand-rolled loop's picks, stats and stop reason, so the frozen rulers read it unchanged",)),
    ("detect", "function", ("SimDetector", "SimDetector with 6 mm noise and 0.15 gross-error probability", "FivebarDetector",
                            "LiveGraspDetector over LookProcess", "the same, on real frames")),
    ("rank", "function", ("rank (robot_skills grasp_rank.py): inline in the sim cells, a worker on the rig",)),
    ("build_waypoints, generate_trajectory, plan_contingencies, plan_ready", "function",
     ("UrPickPlanner's methods, inline", "the same", "FivebarPickPlanner's methods, inline",
      "RigPickPlanner in its own process, behind a worker", "the same")),
    ("view_clear_time", "function", ("PickLoopTrigger.for_ur5e (camera_view_clear)", "the same", "PickLoopTrigger.for_fivebar",
                                     "RigClearView", "the same")),
    ("grasp_monitor", "the loop's own", ("SignalGraspMonitor on the gripper width: empty below 4 mm", "on the pad gap: the same threshold",
                                         "on the claw angle: empty below a set fraction of its span",
                                         "on the claw's stall angle: empty below half the squeeze angle", "the same")),
    ("clock", "the loop's own", ("ticks × the period (simulated time)", "the same", "the same",
                                 "ticks × the period, paced to wall time", "the same")),
)


def cells_from_code() -> dict[str, dict[str, str]]:
    """{builder function: {name: the source text bound to it}} for every `CellWiring(...)` a cell file builds."""
    cells: dict[str, dict[str, str]] = {}
    for path in sorted((PICK_LOOP_AGENT / "src" / "pick_loop_agent").rglob("*.py")):
        text = path.read_text(errors="replace")
        if "CellWiring(" not in text:
            continue
        try:
            module = ast.parse(text)
        except SyntaxError:
            continue
        for function in (node for node in ast.walk(module) if isinstance(node, ast.FunctionDef)):
            for call in (node for node in ast.walk(function) if isinstance(node, ast.Call)):
                if getattr(call.func, "id", getattr(call.func, "attr", "")) == "CellWiring" and call.keywords:
                    cells[f"{path.name}: {function.name}"] = {keyword.arg: ast.unparse(keyword.value)
                                                               for keyword in call.keywords if keyword.arg}
    return cells


def note_box(section: str) -> str:
    return (f'<details class="note"><summary class="m">Write a note on this section</summary>'
            f'<textarea data-section="{E(section)}" placeholder="What is wrong or missing here?"></textarea></details>')


def tree_figure(tree_id: str, svg: str, body: ET.Element | None, *, open_now: bool, note: str = "") -> str:
    source = ""
    if body is not None:
        xml_text = ET.tostring(body, encoding="unicode")
        source = f'<details><summary class="m">XML source of {E(tree_id)}</summary><pre>{E(xml_text)}</pre></details>'
    return (f'<details{" open" if open_now else ""}><summary><b>{E(tree_id)}</b> <span class="m">{note}</span></summary>'
            f'<div class="tree-frame">{svg}</div>{source}</details>')


def differs_table(trees: dict[str, TreeFile]) -> str:
    present = [root for root in ROOTS if root in trees]
    settings = {root: literal_settings(trees, root) for root in present}

    def start_of(root: str) -> str:
        value = settings[root].get("GetGrasp", {}).get("start_at") or settings[root].get("StartOnTheMove", {}).get("at", "")
        words = {"never": "rest only: a plan is made once the arm has stopped", "end": "where the executing trajectory ends",
                 "handover": "the hand-over time: after the release, or now plus the planning lead, whichever is later"}
        return f"{words.get(value, 'not set in the file')} <span class=m>(<code>{E(value or '?')}</code>)</span>"

    def photo_of(root: str) -> str:
        value = (settings[root].get("GetGrasp", {}) or settings[root].get("PlanGraspMotion", {})).get("view_clear", "")
        words = {"false": "only with the arm at rest at ready", "true": "on the way, as soon as the trajectory clears the camera view"}
        return f"{words.get(value, 'not set in the file')} <span class=m>(<code>view_clear={E(value or '?')}</code>)</span>"

    def miss_of(root: str) -> str:
        value = port_as_written(trees, root, "PlanGraspMotion", "max_attempts")
        written = f"<span class=m>(<code>max_attempts={E(value or 'not written')}</code>)</span>"
        if value in ("", "0") or (value.startswith("{") and value != "{max_attempts}"):
            return ("no reaction is planned: the arm stops at the lift top, the miss is reported, and the root gets a grasp again "
                    + written + (" <span class=m>an entry nobody writes</span>" if value.startswith("{") else ""))
        return "the reaction planned ahead is submitted at the decision time; how many is the cell's setting " + written

    def size_of(root: str) -> str:
        tags = [node.tag for node in nodes_of(trees[root].body)]
        return (f"{count_nodes(trees, root, inlined=False)} nodes, {count_nodes(trees, root, inlined=True)} with its subtrees; "
                f"{tags.count('Parallel')} Parallel")

    in_one_line = {
        "PickLoopSequential": "Your baseline list: ready, photo, detect, choose, plan, execute. Nothing overlaps.",
        "PickLoopContingent": "Your main design: the photo is taken on the way and the reactions to a missed grasp are planned ahead.",
        "PickLoopConcurrent": "Producer and consumer: three loops that each keep one thing fresh (proposals, the next plan, execution).",
    }
    shape = {
        "PickLoopSequential": "One sequence with memory: GetGrasp, then PlanGraspMotion, then ExecuteGraspMotion.",
        "PickLoopContingent": "The same sequence; PrepareProposals ticks beside ExecuteGraspMotion.",
        "PickLoopConcurrent": "No pick sequence: KeepProposalsFresh, KeepNextPlanFresh and ExecuteForever run side by side, joined only by stamped port values.",
    }
    overlap = {
        "PickLoopSequential": "Nothing.",
        "PickLoopContingent": "Looking overlaps the pick. Detecting and planning overlap the return leg.",
        "PickLoopConcurrent": "Looking, planning and moving all overlap; the next pick is spliced in at the hand-over.",
    }
    rows = (
        ("In one line", lambda root: in_one_line[root]),
        ("Shape", lambda root: shape[root]),
        ("The next plan starts from", start_of),
        ("The photo is taken", photo_of),
        ("A missed grasp", miss_of),
        ("What overlaps", lambda root: overlap[root]),
        ("Subtrees it calls directly", lambda root: ", ".join(f"<code>{E(name)}</code>" for name in calls_of(trees, root, deep=False))),
        ("Size", size_of),
    )
    head = "<tr><th></th>" + "".join(f"<th><code>{root}</code></th>" for root in present) + "</tr>"
    body = "".join(f"<tr><td>{label}</td>" + "".join(f"<td>{value(root)}</td>" for root in present) + "</tr>" for label, value in rows)
    return f'<table class="wide">{head}{body}</table>'


def outlines_side_by_side(trees: dict[str, TreeFile]) -> str:
    """The three roots as indented outlines in three columns; a marked line is one the baseline root does not have."""
    present = [root for root in ROOTS if root in trees]
    rows = {root: outline(trees[root].body) for root in present}
    texts = {root: [text for _, text in rows[root]] for root in present}
    baseline = present[0]
    columns = []
    for root in present:
        other = baseline if root != baseline else (present[1] if len(present) > 1 else baseline)
        matcher = difflib.SequenceMatcher(a=texts[other], b=texts[root], autojunk=False)
        same = {index for block in matcher.get_matching_blocks() for index in range(block.b, block.b + block.size)}
        lines = "".join(f'<div class="{"same" if index in same else "differs"}" style="padding-left:{depth * 12 + 6}px">{E(text)}</div>'
                        for index, (depth, text) in enumerate(rows[root]))
        marked = len(rows[root]) - len(same)
        versus = "the baseline" if root != baseline else E(other.removeprefix("PickLoop"))
        columns.append(f'<div class="outline"><div class="outline-title"><code>{E(root)}</code> '
                       f'<span class="m">{marked} of {len(rows[root])} lines differ from {versus}</span></div>{lines}</div>')
    return f'<div class="outlines">{"".join(columns)}</div>'


def decision_rows(trees: dict[str, TreeFile]) -> str:
    if "ExecuteGraspMotion" not in trees:
        return '<p class="m">ExecuteGraspMotion was not found in the tree folder.</p>'
    table = next((node for node in nodes_of(trees["ExecuteGraspMotion"].body) if node.get("name") == "ReactionTable"), None)
    if table is None:
        return '<p class="m">No node named ReactionTable in ExecuteGraspMotion: the rows below could not be read from the file.</p>'
    rows = []
    for row in table:
        due = next((node for node in row.iter("DecisionDue")), None)
        point = due.get("point", "?") if due is not None else "?"
        lead = due.get("lead_ticks", "") if due is not None else ""
        submits = len(list(row.iter("SubmitTrajectory")))
        when, planned, none, late = ROW_WORDS.get(point, ("?", "?", "?", "?"))
        timing = ("the first tick after the time has passed" if lead == "0" else
                  "a set number of ticks before the time. With 1, the design's value, it is the tick whose controller "
                  "step crosses the time, so the switch is exact")
        rows.append(f"<tr><td><b>{E(row.get('name', point))}</b><br><span class=m>{E(point)}</span></td><td>{E(when)}</td>"
                    f"<td>{timing} <span class=m>(<code>lead_ticks={E(lead)}</code>)</span></td><td>{E(planned)}</td>"
                    f"<td>{E(none)}</td><td>{E(late)}</td><td class=n>{submits}</td></tr>")
    return ('<table class="wide"><tr><th>row</th><th>decides when</th><th>on which tick</th><th>a reaction was planned</th>'
            '<th>none was planned</th><th>the tick was missed</th><th>SubmitTrajectory nodes</th></tr>' + "".join(rows) + "</table>")


def wiring_section(names: dict, uses: dict[str, tuple[str, ...]], uses_source: str, wires: dict) -> str:
    cells = cells_from_code()
    if cells:
        columns = list(cells)
        keys = [key for key in dict.fromkeys(key for cell in cells.values() for key in cell)]
        head = "<tr><th>name</th>" + "".join(f"<th>{E(column)}</th>" for column in columns) + "</tr>"
        body = "".join(f"<tr><td><code>{E(key)}</code></td>" + "".join(f"<td><code>{E(cells[column].get(key, ''))}</code></td>"
                                                                        for column in columns) + "</tr>" for key in keys)
        table = (f'<p class="m">Read from the cell files at build time: each column is one builder function, each cell the '
                 f'text bound to that name.</p><table class="wide">{head}{body}</table>')
    else:
        head = "<tr><th>name</th><th>kind</th>" + "".join(f"<th>{E(cell)}</th>" for cell in DESIGN_CELLS) + "</tr>"
        body = ""
        for name, kind, behind in DESIGN_WIRING:
            cells_html = (f'<td colspan="{len(DESIGN_CELLS)}">{E(behind[0])}</td>' if len(behind) == 1
                          else "".join(f"<td>{E(text)}</td>" for text in behind))
            body += f"<tr><td><code>{E(name)}</code></td><td class=m>{E(kind)}</td>{cells_html}</tr>"
        table = ('<p class="placeholder"><b>From the design, not from code.</b> No cell file builds a <code>CellWiring</code> yet. '
                 'This table is the design\'s (its section 1.2); the builder replaces it with what the cell files say as soon as they exist.</p>'
                 f'<table class="wide">{head}{body}</table>')
    by_part: dict[str, list[str]] = {}
    for leaf, parts in sorted(uses.items()):
        for part in parts:
            by_part.setdefault(part, []).append(leaf)
    ordered = [*names["devices"], *names["functions"]]
    leaf_rows = "".join(f"<tr><td><code>{E(part)}</code></td><td>{', '.join(f'<code>{E(leaf)}</code>' for leaf in by_part.get(part, [])) or '<span class=m>no leaf</span>'}</td></tr>"
                        for part in ordered)
    loop_rows = "".join(f"<tr><td><code>{E(part)}</code></td><td class=m>no leaf: the loop keeps it and publishes its reading on the blackboard</td></tr>"
                        for part in names["loop"])
    derived = ""
    if wires.get("error"):
        derived = f'<p class="m">robot_bt.wiring could not derive the wires: {E(wires["error"])}</p>'
    elif wires:
        wire_rows = "".join(f"<tr><td><code>{E(source)}</code></td><td>→</td><td><code>{E(target)}</code></td></tr>"
                            for source, target in wires["direct"])
        problems = "".join(f"<li><code>{E(problem)}</code></li>" for problem in wires["problems"])
        derived = (f'<details><summary><b>The wires the tree implies</b> <span class="m">{len(wires["direct"])} direct wires between '
                   f'parts that nobody drew, derived by robot_bt.wiring</span></summary>'
                   f'<p>These are not drawn by this report. <code>python3 -m robot_bt.wiring</code> (the peer session\'s derivation, used as it is) '
                   f'reads <code>{E(wires["tree"])}</code> and writes down which part\'s output reaches which part\'s input because two leaves '
                   f'share a port value. Its own line: <code>{E(wires["summary"])}</code>.</p>'
                   f'<table>{wire_rows}</table>'
                   + (f'<p>Problems it reported:</p><ul>{problems}</ul>' if problems else "") + "</details>")
    return (table + f'<h3>Which leaf uses which name</h3><p class="m">From {E(uses_source)}.</p>'
            f'<table><tr><th>name</th><th>leaves that use it</th></tr>{leaf_rows}{loop_rows}</table>' + derived)


def timing_section(facts: dict[str, Fact], names: dict, results: dict) -> str:
    def row(what: str, key: str) -> str:
        if key not in facts:
            return f"<tr><td>{what}</td><td class=n>{NOT_MEASURED}</td><td class=m></td></tr>"
        return f"<tr><td>{what}</td><td class=n><b>{E(facts[key].value)}</b></td><td class=m>{E(facts[key].kind)}: {E(facts[key].source)}</td></tr>"

    measured = "".join((
        row("Control period on the rig", "rig_period"), row("Control period in the sim cells", "sim_period"),
        row("Planning rate, first value", "planning_rate"),
        row("One tree tick, 12-node stand-in tree, Python engine", "tick_12_python"),
        row("One tree tick, 12-node stand-in tree, C++ engine in process", "tick_12_cpp"),
        row("One tree tick, 12-node stand-in tree, C++ engine called from Python", "tick_12_cpp_from_python"),
        row("One tree tick, 30-node stand-in tree, Python engine", "tick_30_python"),
        row("One tree tick, 30-node stand-in tree, C++ engine in process", "tick_30_cpp"),
        row("One tree tick, 30-node stand-in tree, C++ engine called from Python", "tick_30_cpp_from_python"),
        row("Cases where the two engines give the same ticks and answer", "conformance"),
    ))
    times = results["times"]
    waiting = "".join(f"<tr><td><code>{E(name)}</code>: one call</td><td class=n>{E(times.get(name, NOT_MEASURED))}</td>"
                      f"<td class=m>{E(results['sources'].get('forward_pass_times.json', 'forward_pass_times.json of a run folder'))}</td></tr>"
                      for name in names["functions"])
    waiting = (f"<tr><td>One tick of the small tree, and of the pick tree in the planning loop</td><td class=n>{E(times.get('tree_tick', NOT_MEASURED))}</td>"
               f"<td class=m>{E(results['sources'].get('tree_tick.json', 'tree_tick.json of a run folder'))}</td></tr>" + waiting
               + f"<tr><td>One whole pick, per root</td><td class=n>{NOT_MEASURED}</td><td class=m>the runs' summaries</td></tr>")
    return (f'<table><tr><th>what</th><th>value</th><th>where it comes from</th></tr>{measured}{waiting}</table>'
            f'<p class="m">The tick costs were measured on two stand-in trees with scripted leaves, not on the pick trees: '
            f'{E(printed(facts, "bench_conditions"))} The bench file asks for them to be read to about a factor of 1.5.</p>')


def status_table(status: dict[str, bool], results: dict) -> str:
    def state(flag: bool, yes: str = "on disk", no: str = "not yet") -> str:
        return f"<b>{yes}</b>" if flag else f'<span class="m">{no}</span>'

    ran = bool(results["times"]) or bool(results["sources"])
    rows = (
        ("The controller's <code>submit</code> with a start time, <code>cancel_pending</code>, <code>predicted_state</code>", "robot_controllers", state(status["jtc_submit"])),
        ("<code>Call</code> (submit, poll, cancel) with an inline and a worker binding", "robot_bt <code>call.py</code>", state(status["call"])),
        ("The tree controller switch, <code>engine=\"python\" | \"cpp\"</code>", "robot_bt <code>cpp_controller.py</code>", state(status["engine_switch"])),
        ("The C++ engine ticking Python leaves in process", "robot_bt branch <code>cpp/host-leaves</code>", state(status["host_leaves"], "merged to main", "on its branch, not on main")),
        ("Port values, the rules as pure functions, the wiring-table type", "robot_skills <code>pick_loop/bt_*.py</code>", state(status["parts"])),
        ("The leaves", "robot_skills <code>skills/leaves/</code>",
         state(status["leaves"], "committed" if status["leaves_committed"] else "on disk, not committed yet")),
        ("The trees", "robot_skills <code>skills/trees/</code>, <code>tasks/trees/</code>",
         state(status["trees"], "committed" if status["trees_committed"] else "on disk, not committed yet",
               "not yet: the drawings below come from the design drafts")),
        ("The control loop's period, one function for every cell (<code>run_period</code>)", "robot_skills <code>pick_loop/bt_loop.py</code>", state(status["control_period"])),
        ("The planning loop's period, beside it", "robot_skills <code>pick_loop/bt_loop.py</code>", state(status["planning_period"])),
        ("The thread → Hz mapping in the wiring table's type (<code>{\"control\": 100, \"planning\": 20}</code>)", "robot_skills <code>pick_loop/bt_parts.py</code>", state(status["thread_rates"])),
        ("The cell files that fill the wiring table", "pick_loop_agent", state(status["cell_wiring"])),
        ("A cell that runs the two loops", "pick_loop_agent", state(status["loop"])),
        ("Timing files from a run of the new stack", E(results["folder"]) or "a run folder", state(ran, "found", "none yet")),
    )
    return ("<table><tr><th>part</th><th>where</th><th>state when this page was built</th></tr>"
            + "".join(f"<tr><td>{what}</td><td class=m>{where}</td><td>{now}</td></tr>" for what, where, now in rows) + "</table>")


def build_page(*, diagram: Diagram, facts: dict[str, Fact], status: dict[str, bool], names: dict, trees: dict[str, TreeFile],
               drawings: dict[str, str], tree_source: str, uses: dict[str, tuple[str, ...]], uses_source: str, wires: dict,
               results: dict, verdict: str, paths: dict[str, Path]) -> str:
    shas = " · ".join(f"{repo.name} <code>{short_sha(repo)}</code>" for repo in (ROBOT_SKILLS, ROBOT_BT, ROBOT_CONTROLLERS, PICK_LOOP_AGENT))
    verdict_html = (f'<p class="verdict">{verdict}</p>' if verdict else
                    '<p class="placeholder"><b>VERDICT: NOT WRITTEN YET.</b> This line is filled in once the sim, rig and SPPM runs '
                    'have reported. Until then this page shows the design as drawn from the tree files, and says for every part whether it is on disk.</p>')
    timeouts = sum(node.tag == "Timeout" for tree in trees.values() for node in nodes_of(tree.body))
    drafts_note = ("" if "(not robot_skills)" not in tree_source else
                   f'<p class="placeholder"><b>The trees below are the design drafts.</b> They were drawn from <code>{E(tree_source)}</code>, '
                   f'not from robot_skills. Rebuild with <code>--trees {DEFAULT_TREES}</code> once the tree files are there.</p>')
    subtree_notes = {
        "GetGrasp": "your Get Grasp list: unused proposals, else fresh ones; then the start state; then the rank",
        "PlanGraspMotion": "your Plan Grasp Motion list, every step on a port",
        "GoToReady": "plan and submit the move to ready; does nothing when the arm is already heading there",
        "WindDown": "after a stop or a natural end: finish or turn back the open pick, tally, park",
        "RefreshProposals": "where proposals come from in this cell: PrepareProposals, then detect",
        "PrepareProposals": "this cell's camera: wait for a clear view, trigger, await the frame",
    }
    roots_html = "".join(tree_figure(root, drawings[root], trees[root].body, open_now=False,
                                     note="its subtrees drawn as one box each; wide, so scroll sideways")
                         for root in ROOTS if root in drawings)
    shared_html = "".join(tree_figure(name, drawings[name], trees[name].body, open_now=False, note=E(subtree_notes.get(name, "")))
                          for name in SHARED if name in drawings and name != "ExecuteGraspMotion")
    execute_html = (tree_figure("ExecuteGraspMotion", drawings["ExecuteGraspMotion"], trees["ExecuteGraspMotion"].body, open_now=True,
                                note="the frame marks the reactive profile: only checks and same-tick commands inside")
                    if "ExecuteGraspMotion" in drawings else "")
    site = next((found for found in (call_site(trees, root, "ExecuteGraspMotion") for root in ROOTS if root in trees) if found), "")
    execute_caller = (f"In the tree files today its caller is <code>{E(site)}</code>, inside the root; the split puts a stand-in "
                      f"there and runs the subtree itself in the control loop." if site else "")
    planning_rate, rig_rate = printed(facts, "planning_rate"), printed(facts, "rig_rate")
    function_count = len(names["functions"])
    stray = commands_outside_execute(trees)
    split_note = ('<p class="placeholder"><b>THE SPLIT IS BEING BUILT.</b> The leaves and the tree files are on disk; the two loop '
                  'functions, the thread → Hz mapping and the small tree\'s own file are not yet. robot_bt reads an address on a '
                  'leaf\'s call site today; reading one on a SubTree call site is asked of its owner, so until then the cell\'s '
                  'table says which thread ticks ExecuteGraspMotion. In the tree files today '
                  + (f'{sum(stray.values())} submit or cancel nodes still sit outside ExecuteGraspMotion ('
                     + ", ".join(f"<code>{E(name)}</code> {count}" for name, count in sorted(stray.items()))
                     + '), and the start ladder asks the controller for its predicted state; ' if stray else '')
                  + 'how those reach the control loop is not in the ruling yet, so the diagram draws no line for them.</p>')
    fact_rows = "".join(f"<tr><td><code>{E(key)}</code></td><td class=n><b>{E(fact.value)}</b></td><td>{E(fact.kind)}</td><td class=m>{E(fact.source)}</td></tr>"
                        for key, fact in facts.items())
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Pick loop on behaviour trees</title>
<style>{PAGE_CSS}{diagram_css()}</style></head>
<body data-report="pick-loop-bt-{REPORT_DATE}.html">
<h1>Pick loop on behaviour trees</h1>
<p class="m">{REPORT_DATE} · built {date.today().isoformat()} by <code>robot_skills/docs/pick_loop_bt_report.py</code> · {shas}</p>
{verdict_html}

<h2>The system: two loops, one tree description</h2>
<p><b>Redrawn after your correction of 2026-12-02: planning moved out of the control loop.</b> The first drawing ticked the whole
pick tree inside the control period. Now the pick tree is ticked by a planning loop at its own slower rate, and only a small tree
(a controller-healthy guard and ExecuteGraspMotion) is ticked in the control loop.</p>
<div class="fig">{diagram_to_svg(diagram, standalone=False)}</div>
<p class="m">The same picture as a file: <code>{E(str(paths["system_svg"]))}</code>. The same rows as a canvas you can rearrange in Obsidian:
<code>{E(str(paths["canvas"]))}</code>.</p>

<h3>How to read it</h3>
<ul>
<li><b>Top to bottom is slow to fast.</b> The description read once per run, the planning loop ({planning_rate} to start), the control
loop ({rig_rate} on the rig), then the motor boards.</li>
<li><b>A loop is a thread, and the rate belongs to the thread.</b> The planning loop is thread "planning": it ticks the pick tree
(the root, its guards, GetGrasp, PlanGraspMotion, the keep-fresh loops). The control loop is thread "control": it ticks only the
small tree. The rates are written once, in the wiring table's mapping thread → Hz.</li>
<li><b>Where they run is an address: computer / process / thread.</b> On the rig they are two threads of process "main", so the
hand-off goes across threads. A sim cell ticks the planning tree every Nth control period on one thread (same thread), so a run
repeats exactly. Same table, one line different.</li>
<li><b>The hand-off is the only thing between them.</b> Down: a bundle (the trajectory with its future start time, the reactions
planned ahead, the decision times), a cancel by name, and stopping. Up: outcome, attempt, executing, controller status, grasp status
and state, each stamped. One place each way, and the latest value wins.</li>
<li><b>The slower loop loses no precision.</b> A trajectory carries its own start time and its reactions are planned ahead, so the
control loop still reacts within one control period. A bundle only has to come down one planning period plus one control period early.</li>
<li><b>Only the small tree writes to the controller.</b> No line runs from the planning loop to the controller. Everything that can
take longer than a tick (the {function_count} function parts, the camera) hangs off the planning loop, behind a request that is
answered on a later tick.</li>
<li><b>It is still one description.</b> The tree files expand to one tree. A call site may carry the address
(<code>&lt;SubTree ID="ExecuteGraspMotion" _thread="control" .../&gt;</code>) and the cell's table overrides it. A {PART_MARK} is a
named part: the wiring table says what is behind the name. A dashed outline is a part that is designed and not on disk yet.</li>
</ul>
{split_note}
<h3>What is on disk today</h3>
{status_table(status, results)}
{note_box("The system diagram")}

<h2>The three trees: same leaves, three roots</h2>
<p>Your three proposals, runnable side by side. They share every leaf and every subtree below the root; this table is what differs.
The settings in grey are read from the tree files.</p>
{drafts_note}
{differs_table(trees)}
<h3>The three roots side by side</h3>
<p class="m">Each root as an outline of its own file (names and the settings written as literals; ports left out). A marked line is one the
baseline, PickLoopSequential, does not have; in the baseline's own column, one that PickLoopContingent does not have. Subtrees (⧉) are
not opened here.</p>
{outlines_side_by_side(trees)}
<h3>Each root, drawn by robot_bt</h3>
<p class="m">Drawn by <code>python3 -m robot_bt svg</code>, with every port on the picture. → Sequence, ? Fallback, ⇉ and ⁇ their
reactive forms, ∥ Parallel, ! Inverter, ✓ ForceSuccess, ∞ KeepRunningUntilFailure, ↻ Retry; green = a check, blue = an action, dashed
purple = a subtree. The drawings are several screens wide because a subtree box prints every port: open one and scroll sideways.</p>
{roots_html}
<h3>The shared subtrees</h3>
{shared_html}
{note_box("The three trees")}

<h2>ExecuteGraspMotion up close: a table of reactions written as a tree</h2>
<p>This is the tree the control loop ticks, behind a controller-healthy guard. It remembers nothing: one call is one fresh reading,
top to bottom, and it always answers in the same tick. {execute_caller}</p>
<ol>
<li><b>Controller healthy?</b> An aborted controller ends it at once.</li>
<li><b>Primary handed over?</b> If not, submit the primary trajectory and score the answer: accepted opens the attempt, refused closes it.
A bundle is handed over once, however often the subtree is halted and entered again.</li>
<li><b>While the attempt is open:</b> is the controller still running our trajectory (if not, the attempt is scored cancelled)? Then the
decision rows below, each of which fires once.</li>
<li><b>Still open?</b> SUCCESS means "still open, call me again next tick". FAILURE means "over: read <code>{{outcome}}</code>".
It never answers RUNNING.</li>
</ol>
<h3>The decision rows</h3>
{decision_rows(trees)}
<p class="m">Row names, points, lead ticks and the count of SubmitTrajectory nodes are read from the tree file; the words are the design's
(its sections 3 and 5.4). What the monitor does not see today: it only says held or empty, a slip between two decisions is seen at the
next decision, and a second object in the jaw is not detected at all.</p>
{execute_html}
{note_box("ExecuteGraspMotion up close")}

<h2>The wiring table: name → implementation, per cell</h2>
<p>A leaf names the parts it uses and gets only those. What is behind each name is decided in one place per cell.</p>
{wiring_section(names, uses, uses_source, wires)}
{note_box("The wiring table")}

<h2>Timing: measured numbers only</h2>
{timing_section(facts, names, results)}
{note_box("Timing")}

<h2>Results</h2>
<h3>Sim</h3>
<p class="placeholder"><b>NO RESULTS YET.</b> Filled from the sim lane's run folders: the three roots on the same ruler, with a video of each.</p>
<h3>Rig</h3>
<p class="placeholder"><b>NO RESULTS YET.</b> Filled from the rig lane's run folders: the twin first, then the real arm.</p>
<h3>SPPM rungs</h3>
<p class="placeholder"><b>NO RESULTS YET.</b> Filled with the rung matrix in three tiers (green, yellow, red) and the gate it is judged by.</p>

<h2>Decision surface</h2>
<p class="placeholder"><b>NOT WRITTEN YET.</b> Done and proved · decided for you (each with its undo) · left · needs you · deliberately not done.</p>

<h2>Where each number on the diagram comes from</h2>
<details><summary class="m">{len(facts)} values, each with its source and whether it was measured, read from code, or set by a design ruling</summary>
<table><tr><th>value</th><th>printed as</th><th>kind</th><th>source</th></tr>{fact_rows}</table>
<p class="m">Timeout nodes in the tree files drawn here: {timeouts}. Tree folder: <code>{E(tree_source)}</code>.</p></details>

<h2>Your notes</h2>
<p class="m">Write in any "note on this section" box above, then press the button: it gathers them as Markdown, named by section, ready to paste.</p>
<p><button id="feedback-copy" type="button">Gather my notes</button></p>
<textarea id="feedback-out" readonly></textarea>
<script>{FEEDBACK_JS}</script>
</body></html>
"""


# ---------------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--trees", type=Path, default=DEFAULT_TREES,
                        help="the tree folder: a robot_bt tree folder (robot_skills' source), or a folder of bare XML files")
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS, help="a folder of run folders; it may be absent")
    parser.add_argument("--page", type=Path, default=None, help=f"the page (default {DEFAULT_PAGE}, or reports/media/ when it inlines media)")
    parser.add_argument("--media", type=Path, default=DEFAULT_MEDIA, help="where the SVG files go")
    parser.add_argument("--canvas", type=Path, default=DEFAULT_CANVAS, help="the JSON Canvas file; 'none' writes no canvas")
    parser.add_argument("--svg-copy", type=Path, default=DEFAULT_SVG_COPY,
                        help="a second copy of the system diagram SVG (the vault note embeds it); 'none' writes none")
    parser.add_argument("--verdict", default="", help="the verdict line (HTML); empty leaves the placeholder")
    args = parser.parse_args()

    tree_folder = args.trees.absolute()  # as given: /home/bam/robot_skills is a link, and its own spelling is the one to print
    trees = find_trees(tree_folder)
    missing = [name for name in (*ROOTS, "ExecuteGraspMotion") if name not in trees]
    if missing:
        print(f"no tree file for {', '.join(missing)} under {tree_folder}; give --trees a folder that has them", file=sys.stderr)
        return 2
    from_robot_skills = tree_folder.resolve() == DEFAULT_TREES.resolve()
    facts, status, names = read_facts(), read_status(), read_wiring_names()
    results = read_results(args.results)
    tree_source = str(tree_folder) if from_robot_skills else f"{tree_folder} (not robot_skills)"
    if from_robot_skills:
        drawn_from = "robot_skills" + ("" if status["trees_committed"] else " (on disk, not committed yet)")
    else:
        drawn_from = "the design drafts (not robot_skills' files)"

    with tempfile.TemporaryDirectory(prefix="pick_loop_bt_report_") as scratch_name:
        scratch = Path(scratch_name)
        has_leaves = any(tree_folder.rglob("leaves/*.py"))
        repo = tree_folder if has_leaves else stub_repo(tree_folder, trees, scratch)
        boxes = tuple(name for name in SHARED if name in trees)
        drawings = {root: draw_tree(repo, root, boxes) for root in ROOTS}
        for name in boxes:
            drawings[name] = draw_tree(repo, name, tuple(other for other in boxes if other != name))
        uses, kinds, uses_source = leaf_uses(repo)
        wires = derive_wires(repo, "PickLoopContingent", uses, kinds, scratch)
        wires["tree"] = "PickLoopContingent"

    diagram = system_diagram(facts, status, names, trees, drawn_from, results["times"])
    media = args.media.absolute()
    media.mkdir(parents=True, exist_ok=True)
    paths = {"system_svg": media / "system.svg", "canvas": args.canvas if str(args.canvas) == "none" else args.canvas.absolute()}
    paths["system_svg"].write_text(diagram_to_svg(diagram, standalone=True))
    if str(args.svg_copy) != "none":
        args.svg_copy.absolute().parent.mkdir(parents=True, exist_ok=True)
        args.svg_copy.absolute().write_text(diagram_to_svg(diagram, standalone=True))
        print(f"svg     {args.svg_copy.absolute()}  (the copy a vault note embeds)")
    for name, svg in drawings.items():
        (media / f"{name}.svg").write_text(svg)

    if str(args.canvas) != "none":
        canvas = diagram_to_canvas(diagram, (
            "Built by `robot_skills/docs/pick_loop_bt_report.py`; the report page shows the same rows as a picture.",
            ("[[Pick Loop as Behaviour Trees over Cascading Controllers — Sharpened Design and Prior Art (2026-12-02)]] · "
            "[[Daily Note - Dec 2 2026#Improving Pick loops]]"),
        ))
        wrong = validate_canvas(canvas)
        if wrong:
            print("canvas not written:\n  " + "\n  ".join(wrong), file=sys.stderr)
            return 3
        paths["canvas"].parent.mkdir(parents=True, exist_ok=True)
        paths["canvas"].write_text(json.dumps(canvas, indent=1, ensure_ascii=False) + "\n")
        print(f"canvas  {paths['canvas']}  {len(canvas['nodes'])} nodes, {len(canvas['edges'])} edges, valid")

    page = build_page(diagram=diagram, facts=facts, status=status, names=names, trees=trees, drawings=drawings,
                      tree_source=tree_source, uses=uses, uses_source=uses_source, wires=wires, results=results,
                      verdict=args.verdict, paths=paths)
    inlined = sum(len(match) for match in re.findall(r"data:[a-z]+/[^\"')]+", page))
    out = args.page or (DEFAULT_PAGE.parent / "media" / DEFAULT_PAGE.name if inlined >= INLINE_MEDIA_LIMIT else DEFAULT_PAGE)
    out = out.absolute()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page)
    size = out.stat().st_size
    print(f"page    {out}  {size / 1024:.0f} KB on disk ({100 * size / PREVIEW_LIMIT:.0f} % of the preview's limit), "
          f"{len(quote(page)) / 1024:.0f} KB as a data URL, {inlined / 1024:.0f} KB of inlined media")
    print(f"svg     {paths['system_svg']}  and {len(drawings)} trees in {media}")
    print(f"trees   {tree_source}; robot_bt.wiring: {wires.get('summary') or wires.get('error')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
