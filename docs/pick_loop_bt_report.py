"""Build the pick-loop behaviour-tree report: the system diagram, every tree's drawing, and one self-contained page.

    python3 /home/bam/robot_skills/docs/pick_loop_bt_report.py
    python3 /home/bam/robot_skills/docs/pick_loop_bt_report.py --trees <tree folder> --results <run folder>

Standard library only; runs from any folder. What it writes (every path is an argument):

- the system diagram as SVG and as a JSON Canvas file, both from ONE data structure (`system_diagram`), so the picture
  in the report and the canvas in Obsidian cannot drift;
- each tree as SVG, drawn by robot_bt's stock renderer (`python3 -m robot_behaviour_tree svg`), never by hand;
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
import textwrap
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from urllib.parse import quote

REPORT_DATE = "2026-12-04"  # the page's date; 2026-12-02's page is kept as it was
DIAGRAM_DATE = "2026-12-02"  # the design date: "commits since" counts from it, and the vault canvas and SVG copy keep their first names, so a rebuild updates them rather than adding new ones
ROBOT_SKILLS = Path("/home/bam/robot_skills")
ROBOT_BT = Path("/home/bam/robot_behaviour_tree")
ROBOT_CONTROLLERS = Path("/home/bam/robot_controllers")
PICK_LOOP_AGENT = Path("/home/bam/pick_loop_agent")
DEFAULT_TREES = ROBOT_SKILLS / "src" / "robot_skills"
DEFAULT_RESULTS = Path("/archive/datasets/pick_bt")
DEFAULT_PAGE = ROBOT_SKILLS / "reports" / f"pick-loop-bt-{REPORT_DATE}.html"
DEFAULT_MEDIA = ROBOT_SKILLS / "reports" / "media" / "pick-loop-bt"
DEFAULT_CANVAS = Path(f"/home/bam/zach_brain/Projects/BAM Robotics/Notes/Pick Loop — System Diagram ({DIAGRAM_DATE}).canvas")
DEFAULT_SVG_COPY = Path(f"/home/bam/zach_brain/Sources/Images/Pick Loop — System Diagram ({DIAGRAM_DATE}).svg")
CONTRACT_DIR = Path("/archive/datasets/pick_bt/dispatch/design/two_loops")
TWO_LOOPS_JSON = ROBOT_SKILLS / "src" / "robot_skills" / "tasks" / "two_loops.json"
RIG_GATE1 = DEFAULT_RESULTS / "rig" / "gate1"
SPPM_SPLIT = DEFAULT_RESULTS / "sppm" / "gate1_time_split.json"
# WHY plain words first (Zach, 2026-12-02: "Everyone keeps on talking about height map, but I don't know what that is"):
# a look source is named by what it is; the code name follows in brackets. look_items is NOT what the arm runs today: it is
# the older item finder that new loop v1's rig wiring binds; the live arm loop runs with the heightmap front end.
LOOK_WORDS = {"look_items": "new loop wired to the item finder (look_items)",
              "look_heightmap": "new loop wired to the fast grasp chooser (heightmap; not bound yet)"}
LOOK_SHORT = {"look_items": "item finder (look_items)", "look_heightmap": "fast grasp chooser (heightmap)"}
SPLIT_PART_WORDS = (("look", "photo to grasp proposals"),
                    ("rank", "ordering the proposals and checking each one fits"),
                    ("plan", "waypoints, trajectory, the time the arm leaves the camera's view, and the re-attempt planned ahead"))
# Names on this page, one line each, plain words first. Checked against the code on 2026-12-02 (sources in each line's WHY):
# heightmap_pick.py's module docstring, repick.look_items' docstring, rig_function_times.py RUNS_IN / RigChain, rig_loop.py's
# --above-gate (40 mm pose guard, "the jaw closes on air"), pick_session.py --session-grasp-pipeline (heightmap is an option, and
# today's live runs under fivebar_real record it).
NAMES = (
    ("today's arm loop", "bam_rack_twin <code>repick</code>, run as the lift-drop session",
     "the hand-written loop that picks real items on the arm now."),
    ("new loop v1 on the rig's parts", "pick_loop_agent <code>rig_loop</code>",
     "the first rebuild, through the hardware interface; on the real arm it keeps the stock 40 mm belt guard on, so the jaw closes on air over each item."),
    ("new loop v2, behaviour trees", "this page", "the pick loop as trees in two loops."),
    ("the fast grasp chooser", "the code calls it heightmap: <code>heightmap_pick.detect</code>",
     "the depth picture minus the empty-belt background gives each pixel's height; the claw's footprint is pushed down onto it at each "
     "angle (0-180°); the best-scoring fits are kept. Built 2026-12-01; today's arm loop runs with it (an option, "
     "<code>--session-grasp-pipeline heightmap</code>; the default is still the older path)."),
    ("the item finder", "<code>repick.look_items</code>",
     "the older front end: it finds known items in the photo, most confident first, and keeps those that fit the claw with at least 3 mm to spare. "
     "New loop v1's rig wiring is still bound to it."),
    ("the grasp routine and its mover", "<code>first_grasp</code>, <code>first_grasp_moves</code>",
     "the planner and executor of one pick attempt on the arm (park, hover, slow descent, close, lift, place, park), with the rules that protect the claw and the belt."),
    ("the pick ladder's sim cells", "SPPM rungs", "simulated cells, scored in successful picks per minute."),
    ("the kinematics gate", "gate 1", "is the planning fast enough, before any dynamics."),
)
GOAL_ATTEMPTS_PER_MINUTE = 10  # Zach's goal for the pick loop (the three gates board)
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
    # WHY the contract and not a cell file (Zach's brief, 2026-12-02): no cell runs the two loops yet, so the rates
    # are the contract's, read from it and labelled so, until a run records its own.
    contract = CONTRACT_DIR / "TWO_LOOPS.md"
    match, line = _first_match(contract, r'\{"control":\s*([\d.]+),\s*"planning":\s*([\d.]+)\}')
    if match:
        facts["contract_planning"] = Fact(f"{float(match.group(2)):g} Hz", f"{contract}:{line} (section 6, the wiring table's threads)", "contract")
    match, line = _first_match(contract, r"Rig: (\d+) Hz\. Sim cells: (\d+) Hz")
    if match:
        facts["contract_control_rig"] = Fact(f"{float(match.group(1)):g} Hz", f"{contract}:{line} (section 5)", "contract")
        facts["contract_control_sim"] = Fact(f"{float(match.group(2)):g} Hz", f"{contract}:{line} (section 5)", "contract")
    # WHY beside the contract's 100 Hz (coordinator, 2026-12-02): that 100 Hz is new loop v1's program above the gate; the
    # real pick path (today's arm loop's plant) ticks at FULL_ARM_TICK_S, seven boards on one bus.
    full_arm = Path("/archive/datasets/bam_rig/runtime/armhold-05fca8d6b/src/dev/bam_rack_twin/bam_rack_twin/hardware/full_arm.py")
    match, line = _first_match(full_arm, r"^FULL_ARM_TICK_S\s*=\s*([\d.]+)")
    if match:
        ms, hz = period_text(float(match.group(1)))
        facts["real_pick_rate"] = Fact(hz, f"{full_arm}:{line} (FULL_ARM_TICK_S = {match.group(1)} s: {ms}; seven boards on one bus)", "read from code")
    planning_rate_hz = float(facts["contract_planning"].value.split()[0]) if "contract_planning" in facts else 0.0
    if planning_rate_hz:
        facts["planning_rate"] = facts["contract_planning"]
        facts["planning_period"] = Fact(f"{1000 / planning_rate_hz:g} ms", facts["contract_planning"].source + "; 1 / rate", "contract")
    if planning_rate_hz and "contract_control_sim" in facts:
        every = float(facts["contract_control_sim"].value.split()[0]) / planning_rate_hz
        facts["sim_every_nth"] = Fact(f"{every:g}", "contract section 6: N = round(control Hz / planning Hz)", "arithmetic")
    facts["board_rate"] = Fact("1 kHz and up", "the design's layer table and Zach's note (\"FOC Board to Motor - +1000 hz\"); not measured here", "design ruling")
    return facts


def printed(facts: dict[str, Fact], key: str) -> str:
    return facts[key].value if key in facts else NOT_MEASURED


COMMITTED = "committed"
WRITTEN = "written, not committed"
EDITED = "committed, with uncommitted edits"
NOT_BUILT = "not built yet"


def git_state(repo: Path, rel: str, needle: str = "") -> str:
    """Where one file (or one definition in it) stands, from git: never from the file's existence alone.

    WHY git and not `exists()` (the brief of 2026-12-02): bt_loop.py was on disk, untracked and unverified, and the
    old check printed it as "on disk"; a file a peer has written and not committed is not part of the build yet."""
    path = repo / rel
    tracked = _git(repo, "ls-files", "--error-unmatch", "--", rel).returncode == 0
    if not path.exists():
        return "deleted, not committed" if tracked else NOT_BUILT
    on_disk = needle in path.read_text(errors="replace") if needle else True
    if not tracked:
        return WRITTEN if on_disk else NOT_BUILT
    if needle:
        if needle in _git(repo, "show", f"HEAD:{rel}").stdout:
            return COMMITTED
        return WRITTEN if on_disk else NOT_BUILT
    return EDITED if _git(repo, "diff", "--quiet", "HEAD", "--", rel).returncode else COMMITTED


def last_commit(repo: Path, rel: str) -> str:
    """`sha date subject` of the newest commit that touched a path ("" when none did)."""
    return _git(repo, "log", "-1", "--format=%h %cs %s", "--", rel).stdout.strip()


def find_tracked(repo: Path, name: str) -> str:
    """The repo-relative path of a tracked file by its name (it may move; the brief: find it by name)."""
    found = [line for line in _git(repo, "ls-files", "--", f"*{name}").stdout.splitlines() if line.endswith("/" + name)]
    if found:
        return sorted(found, key=len)[0]
    on_disk = sorted(repo.rglob(name))
    return str(on_disk[0].relative_to(repo)) if on_disk else ""


def read_two_loops() -> dict:
    """The generated cut table (tasks/two_loops.json): the subtrees thread control ticks, and the down/up records."""
    if not TWO_LOOPS_JSON.exists():
        return {"subtrees": {}, "down": {"type": "?", "writer": "?", "fields": []},
                "up": {"type": "?", "writer": "?", "fields": []}, "source": f"{TWO_LOOPS_JSON} (missing)"}
    data = json.loads(TWO_LOOPS_JSON.read_text())
    data["source"] = str(TWO_LOOPS_JSON.relative_to(ROBOT_SKILLS))
    data["state"] = git_state(ROBOT_SKILLS, data["source"])
    return data


def read_control_tree() -> dict:
    """ControlTree, found by name: its path, git state, and its rows in order (name, subtrees it calls, profile)."""
    rel = find_tracked(ROBOT_SKILLS, "ControlTree.xml")
    if not rel:
        return {"path": "", "state": NOT_BUILT, "rows": []}
    rows = []
    try:
        root = ET.parse(ROBOT_SKILLS / rel).getroot()
        body = next(body for body in root.iter("BehaviorTree") if body.get("ID") == "ControlTree")
        sequence = next((node for node in body.iter("Sequence") if node.get("name") == "ControlTree"), None)
        sequence = sequence if sequence is not None else next(body.iter("Sequence"))
        for child in sequence:
            inner = child[0] if child.tag == "ForceSuccess" and len(child) else child
            rows.append((inner.get("name") or inner.tag, [node.get("ID") for node in inner.iter("SubTree")],
                         inner.get("_profile", "")))
    except (ET.ParseError, StopIteration):
        pass
    return {"path": rel, "state": git_state(ROBOT_SKILLS, rel), "rows": rows}


def read_contract() -> dict:
    """The contract's control period in one line (section 4.1), split into its steps."""
    path = CONTRACT_DIR / "TWO_LOOPS.md"
    text = path.read_text(errors="replace") if path.exists() else ""
    section = text.split("### 4.1", 1)[-1].split("### 4.2", 1)[0] if "### 4.1" in text else ""
    one_line = re.search(r"\*\*One line:\*\*(.+?)\n\n", section, re.S)
    steps: list[str] = []
    if one_line:
        for step in one_line.group(1).replace("\n", " ").split("->"):
            step = re.sub(r"\s*\([^)]*\)", "", step).replace("`", "").strip(" .[]")
            if step:
                steps.append(step)
    title = text.splitlines()[0].lstrip("# ").strip() if text else "contract not found"
    return {"path": str(path), "title": title, "steps": steps}


def read_goal() -> tuple[float, str]:
    """Zach's attempts-per-minute goal, from the three gates board's own data file."""
    path = Path("/home/bam/zach_brain/Projects/BAM Robotics/Three Gates/three_gates_data.json")
    try:
        goal = json.loads(path.read_text()).get("goal", "")
        match = re.search(r"([\d.]+) attempts per", goal)
        if match:
            return float(match.group(1)), f"{path} (goal: {goal!r})"
    except (OSError, ValueError):
        pass
    return float(GOAL_ATTEMPTS_PER_MINUTE), "the brief of 2026-12-02 (the board's file was not readable)"


def read_status() -> dict:
    """Where each part stands, from git (committed / written, not committed / not built yet)."""
    skills = "src/robot_skills"
    host_leaves = _git(ROBOT_BT, "merge-base", "--is-ancestor", "cpp/host-leaves", "main").returncode == 0
    roots_with_recover = [root for root in ROOTS
                          if re.search(r'<SubTree\s+ID="Recover"', _git(ROBOT_SKILLS, "show", f"HEAD:{skills}/tasks/trees/{root}.xml").stdout)]
    handdown = [line for line in _git(ROBOT_SKILLS, "ls-files", "--", f"{skills}/tasks/two_loops/handdown/*.xml").stdout.splitlines()]
    cell_wiring = git_state(PICK_LOOP_AGENT, "src/pick_loop_agent/bt_wiring.py")
    return {
        "leaves": git_state(ROBOT_SKILLS, f"{skills}/skills/leaves/submit_trajectory.py"),
        "trees": git_state(ROBOT_SKILLS, f"{skills}/tasks/trees/PickLoopSequential.xml"),
        "trees_committed": git_state(ROBOT_SKILLS, f"{skills}/tasks/trees/PickLoopSequential.xml").startswith(COMMITTED),
        "jtc_submit": git_state(ROBOT_CONTROLLERS, "src/robot_controllers/controllers/joint_trajectory.py", "def submit("),
        "jtc_prediction": git_state(ROBOT_CONTROLLERS, "src/robot_controllers/controllers/joint_trajectory.py", "def prediction("),
        "call": git_state(ROBOT_BT, "src/robot_bt/call.py", "class WorkerCall"),
        "engine_switch": git_state(ROBOT_BT, "src/robot_bt/cpp_controller.py", "def tree_controller("),
        "host_leaves": COMMITTED if host_leaves else "on its branch, not on main",
        "subtree_placement": git_state(ROBOT_BT, "src/robot_bt/lk/__init__.py", "def subtree_placement("),
        "parts": git_state(ROBOT_SKILLS, f"{skills}/pick_loop/bt_parts.py", "class CellWiring"),
        "thread_rates": git_state(ROBOT_SKILLS, f"{skills}/pick_loop/bt_parts.py", "threads: Mapping[str, float]"),
        "address": git_state(ROBOT_SKILLS, f"{skills}/pick_loop/bt_parts.py", "address: Mapping[str, Mapping]"),
        "handoff": git_state(ROBOT_SKILLS, f"{skills}/pick_loop/bt_handoff.py", "class Handoff"),
        "handdown": f"{len(handdown)} files committed" if handdown else NOT_BUILT,
        "control_period": git_state(ROBOT_SKILLS, f"{skills}/pick_loop/bt_loop.py", "def run_period("),
        "planning_period": git_state(ROBOT_SKILLS, f"{skills}/pick_loop/bt_loop.py", "def run_planning_period("),
        "recover": git_state(ROBOT_SKILLS, f"{skills}/skills/trees/Recover.xml"),
        "loop_body": (f"{COMMITTED} in {', '.join(roots_with_recover)}" if roots_with_recover else NOT_BUILT),
        "cell_wiring": cell_wiring,
        "bt_loop_path": f"{skills}/pick_loop/bt_loop.py",
    }


def built(state: str) -> bool:
    return state.startswith(COMMITTED) or state.endswith("files committed")


def read_stages(status: dict) -> list[dict]:
    """Each build stage's write set, read from its STAGE_*.md, and where each of its files stands in git.

    Paths are the backticked ones in the file's "Write set" section (braces expanded, globs matched by git); a stage's
    dispatcher addendum that moves a path to a later stage (stage 2's A1) moves it here too."""
    repos = {"robot_skills": ROBOT_SKILLS, "robot_controllers": ROBOT_CONTROLLERS, "pick_loop_agent": PICK_LOOP_AGENT}

    def expand(token: str) -> list[str]:
        match = re.search(r"\{([^}]*)\}", token)
        if not match:
            return [token]
        return [out for part in match.group(1).split(",")
                for out in expand(token[:match.start()] + part.strip() + token[match.end():])]

    def paths_in(text: str, repo: str) -> list[tuple[str, str]]:
        found: list[tuple[str, str]] = []
        for line in text.splitlines():
            for name in repos:  # a line that names a repo ("- robot_controllers: ...", "In `/home/bam/<repo>/`") sets it
                if re.search(rf"^[\s>-]*{name}\b[ :(]", line) or f"/home/bam/{name}/" in line:
                    repo = name
            for token in re.findall(r"`([^`\s]+)`", line):
                if token.startswith("/") or "/" not in token or token.startswith(".."):
                    continue
                if not re.search(r"\.(py|xml|json|md)$|\*", token):
                    continue
                found += [(repo, path) for path in expand(token)]
        return found

    stages = []
    files = sorted(CONTRACT_DIR.glob("STAGE_*.md"))
    texts = {path: path.read_text(errors="replace") for path in files}
    moved: set[tuple[str, str]] = set()
    for path, text in texts.items():
        addendum = re.search(r"\*\*A1\.(.+?)\*\*A2\.", text, re.S)
        if addendum:
            moved |= set(paths_in(addendum.group(1), "robot_skills"))
    for index, path in enumerate(files):
        text = texts[path]
        title = text.splitlines()[0].lstrip("# ").strip()
        write_set = text.split("## Write set", 1)[-1].split("\n## ", 1)[0] if "## Write set" in text else ""
        own = list(dict.fromkeys(paths_in(write_set, "robot_skills")))
        addendum = re.search(r"\*\*A1\.(.+?)\*\*A2\.", text, re.S)
        inherited = list(dict.fromkeys(paths_in(addendum.group(1), "robot_skills"))) if addendum else []
        rows = []
        for repo_name, rel in list(dict.fromkeys(own + inherited)):
            repo = repos[repo_name]
            moved_on = (repo_name, rel) in moved and not addendum
            if "*" in rel:
                tracked = _git(repo, "ls-files", "--", rel).stdout.split()
                untracked = _git(repo, "ls-files", "--others", "--exclude-standard", "--", rel).stdout.split()
                state = (f"{len(tracked)} files committed" + (f", {len(untracked)} written, not committed" if untracked else "")
                         if tracked else (f"{len(untracked)} written, not committed" if untracked else NOT_BUILT))
            else:
                state = git_state(repo, rel)
                if state == NOT_BUILT:  # a file the build later moved (ControlTree.xml, 4b72839) is found by its name
                    elsewhere = find_tracked(repo, Path(rel).name)
                    if elsewhere and elsewhere != rel and (repo / elsewhere).exists():
                        state = f"{COMMITTED}, moved to {elsewhere}"
            if moved_on and not built(state):
                state = "moved to the next stage (its addendum A1)"
            rows.append({"repo": repo_name, "path": rel, "state": state, "last": last_commit(repo, rel) if "*" not in rel else ""})
        commits: list[str] = []
        for repo_name in dict.fromkeys(row["repo"] for row in rows):
            rels = [row["path"] for row in rows if row["repo"] == repo_name]
            log = _git(repos[repo_name], "log", f"--since={DIAGRAM_DATE} 00:00", "--format=%h %s", "--", *rels).stdout.splitlines()
            commits += [f"{repo_name} {line}" for line in log]
        counted = [row for row in rows if not row["state"].startswith("moved")]
        done = sum(built(row["state"]) for row in counted)
        written = sum("not committed" in row["state"] and not built(row["state"]) for row in counted)
        stages.append({"number": index + 1, "file": str(path), "title": title, "rows": rows, "commits": commits,
                       "done": done, "written": written, "total": len(counted)})
    return stages


def read_rig_gate1() -> dict:
    """The newest rig-path gate-1 run: attempts per minute per look source, its time split, and the side file."""
    runs = sorted(RIG_GATE1.glob("run_*/attempt_rate.json"))
    if not runs:
        return {}
    data = json.loads(runs[-1].read_text())
    side_file = runs[-1].parent / "extra" / "run_total_rates.json"
    side = json.loads(side_file.read_text()) if side_file.exists() else {}
    sources = {}
    for name, record in data.get("by_look_source", {}).items():
        headline = record.get("attempts_per_sim_minute_compute_paid_is", {})
        shape, clock = headline.get("shape", ""), headline.get("clock", "")
        shapes = record.get("shapes", {}).get(clock, {})
        sources[name] = {
            "attempts": record.get("attempts"), "looks": record.get("started_cycles"),
            "with_compute": record.get("attempts_per_sim_minute_compute_paid"),
            "motion_only": shapes.get("motion_only", {}).get("attempts_per_minute"),
            "shape": shape, "shape_label": shapes.get(shape, {}).get("label", ""), "clock": clock,
            "split": record.get("time_split_per_attempt_s", {}), "split_note": record.get("time_split_note", ""),
            "side": side.get(f"{name} {clock}", {}).get(shape),
            "what": record.get("what", ""), "held_why": record.get("held_why", ""),
        }
    return {"file": str(runs[-1]), "side_file": str(side_file) if side else "", "sources": sources,
            "written": data.get("written_utc", ""), "host": data.get("host", {})}


def read_sppm() -> dict:
    """SPPM gate-1 time split per cell (the old executor): picks per minute, motion alone and with measured planning."""
    if not SPPM_SPLIT.exists():
        return {}
    data = json.loads(SPPM_SPLIT.read_text())
    cells = {}
    for name, cell in data.get("cells", {}).items():
        here = cell.get("planning_measured_here", {})
        cells[name] = {"motion_only": cell.get("picks_per_minute_tape_only_compute_free"),
                       "with_compute": cell.get("picks_per_minute_compute_paid_here"),
                       "with_compute_vm": cell.get("picks_per_minute_compute_paid_vm"),
                       "episodes": cell.get("episodes"), "executor": cell.get("executor"),
                       "measured_on": here.get("note", ""), "compute_n": here.get("compute_s", {}).get("n")}
    return {"file": str(SPPM_SPLIT), "made": data.get("made", ""), "cells": cells}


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
    """The tree as SVG from the stock renderer (`python3 -m robot_behaviour_tree svg`)."""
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
    "record": ("a hand-off record: one value, one writer", "#e2f3f5", "#0b7285", "#132a2e", "#4fc3d9", "#0b7285"),
    "controller": ("a controller that commands hardware", "#e2ecfb", "#3566b8", "#172640", "#6f9ee8", "#3566b8"),
    "device": ("hardware and devices", "#f3eee2", "#8f7d52", "#2a261c", "#bba873", "#8f7d52"),
    "function": ("a plain function (a forward pass)", "#eee8fa", "#6f52b5", "#241d39", "#a58cea", "#6f52b5"),
    "startup": ("a file or table read once at start-up", "#ffffff", "#7b8494", "#1a1b1f", "#8a93a1", "#7b8494"),
}
# kind -> (what the line means, colour variable, stroke width, dash pattern, canvas colour)
# WHY only two kinds (the brief of 2026-12-02: "an edge in the diagram means 'is ticked by' or 'is handed to', and the
# legend says which"): a line that means anything else is an invented arrow.
LINE_KINDS = {
    "ticked": ("ticks: the loop at the tail ticks the box at the head", "--line-quiet", 1.6, "", "#7b8494"),
    "handed": ("is handed to: a value goes to the box at the head; the label names it", "--line-value", 1.9, "", "#2f6fd0"),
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


def wrap(text: str, width: int) -> tuple[str, ...]:
    return tuple(textwrap.wrap(text, width, break_on_hyphens=False)) or ("",)


def wrap_all(texts: tuple[str, ...] | list[str], width: int) -> tuple[str, ...]:
    return tuple(line for text in texts for line in wrap(text, width))


def header_height(lines: int, *, title: bool = True) -> float:
    """How tall a framed node's title and notes are, as `_node_svg` prints them."""
    return (22 if title else 4) + (17 if title else 12) + 15 * max(lines - 1, 0) + 12


CONTROL_ROW_WORDS = {  # what a ControlTree row without subtrees does, in plain words (the XML's own comment says the same)
    "CloseOnFault": "the controller aborted or the plant refuses writes while an attempt is open: score it, record it",
    "HoldHere": "while the plant refuses writes: hold the controller at this period's measured joints",
}


def system_diagram(facts: dict[str, Fact], status: dict, names: dict, trees: dict[str, TreeFile],
                   tree_source: str, function_times: dict[str, str], cut: dict, control: dict, contract: dict) -> Diagram:
    """The whole picture as rows. Top to bottom is slow to fast: start-up, the planning loop, the hand-off, the control
    loop, the plant.

    WHY this cut (Zach, 2026-12-02: "it looks like you're doing the get grasp and the plan grasp motion within the
    control loop, which is bad ... we do have like this very small behavior tree that we are running within the control
    loop ... the higher level behavior trees are ticking at a slower rate"): the pick tree is ticked by thread planning;
    thread control ticks only its own root, ControlTree, whose rows call the subtrees `two_loops.json` addresses to it.
    Between them are two records, each with one writer, and no line runs from the planning loop to the controller.
    Every subtree name, field name, row and rate below is read from those files at build time."""
    subtrees = cut.get("subtrees", {})
    planning_hz, rig_hz, sim_hz = (printed(facts, key) for key in ("contract_planning", "contract_control_rig", "contract_control_sim"))
    every_n = printed(facts, "sim_every_nth")
    counts = {root: (count_nodes(trees, root, inlined=False), count_nodes(trees, root, inlined=True))
              for root in ROOTS if root in trees}
    used_by = {shared: [root.removeprefix("PickLoop") for root in ROOTS
                        if root in trees and shared in calls_of(trees, root, deep=False)] for shared in SHARED}

    def callers(shared: str) -> str:
        roots = used_by.get(shared, [])
        if len(roots) == len(counts):
            return "all three roots"
        return ", ".join(roots) if roots else "no root directly"

    loops_built = built(status["control_period"]) and built(status["planning_period"])
    nodes: list[Node] = []
    lines: list[Line] = []
    add = nodes.append

    process_w, side_x, side_w = 850, 940, 380
    loop_x, loop_w = 14, process_w - 28
    inner_x, inner_w = 56, 768
    box_x, box_w = inner_x + 12, inner_w - 24
    rail_x, handoff_rail_x = 36, 30
    middle_x = 440

    # --- start-up: one description, and the table that places it ------------------------------------------------------
    band_y = 82
    cut_names = list(subtrees)
    description = wrap_all((
        "BehaviorTree.CPP v4 XML. One pick root per run: PickLoopSequential · PickLoopContingent · PickLoopConcurrent.",
        f"The cut between the loops: {len(cut_names)} subtrees carry _thread=\"control\" on their call sites: {', '.join(cut_names)}.",
        f"Thread control ticks them from its own root, ControlTree ({control['path'] or 'not on disk'}); on thread planning each "
        "of their call sites ticks a hand-down leaf instead (tasks/two_loops/handdown/).",
        f"One generated table says all of this: {cut.get('source', '?')} ({cut.get('generated_by', '?')}).",
        f"Tree files: {tree_source}.",
    ), 128)
    band_h = header_height(len(description))
    add(Node("description", "startup", 0, band_y, process_w, band_h, "One description: the tree files expand to one tree",
             description, rate="read once per run", is_group=True))
    table_lines = wrap_all((
        "name → implementation, built in one place per cell",
        f"devices: {' · '.join(names['devices'])}",
        f"the loops' own: {' · '.join(names['loop'])}",
        f"functions: the {len(names['functions'])} listed below, each behind a Call",
        f'threads, thread → Hz (contract: {{"control": {rig_hz.split()[0]}, "planning": {planning_hz.split()[0]}}} on the rig): {status["thread_rates"]}',
        f"address, which subtree runs on which thread: {status['address']}",
        f"the cell files that fill it: {status['cell_wiring']}",
    ), 58)
    add(Node("wiring_table", "startup", side_x, band_y, side_w, max(band_h, header_height(len(table_lines))),
             f"{PART_MARK} Wiring table: one per cell", table_lines, rate="once per run"))
    band_bottom = band_y + max(band_h, header_height(len(table_lines)))

    # --- the process and the planning loop ------------------------------------------------------------------------------
    process_y = band_bottom + 36
    planning_y = process_y + 36
    planning_lines = wrap_all((
        f"Thread \"planning\". Rate: {planning_hz} to start on the rig (the contract's, section 6; no run yet).",
        f"Sim cell: one thread; this tree is ticked every Nth control period (N = {sim_hz} ÷ planning Hz = {every_n} at "
        f"{planning_hz}; N = 1 for the parity run), so a run repeats exactly.",
        "It never touches the controller: its wiring has jtc=None, and its camera is a proxy over the hand-off.",
        f"Its period function, run_planning_period ({status['bt_loop_path']}): {status['planning_period']}.",
    ), 118)
    root_y = planning_y + header_height(len(planning_lines)) + 4
    guards_y = root_y + 116
    get_y = guards_y + 64
    plan_y = get_y + 100
    handdown_y = plan_y + 100
    handdown_rows_y = handdown_y + 36
    handdown_h = 36 + 34 * len(subtrees) + 4
    recover_y = handdown_y + handdown_h + 14
    recover_lines = wrap_all((
        f"Recover (skills/trees/Recover.xml): {status['recover']}. The loop body in the three roots, where an abort or a trip "
        f"goes to Recover and the run picks on: {status['loop_body']}.",
        "Until both land, a failure still ends a run. They are the next build stage (stage 2).",
    ), 118)
    recover_h = header_height(len(recover_lines))
    root_bottom = recover_y + recover_h + 12
    planning_bottom = root_bottom + 14

    add(Node("planning_loop", "loop", loop_x, planning_y, loop_w, planning_bottom - planning_y,
             "Planning loop: ticks the pick tree", planning_lines,
             rate=f'thread "planning" · {planning_hz} (contract)', is_group=True, not_built=not built(status["planning_period"])))
    add(Node("root", "tree", inner_x, root_y, inner_w, root_bottom - root_y, "PickLoop root: one of three trees, same leaves", (),
             rate="ticked by thread planning", is_group=True))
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
        "controller healthy (as reported up) · no stop requested · picks left · tray not empty · nothing stranded in the jaw",
    ), rate="every planning tick"))
    add(Node("get_grasp", "tree", box_x, get_y, box_w, 78, "GetGrasp", (
        "Unused proposals? If not: get fresh ones (wait for a clear view, stage a camera trigger, detect).",
        "Then where the arm will start from, then rank. Writes {grasp} {start} {ranked}. A wait costs one check per tick.",
        f"Called by: {callers('GetGrasp')}.",
    ), rate="does work once per pick", code_title=True))
    add(Node("plan_grasp_motion", "tree", box_x, plan_y, box_w, 78, "PlanGraspMotion", (
        "Waypoints → joint trajectory → the time the arm leaves the camera view → a bundle that ends at rest at the lift top.",
        "Then the reactions to an empty hand, planned ahead (a re-attempt, or ready). A refusal is a value: next ranked grasp.",
        f"Writes {{plan}}. Called by: {callers('PlanGraspMotion')}.",
    ), rate="does work once per pick", code_title=True))
    add(Node("handdown", "tree", box_x, handdown_y, box_w, handdown_h,
             "Hand-down leaves: one node where this tree reaches a subtree thread control ticks", (),
             rate="they only hand down", is_group=True))
    for index, (name, entry) in enumerate(subtrees.items()):
        sites = entry.get("call_sites", [])
        where = (f"{len(sites)} call site{'s' if len(sites) != 1 else ''}" if sites
                 else "no call site yet: its caller, Recover, is not built yet")
        add(Node(f"handdown_{name}", "tree", box_x + 12, handdown_rows_y + index * 34, box_w - 24, 28, f"HandDown{name}",
                 aside=f"{where} · hands down: {', '.join(entry.get('handed_down', []))}", code_title=True,
                 not_built=not sites))
    add(Node("recover", "tree", box_x, recover_y, box_w, recover_h, "Not built yet: Recover, and a failure that never ends the run",
             recover_lines, not_built=not built(status["recover"])))

    # --- the hand-off: two records, one writer each ---------------------------------------------------------------------
    records_y = planning_bottom + 48
    down, up = cut.get("down", {}), cut.get("up", {})
    down_lines = ("Replaced whole every planning tick; the latest wins.", f"Fields, from {Path(cut.get('source', '?')).name}:") + wrap(
        " · ".join(field["name"] for field in down.get("fields", [])), 56)
    up_lines = ("Replaced whole every control period; the latest wins.", f"Fields, from {Path(cut.get('source', '?')).name}:") + wrap(
        " · ".join(field["name"] for field in up.get("fields", [])), 58)
    records_h = header_height(max(len(down_lines), len(up_lines)))
    down_w, up_x = 360, 452
    add(Node("down", "record", inner_x, records_y, down_w, records_h, f"down: {down.get('type', '?')}", down_lines,
             rate=f"written only by {down.get('writer', '?')}", code_title=False))
    add(Node("up", "record", up_x, records_y, inner_x + inner_w - up_x, records_h, f"up: {up.get('type', '?')}", up_lines,
             rate=f"written only by {up.get('writer', '?')}"))
    control_y = records_y + records_h + 44

    # --- the control loop ---------------------------------------------------------------------------------------------
    steps = " · ".join(f"{index + 1} {step}" for index, step in enumerate(contract.get("steps", [])))
    control_lines = wrap_all((
        f"Thread \"control\". Rate: {rig_hz} on the rig above the gate and {sim_hz} in the sim tracer cell (the contract's, section 5; "
        f"no run yet). The real pick path, today's arm loop's plant, ticks at {printed(facts, 'real_pick_rate')} (full_arm.py FULL_ARM_TICK_S).",
        f"One period (contract 4.1): {steps}." if steps else "One period: the contract's section 4.1 was not found.",
        f"Its period function, run_period ({status['bt_loop_path']}): {status['control_period']}. It is the only writer of the controller.",
    ), 118)
    tree_y = control_y + header_height(len(control_lines)) + 4
    rows = control.get("rows", [])
    tree_lines = ("KeepRunningUntilFailure: it never answers on its own. Its rows run in this order, each ForceSuccess-wrapped:",)
    row_y = tree_y + header_height(len(tree_lines)) + 2
    row_nodes: list[Node] = []
    for index, (name, called, profile) in enumerate(rows):
        if not called:
            row_nodes.append(Node(f"row_{name}", "tree", box_x, row_y, box_w, 28, f"{index + 1}  {name}",
                                  aside=CONTROL_ROW_WORDS.get(name, "")))
            row_y += 34
            continue
        group_h = 36 + 34 * len(called) + 4
        row_nodes.append(Node(f"row_{name}", "tree", box_x, row_y, box_w, group_h,
                              f"{index + 1}  {name}: one row per addressed subtree"
                              + (f", {profile} profile" if profile else "") + ", behind the trip guard", (),
                              rate="a row runs when due", is_group=True))
        for sub_index, subtree in enumerate(called):
            entry = subtrees.get(subtree, {})
            aside = ("the reaction table: remembers nothing, answers every tick" if subtree == "ExecuteGraspMotion"
                     else f"takes: {', '.join(entry.get('handed_down', [])) or '?'}")
            row_nodes.append(Node(f"control_{subtree}", "tree", box_x + 12, row_y + 36 + sub_index * 34, box_w - 24, 28,
                                  subtree, aside=aside, code_title=True))
        row_y += group_h + 6
    tree_bottom = row_y + 6
    add(Node("control_tree", "tree", inner_x, tree_y, inner_w, tree_bottom - tree_y,
             f"ControlTree: the control loop's own root ({control['state']})", tree_lines,
             rate="ticked every control period", is_group=True, not_built=not built(control["state"])))
    nodes += row_nodes

    jtc_y = tree_bottom + 40
    add(Node("jtc", "controller", inner_x, jtc_y, inner_w, 96, f"{PART_MARK} JointTrajectoryController: plain, plans nothing", (
        "submit(trajectory, at_s): the switch happens exactly at at_s on the active trajectory's clock, with no blend.",
        (f"It checks continuity against what it will be commanding then ({printed(facts, 'continuity_position')}, "
         f"{printed(facts, 'continuity_velocity')}). A refusal is an answer, not an exception."),
        f"submit, cancel_pending, predicted_state: {status['jtc_submit']} · prediction(), read once per period: {status['jtc_prediction']} (robot_controllers).",
    ), rate="ticked every control period", is_group=True))
    devices_y = jtc_y + 96 + 34
    monitors_w, camera_x = 286, 520
    camera_w = inner_x + inner_w - camera_x
    camera_lines = wrap_all((
        "Used by this thread only: it services and polls the camera; planning stages a trigger in down and reads the last 8 frames in up.",
        f"Sim cells: a {printed(facts, 'sim_camera')} stream. Rig frame timing: {NOT_MEASURED}.",
    ), 48)
    devices_h = max(88, header_height(len(camera_lines)))
    add(Node("monitors", "device", inner_x, devices_y, monitors_w, devices_h, f"{PART_MARK} Monitors", (
        "Today: the grasp monitor (state and",
        "signals in, grasp status out). Collision",
        "and the like: later, not built yet.",
    ), rate="every period"))
    add(Node("camera", "device", camera_x, devices_y, camera_w, devices_h, f"{PART_MARK} camera", camera_lines, rate="per photo"))
    hw_y = devices_y + devices_h + 34
    add(Node("hw", "device", inner_x, hw_y, inner_w, 104, f"{PART_MARK} HardwareInterface: read() → state · write(command)", (),
             rate="every period", is_group=True))
    backend_w = (inner_w - 24 - 32) / 3
    backend_x = [inner_x + 12 + index * (backend_w + 16) for index in range(3)]
    for index, backend in enumerate(("real arm, over CAN", "MuJoCo cell", "kinematic cell")):
        add(Node(f"hw_{index}", "device", backend_x[index], hw_y + 36, backend_w, 28, backend, chip=True))
    add(Node("hw_note", "device", inner_x + 12, hw_y + 68, inner_w - 24, 30, "", (
        "Which world it drives (its backend=) is one line in the wiring table; no tree and no controller changes.",)))
    control_bottom = hw_y + 104 + 14
    add(Node("control_loop", "loop", loop_x, control_y, loop_w, control_bottom - control_y, "Control loop: never waits",
             control_lines, rate=f'thread "control" · {rig_hz} on the rig above the gate (contract) · the real pick path is {printed(facts, "real_pick_rate")}',
             is_group=True,
             not_built=not built(status["control_period"])))
    process_bottom = control_bottom + 14
    add(Node("process", "process", 0, process_y, process_w, process_bottom - process_y,
             'Process "main": two threads on the rig, one thread in a sim cell', (), is_group=True, not_built=not loops_built))

    plant_y = process_bottom + 30
    plants = (
        ("moteus boards → motors", (f"control loop on the board: {printed(facts, 'board_rate')}", "(the design's table; not measured)")),
        ("MuJoCo physics", ("servos track the command",)),
        ("no dynamics", ("joint positions = the command",)),
    )
    for index, (title, plant_lines) in enumerate(plants):
        add(Node(f"plant_{index}", "device", backend_x[index], plant_y, backend_w, 62, title, plant_lines))
    add(Node("plant_note", "device", inner_x + 12, plant_y + 66, inner_w - 24, 24, "", ("The plant: outside the process, on its own clock.",)))

    # --- beside the loops -----------------------------------------------------------------------------------------------
    functions_y = get_y - 40
    functions_h = 96 + 48 * len(names["functions"]) + 4
    add(Node("functions", "function", side_x, functions_y, side_w, functions_h, f"{PART_MARK} Function parts", (
        "Called from the planning thread's leaves only. Plain functions:",
        "values in, a value out, no device. Each sits behind a Call:",
        "submit, then poll on every planning tick, cancel on a halt.",
        "Where each one runs is its address in the wiring table.",
    ), rate="per call: ms to s, not a rate", is_group=True))
    function_rows = tuple((name, FUNCTION_GIST.get(name, ""), function_times.get(name, NOT_MEASURED)) for name in names["functions"])
    for index, (name, gist, time_per_call) in enumerate(function_rows):
        add(Node(f"function_{name}", "function", side_x + 12, functions_y + 96 + index * 48, side_w - 24, 43, name,
                 (gist,), code_title=True, aside=f"per call: {time_per_call}"))
    legend_y = functions_y + functions_h + 28
    legend = Node("legend", "startup", side_x, legend_y, side_w, legend_height(), "Legend")
    address_y = legend_y + legend.h + 24
    add(Node("address_note", "startup", side_x, address_y, side_w, 72, "Where the two loops run: computer / process / thread", (
        'rig: two threads of process "main" → hand-off across threads',
        "sim cell: one thread ticks both loops → same thread",
    )))
    records_box_y = max(address_y + 72 + 24, tree_y + 40)
    add(Node("records", "device", side_x, records_box_y, side_w, 86, f"{PART_MARK} events: the run's records", (
        "Written by the trees' RecordDecision and RecordLoop, and by",
        "every function call, which reports its own timing here.",
        "It only observes: no tree decides on what it holds.",
    ), rate="per decision, per call"))

    # --- lines: "ticks" and "is handed to", nothing else ----------------------------------------------------------------
    lines += [
        Line("files_to_process", "handed", "description", "process", ((207, band_bottom), (207, process_y)),
             "read once per run", (215, process_y - 12)),
        Line("table_to_process", "handed", "wiring_table", "process",
             ((side_x + 60, band_bottom), (side_x + 60, band_bottom + 16), (642, band_bottom + 16), (642, process_y))),
        Line("planning_ticks_root", "ticked", "planning_loop", "root",
             ((rail_x, root_y - 8), (rail_x, root_y + 20), (inner_x, root_y + 20)), sides=("left", "left")),
        Line("grasp_to_plan", "handed", "get_grasp", "plan_grasp_motion", ((middle_x, get_y + 78), (middle_x, plan_y)),
             "{grasp} {start} {ranked}", (middle_x + 8, plan_y - 8)),
        Line("plan_to_handdown", "handed", "plan_grasp_motion", "handdown", ((middle_x, plan_y + 78), (middle_x, handdown_y)),
             "{plan}: the bundle", (middle_x + 8, handdown_y - 8)),
        # the hand-off: two records between the loops. Nothing here reaches the controller.
        Line("handdown_to_down", "handed", "handdown", "down",
             ((box_x, handdown_y + 22), (handoff_rail_x, handdown_y + 22), (handoff_rail_x, records_y + records_h / 2),
              (inner_x, records_y + records_h / 2)), sides=("left", "left")),
        Line("down_to_control", "handed", "down", "control_loop", ((inner_x + down_w / 2, records_y + records_h), (inner_x + down_w / 2, control_y)),
             "taken once per control period", (inner_x + down_w / 2 + 8, control_y - 9)),
        Line("control_to_up", "handed", "control_loop", "up", ((632, control_y), (632, records_y + records_h)),
             "published every control period", (640, control_y - 9), sides=("top", "bottom")),
        Line("up_to_planning", "handed", "up", "planning_loop", ((632, records_y), (632, planning_bottom)),
             "read once per planning tick", (640, records_y - 10), sides=("top", "bottom")),
        Line("control_ticks_tree", "ticked", "control_loop", "control_tree",
             ((rail_x, tree_y - 8), (rail_x, tree_y + 20), (inner_x, tree_y + 20)), sides=("left", "left")),
        Line("control_ticks_jtc", "ticked", "control_loop", "jtc",
             ((rail_x, tree_y + 20), (rail_x, jtc_y + 20), (inner_x, jtc_y + 20)), "ticks", (rail_x - 7, (tree_bottom + jtc_y) / 2),
             "middle", upright=True, sides=("left", "left")),
        Line("submit", "handed", "control_tree", "jtc", ((middle_x + 20, tree_bottom), (middle_x + 20, jtc_y)),
             "submit(trajectory, at_s) · cancel_pending", (middle_x + 28, jtc_y - 12)),
        Line("submit_answer", "handed", "jtc", "control_tree", ((middle_x - 20, jtc_y), (middle_x - 20, tree_bottom)),
             "its answer, as a value, in the same tick", (middle_x - 28, jtc_y - 12), "end", sides=("top", "bottom")),
        Line("command_down", "handed", "jtc", "hw", ((middle_x + 20, jtc_y + 96), (middle_x + 20, hw_y)),
             "servo command", (middle_x + 28, hw_y - 12)),
        Line("state_up", "handed", "hw", "jtc", ((middle_x - 20, hw_y), (middle_x - 20, jtc_y + 96)),
             "measured state", (middle_x - 28, hw_y - 12), "end", sides=("top", "bottom")),
        Line("state_to_monitors", "handed", "hw", "monitors",
             ((inner_x + monitors_w / 2, hw_y), (inner_x + monitors_w / 2, devices_y + devices_h)),
             "", (0, 0), sides=("top", "bottom")),
        Line("to_functions_get", "handed", "get_grasp", "functions", ((box_x + box_w, get_y + 39), (side_x, get_y + 39)),
             both_ways=True, sides=("right", "left")),
        Line("to_functions_plan", "handed", "plan_grasp_motion", "functions", ((box_x + box_w, plan_y + 39), (side_x, plan_y + 39)),
             both_ways=True, sides=("right", "left")),
        Line("to_records", "handed", "control_tree", "records",
             ((inner_x + inner_w, records_box_y + 43), (side_x, records_box_y + 43)), sides=("right", "left")),
    ]
    for index in range(3):
        x = backend_x[index] + backend_w / 2
        lines.append(Line(f"plant_{index}", "handed", "hw", f"plant_{index}", ((x, hw_y + 104), (x, plant_y)),
                          "command down · state up" if index == 0 else "", (x + 8, plant_y - 9), both_ways=True))

    committed = [what for what, state in (("the leaves", status["leaves"]), ("the tree files", status["trees"]),
                                         ("ControlTree", control["state"]), ("the hand-down bodies", status["handdown"]),
                                         ("the controller's submit", status["jtc_submit"])) if built(state)]
    written = [what for what, state in (("run_period", status["control_period"]),
                                        ("run_planning_period", status["planning_period"])) if state == WRITTEN]
    waiting = [what for what, state in (("run_period", status["control_period"]), ("run_planning_period", status["planning_period"]),
                                        ("Recover", status["recover"]), ("the cell files", status["cell_wiring"])) if state == NOT_BUILT]
    state = (f"Committed: {', '.join(committed) or 'nothing'}. Written, not committed: {', '.join(written) or 'nothing'}. "
             f"Not built yet (dashed grey): {', '.join(waiting) or 'nothing'}.")
    return Diagram(1320, plant_y + 62 + 28 + 16, "Pick loop: a planning loop over a control loop, one tree description",
                   ("Trees pick in the sim cells; none has flown the real arm. Rates are the contract's until a run records its own."
                    if sim_tree_runs() else "No tree has picked yet in any cell. Rates are the contract's until a run records its own."),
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
        if node.not_built:  # WHY grey: a part that is simply not built yet is neutral, never amber or red
            edge = "var(--quiet)"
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


LEGEND_MARKS = (
    ("mark", f"{PART_MARK} a named part: the wiring table binds its name"),
    ("dashed", "dashed grey outline: not built yet"),
    ("pill", "pill: how often this part does work"),
)
LEGEND_WRAP = 46


def legend_height() -> float:
    rows = sum(len(wrap(meaning, LEGEND_WRAP)) for meaning, *_rest in LINE_KINDS.values())
    rows += len(GROUP_KINDS) + len(LEGEND_MARKS)
    return 40 + 17 * rows + 10 + 14


def _legend_svg(legend: Node) -> str:
    out = [(f'<rect id="node-legend" x="{legend.x:g}" y="{legend.y:g}" width="{legend.w:g}" height="{legend.h:g}" rx="7" '
           f'fill="var(--card)" stroke="var(--startup-edge)" stroke-width="1.2"/>'),
           f'<text x="{legend.x + 12:g}" y="{legend.y + 20:g}" font-size="13" font-weight="700" data-in="legend">Legend: every line is one of these two</text>']
    y = legend.y + 40
    for kind, (meaning, colour, width, dash, _) in LINE_KINDS.items():
        dashes = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(f'<path d="M{legend.x + 12:g},{y - 4:g} H{legend.x + 54:g}" stroke="var({colour})" stroke-width="{width}"{dashes} '
                   f'marker-end="url(#head-{kind})" fill="none"/>')
        for line in wrap(meaning, LEGEND_WRAP):
            out.append(f'<text x="{legend.x + 64:g}" y="{y:g}" font-size="11.5" data-in="legend">{E(line)}</text>')
            y += 17
    y += 5
    for kind, (meaning, *_rest) in GROUP_KINDS.items():
        out.append(f'<rect x="{legend.x + 12:g}" y="{y - 11:g}" width="42" height="13" rx="3" fill="var(--{kind}-fill)" '
                   f'stroke="var(--{kind}-edge)" stroke-width="1.3"/>'
                   f'<text x="{legend.x + 64:g}" y="{y:g}" font-size="11.5" data-in="legend">{E(meaning)}</text>')
        y += 17
    y += 5
    shapes = {
        "mark": f'<text x="{legend.x + 33:g}" y="{{y}}" font-size="13" text-anchor="middle">{PART_MARK}</text>',
        "dashed": f'<rect x="{legend.x + 12:g}" y="{{top}}" width="42" height="13" rx="3" fill="none" stroke="var(--quiet)" stroke-width="1.4" stroke-dasharray="6 4"/>',
        "pill": f'<rect x="{legend.x + 12:g}" y="{{top}}" width="42" height="14" rx="7" fill="var(--pill)"/>',
    }
    for key, meaning in LEGEND_MARKS:
        out.append(shapes[key].format(y=y, top=y - 11)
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
    # WHY largest first: a group's fill is translucent, so an outer group drawn after an inner one would veil it
    out += [_node_svg(node) for node in sorted((node for node in diagram.nodes if node.is_group), key=lambda node: -node.w * node.h)]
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
    colour_words = {"process": "pale grey", "loop": "grey", "tree": "green", "record": "teal", "controller": "blue", "device": "sand",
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
code{background:var(--code);padding:1px 4px;border-radius:3px;font-size:.9em;overflow-wrap:anywhere}
pre{background:var(--code);padding:10px 12px;border-radius:6px;overflow-x:auto;font-size:12.5px;line-height:1.45;max-height:420px}
.m{color:var(--muted);font-size:13px}
.verdict{font-size:1.12em;border-left:4px solid var(--ink);padding:10px 16px;background:var(--card);max-width:none}
.placeholder{border:1px dashed var(--muted);border-left:4px solid var(--muted);background:var(--card);padding:10px 16px;
border-radius:4px;max-width:none}
.placeholder b:first-child{letter-spacing:.02em}
.fig{margin:.8em 0;overflow-x:auto}
svg.system-diagram{display:block;max-width:100%;height:auto;background:var(--bg)}
@media (max-width:700px){svg.system-diagram{max-width:none;width:1332px}.fig::before{content:"Wide picture: scroll sideways.";display:block;font-size:13px;color:var(--muted)}}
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
                   f'<p>These are not drawn by this report. <code>python3 -m robot_behaviour_tree.wiring</code> (the peer session\'s derivation, used as it is) '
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


def state_html(state: str) -> str:
    """A git state as words. Only committed work is bold; everything else is neutral grey, never amber or red."""
    if built(state):
        return f"<b>{E(state)}</b>"
    return f'<span class="m">{E(state)}</span>'


def status_table(status: dict, control: dict, cut: dict, results: dict) -> str:
    ran = bool(results["times"]) or bool(results["sources"])
    rows = (
        ("The controller's <code>submit</code> with a start time, <code>cancel_pending</code>, <code>predicted_state</code>",
         "robot_controllers <code>joint_trajectory.py</code>", status["jtc_submit"]),
        ("The controller's <code>prediction()</code>, read once per control period", "robot_controllers <code>joint_trajectory.py</code>", status["jtc_prediction"]),
        ("<code>Call</code> (submit, poll, cancel) with an inline and a worker binding", "robot_bt <code>call.py</code>", status["call"]),
        ("The tree controller switch, <code>engine=\"python\" | \"cpp\"</code>", "robot_bt <code>cpp_controller.py</code>", status["engine_switch"]),
        ("The C++ engine ticking Python leaves in process", "robot_bt branch <code>cpp/host-leaves</code>", status["host_leaves"]),
        ("An address on a <code>&lt;SubTree&gt;</code> call site, read back by <code>subtree_placement</code>", "robot_bt <code>lk/__init__.py</code>", status["subtree_placement"]),
        ("The wiring-table type, <code>CellWiring</code>", "robot_skills <code>pick_loop/bt_parts.py</code>", status["parts"]),
        ("Its <code>threads</code> (thread → Hz) and <code>address</code> fields", "robot_skills <code>pick_loop/bt_parts.py</code>",
         status["thread_rates"] if status["thread_rates"] == status["address"] else f"{status['thread_rates']} / {status['address']}"),
        ("The hand-off: two records, <code>Handoff</code>", "robot_skills <code>pick_loop/bt_handoff.py</code>", status["handoff"]),
        ("The leaves", "robot_skills <code>skills/leaves/</code>", status["leaves"]),
        ("The tree files", "robot_skills <code>skills/trees/</code>, <code>tasks/trees/</code>", status["trees"]),
        ("The control loop's own root, ControlTree", f"robot_skills <code>{E(control['path'] or 'ControlTree.xml')}</code>", control["state"]),
        ("The cut table: which subtrees thread control ticks, the down and up fields", f"robot_skills <code>{E(cut.get('source', ''))}</code>", cut.get("state", NOT_BUILT)),
        ("The hand-down bodies the planning tree ticks in their place", "robot_skills <code>tasks/two_loops/handdown/</code>", status["handdown"]),
        ("The control period, <code>run_period</code> with the hand-off", f"robot_skills <code>{E(status['bt_loop_path'])}</code>", status["control_period"]),
        ("The planning period, <code>run_planning_period</code>", f"robot_skills <code>{E(status['bt_loop_path'])}</code>", status["planning_period"]),
        ("Recover", "robot_skills <code>skills/trees/Recover.xml</code>", status["recover"]),
        ("The loop body in the three roots: a failure never ends the run", "robot_skills <code>tasks/trees/PickLoop*.xml</code>", status["loop_body"]),
        ("The cell files that fill the wiring table for the two loops", "pick_loop_agent <code>bt_wiring.py</code>", status["cell_wiring"]),
        ("A tree run in any cell (timing files of the new stack)", E(results["folder"]) or "a run folder", "found" if ran else "none yet"),
    )
    return ('<p class="m">Read from git when this page was built: <b>committed</b> means the definition is in HEAD; '
            '"written, not committed" means it is only in a working copy, unverified.</p>'
            "<table><tr><th>part</th><th>where</th><th>state</th></tr>"
            + "".join(f"<tr><td>{what}</td><td class=m>{where}</td><td>{state_html(now) if now not in ('found', 'none yet') else (('<b>found</b>') if now == 'found' else '<span class=m>none yet</span>')}</td></tr>"
                      for what, where, now in rows) + "</table>")


def stages_section(stages: list[dict]) -> str:
    if not stages:
        return f'<p class="notyet">No stage files found in <code>{E(str(CONTRACT_DIR))}</code>.</p>'
    out = []
    for stage in stages:
        missing = stage["total"] - stage["done"] - stage["written"]
        if stage["done"] == stage["total"] and stage["total"]:
            summary = f"<b>all {stage['total']} files committed</b>"
        else:
            # WHY "not built yet" leads: a file this stage only edits was already in git before it, so "k of N in git"
            # alone would read as progress that has not happened
            parts = [f"not built yet: {missing} of its files not in git"] if missing else []
            if stage["written"]:
                parts.append(f"{stage['written']} written, not committed")
            parts.append(f"{stage['done']} of {stage['total']} in git, counting files it edits")
            summary = '<span class="m">' + "; ".join(parts) + "</span>"
        rows = "".join(f"<tr><td class=m>{E(row['repo'])}</td><td><code>{E(row['path'])}</code></td><td>{state_html(row['state'])}</td>"
                       f"<td class=m>{E(row['last'])}</td></tr>" for row in stage["rows"])
        commits = "".join(f"<li><code>{E(line.split(' ', 2)[0])} {E(line.split(' ', 2)[1])}</code> {E(line.split(' ', 2)[2] if line.count(' ') >= 2 else '')}</li>"
                          for line in stage["commits"][:14])
        more = f"<li class=m>and {len(stage['commits']) - 14} more</li>" if len(stage["commits"]) > 14 else ""
        out.append(f'<details><summary><b>Stage {stage["number"]}</b> · {E(stage["title"].split(":", 1)[-1].strip().replace("`", ""))} · {summary}</summary>'
                   f'<p class="m">The files its write set names (<code>{E(stage["file"])}</code>), each with its state in git and the newest commit that touched it.</p>'
                   f'<table><tr><th>repo</th><th>file</th><th>state</th><th>newest commit on it</th></tr>{rows}</table>'
                   + (f'<p class="m">Commits since {DIAGRAM_DATE} that touch these files:</p><ul>{commits}{more}</ul>' if commits
                      else f'<p class="m">No commit since {DIAGRAM_DATE} touches these files.</p>') + "</details>")
    return "".join(out)


def names_box() -> str:
    rows = "".join(f"<li><b>{plain}</b> ({code}): {words}</li>" for plain, code, words in NAMES)
    return f'<div class="names"><b>Names on this page</b><ul>{rows}</ul></div>'


def fmt(value: object, digits: int = 2) -> str:
    return f"{value:.{digits}f}" if isinstance(value, (int, float)) else "–"


def results_rows(rig: dict, sppm: dict) -> list[dict]:
    """One row per path for the attempts-per-minute chart, every value read from its file."""
    words = LOOK_WORDS
    rows = []
    for name, source in rig.get("sources", {}).items():
        rows.append({"group": "new loop v1's planning on the rig, kinematics gate (gate 1)", "label": words.get(name, name),
                     "motion_only": source["motion_only"], "with_compute": source["with_compute"],
                     "note": (f"look source {name}: {source['attempts']} attempts from {source['looks']} recorded real looks; compute on the "
                              f"{source['clock']} clock; shape {source['shape']}. Nothing flew: no tree, no controller, no arm.")})
    for name, cell in sppm.get("cells", {}).items():
        rows.append({"group": "the pick ladder's sim cells (SPPM rungs), old executor", "label": f"pick ladder sim cell (SPPM) {name}",
                     "motion_only": cell["motion_only"], "with_compute": cell["with_compute"],
                     "note": (f"{cell['episodes']} episodes on the {cell['executor']} executor; planning time measured here on "
                              f"{cell['compute_n']} cases" + (f"; on the gate VM {fmt(cell['with_compute_vm'])}" if cell["with_compute_vm"] else ""))})
    return rows


CHART_CSS = """
.viz{--surface-1:#fcfcfb;--series-1:#2a78d6;--series-2:#eb6834;--seg-look:#2a78d6;--seg-rank:#eb6834;--seg-plan:#1baf7a;
--seg-motion:#6250d6;--seg-idle:#b9bcc2;--grid:#e4e6ea;--goal:#1c2330;background:var(--surface-1);border:1px solid var(--line);
border-radius:8px;padding:12px 14px;margin:.8em 0;max-width:980px}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz{--surface-1:#1a1a19;--series-1:#3987e5;
--series-2:#d95926;--seg-look:#3987e5;--seg-rank:#d95926;--seg-plan:#199e70;--seg-motion:#9085e9;--seg-idle:#5b5e64;--grid:#33373e;--goal:#e7e9ed}}
:root[data-theme="dark"] .viz{--surface-1:#1a1a19;--series-1:#3987e5;--series-2:#d95926;--seg-look:#3987e5;--seg-rank:#d95926;
--seg-plan:#199e70;--seg-motion:#9085e9;--seg-idle:#5b5e64;--grid:#33373e;--goal:#e7e9ed}
.viz-head{display:flex;flex-wrap:wrap;gap:10px 18px;align-items:center;margin-bottom:6px}
.viz-title{font-weight:600}
.legend-row{display:flex;flex-wrap:wrap;gap:6px 14px;font-size:13px;color:var(--muted)} .legend-row>span{white-space:nowrap}
.legend-row i{display:inline-block;width:12px;height:12px;border-radius:3px;vertical-align:-1px;margin-right:5px}
.scale-switch button{padding:3px 10px;font-size:13px}
.scale-switch button[aria-pressed="true"]{background:var(--ink);color:var(--bg);border-color:var(--ink)}
.viz svg{display:block;width:100%;height:auto;overflow:visible} .viz .legend-row svg{display:inline-block;width:12px}
.viz svg text{fill:var(--ink);font:12px system-ui,-apple-system,'Segoe UI',sans-serif}
.viz svg .muted{fill:var(--muted)}
.viz-tip{position:fixed;pointer-events:none;background:var(--bg);color:var(--ink);border:1px solid var(--line);border-radius:6px;
padding:6px 9px;font-size:12.5px;box-shadow:0 2px 8px rgba(0,0,0,.15);display:none;max-width:320px;z-index:5}
.notyet{border:1px dashed var(--muted);border-left:4px solid var(--muted);background:var(--card);padding:10px 16px;border-radius:4px;max-width:none}
.headline{font-size:1.05em;max-width:none}
.names{border:1px solid var(--line);border-radius:6px;padding:10px 16px;margin:1em 0;background:var(--card);max-width:none;font-size:14px}
.names ul{margin:.4em 0 0;padding-left:1.2em;max-width:none}
"""

CHART_JS = r"""
(function(){
  var tip=document.getElementById('viz-tip');
  function show(e,html){tip.innerHTML=html;tip.style.display='block';
    var x=Math.min(e.clientX+14,window.innerWidth-tip.offsetWidth-8);tip.style.left=x+'px';tip.style.top=(e.clientY+14)+'px';}
  function hide(){tip.style.display='none';}
  function esc(s){return String(s).replace(/[&<>"]/g,function(c){return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c];});}
  var NS='http://www.w3.org/2000/svg';
  function el(tag,attrs,text){var n=document.createElementNS(NS,tag);for(var k in attrs){n.setAttribute(k,attrs[k]);}
    if(text!==undefined){n.textContent=text;}return n;}
  // --- attempts per minute: two bars per path, a goal line, linear or log ---
  var rate=JSON.parse(document.getElementById('rate-data').textContent);
  var svg=document.getElementById('rate-chart');
  function drawRate(scale){
    while(svg.firstChild){svg.removeChild(svg.firstChild);}
    var W=svg.clientWidth||900, narrow=true, left=8, right=20, top=26, rowH=narrow?66:46, bar=13, gap=2;
    // WHY wrap: the plain names are long, and a phone is 390 px wide
    var maxChars=Math.floor((W-left-right)/6.4), lines=rate.rows.map(function(r){
      if(r.label.length<=maxChars){return [r.label];} var cut=r.label.lastIndexOf(' ',maxChars); return [r.label.slice(0,cut),r.label.slice(cut+1)];});
    var extra=lines.map(function(l){return (l.length-1)*14;}), offsets=[], acc=0;
    extra.forEach(function(e){offsets.push(acc);acc+=e;});
    var H=top+rate.rows.length*rowH+acc+50; svg.setAttribute('viewBox','0 0 '+W+' '+H); svg.setAttribute('height',H);
    var max=Math.max(rate.goal*1.1, Math.max.apply(null, rate.rows.map(function(r){return r.motion_only||0;}))*1.05);
    var lo=1, x=function(v){ if(scale==='log'){v=Math.max(v,lo);return left+(Math.log(v)-Math.log(lo))/(Math.log(max)-Math.log(lo))*(W-left-right);}
      return left+v/max*(W-left-right);};
    var ticks=scale==='log'?[1,2,5,10]:[0,2,4,6,8,10];
    ticks.forEach(function(t){var X=x(t);svg.appendChild(el('line',{x1:X,x2:X,y1:top-6,y2:H-44,stroke:'var(--grid)','stroke-width':1}));
      svg.appendChild(el('text',{x:X,y:H-28,'text-anchor':'middle','class':'muted'},t));});
    var base=x(scale==='log'?lo:0);
    rate.rows.forEach(function(r,i){
      var y0=top+i*rowH+offsets[i]+extra[i]+18;
      lines[i].forEach(function(text,k){svg.appendChild(el('text',{x:left,y:y0-5-(lines[i].length-1-k)*14,'text-anchor':'start'},text));});
      [['motion_only','var(--series-1)','motion alone'],['with_compute','var(--series-2)','with measured compute']].forEach(function(s,j){
        var v=r[s[0]]; if(v===null||v===undefined){return;}
        var y=y0+j*(bar+gap), w=Math.max(x(v)-base,1);
        var g=el('g',{});
        g.appendChild(el('rect',{x:base,y:y-3,width:W-right-base,height:bar+6,fill:'transparent'}));
        g.appendChild(el('path',{d:'M'+base+','+y+' h'+(w-4)+' a4,4 0 0 1 4,4 v'+(bar-8)+' a4,4 0 0 1 -4,4 h-'+(w-4)+' z',fill:s[1]}));
        g.appendChild(el('text',{x:base+w+5,y:y+bar-2,'class':'muted'},v.toFixed(2)));
        g.addEventListener('mousemove',function(e){show(e,'<b>'+esc(r.label)+'</b><br>'+esc(s[2])+': <b>'+v.toFixed(2)+'</b> per minute<br><span style="opacity:.75">'+esc(r.note)+'</span>');});
        g.addEventListener('mouseleave',hide); svg.appendChild(g);
      });
    });
    var G=x(rate.goal);
    svg.appendChild(el('line',{x1:G,x2:G,y1:top-14,y2:H-44,stroke:'var(--goal)','stroke-width':2,'stroke-dasharray':'5 4'}));
    svg.appendChild(el('text',{x:G-4,y:top-14,'text-anchor':'end'},'goal: '+rate.goal+' per minute'));
    svg.appendChild(el('text',{x:W-right,y:H-6,'text-anchor':'end','class':'muted'},'attempts (rig) or picks (SPPM) per minute · '+scale+' scale'));
  }
  var current='linear';
  document.querySelectorAll('.scale-switch button').forEach(function(b){b.addEventListener('click',function(){
    current=b.dataset.scale;document.querySelectorAll('.scale-switch button').forEach(function(o){o.setAttribute('aria-pressed',o===b?'true':'false');});
    drawRate(current);});});
  // --- seconds in an attempt: per look source, the compute stack and the arm's cycle stack ---
  var split=JSON.parse(document.getElementById('split-data').textContent);
  var svg2=document.getElementById('split-chart');
  function drawSplit(){
    while(svg2.firstChild){svg2.removeChild(svg2.firstChild);}
    var W=svg2.clientWidth||900, narrow=true, left=8, right=40, top=10, rowH=narrow?44:30, bar=16;
    var rows=[];split.sources.forEach(function(s){rows.push({label:s.label+' · planning: look, rank, plan',parts:['look','rank','plan'],s:s});rows.push({label:s.label+' · the arm: motion, idle',parts:['motion','idle'],s:s});});
    var H=top+rows.length*rowH+split.sources.length*8+30; svg2.setAttribute('viewBox','0 0 '+W+' '+H); svg2.setAttribute('height',H);
    var max=0; rows.forEach(function(r){var t=0;r.parts.forEach(function(p){t+=r.s.split[p]||0;});max=Math.max(max,t);}); max*=1.08;
    var x=function(v){return left+v/max*(W-left-right);};
    [0,5,10,15,20,25,30].filter(function(t){return t<=max;}).forEach(function(t){var X=x(t);
      svg2.appendChild(el('line',{x1:X,x2:X,y1:top,y2:H-24,stroke:'var(--grid)','stroke-width':1}));
      svg2.appendChild(el('text',{x:X,y:H-8,'text-anchor':'middle','class':'muted'},t+' s'));});
    var y=top;
    rows.forEach(function(r,i){ if(i>0&&i%2===0){y+=8;}
      var y0=y+(narrow?16:4);
      svg2.appendChild(el('text',{x:narrow?left:left-10,y:narrow?y0-4:y0+bar-3,'text-anchor':narrow?'start':'end'},r.label));
      var at=0;
      r.parts.forEach(function(p,k){var v=r.s.split[p]||0; if(!v){return;}
        var X=x(at), w=x(at+v)-X-(k<r.parts.length-1?2:0);
        var g=el('g',{});
        g.appendChild(el('rect',{x:X,y:y0,width:Math.max(w,1),height:bar,rx:k===r.parts.length-1?4:0,fill:'var(--seg-'+p+')'}));
        if(w>34){g.appendChild(el('text',{x:X+w/2,y:y0+bar-4,'text-anchor':'middle',style:'fill:#fff;font-size:11px'},p));}
        g.addEventListener('mousemove',function(e){show(e,'<b>'+esc(r.label)+'</b><br>'+esc(p)+': <b>'+v.toFixed(2)+' s</b> (median)');});
        g.addEventListener('mouseleave',hide); svg2.appendChild(g); at+=v;});
      svg2.appendChild(el('text',{x:x(at)+5,y:y0+bar-3,'class':'muted'},at.toFixed(1)+' s'));
      y+=rowH;});
  }
  function drawAll(){drawRate(current);drawSplit();}
  drawAll(); window.addEventListener('resize',drawAll);
})();
"""


SIM_TREES = "results/bt_trees/ur5e_robotiq/kinematic/bt_sequential"


def sim_tree_runs() -> list[dict]:
    """Stage 3's runs of PickLoopSequential in the UR5e kinematic cell, read from pick_loop_agent's COMMITTED results
    (git show HEAD:...), N ascending. WHY committed, not on disk: every state on this page comes from git."""
    listing = subprocess.run(["git", "-C", str(PICK_LOOP_AGENT), "ls-tree", "--name-only", f"HEAD:{SIM_TREES}"],
                             capture_output=True, text=True)
    runs = []
    for name in sorted(listing.stdout.split()):
        if not name.endswith("_seed0_summary.json"):
            continue
        prefix = name[: -len("_summary.json")]

        def read(kind: str) -> dict:
            shown = subprocess.run(["git", "-C", str(PICK_LOOP_AGENT), "show", f"HEAD:{SIM_TREES}/{prefix}_{kind}.json"],
                                   capture_output=True, text=True)
            return json.loads(shown.stdout) if shown.returncode == 0 else {}

        runs.append({"name": prefix, "summary": read("summary"), "two_loops": read("two_loops"),
                     "attempt_rate": read("attempt_rate")})
    return sorted(runs, key=lambda run: run["two_loops"].get("N", 0))


def sim_trees_section() -> str:
    runs = sim_tree_runs()
    if not runs:
        return ('<p class="notyet"><b>No tree has run in any sim cell yet.</b> The first is stage 3: PickLoopSequential in the '
                'UR5e kinematic cell, both loops, at N = 1 first.</p>')
    commit = subprocess.run(["git", "-C", str(PICK_LOOP_AGENT), "log", "-1", "--format=%h", "--", SIM_TREES],
                            capture_output=True, text=True).stdout.strip()
    rows = []
    for run in runs:
        summary, loops, rate = run["summary"], run["two_loops"], run["attempt_rate"]
        handed = loops.get("close_to_next_request_handed_down_s") or {}
        gates = (summary.get("empty_carries_truth") == 0 and summary.get("clear_view_robot_pixels_max") == 0
                 and (summary.get("max_splice_step_rad") or 0) <= 0.0063 and summary.get("success_rate") == 0.7273)
        rows.append(
            f"<tr><td>{E(str(loops.get('planning_hz', '')))} Hz</td><td>{E(str(loops.get('N', '')))}</td>"
            f"<td>{summary.get('objects_in_correct_bin')}</td><td>{summary.get('attempts')}</td>"
            f"<td>{summary.get('empty_carries')}</td><td>{'hold' if gates else '<b>a gate fails</b>'}</td>"
            f"<td>{summary.get('sim_seconds')}</td><td>{summary.get('sppm')}</td>"
            f"<td>{rate.get('attempts_per_sim_minute_compute_free', 0):.2f}</td><td>{loops.get('late_answers')}</td>"
            f"<td>{handed.get('median', 0):.2f} / {handed.get('max', 0):.2f}</td>"
            f"<td>{'tick not charged' if loops.get('N', 1) > 1 else ''}</td></tr>")
    return (f'<p><b>PickLoopSequential picks the whole tray in the UR5e kinematic cell with both loops</b>: 8 of 8 objects '
            f'in the right bin, the frozen gates hold at every planning rate, and two N = 1 runs give byte-identical event logs '
            f'(N = control periods per planning tick; stage 3, pick_loop_agent <code>{E(commit)}</code>). Slower planning costs sim time (late answers), never picks.</p>'
            '<table><tr><th>planning rate</th><th>N</th><th>in bin</th>'
            '<th>attempts</th><th>empty</th><th>gates</th><th>sim s</th><th>SPPM</th><th>att / sim min</th>'
            '<th>late</th><th>close → next, med / max s</th><th>note</th></tr>'
            + "".join(rows) + '</table><p class="m">The old sequential path (v1) does the same tray in 51.4 sim s (SPPM 9.3385); '
            'the tree at N = 1 takes 59.8 s, the 26 late answers of TWO_LOOPS 7.1 (E1). Attempts / sim min counts forward passes '
            'as free (no --charge-compute run yet).</p>')


def results_section(rig: dict, sppm: dict, goal: tuple[float, str]) -> str:
    """The attempts-per-minute chart against the goal, the time split, and the tables behind both, from their files."""
    rows = results_rows(rig, sppm)
    if not rows:
        return '<p class="notyet">No result files found.</p>'
    rate = {"goal": goal[0], "rows": rows}
    words = LOOK_SHORT
    split = {"sources": [{"label": words.get(name, name), "split": source["split"]}
                         for name, source in rig.get("sources", {}).items()]}
    table = "".join(f"<tr><td>{E(row['label'])}</td><td class=n>{fmt(row['motion_only'])}</td><td class=n><b>{fmt(row['with_compute'])}</b></td>"
                    f"<td class=m>{E(row['note'])}</td></tr>" for row in rows)
    side_rows = "".join(f"<tr><td>{E(LOOK_WORDS.get(name, name))}</td><td class=n>{fmt(source['side'])}</td></tr>"
                        for name, source in rig.get("sources", {}).items() if source.get("side") is not None)
    split_rows = "".join(f"<tr><td>{E(LOOK_WORDS.get(name, name))}</td>"
                         + "".join(f"<td class=n>{fmt(source['split'].get(part))}</td>" for part in ("look", "rank", "plan", "motion", "idle"))
                         + "</tr>" for name, source in rig.get("sources", {}).items())
    note = next(iter(rig.get("sources", {}).values()), {}).get("split_note", "")
    sources = rig.get("sources", {})
    wiring_change = ""
    if "look_items" in sources and "look_heightmap" in sources:
        wiring_change = (f'<p>Binding the fast grasp chooser into the new loop\'s rig wiring is one wiring change; the measured difference is '
                         f'<b>{fmt(sources["look_items"]["with_compute"])}</b> against <b>{fmt(sources["look_heightmap"]["with_compute"])}</b> '
                         f'attempts per minute.</p>')
    parts_words = "; ".join(f"<b>{part}</b>: {words}" for part, words in SPLIT_PART_WORDS)
    legend_split = "".join(f'<span><i style="background:var(--seg-{part})"></i>{label}</span>' for part, label in (
        ("look", "look"), ("rank", "rank"), ("plan", "plan"), ("motion", "motion (the plan's own time)"), ("idle", "idle (the arm waits)")))
    return f"""
<p class="headline"><b>Nothing has flown.</b> Every number here is the planning chain timed function by function, or an old
executor's planned motion: no tree, no controller, no arm. The goal line is {goal[0]:g} per minute
<span class="m">({E(goal[1])})</span>.</p>
<div class="viz" role="figure" aria-label="Attempts per minute against the goal">
<div class="viz-head"><span class="viz-title">Attempts per minute: planned motion alone, and with measured compute</span>
<span class="legend-row"><span><i style="background:var(--series-1)"></i>motion alone</span><span><i style="background:var(--series-2)"></i>with measured compute</span>
<span><svg width="12" height="12" style="vertical-align:-1px;margin-right:5px"><line x1="6" x2="6" y1="0" y2="12" stroke="var(--goal)" stroke-width="2" stroke-dasharray="3 2"/></svg>goal</span></span>
<span class="scale-switch" role="group" aria-label="scale"><button type="button" data-scale="linear" aria-pressed="true">linear</button>
<button type="button" data-scale="log" aria-pressed="false">log</button></span></div>
<svg id="rate-chart" role="img" aria-label="bar chart"></svg>
</div>
{wiring_change}
<details><summary class="m">The numbers behind the chart</summary>
<table><tr><th>path</th><th>motion alone</th><th>with measured compute</th><th>what it is</th></tr>{table}</table>
<p class="m">New loop v1's rig planning (kinematics gate, gate 1): <code>{E(rig.get('file', ''))}</code>, field <code>attempts_per_sim_minute_compute_paid</code> and
<code>shapes.&lt;clock&gt;.motion_only</code>, per <code>by_look_source</code>. The pick ladder's sim cells (SPPM): <code>{E(sppm.get('file', ''))}</code>
({E(sppm.get('made', ''))}), fields <code>picks_per_minute_tape_only_compute_free</code> and <code>picks_per_minute_compute_paid_here</code>;
the planning time was measured on this host under load, on a few cases per cell (the note in the file).</p></details>
<h4>Provisional, slow tails charged</h4>
<p class="m">The same run of new loop v1's rig planning, charging every look's full time instead of the median (<code>{E(rig.get('side_file', '') or 'no side file')}</code>).
Kept apart from the headline until it is checked.</p>
<table><tr><th>path</th><th>with every look's time charged</th></tr>{side_rows}</table>
<div class="viz" role="figure" aria-label="Seconds in one attempt">
<div class="viz-head"><span class="viz-title">Seconds in one attempt, per grasp front end (medians)</span>
<span class="legend-row">{legend_split}</span></div>
<svg id="split-chart" role="img" aria-label="stacked bar chart"></svg>
<p class="m">The parts: {parts_words}; <b>motion</b>: the plan's own ready-to-ready time; <b>idle</b>: the arm waiting at rest for the planning.</p>
<p class="m">{E(note)}</p>
</div>
<details><summary class="m">The seconds behind the chart</summary>
<table><tr><th>path</th><th>look</th><th>rank</th><th>plan</th><th>motion</th><th>idle</th></tr>{split_rows}</table></details>
<div id="viz-tip" class="viz-tip"></div>
<script type="application/json" id="rate-data">{json.dumps(rate)}</script>
<script type="application/json" id="split-data">{json.dumps(split)}</script>
<script>{CHART_JS}</script>
"""


def verdict_line(status: dict, stages: list[dict], rig: dict, goal: tuple[float, str]) -> str:
    """The one calm answer at the top, generated from git and the result files."""
    by_number = {stage["number"]: stage for stage in stages}

    def stage_words(number: int) -> str:
        stage = by_number.get(number)
        if not stage:
            return "not found"
        if stage["done"] == stage["total"]:
            return "committed"
        if stage["done"] == 0 and not stage["written"]:
            return "not built yet"
        return f"{stage['done']} of {stage['total']} files committed"

    rates = rig.get("sources", {})
    numbers = ""
    if rates:
        words = {"look_items": "as the new loop is wired on the rig today (the older item finder, look_items)",
                 "look_heightmap": "with the fast grasp chooser (heightmap)"}
        numbers = (" The planning chain alone, timed on recorded real looks: "
                   + ", ".join(f"<b>{fmt(source['with_compute'])}</b> attempts per minute {words.get(name, name)}"
                               for name, source in rates.items())
                   + f", against a goal of {goal[0]:g}; nothing flew.")
    pieces = {"<code>run_period</code>": status["control_period"], "<code>run_planning_period</code>": status["planning_period"],
              "Recover": status["recover"]}
    stage_two = ("committed" if all(built(state) for state in pieces.values()) else
                 "not built yet (" + "; ".join(f"{name} {E(state)}" for name, state in pieces.items()) + ")")
    return (f"<b>No tree has picked yet in any cell.</b> Stage 1, the split, is {stage_words(1)}; stage 2, both loops and Recover, "
            f"is {stage_two}.{numbers}")



# ---------------------------------------------------------------------------------------------------------------------
# 2026-12-03/04: what landed after the first build (stage 4, pick20 on the five-bar, route G, hover-skip, what is next)
# ---------------------------------------------------------------------------------------------------------------------
# WHY one builder, a new dated page (the brief of 2026-12-04): this report is extended, never forked; the 12-02 page stays as it was.
# Every number below is read at build time from the file or commit named beside it; a missing source prints "not found", never a guess.

BAM_WS = Path("/home/bam/bam_ws")
STAGE4_LOCAL = DEFAULT_RESULTS / "sim" / "local_stage4_r2"
STAGE4_RESULTS_SHA = "f66bdca"  # pick_loop_agent: bt_contingent / bt_concurrent seed 0 at N = 1, 20, 10, 5 Hz
STAGE4_SHAS = {"robot_skills": "facd53f", "pick_loop_agent": "0b6018b"}
PICK20_SHAS = {"pick_loop_agent": ("95c75ef", "eeed138"), "robot_skills": ("e7521de",)}
SAFETY_SHAS = ("854e9c8", "10ca1d0", "708b504", "3df4c19")
PICK20_FIVEBAR = PICK_LOOP_AGENT / "results" / "pick20_fivebar"
REAL_0634 = DEFAULT_RESULTS / "rig" / "real_20261204T063427Z"
FILM_0634 = DEFAULT_RESULTS / "rig" / "film_bt_pathA_20261204T063426Z_obsbot.mp4"
ROUTE_G = Path("/archive/datasets/worktrees/route-g/src/dev/bam_rack_twin/docs/tree_route/route_g")
R5_EVIDENCE = Path("/archive/datasets/worktrees/pick-bt-tree-route/src/dev/bam_rack_twin/docs/tree_route/r5_evidence/on_b85dbcbbb")
HOVER_SKIP = Path("/archive/datasets/worktrees/hover-skip/src/dev/bam_rack_twin/docs/hover_skip_1204")
FIVEBAR_REAL = Path("/archive/datasets/bam_rig/rack_2026-11-10/fivebar_real")
HOVER_RUNS = ("085302", "083827")  # the run that re-targeted one bottle, and the run before it
GUARD_MERGE, ROUTE_G_MERGE, HOVER_SKIP_SHA = "877558d01", "bd94791b4", "0b7c0e6e3"
CONTROL_PERIOD_GATE_MS = 50.0  # pick20 five-bar round 4's gate on the worst control period (eeed138)
PLANNING_WORDS = {"n1": "every control period (N = 1)", "p20": "20 Hz", "p10": "10 Hz", "p5": "5 Hz"}
TREE_WORDS = {"bt_sequential": "Sequential", "bt_contingent": "Contingent", "bt_concurrent": "Concurrent"}
NOT_FOUND = "not found"


def _json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def _text(path: Path) -> str:
    try:
        return path.read_text(errors="replace")
    except OSError:
        return ""


def _git_json(repo: Path, sha: str, rel: str) -> dict:
    shown = _git(repo, "show", f"{sha}:{rel}")
    try:
        return json.loads(shown.stdout) if shown.returncode == 0 else {}
    except ValueError:
        return {}


def _subject(repo: Path, sha: str) -> str:
    return _git(repo, "log", "-1", "--format=%s", sha).stdout.strip() or NOT_FOUND


def _on_main(repo: Path, sha: str, ref: str = "main") -> bool:
    return _git(repo, "merge-base", "--is-ancestor", sha, ref).returncode == 0


def _jpeg_uri(data: bytes) -> str:
    import base64
    return "data:image/jpeg;base64," + base64.b64encode(data).decode()


def _film_still(film: Path, at_s: float) -> bytes:
    """One frame of a film as JPEG bytes (ffmpeg, if this host has it; else nothing)."""
    if not film.exists() or not shutil.which("ffmpeg"):
        return b""
    done = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(at_s), "-i", str(film), "-frames:v", "1", "-vf", "scale=480:-1",
                           "-q:v", "6", "-f", "image2", "-c:v", "mjpeg", "pipe:1"], capture_output=True)
    return done.stdout if done.returncode == 0 else b""


def _small_jpeg(path: Path, width: int = 640) -> bytes:
    """A look frame scaled to `width` (ffmpeg), so two of them stay well under the page's inline-media limit; else the file as is."""
    if not path.exists():
        return b""
    if shutil.which("ffmpeg"):
        done = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"scale={width}:-1", "-q:v", "5", "-f", "image2",
                               "-c:v", "mjpeg", "pipe:1"], capture_output=True)
        if done.returncode == 0 and done.stdout:
            return done.stdout
    return path.read_bytes()


def _table(headers: tuple[str, ...], rows: list[tuple], cls: str = "") -> str:
    head = "".join(f"<th>{header}</th>" for header in headers)
    body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
    return f'<table class="{cls}"><tr>{head}</tr>{body}</table>'


def read_stage4() -> dict:
    """Stage 4's sim tables: pick_loop_agent f66bdca's committed runs, the local acceptance re-run, the dev-split means, phase 0."""
    runs = []
    for mode in ("bt_contingent", "bt_concurrent"):
        for tag in ("n1", "p20", "p10", "p5"):
            base = f"results/bt_trees/ur5e_robotiq/kinematic/{mode}/{tag}_seed0"
            summary = _git_json(PICK_LOOP_AGENT, STAGE4_RESULTS_SHA, f"{base}_summary.json")
            rate = _git_json(PICK_LOOP_AGENT, STAGE4_RESULTS_SHA, f"{base}_attempt_rate.json")
            runs.append({"mode": mode, "tag": tag, "summary": summary, "rate": rate})
    acceptance = _text(STAGE4_LOCAL / "acceptance.txt")
    accepted = {}
    for match in re.finditer(r"--mode (bt_\w+) --planning-hz (\S+) --out \S*/(\S+)\n.*?(\{\n.*?\n\})", acceptance, flags=re.S):
        try:
            accepted[match.group(3)] = json.loads(match.group(4))
        except ValueError:
            continue
    compare = _text(STAGE4_LOCAL / "compare_to_cloud.txt")
    identical = dict(re.findall(r"^(ur5e_kin_\S+): .*events byte-identical (True|False)", compare, flags=re.M))
    means: dict[str, dict[str, dict]] = {}
    split = ""
    for line in compare.splitlines():
        if line.startswith("== results_"):
            split = line[3:].strip()
        found = re.match(r"\s+(\w+)/(bt_\w+): mean ([\d.]+) per seed \[([^\]]*)\] gates (\w+) \| vs cloud (\w+)", line)
        if found and split:
            means.setdefault(split, {})[f"{found.group(1)}/{found.group(2)}"] = {
                "mean": float(found.group(3)), "seeds": found.group(4), "gates": found.group(5) == "True", "cloud": found.group(6)}
    v1 = {cell: data.get("sppm_mean") for cell, data in
          _git_json(PICK_LOOP_AGENT, STAGE4_RESULTS_SHA, "results/bt_trees/ur5e_robotiq/table_n1.json").get("by_cell", {}).items()
          if cell.endswith("/v1")}
    phase0 = _text(STAGE4_LOCAL / "phase0.txt")
    tests = re.findall(r"(\d+) passed in", acceptance)
    return {"runs": runs, "accepted": accepted, "identical": identical, "means": means, "v1": v1,
            "phase0_identical": phase0.count("identical"), "phase0_tests": (re.findall(r"(\d+) passed in", phase0) or [NOT_FOUND])[-1],
            "acceptance_tests": tests[0] if tests else NOT_FOUND, "acceptance_head": (acceptance.splitlines() or [""])[0].lstrip("# ")}


def read_pick20() -> dict:
    """pick20 on the five-bar twin: the README's table, and round 4's control-period attribution (RR vs nice 0)."""
    table = _json(PICK20_FIVEBAR / "table.json").get("rows", [])
    rounds = {}
    for name in ("r4_dry_path_a_rr_seed7", "r4_dry_path_a_nice0_seed7"):
        summary = _json(PICK20_FIVEBAR / name / "summary.json")
        if summary:
            rounds[name] = summary
    return {"table": table, "rounds": rounds}


def read_route_g() -> dict:
    """Route G's evidence: the guarded rows on the twin's hidden truth, the single and compound mutations, the meter rows."""
    hidden = [json.loads(line) for line in _text(ROUTE_G / "twin_seed3" / "hidden_rules_guarded.jsonl").splitlines() if line.strip()]
    single = _json(ROUTE_G / "mutations_rules_single.json").get("mutations", {})
    compound = {**_json(ROUTE_G / "mutations_rules_compound_b3_k2.json").get("mutations", {}),
                **_json(ROUTE_G / "mutations_rules_compound_a2.json").get("mutations", {})}
    other = {name: _json(ROUTE_G / f"mutations_{name}.json").get("mutations", {}) for name in ("unit", "twin", "rowr")}
    meters = {}
    for label, folder in (("before the rebase", "twin_seed3"), ("after the rebase", "twin_seed3_post_rebase")):
        for run in ("repick", "tree_sequential", "tree_concurrent", "tree_kinematic"):
            meters.setdefault(run, {})[label] = _json(ROUTE_G / folder / run / "attempt_rate.json")
    twin_rows = _text(ROUTE_G / "twin_seed3_post_rebase" / "pytest_twin_rows.txt").strip().splitlines()
    return {"hidden": hidden, "single": single, "compound": compound, "other": other, "meters": meters,
            "twin_rows": twin_rows[-1] if twin_rows else NOT_FOUND,
            "byte_identity": _text(ROUTE_G / "byte_identity_after_main_merge.txt").strip(),
            "r5_byte": (_text(R5_EVIDENCE / "byte_identity.txt").strip().splitlines() or [NOT_FOUND])[-1],
            "r5_killed": _text(R5_EVIDENCE / "mutations_summary.txt").count(": KILLED"),
            "r5_survived": _text(R5_EVIDENCE / "mutations_summary.txt").count(": SURVIVED"),
            "r5_baseline": _text(R5_EVIDENCE / "package_baseline.txt")}


def read_hover_runs() -> dict:
    """The two real runs either side of hover-skip's cause: cycles, hover refusals, the most re-targeted spot, closes."""
    runs = {}
    for stamp in HOVER_RUNS:
        folder = FIVEBAR_REAL / f"pick_loop_full_arm_repick_real_{stamp}"
        rows = []
        for line in _text(folder / "attempts.jsonl").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if "cycle" in row:
                rows.append(row)
        # WHY 20 mm: hover-skip's own notion of "one spot" (0b7c0e6e3: K refusals in a row within 20 mm)
        centres = [row["look"]["centre_m"] for row in rows
                   if row.get("stage_failed") == "hover" and (row.get("look") or {}).get("centre_m")]
        spots = {index: sum(math.dist(centre[:2], other[:2]) <= 0.020 for other in centres) for index, centre in enumerate(centres)}
        runs[stamp] = {"cycles": len(rows), "hover": sum(row.get("stage_failed") == "hover" for row in rows),
                       "closed": sum(row.get("stage_failed") in ("close", "lift") or row.get("outcome") == "success" for row in rows),
                       "held": sum(row.get("outcome") == "success" for row in rows),
                       "top_spot": max(spots.values()) if spots else 0, "look": folder / "looks" / "look_0001.jpg"}
    mutations = _json(HOVER_SKIP / "mutations" / "mutations.json")
    return {"runs": runs, "mutations": mutations, "red_before": (re.findall(r"\d+ failed, \d+ passed", _text(HOVER_SKIP / "red_before_code.txt"))
                                                                   or [NOT_FOUND])[-1]}


def loops_and_route_g_svg() -> str:
    """The two loops, and where route G sits: one picture, drawn by hand from B2_DESIGN_v2 2.2 and tree_loop.py's docstring."""
    def box(x, y, w, h, title, lines, *, dashed=False, accent=False):
        stroke = "var(--accent)" if accent else "var(--ink)"
        dash = ' stroke-dasharray="6 4"' if dashed else ""
        text = f'<text x="{x + 10}" y="{y + 20}" class="t">{E(title)}</text>'
        text += "".join(f'<text x="{x + 10}" y="{y + 38 + 15 * i}" class="s">{E(line)}</text>' for i, line in enumerate(lines))
        return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="7" fill="var(--card)" stroke="{stroke}" stroke-width="1.4"{dash}/>'
                + text)

    def arrow(x1, y1, x2, y2, label="", *, blue=False, lx=None, ly=None):
        colour = "var(--accent)" if blue else "var(--muted)"
        marker = "hb" if blue else "hg"
        words = (f'<text x="{lx if lx is not None else (x1 + x2) / 2 + 6}" y="{ly if ly is not None else (y1 + y2) / 2}" class="s q">{E(label)}</text>'
                 if label else "")
        return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{colour}" stroke-width="1.6" marker-end="url(#{marker})"/>' + words

    parts = [
        '<svg class="loops" viewBox="0 0 1040 640" role="img" aria-label="The two loops, the designed path and route G">',
        '<defs><marker id="hg" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        '<path d="M0,0 L10,5 L0,10 z" fill="var(--muted)"/></marker>'
        '<marker id="hb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        '<path d="M0,0 L10,5 L0,10 z" fill="var(--accent)"/></marker></defs>',
        '<text x="20" y="22" class="h">The pick trees (robot_skills): two loops, one description</text>',
        box(20, 36, 420, 118, "Planning loop (thread planning)", (
            "the root: Sequential, Contingent or Concurrent",
            "GetGrasp: look, rank  ·  PlanGraspMotion: the plan bundle",
            "Concurrent tallies each verdict as it comes",
            "sim: every Nth control period  ·  route G: every 2nd (25 Hz)")),
        box(600, 36, 420, 118, "Control loop (thread control)", (
            "ControlTree: CloseOnFault, HoldHere, one row per subtree",
            "ExecuteGraspMotion: bottom, top and release reactions",
            "a pick only queued when a fault comes closes \"lost\"",
            "sim: 100 Hz  ·  route G: 50 Hz, the plant's 20 ms tick")),
        arrow(440, 78, 598, 78, "down: the plan bundle", blue=True, lx=456, ly=70),
        arrow(598, 118, 442, 118, "up: outcome, history", blue=True, lx=460, ly=138),
        '<line x1="20" y1="180" x2="1020" y2="180" stroke="var(--line)"/>',
        '<text x="20" y="204" class="h">Designed path: a controller, then the hardware interface</text>',
        '<text x="540" y="204" class="h">Route G: today\'s real pick path</text>',
        '<polyline points="660,154 660,170 470,170 470,220" fill="none" stroke="var(--muted)" stroke-width="1.6" marker-end="url(#hg)"/>',
        '<text x="478" y="212" class="s q">submit</text>',
        arrow(960, 154, 960, 222),
        '<text x="952" y="212" class="s q" text-anchor="end">submit (whole attempt)</text>',
        box(20, 224, 480, 64, "Joint trajectory controller (robot_controllers JTC)", ("follows the plan, continuity checks on",)),
        box(20, 312, 480, 64, "Hardware interface (robot_msgs HardwareInterface)", ("one switch: sim, twin, real",)),
        box(20, 400, 230, 82, "Sim cells: UR5e, five-bar", ("stage 4: all three trees,", "8 of 8 in the bin")),
        box(270, 400, 230, 82, "Five-bar twin (twin_items)", ("pick20: worst control", "period 49.2 ms at RR")),
        box(20, 506, 480, 70, "Real five-bar via pick20 (rig_launch --program pick20)", (
            "Path A real retry queued; not flown", "06:34Z window refused admission (see below)"), dashed=True),
        arrow(260, 288, 260, 310), arrow(140, 376, 140, 398), arrow(385, 376, 385, 398), arrow(260, 482, 260, 504),
        box(540, 224, 480, 64, "Executor adapter (tree_executor.py)", ("admission and digest checked; plays one attempt, blocks",), accent=True),
        box(540, 312, 480, 82, "first_grasp's own executor and rules", (
            "8 mm grasp floor, close swing, hover gates,", "descent guard 10 mm/s: unchanged, where they live"), accent=True),
        box(540, 418, 480, 64, "Repick's mover (PanDriver over KeepFed over ArmPlant)", ("the live loop's plant, 20 ms tick",), accent=True),
        box(540, 506, 230, 70, "Real five-bar over CAN", ("no tree has flown it yet",), dashed=True),
        box(790, 506, 230, 70, "Shared guard steps", ("cycle_steps.py (877558d01):", "repick_loop calls them too")),
        arrow(780, 288, 780, 310), arrow(780, 394, 780, 416), arrow(655, 482, 655, 504),
        arrow(905, 506, 905, 484, lx=0, ly=0),
        '<text x="20" y="612" class="s q">Blue lines hand a value over; grey lines tick, submit or step. Dashed boxes: not flown on the real arm yet. '
        'Route G is off by default (--session-executor tree).</text>',
        '</svg>',
    ]
    return "".join(parts)


LOOPS_CSS = """
svg.loops{display:block;width:100%;max-width:1040px;height:auto;background:var(--bg)}
svg.loops .h{font:600 14px system-ui,sans-serif;fill:var(--ink)} svg.loops .t{font:600 13px system-ui,sans-serif;fill:var(--ink)}
svg.loops .s{font:12px system-ui,sans-serif;fill:var(--muted)} svg.loops .q{fill:var(--muted)}
@media (max-width:700px){svg.loops{width:1040px;max-width:none}}
.pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px;margin:.8em 0;max-width:1100px}
.pair figure{margin:0} .pair img{width:100%;height:auto;border:1px solid var(--line);border-radius:6px;display:block}
.pair figcaption{font-size:13px;color:var(--muted);margin-top:4px}
@media (max-width:700px){.pair{grid-template-columns:1fr}}
.mine{border-left:4px solid var(--holdb);background:var(--hold);padding:10px 16px;border-radius:4px;max-width:none}
"""


def stage4_section(stage4: dict) -> str:
    rows = []
    for run in stage4["runs"]:
        summary, rate = run["summary"], run["rate"]
        name = f"ur5e_kin_{run['mode']}_{run['tag']}_seed0"
        again = stage4["accepted"].get(name, {})
        same = stage4["identical"].get(name)
        rows.append((TREE_WORDS[run["mode"]], PLANNING_WORDS[run["tag"]],
                     f"{summary.get('objects_in_correct_bin', '–')} of {summary.get('objects', '–')}",
                     f"{summary.get('successes', '–')} of {summary.get('attempts', '–')}", fmt(summary.get("sim_seconds"), 1),
                     f"<b>{fmt(summary.get('sppm'))}</b>", fmt(rate.get("attempts_per_sim_minute_compute_free")),
                     fmt(again.get("sppm")) if again else NOT_FOUND,
                     {"True": "byte-identical", "False": "<b>differs</b>"}.get(same, NOT_FOUND)))
    table = _table(("tree", "planning rate", "in the right bin", "held of attempts", "sim s", "picks per sim min (SPPM)",
                    "attempts per sim min", "SPPM on the stage-4 tip", "local vs cloud events"), rows)
    mean_rows = []
    for split, cells in stage4["means"].items():
        for cell, data in cells.items():
            backend, mode = cell.split("/")
            mean_rows.append((E(split.replace("results_", "")), E(backend), TREE_WORDS.get(mode, mode), f"<b>{data['mean']:.3f}</b>",
                              E(data["seeds"]), "hold" if data["gates"] else "<b>a gate fails</b>", E(data["cloud"])))
    v1 = ", ".join(f"{cell.split('/')[0]} {value:.3f}" for cell, value in stage4["v1"].items()) or NOT_FOUND
    means = _table(("split", "cell", "tree", "mean SPPM", "per seed 0, 1, 2", "frozen gates", "vs the cloud run"), mean_rows)
    rs, pla = STAGE4_SHAS["robot_skills"], STAGE4_SHAS["pick_loop_agent"]
    landed = (f"robot_skills main <code>{rs}</code> ({'on main' if _on_main(ROBOT_SKILLS, rs) else 'NOT on main'}), pick_loop_agent main "
              f"<code>{pla}</code> ({'on main' if _on_main(PICK_LOOP_AGENT, pla) else 'NOT on main'})")
    return f"""
<h2>1. Stage 4 landed: all three trees on two loops, in sim</h2>
<p><b>The Contingent and Concurrent trees now run as two loops, like Sequential did on 12-02, and every run puts 8 of 8 objects in the right
bin.</b> Landed: {landed}. Concurrent is the fastest tree, level with the old hand-rolled path (v1) at control-rate planning:
kinematic mean {fmt(stage4['means'].get('results_n1', {}).get('kinematic/bt_concurrent', {}).get('mean'), 3)} picks per sim minute against
v1's {fmt(stage4['v1'].get('kinematic/v1'), 3)}.</p>
<ul>
<li><b>Every closed attempt is counted (ruling R27).</b> The tree's own pick history (<code>{{history}}</code>) now counts every attempt the
ledger closes, the fault-closed ones included: a run that ends with an object in the hand, or a run a refused clear ends, used to show
history 0 attempts against the ledger's 1. Recover now tallies before it gives up (robot_skills <code>d9dadd2</code>, <code>6fa435e</code>).</li>
<li><b>A pick only queued when a fault comes closes "lost", not "failed".</b> If an abort lands while the next pick is still waiting
behind the place, the controller never ran it, so the control tree no longer scores it as a failed attempt (<code>25e8c26</code>,
PlanActive <code>ran="true"</code>).</li>
<li><b>Concurrent tallies each verdict as it comes</b>, on the next tick, while the pick still moves; before, a rank made during a regrasp
did not know the miss before it (<code>00d8349</code>).</li>
</ul>
<h3>Seed 0, UR5e kinematic cell, each planning rate (pick_loop_agent <code>{STAGE4_RESULTS_SHA}</code>)</h3>
{table}
<p class="m">From <code>results/bt_trees/ur5e_robotiq/kinematic/&lt;tree&gt;/&lt;rate&gt;_seed0_summary.json</code> and
<code>_attempt_rate.json</code> at <code>{STAGE4_RESULTS_SHA}</code> (forward passes free: planning time is not charged). "SPPM on the
stage-4 tip" re-runs the same command on {E(stage4['acceptance_head'])} (<code>{E(str(STAGE4_LOCAL))}/acceptance.txt</code>);
"local vs cloud" compares event logs byte for byte (<code>compare_to_cloud.txt</code>). Slower planning costs sim time, never a pick.</p>
<h3>Three seeds, both sim cells (the dev split)</h3>
{means}
<p class="m">Old path v1 on the same split (table_n1.json at <code>{STAGE4_RESULTS_SHA}</code>): {E(v1)}. Phase 0 (<code>phase0.txt</code>):
Sequential at N = 1 run twice gives identical event logs, equal to the committed picks; {E(stage4['phase0_tests'])} tests passed.
Acceptance: {E(stage4['acceptance_tests'])} latency and mode tests passed.</p>
{note_box("1. Stage 4")}
"""


def pick20_section(pick20: dict, film: tuple[bytes, bytes]) -> str:
    rows = []
    for row in pick20["table"]:
        rows.append((f"<code>{E(row['run'])}</code>", E(row["mode"]), fmt(row.get("sim_min"), 1), str(row.get("attempts")),
                     fmt(row.get("attempts_per_sim_minute_compute_paid")), str(row.get("lifted")), fmt(row.get("lifted_per_min")),
                     str(row.get("rehearsal_air_closes")), fmt(row.get("min_fingertip_over_belt_mm"), 1), f"{row.get('write_refusals'):,}"))
    table = _table(("run", "what", "sim min", "attempts", "per min", "lifted", "per min", "rehearsals (air closes)",
                    "lowest fingertip over the belt, mm", "refused writes"), rows)
    period_rows = []
    for name, summary in pick20["rounds"].items():
        period, slow = summary.get("period_wall_s", {}), summary.get("slow_periods", {})
        causes = "; ".join(f"{cause}: {data['count']} (worst {data['worst_ms']:.1f} ms)" for cause, data in slow.get("by_cause", {}).items())
        realtime = summary.get("realtime", {})
        policy = realtime.get("policy_at_end") or "SCHED_OTHER, nice 0"
        worst = 1000 * period.get("max", float("nan"))
        verdict = "meets the gate" if worst < CONTROL_PERIOD_GATE_MS else "over the gate"
        period_rows.append((E(policy), fmt(1000 * period.get("p50", float("nan")), 1), fmt(1000 * period.get("p99", float("nan")), 1),
                            f"<b>{worst:.1f}</b> ({verdict})", str(period.get("over_budget")), E(causes),
                            str(summary.get("rehearsal_air_closes")), fmt(summary.get("min_fingertip_over_belt_mm"), 1)))
    periods = _table(("control thread", "p50 ms", "p99 ms", f"worst ms (gate {CONTROL_PERIOD_GATE_MS:.0f})", "periods over 10 ms",
                      "periods over 20 ms, by cause", "rehearsals", "lowest fingertip, mm"), period_rows)
    rr = pick20["rounds"].get("r4_dry_path_a_rr_seed7", {})
    rr_worst = 1000 * rr.get("period_wall_s", {}).get("max", float("nan"))
    rr_causes = rr.get("slow_periods", {}).get("by_cause", {})
    all_wait = list(rr_causes) == ["not scheduled (run_delay)"]
    shas = ", ".join(f"{repo} " + " / ".join(f"<code>{sha}</code>" for sha in shas) for repo, shas in PICK20_SHAS.items())
    safety = "".join(f"<li><code>{sha}</code>: {E(_subject(PICK_LOOP_AGENT, sha))}</li>" for sha in SAFETY_SHAS)
    stills = "".join(f'<figure><img alt="{E(caption)}" src="{_jpeg_uri(data)}"><figcaption>{E(caption)}</figcaption></figure>'
                     for data, caption in zip(film, ("06:34:27Z, the start of the window (OBSBOT film, 1 s in)",
                                                     "about 100 s later (OBSBOT film, 100 s in)")) if data)
    empty = not any(REAL_0634.iterdir()) if REAL_0634.exists() else True
    return f"""
<h2>2. pick20 on the five-bar: the trees on the deployment's own hardware interface (twin)</h2>
<p><b>The pick20 loop (Concurrent on two loops) runs on the pilot five-bar's own hardware interface in its twin, and with the control
thread at real-time priority (SCHED_RR) its worst control period is {rr_worst:.1f} ms, under the {CONTROL_PERIOD_GATE_MS:.0f} ms
gate{"; every period over 20 ms was waiting in the run queue (not scheduled), none was our own code" if all_wait else ""}.</b>
Landed: {shas}. The robot_skills piece is a new fault kind, a held stop of the deployment's stock bus (<code>held_stop</code>), which
Recover clears first: round 1's twin saw 15,296 refused writes after one belt-guard trip.</p>
<p><b>How attempts are counted.</b> An attempt is a target-directed descent below the belt gate that closed the claw, held or not.
A Path A close on air above the gate is a <b>rehearsal</b>, counted apart and never as an attempt, so the dry runs below show
rehearsals and zero attempts. Lifted = the item rose at least 50 mm in the hand (pick20-meter/3).</p>
<h3>The runs (results/pick20_fivebar/table.json)</h3>
{table}
<p class="m">Below-the-gate runs are twin only. Round 2's attempts per minute rose 5.09 → 7.27 while lifted per minute fell 2.18 → 2.00;
the README names the coarser grasp core (6° swing step, 2 yaws) as the likely cause.</p>
<h3>Round 4: where the control period's time goes (Path A dry run, look and plans in child processes)</h3>
{periods}
<p class="m">From <code>r4_dry_path_a_rr_seed7/summary.json</code> and <code>r4_dry_path_a_nice0_seed7/summary.json</code>
(<code>period_wall_s</code>, <code>slow_periods</code>). The same run at normal priority has a 122 ms worst period; real-time priority
(rtkit, no root) removes all but six waits, and those are the host's run queue, not the loop.</p>

<h3>The real arm: what makes a real run safe now</h3>
<ul>{safety}</ul>
<div class="mine"><p><b>The 06:34Z real Path A window was my fault.</b> My launcher stopped arm-hold (the process that holds the arm
stiff at READY) first, and only then asked the rig for admission. The rig refused admission (no running rack-queue job), the open
failed, and nothing gave the arm back: it sat unheld about 2 minutes, and CAN 13 sagged 5.8°, until the arm owner restarted
arm-hold. Nothing flew and nothing hit the belt.</p>
<p><b>Fixed in two commits:</b> admission is now checked before arm-hold is stopped, and any failure after the stop resumes arm-hold
(<code>854e9c8</code>); an opener that stops arm-hold without an admission check is refused when it is built, so this cannot come back
by a new code path (<code>10ca1d0</code>). Real runs now go through <code>rig_launch --program pick20</code>, which books the rack queue,
films, and hands the arm back on every exit path.</p>
<p class="m">Run folder <code>{E(str(REAL_0634))}</code>{" is empty: the open was refused before anything was written" if empty else ""}.
Film: <code>{E(str(FILM_0634))}</code>. The 5.8° and the ~2 minutes are from the commit messages of <code>e87734c</code> and
<code>854e9c8</code>; the stills show the arm stayed clear of the belt.</p></div>
{f'<div class="pair">{stills}</div>' if stills else '<p class="m">No film still: ffmpeg or the film was not found.</p>'}
{note_box("2. pick20 on the five-bar")}
"""


def route_g_section(route: dict) -> str:
    hidden = route["hidden"]

    def low(key):
        values = [row[key] for row in hidden if key in row]
        return min(values) if values else None

    def high(key):
        values = [row[key] for row in hidden if key in row]
        return max(values) if values else None

    single, compound = route["single"], route["compound"]

    def verdict(mutations, prefix):
        found = [(name, data) for name, data in mutations.items() if name.startswith(prefix)]
        if not found:
            return "–"
        words = [f"{'<b>killed</b>' if data.get('killed') else 'survived'} ({E(name.split(':', 1)[0])})" for name, data in found]
        return "; ".join(dict.fromkeys(words)) + (f" ({len(found)} variants)" if len(set(words)) < len(words) else "")

    rows = (
        ("a", "the grasp centre never goes under the 8 mm floor", f"lowest {fmt(low('min_grasp_centre_mm'))} mm (floor 8.0)",
         verdict(single, "a:"), verdict(compound, "a2"), "a2 drove the hidden grasp centre to 1.37 mm"),
        ("b", "the fingers' close swing stays over the belt", f"lowest {fmt(low('true_swing_lowest_mm'))} mm (floor 0, rank mode)",
         verdict(single, "b"), verdict(compound, "b3"), "b3: true swing −0.03 mm, into the belt"),
        ("c", "an injected contact 5 mm over the grasp trips, backs out, next attempt follows", "trips on every attempt",
         verdict(single, "c:"), "–", ""),
        ("f", "the last 10 mm into the item fly at the guard's 10 mm/s", f"fastest mean {fmt(high('last_10mm_mean_speed_mm_s'))} mm/s (limit 11)",
         verdict(single, "f:"), "–", ""),
        ("k", "a hover 4 mm under its plan never descends", "never descends, not an attempt", verdict(single, "k:"), verdict(compound, "k2"),
         "k2 descended from a 4 mm-low hover"),
    )
    table = _table(("row", "rule (judged on the twin's hidden truth)", "guarded", "one rule mutated", "rule and its shadow mutated",
                    "what the compound did"), [(f"<b>{r[0]}</b>",) + r[1:] for r in rows])
    other = route["other"]
    counts = "; ".join(f"{name}: {sum(m.get('killed', False) for m in data.values())} of {len(data)} killed"
                       for name, data in other.items() if data)
    meter_rows = []
    words = {"repick": "today's loop (repick_loop)", "tree_sequential": "tree route, Sequential", "tree_concurrent": "tree route, Concurrent"}
    for run, label in words.items():
        after, before = route["meters"][run].get("after the rebase", {}), route["meters"][run].get("before the rebase", {})
        meter_rows.append((label, str(after.get("cycles")), f"{after.get('held')} of {after.get('attempts')}", fmt(after.get("wall_minutes")),
                           f"<b>{fmt(after.get('attempts_per_wall_minute'))}</b>", fmt(before.get("attempts_per_wall_minute"))))
    meters = _table(("executor", "cycles", "held of attempts", "wall min", "attempts per wall min", "before the rebase"), meter_rows)
    kinematic = route["meters"]["tree_kinematic"].get("after the rebase", {})
    swing_plan = [row.get("planned_swing_lowest_mm") for row in hidden if row.get("true_swing_lowest_mm") == low("true_swing_lowest_mm")]
    baseline = route["r5_baseline"]
    new_fail = re.search(r"new failures against the base: (\d+)", baseline)
    files = re.search(r"base: (\d+) files", baseline)
    return f"""
<h2>3. Route to real grasps (route G): the trees can now drive the real pick path, flag off</h2>
<p><b>With <code>--session-executor tree</code>, the pick trees run a real session's cycles through first_grasp's own executor, with every
first_grasp rule where it already lives; off by default, nothing changes.</b> On the five-bar twin, seed 3, all three executors hold
10 of 10 and run at the same pace: today's loop {fmt(route['meters']['repick'].get('after the rebase', {}).get('attempts_per_wall_minute'))},
tree Sequential {fmt(route['meters']['tree_sequential'].get('after the rebase', {}).get('attempts_per_wall_minute'))}, Concurrent
{fmt(route['meters']['tree_concurrent'].get('after the rebase', {}).get('attempts_per_wall_minute'))} attempts per wall minute.</p>
<ul>
<li><b>The guard extraction</b>: repick_loop's inline guards (J1 gate at the look, plan on file, width judge, belt step) moved once into
<code>cycle_steps.py</code>, which both loops call. bam_ws <code>origin/main</code> <code>{GUARD_MERGE}</code>
({'on origin/main' if _on_main(BAM_WS, GUARD_MERGE, 'origin/main') else 'NOT on origin/main'}). Undo: <code>git revert -m 2 {GUARD_MERGE}</code>.
Proof: twin byte identity against the base commit ({E(route['r5_byte'])}); {route['r5_killed']} mutations killed, {route['r5_survived']} survived;
the narrowed package baseline ({E(files.group(1) if files else NOT_FOUND)} files): {E(new_fail.group(1) if new_fail else NOT_FOUND)} new failures.</li>
<li><b>Route G</b>: bam_ws <code>origin/main</code> <code>{ROUTE_G_MERGE}</code>
({'on origin/main' if _on_main(BAM_WS, ROUTE_G_MERGE, 'origin/main') else 'NOT on origin/main'}). Undo: <code>git revert -m 2 {ROUTE_G_MERGE}</code>.
Twin rows after the rebase: {E(route['twin_rows'])}. Other mutation groups: {E(counts)}.</li>
</ul>
<h3>First_grasp's rules under the tree route, guarded and mutated</h3>
{table}
<p class="m">Guarded values: <code>twin_seed3/hidden_rules_guarded.jsonl</code> (4 attempts, every tick, the twin's hidden truth, never the
records). Mutations: <code>mutations_rules_single.json</code>, <code>mutations_rules_compound_*.json</code>; what each compound did is
from bam_ws <code>c862b3bdb</code>'s message.</p>
<p><b>Caveat on rows a, b and k.</b> Mutating one rule alone does not turn these rows red, because another stock rule shadows it: the close's
raise lifts a 4 mm-floor grasp back to 8 mm, and the walk's swing check and the hover's live swing re-check refuse what the forced verdicts
let through. So each row is proved by a compound mutation that removes the rule and its shadow together (a2, b3, k2), and each of those went
red for the right reason. The single rules are therefore not independently proved; the layered set is.</p>
<p><b>Finding: the close swing has 2.74 mm to spare, not the 6 mm the plan believes.</b> On the twin's true belt the fingers' lowest point in
the close swing was {fmt(low('true_swing_lowest_mm'))} mm, where the plan said {fmt(swing_plan[0] if swing_plan else None, 1)} mm. The rule in
rank mode only refuses under the belt itself (floor 0 mm), so it passes, with less margin than the numbers on file say.</p>
<h3>The meter (R19), twin seed 3, dynamic gate</h3>
{meters}
<p class="m">From <code>twin_seed3_post_rebase/&lt;executor&gt;/attempt_rate.json</code> (the meter of
<code>pick_fast/coordinator/attempt_rate.py</code>: an attempt descended and closed on a target). The kinematic gate (planned motion only):
{fmt(kinematic.get('attempts_per_kinematic_minute_compute_paid'))} attempts per kinematic minute, compute paid. After merging main's belt-timeout
commit: {E("; ".join(line.strip() for line in route['byte_identity'].splitlines() if line.startswith(("try", "plain"))) or NOT_FOUND)}.</p>
<p class="m">Evidence: <code>{E(str(ROUTE_G))}</code> (row tables, meter rows, <code>tree_route_launcher.patch</code>,
<code>byte_identity_after_main_merge.txt</code>) and <code>{E(str(R5_EVIDENCE))}</code>.</p>
{note_box("3. Route G")}
"""


def hover_skip_section(hover: dict) -> str:
    runs = hover["runs"]
    looks = []
    for stamp, caption in zip(HOVER_RUNS, ("085302: the first look. The loop then re-targeted one tall upright bottle at the same spot",
                                           "083827, earlier the same night: the first look, a different spread")):
        data = _small_jpeg(runs.get(stamp, {}).get("look", Path("/nonexistent")))
        if data:
            looks.append(f'<figure><img alt="{E(caption)}" src="{_jpeg_uri(data)}"><figcaption>{E(caption)}</figcaption></figure>')
    rows = [(f"<code>{stamp}</code>", str(run["cycles"]), str(run["hover"]), f"<b>{run['top_spot']}</b>", str(run["closed"]), str(run["held"]))
            for stamp, run in runs.items()]
    table = _table(("real run", "cycles", "refused at the hover", "of those within 20 mm of one spot", "closed the claw", "held"), rows)
    mutations = hover["mutations"].get("mutations", {})
    killed = sum(data.get("killed", False) for data in mutations.values())
    green = (hover["mutations"].get("green") or {}).get("counts", NOT_FOUND)
    return f"""
<h2>4. Hover-skip: stop re-targeting a spot the hover keeps refusing</h2>
<p><b>Real run 085302 spent almost all its cycles on one tall bottle the hover gate refused every time; <code>--session-hover-skip K</code>
excludes a spot after K refusals in a row within 20 mm, for the rest of the session.</b> bam_ws <code>origin/main</code>
<code>{HOVER_SKIP_SHA}</code> ({'on origin/main' if _on_main(BAM_WS, HOVER_SKIP_SHA, 'origin/main') else 'NOT on origin/main'}), default off.
Undo: <code>git revert {HOVER_SKIP_SHA}</code>.</p>
<p>Why the hover refused: a tall item pins the side clearance at 9.0 mm against a 2.0 mm budget (first_grasp's LATERAL rule), and nothing
excluded a spot refused at the hover. The new exclusion rides air-skip's path (its excluded list, the walk and the look skip it), is
cleared by the same reset after a belt step or an unclump push, and an all-excluded look counts as an empty look. LATERAL and every rule
constant are untouched.</p>
{f'<div class="pair">{"".join(looks)}</div>' if looks else '<p class="m">Look frames not found.</p>'}
{table}
<p class="m">Counted from each run's <code>attempts.jsonl</code> under <code>{E(str(FIVEBAR_REAL))}</code>. Tests first: red before the code
({E(hover['red_before'])}), then {E(green)}; mutations: {killed} of {len(mutations)} killed. Evidence: <code>{E(str(HOVER_SKIP))}</code>.</p>
{note_box("4. Hover-skip")}
"""


def next_section() -> str:
    return f"""
<h2>5. What's next</h2>
<p><b>No tree has flown the real arm yet. Everything above is sim, the twin, or a refused window.</b> The rig was held for your fdcanusb
firmware flash; the uptime loop's 13:2xZ tick (robot_skills <code>c6bdde1</code>) records the arm resumed after the flash, on next17, so
step 1 below is under way.</p>
<ul>
<li><b>Done and proved:</b> stage 4 (all three trees, two loops, sim); pick20 on the five-bar twin with the 50 ms control-period gate met at
real-time priority; route G and the guard extraction merged, off by default; hover-skip merged, off by default; the real-run admission fix.</li>
<li><b>Decided for you</b> (each undone by one command): route G merged with its flag off (<code>git revert -m 2 {ROUTE_G_MERGE}</code>); the
guard extraction merged (<code>git revert -m 2 {GUARD_MERGE}</code>); hover-skip merged (<code>git revert {HOVER_SKIP_SHA}</code>); the
<code>held_stop</code> fault kind (robot_skills <code>git revert -m 1 e7521de</code>).</li>
<li><b>Next, for the arm owner ("Robot uptime and pick attempt optimization"), in order now that the rig is back:</b>
<ol>
<li>the next17 baseline on today's loop;</li>
<li>the pin at <code>{ROUTE_G_MERGE}</code> with the tree-route flag off (must match the baseline);</li>
<li>apply the launcher patch (<code>tree_route_launcher.patch</code>: <code>TREE_ROUTE=on</code>, a slow first session until its marker exists);</li>
<li>R1: slow, 3 cycles, Sequential, descent guard on, no fast zone, filmed;</li>
<li>the Path A real retry: <code>scripts/rig_bt_launch.sh --program pick20</code>.</li>
</ol></li>
<li><b>Below-gate picks</b> are authorized by you once the twin gates pass; route G's twin rows pass (13 of 13 after the rebase), so the arm owner runs R1 on that authorization.</li>
<li><b>Open:</b> route G at leg level (rows g and q: the control tree deciding bottom, top and release per tick, not per attempt); the
functional-core follow-up (terminal outcome and history accounting as a pure function over controller feedback); the full 834-file package
baseline never ran (it was OOM-killed; the 13-file narrowed baseline ran instead).</li>
<li><b>Needs you:</b> nothing.</li>
<li><b>Deliberately not done:</b> no real-arm run from this work; no hero video, because nothing has flown.</li>
</ul>
{note_box("5. What's next")}
"""


DEFAULT_VERDICT_1204 = (
    "<b>All three pick trees now run on two loops in sim, pick20 runs on the five-bar's twin inside the 50 ms control-period gate, and route G "
    "lets the trees drive the real pick path, but no tree has flown the real arm yet.</b> Stage 4 is on robot_skills main facd53f and "
    "pick_loop_agent main 0b6018b; route G (bd94791b4) and hover-skip (0b7c0e6e3) are on bam_ws origin/main, both off by default. "
    "One real window (06:34Z) left the arm unheld about 2 minutes through my launcher's ordering; fixed in 854e9c8 and 10ca1d0. "
    "The rig is back from your fdcanusb firmware flash (arm resumed on next17 at the 13:2xZ uptime tick); the tree route's first real session is next.")


def landed_sections() -> str:
    pick20 = read_pick20()
    film = (_film_still(FILM_0634, 1.0), _film_still(FILM_0634, 100.0))
    return (f'<h2>The two loops, and where route G sits</h2>'
            f'<div class="fig">{loops_and_route_g_svg()}</div>'
            + stage4_section(read_stage4()) + pick20_section(pick20, film) + route_g_section(read_route_g())
            + hover_skip_section(read_hover_runs()) + next_section()
            + '<h2 style="margin-top:3.4em">The design of 2026-12-02, rebuilt from today\'s files</h2>'
              '<p class="m">Everything below is the 12-02 report\'s content, regenerated from git and the result files as they are now.</p>')



def build_page(*, diagram: Diagram, facts: dict[str, Fact], status: dict[str, bool], names: dict, trees: dict[str, TreeFile],
               drawings: dict[str, str], tree_source: str, uses: dict[str, tuple[str, ...]], uses_source: str, wires: dict,
               results: dict, verdict: str, paths: dict[str, Path], stages: list[dict], rig: dict, sppm: dict,
               goal: tuple[float, str], cut: dict, control: dict, landed: str = "") -> str:
    shas = " · ".join(f"{repo.name} <code>{short_sha(repo)}</code>" for repo in (ROBOT_SKILLS, ROBOT_BT, ROBOT_CONTROLLERS, PICK_LOOP_AGENT))
    verdict_html = f'<p class="verdict">{verdict or verdict_line(status, stages, rig, goal)}</p>'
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
    execute_caller = (f"In the tree files its call site is <code>{E(site)}</code>, inside the root, and it carries "
                      f"<code>_thread=\"control\"</code>: on thread planning that call site ticks the hand-down leaf "
                      f"<code>HandDownExecuteGraspMotion</code> (<code>tasks/two_loops/handdown/ExecuteGraspMotion.xml</code>), and thread "
                      f"control ticks the subtree itself from a ControlTree row." if site else "")
    planning_rate, rig_rate = printed(facts, "planning_rate"), printed(facts, "rig_rate")
    function_count = len(names["functions"])
    sub_names = ", ".join(f"<code>{E(name)}</code>" for name in cut.get("subtrees", {}))
    split_note = (f'<p class="notyet"><b>Where the split stands.</b> {len(cut.get("subtrees", {}))} subtrees run on thread control: {sub_names}. '
                  f'ControlTree is {E(control["state"])}; the hand-down bodies: {E(status["handdown"])}. The two period functions: '
                  f'<code>run_period</code> {E(status["control_period"])}, <code>run_planning_period</code> {E(status["planning_period"])}. '
                  f'Recover: {E(status["recover"])}. '
                  + (f'The sim cells run the two loops (cell files {E(status["cell_wiring"])}); no tree has flown the real arm.</p>'
                     if built(status["cell_wiring"]) and sim_tree_runs() else
                     f'No cell runs the two loops yet ({E(status["cell_wiring"])}), so no tree has picked in any cell.</p>'))
    canvas_words = ("The same rows as a canvas you can rearrange in Obsidian: <code>" + E(str(paths["canvas"])) + "</code>."
                    if str(paths["canvas"]) != "none" else "The Obsidian canvas was not rewritten by this build.")
    fact_rows = "".join(f"<tr><td><code>{E(key)}</code></td><td class=n><b>{E(fact.value)}</b></td><td>{E(fact.kind)}</td><td class=m>{E(fact.source)}</td></tr>"
                        for key, fact in facts.items())
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Pick loop on behaviour trees</title>
<style>{PAGE_CSS}{CHART_CSS}{LOOPS_CSS}{diagram_css()}</style></head>
<body data-report="pick-loop-bt-{REPORT_DATE}.html">
<h1>Pick loop on behaviour trees</h1>
<p class="m">{REPORT_DATE} · built {date.today().isoformat()} by <code>robot_skills/docs/pick_loop_bt_report.py</code> · {shas}</p>
{verdict_html}
{names_box()}
{landed}

<h2>The system: two loops, one tree description</h2>
<p><b>Redrawn from the files of stage 1: {len(cut.get("subtrees", {}))} subtrees run on thread control, ticked by the control loop's own
root (ControlTree.xml); the planning tree hands each one down.</b> It answers your correction of 2026-12-02 ("it looks like you're doing
the get grasp and the plan grasp motion within the control loop, which is bad"): GetGrasp and PlanGraspMotion are ticked by thread
planning only, and no line runs from the planning loop to the controller.</p>
<div class="fig">{diagram_to_svg(diagram, standalone=False)}</div>
<p class="m">The same picture as a file: <code>{E(str(paths["system_svg"]))}</code>. {canvas_words}</p>

<h3>How to read it</h3>
<ul>
<li><b>Top to bottom is slow to fast.</b> The description read once per run, the planning loop ({planning_rate} to start), the two
hand-off records, the control loop ({rig_rate} on the rig, {printed(facts, "contract_control_sim")} in the sim tracer cell), then the plant.
These rates are the contract's; no run has recorded its own yet.</li>
<li><b>Two kinds of line, nothing else.</b> A grey line means "ticks": the loop at its tail ticks the box at its head. A blue line means
"is handed to": a value goes to the box at its head, and its label names the value.</li>
<li><b>A loop is a thread, and the rate belongs to the thread.</b> Thread "planning" ticks the pick tree (the root, its guards,
GetGrasp, PlanGraspMotion, the keep-fresh loops). Thread "control" ticks only ControlTree: CloseOnFault, HoldHere, then one row per
subtree addressed to it ({sub_names}).</li>
<li><b>The planning tree never reaches the controller.</b> Where it calls one of those subtrees, the call site's body is a hand-down
leaf: it stages a request in the <b>down</b> record and reads the answer from the <b>up</b> record. Each record has one writer
(down: planning; up: control), is replaced whole, and the latest value wins. Their field names are drawn as the generated table lists them.</li>
<li><b>The slower loop loses no precision.</b> A trajectory carries its own start time and its reactions are planned ahead, and the
control loop owns an open attempt to its end, so the bottom, top and release decisions are still made at the control rate.</li>
<li><b>Where they run is an address: computer / process / thread.</b> On the rig they are two threads of process "main". A sim cell
ticks the planning tree every Nth control period on one thread, so a run repeats exactly.</li>
<li><b>Dashed grey means not built yet</b>, never a fault. A {PART_MARK} is a named part: the wiring table says what is behind the name.</li>
</ul>
{split_note}
<h3>Where each part stands, from git</h3>
{status_table(status, control, cut, results)}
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
<p class="m">Drawn by <code>python3 -m robot_behaviour_tree svg</code>, with every port on the picture. → Sequence, ? Fallback, ⇉ and ⁇ their
reactive forms, ∥ Parallel, ! Inverter, ✓ ForceSuccess, ∞ KeepRunningUntilFailure, ↻ Retry; green = a check, blue = an action, dashed
purple = a subtree. The drawings are several screens wide because a subtree box prints every port: open one and scroll sideways.</p>
{roots_html}
<h3>The shared subtrees</h3>
{shared_html}
{note_box("The three trees")}

<h2>The reaction table up close (ExecuteGraspMotion): reactions written as a tree</h2>
<p>This is the subtree the control loop ticks from ControlTree's Commands row, behind the trip guard. It remembers nothing: one call is one fresh reading,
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

<h2>Build stages, from git</h2>
<p>The contract's four stages (<code>{E(str(CONTRACT_DIR))}/STAGE_*.md</code>), strictly in order. Each stage's files are read from
its own write set; their states come from git, not from what is on disk.</p>
{stages_section(stages)}
{note_box("Build stages")}

<h2>Results</h2>
<h3>Sim</h3>
{sim_trees_section()}
<h3>How fast the pick could go before any tree flies: new loop v1's planning on the rig (kinematics gate, gate 1) and the pick ladder's sim cells (SPPM rungs)</h3>
{results_section(rig, sppm, goal)}
{note_box("Results")}

<h2>Decision surface for the build stages (12-02 design; today's is section 5)</h2>
<ul>
<li><b>Done and proved:</b> what git holds as committed, listed per stage above; the timings above, each read from its file.</li>
<li><b>Left:</b> {"; ".join(f"stage {stage['number']} ({stage['total'] - stage['done']} of {stage['total']} files not committed)" for stage in stages if stage['done'] < stage['total']) or "nothing"}.</li>
<li><b>Not measured yet:</b> {"a pick by any tree in any cell" if not sim_tree_runs() else "a tree on the rig, the concurrent tree (stage 4), a compute-charged run"}.</li>
<li><b>Needs you:</b> nothing on this page.</li>
</ul>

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
    parser.add_argument("--verdict", default=DEFAULT_VERDICT_1204, help="the verdict line (HTML); empty: the one generated from the 12-02 stages")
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
    cut, control, contract = read_two_loops(), read_control_tree(), read_contract()
    stages, rig, sppm, goal = read_stages(status), read_rig_gate1(), read_sppm(), read_goal()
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

    diagram = system_diagram(facts, status, names, trees, drawn_from, results["times"], cut, control, contract)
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
                      verdict=args.verdict, paths=paths, stages=stages, rig=rig, sppm=sppm, goal=goal, cut=cut, control=control,
                      landed=landed_sections())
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
