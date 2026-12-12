"""Model types (a second key under the ladder rung) and how their acceptance tests nest.

WHY nesting (Zach, Daily Note - Nov 30 2026): "these gates can start nesting ... the sub assembly acceptance tests
usually is just the deployment acceptance test at that LEVEL ... for each of those skills we can just flag whether it
needs to be done isolated or it can be done within a bigger assembly". So a model's acceptance = its own gates + each
child's: a child's `in_place` gates re-run inside the bigger assembly (ids prefixed `<child label>.`), its `isolated`
gates are read from the child's own stored result (`<root>/<child subject>/latest.json`), else not_run.

WHY typed models (same note, "Climbing the deployment ladder"): "a Sorting line is different than a Baler Cell"; lines
"just nest into other lines". A typed model extends its rung's base gates, never replaces them.

A deployment's composition (`Node`) is data: a planned deployment names its children and says plainly where a child's
identity is not known yet (`note`), instead of inventing hardware.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import gates as G
from .gates import Gate


@dataclass(frozen=True)
class Child:
    label: str  # the id prefix inside the parent ("servo", "sorting_row")
    model: str
    note: str = ""  # e.g. "one per joint"


@dataclass(frozen=True)
class ModelType:
    name: str
    rung: str
    own: tuple[Gate, ...]  # gates this model adds
    children: tuple[Child, ...] = ()
    base: str | None = None  # the rung's base model a typed model extends
    description: str = ""
    # What brings this model's own bringup gates up (tree.py). WHY (docs/peps/0001, 2026-12-11): "PreflightCheck" (the
    # arm's: homing, warm-up ramp, bus check) for every model that contains an arm or a servo, unchanged; a cell with no
    # arm gets "CellPreflightCheck" (its own controller: supply, identity, interlock); "" for a line, whose L2 is a
    # composition of its children's stored C2 and ticks no preflight of its own.
    preflight: str = "PreflightCheck"


MODELS: dict[str, ModelType] = {m.name: m for m in (
    ModelType("servo", "servo", G.SERVO, description="one motor + board (moteus) on its own"),
    ModelType("pendulum", "pendulum", G.PENDULUM, (Child("servo", "servo"),),
              description="one servo driving a weighted link: the 1-DOF test station"),
    ModelType("pendulum_rack", "pendulum", G.PENDULUM_RACK, (), base=None,
              description="pendulum stations sharing one bus (the One Dof Test Rack); its children are its slots"),
    ModelType("arm", "arm", G.ARM, (Child("servo", "servo", "one per joint"),),
              description="a robot arm: one servo per joint, a gripper if any"),
    ModelType("station", "station", G.STATION, (Child("arm", "arm"),),
              description="one pick point on a belt: an arm, its camera and its belt segment"),
    ModelType("cell", "cell", G.CELL, (Child("station", "station"),), description="the base cell gate set"),
    ModelType("pick_cell", "cell", G.PICK_CELL, (Child("station", "station"),), base="cell",
              description="the generic pick cell (bam_fb_pilot, ur5e-belt-cell)"),
    ModelType("staircase_cell", "cell", G.STAIRCASE_CELL, (), base="cell", preflight="CellPreflightCheck",
              description="moves waste between the levels of sorting cells (staircase_cell_agent; best today: a VRC lift)"),
    ModelType("sorting_row_cell", "cell", G.SORTING_ROW_CELL, (Child("station", "station", "one per arm on the row"),),
              base="cell", description="one sorting row: pick stations along a belt (sorting_row_cell_agent)"),
    ModelType("baler_cell", "cell", G.BALER_CELL, (), base="cell", preflight="CellPreflightCheck",
              description="bales one output stream (no track yet)"),
    ModelType("line", "line", G.LINE, (Child("cell", "cell"),), preflight="",
              description="material in, material out; cells and/or lines"),
    ModelType("sorting_line", "line", G.SORTING_LINE,
              (Child("staircase_up", "staircase_cell", "lifts the presorted feed to the row level"),
               Child("sorting_row", "sorting_row_cell"),
               Child("baler", "baler_cell", "bales the recovered commodities")),
              base="line", preflight="", description="a line that sorts commodities out of a stream"),
    ModelType("facility", "facility", G.FACILITY, (Child("line", "line"),), description="the base facility gate set"),
    ModelType("transfer_station", "facility", G.TRANSFER_STATION, (Child("sorting_line", "sorting_line"),),
              base="facility", description="a municipal transfer / recycling station with a sorting line"),
)}

BASE_MODEL = {rung: rung for rung in G.RUNGS}  # each rung's base model has the rung's name


def model(name: str) -> ModelType:
    if name not in MODELS:
        raise KeyError(f"no model type {name!r}; known: {', '.join(MODELS)}")
    return MODELS[name]


def gates_of(name: str) -> tuple[Gate, ...]:
    """A model's own gates: its base's first (typed gates extend, never replace), then its own."""
    m = model(name)
    return (gates_of(m.base) if m.base else ()) + m.own


@dataclass(frozen=True)
class Node:
    """One deployment in a composition: its id (a Deployment DB id, or `<parent>/<label>` for a sub-assembly)."""

    id: str
    model: str
    label: str = ""  # its prefix inside its parent
    children: tuple["Node", ...] = ()
    note: str = ""  # what is known about it; say plainly when its identity is not
    slot: str = ""  # the parent's slot it fills (Linked Deployments); "" = a sub-assembly with no slot
    unit: str | None = None  # the serial of the unit in that slot now (None: empty slot, or not tracked)

    @property
    def rung(self) -> str:
        return model(self.model).rung


def default_node(deployment_id: str, model_name: str, label: str = "") -> Node:
    """A deployment's composition from its model's default children (`<id>/<label>` sub-assemblies)."""
    m = model(model_name)
    children = tuple(default_node(f"{deployment_id}/{c.label}", c.model, c.label) for c in m.children)
    return Node(deployment_id, model_name, label, children)


def _row_station(parent: str) -> Node:
    station = f"{parent}/station"
    arm = f"{station}/arm"
    return Node(station, "station", "station", (
        Node(arm, "arm", "arm", (Node(f"{arm}/servo", "servo", "servo", note="each joint's servo; board not chosen"),),
             note="BAM five-bar at its target card (sorting_row_cell_agent s17: 7 arms, 39.75 picks/min, a guess); "
                  "not built for this row"),),
        note="one of the row's pick stations (s17 has 7); belt 0.6 m at 0.5 m/s")


# WHY written out: the target deployment (Zach, same note: "all the way up to our target of the north shore transfer
# station deployment"). Site data: bam_facility_model r0/sites.py (North Shore, 123,170 t garbage in 2024). Children
# whose hardware is not chosen say so in `note`; nothing is invented.
def slotted_node(deployment_id: str, model_name: str, label: str = "", slot: str = "", unit: str | None = None,
                 note: str = "") -> Node:
    """A deployment's composition: from its slots when Deployment DB lists any (each slot's installed unit, by its
    child deployment, else an empty slot), else from its model's default children."""
    from . import links

    slots = links.slots_of(deployment_id)
    if not slots:
        node = default_node(deployment_id, model_name, label)
        return Node(node.id, node.model, label, node.children, note, slot, unit)
    children = []
    for s in slots:
        install = links.unit_in(deployment_id, s.name)
        if install is None:
            children.append(Node(f"{deployment_id}/{s.name}", s.model, s.name, (), f"empty slot: {s.note}", s.name))
            continue
        child_id = install.deployment or f"{deployment_id}/{s.name}"
        children.append(slotted_node(child_id, s.model, s.name, s.name, install.unit,
                                     f"unit {install.unit} since {install.installed_at[:10]} ({s.note})"))
    return Node(deployment_id, model_name, label, tuple(children), note, slot, unit)


NS = "north_shore_transfer_station"

# WHAT IS ASSUMED for North Shore, each pick one edit (roadmap coordinator, 2026-12-11, North Shore M1 in sim): nothing
# here is bought or provisioned. Each entry is a default pick of a real catalog part (its robotparts id, sourced from the
# maker's page), so the facility twin has a device of record to answer C1 / L1 in SIM; its receipts say "candidate
# model, assumed, not bought" on every row. Change the part (and the identity fields) here and the twin follows
# (driver_moteus tools/north_shore_acceptance.py reads this dict from this file at robot_skills' committed HEAD).
# A dict literal on purpose: it is read with ast.literal_eval, never imported, by drivers outside this package.
NORTH_SHORE_ASSUMED = {
    "sorting_line/sorting_row": {
        "device": "row_computer", "kind": "computer", "part": "beelink-mini-pc-unidentified",
        "hostname": "north-shore-sorting-row",
        "assumption": "assumed: same mini PC class as the pilot cell (cell-3lf70284, robotparts boms/pilot-cell.toml "
                      "beelink-mini-pc-unidentified); not provisioned, so its hostname is a placeholder; change here",
    },
    "sorting_line/staircase_up": {
        "device": "lift", "kind": "lift", "part": "pflow-m-series", "manufacturer": "PFlow", "model": "M Series",
        "assumption": "candidate model, assumed, not bought: PFlow M Series 2-post mechanical VRC (10,000 lb, carriage "
                      "to 12 x 10 ft, 25 ft/min standard, 400 ft/min option; pflow.com m-series page, read 2026-12-11) "
                      "carries s16's 3 m3 deck at 100 ft/min, 20 t/h in 17-33 trips an hour; change here",
    },
    "sorting_line/baler": {
        "device": "baler", "kind": "baler", "part": "harmony-hm-2r185", "manufacturer": "Harmony", "model": "HM-2R185",
        "assumption": "candidate model, assumed, not bought: Harmony HM-2R185 two-ram horizontal baler, automatic wire "
                      "tie (PET 2.5, HDPE 3.4, Al cans 2.9, tin cans 5.5 US t/h; harmony1.com page, read 2026-12-11): "
                      "covers the rigid plastics + metals stream, NOT film too (about 120-140 % with film); change here",
    },
}

NORTH_SHORE = Node(NS, "transfer_station", "", (
    Node(f"{NS}/sorting_line", "sorting_line", "sorting_line", (
        Node(f"{NS}/sorting_line/staircase_up", "staircase_cell", "staircase_up",
             note="staircase_cell_agent's best on paper: s16, one VRC lift with a conveyor deck at 100 ft/min; not bought. "
                  + NORTH_SHORE_ASSUMED["sorting_line/staircase_up"]["assumption"]),
        Node(f"{NS}/sorting_line/sorting_row", "sorting_row_cell", "sorting_row",
             (_row_station(f"{NS}/sorting_line/sorting_row"),),
             note="sorting_row_cell_agent's best on paper: s17 (7 BAM five-bars + a hand line), 121.9 CAD/t of feed. Row "
                  "computer " + NORTH_SHORE_ASSUMED["sorting_line/sorting_row"]["assumption"]),
        Node(f"{NS}/sorting_line/baler", "baler_cell", "baler",
             note="no track yet; baler not chosen. " + NORTH_SHORE_ASSUMED["sorting_line/baler"]["assumption"]),
    ), note="planned: presort -> staircase -> sorting row -> baler; layout from the Machine Cell Agent, not fixed"),
), note="Metro Vancouver North Shore Recycling and Waste Centre (planned deployment, mock only)")

# The pilot cell's arm is a Deployment DB record of its own (bam-fb-arm, part_of the pilot), so its stored result is
# read from there.
PILOT = "bam_fb_pilot_nov_28_2026"
PILOT_NODE = Node(PILOT, "pick_cell", "", (
    Node(f"{PILOT}/station", "station", "station", (
        Node("bam-fb-arm", "arm", "arm", (Node("bam-fb-arm/servo", "servo", "servo", note="each joint's moteus"),),
             note="Deployment DB bam-fb-arm (part_of the pilot)"),),
        note="the pilot's one pick point"),
), note="the BAM FB pilot cell (pick_cell)")

COMPOSITIONS: dict[str, Node] = {NS: NORTH_SHORE, PILOT: PILOT_NODE}

# Deployment DB rows whose model is typed (its Overlay carries only the rung).
DEPLOYMENT_MODELS = {"one-dof-test-rack": "pendulum_rack", PILOT: "pick_cell", "ur5e-belt-cell": "pick_cell", "ur5e-belt-cell-moved": "pick_cell",
                     "ur5e-belt-cell-out-of-reach": "pick_cell", "ur5e-belt-cell-sunk": "pick_cell",
                     NS: "transfer_station"}


@dataclass(frozen=True)
class Planned:
    """One gate as a deployment's acceptance test sees it."""

    gate: Gate
    id: str  # prefixed with the labels down to its owner ("servo.S4")
    subject: str  # the deployment it is about
    run: str  # "tree" (ticked in this run) or "stored" (read from the stored result of `source`)
    source: str = ""  # stored: the child deployment whose latest.json holds it
    source_id: str = ""  # stored: its id inside that file
    slot: str = ""  # stored through a slot: the slot of the parent `slot_parent` it was read through
    slot_parent: str = ""


def plan(node: Node) -> list[Planned]:
    """Every gate of `node`'s acceptance test, children's first, then its own.

    Inside a child: its `in_place` gates (own and, recursively, those of its in-place descendants) run in this tree;
    everything else is read from the child's stored result."""
    out: list[Planned] = []
    for child in node.children:
        for item in plan(child):
            prefixed = f"{child.label}.{item.id}"
            empty = bool(child.slot) and child.unit is None  # an empty slot runs nothing: every gate reads not_run
            if item.run == "tree" and item.gate.placement == "in_place" and not empty:
                out.append(Planned(item.gate, prefixed, item.subject, "tree"))
            else:  # the child's isolated gates, and what the child itself read from below: its own file carries both
                out.append(Planned(item.gate, prefixed, item.subject, "stored", child.id, item.id,
                                   child.slot, node.id if child.slot else ""))
    for gate in gates_of(node.model):
        out.append(Planned(gate, gate.id, node.id, "tree"))
    return out


def ordered(planned: list[Planned]) -> list[Planned]:
    """Stage order (identity first); within a stage, most likely to fail per second first (p_fail / budget_s).

    WHY (test prioritisation: fail fast): a red stage stops the run, so the gate most likely to stop it should cost
    the least time before it does. Ties keep children before own gates."""
    return sorted(planned, key=lambda p: (G.STAGES.index(p.gate.stage), -p.gate.p_fail / p.gate.budget_s))


def walk(node: Node):
    yield node
    for child in node.children:
        yield from walk(child)


__all__ = ["BASE_MODEL", "COMPOSITIONS", "Child", "DEPLOYMENT_MODELS", "MODELS", "ModelType", "NORTH_SHORE", "NORTH_SHORE_ASSUMED", "Node",
           "PILOT_NODE", "Planned", "default_node", "slotted_node", "gates_of", "model", "ordered", "plan", "walk"]
