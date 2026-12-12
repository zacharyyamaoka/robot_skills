"""Build reports/acceptance-tests-<date>.html: the Deployment Acceptance Tests, verdict first.

    env -u VIRTUAL_ENV uv run --directory /home/bam/bam_ws/src/core/robot_skills python docs/build_acceptance_report.py

Reads the gate data, regenerates nothing it does not show, re-runs the fault injection in a temporary results folder
(so the saved results under ~/.local/share/robot_acceptance are only read), inlines the tree SVGs from
reports/media/acceptance/ (render them with `python3 -m robot_behaviour_tree svg`), and writes one self-contained page.
"""

from __future__ import annotations

import html
import json
import os
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path

from robot_skills.tasks.acceptance import gates as G
from robot_skills.tasks.acceptance.models import MODELS, NORTH_SHORE, PILOT_NODE, default_node, gates_of, plan, walk
from robot_skills.tasks.acceptance.result import load_latest, root
from robot_skills.tasks.acceptance import links
from robot_skills.tasks.acceptance.run import resolve, run_acceptance_test
from robot_skills.tasks.acceptance.tree import tree_gates, tree_id

REPO = Path(__file__).resolve().parents[1]
MEDIA = REPO / "reports" / "media" / "acceptance"
SAVED = ["can16-bench-rotor", "pendulum_can11", "one-dof-test-rack", "bam-fb-arm", "fivebar-bench",
         "bam_fb_pilot_nov_28_2026", "north_shore_transfer_station"]
E = html.escape


def sha(repo: Path) -> str:
    return subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()


def hours(seconds: float) -> str:
    if seconds < 3600:
        return f"{seconds / 60:.0f} min" if seconds >= 60 else f"{seconds:.0f} s"
    return f"{seconds / 3600:.1f} h" if seconds < 72 * 3600 else f"{seconds / 86400:.1f} d"


def injection_matrix() -> dict[str, list[tuple[str, str, bool]]]:
    """{model: [(gate id, stage, caught)]}: inject each tree gate's fault in mock; caught = that gate red, verdict red,
    later stages not run, and the next clean run green again."""
    out: dict[str, list[tuple[str, str, bool]]] = {}
    with tempfile.TemporaryDirectory() as tmp:
        saved_env = os.environ.get("ROBOT_ACCEPTANCE")
        os.environ["ROBOT_ACCEPTANCE"] = tmp
        try:
            for name in MODELS:
                node = default_node(name, name)
                for child in list(walk(node))[:0:-1]:
                    run_acceptance_test(child)
                rows = []
                for item in tree_gates(node):
                    result = run_acceptance_test(node, inject=[item.id], save=False)
                    again = run_acceptance_test(node, save=False, accepted_by="report")
                    stage = G.STAGES.index(item.gate.stage)
                    later = [g for g in result.gates if G.STAGES.index(g.stage) > stage and "from" not in g.evidence
                             and not g.evidence.get("reason", "").startswith("isolated")]
                    caught = (result.gate(item.id).status == "fail" and result.verdict == "red"
                              and all(g.status == "not_run" for g in later) and again.verdict == "green")
                    rows.append((item.id, item.gate.stage, caught))
                out[name] = rows
        finally:
            if saved_env is None:
                os.environ.pop("ROBOT_ACCEPTANCE", None)
            else:
                os.environ["ROBOT_ACCEPTANCE"] = saved_env
    return out


def badge(verdict: str) -> str:
    return f'<span class="b {E(verdict)}">{E(verdict)}</span>'


def ladder_svg() -> str:
    """The ladder (bottom to top) with what nests in what, and the typed models under each rung."""
    rungs = list(G.RUNGS)
    w, step = 940, 118
    parts = [f'<svg viewBox="0 0 {w} 400" width="100%" role="img" aria-label="Deployment ladder and nesting">',
             '<defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
             'orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="var(--muted)"/></marker></defs>']
    x = {r: 20 + i * (step + 14) for i, r in enumerate(rungs)}
    top = 160  # the rung boxes; nesting arcs above them, typed models below
    edges = sorted({(MODELS[c.model].rung, m.rung) for m in MODELS.values() for c in m.children},
                   key=lambda e: (rungs.index(e[1]) - rungs.index(e[0]), rungs.index(e[0])))
    for k, (child, parent) in enumerate(edges):
        x1, x2 = x[child] + step / 2 + 8, x[parent] + step / 2 - 8
        y = top - 18 - 20 * k
        parts.append(f'<path d="M{x1},{top} V{y} H{x2} V{top - 2}" fill="none" stroke="var(--muted)" '
                     f'marker-end="url(#ar)"/><text x="{(x1 + x2) / 2}" y="{y - 4}" text-anchor="middle" '
                     f'font-size="11" fill="var(--muted)">{child} in {parent}</text>')
    for r in rungs:
        parts.append(f'<rect x="{x[r]}" y="{top}" width="{step}" height="44" rx="6" fill="var(--card)" stroke="var(--ink)"/>'
                     f'<text x="{x[r] + step / 2}" y="{top + 27}" text-anchor="middle" font-weight="700">{r}</text>')
        typed = [m for m in MODELS.values() if m.rung == r and m.base]
        for j, m in enumerate(typed):
            y = top + 62 + j * 38
            parts.append(f'<rect x="{x[r]}" y="{y}" width="{step}" height="30" rx="5" fill="var(--typed)" '
                         f'stroke="var(--typedb)"/><text x="{x[r] + step / 2}" y="{y + 19}" text-anchor="middle" '
                         f'font-size="11.5">{m.name}</text>')
    parts.append(f'<text x="20" y="392" font-size="12" fill="var(--muted)">bottom of the ladder → top. Typed models '
                 f'(second key under the rung) below each rung; arrows: what nests in what (lines also nest in lines).</text>')
    parts.append("</svg>")
    return "".join(parts)


def composition_tree(node, results_root_override=None) -> str:
    """The verdict tree of a saved composition, each node with its own saved latest.json."""
    def one(n, depth):
        saved = load_latest(n.id)
        verdict = badge(saved.verdict) if saved else badge("never run")
        counts = (f'{saved.counts["pass"]}/{sum(saved.counts.values())} pass · {hours(saved.budget_s)} tree budget · '
                  f'mode {saved.mode}') if saved else ""
        note = f' <span class=m>— {E(n.note)}</span>' if n.note else ""
        row = (f'<li><code>{E(n.id)}</code> <b>{E(n.model)}</b> ({E(n.rung)}) {verdict} '
               f'<span class=m>{counts}</span>{note}')
        kids = "".join(one(c, depth + 1) for c in n.children)
        return row + (f"<ul>{kids}</ul>" if kids else "") + "</li>"
    return f'<ul class="tree">{one(node, 0)}</ul>'


def links_svg() -> str:
    """slot -> unit -> evidence, drawn for the rack's CAN 11 slot."""
    return """<svg viewBox="0 0 940 250" width="100%" role="img" aria-label="slot, unit, evidence">
<defs><marker id="la" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">
<path d="M0,0 L10,5 L0,10 z" fill="var(--muted)"/></marker></defs>
<rect x="10" y="20" width="290" height="96" rx="8" fill="var(--card)" stroke="var(--ink)"/>
<text x="24" y="44" font-weight="700">slot (functional location)</text>
<text x="24" y="66" font-size="12.5">one-dof-test-rack : shoulder_pendulum</text>
<text x="24" y="86" font-size="12" fill="var(--muted)">sticky; on the parent; CAN 11, 272813EF</text>
<text x="24" y="104" font-size="12" fill="var(--muted)">links.py SLOTS · install since 2026-11-15 →</text>
<rect x="325" y="20" width="290" height="96" rx="8" fill="var(--typed)" stroke="var(--typedb)"/>
<text x="337" y="44" font-weight="700">unit (equipment)</text>
<text x="337" y="66" font-size="12.5">moteus:e68d08fb</text>
<text x="337" y="86" font-size="12" fill="var(--muted)">board uuid stands in until an asset tag</text>
<text x="337" y="104" font-size="12" fill="var(--muted)">context: pendulum_can11 · newest result →</text>
<rect x="640" y="20" width="290" height="96" rx="8" fill="var(--green)" stroke="var(--greenb)"/>
<text x="652" y="44" font-weight="700">evidence (by serial)</text>
<text x="652" y="66" font-size="12.5">pendulum_can11/latest.json</text>
<text x="652" y="86" font-size="12" fill="var(--muted)">unit.serial = moteus:e68d08fb</text>
<text x="652" y="104" font-size="12" fill="var(--muted)">the bench run: a temporary deployment</text>
<path d="M300,68 H323" stroke="var(--muted)" marker-end="url(#la)"/>

<path d="M615,68 H638" stroke="var(--muted)" marker-end="url(#la)"/>

<text x="10" y="150" font-weight="700">How the rack reads a pendulum gate</text>
<text x="10" y="172" font-size="13">isolated + survives install (gravity torque, thermal burst)  →  carried: pass, with from, from_stamp, serial, installed_at</text>
<text x="10" y="192" font-size="13">isolated, measured before this install, does not survive (P6 twin fidelity on the station)  →  stale: amber</text>
<text x="10" y="212" font-size="13">another unit in the slot, or an empty slot  →  not_run (a swapped-in unit never inherits its predecessor's green)</text>
<text x="10" y="232" font-size="13">in place (S1-S5, P1-P5)  →  re-run inside the rack; installs.jsonl is append-only (removal = a new row)</text>
</svg>"""


def links_section() -> str:
    rack = load_latest("one-dof-test-rack")
    rows = []
    for s in links.slots_of("one-dof-test-rack"):
        install = links.unit_in("one-dof-test-rack", s.name)
        child = load_latest(install.deployment) if install and install.deployment else None
        rows.append(f'<tr><td><code>{E(s.name)}</code></td><td>{E(s.model)}</td>'
                    f'<td>{"<code>" + E(install.unit) + "</code> since " + E(install.installed_at[:10]) if install else "<i>empty</i>"}</td>'
                    f'<td>{"<code>" + E(install.deployment or "") + "</code> " + badge(child.verdict) if child else ""}</td>'
                    f'<td class=m>{E(s.note)}</td></tr>')
    carried = ""
    if rack:
        shown = [g for g in rack.gates if g.id.startswith("shoulder_pendulum.") and "serial" in g.evidence][:6]
        carried = "".join(
            f'<tr><td><code>{E(g.id)}</code></td><td>{badge("green" if g.status == "pass" and not g.stale else "amber")} '
            f'{E(g.status)}{" · stale" if g.stale else ""}</td><td><code>{E(g.evidence.get("serial", ""))}</code></td>'
            f'<td><code>{E(g.evidence.get("from", ""))}</code> @ {E(g.evidence.get("from_stamp", ""))}</td>'
            f'<td class=m>{E(g.evidence.get("carried", ""))}</td></tr>' for g in shown)
    rack_line = (f"one-dof-test-rack {badge(rack.verdict)} <span class=m>{E(rack.verdict_reason or '')}</span>"
                 if rack else "one-dof-test-rack: not saved")
    return f"""<h2>Linked deployments: slots, units, evidence by serial</h2>
<p class=v><b>A bench result now counts inside the bigger deployment only while that same unit sits in the slot.</b>
The rack reads pendulum_can11's isolated gates through its <code>shoulder_pendulum</code> slot by the unit's serial
(<code>moteus:e68d08fb</code>, the board uuid standing in until a BAM asset tag), with the source stamp and serial in
each gate's evidence. Proposal 3 of zach_brain "Linked Deployments — Five Proposals ... (2026-11-30)".</p>
<div class="fig diagram">{links_svg()}</div>
<h3>The rack's slots (Deployment DB <code>links.py</code> + <code>installs.jsonl</code>)</h3>
<table><tr><th>slot</th><th>fits</th><th>unit installed</th><th>deployment</th><th>note</th></tr>{''.join(rows)}</table>
<h3>Demo (mock): bench, then rack</h3>
<pre>python -m robot_skills.tasks.acceptance run pendulum_can11 --rung pendulum --with-children   # the bench
python -m robot_skills.tasks.acceptance run one-dof-test-rack                                # reads it by serial</pre>
<p>{rack_line}. Five of its six slots have no unit on record, so their gates read not_run, never pass.</p>
<table><tr><th>rack gate</th><th>status</th><th>serial</th><th>from @ stamp</th><th>carried because</th></tr>{carried}</table>
<p class=m>Tests: carried with stamp and serial; a swapped unit reads not_run; installed after the bench, only
install-proof gates carry (P6 goes stale); an empty slot passes nothing.</p>"""


def gate_table(name: str) -> str:
    items = sorted(plan(default_node(name, name)), key=lambda p: G.STAGES.index(p.gate.stage))
    rows = []
    for p in items:
        g = p.gate
        check = E(g.check) if g.check else '<span class="none">none yet → not_run on a robot</span>'
        own = "" if "." in p.id else " own"
        rows.append(
            f'<tr class="{own.strip()}"><td>{g.stage}</td><td><code>{E(p.id)}</code></td><td>{E(g.title)}'
            f'{" <i>(when " + E(g.when) + ")</i>" if g.when else ""}</td><td>{E(g.target)}</td>'
            f'<td class="p {g.provenance.replace(" ", "_")}">{g.provenance}</td><td>{"FAT · isolated" if g.placement == "isolated" else "SAT · in place"}'
            f'{"<br><span class=m>read from child</span>" if p.run == "stored" else ""}</td><td>{g.witness}</td>'
            f'<td>{g.scope}</td><td class=n>{hours(g.budget_s)}</td><td class=m>{check}</td></tr>')
    head = ("<tr><th>stage</th><th>gate</th><th>title</th><th>target</th><th>provenance</th><th>placement</th>"
            "<th>witness</th><th>scope</th><th>budget</th><th>check (the real symbol)</th></tr>")
    return f"<table class=gates>{head}{''.join(rows)}</table>"


def build() -> str:
    matrix = injection_matrix()
    injected = sum(len(v) for v in matrix.values())
    caught = sum(c for v in matrix.values() for _, _, c in v)
    score = 100.0 * caught / injected
    saved = {d: load_latest(d) for d in SAVED}
    no_check = sorted({(g.model, g.id, g.title) for g in G.ALL if not g.check})
    humans = [g for g in G.ALL if g.witness == "human"]

    budget_rows = []
    for name, m in MODELS.items():
        node = default_node(name, name)
        tg = tree_gates(node)
        allg = plan(node)
        budget_rows.append(
            f'<tr><td>{m.rung}</td><td><b>{name}</b>{" <span class=m>extends " + m.base + "</span>" if m.base else ""}'
            f'</td><td class=n>{len(gates_of(name))}</td><td class=n>{len(allg)}</td><td class=n>{len(tg)}</td>'
            f'<td class=n>{hours(sum(p.gate.budget_s for p in tg))}</td>'
            f'<td class=n>{sum(1 for p in allg if p.gate.witness == "human")}</td>'
            f'<td class=n>{sum(1 for p in allg if not p.gate.check)}</td></tr>')

    saved_rows = []
    for d, r in saved.items():
        if r is None:
            saved_rows.append(f"<tr><td><code>{d}</code></td><td colspan=6>not saved</td></tr>")
            continue
        saved_rows.append(
            f'<tr><td><code>{E(d)}</code></td><td>{E(r.model or r.rung)}</td><td>{badge(r.verdict)}</td>'
            f'<td>{r.mode}</td><td class=n>{r.counts["pass"]}/{sum(r.counts.values())}</td>'
            f'<td class=n>{hours(r.duration_s)}</td><td>{E(r.verdict_reason or "")}</td>'
            f'<td class=m><code>{E(str(root() / d / "latest.json"))}</code></td></tr>')

    matrix_html = []
    for name, rows in matrix.items():
        cells = "".join(f'<span class="cell {"ok" if c else "bad"}" title="{E(gid)} ({st}): '
                        f'{"caught" if c else "MISSED"}">{E(gid.split(".")[-1])}</span>' for gid, st, c in rows)
        got = sum(c for _, _, c in rows)
        matrix_html.append(f'<tr><td><b>{name}</b></td><td class=n>{got}/{len(rows)}</td><td>{cells}</td></tr>')

    trees = []
    for name in MODELS:
        tid = tree_id(name)
        svg_path = MEDIA / f"{tid}.svg"
        svg = svg_path.read_text() if svg_path.exists() else f"<p>missing {svg_path}</p>"
        trees.append(f'<details{" open" if name == "pendulum" else ""}><summary><b>{tid}</b> '
                     f'<span class=m>robot_bt/subtrees/acceptance/{tid}.xml · {len(tree_gates(default_node(name, name)))} '
                     f'gates ticked</span></summary><div class="fig tree-svg">{svg}</div></details>')

    tables = "".join(
        f'<details{" open" if name == "pendulum" else ""}><summary><b>{name}</b> <span class=m>({MODELS[name].rung}'
        f'{", extends " + MODELS[name].base if MODELS[name].base else ""}) — {E(MODELS[name].description)}</span>'
        f'</summary>{gate_table(name)}</details>' for name in MODELS)

    pendulum = saved["pendulum_can11"]
    ns = saved["north_shore_transfer_station"]
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Deployment Acceptance Tests</title>
<style>
:root{{--bg:#fff;--ink:#1f1f1f;--muted:#666;--line:#ddd;--code:#f5f5f2;--card:#f7f7f4;--typed:#eef3fb;--typedb:#7a9ad0;
--green:#e6f4e6;--greenb:#2e8b2e;--amber:#fff3dc;--amberb:#c98a00;--red:#fde8e8;--redb:#c33;--none:#a33}}
@media (prefers-color-scheme:dark){{:root:not([data-theme="light"]){{--bg:#18181a;--ink:#e8e8e8;--muted:#a8a8a8;
--line:#333;--code:#242426;--card:#232325;--typed:#1d2738;--typedb:#6a8ac0;--green:#1b2d1b;--greenb:#5fbf5f;
--amber:#2f2614;--amberb:#d9a030;--red:#341b1b;--redb:#e06060;--none:#e08080}}}}
:root[data-theme="dark"]{{--bg:#18181a;--ink:#e8e8e8;--muted:#a8a8a8;--line:#333;--code:#242426;--card:#232325;
--typed:#1d2738;--typedb:#6a8ac0;--green:#1b2d1b;--greenb:#5fbf5f;--amber:#2f2614;--amberb:#d9a030;--red:#341b1b;
--redb:#e06060;--none:#e08080}}
body{{font:15px/1.55 system-ui,sans-serif;max-width:1100px;margin:2em auto;padding:0 16px;color:var(--ink);background:var(--bg)}}
h1{{font-size:1.6em;margin-bottom:.2em}} h2{{margin-top:2em;border-bottom:1px solid var(--line);padding-bottom:.2em}}
.v{{background:var(--green);border-left:4px solid var(--greenb);padding:10px 14px}}
.w{{background:var(--amber);border-left:4px solid var(--amberb);padding:10px 14px}}
code{{background:var(--code);padding:1px 4px;border-radius:3px;font-size:.9em}}
pre{{background:var(--code);padding:10px;overflow-x:auto;font-size:13px}}
table{{border-collapse:collapse;width:100%;font-size:13.5px;display:block;overflow-x:auto}}
th,td{{border-top:1px solid var(--line);padding:5px 7px;text-align:left;vertical-align:top}} th{{font-weight:600}}
td.n{{text-align:right;white-space:nowrap}} .m{{color:var(--muted);font-size:12.5px}} .none{{color:var(--none)}}
tr.own td:nth-child(2) code{{font-weight:700}}
.b{{display:inline-block;padding:0 8px;border-radius:10px;font-size:12.5px;font-weight:600;border:1px solid}}
.b.green{{background:var(--green);border-color:var(--greenb)}} .b.amber{{background:var(--amber);border-color:var(--amberb)}}
.b.red{{background:var(--red);border-color:var(--redb)}} .b.never{{border-color:var(--muted)}}
.fig{{overflow-x:auto;border:1px solid var(--line);border-radius:6px;padding:8px;margin:.6em 0}}
.diagram svg text{{fill:var(--ink);font-family:system-ui,sans-serif;font-size:13px}}
.tree-svg{{background:#fff;max-height:720px;overflow:auto}} .tree-svg svg{{width:1600px;height:auto}}
table.gates td:nth-child(3){{min-width:200px}} table.gates td:nth-child(4){{min-width:220px}} table.gates td:last-child{{min-width:260px}}
.cell{{display:inline-block;min-width:30px;margin:1px;padding:0 3px;font-size:11px;text-align:center;border-radius:3px}}
.cell.ok{{background:var(--green);border:1px solid var(--greenb)}} .cell.bad{{background:var(--red);border:1px solid var(--redb)}}
ul.tree{{list-style:none;padding-left:0}} ul.tree ul{{list-style:none;border-left:1px dashed var(--line);margin-left:10px;padding-left:16px}}
details{{margin:.4em 0}} summary{{cursor:pointer}}
.p.proposed{{color:var(--amberb)}} .p.standard{{color:var(--typedb)}}
</style></head><body>
<h1>Deployment Acceptance Tests</h1>
<p class=m>2026-11-30 · robot_skills <code>tasks/acceptance/</code> @ {sha(REPO)} · robot_bt @ {sha(Path("/home/bam/robot_behaviour_tree"))} ·
result contract <code>robot_acceptance/1</code> (+ optional model, unit, accepted_by, verdict_reason, measurements, stale)</p>

<p class=v><b>Every rung of the ladder, servo to facility, now has gates, a generated behaviour tree and
<code>run_acceptance_test(deployment)</code>; the tree catches {caught}/{injected} injected faults ({score:.0f} %).</b>
The ladder deployments, the rack and the North Shore target are saved in mock: pendulum_can11 {badge(pendulum.verdict) if pendulum else "?"},
North Shore {badge(ns.verdict) if ns else "?"} (every gate passes in mock, but no one has signed: a facility needs
<code>accepted_by</code>).</p>
<p class=w><b>Mock means the tree was checked, not the robot.</b> A mock run ticks the generated tree on robot_bt's
simulated clock with every gate standing in as a pass (unless injected). It proves the order, the stage stops, the
fault injection and the time budget. On hardware, <b>{len(no_check)} of {len(G.ALL)} gates have no real check yet</b> and
report <code>not_run</code> (never pass), so a real run stops at the first stage holding one: the servo's S2 (config
diff) stops every real run at identity today.</p>

<h2>Saved results (Deployment DB reads these)</h2>
<table><tr><th>deployment</th><th>model</th><th>verdict</th><th>mode</th><th>pass</th><th>mock time</th><th>why not green</th><th>file</th></tr>
{''.join(saved_rows)}</table>
<p class=m>pendulum_can11 was also run once with <code>--inject P4</code> (red, 5 later gates not_run, kept in its
history); its last run, the honest one, is <code>latest.json</code>. Re-run one:
<code>env -u VIRTUAL_ENV uv run --directory /home/bam/bam_ws/src/core/robot_skills python -m robot_skills.tasks.acceptance run pendulum_can11 --rung pendulum --with-children</code></p>

<h2>The ladder and what nests in what</h2>
<div class="fig diagram">{ladder_svg()}</div>
<p>A rung's acceptance = its children's + its own. A child's <b>in-place</b> gates (SAT) re-run inside the bigger
assembly, prefixed with the child's label (<code>servo.S4</code>); its <b>isolated</b> gates (FAT) are read from the
child's own <code>latest.json</code> (not_run if there is none; amber when older than the gate's
<code>valid_for_s</code>).</p>
<h3>The target: north_shore_transfer_station, down to the servos</h3>
{composition_tree(NORTH_SHORE)}
<h3>The pilot cell (its slots)</h3>
{composition_tree(resolve("bam_fb_pilot_nov_28_2026"))}

{links_section()}

<h2>Time budget and gate counts per model</h2>
<table><tr><th>rung</th><th>model</th><th>own gates</th><th>all (with children)</th><th>in its tree</th>
<th>tree budget</th><th>human</th><th>no check yet</th></tr>{''.join(budget_rows)}</table>
<p class=m>The tree budget is what one run may take: own gates plus every descendant's in-place gates. Isolated child
gates cost nothing here (already run on the child). The facility's is long on purpose: a 30-day reliability window and
a 5-day throughput test (energy-from-waste contract practice), not a 72 h run-off.</p>

<h2>Does it catch errors? Fault injection</h2>
<p>Every gate the tree ticks, in every model, injected once (mock): caught = that gate fails, the verdict goes red,
every later stage is <code>not_run</code>, <b>and</b> the next clean run is green again (steady state restored).
Mutation score (HASS proof-of-screen): <b>{caught}/{injected} = {score:.1f} %</b>. Hand mutation: making
<code>IsStageGreen</code> always succeed drops it to 16/263 (6.1 %) and turns two tests red.</p>
<table><tr><th>model</th><th>caught</th><th>gates (hover for id)</th></tr>{''.join(matrix_html)}</table>

<h2>The trees</h2>
<p class=m>Generated from the gate data (a test pins the committed XML to the generator). Stages run cheap first; within a
stage the gate most likely to fail per second goes first; each gate is <code>ForceSuccess(RunGate)</code>, each stage ends
with <code>IsStageGreen</code>; bringup starts with <code>SubTree PreflightCheck</code>.</p>
{''.join(trees)}

<h2>Gates per model</h2>
<p class=m>Bold ids are the model's own; prefixed ids come from children. Provenance: his (his words), his code,
standard (cited standard or contract practice), proposed (Zach to confirm). FAT = isolated, SAT = in place.</p>
{tables}

<h2>What is not real yet</h2>
<ul>
<li><b>Everything saved is mock.</b> No gate has been run on a robot through this tree. A driver needs
<code>run_gate(gate_id) → {{"status", "evidence", "measurements"}}</code>; none exists yet.</li>
<li><b>{len(no_check)} gates name no existing check</b> (not_run on hardware):
{", ".join(f"{E(m)}.{E(i)}" for m, i, _ in no_check)}.</li>
<li><b>{len(humans)} gates need a person</b> (E-stops, interlocks, sign-offs): {", ".join(f"{E(g.model)}.{E(g.id)}" for g in humans)}.</li>
<li>Targets marked <i>proposed</i> are an agent's numbers; staircase/sorting-row targets are those boxes' paper rulers.</li>
<li>The two CAN 11 hanging-zero files (pendulum_can11 and the rack's station frames) are <b>not merged</b>: they
live in bam_ws origin/main, whose local main is far behind; merging them under the unit is left.</li>
<li>North Shore's children below the line are <b>planned</b>: no baler, no VRC lift, no row arms are chosen; each node says so.</li>
<li><code>predictive</code> (does passing predict field performance) needs field data; measurements are recorded per gate for it.</li>
</ul>

<h2>Prior art folded in</h2>
<ul>
<li>FAT vs SAT (IEC 62381) = his isolated vs in place; skip-repeat: an isolated gate is never repeated in place.</li>
<li>Qualification vs acceptance (NASA SEH, GAMP): <code>Gate.scope</code>; S7, P9, A8, SC4 are qualification.</li>
<li>Requalification triggers <code>rerun_after</code>, freshness <code>valid_for_s</code> → <code>"stale"</code> (ROS diagnostic_aggregator STALE): amber, never green.</li>
<li>Measurements per gate (OpenHTF) and the unit under test (<code>unit</code>).</li>
<li>A <code>safety</code> stage (ISO 10218-2:2025, human-witnessed) between lifecycle and wear-in, arm and up.</li>
<li><code>accepted_by</code> (Google PRR style): a facility or a first install is never green without it;
<code>verdict_reason</code> says in plain words why a result is not green.</li>
<li>Bring-up checks name the Commissioning track; wear-in checks the Warm Up policy (a false pass is worse than a false fail).</li>
</ul>
</body></html>
"""


def main() -> int:
    out = REPO / "reports" / f"acceptance-tests-{date.today().isoformat()}.html"
    if len(sys.argv) > 1:
        out = Path(sys.argv[1])
    out.write_text(build())
    print(out, f"{out.stat().st_size / 1024:.0f} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
