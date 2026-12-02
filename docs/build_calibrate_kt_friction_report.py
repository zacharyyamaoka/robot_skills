"""Build reports/calibrate-kt-friction-2026-12-02.html: the calibration wizard (CalibrateAll over CalibrateKt, CalibrateFriction,
IdentifyMasses) drawn, what it recovered on the bam_fb_v2 twin against the sealed truth, the feedback share against today's constants,
the three operator paths on the simulated clock, and the commands to run it.

    python3 /home/bam/robot_skills/docs/build_calibrate_kt_friction_report.py            # from the saved results (no simulation)
    python3 /home/bam/robot_skills/docs/build_calibrate_kt_friction_report.py --run      # re-run the three scenarios first (~10 min)

`--run` plays each scenario in its own process (the twin's recordings stay small that way) under the device-free wrapper and saves
docs/calibrate_kt_friction_results.json, which the page is built from. The truth is tests/calibration_twin.py's SEALED.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TREES = ROOT / "src" / "robot_skills"
RESULTS = ROOT / "docs" / "calibrate_kt_friction_results.json"
TESTS = ROOT / "docs" / "calibrate_kt_friction_tests.json"  # the acceptance runs' outcomes, written from their logs
OUT = Path("/home/bam/robot_skills/reports/calibrate-kt-friction-2026-12-02.html")  # the main checkout's reports/, even from a worktree
SIM2REAL = Path(os.environ.get("SIM2REAL_SRC", "/home/bam/sim2real/src"))
PATHS = [ROOT / "src", ROOT / "tests", Path("/home/bam/robot_msgs/src"), Path("/home/bam/robot_bt/src"), Path("/home/bam/robot_models/src"),
         SIM2REAL, Path("/home/bam/robot_controllers/src"), Path("/home/bam/bam_ws/src/dev/bam_cad_descriptions"),
         Path("/home/bam/bam_ws/src/core/bam_robot_descriptions/src")]
TWIN_PYTHON = "/home/bam/bam_ws/src/dev/bam_rack_twin/.venv/bin/python"
NO_DEVICE = ["/usr/bin/python3", "-I", "/home/bam/arm_motion_bench/scripts/no_device_run.py", "--"]
SCENARIOS = ("answered", "never_answered", "remove_unanswered")


# ------------------------------------------------------------------------------------------------ running (one scenario per process)


def scenario_results(name: str, folder: Path) -> dict:
    """Run one scenario with the real leaves on the twin and keep what the page shows (plain data)."""
    import numpy as np
    from calibration_twin import JOINTS, SEALED, TODAY, run_wizard

    from robot_skills.skills.calibrate.run_folder import jsonable

    run = run_wizard(name, folder)
    board = run.blackboard
    operator = run.operator
    prompts = []
    for asked_s, key, prompt in operator.asked:
        answered = [entry for entry in operator.answered if entry[1] == key]
        withdrawn = [entry for entry in operator.withdrawn if entry[1] == key]
        prompts.append({"prompt": prompt, "asked_s": asked_s, "answered_s": answered[0][0] if answered else None,
                        "answer": answered[0][2] if answered else None, "withdrawn_s": withdrawn[0][0] if withdrawn else None})
    out = {"scenario": name, "status": run.statuses[-1], "ticks": len(run.statuses), "sim_s": run.cell.clock_s(), "wall_s": run.wall_s,
           "steps": board["calibration_summary"]["steps"], "prompts": prompts, "payload_unknown": board.get("payload_unknown"),
           "payload_kg_at_end": run.cell.payload_kg, "joints": list(JOINTS),
           "truth": {joint: SEALED.board(joint) for joint in JOINTS}, "today": TODAY,
           "kt_fit": board.get("kt_fit"), "kt_check": board.get("kt_check"), "kt_plan_missing": (board.get("kt_plan") or {}).get("missing"),
           "friction_fit": board.get("friction_fit"), "friction_check": board.get("friction_check"),
           "mass_parameters": board.get("mass_parameters"),
           "run_dirs": {key: board.get(key) for key in ("kt_run_dir", "friction_run_dir")}}
    if name == "answered":
        out["mutations"] = sign_flip(run)
    return jsonable(out)


def sign_flip(run) -> dict:
    """The acceptance tests' mutation: every recorded board torque negated; both checks must go red."""
    from dataclasses import replace

    import numpy as np
    from calibration_twin import TODAY

    from robot_skills.skills.system_id import friction_id, kt_scale

    def flipped(runs):
        return tuple(replace(r, states=[state.replace(effort=-np.asarray(state.effort)) for state in r.states]) for r in runs)

    board, rd = run.blackboard, run.cell.rd
    kwargs = {"plan": board["kt_plan"], "mass_kg": board["kt_fit"]["mass_kg"]}
    bare, held = flipped(board["kt_baseline_runs"]), flipped(board["kt_loaded_runs"])
    kt_fit = kt_scale.identify_kt(rd, bare, held, **kwargs)
    kt_check = kt_scale.check_kt(rd, kt_fit, bare, held, **kwargs)
    runs = flipped(board["friction_runs"])
    fr_fit = friction_id.identify_friction(rd, runs, plan=board["friction_plan"])
    fr_check = friction_id.check_friction(rd, fr_fit, runs, plan=board["friction_plan"], prior=TODAY)
    return {"kt": {"passed": kt_check["passed"], "failures": kt_check["failures"],
                   "why": {joint: drive["why"] for joint, drive in kt_fit["drives"].items() if drive["why"]}},
            "friction": {"passed": fr_check["passed"], "failures": fr_check["failures"]}}


def run_all() -> None:
    env = {**os.environ, "MUJOCO_GL": "egl", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": ":".join(map(str, PATHS))}
    env.pop("VIRTUAL_ENV", None)
    results = {}
    for name in SCENARIOS:
        target = ROOT / "docs" / f".calibrate_{name}.json"
        started = time.time()
        subprocess.run([*NO_DEVICE, TWIN_PYTHON, str(Path(__file__).resolve()), "--scenario", name, "--to", str(target)], env=env,
                       check=True)
        results[name] = json.loads(target.read_text())
        target.unlink()
        print(f"{name}: {results[name]['status']} ({time.time() - started:.0f} s)", flush=True)
    results["built_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    RESULTS.write_text(json.dumps(results, indent=1) + "\n")


# ------------------------------------------------------------------------------------------------ the page


def svg(tree: str, collapse=()) -> str:
    sys.path[:0] = [str(path) for path in PATHS[:5]]
    from robot_bt.tree_svg import render_svg

    return render_svg(TREES, tree, collapse=tuple(collapse))


def esc(value) -> str:
    return html.escape(str(value))


def pct(found, truth) -> str:
    return "–" if found is None or truth in (None, 0) else f"{100 * (found / truth - 1):+.1f} %"


def num(value, digits=3) -> str:
    return "–" if value is None else f"{value:.{digits}f}"


def kt_table(result: dict) -> str:
    rows = []
    for joint, drive in result["kt_fit"]["drives"].items():
        truth = result["truth"][joint]["kt_scale"]
        found = drive["kt_scale"]
        ok = found is not None and abs(found / truth - 1) <= 0.03
        ci = "–" if drive["ci95"] is None else f"{drive['ci95'][0]:.3f}–{drive['ci95'][1]:.3f}"
        verdict = ('<span class="ok">within 3 %</span>' if ok else
                   f'<span class="muted">not identified: {esc(drive["why"])}</span>' if found is None else '<span class="bad">off</span>')
        rows.append(f"<tr><td>{esc(joint)}</td><td>{num(found, 4)}</td><td>{ci}</td><td>{drive['rows']}</td><td>{truth:.4f}</td>"
                    f"<td>{pct(found, truth)}</td><td>{pct(1.0, truth)}</td><td>{verdict}</td></tr>")
    return ("<table><tr><th>drive</th><th>recovered</th><th>95 %</th><th>rows</th><th>truth</th><th>error</th>"
            "<th>unit prior's error</th><th></th></tr>" + "".join(rows) + "</table>")


def friction_table(result: dict) -> str:
    rows = []
    for joint, found in result["friction_fit"]["drives"].items():
        truth, today = result["truth"][joint], result["today"][joint]
        cells = [esc(joint)]
        for key, rel in (("coulomb_nm", True), ("load_coeff", False), ("static_nm", True), ("viscous_nm_s_rad", False)):
            value, target = found[key], truth[key]
            off = (f"{pct(value, target)}" if rel else f"{value - target:+.3f}")
            cells.append(f"{num(value)}<br><span class='muted'>truth {num(target)} · {off}</span>")
        cells.append(f"{num(found['plain_coulomb_nm'])}<br><span class='muted'>off {abs(found['plain_coulomb_nm'] - truth['coulomb_nm']):.3f}</span>")
        cells.append(f"{num(today['coulomb_nm'])} / {num(today['viscous_nm_s_rad'])}<br><span class='muted'>Fc {pct(today['coulomb_nm'], truth['coulomb_nm'])}</span>")
        rows.append("<tr>" + "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>")
    return ("<table><tr><th>drive</th><th>Fc0 (N·m)</th><th>Kl</th><th>static at zero load (N·m)</th><th>net viscous (N·m·s/rad)</th>"
            "<th>plain odd-in-v Coulomb</th><th>today Fc / viscous</th></tr>" + "".join(rows) + "</table>")


def share_block(result: dict) -> str:
    check = result["friction_check"]
    share = check["feedback_share"]
    width = 320
    bars = []
    for label, value, cls in (("fitted feed-forward", share["fitted"], "fit"), ("today's constants", share["today"], "today")):
        bars.append(f'<div class="bar"><span class="label">{label}</span><span class="track"><span class="fill {cls}" '
                    f'style="width:{min(1.0, value) * width:.0f}px"></span></span><b>{value:.3f}</b></div>')
    per = "".join(f"<tr><td>{esc(joint)}</td><td>{drive['held_out_speed']:.2f}</td><td>{drive['held_out_rms_nm']:.3f}</td>"
                  f"<td>{drive['today_rms_nm']:.3f}</td></tr>" for joint, drive in check["drives"].items())
    return ("".join(bars) + "<table><tr><th>drive</th><th>held-out speed (rad/s)</th><th>fitted RMS error (N·m)</th>"
            "<th>today's RMS error (N·m)</th></tr>" + per + "</table>")


def operator_block(results: dict) -> str:
    out = []
    for name in SCENARIOS:
        result = results[name]
        steps = "".join(f"<li><b>{esc(step['step'])}</b>: {outcome_badge(step['outcome'])}</li>" for step in result["steps"])
        prompts = []
        for prompt in result["prompts"]:
            if prompt["answered_s"] is not None:
                what = f"answered “{esc(prompt['answer'])}” at {prompt['answered_s']:.0f} s ({prompt['answered_s'] - prompt['asked_s']:.0f} s later)"
            elif prompt["withdrawn_s"] is not None:
                what = (f"<span class='warn'>no answer</span>, withdrawn at {prompt['withdrawn_s']:.0f} s "
                        f"({prompt['withdrawn_s'] - prompt['asked_s']:.0f} s later)")
            else:
                what = "open"
            prompts.append(f"<li>t = {prompt['asked_s']:.0f} s: “{esc(prompt['prompt'])}”: {what}</li>")
        out.append(f"<div class='card'><h3>{esc(name.replace('_', ' '))}</h3><ul>{steps}</ul><p class='muted'>Operator prompts (simulated "
                   f"clock):</p><ul>{''.join(prompts)}</ul><p class='muted'>{result['sim_s']:.0f} s simulated, {result['wall_s']:.0f} s "
                   f"wall, {result['ticks']} ticks; payload_unknown {result['payload_unknown']}, claw payload at the end "
                   f"{result['payload_kg_at_end']:.1f} kg</p></div>")
    return "<div class='cards'>" + "".join(out) + "</div>"


def tests_block() -> str:
    """The ruler's verdict per test, from docs/calibrate_kt_friction_tests.json (absent: not shown)."""
    if not TESTS.exists():
        return ""
    data = json.loads(TESTS.read_text())
    rows = "".join(f"<tr><td><code>{esc(test['name'].split('::')[-1])}</code><br><span class='muted'>{esc(test['name'].split('::')[0])}"
                   f"</span></td><td>{outcome_badge('passed' if test['passed'] else 'failed')}</td>"
                   f"<td>{esc(test.get('note', ''))}</td></tr>" for test in data["tests"])
    notes = "".join(f"<p>{note}</p>" for note in data.get("notes", ()))
    return (f"<h2>The ruler</h2><p class='muted'>{esc(data.get('summary', ''))}</p><table class='ruler'><colgroup><col style='width:38%'>"
            f"<col style='width:9%'><col></colgroup><tr><th>test</th><th></th><th>numbers</th></tr>"
            f"{rows}</table>{notes}")


def outcome_badge(outcome: str) -> str:
    cls = "ok" if outcome.startswith("passed") else "warn" if outcome.startswith("skipped") else "bad"
    return f"<span class='{cls}'>{esc(outcome)}</span>"


CSS = """
:root{--bg:#fbfbf9;--fg:#1d1d1b;--muted:#6b6b66;--line:#e2e1dc;--card:#ffffff;--ok:#1f7a3a;--warn:#9a6a00;--bad:#b3261e;--fit:#2f6db3;--today:#b9b6ad}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#161615;--fg:#ecebe6;--muted:#9c9b95;--line:#2d2d2a;--card:#1e1e1c;--ok:#5cc27a;--warn:#e0b44c;--bad:#f07a70;--fit:#6ea6ef;--today:#55534d}}
body{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;margin:0;padding:24px 16px;max-width:1100px;margin:auto}
h1{font-size:22px;margin:0 0 6px} h2{font-size:18px;margin:30px 0 8px;border-top:1px solid var(--line);padding-top:18px} h3{margin:0 0 6px;font-size:15px}
.verdict{font-size:16px;font-weight:600} .muted{color:var(--muted)} .ok{color:var(--ok);font-weight:600} .warn{color:var(--warn);font-weight:600} .bad{color:var(--bad);font-weight:600}
table{border-collapse:collapse;margin:8px 0;font-size:14px;display:block;overflow-x:auto} td,th{border-bottom:1px solid var(--line);padding:5px 10px;text-align:left;vertical-align:top}
table.ruler{display:table;width:100%;table-layout:fixed} table.ruler code{white-space:normal;overflow-wrap:anywhere}
.tree{overflow-x:auto;background:var(--card);border:1px solid var(--line);border-radius:6px;padding:8px;margin:8px 0} .tree svg{max-width:none}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px} .card{background:var(--card);border:1px solid var(--line);border-radius:6px;padding:12px}
pre,code{font:13px ui-monospace,monospace} pre{background:var(--card);border:1px solid var(--line);border-radius:6px;padding:10px;overflow-x:auto;white-space:pre}
.bar{display:flex;align-items:center;gap:10px;margin:4px 0} .bar .label{width:150px} .track{display:inline-block;width:320px;height:14px;background:var(--line);border-radius:3px}
.fill{display:block;height:14px;border-radius:3px} .fill.fit{background:var(--fit)} .fill.today{background:var(--today)}
"""


def build() -> str:
    results = json.loads(RESULTS.read_text())
    answered = results["answered"]
    kt_ok = all(abs(answered["kt_fit"]["drives"][j]["kt_scale"] / answered["truth"][j]["kt_scale"] - 1) <= 0.03
                for j in ("revolute_6", "revolute_7", "revolute_11"))
    share = answered["friction_check"]["feedback_share"]
    trees = "".join(f"<h3>{tree}</h3><div class='tree'>{svg(tree, collapse)}</div>"
                    for tree, collapse in (("CalibrateAll", ("CalibrateKt", "CalibrateFriction", "IdentifyMasses")),
                                           ("CalibrateKt", ()), ("CalibrateFriction", ())))
    mutations = answered["mutations"]
    py = ":".join(map(str, PATHS)).replace("/home/bam/robot_skills_calibrate_wt", "/home/bam/robot_skills").replace(
        "/home/bam/sim2real_calibrate_wt", "/home/bam/sim2real")
    twin_cmd = (f"/usr/bin/python3 -I /home/bam/arm_motion_bench/scripts/no_device_run.py -- env -u VIRTUAL_ENV MUJOCO_GL=egl "
                f"PYTHONPATH={py} {TWIN_PYTHON} /home/bam/robot_skills/examples/calibrate_all.py --scenario answered")
    test_cmd = (f"/usr/bin/python3 -I /home/bam/arm_motion_bench/scripts/no_device_run.py -- env -u VIRTUAL_ENV MUJOCO_GL=egl "
                f"PYTHONPATH={py} {TWIN_PYTHON} -m pytest -q -s -p no:cacheprovider /home/bam/robot_skills/tests/test_calibrate_actuators_twin.py "
                "/home/bam/robot_skills/tests/test_ask_operator.py /home/bam/robot_skills/tests/test_calibration_trees_two_engines.py")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Calibrate Kt and friction</title><style>{CSS}</style></head><body>
<h1>Calibrate Kt and friction: the Prusa-style wizard</h1>
<p class="muted">robot_skills branch <code>calibrate-kt-friction-1202</code> · sim2real branch <code>calibrate-kt-friction-1202</code> · results built {esc(results['built_utc'])} on the bam_fb_v2 twin with a sealed actuator truth · <b>not run on hardware</b></p>
<p class="verdict">CalibrateKt recovers J2 / C1 / W1's torque-constant scale {'within 3 %' if kt_ok else 'NOT within 3 %'}; CalibrateFriction recovers Fc0, the load term Kl, the static level and net viscous on J2 / C1, and its feed-forward's feedback share on held-out sweeps is {share['fitted']:.3f} against today's constants' {share['today']:.3f}. An unanswered prompt skips its step after 5 simulated minutes and the wizard runs the rest.</p>
<p>Zach, Daily Note 2026-12-02 (“# Gravity calibration”): <i>“I want a subtree for like Calibrate KT”</i>, <i>“also one for like Calibrate Friction”</i>, <i>“Plan, Execute data collection, fit”</i>, and a 5 min timeout <i>“just like prusa, it skips that and moves onto the next thing”</i>. Every routine is Fresh? → Plan → Execute → Fit → Check → Promote; Promote writes a PROPOSED result in the run folder only on a pass, never a board's config or the live description.</p>

{tests_block()}

<h2>The trees</h2>
<p class="muted">CalibrateAll records each step's outcome (passed / skipped: why / failed: why) and always moves on. The person is a part of the cell (<code>robot.operator</code>): AskOperator answers RUNNING until they reply, FAILURE “no answer in 5 min” at <code>timeout_s</code> (300 s), withdrawing the prompt.</p>
{trees}

<h2>Kt: recovered against the truth (answered run)</h2>
<p class="muted">Per drive: friction-cancelled loaded-minus-bare board torque (3 out-and-back dithers at each of 3 training poses) against 0.5 kg × the per-kg gravity column at the tool; scale = true / reported torque (sim2real.fit.known_mass). Held-out pose check: {'passed' if answered['kt_check']['passed'] else 'FAILED'}.</p>
{kt_table(answered)}

<h2>Friction: recovered against the truth and today's constants (answered run)</h2>
<p class="muted">On the board's torque (the units a feed-forward carries). Per drive: speed-ladder sweeps (0.05 / 0.12 / 0.3 rad/s each way) at the two poses that load it most differently, two-sided breakaway ramps; Fc = Fc0 + Kl·|τ| (BAM's M3, sim2real.fit.load_friction), the plain odd-in-v fit (Kl = 0) beside it, static from sim2real.fit.breakaway. W1 carries too little torque spread for Kl, so its Kl stays 0 (flagged, not fitted).</p>
{friction_table(answered)}

<h2>Feedback share on held-out sweeps</h2>
<p class="muted">RMS(effort − feed-forward) / RMS(effort) on the moving rows of each drive's held-out 0.2 rad/s sweep (sim2real.metrics.actuator.feedback_share); 0 is all feed-forward. Check: {'passed' if answered['friction_check']['passed'] else 'FAILED'}.</p>
{share_block(answered)}

<h2>The three operator paths</h2>
{operator_block(results)}

<h2>Mutations</h2>
<p>A sign flip of every recorded board torque (a motor wired backwards): the Kt check is <span class="{'bad' if not mutations['kt']['passed'] else 'ok'}">{'red' if not mutations['kt']['passed'] else 'green (WRONG)'}</span> ({esc('; '.join(mutations['kt']['failures']))}), the friction check is <span class="{'bad' if not mutations['friction']['passed'] else 'ok'}">{'red' if not mutations['friction']['passed'] else 'green (WRONG)'}</span> ({esc('; '.join(mutations['friction']['failures'])[:300])}).</p>

<h2>Run it</h2>
<p class="muted">These name the main checkouts, so they run once both <code>calibrate-kt-friction-1202</code> branches have landed; until then put <code>/home/bam/robot_skills_calibrate_wt</code> and <code>/home/bam/sim2real_calibrate_wt</code> in their place.</p>
<p>The wizard on the twin, one scenario (answered / never_answered / remove_unanswered):</p>
<pre>{esc(twin_cmd)}</pre>
<p>The acceptance tests (the ruler, frozen before the code):</p>
<pre>{esc(test_cmd)}</pre>
<p><b>Rack pendulum (CAN 11) and the arm: NOT RUN, and not wired yet.</b> The trees and leaves are cell-agnostic: a cell is a <code>CalibrationRig(robot_copy, run, operator)</code> where <code>run</code> plays a JointCommandSequence through that cell's HardwareInterface (<code>robot_msgs.control.run_sequence</code>) and <code>operator</code> is a <code>FileOperator</code> (a prompt.json a page or a phone answers) or a <code>ConsoleOperator</code>. What each cell still needs before a command exists:</p>
<p>Once a cell has that binding (a function returning the CalibrationRig and the wizard's blackboard), this is the command, the same tree on the cell's own clock (NOT RUN: no binding exists yet):</p>
<pre>{esc(twin_cmd.replace("--scenario answered", "--rig <deployment module>:calibration_rig"))}</pre>
<ul>
<li><b>Rack pendulum</b>: a CalibrationRig over <code>HardwareInterface.from_robot_description(rd, sim2real.hardware.real.RealConfig(), config=sim2real.hardware.pendulum.ROBOT_CONFIG)</code> under a rackq lease, and a pendulum description with the calibration seam (<code>tool_position</code>: where the weight clamps on the arm, <code>joint_limits().max_effort</code>, <code>mass_joint_names</code>), plus one-joint poses for <code>kt_poses</code> / <code>friction_poses</code>. That is BAM's own rig (a known mass on a pendulum).</li>
<li><b>Arm (bam_fb_v2)</b>: hardware motion goes through Robot Activity (the sole dispatcher); the wizard would be a submission whose runner hands the tree a CalibrationRig over the arm's HardwareInterface. The description seam is the twin's (this page's results). Start from slow speeds (real-arm cap ~25 %).</li>
</ul>
</body></html>
"""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true", help="re-run the three scenarios on the twin first")
    parser.add_argument("--scenario", help=argparse.SUPPRESS)
    parser.add_argument("--to", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.scenario:  # one scenario, in this (child) process
        sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
        import tempfile

        result = scenario_results(args.scenario, Path(tempfile.mkdtemp(prefix=f"calibrate-{args.scenario}-")))
        Path(args.to).write_text(json.dumps(result) + "\n")
        return 0
    if args.run:
        run_all()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(build())
    print(OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
