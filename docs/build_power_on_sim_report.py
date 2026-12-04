"""Build the PowerOn sim report: reports/power-on-sim-2026-12-03.html from the run folder (examples/power_on_sim.py).

    python3 /home/bam/robot_skills/docs/build_power_on_sim_report.py [--run <run folder>] [--out <html>]

Reads <run>/summary.json, the scenarios' tick.json / plan.json, <media>/hero.mp4 (+ .gif) and the viser screenshots in
<media>/viser/; the media stay in reports/media/power-on-sim-2026-12-03/ (gitignored) and the page links them relatively.
Verdict first (green / yellow / red per routine and its gate), then the hero video, each scenario's tick table, each
routine's error against the hidden truth, the viewers, the relaunch commands and the decision surface.
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MEDIA_NAME = "power-on-sim-2026-12-03"
MEDIA = REPO / "reports" / "media" / MEDIA_NAME
OUT = REPO / "reports" / f"{MEDIA_NAME}.html"
SEED = 7
RERUN = "/home/bam/robot_dashboards/.venv/bin/rerun"
ROUTINE_NAMES = {"home": "Homing", "hand_eye": "Hand-eye", "belt_touches": "Hand-eye belt touches",
                 "background": "Background capture", "conveyor_touch": "Conveyor probing", "conveyor_fit": "Conveyor fit (offline)"}
PROOF_NAMES = {"homing": "Joint homing", "hand_eye": "Hand-eye calibration", "background": "Background image",
               "conveyor": "Conveyor belt probing"}


def esc(value) -> str:
    return html.escape(str(value))


def fmt(value, digits=3) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def light(ok: bool | None) -> str:
    cls = {True: "green", False: "red", None: "yellow"}[ok]
    word = {True: "green", False: "red", None: "yellow"}[ok]
    return f'<span class="dot {cls}"></span><span class="sr">{word}</span>'


def commands(run: Path) -> list[tuple[str, str, str]]:
    record = json.loads((run / "deployment" / "bam_fb_v2" / "calibration" / "conveyor" / "latest.json").read_text())["record"]
    return [
        ("▶", "Rerun the whole sim", "/usr/bin/python3 -I /home/bam/arm_motion_bench/scripts/no_device_run.py -- "
         f"/home/bam/robot_skills/examples/power_on_sim.sh --seed {SEED} --out {run}"),
        ("🎞", "Open the cold plug-in recording in Rerun", f"{RERUN} {run}/cold.rrd"),
        ("🎞", "Open the moved-zero plug-in in Rerun", f"{RERUN} {run}/rehomed_moved.rrd"),
        ("🖱", "Conveyor result in viser (belt-fit V1, the newest record)",
         "env -u VIRTUAL_ENV uv run --frozen --directory /home/bam/robot_dashboards --with viser==1.1.1 --with-editable "
         "/home/bam/viser-3d-viewer python /home/bam/robot_dashboards/proposals/belt-viser-2026-12-02/launch.py v1 "
         f"--evidence {record} --port 0"),
        ("🖱", "Hand-eye result in viser (the box's single-run viewer)",
         "env -u VIRTUAL_ENV uv run --script /home/bam/.cache/power-on-sim/hand_eye_calibration_agent-76875dd/tools/"
         f"hand_eye_viser.py {run}/deployment/bam_fb_v2/calibration/hand_eye/runs/rehomed_moved --port 0"),
    ]


def scenario_section(run: Path, row: dict) -> str:
    tick = json.loads((run / "scenarios" / row["scenario"] / "tick.json").read_text())
    plan = row["plan_why"]
    items = []
    for routine in ROUTINE_NAMES:
        ran = routine in row["ran"]
        items.append(f"<tr><td>{esc(ROUTINE_NAMES[routine])}</td><td class='{'ran' if ran else 'kept'}'>"
                     f"{'ran' if ran else 'skipped'}</td><td>{esc(plan.get(routine, ''))}</td></tr>")
    leaves = []
    for r in tick["rows"]:
        verb = {"condition": {"SUCCESS": "holds → skip", "FAILURE": "does not hold → do"},
                "action": {"SUCCESS": "done", "FAILURE": "FAILED"}}[r["kind"]][r["status"]]
        where = " › ".join(p for p in r["path"].split("/")[2:-1] if p[:1].isupper())
        leaves.append(f"<tr><td class='num'>{r['t_s']:.1f}</td><td>{esc(r['node'])}</td><td>{esc(verb)}</td>"
                      f"<td class='muted'>{esc(where)}</td></tr>")
    proof = row.get("proof") or {}
    flags = []
    flags.append(f"arm moved: <b>{'yes' if row['arm_moved'] else 'no'}</b>")
    flags.append(f"camera captured: <b>{'yes' if row['camera_captured'] else 'no'}</b>")
    flags.append(f"boards: {esc(row['boot']['before'])} → {esc(row['boot']['now'])}")
    flags.append(f"zero generation {row['zero_generation']}")
    flags.append(f"sim time {row['sim_s'] / 60:.1f} min · wall {row['wall_s'] / 60:.1f} min")
    agree = row["agrees"]
    return f"""
<section class="scenario" id="s-{esc(row['scenario'])}">
  <h3>{light(agree and row['result'] == 'SUCCESS')} {esc(row['title'])} <code>{esc(row['scenario'])}</code></h3>
  <p class="muted">{' · '.join(flags)}</p>
  <p>Tree ran <b>{esc(', '.join(ROUTINE_NAMES[r] for r in row['ran']) or 'nothing')}</b>; the callable
  (<code>power_on_plan</code>) on the same records says <b>{esc(', '.join(ROUTINE_NAMES[r] for r in row['plan_runs']))}</b>;
  the scenario expected <b>{esc(', '.join(ROUTINE_NAMES[r] for r in row['expected']))}</b>.</p>
  <table class="plan"><tr><th>Routine</th><th></th><th>Why (power_on_plan's words)</th></tr>{''.join(items)}</table>
  <details><summary>Every leaf as it ran ({len(tick['rows'])} transitions)</summary>
  <table class="tick"><tr><th>sim s</th><th>Leaf</th><th>Result</th><th>Inside</th></tr>{''.join(leaves)}</table></details>
  {proof_block(proof)}
</section>"""


def proof_block(proof: dict) -> str:
    out = []
    if "homing" in proof:
        p = proof["homing"]
        rows = "".join(f"<tr><td>{esc(j)}</td><td class='num'>{v:+.4f}</td></tr>" for j, v in p["zero_error_deg"].items())
        rep = p.get("repeat") or {}
        out.append(f"""<div class="proof"><h4>{light(p['passed'])} Joint homing vs the hidden encoder offsets</h4>
        <p>{esc(p['outcome'])} from <i>{esc(p['start'])}</i> in {p['time_s']:.0f} s of sim. Worst zero error
        <b>{p['worst_deg']:.4f} deg</b> (gate {p['gate_deg']} deg, sim2real's homing ruler). Repeatability vs the folder's history:
        <b>{esc(rep.get('verdict'))}</b> ({fmt(rep.get('value_deg'))} deg; fail over 0.1 deg){'' if not p['j1_reference_shift_deg'] else
        f"; J1's reference was moved by <b>{p['j1_reference_shift_deg']:+.3f} deg</b> (hidden) — the homing cannot see it, the repeatability check does"}.</p>
        <table class="small"><tr><th>joint</th><th>zero error, deg</th></tr>{rows}</table></div>""")
    if "hand_eye" in proof:
        p = proof["hand_eye"]
        prev = p.get("previous_pose_pick_error_mm")
        out.append(f"""<div class="proof"><h4>{light(p['passed'])} Hand-eye vs the hidden truth: the pick error at the belt</h4>
        <p>Own gates: <b>{'passed' if p['passed_own_gates'] else 'failed: ' + esc('; '.join(p['reasons']))}</b>
        ({p['seen']} of {p['stops']} stops saw #20; left-out p95 {fmt(p['left_out_p95_mm'])} mm; belt felt − seen
        {', '.join(f'{v:+.2f}' for v in p['belt_felt_minus_seen_mm'])} mm).
        At the 48 belt pick places, where the camera sees the claw tip minus where the arm's model puts it:
        <b>worst {p['pick_error_at_belt_mm']['worst']:.3f} mm</b>, rms {p['pick_error_at_belt_mm']['rms']:.3f} mm (gate {p['gate_mm']} mm, the tool gate).
        Its parts: the camera vs the true camera {p['camera_error_at_belt_mm']['worst']:.2f} mm worst
        ({p['camera_position_error_mm']:.2f} mm / {p['camera_rotation_error_deg']:.3f} deg at the camera), the arm vs its model
        {p['arm_error_at_belt_mm']['worst']:.2f} mm worst (the hidden zeros{', J1 moved included' if p['world']['j1_zero_deg'] and abs(p['arm_error_at_belt_mm']['worst']) > 1 else ''}).
        {'' if not prev else
        f"The pose the folder held before this plug-in would have picked <b>{prev['worst']:.2f} mm</b> off (worst): why it was redone."}</p></div>""")
    if "background" in proof:
        p = proof["background"]
        out.append(f"""<div class="proof"><h4>{light(p['passed'])} Background map vs the true depth</h4>
        <p>Map v{p['version']}: coverage <b>{p['coverage']:.3f}</b> (builder's gate {p['min_coverage']}); over {p['pixels']} belt
        pixels map − true depth median {p['median_error_mm']:+.2f} mm, |error| p95 <b>{p['p95_abs_error_mm']:.2f} mm</b>
        (the builder's belt cluster ±{p['tolerance_mm']} mm). {esc(p['note'])}.</p></div>""")
    if "conveyor" in proof:
        p = proof["conveyor"]
        rows = []
        for r in p["table"]:
            limit = p["limits"].get(r["quantity"])
            judged = r["quantity"] in p["judged"]
            ok = None if not judged else abs(r["error"]) <= limit
            rows.append(f"<tr><td>{light(ok)} {esc(r['quantity'])}</td><td class='num'>{r['truth']:+.3f}</td>"
                        f"<td class='num'>{r['recovered']:+.3f}</td><td class='num'><b>{r['error']:+.3f}</b></td>"
                        f"<td>{esc(r['unit'])}</td><td class='num'>{'' if limit is None else limit}"
                        f"{'' if judged else ' (not observed)'}</td></tr>")
        h = p["hover"]
        out.append(f"""<div class="proof"><h4>{light(p['passed'])} Conveyor fit vs the hidden conveyor</h4>
        <p>{sum(p['touches'].values())} contacts ({esc(', '.join(f'{v} {k}' for k, v in p['touches'].items()))}); the joint
        keep-out's 2 mm hover misses by p95 <b>{h['p95_mm']:.3f} mm</b> (limit {p['hover_p95_limit_mm']} mm) over {h['points']} points.
        Limits are tests/test_calibrate_conveyor_sim.py's.</p>
        <table class="small"><tr><th>quantity</th><th>truth</th><th>fit</th><th>error</th><th></th><th>limit</th></tr>{''.join(rows)}</table></div>""")
    return "".join(out)


def verdict_rows(summary: dict) -> str:
    """Per routine: its latest proof in any scenario, and whether every scenario's decision agreed."""
    latest = {}
    for row in summary["scenarios"]:
        for routine, proof in (row.get("proof") or {}).items():
            latest.setdefault(routine, []).append((row["scenario"], proof))
    out = []
    for routine, name in PROOF_NAMES.items():
        runs = latest.get(routine, [])
        if not runs:
            out.append(f"<tr><td>{light(False)} {name}</td><td colspan=2>never ran</td></tr>")
            continue
        ok = all(p.get("passed") for _, p in runs)
        bits = []
        for scenario, p in runs:
            if routine == "homing":
                bits.append(f"{scenario}: worst zero error {p['worst_deg']:.4f} deg ≤ {p['gate_deg']}; repeat {p['repeat']['verdict']}")
            elif routine == "hand_eye":
                bits.append(f"{scenario}: pick error at the belt worst {p['pick_error_at_belt_mm']['worst']:.3f} mm ≤ {p['gate_mm']} mm"
                            + ("" if not p.get("previous_pose_pick_error_mm") else
                               f" (the old pose: {p['previous_pose_pick_error_mm']['worst']:.2f} mm)"))
            elif routine == "background":
                bits.append(f"{scenario}: coverage {p['coverage']:.3f}; |map − truth| p95 {p['p95_abs_error_mm']:.2f} mm")
            else:
                judged = [r for r in p["table"] if r["quantity"] in p["judged"]]
                worst = max(judged, key=lambda r: abs(r["error"]) / p["limits"][r["quantity"]])
                bits.append(f"{scenario}: {len(judged)} quantities within limits, closest to its limit: {worst['quantity']} "
                            f"{worst['error']:+.3f} {worst['unit']} (limit {p['limits'][worst['quantity']]}); "
                            f"hover p95 {p['hover']['p95_mm']:.3f} mm (limit {p['hover_p95_limit_mm']})")
        out.append(f"<tr><td>{light(ok)} {name}</td><td>{'<br>'.join(esc(b) for b in bits)}</td></tr>")
    decided = all(r["agrees"] for r in summary["scenarios"])
    out.append(f"<tr><td>{light(decided)} The tree's decisions</td><td>"
               + "<br>".join(esc(f"{r['scenario']}: ran {', '.join(r['ran'])} = expected = callable: {r['agrees']}")
                             for r in summary["scenarios"]) + "</td></tr>")
    return "".join(out)


def build(run: Path, out: Path) -> Path:
    summary = json.loads((run / "summary.json").read_text())
    rel = Path("media") / MEDIA_NAME
    shots = sorted((MEDIA / "viser").glob("*.png")) if (MEDIA / "viser").exists() else []
    stills = sorted(MEDIA.glob("still-*.jpg"))
    viewer = "".join(f"<figure><img src='{rel}/viser/{s.name}' alt='{esc(s.stem)}'><figcaption>{esc(s.stem.replace('-', ' '))}"
                     f"</figcaption></figure>" for s in shots) or "<p class='warn'>No viser screenshots in this build.</p>"
    still_html = "".join(f"<figure><img src='{rel}/{s.name}' alt='{esc(s.stem)}'><figcaption>{esc(s.stem[6:].replace('-', ' '))}"
                         f"</figcaption></figure>" for s in stills)
    cmds = "".join(f"<div class='cmd'><div class='label'>{icon} <b>{esc(label)}</b></div><pre>{esc(c)}</pre></div>"
                   for icon, label, c in commands(run))
    scenarios = "".join(scenario_section(run, row) for row in summary["scenarios"])
    green = all(r["agrees"] and all(p.get("passed") for p in (r.get("proof") or {}).values()) for r in summary["scenarios"])
    head = ("Plug it in and it does the right thing, in sim: all four plug-ins decided correctly and every routine met its gate"
            if green else "Plug it in, in sim: see the red rows")
    code = summary.get("code", {})
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PowerOn sim</title>
<style>
:root {{ --bg:#fbfbfa; --fg:#1d1f22; --muted:#686c73; --line:#e2e3e6; --card:#ffffff; --green:#2f9e44; --yellow:#e0a800; --red:#d9480f; --accent:#3b6fd8; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ --bg:#15171a; --fg:#e6e7ea; --muted:#9aa0a8; --line:#2b2f35; --card:#1c1f23; }} }}
:root[data-theme="dark"] {{ --bg:#15171a; --fg:#e6e7ea; --muted:#9aa0a8; --line:#2b2f35; --card:#1c1f23; }}
body {{ background:var(--bg); color:var(--fg); font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif; margin:0; }}
main {{ max-width:1100px; margin:0 auto; padding:24px 16px 80px; }}
h1 {{ font-size:24px; margin:0 0 6px; }} h2 {{ margin-top:40px; font-size:19px; border-bottom:1px solid var(--line); padding-bottom:4px; }}
h3 {{ font-size:16px; margin:22px 0 4px; }} h4 {{ margin:12px 0 4px; font-size:14px; }}
.muted {{ color:var(--muted); }} code, pre {{ font-family:ui-monospace,Menlo,monospace; font-size:12.5px; }}
pre {{ background:var(--card); border:1px solid var(--line); border-radius:6px; padding:8px 10px; overflow-x:auto; white-space:pre; margin:4px 0 12px; }}
table {{ border-collapse:collapse; width:100%; margin:8px 0; font-size:13.5px; }} th, td {{ text-align:left; padding:4px 8px; border-bottom:1px solid var(--line); vertical-align:top; }}
table.small {{ width:auto; }} .num {{ text-align:right; font-variant-numeric:tabular-nums; }}
.dot {{ display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:6px; }} .green {{ background:var(--green); }} .yellow {{ background:var(--yellow); }} .red {{ background:var(--red); }}
.sr {{ position:absolute; left:-9999px; }} td.ran {{ color:var(--accent); font-weight:600; }} td.kept {{ color:var(--muted); }}
.proof {{ background:var(--card); border:1px solid var(--line); border-radius:8px; padding:4px 14px 8px; margin:10px 0; }}
video, img {{ max-width:100%; border-radius:8px; border:1px solid var(--line); }} figure {{ margin:10px 0; }} figcaption {{ color:var(--muted); font-size:13px; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(300px,1fr)); gap:12px; }} .warn {{ color:var(--red); }}
.cmd .label {{ margin-top:10px; }} details summary {{ cursor:pointer; color:var(--accent); margin:6px 0; }}
.verdict {{ font-size:17px; font-weight:600; margin:10px 0; }}
</style></head><body><main>
<h1>PowerOn in simulation</h1>
<p class="muted">bam_fb_v2 sim twin, hidden cell seed {SEED} · robot_skills {esc(code.get('robot_skills'))} · robot_bt {esc(code.get('robot_bt', '')[:9])} ·
sim2real {esc(code.get('sim2real', '')[:9])} · hand-eye box {esc(code.get('hand_eye_box', '')[:9])} · 2026-12-03</p>
<p class="verdict">{light(green)} {esc(head)}.</p>
<table>{verdict_rows(summary)}</table>
<p class="muted">Zach, 2026-12-03: “as soon as we plug in the robot, it will basically do the correct behavior, whether that is homing,
recalibrating the conveyor belt, or whatever it needs to do”. One tree (<code>tasks/trees/PowerOn.xml</code>, order and lifecycle only)
over one rule set (<code>tasks/power_on.py</code>: <code>power_on_plan</code>), state in and out through a deployment folder.</p>

<h2>The run</h2>
<video src="{rel}/hero.mp4" autoplay muted loop playsinline controls poster="{rel}/still-homing.jpg"></video>
<p class="muted">The cold plug-in as it ran: the homing episode (sim2real's MuJoCo plant, its traced poses), then every conveyor touch at its
measured contact joints over the hidden true belt (orange: the contacts so far). Rendered from the run's own recording;
<a href="{rel}/hero.gif">GIF</a>. The hand-eye stops live in the hand-eye box's model and frame: they are in the Rerun recordings.</p>
<div class="grid">{still_html}</div>

<h2>The four plug-ins</h2>
<p>Back to back on one hidden cell; the deployment folder each one leaves is the next one's start.</p>
{scenarios}

<h2>How the decision is made</h2>
<p><code>power_on_plan(records, homing_generation, calibration_generation, now_s)</code> reads only explicit records (the deployment folder's
<code>latest.json</code> files) and returns which routines run and why. The leaves call the same rules: <code>IsHandEyeFresh</code> and
<code>IsBeltFeltFresh</code> → <code>skills/calibrate/validity.py</code>; <code>IsCaptureValid</code> → <code>calibration_capture</code>;
the homing's <code>ClearCameraCalibration</code> → <code>next_zero_generation</code>. <b>The arm's zero generation</b> is the one new idea:
a re-homing that lands on the same zero keeps it, so a power cycle alone never voids the hand-eye or the belt; a homing whose zero moved
(robot_diagnostics' repeatability: fail over 0.1 deg) starts the next, and everything measured through the encoders on the old one is redone.
<code>tests/test_power_on_plan.py</code> replays four snapshots through the callable, then ticks PowerOn.xml on the same snapshots with every
condition real and requires the same routines; a mutation (homing that never moves the generation) turns it red.</p>

<h2>The viewers</h2>
<p>Both are the existing viewers, opened on this run's deployment folder (headless Chrome, screenshots below; commands to open them live are
under “Open it again”). <b>Conveyor</b>: robot_dashboards' belt-viser V1 on the newest conveyor record (after the moved zero): the carpet is
the depth camera minus the touches. The camera reads ~+4 mm because the conveyor sim gives its depth camera a hand-eye ESTIMATE 5 mm off on
purpose (conveyor_cell_sim: “the cameras share the hand-eye error injected on purpose”); the touch fit is the one graded (−0.07 mm height).
<b>Hand-eye</b>: the hand-eye box's single-run viewer on the moved-zero run: the camera is 6.8 mm off the TRUE camera at a stop, yet the pick
there is 0.38 mm off, because the fit put the camera in the arm's new (J1-shifted) frame, which is what a pick needs.</p>
<div class="grid">{viewer}</div>

<h2>Open it again</h2>
{cmds}

<h2>Decision surface</h2>
<h4>Done and proved</h4><p>Above: every routine against its hidden truth, every decision against the callable and the scenario.</p>
<h4>Decided for you</h4><ul>
<li>Freshness by <b>zero generation</b>, not by “since the last homing” (power cycles alone keep the calibrations). Undo: revert the commit.</li>
<li><code>PowerOn</code> reuses <code>HandlePowerCycle</code> + <code>EnsureHomed</code>, not the whole <code>PreflightCheck</code> (that one is per script: capabilities, scene, electrical).</li>
<li>The moved homing is modelled as J1's reference moving by a hidden 0.4–0.8 deg; it is injected into the homing's reading after the MuJoCo episode
(the plant has no movable reference), and into the hand-eye and conveyor worlds as the same rotation.</li>
<li>Landed on branch <code>power-on-sim</code>, not main: it imports the conveyor stack that is still untracked peer work.</li></ul>
<h4>Honest gaps</h4><ul>
<li>The hand-eye world and the conveyor world are separate sims with their own base frames; the background's camera estimate is the conveyor sim's own
(5 mm off by design), not the hand-eye fit's.</li>
<li><code>FitConveyor</code> runs on every plug-in (it is CalibrateConveyor's unconditional last step): offline, from kept captures, nothing moves.</li>
<li>The right rail's inner face was never touched (the conveyor plan's reach admitted no right-side face touch on this twin), so it is
<i>not observed</i> and not scored: its fit is the CAD value, ~2 mm off the hidden truth. That is the conveyor stack's touch layout, not PowerOn's.</li>
<li>Hand-eye stops are not in the hero video (different arm model and frame); they are in the .rrd.</li></ul>
</main></body></html>"""
    out.write_text(page)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", type=Path, default=MEDIA / "run")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    print(build(a.run.resolve(), a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
