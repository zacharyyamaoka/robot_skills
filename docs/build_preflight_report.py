"""Build reports/preflight-2026-11-30.html: the PreflightCheck tree drawn, the template, and live runs on mocks.

    python3 /home/bam/robot_skills/docs/build_preflight_report.py

Moved from robot_bt with PreflightCheck (2026-12-01): the tree is tasks/trees/PreflightCheck.xml in robot_skills, and
robot_bt (the tool) draws and ticks it. Needs robot_bt and robot_msgs next to this checkout (/home/bam/...).

WHY a drawing first (Zach, /rate bad 2026-11-30): "whenever you show me a behaviour tree ... please also include a
graphical rendering of the tree". The XML stays, folded, below the picture.
"""

import html
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TREES = ROOT / "src" / "robot_skills"  # skills/ tasks/ missions/
BT_SRC = Path("/home/bam/robot_behaviour_tree/src")
sys.path[:0] = [str(ROOT / "src"), str(BT_SRC)]
from robot_behaviour_tree.tree_svg import render_svg  # noqa: E402

OUT = Path("/home/bam/robot_skills/reports/preflight-2026-11-30.html")  # the main checkout's reports/, even from a worktree
ENV = {**os.environ, "ROBOT_BT_STATE": tempfile.mkdtemp(prefix="preflight-demo-"),
       "PYTHONPATH": f"{ROOT / 'src'}:{BT_SRC}:/home/bam/robot_msgs/src:/home/bam/robot_models/src"}


def script(body: str, scene: str | None = None, uses: tuple = ()) -> str:
    return ("from robot_skills.tasks.preflight import preflight\n"
            f"with preflight(None, 'my_arm', uses={uses!r}, scene_id={scene!r}) as run:\n"
            "    print('pre-flight ran:', ', '.join(run.ran) or 'nothing')\n"
            f"    {body}\n")


def step(title: str, argv: list[str]) -> tuple[str, str]:
    done = subprocess.run(argv, cwd=ROOT, env=ENV, capture_output=True, text=True)
    lines = (done.stdout + done.stderr).strip().splitlines()
    return title, "\n".join(lines[-3:])


py = sys.executable
steps = [
    step("1. Fresh robot, no scene, no camera", [py, "examples/template.py"]),
    step("2. Run again: already ready", [py, "examples/template.py"]),
    step("3. Deployment hands a scene revision", [py, "-c", script("pass", "bam_fb_cell@r12")]),
    step("4. Same scene again: verified once is enough", [py, "-c", script("pass", "bam_fb_cell@r12")]),
    step("5. Scene revised (r13): verify again", [py, "-c", script("pass", "bam_fb_cell@r13")]),
    step("6. Script raises mid-move", [py, "-c", script("raise RuntimeError('guard trip mid-move')", "bam_fb_cell@r13")]),
    step("7. Next launch recovers first", [py, "-c", script("pass", "bam_fb_cell@r13")]),
    step("8. Person flags a reassembly", [py, "-m", "robot_skills.tasks.preflight", "reassembled", "my_arm"]),
    step("9. Next launch re-runs the electrical ramp", [py, "-c", script("pass", "bam_fb_cell@r13")]),
    step("10. A script that uses the camera: calibrate it once", [py, "-c", script("pass", "bam_fb_cell@r13", ("camera",))]),
    step("11. The next camera script: already calibrated", [py, "-c", script("pass", "bam_fb_cell@r13", ("camera",))]),
    step("12. A script without the camera: no camera checks", [py, "-c", script("pass", "bam_fb_cell@r13")]),
    step("13. Camera bumped, flagged", [py, "-m", "robot_skills.tasks.preflight", "camera-moved", "my_arm"]),
    step("14. Next camera script recalibrates", [py, "-c", script("pass", "bam_fb_cell@r13", ("camera",))]),
    step("15. Typo in uses: refused before anything runs", [py, "-c", script("pass", None, ("camra",))]),
]
saves = sorted(p.name for p in (Path(ENV["ROBOT_BT_STATE"]) / "my_arm").glob("*.json"))
tests = step("tests", [py, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_preflight.py",
                       "tests/test_boards_kept_power.py", "tests/test_bt_trees.py", "tests/test_layers.py"])[1]
main_svg = render_svg(TREES, "PreflightCheck", collapse=("WarmUpSpeedRamp",))
ramp_svg = render_svg(TREES, "WarmUpSpeedRamp")
xml = (TREES / "tasks" / "trees" / "PreflightCheck.xml").read_text()
template = (ROOT / "examples" / "template.py").read_text()

esc = html.escape
rows = "".join(f"<tr><td>{esc(t)}</td><td><pre>{esc(o)}</pre></td></tr>" for t, o in steps)
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(f"""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Pre-flight check</title>
<style>
:root{{--bg:#fff;--ink:#222;--muted:#666;--code:#f5f5f2;--ok:#eef7ee;--okb:#3a3;--line:#ddd}}
@media (prefers-color-scheme:dark){{:root{{--bg:#1b1b1b;--ink:#e6e6e6;--muted:#aaa;--code:#262626;--ok:#1f2e1f;
--okb:#5b5;--line:#333}} .tree{{background:#fff;border-radius:6px}}}}
body{{font:15px/1.5 system-ui;max-width:1120px;margin:2em auto;padding:0 16px;color:var(--ink);background:var(--bg)}}
pre{{background:var(--code);padding:10px;overflow-x:auto;font-size:13px;margin:0;white-space:pre-wrap}}
h2{{margin-top:1.8em}} .v{{background:var(--ok);border-left:4px solid var(--okb);padding:8px 12px}}
.tree{{overflow-x:auto;padding:8px;border:1px solid var(--line)}} .tree svg{{max-width:none}}
table{{border-collapse:collapse;width:100%}} td{{border-top:1px solid var(--line);padding:6px;vertical-align:top}}
td:first-child{{width:30%;font-weight:600}} .m{{color:var(--muted);font-size:13px}}
</style>
<h1>Pre-flight check before every robot script</h1>
<p class=v><b>Every robot script starts with one <code>with preflight(ARM, name, uses=…, scene_id=…) as run:</code> line.</b>
Whatever state the robot was left in, the PreflightCheck tree recovers, calibrates, homes, calibrates the camera
(only when the script declares <code>uses=("camera",)</code>), verifies the collision scene and re-checks electrical
before your code runs. The robot's state is saved with a timestamp afterwards.
Caveat: the real BAM FB <code>RealArm</code> has no <code>recover_to_ready()</code>, <code>scan_scene()</code> or
<code>calibrate_camera()</code> yet, so on the real arm a fault ends in <code>NotReady</code>, a camera script stops
at HasCamera, and the scene is verified only when the deployment passes a
<code>scene_id</code>.</p>

<h2>The tree</h2>
<p class=m>→ Sequence (all in order) · ? Fallback (first that succeeds) · ! Inverter · dashed = subtree.
Green = condition, blue = action. The electrical ramp is drawn folded here and in full below.</p>
<div class=tree>{main_svg}</div>
<h3>WarmUpSpeedRamp: the electrical warm-up</h3>
<p class=m>Same trajectory at 0.1 → 1.0 time factor, bus health checked after each; the first trip stops it.</p>
<div class=tree>{ramp_svg}</div>

<h2>Capabilities: a script says what it uses</h2>
<p>Zach, Dec 1: "You can submit what type of capabilities you will test on the robot and that will determine like
what type of preflight checks need to run. If you are not gonna use the camera then we don't need to do those
things!" So <code>preflight(ARM, name, uses=("camera",))</code>. Known capabilities: <code>camera</code>. Each gates
only its own checks; a typo raises <code>ValueError</code> so it can never silently skip one.</p>
<table>
<tr><td><code>uses</code> has camera?</td><td>Robot has a camera?</td></tr>
<tr><td>no</td><td>anything → no camera calibration, no camera scene scan</td></tr>
<tr><td>yes</td><td>yes → calibrate once (until <code>reassembled</code> / <code>camera-moved</code>), then scan the scene with it</td></tr>
<tr><td>yes</td><td>no → <code>NotReady</code> before your code runs</td></tr>
</table>

<h2>The template agents copy</h2>
<p class=m><code>examples/template.py</code> in robot_skills. Put your code under the <code>with</code>.</p>
<pre>{esc(template)}</pre>

<h2>Live runs on mocks (built by this report's builder, just now)</h2>
<table>{rows}</table>
<p class=m>Stamped saves left behind, one per run (plus <code>latest.json</code>):</p>
<pre>{esc(chr(10).join(saves))}</pre>

<h2>Tests</h2>
<pre>{esc(tests)}</pre>
<p class=m>Mutation check: with IsCollisionSceneVerified, IsElectricalChecked or IsFaulted forced to FAILURE, and Uses,
IsCameraCalibrated or HasCamera forced to SUCCESS, the pre-flight tests go red (10, 3 and 1 fail for the camera
three); restored, all green (measured 2026-11-30 in robot_bt, before the tree moved here).</p>

<h2>Where it lives</h2>
<p>robot_skills, as a <b>task</b> (Zach, Dec 1: "preflight check I would call like a task as it involves many
skills"): the tree is <code>src/robot_skills/tasks/trees/PreflightCheck.xml</code>, its runner
<code>robot_skills.tasks.preflight</code>, its state checks in <code>tasks/leaves/</code>, the skills it calls (Home,
Calibrate, RecoverToReady, CalibrateCamera, ScanScene, VerifyCollisionScene, the speed-ramp subtree) in
<code>skills/leaves/</code> and <code>skills/trees/</code>. robot_bt is the tool that loads, ticks and draws it
(<code>robot_bt.session</code> does load-tick-run-save). <code>from robot_behaviour_tree.preflight import preflight</code> still
works, with a DeprecationWarning.</p>

<h2>Source: tasks/trees/PreflightCheck.xml</h2>
<details><summary>show the XML</summary><pre>{esc(xml)}</pre></details>
""")
print(OUT)
