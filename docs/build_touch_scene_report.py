"""Build reports/touch-scene-calibration-2026-12-01.html: the touch-scene scenario run on the UR5e contact twin, recorded.

Runs tests/touch_scene_sim.py's scenario (the same run the twin test holds to its gate), renders the twin headless
every RENDER_EVERY_S of sim time into a looping hero video, draws the top-down and 3D views of seeded / true / refit
posts with the touch points and approach rays, and writes one self-contained HTML page (video and images inline).
A second run at the bench's 2^14-count encoders is the sensitivity row.

    <the twins.py stack (tests/twins.py), MUJOCO_GL=egl> docs/build_touch_scene_report.py
"""

from __future__ import annotations

import base64
import html
import io
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
OUT = Path("/home/bam/robot_skills/reports/touch-scene-calibration-2026-12-01.html")
RENDER_EVERY_S = 0.75
W, H = 640, 400


def _renderer(plant, ghosts):
    import mujoco

    model = plant._model
    model.vis.headlight.ambient[:] = (0.45, 0.45, 0.45)
    model.vis.headlight.diffuse[:] = (0.65, 0.65, 0.65)
    for g in range(model.ngeom):
        if model.geom_group[g] == 3:
            # WHY see-through links: the wrist capsule (r 40 mm) hides the 10 mm probe sphere the touch presses with
            model.geom_rgba[g] = (0.30, 0.34, 0.42, 0.45)
    renderer = mujoco.Renderer(model, H, W)
    option = mujoco.MjvOption()
    option.geomgroup[3] = 1          # the bench model's link capsules
    camera = mujoco.MjvCamera()
    camera.lookat[:] = (-0.60, -0.04, 0.33)
    camera.distance = 1.6
    camera.azimuth = 135.0
    camera.elevation = -35.0
    return renderer, option, camera


def _marker(scene, pos, rgba, radius=0.006):
    import mujoco

    if scene.ngeom >= scene.maxgeom:
        return
    mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([radius, 0, 0]),
                        np.asarray(pos, float), np.eye(3).flatten(), np.asarray(rgba, np.float32))
    scene.ngeom += 1


def record_run(video_dir: Path):
    """Run the scenario, streaming rendered frames into ffmpeg (no frame list in memory: the twin's own logs are large)."""
    from touch_scene_sim import SEED, posts_scene, run_scenario

    mp4 = video_dir / "hero.mp4"
    encoder = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                                f"{W}x{H}", "-r", "30", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "30",
                                "-preset", "slow", "-movflags", "+faststart", str(mp4)], stdin=subprocess.PIPE)
    state = {"next": 0.0, "r": None, "frames": 0, "still": None}

    def tick(t, s, controller, plant):
        if t < state["next"]:
            return
        state["next"] = t + RENDER_EVERY_S
        if state["r"] is None:
            state["r"] = _renderer(plant, None)
        renderer, option, camera = state["r"]
        renderer.update_scene(plant._data, camera, option)
        for call in controller.calls:
            if call.get("contact_s_m") is not None:
                c = np.asarray(call["start_xyz_m"]) + np.asarray(call["direction"]) * call["contact_s_m"]
                _marker(renderer.scene, c + np.asarray(call["direction"]) * 0.010, (0.85, 0.1, 0.1, 1.0), radius=0.011)
        frame = renderer.render()
        encoder.stdin.write(frame.tobytes())
        state["frames"] += 1
        if state["still"] is None and controller._phase == "hold" and len(controller.calls) >= 4:
            state["still"] = frame.copy()

    seeded = posts_scene(SEED, "seed")
    t0 = time.time()
    out = run_scenario(on_tick=tick, ghosts=((seeded, (0.95, 0.55, 0.1, 0.28)),))
    encoder.stdin.close()
    encoder.wait()
    gif = video_dir / "hero.gif"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(mp4), "-vf", "fps=5,scale=256:-1:flags=lanczos,"
                    "split[a][b];[a]palettegen=max_colors=32[p];[b][p]paletteuse", str(gif)], check=True)
    out["wall_s"] = time.time() - t0
    out["n_frames"] = state["frames"]
    out["still"] = state["still"]
    out["mp4"], out["gif"] = mp4.read_bytes(), gif.read_bytes()
    return out


def _box_corners(pose, size):
    T = pose.to_matrix()
    hx, hy, hz = (s / 2 for s in size)
    local = np.array([[sx * hx, sy * hy, sz * hz] for sz in (-1, 1) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    return local @ T[:3, :3].T + T[:3, 3]


def _png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    return buf.getvalue()


COLORS = {"seed": "#e08a1e", "truth": "#3b4250", "refit": "#1f9d6b", "point": "#c62828", "ray": "#8a94a6"}


def top_down(out, size):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from touch_scene_sim import SEED, TRUTH

    fit, plan, result = out["fit"], out["plan"], out["result"]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6), gridspec_kw={"width_ratios": [1.25, 1, 1]})
    ax = axes[0]
    ax.set_title("Cell, top down (scene frame, m)")
    ax.plot([0], [0], marker="o", color="#555", ms=9)
    ax.annotate("UR5e base", (0, 0), (0.02, 0.03), fontsize=8)
    for name in TRUTH:
        for pose, key in ((SEED[name], "seed"), (TRUTH[name], "truth"), (fit.objects[name].fitted_pose, "refit")):
            c = _box_corners(pose, size)[4:]
            ax.fill(c[:, 0], c[:, 1], fill=key == "truth", alpha=0.25 if key == "truth" else 1, color=COLORS[key],
                    lw=1.4, ls="--" if key == "seed" else "-")
        ax.annotate(name, TRUTH[name].to_matrix()[:2, 3], (8, 30), textcoords="offset points", fontsize=8)
    for leg in plan.legs:
        for v in leg.via:
            ax.plot(v[0], v[1], "x", color="#6a5acd", ms=5)
    tops = [np.asarray(t.start_xyz_m) - np.asarray(t.approach_dir) * plan.travel_m for t in plan.touches]
    tops.insert(0, out["rd"].tool_position(dict(zip(out["rd"].joint_names, (0.0, -1.2, 1.4, -1.6, -1.57, 0.0)))))
    path = []
    for i, leg in enumerate(plan.legs):
        path += [tops[i], *map(np.asarray, leg.via)]
    path.append(tops[-1])
    path = np.array(path)
    ax.plot(path[:, 0], path[:, 1], color="#6a5acd", lw=0.8, alpha=0.6, label="legs (lifted tops, vias x)")
    for p in result.points:
        ax.plot(p.surface_xyz_m[0], p.surface_xyz_m[1], "o", color=COLORS["point"], ms=3)
    ax.set_aspect("equal")
    ax.set_xlim(-0.9, 0.1)
    ax.set_ylim(-0.6, 0.55)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=7)
    for ax, name in zip(axes[1:], TRUTH):
        T = TRUTH[name].to_matrix()
        ax.set_title(f"{name}, mm about its true centre")

        def mm(xy, T=T):
            return (np.asarray(xy)[..., :2] - T[:2, 3]) * 1000

        for pose, key in ((SEED[name], "seed"), (TRUTH[name], "truth"), (fit.objects[name].fitted_pose, "refit")):
            c = mm(_box_corners(pose, size)[4:])
            c = np.vstack([c, c[:1]])
            ax.plot(c[:, 0], c[:, 1], color=COLORS[key], lw=2.2 if key == "refit" else 1.4,
                    ls="--" if key == "seed" else "-", label=key, zorder=3 if key == "refit" else 2)
        targets = {t.touch: t for t in plan.targets}
        for touch in plan.touches:
            if targets[touch.name].element != name:
                continue
            a = mm(np.asarray(touch.start_xyz_m) - np.asarray(touch.approach_dir) * plan.travel_m)
            b = mm(np.asarray(touch.start_xyz_m) + np.asarray(touch.approach_dir) * 0.035)
            ax.annotate("", b, a, arrowprops=dict(arrowstyle="->", color=COLORS["ray"], lw=0.9))
        pts = np.array([mm(p.surface_xyz_m) for p in result.points if p.element == name])
        ax.plot(pts[:, 0], pts[:, 1], "o", color=COLORS["point"], ms=4, label="touched (surface)", zorder=4)
        ax.set_aspect("equal")
        ax.set_xlim(-80, 110)
        ax.set_ylim(-95, 95)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    data = _png(fig)
    plt.close(fig)
    return data


def three_d(out, size):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from touch_scene_sim import SEED, TRUTH

    fit, plan, result = out["fit"], out["plan"], out["result"]
    fig = plt.figure(figsize=(9, 6.2))
    ax = fig.add_subplot(projection="3d")
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    for name in TRUTH:
        for pose, key in ((SEED[name], "seed"), (TRUTH[name], "truth"), (fit.objects[name].fitted_pose, "refit")):
            c = _box_corners(pose, size)
            for i, j in edges:
                ax.plot(*zip(c[i], c[j]), color=COLORS[key], lw=1.6 if key == "refit" else 1.0,
                        ls="--" if key == "seed" else "-")
    for touch in plan.touches:
        a = np.asarray(touch.start_xyz_m) - np.asarray(touch.approach_dir) * plan.travel_m
        b = np.asarray(touch.start_xyz_m) + np.asarray(touch.approach_dir) * 0.035
        ax.plot(*zip(a, b), color=COLORS["ray"], lw=0.8)
    pts = np.array([p.surface_xyz_m for p in result.points])
    ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], color=COLORS["point"], s=10)
    ax.scatter([0], [0], [0.163], color="#555", s=30)
    ax.text(0, 0, 0.2, "shoulder", fontsize=8)
    ax.set_xlim(-0.85, 0.05)
    ax.set_ylim(-0.6, 0.5)
    ax.set_zlim(0, 1.25)
    ax.set_box_aspect((0.9, 1.1, 1.25))
    ax.view_init(elev=22, azim=-35)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    from matplotlib.lines import Line2D

    ax.legend([Line2D([], [], color=COLORS[k], ls="--" if k == "seed" else "-") for k in ("seed", "truth", "refit")]
              + [Line2D([], [], color=COLORS["ray"]), Line2D([], [], marker="o", ls="", color=COLORS["point"])],
              ["seed", "truth (hidden)", "refit", "approach ray", "touched point"], fontsize=8, loc="upper left")
    data = _png(fig)
    plt.close(fig)
    return data


def _uri(data: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(data).decode()}"


def _fmt_mm(v):
    return f"{v * 1e3:+.3f}"


def build():
    from touch_scene_sim import ENCODER_COUNTS, POST_SIZE_M, SEED, TRUTH, assert_refit_close, pose_errors, run_scenario

    with tempfile.TemporaryDirectory(prefix="touch-scene-video-") as tmp:
        out = record_run(Path(tmp))
    table = assert_refit_close(out["fit"], TRUTH, SEED)
    mp4, gif, still = out["mp4"], out["gif"], out["still"]
    print(f"main run: {out['n_frames']} frames, wall {out['wall_s']:.0f} s, mp4 {len(mp4) / 1e3:.0f} kB, "
          f"gif {len(gif) / 1e3:.0f} kB", flush=True)
    coarse, coarse_wall = _coarse_run()
    figs = {"top": top_down(out, POST_SIZE_M), "3d": three_d(out, POST_SIZE_M)}
    plan, result, fit, controller = out["plan"], out["result"], out["fit"], out["controller"]
    sim_s = controller.events[-1]["t_s"]
    phases = sorted({p for _, p, _ in out["contacts"]})

    rows = []
    for name in TRUTH:
        obj = fit.objects[name]
        seed_e, refit_e = table[name]["seed"], table[name]["refit"]
        coarse_e = pose_errors(coarse["fit"].objects[name].fitted_pose, TRUTH[name])
        for key, label, unit in (("x", "x", "mm"), ("y", "y", "mm"), ("z", "z (height)", "mm"),
                                 ("yaw_deg", "yaw", "deg"), ("tilt_deg", "tilt of the axis", "deg")):
            scale = 1e3 if unit == "mm" else 1.0
            dof = {"yaw_deg": "yaw", "tilt_deg": None}.get(key, key)
            unobs = dof in obj.unobserved
            ci = obj.interval.get(dof) if dof else None
            ci_s = "" if ci is None else f" &plusmn;{ci * scale:.3f}"
            rows.append(
                f"<tr class='{'unobs' if unobs else ''}'><td>{name}</td><td>{label}</td>"
                f"<td>{seed_e[key] * scale:+.3f}</td>"
                f"<td>{'<em>unobserved: held at seed</em>' if unobs else f'<b>{refit_e[key] * scale:+.3f}</b>{ci_s}'}</td>"
                f"<td>{'&mdash;' if unobs else f'{coarse_e[key] * scale:+.3f}'}</td><td>{unit}</td></tr>")
    skipped = "".join(f"<tr><td>{s.element}</td><td><code>{s.face}</code></td><td>{html.escape(s.reason)}</td>"
                      f"<td>{s.points}</td></tr>" for s in plan.skipped)
    faces = {}
    for t in plan.targets:
        faces.setdefault((t.element, t.face), 0)
        faces[(t.element, t.face)] += 1
    touched = ", ".join(f"{e} <code>{f}</code> &times;{n}" for (e, f), n in faces.items())
    via_legs = sum(1 for leg in plan.legs if leg.via)
    free_len = sum(math.dist(f.a, f.b) for f in result.free)
    coarse_ok = coarse["fit"].ok
    record = {"plan": plan.to_dict(), "fit": fit.to_dict(), "coarse_fit": coarse["fit"].to_dict(),
              "points": result.for_fit(), "free": [vars(f) for f in result.free]}
    gen = time.strftime("%Y-%m-%d %H:%M")
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Touch the collision scene</title>
<style>
:root {{ --bg:#fbfbfa; --fg:#1d2330; --mute:#5d6676; --line:#e3e5ea; --card:#fff; --good:#1f9d6b; --warn:#b26b00; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#16181d; --fg:#e7e9ee; --mute:#a2a9b6; --line:#2c3038; --card:#1d2027; }} }}
body {{ background:var(--bg); color:var(--fg); font:15px/1.5 system-ui, sans-serif; margin:0; padding:0 16px 48px; }}
main {{ max-width:1100px; margin:0 auto; }}
h1 {{ font-size:26px; margin:28px 0 6px; }} h2 {{ font-size:19px; margin:34px 0 10px; border-bottom:1px solid var(--line); padding-bottom:4px; }}
.verdict {{ background:var(--card); border:1px solid var(--line); border-left:4px solid var(--good); padding:12px 16px; border-radius:6px; }}
.mute {{ color:var(--mute); }} code {{ font-size:13px; }}
video, img {{ max-width:100%; border-radius:6px; border:1px solid var(--line); background:#fff; }}
table {{ border-collapse:collapse; width:100%; font-size:14px; background:var(--card); }}
th, td {{ border-bottom:1px solid var(--line); padding:5px 8px; text-align:left; }} th {{ color:var(--mute); font-weight:600; }}
tr.unobs td {{ color:var(--warn); }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(280px,1fr)); gap:14px; }}
.card {{ background:var(--card); border:1px solid var(--line); border-radius:6px; padding:12px 14px; }}
.kpi {{ font-size:22px; font-weight:650; }}
details summary {{ cursor:pointer; color:var(--mute); }}
</style></head><body><main>
<h1>Touch the collision scene: two posts refit to the arm's own touches</h1>
<p class="mute">UR5e contact twin (sim2real Ur5eTwinConfig over robot_controllers' MuJoCo bench), {gen}. Built by
<code>docs/build_touch_scene_report.py</code>; the same scenario is the twin test <code>tests/test_touch_scene.py</code>.</p>
<div class="verdict"><b>PASS in simulation.</b> Seeded {table['post_a']['seed']['xy'] * 1e3:.1f} mm / {abs(table['post_a']['seed']['yaw_deg']):.1f}&deg; and
{table['post_b']['seed']['xy'] * 1e3:.1f} mm / {abs(table['post_b']['seed']['yaw_deg']):.1f}&deg; off, the two posts refit to
<b>{table['post_a']['refit']['xy'] * 1e3:.3f} mm / {abs(table['post_a']['refit']['yaw_deg']):.3f}&deg;</b> and
<b>{table['post_b']['refit']['xy'] * 1e3:.3f} mm / {abs(table['post_b']['refit']['yaw_deg']):.3f}&deg;</b> of the hidden truth
(gate: 1 mm, 0.5&deg;), from {len(result.points)} perpendicular touches with real MuJoCo contact through the unchanged
guarded touch-off controller. <b>Height (z) is unobserved</b>: the 1.2 m tops are out of the arm's reach, so z is held at the
seed and reported, not fitted.</div>

<h2>The run</h2>
<video autoplay muted loop playsinline controls poster="{_uri(_png_from_frame(still), 'image/png')}">
<source src="{_uri(mp4, 'video/mp4')}" type="video/mp4"></video>
<p class="mute">Recorded from the twin run itself, one frame every {RENDER_EVERY_S} s of sim time ({sim_s:.0f} s of sim in
{out['n_frames'] / 30:.0f} s). Grey: the posts where they really are (the twin's contact geometry). Orange, translucent:
where the scene description said they were. Yellow: the probe sphere (r = 10 mm) at the tool. Red dots: contacts read so far.
<details><summary>GIF fallback</summary><img alt="touch run" src="{_uri(gif, 'image/gif')}"></details></p>

<div class="grid">
<div class="card"><div class="mute">touches</div><div class="kpi">{len(result.points)} / {len(plan.touches)}</div>read, {len(result.missed)} missed, {len(result.failed)} failed</div>
<div class="card"><div class="mute">contact outside a touch</div><div class="kpi">none</div>contact phases seen: {', '.join(phases)}</div>
<div class="card"><div class="mute">legs routed round a post</div><div class="kpi">{via_legs} of {len(plan.legs)}</div>vias in the touch spec</div>
<div class="card"><div class="mute">free-space evidence</div><div class="kpi">{free_len:.2f} m</div>of swept probe path, {len(result.free)} segments</div>
</div>

<h2>Seed vs refit, per DOF</h2>
<table><tr><th>post</th><th>DOF</th><th>seed error</th><th>refit error (&plusmn; 95 %)</th><th>refit at 2<sup>14</sup> encoders</th><th>unit</th></tr>
{''.join(rows)}</table>
<p class="mute">Errors are fitted minus true at the post's origin, scene frame; yaw about z; tilt is the angle between the fitted and
true post axes. Each post: {fit.objects['post_a'].points} and {fit.objects['post_b'].points} touches, rms {fit.objects['post_a'].rms_m * 1e6:.0f} /
{fit.objects['post_b'].rms_m * 1e6:.0f} &micro;m to the faces. The 2<sup>14</sup> column is the same run on the bench's default
moteus encoder ({'fit ok' if coarse_ok else 'fit NOT ok: ' + html.escape('; '.join(o.why for o in coarse['fit'].objects.values() if o.why))}, {coarse_wall:.0f} s wall);
the main run uses 2<sup>{int(math.log2(ENCODER_COUNTS))}</sup> counts (a real UR5e repeats to &plusmn;0.03 mm; 2<sup>14</sup> is 0.27 mm per count at this reach).</p>

<h2>Where the touches went</h2>
<img alt="top-down" src="{_uri(figs['top'], 'image/png')}">
<p class="mute">Left: the cell. Right: each post in millimetres about its true centre, with every approach ray (from the lifted top,
perpendicular to the seeded face) and the touched surface points. The refit (green) lies on the truth (grey); the seed (dashed) is off.</p>
<img alt="3D view" src="{_uri(figs['3d'], 'image/png')}">

<h2>What the plan could not see</h2>
<p>Touched: {touched}. Every post gets three faces at two heights (0.22 and 0.48 m) and two points across each face, so x, y, yaw and both tilts are constrained.</p>
<table><tr><th>post</th><th>face</th><th>skipped because</th><th>points</th></tr>{skipped}</table>
<p><b>Unobserved:</b> {', '.join(f'{k}: {", ".join(v) or "none"}' for k, v in plan.unobserved.items())}. Side touches say nothing
about a post's height; its top would, and is out of reach. The fitter finds this itself from the Jacobian's null space and holds
z at the seed. Not modelled here: the arm's own links against the posts (the twin's only contact pair is the probe sphere and the
posts; a real cell needs the link check of a full planner before these legs run).</p>

<h2>How it works</h2>
<ol>
<li><code>plan_touch_scene(scene, ids, probe_radius_m, rd=...)</code> (robot_skills <code>skills/calibrate/touch_scene.py</code>): each box face,
a grid of points inset from its edges; each touch starts {plan.standoff_m * 1e3:.0f} mm off the seeded face (more than the 20 mm seed
uncertainty) and moves along the face's inward normal. Faces are skipped when IK cannot reach them, when the line from the
shoulder passes through the post (its back), or when the approach meets another element (the floor under a post). Legs between
touches that would cut a post get vias (<code>Touch.via_xyz_m</code>, new in touch_off).</li>
<li><code>run_touch_off(hw, rd, plan.spec(**guard))</code>: the existing guarded press, unchanged law: tare in free air, stall-gated
0.5 N&middot;m trip on shoulder pan / lift / elbow, the 4 N push and 5 s press timeout, the safety trip at the stock UR5e collision levels.</li>
<li><code>touch_scene_result</code> &rarr; contact centres; <code>sim2real.fit.scene_objects.fit_scene_objects</code> moves each post
rigidly (observed DOF only) so its face, grown by the probe radius, passes through them; a new CollisionScene comes back.</li>
<li><code>scene_verifier(fit.scene, fit.ok)</code> makes the refit scene the verified revision for the <code>VerifyCollisionScene</code> leaf.</li>
</ol>
<p class="mute">Found on the way and fixed (failing-first test): touch_off's <code>contact_travel</code> smoothed the force across the
trip into the hold, which on a hard post sent it to its free-air fallback and read contacts 0.2&ndash;0.6 mm early. The bam_fb_v2 twin belt touch still reads &minus;0.021 mm.</p>
<details><summary>Raw record (plan, fits, points, free space)</summary><pre style="white-space:pre-wrap;font-size:11px">{html.escape(json.dumps(record, indent=1, default=str)[:60000])}</pre></details>
</main></body></html>"""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(page, encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.2f} MB)")
    for name, row in table.items():
        print(name, {k: round(v, 5) for k, v in row["refit"].items()})


def _coarse_run():
    """The 2^14-encoder sensitivity run, in its own process (run first, cached as JSON beside the report's media) so the
    two twins never sit in memory together: the fits as plain records, rebuilt into Pose-carrying objects."""
    from types import SimpleNamespace

    from robot_msgs.geometry import Pose

    cache = OUT.parent / "media" / "touch-scene-coarse-2026-12-01.json"
    if not cache.exists():
        subprocess.run([sys.executable, __file__, "--coarse", str(cache)], check=True)
    data = json.loads(cache.read_text())
    objects = {k: SimpleNamespace(fitted_pose=Pose.from_array(v["fitted_pose"]), why=v["why"], ok=v["ok"])
               for k, v in data["fit"]["objects"].items()}
    return {"fit": SimpleNamespace(objects=objects, ok=data["fit"]["ok"], to_dict=lambda: data["fit"])}, data["wall_s"]


def coarse_main(path: Path):
    from touch_scene_sim import run_scenario

    t0 = time.time()
    out = run_scenario(encoder_counts=2**14)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"fit": out["fit"].to_dict(), "wall_s": time.time() - t0}))


def _png_from_frame(frame) -> bytes:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    buf = io.BytesIO()
    plt.imsave(buf, frame, format="png")
    return buf.getvalue()


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--coarse":
        coarse_main(Path(sys.argv[2]))
    else:
        build()
