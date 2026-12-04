"""The power-on run's media, from its own recording (examples/power_on_sim.py's events): the hero video and the arm figures
the Rerun recording draws. Runs in the twin's Python (power_on_sim.sh's recipe; MuJoCo's EGL renderer):

    /usr/bin/python3 -I /home/bam/arm_motion_bench/scripts/no_device_run.py -- /home/bam/robot_skills/examples/power_on_sim.sh --media <run folder>

hero.mp4 (+ .gif): the cold plug-in as it ran: the homing episode's traced poses (sim2real's MuJoCo plant, every 4th
trace row), then each conveyor touch at its measured contact joints with the true belt patch and the contact drawn,
captioned with the tree's leaf; rendered on the bam_fb_v2 visual model by sim2real's fullarm_media (stock mujoco.Renderer
+ ffmpeg). The hand-eye stops are drawn in the Rerun recording only: they live in the hand-eye box's arm model and frame.
`--figures-only` skips the video. figures.json: per scenario, the arm as points (link origins) at every hand-eye stop (the box's nominal FK) for the rrd.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import power_on_sim as P  # noqa: E402

HERO_EVERY = 4                  # every 4th homing trace row (0.4 s of sim per frame at 30 fps: ~12x)
FRAMES_PER_TOUCH = 8
HAND_EYE_LINKS = ("base_link", "shoulder", "l1", "l2", "hard_stop", "hard_stop_2", "hard_stop_3")


def leaf_at(rows, t_s: float) -> str:
    """The action leaf RUNNING at scenario time t_s (the tree's trace)."""
    running = ""
    for row in rows:
        if row["t_s"] > t_s:
            break
        if row["kind"] == "action":
            running = row["node"] if row["status"] == "RUNNING" else ("" if row["node"] == running else running)
    return running


def hero(run: Path, out_mp4: Path) -> dict:
    import mujoco
    from sim2real.sim.homing import fullarm_media as fm
    from sim2real.sim.homing import routine_check as rc
    from sim2real.sim.homing.fullarm_plant import FullArmHomingPlant

    scenario = json.loads((run / "scenarios" / "cold" / "events.json").read_text())
    rows, t0 = scenario["tree_rows"], scenario["t0"]
    homing = next(e for e in scenario["events"] if e["kind"] == "homing")
    plant_model = FullArmHomingPlant(**rc.plant_kwargs("nominal"), **rc.j1_plant([P.HOMING_ROW])).rig.model
    rig, data = fm.visual_model(False)
    model = rig.model
    pairs = fm.pose_mapper(plant_model, model)
    camera = mujoco.MjvCamera()
    camera.azimuth, camera.elevation, camera.distance = 120.0, -18.0, 1.45
    camera.lookat[:] = (0.25, 0.02, 0.30)
    close = mujoco.MjvCamera()
    close.azimuth, close.elevation, close.distance = 120.0, -25.0, 0.55
    wrist = model.body("hard_stop_3").id
    option = mujoco.MjvOption()
    for group in range(6):
        option.geomgroup[group] = 1 if group in (0, 1) else 0
    truth = json.loads((run / "truth" / "hidden_cell.json").read_text())
    world = P.conveyor.HiddenConveyor(truth["seed"], truth["conveyor_params"], truth["camera_error"], truth["hand_eye_error"])
    belt = world.model()

    def add_box(scene, pos, mat, half, rgba):
        if scene.ngeom >= scene.maxgeom:
            return
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_BOX, np.asarray(half, float), np.asarray(pos, float),
                            np.asarray(mat, float).ravel(), np.asarray(rgba, np.float32))
        scene.ngeom += 1

    def add_sphere(scene, pos, r, rgba):
        if scene.ngeom >= scene.maxgeom:
            return
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([r, r, r]), np.asarray(pos, float),
                            np.eye(3).ravel(), np.asarray(rgba, np.float32))
        scene.ngeom += 1

    def frame(renderer, text, belt_patch=False, contacts=()):
        panels = []
        for cam in (camera, close):
            if cam is close:
                close.lookat[:] = data.xpos[wrist]
            renderer.update_scene(data, cam, option)
            if belt_patch:   # the TRUE belt the arm touched (the hidden conveyor), as a thin slab over the pick area
                R = belt.rotation()
                add_box(renderer.scene, belt.from_uvw([0.05, 0.0, -0.002]), R, (0.30, 0.225, 0.002), (0.25, 0.27, 0.30, 0.9))
                for side, sign in (("left", 1), ("right", -1)):
                    face = getattr(belt, f"{side}_face_v_m")
                    top = getattr(belt, f"{side}_top_w_m")
                    add_box(renderer.scene, belt.from_uvw([0.05, face + sign * 0.015, top / 2]), R, (0.30, 0.015, top / 2),
                            (0.55, 0.57, 0.60, 1.0))
            for k, c in enumerate(contacts):
                add_sphere(renderer.scene, c, 0.006 if k == len(contacts) - 1 else 0.004,
                           (0.95, 0.35, 0.2, 1.0) if k == len(contacts) - 1 else (0.95, 0.75, 0.3, 0.9))
            panels.append(renderer.render().copy())
        return fm.caption(np.hstack(panels), text)

    def frames():
        with mujoco.Renderer(model, fm.PANEL, fm.PANEL) as renderer:
            trace = homing["trace"]
            for k in range(0, len(trace["t"]), HERO_EVERY):
                data.qpos[:] = model.qpos0
                for a, b in pairs:
                    data.qpos[b] = trace["qpos"][k][a]
                mujoco.mj_kinematics(model, data)
                t_s = homing["t0"] - t0 + trace["t"][k]
                yield frame(renderer, f"COLD PLUG-IN  sim {t_s:6.1f} s   PowerOn > EnsureHomed > Home   {trace['step'][k][:52]}")
            arm = P.conveyor.FivebarNominal(P.conveyor.HOME)
            touches = [e for e in scenario["events"] if e["kind"] == "conveyor_touch" and e.get("q")]
            done = []
            for e in touches:
                q = np.array([e["q"][j] for j in P.conveyor.JOINTS])
                arm._close(q)
                full = arm._chain.data.qpos.copy()
                twin_pairs = fm.pose_mapper(arm._model, model)
                data.qpos[:] = model.qpos0
                for a, b in twin_pairs:
                    data.qpos[b] = full[a]
                mujoco.mj_kinematics(model, data)
                if e.get("contact_m"):
                    done.append(e["contact_m"])
                for _ in range(FRAMES_PER_TOUCH):
                    yield frame(renderer, f"COLD PLUG-IN  sim {e['t'] - t0:6.1f} s   PowerOn > CalibrateConveyor > FeelConveyor   "
                                          f"{e['name']} ({e.get('surface')})", belt_patch=True, contacts=done)

    return fm.encode(frames(), out_mp4)


def figures(run: Path) -> dict:
    """Per scenario: the arm (link origins, the hand-eye box's nominal FK) at every hand-eye stop."""
    sim, _ = P.hand_eye_box()
    arm = sim.nominal()
    out = {}
    for path in sorted((run / "scenarios").glob("*/events.json")):
        doc = json.loads(path.read_text())
        stops = []
        for e in doc["events"]:
            if e["kind"] != "hand_eye_stops":
                continue
            for k, stop in enumerate(e.get("stops") or []):
                frames = arm.fk(np.asarray(stop["q"], float)[None])
                pts = [frames[name][0][:3, 3].tolist() for name in HAND_EYE_LINKS]
                stops.append({"t": (stop["t"] or e["t0"] + k) - doc["t0"], "tag": stop["tag"], "seen": stop["seen"], "points": pts})
        out[doc["scenario"]] = {"hand_eye_stops": stops}
    (run / "figures.json").write_text(json.dumps(out) + "\n")
    return out


def main(argv=None) -> int:
    args = list(argv or sys.argv[1:])
    run = Path(args[0]).resolve()
    media = run.parent
    figures(run)
    if "--figures-only" in args:
        return 0
    info = hero(run, media / "hero.mp4")
    print(json.dumps(info))
    return 0


if __name__ == "__main__":
    sys.exit(main())
