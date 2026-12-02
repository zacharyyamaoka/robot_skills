"""Media for the force surface-following report, through the follow_surface skill on robot_controllers' force admittance
controller: real MuJoCo runs of the UR5e + 2F-85 rendered offscreen beside the live force and height traces, as MP4
(H.264) + GIF fallback + stills, merged into the report's media.json (its earlier calibration demo is kept).

    MUJOCO_GL=egl PYTHONPATH=src:tests <robot_controllers venv> python docs/follow_surface_media.py
    -> <robot_controllers>/reports/media/force-surface-following-2026-12-01/
"""

from __future__ import annotations

import dataclasses
import io
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

HERE = Path(__file__).absolute().parents[1]
sys.path[:0] = [str(HERE / "src"), str(HERE / "tests")]
from follow_surface_bench import driver  # noqa: E402
from robot_controllers.bench import surface as S  # noqa: E402

from robot_skills.skills.contact.follow_surface import PHASES  # noqa: E402

OUT = HERE.parent / "robot_controllers" / "reports" / "media" / "force-surface-following-2026-12-01"
SIZE = (960, 540)
PLOT = (640, 540)
FPS = 30
INK, MUTED, ACCENT, TRUTH, STEP = "#1d2433", "#6b7280", "#2563eb", "#16a34a", "#dc2626"


def _plot_frame(log, upto_t, title=""):
    """Force along the surface normal (the skill's F/T reading and the sim's truth) over time, and the height off the
    plane (along its normal) over the travel, for any plane orientation."""
    r, t, scene = log.rows, log.t, log.scene
    m = t <= upto_t
    start_h = float(scene.n @ np.asarray(scene.start))
    fig = plt.figure(figsize=(PLOT[0] / 100, PLOT[1] / 100), dpi=100)
    fig.patch.set_facecolor("white")
    ax1 = fig.add_axes([0.12, 0.58, 0.84, 0.33])
    ax2 = fig.add_axes([0.12, 0.10, 0.84, 0.36])
    ax1.axhline(scene.force_n, color=MUTED, lw=1, ls="--", label=f"set {scene.force_n:.0f} N")
    ax1.plot(t[m], r["contact_truth_n"][m], color=TRUTH, lw=1.0, alpha=0.8, label="contact force (sim truth)")
    ax1.plot(t[m], r["force_n"][m], color=ACCENT, lw=1.4, label="wrist F/T along the normal (skill)")
    ax1.set_xlim(0, t[-1])
    ax1.set_ylim(-2, max(25.0, float(np.nanmax(r["contact_truth_n"])) + 2))
    ax1.set_ylabel("normal force (N)")
    ax1.set_xlabel("time (s)")
    ax1.legend(loc="upper left", fontsize=7, frameon=False)
    s = r["tip_s_m"] * 1e3
    surface = np.where(r["over_surface"] > 0.5, 0.0, np.nan)
    ax2.plot(s[m], surface[m], color=TRUTH, lw=2.0, alpha=0.5, label="true surface")
    ax2.plot(s[m], (r["surface_fit_m"][m] - start_h) * 1e3, color=MUTED, lw=1.0, ls="--", label="skill's surface line")
    ax2.plot(s[m], r["tip_height_m"][m] * 1e3, color=ACCENT, lw=1.4, label="fingertip (sim truth)")
    ax2.set_xlim(np.nanmin(s) - 5, np.nanmax(s) + 5)
    ax2.set_ylim(-9, 7 + scene.approach_height_m * 1e3)
    if scene.edge_point is not None:
        edge_s = float((np.asarray(scene.edge_point) - np.asarray(scene.start)) @ scene.travel) * 1e3
        ax2.axvline(edge_s, color=TRUTH, lw=1, ls=":", label="true edge")
    for e in [e for e in log.events if e.name == "surface_step" and e.time_s <= upto_t]:
        es = float((np.asarray(e.payload["edge_xyz_m"]) - np.asarray(scene.start)) @ scene.travel) * 1e3
        label = "re-check's edge" if e.payload.get("recheck") else "named step (edge)"
        ax2.axvline(es, color=STEP, lw=1.5, ls="-" if e.payload.get("recheck") else "--", label=label)
        ax1.axvline(e.time_s, color=STEP, lw=1.5)
        ax1.text(e.time_s, ax1.get_ylim()[1] * 0.92, "  STEP" + (" (re-check)" if e.payload.get("recheck") else ""),
                 color=STEP, fontsize=8, fontweight="bold")
    ax2.set_xlabel("fingertip travel along the path (mm)")
    ax2.set_ylabel("height off the plane (mm)")
    ax2.legend(loc="lower left", fontsize=7, frameon=True, framealpha=0.85, edgecolor="none")
    for ax in (ax1, ax2):
        ax.tick_params(labelsize=7, colors=INK)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.text(0.12, 0.955, title, fontsize=10, color=INK, fontweight="bold")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100)
    plt.close(fig)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB").resize(PLOT))


def _label(frame, text):
    from PIL import ImageDraw

    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, img.width, 30], fill=(20, 24, 33))
    draw.text((12, 8), text, fill=(240, 240, 240))
    return np.asarray(img)


class _Video:
    """Frames streamed to ffmpeg (H.264, muted) as they come, a 1/3-size GIF from every 3rd frame, the last frame kept:
    nothing but the GIF's small frames is held in memory (a list of full frames was OOM-killed, 2026-12-01)."""

    def __init__(self, name, size):
        OUT.mkdir(parents=True, exist_ok=True)
        self.name, (self.w, self.h) = name, size
        self.mp4 = OUT / f"{name}.mp4"
        self.proc = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{self.w}x{self.h}",
             "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-preset", "slow", "-crf", "30", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", str(self.mp4)], stdin=subprocess.PIPE)
        self.small, self.count, self.last = [], 0, None

    def add(self, frame):
        self.proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
        if self.count % 3 == 0:
            self.small.append(Image.fromarray(frame).resize((self.w // 3, self.h // 3)))
        if self.count == 150:
            Image.fromarray(frame).save(OUT / f"{self.name}-mid.png")
        self.count += 1
        self.last = frame

    def close(self, hold_s=1.0):
        for _ in range(int(hold_s * FPS)):
            self.add(self.last)
        self.proc.stdin.close()
        if self.proc.wait() != 0:
            raise RuntimeError("ffmpeg failed")
        gif = OUT / f"{self.name}.gif"
        self.small[0].save(gif, save_all=True, append_images=self.small[1:], duration=int(3000 / FPS), loop=0,
                           optimize=True)
        Image.fromarray(self.last).save(OUT / f"{self.name}-last.png")
        return self.mp4, gif


def _jpeg(img):
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _unjpeg(data):
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))


def _run_rendered(scene, seed, **skill):
    """The skill's run with its frames kept as JPEG bytes (the plots need the whole log, so they are drawn after)."""
    shots = []
    log = S.run_surface(scene, driver_factory=driver(**skill), seed=seed, visuals=True, render=SIZE, fps=FPS,
                        on_frame=lambda img, t: shots.append((_jpeg(img), t)))
    return log, shots


def demo(name, scene, title, *, seed=0, **skill):
    log, shots = _run_rendered(scene, seed, **skill)
    video = _Video(name, (SIZE[0] + PLOT[0], SIZE[1]))
    for data, t in shots:
        plot = _plot_frame(log, t, title=title)
        phase = PHASES[int(np.nan_to_num(log.rows["phase"][min(np.searchsorted(log.t, t), len(log.t) - 1)]))]
        video.add(np.concatenate([_label(_unjpeg(data), f"{title}   t = {t:4.1f} s   phase: {phase}"), plot], axis=1))
    mp4, gif = video.close()
    return {"scene": name, "title": scene.title, "mp4": mp4.name, "gif": gif.name, "metrics": S.surface_metrics(log),
            "status": log.status, "message": log.message, "duration_s": float(log.t[-1]),
            "events": [{"name": e.name, "t": e.time_s, **e.payload} for e in log.events]}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    demos = [
        demo("table_slide", S.SCENES["table_slide"], "1. Table slide at 10 N"),
        demo("table_edge", S.SCENES["table_edge"], "2. Table edge: step named, bounded drop"),
        demo("column_edge", S.SCENES["column_edge"], "3. Column edge: step named"),
        demo("slope", S.SCENES["slope"], "4. Gentle 4 deg slope: no step (negative)"),
        demo("vertical_wall", S.SCENES["vertical_wall"], "5. Vertical wall: sideways 10 N, edge named"),
        demo("recheck_table_edge", S.SCENES["table_edge"], "6. Re-check: back up, re-slide at 1/4 speed", recheck=True),
        demo("plane_x+30_y-30", S.plane_scene("x+30_y-30", 30, -30), "7. A compound 30/30 deg plane with an edge"),
    ]
    media = OUT / "media.json"
    old = json.loads(media.read_text()) if media.exists() else {}
    media.write_text(json.dumps({**old, "demos": demos}, indent=1, default=float) + "\n")
    print(json.dumps({d["scene"]: d["metrics"] for d in demos}, indent=1, default=float))


if __name__ == "__main__":
    main()
