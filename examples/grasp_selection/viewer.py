"""Grasp selection viewer: one look's proposals through select_grasps, every verdict in 3D, steppable in rank order.

    examples/grasp_selection/run_viewer.sh [--looks FOLDER] [--port 8815]

Zach, 2026-12-05: "I want to SEE the grasp policy that chooses what the arm picks" - the five-bar rejected most grasps as unreachable
in the head-to-head and he wants to see that for himself. The viewer loads one look (proposals + the arm's state + the scene: a
``robot_skills/grasp_look/1`` JSON, looks.py) and calls the ONE pure function, robot_skills ``select_grasps``, with the arm's own IK
(kinematics.py). Nothing is decided here: the colours, the order and the reasons are select_grasps' verdicts.

* 3D: every proposal as a grasp frame + its two jaws at the grasp width, coloured by verdict (gold = chosen; eligible white -> green by
  rank; rejected by WHY: each IK failure mode its own colour, the item-in-hand gap grey); the items as boxes, the tray, the belt plane;
  the arm at the selected grasp's IK solution (bam_fb_v2's light URDF / the UR5e's meshes), or, when IK fails, at its look-time pose
  as a red ghost.
* Panel: the look, "Check grasp IK" (select_grasps' check_grasp_ik: off = rank on the terms alone), the rank slider + Prev / Next,
  the selected proposal's detector score, every term raw and weighted, its total, verdict, reason and IK answer (joints in degrees
  or the failure and the robot's own words), and the whole list as a table.

Prior art this follows (2026-12-05 search): robot_reach's pick IK debugger (``robot_reach.pick_viewer`` + bam_rack_twin ``pick_ik``,
2026-12-01: proposals as claw sections, every IK branch of a clicked grasp) and bam_ws ``src/dev/bam_grasp_viewer`` (2026-11-13 /
12-01: the detector's input and output, grippers coloured by score). This one is about the CHOICE: the ranked verdicts of the policy.
The sidebar's drag handle and the white -> colour order map are bam_traj_gen's viewer helpers (examples/sidebar_resize.py,
waypoint_markers.order_colors), imported from ``$BAM_TRAJ_GEN_EXAMPLES`` when it is set (run_viewer.sh sets it).
"""

from __future__ import annotations

import argparse
import html
import math
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

try:
    import viser
except ImportError:  # the rack venv has no viser: the grasp viewer venv's site-packages, appended (its numpy never shadows ours)
    sys.path.append(os.environ.get("VISER_SITE", "/home/bam/bam_ws/src/dev/bam_grasp_viewer/.venv/lib/python3.14/site-packages"))
    import viser

import looks as looks_io  # noqa: E402
from kinematics import kinematics_for  # noqa: E402

from robot_skills.pick_loop.grasp_select import TERMS, IkFailure, select_grasps  # noqa: E402

DEFAULT_LOOKS = HERE / "looks"
FIVEBAR_URDF = Path("~/.cache/cad2robot-build/light/09374d7/bam_fb_v2/urdf/bam_fb_v2.urdf").expanduser()

CHOSEN = (250, 204, 21)
ELIGIBLE = (34, 197, 94)
# WHY a colour per failure mode (Zach's brief: "a failed candidate still shows, coloured by failure mode, with its reason")
FAILURE_COLOURS = {
    IkFailure.OUT_OF_REACH.value: (139, 92, 246),
    IkFailure.JOINT_LIMIT.value: (249, 115, 22),
    IkFailure.WRIST_YAW_WRAP.value: (236, 72, 153),
    IkFailure.COLLISION.value: (220, 38, 38),
    IkFailure.NO_SOLUTION.value: (100, 116, 139),
}
OTHER_REJECT = {"near_start": (120, 120, 128), "class": (146, 64, 14), "leaves_reach": (6, 182, 212)}
SELECTED = (56, 189, 248)
ITEM = (190, 196, 206)
GHOST = (0.95, 0.35, 0.35, 0.35)
# WHY items in one grey (2026-12-05 headless review): the twin's orange and blue items hid the verdict colours of the jaws
# which axis of each arm's grasp frame the jaws close along (five-bar: fivebar_request.grasp_frame "open along x"; the 2F-85's pinch
# frame: fast_loop.cell.tcp_down_rotation, "the jaw axis is TCP y")
JAW_AXIS = {"bam_fivebar": 0, "ur5e_robotiq": 1}
JAW_LENGTH_M = 0.028
JAW_THICK_M = 0.006
JAW_DEPTH_M = 0.034

CHECK_IK_HINT = ("select_grasps' check_grasp_ik: each proposal's grasp pose through the arm's own IK (and its jaw-symmetric twin, yaw + 180 deg, "
                 "when the pose itself fails). Off: the ranking uses the terms alone - for when the workspace is trusted.")
RANK_HINT = "Step the proposals in select_grasps' order: chosen first, then the eligible by total, then every rejected one."


def _helpers():
    """bam_traj_gen's sidebar_resize + waypoint_markers when $BAM_TRAJ_GEN_EXAMPLES points at them; else None, None."""
    where = os.environ.get("BAM_TRAJ_GEN_EXAMPLES")
    if not where or not Path(where, "waypoint_markers.py").exists():
        return None, None
    sys.path.insert(0, where)
    try:
        import sidebar_resize
        import waypoint_markers

        return sidebar_resize, waypoint_markers
    except Exception:  # noqa: BLE001 - a helper that fails to import only costs the drag handle / the OKLab map
        return None, None


SIDEBAR, MARKERS = _helpers()


def order_colours(count: int, base) -> np.ndarray:
    if MARKERS is not None:
        return np.asarray(MARKERS.order_colors(count, base), int)
    t = np.linspace(0.25, 1.0, max(count, 1))[:, None]
    return (255 + t * (np.asarray(base, float) - 255)).astype(int)


def verdict_colour(verdict) -> tuple[int, int, int]:
    if verdict.chosen:
        return CHOSEN
    if verdict.reject_kind == "ik":
        return FAILURE_COLOURS.get(verdict.ik.failure.value, FAILURE_COLOURS["no_solution"])
    if verdict.reject_kind:
        return OTHER_REJECT.get(verdict.reject_kind, (120, 120, 128))
    return ELIGIBLE


def _wxyz(R: np.ndarray) -> tuple[float, float, float, float]:
    from robot_msgs.geometry.rotations import quat_from_matrix, xyzw_to_wxyz

    return tuple(float(v) for v in xyzw_to_wxyz(quat_from_matrix(np.asarray(R, float))))


def _quat_xyzw_matrix(q) -> np.ndarray:
    x, y, z, w = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


# ---------------------------------------------------------------------------------------------------- the arms' drawings


class FivebarDrawing:
    """bam_fb_v2's light URDF (Zach's brief), posed by the IK's URDF joints; a second copy as the red ghost."""

    def __init__(self, server, urdf: Path) -> None:
        from viser.extras import ViserUrdf

        self.solution = ViserUrdf(server, urdf, root_node_name="/robot/solution")
        self.ghost = ViserUrdf(server, urdf, root_node_name="/robot/ghost", mesh_color_override=GHOST)
        self.names = self.solution.get_actuated_joint_names()

    def _cfg(self, joint_names, joints) -> np.ndarray:
        q = dict(zip(joint_names, joints))
        return np.array([q.get(n, 0.0) for n in self.names])

    def show(self, joint_names, joints, *, ghost: bool, visible: bool = True) -> None:
        (self.ghost if ghost else self.solution).update_cfg(self._cfg(joint_names, joints))
        self.solution.show_visual = visible and not ghost
        self.ghost.show_visual = visible and ghost


class UrDrawing:
    """The UR5e + 2F-85 from the run's own meshes (robots/ur5e_robotiq.npz): each body rides its DH frame at a fixed offset."""

    def __init__(self, server, npz: Path, kin) -> None:
        data = np.load(npz)
        names = sorted({key.split("/")[0] for key in data.files})
        self.kin = kin
        self.bodies = []
        for name in names:
            v, f = data[f"{name}/vertices"], data[f"{name}/faces"]
            frame, offset = int(data[f"{name}/frame"]), data[f"{name}/offset"]
            solid = server.scene.add_mesh_simple(f"/robot/solution/{name}", v, f, color=(185, 190, 200))
            ghost = server.scene.add_mesh_simple(f"/robot/ghost/{name}", v, f, color=(242, 89, 89), opacity=0.35)
            self.bodies.append((frame, offset, solid, ghost))

    def show(self, joint_names, joints, *, ghost: bool, visible: bool = True) -> None:
        F = self.kin.frames_of(np.asarray(joints, float)[None, :6])[0]
        for frame, offset, solid, ghost_handle in self.bodies:
            T = self.kin.world_from_dh @ F[frame] @ offset
            handle = ghost_handle if ghost else solid
            handle.position, handle.wxyz = tuple(T[:3, 3]), _wxyz(T[:3, :3])
            solid.visible = visible and not ghost
            ghost_handle.visible = visible and ghost


# ---------------------------------------------------------------------------------------------------- the panel's words


def _deg(values) -> str:
    return ", ".join(f"{math.degrees(v):.1f}" for v in values)


def readout_md(look, v, count: int) -> str:
    c = v.candidate
    colour = "#%02x%02x%02x" % verdict_colour(v)
    lines = [f"**Rank {v.rank + 1} / {count}** &nbsp; <span style='color:{colour}'>■</span> **{v.verdict.upper()}**",
             f"`{c.object_id}` &nbsp; detector score **{c.score:.3f}** &nbsp; total **{v.total:+.3f}**"]
    if v.rejected:
        lines.append(f"Reason: {html.escape(v.rejected)}")
    doc = look.proposal_doc(c.object_id)
    lines.append(f"width {1e3 * c.grasp.width:.1f} mm, top {1e3 * c.height_m:.1f} mm, at ({', '.join(f'{1e3 * x:.0f}' for x in c.xyz)}) mm")
    yard = []
    if "reach_map_ok" in doc:
        yard.append(f"the run's reach map: {'reachable' if doc['reach_map_ok'] else 'unreachable'}")
    if "cell_ik_ok" in doc:
        yard.append(f"the cell's ik_on_branch: {'OK' if doc['cell_ik_ok'] else 'fails'}")
    if yard:
        lines.append("; ".join(yard))
    if v.ik is None:
        lines.append("IK: not checked (Check grasp IK is off)")
    elif v.ik.ok:
        lines.append(f"IK: **OK**{' at yaw + 180 deg' if v.ik.flipped else ''} - {html.escape(v.ik.detail)}  \njoints (deg): {_deg(v.ik.joints)}")
    else:
        lines.append(f"IK: **{v.ik.label}** - {html.escape(v.ik.detail)}")
    return "  \n".join(lines)


def terms_html(v) -> str:
    rows = "".join(f"<tr><td>{name}</td><td style='text-align:right'>{v.raw_terms[name]:+.3f}</td>"
                   f"<td style='text-align:right'>{v.terms[name]:+.3f}</td></tr>" for name in TERMS)
    return ("<table style='font-size:12px;width:100%'><tr><th style='text-align:left'>term</th><th>raw</th><th>weighted</th></tr>"
            f"{rows}<tr><td><b>total</b></td><td></td><td style='text-align:right'><b>{v.total:+.3f}</b></td></tr></table>")


def table_html(verdicts, selected: int) -> str:
    rows = []
    for v in verdicts:
        colour = "#%02x%02x%02x" % verdict_colour(v)
        ik = "-" if v.ik is None else ("OK" + (" (180)" if v.ik.flipped else "") if v.ik.ok else v.ik.failure.value)
        style = "background:rgba(56,189,248,0.25);" if v.rank == selected else ""
        rows.append(f"<tr style='{style}'><td>{v.rank + 1}</td><td><span style='color:{colour}'>■</span> {v.verdict}</td>"
                    f"<td style='text-align:right'>{v.candidate.score:.2f}</td><td style='text-align:right'>{v.total:+.2f}</td><td>{ik}</td></tr>")
    return ("<div style='max-height:260px;overflow-y:auto'><table style='font-size:11px;width:100%'>"
            "<tr><th>#</th><th style='text-align:left'>verdict</th><th>score</th><th>total</th><th style='text-align:left'>IK</th></tr>"
            + "".join(rows) + "</table></div>")


def legend_html() -> str:
    def chip(colour, words):
        return f"<span style='color:#%02x%02x%02x'>■</span> {words}" % colour
    parts = [chip(CHOSEN, "chosen"), chip(ELIGIBLE, "eligible (white = low rank)"), chip(SELECTED, "selected")]
    parts += [chip(colour, f"IK: {name.replace('_', ' ')}") for name, colour in FAILURE_COLOURS.items()]
    parts += [chip(OTHER_REJECT["near_start"], "too near where the pick starts")]
    return "<div style='font-size:11px;line-height:1.5'>" + "<br>".join(parts) + "</div>"


# ---------------------------------------------------------------------------------------------------- the app


class GraspSelectionViewer:
    def __init__(self, server, paths, *, fivebar_urdf: Path = FIVEBAR_URDF) -> None:
        self.server = server
        self.paths = {p.stem: p for p in paths}
        self.fivebar_urdf = fivebar_urdf
        self.kin_cache: dict = {}
        self.ik_cache: dict = {}
        self.drawings: dict = {}
        self.lock = threading.RLock()
        self.look = None
        self.verdicts = []
        self.handles: list = []

        gui = server.gui
        if SIDEBAR is not None:
            SIDEBAR.add_sidebar_resize(server, "grasp-selection")
        self.look_dropdown = gui.add_dropdown("Look", tuple(self.paths), initial_value=next(iter(self.paths)),
                                              hint="One recorded look: its proposals, the arm's state, the scene (looks/*.json).")
        self.check_ik = gui.add_checkbox("Check grasp IK", True, hint=CHECK_IK_HINT)
        self.rank = gui.add_slider("Rank", min=1, max=2, step=1, initial_value=1, hint=RANK_HINT)
        with gui.add_folder("Step", expand_by_default=True):
            self.prev = gui.add_button("Prev", hint="The proposal ranked one better.")
            self.next = gui.add_button("Next", hint="The proposal ranked one worse.")
        self.summary = gui.add_markdown("")
        self.readout = gui.add_markdown("")
        with gui.add_folder("Terms", expand_by_default=True):
            self.terms = gui.add_html("")
        with gui.add_folder("All proposals", expand_by_default=True):
            self.table = gui.add_html("")
        with gui.add_folder("Show", expand_by_default=True):
            self.show_all = gui.add_checkbox("All proposals", True, hint="Every proposal's frame and jaws, coloured by verdict.")
            self.show_rejected = gui.add_checkbox("Rejected ones", True, hint="Off: only the chosen and eligible are drawn.")
            self.show_items = gui.add_checkbox("Items", True, hint="The scene's items as boxes (the recording's bodies).")
            self.show_robot = gui.add_checkbox("Arm", True, hint="The arm at the selected grasp's IK solution (red ghost: its look-time pose when IK fails).")
        with gui.add_folder("Legend", expand_by_default=True):
            gui.add_html(legend_html())

        self.look_dropdown.on_update(lambda _: self.load(self.look_dropdown.value))
        self.check_ik.on_update(lambda _: self.recompute())
        self.rank.on_update(lambda _: self.select(int(self.rank.value) - 1))
        self.prev.on_click(lambda _: self._step(-1))
        self.next.on_click(lambda _: self._step(+1))
        for box in (self.show_all, self.show_rejected, self.show_items, self.show_robot):
            box.on_update(lambda _: self.redraw())
        self.load(self.look_dropdown.value)
        server.on_client_connect(self.frame_camera)

    # ---- the function's inputs and outputs
    def load(self, stem: str) -> None:
        with self.lock:
            self.look = looks_io.load(self.paths[stem])
            self.kin = kinematics_for(self.look.doc, self.kin_cache)
            self._scene()
            self.recompute()

    def _cached_kin(self):
        """The arm's IK behind a cache (same pose, same seed -> same answer; the toggle and stepping never re-solve)."""
        outer = self

        class Cached:
            def ik(self, pose, *, seed=None):
                key = (outer.look.robot, tuple(np.round(np.asarray(pose.to_matrix(), float).ravel(), 9)), tuple(seed or ()))
                if key not in outer.ik_cache:
                    outer.ik_cache[key] = outer.kin.ik(pose, seed=seed)
                return outer.ik_cache[key]

        return Cached()

    def recompute(self) -> None:
        with self.lock:
            look = self.look
            params = look.params.__class__(**{**look.params.__dict__, "check_grasp_ik": bool(self.check_ik.value)})
            started = time.perf_counter()
            self.verdicts = select_grasps(look.proposals, look.robot_state, self._cached_kin(), look.scene, params)
            took = time.perf_counter() - started
            n = len(self.verdicts)
            counts = {}
            for v in self.verdicts:
                key = v.verdict if v.reject_kind != "ik" else f"IK {v.ik.failure.value}"
                if v.reject_kind and v.reject_kind != "ik":
                    key = v.reject_kind
                counts[key] = counts.get(key, 0) + 1
            words = ", ".join(f"{k} {c}" for k, c in sorted(counts.items(), key=lambda kv: -kv[1]))
            self.summary.content = (f"**{look.name}** ({look.robot})  \n{n} proposals: {words}  \n"
                                    f"select_grasps {1e3 * took:.0f} ms. *{html.escape(look.doc['source']['how'][:140])}...*")
            self.rank.max = max(n, 2)
            self.rank.value = 1
            self._draw_proposals()
            self.select(0)

    # ---- drawing
    def _scene(self) -> None:
        scene = self.server.scene
        doc = self.look.doc["scene"]
        for handle in getattr(self, "_scene_handles", []):
            handle.remove()
        self._scene_handles = []
        a, b, c = doc["support_plane_z_abc"]
        corners = np.array(doc["tray_corners_xy"], float)
        lo, hi = corners.min(axis=0), corners.max(axis=0)
        centre = 0.5 * (lo + hi)
        z = a * centre[0] + b * centre[1] + c
        self._scene_handles.append(scene.add_box("/scene/belt", dimensions=(hi[0] - lo[0] + 0.1, hi[1] - lo[1] + 0.1, 0.002),
                                                 color=(70, 74, 82), position=(centre[0], centre[1], z - 0.0015), opacity=0.85))
        ring = np.array([[lo[0], lo[1]], [lo[0], hi[1]], [hi[0], hi[1]], [hi[0], lo[1]], [lo[0], lo[1]]])
        segments = np.array([[[p[0], p[1], a * p[0] + b * p[1] + c + 0.001], [q[0], q[1], a * q[0] + b * q[1] + c + 0.001]]
                             for p, q in zip(ring[:-1], ring[1:])])
        self._scene_handles.append(scene.add_line_segments("/scene/tray", segments, colors=(230, 230, 230), line_width=2.0))
        self._item_handles = []
        for item in doc["items"]:
            R = _quat_xyzw_matrix(item["quaternion_xyzw"])
            position = np.asarray(item["position"]) + R @ np.asarray(item["box_centre_local"])
            handle = scene.add_box(f"/scene/items/{item['name']}", dimensions=tuple(item["box_size"]), color=ITEM,
                                   position=tuple(position), wxyz=_wxyz(R), opacity=0.35)
            self._item_handles.append(handle)
        self._scene_handles += self._item_handles
        robot = self.look.robot
        if robot not in self.drawings:
            if robot == "bam_fivebar":
                self.drawings[robot] = FivebarDrawing(self.server, self.fivebar_urdf)
            else:
                self.drawings[robot] = UrDrawing(self.server, self.paths[next(iter(self.paths))].parent / "robots" / "ur5e_robotiq.npz", self.kin)
        self._hide_other_arms()
        self.camera_target = np.r_[centre, z]
        for client in self.server.get_clients().values():
            self.frame_camera(client)

    def frame_camera(self, client) -> None:
        """Look at the tray from above and in front, close enough that a 50 mm item reads (the arm's base stays in view)."""
        target = getattr(self, "camera_target", np.zeros(3))
        client.camera.position = tuple(target + np.array((0.55, -0.75, 0.75)))
        client.camera.look_at = tuple(target)

    def _hide_other_arms(self) -> None:
        for name, drawing in self.drawings.items():
            if name != self.look.robot:
                if isinstance(drawing, FivebarDrawing):
                    drawing.solution.show_visual = drawing.ghost.show_visual = False
                else:
                    for _, _, solid, ghost in drawing.bodies:
                        solid.visible = ghost.visible = False

    def _draw_proposals(self) -> None:
        scene = self.server.scene
        for handle in self.handles:
            handle.remove()
        self.handles = []
        axis = JAW_AXIS[self.look.robot]
        eligible = [v for v in self.verdicts if v.verdict == "eligible"]
        shades = {id(v): tuple(int(x) for x in col) for v, col in zip(eligible, order_colours(len(eligible), ELIGIBLE)[::-1])}
        for v in self.verdicts:
            T = np.asarray(v.candidate.grasp.pose.to_matrix(), float)
            colour = shades.get(id(v), verdict_colour(v))
            name = f"/proposals/{v.rank:03d}"
            frame = scene.add_frame(name, axes_length=0.018, axes_radius=0.0012, origin_radius=0.0028, position=tuple(T[:3, 3]),
                                    wxyz=_wxyz(T[:3, :3]), origin_color=colour)
            half = 0.5 * max(float(v.candidate.grasp.width), 0.008) + 0.5 * JAW_THICK_M
            for side in (-1.0, 1.0):
                offset = np.zeros(3)
                offset[axis] = side * half
                dims = [JAW_LENGTH_M, JAW_LENGTH_M, JAW_DEPTH_M]
                dims[axis] = JAW_THICK_M
                jaw = scene.add_box(f"{name}/jaw{int(side > 0)}", dimensions=tuple(dims), color=colour, position=tuple(offset),
                                    opacity=0.9 if v.verdict != "rejected" else 0.6)
                self.handles.append(jaw)
            self.handles.append(frame)
        self.redraw()

    def redraw(self) -> None:
        for handle in self._item_handles:
            handle.visible = bool(self.show_items.value)
        for index, v in enumerate(self.verdicts):
            visible = bool(self.show_all.value) and (bool(self.show_rejected.value) or v.verdict != "rejected")
            for handle in self.handles[3 * index: 3 * index + 3]:
                handle.visible = visible or v.rank == self.selected
        self._robot()

    selected = 0

    def _step(self, delta: int) -> None:
        self.rank.value = int(np.clip(int(self.rank.value) + delta, 1, len(self.verdicts)))

    def select(self, rank: int) -> None:
        with self.lock:
            if not self.verdicts:
                return
            self.selected = int(np.clip(rank, 0, len(self.verdicts) - 1))
            v = self.verdicts[self.selected]
            self.readout.content = readout_md(self.look, v, len(self.verdicts))
            self.terms.content = terms_html(v)
            self.table.content = table_html(self.verdicts, self.selected)
            T = np.asarray(v.candidate.grasp.pose.to_matrix(), float)
            self.server.scene.add_icosphere("/selected", radius=0.009, color=SELECTED, position=tuple(T[:3, 3]), opacity=0.45)
            self.server.scene.add_label("/selected/label", f"#{v.rank + 1} {v.verdict}" + (f": {(v.ik.label if v.reject_kind == 'ik' and v.ik else v.reject_kind)}" if v.rejected else ""),
                                        position=(0.0, 0.0, 0.03))
            self.redraw()

    def _robot(self) -> None:
        drawing = self.drawings.get(self.look.robot)
        if drawing is None or not self.verdicts:
            return
        v = self.verdicts[self.selected]
        visible = bool(self.show_robot.value)
        if v.ik is not None and v.ik.ok:
            drawing.show(v.ik.joint_names, v.ik.joints, ghost=False, visible=visible)
            return
        state = self.look.doc["robot_state"]
        names, joints = self._state_joints(state)
        drawing.show(names, joints, ghost=True, visible=visible)

    def _state_joints(self, state):
        """The look-time pose in the drawing's joints (each arm's kinematics maps its recorded joints: kinematics.drawing_joints)."""
        return self.kin.drawing_joints(state)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--looks", type=Path, default=DEFAULT_LOOKS, help="a folder of grasp looks (or one look file)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8815)
    parser.add_argument("--fivebar-urdf", type=Path, default=FIVEBAR_URDF)
    parser.add_argument("--look", default=None, help="the look to open first (its file stem)")
    args = parser.parse_args(argv)
    paths = looks_io.folder(args.looks)
    if not paths:
        print(f"no looks under {args.looks}", file=sys.stderr)
        return 1
    if args.look:
        paths = sorted(paths, key=lambda p: p.stem != args.look)
    server = viser.ViserServer(host=args.host, port=args.port)
    server.gui.configure_theme(control_width="large", dark_mode=True, show_logo=False)
    server.scene.set_up_direction("+z")
    GraspSelectionViewer(server, paths, fivebar_urdf=args.fivebar_urdf)
    print(f"READY http://{args.host}:{args.port}/ ({len(paths)} looks)", flush=True)
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    sys.exit(main())
