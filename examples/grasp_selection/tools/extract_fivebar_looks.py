"""Grasp looks from a recorded five-bar pick20 run: the detector's proposals, the arm's state and the scene, one JSON per look.

The run (pick_loop_agent ``pick20 fivebar ... --out RUN``) records each look's frame, the detector's top grasp per object (xyz, yaw)
and every body's pose (RUN/dashboard.pkl), but not the proposals' detector scores, widths or heights. This rebuilds them READ-ONLY
from that recording: the five-bar's own detector (bam_rack_twin heightmap_pick.detect + grasp_policy.per_object_top, as
pick_loop_agent pick20.fivebar.FivebarParts.detect calls them) on the recorded colour + depth, with the background as the run's
bound belt plane seen through the recorded camera (the run's own background was an items-hidden render, not recorded), then each
rebuilt proposal is matched to a recorded one (``recorded_match_mm``). Nothing in RUN is written.

    scripts: run in the five-bar's rack venv (pick_loop_agent scripts/pick20_fivebar.sh's environment):
    env -u VIRTUAL_ENV PYTHONPATH=/home/bam/pick_loop_agent/src:/home/bam/bam_ws/src/core/robot_skills/src \
        /home/bam/bam_ws-armhold/src/dev/bam_rack_twin/.venv/bin/python -P extract_fivebar_looks.py RUN OUT [--looks 20]
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SCHEMA = "robot_skills/grasp_look/1"


def _items_at(rec, t: float) -> list[dict]:
    """Every item body at time t as an oriented box: its mesh's body-frame bounds, posed (world = base_link)."""
    i = int(np.clip(np.searchsorted(rec.t, t), 0, len(rec.t) - 1))
    out = []
    for name, meshes in rec.bodies.items():
        if not name.startswith("twin_item"):
            continue
        vertices = np.vstack([np.asarray(m.vertices, float) for m in meshes])
        low, high = vertices.min(axis=0), vertices.max(axis=0)
        position = np.asarray(rec.body_positions[name][i], float)
        quat = np.asarray(rec.body_quaternions[name][i], float)  # xyzw
        colour = tuple(int(c) for c in meshes[0].rgba[:3])
        out.append({"name": name, "position": position.tolist(), "quaternion_xyzw": quat.tolist(),
                    "box_centre_local": (0.5 * (low + high)).tolist(), "box_size": (high - low).tolist(), "rgb": list(colour)})
    return out


def _robot_at(rec, t: float) -> dict:
    i = int(np.clip(np.searchsorted(rec.t, t), 0, len(rec.t) - 1))
    return {"t_s": float(rec.t[i]), "joint_names": list(rec.joint_names), "joints": np.radians(rec.joints_deg[i]).tolist(),
            "tcp_xyz": np.asarray(rec.tcp_xyz[i], float).tolist()}


def _oracle_look(args, index, look, rec, belt_base, plane, area, reach, kinematics, next_gap_m, fp) -> dict:
    """One look of an --oracle-look run: the oracle's grasps (pick_loop_agent pick20.oracle.grasp_of: one per item, from its outline on
    the belt) rebuilt from the recorded item poses, as FivebarParts._oracle_proposals turns them into proposals (score 1, the jaws
    closing along the grasp frame's x, z down)."""
    from pick_loop_agent.pick20.oracle import grasp_of, outline_points

    started = time.perf_counter()
    i = int(np.clip(np.searchsorted(rec.t, float(look.t)), 0, len(rec.t) - 1))
    recorded = np.asarray(look.grasps_xyz, float).reshape(-1, 3)
    stamp = round(float(look.t), 3)
    proposals = []
    names = sorted((n for n in rec.bodies if n.startswith("twin_item")), key=lambda n: int(n.removeprefix("twin_item")))
    for object_index, name in enumerate(names):
        vertices = np.vstack([np.asarray(m.vertices, float) for m in rec.bodies[name]])
        low, high = vertices.min(axis=0), vertices.max(axis=0)
        # the twin's items are cylinders along their body z (pick20.oracle.from_twin): radius and half length from the mesh's bounds
        radius, half = 0.25 * float((high - low)[0] + (high - low)[1]), 0.5 * float((high - low)[2])
        x, y, z, w = rec.body_quaternions[name][i]
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        centre = np.asarray(rec.body_positions[name][i], float) + R @ (0.5 * (low + high))
        g = grasp_of(object_index, name, outline_points("cylinder", (radius, half), centre, R), belt_base.point_base, belt_base.normal_base)
        xaxis = np.array((math.cos(g.yaw_rad), math.sin(g.yaw_rad), 0.0))
        zaxis = np.array((0.0, 0.0, -1.0))
        T = np.eye(4)
        T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = xaxis, np.cross(zaxis, xaxis), zaxis, np.asarray(g.xyz, float)
        gaps = np.linalg.norm(recorded - np.asarray(g.xyz), axis=1) if len(recorded) else np.array([np.inf])
        proposals.append({"object_id": f"{stamp:.3f}/{object_index}", "class_id": "item", "score": 1.0, "xyz": list(g.xyz),
                          "seen_s": stamp, "height_m": float(g.top_m), "pose": T.tolist(), "width_m": float(g.width_m),
                          "pre_grasp_width_m": None, "yaw_rad": float(g.yaw_rad), "recorded_match_mm": float(1e3 * gaps.min()),
                          "reach_map_ok": bool(reach.reachable(SimpleNamespace(xyz=tuple(g.xyz)))), "item": name})
    span = rec.look_spans[index] if index < len(rec.look_spans) else (look.t, look.t)
    doc = {
        "schema": SCHEMA, "robot": "bam_fivebar", "name": f"{args.run.name} look {index:02d} (t {look.t:.2f} s)",
        "source": {"run": str(args.run), "look_index": index, "t_s": float(look.t), "answer_s": float(span[1]),
                   "how": "the run's oracle look (pick20.oracle.grasp_of) rebuilt read-only from the recorded item poses "
                          f"(extract_fivebar_looks.py); the sim mount {1e3 * kinematics['mount_down_m']:.0f} mm lower; scene + arm from dashboard.pkl",
                   "recorded_proposals": int(len(recorded)), "recorded_xyz": recorded.tolist(),
                   "recorded_yaw": np.asarray(look.grasps_yaw, float).tolist()},
        "robot_state": {"now_s": float(span[1]), **_robot_at(rec, float(span[1]))},
        "proposals": proposals,
        "scene": {"items": _items_at(rec, float(look.t)), "support_plane_z_abc": [float(v) for v in plane],
                  "tray_corners_xy": [list(map(float, fp.plane_to_base((x, 0.0, z))[:2])) for x in area.x_m for z in area.z_m],
                  "camera_to_base": np.asarray(look.camera_to_world, float).tolist(), "failed": [], "attempts_by_object": {}},
        # pick_loop_agent pick20.select_rank.fivebar_params: NEXT_GAP_M from where the pick starts. WHY symmetric here (it binds False):
        # its kinematics picks the yaw itself (the one-yaw rule); this pose IK gets the jaw line's other side as the twin instead
        "params": {"min_gap_m": float(next_gap_m), "symmetric_jaws": True},
        "kinematics": kinematics,
    }
    (args.out / f"fivebar_{args.run.name}_look{index:02d}.json").write_text(json.dumps(doc) + "\n")
    return {"look": index, "proposals": len(proposals), "recorded": int(len(recorded)),
            "planned_from_look": int(len(recorded)), "planned_matched_1mm": sum(p["recorded_match_mm"] < 1.0 for p in proposals), "wall_s": round(time.perf_counter() - started, 2)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--looks", type=int, default=20)
    args = parser.parse_args(argv)

    from bam_rack_twin.hardware import full_arm_pan as fp
    from bam_rack_twin.hardware import grasp_policy
    from bam_rack_twin.hardware import heightmap_pick as hp
    from bam_rack_twin.hardware import repick as rp

    from pick_loop_agent.pick20 import fivebar as fb
    from pick_loop_agent.pick20.fivebar import NEXT_GAP_M, ReachMap, belt_of_scene, tray_area
    from pick_loop_agent.twin_items import belt_of_record, camera_of_record, set_sim_mount_down

    report = json.loads((args.run / "rig" / "report.json").read_text())
    argv_run = report["argv"]
    session = json.loads((args.run / "summary.json").read_text()).get("session", {})
    # the run's mount (pick20.fivebar.SIM_MOUNT_DOWN_M's WHY: since pick_loop_agent b1254fc the sim's five-bar sits 150 mm lower, J1 at its
    # CAD stops; --legacy-mount and every run before it: as built, J1 [-30, 0] deg) - every belt and camera read below moves with it
    mount_down_m = float(session.get("mount_down_m") or 0.0)
    set_sim_mount_down(mount_down_m)
    oracle = bool(session.get("oracle_look")) or "--oracle-look" in argv_run
    tray_mm = [float(v) for v in argv_run[argv_run.index("--tray-mm") + 1: argv_run.index("--tray-mm") + 3]]
    scene = report["bindings"]["scene"]
    belt = belt_of_scene(scene)
    area = tray_area(rp.repick_area_for("pan", 0, belt=belt), tray_mm, **({"mounted": True} if mount_down_m else {}))
    if session.get("tray"):  # the run's own tray (plane x, z) - the same numbers tray_area gives, kept as the run recorded them
        area = replace(area, x_m=tuple(session["tray"]["x_m"]), z_m=tuple(session["tray"]["z_m"]))
    belt_base = belt_of_record(scene)  # base_link, moved with the mount: what the twin's items lie on
    n = np.asarray(belt_base.normal_base, float)
    p0 = np.asarray(belt_base.point_base, float)
    plane = np.array((-n[0] / n[2], -n[1] / n[2], float(n @ p0) / n[2]))  # z = a x + b y + c, base_link
    camera = camera_of_record()
    rec = pickle.loads((args.run / "dashboard.pkl").read_bytes())
    # the run's own rank reach check (--tray-mm): its reach map, nearest 20 mm grid point
    reach = ReachMap(fb.REACH_MAP_MOUNTED if mount_down_m else fb.REACH_MAP)
    j1_range = None
    if mount_down_m:  # pick_loop_agent's sim J1 range at this mount (sim_envelope.J1_CAD_STOPS_RAD), read, never copied
        from pick_loop_agent.sim_envelope import J1_CAD_STOPS_RAD

        j1_range = [float(v) for v in J1_CAD_STOPS_RAD]
    kinematics = {"model": "bam_fb_v2: repick.RepickPlanner.pose (pick_loop_agent RigPickPlanner.build's donor)",
                  "mount_down_m": mount_down_m, "j1_range_rad": j1_range or [float(v) for v in fp.J1_PAN_RANGE_RAD]}
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    looks = list(rec.looks)
    if oracle and not looks:  # an oracle run records no frames: its looks are the detector's answers (events.jsonl), in the recording
        T_camera = np.asarray(camera.T_base_camera, float)
        diag = [json.loads(line) for line in (args.run / "grasp_diag.jsonl").read_text().splitlines()] \
            if (args.run / "grasp_diag.jsonl").exists() else []
        spans = []
        for line in (args.run / "events.jsonl").read_text().splitlines():
            event = json.loads(line)
            if event["lane"] == "detector" and event["state"] == "result" and float(event["t_s"]) <= float(rec.t[-1]):
                stamp = float(event["fields"]["image_stamp_s"])
                # what the run planned from this look (grasp_diag: object id "<stamp>/<index>", the planned grasp point)
                planned = [d["planned_xyz_m"] for d in diag if str(d.get("object_id", "")).startswith(f"{stamp:.3f}/")]
                looks.append(SimpleNamespace(t=stamp, camera_to_world=T_camera, grasps_xyz=np.asarray(planned, float).reshape(-1, 3),
                                             grasps_yaw=np.zeros(len(planned))))
                spans.append((stamp, float(event["t_s"])))
        rec.look_spans = spans
    for index, look in enumerate(looks[: args.looks]):
        started = time.perf_counter()
        if oracle:
            rows.append(_oracle_look(args, index, look, rec, belt_base, plane, area, reach, kinematics, NEXT_GAP_M, fp))
            print(json.dumps(rows[-1]), flush=True)
            continue
        fx, fy, cx, cy = look.intrinsics
        u0, v0 = int(round(camera.K[0, 2] - cx)), int(round(camera.K[1, 2] - cy))
        h, w = look.depth_m.shape
        depth = np.full((camera.height, camera.width), np.nan, np.float32)
        depth[v0:v0 + h, u0:u0 + w] = look.depth_m
        colour = np.zeros((camera.height, camera.width, 3), np.uint8)
        if look.rgb is not None:
            colour[v0:v0 + h, u0:u0 + w] = look.rgb
        T = np.asarray(look.camera_to_world, float)
        # the background: the bound belt plane along every pixel's ray (the empty belt the run rendered with its items hidden)
        vv, uu = np.mgrid[0:camera.height, 0:camera.width]
        rays_cam = np.stack(((uu - camera.K[0, 2]) / camera.K[0, 0], (vv - camera.K[1, 2]) / camera.K[1, 1], np.ones_like(uu, float)), -1)
        rays = rays_cam @ T[:3, :3].T
        a, b, c = plane
        o = T[:3, 3]
        # o + s r on z = a x + b y + c  ->  s = (a ox + b oy + c - oz) / (rz - a rx - b ry); depth = s (camera z of r_cam is 1)
        s = (a * o[0] + b * o[1] + c - o[2]) / (rays[..., 2] - a * rays[..., 0] - b * rays[..., 1])
        background = np.where(s > 0, s, np.nan).astype(np.float32)
        pose = SimpleNamespace(rotation=fp.B2P @ T[:3, :3], position=fp.base_to_plane(T[:3, 3]))
        detection = hp.detect(colour, depth, background, {"fx": camera.K[0, 0], "fy": camera.K[1, 1], "ppx": camera.K[0, 2],
                                                          "ppy": camera.K[1, 2]}, pose, area)
        pairs = list(zip(detection.grasps, detection.candidates, strict=True))
        tops = grasp_policy.per_object_top(pairs, object_of=lambda pair: pair[1].object_id)
        recorded = np.asarray(look.grasps_xyz, float).reshape(-1, 3)
        stamp = round(float(look.t), 3)
        proposals = []
        for rank, (grasp, cell) in enumerate(tops):
            xyz = np.asarray(cell.xyz_base_m, float)
            gaps = np.linalg.norm(recorded - xyz, axis=1) if len(recorded) else np.array([np.inf])
            proposals.append({
                "object_id": f"{stamp:.3f}/{rank}", "class_id": hp.LABEL, "score": float(cell.score), "xyz": xyz.tolist(),
                "seen_s": stamp, "height_m": float(cell.top_between_m), "pose": np.asarray(grasp.pose.to_matrix(), float).tolist(),
                "width_m": float(grasp.width), "pre_grasp_width_m": None if grasp.pre_grasp_width is None else float(grasp.pre_grasp_width),
                "yaw_rad": float(cell.yaw_rad), "recorded_match_mm": float(1e3 * gaps.min()),
                "reach_map_ok": bool(reach.reachable(SimpleNamespace(xyz=tuple(xyz))))})
        span = rec.look_spans[index] if index < len(rec.look_spans) else (look.t, look.t)
        doc = {
            "schema": SCHEMA, "robot": "bam_fivebar", "name": f"{args.run.name} look {index:02d} (t {look.t:.2f} s)",
            "source": {"run": str(args.run), "look_index": index, "t_s": float(look.t), "answer_s": float(span[1]),
                       "how": "proposals rebuilt read-only: heightmap_pick.detect + per_object_top on the recorded frame, background = the "
                              "bound belt plane (extract_fivebar_looks.py); scene + arm from dashboard.pkl",
                       "recorded_proposals": int(len(recorded)), "recorded_xyz": recorded.tolist(),
                       "recorded_yaw": np.asarray(look.grasps_yaw, float).tolist()},
            "robot_state": {"now_s": float(span[1]), **_robot_at(rec, float(span[1]))},
            "proposals": proposals,
            "scene": {"items": _items_at(rec, float(look.t)), "support_plane_z_abc": [float(v) for v in plane],
                      "tray_corners_xy": [list(map(float, fp.plane_to_base((x, 0.0, z))[:2])) for x in area.x_m for z in area.z_m],
                      "camera_to_base": T.tolist(), "failed": [], "attempts_by_object": {}},
            # the five-bar's own binding (pick20.fivebar FivebarParts.rank): score-only, NEXT_GAP_M off where the pick starts
            "params": {"min_gap_m": float(NEXT_GAP_M), "symmetric_jaws": True},
            "kinematics": kinematics,
        }
        (args.out / f"fivebar_{args.run.name}_look{index:02d}.json").write_text(json.dumps(doc) + "\n")
        matched = sum(p["recorded_match_mm"] < 5.0 for p in proposals)
        rows.append({"look": index, "proposals": len(proposals), "recorded": int(len(recorded)), "matched_5mm": matched,
                     "wall_s": round(time.perf_counter() - started, 2)})
        print(json.dumps(rows[-1]), flush=True)
    (args.out / "fivebar_extract_summary.json").write_text(json.dumps(rows, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
