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

    from pick_loop_agent.pick20.fivebar import NEXT_GAP_M, ReachMap, belt_of_scene, tray_area
    from pick_loop_agent.twin_items import camera_of_record

    report = json.loads((args.run / "rig" / "report.json").read_text())
    argv_run = report["argv"]
    tray_mm = [float(v) for v in argv_run[argv_run.index("--tray-mm") + 1: argv_run.index("--tray-mm") + 3]]
    scene = report["bindings"]["scene"]
    belt = belt_of_scene(scene)
    area = tray_area(rp.repick_area_for("pan", 0, belt=belt), tray_mm)
    plane = hp.support_plane(belt)  # z = a x + b y + c, base_link
    camera = camera_of_record()
    rec = pickle.loads((args.run / "dashboard.pkl").read_bytes())
    reach = ReachMap()  # the run's own rank reach check (--tray-mm): results/pick20_tray500/reach.json, nearest 20 mm grid point
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, look in enumerate(rec.looks[: args.looks]):
        started = time.perf_counter()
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
