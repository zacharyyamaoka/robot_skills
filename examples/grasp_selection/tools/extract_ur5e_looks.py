"""Grasp looks from a recorded UR5e pick20 run (pick_loop_agent ``scripts/pick20_bt.sh headline ... --out RUN``), one JSON per look,
plus the arm's drawing (robots/ur5e_robotiq.npz).

The run records each look's depth frame (the cell camera's own 128 x 96: the detector's whole input) and every body's pose
(RUN/dashboard.pkl), but only the first 40 proposals' xyz + yaw. This rebuilds every proposal READ-ONLY by running the cell's own
detector (pick_loop_agent pick20.parts.Pick20Parts.detect over bam_pick_worlds fast_plan GraspSource) on the recorded frame, in the
same cell rebuilt from the run's seed and tray (the camera, its empty-tray background, the belt): every recorded proposal is matched
to the micrometre (``recorded_match_mm``). The cell also gives the UR's kinematic constants the look carries (its mount, tool0 -> the
2F-85's pinch, the joint window, the pick branch), and each proposal's verdict by the cell's own ``ik_on_branch`` (``cell_ik_ok``):
the yardstick for the viewer's UR kinematics.

    env -u VIRTUAL_ENV MUJOCO_GL=egl PYTHONPATH=/home/bam/pick_loop_agent/src:<bam_ws-armhold>/src/dev/bam_pick_worlds:\
<bam_ws-armhold>/src/core/mdp/env/sim/bam_arm:<robot_skills>/src:<bam_ws>/src/core/robot_msgs/src:/home/bam/robot_reach/src \
        /home/bam/bam_ws/src/dev/bam_pick_worlds/.venv/bin/python -P extract_ur5e_looks.py RUN OUT [--looks 20]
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
ARM_BODIES = ("shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link", "wrist_2_link", "wrist_3_link")
ROBOT_PREFIXES = ("world", "base", "shoulder", "upper_arm", "forearm", "wrist_", "grip_")
CLUSTER_M = 0.004  # the drawing's vertex grid: the arm's meshes merged onto it (a picture, not a collision model)


def _matrix(position, quat_xyzw) -> np.ndarray:
    x, y, z, w = (float(v) for v in quat_xyzw)
    T = np.eye(4)
    T[:3, :3] = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                          [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                          [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    T[:3, 3] = position
    return T


def _cluster(vertices: np.ndarray, faces: np.ndarray, cell: float) -> tuple[np.ndarray, np.ndarray]:
    """Vertex clustering: snap to a grid, merge, drop collapsed triangles (keeps the silhouette, ~10x fewer triangles)."""
    keys = np.round(vertices / cell).astype(np.int64)
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    out_v = vertices[first]
    out_f = inverse.reshape(-1)[faces]
    keep = (out_f[:, 0] != out_f[:, 1]) & (out_f[:, 1] != out_f[:, 2]) & (out_f[:, 0] != out_f[:, 2])
    out_f = np.unique(np.sort(out_f[keep], axis=1), axis=0) if keep.any() else out_f[:0]
    return out_v.astype(np.float32), out_f.astype(np.int32)


def _items_at(rec, i: int) -> list[dict]:
    out = []
    for name, meshes in rec.bodies.items():
        if name.startswith(ROBOT_PREFIXES) or not meshes:
            continue
        vertices = np.vstack([np.asarray(m.vertices, float) for m in meshes])
        low, high = vertices.min(axis=0), vertices.max(axis=0)
        out.append({"name": name, "position": np.asarray(rec.body_positions[name][i], float).tolist(),
                    "quaternion_xyzw": np.asarray(rec.body_quaternions[name][i], float).tolist(),
                    "box_centre_local": (0.5 * (low + high)).tolist(), "box_size": (high - low).tolist(),
                    "rgb": [int(c) for c in meshes[0].rgba[:3]]})
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--looks", type=int, default=20)
    parser.add_argument("--tray-half-m", type=float, nargs=2, default=(0.25, 0.25))
    parser.add_argument("--n-items", type=int, default=30)
    args = parser.parse_args(argv)

    from bam_pick_worlds.fast_loop import cell as fl_cell
    from robot_reach.robots import ur5e

    from pick_loop_agent.pick20.cell import Pick20Cell
    from pick_loop_agent.pick20.parts import Pick20Config, Pick20Parts

    summary = json.loads((args.run / "summary.json").read_text())
    seed = int(summary.get("seed", summary.get("config", {}).get("seed", 7)))
    cell = Pick20Cell(seed=seed, n_items=args.n_items, tray_half_xy=tuple(args.tray_half_m))
    parts = Pick20Parts(cell, Pick20Config(**{k: v for k, v in summary["config"].items() if k in ("min_gap_m", "seed", "quality")}))
    pc = cell.pc
    m = pc.model
    window = [[float(m.jnt_range[m.joint(n).id][0]) + fl_cell.JOINT_MARGIN_RAD, float(m.jnt_range[m.joint(n).id][1]) - fl_cell.JOINT_MARGIN_RAD]
              for n in fl_cell.ARM_JOINTS]
    kinematics = {"model": "ur5e (robot_reach.robots.ur5e closed form, UR datasheet DH) on bam_pick_worlds fast_loop's cell",
                  "world_from_base": pc.world_from_base.tolist(), "tool0_from_tcp": pc.tool0_from_tcp.tolist(),
                  "joint_window_rad": window, "branch_ref": [float(v) for v in cell.branch],
                  "joint_names": list(fl_cell.ARM_JOINTS),
                  "rule": "fast_loop.cell.ik_on_branch: the solution on the pick branch (same_branch) nearest the seed, each joint moved by "
                          "whole turns into the window (_into_range); the jaw's two pi-equivalent yaws tried"}
    rec = pickle.loads((args.run / "dashboard.pkl").read_bytes())
    args.out.mkdir(parents=True, exist_ok=True)

    # ---- the arm's drawing: each body's mesh in its own frame, and its fixed offset from robot_reach's DH frame it rides on
    arm = ur5e()
    frames_of = arm.meta["frames"]
    i_ref = len(rec.t) // 3
    q_ref = np.radians(rec.joints_deg[i_ref])
    F = frames_of(q_ref[None, :])[0]  # (7, 4, 4): base, after joint 1..6
    # WHY Rz(pi): bam_arm's UR5eKinematics (the cell's) puts its base frame a half turn about z from the UR datasheet DH frame that
    # robot_reach uses (measured: bam_arm.fk(q) == Rz(pi) @ robot_reach.fk(q) for any q), so the DH chain hangs from world_from_base @ Rz(pi)
    W = pc.world_from_base @ np.diag([-1.0, -1.0, 1.0, 1.0])
    kinematics["world_from_dh_base"] = W.tolist()
    meshes, offsets, residual = {}, {}, {}
    for name in [n for n in rec.bodies if n.startswith(ROBOT_PREFIXES) and n not in ("world",)]:
        parts_v, parts_f, base = [], [], 0
        for mesh in rec.bodies[name]:
            if getattr(mesh, "kind", "visual") != "visual":
                continue
            v, f = _cluster(np.asarray(mesh.vertices, float), np.asarray(mesh.triangles, int), CLUSTER_M)
            parts_v.append(v)
            parts_f.append(f + base)
            base += len(v)
        if not parts_v:
            continue
        frame = 0 if name == "base" else (ARM_BODIES.index(name) + 1 if name in ARM_BODIES else 6)
        T_body = _matrix(rec.body_positions[name][i_ref], rec.body_quaternions[name][i_ref])
        offset = np.linalg.inv(W @ F[frame]) @ T_body
        # the same offset at another sample: how rigidly the body rides that frame (0 for the arm's links; the fingers move)
        i2 = (2 * len(rec.t)) // 3
        F2 = frames_of(np.radians(rec.joints_deg[i2])[None, :])[0]
        T2 = _matrix(rec.body_positions[name][i2], rec.body_quaternions[name][i2])
        residual[name] = float(np.linalg.norm((W @ F2[frame] @ offset)[:3, 3] - T2[:3, 3]))
        meshes[name] = (np.vstack(parts_v), np.vstack(parts_f), frame, offset)
        offsets[name] = frame
    np_out = {}
    for name, (v, f, frame, offset) in meshes.items():
        np_out[f"{name}/vertices"] = v
        np_out[f"{name}/faces"] = f
        np_out[f"{name}/frame"] = np.array(frame)
        np_out[f"{name}/offset"] = offset
    (args.out / "robots").mkdir(exist_ok=True)
    np.savez_compressed(args.out / "robots" / "ur5e_robotiq.npz", **np_out)
    # the TCP the DH chain + the cell's tool0_from_tcp predicts vs the recorded one, over every recorded sample
    q_all = np.radians(rec.joints_deg)
    tcp_pred = (W @ arm.fk(q_all) @ pc.tool0_from_tcp)[:, :3, 3]
    tcp_err_mm = 1e3 * np.linalg.norm(tcp_pred - np.asarray(rec.tcp_xyz), axis=1)
    print(json.dumps({"drawing": {k: round(v * 1e3, 3) for k, v in residual.items()}, "tcp_fk_err_mm_max": float(tcp_err_mm.max()),
                      "triangles": int(sum(len(f) for _, f, _, _ in meshes.values()))}), flush=True)
    kinematics["fk_check"] = {"tcp_err_mm_max_over_run": round(float(tcp_err_mm.max()), 4), "samples": int(len(q_all))}

    rows = []
    for index, look in enumerate(rec.looks[: args.looks]):
        started = time.perf_counter()
        photo = SimpleNamespace(frame=SimpleNamespace(depth_m=np.asarray(look.depth_m)), frame_stamp_s=float(look.t), tag="")
        props = parts.detect(photo)
        recorded = np.asarray(look.grasps_xyz, float).reshape(-1, 3)
        span = rec.look_spans[index] if index < len(rec.look_spans) else (look.t, look.t)
        i_state = int(np.clip(np.searchsorted(rec.t, float(span[1])), 0, len(rec.t) - 1))
        joints = np.radians(rec.joints_deg[i_state])
        proposals = []
        for c in props.candidates:
            T = np.asarray(c.grasp.pose.to_matrix(), float)
            yaw = math.atan2(T[1, 1], T[0, 1])
            cell_ok = fl_cell.ik_on_branch(pc, np.asarray(c.xyz, float), yaw, joints, cell.branch) is not None
            gap = float(np.min(np.linalg.norm(recorded - np.asarray(c.xyz), axis=1))) if len(recorded) else math.inf
            proposals.append({"object_id": c.object_id, "class_id": c.class_id, "score": float(c.score), "xyz": list(map(float, c.xyz)),
                              "seen_s": float(c.seen_s), "height_m": float(c.height_m), "pose": T.tolist(), "width_m": float(c.grasp.width),
                              "pre_grasp_width_m": None if c.grasp.pre_grasp_width is None else float(c.grasp.pre_grasp_width),
                              "yaw_rad": yaw, "recorded_match_mm": 1e3 * gap, "cell_ik_ok": bool(cell_ok)})
        cx, cy = pc.config.tray_center_xy
        hx, hy = pc.config.tray_half_xy
        doc = {
            "schema": SCHEMA, "robot": "ur5e_robotiq", "name": f"{args.run.name} look {index:02d} (t {look.t:.2f} s)",
            "source": {"run": str(args.run), "look_index": index, "t_s": float(look.t), "answer_s": float(span[1]),
                       "how": "proposals rebuilt read-only: the cell's own detector (Pick20Parts.detect) on the recorded 128 x 96 depth frame, "
                              "the cell rebuilt from the run's seed (extract_ur5e_looks.py); scene + arm from dashboard.pkl",
                       "recorded_proposals": int(len(recorded)), "recorded_xyz": recorded.tolist(),
                       "recorded_yaw": np.asarray(look.grasps_yaw, float).tolist()},
            "robot_state": {"now_s": float(span[1]), "t_s": float(rec.t[i_state]), "joint_names": list(rec.joint_names),
                            "joints": joints.tolist(), "tcp_xyz": np.asarray(rec.tcp_xyz[i_state], float).tolist()},
            "proposals": proposals,
            "scene": {"items": _items_at(rec, int(np.clip(np.searchsorted(rec.t, float(look.t)), 0, len(rec.t) - 1))),
                      "support_plane_z_abc": [0.0, 0.0, float(pc.belt_top_z)],
                      "tray_corners_xy": [[cx - hx, cy - hy], [cx - hx, cy + hy], [cx + hx, cy - hy], [cx + hx, cy + hy]],
                      "camera_to_base": np.asarray(look.camera_to_world, float).tolist(), "failed": [], "attempts_by_object": {}},
            # the UR's own binding (pick20.parts: Pick20Config.min_gap_m, H5), the 2F-85 is symmetric (ik_on_branch tries yaw + pi)
            "params": {"min_gap_m": float(parts.cfg.min_gap_m), "symmetric_jaws": True},
            "kinematics": kinematics,
        }
        (args.out / f"ur5e_{args.run.name}_look{index:02d}.json").write_text(json.dumps(doc) + "\n")
        matched = sum(p["recorded_match_mm"] < 0.01 for p in proposals)
        rows.append({"look": index, "proposals": len(proposals), "recorded": int(len(recorded)), "matched_exact": matched,
                     "cell_ik_ok": sum(p["cell_ik_ok"] for p in proposals), "wall_s": round(time.perf_counter() - started, 2)})
        print(json.dumps(rows[-1]), flush=True)
    (args.out / "ur5e_extract_summary.json").write_text(json.dumps(rows, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
